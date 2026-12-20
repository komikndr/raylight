"""Standalone Raylight diagnostics. Run with ComfyUI's Python, even before installing Raylight."""

import argparse
import csv
import importlib.metadata as metadata
import json
import os
import platform
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from datetime import timedelta
from pathlib import Path


ROOT = Path(__file__).resolve().parent
MIB = 1024 * 1024
SIZES = (1, 16, 64, 256)


def packages(record):
    try:
        from packaging.requirements import Requirement
    except ImportError:
        Requirement = None
        record("WARN", "Version constraints unavailable; install packaging to check them.")

    requirements = ROOT / "requirements.txt"
    specs = requirements.read_text().splitlines() if requirements.exists() else [
        "ray>=2.48.0", "xfuser>=0.4.4,<0.5", "kernels", "huggingface_hub", "hf_transfer",
    ]
    installed = set()
    for spec in ["torch", "yunchang", *specs]:
        spec = spec.partition("#")[0].strip()
        if not spec:
            continue
        name = re.split(r"[<>=!~\[]", spec)[0]
        try:
            version = metadata.version(name)
            installed.add(name)
            if Requirement is None or version in Requirement(spec).specifier:
                record("PASS", f"{name} {version}")
                continue
            record("FAIL", f"{name} {version} does not satisfy {spec}")
        except metadata.PackageNotFoundError:
            record("FAIL", f"{name} missing")
        if name == "torch":
            record("FIX", "Use the Python environment that runs ComfyUI with GPU-enabled PyTorch.")
        else:
            record("FIX", f'python -m pip install "{spec}"')

    for name in ("flash-attn", "sageattention", "aiter"):
        try:
            record("INFO", f"Optional {name} {metadata.version(name)} installed")
        except metadata.PackageNotFoundError:
            record("INFO", f"Optional {name} not installed")
    return installed


def system_info(record):
    record("INFO", f"{platform.system()} {platform.machine()}, Python {platform.python_version()}")
    if Path("/dev/shm").is_dir():
        usage = shutil.disk_usage("/dev/shm")
        record("INFO", f"/dev/shm: {usage.free // MIB} MiB free of {usage.total // MIB} MiB")
    for key in ("NCCL_P2P_DISABLE", "NCCL_SHM_DISABLE", "NCCL_IB_DISABLE", "NCCL_P2P_LEVEL"):
        value = os.getenv(key)
        if value is not None:
            disabled = key.endswith("_DISABLE") and value == "1"
            record("WARN" if disabled else "INFO", f"{key}={value}")
    if os.getenv("NCCL_P2P_DISABLE") == "1":
        record("TIP", "NCCL cannot use peer access. Unset NCCL_P2P_DISABLE before running --compare-p2p.")
    if os.getenv("NCCL_SHM_DISABLE") == "1":
        record("TIP", "Unset NCCL_SHM_DISABLE to allow shared-memory transfers when P2P is unavailable.")
    fields = "index,uuid,driver_version,pcie.link.gen.current,pcie.link.gen.max,pcie.link.width.current,pcie.link.width.max"
    try:
        result = subprocess.run(["nvidia-smi", f"--query-gpu={fields}", "--format=csv,noheader"],
                                capture_output=True, text=True, check=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        record("INFO", "nvidia-smi unavailable; skipping NVIDIA PCIe and topology queries.")
        return {}

    devices = {}
    for row in csv.reader(result.stdout.splitlines(), skipinitialspace=True):
        if len(row) != 7:
            continue
        index, uuid, driver, gen, gen_max, width, width_max = row
        devices[uuid.removeprefix("GPU-")] = index
        record("INFO", f"nvidia-smi GPU {index}: driver {driver}, PCIe Gen{gen} x{width} "
                       f"(max Gen{gen_max} x{width_max}; link speed may drop at idle)")
    for args in (["-m"], ["-p2p", "r"], ["-p2p", "w"]):
        try:
            result = subprocess.run(["nvidia-smi", "topo", *args], capture_output=True, text=True, timeout=10)
        except (OSError, subprocess.SubprocessError):
            continue
        if result.returncode == 0:
            matrix = result.stdout.partition("Legend")[0].strip()
            record("INFO", f"nvidia-smi topo {' '.join(args)} (physical indices):\n{matrix}")
    return devices


def check_imports():
    if (ROOT / "src/raylight").is_dir():
        sys.path.insert(0, str(ROOT / "src"))
        import raylight  # noqa: F401 - install the same XFuser shim as ComfyUI
    from xfuser.core.distributed import get_sp_group  # noqa: F401
    from xfuser.core.long_ctx_attention import xFuserLongContextAttention  # noqa: F401
    from yunchang.kernels import AttnType  # noqa: F401


def init_group(rank, world, store):
    import torch.distributed as dist

    dist.init_process_group("nccl", rank=rank, world_size=world, init_method=store, timeout=timedelta(seconds=30))


def ray_worker(rank, world, store):
    import torch
    import torch.distributed as dist

    torch.cuda.set_device(0)  # Ray masks each worker to its assigned GPU.
    init_group(rank, world, store)
    try:
        x = torch.tensor([rank + 1], device="cuda")
        dist.all_reduce(x)
        if x.item() != world * (world + 1) // 2:
            raise RuntimeError("Incorrect Ray worker all-reduce result")
    finally:
        dist.destroy_process_group()


def check_ray(gpus, store):
    import ray

    ray.init(address="local", include_dashboard=False, log_to_driver=False)
    try:
        count = int(ray.cluster_resources().get("GPU", 0))
        if count != len(gpus):
            raise RuntimeError(f"Ray detected {count} GPUs, expected {len(gpus)}")
        worker = ray.remote(num_gpus=1, num_cpus=0, max_retries=0)(ray_worker)
        ray.get([worker.remote(i, count, store) for i in range(count)], timeout=60)
    finally:
        ray.shutdown()


def measure(operation, synchronize):
    for _ in range(2):
        operation()
    samples = []
    for _ in range(7):
        synchronize()
        start = time.perf_counter()
        operation()
        synchronize()
        samples.append(time.perf_counter() - start)
    return statistics.median(samples)


def result(name, size, seconds):
    return {"operation": name, "bytes": size, "ms": round(seconds * 1000, 4),
            "GB/s": round(size / seconds / 1e9, 3)}


def copy_pair(src, dst):
    import torch

    def sync():
        torch.cuda.synchronize(src)
        torch.cuda.synchronize(dst)

    x = torch.full((64 * MIB,), 42, device=f"cuda:{src}", dtype=torch.uint8)
    y = torch.empty_like(x, device=f"cuda:{dst}")
    seconds = measure(lambda: y.copy_(x, non_blocking=True), sync)
    if not torch.all(y == 42).item():
        raise RuntimeError("GPU copy verification failed")
    return result(f"Copy {src}->{dst}", x.numel(), seconds)


def collective(name, size, rank, world):
    import torch
    import torch.distributed as dist

    # Each source uses its own value. Check every received chunk before timing.
    chunk = size // (4 * world)
    x = torch.full((chunk * world,), rank + 1, device="cuda", dtype=torch.float32)
    y = torch.empty_like(x)
    if name == "All-gather":
        part = x[:chunk]

        def run():
            dist.all_gather_into_tensor(y, part)
    elif name == "All-to-all":
        x.view(world, chunk).add_(torch.arange(world, device="cuda")[:, None] * world)

        def run():
            dist.all_to_all_single(y, x)
    elif name == "Ring":
        ops = [dist.P2POp(dist.isend, x, (rank + 1) % world), dist.P2POp(dist.irecv, y, (rank - 1) % world)]

        def run():
            for work in dist.batch_isend_irecv(ops):
                work.wait()
    else:
        def run():
            dist.all_reduce(x)

    run()
    if name == "All-reduce":
        correct = torch.all(x == world * (world + 1) // 2)
        x.zero_()
    elif name == "Ring":
        correct = torch.all(y == (rank - 1) % world + 1)
    else:
        expected = torch.arange(1, world + 1, device="cuda")
        if name == "All-to-all":
            expected += rank * world
        correct = torch.all(y.view(world, chunk) == expected[:, None])
    if not correct.item():
        raise RuntimeError(f"{name} verification failed")
    dist.barrier()
    seconds = measure(run, torch.cuda.synchronize)
    slowest = torch.tensor(seconds, device="cuda")
    dist.all_reduce(slowest, op=dist.ReduceOp.MAX)
    return result(name, x.numel() * x.element_size(), slowest.item())


def benchmark(rank, gpus, store):
    import torch
    import torch.distributed as dist

    torch.cuda.set_device(gpus[rank])
    init_group(rank, len(gpus), store)
    try:
        return [collective(name, size * MIB, rank, len(gpus))
                for size in SIZES for name in ("All-gather", "All-to-all", "Ring", "All-reduce")]
    finally:
        dist.destroy_process_group()


def probe(name, rank, gpus, directory):
    store = (directory / "store").as_uri()
    if name == "imports":
        check_imports()
    elif name == "ray":
        check_ray(gpus, store)
    elif name == "copies":
        return [copy_pair(src, dst) for src in gpus for dst in gpus if src != dst]
    else:
        return benchmark(rank, gpus, store)
    return []


def run_probe(name, gpus, record, disable_p2p=False):
    # Isolate imports, CUDA contexts and NCCL settings. A stuck collective must not hang the report.
    env = dict(os.environ, RAY_USAGE_STATS_ENABLED="0")
    if name == "ray" and gpus:
        visible = env.get("CUDA_VISIBLE_DEVICES")
        ids = visible.split(",") if visible else list(map(str, range(max(gpus) + 1)))
        env["CUDA_VISIBLE_DEVICES"] = ",".join(ids[i] for i in gpus)
    if name == "nccl":
        env.update(NCCL_DEBUG="INFO", NCCL_DEBUG_SUBSYS="INIT,GRAPH,P2P,SHM,NET")
        env.pop("NCCL_DEBUG_FILE", None)
    if disable_p2p:
        env["NCCL_P2P_DISABLE"] = "1"
    label = {"imports": "XFuser/Yunchang imports", "ray": "Local Ray workers",
             "copies": "GPU copies", "nccl": "NCCL with P2P disabled" if disable_p2p else "NCCL with current settings"}[name]
    print(f"Checking {label}...", flush=True)
    ranks = len(gpus) if name == "nccl" else 1
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp).resolve()
        workers = []
        deadline = time.monotonic() + (180 if name in ("nccl", "copies") else 90)
        try:
            for rank in range(ranks):
                cmd = [sys.executable, str(Path(__file__).resolve()), "_probe", name, str(rank), json.dumps(gpus), str(directory)]
                with (directory / f"log{rank}").open("w") as log:
                    workers.append(subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT))
            for worker in workers:
                worker.wait(timeout=max(0, deadline - time.monotonic()))
        except subprocess.TimeoutExpired:
            record("FAIL", f"{label} timed out. Check GPU availability and NCCL settings.")
            return []
        finally:
            for worker in workers:
                if worker.poll() is None:
                    worker.kill()
                worker.wait()
        for rank, worker in enumerate(workers):
            if worker.returncode:
                log = (directory / f"log{rank}").read_text(errors="replace").strip()
                record("FAIL", f"{label} failed (exit {worker.returncode}). See terminal for details.")
                print(log[-1500:])  # Raw errors may contain local paths; keep them out of shared reports.
                return []
        record("PASS", label)
        if name == "nccl":
            log = (directory / "log0").read_text(errors="replace")
            transports = sorted(set(re.findall(r"\bvia (P2P|SHM|NET|NVLS)\b", log)))
            if transports:
                record("INFO", f"NCCL rank 0 logged: {', '.join(transports)}")
        return json.loads((directory / "results.json").read_text())


def diagnose(args, record, measurements):
    system_ids = system_info(record)
    installed = packages(record)
    if "torch" not in installed:
        return
    try:
        import torch
        import torch.distributed as dist
    except (ImportError, OSError, RuntimeError) as exc:
        record("FAIL", "PyTorch cannot load. Check the ComfyUI environment and GPU libraries.")
        print(exc)
        return
    if {"xfuser", "yunchang"} <= installed:
        run_probe("imports", [], record)
    if not torch.cuda.is_available():
        record("FAIL", "No GPU visible to PyTorch. Check the driver, PyTorch build and CUDA_VISIBLE_DEVICES.")
        return
    count = torch.cuda.device_count()
    gpus = args.gpus if args.gpus is not None else list(range(count))
    if any(i >= count for i in gpus):
        record("FAIL", f"Invalid GPU selection. PyTorch sees indices 0 through {count - 1}.")
        return
    record("INFO", f"GPU runtime: {torch.version.cuda or torch.version.hip}")
    for i in gpus:
        gpu = torch.cuda.get_device_properties(i)
        physical = system_ids.get(str(getattr(gpu, "uuid", "")))
        mapping = f" (nvidia-smi GPU {physical})" if physical is not None else ""
        record("INFO", f"GPU {i}{mapping}: {gpu.name}, {gpu.total_memory / 2**30:.1f} GiB, compute {gpu.major}.{gpu.minor}")
    missing_peer = False
    for i in gpus:
        for j in gpus:
            if i != j:
                try:
                    peer = torch.cuda.can_device_access_peer(i, j)
                except RuntimeError:
                    record("WARN", f"GPU {i} -> {j} peer access query failed.")
                    continue
                missing_peer |= not peer
                record("INFO", f"GPU {i} -> {j} peer access: {'available' if peer else 'unavailable'}")
    if missing_peer:
        record("TIP", "Missing peer access does not prevent Raylight from running. Compare GPU pairs with "
                      "--benchmark --gpus 0,1 and check whether shared memory is enabled.")
    if len(gpus) < 2:
        record("WARN", "Select at least two visible GPUs to test distributed communication.")
        return
    if not dist.is_available() or not dist.is_nccl_available():
        record("FAIL", "This PyTorch build has no NCCL backend. Check your GPU build and OS.")
        return
    record("PASS", f"NCCL backend {torch.cuda.nccl.version()}")
    if "ray" in installed:
        run_probe("ray", gpus, record)
    if not (args.benchmark or args.compare_p2p):
        record("TIP", "Run with --benchmark to measure actual communication speeds.")
        return

    def report_run(key, rows):
        measurements[key] = rows
        for row in rows:
            record("DATA", f"{row['operation']:15} {row['bytes'] / MIB:6.1f} MiB "
                           f"{row['ms']:9.4f} ms {row['GB/s']:8.3f} GB/s")

    report_run("copies", run_probe("copies", gpus, record))
    record("INFO", "Collectives: slowest rank median, logical payload GB/s (gathered output for all-gather).")
    report_run("current", run_probe("nccl", gpus, record))
    if args.compare_p2p:
        if os.getenv("NCCL_P2P_DISABLE") == "1":
            record("WARN", "P2P is already disabled. Unset NCCL_P2P_DISABLE and rerun for a comparison.")
        else:
            report_run("p2p_disabled", run_probe("nccl", gpus, record, disable_p2p=True))
            for current, disabled in zip(measurements["current"][-4:], measurements["p2p_disabled"][-4:]):
                change = disabled["ms"] / current["ms"] - 1
                record("INFO", f"{current['operation']} at {SIZES[-1]} MiB: {change:+.1%} time with P2P disabled.")
    record("TIP", "Compare all-gather for FSDP, all-to-all for Ulysses and send/receive for Ring. "
                  "If communication dominates, try CFG for two guidance branches or data parallelism for independent jobs.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpus", help="Visible PyTorch GPU indices, e.g. 0,2 (default: all)")
    parser.add_argument("--benchmark", action="store_true", help="Time GPU copies and collectives")
    parser.add_argument("--compare-p2p", action="store_true", help="Benchmark current settings and repeat NCCL with P2P disabled")
    parser.add_argument("--report", action="store_true", help="Write raylight_diag.txt and raylight_diag.json here")
    args = parser.parse_args()
    if args.gpus is not None:
        if not re.fullmatch(r"\d+(,\d+)*", args.gpus):
            parser.error("--gpus requires comma-separated indices, e.g. 0,1")
        args.gpus = list(map(int, args.gpus.split(",")))
        if len(set(args.gpus)) != len(args.gpus):
            parser.error("Select each GPU only once.")

    lines = []
    measurements = {}

    def record(status, message):
        lines.append(f"[{status}] {message}")
        print(lines[-1], flush=True)

    print(f"Raylight Diag | {sys.executable}")
    diagnose(args, record, measurements)
    if args.report:
        Path("raylight_diag.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
        Path("raylight_diag.json").write_text(json.dumps({"checks": lines, "benchmarks": measurements}, indent=2), encoding="utf-8")
        print("Saved raylight_diag.txt and raylight_diag.json")
    return int(any(line.startswith("[FAIL]") for line in lines))


if __name__ == "__main__":
    if sys.argv[1:2] == ["_probe"]:
        _, _, name, rank, selection, tmp = sys.argv
        rows = probe(name, int(rank), json.loads(selection), Path(tmp))
        if rank == "0":
            (Path(tmp) / "results.json").write_text(json.dumps(rows))
    else:
        sys.exit(main())
