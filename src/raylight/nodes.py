import raylight
import os
import gc
import contextlib
import json
import logging
import shutil
import socket
import tempfile
import time
from typing import Any
from pathlib import Path
from copy import deepcopy

import ray
import psutil
import torch
import comfy
import folder_paths
from comfy.cli_args import args as comfy_args
from comfy_api.latest import io
from yunchang.kernels import AttnType

# For naming style with comfyui equivalent nodes use "[Name of Nodes] (Ray)"
# Must manually insert comfy package or ray cannot import raylight to cluster
from comfy import sd, sample, utils  # type: ignore

from .distributed_worker.ray_worker import (
    make_ray_actor_fn,
    actor_generation,
    worker_epoch,
    ensure_fresh_actors,
    ray_nccl_tester,
)
from .distributed_worker.raylightworker_config_schema import LoadingOptions, ModelOptions, RaylightConfig, RayWorkerConfig, XFuserParallelConfig
from . import decode_progress, progress
from .comfy_extra_dist.ray_patch_decorator import prepare_ray_model, ray_model_loader
from .comfy_extra_dist.nodes_custom_sampler import (
    _clear_ray_worker_vram_after_sampling,
    _free_host_models_if_contended,
    _gather_with_progress,
    _retire_actors_after_fatal,
    CANCEL_DRAIN_DEFAULT_SECONDS,
)


class AnyType(str):
    def __ne__(self, __value):
        return False


any_type = AnyType("*")


def _free_ray_worker_vram_after_decode(ray_actors, force=False):
    gpu_actors = ray_actors["workers"]
    if not gpu_actors:
        return
    if not force:
        parallel_dict = ray.get(gpu_actors[0].get_parallel_dict.remote())
        if not parallel_dict.get("clear_vram_after_sampling", False):
            return
    try:
        refs = [actor.free_cached_vae.remote() for actor in gpu_actors]
        refs += [actor.clear_sampling_vram.remote() for actor in gpu_actors]
        if force:
            ray.get(refs, timeout=CANCEL_DRAIN_DEFAULT_SECONDS)
        else:
            ray.get(refs)
    except ray.exceptions.RayError:
        if not force:
            raise
        logging.warning("[Raylight] could not clean up every decode worker")


@contextlib.contextmanager
def _decode_session(ray_actors):
    progress.reset_cancel()
    decode_progress.clear()
    try:
        yield
        _free_ray_worker_vram_after_decode(ray_actors)
    except (Exception, comfy.model_management.InterruptProcessingException) as error:
        _retire_actors_after_fatal(ray_actors, error)
        _free_ray_worker_vram_after_decode(ray_actors, force=True)
        raise
    finally:
        progress.reset_cancel()
        decode_progress.clear()


def _raylight_ray_tmpdir() -> Path:
    return Path(os.environ.get("RAYLIGHT_RAY_TMPDIR", Path(tempfile.gettempdir()) / "raylight-ray")).resolve()


def _configure_raylight_ray_tmpdir(runtime_env: dict[str, Any]):
    ray_tmpdir = _raylight_ray_tmpdir()
    ray_tmpdir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("RAY_TMPDIR", str(ray_tmpdir))
    runtime_env.setdefault("env_vars", {}).setdefault("RAY_TMPDIR", str(ray_tmpdir))


def _cleanup_ray_temp():
    """Remove stale Ray files only from Raylight's owned temp directory."""
    ray_tmpdir = _raylight_ray_tmpdir()
    ray_dir = ray_tmpdir / "ray"
    if not ray_dir.is_dir():
        return
    try:
        shutil.rmtree(ray_dir, ignore_errors=True)
    except Exception:
        pass


# Workaround https://github.com/comfyanonymous/ComfyUI/pull/11134
# since in FSDPModelPatcher mode, ray cannot pickle None type cause by getattr
def _monkey():
    from raylight.comfy_dist import patch_base_getattr

    patch_base_getattr()


def _resolve_module_dir(module):
    module_file = getattr(module, "__file__", None)
    if module_file:
        path = Path(module_file).resolve()
        if path.is_file():
            return path.parent

    module_paths = getattr(module, "__path__", None)
    if module_paths:
        for path in module_paths:
            if path:
                resolved = Path(path).resolve()
                if resolved.exists():
                    return resolved

    raise RuntimeError(f"Unable to determine module path for {getattr(module, '__name__', module)}")


def _resolve_repo_root():
    current = Path(folder_paths.__file__).resolve()
    for parent in current.parents:
        if (parent / "main.py").exists() and (parent / "execution.py").exists():
            return parent
    raise RuntimeError("Unable to locate ComfyUI repository root")


def _ensure_runtime_workdir(module_dir: Path) -> Path:
    runtime_dir = module_dir.parent / "_ray_runtime_env"
    runtime_dir.mkdir(parents=True, exist_ok=True)
    return runtime_dir


def _sanitized_worker_alloc_conf():
    if os.environ.get("RAYLIGHT_KEEP_CUDA_MALLOC_ASYNC") == "1":
        return None

    conf = os.environ.get("PYTORCH_CUDA_ALLOC_CONF")
    if not conf:
        return None

    parts = [part.strip() for part in conf.split(",") if part.strip()]
    kept = [part for part in parts if part != "backend:cudaMallocAsync"]
    if len(kept) == len(parts):
        return None

    print(
        "[Raylight] Removing backend:cudaMallocAsync from Ray worker "
        "PYTORCH_CUDA_ALLOC_CONF. Set RAYLIGHT_KEEP_CUDA_MALLOC_ASYNC=1 to keep it."
    )
    return ",".join(kept)


def _add_nvrtc_library_path(env_vars: dict[str, str]):
    """Put torch's bundled nvrtc on the worker's loader path.

    A worker does not inherit the loader path the server process has, so a
    TorchScript function whose fuser compiles through nvrtc fails there with

        nvrtc: error: failed to open libnvrtc-builtins.so.<ver>

    even though the library ships with torch. Ring attention hits this, since
    yunchang's update_out_and_lse is scripted.
    """
    try:
        import nvidia
    except ImportError:
        return
    roots = [Path(p) for p in getattr(nvidia, "__path__", [])]
    dirs = []
    for root in roots:
        for lib in sorted(root.glob("*/lib")):
            if any(lib.glob("libnvrtc-builtins.so*")):
                dirs.append(str(lib))
    if not dirs:
        return
    existing = os.environ.get("LD_LIBRARY_PATH")
    if existing:
        dirs.extend(part for part in existing.split(os.pathsep) if part)
    env_vars["LD_LIBRARY_PATH"] = os.pathsep.join(dict.fromkeys(dirs))


def _build_local_runtime_env(module_dir: Path, repo_root: Path, runtime_workdir: Path):
    python_path_entries = [str(repo_root)]
    existing = os.environ.get("PYTHONPATH")
    if existing:
        python_path_entries.extend(part for part in existing.split(os.pathsep) if part)
    python_path = os.pathsep.join(dict.fromkeys(python_path_entries))

    env_vars = {
        "PYTHONPATH": python_path,
        "COMFYUI_BASE_DIRECTORY": str(repo_root),
    }
    _add_nvrtc_library_path(env_vars)
    alloc_conf = _sanitized_worker_alloc_conf()
    if alloc_conf is not None:
        env_vars["PYTORCH_CUDA_ALLOC_CONF"] = alloc_conf

    return {
        "py_modules": [str(module_dir)],
        "working_dir": str(runtime_workdir),
        "env_vars": env_vars,
    }


# The shared bundle is updated in place when failed workers are replaced.
_spawned_workers = {}


def _record_spawned_workers(ray_actors):
    global _spawned_workers
    _spawned_workers = ray_actors


def _wait_for_ray_workers_to_exit(timeout=90.0):
    """Wait for owned local worker processes, including replacements, to exit."""
    global _spawned_workers
    host = socket.gethostname()
    processes = [(pid, created) for worker_host, pid, created in _spawned_workers.get("worker_processes", []) if worker_host == host]
    _spawned_workers = {}
    deadline = time.monotonic() + timeout
    while True:
        remaining = []
        for pid, created in processes:
            try:
                process = psutil.Process(pid)
                if process.create_time() == created and process.is_running() and process.status() != psutil.STATUS_ZOMBIE:
                    remaining.append((pid, created))
            except psutil.NoSuchProcess:
                pass
        if not remaining:
            return True
        if time.monotonic() >= deadline:
            logging.warning("[Raylight] workers %s still present after %.0fs", [pid for pid, _ in remaining], timeout)
            return False
        processes = remaining
        time.sleep(min(0.5, max(0.0, deadline - time.monotonic())))


def _worker_cli_args_env_json(config: RayWorkerConfig) -> str:
    worker_cli_args = {
        "disable_pinned_memory": not config.pinned_memory,
        "fast_disk": bool(comfy_args.fast_disk),
        "disable_mmap": bool(comfy_args.disable_mmap),
        "mmap_torch_files": bool(comfy_args.mmap_torch_files),
        "disable_smart_memory": bool(comfy_args.disable_smart_memory),
        "disable_async_offload": bool(comfy_args.disable_async_offload),
        "disable_dynamic_vram": bool(comfy_args.disable_dynamic_vram),
        "disable_comfy_compiler": bool(getattr(comfy_args, "disable_comfy_compiler", False)),
        "disable_cuda_graphs": bool(getattr(comfy_args, "disable_cuda_graphs", False)),
        "enable_dynamic_vram": bool(comfy_args.enable_dynamic_vram),
        "vram_headroom": config.vram_headroom,
        "force_non_blocking": bool(comfy_args.force_non_blocking),
        "deterministic": bool(comfy_args.deterministic),
        "verbose": comfy_args.verbose,
        "reserve_vram": config.reserve_vram,
        "fp16_intermediates": bool(comfy_args.fp16_intermediates),
        "force_channels_last": bool(comfy_args.force_channels_last),
        "supports_fp8_compute": bool(comfy_args.supports_fp8_compute),
        "enable_triton_backend": bool(comfy_args.enable_triton_backend),
        "fast": sorted(feature.value for feature in comfy_args.fast),
        # Workers need this to build a previewer; without it they default to
        # NoPreviews and the sampler never produces preview images to relay.
        "preview_method": comfy_args.preview_method.value,
    }
    return json.dumps(worker_cli_args, sort_keys=True)


def _inject_worker_cli_args(runtime_env: dict[str, Any], config: RayWorkerConfig):
    runtime_env.setdefault("env_vars", {})["RAYLIGHT_COMFY_CLI_ARGS_JSON"] = _worker_cli_args_env_json(config)


def _parse_gpu_select(gpu_select: str | None) -> tuple[int, ...] | None:
    if gpu_select is None:
        return None
    gpu_select = gpu_select.strip()
    if not gpu_select:
        return None

    selected: list[int] = []
    seen: set[int] = set()
    for raw in gpu_select.split(","):
        token = raw.strip()
        if not token:
            continue
        try:
            gpu_idx = int(token)
        except ValueError as exc:
            raise ValueError(f"GPU_SELECT contains non-integer entry: {token!r}") from exc
        if gpu_idx < 0:
            raise ValueError(f"GPU_SELECT only supports zero-based GPU indices, got {gpu_idx}")
        if gpu_idx in seen:
            raise ValueError(f"GPU_SELECT contains duplicate GPU index: {gpu_idx}")
        seen.add(gpu_idx)
        selected.append(gpu_idx)

    if not selected:
        return None
    return tuple(selected)


def _build_remote_runtime_env(module_dir: Path, repo_root: Path):
    excludes = [
        ".git",
        ".git/**",
        "__pycache__",
        "**/__pycache__",
        "*.pyc",
    ]

    return {
        "py_modules": [str(module_dir)],
        "working_dir": str(repo_root),
        "env_vars": {
            "COMFYUI_BASE_DIRECTORY": ".",
        },
        "excludes": excludes,
    }


_RAYLIGHT_MODULE_PATH = _resolve_module_dir(raylight)
_COMFY_ROOT_PATH = _resolve_repo_root()
_RAYLIGHT_RUNTIME_WORKDIR = _ensure_runtime_workdir(_RAYLIGHT_MODULE_PATH)
_RAY_RUNTIME_ENV_LOCAL = _build_local_runtime_env(_RAYLIGHT_MODULE_PATH, _COMFY_ROOT_PATH, _RAYLIGHT_RUNTIME_WORKDIR)
_RAY_RUNTIME_ENV_REMOTE = _build_remote_runtime_env(_RAYLIGHT_MODULE_PATH, _COMFY_ROOT_PATH)
_LOCAL_CLUSTER_ADDRESSES = {None, "", "local", "LOCAL"}


def _quant_metadata_checker(unet_path: str) -> bool:
    try:
        from safetensors import safe_open
    except Exception:
        return False

    try:
        with safe_open(unet_path, framework="pt", device="cpu") as f:
            metadata = f.metadata() or {}
            if "_quantization_metadata" in metadata:
                return True
            return any(key.endswith(".comfy_quant") or key.endswith(".scaled_fp8") or key == "scaled_fp8" for key in f.keys())
    except Exception:
        return False


def _effective_parallel_degree(value: int | None) -> int:
    if value is None:
        return 1
    value = int(value)
    return 1 if value <= 0 else value


def _normalize_grouped_inputs(values: list, expected_length: int, label: str):
    if len(values) == expected_length:
        return values
    if len(values) == 1:
        return values * expected_length
    if len(values) > expected_length:
        return values[:expected_length]
    raise ValueError(f"{label} must provide 1 item or at least {expected_length} items, got {len(values)}")


def _collect_grouped_results(results: list, expected_length: int, label: str):
    grouped_results = {}
    for result in results:
        if result is None:
            continue
        dp_rank = int(result["dp_rank"])
        if dp_rank in grouped_results:
            raise RuntimeError(f"{label} produced multiple outputs for dp_rank {dp_rank}")
        grouped_results[dp_rank] = result["result"]

    missing = [dp_rank for dp_rank in range(expected_length) if dp_rank not in grouped_results]
    if missing:
        raise RuntimeError(f"{label} missing outputs for dp_rank {missing}")

    return [grouped_results[dp_rank] for dp_rank in range(expected_length)]


def _validate_unified_parallel_setup(parallel_dict: dict[str, Any], group_infos: list[dict[str, Any]], label: str):
    ulysses_degree = _effective_parallel_degree(parallel_dict.get("ulysses_degree"))
    ring_degree = _effective_parallel_degree(parallel_dict.get("ring_degree"))
    cfg_degree = _effective_parallel_degree(parallel_dict.get("cfg_degree"))
    dp_degree = max(int(info.get("dp_degree", 1)) for info in group_infos) if group_infos else 1
    effective_parallel_size = ulysses_degree * ring_degree * cfg_degree * dp_degree

    if effective_parallel_size <= 1:
        raise ValueError(
            f"{label} requires an active unified parallel topology with effective degree > 1. "
            f"Got ulysses={ulysses_degree}, ring={ring_degree}, cfg={cfg_degree}, dp={dp_degree}. "
            "Use DPKSampler for pure DP or single-worker execution."
        )

    if not parallel_dict.get("is_xdit"):
        raise ValueError(
            f"{label} requires xFuser unified topology to be active. "
            f"Got ulysses={ulysses_degree}, ring={ring_degree}, cfg={cfg_degree}, dp={dp_degree}, "
            f"is_xdit={parallel_dict.get('is_xdit')}. "
            "DP-only execution should use DPKSampler."
        )


class RayInitializer:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "ray_cluster_address": (
                    "STRING",
                    {
                        "default": "local",
                        "tooltip": "Ray cluster address. Use `local` for one machine, or a Ray head address for a remote cluster.",
                    },
                ),
                "ray_cluster_namespace": (
                    "STRING",
                    {"default": "default", "tooltip": "Ray namespace used to isolate this session from other Ray jobs."},
                ),
                "GPU": ("INT", {"default": 2, "tooltip": "How many GPUs / Ray workers to launch."}),
                "ulysses_degree": (
                    "INT",
                    {"default": 2, "tooltip": "Sequence parallel degree for Ulysses. Set above 1 to split sequence work across GPUs."},
                ),
                "ring_degree": (
                    "INT",
                    {
                        "default": 1,
                        "tooltip": "Ring attention degree. Usually leave at 1 unless you are intentionally testing ring parallelism.",
                    },
                ),
                "cfg_degree": (
                    "INT",
                    {"default": 1, "tooltip": "CFG parallel degree. `2` splits conditional and unconditional passes across GPUs."},
                ),
                "dp_degree": (
                    "INT",
                    {
                        "default": 1,
                        "min": 0,
                        "tooltip": "Data-parallel degree. Just use 1 or leave 0 when using Unified Parallel Sampler to auto use the remaining GPUs after ulysses/ring/cfg.",
                    },
                ),
                "sync_ulysses": (
                    "BOOLEAN",
                    {
                        "default": False,
                        "tooltip": "Force a more synchronized Ulysses path. Can help with some VRAM spikes, but may be slower.",
                    },
                ),
                "clear_vram_after_sampling": (
                    "BOOLEAN",
                    {
                        "default": False,
                        "tooltip": "Release Ray worker VRAM after sampling so regular Comfy nodes can use the GPU.",
                    },
                ),
                "FSDP": ("BOOLEAN", {"default": False, "tooltip": "Enable FSDP weight sharding across GPUs."}),
                "FSDP_CPU_OFFLOAD": (
                    "BOOLEAN",
                    {"default": False, "tooltip": "When FSDP is on, offload inactive model shards to CPU RAM."},
                ),
                "XFuser_attention": (
                    [member.name for member in AttnType] + ["COMFY_KITCHEN_INT8"],
                    {"default": "TORCH_FLASH", "tooltip": "Attention backend used by xFuser-enabled execution."},
                ),
                "skip_comm_test": (
                    "BOOLEAN",
                    {
                        "default": False,
                        "tooltip": "Skip the startup NCCL communication test. Faster startup, but distributed issues are caught later.",
                    },
                ),
                "use_mmap": (
                    "BOOLEAN",
                    {
                        "default": False,
                        "tooltip": "Use mmap-backed safetensor loading. This can reduce RAM spikes during model load, especially for large checkpoints.",
                    },
                ),
            },
        }

    RETURN_TYPES = ("RAY_ACTORS_INIT",)
    RETURN_NAMES = ("ray_actors_init",)

    FUNCTION = "spawn_actor"
    CATEGORY = "Raylight"

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        #Dead workers must re-run the initializer, not be served from cache: every
        #loader and sampler below holds its handles.
        return worker_epoch()

    def spawn_actor(
        self,
        ray_cluster_address: str,
        ray_cluster_namespace: str,
        GPU: int,
        ulysses_degree: int,
        ring_degree: int,
        cfg_degree: int,
        dp_degree: int,
        sync_ulysses: bool,
        clear_vram_after_sampling: bool,
        FSDP: bool,
        FSDP_CPU_OFFLOAD: bool,
        XFuser_attention: str,
        skip_comm_test: bool = True,
        use_mmap: bool = True,
        GPU_SELECT: str = "",
        ray_object_store_gb: float = 2.0,
        ray_dashboard_address: str = "None",
        torch_dist_address: str = "None",
        worker_options=None,
        worker_vram_headroom: float = -1.0,
        worker_reserve_vram: float = -1.0,
        worker_pinned_memory: bool = False,
        parallel_quant_load: bool = False,
        collective_timeout_minutes: float = 1.0,
        numa_bind: bool = False,
    ):
        # THIS IS PYTORCH DIST ADDRESS
        # (TODO) Change so it can be use in cluster of nodes. but it is long waaaaay down in the priority list
        # os.environ['TORCH_CUDA_ARCH_LIST'] = ""
        if torch_dist_address != "None":
            torch_host, torch_port = torch_dist_address.rsplit(":", 1)
            os.environ.setdefault("MASTER_ADDR", torch_host)
            os.environ.setdefault("MASTER_PORT", torch_port)
        else:
            torch_host, torch_port = "127.0.0.1", "29500"
            os.environ.setdefault("MASTER_ADDR", torch_host)
            os.environ.setdefault("MASTER_PORT", torch_port)

        # HF Tokenizer warning when forking
        os.environ["TOKENIZERS_PARALLELISM"] = "false"
        _monkey()

        world_size = GPU
        effective_ulysses_degree = ulysses_degree
        effective_ring_degree = ring_degree

        selected_gpus = _parse_gpu_select(GPU_SELECT)
        if selected_gpus is None:
            max_world_size = torch.cuda.device_count()
        else:
            visible_gpu_count = torch.cuda.device_count()
            invalid = [gpu_idx for gpu_idx in selected_gpus if gpu_idx >= visible_gpu_count]
            if invalid:
                raise ValueError(f"GPU_SELECT contains GPU index outside visible range 0-{visible_gpu_count - 1}: {invalid}")
            max_world_size = len(selected_gpus)
        if world_size > max_world_size:
            raise ValueError(f"Too many gpus: requested {world_size} but only {max_world_size} selected/visible")
        if world_size == 0:
            raise ValueError("Num of cuda/cudalike device is 0")
        if world_size < effective_ulysses_degree * effective_ring_degree * cfg_degree:
            raise ValueError(
                f"ERROR, num_gpus: {world_size}, is lower than "
                f"ulysses_degree={effective_ulysses_degree} x ring_degree={effective_ring_degree} x {cfg_degree=}"
            )
        if cfg_degree > 2:
            raise ValueError("CFG batch only can be divided into 2 degree of parallelism, since its dimension is only 2")
        if dp_degree < 0:
            raise ValueError("dp_degree cannot be negative")
        if FSDP:
            if dp_degree < 1:
                raise ValueError("dp_degree must be >= 1 when FSDP is enabled")
            if GPU % dp_degree != 0:
                raise ValueError(f"GPU count ({GPU}) must be evenly divisible by dp_degree ({dp_degree})")
        parallel = XFuserParallelConfig(data_parallel_degree=max(dp_degree, 1))

        if ulysses_degree > 0 or ring_degree > 0 or cfg_degree > 0:
            model_parallel_size = effective_ulysses_degree * effective_ring_degree * cfg_degree
            if model_parallel_size == 0:
                raise ValueError(f"""ERROR, parallel product of ulysses_degree={effective_ulysses_degree} x ring_degree={effective_ring_degree} x {cfg_degree=} is 0.
                 Please make sure to set any parallel degree to be greater than 0,
                 or switch into DPKSampler and set 0 to all parallel degree""")
            if world_size % model_parallel_size != 0:
                raise ValueError(
                    "GPU count must be divisible by ulysses_degree x ring_degree x cfg_degree: "
                    f"{world_size} is not divisible by {effective_ulysses_degree} x {effective_ring_degree} x {cfg_degree}"
                )
            auto_dp_degree = world_size // model_parallel_size
            effective_dp_degree = auto_dp_degree if dp_degree == 0 else dp_degree
            if world_size != model_parallel_size * effective_dp_degree:
                raise ValueError(
                    "GPU count must equal dp_degree x ulysses_degree x ring_degree x cfg_degree: "
                    f"{world_size} != {effective_dp_degree} x {effective_ulysses_degree} x {effective_ring_degree} x {cfg_degree}"
                )
            parallel = XFuserParallelConfig(
                enabled=True, ulysses_degree=effective_ulysses_degree,
                ring_degree=effective_ring_degree, cfg_degree=cfg_degree,
                data_parallel_degree=effective_dp_degree,
            )

        worker_config = RayWorkerConfig(
            parallel=parallel, attention_backend=XFuser_attention,
            sync_ulysses=sync_ulysses, fsdp_enabled=FSDP, fsdp_cpu_offload=FSDP_CPU_OFFLOAD,
            use_mmap=use_mmap, clear_vram_after_sampling=clear_vram_after_sampling,
            selected_gpus=selected_gpus,
            model_options=worker_options or ModelOptions(),
            pinned_memory=worker_pinned_memory,
            vram_headroom=comfy_args.vram_headroom if worker_vram_headroom < 0 else worker_vram_headroom,
            reserve_vram=comfy_args.reserve_vram if worker_reserve_vram < 0 else worker_reserve_vram,
            collective_timeout_minutes=collective_timeout_minutes,
            numa_bind=numa_bind,
        )
        config = RaylightConfig(loading=LoadingOptions(parallel_quant_load=parallel_quant_load), worker=worker_config)
        if worker_config.attention_backend == "COMFY_KITCHEN_INT8" and worker_config.parallel.ring_degree != 1:
            raise ValueError("Comfy Kitchen INT8 requires ring_degree=1.")

        if ray_dashboard_address != "None":
            dashboard_host, dashboard_port = ray_dashboard_address.rsplit(":", 1)
            dashboard_port = int(dashboard_port)
            enable_dashboard = True
        else:
            dashboard_host, dashboard_port = "127.0.0.1", None
            enable_dashboard = False

        ray_object_store_gb = int(ray_object_store_gb * 1024**3)
        runtime_env_base = deepcopy(_RAY_RUNTIME_ENV_LOCAL)
        if ray_cluster_address not in _LOCAL_CLUSTER_ADDRESSES:
            runtime_env_base = deepcopy(_RAY_RUNTIME_ENV_REMOTE)

        if selected_gpus is not None:
            # Adapted from avtc's Ray GPU visibility restriction idea.
            runtime_env_base.setdefault("env_vars", {})["CUDA_VISIBLE_DEVICES"] = ",".join(str(gpu_idx) for gpu_idx in selected_gpus)

        _inject_worker_cli_args(runtime_env_base, config.worker)

        # the workers find the progress board by this name; each cluster gets its own
        board_name = progress.new_board_name()
        runtime_env_base.setdefault("env_vars", {})[progress.BOARD_ENV] = board_name

        if ray_cluster_address in _LOCAL_CLUSTER_ADDRESSES:
            _configure_raylight_ray_tmpdir(runtime_env_base)

        # Bind these before the shutdown/cleanup calls below: the except
        # block reads them, and an error inside ray.shutdown() would otherwise
        # turn the handler itself into an UnboundLocalError that hides the
        # real failure.
        original_cuda_visible_devices = os.environ.get("CUDA_VISIBLE_DEVICES")
        restricted_cuda_visible_devices = runtime_env_base.get("env_vars", {}).get("CUDA_VISIBLE_DEVICES")
        try:
            # Shut down so if comfy user try another workflow it will not cause error
            ray.shutdown()
            _wait_for_ray_workers_to_exit()
            _cleanup_ray_temp()
            if restricted_cuda_visible_devices is not None:
                os.environ["CUDA_VISIBLE_DEVICES"] = restricted_cuda_visible_devices
            try:
                ray.init(
                    ray_cluster_address,
                    namespace=ray_cluster_namespace,
                    runtime_env=deepcopy(runtime_env_base),
                    object_store_memory=ray_object_store_gb,
                    include_dashboard=enable_dashboard,
                    dashboard_host=dashboard_host,
                    dashboard_port=dashboard_port,
                )
            finally:
                if restricted_cuda_visible_devices is not None:
                    if original_cuda_visible_devices is not None:
                        os.environ["CUDA_VISIBLE_DEVICES"] = original_cuda_visible_devices
                    else:
                        os.environ.pop("CUDA_VISIBLE_DEVICES", None)
        except Exception as e:
            ray.shutdown()
            _cleanup_ray_temp()
            if restricted_cuda_visible_devices is not None:
                os.environ["CUDA_VISIBLE_DEVICES"] = restricted_cuda_visible_devices
            try:
                ray.init(runtime_env=deepcopy(runtime_env_base))
            finally:
                if restricted_cuda_visible_devices is not None:
                    if original_cuda_visible_devices is not None:
                        os.environ["CUDA_VISIBLE_DEVICES"] = original_cuda_visible_devices
                    else:
                        os.environ.pop("CUDA_VISIBLE_DEVICES", None)
            raise RuntimeError(f"Ray connection failed: {e}")

        progress.create_board(board_name)

        if not skip_comm_test:
            print("Running NCCL communication test...")
            ray_nccl_tester(world_size, config.worker.collective_timeout_minutes)
        else:
            print("Skipping NCCL test (skip_comm_test=True)")
        ray_actor_fn = make_ray_actor_fn(world_size, config)
        ray_actors = ray_actor_fn()
        _record_spawned_workers(ray_actors)
        return ([ray_actors, ray_actor_fn],)


class RayInitializerAdvanced(RayInitializer):
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "ray_cluster_address": (
                    "STRING",
                    {
                        "default": "local",
                        "tooltip": "Ray cluster address. Use `local` for one machine, or a Ray head address for a remote cluster.",
                    },
                ),
                "ray_cluster_namespace": (
                    "STRING",
                    {"default": "default", "tooltip": "Ray namespace used to isolate this session from other Ray jobs."},
                ),
                "GPU": ("INT", {"default": 2, "tooltip": "How many GPUs / Ray workers to launch."}),
                "GPU_SELECT": (
                    "STRING",
                    {
                        "default": "",
                        "tooltip": "GPU indices for Ray workers. Use comma separated values like 0,1,2 to limit Ray to those GPUs, or leave empty to use all visible GPUs. Useful if you want to reserve GPU 0 for CLIP or VAE.",
                    },
                ),
                "ulysses_degree": (
                    "INT",
                    {"default": 2, "tooltip": "Sequence parallel degree for Ulysses. Set above 1 to split sequence work across GPUs."},
                ),
                "ring_degree": (
                    "INT",
                    {
                        "default": 1,
                        "tooltip": "Ring attention degree. Usually leave at 1 unless you are intentionally testing ring parallelism.",
                    },
                ),
                "clear_vram_after_sampling": (
                    "BOOLEAN",
                    {
                        "default": False,
                        "tooltip": "Release Ray worker VRAM after sampling so regular Comfy nodes can use the GPU.",
                    },
                ),
                "cfg_degree": (
                    "INT",
                    {"default": 1, "tooltip": "CFG parallel degree. `2` splits conditional and unconditional passes across GPUs."},
                ),
                "dp_degree": (
                    "INT",
                    {
                        "default": 1,
                        "min": 0,
                        "tooltip": "Data-parallel degree. Default 1 keeps the legacy layout. Leave 0 when using Unified Parallel Sampler to auto use the remaining GPUs after ulysses/ring/cfg.",
                    },
                ),
                "sync_ulysses": (
                    "BOOLEAN",
                    {
                        "default": False,
                        "tooltip": "Force a more synchronized Ulysses path. Can help with some VRAM spikes, but may be slower.",
                    },
                ),
                "FSDP": ("BOOLEAN", {"default": False, "tooltip": "Enable FSDP weight sharding across GPUs."}),
                "FSDP_CPU_OFFLOAD": (
                    "BOOLEAN",
                    {"default": False, "tooltip": "When FSDP is on, offload inactive model shards to CPU RAM."},
                ),
                "XFuser_attention": (
                    [member.name for member in AttnType] + ["COMFY_KITCHEN_INT8"],
                    {"default": "TORCH_FLASH", "tooltip": "Attention backend used by xFuser-enabled execution."},
                ),
                "skip_comm_test": (
                    "BOOLEAN",
                    {
                        "default": False,
                        "tooltip": "Skip the startup NCCL communication test. Faster startup, but distributed issues are caught later.",
                    },
                ),
                "use_mmap": (
                    "BOOLEAN",
                    {
                        "default": False,
                        "tooltip": "Use mmap-backed safetensor loading. This can reduce RAM spikes during model load, especially for large checkpoints.",
                    },
                ),
            },
            "optional": {
                "ray_object_store_gb": (
                    "FLOAT",
                    {
                        "default": 2.0,
                        "tooltip": "Ray object-store size in GB. Usually the default is enough unless you move large tensors through Ray.",
                    },
                ),
                "ray_dashboard_address": (
                    "STRING",
                    {"default": "None", "tooltip": "Optional Ray dashboard bind address like `127.0.0.1:8265` for monitoring."},
                ),
                "torch_dist_address": (
                    "STRING",
                    {
                        "default": "127.0.0.1:29500",
                        "tooltip": "Torch distributed master address used by worker-side NCCL init. Restart ComfyUI if you change it.",
                    },
                ),
                "worker_options": (
                    "RAY_MODEL_OPTIONS",
                    {"tooltip": "Optional RayWorker Minimax Option settings for H3 precision and MLP chunking."},
                ),
                "worker_vram_headroom": ("FLOAT", {"default": -1.0, "min": -1.0, "max": 64.0, "step": 0.5, "tooltip": "Worker VRAM headroom in GB. -1 inherits the server setting."}),
                "worker_reserve_vram": ("FLOAT", {"default": -1.0, "min": -1.0, "max": 64.0, "step": 0.5, "tooltip": "Worker reserved VRAM in GB. -1 inherits the server setting."}),
                "worker_pinned_memory": ("BOOLEAN", {"default": False}),
                "parallel_quant_load": ("BOOLEAN", {"default": False, "tooltip": "Load quantized worker models concurrently. Increases peak host RAM."}),
                "collective_timeout_minutes": ("FLOAT", {"default": 1.0, "min": 0.01, "max": 60.0, "step": 0.5}),
                "numa_bind": (
                    "BOOLEAN",
                    {
                        "default": False,
                        "tooltip": "Bind each worker to the NUMA node its GPU is attached to. CPU affinity is intersected with the inherited affinity and host memory placement is preferred, not strict. Linux only, best effort.",
                    },
                ),
            },
        }

    RETURN_TYPES = ("RAY_ACTORS_INIT",)
    RETURN_NAMES = ("ray_actors_init",)

    FUNCTION = "spawn_actor"
    CATEGORY = "Raylight"


class RayUNETLoader:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "unet_name": (folder_paths.get_filename_list("diffusion_models") + folder_paths.get_filename_list("checkpoints"),),
                "weight_dtype": (
                    [
                        "default",
                        "fp8_e4m3fn",
                        "fp8_e4m3fn_fast",
                        "fp8_e5m2",
                        "bf16",
                        "fp16",
                    ],
                ),
                "ray_actors_init": (
                    "RAY_ACTORS_INIT",
                    {"tooltip": "Ray Actor to submit the model into"},
                ),
            },
            "optional": {"lora": ("RAY_LORA", {"default": None})},
        }

    RETURN_TYPES = ("RAY_ACTORS",)
    RETURN_NAMES = ("ray_actors",)
    FUNCTION = "load_ray_unet"

    CATEGORY = "Raylight"

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        #Re-run once the workers have been retired, so ensure_fresh_actors gets
        #the chance to respawn them instead of the graph reusing dead handles.
        return actor_generation()

    @ray_model_loader
    def load_ray_unet(self, ray_actors_init, unet_name, weight_dtype, lora=None):
        ray_actors, gpu_actors, parallel_dict = ensure_fresh_actors(ray_actors_init)
        _free_host_models_if_contended(ray_actors)

        model_options = {}
        if weight_dtype == "fp8_e4m3fn":
            model_options["dtype"] = torch.float8_e4m3fn
        elif weight_dtype == "fp8_e4m3fn_fast":
            model_options["dtype"] = torch.float8_e4m3fn
            model_options["fp8_optimizations"] = True
        elif weight_dtype == "fp8_e5m2":
            model_options["dtype"] = torch.float8_e5m2
        elif weight_dtype == "bf16":
            model_options["dtype"] = torch.bfloat16
        elif weight_dtype == "fp16":
            model_options["dtype"] = torch.float16

        try:
            unet_path = folder_paths.get_full_path_or_raise("diffusion_models", unet_name)
        except:
            unet_path = folder_paths.get_full_path_or_raise("checkpoints", unet_name)

        ray_actors = {**ray_actors, "model_request": ("unet", unet_path, model_options, lora)}

        loaded_futures = []
        patched_futures = []

        for actor in gpu_actors:
            loaded_futures.append(actor.set_lora_list.remote(lora))
        ray.get(loaded_futures)
        loaded_futures = []

        parallel_dict["is_quant"] = _quant_metadata_checker(unet_path)
        for actor in gpu_actors:
            loaded_futures.append(actor.set_quantized.remote(parallel_dict["is_quant"]))
        ray.get(loaded_futures)
        loaded_futures = []

        if all(ray.get([actor.check_model_loaded.remote(unet_path, model_options) for actor in gpu_actors])):
            return (ray_actors,)

        if parallel_dict["is_fsdp"] is True:
            num_replicas = parallel_dict.get("dp_degree", 1)
            shard_size = parallel_dict.get("shard_size", len(gpu_actors))

            if num_replicas <= 1:
                # Single replica — all GPUs share one FSDP-sharded model
                if parallel_dict["is_quant"] is False:
                    worker0 = ray.get_actor("RayWorker:0")
                    ray.get(worker0.load_unet.remote(unet_path, model_options=model_options))
                    meta_model = ray.get(worker0.get_meta_model.remote())

                    for actor in gpu_actors:
                        if actor != worker0:
                            loaded_futures.append(actor.set_meta_model.remote(meta_model, unet_path, model_options))

                    ray.get(loaded_futures)
                    loaded_futures = []

                    for actor in gpu_actors:
                        loaded_futures.append(actor.set_state_dict.remote())

                else:
                    for actor in gpu_actors:
                        future = actor.load_unet.remote(unet_path, model_options=model_options)
                        if ray_actors["config"].loading.parallel_quant_load:
                            loaded_futures.append(future)
                        else:
                            ray.get(future)

            else:
                # Multiple replicas — load model per group
                for group_id in range(num_replicas):
                    group_actors = gpu_actors[group_id * shard_size : (group_id + 1) * shard_size]

                    if parallel_dict["is_quant"] is False:
                        rank0_name = f"RayWorker:{group_id}_0"
                        worker0 = ray.get_actor(rank0_name)
                        ray.get(worker0.load_unet.remote(unet_path, model_options=model_options))
                        meta_model = ray.get(worker0.get_meta_model.remote())

                        for actor in group_actors:
                            if actor != worker0:
                                loaded_futures.append(actor.set_meta_model.remote(meta_model, unet_path, model_options))

                        ray.get(loaded_futures)
                        loaded_futures = []

                        for actor in group_actors:
                            loaded_futures.append(actor.set_state_dict.remote())

                    else:
                        for actor in group_actors:
                            future = actor.load_unet.remote(unet_path, model_options=model_options)
                            if ray_actors["config"].loading.parallel_quant_load:
                                loaded_futures.append(future)
                            else:
                                ray.get(future)

            ray.get(loaded_futures)
            loaded_futures = []
        else:
            for actor in gpu_actors:
                loaded_futures.append(actor.load_unet.remote(unet_path, model_options=model_options))
            ray.get(loaded_futures)
            loaded_futures = []

        for actor in gpu_actors:
            patched_futures.append(actor.patch_model_options.remote())
            if parallel_dict["is_xdit"]:
                if (parallel_dict["ulysses_degree"]) > 1 or (parallel_dict["ring_degree"] > 1):
                    patched_futures.append(actor.patch_usp.remote())
                if parallel_dict["cfg_degree"] > 1:
                    patched_futures.append(actor.patch_cfg.remote())

        ray.get(patched_futures)

        return (ray_actors,)


class RayLoraLoader:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "lora_name": (
                    folder_paths.get_filename_list("loras"),
                    {"tooltip": "The name of the LoRA."},
                ),
                "strength_model": (
                    "FLOAT",
                    {
                        "default": 1.0,
                        "min": -100.0,
                        "max": 100.0,
                        "step": 0.01,
                        "tooltip": "How strongly to modify the diffusion model. This value can be negative.",
                    },
                ),
            },
            "optional": {"prev_ray_lora": ("RAY_LORA", {"default": None})},
        }

    RETURN_TYPES = ("RAY_LORA",)
    RETURN_NAMES = ("ray_lora",)
    FUNCTION = "load_lora"
    CATEGORY = "Raylight"

    def load_lora(self, lora_name, strength_model, prev_ray_lora=None):
        loras_list = []

        if strength_model == 0.0:
            if prev_ray_lora is not None:
                loras_list.extend(prev_ray_lora)
            return (loras_list,)

        lora_path = folder_paths.get_full_path_or_raise("loras", lora_name)
        lora = {
            "path": lora_path,
            "strength_model": strength_model,
        }

        if prev_ray_lora is not None:
            loras_list.extend(prev_ray_lora)

        loras_list.append(lora)
        return (loras_list,)


class XFuserKSamplerAdvanced:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "add_noise": (["enable", "disable"],),
                "noise_seed": (
                    "INT",
                    {
                        "default": 0,
                        "min": 0,
                        "max": 0xFFFFFFFFFFFFFFFF,
                        "control_after_generate": True,
                    },
                ),
                "steps": ("INT", {"default": 20, "min": 1, "max": 10000}),
                "cfg": (
                    "FLOAT",
                    {
                        "default": 8.0,
                        "min": 0.0,
                        "max": 100.0,
                        "step": 0.1,
                        "round": 0.01,
                    },
                ),
                "sampler_name": (comfy.samplers.KSampler.SAMPLERS,),
                "scheduler": (comfy.samplers.KSampler.SCHEDULERS,),
                "ray_actors": (
                    "RAY_ACTORS",
                    {"tooltip": "Ray Actor to submit the model into"},
                ),
                "positive": ("CONDITIONING",),
                "negative": ("CONDITIONING",),
                "latent_image": ("LATENT",),
                "start_at_step": ("INT", {"default": 0, "min": 0, "max": 10000}),
                "end_at_step": ("INT", {"default": 10000, "min": 0, "max": 10000}),
                "return_with_leftover_noise": (["disable", "enable"],),
                "denoise": (
                    "FLOAT",
                    {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01},
                ),
            }
        }

    RETURN_TYPES = ("LATENT", "RAY_ACTORS")
    RETURN_NAMES = ("latent", "ray_actors")
    FUNCTION = "ray_sample"

    CATEGORY = "Raylight"

    def ray_sample(
        self,
        ray_actors,
        add_noise,
        noise_seed,
        steps,
        cfg,
        sampler_name,
        scheduler,
        positive,
        negative,
        latent_image,
        start_at_step,
        end_at_step,
        return_with_leftover_noise,
        denoise=1.0,
    ):
        ray_actors = prepare_ray_model(ray_actors)
        # Clean VRAM for preparation to load model
        gc.collect()
        comfy.model_management.unload_all_models()
        comfy.model_management.soft_empty_cache()
        force_full_denoise = True
        if return_with_leftover_noise == "enable":
            force_full_denoise = False
        disable_noise = False
        if add_noise == "disable":
            disable_noise = True

        gpu_actors = ray_actors["workers"]
        progress.reset_cancel()
        futures = [
            actor.common_ksampler.remote(
                noise_seed,
                steps,
                cfg,
                sampler_name,
                scheduler,
                positive,
                negative,
                latent_image,
                denoise=denoise,
                disable_noise=disable_noise,
                start_step=start_at_step,
                last_step=end_at_step,
                force_full_denoise=force_full_denoise,
                sampling_patches=ray_actors.get("sampling_patches", ()),
            )
            for actor in gpu_actors
        ]

        try:
            results = _gather_with_progress(futures, ray_actors)
        except (Exception, comfy.model_management.InterruptProcessingException) as exc:
            _clear_ray_worker_vram_after_sampling(ray_actors, force=True)
            _retire_actors_after_fatal(ray_actors, exc)
            raise
        _clear_ray_worker_vram_after_sampling(ray_actors)
        return (results[0][0], ray_actors)


class UnifiedParallelSampler:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "add_noise": (["enable", "disable"],),
                "steps": ("INT", {"default": 20, "min": 1, "max": 10000}),
                "cfg": (
                    "FLOAT",
                    {
                        "default": 8.0,
                        "min": 0.0,
                        "max": 100.0,
                        "step": 0.1,
                        "round": 0.01,
                    },
                ),
                "sampler_name": (comfy.samplers.KSampler.SAMPLERS,),
                "scheduler": (comfy.samplers.KSampler.SCHEDULERS,),
                "ray_actors": (
                    "RAY_ACTORS",
                    {"tooltip": "Ray Actor to submit the model into"},
                ),
                "noise_list": (
                    "NOISE",
                    {
                        "tooltip": "List of noise seeds for each xFuser data-parallel group. Use one item to share the same seed across all groups."
                    },
                ),
                "positive": ("CONDITIONING",),
                "negative": ("CONDITIONING",),
                "latent_image": ("LATENT",),
                "start_at_step": ("INT", {"default": 0, "min": 0, "max": 10000}),
                "end_at_step": ("INT", {"default": 10000, "min": 0, "max": 10000}),
                "return_with_leftover_noise": (["disable", "enable"],),
                "denoise": (
                    "FLOAT",
                    {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01},
                ),
            }
        }

    RETURN_TYPES = ("LATENT", "RAY_ACTORS")
    RETURN_NAMES = ("latent", "ray_actors")
    OUTPUT_IS_LIST = (True, False)
    INPUT_IS_LIST = True
    FUNCTION = "ray_sample"

    CATEGORY = "Raylight"

    def ray_sample(
        self,
        ray_actors,
        add_noise,
        noise_list,
        steps,
        cfg,
        sampler_name,
        scheduler,
        positive,
        negative,
        latent_image,
        start_at_step,
        end_at_step,
        return_with_leftover_noise,
        denoise=1.0,
    ):
        ray_actors = ray_actors[0]
        ray_actors = prepare_ray_model(ray_actors)
        add_noise = add_noise[0]
        steps = steps[0]
        cfg = cfg[0]
        sampler_name = sampler_name[0]
        scheduler = scheduler[0]
        start_at_step = start_at_step[0]
        end_at_step = end_at_step[0]
        return_with_leftover_noise = return_with_leftover_noise[0]
        denoise = denoise[0]

        gc.collect()
        comfy.model_management.unload_all_models()
        comfy.model_management.soft_empty_cache()
        force_full_denoise = True
        if return_with_leftover_noise == "enable":
            force_full_denoise = False
        disable_noise = False
        if add_noise == "disable":
            disable_noise = True

        gpu_actors = ray_actors["workers"]
        parallel_dict = ray.get(gpu_actors[0].get_parallel_dict.remote())
        group_infos = ray.get([actor.get_exec_group_info.remote() for actor in gpu_actors])
        _validate_unified_parallel_setup(parallel_dict, group_infos, "Unified Parallel Sampler")
        dp_degree = int(group_infos[0]["dp_degree"])
        noise_list = _normalize_grouped_inputs(noise_list, dp_degree, "noise_list")
        positive = _normalize_grouped_inputs(positive, dp_degree, "positive")
        negative = _normalize_grouped_inputs(negative, dp_degree, "negative")
        latent_image = _normalize_grouped_inputs(latent_image, dp_degree, "latent_image")
        progress.reset_cancel()
        futures = [
            actor.common_ksampler.remote(
                noise_list[group_info["dp_rank"]],
                steps,
                cfg,
                sampler_name,
                scheduler,
                positive[group_info["dp_rank"]],
                negative[group_info["dp_rank"]],
                latent_image[group_info["dp_rank"]],
                denoise=denoise,
                disable_noise=disable_noise,
                start_step=start_at_step,
                last_step=end_at_step,
                force_full_denoise=force_full_denoise,
                grouped_output=True,
                sampling_patches=ray_actors.get("sampling_patches", ()),
            )
            for actor, group_info in zip(gpu_actors, group_infos)
        ]

        try:
            results = _gather_with_progress(futures, ray_actors)
        except Exception as exc:
            _clear_ray_worker_vram_after_sampling(ray_actors, force=True)
            _retire_actors_after_fatal(ray_actors, exc)
            raise
        _clear_ray_worker_vram_after_sampling(ray_actors)
        results = _collect_grouped_results(results, dp_degree, "Unified Parallel Sampler")
        return (results, ray_actors)


class DPKSamplerAdvanced:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "add_noise": (["enable", "disable"],),
                "steps": ("INT", {"default": 20, "min": 1, "max": 10000}),
                "cfg": (
                    "FLOAT",
                    {
                        "default": 8.0,
                        "min": 0.0,
                        "max": 100.0,
                        "step": 0.1,
                        "round": 0.01,
                    },
                ),
                "sampler_name": (comfy.samplers.KSampler.SAMPLERS,),
                "scheduler": (comfy.samplers.KSampler.SCHEDULERS,),
                "ray_actors": (
                    "RAY_ACTORS",
                    {"tooltip": "Ray Actor to submit the model into"},
                ),
                "noise_list": ("NOISE", {"tooltip": "List of noise seeds for each GPU in data parallel mode"}),
                "positive": ("CONDITIONING",),
                "negative": ("CONDITIONING",),
                "latent_image": ("LATENT",),
                "start_at_step": ("INT", {"default": 0, "min": 0, "max": 10000}),
                "end_at_step": ("INT", {"default": 10000, "min": 0, "max": 10000}),
                "return_with_leftover_noise": (["disable", "enable"],),
                "denoise": (
                    "FLOAT",
                    {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01},
                ),
            }
        }

    RETURN_TYPES = ("LATENT", "RAY_ACTORS")
    RETURN_NAMES = ("latent", "ray_actors")
    OUTPUT_IS_LIST = (True, False)
    INPUT_IS_LIST = True
    FUNCTION = "ray_sample"

    CATEGORY = "Raylight"

    def ray_sample(
        self,
        ray_actors,
        add_noise,
        noise_list,
        steps,
        cfg,
        sampler_name,
        scheduler,
        positive,
        negative,
        latent_image,
        start_at_step,
        end_at_step,
        return_with_leftover_noise,
        denoise=1.0,
    ):
        ray_actors = ray_actors[0]
        ray_actors = prepare_ray_model(ray_actors)
        add_noise = add_noise[0]
        steps = steps[0]
        cfg = cfg[0]
        sampler_name = sampler_name[0]
        scheduler = scheduler[0]
        start_at_step = start_at_step[0]
        end_at_step = end_at_step[0]
        return_with_leftover_noise = return_with_leftover_noise[0]
        denoise = denoise[0]

        gpu_actors = ray_actors["workers"]
        parallel_dict = ray.get(gpu_actors[0].get_parallel_dict.remote())
        if parallel_dict["is_xdit"] is True:
            raise ValueError(
                """
            Data Parallel KSampler only supports FSDP or standard Data Parallel (DP).
            Please set both 'ulysses_degree' and 'ring_degree' to 0,
            or use the XFuser KSampler instead. More info on Raylight mode https://github.com/komikndr/raylight
            """
            )

        num_gpus = len(gpu_actors)
        # Replicate last latent to fill remaining slots, or truncate if too many
        if len(latent_image) < num_gpus:
            latent_image = latent_image + [latent_image[-1]] * (num_gpus - len(latent_image))
        elif len(latent_image) > num_gpus:
            latent_image = latent_image[:num_gpus]
        if len(positive) == 1:
            positive = positive * num_gpus
        if len(negative) == 1:
            negative = negative * num_gpus
        if len(noise_list) > num_gpus:
            noise_list = noise_list[:num_gpus]
        else:
            noise_list = [noise_list[0]] * num_gpus

        # Clean VRAM for preparation to load model
        gc.collect()
        comfy.model_management.unload_all_models()
        comfy.model_management.soft_empty_cache()
        force_full_denoise = True
        if return_with_leftover_noise == "enable":
            force_full_denoise = False
        disable_noise = False
        if add_noise == "disable":
            disable_noise = True

        # Each GPU gets its own noise/conditioning — decoupled from FSDP sharding
        progress.reset_cancel()
        futures = [
            actor.common_ksampler.remote(
                noise_list[i],
                steps,
                cfg,
                sampler_name,
                scheduler,
                positive[i],
                negative[i],
                latent_image[i],
                denoise=denoise,
                disable_noise=disable_noise,
                start_step=start_at_step,
                last_step=end_at_step,
                force_full_denoise=force_full_denoise,
                sampling_patches=ray_actors.get("sampling_patches", ()),
            )
            for i, actor in enumerate(gpu_actors)
        ]

        try:
            results = _gather_with_progress(futures, ray_actors)
        except Exception as exc:
            _clear_ray_worker_vram_after_sampling(ray_actors, force=True)
            _retire_actors_after_fatal(ray_actors, exc)
            raise
        _clear_ray_worker_vram_after_sampling(ray_actors)
        results = [result[0] for result in results]
        return (results, ray_actors)


class RayKill:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "ray_actors": ("RAY_ACTORS", {"tooltip": "Ray actors to shut down cleanly."}),
                "kill_mode": (
                    ["Kill Workers Only", "Kill Entire Cluster"],
                    {
                        "tooltip": "This terminal node function to cleanly shutdown worker or entire cluster, this is usefull if you want to switch to regular WF without restarting ComfyUI, or incase of error in Raylight",
                    },
                ),
            }
        }

    RETURN_TYPES = ()
    FUNCTION = "kill_ray"
    OUTPUT_NODE = True
    CATEGORY = "Raylight"

    def kill_ray(self, ray_actors, kill_mode):
        gpu_actors = ray_actors["workers"]
        futures = [actor.kill.remote() for actor in gpu_actors]
        try:
            ray.get(futures)
        except ray.exceptions.RayActorError:
            pass

        if kill_mode == "Kill Entire Cluster":
            ray.shutdown()
            _cleanup_ray_temp()

        return ()


class RayKillInit:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "ray_actors_init": ("RAY_ACTORS_INIT",),
            "kill_mode": (["Kill Workers Only", "Kill Entire Cluster"],),
        }}

    RETURN_TYPES = ()
    FUNCTION = "kill_ray"
    OUTPUT_NODE = True
    CATEGORY = "Raylight"

    def kill_ray(self, ray_actors_init, kill_mode):
        ray_actors, _ = ray_actors_init
        return RayKill().kill_ray(ray_actors, kill_mode)


# Credit to : https://github.com/yolain/ComfyUI-Easy-Use
# I copied this for packaging sake.
class RayCleanVRAMUsed:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "anything": (any_type, {"tooltip": "Frees VRAM owned by the ComfyUI process, then passes this value through."}),
            }
        }

    RETURN_TYPES = (any_type,)
    RETURN_NAMES = ("output",)
    FUNCTION = "clean_vram"
    OUTPUT_NODE = True
    CATEGORY = "Raylight"

    def clean_vram(self, anything):
        gc.collect()
        comfy.model_management.unload_all_models()
        comfy.model_management.soft_empty_cache()
        return (anything,)


class RayControlNetLoader:
    """Load a ControlNet model into all Ray workers.

    Works like the standard ControlNetLoader but loads the model on each
    worker's GPU from disk, avoiding Ray serialization of multi-GB weights.
    Returns a lightweight reference that RayControlNetApply uses.

    Conditioning retains the selected model path so cached branches restore
    the correct ControlNet and VAE before sampling.
    """

    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "ray_actors": ("RAY_ACTORS",),
                "control_net_name": (folder_paths.get_filename_list("controlnet"),),
            }
        }

    RETURN_TYPES = ("RAY_CONTROL_NET",)
    RETURN_NAMES = ("ray_control_net",)
    FUNCTION = "load_controlnet"
    CATEGORY = "Raylight"

    def load_controlnet(self, ray_actors, control_net_name):
        controlnet_path = folder_paths.get_full_path_or_raise("controlnet", control_net_name)

        # Validate the ControlNet loads in the main process first
        import comfy.controlnet as comfy_controlnet

        controlnet = comfy_controlnet.load_controlnet(controlnet_path)
        if controlnet is None:
            raise RuntimeError(f"Invalid ControlNet file: {control_net_name}")
        del controlnet
        gc.collect()

        # Send the path to all workers — each loads from disk independently
        gpu_actors = ray_actors["workers"]
        futures = [actor.load_controlnet.remote(controlnet_path) for actor in gpu_actors]
        results = ray.get(futures)
        if not all(results):
            raise RuntimeError(f"Failed to load ControlNet on one or more workers: {control_net_name}")

        return (controlnet_path,)


class RayControlNetApply:
    """Apply a Ray-loaded ControlNet to conditioning.

    Works like ApplyControlNet but uses a lightweight reference instead of
    embedding the full model in the conditioning data.  The workers restore
    the real ControlNet from their local cache during sampling.
    """

    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "positive": ("CONDITIONING",),
                "negative": ("CONDITIONING",),
                "ray_control_net": ("RAY_CONTROL_NET",),
                "image": ("IMAGE",),
                "strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 10.0, "step": 0.01}),
                "start_percent": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.001}),
                "end_percent": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.001}),
            },
            "optional": {
                "ray_vae": ("RAY_VAE",),
            },
        }

    RETURN_TYPES = ("CONDITIONING", "CONDITIONING")
    RETURN_NAMES = ("positive", "negative")
    FUNCTION = "apply_controlnet"
    CATEGORY = "Raylight"

    def apply_controlnet(self, positive, negative, ray_control_net, image, strength,
                         start_percent, end_percent, ray_vae=None, extra_concat=None):
        from .distributed_worker.ray_worker_controlnet import _RayControlNetRef

        if strength == 0:
            return (positive, negative)

        if extra_concat is None:
            extra_concat = []

        control_hint = image.movedim(-1, 1)
        cnets = {}

        out = []
        for conditioning in [positive, negative]:
            c = []
            for t in conditioning:
                d = t[1].copy()

                prev_cnet = d.get("control", None)
                if prev_cnet in cnets:
                    c_net = cnets[prev_cnet]
                else:
                    c_net = _RayControlNetRef(
                        strength=strength,
                        timestep_percent_range=(start_percent, end_percent),
                        cond_hint_original=control_hint,
                        extra_concat_orig=extra_concat,
                        needs_vae=(ray_vae is not None),
                        controlnet_path=ray_control_net,
                        vae_path=ray_vae,
                    )
                    if prev_cnet is not None:
                        c_net.set_previous_controlnet(prev_cnet)
                    cnets[prev_cnet] = c_net

                d["control"] = c_net
                d["control_apply_to_uncond"] = False
                n = [t[0], d]
                c.append(n)
            out.append(c)
        return (out[0], out[1])


class RayVAELoader:
    """Load a VAE model into all Ray workers.

    Loads the VAE on each worker's GPU from disk. Feeds the distributed decode,
    and RayControlNetApply when the ControlNet requires a VAE (e.g. for encoding
    the control image). The second output is the same VAE for nodes on the host,
    loaded there on demand.
    """

    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "ray_actors": ("RAY_ACTORS",),
                "vae_name": (folder_paths.get_filename_list("vae"),),
            }
        }

    RETURN_TYPES = ("RAY_VAE", "VAE")
    RETURN_NAMES = ("ray_vae", "vae")
    OUTPUT_TOOLTIPS = (
        "The VAE as loaded in the workers, for the distributed decode and Ray ControlNet.",
        "Host VAE for nodes such as a keyframe encoder. ComfyUI's RAM cache can trigger loading.",
    )
    FUNCTION = "load_vae"
    CATEGORY = "Raylight"

    def load_vae(self, ray_actors, vae_name):
        vae_path = folder_paths.get_full_path_or_raise("vae", vae_name)

        gpu_actors = ray_actors["workers"]
        ray.get([actor.ray_vae_loader.remote(vae_path) for actor in gpu_actors])

        return (vae_path, _LazyHostVAE(vae_name))


class _LazyHostVAE:
    """Load the host copy through ComfyUI when a node or the cache first accesses it."""

    def __init__(self, vae_name):
        self._vae_name = vae_name
        self._vae = None

    def _load(self):
        if self._vae is None:
            import nodes
            self._vae, = nodes.VAELoader().load_vae(self._vae_name)
        return self._vae

    def __getattr__(self, name):
        if name.startswith("_"):
            raise AttributeError(name)
        return getattr(self._load(), name)

    def __setattr__(self, name, value):
        # nodes replace parts of a VAE in place (vae.patcher = ...); those must
        # land on the loaded object the VAE's own methods read from
        if name.startswith("_"):
            object.__setattr__(self, name, value)
        else:
            setattr(self._load(), name, value)


class Noise_RandomNoise:
    def __init__(self, seed):
        self.seed = seed

    def generate_noise(self, input_latent):
        latent_image = input_latent["samples"]
        batch_inds = input_latent["batch_index"] if "batch_index" in input_latent else None
        return comfy.sample.prepare_noise(latent_image, self.seed, batch_inds)


class DPNoiseList:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                **{
                    f"noise_seed_{i}": (
                        "INT",
                        {
                            "default": 0,
                            "min": 0,
                            "max": 0xFFFFFFFFFFFFFFFF,
                            "control_after_generate": True,
                            "tooltip": f"Noise seed for GPU {i} in data parallel mode. Different seeds vary outputs across GPUs.",
                        },
                    )
                    for i in range(8)
                }
            }
        }

    RETURN_TYPES = ("NOISE",)
    OUTPUT_IS_LIST = (True,)
    FUNCTION = "get_noise"
    CATEGORY = "Raylight"

    def get_noise(self, **kwargs):
        noise_list = []
        for key, seed in kwargs.items():
            if key.startswith("noise_seed_"):
                noise_list.append(seed)
        return (noise_list,)


class DPConditioningList:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "positive_0": ("CONDITIONING",),
                "negative_0": ("CONDITIONING",),
            },
            "optional": {
                **{k: ("CONDITIONING",) for i in range(1, 8) for k in (f"positive_{i}", f"negative_{i}")},
            },
        }

    RETURN_TYPES = ("CONDITIONING", "CONDITIONING")
    RETURN_NAMES = ("positive", "negative")
    OUTPUT_IS_LIST = (True, True)
    FUNCTION = "assemble"
    CATEGORY = "Raylight"

    def assemble(self, positive_0, negative_0, **kwargs):
        positives = [positive_0]
        negatives = [negative_0]
        for i in range(1, 8):
            positives.append(kwargs.get(f"positive_{i}", positive_0))
            negatives.append(kwargs.get(f"negative_{i}", negative_0))
        return (positives, negatives)


class DPLatentList:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "latent_0": ("LATENT", {"tooltip": "Latent for GPU 0"}),
            },
            "optional": {
                **{f"latent_{i}": ("LATENT", {"tooltip": f"Latent for GPU {i}"}) for i in range(1, 8)},
            },
        }

    RETURN_TYPES = ("LATENT",)
    OUTPUT_IS_LIST = (True,)
    FUNCTION = "assemble"
    CATEGORY = "Raylight"

    def assemble(self, latent_0, **kwargs):
        latents = [latent_0]
        for i in range(1, 8):
            latents.append(kwargs.get(f"latent_{i}", latent_0))
        return (latents,)


class RayVAEDecodeDistributed:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "ray_actors": ("RAY_ACTORS", {"tooltip": "Ray Actor to submit the model into"}),
                "samples": ("LATENT", {"tooltip": "Latent samples to decode."}),
                "vae_name": (folder_paths.get_filename_list("vae"), {"tooltip": "VAE to use when ray_vae is not connected."}),
                "tile_size": (
                    "INT",
                    {
                        "default": 512,
                        "min": 64,
                        "max": 4096,
                        "step": 32,
                        "tooltip": "Tile size for spatial decoding. Larger tiles use more memory. H3 uses its native decode settings instead.",
                    },
                ),
                "overlap": (
                    "INT",
                    {"default": 64, "min": 0, "max": 4096, "step": 32, "tooltip": "Pixel overlap between spatial tiles. H3 uses its native decode settings instead."},
                ),
                "temporal_size": (
                    "INT",
                    {
                        "default": 64,
                        "min": 8,
                        "max": 4096,
                        "step": 4,
                        "tooltip": "Retained for workflow compatibility; unused. Stock H3 videos use native temporal chunks; other supported VAEs use spatial tiling.",
                    },
                ),
                "temporal_overlap": (
                    "INT",
                    {
                        "default": 8,
                        "min": 4,
                        "max": 4096,
                        "step": 4,
                        "tooltip": "Retained for workflow compatibility; unused. Stock H3 temporal overlap is set by the VAE.",
                    },
                ),
            },
            "optional": {
                "ray_vae": ("RAY_VAE", {"tooltip": "Connect Load VAE (Ray) to override vae_name."}),
            },
        }

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "ray_decode"

    CATEGORY = "Raylight"

    # -- Komikndr
    # By default VAE on comfy already "Parallelized" through tiling, so just distributed the tiling to other rank
    def ray_decode(self, ray_actors, vae_name, samples, tile_size, overlap=64, temporal_size=64, temporal_overlap=8, ray_vae=None):
        gpu_actors = ray_actors["workers"]
        if not gpu_actors:
            raise ValueError("Distributed VAE (Ray) requires at least one Ray worker.")
        vae_path = ray_vae if ray_vae is not None else folder_paths.get_full_path_or_raise("vae", vae_name)

        with _decode_session(ray_actors):
            for actor in gpu_actors:
                _gather_with_progress([actor.ray_vae_decode_load.remote(vae_path)], ray_actors, independent=True, progress_reader=lambda: None)
            decode_mode = _gather_with_progress(
                [gpu_actors[0].ray_vae_decode_mode.remote()], ray_actors, independent=True, progress_reader=lambda: None
            )[0]
            still = decode_mode == "temporal" and samples["samples"].shape[2] == 1
            if still and len(gpu_actors) > 1:
                # a still is one chunk; the stock decoder spreads its rows of tiles instead
                still = not _gather_with_progress(
                    [gpu_actors[0].ray_vae_decode_splits_by_rows.remote(1, len(gpu_actors))], ray_actors,
                    independent=True, progress_reader=lambda: None,
                )[0]
            if decode_mode == "native" or still:
                image = _gather_with_progress(
                    [gpu_actors[0].ray_vae_decode_native.remote(samples)], ray_actors,
                    independent=True, progress_reader=lambda: decode_progress.read(["native"]),
                )[0]
                return (image,)

            parts = [f"rank{i}" for i in range(len(gpu_actors))] + ["combine", "finalize"]
            if decode_mode == "temporal":
                futures = [
                    actor.ray_vae_decode_temporal_partial.remote(samples, job_rank=i, job_world_size=len(gpu_actors))
                    for i, actor in enumerate(gpu_actors)
                ]
                partials, statuses = zip(*futures)
                combined = gpu_actors[0].ray_vae_decode_temporal_combine.remote(*partials)
            else:
                futures = [
                    actor.ray_vae_decode_partial.remote(
                        samples, tile_size, overlap=overlap, temporal_size=temporal_size,
                        temporal_overlap=temporal_overlap, job_rank=i, job_world_size=len(gpu_actors),
                    )
                    for i, actor in enumerate(gpu_actors)
                ]
                partials, statuses = zip(*futures)
                combined = gpu_actors[0].ray_vae_decode_spatial_combine.remote(*partials)
            # Watch small status refs as well as the result, without fetching raw tiles.
            image = _gather_with_progress(
                [*statuses, combined], ray_actors, independent=True, progress_reader=lambda: decode_progress.read(parts)
            )[-1]
            return (image,)


class RayVAEDecodeAudio(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="RayVAEDecodeAudio",
            display_name="VAE Decode Audio (Ray)",
            category="Raylight",
            description="Decode audio on the last Ray worker using ComfyUI's native audio decoder.",
            inputs=[
                io.Custom("RAY_ACTORS").Input("ray_actors"),
                io.Latent.Input("samples", tooltip="An audio latent or a packed audio-video latent."),
                io.Combo.Input("vae_name", options=folder_paths.get_filename_list("vae")),
            ],
            outputs=[io.Audio.Output()],
        )

    @classmethod
    def execute(cls, ray_actors, samples, vae_name):
        workers = ray_actors["workers"]
        if not workers:
            raise ValueError("VAE Decode Audio (Ray) requires at least one Ray worker.")
        vae_path = folder_paths.get_full_path_or_raise("vae", vae_name)
        latent = samples["samples"]
        if latent.is_nested:
            latent = latent.unbind()[-1]
        audio_samples = {"samples": latent}
        if "sample_rate" in samples:
            audio_samples["sample_rate"] = samples["sample_rate"]

        with _decode_session(ray_actors):
            result = workers[-1].ray_audio_vae_decode.remote(vae_path, audio_samples)
            audio, = _gather_with_progress([result], ray_actors, independent=True, progress_reader=lambda: None)
        return io.NodeOutput(audio)


class RaySeedVR2VAEDecodeDistributed:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "ray_actors": ("RAY_ACTORS", {"tooltip": "Ray Actor to submit the model into"}),
                "samples": ("LATENT", {"tooltip": "SeedVR2 latent samples to decode."}),
                "vae_name": (folder_paths.get_filename_list("vae"), {"tooltip": "Name of the SeedVR2 VAE model."}),
                "tile_size": (
                    "INT",
                    {
                        "default": 512,
                        "min": 64,
                        "max": 4096,
                        "step": 32,
                        "tooltip": "Spatial tile size in output pixels. The complete temporal sequence stays on one worker.",
                    },
                ),
                "overlap": (
                    "INT",
                    {"default": 64, "min": 0, "max": 4096, "step": 32, "tooltip": "Spatial overlap in output pixels."},
                ),
            }
        }

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "ray_decode"
    CATEGORY = "Raylight"

    def ray_decode(self, ray_actors, vae_name, samples, tile_size, overlap=64):
        gpu_actors = ray_actors["workers"]
        if not gpu_actors:
            raise ValueError("SeedVR2 distributed decode requires at least one Ray worker.")
        vae_path = folder_paths.get_full_path_or_raise("vae", vae_name)
        with _decode_session(ray_actors):
            _gather_with_progress(
                [actor.ray_vae_decode_load.remote(vae_path) for actor in gpu_actors], ray_actors,
                independent=True, progress_reader=lambda: None,
            )
            futures = [
                actor.ray_seedvr2_vae_decode_partial.remote(
                    samples, tile_size, overlap=overlap, job_rank=i, job_world_size=len(gpu_actors),
                )
                for i, actor in enumerate(gpu_actors)
            ]
            partials, statuses = zip(*futures)
            combined = gpu_actors[0].ray_seedvr2_vae_decode_combine.remote(*partials)
            parts = [f"rank{i}" for i in range(len(gpu_actors))] + ["combine", "finalize"]
            image = _gather_with_progress(
                [*statuses, combined], ray_actors, independent=True, progress_reader=lambda: decode_progress.read(parts)
            )[-1]
            return (image,)


NODE_CLASS_MAPPINGS = {
    "XFuserKSamplerAdvanced": XFuserKSamplerAdvanced,
    "UnifiedParallelSampler": UnifiedParallelSampler,
    "DPKSamplerAdvanced": DPKSamplerAdvanced,
    "RayKill": RayKill,
    "RayKillInit": RayKillInit,
    "RayUNETLoader": RayUNETLoader,
    "RayLoraLoader": RayLoraLoader,
    "RayControlNetLoader": RayControlNetLoader,
    "RayControlNetApply": RayControlNetApply,
    "RayVAELoader": RayVAELoader,
    "RayCleanVRAMUsed": RayCleanVRAMUsed,
    "RayInitializer": RayInitializer,
    "RayInitializerAdvanced": RayInitializerAdvanced,
    "DPNoiseList": DPNoiseList,
    "DPConditioningList": DPConditioningList,
    "DPLatentList": DPLatentList,
    "RayVAEDecodeDistributed": RayVAEDecodeDistributed,
    "RayVAEDecodeAudio": RayVAEDecodeAudio,
    "RaySeedVR2VAEDecodeDistributed": RaySeedVR2VAEDecodeDistributed,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "XFuserKSamplerAdvanced": "XFuser KSampler (Advanced)",
    "UnifiedParallelSampler": "Unified Parallel Sampler (Advance)",
    "DPKSamplerAdvanced": "Data Parallel KSampler (Advanced)",
    "RayKill": "Kill Ray",
    "RayKillInit": "Kill Ray (from Init)",
    "RayUNETLoader": "Load Diffusion Model (Ray)",
    "RayLoraLoader": "Load Lora Model (Ray)",
    "RayControlNetLoader": "Load ControlNet (Ray)",
    "RayControlNetApply": "Apply ControlNet (Ray)",
    "RayVAELoader": "Load VAE (Ray)",
    "RayCleanVRAMUsed": "Clean VRAM Used (Raylight)",
    "RayInitializer": "Ray Init Actor",
    "RayInitializerAdvanced": "Ray Init Actor (Advanced)",
    "DPNoiseList": "Data Parallel Noise List",
    "DPConditioningList": "Data Parallel Conditioning List",
    "DPLatentList": "Data Parallel Latent List",
    "RayVAEDecodeDistributed": "Distributed VAE (Ray)",
    "RaySeedVR2VAEDecodeDistributed": "SeedVR2 VAE Decode Distributed (Ray)",
}
