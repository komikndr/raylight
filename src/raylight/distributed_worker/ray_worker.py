import os
import sys
import gc
import json
import logging
import contextlib
import functools
import socket
import inspect
import time
from datetime import timedelta

import psutil
import torch
import torch.distributed as dist
from torch.distributed.fsdp import FSDPModule
import ray
from xfuser.core.distributed import get_cfg_group

import comfy.patcher_extension as pe
from comfy import model_base, model_management, model_prefetch

from raylight.distributed_modules.usp import USPInjectRegistry
from raylight.diffusion_models.minimax.fp16_support import minimax_precision_loading
from raylight.distributed_modules.cfg import CFGParallelInjectRegistry
from raylight.distributed_worker.raylightworker_config_schema import RayWorkerConfig
from raylight.distributed_worker.parallel_group_manager import (
    collective_group_timeout,
    initialize_xfuser_parallel,
)
from raylight.distributed_worker.ray_worker_controlnet import (
    _prepare_control_models,
    _remap_conditioning_devices,
    _restore_controlnet_refs,
)
from raylight.distributed_worker.ray_worker_vae import (
    combine_dist_vae_partials,
    combine_seedvr2_vae_partials,
    load_vae_model,
    ray_vae_decode_finalize_impl,
    ray_vae_decode_native_impl,
    ray_vae_decode_partial_impl,
    ray_vae_decode_temporal_combine_impl,
    ray_vae_decode_temporal_partial_impl,
    ray_seedvr2_vae_decode_partial_impl,
    splits_by_rows,
    vae_decode_mode,
)
from raylight.distributed_worker.utils import Noise_EmptyNoise, Noise_RandomNoise, patch_ray_tqdm
from raylight.comfy_dist.quant_ops import patch_temp_fix_ck_ops
from raylight.numa import bind_to_gpu_node
from raylight import decode_progress
from ray.exceptions import RayActorError


_WORKER_AIMDO_INIT_ATTEMPTED = False


# Developer reminder, Checking model parameter outside ray actor is very expensive (e.g Comfy main thread)
# the model need to be serialized, send to object store and can cause OOM !, so setter and getter is the pattern !


# If ray actor function being called from outside, ray.get([task in actor task]) will become sync between rank
# If called from ray actor within. dist.barrier() become the sync.

# Comfy cli args, does not get pass through into ray actor
def patch_enable_comfy_kitchen_fsdp(fn):
    @functools.wraps(fn)
    def wrapper(self, *args, **kwargs):
        from raylight.comfy_dist.kitchen_distributed import patch_enable_comfy_kitchen_fsdp as patcher

        return patcher(fn)(self, *args, **kwargs)

    return wrapper


# To pass comfyui cli basically
def _apply_worker_comfy_cli_args_from_env():
    raw_args = os.environ.get("RAYLIGHT_COMFY_CLI_ARGS_JSON")
    if not raw_args:
        return {}

    try:
        worker_cli_args = json.loads(raw_args)
    except Exception as exc:
        logging.warning(f"Failed to parse RAYLIGHT_COMFY_CLI_ARGS_JSON: {exc}")
        return {}

    try:
        import comfy.cli_args
        from comfy.cli_args import LatentPreviewMethod, PerformanceFeature
    except Exception as exc:
        logging.warning(f"Failed to import Comfy modules for worker CLI arg sync: {exc}")
        return worker_cli_args

    if "fast" in worker_cli_args:
        worker_cli_args["fast"] = {PerformanceFeature(feature) for feature in worker_cli_args["fast"]}

    if "preview_method" in worker_cli_args:
        try:
            worker_cli_args["preview_method"] = LatentPreviewMethod(worker_cli_args["preview_method"])
        except ValueError:
            worker_cli_args.pop("preview_method")

    comfy_args = comfy.cli_args.args
    for key, value in worker_cli_args.items():
        if hasattr(comfy_args, key):
            setattr(comfy_args, key, value)

    return worker_cli_args


def _apply_worker_late_comfy_cli_args(worker_cli_args):
    if not worker_cli_args:
        return

    try:
        import comfy.model_management as comfy_model_management
        import comfy.utils as comfy_utils
    except Exception as exc:
        logging.warning(f"Failed to import Comfy modules for worker late CLI arg sync: {exc}")
        return

    if "disable_mmap" in worker_cli_args:
        comfy_utils.DISABLE_MMAP = bool(worker_cli_args["disable_mmap"])
    if "mmap_torch_files" in worker_cli_args:
        comfy_utils.MMAP_TORCH_FILES = bool(worker_cli_args["mmap_torch_files"])

    if "disable_smart_memory" in worker_cli_args:
        comfy_model_management.DISABLE_SMART_MEMORY = bool(worker_cli_args["disable_smart_memory"])

    reserve_vram = worker_cli_args.get("reserve_vram")
    if reserve_vram is not None:
        comfy_model_management.EXTRA_RESERVED_VRAM = reserve_vram * 1024 * 1024 * 1024

    if worker_cli_args.get("disable_pinned_memory", False):
        comfy_model_management.MAX_PINNED_MEMORY = -1

        def _pin_memory_disabled(tensor, *args, **kwargs):
            del tensor, args, kwargs
            return False

        def _unpin_memory_disabled(tensor, *args, **kwargs):
            del tensor, args, kwargs
            return False

        comfy_model_management.pin_memory = _pin_memory_disabled
        comfy_model_management.unpin_memory = _unpin_memory_disabled


def _reload_worker_aimdo_modules():
    import importlib

    modules = []
    for module_name in ("comfy_aimdo.host_buffer", "comfy_aimdo.vram_buffer", "comfy_aimdo.model_vbar"):
        try:
            module = importlib.import_module(module_name)
            module = importlib.reload(module)
            modules.append(module)
        except Exception as exc:
            logging.warning(f"[Raylight][AIMDO] Failed to reload {module_name}: {exc}")
    return modules


def _enable_worker_dynamic_vram(worker_cli_args=None):
    global _WORKER_AIMDO_INIT_ATTEMPTED
    if _WORKER_AIMDO_INIT_ATTEMPTED:
        return
    _WORKER_AIMDO_INIT_ATTEMPTED = True
    worker_cli_args = worker_cli_args or {}

    try:
        import comfy.cli_args
        from comfy.cli_args import enables_dynamic_vram
        import comfy_aimdo.control
    except Exception as exc:
        logging.warning(f"[Raylight][AIMDO] DynamicVRAM unavailable in worker: {exc}")
        return

    comfy_args = comfy.cli_args.args
    headroom_bytes = int(float(getattr(comfy_args, "vram_headroom", 0) or 0) * 1024 ** 3)
    reserve_vram = getattr(comfy_args, "reserve_vram", None)
    try:
        try:
            comfy_aimdo.control.init(
                simple_vram_headroom=None if reserve_vram is None else int(float(reserve_vram) * 1024 ** 3)
            )
        except TypeError:
            # comfy-aimdo 0.4.9 protocol.
            comfy_aimdo.control.init()

        aimdo_modules = _reload_worker_aimdo_modules()

        import comfy.memory_management as comfy_memory_management
        import comfy.model_management as comfy_model_management
        import comfy.model_patcher as comfy_model_patcher

        should_enable = bool(getattr(comfy_args, "enable_dynamic_vram", False)) or (
            enables_dynamic_vram()
            and comfy_model_management.is_nvidia()
            and not comfy_model_management.is_wsl()
        )
        if not should_enable:
            return

        if (
            not getattr(comfy_args, "enable_dynamic_vram", False)
            and getattr(comfy_model_management, "torch_version_numeric", (0, 0)) < (2, 8)
        ):
            logging.warning(
                "[Raylight][AIMDO] DynamicVRAM requires PyTorch 2.8 or later; "
                "worker is falling back to legacy ModelPatcher."
            )
            return

        devices = comfy_model_management.get_all_torch_devices()
        try:
            aimdo_initialized = comfy_aimdo.control.init_devices((d.index, headroom_bytes) for d in devices)
        except TypeError:
            # comfy-aimdo 0.4.9 protocol.
            aimdo_initialized = comfy_aimdo.control.init_devices(d.index for d in devices)
    except Exception as exc:
        logging.warning(f"[Raylight][AIMDO] DynamicVRAM init failed in worker: {exc}")
        return

    if not aimdo_initialized:
        logging.warning(
            "[Raylight][AIMDO] No working comfy-aimdo install detected in worker. "
            "DynamicVRAM disabled for Raylight worker."
        )
        return

    host_buffer_lib_ok = True
    for module in aimdo_modules:
        if module.__name__.endswith(".host_buffer"):
            host_buffer_lib_ok = getattr(module, "lib", None) is not None
            break
    if not host_buffer_lib_ok:
        logging.warning(
            "[Raylight][AIMDO] comfy_aimdo.host_buffer.lib is None after init; "
            "DynamicVRAM disabled for Raylight worker."
        )
        return

    verbose = getattr(comfy_args, "verbose", "INFO")
    if verbose == "DEBUG":
        comfy_aimdo.control.set_log_debug()
    elif verbose == "CRITICAL":
        comfy_aimdo.control.set_log_critical()
    elif verbose == "ERROR":
        comfy_aimdo.control.set_log_error()
    elif verbose == "WARNING":
        comfy_aimdo.control.set_log_warning()
    else:
        comfy_aimdo.control.set_log_info()

    comfy_model_patcher.CoreModelPatcher = comfy_model_patcher.ModelPatcherDynamic
    comfy_memory_management.aimdo_enabled = True
    print(
        "[Raylight][AIMDO] DynamicVRAM enabled in worker "
        f"devices={[str(d) for d in devices]} "
        f"vram_headroom_gb={float(getattr(comfy_args, 'vram_headroom', 0) or 0)} "
        f"python={sys.executable} "
        f"control={getattr(comfy_aimdo.control, '__file__', None)} "
        f"host_buffer_lib={host_buffer_lib_ok}"
    )


def _get_guider_conditionings(guider_spec):
    guider_type = guider_spec.get("type")
    if guider_type == "basic":
        return [guider_spec["positive"]]
    if guider_type == "cfg":
        return [guider_spec["positive"], guider_spec["negative"]]
    if guider_type == "dual_model" and get_cfg_group().rank_in_group == 1:
        return [guider_spec["negative"]]
    if guider_type == "dual_cfg":
        return [guider_spec["positive"], guider_spec["middle"], guider_spec["negative"]]
    if "positive" in guider_spec and "negative" in guider_spec:
        return [guider_spec["positive"], guider_spec["negative"]]
    raise ValueError(f"Unsupported RAY_GUIDER type: {guider_type!r}")


# Helper funcFor sampler custom
def _generate_advanced_noise(add_noise, noise_or_seed, latent):
    if not add_noise:
        noise_source = Noise_EmptyNoise()
        return noise_source.generate_noise(latent), noise_source.seed

    if hasattr(noise_or_seed, "generate_noise"):
        return noise_or_seed.generate_noise(latent), getattr(noise_or_seed, "seed", None)

    noise_source = Noise_RandomNoise(noise_or_seed)
    return noise_source.generate_noise(latent), noise_source.seed


def _build_ray_guider(model, guider_spec):
    import math

    import comfy.samplers
    import node_helpers

    from raylight.expansion.comfyui_ltxv.guiders import build_ltxv_ray_guider

    guider_type = guider_spec.get("type")

    if guider_type == "basic":
        class RayGuiderBasic(comfy.samplers.CFGGuider):
            def set_conds(self, positive):
                self.inner_set_conds({"positive": positive})

        guider = RayGuiderBasic(model)
        guider.set_conds(guider_spec["positive"])
        return guider

    if guider_type == "cfg":
        guider = comfy.samplers.CFGGuider(model)
        guider.set_conds(guider_spec["positive"], guider_spec["negative"])
        guider.set_cfg(guider_spec["cfg"])
        return guider

    if guider_type == "dual_model":
        group = get_cfg_group()
        branch = ("positive", "negative")[group.rank_in_group]
        base_cfg_one = math.isclose(guider_spec["cfg"], 1.0)

        class RayDualModelGuider(comfy.samplers.CFGGuider):
            def predict_noise(self, x, timestep, model_options={}, seed=None):
                # The positive rank owns the sampler trajectory and CFG hooks.
                x = group.broadcast(x.contiguous() if branch == "positive" else torch.empty_like(x, memory_format=torch.contiguous_format))
                if branch == "negative":
                    if not base_cfg_one:
                        negative = comfy.samplers.calc_cond_batch(self.inner_model, [self.conds[branch]], x, timestep, model_options)[0]
                        group.broadcast(negative.to(x.dtype).contiguous(), src=1)
                    return group.broadcast(torch.empty_like(x))

                pred = comfy.samplers.calc_cond_batch(self.inner_model, [self.conds[branch]], x, timestep, model_options)[0]
                if not base_cfg_one:
                    negative = group.broadcast(torch.empty_like(x), src=1)
                    if not math.isclose(self.cfg, 1.0) or model_options.get("disable_cfg1_optimization", False):
                        pred = comfy.samplers.cfg_function(self.inner_model, pred, negative, self.cfg, x, timestep,
                                                           model_options=model_options, cond=self.conds[branch], uncond=self.conds["negative"])
                return group.broadcast(pred.to(x.dtype).contiguous())

        guider = RayDualModelGuider(model)
        if branch == "positive":
            guider.set_conds(guider_spec["positive"], guider_spec["negative"])
        else:
            guider.inner_set_conds({branch: guider_spec[branch]})
        guider.set_cfg(guider_spec["cfg"])
        return guider

    ltxv_guider = build_ltxv_ray_guider(model, guider_spec)
    if ltxv_guider is not None:
        return ltxv_guider

    if guider_type != "dual_cfg":
        raise ValueError(f"Unsupported RAY_GUIDER type: {guider_type!r}")

    class RayGuiderDualCFG(comfy.samplers.CFGGuider):
        def set_cfg(self, cfg1, cfg2, nested=False):
            self.cfg1 = cfg1
            self.cfg2 = cfg2
            self.nested = nested

        def set_conds(self, positive, middle, negative):
            middle = node_helpers.conditioning_set_values(middle, {"prompt_type": "negative"})
            self.inner_set_conds({"positive": positive, "middle": middle, "negative": negative})

        def predict_noise(self, x, timestep, model_options={}, seed=None):
            negative_cond = self.conds.get("negative", None)
            middle_cond = self.conds.get("middle", None)
            positive_cond = self.conds.get("positive", None)

            if self.nested:
                out = comfy.samplers.calc_cond_batch(self.inner_model, [negative_cond, middle_cond, positive_cond], x, timestep, model_options)
                pred_text = comfy.samplers.cfg_function(
                    self.inner_model,
                    out[2],
                    out[1],
                    self.cfg1,
                    x,
                    timestep,
                    model_options=model_options,
                    cond=positive_cond,
                    uncond=middle_cond,
                )
                return out[0] + self.cfg2 * (pred_text - out[0])

            if not model_options.get("disable_cfg1_optimization", False):
                if math.isclose(self.cfg2, 1.0):
                    negative_cond = None
                    if math.isclose(self.cfg1, 1.0):
                        middle_cond = None

            out = comfy.samplers.calc_cond_batch(self.inner_model, [negative_cond, middle_cond, positive_cond], x, timestep, model_options)
            return comfy.samplers.cfg_function(
                self.inner_model,
                out[1],
                out[0],
                self.cfg2,
                x,
                timestep,
                model_options=model_options,
                cond=middle_cond,
                uncond=negative_cond,
            ) + (out[2] - out[1]) * self.cfg1

    guider = RayGuiderDualCFG(model)
    guider.set_conds(guider_spec["positive"], guider_spec["middle"], guider_spec["negative"])
    guider.set_cfg(guider_spec["cfg1"], guider_spec["cfg2"], guider_spec.get("nested", False))
    return guider


@contextlib.contextmanager
def _progress_reporting(model, local_rank, total_steps=1):
    """Publish sampler progress from rank 0 so the host can display it.

    ComfyUI's ProgressBar reports through a global hook owned by the server,
    which exists only in the host process, so a worker's updates go nowhere.
    Rank 0 installs its own hook and writes to the progress side channel.
    Per-block forward hooks fill the long gaps between sampler steps: with
    four steps over fifty blocks the bar advances two hundred times, not four.
    Blocks are found by walking the diffusion model for ModuleLists, so this
    works for any architecture and degrades to step-only if none are found.
    """
    import comfy.model_management as comfy_model_management
    import comfy.utils as comfy_utils
    from raylight import progress

    def _collect_blocks(module, depth=0):
        """Top-most repeated ModuleLists, wherever the architecture puts them.

        Some models expose blocks directly on the diffusion model, others nest
        them a level or two down. Recurse until a ModuleList is found, then
        stop: descending further would count a block's own sublayers.
        """
        found = []
        for child in module.children():
            if isinstance(child, torch.nn.ModuleList) and len(child) > 1:
                found.extend(child)
            elif depth < 3:
                found.extend(_collect_blocks(child, depth + 1))
        return found

    root = getattr(getattr(model, "model", model), "diffusion_model", None)
    blocks = _collect_blocks(root) if root is not None else []
    n_blocks = max(len(blocks), 1)

    def _stop_if_cancelled(force=False):
        if progress.cancel_requested(force=force):
            raise comfy_model_management.InterruptProcessingException()

    _stop_if_cancelled(force=True)

    #Every rank watches, not just the reporting one. A rank that leaves a
    #collective alone strands its peers waiting on a member that is gone; all
    #of them checking the same marker at the same block leaves together.
    if local_rank != 0:
        def on_block_cancel(_module, _args, _output):
            _stop_if_cancelled()

        handles = []
        try:
            for block in blocks:
                try:
                    handles.append(block.register_forward_hook(on_block_cancel))
                except Exception:
                    pass
            yield
        finally:
            for handle in handles:
                try:
                    handle.remove()
                except Exception:
                    pass
        return

    state = {"step": 0, "steps": max(int(total_steps), 1), "seen": 0, "pseq": 0}
    progress.clear()

    def on_step(value, total, preview=None, **_kwargs):
        # ComfyUI passes node_id as a keyword; accept whatever it sends.
        _stop_if_cancelled()
        state["step"] = int(value)
        state["steps"] = max(int(total), 1)
        state["seen"] = 0
        if preview is not None:
            try:
                progress.write_preview(preview[1])
                state["pseq"] += 1
            except Exception:
                pass
        progress.write(state["step"] * n_blocks, state["steps"] * n_blocks,
                       force=True, preview_seq=state["pseq"])

    def on_block(_module, _args, _output):
        state["seen"] = min(state["seen"] + 1, n_blocks)
        #Checked here rather than per step: a step is a whole denoise pass, so a
        #cancel would not land for tens of seconds. A block is the finest point
        #the host can be answered from while sampling holds the actor.
        _stop_if_cancelled()
        progress.write(state["step"] * n_blocks + state["seen"],
                       state["steps"] * n_blocks, preview_seq=state["pseq"])

    # ComfyUI maps a preview through ((x + 1) / 2).clamp(0, 1), which assumes
    # the latent-to-RGB projection lands in -1..1. Video latents grow past that
    # as denoising proceeds, so everything clamps to zero and every preview
    # after the first is black. Rescale to the actual range first, ignoring
    # outliers, so the fixed affine has something sensible to work with.
    import latent_preview

    original_preview_to_image = latent_preview.preview_to_image

    def _ranged_preview_to_image(latent_image, do_scale=True):
        try:
            flat = latent_image.flatten().float()
            if flat.numel() > 1:
                low = torch.quantile(flat, 0.01)
                high = torch.quantile(flat, 0.99)
                if torch.isfinite(low) and torch.isfinite(high) and high > low:
                    latent_image = ((latent_image - low) / (high - low)) * 2.0 - 1.0
        except Exception:
            pass
        return original_preview_to_image(latent_image, do_scale)

    latent_preview.preview_to_image = _ranged_preview_to_image

    previous = comfy_utils.PROGRESS_BAR_HOOK
    comfy_utils.set_progress_bar_global_hook(on_step)
    handles = []
    try:
        for block in blocks:
            try:
                handles.append(block.register_forward_hook(on_block))
            except Exception:
                pass
        yield
    finally:
        for handle in handles:
            try:
                handle.remove()
            except Exception:
                pass
        comfy_utils.set_progress_bar_global_hook(previous)
        latent_preview.preview_to_image = original_preview_to_image
        progress.clear()


def _sampler_step_count(signature, args, kwargs):
    """Best effort step count so the bar is scaled correctly from the start.

    Without it the bar is sized for one step, fills as the first step's blocks
    run, then snaps backwards when the real total arrives.
    """
    try:
        bound = signature.bind_partial(*args, **kwargs)
        sigmas = bound.arguments.get("sigmas")
        if sigmas is not None:
            return max(int(sigmas.shape[-1]) - 1, 1)
        steps = bound.arguments.get("steps")
        if steps:
            return max(int(steps), 1)
    except Exception:
        pass
    return 1


def report_progress(fn):
    signature = inspect.signature(fn)

    @functools.wraps(fn)
    def wrapper(self, *args, **kwargs):
        steps = _sampler_step_count(signature, (self,) + args, kwargs)
        with _progress_reporting(self.model, self.local_rank, steps):
            return fn(self, *args, **kwargs)
    return wrapper


@contextlib.contextmanager
def _sampling_ephemeral_models():
    try:
        yield
    finally:
        cleanup = getattr(model_management, "cleanup_ephemeral_models", None)
        if cleanup is not None:
            cleanup()


def _with_sampling_patches(fn):
    @functools.wraps(fn)
    def wrapper(self, *args, sampling_patches=(), **kwargs):
        if not sampling_patches:
            return fn(self, *args, **kwargs)
        original = self.model
        try:
            for patch in sampling_patches:
                self.model = patch(self.model)
            return fn(self, *args, **kwargs)
        finally:
            try:
                if self.model is not original:
                    self.model.unpatch_model(device_to=None, unpatch_weights=False)
            finally:
                self.model = original
    return wrapper


class RayWorker:
    def __init__(self, local_rank, device_id, config: RayWorkerConfig, world_size, group_id=0):
        worker_cli_args = _apply_worker_comfy_cli_args_from_env()
        self.model = None
        self.vae_model = None
        self._base_vae = None
        self._vae_options = None
        self.cached_audio_vae = None
        self.model_type = None
        self.state_dict = None
        self.cached_controlnet = None  # (path, controlnet_object) cache
        self.lora_list = None
        self.config = config
        self.is_quant = False
        self.overwrite_cast_dtype = None
        self.cached_base_model = None
        self.cached_base_key = None
        self.active_request_key = None

        self.local_rank = local_rank
        self.global_world_size = world_size
        self.shard_size = world_size // config.parallel.data_parallel_degree if config.fsdp_enabled else world_size
        self.group_id = group_id

        self.device_id = device_id
        self.device = torch.device(f"cuda:{self.device_id}")
        if config.numa_bind:
            # Place subsequent allocations and process-group threads near this GPU.
            placement = bind_to_gpu_node(self.device_id)
            if placement is not None:
                print(f"[Raylight][NUMA] rank {self.local_rank} pinned to {placement}", flush=True)
        self.device_mesh = None
        self.compute_capability = int("{}{}".format(*torch.cuda.get_device_capability()))
        self.xfuser_parallel = None

        self.is_model_loaded = False
        self.is_cpu_offload = config.fsdp_cpu_offload

        os.environ["XDIT_LOGGING_LEVEL"] = "WARN"
        os.environ["NCCL_DEBUG"] = "WARN"
        os.environ["CUDA_VISIBLE_DEVICES"] = str(self.device_id)
        # torch.cuda was already initialized above under Ray's assigned GPU visibility.
        _enable_worker_dynamic_vram(worker_cli_args)
        _apply_worker_late_comfy_cli_args(worker_cli_args)

        from raylight.comfy_dist import patch_base_getattr

        patch_base_getattr()

        if config.fsdp_enabled and config.parallel.data_parallel_degree > 1:
            nccl_world_size = self.shard_size
        else:
            nccl_world_size = world_size
        nccl_rank = local_rank

        # Each group gets its own port for NCCL isolation
        master_addr = os.environ.get("MASTER_ADDR", "127.0.0.1")
        base_port = int(os.environ.get("MASTER_PORT", "29500"))
        group_port = base_port + self.group_id

        dist.init_process_group(
            "nccl",
            rank=nccl_rank,
            world_size=nccl_world_size,
            timeout=timedelta(minutes=config.collective_timeout_minutes),
            init_method=f"tcp://{master_addr}:{group_port}",
        )

        if config.parallel.enabled or config.fsdp_enabled:
            with collective_group_timeout(timedelta(minutes=config.collective_timeout_minutes)):
                self.device_mesh = dist.device_mesh.init_device_mesh("cuda", mesh_shape=(nccl_world_size,))

        # Just experimenting, user can't trigger this
        else:
            print(f"Running Ray in normal seperate sampler with: {self.global_world_size} number of workers")

        if config.parallel.enabled or config.model_options.minimax.enabled:
            self.xfuser_parallel = initialize_xfuser_parallel(
                local_rank=self.local_rank,
                world_size=nccl_world_size,
                config=config,
            )
            if config.parallel.enabled:
                print("XDiT is enable")
            print(
                "Parallel Degree: "
                f"Ulysses={self.xfuser_parallel.config.ulysses_degree}, "
                f"Ring={self.xfuser_parallel.config.ring_degree}, "
                f"CFG={self.xfuser_parallel.config.cfg_degree}, "
                f"DP={self.xfuser_parallel.config.data_parallel_degree}"
            )

    @property
    def parallel_dict(self):
        return self.config.as_parallel_dict(self.global_world_size, self.group_id, self.is_quant)

    def get_meta_model(self):
        base_model = getattr(self.model, "model", self.model)
        first_param_device = next(base_model.parameters()).device
        if first_param_device == torch.device("meta"):
            return self.model
        else:
            raise ValueError("Model recieved is not meta, can cause OOM in large model")

    def set_meta_model(self, model, unet_path, model_options):
        base_model = getattr(model, "model", model)
        first_param_device = next(base_model.parameters()).device
        if first_param_device == torch.device("meta"):
            # Free old model VRAM before replacing — without this, switching
            # workflows leaves the previous FSDP model's DTensor shards on GPU
            # and the new model's patch_fsdp() OOMs during set_model_state_dict.
            self._free_current_model()
            self.state_dict = None
            self.model = model
            self.model.config_fsdp(self.local_rank, self.device_mesh)
            self.active_request_key = self._active_model_key(unet_path, model_options)
            self.overwrite_cast_dtype = getattr(base_model, "manual_cast_dtype", None)
            self.is_model_loaded = True
        else:
            raise ValueError("Model being set is not meta, can cause OOM in large model")

    def _free_current_model(self):
        """Eagerly free the current model's GPU storage.

        Handles both FSDP models (DTensor shards) and non-FSDP models.
        Must be called before dropping the model reference so VRAM is
        released deterministically without relying on __del__ / gc.
        """
        import comfy.model_management as comfy_model_management

        if self.model is None:
            return

        if hasattr(self.model, "free_fsdp_vram"):
            try:
                self.model.free_fsdp_vram()
            except Exception as e:
                print(f"[Rank {self.local_rank}] free_fsdp_vram failed in _free_current_model: {e}")
        else:
            try:
                self.model.unpatch_model(device_to=None)
            except Exception as e:
                print(f"[Rank {self.local_rank}] model.unpatch_model() failed in _free_current_model: {e}")

        try:
            self.model.cleanup()
        except Exception as e:
            print(f"[Rank {self.local_rank}] model.cleanup() failed in _free_current_model: {e}")

        self.model = None
        self.overwrite_cast_dtype = None
        self.active_request_key = None
        gc.collect()
        comfy_model_management.soft_empty_cache()

    def _free_cached_aux_models(self):
        """Free cached ControlNet and VAE GPU memory."""
        model_management.reset_cast_buffers()
        if self.cached_controlnet is not None:
            _, old_cnet = self.cached_controlnet
            old_model = getattr(old_cnet, "control_model", None)
            if old_model is not None:
                del old_model
            self.cached_controlnet = None

        if self.vae_model is not None:
            del self.vae_model
            self.vae_model = None
            self._base_vae = None
            self._vae_options = None
        self.cached_audio_vae = None

        torch.cuda.empty_cache()
        gc.collect()

    def clear_sampling_vram(self):
        """Release worker-side CUDA memory after a Ray sampling node finishes.

        Keep the ModelPatcher object alive so cached ComfyUI workflows can run
        the sampler again without requiring the Ray UNet loader node to rerun.
        """
        import comfy.model_management as comfy_model_management

        cleanup_prefetch_queues = getattr(model_prefetch, "cleanup_prefetch_queues", None)
        if cleanup_prefetch_queues is not None:
            cleanup_prefetch_queues()

        try:
            comfy_model_management.unload_all_models()
        except Exception as e:
            print(f"[Rank {self.local_rank}] unload_all_models failed in clear_sampling_vram: {e}")
        model_management.reset_cast_buffers()

        if self.model is not None and hasattr(self.model, "offload_fsdp_vram"):
            try:
                self.model.offload_fsdp_vram()
            except Exception as e:
                print(f"[Rank {self.local_rank}] offload_fsdp_vram failed in clear_sampling_vram: {e}")

        if self.model is not None:
            try:
                self.model.unpatch_model(device_to=getattr(self.model, "offload_device", None))
            except Exception as e:
                print(f"[Rank {self.local_rank}] model.unpatch_model() failed in clear_sampling_vram: {e}")
            try:
                self.model.cleanup()
            except Exception as e:
                print(f"[Rank {self.local_rank}] model.cleanup() failed in clear_sampling_vram: {e}")

        if self.cached_base_model is not None and self.cached_base_model is not self.model:
            try:
                self.cached_base_model.cleanup()
            except Exception as e:
                print(f"[Rank {self.local_rank}] cached model cleanup failed in clear_sampling_vram: {e}")

        gc.collect()
        if torch.cuda.is_available():
            try:
                torch.cuda.synchronize()
            except Exception:
                pass
            torch.cuda.empty_cache()
            try:
                torch.cuda.ipc_collect()
            except Exception:
                pass
        comfy_model_management.soft_empty_cache()
        return True

    def _restore_sampling_vram(self, dual_model=False):
        if bool(self.model.get_attachment("raylight_dual_model")) != dual_model:
            raise ValueError("Dual Model CFG requires its matching Ray guider and SamplerCustom Advanced.")
        if self.model is not None and hasattr(self.model, "restore_fsdp_vram"):
            self.model.restore_fsdp_vram()

    def check_model_loaded(self, unet_path, model_options):
        """Check if the currently loaded model matches the given parameters.

        Used for reuse detection: when MCP or a different workflow runs with the
        same model + lora + options, we can skip the full reload.
        """
        active_key = self._active_model_key(unet_path, model_options)
        return self.model is not None and self.active_request_key == active_key and not self._fsdp_init_failed()

    def _fsdp_init_failed(self):
        if self.model is None or getattr(self.model, "fsdp_state_dict", None) is None:
            return False
        base_model = getattr(self.model, "model", self.model)
        return isinstance(base_model.diffusion_model, FSDPModule)

    def _patch_fsdp_for_sampling(self):
        try:
            self.model.patch_fsdp()
        except Exception:
            self.active_request_key = None
            self.is_model_loaded = False
            raise

    def _normalize_model_options(self, model_options):
        if not model_options:
            return ()

        normalized = []
        for key in sorted(model_options.keys()):
            value = model_options[key]
            if isinstance(value, (list, tuple)):
                value = tuple(str(v) for v in value)
            else:
                value = str(value)
            normalized.append((key, value))
        return tuple(normalized)

    def _lora_signature(self, lora_list=None):
        if lora_list is None:
            lora_list = self.lora_list

        if not lora_list:
            return ()

        return tuple((lora["path"], float(lora["strength_model"])) for lora in lora_list)

    def _base_model_key(self, unet_path, model_options):
        return (unet_path, self._normalize_model_options(model_options))

    def _active_model_key(self, unet_path, model_options, lora_list=None):
        return self._base_model_key(unet_path, model_options) + (self._lora_signature(lora_list),)

    def _reset_active_model(self):
        import comfy.model_management as comfy_model_management

        if self.model is not None:
            if hasattr(self.model, "free_fsdp_vram"):
                try:
                    self.model.free_fsdp_vram()
                except Exception as e:
                    print(f"[Rank {self.local_rank}] free_fsdp_vram failed in _reset_active_model: {e}")
                try:
                    self.model.detach()
                except Exception as e:
                    print(f"[Rank {self.local_rank}] model.detach() failed in _reset_active_model: {e}")
            else:
                # Non-FSDP: unpatch LoRA weights but do NOT move model to CPU.
                # clone() shares the underlying model with cached_base_model,
                # so free_model_vram() would corrupt the cache. Instead, restore
                # original weights from backup (device_to=None skips .to(CPU)).
                try:
                    self.model.unpatch_model(device_to=None)
                except Exception as e:
                    print(f"[Rank {self.local_rank}] model.unpatch_model() failed in _reset_active_model: {e}")
            try:
                self.model.cleanup()
            except Exception as e:
                print(f"[Rank {self.local_rank}] model.cleanup() failed in _reset_active_model: {e}")

        self.model = None
        self.overwrite_cast_dtype = None
        self.active_request_key = None
        gc.collect()
        comfy_model_management.soft_empty_cache()

    def _invalidate_non_fsdp_cache(self):
        self.cached_base_model = None
        self.cached_base_key = None
        self.active_request_key = None

    def _activate_cached_base_model(self, active_key):
        self._reset_active_model()
        self.model = self.cached_base_model.clone()

        if self.lora_list is not None:
            self.load_lora()

        base_model = getattr(self.model, "model", self.model)
        self.overwrite_cast_dtype = getattr(base_model, "manual_cast_dtype", None)
        self.active_request_key = active_key
        self.is_model_loaded = True

    def set_state_dict(self):
        if self.state_dict is None:
            if self.config.fsdp_enabled and not self.is_quant:
                self.model.set_fsdp_state_dict({})
                return
            raise ValueError("Worker state_dict is None before set_state_dict")
        self.model.set_fsdp_state_dict(self.state_dict)
        self.state_dict = None

    def get_compute_capability(self):
        return self.compute_capability

    def get_parallel_dict(self):
        return self.parallel_dict

    def get_exec_group_info(self):
        if self.xfuser_parallel is None:
            if self.config.fsdp_enabled and self.config.parallel.data_parallel_degree > 1:
                dp_rank = self.group_id
                dp_degree = self.config.parallel.data_parallel_degree
            else:
                dp_rank = self.local_rank
                dp_degree = self.global_world_size

            return {
                "global_rank": self.local_rank,
                "dp_rank": dp_rank,
                "dp_degree": dp_degree,
                "is_group_leader": self.local_rank == 0,
            }

        is_group_leader = (
            self.xfuser_parallel.sequence_rank == 0 and self.xfuser_parallel.cfg_rank == 0
        )
        if self.config.fsdp_enabled and self.config.parallel.data_parallel_degree > 1:
            return {
                "global_rank": self.group_id * self.shard_size + self.local_rank,
                "dp_rank": self.group_id,
                "dp_degree": self.config.parallel.data_parallel_degree,
                "is_group_leader": is_group_leader,
            }
        return {
            "global_rank": self.xfuser_parallel.global_rank,
            "dp_rank": self.xfuser_parallel.data_parallel_rank,
            "dp_degree": self.xfuser_parallel.data_parallel_world_size,
            "is_group_leader": is_group_leader,
        }

    def _grouped_sampling_result(self, result):
        group_info = self.get_exec_group_info()
        if not group_info["is_group_leader"]:
            return None

        return {
            "dp_rank": group_info["dp_rank"],
            "result": result,
        }

    def set_quantized(self, is_quant):
        self.is_quant = is_quant

    @_with_sampling_patches
    def model_function_runner_get_values(self, fn, *args, sampling_patches=(), **kwargs):
        return fn(self.model, *args, **kwargs)

    def get_local_rank(self):
        return self.local_rank

    def get_is_model_loaded(self):
        return self.is_model_loaded

    def patch_cfg(self):
        if CFGParallelInjectRegistry.has_direct_handler(self.model):
            self.model.add_callback(pe.CallbacksMP.ON_LOAD, CFGParallelInjectRegistry.inject_direct)
        else:
            self.model.add_wrapper(pe.WrappersMP.DIFFUSION_MODEL, CFGParallelInjectRegistry.inject(self.model))

    def patch_usp(self):
        self.model.set_attachments("raylight_model_options", self.config.model_options)
        self.model.remove_callbacks_with_key(pe.CallbacksMP.ON_LOAD, "raylight_usp")
        self.model.add_callback_with_key(
            pe.CallbacksMP.ON_LOAD,
            "raylight_usp",
            USPInjectRegistry.inject,
        )

    def patch_model_options(self):
        if self.config.model_options.minimax.enabled and isinstance(self.model.model, model_base.MiniMaxH3):
            self.patch_usp()

    def load_dual_model(self, paths, quantized, model_options, lora):
        rank = self.xfuser_parallel.cfg_rank
        self.set_lora_list(lora if rank == 0 else None)
        self.set_quantized(quantized[rank])
        # A regular cached model has the batch-splitting CFG wrapper installed.
        options = {**model_options, "raylight_dual_model": True}
        if self.check_model_loaded(paths[rank], options):
            return
        self.load_unet(paths[rank], options)
        self.model.set_attachments("raylight_dual_model", True)
        if self.xfuser_parallel.config.sequence_parallel_degree > 1:
            self.patch_usp()
        else:
            self.patch_model_options()

    @minimax_precision_loading
    def load_unet(self, unet_path, model_options):
        if self.config.fsdp_enabled:
            active_key = self._active_model_key(unet_path, model_options)

            # Fast path: same base model + same LoRA — reuse FSDP-wrapped model
            if self.model is not None and self.active_request_key == active_key and not self._fsdp_init_failed():
                base_model = getattr(self.model, "model", self.model)
                self.overwrite_cast_dtype = getattr(base_model, "manual_cast_dtype", None)
                self.is_model_loaded = True
                return

            # Model or LoRA changed — free old VRAM deterministically, then reload
            if self.model is not None:
                try:
                    self.model.free_fsdp_vram()
                except Exception as e:
                    print(f"[Rank {self.local_rank}] free_fsdp_vram failed: {e}")
                self._free_cached_aux_models()

            # Monkey patch
            import comfy.model_patcher as model_patcher
            import comfy.model_management as model_management

            from raylight.comfy_dist.model_management import cleanup_models_gc
            from raylight.comfy_dist.model_patcher import LowVramPatch

            from raylight.comfy_dist.sd import fsdp_load_diffusion_model

            fsdp_model_options = dict(model_options)
            fsdp_model_options["use_mmap"] = self.config.use_mmap

            model_patcher.LowVramPatch = LowVramPatch
            model_management.cleanup_models_gc = cleanup_models_gc

            del self.model
            del self.state_dict
            self.model = None
            self.state_dict = None
            torch.cuda.synchronize()
            gc.collect()
            model_management.soft_empty_cache()

            self.model, self.state_dict = fsdp_load_diffusion_model(
                unet_path,
                self.local_rank,
                self.device_mesh,
                self.is_cpu_offload,
                model_options=fsdp_model_options,
            )
            torch.cuda.synchronize()
            model_management.soft_empty_cache()
            gc.collect()

            if self.is_quant:
                self.set_state_dict()

            if self.lora_list is not None:
                self.load_lora()

            if self.is_quant:
                self._patch_fsdp_for_sampling()

            base_model = getattr(self.model, "model", self.model)
            self.overwrite_cast_dtype = getattr(base_model, "manual_cast_dtype", None)
            self.is_model_loaded = True
            self.active_request_key = active_key
            return
        else:
            import comfy.sd as comfy_sd

            base_key = self._base_model_key(unet_path, model_options)
            active_key = self._active_model_key(unet_path, model_options)
            use_mmap = (
                self.config.use_mmap
                and not self.is_quant
                and unet_path.lower().endswith(".safetensors")
            )

            if self.model is not None and self.active_request_key == active_key:
                base_model = getattr(self.model, "model", self.model)
                self.overwrite_cast_dtype = getattr(base_model, "manual_cast_dtype", None)
                self.is_model_loaded = True
                return

            if self.cached_base_model is not None and self.cached_base_key == base_key:
                # If cached model has GPU weights (from a previous full-load run
                # without LoRA), free them now. Otherwise partially_load() sees
                # model_loaded_weight_memory=0 and does a full_load=True pass that
                # converts fp8 weights to bf16 during LoRA patching, spiking VRAM
                # from ~15Gb to ~23Gb on each GPU.
                _cached_has_gpu_weights = False
                try:
                    cached_base_model = getattr(self.cached_base_model, "model", self.cached_base_model)
                    _first_p = next(cached_base_model.parameters(), None)
                    if _first_p is not None and _first_p.device.type == "cuda":
                        _cached_has_gpu_weights = True
                except Exception:
                    pass

                if _cached_has_gpu_weights:
                    from raylight.comfy_dist.model_patcher import free_model_vram

                    free_model_vram(self.cached_base_model)
                    self._invalidate_non_fsdp_cache()
                    # Fall through to reload from disk (mmap, no RAM spike)
                else:
                    self._activate_cached_base_model(active_key)
                    return

            self._reset_active_model()
            self._invalidate_non_fsdp_cache()
            self._free_cached_aux_models()
            if use_mmap:
                from raylight.comfy_dist.sd import lazy_load_diffusion_model

                try:
                    loaded_model = lazy_load_diffusion_model(
                        unet_path,
                        model_options=model_options,
                    )
                except Exception as exc:
                    print(f"[RayWorker {self.local_rank}] Lazy safetensor load failed, falling back to eager load: {exc}")
                    loaded_model = comfy_sd.load_diffusion_model(
                        unet_path,
                        model_options=model_options,
                    )
            else:
                loaded_model = comfy_sd.load_diffusion_model(
                    unet_path,
                    model_options=model_options,
                )
            self.cached_base_model = loaded_model
            self.cached_base_key = base_key
            self._activate_cached_base_model(active_key)
            return

    def load_gguf_unet(self, unet_path, dequant_dtype, patch_dtype, use_mmap=None):
        if use_mmap is None:
            use_mmap = self.config.use_mmap
        model_options = {"loader": "gguf", "dequant_dtype": dequant_dtype, "patch_dtype": patch_dtype, "use_mmap": use_mmap}
        self.set_quantized(self.config.fsdp_enabled)
        if self.config.fsdp_enabled:
            return self.load_unet(unet_path, model_options)

        active_key = self._active_model_key(unet_path, model_options)
        if self.check_model_loaded(unet_path, model_options):
            return
        self._reset_active_model()
        self._invalidate_non_fsdp_cache()
        self._free_cached_aux_models()
        from raylight.comfy_dist.sd import gguf_load_diffusion_model

        self.model = gguf_load_diffusion_model(
            unet_path,
            model_options={"use_mmap": use_mmap},
            dequant_dtype=dequant_dtype,
            patch_dtype=patch_dtype,
        )

        if self.lora_list is not None:
            self.load_lora()

        self.is_model_loaded = True
        self.active_request_key = active_key
        self.overwrite_cast_dtype = self.model.model.manual_cast_dtype

    def set_lora_list(self, lora):
        self.lora_list = lora

    def get_lora_list(
        self,
    ):
        return self.lora_list

    def load_lora(
        self,
    ):
        import comfy.memory_management as comfy_memory_management
        import comfy.sd as comfy_sd
        import comfy.utils as comfy_utils

        for lora in self.lora_list:
            lora_path = lora["path"]
            strength_model = lora["strength_model"]
            lora_model = comfy_utils.load_torch_file(lora_path, safe_load=True)

            if self.config.fsdp_enabled:
                from raylight.comfy_dist.sd import (
                    load_lora_for_models as ray_load_lora_for_models,
                    load_lora_for_models_quantized as ray_load_lora_for_models_quantized,
                )

                dynamic_sidecar = comfy_memory_management.aimdo_enabled
                if self.is_quant or dynamic_sidecar:
                    self.model = ray_load_lora_for_models_quantized(
                        self.model,
                        lora_model,
                        strength_model,
                        dynamic_sidecar=dynamic_sidecar,
                        fallback_to_patches=not self.is_quant,
                    )
                else:
                    self.model = ray_load_lora_for_models(
                        self.model,
                        lora_model,
                        strength_model,
                    )
            else:
                self.model = comfy_sd.load_lora_for_models(self.model, None, lora_model, strength_model, 0)[0]
            del lora_model

    def kill(self):
        self._free_cached_aux_models()
        self._invalidate_non_fsdp_cache()
        self.model = None
        dist.destroy_process_group()
        ray.actor.exit_actor()

    def ray_vae_loader(self, vae_path):
        options = {"path": vae_path} if isinstance(vae_path, str) else vae_path
        if self._vae_options == options:
            return

        if self._vae_options and options["path"] != self._vae_options["path"]:
            model_management.reset_cast_buffers()
            self.vae_model = None
            self._base_vae = None
            self._vae_options = None
            torch.cuda.empty_cache()

        base = self._base_vae
        if base is None:
            base = load_vae_model(options["path"])
            if self.local_rank == 0:
                print(f"VAE loaded in {self.global_world_size} GPUs")

        vae_model = base
        if "dtype" in options:
            from comfy_extras.nodes_model_advanced import VAEComputeDtype
            vae_model = VAEComputeDtype.execute(vae_model, options["dtype"])[0]
        if "seamless_tiling" in options:
            from comfy_extras.nodes_seamless import SeamlessTilingVAE
            tile_y, tile_x = options["seamless_tiling"]
            vae_model = SeamlessTilingVAE.execute(vae_model, tile_x, tile_y)[0]
        if vae_model is not base:
            vae_model._raylight_comfy_has_chunked_io = base._raylight_comfy_has_chunked_io
        self._base_vae = base
        self.vae_model = vae_model
        self._vae_options = options

    def ray_vae_decode_load(self, vae_path):
        decode_progress.check_cancel(force=True)
        self.ray_vae_loader(vae_path)
        decode_progress.check_cancel()

    def ray_audio_vae_decode(self, vae_path, samples):
        # The native helper lives in a node module that imports the server.
        from comfy_extras.nodes_audio import vae_decode_audio

        decode_progress.check_cancel(force=True)
        if self.cached_audio_vae is None or self.cached_audio_vae[0] != vae_path:
            self.cached_audio_vae = None
            self.cached_audio_vae = (vae_path, load_vae_model(vae_path))
        decode_progress.check_cancel()
        with torch.set_grad_enabled(False):
            audio = vae_decode_audio(self.cached_audio_vae[1], samples)
        decode_progress.check_cancel(force=True)
        audio["waveform"] = audio["waveform"].cpu()
        return audio

    @patch_ray_tqdm
    @ray.method(num_returns=2)
    def ray_vae_decode_partial(self, samples, tile_size, overlap=64, temporal_size=64, temporal_overlap=8, job_rank=0, job_world_size=1):
        with torch.no_grad():
            return ray_vae_decode_partial_impl(self, samples, tile_size, overlap, temporal_size, temporal_overlap, job_rank, job_world_size), None

    def ray_vae_decode_spatial_combine(self, *worker_partials):
        with torch.no_grad():
            return ray_vae_decode_finalize_impl(self, combine_dist_vae_partials(worker_partials))

    def ray_vae_decode_mode(self):
        return vae_decode_mode(self.vae_model)

    def ray_vae_decode_splits_by_rows(self, latent_t, job_world_size):
        return splits_by_rows(self.vae_model.first_stage_model, latent_t, job_world_size)

    @patch_ray_tqdm
    def ray_vae_decode_native(self, samples):
        with torch.no_grad():
            return ray_vae_decode_native_impl(self, samples)

    @patch_ray_tqdm
    @ray.method(num_returns=2)
    def ray_vae_decode_temporal_partial(self, samples, job_rank=0, job_world_size=1):
        with torch.no_grad():
            return ray_vae_decode_temporal_partial_impl(self, samples, job_rank, job_world_size), None

    def ray_vae_decode_temporal_combine(self, *worker_partials):
        with torch.no_grad():
            return ray_vae_decode_temporal_combine_impl(self, worker_partials)

    def ray_vae_decode_finalize(self, decoded):
        with torch.no_grad():
            return ray_vae_decode_finalize_impl(self, decoded)

    @patch_ray_tqdm
    @ray.method(num_returns=2)
    def ray_seedvr2_vae_decode_partial(self, samples, tile_size, overlap=64, job_rank=0, job_world_size=1):
        with torch.no_grad():
            return ray_seedvr2_vae_decode_partial_impl(self, samples, tile_size, overlap, job_rank, job_world_size), None

    def ray_seedvr2_vae_decode_combine(self, *worker_partials):
        with torch.no_grad():
            return ray_vae_decode_finalize_impl(self, combine_seedvr2_vae_partials(worker_partials))

    @report_progress
    @patch_temp_fix_ck_ops
    @patch_ray_tqdm
    @patch_enable_comfy_kitchen_fsdp
    @_with_sampling_patches
    def custom_sampler_advanced(
        self,
        add_noise,
        noise_seed,
        guider_spec,
        sampler,
        sigmas,
        latent_image,
        grouped_output=False,
        *,
        sampling_patches=(),
    ):
        import comfy.model_management as comfy_model_management
        import comfy.nested_tensor as comfy_nested_tensor
        import comfy.sample as comfy_sample
        import comfy.utils as comfy_utils
        import latent_preview

        self._restore_sampling_vram(dual_model=guider_spec.get("type") == "dual_model")

        for cond_list in _get_guider_conditionings(guider_spec):
            _restore_controlnet_refs(cond_list, self._load_controlnet_ref)
            _remap_conditioning_devices(cond_list, None)
            _prepare_control_models(cond_list, None)

        latent = latent_image
        latent_image = latent["samples"]
        latent = latent.copy()
        latent_image = comfy_sample.fix_empty_latent_channels(
            self.model,
            latent_image,
            latent.get("downscale_ratio_spacial", None),
            latent.get("downscale_ratio_temporal", None),
        )
        latent["samples"] = latent_image

        noise, sampling_seed = _generate_advanced_noise(add_noise, noise_seed, latent)

        noise_mask = None
        if "noise_mask" in latent:
            noise_mask = latent["noise_mask"]

        if self.config.fsdp_enabled:
            self._patch_fsdp_for_sampling()
            del self.state_dict
            self.state_dict = None
            torch.cuda.synchronize()
            comfy_model_management.soft_empty_cache()
            gc.collect()

        guider = _build_ray_guider(self.model, guider_spec)
        x0_output = {}
        callback = latent_preview.prepare_callback(guider.model_patcher, sigmas.shape[-1] - 1, x0_output)

        disable_pbar = comfy_utils.PROGRESS_BAR_ENABLED
        if self.local_rank == 0:
            disable_pbar = not comfy_utils.PROGRESS_BAR_ENABLED

        with torch.no_grad(), _sampling_ephemeral_models():
            samples = guider.sample(
                noise,
                latent_image,
                sampler,
                sigmas,
                denoise_mask=noise_mask,
                callback=callback,
                disable_pbar=disable_pbar,
                seed=sampling_seed,
            )
            samples = samples.to(comfy_model_management.intermediate_device())

            out = latent.copy()
            out.pop("downscale_ratio_spacial", None)
            out.pop("downscale_ratio_temporal", None)
            out["samples"] = samples

            if "x0" in x0_output:
                x0 = x0_output["x0"]
                if samples.is_nested and not x0.is_nested:
                    latent_shapes = [x.shape for x in samples.unbind()]
                    x0 = comfy_nested_tensor.NestedTensor(comfy_utils.unpack_latents(x0, latent_shapes))
                x0_out = guider.model_patcher.model.process_latent_out(x0.cpu())
                out_denoised = latent.copy()
                out_denoised["samples"] = x0_out
            else:
                out_denoised = out

        try:
            self.model.cleanup()
        except Exception:
            pass
        comfy_model_management.soft_empty_cache()
        gc.collect()
        result = (out, out_denoised)
        if grouped_output:
            return self._grouped_sampling_result(result)
        return result

    @report_progress
    @patch_temp_fix_ck_ops
    @patch_ray_tqdm
    @patch_enable_comfy_kitchen_fsdp
    @_with_sampling_patches
    def custom_sampler(
        self,
        add_noise,
        noise_seed,
        cfg,
        positive,
        negative,
        sampler,
        sigmas,
        latent_image,
        grouped_output=False,
        *,
        sampling_patches=(),
    ):
        import comfy.model_management as comfy_model_management
        import comfy.sample as comfy_sample
        import comfy.utils as comfy_utils

        self._restore_sampling_vram()

        # Restore ControlNet refs from local cache (loaded by load_controlnet)
        _restore_controlnet_refs(positive, self._load_controlnet_ref)
        _restore_controlnet_refs(negative, self._load_controlnet_ref)

        latent = latent_image
        latent_image = latent["samples"]
        latent = latent.copy()
        latent_image = comfy_sample.fix_empty_latent_channels(self.model, latent_image)
        latent["samples"] = latent_image

        if not add_noise:
            noise = Noise_EmptyNoise().generate_noise(latent)
        else:
            noise = Noise_RandomNoise(noise_seed).generate_noise(latent)

        noise_mask = None
        if "noise_mask" in latent:
            noise_mask = latent["noise_mask"]

        _remap_conditioning_devices(positive, negative)
        _prepare_control_models(positive, negative)

        if self.config.fsdp_enabled:
            self._patch_fsdp_for_sampling()
            del self.state_dict
            self.state_dict = None
            torch.cuda.synchronize()
            comfy_model_management.soft_empty_cache()
            gc.collect()

        disable_pbar = comfy_utils.PROGRESS_BAR_ENABLED
        if self.local_rank == 0:
            disable_pbar = not comfy_utils.PROGRESS_BAR_ENABLED

        with torch.no_grad(), _sampling_ephemeral_models():
            samples = comfy_sample.sample_custom(
                self.model,
                noise,
                cfg,
                sampler,
                sigmas,
                positive,
                negative,
                latent_image,
                noise_mask=noise_mask,
                callback=None,
                disable_pbar=disable_pbar,
                seed=noise_seed,
            )
            out = latent.copy()
            out["samples"] = samples

        try:
            self.model.cleanup()
        except Exception:
            pass
        comfy_model_management.soft_empty_cache()
        gc.collect()
        if grouped_output:
            return self._grouped_sampling_result(out)
        return out

    def _load_controlnet_ref(self, control):
        self.load_controlnet(control.controlnet_path)
        vae = None
        if control.needs_vae:
            self.ray_vae_loader(control.vae_path)
            vae = self.vae_model
        return self.cached_controlnet[1], vae

    def load_controlnet(self, controlnet_path):
        """Load a ControlNet model from disk into the worker.

        Caches the result so subsequent calls with the same path are free.
        Frees old ControlNet VRAM when the path changes.
        Returns True on success.
        """
        if self.cached_controlnet is not None and self.cached_controlnet[0] == controlnet_path:
            return True

        # Free old ControlNet VRAM if model changed
        if self.cached_controlnet is not None:
            _, old_cnet = self.cached_controlnet
            old_model = getattr(old_cnet, "control_model", None)
            if old_model is not None:
                del old_model
            self.cached_controlnet = None
            torch.cuda.empty_cache()
            gc.collect()

        import comfy.controlnet as comfy_cnet

        cnet = comfy_cnet.load_controlnet(controlnet_path)
        if cnet is None:
            print(f"[Rank {self.local_rank}] Failed to load ControlNet: {controlnet_path}")
            return False

        self.cached_controlnet = (controlnet_path, cnet)
        if self.local_rank == 0:
            print(f"[Rank {self.local_rank}] ControlNet loaded and cached from {controlnet_path}")
        return True

    def free_cached_controlnet(self):
        """Explicitly free the cached ControlNet (e.g. when switching workflows)."""
        if self.cached_controlnet is not None:
            model_management.reset_cast_buffers()
            _, old_cnet = self.cached_controlnet
            old_model = getattr(old_cnet, "control_model", None)
            if old_model is not None:
                del old_model
            self.cached_controlnet = None
            torch.cuda.empty_cache()
            gc.collect()
            if self.local_rank == 0:
                print(f"[Rank {self.local_rank}] ControlNet cache freed")

    def free_cached_vae(self):
        """Free cached video and audio VAEs."""
        if self.vae_model is not None or self.cached_audio_vae is not None:
            model_management.reset_cast_buffers()
            self.vae_model = None
            self._base_vae = None
            self._vae_options = None
            self.cached_audio_vae = None
            torch.cuda.empty_cache()
            gc.collect()
            if self.local_rank == 0:
                print(f"[Rank {self.local_rank}] VAE cache freed")

    @report_progress
    @patch_temp_fix_ck_ops
    @patch_ray_tqdm
    @patch_enable_comfy_kitchen_fsdp
    @_with_sampling_patches
    def common_ksampler(
        self,
        seed,
        steps,
        cfg,
        sampler_name,
        scheduler,
        positive,
        negative,
        latent,
        denoise=1.0,
        disable_noise=False,
        start_step=None,
        last_step=None,
        force_full_denoise=False,
        grouped_output=False,
        *,
        sampling_patches=(),
    ):
        import comfy.model_management as comfy_model_management
        import comfy.sample as comfy_sample
        import comfy.utils as comfy_utils

        self._restore_sampling_vram()

        # Restore ControlNet refs from local cache (loaded by load_controlnet)
        _restore_controlnet_refs(positive, self._load_controlnet_ref)
        _restore_controlnet_refs(negative, self._load_controlnet_ref)

        latent_image = latent["samples"]
        latent_image = comfy_sample.fix_empty_latent_channels(self.model, latent_image)

        if self.config.fsdp_enabled:
            self._patch_fsdp_for_sampling()

        if disable_noise:
            noise = torch.zeros(
                latent_image.size(),
                dtype=latent_image.dtype,
                layout=latent_image.layout,
                device="cpu",
            )
        else:
            batch_inds = latent["batch_index"] if "batch_index" in latent else None
            noise = comfy_sample.prepare_noise(latent_image, seed, batch_inds)

        noise_mask = None
        if "noise_mask" in latent:
            noise_mask = latent["noise_mask"]

        _remap_conditioning_devices(positive, negative)
        _prepare_control_models(positive, negative)

        disable_pbar = comfy_utils.PROGRESS_BAR_ENABLED
        if self.local_rank == 0:
            disable_pbar = not comfy_utils.PROGRESS_BAR_ENABLED

        with torch.no_grad(), _sampling_ephemeral_models():
            samples = comfy_sample.sample(
                self.model,
                noise,
                steps,
                cfg,
                sampler_name,
                scheduler,
                positive,
                negative,
                latent_image,
                denoise=denoise,
                disable_noise=disable_noise,
                start_step=start_step,
                last_step=last_step,
                force_full_denoise=force_full_denoise,
                noise_mask=noise_mask,
                callback=None,
                disable_pbar=disable_pbar,
                seed=seed,
            )
            out = latent.copy()
            out["samples"] = samples

        try:
            self.model.cleanup()
        except Exception:
            pass
        comfy_model_management.soft_empty_cache()
        gc.collect()
        if grouped_output:
            return self._grouped_sampling_result(out)
        return (out,)


class RayCOMMTester:
    def __init__(self, local_rank, world_size, device_id, collective_timeout_minutes=1.0):
        device = torch.device(f"cuda:{device_id}")
        os.environ["CUDA_VISIBLE_DEVICES"] = str(device_id)

        dist.init_process_group(
            "nccl",
            rank=local_rank,
            world_size=world_size,
            timeout=timedelta(minutes=collective_timeout_minutes),
            # device_id=self.device
        )
        print("Running COMM pre-run")

        # Each rank contributes rank+1
        x = torch.ones(1, device=device) * (local_rank + 1)
        dist.all_reduce(x, op=dist.ReduceOp.SUM)
        result = x.item()

        # Expected sum = N(N+1)/2
        expected = world_size * (world_size + 1) // 2

        if abs(result - expected) > 1e-3:
            raise RuntimeError(f"[Rank {local_rank}] COMM test failed: got {result}, expected {expected}. world_size may be mismatched!")
        else:
            print(f"[Rank {local_rank}] COMM test passed ✅ (result={result})")

    def kill(self):
        dist.destroy_process_group()
        ray.actor.exit_actor()


def ray_nccl_tester(world_size, collective_timeout_minutes=1.0):
    gpu_actor = ray.remote(RayCOMMTester)
    gpu_actors = []

    for local_rank in range(world_size):
        gpu_actors.append(
            gpu_actor.options(num_gpus=1, name=f"RayTest:{local_rank}").remote(
                local_rank=local_rank,
                world_size=world_size,
                device_id=0,
                collective_timeout_minutes=collective_timeout_minutes,
            )
        )
    for actor in gpu_actors:
        ray.get(actor.__ray_ready__.remote())

    for actor in gpu_actors:
        actor.kill.remote()


def make_ray_actor_fn(world_size, config):
    num_replicas = config.worker.parallel.data_parallel_degree
    shard_size = world_size // num_replicas
    use_group_process_group = config.worker.fsdp_enabled and num_replicas > 1

    def _init_ray_actor():
        gpu_actor = ray.remote(RayWorker)
        gpu_actors = []
        worker_specs = []

        if num_replicas <= 1 or not use_group_process_group:
            # XDiT DP stays in one global group; xFuser derives DP ranks internally.
            for local_rank in range(world_size):
                worker_specs.append((local_rank, f"RayWorker:{local_rank}", 0))
        else:
            # FSDP multi-replica DP uses one NCCL group per replica.
            for group_id in range(num_replicas):
                for local_rank in range(shard_size):
                    worker_specs.append((local_rank, f"RayWorker:{group_id}_{local_rank}", group_id))

        try:
            for local_rank, name, group_id in worker_specs:
                gpu_actors.append(gpu_actor.options(num_gpus=1, name=name).remote(
                    local_rank=local_rank, device_id=0, config=config.worker, world_size=world_size, group_id=group_id))
            ray.get([actor.__ray_ready__.remote() for actor in gpu_actors], timeout=120)
            worker_processes = ray.get([
                actor.__ray_call__.remote(lambda self: (socket.gethostname(), os.getpid(), psutil.Process().create_time()))
                for actor in gpu_actors
            ], timeout=30)
        except Exception:
            for actor in gpu_actors:
                ray.kill(actor, no_restart=True)
            raise
        _note_workers_spawned(name for _, name, _ in worker_specs)
        return {"workers": gpu_actors, "worker_processes": worker_processes, "config": config}

    return _init_ray_actor


_ACTOR_GENERATION = 0


def actor_generation():
    """Bumped whenever the workers are retired.

    ensure_fresh_actors lives in the loader, and the loader is a node: with its
    inputs unchanged comfy serves a cached result and never calls it, so killing
    workers on their own leaves the graph holding handles to dead actors. The
    loader reports this from IS_CHANGED, which puts the respawn back under comfy's
    own cache rules.
    """
    return _ACTOR_GENERATION


_WORKER_EPOCH = 0
_WORKERS_SEEN_ALIVE = False
_WORKER_NAMES = ()


def _workers_alive():
    if not ray.is_initialized() or not _WORKER_NAMES:
        return False
    try:
        ray.get([ray.get_actor(n).get_is_model_loaded.remote() for n in _WORKER_NAMES], timeout=10)
    except Exception:
        return False
    return True


def _note_workers_spawned(names):
    """Count workers that just came up as seen alive.

    worker_epoch only bumps for workers it has seen alive, and it looks only when
    comfy asks the initializer IS_CHANGED. Workers spawned and lost between two of
    those checks - a render that dies on its first run - would otherwise never be
    noticed, and the next run would be handed their dead handles.
    """
    global _WORKERS_SEEN_ALIVE, _WORKER_NAMES
    _WORKER_NAMES = tuple(names)
    _WORKERS_SEEN_ALIVE = True


def worker_epoch():
    """Bumped once each time workers that were alive are found dead.

    Workers can die outside retire_actors - killed by hand, reaped by the reset
    workflow's ray.shutdown(), or crashed - and then nothing bumps
    actor_generation. The initializer reports this from IS_CHANGED so everything
    below it re-runs on fresh workers instead of meeting dead handles. It stays
    put once new workers are up, so the next run cache-hits as usual. Never
    starts a cluster: with ray down there is nothing to ping.
    """
    global _WORKER_EPOCH, _WORKERS_SEEN_ALIVE
    if _workers_alive():
        _WORKERS_SEEN_ALIVE = True
    elif _WORKERS_SEEN_ALIVE:
        _WORKERS_SEEN_ALIVE = False
        _WORKER_EPOCH += 1
        logging.warning("[Raylight] workers are gone; the initializer will run again")
    return _WORKER_EPOCH


def retire_actors(ray_actors, reason):
    """Kill the workers and make the loader run again next time."""
    global _ACTOR_GENERATION
    for actor in ray_actors.get("workers", []):
        try:
            ray.kill(actor, no_restart=True)
        except Exception:
            pass
    _ACTOR_GENERATION += 1
    logging.warning("[Raylight] retired workers after %s; they will be respawned "
                    "on the next run", reason)


def ensure_fresh_actors(ray_actors_init):
    ray_actors, ray_actor_fn = ray_actors_init
    gpu_actors = ray_actors["workers"]

    needs_restart = False
    try:
        ray.get([actor.get_is_model_loaded.remote() for actor in gpu_actors], timeout=30)
    except (RayActorError, ray.exceptions.GetTimeoutError):
        needs_restart = True

    if needs_restart:
        for actor in gpu_actors:
            # A failed NCCL group cannot be reused; graceful teardown can hang.
            ray.kill(actor, no_restart=True)

        # Ray releases actor names asynchronously, so recreating RayWorker:N
        # can still hit ActorAlreadyExistsError for a short window.
        last_exc = None
        for _ in range(40):
            try:
                replacement = ray_actor_fn()
                break
            except ValueError as exc:
                if "already taken" not in str(exc):
                    raise
                last_exc = exc
                time.sleep(0.5)
        else:
            raise RuntimeError(
                "Ray worker names were never released, cannot respawn workers. "
                "Kill the cluster or restart ComfyUI."
            ) from last_exc
        ray_actors.clear()
        ray_actors.update(replacement)
        gpu_actors = ray_actors["workers"]

    parallel_dict = ray.get(gpu_actors[0].get_parallel_dict.remote())

    return ray_actors, gpu_actors, parallel_dict
