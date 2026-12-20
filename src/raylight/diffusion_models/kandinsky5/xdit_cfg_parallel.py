from xfuser.core.distributed import get_classifier_free_guidance_world_size

from raylight.distributed_modules.cfg_utils import cfg_parallel_forward


def cfg_parallel_forward_wrapper(executor, x, *args, **kwargs):
    # ImageSR has no text guidance branch to split for a single input.
    if getattr(executor.class_obj, "baked_timesteps", None) is not None and x.shape[0] != get_classifier_free_guidance_world_size():
        return executor(x, *args, **kwargs)

    return cfg_parallel_forward(
        executor,
        x,
        *args,
        chunk_names=("x", "timestep", "context", "y", "time_dim_replace"),
        **kwargs,
    )
