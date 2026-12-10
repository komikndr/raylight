from xfuser.core.distributed import get_classifier_free_guidance_world_size

from raylight.distributed_modules.cfg_utils import cfg_parallel_forward


def cfg_parallel_forward_wrapper(executor, x, *args, **kwargs):
    # Comfy may evaluate conditioning with different text or reference shapes separately.
    if x.shape[0] != get_classifier_free_guidance_world_size():
        return executor(x, *args, **kwargs)

    return cfg_parallel_forward(
        executor, x, *args,
        chunk_names=("x", "timesteps", "context", "attention_mask", "ref_latents"),
        **kwargs,
    )
