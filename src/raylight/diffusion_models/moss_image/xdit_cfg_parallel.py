from xfuser.core.distributed import get_classifier_free_guidance_world_size

from raylight.distributed_modules.cfg_utils import cfg_parallel_forward


def cfg_parallel_forward_wrapper(executor, x, timestep, context, *args, **kwargs):
    # MOSS evaluates unequal prompt lengths separately to preserve RoPE positions.
    if x.shape[0] != get_classifier_free_guidance_world_size():
        return executor(x, timestep, context, *args, **kwargs)
    # ref_latents/ref_kv/context_attention_bias are explicit _forward parameters,
    # not **kwargs, so they are chunked by name; batch-1 reference values stay shared
    return cfg_parallel_forward(
        executor,
        x, timestep, context,
        *args,
        chunk_names=("x", "timestep", "context", "ref_latents", "ref_kv", "context_attention_bias"),
        **kwargs,
    )
