from xfuser.core.distributed import get_classifier_free_guidance_rank, get_classifier_free_guidance_world_size

from raylight.distributed_modules.cfg_utils import cfg_parallel_forward


def cfg_parallel_forward_wrapper(executor, *args, **kwargs):
    return cfg_parallel_forward(
        executor,
        *args,
        chunk_names=("x", "timesteps", "context", "attention_mask", "ref_latents", "additional_t_cond"),
        **kwargs,
    )


def cfg_parallel_forward_wrapper_qwen21(executor, x, *args, **kwargs):
    world_size = get_classifier_free_guidance_world_size()
    if x.shape[0] != world_size:
        return executor(x, *args, **kwargs)

    # CONDKVCache concatenates one writable prefix slot per prompt, not a batch tensor.
    cache = kwargs.get("prefix_cache")
    if cache and x.device in cache:
        slots = cache[x.device]
        if len(slots) != world_size:
            return executor(x, *args, **kwargs)
        kwargs["prefix_cache"] = {x.device: [slots[get_classifier_free_guidance_rank()]]}

    return cfg_parallel_forward(
        executor,
        x, *args,
        chunk_names=("x", "timesteps", "context", "ref_latents"),
        **kwargs,
    )
