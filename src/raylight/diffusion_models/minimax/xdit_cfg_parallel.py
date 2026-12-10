from comfy import model_base

from raylight.distributed_modules.cfg_utils import cfg_parallel_forward


def cfg_parallel_forward_wrapper(executor, x, *args, **kwargs):
    if hasattr(model_base, "MiniMaxH3Payload"):
        video = x[0] if isinstance(x, (list, tuple)) else x
        if video.shape[0] == 1:
            # ComfyUI evaluates non-concatenable H3 guidance branches separately.
            return executor(x, *args, **kwargs)

    return cfg_parallel_forward(
        executor,
        x,
        *args,
        chunk_names=("x", "timestep", "context"),
        auto_chunk_extra_kwargs=True,
        **kwargs,
    )
