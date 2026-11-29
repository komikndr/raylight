import torch
from comfy.ldm.modules.attention import AttentionTensorContainer, optimized_attention
from xfuser.core.distributed import get_sp_group
from yunchang.comm.all_to_all import SeqAllToAll4D

from .attention import get_sync_ulysses


def ulysses_checkpoint_attention(q, k, v, heads, length, preferred_attention, transformer_options, *,
                                 skip_reshape=False, skip_output_reshape=False, **kwargs):
    group = get_sp_group()
    world = group.world_size
    rows = q.shape[2 if skip_reshape else 1]
    head_pad = -heads % world
    local_heads = (heads + head_pad) // world
    sync = get_sync_ulysses()
    options = transformer_options.copy()
    del options["optimized_attention_override"]
    kwargs.pop("_inside_attn_wrapper", None)

    # Exchange heads for tokens, then drop the sequence padding before attention.
    def gather(t):
        t = t.transpose(1, 2) if skip_reshape else t.unflatten(-1, (heads, -1))
        if head_pad:
            t = torch.nn.functional.pad(t, (0, 0, 0, head_pad))
        if world > 1:
            t = SeqAllToAll4D.apply(group.device_group, t.contiguous(), 2, 1, sync)
        return AttentionTensorContainer(t[:, :length].transpose(1, 2))

    out = optimized_attention(gather(q), gather(k), gather(v), local_heads, skip_reshape=True,
                              preferred_attention=preferred_attention, transformer_options=options, **kwargs)
    if world > 1:
        if length != rows * world:
            out = torch.nn.functional.pad(out, (0, 0, 0, rows * world - length))
        out = SeqAllToAll4D.apply(group.device_group, out.unflatten(-1, (local_heads, -1)).contiguous(), 1, 2, sync)
        out = out[:, :, :heads]
    elif skip_output_reshape:
        out = out.unflatten(-1, (heads, -1))
    return out.transpose(1, 2) if skip_output_reshape else out.flatten(2)
