import torch
from comfy.ldm.modules.attention import AttentionTensorContainer, optimized_attention
from xfuser.core.distributed import get_sp_group
from yunchang.comm.all_to_all import SeqAllToAll4D

from .attention import get_sync_ulysses


def ulysses_checkpoint_attention(q, k, v, heads, length, preferred_attention, transformer_options, *,
                                 skip_reshape=False, skip_output_reshape=False, prefix_kv=None, mask=None, **kwargs):
    group = get_sp_group()
    world = group.world_size
    lengths = (length,) if isinstance(length, int) else length
    widths = [(n + world - 1) // world for n in lengths]
    head_pad = -heads % world
    local_heads = (heads + head_pad) // world
    sync = get_sync_ulysses()
    options = transformer_options.copy()
    if kwargs.pop("_inside_attn_wrapper", False):
        options.pop("optimized_attention_override", None)
    # Comfy checks torus layouts before attention overrides. Expose them only
    # after the exchange has restored the full grid in native token order.
    if "raylight_torus" in options:
        options["torus"] = options.pop("raylight_torus")

    # Exchange heads for tokens, then drop the sequence padding before attention.
    def gather(t, prefix=None):
        t = t.transpose(1, 2) if skip_reshape else t.unflatten(-1, (heads, -1))
        if head_pad:
            t = torch.nn.functional.pad(t, (0, 0, 0, head_pad))
        if world > 1:
            t = SeqAllToAll4D.apply(group.device_group, t.contiguous(), 2, 1, sync)
        if len(lengths) == 1:
            t = t[:, :lengths[0]]
        else:
            streams = t.unflatten(1, (world, sum(widths))).split(widths, dim=2)
            t = torch.cat([s.flatten(1, 2)[:, :n] for s, n in zip(streams, lengths)], dim=1)
        if prefix is not None:
            # The causal prefix is already replicated; only select this rank's heads.
            start = group.rank_in_group * local_heads
            prefix = prefix[:, :, start:start + local_heads]
            if prefix.size(2) != local_heads:
                prefix = torch.nn.functional.pad(prefix, (0, 0, 0, local_heads - prefix.size(2)))
            t = torch.cat((prefix, t), dim=1)
        return AttentionTensorContainer(t.transpose(1, 2))

    if mask is not None and mask.ndim == 4 and mask.shape[1] != 1:
        if mask.shape[1] != heads:
            raise ValueError("Attention mask must cover one or all heads")
        if head_pad:
            mask = torch.nn.functional.pad(mask, (0, 0, 0, 0, 0, head_pad))
        mask = mask.narrow(1, group.rank_in_group * local_heads, local_heads)
    pk, pv = prefix_kv or (None, None)
    out = optimized_attention(gather(q), gather(k, pk), gather(v, pv), local_heads, skip_reshape=True, mask=mask,
                              preferred_attention=preferred_attention, transformer_options=options, **kwargs)
    if world > 1:
        parts = []
        for stream, n, width in zip(out.split(lengths, dim=1), lengths, widths):
            if width * world != n:
                stream = torch.nn.functional.pad(stream, (0, 0, 0, width * world - n))
            parts.append(stream.unflatten(1, (world, width)))
        out = (torch.cat(parts, dim=2) if len(parts) > 1 else parts[0]).flatten(1, 2)
        out = SeqAllToAll4D.apply(group.device_group, out.unflatten(-1, (local_heads, -1)).contiguous(), 1, 2, sync)
        out = out[:, :, :heads]
    elif skip_output_reshape:
        out = out.unflatten(-1, (heads, -1))
    return out.transpose(1, 2) if skip_output_reshape else out.flatten(2)
