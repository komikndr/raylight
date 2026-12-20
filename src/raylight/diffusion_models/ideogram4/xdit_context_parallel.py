from functools import partial

import torch
import torch.nn.functional as F
from xfuser.core.distributed import (
    get_ring_parallel_world_size,
    get_sequence_parallel_rank,
    get_sequence_parallel_world_size,
    get_sp_group,
    get_ulysses_parallel_world_size,
)

import comfy.model_management
import comfy.model_prefetch
from comfy.ldm.ideogram4.model import Ideogram4Transformer, SEQUENCE_PADDING_INDICATOR, _split_half_rope_matrix
from comfy.text_encoders.llama import precompute_freqs_cis
from raylight.distributed_modules.attention import get_attn_type, get_sync_ulysses, make_xfuser_attention
from raylight.distributed_modules.checkpoint_attention import ulysses_checkpoint_attention

from ..utils import pad_to_world_size


xfuser_optimized_attention = make_xfuser_attention(get_attn_type(), get_sync_ulysses())


def usp_attention(original_attention, q, k, v, heads, mask, *, length, preferred_attention, transformer_options, **kwargs):
    if "raylight_torus" in transformer_options or mask is not None or preferred_attention is not None or heads % get_ulysses_parallel_world_size():
        # Keep the full real-token mask in the same order as the exchanged Q/K/V.
        return ulysses_checkpoint_attention(
            q, k, v, heads, length, preferred_attention, transformer_options, mask=mask, **kwargs,
        )
    return xfuser_optimized_attention(
        q, k, v, heads, transformer_options=transformer_options, key_lengths=(length,), **kwargs,
    )


def usp_backbone(self, llm_features, ref_tokens, img_tokens, t, position_ids, text_mask, grid=None, transformer_options={}):
    device = img_tokens.device
    # ComfyUI before the grid argument disabled checkpoint attention on Turing.
    use_preferred = not (
        grid is None and img_tokens.is_cuda and comfy.model_management.is_nvidia()
        and torch.cuda.get_device_capability(device) == (7, 5)
    )
    ulysses = get_ulysses_parallel_world_size()
    tiling = transformer_options.get("seamless_tiling")
    if "optimized_attention_override" in transformer_options or (
        not tiling and get_ring_parallel_world_size() > 1
        and (text_mask is not None or any(
            layer.attention.num_heads % ulysses
            or (use_preferred and layer.attention.comfy_attention.function is not None)
            for layer in self.layers
        ))
    ):
        grid_args = {} if grid is None else {"grid": grid}
        return Ideogram4Transformer._backbone(
            self, llm_features, ref_tokens, img_tokens, t, position_ids, text_mask,
            transformer_options=transformer_options, **grid_args,
        )

    t_cond = self.t_embedding(t, dtype=img_tokens.dtype)
    if t.dim() == 1:
        t_cond = t_cond.unsqueeze(1)
    adaln_input = F.silu(self.adaln_proj(t_cond))

    parts = []
    text_length = 0
    if llm_features is not None:
        text_length = llm_features.shape[1]
        if text_mask is None:
            parts.append(self.llm_cond_proj(self.llm_cond_norm(llm_features)))
        else:
            text_scale = text_mask.to(llm_features.dtype).unsqueeze(-1)
            parts.append(self.llm_cond_proj(self.llm_cond_norm(llm_features * text_scale)) * text_scale)
    if ref_tokens is not None:
        parts.append(self.ref_latent_proj(ref_tokens))
    parts.append(self.input_proj(img_tokens))
    h = torch.cat(parts, dim=1)
    del parts
    length = h.shape[1]
    cond_length = length - img_tokens.shape[1]

    is_image = torch.zeros(length, dtype=torch.long, device=device)
    is_image[cond_length:] = 1
    h = h + self.embed_image_indicator(is_image, out_dtype=h.dtype)
    if self.reference_latent_indicator is not None:
        is_ref = torch.zeros_like(is_image)
        is_ref[text_length:cond_length] = 1
        h = h + self.reference_latent_indicator(is_ref, out_dtype=h.dtype)

    world = get_sequence_parallel_world_size()
    rank = get_sequence_parallel_rank()
    h, _ = pad_to_world_size(h)
    h = h.chunk(world, dim=1)[rank].clone()
    options = transformer_options.copy()
    ids = position_ids
    if not tiling:
        ids, _ = pad_to_world_size(ids, dim=0)
        ids = ids.chunk(world, dim=0)[rank]
    freqs_cis = _split_half_rope_matrix(precompute_freqs_cis(
        self.head_dim, ids.transpose(0, 1), self.rope_theta,
        rope_dims=self.mrope_section, interleaved_mrope=True, device=device,
    ))
    if tiling:
        from comfy.ldm.modules.torus import torus_layout
        texts = [(0, text_length)] if ref_tokens is None else []
        options["raylight_torus"] = [torus_layout(length, [(cond_length, 1)], texts, (1,) + grid, tiling,
                                                 freqs_cis[0, cond_length:, 0], split_half=True)]
        freqs_cis, _ = pad_to_world_size(freqs_cis)
        freqs_cis = freqs_cis.chunk(world, dim=1)[rank].contiguous()

    attn_mask = None
    if text_mask is not None:
        segment_ids = torch.ones(h.shape[0], length, dtype=torch.long, device=device)
        segment_ids[:, :text_length][text_mask == 0] = SEQUENCE_PADDING_INDICATOR
        same_segment = (segment_ids.unsqueeze(2) == segment_ids.unsqueeze(1)).unsqueeze(1)
        attn_mask = torch.zeros_like(same_segment, dtype=h.dtype).masked_fill_(~same_segment, -torch.finfo(h.dtype).max)

    prefetch_queue = comfy.model_prefetch.make_prefetch_queue(list(self.layers), device, options)
    for i, layer in enumerate(self.layers):
        comfy.model_prefetch.prefetch_queue_pop(prefetch_queue, device, layer, h.dtype)
        options["block_index"] = i
        preference = layer.attention.comfy_attention
        options["optimized_attention_override"] = partial(
            usp_attention, length=length,
            preferred_attention=preference if use_preferred and preference.function is not None else None,
        )
        h = layer(h, attn_mask, freqs_cis, adaln_input, transformer_options=options)
    comfy.model_prefetch.prefetch_queue_pop(prefetch_queue, device, None)

    h = get_sp_group().all_gather(h.contiguous(), dim=1)
    return self.final_layer(h[:, cond_length:length], adaln_input)
