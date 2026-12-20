import torch
import comfy.ops
from comfy.ldm.kandinsky5.model import SelfAttention
from xfuser.core.distributed import (
    get_sequence_parallel_rank,
    get_sequence_parallel_world_size,
    get_sp_group,
)
import raylight.distributed_modules.attention as xfuser_attn
from ..utils import pad_to_world_size

attn_type = xfuser_attn.get_attn_type()
sync_ulysses = xfuser_attn.get_sync_ulysses()
xfuser_optimized_attention = xfuser_attn.make_xfuser_attention(attn_type, sync_ulysses)


def usp_self_attention(original_attention, q, k, v, heads, *, transformer_options, **kwargs):
    return xfuser_optimized_attention(
        q, k, v, heads, key_lengths=transformer_options["raylight_key_lengths"],
        transformer_options=transformer_options, **kwargs,
    )


def usp_dit_forward(self, x, timestep, context, y, freqs, freqs_text, transformer_options={}, *args, **kwargs):
    patches_replace = transformer_options.get("patches_replace", {})
    transformer_options = transformer_options.copy()
    world, rank = get_sequence_parallel_world_size(), get_sequence_parallel_rank()
    if getattr(self, "baked_timesteps", None) is not None:
        # ImageSR blocks consume interpolation weights; only the output uses the embedding.
        block_time = self.baked_timestep_weights(timestep)
        time_embed = (block_time @ comfy.ops.cast_to_input(self.time_embed_table, block_time)).to(x.dtype)
    else:
        context = self.text_embeddings(context)
        time_embed = self.time_embeddings(timestep, x.dtype) + self.pooled_text_embeddings(y)
        block_time = time_embed
        context, context_orig_size = pad_to_world_size(context, dim=1)
        freqs_text, _ = pad_to_world_size(freqs_text, dim=1)
        transformer_options["raylight_key_lengths"] = (context_orig_size,)
        context = context.chunk(world, dim=1)[rank]
        freqs_text = freqs_text.chunk(world, dim=1)[rank]

        for block in self.text_transformer_blocks:
            context = block(context, time_embed, freqs_text, transformer_options=transformer_options)

        context = get_sp_group().all_gather(context.contiguous(), dim=1)
        context = context[:, :context_orig_size, :]

    visual_embed = self.visual_embeddings(x)
    visual_shape = visual_embed.shape[:-1]
    visual_embed = visual_embed.flatten(1, -2)

    # ===================== SP SPLIT ====================== #
    visual_embed, visual_embed_orig_size = pad_to_world_size(visual_embed, dim=1)
    freqs, _ = pad_to_world_size(freqs, dim=1)

    transformer_options["raylight_key_lengths"] = (visual_embed_orig_size,)
    visual_embed = visual_embed.chunk(world, dim=1)[rank]
    freqs = freqs.chunk(world, dim=1)[rank]

    blocks_replace = patches_replace.get("dit", {})
    transformer_options["total_blocks"] = len(self.visual_transformer_blocks)
    transformer_options["block_type"] = "double"

    for i, block in enumerate(self.visual_transformer_blocks):
        transformer_options["block_index"] = i
        if ("double_block", i) in blocks_replace:

            def block_wrap(args):
                return block(
                    args["x"], args["context"], args["time_embed"], args["freqs"],
                    transformer_options=args.get("transformer_options", transformer_options),
                )

            visual_embed = blocks_replace[("double_block", i)](
                {
                    "x": visual_embed,
                    "context": context,
                    "time_embed": block_time,
                    "freqs": freqs,
                    "transformer_options": transformer_options,
                },
                {"original_block": block_wrap},
            )["x"]
        else:
            visual_embed = block(visual_embed, context, block_time, freqs=freqs, transformer_options=transformer_options)

    # ===================== SP GATHER ===================== #
    visual_embed = get_sp_group().all_gather(visual_embed.contiguous(), dim=1)
    visual_embed = visual_embed[:, :visual_embed_orig_size, :]
    visual_embed = visual_embed.reshape(*visual_shape, -1)
    return self.out_layer(visual_embed, time_embed)


def usp_self_attn_forward(self, x, freqs, transformer_options={}):
    # Keep native fused Q/K and the chunked projection path in older ComfyUI.
    options = dict(transformer_options, optimized_attention_override=usp_self_attention)
    return SelfAttention.forward(self, x, freqs, transformer_options=options)


def usp_cross_attn_forward(self, x, context, transformer_options={}, *args, **kwargs):
    q, k, v = self.get_qkv(x, context)
    out = xfuser_optimized_attention(
        self.query_norm(q).transpose(1, 2), self.key_norm(k).transpose(1, 2), v.transpose(1, 2),
        heads=self.num_heads, skip_reshape=True, transformer_options=transformer_options,
    )
    return self.out_layer(out)
