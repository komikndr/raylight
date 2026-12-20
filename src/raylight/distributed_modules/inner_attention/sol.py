from ..key_padding import active_key_length, select_rows
from .registry import set_inner_attention


class SolAttention:
    def __init__(self, override):
        self.override = override

    def __call__(self, dense, q, k, v, *, transformer_options, **kwargs):
        if kwargs.get("causal"):
            return dense(q, k, v, **kwargs)

        # The dispatcher has already removed padding from K/V. Sol needs
        # matching query rows, but the reverse exchange needs the padded shape.
        length = active_key_length()
        runs = length[0] if isinstance(length, list) else [(0, length)]
        query = select_rows(q, runs) if length is not None else q

        def fallback(*args, **options):
            return None

        out = self.override(fallback, query.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
                            q.shape[2], skip_reshape=True, skip_output_reshape=True,
                            transformer_options=transformer_options, scale=kwargs.get("softmax_scale"))
        if out is None:
            return dense(q, k, v, **kwargs)
        out = out.transpose(1, 2)
        if query.size(1) == q.size(1):
            return out
        padded = q.new_zeros(q.shape)
        offset = 0
        for start, end in runs:
            padded[:, start:end] = out[:, offset:offset + end - start]
            offset += end - start
        return padded


def patch_sol_attention(model, *, start_percent, end_percent, dense_blocks, **options):
    from comfy_extras import nodes_sparse_attention as sparse

    options.update(topk_ratio=0.0, vsa=False, spark_attn=False, dense_blocks=sparse.parse_block_list(dense_blocks))
    if model.get_attachment("raylight_model_options") is None:
        return sparse.apply_block_sparse_attention(model, start_percent=start_percent, end_percent=end_percent, **options)

    sampling = model.get_model_object("model_sampling")
    patch = sparse.SparseAttnPatch(sigma_start=float(sampling.percent_to_sigma(start_percent)),
                                  sigma_end=float(sampling.percent_to_sigma(end_percent)), **options)
    return set_inner_attention(model, SolAttention(sparse.make_attention_override(patch, None)))
