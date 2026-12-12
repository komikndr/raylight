"""GGUF stores the scales and codes together. Shard and gather whole rows of blocks."""
from dataclasses import dataclass
from math import prod

import gguf
import torch
from comfy_kitchen.tensor.base import BaseLayoutParams, QuantizedLayout, register_layout_class

from raylight.expansion.comfyui_gguf.dequant import dequantize, dequantize_functions
from raylight.expansion.comfyui_gguf.ops import GGMLTensor
from .fsdp_utils import _PackedRowWeight


def gguf_dtype(value, default=None):
    if value in (None, "default"):
        return default
    if value == "target":
        return value
    return {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}[value]


class RaylightGGUFLayout(QuantizedLayout):
    @dataclass(frozen=True)
    class Params(BaseLayoutParams):
        qtype: gguf.GGMLQuantizationType
        dequant_dtype: torch.dtype | str | None

        def _tensor_fields(self):
            return []

    @staticmethod
    def dequantize(qdata, params):
        dtype = params.orig_dtype
        if params.qtype in dequantize_functions:
            intermediate = dtype if params.dequant_dtype == "target" else params.dequant_dtype
            return dequantize(qdata, params.qtype, params.orig_shape, intermediate).to(dtype)
        # Use the installed gguf decoder (including its IQ codebooks) for
        # formats without a device kernel in the regular Raylight loader.
        # Exporting FSDP's own CPU storage to NumPy would prevent resharding.
        decoded = gguf.quants.dequantize(qdata.to("cpu", copy=True).numpy(), params.qtype)
        return torch.from_numpy(decoded).reshape(params.orig_shape).to(device=qdata.device, dtype=dtype)

    @staticmethod
    def get_plain_tensors(qtensor):
        return (qtensor._qdata,)

    @staticmethod
    def state_dict_tensors(qdata, params):
        return {"": qdata}


register_layout_class("RaylightGGUFLayout", RaylightGGUFLayout)


def prepare_gguf_weights(state_dict, dtype, dequant_dtype):
    intermediate = gguf_dtype(dequant_dtype)
    for key, tensor in state_dict.items():
        if not isinstance(tensor, GGMLTensor):
            continue
        data = tensor.as_subclass(torch.Tensor)
        qtype = getattr(tensor, "tensor_type", None)
        if qtype in (None, gguf.GGMLQuantizationType.F32, gguf.GGMLQuantizationType.F16):
            state_dict[key] = data
            continue
        shape = tuple(tensor.shape)
        if qtype == gguf.GGMLQuantizationType.BF16:
            state_dict[key] = data.view(torch.bfloat16).reshape(shape)
            continue
        if qtype not in dequantize_functions and qtype not in gguf.quants._type_traits:
            raise ValueError(f"No GGUF decoder for {key}: {qtype.name}")
        block, size = gguf.GGML_QUANT_SIZES[qtype]
        width = prod(shape[1:])
        if not shape or width % block or data.nbytes != shape[0] * (width // block) * size:
            raise ValueError(f"Invalid {qtype.name} block rows for {key}: shape {shape}, {data.nbytes} bytes")
        rows = data.view(torch.uint8).reshape(shape[0], width // block * size)
        params = RaylightGGUFLayout.Params(None, dtype, shape, qtype, intermediate)
        state_dict[key] = _PackedRowWeight(rows, "RaylightGGUFLayout", params)
