import contextlib
import logging

import torch

import comfy.model_management as model_management
from comfy.ldm.minimax.vae import MiniMaxH3VideoVAE
from raylight import decode_progress


def load_vae_model(vae_path):
    import comfy.sd as comfy_sd
    import comfy.utils as comfy_utils

    state_dict = {}
    metadata = None
    if "pixel_space" in vae_path:
        state_dict["pixel_space_vae"] = torch.tensor(1.0)
    else:
        state_dict, metadata = comfy_utils.load_torch_file(vae_path, return_metadata=True)

    vae_model = comfy_sd.VAE(sd=state_dict, metadata=metadata)
    vae_model.throw_exception_if_invalid()

    vae_model._raylight_comfy_has_chunked_io = getattr(getattr(vae_model, "first_stage_model", None), "comfy_has_chunked_io", False)

    return vae_model


def _validate_job_rank(job_rank, job_world_size):
    if job_world_size < 1 or not 0 <= job_rank < job_world_size:
        raise ValueError(f"Invalid distributed VAE rank {job_rank} for world size {job_world_size}.")


def _is_nested_tensor(latent):
    if not isinstance(latent, torch.Tensor):
        return True
    return getattr(latent, "is_nested", False)


def _compute_1d_tile_ranges(latent_size, tile_size, overlap):
    tile_size = max(1, int(tile_size))
    overlap = min(max(0, int(overlap)), tile_size - 1)
    stride = max(1, tile_size - overlap)
    if latent_size <= tile_size:
        return [(0, latent_size)]
    ranges = []
    for pos in range(0, latent_size - overlap, stride):
        end = min(pos + tile_size, latent_size)
        ranges.append((pos, end))
    return ranges


def _compute_2d_tile_ranges(height, width, tile_y, tile_x, overlap):
    tile_y = max(1, int(tile_y))
    tile_x = max(1, int(tile_x))
    overlap_y = min(max(0, int(overlap)), tile_y - 1)
    overlap_x = min(max(0, int(overlap)), tile_x - 1)
    stride_y = max(1, tile_y - overlap_y)
    stride_x = max(1, tile_x - overlap_x)

    y_positions = list(range(0, height - overlap_y, stride_y)) if height > tile_y else [0]
    x_positions = list(range(0, width - overlap_x, stride_x)) if width > tile_x else [0]

    ranges = []
    for y in y_positions:
        y_end = min(y + tile_y, height)
        for x in x_positions:
            x_end = min(x + tile_x, width)
            ranges.append((y, y_end, x, x_end))
    return ranges


def _get_upscale_func(upscale, dim):
    if isinstance(upscale, (tuple, list)):
        if dim >= len(upscale):
            return lambda val: val
        upscale = upscale[dim]
    if callable(upscale):
        return upscale
    return lambda val: upscale * val


def _round_upscale(upscale_func, val):
    return round(upscale_func(val))


def _linear_feather(size, feather):
    weight = torch.ones(size, dtype=torch.float32)
    if feather > 0 and feather < size:
        ramp = torch.arange(1, feather + 1, dtype=torch.float32) / feather
        weight[:feather] = ramp
        weight[-feather:] = ramp.flip(0)
    return weight


def _formula_func(formula, fallback):
    if formula is None:
        return fallback
    if callable(formula):
        return formula
    return lambda position: formula * position


def _get_pos_func(index_formula, upscale, dim):
    fallback = _get_upscale_func(upscale, dim)
    if index_formula is None:
        return fallback
    if isinstance(index_formula, (tuple, list)):
        if dim >= len(index_formula):
            return fallback
        return _formula_func(index_formula[dim], fallback)
    return _formula_func(index_formula, fallback)


def _compute_feather(upscale, overlap_latent, spatial_dims):
    if spatial_dims == 1:
        feather = round(_get_upscale_func(upscale, 0)(overlap_latent))
        return (feather,)
    feather_h = round(_get_upscale_func(upscale, 0)(overlap_latent))
    feather_w = round(_get_upscale_func(upscale, 1)(overlap_latent))
    if spatial_dims == 2:
        return (feather_h, feather_w)
    feather_h = round(_get_upscale_func(upscale, 1)(overlap_latent))
    feather_w = round(_get_upscale_func(upscale, 2)(overlap_latent))
    return (feather_h, feather_w)


def vae_decode_mode(vae):
    model = vae.first_stage_model
    if isinstance(model, MiniMaxH3VideoVAE):
        return "native" if model.noncausal else "temporal"
    return "spatial"


def ray_vae_decode_native_impl(worker, samples):
    decode_progress.check_cancel(force=True)
    decode_progress.write("native", 0, 1)
    images = worker.vae_model.decode(samples["samples"])
    if images.ndim == 5:
        images = images.reshape(-1, images.shape[-3], images.shape[-2], images.shape[-1])
    images = images.cpu()
    decode_progress.check_cancel()
    decode_progress.write("native", 1, 1)
    return images


#Workers run with a VRAM reserve sized for sampling, where it keeps the diffusion
#model's shards from being pulled onto the card. It applies to a decode as well,
#and there it does the same thing to the VAE: comfy's ops fault each weight in
#over the bus and release it again, so the card holds a fraction of the model and
#streams the rest for the decode's whole length. Dropping the reserve while the
#decode runs lets the weights stay where they are, and a weight already resident
#costs nothing to fault.
_DECODE_VRAM_RESERVE = 0

#The activation figure below is an estimate, and on a card the VAE would nearly
#fill there is nothing to absorb one that reads low - so the cushion is sized to
#decline those rather than to fit them.
_DECODE_VRAM_CUSHION = 2 * 1024 * 1024 * 1024


@contextlib.contextmanager
def _decode_vram_reserve(vae, memory_used):
    """Drop the worker's VRAM reserve for the decode where the card can spare it.

    What matters is how much of the card is free when the decode starts, not why,
    so the room is measured rather than inferred from the configuration, and a card
    that does not have it keeps its reserve and streams exactly as it always has.
    """
    try:
        import comfy_aimdo.control as aimdo_control
        previous = aimdo_control.get_simple_vram_headroom()
        required = vae.patcher.model_size() + memory_used + _DECODE_VRAM_CUSHION
        free = model_management.get_free_memory(vae.device)
    except Exception as exc:
        logging.warning("[Raylight] could not size the decode, keeping the VRAM reserve: %s", exc)
        yield
        return

    if free < required:
        logging.info(
            "[Raylight] decode keeps the VRAM reserve: %.1f GiB free, %.1f GiB needed to hold the VAE",
            free / 1073741824, required / 1073741824)
        yield
        return

    try:
        aimdo_control.set_simple_vram_headroom(_DECODE_VRAM_RESERVE)
        yield
    finally:
        #a worker left without its reserve samples without one next time
        try:
            aimdo_control.set_simple_vram_headroom(previous)
        except Exception as exc:
            logging.error("[Raylight] could not restore the VRAM reserve after decode: %s", exc)


def splits_by_rows(model, latent_t, job_world_size):
    """Whether a decode is spread over the ranks by rows of tiles instead of by time.

    A clip shorter than one chunk per rank leaves ranks idle, and a still is a
    single chunk. Each chunk is decoded as rows of spatial tiles that do not depend
    on one another, so those rows are what gets spread over the ranks instead. Only
    the stock video decoder, which tiles, decodes this way.
    """
    if job_world_size < 2 or not isinstance(model, MiniMaxH3VideoVAE) or model.noncausal:
        return False
    if type(model).decode is not MiniMaxH3VideoVAE.decode or model.still_frame is not None:
        return False
    if not getattr(model, "tiling", False):
        return False
    if latent_t == 1:
        return True
    return model._decode_temporal_chunks(latent_t)[1] < job_world_size


def _row_plan(model, z_len):
    """The decoder calls a decode of z_len latents makes, as (start, end, frames) per
    chunk, mirroring MiniMaxH3VideoVAE.decode: a still is decoded as a full chunk of
    copies keeping only its first real frame."""
    if z_len == 1:
        first = model.frame_pre_padding
        return 0, [(0, model.tokens_chunk_size, slice(first, first + 1))]
    pad_tokens, num_chunks = model._decode_temporal_chunks(z_len)
    chunks = []
    for i in range(num_chunks):
        start = i * model.tokens_chunk_size
        chunks.append((start, start + model.tokens_chunk_size + model.token_overlap, slice(None)))
    return pad_tokens, chunks


def _decode_rows_partial(vae, latent, job_rank, job_world_size):
    model = vae.first_stage_model
    z = latent.to(device=vae.device, dtype=vae.vae_dtype)
    mean = model.latents_mean.view(1, -1, 1, 1, 1).to(z)
    std = model.latents_std.view(1, -1, 1, 1, 1).to(z)
    z = z * std + mean
    z_len = z.shape[2]
    pad_tokens, chunks = _row_plan(model, z_len)
    if z_len == 1:
        z = z.repeat(1, 1, model.tokens_chunk_size, 1, 1)
    elif pad_tokens > 0:
        z = torch.cat([z, z[:, :, -1:].repeat(1, 1, pad_tokens, 1, 1)], dim=2)

    height, width = z.shape[-2] * model.vae_ratio, z.shape[-1] * model.vae_ratio
    y_idx, y_len, _ = model.split_tiles(height)
    x_idx, x_len, _ = model.split_tiles(width)
    work = [(c, i) for c in range(len(chunks)) for i in range(len(y_idx))]
    assigned = work[job_rank::job_world_size]
    part = f"rank{job_rank}"
    decode_progress.write(part, 0, len(assigned))

    rows = []
    for chunk_index, row_index in assigned:
        decode_progress.check_cancel()
        start, end, frames = chunks[chunk_index]
        zi, zl = y_idx[row_index] // model.vae_ratio, y_len[row_index] // model.vae_ratio
        z_row = z[:, :, start:end, zi:zi + zl, :]
        #only the frames the decode keeps cross to the combining worker
        tiles = [tile[:, :, frames].to(device="cpu", copy=True)
                 for tile in model._decode_tile_row(z_row, x_idx, x_len)]
        rows.append((chunk_index, row_index, tiles))
        decode_progress.write(part, len(rows), len(assigned))

    return {
        "mode": "rows",
        "z_shape": tuple(z.shape),
        "latent_t": z_len,
        "num_chunks": len(chunks),
        "num_rows": len(y_idx),
        "output_shape": tuple(model.decode_output_shape(latent.shape)),
        "rows": rows,
    }


def _collect_row_tiles(worker_partials):
    first = worker_partials[0]
    plan = (first["num_chunks"], first["num_rows"], first["z_shape"])
    collected = {}
    for i, worker_result in enumerate(worker_partials):
        if not isinstance(worker_result, dict) or worker_result.get("mode") != "rows":
            raise ValueError(f"Distributed VAE decode worker {i} did not return a row partial.")
        if (worker_result["num_chunks"], worker_result["num_rows"], worker_result["z_shape"]) != plan:
            raise ValueError("Distributed VAE decode workers returned inconsistent row plans.")
        for chunk_index, row_index, tiles in worker_result["rows"]:
            if (chunk_index, row_index) in collected:
                raise ValueError(f"Distributed VAE decode received duplicate row {row_index} of chunk {chunk_index}.")
            collected[(chunk_index, row_index)] = tiles
    missing = [key for key in ((c, i) for c in range(plan[0]) for i in range(plan[1])) if key not in collected]
    if missing:
        raise ValueError(f"Distributed VAE decode is missing (chunk, row) tiles {missing}.")
    return first, collected


def _assemble_chunk(model, device, clip_shape, row_tiles):
    #tiled_decode does the blending; it is handed the decoded rows in order in place
    #of decoding them, so the stitch is the model's own and cannot drift from it
    rows = iter(row_tiles)

    def replay(z_row, x_idx, x_len):
        for tile in next(rows):
            yield tile.to(device)

    model._decode_tile_row = replay
    try:
        return model.tiled_decode(torch.empty(clip_shape, device="meta"))
    finally:
        del model._decode_tile_row


def combine_row_vae_tiles(model, device, worker_partials):
    first, collected = _collect_row_tiles(worker_partials)
    z_shape = first["z_shape"]
    _, chunks = _row_plan(model, first["latent_t"])
    decoded = []
    for chunk_index, (start, end, _frames) in enumerate(chunks):
        clip_shape = (*z_shape[:2], len(range(z_shape[2])[start:end]), *z_shape[3:])
        row_tiles = [collected.pop((chunk_index, i)) for i in range(first["num_rows"])]
        decoded.append(_assemble_chunk(model, device, clip_shape, row_tiles).to(device="cpu"))
        del row_tiles
    if first["latent_t"] == 1:
        return model._finalize_pixels(decoded[0].to(device)).cpu()
    return combine_temporal_vae_chunks(model, device, tuple(first["output_shape"]), decoded)


def ray_vae_decode_temporal_partial_impl(worker, samples, job_rank=0, job_world_size=1):
    decode_progress.check_cancel(force=True)
    _validate_job_rank(job_rank, job_world_size)

    vae = worker.vae_model
    if vae_decode_mode(vae) != "temporal":
        raise ValueError("Distributed temporal decode requires a stock H3 video VAE.")
    model = vae.first_stage_model
    latent = samples["samples"]
    if _is_nested_tensor(latent) or latent.ndim != 5:
        raise ValueError("Distributed temporal decode requires a 5D video latent.")
    if splits_by_rows(model, latent.shape[2], job_world_size):
        memory_used = vae.memory_used_decode(latent.shape, vae.vae_dtype)
        with _decode_vram_reserve(vae, memory_used):
            model_management.load_models_gpu([vae.patcher], memory_required=memory_used, force_full_load=vae.disable_offload)
            with model_management.cuda_device_context(vae.device):
                return _decode_rows_partial(vae, latent, job_rank, job_world_size)
    if latent.shape[2] == 1:
        raise ValueError("H3 still latents require native VAE decoding.")

    output_shape = tuple(model.decode_output_shape(latent.shape))
    pad_tokens, num_chunks = model._decode_temporal_chunks(latent.shape[2])
    chunks = []
    chunk_indices = range(job_rank, num_chunks, job_world_size)
    part = f"rank{job_rank}"
    decode_progress.write(part, 0, len(chunk_indices))
    if chunk_indices:
        memory_used = vae.memory_used_decode(latent.shape, vae.vae_dtype)
        with _decode_vram_reserve(vae, memory_used), model_management.cuda_device_context(vae.device):
            model_management.load_models_gpu([vae.patcher], memory_required=memory_used, force_full_load=vae.disable_offload)
            for chunk_index in chunk_indices:
                decode_progress.check_cancel()
                start = chunk_index * model.tokens_chunk_size
                end = min(start + model.tokens_chunk_size + model.token_overlap, latent.shape[2] + pad_tokens)
                clip_z = latent[:, :, start:min(end, latent.shape[2])].to(device=vae.device, dtype=vae.vae_dtype)
                mean = model.latents_mean.view(1, -1, 1, 1, 1).to(clip_z)
                std = model.latents_std.view(1, -1, 1, 1, 1).to(clip_z)
                clip_z = clip_z * std + mean
                if end > latent.shape[2]:
                    pad_z = clip_z[:, :, -1:].repeat(1, 1, end - latent.shape[2], 1, 1)
                    clip_z = torch.cat([clip_z, pad_z], dim=2)
                    del pad_z
                clip_dec = model._adaptive_decode(clip_z)
                chunks.append((chunk_index, clip_dec.to(device="cpu", copy=True)))
                del clip_dec, clip_z
                decode_progress.check_cancel()
                decode_progress.write(part, len(chunks), len(chunk_indices))

    return {
        "num_chunks": num_chunks,
        "output_shape": output_shape,
        "chunks": chunks,
    }


def _collect_temporal_chunks(worker_partials):
    if not worker_partials:
        raise ValueError("Distributed temporal decode received no worker results.")

    num_chunks = worker_partials[0]["num_chunks"]
    output_shape = tuple(worker_partials[0]["output_shape"])
    collected = {}
    for worker_result in worker_partials:
        if worker_result["num_chunks"] != num_chunks or tuple(worker_result["output_shape"]) != output_shape:
            raise ValueError("Distributed temporal decode workers returned inconsistent chunk plans.")
        for chunk_index, chunk in worker_result["chunks"]:
            if not 0 <= chunk_index < num_chunks or chunk_index in collected:
                raise ValueError(f"Distributed temporal decode received an invalid or duplicate chunk {chunk_index}.")
            collected[chunk_index] = chunk

    missing = [i for i in range(num_chunks) if i not in collected]
    if missing:
        raise ValueError(f"Distributed temporal decode is missing chunk(s) {missing}.")
    return output_shape, [collected[i] for i in range(num_chunks)]


def combine_temporal_vae_chunks(model, device, output_shape, chunks):
    decode_progress.check_cancel(force=True)
    decode_progress.write("combine", 0, len(chunks))
    chunk_dec = model.tokens_chunk_size * model.vae_ratio_t
    split_count = int(model.token_drop > 0) + 1
    dec = torch.empty(output_shape, dtype=torch.float32, device="cpu")
    dec_overlap = None
    write_pos = 0

    def write_part(part):
        nonlocal write_pos
        decode_progress.check_cancel()
        part_frames = part.shape[2]
        if part_frames <= 0:
            return
        part = model._finalize_pixels(part)
        copy_frames = min(part_frames, max(0, dec.shape[2] - write_pos))
        if copy_frames > 0:
            dec[:, :, write_pos:write_pos + copy_frames].copy_(part[:, :, :copy_frames])
            write_pos += copy_frames

    for chunk_index, chunk in enumerate(chunks):
        decode_progress.check_cancel()
        clip_dec = chunk.to(device)
        for j in range(split_count):
            start = j * chunk_dec
            end = min(start + chunk_dec, clip_dec.shape[2])
            clip_dec_chunk = clip_dec[:, :, start:end][:, :, model.frame_pre_padding:]
            if j == 0:
                if dec_overlap is not None:
                    clip_dec_chunk = model.blend(dec_overlap, clip_dec_chunk, model.frame_overlap, dim=-3)
                    dec_overlap = None
                write_part(clip_dec_chunk)
            else:
                dec_overlap = clip_dec_chunk.clone()

        if chunk_index == len(chunks) - 1 and dec_overlap is not None:
            write_part(dec_overlap)
            dec_overlap = None
        del clip_dec, clip_dec_chunk
        decode_progress.check_cancel()
        decode_progress.write("combine", chunk_index + 1, len(chunks))

    if write_pos != dec.shape[2]:
        raise ValueError(f"Distributed temporal decode wrote {write_pos} frames, expected {dec.shape[2]}.")
    return dec


def ray_vae_decode_temporal_combine_impl(worker, worker_partials):
    vae = worker.vae_model
    if worker_partials and isinstance(worker_partials[0], dict) and worker_partials[0].get("mode") == "rows":
        with model_management.cuda_device_context(vae.device):
            decoded = combine_row_vae_tiles(vae.first_stage_model, vae.device, worker_partials)
        return ray_vae_decode_finalize_impl(worker, decoded)
    output_shape, chunks = _collect_temporal_chunks(worker_partials)
    with model_management.cuda_device_context(vae.device):
        decoded = combine_temporal_vae_chunks(vae.first_stage_model, vae.device, output_shape, chunks)
    return ray_vae_decode_finalize_impl(worker, decoded)


def ray_vae_decode_partial_impl(worker, samples, tile_size, overlap=64, temporal_size=64, temporal_overlap=8, job_rank=0, job_world_size=1):
    import comfy.model_management as model_management

    _validate_job_rank(job_rank, job_world_size)
    decode_progress.check_cancel(force=True)

    vae = worker.vae_model

    latent = samples["samples"]
    if _is_nested_tensor(latent):
        raise ValueError(
            "Distributed VAE (Ray) cannot decode structured/nested latents. "
            "Use LTXVSeparateAVLatent to prepare latents, then use normal ComfyUI VAE Decode."
        )
    if getattr(vae, "_raylight_comfy_has_chunked_io", False):
        raise ValueError(
            "Distributed VAE (Ray) cannot decode this VAE type. "
            "Use normal ComfyUI VAE Decode for VAEs with chunked I/O (e.g., LTX 2.x/2.3)."
        )
    if vae.handles_tiling:
        raise ValueError(
            "Distributed VAE (Ray) cannot externally tile this VAE. "
            "Use SeedVR2 VAE Decode Distributed (Ray) for SeedVR2."
        )
    if tile_size < overlap * 4:
        overlap = tile_size // 4

    compression = vae.spacial_compression_decode()
    tile_x = tile_size // compression
    tile_y = tile_size // compression
    overlap_latent = overlap // compression

    memory_used = vae.memory_used_decode(latent.shape, vae.vae_dtype)
    model_management.load_models_gpu([vae.patcher], memory_required=memory_used, force_full_load=vae.disable_offload)

    decode_dtype = vae.vae_output_dtype()
    upscale = vae.upscale_ratio
    index_formula = getattr(vae, "upscale_index_formula", None)
    spatial_dims = latent.ndim - 2

    extra_channels = getattr(vae, "extra_1d_channel", None)

    upscale_0 = _get_upscale_func(upscale, 0)
    upscale_1 = _get_upscale_func(upscale, 1) if spatial_dims >= 2 else None
    upscale_2 = _get_upscale_func(upscale, 2) if spatial_dims >= 3 else None

    pos_0 = _get_pos_func(index_formula, upscale, 0)
    pos_1 = _get_pos_func(index_formula, upscale, 1) if spatial_dims >= 2 else None
    pos_2 = _get_pos_func(index_formula, upscale, 2) if spatial_dims >= 3 else None

    partials = []
    part = f"rank{job_rank}"
    done = 0

    if spatial_dims == 1 or extra_channels is not None:
        if latent.ndim == 3:
            partial_latent = latent
        else:
            og_shape = latent.shape
            partial_latent = latent.reshape((og_shape[0], og_shape[1] * og_shape[2], -1))

        if extra_channels is not None:
            og_C = partial_latent.shape[1] // extra_channels
        else:
            og_C = partial_latent.shape[1]

        tile_ranges = _compute_1d_tile_ranges(partial_latent.shape[2], tile_x, overlap_latent)
        total = len(range(job_rank, len(tile_ranges), job_world_size))
        decode_progress.write(part, 0, total)

        tiles = []
        job_index = 0
        with model_management.cuda_device_context(vae.device):
            for x, x_end in tile_ranges:
                if job_index % job_world_size == job_rank:
                    decode_progress.check_cancel()
                    tile = partial_latent[:, :, x:x_end]
                    if extra_channels is not None:
                        tile = tile.reshape(tile.shape[0], og_C, extra_channels, -1)
                    decoded = vae.first_stage_model.decode(tile.to(vae.device, dtype=vae.vae_dtype))
                    if extra_channels is not None:
                        decoded = decoded.reshape(decoded.shape[0], -1, decoded.shape[-1])
                    x_out = _round_upscale(pos_0, x)
                    tiles.append((x, x_out, decoded.to(device="cpu", dtype=decode_dtype, copy=True)))
                    done += 1
                    decode_progress.check_cancel()
                    decode_progress.write(part, done, total)
                job_index += 1

        output_shape = [partial_latent.shape[0], vae.output_channels]
        output_shape.append(_round_upscale(upscale_0, partial_latent.shape[2]))

        partials.append({
            "output_shape": tuple(output_shape),
            "spatial_dims": 1,
            "pass_index": 0,
            "latent_spatial_shape": (partial_latent.shape[2],),
            "overlap_latent": overlap_latent,
            "feather": _compute_feather(upscale, overlap_latent, 1),
            "tiles": tiles,
        })

    elif spatial_dims == 2:
        pass_ranges = [
            _compute_2d_tile_ranges(latent.shape[2], latent.shape[3], pass_tile_y, pass_tile_x, overlap_latent)
            for pass_tile_x, pass_tile_y in ((tile_x // 2, tile_y * 2), (tile_x * 2, tile_y // 2), (tile_x, tile_y))
        ]
        total = sum(len(range(job_rank, len(ranges), job_world_size)) for ranges in pass_ranges)
        decode_progress.write(part, 0, total)
        for pass_idx, tile_ranges in enumerate(pass_ranges):

            tiles = []
            job_index = 0
            with model_management.cuda_device_context(vae.device):
                for y, y_end, x, x_end in tile_ranges:
                    if job_index % job_world_size == job_rank:
                        decode_progress.check_cancel()
                        tile = latent[:, :, y:y_end, x:x_end]
                        decoded = vae.first_stage_model.decode(tile.to(vae.device, dtype=vae.vae_dtype))
                        y_out = _round_upscale(pos_0, y)
                        x_out = _round_upscale(pos_1, x)
                        tiles.append((y, x, y_out, x_out, decoded.to(device="cpu", dtype=decode_dtype, copy=True)))
                        done += 1
                        decode_progress.check_cancel()
                        decode_progress.write(part, done, total)
                    job_index += 1

            output_shape = [latent.shape[0], vae.output_channels]
            output_shape.append(_round_upscale(upscale_0, latent.shape[2]))
            output_shape.append(_round_upscale(upscale_1, latent.shape[3]))

            partials.append({
                "output_shape": tuple(output_shape),
                "spatial_dims": 2,
                "pass_index": pass_idx,
                "latent_spatial_shape": (latent.shape[2], latent.shape[3]),
                "overlap_latent": overlap_latent,
                "feather": _compute_feather(upscale, overlap_latent, 2),
                "tiles": tiles,
            })

    elif spatial_dims == 3:
        tile_ranges = _compute_2d_tile_ranges(latent.shape[3], latent.shape[4], tile_y, tile_x, overlap_latent)
        total = len(range(job_rank, len(tile_ranges), job_world_size))
        decode_progress.write(part, 0, total)

        tiles = []
        job_index = 0
        with model_management.cuda_device_context(vae.device):
            for y, y_end, x, x_end in tile_ranges:
                if job_index % job_world_size == job_rank:
                    decode_progress.check_cancel()
                    tile = latent[:, :, :, y:y_end, x:x_end]
                    decoded = vae.first_stage_model.decode(tile.to(vae.device, dtype=vae.vae_dtype))
                    y_out = _round_upscale(pos_1, y)
                    x_out = _round_upscale(pos_2, x)
                    tiles.append((y, x, y_out, x_out, decoded.to(device="cpu", dtype=decode_dtype, copy=True)))
                    done += 1
                    decode_progress.check_cancel()
                    decode_progress.write(part, done, total)
                job_index += 1

        output_shape = [latent.shape[0], vae.output_channels]
        output_shape.append(_round_upscale(upscale_0, latent.shape[2]))
        output_shape.append(_round_upscale(upscale_1, latent.shape[3]))
        output_shape.append(_round_upscale(upscale_2, latent.shape[4]))

        partials.append({
            "output_shape": tuple(output_shape),
            "spatial_dims": 3,
            "pass_index": 0,
            "latent_spatial_shape": (latent.shape[3], latent.shape[4]),
            "overlap_latent": overlap_latent,
            "feather": _compute_feather(upscale, overlap_latent, 3),
            "tiles": tiles,
        })

    else:
        raise ValueError(f"Unsupported VAE latent dimensions: {spatial_dims}")

    decode_progress.check_cancel()
    return partials


def _normalize_worker_result(worker_result):
    if worker_result is None:
        raise ValueError("Distributed VAE decode received a None worker result.")
    if isinstance(worker_result, dict):
        return [worker_result]
    if not isinstance(worker_result, (list, tuple)):
        raise ValueError(f"Distributed VAE decode worker returned invalid result type {type(worker_result).__name__}.")
    if len(worker_result) == 0:
        raise ValueError("Distributed VAE decode worker returned an empty result list.")
    return list(worker_result)


def _validate_worker_passes(worker_partials, expected_passes, spatial_dims):
    for i, worker_result in enumerate(worker_partials):
        partials = _normalize_worker_result(worker_result)
        pass_indices = set()
        for partial in partials:
            if partial["spatial_dims"] != spatial_dims:
                raise ValueError(
                    f"Distributed VAE decode worker {i} returned inconsistent spatial dimensions "
                    f"(expected {spatial_dims}, got {partial['spatial_dims']})."
                )
            idx = partial["pass_index"]
            if idx in pass_indices:
                raise ValueError(f"Distributed VAE decode worker {i} has duplicate pass index {idx}.")
            pass_indices.add(idx)
        if pass_indices != expected_passes:
            missing = expected_passes - pass_indices
            extra = pass_indices - expected_passes
            parts = []
            if missing:
                parts.append(f"missing {sorted(missing)}")
            if extra:
                parts.append(f"unexpected {sorted(extra)}")
            raise ValueError(f"Distributed VAE decode worker {i} has incorrect pass(es): {', '.join(parts)}.")


def combine_dist_vae_partials(worker_partials):
    decode_progress.check_cancel(force=True)
    if not worker_partials:
        raise ValueError("Distributed VAE decode received no worker results.")

    first_result = _normalize_worker_result(worker_partials[0])
    first_partial = first_result[0]
    spatial_dims = first_partial["spatial_dims"]
    if spatial_dims == 2:
        expected_passes = {0, 1, 2}
    else:
        expected_passes = {0}

    _validate_worker_passes(worker_partials, expected_passes, spatial_dims)

    passes = {}
    for worker_result in worker_partials:
        partials = _normalize_worker_result(worker_result)
        for partial in partials:
            idx = partial["pass_index"]
            passes.setdefault(idx, []).append(partial)

    decoded_passes = []
    total = sum(len(partial["tiles"]) for group in passes.values() for partial in group)
    done = 0
    decode_progress.write("combine", 0, total)
    for pass_index in sorted(passes.keys()):
        decode_progress.check_cancel()
        group = passes[pass_index]
        first = group[0]
        output_shape = tuple(first["output_shape"])
        overlap_latent = first["overlap_latent"]
        latent_spatial_shape = first["latent_spatial_shape"]
        feather = first["feather"]

        for partial in group:
            if tuple(partial["output_shape"]) != output_shape:
                raise ValueError("Distributed VAE decode workers returned different output shapes.")
            if partial["spatial_dims"] != spatial_dims:
                raise ValueError("Distributed VAE decode workers returned inconsistent spatial dimensions.")
            if partial["overlap_latent"] != overlap_latent:
                raise ValueError("Distributed VAE decode workers returned inconsistent overlap metadata.")
            if tuple(partial["latent_spatial_shape"]) != tuple(latent_spatial_shape):
                raise ValueError("Distributed VAE decode workers returned inconsistent latent spatial shapes.")
            if partial["feather"] != feather:
                raise ValueError("Distributed VAE decode workers returned inconsistent feather metadata.")

        if spatial_dims == 1:
            output = torch.zeros(output_shape, dtype=torch.float32)
            output_div = torch.zeros((1, 1, output_shape[-1]), dtype=torch.float32)
        elif spatial_dims == 2:
            output = torch.zeros(output_shape, dtype=torch.float32)
            output_div = torch.zeros((1, 1, output_shape[-2], output_shape[-1]), dtype=torch.float32)
        else:
            output = torch.zeros(output_shape, dtype=torch.float32)
            output_div = torch.zeros((1, 1, 1, output_shape[-2], output_shape[-1]), dtype=torch.float32)

        for partial in group:
            for tile in partial["tiles"]:
                decode_progress.check_cancel()
                decoded_tile = tile[-1]

                if spatial_dims == 1:
                    x, x_out = tile[0], tile[1]

                    if decoded_tile.ndim != 3:
                        raise ValueError(f"Distributed VAE decode returned invalid 1D tile shape {tuple(decoded_tile.shape)}.")
                    if decoded_tile.shape[0] != output_shape[0]:
                        raise ValueError(f"Distributed VAE decode returned invalid batch dimension {decoded_tile.shape[0]}.")
                    if decoded_tile.shape[1] != output_shape[1]:
                        raise ValueError(f"Distributed VAE decode returned invalid channel dimension {decoded_tile.shape[1]}.")

                    tile_w_out = decoded_tile.shape[2]
                    if x_out < 0 or x_out + tile_w_out > output_shape[-1]:
                        raise ValueError("Distributed VAE decode returned a tile outside the output bounds.")

                    feather_axis = feather[0]
                    effective_feather = feather_axis if 0 < feather_axis < tile_w_out else 0
                    weight = _linear_feather(tile_w_out, effective_feather)

                    out_slice = output[:, :, x_out:x_out + tile_w_out]
                    div_slice = output_div[:, :, x_out:x_out + tile_w_out]
                    out_slice.add_(decoded_tile.float() * weight)
                    div_slice.add_(weight)

                elif spatial_dims == 2:
                    y, x, y_out, x_out = tile[0], tile[1], tile[2], tile[3]

                    if decoded_tile.ndim != 4:
                        raise ValueError(f"Distributed VAE decode returned invalid 2D tile shape {tuple(decoded_tile.shape)}.")
                    if decoded_tile.shape[0] != output_shape[0]:
                        raise ValueError(f"Distributed VAE decode returned invalid batch dimension {decoded_tile.shape[0]}.")
                    if decoded_tile.shape[1] != output_shape[1]:
                        raise ValueError(f"Distributed VAE decode returned invalid channel dimension {decoded_tile.shape[1]}.")

                    tile_h_out = decoded_tile.shape[2]
                    tile_w_out = decoded_tile.shape[3]
                    if y_out < 0 or y_out + tile_h_out > output_shape[-2]:
                        raise ValueError("Distributed VAE decode returned a tile outside the output bounds.")
                    if x_out < 0 or x_out + tile_w_out > output_shape[-1]:
                        raise ValueError("Distributed VAE decode returned a tile outside the output bounds.")

                    feather_y = feather[0] if 0 < feather[0] < tile_h_out else 0
                    feather_x = feather[1] if 0 < feather[1] < tile_w_out else 0
                    weight_y = _linear_feather(tile_h_out, feather_y)
                    weight_x = _linear_feather(tile_w_out, feather_x)

                    weight = weight_y.view(1, 1, -1, 1) * weight_x.view(1, 1, 1, -1)
                    out_slice = output[:, :, y_out:y_out + tile_h_out, x_out:x_out + tile_w_out]
                    div_slice = output_div[:, :, y_out:y_out + tile_h_out, x_out:x_out + tile_w_out]
                    out_slice.add_(decoded_tile.float() * weight)
                    div_slice.add_(weight)

                elif spatial_dims == 3:
                    y, x, y_out, x_out = tile[0], tile[1], tile[2], tile[3]

                    if decoded_tile.ndim != 5:
                        raise ValueError(f"Distributed VAE decode returned invalid 3D tile shape {tuple(decoded_tile.shape)}.")
                    if decoded_tile.shape[0] != output_shape[0]:
                        raise ValueError(f"Distributed VAE decode returned invalid batch dimension {decoded_tile.shape[0]}.")
                    if decoded_tile.shape[1] != output_shape[1]:
                        raise ValueError(f"Distributed VAE decode returned invalid channel dimension {decoded_tile.shape[1]}.")
                    if decoded_tile.shape[2] != output_shape[2]:
                        raise ValueError(f"Distributed VAE decode returned invalid temporal dimension {decoded_tile.shape[2]}, expected {output_shape[2]}.")

                    tile_h_out = decoded_tile.shape[3]
                    tile_w_out = decoded_tile.shape[4]
                    if y_out < 0 or y_out + tile_h_out > output_shape[-2]:
                        raise ValueError("Distributed VAE decode returned a tile outside the output bounds.")
                    if x_out < 0 or x_out + tile_w_out > output_shape[-1]:
                        raise ValueError("Distributed VAE decode returned a tile outside the output bounds.")

                    feather_y = feather[0] if 0 < feather[0] < tile_h_out else 0
                    feather_x = feather[1] if 0 < feather[1] < tile_w_out else 0
                    weight_y = _linear_feather(tile_h_out, feather_y)
                    weight_x = _linear_feather(tile_w_out, feather_x)

                    weight = weight_y.view(1, 1, 1, -1, 1) * weight_x.view(1, 1, 1, 1, -1)
                    out_slice = output[:, :, :, y_out:y_out + tile_h_out, x_out:x_out + tile_w_out]
                    div_slice = output_div[:, :, :, y_out:y_out + tile_h_out, x_out:x_out + tile_w_out]
                    out_slice.add_(decoded_tile.float() * weight)
                    div_slice.add_(weight)

                done += 1
                decode_progress.check_cancel()
                decode_progress.write("combine", done, total)

        if torch.any(output_div == 0):
            raise RuntimeError("Distributed VAE decode did not cover the complete output.")
        decoded_passes.append(output / output_div)

    decoded = decoded_passes[0]
    if len(decoded_passes) > 1:
        decoded = sum(decoded_passes) / len(decoded_passes)
    decode_progress.check_cancel()
    return decoded


def normalize_seedvr2_latent(latent, latent_channels):
    if latent.ndim == 5:
        if latent.shape[1] != latent_channels:
            raise ValueError(
                f"SeedVR2 distributed decode expected {latent_channels} latent channels, got shape {tuple(latent.shape)}."
            )
        return latent
    if latent.ndim == 4:
        if latent.shape[1] % latent_channels != 0:
            raise ValueError(
                "SeedVR2 distributed decode expected a collapsed latent shaped "
                f"(B, {latent_channels}*T, H, W), got shape {tuple(latent.shape)}."
            )
        return latent.reshape(latent.shape[0], latent_channels, -1, latent.shape[2], latent.shape[3])
    raise ValueError(
        "SeedVR2 distributed decode expected a 5-D (B, C, T, H, W) latent or "
        f"a collapsed 4-D latent, got shape {tuple(latent.shape)}."
    )


def seedvr2_spatial_tile_ranges(height, width, tile_size, overlap):
    tile_size = max(1, int(tile_size))
    overlap = min(max(0, int(overlap)), tile_size - 1)
    stride = max(1, tile_size - overlap)
    ranges = []
    for y in range(0, height, stride):
        y_end = min(y + tile_size, height)
        if y > 0 and y_end - y <= overlap:
            continue
        for x in range(0, width, stride):
            x_end = min(x + tile_size, width)
            if x > 0 and x_end - x <= overlap:
                continue
            ranges.append((y, y_end, x, x_end))
    return ranges, overlap


def ray_seedvr2_vae_decode_partial_impl(worker, samples, tile_size, overlap=64, job_rank=0, job_world_size=1):
    import comfy.model_management as model_management
    from comfy.ldm.seedvr.vae import VideoAutoencoderKLWrapper

    decode_progress.check_cancel(force=True)
    vae = worker.vae_model
    model = vae.first_stage_model
    if not isinstance(model, VideoAutoencoderKLWrapper):
        raise ValueError("SeedVR2 VAE Decode Distributed (Ray) requires a SeedVR2 VAE.")
    _validate_job_rank(job_rank, job_world_size)

    latent = normalize_seedvr2_latent(samples["samples"], vae.latent_channels)
    spatial_scale = model.spatial_downsample_factor
    temporal_scale = model.temporal_downsample_factor
    tile_latent = max(1, tile_size // spatial_scale)
    overlap_latent = max(0, overlap // spatial_scale)
    tile_ranges, overlap_latent = seedvr2_spatial_tile_ranges(
        latent.shape[3], latent.shape[4], tile_latent, overlap_latent
    )

    memory_shape = (
        1,
        latent.shape[1],
        latent.shape[2],
        min(tile_latent, latent.shape[3]),
        min(tile_latent, latent.shape[4]),
    )
    memory_used = vae.memory_used_decode(memory_shape, vae.vae_dtype)
    model_management.load_models_gpu([vae.patcher], memory_required=memory_used, force_full_load=vae.disable_offload)

    tiles = []
    job_index = 0
    part = f"rank{job_rank}"
    total = len(range(job_rank, latent.shape[0] * len(tile_ranges), job_world_size))
    decode_progress.write(part, 0, total)
    with model_management.cuda_device_context(vae.device):
        for batch_index in range(latent.shape[0]):
            for y, y_end, x, x_end in tile_ranges:
                if job_index % job_world_size == job_rank:
                    decode_progress.check_cancel()
                    tile = latent[batch_index:batch_index + 1, :, :, y:y_end, x:x_end]
                    decoded = model.decode(tile.to(device=vae.device, dtype=vae.vae_dtype))
                    tiles.append((batch_index, y, y_end, x, x_end, decoded.to(device="cpu", dtype=torch.float32, copy=True)))
                    decode_progress.check_cancel()
                    decode_progress.write(part, len(tiles), total)
                job_index += 1

    output_shape = (
        latent.shape[0],
        vae.output_channels,
        max(1, latent.shape[2] * temporal_scale - (temporal_scale - 1)),
        latent.shape[3] * spatial_scale,
        latent.shape[4] * spatial_scale,
    )
    decode_progress.check_cancel()
    return {
        "output_shape": output_shape,
        "latent_spatial_shape": (latent.shape[3], latent.shape[4]),
        "spatial_scale": spatial_scale,
        "overlap": overlap_latent,
        "feather": (round(spatial_scale * overlap_latent),) * 2,
        "tiles": tiles,
    }


def combine_seedvr2_vae_partials(worker_partials):
    decode_progress.check_cancel(force=True)
    if not worker_partials:
        raise ValueError("SeedVR2 distributed decode received no worker results.")

    first = worker_partials[0]
    output_shape = tuple(first["output_shape"])
    latent_height, latent_width = first["latent_spatial_shape"]
    spatial_scale = first["spatial_scale"]
    blend_overlap = first["overlap"] * spatial_scale
    expected_metadata = (
        tuple(first["latent_spatial_shape"]),
        spatial_scale,
        first["overlap"],
    )
    output = torch.zeros(output_shape, dtype=torch.float32)
    output_div = torch.zeros((output_shape[0], 1, 1, output_shape[3], output_shape[4]), dtype=torch.float32)
    ramp_cache = {}
    total = sum(len(partial["tiles"]) for partial in worker_partials)
    done = 0
    decode_progress.write("combine", 0, total)

    def get_ramp(steps):
        if steps not in ramp_cache:
            t = torch.linspace(0, 1, steps=steps, dtype=torch.float32)
            ramp_cache[steps] = 0.5 - 0.5 * torch.cos(t * torch.pi)
        return ramp_cache[steps]

    for partial in worker_partials:
        if tuple(partial["output_shape"]) != output_shape:
            raise ValueError("SeedVR2 distributed decode workers returned different output shapes.")
        metadata = (
            tuple(partial["latent_spatial_shape"]),
            partial["spatial_scale"],
            partial["overlap"],
        )
        if metadata != expected_metadata:
            raise ValueError("SeedVR2 distributed decode workers returned inconsistent tiling metadata.")
        for batch_index, y, y_end, x, x_end, tile in partial["tiles"]:
            decode_progress.check_cancel()
            if not 0 <= batch_index < output_shape[0]:
                raise ValueError(f"SeedVR2 distributed decode returned invalid batch index {batch_index}.")
            if tile.ndim != 5 or tile.shape[0] != 1 or tile.shape[1] != output_shape[1] or tile.shape[2] != output_shape[2]:
                raise ValueError(f"SeedVR2 distributed decode returned invalid tile shape {tuple(tile.shape)}.")
            tile = tile.float()
            overlap_y = min(blend_overlap, tile.shape[3] // 2)
            overlap_x = min(blend_overlap, tile.shape[4] // 2)
            weight_y = torch.ones(tile.shape[3], dtype=torch.float32)
            weight_x = torch.ones(tile.shape[4], dtype=torch.float32)
            if overlap_y > 0:
                ramp = get_ramp(overlap_y)
                if y > 0:
                    weight_y[:overlap_y] = ramp
                if y_end < latent_height:
                    weight_y[-overlap_y:] = 1.0 - ramp
            if overlap_x > 0:
                ramp = get_ramp(overlap_x)
                if x > 0:
                    weight_x[:overlap_x] = ramp
                if x_end < latent_width:
                    weight_x[-overlap_x:] = 1.0 - ramp

            weight = weight_y.view(1, 1, 1, -1, 1) * weight_x.view(1, 1, 1, 1, -1)
            y_out = y * spatial_scale
            x_out = x * spatial_scale
            if y_out + tile.shape[3] > output_shape[3] or x_out + tile.shape[4] > output_shape[4]:
                raise ValueError("SeedVR2 distributed decode returned a tile outside the output bounds.")
            output[batch_index:batch_index + 1, :, :, y_out:y_out + tile.shape[3], x_out:x_out + tile.shape[4]].add_(tile * weight)
            output_div[batch_index:batch_index + 1, :, :, y_out:y_out + tile.shape[3], x_out:x_out + tile.shape[4]].add_(weight)
            done += 1
            decode_progress.check_cancel()
            decode_progress.write("combine", done, total)

    if torch.any(output_div == 0):
        raise RuntimeError("SeedVR2 distributed decode did not cover the complete output.")
    decoded = output / output_div
    decode_progress.check_cancel()
    return decoded


def ray_vae_decode_finalize_impl(worker, decoded):
    decode_progress.check_cancel(force=True)
    decode_progress.write("finalize", 0, 1)
    images = worker.vae_model.process_output(decoded).movedim(1, -1)
    if len(images.shape) == 5:
        images = images.reshape(-1, images.shape[-3], images.shape[-2], images.shape[-1])
    images = images.cpu()
    decode_progress.check_cancel()
    decode_progress.write("finalize", 1, 1)
    return images
