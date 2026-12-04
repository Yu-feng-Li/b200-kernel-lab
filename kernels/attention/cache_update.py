"""Quantize one projected KV row directly into the three cache representations."""

import triton
import triton.language as tl


@triton.jit
def _update(rows, decoded, packed, scales, tiled, row_stride: tl.constexpr,
            decoded_stride: tl.constexpr, packed_stride: tl.constexpr,
            scale_stride: tl.constexpr, tiled_stride: tl.constexpr, write_tiled: tl.constexpr):
    group = tl.program_id(0)
    batch = tl.program_id(1)
    channels = group * 32 + tl.arange(0, 32)
    x = tl.load(rows + batch * row_stride + channels).to(tl.float32)
    exponent = tl.ceil(tl.log2(tl.maximum(tl.max(tl.abs(x), 0) / 6.0, 2.0 ** -126)))
    exponent = tl.minimum(127.0, tl.maximum(-126.0, exponent))
    scale = tl.exp2(exponent)
    magnitude = tl.abs(x) / scale
    # E2M1 round-to-nearest, midpoint ties to the even code.
    code = (magnitude > 0.25).to(tl.int32) + (magnitude >= 0.75).to(tl.int32)
    code += (magnitude > 1.25).to(tl.int32) + (magnitude >= 1.75).to(tl.int32)
    code += (magnitude > 2.5).to(tl.int32) + (magnitude >= 3.5).to(tl.int32)
    code += (magnitude > 5.0).to(tl.int32)
    level = tl.where(code < 4, code * 0.5, tl.where(code < 6, code - 2, 2 * code - 8))
    tl.store(decoded + batch * decoded_stride + channels, tl.where(x < 0, -scale, scale) * level)
    signed = code | ((x < 0).to(tl.int32) << 3)
    lo, hi = tl.split(tl.reshape(signed, (16, 2)))
    tl.store(packed + batch * packed_stride + group * 16 + tl.arange(0, 16), lo | (hi << 4))
    biased = exponent.to(tl.int32) + 127
    tl.store(scales + batch * scale_stride + group, biased)
    if write_tiled:
        tl.store(tiled + batch * tiled_stride + group, biased)


def update_cache_row(rows, target, tiled_tail=None):
    decoded = target.k[:, 0, -1]
    packed = target.k_native[:, 0, -1]
    scales = target.k_scales[:, 0, -1]
    tiled = scales if tiled_tail is None else tiled_tail
    _update[(rows.shape[-1] // 32, rows.shape[0])](
        rows, decoded, packed, scales, tiled, rows.stride(0), decoded.stride(0),
        packed.stride(0), scales.stride(0), tiled.stride(0), tiled_tail is not None,
        num_warps=1,
    )




@triton.jit
def _project_cache(hidden, weight, latent, keys, scales, paged, batch_size: tl.constexpr,
                   tokens: tl.constexpr, hidden_dim: tl.constexpr, latent_dim: tl.constexpr,
                   index_dim: tl.constexpr, block_k: tl.constexpr):
    # Each CTA owns a complete index row or a contiguous panel of the latent projection.
    panel = tl.program_id(0)
    b = tl.arange(0, 16)
    col = panel * index_dim + tl.arange(0, index_dim)
    inner = tl.arange(0, block_k)
    accum = tl.full((16, index_dim), 0, tl.float32)
    for block in range(hidden_dim // block_k):
        k = block * block_k + inner
        x = tl.load(hidden + b[:, None] * hidden_dim + k[None, :],
                    mask=b[:, None] < batch_size, other=0)
        w = tl.load(weight + col[None, :] * hidden_dim + k[:, None])
        accum = tl.dot(x, w, accum)
    values = accum.to(tl.bfloat16).to(tl.float32)
    position = (b + 1) * tokens - 1
    if panel < latent_dim // index_dim:
        tl.store(latent + position[:, None] * latent_dim + col[None, :],
                 values, mask=b[:, None] < batch_size)
    else:
        factor = tl.maximum(tl.max(tl.abs(values), 1), 1e-12) / 448.
        encoded = tl.minimum(448., tl.maximum(-448., values / factor[:, None])).to(tl.float8e4nv)
        offset = tl.arange(0, index_dim)
        tl.store(keys + position[:, None] * index_dim + offset[None, :], encoded, mask=b[:, None] < batch_size)
        tl.store(scales + position, factor, mask=b < batch_size)
        page = position // 64 * (index_dim + 4) * 64
        dest = page + position % 64 * index_dim
        tl.store(paged + dest[:, None] + offset[None, :], encoded.to(tl.uint8, bitcast=True), mask=b[:, None] < batch_size)
        scale_ptr = (paged + page + 64 * index_dim).to(tl.pointer_type(tl.float32))
        tl.store(scale_ptr + position % 64, factor, mask=b < batch_size)


def project_fp8_cache(hidden, weight, latent, index, paged):
    batch, hidden_dim = hidden.shape
    rank, width = latent.k_native.shape[-1], index.k_native.shape[-1]
    if batch > 16 or rank % width or hidden_dim % 64:
        raise ValueError("Fused layer cache projection requires B <= 16 and complete output and K tiles")
    _project_cache[(rank // width + 1,)](
        hidden, weight, latent.k_native, index.k_native, index.k_scales, paged, batch,
        latent.k_native.shape[-2], hidden_dim, rank, width, 64, num_warps=4,
    )


@triton.jit
def _pack_queries(source, q, index_q, latent_width: tl.constexpr, index_width: tl.constexpr,
                  copies: tl.constexpr, tile: tl.constexpr):
    start = tl.program_id(0) * tile
    batch = tl.program_id(1)
    columns = start + tl.arange(0, tile)
    values = tl.load(source + batch * (latent_width + index_width) + columns)
    if start < latent_width:
        for copy in tl.static_range(copies):
            tl.store(q + (batch * copies + copy) * latent_width + columns, values)
    else:
        tl.store(index_q + batch * index_width + columns - latent_width, values)


def pack_queries(source, latent, index_q, copies):
    batch, width = source.shape
    latent_width = latent.numel() // (batch * copies)
    index_width = index_q.numel() // batch
    tile = 256
    if width != latent_width + index_width or latent_width % tile or index_width % tile:
        raise ValueError("FP8 query packing requires complete 256-element tiles")
    _pack_queries[(width // tile, batch)](source, latent, index_q, latent_width, index_width, copies, tile)
