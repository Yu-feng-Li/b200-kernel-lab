"""Static, GPU-independent launch parameter policies for SM100 FP4 GEMM.

Kept in `lab/` (Layer 0) so both the local client and remote worker can inspect
and test shape dispatch rules without importing CUDA/PyTorch.
"""

from itertools import accumulate


def expert_tile_ends(rows, cols, *, tile_m, tile_n):
    if not rows or min(rows) <= 0 or min(cols, tile_m, tile_n) <= 0:
        raise ValueError("Grouped GEMM needs a nonempty positive tile grid")
    n_tiles = (cols + tile_n - 1) // tile_n
    return tuple(accumulate(((m + tile_m - 1) // tile_m) * n_tiles for m in rows))


def initial_gemm_policy(case):
    m, n, k = case["M"], case["N"], case["K"]
    if (m, n, k) == (16, 1280, 5120):
        return dict(tile=(128, 64), cluster=(1, 1), splits=8)
    if m < 1024:
        return dict(tile=(128, 128), cluster=(1, 1))
    if (m, n, k) == (8192, 8192, 16384):
        return dict(tile=(256, 256), cluster=(2, 1), swizzle_size=4, raster_along_m=False)
    if (m, n, k) == (2048, 32768, 1280) and case["dtype"] == "mxfp4":
        return dict(tile=(256, 256), cluster=(2, 2))
    return dict(
        tile=(256, 192), cluster=(2, 2) if n == 4608 else (2, 1), early_acc_release=True,
    )


def decode_regime(m, n, k, sm_count=148):
    from math import ceil

    if ceil(n / 128) * ceil(m / 64) < sm_count / 8 and k >= 2048:
        return "underfilled"
    return "short_k" if k <= 1024 else "streaming"


def dense_nvfp4_policy(m, n, k, dtype="nvfp4"):
    """Choose tile parallelism and pipeline depth for dense SM100 GEMM."""

    if dtype != "nvfp4" or min(m, n, k) <= 0:
        raise ValueError("Expected positive dimensions and an NVFP4 workload")
    if n % 32 or k % 32:
        raise ValueError("Packed TMA operands require N and K divisible by 32")

    # Q expansion: exactly five K tiles. Narrow TMA stores without overlap
    # beat the deeper gate/up epilogue on this wide output.
    if (m, n, k) == (2048, 32768, 1280):
        return dict(tile=(256, 256), cluster=(2, 1), pdl=True, k_unroll=5,
                    raster_along_m=False, writeback_n=32, store_cache="first")

    if m > 128:
        # Wide output tiles amortize scheduling for compute-heavy matrices.
        # Short reductions use a static 2-CTA grid. Mid-length reductions overlap
        # CTA setup and unroll the K loop across four input stages.
        if k <= 1024:
            return dict(tile=(256, 256), cluster=(2, 1), pdl=True, k_unroll=2, raster_along_m=False)
        if k < 8192:
            # Prefill: overlap 64-column epilogue stores with the next subtile.
            return dict(tile=(256, 256), cluster=(2, 1), dynamic_schedule=True,
                        pdl=True, k_unroll=4, writeback_n=64, pipelined_store=True,
                        store_cache="first", raster_along_m=False, swizzle_size=1,
                        load_cache_policy=(None,) * 4)
        # G5: overlap 64-column TMA stores while retaining five operand stages.
        if (m, n, k) == (8192, 8192, 16384):
            return dict(tile=(256, 256), cluster=(2, 1), dynamic_schedule=True,
                        pdl=True, k_unroll=4, writeback_n=64, pipelined_store=True,
                        store_cache="first", raster_along_m=False, swizzle_size=16,
                        load_cache_policy=("last", None, None, None))
        # Other long reductions keep the original epilogue.
        return dict(tile=(256, 256), cluster=(2, 1), dynamic_schedule=True,
                    pdl=False, k_unroll=1, writeback_n=0, pipelined_store=False,
                    store_cache=None, raster_along_m=False, swizzle_size=16,
                    load_cache_policy=("last", None, None, None))

    # Swap the operands so the narrow MMA dimension follows logical M.
    width = min(64, max(8, 1 << (m - 1).bit_length()))
    k_mmas = 2 if k <= 1024 and k % 256 == 128 else 4
    k_tile = 64 * k_mmas
    return dict(tile=(128, width), one_tile=True, swap_ab=True, short_pipeline=True,
                direct_store=False, trim_k_tail=True, mainloop_k_instructions=k_mmas,
                ab_stage_limit=min(12, (k + k_tile - 1) // k_tile),
                load_cache_policy=(None,) * 4, pdl=True, late_wait=True,
                store_cache="first", k_unroll=2, resident=k <= 1024 or (m <= 16 and k <= 2304))


def dense_mxfp4_policy(case):
    shape = case["M"], case["N"], case["K"]
    if shape == (8192, 8192, 16384):
        return dict(tile=(256, 256), cluster=(2, 1), swizzle_size=8,
                    raster_along_m=False, dynamic_schedule=True)
    if shape == (4096, 4608, 5120):
        return dict(tile=(256, 256), cluster=(2, 1), raster_along_m=False, dynamic_schedule=True)
    return initial_gemm_policy(case)
