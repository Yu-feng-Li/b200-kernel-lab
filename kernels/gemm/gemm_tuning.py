"""Static, GPU-independent selection of GEMM launch parameters."""

from itertools import accumulate


def expert_tile_ends(rows, cols, *, tile_m, tile_n):
    if not rows or min(rows) <= 0 or min(cols, tile_m, tile_n) <= 0:
        raise ValueError("Grouped GEMM needs a nonempty positive tile grid")
    n_tiles = (cols + tile_n - 1) // tile_n
    return tuple(accumulate(((m + tile_m - 1) // tile_m) * n_tiles for m in rows))


def initial_gemm_policy(case):
    m, n, k = case["M"], case["N"], case["K"]
    if (m, n, k) == (16, 1024, 5120):
        return dict(tile=(128, 64), cluster=(1, 1), splits=8)
    if m < 1024:
        return dict(tile=(128, 128), cluster=(1, 1))
    if (m, n, k) == (8192, 8192, 16384):
        return dict(tile=(256, 256), cluster=(2, 1), swizzle_size=4, raster_along_m=False)
    if (m, n, k) == (2048, 32768, 1024) and case["dtype"] == "mxfp4":
        return dict(tile=(256, 256), cluster=(2, 2))
    return dict(
        tile=(256, 192), cluster=(2, 2) if n == 4608 else (2, 1), early_acc_release=True,
    )
