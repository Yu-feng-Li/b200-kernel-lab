"""SM100 Indexer with CTA-local query reuse and pipelined packed K tiles."""
from functools import partial

from kernels.attention.indexer import build as production_build
from kernels.attention.indexer import build_topk
from kernels.attention.legacy.indexer_v2 import build as build_v2


def build(*args, **kwargs):
    return production_build(*args, **kwargs)


build.comparisons = (
    ("indexer_v2", build_v2),
    ("v3 · 1 tile", partial(build, tiles_per_cta=1)),
    ("v3 · 2 tiles", partial(build, tiles_per_cta=2)),
    ("v3 · 4 tiles", partial(build, tiles_per_cta=4)),
    ("v3 · 8 tiles / K2", partial(build, tiles_per_cta=8, k_stages=2)),
    ("v3 · 8 tiles / K3", partial(build, tiles_per_cta=8, k_stages=3)),
)
