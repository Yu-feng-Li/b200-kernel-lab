"""Block-scaled Indexer tile and numeric types."""

import cutlass

TOKENS_PER_CTA = 128
HEADS = 32
HEAD_DIM = 128
TILE = (TOKENS_PER_CTA, HEADS, HEAD_DIM)
FP8 = cutlass.Float8E4M3FN
FP32 = cutlass.Float32
