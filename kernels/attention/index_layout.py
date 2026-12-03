"""Block-scaled Indexer tile and numeric types."""

import cutlass

TOKENS_PER_CTA = 128
HEADS = 32
HEAD_DIM = 128
TILE = (TOKENS_PER_CTA, HEADS, HEAD_DIM)
SCALE_VECTOR = 32
SF = cutlass.Float8E8M0FNU
FP4 = cutlass.Float4E2M1FN
FP8 = cutlass.Float8E4M3FN
FP32 = cutlass.Float32
