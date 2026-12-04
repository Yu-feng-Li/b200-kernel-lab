"""MLA layouts and FP8 probability packing."""

import cutlass

HEADS = 64
DIM = 512
ROWS = 128
GROUP = 32
GROUPS = DIM // GROUP
TMEM_COLUMNS = 512
LOG2_SCALE = 1.4426950408889634 / DIM**0.5
FP8 = cutlass.Float8E4M3FN
FP32 = cutlass.Float32
BF16 = cutlass.BFloat16
U32 = cutlass.Uint32
