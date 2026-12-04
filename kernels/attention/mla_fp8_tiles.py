"""Shared SM100 MMA issue and E4M3 probability packing for latent decode."""

import cutlass
import cutlass.cute as cute
from cutlass._mlir.dialects import llvm
from cutlass.cute.nvgpu import tcgen05
from cutlass.cutlass_dsl import dsl_user_op

from kernels.attention.common import mma_commit, pack_fp8, tmem_thread_fence
from kernels.attention.mla_layout import DIM, FP32, GROUP, LOG2_SCALE, U32
from kernels.attention.mla_scores import SCORE_STAGES
from kernels.common import iket


@dsl_user_op
def maximum3(a, b, c, *, loc=None, ip=None):
    return FP32(llvm.inline_asm(
        FP32.mlir_type, [x.ir_value() for x in (a, b, c)], "max.f32 $0, $1, $2, $3;",
        "=f,f,f,f", has_side_effects=False, loc=loc, ip=ip,
    ))


@cute.jit
def pack_probabilities(
    logits, maximum, denominator, packed, row, slot, tokens: cutlass.Constexpr, gain: cutlass.Constexpr, peak, first_block,
):
    next_max = peak
    coeff = FP32(LOG2_SCALE)
    bias = -next_max * coeff
    factor = cute.math.exp2((maximum - next_max) * coeff, fastmath=True)
    denominator *= factor
    store = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), U32, num_bits_per_copy=128)
    words = cute.make_rmem_tensor((4,), U32)
    for block in cutlass.range_constexpr(tokens // 16):
        for word in cutlass.range_constexpr(4):
            i = block * 16 + word * 4
            a, b = cute.arch.fma_packed_f32x2((logits[i], logits[i + 1]), (coeff, coeff), (bias, bias))
            c, d = cute.arch.fma_packed_f32x2((logits[i + 2], logits[i + 3]), (coeff, coeff), (bias, bias))
            p0 = cute.math.exp2(a, fastmath=True)
            p1 = cute.math.exp2(b, fastmath=True)
            p2 = cute.math.exp2(c, fastmath=True)
            p3 = cute.math.exp2(d, fastmath=True)
            denominator += (p0 + p1) + (p2 + p3)
            words[word] = pack_fp8(p0 * gain, p1 * gain, p2 * gain, p3 * gain)
        cute.copy(store, words, packed[None, first_block + block, row, slot])
    return next_max, denominator, factor


@cute.jit
def dot_tile(mma, dst, lhs, rhs, lhs_stage, rhs_stage, accumulate, steps: cutlass.Constexpr):
    mma = cute.make_tiled_mma(mma.op)
    for step in cutlass.range_constexpr(steps):
        mma.set(tcgen05.Field.ACCUMULATE, accumulate if step == 0 else True)
        cute.gemm(mma, dst, lhs[None, None, step, lhs_stage], rhs[None, None, step, rhs_stage], dst)



@cute.jit
def issue_scores(
    mma, scores, fq, fk, kv_full, score_full, score_empty, key,
    tokens: cutlass.Constexpr, kv_stages: cutlass.Constexpr,
):
    kv_slot = key % kv_stages
    score_slot = key % SCORE_STAGES
    iket.range_push("wait_inputs")
    cute.arch.mbarrier_wait(kv_full + kv_slot, (key // kv_stages) & 1)
    cute.arch.mbarrier_wait(score_empty + score_slot, ((key // SCORE_STAGES) & 1) ^ 1)
    tmem_thread_fence(False)
    iket.range_pop()
    iket.range_push("qk_mma")
    dst = cute.make_tensor(scores.iterator + score_slot * tokens, scores.layout)
    dot_tile(mma, dst, fq, fk, 0, kv_slot, False, DIM // GROUP)
    mma_commit(score_full + score_slot)
    iket.range_pop()
