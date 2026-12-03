"""Prefill and MLA tensor-memory and MMA pipeline helpers."""

import cutlass
import cutlass.cute as cute

from kernels.attention.common import (
    copy_scales,
    mma_commit,
    mma_tile,
    tmem_thread_fence,
)
from kernels.attention.prefill_layout import FP32, GROUP, TILE
from kernels.common import iket

STAGES = 2
TMA_WARP = 4
MMA_WARP = 5
THREADS = (MMA_WARP + 1) * 32
TMEM_COLUMNS = 512
TILE_BYTES = TILE * (TILE // 2 + TILE // GROUP)


@cute.jit
def trace_push(sample, name: cutlass.Constexpr):
    if sample:
        iket.range_push(name)


@cute.jit
def trace_pop(sample):
    if sample:
        iket.range_pop()


@cute.jit
def issue_scores(
    mma, scores, fq, fk, s_sk, sf_q, sf_k, kv_full, score_full, score_empty,
    index, sample, score_stages: cutlass.Constexpr, steps: cutlass.Constexpr,
):
    kv_slot = index % STAGES
    score_slot = index % score_stages
    trace_push(sample, "wait_inputs")
    cute.arch.mbarrier_wait(kv_full + kv_slot, index // STAGES & 1)
    trace_pop(sample)
    trace_push(sample, "wait_score_slot")
    cute.arch.mbarrier_wait(score_empty + score_slot, (index // score_stages & 1) ^ 1)
    tmem_thread_fence(False)
    trace_pop(sample)
    trace_push(sample, "qk_mma")
    score = cute.make_tensor(scores.iterator + score_slot * TILE, scores.layout)
    copy_scales(s_sk[None, None, None, kv_slot], sf_k)
    mma_tile(mma, score, fq, fk, 0, kv_slot, sf_q, sf_k, False, steps)
    mma_commit(score_full + score_slot)
    trace_pop(sample)


@cute.jit
def correct_numerator(out_acc, load, store, reg, factor):
    # TMEM writes are warp-synchronous. A warp with unchanged row maxima skips them.
    if cute.arch.vote_any_sync(factor != FP32(1)):
        cute.copy(load, load.partition_S(out_acc), reg)
        for channel in cutlass.range_constexpr(0, TILE, 2):
            lo, hi = cute.arch.mul_packed_f32x2((reg[channel], reg[channel + 1]), (factor, factor))
            reg[channel] = lo
            reg[channel + 1] = hi
        cute.copy(store, reg, store.partition_D(out_acc))
        cute.arch.fence_view_async_tmem_store()
