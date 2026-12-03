"""Tensor-core score issue and split-KV reduction."""

import cutlass
import cutlass.cute as cute
import triton
import triton.language as tl

from kernels.attention.common import (
    copy_scales,
    mma_commit,
    mma_tile,
    tmem_thread_fence,
)
from kernels.attention.mla_layout import DIM, GROUP, GROUPS, ROWS
from kernels.common import iket

SCORE_STAGES = 2
SCALE_TILE = (ROWS, GROUPS)


@cute.jit
def issue_scores(
    mma, scores, fq, fk, s_sk, sf_q, sf_k, kv_full, score_full, score_empty, key,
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
    copy_scales(s_sk[None, None, None, kv_slot], sf_k)
    dst = cute.make_tensor(scores.iterator + score_slot * tokens, scores.layout)
    mma_tile(mma, dst, fq, fk, 0, kv_slot, sf_q, sf_k, False, DIM // GROUP)
    mma_commit(score_full + score_slot)
    iket.range_pop()


@triton.jit
def merge_splits(partial, lse, out, SPLITS: tl.constexpr, HEADS_COUNT: tl.constexpr, D: tl.constexpr,
                 CHANNELS: tl.constexpr):
    part, head, batch = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    splits = tl.arange(0, SPLITS)
    cols = part * CHANNELS + tl.arange(0, CHANNELS)
    head_index = (batch * SPLITS + splits) * HEADS_COUNT + head
    logsum = tl.load(lse + head_index)
    weights = tl.exp2(logsum - tl.max(logsum, axis=0))
    values = tl.load(partial + head_index[:, None] * D + cols[None, :])
    result = tl.sum(values * weights[:, None], axis=0) / tl.sum(weights, axis=0)
    tl.store(out + (batch * HEADS_COUNT + head) * D + cols, result)
