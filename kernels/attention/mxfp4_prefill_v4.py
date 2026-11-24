"""Causal MXFP4 prefill with TMEM numerators and asynchronous tile handoffs."""

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
import cutlass.utils as utils
import cutlass.utils.blackwell_helpers as sm100
import cutlass.utils.blockscaled_layout as blockscaled
from cutlass._mlir.dialects import llvm
from cutlass.cute.nvgpu import cpasync, tcgen05
from cutlass.cutlass_dsl import dsl_user_op

from kernels.attention.indexer_v1 import copy_scales, issue_load
from kernels.attention.mxfp4_prefill import (
    BF16, FP4, FP32, GROUP, SF, TILE, U8, U32,
    compile_prefill, streamed_probabilities,
)
from kernels.attention.mxfp4_prefill_v3 import build as build_v3
from kernels.common import iket


STAGES = 2
TMA_WARP = 4
MMA_WARP = 5
THREADS = (MMA_WARP + 1) * 32
TMEM_COLUMNS = 512
TILE_BYTES = TILE * (TILE // 2 + TILE // GROUP)


@dsl_user_op
def tmem_thread_fence(before, *, loc=None, ip=None):
    # Pair the TMEM proxy with a cross-warp mbarrier handoff.
    side = "before" if before else "after"
    llvm.inline_asm(
        None, [], f"tcgen05.fence::{side}_thread_sync;", "",
        has_side_effects=True, loc=loc, ip=ip,
    )


@cute.jit
def load_stage(atom, smem, gmem, tile, head, stage, barrier):
    dst, src = cpasync.tma_partition(
        atom, 0, cute.make_layout(1),
        cute.group_modes(smem, 0, 3), cute.group_modes(gmem, 0, 3),
    )
    dst, src = cute.filter_zeros(dst), cute.filter_zeros(src)
    cute.copy(atom, src[None, tile, 0, head], dst[None, stage], tma_bar_ptr=barrier)


@cute.jit
def mma_commit(barrier):
    with cute.arch.elect_one():
        tcgen05.commit(barrier)


@cute.jit
def trace_push(sample, name: cutlass.Constexpr):
    if sample:
        iket.range_push(name)


@cute.jit
def trace_pop(sample):
    if sample:
        iket.range_pop()


@cute.jit
def mma_tile(mma, dst, lhs, rhs, lhs_stage, rhs_stage, sf_a, sf_b, accumulate, steps: cutlass.Constexpr):
    mma = cute.make_tiled_mma(mma.op)
    for step in cutlass.range_constexpr(steps):
        mma.set(tcgen05.Field.ACCUMULATE, accumulate if step == 0 else True)
        mma.set(tcgen05.Field.SFA, sf_a[None, None, step].iterator)
        mma.set(tcgen05.Field.SFB, sf_b[None, None, step].iterator)
        cute.gemm(mma, dst, lhs[None, None, step, lhs_stage], rhs[None, None, step, rhs_stage], dst)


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


@cute.kernel
def forward(
    qk_mma: cute.TiledMma, pv_mma: cute.TiledMma,
    q_atom: cute.CopyAtom, q: cute.Tensor, k_atom: cute.CopyAtom, k: cute.Tensor,
    v_atom: cute.CopyAtom, v: cute.Tensor, sq_atom: cute.CopyAtom, sq: cute.Tensor,
    sk_atom: cute.CopyAtom, sk: cute.Tensor, sv_atom: cute.CopyAtom, sv: cute.Tensor,
    q_layout: cute.ComposedLayout, k_layout: cute.ComposedLayout,
    v_layout: cute.ComposedLayout, p_layout: cute.ComposedLayout,
    sq_layout: cute.Layout, sk_layout: cute.Layout, sv_layout: cute.Layout, sp_layout: cute.Layout,
    out: cute.Tensor, head_ratio: cutlass.Constexpr, head_dim: cutlass.Constexpr,
    value_panel: cutlass.Constexpr, score_stages: cutlass.Constexpr,
    trace_head_stride: cutlass.Constexpr,
):
    @cute.struct
    class Shared:
        q_full: cutlass.Int64
        kv_full: cute.struct.MemRange[cutlass.Int64, STAGES]
        kv_empty: cute.struct.MemRange[cutlass.Int64, STAGES]
        score_full: cute.struct.MemRange[cutlass.Int64, score_stages]
        score_empty: cute.struct.MemRange[cutlass.Int64, score_stages]
        p_full: cute.struct.MemRange[cutlass.Int64, STAGES]
        pv_full: cutlass.Int64
        tmem: cutlass.Int32

    tid, _, _ = cute.arch.thread_idx()
    q_block, q_head, panel = cute.arch.block_idx()
    kv_head = q_head // head_ratio
    value_panels = head_dim // value_panel
    sample = q_head % trace_head_stride == 0
    warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
    smem = utils.SmemAllocator()
    sync = smem.allocate(Shared)
    s_q = smem.allocate_tensor(FP4, q_layout.outer, 128, swizzle=q_layout.inner)
    s_k = smem.allocate_tensor(FP4, k_layout.outer, 128, swizzle=k_layout.inner)
    s_v = smem.allocate_tensor(FP4, v_layout.outer, 128, swizzle=v_layout.inner)
    s_p = smem.allocate_tensor(FP4, p_layout.outer, 128, swizzle=p_layout.inner)
    s_sq = smem.allocate_tensor(SF, sq_layout, 128)
    s_sk = smem.allocate_tensor(SF, sk_layout, 128)
    s_sv = smem.allocate_tensor(SF, sv_layout, 128)
    s_sp = smem.allocate_tensor(SF, sp_layout, 128)

    q_full = sync.q_full.ptr
    kv_full, kv_empty = sync.kv_full.data_ptr(), sync.kv_empty.data_ptr()
    score_full, score_empty = sync.score_full.data_ptr(), sync.score_empty.data_ptr()
    p_full, pv_full = sync.p_full.data_ptr(), sync.pv_full.ptr
    if warp == TMA_WARP:
        with cute.arch.elect_one():
            cute.arch.mbarrier_init(q_full, 1)
            cute.arch.mbarrier_init(pv_full, 1)
            for slot in cutlass.range_constexpr(STAGES):
                cute.arch.mbarrier_init(kv_full + slot, 1)
                cute.arch.mbarrier_init(kv_empty + slot, 1)
                cute.arch.mbarrier_init(p_full + slot, TILE)
            for slot in cutlass.range_constexpr(score_stages):
                cute.arch.mbarrier_init(score_full + slot, 1)
                cute.arch.mbarrier_init(score_empty + slot, TILE)
    cute.arch.mbarrier_init_fence()
    cute.arch.barrier()

    allocator = utils.TmemAllocator(
        sync.tmem.ptr,
        barrier_for_retrieve=pipeline.NamedBarrier(barrier_id=1, num_threads=THREADS),
    )
    allocator.allocate(TMEM_COLUMNS)
    allocator.wait_for_alloc()
    ptr = allocator.retrieve_ptr(FP32)
    allocator.relinquish_alloc_permit()
    score_layout = qk_mma.make_fragment_C(qk_mma.partition_shape_C((TILE, TILE))).layout
    value_layout = pv_mma.make_fragment_C(pv_mma.partition_shape_C((TILE, value_panel))).layout
    scores = cute.make_tensor(ptr, score_layout)
    out_acc = cute.make_tensor(ptr + score_stages * TILE, value_layout)
    qk_tile = (TILE, TILE, head_dim)
    pv_tile = (TILE, value_panel, TILE)
    q_scale = blockscaled.make_tmem_layout_sfa(
        qk_mma, qk_tile, GROUP, cute.slice_(sq_layout, (None, None, None, 0)),
    )
    k_scale = blockscaled.make_tmem_layout_sfb(
        qk_mma, qk_tile, GROUP, cute.slice_(sk_layout, (None, None, None, 0)),
    )
    p_scale = blockscaled.make_tmem_layout_sfa(
        pv_mma, pv_tile, GROUP, cute.slice_(sp_layout, (None, None, None, 0)),
    )
    v_scale = blockscaled.make_tmem_layout_sfb(
        pv_mma, pv_tile, GROUP, cute.slice_(sv_layout, (None, None, None, 0)),
    )
    scale_ptr = ptr + score_stages * TILE + value_panel
    sf_q = cute.make_tensor(cute.recast_ptr(scale_ptr, dtype=SF), q_scale)
    scale_ptr += tcgen05.find_tmem_tensor_col_offset(sf_q)
    sf_k = cute.make_tensor(cute.recast_ptr(scale_ptr, dtype=SF), k_scale)
    scale_ptr += tcgen05.find_tmem_tensor_col_offset(sf_k)
    sf_p = cute.make_tensor(cute.recast_ptr(scale_ptr, dtype=SF), p_scale)
    scale_ptr += tcgen05.find_tmem_tensor_col_offset(sf_p)
    sf_v = cute.make_tensor(cute.recast_ptr(scale_ptr, dtype=SF), v_scale)
    scale_columns = sum(tcgen05.find_tmem_tensor_col_offset(t) for t in (sf_q, sf_k, sf_p, sf_v))
    assert score_stages * TILE + value_panel + scale_columns <= TMEM_COLUMNS

    qk_thread = qk_mma.get_slice(0)
    pv_thread = pv_mma.get_slice(0)
    if warp == TMA_WARP:
        qt, kt, sqt, skt = (
            cute.local_tile(t, (TILE, head_dim), (None, None, None)) for t in (q, k, sq, sk)
        )
        vt, svt = (cute.local_tile(t, (value_panel, TILE), (None, None, None)) for t in (v, sv))
        q_bytes = TILE_BYTES * (head_dim // TILE)
        v_bytes = TILE_BYTES * (value_panel // TILE)
        trace_push(sample, "tma_issue_q")
        with cute.arch.elect_one():
            cute.arch.mbarrier_arrive_and_expect_tx(q_full, q_bytes)
        issue_load(q_atom, s_q, qk_thread.partition_A(qt), q_block, q_head, q_full)
        issue_load(sq_atom, s_sq, qk_thread.partition_A(sqt), q_block, q_head, q_full)
        trace_pop(sample)
        for key in range(q_block + 1):
            slot = key % STAGES
            parity = key // STAGES & 1
            trace_push(sample, "wait_kv_slot")
            cute.arch.mbarrier_wait(kv_empty + slot, parity ^ 1)
            trace_pop(sample)
            trace_push(sample, "tma_issue_kv")
            bar = kv_full + slot
            with cute.arch.elect_one():
                cute.arch.mbarrier_arrive_and_expect_tx(bar, q_bytes + v_bytes)
            value_tile = key * value_panels + panel
            load_stage(k_atom, s_k, qk_thread.partition_B(kt), key, kv_head, slot, bar)
            load_stage(sk_atom, s_sk, qk_thread.partition_B(skt), key, kv_head, slot, bar)
            load_stage(v_atom, s_v, pv_thread.partition_B(vt), value_tile, kv_head, slot, bar)
            load_stage(sv_atom, s_sv, pv_thread.partition_B(svt), value_tile, kv_head, slot, bar)
            trace_pop(sample)
    elif warp == MMA_WARP:
        fq, fk = qk_mma.make_fragment_A(s_q), qk_mma.make_fragment_B(s_k)
        fp, fv = pv_mma.make_fragment_A(s_p), pv_mma.make_fragment_B(s_v)
        cute.arch.mbarrier_wait(q_full, 0)
        copy_scales(s_sq[None, None, None, 0], sf_q)
        issue_scores(
            qk_mma, scores, fq, fk, s_sk, sf_q, sf_k, kv_full, score_full, score_empty,
            cutlass.Int32(0), sample, score_stages, head_dim // 64,
        )
        for key in range(q_block + 1):
            # QK for the next key tile runs while this tile's P is produced.
            if key < q_block:
                issue_scores(
                    qk_mma, scores, fq, fk, s_sk, sf_q, sf_k, kv_full, score_full, score_empty,
                    key + 1, sample, score_stages, head_dim // 64,
                )
            slot = key % STAGES
            parity = key // STAGES & 1
            trace_push(sample, "wait_probability")
            cute.arch.mbarrier_wait(p_full + slot, parity)
            tmem_thread_fence(False)
            trace_pop(sample)
            trace_push(sample, "pv_mma")
            copy_scales(s_sp[None, None, None, slot], sf_p)
            copy_scales(s_sv[None, None, None, slot], sf_v)
            mma_tile(pv_mma, out_acc, fp, fv, slot, slot, sf_p, sf_v, key != 0, TILE // 64)
            mma_commit(pv_full)
            mma_commit(kv_empty + slot)
            trace_pop(sample)
    else:
        identity = qk_thread.partition_C(cute.make_identity_tensor((TILE, TILE)))
        load_atom = cute.make_copy_atom(tcgen05.Ld32x32bOp(tcgen05.Repetition.x128), FP32)
        store_atom = cute.make_copy_atom(tcgen05.St32x32bOp(tcgen05.Repetition.x128), FP32)
        load = tcgen05.make_tmem_copy(load_atom, scores).get_slice(tid)
        store = tcgen05.make_tmem_copy(store_atom, scores).get_slice(tid)
        coords = load.partition_D(identity)
        reg = cute.make_rmem_tensor(coords.shape, FP32)
        maximum = FP32(float("-inf"))
        denominator = FP32(0)
        for key in range(q_block + 1):
            slot = key % STAGES
            parity = key // STAGES & 1
            score_slot = key % score_stages
            trace_push(sample, "wait_qk")
            cute.arch.mbarrier_wait(score_full + score_slot, key // score_stages & 1)
            tmem_thread_fence(False)
            trace_pop(sample)
            trace_push(sample, "softmax_quantize_p")
            score = cute.make_tensor(scores.iterator + score_slot * TILE, scores.layout)
            cute.copy(load, load.partition_S(score), reg)
            cute.arch.fence_view_async_tmem_load()
            tmem_thread_fence(True)
            cute.arch.mbarrier_arrive(score_empty + score_slot)
            p = cute.make_tensor(
                cute.recast_ptr(s_p[None, None, None, slot].iterator, swizzle_=p_layout.inner, dtype=U32),
                cute.make_layout((TILE, TILE // 8), stride=(TILE // 8, 1)),
            )
            ps = cute.make_tensor(
                cute.recast_ptr(s_sp[None, None, None, slot].iterator, dtype=U8),
                cute.make_layout(((32, 4), 4), stride=((16, 4), 1)),
            )
            maximum, denominator, factor = streamed_probabilities(
                reg, coords, p, ps, maximum, denominator, key == q_block,
                1.4426950408889634 / head_dim**0.5,
            )
            cute.arch.fence_proxy("async.shared", space="cta")
            trace_pop(sample)
            if key != 0:
                # The other P slot may still be read by the preceding PV while we quantize P.
                trace_push(sample, "wait_pv")
                cute.arch.mbarrier_wait(pv_full, (key - 1) & 1)
                tmem_thread_fence(False)
                trace_pop(sample)
                trace_push(sample, "correct_o")
                for fragment in cutlass.range_constexpr(value_panel // TILE):
                    part = cute.make_tensor(out_acc.iterator + fragment * TILE, score_layout)
                    correct_numerator(part, load, store, reg, factor)
                tmem_thread_fence(True)
                trace_pop(sample)
            cute.arch.mbarrier_arrive(p_full + slot)
        trace_push(sample, "wait_pv")
        cute.arch.mbarrier_wait(pv_full, q_block & 1)
        tmem_thread_fence(False)
        trace_pop(sample)
        trace_push(sample, "final_store")
        inv = cute.arch.rcp_approx(denominator)
        for fragment in cutlass.range_constexpr(value_panel // TILE):
            part = cute.make_tensor(out_acc.iterator + fragment * TILE, score_layout)
            cute.copy(load, load.partition_S(part), reg)
            channel = panel * value_panel + fragment * TILE
            for i in cutlass.range_constexpr(TILE):
                row, col = coords[i]
                out[q_block * TILE + row, channel + col, q_head] = (reg[i] * inv).to(BF16)
        cute.arch.fence_view_async_tmem_load()
        trace_pop(sample)
    cute.arch.barrier()
    allocator.free(ptr)


@cute.jit
def dispatch(
    q_ptr: cute.Pointer, k_ptr: cute.Pointer, v_ptr: cute.Pointer,
    sq_ptr: cute.Pointer, sk_ptr: cute.Pointer, sv_ptr: cute.Pointer, o_ptr: cute.Pointer,
    batches: cutlass.Constexpr, heads: cutlass.Constexpr, kv_heads: cutlass.Constexpr,
    seq: cutlass.Constexpr, head_dim: cutlass.Constexpr, value_panel: cutlass.Constexpr,
    score_stages: cutlass.Constexpr, trace_head_stride: cutlass.Constexpr, stream: cuda.CUstream,
):
    q_shape = (seq, head_dim, batches * heads)
    k_shape = (seq, head_dim, batches * kv_heads)
    v_shape = (seq * head_dim // TILE, TILE, batches * kv_heads)
    q = cute.make_tensor(q_ptr, cute.make_layout(q_shape, stride=(head_dim, 1, seq * head_dim)))
    k = cute.make_tensor(k_ptr, cute.make_layout(k_shape, stride=(head_dim, 1, seq * head_dim)))
    v = cute.make_tensor(v_ptr, cute.make_layout(v_shape, stride=(TILE, 1, seq * head_dim)))
    sq, sk, sv = (
        cute.make_tensor(ptr, blockscaled.tile_atom_to_shape_SF(shape, GROUP))
        for ptr, shape in ((sq_ptr, q_shape), (sk_ptr, k_shape), (sv_ptr, v_shape))
    )
    out = cute.make_tensor(o_ptr, cute.make_layout(q_shape, stride=(1, seq, seq * head_dim)))
    group = tcgen05.CtaGroup.ONE
    qk_mma = cute.make_tiled_mma(tcgen05.MmaMXF4Op((TILE, TILE, 64), group, tcgen05.OperandSource.SMEM))
    pv_mma = cute.make_tiled_mma(tcgen05.MmaMXF4Op((TILE, value_panel, 64), group, tcgen05.OperandSource.SMEM))
    qk_tile = (TILE, TILE, head_dim)
    pv_tile = (TILE, value_panel, TILE)
    q_layout = sm100.make_smem_layout_a(qk_mma, qk_tile, FP4, 1)
    k_layout = sm100.make_smem_layout_b(qk_mma, qk_tile, FP4, STAGES)
    v_layout = sm100.make_smem_layout_b(pv_mma, pv_tile, FP4, STAGES)
    p_layout = sm100.make_smem_layout_a(pv_mma, pv_tile, FP4, STAGES)
    sq_layout = blockscaled.make_smem_layout_sfa(qk_mma, qk_tile, GROUP, 1)
    sk_layout = blockscaled.make_smem_layout_sfb(qk_mma, qk_tile, GROUP, STAGES)
    sv_layout = blockscaled.make_smem_layout_sfb(pv_mma, pv_tile, GROUP, STAGES)
    sp_layout = blockscaled.make_smem_layout_sfa(pv_mma, pv_tile, GROUP, STAGES)
    tma = cpasync.CopyBulkTensorTileG2SOp(group)
    q_atom, q = cute.nvgpu.make_tiled_tma_atom_A(tma, q, q_layout, qk_tile, qk_mma)
    k_atom, k = cute.nvgpu.make_tiled_tma_atom_B(tma, k, k_layout, qk_tile, qk_mma)
    v_atom, v = cute.nvgpu.make_tiled_tma_atom_B(tma, v, v_layout, pv_tile, pv_mma)
    sq_atom, sq = cute.nvgpu.make_tiled_tma_atom_A(tma, sq, sq_layout, qk_tile, qk_mma, internal_type=cutlass.Int16)
    sk_atom, sk = cute.nvgpu.make_tiled_tma_atom_B(tma, sk, sk_layout, qk_tile, qk_mma, internal_type=cutlass.Int16)
    sv_atom, sv = cute.nvgpu.make_tiled_tma_atom_B(tma, sv, sv_layout, pv_tile, pv_mma, internal_type=cutlass.Int16)
    forward(
        qk_mma, pv_mma, q_atom, q, k_atom, k, v_atom, v, sq_atom, sq, sk_atom, sk, sv_atom, sv,
        q_layout, k_layout, v_layout, p_layout, sq_layout, sk_layout, sv_layout, sp_layout,
        out, heads // kv_heads, head_dim, value_panel, score_stages, trace_head_stride,
    ).launch(grid=(seq // TILE, batches * heads, head_dim // value_panel),
             block=(THREADS, 1, 1), stream=stream)


def build(case, inputs, output_dir):
    launch = compile_prefill(case, inputs, output_dir, dispatch, TILE, TILE, STAGES, 1)
    launch.layout = dict(
        tile=[TILE, TILE], threads=THREADS, v_scale_axis="token",
        tmem_columns=TMEM_COLUMNS, numerator_storage="tmem",
        score_stages=STAGES, kv_stages=STAGES, probability_stages=STAGES,
    )
    return launch


build.comparisons = (("mxfp4_prefill · v3", build_v3),)
