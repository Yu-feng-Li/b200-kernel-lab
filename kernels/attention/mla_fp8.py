"""SM100 E4M3 shared-latent MLA decode entry point and K512 / indexed-layer kernels.

Reuses one E4M3 latent tile in SMEM for both QK and transposed PV tcgen05.mma,
packs FP8 probabilities once per tile (scaled by gain=128), and dispatches:
- K=4096 contiguous decode to the true-M64 dual-panel kernel (mla_m64.py);
- K=512 contiguous decode to the low-latency 128-row wide-PV pipeline;
- Sparse decode layers to the 4-loader indexed cp.async gather-free path.
"""

from shlex import quote

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
import cutlass.utils as utils
import cutlass.utils.blackwell_helpers as sm100
import torch
from cutlass._mlir.dialects import llvm
from cutlass.cute.nvgpu import cpasync, tcgen05
from cutlass.cute.runtime import make_ptr
from cutlass.cutlass_dsl import dsl_user_op

from kernels.attention.common import (
    issue_load,
    mma_commit,
    tmem_thread_fence,
)
from kernels.attention.mla_fp8_tiles import dot_tile, issue_scores, maximum3, pack_probabilities
from kernels.attention.mla_layout import (
    BF16,
    DIM,
    FP8,
    FP32,
    GROUP,
    GROUPS,
    HEADS,
    LOG2_SCALE,
    ROWS,
    TMEM_COLUMNS,
    U32,
)
from kernels.attention.mla_reference import quantized_fp8_latent
from kernels.attention.mla_scores import (
    SCORE_STAGES,
    merge_head_tiles,
)
from kernels.common import iket

SOFTMAX_WARPS = ROWS // 32


@dsl_user_op
def copy_indexed_vector(dst, src, *, loc=None, ip=None):
    llvm.inline_asm(None, [dst.toint().ir_value(), src.toint().ir_value()],
                    "cp.async.cg.shared.global [$0], [$1], 16;", "r,l",
                    has_side_effects=True, loc=loc, ip=ip)


@cute.kernel
def decode(
    qk: cute.TiledMma, pv: cute.TiledMma,
    q_atom: cute.CopyAtom, q: cute.Tensor, q_layout: cute.ComposedLayout,
    k_atom: cute.CopyAtom, k: cute.Tensor, k_layout: cute.ComposedLayout,
    v_layout: cute.ComposedLayout, p_layout: cute.ComposedLayout,
    out: cute.Tensor, lse: cute.Tensor, key_tiles: cutlass.Constexpr,
    tokens: cutlass.Constexpr, kv_stages: cutlass.Constexpr, p_stages: cutlass.Constexpr,
    splits: cutlass.Constexpr, value_panel: cutlass.Constexpr, gain: cutlass.Constexpr,
    correction_width: cutlass.Constexpr, wait_for_correction: cutlass.Constexpr, dedicated: cutlass.Constexpr, physical, raw_k,
):
    mma_warp = SOFTMAX_WARPS + (2 if dedicated else 0)
    loader_warp = mma_warp + 1
    loaders = 4 if physical is not None else 1
    threads = (loader_warp + loaders) * 32
    qk_tile = (ROWS, tokens, DIM)
    pv_tile = (ROWS, value_panel, tokens)
    @cute.struct
    class Shared:
        q_full: cutlass.Int64
        kv_full: cute.struct.MemRange[cutlass.Int64, kv_stages]
        kv_empty: cute.struct.MemRange[cutlass.Int64, kv_stages]
        score_full: cute.struct.MemRange[cutlass.Int64, SCORE_STAGES]
        score_empty: cute.struct.MemRange[cutlass.Int64, SCORE_STAGES]
        p_full: cute.struct.MemRange[cutlass.Int64, p_stages]
        p_empty: cute.struct.MemRange[cutlass.Int64, p_stages]
        o_full: cutlass.Int64
        tmem: cutlass.Int32

    tid, _, _ = cute.arch.thread_idx()
    panel, batch, split = cute.arch.block_idx()
    warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
    smem = utils.SmemAllocator()
    sync = smem.allocate(Shared)
    s_q = smem.allocate_tensor(FP8, q_layout.outer, 128, swizzle=q_layout.inner)
    if cutlass.const_expr(physical is not None):
        storage = smem.allocate_tensor(FP8, cute.make_layout(cute.cosize(k_layout.outer)), 1024)
        s_k = cute.make_tensor(cute.recast_ptr(storage.iterator, swizzle_=k_layout.inner, dtype=FP8), k_layout.outer)
    else:
        s_k = smem.allocate_tensor(FP8, k_layout.outer, 128, swizzle=k_layout.inner)
    s_p = smem.allocate_tensor(FP8, p_layout.outer, 128, swizzle=p_layout.inner)
    # Each value panel aliases its SW128 atoms of the latent tile.
    panel_stride = (value_panel // 128) * k_layout.outer.stride[2][1]
    s_v = cute.make_tensor(s_k.iterator + panel * panel_stride, v_layout.outer)

    if cutlass.const_expr(dedicated):
        corr_ready = smem.allocate_tensor(cutlass.Int64, cute.make_layout(2), 8).iterator
        factors = smem.allocate_tensor(FP32, cute.make_layout((HEADS, 2)), 16)
        peaks = smem.allocate_tensor(FP32, cute.make_layout((ROWS, 2)), 16)
    else:
        peaks = smem.allocate_tensor(FP32, cute.make_layout((ROWS, 2)), 16)
        factors, corr_ready = peaks, sync.q_full.ptr
    final_sum = smem.allocate_tensor(FP32, cute.make_layout(ROWS), 16)
    soft_sync = pipeline.NamedBarrier(barrier_id=3, num_threads=ROWS)
    q_full, o_full = sync.q_full.ptr, sync.o_full.ptr
    kv_full, kv_empty = sync.kv_full.data_ptr(), sync.kv_empty.data_ptr()
    score_full, p_full = sync.score_full.data_ptr(), sync.p_full.data_ptr()
    p_empty = sync.p_empty.data_ptr()
    score_empty = sync.score_empty.data_ptr()
    if warp == loader_warp:
        with cute.arch.elect_one():
            if cutlass.const_expr(dedicated):
                for stage in cutlass.range_constexpr(2):
                    cute.arch.mbarrier_init(corr_ready + stage, HEADS)
            cute.arch.mbarrier_init(q_full, 1)
            cute.arch.mbarrier_init(o_full, 1)
            for stage in cutlass.range_constexpr(kv_stages):
                cute.arch.mbarrier_init(kv_full + stage, loaders)
                cute.arch.mbarrier_init(kv_empty + stage, 1)
            for stage in cutlass.range_constexpr(SCORE_STAGES):
                cute.arch.mbarrier_init(score_full + stage, 1)
                cute.arch.mbarrier_init(score_empty + stage, ROWS)
            for stage in cutlass.range_constexpr(p_stages):
                cute.arch.mbarrier_init(p_full + stage, ROWS + (HEADS if dedicated else 0))
                cute.arch.mbarrier_init(p_empty + stage, 1)
    cute.arch.mbarrier_init_fence()
    cute.arch.barrier()

    allocator = utils.TmemAllocator(
        sync.tmem.ptr, barrier_for_retrieve=pipeline.NamedBarrier(barrier_id=1, num_threads=threads),
    )
    allocator.allocate(TMEM_COLUMNS)
    allocator.wait_for_alloc()
    ptr = allocator.retrieve_ptr(FP32)
    allocator.relinquish_alloc_permit()
    score_layout = qk.make_fragment_C(qk.partition_shape_C(qk_tile[:2])).layout
    out_layout = pv.make_fragment_C(pv.partition_shape_C(pv_tile[:2])).layout
    scores = cute.make_tensor(ptr, score_layout)
    numerator = cute.make_tensor(ptr + SCORE_STAGES * tokens, out_layout)
    qk_thread = qk.get_slice(0)
    if warp >= loader_warp:
        qt = qk_thread.partition_A(cute.local_tile(q, (ROWS, DIM), (None, None, None)))
        kt = qk_thread.partition_B(cute.local_tile(k, (tokens, DIM), (None, None, None)))
        key_dst, key_src = cpasync.tma_partition(
            k_atom, 0, cute.make_layout(1),
            cute.group_modes(s_k, 0, 3), cute.group_modes(kt, 0, 3),
        )
        key_dst, key_src = cute.filter_zeros(key_dst), cute.filter_zeros(key_src)
        if warp == loader_warp:
            with cute.arch.elect_one():
                cute.arch.mbarrier_arrive_and_expect_tx(q_full, ROWS * DIM)
            issue_load(q_atom, s_q, qt, 0, batch, q_full)
        for key in range(key_tiles):
            slot = key % kv_stages
            index = split * key_tiles + key
            iket.range_push("wait_kv_slot")
            cute.arch.mbarrier_wait(kv_empty + slot, ((key // kv_stages) & 1) ^ 1)
            iket.range_pop()
            iket.range_push("tma_issue_latent")
            bar = kv_full + slot
            if cutlass.const_expr(physical is None):
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive_and_expect_tx(bar, tokens * DIM)
                cute.copy(k_atom, key_src[None, index, 0, batch], key_dst[None, slot], tma_bar_ptr=bar)
            else:
                # Each lane transfers 16 B. The four 128-byte channel slabs
                # use the same SW128 arrangement as the dense TMA destination.
                lane = tid % 32
                rows = tokens // loaders
                first = (warp - loader_warp) * rows
                row_index = physical[index * tokens + first + lane % rows, batch]
                for inner in cutlass.range_constexpr(rows):
                    row = first + inner
                    physical_row = cute.arch.shuffle_sync(row_index, inner)
                    src = raw_k + physical_row * DIM + lane * 16
                    byte = ((lane // 8) * tokens + row) * 128 + ((lane % 8) ^ (row % 8)) * 16
                    dst = storage.iterator + slot * tokens * DIM + byte
                    copy_indexed_vector(dst, src)
                cute.arch.cp_async_commit_group()
                cute.arch.cp_async_wait_group(0)
                cute.arch.sync_warp()
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive(bar)
            iket.range_pop()
    elif warp == mma_warp:
        fq, fk = qk.make_fragment_A(s_q), qk.make_fragment_B(s_k)
        fp, fv = pv.make_fragment_A(s_p), pv.make_fragment_B(s_v)
        cute.arch.mbarrier_wait(q_full, 0)
        issue_scores(qk, scores, fq, fk, kv_full, score_full, score_empty, cutlass.Int32(0), tokens, kv_stages)
        for key in range(key_tiles):
            # The loader owns the KV ring until PV retires; score slots have
            # an independent handoff so a longer KV ring needs no extra TMEM.
            if key + 1 < key_tiles:
                issue_scores(qk, scores, fq, fk, kv_full, score_full, score_empty, key + 1, tokens, kv_stages)
            kv_slot = key % kv_stages
            p_slot = key % p_stages
            iket.range_push("wait_probability")
            cute.arch.mbarrier_wait(p_full + p_slot, (key // p_stages) & 1)
            tmem_thread_fence(False)
            iket.range_pop()
            iket.range_push("pv_mma")
            dot_tile(pv, numerator, fp, fv, p_slot, kv_slot, key != 0, tokens // GROUP)
            mma_commit(o_full)
            mma_commit(kv_empty + kv_slot)
            mma_commit(p_empty + p_slot)
            iket.range_pop()
    elif dedicated and warp >= SOFTMAX_WARPS:
        load_atom = cute.make_copy_atom(tcgen05.Ld32x32bOp(tcgen05.Repetition(correction_width)), FP32)
        update_atom = cute.make_copy_atom(tcgen05.St32x32bOp(tcgen05.Repetition(correction_width)), FP32)
        stripe_mma = cute.make_tiled_mma(tcgen05.MmaFP8Op(FP8, FP32, (ROWS, correction_width, GROUP),
            tcgen05.CtaGroup.ONE, tcgen05.OperandSource.SMEM, tcgen05.OperandMajorMode.K, tcgen05.OperandMajorMode.MN))
        stripe_layout = stripe_mma.make_fragment_C(stripe_mma.partition_shape_C((ROWS, correction_width))).layout
        stripe = cute.make_tensor(numerator.iterator, stripe_layout)
        out_load = tcgen05.make_tmem_copy(load_atom, stripe).get_slice(tid % HEADS)
        out_update = tcgen05.make_tmem_copy(update_atom, stripe).get_slice(tid % HEADS)
        out_coords = out_load.partition_D(stripe_mma.get_slice(0).partition_C(cute.make_identity_tensor((ROWS, correction_width))))
        accum = cute.make_rmem_tensor(out_coords.shape, FP32)
        row, _ = out_coords[0]
        for key in range(key_tiles):
            iket.range_push("wait_factor")
            cute.arch.mbarrier_wait(corr_ready + key % 2, (key // 2) & 1)
            factor = factors[row, key % 2]
            iket.range_pop()
            if key != 0 and cute.arch.vote_any_sync(factor != FP32(1)):
                iket.range_push("wait_pv")
                cute.arch.mbarrier_wait(o_full, (key - 1) & 1)
                tmem_thread_fence(False)
                iket.range_pop()
                iket.range_push("correct_o")
                for group in cutlass.range_constexpr(value_panel // correction_width):
                    part = cute.make_tensor(numerator.iterator + group * correction_width, stripe_layout)
                    cute.copy(out_load, out_load.partition_S(part), accum)
                    for i in cutlass.range_constexpr(0, correction_width, 2):
                        lo, hi = cute.arch.mul_packed_f32x2((accum[i], accum[i+1]), (factor, factor))
                        accum[i], accum[i+1] = lo, hi
                    cute.copy(out_update, accum, out_update.partition_D(part))
                tmem_thread_fence(True)
                iket.range_pop()
            cute.arch.mbarrier_arrive(p_full + key % p_stages)
    else:
        load_atom = cute.make_copy_atom(tcgen05.Ld32x32bOp(tcgen05.Repetition(correction_width)), FP32)
        update_atom = cute.make_copy_atom(tcgen05.St32x32bOp(tcgen05.Repetition(correction_width)), FP32)
        score_atom = cute.make_copy_atom(tcgen05.Ld32x32bOp(tcgen05.Repetition(tokens // 2)), FP32)
        half = tokens // 2
        segment = tid // HEADS
        slice_mma = cute.make_tiled_mma(tcgen05.MmaFP8Op(FP8, FP32, (ROWS, half, GROUP), tcgen05.CtaGroup.ONE,
            tcgen05.OperandSource.SMEM, tcgen05.OperandMajorMode.K, tcgen05.OperandMajorMode.K))
        slice_layout = slice_mma.make_fragment_C(slice_mma.partition_shape_C((ROWS, half))).layout
        score_load = tcgen05.make_tmem_copy(score_atom, cute.make_tensor(scores.iterator, slice_layout)).get_slice(tid)
        stripe_mma = cute.make_tiled_mma(tcgen05.MmaFP8Op(FP8, FP32, (ROWS, correction_width, GROUP),
            tcgen05.CtaGroup.ONE, tcgen05.OperandSource.SMEM, tcgen05.OperandMajorMode.K, tcgen05.OperandMajorMode.MN))
        stripe_layout = stripe_mma.make_fragment_C(stripe_mma.partition_shape_C((ROWS, correction_width))).layout
        stripe = cute.make_tensor(numerator.iterator, stripe_layout)
        out_load = tcgen05.make_tmem_copy(load_atom, stripe).get_slice(tid % ROWS)
        out_update = tcgen05.make_tmem_copy(update_atom, stripe).get_slice(tid % ROWS)
        score_coords = score_load.partition_D(slice_mma.get_slice(0).partition_C(cute.make_identity_tensor((ROWS, half))))
        out_coords = out_load.partition_D(stripe_mma.get_slice(0).partition_C(cute.make_identity_tensor((ROWS, correction_width))))
        logits = cute.make_rmem_tensor(score_coords.shape, FP32)
        accum = cute.make_rmem_tensor(out_coords.shape, FP32)
        physical_row, _ = score_coords[0]
        maximum, denominator = FP32(float("-inf")), FP32(0)
        packed = cute.make_tensor(
            cute.recast_ptr(s_p.iterator, swizzle_=p_layout.inner, dtype=U32),
            cute.make_layout((4, 8, ROWS, p_stages), stride=(1, 4, 32, 32 * ROWS)),
        )
        for key in range(key_tiles):
            kv_slot = key % kv_stages
            score_slot = key % SCORE_STAGES
            p_slot = key % p_stages
            iket.range_push("wait_qk")
            cute.arch.mbarrier_wait(score_full + score_slot, (key // SCORE_STAGES) & 1)
            tmem_thread_fence(False)
            iket.range_pop()
            iket.range_push("softmax_quantize_p")
            score = cute.make_tensor(scores.iterator + score_slot * tokens + segment * half, slice_layout)
            cute.copy(score_load, score_load.partition_S(score), logits)
            cute.arch.fence_view_async_tmem_load()
            tmem_thread_fence(True)
            cute.arch.mbarrier_arrive(score_empty + score_slot)
            if key >= p_stages:
                cute.arch.mbarrier_wait(p_empty + p_slot, ((key // p_stages) & 1) ^ 1)
            local_peak = maximum
            # Paired head rows reduce disjoint token halves. Alternate max slots so
            # a faster warp cannot overwrite the previous tile before its peer reads it.
            for i in cutlass.range_constexpr(0, half, 2):
                local_peak = maximum3(local_peak, logits[i], logits[i + 1])
            peaks[physical_row, key % 2] = local_peak
            soft_sync.arrive_and_wait()
            peak = cute.arch.fmax(local_peak, peaks[(physical_row + HEADS) % ROWS, key % 2])
            if cutlass.const_expr(dedicated):
                if physical_row < HEADS:
                    factors[physical_row, key % 2] = cute.math.exp2((maximum - peak) * FP32(LOG2_SCALE), fastmath=True)
                    cute.arch.mbarrier_arrive(corr_ready + key % 2)
            maximum, denominator, factor = pack_probabilities(
                logits, maximum, denominator, packed, physical_row % HEADS, p_slot, half, gain, peak, segment * (half // 16),
            )
            cute.arch.fence_proxy("async.shared", space="cta")
            iket.range_pop()
            if not dedicated and key != 0 and physical_row < HEADS:
                correct = cute.arch.vote_any_sync(factor != FP32(1))
                if not wait_for_correction or correct:
                    iket.range_push("wait_pv")
                    cute.arch.mbarrier_wait(o_full, (key - 1) & 1)
                    tmem_thread_fence(False)
                    iket.range_pop()
                if correct:
                    iket.range_push("correct_o")
                    for group in cutlass.range_constexpr(value_panel // correction_width):
                        part = cute.make_tensor(numerator.iterator + group * correction_width, stripe_layout)
                        cute.copy(out_load, out_load.partition_S(part), accum)
                        for i in cutlass.range_constexpr(0, correction_width, 2):
                            low, high = cute.arch.mul_packed_f32x2((accum[i], accum[i + 1]), (factor, factor))
                            accum[i], accum[i + 1] = low, high
                        cute.copy(out_update, accum, out_update.partition_D(part))
                    cute.arch.fence_view_async_tmem_store()
                    iket.range_pop()
            tmem_thread_fence(True)
            cute.arch.mbarrier_arrive(p_full + p_slot)
        final_sum[physical_row] = denominator
        soft_sync.arrive_and_wait()
        if physical_row < HEADS:
            denominator += final_sum[physical_row + HEADS]
            iket.range_push("wait_final_pv")
            cute.arch.mbarrier_wait(o_full, (key_tiles - 1) & 1)
            tmem_thread_fence(False)
            iket.range_pop()
            iket.range_push("final_store")
            inv = cute.arch.rcp_approx(denominator * gain)
            output_type = FP32 if splits > 1 else BF16
            store = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), output_type, num_bits_per_copy=128)
            values = cute.make_rmem_tensor((8,), output_type)
            out_row, _ = out_coords[0]
            for group in cutlass.range_constexpr(value_panel // correction_width):
                part = cute.make_tensor(numerator.iterator + group * correction_width, stripe_layout)
                cute.copy(out_load, out_load.partition_S(part), accum)
                for word in cutlass.range_constexpr(correction_width // 8):
                    for i in cutlass.range_constexpr(8):
                        values[i] = (accum[word * 8 + i] * inv).to(output_type)
                    output_group = panel * (value_panel // GROUP) + group * (correction_width // GROUP) + word // (GROUP // 8)
                    cute.copy(store, values, out[None, word % (GROUP // 8), output_group, out_row, split, batch])
            if cutlass.const_expr(splits > 1):
                if panel == 0:
                    lse[out_row, split, batch] = maximum * FP32(LOG2_SCALE) + cute.math.log2(denominator, fastmath=True)
            cute.arch.fence_view_async_tmem_load()
            iket.range_pop()
    cute.arch.barrier()
    allocator.free(ptr)


@cute.jit
def dispatch(
    q_ptr: cute.Pointer, kv_ptr: cute.Pointer, out_ptr: cute.Pointer, lse_ptr: cute.Pointer,
    batch: cutlass.Constexpr, seq: cutlass.Constexpr, tokens: cutlass.Constexpr,
    kv_stages: cutlass.Constexpr, p_stages: cutlass.Constexpr, splits: cutlass.Constexpr,
    value_panel: cutlass.Constexpr, gain: cutlass.Constexpr,
    correction_width: cutlass.Constexpr, wait_for_correction: cutlass.Constexpr, dedicated: cutlass.Constexpr, index_ptr, stream: cuda.CUstream,
):
    qk_tile = (ROWS, tokens, DIM)
    pv_tile = (ROWS, value_panel, tokens)
    v_tile = pv_tile
    q = cute.make_tensor(q_ptr, cute.make_layout((ROWS, DIM, batch), stride=(DIM, 1, ROWS * DIM)))
    k = cute.make_tensor(kv_ptr, cute.make_layout((seq, DIM, batch), stride=(DIM, 1, seq * DIM)))
    physical = None
    if cutlass.const_expr(index_ptr is not None):
        physical = cute.make_tensor(index_ptr, cute.make_layout((seq,batch)))
    key_tiles = seq // tokens
    out = cute.make_tensor(out_ptr, cute.make_layout((8, GROUP // 8, GROUPS, HEADS, splits, batch)))
    lse = cute.make_tensor(lse_ptr, cute.make_layout((HEADS, splits, batch)))
    cta = tcgen05.CtaGroup.ONE
    k_major, mn_major = tcgen05.OperandMajorMode.K, tcgen05.OperandMajorMode.MN
    qk = cute.make_tiled_mma(tcgen05.MmaFP8Op(
        FP8, FP32, (ROWS, tokens, GROUP), cta, tcgen05.OperandSource.SMEM, k_major, k_major,
    ))
    pv = cute.make_tiled_mma(tcgen05.MmaFP8Op(
        FP8, FP32, (ROWS, value_panel, GROUP), cta, tcgen05.OperandSource.SMEM, k_major, mn_major,
    ))
    q_layout = sm100.make_smem_layout_a(qk, qk_tile, FP8, 1)
    k_layout = sm100.make_smem_layout_b(qk, qk_tile, FP8, kv_stages)
    p_layout = sm100.make_smem_layout_a(
        pv, (ROWS, value_panel, 128), FP8, p_stages,
    )
    v_layout = sm100.make_smem_layout_b(pv, v_tile, FP8, kv_stages)
    k_stride, v_stride = k_layout.outer.stride, v_layout.outer.stride
    assert k_layout.inner == v_layout.inner
    # Retain the full K-ring stride when the V descriptor selects one output panel.
    v_layout = cute.make_composed_layout(
        v_layout.inner, 0,
        cute.make_layout(v_layout.outer.shape, stride=(*v_stride[:3], k_stride[3])),
    )
    tma = cpasync.CopyBulkTensorTileG2SOp(cta)
    q_atom, q = cute.nvgpu.make_tiled_tma_atom_A(tma, q, q_layout, qk_tile, qk)
    k_atom, k = cute.nvgpu.make_tiled_tma_atom_B(tma, k, k_layout, qk_tile, qk)
    decode(
        qk, pv, q_atom, q, q_layout, k_atom, k, k_layout,
        v_layout, p_layout, out, lse, key_tiles // splits,
        tokens, kv_stages, p_stages, splits, value_panel, gain,
        correction_width, wait_for_correction, dedicated, physical, kv_ptr,
    ).launch(grid=(DIM // value_panel, batch, splits), block=((SOFTMAX_WARPS + (4 if dedicated else 2) + (3 if index_ptr is not None else 0)) * 32, 1, 1), stream=stream)


def build_variant(
    case, inputs, output_dir, *, tokens=32, kv_stages=4, p_stages=2, splits=1, value_panel=256,
    wait_for_correction=False, correction_width=32, dedicated=False, physical_indices=None, query_storage=None, gain=128,
):
    if (
        case["operation"] != "attention" or case.get("kv_layout") != "shared_latent"
        or (case["H_q"], case["H_kv"], case["S_q"], case["D_qk"], case["D_v"]) != (HEADS, 1, 1, DIM, DIM)
        or (case["q_dtype"], case["kv_dtype"]) != ("fp8", "fp8")
        or case["causal"]
    ):
        raise ValueError("MLA decode v5 requires the A3 FP8 query / shared FP8 latent layout")

    seq, batch = case["S_kv"], case["B"]
    if tokens not in (32, 64, 128) or value_panel not in (128, 256) or seq % (tokens * splits):
        raise ValueError("FP8 MLA requires complete KV tiles and 128/256-channel panels")
    q_native, kv = inputs.q_native, inputs.k_native
    if query_storage is None:
        q_bytes = q_native.view(torch.uint8)
        q = torch.cat((q_bytes, q_bytes), dim=1).view(torch.float8_e4m3fn)
    else:
        q = query_storage.flatten(1, 2)
    out = torch.empty((batch, HEADS, 1, DIM), device=q.device, dtype=torch.bfloat16)
    if splits > 1:
        partial = torch.empty((batch, splits, HEADS, DIM), device=q.device, dtype=torch.float32)
        lse = torch.empty((batch, splits, HEADS), device=q.device, dtype=torch.float32)
        output_type = FP32
    else:
        partial = out
        lse = torch.empty(1, device=q.device, dtype=torch.float32)
        output_type = BF16
    operands = (q, kv, partial, lse)
    args = tuple(
        make_ptr(dtype, tensor.data_ptr(), cute.AddressSpace.gmem, assumed_align=16)
        for dtype, tensor in zip((FP8, FP8, output_type, FP32), operands)
    )

    def stream():
        return cuda.CUstream(torch.cuda.current_stream().cuda_stream)

    output_dir.mkdir(parents=True, exist_ok=True)
    def index_pointer(indices):
        return make_ptr(cutlass.Int32, indices.data_ptr(), cute.AddressSpace.gmem, assumed_align=16)

    index_arg = index_pointer(physical_indices) if physical_indices is not None else None
    compiled = cute.compile(
        dispatch, *args, batch, seq, tokens, kv_stages, p_stages, splits, value_panel, gain,
        correction_width, wait_for_correction, dedicated, index_arg, stream(),
        options=f"--keep-ptx --keep-cubin --dump-dir {quote(str(output_dir))}",
    )
    if splits > 1:
        merge_kernel = merge_head_tiles
        merge_shape = (8, 256)
        grid = (DIM // 256, HEADS // 8, batch)
        merge_args = (partial, lse, out, splits, HEADS, DIM, *merge_shape)
        merge = merge_kernel.warmup(*merge_args, grid=grid, num_warps=4)
        (output_dir / "merge_splits.ptx").write_text(merge.asm["ptx"])
        (output_dir / "merge_splits.cubin").write_bytes(merge.asm["cubin"])

    def launch():
        _ = operands
        if physical_indices is None:
            compiled(*args, None, stream())
        else:
            compiled(*args, index_arg, stream())
        if splits > 1:
            merge_kernel[grid](*merge_args, num_warps=4)
        return out

    def launch_into(query, latent, *tail):
        destination = tail[-1]
        # Reuse the compiled descriptor geometry with live CUDA Graph operands.
        if query_storage is None:
            q.view(torch.uint8).view(batch, 2, HEADS, 1, DIM).copy_(query.view(torch.uint8).unsqueeze(1))
            packed_q = q
        else:
            packed_q = query
        target = partial if splits > 1 else destination
        dynamic = tuple(make_ptr(dtype, value.data_ptr(), cute.AddressSpace.gmem, assumed_align=16)
                        for dtype, value in zip((FP8, FP8, output_type, FP32), (packed_q, latent, target, lse)))
        if physical_indices is None:
            compiled(*dynamic, None, stream())
        else:
            compiled(*dynamic, index_pointer(tail[0]), stream())
        if splits > 1:
            merge_kernel[grid](partial, lse, destination, *merge_args[3:], num_warps=4)

    launch.independent_reference = (
        ("e4m3_latent", tokens, splits, gain),
        lambda: quantized_fp8_latent(inputs, tokens=tokens, splits=splits, gain=gain),
    )
    launch.launch_into = launch_into
    launch.dtype = "e4m3q_e4m3p_e4m3kv"
    launch.validation = dict(atol=0.02, rtol=0.04, relative_l2=0.02)
    launch.layout = dict(kv_tokens_per_tile=tokens, kv_stages=kv_stages, splits=splits,
                         value_panel=value_panel, probability_stages=p_stages, threads=(SOFTMAX_WARPS + (4 if dedicated else 2) + (3 if physical_indices is not None else 0)) * 32,
                         correction_width=correction_width, dedicated_correction=dedicated)
    return launch


def build(case, inputs, output_dir):
    long = case["B"] == 64 and case["S_kv"] == 4096
    if (long and case.get("kv_layout") == "shared_latent" and case["operation"] == "attention"
            and (case["H_q"], case["H_kv"], case["S_q"], case["D_qk"], case["D_v"]) == (64, 1, 1, 512, 512)
            and case["q_dtype"] == case["kv_dtype"] == "fp8" and not case["causal"]):
        from kernels.attention.mla_m64 import build as build_m64
        return build_m64(case, inputs, output_dir)
    return build_variant(case, inputs, output_dir, tokens=64, kv_stages=3, p_stages=1,
                         splits=1 if case["B"] >= 32 else 4, value_panel=256,
                         correction_width=64 if long else 32, dedicated=long)
