"""SM100 mixed-precision MLA decode with split-KV and tunable latent buffering."""

from shlex import quote

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
import cutlass.utils as utils
import cutlass.utils.blackwell_helpers as sm100
import cutlass.utils.blockscaled_layout as blockscaled
import torch
import triton
import triton.language as tl
from cutlass._mlir.dialects import llvm
from cutlass.cute.nvgpu import cpasync, tcgen05
from cutlass.cute.runtime import make_ptr
from cutlass.cutlass_dsl import dsl_user_op

from kernels.attention.indexer_v1 import copy_scales, issue_load
from kernels.attention.mla_decode_v1 import (
    BF16, DIM, FP4, FP8, FP32, GROUP, GROUPS, HEADS, LOG2_SCALE, PROBABILITY_SHIFT,
    ROWS, SF, TMEM_COLUMNS, U8, U32, fill_scales, pack_fp8,
)
from kernels.attention.mla_decode_v2 import build as build_v2
from kernels.attention.mla_reference import quantized_decode
from kernels.attention.mla_tuning import decode_resources
from kernels.attention.mxfp4_prefill_v4 import mma_commit, mma_tile, tmem_thread_fence
from kernels.common import iket
from kernels.common.inputs import tiled_scales


SCORE_STAGES = 2
VALUE_PANEL = 256
MMA_WARP = HEADS // 32
TMA_WARP = MMA_WARP + 1
THREADS = (TMA_WARP + 1) * 32
SCALE_TILE = (ROWS, GROUPS)


@dsl_user_op
def probability_scale(word, group: cutlass.Constexpr, shift: cutlass.Constexpr, *, loc=None, ip=None):
    exponent = (word >> U32(group * 8)) & U32(255)
    bits = (exponent + U32(shift)) << U32(23)
    return FP32(llvm.bitcast(FP32.mlir_type, bits.ir_value(), loc=loc, ip=ip))


@cute.jit
def pack_probabilities(
    logits, maximum, denominator, packed, scale_words, panel, row, slot,
    tokens: cutlass.Constexpr, packed_mul: cutlass.Constexpr, shift: cutlass.Constexpr,
):
    groups_per_band = 128 // tokens
    bands = VALUE_PANEL // (groups_per_band * GROUP)
    low, high = maximum, maximum
    for i in cutlass.range_constexpr(0, tokens, 2):
        logits[i] *= FP32(LOG2_SCALE)
        logits[i + 1] *= FP32(LOG2_SCALE)
        low = cute.arch.fmax(low, logits[i])
        high = cute.arch.fmax(high, logits[i + 1])
    next_max = cute.arch.fmax(low, high)
    factor = cute.math.exp2(maximum - next_max, fastmath=True)
    denominator *= factor
    store = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), U32, num_bits_per_copy=128)
    words = cute.make_rmem_tensor((4, groups_per_band, bands), U32)
    for block in cutlass.range_constexpr(tokens // 16):
        for word in cutlass.range_constexpr(4):
            i = block * 16 + word * 4
            p0 = cute.math.exp2(logits[i] - next_max, fastmath=True)
            p1 = cute.math.exp2(logits[i + 1] - next_max, fastmath=True)
            p2 = cute.math.exp2(logits[i + 2] - next_max, fastmath=True)
            p3 = cute.math.exp2(logits[i + 3] - next_max, fastmath=True)
            denominator += (p0 + p1) + (p2 + p3)
            for band in cutlass.range_constexpr(bands):
                group_word = panel * (VALUE_PANEL // (4 * GROUP)) + band * groups_per_band // 4
                s0 = scale_words[i, group_word]
                s1 = scale_words[i + 1, group_word]
                s2 = scale_words[i + 2, group_word]
                s3 = scale_words[i + 3, group_word]
                for g in cutlass.range_constexpr(groups_per_band):
                    byte = (band * groups_per_band + g) % 4
                    scale01 = (probability_scale(s0, byte, shift), probability_scale(s1, byte, shift))
                    scale23 = (probability_scale(s2, byte, shift), probability_scale(s3, byte, shift))
                    if cutlass.const_expr(packed_mul):
                        p01 = cute.arch.mul_packed_f32x2((p0, p1), scale01)
                        p23 = cute.arch.mul_packed_f32x2((p2, p3), scale23)
                    else:
                        p01 = (p0 * scale01[0], p1 * scale01[1])
                        p23 = (p2 * scale23[0], p3 * scale23[1])
                    words[word, g, band] = pack_fp8(p01[0], p01[1], p23[0], p23[1])
        for band in cutlass.range_constexpr(bands):
            for g in cutlass.range_constexpr(groups_per_band):
                col = block + g * (tokens // 16)
                cute.copy(store, words[None, g, band], packed[None, col, row, band, slot])
    return next_max, denominator, factor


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


@cute.jit
def issue_values(
    mma, numerator, fp, fv, sf_p, sf_v, p_slot, kv_slot, accumulate,
    tokens: cutlass.Constexpr,
):
    groups_per_band = 128 // tokens
    bands = VALUE_PANEL // (groups_per_band * GROUP)
    mma = cute.make_tiled_mma(mma.op)
    for band in cutlass.range_constexpr(bands):
        for g in cutlass.range_constexpr(groups_per_band):
            group = band * groups_per_band + g
            dst = cute.make_tensor(numerator.iterator + group * GROUP, numerator.layout)
            for step in cutlass.range_constexpr(tokens // GROUP):
                mma.set(tcgen05.Field.ACCUMULATE, accumulate if step == 0 else True)
                mma.set(tcgen05.Field.SFA, sf_p[None, None, step].iterator)
                mma.set(tcgen05.Field.SFB, sf_v[None, None, step].iterator)
                p = fp[None, None, g * (tokens // GROUP) + step, p_slot * bands + band]
                v = fv[None, group, step, kv_slot]
                v = cute.make_tensor(v.iterator, cute.append(v.layout, cute.make_layout(1, stride=0)))
                cute.gemm(mma, dst, p, v, dst)


@cute.kernel
def decode(
    qk: cute.TiledMma, pv: cute.TiledMma,
    q_atom: cute.CopyAtom, q: cute.Tensor, q_layout: cute.ComposedLayout,
    k_atom: cute.CopyAtom, k: cute.Tensor, k_layout: cute.ComposedLayout,
    sk_atom: cute.CopyAtom, sk: cute.Tensor, sk_layout: cute.Layout,
    v_layout: cute.ComposedLayout, p_layout: cute.ComposedLayout,
    sq_layout: cute.Layout, sp_layout: cute.Layout, sv_layout: cute.Layout,
    out: cute.Tensor, lse: cute.Tensor, key_tiles: cutlass.Constexpr,
    tokens: cutlass.Constexpr, kv_stages: cutlass.Constexpr, p_stages: cutlass.Constexpr,
    splits: cutlass.Constexpr, packed_mul: cutlass.Constexpr, shift: cutlass.Constexpr,
    multicast: cutlass.Constexpr,
):
    qk_tile = (ROWS, tokens, DIM)
    pv_tile = (ROWS, GROUP, tokens)
    bands = VALUE_PANEL // ((128 // tokens) * GROUP)
    @cute.struct
    class Shared:
        q_full: cutlass.Int64
        kv_full: cute.struct.MemRange[cutlass.Int64, kv_stages]
        kv_empty: cute.struct.MemRange[cutlass.Int64, kv_stages]
        score_full: cute.struct.MemRange[cutlass.Int64, SCORE_STAGES]
        score_empty: cute.struct.MemRange[cutlass.Int64, SCORE_STAGES]
        p_full: cute.struct.MemRange[cutlass.Int64, p_stages]
        o_full: cutlass.Int64
        tmem: cutlass.Int32

    tid, _, _ = cute.arch.thread_idx()
    panel, batch, split = cute.arch.block_idx()
    warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
    smem = utils.SmemAllocator()
    sync = smem.allocate(Shared)
    s_q = smem.allocate_tensor(FP8, q_layout.outer, 128, swizzle=q_layout.inner)
    s_k = smem.allocate_tensor(U8, k_layout.outer, 128, swizzle=k_layout.inner)
    s_sk = smem.allocate_tensor(SF, sk_layout, 128)
    s_sq = smem.allocate_tensor(SF, sq_layout, 128)
    s_sp = smem.allocate_tensor(SF, sp_layout, 128)
    s_sv = smem.allocate_tensor(SF, sv_layout, 128)
    s_p = smem.allocate_tensor(FP8, p_layout.outer, 128, swizzle=p_layout.inner)
    # A 256-channel slice aliases two neighboring SW128 atoms of K.
    panel_stride = 2 * k_layout.outer.stride[2][1]
    s_v = cute.make_tensor(s_k.iterator + panel * panel_stride, v_layout.outer)

    q_full, o_full = sync.q_full.ptr, sync.o_full.ptr
    kv_full, kv_empty = sync.kv_full.data_ptr(), sync.kv_empty.data_ptr()
    kv_armed = kv_full
    if cutlass.const_expr(multicast):
        kv_armed = smem.allocate_tensor(cutlass.Int64, cute.make_layout(kv_stages), 8).iterator
    score_full, p_full = sync.score_full.data_ptr(), sync.p_full.data_ptr()
    score_empty = sync.score_empty.data_ptr()
    if warp == TMA_WARP:
        with cute.arch.elect_one():
            cute.arch.mbarrier_init(q_full, 1)
            cute.arch.mbarrier_init(o_full, 1)
            for stage in cutlass.range_constexpr(kv_stages):
                cute.arch.mbarrier_init(kv_full + stage, 1)
                if cutlass.const_expr(multicast):
                    cute.arch.mbarrier_init(kv_empty + stage, 2)
                    cute.arch.mbarrier_init(kv_armed + stage, 2)
                else:
                    cute.arch.mbarrier_init(kv_empty + stage, 1)
            for stage in cutlass.range_constexpr(SCORE_STAGES):
                cute.arch.mbarrier_init(score_full + stage, 1)
                cute.arch.mbarrier_init(score_empty + stage, HEADS)
            for stage in cutlass.range_constexpr(p_stages):
                cute.arch.mbarrier_init(p_full + stage, HEADS)
    cute.arch.mbarrier_init_fence()
    cute.arch.barrier()
    if cutlass.const_expr(multicast):
        pipeline.pipeline_init_arrive(cluster_shape_mn=(2, 1), is_relaxed=False)
        pipeline.pipeline_init_wait(cluster_shape_mn=(2, 1))

    allocator = utils.TmemAllocator(
        sync.tmem.ptr, barrier_for_retrieve=pipeline.NamedBarrier(barrier_id=1, num_threads=THREADS),
    )
    allocator.allocate(TMEM_COLUMNS)
    allocator.wait_for_alloc()
    ptr = allocator.retrieve_ptr(FP32)
    allocator.relinquish_alloc_permit()
    score_layout = qk.make_fragment_C(qk.partition_shape_C(qk_tile[:2])).layout
    out_layout = pv.make_fragment_C(pv.partition_shape_C(pv_tile[:2])).layout
    scores = cute.make_tensor(ptr, score_layout)
    numerator = cute.make_tensor(ptr + SCORE_STAGES * tokens, out_layout)
    q_sf = blockscaled.make_tmem_layout_sfa(qk, qk_tile, GROUP, cute.slice_(sq_layout, (None, None, None, 0)))
    k_sf = blockscaled.make_tmem_layout_sfb(qk, qk_tile, GROUP, cute.slice_(sk_layout, (None, None, None, 0)))
    p_sf = blockscaled.make_tmem_layout_sfa(pv, pv_tile, GROUP, cute.slice_(sp_layout, (None, None, None, 0)))
    v_sf = blockscaled.make_tmem_layout_sfb(pv, pv_tile, GROUP, cute.slice_(sv_layout, (None, None, None, 0)))
    offset = SCORE_STAGES * tokens + VALUE_PANEL
    sf_q = cute.make_tensor(cute.recast_ptr(ptr + offset, dtype=SF), q_sf)
    offset += tcgen05.find_tmem_tensor_col_offset(sf_q)
    sf_k = cute.make_tensor(cute.recast_ptr(ptr + offset, dtype=SF), k_sf)
    offset += tcgen05.find_tmem_tensor_col_offset(sf_k)
    sf_p = cute.make_tensor(cute.recast_ptr(ptr + offset, dtype=SF), p_sf)
    offset += tcgen05.find_tmem_tensor_col_offset(sf_p)
    sf_v = cute.make_tensor(cute.recast_ptr(ptr + offset, dtype=SF), v_sf)
    assert offset + tcgen05.find_tmem_tensor_col_offset(sf_v) <= TMEM_COLUMNS

    qk_thread, pv_thread = qk.get_slice(0), pv.get_slice(0)
    if warp == TMA_WARP:
        qt = qk_thread.partition_A(cute.local_tile(q, (ROWS, DIM), (None, None, None)))
        kt = qk_thread.partition_B(cute.local_tile(k, (tokens, DIM), (None, None, None)))
        key_dst, key_src = cpasync.tma_partition(
            k_atom, 0, cute.make_layout(1),
            cute.group_modes(s_k, 0, 3), cute.group_modes(kt, 0, 3),
        )
        key_dst, key_src = cute.filter_zeros(key_dst), cute.filter_zeros(key_src)
        sk_src = cute.local_tile(sk, SCALE_TILE, (0, 0, None))
        sk_dst = cute.make_tensor(s_sk.iterator, cute.make_layout((*SCALE_TILE, kv_stages)))
        scale_dst, scale_src = cpasync.tma_partition(
            sk_atom, 0, cute.make_layout(1),
            cute.group_modes(sk_dst, 0, 2), cute.group_modes(sk_src, 0, 2),
        )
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
            with cute.arch.elect_one():
                cute.arch.mbarrier_arrive_and_expect_tx(bar, tokens * DIM // 2 + ROWS * GROUPS)
                if cutlass.const_expr(multicast):
                    # Both destination barriers must be ready before rank 0 sends either tile.
                    cute.arch.mbarrier_arrive(kv_armed + slot, cutlass.Int32(0))
            scales = scale_src[None, batch * key_tiles * splits + index]
            if cutlass.const_expr(multicast):
                if panel == 0:
                    cute.arch.mbarrier_wait(kv_armed + slot, (key // kv_stages) & 1)
                    mask = cutlass.Uint16(3)
                    cute.copy(k_atom, key_src[None, index, 0, batch], key_dst[None, slot],
                              tma_bar_ptr=bar, mcast_mask=mask)
                    cute.copy(sk_atom, scales, scale_dst[None, slot], tma_bar_ptr=bar, mcast_mask=mask)
            else:
                cute.copy(k_atom, key_src[None, index, 0, batch], key_dst[None, slot], tma_bar_ptr=bar)
                cute.copy(sk_atom, scales, scale_dst[None, slot], tma_bar_ptr=bar)
            iket.range_pop()
    elif warp == MMA_WARP:
        fq, fk = qk.make_fragment_A(s_q), qk.make_fragment_B(s_k)
        fp, fv = pv.make_fragment_A(s_p), pv.make_fragment_B(s_v)
        fill_scales(s_sq, tid % 32, 127)
        fill_scales(s_sp, tid % 32, 127 - shift)
        fill_scales(s_sv, tid % 32, 127)
        cute.arch.fence_proxy("async.shared", space="cta")
        cute.arch.sync_warp()
        copy_scales(s_sq[None, None, None, 0], sf_q)
        copy_scales(s_sp[None, None, None, 0], sf_p)
        copy_scales(s_sv[None, None, None, 0], sf_v)
        cute.arch.mbarrier_wait(q_full, 0)
        issue_scores(qk, scores, fq, fk, s_sk, sf_q, sf_k, kv_full, score_full, score_empty, cutlass.Int32(0), tokens, kv_stages)
        for key in range(key_tiles):
            # The loader owns the KV ring until PV retires; score slots have
            # an independent handoff so a longer KV ring needs no extra TMEM.
            if key + 1 < key_tiles:
                issue_scores(qk, scores, fq, fk, s_sk, sf_q, sf_k, kv_full, score_full, score_empty, key + 1, tokens, kv_stages)
            kv_slot = key % kv_stages
            p_slot = key % p_stages
            iket.range_push("wait_probability")
            cute.arch.mbarrier_wait(p_full + p_slot, (key // p_stages) & 1)
            tmem_thread_fence(False)
            iket.range_pop()
            iket.range_push("pv_mma")
            issue_values(pv, numerator, fp, fv, sf_p, sf_v, p_slot, kv_slot, key != 0, tokens)
            mma_commit(o_full)
            if cutlass.const_expr(multicast):
                # The next tile may overwrite this slot only after both PV panels retire.
                with cute.arch.elect_one():
                    tcgen05.commit(kv_empty + kv_slot, cutlass.Uint16(3))
            else:
                mma_commit(kv_empty + kv_slot)
            iket.range_pop()
    else:
        load_atom = cute.make_copy_atom(tcgen05.Ld32x32bOp(tcgen05.Repetition.x32), FP32)
        update_atom = cute.make_copy_atom(tcgen05.St32x32bOp(tcgen05.Repetition.x32), FP32)
        score_atom = cute.make_copy_atom(tcgen05.Ld32x32bOp(tcgen05.Repetition(tokens)), FP32)
        score_load = tcgen05.make_tmem_copy(score_atom, scores).get_slice(tid)
        out_load = tcgen05.make_tmem_copy(load_atom, numerator).get_slice(tid)
        out_update = tcgen05.make_tmem_copy(update_atom, numerator).get_slice(tid)
        score_coords = score_load.partition_D(qk_thread.partition_C(cute.make_identity_tensor(qk_tile[:2])))
        out_coords = out_load.partition_D(pv_thread.partition_C(cute.make_identity_tensor(pv_tile[:2])))
        logits = cute.make_rmem_tensor(score_coords.shape, FP32)
        accum = cute.make_rmem_tensor(out_coords.shape, FP32)
        row, _ = score_coords[0]
        maximum, denominator = FP32(float("-inf")), FP32(0)
        pack_cols = 128 // 4
        packed = cute.make_tensor(
            cute.recast_ptr(s_p.iterator, swizzle_=p_layout.inner, dtype=U32),
            cute.make_layout(
                (4, pack_cols // 4, ROWS, bands, p_stages),
                stride=(1, 4, pack_cols, ROWS * pack_cols, ROWS * pack_cols * bands),
            ),
        )
        store_p = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), U32, num_bits_per_copy=128)
        zero = cute.make_rmem_tensor((4,), U32)
        zero.fill(0)
        for slot in cutlass.range_constexpr(p_stages):
            for band in cutlass.range_constexpr(bands):
                for col in cutlass.range_constexpr(pack_cols // 4):
                    cute.copy(store_p, zero, packed[None, col, row + HEADS, band, slot])
        for key in range(key_tiles):
            kv_slot = key % kv_stages
            score_slot = key % SCORE_STAGES
            p_slot = key % p_stages
            iket.range_push("wait_qk")
            cute.arch.mbarrier_wait(score_full + score_slot, (key // SCORE_STAGES) & 1)
            tmem_thread_fence(False)
            iket.range_pop()
            iket.range_push("softmax_quantize_p")
            score = cute.make_tensor(scores.iterator + score_slot * tokens, score_layout)
            cute.copy(score_load, score_load.partition_S(score), logits)
            cute.arch.fence_view_async_tmem_load()
            tmem_thread_fence(True)
            cute.arch.mbarrier_arrive(score_empty + score_slot)
            if cutlass.const_expr(p_stages == 1):
                if key != 0:
                    cute.arch.mbarrier_wait(o_full, (key - 1) & 1)
                    tmem_thread_fence(False)
            sk_stage = s_sk[None, None, None, kv_slot]
            scale_words = cute.make_tensor(
                cute.recast_ptr(sk_stage.iterator, dtype=U32),
                cute.make_layout(((32, 4), DIM // (4 * GROUP)), stride=((4, 1), ROWS)),
            )
            maximum, denominator, factor = pack_probabilities(
                logits, maximum, denominator, packed, scale_words, panel, row, p_slot, tokens, packed_mul, shift,
            )
            cute.arch.fence_proxy("async.shared", space="cta")
            iket.range_pop()
            if key != 0:
                if cutlass.const_expr(p_stages > 1):
                    iket.range_push("wait_pv")
                    cute.arch.mbarrier_wait(o_full, (key - 1) & 1)
                    tmem_thread_fence(False)
                    iket.range_pop()
                if cute.arch.vote_any_sync(factor != FP32(1)):
                    iket.range_push("correct_o")
                    for group in cutlass.range_constexpr(VALUE_PANEL // GROUP):
                        part = cute.make_tensor(numerator.iterator + group * GROUP, out_layout)
                        cute.copy(out_load, out_load.partition_S(part), accum)
                        for i in cutlass.range_constexpr(GROUP):
                            accum[i] *= factor
                        cute.copy(out_update, accum, out_update.partition_D(part))
                    cute.arch.fence_view_async_tmem_store()
                    iket.range_pop()
            tmem_thread_fence(True)
            cute.arch.mbarrier_arrive(p_full + p_slot)
        iket.range_push("wait_final_pv")
        cute.arch.mbarrier_wait(o_full, (key_tiles - 1) & 1)
        tmem_thread_fence(False)
        iket.range_pop()
        iket.range_push("final_store")
        inv = cute.arch.rcp_approx(denominator)
        output_type = FP32 if splits > 1 else BF16
        store = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), output_type, num_bits_per_copy=128)
        values = cute.make_rmem_tensor((8,), output_type)
        out_row, _ = out_coords[0]
        for group in cutlass.range_constexpr(VALUE_PANEL // GROUP):
            part = cute.make_tensor(numerator.iterator + group * GROUP, out_layout)
            cute.copy(out_load, out_load.partition_S(part), accum)
            for word in cutlass.range_constexpr(GROUP // 8):
                for i in cutlass.range_constexpr(8):
                    values[i] = (accum[word * 8 + i] * inv).to(output_type)
                output_group = panel * (VALUE_PANEL // GROUP) + group
                cute.copy(store, values, out[None, word, output_group, out_row, split, batch])
        if cutlass.const_expr(splits > 1):
            if panel == 0:
                lse[out_row, split, batch] = maximum + cute.math.log2(denominator, fastmath=True)
        cute.arch.fence_view_async_tmem_load()
        iket.range_pop()
    cute.arch.barrier()
    if cutlass.const_expr(multicast):
        pipeline.pipeline_init_arrive(cluster_shape_mn=(2, 1), is_relaxed=False)
        pipeline.pipeline_init_wait(cluster_shape_mn=(2, 1))
    allocator.free(ptr)


@cute.jit
def dispatch(
    q_ptr: cute.Pointer, kv_ptr: cute.Pointer, sk_ptr: cute.Pointer, out_ptr: cute.Pointer, lse_ptr: cute.Pointer,
    batch: cutlass.Constexpr, seq: cutlass.Constexpr, tokens: cutlass.Constexpr,
    kv_stages: cutlass.Constexpr, p_stages: cutlass.Constexpr, splits: cutlass.Constexpr,
    packed_mul: cutlass.Constexpr, shift: cutlass.Constexpr, multicast: cutlass.Constexpr, stream: cuda.CUstream,
):
    qk_tile = (ROWS, tokens, DIM)
    pv_tile = (ROWS, GROUP, tokens)
    v_tile = (ROWS, VALUE_PANEL, tokens)
    bands = VALUE_PANEL // ((128 // tokens) * GROUP)
    q = cute.make_tensor(q_ptr, cute.make_layout((HEADS, DIM, batch), stride=(DIM, 1, HEADS * DIM)))
    k = cute.make_tensor(kv_ptr, cute.make_layout((seq, DIM, batch), stride=(DIM, 1, seq * DIM)))
    key_tiles = seq // tokens
    sk = cute.make_tensor(sk_ptr, cute.make_layout((*SCALE_TILE, batch * key_tiles)))
    out = cute.make_tensor(out_ptr, cute.make_layout((8, GROUP // 8, GROUPS, HEADS, splits, batch)))
    lse = cute.make_tensor(lse_ptr, cute.make_layout((HEADS, splits, batch)))
    cta = tcgen05.CtaGroup.ONE
    k_major, mn_major = tcgen05.OperandMajorMode.K, tcgen05.OperandMajorMode.MN
    qk = cute.make_tiled_mma(tcgen05.MmaMXF8F6F4Op(
        FP8, FP4, (ROWS, tokens, GROUP), cta, tcgen05.OperandSource.SMEM, k_major, k_major,
    ))
    pv = cute.make_tiled_mma(tcgen05.MmaMXF8F6F4Op(
        FP8, FP4, (ROWS, GROUP, GROUP), cta, tcgen05.OperandSource.SMEM, k_major, mn_major,
    ))
    q_layout = sm100.make_smem_layout_a(qk, qk_tile, FP8, 1)
    k_layout = sm100.make_smem_layout_b(qk, qk_tile, U8, kv_stages)
    p_layout = sm100.make_smem_layout_a(
        pv, (ROWS, GROUP, 128), FP8, p_stages * bands,
    )
    v_layout = sm100.make_smem_layout_b(pv, v_tile, U8, kv_stages)
    k_stride, v_stride = k_layout.outer.stride, v_layout.outer.stride
    assert k_layout.inner == v_layout.inner
    assert v_stride[0] == (k_stride[0][1], k_stride[0][0])
    v_layout = cute.make_composed_layout(
        v_layout.inner, 0,
        cute.make_layout(v_layout.outer.shape, stride=(*v_stride[:3], k_stride[3])),
    )
    sq_layout = blockscaled.make_smem_layout_sfa(qk, qk_tile, GROUP, 1)
    sk_layout = blockscaled.make_smem_layout_sfb(qk, qk_tile, GROUP, kv_stages)
    sp_layout = blockscaled.make_smem_layout_sfa(pv, pv_tile, GROUP, 1)
    sv_layout = blockscaled.make_smem_layout_sfb(pv, pv_tile, GROUP, 1)
    assert sk_layout.stride[3] == ROWS * GROUPS
    tma = cpasync.CopyBulkTensorTileG2SOp(cta)
    latent_tma = cpasync.CopyBulkTensorTileG2SMulticastOp(cta) if multicast else tma
    q_atom, q = cute.nvgpu.make_tiled_tma_atom_A(tma, q, q_layout, qk_tile, qk)
    # Keep a full B tile per descriptor. The two CTAs differ along the output
    # panel axis and the explicit cluster mask broadcasts the full latent tile.
    copy_cluster = (1, 1, 2, 1) if multicast else None
    k_atom, k = cute.nvgpu.make_tiled_tma_atom_B(latent_tma, k, k_layout, qk_tile, qk,
                                                copy_cluster, internal_type=U8)
    sk_atom, sk = cpasync.make_tiled_tma_atom(latent_tma, sk, cute.make_layout(SCALE_TILE), SCALE_TILE)
    decode(
        qk, pv, q_atom, q, q_layout, k_atom, k, k_layout, sk_atom, sk, sk_layout,
        v_layout, p_layout, sq_layout, sp_layout, sv_layout, out, lse, key_tiles // splits,
        tokens, kv_stages, p_stages, splits, packed_mul, shift, multicast,
    ).launch(grid=(DIM // VALUE_PANEL, batch, splits), block=(THREADS, 1, 1),
             cluster=(2, 1, 1) if multicast else None, stream=stream)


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


def build_variant(case, inputs, output_dir, *, tokens=32, kv_stages=4, splits=1, packed_mul=True, multicast=False):
    if (
        case["operation"] != "attention" or case.get("kv_layout") != "shared_latent"
        or (case["H_q"], case["H_kv"], case["S_q"], case["D_qk"], case["D_v"]) != (HEADS, 1, 1, DIM, DIM)
        or (case["q_dtype"], case["kv_dtype"]) != ("fp8", "mxfp4")
        or case["causal"]
    ):
        raise ValueError("MLA decode v3 requires the A3 FP8 query / shared MXFP4 latent layout")

    seq, batch = case["S_kv"], case["B"]
    resources = decode_resources(seq, tokens=tokens, kv_stages=kv_stages, splits=splits)
    p_stages = resources["probability_stages"]
    # Leave exponent headroom for low-probability terms multiplied by large V scales.
    shift = 5 if case.get("distribution") == "outlier" else PROBABILITY_SHIFT
    q, kv = inputs.q_native, inputs.k_native
    raw = inputs.k_scales.reshape(-1, tokens, GROUPS)
    padded = torch.nn.functional.pad(raw, (0, 0, 0, ROWS - tokens), value=127)
    sk = tiled_scales(padded.reshape(-1, GROUPS))
    out = torch.empty((batch, HEADS, 1, DIM), device=q.device, dtype=torch.bfloat16)
    if splits > 1:
        partial = torch.empty((batch, splits, HEADS, DIM), device=q.device, dtype=torch.float32)
        lse = torch.empty((batch, splits, HEADS), device=q.device, dtype=torch.float32)
        output_type = FP32
    else:
        partial = out
        lse = torch.empty(1, device=q.device, dtype=torch.float32)
        output_type = BF16
    operands = (q, kv, sk, partial, lse)
    args = tuple(
        make_ptr(dtype, tensor.data_ptr(), cute.AddressSpace.gmem, assumed_align=16)
        for dtype, tensor in zip((FP8, FP4, SF, output_type, FP32), operands)
    )

    def stream():
        return cuda.CUstream(torch.cuda.current_stream().cuda_stream)

    output_dir.mkdir(parents=True, exist_ok=True)
    compiled = cute.compile(
        dispatch, *args, batch, seq, tokens, kv_stages, p_stages, splits, packed_mul, shift, multicast, stream(),
        options=f"--keep-ptx --keep-cubin --dump-dir {quote(str(output_dir))}",
    )
    if splits > 1:
        merge_args = (partial, lse, out, splits, HEADS, DIM, 64)
        grid = (DIM // 64, HEADS, batch)
        merge = merge_splits.warmup(*merge_args, grid=grid, num_warps=4)
        (output_dir / "merge_splits.ptx").write_text(merge.asm["ptx"])
        (output_dir / "merge_splits.cubin").write_bytes(merge.asm["cubin"])

    def launch():
        _ = operands
        compiled(*args, stream())
        if splits > 1:
            merge_splits[grid](*merge_args, num_warps=4)
        return out

    def launch_into(query, latent, scale, destination):
        target = partial if splits > 1 else destination
        bound = tuple(
            make_ptr(dtype, tensor.data_ptr(), cute.AddressSpace.gmem, assumed_align=16)
            for dtype, tensor in zip((FP8, FP4, SF, output_type, FP32), (query, latent, scale, target, lse))
        )
        compiled(*bound, stream())
        if splits > 1:
            merge_splits[grid](partial, lse, destination, splits, HEADS, DIM, 64, num_warps=4)

    launch.launch_into = launch_into
    launch.native_inputs = (q, kv, sk)
    launch.dtype = "fp8q_mxfp4kv_fp8p"
    launch.validation = dict(atol=0.02, rtol=0.04, relative_l2=0.021)
    if not case.get("sweep"):
        launch.independent_reference = (tokens, splits, shift), lambda: quantized_decode(
            inputs, tokens=tokens, splits=splits, shift=shift,
        )
    launch.layout = dict(
        **resources, kv_layout="shared_latent", value_panel=VALUE_PANEL,
        qk_repeats=DIM // VALUE_PANEL, threads=THREADS, packed_probability_mul=packed_mul, probability_shift=shift,
        multicast=multicast,
        workspace_bytes=(partial.nbytes + lse.nbytes) if splits > 1 else 0,
    )
    return launch


def build(case, inputs, output_dir):
    if case.get("sweep"):
        splits = 8 if case["B"] <= 8 else 2 if case["B"] <= 32 else 1
        return build_variant(case, inputs, output_dir, splits=splits)
    return build_variant(case, inputs, output_dir)


def tuning_candidate(label, **kwargs):
    from baselines.common import Unavailable

    def compile_candidate(case, inputs, output_dir):
        if (case["id"].split("_", 1)[0] != "A3" or case.get("sweep")
                or case.get("distribution", "packed") != "packed"):
            raise Unavailable("A3 调参候选，扫描形状使用默认调度")
        return build_variant(case, inputs, output_dir, **kwargs)

    return label, compile_candidate


def v2_control(case, inputs, output_dir):
    from baselines.common import Unavailable

    if case.get("sweep"):
        raise Unavailable("历史 v2 对照仅用于标准 A3")
    return build_v2(case, inputs, output_dir)


build.comparisons = (
    ("mla_decode_v2", v2_control),
    tuning_candidate("v3 · pack control", packed_mul=False, kv_stages=2),
    tuning_candidate("v3 · pack only", kv_stages=2),
    tuning_candidate("v3 · KV 3 stages", kv_stages=3),
    tuning_candidate("v3 · tile 64", tokens=64, kv_stages=2),
    tuning_candidate("v3 · Split-KV 2", splits=2),
    tuning_candidate("v3 · Split-KV 4", splits=4),
    tuning_candidate("v3 · Split-KV 8", splits=8),
)
