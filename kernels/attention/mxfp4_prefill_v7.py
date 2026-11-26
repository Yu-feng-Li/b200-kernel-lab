"""Two independent causal Q blocks sharing a K/V ring and a score buffer."""

from functools import partial

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
import cutlass.utils as utils
import cutlass.utils.blackwell_helpers as sm100
import cutlass.utils.blockscaled_layout as blockscaled
from cutlass.cute.nvgpu import cpasync, tcgen05

from kernels.attention.indexer_v1 import copy_scales
from kernels.attention.mla_decode_v1 import FP8, fill_scales, pack_fp8
from kernels.attention.mxfp4_prefill import BF16, FP4, FP32, GROUP, SF, TILE, U8, U32, compile_prefill, mask_logit
from kernels.attention.mxfp4_prefill_v4 import (
    TILE_BYTES, TMEM_COLUMNS, correct_numerator, load_stage, mma_commit,
    mma_tile, tmem_thread_fence, trace_pop, trace_push,
)
from kernels.attention.mxfp4_prefill_v6 import apply_diagonal_mask, build as build_v6, fp8_probabilities


CONSUMERS = 2
MMA_WARP = 8
TMA_WARP = 9


@cute.jit
def pack_shifted_probabilities(reg, coords, packed, maximum, denominator, causal_edge):
    row, _ = coords[0]
    next_max = maximum
    for group in cutlass.range_constexpr(TILE // GROUP):
        group_max = FP32(float("-inf"))
        for i in cutlass.range_constexpr(GROUP):
            position = group * GROUP + i
            _, column = coords[position]
            reg[position] = mask_logit(reg[position], causal_edge, column, row)
            group_max = cute.arch.fmax(group_max, reg[position])
        next_max = cute.arch.fmax(next_max, group_max)
    factor = cute.math.exp2(maximum - next_max, fastmath=True)
    denominator *= factor
    shifted_max = next_max - FP32(8)
    words = cute.make_rmem_tensor((4,), U32)
    store = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), U32, num_bits_per_copy=128)
    for block in cutlass.range_constexpr(TILE // 16):
        subtotal = FP32(0)
        for word in cutlass.range_constexpr(4):
            i = block * 16 + word * 4
            p0 = cute.math.exp2(reg[i] - shifted_max, fastmath=True)
            p1 = cute.math.exp2(reg[i + 1] - shifted_max, fastmath=True)
            p2 = cute.math.exp2(reg[i + 2] - shifted_max, fastmath=True)
            p3 = cute.math.exp2(reg[i + 3] - shifted_max, fastmath=True)
            subtotal += (p0 + p1) + (p2 + p3)
            words[word] = pack_fp8(p0, p1, p2, p3)
        denominator += subtotal
        cute.copy(store, words, packed[None, block, row])
    return next_max, denominator, factor


@cute.jit
def issue_group_qk(qk, score, fq, fk, q_scale_ptr, q_sf, sf_k, group, q_cols, slot, ready, sample):
    tmem_thread_fence(False)
    query_scale = cute.make_tensor(cute.recast_ptr(q_scale_ptr + group * q_cols, dtype=SF), q_sf)
    trace_push(sample, "qk_mma")
    mma_tile(qk, score, fq, fk, group, slot, query_scale, sf_k, False, TILE // 64)
    mma_commit(ready + group)
    trace_pop(sample)


@cute.kernel
def forward(
    qk: cute.TiledMma, pv: cute.TiledMma,
    q_atom: cute.CopyAtom, q: cute.Tensor, k_atom: cute.CopyAtom, k: cute.Tensor,
    v_atom: cute.CopyAtom, v: cute.Tensor, sq_atom: cute.CopyAtom, sq: cute.Tensor,
    sk_atom: cute.CopyAtom, sk: cute.Tensor, sv_atom: cute.CopyAtom, sv: cute.Tensor,
    q_layout: cute.ComposedLayout, k_layout: cute.ComposedLayout,
    v_layout: cute.ComposedLayout, p_layout: cute.ComposedLayout,
    sq_layout: cute.Layout, sk_layout: cute.Layout, sv_layout: cute.Layout, sp_layout: cute.Layout,
    out: cute.Tensor, head_ratio: cutlass.Constexpr, dynamic_regs: cutlass.Constexpr,
    mask_prepass: cutlass.Constexpr, packed_mul: cutlass.Constexpr, shifted_exp: cutlass.Constexpr,
    p_stages: cutlass.Constexpr, kv_stages: cutlass.Constexpr,
    lookahead: cutlass.Constexpr, head_pair: cutlass.Constexpr, threads: cutlass.Constexpr,
):
    @cute.struct
    class Shared:
        query_ready: cute.struct.MemRange[cutlass.Int64, CONSUMERS]
        kv_ready: cute.struct.MemRange[cutlass.Int64, kv_stages]
        kv_released: cute.struct.MemRange[cutlass.Int64, kv_stages]
        score_ready: cute.struct.MemRange[cutlass.Int64, CONSUMERS]
        score_released: cute.struct.MemRange[cutlass.Int64, CONSUMERS]
        p_ready: cute.struct.MemRange[cutlass.Int64, CONSUMERS]
        p_released: cute.struct.MemRange[cutlass.Int64, CONSUMERS * p_stages if p_stages > 1 else 0]
        pv_done: cute.struct.MemRange[cutlass.Int64, CONSUMERS]
        tmem: cutlass.Int32

    tid, _, _ = cute.arch.thread_idx()
    query_block, head_block, _ = cute.arch.block_idx()
    query_stride = 0 if head_pair else 1
    head_stride = 1 if head_pair else 0
    first_query = query_block * (1 if head_pair else CONSUMERS)
    q_head = head_block * (CONSUMERS if head_pair else 1)
    query_count = first_query + 1 + (CONSUMERS - 1) * query_stride
    kv_head = q_head // head_ratio
    sample = q_head % 8 == 0
    warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())

    if cutlass.const_expr(dynamic_regs):
        if warp // 4 == 2:
            cute.arch.warpgroup_reg_dealloc(56)
        else:
            cute.arch.warpgroup_reg_alloc(168)

    smem = utils.SmemAllocator()
    sync = smem.allocate(Shared)
    s_q = smem.allocate_tensor(FP4, q_layout.outer, 128, swizzle=q_layout.inner)
    s_k = smem.allocate_tensor(FP4, k_layout.outer, 128, swizzle=k_layout.inner)
    s_v = smem.allocate_tensor(U8, v_layout.outer, 128, swizzle=v_layout.inner)
    s_p = smem.allocate_tensor(FP8, p_layout.outer, 128, swizzle=p_layout.inner)
    s_sq = smem.allocate_tensor(SF, sq_layout, 128)
    s_sk = smem.allocate_tensor(SF, sk_layout, 128)
    s_sv = smem.allocate_tensor(SF, sv_layout, 128)
    s_sp = smem.allocate_tensor(SF, sp_layout, 128)

    q_ready = sync.query_ready.data_ptr()
    kv_ready, kv_released = sync.kv_ready.data_ptr(), sync.kv_released.data_ptr()
    score_ready, score_released = sync.score_ready.data_ptr(), sync.score_released.data_ptr()
    p_ready, pv_done = sync.p_ready.data_ptr(), sync.pv_done.data_ptr()
    p_released = sync.p_released.data_ptr()
    if warp == TMA_WARP:
        with cute.arch.elect_one():
            for group in cutlass.range_constexpr(CONSUMERS):
                cute.arch.mbarrier_init(q_ready + group, 1)
                cute.arch.mbarrier_init(score_ready + group, 1)
                cute.arch.mbarrier_init(score_released + group, TILE)
                cute.arch.mbarrier_init(p_ready + group, TILE)
                cute.arch.mbarrier_init(pv_done + group, 1)
                if cutlass.const_expr(p_stages > 1):
                    for slot in cutlass.range_constexpr(p_stages):
                        cute.arch.mbarrier_init(p_released + group * p_stages + slot, 1)
            for slot in cutlass.range_constexpr(kv_stages):
                cute.arch.mbarrier_init(kv_ready + slot, 1)
                cute.arch.mbarrier_init(kv_released + slot, 1)
    cute.arch.mbarrier_init_fence()
    cute.arch.barrier()

    allocator = utils.TmemAllocator(
        sync.tmem.ptr, barrier_for_retrieve=pipeline.NamedBarrier(barrier_id=1, num_threads=threads),
    )
    allocator.allocate(TMEM_COLUMNS)
    allocator.wait_for_alloc()
    ptr = allocator.retrieve_ptr(FP32)
    allocator.relinquish_alloc_permit()
    tile3 = (TILE, TILE, TILE)
    score_layout = qk.make_fragment_C(qk.partition_shape_C(tile3[:2])).layout
    value_layout = pv.make_fragment_C(pv.partition_shape_C(tile3[:2])).layout
    score = cute.make_tensor(ptr, score_layout)
    qk_thread, pv_thread = qk.get_slice(0), pv.get_slice(0)

    if warp == TMA_WARP:
        qt, kt, sqt, skt, vt, svt = (
            cute.local_tile(t, (TILE, TILE), (None, None, None)) for t in (q, k, sq, sk, v, sv)
        )
        for group in cutlass.range_constexpr(CONSUMERS):
            bar = q_ready + group
            with cute.arch.elect_one():
                cute.arch.mbarrier_arrive_and_expect_tx(bar, TILE_BYTES)
            query_tile = first_query + group * query_stride
            query_head = q_head + group * head_stride
            load_stage(q_atom, s_q, qk_thread.partition_A(qt), query_tile, query_head, group, bar)
            load_stage(sq_atom, s_sq, qk_thread.partition_A(sqt), query_tile, query_head, group, bar)
        for key in range(query_count):
            slot = key % kv_stages
            trace_push(sample, "wait_kv_slot")
            cute.arch.mbarrier_wait(kv_released + slot, (key // kv_stages & 1) ^ 1)
            trace_pop(sample)
            bar = kv_ready + slot
            with cute.arch.elect_one():
                cute.arch.mbarrier_arrive_and_expect_tx(bar, 2 * TILE_BYTES)
            trace_push(sample, "tma_issue_kv")
            load_stage(k_atom, s_k, qk_thread.partition_B(kt), key, kv_head, slot, bar)
            load_stage(sk_atom, s_sk, qk_thread.partition_B(skt), key, kv_head, slot, bar)
            load_stage(v_atom, s_v, pv_thread.partition_B(vt), key, kv_head, slot, bar)
            load_stage(sv_atom, s_sv, pv_thread.partition_B(svt), key, kv_head, slot, bar)
            trace_pop(sample)
    elif warp == MMA_WARP:
        q_sf = blockscaled.make_tmem_layout_sfa(qk, tile3, GROUP, cute.slice_(sq_layout, (None, None, None, 0)))
        k_sf = blockscaled.make_tmem_layout_sfb(qk, tile3, GROUP, cute.slice_(sk_layout, (None, None, None, 0)))
        p_sf = blockscaled.make_tmem_layout_sfa(pv, tile3, GROUP, cute.slice_(sp_layout, (None, None, None, 0)))
        v_sf = blockscaled.make_tmem_layout_sfb(pv, tile3, GROUP, cute.slice_(sv_layout, (None, None, None, 0)))
        q_scale_ptr = ptr + (1 + CONSUMERS) * TILE
        first_scale = cute.make_tensor(cute.recast_ptr(q_scale_ptr, dtype=SF), q_sf)
        q_cols = tcgen05.find_tmem_tensor_col_offset(first_scale)
        scale_ptr = q_scale_ptr + CONSUMERS * q_cols
        sf_k = cute.make_tensor(cute.recast_ptr(scale_ptr, dtype=SF), k_sf)
        scale_ptr += tcgen05.find_tmem_tensor_col_offset(sf_k)
        sf_p = cute.make_tensor(cute.recast_ptr(scale_ptr, dtype=SF), p_sf)
        scale_ptr += tcgen05.find_tmem_tensor_col_offset(sf_p)
        sf_v = cute.make_tensor(cute.recast_ptr(scale_ptr, dtype=SF), v_sf)
        scale_columns = (
            CONSUMERS * q_cols + tcgen05.find_tmem_tensor_col_offset(sf_k)
            + tcgen05.find_tmem_tensor_col_offset(sf_p) + tcgen05.find_tmem_tensor_col_offset(sf_v)
        )
        assert (1 + CONSUMERS) * TILE + scale_columns <= TMEM_COLUMNS

        fq, fk = qk.make_fragment_A(s_q), qk.make_fragment_B(s_k)
        fp, fv = pv.make_fragment_A(s_p), pv.make_fragment_B(s_v)
        fill_scales(s_sp, tid % 32, 119)
        cute.arch.fence_proxy("async.shared", space="cta")
        cute.arch.sync_warp()
        copy_scales(s_sp[None, None, None, 0], sf_p)
        for group in cutlass.range_constexpr(CONSUMERS):
            destination_scale = cute.make_tensor(cute.recast_ptr(q_scale_ptr + group * q_cols, dtype=SF), q_sf)
            cute.arch.mbarrier_wait(q_ready + group, 0)
            copy_scales(s_sq[None, None, None, group], destination_scale)
        if cutlass.const_expr(lookahead):
            cute.arch.mbarrier_wait(kv_ready, 0)
            copy_scales(s_sk[None, None, None, 0], sf_k)
            issue_group_qk(qk, score, fq, fk, q_scale_ptr, q_sf, sf_k, 0, q_cols, 0, score_ready, sample)
        for key in range(query_count):
            slot = key % kv_stages
            parity = key & 1
            if not lookahead or key > first_query:
                cute.arch.mbarrier_wait(kv_ready + slot, key // kv_stages & 1)
                copy_scales(s_sk[None, None, None, slot], sf_k)
            for group in cutlass.range_constexpr(CONSUMERS):
                if cutlass.const_expr(not lookahead or group == 1):
                    if group == 1 or key <= first_query:
                        if cutlass.const_expr(group == 0):
                            if key != 0:
                                cute.arch.mbarrier_wait(score_released + 1, parity ^ 1)
                        else:
                            if key <= first_query:
                                cute.arch.mbarrier_wait(score_released, parity)
                        issue_group_qk(
                            qk, score, fq, fk, q_scale_ptr, q_sf, sf_k, group, q_cols, slot, score_ready, sample,
                        )
            copy_scales(s_sv[None, None, None, slot], sf_v)
            for group in cutlass.range_constexpr(CONSUMERS):
                if group == 1 or key <= first_query:
                    trace_push(sample, "wait_probability")
                    cute.arch.mbarrier_wait(p_ready + group, parity)
                    tmem_thread_fence(False)
                    trace_pop(sample)
                    mma_numerator = cute.make_tensor(ptr + (group + 1) * TILE, value_layout)
                    p_stage = group * p_stages + key % p_stages
                    trace_push(sample, "pv_mma")
                    mma_tile(pv, mma_numerator, fp, fv, p_stage, slot, sf_p, sf_v, key != 0, TILE // GROUP)
                    mma_commit(pv_done + group)
                    if cutlass.const_expr(p_stages > 1):
                        mma_commit(p_released + p_stage)
                    trace_pop(sample)
                    if cutlass.const_expr(lookahead and group == 0):
                        if key < first_query:
                            # KV for the following Score occupies the other ring slot.
                            # The second group's current PV only uses its own V scales.
                            next_slot = (key + 1) % kv_stages
                            cute.arch.mbarrier_wait(score_released + 1, parity)
                            cute.arch.mbarrier_wait(kv_ready + next_slot, (key + 1) // kv_stages & 1)
                            copy_scales(s_sk[None, None, None, next_slot], sf_k)
                            issue_group_qk(
                                qk, score, fq, fk, q_scale_ptr, q_sf, sf_k, 0, q_cols, next_slot, score_ready, sample,
                            )
            mma_commit(kv_released + slot)
    elif warp < MMA_WARP:
        group = warp // 4
        q_block = first_query + group * query_stride
        output_head = q_head + group * head_stride
        numerator = cute.make_tensor(ptr + (group + 1) * TILE, value_layout)
        identity = qk_thread.partition_C(cute.make_identity_tensor((TILE, TILE)))
        load_atom = cute.make_copy_atom(tcgen05.Ld32x32bOp(tcgen05.Repetition.x128), FP32)
        store_atom = cute.make_copy_atom(tcgen05.St32x32bOp(tcgen05.Repetition.x128), FP32)
        local_tid = tid % TILE
        load = tcgen05.make_tmem_copy(load_atom, score).get_slice(local_tid)
        store = tcgen05.make_tmem_copy(store_atom, numerator).get_slice(local_tid)
        coords = load.partition_D(identity)
        reg = cute.make_rmem_tensor(coords.shape, FP32)
        maximum, denominator = FP32(float("-inf")), FP32(0)
        for key in range(q_block + 1):
            trace_push(sample, "wait_qk")
            cute.arch.mbarrier_wait(score_ready + group, key & 1)
            tmem_thread_fence(False)
            trace_pop(sample)
            cute.copy(load, load.partition_S(score), reg)
            cute.arch.fence_view_async_tmem_load()
            tmem_thread_fence(True)
            cute.arch.mbarrier_arrive(score_released + group)
            p_stage = group * p_stages + key % p_stages
            if cutlass.const_expr(p_stages == 1):
                if key != 0:
                    trace_push(sample, "wait_pv")
                    cute.arch.mbarrier_wait(pv_done + group, (key - 1) & 1)
                    tmem_thread_fence(False)
                    trace_pop(sample)
            else:
                if key >= p_stages:
                    trace_push(sample, "wait_p_slot")
                    cute.arch.mbarrier_wait(p_released + p_stage, ((key // p_stages) & 1) ^ 1)
                    tmem_thread_fence(False)
                    trace_pop(sample)
            p = cute.make_tensor(
                cute.recast_ptr(s_p[None, None, None, p_stage].iterator, swizzle_=p_layout.inner, dtype=U32),
                cute.make_layout((4, TILE // 16, TILE), stride=(1, 4, TILE // 4)),
            )
            trace_push(sample, "softmax_quantize_p")
            if cutlass.const_expr(shifted_exp):
                maximum, denominator, factor = pack_shifted_probabilities(
                    reg, coords, p, maximum, denominator, key == q_block,
                )
            else:
                if cutlass.const_expr(mask_prepass):
                    if key == q_block:
                        apply_diagonal_mask(reg, coords)
                maximum, denominator, factor = fp8_probabilities(
                    reg, coords, p, maximum, denominator, key == q_block, not mask_prepass, packed_mul, 0,
                )
            cute.arch.fence_proxy("async.shared", space="cta")
            trace_pop(sample)
            if key != 0:
                if cutlass.const_expr(p_stages > 1):
                    trace_push(sample, "wait_pv")
                    cute.arch.mbarrier_wait(pv_done + group, (key - 1) & 1)
                    tmem_thread_fence(False)
                    trace_pop(sample)
                if cute.arch.vote_any_sync(factor != FP32(1)):
                    trace_push(sample, "correct_o")
                    correct_numerator(numerator, load, store, reg, factor)
                    trace_pop(sample)
                tmem_thread_fence(True)
            cute.arch.mbarrier_arrive(p_ready + group)
        cute.arch.mbarrier_wait(pv_done + group, q_block & 1)
        tmem_thread_fence(False)
        trace_push(sample, "final_store")
        inv = cute.arch.rcp_approx(denominator)
        if cutlass.const_expr(shifted_exp):
            # PV undoes the E4M3 boost via SFA; the sum retained the same boost.
            inv *= FP32(256)
        cute.copy(load, load.partition_S(numerator), reg)
        for i in cutlass.range_constexpr(TILE):
            row, col = coords[i]
            out[q_block * TILE + row, col, output_head] = (reg[i] * inv).to(BF16)
        cute.arch.fence_view_async_tmem_load()
        trace_pop(sample)
    cute.arch.barrier()
    allocator.free(ptr)


@cute.jit
def dispatch(
    q_ptr: cute.Pointer, k_ptr: cute.Pointer, v_ptr: cute.Pointer, sq_ptr: cute.Pointer,
    sk_ptr: cute.Pointer, sv_ptr: cute.Pointer, o_ptr: cute.Pointer, batches: cutlass.Constexpr,
    heads: cutlass.Constexpr, kv_heads: cutlass.Constexpr, seq: cutlass.Constexpr,
    dynamic_regs: cutlass.Constexpr, mask_prepass: cutlass.Constexpr,
    packed_mul: cutlass.Constexpr, shifted_exp: cutlass.Constexpr,
    p_stages: cutlass.Constexpr, kv_stages: cutlass.Constexpr,
    lookahead: cutlass.Constexpr, head_pair: cutlass.Constexpr, stream: cuda.CUstream,
):
    q_shape = (seq, TILE, batches * heads)
    kv_shape = (seq, TILE, batches * kv_heads)
    q = cute.make_tensor(q_ptr, cute.make_layout(q_shape, stride=(TILE, 1, seq * TILE)))
    k, v = (cute.make_tensor(ptr, cute.make_layout(kv_shape, stride=(TILE, 1, seq * TILE))) for ptr in (k_ptr, v_ptr))
    sq, sk, sv = (
        cute.make_tensor(ptr, blockscaled.tile_atom_to_shape_SF(shape, GROUP))
        for ptr, shape in ((sq_ptr, q_shape), (sk_ptr, kv_shape), (sv_ptr, kv_shape))
    )
    out = cute.make_tensor(o_ptr, cute.make_layout(q_shape, stride=(1, seq, seq * TILE)))
    group = tcgen05.CtaGroup.ONE
    major = tcgen05.OperandMajorMode.K
    qk = cute.make_tiled_mma(tcgen05.MmaMXF4Op((TILE, TILE, 64), group, tcgen05.OperandSource.SMEM))
    pv = cute.make_tiled_mma(tcgen05.MmaMXF8F6F4Op(
        FP8, FP4, (TILE, TILE, GROUP), group, tcgen05.OperandSource.SMEM, major, major,
    ))
    tile3 = (TILE, TILE, TILE)
    q_l = sm100.make_smem_layout_a(qk, tile3, FP4, CONSUMERS)
    k_l = sm100.make_smem_layout_b(qk, tile3, FP4, kv_stages)
    v_l = sm100.make_smem_layout_b(pv, tile3, U8, kv_stages)
    p_l = sm100.make_smem_layout_a(pv, tile3, FP8, CONSUMERS * p_stages)
    sq_l = blockscaled.make_smem_layout_sfa(qk, tile3, GROUP, CONSUMERS)
    sk_l = blockscaled.make_smem_layout_sfb(qk, tile3, GROUP, kv_stages)
    sv_l = blockscaled.make_smem_layout_sfb(pv, tile3, GROUP, kv_stages)
    sp_l = blockscaled.make_smem_layout_sfa(pv, tile3, GROUP, 1)
    tma = cpasync.CopyBulkTensorTileG2SOp(group)
    q_atom, q = cute.nvgpu.make_tiled_tma_atom_A(tma, q, q_l, tile3, qk)
    k_atom, k = cute.nvgpu.make_tiled_tma_atom_B(tma, k, k_l, tile3, qk)
    v_atom, v = cute.nvgpu.make_tiled_tma_atom_B(tma, v, v_l, tile3, pv, internal_type=U8)
    sq_atom, sq = cute.nvgpu.make_tiled_tma_atom_A(tma, sq, sq_l, tile3, qk, internal_type=cutlass.Int16)
    sk_atom, sk = cute.nvgpu.make_tiled_tma_atom_B(tma, sk, sk_l, tile3, qk, internal_type=cutlass.Int16)
    sv_atom, sv = cute.nvgpu.make_tiled_tma_atom_B(tma, sv, sv_l, tile3, pv, internal_type=cutlass.Int16)
    threads = 384 if dynamic_regs else 320
    query_blocks = seq // (TILE * (1 if head_pair else CONSUMERS))
    head_blocks = batches * heads // (CONSUMERS if head_pair else 1)
    forward(
        qk, pv, q_atom, q, k_atom, k, v_atom, v, sq_atom, sq, sk_atom, sk, sv_atom, sv,
        q_l, k_l, v_l, p_l, sq_l, sk_l, sv_l, sp_l, out,
        heads // kv_heads, dynamic_regs, mask_prepass, packed_mul, shifted_exp,
        p_stages, kv_stages, lookahead, head_pair, threads,
    ).launch(grid=(query_blocks, head_blocks, 1), block=(threads, 1, 1), stream=stream)


def build(case, inputs, output_dir, *, dynamic_regs=False, mask_prepass=False,
          p_stages=1, kv_stages=3, lookahead=True, packed_mul=True, shifted_exp=True, head_pair=None):
    can_pair_heads = case["H_q"] % (case["H_kv"] * CONSUMERS) == 0
    head_pair = can_pair_heads if head_pair is None else head_pair
    if head_pair:
        if not can_pair_heads:
            raise ValueError("Both query heads in a pair must share the same KV head")
    elif case["S_q"] % (TILE * CONSUMERS):
        raise ValueError("Query-paired A1 requires complete groups of two 128-token Q blocks")
    launch = compile_prefill(
        case, inputs, output_dir, dispatch, dynamic_regs, mask_prepass, packed_mul, shifted_exp,
        p_stages, kv_stages, lookahead, head_pair,
    )
    launch.dtype = "mxfp4_qkv_fp8p"
    launch.validation = dict(atol=0.08, rtol=0.05, relative_l2=0.02)
    launch.layout = dict(
        tile=[TILE, TILE], query_blocks_per_cta=CONSUMERS, softmax_groups=CONSUMERS,
        query_pair_axis="head" if head_pair else "sequence",
        threads=384 if dynamic_regs else 320, consumer_register_budget=168 if dynamic_regs else None,
        v_scale_axis="token", prob_dtype="e4m3", score_stages=1, kv_stages=kv_stages,
        probability_stages=p_stages, tmem_columns=TMEM_COLUMNS, separate_diagonal_mask=mask_prepass,
        qk_lookahead=lookahead, packed_probability_mul=packed_mul and not shifted_exp,
        shifted_probability_exp=shifted_exp,
    )
    return launch


build.comparisons = (
    ("A1 prefill v6", build_v6),
    ("A1 paired sequence", partial(build, head_pair=False)),
)
