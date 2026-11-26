"""Causal MXFP4 prefill with separate QK/PV issue warps and diagonal mask specialization."""

from functools import partial
from struct import pack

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
from kernels.attention.mla_decode_v1 import FP8, fill_scales, pack_fp8
from kernels.attention.mxfp4_prefill import (
    BF16, FP4, FP32, GROUP, QK_SCALE_LOG2, SF, TILE, U8, U32, compile_prefill, mask_logit,
)
from kernels.attention.mxfp4_prefill_v4 import (
    STAGES, TMA_WARP, MMA_WARP, THREADS, TMEM_COLUMNS, TILE_BYTES,
    correct_numerator, issue_scores, load_stage, mma_commit, mma_tile,
    tmem_thread_fence, trace_pop, trace_push,
)

from kernels.attention.mxfp4_prefill_v5 import build as build_v5


PV_WARP = THREADS // 32
EXP2_COEFFICIENTS = tuple("0f" + pack(">f", value).hex() for value in (
    0.9998637449, 0.6961718112, 0.2258687900, 0.0778230681,
))


@dsl_user_op
def polynomial_exp2(x, *, loc=None, ip=None):
    c0, c1, c2, c3 = EXP2_COEFFICIENTS
    # Split x into an integer exponent and a fraction in [0, 1).
    asm = f"""{{
        .reg .f32 clamped, fraction, polynomial, exponent;
        .reg .s32 floor, bits;
        .reg .pred underflow;
        setp.lt.f32 underflow, $1, 0fC2FC0000;
        max.f32 clamped, $1, 0fC2FC0000;
        cvt.rmi.s32.f32 floor, clamped;
        cvt.rn.f32.s32 fraction, floor;
        sub.f32 fraction, clamped, fraction;
        fma.rn.f32 polynomial, fraction, {c3}, {c2};
        fma.rn.f32 polynomial, fraction, polynomial, {c1};
        fma.rn.f32 polynomial, fraction, polynomial, {c0};
        add.s32 bits, floor, 127;
        shl.b32 bits, bits, 23;
        mov.b32 exponent, bits;
        mul.rn.f32 $0, polynomial, exponent;
        @underflow mov.b32 $0, 0;
    }}"""
    return FP32(llvm.inline_asm(
        FP32.mlir_type, [x.ir_value()], asm, "=f,f", has_side_effects=False, loc=loc, ip=ip,
    ))


@cute.jit
def apply_diagonal_mask(reg, coords):
    row, _ = coords[0]
    for i in cutlass.range_constexpr(TILE):
        _, column = coords[i]
        if column > row:
            reg[i] = FP32(float("-inf"))


@cute.jit
def fp8_probabilities(reg, coords, packed, maximum, denominator,
                      causal_edge, in_loop_mask: cutlass.Constexpr,
                      packed_mul: cutlass.Constexpr, emulation_period: cutlass.Constexpr):
    row, _ = coords[0]
    next_max = maximum
    for group in cutlass.range_constexpr(TILE // GROUP):
        group_max = FP32(float("-inf"))
        for i in cutlass.range_constexpr(GROUP):
            pos = group * GROUP + i
            if cutlass.const_expr(in_loop_mask):
                _, column = coords[pos]
                reg[pos] = mask_logit(reg[pos], causal_edge, column, row)
            else:
                reg[pos] *= FP32(QK_SCALE_LOG2)
            group_max = cute.arch.fmax(group_max, reg[pos])
        next_max = cute.arch.fmax(next_max, group_max)
    factor = cute.math.exp2(maximum - next_max, fastmath=True)
    denominator *= factor
    words = cute.make_rmem_tensor((4,), U32)
    store = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), U32, num_bits_per_copy=128)
    for block in cutlass.range_constexpr(TILE // 16):
        subtotal = FP32(0)
        for word in cutlass.range_constexpr(4):
            i = block * 16 + word * 4
            if cutlass.const_expr(emulation_period != 0 and word % max(emulation_period, 1) == 0):
                p0 = polynomial_exp2(reg[i] - next_max)
            else:
                p0 = cute.math.exp2(reg[i] - next_max, fastmath=True)
            p1 = cute.math.exp2(reg[i + 1] - next_max, fastmath=True)
            p2 = cute.math.exp2(reg[i + 2] - next_max, fastmath=True)
            p3 = cute.math.exp2(reg[i + 3] - next_max, fastmath=True)
            subtotal += (p0 + p1) + (p2 + p3)
            # V is already scaled along tokens, so SFB applies its scale natively.
            if cutlass.const_expr(packed_mul):
                scale = FP32(256)
                a, b = cute.arch.mul_packed_f32x2((p0, p1), (scale, scale))
                c, d = cute.arch.mul_packed_f32x2((p2, p3), (scale, scale))
                words[word] = pack_fp8(a, b, c, d)
            else:
                words[word] = pack_fp8(p0 * FP32(256), p1 * FP32(256), p2 * FP32(256), p3 * FP32(256))
        denominator += subtotal
        cute.copy(store, words, packed[None, block, row])
    return next_max, denominator, factor


@cute.jit
def issue_pv(pv_mma, out_acc, fp, fv, s_sv, sf_p, sf_v, p_full, p_empty, pv_full, kv_empty,
             key, sample, p_stages: cutlass.Constexpr):
    slot = key % STAGES
    p_slot = key % p_stages
    parity = key // p_stages & 1
    trace_push(sample, "wait_probability")
    cute.arch.mbarrier_wait(p_full + p_slot, parity)
    tmem_thread_fence(False)
    trace_pop(sample)
    trace_push(sample, "pv_mma")
    copy_scales(s_sv[None, None, None, slot], sf_v)
    mma_tile(pv_mma, out_acc, fp, fv, p_slot, slot, sf_p, sf_v, key != 0, TILE // GROUP)
    mma_commit(pv_full)
    # P was published only after the QK result for this KV slot was read.
    mma_commit(kv_empty + slot)
    if cutlass.const_expr(p_stages != STAGES):
        mma_commit(p_empty + p_slot)
    trace_pop(sample)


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
    trace_head_stride: cutlass.Constexpr, split_mma: cutlass.Constexpr,
    packed_mul: cutlass.Constexpr, p_stages: cutlass.Constexpr,
    mask_prepass: cutlass.Constexpr, emulation_period: cutlass.Constexpr,
):
    @cute.struct
    class Shared:
        q_full: cutlass.Int64
        kv_full: cute.struct.MemRange[cutlass.Int64, STAGES]
        kv_empty: cute.struct.MemRange[cutlass.Int64, STAGES]
        score_full: cute.struct.MemRange[cutlass.Int64, score_stages]
        score_empty: cute.struct.MemRange[cutlass.Int64, score_stages]
        p_full: cute.struct.MemRange[cutlass.Int64, p_stages]
        p_empty: cute.struct.MemRange[cutlass.Int64, p_stages if p_stages != STAGES else 0]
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
    s_v = smem.allocate_tensor(U8, v_layout.outer, 128, swizzle=v_layout.inner)
    s_p = smem.allocate_tensor(FP8, p_layout.outer, 128, swizzle=p_layout.inner)
    s_sq = smem.allocate_tensor(SF, sq_layout, 128)
    s_sk = smem.allocate_tensor(SF, sk_layout, 128)
    s_sv = smem.allocate_tensor(SF, sv_layout, 128)
    s_sp = smem.allocate_tensor(SF, sp_layout, 128)

    q_full = sync.q_full.ptr
    kv_full, kv_empty = sync.kv_full.data_ptr(), sync.kv_empty.data_ptr()
    score_full, score_empty = sync.score_full.data_ptr(), sync.score_empty.data_ptr()
    p_full, pv_full = sync.p_full.data_ptr(), sync.pv_full.ptr
    p_empty = sync.p_empty.data_ptr()
    if warp == TMA_WARP:
        with cute.arch.elect_one():
            cute.arch.mbarrier_init(q_full, 1)
            cute.arch.mbarrier_init(pv_full, 1)
            for slot in cutlass.range_constexpr(STAGES):
                cute.arch.mbarrier_init(kv_full + slot, 1)
                cute.arch.mbarrier_init(kv_empty + slot, 1)
            for slot in cutlass.range_constexpr(p_stages):
                cute.arch.mbarrier_init(p_full + slot, TILE)
                if cutlass.const_expr(p_stages != STAGES):
                    cute.arch.mbarrier_init(p_empty + slot, 1)
            for slot in cutlass.range_constexpr(score_stages):
                cute.arch.mbarrier_init(score_full + slot, 1)
                cute.arch.mbarrier_init(score_empty + slot, TILE)
    cute.arch.mbarrier_init_fence()
    cute.arch.barrier()

    allocator = utils.TmemAllocator(
        sync.tmem.ptr,
        barrier_for_retrieve=pipeline.NamedBarrier(
            barrier_id=1, num_threads=THREADS + (32 if split_mma else 0),
        ),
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
    elif warp == MMA_WARP or warp == (PV_WARP if split_mma else MMA_WARP):
        if cutlass.const_expr(split_mma):
            if warp == MMA_WARP:
                fq, fk = qk_mma.make_fragment_A(s_q), qk_mma.make_fragment_B(s_k)
                cute.arch.mbarrier_wait(q_full, 0)
                copy_scales(s_sq[None, None, None, 0], sf_q)
                for key in range(q_block + 1):
                    issue_scores(
                        qk_mma, scores, fq, fk, s_sk, sf_q, sf_k, kv_full, score_full, score_empty,
                        key, sample, score_stages, head_dim // 64,
                    )
            else:
                fp, fv = pv_mma.make_fragment_A(s_p), pv_mma.make_fragment_B(s_v)
                fill_scales(s_sp, tid % 32, 119)
                cute.arch.fence_proxy("async.shared", space="cta")
                cute.arch.sync_warp()
                copy_scales(s_sp[None, None, None, 0], sf_p)
                for key in range(q_block + 1):
                    issue_pv(pv_mma, out_acc, fp, fv, s_sv, sf_p, sf_v, p_full, p_empty,
                             pv_full, kv_empty, key, sample, p_stages)
        else:
            fq, fk = qk_mma.make_fragment_A(s_q), qk_mma.make_fragment_B(s_k)
            fp, fv = pv_mma.make_fragment_A(s_p), pv_mma.make_fragment_B(s_v)
            cute.arch.mbarrier_wait(q_full, 0)
            copy_scales(s_sq[None, None, None, 0], sf_q)
            fill_scales(s_sp, tid % 32, 119)
            cute.arch.fence_proxy("async.shared", space="cta")
            cute.arch.sync_warp()
            copy_scales(s_sp[None, None, None, 0], sf_p)
            issue_scores(
                qk_mma, scores, fq, fk, s_sk, sf_q, sf_k, kv_full, score_full, score_empty,
                cutlass.Int32(0), sample, score_stages, head_dim // 64,
            )
            for key in range(q_block + 1):
                if key < q_block:
                    issue_scores(
                        qk_mma, scores, fq, fk, s_sk, sf_q, sf_k, kv_full, score_full, score_empty,
                        key + 1, sample, score_stages, head_dim // 64,
                    )
                issue_pv(pv_mma, out_acc, fp, fv, s_sv, sf_p, sf_v, p_full, p_empty,
                         pv_full, kv_empty, key, sample, p_stages)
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
            p_slot = key % p_stages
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
            if cutlass.const_expr(p_stages != STAGES):
                trace_push(sample, "wait_p_slot")
                cute.arch.mbarrier_wait(p_empty + p_slot, ((key // p_stages) & 1) ^ 1)
                trace_pop(sample)
            p = cute.make_tensor(
                cute.recast_ptr(s_p[None, None, None, p_slot].iterator, swizzle_=p_layout.inner, dtype=U32),
                cute.make_layout((4, TILE // 16, TILE), stride=(1, 4, TILE // 4)),
            )
            if cutlass.const_expr(mask_prepass):
                if key == q_block:
                    apply_diagonal_mask(reg, coords)
            maximum, denominator, factor = fp8_probabilities(
                reg, coords, p, maximum, denominator, key == q_block, not mask_prepass,
                packed_mul, emulation_period,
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
            cute.arch.mbarrier_arrive(p_full + p_slot)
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
    score_stages: cutlass.Constexpr, trace_head_stride: cutlass.Constexpr,
    split_mma: cutlass.Constexpr, packed_mul: cutlass.Constexpr,
    p_stages: cutlass.Constexpr, mask_prepass: cutlass.Constexpr,
    emulation_period: cutlass.Constexpr, stream: cuda.CUstream,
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
    major = tcgen05.OperandMajorMode.K
    pv_mma = cute.make_tiled_mma(tcgen05.MmaMXF8F6F4Op(
        FP8, FP4, (TILE, value_panel, GROUP), group, tcgen05.OperandSource.SMEM, major, major,
    ))
    qk_tile = (TILE, TILE, head_dim)
    pv_tile = (TILE, value_panel, TILE)
    q_layout = sm100.make_smem_layout_a(qk_mma, qk_tile, FP4, 1)
    k_layout = sm100.make_smem_layout_b(qk_mma, qk_tile, FP4, STAGES)
    v_layout = sm100.make_smem_layout_b(pv_mma, pv_tile, U8, STAGES)
    p_layout = sm100.make_smem_layout_a(pv_mma, pv_tile, FP8, p_stages)
    sq_layout = blockscaled.make_smem_layout_sfa(qk_mma, qk_tile, GROUP, 1)
    sk_layout = blockscaled.make_smem_layout_sfb(qk_mma, qk_tile, GROUP, STAGES)
    sv_layout = blockscaled.make_smem_layout_sfb(pv_mma, pv_tile, GROUP, STAGES)
    sp_layout = blockscaled.make_smem_layout_sfa(pv_mma, pv_tile, GROUP, 1)
    tma = cpasync.CopyBulkTensorTileG2SOp(group)
    q_atom, q = cute.nvgpu.make_tiled_tma_atom_A(tma, q, q_layout, qk_tile, qk_mma)
    k_atom, k = cute.nvgpu.make_tiled_tma_atom_B(tma, k, k_layout, qk_tile, qk_mma)
    v_atom, v = cute.nvgpu.make_tiled_tma_atom_B(tma, v, v_layout, pv_tile, pv_mma, internal_type=U8)
    sq_atom, sq = cute.nvgpu.make_tiled_tma_atom_A(tma, sq, sq_layout, qk_tile, qk_mma, internal_type=cutlass.Int16)
    sk_atom, sk = cute.nvgpu.make_tiled_tma_atom_B(tma, sk, sk_layout, qk_tile, qk_mma, internal_type=cutlass.Int16)
    sv_atom, sv = cute.nvgpu.make_tiled_tma_atom_B(tma, sv, sv_layout, pv_tile, pv_mma, internal_type=cutlass.Int16)
    forward(
        qk_mma, pv_mma, q_atom, q, k_atom, k, v_atom, v, sq_atom, sq, sk_atom, sk, sv_atom, sv,
        q_layout, k_layout, v_layout, p_layout, sq_layout, sk_layout, sv_layout, sp_layout,
        out, heads // kv_heads, head_dim, value_panel, score_stages, trace_head_stride,
        split_mma, packed_mul, p_stages, mask_prepass, emulation_period,
    ).launch(grid=(seq // TILE, batches * heads, head_dim // value_panel),
             block=(THREADS + (32 if split_mma else 0), 1, 1), stream=stream)



def build_variant(
    case, inputs, output_dir, *, split_mma=False, packed_mul=True, p_stages=STAGES,
    mask_prepass=True, emulation_period=0,
):
    launch = compile_prefill(
        case, inputs, output_dir, dispatch, TILE, TILE, STAGES, 8,
        split_mma, packed_mul, p_stages, mask_prepass, emulation_period,
    )
    launch.dtype = "mxfp4_qkv_fp8p"
    launch.validation = dict(atol=0.08, rtol=0.05, relative_l2=0.02)
    launch.layout = dict(
        tile=[TILE, TILE], threads=THREADS + (32 if split_mma else 0), v_scale_axis="token",
        prob_dtype="e4m3", numerator_storage="tmem", tmem_columns=TMEM_COLUMNS,
        score_stages=STAGES, kv_stages=STAGES, probability_stages=p_stages,
        split_mma_issue=split_mma, packed_probability_mul=packed_mul,
        separate_diagonal_mask=mask_prepass, exp2_emulation_period=emulation_period,
    )
    return launch


def build(case, inputs, output_dir):
    return build_variant(case, inputs, output_dir, mask_prepass=False, packed_mul=False)


build.comparisons = (
    ("mxfp4_prefill_v5", build_v5),
    ("Prepass · scalar P", partial(build_variant, packed_mul=False)),
    ("Separate QK/PV · P2", partial(build_variant, split_mma=True)),
    ("Separate QK/PV · P3", partial(build_variant, split_mma=True, p_stages=3)),
    ("In-loop mask · native ex2", partial(build_variant, mask_prepass=False, packed_mul=False)),
    ("In-loop mask · quarter polynomial", partial(build_variant, mask_prepass=False, emulation_period=1)),
    ("Prepass · quarter polynomial", partial(build_variant, emulation_period=1)),
)
