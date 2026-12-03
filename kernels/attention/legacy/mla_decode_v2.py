"""Pipelined SM100 shared-latent decode with two 256-channel output panels."""

from shlex import quote

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
import cutlass.utils as utils
import cutlass.utils.blackwell_helpers as sm100
import cutlass.utils.blockscaled_layout as blockscaled
import torch
from cutlass.cute.nvgpu import cpasync, tcgen05
from cutlass.cute.runtime import make_ptr

from kernels.attention.legacy.indexer_v1 import copy_scales, issue_load
from kernels.attention.legacy.mla_decode_v1 import (
    BF16,
    DIM,
    FP4,
    FP8,
    FP32,
    GROUP,
    GROUPS,
    HEADS,
    LOG2_SCALE,
    PROBABILITY_SHIFT,
    ROWS,
    SF,
    TMEM_COLUMNS,
    U8,
    U32,
    fill_scales,
    pack_fp8,
    probability_scale,
)
from kernels.attention.legacy.mla_decode_v1 import (
    build as build_v1,
)
from kernels.attention.legacy.mxfp4_prefill_v4 import (
    load_stage,
    mma_commit,
    mma_tile,
    tmem_thread_fence,
)
from kernels.common import iket
from kernels.common.inputs import tiled_scales

TOKENS = 32
STAGES = 2
GROUPS_PER_BAND = 4
BANDS = 2
VALUE_PANEL = GROUPS_PER_BAND * BANDS * GROUP
MMA_WARP = HEADS // 32
TMA_WARP = MMA_WARP + 1
THREADS = (TMA_WARP + 1) * 32
QK_TILE = (ROWS, TOKENS, DIM)
PV_TILE = (ROWS, GROUP, TOKENS)
V_TILE = (ROWS, VALUE_PANEL, TOKENS)
SCALE_TILE = (ROWS, GROUPS)


@cute.jit
def pack_probabilities(logits, maximum, denominator, packed, scale_words, panel, row, slot):
    low, high = maximum, maximum
    for i in cutlass.range_constexpr(0, TOKENS, 2):
        logits[i] *= FP32(LOG2_SCALE)
        logits[i + 1] *= FP32(LOG2_SCALE)
        low = cute.arch.fmax(low, logits[i])
        high = cute.arch.fmax(high, logits[i + 1])
    next_max = cute.arch.fmax(low, high)
    factor = cute.math.exp2(maximum - next_max, fastmath=True)
    denominator *= factor
    store = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), U32, num_bits_per_copy=128)
    words = cute.make_rmem_tensor((4, GROUPS_PER_BAND, BANDS), U32)
    for block in cutlass.range_constexpr(TOKENS // 16):
        for word in cutlass.range_constexpr(4):
            i = block * 16 + word * 4
            p0 = cute.math.exp2(logits[i] - next_max, fastmath=True)
            p1 = cute.math.exp2(logits[i + 1] - next_max, fastmath=True)
            p2 = cute.math.exp2(logits[i + 2] - next_max, fastmath=True)
            p3 = cute.math.exp2(logits[i + 3] - next_max, fastmath=True)
            denominator += (p0 + p1) + (p2 + p3)
            for band in cutlass.range_constexpr(BANDS):
                group_word = panel * BANDS + band
                s0 = scale_words[i, group_word]
                s1 = scale_words[i + 1, group_word]
                s2 = scale_words[i + 2, group_word]
                s3 = scale_words[i + 3, group_word]
                for g in cutlass.range_constexpr(GROUPS_PER_BAND):
                    words[word, g, band] = pack_fp8(
                        p0 * probability_scale(s0, g), p1 * probability_scale(s1, g),
                        p2 * probability_scale(s2, g), p3 * probability_scale(s3, g),
                    )
        for band in cutlass.range_constexpr(BANDS):
            for g in cutlass.range_constexpr(GROUPS_PER_BAND):
                col = block + g * (TOKENS // 16)
                cute.copy(store, words[None, g, band], packed[None, col, row, band, slot])
    return next_max, denominator, factor


@cute.jit
def issue_scores(mma, scores, fq, fk, s_sk, sf_q, sf_k, kv_full, score_full, key):
    slot = key % STAGES
    iket.range_push("wait_inputs")
    cute.arch.mbarrier_wait(kv_full + slot, (key // STAGES) & 1)
    iket.range_pop()
    iket.range_push("qk_mma")
    copy_scales(s_sk[None, None, None, slot], sf_k)
    dst = cute.make_tensor(scores.iterator + slot * TOKENS, scores.layout)
    mma_tile(mma, dst, fq, fk, 0, slot, sf_q, sf_k, False, DIM // GROUP)
    mma_commit(score_full + slot)
    iket.range_pop()


@cute.jit
def issue_values(mma, numerator, fp, fv, sf_p, sf_v, slot, accumulate):
    mma = cute.make_tiled_mma(mma.op)
    for band in cutlass.range_constexpr(BANDS):
        for g in cutlass.range_constexpr(GROUPS_PER_BAND):
            group = band * GROUPS_PER_BAND + g
            dst = cute.make_tensor(numerator.iterator + group * GROUP, numerator.layout)
            for step in cutlass.range_constexpr(TOKENS // GROUP):
                mma.set(tcgen05.Field.ACCUMULATE, accumulate if step == 0 else True)
                mma.set(tcgen05.Field.SFA, sf_p[None, None, step].iterator)
                mma.set(tcgen05.Field.SFB, sf_v[None, None, step].iterator)
                p = fp[None, None, g * (TOKENS // GROUP) + step, slot * BANDS + band]
                v = fv[None, group, step, slot]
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
    out: cute.Tensor, key_tiles: cutlass.Constexpr,
):
    @cute.struct
    class Shared:
        q_full: cutlass.Int64
        kv_full: cute.struct.MemRange[cutlass.Int64, STAGES]
        kv_empty: cute.struct.MemRange[cutlass.Int64, STAGES]
        score_full: cute.struct.MemRange[cutlass.Int64, STAGES]
        p_full: cute.struct.MemRange[cutlass.Int64, STAGES]
        o_full: cutlass.Int64
        tmem: cutlass.Int32

    tid, _, _ = cute.arch.thread_idx()
    panel, batch, _ = cute.arch.block_idx()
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
    score_full, p_full = sync.score_full.data_ptr(), sync.p_full.data_ptr()
    if warp == TMA_WARP:
        with cute.arch.elect_one():
            cute.arch.mbarrier_init(q_full, 1)
            cute.arch.mbarrier_init(o_full, 1)
            for stage in cutlass.range_constexpr(STAGES):
                cute.arch.mbarrier_init(kv_full + stage, 1)
                cute.arch.mbarrier_init(kv_empty + stage, 1)
                cute.arch.mbarrier_init(score_full + stage, 1)
                cute.arch.mbarrier_init(p_full + stage, HEADS)
    cute.arch.mbarrier_init_fence()
    cute.arch.barrier()

    allocator = utils.TmemAllocator(
        sync.tmem.ptr, barrier_for_retrieve=pipeline.NamedBarrier(barrier_id=1, num_threads=THREADS),
    )
    allocator.allocate(TMEM_COLUMNS)
    allocator.wait_for_alloc()
    ptr = allocator.retrieve_ptr(FP32)
    allocator.relinquish_alloc_permit()
    score_layout = qk.make_fragment_C(qk.partition_shape_C(QK_TILE[:2])).layout
    out_layout = pv.make_fragment_C(pv.partition_shape_C(PV_TILE[:2])).layout
    scores = cute.make_tensor(ptr, score_layout)
    numerator = cute.make_tensor(ptr + STAGES * TOKENS, out_layout)
    q_sf = blockscaled.make_tmem_layout_sfa(qk, QK_TILE, GROUP, cute.slice_(sq_layout, (None, None, None, 0)))
    k_sf = blockscaled.make_tmem_layout_sfb(qk, QK_TILE, GROUP, cute.slice_(sk_layout, (None, None, None, 0)))
    p_sf = blockscaled.make_tmem_layout_sfa(pv, PV_TILE, GROUP, cute.slice_(sp_layout, (None, None, None, 0)))
    v_sf = blockscaled.make_tmem_layout_sfb(pv, PV_TILE, GROUP, cute.slice_(sv_layout, (None, None, None, 0)))
    offset = STAGES * TOKENS + VALUE_PANEL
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
        kt = qk_thread.partition_B(cute.local_tile(k, (TOKENS, DIM), (None, None, None)))
        sk_src = cute.local_tile(sk, SCALE_TILE, (0, 0, None))
        sk_dst = cute.make_tensor(s_sk.iterator, cute.make_layout((*SCALE_TILE, STAGES)))
        scale_dst, scale_src = cpasync.tma_partition(
            sk_atom, 0, cute.make_layout(1),
            cute.group_modes(sk_dst, 0, 2), cute.group_modes(sk_src, 0, 2),
        )
        with cute.arch.elect_one():
            cute.arch.mbarrier_arrive_and_expect_tx(q_full, ROWS * DIM)
        issue_load(q_atom, s_q, qt, 0, batch, q_full)
        for key in range(key_tiles):
            slot = key % STAGES
            iket.range_push("wait_kv_slot")
            cute.arch.mbarrier_wait(kv_empty + slot, ((key // STAGES) & 1) ^ 1)
            iket.range_pop()
            iket.range_push("tma_issue_latent")
            bar = kv_full + slot
            with cute.arch.elect_one():
                cute.arch.mbarrier_arrive_and_expect_tx(bar, TOKENS * DIM // 2 + ROWS * GROUPS)
            load_stage(k_atom, s_k, kt, key, batch, slot, bar)
            cute.copy(sk_atom, scale_src[None, batch * key_tiles + key], scale_dst[None, slot], tma_bar_ptr=bar)
            iket.range_pop()
    elif warp == MMA_WARP:
        fq, fk = qk.make_fragment_A(s_q), qk.make_fragment_B(s_k)
        fp, fv = pv.make_fragment_A(s_p), pv.make_fragment_B(s_v)
        fill_scales(s_sq, tid % 32, 127)
        fill_scales(s_sp, tid % 32, 127 - PROBABILITY_SHIFT)
        fill_scales(s_sv, tid % 32, 127)
        cute.arch.fence_proxy("async.shared", space="cta")
        cute.arch.sync_warp()
        copy_scales(s_sq[None, None, None, 0], sf_q)
        copy_scales(s_sp[None, None, None, 0], sf_p)
        copy_scales(s_sv[None, None, None, 0], sf_v)
        cute.arch.mbarrier_wait(q_full, 0)
        issue_scores(qk, scores, fq, fk, s_sk, sf_q, sf_k, kv_full, score_full, cutlass.Int32(0))
        for key in range(key_tiles):
            # A KV slot cannot be loaded again until its previous PV completes.
            # This also protects its score and probability slots from early reuse.
            if key + 1 < key_tiles:
                issue_scores(qk, scores, fq, fk, s_sk, sf_q, sf_k, kv_full, score_full, key + 1)
            slot = key % STAGES
            iket.range_push("wait_probability")
            cute.arch.mbarrier_wait(p_full + slot, (key // STAGES) & 1)
            tmem_thread_fence(False)
            iket.range_pop()
            iket.range_push("pv_mma")
            issue_values(pv, numerator, fp, fv, sf_p, sf_v, slot, key != 0)
            mma_commit(o_full)
            mma_commit(kv_empty + slot)
            iket.range_pop()
    else:
        load_atom = cute.make_copy_atom(tcgen05.Ld32x32bOp(tcgen05.Repetition.x32), FP32)
        update_atom = cute.make_copy_atom(tcgen05.St32x32bOp(tcgen05.Repetition.x32), FP32)
        score_load = tcgen05.make_tmem_copy(load_atom, scores).get_slice(tid)
        out_load = tcgen05.make_tmem_copy(load_atom, numerator).get_slice(tid)
        out_update = tcgen05.make_tmem_copy(update_atom, numerator).get_slice(tid)
        score_coords = score_load.partition_D(qk_thread.partition_C(cute.make_identity_tensor(QK_TILE[:2])))
        out_coords = out_load.partition_D(pv_thread.partition_C(cute.make_identity_tensor(PV_TILE[:2])))
        logits = cute.make_rmem_tensor(score_coords.shape, FP32)
        accum = cute.make_rmem_tensor(out_coords.shape, FP32)
        row, _ = score_coords[0]
        maximum, denominator = FP32(float("-inf")), FP32(0)
        pack_cols = TOKENS * GROUPS_PER_BAND // 4
        packed = cute.make_tensor(
            cute.recast_ptr(s_p.iterator, swizzle_=p_layout.inner, dtype=U32),
            cute.make_layout(
                (4, pack_cols // 4, ROWS, BANDS, STAGES),
                stride=(1, 4, pack_cols, ROWS * pack_cols, ROWS * pack_cols * BANDS),
            ),
        )
        store_p = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), U32, num_bits_per_copy=128)
        zero = cute.make_rmem_tensor((4,), U32)
        zero.fill(0)
        for slot in cutlass.range_constexpr(STAGES):
            for band in cutlass.range_constexpr(BANDS):
                for col in cutlass.range_constexpr(pack_cols // 4):
                    cute.copy(store_p, zero, packed[None, col, row + HEADS, band, slot])
        for key in range(key_tiles):
            slot = key % STAGES
            iket.range_push("wait_qk")
            cute.arch.mbarrier_wait(score_full + slot, (key // STAGES) & 1)
            tmem_thread_fence(False)
            iket.range_pop()
            iket.range_push("softmax_quantize_p")
            score = cute.make_tensor(scores.iterator + slot * TOKENS, score_layout)
            cute.copy(score_load, score_load.partition_S(score), logits)
            cute.arch.fence_view_async_tmem_load()
            sk_stage = s_sk[None, None, None, slot]
            scale_words = cute.make_tensor(
                cute.recast_ptr(sk_stage.iterator, dtype=U32),
                cute.make_layout(((32, 4), DIM // (4 * GROUP)), stride=((4, 1), ROWS)),
            )
            maximum, denominator, factor = pack_probabilities(
                logits, maximum, denominator, packed, scale_words, panel, row, slot,
            )
            cute.arch.fence_proxy("async.shared", space="cta")
            iket.range_pop()
            if key != 0:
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
            cute.arch.mbarrier_arrive(p_full + slot)
        iket.range_push("wait_final_pv")
        cute.arch.mbarrier_wait(o_full, (key_tiles - 1) & 1)
        tmem_thread_fence(False)
        iket.range_pop()
        iket.range_push("final_store")
        inv = cute.arch.rcp_approx(denominator)
        store = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), BF16, num_bits_per_copy=128)
        values = cute.make_rmem_tensor((8,), BF16)
        out_row, _ = out_coords[0]
        for group in cutlass.range_constexpr(VALUE_PANEL // GROUP):
            part = cute.make_tensor(numerator.iterator + group * GROUP, out_layout)
            cute.copy(out_load, out_load.partition_S(part), accum)
            for word in cutlass.range_constexpr(GROUP // 8):
                for i in cutlass.range_constexpr(8):
                    values[i] = (accum[word * 8 + i] * inv).to(BF16)
                output_group = panel * (VALUE_PANEL // GROUP) + group
                cute.copy(store, values, out[None, word, output_group, out_row, batch])
        cute.arch.fence_view_async_tmem_load()
        iket.range_pop()
    cute.arch.barrier()
    allocator.free(ptr)


@cute.jit
def dispatch(
    q_ptr: cute.Pointer, kv_ptr: cute.Pointer, sk_ptr: cute.Pointer, out_ptr: cute.Pointer,
    batch: cutlass.Constexpr, seq: cutlass.Constexpr, stream: cuda.CUstream,
):
    q = cute.make_tensor(q_ptr, cute.make_layout((HEADS, DIM, batch), stride=(DIM, 1, HEADS * DIM)))
    k = cute.make_tensor(kv_ptr, cute.make_layout((seq, DIM, batch), stride=(DIM, 1, seq * DIM)))
    key_tiles = seq // TOKENS
    sk = cute.make_tensor(sk_ptr, cute.make_layout((*SCALE_TILE, batch * key_tiles)))
    out = cute.make_tensor(out_ptr, cute.make_layout((8, GROUP // 8, GROUPS, HEADS, batch)))
    cta = tcgen05.CtaGroup.ONE
    k_major, mn_major = tcgen05.OperandMajorMode.K, tcgen05.OperandMajorMode.MN
    qk = cute.make_tiled_mma(tcgen05.MmaMXF8F6F4Op(
        FP8, FP4, (ROWS, TOKENS, GROUP), cta, tcgen05.OperandSource.SMEM, k_major, k_major,
    ))
    pv = cute.make_tiled_mma(tcgen05.MmaMXF8F6F4Op(
        FP8, FP4, (ROWS, GROUP, GROUP), cta, tcgen05.OperandSource.SMEM, k_major, mn_major,
    ))
    q_layout = sm100.make_smem_layout_a(qk, QK_TILE, FP8, 1)
    k_layout = sm100.make_smem_layout_b(qk, QK_TILE, U8, STAGES)
    p_layout = sm100.make_smem_layout_a(
        pv, (ROWS, GROUP, TOKENS * GROUPS_PER_BAND), FP8, STAGES * BANDS,
    )
    v_layout = sm100.make_smem_layout_b(pv, V_TILE, U8, STAGES)
    k_stride, v_stride = k_layout.outer.stride, v_layout.outer.stride
    assert k_layout.inner == v_layout.inner
    assert v_stride[0] == (k_stride[0][1], k_stride[0][0])
    v_layout = cute.make_composed_layout(
        v_layout.inner, 0,
        cute.make_layout(v_layout.outer.shape, stride=(*v_stride[:3], k_stride[3])),
    )
    sq_layout = blockscaled.make_smem_layout_sfa(qk, QK_TILE, GROUP, 1)
    sk_layout = blockscaled.make_smem_layout_sfb(qk, QK_TILE, GROUP, STAGES)
    sp_layout = blockscaled.make_smem_layout_sfa(pv, PV_TILE, GROUP, 1)
    sv_layout = blockscaled.make_smem_layout_sfb(pv, PV_TILE, GROUP, 1)
    assert sk_layout.stride[3] == ROWS * GROUPS
    tma = cpasync.CopyBulkTensorTileG2SOp(cta)
    q_atom, q = cute.nvgpu.make_tiled_tma_atom_A(tma, q, q_layout, QK_TILE, qk)
    k_atom, k = cute.nvgpu.make_tiled_tma_atom_B(tma, k, k_layout, QK_TILE, qk, internal_type=U8)
    sk_atom, sk = cpasync.make_tiled_tma_atom(tma, sk, cute.make_layout(SCALE_TILE), SCALE_TILE)
    decode(
        qk, pv, q_atom, q, q_layout, k_atom, k, k_layout, sk_atom, sk, sk_layout,
        v_layout, p_layout, sq_layout, sp_layout, sv_layout, out, key_tiles,
    ).launch(grid=(DIM // VALUE_PANEL, batch, 1), block=(THREADS, 1, 1), stream=stream)


def build(case, inputs, output_dir):
    if (
        case["operation"] != "attention" or case.get("kv_layout") != "shared_latent"
        or (case["H_q"], case["H_kv"], case["S_q"], case["D_qk"], case["D_v"]) != (HEADS, 1, 1, DIM, DIM)
        or (case["q_dtype"], case["kv_dtype"]) != ("fp8", "mxfp4")
        or case["causal"] or case["S_kv"] <= 0 or case["S_kv"] % TOKENS
    ):
        raise ValueError("MLA decode v2 requires the A3 shared-latent layout and full KV tiles")

    q, kv = inputs.q_native, inputs.k_native
    raw = inputs.k_scales.reshape(-1, TOKENS, GROUPS)
    padded = torch.nn.functional.pad(raw, (0, 0, 0, ROWS - TOKENS), value=127)
    sk = tiled_scales(padded.reshape(-1, GROUPS))
    batch, seq = case["B"], case["S_kv"]
    out = torch.empty((batch, HEADS, 1, DIM), device=q.device, dtype=torch.bfloat16)
    operands = (q, kv, sk, out)
    args = tuple(
        make_ptr(dtype, tensor.data_ptr(), cute.AddressSpace.gmem, assumed_align=16)
        for dtype, tensor in zip((FP8, FP4, SF, BF16), operands)
    )

    def stream():
        return cuda.CUstream(torch.cuda.current_stream().cuda_stream)

    output_dir.mkdir(parents=True, exist_ok=True)
    compiled = cute.compile(
        dispatch, *args, batch, seq, stream(),
        options=f"--keep-ptx --keep-cubin --dump-dir {quote(str(output_dir))}",
    )

    def launch():
        _ = operands
        compiled(*args, stream())
        return out

    launch.dtype = "fp8q_mxfp4kv_fp8p"
    launch.validation = dict(atol=0.02, rtol=0.04, relative_l2=0.04)
    launch.layout = dict(
        kv_layout="shared_latent", kv_tokens_per_tile=TOKENS, q_rows=ROWS,
        value_panel=VALUE_PANEL, qk_repeats=DIM // VALUE_PANEL, threads=THREADS,
        tmem_columns=TMEM_COLUMNS, numerator_storage="tmem", reuses_k_tile_for_v=True,
        kv_stages=STAGES, score_stages=STAGES, probability_stages=STAGES,
    )
    return launch


build.comparisons = (("mla_decode_v1", build_v1),)
