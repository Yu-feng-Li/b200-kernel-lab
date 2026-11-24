"""SM100 shared-latent decode with native FP8 × E2M1 QK and PV."""

from shlex import quote

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
import cutlass.utils as utils
import cutlass.utils.blackwell_helpers as sm100
import cutlass.utils.blockscaled_layout as blockscaled
import torch
from cutlass._mlir.dialects import llvm
from cutlass.cute.nvgpu import cpasync, tcgen05
from cutlass.cute.runtime import make_ptr
from cutlass.cutlass_dsl import dsl_user_op

from kernels.attention.indexer_v1 import copy_scales, issue_load
from kernels.attention.mxfp4_prefill_v4 import mma_commit, mma_tile, tmem_thread_fence
from kernels.common import iket
from kernels.common.inputs import tiled_scales


HEADS = 64
DIM = 512
ROWS = 128
TOKENS = 128
GROUP = 32
GROUPS = DIM // GROUP
GROUPS_PER_CTA = 4
THREADS = HEADS + 32
TMEM_COLUMNS = 512
PROBABILITY_SHIFT = 7
LOG2_SCALE = 1.4426950408889634 / DIM**0.5
QK_TILE = (ROWS, TOKENS, DIM)
PV_TILE = (ROWS, GROUP, TOKENS)
V_TILE = (ROWS, GROUPS_PER_CTA * GROUP, TOKENS)
FP4 = cutlass.Float4E2M1FN
FP8 = cutlass.Float8E4M3FN
FP32 = cutlass.Float32
BF16 = cutlass.BFloat16
SF = cutlass.Float8E8M0FNU
U8 = cutlass.Uint8
U32 = cutlass.Uint32


@dsl_user_op
def probability_scale(word, group: cutlass.Constexpr, *, loc=None, ip=None):
    exponent = (word >> U32(group * 8)) & U32(255)
    bits = (exponent + U32(PROBABILITY_SHIFT)) << U32(23)
    return FP32(llvm.bitcast(FP32.mlir_type, bits.ir_value(), loc=loc, ip=ip))


@dsl_user_op
def pack_fp8(a, b, c, d, *, loc=None, ip=None):
    return U32(llvm.inline_asm(
        U32.mlir_type, [x.ir_value() for x in (a, b, c, d)],
        """{
            .reg .b16 p0, p1;
            cvt.rn.satfinite.e4m3x2.f32 p0, $2, $1;
            cvt.rn.satfinite.e4m3x2.f32 p1, $4, $3;
            mov.b32 $0, {p0, p1};
        }""",
        "=r,f,f,f,f", has_side_effects=False, loc=loc, ip=ip,
    ))


@cute.jit
def fill_scales(storage, lane, exponent: cutlass.Constexpr):
    words = cute.make_tensor(
        cute.recast_ptr(storage.iterator, dtype=U32),
        cute.make_layout(cute.cosize(storage.layout) // 4),
    )
    for i in cutlass.range_constexpr(cute.size(words) // 32):
        words[lane + 32 * i] = U32(exponent * 0x01010101)


@cute.jit
def value_mma(mma, dst, p, v, group: cutlass.Constexpr, sf_p, sf_v, accumulate):
    mma = cute.make_tiled_mma(mma.op)
    for step in cutlass.range_constexpr(TOKENS // GROUP):
        mma.set(tcgen05.Field.ACCUMULATE, accumulate if step == 0 else True)
        mma.set(tcgen05.Field.SFA, sf_p[None, None, step].iterator)
        mma.set(tcgen05.Field.SFB, sf_v[None, None, step].iterator)
        value = v[None, group, step, 0]
        value = cute.make_tensor(value.iterator, cute.append(value.layout, cute.make_layout(1, stride=0)))
        cute.gemm(mma, dst, p[None, None, step, group], value, dst)


@cute.jit
def probability_tile(logits, maximum, denominator, packed, raw_scales, row, panel, store):
    peak0, peak1, peak2, peak3 = maximum, maximum, maximum, maximum
    for i in cutlass.range_constexpr(0, TOKENS, 4):
        peak0 = cute.arch.fmax(peak0, logits[i] * FP32(LOG2_SCALE))
        peak1 = cute.arch.fmax(peak1, logits[i + 1] * FP32(LOG2_SCALE))
        peak2 = cute.arch.fmax(peak2, logits[i + 2] * FP32(LOG2_SCALE))
        peak3 = cute.arch.fmax(peak3, logits[i + 3] * FP32(LOG2_SCALE))
    next_max = cute.arch.fmax(cute.arch.fmax(peak0, peak1), cute.arch.fmax(peak2, peak3))
    factor = cute.math.exp2(maximum - next_max, fastmath=True)
    denominator *= factor
    words = cute.make_rmem_tensor((4, GROUPS_PER_CTA), U32)
    for block in cutlass.range_constexpr(TOKENS // 16):
        for word in cutlass.range_constexpr(4):
            i = block * 16 + word * 4
            p0 = cute.math.exp2(logits[i] * FP32(LOG2_SCALE) - next_max, fastmath=True)
            p1 = cute.math.exp2(logits[i + 1] * FP32(LOG2_SCALE) - next_max, fastmath=True)
            p2 = cute.math.exp2(logits[i + 2] * FP32(LOG2_SCALE) - next_max, fastmath=True)
            p3 = cute.math.exp2(logits[i + 3] * FP32(LOG2_SCALE) - next_max, fastmath=True)
            denominator += (p0 + p1) + (p2 + p3)
            s0 = raw_scales[i, panel]
            s1 = raw_scales[i + 1, panel]
            s2 = raw_scales[i + 2, panel]
            s3 = raw_scales[i + 3, panel]
            # Fold each feature group's per-token V scale into its own FP8 P.
            for g in cutlass.range_constexpr(GROUPS_PER_CTA):
                words[word, g] = pack_fp8(
                    p0 * probability_scale(s0, g), p1 * probability_scale(s1, g),
                    p2 * probability_scale(s2, g), p3 * probability_scale(s3, g),
                )
        for g in cutlass.range_constexpr(GROUPS_PER_CTA):
            cute.copy(store, words[None, g], packed[None, block, row, g])
    return next_max, denominator, factor


@cute.kernel
def decode(
    qk: cute.TiledMma, pv: cute.TiledMma,
    q_atom: cute.CopyAtom, q: cute.Tensor, q_layout: cute.ComposedLayout,
    k_atom: cute.CopyAtom, k: cute.Tensor, k_layout: cute.ComposedLayout,
    sk_atom: cute.CopyAtom, sk: cute.Tensor, sk_layout: cute.Layout,
    v_layout: cute.ComposedLayout,
    p_layout: cute.ComposedLayout, sq_layout: cute.Layout,
    sp_layout: cute.Layout, sv_layout: cute.Layout,
    out: cute.Tensor, key_tiles: cutlass.Constexpr, tx_bytes: cutlass.Constexpr,
):
    @cute.struct
    class Shared:
        query_ready: cutlass.Int64
        latent_ready: cutlass.Int64
        score_ready: cutlass.Int64
        probability_ready: cutlass.Int64
        output_ready: cutlass.Int64
        tmem: cutlass.Int32

    tid, _, _ = cute.arch.thread_idx()
    panel, batch, _ = cute.arch.block_idx()
    first_group = panel * GROUPS_PER_CTA
    warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
    smem = utils.SmemAllocator()
    sync = smem.allocate(Shared)
    s_q = smem.allocate_tensor(FP8, q_layout.outer, 128, swizzle=q_layout.inner)
    s_k = smem.allocate_tensor(U8, k_layout.outer, 128, swizzle=k_layout.inner)
    s_k_scale = smem.allocate_tensor(SF, sk_layout, 128)
    # A 128-feature slice of K-major K is MN-major V with the same
    # padded FP4 format and SW128 swizzle. Both MMAs use the same bytes.
    panel_stride = k_layout.outer.stride[2][1]
    s_v = cute.make_tensor(s_k.iterator + panel * panel_stride, v_layout.outer)
    s_p = smem.allocate_tensor(FP8, p_layout.outer, 128, swizzle=p_layout.inner)
    s_q_scale = smem.allocate_tensor(SF, sq_layout, 128)
    s_p_scale = smem.allocate_tensor(SF, sp_layout, 128)
    s_v_scale = smem.allocate_tensor(SF, sv_layout, 128)

    q_ready, latent_ready = sync.query_ready.ptr, sync.latent_ready.ptr
    score_ready, p_ready, o_ready = sync.score_ready.ptr, sync.probability_ready.ptr, sync.output_ready.ptr
    if warp == HEADS // 32:
        with cute.arch.elect_one():
            cute.arch.mbarrier_init(q_ready, 1)
            cute.arch.mbarrier_init(latent_ready, 1)
            cute.arch.mbarrier_init(score_ready, 1)
            cute.arch.mbarrier_init(p_ready, HEADS)
            cute.arch.mbarrier_init(o_ready, 1)
    cute.arch.mbarrier_init_fence()
    cute.arch.barrier()
    allocator = utils.TmemAllocator(
        sync.tmem.ptr, barrier_for_retrieve=pipeline.NamedBarrier(barrier_id=1, num_threads=THREADS),
    )
    allocator.allocate(TMEM_COLUMNS)
    allocator.wait_for_alloc()
    ptr = allocator.retrieve_ptr(FP32)
    allocator.relinquish_alloc_permit()
    score = cute.make_tensor(ptr, qk.make_fragment_C(qk.partition_shape_C(QK_TILE[:2])).layout)
    numerator = cute.make_tensor(
        ptr + TOKENS, pv.make_fragment_C(pv.partition_shape_C(PV_TILE[:2])).layout,
    )
    q_sf = blockscaled.make_tmem_layout_sfa(qk, QK_TILE, GROUP, cute.slice_(sq_layout, (None, None, None, 0)))
    k_sf = blockscaled.make_tmem_layout_sfb(qk, QK_TILE, GROUP, cute.slice_(sk_layout, (None, None, None, 0)))
    p_sf = blockscaled.make_tmem_layout_sfa(pv, PV_TILE, GROUP, cute.slice_(sp_layout, (None, None, None, 0)))
    v_sf = blockscaled.make_tmem_layout_sfb(pv, PV_TILE, GROUP, cute.slice_(sv_layout, (None, None, None, 0)))
    sf_start = TOKENS + GROUPS_PER_CTA * GROUP
    sf_q = cute.make_tensor(cute.recast_ptr(ptr + sf_start, dtype=SF), q_sf)
    sf_start += tcgen05.find_tmem_tensor_col_offset(sf_q)
    sf_k = cute.make_tensor(cute.recast_ptr(ptr + sf_start, dtype=SF), k_sf)
    sf_start += tcgen05.find_tmem_tensor_col_offset(sf_k)
    sf_p = cute.make_tensor(cute.recast_ptr(ptr + sf_start, dtype=SF), p_sf)
    sf_start += tcgen05.find_tmem_tensor_col_offset(sf_p)
    sf_v = cute.make_tensor(cute.recast_ptr(ptr + sf_start, dtype=SF), v_sf)
    assert sf_start + tcgen05.find_tmem_tensor_col_offset(sf_v) <= TMEM_COLUMNS

    qk_thread, pv_thread = qk.get_slice(0), pv.get_slice(0)
    if warp == HEADS // 32:
        qt = qk_thread.partition_A(cute.local_tile(q, (ROWS, DIM), (None, None, None)))
        kt = qk_thread.partition_B(cute.local_tile(k, (TOKENS, DIM), (None, None, None)))
        skt = qk_thread.partition_B(cute.local_tile(sk, (TOKENS, DIM), (None, None, None)))
        fq, fk = qk.make_fragment_A(s_q), qk.make_fragment_B(s_k)
        fp, fv = pv.make_fragment_A(s_p), pv.make_fragment_B(s_v)
        with cute.arch.elect_one():
            cute.arch.mbarrier_arrive_and_expect_tx(q_ready, ROWS * DIM)
        issue_load(q_atom, s_q, qt, 0, batch, q_ready)
        fill_scales(s_q_scale, tid % 32, 127)
        fill_scales(s_p_scale, tid % 32, 127 - PROBABILITY_SHIFT)
        fill_scales(s_v_scale, tid % 32, 127)
        cute.arch.fence_proxy("async.shared", space="cta")
        cute.arch.sync_warp()
        copy_scales(s_q_scale[None, None, None, 0], sf_q)
        copy_scales(s_p_scale[None, None, None, 0], sf_p)
        copy_scales(s_v_scale[None, None, None, 0], sf_v)
        for key in range(key_tiles):
            phase = key & 1
            iket.range_push("tma_issue_latent")
            with cute.arch.elect_one():
                cute.arch.mbarrier_arrive_and_expect_tx(latent_ready, tx_bytes)
            issue_load(k_atom, s_k, kt, key, batch, latent_ready)
            issue_load(sk_atom, s_k_scale, skt, key, batch, latent_ready)
            iket.range_pop()
            iket.range_push("wait_inputs")
            cute.arch.mbarrier_wait(latent_ready, phase)
            if key == 0:
                cute.arch.mbarrier_wait(q_ready, 0)
            iket.range_pop()
            iket.range_push("qk_mma")
            copy_scales(s_k_scale[None, None, None, 0], sf_k)
            mma_tile(qk, score, fq, fk, 0, 0, sf_q, sf_k, False, DIM // GROUP)
            mma_commit(score_ready)
            iket.range_pop()
            iket.range_push("wait_probability")
            cute.arch.mbarrier_wait(p_ready, phase)
            tmem_thread_fence(False)
            iket.range_pop()
            iket.range_push("pv_mma")
            for g in cutlass.range_constexpr(GROUPS_PER_CTA):
                part = cute.make_tensor(numerator.iterator + g * GROUP, numerator.layout)
                value_mma(pv, part, fp, fv, g, sf_p, sf_v, key != 0)
            mma_commit(o_ready)
            iket.range_pop()
            iket.range_push("wait_pv_reuse")
            cute.arch.mbarrier_wait(o_ready, phase)
            iket.range_pop()
    else:
        score_atom = cute.make_copy_atom(tcgen05.Ld32x32bOp(tcgen05.Repetition.x128), FP32)
        out_atom = cute.make_copy_atom(tcgen05.Ld32x32bOp(tcgen05.Repetition.x32), FP32)
        update_atom = cute.make_copy_atom(tcgen05.St32x32bOp(tcgen05.Repetition.x32), FP32)
        score_load = tcgen05.make_tmem_copy(score_atom, score).get_slice(tid)
        out_load = tcgen05.make_tmem_copy(out_atom, numerator).get_slice(tid)
        out_update = tcgen05.make_tmem_copy(update_atom, numerator).get_slice(tid)
        score_coords = score_load.partition_D(qk_thread.partition_C(cute.make_identity_tensor(QK_TILE[:2])))
        out_coords = out_load.partition_D(pv_thread.partition_C(cute.make_identity_tensor(PV_TILE[:2])))
        logits = cute.make_rmem_tensor(score_coords.shape, FP32)
        accum = cute.make_rmem_tensor(out_coords.shape, FP32)
        row, _ = score_coords[0]
        maximum, denominator = FP32(float("-inf")), FP32(0)
        # Each scale word holds the four groups of this value panel for one token.
        raw_scales = cute.make_tensor(
            cute.recast_ptr(s_k_scale.iterator, dtype=U32),
            cute.make_layout(((32, 4), DIM // (4 * GROUP)), stride=((4, 1), 128)),
        )
        packed = cute.make_tensor(
            cute.recast_ptr(s_p.iterator, swizzle_=p_layout.inner, dtype=U32),
            cute.make_layout(
                (4, TOKENS // 16, ROWS, GROUPS_PER_CTA),
                stride=(1, 4, TOKENS // 4, ROWS * TOKENS // 4),
            ),
        )
        store_p = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), U32, num_bits_per_copy=128)
        zero = cute.make_rmem_tensor((4,), U32)
        zero.fill(0)
        # Mixed-precision MMA has 128 physical Q rows. Only the first 64 vary.
        for g in cutlass.range_constexpr(GROUPS_PER_CTA):
            for block in cutlass.range_constexpr(TOKENS // 16):
                cute.copy(store_p, zero, packed[None, block, row + HEADS, g])
        for key in range(key_tiles):
            phase = key & 1
            iket.range_push("wait_qk")
            cute.arch.mbarrier_wait(score_ready, phase)
            tmem_thread_fence(False)
            iket.range_pop()
            iket.range_push("softmax_quantize_p")
            cute.copy(score_load, score_load.partition_S(score), logits)
            cute.arch.fence_view_async_tmem_load()
            maximum, denominator, factor = probability_tile(
                logits, maximum, denominator, packed, raw_scales, row, panel, store_p,
            )
            cute.arch.fence_proxy("async.shared", space="cta")
            iket.range_pop()
            if key != 0 and cute.arch.vote_any_sync(factor != FP32(1)):
                iket.range_push("correct_o")
                for g in cutlass.range_constexpr(GROUPS_PER_CTA):
                    part = cute.make_tensor(numerator.iterator + g * GROUP, numerator.layout)
                    cute.copy(out_load, out_load.partition_S(part), accum)
                    for i in cutlass.range_constexpr(GROUP):
                        accum[i] *= factor
                    cute.copy(out_update, accum, out_update.partition_D(part))
                cute.arch.fence_view_async_tmem_store()
                iket.range_pop()
            tmem_thread_fence(True)
            cute.arch.mbarrier_arrive(p_ready)
        iket.range_push("wait_final_pv")
        cute.arch.mbarrier_wait(o_ready, (key_tiles - 1) & 1)
        tmem_thread_fence(False)
        iket.range_pop()
        iket.range_push("final_store")
        reciprocal = cute.arch.rcp_approx(denominator)
        store = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), BF16, num_bits_per_copy=128)
        values = cute.make_rmem_tensor((8,), BF16)
        out_row, _ = out_coords[0]
        if out_row < HEADS:
            for g in cutlass.range_constexpr(GROUPS_PER_CTA):
                part = cute.make_tensor(numerator.iterator + g * GROUP, numerator.layout)
                cute.copy(out_load, out_load.partition_S(part), accum)
                for word in cutlass.range_constexpr(GROUP // 8):
                    for i in cutlass.range_constexpr(8):
                        values[i] = (accum[word * 8 + i] * reciprocal).to(BF16)
                    cute.copy(store, values, out[None, word, first_group + g, out_row, batch])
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
    sk = cute.make_tensor(sk_ptr, blockscaled.tile_atom_to_shape_SF(k.shape, GROUP))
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
    k_layout = sm100.make_smem_layout_b(qk, QK_TILE, U8, 1)
    p_layout = sm100.make_smem_layout_a(pv, PV_TILE, FP8, GROUPS_PER_CTA)
    # N=32 MMA descriptors are slices of the same SW128 atom used by K.
    v_layout = sm100.make_smem_layout_b(pv, V_TILE, U8, 1)
    k_stride, v_stride = k_layout.outer.stride, v_layout.outer.stride
    assert k_layout.inner == v_layout.inner
    assert v_stride[0] == (k_stride[0][1], k_stride[0][0])
    assert v_stride[1] == k_stride[2][0]
    assert v_stride[2] == GROUP * k_stride[0][0]
    assert cute.cosize(v_layout.outer) == k_stride[2][1]
    sq_layout = blockscaled.make_smem_layout_sfa(qk, QK_TILE, GROUP, 1)
    sk_layout = blockscaled.make_smem_layout_sfb(qk, QK_TILE, GROUP, 1)
    sp_layout = blockscaled.make_smem_layout_sfa(pv, PV_TILE, GROUP, 1)
    sv_layout = blockscaled.make_smem_layout_sfb(pv, PV_TILE, GROUP, 1)
    tma = cpasync.CopyBulkTensorTileG2SOp(cta)
    q_atom, q = cute.nvgpu.make_tiled_tma_atom_A(tma, q, q_layout, QK_TILE, qk)
    k_atom, k = cute.nvgpu.make_tiled_tma_atom_B(tma, k, k_layout, QK_TILE, qk, internal_type=U8)
    sk_atom, sk = cute.nvgpu.make_tiled_tma_atom_B(tma, sk, sk_layout, QK_TILE, qk, internal_type=cutlass.Int16)
    tx_bytes = TOKENS * (DIM // 2 + GROUPS)
    decode(
        qk, pv, q_atom, q, q_layout, k_atom, k, k_layout, sk_atom, sk, sk_layout,
        v_layout, p_layout, sq_layout, sp_layout, sv_layout,
        out, seq // TOKENS, tx_bytes,
    ).launch(grid=(GROUPS // GROUPS_PER_CTA, batch, 1), block=(THREADS, 1, 1), stream=stream)


def build(case, inputs, output_dir):
    if (
        case["operation"] != "attention" or case.get("kv_layout") != "shared_latent"
        or (case["H_q"], case["H_kv"], case["S_q"], case["D_qk"], case["D_v"]) != (HEADS, 1, 1, DIM, DIM)
        or (case["q_dtype"], case["kv_dtype"]) != ("fp8", "mxfp4")
        or case["causal"] or case["S_kv"] <= 0 or case["S_kv"] % TOKENS
    ):
        raise ValueError("MLA decode v1 requires the A3 shared-latent layout and full 128-token tiles")

    q, kv = inputs.q_native, inputs.k_native
    sk = tiled_scales(inputs.k_scales.reshape(-1, GROUPS))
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
        value_panel=GROUPS_PER_CTA * GROUP, qk_repeats=GROUPS // GROUPS_PER_CTA,
        threads=THREADS, tmem_columns=TMEM_COLUMNS, numerator_storage="tmem",
        reuses_k_tile_for_v=True,
    )
    return launch
