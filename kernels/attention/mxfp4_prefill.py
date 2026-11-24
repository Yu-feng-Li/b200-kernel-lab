"""Causal grouped-query prefill with native SM100 MXFP4 QK and PV."""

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
from kernels.common import iket
from kernels.common.inputs import tiled_scales


TILE = 128
GROUP = 32
# The four consecutive TMEM reader warps start at a warp-group boundary.
TMA_WARP = 4
MMA_WARP = 5
THREADS = (MMA_WARP + 1) * 32
QK_SCALE_LOG2 = 1.4426950408889634 / TILE**0.5
FP4 = cutlass.Float4E2M1FN
SF = cutlass.Float8E8M0FNU
FP32 = cutlass.Float32
BF16 = cutlass.BFloat16
U8 = cutlass.Uint8
U32 = cutlass.Uint32
MMA_TILE = (TILE, TILE, TILE)


@dsl_user_op
def fp4_scale(maximum, *, loc=None, ip=None):
    """UE8M0 ceil power of two for max/6 and its exact reciprocal."""
    bounded = cute.arch.fmax(maximum * FP32(1.0 / 6.0), FP32(2.0**-120))
    raw = U32(llvm.bitcast(U32.mlir_type, bounded.ir_value(), loc=loc, ip=ip))
    exponent = (raw + U32(0x007FFFFF)) >> U32(23)
    inverse = (U32(254) - exponent) << U32(23)
    return exponent.to(U8), FP32(llvm.bitcast(FP32.mlir_type, inverse.ir_value(), loc=loc, ip=ip))


@dsl_user_op
def pack_e2m1(a, b, c, d, e, f, g, h, *, loc=None, ip=None):
    return U32(llvm.inline_asm(
        U32.mlir_type, [x.ir_value() for x in (a, b, c, d, e, f, g, h)],
        """{
            .reg .b8 p0, p1, p2, p3;
            cvt.rn.satfinite.e2m1x2.f32 p0, $2, $1;
            cvt.rn.satfinite.e2m1x2.f32 p1, $4, $3;
            cvt.rn.satfinite.e2m1x2.f32 p2, $6, $5;
            cvt.rn.satfinite.e2m1x2.f32 p3, $8, $7;
            mov.b32 $0, {p0, p1, p2, p3};
        }""",
        "=r,f,f,f,f,f,f,f,f", has_side_effects=False, loc=loc, ip=ip,
    ))


@cute.jit
def multiply(mma, acc, a, b, sa, sb, tmem_sa, tmem_sb):
    mma = cute.make_tiled_mma(mma.op)
    copy_scales(sa[None, None, None, 0], tmem_sa)
    copy_scales(sb[None, None, None, 0], tmem_sb)
    for step in cutlass.range_constexpr(TILE // 64):
        mma.set(tcgen05.Field.ACCUMULATE, step != 0)
        mma.set(tcgen05.Field.SFA, tmem_sa[None, None, step].iterator)
        mma.set(tcgen05.Field.SFB, tmem_sb[None, None, step].iterator)
        cute.gemm(mma, acc, a[None, None, step, 0], b[None, None, step, 0], acc)


@cute.jit
def mask_logit(value, causal_edge, column, row, score_scale: cutlass.Constexpr = QK_SCALE_LOG2):
    logit = value * FP32(score_scale)
    if causal_edge and column > row:
        logit = FP32(float("-inf"))
    return logit


@cute.jit
def streamed_probabilities(
    reg, coords, packed, p_scale, maximum, denominator, causal_edge,
    score_scale: cutlass.Constexpr = QK_SCALE_LOG2,
):
    # Compute four independent maxima before converting any probabilities.
    maxima = cute.make_rmem_tensor((TILE // GROUP,), FP32)
    row, _ = coords[0]
    next_max = maximum
    for group in cutlass.range_constexpr(TILE // GROUP):
        group_max = FP32(float("-inf"))
        for i in cutlass.range_constexpr(GROUP):
            pos = group * GROUP + i
            _, column = coords[pos]
            logit = mask_logit(reg[pos], causal_edge, column, row, score_scale)
            reg[pos] = logit
            group_max = cute.arch.fmax(group_max, logit)
        maxima[group] = group_max
        next_max = cute.arch.fmax(next_max, group_max)
    rescale = cute.math.exp2(maximum - next_max, fastmath=True)
    denominator *= rescale
    for group in cutlass.range_constexpr(TILE // GROUP):
        # exp2 is monotonic. The maximum probability therefore only needs one exp2.
        group_max = cute.math.exp2(maxima[group] - next_max, fastmath=True)
        scale, inverse_scale = fp4_scale(group_max)
        p_scale[row, group] = scale
        group_sum = FP32(0)
        for word in cutlass.range_constexpr(GROUP // 8):
            start = group * GROUP + 8 * word
            p0 = cute.math.exp2(reg[start] - next_max, fastmath=True)
            p1 = cute.math.exp2(reg[start + 1] - next_max, fastmath=True)
            p2 = cute.math.exp2(reg[start + 2] - next_max, fastmath=True)
            p3 = cute.math.exp2(reg[start + 3] - next_max, fastmath=True)
            p4 = cute.math.exp2(reg[start + 4] - next_max, fastmath=True)
            p5 = cute.math.exp2(reg[start + 5] - next_max, fastmath=True)
            p6 = cute.math.exp2(reg[start + 6] - next_max, fastmath=True)
            p7 = cute.math.exp2(reg[start + 7] - next_max, fastmath=True)
            group_sum += ((p0 + p1) + (p2 + p3)) + ((p4 + p5) + (p6 + p7))
            packed[row, start // 8] = pack_e2m1(
                p0 * inverse_scale, p1 * inverse_scale, p2 * inverse_scale, p3 * inverse_scale,
                p4 * inverse_scale, p5 * inverse_scale, p6 * inverse_scale, p7 * inverse_scale,
            )
        denominator += group_sum
    return next_max, denominator, rescale


@cute.jit
def update_numerator_vector(reg, coords, numerator, out, rescale, inv_sum, key_block, q_block, q_head):
    copy4 = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), FP32, num_bits_per_copy=128)
    previous = cute.make_rmem_tensor((4,), FP32)
    for group in cutlass.range_constexpr(TILE // 4):
        position = group * 4
        row, first_channel = coords[position]
        cell = numerator[None, row, first_channel // 4]
        if key_block != 0:
            cute.copy(copy4, cell, previous)
            lower = cute.arch.fma_packed_f32x2(
                (previous[0], previous[1]), (rescale, rescale), (reg[position], reg[position + 1]),
            )
            upper = cute.arch.fma_packed_f32x2(
                (previous[2], previous[3]), (rescale, rescale), (reg[position + 2], reg[position + 3]),
            )
            previous[0], previous[1] = lower
            previous[2], previous[3] = upper
        else:
            for i in cutlass.range_constexpr(4):
                previous[i] = reg[position + i]
        if key_block == q_block:
            for i in cutlass.range_constexpr(4):
                out[q_block * TILE + row, first_channel + i, q_head] = (previous[i] * inv_sum).to(BF16)
        else:
            cute.copy(copy4, previous, cell)


@cute.kernel
def forward(
    mma: cute.TiledMma, q_atom: cute.CopyAtom, q: cute.Tensor,
    k_atom: cute.CopyAtom, k: cute.Tensor, v_atom: cute.CopyAtom, v: cute.Tensor,
    sq_atom: cute.CopyAtom, sq: cute.Tensor, sk_atom: cute.CopyAtom, sk: cute.Tensor,
    sv_atom: cute.CopyAtom, sv: cute.Tensor,
    a_layout: cute.ComposedLayout, b_layout: cute.ComposedLayout,
    sa_layout: cute.Layout, sb_layout: cute.Layout,
    out: cute.Tensor, head_ratio: cutlass.Constexpr, tx_bytes: cutlass.Constexpr,
    streamed: cutlass.Constexpr, vector_o: cutlass.Constexpr,
):
    @cute.struct
    class Shared:
        inputs: cute.struct.MemRange[cutlass.Int64, 2]
        qk: cute.struct.MemRange[cutlass.Int64, 2]
        pv: cute.struct.MemRange[cutlass.Int64, 2]
        tmem: cutlass.Int32

    tid, _, _ = cute.arch.thread_idx()
    q_block, q_head, _ = cute.arch.block_idx()
    kv_head = q_head // head_ratio
    warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
    smem = utils.SmemAllocator()
    sync = smem.allocate(Shared)
    s_q = smem.allocate_tensor(FP4, a_layout.outer, 128, swizzle=a_layout.inner)
    s_k = smem.allocate_tensor(FP4, b_layout.outer, 128, swizzle=b_layout.inner)
    s_v = smem.allocate_tensor(FP4, b_layout.outer, 128, swizzle=b_layout.inner)
    s_p = smem.allocate_tensor(FP4, a_layout.outer, 128, swizzle=a_layout.inner)
    s_sq = smem.allocate_tensor(SF, sa_layout, 128)
    s_sk = smem.allocate_tensor(SF, sb_layout, 128)
    s_sv = smem.allocate_tensor(SF, sb_layout, 128)
    s_sp = smem.allocate_tensor(SF, sa_layout, 128)
    # Running O numerator remains on chip between key tiles.
    if cutlass.const_expr(vector_o):
        # Give each row four contiguous channels for a 16-byte shared transaction.
        o_layout = cute.make_layout((4, TILE, TILE // 4), stride=(1, 4, 4 * TILE))
    else:
        o_layout = cute.make_layout((TILE, TILE))
    numerator = smem.allocate_tensor(FP32, o_layout, 16)
    packed = cute.make_tensor(
        cute.recast_ptr(s_p.iterator, swizzle_=a_layout.inner, dtype=U32),
        cute.make_layout((TILE, TILE // 8), stride=(TILE // 8, 1)),
    )
    p_scale = cute.make_tensor(
        cute.recast_ptr(s_sp.iterator, dtype=U8),
        cute.make_layout(((32, 4), 4), stride=((16, 4), 1)),
    )
    one = pipeline.CooperativeGroup(pipeline.Agent.Thread)
    epilogue = pipeline.CooperativeGroup(pipeline.Agent.Thread, TILE)
    load = pipeline.PipelineTmaUmma.create(
        barrier_storage=sync.inputs.data_ptr(), num_stages=1,
        producer_group=one, consumer_group=one, tx_count=tx_bytes,
    )
    qk = pipeline.PipelineUmmaAsync.create(
        barrier_storage=sync.qk.data_ptr(), num_stages=1,
        producer_group=one, consumer_group=epilogue,
    )
    pv = pipeline.PipelineUmmaAsync.create(
        barrier_storage=sync.pv.data_ptr(), num_stages=1,
        producer_group=one, consumer_group=epilogue,
    )
    allocator = utils.TmemAllocator(
        sync.tmem.ptr,
        barrier_for_retrieve=pipeline.NamedBarrier(barrier_id=1, num_threads=THREADS),
    )
    allocator.allocate(256)
    allocator.wait_for_alloc()
    ptr = allocator.retrieve_ptr(FP32)
    acc = cute.make_tensor(ptr, mma.make_fragment_C(mma.partition_shape_C((TILE, TILE))).layout)
    allocator.relinquish_alloc_permit()

    thr = mma.get_slice(0)
    a_scale_layout = blockscaled.make_tmem_layout_sfa(
        mma, MMA_TILE, GROUP, cute.slice_(sa_layout, (None, None, None, 0)),
    )
    b_scale_layout = blockscaled.make_tmem_layout_sfb(
        mma, MMA_TILE, GROUP, cute.slice_(sb_layout, (None, None, None, 0)),
    )
    scale_ptr = ptr + tcgen05.find_tmem_tensor_col_offset(acc)
    tsa = cute.make_tensor(cute.recast_ptr(scale_ptr, dtype=SF), a_scale_layout)
    scale_ptr += tcgen05.find_tmem_tensor_col_offset(tsa)
    tsb = cute.make_tensor(cute.recast_ptr(scale_ptr, dtype=SF), b_scale_layout)
    frag_q, frag_p = mma.make_fragment_A(s_q), mma.make_fragment_A(s_p)
    frag_k, frag_v = mma.make_fragment_B(s_k), mma.make_fragment_B(s_v)

    qt, kt, vt = (cute.local_tile(t, (TILE, TILE), (None, None, None)) for t in (q, k, v))
    sqt, skt, svt = (cute.local_tile(t, (TILE, TILE), (None, None, None)) for t in (sq, sk, sv))
    maximum = FP32(float("-inf"))
    denominator = FP32(0)
    rescale = FP32(0)

    # Causal blocks after q_block are wholly masked and issue no TMA or MMA.
    for key_block in range(q_block + 1):
        zero = cutlass.Int32(0)
        phase = key_block & 1
        writer = pipeline.PipelineState(1, key_block, zero, phase ^ 1)
        reader = pipeline.PipelineState(1, key_block, zero, phase)
        if warp == TMA_WARP:
            load.producer_acquire(writer)
            barrier = load.producer_get_barrier(writer)
            iket.range_push("tma_issue_qkv")
            issue_load(q_atom, s_q, thr.partition_A(qt), q_block, q_head, barrier)
            issue_load(sq_atom, s_sq, thr.partition_A(sqt), q_block, q_head, barrier)
            issue_load(k_atom, s_k, thr.partition_B(kt), key_block, kv_head, barrier)
            issue_load(sk_atom, s_sk, thr.partition_B(skt), key_block, kv_head, barrier)
            issue_load(v_atom, s_v, thr.partition_B(vt), key_block, kv_head, barrier)
            issue_load(sv_atom, s_sv, thr.partition_B(svt), key_block, kv_head, barrier)
            iket.range_pop()
        if warp == MMA_WARP:
            iket.range_push("wait_inputs")
            load.consumer_wait(reader)
            iket.range_pop()
            qk.producer_acquire(writer)
            iket.range_push("qk_mma")
            multiply(mma, acc, frag_q, frag_k, s_sq, s_sk, tsa, tsb)
            qk.producer_commit(writer)
            load.consumer_release(reader)
            iket.range_pop()
        if warp < TMA_WARP:
            iket.range_push("wait_qk")
            qk.consumer_wait(reader)
            iket.range_pop()
            iket.range_push("softmax_quantize_p")
            atom = cute.make_copy_atom(tcgen05.Ld32x32bOp(tcgen05.Repetition.x128), FP32)
            tiled_load = tcgen05.make_tmem_copy(atom, acc)
            thread = tiled_load.get_slice(tid)
            coords = thread.partition_D(thr.partition_C(cute.make_identity_tensor((TILE, TILE))))
            reg = cute.make_rmem_tensor(coords.shape, FP32)
            cute.copy(tiled_load, thread.partition_S(acc), reg)
            if cutlass.const_expr(streamed):
                maximum, denominator, rescale = streamed_probabilities(
                    reg, coords, packed, p_scale, maximum, denominator, key_block == q_block,
                )
            else:
                row, _ = coords[0]
                next_max = maximum
                for i in cutlass.range_constexpr(TILE):
                    _, column = coords[i]
                    logit = mask_logit(reg[i], key_block == q_block, column, row)
                    reg[i] = logit
                    next_max = cute.arch.fmax(next_max, logit)
                rescale = cute.math.exp2(maximum - next_max, fastmath=True)
                denominator *= rescale
                maximum = next_max
                for block in cutlass.range_constexpr(TILE // GROUP):
                    group_max = FP32(0)
                    group_sum = FP32(0)
                    for i in cutlass.range_constexpr(GROUP):
                        pos = block * GROUP + i
                        p = cute.math.exp2(reg[pos] - maximum, fastmath=True)
                        reg[pos] = p
                        group_max = cute.arch.fmax(group_max, p)
                        group_sum += p
                    denominator += group_sum
                    scale, inverse_scale = fp4_scale(group_max)
                    p_scale[row, block] = scale
                    for word in cutlass.range_constexpr(GROUP // 8):
                        start = block * GROUP + 8 * word
                        packed[row, start // 8] = pack_e2m1(
                            reg[start] * inverse_scale, reg[start + 1] * inverse_scale,
                            reg[start + 2] * inverse_scale, reg[start + 3] * inverse_scale,
                            reg[start + 4] * inverse_scale, reg[start + 5] * inverse_scale,
                            reg[start + 6] * inverse_scale, reg[start + 7] * inverse_scale,
                        )
            cute.arch.fence_proxy("async.shared", space="cta")
            qk.consumer_release(reader)
            iket.range_pop()
        cute.arch.barrier()

        if warp == MMA_WARP:
            pv.producer_acquire(writer)
            iket.range_push("pv_mma")
            multiply(mma, acc, frag_p, frag_v, s_sp, s_sv, tsa, tsb)
            pv.producer_commit(writer)
            iket.range_pop()
        if warp < TMA_WARP:
            iket.range_push("wait_pv")
            pv.consumer_wait(reader)
            iket.range_pop()
            iket.range_push("rescale_store")
            atom = cute.make_copy_atom(tcgen05.Ld32x32bOp(tcgen05.Repetition.x128), FP32)
            tiled_load = tcgen05.make_tmem_copy(atom, acc)
            thread = tiled_load.get_slice(tid)
            coords = thread.partition_D(thr.partition_C(cute.make_identity_tensor((TILE, TILE))))
            reg = cute.make_rmem_tensor(coords.shape, FP32)
            cute.copy(tiled_load, thread.partition_S(acc), reg)
            inv_sum = cute.arch.rcp_approx(denominator)
            if cutlass.const_expr(vector_o):
                update_numerator_vector(
                    reg, coords, numerator, out, rescale, inv_sum, key_block, q_block, q_head,
                )
            else:
                for i in cutlass.range_constexpr(TILE):
                    row, channel = coords[i]
                    value = reg[i]
                    if key_block != 0:
                        value += rescale * numerator[row, channel]
                    if key_block == q_block:
                        out[q_block * TILE + row, channel, q_head] = (value * inv_sum).to(BF16)
                    else:
                        numerator[row, channel] = value
            pv.consumer_release(reader)
            iket.range_pop()
        cute.arch.barrier()
    allocator.free(ptr)


@cute.jit
def dispatch(
    q_ptr: cute.Pointer, k_ptr: cute.Pointer, v_ptr: cute.Pointer,
    sq_ptr: cute.Pointer, sk_ptr: cute.Pointer, sv_ptr: cute.Pointer, o_ptr: cute.Pointer,
    batches: cutlass.Constexpr, heads: cutlass.Constexpr, kv_heads: cutlass.Constexpr,
    seq: cutlass.Constexpr, streamed: cutlass.Constexpr, vector_o: cutlass.Constexpr,
    stream: cuda.CUstream,
):
    q_shape, kv_shape = (seq, TILE, batches * heads), (seq, TILE, batches * kv_heads)
    steps = (TILE, 1, seq * TILE)
    q, k, v = (
        cute.make_tensor(ptr, cute.make_layout(shape, stride=steps))
        for ptr, shape in ((q_ptr, q_shape), (k_ptr, kv_shape), (v_ptr, kv_shape))
    )
    sq, sk, sv = (
        cute.make_tensor(ptr, blockscaled.tile_atom_to_shape_SF(shape, GROUP))
        for ptr, shape in ((sq_ptr, q_shape), (sk_ptr, kv_shape), (sv_ptr, kv_shape))
    )
    out = cute.make_tensor(o_ptr, cute.make_layout(q_shape, stride=(1, seq, seq * TILE)))
    group = tcgen05.CtaGroup.ONE
    mma = cute.make_tiled_mma(tcgen05.MmaMXF4Op((TILE, TILE, 64), group, tcgen05.OperandSource.SMEM))
    a_layout = sm100.make_smem_layout_a(mma, MMA_TILE, FP4, 1)
    b_layout = sm100.make_smem_layout_b(mma, MMA_TILE, FP4, 1)
    sa_layout = blockscaled.make_smem_layout_sfa(mma, MMA_TILE, GROUP, 1)
    sb_layout = blockscaled.make_smem_layout_sfb(mma, MMA_TILE, GROUP, 1)
    tma = cpasync.CopyBulkTensorTileG2SOp(group)
    q_atom, q = cute.nvgpu.make_tiled_tma_atom_A(tma, q, a_layout, MMA_TILE, mma)
    k_atom, k = cute.nvgpu.make_tiled_tma_atom_B(tma, k, b_layout, MMA_TILE, mma)
    v_atom, v = cute.nvgpu.make_tiled_tma_atom_B(tma, v, b_layout, MMA_TILE, mma)
    sq_atom, sq = cute.nvgpu.make_tiled_tma_atom_A(tma, sq, sa_layout, MMA_TILE, mma, internal_type=cutlass.Int16)
    sk_atom, sk = cute.nvgpu.make_tiled_tma_atom_B(tma, sk, sb_layout, MMA_TILE, mma, internal_type=cutlass.Int16)
    sv_atom, sv = cute.nvgpu.make_tiled_tma_atom_B(tma, sv, sb_layout, MMA_TILE, mma, internal_type=cutlass.Int16)
    tx_bytes = 3 * TILE * (TILE // 2 + TILE // GROUP)
    forward(
        mma, q_atom, q, k_atom, k, v_atom, v, sq_atom, sq, sk_atom, sk, sv_atom, sv,
        a_layout, b_layout, sa_layout, sb_layout, out, heads // kv_heads, tx_bytes,
        streamed, vector_o,
    ).launch(grid=(seq // TILE, batches * heads, 1), block=(THREADS, 1, 1), stream=stream)


def compile_prefill(case, x, output_dir, kernel, *specialization, head_dim=TILE):
    b, hq, hk, seq = (case[key] for key in ("B", "H_q", "H_kv", "S_q"))
    if (
        case["operation"] != "attention" or not case["causal"] or
        (case["D_qk"], case["D_v"]) != (head_dim, head_dim) or case["S_kv"] != seq or
        seq % TILE or hq % hk or case.get("v_scale_axis") != "token" or
        (case["q_dtype"], case["kv_dtype"]) != ("mxfp4", "mxfp4")
    ):
        raise ValueError(f"MXFP4 prefill 需要 D={head_dim} 的因果布局和按 token 缩放的 V")

    def block_v(t, columns):
        return t.reshape(b * hk, head_dim, seq // TILE, columns).transpose(1, 2).contiguous()

    v = block_v(x.v_native, TILE // 2)
    sq = tiled_scales(x.q_scales.reshape(-1, head_dim // GROUP))
    sk = tiled_scales(x.k_scales.reshape(-1, head_dim // GROUP))
    sv = tiled_scales(block_v(x.v_scales, TILE // GROUP).reshape(-1, TILE // GROUP))
    out = torch.empty((b, hq, head_dim, seq), device=x.q.device, dtype=torch.bfloat16).transpose(-1, -2)
    tensors = (x.q_native, x.k_native, v, sq, sk, sv, out)
    args = tuple(
        make_ptr(dtype, t.data_ptr(), cute.AddressSpace.gmem, assumed_align=16)
        for dtype, t in zip((FP4, FP4, FP4, SF, SF, SF, BF16), tensors)
    )

    def stream():
        return cuda.CUstream(torch.cuda.current_stream().cuda_stream)

    output_dir.mkdir(parents=True, exist_ok=True)
    compiled = cute.compile(
        kernel, *args, b, hq, hk, seq, *specialization, stream(),
        options=f"--keep-ptx --keep-cubin --dump-dir {quote(str(output_dir))}",
    )

    def launch():
        _ = tensors
        compiled(*args, stream())
        return out

    launch.dtype = "mxfp4_qkvp"
    launch.validation = dict(atol=0.5, rtol=0.12, relative_l2=0.14)
    return launch


def build(case, x, output_dir, *, streamed=False, vector_o=False):
    launch = compile_prefill(case, x, output_dir, dispatch, streamed, vector_o)
    launch.layout = dict(
        tile=[TILE, TILE], threads=THREADS, v_scale_axis="token",
        p_quantization="streamed" if streamed else "buffered",
        numerator_store_bits=128 if vector_o else 32,
    )
    return launch
