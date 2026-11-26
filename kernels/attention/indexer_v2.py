"""SM100 Indexer with vector FP32 output reduction and reusable Top-K."""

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

from kernels.common import iket
from kernels.common.inputs import tiled_scales


TOKENS_PER_CTA = 128
HEADS = 32
HEAD_DIM = 128
TILE = (TOKENS_PER_CTA, HEADS, HEAD_DIM)
SCALE_VECTOR = 32
SF = cutlass.Float8E8M0FNU
FP4 = cutlass.Float4E2M1FN
FP8 = cutlass.Float8E4M3FN
FP32 = cutlass.Float32
TMEM_COLUMNS = 128


from kernels.attention.indexer_v1 import copy_scales, issue_load
from kernels.attention.indexer_v1 import build as build_v1


@cute.kernel
def index_tokens(
    mma: cute.TiledMma,
    k_atom: cute.CopyAtom, k: cute.Tensor, k_smem: cute.ComposedLayout,
    q_atom: cute.CopyAtom, q: cute.Tensor, q_smem: cute.ComposedLayout,
    sk_atom: cute.CopyAtom, sk: cute.Tensor, sk_smem: cute.Layout,
    sq_smem: cute.Layout,
    weights: cute.Tensor, scores: cute.Tensor, tx_bytes: cutlass.Constexpr,
):
    @cute.struct
    class Shared:
        inputs: cute.struct.MemRange[cutlass.Int64, 2]
        acc: cute.struct.MemRange[cutlass.Int64, 2]
        tmem: cutlass.Int32

    tid, _, _ = cute.arch.thread_idx()
    block, batch, _ = cute.arch.block_idx()
    warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
    smem = utils.SmemAllocator()
    sync = smem.allocate(Shared)
    skey = smem.allocate_tensor(cutlass.Uint8, k_smem.outer, 128, swizzle=k_smem.inner)
    squery = smem.allocate_tensor(FP8, q_smem.outer, 128, swizzle=q_smem.inner)
    skey_scale = smem.allocate_tensor(SF, sk_smem, 128)
    squery_scale = smem.allocate_tensor(SF, sq_smem, 128)
    lane = pipeline.CooperativeGroup(pipeline.Agent.Thread)
    cta = pipeline.CooperativeGroup(pipeline.Agent.Thread, TOKENS_PER_CTA)
    producer, consumer = pipeline.PipelineTmaUmma.create(
        barrier_storage=sync.inputs.data_ptr(), num_stages=1,
        producer_group=lane, consumer_group=lane, tx_count=tx_bytes,
    ).make_participants()
    mma_producer, epi_consumer = pipeline.PipelineUmmaAsync.create(
        barrier_storage=sync.acc.data_ptr(), num_stages=1,
        producer_group=lane, consumer_group=cta,
    ).make_participants()
    allocator = utils.TmemAllocator(
        sync.tmem.ptr, barrier_for_retrieve=pipeline.NamedBarrier(
            barrier_id=1, num_threads=TOKENS_PER_CTA,
        ),
    )

    thr_mma = mma.get_slice(0)
    frag_k = mma.make_fragment_A(skey)
    frag_q = mma.make_fragment_B(squery)
    fa = mma.make_fragment_C(mma.partition_shape_C(TILE[:2]))
    allocator.allocate(TMEM_COLUMNS)
    allocator.wait_for_alloc()
    ptr = allocator.retrieve_ptr(FP32)
    acc = cute.make_tensor(ptr, fa.layout)
    allocator.relinquish_alloc_permit()

    # Each thread owns one token and 32 accumulator registers, one per head.
    # The TMEM source view also describes the hardware's 32 datapath lanes.
    load_atom = cute.make_copy_atom(tcgen05.Ld32x32bOp(tcgen05.Repetition.x32), FP32)
    tiled_load = tcgen05.make_tmem_copy(load_atom, acc)
    load_thread = tiled_load.get_slice(tid)
    src = load_thread.partition_S(acc)
    coords = load_thread.partition_D(thr_mma.partition_C(cute.make_identity_tensor(TILE[:2])))
    reg = cute.make_rmem_tensor(coords.shape, FP32)

    if warp == 0:
        empty = mma_producer.acquire_and_advance()
        stage = producer.acquire_and_advance()
        kt = cute.local_tile(k, (TOKENS_PER_CTA, HEAD_DIM), (None, None, None))
        qt = cute.local_tile(q, (HEADS, HEAD_DIM), (None, None, None))
        skt = cute.local_tile(sk, (TOKENS_PER_CTA, HEAD_DIM), (None, None, None))
        iket.range_push("tma_issue")
        issue_load(k_atom, skey, thr_mma.partition_A(kt), block, batch, stage.barrier)
        issue_load(q_atom, squery, thr_mma.partition_B(qt), 0, batch, stage.barrier)
        issue_load(sk_atom, skey_scale, thr_mma.partition_A(skt), block, batch, stage.barrier)
        iket.range_pop()

        # E4M3 Q needs only unit UE8M0 scales. Fill the 512-byte MMA scale
        # atom while the packed K and Q are in flight.
        lane_id = tid % 32
        unit_scales = cute.make_tensor(
            cute.recast_ptr(squery_scale.iterator, dtype=cutlass.Uint32),
            cute.make_layout(128),
        )
        for i in cutlass.range_constexpr(4):
            unit_scales[lane_id + 32 * i] = cutlass.Uint32(0x7F7F7F7F)
        cute.arch.fence_proxy("async.shared", space="cta")
        cute.arch.sync_warp()

        iket.range_push("wait_inputs")
        full = consumer.wait_and_advance()
        iket.range_pop()
        sk_layout = blockscaled.make_tmem_layout_sfa(mma, TILE, SCALE_VECTOR, cute.slice_(sk_smem, (None, None, None, 0)))
        sq_layout = blockscaled.make_tmem_layout_sfb(mma, TILE, SCALE_VECTOR, cute.slice_(sq_smem, (None, None, None, 0)))
        sk_ptr = ptr + tcgen05.find_tmem_tensor_col_offset(acc)
        sk_tmem = cute.make_tensor(cute.recast_ptr(sk_ptr, dtype=SF), sk_layout)
        sq_ptr = sk_ptr + tcgen05.find_tmem_tensor_col_offset(sk_tmem)
        sq_tmem = cute.make_tensor(cute.recast_ptr(sq_ptr, dtype=SF), sq_layout)
        iket.range_push("scale_to_tmem")
        copy_scales(skey_scale[None, None, None, 0], sk_tmem)
        copy_scales(squery_scale[None, None, None, 0], sq_tmem)
        iket.range_pop()

        iket.range_push("mma_issue")
        for k_blk in cutlass.range_constexpr(HEAD_DIM // SCALE_VECTOR):
            mma.set(tcgen05.Field.ACCUMULATE, k_blk > 0)
            mma.set(tcgen05.Field.SFA, sk_tmem[None, None, k_blk].iterator)
            mma.set(tcgen05.Field.SFB, sq_tmem[None, None, k_blk].iterator)
            cute.gemm(mma, acc, frag_k[None, None, k_blk, 0], frag_q[None, None, k_blk, 0], acc)
        full.release()
        empty.commit()
        iket.range_pop()

    iket.range_push("wait_acc_ready")
    done = epi_consumer.wait_and_advance()
    iket.range_pop()
    iket.range_push("weighted_relu_store")
    cute.copy(tiled_load, src, reg)
    lo, hi = FP32(0), FP32(0)
    for i in cutlass.range_constexpr(0, HEADS, 2):
        _, h0 = coords[i]
        _, h1 = coords[i + 1]
        lo, hi = cute.arch.fma_packed_f32x2(
            (cute.arch.fmax(reg[i], FP32(0)), cute.arch.fmax(reg[i + 1], FP32(0))),
            (weights[h0, batch].to(FP32), weights[h1, batch].to(FP32)),
            (lo, hi),
        )
    token, _ = coords[0]
    scores[block * TOKENS_PER_CTA + token, batch] = lo + hi
    iket.range_pop()
    done.release()
    cute.arch.barrier()
    allocator.free(ptr)


@cute.jit
def dispatch(
    k_ptr: cute.Pointer, q_ptr: cute.Pointer, sk_ptr: cute.Pointer,
    weights: cute.Pointer, out: cute.Pointer, batch: cutlass.Constexpr,
    tokens: cutlass.Constexpr, stream: cuda.CUstream,
):
    k = cute.make_tensor(k_ptr, cute.make_layout((tokens, HEAD_DIM, batch), stride=(HEAD_DIM, 1, tokens * HEAD_DIM)))
    q = cute.make_tensor(q_ptr, cute.make_layout((HEADS, HEAD_DIM, batch), stride=(HEAD_DIM, 1, HEADS * HEAD_DIM)))
    sk = cute.make_tensor(sk_ptr, blockscaled.tile_atom_to_shape_SF(k.shape, SCALE_VECTOR))
    weights_tensor = cute.make_tensor(weights, cute.make_layout((HEADS, batch)))
    scores = cute.make_tensor(out, cute.make_layout((tokens, batch)))

    group = tcgen05.CtaGroup.ONE
    major = tcgen05.OperandMajorMode.K
    mma = cute.make_tiled_mma(tcgen05.MmaMXF8F6F4Op(
        FP4, FP8, (TOKENS_PER_CTA, HEADS, SCALE_VECTOR), group,
        tcgen05.OperandSource.SMEM, major, major,
    ))
    k_smem = sm100.make_smem_layout_a(mma, TILE, cutlass.Uint8, 1)
    q_smem = sm100.make_smem_layout_b(mma, TILE, FP8, 1)
    sk_smem = blockscaled.make_smem_layout_sfa(mma, TILE, SCALE_VECTOR, 1)
    sq_smem = blockscaled.make_smem_layout_sfb(mma, TILE, SCALE_VECTOR, 1)
    tma = cpasync.CopyBulkTensorTileG2SOp(group)
    k_atom, tma_k = cute.nvgpu.make_tiled_tma_atom_A(tma, k, k_smem, TILE, mma, internal_type=cutlass.Uint8)
    q_atom, tma_q = cute.nvgpu.make_tiled_tma_atom_B(tma, q, q_smem, TILE, mma)
    sk_atom, tma_sk = cute.nvgpu.make_tiled_tma_atom_A(tma, sk, sk_smem, TILE, mma, internal_type=cutlass.Int16)
    tx_bytes = (
        cute.size_in_bytes(FP4, cute.slice_(k_smem, (None, None, None, 0)))
        + cute.size_in_bytes(FP8, cute.slice_(q_smem, (None, None, None, 0)))
        + cute.size_in_bytes(SF, cute.slice_(sk_smem, (None, None, None, 0)))
    )
    index_tokens(
        mma, k_atom, tma_k, k_smem, q_atom, tma_q, q_smem,
        sk_atom, tma_sk, sk_smem, sq_smem,
        weights_tensor, scores, tx_bytes,
    ).launch(grid=(tokens // TOKENS_PER_CTA, batch, 1), block=(TOKENS_PER_CTA, 1, 1), stream=stream)


def build(case, inputs, output_dir):
    if (
        case["operation"] != "index_scores" or case.get("score_reduction") != "weighted_relu"
        or (case["H_q"], case["H_kv"], case["S_q"], case["D_qk"]) != (HEADS, 1, 1, HEAD_DIM)
        or (case["q_dtype"], case["kv_dtype"]) != ("fp8", "mxfp4")
        or case["causal"] or case["S_kv"] % TOKENS_PER_CTA
    ):
        raise ValueError("Indexer v2 requires the A4 data layout")
    batch, tokens = case["B"], case["S_kv"]
    k = inputs.k_native
    q = inputs.q_native
    sk = tiled_scales(inputs.k_scales.reshape(-1, HEAD_DIM // SCALE_VECTOR))
    weights = inputs.weights
    scores = torch.full((batch, 1, tokens), float("nan"), device=q.device, dtype=torch.float32)
    operands = (k, q, sk, weights, scores)
    types = (FP4, FP8, SF, cutlass.BFloat16, FP32)
    args = tuple(make_ptr(dtype, t.data_ptr(), cute.AddressSpace.gmem, assumed_align=16)
                 for dtype, t in zip(types, operands))

    def stream():
        return cuda.CUstream(torch.cuda.current_stream().cuda_stream)

    output_dir.mkdir(parents=True, exist_ok=True)
    compiled = cute.compile(
        dispatch, *args, batch, tokens, stream(),
        options=f"--keep-ptx --keep-cubin --dump-dir {quote(str(output_dir))}",
    )

    def launch():
        # Keep scale storage alive for the compiled TMA descriptors.
        _ = operands
        compiled(*args, stream())
        return scores

    launch.dtype = "fp8q_mxfp4k"
    launch.tiled_scales = sk
    launch.layout = dict(kv_tokens_per_cta=TOKENS_PER_CTA, cta_count=batch * tokens // TOKENS_PER_CTA)
    return launch


def build_topk(case, inputs, output_dir, k=512):
    score = build(case, inputs, output_dir)
    shape = (case["B"], 1, k)
    values = torch.empty(shape, device=inputs.q_native.device, dtype=torch.float32)
    indices = torch.empty(shape, device=values.device, dtype=torch.int64)

    def launch():
        torch.topk(score(), k, dim=-1, sorted=True, out=(values, indices))
        return values, indices

    launch.tiled_scales = score.tiled_scales
    return launch


build.comparisons = (("indexer_v1", build_v1),)
