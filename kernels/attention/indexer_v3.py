"""SM100 Indexer with CTA-local query reuse and pipelined packed K tiles."""

from functools import partial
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

from kernels.attention.indexer_v1 import copy_scales, issue_load
from kernels.attention.indexer_v2 import FP4, FP8, FP32, HEAD_DIM, HEADS, SCALE_VECTOR, SF, TILE
from kernels.attention.indexer_v2 import build as build_v2
from kernels.common import iket
from kernels.common.inputs import tiled_scales


TOKENS = TILE[0]
LOAD_WARP = TOKENS // 32
MMA_WARP = LOAD_WARP + 1
THREADS = (MMA_WARP + 1) * 32
ACC_STAGES = 2
TMEM_COLUMNS = 128


@cute.jit
def load_k_stage(atom, smem, gmem, tile, batch, slot, barrier):
    dst, src = cpasync.tma_partition(
        atom, 0, cute.make_layout(1),
        cute.group_modes(smem, 0, 3), cute.group_modes(gmem, 0, 3),
    )
    dst, src = cute.filter_zeros(dst), cute.filter_zeros(src)
    cute.copy(atom, src[None, tile, 0, batch], dst[None, slot], tma_bar_ptr=barrier)


@cute.kernel
def index_tiles(
    mma: cute.TiledMma,
    k_atom: cute.CopyAtom, k: cute.Tensor, k_smem: cute.ComposedLayout,
    q_atom: cute.CopyAtom, q: cute.Tensor, q_smem: cute.ComposedLayout,
    sk_atom: cute.CopyAtom, sk: cute.Tensor, sk_smem: cute.Layout,
    sq_smem: cute.Layout, weights: cute.Tensor, scores: cute.Tensor,
    k_bytes: cutlass.Constexpr, q_bytes: cutlass.Constexpr,
    tiles_per_cta: cutlass.Constexpr, k_stages: cutlass.Constexpr,
):
    @cute.struct
    class Shared:
        query_ready: cutlass.Int64
        key: cute.struct.MemRange[cutlass.Int64, 2 * k_stages]
        acc: cute.struct.MemRange[cutlass.Int64, 2 * ACC_STAGES]
        tmem: cutlass.Int32

    tid, _, _ = cute.arch.thread_idx()
    block, batch, _ = cute.arch.block_idx()
    warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
    first_tile = block * tiles_per_cta
    smem = utils.SmemAllocator()
    sync = smem.allocate(Shared)
    skey = smem.allocate_tensor(cutlass.Uint8, k_smem.outer, 128, swizzle=k_smem.inner)
    squery = smem.allocate_tensor(FP8, q_smem.outer, 128, swizzle=q_smem.inner)
    skey_scale = smem.allocate_tensor(SF, sk_smem, 128)
    squery_scale = smem.allocate_tensor(SF, sq_smem, 128)

    q_ready = sync.query_ready.ptr
    if warp == LOAD_WARP:
        with cute.arch.elect_one():
            cute.arch.mbarrier_init(q_ready, 1)
    cute.arch.mbarrier_init_fence()
    agent = pipeline.CooperativeGroup(pipeline.Agent.Thread)
    epilogue = pipeline.CooperativeGroup(pipeline.Agent.Thread, TOKENS)
    k_producer, k_consumer = pipeline.PipelineTmaUmma.create(
        barrier_storage=sync.key.data_ptr(), num_stages=k_stages,
        producer_group=agent, consumer_group=agent, tx_count=k_bytes,
    ).make_participants()
    acc_producer, acc_consumer = pipeline.PipelineUmmaAsync.create(
        barrier_storage=sync.acc.data_ptr(), num_stages=ACC_STAGES,
        producer_group=agent, consumer_group=epilogue,
    ).make_participants()
    allocator = utils.TmemAllocator(
        sync.tmem.ptr, barrier_for_retrieve=pipeline.NamedBarrier(barrier_id=1, num_threads=THREADS),
    )
    allocator.allocate(TMEM_COLUMNS)
    allocator.wait_for_alloc()
    ptr = allocator.retrieve_ptr(FP32)
    allocator.relinquish_alloc_permit()
    thr_mma = mma.get_slice(0)
    acc_layout = mma.make_fragment_C(mma.partition_shape_C(TILE[:2])).layout

    if warp == LOAD_WARP:
        kt = cute.local_tile(k, (TOKENS, HEAD_DIM), (None, None, None))
        qt = cute.local_tile(q, (HEADS, HEAD_DIM), (None, None, None))
        skt = cute.local_tile(sk, (TOKENS, HEAD_DIM), (None, None, None))
        gkey, gscale = thr_mma.partition_A(kt), thr_mma.partition_A(skt)
        iket.range_push("tma_query")
        with cute.arch.elect_one():
            cute.arch.mbarrier_arrive_and_expect_tx(q_ready, q_bytes)
        issue_load(q_atom, squery, thr_mma.partition_B(qt), 0, batch, q_ready)
        iket.range_pop()
        for tile in cutlass.range(tiles_per_cta, unroll=1):
            iket.range_push("wait_k_slot")
            empty = k_producer.acquire_and_advance()
            iket.range_pop()
            slot = tile % k_stages
            iket.range_push("tma_issue")
            load_k_stage(k_atom, skey, gkey, first_tile + tile, batch, slot, empty.barrier)
            load_k_stage(sk_atom, skey_scale, gscale, first_tile + tile, batch, slot, empty.barrier)
            iket.range_pop()
    elif warp == MMA_WARP:
        frag_k, frag_q = mma.make_fragment_A(skey), mma.make_fragment_B(squery)
        sk_layout = blockscaled.make_tmem_layout_sfa(
            mma, TILE, SCALE_VECTOR, cute.slice_(sk_smem, (None, None, None, 0)),
        )
        sq_layout = blockscaled.make_tmem_layout_sfb(
            mma, TILE, SCALE_VECTOR, cute.slice_(sq_smem, (None, None, None, 0)),
        )
        sk_ptr = ptr + ACC_STAGES * HEADS
        sk_tmem = cute.make_tensor(cute.recast_ptr(sk_ptr, dtype=SF), sk_layout)
        sq_ptr = sk_ptr + tcgen05.find_tmem_tensor_col_offset(sk_tmem)
        sq_tmem = cute.make_tensor(cute.recast_ptr(sq_ptr, dtype=SF), sq_layout)

        unit_scales = cute.make_tensor(
            cute.recast_ptr(squery_scale.iterator, dtype=cutlass.Uint32), cute.make_layout(128),
        )
        for i in cutlass.range_constexpr(4):
            unit_scales[tid % 32 + 32 * i] = cutlass.Uint32(0x7F7F7F7F)
        cute.arch.fence_proxy("async.shared", space="cta")
        cute.arch.sync_warp()
        copy_scales(squery_scale[None, None, None, 0], sq_tmem)
        iket.range_push("wait_query")
        cute.arch.mbarrier_wait(q_ready, 0)
        iket.range_pop()
        for tile in cutlass.range(tiles_per_cta, unroll=1):
            iket.range_push("wait_inputs")
            full = k_consumer.wait_and_advance()
            iket.range_pop()
            iket.range_push("wait_acc_slot")
            empty = acc_producer.acquire_and_advance()
            iket.range_pop()
            slot = tile % k_stages
            mma_acc = cute.make_tensor(ptr + (tile % ACC_STAGES) * HEADS, acc_layout)
            iket.range_push("mma_issue")
            copy_scales(skey_scale[None, None, None, slot], sk_tmem)
            for group in cutlass.range_constexpr(HEAD_DIM // SCALE_VECTOR):
                mma.set(tcgen05.Field.ACCUMULATE, group > 0)
                mma.set(tcgen05.Field.SFA, sk_tmem[None, None, group].iterator)
                mma.set(tcgen05.Field.SFB, sq_tmem[None, None, group].iterator)
                cute.gemm(mma, mma_acc, frag_k[None, None, group, slot], frag_q[None, None, group, 0], mma_acc)
            full.release()
            empty.commit()
            iket.range_pop()
    else:
        base_acc = cute.make_tensor(ptr, acc_layout)
        load_atom = cute.make_copy_atom(tcgen05.Ld32x32bOp(tcgen05.Repetition.x32), FP32)
        tiled_load = tcgen05.make_tmem_copy(load_atom, base_acc)
        load = tiled_load.get_slice(tid)
        coords = load.partition_D(thr_mma.partition_C(cute.make_identity_tensor(TILE[:2])))
        reg = cute.make_rmem_tensor(coords.shape, FP32)
        head_weights = cute.make_rmem_tensor(coords.shape, FP32)
        for i in cutlass.range_constexpr(HEADS):
            _, head = coords[i]
            head_weights[i] = weights[head, batch].to(FP32)

        token, _ = coords[0]
        for tile in cutlass.range(tiles_per_cta, unroll=1):
            iket.range_push("wait_acc_ready")
            done = acc_consumer.wait_and_advance()
            iket.range_pop()
            epi_acc = cute.make_tensor(ptr + (tile % ACC_STAGES) * HEADS, acc_layout)
            iket.range_push("weighted_relu_store")
            cute.copy(tiled_load, load.partition_S(epi_acc), reg)
            cute.arch.fence_view_async_tmem_load()
            done.release()
            lo, hi = FP32(0), FP32(0)
            for i in cutlass.range_constexpr(0, HEADS, 2):
                lo, hi = cute.arch.fma_packed_f32x2(
                    (cute.arch.fmax(reg[i], FP32(0)), cute.arch.fmax(reg[i + 1], FP32(0))),
                    (head_weights[i], head_weights[i + 1]), (lo, hi),
                )
            scores[(first_tile + tile) * TOKENS + token, batch] = lo + hi
            iket.range_pop()
    cute.arch.barrier()
    allocator.free(ptr)


@cute.jit
def dispatch(
    k_ptr: cute.Pointer, q_ptr: cute.Pointer, sk_ptr: cute.Pointer,
    weights: cute.Pointer, out: cute.Pointer, batch: cutlass.Constexpr,
    tokens: cutlass.Constexpr, tiles_per_cta: cutlass.Constexpr,
    k_stages: cutlass.Constexpr, stream: cuda.CUstream,
):
    k = cute.make_tensor(k_ptr, cute.make_layout((tokens, HEAD_DIM, batch), stride=(HEAD_DIM, 1, tokens * HEAD_DIM)))
    q = cute.make_tensor(q_ptr, cute.make_layout((HEADS, HEAD_DIM, batch), stride=(HEAD_DIM, 1, HEADS * HEAD_DIM)))
    sk = cute.make_tensor(sk_ptr, blockscaled.tile_atom_to_shape_SF(k.shape, SCALE_VECTOR))
    weights_tensor = cute.make_tensor(weights, cute.make_layout((HEADS, batch)))
    scores = cute.make_tensor(out, cute.make_layout((tokens, batch)))
    group = tcgen05.CtaGroup.ONE
    major = tcgen05.OperandMajorMode.K
    mma = cute.make_tiled_mma(tcgen05.MmaMXF8F6F4Op(
        FP4, FP8, (TOKENS, HEADS, SCALE_VECTOR), group,
        tcgen05.OperandSource.SMEM, major, major,
    ))
    k_smem = sm100.make_smem_layout_a(mma, TILE, cutlass.Uint8, k_stages)
    q_smem = sm100.make_smem_layout_b(mma, TILE, FP8, 1)
    sk_smem = blockscaled.make_smem_layout_sfa(mma, TILE, SCALE_VECTOR, k_stages)
    sq_smem = blockscaled.make_smem_layout_sfb(mma, TILE, SCALE_VECTOR, 1)
    tma = cpasync.CopyBulkTensorTileG2SOp(group)
    k_atom, tma_k = cute.nvgpu.make_tiled_tma_atom_A(tma, k, k_smem, TILE, mma, internal_type=cutlass.Uint8)
    q_atom, tma_q = cute.nvgpu.make_tiled_tma_atom_B(tma, q, q_smem, TILE, mma)
    sk_atom, tma_sk = cute.nvgpu.make_tiled_tma_atom_A(tma, sk, sk_smem, TILE, mma, internal_type=cutlass.Int16)
    k_bytes = (
        cute.size_in_bytes(FP4, cute.slice_(k_smem, (None, None, None, 0)))
        + cute.size_in_bytes(SF, cute.slice_(sk_smem, (None, None, None, 0)))
    )
    q_bytes = cute.size_in_bytes(FP8, cute.slice_(q_smem, (None, None, None, 0)))
    index_tiles(
        mma, k_atom, tma_k, k_smem, q_atom, tma_q, q_smem,
        sk_atom, tma_sk, sk_smem, sq_smem, weights_tensor, scores,
        k_bytes, q_bytes, tiles_per_cta, k_stages,
    ).launch(grid=(tokens // (TOKENS * tiles_per_cta), batch, 1), block=(THREADS, 1, 1), stream=stream)


def build(case, inputs, output_dir, *, tiles_per_cta=None, k_stages=None):
    if (
        case["operation"] != "index_scores" or case.get("score_reduction") != "weighted_relu"
        or (case["H_q"], case["H_kv"], case["S_q"], case["D_qk"]) != (HEADS, 1, 1, HEAD_DIM)
        or (case["q_dtype"], case["kv_dtype"]) != ("fp8", "mxfp4") or case["causal"]
    ):
        raise ValueError("Indexer v3 requires the A4 data layout")
    batch, tokens = case["B"], case["S_kv"]
    if tiles_per_cta is None:
        if tokens >= 65536 and tokens % (TOKENS * 8) == 0:
            tiles_per_cta = 8
        else:
            tiles_per_cta = 2 if tokens % (TOKENS * 2) == 0 else 1
    if k_stages is None:
        k_stages = 3 if tiles_per_cta == 8 else 2
    if tokens % (TOKENS * tiles_per_cta):
        raise ValueError("Indexer v3 requires complete K tile groups")
    k, q = inputs.k_native, inputs.q_native
    sk = tiled_scales(inputs.k_scales.reshape(-1, HEAD_DIM // SCALE_VECTOR))
    scores = torch.full((batch, 1, tokens), float("nan"), device=q.device, dtype=torch.float32)
    operands = (k, q, sk, inputs.weights, scores)
    args = tuple(make_ptr(dtype, t.data_ptr(), cute.AddressSpace.gmem, assumed_align=16)
                 for dtype, t in zip((FP4, FP8, SF, cutlass.BFloat16, FP32), operands))

    def stream():
        return cuda.CUstream(torch.cuda.current_stream().cuda_stream)

    output_dir.mkdir(parents=True, exist_ok=True)
    compiled = cute.compile(
        dispatch, *args, batch, tokens, tiles_per_cta, k_stages, stream(),
        options=f"--keep-ptx --keep-cubin --dump-dir {quote(str(output_dir))}",
    )

    def launch():
        _ = operands
        compiled(*args, stream())
        return scores

    launch.dtype = "fp8q_mxfp4k"
    launch.tiled_scales = sk
    launch.layout = dict(kv_tokens_per_cta=TOKENS * tiles_per_cta, mma_tile=TILE,
                         k_stages=k_stages, accumulator_stages=ACC_STAGES,
                         threads=THREADS, cta_count=batch * tokens // (TOKENS * tiles_per_cta))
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
    launch.layout = score.layout
    return launch


build.comparisons = (
    ("indexer_v2", build_v2),
    ("v3 · 1 tile", partial(build, tiles_per_cta=1)),
    ("v3 · 2 tiles", partial(build, tiles_per_cta=2)),
    ("v3 · 4 tiles", partial(build, tiles_per_cta=4)),
    ("v3 · 8 tiles / K2", partial(build, tiles_per_cta=8, k_stages=2)),
    ("v3 · 8 tiles / K3", partial(build, tiles_per_cta=8, k_stages=3)),
)
