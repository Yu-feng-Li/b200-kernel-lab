"""SM100 true-M64 E4M3 shared-latent MLA decode with dual stacked 256-col PV panels.

Uses 16-row tcgen05 TMEM load/store atoms to eliminate 2x Q-row duplication,
stacks both 256-column PV panels across the lower/upper 16-lane TMEM datapaths
so one CTA shares QK, Softmax, and KV loads across all 512 latent dimensions,
and overlaps two dedicated correction warp groups with Split-KV=2 (128 CTAs).
"""

from shlex import quote

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
import cutlass.utils as utils
import cutlass.utils.blackwell_helpers as sm100
import torch
from cutlass.cute.nvgpu import cpasync, tcgen05
from cutlass.cute.runtime import make_ptr

from kernels.attention.common import (
    issue_load,
    mma_commit,
    tmem_thread_fence,
)
from kernels.attention.mla_layout import (
    BF16,
    DIM,
    FP8,
    FP32,
    GROUP,
    GROUPS,
    HEADS,
    LOG2_SCALE,
    TMEM_COLUMNS,
    U32,
)
from kernels.attention.mla_scores import (
    SCORE_STAGES,
    merge_head_tiles,
)
from kernels.attention.mla_fp8_tiles import dot_tile, issue_scores, maximum3, pack_probabilities
from kernels.attention.mla_reference import quantized_fp8_latent
from kernels.common import iket

ROWS = 64
MMA_WARP = 12
TMA_WARP = MMA_WARP + 1
THREADS = (TMA_WARP + 1) * 32


@cute.kernel
def decode(
    qk: cute.TiledMma, pv: cute.TiledMma,
    q_atom: cute.CopyAtom, q: cute.Tensor, q_layout: cute.ComposedLayout,
    k_atom: cute.CopyAtom, k: cute.Tensor, k_layout: cute.ComposedLayout,
    v_layout: cute.ComposedLayout, p_layout: cute.ComposedLayout,
    out: cute.Tensor, lse: cute.Tensor, key_tiles: cutlass.Constexpr,
    tokens: cutlass.Constexpr, kv_stages: cutlass.Constexpr, p_stages: cutlass.Constexpr,
    splits: cutlass.Constexpr, value_panel: cutlass.Constexpr, gain: cutlass.Constexpr,
    width: cutlass.Constexpr,
):
    qk_tile = (ROWS, tokens, DIM)
    pv_tile = (ROWS, value_panel, tokens)
    @cute.struct
    class Shared:
        corr_ready: cute.struct.MemRange[cutlass.Int64, 2]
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
    s_k = smem.allocate_tensor(FP8, k_layout.outer, 128, swizzle=k_layout.inner)
    s_p = smem.allocate_tensor(FP8, p_layout.outer, 128, swizzle=p_layout.inner)
    # Each value panel aliases its SW128 atoms of the latent tile.
    panel_stride = (value_panel // 128) * k_layout.outer.stride[2][1]
    s_v = cute.make_tensor(s_k.iterator + panel * panel_stride, v_layout.outer)

    s_v_hi = cute.make_tensor(s_k.iterator + panel_stride, v_layout.outer)
    q_full, o_full = sync.q_full.ptr, sync.o_full.ptr
    kv_full, kv_empty = sync.kv_full.data_ptr(), sync.kv_empty.data_ptr()
    score_full, p_full = sync.score_full.data_ptr(), sync.p_full.data_ptr()
    p_empty = sync.p_empty.data_ptr()
    score_empty = sync.score_empty.data_ptr()
    factors = smem.allocate_tensor(FP32, cute.make_layout((HEADS, 2)), 16)
    if warp == TMA_WARP:
        with cute.arch.elect_one():
            for st in cutlass.range_constexpr(2):
                cute.arch.mbarrier_init(sync.corr_ready.data_ptr() + st, HEADS)
            cute.arch.mbarrier_init(q_full, 1)
            cute.arch.mbarrier_init(o_full, 1)
            for stage in cutlass.range_constexpr(kv_stages):
                cute.arch.mbarrier_init(kv_full + stage, 1)
                cute.arch.mbarrier_init(kv_empty + stage, 1)
            for stage in cutlass.range_constexpr(SCORE_STAGES):
                cute.arch.mbarrier_init(score_full + stage, 1)
                cute.arch.mbarrier_init(score_empty + stage, 128)
            for stage in cutlass.range_constexpr(p_stages):
                cute.arch.mbarrier_init(p_full + stage, 384)
                cute.arch.mbarrier_init(p_empty + stage, 1)
    cute.arch.mbarrier_init_fence()
    cute.arch.barrier()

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
    # M64 occupies the low 16 datapaths of each 32-row bank. Place the second
    # PV panel at the same columns in the high 16 datapaths.
    numerator_hi = cute.make_tensor(numerator.iterator + (16 << 16), out_layout)
    qk_thread, pv_thread = qk.get_slice(0), pv.get_slice(0)
    if warp == TMA_WARP:
        qt = qk_thread.partition_A(cute.local_tile(q, (ROWS, DIM), (None, None, None)))
        kt = qk_thread.partition_B(cute.local_tile(k, (tokens, DIM), (None, None, None)))
        key_dst, key_src = cpasync.tma_partition(
            k_atom, 0, cute.make_layout(1),
            cute.group_modes(s_k, 0, 3), cute.group_modes(kt, 0, 3),
        )
        key_dst, key_src = cute.filter_zeros(key_dst), cute.filter_zeros(key_src)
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
                cute.arch.mbarrier_arrive_and_expect_tx(bar, tokens * DIM)
            cute.copy(k_atom, key_src[None, index, 0, batch], key_dst[None, slot], tma_bar_ptr=bar)
            iket.range_pop()
    elif warp == MMA_WARP:
        fq, fk = qk.make_fragment_A(s_q), qk.make_fragment_B(s_k)
        fp, fv = pv.make_fragment_A(s_p), pv.make_fragment_B(s_v)
        fv_hi = pv.make_fragment_B(s_v_hi)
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
            dot_tile(pv, numerator_hi, fp, fv_hi, p_slot, kv_slot, key != 0, tokens // GROUP)
            mma_commit(o_full)
            mma_commit(kv_empty + kv_slot)
            mma_commit(p_empty + p_slot)
            iket.range_pop()
    elif warp >= 4:
        # Two warpgroups correct disjoint halves of the 512-channel output.
        load_atom = cute.make_copy_atom(tcgen05.Ld16x32bx2Op(tcgen05.Repetition(width // 2)), FP32)
        update_atom = cute.make_copy_atom(tcgen05.St16x32bx2Op(tcgen05.Repetition(width // 2)), FP32)
        stripe_mma = cute.make_tiled_mma(tcgen05.MmaFP8Op(FP8, FP32, (ROWS, width, GROUP),
            tcgen05.CtaGroup.ONE, tcgen05.OperandSource.SMEM, tcgen05.OperandMajorMode.K, tcgen05.OperandMajorMode.MN))
        stripe_layout = stripe_mma.make_fragment_C(stripe_mma.partition_shape_C((ROWS, width))).layout
        stripe = cute.make_tensor(numerator.iterator, stripe_layout)
        out_load = tcgen05.make_tmem_copy(load_atom, stripe).get_slice(tid % 128)
        out_update = tcgen05.make_tmem_copy(update_atom, stripe).get_slice(tid % 128)
        out_coords = out_load.partition_D(stripe_mma.get_slice(0).partition_C(cute.make_identity_tensor((ROWS, width))))
        accum = cute.make_rmem_tensor(out_coords.shape, FP32)
        row, _ = out_coords[0]
        for key in range(key_tiles):
            iket.range_push("wait_factor")
            cute.arch.mbarrier_wait(sync.corr_ready.data_ptr() + key % 2, (key // 2) & 1)
            factor = factors[row, key % 2]
            iket.range_pop()
            if key != 0:
                correct = cute.arch.vote_any_sync(factor != FP32(1))
                if correct:
                    iket.range_push("wait_pv")
                    cute.arch.mbarrier_wait(o_full, (key - 1) & 1)
                    tmem_thread_fence(False)
                    iket.range_pop()
                    iket.range_push("correct_o")
                    for local_group in cutlass.range_constexpr(value_panel // width):
                        group = local_group + ((warp - 4) // 4) * (value_panel // width)
                        part = cute.make_tensor(numerator.iterator + (group % (value_panel // width)) * width + (group // (value_panel // width)) * (16 << 16), stripe_layout)
                        cute.copy(out_load, out_load.partition_S(part), accum)
                        for i in cutlass.range_constexpr(0, width // 2, 2):
                            low, high = cute.arch.mul_packed_f32x2((accum[i], accum[i + 1]), (factor, factor))
                            accum[i], accum[i + 1] = low, high
                        cute.copy(out_update, accum, out_update.partition_D(part))
                    cute.arch.fence_view_async_tmem_store()
                    iket.range_pop()
            tmem_thread_fence(True)
            cute.arch.mbarrier_arrive(p_full + key % p_stages)
    else:
        load_atom = cute.make_copy_atom(tcgen05.Ld16x32bx2Op(tcgen05.Repetition(width // 2)), FP32)
        score_atom = cute.make_copy_atom(tcgen05.Ld16x32bx2Op(tcgen05.Repetition(tokens // 2)), FP32)
        score_load = tcgen05.make_tmem_copy(score_atom, scores).get_slice(tid)
        stripe_mma = cute.make_tiled_mma(tcgen05.MmaFP8Op(FP8, FP32, (ROWS, width, GROUP),
            tcgen05.CtaGroup.ONE, tcgen05.OperandSource.SMEM, tcgen05.OperandMajorMode.K, tcgen05.OperandMajorMode.MN))
        stripe_layout = stripe_mma.make_fragment_C(stripe_mma.partition_shape_C((ROWS, width))).layout
        stripe = cute.make_tensor(numerator.iterator, stripe_layout)
        out_load = tcgen05.make_tmem_copy(load_atom, stripe).get_slice(tid)
        score_coords = score_load.partition_D(qk_thread.partition_C(cute.make_identity_tensor(qk_tile[:2])))
        out_coords = out_load.partition_D(stripe_mma.get_slice(0).partition_C(cute.make_identity_tensor((ROWS, width))))
        logits = cute.make_rmem_tensor(score_coords.shape, FP32)
        accum = cute.make_rmem_tensor(out_coords.shape, FP32)
        physical_row, first_token = score_coords[0]
        maximum, denominator = FP32(float("-inf")), FP32(0)
        packed = cute.make_tensor(
            cute.recast_ptr(s_p.iterator, swizzle_=p_layout.inner, dtype=U32),
            cute.make_layout((4, 8, ROWS, p_stages), stride=(1, 4, 32, 32 * ROWS)),
        )
        for key in range(key_tiles):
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
            peak = maximum
            for i in cutlass.range_constexpr(0, tokens // 2, 2):
                peak = maximum3(peak, logits[i], logits[i + 1])
            peak = cute.arch.fmax(peak, cute.arch.shuffle_sync_bfly(peak, 16))
            if first_token == 0:
                factors[physical_row, key % 2] = cute.math.exp2((maximum - peak)*FP32(LOG2_SCALE), fastmath=True)
                cute.arch.mbarrier_arrive(sync.corr_ready.data_ptr() + key % 2)
            if key >= p_stages:
                cute.arch.mbarrier_wait(p_empty + p_slot, ((key // p_stages) & 1) ^ 1)
            maximum, denominator, factor = pack_probabilities(
                logits, maximum, denominator, packed, physical_row, p_slot,
                tokens // 2, gain, peak, first_token // 16,
            )
            cute.arch.fence_proxy("async.shared", space="cta")
            iket.range_pop()
            tmem_thread_fence(True)
            cute.arch.mbarrier_arrive(p_full + p_slot)
        if physical_row < HEADS:
            iket.range_push("wait_final_pv")
            cute.arch.mbarrier_wait(o_full, (key_tiles - 1) & 1)
            tmem_thread_fence(False)
            iket.range_pop()
            iket.range_push("final_store")
            denominator += cute.arch.shuffle_sync_bfly(denominator, 16)
            inv = cute.arch.rcp_approx(denominator * gain)
            output_type = FP32 if splits > 1 else BF16
            store = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), output_type, num_bits_per_copy=128)
            values = cute.make_rmem_tensor((8,), output_type)
            out_row, first_col = out_coords[0]
            for local_group in cutlass.range_constexpr(DIM // width):
                group = local_group
                part = cute.make_tensor(numerator.iterator + (group % (value_panel // width)) * width + (group // (value_panel // width)) * (16 << 16), stripe_layout)
                cute.copy(out_load, out_load.partition_S(part), accum)
                for word in cutlass.range_constexpr(width // 16):
                    for i in cutlass.range_constexpr(8):
                        values[i] = (accum[word * 8 + i] * inv).to(output_type)
                    col = panel * value_panel + group * width + first_col + word * 8
                    output_group = col // GROUP
                    cute.copy(store, values, out[None, (col % GROUP) // 8, output_group, out_row, split, batch])
            if cutlass.const_expr(splits > 1):
                if panel == 0 and first_col == 0:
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
    width: cutlass.Constexpr, stream: cuda.CUstream,
):
    qk_tile = (ROWS, tokens, DIM)
    pv_tile = (ROWS, value_panel, tokens)
    v_tile = (ROWS, value_panel, tokens)
    q = cute.make_tensor(q_ptr, cute.make_layout((ROWS, DIM, batch), stride=(DIM, 1, ROWS * DIM)))
    k = cute.make_tensor(kv_ptr, cute.make_layout((seq, DIM, batch), stride=(DIM, 1, seq * DIM)))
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
    # The N-major V descriptor aliases the same SW128 segments as K.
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
        width,
    ).launch(grid=(1, batch, splits), block=(THREADS, 1, 1), stream=stream)


def build(case, inputs, output_dir):
    """Build the B64 K4096 contiguous-latent specialization."""
    batch, seq = case["B"], case["S_kv"]
    tokens, stages, panel, splits, width, gain = 64, 4, 256, 2, 64, 128
    query, latent = inputs.q_native, inputs.k_native
    partial = torch.empty((batch, splits, HEADS, DIM), device=query.device, dtype=torch.float32)
    lse = torch.empty((batch, splits, HEADS), device=query.device, dtype=torch.float32)
    output = torch.empty_like(query, dtype=torch.bfloat16)

    def pointers(q, kv):
        return tuple(make_ptr(dtype, value.data_ptr(), cute.AddressSpace.gmem, assumed_align=16)
                     for dtype, value in zip((FP8, FP8, FP32, FP32), (q, kv, partial, lse)))

    def stream():
        return cuda.CUstream(torch.cuda.current_stream().cuda_stream)

    args = pointers(query, latent)
    output_dir.mkdir(parents=True, exist_ok=True)
    compiled = cute.compile(dispatch, *args, batch, seq, tokens, stages, 1, splits, panel, gain,
                            width, stream(), options=f"--keep-ptx --keep-cubin --dump-dir {quote(str(output_dir))}")
    grid = (DIM // 256, HEADS // 8, batch)
    merge_args = (splits, HEADS, DIM, 8, 256)
    merge = merge_head_tiles.warmup(partial, lse, output, *merge_args, grid=grid, num_warps=4)
    (output_dir / "merge_splits.ptx").write_text(merge.asm["ptx"])
    (output_dir / "merge_splits.cubin").write_bytes(merge.asm["cubin"])

    def launch():
        compiled(*args, stream())
        merge_head_tiles[grid](partial, lse, output, *merge_args, num_warps=4)
        return output

    def launch_into(q, kv, destination):
        compiled(*pointers(q, kv), stream())
        merge_head_tiles[grid](partial, lse, destination, *merge_args, num_warps=4)

    launch.independent_reference = (
        ("e4m3_latent", tokens, splits, gain),
        lambda: quantized_fp8_latent(inputs, tokens=tokens, splits=splits, gain=gain),
    )
    launch.launch_into = launch_into
    launch.dtype = "e4m3q_e4m3p_e4m3kv"
    launch.validation = dict(atol=0.02, rtol=0.04, relative_l2=0.02)
    launch.layout = dict(mma_rows=ROWS, kv_tokens_per_tile=tokens, kv_stages=stages, splits=splits,
                         value_panel=panel, panels_per_cta=2, threads=THREADS, correction_width=width,
                         probability_stages=1, tmem_columns=TMEM_COLUMNS)
    return launch
