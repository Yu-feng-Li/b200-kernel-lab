"""Native E2M1 × E2M1 GEMM with MXFP4 or NVFP4 block scaling."""

from shlex import quote

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass.cute.nvgpu import tcgen05
from cutlass.cute.runtime import make_ptr
import cutlass.utils as utils
import torch

from kernels.gemm._blackwell import Sm100BlockScaledPersistentDenseGemmKernel


@cute.jit
def dispatch(
    a: cute.Pointer,
    b: cute.Pointer,
    sa: cute.Pointer,
    sb: cute.Pointer,
    c: cute.Pointer,
    counters: cute.Pointer,
    final: cute.Pointer,
    stream: cuda.CUstream,
    impl: cutlass.Constexpr,
    shape: cutlass.Constexpr,
    clusters: cutlass.Constexpr,
):
    impl(
        a,
        b,
        sa,
        sb,
        c,
        (
            tcgen05.OperandMajorMode.K,
            tcgen05.OperandMajorMode.K,
            utils.LayoutEnum.COL_MAJOR if impl.swap_ab else utils.LayoutEnum.ROW_MAJOR,
        ),
        (*shape, 1),
        clusters,
        stream, counters=counters, final=final,
    )


def compile_gemm(
    case, inputs, output_dir, tile=(128, 128), cluster=(1, 1), *,
    partials=None, early_acc_release=False, mainloop_k_instructions=4,
    swizzle_size=1, raster_along_m=True,
    load_cache_policy=(None, None, None, None), ab_stage_limit=0, dynamic_schedule=False,
    swap_ab=False, one_tile=False, direct_store=False, fused_splits=1, keep_binary=True, short_pipeline=False, trim_k_tail=False, panel_scales=False,
    resident=False, full_epilogue=False, store_cache=None, pdl=False,
    k_unroll=1, writeback_n=0, pipelined_store=False, late_wait=False,
):
    sf_type = cutlass.Float8E4M3FN if inputs.dtype == "nvfp4" else cutlass.Float8E8M0FNU
    shape = (inputs.m_storage, case["N"], inputs.k_storage)
    physical_shape = shape
    if swap_ab:
        shape = (shape[1], shape[0], shape[2])
    if fused_splits > 1:
        if partials is not None or cluster != (1, 1) or not one_tile:
            raise ValueError("Fused reduction requires one independent CTA per partition")
        partials = torch.empty((fused_splits, case["M"], case["N"]), device=inputs.a.device, dtype=torch.float32)
    if one_tile and (dynamic_schedule or cluster != (1, 1)):
        raise ValueError("Direct block indexing requires an unswizzled single-CTA cluster")
    split_k = 1 if partials is None else partials.shape[0]
    impl = Sm100BlockScaledPersistentDenseGemmKernel(
        inputs.scale_vector, tile, cluster, split_k,
        split_output_m=0 if partials is None else partials.shape[1],
        early_acc_release=early_acc_release,
        mainloop_k_instructions=mainloop_k_instructions,
        swizzle_size=swizzle_size, raster_along_m=raster_along_m,
        load_cache_policy=load_cache_policy, ab_stage_limit=ab_stage_limit, dynamic_schedule=dynamic_schedule,
    )
    if pdl and split_k != 1:
        raise ValueError("PDL requires an unsplit reduction with TMA-ordered operand loads")
    if late_wait and (not pdl or not one_tile):
        raise ValueError("Late dependency wait requires one output tile per PDL CTA")
    if writeback_n and (writeback_n not in (16, 32, 64, 128) or tile[1] % writeback_n or full_epilogue):
        raise ValueError("Writeback width must partition the MMA output")
    if pipelined_store and direct_store:
        raise ValueError("Pipelined output needs staged TMA writeback")
    if k_unroll < 1:
        raise ValueError("K unroll must be positive")
    impl.late_wait = late_wait
    impl.pipelined_store = pipelined_store
    impl.writeback_n = writeback_n
    impl.k_unroll = k_unroll
    impl.pdl = pdl
    impl.store_cache = store_cache
    if short_pipeline and (not one_tile or tile[1] > 128 or fused_splits > 1):
        raise ValueError("Short pipeline requires a single tile and one output bank")
    if trim_k_tail and (split_k != 1 or inputs.k_storage != case["K"]):
        raise ValueError("Tail MMA trimming requires a compact unsplit K dimension")
    mma_k = 64
    tail_k = case["K"] % (mma_k * mainloop_k_instructions)
    impl.tail_kblocks = (tail_k + mma_k - 1) // mma_k if trim_k_tail else 0
    impl.short_pipeline = short_pipeline
    # Keep the narrow output tensor map at least one complete 8-row panel.
    # native_out owns the padded rows; only the logical view is returned.
    impl.output_rows = case["M"] if partials is not None else (case["M"] + 7) // 8 * 8
    if resident and (not short_pipeline or not one_tile or split_k != 1):
        raise ValueError("Resident stages require one output tile with no reuse")
    k_tile = 64 * mainloop_k_instructions
    impl.resident_stages = (shape[2] + k_tile - 1) // k_tile if resident else 0
    impl.full_epilogue = full_epilogue
    impl.panel_scales = panel_scales
    if panel_scales and (swap_ab or tile[1] != 32 or not one_tile):
        raise ValueError("Weight scale panels require a 32-column CTA")
    if tile[1] < 64 and not panel_scales and (not swap_ab or case["M"] > tile[1]):
        raise ValueError("Sub-64 scale selection requires one right-hand tile")
    impl.swap_ab, impl.one_tile = swap_ab, one_tile
    impl.direct_store, impl.fused = direct_store, fused_splits > 1
    if not impl.is_valid_mma_tiler_and_cluster_shape(tile, cluster):
        raise ValueError(f"Invalid MMA tile {tile} or cluster {cluster}")
    destination = inputs.native_out if partials is None else partials
    output = inputs.out if partials is None else partials

    def operands_for(x, dest):
        data = (x.b, x.a, x.sb, x.sa) if swap_ab else (x.a, x.b, x.sa, x.sb)
        if panel_scales:
            # Each group of 32 static weight rows gets an aligned SFB operand.
            blocks, k_groups = x.sb.shape[:2]
            panels = x.sb.permute(0, 3, 1, 2, 4).reshape(blocks * 4, k_groups, 32, 1, 4)
            sb = panels.expand(-1, -1, -1, 4, -1).contiguous()
            data = (x.a, x.b, x.sa, sb)
        counts = x.native_out
        if fused_splits > 1:
            tiles = ((shape[0] + tile[0] - 1) // tile[0]) * ((shape[1] + tile[1] - 1) // tile[1])
            counts = torch.zeros(tiles, dtype=torch.int32, device=x.a.device)
        return (*data, dest, counts, x.native_out)

    operands = operands_for(inputs, destination)
    types = (
        cutlass.Float4E2M1FN,
        cutlass.Float4E2M1FN,
        sf_type,
        sf_type,
        cutlass.BFloat16 if partials is None else cutlass.Float32,
        cutlass.Int32, cutlass.BFloat16,
    )
    if any(t.data_ptr() % 16 for t in operands) or shape[2] % 32:
        raise ValueError("Packed FP4 TMA requires 16-byte alignment")
    args = [
        make_ptr(dtype, tensor.data_ptr(), cute.AddressSpace.gmem, assumed_align=16)
        for dtype, tensor in zip(types, operands)
    ]

    def stream():
        return cuda.CUstream(torch.cuda.current_stream().cuda_stream)

    output_dir.mkdir(parents=True, exist_ok=True)
    compiled = cute.compile(
        dispatch,
        *args,
        stream(),
        impl,
        shape,
        utils.HardwareInfo().get_max_active_clusters(cluster[0] * cluster[1]),
        options=f"--keep-ptx --keep-cubin --dump-dir {quote(str(output_dir))}" if keep_binary else "",
    )

    def bind(runtime_args, tensors, result):
        def launch():
            _ = tensors
            compiled(*runtime_args, stream())
            return result

        return launch

    launch = bind(args, operands, inputs.out if fused_splits > 1 else output)

    def with_inputs(other, workspace=None):
        other = other.compact_k(case["K"]) if inputs.k_storage == case["K"] else other
        if partials is not None and workspace is None:
            workspace = torch.empty_like(partials)
        dest = other.native_out if workspace is None else workspace
        tensors = operands_for(other, dest)
        pointers = [
            make_ptr(dtype, tensor.data_ptr(), cute.AddressSpace.gmem, assumed_align=16)
            for dtype, tensor in zip(types, tensors)
        ]
        return bind(pointers, tensors, other.out if workspace is None or fused_splits > 1 else workspace)

    launch.with_inputs = with_inputs
    launch.layout = dict(
        logical_shape=[case[k] for k in ("M", "N", "K")], physical_shape=list(physical_shape),
        backend="CuTe", dtype=inputs.dtype, split_k=split_k, swap_ab=swap_ab,
        scheduler="block_idx" if one_tile else "clc" if dynamic_schedule else "static_persistent",
        pdl=pdl, late_wait=late_wait, k_unroll=k_unroll,
        writeback_n=writeback_n, pipelined_store=pipelined_store, store_cache=store_cache, resident_stages=impl.resident_stages, full_epilogue=full_epilogue,
        epilogue="direct" if direct_store else "tma_store", fused_reduction=fused_splits > 1,
        m_storage=inputs.m_storage,
        k_storage=inputs.k_storage,
        input_policy="prepacked" if inputs.k_storage != case["K"] else "compact",
        weight_scale_policy="prepacked_32row_panel" if panel_scales else "standard",
        weight_scale_bytes=operands[2 if swap_ab else 3].nbytes,
        tile=list(tile),
        cluster=list(cluster),
        ab_stages=impl.num_ab_stage,
        acc_stages=impl.num_acc_stage,
        c_stages=impl.num_c_stage,
        tmem_cols_used=impl.tmem_cols_used,
        early_acc_release=early_acc_release,
        k_tile=impl.mma_tiler[2], short_pipeline=short_pipeline, tail_kblocks=impl.tail_kblocks,
        output_map_rows=impl.output_rows if swap_ab else shape[0],
        allocated_tmem_cols=impl.num_tmem_alloc_cols, tma_cache_policy=list(load_cache_policy),
        swizzle_size=swizzle_size,
        raster_along_m=raster_along_m,
        multicast={"A": impl.num_mcast_ctas_a, "B": impl.num_mcast_ctas_b,
                   "SFA": impl.num_mcast_ctas_a, "SFB": impl.num_mcast_ctas_sfb},
    )
    if dynamic_schedule:
        launch.layout["scheduler"] = "clc"
    return launch
