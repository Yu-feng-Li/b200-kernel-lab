"""Common TMA, TMEM, MMA and FP8 packing primitives."""

import cutlass
import cutlass.cute as cute
from cutlass._mlir.dialects import llvm
from cutlass.cute.nvgpu import cpasync, tcgen05
from cutlass.cutlass_dsl import dsl_user_op

SF = cutlass.Float8E8M0FNU
U32 = cutlass.Uint32


@cute.jit
def issue_load(atom, smem, gmem, tile_id, batch, barrier):
    dst, src = cpasync.tma_partition(
        atom, 0, cute.make_layout(1),
        cute.group_modes(smem, 0, 3), cute.group_modes(gmem, 0, 3),
    )
    dst, src = cute.filter_zeros(dst), cute.filter_zeros(src)
    cute.copy(atom, src[None, tile_id, 0, batch], dst[None, 0], tma_bar_ptr=barrier)


@cute.jit
def copy_scales(smem, tmem):
    atom = cute.make_copy_atom(tcgen05.Cp4x32x128bOp(tcgen05.CtaGroup.ONE), SF)
    src, dst = cute.filter_zeros(smem), cute.filter_zeros(tmem)
    tiled = tcgen05.make_s2t_copy(atom, dst)
    thread = tiled.get_slice(0)
    desc = tcgen05.get_s2t_smem_desc_tensor(tiled, thread.partition_S(src))
    cute.copy(tiled, desc, thread.partition_D(dst))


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


@dsl_user_op
def tmem_thread_fence(before, *, loc=None, ip=None):
    # Pair the TMEM proxy with a cross-warp mbarrier handoff.
    side = "before" if before else "after"
    llvm.inline_asm(
        None, [], f"tcgen05.fence::{side}_thread_sync;", "",
        has_side_effects=True, loc=loc, ip=ip,
    )


@cute.jit
def load_stage(atom, smem, gmem, tile, head, stage, barrier):
    dst, src = cpasync.tma_partition(
        atom, 0, cute.make_layout(1),
        cute.group_modes(smem, 0, 3), cute.group_modes(gmem, 0, 3),
    )
    dst, src = cute.filter_zeros(dst), cute.filter_zeros(src)
    cute.copy(atom, src[None, tile, 0, head], dst[None, stage], tma_bar_ptr=barrier)


@cute.jit
def mma_commit(barrier):
    with cute.arch.elect_one():
        tcgen05.commit(barrier)


@cute.jit
def mma_tile(mma, dst, lhs, rhs, lhs_stage, rhs_stage, sf_a, sf_b, accumulate, steps: cutlass.Constexpr):
    mma = cute.make_tiled_mma(mma.op)
    for step in cutlass.range_constexpr(steps):
        mma.set(tcgen05.Field.ACCUMULATE, accumulate if step == 0 else True)
        mma.set(tcgen05.Field.SFA, sf_a[None, None, step].iterator)
        mma.set(tcgen05.Field.SFB, sf_b[None, None, step].iterator)
        cute.gemm(mma, dst, lhs[None, None, step, lhs_stage], rhs[None, None, step, rhs_stage], dst)
