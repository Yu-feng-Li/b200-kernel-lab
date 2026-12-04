"""Common TMA, TMEM, MMA and FP8 packing primitives."""

import cutlass
import cutlass.cute as cute
from cutlass._mlir.dialects import llvm
from cutlass.cute.nvgpu import cpasync, tcgen05
from cutlass.cutlass_dsl import dsl_user_op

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
def load_k_stage(atom, smem, gmem, tile, batch, slot, barrier):
    dst, src = cpasync.tma_partition(
        atom, 0, cute.make_layout(1),
        cute.group_modes(smem, 0, 3), cute.group_modes(gmem, 0, 3),
    )
    dst, src = cute.filter_zeros(dst), cute.filter_zeros(src)
    cute.copy(atom, src[None, tile, 0, batch], dst[None, slot], tma_bar_ptr=barrier)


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


@dsl_user_op
def tmem_thread_fence(before, *, loc=None, ip=None):
    # Pair the TMEM proxy with a cross-warp mbarrier handoff.
    side = "before" if before else "after"
    llvm.inline_asm(
        None, [], f"tcgen05.fence::{side}_thread_sync;", "",
        has_side_effects=True, loc=loc, ip=ip,
    )


@cute.jit
def mma_commit(barrier):
    with cute.arch.elect_one():
        tcgen05.commit(barrier)
