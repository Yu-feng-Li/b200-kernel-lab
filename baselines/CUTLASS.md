# CUTLASS Blackwell FP4 baselines

The C ABI wrapper in `cutlass_mxfp4.cu` instantiates NVIDIA CUTLASS at commit
[db1c288993354c88e551c40c19a8fb93a774a241](https://github.com/NVIDIA/cutlass/tree/db1c288993354c88e551c40c19a8fb93a774a241)
under its [BSD-3-Clause license](https://github.com/NVIDIA/cutlass/blob/db1c288993354c88e551c40c19a8fb93a774a241/LICENSE.txt).
Its collective setup follows [example 72a](https://github.com/NVIDIA/cutlass/blob/db1c288993354c88e551c40c19a8fb93a774a241/examples/72_blackwell_narrow_precision_gemm/72a_blackwell_nvfp4_bf16_gemm.cu)
with MXFP4 operands (E2M1 and UE8M0), BF16 output and a choice of decode and
prefill configurations. Both use the benchmark's CUDA stream and shared inputs.

The grouped wrapper in `cutlass_grouped.cu` follows
[example 75](https://github.com/NVIDIA/cutlass/blob/db1c288993354c88e551c40c19a8fb93a774a241/examples/75_blackwell_grouped_gemm/75_blackwell_grouped_gemm_block_scaled.cu)
at the same revision. It uses SM100 pointer-array scheduling with one
128×128×256 tile configuration, per-expert logical shapes, FP32 accumulation
and contiguous BF16 output. Host metadata, device pointer arrays and workspace
are prepared once before timing. This is a fixed configuration without a tile search.
