# CUTLASS Blackwell MXFP4 baseline

The C ABI wrapper in `cutlass_mxfp4.cu` instantiates NVIDIA CUTLASS at commit
[db1c288993354c88e551c40c19a8fb93a774a241](https://github.com/NVIDIA/cutlass/tree/db1c288993354c88e551c40c19a8fb93a774a241)
under its [BSD-3-Clause license](https://github.com/NVIDIA/cutlass/blob/db1c288993354c88e551c40c19a8fb93a774a241/LICENSE.txt).
Its collective setup follows [example 72a](https://github.com/NVIDIA/cutlass/blob/db1c288993354c88e551c40c19a8fb93a774a241/examples/72_blackwell_narrow_precision_gemm/72a_blackwell_nvfp4_bf16_gemm.cu)
with MXFP4 operands (E2M1 and UE8M0), BF16 output and a choice of decode and
prefill configurations. Both use the benchmark's CUDA stream and shared inputs.
