20261202T233010Z_gemm_gemm_warm_prefill_e35c49e8 · 58.23 worker seconds · 2 scenarios

| Case | Selected custom | Valid custom / failed / skipped | Cold single µs | Cold slots µs | Paired graph µs | Original graph µs | MaxAbs custom / library |
|---|---|---:|---|---|---|---|---|
| G3_dsv41_moe_gate_up_prefill | tile256 cluster(2, 1) sw1 clcTrue swapFalse ANone | 17 / 0 / 0 | 38.912 / 38.848 / 99.8% | 38.568 / 38.480 / 99.8% | 37.885 / 37.035 / 97.8% | — / — / — | 2.000 / 2.000 |
| G4_dsv41_q_b_proj_wide_n | tile256 cluster(2, 1) sw1 clcFalse swapFalse Alast | 17 / 0 / 0 | 39.008 / 43.008 / 110.3% | 39.339 / 43.284 / 110.0% | 40.407 / 45.801 / 113.3% | — / — / — | 1.000 / 1.000 |

G3_dsv41_moe_gate_up_prefill · report.ncu-rep
| Subject | Kernel | ns | CTAs | Threads | Reg/thread | Shared B | Read B | Write B | L2 hit % | Tensor active % | SM active % | Top stall % |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| gemm_warm_prefill | kernel_cutlass_kernel_kernelsgemm_blackwellSm100BlockScaledPersistentDenseGemmKernel_object_at__TiledMMA_ThrLayoutVMNK21111000_PermutationMNK____MMAAtom_ThrID21_ShapeMNK25625664_TVLayoutA_0 | 37696.000 | 576.000 | 224.000 | 41.000 | 229376.000 | 25087744.000 | 1778688.000 | 79.437 | 76.764 | 85.121 | long_scoreboard 78.9, wait 6.2 |
| cuBLASLt NVFP4 | nvjet_sm100_ootst_128x256_256x5_2x1_2cta_v_bz_Avec16UE4M3_Bvec16UE4M3_TNT | 37056.000 | 576.000 | 256.000 | 255.000 | 212312.000 | 25098496.000 | 702720.000 | 72.940 | 79.855 | 85.596 | long_scoreboard 71.1, wait 6.9 |

G4_dsv41_q_b_proj_wide_n · report.ncu-rep
| Subject | Kernel | ns | CTAs | Threads | Reg/thread | Shared B | Read B | Write B | L2 hit % | Tensor active % | SM active % | Top stall % |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| gemm_warm_prefill | kernel_cutlass_kernel_kernelsgemm_blackwellSm100BlockScaledPersistentDenseGemmKernel_object_at__TiledMMA_ThrLayoutVMNK21111000_PermutationMNK____MMAAtom_ThrID21_ShapeMNK25619264_TVLayoutA_0 | 42336.000 | 148.000 | 192.000 | 44.000 | 227328.000 | 20090880.000 | 80236800.000 | 73.345 | 45.530 | 87.250 | long_scoreboard 48.0, barrier 20.4 |
| cuBLASLt NVFP4 | cutlass3x_sm100_bstensorop_s256x256x64gemm_block_scaled_ue4m3xf4_ue4m3xf4_f32_bf16_bf16_256x256x256_0_tnn_align32_o_vs16_2sm_bias_bf16_relu | 42208.000 | 2048.000 | 256.000 | 145.000 | 230400.000 | 20133888.000 | 74206976.000 | 40.477 | 44.856 | 86.888 | long_scoreboard 34.7, wait 14.9 |
