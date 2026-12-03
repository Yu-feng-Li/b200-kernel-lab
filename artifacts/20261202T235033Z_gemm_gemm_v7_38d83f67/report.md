20261202T235033Z_gemm_gemm_v7_38d83f67 · 100.54 worker seconds · 13 scenarios

| Case | Selected custom | Valid custom / failed / skipped | Cold single µs | Cold slots µs | Paired graph µs | Original graph µs | MaxAbs custom / library |
|---|---|---:|---|---|---|---|---|
| G1_dsv41_moe_down_decode_small | gemm_v7 | 2 / 0 / 0 | 10.240 / 10.272 / 100.3% | 3.895 / 4.545 / 116.7% | 2.858 / 3.286 / 115.0% | 2.844 / 3.274 / 115.1% | 1.000 / 1.000 |
| G2_dsv41_moe_down_decode_tp4 | gemm_v7 | 2 / 0 / 0 | 8.192 / 8.192 / 100.0% | 3.164 / 3.520 / 111.2% | 2.503 / 2.693 / 107.6% | 2.511 / 2.721 / 108.3% | 0.981 / 0.981 |
| G3_dsv41_moe_gate_up_prefill | gemm_v7 | 2 / 0 / 0 | 38.912 / 38.944 / 100.1% | 34.645 / 35.317 / 101.9% | 37.035 / 36.928 / 99.7% | 33.053 / 33.555 / 101.5% | 2.000 / 2.000 |
| G4_dsv41_q_b_proj_wide_n | gemm_v7 | 2 / 0 / 0 | 43.040 / 43.008 / 99.9% | 37.411 / 39.645 / 106.0% | 41.335 / 46.173 / 111.7% | 38.112 / 40.721 / 106.8% | 1.000 / 1.000 |
| G5_fp4_peak_stress | gemm_v7 | 2 / 0 / 0 | 341.856 / 346.976 / 101.5% | — / — / — | 433.152 / 438.784 / 101.3% | 359.088 / 368.336 / 102.6% | 4.000 / 4.000 |
| G6_dsv41_q_a_proj_splitk | gemm_v7 | 2 / 0 / 0 | 10.272 / 10.240 / 99.7% | 5.001 / 5.904 / 118.1% | 4.191 / 4.810 / 114.8% | 4.179 / 4.842 / 115.9% | 1.982 / 1.982 |
| D1_decode_holdout | gemm_v7 | 2 / 0 / 0 | 10.240 / 12.288 / 120.0% | 4.855 / 5.857 / 120.6% | 3.698 / 4.437 / 120.0% | 3.652 / 4.420 / 121.0% | 1.880 / 1.880 |
| D8_decode_holdout | gemm_v7 | 2 / 0 / 0 | 10.240 / 10.240 / 100.0% | 3.895 / 4.570 / 117.3% | 2.711 / 3.334 / 123.0% | 2.701 / 3.321 / 122.9% | 1.000 / 1.000 |
| D32_decode_holdout | gemm_v7 | 2 / 0 / 0 | 10.272 / 10.240 / 99.7% | 4.903 / 5.522 / 112.6% | 3.810 / 4.572 / 120.0% | 3.844 / 4.560 / 118.6% | 1.991 / 1.991 |
| D64_decode_holdout | gemm_v7 | 2 / 0 / 0 | 8.192 / 8.256 / 100.8% | 3.392 / 3.682 / 108.5% | 2.434 / 2.705 / 111.1% | 2.417 / 2.733 / 113.1% | 0.994 / 0.994 |
| H4_decode_holdout | gemm_v7 | 2 / 0 / 0 | 10.272 / 10.336 / 100.6% | 4.480 / 5.284 / 117.9% | 3.191 / 3.786 / 118.7% | 3.182 / 3.798 / 119.3% | 1.000 / 1.000 |
| H48_decode_holdout | gemm_v7 | 2 / 0 / 0 | 8.192 / 8.192 / 100.0% | 3.300 / 3.473 / 105.2% | 2.655 / 2.731 / 102.9% | 2.681 / 2.721 / 101.5% | 0.987 / 0.987 |
| H96_decode_holdout | gemm_v7 | 2 / 0 / 0 | 8.192 / 8.224 / 100.4% | 3.227 / 3.501 / 108.5% | 2.465 / 2.655 / 107.7% | 2.455 / 2.644 / 107.7% | 0.983 / 0.983 |

G2_dsv41_moe_down_decode_tp4 · report.ncu-rep
| Subject | Kernel | ns | CTAs | Threads | Reg/thread | Shared B | Read B | Write B | L2 hit % | Tensor active % | SM active % | Top stall % |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| gemm_v7 | kernel_cutlass_kernel_kernelsgemm_blackwellSm100BlockScaledPersistentDenseGemmKernel_object_at__TiledMMA_ThrLayoutVMNK11110000_PermutationMNK____MMAAtom_ThrID10_ShapeMNK1286464_TVLayoutA1_0 | 6112.000 | 80.000 | 192.000 | 43.000 | 104448.000 | 1713920.000 | 0.000 | 34.264 | 5.767 | 20.738 | long_scoreboard 47.8, wait 13.0 |
| cuBLASLt NVFP4 | nvjet_sm100_ootst_128x128_256x7_4x1_2cta_v_bz_Avec16UE4M3_Bvec16UE4M3_TNT | 6560.000 | 40.000 | 256.000 | 255.000 | 218552.000 | 2285568.000 | 0.000 | 10.402 | 13.790 | 10.056 | long_scoreboard 51.0, wait 10.0 |

G3_dsv41_moe_gate_up_prefill · report.ncu-rep
| Subject | Kernel | ns | CTAs | Threads | Reg/thread | Shared B | Read B | Write B | L2 hit % | Tensor active % | SM active % | Top stall % |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| gemm_v7 | kernel_cutlass_kernel_kernelsgemm_blackwellSm100BlockScaledPersistentDenseGemmKernel_object_at__TiledMMA_ThrLayoutVMNK21111000_PermutationMNK____MMAAtom_ThrID21_ShapeMNK25625664_TVLayoutA_0 | 37280.000 | 576.000 | 224.000 | 77.000 | 229376.000 | 25093632.000 | 472832.000 | 73.230 | 78.945 | 83.924 | long_scoreboard 72.4, barrier 10.5 |
| cuBLASLt NVFP4 | nvjet_sm100_ootst_128x256_256x5_2x1_2cta_v_bz_Avec16UE4M3_Bvec16UE4M3_TNT | 36768.000 | 576.000 | 256.000 | 255.000 | 212312.000 | 25250816.000 | 1673728.000 | 75.304 | 80.410 | 84.086 | long_scoreboard 71.0, wait 6.9 |

G6_dsv41_q_a_proj_splitk · report.ncu-rep
| Subject | Kernel | ns | CTAs | Threads | Reg/thread | Shared B | Read B | Write B | L2 hit % | Tensor active % | SM active % | Top stall % |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| gemm_v7 | kernel_cutlass_kernel_kernelsgemm_blackwellSm100BlockScaledPersistentDenseGemmKernel_object_at__TiledMMA_ThrLayoutVMNK11110000_PermutationMNK____MMAAtom_ThrID10_ShapeMNK1281664_TVLayoutA1_0 | 8224.000 | 8.000 | 192.000 | 26.000 | 212992.000 | 3047680.000 | 0.000 | 8.387 | 7.401 | 2.878 | long_scoreboard 60.7, wait 9.4 |
| cuBLASLt NVFP4 | nvjet_sm100_ootst_128x128_256x7_4x1_2cta_v_bz_Avec16UE4M3_Bvec16UE4M3_TNT | 9184.000 | 8.000 | 256.000 | 255.000 | 218552.000 | 3049472.000 | 0.000 | 14.967 | 46.425 | 3.349 | long_scoreboard 61.5, wait 9.7 |

All requested timing gates passed.

