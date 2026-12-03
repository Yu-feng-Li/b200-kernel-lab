20261202T234524Z_gemm_gemm_v7_f445e439 · 108.15 worker seconds · 13 scenarios

| Case | Selected custom | Valid custom / failed / skipped | Cold single µs | Cold slots µs | Paired graph µs | Original graph µs | MaxAbs custom / library |
|---|---|---:|---|---|---|---|---|
| G1_dsv41_moe_down_decode_small | gemm_v7 | 2 / 0 / 0 | 10.240 / 10.240 / 100.0% | 3.922 / 4.564 / 116.4% | 2.858 / 3.286 / 115.0% | 2.845 / 3.321 / 116.7% | 1.000 / 1.000 |
| G2_dsv41_moe_down_decode_tp4 | gemm_v7 | 2 / 0 / 0 | 8.192 / 8.192 / 100.0% | 3.165 / 3.521 / 111.2% | 2.579 / 2.693 / 104.4% | 2.567 / 2.721 / 106.0% | 0.981 / 0.981 |
| G3_dsv41_moe_gate_up_prefill | gemm_v7 | 2 / 0 / 0 | 38.912 / 38.912 / 100.0% | 34.448 / 34.989 / 101.6% | 36.693 / 36.440 / 99.3% | 34.069 / 34.072 / 100.0% | 2.000 / 2.000 |
| G4_dsv41_q_b_proj_wide_n | gemm_v7 | 2 / 0 / 0 | 42.944 / 43.008 / 100.1% | 37.030 / 39.284 / 106.1% | 38.714 / 42.170 / 108.9% | 38.758 / 40.241 / 103.8% | 1.000 / 1.000 |
| G5_fp4_peak_stress | gemm_v7 | 2 / 0 / 0 | 337.856 / 344.032 / 101.8% | — / — / — | 421.872 / 426.000 / 101.0% | 365.312 / 359.984 / 98.5% | 4.000 / 4.000 |
| G6_dsv41_q_a_proj_splitk | gemm_v7 | 2 / 0 / 0 | 10.272 / 10.368 / 100.9% | 5.001 / 6.047 / 120.9% | 4.191 / 5.049 / 120.5% | 4.179 / 5.037 / 120.5% | 1.982 / 1.982 |
| D1_decode_holdout | gemm_v7 | 2 / 0 / 0 | 10.304 / 12.320 / 119.6% | 4.857 / 5.860 / 120.7% | 3.698 / 4.437 / 120.0% | 3.698 / 4.417 / 119.4% | 1.880 / 1.880 |
| D8_decode_holdout | gemm_v7 | 2 / 0 / 0 | 10.272 / 10.272 / 100.0% | 3.923 / 4.566 / 116.4% | 2.719 / 3.239 / 119.1% | 2.736 / 3.226 / 117.9% | 1.000 / 1.000 |
| D32_decode_holdout | gemm_v7 | 2 / 0 / 0 | 10.240 / 10.240 / 100.0% | 4.906 / 5.546 / 113.1% | 3.810 / 4.525 / 118.8% | 3.841 / 4.555 / 118.6% | 1.991 / 1.991 |
| D64_decode_holdout | gemm_v7 | 2 / 0 / 0 | 8.192 / 8.320 / 101.6% | 3.392 / 3.653 / 107.7% | 2.433 / 2.666 / 109.6% | 2.415 / 2.693 / 111.5% | 0.994 / 0.994 |
| H4_decode_holdout | gemm_v7 | 2 / 0 / 0 | 10.272 / 10.464 / 101.9% | 4.473 / 5.311 / 118.7% | 3.173 / 3.803 / 119.9% | 3.176 / 3.789 / 119.3% | 1.000 / 1.000 |
| H48_decode_holdout | gemm_v7 | 2 / 0 / 0 | 8.192 / 8.192 / 100.0% | 3.300 / 3.471 / 105.2% | 2.655 / 2.693 / 101.5% | 2.683 / 2.721 / 101.4% | 0.987 / 0.987 |
| H96_decode_holdout | gemm_v7 | 2 / 0 / 0 | 8.192 / 8.224 / 100.4% | 3.252 / 3.493 / 107.4% | 2.466 / 2.654 / 107.6% | 2.492 / 2.643 / 106.1% | 0.983 / 0.983 |

G1_dsv41_moe_down_decode_small · report.ncu-rep
| Subject | Kernel | ns | CTAs | Threads | Reg/thread | Shared B | Read B | Write B | L2 hit % | Tensor active % | SM active % | Top stall % |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| gemm_v7 | kernel_cutlass_kernel_kernelsgemm_blackwellSm100BlockScaledPersistentDenseGemmKernel_object_at__TiledMMA_ThrLayoutVMNK11110000_PermutationMNK____MMAAtom_ThrID10_ShapeMNK1281664_TVLayoutA1_0 | 6816.000 | 40.000 | 192.000 | 26.000 | 212992.000 | 6692608.000 | 0.000 | 4.815 | 4.653 | 11.460 | long_scoreboard 52.4, wait 9.6 |
| cuBLASLt NVFP4 | nvjet_sm100_ootst_128x128_256x7_4x1_2cta_v_bz_Avec16UE4M3_Bvec16UE4M3_TNT | 7488.000 | 40.000 | 256.000 | 255.000 | 218552.000 | 6692608.000 | 0.000 | 14.362 | 30.344 | 12.895 | long_scoreboard 54.9, wait 10.2 |

G2_dsv41_moe_down_decode_tp4 · report.ncu-rep
| Subject | Kernel | ns | CTAs | Threads | Reg/thread | Shared B | Read B | Write B | L2 hit % | Tensor active % | SM active % | Top stall % |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| gemm_v7 | kernel_cutlass_kernel_kernelsgemm_blackwellSm100BlockScaledPersistentDenseGemmKernel_object_at__TiledMMA_ThrLayoutVMNK11110000_PermutationMNK____MMAAtom_ThrID10_ShapeMNK1286464_TVLayoutA1_0 | 6304.000 | 80.000 | 192.000 | 43.000 | 104448.000 | 1713920.000 | 0.000 | 34.826 | 5.932 | 18.855 | long_scoreboard 44.0, wait 13.5 |
| cuBLASLt NVFP4 | nvjet_sm100_ootst_128x128_256x7_4x1_2cta_v_bz_Avec16UE4M3_Bvec16UE4M3_TNT | 6176.000 | 40.000 | 256.000 | 255.000 | 218552.000 | 2285824.000 | 0.000 | 10.253 | 13.587 | 12.276 | long_scoreboard 46.7, short_scoreboard 10.5 |

G3_dsv41_moe_gate_up_prefill · report.ncu-rep
| Subject | Kernel | ns | CTAs | Threads | Reg/thread | Shared B | Read B | Write B | L2 hit % | Tensor active % | SM active % | Top stall % |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| gemm_v7 | kernel_cutlass_kernel_kernelsgemm_blackwellSm100BlockScaledPersistentDenseGemmKernel_object_at__TiledMMA_ThrLayoutVMNK21111000_PermutationMNK____MMAAtom_ThrID21_ShapeMNK25625664_TVLayoutA_0 | 37728.000 | 576.000 | 224.000 | 77.000 | 229376.000 | 25094656.000 | 489472.000 | 74.939 | 79.130 | 81.613 | long_scoreboard 72.4, barrier 10.4 |
| cuBLASLt NVFP4 | nvjet_sm100_ootst_128x256_256x5_2x1_2cta_v_bz_Avec16UE4M3_Bvec16UE4M3_TNT | 36672.000 | 576.000 | 256.000 | 255.000 | 212312.000 | 25105152.000 | 1070848.000 | 75.011 | 80.685 | 82.991 | long_scoreboard 71.0, wait 6.9 |

G6_dsv41_q_a_proj_splitk · report.ncu-rep
| Subject | Kernel | ns | CTAs | Threads | Reg/thread | Shared B | Read B | Write B | L2 hit % | Tensor active % | SM active % | Top stall % |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| gemm_v7 | kernel_cutlass_kernel_kernelsgemm_blackwellSm100BlockScaledPersistentDenseGemmKernel_object_at__TiledMMA_ThrLayoutVMNK11110000_PermutationMNK____MMAAtom_ThrID10_ShapeMNK1281664_TVLayoutA1_0 | 8128.000 | 8.000 | 192.000 | 26.000 | 212992.000 | 3043840.000 | 0.000 | 8.410 | 7.495 | 2.851 | long_scoreboard 61.0, wait 9.5 |
| cuBLASLt NVFP4 | nvjet_sm100_ootst_128x128_256x7_4x1_2cta_v_bz_Avec16UE4M3_Bvec16UE4M3_TNT | 8960.000 | 8.000 | 256.000 | 255.000 | 218552.000 | 3049472.000 | 0.000 | 14.544 | 48.937 | 2.897 | long_scoreboard 62.8, wait 9.6 |

All 13 serial, 13 paired and six primary cold gates passed.
