20261202T234127Z_gemm_gemm_v7_59d29c0f · 148.59 worker seconds · 13 scenarios

| Case | Selected custom | Valid custom / failed / skipped | Cold single µs | Cold slots µs | Paired graph µs | Original graph µs | MaxAbs custom / library |
|---|---|---:|---|---|---|---|---|
| G1_dsv41_moe_down_decode_small | gemm_v7 | 2 / 0 / 0 | 9.280 / 11.328 / 122.1% | 3.927 / 4.618 / 117.6% | 2.836 / 3.360 / 118.5% | 2.843 / 3.342 / 117.5% | 1.000 / 1.000 |
| G2_dsv41_moe_down_decode_tp4 | gemm_v7 | 2 / 0 / 0 | 9.248 / 9.216 / 99.7% | 3.184 / 3.544 / 111.3% | 2.475 / 2.731 / 110.3% | 2.459 / 2.715 / 110.4% | 0.981 / 0.981 |
| G3_dsv41_moe_gate_up_prefill | gemm_v7 | 2 / 0 / 0 | 39.776 / 39.904 / 100.3% | 34.097 / 34.816 / 102.1% | 35.471 / 35.377 / 99.7% | 32.512 / 33.065 / 101.7% | 2.000 / 2.000 |
| G4_dsv41_q_b_proj_wide_n | gemm_v7 | 2 / 0 / 0 | 43.104 / 44.032 / 102.2% | 36.684 / 38.931 / 106.1% | 38.678 / 41.744 / 107.9% | 37.164 / 40.880 / 110.0% | 1.000 / 1.000 |
| G5_fp4_peak_stress | gemm_v7 | 2 / 0 / 0 | 330.784 / 334.976 / 101.3% | — / — / — | 413.088 / 417.792 / 101.1% | 360.064 / 397.776 / 110.5% | 4.000 / 4.000 |
| G6_dsv41_q_a_proj_splitk | gemm_v7 | 2 / 0 / 0 | 11.136 / 11.232 / 100.9% | 5.097 / 6.197 / 121.6% | 4.149 / 5.080 / 122.4% | 4.128 / 5.074 / 122.9% | 1.982 / 1.982 |
| D1_decode_holdout | gemm_v7 | 2 / 0 / 0 | 11.232 / 11.328 / 100.9% | 4.795 / 5.881 / 122.7% | 3.676 / 4.411 / 120.0% | 3.656 / 4.444 / 121.5% | 1.880 / 1.880 |
| D8_decode_holdout | gemm_v7 | 2 / 0 / 0 | 9.280 / 11.264 / 121.4% | 3.927 / 4.570 / 116.4% | 2.727 / 3.308 / 121.3% | 2.672 / 3.305 / 123.7% | 1.000 / 1.000 |
| D32_decode_holdout | gemm_v7 | 2 / 0 / 0 | 11.200 / 11.296 / 100.9% | 4.933 / 5.671 / 115.0% | 3.833 / 4.569 / 119.2% | 3.814 / 4.549 / 119.3% | 1.991 / 1.991 |
| D64_decode_holdout | gemm_v7 | 2 / 0 / 0 | 9.152 / 9.216 / 100.7% | 3.415 / 3.682 / 107.8% | 2.432 / 2.731 / 112.3% | 2.416 / 2.715 / 112.4% | 0.994 / 0.994 |
| H4_decode_holdout | gemm_v7 | 2 / 0 / 0 | 11.232 / 11.264 / 100.3% | 4.482 / 5.358 / 119.5% | 3.204 / 3.833 / 119.6% | 3.234 / 3.865 / 119.5% | 1.000 / 1.000 |
| H48_decode_holdout | gemm_v7 | 2 / 0 / 0 | 9.216 / 9.216 / 100.0% | 3.345 / 3.516 / 105.1% | 2.688 / 2.731 / 101.6% | 2.672 / 2.715 / 101.6% | 0.987 / 0.987 |
| H96_decode_holdout | gemm_v7 | 2 / 0 / 0 | 9.024 / 9.184 / 101.8% | 3.299 / 3.516 / 106.6% | 2.475 / 2.645 / 106.9% | 2.491 / 2.672 / 107.2% | 0.983 / 0.983 |

G2_dsv41_moe_down_decode_tp4 · report.ncu-rep
| Subject | Kernel | ns | CTAs | Threads | Reg/thread | Shared B | Read B | Write B | L2 hit % | Tensor active % | SM active % | Top stall % |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| gemm_v7 | kernel_cutlass_kernel_kernelsgemm_blackwellSm100BlockScaledPersistentDenseGemmKernel_object_at__TiledMMA_ThrLayoutVMNK11110000_PermutationMNK____MMAAtom_ThrID10_ShapeMNK1286464_TVLayoutA1_0 | 6272.000 | 80.000 | 192.000 | 43.000 | 104448.000 | 1713664.000 | 0.000 | 34.617 | 5.320 | 23.103 | long_scoreboard 43.9, wait 13.4 |
| cuBLASLt NVFP4 | nvjet_sm100_ootst_128x128_256x7_4x1_2cta_v_bz_Avec16UE4M3_Bvec16UE4M3_TNT | 6592.000 | 40.000 | 256.000 | 255.000 | 218552.000 | 2285568.000 | 0.000 | 10.296 | 13.135 | 11.516 | long_scoreboard 41.9, short_scoreboard 9.3 |

G3_dsv41_moe_gate_up_prefill · report.ncu-rep
| Subject | Kernel | ns | CTAs | Threads | Reg/thread | Shared B | Read B | Write B | L2 hit % | Tensor active % | SM active % | Top stall % |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| gemm_v7 | kernel_cutlass_kernel_kernelsgemm_blackwellSm100BlockScaledPersistentDenseGemmKernel_object_at__TiledMMA_ThrLayoutVMNK21111000_PermutationMNK____MMAAtom_ThrID21_ShapeMNK25625664_TVLayoutA_0 | 37280.000 | 576.000 | 224.000 | 77.000 | 229376.000 | 25093888.000 | 625408.000 | 73.553 | 78.800 | 83.954 | long_scoreboard 71.9, barrier 10.5 |
| cuBLASLt NVFP4 | nvjet_sm100_ootst_128x256_256x5_2x1_2cta_v_bz_Avec16UE4M3_Bvec16UE4M3_TNT | 37504.000 | 576.000 | 256.000 | 255.000 | 212312.000 | 25177600.000 | 1435648.000 | 72.908 | 79.741 | 84.059 | long_scoreboard 71.3, wait 6.9 |

H48_decode_holdout · report.ncu-rep
| Subject | Kernel | ns | CTAs | Threads | Reg/thread | Shared B | Read B | Write B | L2 hit % | Tensor active % | SM active % | Top stall % |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| gemm_v7 | kernel_cutlass_kernel_kernelsgemm_blackwellSm100BlockScaledPersistentDenseGemmKernel_object_at__TiledMMA_ThrLayoutVMNK11110000_PermutationMNK____MMAAtom_ThrID10_ShapeMNK1286464_TVLayoutA1_0 | 6496.000 | 32.000 | 192.000 | 43.000 | 118784.000 | 2115840.000 | 0.000 | 26.501 | 8.001 | 8.729 | long_scoreboard 47.6, wait 11.5 |
| cuBLASLt NVFP4 | nvjet_sm100_ootst_128x128_256x7_4x1_2cta_v_bz_Avec16UE4M3_Bvec16UE4M3_TNT | 6656.000 | 32.000 | 256.000 | 255.000 | 218552.000 | 2411520.000 | 0.000 | 13.807 | 17.433 | 9.385 | long_scoreboard 45.8, wait 10.3 |

All 13 serial, 13 paired and six primary cold gates passed.
