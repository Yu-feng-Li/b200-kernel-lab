20261202T234608Z_gemm_gemm_v7_ecc41875 · 179.36 worker seconds · 13 scenarios

| Case | Selected custom | Valid custom / failed / skipped | Cold single µs | Cold slots µs | Paired graph µs | Original graph µs | MaxAbs custom / library |
|---|---|---:|---|---|---|---|---|
| G1_dsv41_moe_down_decode_small | gemm_v7 | 2 / 0 / 0 | 9.344 / 11.264 / 120.5% | 3.925 / 4.568 / 116.4% | 2.884 / 3.308 / 114.7% | 2.841 / 3.287 / 115.7% | 1.000 / 1.000 |
| G2_dsv41_moe_down_decode_tp4 | gemm_v7 | 2 / 0 / 0 | 9.216 / 9.184 / 99.7% | 3.168 / 3.522 / 111.2% | 2.557 / 2.731 / 106.8% | 2.543 / 2.718 / 106.9% | 0.981 / 0.981 |
| G3_dsv41_moe_gate_up_prefill | gemm_v7 | 2 / 0 / 0 | 40.000 / 39.872 / 99.7% | 34.266 / 34.938 / 102.0% | 34.537 / 33.332 / 96.5% | 32.687 / 33.242 / 101.7% | 2.000 / 2.000 |
| G4_dsv41_q_b_proj_wide_n | gemm_v7 | 2 / 0 / 0 | 42.016 / 44.064 / 104.9% | 37.059 / 39.331 / 106.1% | 39.523 / 41.066 / 103.9% | 37.713 / 40.269 / 106.8% | 1.000 / 1.000 |
| G5_fp4_peak_stress | gemm_v7 | 2 / 0 / 0 | 336.160 / 340.896 / 101.4% | — / — / — | 409.568 / 414.688 / 101.3% | 365.664 / 380.256 / 104.0% | 4.000 / 4.000 |
| G6_dsv41_q_a_proj_splitk | gemm_v7 | 2 / 0 / 0 | 11.296 / 11.232 / 99.4% | 4.995 / 5.934 / 118.8% | 4.179 / 4.831 / 115.6% | 4.180 / 4.829 / 115.5% | 1.982 / 1.982 |
| D1_decode_holdout | gemm_v7 | 2 / 0 / 0 | 11.232 / 11.392 / 101.4% | 4.831 / 5.828 / 120.6% | 3.676 / 4.411 / 120.0% | 3.655 / 4.441 / 121.5% | 1.880 / 1.880 |
| D8_decode_holdout | gemm_v7 | 2 / 0 / 0 | 11.872 / 12.608 / 106.2% | 3.940 / 4.612 / 117.1% | 2.751 / 3.409 / 123.9% | 2.736 / 3.376 / 123.4% | 1.000 / 1.000 |
| D32_decode_holdout | gemm_v7 | 2 / 0 / 0 | 11.232 / 11.264 / 100.3% | 4.886 / 5.567 / 114.0% | 3.833 / 4.569 / 119.2% | 3.857 / 4.547 / 117.9% | 1.991 / 1.991 |
| D64_decode_holdout | gemm_v7 | 2 / 0 / 0 | 9.280 / 9.216 / 99.3% | 3.394 / 3.682 / 108.5% | 2.432 / 2.731 / 112.3% | 2.457 / 2.754 / 112.1% | 0.994 / 0.994 |
| H4_decode_holdout | gemm_v7 | 2 / 0 / 0 | 11.264 / 11.264 / 100.0% | 4.483 / 5.306 / 118.4% | 3.203 / 3.833 / 119.7% | 3.234 / 3.813 / 117.9% | 1.000 / 1.000 |
| H48_decode_holdout | gemm_v7 | 2 / 0 / 0 | 9.280 / 9.248 / 99.7% | 3.308 / 3.493 / 105.6% | 2.688 / 2.731 / 101.6% | 2.671 / 2.724 / 102.0% | 0.987 / 0.987 |
| H96_decode_holdout | gemm_v7 | 2 / 0 / 0 | 9.248 / 9.216 / 99.7% | 3.255 / 3.514 / 108.0% | 2.475 / 2.687 / 108.6% | 2.473 / 2.671 / 108.0% | 0.983 / 0.983 |

G1_dsv41_moe_down_decode_small · report.ncu-rep
| Subject | Kernel | ns | CTAs | Threads | Reg/thread | Shared B | Read B | Write B | L2 hit % | Tensor active % | SM active % | Top stall % |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| gemm_v7 | kernel_cutlass_kernel_kernelsgemm_blackwellSm100BlockScaledPersistentDenseGemmKernel_object_at__TiledMMA_ThrLayoutVMNK11110000_PermutationMNK____MMAAtom_ThrID10_ShapeMNK1281664_TVLayoutA1_0 | 7200.000 | 40.000 | 192.000 | 26.000 | 212992.000 | 6692864.000 | 0.000 | 5.070 | 4.605 | 11.778 | long_scoreboard 51.4, wait 9.7 |
| cuBLASLt NVFP4 | nvjet_sm100_ootst_128x128_256x7_4x1_2cta_v_bz_Avec16UE4M3_Bvec16UE4M3_TNT | 7648.000 | 40.000 | 256.000 | 255.000 | 218552.000 | 6692352.000 | 0.000 | 14.372 | 30.881 | 13.235 | long_scoreboard 57.3, wait 10.1 |

G2_dsv41_moe_down_decode_tp4 · report.ncu-rep
| Subject | Kernel | ns | CTAs | Threads | Reg/thread | Shared B | Read B | Write B | L2 hit % | Tensor active % | SM active % | Top stall % |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| gemm_v7 | kernel_cutlass_kernel_kernelsgemm_blackwellSm100BlockScaledPersistentDenseGemmKernel_object_at__TiledMMA_ThrLayoutVMNK11110000_PermutationMNK____MMAAtom_ThrID10_ShapeMNK1286464_TVLayoutA1_0 | 6496.000 | 80.000 | 192.000 | 43.000 | 104448.000 | 1713408.000 | 0.000 | 34.826 | 5.617 | 21.853 | long_scoreboard 45.6, wait 13.5 |
| cuBLASLt NVFP4 | nvjet_sm100_ootst_128x128_256x7_4x1_2cta_v_bz_Avec16UE4M3_Bvec16UE4M3_TNT | 6848.000 | 40.000 | 256.000 | 255.000 | 218552.000 | 2285824.000 | 0.000 | 10.548 | 13.162 | 11.303 | long_scoreboard 47.4, short_scoreboard 10.2 |

G3_dsv41_moe_gate_up_prefill · report.ncu-rep
| Subject | Kernel | ns | CTAs | Threads | Reg/thread | Shared B | Read B | Write B | L2 hit % | Tensor active % | SM active % | Top stall % |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| gemm_v7 | kernel_cutlass_kernel_kernelsgemm_blackwellSm100BlockScaledPersistentDenseGemmKernel_object_at__TiledMMA_ThrLayoutVMNK21111000_PermutationMNK____MMAAtom_ThrID21_ShapeMNK25625664_TVLayoutA_0 | 37728.000 | 576.000 | 224.000 | 77.000 | 229376.000 | 25093888.000 | 870400.000 | 76.097 | 78.494 | 85.188 | long_scoreboard 71.9, barrier 10.5 |
| cuBLASLt NVFP4 | nvjet_sm100_ootst_128x256_256x5_2x1_2cta_v_bz_Avec16UE4M3_Bvec16UE4M3_TNT | 37184.000 | 576.000 | 256.000 | 255.000 | 212312.000 | 25114112.000 | 1211136.000 | 77.414 | 80.660 | 83.757 | long_scoreboard 71.3, wait 6.9 |

G6_dsv41_q_a_proj_splitk · report.ncu-rep
| Subject | Kernel | ns | CTAs | Threads | Reg/thread | Shared B | Read B | Write B | L2 hit % | Tensor active % | SM active % | Top stall % |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| gemm_v7 | kernel_cutlass_kernel_kernelsgemm_blackwellSm100BlockScaledPersistentDenseGemmKernel_object_at__TiledMMA_ThrLayoutVMNK11110000_PermutationMNK____MMAAtom_ThrID10_ShapeMNK1281664_TVLayoutA1_0 | 7776.000 | 8.000 | 192.000 | 26.000 | 212992.000 | 3043840.000 | 0.000 | 8.349 | 7.305 | 3.011 | long_scoreboard 60.3, wait 9.5 |
| cuBLASLt NVFP4 | nvjet_sm100_ootst_128x128_256x7_4x1_2cta_v_bz_Avec16UE4M3_Bvec16UE4M3_TNT | 9216.000 | 8.000 | 256.000 | 255.000 | 218552.000 | 3049472.000 | 0.000 | 14.950 | 47.758 | 3.161 | long_scoreboard 62.5, wait 9.7 |

G3 warm_graph_paired: 0.9651 < 0.98
