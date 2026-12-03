20261202T233459Z_gemm_gemm_v7_d2270a62 · 128.44 worker seconds · 13 scenarios

| Case | Selected custom | Valid custom / failed / skipped | Cold single µs | Cold slots µs | Paired graph µs | Original graph µs | MaxAbs custom / library |
|---|---|---:|---|---|---|---|---|
| G1_dsv41_moe_down_decode_small | gemm_v7 | 2 / 0 / 0 | 10.240 / 11.072 / 108.1% | 3.865 / 4.521 / 117.0% | 3.123 / 3.376 / 108.1% | 3.513 / 3.364 / 95.8% | 1.000 / 1.000 |
| G2_dsv41_moe_down_decode_tp4 | gemm_v7 | 2 / 0 / 0 | 9.120 / 9.184 / 100.7% | 3.086 / 3.496 / 113.3% | 2.855 / 2.730 / 95.6% | 2.927 / 2.712 / 92.6% | 0.981 / 0.981 |
| G3_dsv41_moe_gate_up_prefill | gemm_v7 | 2 / 0 / 0 | 39.680 / 39.040 / 98.4% | 34.813 / 35.139 / 100.9% | 37.373 / 36.525 / 97.7% | 33.612 / 33.371 / 99.3% | 2.000 / 2.000 |
| G4_dsv41_q_b_proj_wide_n | gemm_v7 | 2 / 0 / 0 | 41.984 / 44.064 / 105.0% | 37.236 / 39.318 / 105.6% | 41.050 / 45.763 / 111.5% | 37.743 / 40.582 / 107.5% | 1.000 / 1.000 |
| G5_fp4_peak_stress | gemm_v7 | 2 / 0 / 0 | 338.944 / 345.056 / 101.8% | — / — / — | 392.704 / 396.400 / 100.9% | 368.384 / 360.032 / 97.7% | 4.000 / 4.000 |
| G6_dsv41_q_a_proj_splitk | gemm_v7 | 2 / 0 / 0 | 11.264 / 11.296 / 100.3% | 5.228 / 6.094 / 116.6% | 4.464 / 5.041 / 112.9% | 4.912 / 5.069 / 103.2% | 1.982 / 1.982 |
| D1_decode_holdout | gemm_v7 | 2 / 0 / 0 | 11.232 / 11.392 / 101.4% | 4.972 / 5.727 / 115.2% | 4.095 / 4.410 / 107.7% | 4.605 / 4.448 / 96.6% | 1.880 / 1.880 |
| D8_decode_holdout | gemm_v7 | 2 / 0 / 0 | 10.208 / 11.168 / 109.4% | 3.866 / 4.445 / 115.0% | 3.021 / 3.277 / 108.5% | 3.344 / 3.256 / 97.4% | 1.000 / 1.000 |
| D32_decode_holdout | gemm_v7 | 2 / 0 / 0 | 10.528 / 11.104 / 105.5% | 4.829 / 5.539 / 114.7% | 4.153 / 4.557 / 109.7% | 4.562 / 4.535 / 99.4% | 1.991 / 1.991 |
| D64_decode_holdout | gemm_v7 | 2 / 0 / 0 | 9.216 / 9.216 / 100.0% | 3.257 / 3.601 / 110.6% | 2.603 / 2.688 / 103.3% | 2.675 / 2.677 / 100.1% | 0.994 / 0.994 |
| H4_decode_holdout | gemm_v7 | 2 / 0 / 0 | 11.296 / 11.264 / 99.7% | 4.610 / 5.258 / 114.1% | 3.518 / 3.834 / 109.0% | 4.026 / 3.846 / 95.5% | 1.000 / 1.000 |
| H48_decode_holdout | gemm_v7 | 2 / 0 / 0 | 9.184 / 9.152 / 99.7% | 3.210 / 3.493 / 108.8% | 2.855 / 2.731 / 95.6% | 2.842 / 2.753 / 96.9% | 0.987 / 0.987 |
| H96_decode_holdout | gemm_v7 | 2 / 0 / 0 | 8.864 / 8.992 / 101.4% | 3.114 / 3.494 / 112.2% | 2.662 / 2.662 / 100.0% | 2.649 / 2.657 / 100.3% | 0.983 / 0.983 |

G3_dsv41_moe_gate_up_prefill · report.ncu-rep
| Subject | Kernel | ns | CTAs | Threads | Reg/thread | Shared B | Read B | Write B | L2 hit % | Tensor active % | SM active % | Top stall % |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| gemm_v7 | kernel_cutlass_kernel_kernelsgemm_blackwellSm100BlockScaledPersistentDenseGemmKernel_object_at__TiledMMA_ThrLayoutVMNK21111000_PermutationMNK____MMAAtom_ThrID21_ShapeMNK25625664_TVLayoutA_0 | 37632.000 | 576.000 | 224.000 | 41.000 | 229376.000 | 25093632.000 | 1803520.000 | 81.728 | 77.099 | 84.542 | long_scoreboard 79.0, wait 5.9 |
| cuBLASLt NVFP4 | nvjet_sm100_ootst_128x256_256x5_2x1_2cta_v_bz_Avec16UE4M3_Bvec16UE4M3_TNT | 36960.000 | 576.000 | 256.000 | 255.000 | 212312.000 | 25144832.000 | 1176576.000 | 75.343 | 80.288 | 68.521 | long_scoreboard 71.9, wait 6.9 |

G4_dsv41_q_b_proj_wide_n · report.ncu-rep
| Subject | Kernel | ns | CTAs | Threads | Reg/thread | Shared B | Read B | Write B | L2 hit % | Tensor active % | SM active % | Top stall % |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| gemm_v7 | kernel_cutlass_kernel_kernelsgemm_blackwellSm100BlockScaledPersistentDenseGemmKernel_object_at__TiledMMA_ThrLayoutVMNK21111000_PermutationMNK____MMAAtom_ThrID21_ShapeMNK25625664_TVLayoutA_0 | 40608.000 | 148.000 | 192.000 | 41.000 | 229376.000 | 23633920.000 | 81466880.000 | 68.622 | 49.308 | 71.949 | long_scoreboard 52.3, barrier 15.9 |
| cuBLASLt NVFP4 | cutlass3x_sm100_bstensorop_s256x256x64gemm_block_scaled_ue4m3xf4_ue4m3xf4_f32_bf16_bf16_256x256x256_0_tnn_align32_o_vs16_2sm_bias_bf16_relu | 43008.000 | 2048.000 | 256.000 | 145.000 | 230400.000 | 20135936.000 | 74440192.000 | 43.758 | 44.814 | 86.969 | long_scoreboard 34.3, wait 14.8 |

G1 warm_graph: 0.9577 < 0.98
G2 warm_graph_paired: 0.9561 < 0.98
G2 warm_graph: 0.9264 < 0.98
G3 warm_graph_paired: 0.9773 < 0.98
G5 warm_graph: 0.9773 < 0.98
D1 warm_graph: 0.9660 < 0.98
D8 warm_graph: 0.9736 < 0.98
H4 warm_graph: 0.9552 < 0.98
H48 warm_graph_paired: 0.9563 < 0.98
H48 warm_graph: 0.9688 < 0.98
