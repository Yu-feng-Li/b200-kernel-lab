20261202T233650Z_gemm_gemm_graph_control_4e7f7b28 · 25.47 worker seconds · 6 scenarios

| Case | Selected custom | Valid custom / failed / skipped | Cold single µs | Cold slots µs | Paired graph µs | Original graph µs | MaxAbs custom / library |
|---|---|---:|---|---|---|---|---|
| G1_dsv41_moe_down_decode_small | gemm_graph_control | 2 / 0 / 0 | 11.200 / 11.296 / 100.9% | 3.863 / 4.528 / 117.2% | 3.097 / 3.309 / 106.8% | 3.384 / 3.283 / 97.0% | 1.000 / 1.000 |
| G2_dsv41_moe_down_decode_tp4 | gemm_graph_control | 2 / 0 / 0 | 11.232 / 11.168 / 99.4% | 3.086 / 3.544 / 114.9% | 2.888 / 2.731 / 94.5% | 2.916 / 2.842 / 97.5% | 0.981 / 0.981 |
| G3_dsv41_moe_gate_up_prefill | gemm_graph_control | 2 / 0 / 0 | 40.064 / 39.872 / 99.5% | 34.804 / 34.999 / 100.6% | 35.936 / 35.188 / 97.9% | 33.597 / 33.231 / 98.9% | 2.000 / 2.000 |
| D1_decode_holdout | gemm_graph_control | 2 / 0 / 0 | 11.264 / 11.360 / 100.9% | 4.972 / 5.726 / 115.1% | 4.201 / 4.416 / 105.1% | 4.545 / 4.491 / 98.8% | 1.880 / 1.880 |
| H48_decode_holdout | gemm_graph_control | 2 / 0 / 0 | 9.216 / 9.152 / 99.3% | 3.211 / 3.493 / 108.8% | 2.944 / 2.731 / 92.8% | 2.964 / 2.752 / 92.8% | 0.987 / 0.987 |
| H96_decode_holdout | gemm_graph_control | 2 / 0 / 0 | 9.216 / 9.216 / 100.0% | 3.111 / 3.515 / 113.0% | 2.816 / 2.645 / 93.9% | 2.834 / 2.668 / 94.1% | 0.983 / 0.983 |
