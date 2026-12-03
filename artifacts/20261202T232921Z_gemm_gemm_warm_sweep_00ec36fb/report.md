20261202T232921Z_gemm_gemm_warm_sweep_00ec36fb · 68.77 worker seconds · 5 scenarios

| Case | Selected custom | Valid custom / failed / skipped | Cold single µs | Cold slots µs | Paired graph µs | Original graph µs | MaxAbs custom / library |
|---|---|---:|---|---|---|---|---|
| G1_dsv41_moe_down_decode_small | warm 1 | 17 / 0 / 0 | 9.216 / 9.184 / 99.7% | 4.181 / 4.564 / 109.2% | 2.901 / 3.285 / 113.2% | — / — / — | 1.000 / 1.000 |
| G2_dsv41_moe_down_decode_tp4 | warm 11 | 17 / 0 / 0 | 9.120 / 9.184 / 100.7% | 3.141 / 3.546 / 112.9% | 2.561 / 2.731 / 106.6% | — / — / — | 0.981 / 0.981 |
| G3_dsv41_moe_gate_up_prefill | warm 1 | 15 / 2 / 0 | 37.856 / 37.824 / 99.9% | 39.680 / 38.227 / 96.3% | 38.773 / 36.864 / 95.1% | — / — / — | 2.000 / 2.000 |
| G4_dsv41_q_b_proj_wide_n | warm 3 | 17 / 0 / 0 | 41.984 / 44.192 / 105.3% | 42.991 / 44.432 / 103.4% | 45.615 / 46.723 / 102.4% | — / — / — | 1.000 / 1.000 |
| H48_decode_holdout | warm 8 | 17 / 0 / 0 | 9.152 / 9.216 / 100.7% | 3.281 / 3.503 / 106.8% | 2.650 / 2.731 / 103.0% | — / — / — | 0.987 / 0.987 |
