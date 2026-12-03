20261202T233538Z_gemm_gemm_warm_residency_db5f8307 · 68.14 worker seconds · 6 scenarios

| Case | Selected custom | Valid custom / failed / skipped | Cold single µs | Cold slots µs | Paired graph µs | Original graph µs | MaxAbs custom / library |
|---|---|---:|---|---|---|---|---|
| G1_dsv41_moe_down_decode_small | k4 depth4 earlyFalse | 17 / 0 / 0 | 11.264 / 11.264 / 100.0% | 5.145 / 4.569 / 88.8% | 2.888 / 3.307 / 114.5% | 2.917 / 3.285 / 112.6% | 1.000 / 1.000 |
| G2_dsv41_moe_down_decode_tp4 | k4 depth4 earlyFalse | 17 / 0 / 0 | 9.216 / 9.216 / 100.0% | 3.183 / 3.576 / 112.3% | 2.602 / 2.729 / 104.9% | 2.585 / 2.713 / 105.0% | 0.981 / 0.981 |
| G6_dsv41_q_a_proj_splitk | k4 depth7 earlyTrue | 17 / 0 / 0 | 11.200 / 11.328 / 101.1% | 5.547 / 5.990 / 108.0% | 4.220 / 4.841 / 114.7% | 4.231 / 4.861 / 114.9% | 1.982 / 1.982 |
| H48_decode_holdout | k4 depth5 earlyTrue | 17 / 0 / 0 | 9.184 / 9.216 / 100.3% | 3.346 / 3.546 / 106.0% | 2.687 / 2.731 / 101.6% | 2.669 / 2.751 / 103.1% | 0.987 / 0.987 |
| H96_decode_holdout | k2 depth5 earlyFalse | 17 / 0 / 0 | 9.152 / 9.216 / 100.7% | 3.213 / 3.547 / 110.4% | 2.432 / 2.646 / 108.8% | 2.456 / 2.669 / 108.7% | 0.983 / 0.983 |
| D1_decode_holdout | k4 depth5 earlyFalse | 17 / 0 / 0 | 13.376 / 13.344 / 99.8% | 6.203 / 5.794 / 93.4% | 3.725 / 4.468 / 120.0% | 3.760 / 4.493 / 119.5% | 1.880 / 1.880 |
