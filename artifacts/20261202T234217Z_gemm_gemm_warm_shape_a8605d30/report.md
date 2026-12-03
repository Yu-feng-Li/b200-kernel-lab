20261202T234217Z_gemm_gemm_warm_shape_a8605d30 · 144.49 worker seconds · 4 scenarios

| Case | Selected custom | Valid custom / failed / skipped | Cold single µs | Cold slots µs | Paired graph µs | Original graph µs | MaxAbs custom / library |
|---|---|---:|---|---|---|---|---|
| G2_dsv41_moe_down_decode_tp4 | gemm_warm_shape | 11 / 0 / 6 | 9.248 / 9.216 / 99.7% | 3.183 / 3.546 / 111.4% | 2.475 / 2.731 / 110.3% | 2.501 / 2.757 / 110.2% | 0.981 / 0.981 |
| H48_decode_holdout | n48 swapTrue k4 | 15 / 0 / 2 | 9.216 / 9.216 / 100.0% | 3.256 / 3.487 / 107.1% | 2.603 / 2.731 / 104.9% | 2.587 / 2.757 / 106.6% | 0.987 / 0.987 |
| H96_decode_holdout | n64 swapTrue k2 | 13 / 0 / 4 | 9.216 / 9.248 / 100.3% | 3.271 / 3.516 / 107.5% | 2.510 / 2.688 / 107.1% | 2.501 / 2.672 / 106.8% | 0.983 / 0.983 |
| D64_decode_holdout | gemm_warm_shape | 13 / 0 / 4 | 9.248 / 9.216 / 99.7% | 3.415 / 3.681 / 107.8% | 2.432 / 2.687 / 110.5% | 2.417 / 2.673 / 110.6% | 0.994 / 0.994 |
