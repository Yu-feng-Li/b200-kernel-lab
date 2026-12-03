20261202T234432Z_gemm_gemm_warm_maps_14d1db80 · 67.63 worker seconds · 4 scenarios

| Case | Selected custom | Valid custom / failed / skipped | Cold single µs | Cold slots µs | Paired graph µs | Original graph µs | MaxAbs custom / library |
|---|---|---:|---|---|---|---|---|
| G1_dsv41_moe_down_decode_small | gemm_warm_maps | 5 / 0 / 4 | 9.312 / 11.264 / 121.0% | 3.925 / 4.568 / 116.4% | 2.837 / 3.308 / 116.6% | 2.832 / 3.391 / 119.8% | 1.000 / 1.000 |
| G2_dsv41_moe_down_decode_tp4 | gemm_warm_maps | 5 / 0 / 4 | 9.184 / 9.152 / 99.7% | 3.167 / 3.529 / 111.4% | 2.601 / 2.731 / 105.0% | 2.585 / 2.798 / 108.3% | 0.981 / 0.981 |
| H48_decode_holdout | swapTrue k4 boundFalse | 5 / 0 / 4 | 9.216 / 9.280 / 100.7% | 3.302 / 3.486 / 105.6% | 2.645 / 2.731 / 103.2% | 2.669 / 2.627 / 98.5% | 0.987 / 0.987 |
| H96_decode_holdout | swapTrue k2 boundFalse | 5 / 0 / 4 | 9.248 / 9.248 / 100.0% | 3.227 / 3.527 / 109.3% | 2.476 / 2.651 / 107.1% | 2.501 / 2.799 / 111.9% | 0.983 / 0.983 |
