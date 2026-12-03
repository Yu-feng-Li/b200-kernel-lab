20261202T233845Z_gemm_gemm_warm_prologue_516c6c67 · 37.47 worker seconds · 4 scenarios

| Case | Selected custom | Valid custom / failed / skipped | Cold single µs | Cold slots µs | Paired graph µs | Original graph µs | MaxAbs custom / library |
|---|---|---:|---|---|---|---|---|
| G1_dsv41_moe_down_decode_small | k4 lateTrue spreadFalse permitTrue | 17 / 0 / 0 | 10.272 / 10.272 / 100.0% | 3.892 / 4.482 / 115.2% | 2.854 / 3.334 / 116.8% | 2.841 / 3.364 / 118.4% | 1.000 / 1.000 |
| G2_dsv41_moe_down_decode_tp4 | k4 lateTrue spreadTrue permitFalse | 17 / 0 / 0 | 8.192 / 8.192 / 100.0% | 3.151 / 3.521 / 111.8% | 2.503 / 2.693 / 107.6% | 2.527 / 2.717 / 107.5% | 0.981 / 0.981 |
| H48_decode_holdout | k2 lateTrue spreadTrue permitFalse | 17 / 0 / 0 | 8.192 / 8.192 / 100.0% | 3.326 / 3.473 / 104.4% | 2.655 / 2.725 / 102.7% | 2.681 / 2.719 / 101.4% | 0.987 / 0.987 |
| H96_decode_holdout | k2 lateFalse spreadTrue permitFalse | 17 / 0 / 0 | 8.160 / 8.192 / 100.4% | 3.166 / 3.501 / 110.6% | 2.465 / 2.655 / 107.7% | 2.455 / 2.645 / 107.7% | 0.983 / 0.983 |
