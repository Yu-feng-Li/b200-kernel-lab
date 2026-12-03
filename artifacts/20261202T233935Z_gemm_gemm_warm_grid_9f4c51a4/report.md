20261202T233935Z_gemm_gemm_warm_grid_9f4c51a4 · 71.00 worker seconds · 4 scenarios

| Case | Selected custom | Valid custom / failed / skipped | Cold single µs | Cold slots µs | Paired graph µs | Original graph µs | MaxAbs custom / library |
|---|---|---:|---|---|---|---|---|
| G1_dsv41_moe_down_decode_small | k4 ordinaryTrue lateTrue cachelast | 17 / 0 / 0 | 8.160 / 10.080 / 123.5% | 3.982 / 4.607 / 115.7% | 2.844 / 3.262 / 114.7% | 2.831 / 3.288 / 116.1% | 1.000 / 1.000 |
| G2_dsv41_moe_down_decode_tp4 | k4 ordinaryFalse lateTrue cacheNone | 17 / 0 / 0 | 8.224 / 8.224 / 100.0% | 3.098 / 3.523 / 113.7% | 2.579 / 2.693 / 104.4% | 2.571 / 2.722 / 105.9% | 0.981 / 0.981 |
| H48_decode_holdout | k4 ordinaryFalse lateTrue cacheNone | 17 / 0 / 0 | 8.192 / 8.224 / 100.4% | 3.254 / 3.488 / 107.2% | 2.650 / 2.731 / 103.0% | 2.641 / 2.716 / 102.9% | 0.987 / 0.987 |
| H96_decode_holdout | k2 ordinaryTrue lateTrue cacheNone | 17 / 0 / 0 | 8.224 / 8.224 / 100.0% | 3.194 / 3.523 / 110.3% | 2.389 / 2.655 / 111.1% | 2.378 / 2.644 / 111.2% | 0.983 / 0.983 |
