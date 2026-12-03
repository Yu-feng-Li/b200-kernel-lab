20261202T234023Z_gemm_gemm_warm_micro_f327e343 · 107.98 worker seconds · 4 scenarios

| Case | Selected custom | Valid custom / failed / skipped | Cold single µs | Cold slots µs | Paired graph µs | Original graph µs | MaxAbs custom / library |
|---|---|---:|---|---|---|---|---|
| G2_dsv41_moe_down_decode_tp4 | gemm_warm_micro | 17 / 0 / 0 | 8.192 / 8.224 / 100.4% | 3.098 / 3.574 / 115.4% | 2.541 / 2.693 / 106.0% | 2.912 / 2.722 / 93.5% | 0.981 / 0.981 |
| H48_decode_holdout | micro k4 n64 plainTrue cacheNone | 17 / 0 / 0 | 8.192 / 8.192 / 100.0% | 3.193 / 3.523 / 110.3% | 2.541 / 2.731 / 107.5% | 2.571 / 2.722 / 105.9% | 0.987 / 0.987 |
| H96_decode_holdout | micro k2 n64 plainFalse cacheNone | 17 / 0 / 0 | 8.192 / 8.192 / 100.0% | 3.238 / 3.544 / 109.4% | 2.465 / 2.655 / 107.7% | 2.457 / 2.647 / 107.7% | 0.983 / 0.983 |
| D64_decode_holdout | micro k4 n64 plainTrue cacheNone | 17 / 0 / 0 | 8.192 / 8.192 / 100.0% | 3.373 / 3.714 / 110.1% | 2.389 / 2.769 / 115.9% | 2.382 / 2.761 / 115.9% | 0.994 / 0.994 |
