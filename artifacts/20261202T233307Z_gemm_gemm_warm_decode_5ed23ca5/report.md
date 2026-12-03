20261202T233307Z_gemm_gemm_warm_decode_5ed23ca5 · 167.21 worker seconds · 6 scenarios

| Case | Selected custom | Valid custom / failed / skipped | Cold single µs | Cold slots µs | Paired graph µs | Original graph µs | MaxAbs custom / library |
|---|---|---:|---|---|---|---|---|
| G1_dsv41_moe_down_decode_small | k4 residentTrue unroll1 fullTrue cacheNone | 15 / 0 / 2 | 9.216 / 9.216 / 100.0% | 3.896 / 4.609 / 118.3% | 2.858 / 3.244 / 113.5% | 2.843 / 3.227 / 113.5% | 1.000 / 1.000 |
| G2_dsv41_moe_down_decode_tp4 | gemm_warm_decode | 15 / 0 / 2 | 9.152 / 9.248 / 101.0% | 3.085 / 3.547 / 115.0% | 2.603 / 2.731 / 104.9% | 2.843 / 2.715 / 95.5% | 0.981 / 0.981 |
| G6_dsv41_q_a_proj_splitk | k4 residentFalse unroll2 fullFalse cacheNone | 11 / 0 / 6 | 9.248 / 11.264 / 121.8% | 4.951 / 5.911 / 119.4% | 4.181 / 4.779 / 114.3% | 4.165 / 4.811 / 115.5% | 1.982 / 1.982 |
| H48_decode_holdout | gemm_warm_decode | 11 / 0 / 6 | 9.248 / 9.216 / 99.7% | 3.211 / 3.487 / 108.6% | 2.688 / 2.731 / 101.6% | 3.031 / 2.714 / 89.6% | 0.987 / 0.987 |
| H96_decode_holdout | k2 residentFalse unroll4 fullFalse cacheNone | 11 / 0 / 6 | 8.896 / 9.152 / 102.9% | 3.284 / 3.534 / 107.6% | 2.560 / 2.645 / 103.3% | 2.565 / 2.671 / 104.1% | 0.983 / 0.983 |
| D1_decode_holdout | k4 residentFalse unroll2 fullFalse cacheNone | 11 / 0 / 6 | 9.216 / 11.168 / 121.2% | 4.823 / 5.790 / 120.0% | 3.669 / 4.395 / 119.8% | 3.654 / 4.435 / 121.4% | 1.880 / 1.880 |
