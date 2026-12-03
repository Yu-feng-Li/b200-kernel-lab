20261202T233226Z_gemm_gemm_warm_pipeline_f2b63431 · 95.40 worker seconds · 2 scenarios

| Case | Selected custom | Valid custom / failed / skipped | Cold single µs | Cold slots µs | Paired graph µs | Original graph µs | MaxAbs custom / library |
|---|---|---:|---|---|---|---|---|
| G3_dsv41_moe_gate_up_prefill | clc k4 depth0 unroll4 | 17 / 0 / 0 | 39.936 / 39.936 / 100.0% | 37.620 / 37.879 / 100.7% | 37.167 / 36.748 / 98.9% | 33.527 / 34.528 / 103.0% | 2.000 / 2.000 |
| G4_dsv41_q_b_proj_wide_n | static k4 depth0 unroll2 | 17 / 0 / 0 | 42.016 / 44.096 / 105.0% | 38.566 / 41.789 / 108.4% | 38.490 / 41.984 / 109.1% | 37.341 / 39.645 / 106.2% | 1.000 / 1.000 |
