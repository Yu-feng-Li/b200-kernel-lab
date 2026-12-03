20261202T233741Z_gemm_gemm_warm_overlap_9edd06a4 · 32.65 worker seconds · 2 scenarios

| Case | Selected custom | Valid custom / failed / skipped | Cold single µs | Cold slots µs | Paired graph µs | Original graph µs | MaxAbs custom / library |
|---|---|---:|---|---|---|---|---|
| G3_dsv41_moe_gate_up_prefill | write64 unroll4 cachefirst overlapTrue | 17 / 0 / 0 | 38.912 / 39.008 / 100.2% | 38.565 / 39.077 / 101.3% | 37.804 / 37.705 / 99.7% | 37.152 / 36.981 / 99.5% | 2.000 / 2.000 |
| G4_dsv41_q_b_proj_wide_n | write32 unroll4 cachefirst overlapFalse | 17 / 0 / 0 | 43.008 / 44.096 / 102.5% | 39.465 / 43.414 / 110.0% | 41.370 / 46.285 / 111.9% | 39.782 / 43.962 / 110.5% | 1.000 / 1.000 |
