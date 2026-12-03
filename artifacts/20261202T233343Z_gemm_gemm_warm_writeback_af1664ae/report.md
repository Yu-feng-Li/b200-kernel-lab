20261202T233343Z_gemm_gemm_warm_writeback_af1664ae · 158.09 worker seconds · 2 scenarios

| Case | Selected custom | Valid custom / failed / skipped | Cold single µs | Cold slots µs | Paired graph µs | Original graph µs | MaxAbs custom / library |
|---|---|---:|---|---|---|---|---|
| G3_dsv41_moe_gate_up_prefill | write32 k4 unroll1 clcTrue storefirst | 17 / 0 / 0 | 40.032 / 39.968 / 99.8% | 38.784 / 39.092 / 100.8% | 38.193 / 37.885 / 99.2% | 35.476 / 35.744 / 100.8% | 2.000 / 2.000 |
| G5_fp4_peak_stress | write16 k4 unroll1 clcTrue storeNone | 17 / 0 / 0 | 410.560 / 408.416 / 99.5% | — / — / — | 469.088 / 477.472 / 101.8% | 393.168 / 474.480 / 120.7% | 4.000 / 4.000 |
