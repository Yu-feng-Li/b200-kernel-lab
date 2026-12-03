# NVFP4 CUDA Graph 实验

19 次 B200 调用，累计 1806.62 worker 秒。账单查询按应用 ID 匹配，已列出 $0.0000，另有 19 个应用尚未列账。按 B200 公开单价每秒 0.002081 美元乘以 worker 秒，GPU 部分估算为 $3.76，CPU、内存及最终计费时长以账单为准。

每个批次单独保留编译所用源码、原始样本、失败与跳过原因。候选报告按交错热 Graph 选择，完整回归只看冻结的 v7。表内速度比均为同批 cuBLASLt 延迟除以自研延迟。

| 批次与逐场景报告 | Worker 秒 | 场景 | 已列账 |
|---|---:|---|---:|
| [20261202T232921Z_gemm_gemm_warm_sweep_00ec36fb](../20261202T232921Z_gemm_gemm_warm_sweep_00ec36fb/report.md) | 68.77 | G1, G2, G3, G4, H48 | 待入账 |
| [20261202T233010Z_gemm_gemm_warm_prefill_e35c49e8](../20261202T233010Z_gemm_gemm_warm_prefill_e35c49e8/report.md) | 58.23 | G3, G4 | 待入账 |
| [20261202T233226Z_gemm_gemm_warm_pipeline_f2b63431](../20261202T233226Z_gemm_gemm_warm_pipeline_f2b63431/report.md) | 95.40 | G3, G4 | 待入账 |
| [20261202T233307Z_gemm_gemm_warm_decode_5ed23ca5](../20261202T233307Z_gemm_gemm_warm_decode_5ed23ca5/report.md) | 167.21 | G1, G2, G6, H48, H96, D1 | 待入账 |
| [20261202T233343Z_gemm_gemm_warm_writeback_af1664ae](../20261202T233343Z_gemm_gemm_warm_writeback_af1664ae/report.md) | 158.09 | G3, G5 | 待入账 |
| [20261202T233459Z_gemm_gemm_v7_d2270a62](../20261202T233459Z_gemm_gemm_v7_d2270a62/report.md) | 128.44 | G1, G2, G3, G4, G5, G6, D1, D8, D32, D64, H4, H48, H96 | 待入账 |
| [20261202T233538Z_gemm_gemm_warm_residency_db5f8307](../20261202T233538Z_gemm_gemm_warm_residency_db5f8307/report.md) | 68.14 | G1, G2, G6, H48, H96, D1 | 待入账 |
| [20261202T233650Z_gemm_gemm_graph_control_4e7f7b28](../20261202T233650Z_gemm_gemm_graph_control_4e7f7b28/report.md) | 25.47 | G1, G2, G3, D1, H48, H96 | 待入账 |
| [20261202T233741Z_gemm_gemm_warm_overlap_9edd06a4](../20261202T233741Z_gemm_gemm_warm_overlap_9edd06a4/report.md) | 32.65 | G3, G4 | 待入账 |
| [20261202T233845Z_gemm_gemm_warm_prologue_516c6c67](../20261202T233845Z_gemm_gemm_warm_prologue_516c6c67/report.md) | 37.47 | G1, G2, H48, H96 | 待入账 |
| [20261202T233935Z_gemm_gemm_warm_grid_9f4c51a4](../20261202T233935Z_gemm_gemm_warm_grid_9f4c51a4/report.md) | 71.00 | G1, G2, H48, H96 | 待入账 |
| [20261202T234023Z_gemm_gemm_warm_micro_f327e343](../20261202T234023Z_gemm_gemm_warm_micro_f327e343/report.md) | 107.98 | G2, H48, H96, D64 | 待入账 |
| [20261202T234127Z_gemm_gemm_v7_59d29c0f](../20261202T234127Z_gemm_gemm_v7_59d29c0f/report.md) | 148.59 | G1, G2, G3, G4, G5, G6, D1, D8, D32, D64, H4, H48, H96 | 待入账 |
| [20261202T234217Z_gemm_gemm_warm_shape_a8605d30](../20261202T234217Z_gemm_gemm_warm_shape_a8605d30/report.md) | 144.49 | G2, H48, H96, D64 | 待入账 |
| [20261202T234432Z_gemm_gemm_warm_maps_14d1db80](../20261202T234432Z_gemm_gemm_warm_maps_14d1db80/report.md) | 67.63 | G1, G2, H48, H96 | 待入账 |
| [20261202T234524Z_gemm_gemm_v7_f445e439](../20261202T234524Z_gemm_gemm_v7_f445e439/report.md) | 108.15 | G1, G2, G3, G4, G5, G6, D1, D8, D32, D64, H4, H48, H96 | 待入账 |
| [20261202T234608Z_gemm_gemm_v7_ecc41875](../20261202T234608Z_gemm_gemm_v7_ecc41875/report.md) | 179.36 | G1, G2, G3, G4, G5, G6, D1, D8, D32, D64, H4, H48, H96 | 待入账 |
| [20261202T235033Z_gemm_gemm_v7_38d83f67](../20261202T235033Z_gemm_gemm_v7_38d83f67/report.md) | 100.54 | G1, G2, G3, G4, G5, G6, D1, D8, D32, D64, H4, H48, H96 | 待入账 |
| [20261202T235045Z_gemm_gemm_v7_1ed6e503](../20261202T235045Z_gemm_gemm_v7_1ed6e503/report.md) | 39.02 | G1, G2, G3, G4, G5, G6, D1, D8, D32, D64, H4, H48, H96 | 待入账 |
