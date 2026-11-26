# FP4 GEMM 与 Grouped GEMM

入口 [gemm_v6](../../kernels/gemm/gemm_v6.py) 和 [grouped_gemm_v2](../../kernels/gemm/grouped_gemm_v2.py)。E2M1 输入配块缩放，FP32 累加、BF16 写回。G1 的逻辑 M=16，物理布局补到 32 行。G2 的 K=576 保持紧凑，数据尾块由 TMA 补零，18 个 MXFP4 Scale 组落在 20 槽布局。G6 的 8 路 Split-K 包含 FP32 归约。 [布局与回归][dense]

## 白板流水

```text
CLC / static scheduler -- tile ID --> TMA warp / MMA warp / epilogue

GMEM A/B/SF -- TMA --> SMEM [AB slot] -- mbarrier AB ready --+
                                                          v
MMA warp          [AB ready] -- tcgen05.mma --> TMEM [ACC slot]
                  [AB free]  <-- operand read done        | ACC ready
                                                          v
Epilogue warps   ACC TMEM --> registers --> SMEM -- TMA store --> GMEM
                 +-- ACC free after reusable slice has been read
```

**三处改动。**

1. **G3 用 2-CTA 宽 tile。** K=5,120 只有 20 步。用 `256×256 / 2×1` 与重叠 ACC，把 NVFP4 的 **43.008 降至 38.912 µs**，同批追平 cuBLASLt。静态与 CLC 的同 tile 中位相同。 `256×128 / 2×1` 的两个独立 ACC 槽仍为 **43.008 µs**。历史 v2 的 IKET 等 ACC 占 **59.29%**，这是多条打点轨道的总时长比例。 [消融][g3-scan] · [历史轨迹][g3-old]
2. **G5 用 CLC、N-major swizzle 和 TMA cache hint。** NVFP4 的 v4→v5 同批 NCU 中 L2 **73.32%→85.89%**，DRAM 读 **611.94→259.42 MB**。MXFP4 专项达到 **6,859.60 TFLOP/s**、Dense 峰值 **76.2%**。 [NCU][g5-ncu] · [专项][g5-bench]
3. **G7 用 Batched TMA、CLC 和连续输出。** v1 已发射 `tcgen05.mma`，160 项由 148 个持久 CTA 处理，其中 12 个 CTA 做第二项。v2 用 `128×192` 产生 216 项并动态取任务，最后压紧 416 行。NVFP4 热 Graph 从 v1 的 **29.005** 降到 **12.702 µs**，逐专家 cuBLASLt **30.237 µs**。长专家优先与输入顺序分别为 **12.702 / 12.700 µs**，本形状的排序收益无法分辨。 [v1 PTX][g7-ptx] · [Events][g7-bench]

## Roofline 与小 M 追问

`强度 = 逻辑 2MNK / 实测 DRAM 读写字节`。以本批 ~7.66 TB/s 和 9,000 TFLOP/s 估算转折约 **1,175 FLOP/B**。NCU replay 的耗时用于诊断，收益以独立 Events 为准。

| 形状 | 定位与证据 |
| --- | --- |
| G1/G6 小 M，G2 短 K | NVFP4 逻辑强度约 **55 / 55 / 251 FLOP/B**（分别对应 G1/G6/G2，按有效 I/O）。M 小降低 MMA 有效行比例，K 短使 TMA、barrier、提交及写回开销难以摊薄。 |
| G3 | **7,346 FLOP/B**，DRAM **0.61 TB/s**，SM 活跃 **83.92%**、Compute SOL **67.48%**、L2 **82.51%**。Long Scoreboard **79.15%**，表明依赖等待仍突出。 [NCU][g3-ncu] |
| G4/G5 | G4 的宽 N 和短 K 适合专门的 tile；G5 NVFP4 的 **5,795 FLOP/B**、SM 活跃 **95.06%** 和 Compute SOL **90.65%** 更接近算力侧，Long Scoreboard **87.98%**。 [G4 对照][dense] · [G5 NCU][g5-ncu] |
| G7 | 主 kernel 约 **178 FLOP/B**、**3.37 TB/s**、SM 活跃 **62.03%**、Tensor Active **27.34%**、Long Scoreboard **78.52%**。v1→v2 的额外 Shared Wavefront **388,080→0**；压紧另有一个 kernel。 [NCU][g7-ncu] |

**为什么小 M 跑不过或只能追平 cuBLASLt？** 单次冷缓存下 G1 的 v6 和库均为 **10.240 µs**。冷轮转对照中，G1/G2/G6 自研最快为 **6.093/4.321/6.434 µs**，库为 **4.549/3.501/5.904 µs**。减少冷访存和固定计时噪声后，填充、同步和小矩阵归约的成本仍在。Split-K 提高并行度，同时增加部分结果读写。现有证据支持这些自研开销与短任务的关系，cuBLASLt 内部算法仅能观察其实际派发符号。 [冷单次][dense] · [冷轮转][short]

[dense]: ../../artifacts/20261125T103444Z_gemm_gemm_v6_c7b01d3e/bench_metrics.json
[short]: ../../artifacts/20261124T150958Z_gemm_gemm_v4_b9db1ff4/bench_metrics.json
[g3-scan]: ../../artifacts/20261125T103308Z_gemm_gemm_v6_f6aca3be/bench_metrics.json
[g3-old]: ../../artifacts/20261124T003012Z_gemm_gemm_v2_f5da72d4/iket_stats.json
[g3-ncu]: ../../artifacts/20261125T103608Z_gemm_gemm_v6_b0e29674/ncu_metrics.json
[g5-ncu]: ../../artifacts/20261125T033708Z_gemm_gemm_v5_abbb1168/ncu_metrics.json
[g5-bench]: ../../artifacts/20261125T033432Z_gemm_gemm_v5_a7a270ce/bench_metrics.json
[g7-ptx]: ../../artifacts/20261124T152019Z_gemm_grouped_check_6b8e4fec/binaries/G7_moe_grouped_decode/nvfp4/grouped_check/grouped.ptx
[g7-bench]: ../../artifacts/20261125T104247Z_gemm_grouped_gemm_v2_e315cdfb/bench_metrics.json
[g7-ncu]: ../../artifacts/20261125T104456Z_gemm_grouped_gemm_v2_4fbb9528/ncu_metrics.json
