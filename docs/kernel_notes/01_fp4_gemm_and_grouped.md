# FP4 Dense GEMM 与 Grouped GEMM 设计笔记

## Modal B200 频率控制验证

2026-12-12，批次 `20261212T030404Z_b200_clock_7V9g10zS`。单张 B200，容器 UID 0，先用 4096 × 4096 × 4096 的 BF16 torch.mm 校验输出，再做独立权限探测。此测试没有修改设备频率。

| 操作 | 观测结果 |
|---|---|
| `nvidia-smi -i 0 -lgc 1500,1500` | 返回码 4，当前用户没有修改 GPU 时钟的权限 |
| `ncu --clock-control base` | 返回码 9，驱动报错 `Failed to lock GPU clock frequencies!` |
| 查询 SM 时钟 | 尝试前后各 6 次采样均为 1965 MHz，目标 1500 MHz 未生效 |

结论仅适用于该次 worker。G5 的 5 批 NVFP4 冷态采样前均为 1965 MHz，采样后为 1500–1620 MHz。没有持续采集时钟限制原因，无法据此判定功耗或温度限制。NCU Tensor Active 反映活跃周期，不能用来替代实际 TFLOPS 与标称峰值之比。历史 76.2% 来自 MXFP4，见下方 G5 历史记录。

## G5 · NVFP4 大矩阵写回优化

逻辑和物理形状均为 8192 × 8192 × 16384。保留 256×256×256 tile、2×1 cluster、CLC、N-major swizzle 16 和 A 的 L2 保留提示。新版采用 64 列流水写回、输出 evict-first、K 循环展开 4 次和 PDL。AB 缓冲仍为 5 级，输出缓冲从 4 级变为 2 级。仅这一组 NVFP4 形状启用新策略。

### 同批消融

| 配置 | 配对热 Graph 中位数（µs） |
|---|---:|
| 原版 | 427.904 |
| 64 列写回 + evict-first | 429.216 |
| 上一行 + 流水写回 | 419.712 |
| 流水写回 + PDL | 418.848 |
| 流水写回 + K 展开 4 次 | 419.328 |
| 流水写回 + PDL + K 展开 4 次 | 418.800 |

主要收益来自流水写回。写回 warp 提交 TMA store 后等待可复用的缓冲区，其他 warp 可准备下一子块。最后两项调优的增益很小，单凭筛选中位数无法证明组合优于仅加 PDL。

### 验证和边界

两次独立复测都在同一 worker 内比较新旧实现与重新选优的 cuBLASLt，先校验再计时。原版/新版配对中位数比的按轮配对 Bootstrap 95% 区间分别为 [1.0182, 1.0208]、[1.0100, 1.0215]，库/新版为 [1.029, 1.033]、[1.014, 1.029]。冷缓存单次新版为 350.208 和 353.440 µs，原版为 354.304 和 358.688 µs。历史峰值与本次运行的温度、频率和预热负载可能不同，跨批次绝对吞吐不能衡量改动收益。

首轮原版与复测 1 新版的 NCU Tensor Active 分别为 93.79% 和 95.95%，每线程寄存器从 41 增至 77，均未观察到寄存器溢出读写。IKET 的 writeback 区间中位数从 1,600 增至 3,008 ns，wait_acc_ready 占累计轨道时间从 75.3% 降至 69.0%。不同 warp 的时间可重叠，不能把区间缩短或占比变化直接折算为整体收益。性能结论采用同批 CUDA Event 结果。

| 实验 | artifacts 运行 ID |
|---|---|
| 调度、缓存、写回和 K tile 初筛，含原版 NCU / IKET | `20261212T024959Z_gemm_g5_sweep_affc3166` |
| 流水写回参数筛选 | `20261212T025145Z_gemm_g5_pipe_e7e5b4e2` |
| 101 轮消融 | `20261212T025312Z_gemm_g5_finalists_5bdec80a` |
| 复测 1，含新版 NCU / IKET | `20261212T025437Z_gemm_g5_compare_24d1587e` |
| 复测 2 | `20261212T025551Z_gemm_g5_compare_68d3ccb6` |

每批的 `kernel.py` 保留当次对照配置，`source/` 保存内核及基线。复测的入口调用当前 Dense 策略，同时用固定参数编译原版。[G5 对照入口](../../modal_runner/suites/g5_compare.py) 与上述复测使用的入口相同。按[指南](../guide.md)中的 G5 命令可同时测量原版、新版和库。

## NVFP4 投影复测（Q rank 1280）

[五个场景的配对结果](../benchmarks.md)使用同批次选优后的 cuBLASLt。G4 的 K=1280 正好覆盖 5 个 K256 tile。原策略复用 G3 的 CLC 和 64 列重叠写回。保持 K 展开 5 次、静态调度和 64 列写回不变，仅关闭写回重叠，配对中位数由 54.608 降至 49.046 µs。再改为 32 列，降至 48.490 µs。这是选型批次的结果。

独立复测中，G4 的 NCU 单次耗时由首批的 50.592 降至 43.584 µs，L2 命中率从 52.2% 升至 72.5%。IKET 写回占已记录轨道累计时间从 71.7% 降至 55.1%。这些跨批次变化包含多项策略调整，无法单独归因。轨道可以重叠，占比不能当成端到端延迟占比。

G3 的配对热 Graph 略慢。双方均启动 576 个 CTA，NCU 的 long scoreboard 停顿占比分别为 71.8% 和 71.2%，单凭这项计数器无法解释差距。G6 只启动 10 个 CTA，IKET 中等待累加结果占 79.5%，但配对热 Graph 仍领先。

| 批次 | artifacts 下的运行 ID | 采集 |
|---|---|---|
| 初测 | `20261212T021247Z_gemm_dense_94f75b27` | 五场景，三组 NCU、两组 IKET |
| G4 选型 | `20261212T021855Z_gemm_g4_search_1f9c71a6` | 原实现、12 个变体及库 |
| 独立复测 | `20261212T022032Z_gemm_dense_99d1e4fa` | 五组 NCU，G3/G4/G6 IKET |

运行目录中的 `bench.json` 保存原始样本，`kernel.py` 和 `source/` 保存入口与依赖。各场景的 `profiles/` 子目录保留原始报告及解析结果。NCU 和 IKET 使用独立进程，均不计入热 Graph 耗时。

> 以下为历史实验。G4 / G6 使用旧 rank 1024，cuBLASLt 采用首选算法。

相关实现：Dense FP4 统一入口 [kernels/gemm/dense.py](../../kernels/gemm/dense.py)（策略 [lab/gemm_policy.py](../../lab/gemm_policy.py)，编译绑定 [compile.py](../../kernels/gemm/compile.py)，内核引擎 [_blackwell.py](../../kernels/gemm/_blackwell.py) + [planning.py](../../kernels/gemm/planning.py) + [epilogue.py](../../kernels/gemm/epilogue.py)）；8 专家 Grouped GEMM 入口 [grouped.py](../../kernels/gemm/grouped.py) / [integration/grouped.py](../../integration/grouped.py)。

输入采用 E2M1 与块缩放（NVFP4 为 E4M3/16，MXFP4 为 E8M0/32），FP32 累加、BF16 写回。数据沿 K 保持紧凑存储，非整除尾块由 TMA 硬件越界自动补零。

## 1. 形状分派与路径划分

[lab/gemm_policy.py](../../lab/gemm_policy.py) 根据逻辑 `(M, N, K)` 将工作负载分派到以下执行路径：

```text
                       ┌── M <= 128 (Decode 小 M / 短 K)
                       │     Swap-AB + 窄 MMA tile (128×8..64) + Non-Persistent 单 tile
                       │     短 K 常驻 SMEM + 跳过零尾块 + PDL (首次 TMA 前 wait)
(M, N, K) ─▶ policy ───┼── M > 128 (Prefill / 宽 N / Peak)
                       │     2-CTA 256×256 + 512列 TMEM 48列重叠双缓冲 (overlapping_accum)
                       │     中 K: CLC + K4 展开 + 64列流水写回 + PDL
                       │     长 K: CLC + N-major swizzle 16 + TMA L2 evict_last
                       └── M_list (8 专家 Grouped MoE)
                             Batched TMA + 128×192 CLC 动态调度 + 输出压紧
```

## 2. Decode 小 M / 短 K 路径（G1 / G2 / G6 与 7 个 Holdout）

早期版本采用固定 `128×128` 持久化调度与两阶段 Split-K（Triton 归约），在 G1（`16×5120×2304`）、G2（`128×5120×576`）、G6（`16×1024×5120`）的 NVFP4 冷轮转下分别为 cuBLASLt 的 **0.747× / 0.810× / 0.918×**。主要瓶颈包括：`tcgen05` 1-CTA 固定 `MMA_M=128` 导致的零行填充、40 CTA 造成的 SM 欠载（B200 共 148 SM）、二级归约 kernel 启动开销，以及短循环下持久化框架的固定成本。

当前实现引入四项改动：
1. **Swap-AB（$D^T = B A^T$）**：将 `B (N×K)` 映射到 128 对齐的 MMA M 维，将小维度 `A (M×K)` 映射到窄 MMA N 维（按 `M` 选取 `8 / 16 / 32 / 64`），消除小 M 填充开销。
2. **Non-Persistent 单 tile 分派（`one_tile=True`）**：小矩阵直接按 `blockIdx` 映射 CTA，省略持久化调度与 CLC warp；G2 由 40 CTA 提升至 80 CTA（`128×64`）。
3. **短 K 常驻 SMEM 与零尾块裁剪**：对 `K ≤ 1024` 或 `M ≤ 16, K ≤ 2304` 保留全部输入 stage 在 SMEM（`resident=True`），在 `K % 256 == 128` 时使用 `K_tile=128` 并跳过补零后的多余 MMA（`trim_k_tail=True`）。
4. **PDL（Programmatic Dependent Launch）**：允许后继启动提前初始化 CTA，并将依赖等待置于首次 TMA 读取前；反向写入顺序测试用于验证同地址写后读语义。

NVFP4 同批对照 cuBLASLt 结果（[完整报告与 NCU][v7-report]）：

| 场景 | 逻辑形状 | 旧版 v4/v6 (`cold_slots`) | 当前 (`cold_slots`) | 当前 (`warm_graph`) | 交错热 Graph (`paired`) |
| :--- | :--- | ---: | ---: | ---: | ---: |
| G1 | 16 × 5,120 × 2,304 | 6.093 µs (0.747×) | **3.895 / 4.545 µs (1.167×)** | **2.844 / 3.274 µs (1.151×)** | 1.150× |
| G2 | 128 × 5,120 × 576 | 4.321 µs (0.810×) | **3.164 / 3.520 µs (1.112×)** | **2.511 / 2.721 µs (1.083×)** | 1.076× |
| G6 | 16 × 1,024 × 5,120 | 6.434 µs (0.918×) | **5.001 / 5.904 µs (1.181×)** | **4.179 / 4.842 µs (1.159×)** | 1.148× |
| 7 个 Holdout | M = 1, 4, 8, 32, 48, 64, 96 | 0.74×–0.81× | **1.052× – 1.206×** | **1.015× – 1.229×** | 1.029× – 1.230× |

单 Kernel NCU 实测同样体现收益：G2 为 **6.112 µs（80 CTA，43 reg/thread，L2 命中 34.3%）** 对 cuBLASLt **6.560 µs（40 CTA，255 reg/thread，L2 命中 10.4%）**；G6 为 **8.224 µs（`128×16`，26 reg/thread）** 对 cuBLASLt **9.184 µs（`128×128`，255 reg/thread）**。

## 3. Prefill / Peak 大矩阵流水线（G3 / G4 / G5）

```text
Warp 6 (CLC, rank 0) ── tile ID ──▶ TMA / MMA / Epilogue
Warp 5 (TMA Load)    GMEM A/B/SF ── TMA ──▶ SMEM[AB ring] ── mbarrier AB ready ──┐
                                                                                 ▼
Warp 4 (MMA, leader) [AB ready] ── tcgen05.cp(SF) + tcgen05.mma ──▶ TMEM[ACC]
                     [AB free]  ◀── operand read done                  │ ACC ready
                                                                       ▼
Warp 0–3 (Epilogue)  TMEM[ACC] ──▶ registers ──▶ BF16 ──▶ SMEM[sC] ── TMA store ──▶ GMEM
                     └── 读完重叠区/尾片后提前 release ACC barrier
```

- **G3（4096×4608×5120）**：`K=5,120` 仅 20 步，主循环短、易受 Epilogue 阻塞（早期 v2 IKET 等 ACC 占 **59.29%**）。使用 2-CTA `256×256 / 2×1`，将 512 列 TMEM 划分为 Slot 0 `[0..255]`、Slot 1 `[208..463]`（共享 48 列重叠区）与 SF `[464..511]`（48 列），奇偶 tile 交替逆序/正序读取，读完重叠区即提前释放 `acc_pipeline`；叠加 K4 循环展开、64 列流水写回与 PDL 后，NVFP4 冷单次 **38.912 µs**（1.001× cuBLASLt），热 Graph **33.053 vs 33.555 µs（1.015×）**。[G3 消融][g3-scan] · [历史轨迹][g3-old] · [v7 报告][v7-report]
- **G4（2048×32768×1024）**：短 K 宽 N 采用静态 2-CTA `256×256 / 2×1` + K2 展开 + PDL，NVFP4 热 Graph **38.112 vs 40.721 µs（1.068×）**；MXFP4 冷单次 **40.960 vs CUTLASS 55.360 µs（1.352×）**。[MXFP4 对照][dense]
- **G5（8192×8192×16384）**：启用 CLC、N-major swizzle 16 与内联 PTX `L2::evict_last`（矩阵 A），同批 NVFP4 NCU 显示 L2 命中率由 **73.32% 升至 85.89%**，DRAM 读取由 **611.94 MB 降至 259.42 MB**；MXFP4 专项达到 **6,859.60 TFLOP/s（标称峰值 76.2%）**，NVFP4 热 Graph 达 **1.026×** cuBLASLt。[G5 NCU][g5-ncu] · [G5 专项][g5-bench]

## 4. 8 专家 Grouped GEMM（G7）

[同批原生库对照](../benchmarks.md#g7--8-专家原生-grouped-gemm)采用 25 轮配对热 Graph。自研 NVFP4 / MXFP4 分别达到 CUTLASS 原生 Grouped 的 **1.37× / 1.48×**，FlashInfer/cuDNN 的 **2.15× / 2.15×**。自研在两个专家排列中选优，CUTLASS 固定 tile，FlashInfer 使用默认启发式。

历史逐专家对照针对 8 专家非均匀行分布（`[16, 48, 8, 128, 32, 96, 24, 64]`，共 416 行），[grouped.py](../../kernels/gemm/grouped.py) 以 Batched TMA 与 `128×192` CLC 动态调度取代 Triton v1 和逐专家循环，最后执行输出压紧。额外 Shared Wavefront 由 **388,080 降至 0**，NVFP4 热 Graph 延迟由 v1 的 **29.005 µs** 降至 **12.700 µs**（逐专家 cuBLASLt 为 **30.237 µs**，**2.381×**）。[G7 实测][g7-bench] · [G7 NCU][g7-ncu]

## 5. Roofline 定位摘要

按实测 HBM 峰值 ~7.66 TB/s 与标称 Dense FP4 9,000 TFLOP/s 估算，转折点约 **1,175 FLOP/B**。

| 场景 | 算术强度与定位 | NCU 指标摘要 |
| :--- | :--- | :--- |
| G1 / G6 / G2 | 有效逻辑强度约 **55 / 55 / 251 FLOP/B**（访存与启动延迟受限） | Swap-AB 与窄 tile 降低寄存器与无效读（G2 43 reg vs 库 255 reg，L2 命中 34.3% vs 10.4%）[v7 报告][v7-report] |
| G3 | **7,346 FLOP/B**（算力侧，短 K 依赖等待突出） | DRAM 0.61 TB/s、SM 活跃 83.9%、Tensor Active 78.9%、Long Scoreboard 72.4% [G3 NCU][g3-ncu] · [v7 报告][v7-report] |
| G5 | **5,795 FLOP/B**（算力受限） | SM 活跃 95.06%、Compute SOL 90.65%、L2 命中 85.89% [G5 NCU][g5-ncu] |
| G7 | 主 kernel 约 **178 FLOP/B**（访存与专家不均受限） | 有效带宽 3.37 TB/s、SM 活跃 62.03%、额外 Shared Wavefront `388,080 → 0` [G7 NCU][g7-ncu] |

[v7-report]: ../../artifacts/20261202T235033Z_gemm_gemm_v7_38d83f67/report.md
[dense]: ../../artifacts/20261125T103444Z_gemm_gemm_v6_c7b01d3e/bench_metrics.json
[g3-scan]: ../../artifacts/20261125T103308Z_gemm_gemm_v6_f6aca3be/bench_metrics.json
[g3-old]: ../../artifacts/20261124T003012Z_gemm_gemm_v2_f5da72d4/iket_stats.json
[g3-ncu]: ../../artifacts/20261125T103608Z_gemm_gemm_v6_b0e29674/ncu_metrics.json
[g5-ncu]: ../../artifacts/20261125T033708Z_gemm_gemm_v5_abbb1168/ncu_metrics.json
[g5-bench]: ../../artifacts/20261125T033432Z_gemm_gemm_v5_a7a270ce/bench_metrics.json
[g7-bench]: ../../artifacts/20261125T104247Z_gemm_grouped_gemm_v2_e315cdfb/bench_metrics.json
[g7-ncu]: ../../artifacts/20261125T104456Z_gemm_grouped_gemm_v2_4fbb9528/ncu_metrics.json
