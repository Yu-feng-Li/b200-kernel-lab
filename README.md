# B200 Kernel Lab

面向 NVIDIA Blackwell（B200 / SM100）的低精度算子实现、评测与 PyTorch 集成实验仓库，聚焦两条严格同精度对标主线：**FP4 Dense / Grouped GEMM** 与 **FP8（E4M3）稀疏 MLA 解码**（Indexer、共享 latent MLA、单层 CUDA Graph），并配套多口径计时、NCU/IKET 单循环节剖析与离线 Web 看板。

## 范围与现状

- **Dense NVFP4**（[实现](kernels/gemm/dense.py)）：按 [DeepSeek V4.1 Flash 配置](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/main/config.json) 构造五个投影形状。G1/G2 为专家下投影，G2 假设 TP4 切分 K。G3 合并 gate/up，N 为 2 × 2304。G4 / G6 为 Q 上投影和下投影，使用 rank 1280。M 为假设的 token 数，NVFP4 是实验格式，未复现整模型量化或推理吞吐。
- **Grouped FP4 GEMM**（[kernels/gemm/grouped.py](kernels/gemm/grouped.py)）：面向 8 专家非均匀 MoE Decode，采用 Batched TMA 与 CLC 调度，在热 Graph 下为逐专家 cuBLASLt 循环的 **2.381×**。
- **FP8 稀疏 MLA 解码**（[kernels/attention/](kernels/attention/)、[integration/fp8_layer.py](integration/fp8_layer.py)）：对标 FlashInfer FP8。Indexer 16K / 64K 冷轮转为 **1.046× / 0.979×**。Gaussian 输入下，配对热 Graph 的共享 latent MLA 在 K=512 达到 **1.321×**，K=4096 和单层解码与库基本持平。[设计笔记与单循环节剖析](docs/kernel_notes/02_indexer_v3_and_mla_v5.md)
- **评测与分层约束**：全部实现先过数值校验再计时，支持无 GPU 离线复核与本地看板；全仓库通过静态 AST 测试（[tests/test_architecture.py](tests/test_architecture.py)）强制保持单向依赖、零历史版本套娃引用与零客户端 CUDA 导入。

## NVFP4 核心结果

固定 32 MiB workspace，请求最多 32 个 cuBLASLt 启发式候选。各候选先对照 FP32 参考，再交错测量 15 轮，每轮 32 次热 Graph 内调用。按原始排名分别统计前 1、8、32 项中的最快有效候选。最终只用前 32 项的胜者和自研实现另测 25 轮，置信区间按轮配对重采样，仅反映本次运行内的波动。

| 场景 | 逻辑 M × N × K | 有效候选 | 自研 µs | cuBLASLt µs | 配对倍率 [95% CI] |
|---|---|---:|---:|---:|---:|
| G1 | 16 × 5120 × 2304 | 1 | 2.858 | 3.286 | 1.150× [1.150, 1.151] |
| G2 | 128 × 5120 × 576 | 1 | 2.603 | 2.859 | 1.098× [1.098, 1.098] |
| G3 | 4096 × 4608 × 5120 | 3 | 37.423 | 37.021 | 0.989× [0.985, 0.990] |
| G4 | 2048 × 32768 × 1280 | 8 | 45.670 | 50.582 | 1.108× [1.103, 1.108] |
| G6 | 16 × 1280 × 5120 | 1 | 4.149 | 5.093 | 1.228× [1.221, 1.228] |

单卡 B200，cuBLASLt 130201，批次 `20261212T022032Z_gemm_dense_99d1e4fa`。倍率为库耗时除以自研耗时。五个场景均由第 1 个候选胜出，前 8 项已覆盖全部返回结果。G1 / G6 的输入按 32 行分配，逻辑 M 为 16。G2 双方均使用 K=576。G3 本次配对比库慢约 1%。

G4 在相同 rank 1280 下测试了 12 个变体。同批配对中，改用静态 2-CTA 调度、K 循环展开 5 次和 32 列非重叠写回后，中位耗时从 58.47 降到 48.49 µs。上表为选定配置后独立运行的结果。

### G5 · NVFP4 Dense GEMM 压力测试

8192 × 8192 × 16384，FP32 累加、BF16 写回。两次独立测试各交错采样 101 轮。cuBLASLt 每次返回 7 个有效候选，均选中第 2 个。表中为配对热 Graph 中位数，倍率为对照延迟除以新版延迟。

| 批次 | 新版 µs | 原版 µs | cuBLASLt µs | 相对原版 | 相对 cuBLASLt |
|---|---:|---:|---:|---:|---:|
| 复测 1 | 419.776 | 428.016 | 432.640 | 1.020× | 1.031× |
| 复测 2 | 410.592 | 418.304 | 421.888 | 1.019× | 1.028× |

冷缓存单次中位吞吐为 6,222–6,279 TFLOPS。上述结果仅用于大矩阵压力测试，独立于五个模型投影形状。[写回消融、NCU 与 IKET](docs/kernel_notes/01_fp4_gemm_and_grouped.md)

## 附录 · 历史基准与 Attention

历史 Dense 表中的 cuBLASLt 使用默认首选算法，G4 / G6 使用旧 rank 1024。G5 为峰值压力测试，额外 Decode 形状仅作回归。G7 比较逐专家调用，未对标原生 Grouped 库。

单张 B200，固定种子合成输入。每行严格匹配同一批次、逻辑形状、格式与计时口径。倍率为 `库延迟 / 自研延迟`（大于 1.000× 表示自研耗时更短）。下表由 [scripts/build_readme_tables.py](scripts/build_readme_tables.py) 生成并通过 `--check` 防止文档漂移。

<!-- benchmark-results:start -->
| 场景 | 逻辑形状 | 格式 · 自研 / 库 | 口径 | 自研 µs | 最快库 µs | 倍率 | 误差 · 自研 / 库 | 批次 |
| --- | --- | --- | --- | --- | --- | ---: | --- | --- |
| G1 | 16 × 5,120 × 2,304 | NVFP4 | 热 Graph | gemm_v7 **2.844** | cuBLASLt NVFP4 **3.274** | 1.151× | MaxAbs 1 / 1 | [数据](artifacts/20261202T235033Z_gemm_gemm_v7_38d83f67/bench_metrics.json) |
| G2 | 128 × 5,120 × 576 | NVFP4 | 热 Graph | gemm_v7 **2.511** | cuBLASLt NVFP4 **2.721** | 1.083× | MaxAbs 0.981 / 0.981 | [数据](artifacts/20261202T235033Z_gemm_gemm_v7_38d83f67/bench_metrics.json) |
| G3 | 4,096 × 4,608 × 5,120 | NVFP4 | 热 Graph | gemm_v7 **33.053** | cuBLASLt NVFP4 **33.555** | 1.015× | MaxAbs 2 / 2 | [数据](artifacts/20261202T235033Z_gemm_gemm_v7_38d83f67/bench_metrics.json) |
| G4 | 2,048 × 32,768 × 1,024 | NVFP4 | 热 Graph | gemm_v7 **38.112** | cuBLASLt NVFP4 **40.721** | 1.068× | MaxAbs 1 / 1 | [数据](artifacts/20261202T235033Z_gemm_gemm_v7_38d83f67/bench_metrics.json) |
| G4 MX | 2,048 × 32,768 × 1,024 | MXFP4 | 冷单次 | gemm_v6 **40.960** | CUTLASS C++ MXFP4 · 1 CTA **55.360** | 1.352× | MaxAbs 0.5 / 0.5 | [数据](artifacts/20261125T103444Z_gemm_gemm_v6_c7b01d3e/bench_metrics.json) |
| G5 | 8,192 × 8,192 × 16,384 | NVFP4 | 热 Graph | gemm_v7 **359.088** | cuBLASLt NVFP4 **368.336** | 1.026× | MaxAbs 4 / 4 | [数据](artifacts/20261202T235033Z_gemm_gemm_v7_38d83f67/bench_metrics.json) |
| G5 MX | 8,192 × 8,192 × 16,384 | MXFP4 | 冷单次 | gemm_v5 · CLC N sw8 **320.576** | CUTLASS C++ MXFP4 · 256×192×256 / 2×1 **375.872** | 1.172× · 峰值 76.2% | MaxAbs 1.95 / 1.95 | [数据](artifacts/20261125T033432Z_gemm_gemm_v5_a7a270ce/bench_metrics.json) |
| G6 | 16 × 1,024 × 5,120 | NVFP4 | 热 Graph | gemm_v7 **4.179** | cuBLASLt NVFP4 **4.842** | 1.159× | MaxAbs 1.98 / 1.98 | [数据](artifacts/20261202T235033Z_gemm_gemm_v7_38d83f67/bench_metrics.json) |
| G7 | 416 × 5,120 × 2,304 · 8 专家 | NVFP4 | 热 Graph | Grouped v2 · 输入顺序 **12.700** | cuBLASLt NVFP4 · expert loop **30.237** | 2.381× | MaxAbs 1.92 / 1.92 | [数据](artifacts/20261125T104247Z_gemm_grouped_gemm_v2_e315cdfb/bench_metrics.json) |
| A4 | B4 · H32/1 · D128 · 16,384 | E4M3 Q/K · FP32 逐 token K scale / FP8 | 冷轮转 | E4M3 Indexer **5.671** | FlashInfer Paged MQA FP8 **5.933** | 1.046× | L2 2.07e-07 / 2.08e-07 | [数据](artifacts/20261203T122009Z_attn_indexer_fp8_f30484ad/bench_metrics.json) |
| A4_long | B8 · H32/1 · D128 · 65,536 | E4M3 Q/K · FP32 逐 token K scale / FP8 | 冷轮转 | E4M3 Indexer **16.062** | FlashInfer Paged MQA FP8 **15.732** | 0.979× | L2 2.46e-07 / 2.45e-07 | [数据](artifacts/20261203T122009Z_attn_indexer_fp8_f30484ad/bench_metrics.json) |
| A3 · Gaussian | B64 · H64/1 · D512 · 512 | E4M3 Q/P/KV · 单位 Q/KV scale / FP8 | 配对热 Graph | mla_fp8 **12.571** | FlashInfer FP8 latent MLA **16.612** | 1.321× | L2 1.967% / 1.965% | [数据](artifacts/20261203T134125Z_attn_mla_fp8_32fd3ce5/bench_metrics.json) |
| A3_long · Gaussian | B64 · H64/1 · D512 · 4,096 | E4M3 Q/P/KV · 单位 Q/KV scale / FP8 | 配对热 Graph | mla_fp8 **48.012** | FlashInfer FP8 latent MLA **47.856** | 0.997× | L2 1.242% / 1.263% | [数据](artifacts/20261203T233953Z_attn_mla_fp8_538ace5f/bench_metrics.json) |
| A3_layer | B4 · H64/1 · D512 · 4,096→512 · I32×128 · hidden 512 | E4M3 Indexer（逐 token K scale）· E4M3 MLA（单位 Q/KV scale） | 配对热 Graph | 融合缓存写入 + Indexer + 按索引读 MLA **53.248** | FlashInfer FP8 Indexer + FP8 MLA **53.296** | 1.001× | L2 1.174% / 1.501% | [数据](artifacts/20261203T134324Z_attn_fp8_layer_frozen_f5538a6c/bench_metrics.json) |
<!-- benchmark-results:end -->

补充说明：
- **NVFP4 多口径与泛化记录**：同批次冷轮转下，G1 / G2 / G6 分别为 cuBLASLt 的 1.167× / 1.112× / 1.181×；7 个额外 Decode 形状（`D1/D8/D32/D64/H4/H48/H96`）在冷轮转与热 Graph 下位于 1.015×–1.230×。两次独立 B200 验收均通过 32 项门槛，交错热 Graph 下 G3 为 0.997× 与 0.993×。[完整报告与 NCU](artifacts/20261202T235033Z_gemm_gemm_v7_38d83f67/report.md) · [独立复测](artifacts/20261202T235045Z_gemm_gemm_v7_1ed6e503/report.md) · [实验记录](artifacts/20261202T235033Z_gemm_gemm_v7_38d83f67/experiments.md)
- **统一入口回归**：重构后的 [kernels/gemm/dense.py](kernels/gemm/dense.py) 与冻结版在 G2/G3 的 NVFP4 与 MXFP4 四组对照中保持精度与延迟一致，cubin `.text.*` 段机器码逐字节相同。[回归数据](artifacts/20261203T002233Z_gemm_architecture_smoke_123cb6d4/bench_metrics.json)
- **MLA 精度覆盖**：裸 MLA 的 Gaussian 输入通过 FP32 和独立量化参考校验。packed 和 outlier 在少量元素上超出容差，主表仅引用 Gaussian 批次。Indexer 与整层均通过三种分布。[逐元素精度分析](docs/kernel_notes/02_indexer_v3_and_mla_v5.md#精度覆盖)
- **Attention 的计时边界**：Indexer 的 Q、K 与 scale 已就位；裸 MLA 使用预选的连续 latent cache。单层从 BF16 hidden state 开始，计入 Q/KV 投影、E4M3 缓存更新、Indexer、分页 Top-K、按索引读取 latent 的 MLA 和输出投影。两条单层路径共用投影和页表 Top-K。双方均直接读取选中的物理行。单层配对热 Graph 在 packed 和 Gaussian 上与官方持平，outlier 上官方快约 2 µs。[单循环节账本](docs/kernel_notes/02_indexer_v3_and_mla_v5.md#单循环节拆解与流水线演进)

## 设计笔记与算子入口

| 模块 | 入口 | 主要实现特点 | 技术笔记 |
| :--- | :--- | :--- | :--- |
| **Dense FP4 GEMM (Decode)** | [dense.py](kernels/gemm/dense.py) · [gemm_policy.py](lab/gemm_policy.py) | Swap-AB、窄 MMA tile（`128×8..64`）、Non-Persistent 单 tile、短 K 常驻 SMEM 与尾块裁剪、PDL（首次 TMA 前等待） | [01_fp4_gemm_and_grouped.md](docs/kernel_notes/01_fp4_gemm_and_grouped.md) |
| **Dense FP4 GEMM (Prefill / Peak)** | [dense.py](kernels/gemm/dense.py) · [_blackwell.py](kernels/gemm/_blackwell.py) | 2-CTA `256×256`、512 列 TMEM 48 列重叠双缓冲、64 列流水写回、CLC 动态调度、N-major swizzle 与 TMA L2 cache hint | [01_fp4_gemm_and_grouped.md](docs/kernel_notes/01_fp4_gemm_and_grouped.md) |
| **Grouped FP4 GEMM** | [grouped.py](kernels/gemm/grouped.py) · [integration/grouped.py](integration/grouped.py) | 8 专家 Batched TMA、CLC 动态取任务与连续输出压紧 | [01_fp4_gemm_and_grouped.md](docs/kernel_notes/01_fp4_gemm_and_grouped.md) |
| **稀疏 Indexer** | [indexer_fp8.py](kernels/attention/indexer_fp8.py) | 原生 `tcgen05` E4M3 Q × E4M3 K、FP32 逐 token 缩放、CTA 内多 tile 复用 Q/TMEM、双 ACC 槽提前释放 | [02_indexer_v3_and_mla_v5.md](docs/kernel_notes/02_indexer_v3_and_mla_v5.md) |
| **共享 latent MLA & 单层** | [mla_fp8.py](kernels/attention/mla_fp8.py) · [mla_m64.py](kernels/attention/mla_m64.py) · [fp8_layer.py](integration/fp8_layer.py) | K512 宽 PV 流水；K4096 采用真实 64 行 `tcgen05` MMA、单 CTA 叠放两个 256 列 PV 面板、双修正 Warp 组与 `Split-KV=2`；单层内置 4-loader 直接按 Top-K 索引加载并接入 `torch.library.custom_op` 与 CUDA Graph | [02_indexer_v3_and_mla_v5.md](docs/kernel_notes/02_indexer_v3_and_mla_v5.md) |

## 仓库结构

依赖方向严格单向分层（由 [tests/test_architecture.py](tests/test_architecture.py) 检查）：

```text
Layer 4 (CLI / 执行 / 分析)   run.py ──▶ modal_runner/ (B200 bench / NCU / IKET / suites)
                                │        local_analysis/ (离线指标与报告解析)
                                └──────▶ dashboard/ (FastAPI + ECharts) · scripts/
                                              │
Layer 3 (PyTorch 集成)        integration/ ───┘  (custom_ops · selection · fp8_layer)
                                  │
Layer 2 (库基线)              baselines/         (cuBLASLt · CUTLASS C++ · FA4 · FlashInfer · cuDNN)
                                  │
Layer 1 (GPU 算子)            kernels/           (gemm/ · attention/ · common/)
                                  │
Layer 0 (共享契约，零 CUDA)    lab/               (异常定义 · 场景配置 · 静态形状策略)
```

| 路径 | 职责 |
| :--- | :--- |
| [lab/](lab/) | 客户端与 worker 共用的无 CUDA 契约：异常定义、场景加载、GEMM 静态分派策略 |
| [configs/](configs/) | GEMM（G1–G7 + 7 Holdouts）与 FP8 Attention（A4 / A4_long / A3_fp8 / A3_long / A3_layer_fp8）工作负载配置 |
| [kernels/gemm/](kernels/gemm/) | `dense.py` / `grouped.py`、`compile.py`、`planning.py`、`epilogue.py`、`split_k.py`、`_blackwell.py` |
| [kernels/attention/](kernels/attention/) | `indexer_fp8.py`、`mla_fp8.py`、`mla_m64.py`、`cache_update.py` 与公共布局/参考模块 |
| [baselines/](baselines/) | C++ `cuBLASLt` / `CUTLASS MXFP4` 封装与 FA4 / FlashInfer / cuDNN 基线适配 |
| [integration/](integration/) | PyTorch `custom_op`、FakeTensor、逐位对照与 FP8 CUDA Graph 单层集成 |
| [modal_runner/](modal_runner/) | Modal B200 镜像构建、四口径计时、NCU/IKET 采集与单层评测套件 |
| [local_analysis/](local_analysis/) & [dashboard/](dashboard/) | NCU/IKET 解析、吞吐/Roofline 计算与本地 Web 看板 |
| [tests/](tests/) & [scripts/](scripts/) | 单元测试、依赖分层守卫、表格/门禁校验与离线发布检查脚本 |

## 快速开始

### 离线复核与本地看板（无需 GPU）

需要 Python 3.11+。GitHub 附带历史验收批次的轻量摘要，以下离线检查覆盖历史表格和性能门槛。新批次的原始数据及源码快照保存在本地 `artifacts/<run_id>/`，可按下方命令重新测量。看板优先展示本地已有的选优复测，缺少对应批次时回退到历史结果。

```bash
python -m pip install -e .
python run.py --help
python -m unittest discover -s tests -v
python scripts/build_readme_tables.py --check
python scripts/report_nvfp4.py --check-warm
python run.py ui   # http://127.0.0.1:8765/
```

首页聚焦展示现役主线三大分组（Dense/Grouped FP4 GEMM、Decode 泛化 Holdouts、FP8 稀疏 MLA 解码）的相对基线倍率（历史批次折叠收于底部）。进入 Bench 可切换冷轮转、原始热 Graph 与配对交错热 Graph；NCU 可对照多实现的 Roofline、硬件利用率和 Warp 停顿原因；IKET 支持按 CTA 切换、缩放多 Warp 时间轴、红边高亮 P95 长等待，并提供“聚焦稳态单循环节”一键缩放按钮。

### Modal B200 复现

以下命令会提交远程 Modal B200 作业，产物及源码快照回传至 `artifacts/<run_id>/`：

```bash
# 五个投影共用一个 B200 worker，NCU 对比胜者，IKET 采集自研流水线
python run.py bench --op gemm --scenario G1,G2,G3,G4,G6 --format nvfp4 \
  --baseline cuBLASLt --timing graph --tune-lt --ncu-after G1,G2,G3,G4,G6 --iket-after G3,G4,G6
python scripts/report_nvfp4.py "artifacts/<run_id>" --warm --check-tuned

# G5 NVFP4 独立复测，原版、新版和选优后的库各采样 101 轮
python run.py bench --op gemm --kernel modal_runner/suites/g5_compare.py --scenario G5 --format nvfp4 --baseline cuBLASLt \
  --timing graph --tune-lt --samples 101 --ncu-after G5 --iket-after G5
python scripts/report_nvfp4.py "artifacts/<run_id>" --warm --check-tuned

# MXFP4 / NVFP4 大矩阵对照 CUTLASS 与 cuBLASLt
python run.py bench --op gemm --kernel kernels/gemm/dense.py \
  --scenario G3,G5 --format all --timing single --baseline CUTLASS --baseline cuBLASLt

# 8 专家 Grouped FP4 GEMM
python run.py bench --op gemm --kernel integration/grouped.py \
  --scenario G7 --format nvfp4 --timing graph --baseline 'expert loop'

# 同精度 FP8 Indexer、MLA 与 CUDA Graph 单层
python run.py bench --op attn --kernel kernels/attention/indexer_fp8.py --scenario A4,A4_long --dist all --timing graph --baseline 'Paged MQA FP8'
python run.py bench --op attn --kernel kernels/attention/mla_fp8.py --scenario A3_fp8,A3_long --dist gaussian --timing graph --baseline 'FlashInfer FP8 latent MLA' --baseline 'FlashAttention-4 BF16'
python run.py bench --op attn --kernel modal_runner/suites/fp8_layer.py --scenario A3_layer_fp8 --dist all --timing graph
python run.py profile --op attn --kernel kernels/attention/mla_fp8.py --scenario A3_long --dist gaussian --tool all
```

## 评测协议与口径

**频率控制**　本次 Modal B200 使用动态频率。2026-12-12 的独立权限测试中，即使容器 UID 为 0，`nvidia-smi -lgc 1500,1500` 仍返回权限错误，NCU 的 `--clock-control base` 也未能锁频。项目以 `--clock-control none` 采集 NCU，性能比较优先采用同批配对热 Graph。冷态测量前后的频率快照不能代表整个测试期间的平均频率。[实测条件与限制](docs/kernel_notes/01_fp4_gemm_and_grouped.md)

- **计时模式**（[modal_runner/timing.py](modal_runner/timing.py)、[local_analysis/calc_metrics.py](local_analysis/calc_metrics.py)）：
  - `cold_single`：每次测量前冲刷 192 MB L2 缓存，记录单次启动耗时。
  - `cold_slots`：对短算子（< 50 µs）在同一事件区间内轮转独立输入地址至 ≥ 200 µs 后归一化，隔离 host 启动开销。
  - `warm_graph`：分别捕获固定输入的 CUDA Graph 并重放。
  - `warm_graph_paired`：自研与基线使用相同图长度，整组预热 ≥ 200 ms 后随机交错采样。
- **算术口径**：GEMM 按逻辑 `2MNK`；Indexer 只计 QK；MLA 按 QK 与 PV 逻辑乘加。
- **数值校验**（[modal_runner/worker.py](modal_runner/worker.py)、[kernels/attention/mla_reference.py](kernels/attention/mla_reference.py)）：先校验再计时。GEMM 按 `atol + rtol·|ref|` 判定；MLA 同时校验 FP32 相对 L2 ≤ 2% 及独立量化参考相对 L2 ≤ 2e−4。
- **A3 场景选择**：当前 FP8 主线使用命令行选择器 `A3_fp8`、`A3_long` 和 `A3_layer_fp8`。[场景配置](configs/attn_scenarios.toml)

## 许可与上游来源

- [kernels/gemm/_blackwell.py](kernels/gemm/_blackwell.py)、[planning.py](kernels/gemm/planning.py) 与 [epilogue.py](kernels/gemm/epilogue.py) 的 SM100 持久化主循环派生自 NVIDIA CUTLASS CuTe DSL 块缩放 GEMM 示例，文件内保留原始 BSD-3-Clause 许可声明；在此基础上扩展了 Swap-AB、窄 tile 非持久化分派、短 K 常驻 SMEM、PDL、64 列流水写回、CLC 调度、TMA L2 cache hint、Split-K 与 IKET 打点。CUTLASS C++ 基线同样标注上游示例与固定提交。[GEMM 来源说明](kernels/gemm/SOURCE.md) · [基线说明](baselines/CUTLASS.md)
- Grouped Batched TMA、FP8 Indexer、FP8 MLA Decode、PyTorch `custom_op` 集成、计时框架及本地分析工具使用 CuTe DSL 与 PyTorch 原语构建。前端可视化使用保留许可声明的 ECharts（[ECharts 许可](dashboard/static/echarts-LICENSE.txt)）。
