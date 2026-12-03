# B200 Kernel Lab

面向 NVIDIA Blackwell（B200 / SM100）的低精度算子实现、评测与 PyTorch 集成实验仓库。包含 Dense / Grouped FP4 GEMM、MXFP4 因果 Prefill、稀疏 Indexer、共享 latent MLA Decode，以及相应的多口径计时、NCU/IKET 剖析与离线分析工具。

## 范围与现状

- **Dense FP4 GEMM**（[kernels/gemm/dense.py](kernels/gemm/dense.py)）：统一支持 NVFP4 与 MXFP4。NVFP4 在 6 个主场景（G1–G6）和 7 个额外 Decode 形状（M = 1–96）上通过冷态与热 CUDA Graph 验收（1.015×–1.230× cuBLASLt NVFP4；交错热 Graph 下最低的 G3 为 0.993×–0.997×）；MXFP4 在 G5 达到 6,860 TFLOP/s（标称 9,000 TFLOP/s 的 76.2%）。
- **Grouped FP4 GEMM**（[kernels/gemm/grouped.py](kernels/gemm/grouped.py)）：面向 8 专家非均匀 MoE Decode，采用 Batched TMA 与 CLC 调度，在热 Graph 下为逐专家 cuBLASLt 循环的 2.381×。
- **稀疏 Attention 与单层集成**（[kernels/attention/](kernels/attention/)、[integration/decode_layer.py](integration/decode_layer.py)）：FP8 × MXFP4 Indexer 在 64K 上下文达到 FlashInfer FP8 的 1.581×，并与共享 latent MLA Decode 接入可捕获 CUDA Graph 的 PyTorch `custom_op` 单层前向。因果 Prefill（A1/A2）与裸 MLA（A3）当前仍慢于 FlashAttention-4 / cuDNN，性能差距及瓶颈记录在对应技术笔记中。
- **评测与分层约束**：全部实现先过数值校验再计时，支持离线复核与本地看板；客户端与远端 GPU 代码通过静态 AST 测试（[tests/test_architecture.py](tests/test_architecture.py)）保持单向依赖与零客户端 CUDA 导入。

## 基准结果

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
| A1 | B32 · H32/8 · D128 · 1,024 × 1,024 | MXFP4 QKV · FP8 P / FP8 | 冷单次 | Prefill v7 · 双 Q 头 **408.544** | FlashAttention-4 FP8 **230.496** | 0.564× | L2 1.846% / 1.842% | [数据](artifacts/20261125T113743Z_attn_mxfp4_prefill_v7_c732c61f/bench_metrics.json) |
| A1_long | B2 · H32/8 · D128 · 4,096 × 4,096 | MXFP4 QKV · FP8 P / FP8 | 冷单次 | Prefill v7 · 双 Q 头 **340.000** | FlashAttention-4 FP8 **189.472** | 0.557× | L2 1.923% / 1.920% | [数据](artifacts/20261125T113743Z_attn_mxfp4_prefill_v7_c732c61f/bench_metrics.json) |
| A2 | B2 · H64/64 · D512 · 4,096 × 4,096 | MXFP4 QKV · FP8 P / FP8 | 冷单次 | D512 Prefill v2 · 256 通道 **1,841.184** | cuDNN FP8 SDPA **1,327.104** | 0.721× | L2 2.102% / 2.177% | [数据](artifacts/20261125T112834Z_attn_prefill_suite_v2_0a4b40e1/bench_metrics.json) |
| A3 | B64 · H64/1 · D512 · 512 | FP8 Q/P · MXFP4 KV / BF16 | 冷单次 | MLA v5 **30.720** | FlashAttention-4 BF16 **24.672** | 0.803× | L2 1.994% / 0.217% | [数据](artifacts/20261125T110108Z_attn_sparse_suite_v3_cd69d14a/bench_metrics.json) |
| A4 | B4 · H32/1 · D128 · 16,384 | FP8 Q · MXFP4 K | 冷轮转 | Indexer v3 **4.183** | Triton Indexer FP8 Q × MXFP4 K **5.164** | 1.234× | L2 7.59e-08 / 8.56e-08 | [数据](artifacts/20261125T053739Z_attn_sparse_suite_v2_3d79c53b/bench_metrics.json) |
| A4_long | B8 · H32/1 · D128 · 65,536 | FP8 Q · MXFP4 K / FP8 | 冷轮转 | Indexer v3 **9.959** | FlashInfer Paged MQA FP8 **15.741** | 1.581× | L2 7.62e-08 / 2.83e-08 | [数据](artifacts/20261125T053739Z_attn_sparse_suite_v2_3d79c53b/bench_metrics.json) |
| A4_to_A3 | B8 · H64/1 · D512 · 65,536→512 · I32×128 | FP8 Indexer · MXFP4 MLA / FP8 Indexer · BF16 MLA | 热 Graph | Indexer v3 + MLA v5 **106.360** | Sparse · FlashInfer FP8 + Top-K + FA4 BF16 **113.120** | 1.064× | L2 1.812% / 0.216% | [数据](artifacts/20261125T111232Z_attn_sparse_suite_v3_16b1ac5b/bench_metrics.json) |
| A3_layer | B4 · H64/1 · D512 · 4,096→512 · I32×128 · hidden 512 | FP8 Indexer · MXFP4 MLA / FP8 Indexer · BF16 MLA | 热 Graph | 投影 + Indexer v3 + MLA v5 **217.840** | Layer · shared Indexer v3 + FA4 BF16 **219.872** | 1.009× | L2 1.883% / 0.278% | [数据](artifacts/20261125T111232Z_attn_sparse_suite_v3_16b1ac5b/bench_metrics.json) |
<!-- benchmark-results:end -->

补充说明：
- **NVFP4 多口径与泛化记录**：同批次冷轮转下，G1 / G2 / G6 分别为 cuBLASLt 的 1.167× / 1.112× / 1.181×；7 个额外 Decode 形状（`D1/D8/D32/D64/H4/H48/H96`）在冷轮转与热 Graph 下位于 1.015×–1.230×。两次独立 B200 验收均通过 32 项门槛，交错热 Graph 下 G3 为 0.997× 与 0.993×。[完整报告与 NCU](artifacts/20261202T235033Z_gemm_gemm_v7_38d83f67/report.md) · [独立复测](artifacts/20261202T235045Z_gemm_gemm_v7_1ed6e503/report.md) · [实验记录](artifacts/20261202T235033Z_gemm_gemm_v7_38d83f67/experiments.md)
- **统一入口回归**：重构后的 [kernels/gemm/dense.py](kernels/gemm/dense.py) 与冻结版在 G2/G3 的 NVFP4 与 MXFP4 四组对照中保持精度与延迟一致，cubin `.text.*` 段机器码逐字节相同。[回归数据](artifacts/20261203T002233Z_gemm_architecture_smoke_123cb6d4/bench_metrics.json)
- **Grouped 与 Attention 说明**：G7 热 Graph 计入专家输出压紧；A3 裸算子在默认形状冷单次下快于 Cake，主表取更快的 FA4 BF16 对照；整层热 Graph 差异较小，随批次存在轻微波动。[G7 三口径](artifacts/20261125T104247Z_gemm_grouped_gemm_v2_e315cdfb/bench_metrics.json) · [A3 扫描](artifacts/20261125T110108Z_attn_sparse_suite_v3_cd69d14a/bench_metrics.json) · [整层复测](artifacts/20261125T110739Z_attn_sparse_suite_v3_3f356340/bench_metrics.json) · [A3 形状扫描图](docs/figures/a3_sweep.png)

## 设计笔记与算子入口

| 模块 | 入口 | 主要实现特点 | 技术笔记 |
| :--- | :--- | :--- | :--- |
| **Dense FP4 GEMM (Decode)** | [dense.py](kernels/gemm/dense.py) · [gemm_policy.py](lab/gemm_policy.py) | Swap-AB、窄 MMA tile（`128×8..64`）、Non-Persistent 单 tile、短 K 常驻 SMEM 与尾块裁剪、PDL（首次 TMA 前等待） | [01_fp4_gemm_and_grouped.md](docs/kernel_notes/01_fp4_gemm_and_grouped.md) |
| **Dense FP4 GEMM (Prefill / Peak)** | [dense.py](kernels/gemm/dense.py) · [_blackwell.py](kernels/gemm/_blackwell.py) | 2-CTA `256×256`、512 列 TMEM 48 列重叠双缓冲、64 列流水写回、CLC 动态调度、N-major swizzle 与 TMA L2 cache hint | [01_fp4_gemm_and_grouped.md](docs/kernel_notes/01_fp4_gemm_and_grouped.md) |
| **Grouped FP4 GEMM** | [grouped.py](kernels/gemm/grouped.py) · [integration/grouped.py](integration/grouped.py) | 8 专家 Batched TMA、CLC 动态取任务与连续输出压紧 | [01_fp4_gemm_and_grouped.md](docs/kernel_notes/01_fp4_gemm_and_grouped.md) |
| **稀疏 Indexer** | [indexer.py](kernels/attention/indexer.py) | 原生 `tcgen05` FP8 Q × MXFP4 K、CTA 内多 tile 复用 Q/TMEM、双 ACC 槽提前释放 | [02_indexer_v3_and_mla_v5.md](docs/kernel_notes/02_indexer_v3_and_mla_v5.md) |
| **共享 latent MLA & 单层** | [mla_decode.py](kernels/attention/mla_decode.py) · [decode_layer.py](integration/decode_layer.py) | V 复用 packed K、双组 Warp 并行 V-scale FP8 P 打包、自适应 Split-KV、`torch.library.custom_op` 与 CUDA Graph 捕获 | [02_indexer_v3_and_mla_v5.md](docs/kernel_notes/02_indexer_v3_and_mla_v5.md) |

## 仓库结构

依赖方向严格单向分层（由 [tests/test_architecture.py](tests/test_architecture.py) 检查）：

```text
Layer 4 (CLI / 执行 / 分析)   run.py ──▶ modal_runner/ (B200 bench / NCU / IKET / suites)
                                │        local_analysis/ (离线指标与报告解析)
                                └──────▶ dashboard/ (FastAPI + ECharts) · scripts/
                                              │
Layer 3 (PyTorch 集成)        integration/ ───┘  (custom_op · sparse_pipeline · decode_layer)
                                  │
Layer 2 (库基线)              baselines/         (cuBLASLt · CUTLASS C++ · FA4 · FlashInfer · cuDNN)
                                  │
Layer 1 (GPU 算子)            kernels/           (gemm/ · attention/ · common/)
                                  │
Layer 0 (共享契约，零 CUDA)    lab/               (异常定义 · 场景配置 · 静态形状策略)
```

| 路径 | 职责 |
| :--- | :--- |
| [lab/](lab/) | 客户端与 worker 共用的无 CUDA 契约：异常、场景加载、GEMM/MLA 静态分派策略 |
| [configs/](configs/) | GEMM（G1–G7 + 7 Holdouts）与 Attention（A1–A4 / A3_layer）工作负载配置 |
| [kernels/gemm/](kernels/gemm/) | `dense.py` / `grouped.py`、`compile.py`、`planning.py`、`epilogue.py`、`split_k.py`、`_blackwell.py`（历史版本在 `legacy/`） |
| [kernels/attention/](kernels/attention/) | `indexer.py`、`mla_decode.py`、`prefill.py` 与公共布局/流水线模块（历史版本在 `legacy/`） |
| [baselines/](baselines/) | C++ `cuBLASLt` / `CUTLASS MXFP4` 封装与 FA4 / FlashInfer / cuDNN 基线适配 |
| [integration/](integration/) | PyTorch `custom_op`、FakeTensor、逐位对照与 CUDA Graph 单层验证 |
| [modal_runner/](modal_runner/) | Modal B200 镜像构建、四口径计时、NCU/IKET 采集与集成评测套件 |
| [local_analysis/](local_analysis/) & [dashboard/](dashboard/) | NCU/IKET 解析、吞吐/Roofline 计算与本地 Web 看板 |
| [tests/](tests/) & [scripts/](scripts/) | 单元测试、依赖分层守卫、表格与门禁校验脚本、绘图脚本 |

## 快速开始

### 离线复核与本地看板（无需 GPU）

需要 Python 3.11+。仓库已附带表格和笔记引用的轻量指标摘要与元数据，安装客户端依赖后即可离线复核并启动看板：

```bash
python -m pip install -e .
python run.py --help
python -m unittest discover -s tests -v
python scripts/build_readme_tables.py --check
python scripts/report_nvfp4.py --check-warm
python run.py ui   # http://127.0.0.1:8765/
```

看板支持按场景和批次浏览计时分布、NCU kernel 指标与 IKET 阶段统计；若本地已采集原始 `.ncu-rep` 或 `.pftrace`，可直接预览单 CTA 时间线或导入 Perfetto。

### Modal B200 复现

以下命令会提交远程 Modal B200 作业，产物及源码快照回传至 `artifacts/<run_id>/`：

```bash
# NVFP4 Dense GEMM 全场景 + 7 Holdouts + 同批三场景 NCU
python run.py bench --op gemm --kernel kernels/gemm/dense.py \
  --scenario G1,G2,G3,G4,G5,G6,D1,D8,D32,D64,H4,H48,H96 --format nvfp4 \
  --baseline cuBLASLt --timing graph --ncu-after G2,G3,G6
python scripts/report_nvfp4.py "artifacts/<run_id>" --check-warm

# MXFP4 / NVFP4 大矩阵对照 CUTLASS 与 cuBLASLt
python run.py bench --op gemm --kernel kernels/gemm/dense.py \
  --scenario G3,G5 --format all --timing single --baseline CUTLASS --baseline cuBLASLt

# 8 专家 Grouped FP4 GEMM
python run.py bench --op gemm --kernel integration/grouped.py \
  --scenario G7 --format nvfp4 --timing graph --baseline 'expert loop'

# Attention Prefill、稀疏解码链路与 MLA 剖析
python run.py bench --op attn --kernel kernels/attention/prefill.py \
  --scenario A1,A1_long,A2 --timing single --baseline 'FlashAttention-4 FP8' --baseline 'cuDNN FP8 SDPA'
python run.py bench --op attn --kernel modal_runner/suites/sparse_suite_v3.py \
  --scenario A4_to_A3,A3_layer --timing graph
python run.py profile --op attn --kernel kernels/attention/mla_decode.py \
  --scenario A3_v2 --tool all --profile-baseline 'FlashAttention-4 BF16'
```

## 评测协议与口径

- **计时模式**（[modal_runner/timing.py](modal_runner/timing.py)、[local_analysis/calc_metrics.py](local_analysis/calc_metrics.py)）：
  - `cold_single`：每次测量前冲刷 192 MB L2 缓存，记录单次启动耗时。
  - `cold_slots`：对短算子（< 50 µs）在同一事件区间内轮转独立输入地址至 ≥ 200 µs 后归一化，隔离 host 启动开销。
  - `warm_graph`：分别捕获固定输入的 CUDA Graph 并重放。
  - `warm_graph_paired`：自研与基线使用相同图长度，整组预热 ≥ 200 ms 后随机交错采样。
- **算术口径**：GEMM 按逻辑 `2MNK`；因果 Prefill 按真实可见 token 对；Indexer 只计 QK。
- **数值校验**（[modal_runner/worker.py](modal_runner/worker.py)、[kernels/attention/mla_reference.py](kernels/attention/mla_reference.py)）：先校验再计时。GEMM 按 `atol + rtol·|ref|` 判定；MLA 同时校验 FP32 相对 L2 ≤ 2% 及独立量化参考相对 L2 ≤ 2e−4。
- **A3 测量边界**：`A3`（含兼容别名 `A3_v2`）仅测已选 latent KV 的 MLA Decode；`A4_to_A3` 计入 Indexer、Top-K 与 gather；`A3_layer` 计入 Q/KV/O 投影与缓存更新，并让 FA4 对照共用同一 Indexer。[场景配置](configs/attn_scenarios.toml) · [库适配](baselines/attn_baselines.py)

## 许可与上游来源

- [kernels/gemm/_blackwell.py](kernels/gemm/_blackwell.py)、[planning.py](kernels/gemm/planning.py) 与 [epilogue.py](kernels/gemm/epilogue.py) 的 SM100 持久化主循环派生自 NVIDIA CUTLASS CuTe DSL 块缩放 GEMM 示例，文件内保留原始 BSD-3-Clause 许可声明；在此基础上扩展了 Swap-AB、窄 tile 非持久化分派、短 K 常驻 SMEM、PDL、64 列流水写回、CLC 调度、TMA L2 cache hint、Split-K 与 IKET 打点。CUTLASS C++ 基线同样标注上游示例与固定提交。[GEMM 来源说明](kernels/gemm/SOURCE.md) · [基线说明](baselines/CUTLASS.md)
- Grouped Batched TMA、Indexer、MLA Decode、MXFP4 Prefill、PyTorch `custom_op` 集成、计时框架及本地分析工具使用 CuTe DSL、Triton 与 PyTorch 原语构建。前端可视化使用保留许可声明的 ECharts（[ECharts 许可](dashboard/static/echarts-LICENSE.txt)）。
