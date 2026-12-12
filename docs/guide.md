# 运行与开发指南

[项目首页](../README.md) · [基准结果](benchmarks.md)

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

看板按算子分组，点击名称或倍率可查看采样分布和基线。条形图以 1× 为分界，向右表示自研更快，向左表示对照更快。每组按数据调整横轴范围。总览只链接该批次实际采集的 NCU 和 IKET，其他批次可在详情页选择。截图来自 2026-12-12 的本地实测。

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

# 8 专家 Grouped FP4 GEMM，默认同时测 CUTLASS、FlashInfer/cuDNN 和逐专家循环
# 仅测原生分组库可追加 --baseline Grouped
python run.py bench --op gemm --kernel integration/grouped.py \
  --scenario G7 --format all --timing graph --candidate '128x192 CLC input order'

# 同精度 FP8 Indexer、MLA 与 CUDA Graph 单层
python run.py bench --op attn --kernel kernels/attention/indexer_fp8.py --scenario A4,A4_long --dist all --timing graph --baseline 'Paged MQA FP8'
python run.py bench --op attn --kernel kernels/attention/mla_fp8.py --scenario A3_fp8,A3_long --dist gaussian --timing graph --baseline 'FlashInfer FP8 latent MLA' --baseline 'FlashAttention-4 BF16'
python run.py bench --op attn --kernel modal_runner/suites/fp8_layer.py --scenario A3_layer_fp8 --dist all --timing graph
python run.py profile --op attn --kernel kernels/attention/mla_fp8.py --scenario A3_long --dist gaussian --tool all
```

## 设计笔记与算子入口

| 模块 | 入口 | 主要实现特点 | 技术笔记 |
| :--- | :--- | :--- | :--- |
| **Dense FP4 GEMM (Decode)** | [dense.py](../kernels/gemm/dense.py) · [gemm_policy.py](../lab/gemm_policy.py) | Swap-AB、窄 MMA tile（`128×8..64`）、Non-Persistent 单 tile、短 K 常驻 SMEM 与尾块裁剪、PDL（首次 TMA 前等待） | [01_fp4_gemm_and_grouped.md](../docs/kernel_notes/01_fp4_gemm_and_grouped.md) |
| **Dense FP4 GEMM (Prefill / Peak)** | [dense.py](../kernels/gemm/dense.py) · [_blackwell.py](../kernels/gemm/_blackwell.py) | 2-CTA `256×256`、512 列 TMEM 48 列重叠双缓冲、64 列流水写回、CLC 动态调度、N-major swizzle 与 TMA L2 cache hint | [01_fp4_gemm_and_grouped.md](../docs/kernel_notes/01_fp4_gemm_and_grouped.md) |
| **Grouped FP4 GEMM** | [grouped.py](../kernels/gemm/grouped.py) · [integration/grouped.py](../integration/grouped.py) | 8 专家 Batched TMA、CLC 动态取任务与连续输出压紧 | [01_fp4_gemm_and_grouped.md](../docs/kernel_notes/01_fp4_gemm_and_grouped.md) |
| **稀疏 Indexer** | [indexer_fp8.py](../kernels/attention/indexer_fp8.py) | 原生 `tcgen05` E4M3 Q × E4M3 K、FP32 逐 token 缩放、CTA 内多 tile 复用 Q/TMEM、双 ACC 槽提前释放 | [02_indexer_v3_and_mla_v5.md](../docs/kernel_notes/02_indexer_v3_and_mla_v5.md) |
| **共享 latent MLA & 单层** | [mla_fp8.py](../kernels/attention/mla_fp8.py) · [mla_m64.py](../kernels/attention/mla_m64.py) · [fp8_layer.py](../integration/fp8_layer.py) | K512 宽 PV 流水；K4096 采用真实 64 行 `tcgen05` MMA、单 CTA 叠放两个 256 列 PV 面板、双修正 Warp 组与 `Split-KV=2`；单层内置 4-loader 直接按 Top-K 索引加载并接入 `torch.library.custom_op` 与 CUDA Graph | [02_indexer_v3_and_mla_v5.md](../docs/kernel_notes/02_indexer_v3_and_mla_v5.md) |

## 仓库结构与依赖分层

依赖方向严格单向分层（由 [tests/test_architecture.py](../tests/test_architecture.py) 检查）：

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
| [lab/](../lab/) | 客户端与 worker 共用的无 CUDA 契约：异常定义、场景加载、GEMM 静态分派策略 |
| [configs/](../configs/) | GEMM（G1–G7 + 7 Holdouts）与 FP8 Attention（A4 / A4_long / A3_fp8 / A3_long / A3_layer_fp8）工作负载配置 |
| [kernels/gemm/](../kernels/gemm/) | `dense.py` / `grouped.py`、`compile.py`、`planning.py`、`epilogue.py`、`split_k.py`、`_blackwell.py` |
| [kernels/attention/](../kernels/attention/) | `indexer_fp8.py`、`mla_fp8.py`、`mla_m64.py`、`cache_update.py` 与公共布局/参考模块 |
| [baselines/](../baselines/) | C++ `cuBLASLt` / `CUTLASS MXFP4` 封装与 FA4 / FlashInfer / cuDNN 基线适配 |
| [integration/](../integration/) | PyTorch `custom_op`、FakeTensor、逐位对照与 FP8 CUDA Graph 单层集成 |
| [modal_runner/](../modal_runner/) | Modal B200 镜像构建、四口径计时、NCU/IKET 采集与单层评测套件 |
| [local_analysis/](../local_analysis/) & [dashboard/](../dashboard/) | NCU/IKET 解析、吞吐/Roofline 计算与本地 Web 看板 |
| [tests/](../tests/) & [scripts/](../scripts/) | 单元测试、依赖分层守卫、表格/门禁校验与离线发布检查脚本 |

## 许可与上游来源

- [kernels/gemm/_blackwell.py](../kernels/gemm/_blackwell.py)、[planning.py](../kernels/gemm/planning.py) 与 [epilogue.py](../kernels/gemm/epilogue.py) 的 SM100 持久化主循环派生自 NVIDIA CUTLASS CuTe DSL 块缩放 GEMM 示例，文件内保留原始 BSD-3-Clause 许可声明；在此基础上扩展了 Swap-AB、窄 tile 非持久化分派、短 K 常驻 SMEM、PDL、64 列流水写回、CLC 调度、TMA L2 cache hint、Split-K 与 IKET 打点。CUTLASS C++ 基线同样标注上游示例与固定提交。[GEMM 来源说明](../kernels/gemm/SOURCE.md) · [基线说明](../baselines/CUTLASS.md)
- Grouped Batched TMA、FP8 Indexer、FP8 MLA Decode、PyTorch `custom_op` 集成、计时框架及本地分析工具使用 CuTe DSL 与 PyTorch 原语构建。前端可视化使用保留许可声明的 ECharts（[ECharts 许可](../dashboard/static/echarts-LICENSE.txt)）。
