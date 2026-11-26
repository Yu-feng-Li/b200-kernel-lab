# B200 Kernel Lab

面向 NVIDIA Blackwell 的低精度算子与集成实验。项目实现 Dense / Grouped FP4 GEMM、因果 Prefill、稀疏 Indexer 和共享 latent MLA Decode，并把后两者接入可捕获 CUDA Graph 的 PyTorch 单层前向。

## 核心结果

单张 B200，固定种子合成输入。每行在指定批次、逻辑形状、格式和计时模式内选最短延迟的自研候选和库对照。倍率为库延迟除以自研延迟，大于 1 表示自研更快。Attention 跨精度对照各自标注输入格式，误差按自研和库的顺序列出。G5 峰值比例以项目使用的 Dense FP4 标称 9,000 TFLOP/s 为分母。

<!-- benchmark-results:start -->
| 场景 | 逻辑形状 | 格式 · 自研 / 库 | 口径 | 自研 µs | 最快库 µs | 倍率 | 误差 · 自研 / 库 | 批次 |
| --- | --- | --- | --- | --- | --- | ---: | --- | --- |
| G1 | 16 × 5,120 × 2,304 | NVFP4 | 冷轮转 | gemm_v4 **6.093** | cuBLASLt NVFP4 **4.549** | 0.747× | MaxAbs 1 / 1 | [数据](artifacts/20261124T150958Z_gemm_gemm_v4_b9db1ff4/bench_metrics.json) |
| G2 | 128 × 5,120 × 576 | NVFP4 | 冷轮转 | gemm_v2 **4.321** | cuBLASLt NVFP4 **3.501** | 0.810× | MaxAbs 0.981 / 0.981 | [数据](artifacts/20261124T150958Z_gemm_gemm_v4_b9db1ff4/bench_metrics.json) |
| G3 | 4,096 × 4,608 × 5,120 | NVFP4 | 冷单次 | gemm_v6 **38.912** | cuBLASLt NVFP4 **38.912** | 1.000× | MaxAbs 2 / 2 | [数据](artifacts/20261125T103444Z_gemm_gemm_v6_c7b01d3e/bench_metrics.json) |
| G4 | 2,048 × 32,768 × 1,024 | MXFP4 | 冷单次 | gemm_v6 **40.960** | CUTLASS C++ MXFP4 · 1 CTA **55.360** | 1.352× | MaxAbs 0.5 / 0.5 | [数据](artifacts/20261125T103444Z_gemm_gemm_v6_c7b01d3e/bench_metrics.json) |
| G5 | 8,192 × 8,192 × 16,384 | MXFP4 | 冷单次 | gemm_v5 · CLC N sw8 **320.576** | CUTLASS C++ MXFP4 · 256×192×256 / 2×1 **375.872** | 1.172× · 峰值 76.2% | MaxAbs 1.95 / 1.95 | [数据](artifacts/20261125T033432Z_gemm_gemm_v5_a7a270ce/bench_metrics.json) |
| G6 | 16 × 1,024 × 5,120 | NVFP4 | 冷轮转 | gemm_v3 **6.434** | cuBLASLt NVFP4 **5.904** | 0.918× | MaxAbs 1.98 / 1.98 | [数据](artifacts/20261124T150958Z_gemm_gemm_v4_b9db1ff4/bench_metrics.json) |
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

G4 和 G5 在同一批 NVFP4 冷单次测试中，`gemm_v6` 的中位数也略低于 cuBLASLt。G4 为 **43.008 µs 对 45.056 µs**，G5 为 **334.816 µs 对 340.000 µs**。主表的这两行采用 MXFP4，以覆盖该格式的库对照和 G5 的峰值专项。 [同批数据](artifacts/20261125T103444Z_gemm_gemm_v6_c7b01d3e/bench_metrics.json)

G7 在热 Graph 中计入专家输出压紧。A4 短形状的最快库对照是 Triton，长形状是 FlashInfer。A3 裸算子在默认形状的冷单次口径可超过 Cake，FA4 BF16 是该批更快的库对照。整层热 Graph 的小幅领先曾随批次波动，表中保留可复现的同批结果。 [G7 三口径](artifacts/20261125T104247Z_gemm_grouped_gemm_v2_e315cdfb/bench_metrics.json) · [A3 扫描](artifacts/20261125T110108Z_attn_sparse_suite_v3_cd69d14a/bench_metrics.json) · [整层独立复测](artifacts/20261125T110739Z_attn_sparse_suite_v3_3f356340/bench_metrics.json)

## 本地复核与复现

需要 Python 3.11+。仓库附带表格和算子笔记引用的轻量指标摘要及批次元数据。安装客户端依赖后，新克隆可以直接离线运行 `--check` 并预览看板。原始 `.ncu-rep`、`.pftrace` 和大体积编译产物保存在本地的 `artifacts/<run_id>/`，也可通过复现命令生成。脚本会对缺失数据、对照口径不匹配或 README 漂移返回错误。

```bash
python -m pip install -e .
python run.py --help
python -m unittest discover -s tests -v
python scripts/build_readme_tables.py --check
python run.py ui
```

看板可按场景和时间切换批次，比较计时分布、NCU kernel 指标和 IKET 阶段统计。生成原始产物后，可下载 NCU 报告、预览单 CTA 时间线，或在 Perfetto 中查看完整轨迹。 [打开本地看板](http://127.0.0.1:8765/)

以下命令会实际提交 Modal B200 作业，用于有算力额度时复现。环境版本与工作负载参数保存在各批次的 `environment.json` 和 `plan.json` 中。

```bash
python run.py bench --op gemm --kernel kernels/gemm/gemm_v6.py \
  --scenario G3,G5 --format all --timing single --baseline CUTLASS --baseline cuBLASLt
python run.py bench --op gemm --kernel kernels/gemm/grouped_gemm_v2.py \
  --scenario G7 --format nvfp4 --timing graph --baseline 'expert loop'
python run.py bench --op attn --kernel kernels/attention/prefill_suite_v2.py \
  --scenario A1,A1_long,A2 --timing single --baseline 'FlashAttention-4 FP8' --baseline 'cuDNN FP8 SDPA'
python run.py bench --op attn --kernel kernels/attention/sparse_suite_v3.py \
  --scenario A4_to_A3,A3_layer --timing graph
python run.py profile --op attn --kernel kernels/attention/mla_decode_v5.py \
  --scenario A3_v2 --tool all --profile-baseline 'FlashAttention-4 BF16'
```

| 位置 | 工程入口 |
| --- | --- |
| [configs](configs/) 与 [run.py](run.py) | 场景、候选过滤、Modal 编译与本地回传 |
| [kernels](kernels/) 与 [baselines](baselines/) | 算子、布局、量化参考，以及 cuBLASLt、CUTLASS、FA4、FlashInfer 和 cuDNN 适配 |
| [integration](integration/) | PyTorch `custom_op`、FakeTensor、逐位对照和 CUDA Graph 重放 |
| [modal_runner](modal_runner/)、[local_analysis](local_analysis/) 与 [dashboard](dashboard/) | CUDA Events、NCU/IKET 采集、指标计算和本地交互 |

## 计时、数值与 A3 版本

- **计时。** 冷单次在计时区间前冲刷缓存，区间记录一次调用。冷轮转在同一事件区间依次运行独立地址，按调用数归一化，同组所有实现达到 200 µs 的样本目标才用于自动对照。热 Graph 重放已捕获的固定输入序列。表格直接取相应的 `timing_modes` 中位数。GEMM 按逻辑 `2MNK`，因果 Prefill 按真实可见 token 对，Indexer 的吞吐只计 QK。 [计时代码](modal_runner/timing.py) · [算术口径](local_analysis/calc_metrics.py)
- **精度。** 先用各实现声明的逐元素容差校验，再计时。MLA v5 的形状扫描同时要求 FP32 相对 L2 ≤ 2% 和独立量化参考相对 L2 ≤ 2e−4。后者独立执行 FP8 概率舍入及 Split-KV 合并，排查低精度本身的误差与实现错误。GEMM 的 MaxAbs 是误差指标，是否通过由 `atol + rtol·|ref|` 决定。 [校验器](modal_runner/remote_bench.py) · [独立参考](kernels/attention/mla_reference.py)
- **A3 测量版本。** `A3_v2`、`A3` 与原全长 ID 都解析到同一个 B64、D512、512 个已选 KV 的场景，历史文件仍用原 ID。v2 标志显式分离计时模式和双参考验证的当前比较协议。早期冷单次记录作为历史基线。旧版主中位、轮转主中位及 Graph 中位各自使用原始模式。 `A3_sweep` 继承该工作负载并扫描批大小与已选 KV 数量。 [配置](configs/attn_scenarios.toml) · [早期冷单次](artifacts/20261124T134639Z_attn_mla_decode_v2_9df14d36/bench_metrics.json) · [当前矩阵](artifacts/20261125T110108Z_attn_sparse_suite_v3_cd69d14a/bench_metrics.json)
- **A3 测量边界与库。** 裸 A3 从已选 latent KV 开始。 `A4_to_A3` 增加 Indexer、Top-K 和 gather。 `A3_layer` 再包括 Q/KV/O 投影及缓存更新，并让 FA4 对照共用同一个 Indexer。Cake 使用 BF16 Q 和 NVFP4 KV，FA4 使用 BF16 absorbed MLA。Cake 的该版本在较长 KV 形状不支持的候选保留为缺测。两条集成链路和裸算子的延迟各自比较。 [库适配](baselines/attn_baselines.py) · [整层实现](integration/decode_layer.py) · [同批集成](artifacts/20261125T111232Z_attn_sparse_suite_v3_16b1ac5b/bench_metrics.json)

[查看 A3 形状扫描图](docs/figures/a3_sweep.png) · [绘图脚本](scripts/plot_mla_sweep.py) · [精读 FP4 GEMM 与 Grouped GEMM](docs/kernel_notes/01_fp4_gemm_and_grouped.md) · [精读 Indexer 与 MLA](docs/kernel_notes/02_indexer_v3_and_mla_v5.md)

## 来源与个人贡献

`_blackwell.py` 的持久化主循环派生自 NVIDIA CUTLASS 官方 CuTe DSL 块缩放 GEMM 示例，源码保留 BSD-3-Clause 声明。基于该底座，我实现了利用 TMA 越界补零的紧凑 K 尾块处理、小矩阵 Split-K、2-CTA tile / cluster 策略、CLC 调度和 TMA cache hint，并扩展到八专家 Batched TMA、按专家大小优先排程、输出压紧和 IKET 打点。CUTLASS C++ 基线也注明上游示例和固定提交。 [底座来源](kernels/gemm/SOURCE.md) · [基线来源](baselines/CUTLASS.md)

Indexer、MLA Decode、MXFP4 Prefill、PyTorch 集成、三套计时和本地 NCU/IKET 分析由我独立编写，使用 CuTe DSL、Triton 和 PyTorch 提供的算子原语。第三方库作为显式标注的对照，前端图表采用保留许可声明的 ECharts。 [算子目录](kernels/attention/) · [整层验证](integration/test_custom_ops.py) · [ECharts 许可](dashboard/static/echarts-LICENSE.txt)
