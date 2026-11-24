# B200 Kernel Lab

在本机开发 CuTe DSL GEMM 和 Attention 算子，用 Modal B200 编译、校验、测速和剖析。工作负载采用固定种子的合成数据。每批产物按运行编号保存在本地，可用 FastAPI 看板查阅。

## 快速开始

本地需要 Python 3.11 或更新版本，以及已配置的 Modal 账户。CUDA、内核编译器和基线库由远端镜像提供。

```bash
python -m pip install -e .
python run.py --help
python run.py bench --op gemm --kernel kernels/gemm/gemm_v3.py --scenario all --format all --compare-v2
python run.py bench --op attn --kernel kernels/attention/mla_decode_v2.py --scenario A3
python run.py profile --op attn --kernel kernels/attention/mla_decode_v2.py --scenario A3 --tool all
python run.py ui
```

打开 [本地看板](http://127.0.0.1:8765)，用顶部下拉菜单选择批次。性能对比以 CUDA Events 为准。NCU 显示硬件计数器，IKET 提供阶段统计和官方 Perfetto 时间线。已有原始产物时，可用 `python run.py analyze artifacts/<run_id>` 重建本地摘要。

## 场景

| 编号 | 工作负载 | 参数 |
| --- | --- | --- |
| G1 | 小 M MoE Down Decode | M 16，N 5120，K 2304 |
| G2 | TP4 MoE Down，K 尾块处理 | M 128，N 5120，K 576 |
| G3 | MoE Gate/Up Prefill | M 4096，N 4608，K 5120 |
| G4 | 宽 N 投影 | M 2048，N 32768，K 1024 |
| G5 | Dense FP4 算力压力测试 | M 8192，N 8192，K 16384 |
| G6 | 窄投影 Split-K | M 16，N 1024，K 5120 |
| A1 | D128 因果 GQA Prefill | B 32，Q/KV 头 32/8，序列长 1024 |
| A2 | D512 因果 Prefill | B 2，Q/KV 头 64/64，序列长 4096 |
| A3 | D512 共享 latent Decode | B 64，Q/KV 头 64/1，512 个已选候选 |
| A4 | 长上下文 Indexer | B 4，Q/KV 头 32/1，16K 候选 |

GEMM 的推荐起点为 `gemm_v3.py`。Attention 的场景入口分别为 `mxfp4_prefill_v4.py`、`mxfp4_prefill_d512.py`、`mla_decode_v2.py` 和 `indexer_v1.py`，都在 [kernels/attention](kernels/attention) 下。A3 v2 的 bench 同批加入 v1、FA4 BF16 absorbed MLA 和 FlashInfer Cake NVFP4。

### A3 实测

| B200 同批实现 | 中位数 | 相对 FP32 的 L2 误差 |
| --- | ---: | ---: |
| CuTe DSL MLA v2 | 39.872 µs | 1.994% |
| CuTe DSL MLA v1 | 66.656 µs | 2.030% |
| FlashAttention-4 BF16 absorbed MLA | 25.600 µs | 0.217% |
| FlashInfer Cake NVFP4 | 31.712 µs | 8.821% |

v2 用两个 CTA 各负责 256 个输出通道。32-token tile 让 KV、score 和 P 都能保留两套槽位，同时将输出部分和留在 TMEM。IKET 测得 QK、PV 指令发射区间与同 CTA 的 Softmax 区间分别有 78.1%、84.4% 重叠。

## 开发与测量

1. 在 [configs](configs) 选择一个已有场景，并在 [kernels](kernels) 写一个实现 `build(case, inputs, output_dir)` 的 Python 文件。它返回无参数的 `launch()`，调用后返回输出张量。编译、预打包和工作区分配属于 `build`，实际调用时必须执行的转换属于 `launch`。
2. 跑 `bench` 进行同批数值校验和测速。可用 `build.comparisons` 注册旧版或候选。GEMM 支持用 `--scenario all --format all` 在一次调用中覆盖全场景的 MXFP4 和 NVFP4。
3. 对一项具体实现跑 `profile`。先用 NCU 看资源、访存和 warp 等待，再用 IKET 找到对应阶段。NVIDIA NCU 采集使用 kernel replay，IKET 的阶段统计以设备轨道打点为基础。

测速在校验通过后预热 4 次，随机交错采 25 个样本，每次采样在计时区间之外用 192 MiB 缓冲区冲刷缓存。GEMM 以逻辑 `2MNK` 计 FLOP，Dense FP4 峰值比例使用 9000 TFLOP/s 的标称上限。Attention 的因果场景按实际可见元素计数，Indexer 只计 QK。

GEMM 的 MXFP4 与 NVFP4 使用各自的预量化输入和参考结果。MXFP4 的同格式库基线是 CUTLASS 和 Triton，NVFP4 是 cuBLASLt。CUTLASS 的大场景测试包含 1-CTA 与 2-CTA 配置。A1、A2 的自研实现量化概率为 MXFP4，A3 将各 V 通道组的 scale 乘入 FP8 概率，并复用 QK 搬入 SMEM 的压缩 latent。完整 FP32 校验与量化路径的独立参考可分别定位精度损失。

## 目录与产物

| 位置 | 用途 |
| --- | --- |
| [run.py](run.py) 和 [configs](configs) | 命令、运行编号和场景定义 |
| [kernels](kernels) 和 [baselines](baselines) | 自研算子、输入生成、打点及库对照 |
| [modal_runner](modal_runner) | 固定镜像、B200 执行、Volume 提交和采集 |
| [local_analysis](local_analysis) 和 [dashboard](dashboard) | 指标计算、报告解析和本地看板 |
| `artifacts/<run_id>/` | 本地保留的源码快照、环境信息、导出二进制和原始报告 |

`bench.json` 存原始事件样本，`bench_metrics.json` 存统计。诊断保留 `report.ncu-rep`、`iket.pftrace`、`iket.trace.json` 以及派生的 `ncu_metrics.json`、`iket_stats.json`。远端 worker 提交到 Volume 后，由 Mac 单独下载。

上游代码和改动说明见 [GEMM 内核来源](kernels/gemm/SOURCE.md) 与 [CUTLASS 基线来源](baselines/CUTLASS.md)。
