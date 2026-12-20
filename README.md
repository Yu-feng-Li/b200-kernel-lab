# B200 Kernel Lab

用 **CuTe DSL** 在 NVIDIA B200 上优化 FP4 矩阵乘法和 FP8 稀疏注意力解码。场景参考 [DeepSeek V4.1 Flash](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/main/config.json)，采用单卡合成输入，结果仅覆盖算子和模拟注意力层。

[完整数据](docs/benchmarks.md) · [运行与复现](docs/guide.md) · [GEMM 优化](docs/kernel_notes/01_fp4_gemm_and_grouped.md) · [MLA 优化](docs/kernel_notes/02_indexer_v3_and_mla_v5.md)

## 核心结果

| 场景 | 实测表现 | 对照 |
|---|---|---|
| NVFP4 Dense GEMM | 5 个投影中 4 个更快，最高 **1.228×** | 实测选优的 cuBLASLt |
| FP4 Grouped GEMM · 8 专家 | NVFP4 **1.37×**，MXFP4 **1.48×** | CUTLASS 原生 Grouped，另测 FlashInfer/cuDNN 约 **2.15×**（专家对齐至 128 行） |
| FP8 Sparse MLA | K=512 **1.32×**，K=4096 和单层基本持平 | FlashInfer，Gaussian 输入 |
| MXFP4 Dense GEMM · 8192 × 8192 × 16384 | **6,860 TFLOPS**，标称峰值的 76.2% | 冷缓存单次，较 CUTLASS 快 17.2% |

![B200 实测看板](docs/figures/overview.png)

[查看 G7 原生库实测与对齐条件](docs/benchmarks.md#g7--8-专家原生-grouped-gemm)

## 本地看板

Python 3.11+，无需 GPU。运行后打开 [localhost:8765](http://127.0.0.1:8765/)。

```bash
python -m pip install -e .
python run.py ui
```

公开仓库附带历史批次摘要。截图中的最新复测可按[指南](docs/guide.md)在 Modal B200 上重跑。

## 许可证

本项目采用 [BSD-3-Clause](LICENSE) 许可证。基于 NVIDIA CUTLASS 示例的代码保留原版权与许可声明，详见 [GEMM 内核来源](kernels/gemm/SOURCE.md)。
