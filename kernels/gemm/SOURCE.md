# GEMM 内核来源与模块职责

## 上游派生说明（BSD-3-Clause）

`kernels/gemm/_blackwell.py`、`planning.py` 与 `epilogue.py` 中的 SM100 持久化 block-scaled GEMM 底座派生自 NVIDIA CUTLASS 官方 CuTe DSL 示例：

- **上游文件**：[`examples/python/CuTeDSL/cute/blackwell/kernel/blockscaled_gemm/dense_blockscaled_gemm_persistent.py`](https://github.com/NVIDIA/cutlass/blob/db1c288993354c88e551c40c19a8fb93a774a241/examples/python/CuTeDSL/cute/blackwell/kernel/blockscaled_gemm/dense_blockscaled_gemm_persistent.py)
- **固定提交**：`db1c288993354c88e551c40c19a8fb93a774a241`
- **许可保留**：派生文件均保留原始 NVIDIA 版权与 BSD-3-Clause 声明。

## 模块分工

| 文件 | 来源 | 职责与扩展 |
| :--- | :--- | :--- |
| `_blackwell.py` | 派生并扩展 | SM100 设备主循环；扩展 Swap-AB、PDL（首次 TMA 前 wait）、Non-Persistent 单 tile、短 K 常驻 SMEM 与零尾块跳过、64 列流水写回、CLC 调度、内联 PTX TMA L2 cache hint、Split-K 与 IKET 打点 |
| `planning.py` | 派生并扩展 | Pipeline stage、Launch Grid、TMEM 重叠双缓冲与容量计算 |
| `epilogue.py` | 派生并扩展 | TMA 与寄存器直写 Epilogue 切片辅助 |
| `compile.py` | 独立实现 | 物理布局绑定、CuTe 编译封装与 `with_inputs` 复用协议 |
| `dense.py` | 独立实现 | NVFP4 / MXFP4 Dense GEMM 统一入口（读取 `lab/gemm_policy.py`） |
| `split_k.py` | 独立实现 | 窄矩阵 Split-K Triton 归约与输入复用绑定 |
| `grouped.py` | 独立实现 | 8 专家 Batched TMA + CLC 持久化 MoE Grouped GEMM 与输出压紧 |
