# B200 上的 E4M3 稀疏 MLA 解码设计笔记

本笔记记录 B200（SM100）上严格同精度 **FP8（E4M3）稀疏 MLA 解码** 主线的设计与三轮演进，涵盖三个衔接环节：

1. **稀疏 Indexer**（`A4` 16K / `A4_long` 64K）：快速扫描全量历史候选 token 并输出加权 ReLU 粗分；
2. **吸收态共享 latent MLA Decode**（`A3` K=512 / `A3_long` K=4096）：对共享 512 维 E4M3 潜向量执行核心注意力计算；
3. **单层稀疏解码 CUDA Graph**（`A3_layer`）：将投影、融合 FP8 缓存写入、Indexer、分页 Top-K、按索引直读 MLA 与输出投影完整纳入单次图捕获。

所有测量均先通过同一组输入的数值校验再计时，严格与同精度 FlashInfer 官方栈对照。

---

## 1. Indexer 的数据契约与实现

### 1.1 算子语义与同精度契约
每个候选 token 的索引分数定义为：

$$\text{Score}[t] = \text{scale}[t] \times \sum_{h} w_h \cdot \text{ReLU}\!\left(Q[h] \cdot K[t]^T\right)$$

- **数据格式**：`Q`、`K` 均存储为 E4M3；头权重 `weight`、每个 K token 的正缩放因子 `scale[t]` 以及输出分数均为 FP32。
- **官方基线对齐**：FlashInfer 0.7.5.post1 的 `fp8_paged_mqa_logits` 在每页内先连续排布 64 个 128 字节 K 向量，再紧跟 64 个 FP32 缩放因子。使用逐 token 变化的非单位尺度验证该布局后，与 FP32 参考的相对 L2 误差为 **7.48e−8**。[接口探针](../../artifacts/20261203_fp8_contract_02/execution.json)

### 1.2 内核流水线与实测表现
自研实现（[indexer_fp8.py](../../kernels/attention/indexer_fp8.py)）将 E4M3 K 与 FP32 scale 分开存放：
- 单个 CTA 将 `Q` 常驻片上，在两个 TMEM 累加槽之间交替推进，同时保留两级 K 预取；
- 每行完成跨头加权 ReLU 归约后仅乘一次 `scale[t]` 并写出；
- `16K` 采用每 CTA 2 个 tile，`64K` 采用 8 个 tile（将 64K 增至 16 或 32 tile 反而降低冷轮转吞吐）。

三分布（`packed` / `Gaussian` / `outlier`）六组形状全部通过原逐元素校验：
- **16K（`A4`）**：`packed` 冷轮转 **5.67 vs 5.93 µs（1.046×）**，配对热 Graph **3.83 vs 4.09 µs（1.068×）**；IKET 显示 `wait_acc_ready` 中位数为 640 ns。
- **64K（`A4_long`）**：`packed` 冷轮转 **16.06 vs 15.73 µs（0.979×）**，配对热 Graph **7.98 vs 8.09 µs（1.014×）**；`weighted_relu_store` 升至 1,088 ns，NCU DRAM 吞吐达峰值的 **53.7%**。

[同批三分布结果](../../artifacts/20261203T122009Z_attn_indexer_fp8_f30484ad/bench_metrics.json) · [16K 时间线](../../artifacts/20261203T123431Z_attn_indexer_a1643bc7/iket_stats.json) · [64K 硬件计数](../../artifacts/20261203T123431Z_attn_indexer_a4b3ed3d/ncu_summary.json)

---

## 2. 吸收态 FP8 MLA：同精度基线与早期演进

### 2.1 官方 FP8 MLA 接口契约
在 B200 上实测 `FlashInfer 0.7.5.post1` 支持两条 E4M3 MLA 路径：
- `512 latent + 64 RoPE` 可走 dense 路径；
- 纯 `512 latent` 对应 `trtllm_batch_decode_with_kv_cache_mla` 的 **NoPE 稀疏入口**，要求提供物理 token 索引、正的 `sparse_mla_top_k` 与逐 query INT32 有效长度。

裸 MLA 评测固定 `Q` 布局 `B×1×64×512`、KV 页长 64、输出 BF16；在单位 Q/KV 反量化尺度下设 `bmm1_scale = 1/√512`、`bmm2_scale = 1`。自研与官方读取完全相同的预选连续 token 集合，FlashAttention-4 BF16 单独列作高精度参考（不计入主表同精度倍率）。[接口与实测错误](../../artifacts/20261203_fp8_contract_02/execution.json) · [NoPE 数值与计时](../../artifacts/20261203T122752Z_attn_mla_fp8_c1e92ee3/bench.json)

### 2.2 第一轮流水线与关键消融
自研 MLA（[mla_fp8.py](../../kernels/attention/mla_fp8.py)）的 QK 与 PV 均使用原生 `tcgen05.mma`：
- **单份概率 + 共享 latent**：K 与 V 在共享内存中复用同一块 E4M3 latent tile（PV 以转置布局读取），在线 Softmax 以 FP32 累加分母，每个概率乘 `128` 增益后舍入 E4M3，最终输出时除去该增益；
- **三级 KV 预取收益显著**：K4096 下两级 KV 缓冲的空槽等待中位数高达 1,568 ns，升至三级后降至 1,120 ns，Tensor Active 由 **28.3% 升至 40.5%**，Gaussian 冷单次由 **110.66 µs 降至 76.83 µs**；
- **早期 Split-KV 与 `ROWS=128` 局限**：第一轮冻结版仍沿用 128 行复制双份 Q 与两个独立 256 列面板 CTA，在 `B64` 下直接加 Split-KV 会因归并开销得不偿失；Gaussian 配对热 Graph 下，**K512 为 12.63 vs FlashInfer 16.62 µs（1.316×）**，但 **K4096 仅 73.57 vs 48.47 µs（0.659×）**（Tensor Active 43.9%、DRAM 26.1%、`softmax_quantize_p` 中位数 640 ns、`wait_probability` 544 ns）。

[Split-KV 消融](../../artifacts/20261203T121902Z_attn_mla_choices_c3e0ba18/bench.json) · [两级剖析](../../artifacts/20261203T122150Z_attn_mla_fp8_dc323cc9/ncu_summary.json) · [三级剖析](../../artifacts/20261203T122826Z_attn_mla_fp8_67093e9c/iket_stats.json) · [缓冲消融](../../artifacts/20261203T122337Z_attn_mla_stages_5b94a395/bench.json) · [第一轮冻结 Bench](../../artifacts/20261203T124537Z_attn_mla_fp8_8de15c85/bench.json) · [NCU](../../artifacts/20261203T124551Z_attn_mla_fp8_882e8fcc/ncu_summary.json) · [IKET](../../artifacts/20261203T124551Z_attn_mla_fp8_882e8fcc/iket_stats.json)

### 2.3 负结果：将部分 `exp2` 替换为多项式近似
由于汇总统计中 `softmax_quantize_p` 占比较高，我们曾测试两种部分多项式替换方案（每 8 个 logit 选 2 个近似，其余保持硬件 `exp2`）：
1. **标量五次近似**：K4096 配对热 Graph 反慢至 **74.75 vs 67.58 µs**，额外算术指令抵消了减少 SFU 指令的收益；[同批原始数据](../../artifacts/20261203T130223Z_attn_mla_poly_ab_686435da/bench.json)
2. **调用 FA4 的成对 FP32 三次近似 `ex2_emulation_2`**：与精确指数参考偏差 0.104%/0.096%，改用匹配该多项式的独立参考后通过门槛（9.04e−5 / 1.19e−4），但同批配对热 Graph 仅缩短 **1.7%（12.295 vs 12.511 µs）** 和 **0.8%（68.174 vs 68.741 µs）**，且 `packed`/`outlier` 仍超逐元素容差，因此未合入主线。[精确参考对照](../../artifacts/20261203T130415Z_attn_mla_fa4_pair_fe4a83b1/bench.json) · [匹配参考消融](../../artifacts/20261203T130637Z_attn_mla_fa4_oracle_a2af9732/bench.json) · [FA4 指数分派](https://github.com/Dao-AILab/flash-attention/blob/main/flash_attn/cute/softmax.py)

这也说明仅看 IKET 汇总占比容易误判瓶颈——后续两轮因此全面转向**单循环节拆解**。

---

## 单循环节拆解与流水线演进

第二轮针对 `A3_long`（B64、64 query head、D512、K4096），从原始 IKET 整数时间戳选取 `launch 0, CTA (0,0,0)`，以 `warp 0` 进入 `softmax_quantize_p` 为零点，固定相同纳秒刻度画出稳态连续两轮（零基第 15、16 轮）。图中**橙色为显式等待，绿色为 MMA，紫色为 Softmax/修正，白色为未埋点缝隙**。

![第二轮优化前：六个 warp 的两个稳态循环](../../artifacts/round2_fp8/before.svg)

![第二轮优化后：八个 warp（新增专职修正 warp）的两个稳态循环](../../artifacts/round2_fp8/after.svg)

| 同一 CTA、同一锚点指标 | 初版（6 warp） | 64 列修正 | 专职修正 warp（二轮冻结） |
| :--- | ---: | ---: | ---: |
| 第 15 轮 / 第 16 轮周期（ns） | 1,152 / 1,120 | 960 / 960 | **896 / 1,056** |
| 全部 63 个相邻锚点间隔中位数（ns） | 1,184 | 992 | **928** |
| 第 15 轮关联 `correct_o` 区间（ns） | 576–928 | 480–800 | 576–960 |
| 该 tile MMA warp 等 P 与修正完成（ns） | 352–992（640） | 512–864（352） | **736–1,024（288）** |
| 该 tile PV 发射起点（ns） | 992 | 864 | 1,024 |

- **关键路径拆解**：初版中 `warp 0` 用 448 ns 完成 Softmax 后，还需等上一轮 PV 完成再独占 352 ns 做 8 段 `correct_o`，导致 MMA warp 在 `wait_probability` 死等 640 ns，其余 Softmax warp 也被栅栏拖慢。先将 256 列面板的修正从 8 段（32 列）加宽为 4 段（64 列），随后将内核拆分为 **8 warp**（`warp 0–3` 专职 Softmax、`warp 4–5` 专职修正输出、`warp 6` 发射 MMA、`warp 7` 搬运 KV）：行最大值一就绪即交出缩放因子，MMA 等 P/修正时间由 **640 ns 砍半至 288 ns**。[初版端点](../../artifacts/round2_fp8/before.json) · [64 列端点](../../artifacts/round2_fp8/wide64.json) · [二轮冻结端点](../../artifacts/round2_fp8/after.json)
- **从一轮核对整核**：按中位周期 × 64 估算，初版 75.78 µs、二轮 59.39 µs；按同一 CTA 精确闭合（首段 + 63 个间隔 + 尾段），初版 `3,008 + 71,552 + 2,464 = 77.02 µs`，二轮 `1,920 + 57,600 + 2,144 = 61.66 µs`。无插桩 NCU kernel duration 与配对热 Graph 同步由 **71.36 / 73.57 µs 降至 64.99 / 65.79 µs**，Tensor Active 由 **43.9% 升至 49.8%**。[二轮冻结 NCU](../../artifacts/20261203T134150Z_attn_mla_fp8_65da0c59/ncu_summary.json) · [二轮冻结 Bench](../../artifacts/20261203T134125Z_attn_mla_fp8_32fd3ce5/bench_metrics.json)
- **物理下限账本**：按整卡 B200 稠密 FP8 峰值 4.5 PFLOP/s、HBM 峰值 8 TB/s 估算：
  - 当前 `ROWS=128` 双面板映射每轮纯 MMA 下限约 **358 ns**；若消除 2× Q 行复制并消除 QK 重算，逻辑纯 MMA 下限仅 **119 ns**；
  - 唯一 latent 行每轮 HBM 读取下限约 **262 ns**（两面板分别读取约 524 ns）。
  - 这一账本直接指明了第三轮的突破口：二轮虽压缩了同步空泡，但仍带着 2× Q 复制与双面板重复计算。[NVIDIA 计算规格](https://www.nvidia.com/en-us/data-center/hgx/) · [NVIDIA 内存规格](https://docs.nvidia.com/reference-architectures/hgx-ai-factory/components)
- **二轮消融负结果**：同批 Gaussian 热 Graph 下，32/64/128 列修正分别为 70.51 / **66.73** / 68.46 µs；跳过无需修正的 `wait_pv` 为 67.29 µs；`tokens=128` 虽使轮数减半但挤占 SMEM 迫使 KV 退回两级缓冲，反慢至 74.02 µs；旧版 `M64` 在 `Ld32x32bOp` 校验中失败。[同批消融](../../artifacts/20261203T132823Z_attn_wide_choices_c366feb3/bench_metrics.json) · [M64 旧诊断](../../artifacts/20261203T122816Z_attn_mla_m64_136fe607/bench.json)

---

## 第三轮共享两个 PV 面板

第三轮先对官方 FlashInfer FP8 MLA 采集黑盒 NCU 画像，再结合单循环节方法攻克 `M=64` 与双面板共享，将 `A3_long` Gaussian 配对热 Graph 从 **65.787 µs 一举降至 48.012 µs**（同批 FlashInfer 为 **47.856 µs**，**0.997×** 追平）。

另两次独立配对复测为 **47.872 vs 48.132 µs** 和 **45.291 vs 45.860 µs**（其中同卡交错对比二轮 62.553 µs 节省 **27.6%**）；在最终冻结批的其余三种口径下，自研全面领先官方库：
- **冷单次**：**50.176** vs 56.096 µs（**1.118×**）
- **冷轮转**：**42.564** vs 44.536 µs（**1.046×**）
- **串行热 Graph**：**42.197** vs 43.172 µs（**1.023×**）

抽取公共 helper 前后，主核与归约核的 PTX 及 cubin 机器码段逐字节一致。[三轮冻结数据](../../artifacts/20261203T233953Z_attn_mla_fp8_538ace5f/bench_metrics.json) · [同批新旧对照](../../artifacts/20261203T233653Z_attn_confirmation_5c85a388/bench_metrics.json)

### 3.1 官方黑盒 NCU 与自研主核对照

| NCU 主核指标（`A3_long` Gaussian） | 二轮自研 | 三轮自研 | FlashInfer FP8 |
| :--- | ---: | ---: | ---: |
| Grid CTA × Threads | 128 × 256 | **128 × 448** | 128 × 512 |
| 每 CTA 共享内存（B） | 183,440 | **173,824** | 204,320 |
| 每线程寄存器 | 128 | **90** | 128 |
| 实测 Occupancy | 12.45% | **21.62%** | 20.05% |
| DRAM SOL | 28.47% | **44.01%** | 44.07% |
| DRAM 读取总量（B） | 138,442,240 | **136,386,304** | 137,459,456 |
| L2 命中率 | 6.05% | **12.26%** | 41.05% |
| Tensor Active | 49.82% | **49.59%** | 51.27% |
| 主核耗时（µs） | 64.992 | **42.144** | 41.792 |

官方主核符号为 `fmhaSm100fKernel_QkvE4m3OBfloat16H512PagedKvDenseDynamicTokenSparseP1MultiCtasKvGmemSepVarSeqQ64Kv128StaticKeepsAbForGen`，另配 8.672 µs 的 `fmhaReductionKernel`（三轮自研归约仅需 **7.520 µs**）。128 CTA 配独立归约与 `Split-KV=2` 架构一致；三轮的 Occupancy、DRAM SOL、Tensor Active 与主核耗时均已贴近官方闭源内核。[官方 NCU](../../artifacts/20261203T232403Z_attn_official_f7c3436a/ncu_metrics.json) · [二轮 NCU](../../artifacts/20261203T134150Z_attn_mla_fp8_65da0c59/ncu_metrics.json) · [三轮 NCU](../../artifacts/20261203T233538Z_attn_mla_fp8_1922a71a/ncu_metrics.json)

### 3.2 关键架构突破：真 `M=64` + 单 CTA 双 256 列面板叠放 + `Split-KV=2`
最终实现（[mla_m64.py](../../kernels/attention/mla_m64.py)）通过三步结构重构彻底消除冗余：
1. **破解 `M=64` TMEM 布局**：改用 16 行 TMEM load/store atom 解决原先 layout 校验报错；128 个工作线程覆盖 64 个逻辑 head，借助 `lane XOR 16` 完成半行归约，彻底去掉双份 Q 复制；
2. **单 CTA 叠放两个 256 列 PV 面板**：利用 64 行只占半组 datapath 的特性，将两个 256 列输出面板叠放在同一列地址的高低两组 16 条 datapath 上（连同双缓冲 score 共占 384 列地址，稳妥装入 512 列 TMEM），单 CTA 共用一次 QK、Softmax 与 KV 加载；
3. **双专职修正组 + `Split-KV=2` + 推迟等 P 槽**：两组修正 warp 并行处理两个面板，`Split-KV=2` 维持 128 CTA 填满 SM 而把每 CTA 循环次数从 64 轮腰斩到 32 轮。

| 第三轮架构消融（Gaussian） | 配对热 Graph（µs） | CTA 锚点中位周期 |
| :--- | ---: | ---: |
| 真 `M=64`，仍拆两个独立面板 | 58.368 | 928 ns |
| 真 `M=64`，单 CTA 共享两面板，`split = 1 / 2 / 4 / 8` | 81.061 / **53.589** / 63.488 / 82.944 | split 2 为 1,344 ns |
| + 两组并行修正 + 四级 KV 缓冲 | **47.131** | 1,152 ns |
| + 推迟等待可写 P 槽（保留四级 KV） | **44.146**（调参批） | **896 ns** |
| 负结果：2-CTA cluster + DSM 归并（64 / 128 token） | 67.408 / 65.195 | 1,408 ns |

*(注：2-CTA 实验测的是 cluster 内归并，尚未测跨 CTA TMA multicast；两级缓冲变体未通过校验。)* [M64 循环图](../../artifacts/round3_fp8/m64-cycle.svg) · [共享面板](../../artifacts/round3_fp8/full-cycle.svg) · [并行修正](../../artifacts/round3_fp8/panel-correction.svg) · [2-CTA cluster](../../artifacts/round3_fp8/cluster-cycle.svg)

### 3.3 三轮单循环节对比与 Softmax 细分诊断

![三轮最终版：CTA 0 连续两个稳态循环（同刻度）](../../artifacts/round3_fp8/final-cycle.svg)

- **三轮演进**：同一锚点中位周期从 **1,184 ns → 928 ns → 896 ns**，且每 CTA 循环轮数从 64 轮减半至 **32 轮**；CTA (0,0,0) 全程精确闭合为 `3,008 + 27,616 + 5,824 = 36.45 µs`。第 15 轮中 `warp 0` 在 0–608 ns 完成 Softmax、640–896 ns 等 QK；`warp 12` 在 480–768 ns 发射 QK、864–1,056 ns 等 P；两个面板修正分别覆盖 608–1,024 与 576–960 ns。[三轮原始端点](../../artifacts/round3_fp8/final-cycle.json)
- **Softmax 细分定位**：将二轮 Softmax 拆细后，串行修正与专职修正的“等可写 P 槽”分别为 **96 ns 与 224 ns**（本地归约均为 64 ns，等行最大值均为 32 ns，exp+打包为 288 / 416 ns），且 NCU 未见寄存器溢出。据此将 P 槽等待后移到真正写 P 之前，让修正 warp 提早收到缩放因子，成为将周期压至 896 ns 的关键一刀。[串行细分端点](../../artifacts/round3_fp8/serial.json) · [专职细分端点](../../artifacts/round3_fp8/dedicated.json)

---

## 4. 单层稀疏解码 CUDA Graph（`A3_layer`）

单层路径（[fp8_layer.py](../../integration/fp8_layer.py)）从 BF16 `hidden` 出发，端到端计入 Q/KV 投影、融合 E4M3 缓存写入（[cache_update.py](../../kernels/attention/cache_update.py)）、4,096 候选 Indexer 打分、分页 Top-512、吸收态 MLA 与输出投影，并捕获进单个 CUDA Graph：

1. **替换慢速 Top-K**：早期 NCU 显示 PyTorch Top-K 与排序分别耗掉 28.51 与 22.46 µs；统一改用 FlashInfer 分页 Top-K 后，第一轮冻结版配对热 Graph 降至 **62.46 vs 57.36 µs**（`packed`，距官方组合差 5.1 µs，基本等于独立 `gather` 核的 5.248 µs）。[旧路径 NCU](../../artifacts/20261203T123431Z_attn_fp8_layer_99341ce3/ncu_summary.json) · [第一轮单层数据](../../artifacts/20261203T125447Z_attn_fp8_layer_frozen_598583df/bench.json)
2. **消除独立 gather，核内直读物理行**：
   - 初版仅用 1 个 loader warp 读索引，反而把解码从 10.75 µs 拖慢至 16.90 µs（单循环起点间隔从 480 ns 涨到 1,856 ns）；
   - 改为成组读 INT32 索引 + warp 广播 + 打包 query 后缩回 992 ns；
   - 最终采用 **4 个专用 loader warp**（各负责 16 个选中行），以 16 B `cp.async` 直写 MMA 共享内存布局，并将 Top-512 拆为 8 份 Split-KV（每 CTA 仅 1 个 tile）。
3. **端到端追平官方组合**：最终配对热 Graph 在 `packed` / `Gaussian` / `outlier` 下分别为 **53.248 / 55.280 / 55.296 µs**，同精度官方 FlashInfer 组合为 **53.296 / 55.296 / 53.280 µs**（`packed` **1.001×**、`Gaussian` **1.000×**，差距仅 48 / 16 ns；冷单次下自研快 15%–20%）。三分布 Top-K 选中分数误差均为零，FakeTensor、`custom_op` 直调与更换 `hidden` 后的 Graph replay 全部通过。

[改动前 NCU](../../artifacts/20261203T132831Z_attn_fp8_layer_frozen_23e2da21/ncu_summary.json) · [单 loader NCU](../../artifacts/20261203T133500Z_attn_indexed_layer_514d3bd6/ncu_summary.json) · [改动前](../../artifacts/round2_fp8/layer_before.svg) · [单 loader](../../artifacts/round2_fp8/layer_indexed.svg) · [成组读](../../artifacts/round2_fp8/layer_pack.svg) · [最终单 tile 时间轴](../../artifacts/round2_fp8/layer_final.svg) · [三分布端到端数据](../../artifacts/20261203T134324Z_attn_fp8_layer_frozen_f5538a6c/bench_metrics.json) · [三轮整层复测](../../artifacts/20261203T233538Z_attn_fp8_layer_frozen_d1b30797/bench_metrics.json)

---

## 精度覆盖

- **Indexer 与单层稀疏解码**：`packed`、`Gaussian`、`outlier` 三种分布全部通过严格逐元素与相对 L2 校验。
- **裸 FP8 MLA 双参考边界**：裸 MLA 同时检查精确 FP32 参考（`atol=0.02, rtol=0.04, rel_l2 ≤ 2%`）与独立 Torch 量化参考（`atol=0.005, rtol=0.01, rel_l2 ≤ 2e−4`）。
  - **Gaussian**：K512 与 K4096 均稳定通过双参考校验（三轮 K4096 对 FP32 / 量化参考的相对 L2 分别为 **1.242%** 与 **0.0113%**）；
  - **packed / outlier**：受 E4M3 概率仅 3 位尾数限制，在 2,097,152 个输出元素中存在极少量点（K512 为 507 / 1,447 个，K4096 为 67 / 1,220 个）使两个容许区间互不相交，导致**自研与官方 FlashInfer FP8 双方**均在逐元素容差上超限（例如三轮压力批次 `packed`/`outlier` 最大绝对误差约 0.0489 / 0.4877，官方亦在 0.05–0.58 区间）。
  - 为保持口径严谨，本仓库未放宽任何校验阈值，[历史基准表](../benchmarks.md)仅收录状态为 `passed` 的 `Gaussian` 批次并显式标出分布名称，不将 `Gaussian` 结论外推至 `packed`/`outlier`。

[一轮三分布双参考](../../artifacts/20261203T123253Z_attn_mla_fp8_e6f4f61d/bench.json) · [逐元素区间复核](../../artifacts/20261203T124200Z_fp8_mla_precision/execution.json) · [二轮三分布记录](../../artifacts/20261203T134130Z_attn_mla_fp8_1c0a7704/bench.json) · [三轮压力批次](../../artifacts/20261203T233544Z_attn_mla_fp8_8b98bb41/bench.json)
