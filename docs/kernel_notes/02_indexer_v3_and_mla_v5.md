# 稀疏 Indexer 与共享 latent MLA Decode 设计笔记

相关实现：[kernels/attention/indexer.py](../../kernels/attention/indexer.py)、[kernels/attention/mla_decode.py](../../kernels/attention/mla_decode.py)、[integration/decode_layer.py](../../integration/decode_layer.py)。

## 1. 稀疏 Indexer（A4 / A4_long）

Indexer 对历史候选执行 **FP8 Q × MXFP4 K**，跨 Q 头做加权 ReLU 归约并写出 FP32 分数，供后续 GPU `topk` 使用。

在 `A4_long`（`B8 · H32/1 · D128 · 65,536`）的 NCU 诊断中，v2 借紧凑 4-bit K 将 DRAM 读流量压至 **35.70 MB**（FlashInfer FP8 为 **69.30 MB**），算术强度提高至 **120 vs 62 FLOP/B**；但 Long Scoreboard 占 **54.51%**（HBM 1.33 TB/s，Tensor Active 4.28%），表明逐 tile 等待是主要开销。[同批 NCU][index-ncu] · [v3 IKET][index-iket]

```text
TMA warp   Q once ──▶ q_ready
           K + scale[n] ──▶ SMEM 3-stage ring ── k_full[n] ────────┐
            ▲ k_empty[n]                                           ▼
MMA warp    └── operand read done ◀── tcgen05.mma ──▶ TMEM ACC[n % 2]
                                                                   │ acc_full
Epilogue   acc_empty ◀── read ACC to registers ◀───────────────────┘
                         ReLU + head-weight FMA ──▶ GMEM scores
           (k_full/k_empty 与 acc_full/acc_empty 使用独立 mbarrier)
```

关键实现：
1. **原生 packed K**：通过 `tcgen05.mma.kind::mxf8f6f4` 直接消费打包 K 与块缩放，减少 HBM 流量。[PTX 与 NCU][index-ncu]
2. **CTA 内多 tile 复用 Q、权重与 TMEM**：短形状每 CTA 处理 2 tile，长形状每 CTA 处理 8 tile 并配 3 级 K 预取，长形状耗时由单 tile **26.082 µs** 降至 **10.598 µs** 再至 **9.960 µs**。[候选消融][index-tune]
3. **双 ACC 槽与提前释放**：v2 → v3 的单 CTA IKET 中位区间对比显示，等 ACC **992 → 320 ns**、等输入 **640 → 224 ns**、写回 **192 → 128 ns**。[v2 IKET][index-old] · [v3 IKET][index-iket]

| 场景 | 形状 | Indexer v3 (`cold_slots`) | 最快库对照 | 倍率 | 相对 L2 误差 |
| :--- | :--- | ---: | :--- | ---: | :--- |
| A4 | B4 · H32/1 · D128 · 16,384 | **4.183 µs** | Triton MXFP4 **5.164 µs** | 1.234× | 7.59e-08 [Events][index-events] |
| A4_long | B8 · H32/1 · D128 · 65,536 | **9.959 µs** | FlashInfer FP8 **15.741 µs** | 1.581× | 7.62e-08 [Events][index-events] |

## 2. 共享 latent MLA Decode（A3 / A4_to_A3 / A3_layer）

```text
TMA          K + Scale[n] ──▶ SMEM (4-stage ring) ── kv_full ─────┐
MMA          wait(kv_full) ──▶ QK ──▶ TMEM ── score_full ─────────┼──▶ Consumer 0 + 1
Consumers    read ──▶ score_empty ──▶ Softmax ──▶ per-V-scale FP8 P ──▶ p_full
             group 0 在 o_full[n-1] 后做 O 的在线 rescale                 │
MMA          wait(p_full) ◀──────────────────────────────────────────────┘
             PV ──▶ TMEM O ──▶ o_full / kv_empty / p_empty
Consumers    最终 O / sum ──▶ BF16；多路 Split-KV 按 partial O 与 LSE 归约
```

关键实现：
1. **共享 latent 复用 packed K**：V 复用同一份紧凑 MXFP4 K 缓存，256 通道输出分片独立完成 QK，配合双 score 槽、双 P 槽与四级 KV ring。
2. **两组 Warp 并行 V-scale FP8 打包**：两个物理 Q 半区分别打包不同 Scale 对应的 FP8 P。短版 IKET 打包耗时由 **1,056 ns 降至 736 ns**，长版 Tensor Active 由 **15.44% 升至 19.50%**。[短版 IKET][mla-short-iket] · [长版 NCU][mla-ncu]
3. **按 Batch 选择 Split-KV 与单层集成**：小 Batch 使用 4 路 Split-KV，大 Batch B64/K4096 保持单路；通过 `torch.library.custom_op` 接入可捕获 CUDA Graph 的完整单层前向。[12 点矩阵][mla-matrix] · [最终 Graph][layer] · [复测][retry] · [FLOP 口径](../../local_analysis/calc_metrics.py)

实测与瓶颈记录：

| 场景 | 边界与口径 | 自研延迟 | 库对照延迟 | 倍率 | 剖析摘要 |
| :--- | :--- | ---: | :--- | ---: | :--- |
| A3 (B64, K512) | 裸算子 · 冷单次 | **30.720 µs** | FA4 BF16 **24.672 µs** *(Cake 32.672 µs)* | 0.803× | 默认形状快于 Cake，慢于 FA4 BF16 [矩阵][mla-matrix] |
| A3 长序列 (B64, K4096) | 裸算子 · 冷单次 | **149.504 µs** | FA4 BF16 **75.680 µs** | 0.506× | IKET 显示 P 打包占 **45.95%（中位 768 ns）**，等 KV 槽 15.9%、等 QK 14.3% [NCU][mla-ncu] · [IKET][mla-iket] |
| A4→A3 (B8, 64K→512) | 稀疏链路 · 热 Graph | **106.360 µs** | FlashInfer + Top-K + FA4 **113.120 µs** | 1.064× | Indexer 收益覆盖裸 MLA 差距 [最终 Graph][layer] |
| A3_layer (B4, 4K→512) | 含投影与缓存更新 · 热 Graph | **217.840 µs** | 共享 Indexer v3 + FA4 **219.872 µs** | 1.009× | 独立复测 230.1 vs 229.1 µs，整体接近 [复测][retry] |

B64/K4096 下自研算术强度为 **375 FLOP/B**（DRAM 上界约 **2,872 TFLOP/s**），但实测仅 **225 TFLOP/s**（DRAM SOL 7.82%，Tensor Active 19.50% vs FA4 64.96%）。当前长序列受限于消费者侧的 Softmax 与逐 tile per-V-scale FP8 P 打包速度，而非 HBM 带宽。

[index-ncu]: ../../artifacts/20261125T052651Z_attn_indexer_v2_aa09ccdd/ncu_metrics.json
[index-tune]: ../../artifacts/20261125T053254Z_attn_indexer_v3_f4cbd02c/bench_metrics.json
[index-old]: ../../artifacts/20261125T052651Z_attn_indexer_v2_aa09ccdd/iket_stats.json
[index-iket]: ../../artifacts/20261125T054024Z_attn_indexer_v3_c25704f1/iket_stats.json
[index-events]: ../../artifacts/20261125T053739Z_attn_sparse_suite_v2_3d79c53b/bench_metrics.json
[mla-ncu]: ../../artifacts/20261125T111751Z_attn_mla_decode_v5_d1a79294/ncu_metrics.json
[mla-iket]: ../../artifacts/20261125T111751Z_attn_mla_decode_v5_d1a79294/iket_stats.json
[mla-short-iket]: ../../artifacts/20261125T111627Z_attn_mla_decode_v5_38971d0e/iket_stats.json
[mla-matrix]: ../../artifacts/20261125T110108Z_attn_sparse_suite_v3_cd69d14a/bench_metrics.json
[layer]: ../../artifacts/20261125T111232Z_attn_sparse_suite_v3_16b1ac5b/bench_metrics.json
[retry]: ../../artifacts/20261125T110739Z_attn_sparse_suite_v3_3f356340/bench_metrics.json
