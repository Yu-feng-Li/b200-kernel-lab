# Indexer v3 与共享 latent MLA v5

## Indexer · 如何缩短候选打分

对各候选做 FP8 Q × MXFP4 K，跨 Q 头加权 ReLU 后写 FP32 分数。`topk` 是后续 GPU 操作。A4_long 的 v2 / FlashInfer NCU 强度为 **120 / 62 FLOP/B**，HBM 吞吐约 **1.33 / 4.02 TB/s**，DRAM SOL **17.33% / 52.52%**，Tensor Active **4.28% / 7.79%**。v2 的 Long Scoreboard **54.51%**，低位宽减少流量后仍暴露逐 tile 等待。v3 的等待证据取自 IKET。 [同批 NCU][index-ncu] · [v3 IKET][index-iket]

```text
TMA warp   Q once --> q_ready
           K + scale[n] --> SMEM ring -- k_full[n] --------+
            ^ k_empty[n]                                  v
MMA warp    +-- operand read done <-- tcgen05.mma --> TMEM ACC[n % 2]
                                                          | acc_full
Epilogue   acc_empty <-- read ACC to registers <----------+
                         ReLU + head-weight FMA --> GMEM scores
            k_full / k_empty and acc_full / acc_empty use separate mbarriers
```

1. **保持 packed K。** v2 的 PTX 已有 `tcgen05.mma.kind::mxf8f6f4`，DRAM 读 **35.70 MB**，FlashInfer 的 FP8 K 路径读 **69.30 MB**。v3 保留原生 QK 与 Scale 搬运。 [PTX 与 NCU][index-ncu]
2. **在 CTA 内复用 Q、权重和 TMEM 分配。** 短形状每 CTA 两 tile，长形状八 tile。长版从单 tile **26.082** 到八 tile **10.598 µs**，再加三级 K 预取到 **9.960 µs**。 [候选消融][index-tune]
3. **双 ACC，写回提前释放。** v2→v3 的等 ACC、等输入、写回中位区间分别 **992→320、640→224、192→128 ns**。最终 A4_long 冷轮转 **9.959 µs**、FlashInfer **15.741 µs**，L2 **7.62e−8**。这是低位宽流量与流水线改进共同得到的结果。 [v2 IKET][index-old] · [v3 IKET][index-iket] · [Events][index-events]

## MLA · 压缩 KV 与 Softmax 交接

B64/K4096 的 v5 和 FA4 各发射 128 CTA。Roofline 上 v5 的 **375 FLOP/B** 对应约 **2,872 TFLOP/s** 的 DRAM 上界，NCU 实测 **225 TFLOP/s**、DRAM SOL **7.82%**。FA4 在约 **124 FLOP/B** 下实测 **536 TFLOP/s**，Tensor Active **64.96%**，v5 为 **19.50%**。v5 的 P 打包中位 **768 ns**，占 **45.95%** 已打点区间，等待 KV 槽 **15.90%**、等 QK **14.32%**。长序列的差距主要表现为逐 tile 消费速度和交接等待。 [NCU][mla-ncu] · [IKET][mla-iket]

```text
TMA          K + Scale[n] -> SMEM ---- kv_full ----+
MMA          wait(kv_full) -> QK -> TMEM -- score_full --> Consumer 0 + 1
Consumers    read -> score_empty -> Softmax -> per-V-scale FP8 P -> p_full
             group 0 corrects O after o_full[n-1]                     |
MMA          wait(p_full) <-------------------------------------------+
             PV -> TMEM O -- o_full / kv_empty / p_empty
Consumers    final O / sum -> BF16; Split-KV merges via partial O and LSE
```

1. **共享 latent 保持 KV 紧凑。** V 复用 packed K，256 通道输出分片各做一次 QK。两个 score、两个 P 槽和四级 KV ring 独立推进，`mbarrier` 控制何时归还槽。 [实现](../../kernels/attention/mla_decode_v5.py)
2. **两组 Warp 并行 V-scale 打包。** 两个物理 Q 半区产生相同逻辑分数，分头写不同 Scale 对应的 P。短版 IKET **1,056→736 ns**，长版 Tensor Active **15.44%→19.50%**。默认形状冷单次 **30.720 µs**，Cake **32.672 µs**、FA4 **24.672 µs**；同批 K4096 **149.504 / 75.680 µs**（v5 / FA4）。 [短版 IKET][mla-short-iket] · [长版 NCU][mla-ncu] · [12 点矩阵][mla-matrix]
3. **按 Batch 选 Split-KV，完整链路另测。** 小 B 可增加并行度，B64/K4096 的 2/4 路实测更慢。小 B 稀疏链路用四路，经 Indexer→Top-K→gather→MLA 后热 Graph **106.360 / 113.120 µs**。完整 B4 单层含投影和更新，FA4 共用 Indexer，最终 **217.840 / 219.872 µs**；另一批为 **230.112 / 229.088 µs**，属于同场景接近。 [最终 Graph][layer] · [复测][retry] · [FLOP 口径](../../local_analysis/calc_metrics.py)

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
