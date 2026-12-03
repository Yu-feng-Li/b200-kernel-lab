"""Host-side admission for MLA tiles. This module has no CUDA dependencies."""

SM100_SMEM_LIMIT_BYTES = 228 * 1024


def decode_resources(seq, *, tokens, kv_stages, splits):
    if tokens not in (32, 64) or kv_stages < 2 or splits not in (1, 2, 4, 8):
        raise ValueError("MLA requires KV tiles of 32/64, at least two KV stages and 1/2/4/8 splits")
    if seq <= 0 or seq % (tokens * splits):
        raise ValueError("Every split must own complete KV tiles")
    p_stages = 2 if tokens == 32 else 1
    # Includes a conservative allowance for query and unit scales, alignment and barriers.
    estimate = 70 * 1024 + kv_stages * (tokens * 512 + 2048) + p_stages * 128 * tokens * 8
    if estimate > SM100_SMEM_LIMIT_BYTES:
        raise ValueError(f"Estimated SMEM {estimate} exceeds the SM100 per-CTA limit")
    return dict(
        kv_tokens_per_tile=tokens, kv_stages=kv_stages, score_stages=2,
        probability_stages=p_stages, splits=splits, smem_estimate_bytes=estimate,
    )


def sweep_splits(case):
    if case.get("sweep"):
        if case["B"] == 8 and case["S_kv"] == 2048:
            return 4
        return 8 if case["B"] <= 8 else 2 if case["B"] <= 32 else 1
    return 1
