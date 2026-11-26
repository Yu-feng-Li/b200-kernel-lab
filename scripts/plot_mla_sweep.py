"""Plot cold single-call latency for the validated A3 shape matrix."""

import argparse
import json
from pathlib import Path


SERIES = {
    "sparse_suite_v3": ("MLA v5 · MXFP4 KV", "#176e8a", "o"),
    "FlashAttention-4 BF16": ("FA4 · BF16", "#a44b2b", "s"),
    "FlashInfer Cake NVFP4 KV": ("Cake · NVFP4 KV", "#6c5196", "D"),
}


def plot(source, output):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FixedLocator, ScalarFormatter

    groups = json.loads(source.read_text(encoding="utf-8"))
    measured = {
        (group["scenario"]["B"], group["scenario"]["S_kv"]): {
            row["name"]: row["timing_modes"]["cold_single"]["median_us"]
            for row in group["implementations"] if "cold_single" in row.get("timing_modes", {})
        }
        for group in groups if group["scenario"].get("sweep") == "A3_sweep"
    }
    batches = sorted({batch for batch, _ in measured})
    tokens = sorted({count for _, count in measured})
    if len(batches) != 4 or len(tokens) != 3 or len(measured) != len(batches) * len(tokens):
        raise ValueError("Expected a complete four-by-three A3_sweep benchmark artifact")

    figure, axes = plt.subplots(2, 2, figsize=(9.5, 6.7), sharex=True, sharey=True)
    figure.subplots_adjust(left=0.105, right=0.975, bottom=0.16, top=0.79, wspace=0.13, hspace=0.38)
    for ax, batch in zip(axes.flat, batches, strict=True):
        for key, (label, color, marker) in SERIES.items():
            points = [(count, measured[(batch, count)].get(key)) for count in tokens]
            available = [(count, latency) for count, latency in points if latency is not None]
            if available:
                x, y = zip(*available, strict=True)
                ax.plot(x, y, label=label, color=color, marker=marker, linewidth=2, markersize=5.5)
        ax.set_title(f"Batch {batch}", loc="left", fontsize=11, fontweight="bold", pad=7)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#e1e7ed", linewidth=0.8)
        ax.set_axisbelow(True)
        ax.set_xscale("log", base=2)
        ax.set_xticks(tokens, labels=[f"{count:,}" for count in tokens])
        ax.set_yscale("log", base=2)
        ax.yaxis.set_major_locator(FixedLocator([10, 20, 40, 80, 160]))
        ax.yaxis.set_major_formatter(ScalarFormatter())
        ax.set_ylim(8, 180)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    figure.suptitle("B200 MLA Decode by Serving Shape", fontsize=20, fontweight="bold", y=0.967)
    figure.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.905), ncols=3, frameon=False)
    figure.supylabel("Cold single-call median (µs, log scale)", x=0.02, fontsize=10)
    figure.supxlabel("Selected KV tokens", y=0.091, fontsize=10)
    figure.text(0.105, 0.035, f"{source.parent.name}  ·  Cake is available at 512 selected KV tokens.",
                fontsize=8.5, color="#4a5563")
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=160)
    plt.close(figure)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    plot(args.source, args.output)
