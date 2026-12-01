"""
plot_results.py

Turns ablation_results.csv into the figures the report/paper needs. This is
the benchmark plots described in PROJECT_REFERENCE.md.

Run: python plot_results.py
Input:  ablation_results.csv (produced by ablation_study.py)
Output: plots/*.png

Requires matplotlib + pandas (see requirements.txt). If they are missing the
script prints the pip command instead of failing with a traceback.
"""

import csv
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
CSV_PATH = os.path.join(HERE, "ablation_results.csv")
PLOT_DIR = os.path.join(HERE, "plots")

# Group "triton_sparse_w128_g32" under a stable display name, keep others as-is.
_LABELS = {
    "sdpa_fp16": "SDPA (fp16)",
    "triton_dense_fp16": "Triton dense",
    "triton_int8": "Triton INT8",
    "triton_sparse_w128_g32": "Triton sparse",
    "decode_unfused_qkv_sdpa": "Decode unfused (proj+SDPA)",
    "decode_fused_qkv": "Decode fused (QKV+attn)",
}


def _load():
    try:
        import pandas as pd
    except ImportError:
        print("plot_results.py needs pandas and matplotlib:")
        print("    pip install pandas matplotlib")
        sys.exit(2)

    if not os.path.exists(CSV_PATH):
        print(f"No {CSV_PATH} found. Run `python ablation_study.py` first "
              "(needs a CUDA GPU).")
        sys.exit(2)

    df = pd.read_csv(CSV_PATH)
    # OOM rows have string values in numeric columns; drop them for plotting
    # but keep the fact in the console summary.
    numeric = df[pd.to_numeric(df["latency_ms"], errors="coerce").notna()].copy()
    for col in ("seq_len", "latency_ms", "tflops", "peak_mem_mb",
                "mean_abs_err_vs_fp16_sdpa"):
        if col in numeric:
            numeric[col] = pd.to_numeric(numeric[col], errors="coerce")
    dropped = len(df) - len(numeric)
    if dropped:
        print(f"note: {dropped} OOM row(s) excluded from plots")
    numeric["label"] = numeric["variant"].map(lambda v: _LABELS.get(v, v))
    # Older CSVs (before the decode sweep existed) have no `phase` column.
    if "phase" not in numeric.columns:
        numeric["phase"] = "prefill"
    numeric["phase"] = numeric["phase"].fillna("prefill")
    return numeric


def _plot(df, ycol, ylabel, title, fname, xlabel="sequence length"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 5))
    for label, grp in df.groupby("label"):
        grp = grp.sort_values("seq_len")
        ax.plot(grp["seq_len"], grp[ycol], marker="o", label=label)
    ax.set_xscale("log", base=2)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    out = os.path.join(PLOT_DIR, fname)
    fig.tight_layout()
    fig.savefig(out, dpi=140)
    plt.close(fig)
    print(f"wrote {out}")


def main():
    os.makedirs(PLOT_DIR, exist_ok=True)
    df = _load()
    if df.empty:
        print("No numeric rows to plot.")
        return

    prefill = df[df["phase"] != "decode"]
    decode = df[df["phase"] == "decode"]

    if not prefill.empty:
        _plot(prefill, "latency_ms", "latency (ms)",
              "Attention latency vs sequence length (prefill)", "latency.png")
        _plot(prefill, "tflops", "achieved TFLOPS",
              "Achieved throughput vs sequence length (prefill)", "tflops.png")
        if prefill["peak_mem_mb"].notna().any():
            _plot(prefill, "peak_mem_mb", "peak memory (MB)",
                  "Peak memory vs sequence length (prefill)", "memory.png")

    # Decode-mode sweep (Gap 5) gets its own figures: its x-axis is the
    # KV-cache length, not the prefill sequence length, so mixing the two on
    # one axis would be misleading.
    if not decode.empty:
        _plot(decode, "latency_ms", "latency (ms)",
              "Decode step latency vs KV-cache length (batch=1)",
              "decode_latency.png", xlabel="KV-cache length")

    if df["mean_abs_err_vs_fp16_sdpa"].notna().any():
        # Accuracy delta is a bar chart, not a line: it does not depend on
        # sequence length in a way a line implies.
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        agg = (df.groupby("label")["mean_abs_err_vs_fp16_sdpa"]
                 .mean().sort_values())
        fig, ax = plt.subplots(figsize=(8, 5))
        agg.plot(kind="bar", ax=ax)
        ax.set_ylabel("mean |error| vs fp16 SDPA")
        ax.set_title("Accuracy delta of approximate variants (lower is better)")
        ax.grid(True, axis="y", alpha=0.3)
        out = os.path.join(PLOT_DIR, "accuracy.png")
        fig.tight_layout()
        fig.savefig(out, dpi=140)
        plt.close(fig)
        print(f"wrote {out}")

    print("\nPlots are in plots/ -- embed them in the report alongside the CSV.")


if __name__ == "__main__":
    main()
