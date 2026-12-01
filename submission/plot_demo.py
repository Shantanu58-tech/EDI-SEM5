"""Generate the notebook figures from the verified GPU and service evidence."""

import json
from pathlib import Path
from zipfile import ZipFile

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DEST = Path(__file__).with_name("figures")
INK = "#192A3E"
MUTED = "#4D5C6D"
GRID = "#E3E8EE"
TEAL = "#007D78"
BLUE = "#3865BE"
GRAY = "#74859B"
VIOLET = "#8252A0"
AMBER = "#AD5628"

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                     "text.color": INK, "axes.labelcolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": MUTED,
                     "figure.facecolor": "#FFFFFF", "axes.facecolor": "#FFFFFF"})


def figure(width, height, title, subtitle):
    fig = plt.figure(figsize=(width, height))
    fig.text(.052, .957, title, fontsize=19, weight="bold", va="top")
    fig.text(.052, .884, subtitle, fontsize=10, color=MUTED, va="top")
    return fig


def save(fig, name):
    fig.savefig(DEST / name, dpi=135, facecolor=fig.get_facecolor(), metadata={"Software": "Matplotlib"})
    plt.close(fig)


def axis_style(ax, axis):
    ax.spines[:].set_visible(False)
    ax.grid(axis=axis, color=GRID, linewidth=.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)


def box(ax, x, y, w, h, title, subtitle, color, surface):
    node = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.012,rounding_size=0.017",
                          linewidth=0, facecolor=surface)
    ax.add_patch(node)
    ax.text(x + w / 2, y + h * .61, title, ha="center", va="center",
            fontsize=10, weight="bold", color=color)
    ax.text(x + w / 2, y + h * .32, subtitle, ha="center", va="center",
            fontsize=8.4, color=MUTED, linespacing=1.3)


def arrow(ax, left, right, y):
    ax.annotate("", xy=(right, y), xytext=(left, y),
                arrowprops={"arrowstyle": "->", "color": GRAY, "lw": 1.25})


def architecture():
    fig = figure(10.8, 4.15, "Two paths through the same attention block",
                 "Both accept hidden states and projection weights and return the final projected output.")
    ax = fig.add_axes([.055, .10, .89, .69])
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")
    ax.text(0, .94, "STRICT CUDA    /    ONE KERNEL LAUNCH", color=TEAL, weight="bold", fontsize=10)
    box(ax, .012, .60, .15, .25, "Input tensors", "X · Wqkv · Wo", INK, "#F0F3F6")
    box(ax, .215, .60, .57, .25, "Projection → online softmax → output projection",
        "Q/K/V and attention tiles stay in shared memory; the kernel writes Y.", TEAL, "#E2F4F0")
    box(ax, .839, .60, .148, .25, "Projected output", "Y  [B, N, E]", INK, "#F0F3F6")
    arrow(ax, .173, .203, .725)
    arrow(ax, .797, .826, .725)
    ax.text(0, .43, "TRITON COMPARISON    /    THREE MEASURED LAUNCHES", color=BLUE,
            weight="bold", fontsize=10)
    nodes = (
        ("Input tensors", "X · Wqkv · Wo", INK, "#F0F3F6"),
        ("QKV GEMM", "writes packed QKV", BLUE, "#EBF1FC"),
        ("Triton attention", "writes context", BLUE, "#EBF1FC"),
        ("Output GEMM", "applies Wo", BLUE, "#EBF1FC"),
        ("Projected output", "Y  [B, N, E]", INK, "#F0F3F6"),
    )
    for i, args in enumerate(nodes):
        x = .012 + .202 * i
        box(ax, x, .08, .164, .25, *args)
        if i:
            arrow(ax, x - .028, x - .006, .205)
    save(fig, "architecture.png")


def kernel_speed(cases):
    fig = figure(10.6, 6.8, "Strict CUDA wins 7 of 10 tested workloads",
                 "End-to-end X-to-Y throughput on a Tesla T4, relative to explicit naive PyTorch.")
    ax = fig.add_axes([.23, .155, .71, .66])
    positions = np.arange(len(cases))
    ax.axvspan(.17, 1, color="#FBF2EC", zorder=0)
    for i, case in enumerate(cases):
        ratio = case["paths"]["strict"]["speedup_vs_naive"]
        ax.plot([1, ratio], [i, i], lw=2.4, solid_capstyle="round",
                color=TEAL if ratio >= 1 else AMBER, alpha=.54)
    for name, label, offset, marker, color in (
        ("strict", "Strict CUDA", 0, "o", TEAL),
        ("triton", "Triton", .20, "s", BLUE),
        ("sdpa", "PyTorch SDPA", -.20, "D", VIOLET),
    ):
        values = [c["paths"][name]["speedup_vs_naive"] for c in cases]
        ax.scatter(values, positions + offset, label=label, marker=marker, color=color,
                   s=39, edgecolors="white", linewidths=.35, zorder=4)
        if name == "strict":
            for i, ratio in enumerate(values):
                ax.annotate(f"{ratio:.2f}×", (ratio, i), xytext=(7, -2),
                            textcoords="offset points", color=INK, fontsize=8, va="center",
                            fontweight="bold")
    ax.axvline(1, color=GRAY, linewidth=1.15, linestyle="--")
    ax.set(xscale="log", xlim=(.18, 9.7), ylim=(len(cases) - .48, -.55),
           xlabel="Throughput relative to naive PyTorch  ·  1× = equal")
    ax.set_yticks(positions, [" × ".join(map(str, c["shape"])) + ("  causal" if c["causal"] else "  full")
                              for c in cases])
    ax.xaxis.set_major_locator(FixedLocator([.25, .5, 1, 2, 4, 8]))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}×"))
    ax.xaxis.set_minor_locator(NullLocator())
    axis_style(ax, "x")
    ax.legend(ncol=3, loc="lower left", bbox_to_anchor=(-.01, 1.013),
              frameon=False, borderaxespad=0, columnspacing=1.55)
    fig.text(.052, .042, "Batch × sequence length × width. Each row uses 20 warmups and 100 timed samples.",
             fontsize=8.7, color=MUTED)
    save(fig, "kernel-throughput.png")


def optimization(cases, original):
    fig = figure(10.8, 5.2, "Sharing K/V tiles cuts long-sequence latency",
                 "Previous and updated strict kernels ran sequentially on the same T4.")
    ax = fig.add_axes([.175, .16, .39, .6])
    memory = fig.add_axes([.724, .16, .229, .6])
    large = [c for c in cases if c["shape"][1] >= 257]
    labels = [f'{c["shape"][1]} tokens  ' + ("causal" if c["causal"] else "full") for c in large]
    keys = [(tuple(c["shape"]), c["causal"]) for c in large]
    old = [original[key]["paths"]["strict"]["timing"]["median_ms"] for key in keys]
    new = [c["paths"]["strict"]["timing"]["median_ms"] for c in large]
    indices = np.arange(len(labels))
    ax.barh(indices - .15, old, height=.27, color=GRAY, label="Previous")
    ax.barh(indices + .15, new, height=.27, color=TEAL, label="Updated")
    for i, (prev, current) in enumerate(zip(old, new)):
        ax.text(max(prev, current) + .075, i, f"{prev / current:.2f}×",
                va="center", fontsize=9, weight="bold")
    ax.set(yticks=indices, yticklabels=labels, xlim=(0, max(old) * 1.23), xlabel="Median latency (ms)")
    ax.invert_yaxis()
    axis_style(ax, "x")
    ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(-.02, 1), ncol=2)
    biggest = next(c for c in large if c["shape"] == [8, 512, 128] and not c["causal"])
    paths = ("naive", "triton", "strict")
    values = [biggest["paths"][p]["timing"]["peak_extra_pytorch_bytes"] / 2**20 for p in paths]
    memory.barh(range(3), values, color=[GRAY, BLUE, TEAL], height=.46)
    memory.set(yticks=range(3), yticklabels=["Naive", "Triton", "Strict"], xlim=(0, max(values) * 1.27),
               xlabel="Peak extra allocation (MiB)")
    memory.invert_yaxis()
    axis_style(memory, "x")
    for i, value in enumerate(values):
        memory.text(value + .55, i, f"{value:g}", va="center", weight="bold", fontsize=9)
    fig.text(.723, .791, "Largest full-attention case", weight="bold", fontsize=9.5)
    fig.text(.052, .042, "Allocation is measured by PyTorch at batch 8, sequence 512, width 128.",
             fontsize=8.7, color=MUTED)
    save(fig, "optimization-and-memory.png")


def service(strict, naive):
    fig = figure(10.8, 5.6, "One GPU worker behind an HTTP service",
                 "Kaggle cloud loopback test with 40 successful requests per path and four concurrent clients.")
    flow = fig.add_axes([.059, .61, .90, .21])
    flow.set(xlim=(0, 1), ylim=(0, 1))
    flow.axis("off")
    nodes = (
        ("HTTP client", "Demo or raw FP16 inputs"),
        ("FastAPI", "API key and input validation"),
        ("Bounded queue", "One inference worker"),
        ("CUDA execution", "Output plus timing metrics"),
    )
    for i, args in enumerate(nodes):
        left = .012 + i * .25
        box(flow, left, .16, .21, .66, *args, TEAL if i == 3 else INK, "#E2F4F0" if i == 3 else "#F0F3F6")
        if i:
            arrow(flow, left - .028, left - .005, .49)
    latency = fig.add_axes([.105, .156, .375, .32])
    through = fig.add_axes([.60, .156, .35, .32])
    for i, (name, sample, color) in enumerate((("Strict CUDA", strict, TEAL), ("Naive PyTorch", naive, GRAY))):
        times = sample["latency_ms"]["http_ms"]
        x = np.arange(2) + (i - .5) * .33
        heights = [times["p50"], times["p95"]]
        latency.bar(x, heights, width=.28, color=color, label=name)
        for xi, value in zip(x, heights):
            latency.text(xi, value + .18, f"{value:.2f}", ha="center", va="bottom", fontsize=8.5)
        rate = sample["aggregate_input_tokens_per_second"] / 1000
        through.barh(i, rate, height=.47, color=color)
        through.text(rate + .55, i, f"{rate:.1f}k", va="center", fontsize=9, weight="bold")
    latency.set(xticks=np.arange(2), xticklabels=["p50", "p95"], ylabel="HTTP latency (ms)", ylim=(0, 12.8))
    latency.legend(loc="lower left", bbox_to_anchor=(-.03, 1.01), ncol=2, frameon=False,
                   fontsize=8.5, columnspacing=1)
    through.set(yticks=[0, 1], yticklabels=["Strict", "Naive"], xlim=(0, 40),
                xlabel="Aggregate input tokens/sec (thousands)")
    through.invert_yaxis()
    axis_style(latency, "y")
    axis_style(through, "x")
    fig.text(.052, .040, "Synthetic requests on one cloud host. Public Internet latency and reviewer traffic remain unmeasured.",
             fontsize=8.7, color=MUTED)
    save(fig, "service-validation.png")


def main():
    DEST.mkdir(exist_ok=True)
    evidence = ROOT / "prefill-results/kaggle/optimized"
    updated = json.loads((evidence / "candidate-results.json").read_bytes())
    previous = json.loads((evidence / "original-results.json").read_bytes())
    cases = [c for c in updated["cases"] if c["phase"] == "benchmark"]
    original = {(tuple(c["shape"]), c["causal"]): c for c in previous["cases"]
                if c["phase"] == "benchmark"}
    assert updated["status"] == previous["status"] == "PASS" and len(cases) == 10
    archive = ROOT / "prefill-results/service/gpu-loopback/prefill-evidence.zip"
    with ZipFile(archive) as data:
        strict, naive = (json.loads(data.read(f"{name}.json")) for name in ("strict", "naive"))
        assert strict["successes"] == naive["successes"] == 40
    architecture()
    kernel_speed(cases)
    optimization(cases, original)
    service(strict, naive)


if __name__ == "__main__":
    main()
