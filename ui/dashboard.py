"""
ui/dashboard.py

Generate a single self-contained HTML report of the project's output:
  * the reference-implementation correctness checks (NumPy, always runs),
  * the sparse-attention keep-mask visualised as a heatmap,
  * an attention-weight heatmap from the CPU reference,
  * the ablation results (latency / TFLOPS / memory / accuracy) parsed from
    `ablation_results.csv` if a GPU run produced one,
  * a clear banner saying whether this report includes live GPU numbers or is
    CPU-reference-only.

Run:
    python ui/dashboard.py                 # -> ui/report.html
    python ui/dashboard.py --no-open       # don't try to open a browser
    python ui/dashboard.py --out my.html

Deliberately dependency-free: standard library + numpy only. Torch/CUDA add
extra sections but are never required.
"""

from __future__ import annotations

import argparse
import os
import sys
import webbrowser

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import numpy as np  # noqa: E402

import cpu_reference  # noqa: E402
import masks  # noqa: E402
import viz  # noqa: E402


def _gpu_status():
    """(has_torch, has_cuda, has_triton, device_name)."""
    has_torch = has_cuda = has_triton = False
    name = "none"
    try:
        import torch
        has_torch = True
        has_cuda = bool(torch.cuda.is_available())
        if has_cuda:
            name = torch.cuda.get_device_name(0)
    except Exception:
        pass
    try:
        import triton  # noqa: F401
        has_triton = True
    except Exception:
        pass
    return has_torch, has_cuda, has_triton, name


def _attention_heatmap_data(seed=0, n=48, d=32):
    """A small dense attention-probability matrix from the CPU reference."""
    rng = np.random.default_rng(seed)
    q = rng.standard_normal((1, 1, n, d), dtype=np.float32)
    k = rng.standard_normal((1, 1, n, d), dtype=np.float32)
    scale = 1.0 / np.sqrt(d)
    scores = (q[0, 0] @ k[0, 0].T) * scale
    m = scores.max(axis=-1, keepdims=True)
    e = np.exp(scores - m)
    return e / e.sum(axis=-1, keepdims=True)


def _sparse_window_stats(seq_len, window, num_global):
    """How much of the N x N matrix the sparse pattern actually keeps."""
    keep = np.asarray(masks.local_global_keep_mask(seq_len, window, num_global))
    total = keep.size
    kept = int(keep.sum())
    dense_flops = 4 * seq_len * seq_len
    per_row = np.asarray(masks.local_global_keep_mask(seq_len, window,
                                                      num_global)).sum(axis=1)
    approx = int(per_row.mean()) * seq_len
    return {
        "seq_len": seq_len, "window": window, "num_global": num_global,
        "kept": kept, "total": total, "density": kept / total,
        "dense_flops": dense_flops, "sparse_flops": approx,
        "saved_pct": (1 - approx / dense_flops) * 100 if dense_flops else 0.0,
    }


def build_html(seed=0):
    has_torch, has_cuda, has_triton, dev_name = _gpu_status()

    sections = []

    # ---- banner ----
    if has_cuda and has_triton:
        banner = (f'<div class="note">Live GPU detected: <b>{viz._esc(dev_name)}</b>. '
                  "Ablation numbers below are from a real kernel run. To exercise "
                  "the fused kernels interactively, run <code>python ui/webapp.py</code>."
                  "</div>")
    else:
        missing = []
        if not has_torch:
            missing.append("torch")
        if not has_cuda:
            missing.append("CUDA GPU")
        if not has_triton:
            missing.append("triton")
        banner = (f'<div class="note warn">CPU-reference mode: no live GPU '
                  f'available (missing {", ".join(missing)}). The correctness '
                  "checks and mask/attention visualisations below use the NumPy "
                  "reference implementations and always run. GPU sections appear "
                  "once <code>ablation_results.csv</code> exists (from "
                  "<code>python ablation_study.py</code> on the GPU box).</div>")
    sections.append(banner)

    # ---- correctness checks ----
    checks = viz.reference_checks(seed=seed)
    n_pass = sum(1 for c in checks if c["passed"])
    sections.append("<h2>1. Reference-implementation checks</h2>")
    sections.append(viz.stat_cards([
        ("Checks run", str(len(checks)), ""),
        ("Passed", f"{n_pass}/{len(checks)}", "ok" if n_pass == len(checks) else "bad"),
        ("Backend", "NumPy" + (" + torch" if has_torch else ""), ""),
        ("Live GPU", dev_name if (has_cuda and has_triton) else "no", ""),
    ]))
    sections.append(viz.checks_table(checks))

    # ---- mask visualisation ----
    sections.append("<h2>2. Sparse keep-mask (what the sparse kernel computes)</h2>")
    seq_len, window, num_global = 64, 8, 4
    lg, strict, caus = viz.mask_pattern(seq_len, window, num_global, causal=False)
    sections.append(
        '<div class="note">Each pixel is one (query, key) pair. <b>Blue</b> = kept '
        '(attended), light = masked out. Left: local window + global tokens '
        '(the sparse kernel\'s pattern). Middle: pure sliding window. Right: the '
        'same pattern with causal masking (no future keys).</div>')
    sections.append('<div class="heatmaps">'
                    + "<div>" + viz.heatmap(lg, f"local(window={window})+global({num_global})") + "</div>"
                    + "<div>" + viz.heatmap(strict, f"strict window={window}") + "</div>"
                    + "<div>" + viz.heatmap(caus, "local+global, causal") + "</div>"
                    + "</div>")

    stats = _sparse_window_stats(256, 128, 32)
    sections.append(viz.stat_cards([
        ("Pattern density", f"{stats['density']*100:.1f}%", ""),
        ("Keys kept / row (avg)", f"{stats['kept']//seq_len}", ""),
        ("FLOPs saved @ N=256", f"{stats['saved_pct']:.0f}%", "ok"),
    ]))

    # ---- attention heatmap ----
    sections.append("<h2>3. Attention weights (CPU reference)</h2>")
    attn = _attention_heatmap_data(seed=seed)
    sections.append('<div class="note">Softmax(QKᵀ/√d) from <code>cpu_reference</code>, '
                    "one head, one batch. Darker = more probability mass. Compare "
                    "against the mask above: the fused kernels compute this without "
                    "ever materialising the full N×N matrix in HBM.</div>")
    sections.append('<div class="heatmaps"><div>'
                    + viz.heatmap(attn, "attention probabilities (dense, N=48)", colormap="attn")
                    + "</div></div>")

    # ---- ablation results ----
    sections.append("<h2>4. Ablation / benchmark results</h2>")
    rows, meta = viz.load_ablation()
    if not meta["present"]:
        sections.append(
            '<div class="note warn">No <code>ablation_results.csv</code> found. '
            "Generate it on a CUDA machine with:<br>"
            "<code>python ablation_study.py</code><br>then re-run "
            "<code>python ui/dashboard.py</code> to populate this section with "
            "latency / TFLOPS / memory / accuracy charts.</div>")
    else:
        sections.append(f'<div class="note">Read {meta["rows"]} rows from '
                        f'<code>{viz._esc(os.path.relpath(meta["path"], _ROOT))}</code>.</div>')
        num = viz.numeric_rows(rows)
        if not num:
            sections.append('<p class="muted">CSV present but contains no numeric '
                            'latency rows (all OOM?).</p>')
        else:
            sections.append(_ablation_summary(num))
            sections.append(_ablation_charts(num))
            sections.append(_ablation_table(rows))
    return viz.page("Fused Attention — Output Dashboard",
                    "Reference checks, mask/attention visualisation, and ablation results",
                    "".join(sections))


def _ablation_summary(num):
    best_tflops = max(num, key=lambda r: r.get("tflops", 0) or 0)
    fastest = min(num, key=lambda r: r.get("latency_ms", 1e9))
    variants = sorted({r["variant"] for r in num})
    seqs = sorted({r["seq_len"] for r in num})
    return viz.stat_cards([
        ("Rows (numeric)", str(len(num)), ""),
        ("Variants", str(len(variants)), ""),
        ("Seq lengths", f"{int(min(seqs))}–{int(max(seqs))}", ""),
        ("Best TFLOPS", f"{best_tflops.get('tflops', 0):.1f} "
                        f"({viz._esc(viz.LABELS.get(best_tflops['variant'], best_tflops['variant']))})",
         "ok"),
        ("Fastest (ms)", f"{fastest.get('latency_ms', 0):.3f} "
                         f"({viz._esc(viz.LABELS.get(fastest['variant'], fastest['variant']))})",
         ""),
    ])


def _series(num, phase, ykey):
    rows = [r for r in num if r.get("phase", "prefill") == phase]
    groups = {}
    for r in rows:
        label = viz.LABELS.get(r["variant"], r["variant"])
        groups.setdefault(label, []).append((r["seq_len"], r.get(ykey)))
    return [{"label": k, "points": v, "color": viz.color_for(k, i)}
            for i, (k, v) in enumerate(sorted(groups.items()))]


def _ablation_charts(num):
    out = []
    prefill_lat = _series(num, "prefill", "latency_ms")
    if prefill_lat:
        out.append(viz.line_chart(prefill_lat, "sequence length", "latency (ms)",
                                  "Prefill: latency vs sequence length", y_log=True))
    prefill_tf = _series(num, "prefill", "tflops")
    if prefill_tf:
        out.append(viz.line_chart(prefill_tf, "sequence length", "achieved TFLOPS",
                                  "Prefill: throughput vs sequence length"))
    prefill_mem = _series(num, "prefill", "peak_mem_mb")
    if prefill_mem:
        out.append(viz.line_chart(prefill_mem, "sequence length", "peak memory (MB)",
                                  "Prefill: peak memory vs sequence length"))
    dec = _series(num, "decode", "latency_ms")
    if dec:
        out.append(viz.line_chart(dec, "KV-cache length", "latency (ms)",
                                  "Decode: latency vs KV-cache length (batch=1)"))
    return "".join(out)


def _ablation_table(rows):
    out = ['<table><thead><tr><th>phase</th><th>seq_len</th><th>variant</th>'
           '<th>latency (ms)</th><th>TFLOPS</th><th>peak mem (MB)</th>'
           '<th>mean |err| vs SDPA</th></tr></thead><tbody>']
    for r in rows:
        def fmt(v, nd=3):
            return f"{v:.{nd}f}" if isinstance(v, float) else viz._esc(v)
        out.append(
            f'<tr><td>{viz._esc(r.get("phase","prefill"))}</td>'
            f'<td>{fmt(r.get("seq_len"),0)}</td>'
            f'<td>{viz._esc(viz.LABELS.get(r["variant"], r["variant"]))}</td>'
            f'<td>{fmt(r.get("latency_ms"))}</td>'
            f'<td>{fmt(r.get("tflops"),2)}</td>'
            f'<td>{fmt(r.get("peak_mem_mb"),1)}</td>'
            f'<td>{fmt(r.get("mean_abs_err_vs_fp16_sdpa"),5)}</td></tr>')
    out.append("</tbody></table>")
    return "".join(out)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Generate the project output dashboard.")
    ap.add_argument("--out", default=os.path.join(_HERE, "report.html"))
    ap.add_argument("--no-open", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    html = build_html(seed=args.seed)
    with open(args.out, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"wrote {args.out}")

    checks = viz.reference_checks(seed=args.seed)
    n_pass = sum(1 for c in checks if c["passed"])
    rows, meta = viz.load_ablation()
    print(f"  reference checks: {n_pass}/{len(checks)} passed")
    print(f"  ablation rows:    {meta['rows']} "
          f"({'present' if meta['present'] else 'no ablation_results.csv yet'})")

    if not args.no_open:
        try:
            webbrowser.open("file://" + os.path.abspath(args.out))
        except Exception:
            pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
