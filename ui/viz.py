"""
ui/viz.py

Backend-agnostic data gathering + plotting helpers shared by the HTML
dashboard and the optional live web app.

Nothing here requires torch or CUDA: the CPU path uses `cpu_reference` and
`masks` (pure NumPy) and always works. When torch + CUDA are available, extra
"live GPU" sections are added by the callers on top of this data.

The functions are deliberately small and dependency-free (hand-rolled SVG
instead of matplotlib) so the generated report is a single portable HTML file
with no assets to ship.
"""

from __future__ import annotations

import csv
import html
import math
import os
import sys

# Allow `python ui/dashboard.py` to import the project modules at the repo root.
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import numpy as np  # noqa: E402

import cpu_reference  # noqa: E402
import masks  # noqa: E402

CSV_PATH = os.path.join(_ROOT, "ablation_results.csv")

# Display names / colors, shared with plot_results.py's labels so the HTML
# report and the matplotlib PNGs stay visually consistent.
LABELS = {
    "sdpa_fp16": "SDPA (fp16)",
    "triton_dense_fp16": "Triton dense",
    "triton_int8": "Triton INT8",
    "triton_sparse_w128_g32": "Triton sparse",
    "decode_unfused_qkv_sdpa": "Decode unfused (proj+SDPA)",
    "decode_fused_qkv": "Decode fused (QKV+attn)",
}
COLORS = {
    "SDPA (fp16)": "#2563eb",
    "Triton dense": "#16a34a",
    "Triton INT8": "#d97706",
    "Triton sparse": "#dc2626",
    "Decode unfused (proj+SDPA)": "#7c3aed",
    "Decode fused (QKV+attn)": "#0891b2",
    "naive (fp32)": "#64748b",
}
_FALLBACK_COLORS = ["#2563eb", "#16a34a", "#d97706", "#dc2626", "#7c3aed",
                    "#0891b2", "#db2777", "#0f766e"]


def color_for(label: str, idx: int = 0) -> str:
    return COLORS.get(label, _FALLBACK_COLORS[idx % len(_FALLBACK_COLORS)])


# ---------------------------------------------------------------------------
# 1. Reference-implementation checks (always available, NumPy only)
# ---------------------------------------------------------------------------
def reference_checks(seed: int = 0):
    """
    Run the CPU reference implementations against each other and return a
    list of {name, value, threshold, passed, detail} rows.

    These mirror tests/test_correctness.py's CPU pre-flight so the dashboard
    shows the *same* verdicts the test gate produces, not a second opinion.
    """
    rng = np.random.default_rng(seed)
    b, h, n, d = 2, 4, 64, 32
    q = rng.standard_normal((b, h, n, d), dtype=np.float32)
    k = rng.standard_normal((b, h, n, d), dtype=np.float32)
    v = rng.standard_normal((b, h, n, d), dtype=np.float32)

    dense = cpu_reference.naive_attention(q, k, v)
    causal = cpu_reference.naive_attention(q, k, v, causal=True)
    sparse = cpu_reference.local_global_sparse(q, k, v, window=8, num_global=4)
    int8 = cpu_reference.int8_attention(q, k, v)

    checks = []

    def add(name, value, threshold, passed, detail=""):
        checks.append({"name": name, "value": float(value),
                       "threshold": float(threshold), "passed": bool(passed),
                       "detail": detail})

    # Causal row 0 must be exactly V[0] (it can only attend to key 0).
    row0 = float(np.max(np.abs(causal[:, :, 0, :] - v[:, :, 0, :])))
    add("causal row-0 == V[0]", row0, 1e-4, row0 < 1e-4,
        "softmax over a single key must return that key's value")

    # Sparse must differ from dense (the sparsity pattern is real).
    sd = float(np.mean(np.abs(sparse - dense)))
    add("sparse != dense (pattern is real)", sd, 1e-3, sd > 1e-3,
        "mean |sparse - dense| should be clearly non-zero")

    # INT8 is approximate: it must be close to dense, but not identical.
    ie = float(np.mean(np.abs(int8 - dense)))
    add("INT8 within 0.1 of dense", ie, 0.1, ie < 0.1,
        "per-tensor symmetric INT8 QK^T error vs fp32")

    # Every output finite.
    finite = bool(np.isfinite(dense).all() and np.isfinite(causal).all()
                  and np.isfinite(sparse).all() and np.isfinite(int8).all())
    add("all outputs finite", float(not finite), 0.0, finite,
        "no NaN/Inf from the log-sum-exp stabilization")

    # Mask self-consistency: the broadcast and list-based builders agree.
    n2, w2, g2 = 32, 4, 3
    dense_mask = np.asarray(masks.local_global_keep_mask(n2, w2, g2))
    robust_mask = np.asarray(masks.robust_mask(n2, w2, g2))
    agree = bool((dense_mask == robust_mask).all())
    add("mask builders agree", float(not agree), 0.0, agree,
        "broadcast vs list-based keep-mask implementations")

    # Interior-row key count of a strict window is exactly 2w+1.
    strict = np.asarray(masks.local_global_keep_mask(n2, w2, 0))
    count = int(strict[n2 // 2].sum())
    add("strict window interior count == 2w+1", float(abs(count - (2 * w2 + 1))),
        0.0, count == 2 * w2 + 1, f"got {count}, expected {2 * w2 + 1}")

    # Decode fusion equals unfused projection + attention.
    e_dim, hh, dd, s_kv = 32, 4, 8, 16
    x = rng.standard_normal((1, 1, e_dim), dtype=np.float32)
    w_qkv = rng.standard_normal((e_dim, 3 * e_dim), dtype=np.float32) * 0.1
    kc = rng.standard_normal((1, hh, s_kv, dd), dtype=np.float32)
    vc = rng.standard_normal((1, hh, s_kv, dd), dtype=np.float32)
    dec1 = cpu_reference.decode_qkv_attention(x, w_qkv, kc[:, :, :1, :],
                                              vc[:, :, :1, :], hh, dd)
    dec_err = float(np.max(np.abs(dec1 - vc[:, :, :1, :])))
    add("decode 1-key cache == V[0]", dec_err, 1e-5, dec_err < 1e-5,
        "fused decode over a single key must return that key's V")

    return checks


# ---------------------------------------------------------------------------
# 2. Mask pattern rendering (for the visual mask map)
# ---------------------------------------------------------------------------
def mask_pattern(seq_len: int, window: int, num_global: int, causal: bool):
    """Return (local_global, strict_window, causal_variant) boolean arrays."""
    lg = np.asarray(masks.local_global_keep_mask(seq_len, window, num_global))
    strict = np.asarray(masks.local_global_keep_mask(seq_len, window, 0))
    caus = np.asarray(masks.local_global_keep_mask(seq_len, window, num_global,
                                                   causal=True))
    return lg, strict, caus


# ---------------------------------------------------------------------------
# 3. Ablation CSV parsing (whatever the GPU run produced)
# ---------------------------------------------------------------------------
def load_ablation(path: str = CSV_PATH):
    """
    Parse ablation_results.csv into a list of row dicts with numeric fields
    coerced (OOM rows keep their string markers). Returns (rows, meta).
    """
    if not os.path.exists(path):
        return [], {"present": False, "path": path, "rows": 0}

    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        raw = list(reader)

    rows = []
    for r in raw:
        row = dict(r)
        for key in ("seq_len", "latency_ms", "tflops", "peak_mem_mb",
                    "mean_abs_err_vs_fp16_sdpa"):
            if key in row and row[key] not in ("", None):
                try:
                    row[key] = float(row[key])
                except (ValueError, TypeError):
                    pass  # keep "OOM" etc. as strings
        row.setdefault("phase", "prefill")
        if not row.get("phase"):
            row["phase"] = "prefill"
        rows.append(row)

    return rows, {"present": True, "path": path, "rows": len(rows)}


def numeric_rows(rows):
    return [r for r in rows
            if isinstance(r.get("latency_ms"), float)]


# ---------------------------------------------------------------------------
# 4. Dependency-free SVG line chart
# ---------------------------------------------------------------------------
def _esc(s) -> str:
    return html.escape(str(s))


def line_chart(series, xlabel, ylabel, title, width=760, height=420,
               log_x=True, y_log=False):
    """
    series: list of {label, points: [(x, y), ...], color}
    Returns an SVG string. Points where y is None are skipped (OOM holes).
    """
    pad_l, pad_r, pad_t, pad_b = 70, 150, 44, 52
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b

    xs = [x for s in series for (x, y) in s["points"] if y is not None]
    ys = [y for s in series for (x, y) in s["points"] if y is not None]
    if not xs or not ys:
        return '<p class="muted">No numeric data to plot.</p>'

    x_min, x_max = min(xs), max(xs)
    y_min, y_max = min(ys), max(ys)
    if y_min == y_max:
        y_max = y_min + 1.0
    if x_min == x_max:
        x_max = x_min + 1.0

    def sx(x):
        if log_x:
            lx0, lx1 = math.log2(max(x_min, 1e-9)), math.log2(x_max)
            denom = (lx1 - lx0) or 1.0
            return pad_l + (math.log2(max(x, 1e-9)) - lx0) / denom * plot_w
        return pad_l + (x - x_min) / (x_max - x_min) * plot_w

    def sy(y):
        if y_log:
            ly0, ly1 = math.log10(max(y_min, 1e-12)), math.log10(max(y_max, 1e-12))
            denom = (ly1 - ly0) or 1.0
            return pad_t + plot_h - (math.log10(max(y, 1e-12)) - ly0) / denom * plot_h
        return pad_t + plot_h - (y - y_min) / (y_max - y_min) * plot_h

    parts = [f'<svg viewBox="0 0 {width} {height}" class="chart" '
             f'xmlns="http://www.w3.org/2000/svg" role="img">']
    parts.append(f'<text x="{pad_l}" y="20" class="title">{_esc(title)}</text>')

    # gridlines + y ticks
    for i in range(5):
        yv = y_min + (y_max - y_min) * i / 4
        py = sy(yv)
        parts.append(f'<line x1="{pad_l}" y1="{py:.1f}" x2="{pad_l+plot_w}" '
                     f'y2="{py:.1f}" class="grid"/>')
        parts.append(f'<text x="{pad_l-8}" y="{py+4:.1f}" class="tick tick-y">'
                     f'{yv:.3g}</text>')

    # x ticks
    xticks = sorted(set(xs))
    for xv in xticks:
        px = sx(xv)
        parts.append(f'<text x="{px:.1f}" y="{pad_t+plot_h+18}" '
                     f'class="tick tick-x">{xv:g}</text>')

    # axis labels
    parts.append(f'<text x="{pad_l+plot_w/2:.0f}" y="{height-8}" '
                 f'class="axis-label">{_esc(xlabel)}</text>')
    parts.append(f'<text x="16" y="{pad_t+plot_h/2:.0f}" class="axis-label" '
                 f'transform="rotate(-90 16 {pad_t+plot_h/2:.0f})">'
                 f'{_esc(ylabel)}</text>')

    # series
    for i, s in enumerate(series):
        pts = sorted([(x, y) for (x, y) in s["points"] if y is not None])
        if not pts:
            continue
        col = s.get("color") or color_for(s["label"], i)
        path = " ".join(f'{"M" if k == 0 else "L"}{sx(x):.1f},{sy(y):.1f}'
                        for k, (x, y) in enumerate(pts))
        parts.append(f'<path d="{path}" fill="none" stroke="{col}" '
                     f'stroke-width="2.2"/>')
        for (x, y) in pts:
            parts.append(f'<circle cx="{sx(x):.1f}" cy="{sy(y):.1f}" r="3.2" '
                         f'fill="{col}"><title>{_esc(s["label"])}: '
                         f'x={x:g}, y={y:.4g}</title></circle>')
        # legend entry
        ly = pad_t + 6 + i * 20
        parts.append(f'<line x1="{pad_l+plot_w+14}" y1="{ly}" '
                     f'x2="{pad_l+plot_w+34}" y2="{ly}" stroke="{col}" '
                     f'stroke-width="2.5"/>')
        parts.append(f'<text x="{pad_l+plot_w+38}" y="{ly+4}" '
                     f'class="legend">{_esc(s["label"])}</text>')

    parts.append("</svg>")
    return "".join(parts)


# ---------------------------------------------------------------------------
# 5. Dependency-free SVG heatmaps (mask pattern + attention matrix)
# ---------------------------------------------------------------------------
def heatmap(matrix, title, size=260, colormap="mask"):
    """
    matrix: 2D array of values.
    colormap: "mask" (bool -> kept/not) or "attn" (float -> sequential).
    """
    m = np.asarray(matrix, dtype=np.float64)
    rows, cols = m.shape
    cell_w = size / cols
    cell_h = size / rows

    parts = [f'<svg viewBox="0 0 {size+8} {size+30}" class="heat" '
             f'xmlns="http://www.w3.org/2000/svg" role="img">']
    parts.append(f'<text x="4" y="14" class="title-sm">{_esc(title)}</text>')

    if colormap == "mask":
        for i in range(rows):
            for j in range(cols):
                on = bool(m[i, j])
                fill = "#1d4ed8" if on else "#eef2ff"
                parts.append(f'<rect x="{j*cell_w:.1f}" y="{i*cell_h+20:.1f}" '
                             f'width="{cell_w:.2f}" height="{cell_h:.2f}" '
                             f'fill="{fill}"/>')
    else:
        vmax = float(np.max(np.abs(m))) or 1.0
        for i in range(rows):
            for j in range(cols):
                t = float(m[i, j]) / vmax
                r, g, b = _attn_color(t)
                parts.append(f'<rect x="{j*cell_w:.1f}" y="{i*cell_h+20:.1f}" '
                             f'width="{cell_w:.2f}" height="{cell_h:.2f}" '
                             f'fill="rgb({r},{g},{b})"/>')

    parts.append(f'<rect x="0.5" y="20" width="{size}" height="{size}" '
                 f'fill="none" stroke="#94a3b8"/>')
    parts.append("</svg>")
    return "".join(parts)


def _attn_color(t: float):
    """Map [0,1] to a blue sequential ramp (0 -> white, 1 -> deep blue)."""
    t = max(0.0, min(1.0, t))
    r = int(255 - t * 200)
    g = int(255 - t * 210)
    b = int(255 - t * 60)
    return r, g, b


# ---------------------------------------------------------------------------
# 6. HTML scaffolding
# ---------------------------------------------------------------------------
_CSS = """
:root{--bg:#0f172a;--card:#1e293b;--ink:#e2e8f0;--muted:#94a3b8;
--pass:#22c55e;--fail:#ef4444;--line:#334155;}
*{box-sizing:border-box}
body{margin:0;font-family:ui-sans-serif,system-ui,Segoe UI,Roboto,sans-serif;
background:var(--bg);color:var(--ink);line-height:1.5}
header{padding:26px 34px;border-bottom:1px solid var(--line);
background:linear-gradient(120deg,#1e293b,#0f172a)}
h1{margin:0 0 4px;font-size:22px}
h2{margin:34px 0 12px;font-size:17px;color:#cbd5e1;
border-left:3px solid #2563eb;padding-left:10px}
.wrap{max-width:1120px;margin:0 auto;padding:0 24px 60px}
.muted{color:var(--muted)}
.badge{display:inline-block;padding:2px 9px;border-radius:999px;font-size:12px;
font-weight:600}
.badge.ok{background:rgba(34,197,94,.15);color:var(--pass)}
.badge.bad{background:rgba(239,68,68,.15);color:var(--fail)}
.badge.info{background:rgba(37,99,235,.18);color:#93c5fd}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(190px,1fr));
gap:14px;margin:18px 0}
.card{background:var(--card);border:1px solid var(--line);border-radius:12px;
padding:16px}
.card .k{font-size:12px;color:var(--muted);text-transform:uppercase;
letter-spacing:.04em}
.card .v{font-size:26px;font-weight:700;margin-top:6px}
table{width:100%;border-collapse:collapse;font-size:13.5px;margin:8px 0}
th,td{text-align:left;padding:8px 10px;border-bottom:1px solid var(--line)}
th{color:var(--muted);font-weight:600;font-size:12px;text-transform:uppercase}
tr:hover td{background:rgba(255,255,255,.03)}
.chart,.heat{width:100%;height:auto;background:var(--card);border-radius:12px;
border:1px solid var(--line);margin:10px 0}
.gridline{stroke:#cbd5e1}
.chart .grid{stroke:#334155;stroke-dasharray:3 3}
.chart .title{fill:#e2e8f0;font-size:14px;font-weight:600}
.chart .title-sm,.heat .title-sm{fill:#e2e8f0;font-size:12px;font-weight:600}
.chart .axis-label{fill:#94a3b8;font-size:12px;text-anchor:middle}
.chart .tick{fill:#94a3b8;font-size:11px}
.chart .tick-y{text-anchor:end}
.chart .tick-x{text-anchor:middle}
.chart .legend{fill:#cbd5e1;font-size:11.5px}
.heatmaps{display:flex;flex-wrap:wrap;gap:16px}
.heatmaps>div{flex:0 0 auto}
.note{background:rgba(37,99,235,.1);border:1px solid #1e40af;border-radius:10px;
padding:12px 16px;margin:14px 0;font-size:13.5px}
.note.warn{background:rgba(217,119,6,.12);border-color:#b45309}
pre{background:#0b1220;border:1px solid var(--line);border-radius:10px;
padding:14px;overflow:auto;font-size:12.5px}
"""


def page(title: str, subtitle: str, body: str) -> str:
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{_esc(title)}</title><style>{_CSS}</style></head>
<body>
<header><h1>{_esc(title)}</h1><div class="muted">{_esc(subtitle)}</div></header>
<div class="wrap">{body}</div>
</body></html>"""


def stat_cards(items):
    """items: list of (label, value, tone) where tone in {'', 'ok', 'bad'}."""
    out = ['<div class="cards">']
    for label, value, tone in items:
        cls = {"ok": "ok", "bad": "bad"}.get(tone, "")
        badge = f' <span class="badge {cls}">{cls}</span>' if cls else ""
        out.append(f'<div class="card"><div class="k">{_esc(label)}</div>'
                   f'<div class="v">{_esc(value)}{badge}</div></div>')
    out.append("</div>")
    return "".join(out)


def checks_table(checks):
    out = ['<table><thead><tr><th>Check</th><th>Metric</th><th>Threshold</th>'
           '<th>Result</th><th>Why it matters</th></tr></thead><tbody>']
    for c in checks:
        ok = c["passed"]
        badge = ('<span class="badge ok">PASS</span>' if ok
                 else '<span class="badge bad">FAIL</span>')
        out.append(
            f'<tr><td>{_esc(c["name"])}</td>'
            f'<td>{c["value"]:.3g}</td><td>{c["threshold"]:.3g}</td>'
            f'<td>{badge}</td>'
            f'<td class="muted">{_esc(c.get("detail",""))}</td></tr>')
    out.append("</tbody></table>")
    return "".join(out)
