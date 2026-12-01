"""
ui/webapp.py

Optional live web app for demoing and checking the fused attention kernels.

    python ui/webapp.py                 # http://127.0.0.1:8000
    python ui/webapp.py --port 9000
    python ui/webapp.py --host 0.0.0.0  # expose on the LAN (demo day)

It is a single-file server built on the standard library's `http.server` --
no Flask/FastAPI to install. What it does depends on the machine:

  * CPU-only box: serves the same content as ui/dashboard.py (reference checks,
    mask + attention heatmaps, ablation CSV if present). Safe, always works.
  * CUDA + triton box: additionally exposes a "/run" page where you pick a
    kernel variant and shape, and it executes the *real* fused kernel against
    `scaled_dot_product_attention`, reporting max abs error, latency, TFLOPS
    and peak memory in the browser. This is the "check the output" workflow
    on the GPU box.

All heavy imports (torch/triton) are done lazily inside the request handler so
the server starts instantly and never crashes on a box that lacks them.
"""

from __future__ import annotations

import argparse
import html
import json
import os
import sys
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import viz  # noqa: E402
import dashboard  # noqa: E402


# ---------------------------------------------------------------------------
# Live GPU kernel runner (only reachable when torch+triton+CUDA exist)
# ---------------------------------------------------------------------------
def gpu_available():
    return environment_report()["ready"]


def environment_report():
    """
    Structured diagnosis of whether the live runner can work here, and *why
    not* if it can't -- so the page can explain it instead of dumping a
    traceback when something is simply not installed.
    """
    rep = {"torch": False, "triton": False, "cuda": False,
           "device": None, "ready": False, "missing": []}
    try:
        import torch
        rep["torch"] = True
        rep["cuda"] = bool(torch.cuda.is_available())
        if rep["cuda"]:
            rep["device"] = torch.cuda.get_device_name(0)
    except Exception:
        pass
    try:
        import triton  # noqa: F401
        rep["triton"] = True
    except Exception:
        pass

    if not rep["torch"]:
        rep["missing"].append("torch (pip install torch)")
    if not rep["triton"]:
        rep["missing"].append("triton (pip install triton)")
    if rep["torch"] and not rep["cuda"]:
        rep["missing"].append("a CUDA GPU (torch is installed but "
                              "torch.cuda.is_available() is False)")
    rep["ready"] = rep["torch"] and rep["triton"] and rep["cuda"]
    return rep


def run_kernel(variant, batch, heads, seq_len, head_dim, causal, window,
               num_global):
    """
    Execute one kernel variant on the current GPU and return a result dict.
    Raises a descriptive exception if the kernel cannot run.
    """
    import torch
    import torch.nn.functional as F

    torch.manual_seed(0)
    dev = "cuda"
    q = torch.randn(batch, heads, seq_len, head_dim, device=dev, dtype=torch.float16)
    k = torch.randn(batch, heads, seq_len, head_dim, device=dev, dtype=torch.float16)
    v = torch.randn(batch, heads, seq_len, head_dim, device=dev, dtype=torch.float16)

    if variant == "sdpa":
        fn = lambda: F.scaled_dot_product_attention(q, k, v, is_causal=causal)
        ref = fn()
    elif variant == "triton_dense":
        from triton_fused_attention import fused_attention
        fn = lambda: fused_attention(q, k, v, causal=causal)
        ref = F.scaled_dot_product_attention(q, k, v, is_causal=causal)
    elif variant == "triton_int8":
        from triton_fused_attention_int8 import fused_attention_int8
        fn = lambda: fused_attention_int8(q, k, v, causal=causal)
        ref = F.scaled_dot_product_attention(q, k, v, is_causal=causal)
    elif variant == "triton_sparse":
        from triton_fused_attention_sparse import fused_attention_sparse, masked_reference
        fn = lambda: fused_attention_sparse(q, k, v, window=window,
                                            num_global=num_global, causal=causal)
        ref = masked_reference(q, k, v, window=window, num_global=num_global,
                               causal=causal)
    else:
        raise ValueError(f"unknown variant {variant!r}")

    # warmup
    for _ in range(5):
        fn()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    iters = 30
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    latency = (time.perf_counter() - t0) / iters

    out = fn()
    err = (out.float() - ref.float()).abs()
    peak_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)

    if variant == "triton_sparse":
        keys = min(seq_len, 2 * window + 1 + num_global)
        flops = 4 * batch * heads * seq_len * keys * head_dim
    else:
        flops = 4 * batch * heads * seq_len * seq_len * head_dim

    return {
        "variant": variant, "batch": batch, "heads": heads, "seq_len": seq_len,
        "head_dim": head_dim, "causal": bool(causal),
        "latency_ms": latency * 1000,
        "tflops": flops / latency / 1e12,
        "peak_mem_mb": peak_mb,
        "max_abs_err": err.max().item(),
        "mean_abs_err": err.mean().item(),
        "finite": bool(torch.isfinite(out).all().item()),
    }


# ---------------------------------------------------------------------------
# HTML pages
# ---------------------------------------------------------------------------
def _form(gpu_ok):
    variants = [
        ("sdpa", "SDPA (reference)"),
        ("triton_dense", "Triton dense fused"),
        ("triton_int8", "Triton INT8 fused"),
        ("triton_sparse", "Triton sparse fused"),
    ]
    opts = "".join(f'<option value="{v}">{html.escape(n)}</option>'
                   for v, n in variants)
    disabled = "" if gpu_ok else " disabled"
    note = ("" if gpu_ok else
            '<div class="note warn">No CUDA GPU + triton on this machine, so the '
            'live runner is disabled. Use <a href="/">the dashboard</a> for the '
            'CPU-reference checks, or run this on the GPU box.</div>')
    return f"""
    {note}
    <form method="get" action="/run">
      <div class="cards">
        <div class="card"><div class="k">Variant</div>
          <select name="variant"{disabled}>{opts}</select></div>
        <div class="card"><div class="k">batch</div>
          <input type="number" name="batch" value="2" min="1"{disabled}></div>
        <div class="card"><div class="k">heads</div>
          <input type="number" name="heads" value="8" min="1"{disabled}></div>
        <div class="card"><div class="k">seq_len</div>
          <input type="number" name="seq_len" value="1024" min="1"{disabled}></div>
        <div class="card"><div class="k">head_dim</div>
          <input type="number" name="head_dim" value="64" min="16" step="16"{disabled}></div>
        <div class="card"><div class="k">window (sparse)</div>
          <input type="number" name="window" value="128" min="0"{disabled}></div>
        <div class="card"><div class="k">num_global (sparse)</div>
          <input type="number" name="num_global" value="32" min="0"{disabled}></div>
        <div class="card"><div class="k">causal</div>
          <select name="causal"{disabled}><option value="0">no</option>
          <option value="1">yes</option></select></div>
      </div>
      <button type="submit"{disabled}>Run kernel on GPU</button>
    </form>"""


_RUN_CSS = """
form .card{margin:0}
select,input{width:100%;padding:6px 8px;border-radius:8px;border:1px solid #334155;
background:#0b1220;color:#e2e8f0;font-size:14px;margin-top:6px}
button{margin-top:16px;padding:10px 18px;border-radius:10px;border:0;
background:#2563eb;color:#fff;font-size:15px;font-weight:600;cursor:pointer}
button:hover{background:#1d4ed8}
button[disabled]{background:#475569;cursor:not-allowed}
a{color:#93c5fd}
label{font-size:12px;color:#94a3b8}
"""


def run_page(params):
    variant = params.get("variant", ["triton_dense"])[0]
    try:
        batch = int(params.get("batch", ["2"])[0])
        heads = int(params.get("heads", ["8"])[0])
        seq_len = int(params.get("seq_len", ["1024"])[0])
        head_dim = int(params.get("head_dim", ["64"])[0])
        window = int(params.get("window", ["128"])[0])
        num_global = int(params.get("num_global", ["32"])[0])
        causal = params.get("causal", ["0"])[0] == "1"
    except ValueError:
        return viz.page("Run", "bad parameters", "<p>Invalid numeric parameter.</p>")

    body = ["<p><a href='/'>← dashboard</a> &nbsp; <a href='/run'>← runner</a></p>"]

    # Check the environment *before* invoking a kernel, so a machine that
    # simply lacks torch/CUDA gets a plain explanation rather than a
    # ModuleNotFoundError traceback.
    env = environment_report()
    if not env["ready"]:
        body.append('<div class="note warn"><b>Can\'t run a kernel on this '
                    'machine.</b><br>The live runner needs torch + triton + a '
                    'CUDA GPU. Missing here:<ul>'
                    + "".join(f"<li><code>{html.escape(m)}</code></li>"
                              for m in env["missing"])
                    + "</ul>Run <code>python ui/webapp.py</code> on the GPU box, "
                    "or use the <a href='/'>dashboard</a> for the CPU-reference "
                    "checks (they always work).</div>")
        return viz.page(f"Run {variant}", "kernel runner unavailable", "".join(body))

    try:
        res = run_kernel(variant, batch, heads, seq_len, head_dim, causal,
                         window, num_global)
        ok = res["finite"] and res["max_abs_err"] < 5e-2
        body.append(viz.stat_cards([
            ("Variant", res["variant"], ""),
            ("Latency", f"{res['latency_ms']:.3f} ms", ""),
            ("TFLOPS", f"{res['tflops']:.2f}", ""),
            ("Peak mem", f"{res['peak_mem_mb']:.1f} MB", ""),
            ("Max abs err", f"{res['max_abs_err']:.4g}", "ok" if ok else "bad"),
            ("Output finite", "yes" if res["finite"] else "NO",
             "ok" if res["finite"] else "bad"),
        ]))
        verdict = ("PASS — matches the reference within tolerance"
                   if ok else "FAIL — error exceeds 5e-2 tolerance")
        body.append(f'<div class="note{" warn" if not ok else ""}">'
                    f'{html.escape(verdict)}</div>')
        body.append("<h2>Raw result</h2><pre>"
                    + html.escape(json.dumps(res, indent=2)) + "</pre>")
    except Exception as exc:  # noqa: BLE001 - surface any kernel error to the page
        body.append('<div class="note warn"><b>Kernel error</b><pre>'
                    + html.escape(traceback.format_exc()) + "</pre></div>")
        body.append(f"<p class='muted'>{html.escape(str(exc))}</p>")

    return viz.page(f"Run {variant}", "live GPU kernel execution", "".join(body))


def index_page():
    # Reuse the dashboard body so the served page and the static report agree.
    full = dashboard.build_html()
    start = full.find('<div class="wrap">') + len('<div class="wrap">')
    end = full.rfind("</div>\n</body>")
    inner = full[start:end]
    inner = (f'<p><a href="/run">→ live kernel runner</a> '
             f'(executes the real fused kernels on the GPU)</p>' + inner)
    return viz.page("Fused Attention — Live Dashboard",
                    "served by ui/webapp.py", inner)


# ---------------------------------------------------------------------------
# HTTP handler
# ---------------------------------------------------------------------------
class Handler(BaseHTTPRequestHandler):
    def _send(self, html_text, code=200):
        payload = html_text.encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def do_GET(self):  # noqa: N802 (BaseHTTPRequestHandler API)
        parsed = urlparse(self.path)
        params = parse_qs(parsed.query)
        try:
            if parsed.path == "/run":
                self._send(run_page(params))
            elif parsed.path in ("/", "/index.html"):
                self._send(index_page())
            elif parsed.path == "/health":
                self._send(json.dumps({"ok": True, "gpu": gpu_available()}),
                           code=200)
            else:
                self._send(viz.page("404", "not found", "<p>Not found.</p>"), 404)
        except Exception:  # noqa: BLE001
            self._send(viz.page("Error", "server error",
                                "<pre>" + html.escape(traceback.format_exc())
                                + "</pre>"), 500)

    def log_message(self, fmt, *args):
        sys.stderr.write("[webapp] " + fmt % args + "\n")


def main(argv=None):
    ap = argparse.ArgumentParser(description="Live dashboard + kernel runner.")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    args = ap.parse_args(argv)

    gpu_ok = gpu_available()
    mode = "GPU live mode" if gpu_ok else "CPU-reference mode"
    print(f"ui/webapp.py — {mode}")
    print(f"serving on http://{args.host}:{args.port}  (Ctrl+C to stop)")
    if not gpu_ok:
        print("  no CUDA+triton detected: /run is disabled, dashboard still works")
    httpd = ThreadingHTTPServer((args.host, args.port), Handler)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nstopped")
    finally:
        httpd.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
