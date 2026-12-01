"""
ui

Output-visualization layer for the fused-attention project.

Two independent, self-contained entry points:

  * `dashboard.py` -- a single-file, **zero-dependency** (standard-library +
    optional numpy) HTML report generator. It runs the CPU reference
    implementations, verifies them against each other, parses
    `ablation_results.csv` if it exists, and writes a self-contained
    `ui/report.html` you can open in any browser. This is the version that
    works on a laptop with no torch/CUDA, so you always have *something* to
    look at and check.

  * `webapp.py` -- an optional live web server. If torch + CUDA are present it
    will run the real fused kernels on demand and render the results;
    otherwise it serves the CPU-reference results and the ablation CSV with a
    clear "CPU-only" banner. Meant for demoing on the GPU box.

Both share `viz.py`, which holds the backend-agnostic data gathering and the
SVG plotting helpers, so the two front ends can never disagree about the
numbers they show.

Run:
    python ui/dashboard.py         # writes ui/report.html (works anywhere)
    python ui/webapp.py            # serves http://127.0.0.1:8000
"""

from __future__ import annotations

__all__ = ["viz", "dashboard", "webapp"]
