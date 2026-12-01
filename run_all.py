"""
run_all.py

One command that walks the whole project end to end, in the order
of the experimental milestones in PROJECT_REFERENCE.md, and reports pass/fail per stage:

  1. baseline sanity   -- baseline_attention.py (torch, or NumPy fallback)
  2. mask unit checks  -- masks.py self-check
  3. correctness gate  -- tests/test_correctness.py (needs CUDA for GPU kernels)
  4. autotune          -- autotuner.py (needs CUDA)
  5. benchmark         -- benchmark.py (needs CUDA)
  6. ablation          -- ablation_study.py -> ablation_results.csv (needs CUDA)
  7. plots             -- plot_results.py -> plots/ (needs pandas+matplotlib)
  8. dashboard         -- ui/dashboard.py -> ui/report.html (runs anywhere)

The GPU stages are skipped automatically (with a clear reason) when torch,
triton, or CUDA are unavailable, so this script is safe to run anywhere and
doubles as a "what's left before submission" checklist.

Run: python run_all.py
Flags: --only correctness   run a single stage
       --list              list stages and exit
"""

import argparse
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def _have(module: str) -> bool:
    try:
        __import__(module)
        return True
    except Exception:
        return False


def _cuda_available() -> bool:
    try:
        import torch
        return bool(torch.cuda.is_available())
    except Exception:
        return False


# Each stage: (name, script argv, requirement predicate, human-readable reason)
STAGES = [
    ("baseline", ["baseline_attention.py"],
     lambda: _have("torch") or _have("numpy"),
     "needs torch (or numpy for the fallback)"),
    ("masks", ["masks.py"],
     lambda: True,
     "always runnable"),
    ("correctness", [os.path.join("tests", "test_correctness.py")],
     lambda: _have("numpy") or (_cuda_available() and _have("triton")),
     "needs NumPy for CPU checks, or CUDA + Triton for GPU checks"),
    ("autotune", ["autotuner.py"],
     lambda: _cuda_available() and _have("triton"),
     "needs CUDA + triton"),
    ("benchmark", ["benchmark.py"],
     lambda: _cuda_available() and _have("triton"),
     "needs CUDA + triton"),
    ("ablation", ["ablation_study.py"],
     lambda: _cuda_available() and _have("triton"),
     "needs CUDA + triton"),
    ("plots", ["plot_results.py"],
     lambda: _have("pandas") and _have("matplotlib")
             and os.path.exists(os.path.join(HERE, "ablation_results.csv")),
     "needs pandas + matplotlib + ablation_results.csv"),
    ("dashboard", [os.path.join("ui", "dashboard.py"), "--no-open"],
     lambda: _have("numpy"),
     "needs numpy (runs anywhere; GPU numbers appear if the CSV exists)"),
]


def run_stage(name, argv):
    cmd = [sys.executable] + argv
    print(f"\n{'=' * 70}\nSTAGE: {name}\n{'=' * 70}")
    proc = subprocess.run(cmd, cwd=HERE)
    return proc.returncode == 0


def main():
    ap = argparse.ArgumentParser(description="Run the full project pipeline.")
    ap.add_argument("--only", help="run a single stage by name")
    ap.add_argument("--list", action="store_true", help="list stages and exit")
    args = ap.parse_args()

    if args.list:
        for name, argv, _req, reason in STAGES:
            print(f"{name:12s} python {argv[0]:28s} ({reason})")
        return 0

    stages = STAGES
    if args.only:
        stages = [s for s in STAGES if s[0] == args.only]
        if not stages:
            print(f"unknown stage {args.only!r}; use --list to see the options")
            return 2

    results = []
    for name, argv, req, reason in stages:
        if not req():
            print(f"\nSKIP: {name} ({reason})")
            results.append((name, "SKIP"))
            continue
        ok = run_stage(name, argv)
        results.append((name, "PASS" if ok else "FAIL"))
        if name == "correctness" and not ok:
            print("Stopping before benchmarks because correctness checks failed.")
            break

    print(f"\n{'=' * 70}\nSUMMARY\n{'=' * 70}")
    for name, status in results:
        print(f"  {status:4s}  {name}")

    failed = [n for n, s in results if s == "FAIL"]
    if failed:
        print(f"\n{len(failed)} stage(s) failed: {', '.join(failed)}")
        return 1
    skipped = [n for n, s in results if s == "SKIP"]
    if skipped:
        print(f"\nSkipped (environment): {', '.join(skipped)}")
    print("\nDone.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
