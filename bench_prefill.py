"""Validate and time complete prefill paths and retain raw GPU evidence."""

import argparse
from functools import partial
import json
import math
from pathlib import Path
import platform
import shlex
import shutil
import statistics
import subprocess
import sys

import torch

from prefill import (
    _causal_mask,
    naive_prefill,
    reference_prefill,
    sdpa_prefill,
    strict_prefill,
    triton_prefill,
)

CORRECTNESS_SHAPES = ((1, 1, 32), (2, 15, 64), (1, 16, 128),
                      (2, 17, 32), (2, 33, 64), (1, 65, 128),
                      (4, 256, 128), (4, 257, 128))
BENCHMARK_SHAPES = ((1, 16, 32), (1, 65, 64), (4, 128, 64), (4, 257, 128),
                    (8, 512, 128))
ATOL = 0.025
BACKENDS = {
    "naive": "PyTorch CUDA GEMMs, explicit scores and softmax",
    "sdpa": "PyTorch CUDA GEMMs and SDPA",
    "strict": "CUDA C++ WMMA PyTorch extension",
    "triton": "PyTorch CUDA projection GEMMs and Triton online softmax",
}


def make_inputs(shape, seed, device):
    generator = torch.Generator(device=device).manual_seed(seed)
    e = shape[-1]
    x = torch.randn(shape, generator=generator, device=device, dtype=torch.float16)
    wqkv = torch.randn((e, 3 * e), generator=generator, device=device).mul_(e ** -0.5).half()
    wo = torch.randn((e, e), generator=generator, device=device).mul_(e ** -0.5).half()
    return x, wqkv, wo


def make_paths(inputs, causal):
    mask = _causal_mask(inputs[0]) if causal else None
    return {
        "naive": partial(naive_prefill, *inputs, causal, causal_mask=mask),
        "sdpa": partial(sdpa_prefill, *inputs, causal),
        "strict": partial(strict_prefill, *inputs, causal),
        "triton": partial(triton_prefill, *inputs, causal),
    }


def check_output(output, reference, naive):
    finite = bool(torch.isfinite(output).all())
    valid = output.shape == reference.shape and output.dtype == torch.float16
    err = (output.float() - reference).abs().max().item() if finite and valid else None
    naive_err = (output.float() - naive.float()).abs().max().item() if finite and valid else None
    passed = err is not None and err <= ATOL and naive_err <= ATOL
    return {
        "status": "PASS" if passed else "FAIL",
        "finite": finite, "shape_and_dtype_match": valid, "atol": ATOL,
        "max_abs_error_vs_fp32": err, "max_abs_error_vs_naive": naive_err,
    }


def _tool_output(executable, *args):
    tool = shutil.which(executable)
    if tool is None:
        return None
    proc = subprocess.run([tool, *args], capture_output=True, text=True, check=False)
    return proc.stdout.strip() if proc.returncode == 0 else None


def environment():
    triton_error = None
    try:
        import triton
        triton_version = triton.__version__
    except Exception as error:
        triton_version = None
        triton_error = repr(error)
    return {
        "command": shlex.join([sys.executable, *sys.argv]),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "torch_build": torch.__config__.show(),
        "triton": triton_version,
        "triton_import_error": triton_error,
        "pytorch_cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else None,
        "compute_capability": torch.cuda.get_device_capability() if torch.cuda.is_available() else None,
        "driver": _tool_output("nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"),
        "nvcc": _tool_output("nvcc", "--version"),
        "git_revision": _tool_output("git", "rev-parse", "HEAD"),
        "git_status": _tool_output("git", "status", "--short", "--untracked-files=no"),
    }


def profile_path(name, fn, dest):
    from torch.profiler import ProfilerActivity, profile

    try:
        torch.cuda.synchronize()
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            fn()
            torch.cuda.synchronize()
        prof.export_chrome_trace(str(dest))
        events = json.loads(dest.read_text(encoding="utf-8"))["traceEvents"]
        kernels = [event["name"] for event in events if event.get("cat") == "kernel"]
        sdpa_ops = sorted({
            event.key for event in prof.key_averages()
            if event.key.startswith("aten::_scaled_dot_product")
        })
        status = "PASS" if kernels else "UNVERIFIED"
        if name == "strict" and kernels:
            status = "PASS" if len(kernels) == 1 and "strict_prefill_kernel" in kernels[0] else "FAIL"
        return {
            "status": status, "trace": dest.name, "gpu_kernel_count": len(kernels),
            "gpu_kernel_names": kernels, "sdpa_dispatch_ops": sdpa_ops,
        }
    except Exception as error:
        return {"status": "UNVERIFIED", "reason": repr(error)}


def time_path(fn, warmups, iterations):
    for _ in range(warmups):
        fn()
    torch.cuda.synchronize()

    events = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
              for _ in range(iterations)]
    for start, end in events:
        start.record()
        end.record()
    torch.cuda.synchronize()
    for start, end in events:
        start.record()
        fn()
        end.record()
    torch.cuda.synchronize()
    samples = [start.elapsed_time(end) for start, end in events]
    if any(sample <= 0 or not math.isfinite(sample) for sample in samples):
        raise RuntimeError("CUDA events returned invalid timing samples")

    allocated = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    output = fn()
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - allocated
    return {
        "iterations": iterations, "warmups": warmups, "samples_ms": samples,
        "median_ms": statistics.median(samples),
        "p95_ms": sorted(samples)[math.ceil(0.95 * len(samples)) - 1],
        "peak_extra_pytorch_bytes": peak, "output_bytes": output.numel() * output.element_size(),
    }


def run_case(shape, causal, seed, args, phase):
    inputs = make_inputs(shape, seed, "cuda")
    ref = reference_prefill(*inputs, causal)
    paths = make_paths(inputs, causal)
    naive = paths["naive"]()
    results = {}
    for name, fn in paths.items():
        row = {"backend": BACKENDS[name], "status": "FAIL"}
        try:
            row.update(check_output(fn(), ref, naive))
            if row["status"] == "PASS" and (phase == "benchmark" or
                    (name == "strict" and seed == 0 and shape == CORRECTNESS_SHAPES[3])):
                label = f"{phase}-{name}-b{shape[0]}-n{shape[1]}-e{shape[2]}-causal{int(causal)}"
                row["profile"] = profile_path(name, fn, args.output / f"{label}.json")
                if row["profile"]["status"] == "FAIL":
                    row["status"] = "FAIL"
            if row["status"] == "PASS" and phase == "benchmark":
                row["timing"] = time_path(fn, args.warmups, args.iters)
                row["timing"]["tokens_per_second"] = 1000 * shape[0] * shape[1] / row["timing"]["median_ms"]
        except Exception as error:
            row["status"] = "FAIL"
            row["error"] = repr(error)
        print(f"{phase} {shape} causal={causal} seed={seed} {name} {row['status']} "
              f"max_abs_vs_fp32={row.get('max_abs_error_vs_fp32')} atol={ATOL}", flush=True)
        if "timing" in row:
            timing = row["timing"]
            print(f"  {timing['tokens_per_second']:.0f} tokens/s, "
                  f"median={timing['median_ms']:.4f} ms, p95={timing['p95_ms']:.4f} ms, "
                  f"n={timing['iterations']}", flush=True)
        if "error" in row:
            print(row["error"], flush=True)
        results[name] = row

    baseline = results["naive"].get("timing")
    if baseline:
        for name in ("sdpa", "strict", "triton"):
            row = results[name]
            if "timing" in row:
                row["speedup_vs_naive"] = baseline["median_ms"] / row["timing"]["median_ms"]
                row["beats_naive"] = row["speedup_vs_naive"] > 1.0
                print(f"  {name} / naive throughput ratio: {row['speedup_vs_naive']:.3f}x", flush=True)
                if name == "strict":
                    row["verified_single_launch_win"] = (
                        row["beats_naive"] and row.get("profile", {}).get("status") == "PASS"
                    )
    return {"shape": shape, "causal": causal, "seed": seed, "phase": phase, "paths": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("check", "benchmark", "all"), default="all")
    parser.add_argument("--output", type=Path, default=Path("prefill-results"))
    parser.add_argument("--iters", type=int, default=100)
    parser.add_argument("--warmups", type=int, default=20)
    args = parser.parse_args()
    if args.iters < 1 or args.warmups < 1:
        parser.error("--iters and --warmups must be positive")
    args.output.mkdir(parents=True, exist_ok=True)
    report = {"environment": environment(), "status": "UNVERIFIED", "cases": []}

    def save():
        (args.output / "results.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    if not torch.cuda.is_available():
        report["reason"] = "CUDA unavailable"
        save()
        print("UNVERIFIED: CUDA unavailable.", flush=True)
        return 2
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    report["fp32_tf32_enabled"] = torch.backends.cuda.matmul.allow_tf32
    report["fp16_reduced_precision_reduction"] = (
        torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction
    )
    save()

    try:
        if args.mode in ("check", "all"):
            for shape in CORRECTNESS_SHAPES:
                for causal in (False, True):
                    for seed in (0, 17):
                        report["cases"].append(run_case(shape, causal, seed, args, "check"))
                        save()
        if args.mode in ("benchmark", "all"):
            for shape in BENCHMARK_SHAPES:
                for causal in (False, True):
                    report["cases"].append(run_case(shape, causal, 0, args, "benchmark"))
                    save()
    except Exception as error:
        report.update(status="FAIL", error=repr(error))
        save()
        raise
    rows = [row for case in report["cases"] for row in case["paths"].values()]
    profiles = [row["profile"] for row in rows if "profile" in row]
    if any(row["status"] == "FAIL" for row in rows):
        report["status"] = "FAIL"
    elif any(item["status"] != "PASS" for item in profiles):
        report["status"] = "UNVERIFIED"
    else:
        report["status"] = "PASS"
    save()
    return {"PASS": 0, "FAIL": 1, "UNVERIFIED": 2}[report["status"]]


if __name__ == "__main__":
    sys.exit(main())
