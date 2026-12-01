"""Create a private Kaggle notebook submission with an embedded source snapshot."""

import argparse
import base64
import hashlib
from io import BytesIO
import json
from pathlib import Path
import re
import statistics
from textwrap import indent
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo


def demo_summary(root, manifest):
    evidence = root / "prefill-results/kaggle/optimized"
    measured_sources = json.loads((evidence / "source-sha256.json").read_text(encoding="utf-8"))
    if manifest != measured_sources:
        raise ValueError("The demo source differs from the verified benchmark snapshot.")
    report = json.loads((evidence / "candidate-results.json").read_text(encoding="utf-8"))
    if report["status"] != "PASS":
        raise ValueError("The demo requires a passing GPU benchmark.")
    cases = report["cases"]
    benchmarks = [case for case in cases if case["phase"] == "benchmark"]
    correctness = sum(case["phase"] == "check" for case in cases)
    ratios = [case["paths"]["strict"]["speedup_vs_naive"] for case in benchmarks]
    wins = sum(case["paths"]["strict"]["verified_single_launch_win"] for case in benchmarks)
    error = max(case["paths"]["strict"]["max_abs_error_vs_fp32"] for case in cases)
    lines = [
        "# Custom CUDA Kernels for Fused Attention Operations",
        "",
        "Dense FP16 self-attention prefill from hidden states through QKV, "
        "scaled dot-product attention, and the final output projection.",
        "",
        "The strict CUDA C++ path keeps intermediate tiles in shared memory "
        "and writes the final output in one kernel launch. The comparison "
        "path combines two PyTorch CUDA GEMMs with Triton online softmax.",
        "",
        "## Verified Tesla T4 results",
        "",
        f"- All {correctness} GPU correctness cases passed. The strict path's "
        f"maximum absolute error against FP32 was {error:.6f}.",
        f"- The strict path beat naive PyTorch on {wins}/{len(benchmarks)} workloads "
        f"with a {statistics.median(ratios):.2f}× median and {max(ratios):.2f}× best "
        "speedup across the full benchmark set.",
        "- The strict path recorded one GPU launch per workload. The larger "
        "query tile reuses K/V projections, with gains against the previous "
        "kernel on both 512-token workloads.",
        "",
        "| Batch × sequence × width | Mask | Strict CUDA vs naive | Triton vs naive |",
        "| --- | --- | ---: | ---: |",
    ]
    for case in benchmarks:
        shape = " × ".join(map(str, case["shape"]))
        mask = "Causal" if case["causal"] else "Full"
        paths = case["paths"]
        lines.append(f"| {shape} | {mask} | {paths['strict']['speedup_vs_naive']:.3f}× "
                     f"| {paths['triton']['speedup_vs_naive']:.3f}× |")
    lines.extend((
        "",
        "Each workload used identical inputs, 20 warmups, and 100 CUDA-event "
        "samples per path. Strict fusion still trailed naive on both 512-token "
        "workloads and the full-attention 257-token workload.",
        "",
        "## Run the benchmark",
        "",
        "Select an available NVIDIA GPU in Kaggle and run the cell below. "
        "The notebook builds the extension, verifies the kernels, profiles "
        "launch counts, and saves raw evidence under `/kaggle/working/`.",
    ))
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--owner", required=True, help="Kaggle account username")
    parser.add_argument("--output", type=Path, default=Path("kaggle-prefill"))
    parser.add_argument("--accelerator", metavar="MACHINE_SHAPE",
                        help="optional Kaggle GPU identifier, for example NvidiaL4")
    parser.add_argument("--demo", action="store_true", help="include the verified results in a demo notebook")
    args = parser.parse_args()
    if not re.fullmatch(r"[a-z0-9_]+", args.owner):
        parser.error("--owner must be a Kaggle username")

    root = Path(__file__).resolve().parent
    files = (
        "bench_prefill.py", "prefill.py", "triton_fused_attention.py", "tests/test_prefill.py",
        "cuda_ext/__init__.py", "cuda_ext/binding.cpp", "cuda_ext/setup.py",
        "cuda_ext/fused_attention_kernel.cu", "cuda_ext/prefill_kernel.cu",
    )
    source = BytesIO()
    with ZipFile(source, "w", ZIP_DEFLATED) as bundle:
        for name in files:
            # A fixed timestamp keeps the source snapshot hash reproducible.
            bundle.writestr(ZipInfo(name), (root / name).read_bytes(), compress_type=ZIP_DEFLATED)
    # Use a content manifest independent of the ZIP metadata.
    manifest = {name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in files}
    payload = base64.b64encode(source.getvalue()).decode("ascii")
    chunks = "\n".join(f"    {payload[i:i+100]!r}" for i in range(0, len(payload), 100))
    cell = f"""from io import BytesIO
from pathlib import Path
import base64
import json
import os
import shutil
import subprocess
import sys
from zipfile import ZipFile

project = Path('/kaggle/working/prefill-source')
evidence = Path('/kaggle/working/prefill-evidence')
evidence.mkdir(exist_ok=True)
source = (
{chunks}
)
with ZipFile(BytesIO(base64.b64decode(source))) as bundle:
    bundle.extractall(project)
(evidence / 'source-sha256.json').write_text(json.dumps({manifest!r}, indent=2))
for tool, flags in (('nvidia-smi', []), ('nvcc', ['--version'])):
    if shutil.which(tool):
        subprocess.run([tool, *flags], check=False)
    else:
        print(f'{{tool}} unavailable', flush=True)
env = dict(os.environ, MAX_JOBS='2', PYTHONUNBUFFERED='1')
command = [sys.executable, 'bench_prefill.py', '--mode', 'all', '--output',
           str(evidence), '--warmups', '20', '--iters', '100']
with (evidence / 'run.log').open('w', encoding='utf-8') as log:
    with subprocess.Popen(command, cwd=project, env=env, text=True,
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT) as process:
        for line in process.stdout:
            print(line, end='', flush=True)
            log.write(line)
        status = process.wait()
shutil.make_archive('/kaggle/working/prefill-evidence', 'zip', evidence)
if status:
    raise SystemExit(status)
"""
    slug = "edi-sem5-dense-prefill"
    title = "EDI SEM5 Dense Prefill"
    introduction = (
        "# Dense FP16 prefill on Kaggle\n\n"
        "Run in a GPU session. Results, raw samples, traces, and the source "
        "manifest are saved under /kaggle/working/prefill-evidence.\n"
    )
    if args.demo:
        slug = "custom-cuda-kernels-for-fused-attention"
        title = "Custom CUDA Kernels for Fused Attention"
        introduction = demo_summary(root, manifest)
        cell = (
            "import torch\n\n"
            "if torch.cuda.is_available():\n" + indent(cell, "    ") +
            "else:\n"
            "    print('Select an NVIDIA GPU in Kaggle to rerun the benchmark.')\n"
        )
    compile(cell, "<kaggle notebook>", "exec")
    notebook = {
        "cells": [
            {"cell_type": "markdown", "metadata": {}, "source": introduction.splitlines(keepends=True)},
            {"cell_type": "code", "metadata": {}, "execution_count": None,
             "outputs": [], "source": cell.splitlines(keepends=True)},
        ],
        "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}},
        "nbformat": 4,
        "nbformat_minor": 4,
    }
    metadata = {
        "id": f"{args.owner}/{slug}",
        "title": title,
        "code_file": f"{slug}.ipynb",
        "language": "python",
        "kernel_type": "notebook",
        "is_private": "true",
        "enable_gpu": "true",
        "enable_internet": "true",
        "docker_image_pinning_type": "latest",
        "dataset_sources": [],
        "competition_sources": [],
        "kernel_sources": [],
    }
    if args.accelerator:
        metadata["machine_shape"] = args.accelerator
    args.output.mkdir(parents=True, exist_ok=True)
    for name, content in ((metadata["code_file"], notebook), ("kernel-metadata.json", metadata)):
        (args.output / name).write_text(json.dumps(content, indent=2) + "\n", encoding="utf-8")
    print(f"Prepared {args.output}")


if __name__ == "__main__":
    main()
