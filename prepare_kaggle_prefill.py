"""Create a Kaggle benchmark submission or a visual demo of the measured build."""

import argparse
import base64
import hashlib
from io import BytesIO
import json
from pathlib import Path
import re
import statistics
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo


REPOSITORY = "shankarrrrr/fused-attention-cuda"
SUBMISSION_BRANCH = "fused-attention-submission"
MEASURED_COMMIT = "2f96589428d42730655024fbcdc1ce44601603fc"
RAW = f"https://raw.githubusercontent.com/{REPOSITORY}/{SUBMISSION_BRANCH}"
GITHUB = f"https://github.com/{REPOSITORY}"


def demo_sections(root, manifest):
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
    figure = f"{RAW}/submission/figures"
    artifacts = f"{RAW}/prefill-results/kaggle/optimized"
    example = next(case for case in benchmarks if case["shape"] == [1, 65, 64] and case["causal"])
    table = ["| Batch × sequence × width | Mask | Strict CUDA | Triton + GEMMs | PyTorch SDPA |",
             "| --- | --- | ---: | ---: | ---: |"]
    for case in benchmarks:
        shape = " × ".join(map(str, case["shape"]))
        mask = "Causal" if case["causal"] else "Full"
        values = " | ".join(f"{case['paths'][name]['speedup_vs_naive']:.3f}×"
                            for name in ("strict", "triton", "sdpa"))
        table.append(f"| {shape} | {mask} | {values} |")
    latency = ["| Backend | Median latency | p95 latency | Input tokens/sec |",
               "| --- | ---: | ---: | ---: |"]
    for name, label in (("naive", "Naive PyTorch"), ("strict", "Strict CUDA"),
                        ("triton", "Triton + GEMMs"), ("sdpa", "PyTorch SDPA")):
        timing = example["paths"][name]["timing"]
        latency.append(f"| {label} | {timing['median_ms']:.4f} ms | "
                       f"{timing['p95_ms']:.4f} ms | {timing['tokens_per_second']:,.0f} |")

    return [
        f"""# Custom CUDA Kernels for Fused Attention Operations

Dense FP16 self-attention prefill from hidden states through the QKV projection, scaled dot-product attention, and the final output projection. The project measures how much of that pipeline can stay on chip, and where the cost of recomputing projection tiles outweighs the savings.

| Strict CUDA vs naive PyTorch | Verified on a Tesla T4 |
| --- | ---: |
| Workloads won | **{wins} of {len(benchmarks)}** |
| Median speedup across all workloads | **{statistics.median(ratios):.2f}×** |
| Best speedup | **{max(ratios):.2f}×** |
| Kernel launches per workload | **1** |
| Dedicated correctness cases passed | **{correctness}** |
""",
        f"""## From hidden states to projected output

![Two pipelines showing where strict CUDA and Triton plus GEMMs store intermediate tensors]({figure}/architecture.png)

Naive PyTorch explicitly builds the score and probability matrices. Strict CUDA C++ uses Tensor Core WMMA operations and online softmax inside a single launch. It keeps tiles and running softmax state in shared memory and registers and writes only the projected output tensor to GPU global memory. Triton fuses the attention stage and uses two cuBLAS-backed PyTorch projection GEMMs. It writes packed QKV and the attention context between its three launches.

The API accepts contiguous FP16 `X[B,N,E]`, `Wqkv[E,3E]`, and `Wo[E,E]` with `B` from 1 to 32, `N` from 1 to 2048, and `E` in `{{32,64,128}}`. Each head is 32 wide. The output has shape `[B,N,E]`. The kernels support full and causal self-attention for inference prefill. The measured sequences span 16 to 512 tokens in the throughput sweep.
""",
        f"""## Throughput across all workloads

![Speedup versus naive PyTorch for strict CUDA, Triton and PyTorch SDPA across ten full or causal workloads]({figure}/kernel-throughput.png)

Each ratio uses the same workload and the naive path as its baseline. All measurements span `X` to projected output. PyTorch SDPA uses the same projections and is reported separately. Strict CUDA lost on both 512-token workloads and the full-attention 257-token workload.

{chr(10).join(table)}

Absolute results for a single 65-token, width-64 causal request. Throughput is input tokens divided by median GPU latency.

{chr(10).join(latency)}
""",
        f"""## Tile reuse and GPU memory

![Previous and updated strict-kernel latency and peak PyTorch allocation at batch 8, sequence 512, width 128]({figure}/optimization-and-memory.png)

Neighboring query tiles can reuse the same K/V projections in a thread block. The updated strict kernel reduced the full 512-token case from **3.873 to 2.565 ms** and the causal case from **2.171 to 1.494 ms**. The larger case still benefits from the independent GEMMs and attention kernel in the Triton and SDPA paths.

For full attention at `B=8, N=512, E=128`, additional peak PyTorch allocation was **1 MiB strict**, **5 MiB Triton**, and **38 MiB naive**, including the 1 MiB output. These are measured allocator peaks. GPU memory-bus traffic requires hardware counters.
""",
        f"""## Correctness and measurement

The FP32 reference explicitly runs both projections, scaled attention scores, optional causal masking, softmax, and value aggregation. The GPU checks cover eight shapes, both masks, and seeds 0 and 17. All **{correctness}** dedicated cases passed, including tile boundaries. The largest strict error across the checks and timed workloads was **{error:.8f}** with a maximum absolute error tolerance of **{benchmarks[0]['paths']['strict']['atol']}**. Outputs passed the finite-value, shape, and dtype checks.

All paths shared the same input tensors and weights. CUDA events recorded 100 samples after 20 warmups on a Tesla T4. Input setup and compilation were outside the timing. Causal masks for the naive path were prebuilt. PyTorch Profiler observed **one GPU kernel for strict CUDA** and **three for Triton + GEMMs** on all ten workloads. The SDPA trace records its actual PyTorch dispatch.

Environment from the run is Python {report['environment']['python']}, PyTorch {report['environment']['torch']}, Triton {report['environment']['triton']}, and CUDA {report['environment']['pytorch_cuda']}.

[Raw measurements and environment]({artifacts}/candidate-results.json) · [Strict CUDA launch trace for B8, N512, E128]({artifacts}/benchmark-strict-b8-n512-e128-causal0.json) · [All samples, traces, and logs]({artifacts}/prefill-evidence.zip)
""",
        f"""## Self-hosted HTTP service

![HTTP inference request flow, measured median and p95 latency, and input throughput in a GPU loopback test]({figure}/service-validation.png)

The FastAPI service wraps the prefill function and offers health and metrics endpoints. The self-hosting guide covers local setup and deployment behind a TLS reverse proxy on a GPU VM.

A synthetic HTTP client on the Kaggle GPU host sent **40 requests per backend** with **4 concurrent clients** at `B=1, N=65, E=64` with causal attention. Strict CUDA served **33,181 input tokens/sec** with **7.40 ms median** and **8.96 ms p95** HTTP latency. Naive PyTorch served **26,539 input tokens/sec** with **9.71 ms median** and **10.13 ms p95**. These timings include local HTTP and service overhead. Public cloud deployment and real-user traffic remain unverified.

[Self-hosting and local setup guide]({GITHUB}/tree/{SUBMISSION_BRANCH}#self-hosted-prefill-service) · [GPU HTTP evidence]({RAW}/prefill-results/service/gpu-loopback/prefill-evidence.zip)
""",
        f"""## Reproduce the GPU run

The figures above use saved measurements and are available without a GPU session. To make a new measurement, enable Internet and select an available NVIDIA GPU in Kaggle Session options. Set `RUN_GPU_BENCHMARK` to `True` in the cell below. The cell builds and checks the pinned source and saves new results under `/kaggle/working/prefill-evidence`.

[Pinned source revision]({GITHUB}/tree/{MEASURED_COMMIT}) · [Source hashes from the measured run]({artifacts}/source-sha256.json)
""",
    ]


def demo_cell():
    return f'''RUN_GPU_BENCHMARK = False

if RUN_GPU_BENCHMARK:
    from io import BytesIO
    from pathlib import Path
    from subprocess import run
    import sys
    import torch
    from urllib.request import urlopen
    from zipfile import ZipFile

    if not torch.cuda.is_available():
        raise RuntimeError("Select an NVIDIA GPU in Kaggle Session options.")
    commit = "{MEASURED_COMMIT}"
    url = f"https://codeload.github.com/{REPOSITORY}/zip/{{commit}}"
    working = Path("/kaggle/working")
    with urlopen(url, timeout=60) as source, ZipFile(BytesIO(source.read())) as archive:
        archive.extractall(working)
    run([sys.executable, "bench_prefill.py", "--mode", "all", "--warmups", "20",
         "--iters", "100", "--output", str(working / "prefill-evidence")],
        cwd=working / f"fused-attention-cuda-{{commit}}", check=True)
'''


def embedded_cell(root, manifest):
    source = BytesIO()
    with ZipFile(source, "w", ZIP_DEFLATED) as bundle:
        for name in manifest:
            # A fixed timestamp keeps the source snapshot hash reproducible.
            bundle.writestr(ZipInfo(name), (root / name).read_bytes(), compress_type=ZIP_DEFLATED)
    payload = base64.b64encode(source.getvalue()).decode("ascii")
    chunks = "\n".join(f"    {payload[i:i+100]!r}" for i in range(0, len(payload), 100))
    return f"""from io import BytesIO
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
    manifest = {name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in files}
    if args.demo:
        slug = "custom-cuda-kernels-for-fused-attention"
        title = "Custom CUDA Kernels for Fused Attention"
        sections = demo_sections(root, manifest)
        cell = demo_cell()
    else:
        slug = "edi-sem5-dense-prefill"
        title = "EDI SEM5 Dense Prefill"
        sections = [
            "# Dense FP16 prefill on Kaggle\n\n"
            "Run in a GPU session. Results, raw samples, traces, and the source "
            "manifest are saved under /kaggle/working/prefill-evidence.\n"
        ]
        cell = embedded_cell(root, manifest)
    compile(cell, "<kaggle notebook>", "exec")
    cells = [{"cell_type": "markdown", "metadata": {}, "source": section.splitlines(keepends=True)}
             for section in sections]
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None,
                  "outputs": [], "source": cell.splitlines(keepends=True)})
    notebook = {
        "cells": cells,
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
