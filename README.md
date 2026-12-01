# Custom CUDA Kernels for Fused Attention Operations

The [submission summary](submission/SUBMISSION.txt), [Kaggle notebook](submission/custom-cuda-kernels-for-fused-attention.ipynb), and [benchmark results](#dense-prefill-results) provide a short overview and the evidence behind the measured speedups.

## Self-hosted prefill service

The service accepts HTTP requests and runs an attention prefill operation.
Open `/docs` in a browser to send requests. Each request handles input
sequence positions for one attention operation. The service counts those
positions as input tokens and uses fixed demonstration weights. The two
endpoints accept sample workloads or caller-supplied hidden-state tensors.

### Run locally on a CPU

Install Python 3.10 or later. Create and activate a virtual environment from
the project directory. Install the CPU edition of PyTorch for this mode.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-service.txt
python serve_prefill.py --device cpu
```

On Linux or WSL, activate with `source .venv/bin/activate`. Open
`http://127.0.0.1:8000/docs`, expand **POST /v1/demo**, select
`naive` or `sdpa` for the backend, and click **Try it out** and **Execute**.
CPU mode verifies the HTTP workflow and reports CPU timings. The CUDA and
Triton endpoints require a GPU runtime.

### Run locally with CUDA

On an NVIDIA host, use Linux or WSL2 with an NVIDIA driver visible to it.
Check with `nvidia-smi`. Install a CUDA-enabled PyTorch build and a matching
CUDA toolkit with `nvcc`, a C++ compiler, and Ninja. Install the service
requirements in that environment and start the GPU worker.

```bash
python -m pip install -r requirements-service.txt
python serve_prefill.py --device cuda
```

The service warms up the four backends before returning ready from
`/healthz`. The first run builds the CUDA extension. The Docker setup below
includes the CUDA development toolkit and PyTorch.

### Deploy on your own cloud GPU VM

Use a Linux VM with an NVIDIA GPU and a driver that supports CUDA 13.0,
Docker Engine with Compose, and the NVIDIA Container Toolkit. An L4 Compute
Engine G2 VM is one option. The VM runs the service process and serves clients
over HTTP. [Google Cloud GPU VMs](https://docs.cloud.google.com/compute/docs/gpus/create-vm-with-gpus) · [PyTorch CUDA image](https://hub.docker.com/r/pytorch/pytorch/tags?page=2)

1. Copy or clone the repository onto the VM. Verify GPU access on the host
   with `nvidia-smi` and in a CUDA container with the NVIDIA Docker runtime.
2. Set a key in the VM shell and start the service. This configuration
   binds port 8000 to loopback. The initial build and GPU warm-up can
   take a few minutes.

   ```bash
   export PREFILL_API_KEY="$(openssl rand -hex 24)"
   docker compose up -d --build
   docker compose logs -f prefill
   ```

3. Confirm readiness from the VM with `curl http://127.0.0.1:8000/healthz`.
   For an SSH-only demo, forward port 8000 with
   `ssh -L 8000:127.0.0.1:8000 USER@VM_IP`, then use local `/docs`.
4. To give reviewers a public HTTPS URL, point a DNS hostname at the VM,
   allow inbound ports 80 and 443, and start the included TLS proxy.

   ```bash
   export PREFILL_DOMAIN=attention.example.com
   docker compose -f compose.yaml -f compose.cloud.yaml up -d --build
   curl -f "https://$PREFILL_DOMAIN/healthz"
   ```

   Share `https://YOUR_DOMAIN/docs` with reviewers. Share the API key
   separately and enter it under **Authorize** in the browser UI. Keep
   port 8000 on loopback and retain the configured API key across restarts.

The service uses one worker and bounds the number of pending requests.
Its per-backend counters are available at `GET /v1/stats` and reset
when the process restarts.

### Send requests and measure throughput

Send a demo request or upload a contiguous little-endian FP16 tensor. The
API supports batches from 1 to 8, sequence lengths from 1 to 1024, and widths
of 32, 64, and 128. For `POST /v1/prefill`, supply exactly
`2 × batch × tokens × width` bytes with `Content-Type: application/octet-stream`.
The response body is an FP16 tensor of the same shape. Timing is in response
headers. `POST /v1/demo` returns its measurements as JSON.

From a separate client machine, set `PREFILL_API_KEY` to the deployment key
and run the load client. Repeat with `--backend naive` for a matched baseline.
Pass `--tensor FILE` to replay your own hidden states.

```bash
python load_prefill_service.py https://YOUR_DOMAIN --backend strict \
  --batch 1 --tokens 128 --width 64 --requests 100 --concurrency 4 \
  --output service-results/strict.json
```

The client records end-to-end HTTP p50, p95, and p99, including network
travel, and counts successful input tokens across the full measured period.
The response reports server-side elapsed time, queue wait, computation time,
and the CUDA-event interval on GPU. Load-client results describe synthetic
traffic unless you supply recorded inputs. Actual reviewer requests appear
in the service counters.

### Service validation

The HTTP service ran on a private Tesla T4 session. Both paths completed
40 requests at concurrency 4 with batch 1, sequence length 65, width 64,
and causal attention. The load client and server ran on the same cloud
host over loopback.

| Path | HTTP p50 | HTTP p95 | Aggregate input tokens/sec |
| --- | ---: | ---: | ---: |
| Strict CUDA | 7.40 ms | 8.96 ms | 33,181 |
| Naive PyTorch | 9.71 ms | 10.13 ms | 26,539 |

These are synthetic HTTP measurements from the private GPU session.
Internet latency and reviewer traffic can be measured after deploying to a
public GPU host. The archive contains the request samples, logs, and
service counters. [GPU HTTP evidence](prefill-results/service/gpu-loopback/prefill-evidence.zip)

Run the local HTTP tests with
`python -m pip install httpx` and `python tests/test_service.py`.
See the [kernel results](#dense-prefill-results) for measurements taken
inside the GPU benchmark process.

## Dense FP16 prefill

`prefill.py` implements inference self-attention from hidden states through the
final output projection. Supply contiguous row-major `X[B,N,E]`,
`Wqkv[E,3E]` in column blocks `[Wq | Wk | Wv]`, and `Wo[E,E]`. All inputs
and the `[B,N,E]` result are FP16. The two GPU paths support
`B=1..32`, `N=1..2048`, and `E ∈ {32,64,128}` with 32 channels per head.
Both support full attention and the standard causal mask. The paths require
inputs on the same CUDA device. They reject unsupported inputs. Use inference
mode with the default uninitialized-memory setting.

| Path | Operations and global intermediates |
| --- | --- |
| `strict_prefill` | One CUDA C++ kernel launch. A CTA processes 16 or 32 query tokens and projects Q and each K/V tile with FP16 WMMA and FP32 accumulation. Shared-memory tiles hold Q, K/V, scores, and the running softmax and context. The CTA applies Wo before writing its output tile. The extension allocates only the final output. Weights must be 32-byte aligned, as they are for ordinary PyTorch CUDA allocations. A contiguous view with a storage offset can fail the alignment check. |
| `triton_prefill` | Two PyTorch CUDA `mm` calls for the projections and one Triton online-softmax launch. The first GEMM writes packed `[B,N,3E]` QKV. Q, K, and V are strided views into that buffer. Triton writes one `[B,N,E]` context buffer in token order for the final GEMM. GEMM dispatch and any internal helper launches appear in the trace. |
| `naive_prefill` | Explicit PyTorch projections, scaled scores, masking where applicable, softmax, value aggregation, and Wo. This baseline materializes the scores and probabilities. |
| `sdpa_prefill` | The same PyTorch projection GEMMs around PyTorch SDPA. The runtime chooses the SDPA implementation. The benchmark retains the dispatched operator and GPU kernel names. |

The strict path eliminates the global QKV and context buffers. The standard
schedule processes 16 queries per CTA. At width 128, sequence lengths above
128 use the 32-query schedule when the batch supplies at least 32 CTAs.
Both 16-query groups then share each projected K/V tile. The 32-query
schedule also uses FP16 WMMA for the probability-value product and
accumulates the result in FP32. The practical path writes and re-reads
these buffers once. That accounts for an **estimated** `16 × B × N × E`
bytes of intermediate traffic if each buffer is written and re-read once.
The estimate excludes cache effects, repeated input and weight loads,
and any internal GEMM workspace. Net bandwidth savings require GPU measurement.

### Build and run

Use a CUDA-enabled PyTorch installation and matching NVIDIA CUDA toolkit on
Linux, with a supported C++ compiler and Ninja. Install a Triton build
compatible with the GPU and PyTorch. The strict kernel uses FP16 WMMA and
requires compute capability 7.0 or newer, subject to the installed toolkit's
architecture support. The Triton path uses its own backend support rules.
The extension builds on first use or can be built ahead of time from the
repository root.

```bash
python cuda_ext/setup.py build_ext --inplace
python tests/test_prefill.py
python bench_prefill.py --mode check --output prefill-results/gpu-check
python bench_prefill.py --mode benchmark --warmups 20 --iters 100 --output prefill-results/gpu
```

Minimal GPU example

```python
import torch
from prefill import naive_prefill, strict_prefill

x = torch.randn(1, 17, 64, device="cuda", dtype=torch.float16)
wqkv = torch.randn(64, 192, device="cuda", dtype=torch.float16) / 8
wo = torch.randn(64, 64, device="cuda", dtype=torch.float16) / 8
y = strict_prefill(x, wqkv, wo, causal=True)
torch.testing.assert_close(y, naive_prefill(x, wqkv, wo, causal=True), rtol=0, atol=0.025)
```

The benchmark checks each timed workload against the FP32 reference and
the same-input FP16 baseline. The CUDA check suite uses two seeds and lengths
on both sides of the 16-token tile boundary. With the defaults, timings use
20 warmups and 100 synchronized CUDA-event samples per path. `results.json`
retains median and p95 latency, tokens per second, raw samples, backend names,
software versions, and per-shape speedups and losses. Each timed workload is
also profiled outside the timing window. Strict-path wins require both a
speedup over naive PyTorch and a trace showing exactly one strict GPU kernel.

### Kaggle submission

Run these commands in the authenticated Windows PowerShell session from the
repository root. The notebook embeds an allowlisted source snapshot and
produces an evidence ZIP containing the result JSON, available profiler traces,
the run log, and source hashes. The generator requests GPU compute and the latest
runtime image. Kaggle chooses the accelerator by default. To request a
specific GPU that your account offers, pass its identifier to the generator.
Pass `--demo` to include the archived GPU results table in the notebook.

```powershell
$kaggleOwner = 'YOUR_KAGGLE_USERNAME'
python prepare_kaggle_prefill.py --owner $kaggleOwner
kaggle kernels push -p kaggle-prefill --timeout 3600
kaggle kernels status "$kaggleOwner/edi-sem5-dense-prefill"
kaggle kernels output "$kaggleOwner/edi-sem5-dense-prefill" -p prefill-results/kaggle/latest --file-pattern '^prefill-evidence.zip$'
```

For example, `python prepare_kaggle_prefill.py --owner $kaggleOwner --accelerator NvidiaL4`
requests an L4.
If Kaggle assigns a CPU runtime, choose an available GPU in the notebook
editor under **Settings → Session options → Accelerator** and confirm the
assignment with `nvidia-smi`.

### Dense prefill results

| Check | Status | Evidence |
| --- | --- | --- |
| CPU FP16 baselines vs FP32 | PASS | 12 cases across 3 shapes, 2 seeds, and both mask modes. Worst max absolute error was **0.001762** for naive and **0.001265** for SDPA at absolute tolerance 0.025. [Raw CPU comparisons](prefill-results/local/cpu-comparison.json) |
| CPU contract and analytical cases | PASS | Invalid inputs and a known-answer test covering mask, value aggregation, and Wo. [Test log](prefill-results/local/cpu-tests.log) |
| Strict CUDA device compilation | PASS | NVIDIA NVRTC 13.5 emitted `sm_75` code for all eight width, tile, and mask specializations, with zero compiler-reported spills. The 32-query schedule uses 46,592 shared bytes per CTA. [Compiler log](prefill-results/local/nvrtc-optimized.log) |
| CUDA extension build and GPU correctness | PASS | The updated strict and Triton paths passed 32 dedicated cases and 10 timed workload checks at tolerance 0.025. Worst maximum absolute error against FP32 was **0.00185323**. The CUDA stream test passed. [GPU run log](prefill-results/kaggle/optimized/interactive.log) ? [Raw results](prefill-results/kaggle/optimized/candidate-results.json) |
| Strict launch count | PASS | Exactly one strict CUDA kernel appeared in every benchmark trace, including the 32-query schedule. Its largest workload allocated 1,048,576 extra bytes through PyTorch, matching the FP16 final output size. [512-token launch trace](prefill-results/kaggle/optimized/benchmark-strict-b8-n512-e128-causal0.json) |
| GPU throughput | PASS on seven strict workloads | The updated strict path beat naive on seven workloads. All four workloads using the larger schedule improved against the previous strict path. [Paired results and traces](prefill-results/kaggle/optimized/prefill-evidence.zip) |

The benchmark ran the previous and updated builds sequentially on the same
Kaggle Tesla T4 with driver 580.178.04, PyTorch 2.11.0+cu130, Triton 3.6.0,
and Python 3.13.16. Each path used 20 warmups and 100 CUDA-event samples.
GPU 0 handled each workload. The Triton traces contained three kernels and
the SDPA traces identified PyTorch's memory-efficient backend.

| Shape `(B,N,E)` | Mask | Previous strict median | Updated strict median | Updated strict vs naive | Triton vs naive | SDPA vs naive |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| (1,16,32) | Full | 0.0450 ms | 0.0512 ms | 5.550? | 0.996? | 1.377? |
| (1,16,32) | Causal | 0.0425 ms | 0.0488 ms | 6.780? | 1.138? | 1.684? |
| (1,65,64) | Full | 0.0868 ms | 0.0870 ms | 3.981? | 1.283? | 1.876? |
| (1,65,64) | Causal | 0.0873 ms | 0.0872 ms | 3.912? | 1.278? | 1.832? |
| (4,128,64) | Full | 0.1704 ms | 0.1716 ms | 2.113? | 1.417? | 1.925? |
| (4,128,64) | Causal | 0.1573 ms | 0.1570 ms | 2.496? | 1.457? | 1.958? |
| (4,257,128) | Full | 1.0194 ms | 0.9776 ms | 0.391? | 0.863? | 2.113? |
| (4,257,128) | Causal | 0.4308 ms | 0.4032 ms | 1.019? | 1.434? | 2.350? |
| (8,512,128) | Full | 3.8726 ms | 2.5655 ms | 0.239? | 0.689? | 3.314? |
| (8,512,128) | Causal | 2.1707 ms | 1.4941 ms | 0.522? | 1.490? | 4.164? |

Ratios use median end-to-end timings. The 512-token strict path gained
**1.51?** on full attention and **1.45?** on causal attention against
the previous strict build. Naive still led both 512-token strict cases
and the full 257-token case. Both 16-token strict medians increased by
roughly 0.006 ms in this run. In the strongest relative win, causal
`(1,16,32)`, the updated path measured **328,192 tokens/sec** at
**0.0488 ms median** and **0.0700 ms p95**. Naive measured
**48,407 tokens/sec**, **0.3305 ms median**, and **0.3770 ms p95**.

To reproduce the comparison, unpack the
[original source snapshot](prefill-results/kaggle/optimized/original-source.zip)
into a separate folder and run `python bench_prefill.py --mode benchmark --warmups 20 --iters 100`
from each source tree on the same GPU. The updated run also executed
`python tests/test_prefill.py` and the full benchmark in `--mode all`.
The [original timing JSON](prefill-results/kaggle/optimized/original-results.json)
and the paired archive retain individual samples, p95, throughput, traces,
source hashes, and the exact commands.

To reproduce the device-only compile on Windows, use NVIDIA's 13.5 compiler
wheel and matching runtime, CRT, and CCCL headers. The compile check
extracts and compiles the device portion of `prefill_kernel.cu`. The
PyTorch binding requires the full extension build. [NVIDIA CUDA wheel versions](https://pypi.org/project/cuda-toolkit/13.5.0/)

```powershell
$nvrtcTarget = Join-Path $env:TEMP 'edi-sem5-nvrtc-13.5'
$headerTarget = Join-Path $env:TEMP 'edi-sem5-nvrtc-headers-13.5'
python -m pip install --no-deps --target $nvrtcTarget nvidia-cuda-nvrtc==13.5.37
python -m pip install --no-deps --target $headerTarget nvidia-cuda-runtime==13.5.37 nvidia-cuda-crt==13.5.37 nvidia-cuda-cccl==13.3.5.0.6
$compiler = Get-ChildItem -LiteralPath $nvrtcTarget -Recurse -Filter 'nvrtc64_*.dll' | Select-Object -First 1
$headerRoot = Join-Path $headerTarget 'nvidia\cu13\include'
$env:Path = $compiler.DirectoryName + [IO.Path]::PathSeparator + $env:Path
python -B tests/compile_prefill_device.py $compiler.FullName --include $headerRoot --include (Join-Path $headerRoot 'cccl')
```

## Additional attention experiments

The repository also includes INT8, sparse, and decode kernels, a tile
autotuner, a separate ablation runner, and a dashboard. Run
`python run_all.py` to exercise that pipeline. Its GPU ablation produces
`ablation_results.csv` and the dashboard builds `ui/report.html`.
See [PROJECT_REFERENCE.md](PROJECT_REFERENCE.md) for the experimental design,
architecture, and verification status.
