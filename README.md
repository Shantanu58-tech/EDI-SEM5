# 🚀 Custom Fused CUDA Kernels for Attention

<div align="center">
  <img src="https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" />
  <img src="https://img.shields.io/badge/NVIDIA-76B900?style=for-the-badge&logo=nvidia&logoColor=white" />
  <img src="https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white" />
</div>

## 🌟 Overview
Standard attention mechanisms in deep learning are **memory-bandwidth bound**. The typical process of writing the full `(seq_len x seq_len)` attention score matrix to GPU global memory (HBM) and reading it back for Softmax creates a massive performance bottleneck.

This project solves that problem by building **Custom Fused CUDA and Triton Kernels**. By fusing QK^T, Softmax, and PV into a single operation, intermediate values are kept on the GPU's fast on-chip memory, drastically reducing memory traffic and accelerating execution speed.

## ✨ Core Features
We developed multiple optimized kernels to address different bottlenecks in the attention pipeline:
- 🏎️ **Dense Fused Kernel (fp16)**: Standard FlashAttention-style tiling with online softmax.
- 🗜️ **INT8 Quantized Kernel**: Throughput-oriented quantized version for massive inference speedups.
- 📉 **Sparse Fused Kernel**: Employs local-window and global-token masking, reducing memory overhead for incredibly long contexts.
- 🧩 **Decode Fused-QKV Kernel**: A highly specialized `batch=1` decode kernel that fuses the QKV projection step into attention, optimizing the memory-bound projection layer.
- 🧠 **Hardware-Aware Autotuner**: Automatically probes the host GPU's shared-memory limits and dynamically selects the best kernel block/tile sizes!
- 💻 **Raw CUDA Reference**: A hand-written C++ implementation demonstrating the low-level mechanics explicitly.

## 🏗️ System Architecture
```mermaid
flowchart TB
    subgraph Input
        X["Input hidden states<br/>(batch, seq_len, embed_dim)"]
    end

    subgraph Projection["Projection Layer (cuBLAS-backed, unfused)"]
        QKV["QKVProjection (nn.Linear)"]
    end

    subgraph Autotune["Autotuning Layer (novelty)"]
        Probe["GPU capability probe"]
        Search["Config search"]
        Cache["Config cache"]
        Probe --> Search --> Cache
    end

    subgraph Kernels["Fused Attention Kernel Variants"]
        Dense["Dense fused kernel (fp16)"]
        INT8["Quantized fused kernel (INT8 QK^T)"]
        Sparse["Sparse fused kernel (local window + global)"]
        CudaRef["Hand-written CUDA reference kernel"]
        Decode["Decode fused-QKV kernel (batch=1)"]
    end

    subgraph Eval["Evaluation Layer"]
        Correctness["Correctness tests vs SDPA"]
        Bench["Latency / TFLOPS / memory benchmark"]
        Ablation["Full ablation matrix"]
        Report["Results CSV + UI Dashboard"]
    end

    X --> QKV --> Kernels
    Cache -.supplies tile config.-> Kernels
    Kernels --> Correctness --> Bench --> Ablation --> Report
```

## 🛠️ Environment Requirements
> [!IMPORTANT]
> This project involves low-level CUDA and Triton kernel programming. 
> - **Operating System**: Linux is required. If you are on Windows, you **must use WSL2**.
> - **Hardware**: An NVIDIA GPU with CUDA support.
> - **Software**: PyTorch, Triton, Pandas, and Matplotlib.

## 🚀 Quick Start
To install dependencies and run the entire evaluation pipeline (correctness tests, benchmarks, ablation studies, and UI dashboard generation):

```bash
# 1. Install required packages
pip install -r requirements.txt

# 2. Run the complete end-to-end pipeline
python run_all.py
```

## 📊 Viewing the Results
When you run `python run_all.py` on a CUDA-enabled machine, it will automatically test all kernels across varying sequence lengths and compile the results. 
- The raw data is saved to `ablation_results.csv`.
- The data is then rendered into a beautiful UI dashboard located at `ui/report.html`. Open this file in your browser to view the interactive performance graphs comparing latency, throughput (TFLOPS), memory consumption, and accuracy!

## 📚 Further Reading
For a deep dive into the technical details, motivation, and system breakdown, refer to the other markdown files in this repository:
- `RESEARCH_GAPS.md`: The motivation and novelty behind the kernels.
- `SYSTEM_ARCHITECTURE.md`: A detailed breakdown of the codebase and its components.
- `PROJECT_PLAN.md`: The development milestones and roadmap.
