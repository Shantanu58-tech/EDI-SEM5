# Project Plan

## Milestones

| # | Milestone | Deliverable | Depends on |
|---|---|---|---|
| 1 | Baseline + correctness harness | `baseline_attention.py`, `tests/test_correctness.py` passing (CPU pre-flight runs anywhere; GPU gate needs CUDA+Triton) | — |
| 2 | Dense fused kernel (Triton) | `triton_fused_attention.py` matches SDPA within tolerance | 1 |
| 3 | Dense fused kernel (raw CUDA) | `cuda_ext/` compiles and matches SDPA within tolerance | 1 |
| 4 | Hardware-aware autotuner | `autotuner.py` produces a valid cached config on your target GPU | 2 |
| 5 | INT8 fused kernel | `triton_fused_attention_int8.py` matches SDPA within a stated INT8 error tolerance | 2, 4 |
| 6 | Sparse fused kernel | `triton_fused_attention_sparse.py` matches a masked-reference implementation | 2, 4 |
| 6b | Decode fused-QKV kernel (optional bonus) | `triton_fused_attention_qkv.py` matches the unfused "GEMV-project + SDPA" path at batch=1/seq=1 | 2 |
| 7 | Full ablation study | `ablation_study.py` produces the CSV the report's plots are built from | 2–6b |
| 8 | Report / paper draft | Written report using `RESEARCH_GAPS.md` as the motivation section and the ablation CSV (`plot_results.py` figures) as the results section | 7 |
| 9 | Presentation | Slide deck summarizing architecture (from `SYSTEM_ARCHITECTURE.md`) + top 3 results | 8 |

## Suggested role division across a 5-person team

This is a suggestion, not a requirement — adapt to who's strongest where:

- **Kernel engineer(s) (2 people):** own milestones 2, 3, 5, 6 — the actual
  Triton/CUDA code. This is the most technically deep work and benefits from
  two people pair-debugging, since kernel bugs are notoriously hard to
  diagnose alone (wrong numerical results with no error message).
- **Systems/benchmarking lead (1 person):** owns milestones 4, 7 — the
  autotuner and the ablation harness. This role also owns "is this benchmark
  actually fair" (warmup iterations, cache clearing, correct FLOPs formula).
- **Correctness/testing lead (1 person):** owns milestone 1 and keeps
  `tests/test_correctness.py` growing as new kernels are added — every new
  kernel variant must pass this gate before its numbers are trusted.
- **Report/writing lead (1 person):** owns milestone 8 — translating
  `RESEARCH_GAPS.md` and the ablation CSV into a coherent paper, plus
  milestone 9. Should sit in on kernel debugging sessions to understand
  *why* numbers look the way they do, not just transcribe them.

## Suggested timeline (assuming a semester-length project)

- **Weeks 1–2:** Milestone 1. Get the baseline and test harness solid before
  writing a single line of kernel code — every subsequent milestone is
  measured against this.
- **Weeks 3–5:** Milestones 2–3 in parallel (Triton and CUDA tracks).
- **Weeks 6–7:** Milestone 4 (autotuner), unblocks 5 and 6.
- **Weeks 8–9:** Milestones 5–6 in parallel.
- **Weeks 10–11:** Milestone 7 — this always takes longer than planned;
  budget real time for kernels that hang, OOM, or silently return wrong
  numbers under specific shapes.
- **Weeks 12–13:** Milestones 8–9, plus a buffer week for the inevitable
  "the demo GPU is different from the dev GPU" surprise.

## Risk register (things that commonly derail this exact project)

- **Different GPU for demo day than for development** — the whole point of
  the autotuner is to make this a non-issue; test it explicitly on a second
  GPU before the deadline, don't assume.
- **INT8 kernel "works" but accuracy silently degrades** — always report the
  accuracy delta next to the speedup, never speedup alone.
- **Sparse kernel edge cases at sequence-length boundaries** — the trickiest
  correctness bugs in this whole project will live here; budget real debugging
  time, don't leave it for the last week.
