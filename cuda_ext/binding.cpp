// binding.cpp
// Exposes fused_attention_forward() from fused_attention_kernel.cu to Python.

#include <torch/extension.h>

torch::Tensor fused_attention_forward(
    torch::Tensor q, torch::Tensor k, torch::Tensor v, bool causal);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("forward", &fused_attention_forward,
          "Fused attention forward (CUDA, hand-written kernel)",
          py::arg("q"), py::arg("k"), py::arg("v"), py::arg("causal") = false);
}
