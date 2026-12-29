#include <torch/extension.h>

torch::Tensor rmsnorm_forward(torch::Tensor x, torch::Tensor w, double eps);
torch::Tensor add_rmsnorm_forward(torch::Tensor x, torch::Tensor residual, torch::Tensor w, double eps);
torch::Tensor softmax_forward(torch::Tensor x);
torch::Tensor softmax3_forward(torch::Tensor x);
torch::Tensor attention_forward(torch::Tensor q, torch::Tensor k, torch::Tensor v, bool causal);
torch::Tensor attention_forward_version(torch::Tensor q, torch::Tensor k, torch::Tensor v, bool causal,
                                        int64_t version);
// Experiment-only variants (bench/gaps.py). Not used by the default API paths.
torch::Tensor softmax_1exp_forward(torch::Tensor x);
torch::Tensor softmax_variant_forward(torch::Tensor x, int64_t variant);
torch::Tensor attention_forward_variant(torch::Tensor q, torch::Tensor k, torch::Tensor v, bool causal,
                                        int64_t version, int64_t Bc, bool fastexp);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("rmsnorm", &rmsnorm_forward, "RMSNorm (CUDA, fp32)", py::arg("x"), py::arg("w"), py::arg("eps") = 1e-6);
    m.def("add_rmsnorm", &add_rmsnorm_forward,
          "Fused residual add + RMSNorm (CUDA, fp32). Updates residual in place, returns y.", py::arg("x"),
          py::arg("residual"), py::arg("w"), py::arg("eps") = 1e-6);
    m.def("softmax", &softmax_forward, "Row softmax, online max/sum in one read pass (CUDA, fp32)");
    m.def("softmax3", &softmax3_forward, "Row softmax, classic three-pass (CUDA, fp32), ablation baseline");
    m.def("attention", &attention_forward, "Tiled fused attention, default version v2 (CUDA, fp32)", py::arg("q"),
          py::arg("k"), py::arg("v"), py::arg("causal") = false);
    m.def("attention_version", &attention_forward_version, "Tiled fused attention, explicit version 1/2/3",
          py::arg("q"), py::arg("k"), py::arg("v"), py::arg("causal"), py::arg("version"));
    m.def("softmax_1exp", &softmax_1exp_forward,
          "Experiment: online softmax with one expf per element in the common case (G20)");
    m.def("softmax_variant", &softmax_variant_forward,
          "Experiment: online softmax with per-thread sum 0 serial, 1 kahan, 2 pairwise, 3 fp64 (accuracy study)",
          py::arg("x"), py::arg("variant"));
    m.def("attention_variant", &attention_forward_variant,
          "Experiment: attention v1/v2 at a chosen tile size Bc, optionally v2 with __expf (G13, G18, G21)",
          py::arg("q"), py::arg("k"), py::arg("v"), py::arg("causal"), py::arg("version"), py::arg("Bc"),
          py::arg("fastexp") = false);
}
