#include <torch/extension.h>

torch::Tensor rmsnorm_forward(torch::Tensor x, torch::Tensor w, double eps);
torch::Tensor add_rmsnorm_forward(torch::Tensor x, torch::Tensor residual, torch::Tensor w, double eps);
torch::Tensor softmax_forward(torch::Tensor x);
torch::Tensor softmax3_forward(torch::Tensor x);
torch::Tensor attention_forward(torch::Tensor q, torch::Tensor k, torch::Tensor v, bool causal);
torch::Tensor attention_forward_version(torch::Tensor q, torch::Tensor k, torch::Tensor v, bool causal,
                                        int64_t version);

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
}
