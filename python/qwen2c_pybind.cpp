#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include "qwen2c/model/model.h"

namespace py = pybind11;

PYBIND11_MODULE(_qwen2c, m) {
    py::class_<Qwen2Model>(m, "Qwen2Model")
        .def_static("load", [](const std::string& path, int device) {
            return load_qwen2_model(path, device);
        })
        .def("forward", [](Qwen2Model& self, /* arguments */) {
            // wrap Tensor to python-friendly objects
        });
}