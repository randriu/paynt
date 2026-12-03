#include "src/synthesis/synthesis.h"

#include "Certificates.h"

void bindings_certificates(py::module& m) {
    py::class_<synthesis::CertifiedBounds<double>>(m, "CertifiedBounds", "Bounds on the value of every state that a Storm certificate proves")
        .def_readonly("valid", &synthesis::CertifiedBounds<double>::valid, "whether the certificate passed Storm's check against the model")
        .def_property_readonly("has_lower", [](synthesis::CertifiedBounds<double> const& bounds) { return !bounds.lower.empty(); })
        .def_property_readonly("has_upper", [](synthesis::CertifiedBounds<double> const& bounds) { return !bounds.upper.empty(); })
        .def("lower", [](synthesis::CertifiedBounds<double> const& bounds, uint64_t state) { return bounds.lower.at(state); }, py::arg("state"))
        .def("upper", [](synthesis::CertifiedBounds<double> const& bounds, uint64_t state) { return bounds.upper.at(state); }, py::arg("state"));

    m.def("certified_bounds", &synthesis::certifiedBounds<double>, py::arg("environment"), py::arg("model"), py::arg("formula"),
        py::call_guard<py::gil_scoped_release>());
    m.def("certify_result", &synthesis::certifyResult<double>, py::arg("environment"), py::arg("model"), py::arg("formula"), py::arg("result"),
        py::call_guard<py::gil_scoped_release>());
    m.def("is_certifiable", &synthesis::isCertifiable, py::arg("formula"));
    m.def("set_certificate_method", &synthesis::setCertificateMethod, py::arg("environment"), py::arg("method"), py::arg("topological") = false);
}
