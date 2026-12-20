#include "dl/onnx/model_builder.hpp"

#include <format>
#include <fstream>
#include <mutex>
#include <stdexcept>
#include <type_traits>
#include <utility>

#include <onnx/checker.h>
#include <onnx/defs/operator_sets.h>
#include <onnx/onnx_pb.h>

namespace dl::onnx {

namespace {

constexpr const char* kProducerName = "deep-learning";
constexpr const char* kProducerVersion = "0.1.0";

// The checker validates nodes against operator schemas (Gemm, Conv, ...). Conan's onnx package
// is built with __ONNX_DISABLE_STATIC_REGISTRATION, so the schemas must be registered
// explicitly, exactly once per process.
void ensure_operator_schemas_registered() {
#ifdef __ONNX_DISABLE_STATIC_REGISTRATION
    static std::once_flag once;
    std::call_once(once, [] { ::onnx::RegisterOnnxOperatorSetSchema(); });
#endif
}

void set_value_info(::onnx::ValueInfoProto& info, const std::string& name,
                    const std::vector<Dim>& shape) {
    info.set_name(name);
    auto* tensor_type = info.mutable_type()->mutable_tensor_type();
    tensor_type->set_elem_type(::onnx::TensorProto::FLOAT);
    auto* proto_shape = tensor_type->mutable_shape();
    for (const Dim& dim : shape) {
        auto* d = proto_shape->add_dim();
        if (const auto* size = std::get_if<std::int64_t>(&dim)) {
            d->set_dim_value(*size);
        } else {
            d->set_dim_param(std::get<std::string>(dim));
        }
    }
}

void set_attribute(::onnx::AttributeProto& attr, const std::string& name,
                   const AttributeValue& value) {
    attr.set_name(name);
    std::visit(
        [&attr](const auto& v) {
            using T = std::decay_t<decltype(v)>;
            if constexpr (std::is_same_v<T, std::int64_t>) {
                attr.set_type(::onnx::AttributeProto::INT);
                attr.set_i(v);
            } else if constexpr (std::is_same_v<T, float>) {
                attr.set_type(::onnx::AttributeProto::FLOAT);
                attr.set_f(v);
            } else if constexpr (std::is_same_v<T, std::string>) {
                attr.set_type(::onnx::AttributeProto::STRING);
                attr.set_s(v);
            } else {
                attr.set_type(::onnx::AttributeProto::INTS);
                for (const std::int64_t i : v) {
                    attr.add_ints(i);
                }
            }
        },
        value);
}

} // namespace

ModelBuilder::ModelBuilder(const std::string& graph_name, std::int64_t opset)
    : model_(std::make_unique<::onnx::ModelProto>()) {
    model_->set_ir_version(::onnx::IR_VERSION);
    model_->set_producer_name(kProducerName);
    model_->set_producer_version(kProducerVersion);
    auto* op = model_->add_opset_import();
    op->set_domain(""); // the default "ai.onnx" operator set
    op->set_version(opset);
    model_->mutable_graph()->set_name(graph_name);
}

ModelBuilder::~ModelBuilder() = default;
ModelBuilder::ModelBuilder(ModelBuilder&&) noexcept = default;
ModelBuilder& ModelBuilder::operator=(ModelBuilder&&) noexcept = default;

void ModelBuilder::set_doc_string(const std::string& doc) {
    model_->set_doc_string(doc);
}

void ModelBuilder::add_input(const std::string& name, const std::vector<Dim>& shape) {
    set_value_info(*model_->mutable_graph()->add_input(), name, shape);
}

void ModelBuilder::add_output(const std::string& name, const std::vector<Dim>& shape) {
    set_value_info(*model_->mutable_graph()->add_output(), name, shape);
}

void ModelBuilder::add_initializer(const std::string& name, const Tensor& value) {
    auto* t = model_->mutable_graph()->add_initializer();
    t->set_name(name);
    t->set_data_type(::onnx::TensorProto::FLOAT);
    for (const Index d : value.shape()) {
        t->add_dims(static_cast<std::int64_t>(d));
    }
    for (const Scalar v : value.data()) {
        t->add_float_data(v);
    }
}

void ModelBuilder::add_node(const std::string& op_type, const std::vector<std::string>& inputs,
                            const std::vector<std::string>& outputs, const Attributes& attributes) {
    auto* node = model_->mutable_graph()->add_node();
    node->set_name(std::format("{}_{}", op_type, node_count_++));
    node->set_op_type(op_type);
    for (const auto& in : inputs) {
        node->add_input(in);
    }
    for (const auto& out : outputs) {
        node->add_output(out);
    }
    for (const auto& [name, value] : attributes) {
        set_attribute(*node->add_attribute(), name, value);
    }
}

void ModelBuilder::check() const {
    ensure_operator_schemas_registered();
    try {
        ::onnx::checker::check_model(*model_);
    } catch (const std::exception& e) {
        throw std::runtime_error(std::format("invalid ONNX model: {}", e.what()));
    }
}

std::string ModelBuilder::serialize() const {
    check();
    std::string bytes;
    if (!model_->SerializeToString(&bytes)) {
        throw std::runtime_error("failed to serialize ONNX model");
    }
    return bytes;
}

void ModelBuilder::save(const std::filesystem::path& path) const {
    const std::string bytes = serialize();
    std::ofstream out(path, std::ios::binary);
    if (!out) {
        throw std::runtime_error(std::format("cannot write '{}'", path.string()));
    }
    out.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
    if (!out) {
        throw std::runtime_error(std::format("error while writing '{}'", path.string()));
    }
}

} // namespace dl::onnx
