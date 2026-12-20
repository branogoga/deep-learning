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
                    const std::vector<Dimension>& shape) {
    info.set_name(name);
    auto* tensor_type = info.mutable_type()->mutable_tensor_type();
    tensor_type->set_elem_type(::onnx::TensorProto::FLOAT);
    auto* proto_shape = tensor_type->mutable_shape();
    for (const Dimension& dimension : shape) {
        auto* proto_dimension = proto_shape->add_dim();
        if (const auto* size = std::get_if<std::int64_t>(&dimension)) {
            proto_dimension->set_dim_value(*size);
        } else {
            proto_dimension->set_dim_param(std::get<std::string>(dimension));
        }
    }
}

void set_attribute(::onnx::AttributeProto& attribute, const std::string& name,
                   const AttributeValue& value) {
    attribute.set_name(name);
    std::visit(
        [&attribute](const auto& typed_value) {
            using T = std::decay_t<decltype(typed_value)>;
            if constexpr (std::is_same_v<T, std::int64_t>) {
                attribute.set_type(::onnx::AttributeProto::INT);
                attribute.set_i(typed_value);
            } else if constexpr (std::is_same_v<T, float>) {
                attribute.set_type(::onnx::AttributeProto::FLOAT);
                attribute.set_f(typed_value);
            } else if constexpr (std::is_same_v<T, std::string>) {
                attribute.set_type(::onnx::AttributeProto::STRING);
                attribute.set_s(typed_value);
            } else {
                attribute.set_type(::onnx::AttributeProto::INTS);
                for (const std::int64_t i : typed_value) {
                    attribute.add_ints(i);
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
    auto* opset_import = model_->add_opset_import();
    opset_import->set_domain(""); // the default "ai.onnx" operator set
    opset_import->set_version(opset);
    model_->mutable_graph()->set_name(graph_name);
}

ModelBuilder::~ModelBuilder() = default;
ModelBuilder::ModelBuilder(ModelBuilder&&) noexcept = default;
ModelBuilder& ModelBuilder::operator=(ModelBuilder&&) noexcept = default;

void ModelBuilder::set_doc_string(const std::string& doc) {
    model_->set_doc_string(doc);
}

void ModelBuilder::add_input(const std::string& name, const std::vector<Dimension>& shape) {
    set_value_info(*model_->mutable_graph()->add_input(), name, shape);
}

void ModelBuilder::add_output(const std::string& name, const std::vector<Dimension>& shape) {
    set_value_info(*model_->mutable_graph()->add_output(), name, shape);
}

void ModelBuilder::add_initializer(const std::string& name, const Tensor& value) {
    auto* initializer = model_->mutable_graph()->add_initializer();
    initializer->set_name(name);
    initializer->set_data_type(::onnx::TensorProto::FLOAT);
    for (const Index dimension : value.shape()) {
        initializer->add_dims(static_cast<std::int64_t>(dimension));
    }
    for (const Scalar element : value.data()) {
        initializer->add_float_data(element);
    }
}

void ModelBuilder::add_node(const std::string& op_type, const std::vector<std::string>& inputs,
                            const std::vector<std::string>& outputs, const Attributes& attributes) {
    auto* node = model_->mutable_graph()->add_node();
    node->set_name(std::format("{}_{}", op_type, node_count_++));
    node->set_op_type(op_type);
    for (const auto& input : inputs) {
        node->add_input(input);
    }
    for (const auto& output : outputs) {
        node->add_output(output);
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
