#include "dl/onnx/model_builder.hpp"

#include <stdexcept>

#include <gtest/gtest.h>
#include <onnx/onnx_pb.h>

namespace dl::onnx {
namespace {

ModelBuilder make_linear_model() {
    ModelBuilder builder{"linear"};
    builder.add_input("x", {std::string{"batch"}, std::int64_t{2}});
    builder.add_initializer("w", Tensor({3, 2}, {1, 2, 3, 4, 5, 6}));
    builder.add_initializer("b", Tensor({3}, {0.5F, -1, 2}));
    builder.add_node("Gemm", {"x", "w", "b"}, {"y"}, {{"transB", std::int64_t{1}}});
    builder.add_output("y", {std::string{"batch"}, std::int64_t{3}});
    return builder;
}

TEST(OnnxModelBuilder, ProducesAValidModel) {
    const ModelBuilder builder = make_linear_model();
    EXPECT_NO_THROW(builder.check());

    ::onnx::ModelProto model;
    ASSERT_TRUE(model.ParseFromString(builder.serialize()));

    EXPECT_EQ(model.producer_name(), "deep-learning");
    ASSERT_EQ(model.opset_import_size(), 1);
    EXPECT_EQ(model.opset_import(0).version(), kDefaultOpset);

    const auto& graph = model.graph();
    EXPECT_EQ(graph.name(), "linear");
    ASSERT_EQ(graph.input_size(), 1);
    const auto& x_shape = graph.input(0).type().tensor_type().shape();
    ASSERT_EQ(x_shape.dim_size(), 2);
    EXPECT_EQ(x_shape.dim(0).dim_param(), "batch");
    EXPECT_EQ(x_shape.dim(1).dim_value(), 2);

    ASSERT_EQ(graph.initializer_size(), 2);
    const auto& w = graph.initializer(0);
    EXPECT_EQ(w.name(), "w");
    ASSERT_EQ(w.dims_size(), 2);
    EXPECT_EQ(w.dims(0), 3);
    EXPECT_EQ(w.dims(1), 2);
    ASSERT_EQ(w.float_data_size(), 6);
    EXPECT_FLOAT_EQ(w.float_data(5), 6.0F);

    ASSERT_EQ(graph.node_size(), 1);
    const auto& node = graph.node(0);
    EXPECT_EQ(node.op_type(), "Gemm");
    ASSERT_EQ(node.attribute_size(), 1);
    EXPECT_EQ(node.attribute(0).name(), "transB");
    EXPECT_EQ(node.attribute(0).i(), 1);
}

TEST(OnnxModelBuilder, CheckerRejectsUnknownOperator) {
    ModelBuilder builder{"bad"};
    builder.add_input("x", {std::int64_t{1}});
    builder.add_node("NoSuchOp", {"x"}, {"y"});
    builder.add_output("y", {std::int64_t{1}});
    EXPECT_THROW(builder.check(), std::runtime_error);
    EXPECT_THROW((void)builder.serialize(), std::runtime_error);
}

TEST(OnnxModelBuilder, CheckerRejectsUndefinedInput) {
    ModelBuilder builder{"bad"};
    builder.add_input("x", {std::int64_t{1}});
    builder.add_node("Relu", {"not_defined"}, {"y"});
    builder.add_output("y", {std::int64_t{1}});
    EXPECT_THROW(builder.check(), std::runtime_error);
}

} // namespace
} // namespace dl::onnx
