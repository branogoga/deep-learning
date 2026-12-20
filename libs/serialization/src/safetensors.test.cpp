#include "dl/serialization/safetensors.hpp"

#include <cstdint>
#include <cstring>
#include <filesystem>
#include <stdexcept>
#include <string>

#include <gtest/gtest.h>
#include <nlohmann/json.hpp>

namespace dl::serialization {
namespace {

std::uint64_t header_size_of(const std::string& bytes) {
    std::uint64_t n = 0;
    for (std::size_t i = 0; i < 8; ++i) {
        n |= static_cast<std::uint64_t>(static_cast<unsigned char>(bytes[i])) << (8 * i);
    }
    return n;
}

nlohmann::json header_of(const std::string& bytes) {
    return nlohmann::json::parse(bytes.substr(8, header_size_of(bytes)));
}

// Builds a file by hand, exactly as the specification describes, independent of
// serialize_safetensors.
std::string handmade_file(const std::string& header, const std::vector<float>& values) {
    std::string out;
    for (std::size_t i = 0; i < 8; ++i) {
        out.push_back(static_cast<char>((header.size() >> (8 * i)) & 0xFFU));
    }
    out += header;
    out.append(reinterpret_cast<const char*>(values.data()), values.size() * sizeof(float));
    return out;
}

TEST(Safetensors, RoundTripsTensorsAndMetadata) {
    const TensorMap tensors{
        {"weight", Tensor({2, 3}, {1, 2, 3, 4, 5, 6})},
        {"bias", Tensor({3}, {-1.5F, 0, 1e-7F})},
        {"scalar", Tensor(Tensor::Shape{}, 42.0F)},
    };
    const Metadata metadata{{"model", "test"}, {"version", "1"}};

    const Safetensors loaded = deserialize_safetensors(serialize_safetensors(tensors, metadata));
    EXPECT_EQ(loaded.tensors, tensors);
    EXPECT_EQ(loaded.metadata, metadata);
}

TEST(Safetensors, LayoutFollowsTheSpec) {
    const std::string bytes = serialize_safetensors(
        {{"a", Tensor({2}, {1, 2})}, {"b", Tensor({1, 1}, {3})}}, {{"k", "v"}});

    const std::uint64_t n = header_size_of(bytes);
    EXPECT_EQ((8 + n) % 8, 0U) << "data block must start 8-byte aligned";
    EXPECT_EQ(bytes.size(), 8 + n + 3 * sizeof(float));

    const nlohmann::json header = header_of(bytes);
    EXPECT_EQ(header["__metadata__"]["k"], "v");
    EXPECT_EQ(header["a"]["dtype"], "F32");
    EXPECT_EQ(header["a"]["shape"], nlohmann::json::array({2}));
    EXPECT_EQ(header["a"]["data_offsets"], nlohmann::json::array({0, 8}));
    EXPECT_EQ(header["b"]["shape"], nlohmann::json::array({1, 1}));
    EXPECT_EQ(header["b"]["data_offsets"], nlohmann::json::array({8, 12}));

    float b = 0;
    std::memcpy(&b, bytes.data() + 8 + n + 8, sizeof(float));
    EXPECT_FLOAT_EQ(b, 3.0F);
}

TEST(Safetensors, ReadsAHandmadeFile) {
    const std::string header =
        R"({"__metadata__":{"format":"pt"},"x":{"dtype":"F32","shape":[2,2],"data_offsets":[0,16]}})";
    const Safetensors st = deserialize_safetensors(handmade_file(header, {1, 2, 3, 4}));
    ASSERT_EQ(st.tensors.count("x"), 1U);
    EXPECT_EQ(st.tensors.at("x"), Tensor({2, 2}, {1, 2, 3, 4}));
    EXPECT_EQ(st.metadata.at("format"), "pt");
}

TEST(Safetensors, RejectsMalformedInput) {
    EXPECT_THROW((void)deserialize_safetensors("abc"), std::runtime_error);

    std::string huge_header = handmade_file("{}", {});
    huge_header[0] = '\x7F'; // header size larger than the file
    EXPECT_THROW((void)deserialize_safetensors(huge_header), std::runtime_error);

    EXPECT_THROW((void)deserialize_safetensors(handmade_file("not json", {})), std::runtime_error);
    EXPECT_THROW((void)deserialize_safetensors(handmade_file("[1, 2]", {})), std::runtime_error);

    const auto with_entry = [](const std::string& entry, const std::vector<float>& data) {
        return handmade_file(R"({"x":)" + entry + "}", data);
    };
    EXPECT_THROW((void)deserialize_safetensors(
                     with_entry(R"({"dtype":"F16","shape":[2],"data_offsets":[0,4]})", {1})),
                 std::runtime_error)
        << "unsupported dtype";
    EXPECT_THROW((void)deserialize_safetensors(
                     with_entry(R"({"dtype":"F32","shape":[3],"data_offsets":[0,8]})", {1, 2})),
                 std::runtime_error)
        << "offsets do not match shape";
    EXPECT_THROW((void)deserialize_safetensors(
                     with_entry(R"({"dtype":"F32","shape":[2],"data_offsets":[0,8]})", {1})),
                 std::runtime_error)
        << "offsets beyond the data";
    EXPECT_THROW((void)deserialize_safetensors(with_entry(R"({"dtype":"F32"})", {})),
                 std::runtime_error)
        << "missing fields";
}

TEST(Safetensors, RejectsReservedTensorName) {
    EXPECT_THROW((void)serialize_safetensors({{"__metadata__", Tensor({1})}}),
                 std::invalid_argument);
}

TEST(Safetensors, SavesAndLoadsFiles) {
    const auto path =
        std::filesystem::path(::testing::TempDir()) / "dl_safetensors_test.safetensors";
    const TensorMap tensors{{"w", Tensor({2}, {0.25F, -4})}};
    save_safetensors(path, tensors, {{"model", "x"}});

    const Safetensors loaded = load_safetensors(path);
    EXPECT_EQ(loaded.tensors, tensors);
    EXPECT_EQ(loaded.metadata.at("model"), "x");
    std::filesystem::remove(path);

    EXPECT_THROW((void)load_safetensors(path), std::runtime_error);
}

} // namespace
} // namespace dl::serialization
