#pragma once

#include <filesystem>

namespace dl::cli {

/// The data sets that are small enough to live in the repository, in datasets/.
inline constexpr const char* iris_data_file = "datasets/iris/iris.data";
inline constexpr const char* breast_cancer_data_file = "datasets/breast_cancer/wdbc.data";

/// The path as given if it exists. Otherwise, for a relative path, the same path inside the
/// source tree, so `dl train iris` finds datasets/ from the build directory too. Throws
/// std::runtime_error naming both places if the file is in neither.
[[nodiscard]] std::filesystem::path find_data_file(const std::filesystem::path& path);

} // namespace dl::cli
