#pragma once

#include <filesystem>
#include <string_view>

#include "dl/tensor/tensor.hpp"

namespace dl::data {

/// Parses comma separated numbers, one row per line, into a [rows, columns] matrix. There is no
/// header; blank lines are skipped and spaces around a value are ignored. Throws
/// std::invalid_argument, naming the line, for anything that is not a number and for a row with a
/// different number of columns than the first one; also for text with no rows at all.
[[nodiscard]] Tensor parse_numeric_csv(std::string_view text);

/// parse_numeric_csv() of a whole file. Throws std::runtime_error if the file cannot be read.
[[nodiscard]] Tensor read_numeric_csv(const std::filesystem::path& path);

} // namespace dl::data
