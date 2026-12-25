#pragma once

#include <filesystem>
#include <string>
#include <string_view>
#include <vector>

#include "dl/tensor/tensor.hpp"

namespace dl::data {

/// Parses comma separated numbers, one row per line, into a [rows, columns] matrix. There is no
/// header; blank lines are skipped and spaces around a value are ignored. Throws
/// std::invalid_argument, naming the line, for anything that is not a number and for a row with a
/// different number of columns than the first one; also for text with no rows at all.
[[nodiscard]] Tensor parse_numeric_csv(std::string_view text);

/// parse_numeric_csv() of a whole file. Throws std::runtime_error if the file cannot be read.
[[nodiscard]] Tensor read_numeric_csv(const std::filesystem::path& path);

/// Rows of text fields, for files that mix numbers and words (such as class names).
using CsvRows = std::vector<std::vector<std::string>>;

/// Splits comma separated text into rows of fields, one row per line. Blank lines are skipped and
/// spaces around a field are trimmed; there is no quoting. Throws std::invalid_argument, naming
/// the line, for a row with a different number of fields than the first one, and for no rows.
[[nodiscard]] CsvRows parse_csv(std::string_view text);

/// parse_csv() of a whole file. Throws std::runtime_error if the file cannot be read.
[[nodiscard]] CsvRows read_csv(const std::filesystem::path& path);

/// The number in a CSV field. Throws std::invalid_argument naming the field and the row (counted
/// from 1) if it isn't one.
[[nodiscard]] Scalar parse_csv_number(std::string_view field, Index row);

} // namespace dl::data
