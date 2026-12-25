#include "dl/data/csv.hpp"

#include <charconv>
#include <format>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace dl::data {

namespace {

std::string_view trim(std::string_view text) {
    const std::size_t first = text.find_first_not_of(" \t\r");
    if (first == std::string_view::npos) {
        return {};
    }
    const std::size_t last = text.find_last_not_of(" \t\r");
    return text.substr(first, last - first + 1);
}

} // namespace

Tensor parse_numeric_csv(std::string_view text) {
    std::vector<Scalar> values;
    Index columns = 0;
    Index rows = 0;
    Index line_number = 0;
    while (!text.empty()) {
        const std::size_t end_of_line = text.find('\n');
        std::string_view line = trim(text.substr(0, end_of_line));
        text.remove_prefix(end_of_line == std::string_view::npos ? text.size() : end_of_line + 1);
        ++line_number;
        if (line.empty()) {
            continue;
        }

        Index columns_in_line = 0;
        while (true) {
            const std::size_t comma = line.find(',');
            const std::string_view token = trim(line.substr(0, comma));
            Scalar value{};
            const auto [end, error] =
                std::from_chars(token.data(), token.data() + token.size(), value);
            if (token.empty() || error != std::errc{} || end != token.data() + token.size()) {
                throw std::invalid_argument(
                    std::format("CSV line {}: '{}' is not a number", line_number, token));
            }
            values.push_back(value);
            ++columns_in_line;
            if (comma == std::string_view::npos) {
                break;
            }
            line.remove_prefix(comma + 1);
        }

        if (rows == 0) {
            columns = columns_in_line;
        } else if (columns_in_line != columns) {
            throw std::invalid_argument(std::format("CSV line {}: {} columns, expected {}",
                                                    line_number, columns_in_line, columns));
        }
        ++rows;
    }
    if (rows == 0) {
        throw std::invalid_argument("CSV: no rows");
    }
    return Tensor({rows, columns}, std::move(values));
}

namespace {

std::string read_file(const std::filesystem::path& path) {
    std::ifstream file(path, std::ios::binary);
    if (!file) {
        throw std::runtime_error(std::format("cannot read '{}'", path.string()));
    }
    std::ostringstream contents;
    contents << file.rdbuf();
    return contents.str();
}

} // namespace

Tensor read_numeric_csv(const std::filesystem::path& path) {
    return parse_numeric_csv(read_file(path));
}

CsvRows parse_csv(std::string_view text) {
    CsvRows rows;
    Index line_number = 0;
    while (!text.empty()) {
        const std::size_t end_of_line = text.find('\n');
        std::string_view line = trim(text.substr(0, end_of_line));
        text.remove_prefix(end_of_line == std::string_view::npos ? text.size() : end_of_line + 1);
        ++line_number;
        if (line.empty()) {
            continue;
        }
        std::vector<std::string> fields;
        while (true) {
            const std::size_t comma = line.find(',');
            fields.emplace_back(trim(line.substr(0, comma)));
            if (comma == std::string_view::npos) {
                break;
            }
            line.remove_prefix(comma + 1);
        }
        if (!rows.empty() && fields.size() != rows.front().size()) {
            throw std::invalid_argument(std::format("CSV line {}: {} fields, expected {}",
                                                    line_number, fields.size(),
                                                    rows.front().size()));
        }
        rows.push_back(std::move(fields));
    }
    if (rows.empty()) {
        throw std::invalid_argument("CSV: no rows");
    }
    return rows;
}

CsvRows read_csv(const std::filesystem::path& path) {
    return parse_csv(read_file(path));
}

Scalar parse_csv_number(std::string_view field, Index row) {
    Scalar value{};
    const auto [end, error] = std::from_chars(field.data(), field.data() + field.size(), value);
    if (field.empty() || error != std::errc{} || end != field.data() + field.size()) {
        throw std::invalid_argument(std::format("CSV row {}: '{}' is not a number", row, field));
    }
    return value;
}

} // namespace dl::data
