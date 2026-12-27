#include "commands/data_files.hpp"

#include <format>
#include <stdexcept>

namespace dl::cli {

std::filesystem::path find_data_file(const std::filesystem::path& path) {
    if (std::filesystem::exists(path)) {
        return path;
    }
    if (path.is_relative()) {
        // DL_SOURCE_DIRECTORY is set by CMake to the repository root.
        const std::filesystem::path in_source = std::filesystem::path{DL_SOURCE_DIRECTORY} / path;
        if (std::filesystem::exists(in_source)) {
            return in_source;
        }
        throw std::runtime_error(
            std::format("data file not found: {} (nor {})", path.string(), in_source.string()));
    }
    throw std::runtime_error(std::format("data file not found: {}", path.string()));
}

} // namespace dl::cli
