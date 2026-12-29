#include "dl/image/faces.hpp"

#include <algorithm>
#include <format>
#include <stdexcept>

namespace dl::image {

namespace {

/// Shorter names first, then alphabetical: s2 before s10, 9.pgm before 10.pgm.
bool natural_less(const std::filesystem::path& a, const std::filesystem::path& b) {
    const std::string first = a.filename().string();
    const std::string second = b.filename().string();
    return first.size() != second.size() ? first.size() < second.size() : first < second;
}

} // namespace

std::vector<FacePhoto> load_face_photos(const std::filesystem::path& directory) {
    if (!std::filesystem::is_directory(directory)) {
        throw std::runtime_error(
            std::format("load_face_photos: '{}' is not a directory", directory.string()));
    }
    std::vector<std::filesystem::path> people;
    for (const auto& entry : std::filesystem::directory_iterator(directory)) {
        if (entry.is_directory()) {
            people.push_back(entry.path());
        }
    }
    std::ranges::sort(people, natural_less);

    std::vector<FacePhoto> photos;
    for (const auto& person : people) {
        std::vector<std::filesystem::path> files;
        for (const auto& entry : std::filesystem::directory_iterator(person)) {
            if (entry.is_regular_file() && entry.path().extension() == ".pgm") {
                files.push_back(entry.path());
            }
        }
        std::ranges::sort(files, natural_less);
        for (const auto& file : files) {
            photos.push_back({.person = person.filename().string(),
                              .file = file.filename().string(),
                              .image = read_pgm(file)});
        }
    }
    if (photos.empty()) {
        throw std::runtime_error(std::format(
            "load_face_photos: no .pgm photos in the subfolders of '{}'", directory.string()));
    }
    return photos;
}

} // namespace dl::image
