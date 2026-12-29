#pragma once

#include <filesystem>
#include <string>
#include <vector>

#include "dl/image/image.hpp"

namespace dl::image {

/// One photo of a person: the name of their folder, the file name, the picture.
struct FacePhoto {
    std::string person;
    std::string file;
    GrayImage image;
};

/// Every .pgm file in the subfolders of `directory`, one subfolder per person, as in the
/// AT&T Database of Faces (s1/1.pgm ... s40/10.pgm). Folders and files are taken in natural
/// order (shorter names first, so s2 comes before s10), so the result doesn't depend on the
/// file system. Throws std::runtime_error if the directory doesn't exist or holds no photos.
[[nodiscard]] std::vector<FacePhoto> load_face_photos(const std::filesystem::path& directory);

} // namespace dl::image
