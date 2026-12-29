#pragma once

#include <cstdint>
#include <filesystem>
#include <span>
#include <vector>

namespace dl::image {

/// A grayscale picture: `pixels` between 0 (black) and 1 (white), row by row from the top row,
/// each row from left to right.
struct GrayImage {
    int width{0};
    int height{0};
    std::vector<float> pixels{};

    [[nodiscard]] float at(int x, int y) const {
        return pixels[static_cast<std::size_t>(y) * static_cast<std::size_t>(width) +
                      static_cast<std::size_t>(x)];
    }
};

/// The bytes of a PGM file (portable gray map): "P5" (binary) or "P2" (text), the width, the
/// height and the largest value, separated by whitespace (comments start with '#'), then the
/// pixels. Values up to 255 take one byte in P5, larger ones two (most significant first).
/// Throws std::invalid_argument saying what is wrong.
[[nodiscard]] GrayImage parse_pgm(std::span<const std::uint8_t> bytes);
[[nodiscard]] GrayImage read_pgm(const std::filesystem::path& path);

/// A binary PGM file with 256 gray levels (values outside 0..1 are clipped).
[[nodiscard]] std::vector<std::uint8_t> pgm_bytes(const GrayImage& image);
void write_pgm(const std::filesystem::path& path, const GrayImage& image);

/// A grayscale PNG file, 8 bits per pixel, stored without compression (a PNG viewer, a browser
/// or GitHub shows it; it is just larger than it could be). Values outside 0..1 are clipped.
[[nodiscard]] std::vector<std::uint8_t> png_bytes(const GrayImage& image);
void write_png(const std::filesystem::path& path, const GrayImage& image);

/// The image stretched or shrunk to width x height by bilinear interpolation: each new pixel
/// mixes the four old pixels around its center. Throws std::invalid_argument for an empty image
/// or size.
[[nodiscard]] GrayImage resize(const GrayImage& image, int width, int height);

/// Images of the same size side by side, `columns` to a row, `gap` pixels of `background`
/// between them and around them. Throws std::invalid_argument if the list is empty or the sizes
/// differ.
[[nodiscard]] GrayImage montage(std::span<const GrayImage> images, int columns, int gap = 2,
                                float background = 1.0F);

/// The pixels shifted and scaled so that their average is `mean` and their standard deviation
/// `standard_deviation` (a constant image becomes all `mean`): the same photo taken brighter,
/// darker or with more contrast comes out the same, as long as nothing was clipped. The values
/// can leave 0..1.
[[nodiscard]] GrayImage normalized_brightness(const GrayImage& image, float mean = 0.5F,
                                              float standard_deviation = 0.15F);

/// The values stretched so that the smallest becomes 0 and the largest 1 (a constant image
/// becomes 0.5): how to show an image whose values aren't brightnesses, like an eigenface.
[[nodiscard]] GrayImage stretched_to_full_range(const GrayImage& image);

} // namespace dl::image
