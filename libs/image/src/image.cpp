#include "dl/image/image.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <format>
#include <fstream>
#include <iterator>
#include <limits>
#include <stdexcept>
#include <string>

namespace dl::image {

namespace {

std::vector<std::uint8_t> read_file(const std::filesystem::path& path) {
    std::ifstream file(path, std::ios::binary);
    if (!file) {
        throw std::runtime_error(std::format("cannot open '{}'", path.string()));
    }
    return {std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
}

void write_file(const std::filesystem::path& path, const std::vector<std::uint8_t>& bytes) {
    std::ofstream file(path, std::ios::binary);
    file.write(reinterpret_cast<const char*>(bytes.data()),
               static_cast<std::streamsize>(bytes.size()));
    if (!file) {
        throw std::runtime_error(std::format("cannot write '{}'", path.string()));
    }
}

std::uint8_t to_byte(float value) {
    return static_cast<std::uint8_t>(std::lround(std::clamp(value, 0.0F, 1.0F) * 255.0F));
}

void check_size(const GrayImage& image, const char* function) {
    if (image.width <= 0 || image.height <= 0 ||
        image.pixels.size() !=
            static_cast<std::size_t>(image.width) * static_cast<std::size_t>(image.height)) {
        throw std::invalid_argument(
            std::format("{}: the image is empty or its size is wrong", function));
    }
}

/// Reads the whitespace-separated numbers of a PGM header (and of P2 pixels), skipping comments.
class PgmReader {
public:
    explicit PgmReader(std::span<const std::uint8_t> bytes) : bytes_(bytes) {}

    unsigned number() {
        skip_whitespace_and_comments();
        if (at_ >= bytes_.size() || bytes_[at_] < '0' || bytes_[at_] > '9') {
            throw std::invalid_argument("parse_pgm: expected a number");
        }
        unsigned value = 0;
        while (at_ < bytes_.size() && bytes_[at_] >= '0' && bytes_[at_] <= '9') {
            value = value * 10U + static_cast<unsigned>(bytes_[at_] - '0');
            if (value > 1'000'000U) {
                throw std::invalid_argument("parse_pgm: a number is too large");
            }
            ++at_;
        }
        return value;
    }

    std::size_t position() const { return at_; }

private:
    void skip_whitespace_and_comments() {
        while (at_ < bytes_.size()) {
            const std::uint8_t c = bytes_[at_];
            if (c == '#') {
                while (at_ < bytes_.size() && bytes_[at_] != '\n') {
                    ++at_;
                }
            } else if (c == ' ' || c == '\t' || c == '\n' || c == '\r') {
                ++at_;
            } else {
                return;
            }
        }
    }

    std::span<const std::uint8_t> bytes_;
    std::size_t at_{2};
};

std::uint32_t crc32(std::span<const std::uint8_t> bytes) {
    static const std::array<std::uint32_t, 256> table = [] {
        std::array<std::uint32_t, 256> result{};
        for (std::uint32_t n = 0; n < 256; ++n) {
            std::uint32_t c = n;
            for (int bit = 0; bit < 8; ++bit) {
                c = (c & 1U) != 0 ? 0xEDB88320U ^ (c >> 1U) : c >> 1U;
            }
            result[n] = c;
        }
        return result;
    }();
    std::uint32_t c = 0xFFFFFFFFU;
    for (const std::uint8_t b : bytes) {
        c = table[(c ^ b) & 0xFFU] ^ (c >> 8U);
    }
    return c ^ 0xFFFFFFFFU;
}

void append_u32_big_endian(std::vector<std::uint8_t>& out, std::uint32_t value) {
    for (int shift = 24; shift >= 0; shift -= 8) {
        out.push_back(static_cast<std::uint8_t>(value >> static_cast<unsigned>(shift)));
    }
}

void append_chunk(std::vector<std::uint8_t>& out, const char* type,
                  const std::vector<std::uint8_t>& data) {
    append_u32_big_endian(out, static_cast<std::uint32_t>(data.size()));
    const std::size_t start = out.size();
    out.insert(out.end(), type, type + 4);
    out.insert(out.end(), data.begin(), data.end());
    append_u32_big_endian(out, crc32(std::span(out).subspan(start)));
}

} // namespace

GrayImage parse_pgm(std::span<const std::uint8_t> bytes) {
    if (bytes.size() < 2 || bytes[0] != 'P' || (bytes[1] != '5' && bytes[1] != '2')) {
        throw std::invalid_argument("parse_pgm: not a PGM file (it must start with P5 or P2)");
    }
    const bool binary = bytes[1] == '5';
    PgmReader reader(bytes);
    const unsigned width = reader.number();
    const unsigned height = reader.number();
    const unsigned largest = reader.number();
    if (width == 0 || height == 0 || width > 65536 || height > 65536) {
        throw std::invalid_argument(std::format("parse_pgm: a size of {} x {}", width, height));
    }
    if (largest == 0 || largest > 65535) {
        throw std::invalid_argument(std::format("parse_pgm: a largest value of {}", largest));
    }
    GrayImage image{.width = static_cast<int>(width),
                    .height = static_cast<int>(height),
                    .pixels = std::vector<float>(static_cast<std::size_t>(width) * height)};
    const auto scale = static_cast<float>(largest);
    if (binary) {
        const std::size_t start = reader.position() + 1; // one whitespace after the header
        const std::size_t bytes_per_pixel = largest > 255 ? 2 : 1;
        if (start + image.pixels.size() * bytes_per_pixel > bytes.size()) {
            throw std::invalid_argument("parse_pgm: the file ends before the last pixel");
        }
        for (std::size_t i = 0; i < image.pixels.size(); ++i) {
            const std::size_t at = start + i * bytes_per_pixel;
            const unsigned value =
                bytes_per_pixel == 2 ? (unsigned{bytes[at]} << 8U) | bytes[at + 1] : bytes[at];
            image.pixels[i] = static_cast<float>(std::min(value, largest)) / scale;
        }
    } else {
        for (float& pixel : image.pixels) {
            pixel = static_cast<float>(std::min(reader.number(), largest)) / scale;
        }
    }
    return image;
}

GrayImage read_pgm(const std::filesystem::path& path) {
    const std::vector<std::uint8_t> bytes = read_file(path);
    try {
        return parse_pgm(bytes);
    } catch (const std::invalid_argument& error) {
        throw std::invalid_argument(std::format("{} ({})", error.what(), path.string()));
    }
}

std::vector<std::uint8_t> pgm_bytes(const GrayImage& image) {
    check_size(image, "pgm_bytes");
    const std::string header = std::format("P5\n{} {}\n255\n", image.width, image.height);
    std::vector<std::uint8_t> bytes(header.begin(), header.end());
    std::ranges::transform(image.pixels, std::back_inserter(bytes), to_byte);
    return bytes;
}

void write_pgm(const std::filesystem::path& path, const GrayImage& image) {
    write_file(path, pgm_bytes(image));
}

std::vector<std::uint8_t> png_bytes(const GrayImage& image) {
    check_size(image, "png_bytes");
    const auto width = static_cast<std::size_t>(image.width);
    const auto height = static_cast<std::size_t>(image.height);

    // The pixels as the PNG filter step sees them: each row starts with its filter type, 0 (none).
    std::vector<std::uint8_t> raw;
    raw.reserve(height * (width + 1));
    for (std::size_t y = 0; y < height; ++y) {
        raw.push_back(0);
        for (std::size_t x = 0; x < width; ++x) {
            raw.push_back(to_byte(image.pixels[y * width + x]));
        }
    }

    // A zlib stream of "stored" deflate blocks (at most 65535 bytes each, no compression), then
    // the Adler-32 checksum of the raw bytes.
    std::vector<std::uint8_t> zlib{0x78, 0x01};
    for (std::size_t start = 0;; start += 65535) {
        const std::size_t length = std::min<std::size_t>(65535, raw.size() - start);
        const bool last = start + length >= raw.size();
        zlib.push_back(last ? 1 : 0);
        const auto n = static_cast<std::uint16_t>(length);
        const auto complement = static_cast<std::uint16_t>(~n);
        zlib.insert(zlib.end(), {static_cast<std::uint8_t>(n), static_cast<std::uint8_t>(n >> 8U),
                                 static_cast<std::uint8_t>(complement),
                                 static_cast<std::uint8_t>(complement >> 8U)});
        zlib.insert(zlib.end(), raw.begin() + static_cast<std::ptrdiff_t>(start),
                    raw.begin() + static_cast<std::ptrdiff_t>(start + length));
        if (last) {
            break;
        }
    }
    std::uint32_t a = 1;
    std::uint32_t b = 0;
    for (const std::uint8_t byte : raw) {
        a = (a + byte) % 65521U;
        b = (b + a) % 65521U;
    }
    append_u32_big_endian(zlib, (b << 16U) | a);

    std::vector<std::uint8_t> png{0x89, 'P', 'N', 'G', '\r', '\n', 0x1A, '\n'};
    std::vector<std::uint8_t> header;
    append_u32_big_endian(header, static_cast<std::uint32_t>(width));
    append_u32_big_endian(header, static_cast<std::uint32_t>(height));
    header.insert(header.end(), {8, 0, 0, 0, 0}); // 8-bit grayscale, the standard methods
    append_chunk(png, "IHDR", header);
    append_chunk(png, "IDAT", zlib);
    append_chunk(png, "IEND", {});
    return png;
}

void write_png(const std::filesystem::path& path, const GrayImage& image) {
    write_file(path, png_bytes(image));
}

GrayImage resize(const GrayImage& image, int width, int height) {
    check_size(image, "resize");
    if (width <= 0 || height <= 0) {
        throw std::invalid_argument(std::format("resize: a size of {} x {}", width, height));
    }
    GrayImage result{.width = width,
                     .height = height,
                     .pixels = std::vector<float>(static_cast<std::size_t>(width) *
                                                  static_cast<std::size_t>(height))};
    const double x_scale = static_cast<double>(image.width) / width;
    const double y_scale = static_cast<double>(image.height) / height;
    for (int y = 0; y < height; ++y) {
        // The center of the new pixel, in the old pixels' coordinates (their centers are at
        // 0.5, 1.5, ...), kept inside the image.
        const double source_y =
            std::clamp((y + 0.5) * y_scale - 0.5, 0.0, static_cast<double>(image.height - 1));
        const int y0 = static_cast<int>(source_y);
        const int y1 = std::min(y0 + 1, image.height - 1);
        const double fy = source_y - y0;
        for (int x = 0; x < width; ++x) {
            const double source_x =
                std::clamp((x + 0.5) * x_scale - 0.5, 0.0, static_cast<double>(image.width - 1));
            const int x0 = static_cast<int>(source_x);
            const int x1 = std::min(x0 + 1, image.width - 1);
            const double fx = source_x - x0;
            const double top = (1 - fx) * image.at(x0, y0) + fx * image.at(x1, y0);
            const double bottom = (1 - fx) * image.at(x0, y1) + fx * image.at(x1, y1);
            result.pixels[static_cast<std::size_t>(y) * static_cast<std::size_t>(width) +
                          static_cast<std::size_t>(x)] =
                static_cast<float>((1 - fy) * top + fy * bottom);
        }
    }
    return result;
}

GrayImage montage(std::span<const GrayImage> images, int columns, int gap, float background) {
    if (images.empty() || columns <= 0 || gap < 0) {
        throw std::invalid_argument("montage: no images, or a wrong number of columns or gap");
    }
    const int tile_width = images.front().width;
    const int tile_height = images.front().height;
    for (const GrayImage& image : images) {
        check_size(image, "montage");
        if (image.width != tile_width || image.height != tile_height) {
            throw std::invalid_argument("montage: the images differ in size");
        }
    }
    const int count = static_cast<int>(images.size());
    const int used_columns = std::min(columns, count);
    const int rows = (count + columns - 1) / columns;
    GrayImage result{.width = used_columns * (tile_width + gap) + gap,
                     .height = rows * (tile_height + gap) + gap};
    result.pixels.assign(static_cast<std::size_t>(result.width) *
                             static_cast<std::size_t>(result.height),
                         background);
    for (int i = 0; i < count; ++i) {
        const int left = gap + (i % columns) * (tile_width + gap);
        const int top = gap + (i / columns) * (tile_height + gap);
        const GrayImage& tile = images[static_cast<std::size_t>(i)];
        for (int y = 0; y < tile_height; ++y) {
            std::copy_n(
                tile.pixels.begin() + static_cast<std::ptrdiff_t>(y) * tile_width, tile_width,
                result.pixels.begin() + static_cast<std::ptrdiff_t>(top + y) * result.width + left);
        }
    }
    return result;
}

GrayImage normalized_brightness(const GrayImage& image, float mean, float standard_deviation) {
    GrayImage result = image;
    if (image.pixels.empty()) {
        return result;
    }
    double sum = 0;
    for (const float pixel : image.pixels) {
        sum += pixel;
    }
    const double average = sum / static_cast<double>(image.pixels.size());
    double squares = 0;
    for (const float pixel : image.pixels) {
        squares += (pixel - average) * (pixel - average);
    }
    const double spread = std::sqrt(squares / static_cast<double>(image.pixels.size()));
    const double scale = spread > 0 ? standard_deviation / spread : 0.0;
    for (float& pixel : result.pixels) {
        pixel = static_cast<float>(mean + (pixel - average) * scale);
    }
    return result;
}

GrayImage stretched_to_full_range(const GrayImage& image) {
    GrayImage result = image;
    if (image.pixels.empty()) {
        return result;
    }
    const auto [smallest, largest] = std::ranges::minmax(image.pixels);
    for (float& pixel : result.pixels) {
        pixel = largest > smallest ? (pixel - smallest) / (largest - smallest) : 0.5F;
    }
    return result;
}

} // namespace dl::image
