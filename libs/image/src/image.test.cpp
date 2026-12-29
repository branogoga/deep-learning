#include "dl/image/image.hpp"

#include <cstdint>
#include <filesystem>
#include <initializer_list>
#include <stdexcept>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "dl/image/faces.hpp"

namespace dl::image {
namespace {

std::vector<std::uint8_t> bytes_of(const std::string& text) {
    return {text.begin(), text.end()};
}

std::uint32_t big_endian(const std::vector<std::uint8_t>& bytes, std::size_t at) {
    return (std::uint32_t{bytes[at]} << 24U) | (std::uint32_t{bytes[at + 1]} << 16U) |
           (std::uint32_t{bytes[at + 2]} << 8U) | std::uint32_t{bytes[at + 3]};
}

TEST(Image, ReadsBinaryAndTextPgm) {
    // 3 x 2 pixels, binary, with a comment in the header.
    std::vector<std::uint8_t> binary = bytes_of("P5\n# a comment\n3 2\n255\n");
    binary.insert(binary.end(), std::initializer_list<std::uint8_t>{0, 51, 255, 102, 153, 204});
    const GrayImage image = parse_pgm(binary);
    EXPECT_EQ(image.width, 3);
    EXPECT_EQ(image.height, 2);
    EXPECT_FLOAT_EQ(image.at(1, 0), 0.2F) << "51 / 255";
    EXPECT_FLOAT_EQ(image.at(2, 0), 1.0F);
    EXPECT_FLOAT_EQ(image.at(0, 1), 0.4F) << "the second row starts with 102";

    const GrayImage text = parse_pgm(bytes_of("P2 3 2 15\n0 3 15\n6 9 12\n"));
    EXPECT_FLOAT_EQ(text.at(1, 0), 0.2F) << "3 / 15";
    EXPECT_FLOAT_EQ(text.at(2, 1), 0.8F);

    // Largest value above 255: two bytes per pixel, most significant first.
    std::vector<std::uint8_t> wide = bytes_of("P5 1 1 1000 ");
    wide.insert(wide.end(), std::initializer_list<std::uint8_t>{0x01, 0xF4}); // 500
    EXPECT_FLOAT_EQ(parse_pgm(wide).pixels[0], 0.5F);
}

TEST(Image, PgmRoundTripAndErrors) {
    const GrayImage image{.width = 2, .height = 2, .pixels = {0.0F, 0.5F, 1.0F, 1.5F}};
    const GrayImage back = parse_pgm(pgm_bytes(image));
    EXPECT_FLOAT_EQ(back.pixels[1], 128.0F / 255) << "0.5 rounds to 128 of 255";
    EXPECT_FLOAT_EQ(back.pixels[3], 1.0F) << "1.5 was clipped";

    const auto path = std::filesystem::path(::testing::TempDir()) / "image.pgm";
    write_pgm(path, image);
    EXPECT_EQ(read_pgm(path).pixels, back.pixels);
    std::filesystem::remove(path);

    EXPECT_THROW((void)parse_pgm(bytes_of("P6 1 1 255 abc")), std::invalid_argument)
        << "P6 is a color image";
    EXPECT_THROW((void)parse_pgm(bytes_of("P5 2 2 255 ab")), std::invalid_argument)
        << "too few pixels";
    EXPECT_THROW((void)parse_pgm(bytes_of("P5 0 2 255 ")), std::invalid_argument);
    EXPECT_THROW((void)parse_pgm(bytes_of("P2 2 x")), std::invalid_argument);
    EXPECT_THROW((void)read_pgm("no/such/file.pgm"), std::runtime_error);
}

TEST(Image, PngHasTheRightChunksAndPixels) {
    const GrayImage image{.width = 3, .height = 2, .pixels = {0.0F, 0.2F, 1.0F, 0.4F, 0.6F, 0.8F}};
    const std::vector<std::uint8_t> png = png_bytes(image);
    ASSERT_EQ(png.size(), 8U + (12 + 13) + (12 + 2 + 5 + 8 + 4) + 12U);
    EXPECT_EQ(png[1], 'P');
    EXPECT_EQ(big_endian(png, 8), 13U) << "IHDR holds 13 bytes";
    EXPECT_EQ(big_endian(png, 16), 3U) << "width";
    EXPECT_EQ(big_endian(png, 20), 2U) << "height";
    EXPECT_EQ(png[24], 8) << "bits per pixel";
    EXPECT_EQ(png[25], 0) << "grayscale";
    // The IEND chunk is always the same 12 bytes; its last 4 are the CRC-32 of "IEND".
    EXPECT_EQ(big_endian(png, png.size() - 4), 0xAE426082U);

    // Inside IDAT: the zlib header, one stored block of 2 rows x (filter byte + 3 pixels),
    // then the Adler-32 checksum.
    const std::size_t data = 8 + 25 + 8;
    EXPECT_EQ(png[data], 0x78);
    EXPECT_EQ(png[data + 2], 1) << "the last (and only) block, stored";
    EXPECT_EQ(png[data + 3], 8) << "8 bytes";
    const std::vector<std::uint8_t> raw(png.begin() + data + 7, png.begin() + data + 15);
    EXPECT_EQ(raw, (std::vector<std::uint8_t>{0, 0, 51, 255, 0, 102, 153, 204}));
    std::uint32_t a = 1;
    std::uint32_t b = 0;
    for (const std::uint8_t byte : raw) {
        a += byte;
        b += a;
    }
    EXPECT_EQ(big_endian(png, data + 15), (b << 16U) | a) << "Adler-32 (no wrap-around here)";

    // A large image needs several stored blocks of at most 65535 bytes.
    const GrayImage large{.width = 300, .height = 300, .pixels = std::vector<float>(90000, 0.5F)};
    EXPECT_EQ(png_bytes(large).size(), 8U + 25 + 12 + 2 + 2 * 5 + 300 * 301 + 4 + 12);
}

TEST(Image, ResizeMontageAndStretch) {
    // Two columns, black and white, stretched to four: the middle pixels mix them.
    const GrayImage two{.width = 2, .height = 1, .pixels = {0.0F, 1.0F}};
    const GrayImage four = resize(two, 4, 1);
    EXPECT_EQ(four.pixels, (std::vector<float>{0.0F, 0.25F, 0.75F, 1.0F}));
    // Halving a 4 x 4 checkerboard of 2 x 2 blocks keeps the blocks' values.
    GrayImage blocks{.width = 4, .height = 4, .pixels = std::vector<float>(16)};
    for (int y = 0; y < 4; ++y) {
        for (int x = 0; x < 4; ++x) {
            blocks.pixels[static_cast<std::size_t>(4 * y + x)] =
                (x / 2 + y / 2) % 2 == 0 ? 0.0F : 1.0F;
        }
    }
    EXPECT_EQ(resize(blocks, 2, 2).pixels, (std::vector<float>{0.0F, 1.0F, 1.0F, 0.0F}))
        << "each new pixel's center falls between four old pixels of one block";
    EXPECT_THROW((void)resize(two, 0, 1), std::invalid_argument);

    const std::vector<GrayImage> tiles{two, two, two};
    const GrayImage grid = montage(tiles, 2, 1, 0.5F);
    EXPECT_EQ(grid.width, 1 + 2 * (2 + 1));
    EXPECT_EQ(grid.height, 1 + 2 * (1 + 1));
    EXPECT_FLOAT_EQ(grid.at(0, 0), 0.5F) << "the gap";
    EXPECT_FLOAT_EQ(grid.at(2, 1), 1.0F) << "the first tile's white pixel";
    EXPECT_FLOAT_EQ(grid.at(1, 3), 0.0F) << "the third tile, in the second row of tiles";
    EXPECT_FLOAT_EQ(grid.at(2, 3), 1.0F);
    EXPECT_FLOAT_EQ(grid.at(4, 3), 0.5F) << "no fourth tile: background";
    const std::vector<GrayImage> mixed{two, four};
    EXPECT_THROW((void)montage(mixed, 2), std::invalid_argument);

    // Brighter and with more contrast, the same photo after normalizing.
    const GrayImage photo{.width = 4, .height = 1, .pixels = {0.1F, 0.2F, 0.3F, 0.6F}};
    GrayImage brighter = photo;
    for (float& pixel : brighter.pixels) {
        pixel = 2 * pixel + 0.1F;
    }
    const GrayImage a = normalized_brightness(photo);
    const GrayImage b = normalized_brightness(brighter);
    double sum = 0;
    double squares = 0;
    for (std::size_t i = 0; i < 4; ++i) {
        EXPECT_NEAR(a.pixels[i], b.pixels[i], 1e-6);
        sum += a.pixels[i];
        squares += (a.pixels[i] - 0.5) * (a.pixels[i] - 0.5);
    }
    EXPECT_NEAR(sum / 4, 0.5, 1e-6);
    EXPECT_NEAR(squares / 4, 0.15 * 0.15, 1e-6);
    EXPECT_EQ(normalized_brightness({.width = 2, .height = 1, .pixels = {0.3F, 0.3F}}).pixels,
              (std::vector<float>{0.5F, 0.5F}));

    const GrayImage stretched =
        stretched_to_full_range({.width = 3, .height = 1, .pixels = {-2.0F, 0.0F, 2.0F}});
    EXPECT_EQ(stretched.pixels, (std::vector<float>{0.0F, 0.5F, 1.0F}));
}

TEST(Faces, LoadsFoldersInNaturalOrder) {
    const auto directory = std::filesystem::path(::testing::TempDir()) / "faces";
    std::filesystem::remove_all(directory);
    const GrayImage dark{.width = 2, .height = 2, .pixels = {0.0F, 0.0F, 0.0F, 0.0F}};
    const GrayImage light{.width = 2, .height = 2, .pixels = {1.0F, 1.0F, 1.0F, 1.0F}};
    for (const std::string person : {"s10", "s2"}) {
        std::filesystem::create_directories(directory / person);
        write_pgm(directory / person / "10.pgm", light);
        write_pgm(directory / person / "9.pgm", dark);
    }
    std::filesystem::create_directories(directory / "s2" / "notes");
    write_pgm(directory / "s2" / "readme.txt", dark); // not a .pgm: skipped

    const std::vector<FacePhoto> photos = load_face_photos(directory);
    ASSERT_EQ(photos.size(), 4U);
    EXPECT_EQ(photos[0].person, "s2");
    EXPECT_EQ(photos[0].file, "9.pgm");
    EXPECT_EQ(photos[1].file, "10.pgm");
    EXPECT_FLOAT_EQ(photos[1].image.pixels[0], 1.0F);
    EXPECT_EQ(photos[2].person, "s10");
    std::filesystem::remove_all(directory);

    EXPECT_THROW((void)load_face_photos(directory), std::runtime_error);
}

} // namespace
} // namespace dl::image
