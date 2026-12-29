#include "dl/models/eigenfaces.hpp"

#include <cmath>
#include <filesystem>
#include <stdexcept>
#include <vector>

#include <gtest/gtest.h>

namespace dl::models {
namespace {

// Four "photos" of 2 x 2 pixels: an average photo plus a times u1 plus b times u2, where u1 and
// u2 are at right angles and of length 1. a = (2, -2, 0, 0) varies more than b = (0, 0, 1, -1).
const std::vector<double> kU1{0.5, 0.5, 0.5, 0.5};
const double kRoot12 = std::sqrt(12.0);
const std::vector<double> kU2{3 / kRoot12, -1 / kRoot12, -1 / kRoot12, -1 / kRoot12};

Tensor four_photos() {
    const double a[] = {2, -2, 0, 0};
    const double b[] = {0, 0, 1, -1};
    Tensor photos({4, 4});
    for (Index i = 0; i < 4; ++i) {
        for (Index p = 0; p < 4; ++p) {
            photos(i, p) = static_cast<Scalar>(0.5 + a[i] * kU1[p] + b[i] * kU2[p]);
        }
    }
    return photos;
}

TEST(Eigenfaces, FindsTheDirectionsTheVariancesAndTheScores) {
    const Tensor photos = four_photos();
    const Eigenfaces eigenfaces = fit_eigenfaces(photos, 2, 2, 2);
    for (Index p = 0; p < 4; ++p) {
        EXPECT_NEAR(eigenfaces.mean(0, p), 0.5, 1e-6);
        EXPECT_NEAR(eigenfaces.faces(0, p), kU1[p], 1e-5) << "the direction of a";
        EXPECT_NEAR(eigenfaces.faces(1, p), kU2[p], 1e-5) << "u2, its largest pixel positive";
    }
    // Variances (dividing by N = 4): (4 + 4) / 4 = 2 along u1, (1 + 1) / 4 = 0.5 along u2, and
    // all of it: the photos vary in no other direction.
    EXPECT_NEAR(eigenfaces.variances[0], 2.0, 1e-5);
    EXPECT_NEAR(eigenfaces.variances[1], 0.5, 1e-5);
    EXPECT_NEAR(eigenfaces.total_variance, 2.5, 1e-5);

    const Tensor scores = eigenfaces.scores(photos);
    EXPECT_NEAR(scores(0, 0), 2.0, 1e-5);
    EXPECT_NEAR(scores(1, 0), -2.0, 1e-5);
    EXPECT_NEAR(scores(3, 1), -1.0, 1e-5);
    EXPECT_EQ(eigenfaces.scores(photos, 1).shape(), (Tensor::Shape{4, 1}));

    // Two faces rebuild these photos exactly; one loses b.
    const Tensor rebuilt = eigenfaces.reconstruct(scores);
    const Tensor rough = eigenfaces.reconstruct(eigenfaces.scores(photos, 1));
    for (Index p = 0; p < 4; ++p) {
        EXPECT_NEAR(rebuilt(2, p), photos(2, p), 1e-5);
        EXPECT_NEAR(rough(2, p), 0.5, 1e-5) << "photo 2 is the mean plus b only";
    }

    EXPECT_THROW((void)fit_eigenfaces(photos, 3, 2, 2), std::invalid_argument)
        << "a third direction has no variance";
    EXPECT_THROW((void)fit_eigenfaces(photos, 4, 2, 2), std::invalid_argument)
        << "at most photos - 1";
    EXPECT_THROW((void)fit_eigenfaces(photos, 2, 3, 2), std::invalid_argument);
    EXPECT_THROW((void)eigenfaces.scores(photos, 3), std::invalid_argument);
}

TEST(Eigenfaces, RowsImagesDistancesAndCheckpoint) {
    const std::vector<image::GrayImage> images{{.width = 2, .height = 1, .pixels = {0.1F, 0.2F}},
                                               {.width = 2, .height = 1, .pixels = {0.3F, 0.4F}}};
    const Tensor rows = images_as_rows(images);
    EXPECT_EQ(rows.shape(), (Tensor::Shape{2, 2}));
    EXPECT_FLOAT_EQ(rows(1, 0), 0.3F);
    EXPECT_EQ(row_as_image(rows, 1, 2, 1).pixels, images[1].pixels);
    EXPECT_THROW((void)row_as_image(rows, 2, 2, 1), std::invalid_argument);
    const std::vector<image::GrayImage> mixed{images[0],
                                              {.width = 1, .height = 2, .pixels = {0, 0}}};
    EXPECT_THROW((void)images_as_rows(mixed), std::invalid_argument);

    const Tensor distances =
        pairwise_distances(Tensor({1, 2}, {0.0F, 0.0F}), Tensor({2, 2}, {3.0F, 4.0F, 0.0F, 0.0F}));
    EXPECT_FLOAT_EQ(distances(0, 0), 5.0F);
    EXPECT_FLOAT_EQ(distances(0, 1), 0.0F);

    Eigenfaces eigenfaces = fit_eigenfaces(four_photos(), 2, 2, 2);
    eigenfaces.threshold = 1.25;
    eigenfaces.normalized_brightness = true;
    const auto path = std::filesystem::path(::testing::TempDir()) / "eigenfaces.safetensors";
    save_eigenfaces(path, eigenfaces);
    const Eigenfaces loaded = load_eigenfaces(path);
    std::filesystem::remove(path);
    EXPECT_EQ(loaded.width, 2);
    EXPECT_EQ(loaded.faces, eigenfaces.faces);
    EXPECT_EQ(loaded.mean, eigenfaces.mean);
    EXPECT_NEAR(loaded.variances[1], 0.5, 1e-5);
    EXPECT_DOUBLE_EQ(loaded.threshold, 1.25);
    EXPECT_TRUE(loaded.normalized_brightness);
    EXPECT_NEAR(loaded.total_variance, 2.5, 1e-5);
}

} // namespace
} // namespace dl::models
