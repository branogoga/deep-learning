#pragma once

#include <filesystem>
#include <span>
#include <vector>

#include "dl/image/image.hpp"
#include "dl/tensor/tensor.hpp"

namespace dl::models {

/// Photos as the rows of a [photos, pixels] matrix, each row the pixels row by row. Throws
/// std::invalid_argument if there are none or their sizes differ.
[[nodiscard]] Tensor images_as_rows(std::span<const image::GrayImage> images);

/// One row of such a matrix back as a width x height picture. Throws std::invalid_argument if
/// the row doesn't hold width x height values.
[[nodiscard]] image::GrayImage row_as_image(const Tensor& rows, Index row, int width, int height);

/// The principal components of face photos: the average photo and the directions (as photos
/// themselves, "eigenfaces") along which the photos differ most.
struct Eigenfaces {
    int width{0};
    int height{0};
    Tensor mean{};                     ///< the average photo, [1, pixels]
    Tensor faces{};                    ///< [components, pixels], each of length 1, at right angles
                                       ///< to each other, largest variance first
    std::vector<double> variances{};   ///< of the training photos along each face
    double total_variance{0};          ///< of the training photos, summed over all pixels
    double threshold{0};               ///< verification: the same person if the distance between
                                       ///< two photos' scores is at most this
    bool normalized_brightness{false}; ///< the photos went through image::normalized_brightness
                                       ///< first (the caller does it)

    [[nodiscard]] Index components() const { return faces.dim(0); }

    /// The coordinates of photos ([photos, pixels]) along the first `count` faces (0: all):
    /// score_ik = face_k . (photo_i - mean), [photos, count]. Throws std::invalid_argument for a
    /// wrong number of pixels or more faces than there are.
    [[nodiscard]] Tensor scores(const Tensor& photos, Index count = 0) const;

    /// The photos rebuilt from their scores along the first scores.dim(1) faces:
    /// mean + sum_k score_k face_k, [photos, pixels].
    [[nodiscard]] Tensor reconstruct(const Tensor& scores) const;
};

/// Principal component analysis of the photos (the rows of `photos`), without the
/// pixels x pixels covariance matrix (10304 x 10304 for the AT&T faces): with the photos
/// centered as the rows of X, the eigenvectors v of the small photos x photos matrix X X^T / N
/// give the eigenfaces u = X^T v / sqrt(N lambda), with the same eigenvalues lambda (the
/// variances). Each face is turned so that its largest pixel (in size) is positive. Throws
/// std::invalid_argument for fewer than 2 photos, a size that doesn't match, or more components
/// than photos - 1 (centering leaves N - 1 directions with any variance).
[[nodiscard]] Eigenfaces fit_eigenfaces(const Tensor& photos, Index components, int width,
                                        int height);

/// The Euclidean distances between every row of `a` and every row of `b`: [a rows, b rows].
/// Throws std::invalid_argument if the numbers of columns differ.
[[nodiscard]] Tensor pairwise_distances(const Tensor& a, const Tensor& b);

/// A safetensors file with the mean, faces and variances; the size, total variance, threshold
/// and normalized_brightness in its metadata.
void save_eigenfaces(const std::filesystem::path& path, const Eigenfaces& eigenfaces);
[[nodiscard]] Eigenfaces load_eigenfaces(const std::filesystem::path& path);

} // namespace dl::models
