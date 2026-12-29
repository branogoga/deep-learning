#include "dl/models/eigenfaces.hpp"

#include <algorithm>
#include <cmath>
#include <format>
#include <stdexcept>
#include <string>

#include "checkpoint.hpp"
#include "dl/tensor/eigen_decomposition.hpp"

namespace dl::models {

namespace {

constexpr const char* kModelName = "eigenfaces";
constexpr const char* kFormatVersion = "1";

std::string require_metadata(const serialization::Metadata& metadata, const std::string& key,
                             const std::filesystem::path& path) {
    const auto found = metadata.find(key);
    if (found == metadata.end()) {
        throw std::runtime_error(
            std::format("'{}': eigenfaces checkpoint without '{}'", path.string(), key));
    }
    return found->second;
}

Index pixel_count(int width, int height) {
    if (width <= 0 || height <= 0) {
        throw std::invalid_argument(std::format("eigenfaces: a size of {} x {}", width, height));
    }
    return static_cast<Index>(width) * static_cast<Index>(height);
}

} // namespace

Tensor images_as_rows(std::span<const image::GrayImage> images) {
    if (images.empty()) {
        throw std::invalid_argument("images_as_rows: no images");
    }
    const int width = images.front().width;
    const int height = images.front().height;
    const Index pixels = pixel_count(width, height);
    Tensor rows({images.size(), pixels});
    for (Index i = 0; i < images.size(); ++i) {
        const image::GrayImage& image = images[i];
        if (image.width != width || image.height != height || image.pixels.size() != pixels) {
            throw std::invalid_argument(
                std::format("images_as_rows: image {} is {} x {}, the first {} x {}", i,
                            image.width, image.height, width, height));
        }
        std::ranges::copy(image.pixels,
                          rows.data().begin() + static_cast<std::ptrdiff_t>(i * pixels));
    }
    return rows;
}

image::GrayImage row_as_image(const Tensor& rows, Index row, int width, int height) {
    const Index pixels = pixel_count(width, height);
    if (rows.rank() != 2 || rows.dim(1) != pixels || row >= rows.dim(0)) {
        throw std::invalid_argument(
            std::format("row_as_image: no row {} of {} x {} pixels", row, width, height));
    }
    const auto start = rows.data().begin() + static_cast<std::ptrdiff_t>(row * pixels);
    return {.width = width,
            .height = height,
            .pixels = std::vector<float>(start, start + static_cast<std::ptrdiff_t>(pixels))};
}

Tensor Eigenfaces::scores(const Tensor& photos, Index count) const {
    const Index pixels = mean.dim(1);
    if (count == 0) {
        count = components();
    }
    if (photos.rank() != 2 || photos.dim(1) != pixels) {
        throw std::invalid_argument(
            std::format("Eigenfaces::scores: photos of {} pixels expected", pixels));
    }
    if (count > components()) {
        throw std::invalid_argument(std::format(
            "Eigenfaces::scores: {} faces asked for, there are {}", count, components()));
    }
    Tensor result({photos.dim(0), count});
    std::vector<double> centered(pixels);
    const Scalar* average = mean.data().data();
    for (Index i = 0; i < photos.dim(0); ++i) {
        const Scalar* photo = photos.data().data() + i * pixels;
        for (Index p = 0; p < pixels; ++p) {
            centered[p] = static_cast<double>(photo[p]) - average[p];
        }
        for (Index k = 0; k < count; ++k) {
            const Scalar* face = faces.data().data() + k * pixels;
            double sum = 0;
            for (Index p = 0; p < pixels; ++p) {
                sum += face[p] * centered[p];
            }
            result.data()[i * count + k] = static_cast<Scalar>(sum);
        }
    }
    return result;
}

Tensor Eigenfaces::reconstruct(const Tensor& scores) const {
    if (scores.rank() != 2 || scores.dim(1) > components()) {
        throw std::invalid_argument("Eigenfaces::reconstruct: [photos, at most components] "
                                    "scores expected");
    }
    const Index pixels = mean.dim(1);
    const Index count = scores.dim(1);
    Tensor result({scores.dim(0), pixels});
    std::vector<double> sum(pixels);
    for (Index i = 0; i < scores.dim(0); ++i) {
        std::ranges::copy(mean.data(), sum.begin());
        for (Index k = 0; k < count; ++k) {
            const double score = scores.data()[i * count + k];
            const Scalar* face = faces.data().data() + k * pixels;
            for (Index p = 0; p < pixels; ++p) {
                sum[p] += score * face[p];
            }
        }
        Scalar* row = result.data().data() + i * pixels;
        for (Index p = 0; p < pixels; ++p) {
            row[p] = static_cast<Scalar>(sum[p]);
        }
    }
    return result;
}

Eigenfaces fit_eigenfaces(const Tensor& photos, Index components, int width, int height) {
    const Index pixels = pixel_count(width, height);
    if (photos.rank() != 2 || photos.dim(1) != pixels) {
        throw std::invalid_argument(
            std::format("fit_eigenfaces: photos of {} x {} pixels expected", width, height));
    }
    const Index n = photos.dim(0);
    if (n < 2 || components == 0 || components > n - 1) {
        throw std::invalid_argument(std::format(
            "fit_eigenfaces: {} components from {} photos (at most photos - 1)", components, n));
    }

    Eigenfaces result{.width = width, .height = height, .mean = Tensor({1, pixels})};
    std::vector<double> sums(pixels, 0.0);
    for (Index i = 0; i < n; ++i) {
        const Scalar* photo = photos.data().data() + i * pixels;
        for (Index p = 0; p < pixels; ++p) {
            sums[p] += photo[p];
        }
    }
    Scalar* average = result.mean.data().data();
    for (Index p = 0; p < pixels; ++p) {
        average[p] = static_cast<Scalar>(sums[p] / static_cast<double>(n));
    }
    Tensor centered = photos;
    for (Index i = 0; i < n; ++i) {
        Scalar* photo = centered.data().data() + i * pixels;
        for (Index p = 0; p < pixels; ++p) {
            photo[p] -= average[p];
        }
    }

    // The photos x photos matrix X X^T / N, its eigenvectors, and from them the eigenfaces.
    // Each entry is the dot product of two centered photos, summed in double; the matrix is
    // symmetric, so each pair is computed once.
    Tensor gram({n, n});
    for (Index i = 0; i < n; ++i) {
        const Scalar* first = centered.data().data() + i * pixels;
        for (Index j = i; j < n; ++j) {
            const Scalar* second = centered.data().data() + j * pixels;
            double sum = 0;
            for (Index p = 0; p < pixels; ++p) {
                sum += static_cast<double>(first[p]) * second[p];
            }
            const auto value = static_cast<Scalar>(sum / static_cast<double>(n));
            gram.data()[i * n + j] = value;
            gram.data()[j * n + i] = value;
        }
    }
    for (Index i = 0; i < n; ++i) {
        result.total_variance += gram(i, i);
    }
    const EigenDecomposition decomposition = symmetric_eigen_decomposition(gram);

    result.faces = Tensor({components, pixels});
    for (Index k = 0; k < components; ++k) {
        const double variance = decomposition.values[k];
        if (!(variance > 1e-9 * decomposition.values[0])) {
            throw std::invalid_argument(std::format(
                "fit_eigenfaces: only {} directions have any variance, {} components asked for", k,
                components));
        }
        const double scale = 1.0 / std::sqrt(static_cast<double>(n) * variance);
        std::vector<double> face(pixels, 0.0);
        for (Index i = 0; i < n; ++i) {
            const double weight = decomposition.vectors[k][i] * scale;
            const Scalar* photo = centered.data().data() + i * pixels;
            for (Index p = 0; p < pixels; ++p) {
                face[p] += weight * photo[p];
            }
        }
        const double largest = *std::ranges::max_element(
            face, [](double a, double b) { return std::abs(a) < std::abs(b); });
        const double sign = largest < 0 ? -1.0 : 1.0;
        Scalar* row = result.faces.data().data() + k * pixels;
        for (Index p = 0; p < pixels; ++p) {
            row[p] = static_cast<Scalar>(sign * face[p]);
        }
        result.variances.push_back(variance);
    }
    return result;
}

Tensor pairwise_distances(const Tensor& a, const Tensor& b) {
    if (a.rank() != 2 || b.rank() != 2 || a.dim(1) != b.dim(1)) {
        throw std::invalid_argument("pairwise_distances: matrices with as many columns expected");
    }
    const Index columns = a.dim(1);
    Tensor result({a.dim(0), b.dim(0)});
    for (Index i = 0; i < a.dim(0); ++i) {
        const Scalar* x = a.data().data() + i * columns;
        for (Index j = 0; j < b.dim(0); ++j) {
            const Scalar* y = b.data().data() + j * columns;
            double sum = 0;
            for (Index c = 0; c < columns; ++c) {
                const double difference = static_cast<double>(x[c]) - y[c];
                sum += difference * difference;
            }
            result.data()[i * b.dim(0) + j] = static_cast<Scalar>(std::sqrt(sum));
        }
    }
    return result;
}

void save_eigenfaces(const std::filesystem::path& path, const Eigenfaces& eigenfaces) {
    Tensor variances({eigenfaces.variances.size()});
    for (Index k = 0; k < eigenfaces.variances.size(); ++k) {
        variances[k] = static_cast<Scalar>(eigenfaces.variances[k]);
    }
    serialization::save_safetensors(
        path, {{"mean", eigenfaces.mean}, {"faces", eigenfaces.faces}, {"variances", variances}},
        {{"model", kModelName},
         {"format_version", kFormatVersion},
         {"width", std::to_string(eigenfaces.width)},
         {"height", std::to_string(eigenfaces.height)},
         {"total_variance", std::format("{}", eigenfaces.total_variance)},
         {"threshold", std::format("{}", eigenfaces.threshold)},
         {"normalized_brightness", eigenfaces.normalized_brightness ? "true" : "false"}});
}

Eigenfaces load_eigenfaces(const std::filesystem::path& path) {
    const serialization::Safetensors file =
        detail::load_checkpoint(path, kModelName, kFormatVersion);
    const int width = std::stoi(require_metadata(file.metadata, "width", path));
    const int height = std::stoi(require_metadata(file.metadata, "height", path));
    const Index pixels = pixel_count(width, height);
    const Tensor faces = detail::require_tensor(file.tensors, kModelName, "faces");
    if (faces.rank() != 2 || faces.dim(1) != pixels) {
        throw std::runtime_error(
            std::format("'{}': the faces must be [components, {}]", path.string(), pixels));
    }
    const Tensor variances =
        detail::require_tensor(file.tensors, kModelName, "variances", {faces.dim(0)});
    Eigenfaces result{.width = width,
                      .height = height,
                      .mean = detail::require_tensor(file.tensors, kModelName, "mean", {1, pixels}),
                      .faces = faces,
                      .total_variance =
                          std::stod(require_metadata(file.metadata, "total_variance", path)),
                      .threshold = std::stod(require_metadata(file.metadata, "threshold", path)),
                      .normalized_brightness =
                          require_metadata(file.metadata, "normalized_brightness", path) == "true"};
    for (Index k = 0; k < variances.size(); ++k) {
        result.variances.push_back(variances[k]);
    }
    return result;
}

} // namespace dl::models
