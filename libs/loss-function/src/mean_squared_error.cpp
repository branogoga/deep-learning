#include "dl/loss-function/mean_squared_error.hpp"

#include <format>
#include <stdexcept>

namespace dl::loss_function {

namespace {

void validate(std::span<const Scalar> predictions, std::span<const Scalar> targets) {
    if (predictions.empty() || predictions.size() != targets.size()) {
        throw std::invalid_argument(std::format(
            "mean_squared_error: need equal, non-empty sizes (predictions={}, targets={})",
            predictions.size(), targets.size()));
    }
}

} // namespace

Scalar mean_squared_error(std::span<const Scalar> predictions, std::span<const Scalar> targets) {
    validate(predictions, targets);
    double sum = 0.0; // accumulate in double to limit rounding error on large batches
    for (Index i = 0; i < predictions.size(); ++i) {
        const double diff = static_cast<double>(predictions[i]) - static_cast<double>(targets[i]);
        sum += diff * diff;
    }
    return static_cast<Scalar>(sum / static_cast<double>(predictions.size()));
}

std::vector<Scalar> mean_squared_error_gradient(std::span<const Scalar> predictions,
                                                std::span<const Scalar> targets) {
    validate(predictions, targets);
    const Scalar scale = Scalar{2} / static_cast<Scalar>(predictions.size());
    std::vector<Scalar> gradient(predictions.size());
    for (Index i = 0; i < predictions.size(); ++i) {
        gradient[i] = scale * (predictions[i] - targets[i]);
    }
    return gradient;
}

namespace {

void require_same_shape(const Tensor& predictions, const Tensor& targets) {
    if (predictions.shape() != targets.shape()) {
        throw std::invalid_argument(
            std::format("mean_squared_error: shape mismatch (predictions={}, targets={})",
                        to_string(predictions.shape()), to_string(targets.shape())));
    }
}

} // namespace

Scalar mean_squared_error(const Tensor& predictions, const Tensor& targets) {
    require_same_shape(predictions, targets);
    return mean_squared_error(predictions.data(), targets.data());
}

Tensor mean_squared_error_gradient(const Tensor& predictions, const Tensor& targets) {
    require_same_shape(predictions, targets);
    return Tensor(predictions.shape(),
                  mean_squared_error_gradient(predictions.data(), targets.data()));
}

} // namespace dl::loss_function
