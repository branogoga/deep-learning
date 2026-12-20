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

} // namespace dl::loss_function
