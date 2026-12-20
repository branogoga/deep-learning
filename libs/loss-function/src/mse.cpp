#include "dl/loss-function/mse.hpp"

#include <format>
#include <stdexcept>

namespace dl::loss_function {

namespace {

void validate(std::span<const Scalar> pred, std::span<const Scalar> target) {
    if (pred.empty() || pred.size() != target.size()) {
        throw std::invalid_argument(std::format(
            "mse: need equal, non-empty sizes (pred={}, target={})", pred.size(), target.size()));
    }
}

} // namespace

Scalar mse(std::span<const Scalar> pred, std::span<const Scalar> target) {
    validate(pred, target);
    double sum = 0.0; // accumulate in double to limit rounding error on large batches
    for (Index i = 0; i < pred.size(); ++i) {
        const double diff = static_cast<double>(pred[i]) - static_cast<double>(target[i]);
        sum += diff * diff;
    }
    return static_cast<Scalar>(sum / static_cast<double>(pred.size()));
}

std::vector<Scalar> mse_grad(std::span<const Scalar> pred, std::span<const Scalar> target) {
    validate(pred, target);
    const Scalar scale = Scalar{2} / static_cast<Scalar>(pred.size());
    std::vector<Scalar> grad(pred.size());
    for (Index i = 0; i < pred.size(); ++i) {
        grad[i] = scale * (pred[i] - target[i]);
    }
    return grad;
}

} // namespace dl::loss_function
