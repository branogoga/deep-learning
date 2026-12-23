#include "dl/loss-function/binary_cross_entropy.hpp"

#include <algorithm>
#include <cmath>
#include <format>
#include <stdexcept>

namespace dl::loss_function {

namespace {

constexpr double kSmallestProbability = 1e-7;

void require_same_shape(const Tensor& predictions, const Tensor& targets, const char* caller) {
    if (predictions.size() == 0 || predictions.shape() != targets.shape()) {
        throw std::invalid_argument(
            std::format("{}: need equal, non-empty shapes (predictions={}, targets={})", caller,
                        to_string(predictions.shape()), to_string(targets.shape())));
    }
}

double clamp_probability(Scalar probability) {
    return std::clamp(static_cast<double>(probability), kSmallestProbability,
                      1.0 - kSmallestProbability);
}

/// sigmoid(z) without overflow (the same formula as neural_network::sigmoid).
double stable_sigmoid(double z) {
    if (z >= 0.0) {
        return 1.0 / (1.0 + std::exp(-z));
    }
    const double exponential = std::exp(z);
    return exponential / (1.0 + exponential);
}

} // namespace

Scalar binary_cross_entropy(const Tensor& probabilities, const Tensor& targets) {
    require_same_shape(probabilities, targets, "binary_cross_entropy");
    double sum = 0.0;
    for (Index i = 0; i < probabilities.size(); ++i) {
        const double probability = clamp_probability(probabilities[i]);
        const double target = targets[i];
        sum -= target * std::log(probability) + (1.0 - target) * std::log(1.0 - probability);
    }
    return static_cast<Scalar>(sum / static_cast<double>(probabilities.size()));
}

Tensor binary_cross_entropy_gradient(const Tensor& probabilities, const Tensor& targets) {
    require_same_shape(probabilities, targets, "binary_cross_entropy_gradient");
    const double scale = 1.0 / static_cast<double>(probabilities.size());
    Tensor gradient(probabilities.shape());
    for (Index i = 0; i < probabilities.size(); ++i) {
        const double probability = clamp_probability(probabilities[i]);
        gradient[i] = static_cast<Scalar>(scale * (probability - targets[i]) /
                                          (probability * (1.0 - probability)));
    }
    return gradient;
}

Scalar binary_cross_entropy_with_logits(const Tensor& logits, const Tensor& targets) {
    require_same_shape(logits, targets, "binary_cross_entropy_with_logits");
    double sum = 0.0;
    for (Index i = 0; i < logits.size(); ++i) {
        // -t ln(sigmoid(z)) - (1 - t) ln(1 - sigmoid(z)) simplifies to ln(1 + e^z) - t z, and
        // ln(1 + e^z) = max(z, 0) + ln(1 + e^-|z|) keeps the exponent negative.
        const double z = logits[i];
        sum += std::max(z, 0.0) - z * targets[i] + std::log1p(std::exp(-std::abs(z)));
    }
    return static_cast<Scalar>(sum / static_cast<double>(logits.size()));
}

Tensor binary_cross_entropy_with_logits_gradient(const Tensor& logits, const Tensor& targets) {
    require_same_shape(logits, targets, "binary_cross_entropy_with_logits_gradient");
    const double scale = 1.0 / static_cast<double>(logits.size());
    Tensor gradient(logits.shape());
    for (Index i = 0; i < logits.size(); ++i) {
        gradient[i] = static_cast<Scalar>(scale * (stable_sigmoid(logits[i]) - targets[i]));
    }
    return gradient;
}

} // namespace dl::loss_function
