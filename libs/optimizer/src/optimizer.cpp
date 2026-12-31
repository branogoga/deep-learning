#include "dl/optimizer/optimizer.hpp"

#include <cmath>
#include <format>
#include <stdexcept>
#include <string>
#include <utility>

#include "dl/optimizer/stochastic_gradient_descent.hpp"

namespace dl::optimizer {

namespace {

void require_positive(Scalar learning_rate, const char* name) {
    if (!(learning_rate > 0)) {
        throw std::invalid_argument(std::format("{}: the learning rate must be positive", name));
    }
}

void require_fraction(Scalar value, const char* name, const char* what) {
    if (!(value >= 0 && value < 1)) {
        throw std::invalid_argument(
            std::format("{}: {} must be in [0, 1), got {}", name, what, value));
    }
}

/// Sets up one zero tensor per parameter on the first step; afterwards checks that the
/// parameters still match.
void prepare(std::vector<Tensor>& state,
             std::span<const neural_network::ParameterReference> parameters, const char* name) {
    if (state.empty()) {
        for (const neural_network::Parameter& parameter : parameters) {
            state.push_back(Tensor::zeros(parameter.value.shape()));
        }
        return;
    }
    if (state.size() != parameters.size()) {
        throw std::invalid_argument(std::format("{}: {} parameters, the first step had {}", name,
                                                parameters.size(), state.size()));
    }
    for (Index i = 0; i < state.size(); ++i) {
        if (state[i].shape() != parameters[i].get().value.shape()) {
            throw std::invalid_argument(
                std::format("{}: parameter {} changed its shape since the first step", name, i));
        }
    }
}

} // namespace

Momentum::Momentum(Scalar learning_rate, Scalar momentum, bool nesterov)
    : learning_rate_(learning_rate), momentum_(momentum), nesterov_(nesterov) {
    require_positive(learning_rate, "Momentum");
    require_fraction(momentum, "Momentum", "momentum");
}

std::string Momentum::name() const {
    return nesterov_ ? "Nesterov" : "momentum";
}

void Momentum::step(std::span<const neural_network::ParameterReference> parameters) {
    prepare(velocity_, parameters, "Momentum");
    for (Index p = 0; p < parameters.size(); ++p) {
        neural_network::Parameter& parameter = parameters[p];
        const auto values = parameter.value.data();
        const auto gradients = std::as_const(parameter.gradient).data();
        const auto velocity = velocity_[p].data();
        for (Index i = 0; i < values.size(); ++i) {
            velocity[i] = momentum_ * velocity[i] + gradients[i];
            values[i] -=
                learning_rate_ * (nesterov_ ? gradients[i] + momentum_ * velocity[i] : velocity[i]);
        }
    }
}

AdaGrad::AdaGrad(Scalar learning_rate, Scalar epsilon)
    : learning_rate_(learning_rate), epsilon_(epsilon) {
    require_positive(learning_rate, "AdaGrad");
}

void AdaGrad::step(std::span<const neural_network::ParameterReference> parameters) {
    prepare(squares_, parameters, "AdaGrad");
    for (Index p = 0; p < parameters.size(); ++p) {
        neural_network::Parameter& parameter = parameters[p];
        const auto values = parameter.value.data();
        const auto gradients = std::as_const(parameter.gradient).data();
        const auto squares = squares_[p].data();
        for (Index i = 0; i < values.size(); ++i) {
            squares[i] += gradients[i] * gradients[i];
            values[i] -= learning_rate_ * gradients[i] / (std::sqrt(squares[i]) + epsilon_);
        }
    }
}

RmsProp::RmsProp(Scalar learning_rate, Scalar decay, Scalar epsilon)
    : learning_rate_(learning_rate), decay_(decay), epsilon_(epsilon) {
    require_positive(learning_rate, "RmsProp");
    require_fraction(decay, "RmsProp", "decay");
}

void RmsProp::step(std::span<const neural_network::ParameterReference> parameters) {
    prepare(squares_, parameters, "RmsProp");
    for (Index p = 0; p < parameters.size(); ++p) {
        neural_network::Parameter& parameter = parameters[p];
        const auto values = parameter.value.data();
        const auto gradients = std::as_const(parameter.gradient).data();
        const auto squares = squares_[p].data();
        for (Index i = 0; i < values.size(); ++i) {
            squares[i] = decay_ * squares[i] + (1 - decay_) * gradients[i] * gradients[i];
            values[i] -= learning_rate_ * gradients[i] / (std::sqrt(squares[i]) + epsilon_);
        }
    }
}

Adam::Adam(Scalar learning_rate, Scalar beta1, Scalar beta2, Scalar epsilon, Scalar weight_decay)
    : learning_rate_(learning_rate), beta1_(beta1), beta2_(beta2), epsilon_(epsilon),
      weight_decay_(weight_decay) {
    require_positive(learning_rate, "Adam");
    require_fraction(beta1, "Adam", "beta1");
    require_fraction(beta2, "Adam", "beta2");
    if (!(weight_decay >= 0)) {
        throw std::invalid_argument("Adam: weight decay must be >= 0");
    }
}

void Adam::step(std::span<const neural_network::ParameterReference> parameters) {
    prepare(first_, parameters, "Adam");
    prepare(second_, parameters, "Adam");
    ++steps_;
    // The averages start at 0, so early on they are too small by the factors 1 - beta^t.
    const auto t = static_cast<double>(steps_);
    const auto first_correction = static_cast<Scalar>(1 - std::pow(double{beta1_}, t));
    const auto second_correction = static_cast<Scalar>(1 - std::pow(double{beta2_}, t));
    for (Index p = 0; p < parameters.size(); ++p) {
        neural_network::Parameter& parameter = parameters[p];
        const auto values = parameter.value.data();
        const auto gradients = std::as_const(parameter.gradient).data();
        const auto first = first_[p].data();
        const auto second = second_[p].data();
        for (Index i = 0; i < values.size(); ++i) {
            const Scalar g = gradients[i];
            first[i] = beta1_ * first[i] + (1 - beta1_) * g;
            second[i] = beta2_ * second[i] + (1 - beta2_) * g * g;
            const Scalar step = (first[i] / first_correction) /
                                (std::sqrt(second[i] / second_correction) + epsilon_);
            values[i] -= learning_rate_ * (step + weight_decay_ * values[i]);
        }
    }
}

std::unique_ptr<Optimizer> make_optimizer(std::string_view name, Scalar learning_rate) {
    if (name == "gradient-descent") {
        return std::make_unique<StochasticGradientDescent>(learning_rate);
    }
    if (name == "momentum") {
        return std::make_unique<Momentum>(learning_rate);
    }
    if (name == "nesterov") {
        return std::make_unique<Momentum>(learning_rate, 0.9F, true);
    }
    if (name == "adagrad") {
        return std::make_unique<AdaGrad>(learning_rate);
    }
    if (name == "rmsprop") {
        return std::make_unique<RmsProp>(learning_rate);
    }
    if (name == "adam") {
        return std::make_unique<Adam>(learning_rate);
    }
    throw std::invalid_argument(std::format(
        "unknown optimizer '{}' (expected gradient-descent, momentum, nesterov, adagrad, rmsprop "
        "or adam)",
        std::string{name}));
}

} // namespace dl::optimizer
