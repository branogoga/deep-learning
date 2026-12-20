#include "dl/optimizer/sgd.hpp"

#include <stdexcept>

namespace dl::optimizer {

Sgd::Sgd(Scalar learning_rate) : learning_rate_(learning_rate) {
    if (!(learning_rate > Scalar{0})) {
        throw std::invalid_argument("Sgd: learning rate must be positive");
    }
}

void Sgd::step(std::span<neural_network::Parameter* const> parameters) const noexcept {
    for (neural_network::Parameter* parameter : parameters) {
        parameter->value -= learning_rate_ * parameter->gradient;
    }
}

} // namespace dl::optimizer
