#include "dl/optim/sgd.hpp"

#include <stdexcept>

namespace dl::optim {

Sgd::Sgd(Scalar learning_rate) : learning_rate_(learning_rate) {
    if (!(learning_rate > Scalar{0})) {
        throw std::invalid_argument("Sgd: learning rate must be positive");
    }
}

void Sgd::step(std::span<nn::Parameter* const> params) const noexcept {
    for (nn::Parameter* p : params) {
        p->value -= learning_rate_ * p->grad;
    }
}

} // namespace dl::optim
