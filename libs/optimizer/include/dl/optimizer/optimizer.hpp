#pragma once

#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "dl/core/types.hpp"
#include "dl/neural-network/parameter.hpp"
#include "dl/tensor/tensor.hpp"

namespace dl::optimizer {

/// Something that changes parameters, one step at a time, using their gradients.
///
/// The optimizers with memory (momentum, the adaptive ones) keep one state tensor per parameter,
/// matched by position: pass the same parameters in the same order on every step. Their first
/// step sets the state up; a later step with a different number or shape of parameters throws
/// std::invalid_argument.
class Optimizer {
public:
    Optimizer() = default;
    Optimizer(const Optimizer&) = default;
    Optimizer(Optimizer&&) = default;
    Optimizer& operator=(const Optimizer&) = default;
    Optimizer& operator=(Optimizer&&) = default;
    virtual ~Optimizer() = default;

    virtual void step(std::span<const neural_network::ParameterReference> parameters) = 0;
    [[nodiscard]] virtual std::string name() const = 0;
    [[nodiscard]] virtual Scalar learning_rate() const noexcept = 0;
};

/// Heavy-ball momentum (Polyak, 1964), or Nesterov's accelerated gradient:
///     v = momentum * v + g
///     w -= learning_rate * v                      (heavy ball)
///     w -= learning_rate * (g + momentum * v)     (Nesterov: a look ahead along v)
/// v sums past gradients with weights momentum^k, so along a direction where they agree the
/// step grows up to 1 / (1 - momentum) times; where they alternate they cancel.
class Momentum final : public Optimizer {
public:
    /// Throws std::invalid_argument unless learning_rate > 0 and 0 <= momentum < 1.
    Momentum(Scalar learning_rate, Scalar momentum = 0.9F, bool nesterov = false);
    void step(std::span<const neural_network::ParameterReference> parameters) override;
    [[nodiscard]] std::string name() const override;
    [[nodiscard]] Scalar learning_rate() const noexcept override { return learning_rate_; }

private:
    Scalar learning_rate_;
    Scalar momentum_;
    bool nesterov_;
    std::vector<Tensor> velocity_;
};

/// AdaGrad (Duchi, Hazan and Singer, 2011): every weight gets its own learning rate, smaller the
/// more it has already moved:
///     s += g^2;   w -= learning_rate * g / (sqrt(s) + epsilon)
/// A weight whose gradient is usually 0 (a rare word) keeps a large rate. s only grows, so every
/// rate shrinks forever.
class AdaGrad final : public Optimizer {
public:
    explicit AdaGrad(Scalar learning_rate, Scalar epsilon = 1e-8F);
    void step(std::span<const neural_network::ParameterReference> parameters) override;
    [[nodiscard]] std::string name() const override { return "AdaGrad"; }
    [[nodiscard]] Scalar learning_rate() const noexcept override { return learning_rate_; }

private:
    Scalar learning_rate_;
    Scalar epsilon_;
    std::vector<Tensor> squares_;
};

/// RMSProp (Hinton, 2012): AdaGrad with a moving average instead of the sum, so the rates
/// follow the recent gradients instead of shrinking forever:
///     s = decay * s + (1 - decay) * g^2;   w -= learning_rate * g / (sqrt(s) + epsilon)
class RmsProp final : public Optimizer {
public:
    RmsProp(Scalar learning_rate, Scalar decay = 0.9F, Scalar epsilon = 1e-8F);
    void step(std::span<const neural_network::ParameterReference> parameters) override;
    [[nodiscard]] std::string name() const override { return "RMSProp"; }
    [[nodiscard]] Scalar learning_rate() const noexcept override { return learning_rate_; }

private:
    Scalar learning_rate_;
    Scalar decay_;
    Scalar epsilon_;
    std::vector<Tensor> squares_;
};

/// Adam (Kingma and Ba, 2015): momentum on the gradient and RMSProp's scale, both corrected for
/// starting at 0:
///     m = beta1 * m + (1 - beta1) * g;   v = beta2 * v + (1 - beta2) * g^2
///     w -= learning_rate * (m / (1 - beta1^t)) / (sqrt(v / (1 - beta2^t)) + epsilon)
/// With weight_decay > 0 it is AdamW (Loshchilov and Hutter, 2019): every value also shrinks by
/// learning_rate * weight_decay * w, outside the adaptive scaling (applied to every parameter
/// given, biases included).
class Adam final : public Optimizer {
public:
    explicit Adam(Scalar learning_rate, Scalar beta1 = 0.9F, Scalar beta2 = 0.999F,
                  Scalar epsilon = 1e-8F, Scalar weight_decay = 0);
    void step(std::span<const neural_network::ParameterReference> parameters) override;
    [[nodiscard]] std::string name() const override { return weight_decay_ > 0 ? "AdamW" : "Adam"; }
    [[nodiscard]] Scalar learning_rate() const noexcept override { return learning_rate_; }

private:
    Scalar learning_rate_;
    Scalar beta1_;
    Scalar beta2_;
    Scalar epsilon_;
    Scalar weight_decay_;
    Index steps_{0};
    std::vector<Tensor> first_;
    std::vector<Tensor> second_;
};

/// The names make_optimizer() accepts, in the order the comparison prints them.
inline constexpr std::string_view optimizer_names[] = {"gradient-descent", "momentum", "nesterov",
                                                       "adagrad",          "rmsprop",  "adam"};

/// An optimizer by name (see optimizer_names) with the default settings above. Throws
/// std::invalid_argument for an unknown name or a learning rate <= 0.
[[nodiscard]] std::unique_ptr<Optimizer> make_optimizer(std::string_view name,
                                                        Scalar learning_rate);

} // namespace dl::optimizer
