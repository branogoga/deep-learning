#pragma once

#include "dl/core/types.hpp"

namespace dl::testing {

/// Central finite difference  (f(p + eps) - f(p - eps)) / (2 * eps).
///
/// `param` is nudged in place and restored afterwards; `f` must recompute the loss
/// from scratch each call. Compare the result against the analytic gradient from
/// backward() - this is the main correctness check for every layer we write.
template <typename F>
Scalar numerical_gradient(F&& f, Scalar& param, Scalar eps = Scalar{1e-2F}) {
    const Scalar original = param;
    param = original + eps;
    const Scalar plus = f();
    param = original - eps;
    const Scalar minus = f();
    param = original;
    return (plus - minus) / (Scalar{2} * eps);
}

} // namespace dl::testing
