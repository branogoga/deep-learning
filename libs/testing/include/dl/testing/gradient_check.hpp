#pragma once

#include "dl/core/types.hpp"

namespace dl::testing {

/// Central finite difference  (f(p + epsilon) - f(p - epsilon)) / (2 * epsilon).
///
/// `param` is nudged in place and restored afterwards; `f` must recompute the loss
/// from scratch each call. Compare the result against the analytic gradient from
/// backward() - this is the main correctness check for every layer we write.
template <typename F>
Scalar numerical_gradient(F&& f, Scalar& param, Scalar epsilon = Scalar{1e-2F}) {
    const Scalar original = param;
    param = original + epsilon;
    const Scalar plus = f();
    param = original - epsilon;
    const Scalar minus = f();
    param = original;
    return (plus - minus) / (Scalar{2} * epsilon);
}

} // namespace dl::testing
