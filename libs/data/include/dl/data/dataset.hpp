#pragma once

#include "dl/core/types.hpp"
#include "dl/tensor/tensor.hpp"

namespace dl::data {

/// Samples as matrices, one sample per row:
///     inputs   [samples, features]
///     targets  [samples, outputs]
/// This is the batch layout Dense::forward() consumes.
struct Dataset {
    Tensor inputs;
    Tensor targets;

    [[nodiscard]] Index size() const { return inputs.rank() == 2 ? inputs.dim(0) : 0; }
    [[nodiscard]] Index features() const { return inputs.rank() == 2 ? inputs.dim(1) : 0; }
    [[nodiscard]] Index outputs() const { return targets.rank() == 2 ? targets.dim(1) : 0; }
};

} // namespace dl::data
