#pragma once

#include "dl/core/types.hpp"
#include "dl/tensor/input_batch.hpp"
#include "dl/tensor/sparse_matrix.hpp"
#include "dl/tensor/tensor.hpp"

namespace dl::data {

/// Samples as matrices, one sample per row:
///     inputs   [samples, features]
///     targets  [samples, outputs]
/// This is the batch layout Dense::forward() consumes. The inputs are any InputBatch: a dense
/// Tensor (Dataset) or, for data that is almost all zeros such as word counts, a SparseMatrix
/// (SparseDataset). The targets are always dense.
template <InputBatch Batch>
struct BasicDataset {
    Batch inputs;
    Tensor targets;

    [[nodiscard]] Index size() const { return inputs.rank() == 2 ? inputs.dim(0) : 0; }
    [[nodiscard]] Index features() const { return inputs.rank() == 2 ? inputs.dim(1) : 0; }
    [[nodiscard]] Index outputs() const { return targets.rank() == 2 ? targets.dim(1) : 0; }
};

using Dataset = BasicDataset<Tensor>;
using SparseDataset = BasicDataset<SparseMatrix>;

} // namespace dl::data
