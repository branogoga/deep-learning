#pragma once

#include <concepts>

#include "dl/tensor/sparse_matrix.hpp"
#include "dl/tensor/tensor.hpp"

namespace dl {

/// A batch of samples, one per row, as a layer's input: a dense Tensor, a SparseMatrix, or any
/// other type that has a shape and multiplies with a dense Tensor on either side.
///
/// That is all a Dense layer needs: Y = X * W^T on the way forward, dL/dW = G^T * X on the way
/// back. Writing single values, elementwise arithmetic or a flat data() array are not part of
/// it, because they make no sense for every kind of batch (a sparse one stores no zeros).
///
/// The shape must be [samples, features]; functions taking an InputBatch check that at run time.
template <typename Batch>
concept InputBatch = requires(const Batch& batch, const Tensor& dense) {
    { batch.shape() } -> std::convertible_to<const Tensor::Shape&>;
    { matmul(batch, dense) } -> std::same_as<Tensor>;
    { matmul(dense, batch) } -> std::same_as<Tensor>;
};

static_assert(InputBatch<Tensor>);
static_assert(InputBatch<SparseMatrix>);

} // namespace dl
