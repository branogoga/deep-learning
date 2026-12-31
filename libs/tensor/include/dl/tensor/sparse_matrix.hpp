#pragma once

#include <algorithm>
#include <cassert>
#include <span>
#include <string>
#include <vector>

#include "dl/core/types.hpp"
#include "dl/tensor/tensor.hpp"

namespace dl {

/// One stored value of a sparse matrix: matrix(row, column) = value.
struct SparseEntry {
    Index row;
    Index column;
    Scalar value;
};

/// A rank-2 matrix that stores only its non-zero values: compressed sparse rows (CSR).
///
/// For data where almost every value is 0, such as word counts (a review uses a few hundred of
/// tens of thousands of words), a dense Tensor wastes memory and time on zeros: 25,000 reviews x
/// 50,000 words are 1.25 billion floats (5 GB), of which a few million are not 0.
///
/// The layout, for the matrix
///     [ 0  2  0  0 ]
///     [ 0  0  0  0 ]
///     [ 1  0  0  3 ]
/// is three arrays:
///     values       2  1  3        the non-zeros, row by row, left to right
///     columns      1  0  3        the column of each value
///     row_offsets  0  1  1  3     row r's values are values[row_offsets[r] .. row_offsets[r+1])
///
/// It reads like a rank-2 Tensor (shape(), rank(), dim(), m(row, column), to_string) and works
/// with the same operations (matmul with a dense Tensor on either side, transpose, select_rows),
/// so code written for a dense batch of inputs works on a sparse one too. Values can't be
/// assigned one by one: build the matrix from a dense Tensor or from a list of entries.
class SparseMatrix {
public:
    /// A rows x columns matrix of zeros (nothing stored).
    SparseMatrix(Index rows, Index columns);
    SparseMatrix() : SparseMatrix(0, 0) {}

    /// The non-zero values of a rank-2 tensor. Throws std::invalid_argument for another rank.
    [[nodiscard]] static SparseMatrix from_dense(const Tensor& dense);

    /// From entries in any order. Entries at the same position are added up; values that are
    /// (or add up to) 0 are not stored. Throws std::out_of_range for a position outside the shape.
    [[nodiscard]] static SparseMatrix from_entries(Index rows, Index columns,
                                                   std::vector<SparseEntry> entries);

    /// From the three arrays of the layout above, as they are. The fastest way to build a big
    /// matrix row by row. Throws std::invalid_argument unless row_offsets has rows + 1 rising
    /// entries from 0 to values.size(), and each row's columns are below `columns` and strictly
    /// rising. Zeros in `values` are kept as given.
    [[nodiscard]] static SparseMatrix from_compressed_rows(Index rows, Index columns,
                                                           std::vector<Index> row_offsets,
                                                           std::vector<Index> column_indices,
                                                           std::vector<Scalar> values);

    [[nodiscard]] const Tensor::Shape& shape() const noexcept { return shape_; }
    [[nodiscard]] Index rank() const noexcept { return 2; }
    [[nodiscard]] Index dim(Index axis) const;
    [[nodiscard]] Index rows() const noexcept { return shape_[0]; }
    [[nodiscard]] Index columns() const noexcept { return shape_[1]; }

    /// How many values are stored, and their share of all rows x columns positions.
    [[nodiscard]] Index non_zeros() const noexcept { return values_.size(); }
    [[nodiscard]] double density() const noexcept;

    /// The value at (row, column), 0 if nothing is stored there. Checked by assert in debug
    /// builds only; a binary search in the row, so prefer row_columns()/row_values() in loops.
    [[nodiscard]] Scalar operator()(Index row, Index column) const {
        assert(row < rows() && column < columns() && "index out of range");
        const auto row_columns_span = row_columns(row);
        const auto found = std::ranges::lower_bound(row_columns_span, column);
        if (found == row_columns_span.end() || *found != column) {
            return Scalar{0};
        }
        return values_[row_offsets_[row] + static_cast<Index>(found - row_columns_span.begin())];
    }

    /// The stored columns (ascending) and values of one row.
    [[nodiscard]] std::span<const Index> row_columns(Index row) const {
        return std::span<const Index>{columns_}.subspan(row_offsets_[row],
                                                        row_offsets_[row + 1] - row_offsets_[row]);
    }
    [[nodiscard]] std::span<const Scalar> row_values(Index row) const {
        return std::span<const Scalar>{values_}.subspan(row_offsets_[row],
                                                        row_offsets_[row + 1] - row_offsets_[row]);
    }

    /// The same matrix with every zero written out.
    [[nodiscard]] Tensor to_dense() const;

    friend bool operator==(const SparseMatrix&, const SparseMatrix&) = default;

private:
    Tensor::Shape shape_;
    std::vector<Index> row_offsets_; ///< rows + 1 entries
    std::vector<Index> columns_;
    std::vector<Scalar> values_;
};

/// Sparse (m x k) * dense (k x n) -> dense (m x n). Work is proportional to the non-zeros of
/// `a` times n. For finite values the result equals the reference dense product
/// matmul(a.to_dense(), b, MatmulBackend::reference) bit for bit: the same products are added in
/// the same order, only the zero ones are skipped.
Tensor matmul(const SparseMatrix& a, const Tensor& b);

/// Dense (m x k) * sparse (k x n) -> dense (m x n), equal bit for bit to the reference
/// matmul(a, b.to_dense(), MatmulBackend::reference) for finite values (in the dense product,
/// 0 * infinity would give NaN).
Tensor matmul(const Tensor& a, const SparseMatrix& b);

/// Sparse (m x k) * sparse (k x n) -> sparse (m x n), row by row (Gustavson's algorithm): row i
/// of the product adds up a(i, p) times row p of `b` over the p where a(i, p) is not 0, in a
/// dense row of n accumulators, and then stores the columns it touched, in order. The work is
/// one multiply-add per pair of non-zeros a(i, p), b(p, j), plus sorting each row's columns.
/// Values that add up to exactly 0 are not stored; the others equal those of the reference
/// matmul(a.to_dense(), b.to_dense(), MatmulBackend::reference) bit for bit, for finite values.
SparseMatrix matmul(const SparseMatrix& a, const SparseMatrix& b);

SparseMatrix transpose(const SparseMatrix& matrix);

/// The rows at the given indices, in that order (for both kinds of matrix).
/// Throws std::out_of_range for an index past the last row.
SparseMatrix select_rows(const SparseMatrix& matrix, std::span<const Index> indices);
Tensor select_rows(const Tensor& matrix, std::span<const Index> indices);

/// The shape and the stored entries, e.g. "sparse [3, 4], 3 non-zeros: (0, 1) 2, (2, 0) 1, ...".
std::string to_string(const SparseMatrix& matrix);

} // namespace dl
