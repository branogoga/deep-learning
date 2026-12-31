#include "dl/tensor/sparse_matrix.hpp"

#include <algorithm>
#include <format>
#include <stdexcept>
#include <utility>
#include <vector>

#include "threads.hpp"

namespace dl {

namespace {

void require_matrix(const Tensor& tensor, const char* caller) {
    if (tensor.rank() != 2) {
        throw std::invalid_argument(
            std::format("{}: expected a rank-2 tensor, got {}", caller, to_string(tensor.shape())));
    }
}

} // namespace

SparseMatrix::SparseMatrix(Index rows, Index columns)
    : shape_{rows, columns}, row_offsets_(rows + 1, Index{0}) {}

SparseMatrix SparseMatrix::from_dense(const Tensor& dense) {
    require_matrix(dense, "SparseMatrix::from_dense");
    SparseMatrix matrix(dense.dim(0), dense.dim(1));
    for (Index row = 0; row < matrix.rows(); ++row) {
        for (Index column = 0; column < matrix.columns(); ++column) {
            if (const Scalar value = dense(row, column); value != Scalar{0}) {
                matrix.columns_.push_back(column);
                matrix.values_.push_back(value);
            }
        }
        matrix.row_offsets_[row + 1] = matrix.values_.size();
    }
    return matrix;
}

SparseMatrix SparseMatrix::from_entries(Index rows, Index columns,
                                        std::vector<SparseEntry> entries) {
    for (const SparseEntry& entry : entries) {
        if (entry.row >= rows || entry.column >= columns) {
            throw std::out_of_range(
                std::format("SparseMatrix::from_entries: entry ({}, {}) outside [{}, {}]",
                            entry.row, entry.column, rows, columns));
        }
    }
    std::ranges::stable_sort(entries, [](const SparseEntry& first, const SparseEntry& second) {
        return first.row != second.row ? first.row < second.row : first.column < second.column;
    });

    SparseMatrix matrix(rows, columns);
    matrix.columns_.reserve(entries.size());
    matrix.values_.reserve(entries.size());
    Index next = 0;
    for (Index row = 0; row < rows; ++row) {
        while (next < entries.size() && entries[next].row == row) {
            // Add up every entry at this position, then store the sum unless it is 0.
            const Index column = entries[next].column;
            Scalar sum = 0;
            for (; next < entries.size() && entries[next].row == row &&
                   entries[next].column == column;
                 ++next) {
                sum += entries[next].value;
            }
            if (sum != Scalar{0}) {
                matrix.columns_.push_back(column);
                matrix.values_.push_back(sum);
            }
        }
        matrix.row_offsets_[row + 1] = matrix.values_.size();
    }
    return matrix;
}

SparseMatrix SparseMatrix::from_compressed_rows(Index rows, Index columns,
                                                std::vector<Index> row_offsets,
                                                std::vector<Index> column_indices,
                                                std::vector<Scalar> values) {
    if (row_offsets.size() != rows + 1 || row_offsets.front() != 0 ||
        row_offsets.back() != values.size() || column_indices.size() != values.size()) {
        throw std::invalid_argument(std::format(
            "SparseMatrix::from_compressed_rows: {} rows need {} row offsets from 0 to {}, got "
            "{} offsets, {} columns and {} values",
            rows, rows + 1, values.size(), row_offsets.size(), column_indices.size(),
            values.size()));
    }
    for (Index row = 0; row < rows; ++row) {
        if (row_offsets[row + 1] < row_offsets[row]) {
            throw std::invalid_argument(
                std::format("SparseMatrix::from_compressed_rows: row offsets fall at row {}", row));
        }
        for (Index entry = row_offsets[row]; entry < row_offsets[row + 1]; ++entry) {
            if (column_indices[entry] >= columns ||
                (entry > row_offsets[row] && column_indices[entry] <= column_indices[entry - 1])) {
                throw std::invalid_argument(std::format(
                    "SparseMatrix::from_compressed_rows: row {} has columns out of range or "
                    "not strictly rising",
                    row));
            }
        }
    }
    SparseMatrix matrix(rows, columns);
    matrix.row_offsets_ = std::move(row_offsets);
    matrix.columns_ = std::move(column_indices);
    matrix.values_ = std::move(values);
    return matrix;
}

Index SparseMatrix::dim(Index axis) const {
    if (axis >= 2) {
        throw std::out_of_range(std::format("SparseMatrix::dim: axis {} of a matrix", axis));
    }
    return shape_[axis];
}

double SparseMatrix::density() const noexcept {
    const double positions = static_cast<double>(rows()) * static_cast<double>(columns());
    return positions == 0 ? 0.0 : static_cast<double>(non_zeros()) / positions;
}

Tensor SparseMatrix::to_dense() const {
    Tensor dense({rows(), columns()});
    for (Index row = 0; row < rows(); ++row) {
        const auto row_columns_span = row_columns(row);
        const auto row_values_span = row_values(row);
        for (Index i = 0; i < row_columns_span.size(); ++i) {
            dense(row, row_columns_span[i]) = row_values_span[i];
        }
    }
    return dense;
}

// Threads. Every product below shares its work between threads (detail::for_each_range) in
// pieces whose results don't overlap: ranges of rows of the result. Each entry of the result
// still gets its products in the same order as on one thread, so the floats don't depend on
// the number of threads, and they still equal the dense reference loop's.

/// Pieces of work per thread: enough that a thread with a slow piece (rows with many
/// non-zeros) doesn't hold up the others for long.
constexpr Index pieces_per_thread = 16;

Tensor matmul(const SparseMatrix& a, const Tensor& b) {
    require_matrix(b, "matmul");
    if (b.dim(0) != a.columns()) {
        throw std::invalid_argument(std::format("matmul: inner dimensions differ: {} * {}",
                                                to_string(a.shape()), to_string(b.shape())));
    }
    const Index n = b.dim(1);
    Tensor out = Tensor::zeros({a.rows(), n});
    // The dense matmul's i-p-j order, visiting only the p where a(i, p) is not 0. The rows of
    // the result are independent: each thread takes ranges of them.
    const Scalar* b_data = b.data().data();
    Scalar* out_data = out.data().data();
    const int threads =
        detail::threads_for_product(static_cast<double>(a.non_zeros()) * static_cast<double>(n));
    const Index pieces = pieces_per_thread * static_cast<Index>(threads);
    if (n == 1) {
        // Times a vector: every product of row i goes into the same out(i, 0). Added up in a
        // local variable it stays in a register; written back to memory each time, every
        // addition would wait for the previous one to be stored and read back. Same additions
        // in the same order, so the same result.
        detail::for_each_range(a.rows(), pieces, threads, [&](Index first, Index last) {
            for (Index i = first; i < last; ++i) {
                const auto columns = a.row_columns(i);
                const auto values = a.row_values(i);
                Scalar sum{0};
                for (Index entry = 0; entry < columns.size(); ++entry) {
                    sum += values[entry] * b_data[columns[entry]];
                }
                out_data[i] = sum;
            }
        });
        return out;
    }
    detail::for_each_range(a.rows(), pieces, threads, [&](Index first, Index last) {
        for (Index i = first; i < last; ++i) {
            const auto columns = a.row_columns(i);
            const auto values = a.row_values(i);
            Scalar* out_row = out_data + i * n;
            for (Index entry = 0; entry < columns.size(); ++entry) {
                const Scalar a_ip = values[entry];
                const Scalar* b_row = b_data + columns[entry] * n; // the jump: row p of b
                for (Index j = 0; j < n; ++j) {
                    out_row[j] += a_ip * b_row[j];
                }
            }
        }
    });
    return out;
}

Tensor matmul(const Tensor& a, const SparseMatrix& b) {
    require_matrix(a, "matmul");
    if (a.dim(1) != b.rows()) {
        throw std::invalid_argument(std::format("matmul: inner dimensions differ: {} * {}",
                                                to_string(a.shape()), to_string(b.shape())));
    }
    const Index m = a.dim(0);
    const Index k = b.rows();
    const Index n = b.columns();
    Tensor out = Tensor::zeros({m, n});
    // i-p-j as in the dense matmul; for each p only the j where b(p, j) is not 0.
    const Scalar* a_data = a.data().data();
    Scalar* out_data = out.data().data();
    const int threads =
        detail::threads_for_product(static_cast<double>(m) * static_cast<double>(b.non_zeros()));
    const Index pieces = pieces_per_thread * static_cast<Index>(threads);
    // Threads take ranges of rows of the result. A single row (a gradient G^T X with one output)
    // stays on one thread: splitting its columns instead, each thread had to find where its
    // range starts in every row of b, and with b read from main memory that made it slower
    // than one thread (7.0 against 5.7 ms for 25,000 x 28,245 at 0.49%).
    detail::for_each_range(m, pieces, threads, [&](Index first, Index last) {
        for (Index i = first; i < last; ++i) {
            Scalar* out_row = out_data + i * n;
            for (Index p = 0; p < k; ++p) {
                const Scalar a_ip = a_data[i * k + p];
                const auto columns = b.row_columns(p);
                const auto values = b.row_values(p);
                for (Index entry = 0; entry < columns.size(); ++entry) {
                    out_row[columns[entry]] += a_ip * values[entry];
                }
            }
        }
    });
    return out;
}

namespace {
void gustavson_rows(const SparseMatrix& a, const SparseMatrix& b, Index first_row, Index end_row,
                    std::vector<Scalar>& accumulators, std::vector<char>& touched,
                    std::vector<Index>& touched_columns, std::vector<Index>& sizes,
                    std::vector<Index>& columns, std::vector<Scalar>& values);
} // namespace

SparseMatrix matmul(const SparseMatrix& a, const SparseMatrix& b) {
    if (a.columns() != b.rows()) {
        throw std::invalid_argument(std::format("matmul: inner dimensions differ: {} * {}",
                                                to_string(a.shape()), to_string(b.shape())));
    }
    const Index n = b.columns();
    // The multiply-adds: for each non-zero a(i, p), the non-zeros of row p of b.
    double multiply_adds = 0;
    for (Index i = 0; i < a.rows(); ++i) {
        for (const Index p : a.row_columns(i)) {
            multiply_adds += static_cast<double>(b.row_columns(p).size());
        }
    }
    const int threads = detail::threads_for_product(multiply_adds);
    // Each range of rows of the result is built apart (its own accumulators, its own arrays),
    // then the ranges are joined in order.
    struct Rows {
        std::vector<Index> sizes; ///< non-zeros of each row
        std::vector<Index> columns;
        std::vector<Scalar> values;
    };
    const Index pieces = std::min(a.rows(), pieces_per_thread * static_cast<Index>(threads));
    std::vector<Rows> parts(std::max<Index>(1, pieces));
    detail::for_each_range(pieces, pieces, threads, [&](Index first, Index last) {
        std::vector<Scalar> accumulators(n, Scalar{0});
        std::vector<char> touched(n, 0);
        std::vector<Index> touched_columns;
        for (Index part = first; part < last; ++part) {
            const Index first_row = a.rows() * part / pieces;
            const Index end_row = a.rows() * (part + 1) / pieces;
            gustavson_rows(a, b, first_row, end_row, accumulators, touched, touched_columns,
                           parts[part].sizes, parts[part].columns, parts[part].values);
        }
    });
    std::vector<Index> row_offsets{0};
    std::vector<Index> columns;
    std::vector<Scalar> values;
    row_offsets.reserve(a.rows() + 1);
    for (const Rows& part : parts) {
        for (const Index size : part.sizes) {
            row_offsets.push_back(row_offsets.back() + size);
        }
        columns.insert(columns.end(), part.columns.begin(), part.columns.end());
        values.insert(values.end(), part.values.begin(), part.values.end());
    }
    return SparseMatrix::from_compressed_rows(a.rows(), n, std::move(row_offsets),
                                              std::move(columns), std::move(values));
}

namespace {

/// Rows [first_row, end_row) of a * b by Gustavson's algorithm, appended to sizes (non-zeros
/// per row), columns and values. accumulators and touched hold n zeros, and are left so.
void gustavson_rows(const SparseMatrix& a, const SparseMatrix& b, Index first_row, Index end_row,
                    std::vector<Scalar>& accumulators, std::vector<char>& touched,
                    std::vector<Index>& touched_columns, std::vector<Index>& sizes,
                    std::vector<Index>& columns, std::vector<Scalar>& values) {
    for (Index i = first_row; i < end_row; ++i) {
        const Index stored_before = columns.size();
        touched_columns.clear();
        const auto a_columns = a.row_columns(i);
        const auto a_values = a.row_values(i);
        for (Index entry = 0; entry < a_columns.size(); ++entry) {
            const Index p = a_columns[entry];
            const Scalar a_ip = a_values[entry];
            const auto b_columns = b.row_columns(p);
            const auto b_values = b.row_values(p);
            for (Index b_entry = 0; b_entry < b_columns.size(); ++b_entry) {
                const Index j = b_columns[b_entry];
                if (touched[j] == 0) {
                    touched[j] = 1;
                    touched_columns.push_back(j);
                }
                accumulators[j] += a_ip * b_values[b_entry];
            }
        }
        // Columns come in the order they were first touched: sort them, store, and reset.
        std::ranges::sort(touched_columns);
        for (const Index j : touched_columns) {
            if (accumulators[j] != Scalar{0}) {
                columns.push_back(j);
                values.push_back(accumulators[j]);
            }
            accumulators[j] = Scalar{0};
            touched[j] = 0;
        }
        sizes.push_back(columns.size() - stored_before);
    }
}

} // namespace

SparseMatrix transpose(const SparseMatrix& matrix) {
    std::vector<SparseEntry> entries;
    entries.reserve(matrix.non_zeros());
    for (Index row = 0; row < matrix.rows(); ++row) {
        const auto columns = matrix.row_columns(row);
        const auto values = matrix.row_values(row);
        for (Index entry = 0; entry < columns.size(); ++entry) {
            entries.push_back({.row = columns[entry], .column = row, .value = values[entry]});
        }
    }
    return SparseMatrix::from_entries(matrix.columns(), matrix.rows(), std::move(entries));
}

SparseMatrix select_rows(const SparseMatrix& matrix, std::span<const Index> indices) {
    // Each row is copied as it is stored (its columns already rising), so the three arrays can
    // be built directly, without sorting entries: this runs once per mini-batch.
    std::vector<Index> row_offsets{0};
    row_offsets.reserve(indices.size() + 1);
    std::vector<Index> column_indices;
    std::vector<Scalar> values;
    for (const Index index : indices) {
        if (index >= matrix.rows()) {
            throw std::out_of_range(
                std::format("select_rows: row {} of a matrix with {} rows", index, matrix.rows()));
        }
        const auto row_columns = matrix.row_columns(index);
        const auto row_values = matrix.row_values(index);
        column_indices.insert(column_indices.end(), row_columns.begin(), row_columns.end());
        values.insert(values.end(), row_values.begin(), row_values.end());
        row_offsets.push_back(values.size());
    }
    return SparseMatrix::from_compressed_rows(indices.size(), matrix.columns(),
                                              std::move(row_offsets), std::move(column_indices),
                                              std::move(values));
}

Tensor select_rows(const Tensor& matrix, std::span<const Index> indices) {
    require_matrix(matrix, "select_rows");
    const Index columns = matrix.dim(1);
    Tensor result({indices.size(), columns});
    for (Index row = 0; row < indices.size(); ++row) {
        if (indices[row] >= matrix.dim(0)) {
            throw std::out_of_range(std::format("select_rows: row {} of a matrix with {} rows",
                                                indices[row], matrix.dim(0)));
        }
        for (Index column = 0; column < columns; ++column) {
            result(row, column) = matrix(indices[row], column);
        }
    }
    return result;
}

std::string to_string(const SparseMatrix& matrix) {
    std::string text =
        std::format("sparse {}, {} non-zeros", to_string(matrix.shape()), matrix.non_zeros());
    const char* separator = ": ";
    for (Index row = 0; row < matrix.rows(); ++row) {
        const auto columns = matrix.row_columns(row);
        const auto values = matrix.row_values(row);
        for (Index entry = 0; entry < columns.size(); ++entry) {
            text += std::format("{}({}, {}) {}", separator, row, columns[entry], values[entry]);
            separator = ", ";
        }
    }
    return text;
}

} // namespace dl
