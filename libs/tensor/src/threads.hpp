#pragma once

#include <algorithm>

#include "dl/core/types.hpp"

/// Sharing the products of this library between threads (OpenMP). Not for the blocked kernel
/// files: they are compiled for other instruction sets and must not use templates.
namespace dl::detail {

/// The threads a product of this many multiply-adds should use: one below 128 x 128 x 128
/// (starting threads would cost more than they save), else matmul_threads().
int threads_for_product(double multiply_adds);

/// Calls work(begin, end) for `pieces` consecutive ranges that cover [0, count), on `threads`
/// threads; a free thread takes the next range. With one thread: once, for the whole range,
/// and without OpenMP, whose start costs microseconds.
template <typename Work>
void for_each_range(Index count, Index pieces, int threads, const Work& work) {
    if (threads <= 1 || count <= 1) {
        work(Index{0}, count);
        return;
    }
    pieces = std::clamp(pieces, Index{1}, count);
#pragma omp parallel for num_threads(threads) schedule(dynamic, 1)
    for (Index piece = 0; piece < pieces; ++piece) {
        work(count * piece / pieces, count * (piece + 1) / pieces);
    }
}

} // namespace dl::detail
