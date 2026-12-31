// The cache-blocked, register-tiled matrix product, written once and compiled twice:
// blocked_matmul.cpp builds it for plain x86-64 (SSE2), blocked_matmul_avx2.cpp for AVX2 and
// FMA. Each defines DL_KERNEL_NAMESPACE, DL_KERNEL_VECTOR_BYTES (16 for SSE2, 32 for AVX2),
// DL_KERNEL_TILE_ROWS and DL_KERNEL_TILE_VECTORS (vectors per row of a tile) first.
//
// The tile of sums is written with GCC's vector types: a Vector holds 4 or 8 floats, and
// a * b + c on Vectors is that operation on each float, in one instruction. Left to itself the
// compiler vectorized plain loops one way for AVX2 (well) and another for SSE2 (across the rows
// of the tile, with shuffles everywhere, slower than the reference loop).
//
// Why no standard library here: a function template or inline function used in this file
// (std::min, say) is compiled into both object files, and the linker keeps one copy for the
// whole program. If it kept the AVX2 copy, the plain build would run AVX2 instructions and
// crash on a processor without them. Plain loops and functions of our own, in a namespace of
// their own, have no such twin. <omp.h> only declares C functions of the OpenMP library, and
// the code the compiler makes for each "#pragma omp" region stays inside this file.
//
// The order of the additions is the reference loop's: every out(i, j) starts at 0 and gets
// a(i, 0) b(0, j), then a(i, 1) b(1, j), and so on, rounded to float after each step. So
// without FMA the result equals the reference product bit for bit; with FMA (multiply and add
// rounded once, not twice) it differs in the last bits.

#include <omp.h>

#include <cstddef>

namespace dl::blocked_kernels::DL_KERNEL_NAMESPACE {

namespace {

using Size = std::size_t;

/// A tile of the result kept in registers: tile_rows x tile_vectors Vectors of sums.
using Vector = float __attribute__((vector_size(DL_KERNEL_VECTOR_BYTES)));
constexpr Size vector_floats = DL_KERNEL_VECTOR_BYTES / sizeof(float);
constexpr Size tile_rows = DL_KERNEL_TILE_ROWS;
constexpr Size tile_vectors = DL_KERNEL_TILE_VECTORS;
constexpr Size tile_columns = tile_vectors * vector_floats;
/// A block of A (block_rows x block_depth floats, 96 kB for AVX2) stays in L2 while every
/// tile of a strip of B passes by; a strip of B (block_depth x tile_columns, 16 kB) stays in
/// L1 while every tile of the block of A passes by.
constexpr Size block_depth = 256;
constexpr Size block_rows = tile_rows * 16;
/// A panel of B (block_depth x block_columns floats, 2 MB) stays in L3.
constexpr Size block_columns = tile_columns * 128;

Size smaller(Size a, Size b) {
    return a < b ? a : b;
}

/// vector_floats floats from anywhere in memory (no alignment needed), and back.
Vector load(const float* from) {
    Vector vector;
    __builtin_memcpy(&vector, from, sizeof vector);
    return vector;
}

void store(float* to, Vector vector) {
    __builtin_memcpy(to, &vector, sizeof vector);
}

/// out tile (tile_rows x tile_columns, row stride `stride`) += packed A strip * packed B
/// strip. The packed A strip holds, for each p, the tile_rows values a(i, p) side by side; the
/// packed B strip holds, for each p, the tile_columns values b(p, j) side by side.
/// Always inlined: a tile is only some hundred cycles of work.
[[gnu::always_inline]] inline void multiply_tile(Size depth, const float* packed_a,
                                                 const float* packed_b, float* out,
                   Size stride) {
    Vector sums[tile_rows][tile_vectors];
    for (Size i = 0; i < tile_rows; ++i) {
        for (Size v = 0; v < tile_vectors; ++v) {
            sums[i][v] = load(out + i * stride + v * vector_floats);
        }
    }
    for (Size p = 0; p < depth; ++p) {
        const float* a = packed_a + p * tile_rows;
        Vector b[tile_vectors];
        for (Size v = 0; v < tile_vectors; ++v) {
            b[v] = load(packed_b + p * tile_columns + v * vector_floats);
        }
        for (Size i = 0; i < tile_rows; ++i) {
            for (Size v = 0; v < tile_vectors; ++v) {
                sums[i][v] += a[i] * b[v]; // the float a[i] times each float of b[v]
            }
        }
    }
    for (Size i = 0; i < tile_rows; ++i) {
        for (Size v = 0; v < tile_vectors; ++v) {
            store(out + i * stride + v * vector_floats, sums[i][v]);
        }
    }
}

/// Copies rows [row, row + rows) x columns [depth_start, depth_start + depth) of A (k columns)
/// into strips of tile_rows rows, padding the last strip with zeros.
void pack_a(const float* a, Size k, Size row, Size rows, Size depth_start, Size depth,
            float* packed) {
    for (Size strip = 0; strip < rows; strip += tile_rows) {
        for (Size p = 0; p < depth; ++p) {
            for (Size i = 0; i < tile_rows; ++i) {
                *packed++ = strip + i < rows ? a[(row + strip + i) * k + depth_start + p] : 0.0F;
            }
        }
    }
}

/// Copies rows [depth_start, depth_start + depth) of strips [first_strip, end_strip) of the
/// panel at columns [column, column + columns) of B (n columns) into their place in the packed
/// panel, tile_columns columns per strip, padding the last strip with zeros. A thread packs its
/// whole range in one call: packing strip by strip, one call each, made small products 10 to
/// 25% slower (measured; the compiler optimized the one-strip loop worse).
void pack_b(const float* b, Size n, Size depth_start, Size depth, Size column, Size columns,
            Size first_strip, Size end_strip, float* packed_panel) {
    float* packed = packed_panel + first_strip * tile_columns * depth;
    for (Size strip = first_strip * tile_columns; strip < end_strip * tile_columns;
         strip += tile_columns) {
        for (Size p = 0; p < depth; ++p) {
            for (Size j = 0; j < tile_columns; ++j) {
                *packed++ =
                    strip + j < columns ? b[(depth_start + p) * n + column + strip + j] : 0.0F;
            }
        }
    }
}

/// The tiles of rows [row, row + rows) of the result and strips [first_strip, end_strip) of
/// the current panel (columns [column, column + columns)): packs that block of A into
/// packed_a, then multiplies it with each strip. `edge` is room for one tile.
void multiply_block(Size n, Size k, const float* a, float* out, Size row, Size rows, Size column,
                    Size columns, Size first_strip, Size end_strip, Size depth_start, Size depth,
                    const float* packed_b, float* packed_a, float* edge) {
    pack_a(a, k, row, rows, depth_start, depth, packed_a);
    for (Size strip = first_strip; strip < end_strip; ++strip) {
        const Size tile_column = strip * tile_columns;
        const float* b_strip = packed_b + tile_column * depth;
        const Size used_columns = smaller(tile_columns, columns - tile_column);
        for (Size tile_row = 0; tile_row < rows; tile_row += tile_rows) {
            const float* a_strip = packed_a + tile_row * depth;
            const Size used_rows = smaller(tile_rows, rows - tile_row);
            float* target = out + (row + tile_row) * n + column + tile_column;
            if (used_rows == tile_rows && used_columns == tile_columns) {
                multiply_tile(depth, a_strip, b_strip, target, n);
                continue;
            }
            // A tile at the edge: work on a full-size copy, keep the part inside.
            for (Size i = 0; i < tile_rows; ++i) {
                for (Size j = 0; j < tile_columns; ++j) {
                    edge[i * tile_columns + j] =
                        i < used_rows && j < used_columns ? target[i * n + j] : 0.0F;
                }
            }
            multiply_tile(depth, a_strip, b_strip, edge, tile_columns);
            for (Size i = 0; i < used_rows; ++i) {
                for (Size j = 0; j < used_columns; ++j) {
                    target[i * n + j] = edge[i * tile_columns + j];
                }
            }
        }
    }
}

/// The same loops as multiply's below, on the calling thread alone: no OpenMP at all, since
/// starting a parallel region costs microseconds, more than a small product takes.
void multiply_on_one_thread(Size m, Size n, Size k, const float* a, const float* b, float* out,
                            float* packed_a, float* packed_b) {
    float edge[tile_rows * tile_columns];
    for (Size column = 0; column < n; column += block_columns) {
        const Size columns = smaller(block_columns, n - column);
        const Size strips = (columns + tile_columns - 1) / tile_columns;
        for (Size depth_start = 0; depth_start < k; depth_start += block_depth) {
            const Size depth = smaller(block_depth, k - depth_start);
            pack_b(b, n, depth_start, depth, column, columns, 0, strips, packed_b);
            for (Size row = 0; row < m; row += block_rows) {
                multiply_block(n, k, a, out, row, smaller(block_rows, m - row), column, columns,
                               0, strips, depth_start, depth, packed_b, packed_a, edge);
            }
        }
    }
}

} // namespace

Size packed_a_size() {
    return block_rows * block_depth;
}

Size packed_b_size() {
    return block_depth * block_columns;
}

/// out (m x n, all zeros) = a (m x k) * b (k x n), all row-major, on `threads` threads.
/// packed_a holds threads x packed_a_size() floats (a block of A for each thread), packed_b
/// packed_b_size() (one panel of B, shared).
///
/// The threads share the work the way BLIS, OpenBLAS and MKL do: all of them pack the panel of B
/// together (it sits in the L3 they share) and wait until it's complete. Then each takes pieces
/// of work: a block of A, packed into the thread's own buffer (its own L2), times a range of
/// strips of the panel. A product with few rows has few blocks of A, so the strips are split
/// into ranges until there are about four pieces per thread; packing a block of A once per range
/// costs little next to multiplying it with hundreds of columns. A tile of the result belongs to
/// one piece, and gets its products in the same order as with one thread, so the result doesn't
/// depend on the number of threads.
void multiply(Size m, Size n, Size k, const float* a, const float* b, float* out, float* packed_a,
              float* packed_b, int threads) {
    if (threads <= 1) {
        multiply_on_one_thread(m, n, k, a, b, out, packed_a, packed_b);
        return;
    }
    const Size row_blocks = (m + block_rows - 1) / block_rows;
    const Size wanted_pieces = 4 * static_cast<Size>(threads);
#pragma omp parallel num_threads(threads)
    {
        const auto thread = static_cast<Size>(omp_get_thread_num());
        const auto team = static_cast<Size>(omp_get_num_threads());
        float* own_packed_a = packed_a + thread * packed_a_size();
        float edge[tile_rows * tile_columns];
        for (Size column = 0; column < n; column += block_columns) {
            const Size columns = smaller(block_columns, n - column);
            const Size strips = (columns + tile_columns - 1) / tile_columns;
            const Size ranges =
                smaller(strips, (wanted_pieces + row_blocks - 1) / row_blocks); // at least 1
            const Size strips_per_range = (strips + ranges - 1) / ranges;
            for (Size depth_start = 0; depth_start < k; depth_start += block_depth) {
                const Size depth = smaller(block_depth, k - depth_start);
                // Each thread packs its share of the strips of the panel, in one call; then
                // all wait until the panel is complete.
                pack_b(b, n, depth_start, depth, column, columns, strips * thread / team,
                       strips * (thread + 1) / team, packed_b);
#pragma omp barrier
                // Pieces go to whichever thread is free; again a barrier at the end, before
                // the panel is packed again.
#pragma omp for schedule(dynamic, 1)
                for (Size piece = 0; piece < row_blocks * ranges; ++piece) {
                    const Size row = piece / ranges * block_rows;
                    const Size first_strip = piece % ranges * strips_per_range;
                    if (first_strip >= strips) {
                        continue; // the last ranges can be empty (5 strips in 4 ranges of 2)
                    }
                    multiply_block(n, k, a, out, row, smaller(block_rows, m - row), column,
                                   columns, first_strip,
                                   smaller(strips, first_strip + strips_per_range), depth_start,
                                   depth, packed_b, own_packed_a, edge);
                }
            }
        }
    }
}

} // namespace dl::blocked_kernels::DL_KERNEL_NAMESPACE
