#pragma once

#include <array>
#include <cassert>
#include <concepts>
#include <initializer_list>
#include <span>
#include <string>
#include <vector>

#include "dl/core/types.hpp"

namespace dl {

/// Dense, row-major, N-dimensional array of Scalars.
///
/// Deliberately simple for now: owns its storage, no views, no broadcasting.
/// A default-constructed Tensor is empty (size 0); Tensor({}) is a rank-0 scalar.
class Tensor {
public:
    using Shape = std::vector<Index>;

    Tensor() = default;
    explicit Tensor(Shape shape, Scalar fill = Scalar{0});
    Tensor(Shape shape, std::vector<Scalar> data);

    static Tensor zeros(Shape shape);
    static Tensor ones(Shape shape);

    [[nodiscard]] const Shape& shape() const noexcept { return shape_; }
    [[nodiscard]] Index rank() const noexcept { return shape_.size(); }
    [[nodiscard]] Index size() const noexcept { return data_.size(); }
    [[nodiscard]] Index dim(Index axis) const;

    [[nodiscard]] std::span<Scalar> data() noexcept { return data_; }
    [[nodiscard]] std::span<const Scalar> data() const noexcept { return data_; }

    /// Flat (row-major) element access.
    Scalar& operator[](Index flat) { return data_[flat]; }
    const Scalar& operator[](Index flat) const { return data_[flat]; }

    /// Multi-index access, e.g. t(row, col). Checked by assert in debug builds only.
    template <std::integral... IndexTypes>
    Scalar& operator()(IndexTypes... indices) {
        return data_[offset(make_indices(indices...))];
    }
    template <std::integral... IndexTypes>
    const Scalar& operator()(IndexTypes... indices) const {
        return data_[offset(make_indices(indices...))];
    }

    /// Multi-index access that always checks bounds and throws std::out_of_range.
    Scalar& at(std::initializer_list<Index> indices);
    [[nodiscard]] const Scalar& at(std::initializer_list<Index> indices) const;

    /// Same data, new shape. Throws std::invalid_argument if the element count differs.
    [[nodiscard]] Tensor reshape(Shape new_shape) const;

    // Elementwise operations; shapes must match exactly (throws std::invalid_argument).
    Tensor& operator+=(const Tensor& other);
    Tensor& operator-=(const Tensor& other);
    Tensor& operator*=(const Tensor& other); ///< Hadamard (elementwise) product.
    Tensor& operator*=(Scalar factor);

    friend bool operator==(const Tensor&, const Tensor&) = default;

private:
    template <std::integral... IndexTypes>
    static std::array<Index, sizeof...(IndexTypes)> make_indices(IndexTypes... indices) {
        return {static_cast<Index>(indices)...};
    }

    [[nodiscard]] Index offset(std::span<const Index> indices) const {
        assert(indices.size() == shape_.size() && "wrong number of indices");
        Index flat_offset = 0;
        for (Index i = 0; i < indices.size(); ++i) {
            assert(indices[i] < shape_[i] && "index out of range");
            flat_offset = flat_offset * shape_[i] + indices[i];
        }
        return flat_offset;
    }

    [[nodiscard]] Index checked_offset(std::span<const Index> indices) const;

    Shape shape_;
    std::vector<Scalar> data_;
};

Tensor operator+(Tensor lhs, const Tensor& rhs);
Tensor operator-(Tensor lhs, const Tensor& rhs);
Tensor operator*(Tensor lhs, const Tensor& rhs); ///< Hadamard product.
Tensor operator*(Tensor lhs, Scalar factor);
Tensor operator*(Scalar factor, Tensor rhs);

/// Matrix product of two rank-2 tensors: (m x k) * (k x n) -> (m x n), computed by the backend
/// matmul_backend() names (matmul_backend.hpp): the fastest this computer has, unless chosen.
Tensor matmul(const Tensor& a, const Tensor& b);

/// Transpose of a rank-2 tensor.
Tensor transpose(const Tensor& m);

/// Number of elements a tensor of this shape holds.
Index element_count(const Tensor::Shape& shape);

std::string to_string(const Tensor::Shape& shape);
std::string to_string(const Tensor& t);

} // namespace dl
