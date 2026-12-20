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
    template <std::integral... Idx>
    Scalar& operator()(Idx... idx) {
        return data_[offset(make_index(idx...))];
    }
    template <std::integral... Idx>
    const Scalar& operator()(Idx... idx) const {
        return data_[offset(make_index(idx...))];
    }

    /// Multi-index access that always checks bounds and throws std::out_of_range.
    Scalar& at(std::initializer_list<Index> idx);
    [[nodiscard]] const Scalar& at(std::initializer_list<Index> idx) const;

    /// Same data, new shape. Throws std::invalid_argument if the element count differs.
    [[nodiscard]] Tensor reshape(Shape new_shape) const;

    // Elementwise operations; shapes must match exactly (throws std::invalid_argument).
    Tensor& operator+=(const Tensor& other);
    Tensor& operator-=(const Tensor& other);
    Tensor& operator*=(const Tensor& other); ///< Hadamard (elementwise) product.
    Tensor& operator*=(Scalar s);

    friend bool operator==(const Tensor&, const Tensor&) = default;

private:
    template <std::integral... Idx>
    static std::array<Index, sizeof...(Idx)> make_index(Idx... idx) {
        return {static_cast<Index>(idx)...};
    }

    [[nodiscard]] Index offset(std::span<const Index> idx) const {
        assert(idx.size() == shape_.size() && "wrong number of indices");
        Index off = 0;
        for (Index i = 0; i < idx.size(); ++i) {
            assert(idx[i] < shape_[i] && "index out of range");
            off = off * shape_[i] + idx[i];
        }
        return off;
    }

    [[nodiscard]] Index checked_offset(std::span<const Index> idx) const;

    Shape shape_;
    std::vector<Scalar> data_;
};

Tensor operator+(Tensor lhs, const Tensor& rhs);
Tensor operator-(Tensor lhs, const Tensor& rhs);
Tensor operator*(Tensor lhs, const Tensor& rhs); ///< Hadamard product.
Tensor operator*(Tensor lhs, Scalar s);
Tensor operator*(Scalar s, Tensor rhs);

/// Matrix product of two rank-2 tensors: (m x k) * (k x n) -> (m x n).
Tensor matmul(const Tensor& a, const Tensor& b);

/// Transpose of a rank-2 tensor.
Tensor transpose(const Tensor& m);

/// Number of elements a tensor of this shape holds.
Index element_count(const Tensor::Shape& shape);

std::string to_string(const Tensor::Shape& shape);
std::string to_string(const Tensor& t);

} // namespace dl
