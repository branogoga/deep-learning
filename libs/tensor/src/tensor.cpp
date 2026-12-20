#include "dl/tensor/tensor.hpp"

#include <format>
#include <functional>
#include <numeric>
#include <stdexcept>
#include <utility>

namespace dl {

namespace {

void require_same_shape(const Tensor& a, const Tensor& b, const char* operation) {
    if (a.shape() != b.shape()) {
        throw std::invalid_argument(std::format("{}: shape mismatch {} vs {}", operation,
                                                to_string(a.shape()), to_string(b.shape())));
    }
}

void require_rank(const Tensor& t, Index rank, const char* operation) {
    if (t.rank() != rank) {
        throw std::invalid_argument(std::format("{}: expected rank {}, got shape {}", operation,
                                                rank, to_string(t.shape())));
    }
}

template <typename Operation>
void apply_elementwise(Tensor& a, const Tensor& b, const char* name, Operation operation) {
    require_same_shape(a, b, name);
    auto lhs = a.data();
    auto rhs = b.data();
    for (Index i = 0; i < lhs.size(); ++i) {
        lhs[i] = operation(lhs[i], rhs[i]);
    }
}

} // namespace

Index element_count(const Tensor::Shape& shape) {
    return std::accumulate(shape.begin(), shape.end(), Index{1}, std::multiplies<>{});
}

Tensor::Tensor(Shape shape, Scalar fill)
    : shape_(std::move(shape)), data_(element_count(shape_), fill) {}

Tensor::Tensor(Shape shape, std::vector<Scalar> data)
    : shape_(std::move(shape)), data_(std::move(data)) {
    if (data_.size() != element_count(shape_)) {
        throw std::invalid_argument(std::format("Tensor: shape {} needs {} elements, got {}",
                                                to_string(shape_), element_count(shape_),
                                                data_.size()));
    }
}

Tensor Tensor::zeros(Shape shape) {
    return Tensor(std::move(shape), Scalar{0});
}

Tensor Tensor::ones(Shape shape) {
    return Tensor(std::move(shape), Scalar{1});
}

Index Tensor::dim(Index axis) const {
    if (axis >= rank()) {
        throw std::out_of_range(std::format("dim: axis {} out of range for rank {}", axis, rank()));
    }
    return shape_[axis];
}

Index Tensor::checked_offset(std::span<const Index> indices) const {
    if (indices.size() != rank()) {
        throw std::invalid_argument(
            std::format("at: {} indices given for rank {}", indices.size(), rank()));
    }
    for (Index i = 0; i < indices.size(); ++i) {
        if (indices[i] >= shape_[i]) {
            throw std::out_of_range(std::format("at: index {} out of range for axis {} of size {}",
                                                indices[i], i, shape_[i]));
        }
    }
    return offset(indices);
}

Scalar& Tensor::at(std::initializer_list<Index> indices) {
    return data_[checked_offset({indices.begin(), indices.end()})];
}

const Scalar& Tensor::at(std::initializer_list<Index> indices) const {
    return data_[checked_offset({indices.begin(), indices.end()})];
}

Tensor Tensor::reshape(Shape new_shape) const {
    if (element_count(new_shape) != size()) {
        throw std::invalid_argument(std::format("reshape: cannot reshape {} into {}",
                                                to_string(shape_), to_string(new_shape)));
    }
    return Tensor(std::move(new_shape), data_);
}

Tensor& Tensor::operator+=(const Tensor& other) {
    apply_elementwise(*this, other, "operator+=", std::plus<>{});
    return *this;
}

Tensor& Tensor::operator-=(const Tensor& other) {
    apply_elementwise(*this, other, "operator-=", std::minus<>{});
    return *this;
}

Tensor& Tensor::operator*=(const Tensor& other) {
    apply_elementwise(*this, other, "operator*=", std::multiplies<>{});
    return *this;
}

Tensor& Tensor::operator*=(Scalar factor) {
    for (auto& value : data_) {
        value *= factor;
    }
    return *this;
}

Tensor operator+(Tensor lhs, const Tensor& rhs) {
    return lhs += rhs;
}
Tensor operator-(Tensor lhs, const Tensor& rhs) {
    return lhs -= rhs;
}
Tensor operator*(Tensor lhs, const Tensor& rhs) {
    return lhs *= rhs;
}
Tensor operator*(Tensor lhs, Scalar s) {
    return lhs *= s;
}
Tensor operator*(Scalar s, Tensor rhs) {
    return rhs *= s;
}

Tensor matmul(const Tensor& a, const Tensor& b) {
    require_rank(a, 2, "matmul");
    require_rank(b, 2, "matmul");
    const Index m = a.dim(0);
    const Index k = a.dim(1);
    const Index n = b.dim(1);
    if (b.dim(0) != k) {
        throw std::invalid_argument(std::format("matmul: inner dimensions differ: {} * {}",
                                                to_string(a.shape()), to_string(b.shape())));
    }

    Tensor out = Tensor::zeros({m, n});
    // i-k-j loop order walks b and out row by row (cache friendly for row-major storage).
    for (Index i = 0; i < m; ++i) {
        for (Index p = 0; p < k; ++p) {
            const Scalar a_ip = a(i, p);
            for (Index j = 0; j < n; ++j) {
                out(i, j) += a_ip * b(p, j);
            }
        }
    }
    return out;
}

Tensor transpose(const Tensor& m) {
    require_rank(m, 2, "transpose");
    const Index rows = m.dim(0);
    const Index cols = m.dim(1);
    Tensor out = Tensor::zeros({cols, rows});
    for (Index i = 0; i < rows; ++i) {
        for (Index j = 0; j < cols; ++j) {
            out(j, i) = m(i, j);
        }
    }
    return out;
}

std::string to_string(const Tensor::Shape& shape) {
    std::string s = "[";
    for (Index i = 0; i < shape.size(); ++i) {
        if (i != 0) {
            s += ", ";
        }
        s += std::to_string(shape[i]);
    }
    return s + "]";
}

std::string to_string(const Tensor& t) {
    std::string s = std::format("Tensor(shape={}, data=[", to_string(t.shape()));
    const auto data = t.data();
    for (Index i = 0; i < data.size(); ++i) {
        if (i != 0) {
            s += ", ";
        }
        s += std::format("{}", data[i]);
    }
    return s + "])";
}

} // namespace dl
