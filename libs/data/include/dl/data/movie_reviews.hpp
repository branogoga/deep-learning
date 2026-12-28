#pragma once

#include <filesystem>
#include <string>
#include <string_view>
#include <vector>

#include "dl/core/types.hpp"
#include "dl/tensor/tensor.hpp"

namespace dl::data {

/// IMDB movie reviews (Maas et al., 2011) as written by scripts/download_imdb.sh: one review per
/// line, "label <tab> rating <tab> id <tab> text", label "pos" (rating 7 to 10) or "neg" (1 to 4).
struct MovieReviews {
    std::vector<std::string> texts;
    std::vector<int> ratings; ///< 1 to 10 stars
    std::vector<Index> ids;
    Tensor targets; ///< [reviews, 1]: 1 for positive, 0 for negative

    [[nodiscard]] Index size() const noexcept { return texts.size(); }
};

/// Parses the lines of such a file. Throws std::invalid_argument naming the line for a line
/// without four fields, an unknown label or a rating that isn't a number from 1 to 10.
[[nodiscard]] MovieReviews parse_movie_reviews(std::string_view content);

/// Reads data/imdb/train.tsv or test.tsv. Throws std::runtime_error if the file can't be read.
[[nodiscard]] MovieReviews read_movie_reviews(const std::filesystem::path& path);

/// `count` reviews spread evenly over the file (review i * size / count for i = 0, 1, ...), so a
/// smaller set keeps the balance of a sorted file (all negative reviews, then all positive
/// ones). Returns all of them if count is 0 or at least size().
[[nodiscard]] MovieReviews every_nth_review(const MovieReviews& reviews, Index count);

} // namespace dl::data
