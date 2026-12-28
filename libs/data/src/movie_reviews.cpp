#include "dl/data/movie_reviews.hpp"

#include <charconv>
#include <format>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace dl::data {

MovieReviews parse_movie_reviews(std::string_view content) {
    MovieReviews reviews;
    std::vector<Scalar> targets;
    Index line_number = 0;
    while (!content.empty()) {
        const std::size_t end = content.find('\n');
        std::string_view line = content.substr(0, end);
        content = end == std::string_view::npos ? std::string_view{} : content.substr(end + 1);
        ++line_number;
        if (!line.empty() && line.back() == '\r') {
            line.remove_suffix(1);
        }
        if (line.empty()) {
            continue;
        }
        std::string_view fields[3];
        for (std::string_view& field : fields) {
            const std::size_t tab = line.find('\t');
            if (tab == std::string_view::npos) {
                throw std::invalid_argument(
                    std::format("movie reviews, line {}: expected label, rating, id and text "
                                "separated by tabs",
                                line_number));
            }
            field = line.substr(0, tab);
            line.remove_prefix(tab + 1);
        }
        if (fields[0] != "pos" && fields[0] != "neg") {
            throw std::invalid_argument(
                std::format("movie reviews, line {}: label must be pos or neg, got '{}'",
                            line_number, std::string{fields[0]}));
        }
        int rating = 0;
        const auto [rating_end, rating_error] =
            std::from_chars(fields[1].data(), fields[1].data() + fields[1].size(), rating);
        Index id = 0;
        const auto [id_end, id_error] =
            std::from_chars(fields[2].data(), fields[2].data() + fields[2].size(), id);
        if (rating_error != std::errc{} || rating_end != fields[1].data() + fields[1].size() ||
            rating < 1 || rating > 10 || id_error != std::errc{} ||
            id_end != fields[2].data() + fields[2].size()) {
            throw std::invalid_argument(
                std::format("movie reviews, line {}: rating must be 1 to 10 and id a number, "
                            "got '{}' and '{}'",
                            line_number, std::string{fields[1]}, std::string{fields[2]}));
        }
        reviews.texts.emplace_back(line);
        reviews.ratings.push_back(rating);
        reviews.ids.push_back(id);
        targets.push_back(fields[0] == "pos" ? Scalar{1} : Scalar{0});
    }
    const Index count = targets.size(); // before the move below
    reviews.targets = Tensor({count, 1}, std::move(targets));
    return reviews;
}

MovieReviews read_movie_reviews(const std::filesystem::path& path) {
    std::ifstream file(path, std::ios::binary);
    if (!file) {
        throw std::runtime_error(std::format("cannot open {}", path.string()));
    }
    std::ostringstream content;
    content << file.rdbuf();
    return parse_movie_reviews(content.str());
}

MovieReviews every_nth_review(const MovieReviews& reviews, Index count) {
    if (count == 0 || count >= reviews.size()) {
        return reviews;
    }
    MovieReviews result;
    std::vector<Scalar> targets;
    for (Index i = 0; i < count; ++i) {
        const Index review = i * reviews.size() / count;
        result.texts.push_back(reviews.texts[review]);
        result.ratings.push_back(reviews.ratings[review]);
        result.ids.push_back(reviews.ids[review]);
        targets.push_back(reviews.targets[review]);
    }
    result.targets = Tensor({count, 1}, std::move(targets)); // count is the parameter
    return result;
}

} // namespace dl::data
