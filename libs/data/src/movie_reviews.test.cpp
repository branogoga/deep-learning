#include "dl/data/movie_reviews.hpp"

#include <format>
#include <stdexcept>
#include <string>

#include <gtest/gtest.h>

namespace dl::data {
namespace {

TEST(MovieReviews, ParsesLabelRatingIdAndText) {
    const MovieReviews reviews =
        parse_movie_reviews("neg\t3\t17\tDull.<br /><br />Two hours I won't get back.\n"
                            "pos\t10\t4\tA masterpiece, with a tab-free text.\r\n"
                            "\n");
    ASSERT_EQ(reviews.size(), 2U);
    EXPECT_EQ(reviews.texts[0], "Dull.<br /><br />Two hours I won't get back.");
    EXPECT_EQ(reviews.texts[1], "A masterpiece, with a tab-free text.");
    EXPECT_EQ(reviews.ratings, (std::vector<int>{3, 10}));
    EXPECT_EQ(reviews.ids, (std::vector<Index>{17, 4}));
    EXPECT_EQ(reviews.targets, Tensor({2, 1}, {0, 1}));
}

TEST(MovieReviews, RejectsBadLinesNamingThem) {
    EXPECT_THROW((void)parse_movie_reviews("pos\t8\t1\tfine\nmeh\t5\t2\ttext\n"),
                 std::invalid_argument);
    EXPECT_THROW((void)parse_movie_reviews("pos\t11\t1\ttext\n"), std::invalid_argument);
    EXPECT_THROW((void)parse_movie_reviews("pos\tten\t1\ttext\n"), std::invalid_argument);
    EXPECT_THROW((void)parse_movie_reviews("pos\t8\ttext only\n"), std::invalid_argument);
    try {
        (void)parse_movie_reviews("pos\t8\t1\tfine\nmeh\t5\t2\ttext\n");
    } catch (const std::invalid_argument& error) {
        EXPECT_NE(std::string{error.what()}.find("line 2"), std::string::npos);
    }
}

TEST(MovieReviews, EveryNthKeepsTheBalanceOfASortedFile) {
    std::string content;
    for (int i = 0; i < 10; ++i) {
        content +=
            std::format("{}\t{}\t{}\treview {}\n", i < 5 ? "neg" : "pos", i < 5 ? 2 : 9, i, i);
    }
    const MovieReviews all = parse_movie_reviews(content);
    const MovieReviews four = every_nth_review(all, 4); // i * 10 / 4: reviews 0, 2, 5, 7
    EXPECT_EQ(four.ids, (std::vector<Index>{0, 2, 5, 7}));
    EXPECT_EQ(four.targets, Tensor({4, 1}, {0, 0, 1, 1})) << "two of each, like the file";
    EXPECT_EQ(every_nth_review(all, 0).size(), 10U);
    EXPECT_EQ(every_nth_review(all, 50).size(), 10U);
}

} // namespace
} // namespace dl::data
