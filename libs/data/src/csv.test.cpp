#include "dl/data/csv.hpp"

#include <filesystem>
#include <fstream>
#include <stdexcept>

#include <gtest/gtest.h>

namespace dl::data {
namespace {

TEST(NumericCsv, ParsesRowsIntoAMatrix) {
    const Tensor table = parse_numeric_csv("1,2.5,-3\n4, 5e2 ,6\r\n\n");
    ASSERT_EQ(table.shape(), (Tensor::Shape{2, 3}));
    EXPECT_FLOAT_EQ(table(Index{0}, Index{1}), 2.5F);
    EXPECT_FLOAT_EQ(table(Index{0}, Index{2}), -3.0F);
    EXPECT_FLOAT_EQ(table(Index{1}, Index{1}), 500.0F) << "spaces and exponents";
}

TEST(NumericCsv, LastLineNeedsNoNewline) {
    EXPECT_EQ(parse_numeric_csv("1,2\n3,4").shape(), (Tensor::Shape{2, 2}));
}

TEST(NumericCsv, RejectsBadInputNamingTheLine) {
    try {
        (void)parse_numeric_csv("1,2\n3,x\n");
        FAIL() << "expected an exception";
    } catch (const std::invalid_argument& error) {
        EXPECT_NE(std::string{error.what()}.find("line 2"), std::string::npos) << error.what();
    }
    EXPECT_THROW((void)parse_numeric_csv("1,2\n3\n"), std::invalid_argument); // ragged
    EXPECT_THROW((void)parse_numeric_csv("1,,2\n"), std::invalid_argument);   // empty value
    EXPECT_THROW((void)parse_numeric_csv("\n \n"), std::invalid_argument);    // no rows
}

TEST(NumericCsv, ReadsAFile) {
    const std::filesystem::path path =
        std::filesystem::path{testing::TempDir()} / "dl_numeric_csv_test.csv";
    std::ofstream(path) << "1,2\n3,4\n";
    const Tensor table = read_numeric_csv(path);
    EXPECT_FLOAT_EQ(table(Index{1}, Index{0}), 3.0F);
    std::filesystem::remove(path);
    EXPECT_THROW((void)read_numeric_csv(path), std::runtime_error);
}

} // namespace
} // namespace dl::data
