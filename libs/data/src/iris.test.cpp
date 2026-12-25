#include "dl/data/iris.hpp"

#include <stdexcept>
#include <vector>

#include <gtest/gtest.h>

namespace dl::data {
namespace {

// One flower of each species, as in iris.data.
const char* const kThreeFlowers = "5.1,3.5,1.4,0.2,Iris-setosa\n"
                                  "7.0,3.2,4.7,1.4,Iris-versicolor\n"
                                  "6.3,3.3,6.0,2.5,Iris-virginica\n";

TEST(Iris, ReadsMeasurementsAndSpecies) {
    const Iris iris = iris_from_rows(parse_csv(kThreeFlowers));
    ASSERT_EQ(iris.measurements.shape(), (Tensor::Shape{3, 4}));
    EXPECT_FLOAT_EQ(iris.measurements(1, 2), 4.7F); // petal length of the versicolor
    EXPECT_EQ(iris.species, (std::vector<IrisSpecies>{IrisSpecies::setosa, IrisSpecies::versicolor,
                                                      IrisSpecies::virginica}));
}

TEST(Iris, TasksChooseFlowersAndTargets) {
    const Iris iris = iris_from_rows(parse_csv(kThreeFlowers));

    std::vector<Index> rows;
    const Dataset setosa = iris_task_dataset(iris, IrisTask::setosa, &rows);
    EXPECT_EQ(setosa.targets, Tensor({3, 1}, {1, 0, 0}));
    EXPECT_EQ(rows, (std::vector<Index>{0, 1, 2}));

    // Virginica against versicolor leaves the setosa out.
    const Dataset virginica = iris_task_dataset(iris, IrisTask::virginica, &rows);
    EXPECT_EQ(virginica.targets, Tensor({2, 1}, {0, 1}));
    EXPECT_EQ(rows, (std::vector<Index>{1, 2}));
    EXPECT_FLOAT_EQ(virginica.inputs(1, 3), 2.5F);

    EXPECT_EQ(iris_task_dataset(iris, IrisTask::versicolor).targets, Tensor({3, 1}, {0, 1, 0}));
}

TEST(Iris, RejectsBadRows) {
    EXPECT_THROW((void)iris_from_rows(parse_csv("5.1,3.5,1.4,0.2,Iris-rosa\n")),
                 std::invalid_argument);
    EXPECT_THROW((void)iris_from_rows(parse_csv("5.1,3.5,1.4,Iris-setosa\n")),
                 std::invalid_argument);
    EXPECT_THROW((void)parse_iris_task("rose"), std::invalid_argument);
    EXPECT_EQ(parse_iris_task(iris_task_name(IrisTask::versicolor)), IrisTask::versicolor);
}

} // namespace
} // namespace dl::data
