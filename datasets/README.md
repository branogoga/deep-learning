# Data sets

Small real data sets, kept in the repository so every chapter runs right after cloning. The
files are exactly as published (`.gitattributes` keeps git from changing their line endings);
the checksums below let you confirm that. Larger data sets are downloaded by
`scripts/download_*.sh` into the git-ignored `data/` folder instead.

## Iris

`iris/iris.data`: 150 flowers, 50 of each of three species (*setosa*, *versicolor*,
*virginica*); sepal length, sepal width, petal length and petal width in centimeters, then the
species. Used in [chapter 2.3](../docs/part-2-classification/2.3-flowers-and-tumors.md).

- Source: R. A. Fisher, *The use of multiple measurements in taxonomic problems*, Annals of
  Eugenics 7 (1936); measurements by Edgar Anderson. File from the
  [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/53/iris),
  `https://archive.ics.uci.edu/ml/machine-learning-databases/iris/iris.data`.
- License: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
- SHA-256: `6f608b71a7317216319b4d27b4d9bc84e6abd734eda7872b71a458569e2656c0`
- Known errors, kept as published: lines 35 and 38 should read `4.9,3.1,1.5,0.2` and
  `4.9,3.6,1.4,0.1` (Fisher's table); as published both repeat line 10.

## Breast Cancer Wisconsin (Diagnostic)

`breast_cancer/wdbc.data`: 569 tumors (212 malignant, 357 benign). Each line has an ID, the
diagnosis (`M` or `B`) and 30 features of the cell nuclei in a fine needle aspirate image: 10
measurements, each as a mean, a standard error and a "worst" value. Used in
[chapter 2.3](../docs/part-2-classification/2.3-flowers-and-tumors.md).

- Source: W. H. Wolberg, W. N. Street and O. L. Mangasarian, University of Wisconsin (1995).
  File from the
  [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic),
  `https://archive.ics.uci.edu/ml/machine-learning-databases/breast-cancer-wisconsin/wdbc.data`.
- License: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
- SHA-256: `d606af411f3e5be8a317a5a8b652b425aaf0ff38ca683d5327ffff94c3695f4a`

To check both:

```sh
sha256sum datasets/iris/iris.data datasets/breast_cancer/wdbc.data
```
