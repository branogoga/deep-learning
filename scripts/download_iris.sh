#!/usr/bin/env bash
# Downloads Fisher's iris flowers (1936; 150 flowers of three species, four measurements each)
# from the UCI Machine Learning Repository into data/iris/, checked against a SHA-256.
#
# Usage: bash scripts/download_iris.sh   (from the repository root)
set -euo pipefail

url="https://archive.ics.uci.edu/ml/machine-learning-databases/iris/iris.data"
checksum="6f608b71a7317216319b4d27b4d9bc84e6abd734eda7872b71a458569e2656c0"
directory="data/iris"
file="${directory}/iris.data"

if [[ -f "${file}" ]]; then
    echo "Already there: ${file}"
    exit 0
fi

mkdir -p "${directory}"
echo "Downloading ${url}"
curl --fail --location --silent --show-error --output "${file}.part" "${url}"
echo "${checksum}  ${file}.part" | sha256sum --check --quiet
mv "${file}.part" "${file}"
echo "Saved ${file}"
