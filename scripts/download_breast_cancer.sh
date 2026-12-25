#!/usr/bin/env bash
# Downloads the Breast Cancer Wisconsin (Diagnostic) dataset (Wolberg, Street and Mangasarian,
# 1995; 569 tumors, 30 features each, CC BY 4.0) from the UCI Machine Learning Repository into
# data/breast_cancer/, checked against a SHA-256.
#
# Usage: bash scripts/download_breast_cancer.sh   (from the repository root)
set -euo pipefail

url="https://archive.ics.uci.edu/ml/machine-learning-databases/breast-cancer-wisconsin/wdbc.data"
checksum="d606af411f3e5be8a317a5a8b652b425aaf0ff38ca683d5327ffff94c3695f4a"
directory="data/breast_cancer"
file="${directory}/wdbc.data"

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
