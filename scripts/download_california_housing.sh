#!/usr/bin/env bash
# Downloads the California housing dataset (Pace and Barry, 1997; 20,640 districts of the 1990
# US census) into data/california_housing/. It is the same archive scikit-learn's
# fetch_california_housing downloads, checked against the same SHA-256.
#
# Usage: bash scripts/download_california_housing.sh   (from the repository root)
set -euo pipefail

url="https://ndownloader.figshare.com/files/5976036"
checksum="aaa5c9a6afe2225cc2aed2723682ae403280c4a3695a2ddda4ffb5d8215ea681"
directory="data/california_housing"
archive="${directory}/cal_housing.tgz"

if [[ -f "${directory}/cal_housing.data" ]]; then
    echo "Already there: ${directory}/cal_housing.data"
    exit 0
fi

mkdir -p "${directory}"
echo "Downloading ${url}"
curl --fail --location --silent --show-error --output "${archive}" "${url}"
echo "${checksum}  ${archive}" | sha256sum --check --quiet
# The archive holds CaliforniaHousing/cal_housing.data and cal_housing.domain.
tar --extract --gzip --file "${archive}" --directory "${directory}" --strip-components 1
rm "${archive}"
echo "Saved ${directory}/cal_housing.data"
