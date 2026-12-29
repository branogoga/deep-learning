#!/usr/bin/env bash
# Downloads the AT&T Database of Faces (formerly the ORL Database of Faces, AT&T Laboratories
# Cambridge) into data/faces/, checked against a SHA-256: 40 people, 10 photos each, taken between
# 1992 and 1994 against a dark background, 92 x 112 pixels with 256 gray levels (binary PGM).
#
#     data/faces/s<person>/<photo>.pgm      (s1 ... s40, 1.pgm ... 10.pgm)
#
# The archive's own terms: "When using these images, please give credit to AT&T Laboratories
# Cambridge." Reference: F. Samaria and A. Harter, "Parameterisation of a stochastic model for
# human face identification", 2nd IEEE Workshop on Applications of Computer Vision, 1994.
#
# Usage: bash scripts/download_faces.sh   (from the repository root)
set -euo pipefail

url="https://www.cl.cam.ac.uk/research/dtg/attarchive/pub/data/att_faces.tar.Z"
checksum="2b618e78725964f26f0cb4a05503268af8f954aa5d27fb693f017ab3d40f1a4a"
directory="data/faces"
archive="data/att_faces.tar.Z"

if [[ -d "${directory}/s1" && -d "${directory}/s40" ]]; then
    echo "Already there: ${directory}"
    exit 0
fi

mkdir -p "${directory}"
if [[ ! -f "${archive}" ]]; then
    echo "Downloading ${url} (4 MB)"
    curl --fail --location --silent --show-error --output "${archive}.part" "${url}"
    mv "${archive}.part" "${archive}"
fi
echo "${checksum}  ${archive}" | sha256sum --check --quiet

echo "Extracting"
# A .tar.Z is compressed with the old Unix compress; gzip (tar -z) reads that format too.
tar -xzf "${archive}" -C "${directory}" --strip-components=1
rm "${archive}"
echo "  $(find "${directory}" -mindepth 1 -maxdepth 1 -type d | wc -l) people, $(find "${directory}" -name '*.pgm' | wc -l) photos"
