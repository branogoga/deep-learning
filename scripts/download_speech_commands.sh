#!/usr/bin/env bash
# Downloads the test set of the Speech Commands data (Warden, 2018; version 0.02, CC BY 4.0) into
# data/speech_commands/, checked against a SHA-256: one-second recordings (16 kHz, 16-bit mono WAV)
# of ten words (yes, no, up, down, left, right, on, off, stop, go), about 400 of each from about
# 150 different speakers, plus "_unknown_" (other words) and "_silence_" (background noise).
#
#     data/speech_commands/<word>/<speaker>_nohash_<n>.wav
#
# This is the 112 MB test archive of the dataset; the full one (2.4 GB, 105,000 clips of 35 words)
# is the same kind of data and is only needed for the bigger models of later chapters.
# Cite: Pete Warden, "Speech Commands: A Dataset for Limited-Vocabulary Speech Recognition",
# arXiv:1804.03209, 2018.
#
# Usage: bash scripts/download_speech_commands.sh   (from the repository root)
set -euo pipefail

url="http://download.tensorflow.org/data/speech_commands_test_set_v0.02.tar.gz"
checksum="cc2a00c1147c2254e9be3fa0f779d8c17421dc349b86366567a8edfa9acd51df"
directory="data/speech_commands"
archive="${directory}/speech_commands_test_set_v0.02.tar.gz"

if [[ -d "${directory}/yes" && -d "${directory}/no" ]]; then
    echo "Already there: ${directory}"
    exit 0
fi

mkdir -p "${directory}"
if [[ ! -f "${archive}" ]]; then
    echo "Downloading ${url} (112 MB)"
    curl --fail --location --silent --show-error --output "${archive}.part" "${url}"
    mv "${archive}.part" "${archive}"
fi
echo "${checksum}  ${archive}" | sha256sum --check --quiet

echo "Extracting"
tar -xzf "${archive}" -C "${directory}"
rm "${archive}"
for word in "${directory}"/*/; do
    echo "  $(basename "${word}"): $(find "${word}" -name '*.wav' | wc -l) clips"
done
