#!/usr/bin/env bash
# Downloads the Large Movie Review Dataset (Maas et al., 2011; 50,000 IMDB reviews labeled
# positive or negative, 25,000 for training and 25,000 for test) into data/imdb/, checked
# against a SHA-256. The archive (84 MB) holds one text file per review; this script turns
# each half into a single tab-separated file, which loads in a fraction of the time:
#
#     data/imdb/train.tsv, data/imdb/test.tsv
#     label <tab> rating <tab> id <tab> text      (label: pos or neg; rating 1-10)
#
# A negative review has a rating of 4 or less, a positive one 7 or more. The 50,000 unlabeled
# reviews of the archive are skipped. Cite: Maas, Daly, Pham, Huang, Ng and Potts, "Learning
# Word Vectors for Sentiment Analysis", ACL 2011.
#
# Usage: bash scripts/download_imdb.sh   (from the repository root; takes a few minutes)
set -euo pipefail
export LC_ALL=C # byte-wise sorting and text handling, whatever the locale

url="https://ai.stanford.edu/~amaas/data/sentiment/aclImdb_v1.tar.gz"
checksum="c40f74a18d3b61f90feba1e17730e0d38e8b97c05fde7008942e91923d1658fe"
directory="data/imdb"
archive="${directory}/aclImdb_v1.tar.gz"

if [[ -f "${directory}/train.tsv" && -f "${directory}/test.tsv" ]]; then
    echo "Already there: ${directory}/train.tsv and test.tsv"
    exit 0
fi

mkdir -p "${directory}"
if [[ ! -f "${archive}" ]]; then
    echo "Downloading ${url} (84 MB)"
    curl --fail --location --silent --show-error --output "${archive}.part" "${url}"
    mv "${archive}.part" "${archive}"
fi
echo "${checksum}  ${archive}" | sha256sum --check --quiet

echo "Extracting the labeled reviews"
extracted="${directory}/extracted"
rm -rf "${extracted}"
mkdir -p "${extracted}"
tar --extract --gzip --file "${archive}" --directory "${extracted}" \
    --wildcards 'aclImdb/train/pos/*' 'aclImdb/train/neg/*' \
    'aclImdb/test/pos/*' 'aclImdb/test/neg/*'

for part in train test; do
    echo "Writing ${directory}/${part}.tsv"
    # Each review file is one line. Its name is <id>_<rating>.txt; its folder is the label.
    # Tabs inside a review (a few dozen) become spaces, so the text is always the 4th field.
    find "${extracted}/aclImdb/${part}/pos" "${extracted}/aclImdb/${part}/neg" -name '*.txt' |
        sort |
        xargs awk '
            FNR == 1 {
                count = split(FILENAME, path, "/")
                split(path[count], name, /[_.]/)
                label = path[count - 1]
            }
            {
                gsub(/\t/, " ")
                printf "%s\t%s\t%s\t%s\n", label, name[2], name[1], $0
            }' >"${directory}/${part}.tsv.part"
    mv "${directory}/${part}.tsv.part" "${directory}/${part}.tsv"
done
rm -rf "${extracted}" "${archive}"
wc -l "${directory}/train.tsv" "${directory}/test.tsv"
