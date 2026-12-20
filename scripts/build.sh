#!/usr/bin/env bash
# Install dependencies, configure, build and test one preset.
#   usage: scripts/build.sh [debug|release|asan] [--no-test]
set -euo pipefail

preset="${1:-debug}"
run_tests=1
[[ "${2:-}" == "--no-test" ]] && run_tests=0

case "$preset" in
    debug | asan) build_type=Debug ;;
    release) build_type=Release ;;
    *)
        echo "unknown preset '$preset' (expected debug, release or asan)" >&2
        exit 1
        ;;
esac

cd "$(dirname "$0")/.."

conan install . \
    --profile:all=conan/profiles/linux-gcc15 \
    --settings:host=build_type="$build_type" \
    --output-folder="build/conan/$preset" \
    --build=missing

cmake --preset "$preset"
cmake --build --preset "$preset"

if [[ $run_tests -eq 1 ]]; then
    ctest --preset "$preset"
fi
