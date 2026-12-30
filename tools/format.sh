#!/usr/bin/env bash
# CI and local checks share the same versions, rules and source lists.
set -euo pipefail
cd "$(dirname "$0")/.."

case "$*" in
    ""|--check) options=(--dry-run --Werror) ;;
    --fix) options=(-i) ;;
    "--tidy "*)
        if [[ $# != 2 || ! -f $2/compile_commands.json ]]; then
            echo "expected a CPU build with compile_commands.json" >&2
            exit 2
        fi ;;
    *) echo "usage: bash tools/format.sh [--check|--fix|--tidy BUILD_DIR]" >&2; exit 2 ;;
esac

bin=build/format/bin
if [[ ! -x $bin/python ]]; then
    python3 -m venv build/format
fi

if [[ ${1:-} == --tidy ]]; then
    "$bin/python" -m pip install --quiet --disable-pip-version-check clang-tidy==23.1.8
    export PATH="$PWD/$bin:$PATH"
    clang-tidy --verify-config
    exec run-clang-tidy.py -quiet -j 2 -p "$2" -warnings-as-errors='google-build-using-namespace,readability-*'
fi

"$bin/python" -m pip install --quiet --disable-pip-version-check clang-format==23.1.1
# Only edit regular files tracked by Git. Keep spaces and newlines in paths.
git ls-files -z -- '*.cpp' '*.cc' '*.cxx' '*.H' '*.h' '*.hh' '*.hpp' '*.hxx' '*.cu' '*.cuh' |
    while IFS= read -r -d '' file; do
        if [[ -f $file && ! -L $file ]]; then
            printf './%s\0' "$file"
        fi
    done |
    xargs -0 -r "$bin/clang-format" --style=file "${options[@]}" --
