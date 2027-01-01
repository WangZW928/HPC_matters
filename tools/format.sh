#!/usr/bin/env bash
# Prefer installed tools from the same release series. Pin new installs for CI.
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

bin="$PWD/build/format/bin"
select_clang_tool() {
    local tool=$1 version=$2 candidate output series=${2%.*}
    for candidate in "$bin/$tool" "$(command -v "$tool" || true)"; do
        [[ -x $candidate ]] || continue
        output=$("$candidate" --version 2>&1) || continue
        [[ $output =~ version[[:space:]]+([0-9]+\.[0-9]+)\.[0-9]+([[:space:]-]|$) ]] || continue
        [[ ${BASH_REMATCH[1]} == "$series" ]] || continue
        export PATH="${candidate%/*}:$PATH"
        return
    done
    if [[ ! -x $bin/python ]]; then
        python3 -m venv build/format
    fi
    "$bin/python" -m pip install --quiet --disable-pip-version-check "$tool==$version"
    export PATH="$bin:$PATH"
}

if [[ ${1:-} == --tidy ]]; then
    select_clang_tool clang-tidy 23.1.8
    clang-tidy --verify-config
    flags=(-quiet -p "$2" -warnings-as-errors='google-build-using-namespace,readability-*')
    for runner in run-clang-tidy.py run-clang-tidy; do
        if command -v "$runner" >/dev/null; then
            exec "$runner" -j 2 "${flags[@]}"
        fi
    done
    # Some offline installations only provide the clang-tidy executable.
    python3 - "$2/compile_commands.json" <<'PY' | xargs -0 -r clang-tidy "${flags[@]}"
import json, pathlib, sys
for entry in json.loads(pathlib.Path(sys.argv[1]).read_text()):
    print(pathlib.Path(entry["directory"]) / entry["file"], end="\0")
PY
    exit
fi

select_clang_tool clang-format 23.1.1
# Only edit regular files tracked by Git. Keep spaces and newlines in paths.
git ls-files -z -- '*.cpp' '*.cc' '*.cxx' '*.H' '*.h' '*.hh' '*.hpp' '*.hxx' '*.cu' '*.cuh' |
    while IFS= read -r -d '' file; do
        if [[ -f $file && ! -L $file ]]; then
            printf './%s\0' "$file"
        fi
    done |
    xargs -0 -r clang-format --style=file "${options[@]}" --
