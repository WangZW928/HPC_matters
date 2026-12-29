#!/usr/bin/env bash
set -euo pipefail

case_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
exe=${AVWIS_EXE:-${AVWIS_BUILD:+$AVWIS_BUILD/avwis}}
if [[ -z "$exe" ]]; then
    exe=$(command -v avwis || true)
fi
if [[ ! -x "$exe" || -d "$exe" ]]; then
    echo "Set AVWIS_EXE or AVWIS_BUILD, or install avwis on PATH." >&2
    exit 1
fi
exe=$(cd -- "$(dirname -- "$exe")" && pwd -P)/$(basename -- "$exe")
root=${AVWIS_RUN_ROOT:-${TMPDIR:-/tmp}}
out=$(mktemp -d "$root/lid.XXXXXXXX")
printf 'Run directory: %s\n' "$out"
mkdir "$out/raw"
cp "$case_dir/inputs.in" "$out/"
(
    cd "$out/raw"
    printf '%q %q\n' "$exe" ../inputs.in > command.txt
    "$exe" ../inputs.in 2>&1 | tee solver.log
)
cp "$case_dir/plot_results.py" "$out/"
MPLBACKEND=Agg MPLCONFIGDIR="$out/mpl" python3 -B "$out/plot_results.py"
