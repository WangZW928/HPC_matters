#!/usr/bin/env bash
set -euo pipefail

usage() {
    cat <<'EOF'
Usage: build_cpu.sh [--build-root DIR] [--amrex-dir DIR] [--jobs N] [--no-tests] [--warnings]

Build and install AVWiS with serial CPU AMReX. With no installed package
specified, fetch and verify the AMReX tag and commit in amrex_version.lock.

  --build-root DIR  Build under DIR (default: amrex_port/build/cpu-bootstrap)
  --amrex-dir DIR   Use an existing directory containing AMReXConfig.cmake
                    (default: use AMReX_DIR if set, otherwise build AMReX)
  --jobs N         Maximum concurrent build jobs (default: 2)
  --no-tests       Build only production targets
  --warnings       Enable compiler warnings for AVWiS production targets

The application build is in DIR/avwis and the installation is in DIR/install.
EOF
}

fail() {
    printf 'build_cpu.sh: %s\n' "$*" >&2
    exit 1
}

source_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
build_root="$source_dir/build/cpu-bootstrap"
amrex_dir=${AMReX_DIR:-}
jobs=2
build_testing=ON
warnings=OFF
while (( $# )); do
    case "$1" in
        --build-root|--amrex-dir|--jobs)
            (( $# > 1 )) && [[ -n "$2" && "$2" != --* ]] || fail "$1 requires a value"
            case "$1" in
                --build-root) build_root=$2 ;;
                --amrex-dir) amrex_dir=$2 ;;
                --jobs) jobs=$2 ;;
            esac
            shift 2
            ;;
        --no-tests) build_testing=OFF; shift ;;
        --warnings) warnings=ON; shift ;;
        -h|--help) usage; exit 0 ;;
        *) fail "unknown argument '$1' (see --help)" ;;
    esac
done
[[ "$jobs" =~ ^[1-9][0-9]*$ ]] || fail "--jobs must be a positive integer"
command -v cmake >/dev/null || fail "CMake is required"
command -v flock >/dev/null || fail "flock is required to serialize builds"

mkdir -p -- "$build_root"
build_root=$(cd -- "$build_root" && pwd -P)
exec 9>"$build_root/.build-cpu.lock"
flock -n 9 || fail "another CPU build is using '$build_root'"

if [[ -n "$amrex_dir" ]]; then
    [[ -f "$amrex_dir/AMReXConfig.cmake" ]] || fail "no AMReXConfig.cmake in '$amrex_dir'"
    amrex_dir=$(cd -- "$amrex_dir" && pwd -P)
else
    command -v git >/dev/null || fail "Git is required to fetch and verify AMReX"
    lock_file="$source_dir/amrex_version.lock"
    amrex_tag=$(sed -n 's/^AMReX_VERSION=//p' "$lock_file")
    amrex_sha=$(sed -n 's/^AMReX_GIT_SHA=//p' "$lock_file")
    [[ "$amrex_tag" =~ ^[0-9]+\.[0-9]+(\.[0-9]+)?$ && "$amrex_sha" =~ ^[0-9a-f]{40}$ ]] ||
        fail "invalid AMReX version or commit in '$lock_file'"

    amrex_root="$build_root/amrex-$amrex_tag-$amrex_sha"
    amrex_source="$amrex_root/source"
    amrex_build="$amrex_root/build"
    amrex_prefix="$amrex_root/install"
    mkdir -p -- "$amrex_root"

    if [[ ! -e "$amrex_source" && ! -L "$amrex_source" ]]; then
        staging_dir=$(mktemp -d "$amrex_root/.fetch.XXXXXXXX")
        trap 'rm -rf -- "$staging_dir"' EXIT
        git init -q "$staging_dir/source"
        git -C "$staging_dir/source" remote add origin https://github.com/AMReX-Codes/amrex.git
        git -C "$staging_dir/source" fetch --depth=1 --no-tags origin \
            "refs/tags/$amrex_tag:refs/tags/$amrex_tag"
        fetched_sha=$(git -C "$staging_dir/source" rev-parse --verify "refs/tags/$amrex_tag^{commit}")
        [[ "$fetched_sha" == "$amrex_sha" ]] ||
            fail "AMReX tag $amrex_tag resolves to $fetched_sha, expected $amrex_sha"
        git -C "$staging_dir/source" checkout --detach "$amrex_sha"
        mv -- "$staging_dir/source" "$amrex_source"
    fi

    [[ ! -L "$amrex_source" ]] || fail "expected an AMReX checkout at '$amrex_source'"
    checkout_root=$(git -C "$amrex_source" rev-parse --show-toplevel) ||
        fail "'$amrex_source' is not an AMReX checkout"
    [[ "$checkout_root" == "$amrex_source" ]] || fail "expected an AMReX checkout at '$amrex_source'"
    checkout_sha=$(git -C "$amrex_source" rev-parse --verify HEAD) ||
        fail "AMReX checkout has no HEAD commit at '$amrex_source'"
    tagged_sha=$(git -C "$amrex_source" rev-parse --verify "refs/tags/$amrex_tag^{commit}") ||
        fail "AMReX checkout is missing tag $amrex_tag at '$amrex_source'"
    [[ "$checkout_sha" == "$amrex_sha" && "$tagged_sha" == "$amrex_sha" ]] ||
        fail "AMReX checkout and tag must both match $amrex_sha at '$amrex_source'"
    checkout_changes=$(git --no-optional-locks -C "$amrex_source" status --porcelain --untracked-files=all)
    [[ -z "$checkout_changes" ]] || fail "AMReX checkout has local changes at '$amrex_source'"

    cmake -S "$amrex_source" -B "$amrex_build" \
        -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$amrex_prefix" -DCMAKE_INSTALL_LIBDIR=lib \
        -DAMReX_SPACEDIM=3 -DAMReX_PRECISION=DOUBLE -DAMReX_LINEAR_SOLVERS=ON \
        -DAMReX_MPI=OFF -DAMReX_GPU_BACKEND=NONE -DAMReX_OMP=OFF -DAMReX_FORTRAN=OFF \
        -DAMReX_AMRLEVEL=OFF -DAMReX_PARTICLES=OFF -DAMReX_EB=OFF \
        -DAMReX_LINEAR_SOLVERS_INCFLO=OFF -DAMReX_LINEAR_SOLVERS_EM=OFF \
        -DAMReX_BUILD_SHARED_LIBS=OFF -DAMReX_INSTALL=ON -DAMReX_ENABLE_TESTS=OFF
    cmake --build "$amrex_build" --config Release --parallel "$jobs"
    cmake --install "$amrex_build" --config Release
    amrex_dir="$amrex_prefix/lib/cmake/AMReX"
    [[ -f "$amrex_dir/AMReXConfig.cmake" ]] || fail "AMReX installation is missing AMReXConfig.cmake"
fi

avwis_build="$build_root/avwis"
avwis_prefix="$build_root/install"
cmake -S "$source_dir" -B "$avwis_build" \
    -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$avwis_prefix" \
    -DAMReX_DIR="$amrex_dir" -DAVWIS_EXPECTED_BACKEND=cpu -DAVWIS_ALLOW_VERSION_MISMATCH=OFF \
    -DBUILD_TESTING="$build_testing" -DAVWIS_ENABLE_WARNINGS="$warnings"
cmake --build "$avwis_build" --config Release --parallel "$jobs"
cmake --install "$avwis_build" --config Release
printf '\nAVWiS build: %s\nAVWiS installation: %s\n' "$avwis_build" "$avwis_prefix"
