#!/usr/bin/env bash
# The CI cache key includes this recipe and the selected source commit.
set -euo pipefail
src=${1:?AMReX source directory}
for backend in serial mpi; do
    mpi=OFF
    if [[ "$backend" == mpi ]]; then mpi=ON; fi
    dest="build/deps-$backend"
    cmake -S "$src" -B "$dest" -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_CXX_FLAGS_RELEASE='-O1 -DNDEBUG' -DCMAKE_INSTALL_PREFIX="$PWD/build/prefix/$backend" \
        -DAMReX_SPACEDIM=3 -DAMReX_PRECISION=DOUBLE -DAMReX_MPI="$mpi" -DAMReX_OMP=OFF \
        -DAMReX_PARTICLES=OFF -DAMReX_AMRLEVEL=OFF -DAMReX_LINEAR_SOLVERS=OFF
    cmake --build "$dest" --parallel 4 --target install
done
