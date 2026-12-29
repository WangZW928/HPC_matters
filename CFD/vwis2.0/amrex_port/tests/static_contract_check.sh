#!/usr/bin/env bash
set -euo pipefail
shopt -s globstar nullglob
cd "$(dirname "${BASH_SOURCE[0]}")/.."

fail() {
    echo "static contract check: $*" >&2
    exit 1
}

# CTest executes the numerical contracts. Check their source-tree prerequisites
# here so this entry point also works before CMake configuration.
required=(
    CMakeLists.txt CMakePresets.json amrex_version.lock
    inputs/p1_smoke.in
    inputs/p1_multibox.in
    inputs/p1_contract.in
    inputs/p2_contract.in
    inputs/p2_boundary_face.in
    inputs/p3_cartesian_boundary.in
    inputs/p3_legacy_supported.in
    tests/inputs/reject/p3_legacy_rejected.in
    inputs/p4_periodic_projection.in
    inputs/p4_closed_neumann_projection.in
    inputs/p4_inflow_outflow_projection.in
    inputs/p5_periodic_advection_16.in
    inputs/p5_periodic_advection_32.in
    inputs/p5_boundary_multibox_advection.in
    inputs/p5_periodic_viscous_16.in
    inputs/p5_periodic_viscous_32.in
    inputs/p5_boundary_multibox_viscous.in
    inputs/p5_explicit_time.in
    inputs/p0_cartesian_benchmark.in
    tests/inputs/reject/p5_explicit_cfl_rejected.in
    inputs/p8_sampling_statistics.in
    inputs/p10_lid_cavity_sanity.in
    tests/inputs/reject/unknown_mode.in
    inputs/p5_analytic_orthogonal_projection.in
    tests/inputs/reject/p5_mapped_cartesian_rejected.in
    inputs/p5_c5_mapped_wall_boundary.in
    inputs/p5_c5_mapped_periodic_boundary.in
    inputs/p5_c52_mapped_inflow_outflow.in
    inputs/p5_c52_mapped_wall_modes.in
    tests/inputs/reject/p5_c52_mapped_legacy_rejected.in
    tests/inputs/reject/p5_c52_mapped_moving_normal_rejected.in
    tests/inputs/reject/p5_c52_nonorthogonal_rejected.in
    inputs/c8_mapped_channel_16.in
    inputs/c8_mapped_channel_32.in
    inputs/c8_mapped_channel_64.in
)
for file in "${required[@]}"; do
    [[ -f "$file" ]] || fail "missing $file"
done

# Keep the fixtures on the intended path even if their names stay the same.
check_setting() {
    local file=$1 key=$2 value=$3
    grep -Eq "^[[:space:]]*${key}[[:space:]]*=[[:space:]]*${value}[[:space:]]*(#.*)?$" "$file" ||
        fail "$file must set $key to $value"
}
check_setting inputs/p5_analytic_orthogonal_projection.in 'avwis\.coordinates' mapped
check_setting inputs/p5_analytic_orthogonal_projection.in 'avwis\.projection\.operator' orthogonal_mlmg
check_setting inputs/p5_c5_mapped_wall_boundary.in 'avwisbcs\.geometry' mapped_orthogonal
check_setting inputs/c8_mapped_channel_16.in 'avwis\.mode' benchmark_mapped_channel_reference

# Production code can declare friend access for tests. It cannot include their
# implementations or their access headers.
production=({src,cases,benchmarks,applications}/**/*.{H,h,hpp,c,cc,cpp,cu})
(("${#production[@]}" > 0)) || fail 'no production sources found'
test_headers='tests/[^">]+'
for header in tests/**/*.{H,h,hpp}; do
    basename=${header##*/}
    basename=${basename//./\\.}
    test_headers+="|$basename"
done
test_header="^[[:space:]]*#[[:space:]]*include[[:space:]]*[<\"]([^\">]*/)?($test_headers)[\">]"
if grep -nE "$test_header" "${production[@]}"; then
    fail 'production includes a test header'
else
    [[ $? == 1 ]] || fail 'could not scan production sources'
fi

# Keep the product-name migration guard on source, fixtures and build scripts.
legacy_name='Vwis'"AmrEx"'|vwis_amrex'"_"
if grep -nE "$legacy_name" "${production[@]}" inputs/*.in tests/inputs/reject/*.in CMakeLists.txt CMakePresets.json **/*.cmake; then
    fail 'stale legacy product or build identifier'
else
    [[ $? == 1 ]] || fail 'could not scan project names'
fi

echo 'static AMReX project and production/test boundary checks: PASS'
