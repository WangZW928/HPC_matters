# Cartesian solver contracts, mapped test modes, and case audits.
include(cmake/TestHelpers.cmake)

avwis_add_test_executable(avwis_contracts
    SOURCES
        tests/contracts/ContractMain.cpp
        tests/contracts/AVWiSContractChecks.cpp
        tests/contracts/AVWiSP8ContractChecks.cpp
        tests/contracts/AVWiSC2ContractChecks.cpp
        tests/contracts/AVWiSC5ContractChecks.cpp
        tests/contracts/AVWiSC7ContractChecks.cpp
        tests/contracts/AVWiSC3ContractChecks.cpp
        tests/contracts/AVWiSC3TemporalChecks.cpp
        tests/contracts/AVWiSPressureReference.cpp
        tests/contracts/AVWiSFaceAuthorityChecks.cpp
        tests/contracts/AVWiSPressureIncrementChecks.cpp
        tests/contracts/AVWiSImplicitProjectionChecks.cpp
    LIBRARIES avwis_driver)
target_compile_definitions(avwis_contracts PRIVATE
    AVWIS_LOCKED_VERSION="${AVWIS_EXPECTED_VERSION}"
    AVWIS_LOCKED_GIT_SHA="${AVWIS_LOCKED_GIT_SHA}")

avwis_add_python_test(avwis_nonlinear_taylor_green_comparator_contract test_nonlinear_taylor_green_audit.py)
if (NOT AMReX_MPI AND NOT AMReX_CUDA)
    avwis_add_python_test(avwis_nonlinear_taylor_green_audit nonlinear_taylor_green_audit.py
        --exe $<TARGET_FILE:avwis>
        --input ${CMAKE_CURRENT_SOURCE_DIR}/inputs/nonlinear_taylor_green.in
        --work ${CMAKE_CURRENT_BINARY_DIR}/nonlinear_taylor_green)
    set_tests_properties(avwis_nonlinear_taylor_green_audit PROPERTIES TIMEOUT 600)
endif()
if (avwis_numpy_import_result STREQUAL "0" AND NOT AMReX_MPI AND NOT AMReX_CUDA)
    avwis_add_python_test(avwis_m2_startup_pressure_audit m2_startup_pressure_audit.py
        --exe $<TARGET_FILE:avwis_contracts>
        --input ${CMAKE_CURRENT_SOURCE_DIR}/inputs/m2_pressure_increment.in
        --work ${CMAKE_CURRENT_BINARY_DIR}/m2_startup_pressure)
    set_tests_properties(avwis_m2_startup_pressure_audit PROPERTIES TIMEOUT 600)
endif()
if (avwis_numpy_import_result STREQUAL "0")
    avwis_add_python_test(avwis_m2_pressure_increment pressure_increment_audit.py
        --exe $<TARGET_FILE:avwis_contracts> --input ${CMAKE_CURRENT_SOURCE_DIR}/inputs/m2_pressure_increment.in
        --work ${CMAKE_CURRENT_BINARY_DIR}/m2_pressure_increment)
    set_tests_properties(avwis_m2_pressure_increment PROPERTIES TIMEOUT 360)
    avwis_add_python_test(avwis_m2_pressure_increment_audit_contract test_pressure_increment_audit.py)
    avwis_add_python_test(avwis_mapped_pressure_wave_comparator_contract test_mapped_pressure_wave_audit.py)
endif()
if (avwis_numpy_import_result STREQUAL "0" AND NOT AMReX_MPI AND NOT AMReX_CUDA)
    avwis_add_python_test(avwis_p5_coupled_pressure_time coupled_pressure_time_audit.py
        --exe $<TARGET_FILE:avwis_contracts>
        --input ${CMAKE_CURRENT_SOURCE_DIR}/inputs/m2_pressure_increment.in
        --work ${CMAKE_CURRENT_BINARY_DIR}/p5_coupled_pressure_time)
    set_tests_properties(avwis_p5_coupled_pressure_time PROPERTIES TIMEOUT 360)
    avwis_add_python_test(avwis_m2_continuum test_m2_continuum.py)
    avwis_add_python_test(avwis_m2_spatial m2_spatial_audit.py
        --exe $<TARGET_FILE:avwis_contracts>
        --input ${CMAKE_CURRENT_SOURCE_DIR}/inputs/m2_pressure_increment.in
        --work ${CMAKE_CURRENT_BINARY_DIR}/m2_spatial)
    set_tests_properties(avwis_m2_spatial PROPERTIES TIMEOUT 360 ENVIRONMENT "OPENBLAS_NUM_THREADS=1")
    avwis_add_python_test(avwis_m2_spatial_stretched m2_spatial_audit.py
        --exe $<TARGET_FILE:avwis_contracts>
        --input ${CMAKE_CURRENT_SOURCE_DIR}/inputs/m2_pressure_increment.in
        --work ${CMAKE_CURRENT_BINARY_DIR}/m2_spatial_stretched --stretched)
    set_tests_properties(avwis_m2_spatial_stretched PROPERTIES TIMEOUT 360 ENVIRONMENT "OPENBLAS_NUM_THREADS=1")
    avwis_add_python_test(avwis_mapped_pressure_wave_audit mapped_pressure_wave_audit.py
        --exe $<TARGET_FILE:avwis>
        --input ${CMAKE_CURRENT_SOURCE_DIR}/inputs/mapped_pressure_wave.in
        --work ${CMAKE_CURRENT_BINARY_DIR}/mapped_pressure_wave --timeout 120)
    set_tests_properties(avwis_mapped_pressure_wave_audit PROPERTIES TIMEOUT 1200)
    avwis_add_python_test(avwis_stretched_pressure_wave stretched_wave_audit.py
        --exe $<TARGET_FILE:avwis>
        --input ${CMAKE_CURRENT_SOURCE_DIR}/inputs/stretched_pressure_wave.in
        --work ${CMAKE_CURRENT_BINARY_DIR}/stretched_pressure_wave)
    set_tests_properties(avwis_stretched_pressure_wave PROPERTIES TIMEOUT 600)
endif()
if (AMReX_CUDA)
    set(AVWIS_C7_BACKEND CUDA)
    # Keep the same real 32/64/128 refinement and 256-step long trajectory
    # on CUDA. Small MLMG solves require a larger wall-clock budget; this
    # changes neither numerical gates nor production solver work limits.
    set(AVWIS_C3_AUDIT_FLAGS --max-grid 16 --timeout 480)
else()
    set(AVWIS_C7_BACKEND CPU)
    set(AVWIS_C3_AUDIT_FLAGS)
endif()
avwis_add_python_test(avwis_p5_time_coefficient_contract p5_time_coefficient_contract.py
    --exe $<TARGET_FILE:avwis_contracts> --inputs ${CMAKE_CURRENT_SOURCE_DIR}/inputs
    --work ${CMAKE_CURRENT_BINARY_DIR}/p5_time_coefficient --backend ${AVWIS_C7_BACKEND})
set_tests_properties(avwis_p5_time_coefficient_contract PROPERTIES TIMEOUT 360)
avwis_add_python_test(avwis_c3_shear_regression c3_shear_regression.py
    --exe $<TARGET_FILE:avwis_contracts> --input ${CMAKE_CURRENT_SOURCE_DIR}/inputs/c3_shear_periodic.in
    --work ${CMAKE_CURRENT_BINARY_DIR}/c3_shear)
set_tests_properties(avwis_c3_shear_regression PROPERTIES TIMEOUT 600)
avwis_add_python_test(avwis_m2_consistent_reference_contract test_consistent_state_reference.py)
avwis_add_python_test(avwis_m2_consistent_reference consistent_state_reference.py
    --exe $<TARGET_FILE:avwis_contracts> --input ${CMAKE_CURRENT_SOURCE_DIR}/inputs/c3_temporal.in
    --work ${CMAKE_CURRENT_BINARY_DIR}/m2_consistent_reference)
set_tests_properties(avwis_m2_consistent_reference PROPERTIES TIMEOUT 360)
avwis_add_python_test(avwis_m2_face_authority face_authority_audit.py
    --exe $<TARGET_FILE:avwis_contracts> --backend ${AVWIS_C7_BACKEND}
    --input ${CMAKE_CURRENT_SOURCE_DIR}/inputs/m2_face_authority.in
    --work ${CMAKE_CURRENT_BINARY_DIR}/m2_face_authority)
avwis_add_python_test(avwis_m2_face_rollback face_authority_audit.py
    --exe $<TARGET_FILE:avwis_contracts> --backend ${AVWIS_C7_BACKEND} --rollback
    --input ${CMAKE_CURRENT_SOURCE_DIR}/inputs/m2_face_authority.in
    --work ${CMAKE_CURRENT_BINARY_DIR}/m2_face_rollback)
set_tests_properties(avwis_m2_face_authority avwis_m2_face_rollback PROPERTIES TIMEOUT 360)
avwis_add_python_test(avwis_c3_hydrostatic c3_hydrostatic.py
    --exe $<TARGET_FILE:avwis_contracts> --input ${CMAKE_CURRENT_SOURCE_DIR}/inputs/c3_temporal.in)
set_tests_properties(avwis_c3_hydrostatic PROPERTIES TIMEOUT 420)
avwis_add_python_test(avwis_c3_temporal_comparator_contract test_c3_temporal_audit.py)
avwis_add_python_test(avwis_c3_temporal_audit c3_temporal_audit.py
    --exe $<TARGET_FILE:avwis_contracts> --input ${CMAKE_CURRENT_SOURCE_DIR}/inputs/c3_temporal.in
    --work ${CMAKE_CURRENT_BINARY_DIR}/c3_temporal --backend ${AVWIS_C7_BACKEND}
    ${AVWIS_C3_AUDIT_FLAGS})
set_tests_properties(avwis_c3_temporal_audit PROPERTIES TIMEOUT 1800)
avwis_add_python_test(avwis_c7_comparator_contract test_c7_backend_compare.py)
avwis_add_python_test(avwis_c7_layout_comparison c7_backend_compare.py
    --exe $<TARGET_FILE:avwis_contracts> --backend ${AVWIS_C7_BACKEND}
    --inputs ${CMAKE_CURRENT_SOURCE_DIR}/inputs
    --work ${CMAKE_CURRENT_BINARY_DIR}/c7_layout)
set_tests_properties(avwis_c7_layout_comparison PROPERTIES TIMEOUT 180)
if (AMReX_MPI)
    find_package(MPI REQUIRED COMPONENTS C CXX)
    set(AVWIS_C7_MPI_FLAGS)
    foreach(flag IN LISTS MPIEXEC_PREFLAGS)
        list(APPEND AVWIS_C7_MPI_FLAGS "--mpi-preflag=${flag}")
    endforeach()
    foreach(flag IN LISTS MPIEXEC_POSTFLAGS)
        list(APPEND AVWIS_C7_MPI_FLAGS "--mpi-postflag=${flag}")
    endforeach()
    avwis_add_mpi_test(avwis_mpi_pressure_diagnostics avwis_contracts 2
        ${CMAKE_CURRENT_SOURCE_DIR}/inputs/p1_contract.in)
    set_tests_properties(avwis_mpi_pressure_diagnostics PROPERTIES
                         TIMEOUT 60 PROCESSORS 2 PASS_REGULAR_EXPRESSION "max[(][|]P[|][)]=2,")
    avwis_add_python_test(avwis_p5_time_coefficient_mpi_contract p5_time_coefficient_contract.py
        --exe $<TARGET_FILE:avwis_contracts> --inputs ${CMAKE_CURRENT_SOURCE_DIR}/inputs
        --work ${CMAKE_CURRENT_BINARY_DIR}/p5_time_coefficient_mpi
        --backend ${AVWIS_C7_BACKEND} --mpi-exec ${MPIEXEC_EXECUTABLE} --ranks 4
        --mpi-numproc-flag=${MPIEXEC_NUMPROC_FLAG} ${AVWIS_C7_MPI_FLAGS})
    set_tests_properties(avwis_p5_time_coefficient_mpi_contract PROPERTIES TIMEOUT 360 PROCESSORS 4)
    avwis_add_python_test(avwis_c7_mpi_comparison c7_backend_compare.py
        --exe $<TARGET_FILE:avwis_contracts> --backend ${AVWIS_C7_BACKEND}
        --inputs ${CMAKE_CURRENT_SOURCE_DIR}/inputs
        --work ${CMAKE_CURRENT_BINARY_DIR}/c7_mpi
        --mpi-exec ${MPIEXEC_EXECUTABLE}
        --mpi-numproc-flag=${MPIEXEC_NUMPROC_FLAG} ${AVWIS_C7_MPI_FLAGS})
    set_tests_properties(avwis_c7_mpi_comparison PROPERTIES TIMEOUT 300 PROCESSORS 4)
    avwis_add_python_test(avwis_c3_temporal_mpi_audit c3_temporal_audit.py
        --exe $<TARGET_FILE:avwis_contracts> --input ${CMAKE_CURRENT_SOURCE_DIR}/inputs/c3_temporal.in
        --work ${CMAKE_CURRENT_BINARY_DIR}/c3_temporal_mpi --backend ${AVWIS_C7_BACKEND}
        --mpi-exec ${MPIEXEC_EXECUTABLE} --ranks 4 --max-grid 16 --tile "4 4 2"
        --mpi-numproc-flag=${MPIEXEC_NUMPROC_FLAG} ${AVWIS_C7_MPI_FLAGS}
        --reference ${CMAKE_CURRENT_BINARY_DIR}/c3_temporal/audit.json --observe-peer)
    set_tests_properties(avwis_c3_temporal_mpi_audit PROPERTIES
                         TIMEOUT 600 PROCESSORS 4 DEPENDS avwis_c3_temporal_audit)
    if (NOT AMReX_CUDA)
        # The layout16 peer above owns just one box. Also exercise four active
        # ranks with the original 8-cell partition and strict field comparisons.
        avwis_add_python_test(avwis_c3_temporal_four_active c3_temporal_audit.py
            --exe $<TARGET_FILE:avwis_contracts> --input ${CMAKE_CURRENT_SOURCE_DIR}/inputs/c3_temporal.in
            --work ${CMAKE_CURRENT_BINARY_DIR}/c3_temporal_four_active --backend CPU
            --mpi-exec ${MPIEXEC_EXECUTABLE} --ranks 4 --max-grid 8
            --mpi-numproc-flag=${MPIEXEC_NUMPROC_FLAG} ${AVWIS_C7_MPI_FLAGS}
            --reference ${CMAKE_CURRENT_BINARY_DIR}/c3_temporal/audit.json --require-active-ranks)
        set_tests_properties(avwis_c3_temporal_four_active PROPERTIES
                             TIMEOUT 600 PROCESSORS 4 DEPENDS avwis_c3_temporal_audit)
    endif()
endif()
function(add_avwis_rejection_test test_name input_file expected_text)
    set(executable avwis)
    if (ARGC GREATER 3)
        set(executable "${ARGV3}")
    endif()
    add_test(NAME ${test_name}
             COMMAND ${CMAKE_COMMAND}
                -Dexe=$<TARGET_FILE:${executable}>
                -Dinput=${CMAKE_CURRENT_SOURCE_DIR}/tests/inputs/reject/${input_file}
                -Dexpected=${expected_text}
                -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/expect_failure.cmake)
endfunction()

add_avwis_rejection_test(avwis_p5_time_step_count_rejected p5_time_step_count_rejected.in
    "P5-004 coarse/fine step count is out of range" avwis_contracts)
add_avwis_rejection_test(avwis_negative_run_steps_rejected negative_run_steps.in
    "avwis.run_steps must be non-negative in solve mode")
add_avwis_rejection_test(avwis_c3_state_contract_rejected c3_reject_state_contract.in
    "M2 analytic_shear state_contract supports experimental_dual_state or face_authoritative")
add_avwis_rejection_test(avwis_c3_pressure_contract_rejected c3_reject_pressure_contract.in
    "time-converged physical pressure remain open")
add_avwis_rejection_test(avwis_c3_operator_rejected c3_reject_operator.in
    "analytic_shear requires mapped/deferred_nonorthogonal" avwis_contracts)
add_avwis_rejection_test(avwis_c3_epsilon_rejected c3_reject_epsilon.in
    "finite abs(epsilon) <= 0.25" avwis_contracts)
add_avwis_rejection_test(avwis_c3_boundary_rejected c3_reject_boundary.in
    "requires avwisbcs.enabled=0" avwis_contracts)
add_avwis_rejection_test(avwis_c3_integrator_rejected c3_reject_integrator.in
    "time_integrator supports explicit_euler or implicit_trapezoidal" avwis_contracts)
add_avwis_rejection_test(avwis_c3_stress_rejected c3_reject_stress.in
    "viscous_operator supports only component_laplacian" avwis_contracts)
add_avwis_rejection_test(avwis_c3_checkpoint_rejected c3_reject_checkpoint.in
    "analytic_shear checkpoint/restart provenance is not implemented")

add_test(NAME avwis_single_box COMMAND avwis ${CMAKE_CURRENT_SOURCE_DIR}/inputs/p1_smoke.in)
add_test(NAME avwis_multi_box COMMAND avwis ${CMAKE_CURRENT_SOURCE_DIR}/inputs/p1_multibox.in)
add_test(NAME avwis_base_runtime_contract
         COMMAND avwis_contracts ${CMAKE_CURRENT_SOURCE_DIR}/inputs/p1_contract.in)
add_test(NAME avwis_runtime_contract
         COMMAND avwis_contracts ${CMAKE_CURRENT_SOURCE_DIR}/inputs/p2_contract.in)
add_test(NAME avwis_boundary_face_contract
         COMMAND avwis_contracts ${CMAKE_CURRENT_SOURCE_DIR}/inputs/p2_boundary_face.in)
add_test(NAME avwis_p3_cartesian_boundary
         COMMAND avwis_contracts ${CMAKE_CURRENT_SOURCE_DIR}/inputs/p3_cartesian_boundary.in)
add_test(NAME avwis_p3_legacy_supported
         COMMAND avwis_contracts ${CMAKE_CURRENT_SOURCE_DIR}/inputs/p3_legacy_supported.in)
add_avwis_rejection_test(
    avwis_p3_legacy_rejected p3_legacy_rejected.in
    "unsupported legacy BC integer 8")
add_test(NAME avwis_p4_periodic_projection
         COMMAND avwis_contracts ${CMAKE_CURRENT_SOURCE_DIR}/inputs/p4_periodic_projection.in)
add_test(NAME avwis_p4_closed_neumann_projection
         COMMAND avwis_contracts ${CMAKE_CURRENT_SOURCE_DIR}/inputs/p4_closed_neumann_projection.in)
add_test(NAME avwis_p4_inflow_outflow_projection
         COMMAND avwis_contracts ${CMAKE_CURRENT_SOURCE_DIR}/inputs/p4_inflow_outflow_projection.in)
add_test(NAME avwis_p5_periodic_advection_coarse
         COMMAND avwis_contracts ${CMAKE_CURRENT_SOURCE_DIR}/inputs/p5_periodic_advection_16.in)
add_test(NAME avwis_p5_periodic_advection_fine
         COMMAND avwis_contracts ${CMAKE_CURRENT_SOURCE_DIR}/inputs/p5_periodic_advection_32.in)
add_test(NAME avwis_p5_boundary_multibox_advection
         COMMAND avwis_contracts ${CMAKE_CURRENT_SOURCE_DIR}/inputs/p5_boundary_multibox_advection.in)
add_test(NAME avwis_p5_periodic_viscous_coarse
         COMMAND avwis_contracts ${CMAKE_CURRENT_SOURCE_DIR}/inputs/p5_periodic_viscous_16.in)
add_test(NAME avwis_p5_periodic_viscous_fine
         COMMAND avwis_contracts ${CMAKE_CURRENT_SOURCE_DIR}/inputs/p5_periodic_viscous_32.in)
add_test(NAME avwis_p5_boundary_multibox_viscous
         COMMAND avwis_contracts ${CMAKE_CURRENT_SOURCE_DIR}/inputs/p5_boundary_multibox_viscous.in)
add_test(NAME avwis_p5_explicit_time
         COMMAND avwis_contracts ${CMAKE_CURRENT_SOURCE_DIR}/inputs/p5_explicit_time.in)
add_test(NAME avwis_p5_orthogonal_projection
         COMMAND avwis_contracts ${CMAKE_CURRENT_SOURCE_DIR}/inputs/p5_analytic_orthogonal_projection.in)
add_test(NAME avwis_p5_c23_mapped_rhs_time
         COMMAND ${CMAKE_COMMAND}
            -Dexe=$<TARGET_FILE:avwis_contracts>
            -Dinputs=${CMAKE_CURRENT_SOURCE_DIR}/inputs
            -Dwork=${CMAKE_CURRENT_BINARY_DIR}/c23_mapped_convergence
            -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/c23_mapped_convergence.cmake)
add_test(NAME avwis_p5_c5_mapped_wall_boundary
         COMMAND avwis_contracts ${CMAKE_CURRENT_SOURCE_DIR}/inputs/p5_c5_mapped_wall_boundary.in)
add_test(NAME avwis_p5_c5_mapped_periodic_boundary
         COMMAND avwis_contracts ${CMAKE_CURRENT_SOURCE_DIR}/inputs/p5_c5_mapped_periodic_boundary.in)
add_test(NAME avwis_p5_c52_mapped_inflow_outflow
         COMMAND avwis_contracts ${CMAKE_CURRENT_SOURCE_DIR}/inputs/p5_c52_mapped_inflow_outflow.in)
add_test(NAME avwis_p5_c52_mapped_wall_modes
         COMMAND avwis_contracts ${CMAKE_CURRENT_SOURCE_DIR}/inputs/p5_c52_mapped_wall_modes.in)
add_avwis_rejection_test(
    avwis_p5_c52_mapped_legacy_rejected p5_c52_mapped_legacy_rejected.in
    "mapped physical boundaries require named BCs")
add_avwis_rejection_test(
    avwis_p5_c52_mapped_moving_normal_rejected p5_c52_mapped_moving_normal_rejected.in
    "moving_wall_velocity must have zero normal component")
add_avwis_rejection_test(
    avwis_p5_c52_nonorthogonal_rejected p5_c52_nonorthogonal_rejected.in
    "unknown coordinate mapping type 'general_nonorthogonal'")
add_avwis_rejection_test(
    avwis_p5_mapped_cartesian_rejected p5_mapped_cartesian_rejected.in
    "mapped coordinates currently require identity or analytic_orthogonal mapping")
add_avwis_rejection_test(
    avwis_p5_explicit_cfl_rejected p5_explicit_cfl_rejected.in
    "explicit step rejected: advective CFL and diffusive number must each be <= 1" avwis_contracts)
# Checkpoint/restart and host-side sampling are deliberately CPU-only.
# Do not register unsupported cases in a CUDA CTest suite: an explicit
# runtime rejection remains the production contract, not a GPU test pass.
if (NOT AMReX_CUDA)
    add_test(NAME avwis_p8_restart_consistency
             COMMAND ${CMAKE_COMMAND}
                -Dexe=$<TARGET_FILE:avwis_contracts>
                -Dinput=${CMAKE_CURRENT_SOURCE_DIR}/inputs/p8_restart.in
                -Dwork=${CMAKE_CURRENT_BINARY_DIR}/p8_restart_consistency
                -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/p8_restart_consistency.cmake)
    add_test(NAME avwis_p6_mapped_restart_consistency
             COMMAND ${CMAKE_COMMAND}
                -Dexe=$<TARGET_FILE:avwis_contracts>
                -Dinput=${CMAKE_CURRENT_SOURCE_DIR}/inputs/p6_mapped_restart.in
                -Dwork=${CMAKE_CURRENT_BINARY_DIR}/p6_mapped_restart_consistency
                -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/p8_restart_consistency.cmake)
    add_test(NAME avwis_p6_mapped_provenance_rejected
             COMMAND ${CMAKE_COMMAND}
                -Dexe=$<TARGET_FILE:avwis>
                -Dinput=${CMAKE_CURRENT_SOURCE_DIR}/inputs/p6_mapped_checkpoint_write.in
                -Dmismatch_input=${CMAKE_CURRENT_SOURCE_DIR}/inputs/p6_mapped_checkpoint_mismatch.in
                -Dwork=${CMAKE_CURRENT_BINARY_DIR}/p6_mapped_provenance_rejection
                -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/c6_mapped_provenance_rejection.cmake)
    add_test(NAME avwis_p6_mapped_cross_layout_restart
             COMMAND ${CMAKE_COMMAND}
                -Dexe=$<TARGET_FILE:avwis>
                -Dproducer_input=${CMAKE_CURRENT_SOURCE_DIR}/inputs/p6_mapped_checkpoint_write.in
                -Dconsumer_input=${CMAKE_CURRENT_SOURCE_DIR}/inputs/p6_mapped_checkpoint_cross_layout.in
                -Dwork=${CMAKE_CURRENT_BINARY_DIR}/p6_mapped_cross_layout
                -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/c6_mapped_cross_layout.cmake)
    add_test(NAME avwis_p8_strict_rejection
             COMMAND ${CMAKE_COMMAND}
                -Dexe=$<TARGET_FILE:avwis>
                -Dinput=${CMAKE_CURRENT_SOURCE_DIR}/inputs/p8_checkpoint_write.in
                -Drestart_input=${CMAKE_CURRENT_SOURCE_DIR}/inputs/p8_checkpoint_restart.in
                -Dwork=${CMAKE_CURRENT_BINARY_DIR}/p8_strict_rejection
                -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/p8_strict_rejection.cmake)
    add_test(NAME avwis_p8_sampling_statistics
             COMMAND ${CMAKE_COMMAND}
                -Dexe=$<TARGET_FILE:avwis_contracts>
                -Dinput=${CMAKE_CURRENT_SOURCE_DIR}/inputs/p8_sampling_statistics.in
                -Dreport=${CMAKE_CURRENT_BINARY_DIR}/p8_sampling_statistics.json
                -Dplane=${CMAKE_CURRENT_BINARY_DIR}/p8_plane_x1.csv
                -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/p8_sampling_statistics.cmake)
endif()
add_test(NAME avwis_cartesian_benchmark
         COMMAND ${CMAKE_COMMAND}
            -Dexe=$<TARGET_FILE:avwis>
            -Dinput=${CMAKE_CURRENT_SOURCE_DIR}/inputs/p0_cartesian_benchmark.in
            -Dreport=${CMAKE_CURRENT_BINARY_DIR}/cartesian_benchmark.json
            -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/cartesian_benchmark.cmake)
add_test(NAME avwis_p10_001_taylor_green_mms
         COMMAND ${CMAKE_COMMAND}
            -Dexe=$<TARGET_FILE:avwis>
            -Dinputs=${CMAKE_CURRENT_SOURCE_DIR}/inputs
            -Dwork=${CMAKE_CURRENT_BINARY_DIR}/p10_taylor_green_mms
            -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/p10_taylor_green_convergence.cmake)
if (NOT AMReX_CUDA)
    add_test(NAME avwis_c8_g1_mapped_channel_reference
             COMMAND ${CMAKE_COMMAND}
                -Dexe=$<TARGET_FILE:avwis>
                -Dinputs=${CMAKE_CURRENT_SOURCE_DIR}/inputs
                -Dwork=${CMAKE_CURRENT_BINARY_DIR}/c8_g1_mapped_channel
                -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/c8_mapped_channel_convergence.cmake)
endif()
if (NOT AMReX_CUDA)
    add_test(NAME avwis_physical_channel
             COMMAND ${CMAKE_COMMAND}
                -Dexe=$<TARGET_FILE:avwis>
                -Dinput=${CMAKE_CURRENT_SOURCE_DIR}/inputs/physical_channel.in
                -Dreport=${CMAKE_CURRENT_BINARY_DIR}/physical_channel.json
                -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/physical_channel.cmake)
    add_test(NAME avwis_lid_driven_cavity_sanity
             COMMAND ${CMAKE_COMMAND}
                -Dexe=$<TARGET_FILE:avwis>
                -Dinput=${CMAKE_CURRENT_SOURCE_DIR}/inputs/p10_lid_cavity_sanity.in
                -Dwork=${CMAKE_CURRENT_BINARY_DIR}/lid_driven_cavity_sanity
                -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/lid_driven_cavity.cmake)
endif()
add_avwis_rejection_test(
    avwis_unknown_mode_rejected unknown_mode.in
    "unknown avwis.mode 'definitely_not_a_mode'")

avwis_add_test_executable(avwis_implicit_momentum_checks
    SOURCES tests/contracts/AVWiSImplicitMomentumChecks.cpp
    LIBRARIES avwis_implicit_momentum)
add_test(NAME avwis_implicit_momentum_contract COMMAND avwis_implicit_momentum_checks)

if (AMReX_MPI)
    avwis_add_mpi_test(avwis_implicit_momentum_contract_mpi avwis_implicit_momentum_checks 2)
    set_tests_properties(avwis_implicit_momentum_contract_mpi PROPERTIES PROCESSORS 2)
endif()

if (AMReX_CUDA)
    set(AVWIS_P6_IMPLICIT_BACKEND CUDA)
else()
    set(AVWIS_P6_IMPLICIT_BACKEND CPU)
endif()
avwis_add_python_test(avwis_p6_implicit_projection p6_implicit_projection_audit.py
    --exe $<TARGET_FILE:avwis_contracts>
    --input ${CMAKE_CURRENT_SOURCE_DIR}/inputs/p6_implicit_projection.in
    --work ${CMAKE_CURRENT_BINARY_DIR}/p6_implicit_projection
    --backend ${AVWIS_P6_IMPLICIT_BACKEND})
if (AMReX_MPI)
    set(AVWIS_P6_IMPLICIT_MPI_POSTFLAGS)
    foreach(flag IN LISTS MPIEXEC_POSTFLAGS)
        list(APPEND AVWIS_P6_IMPLICIT_MPI_POSTFLAGS "--mpi-postflag=${flag}")
    endforeach()
    avwis_add_python_test(avwis_p6_implicit_projection_mpi p6_implicit_projection_audit.py
        --exe $<TARGET_FILE:avwis_contracts>
        --input ${CMAKE_CURRENT_SOURCE_DIR}/inputs/p6_implicit_projection.in
        --work ${CMAKE_CURRENT_BINARY_DIR}/p6_implicit_projection_mpi
        --ranks 2 --backend ${AVWIS_P6_IMPLICIT_BACKEND} ${AVWIS_P6_IMPLICIT_MPI_POSTFLAGS}
        --launcher ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 2
        ${MPIEXEC_PREFLAGS})
    set_tests_properties(avwis_p6_implicit_projection_mpi PROPERTIES PROCESSORS 2)
endif()
