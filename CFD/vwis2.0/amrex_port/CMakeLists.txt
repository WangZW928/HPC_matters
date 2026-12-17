cmake_minimum_required(VERSION 3.20)
# AMReX's MPI package exports both C and C++ MPI dependencies, so C must be
# enabled when consuming an AMReX install configured with AMReX_MPI=ON.
project(avwis_port LANGUAGES C CXX)

# Keep the build contract and runtime provenance sourced from one lock file.
# A different AMReX can change CMake targets, GPU defaults, and solver APIs;
# an override is allowed only for an explicitly labelled exploratory build.
set(AVWIS_VERSION_LOCK "${CMAKE_CURRENT_SOURCE_DIR}/amrex_version.lock")
file(STRINGS "${AVWIS_VERSION_LOCK}" AVWIS_LOCKED_VERSION_LINE
     REGEX "^AMReX_VERSION=")
file(STRINGS "${AVWIS_VERSION_LOCK}" AVWIS_LOCKED_GIT_SHA_LINE
     REGEX "^AMReX_GIT_SHA=")
if (NOT AVWIS_LOCKED_VERSION_LINE OR NOT AVWIS_LOCKED_GIT_SHA_LINE)
    message(FATAL_ERROR "amrex_version.lock must define AMReX_VERSION and AMReX_GIT_SHA")
endif()
string(REGEX REPLACE "^AMReX_VERSION=" "" AVWIS_LOCKED_VERSION
       "${AVWIS_LOCKED_VERSION_LINE}")
string(REGEX REPLACE "^AMReX_GIT_SHA=" "" AVWIS_LOCKED_GIT_SHA
       "${AVWIS_LOCKED_GIT_SHA_LINE}")
set(AVWIS_EXPECTED_VERSION "${AVWIS_LOCKED_VERSION}")
message(STATUS
    "AVWiS dependency lock: AMReX ${AVWIS_EXPECTED_VERSION} (${AVWIS_LOCKED_GIT_SHA})")
option(AVWIS_ALLOW_VERSION_MISMATCH
       "Permit an AMReX version other than AVWIS_EXPECTED_VERSION for exploratory builds" OFF)

find_package(AMReX CONFIG QUIET)
if (NOT AMReX_FOUND)
    message(FATAL_ERROR
        "AMReXConfig.cmake was not found. Set -DAMReX_DIR=/path/to/lib/cmake/AMReX or "
        "add its prefix to CMAKE_PREFIX_PATH. No fallback solver is built.")
endif()
if (DEFINED AMReX_VERSION AND NOT AMReX_VERSION VERSION_EQUAL AVWIS_EXPECTED_VERSION)
    if (AVWIS_ALLOW_VERSION_MISMATCH)
        message(WARNING "AMReX ${AMReX_VERSION} differs from locked ${AVWIS_EXPECTED_VERSION}; exploratory build only.")
    else()
        message(FATAL_ERROR "Found AMReX ${AMReX_VERSION}, but P0-P4 locks ${AVWIS_EXPECTED_VERSION}. Use the locked package or set AVWIS_ALLOW_VERSION_MISMATCH=ON for an unvalidated exploratory build.")
    endif()
elseif (NOT DEFINED AMReX_VERSION)
    message(WARNING "AMReX did not export AMReX_VERSION; record its revision before treating a build as evidence.")
endif()

# A CUDA AMReX package exports CUDA device annotations in its public headers.
# Compile this port's kernel-bearing translation units with nvcc, rather than
# letting a host C++ compiler mistake a GPU package for a CPU-only package.
if (AMReX_CUDA)
    enable_language(CUDA)
endif()

set(AVWIS_METRIC_SOURCES
    src/AVWiSCoordinateMapping.cpp
    src/AVWiSMetricData.cpp
    src/AVWiSMetricAdapter.cpp
    src/AVWiSMappedOperators.cpp
    src/AVWiSDeferredProjection.cpp)
add_library(avwis_metric STATIC ${AVWIS_METRIC_SOURCES})
target_include_directories(avwis_metric PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(avwis_metric PUBLIC AMReX::amrex)
target_compile_features(avwis_metric PUBLIC cxx_std_17)

set(AVWIS_PRODUCTION_SOURCES
    src/CartesianBoundaryConfig.cpp
    src/AVWiSSolver.cpp
    src/AVWiSBoundary.cpp
    src/AVWiSProjection.cpp
    src/AVWiSAdvection.cpp
    src/AVWiSViscosity.cpp
    src/AVWiSTime.cpp
    src/AVWiSCheckpoint.cpp
    src/AVWiSDiagnostics.cpp)
set(AVWIS_APPLICATION_SOURCES
    src/main.cpp
    src/RunMode.cpp)
set(AVWIS_TEST_MODE_SOURCES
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
    tests/contracts/AVWiSContractRunner.cpp)
set(AVWIS_CASE_SOURCES
    benchmarks/CartesianBenchmarkCase.cpp
    benchmarks/TaylorGreenMMSCase.cpp
    benchmarks/PhysicalChannelCase.cpp
    benchmarks/MappedChannelReferenceCase.cpp
    cases/MappedPressureWaveCase.cpp
    cases/NonlinearTaylorGreenCase.cpp
    cases/LidDrivenCavityCase.cpp)
set(AVWIS_SOURCES
    ${AVWIS_PRODUCTION_SOURCES}
    ${AVWIS_APPLICATION_SOURCES}
    ${AVWIS_CASE_SOURCES}
    # The public executable intentionally retains established contract modes.
    # Their implementations are isolated in tests/ and linked only for those
    # explicit modes; no manufactured/regression body lives under src/.
    ${AVWIS_TEST_MODE_SOURCES})
add_executable(avwis ${AVWIS_SOURCES})
target_include_directories(avwis PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${CMAKE_CURRENT_SOURCE_DIR}/benchmarks
    ${CMAKE_CURRENT_SOURCE_DIR}/cases
    ${CMAKE_CURRENT_SOURCE_DIR}/tests/contracts)
target_link_libraries(avwis PRIVATE avwis_metric AMReX::amrex)
target_compile_features(avwis PRIVATE cxx_std_17)
target_compile_definitions(avwis PRIVATE
    AVWIS_LOCKED_VERSION="${AVWIS_EXPECTED_VERSION}"
    AVWIS_LOCKED_GIT_SHA="${AVWIS_LOCKED_GIT_SHA}")
if (AMReX_CUDA)
    set_source_files_properties(${AVWIS_SOURCES} ${AVWIS_METRIC_SOURCES} PROPERTIES LANGUAGE CUDA)
    # AMReX 26.04 CUDA archives are built with relocatable device code; the
    # application must perform the final device link or registration symbols
    # from the AMReX archive remain unresolved.
    set_target_properties(avwis PROPERTIES
        CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON CUDA_RESOLVE_DEVICE_SYMBOLS ON)
    set_target_properties(avwis_metric PROPERTIES
        CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON CUDA_RESOLVE_DEVICE_SYMBOLS ON)
endif()


# Single-box plane channel, with a CUDA Fourier projection and a small CPU
# reference path. The checkpoint and momentum operators also serve channel
# fixture consumers.
if (NOT AMReX_HIP AND NOT AMReX_SYCL AND AMReX_PRECISION STREQUAL "DOUBLE")
    set(AVWIS_CHANNEL_SOURCES
        src/AVWiSChannelMomentum.cpp
        src/AVWiSChannelSlab.cpp
        src/AVWiSChannelProjection.cpp
        src/AVWiSChannelDiagnostics.cpp
        src/AVWiSChannelCheckpoint.cpp)
    add_library(avwis_turbulent_channel_support STATIC ${AVWIS_CHANNEL_SOURCES})
    target_include_directories(avwis_turbulent_channel_support PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src)
    target_link_libraries(avwis_turbulent_channel_support PUBLIC AMReX::amrex)
    target_compile_features(avwis_turbulent_channel_support PUBLIC cxx_std_17)

    add_executable(avwis_turbulent_channel src/AVWiSTurbulentChannel.cpp)
    target_link_libraries(avwis_turbulent_channel PRIVATE avwis_turbulent_channel_support)
    if (AMReX_CUDA)
        find_package(CUDAToolkit REQUIRED)
        target_link_libraries(avwis_turbulent_channel_support PRIVATE CUDA::cufft)
        set_source_files_properties(${AVWIS_CHANNEL_SOURCES} src/AVWiSTurbulentChannel.cpp
                                    PROPERTIES LANGUAGE CUDA)
        set_target_properties(avwis_turbulent_channel_support avwis_turbulent_channel PROPERTIES
            CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON CUDA_RESOLVE_DEVICE_SYMBOLS ON)
    endif()
endif()

include(CTest)
if (BUILD_TESTING)
    find_package(Python3 REQUIRED COMPONENTS Interpreter)
    if (TARGET avwis_turbulent_channel)
        set(channel_contract_source tests/contracts/AVWiSTurbulentChannelContract.cpp)
        add_executable(avwis_turbulent_channel_contract ${channel_contract_source})
        target_link_libraries(avwis_turbulent_channel_contract PRIVATE avwis_turbulent_channel_support)
        if (AMReX_CUDA)
            set_source_files_properties(${channel_contract_source} PROPERTIES LANGUAGE CUDA)
            set_target_properties(avwis_turbulent_channel_contract PROPERTIES
                CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON CUDA_RESOLVE_DEVICE_SYMBOLS ON)
        endif()
        add_test(NAME avwis_turbulent_channel_contract COMMAND avwis_turbulent_channel_contract)
        add_test(NAME avwis_turbulent_channel_audit
                 COMMAND ${Python3_EXECUTABLE} -B ${CMAKE_CURRENT_SOURCE_DIR}/tests/turbulent_channel_audit.py
                         --exe $<TARGET_FILE:avwis_turbulent_channel>
                         --work ${CMAKE_CURRENT_BINARY_DIR}/turbulent_channel_audit)
        set_tests_properties(avwis_turbulent_channel_contract avwis_turbulent_channel_audit
            PROPERTIES TIMEOUT 150 ENVIRONMENT "AMREX_THE_ARENA_INIT_SIZE=134217728")
        if (AMReX_CUDA AND AMReX_MPI)
            option(AVWIS_TEST_CHANNEL_DUAL_GPU "Test the MAC channel on a node with two CUDA GPUs" OFF)
            if (AVWIS_TEST_CHANNEL_DUAL_GPU)
                find_package(MPI REQUIRED COMPONENTS CXX)
                set(channel_mpi_flags)
                foreach(flag IN LISTS MPIEXEC_PREFLAGS)
                    list(APPEND channel_mpi_flags "--mpi-preflag=${flag}")
                endforeach()
                foreach(flag IN LISTS MPIEXEC_POSTFLAGS)
                    list(APPEND channel_mpi_flags "--mpi-postflag=${flag}")
                endforeach()
                add_test(NAME avwis_turbulent_channel_dual_gpu
                         COMMAND ${Python3_EXECUTABLE} -B
                                 ${CMAKE_CURRENT_SOURCE_DIR}/tests/turbulent_channel_dual_gpu.py
                                 --exe $<TARGET_FILE:avwis_turbulent_channel>
                                 --work ${CMAKE_CURRENT_BINARY_DIR}/turbulent_channel_dual_gpu
                                 --mpi-exec ${MPIEXEC_EXECUTABLE}
                                 --mpi-numproc-flag=${MPIEXEC_NUMPROC_FLAG} ${channel_mpi_flags})
                set_tests_properties(avwis_turbulent_channel_dual_gpu
                                     PROPERTIES TIMEOUT 300 PROCESSORS 2 RUN_SERIAL TRUE)
            endif()
        endif()
    endif()
    add_test(NAME avwis_nonlinear_taylor_green_comparator_contract
             COMMAND ${Python3_EXECUTABLE} -B
                     ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_nonlinear_taylor_green_audit.py)
    if (NOT AMReX_MPI AND NOT AMReX_CUDA)
        add_test(NAME avwis_nonlinear_taylor_green_audit
                 COMMAND ${Python3_EXECUTABLE} -B ${CMAKE_CURRENT_SOURCE_DIR}/tests/nonlinear_taylor_green_audit.py
                         --exe $<TARGET_FILE:avwis>
                         --input ${CMAKE_CURRENT_SOURCE_DIR}/inputs/nonlinear_taylor_green.in
                         --work ${CMAKE_CURRENT_BINARY_DIR}/nonlinear_taylor_green)
        set_tests_properties(avwis_nonlinear_taylor_green_audit PROPERTIES TIMEOUT 600)
        add_test(NAME avwis_m2_startup_pressure_audit
                 COMMAND ${Python3_EXECUTABLE} -B ${CMAKE_CURRENT_SOURCE_DIR}/tests/m2_startup_pressure_audit.py
                         --exe $<TARGET_FILE:avwis>
                         --input ${CMAKE_CURRENT_SOURCE_DIR}/inputs/m2_pressure_increment.in
                         --work ${CMAKE_CURRENT_BINARY_DIR}/m2_startup_pressure)
        set_tests_properties(avwis_m2_startup_pressure_audit PROPERTIES TIMEOUT 600)
    endif()
    add_test(NAME avwis_m2_pressure_increment
             COMMAND ${Python3_EXECUTABLE} -B ${CMAKE_CURRENT_SOURCE_DIR}/tests/pressure_increment_audit.py
                     --exe $<TARGET_FILE:avwis> --input ${CMAKE_CURRENT_SOURCE_DIR}/inputs/m2_pressure_increment.in
                     --work ${CMAKE_CURRENT_BINARY_DIR}/m2_pressure_increment)
    set_tests_properties(avwis_m2_pressure_increment PROPERTIES TIMEOUT 360)
    add_test(NAME avwis_mapped_pressure_wave_comparator_contract
             COMMAND ${Python3_EXECUTABLE} -B
                     ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_mapped_pressure_wave_audit.py)
    if (NOT AMReX_MPI AND NOT AMReX_CUDA)
        add_test(NAME avwis_p5_coupled_pressure_time
                 COMMAND ${Python3_EXECUTABLE} -B ${CMAKE_CURRENT_SOURCE_DIR}/tests/coupled_pressure_time_audit.py
                         --exe $<TARGET_FILE:avwis>
                         --input ${CMAKE_CURRENT_SOURCE_DIR}/inputs/m2_pressure_increment.in
                         --work ${CMAKE_CURRENT_BINARY_DIR}/p5_coupled_pressure_time)
        set_tests_properties(avwis_p5_coupled_pressure_time PROPERTIES TIMEOUT 360)
        add_test(NAME avwis_mapped_pressure_wave_audit
                 COMMAND ${Python3_EXECUTABLE} -B ${CMAKE_CURRENT_SOURCE_DIR}/tests/mapped_pressure_wave_audit.py
                         --exe $<TARGET_FILE:avwis>
                         --input ${CMAKE_CURRENT_SOURCE_DIR}/inputs/mapped_pressure_wave.in
                         --work ${CMAKE_CURRENT_BINARY_DIR}/mapped_pressure_wave --timeout 120)
        set_tests_properties(avwis_mapped_pressure_wave_audit PROPERTIES TIMEOUT 1200)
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
    add_test(NAME avwis_p5_time_coefficient_contract
             COMMAND ${Python3_EXECUTABLE} -B ${CMAKE_CURRENT_SOURCE_DIR}/tests/p5_time_coefficient_contract.py
                     --exe $<TARGET_FILE:avwis> --inputs ${CMAKE_CURRENT_SOURCE_DIR}/inputs
                     --work ${CMAKE_CURRENT_BINARY_DIR}/p5_time_coefficient --backend ${AVWIS_C7_BACKEND})
    set_tests_properties(avwis_p5_time_coefficient_contract PROPERTIES TIMEOUT 360)
    add_test(NAME avwis_c3_shear_regression
             COMMAND ${Python3_EXECUTABLE} -B ${CMAKE_CURRENT_SOURCE_DIR}/tests/c3_shear_regression.py
                     --exe $<TARGET_FILE:avwis> --input ${CMAKE_CURRENT_SOURCE_DIR}/inputs/c3_shear_periodic.in
                     --work ${CMAKE_CURRENT_BINARY_DIR}/c3_shear)
    set_tests_properties(avwis_c3_shear_regression PROPERTIES TIMEOUT 600)
    add_test(NAME avwis_m2_consistent_reference_contract
             COMMAND ${Python3_EXECUTABLE} -B ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_consistent_state_reference.py)
    add_test(NAME avwis_m2_consistent_reference
             COMMAND ${Python3_EXECUTABLE} -B ${CMAKE_CURRENT_SOURCE_DIR}/tests/consistent_state_reference.py
                     --exe $<TARGET_FILE:avwis> --input ${CMAKE_CURRENT_SOURCE_DIR}/inputs/c3_temporal.in
                     --work ${CMAKE_CURRENT_BINARY_DIR}/m2_consistent_reference)
    set_tests_properties(avwis_m2_consistent_reference PROPERTIES TIMEOUT 360)
    add_test(NAME avwis_m2_face_authority
             COMMAND ${Python3_EXECUTABLE} -B ${CMAKE_CURRENT_SOURCE_DIR}/tests/face_authority_audit.py
                     --exe $<TARGET_FILE:avwis> --backend ${AVWIS_C7_BACKEND}
                     --input ${CMAKE_CURRENT_SOURCE_DIR}/inputs/m2_face_authority.in
                     --work ${CMAKE_CURRENT_BINARY_DIR}/m2_face_authority)
    set_tests_properties(avwis_m2_face_authority PROPERTIES TIMEOUT 360)
    add_test(NAME avwis_c3_temporal_comparator_contract
             COMMAND ${Python3_EXECUTABLE} -B ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_c3_temporal_audit.py)
    add_test(NAME avwis_c3_temporal_audit
             COMMAND ${Python3_EXECUTABLE} -B ${CMAKE_CURRENT_SOURCE_DIR}/tests/c3_temporal_audit.py
                     --exe $<TARGET_FILE:avwis> --input ${CMAKE_CURRENT_SOURCE_DIR}/inputs/c3_temporal.in
                     --work ${CMAKE_CURRENT_BINARY_DIR}/c3_temporal --backend ${AVWIS_C7_BACKEND}
                     ${AVWIS_C3_AUDIT_FLAGS})
    set_tests_properties(avwis_c3_temporal_audit PROPERTIES TIMEOUT 1800)
    add_test(NAME avwis_c7_comparator_contract
             COMMAND ${Python3_EXECUTABLE} -B
                     ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_c7_backend_compare.py)
    add_test(NAME avwis_c7_layout_comparison
             COMMAND ${Python3_EXECUTABLE} -B
                     ${CMAKE_CURRENT_SOURCE_DIR}/tests/c7_backend_compare.py
                     --exe $<TARGET_FILE:avwis> --backend ${AVWIS_C7_BACKEND}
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
        add_test(NAME avwis_mpi_pressure_diagnostics
                 COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 2
                         ${MPIEXEC_PREFLAGS} $<TARGET_FILE:avwis> ${MPIEXEC_POSTFLAGS}
                         ${CMAKE_CURRENT_SOURCE_DIR}/inputs/p1_contract.in)
        set_tests_properties(avwis_mpi_pressure_diagnostics PROPERTIES
                             TIMEOUT 60 PROCESSORS 2 PASS_REGULAR_EXPRESSION "max[(][|]P[|][)]=2,")
        add_test(NAME avwis_p5_time_coefficient_mpi_contract
                 COMMAND ${Python3_EXECUTABLE} -B ${CMAKE_CURRENT_SOURCE_DIR}/tests/p5_time_coefficient_contract.py
                         --exe $<TARGET_FILE:avwis> --inputs ${CMAKE_CURRENT_SOURCE_DIR}/inputs
                         --work ${CMAKE_CURRENT_BINARY_DIR}/p5_time_coefficient_mpi
                         --backend ${AVWIS_C7_BACKEND} --mpi-exec ${MPIEXEC_EXECUTABLE} --ranks 4
                         --mpi-numproc-flag=${MPIEXEC_NUMPROC_FLAG} ${AVWIS_C7_MPI_FLAGS})
        set_tests_properties(avwis_p5_time_coefficient_mpi_contract PROPERTIES TIMEOUT 360 PROCESSORS 4)
        add_test(NAME avwis_c7_mpi_comparison
                 COMMAND ${Python3_EXECUTABLE} -B
                         ${CMAKE_CURRENT_SOURCE_DIR}/tests/c7_backend_compare.py
                         --exe $<TARGET_FILE:avwis> --backend ${AVWIS_C7_BACKEND}
                         --inputs ${CMAKE_CURRENT_SOURCE_DIR}/inputs
                         --work ${CMAKE_CURRENT_BINARY_DIR}/c7_mpi
                         --mpi-exec ${MPIEXEC_EXECUTABLE}
                         --mpi-numproc-flag=${MPIEXEC_NUMPROC_FLAG} ${AVWIS_C7_MPI_FLAGS})
        set_tests_properties(avwis_c7_mpi_comparison PROPERTIES TIMEOUT 300 PROCESSORS 4)
        add_test(NAME avwis_c3_temporal_mpi_audit
                 COMMAND ${Python3_EXECUTABLE} -B ${CMAKE_CURRENT_SOURCE_DIR}/tests/c3_temporal_audit.py
                         --exe $<TARGET_FILE:avwis> --input ${CMAKE_CURRENT_SOURCE_DIR}/inputs/c3_temporal.in
                         --work ${CMAKE_CURRENT_BINARY_DIR}/c3_temporal_mpi --backend ${AVWIS_C7_BACKEND}
                         --mpi-exec ${MPIEXEC_EXECUTABLE} --ranks 4 --max-grid 16 --tile "4 4 2"
                         --mpi-numproc-flag=${MPIEXEC_NUMPROC_FLAG} ${AVWIS_C7_MPI_FLAGS}
                         --reference ${CMAKE_CURRENT_BINARY_DIR}/c3_temporal/audit.json --observe-peer)
        set_tests_properties(avwis_c3_temporal_mpi_audit PROPERTIES
                             TIMEOUT 600 PROCESSORS 4 DEPENDS avwis_c3_temporal_audit)
    endif()
    function(add_avwis_rejection_test test_name input_file expected_text)
        add_test(NAME ${test_name}
                 COMMAND ${CMAKE_COMMAND}
                    -Dexe=$<TARGET_FILE:avwis>
                    -Dinput=${CMAKE_CURRENT_SOURCE_DIR}/inputs/${input_file}
                    -Dexpected=${expected_text}
                    -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/expect_failure.cmake)
    endfunction()

    add_avwis_rejection_test(avwis_p5_time_step_count_rejected p5_time_step_count_rejected.in
        "P5-004 coarse/fine step count is out of range")
    add_avwis_rejection_test(avwis_negative_run_steps_rejected negative_run_steps.in
        "avwis.run_steps must be non-negative in solve mode")
    add_avwis_rejection_test(avwis_c3_state_contract_rejected c3_reject_state_contract.in
        "M2 analytic_shear state_contract supports experimental_dual_state or face_authoritative")
    add_avwis_rejection_test(avwis_c3_pressure_contract_rejected c3_reject_pressure_contract.in
        "time-converged physical pressure remain open")
    add_avwis_rejection_test(avwis_c3_operator_rejected c3_reject_operator.in
        "analytic_shear requires mapped/deferred_nonorthogonal")
    add_avwis_rejection_test(avwis_c3_epsilon_rejected c3_reject_epsilon.in
        "finite abs(epsilon) <= 0.25")
    add_avwis_rejection_test(avwis_c3_boundary_rejected c3_reject_boundary.in
        "requires avwisbcs.enabled=0")
    add_avwis_rejection_test(avwis_c3_integrator_rejected c3_reject_integrator.in
        "time_integrator supports explicit_euler or implicit_trapezoidal")
    add_avwis_rejection_test(avwis_c3_stress_rejected c3_reject_stress.in
        "viscous_operator supports only component_laplacian")
    add_avwis_rejection_test(avwis_c3_checkpoint_rejected c3_reject_checkpoint.in
        "analytic_shear checkpoint/restart provenance is not implemented")
    add_executable(avwis_metric_identity_contract
        tests/curvilinear/MetricIdentityContract.cpp)
    target_link_libraries(avwis_metric_identity_contract PRIVATE avwis_metric AMReX::amrex)
    target_compile_features(avwis_metric_identity_contract PRIVATE cxx_std_17)
    if (AMReX_CUDA)
        set_source_files_properties(tests/curvilinear/MetricIdentityContract.cpp PROPERTIES LANGUAGE CUDA)
        set_target_properties(avwis_metric_identity_contract PROPERTIES
            CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON CUDA_RESOLVE_DEVICE_SYMBOLS ON)
    endif()
    add_test(NAME avwis_p5_metric_identity_contract COMMAND avwis_metric_identity_contract)
    add_executable(avwis_metric_identity_adapter_contract
        tests/curvilinear/MetricIdentityAdapterContract.cpp)
    target_link_libraries(avwis_metric_identity_adapter_contract PRIVATE avwis_metric AMReX::amrex)
    target_compile_features(avwis_metric_identity_adapter_contract PRIVATE cxx_std_17)
    if (AMReX_CUDA)
        set_source_files_properties(tests/curvilinear/MetricIdentityAdapterContract.cpp PROPERTIES LANGUAGE CUDA)
        set_target_properties(avwis_metric_identity_adapter_contract PROPERTIES
            CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON CUDA_RESOLVE_DEVICE_SYMBOLS ON)
    endif()
    add_test(NAME avwis_p5_metric_identity_adapter_contract
             COMMAND avwis_metric_identity_adapter_contract)
    add_executable(avwis_metric_analytic_orthogonal_contract
        tests/curvilinear/MetricAnalyticOrthogonalContract.cpp)
    target_link_libraries(avwis_metric_analytic_orthogonal_contract PRIVATE avwis_metric AMReX::amrex)
    target_compile_features(avwis_metric_analytic_orthogonal_contract PRIVATE cxx_std_17)
    if (AMReX_CUDA)
        set_source_files_properties(tests/curvilinear/MetricAnalyticOrthogonalContract.cpp
                                    PROPERTIES LANGUAGE CUDA)
        set_target_properties(avwis_metric_analytic_orthogonal_contract PROPERTIES
            CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON CUDA_RESOLVE_DEVICE_SYMBOLS ON)
    endif()
    add_test(NAME avwis_p5_metric_analytic_orthogonal_contract
             COMMAND avwis_metric_analytic_orthogonal_contract)
    add_executable(avwis_metric_orthogonal_operator_contract
        tests/curvilinear/MetricOrthogonalOperatorContract.cpp)
    target_link_libraries(avwis_metric_orthogonal_operator_contract PRIVATE avwis_metric AMReX::amrex)
    target_compile_features(avwis_metric_orthogonal_operator_contract PRIVATE cxx_std_17)
    if (AMReX_CUDA)
        set_source_files_properties(tests/curvilinear/MetricOrthogonalOperatorContract.cpp
                                    PROPERTIES LANGUAGE CUDA)
        set_target_properties(avwis_metric_orthogonal_operator_contract PROPERTIES
            CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON CUDA_RESOLVE_DEVICE_SYMBOLS ON)
    endif()
    add_test(NAME avwis_p5_metric_orthogonal_operator_contract
             COMMAND avwis_metric_orthogonal_operator_contract)
    add_test(NAME avwis_single_box COMMAND avwis ${CMAKE_CURRENT_SOURCE_DIR}/inputs/p1_smoke.in)
    add_test(NAME avwis_multi_box COMMAND avwis ${CMAKE_CURRENT_SOURCE_DIR}/inputs/p1_multibox.in)
    add_test(NAME avwis_base_runtime_contract
             COMMAND avwis ${CMAKE_CURRENT_SOURCE_DIR}/inputs/p1_contract.in)
    add_test(NAME avwis_runtime_contract
             COMMAND avwis ${CMAKE_CURRENT_SOURCE_DIR}/inputs/p2_contract.in)
    add_test(NAME avwis_boundary_face_contract
             COMMAND avwis ${CMAKE_CURRENT_SOURCE_DIR}/inputs/p2_boundary_face.in)
    add_test(NAME avwis_p3_cartesian_boundary
             COMMAND avwis ${CMAKE_CURRENT_SOURCE_DIR}/inputs/p3_cartesian_boundary.in)
    add_test(NAME avwis_p3_legacy_supported
             COMMAND avwis ${CMAKE_CURRENT_SOURCE_DIR}/inputs/p3_legacy_supported.in)
    add_avwis_rejection_test(
        avwis_p3_legacy_rejected p3_legacy_rejected.in
        "unsupported legacy BC integer 8")
    add_test(NAME avwis_p4_periodic_projection
             COMMAND avwis ${CMAKE_CURRENT_SOURCE_DIR}/inputs/p4_periodic_projection.in)
    add_test(NAME avwis_p4_closed_neumann_projection
             COMMAND avwis ${CMAKE_CURRENT_SOURCE_DIR}/inputs/p4_closed_neumann_projection.in)
    add_test(NAME avwis_p4_inflow_outflow_projection
             COMMAND avwis ${CMAKE_CURRENT_SOURCE_DIR}/inputs/p4_inflow_outflow_projection.in)
    add_test(NAME avwis_p5_periodic_advection_coarse
             COMMAND avwis ${CMAKE_CURRENT_SOURCE_DIR}/inputs/p5_periodic_advection_16.in)
    add_test(NAME avwis_p5_periodic_advection_fine
             COMMAND avwis ${CMAKE_CURRENT_SOURCE_DIR}/inputs/p5_periodic_advection_32.in)
    add_test(NAME avwis_p5_boundary_multibox_advection
             COMMAND avwis ${CMAKE_CURRENT_SOURCE_DIR}/inputs/p5_boundary_multibox_advection.in)
    add_test(NAME avwis_p5_periodic_viscous_coarse
             COMMAND avwis ${CMAKE_CURRENT_SOURCE_DIR}/inputs/p5_periodic_viscous_16.in)
    add_test(NAME avwis_p5_periodic_viscous_fine
             COMMAND avwis ${CMAKE_CURRENT_SOURCE_DIR}/inputs/p5_periodic_viscous_32.in)
    add_test(NAME avwis_p5_boundary_multibox_viscous
             COMMAND avwis ${CMAKE_CURRENT_SOURCE_DIR}/inputs/p5_boundary_multibox_viscous.in)
    add_test(NAME avwis_p5_explicit_time
             COMMAND avwis ${CMAKE_CURRENT_SOURCE_DIR}/inputs/p5_explicit_time.in)
    add_test(NAME avwis_p5_orthogonal_projection
             COMMAND avwis ${CMAKE_CURRENT_SOURCE_DIR}/inputs/p5_analytic_orthogonal_projection.in)
    add_test(NAME avwis_p5_c23_mapped_rhs_time
             COMMAND ${CMAKE_COMMAND}
                -Dexe=$<TARGET_FILE:avwis>
                -Dinputs=${CMAKE_CURRENT_SOURCE_DIR}/inputs
                -Dwork=${CMAKE_CURRENT_BINARY_DIR}/c23_mapped_convergence
                -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/c23_mapped_convergence.cmake)
    add_test(NAME avwis_p5_c5_mapped_wall_boundary
             COMMAND avwis ${CMAKE_CURRENT_SOURCE_DIR}/inputs/p5_c5_mapped_wall_boundary.in)
    add_test(NAME avwis_p5_c5_mapped_periodic_boundary
             COMMAND avwis ${CMAKE_CURRENT_SOURCE_DIR}/inputs/p5_c5_mapped_periodic_boundary.in)
    add_test(NAME avwis_p5_c52_mapped_inflow_outflow
             COMMAND avwis ${CMAKE_CURRENT_SOURCE_DIR}/inputs/p5_c52_mapped_inflow_outflow.in)
    add_test(NAME avwis_p5_c52_mapped_wall_modes
             COMMAND avwis ${CMAKE_CURRENT_SOURCE_DIR}/inputs/p5_c52_mapped_wall_modes.in)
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
        "explicit step rejected: advective CFL and diffusive number must each be <= 1")
    # Checkpoint/restart and host-side sampling are deliberately CPU-only.
    # Do not register unsupported cases in a CUDA CTest suite: an explicit
    # runtime rejection remains the production contract, not a GPU test pass.
    if (NOT AMReX_CUDA)
        add_test(NAME avwis_p8_restart_consistency
                 COMMAND ${CMAKE_COMMAND}
                    -Dexe=$<TARGET_FILE:avwis>
                    -Dinput=${CMAKE_CURRENT_SOURCE_DIR}/inputs/p8_restart.in
                    -Dwork=${CMAKE_CURRENT_BINARY_DIR}/p8_restart_consistency
                    -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/p8_restart_consistency.cmake)
        add_test(NAME avwis_p6_mapped_restart_consistency
                 COMMAND ${CMAKE_COMMAND}
                    -Dexe=$<TARGET_FILE:avwis>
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
                    -Dexe=$<TARGET_FILE:avwis>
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
endif()

# Standalone periodic general-curvilinear matrix action. The production
# projection continues to use its existing configured operators.
add_library(avwis_general_pressure_operator STATIC src/AVWiSGeneralPressureOperator.cpp)
target_link_libraries(avwis_general_pressure_operator PUBLIC avwis_metric)
target_compile_features(avwis_general_pressure_operator PUBLIC cxx_std_17)
if (AMReX_CUDA)
    set_source_files_properties(src/AVWiSGeneralPressureOperator.cpp PROPERTIES LANGUAGE CUDA)
    set_target_properties(avwis_general_pressure_operator PROPERTIES
        CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
endif()

if (BUILD_TESTING)
    set(general_pressure_test_source tests/curvilinear/GeneralPressureOperatorContract.cpp)
    add_executable(avwis_general_pressure_operator_contract ${general_pressure_test_source})
    target_link_libraries(avwis_general_pressure_operator_contract PRIVATE avwis_general_pressure_operator)
    if (AMReX_CUDA)
        set_source_files_properties(${general_pressure_test_source} PROPERTIES LANGUAGE CUDA)
        set_target_properties(avwis_general_pressure_operator_contract PROPERTIES
            CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON CUDA_RESOLVE_DEVICE_SYMBOLS ON)
    endif()
    add_test(NAME avwis_general_pressure_operator_contract
             COMMAND avwis_general_pressure_operator_contract)
    if (AMReX_MPI)
        add_test(NAME avwis_general_pressure_operator_contract_mpi
                 COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 2 ${MPIEXEC_PREFLAGS}
                         $<TARGET_FILE:avwis_general_pressure_operator_contract> ${MPIEXEC_POSTFLAGS})
    endif()
endif()

add_library(avwis_implicit_momentum STATIC src/AVWiSImplicitMomentum.cpp)
target_include_directories(avwis_implicit_momentum PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(avwis_implicit_momentum PUBLIC AMReX::amrex)
target_compile_features(avwis_implicit_momentum PUBLIC cxx_std_17)
if (AMReX_CUDA)
    set_source_files_properties(src/AVWiSImplicitMomentum.cpp PROPERTIES LANGUAGE CUDA)
    set_target_properties(avwis_implicit_momentum PROPERTIES
        CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON CUDA_RESOLVE_DEVICE_SYMBOLS ON)
endif()

if (BUILD_TESTING)
    add_executable(avwis_implicit_momentum_checks tests/contracts/AVWiSImplicitMomentumChecks.cpp)
    target_link_libraries(avwis_implicit_momentum_checks PRIVATE avwis_implicit_momentum)
    if (AMReX_CUDA)
        set_source_files_properties(tests/contracts/AVWiSImplicitMomentumChecks.cpp PROPERTIES LANGUAGE CUDA)
        set_target_properties(avwis_implicit_momentum_checks PROPERTIES
            CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON CUDA_RESOLVE_DEVICE_SYMBOLS ON)
    endif()
    add_test(NAME avwis_implicit_momentum_contract COMMAND avwis_implicit_momentum_checks)
endif()

if (BUILD_TESTING AND AMReX_MPI)
    add_test(NAME avwis_implicit_momentum_contract_mpi
             COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 2
                     ${MPIEXEC_PREFLAGS} $<TARGET_FILE:avwis_implicit_momentum_checks>
                     ${MPIEXEC_POSTFLAGS})
    set_tests_properties(avwis_implicit_momentum_contract_mpi PROPERTIES PROCESSORS 2)
endif()

target_link_libraries(avwis PRIVATE avwis_implicit_momentum)

if (BUILD_TESTING)
    if (AMReX_CUDA)
        set(AVWIS_P6_IMPLICIT_BACKEND CUDA)
    else()
        set(AVWIS_P6_IMPLICIT_BACKEND CPU)
    endif()
    add_test(NAME avwis_p6_implicit_projection
             COMMAND ${Python3_EXECUTABLE} -B ${CMAKE_CURRENT_SOURCE_DIR}/tests/p6_implicit_projection_audit.py
                --exe $<TARGET_FILE:avwis>
                --input ${CMAKE_CURRENT_SOURCE_DIR}/inputs/p6_implicit_projection.in
                --work ${CMAKE_CURRENT_BINARY_DIR}/p6_implicit_projection
                --backend ${AVWIS_P6_IMPLICIT_BACKEND})
    if (AMReX_MPI)
        set(AVWIS_P6_IMPLICIT_MPI_POSTFLAGS)
        foreach(flag IN LISTS MPIEXEC_POSTFLAGS)
            list(APPEND AVWIS_P6_IMPLICIT_MPI_POSTFLAGS "--mpi-postflag=${flag}")
        endforeach()
        add_test(NAME avwis_p6_implicit_projection_mpi
                 COMMAND ${Python3_EXECUTABLE} -B ${CMAKE_CURRENT_SOURCE_DIR}/tests/p6_implicit_projection_audit.py
                    --exe $<TARGET_FILE:avwis>
                    --input ${CMAKE_CURRENT_SOURCE_DIR}/inputs/p6_implicit_projection.in
                    --work ${CMAKE_CURRENT_BINARY_DIR}/p6_implicit_projection_mpi
                    --ranks 2 --backend ${AVWIS_P6_IMPLICIT_BACKEND} ${AVWIS_P6_IMPLICIT_MPI_POSTFLAGS}
                    --launcher ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 2
                               ${MPIEXEC_PREFLAGS})
        set_tests_properties(avwis_p6_implicit_projection_mpi PROPERTIES PROCESSORS 2)
    endif()
endif()

add_library(avwis_general_pressure_solve STATIC
    src/AVWiSGeneralPressureSolve.cpp src/AVWiSGeneralPressureMG.cpp)
target_link_libraries(avwis_general_pressure_solve PUBLIC avwis_general_pressure_operator)
target_compile_features(avwis_general_pressure_solve PUBLIC cxx_std_17)
find_package(Eigen3 3.3 QUIET CONFIG)
if (Eigen3_FOUND)
    target_sources(avwis_general_pressure_solve PRIVATE src/AVWiSGeneralPressureNormalFactor.cpp)
    target_link_libraries(avwis_general_pressure_solve PRIVATE Eigen3::Eigen)
    target_compile_definitions(avwis_general_pressure_solve PUBLIC AVWIS_HAVE_NORMAL_LDLT)
endif()
if (AMReX_CUDA)
    set_source_files_properties(src/AVWiSGeneralPressureSolve.cpp src/AVWiSGeneralPressureMG.cpp
                                PROPERTIES LANGUAGE CUDA)
    set_target_properties(avwis_general_pressure_solve PROPERTIES
        CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
endif()
if (BUILD_TESTING)
    set(general_pressure_solve_test tests/curvilinear/GeneralPressureSolveContract.cpp)
    add_executable(avwis_general_pressure_solve_contract ${general_pressure_solve_test})
    target_link_libraries(avwis_general_pressure_solve_contract PRIVATE avwis_general_pressure_solve)
    if (AMReX_CUDA)
        set_source_files_properties(${general_pressure_solve_test} PROPERTIES LANGUAGE CUDA)
        set_target_properties(avwis_general_pressure_solve_contract PROPERTIES
            CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON CUDA_RESOLVE_DEVICE_SYMBOLS ON)
    endif()
    add_test(NAME avwis_general_pressure_solve_contract COMMAND avwis_general_pressure_solve_contract)
    add_test(NAME avwis_general_pressure_solve_geometric_mg_contract
             COMMAND avwis_general_pressure_solve_contract avwis.pressure_preconditioner=geometric_mg)
    set_tests_properties(avwis_general_pressure_solve_geometric_mg_contract PROPERTIES TIMEOUT 180)

    set(general_pressure_mg_test tests/curvilinear/GeneralPressureMGContract.cpp)
    add_executable(avwis_general_pressure_geometric_mg_contract ${general_pressure_mg_test})
    target_link_libraries(avwis_general_pressure_geometric_mg_contract PRIVATE avwis_general_pressure_solve avwis_metric)
    if (AMReX_CUDA)
        set_source_files_properties(${general_pressure_mg_test} PROPERTIES LANGUAGE CUDA)
        set_target_properties(avwis_general_pressure_geometric_mg_contract PROPERTIES
            CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON CUDA_RESOLVE_DEVICE_SYMBOLS ON)
    endif()
    add_test(NAME avwis_general_pressure_geometric_mg_contract
             COMMAND avwis_general_pressure_geometric_mg_contract)
    set_tests_properties(avwis_general_pressure_geometric_mg_contract PROPERTIES TIMEOUT 180)
    if (Eigen3_FOUND)
        add_test(NAME avwis_general_pressure_solve_normal_ldlt_contract
                 COMMAND avwis_general_pressure_solve_contract avwis.pressure_preconditioner=normal_ldlt)
        set_tests_properties(avwis_general_pressure_solve_normal_ldlt_contract PROPERTIES
            RESOURCE_LOCK avwis_normal_ldlt_factor)
    endif()
    if (AMReX_MPI)
        add_test(NAME avwis_general_pressure_solve_contract_mpi
                 COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 2 ${MPIEXEC_PREFLAGS}
                     $<TARGET_FILE:avwis_general_pressure_solve_contract> ${MPIEXEC_POSTFLAGS})
        add_test(NAME avwis_general_pressure_solve_geometric_mg_contract_mpi
                 COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 2 ${MPIEXEC_PREFLAGS}
                     $<TARGET_FILE:avwis_general_pressure_solve_contract> ${MPIEXEC_POSTFLAGS}
                     avwis.pressure_preconditioner=geometric_mg)
        set_tests_properties(avwis_general_pressure_solve_geometric_mg_contract_mpi PROPERTIES
            PROCESSORS 2 TIMEOUT 180)
        add_test(NAME avwis_general_pressure_geometric_mg_mpi
                 COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 2 ${MPIEXEC_PREFLAGS}
                     $<TARGET_FILE:avwis_general_pressure_geometric_mg_contract> ${MPIEXEC_POSTFLAGS}
                     expected_ranks=2)
        set_tests_properties(avwis_general_pressure_geometric_mg_mpi PROPERTIES PROCESSORS 2 TIMEOUT 180)
        add_test(NAME avwis_general_pressure_geometric_mg_mpi_empty_rank
                 COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 4 ${MPIEXEC_PREFLAGS}
                     $<TARGET_FILE:avwis_general_pressure_geometric_mg_contract> ${MPIEXEC_POSTFLAGS}
                     expected_ranks=4 empty_rank=1)
        set_tests_properties(avwis_general_pressure_geometric_mg_mpi_empty_rank PROPERTIES
            PROCESSORS 4 TIMEOUT 180)
        if (Eigen3_FOUND)
            add_test(NAME avwis_general_pressure_solve_normal_ldlt_contract_mpi
                     COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 2 ${MPIEXEC_PREFLAGS}
                         $<TARGET_FILE:avwis_general_pressure_solve_contract> ${MPIEXEC_POSTFLAGS}
                         avwis.pressure_preconditioner=normal_ldlt)
            set_tests_properties(avwis_general_pressure_solve_normal_ldlt_contract_mpi PROPERTIES
                RESOURCE_LOCK avwis_normal_ldlt_factor PROCESSORS 2)
        endif()
    endif()
endif()

add_library(avwis_general_velocity_boundary STATIC src/AVWiSGeneralVelocityBoundary.cpp)
target_link_libraries(avwis_general_velocity_boundary PUBLIC AMReX::amrex)
target_include_directories(avwis_general_velocity_boundary PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_compile_features(avwis_general_velocity_boundary PUBLIC cxx_std_17)
if (AMReX_CUDA)
    set_source_files_properties(src/AVWiSGeneralVelocityBoundary.cpp PROPERTIES LANGUAGE CUDA)
    set_target_properties(avwis_general_velocity_boundary PROPERTIES
        CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
endif()
if (BUILD_TESTING)
    set(general_velocity_boundary_test tests/curvilinear/GeneralVelocityBoundaryContract.cpp)
    add_executable(avwis_general_velocity_boundary_contract ${general_velocity_boundary_test})
    target_link_libraries(avwis_general_velocity_boundary_contract PRIVATE
        avwis_general_velocity_boundary avwis_general_pressure_solve)
    if (AMReX_CUDA)
        set_source_files_properties(${general_velocity_boundary_test} PROPERTIES LANGUAGE CUDA)
        set_target_properties(avwis_general_velocity_boundary_contract PROPERTIES
            CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON CUDA_RESOLVE_DEVICE_SYMBOLS ON)
    endif()
    add_test(NAME avwis_general_velocity_boundary_contract COMMAND avwis_general_velocity_boundary_contract)
    if (AMReX_MPI)
        add_test(NAME avwis_general_velocity_boundary_contract_mpi
                 COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 2 ${MPIEXEC_PREFLAGS}
                     $<TARGET_FILE:avwis_general_velocity_boundary_contract> ${MPIEXEC_POSTFLAGS})
    endif()
endif()

# Compile the unchanged VWiS 2.0 sources only when running the legacy comparison.
option(AVWIS_ENABLE_LEGACY_SNES_COMPARISON "Build the original PETSc momentum comparison fixture" OFF)
if (AVWIS_ENABLE_LEGACY_SNES_COMPARISON)
    if (AMReX_CUDA)
        message(FATAL_ERROR "The legacy SNES comparison fixture requires a CPU AMReX build")
    endif()
    find_package(MPI REQUIRED COMPONENTS CXX)
    find_package(PkgConfig REQUIRED)
    pkg_check_modules(AVWIS_PETSC REQUIRED IMPORTED_TARGET PETSc>=3.15)
    find_path(AVWIS_PETSC_HDF5_INCLUDE hdf5.h PATH_SUFFIXES hdf5/openmpi REQUIRED)

    set(legacy_dir "${CMAKE_CURRENT_SOURCE_DIR}/../vwis2.0")
    set(fixture_dir "${CMAKE_CURRENT_SOURCE_DIR}/tests/legacy_snes")
    # The original no-wall path leaves both WallFunctions buffer pointers
    # indeterminate. The test uses a build-only copy with null initialization so
    # that UData can be destroyed after the unchanged momentum solve.
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
                 "${legacy_dir}/WallFunctions.C")
    file(READ "${legacy_dir}/WallFunctions.C" legacy_wall_functions)
    set(wall_constructor "    d_object_name(object_name)
")
    string(FIND "${legacy_wall_functions}" "${wall_constructor}" wall_constructor_offset)
    if (wall_constructor_offset EQUAL -1)
        message(FATAL_ERROR "The legacy WallFunctions constructor changed; review the compatibility adjustment")
    endif()
    string(REPLACE "${wall_constructor}"
        "    d_object_name(object_name), d_integration_buffer(nullptr), d_integration_buffer_rough(nullptr)
"
        legacy_wall_functions "${legacy_wall_functions}")
    file(CONFIGURE OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/legacy_snes_compat/WallFunctions.C"
                   CONTENT "${legacy_wall_functions}" @ONLY)
    add_executable(avwis_compare_legacy_snes
        "${fixture_dir}/LegacyMomentum.C"
        "${legacy_dir}/Integrator.C" "${legacy_dir}/RHSSolver.C"
        "${legacy_dir}/CurvGrid.C" "${legacy_dir}/UData.C"
        "${legacy_dir}/BcsUtility.C" "${legacy_dir}/WallModel.C"
        "${CMAKE_CURRENT_BINARY_DIR}/legacy_snes_compat/WallFunctions.C" "${legacy_dir}/LESModel.C"
        "${legacy_dir}/Timer.C" "${legacy_dir}/functions.c")
    set_source_files_properties("${legacy_dir}/functions.c" PROPERTIES LANGUAGE CXX)
    target_include_directories(avwis_compare_legacy_snes PRIVATE
        "${legacy_dir}" "${AVWIS_PETSC_HDF5_INCLUDE}")
    target_compile_features(avwis_compare_legacy_snes PRIVATE cxx_std_17)
    # Several legacy functions declare an error code but fall through. GCC
    # optimized builds assume that path is unreachable. This comparison builds
    # the original source without optimization and never uses those returns.
    target_compile_options(avwis_compare_legacy_snes PRIVATE -O0 -Wno-return-type
        -ffunction-sections -fdata-sections -include "${fixture_dir}/Petsc34Compat.H")
    target_link_options(avwis_compare_legacy_snes PRIVATE -Wl,--gc-sections)
    target_link_libraries(avwis_compare_legacy_snes PRIVATE PkgConfig::AVWIS_PETSC MPI::MPI_CXX)

    add_executable(avwis_compare_amrex_momentum "${fixture_dir}/AMReXMomentum.cpp")
    target_link_libraries(avwis_compare_amrex_momentum PRIVATE avwis_implicit_momentum)
    target_compile_features(avwis_compare_amrex_momentum PRIVATE cxx_std_17)

    if (BUILD_TESTING)
        add_test(NAME avwis_legacy_snes_momentum_comparison
                 COMMAND ${Python3_EXECUTABLE} -B "${fixture_dir}/compare.py"
                         --legacy $<TARGET_FILE:avwis_compare_legacy_snes>
                         --amrex $<TARGET_FILE:avwis_compare_amrex_momentum>
                         --work "${CMAKE_CURRENT_BINARY_DIR}/legacy_snes")
        set_tests_properties(avwis_legacy_snes_momentum_comparison PROPERTIES TIMEOUT 300)
    endif()
endif()

set(general_advance_sources
    src/AVWiSGeneralAdvance.cpp
    src/AVWiSFaceNonlinear.cpp
    src/AVWiSGeneralMomentum.cpp
    src/AVWiSLES.cpp
    src/AVWiSCompatibleAdvance.cpp)
add_library(avwis_general_advance STATIC ${general_advance_sources})
target_link_libraries(avwis_general_advance PUBLIC avwis_general_pressure_solve avwis_general_velocity_boundary)
target_compile_features(avwis_general_advance PUBLIC cxx_std_17)
if (Eigen3_FOUND AND NOT AMReX_CUDA)
    target_link_libraries(avwis_general_advance PRIVATE Eigen3::Eigen)
endif()

set(general_flow_source src/AVWiSGeneralFlow.cpp)
add_executable(avwis_general_flow ${general_flow_source})
target_link_libraries(avwis_general_flow PRIVATE avwis_general_advance)
if (AMReX_CUDA)
    set_source_files_properties(${general_advance_sources} ${general_flow_source} PROPERTIES LANGUAGE CUDA)
    set_target_properties(avwis_general_advance PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
    set_target_properties(avwis_general_flow PROPERTIES
        CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON CUDA_RESOLVE_DEVICE_SYMBOLS ON)
endif()

if (BUILD_TESTING)
    set(general_momentum_test tests/curvilinear/GeneralMomentumContract.cpp)
    add_executable(avwis_general_momentum_contract ${general_momentum_test})
    target_link_libraries(avwis_general_momentum_contract PRIVATE avwis_general_advance)
    if (AMReX_CUDA)
        set_source_files_properties(${general_momentum_test} PROPERTIES LANGUAGE CUDA)
        set_target_properties(avwis_general_momentum_contract PROPERTIES
            CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON CUDA_RESOLVE_DEVICE_SYMBOLS ON)
    endif()
    set(les_test tests/curvilinear/LESContract.cpp)
    add_executable(avwis_les_contract ${les_test})
    target_link_libraries(avwis_les_contract PRIVATE avwis_general_advance avwis_metric)
    if (AMReX_CUDA)
        set_source_files_properties(${les_test} PROPERTIES LANGUAGE CUDA)
        set_target_properties(avwis_les_contract PROPERTIES
            CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON CUDA_RESOLVE_DEVICE_SYMBOLS ON)
    endif()
    add_test(NAME avwis_les_contract COMMAND avwis_les_contract)
    if (AMReX_MPI)
        add_test(NAME avwis_les_contract_mpi
                 COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 2 ${MPIEXEC_PREFLAGS}
                     $<TARGET_FILE:avwis_les_contract> ${MPIEXEC_POSTFLAGS})
        set_tests_properties(avwis_les_contract_mpi PROPERTIES PROCESSORS 2)
    endif()
    add_test(NAME avwis_general_momentum_contract COMMAND avwis_general_momentum_contract)
    add_test(NAME avwis_general_flow_audit
             COMMAND ${Python3_EXECUTABLE} -B ${CMAKE_CURRENT_SOURCE_DIR}/tests/general_flow_audit.py
                 --exe $<TARGET_FILE:avwis_general_flow> --work ${CMAKE_CURRENT_BINARY_DIR}/general_flow_audit)
    set_tests_properties(avwis_general_flow_audit PROPERTIES TIMEOUT 1200)
    add_test(NAME avwis_general_flow_energy_audit
             COMMAND ${Python3_EXECUTABLE} -B ${CMAKE_CURRENT_SOURCE_DIR}/tests/general_flow_audit.py
                 --exe $<TARGET_FILE:avwis_general_flow> --energy-constraint
                 --work ${CMAKE_CURRENT_BINARY_DIR}/general_flow_energy_audit)
    set_tests_properties(avwis_general_flow_energy_audit PROPERTIES TIMEOUT 1200)
    if (AMReX_MPI)
        add_test(NAME avwis_general_momentum_contract_mpi
                 COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 2 ${MPIEXEC_PREFLAGS}
                     $<TARGET_FILE:avwis_general_momentum_contract> ${MPIEXEC_POSTFLAGS})
        add_test(NAME avwis_general_flow_audit_mpi
                 COMMAND ${Python3_EXECUTABLE} -B ${CMAKE_CURRENT_SOURCE_DIR}/tests/general_flow_audit.py
                     --exe $<TARGET_FILE:avwis_general_flow>
                     --work ${CMAKE_CURRENT_BINARY_DIR}/general_flow_audit_mpi
                     --mpi-exec ${MPIEXEC_EXECUTABLE} --ranks 2)
        set_tests_properties(avwis_general_flow_audit_mpi PROPERTIES TIMEOUT 1200 PROCESSORS 2)
    endif()
endif()

if (BUILD_TESTING)
    set(general_advance_outlet_test tests/curvilinear/GeneralAdvanceOutletContract.cpp)
    add_executable(avwis_general_advance_outlet_contract ${general_advance_outlet_test})
    target_link_libraries(avwis_general_advance_outlet_contract PRIVATE avwis_general_advance)
    if (AMReX_CUDA)
        set_source_files_properties(${general_advance_outlet_test} PROPERTIES LANGUAGE CUDA)
        set_target_properties(avwis_general_advance_outlet_contract PROPERTIES
            CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON CUDA_RESOLVE_DEVICE_SYMBOLS ON)
    endif()
    add_test(NAME avwis_general_advance_outlet_contract COMMAND avwis_general_advance_outlet_contract)
    if (AMReX_MPI)
        add_test(NAME avwis_general_advance_outlet_contract_mpi
                 COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 2 ${MPIEXEC_PREFLAGS}
                     $<TARGET_FILE:avwis_general_advance_outlet_contract> ${MPIEXEC_POSTFLAGS})
    endif()
endif()

add_library(avwis_legacy_grid STATIC src/AVWiSLegacyGrid.cpp)
target_link_libraries(avwis_legacy_grid PUBLIC avwis_metric)
target_compile_features(avwis_legacy_grid PUBLIC cxx_std_17)
if (AMReX_CUDA)
    set_source_files_properties(src/AVWiSLegacyGrid.cpp PROPERTIES LANGUAGE CUDA)
    set_target_properties(avwis_legacy_grid PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
endif()
if (BUILD_TESTING)
    set(legacy_grid_test tests/curvilinear/LegacyGridContract.cpp)
    add_executable(avwis_legacy_grid_contract ${legacy_grid_test})
    target_link_libraries(avwis_legacy_grid_contract PRIVATE avwis_legacy_grid)
    if (AMReX_CUDA)
        set_source_files_properties(${legacy_grid_test} PROPERTIES LANGUAGE CUDA)
        set_target_properties(avwis_legacy_grid_contract PROPERTIES
            CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON CUDA_RESOLVE_DEVICE_SYMBOLS ON)
    endif()
    add_test(NAME avwis_legacy_grid_contract COMMAND avwis_legacy_grid_contract
             ${CMAKE_CURRENT_BINARY_DIR}/legacy_grid_fixture)
    if (AMReX_MPI)
        add_test(NAME avwis_legacy_grid_contract_mpi
                 COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 2 ${MPIEXEC_PREFLAGS}
                     $<TARGET_FILE:avwis_legacy_grid_contract> ${MPIEXEC_POSTFLAGS}
                     ${CMAKE_CURRENT_BINARY_DIR}/legacy_grid_fixture_mpi)
    endif()
endif()

option(AVWIS_ENABLE_LEGACY_GRID_COMPARISON "Build same-process original PETSc CurvGrid geometry comparison" OFF)
if (AVWIS_ENABLE_LEGACY_GRID_COMPARISON)
    if (AMReX_CUDA OR NOT AMReX_MPI)
        message(FATAL_ERROR "The original CurvGrid comparison requires CPU AMReX built with MPI")
    endif()
    find_package(MPI REQUIRED COMPONENTS CXX)
    find_package(PkgConfig REQUIRED)
    pkg_check_modules(AVWIS_GRID_PETSC REQUIRED IMPORTED_TARGET PETSc>=3.15)
    find_path(AVWIS_GRID_HDF5_INCLUDE hdf5.h HINTS "$ENV{AVWIS_PETSC_ROOT}/include"
              PATH_SUFFIXES hdf5/openmpi REQUIRED)
    set(curvgrid_source "${CMAKE_CURRENT_SOURCE_DIR}/../vwis2.0")
    set_source_files_properties("${curvgrid_source}/functions.c" PROPERTIES LANGUAGE CXX)
    add_executable(avwis_compare_curvgrid tests/legacy_grid/CompareCurvGrid.cpp
        "${curvgrid_source}/CurvGrid.C" "${curvgrid_source}/functions.c")
    target_include_directories(avwis_compare_curvgrid PRIVATE "${curvgrid_source}" "${AVWIS_GRID_HDF5_INCLUDE}")
    target_compile_options(avwis_compare_curvgrid PRIVATE -O0 -Wno-return-type -include
        "${CMAKE_CURRENT_SOURCE_DIR}/tests/legacy_snes/Petsc34Compat.H")
    target_link_libraries(avwis_compare_curvgrid PRIVATE avwis_legacy_grid
        PkgConfig::AVWIS_GRID_PETSC MPI::MPI_CXX)
    if (BUILD_TESTING)
        add_test(NAME avwis_compare_curvgrid_fixture COMMAND avwis_compare_curvgrid
                 -path "${CMAKE_CURRENT_BINARY_DIR}/legacy_grid_fixture" -grid grid.dat -chact_leng 2)
        set_tests_properties(avwis_legacy_grid_contract PROPERTIES FIXTURES_SETUP legacy_curvgrid_fixture)
        set_tests_properties(avwis_compare_curvgrid_fixture PROPERTIES FIXTURES_REQUIRED legacy_curvgrid_fixture)
    endif()
endif()

if (BUILD_TESTING)
    set(general_mms_source tests/curvilinear/GeneralFlowMMS.cpp)
    add_executable(avwis_general_flow_mms ${general_mms_source})
    target_link_libraries(avwis_general_flow_mms PRIVATE avwis_general_advance avwis_metric)
    if (AMReX_CUDA)
        set_source_files_properties(${general_mms_source} PROPERTIES LANGUAGE CUDA)
        set_target_properties(avwis_general_flow_mms PROPERTIES
            CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON CUDA_RESOLVE_DEVICE_SYMBOLS ON)
    endif()
endif()

if (BUILD_TESTING)
    set(general_mms_backend CPU)
    if (AMReX_CUDA)
        set(general_mms_backend CUDA)
    endif()
    add_test(NAME avwis_general_flow_space_convergence
             COMMAND ${Python3_EXECUTABLE} -B ${CMAKE_CURRENT_SOURCE_DIR}/tests/general_flow_mms_audit.py
                 --exe $<TARGET_FILE:avwis_general_flow_mms> --backend ${general_mms_backend})
    set_tests_properties(avwis_general_flow_space_convergence PROPERTIES TIMEOUT 600)
    if (AMReX_MPI)
        set(general_mms_mpi_postflags)
        foreach(flag IN LISTS MPIEXEC_POSTFLAGS)
            list(APPEND general_mms_mpi_postflags "--mpi-postflag=${flag}")
        endforeach()
        add_test(NAME avwis_general_flow_space_convergence_mpi
                 COMMAND ${Python3_EXECUTABLE} -B ${CMAKE_CURRENT_SOURCE_DIR}/tests/general_flow_mms_audit.py
                    --exe $<TARGET_FILE:avwis_general_flow_mms> --backend ${general_mms_backend}
                    --ranks 2 ${general_mms_mpi_postflags}
                    --launcher ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 2 ${MPIEXEC_PREFLAGS})
        set_tests_properties(avwis_general_flow_space_convergence_mpi PROPERTIES PROCESSORS 2 TIMEOUT 600)
    endif()
endif()

# Checkpoint and imported geometry I/O for the general-flow driver.
set(general_run_io_sources src/AVWiSGeneralCheckpoint.cpp src/AVWiSGeneralRunOptions.cpp
    src/AVWiSLESWallDistance.cpp)
add_library(avwis_general_run_io STATIC ${general_run_io_sources})
target_link_libraries(avwis_general_run_io PUBLIC avwis_general_advance)
target_link_libraries(avwis_general_flow PRIVATE avwis_general_run_io avwis_legacy_grid)
if (AMReX_CUDA)
    set_source_files_properties(${general_run_io_sources} PROPERTIES LANGUAGE CUDA)
    set_target_properties(avwis_general_run_io PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
endif()
if (BUILD_TESTING AND TARGET avwis_turbulent_channel_support)
    set(vwis_turbulent_channel_source
        tests/curvilinear/VWiSTurbulentChannel.cpp
        tests/curvilinear/VWiSTurbulentChannelCheckpoint.cpp)
    add_executable(avwis_vwis_turbulent_channel ${vwis_turbulent_channel_source})
    target_link_libraries(avwis_vwis_turbulent_channel PRIVATE
        avwis_general_run_io avwis_turbulent_channel_support)
    if (AMReX_CUDA)
        set_source_files_properties(${vwis_turbulent_channel_source} PROPERTIES LANGUAGE CUDA)
        set_target_properties(avwis_vwis_turbulent_channel PROPERTIES
            CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON CUDA_RESOLVE_DEVICE_SYMBOLS ON)
    endif()
    if (TARGET avwis_turbulent_channel)
        if (AMReX_CUDA)
            set(vwis_channel_audit_backend cuda)
        else()
            set(vwis_channel_audit_backend cpu)
        endif()
        add_test(NAME avwis_vwis_turbulent_channel_audit
                 COMMAND ${Python3_EXECUTABLE} -B "${CMAKE_CURRENT_SOURCE_DIR}/tests/vwis_turbulent_channel_audit.py"
                     --mac $<TARGET_FILE:avwis_turbulent_channel> --vwis $<TARGET_FILE:avwis_vwis_turbulent_channel>
                     --backend ${vwis_channel_audit_backend} --work "${CMAKE_CURRENT_BINARY_DIR}/vwis_turbulent_channel_audit")
        set_tests_properties(avwis_vwis_turbulent_channel_audit PROPERTIES TIMEOUT 300)
    endif()
endif()
if (BUILD_TESTING)
    add_test(NAME avwis_general_restart_audit
             COMMAND ${Python3_EXECUTABLE} -B "${CMAKE_CURRENT_SOURCE_DIR}/tests/general_restart_audit.py"
                 --exe $<TARGET_FILE:avwis_general_flow> --work "${CMAKE_CURRENT_BINARY_DIR}/general_restart_audit")
    set_tests_properties(avwis_general_restart_audit PROPERTIES TIMEOUT 300)
    add_test(NAME avwis_general_flow_geometric_mg
             COMMAND avwis_general_flow avwis.steps=2 avwis.pressure_preconditioner=geometric_mg
                     avwis.verify_rollback=1
                     avwis.report_file=${CMAKE_CURRENT_BINARY_DIR}/general_flow_geometric_mg.json)
    set_tests_properties(avwis_general_flow_geometric_mg PROPERTIES TIMEOUT 180)
    if (AMReX_MPI)
        add_test(NAME avwis_general_restart_audit_mpi
                 COMMAND ${Python3_EXECUTABLE} -B "${CMAKE_CURRENT_SOURCE_DIR}/tests/general_restart_audit.py"
                     --exe $<TARGET_FILE:avwis_general_flow>
                     --work "${CMAKE_CURRENT_BINARY_DIR}/general_restart_audit_mpi"
                     --mpi-exec "${MPIEXEC_EXECUTABLE}" --ranks 2)
        set_tests_properties(avwis_general_restart_audit_mpi PROPERTIES TIMEOUT 300 PROCESSORS 2)
    endif()
endif()

# Host-side structured Plot3D assembly reuses the legacy mapping provider's
# distributed node population and the existing general-flow checkpoint.
target_sources(avwis_legacy_grid PRIVATE src/AVWiSPlot3DGrid.cpp)
if (AMReX_CUDA)
    set_source_files_properties(src/AVWiSPlot3DGrid.cpp PROPERTIES LANGUAGE CUDA)
endif()
if (BUILD_TESTING)
    add_test(NAME avwis_multiblock_flow_audit
             COMMAND ${Python3_EXECUTABLE} -B ${CMAKE_CURRENT_SOURCE_DIR}/tests/multiblock/audit.py
                 --exe $<TARGET_FILE:avwis_general_flow> --work "${CMAKE_CURRENT_BINARY_DIR}/multiblock_audit")
    set_tests_properties(avwis_multiblock_flow_audit PROPERTIES TIMEOUT 300)
    if (AMReX_MPI)
        add_test(NAME avwis_multiblock_flow_audit_mpi
                 COMMAND ${Python3_EXECUTABLE} -B ${CMAKE_CURRENT_SOURCE_DIR}/tests/multiblock/audit.py
                     --exe $<TARGET_FILE:avwis_general_flow>
                     --work "${CMAKE_CURRENT_BINARY_DIR}/multiblock_audit_mpi"
                     --mpi-exec "${MPIEXEC_EXECUTABLE}" --ranks 2)
        set_tests_properties(avwis_multiblock_flow_audit_mpi PROPERTIES TIMEOUT 300 PROCESSORS 2)
    endif()
endif()

if (BUILD_TESTING)
    set(g9_legacy_replay_test tests/curvilinear/LegacyTaylorGreenReplay.cpp)
    add_executable(avwis_legacy_taylor_green_replay ${g9_legacy_replay_test})
    target_link_libraries(avwis_legacy_taylor_green_replay PRIVATE avwis_general_advance avwis_metric)
    if (AMReX_CUDA)
        set_source_files_properties(${g9_legacy_replay_test} PROPERTIES LANGUAGE CUDA)
        set_target_properties(avwis_legacy_taylor_green_replay PROPERTIES
            CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON CUDA_RESOLVE_DEVICE_SYMBOLS ON)
    endif()
endif()

if (BUILD_TESTING)
    set(g9_bump_source tests/curvilinear/NasaBumpBlocks.cpp)
    add_executable(avwis_nasa_bump_blocks ${g9_bump_source})
    target_link_libraries(avwis_nasa_bump_blocks PRIVATE avwis_general_advance avwis_legacy_grid)
    if (AMReX_CUDA)
        set_source_files_properties(${g9_bump_source} PROPERTIES LANGUAGE CUDA)
        set_target_properties(avwis_nasa_bump_blocks PROPERTIES
            CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON CUDA_RESOLVE_DEVICE_SYMBOLS ON)
    endif()
endif()

if (BUILD_TESTING)
    set(warped_taylor_green_test tests/curvilinear/WarpedTaylorGreen.cpp)
    add_executable(avwis_warped_taylor_green ${warped_taylor_green_test})
    target_link_libraries(avwis_warped_taylor_green PRIVATE avwis_general_advance avwis_metric)
    if (AMReX_CUDA)
        set_source_files_properties(${warped_taylor_green_test} PROPERTIES LANGUAGE CUDA)
        set_target_properties(avwis_warped_taylor_green PROPERTIES
            CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON CUDA_RESOLVE_DEVICE_SYMBOLS ON)
    endif()
    add_test(NAME avwis_warped_taylor_green COMMAND avwis_warped_taylor_green)
    set_tests_properties(avwis_warped_taylor_green PROPERTIES TIMEOUT 180)
    add_test(NAME avwis_warped_taylor_green_geometric_mg
             COMMAND avwis_warped_taylor_green preconditioner=geometric_mg)
    set_tests_properties(avwis_warped_taylor_green_geometric_mg PROPERTIES TIMEOUT 180)
    if (AMReX_MPI)
        add_test(NAME avwis_warped_taylor_green_mpi
                 COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 2 ${MPIEXEC_PREFLAGS}
                     $<TARGET_FILE:avwis_warped_taylor_green> ${MPIEXEC_POSTFLAGS})
        set_tests_properties(avwis_warped_taylor_green_mpi PROPERTIES PROCESSORS 2 TIMEOUT 180)
    endif()
endif()

if (BUILD_TESTING)
    get_target_property(general_pressure_public_definitions avwis_general_pressure_solve
                        INTERFACE_COMPILE_DEFINITIONS)
    if (general_pressure_public_definitions MATCHES "AVWIS_HAVE_NORMAL_LDLT")
        add_test(NAME avwis_warped_taylor_green_normal_ldlt
                 COMMAND avwis_warped_taylor_green preconditioner=normal_ldlt)
        set_tests_properties(avwis_warped_taylor_green_normal_ldlt PROPERTIES TIMEOUT 180)
        if (AMReX_MPI)
            add_test(NAME avwis_warped_taylor_green_normal_ldlt_mpi
                     COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 2 ${MPIEXEC_PREFLAGS}
                         $<TARGET_FILE:avwis_warped_taylor_green> ${MPIEXEC_POSTFLAGS}
                         preconditioner=normal_ldlt)
            set_tests_properties(avwis_warped_taylor_green_normal_ldlt_mpi
                                 PROPERTIES PROCESSORS 2 TIMEOUT 180)
        endif()
    endif()
endif()

option(AVWIS_ENABLE_BOOMERAMG "Enable the distributed CPU MPI BoomerAMG pressure preconditioner" OFF)
if (AVWIS_ENABLE_BOOMERAMG)
    if (NOT AMReX_MPI OR AMReX_CUDA OR AMReX_HIP OR AMReX_SYCL)
        message(FATAL_ERROR "AVWIS_ENABLE_BOOMERAMG requires CPU MPI AMReX")
    endif()

    target_sources(avwis_general_pressure_solve PRIVATE src/AVWiSGeneralPressureBoomerAMG.cpp)
    if (NOT AMReX_HYPRE)
        set(AVWIS_HYPRE_ROOT "" CACHE PATH "Prefix of the CPU MPI HYPRE installation")
        find_path(AVWIS_HYPRE_INCLUDE_DIR NAMES HYPRE.h
                  HINTS "${AVWIS_HYPRE_ROOT}" PATH_SUFFIXES include/hypre include hypre REQUIRED)
        find_library(AVWIS_HYPRE_LIBRARY NAMES HYPRE
                     HINTS "${AVWIS_HYPRE_ROOT}"
                     PATH_SUFFIXES lib lib64 "lib/${CMAKE_LIBRARY_ARCHITECTURE}" REQUIRED)
        target_include_directories(avwis_general_pressure_solve PRIVATE "${AVWIS_HYPRE_INCLUDE_DIR}")
        target_link_libraries(avwis_general_pressure_solve PRIVATE "${AVWIS_HYPRE_LIBRARY}")
    endif()
    target_compile_definitions(avwis_general_pressure_solve PUBLIC AVWIS_HAVE_BOOMERAMG)
endif()

if (BUILD_TESTING AND AVWIS_ENABLE_BOOMERAMG)
    add_executable(avwis_general_pressure_boomer_amg_contract
                   tests/curvilinear/GeneralPressureBoomerAMGContract.cpp)
    target_link_libraries(avwis_general_pressure_boomer_amg_contract
                          PRIVATE avwis_general_pressure_solve avwis_metric)
    foreach(ranks IN ITEMS 2 4)
        set(test avwis_general_pressure_boomer_amg_mpi_${ranks})
        add_test(NAME ${test}
                 COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${ranks} ${MPIEXEC_PREFLAGS}
                         $<TARGET_FILE:avwis_general_pressure_boomer_amg_contract> ${MPIEXEC_POSTFLAGS})
        set_tests_properties(${test} PROPERTIES PROCESSORS ${ranks} TIMEOUT 180)
    endforeach()
    add_test(NAME avwis_general_pressure_boomer_amg_mpi_empty_rank
             COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 4 ${MPIEXEC_PREFLAGS}
                     $<TARGET_FILE:avwis_general_pressure_boomer_amg_contract> ${MPIEXEC_POSTFLAGS}
                     empty_rank=1)
    set_tests_properties(avwis_general_pressure_boomer_amg_mpi_empty_rank
                         PROPERTIES PROCESSORS 4 TIMEOUT 180)
endif()

if (BUILD_TESTING)
    set(vwis_incremental_advance_test tests/curvilinear/VWiSIncrementalAdvanceContract.cpp)
    add_executable(avwis_vwis_incremental_advance_contract ${vwis_incremental_advance_test})
    target_link_libraries(avwis_vwis_incremental_advance_contract PRIVATE avwis_general_advance)
    if (AMReX_CUDA)
        set_source_files_properties(${vwis_incremental_advance_test} PROPERTIES LANGUAGE CUDA)
        set_target_properties(avwis_vwis_incremental_advance_contract PROPERTIES
            CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON CUDA_RESOLVE_DEVICE_SYMBOLS ON)
    endif()
    add_test(NAME avwis_vwis_incremental_advance_contract COMMAND avwis_vwis_incremental_advance_contract)
    if (AMReX_MPI)
        add_test(NAME avwis_vwis_incremental_advance_contract_mpi
             COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 2 ${MPIEXEC_PREFLAGS}
                     $<TARGET_FILE:avwis_vwis_incremental_advance_contract> ${MPIEXEC_POSTFLAGS})
        set_tests_properties(avwis_vwis_incremental_advance_contract_mpi PROPERTIES PROCESSORS 2)
        add_test(NAME avwis_vwis_incremental_advance_contract_mpi_empty_rank
             COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 2 ${MPIEXEC_PREFLAGS}
                     $<TARGET_FILE:avwis_vwis_incremental_advance_contract> ${MPIEXEC_POSTFLAGS}
                     empty_rank=1)
        set_tests_properties(avwis_vwis_incremental_advance_contract_mpi_empty_rank PROPERTIES PROCESSORS 2)
    endif()
endif()

if (BUILD_TESTING)
    set(nasa_bump_channel_source
        tests/curvilinear/NasaBumpChannel.cpp
        tests/curvilinear/NasaBumpDiagnostics.cpp
        tests/curvilinear/NasaBumpWork.cpp)
    add_executable(avwis_nasa_bump_channel ${nasa_bump_channel_source})
    target_link_libraries(avwis_nasa_bump_channel PRIVATE avwis_general_run_io avwis_legacy_grid)
    if (AMReX_CUDA)
        set_source_files_properties(${nasa_bump_channel_source} PROPERTIES LANGUAGE CUDA)
        set_target_properties(avwis_nasa_bump_channel PROPERTIES
            CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON CUDA_RESOLVE_DEVICE_SYMBOLS ON)
    endif()
    # The Python audit contracts exercise fixtures with the selected interpreter.
    execute_process(COMMAND "${Python3_EXECUTABLE}" -B -c "import numpy"
                    RESULT_VARIABLE avwis_numpy_import_result OUTPUT_QUIET ERROR_QUIET)
    set(AVWIS_CHANNEL_DNS_REFINEMENT_MANIFEST "" CACHE FILEPATH
        "Optional manifest of coarse and fine production channel reports and samples for an offline DNS audit")
    if (avwis_numpy_import_result STREQUAL "0")
        add_test(NAME avwis_vwis_turbulent_channel_time_contract
                 COMMAND "${Python3_EXECUTABLE}" -B
                         "${CMAKE_CURRENT_SOURCE_DIR}/tests/vwis_turbulent_channel_time_test.py")
        add_test(NAME avwis_turbulent_channel_dns_contract
                 COMMAND "${Python3_EXECUTABLE}" -B "${CMAKE_CURRENT_SOURCE_DIR}/tests/turbulent_channel_dns_test.py")
        set_tests_properties(avwis_turbulent_channel_dns_contract PROPERTIES TIMEOUT 60)
        add_test(NAME avwis_turbulent_channel_spectrum_contract
                 COMMAND "${Python3_EXECUTABLE}" -B "${CMAKE_CURRENT_SOURCE_DIR}/tests/turbulent_channel_spectrum_test.py")
        set_tests_properties(avwis_turbulent_channel_spectrum_contract PROPERTIES TIMEOUT 60)
        add_test(NAME avwis_vwis_turbulent_channel_dns_contract
                 COMMAND "${Python3_EXECUTABLE}" -B "${CMAKE_CURRENT_SOURCE_DIR}/tests/vwis_turbulent_channel_dns_test.py")
        set_tests_properties(avwis_vwis_turbulent_channel_dns_contract PROPERTIES TIMEOUT 60)
        if (AVWIS_CHANNEL_DNS_REFINEMENT_MANIFEST)
            add_test(NAME avwis_turbulent_channel_dns_refinement
                     COMMAND "${Python3_EXECUTABLE}" -B
                         "${CMAKE_CURRENT_SOURCE_DIR}/tests/turbulent_channel_dns_refinement.py"
                         --manifest "${AVWIS_CHANNEL_DNS_REFINEMENT_MANIFEST}"
                         --output "${CMAKE_CURRENT_BINARY_DIR}/turbulent_channel_dns_refinement.json")
            set_tests_properties(avwis_turbulent_channel_dns_refinement PROPERTIES TIMEOUT 180)
        endif()
        add_test(NAME avwis_vwis_time_series_contract
                 COMMAND "${Python3_EXECUTABLE}" -B "${CMAKE_CURRENT_SOURCE_DIR}/tests/vwis_time_series_audit_test.py")
        add_test(NAME avwis_vwis_time_physical_restart_contract
                 COMMAND "${Python3_EXECUTABLE}" -B "${CMAKE_CURRENT_SOURCE_DIR}/tests/vwis_time_physical_restart_test.py")
        add_test(NAME avwis_vwis_time_refinement_contract
                 COMMAND "${Python3_EXECUTABLE}" -B "${CMAKE_CURRENT_SOURCE_DIR}/tests/vwis_time_refinement_test.py")
        if (Eigen3_FOUND AND NOT AMReX_MPI AND NOT AMReX_CUDA AND NOT AMReX_HIP AND NOT AMReX_SYCL)
            add_test(NAME avwis_vwis_time_refinement
                     COMMAND "${Python3_EXECUTABLE}" -B "${CMAKE_CURRENT_SOURCE_DIR}/tests/vwis_time_refinement.py"
                         --exe $<TARGET_FILE:avwis_general_flow> --levels 3 --preconditioner normal_ldlt
                         --work "${CMAKE_CURRENT_BINARY_DIR}/vwis_time_refinement")
            set_tests_properties(avwis_vwis_time_refinement PROPERTIES TIMEOUT 180)
        endif()
        if (NOT AMReX_MPI AND NOT AMReX_CUDA AND NOT AMReX_HIP AND NOT AMReX_SYCL)
            foreach(les_time_model IN ITEMS smagorinsky dynamic)
                set(les_time_test avwis_vwis_time_refinement_implicit_${les_time_model})
                add_test(NAME ${les_time_test}
                         COMMAND "${Python3_EXECUTABLE}" -B "${CMAKE_CURRENT_SOURCE_DIR}/tests/vwis_time_refinement.py"
                                 --exe $<TARGET_FILE:avwis_general_flow> --levels 3
                                 --les-time implicit --les-wall mixing_length --les-model ${les_time_model}
                                 --preconditioner geometric_mg
                                 --work "${CMAKE_CURRENT_BINARY_DIR}/${les_time_test}")
                set_tests_properties(${les_time_test} PROPERTIES TIMEOUT 600 RUN_SERIAL TRUE)
            endforeach()
        endif()
        add_test(NAME avwis_native_time_oracle_contract
                 COMMAND "${Python3_EXECUTABLE}" -B "${CMAKE_CURRENT_SOURCE_DIR}/tests/legacy_replay/native_time_test.py")
        add_test(NAME avwis_native_les_oracle_contract
                 COMMAND "${Python3_EXECUTABLE}" -B "${CMAKE_CURRENT_SOURCE_DIR}/tests/legacy_replay/native_les_test.py")
        add_test(NAME avwis_native_pressure_increment_contract
                 COMMAND "${Python3_EXECUTABLE}" -B "${CMAKE_CURRENT_SOURCE_DIR}/tests/legacy_replay/native_pressure_increment_test.py")
        add_test(NAME avwis_native_time_oracle_snapshots_contract
                 COMMAND "${Python3_EXECUTABLE}" -B "${CMAKE_CURRENT_SOURCE_DIR}/tests/legacy_replay/native_time_snapshots_test.py")
    elseif (AVWIS_CHANNEL_DNS_REFINEMENT_MANIFEST)
        message(STATUS "Skipping the requested turbulent-channel DNS refinement audit: Python NumPy is unavailable")
    endif()
    add_test(NAME avwis_les_flow_audit
             COMMAND ${Python3_EXECUTABLE} -B "${CMAKE_CURRENT_SOURCE_DIR}/tests/les_flow_audit.py"
                 --flow $<TARGET_FILE:avwis_general_flow> --channel $<TARGET_FILE:avwis_nasa_bump_channel>
                 --work "${CMAKE_CURRENT_BINARY_DIR}/les_flow_audit")
    set_tests_properties(avwis_les_flow_audit PROPERTIES TIMEOUT 180)
    if (AMReX_MPI)
        add_test(NAME avwis_les_flow_audit_mpi
                 COMMAND ${Python3_EXECUTABLE} -B "${CMAKE_CURRENT_SOURCE_DIR}/tests/les_flow_audit.py"
                     --flow $<TARGET_FILE:avwis_general_flow> --channel $<TARGET_FILE:avwis_nasa_bump_channel>
                     --work "${CMAKE_CURRENT_BINARY_DIR}/les_flow_audit_mpi"
                     --mpi-exec "${MPIEXEC_EXECUTABLE}" --ranks 2)
        set_tests_properties(avwis_les_flow_audit_mpi PROPERTIES TIMEOUT 180 PROCESSORS 2)
    endif()
    add_test(NAME avwis_les_controls_audit
             COMMAND ${Python3_EXECUTABLE} -B "${CMAKE_CURRENT_SOURCE_DIR}/tests/les_controls_audit.py"
                 --flow $<TARGET_FILE:avwis_general_flow> --channel $<TARGET_FILE:avwis_nasa_bump_channel>
                 --work "${CMAKE_CURRENT_BINARY_DIR}/les_controls_audit")
    set_tests_properties(avwis_les_controls_audit PROPERTIES TIMEOUT 180)
    if (AMReX_MPI)
        add_test(NAME avwis_les_controls_audit_mpi
                 COMMAND ${Python3_EXECUTABLE} -B "${CMAKE_CURRENT_SOURCE_DIR}/tests/les_controls_audit.py"
                     --flow $<TARGET_FILE:avwis_general_flow> --channel $<TARGET_FILE:avwis_nasa_bump_channel>
                     --work "${CMAKE_CURRENT_BINARY_DIR}/les_controls_audit_mpi"
                     --mpi-exec "${MPIEXEC_EXECUTABLE}" --ranks 2)
        set_tests_properties(avwis_les_controls_audit_mpi PROPERTIES TIMEOUT 180 PROCESSORS 2)
    endif()
    add_test(NAME avwis_vwis_time_restart_audit
             COMMAND ${Python3_EXECUTABLE} -B "${CMAKE_CURRENT_SOURCE_DIR}/tests/vwis_time_restart_audit.py"
                 --flow $<TARGET_FILE:avwis_general_flow> --channel $<TARGET_FILE:avwis_nasa_bump_channel>
                 --work "${CMAKE_CURRENT_BINARY_DIR}/vwis_time_restart_audit")
    set_tests_properties(avwis_vwis_time_restart_audit PROPERTIES TIMEOUT 300)
    if (AMReX_MPI)
        add_test(NAME avwis_vwis_time_restart_audit_mpi
                 COMMAND ${Python3_EXECUTABLE} -B "${CMAKE_CURRENT_SOURCE_DIR}/tests/vwis_time_restart_audit.py"
                     --flow $<TARGET_FILE:avwis_general_flow> --channel $<TARGET_FILE:avwis_nasa_bump_channel>
                     --work "${CMAKE_CURRENT_BINARY_DIR}/vwis_time_restart_audit_mpi"
                     --mpi-exec "${MPIEXEC_EXECUTABLE}" --ranks 2)
        set_tests_properties(avwis_vwis_time_restart_audit_mpi PROPERTIES TIMEOUT 300 PROCESSORS 2)
    endif()
    add_test(NAME avwis_nasa_bump_channel_incremental
             COMMAND avwis_nasa_bump_channel analytic_fixture=1 vwis_stencil=1 vwis_incremental=1
                     dt=0.0002 viscosity=0.01 steps=3 box_size=4
                     report=${CMAKE_CURRENT_BINARY_DIR}/nasa_bump_channel_incremental.json)
    add_test(NAME avwis_nasa_bump_channel_compact
             COMMAND avwis_nasa_bump_channel analytic_fixture=1 compact_report=1 vwis_stencil=1
                     dt=0.0002 viscosity=0.01 steps=3 box_size=3
                     report=${CMAKE_CURRENT_BINARY_DIR}/nasa_bump_channel_compact.json)
    add_test(NAME avwis_nasa_bump_channel_geometric_mg
             COMMAND avwis_nasa_bump_channel analytic_fixture=1 compact_report=1 vwis_stencil=1
                     vwis_incremental=1 pressure_preconditioner=geometric_mg
                     dt=0.0002 viscosity=0.01 steps=3 box_size=3
                     report=${CMAKE_CURRENT_BINARY_DIR}/nasa_bump_channel_geometric_mg.json)
    set_tests_properties(avwis_nasa_bump_channel_geometric_mg PROPERTIES TIMEOUT 180)
    foreach(incremental IN ITEMS 0 1)
        add_test(NAME avwis_nasa_bump_channel_work_${incremental}
                 COMMAND avwis_nasa_bump_channel analytic_fixture=1 compact_report=1 vwis_stencil=1
                         audit_discrete_work=1 vwis_incremental=${incremental} snapshot_interval=2
                         dt=0.0002 viscosity=0.01 steps=5 box_size=3
                         report=${CMAKE_CURRENT_BINARY_DIR}/nasa_bump_channel_work_${incremental}.json)
    endforeach()
    add_test(NAME avwis_nasa_bump_channel_invalid_faces
             COMMAND avwis_nasa_bump_channel analytic_fixture=1 compact_report=1
                     dt=0.0002 viscosity=0.01 steps=3 box_size=3
                     initial_faces=${CMAKE_CURRENT_SOURCE_DIR}/tests/legacy_snes/bcs.dat
                     report=${CMAKE_CURRENT_BINARY_DIR}/nasa_bump_channel_invalid_faces.json)
    set_tests_properties(avwis_nasa_bump_channel_invalid_faces PROPERTIES
                         PASS_REGULAR_EXPRESSION "invalid shared initial face file")
    if (AMReX_MPI)
        add_test(NAME avwis_nasa_bump_channel_compact_mpi
                 COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 2 ${MPIEXEC_PREFLAGS}
                         $<TARGET_FILE:avwis_nasa_bump_channel> ${MPIEXEC_POSTFLAGS}
                         analytic_fixture=1 compact_report=1 vwis_stencil=1 vwis_incremental=1
                         dt=0.0002 viscosity=0.01 steps=3 box_size=3
                         report=${CMAKE_CURRENT_BINARY_DIR}/nasa_bump_channel_compact_mpi.json)
        set_tests_properties(avwis_nasa_bump_channel_compact_mpi PROPERTIES PROCESSORS 2)
    endif()
endif()

if (BUILD_TESTING)
    set(compatible_advance_test tests/curvilinear/CompatibleAdvanceContract.cpp)
    add_executable(avwis_compatible_advance_contract ${compatible_advance_test})
    target_link_libraries(avwis_compatible_advance_contract PRIVATE avwis_general_advance avwis_legacy_grid)
    if (AMReX_CUDA)
        set_source_files_properties(${compatible_advance_test} PROPERTIES LANGUAGE CUDA)
        set_target_properties(avwis_compatible_advance_contract PROPERTIES
            CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON CUDA_RESOLVE_DEVICE_SYMBOLS ON)
    endif()
    add_test(NAME avwis_compatible_advance_contract
             COMMAND avwis_compatible_advance_contract test.checkerboard=1 test.rollback=1 test.ranks=1)
    set_tests_properties(avwis_compatible_advance_contract PROPERTIES TIMEOUT 300)
    add_test(NAME avwis_compatible_advance_geometric_mg
             COMMAND avwis_compatible_advance_contract test.pressure_method=geometric_mg
                     test.checkerboard=1 test.rollback=1 test.ranks=1)
    add_test(NAME avwis_compatible_advance_geometric_mg_rebuild
             COMMAND avwis_compatible_advance_contract test.pressure_method=geometric_mg
                     test.reuse_pressure_preconditioner=0 test.n=6 test.steps=3 test.ranks=1)
    set_tests_properties(avwis_compatible_advance_geometric_mg avwis_compatible_advance_geometric_mg_rebuild
                         PROPERTIES TIMEOUT 300)
    if (AMReX_MPI)
        add_test(NAME avwis_compatible_advance_contract_mpi
                 COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 2 ${MPIEXEC_PREFLAGS}
                         $<TARGET_FILE:avwis_compatible_advance_contract> ${MPIEXEC_POSTFLAGS}
                         test.checkerboard=1 test.rollback=1 test.ranks=2)
        set_tests_properties(avwis_compatible_advance_contract_mpi PROPERTIES TIMEOUT 300 PROCESSORS 2)
        add_test(NAME avwis_compatible_advance_geometric_mg_mpi
                 COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 2 ${MPIEXEC_PREFLAGS}
                         $<TARGET_FILE:avwis_compatible_advance_contract> ${MPIEXEC_POSTFLAGS}
                         test.pressure_method=geometric_mg test.checkerboard=1 test.rollback=1 test.ranks=2)
        set_tests_properties(avwis_compatible_advance_geometric_mg_mpi PROPERTIES TIMEOUT 300 PROCESSORS 2)
    endif()
    if (NOT AMReX_MPI AND NOT AMReX_CUDA)
        add_test(NAME avwis_compatible_advance_audit
                 COMMAND ${Python3_EXECUTABLE} -B ${CMAKE_CURRENT_SOURCE_DIR}/tests/compatible_advance_audit.py
                         --exe $<TARGET_FILE:avwis_compatible_advance_contract>
                         --work ${CMAKE_CURRENT_BINARY_DIR}/compatible_advance_audit --space)
        set_tests_properties(avwis_compatible_advance_audit PROPERTIES TIMEOUT 900)
        add_test(NAME avwis_compatible_restart_audit
                 COMMAND ${Python3_EXECUTABLE} -B ${CMAKE_CURRENT_SOURCE_DIR}/tests/general_restart_audit.py
                         --exe $<TARGET_FILE:avwis_general_flow>
                         --work ${CMAKE_CURRENT_BINARY_DIR}/compatible_restart_audit --local-conservation)
        set_tests_properties(avwis_compatible_restart_audit PROPERTIES TIMEOUT 300)
    endif()
endif()
