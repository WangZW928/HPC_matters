# General-flow channel fixture and offline flow, LES, and channel audits.
include(cmake/TestHelpers.cmake)

avwis_add_test_executable(avwis_nasa_bump_channel
    SOURCES
        tests/curvilinear/NasaBumpChannel.cpp
        tests/curvilinear/NasaBumpDiagnostics.cpp
        tests/curvilinear/NasaBumpWork.cpp
    LIBRARIES avwis_general_run_io avwis_legacy_grid)
# The Python audit contracts exercise fixtures with the selected interpreter.
execute_process(COMMAND "${Python3_EXECUTABLE}" -B -c "import numpy"
                RESULT_VARIABLE avwis_numpy_import_result OUTPUT_QUIET ERROR_QUIET)
set(AVWIS_CHANNEL_DNS_REFINEMENT_MANIFEST "" CACHE FILEPATH
    "Optional manifest of coarse and fine production channel reports and samples for an offline DNS audit")
if (avwis_numpy_import_result STREQUAL "0")
    avwis_add_python_test(avwis_vwis_turbulent_channel_time_contract vwis_turbulent_channel_time_test.py)
    avwis_add_python_test(avwis_turbulent_channel_dns_contract turbulent_channel_dns_test.py)
    set_tests_properties(avwis_turbulent_channel_dns_contract PROPERTIES TIMEOUT 60)
    avwis_add_python_test(avwis_turbulent_channel_spectrum_contract turbulent_channel_spectrum_test.py)
    set_tests_properties(avwis_turbulent_channel_spectrum_contract PROPERTIES TIMEOUT 60)
    avwis_add_python_test(avwis_vwis_turbulent_channel_dns_contract vwis_turbulent_channel_dns_test.py)
    set_tests_properties(avwis_vwis_turbulent_channel_dns_contract PROPERTIES TIMEOUT 60)
    if (AVWIS_CHANNEL_DNS_REFINEMENT_MANIFEST)
        add_test(NAME avwis_turbulent_channel_dns_refinement
                 COMMAND "${Python3_EXECUTABLE}" -B
                     "${CMAKE_CURRENT_SOURCE_DIR}/tests/turbulent_channel_dns_refinement.py"
                     --manifest "${AVWIS_CHANNEL_DNS_REFINEMENT_MANIFEST}"
                     --output "${CMAKE_CURRENT_BINARY_DIR}/turbulent_channel_dns_refinement.json")
        set_tests_properties(avwis_turbulent_channel_dns_refinement PROPERTIES TIMEOUT 180)
    endif()
    avwis_add_python_test(avwis_vwis_time_series_contract vwis_time_series_audit_test.py)
    avwis_add_python_test(avwis_vwis_time_physical_restart_contract vwis_time_physical_restart_test.py)
    avwis_add_python_test(avwis_vwis_time_refinement_contract vwis_time_refinement_test.py)
    if (Eigen3_FOUND AND NOT AMReX_MPI AND NOT AMReX_CUDA AND NOT AMReX_HIP AND NOT AMReX_SYCL)
        avwis_add_python_test(avwis_vwis_time_refinement vwis_time_refinement.py
            --exe $<TARGET_FILE:avwis_general_flow> --levels 3 --preconditioner normal_ldlt
            --work "${CMAKE_CURRENT_BINARY_DIR}/vwis_time_refinement")
        set_tests_properties(avwis_vwis_time_refinement PROPERTIES TIMEOUT 180)
    endif()
    if (NOT AMReX_MPI AND NOT AMReX_CUDA AND NOT AMReX_HIP AND NOT AMReX_SYCL)
        foreach(les_time_model IN ITEMS smagorinsky dynamic)
            set(les_time_test avwis_vwis_time_refinement_implicit_${les_time_model})
            avwis_add_python_test(${les_time_test} vwis_time_refinement.py
                --exe $<TARGET_FILE:avwis_general_flow> --levels 3
                --les-time implicit --les-wall mixing_length --les-model ${les_time_model}
                --preconditioner geometric_mg
                --work "${CMAKE_CURRENT_BINARY_DIR}/${les_time_test}")
            set_tests_properties(${les_time_test} PROPERTIES TIMEOUT 600 RUN_SERIAL TRUE)
        endforeach()
    endif()
    avwis_add_python_test(avwis_native_time_oracle_contract legacy_replay/native_time_test.py)
    avwis_add_python_test(avwis_native_les_oracle_contract legacy_replay/native_les_test.py)
    avwis_add_python_test(avwis_native_pressure_increment_contract legacy_replay/native_pressure_increment_test.py)
    avwis_add_python_test(avwis_native_time_oracle_snapshots_contract legacy_replay/native_time_snapshots_test.py)
elseif (AVWIS_CHANNEL_DNS_REFINEMENT_MANIFEST)
    message(STATUS "Skipping the requested turbulent-channel DNS refinement audit: Python NumPy is unavailable")
endif()
avwis_add_python_test(avwis_les_flow_audit les_flow_audit.py
    --flow $<TARGET_FILE:avwis_general_flow> --channel $<TARGET_FILE:avwis_nasa_bump_channel>
    --work "${CMAKE_CURRENT_BINARY_DIR}/les_flow_audit")
set_tests_properties(avwis_les_flow_audit PROPERTIES TIMEOUT 180)
if (AMReX_MPI)
    avwis_add_python_test(avwis_les_flow_audit_mpi les_flow_audit.py
        --flow $<TARGET_FILE:avwis_general_flow> --channel $<TARGET_FILE:avwis_nasa_bump_channel>
        --work "${CMAKE_CURRENT_BINARY_DIR}/les_flow_audit_mpi"
        --mpi-exec "${MPIEXEC_EXECUTABLE}" --ranks 2)
    set_tests_properties(avwis_les_flow_audit_mpi PROPERTIES TIMEOUT 180 PROCESSORS 2)
endif()
avwis_add_python_test(avwis_les_controls_audit les_controls_audit.py
    --flow $<TARGET_FILE:avwis_general_flow> --channel $<TARGET_FILE:avwis_nasa_bump_channel>
    --work "${CMAKE_CURRENT_BINARY_DIR}/les_controls_audit")
set_tests_properties(avwis_les_controls_audit PROPERTIES TIMEOUT 180)
if (AMReX_MPI)
    avwis_add_python_test(avwis_les_controls_audit_mpi les_controls_audit.py
        --flow $<TARGET_FILE:avwis_general_flow> --channel $<TARGET_FILE:avwis_nasa_bump_channel>
        --work "${CMAKE_CURRENT_BINARY_DIR}/les_controls_audit_mpi"
        --mpi-exec "${MPIEXEC_EXECUTABLE}" --ranks 2)
    set_tests_properties(avwis_les_controls_audit_mpi PROPERTIES TIMEOUT 180 PROCESSORS 2)
endif()
avwis_add_python_test(avwis_vwis_time_restart_audit vwis_time_restart_audit.py
    --flow $<TARGET_FILE:avwis_general_flow> --channel $<TARGET_FILE:avwis_nasa_bump_channel>
    --work "${CMAKE_CURRENT_BINARY_DIR}/vwis_time_restart_audit")
set_tests_properties(avwis_vwis_time_restart_audit PROPERTIES TIMEOUT 300)
if (AMReX_MPI)
    avwis_add_python_test(avwis_vwis_time_restart_audit_mpi vwis_time_restart_audit.py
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
    avwis_add_mpi_test(avwis_nasa_bump_channel_compact_mpi avwis_nasa_bump_channel 2
        analytic_fixture=1 compact_report=1 vwis_stencil=1 vwis_incremental=1
        dt=0.0002 viscosity=0.01 steps=3 box_size=3
        report=${CMAKE_CURRENT_BINARY_DIR}/nasa_bump_channel_compact_mpi.json)
    set_tests_properties(avwis_nasa_bump_channel_compact_mpi PROPERTIES PROCESSORS 2)
endif()
