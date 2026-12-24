# Geometry, general-flow, pressure, and curvilinear solver contracts.
include(cmake/TestHelpers.cmake)

avwis_add_test_executable(avwis_metric_identity_contract
    SOURCES tests/curvilinear/MetricIdentityContract.cpp
    LIBRARIES avwis_metric AMReX::amrex)
target_compile_features(avwis_metric_identity_contract PRIVATE cxx_std_17)
add_test(NAME avwis_p5_metric_identity_contract COMMAND avwis_metric_identity_contract)
avwis_add_test_executable(avwis_metric_identity_adapter_contract
    SOURCES tests/curvilinear/MetricIdentityAdapterContract.cpp
    LIBRARIES avwis_metric AMReX::amrex)
target_compile_features(avwis_metric_identity_adapter_contract PRIVATE cxx_std_17)
add_test(NAME avwis_p5_metric_identity_adapter_contract
         COMMAND avwis_metric_identity_adapter_contract)
avwis_add_test_executable(avwis_metric_analytic_orthogonal_contract
    SOURCES tests/curvilinear/MetricAnalyticOrthogonalContract.cpp
    LIBRARIES avwis_metric AMReX::amrex)
target_compile_features(avwis_metric_analytic_orthogonal_contract PRIVATE cxx_std_17)
add_test(NAME avwis_p5_metric_analytic_orthogonal_contract
         COMMAND avwis_metric_analytic_orthogonal_contract)
avwis_add_test_executable(avwis_metric_orthogonal_operator_contract
    SOURCES tests/curvilinear/MetricOrthogonalOperatorContract.cpp
    LIBRARIES avwis_metric AMReX::amrex)
target_compile_features(avwis_metric_orthogonal_operator_contract PRIVATE cxx_std_17)
add_test(NAME avwis_p5_metric_orthogonal_operator_contract
         COMMAND avwis_metric_orthogonal_operator_contract)

avwis_add_test_executable(avwis_general_pressure_operator_contract
    SOURCES tests/curvilinear/GeneralPressureOperatorContract.cpp
    LIBRARIES avwis_general_pressure_operator)
add_test(NAME avwis_general_pressure_operator_contract
         COMMAND avwis_general_pressure_operator_contract)
if (AMReX_MPI)
    avwis_add_mpi_test(avwis_general_pressure_operator_contract_mpi avwis_general_pressure_operator_contract 2)
endif()

avwis_add_test_executable(avwis_general_pressure_solve_contract
    SOURCES tests/curvilinear/GeneralPressureSolveContract.cpp
    LIBRARIES avwis_general_pressure_solve)
add_test(NAME avwis_general_pressure_solve_contract COMMAND avwis_general_pressure_solve_contract)
add_test(NAME avwis_general_pressure_solve_geometric_mg_contract
         COMMAND avwis_general_pressure_solve_contract avwis.pressure_preconditioner=geometric_mg)
set_tests_properties(avwis_general_pressure_solve_geometric_mg_contract PROPERTIES TIMEOUT 180)

avwis_add_test_executable(avwis_general_pressure_geometric_mg_contract
    SOURCES tests/curvilinear/GeneralPressureMGContract.cpp
    LIBRARIES avwis_general_pressure_solve avwis_metric)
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
    avwis_add_mpi_test(avwis_general_pressure_solve_contract_mpi avwis_general_pressure_solve_contract 2)
    avwis_add_mpi_test(avwis_general_pressure_solve_geometric_mg_contract_mpi avwis_general_pressure_solve_contract 2
        avwis.pressure_preconditioner=geometric_mg)
    set_tests_properties(avwis_general_pressure_solve_geometric_mg_contract_mpi PROPERTIES
        PROCESSORS 2 TIMEOUT 180)
    avwis_add_mpi_test(avwis_general_pressure_geometric_mg_mpi avwis_general_pressure_geometric_mg_contract 2
        expected_ranks=2)
    set_tests_properties(avwis_general_pressure_geometric_mg_mpi PROPERTIES PROCESSORS 2 TIMEOUT 180)
    avwis_add_mpi_test(avwis_general_pressure_geometric_mg_mpi_empty_rank avwis_general_pressure_geometric_mg_contract 4
        expected_ranks=4 empty_rank=1)
    set_tests_properties(avwis_general_pressure_geometric_mg_mpi_empty_rank PROPERTIES
        PROCESSORS 4 TIMEOUT 180)
    if (Eigen3_FOUND)
        avwis_add_mpi_test(avwis_general_pressure_solve_normal_ldlt_contract_mpi avwis_general_pressure_solve_contract 2
            avwis.pressure_preconditioner=normal_ldlt)
        set_tests_properties(avwis_general_pressure_solve_normal_ldlt_contract_mpi PROPERTIES
            RESOURCE_LOCK avwis_normal_ldlt_factor PROCESSORS 2)
    endif()
endif()

avwis_add_test_executable(avwis_general_velocity_boundary_contract
    SOURCES tests/curvilinear/GeneralVelocityBoundaryContract.cpp
    LIBRARIES avwis_general_velocity_boundary avwis_general_pressure_solve)
add_test(NAME avwis_general_velocity_boundary_contract COMMAND avwis_general_velocity_boundary_contract)
if (AMReX_MPI)
    avwis_add_mpi_test(avwis_general_velocity_boundary_contract_mpi avwis_general_velocity_boundary_contract 2)
endif()

avwis_add_test_executable(avwis_general_momentum_contract
    SOURCES tests/curvilinear/GeneralMomentumContract.cpp
    LIBRARIES avwis_general_advance)
avwis_add_test_executable(avwis_les_contract
    SOURCES tests/curvilinear/LESContract.cpp
    LIBRARIES avwis_general_advance avwis_metric)
add_test(NAME avwis_les_contract COMMAND avwis_les_contract)
if (AMReX_MPI)
    avwis_add_mpi_test(avwis_les_contract_mpi avwis_les_contract 2)
    set_tests_properties(avwis_les_contract_mpi PROPERTIES PROCESSORS 2)
endif()
add_test(NAME avwis_general_momentum_contract COMMAND avwis_general_momentum_contract)
avwis_add_python_test(avwis_general_flow_audit general_flow_audit.py
    --exe $<TARGET_FILE:avwis_general_flow> --work ${CMAKE_CURRENT_BINARY_DIR}/general_flow_audit)
set_tests_properties(avwis_general_flow_audit PROPERTIES TIMEOUT 1200)
avwis_add_python_test(avwis_general_flow_energy_audit general_flow_audit.py
    --exe $<TARGET_FILE:avwis_general_flow> --energy-constraint
    --work ${CMAKE_CURRENT_BINARY_DIR}/general_flow_energy_audit)
set_tests_properties(avwis_general_flow_energy_audit PROPERTIES TIMEOUT 1200)
if (AMReX_MPI)
    avwis_add_mpi_test(avwis_general_momentum_contract_mpi avwis_general_momentum_contract 2)
    avwis_add_python_test(avwis_general_flow_audit_mpi general_flow_audit.py
        --exe $<TARGET_FILE:avwis_general_flow>
        --work ${CMAKE_CURRENT_BINARY_DIR}/general_flow_audit_mpi
        --mpi-exec ${MPIEXEC_EXECUTABLE} --ranks 2)
    set_tests_properties(avwis_general_flow_audit_mpi PROPERTIES TIMEOUT 1200 PROCESSORS 2)
endif()

avwis_add_test_executable(avwis_general_advance_outlet_contract
    SOURCES tests/curvilinear/GeneralAdvanceOutletContract.cpp
    LIBRARIES avwis_general_advance)
add_test(NAME avwis_general_advance_outlet_contract COMMAND avwis_general_advance_outlet_contract)
if (AMReX_MPI)
    avwis_add_mpi_test(avwis_general_advance_outlet_contract_mpi avwis_general_advance_outlet_contract 2)
endif()

avwis_add_test_executable(avwis_legacy_grid_contract
    SOURCES tests/curvilinear/LegacyGridContract.cpp
    LIBRARIES avwis_legacy_grid)
add_test(NAME avwis_legacy_grid_contract COMMAND avwis_legacy_grid_contract
         ${CMAKE_CURRENT_BINARY_DIR}/legacy_grid_fixture)
if (AMReX_MPI)
    avwis_add_mpi_test(avwis_legacy_grid_contract_mpi avwis_legacy_grid_contract 2
        ${CMAKE_CURRENT_BINARY_DIR}/legacy_grid_fixture_mpi)
endif()

avwis_add_test_executable(avwis_general_flow_mms
    SOURCES tests/curvilinear/GeneralFlowMMS.cpp
    LIBRARIES avwis_general_advance avwis_metric)

set(general_mms_backend CPU)
if (AMReX_CUDA)
    set(general_mms_backend CUDA)
endif()
avwis_add_python_test(avwis_general_flow_space_convergence general_flow_mms_audit.py
    --exe $<TARGET_FILE:avwis_general_flow_mms> --backend ${general_mms_backend})
set_tests_properties(avwis_general_flow_space_convergence PROPERTIES TIMEOUT 600)
if (AMReX_MPI)
    set(general_mms_mpi_postflags)
    foreach(flag IN LISTS MPIEXEC_POSTFLAGS)
        list(APPEND general_mms_mpi_postflags "--mpi-postflag=${flag}")
    endforeach()
    avwis_add_python_test(avwis_general_flow_space_convergence_mpi general_flow_mms_audit.py
        --exe $<TARGET_FILE:avwis_general_flow_mms> --backend ${general_mms_backend}
        --ranks 2 ${general_mms_mpi_postflags}
        --launcher ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 2 ${MPIEXEC_PREFLAGS})
    set_tests_properties(avwis_general_flow_space_convergence_mpi PROPERTIES PROCESSORS 2 TIMEOUT 600)
endif()

avwis_add_python_test(avwis_general_restart_audit general_restart_audit.py
    --exe $<TARGET_FILE:avwis_general_flow> --work "${CMAKE_CURRENT_BINARY_DIR}/general_restart_audit")
set_tests_properties(avwis_general_restart_audit PROPERTIES TIMEOUT 300)
add_test(NAME avwis_general_flow_geometric_mg
         COMMAND avwis_general_flow avwis.steps=2 avwis.pressure_preconditioner=geometric_mg
                 avwis.verify_rollback=1
                 avwis.report_file=${CMAKE_CURRENT_BINARY_DIR}/general_flow_geometric_mg.json)
set_tests_properties(avwis_general_flow_geometric_mg PROPERTIES TIMEOUT 180)
if (AMReX_MPI)
    avwis_add_python_test(avwis_general_restart_audit_mpi general_restart_audit.py
        --exe $<TARGET_FILE:avwis_general_flow>
        --work "${CMAKE_CURRENT_BINARY_DIR}/general_restart_audit_mpi"
        --mpi-exec "${MPIEXEC_EXECUTABLE}" --ranks 2)
    set_tests_properties(avwis_general_restart_audit_mpi PROPERTIES TIMEOUT 300 PROCESSORS 2)
endif()

avwis_add_python_test(avwis_multiblock_flow_audit multiblock/audit.py
    --exe $<TARGET_FILE:avwis_general_flow> --work "${CMAKE_CURRENT_BINARY_DIR}/multiblock_audit")
set_tests_properties(avwis_multiblock_flow_audit PROPERTIES TIMEOUT 300)
if (AMReX_MPI)
    avwis_add_python_test(avwis_multiblock_flow_audit_mpi multiblock/audit.py
        --exe $<TARGET_FILE:avwis_general_flow>
        --work "${CMAKE_CURRENT_BINARY_DIR}/multiblock_audit_mpi"
        --mpi-exec "${MPIEXEC_EXECUTABLE}" --ranks 2)
    set_tests_properties(avwis_multiblock_flow_audit_mpi PROPERTIES TIMEOUT 300 PROCESSORS 2)
endif()

avwis_add_test_executable(avwis_legacy_taylor_green_replay
    SOURCES tests/curvilinear/LegacyTaylorGreenReplay.cpp
    LIBRARIES avwis_general_advance avwis_metric)

avwis_add_test_executable(avwis_nasa_bump_blocks
    SOURCES tests/curvilinear/NasaBumpBlocks.cpp
    LIBRARIES avwis_general_advance avwis_legacy_grid)

avwis_add_test_executable(avwis_warped_taylor_green
    SOURCES tests/curvilinear/WarpedTaylorGreen.cpp
    LIBRARIES avwis_general_advance avwis_metric)
add_test(NAME avwis_warped_taylor_green COMMAND avwis_warped_taylor_green)
set_tests_properties(avwis_warped_taylor_green PROPERTIES TIMEOUT 180)
add_test(NAME avwis_warped_taylor_green_geometric_mg
         COMMAND avwis_warped_taylor_green preconditioner=geometric_mg)
set_tests_properties(avwis_warped_taylor_green_geometric_mg PROPERTIES TIMEOUT 180)
if (AMReX_MPI)
    avwis_add_mpi_test(avwis_warped_taylor_green_mpi avwis_warped_taylor_green 2)
    set_tests_properties(avwis_warped_taylor_green_mpi PROPERTIES PROCESSORS 2 TIMEOUT 180)
endif()

get_target_property(general_pressure_public_definitions avwis_general_pressure_solve
                    INTERFACE_COMPILE_DEFINITIONS)
if (general_pressure_public_definitions MATCHES "AVWIS_HAVE_NORMAL_LDLT")
    add_test(NAME avwis_warped_taylor_green_normal_ldlt
             COMMAND avwis_warped_taylor_green preconditioner=normal_ldlt)
    set_tests_properties(avwis_warped_taylor_green_normal_ldlt PROPERTIES TIMEOUT 180)
    if (AMReX_MPI)
        avwis_add_mpi_test(avwis_warped_taylor_green_normal_ldlt_mpi avwis_warped_taylor_green 2
            preconditioner=normal_ldlt)
        set_tests_properties(avwis_warped_taylor_green_normal_ldlt_mpi
                             PROPERTIES PROCESSORS 2 TIMEOUT 180)
    endif()
endif()

if (AVWIS_ENABLE_BOOMERAMG)
    add_executable(avwis_general_pressure_boomer_amg_contract
                   tests/curvilinear/GeneralPressureBoomerAMGContract.cpp)
    target_link_libraries(avwis_general_pressure_boomer_amg_contract
                          PRIVATE avwis_general_pressure_solve avwis_metric)
    foreach(ranks IN ITEMS 2 4)
        set(test avwis_general_pressure_boomer_amg_mpi_${ranks})
        avwis_add_mpi_test(${test} avwis_general_pressure_boomer_amg_contract ${ranks})
        set_tests_properties(${test} PROPERTIES PROCESSORS ${ranks} TIMEOUT 180)
    endforeach()
    avwis_add_mpi_test(avwis_general_pressure_boomer_amg_mpi_empty_rank avwis_general_pressure_boomer_amg_contract 4
        empty_rank=1)
    set_tests_properties(avwis_general_pressure_boomer_amg_mpi_empty_rank
                         PROPERTIES PROCESSORS 4 TIMEOUT 180)
endif()

avwis_add_test_executable(avwis_vwis_incremental_advance_contract
    SOURCES tests/curvilinear/VWiSIncrementalAdvanceContract.cpp
    LIBRARIES avwis_general_advance)
add_test(NAME avwis_vwis_incremental_advance_contract COMMAND avwis_vwis_incremental_advance_contract)
if (AMReX_MPI)
    avwis_add_mpi_test(avwis_vwis_incremental_advance_contract_mpi avwis_vwis_incremental_advance_contract 2)
    set_tests_properties(avwis_vwis_incremental_advance_contract_mpi PROPERTIES PROCESSORS 2)
    avwis_add_mpi_test(avwis_vwis_incremental_advance_contract_mpi_empty_rank avwis_vwis_incremental_advance_contract 2
        empty_rank=1)
    set_tests_properties(avwis_vwis_incremental_advance_contract_mpi_empty_rank PROPERTIES PROCESSORS 2)
endif()

avwis_add_test_executable(avwis_compatible_advance_contract
    SOURCES tests/curvilinear/CompatibleAdvanceContract.cpp
    LIBRARIES avwis_general_advance avwis_legacy_grid)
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
    avwis_add_mpi_test(avwis_compatible_advance_contract_mpi avwis_compatible_advance_contract 2
        test.checkerboard=1 test.rollback=1 test.ranks=2)
    set_tests_properties(avwis_compatible_advance_contract_mpi PROPERTIES TIMEOUT 300 PROCESSORS 2)
    avwis_add_mpi_test(avwis_compatible_advance_geometric_mg_mpi avwis_compatible_advance_contract 2
        test.pressure_method=geometric_mg test.checkerboard=1 test.rollback=1 test.ranks=2)
    set_tests_properties(avwis_compatible_advance_geometric_mg_mpi PROPERTIES TIMEOUT 300 PROCESSORS 2)
endif()
if (NOT AMReX_MPI AND NOT AMReX_CUDA)
    avwis_add_python_test(avwis_compatible_advance_audit compatible_advance_audit.py
        --exe $<TARGET_FILE:avwis_compatible_advance_contract>
        --work ${CMAKE_CURRENT_BINARY_DIR}/compatible_advance_audit --space)
    set_tests_properties(avwis_compatible_advance_audit PROPERTIES TIMEOUT 900)
    avwis_add_python_test(avwis_compatible_restart_audit general_restart_audit.py
        --exe $<TARGET_FILE:avwis_general_flow>
        --work ${CMAKE_CURRENT_BINARY_DIR}/compatible_restart_audit --local-conservation)
    set_tests_properties(avwis_compatible_restart_audit PROPERTIES TIMEOUT 300)
endif()

avwis_add_test_executable(avwis_temporal_mms
    SOURCES tests/curvilinear/TemporalMMS.cpp
    LIBRARIES avwis_general_advance avwis_metric)
add_test(NAME avwis_temporal_mms COMMAND avwis_temporal_mms)
set_tests_properties(avwis_temporal_mms PROPERTIES TIMEOUT 300)
if (AMReX_MPI AND NOT AMReX_CUDA)
    avwis_add_mpi_test(avwis_temporal_mms_mpi avwis_temporal_mms 2)
    set_tests_properties(avwis_temporal_mms_mpi PROPERTIES TIMEOUT 300)
endif()
