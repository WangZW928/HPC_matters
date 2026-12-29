option(AVWIS_BUILD_IBM "Build the Cartesian immersed-boundary flow application and tests" ON)
if (NOT AVWIS_BUILD_IBM OR AMReX_HIP OR AMReX_SYCL OR NOT AMReX_PRECISION STREQUAL "DOUBLE")
    return()
endif()

set(AVWIS_IBM_SOURCES
    src/ibm/AVWiSIBSurface.cpp
    src/ibm/AVWiSIBSurfaceStats.cpp
    src/ibm/AVWiSIBSurfaceOutput.cpp
    src/ibm/AVWiSIBSurfaceObserver.cpp
    src/ibm/AVWiSIBProjection.cpp
    src/ibm/AVWiSIBMapped.cpp
    src/ibm/AVWiSIBMappedAdvance.cpp
    src/ibm/AVWiSIBMappedLoads.cpp
    src/ibm/AVWiSIBInterpolation.cpp
    src/ibm/AVWiSIBRegularInterpolation.cpp
    src/ibm/AVWiSIBRegularMomentum.cpp
    src/ibm/AVWiSIBRegularWall.cpp
    src/ibm/AVWiSIBOpenSweep.cpp
    src/ibm/AVWiSIBAdvance.cpp
    src/ibm/AVWiSIBMomentumBudget.cpp
    src/ibm/AVWiSIBReaction.cpp
    src/ibm/AVWiSIBRotorReaction.cpp
    src/ibm/AVWiSIBCheckpoint.cpp
    src/ibm/AVWiSIBLegacyFaceLoads.cpp
    src/ibm/AVWiSIBLoads.cpp)
option(AVWIS_IBM_TENSOR_PRESSURE "Enable the single-box CUDA pressure solver for actuator flows" ${AMReX_CUDA})
if (AVWIS_IBM_TENSOR_PRESSURE AND AMReX_CUDA)
    find_package(CUDAToolkit REQUIRED)
    list(APPEND AVWIS_IBM_SOURCES src/ibm/AVWiSIBTensorPressure.cpp)
endif()
add_library(avwis_ibm STATIC ${AVWIS_IBM_SOURCES})
if (AVWIS_IBM_TENSOR_PRESSURE AND AMReX_CUDA)
    target_link_libraries(avwis_ibm PRIVATE CUDA::cublas)
    target_compile_definitions(avwis_ibm PRIVATE AVWIS_USE_TENSOR_PRESSURE)
endif()
target_include_directories(avwis_ibm PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src/ibm)
target_link_libraries(avwis_ibm PUBLIC AMReX::amrex avwis_metric)
target_compile_features(avwis_ibm PUBLIC cxx_std_17)
avwis_enable_cuda(avwis_ibm DEVICE_LINK ${AVWIS_IBM_SOURCES})

set(ibm_application
    applications/ibm/AVWiSIBMFlow.cpp
    applications/ibm/AVWiSIBMCsv.cpp
    applications/ibm/AVWiSIBMInput.cpp
    applications/ibm/AVWiSIBMHistory.cpp)
add_executable(avwis_ibm_flow ${ibm_application})
target_link_libraries(avwis_ibm_flow PRIVATE avwis_ibm)
target_include_directories(avwis_ibm_flow PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/common)
avwis_enable_cuda(avwis_ibm_flow DEVICE_LINK ${ibm_application})

set(actuator_sources
    src/actuator/AVWiSActuatorModel.cpp
    src/actuator/AVWiSActuatorVortex.cpp
    src/actuator/AVWiSActuatorTransfer.cpp)
add_library(avwis_actuator STATIC ${actuator_sources})
target_include_directories(avwis_actuator PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src/actuator)
target_link_libraries(avwis_actuator PUBLIC avwis_ibm)
avwis_enable_cuda(avwis_actuator DEVICE_LINK ${actuator_sources})

set(actuator_application
    applications/actuator/AVWiSActuatorInput.cpp
    applications/actuator/AVWiSActuatorFlow.cpp)
add_executable(avwis_actuator_flow ${actuator_application})
target_include_directories(avwis_actuator_flow PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/common)
target_link_libraries(avwis_actuator_flow PRIVATE avwis_actuator)
avwis_enable_cuda(avwis_actuator_flow DEVICE_LINK ${actuator_application})

if (NOT AMReX_CUDA)
    add_executable(avwis_extract_plane applications/ibm/extract_plane.cpp)
    target_link_libraries(avwis_extract_plane PRIVATE AMReX::amrex)
    target_compile_features(avwis_extract_plane PRIVATE cxx_std_17)
endif()

if (BUILD_TESTING)
    add_custom_target(avwis_ibm_checks DEPENDS avwis_ibm_flow avwis_actuator_flow)
    function(avwis_ibm_test target source)
        add_executable(${target} ${source})
        add_dependencies(avwis_ibm_checks ${target})
        target_link_libraries(${target} PRIVATE avwis_ibm)
        avwis_enable_cuda(${target} DEVICE_LINK ${source})
        if (ARGC GREATER 2)
            add_test(NAME ${target} COMMAND ${ARGN})
        else()
            add_test(NAME ${target} COMMAND ${target})
        endif()
    endfunction()

    avwis_ibm_test(avwis_ibm_actuator_model tests/ibm/ActuatorModel.cpp)
    target_link_libraries(avwis_ibm_actuator_model PRIVATE avwis_actuator)
    avwis_ibm_test(avwis_ibm_actuator_transfer tests/ibm/ActuatorTransfer.cpp)
    target_link_libraries(avwis_ibm_actuator_transfer PRIVATE avwis_actuator)
    avwis_ibm_test(avwis_ibm_actuator_advance tests/ibm/ActuatorAdvance.cpp)
    if (AVWIS_IBM_TENSOR_PRESSURE AND AMReX_CUDA)
        avwis_ibm_test(avwis_ibm_tensor_pressure tests/ibm/TensorPressure.cpp)
        target_compile_definitions(avwis_ibm_tensor_pressure PRIVATE AVWIS_USE_TENSOR_PRESSURE)
        add_test(NAME avwis_ibm_actuator_tensor
            COMMAND ${Python3_EXECUTABLE} -B "${CMAKE_CURRENT_SOURCE_DIR}/tests/ibm/actuator_tensor_audit.py"
                --exe $<TARGET_FILE:avwis_actuator_flow> --work-root "${CMAKE_CURRENT_BINARY_DIR}")
        set_tests_properties(avwis_ibm_actuator_tensor PROPERTIES TIMEOUT 240)
    endif()
    avwis_ibm_test(avwis_ibm_actuator_vortex tests/ibm/ActuatorVortex.cpp)
    target_link_libraries(avwis_ibm_actuator_vortex PRIVATE avwis_actuator)
    add_test(NAME avwis_ibm_actuator_wake
        COMMAND ${Python3_EXECUTABLE} -B "${CMAKE_CURRENT_SOURCE_DIR}/tests/ibm/actuator_tip_audit.py"
            --exe $<TARGET_FILE:avwis_actuator_flow> --work-root "${CMAKE_CURRENT_BINARY_DIR}")
    set_tests_properties(avwis_ibm_actuator_wake PROPERTIES TIMEOUT 420)
    add_test(NAME avwis_ibm_actuator_flow
        COMMAND ${Python3_EXECUTABLE} -B "${CMAKE_CURRENT_SOURCE_DIR}/tests/ibm/actuator_audit.py"
            --exe $<TARGET_FILE:avwis_actuator_flow> --work-root "${CMAKE_CURRENT_BINARY_DIR}")
    set_tests_properties(avwis_ibm_actuator_flow PROPERTIES TIMEOUT 300)
    add_test(NAME avwis_ibm_actuator_bem
        COMMAND ${Python3_EXECUTABLE} -B "${CMAKE_CURRENT_SOURCE_DIR}/tests/ibm/actuator_bem.py"
            --self-test)
    add_test(NAME avwis_ibm_actuator_reference
        COMMAND ${Python3_EXECUTABLE} -B "${CMAKE_CURRENT_SOURCE_DIR}/tests/ibm/actuator_reference.py"
            --exe $<TARGET_FILE:avwis_actuator_flow> --work-root "${CMAKE_CURRENT_BINARY_DIR}")
    set_tests_properties(avwis_ibm_actuator_reference PROPERTIES TIMEOUT 420)

    if (NOT AMReX_CUDA AND NOT AMReX_MPI)
        # CPU writer for the native weak-coupling cylinder only.
        # joint_restart.py verifies the original PETSc run before conversion.
        add_executable(avwis_ibm_joint_checkpoint EXCLUDE_FROM_ALL tests/legacy_replay/JointCheckpoint.cpp)
        target_link_libraries(avwis_ibm_joint_checkpoint PRIVATE avwis_ibm)
        add_executable(avwis_ibm_threshold_probe tests/ibm/ThresholdProbe.cpp)
        add_dependencies(avwis_ibm_checks avwis_ibm_threshold_probe)
        target_link_libraries(avwis_ibm_threshold_probe PRIVATE avwis_ibm)
        add_test(NAME avwis_ibm_pressure_split
            COMMAND ${Python3_EXECUTABLE} -B "${CMAKE_CURRENT_SOURCE_DIR}/tests/ibm/threshold_probe.py"
                --exe $<TARGET_FILE:avwis_ibm_flow> --probe $<TARGET_FILE:avwis_ibm_threshold_probe>
                --work-root "${CMAKE_CURRENT_BINARY_DIR}")
        set_tests_properties(avwis_ibm_pressure_split PROPERTIES TIMEOUT 300)
    endif()

    avwis_ibm_test(avwis_ibm_surface tests/ibm/SurfaceTest.cpp)
    add_test(NAME avwis_ibm_ucd_transform
        COMMAND ${Python3_EXECUTABLE} -B "${CMAKE_CURRENT_SOURCE_DIR}/tests/ibm/ucd_transform_audit.py"
            --exe $<TARGET_FILE:avwis_ibm_flow> --work-root "${CMAKE_CURRENT_BINARY_DIR}")
    set_tests_properties(avwis_ibm_ucd_transform PROPERTIES TIMEOUT 600)
    avwis_ibm_test(avwis_ibm_surface_stats tests/ibm/SurfaceStatsTest.cpp)
    avwis_ibm_test(avwis_ibm_surface_output tests/ibm/SurfaceOutputTest.cpp
        ${Python3_EXECUTABLE} -B "${CMAKE_CURRENT_SOURCE_DIR}/tests/ibm/surface_output_audit.py"
        --exe $<TARGET_FILE:avwis_ibm_surface_output> --work-root "${CMAKE_CURRENT_BINARY_DIR}")
    avwis_ibm_test(avwis_ibm_surface_history tests/ibm/SurfaceHistoryTest.cpp)
    add_test(NAME avwis_ibm_surface_flow
        COMMAND ${Python3_EXECUTABLE} -B "${CMAKE_CURRENT_SOURCE_DIR}/tests/ibm/surface_flow_audit.py"
        --exe $<TARGET_FILE:avwis_ibm_flow> --work-root "${CMAKE_CURRENT_BINARY_DIR}")
    add_test(NAME avwis_ibm_surface_restart
        COMMAND ${Python3_EXECUTABLE} -B "${CMAKE_CURRENT_SOURCE_DIR}/tests/ibm/surface_restart.py"
        --exe $<TARGET_FILE:avwis_ibm_flow> --work-root "${CMAKE_CURRENT_BINARY_DIR}" --full)
    set_tests_properties(avwis_ibm_surface_flow avwis_ibm_surface_restart PROPERTIES TIMEOUT 600)
    avwis_ibm_test(avwis_ibm_projection tests/ibm/ProjectionTest.cpp)
    avwis_ibm_test(avwis_ibm_regular_projection tests/ibm/RegularProjectionTest.cpp)
    avwis_ibm_test(avwis_ibm_wall_stress tests/ibm/WallStressTest.cpp)
    add_test(NAME avwis_ibm_regular_flow
        COMMAND ${Python3_EXECUTABLE} -B "${CMAKE_CURRENT_SOURCE_DIR}/tests/ibm/regular_flow_audit.py"
            --exe $<TARGET_FILE:avwis_ibm_flow> --work-root "${CMAKE_CURRENT_BINARY_DIR}")
    set_tests_properties(avwis_ibm_regular_flow PROPERTIES TIMEOUT 300)
    avwis_ibm_test(avwis_ibm_regular_momentum tests/ibm/RegularMomentumTest.cpp)
    add_executable(avwis_ibm_regular_wall_replay EXCLUDE_FROM_ALL tests/ibm/RegularWallReplay.cpp)
    target_link_libraries(avwis_ibm_regular_wall_replay PRIVATE avwis_ibm)
    avwis_enable_cuda(avwis_ibm_regular_wall_replay DEVICE_LINK tests/ibm/RegularWallReplay.cpp)
    # Analytical axial-shear benchmark with a Python-generated exact seed.
    add_executable(avwis_ibm_exact_load EXCLUDE_FROM_ALL tests/ibm/ExactLoad.cpp)
    target_link_libraries(avwis_ibm_exact_load PRIVATE avwis_ibm)
    avwis_enable_cuda(avwis_ibm_exact_load DEVICE_LINK tests/ibm/ExactLoad.cpp)
    if (avwis_numpy_import_result STREQUAL "0" AND NOT AMReX_CUDA AND NOT AMReX_MPI)
        set_target_properties(avwis_ibm_exact_load PROPERTIES EXCLUDE_FROM_ALL FALSE)
        add_dependencies(avwis_ibm_checks avwis_ibm_exact_load)
        add_test(NAME avwis_ibm_exact_load_fast
            COMMAND ${Python3_EXECUTABLE} -B "${CMAKE_CURRENT_SOURCE_DIR}/tests/ibm/exact_load.py"
                --exe $<TARGET_FILE:avwis_ibm_exact_load> --flow $<TARGET_FILE:avwis_ibm_flow>
                --quick --work-root "${CMAKE_CURRENT_BINARY_DIR}")
        add_test(NAME avwis_ibm_axial_reaction
            COMMAND ${Python3_EXECUTABLE} -B "${CMAKE_CURRENT_SOURCE_DIR}/tests/ibm/axial_reaction.py"
                --exe $<TARGET_FILE:avwis_ibm_exact_load> --quick --wall-extrapolation --work-root "${CMAKE_CURRENT_BINARY_DIR}")
        set_tests_properties(avwis_ibm_exact_load_fast avwis_ibm_axial_reaction PROPERTIES TIMEOUT 300)
    endif()
    # Paired initialization study uses external reference trajectories.
    add_executable(avwis_ibm_regular_seed EXCLUDE_FROM_ALL tests/ibm/RegularSeedStudy.cpp)
    target_link_libraries(avwis_ibm_regular_seed PRIVATE avwis_ibm)
    avwis_enable_cuda(avwis_ibm_regular_seed DEVICE_LINK tests/ibm/RegularSeedStudy.cpp)
    add_executable(avwis_ibm_regular_flux_stage EXCLUDE_FROM_ALL tests/ibm/RegularFluxStage.cpp)
    target_link_libraries(avwis_ibm_regular_flux_stage PRIVATE avwis_ibm)
    avwis_enable_cuda(avwis_ibm_regular_flux_stage DEVICE_LINK tests/ibm/RegularFluxStage.cpp)
    add_executable(avwis_ibm_regular_flux_balance EXCLUDE_FROM_ALL tests/ibm/RegularFluxBalance.cpp)
    target_link_libraries(avwis_ibm_regular_flux_balance PRIVATE avwis_ibm)
    avwis_enable_cuda(avwis_ibm_regular_flux_balance DEVICE_LINK tests/ibm/RegularFluxBalance.cpp)
    add_test(NAME avwis_ibm_regular_cn
        COMMAND ${Python3_EXECUTABLE} -B "${CMAKE_CURRENT_SOURCE_DIR}/tests/ibm/regular_momentum_audit.py"
            --exe $<TARGET_FILE:avwis_ibm_flow> --work-root "${CMAKE_CURRENT_BINARY_DIR}")
    set_tests_properties(avwis_ibm_regular_cn PROPERTIES TIMEOUT 300)
    if (avwis_numpy_import_result STREQUAL "0")
        add_test(NAME avwis_ibm_regular_wall_restart
            COMMAND ${Python3_EXECUTABLE} -B "${CMAKE_CURRENT_SOURCE_DIR}/tests/ibm/regular_wall_restart.py"
                --exe $<TARGET_FILE:avwis_ibm_flow> --work-root "${CMAKE_CURRENT_BINARY_DIR}")
        set_tests_properties(avwis_ibm_regular_wall_restart PROPERTIES TIMEOUT 600)
        add_test(NAME avwis_ibm_legacy_imm
            COMMAND ${Python3_EXECUTABLE} -B "${CMAKE_CURRENT_SOURCE_DIR}/tests/ibm/legacy_imm_audit.py"
                --exe $<TARGET_FILE:avwis_ibm_flow> --work-root "${CMAKE_CURRENT_BINARY_DIR}")
        set_tests_properties(avwis_ibm_legacy_imm PROPERTIES TIMEOUT 300)
        add_test(NAME avwis_ibm_regular_symmetry
            COMMAND ${Python3_EXECUTABLE} -B "${CMAKE_CURRENT_SOURCE_DIR}/tests/ibm/regular_symmetry_audit.py"
                --exe $<TARGET_FILE:avwis_ibm_flow> --work-root "${CMAKE_CURRENT_BINARY_DIR}")
        set_tests_properties(avwis_ibm_regular_symmetry PROPERTIES TIMEOUT 300)
        add_test(NAME avwis_ibm_regular_refresh
            COMMAND ${Python3_EXECUTABLE} -B "${CMAKE_CURRENT_SOURCE_DIR}/tests/ibm/regular_refresh_audit.py"
                --exe $<TARGET_FILE:avwis_ibm_flow> --controls-only --work-root "${CMAKE_CURRENT_BINARY_DIR}")
        set_tests_properties(avwis_ibm_regular_refresh PROPERTIES TIMEOUT 300)
    endif()
    add_test(NAME avwis_ibm_regular_fsi
        COMMAND ${Python3_EXECUTABLE} -B "${CMAKE_CURRENT_SOURCE_DIR}/tests/ibm/regular_fsi_audit.py"
            --exe $<TARGET_FILE:avwis_ibm_flow> --work-root "${CMAKE_CURRENT_BINARY_DIR}")
    set_tests_properties(avwis_ibm_regular_fsi PROPERTIES TIMEOUT 600)
    avwis_ibm_test(avwis_ibm_regular_root tests/ibm/RegularRootTest.cpp
        ${Python3_EXECUTABLE} -B "${CMAKE_CURRENT_SOURCE_DIR}/tests/ibm/regular_root_audit.py"
        --probe $<TARGET_FILE:avwis_ibm_regular_root> --exe $<TARGET_FILE:avwis_ibm_flow>
        --work-root "${CMAKE_CURRENT_BINARY_DIR}")
    add_dependencies(avwis_ibm_regular_root avwis_ibm_flow)
    set_tests_properties(avwis_ibm_regular_root PROPERTIES TIMEOUT 600)
    avwis_ibm_test(avwis_ibm_mapped tests/ibm/MappedTest.cpp)
    avwis_ibm_test(avwis_ibm_stretch tests/ibm/StretchTest.cpp)
    avwis_ibm_test(avwis_ibm_mapped_loads tests/ibm/MappedLoadsTest.cpp)
    add_test(NAME avwis_ibm_stretch_flow
        COMMAND ${Python3_EXECUTABLE} -B "${CMAKE_CURRENT_SOURCE_DIR}/tests/ibm/stretch_audit.py"
            --exe $<TARGET_FILE:avwis_ibm_flow> --work-root "${CMAKE_CURRENT_BINARY_DIR}")
    set_tests_properties(avwis_ibm_stretch_flow PROPERTIES TIMEOUT 600)
    avwis_ibm_test(avwis_ibm_interpolation tests/ibm/InterpolationTest.cpp)
    avwis_ibm_test(avwis_ibm_regular_interpolation tests/ibm/RegularInterpolationTest.cpp)
    add_test(NAME avwis_ibm_wall_function
        COMMAND ${Python3_EXECUTABLE} -B "${CMAKE_CURRENT_SOURCE_DIR}/tests/ibm/wall_function_audit.py"
            --exe $<TARGET_FILE:avwis_ibm_flow> --work-root "${CMAKE_CURRENT_BINARY_DIR}" --full)
    set_tests_properties(avwis_ibm_wall_function PROPERTIES TIMEOUT 600)
    add_test(NAME avwis_ibm_remap
        COMMAND ${Python3_EXECUTABLE} -B "${CMAKE_CURRENT_SOURCE_DIR}/tests/ibm/remap_audit.py"
            --exe $<TARGET_FILE:avwis_ibm_flow> --work-root "${CMAKE_CURRENT_BINARY_DIR}" --full)
    set_tests_properties(avwis_ibm_remap PROPERTIES TIMEOUT 600)
    avwis_ibm_test(avwis_ibm_advance tests/ibm/AdvanceTest.cpp)
    avwis_ibm_test(avwis_ibm_open_sweep tests/ibm/OpenSweepTest.cpp)
    avwis_ibm_test(avwis_ibm_loads tests/ibm/LoadsTest.cpp)
    avwis_ibm_test(avwis_ibm_pressure_loads tests/ibm/PressureLoadTest.cpp)
    avwis_ibm_test(avwis_ibm_rotor_pressure tests/ibm/RotorPressure.cpp)
    avwis_ibm_test(avwis_ibm_rotating_shear tests/ibm/RotatingShear.cpp)
    avwis_ibm_test(avwis_ibm_rotating_spinup tests/ibm/RotatingSpinup.cpp)
    set_tests_properties(avwis_ibm_rotating_spinup PROPERTIES TIMEOUT 300)
    avwis_ibm_test(avwis_ibm_legacy_face_loads tests/ibm/LegacyFaceLoadsTest.cpp)
    add_test(NAME avwis_ibm_face_cli
        COMMAND ${Python3_EXECUTABLE} -B "${CMAKE_CURRENT_SOURCE_DIR}/tests/ibm/face_cli_audit.py"
            --exe $<TARGET_FILE:avwis_ibm_flow> --work-root "${CMAKE_CURRENT_BINARY_DIR}")
    set_tests_properties(avwis_ibm_face_cli PROPERTIES TIMEOUT 600)
    avwis_ibm_test(avwis_ibm_multibody tests/ibm/MultiBodyTest.cpp)
    avwis_ibm_test(avwis_ibm_seam tests/ibm/SeamTest.cpp)
    avwis_ibm_test(avwis_ibm_thin tests/ibm/ThinTest.cpp)
    avwis_ibm_test(avwis_ibm_sheet tests/ibm/SheetTest.cpp)
    add_test(NAME avwis_ibm_thin_flow
        COMMAND ${Python3_EXECUTABLE} -B "${CMAKE_CURRENT_SOURCE_DIR}/tests/ibm/thin_audit.py"
            --exe $<TARGET_FILE:avwis_ibm_flow> --work-root "${CMAKE_CURRENT_BINARY_DIR}")
    set_tests_properties(avwis_ibm_thin_flow PROPERTIES TIMEOUT 600)
    avwis_ibm_test(avwis_ibm_multicoupling tests/ibm/MultiCouplingTest.cpp)
    add_test(NAME avwis_ibm_tandem
        COMMAND ${Python3_EXECUTABLE} -B "${CMAKE_CURRENT_SOURCE_DIR}/tests/ibm/tandem_audit.py"
            --exe $<TARGET_FILE:avwis_ibm_flow> --work-root "${CMAKE_CURRENT_BINARY_DIR}")
    set_tests_properties(avwis_ibm_tandem PROPERTIES TIMEOUT 600)
    avwis_ibm_test(avwis_ibm_transaction tests/ibm/TransactionTest.cpp)
    avwis_ibm_test(avwis_ibm_legacy_force tests/ibm/LegacyForceTest.cpp)
    add_test(NAME avwis_ibm_legacy_fsi
        COMMAND ${Python3_EXECUTABLE} -B "${CMAKE_CURRENT_SOURCE_DIR}/tests/ibm/legacy_force_audit.py"
            --exe $<TARGET_FILE:avwis_ibm_flow> --work-root "${CMAKE_CURRENT_BINARY_DIR}")
    set_tests_properties(avwis_ibm_legacy_fsi PROPERTIES TIMEOUT 600)
    add_test(NAME avwis_ibm_fsi
        COMMAND ${Python3_EXECUTABLE} -B "${CMAKE_CURRENT_SOURCE_DIR}/tests/ibm/fsi_audit.py"
            --exe $<TARGET_FILE:avwis_ibm_flow> --work-root "${CMAKE_CURRENT_BINARY_DIR}")
    add_test(NAME avwis_ibm_reaction_fsi
        COMMAND ${Python3_EXECUTABLE} -B "${CMAKE_CURRENT_SOURCE_DIR}/tests/ibm/reaction_fsi_audit.py"
            --exe $<TARGET_FILE:avwis_ibm_flow> --work-root "${CMAKE_CURRENT_BINARY_DIR}")
    set_tests_properties(avwis_ibm_fsi avwis_ibm_reaction_fsi PROPERTIES TIMEOUT 600)
    add_executable(avwis_ibm_structure tests/ibm/StructureTest.cpp)
    add_dependencies(avwis_ibm_checks avwis_ibm_structure)
    target_compile_features(avwis_ibm_structure PRIVATE cxx_std_17)
    target_include_directories(avwis_ibm_structure PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src/ibm")
    add_test(NAME avwis_ibm_structure COMMAND avwis_ibm_structure)
    add_executable(avwis_ibm_legacy_structure tests/ibm/LegacyStructureTest.cpp)
    add_dependencies(avwis_ibm_checks avwis_ibm_legacy_structure)
    target_compile_features(avwis_ibm_legacy_structure PRIVATE cxx_std_17)
    target_include_directories(avwis_ibm_legacy_structure PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src/ibm")
    add_test(NAME avwis_ibm_legacy_structure COMMAND avwis_ibm_legacy_structure)
    add_executable(avwis_ibm_legacy_collision tests/ibm/LegacyCollisionTest.cpp)
    add_dependencies(avwis_ibm_checks avwis_ibm_legacy_collision)
    target_compile_features(avwis_ibm_legacy_collision PRIVATE cxx_std_17)
    target_include_directories(avwis_ibm_legacy_collision PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src/ibm")
    add_test(NAME avwis_ibm_legacy_collision COMMAND avwis_ibm_legacy_collision)
    if (AMReX_EB AND NOT AMReX_CUDA AND NOT AMReX_HIP AND NOT AMReX_SYCL)
        avwis_ibm_test(avwis_ibm_eb_reference tests/ibm/EBReference.cpp
            "${Python3_EXECUTABLE}" -B "${CMAKE_CURRENT_SOURCE_DIR}/tests/ibm/cylinder_audit.py"
            --eb-reference $<TARGET_FILE:avwis_ibm_eb_reference> --work-root "${CMAKE_CURRENT_BINARY_DIR}")
        set_tests_properties(avwis_ibm_eb_reference PROPERTIES TIMEOUT 300)
    endif()

    if (avwis_numpy_import_result STREQUAL "0")
        if (NOT AMReX_MPI AND NOT AMReX_CUDA)
            avwis_ibm_test(avwis_ibm_step_budget tests/ibm/ComovingBudget.cpp
                "${Python3_EXECUTABLE}" -B "${CMAKE_CURRENT_SOURCE_DIR}/tests/ibm/step_budget_audit.py"
                --exe $<TARGET_FILE:avwis_ibm_flow> --control-exe $<TARGET_FILE:avwis_ibm_step_budget>
                --require-direct --require-reaction
                --work-root "${CMAKE_CURRENT_BINARY_DIR}")
            set_tests_properties(avwis_ibm_step_budget PROPERTIES TIMEOUT 600 ENVIRONMENT "OPENBLAS_NUM_THREADS=1")
            add_test(NAME avwis_ibm_rotor_budget
                COMMAND ${Python3_EXECUTABLE} -B "${CMAKE_CURRENT_SOURCE_DIR}/tests/ibm/rotor_budget.py"
                    --exe $<TARGET_FILE:avwis_ibm_flow> --work-root "${CMAKE_CURRENT_BINARY_DIR}")
            set_tests_properties(avwis_ibm_rotor_budget PROPERTIES TIMEOUT 600 ENVIRONMENT "OPENBLAS_NUM_THREADS=1")
            add_test(NAME avwis_ibm_rotor_increment
                COMMAND ${Python3_EXECUTABLE} -B "${CMAKE_CURRENT_SOURCE_DIR}/tests/ibm/rotor_budget.py"
                    --exe $<TARGET_FILE:avwis_ibm_flow> --work-root "${CMAKE_CURRENT_BINARY_DIR}"
                    --persistent --feedback --omega 0.5)
            set_tests_properties(avwis_ibm_rotor_increment PROPERTIES TIMEOUT 600 ENVIRONMENT "OPENBLAS_NUM_THREADS=1")
            add_test(NAME avwis_ibm_rotor_sampling
                COMMAND ${Python3_EXECUTABLE} -B "${CMAKE_CURRENT_SOURCE_DIR}/tests/ibm/rotor_sampling.py"
                    --exe $<TARGET_FILE:avwis_ibm_flow> --work-root "${CMAKE_CURRENT_BINARY_DIR}")
            set_tests_properties(avwis_ibm_rotor_sampling PROPERTIES TIMEOUT 600 ENVIRONMENT "OPENBLAS_NUM_THREADS=1")
            add_test(NAME avwis_ibm_open_fsi
                COMMAND ${Python3_EXECUTABLE} -B "${CMAKE_CURRENT_SOURCE_DIR}/tests/ibm/fsi_switch_restart.py"
                    --cpu $<TARGET_FILE:avwis_ibm_flow> --open-sweep --cpu-only
                    --work-root "${CMAKE_CURRENT_BINARY_DIR}")
            set_tests_properties(avwis_ibm_open_fsi PROPERTIES TIMEOUT 600 ENVIRONMENT "OPENBLAS_NUM_THREADS=1")
        endif()
        add_test(NAME avwis_ibm_open_flow
            COMMAND ${Python3_EXECUTABLE} -B "${CMAKE_CURRENT_SOURCE_DIR}/tests/ibm/open_sweep_audit.py"
                --exe $<TARGET_FILE:avwis_ibm_flow> --work-root "${CMAKE_CURRENT_BINARY_DIR}" --quick)
        set_tests_properties(avwis_ibm_open_flow PROPERTIES TIMEOUT 600 ENVIRONMENT "OPENBLAS_NUM_THREADS=1")
        add_test(NAME avwis_ibm_swept_flow
            COMMAND ${Python3_EXECUTABLE} -B "${CMAKE_CURRENT_SOURCE_DIR}/tests/ibm/swept_flow_audit.py"
                --exe $<TARGET_FILE:avwis_ibm_flow> --work-root "${CMAKE_CURRENT_BINARY_DIR}" --steps 64)
        set_tests_properties(avwis_ibm_swept_flow PROPERTIES TIMEOUT 600 ENVIRONMENT "OPENBLAS_NUM_THREADS=1")
        add_test(NAME avwis_ibm_swept_volume
            COMMAND ${Python3_EXECUTABLE} -B "${CMAKE_CURRENT_SOURCE_DIR}/tests/ibm/test_swept_cylinder.py")
        add_test(NAME avwis_ibm_swept_projection
            COMMAND ${Python3_EXECUTABLE} -B "${CMAKE_CURRENT_SOURCE_DIR}/tests/ibm/swept_projection.py" --quick)
        set_tests_properties(avwis_ibm_swept_projection PROPERTIES TIMEOUT 60 ENVIRONMENT "OPENBLAS_NUM_THREADS=1")
        add_test(NAME avwis_ibm_swept_history
            COMMAND ${Python3_EXECUTABLE} -B "${CMAKE_CURRENT_SOURCE_DIR}/tests/ibm/swept_history.py")
        set_tests_properties(avwis_ibm_swept_history PROPERTIES TIMEOUT 120 ENVIRONMENT "OPENBLAS_NUM_THREADS=1")
    endif()
    add_test(NAME avwis_ibm_load_audit
        COMMAND ${Python3_EXECUTABLE} -B "${CMAKE_CURRENT_SOURCE_DIR}/tests/ibm/test_load_audit.py")
    add_test(NAME avwis_ibm_rotor
        COMMAND ${Python3_EXECUTABLE} -B "${CMAKE_CURRENT_SOURCE_DIR}/tests/ibm/rotor_audit.py"
            --exe $<TARGET_FILE:avwis_ibm_flow> --work-root "${CMAKE_CURRENT_BINARY_DIR}")
    set_tests_properties(avwis_ibm_rotor PROPERTIES TIMEOUT 300)
    add_test(NAME avwis_ibm_rotor_feedback
        COMMAND ${Python3_EXECUTABLE} -B "${CMAKE_CURRENT_SOURCE_DIR}/tests/ibm/rotor_feedback.py"
            --exe $<TARGET_FILE:avwis_ibm_flow> --work-root "${CMAKE_CURRENT_BINARY_DIR}")
    set_tests_properties(avwis_ibm_rotor_feedback PROPERTIES TIMEOUT 600)
    set(shaft_reference_args)
    if (NOT AMReX_CUDA AND NOT AMReX_MPI)
        add_executable(avwis_ibm_shaft_reference tests/ibm/ShaftReference.cpp)
        add_dependencies(avwis_ibm_checks avwis_ibm_shaft_reference)
        target_link_libraries(avwis_ibm_shaft_reference PRIVATE avwis_ibm)
        set(shaft_reference_args --reference $<TARGET_FILE:avwis_ibm_shaft_reference>)
    endif()
    add_test(NAME avwis_ibm_rotor_implicit
        COMMAND ${Python3_EXECUTABLE} -B "${CMAKE_CURRENT_SOURCE_DIR}/tests/ibm/rotor_implicit.py"
            --exe $<TARGET_FILE:avwis_ibm_flow> --work-root "${CMAKE_CURRENT_BINARY_DIR}"
            ${shaft_reference_args})
    set_tests_properties(avwis_ibm_rotor_implicit PROPERTIES TIMEOUT 600)
    add_test(NAME avwis_ibm_shaft_applied
        COMMAND ${Python3_EXECUTABLE} -B "${CMAKE_CURRENT_SOURCE_DIR}/tests/ibm/shaft_applied.py"
            --exe $<TARGET_FILE:avwis_ibm_flow> --work-root "${CMAKE_CURRENT_BINARY_DIR}"
            ${shaft_reference_args})
    set_tests_properties(avwis_ibm_shaft_applied PROPERTIES TIMEOUT 600)
    add_test(NAME avwis_ibm_shaft_quadrature
        COMMAND ${Python3_EXECUTABLE} -B "${CMAKE_CURRENT_SOURCE_DIR}/tests/ibm/shaft_quadrature.py"
            --exe $<TARGET_FILE:avwis_ibm_flow> --work-root "${CMAKE_CURRENT_BINARY_DIR}"
            ${shaft_reference_args})
    add_test(NAME avwis_ibm_rotor_vwis
        COMMAND ${Python3_EXECUTABLE} -B "${CMAKE_CURRENT_SOURCE_DIR}/tests/ibm/rotor_vwis.py"
            --exe $<TARGET_FILE:avwis_ibm_flow> --work-root "${CMAKE_CURRENT_BINARY_DIR}")
    set_tests_properties(avwis_ibm_shaft_quadrature avwis_ibm_rotor_vwis PROPERTIES TIMEOUT 600)
    add_test(NAME avwis_ibm_prescribed_axis
        COMMAND ${Python3_EXECUTABLE} -B "${CMAKE_CURRENT_SOURCE_DIR}/tests/ibm/prescribed_axis_audit.py"
            --exe $<TARGET_FILE:avwis_ibm_flow> --work-root "${CMAKE_CURRENT_BINARY_DIR}")
    set_tests_properties(avwis_ibm_prescribed_axis PROPERTIES TIMEOUT 600)
    add_test(NAME avwis_ibm_cylinder
        COMMAND ${Python3_EXECUTABLE} -B "${CMAKE_CURRENT_SOURCE_DIR}/tests/ibm/cylinder_audit.py"
            --exe $<TARGET_FILE:avwis_ibm_flow> --work-root "${CMAKE_CURRENT_BINARY_DIR}" --quick)
    set_tests_properties(avwis_ibm_cylinder PROPERTIES TIMEOUT 600)
endif()
