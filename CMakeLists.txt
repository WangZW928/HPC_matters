cmake_minimum_required(VERSION 3.20)
project(AVWiS LANGUAGES C CXX)

include(CTest)
find_package(AMReX CONFIG REQUIRED COMPONENTS 3D DOUBLE)
# Finite-value checks and compensated sums require IEEE arithmetic. Check
# configured flags here and effective compiler macros in Inputs.H.
set(host_options "${CMAKE_CXX_FLAGS};${CMAKE_EXE_LINKER_FLAGS}")
foreach(config IN ITEMS "${CMAKE_BUILD_TYPE}" ${CMAKE_CONFIGURATION_TYPES})
    string(TOUPPER "${config}" upper)
    list(APPEND host_options "${CMAKE_CXX_FLAGS_${upper}}" "${CMAKE_EXE_LINKER_FLAGS_${upper}}")
endforeach()
if("${host_options}" MATCHES "(^|[ \t;,=])(-Ofast|-ffast-math|-ffinite-math-only|-funsafe-math-optimizations|-fassociative-math|-ffp-model=fast|/fp:fast)([ \t;,]|$)")
    message(FATAL_ERROR "AVWiS requires precise host math. Remove fast-math flags from the C++ and linker options.")
endif()
if(AMReX_CUDA)
    enable_language(CUDA)
    include(AMReXTargetHelpers)
    # AMReX can propagate fast math via its imported target even with clean CUDAFLAGS.
    get_target_property(amrex_options AMReX::amrex_3d INTERFACE_COMPILE_OPTIONS)
    get_directory_property(project_options COMPILE_OPTIONS)
    set(cuda_options "${amrex_options};${project_options};${CMAKE_CUDA_FLAGS}")
    foreach(config IN ITEMS Debug Release MinSizeRel RelWithDebInfo "${CMAKE_BUILD_TYPE}" ${CMAKE_CONFIGURATION_TYPES})
        string(TOUPPER "${config}" upper)
        list(APPEND cuda_options "${CMAKE_CUDA_FLAGS_${upper}}")
    endforeach()
    if("${cuda_options};$ENV{NVCC_PREPEND_FLAGS};$ENV{NVCC_APPEND_FLAGS}" MATCHES "-use_fast_math|-ffast-math")
        message(FATAL_ERROR "AVWiS requires precise CUDA math. Remove fast-math flags and rebuild AMReX with -DAMReX_CUDA_FASTMATH=OFF -DAMReX_FASTMATH=OFF.")
    endif()
    set(backend cuda)
elseif(AMReX_GPU_BACKEND STREQUAL "NONE")
    if(AMReX_MPI)
        set(backend mpi)
    else()
        set(backend serial)
    endif()
else()
    message(FATAL_ERROR "Unsupported AMReX GPU backend: ${AMReX_GPU_BACKEND}")
endif()
message(STATUS "AVWiS: 3D FP64 ${backend}, MPI=${AMReX_MPI}, OpenMP=${AMReX_OMP}")

add_library(avwis_core STATIC
    src/config/Inputs.cpp
    src/conditions/Boundary.cpp
    src/conditions/RunConditions.cpp
    src/numerics/operators/Physical.cpp
    src/numerics/operators/Prolong.cpp
    src/execution/Launch.cpp
    src/mesh/Hierarchy.cpp
    src/mesh/Coordinates.cpp
    src/mesh/Metrics.cpp
    src/state/FlowState.cpp
    src/simulation/Check.cpp)
target_include_directories(avwis_core PUBLIC src)
target_link_libraries(avwis_core PUBLIC AMReX::amrex_3d)
target_compile_features(avwis_core PUBLIC cxx_std_17)
function(avwis_compile_options target)
    set_target_properties(${target} PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON CXX_EXTENSIONS OFF)
    target_compile_options(${target} PRIVATE
        "$<$<COMPILE_LANG_AND_ID:CXX,GNU,Clang,AppleClang>:-Wall;-Wextra;-Wpedantic>"
        "$<$<COMPILE_LANG_AND_ID:CXX,MSVC>:/W4>")
    if(AMReX_CUDA)
        setup_target_for_cuda_compilation(${target})
        if(MSVC)
            target_compile_options(${target} PRIVATE "$<$<COMPILE_LANG_AND_ID:CUDA,NVIDIA>:-Xcompiler=/W4>")
        else()
            # NVCC emits GNU line markers that trigger GCC -Wpedantic in generated stubs.
            target_compile_options(${target} PRIVATE
                "$<$<COMPILE_LANG_AND_ID:CUDA,NVIDIA>:-Xcompiler=-Wall,-Wextra>"
                "$<$<COMPILE_LANG_AND_ID:CUDA,Clang>:-Wall;-Wextra;-Wpedantic>")
        endif()
    endif()
endfunction()
avwis_compile_options(avwis_core)

option(AVWIS_RUN "Build the opt-in single-level simulation driver" ${AMReX_LSOLVERS})
option(AVWIS_HDF5 "Enable research field output and restart" OFF)
if(AVWIS_HDF5 AND NOT AVWIS_RUN)
    message(FATAL_ERROR "AVWIS_HDF5 requires AVWIS_RUN")
endif()
if(AVWIS_RUN OR BUILD_TESTING)
    if(NOT AMReX_LSOLVERS)
        message(FATAL_ERROR "Simulation and channel tests require AMReX_LINEAR_SOLVERS")
    endif()
    add_library(avwis_solver STATIC
        src/conditions/Initial.cpp
        src/numerics/operators/Momentum.cpp
        src/numerics/time/Explicit.cpp
        src/numerics/time/Diffusion.cpp
        src/numerics/linear/Solve.cpp
        src/numerics/projection/Projection.cpp
        src/numerics/projection/Tensor.cpp
        src/diagnostics/Step.cpp
        src/simulation/Run.cpp)
    set(AVWIS_USER_FUNCTIONS "${CMAKE_CURRENT_SOURCE_DIR}/src/conditions/UserFunctions.H"
        CACHE FILEPATH "Header with avwis::user::initial and avwis::user::source")
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${AVWIS_USER_FUNCTIONS}")
    file(SHA256 "${AVWIS_USER_FUNCTIONS}" user_revision)
    target_include_directories(avwis_solver PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/generated")
    if(AVWIS_HDF5)
        set(HDF5_PREFER_PARALLEL ${AMReX_MPI})
        find_package(HDF5 REQUIRED COMPONENTS C)
        if(AMReX_MPI AND NOT HDF5_IS_PARALLEL)
            message(FATAL_ERROR "MPI runs require a parallel HDF5 installation")
        elseif(NOT AMReX_MPI AND HDF5_IS_PARALLEL)
            message(FATAL_ERROR "Serial runs require serial HDF5")
        endif()
        target_compile_definitions(avwis_solver PRIVATE AVWIS_HDF5)
        target_sources(avwis_solver PRIVATE src/io/Fields.cpp)
        target_link_libraries(avwis_solver PRIVATE HDF5::HDF5)
    endif()
    target_link_libraries(avwis_solver PUBLIC avwis_core)
    avwis_compile_options(avwis_solver)
endif()

foreach(app IN ITEMS avwis avwis_mesh)
    add_executable(${app} applications/${app}/main.cpp)
    target_link_libraries(${app} PRIVATE avwis_core)
    avwis_compile_options(${app})
    install(TARGETS ${app} RUNTIME DESTINATION bin)
endforeach()
if(AVWIS_RUN)
    target_compile_definitions(avwis PRIVATE AVWIS_RUN)
    target_link_libraries(avwis PRIVATE avwis_solver)
    install(DIRECTORY cases/runtime cases/laminar_channel DESTINATION share/avwis/cases)
endif()
# Test probes can enter the solver even in a build without --run.
if(TARGET avwis_solver)
    set(run_profile "projected-v13-run=$<BOOL:${AVWIS_RUN}>-hdf5=$<BOOL:${AVWIS_HDF5}>-udf=${user_revision}")
else()
    set(run_profile "check-only-v4")
endif()
# Source-specific definitions still invalidate the target-wide flags.make.
# Keep the changing digest on the four translation units that consume it.
target_include_directories(avwis_core PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/generated")
file(GENERATE OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/generated/RunProfile.H" CONTENT
"#pragma once
#define AVWIS_RUN_PROFILE \"${run_profile}\"
#define AVWIS_USER_REVISION \"${user_revision}\"
#define AVWIS_USER_FUNCTIONS \"${AVWIS_USER_FUNCTIONS}\"
")
install(FILES cases/startup/inputs DESTINATION share/avwis/cases/startup)

install(FILES cases/mesh_state/inputs DESTINATION share/avwis/cases/mesh_state)

install(FILES cases/boundary/inputs DESTINATION share/avwis/cases/boundary)

if(BUILD_TESTING)
    add_executable(mapped_momentum experiments/mapped_momentum/Probe.cpp)
    target_link_libraries(mapped_momentum PRIVATE avwis_solver)
    avwis_compile_options(mapped_momentum)
    add_executable(mapped_nodes experiments/mapped_pressure/Nodes.cpp)
    target_link_libraries(mapped_nodes PRIVATE avwis_solver)
    avwis_compile_options(mapped_nodes)
    add_executable(mapped_pressure experiments/mapped_pressure/Probe.cpp)
    target_link_libraries(mapped_pressure PRIVATE avwis_solver)
    avwis_compile_options(mapped_pressure)
    add_executable(channel_projection EXCLUDE_FROM_ALL experiments/channel_projection/Probe.cpp)
    target_link_libraries(channel_projection PRIVATE avwis_solver)
    avwis_compile_options(channel_projection)
    add_executable(test_channel experiments/laminar_channel/Pilot.cpp)
    target_link_libraries(test_channel PRIVATE avwis_solver)
    avwis_compile_options(test_channel)
    add_executable(test_projection tests/unit/Projection.cpp)
    target_link_libraries(test_projection PRIVATE avwis_solver)
    if(AVWIS_HDF5)
        target_compile_definitions(test_projection PRIVATE AVWIS_HDF5)
    endif()
    avwis_compile_options(test_projection)
    set(projection_command $<TARGET_FILE:test_projection> --check
        "${CMAKE_CURRENT_SOURCE_DIR}/cases/laminar_channel/inputs")
    add_test(NAME projection COMMAND ${projection_command})
    add_executable(test_boundary tests/unit/Boundary.cpp)
    target_link_libraries(test_boundary PRIVATE avwis_core)
    avwis_compile_options(test_boundary)
    add_executable(test_mesh_state tests/unit/MeshState.cpp)
    target_link_libraries(test_mesh_state PRIVATE avwis_core)
    avwis_compile_options(test_mesh_state)
    find_package(Python3 3.7 REQUIRED COMPONENTS Interpreter)
    add_executable(test_anisotropy tests/unit/Anisotropy.cpp)
    target_link_libraries(test_anisotropy PRIVATE avwis_solver)
    avwis_compile_options(test_anisotropy)
    set(anisotropy_command "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/integration/check_anisotropy.py")
    # CUDA can be built with or without MPI. The expected test set cannot
    # be inferred from a potentially incomplete JUnit report.
    file(GENERATE OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/avwis-test-mpi" CONTENT "$<BOOL:${AMReX_MPI}>")
    add_test(NAME anisotropy COMMAND ${anisotropy_command} 1 $<TARGET_FILE:test_anisotropy>)
    if(AMReX_MPI)
        add_test(NAME anisotropy_mpi COMMAND ${anisotropy_command} 2
            "${MPIEXEC_EXECUTABLE}" "${MPIEXEC_NUMPROC_FLAG}" 2 ${MPIEXEC_PREFLAGS} $<TARGET_FILE:test_anisotropy>)
        set_tests_properties(anisotropy_mpi PROPERTIES PROCESSORS 2)
    endif()
    set(nodes_command "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/integration/check_nodes.py")
    if(AVWIS_RUN)
        list(APPEND nodes_command --run)
    endif()
    if(AVWIS_HDF5)
        list(APPEND nodes_command --hdf5)
    endif()
    if(NOT AVWIS_USER_FUNCTIONS STREQUAL "${CMAKE_CURRENT_SOURCE_DIR}/src/conditions/UserFunctions.H")
        list(APPEND nodes_command --custom-udf)
    endif()
    set(momentum_command "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/integration/check_mapped_momentum.py")
    # More, smaller Boxes exercise seams under instrumented stencil accesses.
    if(CMAKE_BUILD_TYPE STREQUAL "Debug")
        list(APPEND momentum_command --debug)
        list(APPEND nodes_command --debug)
    endif()
    add_test(NAME mapped_nodes COMMAND ${nodes_command} 1 $<TARGET_FILE:mapped_nodes> $<TARGET_FILE:avwis>)
    if(AMReX_MPI)
        add_test(NAME mapped_nodes_mpi COMMAND ${nodes_command} 2 $<TARGET_FILE:mapped_nodes>
            $<TARGET_FILE:avwis> "${MPIEXEC_EXECUTABLE}" "${MPIEXEC_NUMPROC_FLAG}" 2 ${MPIEXEC_PREFLAGS})
        set_tests_properties(mapped_nodes_mpi PROPERTIES PROCESSORS 2)
    endif()
    add_test(NAME mapped_momentum COMMAND ${momentum_command} 1 $<TARGET_FILE:mapped_momentum>)
    if(AMReX_MPI)
        add_test(NAME mapped_momentum_mpi COMMAND ${momentum_command} 2
            "${MPIEXEC_EXECUTABLE}" "${MPIEXEC_NUMPROC_FLAG}" 2 ${MPIEXEC_PREFLAGS} $<TARGET_FILE:mapped_momentum>)
        set_tests_properties(mapped_momentum_mpi PROPERTIES PROCESSORS 2)
    endif()
    set(mapped_command "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/experiments/mapped_pressure/refine.py")
    add_test(NAME mapped_pressure COMMAND ${mapped_command} 1 $<TARGET_FILE:mapped_pressure>)
    if(AMReX_MPI)
        add_test(NAME mapped_pressure_mpi COMMAND ${mapped_command} 2
            "${MPIEXEC_EXECUTABLE}" "${MPIEXEC_NUMPROC_FLAG}" 2 ${MPIEXEC_PREFLAGS} $<TARGET_FILE:mapped_pressure>)
        set_tests_properties(mapped_pressure_mpi PROPERTIES PROCESSORS 2)
    endif()
    if(AVWIS_RUN)
        set(runtime_command "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/integration/check_runtime.py"
            $<TARGET_FILE:avwis> $<TARGET_FILE:test_channel>
            "${CMAKE_CURRENT_SOURCE_DIR}/cases/runtime" $<IF:$<BOOL:${AVWIS_HDF5}>,ON,OFF>)
        add_test(NAME runtime COMMAND ${runtime_command} 1)
        if(AVWIS_HDF5)
            add_executable(channel180 experiments/mac_channel/Channel.cpp)
            target_link_libraries(channel180 PRIVATE avwis_solver)
            avwis_compile_options(channel180)
            add_test(NAME channel180 COMMAND "${Python3_EXECUTABLE}"
                "${CMAKE_CURRENT_SOURCE_DIR}/experiments/mac_channel/check.py" $<TARGET_FILE:channel180>)
            add_executable(test_restore experiments/warped_channel/Restore.cpp)
            target_link_libraries(test_restore PRIVATE avwis_solver)
            avwis_compile_options(test_restore)
            set(warped "${CMAKE_CURRENT_SOURCE_DIR}/experiments/warped_channel")
            add_test(NAME warped_channel COMMAND "${Python3_EXECUTABLE}"
                "${warped}/audit.py" --smoke . $<TARGET_FILE:avwis>)
            add_test(NAME imex_channel COMMAND "${Python3_EXECUTABLE}"
                "${warped}/audit.py" --smoke --method imex . $<TARGET_FILE:avwis>)
            set(imex_command "${Python3_EXECUTABLE}"
                "${CMAKE_CURRENT_SOURCE_DIR}/tests/integration/check_imex.py")
            if(NOT AVWIS_USER_FUNCTIONS STREQUAL "${CMAKE_CURRENT_SOURCE_DIR}/src/conditions/UserFunctions.H")
                list(APPEND imex_command --custom-udf)
            endif()
            add_test(NAME imex COMMAND ${imex_command} $<TARGET_FILE:avwis>)
            add_test(NAME node_restart COMMAND "${Python3_EXECUTABLE}"
                "${warped}/restart.py" --probe $<TARGET_FILE:test_restore> $<TARGET_FILE:avwis>)
            if(AMReX_MPI)
                add_test(NAME node_restart_mpi COMMAND "${Python3_EXECUTABLE}"
                    "${warped}/restart.py" --probe $<TARGET_FILE:test_restore> --ranks 2 $<TARGET_FILE:avwis>
                    "${MPIEXEC_EXECUTABLE}" "${MPIEXEC_NUMPROC_FLAG}" 2 ${MPIEXEC_PREFLAGS})
                add_test(NAME imex_node_restart_mpi COMMAND "${Python3_EXECUTABLE}"
                    "${warped}/restart.py" --probe $<TARGET_FILE:test_restore> --method imex --ranks 2 $<TARGET_FILE:avwis>
                    "${MPIEXEC_EXECUTABLE}" "${MPIEXEC_NUMPROC_FLAG}" 2 ${MPIEXEC_PREFLAGS})
                set_tests_properties(node_restart_mpi imex_node_restart_mpi PROPERTIES PROCESSORS 2)
            endif()
            # Debug instruments every stencil access. Exercise the cold and
            # previous-pressure paths on all three meshes.
            add_test(NAME science COMMAND "${Python3_EXECUTABLE}"
                "${CMAKE_CURRENT_SOURCE_DIR}/tests/integration/check_science.py" $<TARGET_FILE:avwis>
                --wave-steps $<IF:$<CONFIG:Debug>,2,32>)
            add_test(NAME stability COMMAND "${Python3_EXECUTABLE}"
                "${CMAKE_CURRENT_SOURCE_DIR}/tests/integration/check_stability.py" $<TARGET_FILE:avwis>)
        endif()
        if(AMReX_MPI)
            add_test(NAME runtime_mpi COMMAND ${runtime_command} 2
                "${MPIEXEC_EXECUTABLE}" "${MPIEXEC_NUMPROC_FLAG}" 2 ${MPIEXEC_PREFLAGS})
            set_tests_properties(runtime_mpi PROPERTIES PROCESSORS 2)
        endif()
    endif()
    set(channel_command "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/integration/check_channel.py"
        $<TARGET_FILE:test_channel> "${CMAKE_CURRENT_SOURCE_DIR}/cases/laminar_channel" ${backend})
    add_test(NAME channel COMMAND ${channel_command} 1)
    set(boundary_command "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/integration/check_boundary.py"
        $<TARGET_FILE:avwis> $<TARGET_FILE:test_boundary>
        "${CMAKE_CURRENT_SOURCE_DIR}/cases/boundary/inputs" ${backend})
    add_test(NAME boundary COMMAND ${boundary_command} 1)
    if(AMReX_CUDA)
        # The single-stream stress case creates 65536 Boxes on one device.
        set_tests_properties(boundary PROPERTIES RUN_SERIAL TRUE)
    endif()
    set(mesh_command "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/integration/check_mesh_state.py"
        $<TARGET_FILE:avwis> $<TARGET_FILE:avwis_mesh> $<TARGET_FILE:test_mesh_state>
        "${CMAKE_CURRENT_SOURCE_DIR}/cases/mesh_state/inputs" ${backend})
    add_test(NAME mesh_state COMMAND ${mesh_command} 1)
    set(check_command "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/integration/check_startup.py"
        $<TARGET_FILE:avwis> $<TARGET_FILE:avwis_mesh>
        "${CMAKE_CURRENT_SOURCE_DIR}/cases/startup/inputs" ${backend})
    add_test(NAME startup COMMAND ${check_command} 1)
    set(launch_command "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/integration/check_launch.py"
        $<TARGET_FILE:avwis> $<TARGET_FILE:avwis_mesh> "${CMAKE_CURRENT_SOURCE_DIR}/cases/startup/inputs")
    add_test(NAME startup_cli COMMAND ${launch_command})
    if(AMReX_MPI)
        add_test(NAME projection_mpi COMMAND "${MPIEXEC_EXECUTABLE}" "${MPIEXEC_NUMPROC_FLAG}" 2
            ${MPIEXEC_PREFLAGS} ${projection_command})
        set_tests_properties(projection_mpi PROPERTIES PROCESSORS 2
            ENVIRONMENT "AVWIS_TEST_TWO_RANKS=1")
        add_test(NAME channel_mpi COMMAND ${channel_command} 2
            "${MPIEXEC_EXECUTABLE}" "${MPIEXEC_NUMPROC_FLAG}" 2 ${MPIEXEC_PREFLAGS})
        if(NOT AMReX_CUDA)
            add_test(NAME boundary_four COMMAND ${boundary_command} 4
                "${MPIEXEC_EXECUTABLE}" "${MPIEXEC_NUMPROC_FLAG}" 4 ${MPIEXEC_PREFLAGS})
            set_tests_properties(boundary_four PROPERTIES PROCESSORS 4 ENVIRONMENT "OMPI_MCA_rmaps_base_oversubscribe=1")
        endif()
        add_test(NAME boundary_mpi COMMAND ${boundary_command} 2
            "${MPIEXEC_EXECUTABLE}" "${MPIEXEC_NUMPROC_FLAG}" 2 ${MPIEXEC_PREFLAGS})
        add_test(NAME mesh_state_mpi COMMAND ${mesh_command} 2
            "${MPIEXEC_EXECUTABLE}" "${MPIEXEC_NUMPROC_FLAG}" 2 ${MPIEXEC_PREFLAGS})
        add_test(NAME startup_mpi COMMAND ${check_command} 2
            "${MPIEXEC_EXECUTABLE}" "${MPIEXEC_NUMPROC_FLAG}" 2 ${MPIEXEC_PREFLAGS})
        add_test(NAME startup_mismatch COMMAND ${launch_command}
            "${MPIEXEC_EXECUTABLE}" "${MPIEXEC_NUMPROC_FLAG}" 1 ${MPIEXEC_PREFLAGS})
        set_tests_properties(startup_mpi startup_mismatch mesh_state_mpi boundary_mpi channel_mpi PROPERTIES PROCESSORS 2)
        set_tests_properties(startup_mismatch PROPERTIES SKIP_RETURN_CODE 77)
    endif()
endif()
