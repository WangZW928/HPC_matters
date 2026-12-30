cmake_minimum_required(VERSION 3.20)
project(AVWiS LANGUAGES C CXX)

include(CTest)
find_package(AMReX CONFIG REQUIRED COMPONENTS 3D DOUBLE)
if(AMReX_CUDA)
    enable_language(CUDA)
    include(AMReXTargetHelpers)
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

foreach(app IN ITEMS avwis avwis_mesh)
    add_executable(${app} applications/${app}/main.cpp)
    target_link_libraries(${app} PRIVATE avwis_core)
    avwis_compile_options(${app})
    install(TARGETS ${app} RUNTIME DESTINATION bin)
endforeach()
install(FILES cases/startup/inputs DESTINATION share/avwis/cases/startup)

install(FILES cases/mesh_state/inputs DESTINATION share/avwis/cases/mesh_state)

install(FILES cases/boundary/inputs DESTINATION share/avwis/cases/boundary)

if(BUILD_TESTING)
    add_executable(test_channel
        experiments/laminar_channel/Advance.cpp
        experiments/laminar_channel/Projection.cpp
        experiments/laminar_channel/Pilot.cpp)
    target_link_libraries(test_channel PRIVATE avwis_core)
    avwis_compile_options(test_channel)
    add_executable(test_boundary tests/unit/Boundary.cpp)
    target_link_libraries(test_boundary PRIVATE avwis_core)
    avwis_compile_options(test_boundary)
    add_executable(test_mesh_state tests/unit/MeshState.cpp)
    target_link_libraries(test_mesh_state PRIVATE avwis_core)
    avwis_compile_options(test_mesh_state)
    find_package(Python3 3.7 REQUIRED COMPONENTS Interpreter)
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
