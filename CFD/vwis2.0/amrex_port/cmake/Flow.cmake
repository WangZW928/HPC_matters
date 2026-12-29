# Standalone periodic general-curvilinear matrix action. The production
# projection continues to use its existing configured operators.
add_library(avwis_general_pressure_operator STATIC src/flow/AVWiSGeneralPressureOperator.cpp)
target_include_directories(avwis_general_pressure_operator PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src/flow)
target_link_libraries(avwis_general_pressure_operator PUBLIC avwis_metric)
target_compile_features(avwis_general_pressure_operator PUBLIC cxx_std_17)
avwis_enable_cuda(avwis_general_pressure_operator src/flow/AVWiSGeneralPressureOperator.cpp)

add_library(avwis_general_pressure_solve STATIC
    src/flow/AVWiSGeneralPressureSolve.cpp src/flow/AVWiSGeneralPressureMG.cpp)
target_link_libraries(avwis_general_pressure_solve PUBLIC avwis_general_pressure_operator)
target_compile_features(avwis_general_pressure_solve PUBLIC cxx_std_17)
find_package(Eigen3 3.3 QUIET CONFIG)
if (Eigen3_FOUND)
    target_sources(avwis_general_pressure_solve PRIVATE src/flow/AVWiSGeneralPressureNormalFactor.cpp)
    target_link_libraries(avwis_general_pressure_solve PRIVATE Eigen3::Eigen)
    target_compile_definitions(avwis_general_pressure_solve PUBLIC AVWIS_HAVE_NORMAL_LDLT)
endif()
avwis_enable_cuda(avwis_general_pressure_solve
    src/flow/AVWiSGeneralPressureSolve.cpp src/flow/AVWiSGeneralPressureMG.cpp)

option(AVWIS_ENABLE_BOOMERAMG "Enable the distributed CPU MPI BoomerAMG pressure preconditioner" OFF)
if (AVWIS_ENABLE_BOOMERAMG)
    if (NOT AMReX_MPI OR AMReX_CUDA OR AMReX_HIP OR AMReX_SYCL)
        message(FATAL_ERROR "AVWIS_ENABLE_BOOMERAMG requires CPU MPI AMReX")
    endif()

    target_sources(avwis_general_pressure_solve PRIVATE src/flow/AVWiSGeneralPressureBoomerAMG.cpp)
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

add_library(avwis_general_velocity_boundary STATIC src/flow/AVWiSGeneralVelocityBoundary.cpp)
target_link_libraries(avwis_general_velocity_boundary PUBLIC AMReX::amrex)
target_include_directories(avwis_general_velocity_boundary PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src/flow)
target_compile_features(avwis_general_velocity_boundary PUBLIC cxx_std_17)
avwis_enable_cuda(avwis_general_velocity_boundary src/flow/AVWiSGeneralVelocityBoundary.cpp)

set(general_advance_sources
    src/flow/AVWiSGeneralAdvance.cpp
    src/flow/AVWiSFaceNonlinear.cpp
    src/flow/AVWiSGeneralMomentum.cpp
    src/flow/AVWiSLES.cpp
    src/flow/AVWiSCompatibleAdvance.cpp)
add_library(avwis_general_advance STATIC ${general_advance_sources})
target_include_directories(avwis_general_advance PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/common)
target_link_libraries(avwis_general_advance PUBLIC avwis_general_pressure_solve avwis_general_velocity_boundary)
target_compile_features(avwis_general_advance PUBLIC cxx_std_17)
if (Eigen3_FOUND AND NOT AMReX_CUDA)
    target_link_libraries(avwis_general_advance PRIVATE Eigen3::Eigen)
endif()

set(general_flow_source
    applications/flow/AVWiSGeneralFlow.cpp
    applications/flow/AVWiSFlowData.cpp
    applications/flow/AVWiSRollback.cpp)
add_executable(avwis_general_flow ${general_flow_source})
target_include_directories(avwis_general_flow PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/common)
target_link_libraries(avwis_general_flow PRIVATE avwis_general_advance)
avwis_enable_cuda(avwis_general_advance ${general_advance_sources})
avwis_enable_cuda(avwis_general_flow DEVICE_LINK ${general_flow_source})

# Host-side structured Plot3D assembly reuses the legacy mapping provider's
# distributed node population and the existing general-flow checkpoint.
set(legacy_grid_sources src/flow/AVWiSLegacyGrid.cpp src/flow/AVWiSPlot3DGrid.cpp)
add_library(avwis_legacy_grid STATIC ${legacy_grid_sources})
target_include_directories(avwis_legacy_grid PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src/flow)
target_link_libraries(avwis_legacy_grid PUBLIC avwis_metric)
target_compile_features(avwis_legacy_grid PUBLIC cxx_std_17)
avwis_enable_cuda(avwis_legacy_grid ${legacy_grid_sources})

# Checkpoint and imported geometry I/O for the general-flow driver.
set(general_run_io_sources src/flow/AVWiSGeneralCheckpoint.cpp src/flow/AVWiSGeneralRunOptions.cpp
    src/flow/AVWiSLESWallDistance.cpp applications/flow/AVWiSGeneralFieldOutput.cpp)
add_library(avwis_general_run_io STATIC ${general_run_io_sources})
target_include_directories(avwis_general_run_io PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/common)
target_link_libraries(avwis_general_run_io PUBLIC avwis_general_advance)
target_link_libraries(avwis_general_flow PRIVATE avwis_general_run_io avwis_legacy_grid)
avwis_enable_cuda(avwis_general_run_io ${general_run_io_sources})

# The inlet/outlet driver uses the same geometry, time integrators and
# checkpoint contract as avwis_general_flow, including in production builds.
set(bump_sources
    applications/flow/bump/NasaBumpChannel.cpp
    applications/flow/bump/NasaBumpDiagnostics.cpp
    applications/flow/bump/NasaBumpWork.cpp)
add_executable(avwis_nasa_bump_channel ${bump_sources})
target_link_libraries(avwis_nasa_bump_channel PRIVATE avwis_general_run_io avwis_legacy_grid)
target_include_directories(avwis_nasa_bump_channel PRIVATE src/common applications/flow)
avwis_enable_cuda(avwis_nasa_bump_channel DEVICE_LINK ${bump_sources})
