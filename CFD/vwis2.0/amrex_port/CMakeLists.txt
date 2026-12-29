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
        message(FATAL_ERROR "Found AMReX ${AMReX_VERSION}, but AVWiS requires ${AVWIS_EXPECTED_VERSION}. Use the locked package or set AVWIS_ALLOW_VERSION_MISMATCH=ON for an unvalidated exploratory build.")
    endif()
elseif (NOT DEFINED AMReX_VERSION)
    message(WARNING "AMReX did not export AMReX_VERSION; record its revision before treating a build as evidence.")
endif()

include(cmake/AMReXBackend.cmake)

# A CUDA AMReX package exports CUDA device annotations in its public headers.
# Compile this port's kernel-bearing translation units with nvcc, rather than
# letting a host C++ compiler mistake a GPU package for a CPU-only package.
if (AMReX_CUDA)
    enable_language(CUDA)
endif()

include(cmake/Cuda.cmake)

set(AVWIS_METRIC_SOURCES
    src/geometry/AVWiSCoordinateMapping.cpp
    src/geometry/AVWiSMetricData.cpp
    src/geometry/AVWiSMetricAdapter.cpp
    src/geometry/AVWiSMappedOperators.cpp
    src/geometry/AVWiSDeferredProjection.cpp)
add_library(avwis_metric STATIC ${AVWIS_METRIC_SOURCES})
target_include_directories(avwis_metric PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src/geometry)
target_link_libraries(avwis_metric PUBLIC AMReX::amrex)
target_compile_features(avwis_metric PUBLIC cxx_std_17)

add_library(avwis_implicit_momentum STATIC src/cartesian/AVWiSImplicitMomentum.cpp)
target_include_directories(avwis_implicit_momentum PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src/cartesian)
target_link_libraries(avwis_implicit_momentum PUBLIC AMReX::amrex)
target_compile_features(avwis_implicit_momentum PUBLIC cxx_std_17)
avwis_enable_cuda(avwis_implicit_momentum DEVICE_LINK src/cartesian/AVWiSImplicitMomentum.cpp)

set(AVWIS_PRODUCTION_SOURCES
    src/cartesian/CartesianBoundaryConfig.cpp
    src/cartesian/AVWiSSolver.cpp
    src/cartesian/AVWiSBoundary.cpp
    src/cartesian/AVWiSProjection.cpp
    src/cartesian/AVWiSAdvection.cpp
    src/cartesian/AVWiSViscosity.cpp
    src/cartesian/AVWiSTime.cpp
    src/cartesian/AVWiSCheckpoint.cpp
    src/cartesian/AVWiSDiagnostics.cpp)
set(AVWIS_CASE_SOURCES
    benchmarks/CartesianBenchmarkCase.cpp
    benchmarks/TaylorGreenMMSCase.cpp
    benchmarks/PhysicalChannelCase.cpp
    benchmarks/MappedChannelReferenceCase.cpp
    applications/cartesian/cases/MappedPressureWaveCase.cpp
    applications/cartesian/cases/NonlinearTaylorGreenCase.cpp
    applications/cartesian/cases/LidDrivenCavityCase.cpp)
set(AVWIS_DRIVER_SOURCES
    ${AVWIS_PRODUCTION_SOURCES}
    ${AVWIS_CASE_SOURCES}
    applications/cartesian/RunMode.cpp)
add_library(avwis_driver STATIC ${AVWIS_DRIVER_SOURCES})
target_include_directories(avwis_driver
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/src/cartesian
        ${CMAKE_CURRENT_SOURCE_DIR}/applications/cartesian
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/benchmarks
        ${CMAKE_CURRENT_SOURCE_DIR}/applications/cartesian/cases
        ${CMAKE_CURRENT_SOURCE_DIR}/src/common)
target_link_libraries(avwis_driver PUBLIC avwis_metric PRIVATE avwis_implicit_momentum)
target_compile_definitions(avwis_driver PRIVATE
    AVWIS_LOCKED_VERSION="${AVWIS_EXPECTED_VERSION}"
    AVWIS_LOCKED_GIT_SHA="${AVWIS_LOCKED_GIT_SHA}")

add_executable(avwis applications/cartesian/main.cpp)
target_link_libraries(avwis PRIVATE avwis_driver)
# AMReX 26.04 CUDA archives use relocatable device code. The driver
# leaves its device link to the executables that consume it.
avwis_enable_cuda(avwis_metric DEVICE_LINK ${AVWIS_METRIC_SOURCES})
avwis_enable_cuda(avwis_driver ${AVWIS_DRIVER_SOURCES})
avwis_enable_cuda(avwis DEVICE_LINK applications/cartesian/main.cpp)
if (AMReX_CUDA)
    set_target_properties(avwis_driver PROPERTIES CUDA_SEPARABLE_COMPILATION ON)
endif()

include(cmake/Flow.cmake)

# Keep the legacy command name in the build tree, next to the production drivers.
configure_file(applications/vwis_control.py test_ COPYONLY
    FILE_PERMISSIONS OWNER_READ OWNER_WRITE OWNER_EXECUTE GROUP_READ GROUP_EXECUTE WORLD_READ WORLD_EXECUTE)

include(CTest)
if (BUILD_TESTING)
    find_package(Python3 REQUIRED COMPONENTS Interpreter)
    add_test(NAME avwis_control_options COMMAND "${Python3_EXECUTABLE}" -B
        "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_vwis_control.py" "${CMAKE_CURRENT_BINARY_DIR}/test_")
    # Shared by the flow and IBM suites. Registration must use the
    # interpreter selected by this build, independent of include order.
    execute_process(COMMAND "${Python3_EXECUTABLE}" -B -c "import numpy"
                    RESULT_VARIABLE avwis_numpy_import_result OUTPUT_QUIET ERROR_QUIET)
    if (NOT avwis_numpy_import_result STREQUAL "0")
        message(STATUS "NumPy unavailable in ${Python3_EXECUTABLE}: skipping NumPy-dependent checks")
    endif()
    include(cmake/CartesianTests.cmake)
    include(cmake/CurvilinearTests.cmake)
    include(cmake/FlowAudits.cmake)
endif()

include(cmake/LegacyComparisons.cmake)
include(cmake/Channel.cmake)
include(cmake/IBM.cmake)

include(cmake/Deployment.cmake)
if (BUILD_TESTING)
    include(cmake/ApplicationTests.cmake)
endif()
