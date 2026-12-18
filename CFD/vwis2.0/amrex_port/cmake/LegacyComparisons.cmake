# Optional comparisons against the original VWiS PETSc implementations.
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
