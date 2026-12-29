include(GNUInstallDirs)

option(AVWIS_ENABLE_WARNINGS "Enable compiler warnings for AVWiS production targets" OFF)

set(avwis_production_libraries
    avwis_metric
    avwis_implicit_momentum
    avwis_driver
    avwis_general_pressure_operator
    avwis_general_pressure_solve
    avwis_general_velocity_boundary
    avwis_general_advance
    avwis_legacy_grid
    avwis_general_run_io
    avwis_turbulent_channel_support
    avwis_actuator
    avwis_ibm)
set(avwis_production_executables
    avwis
    avwis_general_flow
    avwis_nasa_bump_channel
    avwis_extract_plane
    avwis_turbulent_channel
    avwis_vwis_turbulent_channel
    avwis_actuator_flow
    avwis_ibm_flow)

if (AVWIS_ENABLE_WARNINGS)
    foreach(target IN LISTS avwis_production_libraries avwis_production_executables)
        if (TARGET ${target})
            target_compile_options(${target} PRIVATE
                "$<$<COMPILE_LANG_AND_ID:CXX,GNU,Clang,AppleClang>:-Wall;-Wextra;-Wpedantic>"
                "$<$<COMPILE_LANG_AND_ID:CXX,MSVC>:/W4>"
                "$<$<COMPILE_LANG_AND_ID:CUDA,Clang>:-Wall;-Wextra>"
                "$<$<AND:$<COMPILE_LANG_AND_ID:CUDA,NVIDIA>,$<CXX_COMPILER_ID:GNU,Clang,AppleClang>>:-Xcompiler=-Wall,-Wextra>")
        endif()
    endforeach()
endif()

foreach(target IN LISTS avwis_production_executables)
    if (TARGET ${target})
        # Preserve paths to an externally installed shared AMReX or MPI library.
        set_property(TARGET ${target} PROPERTY INSTALL_RPATH_USE_LINK_PATH ON)
        install(TARGETS ${target} RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}")
    endif()
endforeach()

install(PROGRAMS "${CMAKE_CURRENT_BINARY_DIR}/test_" DESTINATION "${CMAKE_INSTALL_BINDIR}")
install(DIRECTORY examples/ DESTINATION "${CMAKE_INSTALL_DATADIR}/avwis/examples")
if (TARGET avwis_ibm_flow)
    install(PROGRAMS scripts/convert_surface.py DESTINATION "${CMAKE_INSTALL_BINDIR}"
            RENAME avwis_convert_surface)
endif()
install(FILES README.md PARAMETERS.md DESTINATION "${CMAKE_INSTALL_DATADIR}/avwis")
install(FILES inputs/mapped_pressure_wave.in DESTINATION "${CMAKE_INSTALL_DATADIR}/avwis/inputs")
if (TARGET avwis_ibm_flow)
    install(DIRECTORY cases/ibm cases/actuator DESTINATION "${CMAKE_INSTALL_DATADIR}/avwis/cases"
            PATTERN "__pycache__" EXCLUDE)
endif()
if (TARGET avwis_turbulent_channel)
    install(DIRECTORY cases/full512 DESTINATION "${CMAKE_INSTALL_DATADIR}/avwis/cases")
endif()
