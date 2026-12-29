include(cmake/TestHelpers.cmake)

function(avwis_input_test case executable)
    if (TARGET ${executable})
        avwis_add_python_test(avwis_input_${case} input_contract.py
            ${case} $<TARGET_FILE:${executable}> ${ARGN})
    endif()
endfunction()

avwis_input_test(cartesian avwis)
avwis_input_test(flow avwis_general_flow)
avwis_input_test(bump avwis_nasa_bump_channel)
avwis_input_test(ibm avwis_ibm_flow)
avwis_input_test(mac avwis_turbulent_channel)
avwis_input_test(native avwis_vwis_turbulent_channel $<TARGET_FILE:avwis_turbulent_channel>)
if (NOT AMReX_CUDA AND NOT AMReX_HIP AND NOT AMReX_SYCL)
    avwis_input_test(domain avwis)
    avwis_input_test(plot avwis)
endif()

avwis_add_test_executable(avwis_flow_csv_slab
    SOURCES tests/flow_csv_slab.cpp
    LIBRARIES avwis_general_run_io)
target_include_directories(avwis_flow_csv_slab PRIVATE applications/flow src/common)
avwis_add_python_test(avwis_flow_output flow_output.py
    --exe $<TARGET_FILE:avwis_general_flow> --csv-exe $<TARGET_FILE:avwis_flow_csv_slab>
    --work ${CMAKE_CURRENT_BINARY_DIR}/flow_output)
if (AMReX_MPI AND NOT AMReX_CUDA)
    avwis_add_python_test(avwis_flow_output_mpi flow_output.py
        --exe $<TARGET_FILE:avwis_general_flow> --csv-exe $<TARGET_FILE:avwis_flow_csv_slab>
        --work ${CMAKE_CURRENT_BINARY_DIR}/flow_output_mpi
        --mpi-exec ${MPIEXEC_EXECUTABLE} --ranks 2)
    set_tests_properties(avwis_flow_output_mpi PROPERTIES PROCESSORS 2)
endif()

avwis_input_test(contract avwis_contracts)
avwis_add_python_test(avwis_flow_data flow_data.py $<TARGET_FILE:avwis_general_flow>)
avwis_add_python_test(avwis_convert_surface_contract convert_surface.py)
avwis_add_python_test(avwis_bump_driver bump_driver.py
    $<TARGET_FILE:avwis_nasa_bump_channel> ${CMAKE_CURRENT_SOURCE_DIR}/examples/bump.in)
if (AMReX_MPI AND NOT AMReX_CUDA AND NOT AMReX_HIP AND NOT AMReX_SYCL)
    avwis_add_python_test(avwis_input_plot_mpi input_contract.py
        plot $<TARGET_FILE:avwis> --mpi-exec ${MPIEXEC_EXECUTABLE})
    set_tests_properties(avwis_input_plot_mpi PROPERTIES PROCESSORS 2)
endif()
if (TARGET avwis_extract_plane)
    avwis_add_python_test(avwis_extract_plane_contract ibm/extract_plane.py
        $<TARGET_FILE:avwis_ibm_flow> $<TARGET_FILE:avwis_extract_plane>)
endif()
