cmake_minimum_required(VERSION 3.20)
project(dec_cutcell LANGUAGES CXX)
find_package(AMReX CONFIG REQUIRED)
add_executable(dec2d main.cpp)
target_compile_features(dec2d PRIVATE cxx_std_17)
target_link_libraries(dec2d PRIVATE AMReX::amrex_2d)
enable_testing()
foreach(test IN ITEMS static moving)
    add_test(NAME ${test} COMMAND dec2d mode=${test})
endforeach()
add_executable(slab slab.cpp)
target_compile_features(slab PRIVATE cxx_std_17)
target_link_libraries(slab PRIVATE AMReX::amrex_2d)
add_executable(remap remap.cpp)
target_compile_features(remap PRIVATE cxx_std_17)
target_link_libraries(remap PRIVATE AMReX::amrex_2d)
add_test(NAME remap COMMAND remap)
add_test(NAME remap_clipping COMMAND remap compare=1)

option(DEC_HYBRID_TESTS "Run Python hybrid projection tests with NumPy and SciPy" OFF)
if(DEC_HYBRID_TESTS)
    find_package(Python3 COMPONENTS Interpreter REQUIRED)
    add_test(NAME hybrid COMMAND ${Python3_EXECUTABLE} -B
        ${CMAKE_CURRENT_SOURCE_DIR}/verify_hybrid.py $<TARGET_FILE:slab>)
    add_test(NAME predictor COMMAND ${Python3_EXECUTABLE} -B
        ${CMAKE_CURRENT_SOURCE_DIR}/verify_predictor.py $<TARGET_FILE:slab>)
    add_test(NAME transport COMMAND ${Python3_EXECUTABLE} -B
        ${CMAKE_CURRENT_SOURCE_DIR}/verify_transport.py $<TARGET_FILE:slab>)
    add_test(NAME momentum COMMAND ${Python3_EXECUTABLE} -B
        ${CMAKE_CURRENT_SOURCE_DIR}/verify_momentum.py $<TARGET_FILE:slab>)
    add_test(NAME wet_momentum COMMAND ${Python3_EXECUTABLE} -B
        ${CMAKE_CURRENT_SOURCE_DIR}/verify_wet.py $<TARGET_FILE:slab>)
    add_test(NAME wet_centered COMMAND ${Python3_EXECUTABLE} -B
        ${CMAKE_CURRENT_SOURCE_DIR}/verify_wet.py $<TARGET_FILE:slab> --centered)
    add_test(NAME wet_controls COMMAND ${Python3_EXECUTABLE} -B
        ${CMAKE_CURRENT_SOURCE_DIR}/verify_wet_controls.py $<TARGET_FILE:slab>)
    add_test(NAME wet_history COMMAND ${Python3_EXECUTABLE} -B
        ${CMAKE_CURRENT_SOURCE_DIR}/verify_wet.py $<TARGET_FILE:slab> --centered --face-history)
    set_tests_properties(hybrid predictor transport momentum wet_momentum wet_centered wet_controls wet_history
        PROPERTIES ENVIRONMENT "OPENBLAS_NUM_THREADS=1")
endif()
