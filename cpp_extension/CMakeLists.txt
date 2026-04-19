cmake_minimum_required(VERSION 3.12)
project(negf_cpp)

# Set C++ standard
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Find required packages
find_package(pybind11 REQUIRED)
find_package(Eigen3 REQUIRED)

# OpenMP support (optional but recommended for parallel energy loops)
find_package(OpenMP)
if(OpenMP_CXX_FOUND)
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${OpenMP_CXX_FLAGS}")
    message(STATUS "OpenMP found - parallel energy integration enabled")
else()
    message(STATUS "OpenMP not found - falling back to serial energy integration")
endif()

# Create pybind11 module
pybind11_add_module(negf_cpp negf_solver.cpp)

# Link libraries
target_link_libraries(negf_cpp PRIVATE Eigen3::Eigen)
if(OpenMP_CXX_FOUND)
    target_link_libraries(negf_cpp PRIVATE OpenMP::OpenMP_CXX)
endif()

# Compiler-specific options
target_compile_definitions(negf_cpp PRIVATE VERSION_INFO=${EXAMPLE_VERSION_INFO})

# Optimization flags
if(CMAKE_BUILD_TYPE STREQUAL "Release")
    target_compile_options(negf_cpp PRIVATE -O3 -march=native)
endif()