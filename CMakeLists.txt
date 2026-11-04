cmake_minimum_required(VERSION 3.24)
project(samseg LANGUAGES CXX)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  message(STATUS "No build type selected - defaulting to Release")
  set(CMAKE_BUILD_TYPE "Release" CACHE STRING "Default build type" FORCE)
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

find_package(ITK 5.4 REQUIRED COMPONENTS
  ITKCommon
  ITKIOImageBase
  ITKIONIFTI
  ITKImageGrid
  ITKImageIntensity
  ITKMesh
  ITKMetricsv4
  ITKOptimizersv4
  ITKRegistrationMethodsv4
  ITKSmoothing
  ITKZLIB
  MGHIO
)
# Registers the IO factories of the components above, which KvlImage relies on to read NIfTI and MGH files.
include(${ITK_USE_FILE})

include(CheckIPOSupported)
check_ipo_supported(RESULT SAMSEG_IPO_SUPPORTED OUTPUT SAMSEG_IPO_MESSAGE LANGUAGES CXX)
if(SAMSEG_IPO_SUPPORTED)
  set(CMAKE_INTERPROCEDURAL_OPTIMIZATION_RELEASE ON)
endif()

# The numerics never read errno or floating point exception flags, and these allow math calls to be inlined and
# vectorized. Results are still reproducible for one build; it's only across compilers that they may round differently.
set(SAMSEG_OPTIMIZATION_OPTIONS "")
if(CMAKE_CXX_COMPILER_ID MATCHES "Clang" OR CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
  set(SAMSEG_OPTIMIZATION_OPTIONS -fno-math-errno -fno-trapping-math -ffp-contract=fast -fopenmp-simd)
endif()

add_library(samseg_warnings INTERFACE)
if(CMAKE_CXX_COMPILER_ID MATCHES "Clang" OR CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
  target_compile_options(samseg_warnings INTERFACE
    -Wall -Wextra
    -Wno-sign-compare -Wno-unused-parameter
  )
elseif(MSVC)
  target_compile_options(samseg_warnings INTERFACE /W3)
endif()

add_subdirectory(gems)
add_subdirectory(samseg/gems/_cxx)
