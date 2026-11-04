add_library(kvlGEMSCommon STATIC
  kvlAtlasMeshCollection.cxx
  kvlAtlasMeshDeformationLBFGSOptimizer.cxx
  kvlAtlasMeshDeformationOptimizer.cxx
  kvlAtlasMeshPositionCostAndGradientCalculator.cxx
  kvlAtlasMeshToIntensityImageCostAndGradientCalculator.cxx
  kvlAtlasMeshToPointSetCostAndGradientCalculator.cxx
  kvlMutualInformationCostAndGradientCalculator.cxx
  kvlTetrahedronTable.cxx
)
target_include_directories(kvlGEMSCommon PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_options(kvlGEMSCommon PUBLIC ${SAMSEG_OPTIMIZATION_OPTIONS})
target_link_libraries(kvlGEMSCommon
  PRIVATE samseg_warnings
  PUBLIC ${ITK_LIBRARIES}
)
if(APPLE)
  # Floating point std::from_chars is marked unavailable for the old macOS SDK that conda-forge targets, but is
  # provided by the libc++ from conda that this links against.
  target_compile_definitions(kvlGEMSCommon PRIVATE _LIBCPP_DISABLE_AVAILABILITY)
endif()
