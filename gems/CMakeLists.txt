add_library(kvlGEMSCommon STATIC
  kvlAtlasMeshAlphaDrawer.cxx
  kvlAtlasMeshCollection.cxx
  kvlAtlasMeshDeformationLBFGSOptimizer.cxx
  kvlAtlasMeshDeformationOptimizer.cxx
  kvlAtlasMeshMultiAlphaDrawer.cxx
  kvlAtlasMeshPositionCostAndGradientCalculator.cxx
  kvlAtlasMeshRasterizor.cxx
  kvlAtlasMeshToIntensityImageCostAndGradientCalculator.cxx
  kvlAtlasMeshToPointSetCostAndGradientCalculator.cxx
  kvlAtlasMeshValueDrawer.cxx
  kvlHistogrammer.cxx
  kvlMutualInformationCostAndGradientCalculator.cxx
)
target_include_directories(kvlGEMSCommon PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(kvlGEMSCommon
  PRIVATE samseg_warnings
  PUBLIC ${ITK_LIBRARIES}
)
