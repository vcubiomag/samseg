# The ITK modules that gems and the python bindings use. The image IO modules decide which file
# formats can be read and written, next to the MGH format that gems implements itself.
set(SAMSEG_ITK_MODULES
  ITKCommon
  ITKImageFilterBase
  ITKImageFunction
  ITKImageGrid
  ITKImageIntensity
  ITKIOImageBase
  ITKIOMeta
  ITKIONIFTI
  ITKIONRRD
  ITKMesh
  ITKMetricsv4
  ITKOptimizersv4
  ITKRegistrationMethodsv4
  ITKSmoothing
  ITKTransform
  ITKZLIB
)
