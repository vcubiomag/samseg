# Initial cache to build only the part of ITK that samseg needs:
#
#   cmake -C <samseg>/cmake/ITKInitialCache.cmake [options] <ITK>
#
include(${CMAKE_CURRENT_LIST_DIR}/ITKModules.cmake)

set(ITK_BUILD_DEFAULT_MODULES OFF CACHE BOOL "Build the default ITK modules")
set(ITKGroup_Core OFF CACHE BOOL "Request building core modules")
foreach(module ${SAMSEG_ITK_MODULES})
  set(Module_${module} ON CACHE BOOL "Request building ${module}")
endforeach()
