find_package(Python 3.11 REQUIRED COMPONENTS Interpreter Development.Module)

execute_process(
  COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
  OUTPUT_STRIP_TRAILING_WHITESPACE OUTPUT_VARIABLE nanobind_ROOT
)
find_package(nanobind CONFIG REQUIRED)

# The ITK registration templates are instantiated in these translation units,
# so nanobind's default of building for size would slow them down.
nanobind_add_module(gemsbindings NOMINSIZE LTO
  module.cxx
  pyKvlImage.cxx
  pyKvlMesh.cxx
  pyKvlTransform.cxx
)

target_include_directories(gemsbindings PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})

# The ITK modules drag in many libraries that nothing here uses, which would all be loaded on import
if(APPLE)
  target_link_options(gemsbindings PRIVATE -Wl,-dead_strip_dylibs)
elseif(UNIX)
  target_link_options(gemsbindings PRIVATE -Wl,--as-needed)
endif()
target_link_libraries(gemsbindings PRIVATE samseg_warnings kvlGEMSCommon)

install(TARGETS gemsbindings LIBRARY DESTINATION samseg/gems)
