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
target_link_libraries(gemsbindings PRIVATE samseg_warnings kvlGEMSCommon)

install(TARGETS gemsbindings LIBRARY DESTINATION samseg/gems)
