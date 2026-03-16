#----------------------------------------------------------------
# Generated CMake target import file for configuration "Release".
#----------------------------------------------------------------

# Commands may need to know the format version.
set(CMAKE_IMPORT_FILE_VERSION 1)

# Import target "TensorFleet::tensorfleet" for configuration "Release"
set_property(TARGET TensorFleet::tensorfleet APPEND PROPERTY IMPORTED_CONFIGURATIONS RELEASE)
set_target_properties(TensorFleet::tensorfleet PROPERTIES
  IMPORTED_LOCATION_RELEASE "${_IMPORT_PREFIX}/lib/libtensorfleet.so"
  IMPORTED_SONAME_RELEASE "libtensorfleet.so"
  )

list(APPEND _cmake_import_check_targets TensorFleet::tensorfleet )
list(APPEND _cmake_import_check_files_for_TensorFleet::tensorfleet "${_IMPORT_PREFIX}/lib/libtensorfleet.so" )

# Commands beyond this point should not need to know the version.
set(CMAKE_IMPORT_FILE_VERSION)
