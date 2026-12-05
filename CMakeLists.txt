# Copyright 2025 Ingo Wald
# SPDX-License-Identifier: Apache-2.0

set(CMAKE_BUILD_TYPE_INIT "Release")
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

cmake_minimum_required(VERSION 3.16)
cmake_policy(SET CMP0048 NEW)
project(Slurry VERSION 0.1.0 LANGUAGES C CXX CUDA)

if(NOT SET_UP_CONFIGURATIONS_DONE)
  set(SET_UP_CONFIGURATIONS_DONE 1)

  # No reason to set CMAKE_CONFIGURATION_TYPES if it's not a multiconfig generator
  # Also no reason mess with CMAKE_BUILD_TYPE if it's a multiconfig generator.
  if(CMAKE_CONFIGURATION_TYPES) # multiconfig generator?
    set(CMAKE_CONFIGURATION_TYPES "Debug;Release" CACHE STRING "" FORCE) 
  else()
    if(NOT CMAKE_BUILD_TYPE)
      #            message("Defaulting to release build.")
      set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
    endif()
    set_property(CACHE CMAKE_BUILD_TYPE PROPERTY HELPSTRING "Choose the type of build")
    # set the valid options for cmake-gui drop-down list
    set_property(CACHE CMAKE_BUILD_TYPE PROPERTY STRINGS "Debug;Release")
  endif()
endif()

SET(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${PROJECT_BINARY_DIR})
SET(CMAKE_LIBRARY_OUTPUT_DIRECTORY ${PROJECT_BINARY_DIR})
SET(CMAKE_ARCHIVE_OUTPUT_DIRECTORY ${PROJECT_BINARY_DIR})

set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CUDA_SEPARABLE_COMPILATION ON)

set(CMAKE_CUDA_ARCHITECTURES native)

# ------------------------------------------------------------------
# install setup: standard GNU install dirs
# ------------------------------------------------------------------
include(GNUInstallDirs)

add_subdirectory(submodules/owl EXCLUDE_FROM_ALL)
# slurry links owl statically (owl_static). owl has no install rules
# when used as a subproject, so install the static owl lib (needed by
# anybody linking against the installed static slurry libs) and the
# owl headers that slurry's public headers depend on
install(TARGETS owl_static
  ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
)
install(DIRECTORY submodules/owl/include/owl
  DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
)
add_library(stb INTERFACE)
target_include_directories(stb INTERFACE ${CMAKE_CURRENT_LIST_DIR}/submodules)

add_subdirectory(slurry)
add_subdirectory(faceIteration)
add_subdirectory(compositing)

add_subdirectory(miniApp buildDir_miniApp)

