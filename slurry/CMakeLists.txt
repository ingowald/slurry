# Copyright 2026 Ingo Wald
# SPDX-License-Identifier: Apache-2.0

# owl device programs: compiled to PTX, and embedded into a helper
# library as `extern "C" const char slurry_dev_ptx[]`
embed_ptx(
  OUTPUT_TARGET         slurry_dev
  PTX_LINK_LIBRARIES    owl::owl_static
  SOURCES               slurry.dev.cu
  EMBEDDED_SYMBOL_NAMES slurry_dev_ptx
)
# the device programs include slurry.h (for `slurry::Brick`), which
# in turn includes mpi.h
find_package(MPI REQUIRED)
target_include_directories(slurry_dev_ptx PRIVATE ${CMAKE_CURRENT_LIST_DIR}/include)
target_link_libraries(slurry_dev_ptx PRIVATE MPI::MPI_CXX)

add_library(slurry_static STATIC
  include/slurry.h
  slurry.dev.h
  slurry.cu
)
target_link_libraries(slurry_static PUBLIC compositing owl::owl_static slurry_dev)
target_include_directories(slurry_static PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_LIST_DIR}/include>
  $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}/slurry>
)

install(TARGETS slurry_static
  ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
)
install(FILES include/slurry.h
  DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/slurry
)
