# Copyright 2026 Ingo Wald
# SPDX-License-Identifier: Apache-2.0

add_library(slurry_static STATIC
  include/slurry.h
  slurry.cu
)
target_link_libraries(slurry_static PUBLIC compositing owl::owl_static)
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
