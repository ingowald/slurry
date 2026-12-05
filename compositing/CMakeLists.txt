# Copyright 2025 Ingo Wald
# SPDX-License-Identifier: Apache-2.0

find_package(MPI REQUIRED)

set(SOURCE_FILES
  compositing.h
  compositing.cu
)

add_library(compositing STATIC ${SOURCE_FILES})
target_link_libraries(compositing owl::owl_static MPI::MPI_CXX)
target_include_directories(compositing INTERFACE
  $<BUILD_INTERFACE:${CMAKE_CURRENT_LIST_DIR}>
  $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}/slurry>
)

install(TARGETS compositing
  ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
  LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
)
install(FILES compositing.h
  DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/slurry
)





