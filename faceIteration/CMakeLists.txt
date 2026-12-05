# Copyright 2025 Ingo Wald
# SPDX-License-Identifier: Apache-2.0

set(SOURCE_FILES
  faceIteration.h
  faceIteration.cpp
)

add_library(faceIteration STATIC ${SOURCE_FILES})
target_link_libraries(faceIteration owl::owl_static)
target_include_directories(faceIteration INTERFACE
  $<BUILD_INTERFACE:${CMAKE_CURRENT_LIST_DIR}>
  $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}/slurry>
)

install(TARGETS faceIteration
  ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
  LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
)
install(FILES faceIteration.h
  DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/slurry
)




