# Copyright 2025 Ingo Wald
# SPDX-License-Identifier: Apache-2.0

# the miniapp: loads a chombo AMR file across MPI ranks, and writes
# each rank's leaf boxes to an OBJ file
add_executable(miniApp
  miniApp.h
  miniApp.cpp
  ChomboLoader.h
  ChomboLoader.cpp
)

# for reading chombo AMR (hdf5) files
find_package(HDF5 REQUIRED COMPONENTS C)
target_include_directories(miniApp PRIVATE ${HDF5_INCLUDE_DIRS})
target_compile_definitions(miniApp PRIVATE ${HDF5_DEFINITIONS})
target_link_libraries(miniApp PRIVATE ${HDF5_C_LIBRARIES})

# linking the mini-app with the slurry library (`<root>/slurry/`)
target_link_libraries(miniApp PUBLIC
  slurry_static
  stb
  )

install(TARGETS miniApp
  RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
)
