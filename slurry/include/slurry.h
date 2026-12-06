// Copyright 2026 Ingo Wald
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "owl/common/math/box.h"
#include <mpi.h>

namespace slurry {
  using namespace owl::common;

  struct Context;

  /*! one brick (i.e., one regular grid of cells) of AMR volume data */
  struct Brick {
    /*! refinement level of this brick (0 = coarsest) */
    int level;
    /*! number of ghost cells (per side) that this brick's scalars
        include around its cells */
    int numGhostCells;
    /*! index of this brick's lower (non-ghost) cell, in its level's
        index space; does *not* include the ghost cells */
    vec3i org;
    /*! number of (non-ghost) cells along each axis; does *not*
        include the ghost cells. The brick's (world-space) bounds are
        thus given by `org .. org+dim`, scaled by the level's cell
        width */
    vec3i dim;
    /*! where in the scalars array (see `slrSetBricks()`) this brick's
        scalars start */
    size_t offset;
  };

  /*! a triangle mesh surface; both arrays in host memory */
  struct SurfaceGeometry {
    /*! `numVertices` vertex positions */
    vec3f *vertices;
    int    numVertices;
    /*! `numIndices` vertex index triples, one per triangle */
    vec3i *indices;
    int    numIndices;
  };

  /* specifies an orthographic camera pointing at a target position,
     with a world-space height of the image plane (width is then given
     implicitly by frame buffer aspect ratio). */
  struct OrthoCamera {
    vec3f targetPositionWeAreLookingAt;
    vec3f normalizedViewDirection;
    /*! which world-space direction is "up" in the image (i.e., along
        the frame buffer's y axis); does not have to be normalized, or
        orthogonal to the view direction (only its component
        orthogonal to the view direction gets used), but must not be
        parallel to the view direction */
    vec3f up;
    float worldSpaceHeightOfImagePlane;
    float distanceOfImagePlaneToTargetPosition;    
  };

  struct FrameBuffer {
    /* number of pixels in the frame bufefr to be
       rendered. */
    vec2i numPixels;
    
    /*! pointer to host-side memory for storing the final
      pixel values, each pixel storing one float; will
      only be filled in on rank 0 (and may be null on
      other ranks) */
    float *pixelValue;
  };
  
}

extern "C" {
  typedef struct slurry::Context *Slurry;

  /*! create and init a new slurry context that communicators over an
      mpi_dup of the commnicator passed here. all ranks have to call
      this collectively. */
  Slurry slrInit(MPI_Comm comm);
  
  /*! shut down this slurry context; release all data (on both host
      and gpu), close all mpi communicators, etc. all ranks have to
      call this collectively */
  void slrShutdown(Slurry slr);
  
  /*! sets the bricks (i.e., the volume data) to be rendered. all
      scalars across all bricks are supposed to be in host mem, stored
      contiguously in h_scalars[] array (of numScalars floats), with
      bricks specifying offsets into that array. Each rank passes its
      own (non-overlapping, leaf) bricks; all ranks have to call this
      collectively. The data gets copied, so the app can release it
      after this returns */
  void slrSetBricks(Slurry slr,
                    int numBricks, slurry::Brick *h_bricks,
                    size_t numScalars, float *h_scalars);

  /*! sets the surface geometry to be rendered, replacing any
      previously set one; the surface's arrays get copied, so the app
      can release them after this returns.

      IMPORTANT: every time this gets called, all ranks have to call
      it at the same time (collectively), and have to pass exactly
      the same surface data on each rank. I.e., surfaces are
      (currently!) *not* partitioned across ranks, but are expected
      to be replicated across all ranks. Note this may change in
      future. */
  void slrSetSurfaceGeometry(Slurry slr,
                             slurry::SurfaceGeometry surface);

  /*! schlieren-render the currently set scene, with the specified
      view config, into the specified frame buffer */
  void slrRender(Slurry slr,
                 slurry::FrameBuffer fb,
                 owl::common::vec3f knifeEdgeVector,
                 slurry::OrthoCamera camera);
                 
}
