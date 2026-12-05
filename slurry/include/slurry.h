// Copyright 2026 Ingo Wald
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "owl/common/math/box.h"
#include <mpi.h>

namespace slurry {
  using namespace owl::common;

  struct Brick {
    int level;
    int numGhostCells;
    vec3i org;
    vec3i dim;
    float *scalars;
  };

  /*! what each rank produces for each pixel, and what gets
      composited across ranks */
  struct Fragment {
    /*! each fragment type to be used with compositing:: library HAS
        to have a `float depth` member, but where, or what else is in
        that struct, is up to the app */
    float depth;

    vec3f color;
    float opacity;
  };

  /*! what each pixel ends up as after compositing */
  struct FinalCompositingResult {
    vec3f color;
  };

  /*! MPI-parallel 'over'-compositing of per-rank `Fragment`s into
      `FinalCompositingResult`s, built on top of the (templated)
      `compositing::Context` */
  struct Compositor {
    Compositor(MPI_Comm comm);
    ~Compositor();

    Compositor(const Compositor &) = delete;
    Compositor &operator=(const Compositor &) = delete;

    /*! resize frame buffer; returns this rank's local (device) buffer
        of `fbSize.x*fbSize.y` fragments to write into */
    Fragment *resize(vec2i fbSize);

    /*! composite all ranks' local fragments; returns the final
        composited (device) frame buffer on rank 0, and nullptr on all
        other ranks */
    FinalCompositingResult *run();

  private:
    /*! the actual `compositing::Context<Fragment,FinalCompositingResult>`;
        kept opaque so this header doesn't need cub/cuda */
    void *impl = nullptr;
  };

}
