// Copyright 2026 Ingo Wald
// SPDX-License-Identifier: Apache-2.0

/*! types shared between slurry's host code (slurry.cu) and its owl
    device programs (slurry.dev.cu) */

#pragma once

#include "slurry.h"
#include <optix_types.h>

namespace slurry {
  using namespace owl::common;

  /*! geometry data for the owl user geometry that holds all of this
      rank's bricks, one primitive per brick */
  struct BricksGeom {
    /*! this rank's bricks (in device memory), indexed by primitive ID */
    Brick *d_bricks;
    /*! all scalars of all of this rank's bricks (in device memory);
        each brick's `offset` says where in here its scalars start */
    float *d_scalars;

    /*! trilinearly interpolates the given brick's scalars at the given
        world-space position; see definition below for details */
    inline __both__
    float sampleBrick(const Brick &brick, vec3f worldPosition) const;
  };

  /*! geometry data for the owl triangles geometry holding this
      rank's surface geometry */
  struct SurfaceGeom {
    /*! the surface's vertices (in device memory) */
    vec3f *vertices;
    /*! the surface's vertex index triples, one per triangle (in device
        memory) */
    vec3i *indices;
  };

  /*! orthographic camera, in device-friendly form: the ray for
      pixel (x,y) of a WxH launch starts at `org_00 + (x+.5)/W*org_du
      + (y+.5)/H*org_dv`, and goes along `dir` */
  struct Camera {
    vec3f org_00;
    vec3f org_du;
    vec3f org_dv;
    vec3f dir;
  };

  /*! the optix launch parameters (`optixLaunchParams` on the device)
      shared by all of slurry's device programs; launched with one
      thread per pixel by `slurryRG` */
  struct OptixGlobals {
    Camera camera;
    /*! the surface geometry's top-level instance group */
    OptixTraversableHandle surfaceWorld;
    /*! the bricks' top-level instance group */
    OptixTraversableHandle bricksWorld;
    /*! world-space bounding box of all ranks' bricks (empty if no
        bricks have been set) */
    box3f worldBounds;
    /*! one float per pixel (launch index), in device memory, `x +
        y*launchDims.x`; `slurryRG` writes each pixel's
        `BricksPRD::integral` into this */
    float *d_fragments;
  };

  /*! per-ray data for rays traced against the surface geometry */
  struct SurfacePRD {
    /*! distance to the closest surface hit; stays at infinity if the
        ray doesn't hit any surface */
    float t_hit = INFINITY;
  };

  /*! TinyMT32: a small, fast, GPU-friendly variant of the Mersenne
      Twister (Saito & Matsumoto), with only 127 bits of state (4
      uint32s, so cheap to keep in a PRD) and a period of 2^127-1.
      Uses the reference implementation's default parameters
      (mat1/mat2/tmat), so a given seed produces the same sequence as
      the reference `tinymt32_init()` / `tinymt32_generate_uint32()` */
  struct TinyMT32 {
    enum : uint32_t {
      MAT1 = 0x8f7011eeu,
      MAT2 = 0xfc78ff1fu,
      TMAT = 0x3793fdffu,
      MASK = 0x7fffffffu
    };

    inline __both__ TinyMT32() {}
    inline __both__ TinyMT32(uint32_t seed) { init(seed); }

    /*! (re-)initializes the state from the given seed */
    inline __both__ void init(uint32_t seed)
    {
      state[0] = seed;
      state[1] = MAT1;
      state[2] = MAT2;
      state[3] = TMAT;
      for (int i=1;i<8;i++)
        state[i&3] ^= i + 1812433253u
          * (state[(i-1)&3] ^ (state[(i-1)&3] >> 30));
      // period certification: the all-zero state is not allowed
      if ((state[0] & MASK) == 0 && state[1] == 0 && state[2] == 0 && state[3] == 0) {
        state[0] = 'T'; state[1] = 'I'; state[2] = 'N'; state[3] = 'Y';
      }
      for (int i=0;i<8;i++)
        nextState();
    }

    /*! returns the next pseudo-random 32-bit unsigned int */
    inline __both__ uint32_t nextUInt()
    {
      nextState();
      uint32_t t0 = state[3];
      const uint32_t t1 = state[0] + (state[2] >> 8);
      t0 ^= t1;
      t0 ^= (0u-(t1 & 1u)) & TMAT;
      return t0;
    }

    /*! returns the next pseudo-random float in [0,1) */
    inline __both__ float nextFloat()
    { return (nextUInt() >> 8) * (1.f/16777216.f); }

    /*! shorthand for `nextFloat()` */
    inline __both__ float operator()() { return nextFloat(); }

  private:
    inline __both__ void nextState()
    {
      uint32_t y = state[3];
      uint32_t x = (state[0] & MASK) ^ state[1] ^ state[2];
      x ^= (x << 1);
      y ^= (y >> 1) ^ x;
      state[0] = state[1];
      state[1] = state[2];
      state[2] = x ^ (y << 10);
      state[3] = y;
      const uint32_t m = 0u-(y & 1u);
      state[1] ^= m & MAT1;
      state[2] ^= m & MAT2;
    }

    uint32_t state[4];
  };

  /*! per-ray data for rays traced through the bricks */
  struct BricksPRD {
    /*! integral along the ray through the bricks */
    float integral = 0.f;
    /*! per-ray random number generator; seeded by `slurryRG` from the
        ray's launch index */
    TinyMT32 rng;
  };

  /*! width of a cell on the given refinement level. ASSUMPTION
      (`Brick` doesn't say yet): cells on level 0 have width 1, and
      each finer level halves the cell width (refinement ratio 2) */
  inline __both__ float getCellWidth(int level)
  { return 1.f/float(1<<level); }

  /*! world-space bounds of the (non-ghost) cells of a brick.

      ASSUMPTIONS (`Brick` doesn't say yet): cells on level 0 have
      width 1, each finer level halves the cell width (refinement
      ratio 2), and `org`/`dim` describe the brick's cells *without*
      ghost cells, in its level's index space */
  inline __both__ box3f getWorldBounds(const Brick &brick)
  {
    const float cellWidth = getCellWidth(brick.level);
    return box3f(vec3f(brick.org)*cellWidth,
                 vec3f(brick.org+brick.dim)*cellWidth);
  }

  /*! trilinearly interpolates the given brick's scalars at the given
      world-space position.

      The scalars are defined at the cell *centers*: the center of
      (non-ghost) cell `i` (in the brick's level's index space, so
      `org <= i < org+dim`) is at `(i+.5)*cellWidth`. Each brick's
      scalars (starting at `d_scalars[brick.offset]`) cover its
      cells plus `numGhostCells` ghost cells on each side, i.e., a
      grid of `dim+2*numGhostCells` values per axis, stored x-fastest
      (ASSUMPTION; same layout as written by miniApp's ChomboLoader).

      With at least one ghost cell, any position inside the brick's
      bounds (see `getWorldBounds()`) has all eight neighboring cell
      centers inside that grid; positions farther out (or without
      ghost cells) get clamped to the grid's outermost cell centers */
  inline __both__
  float BricksGeom::sampleBrick(const Brick &brick, vec3f worldPosition) const
  {
    const float cellWidth = getCellWidth(brick.level);
    const vec3i numValues = brick.dim + vec3i(2*brick.numGhostCells);

    // position in "value index space" of this brick's scalars, in
    // which value (0,0,0) (the lower-left ghost cell) is at the origin
    const vec3f p
      = worldPosition*(1.f/cellWidth)
      - vec3f(brick.org - vec3i(brick.numGhostCells))
      - vec3f(.5f);

    // clamp to the outermost cell centers, then find the lower of the
    // two neighboring cell centers (and the weight of the upper) per
    // axis
    const vec3f maxP = vec3f(numValues - vec3i(1));
    const vec3f pc = max(vec3f(0.f),min(maxP,p));
    const vec3i i0 = min(vec3i(pc),max(vec3i(0),numValues-vec3i(2)));
    const vec3i i1 = min(i0+vec3i(1),numValues-vec3i(1));
    const vec3f f  = pc - vec3f(i0);

    const float *values = d_scalars + brick.offset;
    auto value = [&](int x, int y, int z) -> float {
      return values[x + size_t(numValues.x)*(y + size_t(numValues.y)*z)];
    };

    const float v00 = (1.f-f.x)*value(i0.x,i0.y,i0.z) + f.x*value(i1.x,i0.y,i0.z);
    const float v10 = (1.f-f.x)*value(i0.x,i1.y,i0.z) + f.x*value(i1.x,i1.y,i0.z);
    const float v01 = (1.f-f.x)*value(i0.x,i0.y,i1.z) + f.x*value(i1.x,i0.y,i1.z);
    const float v11 = (1.f-f.x)*value(i0.x,i1.y,i1.z) + f.x*value(i1.x,i1.y,i1.z);
    const float v0  = (1.f-f.y)*v00 + f.y*v10;
    const float v1  = (1.f-f.y)*v01 + f.y*v11;
    return (1.f-f.z)*v0 + f.z*v1;
  }

}
