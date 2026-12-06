// Copyright 2026 Ingo Wald
// SPDX-License-Identifier: Apache-2.0

/*! owl device programs for slurry; gets compiled to PTX and embedded
    into the slurry library (as `slurry_dev_ptx`, see CMakeLists.txt) */

#include "slurry.dev.h"
#include "owl/owl_device.h"

DECLARE_OPTIX_LAUNCH_PARAMS(slurry::OptixGlobals);

namespace slurry {

  /*! component-wise 1/x that avoids divisions by (exactly) zero, so
      axis-parallel rays still produce +/-inf in the slab test */
  inline __device__ float rcp_safe(float f)
  { return 1.f/((fabsf(f) < 1e-20f) ? copysignf(1e-20f,f) : f); }
  inline __device__ vec3f rcp_safe(vec3f v)
  { return vec3f(rcp_safe(v.x),rcp_safe(v.y),rcp_safe(v.z)); }

  /*! bounds program for the bricks' user geometry: one box per
      brick, covering its (non-ghost) cells */
  OPTIX_BOUNDS_PROGRAM(brickBounds)(const void *geomData,
                                    box3f &primBounds,
                                    const int primID)
  {
    const BricksGeom &geom = *(const BricksGeom *)geomData;
    primBounds = getWorldBounds(geom.d_bricks[primID]);
  }

  /*! intersects a ray with one brick (the brick's world-space box),
      and integrates the gradient (along the ray) over the ray's
      segment inside that brick into the ray's `BricksPRD::integral`;
      never reports an intersection (see note at end) */
  OPTIX_INTERSECT_PROGRAM(intersectBrick)()
  {
    const BricksGeom &geom = owl::getProgramData<BricksGeom>();
    const int primID = optixGetPrimitiveIndex();
    const Brick &brick = geom.d_bricks[primID];
    const box3f box = getWorldBounds(brick);

    const vec3f org = optixGetObjectRayOrigin();
    const vec3f dir = optixGetObjectRayDirection();
    float t0 = optixGetRayTmin();
    float t1 = optixGetRayTmax();

    // slab test
    const vec3f rcp = rcp_safe(dir);
    const vec3f t_lo = (box.lower - org) * rcp;
    const vec3f t_hi = (box.upper - org) * rcp;
    const vec3f t_near = min(t_lo,t_hi);
    const vec3f t_far  = max(t_lo,t_hi);
    t0 = max(t0,reduce_max(t_near));
    t1 = min(t1,reduce_min(t_far));
    if (t0 >= t1) return;

    // step through the brick at (roughly) 1/32nd of a cell width; `t` is
    // in units of the ray direction's length, so convert t1-t0 to a
    // world-space distance first
    const float cellWidth = getCellWidth(brick.level);
    const float targetStepSize = cellWidth/32.f;
    const float segmentLength = (t1-t0)*length(dir);
    const int numSteps = max(1,int(ceilf(segmentLength/targetStepSize)));

    // subdivide [t0,t1] into numSteps equal intervals, and take one
    // (jittered) sample at a random t within each interval
    BricksPRD &prd = owl::getPRD<BricksPRD>();
    const float dt = (t1-t0)/numSteps;
    // world-space length of one step, and unit-length ray direction
    const float stepSize = dt*length(dir);
    const vec3f rayDir = normalize(dir);
    for (int step=0;step<numSteps;step++) {
      const float t = t0 + (step + prd.rng())*dt;
      const vec3f P = org + t*dir;

      // gradient via central differences, at +/- half a cell width
      // around the sample position (i.e., spanning one full cell
      // width)
      const float h = .5f*cellWidth;
      const vec3f gradient
        = vec3f(geom.sampleBrick(brick,P+vec3f(h,0,0))
                - geom.sampleBrick(brick,P-vec3f(h,0,0)),
                geom.sampleBrick(brick,P+vec3f(0,h,0))
                - geom.sampleBrick(brick,P-vec3f(0,h,0)),
                geom.sampleBrick(brick,P+vec3f(0,0,h))
                - geom.sampleBrick(brick,P-vec3f(0,0,h)))
        * (1.f/(2.f*h));

      // integrate the gradient's component along the ray
      prd.integral += dot(gradient,rayDir)*stepSize;
    }

    // NOTE: we deliberately do *not* call optixReportIntersection()
    // here. All the work (integrating along the ray's segment through
    // this brick) happens right here, in the intersection program;
    // reporting a hit would shorten the ray's tmax to t0, and since
    // optix does not traverse bricks in front-to-back order, any brick
    // that gets visited later and starts beyond t0 would then be
    // culled, and never contribute to the integral. Not reporting
    // anything keeps the ray at its full length, so every brick it
    // overlaps gets visited (and since we only get non-overlapping
    // leaf bricks, each part of the ray gets integrated by only one
    // brick).
  }

  /*! closest-hit program for the surface geometry's triangles: just
      records the distance to the hit */
  OPTIX_CLOSEST_HIT_PROGRAM(surfaceGeomCH)()
  {
    SurfacePRD &prd = owl::getPRD<SurfacePRD>();
    prd.t_hit = optixGetRayTmax();
  }

  /*! slurry's (single) raygen program, one thread per pixel: traces
      one (orthographic) ray per pixel into the surface geometry
      (`optixLaunchParams.surfaceWorld`), to find the distance to the
      closest surface (or infinity, if none); then traces the same ray
      through the bricks (`optixLaunchParams.bricksWorld`), up to that
      distance, and writes the resulting integral to
      `optixLaunchParams.d_fragments` */
  OPTIX_RAYGEN_PROGRAM(slurryRG)()
  {
    const OptixGlobals &globals = optixLaunchParams;
    const Camera &camera = globals.camera;
    const vec2i pixelID = vec2i(optixGetLaunchIndex());
    const vec2i launchDims = vec2i(optixGetLaunchDimensions());

    const int pixelIdx = pixelID.x+pixelID.y*launchDims.x;

    // generate and trace NUM_SAMPLES rays for this pixel, adding each
    // sample's integral to the same fragment, and averaging at the end
    // (so fragment values don't depend on the number of samples). The
    // random number generator gets seeded once per pixel, and then
    // carried over from one sample to the next, so each sample gets a
    // different (random) position within the pixel, and different
    // (jittered) step positions through the bricks
    const int NUM_SAMPLES = 128;

    // world bounds, shrunk by one level-0 cell width on each side;
    // rays only get traced over their overlap with this box (so they
    // never start or end right on the data's boundary)
    const float shrink = getCellWidth(0);
    const box3f clipBox(globals.worldBounds.lower + vec3f(shrink),
                        globals.worldBounds.upper - vec3f(shrink));
    TinyMT32 rng(pixelIdx);
    float fragment = 0.f;
    for (int sampleID=0;sampleID<NUM_SAMPLES;sampleID++) {
      // random position within the pixel
      const float sx = rng();
      const float sy = rng();
      const vec3f org
        = camera.org_00
        + ((pixelID.x+sx)/launchDims.x)*camera.org_du
        + ((pixelID.y+sy)/launchDims.y)*camera.org_dv;

      // -------------------------------------------------------
      // step 0: clip the ray to the (shrunk) world bounds; rays that
      // don't overlap it don't contribute anything
      // -------------------------------------------------------
      const vec3f rcp = rcp_safe(camera.dir);
      const vec3f t_lo = (clipBox.lower - org) * rcp;
      const vec3f t_hi = (clipBox.upper - org) * rcp;
      const float t0 = max(0.f,reduce_max(min(t_lo,t_hi)));
      const float t1 = reduce_min(max(t_lo,t_hi));
      if (t0 >= t1)
        continue;

      // -------------------------------------------------------
      // step 1: find the closest surface hit (if any)
      // -------------------------------------------------------
      owl::Ray surfaceRay(org,camera.dir,t0,t1);
      SurfacePRD surfacePRD;
      owl::traceRay(globals.surfaceWorld,surfaceRay,surfacePRD);

      // -------------------------------------------------------
      // step 2: trace the same ray, but shortened to the closest
      // surface hit (if any), through the bricks
      // -------------------------------------------------------
      surfaceRay.tmax = min(t1,surfacePRD.t_hit);
      BricksPRD bricksPRD;
      bricksPRD.rng = rng;
      owl::traceRay(globals.bricksWorld,surfaceRay,bricksPRD);
      rng = bricksPRD.rng;

      fragment += bricksPRD.integral;
    }

    globals.d_fragments[pixelIdx] = fragment / NUM_SAMPLES;
  }

}
