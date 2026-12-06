// Copyright 2026 Ingo Wald
// SPDX-License-Identifier: Apache-2.0

#include "slurry.h"
#include "compositing.h"
#include "slurry.dev.h"
#include "owl/owl.h"

/*! the PTX for slurry's owl device programs (slurry.dev.cu); this
    name has to match the EMBEDDED_SYMBOL_NAMES in CMakeLists.txt */
extern "C" const char slurry_dev_ptx[];

namespace slurry {

  /*! what each rank produces for each pixel, and what gets
      composited across ranks */
  struct Fragment {
    /*! each fragment type to be used with compositing:: library HAS
        to have a `float depth` member, but where, or what else is in
        that struct, is up to the app. */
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

  typedef compositing::Context<Fragment,FinalCompositingResult> CompositingContext;

  /*! do whatever kind of compositing the app wants to do - input is a
      list of fragments sorted by a) (major) pixel ID and b) (minor)
      depth. Each rank produces exactly one fragment per pixel, so the
      total number of fragments is `numPixelsOnThisRank*numRanks`,
      sorted such that the first `numRanks` fragments are those for
      the first pixel on this rank (sorted in increasing depth), then
      `numRanks` fragments for the second pixel (again sorted in
      depth), etc. Output is one final composited value (of type
      FinalCompositingResult, whatever that might be, per pixel on
      this rank */
  __global__
  void g_localCompositing(FinalCompositingResult *results,
                          const Fragment *fragments_allRanksMyPixels,
                          /*! number of pixels we are responsible for
                            compositing on this rank */
                          int numPixelsOnThisRank,
                          /*! number of fragments (one per rank) for
                              each pixel */
                          int numRanks)
  {
    /* IMPORTANT: though we do standard 'over'-compositing here, with
       colors, alpha, etcpp; but there is no implicit assumption
       anywhere in 'composite.h' that this is what is being done. You
       can change the 'FinalCompositingResult' and 'Fragment' type to
       hold whatever you want (as long as the fragment is derived from
       `slurry::Fragment`), and do whatever compositing you want */
    int tid = threadIdx.x+blockIdx.x*blockDim.x;
    if (tid >= numPixelsOnThisRank) return;

    const Fragment *myFragments = fragments_allRanksMyPixels + tid * numRanks;
    FinalCompositingResult *myResult = results+tid;
    vec3f color = 0.f;
    float opacity = 0.f;
    for (int depth=0;depth<numRanks;depth++) {
      color   += (1.f-opacity)*myFragments[depth].opacity*myFragments[depth].color;
      opacity += (1.f-opacity)*myFragments[depth].opacity;
    }
    myResult->color = color;
  }

  /*! a c-style function that launches the cuda kernel, we need a
      separate C linkage function to pass a function pointer to the
      compositing interface (which allows that compositing interface
      to not care what kidn of compositing the user wants to do */
  void localCompositing(FinalCompositingResult *results,
                        const Fragment *fragments,
                        int numPixelsOnThisRank,
                        int numRanks)
  {
    int bs = 128;
    int nb = divRoundUp(numPixelsOnThisRank,bs);
    g_localCompositing<<<nb,bs>>>(results,fragments,numPixelsOnThisRank,numRanks);
  }

  Compositor::Compositor(MPI_Comm comm)
    : impl(new CompositingContext(comm,localCompositing))
  {}

  Compositor::~Compositor()
  {
    delete (CompositingContext *)impl;
  }

  Fragment *Compositor::resize(vec2i fbSize)
  {
    return ((CompositingContext *)impl)->resize(fbSize);
  }

  FinalCompositingResult *Compositor::run()
  {
    return ((CompositingContext *)impl)->run();
  }

}

namespace slurry {

  /*! the compositor slurry::Context uses: one float fragment per pixel
      per rank, composited into one float per pixel */
  typedef compositing::Context<float,float> FloatCompositor;

  /*! cuda kernel for `addFragmentsCompositingKernel()` */
  __global__
  void g_addFragments(float *results,
                      const float *fragments,
                      int numPixelsOnThisRank,
                      int numRanks)
  {
    int tid = threadIdx.x+blockIdx.x*blockDim.x;
    if (tid >= numPixelsOnThisRank) return;

    // fragments are NOT sorted (we run the compositor with
    // needsSorting=false, as float fragments have no depth), so
    // they're in rank-major order: rank r's fragment for pixel tid is
    // at r*numPixelsOnThisRank+tid
    float sum = 0.f;
    for (int r=0;r<numRanks;r++)
      sum += fragments[r*numPixelsOnThisRank+tid];
    results[tid] = sum;
  }

  /*! local compositing "kernel" for the slurry::Context's compositor:
      simply adds up all ranks' fragments for each pixel (order doesn't
      matter for a sum, so no sorting needed) */
  void addFragmentsCompositingKernel(float *results,
                                     const float *fragments,
                                     int numPixelsOnThisRank,
                                     int numRanks)
  {
    int bs = 128;
    int nb = divRoundUp(numPixelsOnThisRank,bs);
    if (nb > 0)
      g_addFragments<<<nb,bs>>>(results,fragments,numPixelsOnThisRank,numRanks);
  }

  /*! the actual state behind the C-API's opaque `Slurry` handle */
  struct Context {
    /*! creates a new context; communicates over a dup of `comm`. Has
        to be called collectively by all ranks in `comm` */
    Context(MPI_Comm comm);
    ~Context();

    Context(const Context &) = delete;
    Context &operator=(const Context &) = delete;

    /*! uploads (a copy of) the given surface geometry to the gpu, and
        builds a two-level owl scene over it (triangles geom ->
        `surfaceGeomGroup` -> one instance in `surfaceWorld`);
        replaces any previously set surface */
    void setSurfaceGeometry(const SurfaceGeometry &surface);

    /*! releases all owl objects of the current surface geometry (if
        any) */
    void releaseSurfaceGeometry();

    /*! uploads (a copy of) the given bricks and their scalars to the
        gpu, and builds a two-level owl scene over them (one user geom
        with one prim per brick -> `bricksGroup` -> one instance in
        `bricksWorld`); replaces any previously set bricks */
    void setBricks(int numBricks, const Brick *h_bricks,
                   size_t numScalars, const float *h_scalars);

    /*! releases all owl objects of the current bricks (if any) */
    void releaseBricks();

    /*! schlieren-render the currently set scene, with the specified
        view config, into the specified frame buffer */
    void render(FrameBuffer fb,
                vec3f knifeEdgeVector,
                OrthoCamera camera);

    struct {
      /*! our own dup of the communicator passed to slrInit() */
      MPI_Comm comm = MPI_COMM_NULL;
      int rank = -1;
      int size = -1;
    } mpi;

    /*! the owl context we render with; created on whatever GPU is
        the current CUDA device when this context gets created */
    OWLContext owl = nullptr;

    /*! the owl module holding our device programs (slurry.dev.cu) */
    OWLModule module = nullptr;

    /*! owl geom type for the surface geometry's triangles; created
        once, lives as long as the owl context */
    OWLGeomType surfaceGeomType = 0;

    /*! composites all ranks' per-pixel fragments (by adding them up,
        see `addFragmentsCompositingKernel()`); communicates over our
        own `mpi.comm` */
    FloatCompositor *compositor = nullptr;

    /*! set whenever the scene (bricks or surface geometry) changed;
        the next `render()` then rebuilds the pipeline and SBT before
        launching (and clears it again) */
    bool dirty = true;

    /*! the (single) raygen program, `slurryRG` */
    OWLRayGen rayGen = 0;
    /*! the launch params (`OptixGlobals` on the device) */
    OWLParams launchParams = 0;

    /*! fills in the launch params (camera, worlds, fragments buffer)
        for rendering the current scene with the given camera into a
        frame buffer of the given size; `d_fragments` is the
        (device-side) buffer of one float per pixel that `slurryRG`
        writes into */
    void setLaunchParams(vec2i numPixels, const OrthoCamera &camera,
                         float *d_fragments);

    /*! owl geom type for the bricks (user geometry, one prim per
        brick); created once, lives as long as the owl context */
    OWLGeomType bricksGeomType = 0;

    /*! device copies of the current bricks and their scalars, and
        the owl user geom over them (all null if none have been set) */
    struct {
      OWLBuffer bricks  = nullptr;
      OWLBuffer scalars = nullptr;
      OWLGeom   geom    = nullptr;
    } bricks;

    /*! device copies of the current surface geometry, and the owl
        triangles geom over them (all null if none has been set) */
    struct {
      OWLBuffer vertices = nullptr;
      OWLBuffer indices  = nullptr;
      OWLGeom   geom     = nullptr;
    } surface;

    /*! owl group (and accel struct) over this rank's bricks (or null
        if no bricks have been set yet) */
    OWLGroup bricksGroup = 0;
    /*! top-level owl instance group over (one instance of)
        `bricksGroup`; this is what to trace rays into (or null if no
        bricks have been set yet) */
    OWLGroup bricksWorld = 0;
    /*! world-space bounding box of *all* ranks' bricks; computed
        (collectively) in `setBricks()`; empty if none */
    box3f worldBounds;
    /*! owl group (and accel struct) over this rank's surface geometry
        (or null if no surface has been set yet) */
    OWLGroup surfaceGeomGroup = 0;
    /*! top-level owl instance group over (one instance of)
        `surfaceGeomGroup`; this is what to trace rays into (or null
        if no surface has been set yet) */
    OWLGroup surfaceWorld = 0;
  };

  Context::Context(MPI_Comm comm)
  {
    MPI_Comm_dup(comm,&mpi.comm);
    MPI_Comm_rank(mpi.comm,&mpi.rank);
    MPI_Comm_size(mpi.comm,&mpi.size);

    compositor = new FloatCompositor(mpi.comm,addFragmentsCompositingKernel);

    int gpuID = 0;
    cudaGetDevice(&gpuID);
    owl = owlContextCreate(&gpuID,1);
    module = owlModuleCreate(owl,slurry_dev_ptx);

    OWLVarDecl surfaceVars[] = {
      { "vertices", OWL_BUFPTR, OWL_OFFSETOF(SurfaceGeom,vertices) },
      { "indices",  OWL_BUFPTR, OWL_OFFSETOF(SurfaceGeom,indices) },
      { nullptr }
    };
    surfaceGeomType = owlGeomTypeCreate(owl,OWL_TRIANGLES,sizeof(SurfaceGeom),
                                        surfaceVars,-1);
    owlGeomTypeSetClosestHit(surfaceGeomType,0,module,"surfaceGeomCH");

    OWLVarDecl bricksVars[] = {
      { "d_bricks",  OWL_BUFPTR, OWL_OFFSETOF(BricksGeom,d_bricks) },
      { "d_scalars", OWL_BUFPTR, OWL_OFFSETOF(BricksGeom,d_scalars) },
      { nullptr }
    };
    bricksGeomType = owlGeomTypeCreate(owl,OWL_GEOMETRY_USER,sizeof(BricksGeom),
                                       bricksVars,-1);
    owlGeomTypeSetBoundsProg(bricksGeomType,module,"brickBounds");
    owlGeomTypeSetIntersectProg(bricksGeomType,0,module,"intersectBrick");

    rayGen = owlRayGenCreate(owl,module,"slurryRG",0,nullptr,0);

    OWLVarDecl launchParamsVars[] = {
      { "camera.org_00", OWL_FLOAT3,      OWL_OFFSETOF(OptixGlobals,camera.org_00) },
      { "camera.org_du", OWL_FLOAT3,      OWL_OFFSETOF(OptixGlobals,camera.org_du) },
      { "camera.org_dv", OWL_FLOAT3,      OWL_OFFSETOF(OptixGlobals,camera.org_dv) },
      { "camera.dir",    OWL_FLOAT3,      OWL_OFFSETOF(OptixGlobals,camera.dir) },
      { "surfaceWorld",  OWL_GROUP,       OWL_OFFSETOF(OptixGlobals,surfaceWorld) },
      { "bricksWorld",   OWL_GROUP,       OWL_OFFSETOF(OptixGlobals,bricksWorld) },
      { "worldBounds.lower", OWL_FLOAT3,  OWL_OFFSETOF(OptixGlobals,worldBounds.lower) },
      { "worldBounds.upper", OWL_FLOAT3,  OWL_OFFSETOF(OptixGlobals,worldBounds.upper) },
      { "d_fragments",   OWL_RAW_POINTER, OWL_OFFSETOF(OptixGlobals,d_fragments) },
      { nullptr }
    };
    launchParams = owlParamsCreate(owl,sizeof(OptixGlobals),launchParamsVars,-1);

    // compile all programs (the bounds program has to be built before
    // we can build any accel struct over the bricks), then link them
    // into the optix pipeline
    owlBuildPrograms(owl);
    owlBuildPipeline(owl);
  }

  Context::~Context()
  {
    releaseBricks();
    releaseSurfaceGeometry();
    if (launchParams)
      owlParamsRelease(launchParams);
    if (rayGen)
      owlRayGenRelease(rayGen);
    if (module)
      owlModuleRelease(module);
    if (owl)
      owlContextDestroy(owl);
    // (compositor uses mpi.comm, so release it before freeing that)
    delete compositor;
    if (mpi.comm != MPI_COMM_NULL)
      MPI_Comm_free(&mpi.comm);
  }

  void Context::releaseSurfaceGeometry()
  {
    if (surfaceWorld)     { owlGroupRelease(surfaceWorld);      surfaceWorld = 0; }
    if (surfaceGeomGroup) { owlGroupRelease(surfaceGeomGroup);  surfaceGeomGroup = 0; }
    if (surface.geom)     { owlGeomRelease(surface.geom);       surface.geom = nullptr; }
    if (surface.vertices) { owlBufferRelease(surface.vertices); surface.vertices = nullptr; }
    if (surface.indices)  { owlBufferRelease(surface.indices);  surface.indices = nullptr; }
  }

  void Context::setSurfaceGeometry(const SurfaceGeometry &newSurface)
  {
    releaseSurfaceGeometry();
    dirty = true;
    // an empty surface just means "no surface"
    if (newSurface.numVertices <= 0 || newSurface.numIndices <= 0)
      return;

    surface.vertices
      = owlDeviceBufferCreate(owl,OWL_FLOAT3,
                              newSurface.numVertices,newSurface.vertices);
    surface.indices
      = owlDeviceBufferCreate(owl,OWL_INT3,
                              newSurface.numIndices,newSurface.indices);

    // bottom level: one triangles geom over the surface, in a
    // triangles geom group
    surface.geom = owlGeomCreate(owl,surfaceGeomType);
    owlTrianglesSetVertices(surface.geom,surface.vertices,
                            newSurface.numVertices,sizeof(vec3f),0);
    owlTrianglesSetIndices(surface.geom,surface.indices,
                           newSurface.numIndices,sizeof(vec3i),0);
    owlGeomSetBuffer(surface.geom,"vertices",surface.vertices);
    owlGeomSetBuffer(surface.geom,"indices",surface.indices);
    surfaceGeomGroup = owlTrianglesGeomGroupCreate(owl,1,&surface.geom);
    owlGroupBuildAccel(surfaceGeomGroup);

    // top level: a single (identity-transform) instance of that group
    surfaceWorld = owlInstanceGroupCreate(owl,1,&surfaceGeomGroup);
    owlGroupBuildAccel(surfaceWorld);
  }

  void Context::releaseBricks()
  {
    if (bricksWorld)    { owlGroupRelease(bricksWorld);     bricksWorld = 0; }
    if (bricksGroup)    { owlGroupRelease(bricksGroup);     bricksGroup = 0; }
    if (bricks.geom)    { owlGeomRelease(bricks.geom);      bricks.geom = nullptr; }
    if (bricks.bricks)  { owlBufferRelease(bricks.bricks);  bricks.bricks = nullptr; }
    if (bricks.scalars) { owlBufferRelease(bricks.scalars); bricks.scalars = nullptr; }
  }

  void Context::setBricks(int numBricks, const Brick *h_bricks,
                          size_t numScalars, const float *h_scalars)
  {
    releaseBricks();
    dirty = true;

    // compute the bounds of all ranks' bricks (do this before the
    // early-out below, as this is collective across all ranks)
    box3f localBounds;
    for (int i=0;i<numBricks;i++)
      localBounds.extend(getWorldBounds(h_bricks[i]));
    MPI_Allreduce(&localBounds.lower,&worldBounds.lower,3,MPI_FLOAT,MPI_MIN,mpi.comm);
    MPI_Allreduce(&localBounds.upper,&worldBounds.upper,3,MPI_FLOAT,MPI_MAX,mpi.comm);

    // no bricks just means "no bricks" (on this rank)
    if (numBricks <= 0)
      return;

    bricks.bricks
      = owlDeviceBufferCreate(owl,OWL_USER_TYPE(Brick),numBricks,h_bricks);
    bricks.scalars
      = owlDeviceBufferCreate(owl,OWL_FLOAT,numScalars,h_scalars);

    // bottom level: one user geom, with one prim per brick
    bricks.geom = owlGeomCreate(owl,bricksGeomType);
    owlGeomSetPrimCount(bricks.geom,numBricks);
    owlGeomSetBuffer(bricks.geom,"d_bricks",bricks.bricks);
    owlGeomSetBuffer(bricks.geom,"d_scalars",bricks.scalars);
    bricksGroup = owlUserGeomGroupCreate(owl,1,&bricks.geom);
    owlGroupBuildAccel(bricksGroup);

    // top level: a single (identity-transform) instance of that group
    bricksWorld = owlInstanceGroupCreate(owl,1,&bricksGroup);
    owlGroupBuildAccel(bricksWorld);
  }

  void Context::setLaunchParams(vec2i numPixels, const OrthoCamera &camera,
                                float *d_fragments)
  {
    // compute the image plane of the orthographic camera: centered at
    // `distanceOfImagePlaneToTargetPosition` in front of the target
    // (i.e., towards where the rays come from), with the given
    // height, and width given by the frame buffer's aspect ratio.
    // The image's y axis is the camera's up vector, made orthogonal to
    // the view direction.
    const vec3f dir = normalize(camera.normalizedViewDirection);
    const vec3f center
      = camera.targetPositionWeAreLookingAt
      - camera.distanceOfImagePlaneToTargetPosition*dir;
    const vec3f right = normalize(cross(dir,camera.up));
    const vec3f up    = cross(right,dir);
    const float height = camera.worldSpaceHeightOfImagePlane;
    const float width  = height * numPixels.x / float(max(1,numPixels.y));
    const vec3f org_du = width*right;
    const vec3f org_dv = height*up;
    const vec3f org_00 = center - .5f*org_du - .5f*org_dv;

    owlParamsSet3f(launchParams,"camera.org_00",(const owl3f&)org_00);
    owlParamsSet3f(launchParams,"camera.org_du",(const owl3f&)org_du);
    owlParamsSet3f(launchParams,"camera.org_dv",(const owl3f&)org_dv);
    owlParamsSet3f(launchParams,"camera.dir",   (const owl3f&)dir);
    owlParamsSetGroup(launchParams,"surfaceWorld",surfaceWorld);
    owlParamsSetGroup(launchParams,"bricksWorld",bricksWorld);
    owlParamsSetPointer(launchParams,"d_fragments",d_fragments);
    owlParamsSet3f(launchParams,"worldBounds.lower",(const owl3f&)worldBounds.lower);
    owlParamsSet3f(launchParams,"worldBounds.upper",(const owl3f&)worldBounds.upper);
  }

  void Context::render(FrameBuffer fb,
                       vec3f knifeEdgeVector,
                       OrthoCamera camera)
  {
    // this rank's (device-side) per-pixel fragments, which slurryRG
    // writes into, and the compositor then composites across ranks
    float *d_fragments = compositor->resize(fb.numPixels);

    if (dirty) {
      owlBuildPipeline(owl);
      owlBuildSBT(owl);
      dirty = false;
    }
    setLaunchParams(fb.numPixels,camera,d_fragments);

    // trace one ray per pixel (synchronous: returns once all of
    // slurryRG's fragments have been written)
    if (fb.numPixels.x > 0 && fb.numPixels.y > 0)
      owlLaunch2D(rayGen,fb.numPixels.x,fb.numPixels.y,launchParams);

    // add up all ranks' fragments (no sorting needed for a sum, and
    // float fragments couldn't be sorted anyway); result is only
    // valid on rank 0 (null on all others)
    const float *d_result = compositor->run(/*needsSorting*/false);

    // copy the final pixels into the app's (host) frame buffer
    if (mpi.rank == 0 && fb.pixelValue && d_result)
      cudaMemcpy(fb.pixelValue,d_result,
                 size_t(fb.numPixels.x)*fb.numPixels.y*sizeof(float),
                 cudaMemcpyDeviceToHost);
  }

}

extern "C"
Slurry slrInit(MPI_Comm comm)
{
  return new slurry::Context(comm);
}

extern "C"
void slrShutdown(Slurry slr)
{
  delete slr;
}

extern "C"
void slrSetBricks(Slurry slr,
                  int numBricks, slurry::Brick *h_bricks,
                  size_t numScalars, float *h_scalars)
{
  slr->setBricks(numBricks,h_bricks,numScalars,h_scalars);
}

extern "C"
void slrSetSurfaceGeometry(Slurry slr,
                           slurry::SurfaceGeometry surface)
{
  slr->setSurfaceGeometry(surface);
}

extern "C"
void slrRender(Slurry slr,
               slurry::FrameBuffer fb,
               owl::common::vec3f knifeEdgeVector,
               slurry::OrthoCamera camera)
{
  slr->render(fb,knifeEdgeVector,camera);
}
