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
  }

  Context::~Context()
  {
    if (bricksGroup)
      owlGroupRelease(bricksGroup);
    releaseSurfaceGeometry();
    if (module)
      owlModuleRelease(module);
    if (owl)
      owlContextDestroy(owl);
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

  void Context::render(FrameBuffer fb,
                       vec3f knifeEdgeVector,
                       OrthoCamera camera)
  {
    // TODO: actual rendering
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
