// Copyright 2025 Ingo Wald
// SPDX-License-Identifier: Apache-2.0

#include "miniApp.h"
#include "ChomboLoader.h"
#include <cuda_runtime.h>
#include <vector>
#include <string>
#include <iostream>
#include <algorithm>
#include <cmath>
#include <stdexcept>
# define STB_IMAGE_WRITE_IMPLEMENTATION 1
# define STB_IMAGE_IMPLEMENTATION 1
# include "stb/stb_image.h"
# include "stb/stb_image_write.h"

using namespace miniApp;

/*! prints usage (on rank 0 only). If `error` is non-empty, first
    prints that error message to stderr, and after printing usage
    exits the program with an error code. Must be called after
    MPI_Init(), and by all ranks. */
void usage(const std::string &error)
{
  int rank = 0;
  MPI_Comm_rank(MPI_COMM_WORLD,&rank);
  if (rank == 0) {
    if (!error.empty())
      std::cerr << "error: " << error << std::endl << std::endl;
    std::cerr << "usage: ./miniApp [-o <outFileBase>] [camera options] <chomboFile.hdf5>" << std::endl
              << "  -o <outFileBase> : base name for output files; writes <outFileBase>.png (default: slurry_out)"
              << std::endl
              << "  -field <name>    : which chombo component (scalar field) to load (default: Density)" << std::endl
              << "  -fbSize x y      : frame buffer size in pixels (default: 1600 1200)" << std::endl
              << "  --intensity-scale s : scale for pixel values in the png: each pixel" << std::endl
              << "                     is |value|*s/(max |value|), clamped to [0,1] (default: 1)" << std::endl
              << "camera options (orthographic camera):" << std::endl
              << "  -at x y z        : camera target position (default: center of world bounds)" << std::endl
              << "  -dir x y z       : camera view direction (default: 1 3 2)" << std::endl
              << "  -up x y z        : camera up vector (default: 0 0 1)" << std::endl
              << "  -dist d          : distance of image plane to target (default: length of world bounds diagonal)" << std::endl
              << "  -height h        : world-space height of image plane (default: z extent of world bounds)"
              << std::endl;
  }
  if (!error.empty()) {
    MPI_Finalize();
    exit(1);
  }
}

int main(int ac, char **av)
{
  MPI_Comm comm = MPI_COMM_WORLD;
  // =============================================================================
  // init GPU - probably need to do some cleverness to figure ouw
  // which GPU you want to use per rank. or rely on
  // CUDA_VISIBLE_DEVICES being set...
  // =============================================================================
  int gpuID = 0;
  cudaSetDevice(gpuID);
  cudaFree(0);

  // =============================================================================
  // nit MPI - do this after gpu init so mpi can pick up on gpu.
  // =============================================================================
  int required = MPI_THREAD_MULTIPLE;
  int provided = 0;
  MPI_Init_thread(&ac,&av,required,&provided);
  int rank, size;
  MPI_Comm_rank(comm,&rank);
  MPI_Comm_size(comm,&size);

  // =============================================================================
  // parse command line - do this after MPI_Init, which may remove
  // its own arguments from `av`
  // =============================================================================
  std::string outFileBase = "slurry_out";
  std::string chomboFileName;
  /*! the (orthographic) camera; target and distance default to
      values derived from the world bounds (once those are known),
      unless specified on the command line */
  slurry::OrthoCamera camera;
  camera.targetPositionWeAreLookingAt = vec3f(0.f,0.f,0.f);
  camera.normalizedViewDirection = vec3f(1.f,3.f,2.f);
  bool cameraTargetSpecified = false;
  bool cameraDistSpecified = false;
  bool cameraHeightSpecified = false;
  camera.up = vec3f(0.f,0.f,1.f);
  camera.worldSpaceHeightOfImagePlane = 1.f;
  camera.distanceOfImagePlaneToTargetPosition = 1.f;

  /*! parses av[i] as a float, printing usage (and exiting) if it isn't one */
  auto parseFloat = [&](int i, const std::string &option) -> float {
    try {
      size_t numChars = 0;
      const float f = std::stof(av[i],&numChars);
      if (av[i][numChars] != 0) throw std::invalid_argument(av[i]);
      return f;
    } catch (const std::exception &) {
      usage("invalid number '"+std::string(av[i])+"' for '"+option+"'");
      return 0.f;
    }
  };
  /*! parses av[i] as a positive int, printing usage (and exiting) if
      it isn't one */
  auto parsePositiveInt = [&](int i, const std::string &option) -> int {
    try {
      size_t numChars = 0;
      const int v = std::stoi(av[i],&numChars);
      if (av[i][numChars] != 0 || v <= 0) throw std::invalid_argument(av[i]);
      return v;
    } catch (const std::exception &) {
      usage("invalid positive integer '"+std::string(av[i])+"' for '"+option+"'");
      return 0;
    }
  };
  auto parseVec3f = [&](int &i, const std::string &option) -> vec3f {
    if (i+3 >= ac) usage("'"+option+"' needs three arguments (x y z)");
    const float x = parseFloat(++i,option);
    const float y = parseFloat(++i,option);
    const float z = parseFloat(++i,option);
    return vec3f(x,y,z);
  };
  auto parseOneFloat = [&](int &i, const std::string &option) -> float {
    if (i+1 >= ac) usage("'"+option+"' needs an argument");
    return parseFloat(++i,option);
  };

  /*! name of the chombo component (scalar field) to load */
  std::string fieldName = "Density";
  /*! size of the frame buffer to render, in pixels */
  vec2i fbSize(1600,1200);
  /*! scale for the pixel values written to the png */
  float intensityScale = 1.f;

  for (int i=1;i<ac;i++) {
    const std::string arg = av[i];
    if (arg == "-o") {
      if (i+1 >= ac) usage("'-o' needs an argument");
      outFileBase = av[++i];
    } else if (arg == "-field") {
      if (i+1 >= ac) usage("'-field' needs an argument");
      fieldName = av[++i];
    } else if (arg == "-fbSize") {
      if (i+2 >= ac) usage("'-fbSize' needs two arguments (x y)");
      fbSize.x = parsePositiveInt(++i,arg);
      fbSize.y = parsePositiveInt(++i,arg);
    } else if (arg == "--intensity-scale") {
      intensityScale = parseOneFloat(i,arg);
    } else if (arg == "-at") {
      camera.targetPositionWeAreLookingAt = parseVec3f(i,arg);
      cameraTargetSpecified = true;
    } else if (arg == "-dir") {
      camera.normalizedViewDirection = parseVec3f(i,arg);
    } else if (arg == "-up") {
      camera.up = parseVec3f(i,arg);
    } else if (arg == "-dist") {
      camera.distanceOfImagePlaneToTargetPosition = parseOneFloat(i,arg);
      cameraDistSpecified = true;
    } else if (arg == "-height") {
      camera.worldSpaceHeightOfImagePlane = parseOneFloat(i,arg);
      cameraHeightSpecified = true;
    } else if (arg == "-h" || arg == "--help") {
      usage("");
      MPI_Finalize();
      exit(0);
    } else if (arg[0] == '-') {
      usage("unknown command line argument '"+arg+"'");
    } else {
      chomboFileName = arg;
    }
  }
  if (chomboFileName.empty())
    usage("no input file specified");
    
  // =============================================================================
  // load this rank's share of the chombo boxes (round-robin across
  // ranks, over all levels)
  // =============================================================================
  std::vector<ChomboLoader::BoxData> myBoxes;
  std::vector<std::vector<bool>> isLeafBox;
  /*! refinement of each level relative to level 0 */
  std::vector<int> absRefinementOfLevel;
  try {
    ChomboLoader chombo(chomboFileName,true);
    const int componentID = chombo.findComponent(fieldName);
    if (componentID < 0) {
      std::string available;
      for (auto &name : chombo.componentNames)
        available += (available.empty() ? "" : ", ") + name;
      throw std::runtime_error("file has no component '"+fieldName
                               +"' (available: "+available+")");
    }
    if (rank == 0)
      std::cout << "#miniApp: loading component '"
                << chombo.componentNames[componentID] << "' of "
                << chombo.numBoxesTotal() << " boxes on "
                << chombo.levels.size() << " levels, across "
                << size << " ranks" << std::endl;
    myBoxes = chombo.loadBoxesForRank(componentID,rank,size);
    isLeafBox = chombo.computeLeafBoxes();
    for (auto &level : chombo.levels)
      absRefinementOfLevel.push_back(level.absRefinement);
  } catch (const std::exception &e) {
    std::cerr << "#miniApp(rank " << rank << "): " << e.what() << std::endl;
    MPI_Abort(comm,1);
  }

  size_t myNumCells = 0;
  box3f myBounds;
  for (auto &box : myBoxes) {
    myNumCells += box.scalars.size();
    myBounds.extend(box.getWorldBounds());
  }
  std::cout << "#miniApp(rank " << rank << "): loaded " << myBoxes.size()
            << " boxes, " << myNumCells << " cells (incl. ghost cells), world bounds "
            << myBounds << std::endl;



  // =============================================================================
  // hand this rank's leaf boxes to slurry, as slurry::Bricks.
  //
  // slurry assumes cells on its level 0 have width 1, and each finer
  // level halves the cell width. Chombo levels may refine by other
  // factors (e.g., 4), so we pass log2(refinement relative to chombo
  // level 0) as each brick's slurry level; chombo cell indices then
  // map 1:1 to slurry's, and world space is chombo's divided by
  // chombo's level-0 cell width.
  // =============================================================================
  std::vector<slurry::Brick> bricks;
  std::vector<float> scalars;
  for (auto &box : myBoxes) {
    if (!isLeafBox[box.level][box.boxID]) continue;
    const int absRefinement = absRefinementOfLevel[box.level];
    int slurryLevel = 0;
    while ((1<<slurryLevel) < absRefinement) slurryLevel++;
    if ((1<<slurryLevel) != absRefinement
        || box.numGhostCells.x != box.numGhostCells.y
        || box.numGhostCells.x != box.numGhostCells.z) {
      std::cerr << "#miniApp(rank " << rank << "): can't express chombo level "
                << box.level << " (refinement " << absRefinement
                << ", ghost cells " << box.numGhostCells
                << ") as a slurry brick" << std::endl;
      MPI_Abort(comm,1);
    }
    slurry::Brick brick;
    brick.level = slurryLevel;
    brick.numGhostCells = box.numGhostCells.x;
    brick.org = box.cells.lower;
    brick.dim = box.dims();
    brick.offset = scalars.size();
    bricks.push_back(brick);
    scalars.insert(scalars.end(),box.scalars.begin(),box.scalars.end());
    // we don't need this box's scalars any more; free them
    std::vector<float>().swap(box.scalars);
  }

  // =============================================================================
  // compute the world-space bounding box of this rank's bricks (in
  // slurry's world space, i.e., cells on slurry level L have width
  // 1/2^L), then reduce across all ranks to get the global bounds
  // =============================================================================
  box3f localBounds;  // default-constructed box3f is empty
  for (auto &brick : bricks) {
    const float cellWidth = 1.f/float(1<<brick.level);
    localBounds.extend(box3f(vec3f(brick.org)*cellWidth,
                             vec3f(brick.org+brick.dim)*cellWidth));
  }
  box3f worldBounds;
  MPI_Allreduce(&localBounds.lower,&worldBounds.lower,3,MPI_FLOAT,MPI_MIN,comm);
  MPI_Allreduce(&localBounds.upper,&worldBounds.upper,3,MPI_FLOAT,MPI_MAX,comm);
  std::cout << "#miniApp(rank " << rank << "): local bricks bounds "
            << localBounds << std::endl;
  if (rank == 0)
    std::cout << "#miniApp: global world bounds " << worldBounds << std::endl;

  // finalize the camera: default target, distance, and image plane
  // height from the world bounds (unless specified on the command
  // line), and normalize the view direction
  if (!cameraTargetSpecified)
    camera.targetPositionWeAreLookingAt = worldBounds.center();
  if (!cameraDistSpecified)
    camera.distanceOfImagePlaneToTargetPosition = length(worldBounds.size());
  if (!cameraHeightSpecified)
    camera.worldSpaceHeightOfImagePlane = worldBounds.size().z;
  if (length(camera.normalizedViewDirection) == 0.f) {
    if (rank == 0)
      std::cerr << "#miniApp: camera direction must not be zero" << std::endl;
    // (all ranks get here, so exit cleanly rather than MPI_Abort,
    // which could kill rank 0 before its error message got printed)
    MPI_Finalize();
    exit(1);
  }
  camera.normalizedViewDirection = normalize(camera.normalizedViewDirection);
  if (length(cross(camera.normalizedViewDirection,camera.up))
      <= 1e-3f*length(camera.up)) {
    if (rank == 0)
      std::cerr << "#miniApp: camera up vector " << camera.up
                << " must not be (nearly) parallel to view direction "
                << camera.normalizedViewDirection << std::endl;
    MPI_Finalize();
    exit(1);
  }
  if (rank == 0)
    std::cout << "#miniApp: camera at " << camera.targetPositionWeAreLookingAt
              << ", dir " << camera.normalizedViewDirection
              << ", up " << camera.up
              << ", dist " << camera.distanceOfImagePlaneToTargetPosition
              << ", height " << camera.worldSpaceHeightOfImagePlane << std::endl;

  Slurry slr = slrInit(comm);
  slrSetBricks(slr,(int)bricks.size(),bricks.data(),scalars.size(),scalars.data());
  std::cout << "#miniApp(rank " << rank << "): passed " << bricks.size()
            << " bricks (" << scalars.size() << " scalars) to slurry" << std::endl;

  // =============================================================================
  // render one frame
  // =============================================================================
  // only rank 0 gets the final pixels, so only rank 0 needs memory
  // for them; all other ranks pass a null pointer
  std::vector<float> pixels;
  if (rank == 0)
    pixels.resize(size_t(fbSize.x)*fbSize.y);
  slurry::FrameBuffer fb;
  fb.numPixels = fbSize;
  fb.pixelValue = (rank == 0) ? pixels.data() : nullptr;
  // TODO: knife edge vector isn't used by slurry yet; make this
  // configurable once it is
  const vec3f knifeEdgeVector(1.f,0.f,0.f);
  slrRender(slr,fb,knifeEdgeVector,camera);
  if (rank == 0)
    std::cout << "#miniApp: rendered " << fbSize.x << "x" << fbSize.y
              << " frame" << std::endl;

  // =============================================================================
  // rank 0: save the frame as a grayscale png, showing each pixel's
  // absolute value, times the intensity scale, divided by the largest
  // absolute value in the frame, clamped to [0,1]
  // =============================================================================
  if (rank == 0) {
    float maxAbsValue = 0.f;
    for (float v : pixels)
      maxAbsValue = std::max(maxAbsValue,fabsf(v));

    // pixel row 0 is the *bottom* of the image plane (camera org_00),
    // but the first row of a png is its top, so flip vertically
    std::vector<uint8_t> gray(pixels.size());
    for (int iy=0;iy<fbSize.y;iy++)
      for (int ix=0;ix<fbSize.x;ix++) {
        const float v = pixels[ix+size_t(fbSize.x)*iy];
        const float scaled
          = (maxAbsValue > 0.f) ? fabsf(v)*intensityScale/maxAbsValue : 0.f;
        const float clamped = std::max(0.f,std::min(1.f,scaled));
        gray[ix+size_t(fbSize.x)*(fbSize.y-1-iy)]
          = (uint8_t)std::min(255.f,clamped*256.f);
      }
    const std::string pngFileName = outFileBase+".png";
    if (!stbi_write_png(pngFileName.c_str(),fbSize.x,fbSize.y,1,
                        gray.data(),fbSize.x))
      std::cerr << "#miniApp: could not write '" << pngFileName << "'" << std::endl;
    else
      std::cout << "#miniApp: wrote " << pngFileName << " (max abs value "
                << maxAbsValue << ", intensity scale " << intensityScale
                << ")" << std::endl;
  }
  slrShutdown(slr);

  MPI_Finalize();
  return 0;
}
  
