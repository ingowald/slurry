// Copyright 2025 Ingo Wald
// SPDX-License-Identifier: Apache-2.0

#include "miniApp.h"
#include "ChomboLoader.h"
#include <cuda_runtime.h>
#include <vector>
#include <string>
#include <iostream>
# define STB_IMAGE_WRITE_IMPLEMENTATION 1
# define STB_IMAGE_IMPLEMENTATION 1
# include "stb/stb_image.h"
# include "stb/stb_image_write.h"

/* has to match the name of the file used in the embed_ptx cmake macro
   used in CMakeFile */
extern "C" const char devCode_ptx[];

namespace miniApp {
  
  vec2i fbSize { 800, 800 };

  void setCamera(PerLaunchData &launchData)
  {
    launchData.camera.org_00 = vec3f(-1,-1,-1);
    launchData.camera.org_du = vec3f(2,0,0);
    launchData.camera.org_dv = vec3f(0,2,0);
    launchData.camera.dir    = vec3f(0,0,1);
  }

  /*! in this mini app, we use this to create some kind of test model;
      what geometry you want to pass to the faceIteration interface
      can be changed to whatever you want */
  faceIteration::Context *setScene(MPI_Comm comm, int gpuID)
  {
    /* sample app creates one mesh per rank, with variour different
       depth-overlapping squares */
    struct {
      int rank, size;
    } mpi;
    MPI_Comm_rank(comm,&mpi.rank);
    MPI_Comm_size(comm,&mpi.size);
    
    std::vector<vec3i> indices;
    std::vector<vec3f> vertices;

    size_t FNV_PRIME = 0x00000100000001b3ull;

    float rectSpacing =  2.f / mpi.size;
    float rectSize     = 1.f / mpi.size;
    float rectOffset  = -1.f + .25f*rectSize;
    
    float shiftPerDepth = .8f*rectSize / mpi.size;

    auto addBox = [&](int x, int y, int z, int dz)
    {
      float x0 = rectOffset + x * rectSpacing + z * shiftPerDepth;
      float y0 = rectOffset + y * rectSpacing + z * shiftPerDepth;
      float x1 = x0 + rectSize; 
      float y1 = y0 + rectSize;

      int i0 = vertices.size();
      vertices.push_back(vec3f(x0,y0,z+dz));
      vertices.push_back(vec3f(x0,y1,z+dz));
      vertices.push_back(vec3f(x1,y0,z+dz));
      vertices.push_back(vec3f(x1,y1,z+dz));
      
      indices.push_back(vec3i(i0)+vec3i(0,1,3));
      indices.push_back(vec3i(i0)+vec3i(0,3,2));
    };
    for (int z=0;z<mpi.size;z++)
      for (int y=0;y<mpi.size;y++)
        for (int x=0;x<mpi.size;x++) {
          size_t hash = 0x12345;
          hash = hash * FNV_PRIME ^ (x+123);
          hash = hash * FNV_PRIME ^ (y+456);
          int owner = (z + hash) % mpi.size;
          if (owner == mpi.rank) {
            addBox(x,y,z,0);
            addBox(x,y,z,mpi.size);
          }
        }
    // PING; PRINT(vertices.size()); 
    // for (auto v : vertices) PRINT(v);
    // PRINT(indices.size());
    // for (auto v : indices) PRINT(v);
    
    faceIteration::Context *fit
      = faceIteration::Context::init(gpuID,sizeof(UserMeshData),1,
                                     sizeof(PerLaunchData),
                                     devCode_ptx,
                                     "faceIterationCallback",
                                     "miniApp_perPixel");
    UserMeshData umd;
    umd.meshColor = owl::common::randomColor(mpi.rank+13);
    fit->setMesh(0,
                 vertices.data(),vertices.size(),
                 indices.data(),indices.size(),
                 &umd);
    // IMPORTANT: call built after all meshes have been set!
    fit->build();
    return fit;
  }
}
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
    std::cerr << "usage: ./miniApp [-o <outFileBase>] <chomboFile.hdf5>" << std::endl
              << "  -o <outFileBase> : base name for output files (default: slurry_out)"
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
  for (int i=1;i<ac;i++) {
    const std::string arg = av[i];
    if (arg == "-o") {
      if (i+1 >= ac) usage("'-o' needs an argument");
      outFileBase = av[++i];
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
  try {
    ChomboLoader chombo(chomboFileName,true);
    const int componentID = 0;
    if (rank == 0)
      std::cout << "#miniApp: loading component '"
                << chombo.componentNames[componentID] << "' of "
                << chombo.numBoxesTotal() << " boxes on "
                << chombo.levels.size() << " levels, across "
                << size << " ranks" << std::endl;
    myBoxes = chombo.loadBoxesForRank(componentID,rank,size);
    isLeafBox = chombo.computeLeafBoxes();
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
  // write this rank's leaf boxes (world-space bounds, one cube per box,
  // one pseudo-random color per box, one group per refinement level) to <outFileBase>_<rank>.obj
  // =============================================================================
  {
    char rankSuffix[32];
    snprintf(rankSuffix,sizeof(rankSuffix),"_%04d.obj",rank);
    const std::string objFileName = outFileBase+rankSuffix;
    FILE *obj = fopen(objFileName.c_str(),"w");
    if (!obj) {
      std::cerr << "#miniApp(rank " << rank << "): could not open '"
                << objFileName << "' for writing" << std::endl;
      MPI_Abort(comm,1);
    }
    fprintf(obj,"# boxes of rank %d (of %d)\n",rank,size);
    int numVertices = 0;
    int currentLevel = -1;
    int numLeafBoxesWritten = 0;
    for (auto &box : myBoxes) {
      // only write leaf boxes; skip boxes that are completely
      // covered by finer-level boxes
      if (!isLeafBox[box.level][box.boxID]) continue;
      numLeafBoxesWritten++;
      if (box.level != currentLevel) {
        currentLevel = box.level;
        fprintf(obj,"g level_%d\n",currentLevel);
      }
      const box3f bounds = box.getWorldBounds();
      // pseudo-random per-box color, hashed from (level,boxID) so it
      // is the same no matter how many ranks the boxes are spread over
      uint32_t h = uint32_t(box.level+1)*0x9E3779B9u ^ uint32_t(box.boxID+1)*0x85EBCA6Bu;
      h ^= h >> 16; h *= 0x7FEB352Du; h ^= h >> 15; h *= 0x846CA68Bu; h ^= h >> 16;
      const float r = .2f + .8f*((h      ) & 0xff)/255.f;
      const float g = .2f + .8f*((h >>  8) & 0xff)/255.f;
      const float b = .2f + .8f*((h >> 16) & 0xff)/255.f;
      // per-vertex colors via the common 'v x y z r g b' OBJ extension
      for (int i=0;i<8;i++)
        fprintf(obj,"v %f %f %f %.3f %.3f %.3f\n",
                (i & 1) ? bounds.upper.x : bounds.lower.x,
                (i & 2) ? bounds.upper.y : bounds.lower.y,
                (i & 4) ? bounds.upper.z : bounds.lower.z,
                r,g,b);
      // six quads, vertex index = 1 + numVertices + (x | y<<1 | z<<2)
      static const int faces[6][4] = {
        {0,2,3,1}, {4,5,7,6}, // -z, +z
        {0,1,5,4}, {2,6,7,3}, // -y, +y
        {0,4,6,2}, {1,3,7,5}  // -x, +x
      };
      for (auto &f : faces)
        fprintf(obj,"f %d %d %d %d\n",
                numVertices+1+f[0],numVertices+1+f[1],
                numVertices+1+f[2],numVertices+1+f[3]);
      numVertices += 8;
    }
    fclose(obj);
    std::cout << "#miniApp(rank " << rank << "): wrote " << numLeafBoxesWritten
              << " leaf boxes (of " << myBoxes.size() << ") to " << objFileName << std::endl;
  }


  MPI_Finalize();
  return 0;
}
  
