// Copyright 2025 Ingo Wald
// SPDX-License-Identifier: Apache-2.0

#include "ChomboLoader.h"
#include <hdf5.h>
#include <stdexcept>
#include <algorithm>
#include <type_traits>

namespace miniApp {

  static_assert(std::is_same<hid_t,int64_t>::value,
                "ChomboLoader stores hid_t as int64_t; needs HDF5 >= 1.10");

  namespace {

    /*! closes an hdf5 object when going out of scope */
    struct H5Handle {
      H5Handle(hid_t id, herr_t (*close)(hid_t)) : id(id), close(close) {}
      ~H5Handle() { if (id >= 0) close(id); }
      H5Handle(const H5Handle &) = delete;
      H5Handle &operator=(const H5Handle &) = delete;
      operator hid_t() const { return id; }
      hid_t id;
      herr_t (*close)(hid_t);
    };

    [[noreturn]] void fail(const std::string &fileName, const std::string &what)
    {
      throw std::runtime_error("ChomboLoader('"+fileName+"'): "+what);
    }

    /*! memory layout of chombo's {lo_i,lo_j,lo_k,hi_i,hi_j,hi_k} box type */
    struct H5Box { int lo_i, lo_j, lo_k, hi_i, hi_j, hi_k; };
    struct H5IntVect { int i, j, k; };

    hid_t createBoxType()
    {
      hid_t t = H5Tcreate(H5T_COMPOUND,sizeof(H5Box));
      H5Tinsert(t,"lo_i",HOFFSET(H5Box,lo_i),H5T_NATIVE_INT);
      H5Tinsert(t,"lo_j",HOFFSET(H5Box,lo_j),H5T_NATIVE_INT);
      H5Tinsert(t,"lo_k",HOFFSET(H5Box,lo_k),H5T_NATIVE_INT);
      H5Tinsert(t,"hi_i",HOFFSET(H5Box,hi_i),H5T_NATIVE_INT);
      H5Tinsert(t,"hi_j",HOFFSET(H5Box,hi_j),H5T_NATIVE_INT);
      H5Tinsert(t,"hi_k",HOFFSET(H5Box,hi_k),H5T_NATIVE_INT);
      return t;
    }

    hid_t createIntVectType()
    {
      hid_t t = H5Tcreate(H5T_COMPOUND,sizeof(H5IntVect));
      H5Tinsert(t,"intvecti",HOFFSET(H5IntVect,i),H5T_NATIVE_INT);
      H5Tinsert(t,"intvectj",HOFFSET(H5IntVect,j),H5T_NATIVE_INT);
      H5Tinsert(t,"intvectk",HOFFSET(H5IntVect,k),H5T_NATIVE_INT);
      return t;
    }

    box3i toBox3i(const H5Box &b)
    {
      return box3i(vec3i(b.lo_i,b.lo_j,b.lo_k),vec3i(b.hi_i,b.hi_j,b.hi_k));
    }

    bool hasAttribute(hid_t obj, const char *name)
    {
      return H5Aexists(obj,name) > 0;
    }

    /*! reads a scalar attribute, converting to the given memory type */
    template<typename T>
    void readAttribute(const std::string &fileName,
                       hid_t obj, const char *name, hid_t memType, T &value)
    {
      if (!hasAttribute(obj,name))
        fail(fileName,std::string("missing attribute '")+name+"'");
      H5Handle attr(H5Aopen(obj,name,H5P_DEFAULT),H5Aclose);
      if (attr < 0 || H5Aread(attr,memType,&value) < 0)
        fail(fileName,std::string("could not read attribute '")+name+"'");
    }

    std::string readStringAttribute(const std::string &fileName,
                                    hid_t obj, const char *name)
    {
      if (!hasAttribute(obj,name))
        fail(fileName,std::string("missing attribute '")+name+"'");
      H5Handle attr(H5Aopen(obj,name,H5P_DEFAULT),H5Aclose);
      H5Handle fileType(H5Aget_type(attr),H5Tclose);
      if (H5Tget_class(fileType) != H5T_STRING)
        fail(fileName,std::string("attribute '")+name+"' is not a string");
      if (H5Tis_variable_str(fileType) > 0) {
        H5Handle memType(H5Tcopy(H5T_C_S1),H5Tclose);
        H5Tset_size(memType,H5T_VARIABLE);
        char *str = nullptr;
        if (H5Aread(attr,memType,&str) < 0)
          fail(fileName,std::string("could not read attribute '")+name+"'");
        std::string result = str ? str : "";
        H5free_memory(str);
        return result;
      }
      size_t size = H5Tget_size(fileType);
      std::vector<char> buffer(size+1,0);
      H5Handle memType(H5Tcopy(H5T_C_S1),H5Tclose);
      H5Tset_size(memType,size+1);
      if (H5Aread(attr,memType,buffer.data()) < 0)
        fail(fileName,std::string("could not read attribute '")+name+"'");
      return std::string(buffer.data());
    }

    /*! reads an entire 1D dataset */
    template<typename T>
    std::vector<T> readDataset1D(const std::string &fileName,
                                 hid_t group, const char *name, hid_t memType)
    {
      H5Handle dataset(H5Dopen2(group,name,H5P_DEFAULT),H5Dclose);
      if (dataset < 0)
        fail(fileName,std::string("could not open dataset '")+name+"'");
      H5Handle space(H5Dget_space(dataset),H5Sclose);
      hssize_t count = H5Sget_simple_extent_npoints(space);
      std::vector<T> result(count);
      if (count > 0 &&
          H5Dread(dataset,memType,H5S_ALL,H5S_ALL,H5P_DEFAULT,result.data()) < 0)
        fail(fileName,std::string("could not read dataset '")+name+"'");
      return result;
    }
  }

  ChomboLoader::ChomboLoader(const std::string &fileName,
                             bool includeGhostCells)
    : fileName(fileName),
      includeGhostCells(includeGhostCells)
  {
    file = H5Fopen(fileName.c_str(),H5F_ACC_RDONLY,H5P_DEFAULT);
    if (file < 0)
      fail(fileName,"could not open file");

    try {
      if (H5Lexists(file,"Chombo_global",H5P_DEFAULT) <= 0)
        fail(fileName,"not a Chombo file (no /Chombo_global group)");
      {
        H5Handle global(H5Gopen2(file,"Chombo_global",H5P_DEFAULT),H5Gclose);
        int spaceDim = 0;
        readAttribute(fileName,global,"SpaceDim",H5T_NATIVE_INT,spaceDim);
        if (spaceDim != 3)
          fail(fileName,"only 3D files are supported (SpaceDim="
               +std::to_string(spaceDim)+")");
      }

      int numLevels = 0, numComponents = 0;
      readAttribute(fileName,file,"num_levels",H5T_NATIVE_INT,numLevels);
      readAttribute(fileName,file,"num_components",H5T_NATIVE_INT,numComponents);
      for (int c=0;c<numComponents;c++) {
        std::string attrName = "component_"+std::to_string(c);
        componentNames.push_back(readStringAttribute(fileName,file,attrName.c_str()));
      }

      H5Handle boxType(createBoxType(),H5Tclose);
      H5Handle intVectType(createIntVectType(),H5Tclose);
      levels.resize(numLevels);
      for (int L=0;L<numLevels;L++) {
        Level &level = levels[L];
        std::string groupName = "level_"+std::to_string(L);
        H5Handle group(H5Gopen2(file,groupName.c_str(),H5P_DEFAULT),H5Gclose);
        if (group < 0)
          fail(fileName,"could not open group '"+groupName+"'");

        double dx = 0.;
        readAttribute(fileName,group,"dx",H5T_NATIVE_DOUBLE,dx);
        level.dx = (float)dx;

        // the finest level may or may not have a ref_ratio
        level.refRatio = 1;
        if (hasAttribute(group,"ref_ratio"))
          readAttribute(fileName,group,"ref_ratio",H5T_NATIVE_INT,level.refRatio);
        level.absRefinement
          = (L == 0) ? 1 : levels[L-1].absRefinement * levels[L-1].refRatio;

        H5Box domain;
        readAttribute(fileName,group,"prob_domain",boxType,domain);
        level.domain = toBox3i(domain);

        H5IntVect ghost = { 0,0,0 };
        {
          H5Handle dataAttribs(H5Gopen2(group,"data_attributes",H5P_DEFAULT),H5Gclose);
          if (dataAttribs < 0)
            fail(fileName,"no 'data_attributes' in '"+groupName+"'");
          if (hasAttribute(dataAttribs,"outputGhost"))
            readAttribute(fileName,dataAttribs,"outputGhost",intVectType,ghost);
          int comps = 0;
          readAttribute(fileName,dataAttribs,"comps",H5T_NATIVE_INT,comps);
          if (comps != numComponents)
            fail(fileName,groupName+" has "+std::to_string(comps)
                 +" components, expected "+std::to_string(numComponents));
        }
        level.ghost = vec3i(ghost.i,ghost.j,ghost.k);

        std::vector<H5Box> boxes
          = readDataset1D<H5Box>(fileName,group,"boxes",boxType);
        for (int b=0;b<(int)boxes.size();b++) {
          Box box;
          box.level = L;
          box.boxID = b;
          box.cells = toBox3i(boxes[b]);
          box.numGhostCells = includeGhostCells ? level.ghost : vec3i(0);
          box.dx = level.dx;
          level.boxes.push_back(box);
        }
        level.offsets
          = readDataset1D<int64_t>(fileName,group,"data:offsets=0",H5T_NATIVE_INT64);
        if (level.offsets.size() != level.boxes.size()+1)
          fail(fileName,groupName+": number of offsets doesn't match number of boxes");

        // sanity check that the data layout is what we think it is
        for (size_t b=0;b<level.boxes.size();b++) {
          vec3i dims = level.boxes[b].dims() + 2*level.ghost;
          int64_t expected = int64_t(dims.x)*dims.y*dims.z*numComponents;
          if (level.offsets[b+1]-level.offsets[b] != expected)
            fail(fileName,groupName+", box "+std::to_string(b)
                 +": data size doesn't match box size, ghost cells, and components");
        }
      }
    } catch (...) {
      H5Fclose(file);
      file = -1;
      throw;
    }
  }

  ChomboLoader::~ChomboLoader()
  {
    if (file >= 0) H5Fclose(file);
  }

  int ChomboLoader::findComponent(const std::string &name) const
  {
    for (int c=0;c<(int)componentNames.size();c++)
      if (componentNames[c] == name) return c;
    return -1;
  }

  size_t ChomboLoader::numBoxesTotal() const
  {
    size_t sum = 0;
    for (auto &level : levels) sum += level.boxes.size();
    return sum;
  }

  std::vector<std::vector<bool>> ChomboLoader::computeLeafBoxes() const
  {
    std::vector<std::vector<bool>> isLeaf(levels.size());
    for (int L=0;L<(int)levels.size();L++) {
      const auto &coarse = levels[L].boxes;
      isLeaf[L].assign(coarse.size(),true);
      if (L+1 >= (int)levels.size()) continue;
      const auto &fine = levels[L+1].boxes;
      const int r = levels[L].refRatio;

      // bin the finer level's boxes into a uniform grid over the
      // (fine-level) domain, so each coarse box only gets tested
      // against finer boxes that are nearby
      const box3i domain = levels[L+1].domain;
      const vec3i domainSize = domain.upper - domain.lower + vec3i(1);
      const int binSize
        = std::max(1,(std::max(domainSize.x,std::max(domainSize.y,domainSize.z))+63)/64);
      const vec3i numBins = (domainSize + vec3i(binSize-1)) / binSize;
      auto binOf = [&](vec3i c) {
        return max(vec3i(0),min(numBins-vec3i(1),(c - domain.lower) / binSize));
      };
      std::vector<std::vector<int>> bins(size_t(numBins.x)*numBins.y*numBins.z);
      auto binIdx = [&](int x, int y, int z)
      { return x + size_t(numBins.x)*(y + size_t(numBins.y)*z); };
      for (int f=0;f<(int)fine.size();f++) {
        const vec3i lo = binOf(fine[f].cells.lower), hi = binOf(fine[f].cells.upper);
        for (int z=lo.z;z<=hi.z;z++)
          for (int y=lo.y;y<=hi.y;y++)
            for (int x=lo.x;x<=hi.x;x++)
              bins[binIdx(x,y,z)].push_back(f);
      }

      // a coarse box is fully covered iff the finer boxes (which don't
      // overlap each other) cover all of its cells, refined to the
      // finer level's index space
      std::vector<int> lastSeen(fine.size(),-1);
      for (int c=0;c<(int)coarse.size();c++) {
        const box3i cf(coarse[c].cells.lower*r, (coarse[c].cells.upper+vec3i(1))*r-vec3i(1));
        const vec3i cfSize = cf.upper - cf.lower + vec3i(1);
        const int64_t needed = int64_t(cfSize.x)*cfSize.y*cfSize.z;
        int64_t covered = 0;
        const vec3i lo = binOf(cf.lower), hi = binOf(cf.upper);
        for (int z=lo.z;z<=hi.z;z++)
          for (int y=lo.y;y<=hi.y;y++)
            for (int x=lo.x;x<=hi.x;x++)
              for (int f : bins[binIdx(x,y,z)]) {
                if (lastSeen[f] == c) continue;
                lastSeen[f] = c;
                const vec3i ilo = max(cf.lower,fine[f].cells.lower);
                const vec3i ihi = min(cf.upper,fine[f].cells.upper);
                if (ilo.x > ihi.x || ilo.y > ihi.y || ilo.z > ihi.z) continue;
                const vec3i is = ihi - ilo + vec3i(1);
                covered += int64_t(is.x)*is.y*is.z;
              }
        isLeaf[L][c] = (covered < needed);
      }
    }
    return isLeaf;
  }

  ChomboLoader::BoxData ChomboLoader::loadBox(int levelID,
                                              int boxID,
                                              int componentID) const
  {
    if (levelID < 0 || levelID >= (int)levels.size())
      fail(fileName,"invalid level "+std::to_string(levelID));
    const Level &level = levels[levelID];
    if (boxID < 0 || boxID >= (int)level.boxes.size())
      fail(fileName,"invalid box "+std::to_string(boxID)
           +" on level "+std::to_string(levelID));
    if (componentID < 0 || componentID >= (int)componentNames.size())
      fail(fileName,"invalid component "+std::to_string(componentID));

    BoxData result;
    (Box &)result = level.boxes[boxID];

    // read this component's values (including ghost cells) from the
    // level's data array
    const vec3i dims = result.dims();
    const vec3i ghostedDims = dims + 2*level.ghost;
    const hsize_t numGhosted = hsize_t(ghostedDims.x)*ghostedDims.y*ghostedDims.z;
    std::vector<float> ghosted(numGhosted);
    {
      std::string groupName = "level_"+std::to_string(levelID);
      H5Handle group(H5Gopen2(file,groupName.c_str(),H5P_DEFAULT),H5Gclose);
      H5Handle dataset(H5Dopen2(group,"data:datatype=0",H5P_DEFAULT),H5Dclose);
      if (dataset < 0)
        fail(fileName,"could not open data of '"+groupName+"'");
      H5Handle fileSpace(H5Dget_space(dataset),H5Sclose);
      hsize_t begin = level.offsets[boxID] + componentID * numGhosted;
      hsize_t count = numGhosted;
      H5Sselect_hyperslab(fileSpace,H5S_SELECT_SET,&begin,nullptr,&count,nullptr);
      H5Handle memSpace(H5Screate_simple(1,&count,nullptr),H5Sclose);
      if (H5Dread(dataset,H5T_NATIVE_FLOAT,memSpace,fileSpace,
                  H5P_DEFAULT,ghosted.data()) < 0)
        fail(fileName,"could not read box "+std::to_string(boxID)
             +" of '"+groupName+"'");
    }

    if (includeGhostCells) {
      result.scalars = std::move(ghosted);
      return result;
    }

    // strip ghost cells
    const vec3i g = level.ghost;
    result.scalars.resize(size_t(dims.x)*dims.y*dims.z);
    for (int iz=0;iz<dims.z;iz++)
      for (int iy=0;iy<dims.y;iy++)
        for (int ix=0;ix<dims.x;ix++)
          result.scalars[ix+dims.x*(iy+size_t(dims.y)*iz)]
            = ghosted[(ix+g.x)+ghostedDims.x*((iy+g.y)+size_t(ghostedDims.y)*(iz+g.z))];
    return result;
  }

  std::vector<ChomboLoader::BoxData>
  ChomboLoader::loadBoxesForRank(int componentID, int rank, int numRanks) const
  {
    std::vector<BoxData> result;
    size_t globalBoxID = 0;
    for (int L=0;L<(int)levels.size();L++)
      for (int b=0;b<(int)levels[L].boxes.size();b++, globalBoxID++)
        if (int(globalBoxID % numRanks) == rank)
          result.push_back(loadBox(L,b,componentID));
    return result;
  }

}
