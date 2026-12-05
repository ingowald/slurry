// Copyright 2025 Ingo Wald
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "owl/common/math/vec.h"
#include "owl/common/math/box.h"
#include <string>
#include <vector>

namespace miniApp {
  using namespace owl::common;

  /*! loader for Chombo AMR plotfiles (HDF5 files with
      `filetype="VanillaAMRFileType"`, as written by Chombo's
      `WriteAMRHierarchyHDF5()`).

      The constructor only reads the file's meta data (levels,
      refinement ratios, cell widths, box lists, component names); the
      actual cell data is read lazily, one box (and one component) at
      a time, so ranks can read only the boxes they own from (very
      large) files.

      File layout, for reference:
      ```
      /                       attrs: num_levels, num_components,
                                     component_<i>, filetype
      /Chombo_global          attrs: SpaceDim
      /level_<L>              attrs: dx, ref_ratio, prob_domain
      /level_<L>/boxes        box[numBoxes] {lo_i,lo_j,lo_k,hi_i,hi_j,hi_k}
      /level_<L>/data:offsets=0   int64[numBoxes+1]
      /level_<L>/data:datatype=0  double[...]
      /level_<L>/data_attributes  attrs: comps, outputGhost
      ```
      Within `data:datatype=0`, box `b` starts at `offsets[b]` and
      stores all components one after another (component-major); each
      component is a dense x-fastest array over the box grown by the
      `outputGhost` cells on each side.
  */
  struct ChomboLoader {

    /*! one grid of cells on a given refinement level. Cell (i,j,k) of
        a level covers world-space `[i,j,k]*dx .. [i+1,j+1,k+1]*dx` of
        that level */
    struct Box {
      /*! refinement level this box is on (0 = coarsest) */
      int    level;
      /*! index of this box within its level */
      int    boxID;
      /*! inclusive cell-index bounds (without ghost cells), in this
          level's index space */
      box3i  cells;
      /*! number of ghost cells (per side) that this box's data
          includes around `cells`: the level's `ghost` if the loader
          was created with `includeGhostCells=true`, else 0 */
      vec3i  numGhostCells;
      /*! cell width on this box's level (same as `Level::dx`) */
      float  dx;
      /*! returns the world-space region covered by this box's
          (non-ghost) cells, i.e., `cells.lower*dx .. (cells.upper+1)*dx` */
      inline box3f getWorldBounds() const
      { return box3f(vec3f(cells.lower)*dx, vec3f(cells.upper+vec3i(1))*dx); }
      /*! returns number of (non-ghost) cells along each axis */
      inline vec3i dims() const { return cells.upper - cells.lower + vec3i(1); }
      /*! returns number of cells along each axis that this box's data
          contains, *including* ghost cells (if any) */
      inline vec3i dataDims() const { return dims() + 2*numGhostCells; }
      /*! inclusive cell-index bounds of this box's data, *including*
          ghost cells (if any) */
      inline box3i dataCells() const
      { return box3i(cells.lower-numGhostCells,cells.upper+numGhostCells); }
    };

    struct Level {
      /*! cell width on this level */
      float dx;
      /*! refinement ratio between this level and the next finer one */
      int   refRatio;
      /*! refinement of this level relative to the root (level 0),
          i.e., the product of the `refRatio`s of all coarser levels
          (1 for level 0). One cell on level 0 is
          `absRefinement^3` cells on this level */
      int   absRefinement;
      /*! inclusive cell-index bounds of the full domain on this level */
      box3i domain;
      /*! number of ghost cells (per side) stored in the file for each box */
      vec3i ghost;
      std::vector<Box>     boxes;
      /*! where in the level's data array each box's data starts, in
          number of values; has `boxes.size()+1` entries */
      std::vector<int64_t> offsets;
    };

    /*! a box plus the scalar values for one of its components */
    struct BoxData : public Box {
      /*! `dataDims().x*dataDims().y*dataDims().z` values, x-fastest,
          covering `dataCells()` (i.e., including ghost cells iff the
          loader was created with `includeGhostCells=true`) */
      std::vector<float> scalars;
    };

    /*! opens the file and reads all meta data; throws
        std::runtime_error if the file can't be opened or isn't a 3D
        Chombo plotfile. If `includeGhostCells` is true, loaded boxes
        include the ghost cells stored in the file; else ghost cells
        get stripped. */
    ChomboLoader(const std::string &fileName,
                 bool includeGhostCells = false);
    ~ChomboLoader();

    ChomboLoader(const ChomboLoader &) = delete;
    ChomboLoader &operator=(const ChomboLoader &) = delete;

    /*! returns index of component of given name, or -1 if not found */
    int findComponent(const std::string &name) const;

    /*! reads the values of component `componentID` for the given
        box; including ghost cells iff `includeGhostCells` is set */
    BoxData loadBox(int level, int boxID, int componentID) const;

    /*! convenience function for data-parallel loading: returns all
        boxes (on all levels) that are assigned to `rank` when
        distributing all boxes round-robin across `numRanks` ranks,
        each with the values of the given component. */
    std::vector<BoxData> loadBoxesForRank(int componentID,
                                          int rank,
                                          int numRanks) const;

    /*! total number of boxes across all levels */
    size_t numBoxesTotal() const;

    /*! computes, from the meta data alone (no cell data gets read),
        which boxes are "leaf" boxes, i.e., boxes that are *not*
        completely covered by boxes of the next finer level (a box
        that is only partially refined still contains leaf cells, so
        counts as a leaf). Result is indexed as `[level][boxID]`. All
        boxes on the finest level are leaves. */
    std::vector<std::vector<bool>> computeLeafBoxes() const;

    std::string              fileName;
    /*! whether loaded boxes include the ghost cells stored in the
        file (true), or have them stripped (false) */
    const bool               includeGhostCells;
    std::vector<std::string> componentNames;
    std::vector<Level>       levels;

  private:
    /*! HDF5 file handle (an `hid_t`, kept as int64_t so that this
        header doesn't need to include hdf5.h) */
    int64_t file = -1;
  };

}
