// Copyright 2026 Ingo Wald
// SPDX-License-Identifier: Apache-2.0

#include "slurry.h"
#include "compositing.h"

namespace slurry {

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
