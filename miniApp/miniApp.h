// Copyright 2025 Ingo Wald
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "faceIteration.h"
#include "slurry.h"

namespace miniApp {
  using namespace slurry;

  struct UserMeshData : public faceIteration::MeshData {
    // anything you want to add ...
    vec3f meshColor;
  };

  struct PerLaunchData : public faceIteration::LaunchData {
    struct {
      // for this simple example, let's use a orthogonal camera
      vec3f org_00;
      vec3f org_du;
      vec3f org_dv;
      vec3f dir;
    } camera;
    // only for debugging/illustration
    int rank;
    Fragment *localFB;
  };

  struct PerRayData : public faceIteration::PerRayData {
    Fragment fragment;
    bool dbg;
  };

}
