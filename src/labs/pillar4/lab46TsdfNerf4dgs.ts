import React from "react";
import {
  PALETTE,
  clamp,
  computeResponsiveThreePanels,
  divergingColor,
  drawArrow,
  drawBadge,
  drawDragHandle,
  drawPanelFrame,
  drawPillLabel,
  drawRoundedBox,
  hasLayer,
  isHandleFocused
} from "../../components/canvasPrimitives";
import {
  SCENE_ANTENNA,
  SCENE_DISK,
  fuse2dTsdfAndExtractContours,
  init4dgsBeam,
  integrateNerfRay,
  sceneSdf,
  step4dgsBeam,
  type Beam4dgsState,
  type TsdfGridResult,
  type Vec2
} from "../../sim/spatialSlamReps";
import type {
  DragHandle,
  HudMetric,
  LabDefinition,
  LabInspectorProps,
  LabParams,
  SafeRect
} from "../../types/lab";

export interface Lab46Sim {
  tsdfCam: Vec2;
  nerfOrigin: Vec2;
  nerfTarget: Vec2;
  beamTipY: number;
  beam: Beam4dgsState;
  cachedTsdfKey: string;
  cachedTsdf: TsdfGridResult;
  lastPanels?: {
    pTsdf: { x: number; y: number; w: number; h: number };
    pNerf: { x: number; y: number; w: number; h: number };
    p4dgs: { x: number; y: number; w: number; h: number };
    inTsdf?: SafeRect;
    inNerf?: SafeRect;
    in4dgs?: SafeRect;
  };
}

function getTsdf(sim: Lab46Sim, params: LabParams): TsdfGridResult {
  const res = clamp(Math.round(Number(params.tsdfRes ?? 32)), 16, 48);
  const key = `${res}|${sim.tsdfCam[0].toFixed(2)}|${sim.tsdfCam[1].toFixed(2)}`;
  if (key !== sim.cachedTsdfKey) {
    sim.cachedTsdf = fuse2dTsdfAndExtractContours(res, [
      { id: "camA", x: sim.tsdfCam[0], y: sim.tsdfCam[1], aimX: 0.1, aimY: 0.05, fovRad: 2.3 },
      { id: "camB", x: 0.85, y: -1.08, aimX: 0.2, aimY: 0.05, fovRad: 2.4 },
      { id: "camC", x: 0.72, y: 1.12, aimX: 0.2, aimY: 0.05, fovRad: 2.4 },
      { id: "camD", x: -1.35, y: -0.95, aimX: -0.1, aimY: 0.0, fovRad: 2.3 }
    ]);
    sim.cachedTsdfKey = key;
  }
  return sim.cachedTsdf;
}

function computePanels(
  safe: SafeRect,
  state?: { mode?: "guided" | "sandbox"; visibleLayers?: string[] }
) {
  const showTsdf = state ? hasLayer(state, "tsdf") : true;
  const showNerf = state ? hasLayer(state, "nerf") : true;
  const show4dgs = state ? hasLayer(state, "4dgs") : true;
  const res = computeResponsiveThreePanels(safe, showTsdf, showNerf, show4dgs);
  return {
    pTsdf: res.a,
    pNerf: res.b,
    p4dgs: res.c
  };
}

function approxPanelInner(p: { x: number; y: number; w: number; h: number }): SafeRect {
  const isCompactH = p.h < 148;
  const isNarrowW = p.w < 460;
  const pad = isCompactH ? 8 : isNarrowW ? 10 : 12;
  const headerH = isCompactH ? 22 : isNarrowW ? 30 : 34;
  const x = p.x + pad;
  const y = p.y + headerH;
  const w = Math.max(20, p.w - pad * 2);
  const h = Math.max(20, p.h - headerH - pad);
  return {
    x,
    y,
    w,
    h,
    cx: x + w * 0.5,
    cy: y + h * 0.5,
    fullW: p.w,
    fullH: p.h
  };
}

function makePanelMapper(inner: SafeRect) {
  const xMin = -1.6;
  const xMax = 1.6;
  const yMin = -1.2;
  const yMax = 1.2;
  const pad = Math.min(10, Math.floor(inner.w * 0.05));
  const boxW = Math.max(24, inner.w - pad * 2);
  const boxH = Math.max(20, inner.h - 22);
  const scale = Math.max(1, Math.min(boxW / (xMax - xMin), boxH / (yMax - yMin)));
  const drawnW = (xMax - xMin) * scale;
  const drawnH = (yMax - yMin) * scale;
  const ox = inner.x + (inner.w - drawnW) * 0.5;
  const oy = inner.y + 18 + (boxH - drawnH) * 0.5;

  const toPx = (wx: number, wy: number): [number, number] => [
    ox + (wx - xMin) * scale,
    oy + (yMax - wy) * scale
  ];
  const toWorld = (px: number, py: number): Vec2 => [
    clamp(xMin + (px - ox) / scale, xMin + 0.08, xMax - 0.08),
    clamp(yMax - (py - oy) / scale, yMin + 0.08, yMax - 0.08)
  ];

  return { toPx, toWorld, scale, rect: { x: ox, y: oy, w: drawnW, h: drawnH } };
}

const Lab46Inspector: React.FC<LabInspectorProps<Lab46Sim>> = ({ sim, params }) => {
  const nerf = integrateNerfRay({
    origin: sim.nerfOrigin,
    target: sim.nerfTarget,
    numSamples: Number(params.nerfSamples ?? 32),
    peLevels: Number(params.peLevels ?? 4)
  });
  const tsdf = getTsdf(sim, params);

  const w = 280;
  const h = 142;
  const padL = 30;
  const padR = 12;
  const padT = 18;
  const padB = 24;
  const plotW = w - padL - padR;
  const plotH = h - padT - padB;
  const n = Math.max(1, nerf.samples.length - 1);
  const xOf = (i: number) => padL + (i / n) * plotW;
  const yOf = (v: number) => padT + plotH - clamp(v, 0, 1) * plotH;

  const tPts = nerf.samples.map((s, i) => `${xOf(i).toFixed(1)},${yOf(s.transmittance).toFixed(1)}`).join(" ");
  const wPts = nerf.samples.map((s, i) => `${xOf(i).toFixed(1)},${yOf(s.weight).toFixed(1)}`).join(" ");

  return React.createElement(
    "div",
    { className: "pe-inspector-body" },
    React.createElement(
      "svg",
      { viewBox: `0 0 ${w} ${h}`, style: { width: "100%", height: "auto", display: "block" } },
      React.createElement("rect", {
        x: padL,
        y: padT,
        width: plotW,
        height: plotH,
        rx: 4,
        fill: "#f8fafc",
        stroke: PALETTE.line
      }),
      React.createElement("polyline", {
        points: tPts,
        fill: "none",
        stroke: PALETTE.purple,
        strokeWidth: 2
      }),
      React.createElement("polyline", {
        points: wPts,
        fill: "none",
        stroke: PALETTE.orange,
        strokeWidth: 2
      }),
      React.createElement(
        "text",
        { x: padL - 4, y: padT + 7, fontSize: 8.5, fill: PALETTE.sub, textAnchor: "end" },
        "1.0"
      ),
      React.createElement(
        "text",
        { x: padL - 4, y: padT + plotH, fontSize: 8.5, fill: PALETTE.sub, textAnchor: "end" },
        "0"
      ),
      React.createElement(
        "text",
        { x: padL + 4, y: padT + 10, fontSize: 8, fill: PALETTE.purple, fontWeight: 600 },
        "Tᵢ (Transmittance) & wᵢ = Tᵢ αᵢ"
      ),
      React.createElement(
        "text",
        { x: padL, y: h - 7, fontSize: 8.5, fill: PALETTE.sub },
        "t_near"
      ),
      React.createElement(
        "text",
        { x: padL + plotW, y: h - 7, fontSize: 8.5, fill: PALETTE.sub, textAnchor: "end" },
        `t_far (N=${nerf.samples.length})`
      )
    ),
    React.createElement(
      "div",
      {
        style: {
          marginTop: 8,
          padding: "7px 10px",
          borderRadius: 8,
          background: sim.beam.allCovSpd ? "rgba(27,175,122,0.08)" : "rgba(227,73,72,0.08)",
          border: `1px solid ${(sim.beam.allCovSpd ? PALETTE.green : PALETTE.red) + "44"}`,
          display: "flex",
          justifyContent: "space-between",
          alignItems: "center",
          fontSize: 11
        }
      },
      React.createElement(
        "span",
        { style: { fontWeight: 600, color: sim.beam.allCovSpd ? PALETTE.green : PALETTE.red } },
        `Σₜ = FₜΣ₀Fₜᵀ ≻ 0`
      ),
      React.createElement(
        "span",
        { style: { fontFamily: "ui-monospace, monospace", color: PALETTE.ink } },
        `Ant. segs: ${tsdf.antennaSegments}`
      )
    )
  );
};

export const lab46TsdfNerf4dgs: LabDefinition<Lab46Sim> = {
  slug: "scene-reps-tsdf-nerf-4dgs",
  code: "4.6",
  pillarId: "pillar4",
  previewKind: "nerf",
  title: "Scene Reps: TSDF, NeRF & Dynamic 4DGS",
  shortTitle: "TSDF, NeRF & 4DGS",
  subtitle: "2D TSDF Marching Squares vs NeRF ray quadrature & Fourier PE vs PhysTwin 4DGS deformation-gradient splats.",
  tags: ["ML Architecture", "Robotics", "2026 Frontier"],
  controlsSummary: "Drag virtual depth camera, NeRF ray endpoints, and 4DGS beam tip; tune TSDF voxel grid, NeRF N/L, and beam stiffness.",
  landmarkPapers: ["curless1996tsdf", "mildenhall2020nerf", "phystwin2025", "robot3dgs2026"],
  hasTransport: true,
  defaultParams: {
    tsdfRes: 32,
    nerfSamples: 32,
    peLevels: 4,
    beamStiffness: 1.0
  },
  controls: [
    {
      kind: "slider",
      key: "tsdfRes",
      label: "TSDF Grid Resolution",
      min: 16,
      max: 48,
      step: 4,
      unit: "²"
    },
    {
      kind: "slider",
      key: "nerfSamples",
      label: "NeRF Ray Samples (N)",
      min: 4,
      max: 64,
      step: 4
    },
    {
      kind: "slider",
      key: "peLevels",
      label: "Fourier PE Bands (L)",
      min: 0,
      max: 6,
      step: 1
    },
    {
      kind: "slider",
      key: "beamStiffness",
      label: "4DGS Spring Stiffness",
      min: 0.4,
      max: 2.0,
      step: 0.1,
      unit: "×"
    }
  ],
  presets: [
    {
      id: "balanced-3rep",
      label: "Balanced 3-Rep Arena",
      description: "32² TSDF grid, 32-sample L=4 NeRF ray, and spring-coupled 4DGS splats.",
      params: { tsdfRes: 32, nerfSamples: 32, peLevels: 4, beamStiffness: 1.0 }
    },
    {
      id: "coarse-tsdf-blur",
      label: "16² Coarse TSDF + L=0 Blur",
      description: "Coarse 16² voxels drop the thin antenna wire completely while L=0 NeRF blurs boundaries.",
      params: { tsdfRes: 16, nerfSamples: 12, peLevels: 0, beamStiffness: 0.8 }
    },
    {
      id: "fine-high-pe",
      label: "48² Fine TSDF + L=6 Sharp NeRF",
      description: "48² Marching Squares extracts the sub-decimeter antenna and L=6 resolves sharp ray weights.",
      params: { tsdfRes: 48, nerfSamples: 64, peLevels: 6, beamStiffness: 1.3 }
    }
  ],
  introPages: [
    {
      id: "intro-1-problem",
      kicker: "3D Scene Representations",
      title: "Mapping Both Solid Mugs and Thin Cables in 3D",
      body: "Imagine a kitchen robot reaching across a counter to pick up a ceramic mug sitting inches from a thin orange power cable. If the robot's spatial map erases the cable, its gripper snags the wire and yanks the appliance off the table. If the map takes half a second to query, real-time collision avoidance stalls. Choosing how to store 3D geometry in computer memory is therefore one of the core architectural choices in robotics.\n\nOn screen right now is our first spatial format: a 2D slice of a **voxel grid** (uniform square cells) fused from virtual depth camera rays labeled **Depth Cam**. The blue dashed circle marks the true solid mug cross-section, the thin orange bar marks the sub-decimeter cable, and the solid blue contour shows the surface our robot actually perceives. Over the next slides, we will examine how this discrete grid works, why it misses thin geometry, and how continuous neural rays and deformable splats close the gap.",
      callout: "Blue dashed outlines show true solid mug geometry; the thin orange bar marks the sub-decimeter cable that coarse maps risk erasing.",
      presetPatch: { tsdfRes: 36, nerfSamples: 32, peLevels: 4, beamStiffness: 1.0 },
      visibleLayers: ["tsdf"],
      focusHandles: [],
      hudIndices: [0, 1],
      autoPlay: false,
      camera: { scale: 1.12, nx: 0.48, ny: 0.50 }
    },
    {
      id: "intro-2-tsdf-zero",
      kicker: "Voxel Grids",
      title: "TSDF Signed-Distance Cells and Zero-Crossings",
      body: "Slide 1 showed a discrete voxel map reconstructing both the mug and the cable. How does a robot build that map from noisy depth frames? It uses a **Truncated Signed Distance Function** (TSDF), which divides space into uniform cells and stores each cell's signed distance to the nearest object surface. Cells inside solid material receive negative values (shaded blue), while cells in open air receive positive values (shaded orange). Because empty air far from any surface does not help localize edges, distances are clipped or **truncated** to $[-1, 1]$ near the surface band, saving memory and filtering distant sensor outliers.\n\nWhenever one cell is negative and its immediate neighbor is positive, the true surface must cross zero somewhere along the edge between them. **Marching Squares** (or Marching Cubes in 3D) interpolates those **zero-crossings** into the crisp solid blue collision outline on screen. That makes collision queries nearly instantaneous, since a motion planner only looks up one cell to read clearance. Next, we see what breaks when those grid cells become too coarse.",
      callout: "Solid blue Marching Squares contours connect every sign flip between negative interior voxels and positive free-air voxels.",
      presetPatch: { tsdfRes: 28, nerfSamples: 32, peLevels: 4, beamStiffness: 1.0 },
      visibleLayers: ["tsdf"],
      focusHandles: [],
      hudIndices: [0, 1],
      autoPlay: false,
      camera: { scale: 1.18, nx: 0.52, ny: 0.50 }
    },
    {
      id: "intro-3-nyquist",
      kicker: "Spatial Aliasing",
      title: "Why Coarse Voxel Grids Erase Thin Cables Completely",
      body: "Slide 2 showed how Marching Squares extracts solid blue collision boundaries whenever adjacent grid cells flip sign from negative to positive. Now look at what happens when memory limits force the grid down to $16\\times 16$ cells: the wide mug still shows a chunky outline, yet the thin orange cable vanishes completely from the blue collision contours (`Ant. Contours` drops to zero).\n\nNotice that this failure is purely a discretization artifact, not a physical disappearance: the real cable is still sitting right on the counter. Engineers call this **Nyquist spatial aliasing**. Whenever an object is thinner than one grid spacing $\\Delta x$, it slips cleanly between neighboring cell centers without flipping any voxel negative. Shrinking $\\Delta x$ by half across a 3D room multiplies memory by eight ($2^3$), which is why uniform grids struggle to represent wires and thin rims at room scale. Next, we replace fixed grids with continuous neural fields evaluated along camera rays.",
      callout: "At $16\\times 16$ resolution, the cable is thinner than cell width $\\Delta x$, so Nyquist spatial aliasing erases it from the collision map.",
      presetPatch: { tsdfRes: 16, nerfSamples: 32, peLevels: 4, beamStiffness: 1.0 },
      visibleLayers: ["tsdf"],
      focusHandles: [],
      hudIndices: [0, 1],
      autoPlay: false,
      camera: { scale: 1.15, nx: 0.50, ny: 0.50 }
    },
    {
      id: "intro-4-nerf-rays",
      kicker: "Continuous Radiance",
      title: "NeRF Ray Quadrature and Surviving Transmittance",
      body: "Slide 3 showed uniform voxel grids dropping thin wires whenever cell spacing $\\Delta x$ is too wide. To escape rigid grid cells altogether, a **Neural Radiance Field** (NeRF) stores the scene inside a continuous neural network that can be queried at any exact $(x, y)$ coordinate. To render one pixel along the purple viewing ray, the renderer evaluates fog density $\\sigma_i$ and color $\\mathbf{c}_i$ at $N$ sample points spaced $\\delta_i$ apart from near bound $t_{\\text{near}}$ to far bound $t_{\\text{far}}$.\n\nEach short segment blocks fraction $\\alpha_i = 1 - \\exp(-\\sigma_i \\delta_i)$ of the light passing through it. Meanwhile, **transmittance** $T_i$ tracks the fraction of light that survived every earlier segment before reaching sample $i$, just like stacking sheets of tinted glass. Multiplying $w_i = T_i \\alpha_i$ gives each dot's visual weight along the ray, drawn as dot radius on screen, and summing $w_i \\mathbf{c}_i$ produces the rendered pixel swatch in the top-right corner. Next, we discover a surprising neural artifact that still blurs thin wires unless we transform the input coordinates.",
      callout: "Dot size along the purple ray shows contribution weight $w_i = T_i \\alpha_i$, and the top-right swatch displays the mixed pixel color.",
      presetPatch: { tsdfRes: 32, nerfSamples: 32, peLevels: 4, beamStiffness: 1.0 },
      visibleLayers: ["nerf"],
      focusHandles: [],
      hudIndices: [2, 3],
      autoPlay: false,
      camera: { scale: 1.15, nx: 0.50, ny: 0.50 }
    },
    {
      id: "intro-5-fourier-pe",
      kicker: "Positional Encoding",
      title: "Defeating MLP Spectral Bias With Fourier PE Bands",
      body: "Slide 4 showed continuous rays cleanly picking up the thin orange cable with zero voxel grid. Now look at what happens when we feed raw coordinates $(x, y)$ directly into a standard coordinate multilayer perceptron (MLP) with $L = 0$ encoding bands: the sharp orange wire smears into a wide, blurry cloud. Even if you quadruple the number of ray samples $N$, the blur barely improves.\n\nThis blur is a neural-network artifact called **spectral bias**, meaning plain MLPs naturally fit smooth, low-frequency hills far faster than sharp, thin edges. **Fourier Positional Encoding** (PE) fixes this by expanding each coordinate into $L$ octave sine and cosine waves, $\\sin(2^k \\pi x)$ and $\\cos(2^k \\pi x)$, giving the network $2 + 4L$ input features (up to 26 features at $L = 6$). Those high-frequency basis waves let the continuous field carve razor-sharp sub-voxel boundaries. Next, we ask what happens when objects bend and move in real time.",
      callout: "Ray samples $N$ refine line integration, while Fourier PE bands $L$ supply the high-frequency bandwidth needed to sharpen thin wires.",
      presetPatch: { tsdfRes: 32, nerfSamples: 32, peLevels: 0, beamStiffness: 1.0 },
      visibleLayers: ["nerf"],
      focusHandles: [],
      hudIndices: [2, 3],
      autoPlay: false,
      camera: { scale: 1.15, nx: 0.50, ny: 0.50 }
    },
    {
      id: "intro-6-4dgs",
      kicker: "Dynamic Physics",
      title: "PhysTwin 4DGS: Bending Gaussian Splats With Deformation Gradients",
      body: "Slides 1 through 5 compared discrete TSDF grids and continuous Fourier-encoded NeRFs on static scenes. Real manipulation involves cables, cloth, and soft spatulas that bend under contact, where re-fusing voxels or retraining a NeRF every millisecond is far too slow. Extending static 3D Gaussian Splatting from earlier labs, **PhysTwin 4D Gaussian Splatting** (4DGS) attaches colored Gaussian ellipsoids directly to a live spring-mass physics mesh.\n\nAs the flexible beam on screen bends, each triangle compares its current deformed edge matrix $D_s$ against its rest-shape edge matrix $D_m$ to compute the local **deformation gradient** $F_t = D_s D_m^{-1}$. Pushing each rest ellipsoid covariance $\\Sigma_0$ forward via $\\Sigma_t = F_t \\Sigma_0 F_t^\\top$ stretches and rotates every splat in lockstep with the mesh in microseconds, with zero neural retraining. Whenever $\\Sigma_0$ is valid and $F_t$ does not collapse flat ($\\det F_t \\neq 0$), $\\Sigma_t$ automatically stays symmetric positive-definite (SPD). Next, you will test all three representations hands-on.",
      callout: "Attached Gaussian ellipsoids stretch and rotate live through $\\Sigma_t = F_t \\Sigma_0 F_t^\\top$ while staying strictly positive-definite.",
      presetPatch: { tsdfRes: 32, nerfSamples: 32, peLevels: 4, beamStiffness: 0.8 },
      visibleLayers: ["4dgs"],
      focusHandles: [],
      hudIndices: [4, 5],
      autoPlay: true,
      camera: { scale: 1.15, nx: 0.52, ny: 0.50 }
    }
  ],
  steps: [
    {
      id: "tsdf-loss-antenna",
      title: "Try Not to Lose the Antenna",
      body: "We begin with the Truncated Signed Distance Function (TSDF) voxel grid from Slides 1 through 3. Virtual depth rays from the draggable **Depth Cam** fuse signed distances into uniform square cells, and Marching Squares draws the solid blue collision boundary wherever adjacent cells flip sign from negative interior to positive free air.\n\nRight now, the $32\\times 32$ grid resolves both the wide circular mug and the thin orange cable, so the HUD badge `Ant. Contours` reports nonzero segments along the wire. Reproduce the **Nyquist spatial-aliasing failure** on screen by coarsening the voxel grid until cell width exceeds the cable thickness and the wire disappears completely from the robot's collision contours. Feel free to drag **Depth Cam** too to see how camera viewpoint interacts with coarse sampling.",
      tryPrompt: "Coarsen the TSDF voxel grid until Nyquist spatial aliasing causes the thin orange cable to disappear completely from the blue Marching Squares contours.",
      presetPatch: { tsdfRes: 32, nerfSamples: 32, peLevels: 4, beamStiffness: 1.0 },
      visibleControls: ["tsdfRes"],
      visibleLayers: ["tsdf"],
      canvasStage: "tsdf-only",
      focusHandles: ["cam"],
      hudIndices: [0, 1],
      usesClock: false,
      autoPlay: false,
      resetSimOnEnter: true,
      camera: { scale: 1.15, nx: 0.50, ny: 0.50 },
      goal: {
        prompt: "Push the uniform TSDF grid into the Nyquist aliasing regime where the thin orange cable drops completely out of the extracted collision contours (`Ant. Contours = 0`).",
        hint: "Reduce the TSDF Grid Resolution slider until each grid cell becomes wider than the orange wire.",
        check: (sim, params) => Number(params.tsdfRes ?? 32) <= 16 && getTsdf(sim, params).antennaSegments === 0,
        progressText: (sim, params) => {
          const t = getTsdf(sim, params);
          return `Grid ${t.resolution}² · Ant. segs: ${t.antennaSegments} (target 0)`;
        }
      },
      takeaway: "Uniform voxel grids suffer Nyquist spatial aliasing: physical features thinner than the cell spacing vanish from collision contours.",
      whyExplanation:
        "You just triggered spatial aliasing in a discrete signed-distance fusion grid. Once grid spacing $\\Delta x$ grew wider than the cable cross-section, no cell center landed cleanly inside the wire to record a negative distance, leaving zero sign flips for Marching Squares even though the physical wire never moved.",
      formalization: {
        label: "Formalize: Weighted TSDF Voxel Fusion",
        formula: "D_{\\text{new}} = \\frac{W D_{\\text{old}} + w d}{W + w}, \\qquad W_{\\text{new}} = W + w",
        note: "Truncated depth residuals fuse incrementally into $[-1, 1]$, but Marching Squares misses wires thinner than cell spacing $\\Delta x$.",
        citations: ["curless1996tsdf"]
      }
    },
    {
      id: "nerf-continuous-ray",
      title: "Skip the Voxels: Shoot a Continuous Ray",
      bridgePages: [
        {
          id: "bridge-tsdf-to-nerf",
          kicker: "Concept Bridge",
          title: "Trading Discrete Grids for Continuous Ray Quadrature",
          body: "Step 1 proved that coarse uniform voxels erase sub-voxel cables completely. Now we switch to a **Neural Radiance Field** (NeRF), which discards fixed grid cells and queries a continuous coordinate network for fog density $\\sigma(\\mathbf{p})$ and color at $N$ quadrature points along each purple camera ray. Watch the Inspector chart below: purple transmittance $T_i$ decays monotonically as light is absorbed, while orange weight $w_i = T_i \\alpha_i$ spikes wherever the ray strikes solid material.\n\nKeep two distinct controls clearly separated in your mind. The ray sample count $N$ controls how finely we integrate along the line, whereas the **Fourier Positional Encoding** band count $L$ controls the network's spatial frequency bandwidth ($2 + 4L$ inputs). Without enough sinusoidal bands, coordinate-MLP spectral bias leaves the wire smeared out into faint orange haze no matter how densely you sample the ray.",
          callout: "Even dense ray sampling stays blurry without positional encoding; adding Fourier octave bands unlocks sharp sub-voxel boundaries.",
          presetPatch: { tsdfRes: 32, nerfSamples: 16, peLevels: 0, beamStiffness: 1.0 },
          visibleLayers: ["nerf"],
          canvasStage: "nerf-only",
          focusHandles: [],
          hudIndices: [2, 3],
          autoPlay: false,
          camera: { scale: 1.15, nx: 0.50, ny: 0.50 }
        }
      ],
      body: "On screen now, the continuous ray cuts straight through the thin orange cable, yet the unencoded coordinate network ($L = 0$) smears its density across a wide, faint haze. Before changing the encoding, try increasing only the ray sample count $N$ and notice why finer numerical integration along the line cannot sharpen a blurry underlying neural field.\n\nNext, overcome coordinate-MLP **spectral bias** by expanding the sinusoidal positional encoding until the continuous radiance field resolves the thin cable cleanly, concentrating the orange ray weights $w_i$ onto the wire and sharpening the top-right rendered pixel swatch. Drag **Ray Origin** and **Ray Aim** across both the disk and wire to inspect how transmittance $T_i$ drops sharply at each boundary.",
      tryPrompt: "First test whether adding more ray samples alone removes the haze, then defeat MLP spectral bias with high-frequency positional encoding so the ray cleanly resolves the thin cable.",
      presetPatch: { tsdfRes: 32, nerfSamples: 16, peLevels: 0, beamStiffness: 1.0 },
      visibleControls: ["peLevels", "nerfSamples"],
      visibleLayers: ["nerf"],
      canvasStage: "nerf-only",
      focusHandles: ["rayOrigin", "rayAim"],
      hudIndices: [2, 3],
      usesClock: false,
      autoPlay: false,
      resetSimOnEnter: true,
      camera: { scale: 1.15, nx: 0.50, ny: 0.50 },
      goal: {
        prompt: "Eliminate coordinate-MLP spectral bias so the continuous NeRF ray sharply resolves the sub-voxel cable boundary with high-frequency sinusoidal features.",
        hint: "Increase the Fourier PE Bands (L) control into the high-frequency regime rather than relying only on NeRF Ray Samples (N).",
        check: (_sim, params) => Number(params.peLevels ?? 0) >= 4,
        progressText: (sim, params) => {
          const n = integrateNerfRay({
            origin: sim.nerfOrigin,
            target: sim.nerfTarget,
            numSamples: Number(params.nerfSamples ?? 16),
            peLevels: Number(params.peLevels ?? 0)
          });
          return `L=${Math.round(Number(params.peLevels ?? 0))}/4 · Peak wᵢ=${n.peakWeight.toFixed(2)}`;
        }
      },
      microCheck: {
        question: "An unencoded coordinate NeRF ($L = 0$) blurs a thin robotic cable into faint orange fog. If you quadruple the number of ray quadrature samples $N$ from 16 to 64 while keeping $L = 0$, what happens?",
        options: [
          "The cable snaps into sharp focus because denser ray quadrature automatically removes neural spectral bias.",
          "The density field stays blurry because denser samples only integrate the same smooth MLP output more finely; higher Fourier PE bands $L$ are needed for sharp boundaries.",
          "Increasing $N$ switches the renderer over to Marching Squares voxel extraction.",
          "Increasing $N$ causes transmittance $T_i$ to become negative along the ray."
        ],
        correctIndex: 1,
        hint: "Separate numerical integration accuracy along the ray ($N$) from the network's spatial frequency bandwidth ($L$).",
        explanation: "Ray quadrature accuracy ($N$) and network representational bandwidth ($L$) solve different problems. Without high-frequency sinusoidal features $\\gamma_L(\\mathbf{p})$, the MLP itself represents only a smooth blurred density, so integrating that blur more finely cannot create a crisp edge."
      },
      takeaway: "Continuous rays eliminate discrete voxel dropouts, but Fourier positional encoding is essential to defeat coordinate-MLP spectral bias.",
      whyExplanation:
        "You just separated quadrature resolution from neural spectral bandwidth in volumetric rendering. Mapping coordinates through multi-octave sine and cosine bands lifted the MLP's spatial frequency ceiling so the thin cable formed a crisp density spike, whereas adding ray samples alone only re-integrated a blurry field.",
      formalization: {
        label: "Formalize: NeRF Volume Quadrature & Fourier PE",
        formula: "C = \\sum_{i=1}^N T_i\\!\\left(1 - e^{-\\sigma_i \\delta_i}\\right)\\mathbf{c}_i, \\qquad T_i = \\exp\\!\\left(-\\sum_{j=1}^{i-1}\\sigma_j\\delta_j\\right)",
        note: "Transmittance $T_i$ decays monotonically along the ray while $L$-band sinusoidal encoding resolves high-frequency density $\\sigma(\\mathbf{p})$.",
        citations: ["mildenhall2020nerf"]
      }
    },
    {
      id: "dynamic-4dgs-beam",
      title: "Now Bend It: Make Splats Obey Physics",
      bridgePages: [
        {
          id: "bridge-nerf-to-4dgs",
          kicker: "Concept Bridge",
          title: "Making Visual Representations Move With Soft Bodies",
          body: "Steps 1 and 2 evaluated TSDF grids and NeRFs on completely rigid, frozen scenes. When a robotic hand bends a rubber cable or presses a soft sponge, re-integrating a dense voxel grid or retraining a radiance field takes far too long for closed-loop control. We now switch to **PhysTwin 4D Gaussian Splatting** (4DGS), which binds explicit Gaussian ellipsoids directly to a live spring-mass triangle mesh.\n\nEvery time the soft beam flexes, each triangle compares its current deformed edge vectors ($D_s$) against its rest-state edge vectors ($D_m$) to get the local **deformation gradient** $F_t = D_s D_m^{-1}$. Pushing each rest ellipsoid covariance $\\Sigma_0$ through $\\Sigma_t = F_t \\Sigma_0 F_t^\\top$ warps visual appearance instantaneously in lockstep with elastic physics while guaranteeing valid positive-definite (SPD) ellipses.",
          callout: "Pull the soft beam tip off center to watch every attached ellipsoid stretch smoothly with zero neural retraining.",
          presetPatch: { tsdfRes: 32, nerfSamples: 32, peLevels: 4, beamStiffness: 0.7 },
          visibleLayers: ["4dgs"],
          canvasStage: "4dgs-only",
          focusHandles: [],
          hudIndices: [4, 5],
          autoPlay: false,
          camera: { scale: 1.15, nx: 0.52, ny: 0.50 }
        }
      ],
      body: "On screen right now, colored Gaussian splats sit pinned inside a horizontal elastic beam modeled by a spring-mass mesh. Because the beam is nearly straight and fairly stiff, peak stretch ratio (`4DGS Max F`) stays close to $1.00\\times$ and every ellipsoid remains nearly circular.\n\nTest how continuum mechanics drives visual rendering in real time: make the beam compliant enough to bend strongly, then deflect the draggable **Beam Tip** handle to create a large elastic deformation whose peak stretch exceeds $1.15\\times$. Watch the splats elongate and rotate seamlessly along the curved beam while the HUD and Inspector verify that every pushed-forward covariance $\\Sigma_t = F_t \\Sigma_0 F_t^\\top$ stays strictly symmetric positive-definite (SPD).",
      tryPrompt: "Make the beam more compliant and pull **Beam Tip** into a large elastic bend so peak deformation stretch exceeds $1.15\\times$ while every splat covariance stays valid SPD.",
      presetPatch: { tsdfRes: 32, nerfSamples: 32, peLevels: 4, beamStiffness: 1.0 },
      visibleControls: ["beamStiffness"],
      visibleLayers: ["4dgs"],
      canvasStage: "4dgs-only",
      focusHandles: ["beamTip"],
      hudIndices: [4, 5],
      usesClock: true,
      autoPlay: true,
      resetSimOnEnter: true,
      camera: { scale: 1.15, nx: 0.52, ny: 0.50 },
      goal: {
        prompt: "Deform the soft 4DGS beam far enough that peak local stretch exceeds $1.15\\times$ while verifying that every transformed splat covariance $\\Sigma_t$ remains strictly positive-definite (SPD).",
        hint: "Reduce the 4DGS Spring Stiffness slider so the beam flexes easily, then drag the Beam Tip handle strongly upward or downward.",
        check: (sim) => sim.beam.maxStretchRatio >= 1.15 && sim.beam.allCovSpd,
        progressText: (sim) =>
          `Max F=${sim.beam.maxStretchRatio.toFixed(2)}× / 1.15× · Σₜ ${sim.beam.allCovSpd ? "SPD ✓" : "ERR"}`
      },
      takeaway: "Pushing Gaussian covariances through local mesh deformation gradients keeps splats smooth, anisotropic, and strictly positive-definite.",
      whyExplanation:
        "You just demonstrated congruence covariance pushforward in a physics-coupled 4D Gaussian representation. Computing $F_t = D_s D_m^{-1}$ on every mesh cell warped each ellipsoid directly from continuum deformation without re-optimizing neural weights, and because $\\det F_t \\neq 0$, $\\Sigma_t = F_t \\Sigma_0 F_t^\\top$ stayed mathematically valid throughout the large bend.",
      formalization: {
        label: "Formalize: PhysTwin 4DGS Covariance Pushforward",
        formula: "F_t = D_s D_m^{-1}, \\qquad \\Sigma_t = F_t\\,\\Sigma_0\\,F_t^\\top \\succ 0",
        note: "Coupling Gaussian primitives to an elastic mesh guarantees $\\Sigma_t \\succ 0$ whenever $\\Sigma_0 \\succ 0$ and $\\det F_t \\neq 0$.",
        citations: ["phystwin2025", "robot3dgs2026"]
      }
    },
    {
      id: "pick-your-rep-synthesis",
      title: "Pick Your Representation (3-Up Synthesis)",
      bridgePages: [
        {
          id: "bridge-4dgs-to-synthesis",
          kicker: "Concept Bridge",
          title: "Why Production Robot Stacks Combine Multiple Scene Maps",
          body: "Steps 1 through 3 revealed a fundamental engineering truth: no single 3D representation dominates every requirement of embodied manipulation. Uniform **TSDF** grids deliver microsecond signed-distance clearance lookups for collision checking, yet lose thin wires if cells grow too coarse. Fourier-encoded **NeRFs** resolve sub-voxel visual geometry continuously without grid dropouts, yet marching rays for every pixel is expensive at control frequencies.\n\nMeanwhile, **PhysTwin 4DGS** tracks live deformable geometry in real time through local deformation gradients $F_t$, yet splat clouds do not natively provide an analytical signed distance field for every point in free space. Viewing all three panels side by side lets you compare their tradeoffs directly and see why modern robotics stacks pair them.",
          callout: "Compare explicit voxel collision bounds (left), continuous Fourier-encoded rays (center), and live deforming splats (right).",
          presetPatch: { tsdfRes: 48, nerfSamples: 48, peLevels: 6, beamStiffness: 1.0 },
          visibleLayers: ["tsdf", "nerf", "4dgs"],
          canvasStage: "3up-synthesis",
          focusHandles: [],
          hudIndices: [0, 1, 2, 4],
          autoPlay: true,
          camera: { scale: 1.0, nx: 0.50, ny: 0.50 }
        }
      ],
      body: "All three spatial representations now run side by side in one synchronized arena. On the left, a fine $48\\times 48$ **TSDF** grid gives explicit signed distances to every surface, answering planner clearance queries in microseconds at the cost of cubic $O(N^3)$ memory in 3D. In the center, a high-frequency **NeRF** resolves fine continuous appearance along rays without discrete voxel cells, trading away fast dynamic updates and direct distance queries.\n\nOn the right, **4DGS** couples explicit ellipsoids to an elastic mesh via $F_t$, deforming live under contact forces without retraining. Interact with **Depth Cam**, **Ray Origin**, **Ray Aim**, and **Beam Tip** across all three panels to compare how each format responds, then complete the synthesis check below to choose the right pairing for a real manipulation stack.",
      tryPrompt: "Explore all three representations together by dragging **Depth Cam**, **Ray Aim**, and **Beam Tip**, then answer the architecture synthesis check.",
      presetPatch: { tsdfRes: 48, nerfSamples: 48, peLevels: 6, beamStiffness: 1.0 },
      visibleControls: ["tsdfRes", "peLevels", "beamStiffness"],
      visibleLayers: ["tsdf", "nerf", "4dgs"],
      canvasStage: "3up-synthesis",
      focusHandles: ["cam", "rayOrigin", "rayAim", "beamTip"],
      hudIndices: [0, 1, 2, 4],
      usesClock: true,
      autoPlay: true,
      resetSimOnEnter: true,
      camera: { scale: 1.0, nx: 0.50, ny: 0.50 },
      microCheck: {
        question: "A manipulation robot must track a bending rubber cable in real time during contact AND query obstacle clearance distances in microseconds for arm collision avoidance. Why pair 4DGS with TSDF instead of using a standard NeRF alone?",
        options: [
          "TSDF answers explicit signed-distance collision queries directly and 4DGS deforms instantaneously via $F_t$ without retraining, whereas NeRF requires expensive ray marching and does not natively deform or output metric SDF clearance.",
          "TSDF can only model thin wires and cannot represent solid rigid objects like mugs.",
          "4DGS works only when Fourier positional encoding is turned off ($L = 0$) so $\\Sigma_t$ stays positive-definite.",
          "NeRF stores exact finite-element elastic stiffness at every voxel but lacks color channels."
        ],
        correctIndex: 0,
        hint: "Match each engineering requirement (fast distance query vs. live elastic motion) to the representation built for it.",
        explanation: "TSDF excels at fast geometric clearance queries, Fourier-encoded NeRF excels at sharp continuous static view synthesis, and physics-coupled 4DGS excels at real-time deformable visual tracking through $\\Sigma_t = F_t \\Sigma_0 F_t^\\top$."
      },
      takeaway: "Modern robotic world models pair TSDF collision fields, continuous radiance priors, and physics-coupled 4DGS rather than relying on one map.",
      whyExplanation:
        "Comparing all three representations side by side clarified the real engineering tradeoffs behind hybrid robotics perception stacks. Each format optimizes a different axis: direct metric collision distance (TSDF), continuous high-frequency static appearance (NeRF), or instant physics-driven deformability (4DGS).",
      formalization: {
        label: "Formalize: Scene Representation Tradeoffs",
        formula: "\\text{TSDF: } D(\\mathbf{x}) \\text{ grid} \\quad|\\quad \\text{NeRF: } \\gamma_L(\\mathbf{p}) \\text{ quadrature} \\quad|\\quad \\text{4DGS: } \\Sigma_t = F_t\\Sigma_0 F_t^\\top",
        note: "Selecting a spatial representation balances Nyquist voxel resolution, volumetric ray-marching cost, and real-time physical deformability.",
        citations: ["curless1996tsdf", "mildenhall2020nerf", "robot3dgs2026"]
      }
    }
  ],
  masteryQuiz: [
    {
      id: "lab46-q1",
      kicker: "Concept Check",
      title: "Nyquist Aliasing in TSDF Voxel Grids",
      question:
        "A household robot coarsens its TSDF voxel map from $48\\times 48$ down to $16\\times 16$ to save memory. Why does the thin orange cable disappear completely from the extracted Marching Squares contours while the wide mug remains visible?",
      options: [
        "Truncated SDF grids discard all positive free-air cells outside rigid disks.",
        "Any feature thinner than the voxel cell spacing $\\Delta x$ slips between sample centers without flipping a cell negative, leaving zero sign-crossing contours.",
        "Marching Squares only extracts surfaces whose RGB color channel is blue.",
        "Fourier positional encoding deletes thin objects whenever voxel resolution decreases."
      ],
      correctIndex: 1,
      hint: "Compare the physical diameter of the cable against the distance $\\Delta x$ between adjacent voxel centers.",
      explanation:
        "Uniform voxel grids are bounded by Nyquist spatial sampling: features smaller than cell width $\\Delta x$ fail to trigger interior negative voxels, so Marching Squares finds zero surface crossings even though the real cable is still present.",
      presetPatch: { tsdfRes: 16, nerfSamples: 32, peLevels: 4, beamStiffness: 1.0 },
      visibleLayers: ["tsdf"],
      canvasStage: "tsdf-only",
      camera: { scale: 1.15, nx: 0.5, ny: 0.5 }
    },
    {
      id: "lab46-q2",
      kicker: "Concept Check",
      title: "Role of Transmittance Along a NeRF Ray",
      question:
        "In NeRF volumetric quadrature $C = \\sum_{i=1}^N T_i (1 - e^{-\\sigma_i \\delta_i}) \\mathbf{c}_i$, what physical quantity does the factor $T_i = \\exp(-\\sum_{j < i} \\sigma_j \\delta_j)$ represent?",
      options: [
        "The elastic spring stiffness resisting deflection of the thin cable.",
        "The discrete voxel cell spacing $\\Delta x$ along the viewing ray.",
        "The fraction of light traveling from the camera to sample $i$ that survives without being absorbed by closer density $\\sigma_j$.",
        "The number of sinusoidal frequency octaves $L$ fed into the MLP."
      ],
      correctIndex: 2,
      hint: "Trace what happens to $T_i$ after the ray passes through an opaque surface with very large density $\\sigma_j$.",
      explanation:
        "Transmittance $T_i$ starts at $1$ at the camera and decays monotonically as accumulated foreground optical depth $\\sum_{j<i} \\sigma_j \\delta_j$ blocks light from reaching farther samples behind opaque objects.",
      presetPatch: { tsdfRes: 32, nerfSamples: 32, peLevels: 4, beamStiffness: 1.0 },
      visibleLayers: ["nerf"],
      canvasStage: "nerf-only",
      camera: { scale: 1.15, nx: 0.5, ny: 0.5 }
    },
    {
      id: "lab46-q3",
      kicker: "Concept Check",
      title: "Preserving Valid Ellipsoids in Dynamic 4DGS",
      question:
        "In PhysTwin 4DGS, each mesh triangle deforms attached Gaussian covariances via $\\Sigma_t = F_t \\Sigma_0 F_t^\\top$. What mathematical condition guarantees every deformed ellipsoid remains strictly positive-definite (valid non-degenerate geometry)?",
      options: [
        "Setting spring stiffness to zero so the deformation gradient $F_t$ equals the zero matrix.",
        "Restricting the soft object to pure rigid-body rotation with zero stretching allowed.",
        "Setting Fourier positional encoding bands to $L = 0$ on the triangle vertices.",
        "Starting with a positive-definite rest covariance $\\Sigma_0 \\succ 0$ and keeping the local deformation gradient invertible ($\\det F_t \\neq 0$)."
      ],
      correctIndex: 3,
      hint: "Evaluate the quadratic form $\\mathbf{x}^\\top (F_t \\Sigma_0 F_t^\\top) \\mathbf{x} = (F_t^\\top \\mathbf{x})^\\top \\Sigma_0 (F_t^\\top \\mathbf{x})$ for any nonzero vector $\\mathbf{x}$.",
      explanation:
        "When $\\det F_t \\neq 0$, any nonzero vector $\\mathbf{x}$ maps to a nonzero vector $F_t^\\top \\mathbf{x}$, so $\\Sigma_0 \\succ 0$ automatically guarantees $\\mathbf{x}^\\top \\Sigma_t \\mathbf{x} > 0$ under stretching, shearing, and rotation.",
      presetPatch: { tsdfRes: 32, nerfSamples: 32, peLevels: 4, beamStiffness: 0.5 },
      visibleLayers: ["4dgs"],
      canvasStage: "4dgs-only",
      camera: { scale: 1.15, nx: 0.52, ny: 0.5 }
    },
    {
      id: "lab46-q4",
      kicker: "Concept Check",
      title: "Why High-Frequency PE Beats Finer Sampling Alone",
      question:
        "A robotics team trains an unencoded NeRF ($L = 0$) on a workbench scene and notices thin cables look smeared into soft haze. Which change directly fixes the MLP's low-frequency spectral bias?",
      options: [
        "Adding multi-octave Fourier positional encoding bands ($L \\ge 4$) so the MLP receives high-frequency sinusoidal coordinate features.",
        "Leaving $L = 0$ unchanged while coarsening a separate TSDF grid to $16\\times 16$.",
        "Cutting ray quadrature samples $N$ in half so each step $\\delta_i$ is wider.",
        "Decreasing spring stiffness on a 4DGS beam mesh."
      ],
      correctIndex: 0,
      hint: "Ask what gives a coordinate MLP the representational bandwidth to change density abruptly over a few centimeters.",
      explanation:
        "Standard ReLU MLPs exhibit low-frequency spectral bias on raw Euclidean inputs. Mapping coordinates through $\\sin(2^k \\pi x)$ and $\\cos(2^k \\pi x)$ bands lets the network represent sharp sub-voxel density transitions cleanly.",
      presetPatch: { tsdfRes: 32, nerfSamples: 32, peLevels: 6, beamStiffness: 1.0 },
      visibleLayers: ["nerf"],
      canvasStage: "nerf-only",
      camera: { scale: 1.15, nx: 0.5, ny: 0.5 }
    },
    {
      id: "lab46-q5",
      kicker: "Concept Check",
      title: "Matching Scene Representations to Robotics Tasks",
      question:
        "Which architectural assignment best matches each scene representation in this lab to its primary engineering strength in a real manipulation pipeline?",
      options: [
        "TSDF for soft-body elastic stretching, NeRF for microsecond collision checks, and 4DGS for sparse loop-closure smoothing.",
        "TSDF for fast explicit signed-distance collision checks, Fourier-encoded NeRF for high-detail static view synthesis, and 4DGS for real-time deformable visual tracking.",
        "Unencoded $L = 0$ NeRF for every task because it eliminates both ray-marching latency and Nyquist aliasing.",
        "Coarse $16\\times 16$ TSDF alone to guarantee zero cable snags while minimizing memory."
      ],
      correctIndex: 1,
      hint: "Recall what each of the three panels in Step 4 could compute directly without expensive retraining or aliasing.",
      explanation:
        "TSDF offers direct clearance lookups, Fourier-encoded NeRF recovers fine continuous static appearance without voxel dropouts, and physics-coupled 4DGS tracks live deformable objects through $F_t$ pushforward.",
      presetPatch: { tsdfRes: 48, nerfSamples: 48, peLevels: 6, beamStiffness: 1.0 },
      visibleLayers: ["tsdf", "nerf", "4dgs"],
      canvasStage: "3up-synthesis",
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
    }
  ],
  diveDeeper: [
    {
      id: "dd-intro-1-problem",
      slideId: "intro-1-problem",
      title: "Memory-Latency-Topology Tradeoffs in 3D Scene Formats",
      category: "architecture",
      markdown:
        "Every 3D representation trades off three orthogonal axes: query latency for collision planning, representational resolution for thin structures, and update cost under non-rigid motion. Explicit dense grids scale as $O(N^3)$ in 3D memory, implicit coordinate MLPs compress static scenes into megabytes at the cost of $O(N_{\\text{ray}})$ neural evaluations per pixel, and Lagrangian primitives such as 3D/4D Gaussian splats bridge real-time rasterization with mesh-driven physics [@curless1996tsdf; @mildenhall2020nerf; @robot3dgs2026].",
      formula: "\\text{Memory}_{\\text{TSDF}} = O(N^3), \\qquad \\text{Render}_{\\text{NeRF}} = O(H W N_{\\text{samples}})",
      citations: ["curless1996tsdf", "mildenhall2020nerf", "robot3dgs2026"]
    },
    {
      id: "dd-intro-2-tsdf-zero",
      slideId: "intro-2-tsdf-zero",
      title: "Curless-Levoy Projective TSDF Fusion & Zero-Crossings",
      category: "theory",
      markdown:
        "In Curless and Levoy's volumetric fusion algorithm [@curless1996tsdf], each incoming depth measurement casts rays through voxel centers and computes the signed projective residual $d = z_{\\text{meas}} - z_{\\text{voxel}}$. Clipping $d$ to $[-\\mu, \\mu]$ and normalizing to $[-1, 1]$ restricts updates to a narrow band around true surfaces so noisy far-field hits cannot carve through distant walls. Weighted running averages converge to the maximum-likelihood surface under Gaussian depth noise, and Marching Squares/Cubes extracts the zero isosurface with $O(\\Delta x^2)$ smooth-surface accuracy.",
      formula: "D_{\\text{new}} = \\frac{W D_{\\text{old}} + w d}{W + w}, \\qquad d = \\operatorname{clip}\\!\\left(\\frac{z_{\\text{meas}} - z_{\\text{vox}}}{\\mu}, -1, 1\\right)",
      citations: ["curless1996tsdf"]
    },
    {
      id: "dd-intro-3-nyquist",
      slideId: "intro-3-nyquist",
      title: "Nyquist Sampling Limit and Sub-Voxel Geometry Dropout",
      category: "theory",
      markdown:
        "By the Nyquist-Shannon sampling theorem, a uniform spatial lattice with spacing $\\Delta x$ cannot represent spatial frequencies above $f_N = 1/(2\\Delta x)$. A thin cable of width $w < \\Delta x$ has support narrower than one cell; unless a sample center lands strictly inside the wire and receives a negative signed distance, Marching Squares sees only positive corners and outputs zero contour segments [@curless1996tsdf]. Sparse octrees and voxel hashing (such as OpenVDB or Instant-NGP hash grids) mitigate the $O(N^3)$ memory blowup by allocating fine cells only near occupied surfaces.",
      formula: "w_{\\text{min}} \\sim \\Delta x = \\frac{L_{\\text{domain}}}{N_{\\text{grid}}}, \\qquad f_{\\text{Nyquist}} = \\frac{1}{2\\Delta x}",
      citations: ["curless1996tsdf"]
    },
    {
      id: "dd-intro-4-nerf-rays",
      slideId: "intro-4-nerf-rays",
      title: "Continuous Volume Rendering Integral and Quadrature Conservation",
      category: "theory",
      markdown:
        "NeRF approximates the continuous optical volume rendering integral $C(\\mathbf{r}) = \\int_{t_n}^{t_f} T(t)\\sigma(\\mathbf{r}(t))\\mathbf{c}(\\mathbf{r}(t), \\mathbf{d})\\,dt$ using piecewise-constant quadrature over $N$ intervals of length $\\delta_i = t_{i+1} - t_i$ [@mildenhall2020nerf]. Exact integration across each constant-density slice yields opacity $\\alpha_i = 1 - \\exp(-\\sigma_i \\delta_i)$ and discrete transmittance $T_i = \\prod_{j < i}(1 - \\alpha_j)$. Notice that the weights strictly conserve total probability mass: $\\sum_{i=1}^N T_i \\alpha_i + T_{N+1} = 1$, matching front-to-back alpha compositing in 3DGS [@kerbl2023].",
      formula: "C(\\mathbf{r}) = \\sum_{i=1}^N T_i\\alpha_i\\mathbf{c}_i, \\qquad \\sum_{i=1}^N T_i\\alpha_i + T_{N+1} = 1",
      citations: ["mildenhall2020nerf", "kerbl2023"]
    },
    {
      id: "dd-intro-5-fourier-pe",
      slideId: "intro-5-fourier-pe",
      title: "Neural Tangent Kernel Analysis of Spectral Bias & Fourier PE",
      category: "theory",
      markdown:
        "Neural Tangent Kernel (NTK) theory proves that standard coordinate MLPs have rapidly decaying kernel eigenvalues at high spatial frequencies, causing gradient descent to learn low-frequency averages orders of magnitude faster than sharp edges [@tancik2020fourier]. Lifting each scalar coordinate $p$ through $\\gamma_L(p) = [p, \\sin(2^0\\pi p), \\cos(2^0\\pi p), \\dots, \\sin(2^{L-1}\\pi p), \\cos(2^{L-1}\\pi p)]$ makes the induced NTK stationary and tunable in bandwidth, enabling NeRF to recover sub-voxel cables without changing network depth [@mildenhall2020nerf].",
      formula: "\\gamma_L(p) = \\left(p, \\sin(2^0\\pi p), \\cos(2^0\\pi p), \\dots, \\sin(2^{L-1}\\pi p), \\cos(2^{L-1}\\pi p)\\right)",
      citations: ["tancik2020fourier", "mildenhall2020nerf"]
    },
    {
      id: "dd-intro-6-4dgs",
      slideId: "intro-6-4dgs",
      title: "Continuum Deformation Gradients and Congruence Covariance Maps",
      category: "systems",
      markdown:
        "In continuum mechanics, a triangular element with rest edge matrix $D_m = [\\mathbf{X}_1 - \\mathbf{X}_0, \\mathbf{X}_2 - \\mathbf{X}_0]$ and deformed edge matrix $D_s = [\\mathbf{x}_1 - \\mathbf{x}_0, \\mathbf{x}_2 - \\mathbf{x}_0]$ defines the piecewise-constant deformation gradient $F_t = D_s D_m^{-1}$. Under this affine map, a rest Gaussian density $\\mathcal{N}(\\boldsymbol{\\mu}_0, \\Sigma_0)$ transforms exactly into $\\mathcal{N}(F_t \\boldsymbol{\\mu}_0 + \\mathbf{b}_t, F_t \\Sigma_0 F_t^\\top)$ [@phystwin2025; @robot3dgs2026]. Singular values of $F_t$ give the principal physical stretch ratios along the flexing beam.",
      formula: "F_t = D_s D_m^{-1}, \\qquad \\Sigma_t = F_t\\,\\Sigma_0\\,F_t^\\top \\succ 0",
      citations: ["phystwin2025", "robot3dgs2026"]
    },
    {
      id: "dd-step-tsdf-loss-antenna",
      slideId: "tsdf-loss-antenna",
      title: "Marching Squares Case Table and Edge Interpolation",
      category: "systems",
      markdown:
        "Marching Squares examines the four corner signs of every grid square ($2^4 = 16$ sign combinations). Whenever two adjacent corners have opposite signs $D_a < 0 < D_b$, linear interpolation places the contour vertex at fraction $t = -D_a / (D_b - D_a)$ along that edge [@curless1996tsdf]. If a thin wire falls strictly between grid nodes so all four corners stay positive, the cell classifies as empty (`0000`) and emits zero contour segments, demonstrating why collision planners must pad thin objects or use adaptive grids.",
      formula: "\\mathbf{p}_{\\text{zero}} = \\mathbf{p}_a + \\frac{-D_a}{D_b - D_a}(\\mathbf{p}_b - \\mathbf{p}_a)",
      citations: ["curless1996tsdf"]
    },
    {
      id: "dd-bridge-tsdf-to-nerf",
      slideId: "bridge-tsdf-to-nerf",
      title: "Hierarchical Stratified Ray Sampling in Production NeRFs",
      category: "architecture",
      markdown:
        "Uniformly spacing $N$ samples along a long camera ray wastes most neural network queries in empty air where $\\sigma(\\mathbf{p}) \\approx 0$. NeRF resolves this with coarse-to-fine hierarchical sampling: a coarse pass estimates the weight distribution $w_i = T_i \\alpha_i$ along the ray, normalizes it into a piecewise-constant PDF, and draws fine samples concentrated right around object surfaces where $w_i$ peaks [@mildenhall2020nerf]. This cuts quadrature error dramatically without raising total sample count $N$.",
      formula: "\\hat{w}_i = \\frac{w_i}{\\sum_{j=1}^{N_c} w_j}, \\qquad t_{\\text{fine}} \\sim \\operatorname{PDF}(\\hat{\\mathbf{w}})",
      citations: ["mildenhall2020nerf"]
    },
    {
      id: "dd-step-nerf-continuous-ray",
      slideId: "nerf-continuous-ray",
      title: "Disentangling Quadrature Resolution (N) From Spectral Bandwidth (L)",
      category: "theory",
      markdown:
        "A common pitfall when debugging neural fields is cranking up ray sample count $N$ to fix blurry edges. Quadrature error shrinks as $O(1/N)$ relative to the network's continuous density $\\sigma_\\theta(\\mathbf{p})$, so raising $N$ can never make a smooth $L = 0$ MLP sharp [@tancik2020fourier]. Conversely, raising $L$ too high with too few ray samples $N$ causes thin density spikes to be stepped right over between samples, showing why high-frequency encoding $L$ and adequate ray sampling $N$ must be balanced together [@mildenhall2020nerf].",
      formula: "\\dim(\\gamma_L(\\mathbf{x})) = d(1 + 2L), \\qquad \\delta_i = \\frac{t_{\\text{far}} - t_{\\text{near}}}{N}",
      citations: ["tancik2020fourier", "mildenhall2020nerf"]
    },
    {
      id: "dd-bridge-nerf-to-4dgs",
      slideId: "bridge-nerf-to-4dgs",
      title: "Eulerian Grids vs Lagrangian Deforming Primitives",
      category: "architecture",
      markdown:
        "TSDF voxel grids and coordinate NeRFs are **Eulerian** representations: they answer queries at fixed world coordinates $(x, y, z)$, which becomes awkward when an object bends because material moves across coordinates. **4DGS** is **Lagrangian**: Gaussian primitives travel with material points on a spring-mass or MPM simulation mesh [@phystwin2025; @kerbl2023]. Because appearance rides on the physical particles, optical flow, occlusion, and anisotropic stretching stay consistent automatically across large deformations.",
      formula: "\\mathbf{x}(t) = \\phi(\\mathbf{X}, t), \\qquad F_t(\\mathbf{X}) = \\frac{\\partial \\phi(\\mathbf{X}, t)}{\\partial \\mathbf{X}}",
      citations: ["phystwin2025", "kerbl2023"]
    },
    {
      id: "dd-step-dynamic-4dgs-beam",
      slideId: "dynamic-4dgs-beam",
      title: "SPD Invariance Under Congruence and Inverted-Element Guardrails",
      category: "systems",
      markdown:
        "By Sylvester's law of inertia, the congruence map $\\Sigma_t = F_t \\Sigma_0 F_t^\\top$ preserves strict positive-definiteness if and only if $F_t$ has full rank ($\\det F_t \\neq 0$). In real deformable simulators, extreme compression can briefly invert a triangle ($\\det F_t \\le 0$) and flatten an ellipsoid to zero thickness, breaking rasterization gradients. Production 4DGS engines clamp the minimum singular value of $F_t$ via polar or SVD decomposition (or use barrier potentials) to guarantee $\\Sigma_t \\succ 0$ at every simulation tick [@phystwin2025; @robot3dgs2026].",
      formula: "F_t = U \\operatorname{diag}(s_1, s_2) V^\\top, \\qquad s_{\\max} = \\|F_t\\|_2, \\quad s_{\\min} > 0 \\implies \\Sigma_t \\succ 0",
      citations: ["phystwin2025", "robot3dgs2026"]
    },
    {
      id: "dd-bridge-4dgs-to-synthesis",
      slideId: "bridge-4dgs-to-synthesis",
      title: "Hybrid Perception Pipelines in Closed-Loop Manipulation",
      category: "systems",
      markdown:
        "Closed-loop robotic manipulation runs at two clocks simultaneously: high-rate collision checking and impedance control ($100\\text{–}1000\\text{ Hz}$) need fast metric distance queries, while visual servoing and sim-to-real policy rollouts ($30\\text{–}60\\text{ Hz}$) need photorealistic rendering of moving deformable objects. Hybrid pipelines maintain a TSDF or ESDF for rigid workspace safety while binding 4DGS splats to manipulated soft objects for differentiable visual tracking [@curless1996tsdf; @robot3dgs2026].",
      formula: "d_{\\text{safe}}(\\mathbf{q}) = \\min_{\\mathbf{x} \\in \\mathcal{B}(\\mathbf{q})} D_{\\text{TSDF}}(\\mathbf{x}) > d_{\\min}",
      citations: ["curless1996tsdf", "robot3dgs2026"]
    },
    {
      id: "dd-step-pick-your-rep-synthesis",
      slideId: "pick-your-rep-synthesis",
      title: "Quantitative Comparison: TSDF vs NeRF vs 4DGS",
      category: "architecture",
      markdown:
        "Summarizing the three representations: **TSDF** gives $O(1)$ voxel distance queries and clean mesh extraction via Marching Cubes, at $O(N^3)$ memory and Nyquist loss on thin features [@curless1996tsdf]. **Fourier-PE NeRF** gives compact continuous static fields with sub-voxel sharpness via $\\gamma_L$, at high per-ray MLP compute [@mildenhall2020nerf]. **PhysTwin 4DGS** rasterizes at $100+\\text{ FPS}$ and deforms instantaneously via $\\Sigma_t = F_t \\Sigma_0 F_t^\\top$, making it ideal for live visual twins paired with explicit collision fields [@phystwin2025; @robot3dgs2026].",
      formula: "\\text{TSDF: } O(1)\\text{ SDF} \\quad|\\quad \\text{NeRF: } \\gamma_L\\text{ continuous} \\quad|\\quad \\text{4DGS: } \\Sigma_t = F_t\\Sigma_0 F_t^\\top",
      citations: ["curless1996tsdf", "mildenhall2020nerf", "phystwin2025", "robot3dgs2026"]
    }
  ],
  initSim: (params): Lab46Sim => {
    const beam = init4dgsBeam(8);
    step4dgsBeam(beam, 0.02, 0.05, Number(params.beamStiffness ?? 1.0));
    return {
      tsdfCam: [-1.35, 0.95],
      nerfOrigin: [-1.42, -0.78],
      nerfTarget: [0.85, 0.16],
      beamTipY: 0.05,
      beam,
      cachedTsdfKey: "",
      cachedTsdf: fuse2dTsdfAndExtractContours(Number(params.tsdfRes ?? 32))
    };
  },
  resetSim: (sim, params) => {
    sim.tsdfCam = [-1.35, 0.95];
    sim.nerfOrigin = [-1.42, -0.78];
    sim.nerfTarget = [0.85, 0.16];
    sim.beamTipY = 0.05;
    sim.beam = init4dgsBeam(8);
    step4dgsBeam(sim.beam, 0.02, sim.beamTipY, Number(params.beamStiffness ?? 1.0));
    sim.cachedTsdfKey = "";
  },
  stepSim: (sim, dt, params) => {
    if (dt <= 0) return;
    const stiff = Number(params.beamStiffness ?? 1.0);
    step4dgsBeam(sim.beam, Math.min(dt, 0.03), sim.beamTipY, stiff);
  },
  getHud: (sim, params): HudMetric[] => {
    const tsdf = getTsdf(sim, params);
    const peL = Math.round(Number(params.peLevels ?? 4));
    const nerf = integrateNerfRay({
      origin: sim.nerfOrigin,
      target: sim.nerfTarget,
      numSamples: Number(params.nerfSamples ?? 32),
      peLevels: peL
    });
    return [
      {
        label: "TSDF Grid",
        value: `${tsdf.resolution}×${tsdf.resolution}`,
        tone: tsdf.resolution < 24 ? "orange" : "blue"
      },
      {
        label: "Ant. Contours",
        value: String(tsdf.antennaSegments),
        tone: tsdf.antennaSegments === 0 ? "red" : "green"
      },
      {
        label: "NeRF Final Tₙ",
        value: nerf.finalTransmittance.toFixed(2),
        tone: "purple"
      },
      {
        label: "NeRF Peak wᵢ",
        value: nerf.peakWeight.toFixed(2),
        tone: peL >= 4 ? "purple" : "amber"
      },
      {
        label: "4DGS Max F",
        value: sim.beam.maxStretchRatio.toFixed(2),
        unit: "×",
        tone: sim.beam.maxStretchRatio >= 1.15 ? "green" : "blue"
      },
      {
        label: "4DGS Σₜ",
        value: sim.beam.allCovSpd ? "SPD ✓" : "ERR",
        tone: sim.beam.allCovSpd ? "green" : "red"
      }
    ];
  },
  getHandles: (safe, state): DragHandle[] => {
    const panels = computePanels(safe, state);
    if (!state.sim.lastPanels) {
      state.sim.lastPanels = panels;
    } else {
      state.sim.lastPanels.pTsdf = panels.pTsdf;
      state.sim.lastPanels.pNerf = panels.pNerf;
      state.sim.lastPanels.p4dgs = panels.p4dgs;
    }
    const { pTsdf, pNerf, p4dgs } = panels;
    const matchInner = (cached: SafeRect | undefined, box: { x: number; y: number; w: number; h: number }) =>
      cached && Math.abs(cached.fullW - box.w) < 2 && Math.abs(cached.fullH - box.h) < 2
        ? cached
        : approxPanelInner(box);

    const inTsdf = matchInner(state.sim.lastPanels.inTsdf, pTsdf);
    const inNerf = matchInner(state.sim.lastPanels.inNerf, pNerf);
    const in4dgs = matchInner(state.sim.lastPanels.in4dgs, p4dgs);

    const out: DragHandle[] = [];
    if (hasLayer(state, "tsdf") && isHandleFocused(state, "cam")) {
      const mA = makePanelMapper(inTsdf);
      const [ax, ay] = mA.toPx(state.sim.tsdfCam[0], state.sim.tsdfCam[1]);
      out.push({ id: "cam", x: ax, y: ay, radius: 8, label: "Depth Cam" });
    }
    if (hasLayer(state, "nerf")) {
      const mB = makePanelMapper(inNerf);
      if (isHandleFocused(state, "rayOrigin")) {
        const [bx1, by1] = mB.toPx(state.sim.nerfOrigin[0], state.sim.nerfOrigin[1]);
        out.push({ id: "rayOrigin", x: bx1, y: by1, radius: 8, label: "Ray Origin" });
      }
      if (isHandleFocused(state, "rayAim")) {
        const [bx2, by2] = mB.toPx(state.sim.nerfTarget[0], state.sim.nerfTarget[1]);
        out.push({ id: "rayAim", x: bx2, y: by2, radius: 8, label: "Ray Aim" });
      }
    }
    if (hasLayer(state, "4dgs") && isHandleFocused(state, "beamTip")) {
      const mC = makePanelMapper(in4dgs);
      const [cx, cy] = mC.toPx(1.25, state.sim.beamTipY);
      out.push({ id: "beamTip", x: cx, y: cy, radius: 8, label: "Beam Tip" });
    }
    return out;
  },
  onDrag: (handleId, ctx, sim) => {
    const panels = sim.lastPanels ?? computePanels(ctx.safe);
    const { pTsdf, pNerf, p4dgs } = panels;
    const inTsdf = sim.lastPanels?.inTsdf ?? approxPanelInner(pTsdf);
    const inNerf = sim.lastPanels?.inNerf ?? approxPanelInner(pNerf);
    const in4dgs = sim.lastPanels?.in4dgs ?? approxPanelInner(p4dgs);

    if (handleId === "cam") {
      const mA = makePanelMapper(inTsdf);
      sim.tsdfCam = mA.toWorld(ctx.x, ctx.y);
      sim.cachedTsdfKey = "";
    } else if (handleId === "rayOrigin") {
      const mB = makePanelMapper(inNerf);
      sim.nerfOrigin = mB.toWorld(ctx.x, ctx.y);
    } else if (handleId === "rayAim") {
      const mB = makePanelMapper(inNerf);
      sim.nerfTarget = mB.toWorld(ctx.x, ctx.y);
    } else if (handleId === "beamTip") {
      const mC = makePanelMapper(in4dgs);
      const [, wy] = mC.toWorld(ctx.x, ctx.y);
      sim.beamTipY = clamp(wy, -1.0, 1.0);
    }
  },
  draw: (ctx, safe, state) => {
    const panels = computePanels(safe, state);
    state.sim.lastPanels = panels;
    const { pTsdf, pNerf, p4dgs } = panels;
    const showTsdf = hasLayer(state, "tsdf");
    const showNerf = hasLayer(state, "nerf");
    const show4dgs = hasLayer(state, "4dgs");

    const drawSceneTruth = (toPx: (x: number, y: number) => [number, number], scale: number, fillAlpha = 0.06) => {
      const [dcx, dcy] = toPx(SCENE_DISK.cx, SCENE_DISK.cy);
      ctx.save();
      ctx.beginPath();
      ctx.arc(dcx, dcy, SCENE_DISK.radius * scale, 0, Math.PI * 2);
      ctx.fillStyle = `rgba(42, 120, 214, ${fillAlpha})`;
      ctx.fill();
      ctx.strokeStyle = PALETTE.mute;
      ctx.lineWidth = 1.2;
      ctx.setLineDash([4, 3]);
      ctx.stroke();

      const [ax0, ay0] = toPx(SCENE_ANTENNA.x0, SCENE_ANTENNA.y0);
      const [ax1, ay1] = toPx(SCENE_ANTENNA.x1, SCENE_ANTENNA.y1);
      ctx.beginPath();
      ctx.moveTo(ax0, ay0);
      ctx.lineTo(ax1, ay1);
      ctx.strokeStyle = "rgba(235, 104, 52, 0.45)";
      ctx.lineWidth = Math.max(2, SCENE_ANTENNA.halfWidth * 2 * scale);
      ctx.lineCap = "round";
      ctx.setLineDash([]);
      ctx.stroke();
      ctx.restore();
    };

    let inABox: SafeRect | undefined;
    let inBBox: SafeRect | undefined;
    let inCBox: SafeRect | undefined;

    // PANEL (a): 2D TSDF Voxel Grid + Marching Squares
    if (showTsdf) {
      const inA = drawPanelFrame(
        ctx,
        pTsdf.x,
        pTsdf.y,
        pTsdf.w,
        pTsdf.h,
        showNerf || show4dgs
          ? pTsdf.w < 215
            ? "(a) 2D TSDF Grid"
            : "(a) 2D TSDF & Marching Sq."
          : "2D TSDF Voxel Fusion & Marching Squares",
        `${Math.round(Number(state.params.tsdfRes ?? 32))}² grid`,
        PALETTE.blue
      );
      inABox = inA;
      state.sim.lastPanels.inTsdf = inA;

      ctx.save();
      ctx.beginPath();
      ctx.rect(inA.x, inA.y, inA.w, inA.h);
      ctx.clip();

      const mA = makePanelMapper(inA);
      drawRoundedBox(ctx, mA.rect.x, mA.rect.y, mA.rect.w, mA.rect.h, 6, {
        fill: "#fcfdff",
        stroke: PALETTE.line
      });

      const tsdf = getTsdf(state.sim, state.params);
      const cellW = mA.rect.w / (tsdf.resolution - 1);
      const cellH = mA.rect.h / (tsdf.resolution - 1);
      for (let row = 0; row < tsdf.resolution; row++) {
        for (let col = 0; col < tsdf.resolution; col++) {
          const idx = row * tsdf.resolution + col;
          if (tsdf.W[idx] <= 0) continue;
          const wx = tsdf.xMin + (col / (tsdf.resolution - 1)) * (tsdf.xMax - tsdf.xMin);
          const wy = tsdf.yMin + (row / (tsdf.resolution - 1)) * (tsdf.yMax - tsdf.yMin);
          const [px, py] = mA.toPx(wx, wy);
          ctx.fillStyle = divergingColor(-tsdf.D[idx], 0.55);
          ctx.fillRect(px - cellW * 0.5, py - cellH * 0.5, cellW + 0.5, cellH + 0.5);
        }
      }

      drawSceneTruth(mA.toPx, mA.scale, 0.05);

      ctx.save();
      ctx.beginPath();
      ctx.rect(mA.rect.x, mA.rect.y, mA.rect.w, mA.rect.h);
      ctx.clip();
      for (const r of tsdf.cameraRays) {
        if (Math.hypot(r.ox - state.sim.tsdfCam[0], r.oy - state.sim.tsdfCam[1]) > 0.05) continue;
        const [ox, oy] = mA.toPx(r.ox, r.oy);
        const [hx, hy] = mA.toPx(r.hx, r.hy);
        ctx.strokeStyle = r.hit ? "rgba(27, 175, 122, 0.35)" : "rgba(148, 163, 184, 0.25)";
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.moveTo(ox, oy);
        ctx.lineTo(hx, hy);
        ctx.stroke();
      }
      ctx.restore();

      ctx.save();
      ctx.strokeStyle = PALETTE.blue;
      ctx.lineWidth = 2.4;
      ctx.lineCap = "round";
      ctx.beginPath();
      for (const s of tsdf.segments) {
        const [x1, y1] = mA.toPx(s.x1, s.y1);
        const [x2, y2] = mA.toPx(s.x2, s.y2);
        ctx.moveTo(x1, y1);
        ctx.lineTo(x2, y2);
      }
      ctx.stroke();
      ctx.restore();

      drawBadge(
        ctx,
        tsdf.antennaSegments === 0
          ? "ANTENNA LOST!"
          : `Disk R=${tsdf.measuredDiskRadiusM.toFixed(2)}m · Ant=${tsdf.antennaSegments}`,
        inA.cx,
        inA.y + 9,
        tsdf.antennaSegments === 0 ? PALETTE.red : PALETTE.green,
        { bounds: inA }
      );
      ctx.restore();
    }

    // PANEL (b): NeRF Volume-Rendering Ray Quadrature + Fourier PE
    if (showNerf) {
      const peL = Math.round(Number(state.params.peLevels ?? 4));
      const nSamp = Math.round(Number(state.params.nerfSamples ?? 32));
      const inB = drawPanelFrame(
        ctx,
        pNerf.x,
        pNerf.y,
        pNerf.w,
        pNerf.h,
        showTsdf || show4dgs ? "(b) NeRF Ray Quadrature" : "Continuous NeRF Ray Quadrature & Fourier PE",
        `N=${nSamp} · L=${peL}`,
        PALETTE.purple
      );
      inBBox = inB;
      state.sim.lastPanels.inNerf = inB;

      ctx.save();
      ctx.beginPath();
      ctx.rect(inB.x, inB.y, inB.w, inB.h);
      ctx.clip();

      const mB = makePanelMapper(inB);
      drawRoundedBox(ctx, mB.rect.x, mB.rect.y, mB.rect.w, mB.rect.h, 6, {
        fill: "#fcfdff",
        stroke: PALETTE.line
      });

      const nx = !showTsdf && !show4dgs ? 40 : 28;
      const ny = !showTsdf && !show4dgs ? 30 : 22;
      const blurScale = 0.28 / Math.pow(2, peL * 0.68);
      const antScale = peL === 0 ? 0.06 : clamp(1 - Math.exp(-peL * 0.72), 0.15, 1.0);
      const cw = mB.rect.w / nx;
      const ch = mB.rect.h / ny;
      for (let iy = 0; iy < ny; iy++) {
        const wy = -1.2 + ((iy + 0.5) / ny) * 2.4;
        for (let ix = 0; ix < nx; ix++) {
          const wx = -1.6 + ((ix + 0.5) / nx) * 3.2;
          const { sdf, part } = sceneSdf(wx, wy);
          const occ =
            (part === "disk" ? 1.0 : antScale) * (1 / (1 + Math.exp(sdf / blurScale)));
          if (occ < 0.06) continue;
          const [px, py] = mB.toPx(wx, wy);
          ctx.fillStyle =
            part === "disk"
              ? `rgba(42, 120, 214, ${(occ * 0.35).toFixed(2)})`
              : `rgba(235, 104, 52, ${(occ * 0.48).toFixed(2)})`;
          ctx.fillRect(px - cw * 0.5, py - ch * 0.5, cw + 0.5, ch + 0.5);
        }
      }

      drawSceneTruth(mB.toPx, mB.scale, 0.02);

      const nerf = integrateNerfRay({
        origin: state.sim.nerfOrigin,
        target: state.sim.nerfTarget,
        numSamples: nSamp,
        peLevels: peL
      });
      const [roX, roY] = mB.toPx(nerf.origin[0], nerf.origin[1]);
      const [rtX, rtY] = mB.toPx(state.sim.nerfTarget[0], state.sim.nerfTarget[1]);
      drawArrow(ctx, roX, roY, rtX, rtY, { color: PALETTE.purple, lineWidth: 1.8 });

      for (const samp of nerf.samples) {
        const [sx, sy] = mB.toPx(samp.x, samp.y);
        const rad = 2.0 + clamp(samp.weight * 16, 0, 7.5);
        ctx.save();
        ctx.beginPath();
        ctx.arc(sx, sy, rad, 0, Math.PI * 2);
        ctx.fillStyle = `rgba(${Math.round(samp.rgb[0])}, ${Math.round(samp.rgb[1])}, ${Math.round(samp.rgb[2])}, ${clamp(0.2 + samp.weight * 2.4, 0.2, 0.95)})`;
        ctx.fill();
        ctx.restore();
      }

      const pixColor = `rgb(${Math.round(nerf.accumulatedRgb[0])}, ${Math.round(nerf.accumulatedRgb[1])}, ${Math.round(nerf.accumulatedRgb[2])})`;
      const swatchW = 16;
      const pillBounds = {
        x: inB.x,
        y: inB.y,
        w: Math.max(40, inB.w - swatchW - 6),
        h: inB.h
      };
      drawPillLabel(
        ctx,
        `Tₙ=${nerf.finalTransmittance.toFixed(2)} · PE=${nerf.peDim}d`,
        pillBounds.x + pillBounds.w * 0.5,
        inB.y + 9,
        { color: PALETTE.purple, bounds: pillBounds }
      );
      drawRoundedBox(ctx, inB.x + inB.w - swatchW - 2, inB.y + 2, swatchW, 14, 4, {
        fill: pixColor,
        stroke: PALETTE.ink
      });
      ctx.restore();
    }

    // PANEL (c): Dynamic 4DGS / PhysTwin Deformable Beam
    if (show4dgs) {
      const inC = drawPanelFrame(
        ctx,
        p4dgs.x,
        p4dgs.y,
        p4dgs.w,
        p4dgs.h,
        showTsdf || showNerf ? "(c) 4DGS / PhysTwin Beam" : "Dynamic 4DGS / PhysTwin Deformable Beam",
        "Σₜ = Fₜ Σ₀ Fₜᵀ",
        PALETTE.green
      );
      inCBox = inC;
      state.sim.lastPanels.in4dgs = inC;

      ctx.save();
      ctx.beginPath();
      ctx.rect(inC.x, inC.y, inC.w, inC.h);
      ctx.clip();

      const mC = makePanelMapper(inC);
      drawRoundedBox(ctx, mC.rect.x, mC.rect.y, mC.rect.w, mC.rect.h, 6, {
        fill: "#fcfdff",
        stroke: PALETTE.line
      });

      const beam = state.sim.beam;
      ctx.save();
      ctx.strokeStyle = "rgba(51, 65, 85, 0.35)";
      ctx.lineWidth = 1.2;
      ctx.beginPath();
      for (const sp of beam.springs) {
        const a = beam.nodes[sp.a];
        const b = beam.nodes[sp.b];
        const [x1, y1] = mC.toPx(a.x, a.y);
        const [x2, y2] = mC.toPx(b.x, b.y);
        ctx.moveTo(x1, y1);
        ctx.lineTo(x2, y2);
      }
      ctx.stroke();

      for (const sp of beam.splats) {
        const [gx, gy] = mC.toPx(sp.mean[0], sp.mean[1]);
        const rx = clamp(sp.major * 1.45 * mC.scale, 3, 44);
        const ry = clamp(sp.minor * 1.45 * mC.scale, 2, 34);
        ctx.save();
        ctx.beginPath();
        ctx.ellipse(gx, gy, rx, ry, -sp.angleRad, 0, Math.PI * 2);
        ctx.fillStyle = `${sp.color}44`;
        ctx.fill();
        ctx.strokeStyle = sp.color;
        ctx.lineWidth = 1.7;
        ctx.stroke();
        ctx.restore();
      }

      for (const n of beam.nodes) {
        if (!n.pinned) continue;
        const [nxPx, nyPx] = mC.toPx(n.x, n.y);
        ctx.fillStyle = PALETTE.slate;
        ctx.fillRect(nxPx - 4, nyPx - 4, 8, 8);
      }
      ctx.restore();

      drawBadge(
        ctx,
        `Stretch ${beam.maxStretchRatio.toFixed(2)}× · Σₜ≻0`,
        inC.cx,
        inC.y + 9,
        beam.allCovSpd ? PALETTE.green : PALETTE.red,
        { bounds: inC }
      );
      ctx.restore();
    }

    // Draw visible handles
    const handles = lab46TsdfNerf4dgs.getHandles!(safe, state);
    for (const h of handles) {
      const accent =
        h.id === "cam"
          ? PALETTE.blue
          : h.id === "beamTip"
          ? PALETTE.green
          : PALETTE.purple;
      const hBounds =
        h.id === "cam"
          ? inABox ?? pTsdf
          : h.id === "beamTip"
          ? inCBox ?? p4dgs
          : inBBox ?? pNerf;
      drawDragHandle(ctx, h, {
        hovered: state.hoveredHandle === h.id,
        active: state.activeHandle === h.id,
        accent,
        labelOffsetY: -16,
        bounds: hBounds
      });
    }
  },
  Inspector: Lab46Inspector
};
