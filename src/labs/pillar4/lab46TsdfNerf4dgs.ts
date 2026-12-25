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
  const maxW = Math.max(0.1, nerf.peakWeight);
  const wPts = nerf.samples.map((s, i) => `${xOf(i).toFixed(1)},${yOf(s.weight / maxW).toFixed(1)}`).join(" ");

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
      body: "Imagine a robot reaching for a solid mug right next to a thin orange power cable. If its 3D map misses the wire, the gripper snags it; if the map runs too slowly, collision avoidance stalls. On screen now is our first map style: a 2D **voxel grid (`TSDF`)** fused from virtual depth camera rays (`Depth Cam`). In Steps 2 and 3, we will compare this discrete grid against continuous neural rays (`NeRF`) and deformable splats (`4DGS`).",
      callout: "Blue dashed circle marks the solid target mug; thin orange bar marks the sub-decimeter cable.",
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
      body: "A **Truncated Signed Distance Function (`TSDF`)** chops space into uniform boxes (**voxels**). Each cell stores its signed distance to the nearest surface: negative (blue) inside solid material, positive (orange) in free air, and **truncated to `[-1, 1]`** far from surfaces so distant empty space wastes no memory and ignores sensor depth noise. **Zero-crossings** occur where adjacent cells flip sign from `-` to `+`, and **Marching Squares** (or 3D Marching Cubes) connects those crossings into the solid blue collision outline.",
      callout: "Blue Marching Squares contours trace the exact zero-crossings between negative interior and positive air cells.",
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
      body: "Drop the grid from `32²` down to `16²` and watch the thin orange antenna vanish from the blue collision contours (`Ant. Contours = 0`)! This failure is **Nyquist spatial aliasing**: whenever a physical wire is thinner than one grid cell spacing `Δx`, it slips straight between sample points without ever flipping a cell negative. The real wire is still sitting on the table, yet the robot's discrete collision map goes completely blind to it.",
      callout: "At 16² resolution, the antenna falls below the Nyquist sampling limit and disappears from collision checks.",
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
      body: "To avoid rigid grid cells, a **Neural Radiance Field (`NeRF`)** asks a small neural network for fog density `σ_i` and color `c_i` at `N` sample dots spaced `δ_i` apart along each purple camera ray from near (`t_near`) to far (`t_far`). Each slice blocks fraction `α_i = 1 − exp(−σ_i δ_i)` of incoming light, while **transmittance `T_i`** tracks how much light survived earlier slices (the same tinted-glass rule as 3DGS!). The small square swatch in the top-right shows the final mixed pixel RGB color.",
      callout: "Dot size along the purple ray shows contribution weight wᵢ = Tᵢ αᵢ; top-right swatch shows the rendered pixel color.",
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
      body: "Watch what happens at `L = 0` when raw `(x, y)` coordinates feed straight into a coordinate MLP: the network suffers **spectral bias**, meaning it naturally prefers smooth, blurry hills and smears the thin antenna into faint orange haze no matter how many ray samples `N` you add! **Fourier Positional Encoding (`PE`)** expands each coordinate into `L` sine and cosine octave waves (`sin(2^k π x), cos(2^k π x)`), raising input size to `PE = 2 + 4L` (`26d` at `L = 6`) so sharp sub-voxel wires snap into focus.",
      callout: "Ray samples N refine integration along the line; Fourier PE bands L >= 4 give the network sharp spatial bandwidth.",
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
      body: "Both `TSDF` grids and static `NeRFs` freeze when a flexible cable or spatula bends. Connecting back to static Gaussian splats (`Lab 4.2`), **PhysTwin / 4DGS** pins colored ellipsoids onto a live spring-mass triangle mesh. As the beam flexes, each cell compares its deformed edge vectors (`D_s`) to its rest edge vectors (`D_m`) via the **deformation gradient `F_t = D_s D_m⁻¹`**, stretching every splat covariance smoothly as `Σ_t = F_t Σ_0 F_tᵀ` while staying strictly positive-definite (**`SPD`**).",
      callout: "Every ellipse stretches and rotates in lockstep with the spring mesh without retraining.",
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
      body: "We open with Truncated Signed Distance Function (`TSDF`) voxel grids, the classic tool for robot collision mapping. Depth rays fuse distances into uniform cells, and Marching Squares traces the blue outline around the solid disk and thin orange antenna. The HUD badge `Ant. Contours` counts extracted contour segments on that wire: lowering resolution to `16²` causes Nyquist spatial aliasing to drop `Ant. Contours` to `0`, hiding a real physical cable from the robot's planner.",
      tryPrompt: "Lower **TSDF Grid Resolution** down to `16²` (and move **Depth Cam** if you like) until the thin antenna disappears.",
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
        prompt: "Lower **TSDF Grid Resolution** to `16²` so the thin antenna vanishes (`Ant. Contours = 0`).",
        check: (sim, params) => Number(params.tsdfRes ?? 32) <= 16 && getTsdf(sim, params).antennaSegments === 0,
        progressText: (sim, params) => {
          const t = getTsdf(sim, params);
          return `Grid ${t.resolution}² · Ant. segs: ${t.antennaSegments} (target 0)`;
        }
      },
      takeaway: "Uniform voxel grids suffer Nyquist spatial aliasing: features thinner than the voxel spacing disappear completely.",
      whyExplanation:
        "Coarsening the voxel grid caused the thin orange antenna to vanish completely from the extracted surface contours. Uniform grids suffer from spatial aliasing: any cable, rim, or tool thinner than one voxel cell can become invisible to a robot's collision checker.",
      formalization: {
        label: "Formalize: Weighted TSDF Voxel Fusion",
        formula: "D_{\\text{new}} = \\frac{W D_{\\text{old}} + w d}{W + w}, \\qquad W_{\\text{new}} = W + w",
        note: "Truncated depth residuals fuse incrementally into $[-1, 1]$, but Marching Squares misses wires thinner than $\\Delta x$ [@curless1996tsdf].",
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
          body: "Step 1 showed coarse voxels dropping thin antennas completely. Neural Radiance Fields (NeRF) remove fixed grid cells and evaluate density σ(p) continuously at N quadrature points along every ray. Notice the two distinct controls: N sets numerical integration accuracy along the line, whereas Fourier Positional Encoding bands L set the network's spatial sharpness bandwidth (input dimension PE = 2 + 4L). Without L >= 4, MLP spectral bias blurs thin wires regardless of N.",
          callout: "Even 64 ray samples stay blurry at L = 0; raise Fourier PE bands L >= 4 to resolve sharp boundaries.",
          presetPatch: { tsdfRes: 32, nerfSamples: 16, peLevels: 0, beamStiffness: 1.0 },
          visibleLayers: ["nerf"],
          canvasStage: "nerf-only",
          focusHandles: [],
          hudIndices: [2, 3],
          autoPlay: false,
          camera: { scale: 1.15, nx: 0.50, ny: 0.50 }
        }
      ],
      body: "To recover sub-voxel wires, Neural Radiance Fields replace discrete grids with a continuous coordinate network evaluated along rays. Without Fourier positional encoding (`L = 0`), neural spectral bias blurs the thin antenna into faint orange haze regardless of sample count `N`. Raise **Fourier PE Bands (L)** to `L >= 4` to sharpen the ray weights and top-right pixel swatch.",
      tryPrompt: "Predict first, then raise **Fourier PE Bands (L)** to `4+` while dragging **Ray Origin** and **Ray Aim** across the antenna.",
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
        prompt: "Raise **Fourier PE Bands (L)** to `L ≥ 4` to sharpen the thin antenna along the ray.",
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
        question: "When Fourier PE is off (`L = 0`), does increasing ray samples `N` from 16 to 64 fix the blurry antenna?",
        options: [
          "Yes: finer ray quadrature sharpens any MLP boundary automatically",
          "No: the underlying coordinate MLP still suffers low-frequency spectral bias until Fourier PE bands L ≥ 4 are added",
          "Yes: increasing N triggers Marching Squares surface extraction",
          "No: increasing N turns transmittance T_i negative along the ray"
        ],
        correctIndex: 1,
        hint: "Try sliding NeRF Ray Samples (N) to 64 while keeping L = 0 and check whether the orange density cloud sharpens.",
        explanation: "More quadrature samples $N$ only integrate the smooth MLP density field more finely; Fourier positional encoding bands $L$ are required to represent sharp thin boundaries [@mildenhall2020nerf]."
      },
      takeaway: "Continuous rays eliminate voxel dropouts, but Fourier positional encoding L is essential to defeat MLP spectral bias.",
      whyExplanation:
        "Adding Fourier positional encoding bands sharpened the blurry density cloud so the continuous ray cleanly resolved the thin antenna without discrete voxel gaps. Neural fields avoid grid dropouts by mapping coordinates into high-frequency sinusoidal features, though marching rays per pixel remains computationally heavy.",
      formalization: {
        label: "Formalize: NeRF Volume Quadrature & Fourier PE",
        formula: "C = \\sum_{i=1}^N T_i\\!\\left(1 - e^{-\\sigma_i \\delta_i}\\right)\\mathbf{c}_i, \\qquad T_i = \\exp\\!\\left(-\\sum_{j=1}^{i-1}\\sigma_j\\delta_j\\right)",
        note: "Transmittance $T_i$ decays monotonically along the ray while $L$-band sinusoidal encoding resolves high-frequency density $\\sigma(\\mathbf{p})$ [@mildenhall2020nerf].",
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
          body: "Static TSDF grids and NeRFs assume objects sit still. When a robot bends a cable or pushes foam, re-integrating voxels or retraining NeRF takes too long. PhysTwin 4D Gaussian Splatting (4DGS) pins each 3D ellipsoid onto a live spring-mass mesh. Each triangle compares its current deformed edge vectors (matrix D_s) against its rest material edge vectors (matrix D_m) to get deformation gradient F_t = D_s D_m⁻¹, pushing covariance forward instantly via Σ_t = F_t Σ_0 F_tᵀ while staying SPD.",
          callout: "Pull the soft beam tip upward to watch every ellipse stretch cleanly along the flexing curve.",
          presetPatch: { tsdfRes: 32, nerfSamples: 32, peLevels: 4, beamStiffness: 0.7 },
          visibleLayers: ["4dgs"],
          canvasStage: "4dgs-only",
          focusHandles: [],
          hudIndices: [4, 5],
          autoPlay: false,
          camera: { scale: 1.15, nx: 0.52, ny: 0.50 }
        }
      ],
      body: "While `TSDF` grids and static `NeRFs` capture fixed scenes, both freeze when a robot bends a deformable object. `PhysTwin` 4D Gaussian Splatting binds ellipses to a spring-mass mesh so each cell's deformation gradient `F_t = D_s D_m⁻¹` pushes covariances forward smoothly (`Σ_t = F_t Σ_0 F_tᵀ`). Soften spring stiffness to `0.4×` and pull **Beam Tip** up past `1.15×` stretch.",
      tryPrompt: "Lower **4DGS Spring Stiffness** to `0.4×` and drag **Beam Tip** high upward (`y ≥ 0.7`) until peak stretch exceeds `1.15×`.",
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
        prompt: "Soften **4DGS Spring Stiffness** (`0.4×`) and drag **Beam Tip** upward so `4DGS Max F ≥ 1.15×` while keeping `Σₜ` SPD.",
        check: (sim) => sim.beam.maxStretchRatio >= 1.15 && sim.beam.allCovSpd,
        progressText: (sim) =>
          `Max F=${sim.beam.maxStretchRatio.toFixed(2)}× / 1.15× · Σₜ ${sim.beam.allCovSpd ? "SPD ✓" : "ERR"}`
      },
      takeaway: "Pushing Gaussian covariances through local deformation gradients keeps splats anisotropic, smooth, and strictly positive-definite.",
      whyExplanation:
        "Bending the soft beam stretched and rotated every attached Gaussian splat automatically through its local deformation gradient while keeping every covariance matrix valid. In deformable manipulation simulators, coupling 4D Gaussian splats to a physics mesh lets visual geometry deform in lockstep with contact forces.",
      formalization: {
        label: "Formalize: PhysTwin 4DGS Covariance Pushforward",
        formula: "F_t = D_s D_m^{-1}, \\qquad \\Sigma_t = F_t\\,\\Sigma_0\\,F_t^\\top \\succ 0",
        note: "Coupling Gaussian primitives to a spring mesh guarantees $\\Sigma_t \\succ 0$ whenever $\\Sigma_0 \\succ 0$ and $\\det F_t \\ne 0$ [@phystwin2025; @robot3dgs2026].",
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
          body: "No single 3D map wins every robotics benchmark alone. Uniform TSDF voxel grids answer distance-to-obstacle queries in microseconds for collision checkers, Fourier-encoded NeRFs recover sub-voxel geometry along continuous rays, and spring-coupled 4DGS tracks live deformable contact in real time. Viewing all three panels together highlights how each format complements the others.",
          callout: "Compare (a) explicit voxel collision bounds, (b) continuous sub-voxel rays, and (c) live deforming splats.",
          presetPatch: { tsdfRes: 48, nerfSamples: 48, peLevels: 6, beamStiffness: 1.0 },
          visibleLayers: ["tsdf", "nerf", "4dgs"],
          canvasStage: "3up-synthesis",
          focusHandles: [],
          hudIndices: [0, 1, 2, 4],
          autoPlay: true,
          camera: { scale: 1.0, nx: 0.50, ny: 0.50 }
        }
      ],
      body: "Inspect all three scene representations side by side to see why robots pair them instead of picking one winner. **`TSDF`** (Truncated Signed Distance Function) voxel grids store clipped surface distances for microsecond collision checks, risking dropped thin wires at coarse resolution. **`NeRF`** (Neural Radiance Field) uses `L`-band Fourier positional encoding to resolve sub-voxel geometry along continuous rays, yet ray-marching each frame is slow. **`4DGS`** (4D Gaussian Splatting) binds ellipsoids to a spring mesh (`F_t`) for real-time dynamic contact deformation. Drag all three handles to compare tradeoffs.",
      tryPrompt: "Manipulate all three representations together: drag **Depth Cam**, **Ray Aim**, and **Beam Tip**, then complete the synthesis check.",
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
        question: "A manipulation robot needs real-time deformable object tracking under contact AND explicit collision distances. Why pair 4DGS with TSDF rather than relying only on NeRF?",
        options: [
          "TSDF provides direct signed-distance collision queries and 4DGS deforms instantaneously via Fₜ without retraining, whereas NeRF requires costly ray marching per view",
          "TSDF cannot represent smooth disks, only thin wires",
          "4DGS requires L = 0 positional encoding to preserve Σₜ ≻ 0",
          "NeRF stores exact finite-element Young's modulus at every voxel"
        ],
        correctIndex: 0,
        hint: "Compare how each representation answers collision queries (direct SDF vs implicit density) and handles live motion (Fₜ pushforward vs ray integration).",
        explanation: "TSDF excels at fast geometric collision checks, NeRF resolves fine continuous visual detail via Fourier PE, and 4DGS warps explicitly under physics via $\\Sigma_t = F_t \\Sigma_0 F_t^\\top$ [@curless1996tsdf; @mildenhall2020nerf; @phystwin2025]."
      },
      takeaway: "Robotic world models combine TSDF collision fields, continuous Fourier-encoded radiance, and explicit 4DGS deformation gradients.",
      whyExplanation:
        "Testing all three panels together clarified why modern robotic world models combine representations rather than relying on just one. TSDF grids deliver instant collision distances, positional-encoded radiance fields capture sub-voxel visual detail, and physics-coupled 4DGS tracks live contact deformation.",
      formalization: {
        label: "Formalize: Scene Representation Tradeoffs",
        formula: "\\text{TSDF: } D(\\mathbf{x}) \\text{ grid} \\quad|\\quad \\text{NeRF: } \\gamma_L(\\mathbf{p}) \\text{ quadrature} \\quad|\\quad \\text{4DGS: } \\Sigma_t = F_t\\Sigma_0 F_t^\\top",
        note: "Choosing the right spatial representation balances Nyquist voxel resolution, ray-marching cost, and real-time physical deformability [@curless1996tsdf; @mildenhall2020nerf; @robot3dgs2026].",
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
        "Why does lowering TSDF grid resolution to 16² erase the thin orange antenna completely while keeping the wide disk?",
      options: [
        "Truncated SDF grids ignore positive distances strictly outside surfaces.",
        "Features thinner than the voxel cell spacing slip between sample points and produce zero Marching Squares crossings.",
        "Marching Squares only draws objects shaded blue.",
        "Fourier positional encoding deletes thin wires at low resolution."
      ],
      correctIndex: 1,
      hint: "Compare the antenna width against cell spacing Δx at 16² versus 48².",
      explanation:
        "Uniform voxel grids suffer Nyquist spatial aliasing: thin geometry smaller than voxel width Δx leaves no consistent signed-distance zero-crossings.",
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
        "In NeRF volumetric quadrature C = Σ T_i * (1 - exp(-σ_i δ_i)) * c_i, what physical quantity does T_i measure?",
      options: [
        "The surface stiffness of the thin antenna.",
        "The voxel grid spacing Δx along the viewing axis.",
        "The fraction of light that survives from the camera to sample i without being blocked by earlier density σ_j.",
        "The number of Fourier frequency bands L in the encoder."
      ],
      correctIndex: 2,
      hint: "Look at the exponent -Σ_{j < i} σ_j δ_j inside T_i.",
      explanation:
        "Transmittance T_i decays monotonically from 1 as accumulated density ahead of sample i absorbs light along the ray.",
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
        "Under PhysTwin 4DGS pushforward Σ_t = F_t Σ_0 F_tᵀ, what condition ensures deformed Gaussian covariances remain strictly positive-definite (SPD)?",
      options: [
        "Turning off spring stiffness so F_t equals the zero matrix.",
        "Restricting the beam to pure rigid rotation without stretching.",
        "Setting Fourier positional encoding bands to L = 0.",
        "Starting with SPD Σ_0 and maintaining a non-singular deformation gradient (det F_t ≠ 0)."
      ],
      correctIndex: 3,
      hint: "Test xᵀ (F_t Σ_0 F_tᵀ) x = (F_tᵀ x)ᵀ Σ_0 (F_tᵀ x) for any nonzero vector x.",
      explanation:
        "Any invertible linear map F_t (det F_t ≠ 0) preserves positive-definiteness of Σ_0 automatically via congruence transformation.",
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
        "Which change fixes the blurry orange density haze of an unencoded NeRF MLP on a thin antenna?",
      options: [
        "Raising Fourier positional encoding bands L >= 4 to overcome the MLP's low-frequency spectral bias.",
        "Keeping L = 0 and raising TSDF voxel count to 64².",
        "Halving the number of ray samples N from 32 to 16.",
        "Lowering beam spring stiffness to 0.4×."
      ],
      correctIndex: 0,
      hint: "Distinguish numerical integration accuracy (N) from network representational bandwidth (L).",
      explanation:
        "Sinusoidal encodings map smooth spatial inputs to higher frequencies so MLPs can represent sharp sub-voxel boundaries without blurring.",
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
        "In the 3-up synthesis view, which pairing best matches each representation's primary strength in a robotic manipulation stack?",
      options: [
        "TSDF for soft-body bending, NeRF for collision queries, 4DGS for sparse factor-graph loop closure.",
        "TSDF for fast explicit collision distances, Fourier-PE NeRF for fine static view reconstruction, and 4DGS for live deformable visual tracking.",
        "Use L = 0 NeRF for all tasks because it eliminates both ray cost and aliasing.",
        "Use 16² TSDF alone to track thin wires and flexible cables."
      ],
      correctIndex: 1,
      hint: "Compare panel (a) signed-distance contours, panel (b) continuous ray weights, and panel (c) flexing deformation gradients.",
      explanation:
        "Each representation excels on one axis: TSDF delivers instant geometric distances, NeRF captures sharp continuous appearance, and 4DGS deforms explicitly with physics.",
      presetPatch: { tsdfRes: 48, nerfSamples: 48, peLevels: 6, beamStiffness: 1.0 },
      visibleLayers: ["tsdf", "nerf", "4dgs"],
      canvasStage: "3up-synthesis",
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
    }
  ],
  diveDeeper: [
    {
      id: "dd-tsdf-marching",
      title: "Curless-Levoy TSDF Fusion & Marching Squares",
      category: "theory",
      markdown: "Projective depth residuals are truncated to $[-\\mu, \\mu]$, normalized to $[-1, 1]$, and fused incrementally with constant or angle-weighted confidence $w$ [@curless1996tsdf]. Zero-crossings on adjacent grid edges yield piecewise linear contours with error $O(\\Delta x^2)$ for smooth surfaces but complete dropout below Nyquist.",
      formula: "D_{\\text{new}} = \\frac{W D_{\\text{old}} + w d}{W + w}, \\qquad W_{\\text{new}} = W + w",
      citations: ["curless1996tsdf"]
    },
    {
      id: "dd-nerf-pe",
      title: "NeRF Ray Quadrature & High-Frequency Positional Encoding",
      category: "architecture",
      markdown: "Because coordinate MLPs exhibit low-frequency spectral bias, mapping coordinates $\\mathbf{p}$ through $\\gamma(\\mathbf{p})$ with $L$ octave sinusoids enables sharp density transitions $\\sigma(\\mathbf{p})$ for thin structures [@mildenhall2020nerf]. Transmittance $T_i$ guarantees conservation $\\sum_i T_i \\alpha_i + T_N = 1$.",
      formula: "C = \\sum_{i=1}^N T_i\\!\\left(1 - e^{-\\sigma_i \\delta_i}\\right)\\mathbf{c}_i, \\quad T_i = \\exp\\!\\left(-\\sum_{j=1}^{i-1}\\sigma_j\\delta_j\\right)",
      citations: ["mildenhall2020nerf"]
    },
    {
      id: "dd-phystwin-4dgs",
      title: "PhysTwin & Robot3DGS: Covariance Pushforward Σₜ = Fₜ Σ₀ Fₜᵀ",
      category: "systems",
      markdown: "Coupling explicit Gaussian splats to a spring-mass or MPM mesh computes each triangle's $F_t = D_s D_m^{-1}$ and transforms rest covariances via $\\Sigma_t = F_t \\Sigma_0 F_t^\\top$ [@phystwin2025; @robot3dgs2026]. Whenever $\\Sigma_0 \\succ 0$ and $\\det F_t \\ne 0$, $\\Sigma_t$ stays symmetric positive definite.",
      formula: "F_t = D_s D_m^{-1}, \\qquad \\Sigma_t = F_t\\,\\Sigma_0\\,F_t^\\top \\succ 0",
      citations: ["phystwin2025", "robot3dgs2026"]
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
