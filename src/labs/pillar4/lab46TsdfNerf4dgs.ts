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
      id: "intro-0-overview",
      kicker: "Big Picture",
      title: "Overview: TSDF, NeRF & 4DGS",
      body: "Reach across a kitchen counter for a ceramic mug sitting beside a thin power cord. Miss the wire, and you snag the whole appliance. In this lab, you will compare three foundational **3D scene representations** used in robotics: discrete voxel grids (`TSDF`), continuous neural ray fields (`NeRF`), and live deforming Gaussian splats (`4DGS`), discovering what each format captures cleanly and where it breaks.",
      callout: "2D TSDF Marching Squares vs NeRF ray quadrature & Fourier PE vs PhysTwin 4DGS deformation-gradient splats.",
      camera: { scale: 1.01 }
    },
    {
      id: "intro-1-problem",
      kicker: "3D Scene Representations",
      title: "Mapping Both Solid Mugs and Thin Cables in 3D",
      body: "Every representation trades off three pressures: spatial resolution $\\Delta x$ (whether thin wires survive), query speed (microsecond collision checks vs. slow ray marching), and update speed when soft objects bend.\n\nOn screen right now is our first format: a 2D slice of a uniform **voxel grid** fused from depth rays emitted by **Depth Cam**. The blue dashed circle marks the true solid mug cross-section, the thin orange bar marks the sub-decimeter cable, and the solid blue contour shows the collision boundary the robot actually perceives. Next, we unpack the signed-distance rule that turns raw depth rays into that blue contour.",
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
      body: "Slide 1 showed a discrete voxel map reconstructing both the mug and the thin cable. To build that map from noisy depth frames, each grid cell stores its signed distance $D$ to the nearest surface: negative inside solid matter (blue), positive in open air (orange), and `0` right on the surface, clipped to $[-1, 1]$ near the boundary. This representation is called a **Truncated Signed Distance Function** (`TSDF`).\n\nEach new clipped depth residual $d$ with confidence weight $w$ updates the cell's running average via $D_{\\text{new}} = (W D_{\\text{old}} + w d)/(W + w)$. Averaging cancels out sensor noise without carving holes through distant walls.\n\nWhenever one cell is negative and its neighbor is positive, the surface must cross zero between them. **Marching Squares** (or Marching Cubes in 3D) connects those **zero-crossings** into the solid blue collision contour on screen, giving motion planners instant $O(1)$ clearance lookups. Next, we see what fails when memory budgets force those grid cells to grow too coarse.",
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
      body: "Slide 2 showed Marching Squares drawing solid blue boundaries wherever adjacent cells flip sign from negative to positive. Now shrink the grid down to $16\\times 16$ cells on screen. The wide mug still keeps a chunky outline, yet the thin orange cable vanishes completely from the blue collision contours (`Ant. Contours` drops to `0`).\n\nNotice that this failure is purely a discretization artifact, not a physical disappearance: the real cable never moved off the counter. Whenever an object is thinner than one grid spacing $\\Delta x$, it slips cleanly between neighboring cell centers without turning any cell negative. Signal-processing engineers call this dropout **Nyquist spatial aliasing**.\n\nWhy not just make every cell tiny? Halving $\\Delta x$ across a 3D room multiplies voxel memory by eight ($2^3$), which is why uniform grids struggle to capture thin wires across large rooms. Next, we replace fixed grids with continuous neural fields evaluated along camera rays.",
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
      body: "Slide 3 showed uniform grids erasing thin wires whenever cell spacing $\\Delta x$ is too wide. To escape fixed cells altogether, a **Neural Radiance Field** (`NeRF`) stores the scene inside a continuous neural network queried at any exact $(x, y)$ coordinate. To render one pixel along the purple viewing ray, the renderer samples density $\\sigma_i$ and color $\\mathbf{c}_i$ at $N$ points spaced $\\delta_i$ apart from $t_{\\text{near}}$ to $t_{\\text{far}}$.\n\nEach short segment absorbs fraction $\\alpha_i = 1 - \\exp(-\\sigma_i \\delta_i)$ of incoming light. Gut-check both limits: in empty air ($\\sigma_i = 0$), $\\alpha_i = 0$ lets all light pass; inside solid matter ($\\sigma_i$ huge), $\\alpha_i \\to 1$ blocks the ray completely.\n\nMeanwhile, **transmittance** $T_i = \\exp(-\\sum_{j<i}\\sigma_j\\delta_j)$ tracks the light surviving every closer segment before reaching point $i$. Multiplying $w_i = T_i \\alpha_i$ sets each sample's dot radius on screen, and summing $C = \\sum_{i=1}^N w_i \\mathbf{c}_i$ produces the rendered pixel swatch in the top-right corner. Next, we uncover a neural artifact that still blurs thin wires unless we transform the input coordinates.",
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
      body: "Slide 4 showed continuous rays detecting the thin orange cable without any voxel grid. Now try the naive setup on screen: feed raw $(x, y)$ coordinates straight into a plain multilayer perceptron (`MLP`) with $L = 0$ encoding bands. The sharp orange wire smears into a wide, blurry haze, and even quadrupling ray samples $N$ barely helps.\n\nThat blur is a neural-network artifact called **spectral bias**: plain `MLP`s naturally learn smooth, low-frequency hills far faster than razor-thin edges.\n\n**Fourier Positional Encoding** (`PE`) breaks that ceiling by expanding each coordinate into $L$ octave sine and cosine waves, $\\sin(2^k \\pi x)$ and $\\cos(2^k \\pi x)$. That gives the network $2 + 4L$ input features (up to `26` features at $L = 6$), letting the continuous field carve crisp sub-voxel boundaries. Next, we ask what happens when objects bend and move in real time.",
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
      body: "Slides 1 through 5 compared discrete `TSDF` grids and continuous `NeRF`s on static scenes. Real manipulation involves cables, cloth, and soft spatulas that flex under contact, where re-fusing voxels or retraining a `NeRF` every millisecond is far too slow. Extending static 3D Gaussian Splatting, **PhysTwin 4D Gaussian Splatting** (`4DGS`) pins colored Gaussian ellipsoids directly to a live spring-mass physics mesh.\n\nAs the flexible beam on screen bends, each triangle compares its deformed edge matrix $D_s$ against its rest edge matrix $D_m$ to get the local **deformation gradient** $F_t = D_s D_m^{-1}$. Pushing each rest covariance $\\Sigma_0$ forward via $\\Sigma_t = F_t \\Sigma_0 F_t^\\top$ stretches and rotates every splat in microseconds with zero neural retraining.\n\nGut-check the rest case: when the beam is unbent, $D_s = D_m$ so $F_t = I$ and $\\Sigma_t = \\Sigma_0$. As long as $F_t$ does not collapse flat ($\\det F_t \\neq 0$), $\\Sigma_t$ automatically stays symmetric positive-definite (`SPD`). Next, you will test all three representations hands-on.",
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
      body: "Slides 1 through 3 introduced Truncated Signed Distance Function (TSDF) voxel fusion and Marching Squares zero-crossing extraction. Right now, the $32\\times 32$ voxel grid resolves both the wide circular mug and the thin orange cable, so `Ant. Contours` reports nonzero collision segments along the wire.\n\nA hardware engineer wants to cut map memory and claims that lowering uniform grid resolution only makes object outlines chunkier without ever erasing a physical obstacle completely. Falsify that claim by finding a grid regime where the thin orange cable drops completely out of the extracted blue Marching Squares contours (`Ant. Contours = 0`), and optionally move **Depth Cam** to test whether viewpoint changes can rescue a sub-voxel wire.",
      tryPrompt: "Falsify the 'merely chunkier' claim by finding a voxel-grid regime where the thin orange cable vanishes completely from the extracted blue collision contours.",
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
        prompt: "Reach the Nyquist spatial-aliasing regime where `Ant. Contours` drops to zero while the physical cable remains in the scene.",
        hint: "How does cell spacing $\\Delta x$ compare to the orange cable's thickness as grid density drops, and what happens to Marching Squares when all four corners of a cell stay positive?",
        check: (sim, params) => Number(params.tsdfRes ?? 32) <= 16 && getTsdf(sim, params).antennaSegments === 0,
        progressText: (sim, params) => {
          const t = getTsdf(sim, params);
          return `Grid ${t.resolution}² · Ant. segs: ${t.antennaSegments} (target 0)`;
        }
      },
      takeaway: "Uniform voxel grids suffer Nyquist spatial aliasing: physical features thinner than the cell spacing vanish from collision contours.",
      whyExplanation:
        "You just refuted the 'merely chunkier' claim via Nyquist spatial aliasing. Once voxel spacing $\\Delta x$ exceeded the cable cross-section, no cell center landed inside the wire to record a negative signed distance, leaving zero sign flips for Marching Squares even though the physical wire never moved. The engineering tradeoff is cubic memory growth ($2^3 = 8\\times$ per halving of $\\Delta x$ in 3D), which is why production stacks use sparse octrees or voxel hashing instead of dense uniform grids.",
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
          body: "Step 1 proved that coarse uniform voxels erase sub-voxel cables completely. Now we switch to a **Neural Radiance Field** (NeRF), which discards fixed grid cells and queries a continuous coordinate network for density $\\sigma(\\mathbf{p})$ and color at $N$ quadrature points along each purple viewing ray. Watch the Inspector chart: purple transmittance $T_i$ decays monotonically as light is absorbed, while orange weight $w_i = T_i \\alpha_i$ peaks wherever the ray strikes solid material.\n\nTwo distinct parameters govern what you see: ray sample count $N$ sets numerical integration spacing $\\delta_i$ along the line, while **Fourier Positional Encoding** band count $L$ sets the network's input feature space ($2 + 4L$ sinusoidal coordinates). Next, you will put a common debugging hunch about blurry neural renders to the test.",
          callout: "Watch how purple transmittance $T_i$ and orange ray weight $w_i = T_i \\alpha_i$ respond to integration density $N$ versus encoding bandwidth $L$.",
          presetPatch: { tsdfRes: 32, nerfSamples: 16, peLevels: 0, beamStiffness: 1.0 },
          visibleLayers: ["nerf"],
          canvasStage: "nerf-only",
          focusHandles: [],
          hudIndices: [2, 3],
          autoPlay: false,
          camera: { scale: 1.15, nx: 0.50, ny: 0.50 }
        }
      ],
      body: "On screen right now, the continuous purple ray passes straight across the thin orange cable, yet the unencoded coordinate network ($L = 0$, $N = 16$) smears the wire into a wide, faint haze with a tiny peak ray weight.\n\nA graphics engineer inspects this blurry render and claims it is merely a ray-marching integration artifact that will sharpen cleanly once you pack enough quadrature samples $N$ along the ray. Test that claim directly on the live ray, then discover what actually sharpens the continuous radiance field so ray weight $w_i$ concentrates crisply onto the sub-voxel cable.",
      tryPrompt: "Test whether finer ray integration alone removes the haze, then find a NeRF configuration that sharply resolves the sub-voxel cable boundary.",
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
        prompt: "Overcome the blurry $L = 0$ neural field so the continuous NeRF ray sharply resolves the thin cable boundary.",
        hint: "If an unencoded coordinate MLP itself represents only a smooth blurred density due to spectral bias, what input transformation raises its spatial frequency ceiling?",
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
          "Peak ray weight $w_i$ doubles at every step because segment length $\\delta_i$ grows larger.",
          "Transmittance $T_i$ turns negative once $N$ exceeds the voxel count of the scene."
        ],
        correctIndex: 1,
        hint: "Does refining the Riemann sum spacing $\\delta_i$ change the spatial frequency bandwidth of the underlying MLP function $\\sigma_\\theta(\\mathbf{p})$?",
        explanation: "Ray quadrature accuracy ($N$) and network representational bandwidth ($L$) solve different problems. Without high-frequency sinusoidal features $\\gamma_L(\\mathbf{p})$, the MLP itself represents only a smooth blurred density, so integrating that blur more finely cannot create a crisp edge."
      },
      takeaway: "Continuous rays eliminate discrete voxel dropouts, but Fourier positional encoding is essential to defeat coordinate-MLP spectral bias.",
      whyExplanation:
        "You just refuted the quadrature-only hunch by separating line integration ($N$) from neural spectral bandwidth ($L$). Mapping coordinates through multi-octave sine and cosine bands lifted the MLP's spatial frequency ceiling so the thin cable formed a crisp density spike, whereas adding ray samples at $L = 0$ merely integrated the same smooth blur more accurately. The tradeoff is that high $L$ paired with too few samples $N$ can step right over razor-thin spikes, while large $N$ multiplies per-pixel MLP cost linearly.",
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
          body: "Steps 1 and 2 evaluated TSDF grids and NeRFs on completely rigid, frozen scenes. When a robotic hand bends a rubber cable or presses a soft sponge, re-integrating a dense voxel grid or retraining a radiance field takes far too long for closed-loop control. We now switch to **PhysTwin 4D Gaussian Splatting** (4DGS), which binds explicit Gaussian ellipsoids directly to a live spring-mass triangle mesh.\n\nEvery time the soft beam flexes, each triangle compares its current deformed edge vectors ($D_s$) against its rest-state edge vectors ($D_m$) to get the local **deformation gradient** $F_t = D_s D_m^{-1}$. Pushing each rest ellipsoid covariance $\\Sigma_0$ through $\\Sigma_t = F_t \\Sigma_0 F_t^\\top$ warps visual appearance instantaneously in lockstep with elastic physics. Next, you will stress-test that congruence transform under a large elastic bend.",
          callout: "Local mesh deformation gradients $F_t = D_s D_m^{-1}$ warp every attached Gaussian ellipsoid live with zero neural retraining.",
          presetPatch: { tsdfRes: 32, nerfSamples: 32, peLevels: 4, beamStiffness: 0.7 },
          visibleLayers: ["4dgs"],
          canvasStage: "4dgs-only",
          focusHandles: [],
          hudIndices: [4, 5],
          autoPlay: false,
          camera: { scale: 1.15, nx: 0.52, ny: 0.50 }
        }
      ],
      body: "On screen right now, colored Gaussian splats sit pinned inside a horizontal elastic beam modeled by a spring-mass mesh. Because the beam is nearly straight, peak local stretch (`4DGS Max F`) sits near $1.00\\times$ and every ellipsoid remains nearly circular.\n\nA skeptic argues that pushing Gaussian covariances through a large non-rigid bend (exceeding $1.15\\times$ local stretch) will shear or flatten $\\Sigma_t = F_t \\Sigma_0 F_t^\\top$ into invalid non-positive-definite ellipses unless the splats are re-optimized from scratch. Test that claim by driving the beam past $1.15\\times$ local stretch and checking whether every pushed-forward covariance stays strictly SPD.",
      tryPrompt: "Test the skeptic's claim by driving the elastic 4DGS beam past $1.15\\times$ local stretch and checking whether every deformed covariance $\\Sigma_t$ stays strictly SPD.",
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
        prompt: "Achieve a large elastic deformation (`4DGS Max F >= 1.15x`) while verifying that every transformed splat covariance $\\Sigma_t$ stays strictly positive-definite (SPD).",
        hint: "What beam compliance and tip deflection produce local stretch $F_t = D_s D_m^{-1}$ above $1.15\\times$, and what property of $F_t$ keeps $\\mathbf{x}^\\top (F_t \\Sigma_0 F_t^\\top) \\mathbf{x} > 0$?",
        check: (sim) => sim.beam.maxStretchRatio >= 1.15 && sim.beam.allCovSpd,
        progressText: (sim) =>
          `Max F=${sim.beam.maxStretchRatio.toFixed(2)}× / 1.15× · Σₜ ${sim.beam.allCovSpd ? "SPD ✓" : "ERR"}`
      },
      takeaway: "Pushing Gaussian covariances through local mesh deformation gradients keeps splats smooth, anisotropic, and strictly positive-definite.",
      whyExplanation:
        "You just refuted the skeptic's claim via Sylvester's congruence theorem. Because every nonzero vector $\\mathbf{x}$ maps to a nonzero vector $F_t^\\top \\mathbf{x}$ whenever $\\det F_t \\neq 0$, starting from $\\Sigma_0 \\succ 0$ guarantees $\\Sigma_t = F_t \\Sigma_0 F_t^\\top \\succ 0$ instantaneously without neural retraining. The practical caveat is extreme compression or element inversion ($\\det F_t \\le 0$), where production 4DGS simulators must clamp minimum singular values or add barrier energies to prevent degenerate flat splats.",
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
          body: "Steps 1 through 3 revealed a fundamental architectural tradeoff: no single 3D representation dominates every requirement of embodied manipulation. Uniform **TSDF** grids answer explicit signed-distance clearance queries in microseconds, yet suffer Nyquist dropout on thin wires when coarse and $O(N^3)$ memory in 3D. Fourier-encoded **NeRFs** resolve continuous sub-voxel geometry without grid cells, yet require expensive per-pixel ray marching.\n\nMeanwhile, **PhysTwin 4DGS** tracks live deformable objects in real time via mesh deformation gradients $F_t$, yet Lagrangian splat clouds are built for rasterization rather than direct free-space distance queries. Seeing all three representations side by side lets you weigh how real robotics pipelines combine them.",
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
      body: "All three spatial representations now run side by side in one synchronized arena: a fine $48\\times 48$ **TSDF** grid on the left, a high-frequency $L = 6$ **NeRF** ray in the center, and a physics-coupled **4DGS** beam on the right.\n\nProbe **Depth Cam**, **Ray Origin**, **Ray Aim**, and **Beam Tip** across the three panels to compare query structure, continuous sharpness, and real-time elasticity directly, then evaluate the architecture design question below.",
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
          "TSDF answers $O(1)$ explicit signed-distance collision queries directly and 4DGS deforms instantaneously via $F_t$ without retraining, whereas NeRF requires costly ray marching and neither natively deforms nor outputs metric SDF clearance.",
          "Standard NeRF cannot represent thin sub-voxel cables even with multi-octave Fourier positional encoding ($L \\ge 4$).",
          "4DGS outputs exact Euclidean signed distances at every free-space voxel, while TSDF only renders RGB color swatches.",
          "TSDF eliminates cubic $O(N^3)$ memory scaling in 3D, whereas NeRF memory grows cubically with scene volume."
        ],
        correctIndex: 0,
        hint: "Which representation natively answers fast metric clearance queries in free space, and which updates appearance in microseconds when a mesh deforms?",
        explanation: "TSDF excels at fast $O(1)$ geometric clearance lookups, Fourier-encoded NeRF excels at sharp continuous static view synthesis (at high ray-marching cost), and physics-coupled 4DGS excels at real-time deformable visual tracking through $\\Sigma_t = F_t \\Sigma_0 F_t^\\top$."
      },
      takeaway: "Modern robotic world models pair TSDF collision fields, continuous radiance priors, and physics-coupled 4DGS rather than relying on one map.",
      whyExplanation:
        "Comparing all three representations side by side highlights why production manipulation stacks stay hybrid. No single format wins on all three axes simultaneously: explicit TSDF/ESDF grids deliver microsecond clearance lookups, Fourier-encoded NeRFs give compact continuous static priors, and Lagrangian 4DGS tracks live elastic deformation at rasterization speeds.",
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
      title: "Nyquist Dropout and Cubic 3D Memory Scaling",
      question:
        "A room-scale dense 3D TSDF uses $5\\text{ cm}$ voxels and misses a $2\\text{ cm}$ power cable completely. A teammate proposes shrinking voxel width $\\Delta x$ by $4\\times$ (to $1.25\\text{ cm}$) across the entire room, claiming memory will only quadruple ($4\\times$). What is wrong with their estimate, and why did the $5\\text{ cm}$ grid drop the cable?",
      options: [
        "Memory grows $4\\times$ as claimed, and the cable vanished only because TSDF truncation deletes orange objects.",
        "Shrinking $\\Delta x$ by $4\\times$ across all three axes multiplies dense 3D memory by $4^3 = 64\\times$; the $5\\text{ cm}$ grid dropped the $2\\text{ cm}$ wire because features narrower than $\\Delta x$ fall between voxel centers without flipping any cell negative.",
        "Shrinking $\\Delta x$ by $4\\times$ multiplies 3D memory by $4^2 = 16\\times$, and the cable vanished because Marching Cubes only runs on odd resolutions.",
        "Dense TSDF memory is independent of $\\Delta x$ because truncation caps distances to $[-1, 1]$."
      ],
      correctIndex: 1,
      hint: "How many voxels fill a 3D cube when you divide each of its three side lengths by $4$, and when does Marching Cubes emit a zero-crossing?",
      explanation:
        "A uniform 3D grid scales as $O((L/\\Delta x)^3)$, so cutting $\\Delta x$ by $4\\times$ multiplies voxel count by $4^3 = 64\\times$. Meanwhile, any feature thinner than $\\Delta x$ can sit entirely between sample centers so every corner stays positive and Marching Squares/Cubes emits zero contour segments.",
      presetPatch: { tsdfRes: 16, nerfSamples: 32, peLevels: 4, beamStiffness: 1.0 },
      visibleLayers: ["tsdf"],
      canvasStage: "tsdf-only",
      camera: { scale: 1.15, nx: 0.5, ny: 0.5 }
    },
    {
      id: "lab46-q2",
      kicker: "Concept Check",
      title: "Occlusion via Surviving Transmittance Along a NeRF Ray",
      question:
        "Along a NeRF ray, sample 5 hits an opaque blue mug with optical depth $\\sigma_5 \\delta_5 = 10$ (so $\\alpha_5 = 1 - e^{-10} \\approx 0.99995$), and sample 8 sits behind the mug inside an orange cable with equally high optical depth $\\sigma_8 \\delta_8 = 10$. Why does sample 8 contribute almost zero orange color to the rendered pixel?",
      options: [
        "Because sample 8 has a smaller local opacity $\\alpha_8$ than sample 5.",
        "Because Fourier positional encoding $L$ zeroes out densities beyond the first surface along a ray.",
        "Because accumulated transmittance $T_8 = \\exp(-\\sum_{j<8} \\sigma_j \\delta_j) \\le e^{-10} \\approx 4.5\\times 10^{-5}$ suppresses weight $w_8 = T_8 \\alpha_8$ regardless of how large $\\alpha_8$ is.",
        "Because NeRF quadrature averages all sample colors with equal weight $1/N$, diluting sample 8."
      ],
      correctIndex: 2,
      hint: "Once the ray accumulates $\\sigma_5 \\delta_5 = 10$ at sample 5, how small is surviving transmittance $T_8 = \\exp(-\\sum_{j < 8} \\sigma_j \\delta_j)$ when it multiplies $\\alpha_8$?",
      explanation:
        "Even though sample 8 has $\\alpha_8 \\approx 1$, transmittance $T_i$ decays exponentially with all foreground optical depth. Passing through the opaque mug collapses $T_8 \\le e^{-10} \\approx 4.5\\times 10^{-5}$, ensuring occluded objects behind opaque surfaces do not bleed through.",
      presetPatch: { tsdfRes: 32, nerfSamples: 32, peLevels: 4, beamStiffness: 1.0 },
      visibleLayers: ["nerf"],
      canvasStage: "nerf-only",
      camera: { scale: 1.15, nx: 0.5, ny: 0.5 }
    },
    {
      id: "lab46-q3",
      kicker: "Concept Check",
      title: "When 4DGS Covariance Pushforward Fails",
      question:
        "A researcher claims that PhysTwin's congruence transform $\\Sigma_t = F_t \\Sigma_0 F_t^\\top$ guarantees every deformed splat stays strictly positive-definite ($\\Sigma_t \\succ 0$) for *any* arbitrary mesh vertex positions, even if a violent impact squashes a triangle completely flat ($\\det F_t = 0$). What is the flaw in their claim?",
      options: [
        "Congruence only preserves SPD under pure rigid rotations and always breaks under elastic stretching.",
        "When $\\det F_t = 0$, the covariance becomes negative-definite with all negative eigenvalues.",
        "Congruence fails unless Fourier positional encoding is turned off ($L = 0$).",
        "Strict SPD requires both $\\Sigma_0 \\succ 0$ and invertible $F_t$ ($\\det F_t \\neq 0$); if $\\det F_t = 0$, a nonzero vector $\\mathbf{x}$ with $F_t^\\top \\mathbf{x} = \\mathbf{0}$ yields $\\mathbf{x}^\\top \\Sigma_t \\mathbf{x} = 0$, collapsing the ellipsoid flat."
      ],
      correctIndex: 3,
      hint: "What happens to the quadratic form $\\mathbf{x}^\\top (F_t \\Sigma_0 F_t^\\top) \\mathbf{x} = (F_t^\\top \\mathbf{x})^\\top \\Sigma_0 (F_t^\\top \\mathbf{x})$ if $F_t^\\top$ has a nonzero nullspace vector $\\mathbf{x}$?",
      explanation:
        "By Sylvester's law of inertia, $F_t \\Sigma_0 F_t^\\top$ is strictly positive-definite if and only if $\\Sigma_0 \\succ 0$ and $F_t$ has full rank ($\\det F_t \\neq 0$). A flat or inverted triangle makes $F_t$ singular, collapsing one ellipsoid axis to zero and breaking rasterization gradients unless singular values are clamped.",
      presetPatch: { tsdfRes: 32, nerfSamples: 32, peLevels: 4, beamStiffness: 0.5 },
      visibleLayers: ["4dgs"],
      canvasStage: "4dgs-only",
      camera: { scale: 1.15, nx: 0.52, ny: 0.5 }
    },
    {
      id: "lab46-q4",
      kicker: "Concept Check",
      title: "Balancing High Fourier PE Bandwidth L Against Ray Samples N",
      question:
        "A team raises Fourier positional encoding to $L = 6$ to sharpen a thin robotic wire, then cuts ray samples down to $N = 6$ to run faster. Suddenly the thin wire flickers in and out as the camera moves. Why did high $L$ alone fail to keep the wire visible?",
      options: [
        "High $L$ creates a razor-thin continuous density spike $\\sigma(\\mathbf{p})$, so coarse quadrature spacing $\\delta_i = (t_{\\text{far}} - t_{\\text{near}})/N$ at $N = 6$ steps straight over the wire between sample points.",
        "Raising $L$ to $6$ reintroduces low-frequency MLP spectral bias and erases sharp boundaries.",
        "Cutting $N$ to $6$ turns the NeRF into a $6\\times 6$ TSDF voxel grid.",
        "Fourier positional encoding only works when $N = 2 + 4L$ exactly."
      ],
      correctIndex: 0,
      hint: "How does the physical thickness of a sharp high-$L$ density spike compare against the step spacing $\\delta_i$ between consecutive ray samples when $N = 6$?",
      explanation:
        "Network bandwidth ($L$) and line quadrature ($N$) must work together. High $L$ allows $\\sigma(\\mathbf{p})$ to form a crisp, narrow spike at the wire, but if sample spacing $\\delta_i$ is wider than that spike, rays intermittently step completely past it without hitting nonzero density.",
      presetPatch: { tsdfRes: 32, nerfSamples: 32, peLevels: 6, beamStiffness: 1.0 },
      visibleLayers: ["nerf"],
      canvasStage: "nerf-only",
      camera: { scale: 1.15, nx: 0.5, ny: 0.5 }
    },
    {
      id: "lab46-q5",
      kicker: "Concept Check",
      title: "Why Fast 4DGS Rasterization Cannot Replace TSDF Clearance Fields",
      question:
        "Even though PhysTwin 4DGS renders deformable scenes at $100+\\text{ FPS}$ without retraining, why do closed-loop robotic manipulation stacks still pair it with an explicit TSDF/ESDF grid for $500\\text{ Hz}$ arm collision avoidance?",
      options: [
        "Because 4DGS ellipsoids cannot stretch or rotate when a spring-mass mesh deforms.",
        "Because 4DGS stores Lagrangian visual ellipsoids optimized for camera rasterization rather than an Eulerian signed-distance field $D(\\mathbf{x})$ that answers $O(1)$ metric free-space clearance queries anywhere around the arm.",
        "Because TSDF grids require zero memory in 3D and never suffer Nyquist spatial aliasing.",
        "Because 4DGS loses positive-definiteness whenever a robot arm moves faster than $30\\text{ Hz}$."
      ],
      correctIndex: 1,
      hint: "Why can an explicit Eulerian grid answer $D(\\mathbf{x})$ at any 3D arm coordinate in $O(1)$ time whereas Lagrangian visual Gaussian ellipsoids cannot?",
      explanation:
        "4DGS excels at fast differentiable rendering and live Lagrangian deformation via $\\Sigma_t = F_t \\Sigma_0 F_t^\\top$, but a cloud of visual splats does not directly encode exact signed metric distance throughout empty workspace. Pairing it with an explicit TSDF/ESDF provides instant $O(1)$ clearance queries for high-rate arm safety.",
      presetPatch: { tsdfRes: 48, nerfSamples: 48, peLevels: 6, beamStiffness: 1.0 },
      visibleLayers: ["tsdf", "nerf", "4dgs"],
      canvasStage: "3up-synthesis",
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
    }
  ],
  diveDeeper: [
    {
      id: "dd-intro-1-problem",
      slideIds: ["intro-0-overview", "intro-1-problem"],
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
      title: "Differentiability and Gradient Flow Across TSDF, NeRF, and 4DGS",
      category: "architecture",
      markdown:
        "Beyond query speed, the three formats differ sharply in how inverse-vision gradients propagate to geometry and physics. Dense **TSDF** fusion averages depth residuals locally and is piecewise-differentiable only inside the narrow $[-\\mu, \\mu]$ truncation band [@curless1996tsdf]. **NeRF** backpropagates photometric loss smoothly through continuous quadrature weights $w_i = T_i \\alpha_i$, yet couples every ray sample through a shared MLP at $O(H W N)$ cost [@mildenhall2020nerf]. **PhysTwin 4DGS** propagates screen-space EWA-splatting gradients directly back into mesh vertices and material stiffness parameters via $\\partial \\Sigma_t / \\partial F_t$, uniting photorealistic rendering with differentiable continuum simulation [@phystwin2025; @robot3dgs2026].",
      formula: "\\frac{\\partial \\mathcal{L}_{\\text{img}}}{\\partial \\mathbf{x}_{\\text{mesh}}} = \\frac{\\partial \\mathcal{L}_{\\text{img}}}{\\partial \\Sigma_t}\\,\\frac{\\partial (F_t \\Sigma_0 F_t^\\top)}{\\partial F_t}\\,\\frac{\\partial F_t}{\\partial \\mathbf{x}_{\\text{mesh}}}",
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
