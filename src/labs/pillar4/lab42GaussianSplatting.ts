import React from "react";
import {
  PALETTE,
  clamp,
  drawArrow,
  drawBadge,
  drawDashedLeader,
  drawDragHandle,
  drawPanelFrame,
  drawPillLabel,
  drawRoundedBox,
  hasLayer,
  isHandleFocused
} from "../../components/canvasPrimitives";
import {
  buildCovariance2D,
  mat2Determinant,
  renderGaussianScanline1D,
  resolveNewtonGaussianContact,
  stepNewtonCloudPhysics,
  type GaussianPrimitive2D,
  type Sim2ContactResult,
  type Vec2
} from "../../sim/worldModels";
import type {
  DragHandle,
  HudMetric,
  LabDefinition,
  LabInspectorProps,
  LabParams,
  SafeRect
} from "../../types/lab";

export interface Lab42Sim {
  gaussians: GaussianPrimitive2D[];
  baseMeans: Vec2[];
  cloudOffset: Vec2;
  cloudVel: Vec2;
  prevProbePos: Vec2;
  probeVel: Vec2;
  selectedIndex: number;
  camPos: Vec2;
  camYaw: number;
  probePos: Vec2;
  probeRadius: number;
  proxyRadius: number;
  scaleMajor: number;
  lastParamScaleMajor: number;
  rotationDeg: number;
  lastParamRotationDeg: number;
  opacity: number;
  lastParamOpacity: number;
  lastContact: Sim2ContactResult;
  lastShowScanline: boolean;
  lastInner?: SafeRect;
}

const WORLD_X_MIN = -3.4;
const WORLD_X_MAX = 4.6;
const WORLD_Y_MIN = -2.2;
const WORLD_Y_MAX = 2.4;

function syncSelectedGaussianParams(sim: Lab42Sim, params: LabParams) {
  const pScale = Number(params.scaleMajor ?? 0.75);
  if (Math.abs(pScale - sim.lastParamScaleMajor) > 1e-4) {
    sim.scaleMajor = pScale;
    sim.lastParamScaleMajor = pScale;
  }

  const pRot = Number(params.rotationDeg ?? -28);
  if (Math.abs(pRot - sim.lastParamRotationDeg) > 1e-4) {
    sim.rotationDeg = pRot;
    sim.lastParamRotationDeg = pRot;
  }

  const pOpacity = Number(params.opacity ?? 0.8);
  if (Math.abs(pOpacity - sim.lastParamOpacity) > 1e-4) {
    sim.opacity = pOpacity;
    sim.lastParamOpacity = pOpacity;
  }

  const sel = sim.gaussians[sim.selectedIndex];
  if (sel) {
    sel.scaleMajor = clamp(sim.scaleMajor, 0.2, 1.4);
    sel.angleDeg = clamp(sim.rotationDeg, -90, 90);
    sel.opacity = clamp(sim.opacity, 0.15, 0.95);
  }
}

function getEffectiveGaussians(sim: Lab42Sim, params: LabParams): GaussianPrimitive2D[] {
  syncSelectedGaussianParams(sim, params);
  return sim.gaussians.map((g, idx) => ({
    ...g,
    mean: [
      sim.baseMeans[idx][0] + sim.cloudOffset[0],
      sim.baseMeans[idx][1] + sim.cloudOffset[1]
    ]
  }));
}

function getProxyCenter(sim: Lab42Sim): Vec2 {
  let mx = 0;
  let my = 0;
  for (const bm of sim.baseMeans) {
    mx += bm[0];
    my += bm[1];
  }
  const n = Math.max(1, sim.baseMeans.length);
  return [mx / n + sim.cloudOffset[0], my / n + sim.cloudOffset[1]];
}

function computeArenaLayout(safe: SafeRect) {
  const pad = safe.w < 460 || safe.h < 340 ? 8 : 16;
  const x = safe.x + pad;
  const y = safe.y + pad;
  const w = Math.max(120, safe.w - pad * 2);
  const h = Math.max(120, safe.h - pad * 2);
  return { x, y, w, h };
}

function approxArenaInner(arena: { x: number; y: number; w: number; h: number }): SafeRect {
  const isCompactH = arena.h < 148;
  const isNarrowW = arena.w < 460;
  const pad = isCompactH ? 8 : isNarrowW ? 10 : 12;
  const headerH = isCompactH ? 22 : isNarrowW ? 30 : 34;
  const x = arena.x + pad;
  const y = arena.y + headerH;
  const w = Math.max(40, arena.w - pad * 2);
  const h = Math.max(40, arena.h - headerH - pad);
  return {
    x,
    y,
    w,
    h,
    cx: x + w * 0.5,
    cy: y + h * 0.5,
    fullW: arena.w,
    fullH: arena.h
  };
}

function makeWorldMapper(inner: SafeRect, showScanline = true) {
  const scanReserve = showScanline ? clamp(Math.round(inner.h * 0.32), 62, 102) : 12;
  const mapX = inner.x + 8;
  const mapY = inner.y + 8;
  const mapW = Math.max(80, inner.w - 16);
  const mapH = Math.max(44, inner.h - scanReserve - 10);

  const spanX = WORLD_X_MAX - WORLD_X_MIN;
  const spanY = WORLD_Y_MAX - WORLD_Y_MIN;
  const scale = Math.min(mapW / spanX, mapH / spanY);
  const drawnW = spanX * scale;
  const drawnH = spanY * scale;
  const ox = mapX + (mapW - drawnW) * 0.5;
  const oy = mapY + (mapH - drawnH) * 0.5;

  const toPx = (wx: number, wy: number): [number, number] => [
    ox + (wx - WORLD_X_MIN) * scale,
    oy + (WORLD_Y_MAX - wy) * scale
  ];
  const toWorld = (px: number, py: number): Vec2 => [
    clamp(WORLD_X_MIN + (px - ox) / scale, WORLD_X_MIN + 0.2, WORLD_X_MAX - 0.2),
    clamp(WORLD_Y_MAX - (py - oy) / scale, WORLD_Y_MIN + 0.2, WORLD_Y_MAX - 0.2)
  ];

  return { toPx, toWorld, scale, mapRect: { x: ox, y: oy, w: drawnW, h: drawnH } };
}

const Lab42Inspector: React.FC<LabInspectorProps<Lab42Sim>> = ({ sim, params, bump }) => {
  const effGaussians = getEffectiveGaussians(sim, params);
  const render = renderGaussianScanline1D(effGaussians, sim.camPos, sim.camYaw, 22, 32);
  const trace = render.centerTrace;
  const centerPx = render.pixels[16];
  const compColor = `rgb(${Math.round(centerPx.rgb[0])}, ${Math.round(centerPx.rgb[1])}, ${Math.round(centerPx.rgb[2])})`;

  const w = 280;
  const h = 132;
  const padL = 58;
  const padR = 88;
  const padT = 18;
  const rowH = 24;
  const barMaxW = w - padL - padR;

  return React.createElement(
    "div",
    { className: "pe-inspector-body" },
    React.createElement(
      "svg",
      {
        viewBox: `0 0 ${w} ${h}`,
        style: { width: "100%", height: "auto", display: "block" }
      },
      React.createElement(
        "text",
        { x: 4, y: 11, fontSize: 8.5, fill: PALETTE.sub, fontWeight: 600 },
        "Depth-Sorted Center Pixel Weights  wᵢ = α'ᵢ · Tᵢ"
      ),
      ...trace.slice(0, 4).map((item, idx) => {
        const y = padT + idx * rowH;
        const wBar = clamp(item.weight, 0, 1) * barMaxW;
        const tBar = clamp(item.transmittanceBefore, 0, 1) * barMaxW;
        return React.createElement(
          "g",
          { key: item.id },
          React.createElement(
            "text",
            { x: 4, y: y + 13, fontSize: 9, fill: PALETTE.ink, fontWeight: 600 },
            `#${idx + 1} ${item.label}`
          ),
          React.createElement("rect", {
            x: padL,
            y: y + 4,
            width: tBar,
            height: 14,
            rx: 3,
            fill: "rgba(15, 23, 42, 0.06)",
            stroke: PALETTE.line
          }),
          React.createElement("rect", {
            x: padL,
            y: y + 4,
            width: item.weight <= 1e-6 ? 0 : Math.max(2, wBar),
            height: 14,
            rx: 3,
            fill: item.hex
          }),
          React.createElement(
            "text",
            {
              x: w - 6,
              y: y + 14,
              fontSize: 8.5,
              fill: PALETTE.sub,
              textAnchor: "end",
              fontFamily: "ui-monospace, monospace"
            },
            `w=${item.weight.toFixed(2)} T=${item.transmittanceBefore.toFixed(2)}`
          )
        );
      })
    ),
    React.createElement(
      "div",
      {
        style: {
          marginTop: 8,
          padding: "7px 10px",
          borderRadius: 8,
          background: "#f8fafc",
          border: `1px solid ${PALETTE.line}`,
          display: "flex",
          justifyContent: "space-between",
          alignItems: "center",
          fontSize: 11.5
        }
      },
      React.createElement(
        "span",
        { style: { display: "flex", alignItems: "center", gap: 7, fontWeight: 600, color: PALETTE.ink } },
        React.createElement("span", {
          style: {
            width: 14,
            height: 14,
            borderRadius: 4,
            background: compColor,
            border: `1px solid ${PALETTE.slate}55`,
            display: "inline-block"
          }
        }),
        "Center Pixel RGB"
      ),
      React.createElement(
        "span",
        { style: { fontFamily: "ui-monospace, monospace", color: PALETTE.sub } },
        `T_rem = ${centerPx.finalTransmittance.toFixed(2)}`
      )
    ),
    React.createElement(
      "div",
      { style: { marginTop: 6, display: "flex", gap: 6, alignItems: "center", justifyContent: "space-between" } },
      React.createElement(
        "span",
        { style: { fontSize: 10.5, color: PALETTE.sub } },
        `Selected: #${sim.selectedIndex + 1} ${sim.gaussians[sim.selectedIndex]?.label ?? "Blue"} (click any splat)`
      ),
      React.createElement(
        "button",
        {
          type: "button",
          className: "pe-ghost-btn",
          onClick: () => {
            sim.cloudOffset = [0, 0];
            sim.cloudVel = [0, 0];
            bump?.();
          }
        },
        "Reset Cloud"
      )
    )
  );
};

export const lab42GaussianSplatting: LabDefinition<Lab42Sim> = {
  slug: "gaussian-splatting-sim2",
  code: "4.2",
  pillarId: "pillar4",
  previewKind: "gaussian",
  title: "3D Gaussian Splatting & Simulation 2.0",
  shortTitle: "3DGS & Sim 2.0",
  subtitle: "Positive-definite Σ = R S Sᵀ Rᵀ splats, EWA projection, alpha compositing, and Newton contact coupling.",
  tags: ["ML Architecture", "Robotics", "2026 Frontier"],
  controlsSummary: "Click any of the 4 splats to select; drag Gaussian center, scale/angle tip, camera frustum, or gripper probe.",
  landmarkPapers: ["kerbl2023", "robot3dgs2026"],
  hasTransport: true,
  defaultParams: {
    mode: "ewa",
    scaleMajor: 0.75,
    rotationDeg: -28,
    opacity: 0.80,
    physicsCoupled: true
  },
  controls: [
    {
      kind: "segment",
      key: "mode",
      label: "Lab Mode",
      options: [
        { value: "ewa", label: "Splatting Math (EWA)" },
        { value: "sim2", label: "Ghost Town vs Newton" }
      ]
    },
    {
      kind: "slider",
      key: "scaleMajor",
      label: "Major Scale (s₁)",
      min: 0.20,
      max: 1.40,
      step: 0.05,
      unit: "m",
      visibleWhen: (p) => String(p.mode ?? "ewa") === "ewa"
    },
    {
      kind: "slider",
      key: "rotationDeg",
      label: "Orientation (θ)",
      min: -90,
      max: 90,
      step: 5,
      unit: "°",
      format: (v) => `${Math.round(v)}`,
      visibleWhen: (p) => String(p.mode ?? "ewa") === "ewa"
    },
    {
      kind: "slider",
      key: "opacity",
      label: "Opacity (α)",
      min: 0.15,
      max: 0.95,
      step: 0.05,
      visibleWhen: (p) => String(p.mode ?? "ewa") === "ewa"
    },
    {
      kind: "toggle",
      key: "physicsCoupled",
      label: "Physics Coupling",
      onLabel: "Robot-Aligned + Newton",
      offLabel: "Vanilla 3DGS",
      visibleWhen: (p) => String(p.mode ?? "ewa") === "sim2"
    }
  ],
  presets: [
    {
      id: "ewa-anisotropic",
      label: "Anisotropic EWA Splatting",
      description: "Inspect Σ = R S Sᵀ Rᵀ, EWA projection, and front-to-back transmittance decay.",
      params: { mode: "ewa", scaleMajor: 0.85, rotationDeg: -30, opacity: 0.85, physicsCoupled: true }
    },
    {
      id: "ghost-town",
      label: "Vanilla 3DGS Ghost Town",
      description: "Zero collision proxy: robot gripper clips right through photorealistic splats.",
      params: { mode: "sim2", scaleMajor: 0.70, rotationDeg: -20, opacity: 0.85, physicsCoupled: false }
    },
    {
      id: "newton-sim2",
      label: "Simulation 2.0 (3DGS + Newton)",
      description: "Coupled Newton rigid-body proxy pushes splat cloud synchronously on contact.",
      params: { mode: "sim2", scaleMajor: 0.70, rotationDeg: -20, opacity: 0.85, physicsCoupled: true }
    }
  ],
  introPages: [
    {
      id: "intro-0-overview",
      kicker: "Big Picture",
      title: "Overview: 3DGS & Sim 2.0",
      body: "Building a realistic 3D tabletop scene by hand with triangle meshes can take days, while neural ray marchers like vanilla NeRF struggle to hit interactive frame rates. In this lab, you will explore how **3D Gaussian Splatting** (`3DGS`) turns casual photos into `100+` FPS 3D scenes, how depth-sorted blending paints pixels, and why adding a physics proxy is essential before a robot can actually touch the reconstructed world.",
      callout: "Positive-definite Σ = R S Sᵀ Rᵀ splats, EWA projection, alpha compositing, and Newton contact coupling.",
      camera: { scale: 1.01 }
    },
    {
      id: "intro-1-scene-problem",
      kicker: "3D Scene Reconstruction",
      title: "Turning Casual Photos Into Fast Interactive 3D Worlds",
      body: "Look at the four colored ovals on screen right now in a top-down 2D slice measured in meters. Instead of rigid triangles, `3DGS` models a scene as millions of soft, fuzzy 3D clouds called **Gaussian splats**. Each oval is thickest at its center $\\boldsymbol{\\mu}$ and fades smoothly outward along its major and minor stretch axes (shown as crossed lines inside the selected Blue oval).\n\nWritten compactly, density at point $\\mathbf{x}$ is $G(\\mathbf{x}) = \\exp(-\\frac{1}{2}(\\mathbf{x} - \\boldsymbol{\\mu})^\\top \\Sigma^{-1} (\\mathbf{x} - \\boldsymbol{\\mu}))$, where $\\Sigma$ encodes the oval's shape and tilt. Gut-check the formula: right at the center ($\\mathbf{x} = \\boldsymbol{\\mu}$), density equals `1`; move far away and it fades smoothly toward `0`. Next, we see how `3DGS` keeps $\\Sigma$ mathematically valid during training.",
      callout: "Each Gaussian splat is a soft ellipsoid centered at its mean μ, thickest at its core and fading smoothly along its stretch axes.",
      presetPatch: {
        mode: "ewa",
        scaleMajor: 0.75,
        rotationDeg: -28,
        opacity: 0.80,
        physicsCoupled: true
      },
      visibleLayers: ["splats"],
      focusHandles: [],
      hudIndices: [0],
      autoPlay: false,
      camera: { scale: 1.12, nx: 0.50, ny: 0.48 }
    },
    {
      id: "intro-2-covariance",
      kicker: "Ellipsoid Geometry",
      title: "Keeping Every Splat Shape Valid With Σ = R S Sᵀ Rᵀ",
      body: "Slide 1 introduced soft colored ellipsoids centered at $\\boldsymbol{\\mu}$. Their length, width, and tilt live inside a symmetric **covariance matrix** $\\Sigma$. For a real 3D ellipsoid, thickness along every possible direction must stay strictly greater than zero, a property called **positive-definiteness** that ensures $\\det(\\Sigma) > 0$.\n\nTry the naive training approach first: let gradient descent nudge the raw numbers inside $\\Sigma$ directly to match camera photos. One bold gradient step can squash an axis to zero or flip variance negative, turning the ellipsoid inside out and crashing the renderer.\n\nHow do we close that mathematical trap permanently? Factor $\\Sigma$ into a pure rotation matrix $R$ and a diagonal table of strictly positive scales $S = \\operatorname{diag}(s_1, s_2, s_3)$ via $\\Sigma = R S S^\\top R^\\top$. Gut-check the determinant: $\\det(\\Sigma) = (s_1 s_2 s_3)^2$, which is a product of squared positive numbers and can never hit zero or turn negative. Unconstrained gradient descent can now stretch and rotate the splat on screen freely without ever breaking its shape. Next, we project these 3D ellipsoids onto camera pixels.",
      callout: "Factoring covariance into rotation R and positive scales S keeps det(Σ) strictly positive on every unconstrained gradient step.",
      presetPatch: {
        mode: "ewa",
        scaleMajor: 0.90,
        rotationDeg: -12,
        opacity: 0.75,
        physicsCoupled: true
      },
      visibleLayers: ["splats"],
      focusHandles: [],
      hudIndices: [0, 1],
      autoPlay: false,
      camera: { scale: 1.16, nx: 0.52, ny: 0.48 }
    },
    {
      id: "intro-3-ewa",
      kicker: "EWA Projection",
      title: "Flattening 3D Ellipsoids Onto Pixels With EWA Splatting",
      body: "Slide 2 kept every 3D ellipsoid valid in world coordinates. Now look at the blue camera viewing cone on the left and the 32-pixel scanline strip along the bottom. Traditional neural radiance fields render pixels slowly by stepping along every ray and querying a neural network dozens of times per pixel.\n\n`3DGS` avoids that heavy loop by flattening each 3D ellipsoid directly onto the image plane in two clean steps. First, a rigid camera transform $W$ rotates world covariance $\\Sigma$ into the camera's viewing frame (just like the rigid $SE(3)$ frames in [Lab 4.1](#lab=se3-vio-drift)). Second, a local linear slope matrix $J$, called the **perspective Jacobian**, approximates how a pinhole lens foreshortens objects at depth $z$.\n\nCombining both gives a 2D screen ellipse $\\Sigma' = J W \\Sigma W^\\top J^\\top$, a fast analytical recipe called **Elliptical Weighted Average**, or `EWA` splatting. Because it needs no ray marching, GPUs can stamp millions of splats onto pixels in milliseconds. Next, we see how overlapping splats blend their colors in depth order.",
      callout: "Camera transform W aligns splats with the lens, and perspective Jacobian J flattens them into 2D ellipses on the bottom pixel strip.",
      manimVideo: {
        src: "manim/lab42_ewa_gaussian_splatting_3d.mp4",
        caption: "EWA splatting maps positive-definite 3D ellipsoids Σ = R S Sᵀ Rᵀ through camera transform W and perspective Jacobian J directly onto depth-sorted 2D image-plane ellipses Σ′ = J W Σ Wᵀ Jᵀ."
      },
      presetPatch: {
        mode: "ewa",
        scaleMajor: 0.85,
        rotationDeg: -30,
        opacity: 0.70,
        physicsCoupled: true
      },
      visibleLayers: ["splats", "scanline"],
      focusHandles: [],
      hudIndices: [1, 2],
      autoPlay: false,
      camera: { scale: 1.12, nx: 0.52, ny: 0.56 }
    },
    {
      id: "intro-4-alpha-transmittance",
      kicker: "Alpha Compositing",
      title: "Stacked Tinted Glass: Depth Sorting and Transmittance T(u)",
      body: "Slide 3 flattened each 3D ellipsoid onto the 32-pixel scanline. Picture overlapping splats as stacked panes of tinted glass, numbered `#1` closest to the camera through `#4` farthest. Because closer glass blocks light before it reaches deeper panes, `3DGS` sorts all splats front-to-back per camera view with a parallel **GPU radix sort**.\n\nFollow one ray of light as it passes through the stack. At splat $i$, effective opacity $\\alpha'_i$ (its peak opacity $\\alpha$ dimmed by distance from the splat center) absorbs part of the remaining light and lets only fraction $(1 - \\alpha'_i)$ continue deeper. The surviving light reaching splat $i$ is its **transmittance**, $T_i = \\prod_{j < i}(1 - \\alpha'_j)$, and the final pixel color blends $C = \\sum_i c_i \\alpha'_i T_i$.\n\nGut-check the two limits: if the first pane is clear ($\\alpha'_1 = 0$), `100%` of light passes through ($T_2 = 1$); if it is solid ($\\alpha'_1 = 1$), $T_2$ drops to `0` and hides everything behind it. Watch the dark curve $T(u)$ beneath the scanline plunge wherever the foreground Blue splat turns dense. Next, we see what breaks when a robot tries to touch this photorealistic scene.",
      callout: "Watch the dark transmittance curve T(u) plunge behind opaque foreground splats, dimming every deeper layer along that ray.",
      presetPatch: {
        mode: "ewa",
        scaleMajor: 0.90,
        rotationDeg: -35,
        opacity: 0.85,
        physicsCoupled: true
      },
      visibleLayers: ["splats", "scanline"],
      focusHandles: [],
      hudIndices: [1, 2],
      autoPlay: false,
      camera: { scale: 1.16, nx: 0.54, ny: 0.60 }
    },
    {
      id: "intro-5-ghost-town",
      kicker: "Appearance vs Physics",
      title: "Why Photorealistic 3DGS Still Behaves Like a Ghost Town",
      body: "Slides 1 through 4 built a fast, photorealistic 3D renderer from casual photos. Moving from passive viewing to embodied robotics, however, exposes a harsh gap: appearance is not physics. Standard `3DGS` trains purely on **photometric loss**, combining pixel brightness error ($L_1$) with local patch texture mismatch ($\\text{D-SSIM}$, structural dissimilarity) against training photos.\n\nBecause pixel matching never rewards solidity, the reconstructed cloud stores zero mass, zero friction, and no impenetrable surface boundary. Look at the gray circular **Gripper** beside the dashed red outline on screen right now: with physics coupling off, contact force stays locked at `0 N`.\n\nA robot hand reaching for a coffee mug inside vanilla `3DGS` slices straight through the crisp-looking splats like a weightless hologram. Robotics researchers call this representation artifact **the Ghost Town problem**. Next, we see how Simulation 2.0 turns visual captures into solid, touchable worlds.",
      callout: "Photometric training captures color and shine without mass or collision geometry, so vanilla 3DGS offers 0 N resistance to a robot gripper.",
      presetPatch: {
        mode: "sim2",
        scaleMajor: 0.70,
        rotationDeg: -20,
        opacity: 0.85,
        physicsCoupled: false
      },
      visibleLayers: ["splats", "physics"],
      focusHandles: [],
      hudIndices: [3, 0],
      autoPlay: false,
      camera: { scale: 1.12, nx: 0.52, ny: 0.48 }
    },
    {
      id: "intro-6-sim2",
      kicker: "Simulation 2.0",
      title: "Binding Splats to Newton Contact Forces in Lockstep",
      body: "Slide 5 showed why pure visual reconstructions behave like weightless holograms when robots touch them. **Simulation 2.0** bridges this real-to-sim gap by pairing photorealistic `3DGS` rendering with a differentiable physics engine such as **Newton** or NVIDIA Warp. On screen right now, the solid green circle wrapping the four colored splats is a **rigid collision proxy** stepped forward by a damped **Velocity-Verlet** integrator.\n\nWhenever the gray robot gripper presses against that green boundary, the physics engine computes a real repulsive normal force in Newtons and updates the object's rigid pose $(R_t, \\mathbf{t}_t)$. Crucially, every bound Gaussian moves in exact lockstep via $\\boldsymbol{\\mu}_t = R_t \\boldsymbol{\\mu}_0 + \\mathbf{t}_t$ and $\\Sigma_t = R_t \\Sigma_0 R_t^\\top$.\n\nThat synchronous link guarantees the camera view and the collision geometry never drift apart during contact-rich manipulation. Now you will test every piece of this pipeline hands-on.",
      callout: "Coupling the splat cloud to a Newton rigid-body proxy keeps physical contact impulses and rendered camera pixels synchronized.",
      presetPatch: {
        mode: "sim2",
        scaleMajor: 0.70,
        rotationDeg: -20,
        opacity: 0.85,
        physicsCoupled: true
      },
      visibleLayers: ["splats", "physics"],
      focusHandles: [],
      hudIndices: [3, 0],
      autoPlay: true,
      camera: { scale: 1.12, nx: 0.52, ny: 0.48 }
    }
  ],
  steps: [
    {
      id: "cov-factorization",
      title: "Positive-Definite Covariance Σ = R S Sᵀ Rᵀ",
      body: "We start with the covariance factorization from Slide 2: keeping every 3D Gaussian valid during unconstrained optimization. At baseline, the selected Blue splat sits at a moderate aspect ratio ($s_1 = 0.65\\text{ m}$, $s_2 = 0.28\\text{ m}$, $\\theta = -28^\\circ$) with $\\det(\\Sigma) > 0$.\n\nA student inspects the narrow ellipse and conjectures that deforming a splat into an extreme needle-like aspect ratio or tilting its orientation $\\theta$ can drive $\\det(\\Sigma)$ to zero or flip it negative. Click any splat and test both parts of that conjecture by pushing it into a strongly anisotropic regime while varying orientation $\\theta$, watching how $\\det(\\Sigma)$ actually responds.",
      tryPrompt:
        "Test the student's conjecture on a splat by deforming it into a strongly anisotropic needle-like ellipsoid and varying its orientation $\\theta$ while auditing $\\det(\\Sigma)$.",
      presetPatch: {
        mode: "ewa",
        scaleMajor: 0.65,
        rotationDeg: -28,
        opacity: 0.8,
        physicsCoupled: true
      },
      visibleControls: ["scaleMajor", "rotationDeg"],
      visibleLayers: ["splats"],
      focusHandles: ["gaussianTip", "gaussianCenter"],
      hudIndices: [0, 3],
      usesClock: false,
      autoPlay: false,
      resetSimOnEnter: true,
      camera: { scale: 1.16, nx: 0.54, ny: 0.48 },
      goal: {
        prompt: "Reach a strongly anisotropic, needle-like splat shape and test whether extreme stretching or rotation can make det(Σ) vanish or turn negative.",
        hint: "In $\\det(\\Sigma) = \\det(R S S^\\top R^\\top) = (\\det R)^2 (s_1 s_2)^2$, how does changing orientation angle $\\theta$ versus major-axis scale $s_1$ affect the sign and value of the determinant?",
        check: (sim, params) => Math.max(Number(params.scaleMajor ?? 0.65), sim.scaleMajor) >= 1.15,
        progressText: (sim, params) => {
          const s1 = Math.max(Number(params.scaleMajor ?? 0.65), sim.scaleMajor);
          const cov = buildCovariance2D(s1, 0.28, (sim.rotationDeg * Math.PI) / 180);
          return `s₁ = ${s1.toFixed(2)} m · det(Σ) = ${mat2Determinant(cov).toFixed(4)} > 0 · ${s1 >= 1.15 ? "Strongly stretched" : "Stretch further"}`;
        },
        insight:
          "Factoring Σ via orthogonal rotation R and positive scales S guarantees strictly positive-definite ellipsoids at every optimization step."
      },
      takeaway:
        "Factoring Σ = R S Sᵀ Rᵀ keeps every Gaussian splat strictly positive-definite during unconstrained gradient descent.",
      whyExplanation:
        "You just refuted both parts of the student's conjecture. Rotating $R$ leaves $\\det(\\Sigma)$ identically unchanged because $\\det(R) = 1$, while strictly positive scales yield $\\det(\\Sigma) = (s_1 s_2)^2 > 0$, which actually grows as $s_1^2$ and can never turn negative. The honest tradeoff is conditioning: extreme needle-like aspect ratios raise $\\kappa(\\Sigma) = (s_1 / s_2)^2$ and risk edge-on aliasing, which is why `3DGS` periodically splits oversized splats during densification.",
      formalization: {
        label: "Factorized 3DGS Covariance",
        formula:
          "\\Sigma = R\\,S\\,S^\\top R^\\top, \\qquad S = \\operatorname{diag}(s_1, s_2, s_3), \\; s_i > 0",
        note: "Because rotation $R \\in SO(3)$ is orthogonal and scales $s_i > 0$ (parameterized via $\\exp$), $\\det(\\Sigma) = (s_1 s_2 s_3)^2 > 0$ unconditionally.",
        citations: ["kerbl2023"]
      }
    },
    {
      id: "ewa-alpha-scanline",
      title: "EWA Projection & Front-to-Back Transmittance",
      bridgePages: [
        {
          id: "bridge-cov-to-ewa",
          kicker: "Concept Bridge",
          title: "Projecting 3D Ellipsoids Onto Ordered 2D Pixels",
          body: "Step 1 guaranteed that every 3D ellipsoid stays valid in world coordinates. Now we connect that 3D geometry to the bottom 32-pixel camera scanline. Using **Elliptical Weighted Average** (`EWA`) splatting, the renderer rotates $\\Sigma$ into camera space via $W$ and applies the local perspective slope $J$ to form a 2D screen ellipse $\\Sigma' = J W \\Sigma W^\\top J^\\top$.\n\nOnce splats sit on the image plane, overlapping colors must blend in exact depth order (`#1` closest to `#4` farthest). Each closer splat absorbs fraction $\\alpha'_i$ of incoming light **transmittance** $T_i$, adding color weight $w_i = \\alpha'_i T_i$ and passing only $(1 - \\alpha'_i)$ deeper. Next, you will test a common misconception about overlapping color blending on the live scanline.",
          callout: "Watch remaining transmittance T(u) drop toward zero behind an opaque foreground splat, dimming everything parked behind it.",
          presetPatch: { mode: "ewa", scaleMajor: 0.75, rotationDeg: -28, opacity: 0.65, physicsCoupled: true },
          visibleLayers: ["splats", "scanline"],
          focusHandles: [],
          hudIndices: [1, 2],
          autoPlay: false,
          camera: { scale: 1.10, nx: 0.50, ny: 0.55 }
        }
      ],
      body: "On screen right now, the closest `#1 Blue` splat starts fairly translucent ($\\alpha = 0.45$), so a large share of light passes through it to reveal the deeper Orange, Green, and Purple splats along the bottom 32-pixel scanline while dark transmittance $T(u)$ stays well above zero.\n\nA teammate claims that even when a foreground splat becomes nearly opaque, deeper splats directly behind it still contribute a large share of the center pixel's RGB color because compositing averages all overlapping splats along a ray. Falsify that equal-averaging claim by driving `#1 Blue` into a strong foreground-occlusion regime along the center ray, then answer the Concept Check.",
      tryPrompt:
        "Falsify the equal-averaging claim by finding a foreground optical regime for `#1 Blue` that strongly occludes deeper splats along the center ray (you may also drag the **Camera** handle), then answer the Concept Check.",
      presetPatch: {
        mode: "ewa",
        scaleMajor: 0.75,
        rotationDeg: -28,
        opacity: 0.45,
        physicsCoupled: true
      },
      visibleControls: ["opacity", "scaleMajor"],
      visibleLayers: ["splats", "scanline"],
      focusHandles: ["camera", "gaussianCenter"],
      hudIndices: [1, 2, 0],
      usesClock: false,
      autoPlay: false,
      resetSimOnEnter: true,
      camera: { scale: 1.10, nx: 0.50, ny: 0.55 },
      goal: {
        prompt: "Falsify equal-averaging by reaching a strong foreground occlusion regime where #1 Blue blocks nearly all deeper light.",
        hint: "In front-to-back compositing $T_i = \\prod_{j < i}(1 - \\alpha'_j)$, what happens to surviving light reaching splats `#2` through `#4` as foreground opacity $\\alpha'_1$ approaches `1`?",
        check: (sim, params) => Math.max(Number(params.opacity ?? 0.45), sim.opacity) >= 0.9,
        progressText: (sim, params) => {
          const a = Math.max(Number(params.opacity ?? 0.45), sim.opacity);
          return `Foreground α = ${a.toFixed(2)} · ${a >= 0.9 ? "Strong occlusion achieved" : "Explore stronger foreground occlusion"}`;
        },
        insight:
          "High foreground opacity α'₁ shrinks remaining transmittance T_i = ∏(1 − α'ⱼ) toward zero, preventing background splats from coloring the pixel."
      },
      microCheck: {
        question:
          "Suppose a GPU skips front-to-back radix sorting and composites splat `#4 Purple` (far) before `#1 Blue` (near) along the same ray. Why does the rendered pixel turn the wrong color?",
        options: [
          "Because skipping the sort makes projected covariance matrices $\\Sigma'$ asymmetric and negative-definite.",
          "Because alpha compositing is non-commutative: whichever splat is blended first attenuates transmittance $T_i$ for every splat blended after it.",
          "Because the perspective Jacobian $J$ changes sign whenever RGB colors are blended out of order.",
          "Because unsorted blending changes only runtime speed while producing the exact same weighted average RGB color."
        ],
        correctIndex: 1,
        hint: "In $w_i = \\alpha'_i \\prod_{j < i}(1 - \\alpha'_j)$, does swapping the index order of a near splat and a far splat keep each splat's multiplicative transmittance $T_i$ unchanged?",
        explanation:
          "In front-to-back compositing, splat $i$ receives only the surviving light $T_i = \\prod_{j < i}(1 - \\alpha'_j)$ left by earlier splats. Swapping depth order lets a distant splat absorb light before a closer opaque splat ever sees the ray, painting background objects on top of foreground ones."
      },
      takeaway:
        "EWA projection maps 3D ellipsoids onto image space, where depth-sorted front-to-back compositing attenuates deeper transmittance.",
      whyExplanation:
        "You just refuted equal-averaging inside a differentiable Gaussian rasterizer. Pushing foreground opacity near `1.0` drives $(1 - \\alpha'_1)$ near zero, starving deeper splats of transmittance $T_i$. GPU tile kernels exploit this by exiting early once $T < 10^{-4}$, unlocking `100+` FPS rendering. The tradeoff is strict view-dependent sorting: rotating the camera can swap splat depth order and trigger brief popping artifacts.",
      formalization: {
        label: "EWA Projection & Alpha Compositing",
        formula:
          "\\Sigma' = J W \\Sigma W^\\top J^\\top, \\qquad C = \\sum_i c_i \\alpha'_i \\prod_{j < i}(1 - \\alpha'_j)",
        note: "Local perspective Jacobian $J$ maps camera-space covariance $W \\Sigma W^\\top$ onto screen space before tile-sorted front-to-back blending.",
        citations: ["kerbl2023"]
      }
    },
    {
      id: "ghost-town",
      title: "The Ghost Town Problem in Vanilla 3DGS",
      bridgePages: [
        {
          id: "bridge-render-to-ghost",
          kicker: "Concept Bridge",
          title: "Why Photorealistic Scenes Still Feel Like Weightless Holograms",
          body: "Steps 1 and 2 showed how `3DGS` turns calibrated photos into fast, clean images using positive-definite ellipsoids and sorted `EWA` blending. Now we switch from passive visual rendering to active robotic interaction. When a robot arm reaches toward a reconstructed scene, looking right from every camera angle is no longer enough: the object must actually resist being pushed.\n\nStandard `3DGS` minimizes **photometric loss** ($L_1$ pixel color error plus $\\text{D-SSIM}$ local texture error) and nothing else. Because images alone do not create rigid boundaries, mass, or contact normals, vanilla splats behave like visual holograms. Next, you will probe an uncoupled `3DGS` object directly before testing solid Newton physics coupling in Step 4.",
          callout: "Test the uncoupled Ghost Town pass-through first, then bind the cloud to a solid Newton collision proxy in Step 4.",
          presetPatch: { mode: "sim2", scaleMajor: 0.7, rotationDeg: -20, opacity: 0.85, physicsCoupled: false },
          visibleLayers: ["splats", "physics"],
          focusHandles: [],
          hudIndices: [3, 0],
          autoPlay: false,
          camera: { scale: 1.12, nx: 0.52, ny: 0.48 }
        }
      ],
      body: "On screen right now, the scene runs in vanilla `3DGS` mode (marked by the dashed red outline around the four colored splats), trained purely with photometric loss ($L_1 + \\text{D-SSIM}$) at high opacity ($\\alpha = 0.85$).\n\nA robotics intern argues that because the multi-view splats look crisp and nearly opaque from every angle, a robot gripper pressing into the cluster should automatically experience repulsive contact resistance. Test that assumption directly by bringing the gray **Gripper** into the splat cluster and auditing the measured contact force.",
      tryPrompt:
        "Test the intern's solidity assumption in vanilla `3DGS` mode by moving the gray **Gripper** into the splat cluster and auditing the resulting contact force.",
      presetPatch: {
        mode: "sim2",
        scaleMajor: 0.7,
        rotationDeg: -20,
        opacity: 0.85,
        physicsCoupled: false
      },
      visibleControls: ["mode", "physicsCoupled"],
      visibleLayers: ["splats", "physics"],
      focusHandles: ["probe"],
      hudIndices: [3, 0],
      usesClock: true,
      autoPlay: true,
      resetSimOnEnter: true,
      camera: { scale: 1.14, nx: 0.52, ny: 0.48 },
      goal: {
        prompt: "Probe physical intrusion on the uncoupled vanilla 3DGS cluster with the Gripper to measure its contact response.",
        hint: "When physics coupling is off, what contact force appears once the gray **Gripper** overlaps the dashed red splat boundary?",
        check: (sim, params) =>
          String(params.mode ?? "sim2") === "sim2" &&
          !Boolean(params.physicsCoupled) &&
          sim.lastContact.inContact,
        progressText: (sim) =>
          sim.lastContact.inContact
            ? "Clipping inside cloud · F = 0 N (Ghost Town confirmed)"
            : "Move Gripper inside the dashed red splat boundary",
        insight:
          "Pure photometric loss fits pixel appearance without encoding inside-outside surface geometry, mass, or contact normal forces."
      },
      takeaway:
        "Vanilla 3DGS captures behave like visual ghost towns because photometric loss encodes appearance without collision physics.",
      whyExplanation:
        "You just refuted the intern's assumption and exposed the Ghost Town representation artifact. Minimizing $L_1$ and $\\text{D-SSIM}$ aligns colors and silhouettes across training photos, yet never supervises impenetrability, inertia, or friction, so contact force stays identically `0 N`. Any manipulation policy trained inside an uncoupled radiance field would learn impossible ghost grasps that immediately collide or slip on real hardware.",
      formalization: {
        label: "Photometric-Only Radiance Field",
        formula:
          "\\mathcal{L}_{\\text{3DGS}} = (1 - \\lambda)\\mathcal{L}_1 + \\lambda\\mathcal{L}_{\\text{D-SSIM}}, \\qquad \\mathbf{F}_{\\text{contact}} = \\mathbf{0}",
        note: "Without rigid or continuum collision proxies, simulated robot end-effectors receive zero normal impulse when overlapping splats.",
        citations: ["kerbl2023", "robot3dgs2026"]
      }
    },
    {
      id: "sim2-newton",
      title: "Simulation 2.0: Velocity-Verlet + Newton Coupling",
      body: "Step 3 exposed zero-force pass-through in vanilla `3DGS`. Now the 32-pixel camera scanline returns beneath the workspace so you can test closed-loop visual-physical consistency, while the object starts uncoupled again (dashed red ring).\n\nA simulator architect claims that simply attaching a collision proxy to the physics engine is enough only if every bound Gaussian's center and covariance move in exact lockstep with the proxy's rigid pose $(R_t, \\mathbf{t}_t)$. Establish a physically coupled contact regime and push the cluster with the **Gripper** to verify whether normal forces, proxy motion, and the rendered 32-pixel scanline respond synchronously. Next in [Lab 4.3](#lab=world-models-jepa-mpc) and [Lab 4.6](#lab=scene-reps-tsdf-nerf-4dgs), you will compare explicit 3D scenes against learned latent world models and 4D dynamic splats.",
      tryPrompt:
        "Establish a physically coupled contact regime and displace the splat cluster with the **Gripper** so both collision geometry and the bottom camera scanline respond in lockstep.",
      presetPatch: {
        mode: "sim2",
        scaleMajor: 0.7,
        rotationDeg: -20,
        opacity: 0.85,
        physicsCoupled: false
      },
      visibleControls: ["physicsCoupled", "mode"],
      visibleLayers: ["splats", "physics", "scanline"],
      focusHandles: ["probe", "camera"],
      hudIndices: [3, 2, 1, 0],
      usesClock: true,
      autoPlay: true,
      resetSimOnEnter: true,
      camera: { scale: 1.06, nx: 0.50, ny: 0.52 },
      goal: {
        prompt: "Achieve nonzero contact force and physical displacement of the coupled Gaussian cluster with the Gripper.",
        hint: "What must couple the visual splat cloud to the Velocity-Verlet collision proxy before pushing with the **Gripper** produces nonzero force $F$ and moves both splats and scanline?",
        check: (sim, params) =>
          String(params.mode ?? "sim2") === "sim2" &&
          Boolean(params.physicsCoupled) &&
          (sim.lastContact.inContact || Math.hypot(sim.cloudOffset[0], sim.cloudOffset[1]) > 0.12),
        progressText: (sim, params) => {
          const coupled = Boolean(params.physicsCoupled);
          const disp = Math.hypot(sim.cloudOffset[0], sim.cloudOffset[1]);
          return `Coupling: ${coupled ? "Newton" : "Ghost"} · F = ${sim.lastContact.contactForceN.toFixed(0)} N · Δx = ${disp.toFixed(2)} m`;
        },
        insight:
          "Rigid-body contact impulses push the collision proxy and transform every bound Gaussian mean and covariance together."
      },
      takeaway:
        "Simulation 2.0 binds Gaussian splats to Newton/Warp collision proxies so physical contact drives rendered pixels synchronously.",
      whyExplanation:
        "You just closed the real-to-sim-to-real manipulation loop. Binding the splat cluster to a Velocity-Verlet collision proxy enabled nonzero normal contact impulses, while transforming every splat via $\\boldsymbol{\\mu}_t = R_t \\boldsymbol{\\mu}_0 + \\mathbf{t}_t$ and $\\Sigma_t = R_t \\Sigma_0 R_t^\\top$ kept the 32-pixel scanline synchronized with the displaced solid body. The tradeoff is modeling scope: rigid proxies run cheaply for cups and tools, whereas deformable cloth or gels require continuum deformation gradients $F_t$.",
      formalization: {
        label: "Robot-Aligned 3DGS Rigid Coupling",
        formula:
          "\\boldsymbol{\\mu}_t = R_t\\boldsymbol{\\mu}_0 + \\mathbf{t}_t, \\qquad \\Sigma_t = R_t\\Sigma_0 R_t^\\top",
        note: "Damped Velocity-Verlet contact impulses advance rigid pose $(R_t, \\mathbf{t}_t)$ so visual splats and collision geometry stay synchronized.",
        citations: ["robot3dgs2026"]
      }
    }
  ],
  masteryQuiz: [
    {
      id: "lab42-q1",
      kicker: "Concept Check",
      title: "Guaranteeing Valid Gaussian Covariances",
      question:
        "During 3D Gaussian Splatting training, an engineer proposes optimizing all 9 raw entries of each covariance matrix $\\Sigma$ directly with Adam instead of factoring $\\Sigma = R S S^\\top R^\\top$. What geometric failure does the factorization prevent?",
      options: [
        "Direct updates can only represent isotropic spheres and cannot model stretched ellipsoids.",
        "Unconstrained gradient steps on raw entries can break symmetry or positive-definiteness ($\\det(\\Sigma) \\le 0$), whereas orthogonal $R$ and positive scales $s_i > 0$ enforce $\\det(\\Sigma) > 0$ automatically.",
        "The factorization eliminates the need for depth sorting across overlapping splats on screen.",
        "Direct updates prevent computing analytic gradients of the Gaussian exponential density."
      ],
      correctIndex: 1,
      hint: "What happens to $\\det(\\Sigma) = \\det(R S S^\\top R^\\top)$ when $R$ is orthogonal and $s_i = \\exp(\\tilde{s}_i) > 0$ versus when Adam subtracts an arbitrary step from raw matrix entries?",
      explanation:
        "An unconstrained gradient step on raw matrix entries can push an eigenvalue zero or negative, producing an invalid non-invertible or inverted covariance. Because $\\det(R) = 1$ and $s_i > 0$, factoring $\\Sigma = R S S^\\top R^\\top$ guarantees symmetry and $\\det(\\Sigma) = (s_1 s_2 s_3)^2 > 0$ on every step without costly PSD projection.",
      presetPatch: { mode: "ewa", scaleMajor: 0.9, rotationDeg: -22, opacity: 0.8, physicsCoupled: true },
      visibleLayers: ["splats"],
      camera: { scale: 1.14, nx: 0.52, ny: 0.48 }
    },
    {
      id: "lab42-q2",
      kicker: "Concept Check",
      title: "Front-to-Back Transmittance Attenuation",
      question:
        "Two aligned Gaussian splats lie along one camera pixel ray with effective opacities $\\alpha'_1 = 0.80$ (closer) and $\\alpha'_2 = 0.50$ (farther). How much surviving light transmittance $T_2$ reaches the second splat, and what final color weight $w_2$ does it contribute?",
      options: [
        "$T_2 = 0.80$ and $w_2 = 0.40$, because transmittance equals the closer splat's opacity.",
        "$T_2 = 0.50$ and $w_2 = 0.25$, independent of closer splats along the ray.",
        "$T_2 = 0.20$ and $w_2 = 0.10$, because the closer splat blocks `80%` of light via $(1 - 0.80)$ before the second splat absorbs half of what remains.",
        "$T_2 = 1.00$ and $w_2 = 0.50$, because splats sum colors additively without attenuating deeper layers."
      ],
      correctIndex: 2,
      hint: "After the closer splat absorbs fraction $\\alpha'_1 = 0.80$, what fraction $T_2 = 1 - \\alpha'_1$ survives to multiply $\\alpha'_2$ in $w_2 = \\alpha'_2 T_2$?",
      explanation:
        "The closer splat absorbs `80%` of incoming light, leaving only $T_2 = 1 - 0.80 = 0.20$ for the deeper splat. That deeper splat then contributes weight $w_2 = \\alpha'_2 T_2 = 0.50 \\times 0.20 = 0.10$ to the final pixel color.",
      presetPatch: { mode: "ewa", scaleMajor: 0.75, rotationDeg: -28, opacity: 0.8, physicsCoupled: true },
      visibleLayers: ["splats", "scanline"],
      camera: { scale: 1.1, nx: 0.5, ny: 0.55 }
    },
    {
      id: "lab42-q3",
      kicker: "Concept Check",
      title: "Why Vanilla 3DGS Is a Ghost Town",
      question:
        "A tabletop scan trained with vanilla `3DGS` achieves near-perfect PSNR on held-out camera frames and has high splat opacity ($\\alpha \\approx 0.9$), yet a simulated gripper slices through a mug with `0 N` force. Why does high opacity fail to make the mug solid?",
      options: [
        "Because EWA splatting forces every splat's mass to zero whenever opacity stays strictly below `1.0`.",
        "Because Velocity-Verlet integration ignores collision proxies whenever RGB spherical harmonics are attached.",
        "Because high photometric accuracy automatically produces a watertight signed-distance surface, so the gripper must have zero velocity.",
        "Because photometric loss ($L_1 + \\text{D-SSIM}$) fits optical radiance alone and encodes no mass, solid inside-outside collision boundary, or contact physics."
      ],
      correctIndex: 3,
      hint: "Which physical quantities appear inside the vanilla `3DGS` objective $(1 - \\lambda)\\mathcal{L}_1 + \\lambda\\mathcal{L}_{\\text{D-SSIM}}$, and which ones are absent?",
      explanation:
        "Opacity $\\alpha$ is strictly an optical light-attenuation parameter fitted to match RGB camera pixels. Without extracting and binding a rigid or continuum collision proxy inside a physics solver, contact normal forces are identically zero regardless of how crisp the rendering looks.",
      presetPatch: { mode: "sim2", scaleMajor: 0.7, rotationDeg: -20, opacity: 0.85, physicsCoupled: false },
      visibleLayers: ["splats", "physics"],
      camera: { scale: 1.12, nx: 0.52, ny: 0.48 }
    },
    {
      id: "lab42-q4",
      kicker: "Concept Check",
      title: "Transforming Coupled Splats During Rigid Motion",
      question:
        "Inside Simulation 2.0, a robot push rotates and slides an object's rigid collision proxy by $(R_t, \\mathbf{t}_t)$. If a developer updates only each splat's center $\\boldsymbol{\\mu}_t = R_t \\boldsymbol{\\mu}_0 + \\mathbf{t}_t$ and forgets to update $\\Sigma_t$, what visual artifact appears?",
      options: [
        "Elongated splats stay frozen at their old world tilt angles instead of spinning with the object, tearing anisotropic surfaces because covariance must also transform as $\\Sigma_t = R_t \\Sigma_0 R_t^\\top$.",
        "All splats collapse to zero volume because translating $\\boldsymbol{\\mu}_t$ drives $\\det(\\Sigma_0) \\le 0$.",
        "Front-to-back transmittance $T_i$ turns negative as soon as the object translates across pixel columns.",
        "Nothing looks wrong, because ellipsoids with $\\det(\\Sigma) > 0$ are rotationally symmetric."
      ],
      correctIndex: 0,
      hint: "If a rectangular mug handle is painted with elongated ellipsoids and the mug rotates by `90°`, what happens if splat centers move to the new handle while their covariance axes stay fixed in world coordinates?",
      explanation:
        "Anisotropic splats carry directional stretch aligned with object surfaces. Updating means without rotating covariances via $\\Sigma_t = R_t \\Sigma_0 R_t^\\top$ leaves every stretched ellipsoid pointing in its original world direction, tearing the visual surface apart as the solid body rotates.",
      presetPatch: { mode: "sim2", scaleMajor: 0.7, rotationDeg: -20, opacity: 0.85, physicsCoupled: true },
      visibleLayers: ["splats", "physics", "scanline"],
      camera: { scale: 1.08, nx: 0.5, ny: 0.52 }
    },
    {
      id: "lab42-q5",
      kicker: "Concept Check",
      title: "Role of the EWA Perspective Jacobian J",
      question:
        "In the EWA screen-space covariance projection $\\Sigma' = J W \\Sigma W^\\top J^\\top$, what distinct geometric job does the matrix $J$ perform after camera transform $W$, and what approximation does it introduce?",
      options: [
        "It adds the $+0.3\\,I_2$ anti-aliasing pixel filter so sub-pixel splats never shimmer.",
        "It locally linearizes perspective pinhole projection $(f_x x/z, f_y y/z)$ around the splat center to flatten the 3D ellipsoid into a 2D screen ellipse, introducing mild affine distortion at extreme wide-angle fringes.",
        "It performs the rigid $SE(3)$ world-to-camera rotation and translation before ray marching.",
        "It sorts overlapping splats front-to-back across `16x16` GPU tiles."
      ],
      correctIndex: 1,
      hint: "How does the rigid frame change $W$ differ from nonlinear pinhole division by depth $z$, and why is a first-order Taylor matrix $J$ only exact locally around the splat center?",
      explanation:
        "Transform $W$ rotates each 3D ellipsoid into camera axes without distorting its 3D shape. The first-order affine Jacobian $J$ then approximates nonlinear perspective division $(x/z, y/z)$ around the splat center so the footprint stays a fast 2D Gaussian ellipse, trading exact wide-angle curvature for millisecond rasterization.",
      presetPatch: { mode: "ewa", scaleMajor: 0.85, rotationDeg: -30, opacity: 0.85, physicsCoupled: true },
      visibleLayers: ["splats", "scanline"],
      camera: { scale: 1.12, nx: 0.5, ny: 0.54 }
    }
  ],
  diveDeeper: [
    {
      id: "dd-intro-1-scene-problem",
      slideIds: ["intro-0-overview", "intro-1-scene-problem"],
      title: "Explicit 3D Gaussian Primitives, Spherical Harmonics, and Memory Tradeoffs",
      category: "architecture",
      markdown: "Vanilla NeRF encodes a scene implicitly inside MLP weights, forcing rendering to evaluate dozens of dense forward passes per ray. **3D Gaussian Splatting** replaces that MLP with millions of explicit 3D anisotropic Gaussians carrying position $\\boldsymbol{\\mu}$, covariance $\\Sigma$, opacity $\\alpha$, and degree-3 spherical harmonics (`16` coefficients per RGB channel, `48` floats per splat) for view-dependent specular highlights. Rasterizing directly onto GPU tiles boosts speed from `<1` FPS to `100+` FPS at `1080p`, trading NeRF's compact megabyte weights for hundreds of megabytes of explicit splat buffers [@kerbl2023; @mildenhall2020nerf].",
      formula: "G(\\mathbf{x}) = \\exp\\!\\left(-\\frac{1}{2}(\\mathbf{x} - \\boldsymbol{\\mu})^\\top \\Sigma^{-1}(\\mathbf{x} - \\boldsymbol{\\mu})\\right)",
      citations: ["kerbl2023", "mildenhall2020nerf"]
    },
    {
      id: "dd-intro-2-covariance",
      slideId: "intro-2-covariance",
      title: "Quaternion-Scale Parameterization of Positive-Definite Covariances",
      category: "theory",
      markdown: "In `3DGS`, each splat stores an unnormalized 4D quaternion $\\mathbf{q}$ (normalized to unit length and converted to rotation matrix $R(\\mathbf{q}) \\in SO(3)$) plus log-scales $\\tilde{\\mathbf{s}} \\in \\mathbb{R}^3$ mapped via $s_i = \\exp(\\tilde{s}_i) > 0$. Constructing $\\Sigma = R S S^\\top R^\\top$ ensures every eigenvalue equals $s_i^2 > 0$, making $\\Sigma$ strictly symmetric positive-definite for all $\\mathbf{q}, \\tilde{\\mathbf{s}}$ without projecting onto the PSD cone after gradient updates [@kerbl2023].",
      formula: "\\Sigma = R(\\mathbf{q})\\,\\operatorname{diag}(e^{2\\tilde{s}_1}, e^{2\\tilde{s}_2}, e^{2\\tilde{s}_3})\\,R(\\mathbf{q})^\\top \\succ 0",
      citations: ["kerbl2023"]
    },
    {
      id: "dd-intro-3-ewa",
      slideId: "intro-3-ewa",
      title: "First-Order Affine Jacobian in EWA Splatting",
      category: "theory",
      markdown: "Exact perspective projection maps a 3D Gaussian onto a non-Gaussian curved footprint on the image plane. Zwicker's **Elliptical Weighted Average (EWA)** approximation takes the first-order Taylor Jacobian $J$ of pinhole projection $(f_x x/z, f_y y/z)$ evaluated at the splat center $\\mathbf{t} = (t_x, t_y, t_z)$ in camera coordinates. Transforming $\\Sigma' = J W \\Sigma W^\\top J^\\top$ and dropping the third row and column yields an analytical 2D covariance ellipse, though extreme wide-angle fringes suffer slight affine distortion [@kerbl2023].",
      formula: "J = \\begin{bmatrix} f_x / t_z & 0 & -f_x t_x / t_z^2 \\\\ 0 & f_y / t_z & -f_y t_y / t_z^2 \\end{bmatrix}, \\qquad \\Sigma' = J W \\Sigma W^\\top J^\\top",
      citations: ["kerbl2023"]
    },
    {
      id: "dd-intro-4-alpha-transmittance",
      slideId: "intro-4-alpha-transmittance",
      title: "Tile-Based GPU Radix Sorting and Early Ray Termination",
      category: "systems",
      markdown: "To rasterize millions of splats in real time, Kerbl et al. split the image into `16x16` pixel tiles and emit one `(tile_id, view_depth)` key per splat-tile overlap. A single parallel **GPU radix sort** orders all keys front-to-back per tile, letting thread blocks load splats cooperatively into shared memory. Each pixel accumulates $C = \\sum_i c_i \\alpha'_i T_i$ and exits early the instant remaining transmittance drops below $T < 10^{-4}$, skipping hidden background splats completely [@kerbl2023].",
      formula: "T_i = \\prod_{j=1}^{i-1}(1 - \\alpha'_j), \\qquad C = \\sum_{i=1}^{N} c_i \\alpha'_i T_i \\quad (\\text{stop if } T_i < 10^{-4})",
      citations: ["kerbl2023"]
    },
    {
      id: "dd-intro-5-ghost-town",
      slideId: "intro-5-ghost-town",
      title: "Photometric Supervision vs Physical Geometry and Contact",
      category: "architecture",
      markdown: "Vanilla `3DGS` trains with $\\mathcal{L} = (1 - \\lambda)\\mathcal{L}_1 + \\lambda \\mathcal{L}_{\\text{D-SSIM}}$ (typically $\\lambda = 0.2$) plus adaptive density control (splitting large over-reconstructed splats and cloning small under-reconstructed ones). Because floating semi-transparent splats can mimic view-dependent lighting from camera angles without forming a watertight surface or carrying mass, unconstrained radiance fields produce zero contact forces and brittle depth holes under novel robot viewpoints [@kerbl2023; @robot3dgs2026].",
      formula: "\\mathcal{L}_{\\text{3DGS}} = 0.8\\,\\mathcal{L}_1(I, \\hat{I}) + 0.2\\,\\mathcal{L}_{\\text{D-SSIM}}(I, \\hat{I}), \\qquad \\mathbf{F}_{\\text{contact}} = \\mathbf{0}",
      citations: ["kerbl2023", "robot3dgs2026"]
    },
    {
      id: "dd-intro-6-sim2",
      slideId: "intro-6-sim2",
      title: "Rigid and Continuum Deformation Gradients in Simulation 2.0",
      category: "systems",
      markdown: "Simulation 2.0 couples visual Gaussian primitives to GPU physics kernels such as Newton and NVIDIA Warp. For rigid bodies, each physics step yields an exact $SE(3)$ pose $(R_t, \\mathbf{t}_t)$ transforming bound splat means and covariances. For soft cloth, gels, or elastomers simulated with Material Point Method (MPM) or XPBD, local deformation gradients $F_t$ stretch and shear each splat via $\\Sigma_t = F_t \\Sigma_0 F_t^\\top$ so visual deformation matches continuum mechanics frame by frame [@robot3dgs2026; @warp2022; @macklin2016xpbd].",
      formula: "\\boldsymbol{\\mu}_t = R_t\\boldsymbol{\\mu}_0 + \\mathbf{t}_t, \\qquad \\Sigma_t^{\\text{deform}} = F_t \\Sigma_0 F_t^\\top",
      citations: ["robot3dgs2026", "warp2022", "macklin2016xpbd"]
    },
    {
      id: "dd-cov-factorization",
      slideId: "cov-factorization",
      title: "Conditioning, Anisotropy, and Splitting Rules in 3DGS",
      category: "theory",
      markdown: "While $\\Sigma = R S S^\\top R^\\top$ guarantees $\\det(\\Sigma) > 0$, extremely stretched needle-like splats ($s_1 \\gg s_2$) can still create aliasing or popping artifacts when viewed edge-on. During optimization, `3DGS` periodically monitors positional gradient magnitudes and scale norms: splats with high view-space gradients and large scales are split into two smaller Gaussians (dividing scale by `1.6`), while overly transparent floaters below an opacity floor are pruned [@kerbl2023].",
      formula: "\\det(\\Sigma) = \\prod_{k=1}^{3} s_k^2 > 0, \\qquad \\kappa(\\Sigma) = \\left(\\frac{s_{\\max}}{s_{\\min}}\\right)^2",
      citations: ["kerbl2023"]
    },
    {
      id: "dd-bridge-cov-to-ewa",
      slideId: "bridge-cov-to-ewa",
      title: "Low-Pass Filtering in EWA Splatting to Prevent Sub-Pixel Aliasing",
      category: "systems",
      markdown: "If a distant Gaussian projects smaller than one pixel on screen, sampling its continuous density at pixel centers causes severe shimmering or missed hits. EWA splatting adds a small isotropic pixel reconstruction variance (typically $+0.3 I_2$ in pixel units) to the projected 2D covariance $\\Sigma'_{2\\times 2}$, acting as a built-in Gaussian low-pass filter that guarantees every visible splat covers a smooth, anti-aliased footprint on screen [@kerbl2023].",
      formula: "\\Sigma'_{\\text{filter}} = (J W \\Sigma W^\\top J^\\top)_{2\\times 2} + 0.3\\,I_2",
      citations: ["kerbl2023"]
    },
    {
      id: "dd-ewa-alpha-scanline",
      slideId: "ewa-alpha-scanline",
      title: "Exact Backpropagation Through Front-to-Back Alpha Compositing",
      category: "theory",
      markdown: "Training `3DGS` requires gradients of pixel color $C$ with respect to every splat's color $c_i$, opacity $\\alpha'_i$, and 2D covariance $\\Sigma'$. Rather than caching per-splat transmittance arrays for millions of rays in GPU VRAM, the backward pass walks each tile's sorted list in **reverse** (back-to-front), reconstructing $T_i = T_{i+1} / (1 - \\alpha'_i)$ on the fly in registers and accumulating suffix color $\\sum_{k>i} c_k \\alpha'_k T_k$ in $O(1)$ memory per pixel [@kerbl2023].",
      formula: "\\frac{\\partial C}{\\partial \\alpha'_i} = T_i c_i - \\frac{1}{1 - \\alpha'_i}\\sum_{k > i} c_k \\alpha'_k T_k",
      citations: ["kerbl2023"]
    },
    {
      id: "dd-bridge-render-to-ghost",
      slideId: "bridge-render-to-ghost",
      title: "Extracting Collision Proxies From Multi-View Gaussian Clouds",
      category: "architecture",
      markdown: "Converting a raw `3DGS` cloud into a contact-capable physics asset requires lifting sparse fuzzy ellipsoids into solid geometry. Modern real-to-sim pipelines segment individual movable objects with foundation vision masks, flatten boundary splats onto surfaces (as in 2DGS or depth-regularized 3DGS), and fit watertight meshes, signed-distance fields, or convex decomposition hulls that serve as fast collision proxies inside Newton or MuJoCo [@robot3dgs2026; @warp2022].",
      formula: "\\mathcal{M}_{\\text{proxy}} = \\operatorname{ConvexDecomp}\\!\\big(\\operatorname{TSDF}(\\{\\boldsymbol{\\mu}_k, \\Sigma_k, \\alpha_k\\})\\big)",
      citations: ["robot3dgs2026", "warp2022"]
    },
    {
      id: "dd-ghost-town",
      slideId: "ghost-town",
      title: "Why Visuomotor Policies Fail When Trained in Uncoupled Radiance Fields",
      category: "architecture",
      markdown: "Closed-loop robotic manipulation relies on tight coupling between visual state and contact mechanics: pushing a mug must slide it, grasping a handle must apply friction, and bumping a table must halt the arm. Training or evaluating policies inside a static vanilla `3DGS` scan breaks that causal loop because visual frames never reflect contact impulses, causing severe sim-to-real failure whenever real fingers encounter unexpected resistance [@robot3dgs2026].",
      formula: "\\mathbf{x}_{t+1}^{\\text{real}} = f_{\\text{phys}}(\\mathbf{x}_t, \\mathbf{u}_t, \\mathbf{F}_{\\text{contact}}) \\neq \\mathbf{x}_{t+1}^{\\text{ghost}}",
      citations: ["robot3dgs2026"]
    },
    {
      id: "dd-sim2-newton",
      slideId: "sim2-newton",
      title: "Velocity-Verlet Contact Integration and Synchronized Real-to-Sim Rollouts",
      category: "systems",
      markdown: "In Robot-Aligned 3DGS with Newton/Warp, articulated URDF robot links and object collision proxies step forward at sub-millisecond physics substeps using symplectic Velocity-Verlet or XPBD contact solvers. Only when a camera frame is requested does the renderer transform bound splats by the latest rigid poses $(R_t, \\mathbf{t}_t)$ and rasterize photorealistic RGB-D observations in GPU memory with zero CPU round-trips, enabling thousands of parallel sim-to-real RL environments [@robot3dgs2026; @warp2022; @macklin2016xpbd].",
      formula: "\\mathbf{v}_{t+\\Delta t/2} = \\mathbf{v}_t + \\frac{\\Delta t}{2m}\\mathbf{F}_t, \\qquad \\mathbf{x}_{t+\\Delta t} = \\mathbf{x}_t + \\Delta t\\,\\mathbf{v}_{t+\\Delta t/2}",
      citations: ["robot3dgs2026", "warp2022", "macklin2016xpbd"]
    }
  ],
  initSim: (params): Lab42Sim => {
    const baseMeans: Vec2[] = [
      [1.35, 0.05],
      [2.15, 0.55],
      [2.55, -0.45],
      [3.15, 0.12]
    ];
    return {
      gaussians: [
        { id: "g1", label: "Blue", mean: [...baseMeans[0]], scaleMajor: Number(params.scaleMajor ?? 0.75), scaleMinor: 0.28, angleDeg: Number(params.rotationDeg ?? -28), opacity: Number(params.opacity ?? 0.8), rgb: [42, 120, 214], hex: PALETTE.blue },
        { id: "g2", label: "Orange", mean: [...baseMeans[1]], scaleMajor: 0.62, scaleMinor: 0.26, angleDeg: 22, opacity: 0.76, rgb: [235, 104, 52], hex: PALETTE.orange },
        { id: "g3", label: "Green", mean: [...baseMeans[2]], scaleMajor: 0.58, scaleMinor: 0.25, angleDeg: -14, opacity: 0.74, rgb: [27, 175, 122], hex: PALETTE.green },
        { id: "g4", label: "Purple", mean: [...baseMeans[3]], scaleMajor: 0.68, scaleMinor: 0.30, angleDeg: 38, opacity: 0.78, rgb: [98, 80, 214], hex: PALETTE.purple }
      ],
      baseMeans,
      cloudOffset: [0, 0],
      cloudVel: [0, 0],
      prevProbePos: [0.35, 0.85],
      probeVel: [0, 0],
      selectedIndex: 0,
      camPos: [-2.15, -0.05],
      camYaw: 0.02,
      probePos: [0.35, 0.85],
      probeRadius: 0.38,
      proxyRadius: 1.05,
      scaleMajor: Number(params.scaleMajor ?? 0.75),
      lastParamScaleMajor: Number(params.scaleMajor ?? 0.75),
      rotationDeg: Number(params.rotationDeg ?? -28),
      lastParamRotationDeg: Number(params.rotationDeg ?? -28),
      opacity: Number(params.opacity ?? 0.8),
      lastParamOpacity: Number(params.opacity ?? 0.8),
      lastContact: {
        penetrationM: 0,
        contactForceN: 0,
        resolvedProxyPos: [2.3, 0.07],
        deltaCloud: [0, 0],
        inContact: false
      },
      lastShowScanline: true
    };
  },
  resetSim: (sim, params) => {
    sim.baseMeans = [
      [1.35, 0.05],
      [2.15, 0.55],
      [2.55, -0.45],
      [3.15, 0.12]
    ];
    sim.cloudOffset = [0, 0];
    sim.cloudVel = [0, 0];
    sim.prevProbePos = [0.35, 0.85];
    sim.probeVel = [0, 0];
    sim.camPos = [-2.15, -0.05];
    sim.camYaw = 0.02;
    sim.probePos = [0.35, 0.85];
    sim.scaleMajor = Number(params.scaleMajor ?? 0.75);
    sim.lastParamScaleMajor = sim.scaleMajor;
    sim.rotationDeg = Number(params.rotationDeg ?? -28);
    sim.lastParamRotationDeg = sim.rotationDeg;
    sim.opacity = Number(params.opacity ?? 0.8);
    sim.lastParamOpacity = sim.opacity;
    sim.lastContact = {
      penetrationM: 0,
      contactForceN: 0,
      resolvedProxyPos: [2.3, 0.07],
      deltaCloud: [0, 0],
      inContact: false
    };
  },
  stepSim: (sim, dt, params) => {
    syncSelectedGaussianParams(sim, params);
    const mode = String(params.mode ?? "ewa");
    const physicsCoupled = Boolean(params.physicsCoupled ?? true);

    if (mode === "sim2") {
      let mx = 0;
      let my = 0;
      for (const bm of sim.baseMeans) {
        mx += bm[0];
        my += bm[1];
      }
      const n = Math.max(1, sim.baseMeans.length);
      const baseCenter: Vec2 = [mx / n, my / n];

      const phys = stepNewtonCloudPhysics({
        cloudOffset: sim.cloudOffset,
        cloudVel: sim.cloudVel,
        baseProxyCenter: baseCenter,
        probePos: sim.probePos,
        probeVel: sim.probeVel,
        probeRadius: sim.probeRadius,
        proxyRadius: sim.proxyRadius,
        physicsCoupled,
        dt
      });
      sim.cloudOffset = phys.offset;
      sim.cloudVel = phys.vel;
      sim.lastContact = phys.lastContact;
      sim.probeVel = [sim.probeVel[0] * 0.5, sim.probeVel[1] * 0.5];
    } else {
      sim.cloudOffset = [0, 0];
      sim.cloudVel = [0, 0];
    }
  },
  getHud: (sim, params): HudMetric[] => {
    const eff = getEffectiveGaussians(sim, params);
    const sel = eff[sim.selectedIndex] ?? eff[0];
    const cov = buildCovariance2D(sel.scaleMajor, sel.scaleMinor, (sel.angleDeg * Math.PI) / 180);
    const det = mat2Determinant(cov);
    const mode = String(params.mode ?? "ewa");
    const coupled = Boolean(params.physicsCoupled ?? true);
    const scanline = renderGaussianScanline1D(eff, sim.camPos, sim.camYaw, 22, 32);
    const selProj = scanline.projected.find((p) => p.id === sel.id) ?? scanline.projected[0];

    return [
      {
        label: "det(Σ)",
        value: det.toFixed(4),
        tone: "green"
      },
      {
        label: `σ_u (${sel.label})`,
        value: (selProj?.sigmaPx ?? 0).toFixed(1),
        unit: "px",
        tone: "blue"
      },
      {
        label: "Center T_rem",
        value: scanline.pixels[16].finalTransmittance.toFixed(2),
        tone: "purple"
      },
      {
        label: mode === "sim2" ? "Contact F" : "Mode",
        value:
          mode === "sim2"
            ? coupled
              ? `${sim.lastContact.contactForceN.toFixed(0)} N`
              : "0 N (Ghost)"
            : "EWA Splat",
        tone: mode === "sim2" && !coupled ? "red" : "orange"
      }
    ];
  },
  getHandles: (safe, state): DragHandle[] => {
    const arena = computeArenaLayout(safe);
    const inner =
      state.sim.lastInner &&
      Math.abs(state.sim.lastInner.fullW - arena.w) < 2 &&
      Math.abs(state.sim.lastInner.fullH - arena.h) < 2
        ? state.sim.lastInner
        : approxArenaInner(arena);
    const showScanline = hasLayer(state, "scanline");
    const showPhysics = hasLayer(state, "physics");
    state.sim.lastShowScanline = showScanline;
    const { toPx } = makeWorldMapper(inner, showScanline);
    const eff = getEffectiveGaussians(state.sim, state.params);
    const sel = eff[state.sim.selectedIndex] ?? eff[0];
    const theta = (sel.angleDeg * Math.PI) / 180;

    const [gcx, gcy] = toPx(sel.mean[0], sel.mean[1]);
    const [tipX, tipY] = toPx(
      sel.mean[0] + Math.cos(theta) * sel.scaleMajor,
      sel.mean[1] + Math.sin(theta) * sel.scaleMajor
    );
    const [camX, camY] = toPx(state.sim.camPos[0], state.sim.camPos[1]);

    const handles: DragHandle[] = [
      { id: "gaussianCenter", x: gcx, y: gcy, radius: 8, label: `${sel.label} μ` },
      { id: "gaussianTip", x: tipX, y: tipY, radius: 7, label: "s₁ / θ" }
    ];

    if (showScanline) {
      handles.push({ id: "camera", x: camX, y: camY, radius: 9, label: "Camera" });
    }
    if (showPhysics && String(state.params.mode ?? "ewa") === "sim2") {
      const [px, py] = toPx(state.sim.probePos[0], state.sim.probePos[1]);
      handles.push({ id: "probe", x: px, y: py, radius: 9, label: "Gripper" });
    }
    return handles.filter((h) => isHandleFocused(state, h.id));
  },
  onDrag: (handleId, ctx, sim) => {
    const arena = computeArenaLayout(ctx.safe);
    const inner = sim.lastInner ?? approxArenaInner(arena);
    const { toWorld } = makeWorldMapper(inner, sim.lastShowScanline);
    const wPos = toWorld(ctx.x, ctx.y);

    if (handleId === "gaussianCenter") {
      sim.baseMeans[sim.selectedIndex] = [
        clamp(wPos[0] - sim.cloudOffset[0], -0.4, 3.8),
        clamp(wPos[1] - sim.cloudOffset[1], -1.6, 1.8)
      ];
    } else if (handleId === "gaussianTip") {
      const center = sim.baseMeans[sim.selectedIndex];
      const dx = wPos[0] - (center[0] + sim.cloudOffset[0]);
      const dy = wPos[1] - (center[1] + sim.cloudOffset[1]);
      sim.scaleMajor = clamp(Math.hypot(dx, dy), 0.2, 1.4);
      sim.rotationDeg = clamp((Math.atan2(dy, dx) * 180) / Math.PI, -90, 90);
    } else if (handleId === "camera") {
      sim.camPos = [clamp(wPos[0], -3.1, 0.2), clamp(wPos[1], -1.6, 1.6)];
      const proxy = getProxyCenter(sim);
      sim.camYaw = Math.atan2(proxy[1] - sim.camPos[1], proxy[0] - sim.camPos[0]);
    } else if (handleId === "probe") {
      const nextProbe: Vec2 = [clamp(wPos[0], -1.5, 4.2), clamp(wPos[1], -1.8, 1.9)];
      const dtDrag = 0.016;
      sim.probeVel = [
        clamp((nextProbe[0] - sim.probePos[0]) / dtDrag, -4.5, 4.5),
        clamp((nextProbe[1] - sim.probePos[1]) / dtDrag, -4.5, 4.5)
      ];
      sim.prevProbePos = [...sim.probePos];
      sim.probePos = nextProbe;

      let mx = 0;
      let my = 0;
      for (const bm of sim.baseMeans) {
        mx += bm[0];
        my += bm[1];
      }
      const n = Math.max(1, sim.baseMeans.length);
      const baseCenter: Vec2 = [mx / n, my / n];
      const coupled = Boolean(ctx.params.physicsCoupled ?? true);
      const phys = stepNewtonCloudPhysics({
        cloudOffset: sim.cloudOffset,
        cloudVel: sim.cloudVel,
        baseProxyCenter: baseCenter,
        probePos: sim.probePos,
        probeVel: sim.probeVel,
        probeRadius: sim.probeRadius,
        proxyRadius: sim.proxyRadius,
        physicsCoupled: coupled,
        dt: dtDrag
      });
      sim.cloudOffset = phys.offset;
      sim.cloudVel = phys.vel;
      sim.lastContact = phys.lastContact;
    }
  },
  onClick: (ctx, sim) => {
    const arena = computeArenaLayout(ctx.safe);
    const inner = sim.lastInner ?? approxArenaInner(arena);
    const { toWorld } = makeWorldMapper(inner, sim.lastShowScanline);
    const wPos = toWorld(ctx.x, ctx.y);
    const eff = getEffectiveGaussians(sim, ctx.params);

    let bestIdx = -1;
    let bestNormDist = 1.65;
    for (let i = 0; i < eff.length; i++) {
      const g = eff[i];
      const dx = wPos[0] - g.mean[0];
      const dy = wPos[1] - g.mean[1];
      const th = (g.angleDeg * Math.PI) / 180;
      const c = Math.cos(th);
      const s = Math.sin(th);
      const u = c * dx + s * dy;
      const v = -s * dx + c * dy;
      const dMahal = Math.hypot(u / Math.max(0.15, g.scaleMajor), v / Math.max(0.12, g.scaleMinor));
      if (dMahal < bestNormDist) {
        bestNormDist = dMahal;
        bestIdx = i;
      }
    }

    if (bestIdx >= 0) {
      sim.selectedIndex = bestIdx;
      const sel = sim.gaussians[bestIdx];
      sim.scaleMajor = sel.scaleMajor;
      sim.rotationDeg = sel.angleDeg;
      sim.opacity = sel.opacity;
      return true;
    }
    return false;
  },
  draw: (ctx, safe, state) => {
    const showScanline = hasLayer(state, "scanline");
    const showPhysics = hasLayer(state, "physics");
    state.sim.lastShowScanline = showScanline;

    const arena = computeArenaLayout(safe);
    const mode = String(state.params.mode ?? "ewa");
    const coupled = Boolean(state.params.physicsCoupled ?? true);
    const inner = drawPanelFrame(
      ctx,
      arena.x,
      arena.y,
      arena.w,
      arena.h,
      mode === "sim2"
        ? "Simulation 2.0: Ghost Town vs Newton-Coupled 3DGS"
        : showScanline
        ? "3D Gaussian Splatting: EWA Projection & Alpha Scanline"
        : "3D Gaussian Covariance Factorization: Σ = R S Sᵀ Rᵀ",
      showScanline
        ? "Σ = R S Sᵀ Rᵀ · C = ∑ cᵢ α'ᵢ ∏(1 - α'ⱼ)"
        : "det(Σ) = (s₁ s₂)² > 0 · Strictly Positive-Definite",
      PALETTE.green
    );
    state.sim.lastInner = inner;

    ctx.save();
    ctx.beginPath();
    ctx.rect(inner.x, inner.y, inner.w, inner.h);
    ctx.clip();

    const { toPx, scale, mapRect } = makeWorldMapper(inner, showScanline);
    const effGaussians = getEffectiveGaussians(state.sim, state.params);
    const scanline = renderGaussianScanline1D(effGaussians, state.sim.camPos, state.sim.camYaw, 22, 32);

    drawRoundedBox(ctx, mapRect.x, mapRect.y, mapRect.w, mapRect.h, 8, {
      fill: "#fcfdff",
      stroke: PALETTE.line,
      lineWidth: 1
    });

    const [camPx, camPy] = toPx(state.sim.camPos[0], state.sim.camPos[1]);
    if (showScanline) {
      const halfFov = Math.atan(16 / 22);
      const rayLen = 6.2;
      const [lRayX, lRayY] = toPx(
        state.sim.camPos[0] + Math.cos(state.sim.camYaw + halfFov) * rayLen,
        state.sim.camPos[1] + Math.sin(state.sim.camYaw + halfFov) * rayLen
      );
      const [rRayX, rRayY] = toPx(
        state.sim.camPos[0] + Math.cos(state.sim.camYaw - halfFov) * rayLen,
        state.sim.camPos[1] + Math.sin(state.sim.camYaw - halfFov) * rayLen
      );
      ctx.save();
      ctx.beginPath();
      ctx.moveTo(camPx, camPy);
      ctx.lineTo(lRayX, lRayY);
      ctx.lineTo(rRayX, rRayY);
      ctx.closePath();
      ctx.fillStyle = "rgba(42, 120, 214, 0.06)";
      ctx.fill();
      ctx.strokeStyle = "rgba(42, 120, 214, 0.35)";
      ctx.lineWidth = 1.2;
      ctx.setLineDash([4, 3]);
      ctx.stroke();
      ctx.restore();
    }

    const proxyCenter = getProxyCenter(state.sim);
    const [prx, pry] = toPx(proxyCenter[0], proxyCenter[1]);
    const prR = state.sim.proxyRadius * scale;
    if (showPhysics && mode === "sim2") {
      ctx.save();
      ctx.beginPath();
      ctx.arc(prx, pry, prR, 0, Math.PI * 2);
      if (coupled) {
        ctx.fillStyle = "rgba(27, 175, 122, 0.06)";
        ctx.fill();
        ctx.strokeStyle = PALETTE.green;
        ctx.lineWidth = 2;
        ctx.stroke();
      } else {
        ctx.strokeStyle = "rgba(227, 73, 72, 0.45)";
        ctx.lineWidth = 1.4;
        ctx.setLineDash([5, 4]);
        ctx.stroke();
      }
      ctx.restore();
    }

    const depthRank = new Map<string, number>();
    scanline.projected.forEach((p, idx) => depthRank.set(p.id, idx + 1));

    const selectedId = effGaussians[state.sim.selectedIndex]?.id ?? "g1";
    const drawOrder = [...effGaussians].reverse();
    for (const g of drawOrder) {
      const [gx, gy] = toPx(g.mean[0], g.mean[1]);
      const rx = g.scaleMajor * scale;
      const ry = g.scaleMinor * scale;
      const angScreen = -(g.angleDeg * Math.PI) / 180;
      const isSelected = g.id === selectedId;

      ctx.save();
      ctx.translate(gx, gy);
      ctx.rotate(angScreen);

      ctx.beginPath();
      ctx.ellipse(0, 0, rx * 1.45, ry * 1.45, 0, 0, Math.PI * 2);
      ctx.fillStyle = `${g.hex}18`;
      ctx.fill();

      ctx.beginPath();
      ctx.ellipse(0, 0, rx, ry, 0, 0, Math.PI * 2);
      ctx.fillStyle = `${g.hex}${Math.round(g.opacity * 75)
        .toString(16)
        .padStart(2, "0")}`;
      ctx.fill();
      ctx.strokeStyle = g.hex;
      ctx.lineWidth = isSelected ? 2.4 : 1.5;
      ctx.stroke();

      if (isSelected) {
        ctx.strokeStyle = `${g.hex}cc`;
        ctx.lineWidth = 1.25;
        ctx.beginPath();
        ctx.moveTo(-rx, 0);
        ctx.lineTo(rx, 0);
        ctx.moveTo(0, -ry);
        ctx.lineTo(0, ry);
        ctx.stroke();
      }
      ctx.restore();

      const rank = depthRank.get(g.id);
      if (showScanline && rank !== undefined) {
        drawPillLabel(ctx, `#${rank} ${g.label}`, gx, gy - ry - 11, {
          color: g.hex,
          border: `${g.hex}55`,
          font: '700 9px ui-monospace, SFMono-Regular, Menlo, monospace',
          padX: 5,
          padY: 2,
          bounds: mapRect
        });
      }
    }

    if (!showScanline && !showPhysics) {
      const sel = effGaussians[state.sim.selectedIndex] ?? effGaussians[0];
      const cov = buildCovariance2D(sel.scaleMajor, sel.scaleMinor, (sel.angleDeg * Math.PI) / 180);
      drawBadge(
        ctx,
        `${sel.label}: s₁=${sel.scaleMajor.toFixed(2)}m · θ=${sel.angleDeg.toFixed(0)}° · det(Σ)=${mat2Determinant(cov).toFixed(4)} > 0`,
        mapRect.x + mapRect.w * 0.5,
        mapRect.y + 16,
        PALETTE.green,
        { bounds: mapRect }
      );
    }

    if (showPhysics && mode === "sim2") {
      const [px, py] = toPx(state.sim.probePos[0], state.sim.probePos[1]);
      const pR = state.sim.probeRadius * scale;
      const contact = resolveNewtonGaussianContact({
        probePos: state.sim.probePos,
        probeRadius: state.sim.probeRadius,
        proxyPos: proxyCenter,
        proxyRadius: state.sim.proxyRadius,
        physicsCoupled: coupled
      });

      ctx.save();
      ctx.beginPath();
      ctx.arc(px, py, pR, 0, Math.PI * 2);
      ctx.fillStyle =
        contact.inContact && !coupled
          ? "rgba(227, 73, 72, 0.16)"
          : "rgba(51, 65, 85, 0.12)";
      ctx.fill();
      ctx.strokeStyle = contact.inContact && !coupled ? PALETTE.red : PALETTE.slate;
      ctx.lineWidth = 2;
      ctx.stroke();
      ctx.restore();

      if (contact.inContact && coupled) {
        drawArrow(
          ctx,
          px,
          py,
          px + (proxyCenter[0] - state.sim.probePos[0]) * scale * 0.65,
          py - (proxyCenter[1] - state.sim.probePos[1]) * scale * 0.65,
          { color: PALETTE.green, lineWidth: 2.4, headLen: 8 }
        );
      }

      const statusTxt = contact.inContact
        ? coupled
          ? `NEWTON CONTACT · F = ${contact.contactForceN.toFixed(0)} N`
          : "GHOST TOWN · ZERO FORCE (CLIPPING)"
        : coupled
        ? "NEWTON PROXY ACTIVE"
        : "VANILLA 3DGS (NO COLLISION)";
      drawBadge(
        ctx,
        statusTxt,
        mapRect.x + mapRect.w - 135,
        mapRect.y + 16,
        contact.inContact && !coupled ? PALETTE.red : coupled ? PALETTE.green : PALETTE.orange,
        { bounds: mapRect }
      );
    }

    if (showScanline) {
      const stripY = mapRect.y + mapRect.h + 8;
      const stripH = clamp(inner.y + inner.h - stripY - 2, 52, 92);
      drawRoundedBox(ctx, inner.x + 6, stripY, inner.w - 12, stripH, 10, {
        fill: "#ffffff",
        stroke: PALETTE.line,
        lineWidth: 1.2
      });

      ctx.save();
      ctx.font = '700 9.5px ui-monospace, SFMono-Regular, Menlo, monospace';
      ctx.fillStyle = PALETTE.ink;
      ctx.textAlign = "left";
      ctx.textBaseline = "middle";
      ctx.fillText(
        inner.w < 460
          ? "32-PX α SCANLINE + TRANSMITTANCE T(u)"
          : "RENDERED 32-PX SCANLINE (FRONT-TO-BACK α COMPOSITE) + TRANSMITTANCE T(u)",
        inner.x + 14,
        stripY + 12,
        Math.max(80, inner.w - 28)
      );

      const cellAreaX = inner.x + 14;
      const cellAreaW = Math.max(40, inner.w - 28);
      const cellW = cellAreaW / scanline.pixels.length;
      const cellY = stripY + 21;
      const cellH = clamp(stripH - 38, 12, 22);

      scanline.pixels.forEach((p, idx) => {
        const cx = cellAreaX + idx * cellW;
        ctx.fillStyle = `rgb(${Math.round(p.rgb[0])}, ${Math.round(p.rgb[1])}, ${Math.round(p.rgb[2])})`;
        ctx.fillRect(cx, cellY, Math.ceil(cellW), cellH);
        ctx.strokeStyle = "rgba(15, 23, 42, 0.08)";
        ctx.lineWidth = 0.6;
        ctx.strokeRect(cx, cellY, cellW, cellH);
      });

      const tBaseY = stripY + stripH - 5;
      const tHeight = Math.max(8, tBaseY - (cellY + cellH + 3));
      ctx.beginPath();
      scanline.pixels.forEach((p, idx) => {
        const tx = cellAreaX + (idx + 0.5) * cellW;
        const ty = tBaseY - p.finalTransmittance * tHeight;
        if (idx === 0) ctx.moveTo(tx, ty);
        else ctx.lineTo(tx, ty);
      });
      ctx.strokeStyle = PALETTE.slate;
      ctx.lineWidth = 1.6;
      ctx.stroke();

      drawDashedLeader(ctx, camPx, camPy, cellAreaX + cellAreaW * 0.5, cellY, PALETTE.blue);
      ctx.restore();
    }

    ctx.restore();

    const handles = lab42GaussianSplatting.getHandles!(safe, state);
    for (const h of handles) {
      const accent =
        h.id === "camera"
          ? PALETTE.blue
          : h.id === "probe"
          ? PALETTE.orange
          : PALETTE.green;
      drawDragHandle(ctx, h, {
        hovered: state.hoveredHandle === h.id,
        active: state.activeHandle === h.id,
        accent,
        labelOffsetY: h.id === "gaussianTip" ? 18 : -18,
        bounds: inner
      });
    }
  },
  Inspector: Lab42Inspector
};
