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
            width: Math.max(2, wBar),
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
      id: "intro-1-scene-problem",
      kicker: "3D Scene Reconstruction",
      title: "Turning Casual Photos Into Fast Interactive 3D Worlds",
      body: "Instead of spending weeks hand-modeling triangle meshes, **3D Gaussian Splatting (`3DGS`)** turns casual phone or robot camera photos into live 3D scenes running past 100 frames per second. Look at the four colored ellipses on screen right now: each **Gaussian splat** is a soft, semi-transparent cloud thickest at its center `μ` and fading smoothly outward. Four splats already mimic a colorful tabletop object ready to project onto a camera sensor.",
      callout: "Each Gaussian splat is a fuzzy 3D ellipsoid centered at μ, shaded thickest at its core and soft at the edges.",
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
      body: "Each splat's stretch and tilt live inside its **covariance matrix `Σ`**. During training, gradient descent nudges shapes to match photos. If an optimizer edits `Σ` entries directly, a step can flatten an ellipse inside out into negative variance (`det Σ <= 0`). Factoring **`Σ = R S Sᵀ Rᵀ`** (orthogonal rotation `R` times positive scales `s₁, s₂, s₃ > 0`) keeps every ellipsoid strictly **positive-definite** (`det Σ > 0`, positive thickness along all axes) automatically.",
      callout: "Rotating R and scaling S > 0 keeps det(Σ) strictly positive without constrained matrix projection.",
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
      body: "Now add the blue camera viewing cone and the bottom 32-pixel scanline strip. To draw a scene fast without tracing millions of rays, **Elliptical Weighted Average (`EWA`)** projection computes screen covariance `Σ' = J W Σ Wᵀ Jᵀ`. First, rigid transform **`W`** shifts each 3D ellipsoid from world coordinates into camera axes; then **perspective Jacobian `J`** (a local linear slope approximating curved lens perspective) flattens it into a 2D ellipse on screen.",
      callout: "W moves splats into camera space; perspective Jacobian J flattens them onto the bottom pixel scanline.",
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
      body: "To blend overlapping splats cleanly, 3DGS sorts them front-to-back (`#1..#4`) using fast **GPU radix sort** and marches rays across stacked tinted glass. A pixel's effective opacity `α'` equals peak opacity `α` dimmed by distance from the splat center. Each closer splat absorbs fraction `α'ᵢ` of surviving light **transmittance `Tᵢ`** (`wᵢ = α'ᵢ · Tᵢ`) and passes `(1 − α'ᵢ)` onward. Watch the dark `T(u)` curve below the color strip drop behind opaque foreground splats.",
      callout: "Remaining transmittance T_rem drops toward zero behind opaque front splats, hiding colors parked behind them.",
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
      body: "Standard 3DGS trains purely on **photometric loss (`L1 + D-SSIM`)**, comparing pixel brightness differences (`L1`) and local patch textures (`D-SSIM`) against training photos. It never learns mass, inside/outside solid boundaries, or contact forces! Look at the gray **Gripper** disc beside the dashed red boundary ring: in vanilla 3DGS (`0 N`), the gripper slices straight through realistic-looking objects like a weightless hologram.",
      callout: "With physics coupling off, photometric splats offer 0 N resistance and behave like a visual ghost town.",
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
      body: "**Simulation 2.0** closes that gap by wrapping the splat cluster inside the solid green **collision proxy** ring integrated by a damped **Velocity-Verlet** time-stepper and **Newton** contact impulses. Whenever the gray gripper presses that ring, real normal forces push the rigid body `(R_t, t_t)` forward, transforming every bound Gaussian center and covariance synchronously (`μ_t = R_t μ_0 + t_t`, `Σ_t = R_t Σ_0 R_tᵀ`) so visuals and physics never drift apart.",
      callout: "Enable Newton coupling so physical pushes displace both the collision ring and rendered camera view together.",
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
      body: "Before rendering or physics, every Gaussian primitive must stay valid during optimization. Factoring covariance as rotation `R` times positive scales `S` (`Σ = R S Sᵀ Rᵀ`) keeps `det(Σ) > 0` unconditionally. Click any of the 4 splats to select it, then stretch **Major Scale (s₁)** past `1.15 m` and rotate **Orientation (θ)** to verify `det(Σ)` stays positive.",
      tryPrompt:
        "Stretch **Major Scale (s₁)** to `≥ 1.15 m` (or drag the **s₁ / θ** tip handle) and rotate **Orientation (θ)**.",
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
        prompt: "Stretch Major Scale (s₁) to ≥ 1.15 m while verifying det(Σ) remains strictly positive",
        check: (sim, params) => Math.max(Number(params.scaleMajor ?? 0.65), sim.scaleMajor) >= 1.15,
        progressText: (sim, params) => {
          const s1 = Math.max(Number(params.scaleMajor ?? 0.65), sim.scaleMajor);
          const cov = buildCovariance2D(s1, 0.28, (sim.rotationDeg * Math.PI) / 180);
          return `s₁ = ${s1.toFixed(2)} / 1.15 m · det(Σ) = ${mat2Determinant(cov).toFixed(4)} > 0`;
        },
        insight:
          "Factoring Σ via orthogonal rotation R and positive scales S guarantees positive-definite ellipsoids at every optimization step."
      },
      takeaway:
        "Factoring Σ = R S Sᵀ Rᵀ guarantees positive-definite Gaussian splats without constrained matrix optimization.",
      whyExplanation:
        "Stretching and rotating the ellipse showed that building covariance from rotation and positive scales keeps its determinant strictly positive. In 3D Gaussian Splatting, this trick prevents gradient descent from flattening or inverting splats into invalid shapes during scene optimization.",
      formalization: {
        label: "Factorized 3DGS Covariance",
        formula:
          "\\Sigma = R\\,S\\,S^\\top R^\\top, \\qquad S = \\operatorname{diag}(s_1, s_2, s_3), \\; s_i > 0",
        note: "Because $R \\in SO(3)$ is orthogonal and $s_i > 0$, $\\det(\\Sigma) = (s_1 s_2 s_3)^2 > 0$ unconditionally [@kerbl2023].",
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
          body: "Step 1 kept each ellipsoid valid in 3D space. Next, to draw an image at 100+ FPS, Elliptical Weighted Average (EWA) splatting shifts Σ into camera coordinates via W and flattens it with perspective Jacobian J to get screen ellipse Σ' = J W Σ Wᵀ Jᵀ. Because closer splats block deeper light, GPUs sort splats front-to-back using fast radix sort and multiply remaining transmittance Tᵢ = ∏(1 − α'ⱼ) (tracked in the Inspector as wᵢ = α'ᵢ · Tᵢ and Center T_rem).",
          callout: "Raise foreground opacity α and watch T(u) drop toward zero, dimming everything behind the front splat.",
          presetPatch: { mode: "ewa", scaleMajor: 0.75, rotationDeg: -28, opacity: 0.65, physicsCoupled: true },
          visibleLayers: ["splats", "scanline"],
          focusHandles: [],
          hudIndices: [1, 2],
          autoPlay: false,
          camera: { scale: 1.10, nx: 0.50, ny: 0.55 }
        }
      ],
      body: "Step 1 guaranteed every 3D Gaussian stays valid via `Σ = R S Sᵀ Rᵀ`. Next, **Elliptical Weighted Average (`EWA`)** projection shifts each 3D ellipsoid into camera axes and flattens it with a perspective slope matrix into a 2D screen ellipse. Marching a camera ray front to back across depth-sorted splats (`#1..#4`), each closer splat absorbs opacity `α'ᵢ` (peak opacity `α` dimmed by distance from its center) and lowers remaining ray **transmittance `T_rem`** (`T(u) = ∏(1 − α'ⱼ)`). Raise the front Blue splat's **Opacity (α)** past `0.90` and watch the dark `T(u)` curve drop on the bottom scanline.",
      tryPrompt:
        "Raise **Opacity (α)** to `≥ 0.90` (or drag the **Camera** handle), watch `T_rem` drop on the scanline, and answer the Concept Check.",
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
        prompt: "Raise foreground Opacity (α) to ≥ 0.90 to occlude deeper splats on the scanline",
        check: (sim, params) => Math.max(Number(params.opacity ?? 0.45), sim.opacity) >= 0.9,
        progressText: (sim, params) => {
          const a = Math.max(Number(params.opacity ?? 0.45), sim.opacity);
          return `α = ${a.toFixed(2)} / 0.90`;
        },
        insight:
          "High foreground α'₁ drives remaining transmittance Tᵢ = ∏(1 − α'ⱼ) toward zero, dimming deeper background splats."
      },
      microCheck: {
        question:
          "Why must 3DGS sort Gaussians front-to-back (using GPU radix sort) before computing pixel color?",
        options: [
          "Because covariance matrices Σ are always asymmetric.",
          "Because alpha blending is order-dependent: closer splats attenuate transmittance Tᵢ for background splats.",
          "Because the perspective Jacobian J depends on RGB pixel color.",
          "Because GPU shaders can only draw one splat per frame without sorting."
        ],
        correctIndex: 1,
        hint: "Look at the transmittance curve T(u) below the 32-px scanline strip: each closer splat multiplies remaining light by (1 − α'ⱼ).",
        explanation:
          "Transmittance $T_i = \\prod_{j<i}(1 - \\alpha'_j)$ depends strictly on all closer ($j < i$) splats, so depth order changes the final rendered color."
      },
      takeaway:
        "EWA projection maps 3D ellipsoids onto image space, where depth-sorted front-to-back blending attenuates background transmittance.",
      whyExplanation:
        "Raising foreground opacity blocked light from reaching deeper splats, driving remaining transmittance toward zero on the scanline curve. Because closer splats dim everything behind them, real-time 3DGS renderers must sort primitives front-to-back for every camera viewpoint.",
      formalization: {
        label: "EWA Projection & Alpha Compositing",
        formula:
          "\\Sigma' = J W \\Sigma W^\\top J^\\top, \\qquad C = \\sum_i c_i \\alpha'_i \\prod_{j < i}(1 - \\alpha'_j)",
        note: "First-order perspective Jacobian $J$ maps $\\Sigma$ into screen space before tile-sorted front-to-back alpha blending [@kerbl2023].",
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
          body: "EWA rendering makes Gaussian splats look sharp from any angle. However, photometric training loss mixes pixel brightness error (L1) and local patch texture error (D-SSIM): it never enforces mass, solid interiors, or contact friction. So when a robot gripper enters vanilla 3DGS, it feels 0 N resistance and slices straight through objects. Simulation 2.0 attaches rigid or deformable physics proxies to splats so contact feels solid.",
          callout: "First test the uncoupled 'Ghost Town' pass-through, then turn on rigid proxy coupling in Step 4.",
          presetPatch: { mode: "sim2", scaleMajor: 0.7, rotationDeg: -20, opacity: 0.85, physicsCoupled: false },
          visibleLayers: ["splats", "physics"],
          focusHandles: [],
          hudIndices: [3, 0],
          autoPlay: false,
          camera: { scale: 1.12, nx: 0.52, ny: 0.48 }
        }
      ],
      body: "EWA projection renders sharp views fast, yet moving from passive viewing to robot contact exposes a physical flaw. Vanilla `3DGS` trains purely on **photometric loss (`L1 + D-SSIM`)**, minimizing raw pixel brightness error (`L1`) plus local patch texture mismatch (`D-SSIM`, structural dissimilarity) against photos. Because view synthesis stores no mass, solid interior boundaries, or collision geometry, reconstructed objects behave like weightless ghost towns. Drag the gray **Gripper** disc into the dashed red ring to watch it clip straight through with `0 N` contact force.",
      tryPrompt:
        "Drag the **Gripper** handle into the dashed circle around the splat cloud and observe `0 N (Ghost)` clipping.",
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
        prompt: "Drag the Gripper probe inside the splat cloud to observe Ghost Town pass-through (0 N)",
        check: (sim, params) =>
          String(params.mode ?? "sim2") === "sim2" &&
          !Boolean(params.physicsCoupled) &&
          sim.lastContact.inContact,
        progressText: (sim) =>
          sim.lastContact.inContact
            ? "Clipping inside cloud · F = 0 N (Ghost Town ✓)"
            : "Drag Gripper into the splat cluster",
        insight:
          "Pure photometric loss learns appearance without inside/outside surface geometry, mass, or contact normal forces."
      },
      takeaway:
        "Unconstrained 3DGS scenes are visual ghost towns because photometric loss encodes no collision geometry or contact forces.",
      whyExplanation:
        "Pushing the gripper straight through the cluster with zero contact force exposed why standard 3DGS scenes behave like visual ghost towns. Photometric training teaches a model how objects look from camera angles, not that they have mass, solid boundaries, or collision responses.",
      formalization: {
        label: "Photometric-Only Radiance Field",
        formula:
          "\\mathcal{L}_{\\text{3DGS}} = (1 - \\lambda)\\mathcal{L}_1 + \\lambda\\mathcal{L}_{\\text{D-SSIM}}, \\qquad \\mathbf{F}_{\\text{contact}} = \\mathbf{0}",
        note: "Without rigid or continuum collision proxies, simulated robot end-effectors experience zero normal impulse on overlap [@kerbl2023; @robot3dgs2026].",
        citations: ["kerbl2023", "robot3dgs2026"]
      }
    },
    {
      id: "sim2-newton",
      title: "Simulation 2.0: Velocity-Verlet + Newton Coupling",
      body: "To close the Simulation 2.0 loop, we bind the splat cluster to a rigid collision proxy driven by a damped **Velocity-Verlet** integrator (updating position and velocity from Newton contact forces). Pushing that green boundary advances `(R_t, t_t)` and shifts every Gaussian mean, covariance, and the bottom scanline live. Enable **Physics Coupling** and shove the cluster.",
      tryPrompt:
        "Toggle **Physics Coupling** to **Robot-Aligned + Newton** and push the splat cluster with the **Gripper** handle.",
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
        prompt: "Enable Robot-Aligned + Newton coupling and push the splat cloud with the Gripper",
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
          "Rigid-body contact impulses displace the proxy and transform every bound Gaussian mean and covariance synchronously."
      },
      takeaway:
        "Simulation 2.0 binds Gaussian splats to Newton/Warp collision proxies so physical contact drives visual updates synchronously.",
      whyExplanation:
        "Enabling Newton coupling linked the splat cluster to a rigid-body proxy so physical contact pushes both the geometry and the rendered camera scanline together. This closed-loop coupling turns static visual captures into interactive Simulation 2.0 environments where robots can safely practice contact-rich manipulation.",
      formalization: {
        label: "Robot-Aligned 3DGS Rigid Coupling",
        formula:
          "\\boldsymbol{\\mu}_t = R_t\\boldsymbol{\\mu}_0 + \\mathbf{t}_t, \\qquad \\Sigma_t = R_t\\Sigma_0 R_t^\\top",
        note: "Damped Velocity-Verlet contact impulses advance $(R_t, \\mathbf{t}_t)$ so the radiance field and collision proxy never drift apart [@robot3dgs2026].",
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
        "Why does 3D Gaussian Splatting optimize Σ = R S Sᵀ Rᵀ (rotation matrix R and positive diagonal scales s_i > 0) instead of updating all 9 entries of Σ directly?",
      options: [
        "Direct updates only work for perfectly spherical splats.",
        "The factorization guarantees Σ stays symmetric and positive-definite (det Σ > 0) on every unconstrained gradient step.",
        "It eliminates the need to sort splats by depth during rendering.",
        "It forces opacity α = 1.0 for every background pixel."
      ],
      correctIndex: 1,
      hint: "Compute det(R S Sᵀ Rᵀ) when R is orthogonal and every diagonal entry s_i > 0.",
      explanation:
        "Because orthogonal R has det(R) = 1 and positive scales give det(S) > 0, det(Σ) = (s₁ s₂ s₃)² stays strictly positive without projection constraints.",
      presetPatch: { mode: "ewa", scaleMajor: 0.9, rotationDeg: -22, opacity: 0.8, physicsCoupled: true },
      visibleLayers: ["splats"],
      camera: { scale: 1.14, nx: 0.52, ny: 0.48 }
    },
    {
      id: "lab42-q2",
      kicker: "Concept Check",
      title: "Front-to-Back Transmittance Attenuation",
      question:
        "Suppose two aligned splats sit in front of a ray with projected opacities α'₁ = 0.80 (closer) and α'₂ = 0.50 (farther). How much transmittance T₂ reaches the second splat?",
      options: [
        "T₂ = 0.80, equal to the front splat's opacity.",
        "T₂ = 0.50, independent of any closer splats.",
        "T₂ = 0.20, because the closer splat blocks 80% of incoming light via (1 - 0.80).",
        "T₂ = 1.00, because splats add light without blocking background color."
      ],
      correctIndex: 2,
      hint: "Evaluate T₂ = ∏_{j<2} (1 - α'ⱼ) = (1 - α'₁).",
      explanation:
        "Only 1 - 0.80 = 0.20 (20%) of remaining light passes behind the front splat, which is why alpha compositing requires strict front-to-back depth sorting.",
      presetPatch: { mode: "ewa", scaleMajor: 0.75, rotationDeg: -28, opacity: 0.8, physicsCoupled: true },
      visibleLayers: ["splats", "scanline"],
      camera: { scale: 1.1, nx: 0.5, ny: 0.55 }
    },
    {
      id: "lab42-q3",
      kicker: "Concept Check",
      title: "Why Vanilla 3DGS Is a Ghost Town",
      question:
        "Why does a robot gripper slice straight through an object inside a vanilla 3DGS capture with zero contact force?",
      options: [
        "EWA projection multiplies object mass by zero when opacity drops below 1.0.",
        "Velocity-Verlet integration cancels all gravity forces on RGB images.",
        "Quaternions prevent solid objects from having flat faces.",
        "Photometric loss (L1 + D-SSIM) trains only visual appearance and stores no physical mass, solid surface boundary, or collision proxy."
      ],
      correctIndex: 3,
      hint: "Ask what quantities appear inside the vanilla 3DGS training loss formula.",
      explanation:
        "Standard 3DGS reconstructs radiance fields from pixel error alone; without coupling to a collision proxy and physics solver, F_contact is identically zero.",
      presetPatch: { mode: "sim2", scaleMajor: 0.7, rotationDeg: -20, opacity: 0.85, physicsCoupled: false },
      visibleLayers: ["splats", "physics"],
      camera: { scale: 1.12, nx: 0.52, ny: 0.48 }
    },
    {
      id: "lab42-q4",
      kicker: "Concept Check",
      title: "Transforming Coupled Splats During Rigid Motion",
      question:
        "When a Newton/Warp rigid collision proxy rotates by R_t and translates by t_t after a robot push, how must each bound Gaussian splat update so visuals stay aligned?",
      options: [
        "Update mean μ_t = R_t μ_0 + t_t and covariance Σ_t = R_t Σ_0 R_tᵀ synchronously.",
        "Translate mean μ_t only while leaving covariance Σ_0 frozen in world axes.",
        "Re-train 3DGS from scratch after every millisecond contact step.",
        "Invert opacity α to zero while contact force exceeds 10 N."
      ],
      correctIndex: 0,
      hint: "Recall how a rotated ellipsoid's covariance transforms under orthogonal matrix R_t.",
      explanation:
        "Applying the rigid transform to both the splat center and covariance keeps elongated ellipsoids aligned cleanly with the pushed object body.",
      presetPatch: { mode: "sim2", scaleMajor: 0.7, rotationDeg: -20, opacity: 0.85, physicsCoupled: true },
      visibleLayers: ["splats", "physics", "scanline"],
      camera: { scale: 1.08, nx: 0.5, ny: 0.52 }
    },
    {
      id: "lab42-q5",
      kicker: "Concept Check",
      title: "Role of the EWA Perspective Jacobian J",
      question:
        "In Σ' = J W Σ Wᵀ Jᵀ, what role does the matrix J perform?",
      options: [
        "It stores spherical harmonics color coefficients per splat.",
        "It linearizes perspective camera projection locally so a 3D ellipsoid maps onto a 2D elliptical Gaussian footprint on screen.",
        "It prevents robot grippers from penetrating solid objects.",
        "It enforces unit determinant on the rigid collision proxy."
      ],
      correctIndex: 1,
      hint: "Compare W (world-to-camera rigid transform) with J (projection onto 2D image coordinates).",
      explanation:
        "W transforms a 3D splat into camera space, and the first-order affine Jacobian J projects that 3D covariance into a 2D screen ellipse for fast tile rasterization.",
      presetPatch: { mode: "ewa", scaleMajor: 0.85, rotationDeg: -30, opacity: 0.85, physicsCoupled: true },
      visibleLayers: ["splats", "scanline"],
      camera: { scale: 1.12, nx: 0.5, ny: 0.54 }
    }
  ],
  diveDeeper: [
    {
      id: "dd-kerbl-3dgs",
      title: "Kerbl et al. (2023) 3DGS Math & Rasterization",
      category: "theory",
      markdown: "Each primitive stores mean $\\boldsymbol{\\mu}$, quaternion $q \\mapsto R$, scale $\\mathbf{s}$, opacity $\\alpha$, and spherical harmonics color (angular color coefficients for view-dependent shine). Tile-based GPU rasterization sorts $(tile, depth)$ keys via radix sort and blends front-to-back with early termination once $T < 10^{-4}$.",
      formula: "\\Sigma = R S S^\\top R^\\top, \\qquad \\Sigma' = J W \\Sigma W^\\top J^\\top",
      citations: ["kerbl2023"]
    },
    {
      id: "dd-ghost-town",
      title: "Why Static 3DGS Is a Ghost Town",
      category: "architecture",
      markdown: "Photometric reconstruction loss $\\mathcal{L}_1 + \\text{D-SSIM}$ optimizes appearance without mass, friction, or signed-distance (inside/outside surface) geometry. Without rigid or continuum MPM (Material Point Method) proxies, simulated robot grippers experience zero contact normal force and pass straight through objects.",
      formula: "\\mathbf{F}_{\\text{vanilla}} = \\mathbf{0} \\quad \\text{(unconstrained radiance field)}"
    },
    {
      id: "dd-robot3dgs",
      title: "Robot-Aligned 3DGS + Newton",
      category: "systems",
      markdown: "Robot3DGS aligns Gaussian clusters with articulated URDF (Unified Robot Description Format) kinematics and Newton/Warp contact solvers, propagating rigid transforms $(R_t, \\mathbf{t}_t)$ or deformation gradients $F_t$ to each Gaussian mean and covariance $\\Sigma_t = F_t \\Sigma_0 F_t^\\top$ for closed-loop real-to-sim-to-real policy training.",
      formula: "\\boldsymbol{\\mu}_t = R_t\\boldsymbol{\\mu}_0 + \\mathbf{t}_t, \\qquad \\Sigma_t = R_t\\Sigma_0 R_t^\\top",
      citations: ["robot3dgs2026"]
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
      state.sim.lastContact = contact;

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
