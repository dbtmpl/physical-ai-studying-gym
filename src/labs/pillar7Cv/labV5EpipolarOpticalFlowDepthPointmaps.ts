import React from "react";
import {
  PALETTE,
  clamp,
  computeResponsiveTwoPanels,
  drawArrow,
  drawDragHandle,
  drawPanelFrame,
  isHandleFocused
} from "../../components/canvasPrimitives";
import { computeEpipolarFlowDepthPointmap } from "../../sim/spatialCvCore";
import type {
  DragHandle,
  HudMetric,
  LabDefinition,
  LabInspectorProps,
  LabParams,
  LabRenderState,
  PointerCtx,
  SafeRect
} from "../../types/lab";

export type LabV5View = "epipolar" | "flow" | "ssi" | "dust3r";

export interface LabV5Sim {
  view: LabV5View;
  baselineM: number;
  camYawDeg: number;
  matchNoisePx: number;
  outlierPct: number;
  flowTexture: "edge" | "corner";
  monocularScale: number;
  monocularShift: number;
  lastParamsKey: string;
}

const DEFAULT_PARAMS: LabParams = {
  view: "epipolar",
  baselineM: 0.5,
  camYawDeg: 12,
  matchNoisePx: 0.8,
  outlierPct: 20,
  flowTexture: "corner",
  monocularScale: 1.6,
  monocularShift: 2.2
};

function parseView(raw: unknown): LabV5View {
  const s = String(raw ?? "epipolar");
  if (s === "flow" || s === "ssi" || s === "dust3r") return s;
  return "epipolar";
}

function buildParamsKey(p: Omit<LabV5Sim, "lastParamsKey">): string {
  return [
    p.view,
    p.baselineM.toFixed(2),
    Math.round(p.camYawDeg),
    p.matchNoisePx.toFixed(2),
    Math.round(p.outlierPct),
    p.flowTexture,
    p.monocularScale.toFixed(2),
    p.monocularShift.toFixed(2)
  ].join("|");
}

function toSimParams(params: LabParams): LabV5Sim {
  const view = parseView(params.view);
  const baselineM = clamp(Number(params.baselineM ?? 0.5), 0.05, 5.0);
  const camYawDeg = clamp(Math.round(Number(params.camYawDeg ?? 12)), -45, 45);
  const matchNoisePx = clamp(Number(params.matchNoisePx ?? 0.8), 0.0, 5.0);
  const outlierPct = clamp(Math.round(Number(params.outlierPct ?? 20)), 0, 70);
  const flowTexture: "edge" | "corner" =
    String(params.flowTexture ?? "corner") === "edge" ? "edge" : "corner";
  const monocularScale = clamp(Number(params.monocularScale ?? 1.6), 0.3, 3.0);
  const monocularShift = clamp(Number(params.monocularShift ?? 2.2), -5.0, 8.0);
  const core = {
    view,
    baselineM,
    camYawDeg,
    matchNoisePx,
    outlierPct,
    flowTexture,
    monocularScale,
    monocularShift
  };
  return { ...core, lastParamsKey: buildParamsKey(core) };
}

function syncSimWithParams(sim: LabV5Sim, params: LabParams): void {
  const next = toSimParams(params);
  if (sim.lastParamsKey !== next.lastParamsKey) {
    Object.assign(sim, next);
  }
}

const LabV5Inspector: React.FC<LabInspectorProps<LabV5Sim>> = ({ params, setParam }) => {
  const p = toSimParams(params);
  return React.createElement(
    "div",
    { style: { display: "flex", flexDirection: "column", gap: "10px", fontSize: "12px" } },
    React.createElement(
      "div",
      { style: { display: "grid", gridTemplateColumns: "1fr 1fr", gap: "6px" } },
      [
        { key: "epipolar", label: "Epipolar" },
        { key: "flow", label: "Optical Flow" },
        { key: "ssi", label: "Monocular SSI" },
        { key: "dust3r", label: "DUSt3R 3D" }
      ].map((v) =>
        React.createElement(
          "button",
          {
            key: v.key,
            onClick: () => setParam("view", v.key),
            style: {
              padding: "6px 8px",
              borderRadius: "6px",
              fontSize: "11px",
              fontWeight: 600,
              cursor: "pointer",
              background: p.view === v.key ? PALETTE.blue : PALETTE.soft,
              color: p.view === v.key ? "#ffffff" : PALETTE.ink,
              border: `1px solid ${PALETTE.line}`
            }
          },
          v.label
        )
      )
    ),
    p.view === "epipolar"
      ? React.createElement(
          "div",
          { style: { display: "flex", flexDirection: "column", gap: "8px" } },
          React.createElement(
            "div",
            null,
            React.createElement(
              "label",
              { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } },
              `Stereo Baseline: ${p.baselineM.toFixed(2)} m`
            ),
            React.createElement("input", {
              type: "range",
              min: 0.05,
              max: 5.0,
              step: 0.05,
              value: p.baselineM,
              onChange: (e: React.ChangeEvent<HTMLInputElement>) =>
                setParam("baselineM", parseFloat(e.target.value)),
              style: { width: "100%" }
            })
          ),
          React.createElement(
            "div",
            null,
            React.createElement(
              "label",
              { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } },
              `Match Noise: ${p.matchNoisePx.toFixed(2)} px`
            ),
            React.createElement("input", {
              type: "range",
              min: 0.0,
              max: 5.0,
              step: 0.1,
              value: p.matchNoisePx,
              onChange: (e: React.ChangeEvent<HTMLInputElement>) =>
                setParam("matchNoisePx", parseFloat(e.target.value)),
              style: { width: "100%" }
            })
          ),
          React.createElement(
            "div",
            null,
            React.createElement(
              "label",
              { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } },
              `Outlier Rate: ${p.outlierPct}%`
            ),
            React.createElement("input", {
              type: "range",
              min: 0,
              max: 70,
              step: 5,
              value: p.outlierPct,
              onChange: (e: React.ChangeEvent<HTMLInputElement>) =>
                setParam("outlierPct", parseInt(e.target.value, 10)),
              style: { width: "100%" }
            })
          )
        )
      : p.view === "flow"
        ? React.createElement(
            "div",
            { style: { display: "flex", gap: "6px" } },
            [
              { key: "edge", label: "1D Edge Patch" },
              { key: "corner", label: "2D Corner Patch" }
            ].map((t) =>
              React.createElement(
                "button",
                {
                  key: t.key,
                  onClick: () => setParam("flowTexture", t.key),
                  style: {
                    flex: 1,
                    padding: "6px 8px",
                    borderRadius: "6px",
                    fontSize: "11px",
                    fontWeight: 600,
                    cursor: "pointer",
                    background: p.flowTexture === t.key ? PALETTE.purple : PALETTE.soft,
                    color: p.flowTexture === t.key ? "#ffffff" : PALETTE.ink,
                    border: `1px solid ${PALETTE.line}`
                  }
                },
                t.label
              )
            )
          )
        : p.view === "ssi"
          ? React.createElement(
              "div",
              { style: { display: "flex", flexDirection: "column", gap: "8px" } },
              React.createElement(
                "div",
                null,
                React.createElement(
                  "label",
                  { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } },
                  `Depth Scale: ${p.monocularScale.toFixed(2)}x`
                ),
                React.createElement("input", {
                  type: "range",
                  min: 0.3,
                  max: 3.0,
                  step: 0.1,
                  value: p.monocularScale,
                  onChange: (e: React.ChangeEvent<HTMLInputElement>) =>
                    setParam("monocularScale", parseFloat(e.target.value)),
                  style: { width: "100%" }
                })
              ),
              React.createElement(
                "div",
                null,
                React.createElement(
                  "label",
                  { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } },
                  `Depth Shift: ${p.monocularShift.toFixed(1)} m`
                ),
                React.createElement("input", {
                  type: "range",
                  min: -5.0,
                  max: 8.0,
                  step: 0.2,
                  value: p.monocularShift,
                  onChange: (e: React.ChangeEvent<HTMLInputElement>) =>
                    setParam("monocularShift", parseFloat(e.target.value)),
                  style: { width: "100%" }
                })
              )
            )
          : React.createElement(
              "div",
              { style: { display: "flex", flexDirection: "column", gap: "8px" } },
              React.createElement(
                "div",
                null,
                React.createElement(
                  "label",
                  { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } },
                  `Camera Yaw: ${p.camYawDeg} deg`
                ),
                React.createElement("input", {
                  type: "range",
                  min: -45,
                  max: 45,
                  step: 1,
                  value: p.camYawDeg,
                  onChange: (e: React.ChangeEvent<HTMLInputElement>) =>
                    setParam("camYawDeg", parseInt(e.target.value, 10)),
                  style: { width: "100%" }
                })
              ),
              React.createElement(
                "div",
                null,
                React.createElement(
                  "label",
                  { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } },
                  `Stereo Baseline: ${p.baselineM.toFixed(2)} m`
                ),
                React.createElement("input", {
                  type: "range",
                  min: 0.05,
                  max: 5.0,
                  step: 0.05,
                  value: p.baselineM,
                  onChange: (e: React.ChangeEvent<HTMLInputElement>) =>
                    setParam("baselineM", parseFloat(e.target.value)),
                  style: { width: "100%" }
                })
              ),
              React.createElement(
                "div",
                null,
                React.createElement(
                  "label",
                  { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } },
                  `Relative Scale: ${p.monocularScale.toFixed(2)}x`
                ),
                React.createElement("input", {
                  type: "range",
                  min: 0.3,
                  max: 3.0,
                  step: 0.1,
                  value: p.monocularScale,
                  onChange: (e: React.ChangeEvent<HTMLInputElement>) =>
                    setParam("monocularScale", parseFloat(e.target.value)),
                  style: { width: "100%" }
                })
              )
            )
  );
};

export const labV5EpipolarOpticalFlowDepthPointmaps: LabDefinition<LabV5Sim> = {
  slug: "epipolar-geometry-optical-flow-monocular-depth-pointmaps",
  code: "V.5",
  pillarId: "pillar7_cv",
  title: "Epipolar Geometry, Optical Flow, Scale-Invariant Depth & DUSt3R Pointmaps",
  shortTitle: "Epipolar, Flow & DUSt3R",
  subtitle:
    "Explore two-view epipolar triangulation and 8-point RANSAC, the optical flow aperture problem, MiDaS scale-shift-invariant depth alignment, and DUSt3R 3D pointmap regression.",
  tags: ["Spatial CV", "Robotics", "2026 Frontier"],
  previewKind: "epipolar-flow",
  controlsSummary:
    "Switch between Epipolar, Optical Flow, Monocular SSI, and DUSt3R 3D views; tune stereo baseline, yaw, pixel noise, outlier rate, patch texture, and affine depth scale/shift.",
  landmarkPapers: ["ranftl2020midas", "wang2024dust3r"],

  defaultParams: DEFAULT_PARAMS,

  initSim: (params: LabParams): LabV5Sim => toSimParams(params),
  resetSim: (sim: LabV5Sim, params: LabParams) => {
    Object.assign(sim, toSimParams(params));
  },

  presets: [
    {
      id: "narrow-baseline-blowup",
      label: "Narrow Baseline Error",
      description:
        "A tiny 0.15 m stereo baseline causes triangulation depth uncertainty to blow up under sub-pixel match noise.",
      params: {
        view: "epipolar",
        baselineM: 0.15,
        camYawDeg: 12,
        matchNoisePx: 1.5,
        outlierPct: 20,
        flowTexture: "corner",
        monocularScale: 1.6,
        monocularShift: 2.2
      }
    },
    {
      id: "aperture-edge-trap",
      label: "1D Edge Aperture Trap",
      description:
        "Along a straight 1D edge, the structure tensor drops to rank 1 and Lucas-Kanade recovers only normal flow.",
      params: {
        view: "flow",
        baselineM: 0.5,
        camYawDeg: 12,
        matchNoisePx: 0.8,
        outlierPct: 20,
        flowTexture: "edge",
        monocularScale: 1.6,
        monocularShift: 2.2
      }
    },
    {
      id: "midas-ssi-alignment",
      label: "MiDaS Affine Alignment",
      description:
        "Large unknown scale and shift corrupt naive L1 depth error while SSI alignment collapses residuals near zero.",
      params: {
        view: "ssi",
        baselineM: 0.5,
        camYawDeg: 12,
        matchNoisePx: 0.8,
        outlierPct: 20,
        flowTexture: "corner",
        monocularScale: 2.3,
        monocularShift: 4.0
      }
    },
    {
      id: "dust3r-wide-baseline",
      label: "DUSt3R Shared Frame",
      description:
        "Uncalibrated two-view pointmaps fuse into View 1 coordinates via Sim(3) Procrustes alignment across a 30 deg yaw.",
      params: {
        view: "dust3r",
        baselineM: 1.4,
        camYawDeg: 30,
        matchNoisePx: 0.6,
        outlierPct: 15,
        flowTexture: "corner",
        monocularScale: 1.9,
        monocularShift: 1.8
      }
    }
  ],

  controls: [
    {
      kind: "segment",
      key: "view",
      label: "View Mode",
      options: [
        { label: "Epipolar", value: "epipolar" },
        { label: "Optical Flow", value: "flow" },
        { label: "Monocular SSI", value: "ssi" },
        { label: "DUSt3R 3D", value: "dust3r" }
      ]
    },
    {
      kind: "slider",
      key: "baselineM",
      label: "Baseline (m)",
      min: 0.05,
      max: 5.0,
      step: 0.05,
      visibleWhen: (p: LabParams) => {
        const v = String(p.view ?? "epipolar");
        return v === "epipolar" || v === "dust3r";
      }
    },
    {
      kind: "slider",
      key: "matchNoisePx",
      label: "Match Noise (px)",
      min: 0.0,
      max: 5.0,
      step: 0.1,
      visibleWhen: (p: LabParams) => String(p.view ?? "epipolar") === "epipolar"
    },
    {
      kind: "slider",
      key: "outlierPct",
      label: "Outlier Rate (%)",
      min: 0,
      max: 70,
      step: 5,
      visibleWhen: (p: LabParams) => String(p.view ?? "epipolar") === "epipolar"
    },
    {
      kind: "segment",
      key: "flowTexture",
      label: "Patch Texture",
      options: [
        { label: "1D Edge", value: "edge" },
        { label: "2D Corner", value: "corner" }
      ],
      visibleWhen: (p: LabParams) => String(p.view ?? "epipolar") === "flow"
    },
    {
      kind: "slider",
      key: "monocularScale",
      label: "Depth Scale",
      min: 0.3,
      max: 3.0,
      step: 0.1,
      visibleWhen: (p: LabParams) => {
        const v = String(p.view ?? "epipolar");
        return v === "ssi" || v === "dust3r";
      }
    },
    {
      kind: "slider",
      key: "monocularShift",
      label: "Depth Shift (m)",
      min: -5.0,
      max: 8.0,
      step: 0.2,
      visibleWhen: (p: LabParams) => String(p.view ?? "epipolar") === "ssi"
    },
    {
      kind: "slider",
      key: "camYawDeg",
      label: "Camera Yaw (deg)",
      min: -45,
      max: 45,
      step: 1,
      visibleWhen: (p: LabParams) => String(p.view ?? "epipolar") === "dust3r"
    }
  ],

  introPages: [
    {
      id: "intro-0-overview",
      kicker: "Big Picture",
      title: "Overview: Epipolar, Flow & DUSt3R",
      body: "Hold a thumb at arm's length and blink alternately between your left and right eyes: your thumb jumps wildly while distant hills barely budge because your eyes sit apart by a **stereo baseline** $B$. In this lab, you will explore how two-camera geometry triangulates 3D depth, why straight edges fool local optical flow, how **MiDaS** learns single-image depth across uncalibrated sensors, and how **DUSt3R** aligns two 3D pointmaps without known camera poses.",
      callout: "Explore two-view epipolar triangulation and 8-point RANSAC, the optical flow aperture problem, MiDaS scale-shift-invariant depth alignment, and DUSt3R 3D pointmap regression.",
      camera: { scale: 1.03 }
    },
    {
      id: "intro-1",
      kicker: "Stereo Triangulation",
      title: "Why Narrow Camera Baselines Amplify Depth Noise",
      body: "When two cameras sit separated by baseline $B$ with focal length $f$, matching pixels $(x_1, x_2)$ obey the bilinear **epipolar constraint** $x_2^{\\top} F x_1 = 0$, governed by the **fundamental matrix** $F$. Triangulated depth noise follows $\\sigma_Z \\approx Z^2\\sigma_{\\text{px}}/(f B)$, where $Z$ is scene range and $\\sigma_{\\text{px}}$ is pixel matching jitter. Quick gut check: doubling range $Z$ quadruples depth error, while halving baseline $B$ doubles it. Because narrow baselines force viewing rays to cross at razor-thin angles, this $1/B$ blowup is a **real geometric physics limit**, not a neural artifact.\n\nOn the left Camera 2 panel, slanted blue **epipolar lines** $l_2 = F x_1$ trace the 1D search line for each Camera 1 ray, while **8-point RANSAC** separates green consensus inliers from red mismatched outliers. On the right panel, the blue $1/B$ curve and orange dot plot depth error versus baseline (`0.60 m` at `B = 0.15 m`). Next, we shrink the camera gap down to consecutive video frames and meet the optical flow aperture problem.",
      callout: "Stereo depth error $\\sigma_Z \\approx Z^2\\sigma_{\\text{px}}/(f B)$ scales quadratically with distance $Z$ and inversely with baseline $B$.",
      manimVideo: {
        src: "manim/labV5_epipolar_plane_triangulation.mp4",
        caption: "The 3D epipolar plane span(O₁, O₂, P) locks stereo matching onto a 1D epipolar line l₂ = F·x₁, while shrinking baseline B stretches the ray-intersection depth diamond as Z² / (f·B)."
      },
      presetPatch: {
        view: "epipolar",
        baselineM: 0.15,
        matchNoisePx: 1.5,
        outlierPct: 20,
        camYawDeg: 12
      }
    },
    {
      id: "intro-2",
      kicker: "Optical Flow",
      title: "1D Edges Trigger the Aperture Problem",
      body: "Slide 1 triangulated 3D depth across cameras separated in space. Now shrink that gap to one camera recording consecutive video frames milliseconds apart: estimating each pixel's 2D velocity $(u, v)$ yields **optical flow**. Assuming pixel brightness stays steady across tiny steps gives one scalar equation per pixel: $I_x u + I_y v + I_t = 0$, where $I_x, I_y$ are spatial slopes and $I_t$ is temporal change. Because one equation cannot solve two unknowns, **Lucas-Kanade** pools a $5 \\times 5$ patch $W$ into the $2 \\times 2$ **structure tensor** $M = \\sum_W \\nabla I \\nabla I^{\\top}$ and solves $M \\mathbf{v} = -\\sum_W I_t \\nabla I$.\n\nPeering at a spinning barber pole through a tiny keyhole makes diagonal stripe motion look purely vertical. Vision calls that the **aperture problem**, a real local observability limit rather than a solver bug. On the left $5 \\times 5$ patch, a straight vertical 1D edge slides diagonally at green true velocity `(1.50, 1.00)`. Quick gut check: since brightness never changes vertically ($I_y = 0$), the right structure tensor drops to rank `1` ($\\lambda_1 = 1.745, \\lambda_2 = 0.000$), locking blue Lucas-Kanade onto horizontal normal flow `(1.50, 0.00)` along the dashed orange ambiguity line. Next, we ask what survives from a single photo alone.",
      callout: "Local Lucas-Kanade flow is uniquely invertible only at 2D corners where both eigenvalues of $M = \\sum_W \\nabla I \\nabla I^{\\top}$ are large.",
      presetPatch: { view: "flow", flowTexture: "edge" }
    },
    {
      id: "intro-3",
      kicker: "Monocular Depth",
      title: "Single-Image Depth Carries Unknown Scale and Shift",
      body: "Slides 1 and 2 extracted depth and motion from image pairs, yet robots often see only a single monocular photo. Without metric cues, a close toy car projects identically to a distant full-size sedan (**perspective gauge ambiguity**). Worse, public depth datasets from stereo rigs, LiDAR, and structured light use incompatible global scales and zero offsets.\n\n**MiDaS** trains one shared monocular backbone across all those sensors using **Scale-and-Shift-Invariant (SSI) loss**: $\\mathcal{L}_{\\text{SSI}}(\\hat{d}, d^*) = \\min_{s, t} \\frac{1}{M}\\sum_{i=1}^{M} |(s\\,\\hat{d}_i + t) - d_i^*|$. Before scoring error, it solves per-image optimal scale $s^*$ and shift $t^*$ to line up the prediction with ground truth. Quick gut check: doubling every predicted depth and adding `+3 m` blows up Naive L1 loss, yet leaves SSI loss at `0` because relative 3D shape never changed.\n\nOn the left depth profile (Depth Scale `1.8x`, Depth Shift `2.6 m`), red dashed raw predictions float far above green ground truth, driving Naive L1 to `5.58 m` on the right bars (`8.85 m` at `2.3x` and `4.0 m`), while blue SSI-aligned depth hugs ground truth at `0.007 m`. The tradeoff is that raw SSI outputs need metric anchoring by LiDAR, stereo, or camera height before grasping. Next, we see how DUSt3R unifies two-view 3D without pre-calibration.",
      callout: "MiDaS aligns per-image affine $(s^*, t^*)$ before scoring shape error so one backbone trains cleanly across incompatible depth sensors.",
      presetPatch: { view: "ssi", monocularScale: 1.8, monocularShift: 2.6 }
    },
    {
      id: "intro-4",
      kicker: "Shared-Frame 3D",
      title: "DUSt3R Regresses Pointmaps Without Known Extrinsics",
      body: "Slides 1 through 3 tackled epipolar matching, optical flow, and monocular depth one by one. Traditional 3D pipelines chain calibration, matching, RANSAC, and triangulation in sequence, so a single early glitch ruins the whole map. Connecting toward active multi-view perception ([Lab V.4](#lab=generative-perception-active-eig-world-eval)), **DUSt3R** collapses that fragile cascade by regressing dense 3D **pointmaps** $X_1, X_2$ for both images directly inside View 1's coordinate frame, with no known camera extrinsics.\n\nBecause uncalibrated image pairs still carry an unknown global scale factor, closed-form **Sim(3) Procrustes alignment** recovers positive scale $s^*$, `SO(3)` rotation $R^*$ ([Lab 4.4](#lab=so3-quaternions-lie-algebra)), and translation $t^*$ in one shot: $s^*, R^*, t^* = \\arg\\min_{s>0, R \\in SO(3), t} \\sum_i \\|s R X_{2,i} + t - X_{1,i}\\|_2^2$.\n\nOn the left top-down $(X, Z)$ map in **DUSt3R 3D** view, Camera 1 (blue dot) and Camera 2 (orange dot with yaw arrow) observe shared scene points. Closed-form Horn quaternion alignment locks orange View 2 crosses straight onto blue View 1 circles with RMSE below `0.01 m`. Next, you will put all four geometric mechanisms to the test directly.",
      callout: "Regressing both views in View 1 coordinates reduces uncalibrated two-view registration to closed-form Sim(3) Procrustes alignment.",
      presetPatch: { view: "dust3r", baselineM: 1.2, camYawDeg: 18, monocularScale: 1.6 }
    }
  ],

  steps: [
    {
      id: "step-1",
      title: "Falsify Outlier-Only Depth Error in Stereo Triangulation",
      body: "Slide 1 derived the geometric triangulation law $\\sigma_Z \\approx Z^2\\sigma_{\\text{px}}/(f B)$ on the **Epipolar** view. On the left Camera 2 image, blue epipolar lines $l_2 = F x_1$ guide 8-point RANSAC as it separates green consensus inliers from `25%` red outlier mismatches. On the right panel, at `0.25 m` camera separation and `1.4 px` matching jitter, theoretical triangulation uncertainty sits high up the blue $1/B$ curve at $\\sigma_Z = 0.41\\text{ m}$.\n\nA teammate sees the red squares and blames the `25%` outlier rate for the poor `0.41 m` depth accuracy, insisting that lowering outlier contamination alone will drop theoretical depth uncertainty $\\sigma_Z$ below `0.08 m`. Test that claim in the Epipolar view and find the physical stereo geometry regime that genuinely drives $\\sigma_Z$ below `0.08 m`.",
      tryPrompt: "Falsify the outlier-blame claim in the Epipolar view by reaching a stereo geometry regime where theoretical depth uncertainty $\\sigma_Z$ drops below `0.08 m`.",
      presetPatch: {
        view: "epipolar",
        baselineM: 0.25,
        camYawDeg: 12,
        matchNoisePx: 1.4,
        outlierPct: 25
      },
      visibleControls: ["view", "baselineM", "matchNoisePx", "outlierPct"],
      focusHandles: ["sim-handle"],
      takeaway: "RANSAC removes mismatched outliers, but collapsing geometric triangulation error $\\sigma_Z \\approx Z^2\\sigma_{\\text{px}}/(f B)$ requires a wider physical stereo baseline $B$.",
      whyExplanation: "You just refuted the outlier-blame claim and isolated the real ray-intersection physics. Because 8-point RANSAC already filters gross red outliers out of the consensus set, changing outlier rate does not alter the inlier triangulation law $\\sigma_Z \\approx Z^2\\sigma_{\\text{px}}/(f B)$. At `B = 0.25 m`, viewing rays meet nearly parallel so `1.4 px` matching jitter slides the triangulated intersection by `0.41 m`. Separating the cameras to $B \\ge 1.5\\text{ m}$ widens the intersection angle and cuts $\\sigma_Z$ by $6\\times$ down below `0.07 m`, at the hardware tradeoff of larger stereo rig footprint and narrower near-field overlap.",
      goal: {
        prompt: "Falsify the outlier-blame claim by reaching a stereo geometry regime where theoretical depth uncertainty $\\sigma_Z$ falls below `0.08 m`.",
        hint: "Once RANSAC rejects gross mismatches, which physical parameter in the denominator of $\\sigma_Z \\approx Z^2\\sigma_{\\text{px}}/(f B)$ directly widens the ray intersection angle?",
        check: (sim: LabV5Sim) => sim.view === "epipolar" && sim.baselineM >= 1.5,
        progressText: (sim: LabV5Sim) => `Baseline = ${sim.baselineM.toFixed(2)} m`
      },
      formalization: {
        label: "Epipolar Constraint & Triangulation Uncertainty",
        formula: "x_2^{\\top} F x_1 = 0, \\qquad \\sigma_Z \\approx \\frac{Z^2 \\,\\sigma_{\\text{px}}}{f\\,B}",
        citations: ["barfoot2017"]
      },
      microCheck: {
        question: "A stereo rig has fixed focal length $f$ and matching jitter $\\sigma_{\\text{px}}$. When a pedestrian moves twice as far away (range $Z$ doubles from `10 m` to `20 m`), how much wider must baseline $B$ grow to hold triangulation depth error $\\sigma_Z$ unchanged?",
        options: [
          "Twice as wide ($2\\times$), because depth error grows linearly with distance $Z$.",
          "Unchanged, because 8-point RANSAC removes any extra depth uncertainty at longer range.",
          "Four times as wide ($4\\times$), because $\\sigma_Z \\approx Z^2\\sigma_{\\text{px}}/(f B)$ grows quadratically with $Z$ and inversely with $B$.",
          "Half as wide ($0.5\\times$), because distant objects have smaller pixel disparity."
        ],
        correctIndex: 2,
        hint: "If you substitute $2Z$ into $Z^2 / B$, by what factor must $B$ grow to keep the ratio unchanged?",
        explanation: "Because triangulation uncertainty scales as $Z^2 / B$, doubling distance $Z$ quadruples the numerator $Z^2$. Keeping $\\sigma_Z$ constant therefore requires quadrupling the stereo baseline $B$."
      }
    },
    {
      id: "step-2",
      title: "Cure the Rank-1 Optical Flow Aperture Ambiguity",
      body: "Step 1 solved wide-baseline triangulation; now in the **Optical Flow** view, the left $5 \\times 5$ patch shows a straight vertical 1D edge sliding diagonally at green true velocity `(1.50, 1.00)`. Yet blue Lucas-Kanade arrows report only horizontal flow `(1.50, 0.00)`, while the right structure tensor $M$ collapses to rank `1` ($\\lambda_1 = 1.745, \\lambda_2 = 0.000$) along the dashed orange ambiguity line.\n\nA student inspects the missed vertical velocity and assumes it is a numerical solver bug because the edge glides smoothly across the window. Test what local image texture geometry removes the rank-1 nullspace so both eigenvalues become substantial and Lucas-Kanade recovers the exact full velocity `(1.50, 1.00)`.",
      tryPrompt: "In the Optical Flow view, eliminate the rank-1 aperture ambiguity so both structure-tensor eigenvalues become nonzero and Lucas-Kanade recovers full velocity `(1.50, 1.00)`.",
      presetPatch: { view: "flow", flowTexture: "edge" },
      bridgePages: [
        {
          id: "bridge-v5-2",
          kicker: "Small-Baseline Motion",
          title: "From Wide-Baseline Geometry to Pixel-Level Optical Flow",
          body: "Step 1 separated two cameras by meters to triangulate 3D range. Shrinking that gap to consecutive video frames milliseconds apart shifts the problem to local **optical flow**: estimating 2D velocity $(u, v)$ from brightness constancy $I_x u + I_y v + I_t = 0$.\n\nBecause each pixel gives only one scalar equation in two unknowns, Lucas-Kanade pools gradients across a local window into the $2 \\times 2$ structure tensor $M = \\sum_W \\nabla I \\nabla I^{\\top}$. Next, you will test why a straight 1D edge hides tangential velocity and what local texture geometry makes $M$ invertible.",
          callout: "Modern dense optical flow networks like RAFT resolve flat and edge ambiguities globally via all-pairs correlation volumes."
        }
      ],
      visibleControls: ["view", "flowTexture"],
      focusHandles: ["sim-handle"],
      takeaway: "A 2D corner supplies orthogonal intensity gradients that lift the structure tensor $M$ to full rank `2`, curing the local aperture problem.",
      whyExplanation: "You just proved that missing vertical velocity on a vertical edge is a real geometric rank-1 observability limit, not a solver bug. Because $I_y = 0$ across a vertical edge, every pixel equation $I_x u + 0 \\cdot v + I_t = 0$ leaves $v$ completely unconstrained, giving $\\lambda_2 = 0$ and returning only minimum-norm normal flow `(1.50, 0.00)`. Introducing a 2D corner adds perpendicular vertical gradients $I_y \\neq 0$, raising $\\lambda_2$ from `0.000` to `0.517` so two orthogonal constraint lines intersect uniquely at `(1.50, 1.00)`. The practical limit is that local Lucas-Kanade still fails inside textureless walls unless paired with global smoothness or learned correlation volumes like RAFT.",
      goal: {
        prompt: "Eliminate the rank-1 structure-tensor nullspace in Optical Flow view so solved flow matches true velocity `(1.50, 1.00)`.",
        hint: "Why does $M = \\sum_W \\nabla I \\nabla I^{\\top}$ have $\\lambda_2 = 0$ on a vertical 1D edge, and what local texture pattern supplies non-parallel gradients in both $x$ and $y$?",
        check: (sim: LabV5Sim) => sim.view === "flow" && sim.flowTexture === "corner",
        progressText: (sim: LabV5Sim) => `Texture = ${sim.flowTexture === "corner" ? "2D Corner" : "1D Edge"}`
      },
      formalization: {
        label: "Lucas-Kanade Structure Tensor & Brightness Constancy",
        formula: "M = \\sum_{(x,y) \\in W} \\begin{bmatrix} I_x^2 & I_x I_y \\\\ I_x I_y & I_y^2 \\end{bmatrix}, \\qquad I_x u + I_y v + I_t = 0",
        citations: ["barfoot2017"]
      },
      microCheck: {
        question: "A KLT visual-odometry tracker evaluates structure-tensor eigenvalues $(\\lambda_1, \\lambda_2)$ on three image patches: Patch A `(0.002, 0.001)`, Patch B `(1.80, 0.0001)`, and Patch C `(1.20, 0.55)`. Which patch satisfies the Shi-Tomasi criterion for stable 2D velocity tracking?",
        options: [
          "Patch A, because tiny eigenvalues minimize the determinant and prevent gradient overflow.",
          "Patch B, because maximizing the condition ratio $\\lambda_1 / \\lambda_2$ sharpens directional flow.",
          "Patch C, because a large smaller eigenvalue $\\lambda_{\\min} = 0.55$ guarantees a well-conditioned rank-2 matrix $M$ invertible in both $u$ and $v$.",
          "Both Patch B and Patch C equally, because both have $\\lambda_1 > 1.0$."
        ],
        correctIndex: 2,
        hint: "For a $2 \\times 2$ linear system $M \\mathbf{v} = \\mathbf{b}$, which eigenvalue controls worst-case noise amplification under $M^{-1}$?",
        explanation: "Patch A is a flat textureless region (both eigenvalues near zero), Patch B is a 1D edge ($\\lambda_2 \\approx 0$, rank-1 aperture ambiguity), and only Patch C has a large $\\lambda_{\\min} = 0.55$ (Shi-Tomasi corner criterion) for well-conditioned 2D flow recovery."
      }
    },
    {
      id: "step-3",
      title: "Falsify Naive L1 Robustness Under Affine Gauge Shift",
      body: "Steps 1 and 2 relied on matching across frame pairs; now in the **Monocular SSI** view, the left depth profile plots green ground truth against red dashed raw monocular predictions and blue SSI-aligned predictions across a 12-point slice. At the neutral starting calibration (`1.00x` scale, `0.0 m` shift), all three curves overlap with Naive L1 (`0.01 m`) and SSI L1 (`0.007 m`) nearly identical.\n\nAn engineer sees those matching bars and argues that if a monocular model predicts accurate relative 3D shape, Naive L1 loss stays well-behaved even when training mixes uncalibrated sensors with positive scale stretches and additive depth offsets. Falsify that argument by creating a severe positive affine gauge mismatch where Naive L1 climbs past `6.5 m` while SSI L1 stays pinned below `0.02 m`.",
      tryPrompt: "Falsify the engineer's argument in the Monocular SSI view by creating a severe positive affine gauge mismatch where Naive L1 exceeds `6.5 m` while SSI L1 stays below `0.02 m`.",
      presetPatch: { view: "ssi", monocularScale: 1.0, monocularShift: 0.0 },
      bridgePages: [
        {
          id: "bridge-v5-3",
          kicker: "Single-View Depth",
          title: "When Only One Image Is Available, Metric Scale Disappears",
          body: "Stereo triangulation and optical flow both relied on two views to compare rays or track motion. From a single monocular photo, absolute metric scale disappears, and real training corpora mix sensors outputting disparity, inverse depth, and uncalibrated ranges with incompatible scales and zero offsets.\n\n**MiDaS** resolves cross-dataset incompatibility via **Scale-and-Shift-Invariant (SSI) loss**, fitting optimal per-image $(s^*, t^*)$ before measuring shape residuals. Next, you will test how strongly affine gauge mismatches separate Naive L1 error from MiDaS SSI error.",
          callout: "MiDaS aligns optimal per-image affine scale and shift before evaluating structural depth error."
        }
      ],
      visibleControls: ["view", "monocularScale", "monocularShift"],
      focusHandles: ["sim-handle"],
      takeaway: "MiDaS SSI alignment cancels arbitrary affine scale and shift distortions, isolating true relative 3D shape across heterogeneous depth datasets.",
      whyExplanation: "You just refuted the naive-L1 claim on uncalibrated depth datasets. When raw predictions follow $\\hat{d} = a\\,d^* + b + \\epsilon$ with stretch $a \\ge 2.0$ and offset $b \\ge 3.0\\text{ m}$, the underlying 3D scene shape is unchanged, yet Naive L1 explodes past `6.7 m` because it penalizes harmless unit differences directly. Solving the $2 \\times 2$ least-squares normal equations for $(s^*, t^*)$ recovers $s^* \\approx 1/a$ and $t^* \\approx -b/a$, collapsing SSI L1 back to the `0.007 m` intrinsic noise floor. The honest tradeoff is that SSI-trained networks output affine-invariant depth and need metric anchoring (LiDAR, stereo, or camera height) for physical grasping.",
      goal: {
        prompt: "Falsify the naive-L1 claim with a strong positive affine stretch and offset driving Naive L1 past `6.5 m` while SSI L1 stays below `0.02 m`.",
        hint: "When predictions obey $\\hat{d} = a\\,d^* + b$, how do raising both multiplicative stretch $a$ and additive offset $b$ affect $|\\hat{d} - d^*|$ versus $\\min_{s,t} |(s\\hat{d} + t) - d^*|$?",
        check: (sim: LabV5Sim) =>
          sim.view === "ssi" && sim.monocularScale >= 2.0 && sim.monocularShift >= 3.0,
        progressText: (sim: LabV5Sim) =>
          `Scale = ${sim.monocularScale.toFixed(2)}x, Shift = ${sim.monocularShift.toFixed(1)} m`
      },
      formalization: {
        label: "MiDaS Scale-and-Shift-Invariant (SSI) Loss",
        formula: "\\mathcal{L}_{\\text{SSI}}(\\hat{d}, d^*) = \\min_{s, t} \\frac{1}{M} \\sum_{i=1}^{M} \\left| (s\\,\\hat{d}_i + t) - d_i^* \\right|",
        citations: ["ranftl2020midas"]
      },
      microCheck: {
        question: "A manipulation robot runs a monocular depth network trained exclusively with MiDaS SSI loss and gets razor-sharp object silhouettes (`0.007 m` SSI error). Why can the robot still crash its gripper into the table if it feeds raw network outputs directly into an inverse-kinematics reach controller?",
        options: [
          "SSI loss blurs foreground object boundaries whenever depth exceeds `2.0 m`.",
          "Because $\\mathcal{L}_{\\text{SSI}}$ is strictly invariant to positive scale $s$ and shift $t$, the network's raw predictions preserve relative ordering up to an unknown per-frame affine gauge $(s, t)$ that must be anchored to absolute meters.",
          "MiDaS predicts optical flow velocity $(u, v)$ instead of scalar depth values.",
          "SSI loss forces every depth prediction to have zero mean and negative values for close objects."
        ],
        correctIndex: 1,
        hint: "If $\\hat{d}$ and $2\\hat{d} + 3$ receive the exact same zero SSI loss, what physical quantity is left unconstrained in raw predictions?",
        explanation: "Affine invariance lets MiDaS pool uncalibrated datasets without unit conflicts, at the tradeoff that raw outputs are determined only up to an unknown global $(s, t)$ and require metric anchoring (stereo, sparse LiDAR, or known camera intrinsics/height) before metric control."
      }
    },
    {
      id: "step-4",
      title: "Stress-Test DUSt3R Sim(3) Alignment Under Wide Yaw",
      body: "Step 3 isolated relative single-view shape; now in the **DUSt3R 3D** view, the left top-down $(X, Z)$ map shows Camera 1 (blue dot) and Camera 2 (orange dot with yaw arrow) observing shared 3D points. DUSt3R regresses both views as dense pointmaps in View 1's coordinate frame and aligns View 2 orange crosses onto View 1 blue circles using closed-form **Sim(3) Horn quaternion Procrustes** recovery.\n\nAt the gentle starting `8`-degree yaw, aligned pointmap RMSE stays below `0.01 m`. A colleague familiar with small-angle linearized visual odometry claims that uncalibrated pointmap registration will break down and spike RMSE once Camera 2 turns to a wide oblique yaw ($\\ge 25^\\circ$ left or right). Stress-test that claim in DUSt3R 3D view and inspect the resulting alignment RMSE.",
      tryPrompt: "Falsify the small-angle breakdown claim in the DUSt3R 3D view by testing a wide oblique camera yaw (left or right) and checking Sim(3) Procrustes RMSE.",
      presetPatch: {
        view: "dust3r",
        baselineM: 0.6,
        camYawDeg: 8,
        monocularScale: 1.6
      },
      bridgePages: [
        {
          id: "bridge-v5-4",
          kicker: "Pointmap Foundation",
          title: "Unifying Two-View Geometry and Monocular Depth in One Frame",
          body: "Steps 1 through 3 examined wide-baseline epipolar matching, small-baseline optical flow, and single-view SSI depth separately. Chaining them sequentially means a single calibration or matching failure breaks the whole 3D reconstruction.\n\n**DUSt3R** unifies the pipeline by regressing paired 3D pointmaps for both views directly inside View 1's coordinate frame, reducing uncalibrated registration to closed-form **Sim(3) Procrustes alignment** $(s^*, R^*, t^*)$. Next, you will test whether Sim(3) pointmap alignment holds exact even across wide oblique camera yaw.",
          callout: "Expressing both views in View 1 coordinates reduces multi-view registration to closed-form Sim(3) Procrustes alignment."
        }
      ],
      visibleControls: ["view", "baselineM", "camYawDeg", "monocularScale"],
      focusHandles: ["sim-handle"],
      takeaway: "Closed-form Horn/Umeyama Sim(3) Procrustes alignment recovers exact scale, rotation, and translation across arbitrarily large camera yaw angles.",
      whyExplanation: "You just refuted the small-angle breakdown claim on uncalibrated DUSt3R pointmaps. Unlike first-order linearized flow or small-angle approximations that degrade beyond a few degrees, Horn's unit-quaternion eigenvector (or Umeyama's SVD) solves the global non-convex rotation optimization over $SO(3)$ in closed form without iterative linearization, recovering $(s^*, R^*, t^*)$ exactly and keeping pointmap RMSE below `0.01 m` even at $|\\text{yaw}| \\ge 25^\\circ$. The real systems limitation in multi-frame DUSt3R is pairwise quadratic scaling $O(V^2)$ over $V$ images, which global alignment or streaming pointmap models address.",
      goal: {
        prompt: "Falsify the small-angle breakdown claim by testing a wide oblique camera yaw (left or right) while verifying near-zero Sim(3) RMSE.",
        hint: "Unlike linearized small-angle updates, does closed-form Horn/Umeyama Sim(3) optimization over $SO(3)$ degrade as camera yaw moves far from `0` degrees?",
        check: (sim: LabV5Sim) => sim.view === "dust3r" && Math.abs(sim.camYawDeg) >= 25,
        progressText: (sim: LabV5Sim) => `Yaw = ${sim.camYawDeg} deg`
      },
      formalization: {
        label: "DUSt3R Sim(3) Pointmap Alignment",
        formula: "s^*, R^*, t^* = \\arg\\min_{s > 0,\\, R \\in SO(3),\\, t} \\sum_{i=1}^{N} \\left\\| s\\, R\\, X_{2,i} + t - X_{1,i} \\right\\|_2^2",
        citations: ["wang2024dust3r"]
      },
      microCheck: {
        question: "Why does registering two uncalibrated DUSt3R pointmaps require a **Sim(3)** similarity transform $(s, R, t)$ with $s > 0$ rather than a rigid **SE(3)** transform $(R, t)$ alone?",
        options: [
          "Because uncalibrated RGB image pairs have an unobservable global metric scale factor, so independently normalized pairs differ by an unknown positive scale $s > 0$ alongside rotation and translation.",
          "Because rigid `SE(3)` rotations $R \\in SO(3)$ lose orthogonality once camera yaw exceeds `20` degrees.",
          "Because DUSt3R outputs 2D disparity maps rather than 3D $(X, Y, Z)$ pointmaps.",
          "Because `SE(3)` transformations cannot represent translation along the stereo baseline."
        ],
        correctIndex: 0,
        hint: "Connecting Slide 3's monocular gauge ambiguity to Slide 4: what geometric degree of freedom remains unobservable from uncalibrated RGB pairs alone?",
        explanation: "From uncalibrated images without a known baseline or metric sensor, absolute scale is unobservable, so DUSt3R normalizes each pair's pointmaps by mean distance. Registering pairs consistently therefore requires recovering positive scale $s > 0$ via Sim(3)."
      }
    }
  ],

  masteryQuiz: [
    {
      id: "q1",
      title: "Stereo Triangulation Baseline Scaling",
      question: "A warehouse stereo rig widens its baseline $B$ from `0.25 m` to `1.00 m` while simultaneously moving twice as far back from a pallet ($Z$ doubles from `5 m` to `10 m`), holding focal length $f$ and pixel noise $\\sigma_{\\text{px}}$ fixed. How does triangulation depth error $\\sigma_Z \\approx Z^2\\sigma_{\\text{px}}/(f B)$ change?",
      options: [
        "It shrinks by `4x` because the baseline quadrupled.",
        "It stays strictly unchanged, because doubling $Z$ quadruples $Z^2$ in the numerator while quadrupling $B$ multiplies the denominator by the exact same factor of `4`.",
        "It doubles (`2x`), because range error scales linearly with $Z/B$.",
        "It drops to zero because `1.00 m` exceeds the epipolar threshold."
      ],
      correctIndex: 1,
      hint: "How does $(2Z)^2 / (4B)$ compare to the original ratio $Z^2 / B$?",
      explanation: "Plugging $Z' = 2Z$ and $B' = 4B$ into $\\sigma_Z \\approx Z^2 \\sigma_{\\text{px}}/(f B)$ gives $(4 Z^2)/(4 B) = Z^2/B$: the `4x` baseline gain exactly cancels the `4x` quadratic penalty of doubling range."
    },
    {
      id: "q2",
      title: "Aperture Ambiguity Nullspace Geometry",
      question: "A vertical edge ($I_x = 1.0, I_y = 0.0$) moves with true 2D velocity $(u, v) = (1.5, 1.0)$, generating temporal gradient $I_t = -1.5$. Which set of candidate velocities $(u, v)$ satisfies brightness constancy $I_x u + I_y v + I_t = 0$ identically inside that patch?",
      options: [
        "Only the unique vector $(1.5, 1.0)$, because $I_t = -1.5$ pins down both components.",
        "Only the zero vector $(0, 0)$, because $I_y = 0$ forces the structure tensor determinant to vanish.",
        "Every vector $(1.5, v)$ for arbitrary real $v \\in \\mathbb{R}$, forming a vertical constraint line whose minimum-norm pseudoinverse solution is normal flow $(1.5, 0.0)$.",
        "Every vector $(u, 1.0)$ for arbitrary horizontal velocity $u \\in \\mathbb{R}$."
      ],
      correctIndex: 2,
      hint: "When you substitute $I_x = 1.0, I_y = 0.0, I_t = -1.5$ into $I_x u + I_y v + I_t = 0$, which velocity component drops out completely?",
      explanation: "The equation reduces to $1.0\\,u + 0\\,v - 1.5 = 0$, pinning $u = 1.5$ while leaving $v$ completely free. The minimum-norm pseudoinverse sets the unobservable tangential component $v = 0$, returning normal flow $(1.5, 0.0)$."
    },
    {
      id: "q3",
      title: "Sign-Flip Pathology in Naive Affine Alignment",
      question: "In closed-form least-squares SSI alignment $s^* = \\text{Cov}(\\hat{d}, d^*)/\\text{Var}(\\hat{d})$, why do production MiDaS implementations clamp $s^* > 0$ instead of allowing unconstrained real $s^* \\in \\mathbb{R}$?",
      options: [
        "An unconstrained negative $s^* < 0$ would allow a completely inverted depth map (foreground predicted far and background near) to be flipped back to low loss without penalizing the inversion.",
        "Negative scales cause division by zero inside $\\text{Var}(\\hat{d})$.",
        "Depth shifts $t^*$ become imaginary whenever $s^* < 0$.",
        "Clamping $s^* > 0$ automatically converts relative inverse depth into exact metric meters."
      ],
      correctIndex: 0,
      hint: "What happens to $|s\\hat{d} + t - d^*|$ if a model outputs $\\hat{d} = -d^*$ and $s$ is allowed to equal $-1$?",
      explanation: "If negative scales were allowed, $\\hat{d} = -d^*$ (completely inverted depth ordering) would achieve zero loss with $s^* = -1$. Enforcing $s^* > 0$ preserves monotonic near-versus-far depth ordering."
    },
    {
      id: "q4",
      title: "RANSAC Sampling Probability Under Outliers",
      question: "With `50%` gross outlier correspondences ($\\epsilon = 0.50$), why does 8-point RANSAC need far more random trials than a 2-point line fit to guarantee a clean hypothesis?",
      options: [
        "Because 8-point SVD cannot compute eigenvalues when more than `20%` of matches are outliers.",
        "Because each 8-point draw requires solving a nonlinear diffusion SDE.",
        "Because 8-point RANSAC discards half of all inliers on every iteration.",
        "Because all `8` sampled points must be inliers simultaneously, occurring with probability $(1 - \\epsilon)^8 = 0.5^8 \\approx 0.39\\%$ per trial (versus `25%` for 2 points), so required trials grow exponentially with minimal sample size."
      ],
      correctIndex: 3,
      hint: "How does the all-inlier draw probability $(1 - 0.5)^k$ compare for minimal sample size $k = 8$ versus $k = 2$?",
      explanation: "For minimal sample size $k$, the probability of an outlier-free draw is $(1 - \\epsilon)^k$. At $\\epsilon = 0.5$, $(0.5)^8 = 1/256 \\approx 0.39\\%$, requiring over `1,170` trials for `99%` confidence (motivating 5-point calibrated solvers where $(0.5)^5 = 3.1\\%$)."
    },
    {
      id: "q5",
      title: "Umeyama Determinant Guard in Sim(3) Alignment",
      question: "When aligning DUSt3R pointmaps via SVD Procrustes ($\\Sigma_{12} = U D V^{\\top}$), why must the solver enforce $\\det(R^*) = +1$ (using $R^* = U S V^{\\top}$ with $S = \\text{diag}(1, 1, \\det(U V^{\\top}))$) instead of taking $R = U V^{\\top}$ directly?",
      options: [
        "Because $U V^{\\top}$ is never orthogonal unless camera yaw is zero.",
        "Because noisy or near-planar point clouds can produce $\\det(U V^{\\top}) = -1$, which is an improper mirror reflection outside $SO(3)$ rather than a physical 3D camera rotation.",
        "Because setting $\\det(R^*) = +1$ forces the recovered similarity scale $s^*$ to equal `1.0`.",
        "Because $\\det(U V^{\\top}) = -1$ means Camera 1 and Camera 2 have zero stereo baseline."
      ],
      correctIndex: 1,
      hint: "What geometric transformation has orthogonal matrix $R^{\\top} R = I$ but $\\det(R) = -1$?",
      explanation: "Orthogonal matrices with $\\det(R) = -1$ are reflections (mirror flips), which no rigid physical camera can perform. Enforcing $\\det(R^*) = +1$ (or using Horn's unit-quaternion parameterization directly) guarantees $R^* \\in SO(3)$."
    }
  ],

  diveDeeper: [
    {
      id: "dd-intro-1",
      slideIds: ["intro-0-overview", "intro-1"],
      title: "Fundamental Matrix, Rank-2 Constraint, and Sampson Distance in RANSAC",
      category: "theory",
      markdown: "Two uncalibrated perspective views of a rigid scene satisfy $x_2^{\\top} F x_1 = 0$, where $F = K_2^{-\\top} [t]_\\times R K_1^{-1} \\in \\mathbb{R}^{3 \\times 3}$ is singular (rank `2`, 7 degrees of freedom up to scale) and maps pixel $x_1$ to epipolar line $l_2 = F x_1$. Hartley's normalized 8-point algorithm isotropically shifts and scales pixel coordinates to mean `0` and RMS distance $\\sqrt{2}$ before SVD (preventing severe numerical ill-conditioning) and zeros the smallest singular value to enforce rank `2`. Wrapping it in RANSAC with first-order geometric **Sampson distance** rejects gross mismatches cleanly.",
      formula: "x_2^{\\top} F x_1 = 0, \\qquad d_{\\text{Sampson}}^2 = \\frac{(x_2^{\\top} F x_1)^2}{(F x_1)_1^2 + (F x_1)_2^2 + (F^{\\top} x_2)_1^2 + (F^{\\top} x_2)_2^2}",
      citations: ["barfoot2017", "dellaert2017fg"]
    },
    {
      id: "dd-intro-2",
      slideId: "intro-2",
      title: "Lucas-Kanade Normal Equations and Shi-Tomasi Eigenvalue Criterion",
      category: "theory",
      markdown: "First-order Taylor expansion of brightness constancy $I(x + u, y + v, t + 1) \\approx I(x, y, t)$ yields $I_x u + I_y v + I_t = 0$. Minimizing squared residuals over window $W$ produces the $2 \\times 2$ normal equations $M \\mathbf{v} = \\mathbf{b}$ with symmetric positive-semidefinite structure tensor $M = \\sum_W \\nabla I \\nabla I^{\\top}$. Shi and Tomasi proved that tracking error under pixel noise is bounded cleanly if and only if $\\lambda_{\\min}(M) > \\tau$, distinguishing stable 2D corners from rank-1 edges ($\\lambda_2 \\approx 0$) and rank-0 flat patches.",
      formula: "\\begin{bmatrix} \\sum I_x^2 & \\sum I_x I_y \\\\ \\sum I_x I_y & \\sum I_y^2 \\end{bmatrix} \\begin{bmatrix} u \\\\ v \\end{bmatrix} = -\\begin{bmatrix} \\sum I_x I_t \\\\ \\sum I_y I_t \\end{bmatrix}",
      citations: ["barfoot2017", "forster2017imu"]
    },
    {
      id: "dd-intro-3",
      slideId: "intro-3",
      title: "MiDaS Scale-and-Shift-Invariant Loss in Inverse-Depth Space",
      category: "theory",
      markdown: "Ranftl et al. (2020) supervise monocular depth in inverse-depth (disparity) space $d = 1/Z$ so close foreground geometry receives sharp gradient weight while distant background sky does not dominate the loss. Per-image optimal $(s, t)$ is estimated via closed-form least squares or robust median/MAD normalization (resisting outlier sky pixels), paired with a trimmed MAE residual and multi-scale gradient-matching term $\\mathcal{L}_{\\text{grad}}$ to keep occlusion edges crisp across diverse zero-shot cameras.",
      formula: "\\mathcal{L}_{\\text{SSI}}(\\hat{d}, d^*) = \\frac{1}{2M} \\sum_{i=1}^{M} \\rho\\!\\left(s(\\hat{d})\\,\\hat{d}_i + t(\\hat{d}) - d_i^*\\right) + \\lambda_{\\text{grad}}\\mathcal{L}_{\\text{grad}}",
      citations: ["ranftl2020midas"]
    },
    {
      id: "dd-intro-4",
      slideId: "intro-4",
      title: "DUSt3R Confidence-Weighted Regression and Emergent Self-Calibration",
      category: "architecture",
      markdown: "Wang et al. (2024) pass two uncalibrated images through a Siamese ViT encoder and twin cross-attending decoders to predict dense pointmaps $X^{1,1}, X^{2,1}$ in Camera 1's frame alongside positive confidence maps $C^{v,1} \\ge 1$. Minimizing $C_i \\|X_i/z - \\bar{X}_i/\\bar{z}\\|_2 - \\alpha \\log C_i$ lets the network down-weight inherently ambiguous regions (sky, reflections) while prohibiting trivial $C_i \\to 0$ collapse via the logarithmic barrier. Remarkably, camera focal length $f$ can be solved directly from $X^{1,1}$ via Weiszfeld optimization without separate calibration.",
      formula: "\\mathcal{L}_{\\text{conf}} = \\sum_{v \\in \\{1,2\\}} \\sum_{i} \\left( C_i^{v,1} \\left\\| \\frac{X_i^{v,1}}{z_v} - \\frac{\\bar{X}_i^{v,1}}{\\bar{z}_v} \\right\\|_2 - \\alpha \\log C_i^{v,1} \\right)",
      citations: ["wang2024dust3r"]
    },
    {
      id: "dd-step-1",
      slideId: "step-1",
      title: "Deriving Triangulation Depth Variance and the Baseline-Overlap Tradeoff",
      category: "theory",
      markdown: "In rectified stereo geometry, depth relates to horizontal pixel disparity $d = u_1 - u_2$ by $Z = f B / d$. Differentiating yields $|\\partial Z / \\partial d| = f B / d^2 = Z^2 / (f B)$, so Gaussian matching jitter $\\sigma_{\\text{px}}$ propagates directly into $\\sigma_Z \\approx Z^2 \\sigma_{\\text{px}} / (f B)$. Hardware designers face a physical tradeoff: widening $B$ improves far-range precision as $1/B$, yet increases stereo occlusion zones and minimum overlapping near range, which is why highway cars use wide roof baselines while compact drones struggle beyond `5` to `10 m`.",
      formula: "Z = \\frac{f B}{d} \\implies \\sigma_Z \\approx \\left|\\frac{\\partial Z}{\\partial d}\\right| \\sigma_{\\text{px}} = \\frac{Z^2 \\,\\sigma_{\\text{px}}}{f\\,B}",
      citations: ["barfoot2017"]
    },
    {
      id: "dd-bridge-v5-2",
      slideId: "bridge-v5-2",
      title: "Global Dense Flow: Horn-Schunck Smoothness vs RAFT 4D Correlation",
      category: "architecture",
      markdown: "Because local Lucas-Kanade fails inside textureless walls and along 1D edges, global optical flow resolves aperture ambiguity by propagating reliable motion from corners across neighbors. Classical Horn-Schunck minimizes a variational functional adding quadratic smoothness $\\alpha(\\|\\nabla u\\|^2 + \\|\\nabla v\\|^2)$ (which can oversmooth motion boundaries), whereas RAFT builds an all-pairs 4D visual correlation volume and iteratively refines a dense flow field with a recurrent GRU updater, handling both large displacements and crisp occlusion edges.",
      formula: "E_{\\text{HS}}(u, v) = \\iint \\left[(I_x u + I_y v + I_t)^2 + \\alpha\\!\\left(\\|\\nabla u\\|^2 + \\|\\nabla v\\|^2\\right)\\right] dx\\,dy",
      citations: ["barfoot2017"]
    },
    {
      id: "dd-step-2",
      slideId: "step-2",
      title: "Pseudoinverse Normal Flow, Conditioning, and Coarse-to-Fine Pyramids",
      category: "systems",
      markdown: "When $\\lambda_1 \\gg \\lambda_2 \\approx 0$, the condition number $\\kappa(M) = \\lambda_1 / \\lambda_2 \\to \\infty$ and inverting $M$ directly explodes noise along the edge direction; the Moore-Penrose pseudoinverse instead returns pure normal flow $\\mathbf{v}_{\\perp} = -I_t \\nabla I / \\|\\nabla I\\|_2^2$. In addition, Taylor linearization breaks whenever inter-frame displacement exceeds `~1` pixel. Production KLT visual-odometry trackers therefore run iterative Gauss-Newton updates across coarse-to-fine Gaussian image pyramids so large displacements shrink below `1` pixel at coarse levels before full-resolution refinement.",
      formula: "\\mathbf{v}_{\\perp} = -\\frac{I_t}{\\|\\nabla I\\|_2^2} \\nabla I, \\qquad \\kappa(M) = \\frac{\\lambda_1}{\\lambda_2}",
      citations: ["forster2017imu", "barfoot2017"]
    },
    {
      id: "dd-bridge-v5-3",
      slideId: "bridge-v5-3",
      title: "Closed-Form Least-Squares Affine Alignment and Positive-Scale Clamping",
      category: "theory",
      markdown: "Minimizing $\\sum_{i=1}^M (s\\hat{d}_i + t - d_i^*)^2$ over $(s, t)$ yields closed-form normal equations $s^* = \\text{Cov}(\\hat{d}, d^*) / \\text{Var}(\\hat{d})$ and $t^* = \\bar{d}^* - s^* \\bar{\\hat{d}}$ in $O(M)$ time. Two edge cases matter in training code: if predicted depth collapses to a constant ($\\text{Var}(\\hat{d}) \\to 0$), dividing by variance blows up unless damped, and clamping $s^* > 0$ prevents inverted depth predictions ($\\hat{d} = -d^*$) from escaping penalty. Robust median/MAD scaling further prevents sky outliers from corrupting $(s^*, t^*)$.",
      formula: "s^* = \\frac{\\sum_i (\\hat{d}_i - \\bar{\\hat{d}})(d_i^* - \\bar{d}^*)}{\\sum_i (\\hat{d}_i - \\bar{\\hat{d}})^2}, \\qquad t^* = \\bar{d}^* - s^*\\bar{\\hat{d}}",
      citations: ["ranftl2020midas"]
    },
    {
      id: "dd-step-3",
      slideId: "step-3",
      title: "Metric Depth Anchoring for Robotic Manipulation and Navigation",
      category: "systems",
      markdown: "Because SSI-trained models (MiDaS, Depth Anything) predict high-resolution relative geometry up to an unknown per-frame affine gauge $(s, t)$, robotic stacks recover absolute meters at deployment by anchoring predictions against sparse metric cues: a few LiDAR beams, stereo matches, calibrated camera-to-floor height, or canonical camera-intrinsics scaling (as in Metric3D). Fitting $(s_{\\text{anchor}}, t_{\\text{anchor}})$ online in microseconds turns dense relative depth into centimeter-accurate 3D grasping point clouds.",
      formula: "d_{\\text{metric}}(x, y) = s_{\\text{anchor}} \\, \\hat{d}_{\\text{rel}}(x, y) + t_{\\text{anchor}}",
      citations: ["ranftl2020midas"]
    },
    {
      id: "dd-bridge-v5-4",
      slideId: "bridge-v5-4",
      title: "From Two-View Pointmaps to Multi-View Global Alignment and Scaling",
      category: "architecture",
      markdown: "Extending DUSt3R to $V > 2$ images builds a view graph over overlapping pairs $e = (u, v)$ and jointly optimizes global per-view pointmaps $\\{\\chi_v\\}$ and similarity transforms $(P_e, \\sigma_e)$ minimizing confidence-weighted pairwise 3D residuals. Unlike classical Structure-from-Motion (COLMAP), which breaks on textureless walls or wide baselines where keypoint matching fails, pointmap alignment leverages dense neural 3D priors, at the compute tradeoff of $O(V^2)$ pairwise forward passes for complete graphs (mitigated by spanning-tree graphs or recurrent streaming decoders).",
      formula: "\\min_{\\{\\chi_v\\}, \\{P_e, \\sigma_e\\}} \\sum_{e=(u,v)} \\sum_{i} C_i^e \\left\\| \\chi_v(i) - \\sigma_e P_e X_i^e \\right\\|_2",
      citations: ["wang2024dust3r", "dellaert2017fg"]
    },
    {
      id: "dd-step-4",
      slideId: "step-4",
      title: "Closed-Form Horn Quaternion and Umeyama Sim(3) Procrustes Alignment",
      category: "theory",
      markdown: "Given 3D correspondences $\\{(X_{2,i}, X_{1,i})\\}_{i=1}^N$, centering both clouds decouples translation $t^* = \\mu_1 - s^* R^* \\mu_2$. Maximizing $\\sum_i \\tilde{X}_{1,i}^{\\top} R \\tilde{X}_{2,i}$ over proper rotations $R \\in SO(3)$ has an exact global closed-form solution via either Horn's $4 \\times 4$ symmetric Davenport matrix (whose maximal eigenvector is the optimal unit quaternion) or Umeyama's SVD $\\Sigma_{12} = U D V^{\\top}$ with reflection guard $S = \\text{diag}(1, 1, \\det(U V^{\\top}))$ ensuring $\\det(R^*) = +1$, followed by $s^* = \\operatorname{tr}(D S)/\\sigma_2^2$ without small-angle linearization.",
      formula: "R^* = U S V^{\\top}, \\qquad s^* = \\frac{\\operatorname{tr}(D S)}{\\frac{1}{N}\\sum_i \\|X_{2,i} - \\mu_2\\|_2^2}, \\qquad t^* = \\mu_1 - s^* R^* \\mu_2",
      citations: ["wang2024dust3r", "sola2017"]
    }
  ],

  getHandles: (safe: SafeRect, state: LabRenderState<LabV5Sim>): DragHandle[] => {
    syncSimWithParams(state.sim, state.params);
    const panels = computeResponsiveTwoPanels(safe, true, true);
    const left = panels.left;
    const sim = state.sim;
    let label = "drag base";
    let nx = 0.5;
    if (sim.view === "epipolar") {
      nx = 0.15 + ((sim.baselineM - 0.05) / 4.95) * 0.7;
      label = `base ${sim.baselineM.toFixed(2)}m`;
    } else if (sim.view === "flow") {
      nx = sim.flowTexture === "edge" ? 0.3 : 0.7;
      label = sim.flowTexture === "edge" ? "drag: edge" : "drag: corner";
    } else if (sim.view === "ssi") {
      nx = 0.15 + ((sim.monocularScale - 0.3) / 2.7) * 0.7;
      label = `scale ${sim.monocularScale.toFixed(1)}x`;
    } else {
      nx = 0.5 + (sim.camYawDeg / 45) * 0.35;
      label = `yaw ${sim.camYawDeg} deg`;
    }
    return [
      {
        id: "sim-handle",
        x: left.x + clamp(nx, 0.14, 0.86) * left.w,
        y: left.y + left.h - 14,
        radius: 9,
        label
      }
    ];
  },

  onDrag: (handleId: string, pointer: PointerCtx, sim: LabV5Sim) => {
    if (handleId !== "sim-handle") return;
    if (sim.view === "epipolar") {
      const next = Number(clamp(sim.baselineM + pointer.dx * 0.015, 0.05, 5.0).toFixed(2));
      sim.baselineM = next;
      pointer.setParam?.("baselineM", next);
    } else if (sim.view === "flow") {
      const panels = computeResponsiveTwoPanels(pointer.safe, true, true);
      const midX = panels.left.x + panels.left.w * 0.5;
      const nextTex: "edge" | "corner" =
        Math.abs(pointer.dx) > 4
          ? pointer.dx >= 0
            ? "corner"
            : "edge"
          : pointer.x >= midX
            ? "corner"
            : "edge";
      sim.flowTexture = nextTex;
      pointer.setParam?.("flowTexture", nextTex);
    } else if (sim.view === "ssi") {
      const nextScale = Number(clamp(sim.monocularScale + pointer.dx * 0.01, 0.3, 3.0).toFixed(2));
      const nextShift = Number(clamp(sim.monocularShift - pointer.dy * 0.04, -5.0, 8.0).toFixed(1));
      sim.monocularScale = nextScale;
      sim.monocularShift = nextShift;
      pointer.setParam?.("monocularScale", nextScale);
      pointer.setParam?.("monocularShift", nextShift);
    } else {
      const nextYaw = clamp(Math.round(sim.camYawDeg + pointer.dx * 0.35), -45, 45);
      const nextBase = Number(clamp(sim.baselineM - pointer.dy * 0.015, 0.05, 5.0).toFixed(2));
      sim.camYawDeg = nextYaw;
      sim.baselineM = nextBase;
      pointer.setParam?.("camYawDeg", nextYaw);
      pointer.setParam?.("baselineM", nextBase);
    }
    sim.lastParamsKey = buildParamsKey(toSimParams({ ...pointer.params }));
  },

  getHud: (sim: LabV5Sim, params: LabParams): HudMetric[] => {
    syncSimWithParams(sim, params);
    const res = computeEpipolarFlowDepthPointmap({
      baselineM: sim.baselineM,
      camYawDeg: sim.camYawDeg,
      matchNoisePx: sim.matchNoisePx,
      outlierPct: sim.outlierPct,
      flowTexture: sim.flowTexture,
      monocularScale: sim.monocularScale,
      monocularShift: sim.monocularShift
    });

    if (sim.view === "epipolar") {
      return [
        { label: "Baseline", value: `${sim.baselineM.toFixed(2)}m`, tone: "blue" },
        { label: "Sigma Z", value: `${res.theoreticalSigmaZ.toFixed(2)}m`, tone: res.theoreticalSigmaZ > 0.2 ? "red" : "green" },
        { label: "Tri Err", value: `${res.triangulationDepthErrorM.toFixed(2)}m`, tone: "orange" },
        { label: "RANSAC Rec", value: `${(res.ransacInlierRate * 100).toFixed(0)}%`, tone: "purple" }
      ];
    }
    if (sim.view === "flow") {
      return [
        { label: "Texture", value: sim.flowTexture === "edge" ? "1D Edge" : "2D Corner", tone: sim.flowTexture === "edge" ? "orange" : "green" },
        { label: "Lambda Ratio", value: res.condRatio > 999 ? ">999" : res.condRatio.toFixed(1), tone: res.apertureAmbiguous ? "red" : "blue" },
        { label: "Solved Flow", value: `(${res.flowSolved[0].toFixed(1)},${res.flowSolved[1].toFixed(1)})`, tone: "purple" },
        { label: "Aperture", value: res.apertureAmbiguous ? "Ambiguous" : "Unique", tone: res.apertureAmbiguous ? "red" : "green" }
      ];
    }
    if (sim.view === "ssi") {
      return [
        { label: "Naive L1", value: `${res.naiveL1Error.toFixed(2)}m`, tone: res.naiveL1Error > 1.0 ? "red" : "orange" },
        { label: "SSI L1", value: `${res.ssiAlignedError.toFixed(3)}m`, tone: "green" },
        { label: "Fit Scale", value: `${res.optScale.toFixed(2)}x`, tone: "blue" },
        { label: "Fit Shift", value: `${res.optShift.toFixed(2)}m`, tone: "purple" }
      ];
    }
    return [
      { label: "Cam Yaw", value: `${sim.camYawDeg} deg`, tone: "blue" },
      { label: "Baseline", value: `${sim.baselineM.toFixed(2)}m`, tone: "purple" },
      { label: "Sim(3) Scale", value: `${res.pointmapScaleRecovered.toFixed(2)}x`, tone: "orange" },
      { label: "Align RMSE", value: `${res.pointmapResidualM.toFixed(3)}m`, tone: "green" }
    ];
  },

  draw: (ctx: CanvasRenderingContext2D, safe: SafeRect, state: LabRenderState<LabV5Sim>) => {
    syncSimWithParams(state.sim, state.params);
    const sim = state.sim;
    const res = computeEpipolarFlowDepthPointmap({
      baselineM: sim.baselineM,
      camYawDeg: sim.camYawDeg,
      matchNoisePx: sim.matchNoisePx,
      outlierPct: sim.outlierPct,
      flowTexture: sim.flowTexture,
      monocularScale: sim.monocularScale,
      monocularShift: sim.monocularShift
    });

    const panels = computeResponsiveTwoPanels(safe, true, true);
    const leftTitle =
      sim.view === "epipolar"
        ? "Cam 2 Epipolar Lines & RANSAC"
        : sim.view === "flow"
          ? "5x5 Patch & Lucas-Kanade Flow"
          : sim.view === "ssi"
            ? "Monocular Depth vs SSI Aligned"
            : "DUSt3R Shared-Frame Pointmaps";
    const rightTitle =
      sim.view === "epipolar"
        ? "Triangulation Error vs Baseline"
        : sim.view === "flow"
          ? "Structure Tensor & Aperture Line"
          : sim.view === "ssi"
            ? "Naive vs SSI Alignment Error"
            : "Sim(3) Procrustes Recovery";

    const left = drawPanelFrame(
      ctx,
      panels.left.x,
      panels.left.y,
      panels.left.w,
      panels.left.h,
      leftTitle,
      undefined,
      PALETTE.blue
    );
    const right = drawPanelFrame(
      ctx,
      panels.right.x,
      panels.right.y,
      panels.right.w,
      panels.right.h,
      rightTitle,
      undefined,
      PALETTE.purple
    );

    const isCompact = left.w < 260 || left.h < 185 || right.h < 160;
    const handleReserve = left.h < 120 ? 38 : 44;

    ctx.save();
    ctx.textAlign = "left";
    ctx.textBaseline = "alphabetic";

    if (sim.view === "epipolar") {
      // Left: Epipolar lines & RANSAC points inside clipped image frame
      const topLegH = isCompact ? 13 : 16;
      const gx = left.x + 4;
      const gy = left.y + topLegH + 2;
      const gw = Math.max(60, left.w - 8);
      const gh = Math.max(36, left.h - topLegH - handleReserve - 4);

      ctx.save();
      ctx.beginPath();
      ctx.rect(left.x, left.y, left.w, left.h);
      ctx.clip();

      ctx.font = isCompact ? "8.5px sans-serif" : "9.5px sans-serif";
      ctx.fillStyle = PALETTE.green;
      ctx.fillText("Green=Inlier", gx, left.y + (isCompact ? 9 : 11));
      ctx.fillStyle = PALETTE.red;
      ctx.fillText("Red=Outlier", gx + (isCompact ? 62 : 76), left.y + (isCompact ? 9 : 11));

      ctx.fillStyle = "#f8fafc";
      ctx.fillRect(gx, gy, gw, gh);
      ctx.strokeStyle = PALETTE.line;
      ctx.lineWidth = 1;
      ctx.strokeRect(gx, gy, gw, gh);

      ctx.save();
      ctx.beginPath();
      ctx.rect(gx, gy, gw, gh);
      ctx.clip();

      const mapX = (u: number) => gx + clamp(u / 640, -0.05, 1.05) * gw;
      const mapY = (v: number) => gy + clamp(v / 480, -0.05, 1.05) * gh;

      // Draw epipolar lines for the first 10 samples
      for (let i = 0; i < Math.min(10, res.epipolarSamples.length); i++) {
        const s = res.epipolarSamples[i];
        const [a, b, c] = s.line2;
        if (Math.abs(b) > 1e-6) {
          const y0 = (-c - a * 0) / b;
          const y1 = (-c - a * 640) / b;
          ctx.strokeStyle = s.isOutlier
            ? "rgba(227, 73, 72, 0.22)"
            : "rgba(42, 120, 214, 0.28)";
          ctx.lineWidth = 1;
          ctx.beginPath();
          ctx.moveTo(gx, gy + (y0 / 480) * gh);
          ctx.lineTo(gx + gw, gy + (y1 / 480) * gh);
          ctx.stroke();
        }
      }

      for (const s of res.epipolarSamples) {
        const px = mapX(s.p2[0]);
        const py = mapY(s.p2[1]);
        ctx.fillStyle = s.ransacInlier ? PALETTE.green : PALETTE.red;
        ctx.beginPath();
        ctx.arc(px, py, isCompact ? 2.4 : 3.2, 0, Math.PI * 2);
        ctx.fill();
        if (s.isOutlier) {
          ctx.strokeStyle = PALETTE.red;
          ctx.lineWidth = 1;
          ctx.strokeRect(px - 4, py - 4, 8, 8);
        }
      }
      ctx.restore();
      ctx.restore();

      // Right: Hyperbolic sigma_Z vs baseline curve
      ctx.save();
      ctx.beginPath();
      ctx.rect(right.x, right.y, right.w, right.h);
      ctx.clip();

      const rx = right.x + (isCompact ? 26 : 32);
      const ry = right.y + (isCompact ? 14 : 18);
      const rw = Math.max(60, right.w - (isCompact ? 34 : 42));
      const rh = Math.max(36, right.h - (isCompact ? 42 : 52));

      ctx.fillStyle = "#f8fafc";
      ctx.fillRect(rx, ry, rw, rh);
      ctx.strokeStyle = PALETTE.line;
      ctx.lineWidth = 1;
      ctx.strokeRect(rx, ry, rw, rh);

      const yMax = 4.0;
      const zMeanSq =
        sim.matchNoisePx > 1e-9
          ? (res.theoreticalSigmaZ * 600 * sim.baselineM) / sim.matchNoisePx
          : 5.75 * 5.75;
      ctx.save();
      ctx.beginPath();
      ctx.rect(rx, ry, rw, rh);
      ctx.clip();

      ctx.strokeStyle = PALETTE.blue;
      ctx.lineWidth = 2;
      ctx.beginPath();
      const steps = 40;
      for (let i = 0; i <= steps; i++) {
        const b = 0.05 + (i / steps) * 4.95;
        const sig = (zMeanSq * sim.matchNoisePx) / (600 * b);
        const px = rx + ((b - 0.05) / 4.95) * rw;
        const py = ry + rh - clamp(sig / yMax, 0, 1) * (rh - 4) - 2;
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }
      ctx.stroke();

      const curPx = rx + ((sim.baselineM - 0.05) / 4.95) * rw;
      const curPy = ry + rh - clamp(res.theoreticalSigmaZ / yMax, 0, 1) * (rh - 4) - 2;
      ctx.fillStyle = PALETTE.orange;
      ctx.beginPath();
      ctx.arc(curPx, curPy, 4.5, 0, Math.PI * 2);
      ctx.fill();
      ctx.restore();

      ctx.fillStyle = PALETTE.sub;
      ctx.font = "8px ui-monospace, monospace";
      ctx.textAlign = "right";
      ctx.fillText(`${yMax.toFixed(1)}m`, rx - 3, ry + 8);
      if (rh >= 38) {
        ctx.fillText("2.0m", rx - 3, ry + rh * 0.5 + 3);
      }
      ctx.fillText("0m", rx - 3, ry + rh);
      ctx.textAlign = "left";
      ctx.fillText("B=0.05m", rx, ry + rh + 12);
      ctx.textAlign = "right";
      ctx.fillText("5.0m", rx + rw, ry + rh + 12);

      ctx.textAlign = "left";
      ctx.fillStyle = PALETTE.ink;
      if (ry + rh + 26 <= right.y + right.h - 2) {
        ctx.fillText(
          `RANSAC Inliers: ${res.ransacInliersFound}/${res.trueInliersCount} | Tri Err: ${res.triangulationDepthErrorM.toFixed(2)}m`,
          right.x + 6,
          ry + rh + 25
        );
      }
      ctx.restore();
    } else if (sim.view === "flow") {
      // Left: 5x5 grayscale patch + flow vectors
      ctx.save();
      ctx.beginPath();
      ctx.rect(left.x, left.y, left.w, left.h);
      ctx.clip();

      const topLegH = isCompact ? 13 : 16;
      const availW = Math.max(50, left.w - 16);
      const availH = Math.max(40, left.h - topLegH - handleReserve - 6);
      const gridDim = Math.min(availW, availH);
      const cell = gridDim / 5;
      const gx = left.x + (left.w - gridDim) * 0.5;
      const gy = left.y + topLegH + 2;

      ctx.font = isCompact ? "8.5px sans-serif" : "9.5px sans-serif";
      ctx.fillStyle = PALETTE.blue;
      ctx.fillText("Blue=Solved", left.x + 4, left.y + (isCompact ? 9 : 11));
      ctx.fillStyle = PALETTE.green;
      ctx.fillText("Green=True", left.x + (isCompact ? 62 : 76), left.y + (isCompact ? 9 : 11));

      for (const cellObj of res.flowField) {
        const cx = gx + cellObj.c * cell;
        const cy = gy + cellObj.r * cell;
        const xNorm = cellObj.c - 2;
        const yNorm = cellObj.r - 2;
        const sx = 0.5 * (1 + Math.tanh(1.8 * xNorm));
        const val =
          sim.flowTexture === "edge"
            ? sx
            : sx * 0.5 * (1 + Math.tanh(1.8 * yNorm));
        const shade = Math.round(235 - val * 115);
        ctx.fillStyle = `rgb(${shade}, ${shade + 4}, ${shade + 10})`;
        ctx.fillRect(cx, cy, cell - 1, cell - 1);

        const midX = cx + cell * 0.5;
        const midY = cy + cell * 0.5;
        const scale = cell * 0.22;
        // True flow vector (green)
        drawArrow(ctx, midX, midY, midX + res.flowTrue[0] * scale, midY + res.flowTrue[1] * scale, {
          color: PALETTE.green,
          lineWidth: 1.3,
          headLen: 4
        });
        // Solved flow vector (blue)
        if (Math.hypot(cellObj.vx, cellObj.vy) > 0.05) {
          drawArrow(ctx, midX, midY, midX + cellObj.vx * scale, midY + cellObj.vy * scale, {
            color: PALETTE.blue,
            lineWidth: 1.6,
            headLen: 4.5
          });
        }
      }
      ctx.restore();

      // Right: Structure tensor eigenvalues + Aperture constraint plot in (u, v) space
      ctx.save();
      ctx.beginPath();
      ctx.rect(right.x, right.y, right.w, right.h);
      ctx.clip();

      const rx = right.x + 8;
      const rw = Math.max(60, right.w - 16);
      let ry = right.y + (isCompact ? 11 : 14);
      const maxLam = 2.0;

      ctx.font = isCompact ? "bold 9px sans-serif" : "bold 10px sans-serif";
      ctx.fillStyle = res.apertureAmbiguous ? PALETTE.red : PALETTE.green;
      ctx.fillText(
        res.apertureAmbiguous ? "Rank-1 Edge: Normal Flow Only" : "Rank-2 Corner: Full Flow Locked",
        rx,
        ry
      );
      ry += isCompact ? 12 : 16;

      ctx.font = isCompact ? "8.5px sans-serif" : "9.5px sans-serif";
      ctx.fillStyle = PALETTE.ink;
      ctx.fillText(`lambda1=${res.lambda1.toFixed(2)} | lambda2=${res.lambda2.toFixed(3)}`, rx, ry);
      ry += 6;
      ctx.fillStyle = PALETTE.soft;
      ctx.fillRect(rx, ry, rw, 7);
      ctx.fillStyle = PALETTE.blue;
      const lam1W = res.lambda1 < 1e-6 ? 0 : rw * clamp(res.lambda1 / maxLam, 0, 1);
      ctx.fillRect(rx, ry, lam1W, 7);
      ry += 10;
      ctx.fillStyle = PALETTE.soft;
      ctx.fillRect(rx, ry, rw, 7);
      ctx.fillStyle = res.apertureAmbiguous ? PALETTE.red : PALETTE.green;
      const lam2W = res.lambda2 < 1e-6 ? 0 : rw * clamp(res.lambda2 / maxLam, 0, 1);
      ctx.fillRect(rx, ry, lam2W, 7);
      ry += isCompact ? 13 : 16;

      // Velocity space (u, v) constraint plot if height allows
      const plotH = right.y + right.h - ry - (isCompact ? 16 : 20);
      if (plotH >= 34) {
        const plotW = Math.min(rw, plotH * 1.45);
        const px0 = right.x + (right.w - plotW) * 0.5;
        ctx.fillStyle = "#f8fafc";
        ctx.fillRect(px0, ry, plotW, plotH);
        ctx.strokeStyle = PALETTE.line;
        ctx.strokeRect(px0, ry, plotW, plotH);

        const toUv = (u: number, v: number): [number, number] => [
          px0 + ((u + 0.5) / 3.0) * plotW,
          ry + plotH - ((v + 0.5) / 2.5) * plotH
        ];

        ctx.save();
        ctx.beginPath();
        ctx.rect(px0, ry, plotW, plotH);
        ctx.clip();

        // Constraint line passing through true flow (1.5, 1.0) perpendicular to normal
        const [tx, ty] = toUv(res.flowTrue[0], res.flowTrue[1]);
        const [sx, sy] = toUv(res.flowSolved[0], res.flowSolved[1]);
        const [ox, oy] = toUv(0, 0);

        if (sim.flowTexture === "edge") {
          const [l1x, l1y] = toUv(1.5, -1.0);
          const [l2x, l2y] = toUv(1.5, 2.5);
          ctx.strokeStyle = PALETTE.orange;
          ctx.lineWidth = 1.6;
          ctx.setLineDash([4, 3]);
          ctx.beginPath();
          ctx.moveTo(l1x, l1y);
          ctx.lineTo(l2x, l2y);
          ctx.stroke();
          ctx.setLineDash([]);
        } else {
          const [lx1, ly1] = toUv(1.5, -1.0);
          const [lx2, ly2] = toUv(1.5, 2.5);
          const [lyA, lyB] = toUv(-0.5, 1.0);
          const [lyC, lyD] = toUv(2.5, 1.0);
          ctx.strokeStyle = "rgba(27, 175, 122, 0.55)";
          ctx.lineWidth = 1.3;
          ctx.beginPath();
          ctx.moveTo(lx1, ly1);
          ctx.lineTo(lx2, ly2);
          ctx.moveTo(lyA, lyB);
          ctx.lineTo(lyC, lyD);
          ctx.stroke();
        }

        drawArrow(ctx, ox, oy, tx, ty, { color: PALETTE.green, lineWidth: 1.6, headLen: 5 });
        drawArrow(ctx, ox, oy, sx, sy, { color: PALETTE.blue, lineWidth: 2.0, headLen: 5.5 });
        ctx.restore();

        ctx.fillStyle = PALETTE.sub;
        ctx.font = "8.5px sans-serif";
        ctx.fillText(
          `Solved (${res.flowSolved[0].toFixed(2)}, ${res.flowSolved[1].toFixed(2)}) vs True (1.50, 1.00)`,
          rx,
          ry + plotH + 12
        );
      }
      ctx.restore();
    } else if (sim.view === "ssi") {
      // Left: 12-point depth profile (dStar green, dPred red dashed, dAligned blue)
      ctx.save();
      ctx.beginPath();
      ctx.rect(left.x, left.y, left.w, left.h);
      ctx.clip();

      const topLegH = isCompact ? 13 : 16;
      const gx = left.x + (isCompact ? 24 : 30);
      const gy = left.y + topLegH + 2;
      const gw = Math.max(60, left.w - (isCompact ? 30 : 38));
      const gh = Math.max(36, left.h - topLegH - handleReserve - 6);

      ctx.font = isCompact ? "8.5px sans-serif" : "9.5px sans-serif";
      ctx.fillStyle = PALETTE.green;
      ctx.fillText("GT", gx, left.y + (isCompact ? 9 : 11));
      ctx.fillStyle = PALETTE.red;
      ctx.fillText("Raw Pred", gx + 26, left.y + (isCompact ? 9 : 11));
      ctx.fillStyle = PALETTE.blue;
      ctx.fillText("SSI Aligned", gx + (isCompact ? 80 : 92), left.y + (isCompact ? 9 : 11));

      ctx.fillStyle = "#f8fafc";
      ctx.fillRect(gx, gy, gw, gh);
      ctx.strokeStyle = PALETTE.line;
      ctx.strokeRect(gx, gy, gw, gh);

      const vMin = -5;
      const vMax = 28;
      const toPt = (i: number, v: number): [number, number] => [
        gx + (i / (res.dStar.length - 1)) * gw,
        gy + gh - ((v - vMin) / Math.max(1e-6, vMax - vMin)) * (gh - 6) - 3
      ];

      ctx.save();
      ctx.beginPath();
      ctx.rect(gx, gy, gw, gh);
      ctx.clip();

      const drawSeries = (arr: number[], color: string, dashed: boolean, lw: number) => {
        ctx.strokeStyle = color;
        ctx.lineWidth = lw;
        ctx.setLineDash(dashed ? [4, 3] : []);
        ctx.beginPath();
        arr.forEach((v, i) => {
          const [px, py] = toPt(i, v);
          if (i === 0) ctx.moveTo(px, py);
          else ctx.lineTo(px, py);
        });
        ctx.stroke();
        ctx.setLineDash([]);
      };

      drawSeries(res.dPred, PALETTE.red, true, 1.8);
      drawSeries(res.dStar, PALETTE.green, false, 2.4);
      drawSeries(res.dAligned, PALETTE.blue, false, 1.8);
      ctx.restore();

      ctx.fillStyle = PALETTE.sub;
      ctx.textAlign = "right";
      ctx.fillText(`${vMax.toFixed(0)}m`, gx - 3, gy + 8);
      ctx.fillText(`${vMin.toFixed(0)}m`, gx - 3, gy + gh);
      ctx.textAlign = "left";
      ctx.restore();

      // Right: Naive L1 vs SSI L1 bars + fit parameters
      ctx.save();
      ctx.beginPath();
      ctx.rect(right.x, right.y, right.w, right.h);
      ctx.clip();

      const rx = right.x + 8;
      const rw = Math.max(60, right.w - 16);
      let ry = right.y + (isCompact ? 13 : 16);
      const maxErr = 16.0;
      const errBarH = isCompact ? 10 : 13;

      ctx.font = isCompact ? "9px sans-serif" : "10px sans-serif";
      ctx.fillStyle = PALETTE.ink;
      ctx.fillText(`Naive L1 Error: ${res.naiveL1Error.toFixed(2)} m`, rx, ry);
      ry += 7;
      ctx.fillStyle = PALETTE.soft;
      ctx.fillRect(rx, ry, rw, errBarH);
      ctx.fillStyle = PALETTE.red;
      const naiveW = res.naiveL1Error <= 1e-6 ? 0 : rw * clamp(res.naiveL1Error / maxErr, 0, 1);
      ctx.fillRect(rx, ry, naiveW, errBarH);
      ry += isCompact ? 22 : 28;

      ctx.fillStyle = PALETTE.ink;
      ctx.fillText(`SSI-Aligned L1: ${res.ssiAlignedError.toFixed(3)} m`, rx, ry);
      ry += 7;
      ctx.fillStyle = PALETTE.soft;
      ctx.fillRect(rx, ry, rw, errBarH);
      ctx.fillStyle = PALETTE.green;
      const ssiW = res.ssiAlignedError <= 1e-6 ? 0 : rw * clamp(res.ssiAlignedError / maxErr, 0, 1);
      ctx.fillRect(rx, ry, ssiW, errBarH);

      const errTickY = ry + errBarH + 10;
      ctx.fillStyle = PALETTE.sub;
      ctx.font = "8px ui-monospace, monospace";
      ctx.textAlign = "left";
      ctx.fillText("0", rx, errTickY);
      if (rw >= 72) {
        ctx.textAlign = "center";
        ctx.fillText("8", rx + rw * 0.5, errTickY);
      }
      ctx.textAlign = "right";
      ctx.fillText("16m", rx + rw, errTickY);
      ctx.textAlign = "left";
      ry = Math.max(errTickY + 13, ry + (isCompact ? 22 : 28));

      if (ry + 10 <= right.y + right.h - 2) {
        ctx.fillStyle = PALETTE.purple;
        ctx.font = isCompact ? "bold 9px sans-serif" : "bold 10px sans-serif";
        ctx.fillText(
          `Recovered s=${res.optScale.toFixed(2)}x, t=${res.optShift.toFixed(2)}m`,
          rx,
          ry
        );
      }
      ctx.restore();
    } else {
      // DUSt3R 3D: Left top-down (X, Z) pointmap fusion
      ctx.save();
      ctx.beginPath();
      ctx.rect(left.x, left.y, left.w, left.h);
      ctx.clip();

      const topLegH = isCompact ? 13 : 16;
      const gx = left.x + 8;
      const gy = left.y + topLegH + 2;
      const gw = Math.max(60, left.w - 16);
      const gh = Math.max(36, left.h - topLegH - handleReserve - 6);

      ctx.font = isCompact ? "8.5px sans-serif" : "9.5px sans-serif";
      ctx.fillStyle = PALETTE.blue;
      ctx.fillText("Blue=View 1", gx, left.y + (isCompact ? 9 : 11));
      ctx.fillStyle = PALETTE.orange;
      ctx.fillText("Orange=Aligned V2", gx + (isCompact ? 62 : 76), left.y + (isCompact ? 9 : 11));

      ctx.fillStyle = "#f8fafc";
      ctx.fillRect(gx, gy, gw, gh);
      ctx.strokeStyle = PALETTE.line;
      ctx.strokeRect(gx, gy, gw, gh);

      const mapX = (wx: number) => gx + ((wx + 2.5) / 7.5) * gw;
      const mapZ = (wz: number) => gy + gh - (wz / 7.5) * (gh - 8) - 4;

      ctx.save();
      ctx.beginPath();
      ctx.rect(gx, gy, gw, gh);
      ctx.clip();

      // View 1 camera at (0, 0) and View 2 camera at (baselineM, 0)
      const [c1x, c1y] = [mapX(0), mapZ(0.2)];
      const [c2x, c2y] = [mapX(sim.baselineM), mapZ(0.2)];
      ctx.fillStyle = PALETTE.blue;
      ctx.beginPath();
      ctx.arc(c1x, c1y, 4, 0, Math.PI * 2);
      ctx.fill();

      ctx.fillStyle = PALETTE.orange;
      ctx.beginPath();
      ctx.arc(c2x, c2y, 4, 0, Math.PI * 2);
      ctx.fill();
      const yawRad = (sim.camYawDeg * Math.PI) / 180;
      drawArrow(ctx, c2x, c2y, c2x + Math.sin(yawRad) * 18, c2y - Math.cos(yawRad) * 18, {
        color: PALETTE.orange,
        lineWidth: 1.5,
        headLen: 4.5
      });

      for (let i = 0; i < res.pointmapView1.length; i++) {
        const p1 = res.pointmapView1[i];
        const p2 = res.pointmapView2Aligned[i];
        const px1 = mapX(p1[0]);
        const pz1 = mapZ(p1[2]);
        const px2 = mapX(p2[0]);
        const pz2 = mapZ(p2[2]);

        ctx.fillStyle = PALETTE.blue;
        ctx.beginPath();
        ctx.arc(px1, pz1, isCompact ? 2.6 : 3.4, 0, Math.PI * 2);
        ctx.fill();

        ctx.strokeStyle = PALETTE.orange;
        ctx.lineWidth = 1.6;
        ctx.beginPath();
        ctx.moveTo(px2 - 3.5, pz2 - 3.5);
        ctx.lineTo(px2 + 3.5, pz2 + 3.5);
        ctx.moveTo(px2 - 3.5, pz2 + 3.5);
        ctx.lineTo(px2 + 3.5, pz2 - 3.5);
        ctx.stroke();
      }
      ctx.restore();
      ctx.restore();

      // Right: Sim(3) Procrustes recovery summary
      ctx.save();
      ctx.beginPath();
      ctx.rect(right.x, right.y, right.w, right.h);
      ctx.clip();

      const rx = right.x + 8;
      const rw = Math.max(60, right.w - 16);
      let ry = right.y + (isCompact ? 13 : 16);

      ctx.font = isCompact ? "9px sans-serif" : "10px sans-serif";
      ctx.fillStyle = PALETTE.ink;
      ctx.fillText(`True Scale: ${sim.monocularScale.toFixed(2)}x`, rx, ry);
      ry += isCompact ? 14 : 18;
      ctx.fillStyle = PALETTE.blue;
      ctx.fillText(`Recovered Sim(3) Scale: ${res.pointmapScaleRecovered.toFixed(2)}x`, rx, ry);
      ry += isCompact ? 14 : 18;
      ctx.fillStyle = PALETTE.green;
      ctx.font = isCompact ? "bold 9px sans-serif" : "bold 10px sans-serif";
      ctx.fillText(`Aligned Pointmap RMSE: ${res.pointmapResidualM.toFixed(3)} m`, rx, ry);
      ry += 8;
      ctx.fillStyle = PALETTE.soft;
      ctx.fillRect(rx, ry, rw, isCompact ? 9 : 12);
      ctx.fillStyle = PALETTE.green;
      ctx.fillRect(rx, ry, rw * clamp(1 - res.pointmapResidualM * 5, 0.05, 1), isCompact ? 9 : 12);
      ry += isCompact ? 20 : 26;

      if (ry + 10 <= right.y + right.h - 2) {
        ctx.fillStyle = PALETTE.sub;
        ctx.font = isCompact ? "8.5px sans-serif" : "9.5px sans-serif";
        ctx.fillText(
          `Baseline ${sim.baselineM.toFixed(2)} m | Yaw ${sim.camYawDeg} deg`,
          rx,
          ry
        );
      }
      ctx.restore();
    }

    const handles = labV5EpipolarOpticalFlowDepthPointmaps.getHandles
      ? labV5EpipolarOpticalFlowDepthPointmaps.getHandles(safe, state)
      : [];
    for (const h of handles) {
      drawDragHandle(ctx, h, {
        hovered: isHandleFocused(state, h.id) || state.hoveredHandle === h.id,
        active: state.activeHandle === h.id,
        bounds: panels.left
      });
    }

    ctx.restore();
  },

  Inspector: LabV5Inspector
};
