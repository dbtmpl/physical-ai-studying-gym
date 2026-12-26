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
      id: "intro-1",
      kicker: "Stereo Triangulation",
      title: "Why Narrow Camera Baselines Amplify Depth Noise",
      body: "Two cameras placed only 15 cm apart turn tiny pixel matching errors into large range error at distance $Z$, a real ray-geometry limit. Stereo baseline $B$ separates camera centers, focal length $f$ sets angular resolution, and pixel noise $\\sigma_{\\text{px}}$ jitters each match along Camera 2's slanted blue epipolar lines ($x_2^\\top F x_1 = 0$, fundamental matrix $F$). On the left (or top), 8-point RANSAC splits green consensus inliers from red outliers; the right (or bottom) blue $1/B$ curve and orange dot plot $\\sigma_Z \\approx Z^2\\sigma_{\\text{px}}/(fB)$ (0.60 m error at $B = 0.15$ m).",
      callout:
        "Triangulation depth error grows inversely with stereo baseline $B$ and quadratically with scene distance $Z$.",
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
      body: "When consecutive video frames arrive milliseconds apart, estimating motion between them yields optical flow $(u, v)$, the horizontal and vertical pixel velocity. Assuming constant brightness gives one constraint, $I_x u + I_y v + I_t = 0$, where $I_x, I_y$ are spatial gradients and $I_t$ is temporal change. Lucas-Kanade pools those equations inside a 5x5 patch $W$ into a 2x2 structure tensor $M$. On this straight 1D edge, parallel gradient vanishes ($\\lambda_1 = 1.745$, $\\lambda_2 = 0.000$), trapping the blue arrow at normal flow $(1.50, 0.00)$ instead of the green true velocity $(1.50, 1.00)$.",
      callout:
        "Only 2D corners with two large structure-tensor eigenvalues pin down the full velocity vector locally.",
      presetPatch: { view: "flow", flowTexture: "edge" }
    },
    {
      id: "intro-3",
      kicker: "Monocular Depth",
      title: "Single-Image Depth Carries Unknown Scale and Shift",
      body: "A single camera frame suffers gauge ambiguity: without metric priors, a close toy car looks identical to a distant full-size sedan, and public datasets record depth with incompatible scales and offsets. MiDaS resolves this using Scale-and-Shift-Invariant (SSI) loss, solving per-image least-squares affine scale $s^*$ and shift $t^*$ to snap raw red dashed predictions onto green ground truth (blue curve). At Depth Scale 1.8x and Depth Shift 2.6 m, naive L1 error balloons to 5.58 m while SSI error stays 0.007 m; at 2.3x and 4.0 m, naive L1 hits 8.85 m versus 0.007 m SSI.",
      callout:
        "Scale-and-shift-invariant alignment lets one monocular backbone learn across incompatible depth sensors.",
      presetPatch: { view: "ssi", monocularScale: 1.8, monocularShift: 2.6 }
    },
    {
      id: "intro-4",
      kicker: "Shared-Frame 3D",
      title: "DUSt3R Regresses Pointmaps Without Known Extrinsics",
      body: "Classical reconstruction chains calibration, RANSAC, and triangulation across separate brittle stages. Building toward active multi-view perception from [Lab V.4](#lab=generative-perception-active-eig-world-eval), DUSt3R regresses two dense 3D pointmaps $X_1$ and $X_2$ directly in View 1 coordinates without known camera extrinsics. On the left (or top) top-down map, blue View 1 circles and orange View 2 crosses fuse together via closed-form Sim(3) Horn quaternion Procrustes alignment (positive scale $s > 0$, rotation $R \\in SO(3)$ as in [Lab 4.4](#lab=so3-quaternions-lie-algebra), translation $t$), holding RMSE below 0.01 m across wide yaw.",
      callout:
        "Direct two-view 3D pointmap regression unifies matching, depth, and relative pose into one geometric representation.",
      presetPatch: { view: "dust3r", baselineM: 1.2, camYawDeg: 18, monocularScale: 1.6 }
    }
  ],

  steps: [
    {
      id: "step-1",
      title: "Widen Baseline to Collapse Stereo Depth Uncertainty",
      body: "The left (or top) frame draws slanted blue epipolar lines on Camera 2 where each Camera 1 ray can intersect; true green matches sit along those lines while red false matches are rejected by 8-point RANSAC consensus. At your starting Baseline of 0.25 m on the right (or bottom) hyperbolic curve, shallow ray angles amplify pixel jitter to 0.40 m triangulation error ($\\sigma_Z = 0.41$ m). Drag the bottom handle or raise Baseline (m) to at least 1.50 m and watch error fall roughly 6x down to 0.06 m ($\\sigma_Z = 0.07$ m).",
      tryPrompt: "Raise Baseline to 1.50 m or higher in Epipolar view.",
      presetPatch: {
        view: "epipolar",
        baselineM: 0.25,
        camYawDeg: 12,
        matchNoisePx: 1.4,
        outlierPct: 25
      },
      visibleControls: ["view", "baselineM", "matchNoisePx", "outlierPct"],
      focusHandles: ["sim-handle"],
      takeaway:
        "Widening stereo baseline directly shrinks triangulation depth variance in inverse proportion to baseline.",
      whyExplanation:
        "With cameras close together, both viewing rays travel almost parallel, so a 1.4 px disparity mistake slides their estimated crossing point dramatically farther forward or back along depth. Separating the cameras widens the triangulation triangle, shrinking sensitivity proportionally to $1/B$ without changing image resolution or RANSAC.",
      goal: {
        prompt: "Raise Baseline to 1.50 m or higher in Epipolar view.",
        check: (sim: LabV5Sim) => sim.view === "epipolar" && sim.baselineM >= 1.5,
        progressText: (sim: LabV5Sim) =>
          `Baseline = ${sim.baselineM.toFixed(2)} m (target >= 1.50 m)`
      },
      formalization: {
        label: "Epipolar Constraint & Triangulation Uncertainty",
        formula: "x_2^{\\top} F x_1 = 0, \\qquad \\sigma_Z \\approx \\frac{Z^2 \\,\\sigma_{\\text{px}}}{f\\,B}"
      },
      microCheck: {
        question: "Why does triangulation depth uncertainty grow so rapidly when the stereo baseline shrinks toward zero?",
        options: [
          "The fundamental matrix becomes strictly diagonal with zero determinant",
          "Rays from the two cameras become nearly parallel so small pixel errors shift their intersection far in depth",
          "8-point RANSAC discards all inlier correspondences below 1 meter",
          "Image resolution drops linearly with camera separation"
        ],
        correctIndex: 1,
        explanation:
          "At small baselines, the viewing rays meet at an acute angle, so a tiny disparity shift moves the triangulated 3D intersection sharply along the viewing ray."
      }
    },
    {
      id: "step-2",
      title: "Break the Optical Flow Aperture Ambiguity at a Corner",
      body: "Look at the 5x5 grayscale patch on the left (or top): it shows a vertical 1D edge moving diagonally right and down at true green flow $(1.50, 1.00)$. Because brightness changes only horizontally across the wall, the blue Lucas-Kanade arrows recover normal flow $(1.50, 0.00)$ and miss the vertical slide. On the right (or bottom), eigenvalue $\\lambda_1 = 1.745$ towers over $\\lambda_2 = 0.000$, creating an orange dashed constraint line of valid solutions. Switch Patch Texture to 2D Corner to add vertical gradient and unlock the full vector.",
      tryPrompt: "Switch to Optical Flow view and set Patch Texture to 2D Corner.",
      presetPatch: { view: "flow", flowTexture: "edge" },
      bridgePages: [
        {
          id: "bridge-v5-2",
          kicker: "Small-Baseline Motion",
          title: "From Wide-Baseline Geometry to Pixel-Level Optical Flow",
          body: "Moving from wide stereo pairs to consecutive video frames shrinks the camera gap from meters down to milliseconds. Here triangulation geometry gives way to local optical flow, tracking how pixel patterns slide across the image plane over one tick. The bottleneck is no longer ray angle, but texture geometry inside the tracking window: a window containing only a straight edge cannot tell motion along the contour from motion across it, causing the classic aperture problem.",
          callout:
            "Dense methods like RAFT resolve flat and edge ambiguities globally using all-pairs correlation volumes."
        }
      ],
      visibleControls: ["view", "flowTexture"],
      focusHandles: ["sim-handle"],
      takeaway:
        "A 2D corner produces two large structure-tensor eigenvalues, curing the 1D aperture ambiguity locally.",
      whyExplanation:
        "Brightness constancy supplies one linear equation in two unknowns $(u, v)$ per pixel. Along a straight edge every patch pixel produces the same parallel equation, leaving a rank-1 structure tensor whose nullspace slides freely along the contour. Introducing a perpendicular corner edge supplies an independent constraint line, making the tensor rank 2 ($\\lambda_1 = 1.016, \\lambda_2 = 0.517$) with one unique crossing at $(1.50, 1.00)$.",
      goal: {
        prompt: "Switch to Optical Flow view and set Patch Texture to 2D Corner.",
        check: (sim: LabV5Sim) => sim.view === "flow" && sim.flowTexture === "corner",
        progressText: (sim: LabV5Sim) =>
          `Texture = ${sim.flowTexture === "corner" ? "2D Corner" : "1D Edge"}`
      },
      formalization: {
        label: "Lucas-Kanade Structure Tensor & Brightness Constancy",
        formula: "M = \\sum_{(x,y) \\in W} \\begin{bmatrix} I_x^2 & I_x I_y \\\\ I_x I_y & I_y^2 \\end{bmatrix}, \\qquad I_x u + I_y v + I_t = 0"
      },
      microCheck: {
        question: "What structure-tensor signature signals that a local patch suffers from the aperture problem?",
        options: [
          "Both eigenvalues are huge and exactly equal",
          "The determinant is negative due to complex image gradients",
          "One eigenvalue is large while the second eigenvalue is near zero",
          "Temporal intensity derivatives vanish everywhere on a moving edge"
        ],
        correctIndex: 2,
        explanation:
          "A rank-1 edge has gradients only perpendicular to the contour, giving one dominant eigenvalue and a near-zero second eigenvalue, so parallel motion cannot be resolved."
      }
    },
    {
      id: "step-3",
      title: "Expose Scale-Shift Ambiguity vs MiDaS SSI Alignment",
      body: "In Monocular SSI view, the left (or top) curve compares true depth (green), raw monocular predictions (red dashed), and SSI-aligned predictions (blue). Starting at Depth Scale 1.00x and Depth Shift 0.0 m, the curves overlap cleanly with naive L1 error at just 0.01 m. Raise Depth Scale to at least 2.00x and Depth Shift (m) to at least 3.0 m to introduce a steep affine stretch and offset: naive L1 shoots past 6.73 m on the right (or bottom) bar chart, while least-squares SSI alignment recovers the shape at 0.007 m error.",
      tryPrompt: "In Monocular SSI view, set Depth Scale >= 2.0x and Depth Shift >= 3.0 m.",
      presetPatch: { view: "ssi", monocularScale: 1.0, monocularShift: 0.0 },
      bridgePages: [
        {
          id: "bridge-v5-3",
          kicker: "Single-View Depth",
          title: "When Only One Image Is Available, Metric Scale Disappears",
          body: "Stereo triangulation and optical flow both rely on matching features across at least two camera frames. Embodied robots often must infer geometry from a single monocular photo, and foundation depth models must combine diverse training datasets whose sensors measure disparity or depth in different unknown units and zero offsets. Without a scale-and-shift-invariant objective, mixing those incompatible labels forces the neural network to fight contradictory metric errors rather than learning clean 3D shape.",
          callout:
            "MiDaS fits optimal scale and shift per image before evaluating depth accuracy."
        }
      ],
      visibleControls: ["view", "monocularScale", "monocularShift"],
      focusHandles: ["sim-handle"],
      takeaway:
        "MiDaS scale-and-shift-invariant alignment isolates relative 3D scene structure from unknown global affine factors.",
      whyExplanation:
        "Relative depth structure depends on depth ordering and ratios between scene surfaces, not on an arbitrary global multiplier or additive offset. Raw L1 penalizes that harmless gauge mismatch heavily, drowning out geometric signal. Fitting $(s^*, t^*)$ per image cancels the affine distortion before scoring, keeping the residual purely focused on structural accuracy.",
      goal: {
        prompt: "In Monocular SSI view, set Depth Scale >= 2.00x and Depth Shift >= 3.0 m.",
        check: (sim: LabV5Sim) =>
          sim.view === "ssi" && sim.monocularScale >= 2.0 && sim.monocularShift >= 3.0,
        progressText: (sim: LabV5Sim) =>
          `Scale = ${sim.monocularScale.toFixed(2)}x (>= 2.00), Shift = ${sim.monocularShift.toFixed(1)} m (>= 3.0)`
      },
      formalization: {
        label: "MiDaS Scale-and-Shift-Invariant (SSI) Loss",
        formula: "\\mathcal{L}_{\\text{SSI}}(\\hat{d}, d^*) = \\min_{s, t} \\frac{1}{M} \\sum_{i=1}^{M} \\left| (s\\,\\hat{d}_i + t) - d_i^* \\right|",
        citations: ["ranftl2020midas"]
      },
      microCheck: {
        question: "Why does MiDaS align each prediction with an optimal scale and shift before computing its training loss?",
        options: [
          "To force every camera to share identical focal length and sensor width",
          "To evaluate relative scene geometry consistently across datasets with unknown metric scale and offset",
          "To convert RGB color channels into optical flow vectors",
          "To eliminate all depth discontinuities at object boundaries"
        ],
        correctIndex: 1,
        explanation:
          "Different depth datasets provide disparity or depth up to unknown scale and shift; SSI alignment makes training invariant to those dataset-specific affine gauges."
      }
    },
    {
      id: "step-4",
      title: "Align Uncalibrated DUSt3R Pointmaps via Sim(3)",
      body: "The left (or top) top-down $(X, Z)$ map shows Camera 1 (blue) and Camera 2 (orange with its yaw arrow) observing shared scene points. Rather than requiring pre-calibrated camera extrinsics, DUSt3R regresses both View 1 circles and View 2 crosses in one reference frame and aligns them with Sim(3) Procrustes similarity recovery (matching the rigid 3D rotations from [Lab 4.4](#lab=so3-quaternions-lie-algebra)). Starting at 8 deg, rotate Camera Yaw (deg) magnitude to 25 deg or higher to verify alignment RMSE stays below 0.01 m.",
      tryPrompt: "Switch to DUSt3R 3D view and set Camera Yaw magnitude to 25 deg or higher.",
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
          body: "So far we solved three separate subproblems: wide-baseline epipolar matching, frame-to-frame optical flow, and single-view relative depth. Classical 3D mapping chains them sequentially, meaning an early calibration slip breaks every downstream step. DUSt3R unifies the pipeline by predicting paired dense 3D pointmaps for both views directly inside View 1's coordinate system. Combined with active viewpoint planning from [Lab V.4](#lab=generative-perception-active-eig-world-eval), this lets robots fuse uncalibrated scenes directly.",
          callout:
            "Expressing both views in View 1 coordinates turns multi-view reconstruction into direct Sim(3) pointmap registration."
        }
      ],
      visibleControls: ["view", "baselineM", "camYawDeg", "monocularScale"],
      focusHandles: ["sim-handle"],
      takeaway:
        "Sim(3) Procrustes alignment recovers scale, rotation, and translation directly from DUSt3R pointmaps.",
      whyExplanation:
        "Because pixel-aligned pointmap predictions already encode 3D correspondences across both views up to one global scale factor, closed-form Horn quaternion Procrustes alignment finds the unique optimal scale, rotation matrix, and translation minimizing squared point gaps. That single algebraic step stays accurate even across wide camera rotations where small-baseline flow assumptions fail.",
      goal: {
        prompt: "Switch to DUSt3R 3D view and set Camera Yaw magnitude to 25 deg or higher.",
        check: (sim: LabV5Sim) => sim.view === "dust3r" && Math.abs(sim.camYawDeg) >= 25,
        progressText: (sim: LabV5Sim) =>
          `Yaw = ${sim.camYawDeg} deg (target |yaw| >= 25 deg)`
      },
      formalization: {
        label: "DUSt3R Sim(3) Pointmap Alignment",
        formula: "s^*, R^*, t^* = \\arg\\min_{s > 0,\\, R \\in SO(3),\\, t} \\sum_{i=1}^{N} \\left\\| s\\, R\\, X_{2,i} + t - X_{1,i} \\right\\|_2^2",
        citations: ["wang2024dust3r"]
      },
      microCheck: {
        question: "What key representation shift allows DUSt3R to reconstruct 3D scenes from two uncalibrated images in one step?",
        options: [
          "Regressing both views as dense 3D pointmaps expressed in the first camera coordinate frame",
          "Requiring exact GPS and IMU extrinsics before running inference",
          "Quantizing pixel disparities into 1D horizontal scanlines only",
          "Training a separate optical flow solver for every camera focal length"
        ],
        correctIndex: 0,
        explanation:
          "Predicting both pointmaps in View 1's coordinate system embeds relative pose and 3D structure jointly, allowing closed-form alignment without pre-calibrated extrinsics."
      }
    }
  ],

  masteryQuiz: [
    {
      id: "q1",
      title: "Stereo Triangulation Scaling",
      question: "How does geometric triangulation depth error scale with stereo baseline B and scene range Z?",
      options: [
        "It decreases linearly with distance Z and grows quadratically with baseline B",
        "It grows quadratically with range Z and inversely with baseline B",
        "It stays constant regardless of baseline once intrinsics are calibrated",
        "It depends solely on the number of RANSAC iterations"
      ],
      correctIndex: 1,
      hint: "Think about ray intersection geometry when distance doubles or cameras move closer together.",
      explanation:
        "From disparity geometry, depth uncertainty scales approximately as Z squared times pixel noise divided by focal length times baseline, so narrow baselines blow up far-range error."
    },
    {
      id: "q2",
      title: "Optical Flow Aperture Problem",
      question: "Why can Lucas-Kanade optical flow only recover normal flow along a straight 1D edge?",
      options: [
        "Because edges always move faster than the camera frame rate",
        "Because pixel intensities become negative near edge boundaries",
        "Because brightness constancy provides only one constraint equation along the gradient, leaving tangential flow unobservable",
        "Because RAFT correlation volumes cannot represent horizontal displacements"
      ],
      correctIndex: 2,
      hint: "Consider the rank of the 2x2 structure tensor when spatial derivatives vanish parallel to the edge.",
      explanation:
        "A 1D edge has zero derivative parallel to the contour, so the structure tensor has rank 1 and any velocity shift parallel to the edge leaves pixel brightness unchanged."
    },
    {
      id: "q3",
      title: "MiDaS SSI Loss",
      question: "What problem does the scale-and-shift-invariant loss in MiDaS solve when mixing monocular depth datasets?",
      options: [
        "It removes incompatible global scale and depth-offset conventions across datasets before scoring error",
        "It forces single images to recover exact metric distances without any priors",
        "It eliminates the need for convolutional or transformer decoders",
        "It guarantees zero epipolar error for 8-point RANSAC"
      ],
      correctIndex: 0,
      hint: "Think about why relative depth or disparity datasets differ by an affine factor.",
      explanation:
        "Monocular datasets carry inconsistent global scales and shifts; fitting an optimal per-image affine transform aligns predictions to ground truth before measuring loss."
    },
    {
      id: "q4",
      title: "RANSAC & Epipolar Geometry",
      question: "How does 8-point RANSAC filter wrong feature correspondences between two camera views?",
      options: [
        "By enforcing identical RGB brightness on all matching patches",
        "By discarding points whose vertical image coordinates differ by more than 1 pixel",
        "By averaging all matches first and thresholding Euclidean 3D distance",
        "By sampling minimal 8-point sets to propose candidate fundamental matrices and counting matches with small epipolar distance"
      ],
      correctIndex: 3,
      hint: "Recall how candidate geometric models score consensus inliers under the epipolar line constraint.",
      explanation:
        "Each minimal 8-point sample defines a candidate fundamental matrix; true correspondences lie near their epipolar lines, enabling consensus selection even under heavy outlier contamination."
    },
    {
      id: "q5",
      title: "DUSt3R Pointmap Regression",
      question: "How does DUSt3R register two uncalibrated pointmaps into a single metric-consistent 3D reconstruction?",
      options: [
        "By running 1D Lucas-Kanade flow across depth histograms",
        "By solving closed-form Sim(3) Procrustes alignment between corresponding pointmaps predicted in a shared reference frame",
        "By discarding all points farther than the stereo baseline",
        "By freezing camera yaw at zero degrees during training"
      ],
      correctIndex: 1,
      hint: "Consider what geometric transform aligns two 3D point clouds that differ by rotation, translation, and scale.",
      explanation:
        "Because both views are predicted in a shared frame up to global scale, Sim(3) Procrustes alignment recovers optimal scale, rotation, and translation directly."
    }
  ],

  diveDeeper: [
    {
      id: "dd-midas",
      title: "MiDaS Scale-and-Shift-Invariant Monocular Depth",
      category: "theory",
      markdown:
        "Ranftl et al. (2020) showed that training monocular depth networks across heterogeneous stereo, laser, and structure-from-motion datasets succeeds when predictions and ground truth are aligned up to per-image affine scale and shift in disparity space.",
      formula:
        "\\mathcal{L}_{\\text{SSI}}(\\hat{d}, d^*) = \\frac{1}{2M} \\sum_{i=1}^{M} \\rho\\!\\left(s(\\hat{d})\\,\\hat{d}_i + t(\\hat{d}) - d_i^*\\right)",
      citations: ["ranftl2020midas"]
    },
    {
      id: "dd-dust3r",
      title: "DUSt3R Shared-Frame Two-View Pointmaps",
      category: "architecture",
      markdown:
        "Wang et al. (2024) unified relative pose estimation, focal length recovery, and dense 3D reconstruction by regressing paired pixel-aligned 3D pointmaps in View 1 coordinates, turning multi-view fusion into global pointmap alignment.",
      formula:
        "\\mathcal{L}_{\\text{regr}}(v, i) = \\left\\| \\frac{1}{z_v} X_i^{v,1} - \\frac{1}{\\bar{z}_v} \\bar{X}_i^{v,1} \\right\\|_2",
      citations: ["wang2024dust3r"]
    },
    {
      id: "dd-epipolar-flow",
      title: "Classical Epipolar RANSAC vs Dense Geometric Foundations",
      category: "systems",
      markdown:
        "Classical visual geometry chains local corner tracking, 8-point RANSAC over the epipolar constraint, and DLT triangulation, where baseline geometry governs depth variance; modern pointmap backbones amortize this cascade end-to-end.",
      citations: ["wang2024dust3r", "ranftl2020midas"]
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
