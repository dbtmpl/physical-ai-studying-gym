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
      body: "Hold your thumb out at arm's length and blink alternately between your left and right eyes. Your thumb jumps sideways because your eyes sit apart by a **stereo baseline** $B$, whereas a distant mountain barely shifts at all. When two cameras sit only `15 cm` apart, their viewing rays meet at a razor-thin angle, so tiny pixel matching jitter $\\sigma_{\\text{px}}$ slides their triangulated intersection far forward or back along distance $Z$. This $\\sigma_Z \\approx Z^2\\sigma_{\\text{px}}/(f B)$ sensitivity (with focal length $f$) is a **real geometric physics limit**, not a neural defect.\n\nLook at this screen right now. On the left (or top), slanted blue **epipolar lines** on Camera 2 show the exact 1D line where each Camera 1 ray can project ($x_2^\\top F x_1 = 0$, governed by the **fundamental matrix** $F$). **8-point RANSAC** separates green consensus inliers from red mismatched outliers. On the right (or bottom), the blue hyperbolic $1/B$ curve and orange dot plot theoretical depth uncertainty versus baseline (`0.60 m` error at `B = 0.15 m`) above the draggable handle. Next, we shrink the camera gap down to consecutive video frames and meet the optical flow aperture problem.",
      callout: "Triangulation depth error scales inversely with stereo baseline $B$ and quadratically with scene distance $Z$.",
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
      body: "Slide 1 triangulated depth across two cameras separated in space. When a single camera records consecutive video frames milliseconds apart, estimating how pixels move yields **optical flow** $(u, v)$, the horizontal and vertical pixel velocity. Assuming a moving point keeps constant brightness supplies one linear equation per pixel, $I_x u + I_y v + I_t = 0$, where $I_x$ and $I_y$ are spatial brightness slopes and $I_t$ is brightness change over time. Because one equation cannot solve two unknowns $(u, v)$, **Lucas-Kanade** pools equations across a $5 \\times 5$ patch $W$ into a $2 \\times 2$ **structure tensor** $M$.\n\nImagine watching a spinning barber pole through a tiny circular keyhole: you see stripes rising, yet cannot tell if the pole slides straight up or diagonally. That illusion is the **aperture problem**. On the left (or top) $5 \\times 5$ patch right now, a straight vertical 1D edge moves diagonally along green true velocity `(1.50, 1.00)`. Because vertical brightness slope vanishes, the right (or bottom) structure tensor drops to rank `1` ($\\lambda_1 = 1.745, \\lambda_2 = 0.000$), trapping blue Lucas-Kanade at normal flow `(1.50, 0.00)` along the dashed orange ambiguity line. Next, we ask what happens when only a single photo is available.",
      callout: "Only 2D corners with two large structure-tensor eigenvalues pin down the full local velocity vector.",
      presetPatch: { view: "flow", flowTexture: "edge" }
    },
    {
      id: "intro-3",
      kicker: "Monocular Depth",
      title: "Single-Image Depth Carries Unknown Scale and Shift",
      body: "Slides 1 and 2 extracted 3D geometry and motion from pairs of frames, yet robots frequently have to interpret a single monocular photo. One image suffers **perspective gauge ambiguity**: without metric priors, a small toy car close to the lens casts the exact same image as a full-size sedan far down the road. Worse still, public depth training datasets come from wildly different sensors (stereo rigs, laser scanners, structured light) recorded with incompatible global scales and zero offsets.\n\n**MiDaS** trains one unified monocular backbone across all those datasets using **Scale-and-Shift-Invariant (SSI) loss**. Before measuring accuracy on each image, SSI solves least-squares optimal scale $s^*$ and offset $t^*$ to snap raw predictions onto ground truth. Look at the left (or top) depth curves right now (Depth Scale `1.8x`, Depth Shift `2.6 m`): red dashed raw predictions float far above green ground truth, driving naive L1 error to `5.58 m` on the right (or bottom) bars (`8.85 m` at `2.3x` and `4.0 m`), while blue SSI-aligned depth hugs ground truth at just `0.007 m`. Next, we see how modern pointmap networks unify two-view geometry without pre-calibration.",
      callout: "Scale-and-shift-invariant alignment lets one monocular model learn geometry across incompatible depth datasets.",
      presetPatch: { view: "ssi", monocularScale: 1.8, monocularShift: 2.6 }
    },
    {
      id: "intro-4",
      kicker: "Shared-Frame 3D",
      title: "DUSt3R Regresses Pointmaps Without Known Extrinsics",
      body: "Slides 1 through 3 walked through three classic stages: epipolar matching, optical flow, and monocular depth. Traditional 3D reconstruction chains camera calibration, feature matching, RANSAC, and triangulation sequentially, meaning a single early error ruins the entire 3D map. Building toward active multi-view perception from [Lab V.4](#lab=generative-perception-active-eig-world-eval), **DUSt3R** collapses that fragile cascade by training a Vision Transformer to predict two dense 3D **pointmaps** $X_1$ and $X_2$ directly inside Camera 1's coordinate system, with zero prior knowledge of camera extrinsics.\n\nLook at the **DUSt3R 3D** view on screen right now. On the left (or top) top-down $(X, Z)$ map, Camera 1 (blue dot) and Camera 2 (orange dot with yaw arrow) observe shared 3D scene points. Because both predicted pointmaps already live in a shared frame up to one global similarity factor, closed-form **Sim(3) Horn quaternion Procrustes alignment** recovers positive scale $s > 0$, 3D rotation $R \\in SO(3)$ ([Lab 4.4](#lab=so3-quaternions-lie-algebra)), and translation $t$ in one algebraic step, locking orange View 2 crosses onto blue View 1 circles with RMSE below `0.01 m`. Next, you will take the controls across all four views.",
      callout: "Regressing both views as 3D pointmaps in View 1 coordinates unifies matching, depth, and pose in one representation.",
      presetPatch: { view: "dust3r", baselineM: 1.2, camYawDeg: 18, monocularScale: 1.6 }
    }
  ],

  steps: [
    {
      id: "step-1",
      title: "Widen Baseline to Collapse Stereo Depth Uncertainty",
      body: "Let us verify the real ray-geometry baseline limit from Slide 1 directly on the **Epipolar** view. On the left (or top) Camera 2 image, slanted blue epipolar lines trace where each Camera 1 ray can intersect; green dots mark true consensus matches surviving 8-point RANSAC, while red squares mark rejected outlier correspondences. On the right (or bottom), the orange dot sits high up the steep left edge of the blue $1/B$ hyperbola.\n\nAt the narrow starting separation (`0.25 m`), shallow ray angles amplify `1.4 px` matching jitter into roughly `0.40 m` of triangulation depth error ($\\sigma_Z = 0.41$ m). Separate the two cameras using the bottom handle or slider until the orange dot slides down onto the flat wide-baseline tail and theoretical depth uncertainty drops below `0.08 m`.",
      tryPrompt: "Widen the camera separation in the Epipolar view until the viewing rays cross cleanly and triangulation depth uncertainty collapses below 0.08 m.",
      presetPatch: {
        view: "epipolar",
        baselineM: 0.25,
        camYawDeg: 12,
        matchNoisePx: 1.4,
        outlierPct: 25
      },
      visibleControls: ["view", "baselineM", "matchNoisePx", "outlierPct"],
      focusHandles: ["sim-handle"],
      takeaway: "Widening the stereo baseline shrinks triangulation depth uncertainty inversely as $1/B$ without altering image resolution.",
      whyExplanation: "You just moved from an ill-conditioned narrow-baseline triangle to a well-conditioned wide-baseline triangle. When two cameras sit close together, their viewing rays run almost parallel, so a `1.4 px` pixel-matching mistake shifts their estimated intersection dramatically in range. Increasing baseline $B$ widens the intersection angle, cutting $\\sigma_Z \\approx Z^2\\sigma_{\\text{px}}/(f B)$ by roughly $6\\times$ down to `0.07 m` while RANSAC inlier recovery stays intact.",
      goal: {
        prompt: "Enter a wide-baseline stereo regime in Epipolar view where theoretical depth uncertainty $\\sigma_Z$ drops below `0.08 m`.",
        hint: "Because depth error scales inversely with camera separation ($1/B$), drag the baseline handle rightward or raise Baseline (m) along the flat right side of the curve.",
        check: (sim: LabV5Sim) => sim.view === "epipolar" && sim.baselineM >= 1.5,
        progressText: (sim: LabV5Sim) => `Baseline = ${sim.baselineM.toFixed(2)} m`
      },
      formalization: {
        label: "Epipolar Constraint & Triangulation Uncertainty",
        formula: "x_2^{\\top} F x_1 = 0, \\qquad \\sigma_Z \\approx \\frac{Z^2 \\,\\sigma_{\\text{px}}}{f\\,B}"
      },
      microCheck: {
        question: "A stereo camera rig has fixed focal length $f$ and pixel matching noise $\\sigma_{\\text{px}}$. If a pedestrian walks twice as far away (range $Z$ doubles from `10 m` to `20 m`), how much wider must baseline $B$ be to keep depth uncertainty $\\sigma_Z$ unchanged?",
        options: [
          "Half as wide, because distant objects have smaller pixel disparity.",
          "Twice as wide, because depth error grows linearly with distance $Z$.",
          "Four times as wide, because $\\sigma_Z \\approx Z^2\\sigma_{\\text{px}}/(f B)$ grows quadratically with range $Z$ and inversely with baseline $B$.",
          "Baseline has no effect once 8-point RANSAC filters out red outliers."
        ],
        correctIndex: 2,
        hint: "Plug $2Z$ into $Z^2 / B$ and solve for the factor by which $B$ must grow to hold the ratio constant.",
        explanation: "Doubling distance $Z$ quadruples $Z^2$ in the numerator of $\\sigma_Z \\approx Z^2\\sigma_{\\text{px}}/(f B)$, so maintaining identical metric precision requires quadrupling the stereo baseline $B$."
      }
    },
    {
      id: "step-2",
      title: "Break the Optical Flow Aperture Ambiguity at a Corner",
      body: "Step 1 solved wide-baseline triangulation; now switch to the **Optical Flow** view to cure the local aperture problem from Slide 2. On the left (or top), a $5 \\times 5$ grayscale patch displays a straight vertical 1D edge sliding diagonally right and down at true green velocity `(1.50, 1.00)`. Because intensity changes only horizontally across the stripe, the blue Lucas-Kanade arrows recover only horizontal normal flow `(1.50, 0.00)` and completely miss the vertical motion.\n\nOn the right (or bottom), eigenvalue $\\lambda_1 = 1.745$ dwarfs $\\lambda_2 = 0.000$, leaving an entire dashed orange vertical line of equally valid velocity solutions. Change the patch texture to a pattern carrying gradients along two independent directions so the structure tensor reaches full rank `2` and the blue arrow snaps directly onto the green true vector.",
      tryPrompt: "In the Optical Flow view, cure the rank-1 aperture ambiguity so both structure-tensor eigenvalues grow large and Lucas-Kanade recovers the full diagonal velocity.",
      presetPatch: { view: "flow", flowTexture: "edge" },
      bridgePages: [
        {
          id: "bridge-v5-2",
          kicker: "Small-Baseline Motion",
          title: "From Wide-Baseline Geometry to Pixel-Level Optical Flow",
          body: "Step 1 separated two cameras by meters to measure 3D depth. Moving to consecutive video frames shrinks the gap from meters down to milliseconds, shifting the problem from wide-baseline triangulation to local **optical flow**: tracking how pixel patterns slide across the image plane over one tick.\n\nHere the limiting factor is no longer ray angle, but local image texture inside the tracking window. Brightness constancy provides only one linear equation in two velocity unknowns $(u, v)$ per pixel. A window viewing only a straight 1D edge repeats parallel equations and cannot observe motion sliding along the contour, triggering the classic aperture problem. Next, you will add a second gradient direction to lock down unique 2D motion.",
          callout: "Modern dense optical flow networks like RAFT resolve flat and edge ambiguities globally using all-pairs correlation volumes."
        }
      ],
      visibleControls: ["view", "flowTexture"],
      focusHandles: ["sim-handle"],
      takeaway: "A 2D corner yields two large structure-tensor eigenvalues, giving two intersecting constraints that cure the local aperture problem.",
      whyExplanation: "You just upgraded the $2 \\times 2$ Lucas-Kanade structure tensor from rank `1` to rank `2`. On a straight edge, every patch pixel produces the same parallel brightness equation, leaving a nullspace along the contour so vertical flow disappears. Switching to a 2D corner adds perpendicular vertical intensity slopes, lifting $\\lambda_2$ from `0.000` to `0.517` so two orthogonal green constraint lines intersect uniquely at `(1.50, 1.00)`.",
      goal: {
        prompt: "Eliminate the rank-1 aperture ambiguity in Optical Flow view so both eigenvalues become substantial and solved flow matches true flow `(1.50, 1.00)`.",
        hint: "A straight 1D edge has zero brightness slope along the stripe. Switch Patch Texture to a 2D Corner with both horizontal and vertical gradients.",
        check: (sim: LabV5Sim) => sim.view === "flow" && sim.flowTexture === "corner",
        progressText: (sim: LabV5Sim) => `Texture = ${sim.flowTexture === "corner" ? "2D Corner" : "1D Edge"}`
      },
      formalization: {
        label: "Lucas-Kanade Structure Tensor & Brightness Constancy",
        formula: "M = \\sum_{(x,y) \\in W} \\begin{bmatrix} I_x^2 & I_x I_y \\\\ I_x I_y & I_y^2 \\end{bmatrix}, \\qquad I_x u + I_y v + I_t = 0"
      },
      microCheck: {
        question: "A drone's visual odometry tracks points across a flat white ceiling (`lambda1 ≈ 0, lambda2 ≈ 0`), a long painted beam (`lambda1 >> lambda2 ≈ 0`), and a crisp window corner (`lambda1 ≈ 1.0, lambda2 ≈ 0.5`). Which region gives an invertible Lucas-Kanade structure tensor $M$?",
        options: [
          "The flat white ceiling, because zero brightness noise guarantees exact inversion.",
          "The long painted beam, because one dominant eigenvalue maximizes condition ratio.",
          "The crisp window corner, because two large eigenvalues make $M$ well-conditioned and uniquely invertible in both $u$ and $v$.",
          "All three regions equally once brightness constancy holds."
        ],
        correctIndex: 2,
        hint: "Recall that a $2 \\times 2$ symmetric matrix is stably invertible only when *both* eigenvalues are large.",
        explanation: "Flat regions have both eigenvalues near zero (no motion observable), 1D edges have rank 1 (only normal flow observable), and 2D corners have two large eigenvalues (Shi-Tomasi criterion), allowing full 2D velocity recovery."
      }
    },
    {
      id: "step-3",
      title: "Expose Scale-Shift Ambiguity vs MiDaS SSI Alignment",
      body: "Steps 1 and 2 relied on matching across pairs of frames. Now switch into the **Monocular SSI** view to inspect single-image gauge ambiguity from Slide 3. On the left (or top), three depth profiles trace a 12-point scene slice: green ground truth, red dashed raw monocular predictions, and blue SSI-aligned predictions. Starting at neutral scale (`1.00x`) and zero shift (`0.0 m`), all three curves overlap cleanly with naive L1 error at just `0.01 m`.\n\nRemember that different depth sensors report measurements up to arbitrary global scale stretches and additive zero offsets. Introduce both a strong positive stretch AND a large positive additive offset to create a severe affine gauge mismatch, then compare how fast the red naive L1 error bar shoots upward while green SSI-aligned L1 stays pinned near `0.007 m`.",
      tryPrompt: "In the Monocular SSI view, introduce a strong positive depth stretch and a large positive depth shift so naive L1 blows up past 6.5 m while SSI-aligned error stays near zero.",
      presetPatch: { view: "ssi", monocularScale: 1.0, monocularShift: 0.0 },
      bridgePages: [
        {
          id: "bridge-v5-3",
          kicker: "Single-View Depth",
          title: "When Only One Image Is Available, Metric Scale Disappears",
          body: "Stereo triangulation and optical flow both needed two camera frames to compare rays or track motion. When a robot inspects a single monocular frame, exact metric scale vanishes unless extra priors exist. Even harder, foundation monocular depth networks must combine dozens of training datasets whose sensors output inverse depth, disparity, or uncalibrated metric ranges with incompatible scales and offsets.\n\nIf you train with naive L1 error across those datasets, contradictory global units drown out true 3D shape gradients. **MiDaS** resolves this with **Scale-and-Shift-Invariant (SSI) loss**, fitting optimal per-image scale $s^*$ and shift $t^*$ before scoring shape error. Next, you will distort scale and shift dramatically to test SSI invariance.",
          callout: "MiDaS aligns each image's optimal affine scale and shift before evaluating structural depth error."
        }
      ],
      visibleControls: ["view", "monocularScale", "monocularShift"],
      focusHandles: ["sim-handle"],
      takeaway: "MiDaS scale-and-shift-invariant alignment isolates relative 3D scene structure from arbitrary global affine units.",
      whyExplanation: "You just exposed why naive L1 fails across mixed monocular depth datasets. Relative 3D geometry lives in depth ordering and surface proportions rather than global units or zero offsets. Stretching and shifting the prediction inflates naive L1 past `6.7 m` even though the underlying 3D shape is identical; solving closed-form least-squares $(s^*, t^*)$ cancels the affine distortion cleanly and recovers `0.007 m` structural error.",
      goal: {
        prompt: "Create a severe affine gauge mismatch (strong positive stretch and large positive offset) in Monocular SSI view where naive L1 climbs past `6.5 m` while SSI L1 stays below `0.02 m`.",
        hint: "Raise both Depth Scale and Depth Shift (m) far above their neutral starting values while watching the red Naive L1 bar soar and the green SSI bar stay tiny.",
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
        question: "A monocular network trained purely with MiDaS SSI loss outputs sharp relative depth maps, yet a robot arm still cannot compute exact gripper reach in centimeters from its raw output alone. Why?",
        options: [
          "SSI loss blurs every foreground object edge into uniform noise.",
          "Because SSI loss is invariant to global affine scale and shift, the network learns accurate relative depth structure up to an unknown global scale $s$ and offset $t$ that require metric anchoring.",
          "MiDaS predicts 2D optical flow vectors rather than depth values.",
          "SSI alignment only works when stereo baseline exceeds `1.5` meters."
        ],
        correctIndex: 1,
        hint: "Think about what information an invariant training objective intentionally discards.",
        explanation: "Making the loss invariant to $(s, t)$ lets MiDaS pool heterogeneous datasets cleanly, at the honest tradeoff that raw outputs are affine-invariant and need a metric cue (known camera height, LiDAR, or stereo) to recover absolute meters."
      }
    },
    {
      id: "step-4",
      title: "Align Uncalibrated DUSt3R Pointmaps via Sim(3)",
      body: "Step 3 recovered relative single-view shape; now switch to the **DUSt3R 3D** view to unify two uncalibrated camera views into one 3D frame. On the left (or top) top-down $(X, Z)$ map, Camera 1 (blue dot) and Camera 2 (orange dot with its yaw arrow) observe shared scene points. Instead of calibrating extrinsics first, DUSt3R regresses both View 1 blue circles and View 2 orange crosses in a common coordinate frame and aligns them via closed-form **Sim(3) Procrustes** similarity recovery (combining scale $s$, `SO(3)` rotation from [Lab 4.4](#lab=so3-quaternions-lie-algebra), and translation $t$).\n\nStarting from a modest `8`-degree camera turn, stress-test uncalibrated registration by rotating Camera 2 to a wide oblique yaw angle (either positive or negative). Watch the orange View 2 crosses remain tightly locked onto the blue View 1 circles while aligned pointmap RMSE stays below `0.01 m`.",
      tryPrompt: "In the DUSt3R 3D view, rotate the second camera to a wide oblique yaw angle (left or right) and verify that Sim(3) Procrustes alignment keeps pointmap RMSE near zero.",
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
          body: "Steps 1 through 3 tackled three distinct subproblems: wide-baseline epipolar matching, small-baseline optical flow, and single-view relative depth. Classical 3D mapping chains them sequentially, so any early calibration error or outlier failure breaks downstream geometry.\n\n**DUSt3R** unifies the pipeline by predicting paired dense 3D pointmaps for both views directly inside View 1's coordinate system. Combined with active viewpoint planning from [Lab V.4](#lab=generative-perception-active-eig-world-eval), this lets robots fuse uncalibrated scenes via direct **Sim(3) Procrustes alignment**. Next, you will stress-test wide camera yaw to see similarity alignment hold firm.",
          callout: "Expressing both views in View 1 coordinates reduces multi-view reconstruction to closed-form Sim(3) pointmap alignment."
        }
      ],
      visibleControls: ["view", "baselineM", "camYawDeg", "monocularScale"],
      focusHandles: ["sim-handle"],
      takeaway: "Closed-form Sim(3) Procrustes alignment recovers scale, rotation, and translation directly from shared-frame DUSt3R pointmaps.",
      whyExplanation: "You just stress-tested uncalibrated two-view registration across wide camera rotation. Because DUSt3R predicts both pixel-aligned 3D pointmaps inside View 1's coordinate frame up to one global scale factor, closed-form Horn quaternion Procrustes alignment recovers the exact optimal similarity transform $(s^*, R^*, t^*)$ minimizing squared 3D residuals. Unlike small-baseline optical flow, this algebraic alignment stays accurate (`< 0.01 m` RMSE) even across large oblique yaw angles.",
      goal: {
        prompt: "Test wide-angle uncalibrated registration in DUSt3R 3D view by rotating Camera Yaw into a wide oblique angle (left or right) while keeping alignment RMSE near zero.",
        hint: "Rotate Camera Yaw (deg) far from zero in either the positive or negative direction and watch the orange View 2 arrow turn while points stay aligned.",
        check: (sim: LabV5Sim) => sim.view === "dust3r" && Math.abs(sim.camYawDeg) >= 25,
        progressText: (sim: LabV5Sim) => `Yaw = ${sim.camYawDeg} deg`
      },
      formalization: {
        label: "DUSt3R Sim(3) Pointmap Alignment",
        formula: "s^*, R^*, t^* = \\arg\\min_{s > 0,\\, R \\in SO(3),\\, t} \\sum_{i=1}^{N} \\left\\| s\\, R\\, X_{2,i} + t - X_{1,i} \\right\\|_2^2",
        citations: ["wang2024dust3r"]
      },
      microCheck: {
        question: "Why does registering two DUSt3R pointmaps require a **Sim(3)** similarity transform $(s, R, t)$ rather than a rigid **SE(3)** transform $(R, t)$ alone?",
        options: [
          "Because uncalibrated image pairs have an unknown global scale factor, so aligning independent pairs requires recovering a positive scale $s > 0$ alongside rotation and translation.",
          "Because rigid 3D rotations $R \\in SO(3)$ cannot represent camera yaw angles above `15` degrees.",
          "Because DUSt3R drops the $Z$ depth coordinate and outputs 2D optical flow arrows.",
          "Because SE(3) transforms forbid any translation between Camera 1 and Camera 2."
        ],
        correctIndex: 0,
        hint: "Ask what geometric degree of freedom remains unobservable from uncalibrated RGB pairs without metric sensors.",
        explanation: "From uncalibrated images alone, absolute metric scale is ambiguous, so DUSt3R normalizes each pair's pointmaps by mean scene distance. Registering multiple pairs therefore requires Sim(3) alignment with scale $s > 0$."
      }
    }
  ],

  masteryQuiz: [
    {
      id: "q1",
      title: "Stereo Triangulation Scaling",
      question: "A warehouse stereo rig increases its camera baseline $B$ from `0.25 m` to `1.00 m` while observing a pallet at fixed distance $Z$. How does geometric triangulation depth error $\\sigma_Z$ respond?",
      options: [
        "It quadruples because wider cameras create larger perspective distortion.",
        "It shrinks by a factor of four, because $\\sigma_Z \\approx Z^2\\sigma_{\\text{px}}/(f B)$ scales inversely with baseline $B$.",
        "It stays strictly unchanged once intrinsic calibration is accurate.",
        "It drops to zero regardless of pixel matching noise $\\sigma_{\\text{px}}$."
      ],
      correctIndex: 1,
      hint: "Look at how $B$ enters the denominator of the triangulation uncertainty law.",
      explanation: "Triangulation error scales as $Z^2 \\sigma_{\\text{px}} / (f B)$. Quadrupling the baseline widens the ray intersection angle and cuts depth uncertainty by `4x` for the same range and pixel noise."
    },
    {
      id: "q2",
      title: "Optical Flow Aperture Problem",
      question: "Why can Lucas-Kanade optical flow only measure velocity perpendicular to a straight 1D edge inside a local patch?",
      options: [
        "Because straight edges always move faster than the camera shutter speed.",
        "Because brightness constancy fails whenever vertical velocity is nonzero.",
        "Because intensity gradient vanishes parallel to the edge, leaving a rank-1 structure tensor whose nullspace hides tangential motion along the contour.",
        "Because structure tensors require at least eight corresponding points like RANSAC."
      ],
      correctIndex: 2,
      hint: "Check the brightness constancy constraint $I_x u + I_y v + I_t = 0$ when $I_y = 0$.",
      explanation: "With zero spatial gradient along the contour, shifting the edge parallel to itself causes zero brightness change inside the aperture, making the tangential component locally unobservable."
    },
    {
      id: "q3",
      title: "MiDaS SSI Loss",
      question: "Why does naive L1 loss fail when training a single monocular depth network jointly across indoor Kinect scans, outdoor LiDAR, and stereo disparity datasets?",
      options: [
        "Each dataset records depth or disparity with incompatible global scales and offsets, so naive L1 penalizes harmless affine mismatches instead of 3D shape; MiDaS SSI aligns $(s, t)$ per image first.",
        "Naive L1 loss cannot backpropagate gradients through convolutional or transformer layers.",
        "Outdoor LiDAR datasets never contain foreground depth edges.",
        "Naive L1 requires precomputing an exact 8-point fundamental matrix per single photo."
      ],
      correctIndex: 0,
      hint: "Recall what happens to naive L1 error when a correct relative depth map is stretched by `2x` and shifted by `+3 m`.",
      explanation: "Different sensors use incompatible affine scales and zero offsets. Fitting optimal $(s^*, t^*)$ per image inside MiDaS SSI loss lets one backbone learn clean cross-dataset geometry."
    },
    {
      id: "q4",
      title: "RANSAC & Epipolar Geometry",
      question: "When `30%` of candidate feature matches between two camera views are wrong outliers, how does 8-point RANSAC recover a clean fundamental matrix $F$?",
      options: [
        "By fitting one least-squares fundamental matrix to all matches simultaneously and discarding the largest residuals afterward.",
        "By keeping only pairs whose horizontal pixel coordinates are identical.",
        "By averaging all pixel coordinates into a single centroid match before triangulation.",
        "By repeatedly sampling minimal 8-point subsets to propose candidate fundamental matrices and selecting the hypothesis with the largest consensus of low epipolar-error inliers."
      ],
      correctIndex: 3,
      hint: "Think about why minimal random sampling survives heavy outlier contamination where global least squares breaks.",
      explanation: "Even a few gross outliers corrupt global least squares. Sampling minimal 8-point sets repeatedly yields an outlier-free draw whose candidate $F$ attracts all true correspondences lying close to their epipolar lines."
    },
    {
      id: "q5",
      title: "DUSt3R Pointmap Regression",
      question: "How does DUSt3R bypass explicit feature matching, RANSAC, and known camera extrinsics when reconstructing 3D scenes from two uncalibrated images?",
      options: [
        "It runs 1D Lucas-Kanade optical flow across every pixel row independently.",
        "It regresses paired dense 3D pointmaps for both views directly inside View 1's coordinate frame, enabling closed-form Sim(3) Procrustes registration and pose recovery.",
        "It assumes Camera 1 and Camera 2 always share zero yaw and a fixed `1.0 m` baseline.",
        "It discards all 3D coordinates and outputs only a 2D segmentation mask."
      ],
      correctIndex: 1,
      hint: "Recall what shared coordinate representation unifies matching, depth, and relative pose in DUSt3R.",
      explanation: "Predicting both pixel-aligned pointmaps in View 1's frame embeds dense correspondence, depth, and relative pose in one representation, from which Sim(3) Procrustes alignment recovers global multi-view geometry."
    }
  ],

  diveDeeper: [
    {
      id: "dd-intro-1",
      slideId: "intro-1",
      title: "Fundamental Matrix, Epipolar Lines, and 8-Point RANSAC",
      category: "theory",
      markdown: "Two calibrated or uncalibrated views of a rigid 3D scene obey the bilinear epipolar constraint $x_2^{\\top} F x_1 = 0$, where $F \\in \\mathbb{R}^{3 \\times 3}$ has rank `2` (7 degrees of freedom) and maps any pixel $x_1$ in View 1 to its corresponding epipolar line $l_2 = F x_1$ in View 2. The normalized 8-point algorithm estimates $F$ linearly from eight matches and enforces rank `2` via SVD, while RANSAC wraps it in minimal random sampling to tolerate high outlier ratios via Sampson epipolar distance.",
      formula: "x_2^{\\top} F x_1 = 0, \\qquad d_{\\text{Sampson}}^2 = \\frac{(x_2^{\\top} F x_1)^2}{(F x_1)_1^2 + (F x_1)_2^2 + (F^{\\top} x_2)_1^2 + (F^{\\top} x_2)_2^2}",
      citations: ["barfoot2017", "dellaert2017fg"]
    },
    {
      id: "dd-intro-2",
      slideId: "intro-2",
      title: "Lucas-Kanade Normal Equations and Shi-Tomasi Corner Selection",
      category: "theory",
      markdown: "Linearizing brightness constancy $I(x + u, y + v, t + 1) \\approx I(x, y, t)$ yields $I_x u + I_y v + I_t = 0$. Minimizing squared residuals over a local window $W$ produces the $2 \\times 2$ normal equations $M \\mathbf{v} = \\mathbf{b}$ with symmetric structure tensor $M = \\sum_W \\nabla I \\nabla I^{\\top}$. Shi and Tomasi proved that a patch tracks reliably if and only if its smaller eigenvalue $\\lambda_{\\min}(M)$ exceeds a threshold, directly explaining why 1D edges ($\\lambda_2 \\approx 0$) fail locally.",
      formula: "\\begin{bmatrix} \\sum I_x^2 & \\sum I_x I_y \\\\ \\sum I_x I_y & \\sum I_y^2 \\end{bmatrix} \\begin{bmatrix} u \\\\ v \\end{bmatrix} = -\\begin{bmatrix} \\sum I_x I_t \\\\ \\sum I_y I_t \\end{bmatrix}",
      citations: ["barfoot2017", "forster2017imu"]
    },
    {
      id: "dd-intro-3",
      slideId: "intro-3",
      title: "MiDaS Scale-and-Shift-Invariant Loss in Disparity Space",
      category: "theory",
      markdown: "Ranftl et al. (2020) formulate monocular depth training in inverse depth (disparity) space so distant background points do not dominate gradients, and compute optimal per-image scale $s(\\hat{d})$ and shift $t(\\hat{d})$ either via closed-form least squares or robust median/MAD normalization before applying a trimmed MAE and multi-scale gradient-matching loss. This invariance unlocks zero-shot transfer across diverse RGB cameras and heterogeneous depth datasets.",
      formula: "\\mathcal{L}_{\\text{SSI}}(\\hat{d}, d^*) = \\frac{1}{2M} \\sum_{i=1}^{M} \\rho\\!\\left(s(\\hat{d})\\,\\hat{d}_i + t(\\hat{d}) - d_i^*\\right) + \\lambda_{\\text{grad}}\\mathcal{L}_{\\text{grad}}",
      citations: ["ranftl2020midas"]
    },
    {
      id: "dd-intro-4",
      slideId: "intro-4",
      title: "DUSt3R Shared-Frame Pointmaps and Confidence-Weighted Regression",
      category: "architecture",
      markdown: "Wang et al. (2024) feed two uncalibrated images through a Siamese ViT encoder and cross-attending decoders to predict dense 3D pointmaps $X^{1,1}$ and $X^{2,1}$ expressed jointly in Camera 1's coordinate frame alongside per-pixel confidence maps $C^{v,1}$. Training minimizes scale-normalized Euclidean 3D error weighted by confidence (with a $-\\alpha \\log C$ regularizer), amortizing matching, focal length estimation, and relative pose into one feedforward pass.",
      formula: "\\mathcal{L}_{\\text{conf}} = \\sum_{v \\in \\{1,2\\}} \\sum_{i} \\left( C_i^{v,1} \\left\\| \\frac{X_i^{v,1}}{z_v} - \\frac{\\bar{X}_i^{v,1}}{\\bar{z}_v} \\right\\|_2 - \\alpha \\log C_i^{v,1} \\right)",
      citations: ["wang2024dust3r"]
    },
    {
      id: "dd-step-1",
      slideId: "step-1",
      title: "Deriving the Stereo Triangulation Depth Variance Law",
      category: "theory",
      markdown: "In rectified stereo geometry, depth $Z$ relates to horizontal pixel disparity $d = u_1 - u_2$ via $Z = f B / d$. Differentiating with respect to disparity gives $|\\partial Z / \\partial d| = f B / d^2 = Z^2 / (f B)$. Propagating pixel matching standard deviation $\\sigma_{\\text{px}}$ yields $\\sigma_Z \\approx Z^2 \\sigma_{\\text{px}} / (f B)$, explaining why autonomous cars mount wide-baseline stereo rigs on the roof while indoor drones suffer noisy range beyond a few meters.",
      formula: "Z = \\frac{f B}{d} \\implies \\sigma_Z \\approx \\left|\\frac{\\partial Z}{\\partial d}\\right| \\sigma_{\\text{px}} = \\frac{Z^2 \\,\\sigma_{\\text{px}}}{f\\,B}",
      citations: ["barfoot2017"]
    },
    {
      id: "dd-bridge-v5-2",
      slideId: "bridge-v5-2",
      title: "Global Dense Flow: Horn-Schunck Smoothness vs RAFT Correlation Volumes",
      category: "architecture",
      markdown: "While local Lucas-Kanade breaks on straight edges and textureless walls, global optical flow resolves aperture ambiguity by propagating motion from nearby corners. Classical Horn-Schunck adds a quadratic spatial smoothness prior $\\alpha(\\|\\nabla u\\|^2 + \\|\\nabla v\\|^2)$, whereas modern deep trackers like RAFT construct multi-scale all-pairs 4D correlation volumes and refine a dense flow field iteratively via a recurrent GRU updater across both large displacements and low-texture regions.",
      formula: "E_{\\text{HS}}(u, v) = \\iint \\left[(I_x u + I_y v + I_t)^2 + \\alpha\\!\\left(\\|\\nabla u\\|^2 + \\|\\nabla v\\|^2\\right)\\right] dx\\,dy",
      citations: ["barfoot2017"]
    },
    {
      id: "dd-step-2",
      slideId: "step-2",
      title: "Condition Number, Normal Flow, and Sub-Pixel Pyramids",
      category: "systems",
      markdown: "When $\\lambda_1 \\gg \\lambda_2 \\approx 0$, the condition ratio $\\kappa(M) = \\lambda_1 / \\lambda_2$ explodes and the Moore-Penrose pseudoinverse returns the minimum-norm solution $\\mathbf{v}_{\\perp} = -I_t \\nabla I / \\|\\nabla I\\|^2$ (pure normal flow). Furthermore, Taylor linearization holds only for small displacements (< 1 pixel); production KLT trackers therefore run coarse-to-fine Gaussian image pyramids so large frame-to-frame motions shrink below one pixel at coarse levels before refining at full resolution.",
      formula: "\\mathbf{v}_{\\perp} = -\\frac{I_t}{\\|\\nabla I\\|_2^2} \\nabla I, \\qquad \\kappa(M) = \\frac{\\lambda_1}{\\lambda_2}",
      citations: ["forster2017imu", "barfoot2017"]
    },
    {
      id: "dd-bridge-v5-3",
      slideId: "bridge-v5-3",
      title: "Closed-Form Least-Squares Affine Scale and Shift Estimation",
      category: "theory",
      markdown: "Aligning a predicted depth vector $\\hat{d} \\in \\mathbb{R}^M$ to ground truth $d^* \\in \\mathbb{R}^M$ under squared error solves a $2 \\times 2$ linear least-squares problem for $(s^*, t^*)$ directly from sample means, variance, and covariance: $s^* = \\text{Cov}(\\hat{d}, d^*) / \\text{Var}(\\hat{d})$ and $t^* = \\bar{d}^* - s^* \\bar{\\hat{d}}$. In practice, clamping $s^* > 0$ prevents sign-flipped depth inversions, and robust median/MAD alignment resists sky or sensor outliers.",
      formula: "s^* = \\frac{\\sum_i (\\hat{d}_i - \\bar{\\hat{d}})(d_i^* - \\bar{d}^*)}{\\sum_i (\\hat{d}_i - \\bar{\\hat{d}})^2}, \\qquad t^* = \\bar{d}^* - s^*\\bar{\\hat{d}}",
      citations: ["ranftl2020midas"]
    },
    {
      id: "dd-step-3",
      slideId: "step-3",
      title: "Metric Depth Anchoring for Robotic Manipulation and Navigation",
      category: "systems",
      markdown: "Because MiDaS-style SSI models deliver high-resolution relative depth up to global $(s, t)$, robotics pipelines recover absolute metric distance at deployment by fusing sparse metric anchors: a handful of LiDAR returns, stereo matches, camera-to-floor height geometry, or known focal-length intrinsics (as in Metric3D and Depth Anything metric heads). Fitting $(s, t)$ online against even a few sparse range hits converts relative depth into dense centimeter-accurate 3D point clouds.",
      formula: "d_{\\text{metric}}(x, y) = s_{\\text{anchor}} \\, \\hat{d}_{\\text{rel}}(x, y) + t_{\\text{anchor}}",
      citations: ["ranftl2020midas"]
    },
    {
      id: "dd-bridge-v5-4",
      slideId: "bridge-v5-4",
      title: "From Two-View Pointmaps to Multi-View Global Alignment",
      category: "architecture",
      markdown: "Extending DUSt3R beyond two frames builds a view graph connecting overlapping image pairs $(u, v)$ and optimizes a global set of per-view 3D pointmaps $\\{\\chi_v\\}$ plus rigid or similarity poses $(s_e, R_e, t_e)$ minimizing pairwise confidence-weighted registration errors across all edges. Unlike classical Structure-from-Motion (COLMAP), which can fail catastrophically on low-texture walls or wide baselines, pointmap global alignment starts from dense neural 3D priors.",
      formula: "\\min_{\\{\\chi_v\\}, \\{P_e, \\sigma_e\\}} \\sum_{e=(u,v)} \\sum_{i} C_i^e \\left\\| \\chi_v(i) - \\sigma_e P_e X_i^e \\right\\|_2",
      citations: ["wang2024dust3r", "dellaert2017fg"]
    },
    {
      id: "dd-step-4",
      slideId: "step-4",
      title: "Closed-Form Horn / Umeyama Sim(3) Procrustes Alignment",
      category: "theory",
      markdown: "Given corresponding 3D point pairs $\\{(X_{2,i}, X_{1,i})\\}_{i=1}^N$, Umeyama's closed-form Sim(3) Procrustes algorithm centers both clouds at their centroids, computes the $3 \\times 3$ cross-covariance matrix $\\Sigma_{12} = U D V^{\\top}$ via SVD (or Horn's maximal unit-quaternion eigenvector), enforces a proper rotation $\\det(R^*) = +1$ (preventing reflections), and solves scale $s^* = \\text{tr}(D S) / \\sigma_2^2$ and translation $t^* = \\mu_1 - s^* R^* \\mu_2$ exactly in microseconds.",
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
