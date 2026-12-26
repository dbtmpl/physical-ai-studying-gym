import React from "react";
import {
  PALETTE,
  clamp,
  computeResponsiveTwoPanels,
  drawArrow,
  drawBadge,
  drawDashedLeader,
  drawDragHandle,
  drawPanelFrame,
  drawPillLabel,
  drawRoundedBox,
  isHandleFocused
} from "../../components/canvasPrimitives";
import {
  runSe2Ekf,
  solvePoseGraphGn,
  type EkfResult,
  type Mat3,
  type Pose2D,
  type PoseGraphResult
} from "../../sim/spatialSlamReps";
import type {
  DragHandle,
  HudMetric,
  LabDefinition,
  LabInspectorProps,
  LabParams,
  SafeRect
} from "../../types/lab";

export interface Lab45Sim {
  ekfStep: number;
  outlierSpikeM: number;
  lastParamOutlierSpikeM: number;
  gnIter: number;
  odomDriftRad: number;
  lastParamOdomDriftRad: number;
  cachedEkfKey: string;
  cachedEkf: EkfResult;
  cachedGraphKey: string;
  cachedGraph: PoseGraphResult;
  lastInner?: SafeRect;
}

function syncSimFromParams(sim: Lab45Sim, params: LabParams) {
  const pSpike = Number(params.outlierSpikeM ?? 2.6);
  if (Math.abs(pSpike - sim.lastParamOutlierSpikeM) > 1e-4) {
    sim.outlierSpikeM = pSpike;
    sim.lastParamOutlierSpikeM = pSpike;
  }
  const pDrift = Number(params.odomDriftRad ?? 0.045);
  if (Math.abs(pDrift - sim.lastParamOdomDriftRad) > 1e-4) {
    sim.odomDriftRad = pDrift;
    sim.lastParamOdomDriftRad = pDrift;
  }
}

function getEkf(sim: Lab45Sim, params: LabParams): EkfResult {
  syncSimFromParams(sim, params);
  const enableNisGate = Boolean(params.enableNisGate ?? true);
  const updateStride = Math.round(Number(params.updateStride ?? 2));
  const spike = Number(sim.outlierSpikeM.toFixed(3));
  const key = `${enableNisGate}|${updateStride}|${spike}`;
  if (key !== sim.cachedEkfKey) {
    sim.cachedEkf = runSe2Ekf({
      numSteps: 42,
      enableNisGate,
      updateStride,
      outlierStep: 20,
      outlierSpikeM: spike
    });
    sim.cachedEkfKey = key;
  }
  return sim.cachedEkf;
}

function getGraph(sim: Lab45Sim, params: LabParams): PoseGraphResult {
  syncSimFromParams(sim, params);
  const enableLoopClosure = Boolean(params.enableLoopClosure ?? true);
  const enableFalseLoopEdge = Boolean(params.enableFalseLoopEdge ?? false);
  const useHuber = Boolean(params.useHuber ?? true);
  const drift = Number(sim.odomDriftRad.toFixed(4));
  const iter = clamp(Math.round(sim.gnIter), 0, 10);
  const key = `${enableLoopClosure}|${enableFalseLoopEdge}|${useHuber}|${drift}|${iter}`;
  if (key !== sim.cachedGraphKey) {
    sim.cachedGraph = solvePoseGraphGn({
      enableLoopClosure,
      enableFalseLoopEdge,
      useHuber,
      odomDriftRad: drift,
      iterations: iter
    });
    sim.cachedGraphKey = key;
  }
  return sim.cachedGraph;
}

function computeLayout(safe: SafeRect) {
  const pad = safe.w < 460 || safe.h < 340 ? 8 : 16;
  const x = safe.x + pad;
  const y = safe.y + pad;
  const w = Math.max(120, safe.w - pad * 2);
  const h = Math.max(120, safe.h - pad * 2);
  return { x, y, w, h };
}

function approxArenaInner(area: { x: number; y: number; w: number; h: number }): SafeRect {
  const isCompactH = arenaCompact(area.h);
  const isNarrowW = area.w < 460;
  const pad = isCompactH ? 8 : isNarrowW ? 10 : 12;
  const headerH = isCompactH ? 22 : isNarrowW ? 30 : 34;
  const x = area.x + pad;
  const y = area.y + headerH;
  const w = Math.max(40, area.w - pad * 2);
  const h = Math.max(40, area.h - headerH - pad);
  return {
    x,
    y,
    w,
    h,
    cx: x + w * 0.5,
    cy: y + h * 0.5,
    fullW: area.w,
    fullH: area.h
  };
}

function arenaCompact(h: number) {
  return h < 148;
}

function computeTrackGeom(inner: SafeRect) {
  const barGap = 24;
  const halfW = Math.max(48, (inner.w - 32 - barGap) * 0.5);
  const barX = inner.x + 12;
  const bar2X = inner.x + inner.w - halfW - 12;
  const barY = inner.y + inner.h - 10;
  const trackBandH = 26;
  const mapH = Math.max(48, inner.h - trackBandH - 6);
  return { barX, bar2X, barW: halfW, barY, trackBandH, mapH };
}

function cov2dEigenEllipse(P: Mat3): { rx: number; ry: number; ang: number } {
  const a = P[0][0];
  const b = 0.5 * (P[0][1] + P[1][0]);
  const c = P[1][1];
  const tr = a + c;
  const diff = a - c;
  const disc = Math.sqrt(diff * diff + 4 * b * b);
  const l1 = Math.max(1e-6, 0.5 * (tr + disc));
  const l2 = Math.max(1e-6, 0.5 * (tr - disc));
  return {
    rx: 2 * Math.sqrt(l1),
    ry: 2 * Math.sqrt(l2),
    ang: 0.5 * Math.atan2(2 * b, diff)
  };
}

const Lab45Inspector: React.FC<LabInspectorProps<Lab45Sim>> = ({ sim, params }) => {
  const mode = String(params.mode ?? "ekf");
  if (mode === "ekf") {
    const ekf = getEkf(sim, params);
    const w = 280;
    const h = 142;
    const padL = 32;
    const padR = 12;
    const padT = 18;
    const padB = 24;
    const plotW = w - padL - padR;
    const plotH = h - padT - padB;
    const maxY = 80;
    const n = ekf.steps.length - 1;
    const xOf = (k: number) => padL + (k / n) * plotW;
    const yOf = (v: number) => padT + plotH - clamp(v / maxY, 0, 1) * plotH;
    const chiY = yOf(ekf.chi2Threshold);
    const curIdx = clamp(Math.round(sim.ekfStep), 0, n);

    const bars = ekf.steps
      .filter((s) => s.nis !== null)
      .map((s) => {
        const nisVal = s.nis!;
        const bx = xOf(s.step) - 2.2;
        const by = yOf(nisVal);
        const bh = nisVal <= 0 ? 0 : Math.max(1.5, padT + plotH - by);
        const col = s.rejectedOutlier
          ? PALETTE.red
          : s.injectedOutlier
          ? PALETTE.orange
          : PALETTE.blue;
        return React.createElement("rect", {
          key: s.step,
          x: bx,
          y: by,
          width: 4.4,
          height: bh,
          rx: 1,
          fill: col
        });
      });

    const curStep = ekf.steps[curIdx];
    const psdOk = curStep.covMinEig > 0 && curStep.covAsym < 1e-12;

    return React.createElement(
      "div",
      { className: "pe-inspector-body" },
      React.createElement(
        "svg",
        { viewBox: `0 0 ${w} ${h}`, style: { width: "100%", height: "auto", display: "block" } },
        React.createElement(
          "defs",
          null,
          React.createElement(
            "clipPath",
            { id: "lab45-nis-clip" },
            React.createElement("rect", { x: padL, y: padT, width: plotW, height: plotH })
          )
        ),
        React.createElement("rect", {
          x: padL,
          y: padT,
          width: plotW,
          height: plotH,
          rx: 4,
          fill: "#f8fafc",
          stroke: PALETTE.line
        }),
        React.createElement(
          "g",
          { clipPath: "url(#lab45-nis-clip)" },
          React.createElement("line", {
            x1: padL,
            y1: chiY,
            x2: padL + plotW,
            y2: chiY,
            stroke: PALETTE.red,
            strokeWidth: 1.4,
            strokeDasharray: "4 3"
          }),
          ...bars,
          React.createElement("line", {
            x1: xOf(curIdx),
            y1: padT,
            x2: xOf(curIdx),
            y2: padT + plotH,
            stroke: PALETTE.ink,
            strokeWidth: 1.1,
            strokeDasharray: "2 2"
          })
        ),
        React.createElement(
          "text",
          { x: padL - 4, y: padT + 7, fontSize: 8.5, fill: PALETTE.sub, textAnchor: "end", fontFamily: "ui-monospace, monospace" },
          "80"
        ),
        React.createElement(
          "text",
          { x: padL - 4, y: chiY + 3, fontSize: 8, fill: PALETTE.red, textAnchor: "end", fontWeight: 600, fontFamily: "ui-monospace, monospace" },
          "5.99"
        ),
        React.createElement(
          "text",
          { x: padL + 4, y: padT + 10, fontSize: 8, fill: PALETTE.ink, fontWeight: 600 },
          "NIS νᵀ S⁻¹ ν vs χ²₀.₉₅ = 5.99"
        )
      ),
      React.createElement(
        "div",
        {
          style: {
            marginTop: 8,
            padding: "7px 10px",
            borderRadius: 8,
            background: psdOk ? "rgba(27,175,122,0.08)" : "rgba(227,73,72,0.08)",
            border: `1px solid ${(psdOk ? PALETTE.green : PALETTE.red) + "44"}`,
            display: "flex",
            justifyContent: "space-between",
            alignItems: "center",
            fontSize: 11
          }
        },
        React.createElement(
          "span",
          { style: { fontWeight: 600, color: psdOk ? PALETTE.green : PALETTE.red } },
          psdOk ? "JOSEPH P ≻ 0 VERIFIED" : "COV CHECK"
        ),
        React.createElement(
          "span",
          { style: { fontFamily: "ui-monospace, monospace", color: PALETTE.ink } },
          `λₘᵢₙ=${curStep.covMinEig.toExponential(1)}`
        )
      )
    );
  }

  // Factor Graph Mode Inspector: Live 16x16 Sparse Hessian Block Spy Plot
  const graph = getGraph(sim, params);
  const w = 280;
  const h = 152;
  const gridSize = 104;
  const gx = 16;
  const gy = 22;
  const cell = gridSize / 16;
  const cells: React.ReactElement[] = [];

  let maxNorm = 1;
  for (let i = 0; i < 16; i++) {
    for (let j = 0; j < 16; j++) {
      if (graph.hessianBlockNorms[i][j] > maxNorm) maxNorm = graph.hessianBlockNorms[i][j];
    }
  }

  for (let i = 0; i < 16; i++) {
    for (let j = 0; j < 16; j++) {
      const val = graph.hessianBlockNorms[i][j];
      if (val <= 1e-6) continue;
      const isOffLoop = Math.abs(i - j) > 1;
      const isFalseBlock = (i === 4 && j === 12) || (i === 12 && j === 4);
      const alpha = clamp(0.25 + 0.75 * (Math.log10(1 + val) / Math.log10(1 + maxNorm)), 0.25, 1);
      const fill = isFalseBlock
        ? `rgba(227, 73, 72, ${alpha.toFixed(2)})`
        : isOffLoop
        ? `rgba(27, 175, 122, ${alpha.toFixed(2)})`
        : `rgba(42, 120, 214, ${alpha.toFixed(2)})`;
      cells.push(
        React.createElement("rect", {
          key: `${i}-${j}`,
          x: gx + j * cell + 0.3,
          y: gy + i * cell + 0.3,
          width: cell - 0.6,
          height: cell - 0.6,
          fill
        })
      );
    }
  }

  return React.createElement(
    "div",
    { className: "pe-inspector-body" },
    React.createElement(
      "svg",
      { viewBox: `0 0 ${w} ${h}`, style: { width: "100%", height: "auto", display: "block" } },
      React.createElement("rect", {
        x: gx,
        y: gy,
        width: gridSize,
        height: gridSize,
        fill: "#f8fafc",
        stroke: PALETTE.line
      }),
      ...cells,
      React.createElement(
        "text",
        { x: gx, y: 14, fontSize: 9, fill: PALETTE.ink, fontWeight: 700 },
        "48×48 Sparse Hessian H = JᵀWΩJ (16×16 blocks)"
      ),
      React.createElement(
        "text",
        { x: gx + gridSize + 12, y: gy + 16, fontSize: 9.5, fill: PALETTE.blue, fontWeight: 600 },
        "■ Odometry tridiag"
      ),
      React.createElement(
        "text",
        { x: gx + gridSize + 12, y: gy + 34, fontSize: 9.5, fill: PALETTE.green, fontWeight: 600 },
        "■ Loop (0, 15) corner"
      ),
      React.createElement(
        "text",
        { x: gx + gridSize + 12, y: gy + 52, fontSize: 9.5, fill: PALETTE.red, fontWeight: 600 },
        "■ False alias (4, 12)"
      ),
      React.createElement(
        "text",
        { x: gx + gridSize + 12, y: gy + 74, fontSize: 9, fill: PALETTE.sub },
        `ATE: ${graph.ateTrueM.toFixed(3)} m`
      ),
      React.createElement(
        "text",
        { x: gx + gridSize + 12, y: gy + 90, fontSize: 9, fill: PALETTE.sub },
        `Gap: ${graph.loopGapM.toFixed(3)} m`
      ),
      React.createElement(
        "text",
        { x: gx + gridSize + 12, y: gy + 106, fontSize: 9, fill: PALETTE.sub },
        `w_false: ${graph.falseEdgeWeight.toFixed(3)}`
      )
    )
  );
};

export const lab45EkfFactorGraphSlam: LabDefinition<Lab45Sim> = {
  slug: "ekf-factor-graph-slam",
  code: "4.5",
  pillarId: "pillar4",
  previewKind: "slam",
  title: "EKF SLAM & Factor-Graph Bundle Adjustment",
  shortTitle: "EKF & Factor-Graph SLAM",
  subtitle: "Joseph-form SE(2) EKF with χ² NIS outlier gating vs 16-pose (48×48) sparse LDLᵀ Gauss-Newton with Huber IRLS.",
  tags: ["Physics Theory", "Robotics", "Foundational"],
  controlsSummary: "Switch between SE(2) EKF and 16-Pose Factor Graph; scrub step/iteration or outlier/drift handles and toggle NIS / Huber.",
  landmarkPapers: ["dellaert2017fg", "forster2017imu", "barfoot2017"],
  hasTransport: true,
  defaultParams: {
    mode: "graph",
    enableNisGate: true,
    outlierSpikeM: 2.6,
    updateStride: 2,
    enableLoopClosure: true,
    enableFalseLoopEdge: false,
    useHuber: true,
    odomDriftRad: 0.045
  },
  controls: [
    {
      kind: "segment",
      key: "mode",
      label: "SLAM Backend",
      options: [
        { value: "ekf", label: "A: SE(2) EKF" },
        { value: "graph", label: "B: 16-Pose Graph" }
      ]
    },
    {
      kind: "toggle",
      key: "enableNisGate",
      label: "EKF χ²₀.₉₅ NIS Outlier Gate",
      onLabel: "Gate On",
      offLabel: "Gate Off",
      visibleWhen: (p) => String(p.mode ?? "graph") === "ekf"
    },
    {
      kind: "slider",
      key: "outlierSpikeM",
      label: "EKF Outlier Range Spike",
      min: 0.0,
      max: 4.0,
      step: 0.2,
      unit: "m",
      visibleWhen: (p) => String(p.mode ?? "graph") === "ekf"
    },
    {
      kind: "toggle",
      key: "enableLoopClosure",
      label: "True Loop Closure (15 → 0)",
      onLabel: "Closed",
      offLabel: "Open Odom",
      visibleWhen: (p) => String(p.mode ?? "graph") === "graph"
    },
    {
      kind: "toggle",
      key: "enableFalseLoopEdge",
      label: "False Perceptual-Aliasing Edge (4 → 12)",
      onLabel: "Injected",
      offLabel: "Clean",
      visibleWhen: (p) => String(p.mode ?? "graph") === "graph"
    },
    {
      kind: "toggle",
      key: "useHuber",
      label: "Factor-Graph Robust Kernel",
      onLabel: "Huber IRLS",
      offLabel: "Naive L₂",
      visibleWhen: (p) => String(p.mode ?? "graph") === "graph"
    },
    {
      kind: "slider",
      key: "odomDriftRad",
      label: "Odometry Yaw Drift",
      min: 0.0,
      max: 0.08,
      step: 0.005,
      unit: "rad",
      visibleWhen: (p) => String(p.mode ?? "graph") === "graph"
    }
  ],
  presets: [
    {
      id: "graph-loop-closure",
      label: "16-Pose Loop Closure",
      description: "True loop edge 15→0 closes 2m+ odometry drift via 48×48 sparse Gauss-Newton.",
      params: {
        mode: "graph",
        enableLoopClosure: true,
        enableFalseLoopEdge: false,
        useHuber: true,
        odomDriftRad: 0.05
      }
    },
    {
      id: "graph-false-loop-huber",
      label: "False Edge: Huber vs L₂",
      description: "Perceptual aliasing edge 4→12 is down-weighted by Huber IRLS; toggle Huber off to watch L₂ collapse.",
      params: {
        mode: "graph",
        enableLoopClosure: true,
        enableFalseLoopEdge: true,
        useHuber: true,
        odomDriftRad: 0.045
      }
    },
    {
      id: "ekf-nis-rejection",
      label: "EKF NIS χ² Outlier Gate",
      description: "A +2.8m sensor glitch at step 20 spikes NIS > 5.99 and is cleanly rejected while Joseph P stays PSD.",
      params: {
        mode: "ekf",
        enableNisGate: true,
        outlierSpikeM: 2.8,
        updateStride: 2
      }
    }
  ],
  introPages: [
    {
      id: "intro-1-slam-problem",
      kicker: "State Estimation & SLAM",
      title: "How Robots Map Buildings Without Losing Track of Reality",
      body: "Walk through an unlit office hallway counting paces and turns, and tiny wheel slips bend your mental map until you bump a familiar doorway. **SLAM** (Simultaneous Localization and Mapping) builds a map while tracking the robot's 2D pose `(x, y, heading θ)` in **`SE(2)`** using wheel odometry plus **range-bearing** pings to known landmarks (blue diamonds). On screen right now, the dashed gray path is reality, the dashed orange path is slipping wheel odometry, and the solid green path with **`2σ` uncertainty ellipses** is the robot's onboard pose belief.",
      callout: "Dashed gray shows the true corridor path; green ellipses show onboard SLAM belief tracking uncertainty.",
      presetPatch: {
        mode: "ekf",
        enableNisGate: true,
        outlierSpikeM: 0.0,
        updateStride: 4,
        enableLoopClosure: true,
        enableFalseLoopEdge: false,
        useHuber: true,
        odomDriftRad: 0.045
      },
      visibleLayers: ["ekf"],
      focusHandles: [],
      hudIndices: [0, 1],
      autoPlay: false,
      camera: { scale: 1.06, nx: 0.48, ny: 0.46 }
    },
    {
      id: "intro-2-ekf-cycle",
      kicker: "Sequential Filtering",
      title: "Inside the EKF Predict, Measure, and Update Cycle",
      body: "An **Extended Kalman Filter (`EKF`)** repeats a two-beat rhythm. During **predict**, wheel motion advances the pose through linearized dynamics `F` and adds process noise `Q`, swelling the green `2σ` ellipse as blind error grows. During **update**, a landmark ping yields an **innovation `ν`** (actual minus predicted reading), measurement model `H`, sensor noise `R`, and **Kalman gain `K`**, pulling the green path back toward reality and shrinking covariance `P`.",
      callout: "Watch green 2σ ellipses expand between diamonds during wheel prediction and snap smaller on landmark updates.",
      presetPatch: {
        mode: "ekf",
        enableNisGate: true,
        outlierSpikeM: 0.0,
        updateStride: 2,
        enableLoopClosure: true,
        enableFalseLoopEdge: false,
        useHuber: true,
        odomDriftRad: 0.045
      },
      visibleLayers: ["ekf"],
      focusHandles: [],
      hudIndices: [0, 4],
      autoPlay: true,
      camera: { scale: 1.12, nx: 0.50, ny: 0.46 }
    },
    {
      id: "intro-3-joseph",
      kicker: "Numerical Stability",
      title: "Why Joseph-Form Updates Keep Covariance Valid Forever",
      body: "Under finite-precision computer math, the textbook shortcut `P⁺ = (I − KH)P` subtracts two nearly equal matrices. Over thousands of updates, rounding noise can make `P` slightly asymmetric or produce a negative variance eigenvalue (`λ_min(P) < 0`), crashing downstream math! The **Joseph-form** update `P⁺ = (I − KH)P(I − KH)ᵀ + KRKᵀ` sums two squared symmetric terms, guaranteeing `P⁺` stays symmetric and **positive-definite (`P ≻ 0`, `PSD`)** on every step.",
      callout: "Summing symmetric quadratic terms guarantees covariance stays strictly positive-definite (min λ(P) > 0).",
      presetPatch: {
        mode: "ekf",
        enableNisGate: true,
        outlierSpikeM: 0.0,
        updateStride: 1,
        enableLoopClosure: true,
        enableFalseLoopEdge: false,
        useHuber: true,
        odomDriftRad: 0.045
      },
      visibleLayers: ["ekf"],
      focusHandles: [],
      hudIndices: [4, 1],
      autoPlay: false,
      camera: { scale: 1.16, nx: 0.54, ny: 0.46 }
    },
    {
      id: "intro-4-nis-gate",
      kicker: "Outlier Rejection",
      title: "Blocking +2.8 m Multipath Glitches With Mahalanobis NIS",
      body: "One `+2.8 m` **multipath glitch** (a radio or laser ping bouncing off glass or metal) can yank an unguarded filter off course. Rather than checking raw meters (`1 m` error is shocking when sure to `0.1 m`, yet normal when unsure to `2 m`), **Normalized Innovation Squared (`NIS`)** computes the **Mahalanobis distance `γ = νᵀ S⁻¹ ν`**, dividing surprise `ν` by expected innovation covariance `S = HPHᵀ + R`. Under 2D 95% confidence (`χ²_{2,0.95} = 5.99`), spikes above `5.99` are rejected before updating state.",
      callout: "Red dashed rays flag measurements exceeding the 5.99 chi-squared bound so corrupted pings are skipped.",
      presetPatch: {
        mode: "ekf",
        enableNisGate: true,
        outlierSpikeM: 2.8,
        updateStride: 2,
        enableLoopClosure: true,
        enableFalseLoopEdge: false,
        useHuber: true,
        odomDriftRad: 0.045
      },
      visibleLayers: ["ekf"],
      focusHandles: [],
      hudIndices: [2, 3, 1],
      autoPlay: false,
      camera: { scale: 1.12, nx: 0.50, ny: 0.46 }
    },
    {
      id: "intro-5-factor-graph",
      kicker: "Global Smoothing",
      title: "48×48 Sparse Factor Graphs and Loop Closure",
      body: "Because an EKF summarizes (marginalizes) past poses into one vector, returning to your starting door cannot retroactively unbend old hallway corners. A **factor graph** keeps all 16 poses (`16 × 3 (x, y, θ) = 48` variables) simultaneously as spring-like constraints! Look at the right **`48×48` spy plot**: blue **tridiagonal** blocks connect neighbor steps cleanly, while **loop closure (`15 -> 0`)** adds green corner blocks with minimal **fill-in**, solved fast by sparse **`LDLᵀ`** factorization to slash **ATE** (Average Trajectory Error) and **Loop Gap**.",
      callout: "Keeping zeros empty inside the 48×48 Hessian lets sparse LDLᵀ correct the entire 16-pose corridor in one solve.",
      presetPatch: {
        mode: "graph",
        enableNisGate: true,
        outlierSpikeM: 2.6,
        updateStride: 2,
        enableLoopClosure: true,
        enableFalseLoopEdge: false,
        useHuber: true,
        odomDriftRad: 0.05
      },
      visibleLayers: ["graph", "spy"],
      focusHandles: [],
      hudIndices: [1, 2],
      autoPlay: false,
      camera: { scale: 1.0, nx: 0.50, ny: 0.50 }
    },
    {
      id: "intro-6-huber",
      kicker: "Robust Kernels",
      title: "Surviving Perceptual Aliasing With Huber IRLS",
      body: "In repetitive office buildings, two identical-looking corners (`4` and `12`) can trigger a false loop-closure match called **perceptual aliasing**. Under standard **`L₂`** squared error (`½ r²`), pulling force grows linearly without bound as mismatch `r` grows, tearing valid hallway geometry apart! Replacing `L₂` with a **Huber IRLS** **M-estimator** shrinks the outlier weight `w_false` (`w(r) << 1` past cutoff `δ`) on every step so the true corridor map survives.",
      callout: "Red dashed false edges get down-weighted toward zero by Huber IRLS so valid odometry holds steady.",
      presetPatch: {
        mode: "graph",
        enableNisGate: true,
        outlierSpikeM: 2.6,
        updateStride: 2,
        enableLoopClosure: true,
        enableFalseLoopEdge: true,
        useHuber: true,
        odomDriftRad: 0.045
      },
      visibleLayers: ["graph", "spy"],
      focusHandles: [],
      hudIndices: [1, 4],
      autoPlay: false,
      camera: { scale: 1.0, nx: 0.50, ny: 0.50 }
    }
  ],
  steps: [
    {
      id: "ekf-joseph-nis",
      title: "SE(2) EKF & Joseph Covariance Breathing",
      body: "We begin with sequential filtering via an `SE(2)` Extended Kalman Filter (`EKF`). Between blue diamond landmarks, wheel prediction swells the green `2σ` ellipses until a range-bearing ping snaps them tight again. Scrub **k >= 36** along the bottom rail to verify the symmetric Joseph-form update keeps every covariance eigenvalue strictly positive (`min λ(P) > 0`).",
      tryPrompt: "Scrub the **k** handle along the bottom rail past `k ≥ 36` to watch covariance ellipses grow and shrink across the loop.",
      presetPatch: {
        mode: "ekf",
        enableNisGate: true,
        outlierSpikeM: 0.0,
        updateStride: 2,
        enableLoopClosure: true,
        enableFalseLoopEdge: false,
        useHuber: true,
        odomDriftRad: 0.045
      },
      visibleControls: ["outlierSpikeM", "enableNisGate"],
      visibleLayers: ["ekf"],
      canvasStage: "ekf-cov",
      focusHandles: ["ekfStep"],
      hudIndices: [0, 1, 4],
      usesClock: false,
      autoPlay: false,
      resetSimOnEnter: true,
      camera: { scale: 1.12, nx: 0.50, ny: 0.46 },
      goal: {
        prompt: "Scrub EKF step `k` past `k ≥ 36` while keeping `min λ(P) > 0` across every landmark update.",
        check: (sim, params) => {
          const ekf = getEkf(sim, params);
          const idx = clamp(Math.round(sim.ekfStep), 0, ekf.steps.length - 1);
          return idx >= 36 && ekf.steps[idx].covMinEig > 0;
        },
        progressText: (sim, params) => {
          const ekf = getEkf(sim, params);
          const idx = clamp(Math.round(sim.ekfStep), 0, ekf.steps.length - 1);
          return `Step k=${idx}/36 · min λ(P)=${ekf.steps[idx].covMinEig.toExponential(1)}`;
        }
      },
      takeaway: "Joseph-form covariance updates shrink uncertainty at every landmark ping while guaranteeing symmetric positive-definite matrices.",
      whyExplanation:
        "Scrubbing across the trajectory showed how uncertainty swells during blind dead reckoning and snaps smaller whenever a landmark measurement arrives. Using the symmetric Joseph-form update guarantees the covariance matrix never loses positive-definiteness from rounding errors across thousands of fast updates.",
      formalization: {
        label: "Formalize: Joseph-Form SE(2) EKF Update",
        formula: "P_{k|k-1} = F P F^\\top + Q, \\qquad P^+ = (I - K H) P (I - K H)^\\top + K R K^\\top \\succ 0",
        note: "Adding the quadratic $K R K^\\top \\succeq 0$ term guarantees symmetry and positive-definiteness under finite precision [@barfoot2017].",
        citations: ["barfoot2017"]
      }
    },
    {
      id: "ekf-nis-gate",
      title: "χ² NIS Gate Rejects a +2.8 m Glitch",
      bridgePages: [
        {
          id: "bridge-ekf-to-nis",
          kicker: "Concept Bridge",
          title: "When a Single Corrupted Ping Hits the Filter",
          body: "Step 1 tracked clean landmark pings with Joseph-form updates. Now suppose a specular reflection off glass injects a +2.8 m multipath range glitch right at step 20! Without an outlier check, the EKF swallows that corrupted ping and yanks the green path far off the hallway. Watch the Inspector bar chart flag NIS γ = νᵀ S⁻¹ ν shooting well past the 5.99 chi-squared line.",
          callout: "Turn the χ²₀.₉₅ NIS gate ON next to reject the step-20 spike before it touches the pose state.",
          presetPatch: {
            mode: "ekf",
            enableNisGate: false,
            outlierSpikeM: 2.8,
            updateStride: 2,
            enableLoopClosure: true,
            enableFalseLoopEdge: false,
            useHuber: true,
            odomDriftRad: 0.045
          },
          visibleLayers: ["ekf"],
          canvasStage: "ekf-nis",
          focusHandles: [],
          hudIndices: [1, 2, 3],
          autoPlay: false,
          camera: { scale: 1.12, nx: 0.50, ny: 0.46 }
        }
      ],
      body: "Step 1 updated pose cleanly with noise-free pings. Now a **`+2.8 m` multipath glitch** (a beam bouncing off glass or metal) hits at step `20` and drags the green path off course if unguarded. A filter computes the **innovation residual `ν`** (actual minus predicted reading) and its expected spread **innovation covariance `S = H P Hᵀ + R`** (combining pose covariance `P`, measurement model `H`, and sensor noise `R`). **Normalized Innovation Squared (`NIS`)** scores **Mahalanobis distance `γ = νᵀ S⁻¹ ν`**. Enable the **EKF χ²₀.₉₅ NIS Outlier Gate** to block spikes past the 95% chi-squared ceiling (`5.99`).",
      tryPrompt: "Toggle **EKF χ²₀.₉₅ NIS Outlier Gate** to **Gate On** to reject the step-20 spike and snap the path back.",
      presetPatch: {
        mode: "ekf",
        enableNisGate: false,
        outlierSpikeM: 2.8,
        updateStride: 2,
        enableLoopClosure: true,
        enableFalseLoopEdge: false,
        useHuber: true,
        odomDriftRad: 0.045
      },
      visibleControls: ["enableNisGate", "outlierSpikeM"],
      visibleLayers: ["ekf"],
      canvasStage: "ekf-nis",
      focusHandles: ["ekfStep", "outlierSpike"],
      hudIndices: [1, 2, 3],
      usesClock: false,
      autoPlay: false,
      resetSimOnEnter: true,
      camera: { scale: 1.12, nx: 0.50, ny: 0.46 },
      goal: {
        prompt: "Enable the χ²₀.₉₅ NIS Outlier Gate so the `+2.8 m` glitch is rejected (`Gated ≥ 1`) and Pos RMSE drops below `0.20 m`.",
        check: (sim, params) => {
          const ekf = getEkf(sim, params);
          return Boolean(params.enableNisGate) && ekf.rejectedCount >= 1 && ekf.rmsePosM < 0.2;
        },
        progressText: (sim, params) => {
          const ekf = getEkf(sim, params);
          return `Gate ${params.enableNisGate ? "ON" : "OFF"} · Gated=${ekf.rejectedCount} · RMSE=${ekf.rmsePosM.toFixed(3)} m`;
        }
      },
      microCheck: {
        question: "Why does scaling the innovation ν by S⁻¹ detect the `+2.8 m` sensor glitch reliably?",
        options: [
          "Normalized Innovation Squared νᵀ S⁻¹ ν measures error in units of predicted uncertainty, flagging spikes above χ²₂,₀.₉₅ = 5.99",
          "Multiplying by S⁻¹ forces the Kalman gain K to equal the identity matrix",
          "It permanently deletes all wheel odometry readings prior to step 20",
          "It rounds every range reading down to the nearest integer meter"
        ],
        correctIndex: 0,
        hint: "Compare a 2.8 m innovation against the predicted landmark covariance S = H P Hᵀ + R.",
        explanation: "Under Gaussian inliers, $\\gamma = \\boldsymbol{\\nu}^\\top S^{-1} \\boldsymbol{\\nu} \\sim \\chi^2_2$, so rejecting measurements with $\\gamma > 5.99$ blocks outliers before state updates [@barfoot2017]."
      },
      takeaway: "Normalized Innovation Squared gates reject corrupt measurements exceeding the 95% chi-squared threshold before updating state.",
      whyExplanation:
        "Enabling the chi-squared outlier gate caught the sudden 2.8-meter range glitch because its error was far larger than the filter's predicted uncertainty. Rejecting impossible measurements before updating keeps a single faulty sensor ping from dragging the robot off course.",
      formalization: {
        label: "Formalize: χ² Mahalanobis NIS Test",
        formula: "\\gamma = \\boldsymbol{\\nu}^\\top S^{-1} \\boldsymbol{\\nu} \\le \\chi^2_{2, 0.95} = 5.99, \\qquad S = H P H^\\top + R",
        note: "Measurements failing the $95\\%$ confidence ellipsoid are skipped so only prediction advances the state [@barfoot2017].",
        citations: ["barfoot2017"]
      }
    },
    {
      id: "factor-graph-gn",
      title: "16-Pose Corridor Loop Closure & 48×48 Sparse H",
      bridgePages: [
        {
          id: "bridge-ekf-to-graph",
          kicker: "Concept Bridge",
          title: "From Single-State Filtering to Full-Trajectory Factor Graphs",
          body: "An EKF marginalizes past poses into one current vector, so returning to your starting door cannot re-bend earlier corners. Factor-Graph SLAM keeps all 16 poses active (16 × 3 = 48 variables), packing edge Jacobians J and inverse-covariance stiffness Ω into a 48×48 information matrix H = JᵀΩJ. Open corridors stay purely tridiagonal; adding a loop closure from pose 15 back to 0 drops green corner blocks into H so sparse LDLᵀ collapses Loop Gap and slashes Average Trajectory Error (ATE).",
          callout: "Watch the 48×48 spy plot: open corridors are purely tridiagonal; loop closure adds green (0, 15) corner blocks.",
          presetPatch: { mode: "graph", enableNisGate: true, outlierSpikeM: 2.6, updateStride: 2, enableLoopClosure: false, enableFalseLoopEdge: false, useHuber: true, odomDriftRad: 0.05 },
          visibleLayers: ["graph", "spy"],
          focusHandles: [],
          hudIndices: [1, 2],
          autoPlay: false,
          camera: { scale: 1.0, nx: 0.50, ny: 0.50 }
        }
      ],
      body: "Instead of marginalizing past poses into one `EKF` state, a factor graph optimizes all `16` corridor poses (`48` variables) jointly as constraints. While the path stays open, wheel drift bends the trajectory and the `48×48` Hessian spy plot remains purely tridiagonal. Close **True Loop Closure (15 → 0)** to add green corner blocks and snap the entire corridor shut.",
      tryPrompt: "Toggle **True Loop Closure (15 → 0)** to **Closed** and watch the green `(0, 15)` corner blocks snap the loop shut.",
      presetPatch: {
        mode: "graph",
        enableNisGate: true,
        outlierSpikeM: 2.6,
        updateStride: 2,
        enableLoopClosure: false,
        enableFalseLoopEdge: false,
        useHuber: true,
        odomDriftRad: 0.05
      },
      visibleControls: ["enableLoopClosure", "odomDriftRad"],
      visibleLayers: ["graph", "spy"],
      canvasStage: "graph-loop",
      focusHandles: ["gnIter", "odomDrift"],
      hudIndices: [1, 2, 3],
      usesClock: false,
      autoPlay: false,
      resetSimOnEnter: true,
      camera: { scale: 1.0, nx: 0.50, ny: 0.50 },
      goal: {
        prompt: "Close the true loop (`15 → 0`) so the corridor Loop Gap shrinks below `0.08 m`.",
        check: (sim, params) => {
          const g = getGraph(sim, params);
          return Boolean(params.enableLoopClosure) && g.loopGapM < 0.08;
        },
        progressText: (sim, params) => {
          const g = getGraph(sim, params);
          return `Loop ${params.enableLoopClosure ? "Closed" : "Open"} · Gap=${g.loopGapM.toFixed(3)} m (target < 0.08 m)`;
        }
      },
      takeaway: "Loop closure adds sparse (0, 15) corner blocks to the 48×48 Hessian and removes accumulated corridor drift.",
      whyExplanation:
        "Closing the loop added corner constraint blocks to the sparse Hessian matrix, allowing Gauss-Newton to distribute accumulated corridor drift evenly across all 16 poses at once. Because most poses only connect to nearby steps, sparse factorization solves the full global map in real time.",
      formalization: {
        label: "Formalize: 48×48 Sparse LDLᵀ Normal Equations",
        formula: "(J^\\top W \\Omega J + \\lambda I)\\,\\delta\\mathbf{x} = -J^\\top W \\Omega \\mathbf{e}, \\qquad \\mathbf{x} \\leftarrow \\mathbf{x} \\oplus \\delta\\mathbf{x}",
        note: "Odometry chains give $O(N)$ tridiagonal blocks while loop closures add off-diagonal fill-in solved via exact $LDL^\\top$ [@dellaert2017fg; @forster2017imu].",
        citations: ["dellaert2017fg", "forster2017imu"]
      }
    },
    {
      id: "perceptual-aliasing",
      title: "Perceptual Aliasing vs Huber IRLS Recovery",
      bridgePages: [
        {
          id: "bridge-loop-to-huber",
          kicker: "Concept Bridge",
          title: "Surviving Lookalike Hallways With Robust Huber Weights",
          body: "In identical office corridors, a robot can mistakenly match corner 4 to corner 12 (perceptual aliasing). Under naive L₂ squared error (½ r²), pulling force grows linearly without bound as residual r grows, letting one wrong red edge yank all valid odometry out of shape! Iteratively Reweighted Least Squares (IRLS) recomputes edge weight w(r) from the current residual r on every Gauss-Newton step: a Huber M-estimator shrinks w(r) << 1 beyond cutoff δ so true corridor geometry stays intact.",
          callout: "Switch from Naive L₂ to Huber IRLS next to watch false-edge weight collapse and map accuracy ATE recover.",
          presetPatch: { mode: "graph", enableNisGate: true, outlierSpikeM: 2.6, updateStride: 2, enableLoopClosure: true, enableFalseLoopEdge: true, useHuber: false, odomDriftRad: 0.045 },
          visibleLayers: ["graph", "spy"],
          focusHandles: [],
          hudIndices: [1, 4],
          autoPlay: false,
          camera: { scale: 1.0, nx: 0.50, ny: 0.50 }
        }
      ],
      body: "Global optimization enables loop closure, yet one misidentified corridor can wreck the map under standard `L₂` least squares. Notice how the red dashed false edge between lookalike corners `4` and `12` warps valid odometry as squared error grows unboundedly. Switch **Factor-Graph Robust Kernel** to **Huber IRLS** to drop `False Weight` near zero and restore `ATE`.",
      tryPrompt: "Switch **Factor-Graph Robust Kernel** from **Naive L₂** to **Huber IRLS** and watch `False Weight` drop near zero.",
      presetPatch: {
        mode: "graph",
        enableNisGate: true,
        outlierSpikeM: 2.6,
        updateStride: 2,
        enableLoopClosure: true,
        enableFalseLoopEdge: true,
        useHuber: false,
        odomDriftRad: 0.045
      },
      visibleControls: ["useHuber", "enableFalseLoopEdge"],
      visibleLayers: ["graph", "spy"],
      canvasStage: "graph-huber",
      focusHandles: ["gnIter"],
      hudIndices: [1, 2, 4],
      usesClock: false,
      autoPlay: false,
      resetSimOnEnter: true,
      camera: { scale: 1.0, nx: 0.50, ny: 0.50 },
      goal: {
        prompt: "Enable **Huber IRLS** so the false alias edge weight drops below `0.20` and ATE recovers under `0.25 m`.",
        check: (sim, params) => {
          const g = getGraph(sim, params);
          return Boolean(params.enableFalseLoopEdge) && Boolean(params.useHuber) && g.falseEdgeWeight < 0.2 && g.ateTrueM < 0.25;
        },
        progressText: (sim, params) => {
          const g = getGraph(sim, params);
          return `${params.useHuber ? "Huber IRLS" : "Naive L₂"} · w_false=${g.falseEdgeWeight.toFixed(3)} · ATE=${g.ateTrueM.toFixed(3)} m`;
        }
      },
      microCheck: {
        question: "Why does naive L₂ Gauss-Newton fail catastrophically when a false loop-closure edge is added to a pose graph?",
        options: [
          "L₂ makes the Hessian matrix skew-symmetric",
          "The quadratic residual gradient grows linearly without bound, warping valid odometry edges to satisfy the outlier",
          "Joseph covariance update cannot handle 48×48 matrices",
          "Huber loss increases the number of poses from 16 to 48"
        ],
        correctIndex: 1,
        hint: "Compare the derivative of ½ r² versus a bounded-slope Huber penalty when residual r is huge.",
        explanation: "Under $L_2$, an outlier residual $\\mathbf{e}$ exerts a force proportional to $\\Omega\\mathbf{e}$, dominating local odometry constraints. Robust M-estimators (Huber IRLS) attenuate the outlier weight $w(r)$ [@dellaert2017fg]."
      },
      takeaway: "Huber IRLS automatically down-weights discordant loop edges, rescuing the map from perceptual aliasing.",
      whyExplanation:
        "Switching from naive squared error to the Huber robust kernel prevented a single mismatched hallway corner from tearing the whole map apart. Robust estimators automatically down-weight conflicting loop closures, protecting autonomous robots from perceptual aliasing in repetitive buildings.",
      formalization: {
        label: "Formalize: Huber M-Estimator IRLS Weights",
        formula: "w(r) = \\begin{cases} 1, & r \\le \\delta \\\\ \\frac{\\delta}{r}\\min\\!\\left(1, \\frac{2.5\\delta}{r}\\right), & r > \\delta \\end{cases}",
        note: "Iteratively reweighted least squares drives $w(r) \\ll 1$ on false alias edges while preserving unit weight on valid odometry [@dellaert2017fg; @barfoot2017].",
        citations: ["dellaert2017fg", "barfoot2017"]
      }
    }
  ],
  masteryQuiz: [
    {
      id: "lab45-q1",
      kicker: "Concept Check",
      title: "Why EKFs Use the Joseph Covariance Update",
      question:
        "Why is the Joseph form P⁺ = (I - KH)P(I - KH)ᵀ + KRKᵀ preferred over the shorter algebraic shortcut P⁺ = (I - KH)P?",
      options: [
        "It cuts the number of landmarks in half automatically.",
        "Adding symmetric KRKᵀ guarantees P⁺ stays symmetric and positive-definite even under floating-point rounding errors.",
        "It eliminates the need to measure odometry noise Q.",
        "It turns nonlinear range bearings into linear equations."
      ],
      correctIndex: 1,
      hint: "Look at the quadratic form of both terms in the Joseph formula.",
      explanation:
        "Rounding errors in direct subtraction (I - KH)P can create negative eigenvalues; Joseph form sums two symmetric PSD terms to preserve P⁺ ≻ 0 reliably.",
      presetPatch: { mode: "ekf", enableNisGate: true, outlierSpikeM: 0.0, updateStride: 2, enableLoopClosure: true, enableFalseLoopEdge: false, useHuber: true, odomDriftRad: 0.045 },
      visibleLayers: ["ekf"],
      canvasStage: "ekf-cov",
      camera: { scale: 1.12, nx: 0.5, ny: 0.46 }
    },
    {
      id: "lab45-q2",
      kicker: "Concept Check",
      title: "Effect of the Chi-Squared NIS Outlier Gate",
      question:
        "When a sudden +2.8 m sensor glitch yields Normalized Innovation Squared γ = νᵀ S⁻¹ ν = 42.0 (far above χ²₂,0.95 = 5.99), what does the EKF do?",
      options: [
        "It trusts the glitch twice as strongly and halves covariance P.",
        "It flips wheel odometry backward to match the glitch.",
        "It rejects that measurement before the Kalman update so only prediction advances the state.",
        "It closes a permanent false loop edge inside the factor graph."
      ],
      correctIndex: 2,
      hint: "Ask what happens to a measurement that fails the 95% confidence gate γ <= 5.99.",
      explanation:
        "Rejecting high-NIS innovations blocks gross sensor spikes from corrupting state estimates and covariance matrices.",
      presetPatch: { mode: "ekf", enableNisGate: true, outlierSpikeM: 2.8, updateStride: 2, enableLoopClosure: true, enableFalseLoopEdge: false, useHuber: true, odomDriftRad: 0.045 },
      visibleLayers: ["ekf"],
      canvasStage: "ekf-nis",
      camera: { scale: 1.12, nx: 0.5, ny: 0.46 }
    },
    {
      id: "lab45-q3",
      kicker: "Concept Check",
      title: "Sparsity Structure of Factor-Graph Hessians",
      question:
        "In the 16-pose corridor factor graph, what changes visually inside the 48×48 information matrix H when true loop closure (15 -> 0) turns ON?",
      options: [
        "Every entry of the 48×48 matrix turns dense nonzero.",
        "The diagonal blocks disappear and only zeros remain.",
        "The matrix shrinks from 48×48 down to 3×3.",
        "Sparse off-diagonal corner blocks appear linking pose 0 and pose 15 while the rest of H stays mostly sparse."
      ],
      correctIndex: 3,
      hint: "Check which pair of poses shares the newly added loop-closure edge.",
      explanation:
        "Odometry creates a narrow tridiagonal band; adding a loop closure introduces sparse off-diagonal (0, 15) blocks that sparse LDLᵀ factorization solves quickly.",
      presetPatch: { mode: "graph", enableNisGate: true, outlierSpikeM: 2.6, updateStride: 2, enableLoopClosure: true, enableFalseLoopEdge: false, useHuber: true, odomDriftRad: 0.05 },
      visibleLayers: ["graph", "spy"],
      canvasStage: "graph-loop",
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
    },
    {
      id: "lab45-q4",
      kicker: "Concept Check",
      title: "Advantage of Factor Graphs Over Filtering",
      question:
        "Why can a 16-pose factor graph distribute drift cleanly around a whole corridor loop better than a standard EKF?",
      options: [
        "It retains all past poses as active variables and optimizes every odometry and loop constraint jointly via Gauss-Newton.",
        "It ignores wheel odometry completely once pose 15 is reached.",
        "It disables Gaussian noise assumptions on every camera sensor.",
        "It requires zero linear algebra solves."
      ],
      correctIndex: 0,
      hint: "Compare keeping only the latest marginalized state versus solving all 48 pose variables together.",
      explanation:
        "Factor-graph smoothing keeps earlier poses adjustable so loop-closure constraints retroactively correct accumulated drift across the full trajectory.",
      presetPatch: { mode: "graph", enableNisGate: true, outlierSpikeM: 2.6, updateStride: 2, enableLoopClosure: true, enableFalseLoopEdge: false, useHuber: true, odomDriftRad: 0.05 },
      visibleLayers: ["graph", "spy"],
      canvasStage: "graph-loop",
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
    },
    {
      id: "lab45-q5",
      kicker: "Concept Check",
      title: "How Huber IRLS Handles Perceptual Aliasing",
      question:
        "When identical-looking corners 4 and 12 trigger a false loop-closure edge with a huge residual r, how does Huber IRLS protect the map?",
      options: [
        "It multiplies the false edge weight by r² so the graph snaps straight to corner 4.",
        "It assigns a tiny weight w(r) ≪ 1 when r > δ, preventing the false edge from overpowering consistent odometry constraints.",
        "It deletes all 16 poses except pose 0.",
        "It forces every valid odometry edge weight to zero."
      ],
      correctIndex: 1,
      hint: "Check w(r) = (δ / r) * min(1, 2.5δ / r) for very large residual r.",
      explanation:
        "Down-weighting outliers via IRLS limits the leverage of discordant loop edges so true hallway topology remains accurate (low ATE).",
      presetPatch: { mode: "graph", enableNisGate: true, outlierSpikeM: 2.6, updateStride: 2, enableLoopClosure: true, enableFalseLoopEdge: true, useHuber: true, odomDriftRad: 0.045 },
      visibleLayers: ["graph", "spy"],
      canvasStage: "graph-huber",
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
    }
  ],
  diveDeeper: [
    {
      id: "dd-joseph-nis",
      title: "Joseph-Form Covariance & χ² Mahalanobis Gating",
      category: "theory",
      markdown: "Direct subtraction $P^+ = (I - KH)P$ can lose symmetry or positive-definiteness under finite precision. The Joseph form adds the symmetric $KRK^\\top \\succeq 0$ term and guarantees $P^+ \\succ 0$ [@barfoot2017]. Meanwhile, $\\gamma = \\boldsymbol{\\nu}^\\top (HPH^\\top + R)^{-1}\\boldsymbol{\\nu} \\sim \\chi^2_m$ under Gaussian inliers.",
      formula: "P^+ = (I - KH)P(I - KH)^\\top + K R K^\\top, \\qquad \\gamma = \\boldsymbol{\\nu}^\\top S^{-1} \\boldsymbol{\\nu} \\le \\chi^2_{m, 0.95}",
      citations: ["barfoot2017"]
    },
    {
      id: "dd-pose-graph-gn",
      title: "SE(2) Factor-Graph Gauss-Newton & Sparse Hessian",
      category: "architecture",
      markdown: "Each relative pose constraint $(i \\to j)$ defines residual $\\mathbf{e}_{ij} = (T_i^{-1} T_j) \\ominus \\mathbf{z}_{ij}$ with $3\\times 3$ analytical Jacobians $A_{ij}, B_{ij}$ contributing $A_{ij}^\\top \\Omega_{ij} A_{ij}$, $A_{ij}^\\top \\Omega_{ij} B_{ij}$, and $B_{ij}^\\top \\Omega_{ij} B_{ij}$ blocks to the $48\\times 48$ Hessian [@dellaert2017fg; @forster2017imu].",
      formula: "(J^\\top W \\Omega J + \\lambda I)\\,\\delta\\mathbf{x} = -J^\\top W \\Omega \\mathbf{e}, \\qquad \\mathbf{x} \\leftarrow \\mathbf{x} \\oplus \\delta\\mathbf{x}",
      citations: ["dellaert2017fg", "forster2017imu"]
    },
    {
      id: "dd-huber-irls",
      title: "Iteratively Reweighted Least Squares (Huber M-Estimator)",
      category: "systems",
      markdown: "Replacing $\\tfrac{1}{2} r^2$ with a robust kernel $\\rho(r)$ turns each Gauss-Newton step into weighted least squares with diagonal factor weight $w_k = \\rho'(r_k)/r_k$ updated from the previous residual [@dellaert2017fg]. False loop closures automatically drop to $w \\ll 1$.",
      formula: "w(r) = \\begin{cases} 1, & r \\le \\delta \\\\ \\frac{\\delta}{r}\\min\\!\\left(1, \\frac{2.5\\delta}{r}\\right), & r > \\delta \\end{cases}",
      citations: ["dellaert2017fg", "barfoot2017"]
    }
  ],
  initSim: (params): Lab45Sim => {
    const spike = Number(params.outlierSpikeM ?? 2.6);
    const drift = Number(params.odomDriftRad ?? 0.045);
    const startEkfStep = String(params.mode ?? "graph") === "ekf" && spike === 0 ? 8 : 24;
    return {
      ekfStep: startEkfStep,
      outlierSpikeM: spike,
      lastParamOutlierSpikeM: spike,
      gnIter: 8,
      odomDriftRad: drift,
      lastParamOdomDriftRad: drift,
      cachedEkfKey: "",
      cachedEkf: runSe2Ekf({ numSteps: 42, outlierSpikeM: spike }),
      cachedGraphKey: "",
      cachedGraph: solvePoseGraphGn({ odomDriftRad: drift, iterations: 8 })
    };
  },
  resetSim: (sim, params) => {
    const spike = Number(params.outlierSpikeM ?? 2.6);
    sim.ekfStep = String(params.mode ?? "graph") === "ekf" && spike === 0 ? 8 : 24;
    sim.gnIter = 8;
    sim.outlierSpikeM = spike;
    sim.lastParamOutlierSpikeM = sim.outlierSpikeM;
    sim.odomDriftRad = Number(params.odomDriftRad ?? 0.045);
    sim.lastParamOdomDriftRad = sim.odomDriftRad;
  },
  stepSim: (sim, dt, params) => {
    syncSimFromParams(sim, params);
    if (dt <= 0) return;
    const mode = String(params.mode ?? "graph");
    if (mode === "ekf") {
      sim.ekfStep += dt * 7.5;
      if (sim.ekfStep > 41) sim.ekfStep = 0;
    } else {
      sim.gnIter += dt * 2.2;
      if (sim.gnIter > 10) sim.gnIter = 0;
    }
  },
  getHud: (sim, params): HudMetric[] => {
    const mode = String(params.mode ?? "graph");
    if (mode === "ekf") {
      const ekf = getEkf(sim, params);
      const idx = clamp(Math.round(sim.ekfStep), 0, ekf.steps.length - 1);
      const cur = ekf.steps[idx];
      return [
        { label: "Mode", value: "SE(2) EKF", tone: "blue" },
        { label: "Pos RMSE", value: ekf.rmsePosM.toFixed(3), unit: "m", tone: ekf.rmsePosM < 0.2 ? "green" : "red" },
        { label: "NIS γ", value: cur.nis !== null ? cur.nis.toFixed(2) : "N/A", tone: cur.rejectedOutlier ? "red" : "purple" },
        { label: "Outliers Gated", value: String(ekf.rejectedCount), tone: ekf.rejectedCount > 0 ? "green" : "amber" },
        { label: "min λ(P)", value: cur.covMinEig.toExponential(1), tone: "green" }
      ];
    }
    const graph = getGraph(sim, params);
    return [
      { label: "Mode", value: "48×48 GN", tone: "purple" },
      { label: "ATE vs True", value: graph.ateTrueM.toFixed(3), unit: "m", tone: graph.ateTrueM < 0.22 ? "green" : "red" },
      { label: "Loop Gap", value: graph.loopGapM.toFixed(3), unit: "m", tone: graph.loopGapM < 0.15 ? "green" : "orange" },
      { label: "GN Iter", value: `${Math.round(sim.gnIter)}/10`, tone: "blue" },
      { label: "False Weight", value: graph.falseEdgeWeight.toFixed(3), tone: graph.falseEdgeWeight < 0.2 ? "green" : "red" }
    ];
  },
  getHandles: (safe, state): DragHandle[] => {
    const mode = String(state.params.mode ?? "graph");
    const area = computeLayout(safe);
    const inner =
      state.sim.lastInner &&
      Math.abs(state.sim.lastInner.fullW - area.w) < 2 &&
      Math.abs(state.sim.lastInner.fullH - area.h) < 2
        ? state.sim.lastInner
        : approxArenaInner(arenaFix(area));
    const tg = computeTrackGeom(inner);
    const out: DragHandle[] = [];

    if (mode === "ekf") {
      if (isHandleFocused(state, "ekfStep")) {
        const stepFrac = clamp(state.sim.ekfStep, 0, 41) / 41;
        out.push({ id: "ekfStep", x: tg.barX + stepFrac * tg.barW, y: tg.barY, radius: 8, label: `k=${Math.round(state.sim.ekfStep)}` });
      }
      if (isHandleFocused(state, "outlierSpike")) {
        const spikeFrac = clamp(state.sim.outlierSpikeM, 0, 4.0) / 4.0;
        out.push({ id: "outlierSpike", x: tg.bar2X + spikeFrac * tg.barW, y: tg.barY, radius: 8, label: `Spike=${state.sim.outlierSpikeM.toFixed(1)}m` });
      }
      return out;
    }

    if (isHandleFocused(state, "gnIter")) {
      const iterFrac = clamp(state.sim.gnIter, 0, 10) / 10;
      out.push({ id: "gnIter", x: tg.barX + iterFrac * tg.barW, y: tg.barY, radius: 8, label: `GN k=${Math.round(state.sim.gnIter)}` });
    }
    if (isHandleFocused(state, "odomDrift")) {
      const driftFrac = clamp(state.sim.odomDriftRad, 0, 0.08) / 0.08;
      out.push({ id: "odomDrift", x: tg.bar2X + driftFrac * tg.barW, y: tg.barY, radius: 8, label: `Drift=${state.sim.odomDriftRad.toFixed(3)}` });
    }
    return out;
  },
  onDrag: (handleId, ctx, sim) => {
    const area = computeLayout(ctx.safe);
    const inner = sim.lastInner ?? approxArenaInner(area);
    const tg = computeTrackGeom(inner);

    if (handleId === "ekfStep") {
      sim.ekfStep = Math.round(clamp((ctx.x - tg.barX) / tg.barW, 0, 1) * 41);
    } else if (handleId === "outlierSpike") {
      sim.outlierSpikeM = Number((clamp((ctx.x - tg.bar2X) / tg.barW, 0, 1) * 4.0).toFixed(1));
    } else if (handleId === "gnIter") {
      sim.gnIter = Math.round(clamp((ctx.x - tg.barX) / tg.barW, 0, 1) * 10);
    } else if (handleId === "odomDrift") {
      sim.odomDriftRad = Number((clamp((ctx.x - tg.bar2X) / tg.barW, 0, 1) * 0.08).toFixed(3));
    }
  },
  draw: (ctx, safe, state) => {
    const mode = String(state.params.mode ?? "graph");
    const area = computeLayout(safe);
    const inner = drawPanelFrame(
      ctx,
      area.x,
      area.y,
      area.w,
      area.h,
      mode === "ekf"
        ? "Mode A: SE(2) EKF · Joseph Covariance & NIS Gate"
        : "Mode B: 16-Pose Corridor Factor Graph (48×48 Sparse LDLᵀ)",
      mode === "ekf"
        ? "P+ = (I−KH)P(I−KH)ᵀ + KRKᵀ · χ²₀.₉₅ = 5.99"
        : "H δx = −b · Huber IRLS vs L₂",
      mode === "ekf" ? PALETTE.blue : PALETTE.purple
    );
    state.sim.lastInner = inner;

    ctx.save();
    ctx.beginPath();
    ctx.rect(inner.x, inner.y, inner.w, inner.h);
    ctx.clip();

    const tg = computeTrackGeom(inner);
    const mapH = tg.mapH;

    if (mode === "ekf") {
      const ekf = getEkf(state.sim, state.params);
      const curIdx = clamp(Math.round(state.sim.ekfStep), 0, ekf.steps.length - 1);
      const cur = ekf.steps[curIdx];

      let minX = -1,
        maxX = 6,
        minY = -2.2,
        maxY = 3.6;
      for (const s of ekf.steps) {
        minX = Math.min(minX, s.truePose.x - 0.8, s.odomPose.x - 0.8, s.estPose.x - 0.8);
        maxX = Math.max(maxX, s.truePose.x + 0.8, s.odomPose.x + 0.8, s.estPose.x + 0.8);
        minY = Math.min(minY, s.truePose.y - 0.8, s.odomPose.y - 0.8, s.estPose.y - 0.8);
        maxY = Math.max(maxY, s.truePose.y + 0.8, s.odomPose.y + 0.8, s.estPose.y + 0.8);
      }
      const boxRect = { x: inner.x + 4, y: inner.y + 4, w: inner.w - 8, h: Math.max(44, mapH - 8) };
      const scale = Math.min((boxRect.w - 20) / (maxX - minX), (boxRect.h - 24) / (maxY - minY));
      const ox = boxRect.x + boxRect.w * 0.5 - 0.5 * (minX + maxX) * scale;
      const oy = boxRect.y + boxRect.h * 0.5 + 8 + 0.5 * (minY + maxY) * scale;
      const toPx = (wx: number, wy: number): [number, number] => [ox + wx * scale, oy - wy * scale];

      drawRoundedBox(ctx, boxRect.x, boxRect.y, boxRect.w, boxRect.h, 8, {
        fill: "#fcfdff",
        stroke: PALETTE.line
      });

      const drawPath = (pts: Pose2D[], color: string, lw: number, dash?: number[]) => {
        ctx.save();
        ctx.beginPath();
        pts.forEach((p, idx) => {
          const [px, py] = toPx(p.x, p.y);
          if (idx === 0) ctx.moveTo(px, py);
          else ctx.lineTo(px, py);
        });
        ctx.strokeStyle = color;
        ctx.lineWidth = lw;
        if (dash) ctx.setLineDash(dash);
        ctx.stroke();
        ctx.restore();
      };

      drawPath(ekf.steps.slice(0, curIdx + 1).map((s) => s.truePose), PALETTE.mute, 1.8, [5, 4]);
      drawPath(ekf.steps.slice(0, curIdx + 1).map((s) => s.odomPose), PALETTE.orange, 1.7, [3, 3]);
      drawPath(ekf.steps.slice(0, curIdx + 1).map((s) => s.estPose), PALETTE.green, 2.5);

      for (let i = 0; i <= curIdx; i += 4) {
        const s = ekf.steps[i];
        const [ex, ey] = toPx(s.estPose.x, s.estPose.y);
        const ell = cov2dEigenEllipse(s.P);
        ctx.save();
        ctx.beginPath();
        ctx.ellipse(ex, ey, clamp(ell.rx * scale, 2, 48), clamp(ell.ry * scale, 2, 48), -ell.ang, 0, Math.PI * 2);
        ctx.fillStyle = "rgba(27, 175, 122, 0.08)";
        ctx.fill();
        ctx.strokeStyle = "rgba(27, 175, 122, 0.45)";
        ctx.lineWidth = 1;
        ctx.stroke();
        ctx.restore();
      }

      for (const lm of ekf.landmarks) {
        const [lx, ly] = toPx(lm.x, lm.y);
        ctx.save();
        ctx.translate(lx, ly);
        ctx.rotate(Math.PI / 4);
        ctx.fillStyle = lm.id === cur.landmarkId ? PALETTE.blue : "#ffffff";
        ctx.strokeStyle = PALETTE.blue;
        ctx.lineWidth = 1.8;
        ctx.fillRect(-5, -5, 10, 10);
        ctx.strokeRect(-5, -5, 10, 10);
        ctx.restore();
        drawPillLabel(ctx, lm.id, lx, ly - 13, { color: PALETTE.blue, bounds: boxRect });
      }

      if (cur.landmarkId) {
        const lm = ekf.landmarks.find((l) => l.id === cur.landmarkId);
        if (lm) {
          const [ex, ey] = toPx(cur.estPose.x, cur.estPose.y);
          const [lx, ly] = toPx(lm.x, lm.y);
          drawDashedLeader(ctx, ex, ey, lx, ly, cur.rejectedOutlier ? PALETTE.red : PALETTE.blue);
        }
      }

      drawBadge(
        ctx,
        cur.rejectedOutlier
          ? `STEP ${cur.step}: OUTLIER REJECTED (NIS=${cur.nis?.toFixed(1)})`
          : cur.injectedOutlier
          ? `STEP ${cur.step}: OUTLIER ABSORBED (NO GATE)`
          : `RMSE=${ekf.rmsePosM.toFixed(3)}m · Gated=${ekf.rejectedCount}`,
        boxRect.x + boxRect.w * 0.5,
        boxRect.y + 13,
        cur.rejectedOutlier || cur.injectedOutlier ? PALETTE.red : PALETTE.green,
        { bounds: boxRect }
      );
    } else {
      // Mode B: 16-Pose Corridor + Inline Hessian Spy Panel (responsive split)
      const graph = getGraph(state.sim, state.params);
      const splitArea = {
        x: inner.x,
        y: inner.y,
        w: inner.w,
        h: mapH,
        cx: inner.cx,
        cy: inner.y + mapH * 0.5,
        fullW: inner.fullW,
        fullH: mapH
      };
      const two = computeResponsiveTwoPanels(splitArea, true, true, {
        pad: 2,
        gap: 8,
        leftFrac: 0.65,
        topFrac: 0.52,
        minSideBySideW: 460
      });
      const mapBox = two.left;
      const spyBoxRect = two.right;

      drawRoundedBox(ctx, mapBox.x, mapBox.y, mapBox.w, mapBox.h, 8, {
        fill: "#fcfdff",
        stroke: PALETTE.line
      });

      const scale = Math.min(Math.max(8, mapBox.w - 36) / 8.5, Math.max(8, mapBox.h - 36) / 6.2);
      const ox = mapBox.x + mapBox.w * 0.5 - 3.0 * scale;
      const oy = mapBox.y + mapBox.h * 0.5 + 8 + 2.0 * scale;
      const toPx = (wx: number, wy: number): [number, number] => [ox + wx * scale, oy - wy * scale];

      const drawChain = (poses: Pose2D[], color: string, lw: number, dash?: number[]) => {
        ctx.save();
        ctx.beginPath();
        poses.forEach((p, idx) => {
          const [px, py] = toPx(p.x, p.y);
          if (idx === 0) ctx.moveTo(px, py);
          else ctx.lineTo(px, py);
        });
        ctx.strokeStyle = color;
        ctx.lineWidth = lw;
        if (dash) ctx.setLineDash(dash);
        ctx.stroke();
        ctx.restore();
      };

      drawChain(graph.truePoses, PALETTE.mute, 1.6, [5, 4]);
      drawChain(graph.odomPoses, PALETTE.orange, 1.8, [3, 3]);
      drawChain(graph.estPoses, graph.ateTrueM < 0.25 ? PALETTE.green : PALETTE.red, 2.5);

      for (const edge of graph.edges) {
        if (edge.kind === "odom") continue;
        const [x1, y1] = toPx(graph.estPoses[edge.from].x, graph.estPoses[edge.from].y);
        const [x2, y2] = toPx(graph.estPoses[edge.to].x, graph.estPoses[edge.to].y);
        drawArrow(ctx, x1, y1, x2, y2, {
          color: edge.kind === "loop" ? PALETTE.green : PALETTE.red,
          lineWidth: edge.kind === "loop" ? 2.2 : 1.8,
          dash: edge.kind === "false" ? [4, 3] : undefined
        });
      }

      graph.estPoses.forEach((p, idx) => {
        const [px, py] = toPx(p.x, p.y);
        ctx.save();
        ctx.fillStyle = idx === 0 || idx === 15 ? PALETTE.blue : PALETTE.white;
        ctx.strokeStyle = idx === 4 || idx === 12 ? PALETTE.purple : PALETTE.ink;
        ctx.lineWidth = 1.6;
        ctx.beginPath();
        ctx.arc(px, py, 3.6, 0, Math.PI * 2);
        ctx.fill();
        ctx.stroke();
        ctx.restore();
      });

      drawBadge(
        ctx,
        `ATE=${graph.ateTrueM.toFixed(3)}m · Gap=${graph.loopGapM.toFixed(3)}m`,
        mapBox.x + mapBox.w * 0.5,
        mapBox.y + 13,
        graph.ateTrueM < 0.25 ? PALETTE.green : PALETTE.red,
        { bounds: mapBox }
      );

      drawRoundedBox(ctx, spyBoxRect.x, spyBoxRect.y, spyBoxRect.w, spyBoxRect.h, 8, {
        fill: "#ffffff",
        stroke: PALETTE.line
      });
      const spyBox = Math.max(24, Math.min(spyBoxRect.w - 20, spyBoxRect.h - 28));
      const bx0 = spyBoxRect.x + (spyBoxRect.w - spyBox) * 0.5;
      const by0 = spyBoxRect.y + 20 + Math.max(0, (spyBoxRect.h - 24 - spyBox) * 0.5);
      const cell = spyBox / 16;

      let maxNorm = 1;
      for (let i = 0; i < 16; i++) {
        for (let j = 0; j < 16; j++) {
          if (graph.hessianBlockNorms[i][j] > maxNorm) maxNorm = graph.hessianBlockNorms[i][j];
        }
      }
      for (let i = 0; i < 16; i++) {
        for (let j = 0; j < 16; j++) {
          const val = graph.hessianBlockNorms[i][j];
          if (val <= 1e-6) continue;
          const isOff = Math.abs(i - j) > 1;
          const isFalse = (i === 4 && j === 12) || (i === 12 && j === 4);
          const alpha = clamp(0.28 + 0.72 * (Math.log10(1 + val) / Math.log10(1 + maxNorm)), 0.28, 1);
          ctx.fillStyle = isFalse
            ? `rgba(227,73,72,${alpha})`
            : isOff
            ? `rgba(27,175,122,${alpha})`
            : `rgba(42,120,214,${alpha})`;
          ctx.fillRect(bx0 + j * cell + 0.4, by0 + i * cell + 0.4, cell - 0.8, cell - 0.8);
        }
      }
      ctx.save();
      ctx.strokeStyle = PALETTE.line;
      ctx.strokeRect(bx0, by0, spyBox, spyBox);
      ctx.font = '700 9.5px ui-monospace, SFMono-Regular, Menlo, monospace';
      ctx.fillStyle = PALETTE.ink;
      ctx.textAlign = "center";
      ctx.fillText("48×48 H Spy Plot", spyBoxRect.x + spyBoxRect.w * 0.5, spyBoxRect.y + 12, Math.max(40, spyBoxRect.w - 12));
      ctx.restore();
    }

    // Clamped bottom handle tracks strictly inside inner
    const leftHandleId = mode === "ekf" ? "ekfStep" : "gnIter";
    const rightHandleId = mode === "ekf" ? "outlierSpike" : "odomDrift";
    ctx.save();
    ctx.strokeStyle = PALETTE.line;
    ctx.lineWidth = 4;
    ctx.lineCap = "round";
    ctx.beginPath();
    if (isHandleFocused(state, leftHandleId)) {
      ctx.moveTo(tg.barX, tg.barY);
      ctx.lineTo(tg.barX + tg.barW, tg.barY);
    }
    if (isHandleFocused(state, rightHandleId)) {
      ctx.moveTo(tg.bar2X, tg.barY);
      ctx.lineTo(tg.bar2X + tg.barW, tg.barY);
    }
    ctx.stroke();
    ctx.restore();
    ctx.restore();

    const handles = lab45EkfFactorGraphSlam.getHandles!(safe, state);
    for (const h of handles) {
      drawDragHandle(ctx, h, {
        hovered: state.hoveredHandle === h.id,
        active: state.activeHandle === h.id,
        accent: h.id === "outlierSpike" || h.id === "odomDrift" ? PALETTE.orange : PALETTE.blue,
        labelOffsetY: -15,
        bounds: inner
      });
    }
  },
  Inspector: Lab45Inspector
};

function arenaFix(area: { x: number; y: number; w: number; h: number }) {
  return area;
}
