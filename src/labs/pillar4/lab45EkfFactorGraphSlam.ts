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
      body: "Imagine walking down a dark office hallway while counting your paces and turns. Even tiny slips in each step slowly bend your mental map until you reach a doorway in the wrong spot. **SLAM** (Simultaneous Localization and Mapping) is the engineering problem of tracking a vehicle's position and heading while building a consistent map of its surroundings. Here we track a 2D pose $(x, y, \\theta)$ in the rigid-motion space $SE(2)$, where $(x, y)$ is position in meters and $\\theta$ is heading angle in radians. Notice the crucial separation between physical reality and estimator belief: the robot never teleports, yet its internal estimate can drift whenever wheels slip.\n\nOn screen right now, the dashed gray path marks the robot's true corridor trajectory. The dashed orange path shows raw wheel odometry bending away as tiny heading errors accumulate. The solid green path is the onboard estimator's pose belief, wrapped in shaded green $2\\sigma$ uncertainty ellipses that outline the 95 percent confidence zone around each estimate. Blue diamonds mark known landmarks that send range-and-bearing measurements back to the vehicle. Next, we zoom into the two-step prediction and correction rhythm that keeps that green belief anchored to reality.",
      callout: "Dashed gray is physical ground truth, dashed orange is slipping wheel odometry, and solid green with $2\\sigma$ ellipses is the estimator's pose belief.",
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
      body: "Slide 1 showed wheel odometry drifting away from the true hallway whenever the robot moves blind. To fuse noisy wheel counts with occasional landmark pings, engineers use an **Extended Kalman Filter** (EKF), which maintains both a pose estimate and a $3\\times 3$ **covariance matrix** $P$ measuring uncertainty in $(x, y, \\theta)$. The filter repeats a simple two-beat rhythm at every step. First, during **prediction**, wheel commands advance the pose through a local linearized motion model $F$ and add **process noise** $Q$, which swells the green $2\\sigma$ uncertainty ellipses as blind error grows.\n\nSecond, whenever a blue diamond landmark sends a range-and-bearing ping, the **update** step compares the actual sensor reading against the filter's prediction. That mismatch is called the **innovation** $\\nu$. Using the measurement Jacobian $H$ (how readings change with pose) and sensor noise $R$, the filter computes the **Kalman gain** $K$, which balances trust between the wheels and the landmark. Applying $K$ pulls the green path back toward the dashed gray truth and snaps the uncertainty ellipse smaller. Next, we examine a subtle numerical bug that can break covariance updates on real onboard computers.",
      callout: "Watch green $2\\sigma$ ellipses swell during blind wheel prediction and snap tighter each time a blue landmark ping arrives.",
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
      body: "Slide 2 showed landmark updates shrinking the uncertainty covariance matrix $P$ at every measurement. For a covariance matrix to describe real physical uncertainty, it must be symmetric and **positive-definite** ($P \\succ 0$), meaning every variance direction has a strictly positive smallest eigenvalue $\\lambda_{\\min}(P) > 0$. A negative eigenvalue is not a real physical phenomenon; it is a floating-point computer artifact that breaks square roots, matrix inverses, and uncertainty ellipses.\n\nWhy does that artifact happen? Many textbooks write the short covariance update $P^+ = (I - KH)P$, which subtracts two nearly equal matrices whenever a sharp sensor shrinks uncertainty quickly. Over thousands of fast navigation ticks, tiny rounding errors accumulate until $P^+$ loses symmetry or produces $\\lambda_{\\min}(P) < 0$. Real flight and ground estimators therefore use the **Joseph form**, $P^+ = (I - KH)P(I - KH)^\\top + KRK^\\top$. Because it adds two symmetric quadratic terms, $P^+$ stays strictly positive-definite on every single step. Next, we see what happens when a real physical sensor reflection sends a completely bogus reading into that filter.",
      callout: "Summing two symmetric quadratic terms in the Joseph update guarantees $\\lambda_{\\min}(P) > 0$ across thousands of floating-point updates.",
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
      title: "Blocking Multipath Glitches With Mahalanobis NIS",
      body: "Slide 3 protected the EKF from internal floating-point arithmetic bugs. Real hallways also introduce hardware measurement anomalies called **multipath glitches**, where a laser or radio beam bounces off glass or metal before returning, adding meters of fake range error. A single unguarded $+2.8\\text{ m}$ spike at step 20 can yank the green belief path straight through a wall. Checking raw error in meters is unreliable because a $1\\text{ m}$ surprise is shocking when you know your pose within $0.1\\text{ m}$, yet completely normal when your uncertainty spans $2\\text{ m}$.\n\nTo measure surprise in units of expected uncertainty, estimators compute **Normalized Innovation Squared** (NIS), defined as the squared **Mahalanobis distance** $\\gamma = \\nu^\\top S^{-1} \\nu$. Here $\\nu$ is the 2D range-and-bearing innovation and $S = HPH^\\top + R$ is the predicted **innovation covariance** combining pose uncertainty and sensor noise. Under normal 2D Gaussian noise, $\\gamma$ follows a chi-squared distribution whose 95 percent ceiling is $\\chi^2_{2, 0.95} = 5.99$. Any ping scoring above $5.99$ is flagged in red and skipped before it can corrupt the state. Next, we ask what even a clean EKF cannot fix when a robot loops back to its starting door.",
      callout: "Red dashed rays mark corrupted measurements exceeding the $5.99$ chi-squared gate so the filter skips them before updating.",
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
      title: "Sparse Factor Graphs and Full-Corridor Loop Closure",
      body: "Slides 1 through 4 kept a sequential EKF accurate along the robot's current step. However, an EKF summarizes past poses into one compact current vector, a process called **marginalization**. If wheel drift slowly twists an entire hallway and the robot only recognizes its starting doorway at the very end, a filter cannot go back and unbend the earlier corners it already compressed away. To solve the full corridor consistently, modern SLAM uses a **factor graph**, which keeps all 16 poses active at once ($16 \\times 3 = 48$ variables in $x, y, \\theta$) and links them with spring-like relative motion constraints.\n\nLook at the two panels on screen now. On the left, recognizing pose 15 back at pose 0 adds a green **loop closure** arrow that pulls the drifted orange chain onto the dashed gray true corridor, slashing both **Loop Gap** and **ATE** (Average Trajectory Error in meters against ground truth). On the right, the $48\\times 48$ **Hessian spy plot** shows which poses talk directly to each other inside the solver matrix $H = J^\\top \\Omega J$. Consecutive odometry links form the narrow blue diagonal band, while loop closure adds only two green corner blocks so sparse $LDL^\\top$ factorization solves the entire map in milliseconds. Next, we see what happens when a robot mistakes two lookalike corners for a real loop.",
      callout: "Keeping most entries of the $48\\times 48$ Hessian empty lets sparse $LDL^\\top$ optimization correct all 16 corridor poses together.",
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
      body: "Slide 5 showed how one true loop closure heals an entire drifted hallway map. That global power creates a dangerous vulnerability in repetitive office buildings or warehouses where two different corners look identical to a camera or lidar. Linking distinct corners 4 and 12 by mistake is called **perceptual aliasing**, shown as the red dashed shortcut across the corridor. Under standard quadratic $L_2$ **least squares** (cost $\\frac{1}{2}r^2$ for mismatch $r$), the pulling force grows linearly without limit as error grows, allowing one bad red edge to tear every valid odometry constraint apart.\n\nTo make global optimization resilient, SLAM back-ends replace quadratic error with a **robust M-estimator** solved by **Iteratively Reweighted Least Squares** (IRLS). On each Gauss-Newton iteration, a **Huber kernel** checks every edge's current mismatch $r$. Small inlier errors stay at full weight $w = 1$, while huge conflicting residuals beyond cutoff $\\delta$ receive tiny weights $w(r) \\ll 1$, silencing the red alias edge so the true corridor topology survives. Next, you take direct control of both the EKF and the factor graph across four hands-on steps.",
      callout: "Huber IRLS drives the false red edge weight near zero while preserving full weight on consistent odometry and true loop edges.",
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
      body: "Let us test the EKF predict-and-update cycle from Slides 2 and 3 directly on a clean corridor run with zero sensor glitches. Right now, the filter sits early in the loop near step 8. Between blue diamond landmarks, wheel prediction adds process noise $Q$ and swells the shaded green $2\\sigma$ confidence ellipses. Whenever a blue dashed measurement ray connects to a landmark, the Kalman update pulls the green belief path closer to dashed gray ground truth and shrinks the ellipse.\n\nAs you advance the timeline handle along the bottom rail, monitor the smallest covariance eigenvalue $\\lambda_{\\min}(P)$ in the HUD and Inspector. Because the solver computes the symmetric Joseph form instead of naive subtraction, uncertainty can shrink sharply on every landmark ping without ever turning negative or breaking matrix symmetry. Carry the estimator deep into the final leg of the corridor to watch dozens of breathing cycles stay mathematically valid.",
      tryPrompt: "Advance the EKF timeline scrubber along the bottom rail into the final leg of the corridor and watch the green $2\\sigma$ ellipses swell between landmarks, snap tighter on updates, and keep $\\lambda_{\\min}(P) > 0$.",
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
        prompt: "Track the robot's EKF belief into the final leg of the trajectory while verifying strictly positive-definite Joseph covariance ($\\lambda_{\\min}(P) > 0$) across every landmark update.",
        hint: "Drag the step scrubber handle along the bottom rail toward the right end of the trajectory timeline and check that min λ(P) stays positive.",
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
      takeaway: "Joseph-form covariance updates shrink pose uncertainty at every landmark ping while guaranteeing symmetric positive-definite matrices.",
      whyExplanation:
        "You just verified sequential Bayesian filtering with a numerically stable Joseph covariance update across nearly the entire trajectory. Blind dead-reckoning segments inflate $P$ via $FPF^\\top + Q$, while range-bearing updates contract it through $(I-KH)P(I-KH)^\\top + KRK^\\top$, preventing rounding noise from ever producing invalid negative eigenvalues.",
      formalization: {
        label: "Formalize: Joseph-Form SE(2) EKF Update",
        formula: "P_{k|k-1} = F P F^\\top + Q, \\qquad P^+ = (I - K H) P (I - K H)^\\top + K R K^\\top \\succ 0",
        note: "Adding the symmetric quadratic term $K R K^\\top \\succeq 0$ guarantees symmetry and positive-definiteness under finite floating-point precision.",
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
          body: "Step 1 proved that a Joseph-form EKF stays smooth and valid when every landmark measurement obeys normal Gaussian noise. Real indoor corridors break that assumption whenever a range beam reflects off glass or metal, injecting a sudden $+2.8\\text{ m}$ **multipath glitch** right at step 20. Look at the live path now: with outlier gating disabled, the EKF trusts that impossible ping blindly and drags the green belief path far off the true hallway.\n\nNotice how the Inspector bar chart diagnoses the failure automatically. Each blue bar shows the **Normalized Innovation Squared** score $\\gamma = \\nu^\\top S^{-1} \\nu$, measuring how many squared standard deviations the ping deviated from expectation. At step 20, the orange bar rockets far above the dashed red $95\\%$ chi-squared line at $5.99$. Next, you will activate statistical gating to reject that corrupted reading before it touches the pose state.",
          callout: "Without statistical gating, a single reflected ping at step 20 yanks the EKF belief far off the hallway.",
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
      body: "Right now, a $+2.8\\text{ m}$ multipath reflection strikes at step 20 while statistical gating is turned off, driving overall position error well above $0.20\\text{ m}$. Remember from Slide 4 why the filter does not use a fixed meter cutoff: it computes the **innovation residual** $\\nu$ (actual minus predicted range and bearing) and weights it by the inverse **innovation covariance** $S = HPH^\\top + R$, which combines current pose uncertainty $P$ and sensor noise $R$.\n\nThat Mahalanobis score $\\gamma = \\nu^\\top S^{-1} \\nu$ obeys a 2-degree-of-freedom chi-squared distribution for honest measurements, staying below $5.99$ in 95 percent of valid pings. Protect the estimator against the step-20 multipath spike so the impossible measurement is skipped before the Kalman update runs and trajectory accuracy recovers below $0.20\\text{ m}$ RMSE. You can also test smaller or larger spike sizes with the range-spike handle to find where the gate triggers.",
      tryPrompt: "Protect the EKF from the step-20 multipath spike so the corrupted reading is gated out and position RMSE recovers cleanly below $0.20\\text{ m}$.",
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
        prompt: "Defend the EKF against the step-20 multipath glitch so at least one outlier ping is rejected and overall position RMSE drops below $0.20\\text{ m}$.",
        hint: "Turn on the chi-squared NIS outlier gate control so measurements whose Mahalanobis score exceeds 5.99 are skipped before updating the pose.",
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
        question: "A drone's laser rangefinder returns a reading $1.5\\text{ m}$ farther than predicted. Why does the EKF test $\\gamma = \\nu^\\top S^{-1} \\nu$ against $\\chi^2_{2,0.95} = 5.99$ instead of rejecting every ping with raw error above $1.0\\text{ m}$?",
        options: [
          "Because scaling $\\nu$ by $S^{-1}$ measures surprise relative to current pose and sensor uncertainty, rejecting outliers when confident while still accepting valid corrections after long blind drift.",
          "Because multiplying by $S^{-1}$ forces the Kalman gain $K$ to stay equal to the identity matrix on every step.",
          "Because raw meter residuals cannot be computed in $SE(2)$ without deleting earlier wheel odometry.",
          "Because dividing by $S$ guarantees that true multipath spikes always have $\\gamma = 0$."
        ],
        correctIndex: 0,
        hint: "Ask whether a $1.5\\text{ m}$ discrepancy means the same thing when your pose ellipse is $0.1\\text{ m}$ wide versus $2.5\\text{ m}$ wide.",
        explanation: "Innovation covariance $S = HPH^\\top + R$ scales the residual by how uncertain the estimator currently is. A $1.5\\text{ m}$ residual triggers $\\gamma > 5.99$ when the robot is confident, yet passes safely after long blind motion when $P$ is large so the filter can recover instead of locking out every future landmark."
      },
      takeaway: "Normalized Innovation Squared gating rejects corrupted pings exceeding the 95 percent chi-squared bound before they can poison the state.",
      whyExplanation:
        "Activating the Mahalanobis chi-squared test stopped the filter from absorbing the bogus step-20 reflection. Because the outlier's squared innovation divided by predicted spread $S$ shot far past $5.99$, skipping that single measurement let dead reckoning bridge step 20 cleanly until normal landmarks resumed.",
      formalization: {
        label: "Formalize: χ² Mahalanobis NIS Test",
        formula: "\\gamma = \\boldsymbol{\\nu}^\\top S^{-1} \\boldsymbol{\\nu} \\le \\chi^2_{2, 0.95} = 5.99, \\qquad S = H P H^\\top + R",
        note: "Measurements falling outside the $95\\%$ confidence ellipsoid are skipped so only wheel prediction advances the state on that tick.",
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
          body: "Steps 1 and 2 showed how an EKF tracks the robot's current pose sequentially while blocking bad pings. Because an EKF marginalizes past states into a single current vector, recognizing your starting doorway at the end of a long loop cannot retroactively unbend the corners you already walked past. We now switch to a **16-pose factor graph**, which keeps all 16 corridor poses active simultaneously ($16 \\times 3 = 48$ variables).\n\nEvery odometry constraint acts like a spring linking consecutive poses, assembling local Jacobians $J$ and inverse-covariance stiffness weights $\\Omega$ into the $48\\times 48$ **information matrix** (or Hessian) $H = J^\\top \\Omega J$ drawn on the right spy plot. Right now, with the loop open, only neighbor blocks along the blue diagonal are nonzero, so wheel yaw drift leaves a wide gap between pose 15 and pose 0. Next, you will close the loop and watch sparse optimization correct the entire trajectory at once.",
          callout: "An open corridor produces a purely tridiagonal Hessian; adding a loop closure inserts green $(0, 15)$ corner blocks.",
          presetPatch: { mode: "graph", enableNisGate: true, outlierSpikeM: 2.6, updateStride: 2, enableLoopClosure: false, enableFalseLoopEdge: false, useHuber: true, odomDriftRad: 0.05 },
          visibleLayers: ["graph", "spy"],
          focusHandles: [],
          hudIndices: [1, 2],
          autoPlay: false,
          camera: { scale: 1.0, nx: 0.50, ny: 0.50 }
        }
      ],
      body: "On screen now, the robot has walked all 16 steps around the rectangular corridor using wheel odometry alone, accumulating angular drift at every corner. Because no loop constraint links the final pose back to the origin, the estimated chain sits right on top of the drifted orange odometry path with a large **Loop Gap**, and the $48\\times 48$ Hessian spy plot on the right remains strictly tridiagonal.\n\nIntroduce the real place-recognition link between the end of the corridor and the starting doorway so Gauss-Newton optimization can distribute the accumulated drift evenly across all 16 poses and shrink **Loop Gap** below $0.08\\text{ m}$. Watch the green corner blocks appear in the spy plot while the interior of the matrix stays empty, and optionally scrub the Gauss-Newton iteration handle to watch the map snap into alignment step by step.",
      tryPrompt: "Close the corridor trajectory using global place recognition so sparse Gauss-Newton optimization pulls the Loop Gap below $0.08\\text{ m}$, and inspect how the $48\\times 48$ Hessian spy plot changes.",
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
        prompt: "Reconcile the robot's return to its starting doorway via global factor-graph optimization so the corridor Loop Gap shrinks under $0.08\\text{ m}$.",
        hint: "Activate the true loop-closure constraint linking pose 15 back to pose 0 so Gauss-Newton pulls both ends together across all 16 poses.",
        check: (sim, params) => {
          const g = getGraph(sim, params);
          return Boolean(params.enableLoopClosure) && g.loopGapM < 0.08;
        },
        progressText: (sim, params) => {
          const g = getGraph(sim, params);
          return `Loop ${params.enableLoopClosure ? "Closed" : "Open"} · Gap=${g.loopGapM.toFixed(3)} m (target < 0.08 m)`;
        }
      },
      takeaway: "Loop closure adds sparse $(0, 15)$ corner blocks to the $48\\times 48$ Hessian and distributes corridor drift smoothly across every pose.",
      whyExplanation:
        "Adding the loop-closure constraint coupled the final and initial poses directly inside the sparse normal equations $H\\,\\delta\\mathbf{x} = -\\mathbf{b}$. Solving those equations with sparse $LDL^\\top$ factorization spread the accumulated angular slip evenly backward through all 16 poses, collapsing both Loop Gap and global trajectory error without filling the matrix densely.",
      formalization: {
        label: "Formalize: 48×48 Sparse LDLᵀ Normal Equations",
        formula: "(J^\\top W \\Omega J + \\lambda I)\\,\\delta\\mathbf{x} = -J^\\top W \\Omega \\mathbf{e}, \\qquad \\mathbf{x} \\leftarrow \\mathbf{x} \\oplus \\delta\\mathbf{x}",
        note: "Sequential odometry creates an $O(N)$ tridiagonal band while loop closures add sparse off-diagonal blocks solved cleanly via $LDL^\\top$.",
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
          body: "Step 3 showed how a single true loop closure heals an entire drifted building map. Now we face the dark side of global optimization: what happens when two completely different corners look identical to a camera or lidar? That false match between corner 4 and corner 12 is called **perceptual aliasing**, drawn as the red dashed arrow cutting across the hallway and the red $(4, 12)$ blocks in the spy plot.\n\nRight now, the solver minimizes naive quadratic $L_2$ **error** ($\\frac{1}{2}r^2$). Because the derivative of $\\frac{1}{2}r^2$ grows linearly without bound, a single huge false residual pulls harder than a dozen honest odometry edges combined, folding the map into a pretzel. **Iteratively Reweighted Least Squares** (IRLS) with a **Huber M-estimator** recomputes each edge's weight $w(r)$ on every Gauss-Newton step, shrinking extreme outliers toward zero so valid corridor geometry stays intact.",
          callout: "Naive $L_2$ lets one false $(4, 12)$ loop edge distort the entire map; robust Huber weighting neutralizes it automatically.",
          presetPatch: { mode: "graph", enableNisGate: true, outlierSpikeM: 2.6, updateStride: 2, enableLoopClosure: true, enableFalseLoopEdge: true, useHuber: false, odomDriftRad: 0.045 },
          visibleLayers: ["graph", "spy"],
          focusHandles: [],
          hudIndices: [1, 4],
          autoPlay: false,
          camera: { scale: 1.0, nx: 0.50, ny: 0.50 }
        }
      ],
      body: "Look at the distorted red trajectory on screen right now. Both the true loop closure $(15 \\to 0)$ and the bogus perceptual-aliasing edge $(4 \\to 12)$ are present in the graph, and standard quadratic $L_2$ optimization assigns full weight $w = 1.0$ to that impossible shortcut. As a result, Average Trajectory Error (ATE) balloons far above $0.25\\text{ m}$ and the red map tears away from dashed gray reality.\n\nKeep the false perceptual-aliasing edge active inside the graph, just as a real robot cannot always tell ahead of time which loop match is wrong, and defend the back-end solver so the conflicting shortcut automatically loses influence (false edge weight below $0.20$) and global corridor accuracy recovers below $0.25\\text{ m}$ ATE. Watch the red $(4, 12)$ blocks fade inside the spy plot as the map snaps back to green.",
      tryPrompt: "Keep the false perceptual-aliasing edge in the graph and harden the factor-graph objective so the outlier weight collapses below $0.20$ and corridor ATE recovers below $0.25\\text{ m}$.",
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
        prompt: "Neutralize the active false perceptual-aliasing edge using a robust optimization kernel so its weight falls below $0.20$ and trajectory ATE recovers below $0.25\\text{ m}$.",
        hint: "Leave the false edge injected and switch the Factor-Graph Robust Kernel from Naive L2 to Huber IRLS.",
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
        question: "An autonomous warehouse robot runs global pose-graph optimization and accidentally adds one false loop-closure edge between two lookalike aisles $8\\text{ m}$ apart. Why does naive $L_2$ Gauss-Newton collapse the entire map?",
        options: [
          "Because $L_2$ least squares makes the information matrix $H$ skew-symmetric and uninvertible.",
          "Because the gradient of $\\frac{1}{2}r^2$ grows linearly without bound as residual $r$ increases, letting one massive outlier overpower many small, consistent odometry edges.",
          "Because adding any off-diagonal edge disables the Joseph covariance update across the corridor.",
          "Because naive $L_2$ ignores the true loop-closure edge $(15 \\to 0)$ whenever another loop exists."
        ],
        correctIndex: 1,
        hint: "Compare how fast the restoring force $\\rho'(r)$ grows for $\\frac{1}{2}r^2$ versus a robust kernel when mismatch $r$ is huge.",
        explanation: "Under quadratic $L_2$ cost, a discordant residual $\\mathbf{e}$ exerts a pulling force proportional to $\\Omega\\mathbf{e}$ with no upper cap. A single $8\\text{ m}$ false shortcut therefore overwhelms dozens of accurate $0.05\\text{ m}$ odometry links unless a robust M-estimator such as Huber IRLS caps its weight $w(r) \\ll 1$."
      },
      takeaway: "Huber IRLS automatically down-weights discordant loop edges on every Gauss-Newton step, rescuing the map from perceptual aliasing.",
      whyExplanation:
        "Switching from quadratic $L_2$ error to Huber IRLS solved the exact outlier-leverage failure of global bundle adjustment. Because the conflicting $(4, 12)$ edge produced a huge residual against consistent odometry, reweighting drove $w_{\\text{false}}$ down toward zero so the valid hallway constraints regained control of the 48-variable solve.",
      formalization: {
        label: "Formalize: Huber M-Estimator IRLS Weights",
        formula: "w(r) = \\begin{cases} 1, & r \\le \\delta \\\\ \\frac{\\delta}{r}\\min\\!\\left(1, \\frac{2.5\\delta}{r}\\right), & r > \\delta \\end{cases}",
        note: "Iteratively reweighted least squares drives $w(r) \\ll 1$ on false alias edges while keeping unit weight on honest odometry and true loop closures.",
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
        "An embedded navigation computer runs an $SE(2)$ EKF at $200\\text{ Hz}$ in 32-bit floating point. Why do engineers implement the Joseph form $P^+ = (I - KH)P(I - KH)^\\top + KRK^\\top$ instead of the algebraically equivalent shortcut $P^+ = (I - KH)P$?",
      options: [
        "Because the Joseph form cuts the dimension of the landmark map in half automatically.",
        "Because subtracting nearly equal matrices in $(I - KH)P$ can lose symmetry or create negative variance eigenvalues from rounding noise, whereas summing two symmetric quadratic terms keeps $P^+ \\succ 0$.",
        "Because the Joseph form eliminates process noise $Q$ during dead reckoning.",
        "Because the Joseph form makes nonlinear range-and-bearing observations strictly linear."
      ],
      correctIndex: 1,
      hint: "Look at the two terms summed in the Joseph form and test whether $v^\\top P^+ v$ can ever become negative for nonzero $v$.",
      explanation:
        "In exact arithmetic both formulas agree, but finite-precision subtraction in $(I - KH)P$ can introduce asymmetry and negative eigenvalues ($\\lambda_{\\min}(P) < 0$). Summing two symmetric positive-semidefinite quadratic forms guarantees $P^+ \\succ 0$ on every update.",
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
        "While navigating a glass-walled lobby, an EKF receives a reflected range-and-bearing ping whose Normalized Innovation Squared is $\\gamma = \\nu^\\top S^{-1} \\nu = 42.0$, far above the 2D $95\\%$ bound $\\chi^2_{2,0.95} = 5.99$. What is the right action for the filter?",
      options: [
        "Trust the sensor twice as strongly and shrink covariance $P$ by half.",
        "Reverse wheel odometry backward until the residual falls below $5.99$.",
        "Reject the measurement before the Kalman update runs, advancing the pose via wheel prediction alone on that tick.",
        "Switch off the Joseph form so covariance eigenvalues can go negative."
      ],
      correctIndex: 2,
      hint: "Ask what happens to the pose belief if an outlier measurement is passed into $\\hat{x}^+ = \\hat{x}^- + K\\nu$.",
      explanation:
        "Scoring $\\gamma = 42.0 \\gg 5.99$ means the reading is virtually impossible under the filter's Gaussian inlier model. Skipping the update keeps the bogus multipath reflection from yanking the pose belief off the hallway.",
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
        "In our 16-pose corridor factor graph ($48$ total state variables), how does the $48\\times 48$ Hessian matrix $H = J^\\top \\Omega J$ change when the robot closes a true loop between pose 15 and pose 0?",
      options: [
        "Every zero entry inside the $48\\times 48$ matrix becomes densely populated.",
        "The blue tridiagonal odometry band disappears and only corner blocks remain.",
        "The matrix shrinks from $48\\times 48$ down to a single $3\\times 3$ covariance matrix.",
        "Only two sparse off-diagonal corner blocks linking pose 0 and pose 15 appear, while the vast majority of $H$ stays zero."
      ],
      correctIndex: 3,
      hint: "Remember that an off-diagonal block $(i, j)$ in $H$ is nonzero only when a factor directly connects pose $i$ and pose $j$.",
      explanation:
        "Sequential odometry links only consecutive poses $(k, k+1)$, creating a narrow tridiagonal band. Adding loop edge $(15 \\to 0)$ populates only the $(0, 15)$ and $(15, 0)$ blocks, preserving sparsity so $LDL^\\top$ solves the full graph fast.",
      presetPatch: { mode: "graph", enableNisGate: true, outlierSpikeM: 2.6, updateStride: 2, enableLoopClosure: true, enableFalseLoopEdge: false, useHuber: true, odomDriftRad: 0.05 },
      visibleLayers: ["graph", "spy"],
      canvasStage: "graph-loop",
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
    },
    {
      id: "lab45-q4",
      kicker: "Concept Check",
      title: "Why Factor Graphs Outperform Filtering on Loop Closure",
      question:
        "After walking 15 steps around a featureless corridor with steady wheel yaw drift, the robot finally sees its starting doorway again. Why does a factor graph heal the entire map more accurately than a standard EKF?",
      options: [
        "Because the factor graph retains all 16 poses as active variables and re-linearizes every odometry and loop constraint jointly, retroactively unbending earlier corners.",
        "Because the factor graph throws away all wheel odometry measurements once pose 15 is reached.",
        "Because an EKF cannot incorporate range-and-bearing measurements to landmarks.",
        "Because a factor graph requires zero linear algebra solves at loop closure."
      ],
      correctIndex: 0,
      hint: "Contrast marginalizing past poses into one current vector against optimizing the full trajectory vector $\\mathbf{x} \\in \\mathbb{R}^{48}$ together.",
      explanation:
        "An EKF marginalizes earlier poses out of its state vector and locks in past linearization points. Keeping all poses active in a factor graph allows Gauss-Newton to spread loop-closure corrections smoothly across every past corner.",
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
        "Two visually identical office corners (poses 4 and 12) generate a false loop-closure edge with a huge residual $r \\gg \\delta$ inside a 16-pose factor graph. How does Huber IRLS protect the corridor map?",
      options: [
        "It scales the false edge weight up by $r^2$ so corner 12 snaps onto corner 4 immediately.",
        "On each Gauss-Newton iteration it assigns a tiny weight $w(r) \\ll 1$ to the discordant edge while keeping weight $1$ on consistent odometry, neutralizing the false shortcut.",
        "It deletes all 16 poses except the anchored origin pose 0.",
        "It raises the chi-squared threshold from $5.99$ to infinity so every edge is accepted equally."
      ],
      correctIndex: 1,
      hint: "Evaluate the IRLS weight $w(r) = (\\delta / r)\\min(1, 2.5\\delta / r)$ when residual $r$ is much larger than cutoff $\\delta$.",
      explanation:
        "IRLS converts a robust M-estimator into weighted least squares where each factor's weight shrinks sharply once its residual exceeds $\\delta$. That limits the leverage of perceptual-aliasing outliers so the honest odometry chain and true loop closure dominate.",
      presetPatch: { mode: "graph", enableNisGate: true, outlierSpikeM: 2.6, updateStride: 2, enableLoopClosure: true, enableFalseLoopEdge: true, useHuber: true, odomDriftRad: 0.045 },
      visibleLayers: ["graph", "spy"],
      canvasStage: "graph-huber",
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
    }
  ],
  diveDeeper: [
    {
      id: "dd-intro-1-slam-problem",
      slideId: "intro-1-slam-problem",
      title: "SE(2) Pose Composition and Odometry Drift Accumulation",
      category: "theory",
      markdown:
        "In 2D planar robotics, each vehicle pose lives on the Lie group $SE(2)$, represented by a $3\\times 3$ homogeneous matrix combining rotation $R(\\theta) \\in SO(2)$ and translation $\\mathbf{t} = (x, y)^\\top$. Chaining noisy wheel increments $\\Delta\\mathbf{u}_k$ multiplies small heading errors $\\delta\\theta_k$ into transverse position errors that grow faster than linearly with path length because an early rotation error tilts the entire downstream corridor [@barfoot2017]. Crucially, the physical vehicle follows one smooth ground-truth path while only the onboard belief distribution drifts.",
      formula: "T_k = \\begin{bmatrix} R(\\theta_k) & \\mathbf{t}_k \\\\ \\mathbf{0}^\\top & 1 \\end{bmatrix} \\in SE(2), \\qquad T_{k+1} = T_k\\,\\Delta T_k",
      citations: ["barfoot2017"]
    },
    {
      id: "dd-intro-2-ekf-cycle",
      slideId: "intro-2-ekf-cycle",
      title: "Extended Kalman Filter Linearization and Gain Derivation",
      category: "theory",
      markdown:
        "The EKF extends the linear Kalman filter [@kalman1960filter] to nonlinear motion $f(x, u)$ and range-bearing sensors $h(x)$ by taking first-order Taylor expansions around the current mean to obtain Jacobians $F_k = \\partial f / \\partial x$ and $H_k = \\partial h / \\partial x$. The Kalman gain $K_k = P_{k|k-1} H_k^\\top (H_k P_{k|k-1} H_k^\\top + R_k)^{-1}$ minimizes the trace of the posterior covariance $P_{k|k}$, automatically weighting the measurement heavily when prior uncertainty $P$ is large relative to sensor noise $R$ [@barfoot2017].",
      formula: "K_k = P_{k|k-1} H_k^\\top S_k^{-1}, \\qquad S_k = H_k P_{k|k-1} H_k^\\top + R_k",
      citations: ["kalman1960filter", "barfoot2017"]
    },
    {
      id: "dd-intro-3-joseph",
      slideId: "intro-3-joseph",
      title: "Numerical Conditioning of the Joseph-Form Covariance Update",
      category: "systems",
      markdown:
        "Although $(I - KH)P$ equals $(I - KH)P(I - KH)^\\top + KRK^\\top$ in exact real arithmetic when $K$ is the exact Kalman gain, floating-point cancellation in $(I - KH)P$ is only first-order accurate in gain perturbations $\\delta K$ and can break symmetry or yield $\\lambda_{\\min}(P^+) < 0$. The Joseph update is valid for any gain $K$ (even slightly suboptimal or rounded ones) and expresses $P^+$ as a sum of two congruent symmetric positive-semidefinite matrices, preserving $P^+ \\succ 0$ reliably over millions of steps [@barfoot2017].",
      formula: "P^+ = (I - KH)P(I - KH)^\\top + K R K^\\top \\succ 0",
      citations: ["barfoot2017"]
    },
    {
      id: "dd-intro-4-nis-gate",
      slideId: "intro-4-nis-gate",
      title: "Mahalanobis Distance and Chi-Squared Consistency Testing",
      category: "theory",
      markdown:
        "If the filter is consistent and a measurement is an honest inlier, the $m$-dimensional innovation vector $\\boldsymbol{\\nu}_k = \\mathbf{z}_k - h(\\hat{\\mathbf{x}}_{k|k-1})$ is zero-mean Gaussian with covariance $S_k = H_k P_{k|k-1} H_k^\\top + R_k$. Whitening by $S_k^{-1/2}$ produces $m$ independent standard normals, so the quadratic form $\\gamma_k = \\boldsymbol{\\nu}_k^\\top S_k^{-1} \\boldsymbol{\\nu}_k$ follows a $\\chi^2_m$ distribution [@barfoot2017]. For 2D range-bearing pings ($m = 2$), $\\Pr(\\gamma \\le 5.991) = 0.95$, giving a scale-free statistical outlier gate.",
      formula: "\\gamma_k = \\boldsymbol{\\nu}_k^\\top S_k^{-1} \\boldsymbol{\\nu}_k \\sim \\chi^2_m, \\qquad \\chi^2_{2, 0.95} \\approx 5.991",
      citations: ["barfoot2017"]
    },
    {
      id: "dd-intro-5-factor-graph",
      slideId: "intro-5-factor-graph",
      title: "Maximum A Posteriori Estimation via Sparse Factor Graphs",
      category: "architecture",
      markdown:
        "A factor graph encodes the joint posterior over all $N$ poses $p(\\mathbf{x}_{0:N-1} \\mid \\mathbf{z}) \\propto \\prod_{(i,j)\\in\\mathcal{E}} \\exp(-\\tfrac{1}{2}\\|\\mathbf{e}_{ij}\\|^2_{\\Omega_{ij}})$ [@dellaert2017fg]. Taking the negative log converts inference into nonlinear least squares whose Gauss-Newton Hessian $H = J^\\top \\Omega J$ has a nonzero $3\\times 3$ block at $(i, j)$ if and only if an edge connects poses $i$ and $j$. Because each pose connects to only a handful of neighbors, sparse Cholesky or $LDL^\\top$ solves the system in near-linear time instead of dense $O(N^3)$.",
      formula: "\\mathbf{x}^* = \\arg\\min_{\\mathbf{x}} \\sum_{(i,j)\\in\\mathcal{E}} \\mathbf{e}_{ij}(\\mathbf{x}_i, \\mathbf{x}_j)^\\top \\Omega_{ij}\\, \\mathbf{e}_{ij}(\\mathbf{x}_i, \\mathbf{x}_j)",
      citations: ["dellaert2017fg"]
    },
    {
      id: "dd-intro-6-huber",
      slideId: "intro-6-huber",
      title: "Influence Functions and Robustness to Perceptual Aliasing",
      category: "theory",
      markdown:
        "An M-estimator replaces quadratic cost $\\tfrac{1}{2}r^2$ with a sub-quadratic loss $\\rho(r)$ whose derivative $\\psi(r) = \\rho'(r)$ is called its **influence function**. Under $L_2$, $\\psi(r) = r$ is unbounded, so a single perceptual-aliasing outlier can pull the entire pose graph arbitrarily far [@dellaert2017fg]. The Huber kernel caps influence beyond cutoff $\\delta$ (and redescending kernels such as Cauchy or Geman-McClure push influence toward zero), preventing conflicting loop edges from corrupting valid odometry.",
      formula: "\\psi_{L_2}(r) = r \\quad\\text{(unbounded)}, \\qquad |\\psi_{\\text{Huber}}(r)| \\le \\delta",
      citations: ["dellaert2017fg", "barfoot2017"]
    },
    {
      id: "dd-step-ekf-joseph-nis",
      slideId: "ekf-joseph-nis",
      title: "Eigenvalue Geometry of 2σ Uncertainty Ellipses",
      category: "systems",
      markdown:
        "The top-left $2\\times 2$ position block $P_{xy}$ of the $3\\times 3$ pose covariance defines the $2\\sigma$ confidence ellipse via its eigendecomposition $P_{xy} = V \\operatorname{diag}(\\lambda_1, \\lambda_2) V^\\top$. Semi-axis lengths equal $2\\sqrt{\\lambda_1}$ and $2\\sqrt{\\lambda_2}$ oriented along the eigenvectors in $V$. Watching $\\lambda_{\\min}(P)$ across steps verifies that Joseph-form updates contract uncertainty along observed range and bearing directions while keeping $P$ well-conditioned [@barfoot2017; @sola2017].",
      formula: "r_1 = 2\\sqrt{\\lambda_1(P_{xy})}, \\qquad r_2 = 2\\sqrt{\\lambda_2(P_{xy})}, \\qquad \\lambda_{\\min}(P) > 0",
      citations: ["barfoot2017", "sola2017"]
    },
    {
      id: "dd-bridge-ekf-to-nis",
      slideId: "bridge-ekf-to-nis",
      title: "Why Unmodeled Multipath Breaks Gaussian Filtering",
      category: "systems",
      markdown:
        "Kalman filters are minimum-variance linear estimators only when measurement errors follow zero-mean unimodal distributions with known covariance $R$. Specular multipath reflections off glass or metal walls produce heavy-tailed, positive-biased range errors that violate Gaussianity by tens of standard deviations. Without an outer gating layer or robust loss, the Kalman gain injects a macroscopic step jump into both pose mean and linearization point, degrading subsequent Jacobian accuracy [@barfoot2017].",
      formula: "\\mathbf{z}_k = h(\\mathbf{x}_k) + \\mathbf{v}_k + \\mathbf{o}_k, \\qquad \\|\\mathbf{o}_k\\| \\gg \\sqrt{\\operatorname{tr}(R_k)}",
      citations: ["barfoot2017"]
    },
    {
      id: "dd-step-ekf-nis-gate",
      slideId: "ekf-nis-gate",
      title: "False-Rejection Tradeoffs in Chi-Squared Gating",
      category: "theory",
      markdown:
        "Choosing the chi-squared confidence level $\\alpha$ balances two opposite risks. Setting a very tight threshold (for instance $90\\%$, $\\chi^2_{2,0.90} = 4.61$) catches subtle glitches early but rejects $10\\%$ of honest landmark pings, slowing convergence. Setting $95\\%$ ($5.99$) or $99\\%$ ($9.21$) keeps almost all clean measurements while still blocking gross multipath spikes. If the filter's own covariance $P$ becomes overconfident (too small), honest pings can be mistakenly gated out, a failure known as filter divergence [@barfoot2017].",
      formula: "\\Pr\\!\\left(\\boldsymbol{\\nu}^\\top S^{-1} \\boldsymbol{\\nu} > \\chi^2_{2, 1-\\alpha}\\right) = \\alpha",
      citations: ["barfoot2017"]
    },
    {
      id: "dd-bridge-ekf-to-graph",
      slideId: "bridge-ekf-to-graph",
      title: "Marginalization Fill-In vs Sparse Smoothing",
      category: "architecture",
      markdown:
        "Eliminating past poses via EKF marginalization computes a Schur complement that connects every remaining landmark to every other landmark observed from those eliminated poses, turning the covariance matrix dense ($O(M^2)$ memory and update cost for $M$ landmarks). Full smoothing in a factor graph avoids premature marginalization, preserving the sparse block structure of $H = J^\\top \\Omega J$ and allowing re-linearization around improved pose estimates after loop closure [@dellaert2017fg; @forster2017imu].",
      formula: "H_{\\text{marg}} = H_{bb} - H_{ba} H_{aa}^{-1} H_{ab} \\quad\\text{(dense Schur complement)}",
      citations: ["dellaert2017fg", "forster2017imu"]
    },
    {
      id: "dd-step-factor-graph-gn",
      slideId: "factor-graph-gn",
      title: "SE(2) Factor-Graph Gauss-Newton & Sparse LDLᵀ Factorization",
      category: "architecture",
      markdown:
        "Each relative pose constraint $(i \\to j)$ defines a manifold residual $\\mathbf{e}_{ij} = (T_i^{-1} T_j) \\ominus \\mathbf{z}_{ij}$ with $3\\times 3$ analytical Jacobians $A_{ij} = \\partial \\mathbf{e}_{ij}/\\partial \\delta\\mathbf{x}_i$ and $B_{ij} = \\partial \\mathbf{e}_{ij}/\\partial \\delta\\mathbf{x}_j$. Assembling $A_{ij}^\\top \\Omega_{ij} A_{ij}$, $A_{ij}^\\top \\Omega_{ij} B_{ij}$, and $B_{ij}^\\top \\Omega_{ij} B_{ij}$ forms the $48\\times 48$ Hessian, damped with Levenberg-Marquardt $\\lambda I$ and solved via exact sparse $LDL^\\top$ before manifold retraction $\\mathbf{x} \\leftarrow \\mathbf{x} \\oplus \\delta\\mathbf{x}$ [@dellaert2017fg; @forster2017imu].",
      formula: "(J^\\top W \\Omega J + \\lambda I)\\,\\delta\\mathbf{x} = -J^\\top W \\Omega \\mathbf{e}, \\qquad \\mathbf{x} \\leftarrow \\mathbf{x} \\oplus \\delta\\mathbf{x}",
      citations: ["dellaert2017fg", "forster2017imu"]
    },
    {
      id: "dd-bridge-loop-to-huber",
      slideId: "bridge-loop-to-huber",
      title: "Local Minima and Switchable Constraints in SLAM Back-Ends",
      category: "systems",
      markdown:
        "While Huber IRLS smoothly suppresses isolated false loop edges once the odometry chain provides a reasonable initial guess, extreme perceptual aliasing (such as multiple clustered false edges) can trap non-convex robust losses in bad local minima. Production SLAM back-ends combine IRLS with graduated non-convexity (GNC), pairwise consistency maximization (PCM), or switchable constraints that explicitly optimize a continuous confidence variable per loop edge [@dellaert2017fg].",
      formula: "\\min_{\\mathbf{x}, \\mathbf{s}} \\sum_{(i,j)\\in\\mathcal{L}} s_{ij}^2 \\|\\mathbf{e}_{ij}(\\mathbf{x})\\|^2_{\\Omega_{ij}} + \\gamma (1 - s_{ij})^2",
      citations: ["dellaert2017fg"]
    },
    {
      id: "dd-step-perceptual-aliasing",
      slideId: "perceptual-aliasing",
      title: "Iteratively Reweighted Least Squares (Huber M-Estimator)",
      category: "systems",
      markdown:
        "Replacing quadratic cost $\\tfrac{1}{2} r^2$ with a robust kernel $\\rho(r)$ transforms the first-order optimality condition $\\sum_k \\rho'(r_k) \\nabla r_k = 0$ into weighted normal equations with diagonal factor weight $w_k = \\rho'(r_k)/r_k$ recomputed from the current residual $r_k$ on every Gauss-Newton iteration [@dellaert2017fg; @barfoot2017]. Honest odometry edges satisfy $r_k \\le \\delta$ and keep $w_k = 1$, while discordant false loop closures automatically drop to $w_k \\ll 1$, preserving low global ATE.",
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
