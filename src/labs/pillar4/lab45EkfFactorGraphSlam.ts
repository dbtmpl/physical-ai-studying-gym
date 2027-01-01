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
      id: "intro-0-overview",
      kicker: "Big Picture",
      title: "Overview: EKF & Factor-Graph SLAM",
      body: "Walk through a dark hallway counting your own paces and turns. Even tiny slips soon bend your mental map until doorways no longer line up. In this lab, you will explore **SLAM** (Simultaneous Localization and Mapping): how mobile robots estimate their pose while building a consistent hallway map, how statistical gates block corrupted sensor pings, and how global factor graphs heal entire drifted corridors.",
      callout: "Joseph-form SE(2) EKF with χ² NIS outlier gating vs 16-pose (48×48) sparse LDLᵀ Gauss-Newton with Huber IRLS.",
      camera: { scale: 1.01 }
    },
    {
      id: "intro-1-slam-problem",
      kicker: "State Estimation & SLAM",
      title: "How Robots Map Buildings Without Losing Track of Reality",
      body: "On screen right now, dashed gray traces the robot's true physical hallway path, while dashed orange shows raw wheel odometry curving away as small heading slips compound. Solid green tracks the onboard estimator's pose belief, wrapped in shaded green $2\\sigma$ uncertainty ellipses marking its 95 percent confidence zone. Blue diamonds mark known landmarks sending range-and-bearing pings.\n\nMathematically, the robot tracks a 2D rigid pose $T_k \\in SE(2)$ with position $(x, y)$ in meters and heading $\\theta$ in radians, advancing via $T_{k+1} = T_k\\,\\Delta T_k$. Notice that the physical robot never teleports: only its internal belief separates from reality when wheel increments $\\Delta T_k$ drift uncorrected. Next, we zoom into the predict-and-update cycle that keeps the green belief anchored.",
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
      body: "Slide 1 showed raw wheel odometry bending away from the hallway during blind motion. To fuse noisy wheel counts with intermittent landmark pings, engineers use an **Extended Kalman Filter** (EKF). It tracks both a pose estimate and a $3\\times 3$ **covariance matrix** $P$ measuring uncertainty in $(x, y, \\theta)$.\n\nThe filter alternates two beats. During **prediction**, wheel commands push the pose forward through local motion Jacobian $F$ and add **process noise** $Q$ via $P_{k|k-1} = F P F^\\top + Q$. That step swells the green $2\\sigma$ ellipses whenever no landmark is visible.\n\nDuring the **update** beat, a blue diamond landmark sends a range-and-bearing ping, creating an **innovation** $\\nu$ (actual minus predicted reading). Combining measurement Jacobian $H$ with sensor noise $R$ yields the **Kalman gain** $K = P H^\\top (H P H^\\top + R)^{-1}$. Gut-check the limits: when sensor noise $R$ is tiny, $K$ trusts the landmark strongly and snaps the ellipse tight; when $R$ is huge, $K \\to 0$ and the filter sticks with its wheel prediction. Next, we uncover a subtle numerical bug hidden inside covariance updates.",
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
      body: "Slide 2 showed landmark pings shrinking uncertainty matrix $P$ at every update. To represent real physical uncertainty, $P$ must stay symmetric and **positive-definite** ($P \\succ 0$), meaning its smallest eigenvalue stays strictly positive ($\\lambda_{\\min}(P) > 0$). A negative eigenvalue is never real physics; it is a floating-point arithmetic artifact that crashes square roots and uncertainty ellipses.\n\nTry the short textbook formula first: $P^+ = (I - KH)P$. Whenever a sharp sensor shrinks uncertainty fast, that formula subtracts two nearly equal matrices. Over thousands of rapid navigation ticks, tiny rounding errors accumulate until $P^+$ loses symmetry or flips $\\lambda_{\\min}(P) < 0$.\n\nReal flight and ground estimators close this bug permanently with the **Joseph form**: $P^+ = (I - KH)P(I - KH)^\\top + KRK^\\top$. Because it adds two symmetric squared terms instead of subtracting, $P^+$ stays strictly positive-definite on every single step. Next, we see what happens when a real physical reflection sends a bogus ping into this filter.",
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
      body: "Slide 3 protected the EKF from floating-point bugs. Real hallways also create physical hardware glitches called **multipath reflections**, where a laser or radio beam bounces off glass or metal and adds meters of fake range error. One unguarded $+2.8\\text{ m}$ spike at step 20 can yank the green belief path straight through a wall.\n\nWhy not simply reject any ping with raw error above `1 m`? Context matters! A `1 m` surprise is shocking when your uncertainty ellipse is `0.1 m` wide, yet completely ordinary after long blind motion when your uncertainty spans `2 m`.\n\nTo judge surprise in units of expected uncertainty, estimators compute **Normalized Innovation Squared** (NIS), the squared **Mahalanobis distance** $\\gamma = \\nu^\\top S^{-1} \\nu$, where $S = HPH^\\top + R$ is the predicted innovation covariance. Under honest 2D Gaussian noise, $\\gamma$ stays below the 95 percent chi-squared ceiling $\\chi^2_{2, 0.95} = 5.99$. Any ping scoring above `5.99` is flagged in red and skipped before it can poison the pose. Next, we ask what even a clean EKF cannot fix when a robot loops back to its starting door.",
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
      body: "Slides 1 through 4 kept a sequential EKF accurate at the robot's current step. Because an EKF compresses past poses into one current vector (**marginalization**), recognizing the starting doorway after a long drifted loop cannot unbend earlier corners it already folded away. Modern SLAM instead builds a **factor graph** keeping all 16 poses active at once ($16 \\times 3 = 48$ variables in $x, y, \\theta$), linked like springs by relative motion constraints.\n\nLook at both panels on screen now. On the left, recognizing pose 15 back at pose 0 adds a green **loop closure** arrow. That single constraint pulls the drifted orange chain smoothly onto the dashed gray hallway, slashing **Loop Gap** and **ATE** (Average Trajectory Error in meters).\n\nOn the right, the $48\\times 48$ **Hessian spy plot** shows couplings inside $H = J^\\top \\Omega J$. Sequential odometry forms a narrow blue tridiagonal band, and loop closure adds just two green corner blocks. Because almost every entry stays zero, sparse $LDL^\\top$ solves all 16 poses in milliseconds. Next, we see what breaks when two lookalike corners trigger a false loop.",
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
      body: "Slide 5 showed one true loop closure healing an entire drifted hallway map. That global power brings a sharp danger in repetitive offices or warehouses where two different corners look identical. Linking distinct corners 4 and 12 by mistake is called **perceptual aliasing**, drawn as the red dashed shortcut across the corridor.\n\nTry naive quadratic $L_2$ **least squares** (cost $\\frac{1}{2}r^2$ for edge mismatch $r$). Its pulling force grows linearly without limit as error grows, so one impossible red shortcut overpowers a dozen honest odometry links and folds the map into a pretzel.\n\nTo survive false matches, SLAM back-ends switch to a **robust M-estimator** solved via **Iteratively Reweighted Least Squares** (IRLS). On each Gauss-Newton step, a **Huber kernel** inspects every edge's mismatch $r$: small inlier errors ($r \\le \\delta$) keep full weight $w = 1$, while huge conflicting errors ($r \\gg \\delta$) drop to tiny weight $w(r) \\ll 1$, silencing the red alias edge so the true hallway survives. Now you will test both the EKF and the factor graph hands-on.",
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
      body: "Slides 2 and 3 introduced the predict-and-update cycle alongside the symmetric Joseph covariance update. Right now, the clean corridor run starts early at step $k = 8$ with zero sensor glitches: shaded green $2\\sigma$ ellipses breathe wider during blind wheel segments and contract whenever a blue dashed measurement ray connects to a landmark.\n\nA student inspects the sharp contractions on each landmark ping and conjectures that repeating dozens of updates along the corridor will eventually erode the smallest covariance eigenvalue $\\lambda_{\\min}(P)$ to zero or push it negative. Test that conjecture by following the EKF belief deep into the final leg of the trajectory and checking whether $\\lambda_{\\min}(P)$ stays strictly positive across every update cycle.",
      tryPrompt: "Test the eigenvalue-erosion conjecture by carrying the EKF belief into the final leg of the corridor and verifying whether $\\lambda_{\\min}(P)$ stays strictly positive.",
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
        prompt: "Carry the EKF belief deep into the final corridor leg while verifying strictly positive-definite covariance ($\\lambda_{\\min}(P) > 0$).",
        hint: "As the robot moves through dozens of predict-update cycles into the final leg of the loop, how do $(I - KH)P(I - KH)^\\top$ and $KRK^\\top$ prevent $\\lambda_{\\min}(P)$ from crossing zero?",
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
        "You just refuted the erosion conjecture across 36+ sequential filtering steps. Between landmarks, wheel process noise inflates $P$ via $FPF^\\top + Q$; at each ping, the Joseph form sums two symmetric positive-semidefinite quadratic forms, $(I-KH)P(I-KH)^\\top + KRK^\\top$, guaranteeing $\\lambda_{\\min}(P) > 0$ even under floating-point rounding. The practical tradeoff is roughly double the matrix multiplications compared to $(I-KH)P$, a small price for guaranteed numerical stability.",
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
          body: "Step 1 confirmed that a Joseph-form EKF stays smooth and positive-definite when every landmark reading obeys Gaussian noise. Real indoor hallways violate that model whenever a laser or radio beam reflects off glass or metal, injecting a physical $+2.8\\text{ m}$ **multipath glitch** right at step 20. Look at the live path on screen: with gating off, the filter absorbs that bogus range reading and drags the green pose belief straight off the corridor.\n\nEach ping carries a **Normalized Innovation Squared** (NIS) score $\\gamma = \\nu^\\top S^{-1} \\nu$, where $\\nu$ is the 2D range-and-bearing residual and $S = HPH^\\top + R$ is the predicted innovation covariance. For honest 2D Gaussian measurements, $\\gamma$ stays below the 95 percent chi-squared ceiling $\\chi^2_{2, 0.95} = 5.99$, whereas the reflected ping at step 20 rockets far past that ceiling. Next, you will test whether the estimator can defend itself without altering the physical sensor reflection.",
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
      body: "On screen right now, a physical $+2.8\\text{ m}$ multipath reflection strikes at step 20, dragging the green belief off the corridor and pushing overall position RMSE well above $0.20\\text{ m}$. Because the filter currently trusts every incoming ping equally, that single bad ray poisons the pose mean and linearization point.\n\nAn intern examines the corrupted trajectory and argues that once a $+2.8\\text{ m}$ hardware reflection hits the sensor, the only way to recover position RMSE below $0.20\\text{ m}$ is to eliminate the physical reflection itself. Keeping the step-20 multipath spike present, test whether the estimator can block the impossible reading on its own and restore trajectory accuracy below $0.20\\text{ m}$ RMSE.",
      tryPrompt: "Keeping the step-20 multipath spike active, falsify the intern's claim by blocking the corrupted ping and recovering position RMSE below $0.20\\text{ m}$.",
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
        prompt: "Defend the EKF against the step-20 multipath glitch so at least one outlier ping is gated out and overall position RMSE recovers below $0.20\\text{ m}$.",
        hint: "When the step-20 innovation scores $\\gamma = \\nu^\\top S^{-1} \\nu \\gg 5.99$, how can the filter prevent that single corrupted ping from entering $\\hat{x}^+ = \\hat{x}^- + K\\nu$?",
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
          "Scaling $\\nu$ by $S^{-1}$ measures surprise relative to current pose and sensor uncertainty, blocking outliers when confident while still accepting valid corrections after long blind drift.",
          "Multiplying by $S^{-1}$ converts nonlinear range-bearing residuals into an exact linear measurement model with zero Jacobian error.",
          "A raw $1.0\\text{ m}$ threshold would accept every multipath reflection because range noise $R$ is always larger than $1.0\\text{ m}$.",
          "Weighting by $S^{-1}$ shrinks the Kalman gain $K$ to zero whenever the robot turns corners in $SE(2)$."
        ],
        correctIndex: 0,
        hint: "Does a $1.5\\text{ m}$ discrepancy mean the same thing when your pose uncertainty ellipse is $0.1\\text{ m}$ wide versus $2.5\\text{ m}$ wide?",
        explanation: "Innovation covariance $S = HPH^\\top + R$ scales the residual by total expected spread. A $1.5\\text{ m}$ residual triggers $\\gamma > 5.99$ when the robot is confident, yet passes safely after long blind motion when $P$ is large so the filter can recover instead of permanently locking out valid landmarks."
      },
      takeaway: "Normalized Innovation Squared gating rejects corrupted pings exceeding the 95 percent chi-squared bound before they can poison the state.",
      whyExplanation:
        "You just refuted the intern's claim using statistical validation gating. Because the reflected ping's Mahalanobis score $\\gamma = \\nu^\\top S^{-1} \\nu$ shot far beyond $\\chi^2_{2,0.95} = 5.99$, gating skipped the step-20 Kalman update so wheel prediction bridged that tick cleanly until honest landmarks resumed. The tradeoff is balancing false rejections against missed outliers: too tight a gate discards valid pings, and an overconfident covariance $P$ can cause the filter to reject reality altogether.",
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
          body: "Steps 1 and 2 showed how an EKF tracks the robot's current pose sequentially while blocking bad pings. Because an EKF marginalizes past poses into one compact current vector, recognizing your starting doorway at the end of a long loop cannot retroactively unbend the earlier corners you already walked past. We now switch to a **16-pose factor graph**, which keeps all 16 corridor poses active simultaneously ($16 \\times 3 = 48$ variables).\n\nEvery odometry constraint acts like a spring linking consecutive poses, assembling local Jacobians $J$ and inverse-covariance stiffness weights $\\Omega$ into the $48\\times 48$ **information matrix** (Hessian) $H = J^\\top \\Omega J$ drawn on the right spy plot. Right now, with the loop open, only neighbor blocks along the blue diagonal are nonzero, so wheel yaw drift leaves a wide gap between pose 15 and pose 0. Next, you will test whether global optimization can heal that entire corridor without turning the Hessian dense.",
          callout: "An open corridor produces a purely tridiagonal Hessian; adding a loop closure inserts green $(0, 15)$ corner blocks.",
          presetPatch: { mode: "graph", enableNisGate: true, outlierSpikeM: 2.6, updateStride: 2, enableLoopClosure: false, enableFalseLoopEdge: false, useHuber: true, odomDriftRad: 0.05 },
          visibleLayers: ["graph", "spy"],
          focusHandles: [],
          hudIndices: [1, 2],
          autoPlay: false,
          camera: { scale: 1.0, nx: 0.50, ny: 0.50 }
        }
      ],
      body: "On screen now, the robot has walked all 16 steps around the rectangular corridor using wheel odometry alone, accumulating angular drift at every turn. The estimated chain sits directly atop the drifted orange odometry path with a wide **Loop Gap**, and the $48\\times 48$ Hessian spy plot on the right remains strictly tridiagonal.\n\nA colleague inspects the drifted loop and argues that repairing all 16 past corners without reducing physical wheel yaw drift would require dense all-pairs constraints that fill the entire $48\\times 48$ Hessian. Keeping wheel yaw drift present, test whether global factor-graph optimization can pull **Loop Gap** below $0.08\\text{ m}$ and observe how many new blocks actually appear in the spy plot.",
      tryPrompt: "Keeping wheel yaw drift active, falsify the colleague's dense-matrix claim by shrinking Loop Gap below $0.08\\text{ m}$ and checking the sparsity of $H$.",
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
        prompt: "Close the drifted 16-pose corridor via global factor-graph optimization so Loop Gap shrinks below $0.08\\text{ m}$.",
        hint: "Which two corridor poses physically revisit the same doorway, and what single relative constraint couples them inside $H = J^\\top \\Omega J$ without filling the matrix interior?",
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
        "You just refuted the dense-matrix claim. Recognizing the starting doorway adds only a single relative constraint $(15 \\to 0)$, which populates just two off-diagonal $3\\times 3$ blocks at $(0, 15)$ and $(15, 0)$ while leaving the interior of $H = J^\\top \\Omega J$ zero. Sparse $LDL^\\top$ factorization then distributes the accumulated yaw slip evenly backward across all 16 poses in milliseconds; the tradeoff vs. an EKF is that state size grows with trajectory length unless older keyframes are marginalized or sparsified.",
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
          body: "Step 3 showed how a single true loop closure heals an entire drifted building map. That global leverage creates a sharp vulnerability when two distinct corners look identical to a camera or lidar: linking corner 4 to corner 12 by mistake is **perceptual aliasing**, drawn as the red dashed shortcut across the hallway and the red $(4, 12)$ blocks in the spy plot.\n\nRight now, the solver minimizes naive quadratic $L_2$ **error** ($\\frac{1}{2}r^2$). Because the derivative $\\psi(r) = r$ grows linearly without bound as mismatch $r$ increases, one impossible red shortcut pulls harder than a dozen honest odometry links combined, folding the map into a pretzel. **Iteratively Reweighted Least Squares** (IRLS) replaces fixed quadratic leverage with residual-dependent edge weights $w(r)$ updated on every Gauss-Newton step. Next, you will test whether changing the loss kernel alone can rescue the corrupted map.",
          callout: "Naive $L_2$ lets one false $(4, 12)$ loop edge distort the entire map; robust weighting neutralizes discordant residuals automatically.",
          presetPatch: { mode: "graph", enableNisGate: true, outlierSpikeM: 2.6, updateStride: 2, enableLoopClosure: true, enableFalseLoopEdge: true, useHuber: false, odomDriftRad: 0.045 },
          visibleLayers: ["graph", "spy"],
          focusHandles: [],
          hudIndices: [1, 4],
          autoPlay: false,
          camera: { scale: 1.0, nx: 0.50, ny: 0.50 }
        }
      ],
      body: "Look at the distorted red trajectory on screen right now. Both the true loop closure $(15 \\to 0)$ and the bogus perceptual-aliasing edge $(4 \\to 12)$ sit inside the graph, and quadratic $L_2$ assigns full weight $w = 1.0$ to that impossible shortcut, pushing Average Trajectory Error (ATE) far above $0.25\\text{ m}$.\n\nAn engineer insists that once a false $(4 \\to 12)$ match enters a global pose graph, the only remedy is deleting that edge manually up front because Gauss-Newton cannot distinguish an outlier edge from honest odometry. Keeping the false edge present inside the graph, test whether the solver's optimization objective alone can drive the false edge weight below $0.20$ and recover global ATE below $0.25\\text{ m}$.",
      tryPrompt: "Keep the false perceptual-aliasing edge in the graph and falsify the engineer's claim by driving its effective weight below $0.20$ and recovering ATE below $0.25\\text{ m}$.",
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
        prompt: "Neutralize the active false $(4 \\to 12)$ alias edge through the back-end objective so its effective weight drops below $0.20$ and trajectory ATE recovers below $0.25\\text{ m}$.",
        hint: "Under quadratic $L_2$ cost $\\frac{1}{2}r^2$, every edge keeps unit weight $w = 1$ no matter how large its residual $r$ is; what robust kernel recomputes $w(r) \\ll 1$ automatically when $r \\gg \\delta$?",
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
          "The $L_2$ normal matrix $H = J^\\top \\Omega J$ becomes singular whenever an off-diagonal block connects non-adjacent poses.",
          "The gradient of $\\frac{1}{2}r^2$ grows linearly without bound as residual $r$ increases, letting one massive outlier overpower many small, consistent odometry edges.",
          "Naive $L_2$ requires dense $O(N^3)$ matrix inversion, which amplifies floating-point rounding until poses diverge.",
          "Adding a second loop edge causes $L_2$ Gauss-Newton to drop the true $(15 \\to 0)$ loop closure from the Hessian."
        ],
        correctIndex: 1,
        hint: "How fast does the restoring force $\\psi(r) = \\rho'(r)$ grow for $\\frac{1}{2}r^2$ versus a bounded M-estimator when residual $r$ reaches $8\\text{ m}$?",
        explanation: "Under quadratic $L_2$ cost, a discordant residual $\\mathbf{e}$ exerts a pulling force proportional to $\\Omega\\mathbf{e}$ with no upper cap. A single $8\\text{ m}$ false shortcut therefore overwhelms dozens of accurate $0.05\\text{ m}$ odometry links unless a robust M-estimator such as Huber IRLS caps its weight $w(r) \\ll 1$."
      },
      takeaway: "Huber IRLS automatically down-weights discordant loop edges on every Gauss-Newton step, rescuing the map from perceptual aliasing.",
      whyExplanation:
        "You just refuted the manual-deletion claim using robust M-estimation. Because the bogus $(4 \\to 12)$ shortcut conflicted sharply with the consistent odometry chain and true $(15 \\to 0)$ loop, Huber IRLS recomputed $w_{\\text{false}} \\ll 1$ on every Gauss-Newton step while keeping $w = 1$ on inlier edges, restoring ATE below $0.25\\text{ m}$. The engineering tradeoff is that non-convex robust losses can still hit bad local minima if many clustered false edges outvote odometry, motivating graduated non-convexity or pairwise consistency checks.",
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
      title: "Flaw in Naive EKF Covariance Subtraction",
      question:
        "A firmware engineer notices that $(I - KH)P$ equals $(I - KH)P(I - KH)^\\top + KRK^\\top$ in exact algebra and replaces the Joseph update with $(I - KH)P$ in a $200\\text{ Hz}$ float32 $SE(2)$ EKF to save CPU cycles. What is the flaw in their reasoning?",
      options: [
        "The short form $(I - KH)P$ ignores process noise $Q$ during dead-reckoning prediction steps.",
        "Subtracting nearly equal matrices in finite precision breaks symmetry and can yield negative eigenvalues ($\\lambda_{\\min}(P^+) < 0$), whereas summing two symmetric quadratic forms in the Joseph update preserves $P^+ \\succ 0$.",
        "The short form $(I - KH)P$ can only be evaluated when the measurement Jacobian $H$ is square and invertible.",
        "The Joseph update changes the true posterior mean $\\hat{x}^+$ even in exact arithmetic."
      ],
      correctIndex: 1,
      hint: "In finite-precision float32 arithmetic, why can subtracting $KHP$ from $P$ violate $v^\\top P^+ v > 0$ even though both formulas match symbolically at exact $K^*$?",
      explanation:
        "In exact arithmetic with the exact optimal gain $K^*$, both formulas agree. Under finite-precision rounding or slight gain perturbation $\\delta K$, $(I - KH)P$ suffers first-order cancellation errors that lose symmetry and produce negative variance eigenvalues, whereas the Joseph form sums two symmetric PSD quadratic forms and stays second-order insensitive to $\\delta K$.",
      presetPatch: { mode: "ekf", enableNisGate: true, outlierSpikeM: 0.0, updateStride: 2, enableLoopClosure: true, enableFalseLoopEdge: false, useHuber: true, odomDriftRad: 0.045 },
      visibleLayers: ["ekf"],
      canvasStage: "ekf-cov",
      camera: { scale: 1.12, nx: 0.5, ny: 0.46 }
    },
    {
      id: "lab45-q2",
      kicker: "Concept Check",
      title: "How Innovation Covariance S Governs NIS Gating",
      question:
        "Early in a corridor run when pose uncertainty $P$ is tiny, a $1.4\\text{ m}$ raw range discrepancy triggers $\\gamma = \\nu^\\top S^{-1} \\nu = 38 > 5.99$ and is rejected. Later, after 30 blind dead-reckoning steps when $P$ has grown large, an honest landmark ping also arrives with a $1.4\\text{ m}$ raw range discrepancy. How does $\\gamma$ behave in the second case?",
      options: [
        "It stays fixed at $\\gamma = 38$ because the raw meter innovation $\\nu$ is identical in both cases.",
        "It grows even larger than $38$ because $S = HPH^\\top + R$ multiplies $\\gamma$ linearly.",
        "It drops sharply (potentially below $5.99$) because larger prior covariance $P$ inflates $S = HPH^\\top + R$ and shrinks $S^{-1}$, letting the filter accept the valid recovery ping.",
        "It turns negative because $S^{-1}$ loses positive-definiteness during blind dead reckoning."
      ],
      correctIndex: 2,
      hint: "When prior pose uncertainty $P$ grows large after blind motion, how does $S = HPH^\\top + R$ change and what does $S^{-1}$ do to $\\gamma = \\nu^\\top S^{-1} \\nu$?",
      explanation:
        "Because $S = HPH^\\top + R$ sits inverted inside $\\gamma = \\nu^\\top S^{-1} \\nu$, larger pose uncertainty $P$ increases the denominator of surprise. A $1.4\\text{ m}$ error is statistically impossible when $P$ is $0.1\\text{ m}$ wide, yet fully consistent with a drifted $2\\text{ m}$ ellipse, allowing the EKF to recover after long blind stretches.",
      presetPatch: { mode: "ekf", enableNisGate: true, outlierSpikeM: 2.8, updateStride: 2, enableLoopClosure: true, enableFalseLoopEdge: false, useHuber: true, odomDriftRad: 0.045 },
      visibleLayers: ["ekf"],
      canvasStage: "ekf-nis",
      camera: { scale: 1.12, nx: 0.5, ny: 0.46 }
    },
    {
      id: "lab45-q3",
      kicker: "Concept Check",
      title: "Sparsity Scaling of N-Pose Factor-Graph Hessians",
      question:
        "Suppose a mobile robot maps a warehouse using a $1{,}000$-pose $SE(2)$ factor graph ($3{,}000$ scalar variables) with sequential odometry edges plus $3$ true loop-closure edges. How does the block sparsity of $H = J^\\top \\Omega J$ behave?",
      options: [
        "All $1{,}000 \\times 1{,}000$ blocks become dense as soon as the first loop closure connects pose 999 to pose 0.",
        "The tridiagonal odometry band disappears and only the $3$ loop-closure blocks remain nonzero.",
        "The Hessian shrinks to a single $3\\times 3$ matrix because loop closure marginalizes out all interior poses.",
        "Only the tridiagonal odometry band plus $3$ symmetric off-diagonal loop block pairs are nonzero, keeping $H$ overwhelmingly sparse for fast $LDL^\\top$ solves."
      ],
      correctIndex: 3,
      hint: "Under $H = J^\\top \\Omega J$, when is an off-diagonal $3\\times 3$ block $H_{ij}$ nonzero between pose $i$ and pose $j$?",
      explanation:
        "An off-diagonal block $H_{ij}$ is nonzero if and only if a factor directly links poses $i$ and $j$. Sequential odometry creates a narrow tridiagonal band ($O(N)$ blocks), and $3$ loop closures add only $3$ symmetric off-diagonal block pairs, preserving extreme sparsity for near-linear sparse $LDL^\\top$ factorization.",
      presetPatch: { mode: "graph", enableNisGate: true, outlierSpikeM: 2.6, updateStride: 2, enableLoopClosure: true, enableFalseLoopEdge: false, useHuber: true, odomDriftRad: 0.05 },
      visibleLayers: ["graph", "spy"],
      canvasStage: "graph-loop",
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
    },
    {
      id: "lab45-q4",
      kicker: "Concept Check",
      title: "Why More EKF Updates Cannot Replace Factor-Graph Smoothing",
      question:
        "After drifting around a 15-corner corridor with wheel yaw slip, a robot finally recognizes its starting doorway. A developer claims an EKF can match full factor-graph trajectory accuracy simply by iterating the EKF measurement update ten times on the current $3\\times 3$ pose state. What is the flaw in their claim?",
      options: [
        "An EKF has already marginalized past poses out of its state and locked in earlier linearization points, whereas a factor graph retains all 16 poses and re-linearizes every constraint jointly to unbend earlier corners.",
        "Iterating an EKF update ten times violates the Joseph form and guarantees negative eigenvalues.",
        "An EKF cannot incorporate range-and-bearing measurements to the starting doorway.",
        "A factor graph ignores all wheel odometry edges whenever a loop closure is added."
      ],
      correctIndex: 0,
      hint: "Does iterating on the current $3\\times 3$ state vector ever revisit the pose variables or Jacobians of corners 1 through 14 that were already marginalized away?",
      explanation:
        "Iterating the current EKF update (an Iterated EKF) only re-linearizes the current measurement at step 15; earlier poses and their motion Jacobians were permanently compressed away by marginalization. Keeping all 16 poses active in a factor graph lets Gauss-Newton re-linearize every past edge and distribute loop error smoothly around the entire loop.",
      presetPatch: { mode: "graph", enableNisGate: true, outlierSpikeM: 2.6, updateStride: 2, enableLoopClosure: true, enableFalseLoopEdge: false, useHuber: true, odomDriftRad: 0.05 },
      visibleLayers: ["graph", "spy"],
      canvasStage: "graph-loop",
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
    },
    {
      id: "lab45-q5",
      kicker: "Concept Check",
      title: "Scaling of Outlier Leverage: L2 vs Redescending Huber IRLS",
      question:
        "Suppose a false perceptual-aliasing edge's residual $r$ triples from $r = 3\\delta$ to $r = 9\\delta$ (well beyond cutoff $\\delta$). Using our IRLS weight $w(r) = (\\delta / r)\\min(1, 2.5\\delta / r)$, how does its effective pulling force $\\psi(r) = w(r)\\,r$ compare between naive $L_2$ ($w = 1$) and this robust IRLS kernel?",
      options: [
        "Both $L_2$ and Huber IRLS triple their pulling force by $3\\times$, because $\\psi(r)$ is always proportional to $r$.",
        "Naive $L_2$ triples its pulling force ($3\\delta \\to 9\\delta$), whereas this IRLS kernel actually drops its pulling force by $3\\times$ (from $2.5\\delta^2/(3\\delta) = \\frac{5}{6}\\delta$ down to $\\frac{5}{18}\\delta$), redescending to silence the outlier.",
        "Naive $L_2$ caps its pulling force at $\\delta$, while IRLS squares the force to $81\\delta^2$.",
        "Both kernels set $\\psi(r) = 0$ identically as soon as $r > \\delta$."
      ],
      correctIndex: 1,
      hint: "When you substitute $r = 3\\delta$ and $r = 9\\delta$ into $\\psi(r) = w(r)\\,r$, how does $w_{L_2} = 1$ compare against $w_{\\text{IRLS}}(r) = 2.5\\delta^2 / r^2$ (for $r > 2.5\\delta$)?",
      explanation:
        "For $r > 2.5\\delta$, our redescending Huber IRLS weight simplifies to $w(r) = 2.5\\delta^2 / r^2$, so the pulling force $\\psi(r) = w(r)\\,r = 2.5\\delta^2 / r$ decays inversely with $r$. Tripling $r$ from $3\\delta$ to $9\\delta$ triples $L_2$'s destructive pull while cutting the robust kernel's pull by a factor of three.",
      presetPatch: { mode: "graph", enableNisGate: true, outlierSpikeM: 2.6, updateStride: 2, enableLoopClosure: true, enableFalseLoopEdge: true, useHuber: true, odomDriftRad: 0.045 },
      visibleLayers: ["graph", "spy"],
      canvasStage: "graph-huber",
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
    }
  ],
  diveDeeper: [
    {
      id: "dd-intro-1-slam-problem",
      slideIds: ["intro-0-overview", "intro-1-slam-problem"],
      title: "SE(2) Lie-Group Composition and Banana-Shaped Drift Uncertainty",
      category: "theory",
      markdown:
        "In 2D planar robotics, each vehicle pose lives on the matrix Lie group $SE(2)$, combining rotation $R(\\theta) \\in SO(2)$ and translation $\\mathbf{t} = (x, y)^\\top$. Composing noisy wheel increments $T_{k+1} = T_k\\,\\Delta T_k$ couples angular perturbations $\\delta\\theta_k$ into transverse position error through the adjoint action: an early heading slip rotates the entire remaining trajectory, causing position variance to grow cubically with path length and bending the true non-Gaussian belief into a curved banana-shaped density even though physical motion is smooth [@barfoot2017].",
      formula: "T_k = \\begin{bmatrix} R(\\theta_k) & \\mathbf{t}_k \\\\ \\mathbf{0}^\\top & 1 \\end{bmatrix} \\in SE(2), \\qquad T_{k+1} = T_k\\,\\Delta T_k",
      citations: ["barfoot2017"]
    },
    {
      id: "dd-intro-2-ekf-cycle",
      slideId: "intro-2-ekf-cycle",
      title: "Extended Kalman Filter Linearization and Minimum-Trace Gain",
      category: "theory",
      markdown:
        "The EKF extends the linear Kalman filter [@kalman1960filter] to nonlinear motion $f(x, u)$ and range-bearing sensors $h(x)$ via first-order Taylor expansion around the current estimate, yielding Jacobians $F_k = \\partial f/\\partial x$ and $H_k = \\partial h/\\partial x$. Setting $\\partial\\operatorname{tr}(P^+)/\\partial K = 0$ on the Joseph covariance form derives the unique minimum-variance gain $K_k = P_{k|k-1}H_k^\\top S_k^{-1}$. A subtle pathology arises when linearization error is large: evaluating $H_k$ at a drifted mean injects unmodeled bias that makes $P$ artificially overconfident [@barfoot2017].",
      formula: "K_k = P_{k|k-1} H_k^\\top S_k^{-1}, \\qquad S_k = H_k P_{k|k-1} H_k^\\top + R_k",
      citations: ["kalman1960filter", "barfoot2017"]
    },
    {
      id: "dd-intro-3-joseph",
      slideId: "intro-3-joseph",
      title: "Second-Order Stability of the Joseph-Form Covariance Update",
      category: "systems",
      markdown:
        "Differentiating the Joseph form $P^+(K) = (I - KH)P(I - KH)^\\top + KRK^\\top$ at the optimal gain $K^* = PH^\\top S^{-1}$ yields $\\partial P^+/\\partial K = 0$, proving that any rounding perturbation $\\delta K$ perturbs $P^+$ only at second order $O(\\|\\delta K\\|^2)$. By contrast, the algebraically equivalent shortcut $(I - KH)P$ has nonzero first-order sensitivity to $\\delta K$ and subtracts nearly equal matrices when $R$ is small, causing asymmetry and $\\lambda_{\\min}(P^+) < 0$ in float32 avionics. Summing two congruent PSD terms guarantees $P^+ \\succ 0$ on every tick [@barfoot2017].",
      formula: "P^+(K^* + \\delta K) = P^+(K^*) + \\delta K\\, S\\, \\delta K^\\top \\succeq P^+(K^*) \\succ 0",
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
