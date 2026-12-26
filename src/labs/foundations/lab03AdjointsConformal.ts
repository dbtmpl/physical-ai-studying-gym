import React from "react";
import {
  PALETTE,
  clamp,
  computeResponsiveTwoPanels,
  drawArrow,
  drawDragHandle,
  drawPanelFrame,
  drawPillLabel,
  drawPillRow,
  drawRoundedBox,
  hasLayer,
  isHandleFocused
} from "../../components/canvasPrimitives";
import {
  type AdjointChainResult,
  type CalibrationSample,
  type ConformalResult,
  type Vec2,
  computeAdjointScaling,
  evaluateWeightedConformal,
  generateCalibrationCloud,
  solveAdjointChain
} from "../../sim/foundations";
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

const CLOUD_X_MIN = -1.25;
const CLOUD_X_MAX = 1.25;
const CLOUD_Y_MIN = -0.88;
const CLOUD_Y_MAX = 0.88;
const CLOUD_W = CLOUD_X_MAX - CLOUD_X_MIN;
const CLOUD_H = CLOUD_Y_MAX - CLOUD_Y_MIN;

const ADJOINT_MAX_BAR = 2.1;

function loadBarHeight(scaleY: number, load: number): number {
  return clamp((load / ADJOINT_MAX_BAR) * scaleY * 1.4, 4, scaleY * 1.6);
}

export interface Lab03Sim {
  targetNodeIdx: number;
  targetLoad: number;
  testX: number;
  testY: number;
  lastParamShift: number;
  cloud: CalibrationSample[];
  pulsePhase: number;
  adjointRes: AdjointChainResult;
  conformalRes: ConformalResult;
  lastAdjointKey: string;
  lastConformalKey: string;
  activeShowBottom?: boolean;
  activeStackCards?: boolean;
}

function syncTestShiftFromParams(sim: Lab03Sim, params: LabParams): void {
  const paramShift = Number(params.testShift ?? 0);
  if (Math.abs(paramShift - sim.lastParamShift) > 1e-6) {
    sim.lastParamShift = paramShift;
    sim.testX = paramShift * 0.92;
    sim.testY = paramShift * 0.39;
  }
}

function ensureAdjoint(sim: Lab03Sim): AdjointChainResult {
  const key = `${sim.targetNodeIdx}|${sim.targetLoad.toFixed(3)}`;
  if (key !== sim.lastAdjointKey) {
    sim.adjointRes = solveAdjointChain(undefined, sim.targetNodeIdx, sim.targetLoad);
    sim.lastAdjointKey = key;
  }
  return sim.adjointRes;
}

function ensureConformal(sim: Lab03Sim, params: LabParams): ConformalResult {
  syncTestShiftFromParams(sim, params);
  const alpha = clamp(Number(params.alpha ?? 0.1), 0.02, 0.3);
  const sigmaShift = clamp(Number(params.sigmaShift ?? 0.38), 0.15, 0.7);
  const key = `${sim.testX.toFixed(3)}|${sim.testY.toFixed(3)}|${alpha.toFixed(3)}|${sigmaShift.toFixed(3)}`;
  if (key !== sim.lastConformalKey) {
    sim.conformalRes = evaluateWeightedConformal(
      sim.cloud,
      sim.testX,
      sim.testY,
      alpha,
      sigmaShift
    );
    sim.lastConformalKey = key;
  }
  return sim.conformalRes;
}

interface CloudViewport {
  x0: number;
  y0: number;
  w: number;
  h: number;
  scale: number;
}

const SUB_DIGITS = ["₀", "₁", "₂", "₃", "₄", "₅"];

function getPanelInnerFromSafe(safe: SafeRect): SafeRect {
  const outerPad = 16;
  const pw = safe.w - outerPad * 2;
  const ph = safe.h - outerPad * 2;
  const isCompactH = ph < 148;
  const isNarrowW = pw < 460;
  const pad = isCompactH || isNarrowW ? 10 : 12;
  const headerH = isCompactH ? 22 : isNarrowW ? 38 : 34;
  const x = safe.x + outerPad + pad;
  const y = safe.y + outerPad + headerH;
  const w = Math.max(20, pw - pad * 2);
  const h = Math.max(20, ph - headerH - pad);
  return { x, y, w, h, cx: x + w * 0.5, cy: y + h * 0.5, fullW: pw, fullH: ph };
}

function getConformalPanels(frame: SafeRect, showCdfPanel: boolean): {
  cloudFrame: SafeRect;
  cdfFrame: SafeRect | null;
} {
  if (!showCdfPanel) {
    return { cloudFrame: frame, cdfFrame: null };
  }
  const split = computeResponsiveTwoPanels(frame, true, true, {
    pad: 4,
    gap: 8,
    leftFrac: 0.58,
    topFrac: 0.58,
    minSideBySideW: 460
  });
  return {
    cloudFrame: {
      ...split.left,
      cx: split.left.x + split.left.w * 0.5,
      cy: split.left.y + split.left.h * 0.5,
      fullW: frame.fullW,
      fullH: frame.fullH
    },
    cdfFrame: {
      ...split.right,
      cx: split.right.x + split.right.w * 0.5,
      cy: split.right.y + split.right.h * 0.5,
      fullW: frame.fullW,
      fullH: frame.fullH
    }
  };
}

function getConformalViewport(cloudBox: { x: number; y: number; w: number; h: number }): CloudViewport {
  const topReserve = 24;
  const botReserve = 38;
  const availW = Math.max(80, cloudBox.w - 16);
  const availH = Math.max(64, cloudBox.h - topReserve - botReserve);
  const scale = Math.min(availW / CLOUD_W, availH / CLOUD_H);
  const w = CLOUD_W * scale;
  const h = CLOUD_H * scale;
  const x0 = cloudBox.x + (cloudBox.w - w) * 0.5;
  const y0 = cloudBox.y + topReserve + (availH - h) * 0.5;
  return { x0, y0, w, h, scale };
}

function cloudToPx(vp: CloudViewport, x: number, y: number): Vec2 {
  return {
    x: vp.x0 + (x - CLOUD_X_MIN) * vp.scale,
    y: vp.y0 + (CLOUD_Y_MAX - y) * vp.scale
  };
}

function pxToCloud(vp: CloudViewport, px: number, py: number): Vec2 {
  return {
    x: clamp(CLOUD_X_MIN + (px - vp.x0) / vp.scale, CLOUD_X_MIN + 0.06, CLOUD_X_MAX - 0.06),
    y: clamp(CLOUD_Y_MAX - (py - vp.y0) / vp.scale, CLOUD_Y_MIN + 0.06, CLOUD_Y_MAX - 0.06)
  };
}

function getAdjointNodeLayout(
  frame: SafeRect,
  showBottomCards = true,
  stackCards = false
): {
  nodePositions: Vec2[];
  baseY: number;
  scaleY: number;
  cardY: number;
  cardH: number;
  compactChain: boolean;
} {
  const topPillReserve = 26;
  const botH = !showBottomCards
    ? 0
    : stackCards
    ? clamp(Math.floor(frame.h * 0.42), 92, 128)
    : clamp(Math.floor(frame.h * 0.28), 58, 80);
  const chainAreaH = Math.max(84, frame.h - topPillReserve - (showBottomCards ? botH + 8 : 6));
  const compactChain = chainAreaH < 135;
  const labelFooter = compactChain ? 44 : 56;
  const barRoom = Math.max(36, chainAreaH - labelFooter);
  const baseY = frame.y + topPillReserve + barRoom;
  const scaleY = clamp(barRoom * 0.44, 16, 62);
  const padX = Math.max(26, frame.w * 0.085);
  const spanX = Math.max(80, frame.w - padX * 2);
  const nodePositions: Vec2[] = [];
  for (let i = 0; i < 6; i++) {
    nodePositions.push({
      x: frame.x + padX + (i / 5) * spanX,
      y: baseY
    });
  }
  const cardY = frame.y + frame.h - botH - 2;
  return { nodePositions, baseY, scaleY, cardY, cardH: botH, compactChain };
}

function buildHandles(safe: SafeRect, state: LabRenderState<Lab03Sim>): DragHandle[] {
  const mode = String(state.params.mode ?? "adjoint");
  const frame = getPanelInnerFromSafe(safe);
  if (mode === "conformal") {
    const showCdf = hasLayer(state, "cdf_panel");
    const { cloudFrame } = getConformalPanels(frame, showCdf);
    const vp = getConformalViewport(cloudFrame);
    const pt = cloudToPx(vp, state.sim.testX, state.sim.testY);
    const all: DragHandle[] = [
      { id: "testPoint", x: pt.x, y: pt.y, radius: 9, label: "x_test" }
    ];
    return all.filter((h) => isHandleFocused(state, h.id));
  }
  const showFdCost = hasLayer(state, "fd_cost");
  const showRevolve = hasLayer(state, "revolve");
  const showBottom = showFdCost || showRevolve;
  const stackCards = showFdCost && showRevolve && frame.w < 500;
  state.sim.activeShowBottom = showBottom;
  state.sim.activeStackCards = stackCards;
  const layout = getAdjointNodeLayout(frame, showBottom, stackCards);
  const node = layout.nodePositions[state.sim.targetNodeIdx];
  const handleY = clamp(
    layout.baseY - loadBarHeight(layout.scaleY, state.sim.targetLoad),
    frame.y + 30,
    layout.baseY - 4
  );
  const sub = SUB_DIGITS[state.sim.targetNodeIdx] ?? String(state.sim.targetNodeIdx);
  const all: DragHandle[] = [
    {
      id: "targetLoad",
      x: node.x,
      y: handleY,
      radius: 9,
      label: `u*${sub}=${state.sim.targetLoad.toFixed(2)}`
    }
  ];
  return all.filter((h) => isHandleFocused(state, h.id));
}

const Lab03Inspector: React.FC<LabInspectorProps<Lab03Sim>> = ({ sim, params }) => {
  const h = React.createElement;
  const mode = String(params.mode ?? "adjoint");
  const svgW = 264;

  if (mode === "adjoint") {
    const paramDim = Number(params.paramDim ?? 512);
    const horizonT = Number(params.horizonT ?? 180);
    const scaling = computeAdjointScaling(paramDim, horizonT);
    const adj = ensureAdjoint(sim);

    const plotH = 104;
    const padL = 32;
    const padR = 10;
    const padT = 12;
    const padB = 22;
    const pw = svgW - padL - padR;
    const ph = plotH - padT - padB;
    const dims = [4, 16, 64, 256, 1024, 2048];
    const logDimMin = Math.log10(4);
    const logDimMax = Math.log10(2048);
    const logYMax = Math.log10(2200);

    const mapX = (d: number) =>
      padL + ((Math.log10(d) - logDimMin) / (logDimMax - logDimMin)) * pw;
    const mapY = (solves: number) =>
      padT + (1 - Math.log10(Math.max(1, solves)) / logYMax) * ph;

    const fdLine = dims
      .map((d, i) => `${i === 0 ? "M" : "L"}${mapX(d).toFixed(1)},${mapY(d + 1).toFixed(1)}`)
      .join(" ");
    const adjLine = dims
      .map((d, i) => `${i === 0 ? "M" : "L"}${mapX(d).toFixed(1)},${mapY(2).toFixed(1)}`)
      .join(" ");
    const curX = mapX(clamp(paramDim, 4, 2048));

    return h(
      "div",
      { style: { display: "flex", flexDirection: "column", gap: 9 } },
      h(
        "div",
        {
          style: {
            display: "flex",
            justifyContent: "space-between",
            fontSize: 10,
            fontWeight: 600,
            color: PALETTE.sub
          }
        },
        h("span", null, "PDE Solves vs Parameter Dim |θ| (log-log)"),
        h(
          "span",
          { style: { fontFamily: "ui-monospace, monospace", color: PALETTE.green } },
          `2 vs ${scaling.fdSolves}`
        )
      ),
      h(
        "svg",
        { viewBox: `0 0 ${svgW} ${plotH}`, width: "100%", style: { display: "block" } },
        h("rect", {
          x: padL,
          y: padT,
          width: pw,
          height: ph,
          rx: 4,
          fill: "#f8fafc",
          stroke: PALETTE.line
        }),
        h("line", {
          x1: curX,
          y1: padT,
          x2: curX,
          y2: padT + ph,
          stroke: PALETTE.mute,
          strokeDasharray: "3 2"
        }),
        h("path", { d: fdLine, fill: "none", stroke: PALETTE.red, strokeWidth: 2 }),
        h("path", { d: adjLine, fill: "none", stroke: PALETTE.green, strokeWidth: 2.2 }),
        h("circle", { cx: curX, cy: mapY(paramDim + 1), r: 3.5, fill: PALETTE.red }),
        h("circle", { cx: curX, cy: mapY(2), r: 3.5, fill: PALETTE.green }),
        h("text", { x: padL - 4, y: padT + 8, textAnchor: "end", fontSize: 8, fill: PALETTE.mute }, "2k"),
        h("text", { x: padL - 4, y: padT + ph, textAnchor: "end", fontSize: 8, fill: PALETTE.mute }, "1"),
        h("text", { x: padL + 2, y: plotH - 5, fontSize: 8, fill: PALETTE.mute }, "|θ|=4"),
        h(
          "text",
          { x: padL + pw - 2, y: plotH - 5, textAnchor: "end", fontSize: 8, fill: PALETTE.mute },
          "|θ|=2048"
        )
      ),
      h(
        "div",
        { style: { borderTop: `1px solid ${PALETTE.line}`, paddingTop: 7, fontSize: 10, color: PALETTE.sub } },
        h(
          "div",
          { style: { display: "flex", justifyContent: "space-between", marginBottom: 4 } },
          h("span", null, "6-Node Adjoint vs FD Match"),
          h(
            "b",
            { style: { fontFamily: "ui-monospace, monospace", color: PALETTE.green } },
            `err=${adj.maxGradError.toExponential(1)}`
          )
        ),
        h(
          "div",
          {
            style: {
              display: "grid",
              gridTemplateColumns: "repeat(2, minmax(0, 1fr))",
              gap: 4,
              fontFamily: "ui-monospace, monospace",
              fontSize: 9.5
            }
          },
          ...adj.gradAdjoint.map((g, i) =>
            h(
              "div",
              {
                key: i,
                style: {
                  background: "#f8fafc",
                  border: `1px solid ${PALETTE.line}`,
                  borderRadius: 6,
                  padding: "3px 5px",
                  whiteSpace: "nowrap"
                }
              },
              `∂J/∂θ${i}: ${g.toFixed(3)}`
            )
          )
        )
      )
    );
  }

  // Conformal Inspector: Weighted CDF + ESS Gauge
  const conf = ensureConformal(sim, params);
  const cdfH = 98;
  const padL = 28;
  const padR = 10;
  const padT = 12;
  const padB = 20;
  const pw = svgW - padL - padR;
  const ph = cdfH - padT - padB;
  const maxS = Math.max(0.25, ...conf.cdfPoints.map((p) => p.s));
  const targetY = padT + (1 - (1 - conf.alpha)) * ph;

  const splitD = conf.cdfPoints
    .map((p, i) => {
      const px = padL + (p.s / maxS) * pw;
      const py = padT + (1 - p.splitCdf) * ph;
      return `${i === 0 ? "M" : "L"}${px.toFixed(1)},${py.toFixed(1)}`;
    })
    .join(" ");

  const weightedD = conf.cdfPoints
    .map((p, i) => {
      const px = padL + (p.s / maxS) * pw;
      const py = padT + (1 - p.weightedCdf) * ph;
      return `${i === 0 ? "M" : "L"}${px.toFixed(1)},${py.toFixed(1)}`;
    })
    .join(" ");

  const essPct = clamp((conf.ess / conf.nCal) * 100, 0, 100);
  const threshPct = (30 / conf.nCal) * 100;

  return h(
    "div",
    { style: { display: "flex", flexDirection: "column", gap: 9 } },
    h(
      "div",
      null,
      h(
        "div",
        {
          style: {
            display: "flex",
            justifyContent: "space-between",
            fontSize: 10,
            fontWeight: 600,
            color: PALETTE.sub,
            marginBottom: 4
          }
        },
        h("span", null, "Weighted Empirical CDF vs 1 − α"),
        h(
          "span",
          { style: { fontFamily: "ui-monospace, monospace", color: !Number.isFinite(conf.weightedQuantile) ? PALETTE.red : PALETTE.blue } },
          Number.isFinite(conf.weightedQuantile)
            ? `τ̂_w=${conf.weightedQuantile.toFixed(3)} (${((1 - conf.alpha) * 100).toFixed(0)}%)`
            : `+∞ ABSTAIN (p_∞>${conf.alpha.toFixed(2)})`
        )
      ),
      h(
        "svg",
        { viewBox: `0 0 ${svgW} ${cdfH}`, width: "100%", style: { display: "block" } },
        h("rect", {
          x: padL,
          y: padT,
          width: pw,
          height: ph,
          rx: 4,
          fill: "#f8fafc",
          stroke: PALETTE.line
        }),
        h("line", {
          x1: padL,
          y1: targetY,
          x2: padL + pw,
          y2: targetY,
          stroke: PALETTE.green,
          strokeDasharray: "4 2",
          strokeWidth: 1.2
        }),
        h("path", {
          d: splitD,
          fill: "none",
          stroke: PALETTE.mute,
          strokeWidth: 1.5,
          strokeDasharray: "3 2"
        }),
        h("path", {
          d: weightedD,
          fill: "none",
          stroke: conf.fallbackTriggered ? PALETTE.red : PALETTE.blue,
          strokeWidth: 2
        }),
        h("text", { x: padL - 4, y: padT + 8, textAnchor: "end", fontSize: 8, fill: PALETTE.mute }, "1.0"),
        h("text", { x: padL - 4, y: padT + ph, textAnchor: "end", fontSize: 8, fill: PALETTE.mute }, "0.0"),
        h(
          "text",
          { x: padL + pw * 0.5, y: cdfH - 4, textAnchor: "middle", fontSize: 8, fill: PALETTE.mute },
          "Nonconformity Residual s = |y − f̂(x)|"
        )
      )
    ),
    h(
      "div",
      { style: { borderTop: `1px solid ${PALETTE.line}`, paddingTop: 7 } },
      h(
        "div",
        {
          style: {
            display: "flex",
            justifyContent: "space-between",
            fontSize: 10,
            fontWeight: 600,
            color: conf.fallbackTriggered ? PALETTE.red : PALETTE.sub,
            marginBottom: 4
          }
        },
        h("span", null, "Kish ESS = (∑w)² / ∑w²"),
        h(
          "span",
          { style: { fontFamily: "ui-monospace, monospace" } },
          `${conf.ess.toFixed(1)} / ${conf.nCal}${conf.fallbackTriggered ? " (OOD BRAKE!)" : ""}`
        )
      ),
      h(
        "svg",
        { viewBox: `0 0 ${svgW} 24`, width: "100%", style: { display: "block" } },
        h("rect", { x: 0, y: 6, width: svgW, height: 10, rx: 5, fill: PALETTE.soft }),
        h("rect", {
          x: 0,
          y: 6,
          width: (essPct / 100) * svgW,
          height: 10,
          rx: 5,
          fill: conf.fallbackTriggered ? PALETTE.red : PALETTE.green
        }),
        h("line", {
          x1: (threshPct / 100) * svgW,
          y1: 2,
          x2: (threshPct / 100) * svgW,
          y2: 20,
          stroke: PALETTE.ink,
          strokeWidth: 1.5
        })
      )
    )
  );
};

export const lab03AdjointsConformal: LabDefinition<Lab03Sim> = {
  slug: "adjoints-and-conformal",
  code: "0.3",
  pillarId: "foundations",
  title: "Adjoint Gradients & Conformal Guardrails",
  shortTitle: "Adjoints & UQ",
  subtitle:
    "O(1) PDE-constrained sensitivities via the adjoint state equation and finite-sample distribution-free safety envelopes under covariate shift.",
  tags: ["Physics Theory", "ML Architecture", "2026 Frontier"],
  previewKind: "conformal",
  controlsSummary: "Toggle Adjoint vs Conformal · Drag Load u*₄ or x_test · Tune |θ|, T, α",
  landmarkPapers: ["giles2000", "vovk2005", "angelopoulos2021", "tibshirani2019", "jia2026conformal"],
  hasTransport: true,
  introPages: [
    {
      id: "intro-1-hook",
      kicker: "Design Sensitivity & UQ",
      title: "How Do You Tune 1,000 Wing Knobs Without 1,001 Runs?",
      body: "Imagine sculpting a commercial aircraft wing whose curved skin is controlled by `1,000` adjustable shape knobs $\\theta$ to minimize aerodynamic drag $J(u)$. Every time you test one candidate wing shape, a physics solver must run from scratch to compute the airflow state $u$. How can you discover which direction to turn all `1,000` knobs simultaneously without paying for `1,001` expensive simulations?\n\nOn screen right now is a clean 6-station coupled physical chain (like six connected sections of a heated rod or flexing wing spar). Each blue bar displays the solved physical state $u_0 \\dots u_5$ at its station, while the orange horizontal ticks mark the target load profile $u^*$. Later in this lab, after solving fast design gradients, we tackle the second half of deploying Physical AI: how to attach an honest safety alarm to a fast neural surrogate when a new flight test drifts outside past training data. Next, we inspect why brute-force knob wiggling hits a brick wall.",
      callout: "Adjoint gradients compute all `1,000` design sensitivities in `2` passes; conformal guardrails later certify when a surrogate can be trusted.",
      presetPatch: {
        mode: "adjoint",
        paramDim: 512,
        horizonT: 180,
        alpha: 0.1,
        sigmaShift: 0.38,
        testShift: 0.0
      },
      visibleLayers: ["chain"],
      focusHandles: [],
      hudIndices: [],
      autoPlay: false,
      camera: { scale: 1.12, nx: 0.50, ny: 0.44 }
    },
    {
      id: "intro-2-chain",
      kicker: "Visual Guide: Coupled Physics",
      title: "Reading the 6-Node Chain and Finite-Difference Wall",
      body: "Slide 1 introduced the 6-station coupled chain on screen. Because neighboring stations push and pull on one another, the whole structure settles into equilibrium where force balance holds everywhere: $R(u, \\theta) = A u - b(\\theta) = 0$. Here $A$ is the coupling matrix linking adjacent stations, $b(\\theta)$ is the external load set by design knobs $\\theta$, and $R = 0$ means physics is satisfied.\n\nTo improve the design, engineers need **sensitivity** $dJ / d\\theta_i$, which measures how much total mismatch $J$ shifts when you nudge knob $\\theta_i$. The naive approach, **Finite Differences**, tweaks one knob at a time and re-solves the entire physics equation from scratch. Look at the red Solve Cost bar at the bottom: computing sensitivities for $|\\theta|$ knobs requires $|\\theta| + 1$ full solves, making high-resolution CAD optimization impossibly slow. Next, we reverse the calculation so all sensitivities arrive in one single backward wave.",
      callout: "Blue bars show physical states $u_0 \\dots u_5$ across 6 coupled stations; the red bar tracks brute-force Finite Difference solves ($|\\theta| + 1$).",
      presetPatch: {
        mode: "adjoint",
        paramDim: 512,
        horizonT: 180,
        alpha: 0.1,
        sigmaShift: 0.38,
        testShift: 0.0
      },
      visibleLayers: ["chain", "fd_cost"],
      focusHandles: [],
      hudIndices: [0, 1],
      autoPlay: false,
      camera: { scale: 1.08, nx: 0.48, ny: 0.50 }
    },
    {
      id: "intro-3-adjoint",
      kicker: "Adjoint State Method",
      title: "One Backward Wave Computes Every Sensitivity at Once",
      body: "Slide 2 showed that nudging inputs one by one scales linearly with the number of design knobs $|\\theta|$. The **Adjoint Method** flips the question around: because we only care about *one* scalar performance score $J$ (such as total drag or mismatch), we do not need to know how every individual knob perturbs every single node.\n\nInstead, we run **one forward solve** for the blue states $u$, then send **one backward sensitivity wave** $\\lambda$ (shown by the green leftward arrows) from the objective $J$ across all stations simultaneously. Each value $\\lambda_i$ answers how much $J$ shifts if station $i$'s force balance is nudged by `+1`. Multiplying $\\lambda$ against how each knob enters the equation immediately gives all `1,024` gradients at once! Look at the HUD and bottom card: total solve cost stays frozen at **2 solves** ($O(1)$ in $|\\theta|$), and $|\\text{Adj} - \\text{FD}| \\sim 10^{-14}$ proves both methods agree to machine precision. Next, we preview how time-dependent rollouts manage GPU memory.",
      callout: "The green Adjoint bar stays fixed at `2` solves for any parameter count $|\\theta|$, matching Finite Differences to machine precision (`~1e-14`).",
      presetPatch: {
        mode: "adjoint",
        paramDim: 1024,
        horizonT: 180,
        alpha: 0.1,
        sigmaShift: 0.38,
        testShift: 0.0
      },
      visibleLayers: ["chain", "adjoint_pulse", "fd_cost"],
      focusHandles: [],
      hudIndices: [0, 1, 4],
      autoPlay: true,
      camera: { scale: 1.06, nx: 0.50, ny: 0.52 }
    },
    {
      id: "intro-4-roadmap",
      kicker: "Lab Roadmap",
      title: "Memory Checkpointing for Long Rollouts, Then Safety Bounds",
      body: "Slide 3 showed how one backward adjoint wave computes thousands of sensitivities in just `2` solves. Real simulations also unroll forward across $T$ time steps, creating a hidden memory bottleneck: saving every single intermediate step on an automatic-differentiation tape quickly overflows GPU video memory (**VRAM**). Look at the bottom-right **Revolve** card: saving only $\\lceil\\log_2 T\\rceil$ periodic keyframes and replaying short gaps keeps memory tiny while preserving exact gradients.\n\nThis lab connects both pillars of trustworthy Physical AI. First, Steps 1 and 2 let you test the finite-difference scaling wall and Revolve checkpointing memory yourself. Then, Steps 3 and 4 switch to **Conformal Uncertainty Quantification (UQ)**, where you will wrap a fast neural surrogate in distribution-free error envelopes and trigger an automatic safety brake whenever a new test input drifts out-of-distribution.",
      callout: "Steps 1 and 2 master $O(1)$ adjoint gradients and Revolve memory; Steps 3 and 4 build distribution-free Conformal UQ safety brakes.",
      presetPatch: {
        mode: "adjoint",
        paramDim: 1024,
        horizonT: 320,
        alpha: 0.1,
        sigmaShift: 0.38,
        testShift: 0.0
      },
      visibleLayers: ["chain", "adjoint_pulse", "fd_cost", "revolve"],
      focusHandles: [],
      hudIndices: [0, 2, 3],
      autoPlay: true,
      camera: { scale: 1.02, nx: 0.50, ny: 0.50 }
    }
  ],
  defaultParams: {
    mode: "adjoint",
    paramDim: 512,
    horizonT: 180,
    alpha: 0.1,
    sigmaShift: 0.38,
    testShift: 0.0
  },
  controls: [
    {
      kind: "segment",
      key: "mode",
      label: "Module",
      options: [
        { value: "adjoint", label: "Adjoint Gradients" },
        { value: "conformal", label: "Conformal UQ" }
      ]
    },
    {
      kind: "slider",
      key: "paramDim",
      label: "Parameter Dim |θ|",
      visibleWhen: (p) => String(p.mode ?? "adjoint") === "adjoint",
      min: 4,
      max: 2048,
      step: 4
    },
    {
      kind: "slider",
      key: "horizonT",
      label: "Rollout Horizon T",
      visibleWhen: (p) => String(p.mode ?? "adjoint") === "adjoint",
      min: 10,
      max: 500,
      step: 10
    },
    {
      kind: "slider",
      key: "alpha",
      label: "Miscoverage α",
      visibleWhen: (p) => String(p.mode ?? "adjoint") === "conformal",
      min: 0.02,
      max: 0.3,
      step: 0.01,
      format: (v) => `${Math.round(v * 100)}%`
    },
    {
      kind: "slider",
      key: "sigmaShift",
      label: "Shift Kernel σ",
      visibleWhen: (p) => String(p.mode ?? "adjoint") === "conformal",
      min: 0.22,
      max: 0.65,
      step: 0.02
    },
    {
      kind: "slider",
      key: "testShift",
      label: "Test Shift ||x_test||",
      visibleWhen: (p) => String(p.mode ?? "adjoint") === "conformal",
      min: 0,
      max: 1.15,
      step: 0.03
    }
  ],
  presets: [
    {
      id: "adjoint-o1",
      label: "O(1) Adjoint vs Finite Diff",
      description: "512 design parameters solved in 2 PDE passes instead of 513.",
      params: {
        mode: "adjoint",
        paramDim: 512,
        horizonT: 180
      }
    },
    {
      id: "conformal-indist",
      label: "In-Distribution Calibration",
      description: "Zero covariate shift: ESS = 120, tight calibrated error band.",
      params: {
        mode: "conformal",
        alpha: 0.1,
        sigmaShift: 0.38,
        testShift: 0.0
      }
    },
    {
      id: "conformal-ood-brake",
      label: "OOD Shift Brake (ESS < 30)",
      description: "Shifted x_test collapses ESS below 30, triggering fallback safety brake.",
      params: {
        mode: "conformal",
        alpha: 0.1,
        sigmaShift: 0.32,
        testShift: 0.96
      }
    }
  ],
  steps: [
    {
      id: "scaling-wall",
      title: "The Parameter Scaling Wall (O(|θ|))",
      body: "On screen is our 6-node coupled physical chain $u_0 \\dots u_5$ (kept at 6 stations so every state bar stays easy to read), paired with the bottom **Solve Cost** card tracking how real CAD optimization scales as we add more adjustable shape knobs $|\\theta|$. Right now the problem has only `64` design parameters, so brute-force **Finite Differences** still look manageable.\n\nImagine scaling that same wing or bracket up to a realistic high-resolution surface mesh with over a thousand independent shape parameters. Expand the design parameter count into the thousand-parameter regime and compare the surging red Finite Difference solve bar against the flat green Adjoint bar. Notice how quickly forward perturbations hit a computational wall while adjoint cost stays pinned at `2` solves, setting up Step 2's backward sensitivity wave.",
      tryPrompt: "Scale the design problem into the thousand-parameter regime to compare brute-force Finite Difference solves against constant Adjoint cost.",
      presetPatch: {
        mode: "adjoint",
        paramDim: 64,
        horizonT: 180,
        alpha: 0.1,
        sigmaShift: 0.38,
        testShift: 0.0
      },
      visibleControls: ["paramDim"],
      visibleLayers: ["chain", "fd_cost"],
      canvasStage: "scaling-wall",
      focusHandles: [],
      hudIndices: [1, 0, 4],
      usesClock: false,
      autoPlay: false,
      goal: {
        prompt: "Push the wing design problem past a thousand adjustable shape parameters to expose the linear Finite Difference scaling wall.",
        hint: "Slide Parameter Dim |θ| past 1,000 and compare the red FD Solves counter against the constant Adjoint Solves = 2 readout.",
        check: (_sim, params) => Number(params.paramDim ?? 64) >= 1024,
        progressText: (_sim, params) => {
          const d = Math.round(Number(params.paramDim ?? 64));
          return `|θ|=${d} · FD Solves=${d + 1} vs Adjoint=2`;
        },
        insight:
          "Finite differences scale linearly with parameter count |θ|, whereas adjoint cost remains constant at 2 linear solves."
      },
      takeaway:
        "Forward finite differences require one extra PDE solve per design knob, hitting an $O(|\\theta|)$ scaling wall that adjoints bypass completely.",
      whyExplanation:
        "You just exposed the fundamental bottleneck of forward-mode sensitivity analysis. Because finite differences perturb one shape parameter at a time and re-solve the entire coupled system, solve count grows strictly linearly as $|\\theta| + 1$. In contrast, the adjoint method scales with the number of scalar objectives (`1` drag metric) rather than the number of inputs, holding total cost at `2` passes even past a thousand parameters.",
      camera: { scale: 1.10, nx: 0.45, ny: 0.65 },
      formalization: {
        label: "Formalize FD Scaling vs Reverse Memory",
        formula:
          "\\text{FD Cost} = |\\theta| + 1\\text{ solves}, \\qquad \\text{Naive AD VRAM} = \\mathcal{O}(T)",
        note: "Forward finite differences scale linearly in $|\\theta|$, while storing every intermediate state in naive reverse-mode autodiff scales linearly in horizon $T$.",
        citations: ["giles2000"]
      }
    },
    {
      id: "adjoint-equation",
      title: "Adjoint Backward Pass & Revolve Memory",
      bridgePages: [
        {
          id: "bridge-2a-revolve",
          kicker: "Concept Bridge",
          title: "Long Time Rollouts: AD Tape VRAM vs. Revolve Checkpointing",
          body: "In Step 1, the adjoint method collapsed solve count from $|\\theta| + 1$ down to `2`. Yet when a simulation evolves over $T$ time steps, computing the backward sensitivity wave requires knowing the forward states in reverse order. Standard **automatic differentiation (`AD Tape`)** records every single time step inside GPU video memory (**VRAM**), so memory usage balloons linearly as $O(T)$ and crashes out-of-memory on long fluid or crash rollouts.\n\n**Revolve checkpointing** solves this memory crisis with a clever compute-for-memory trade. Instead of saving all $T$ frames, it keeps only $\\lceil\\log_2 T\\rceil$ sparse keyframes (**`ckpt`**) in VRAM and quickly replays short forward gaps between keyframes during the backward sweep. That modest recomputation factor (`~2.4x` forward work) shrinks GPU memory from linear $O(T)$ down to logarithmic $O(\\log_2 T)$. Next, you will watch both the live backward wave $\\lambda$ and Revolve memory scaling together.",
          callout: "Naive AD Tape stores all $T$ frames in VRAM; Revolve saves $\\lceil\\log_2 T\\rceil$ checkpoints (`ckpt`) with modest forward recomputation.",
          presetPatch: {
            mode: "adjoint",
            paramDim: 512,
            horizonT: 320,
            alpha: 0.1,
            sigmaShift: 0.38,
            testShift: 0.0
          },
          visibleLayers: ["chain", "adjoint_pulse", "fd_cost", "revolve"],
          canvasStage: "adjoint-revolve",
          focusHandles: ["targetLoad"],
          hudIndices: [2, 3, 4],
          autoPlay: false,
          camera: { scale: 1.05, nx: 0.50, ny: 0.50 }
        }
      ],
      body: "Now test both sensitivity propagation and rollout memory together on the 6-node chain. Dragging the orange **target load** handle $u^*_4$ changes the mismatch at station `4`, sending one backward **Lagrange multiplier** wave $\\lambda_0 \\dots \\lambda_5$ leftward across every coupled node via a single transpose linear solve ($A^\\top \\lambda = -\\partial J / \\partial u$), while $|\\text{Adj} - \\text{FD}| \\sim 10^{-14}$ confirms exact accuracy.\n\nAt the same time, look at the bottom-right **Revolve Checkpointing** card. Extend the simulation into a long multi-hundred-step rollout horizon so linear orange `AD Tape` VRAM climbs far above logarithmic green `Revolve` checkpoint memory, then answer the concept check. After mastering fast physics gradients, Step 3 shifts to certifying surrogate accuracy with conformal prediction.",
      tryPrompt: "Extend the simulation into a long multi-hundred-step rollout horizon to separate linear AD Tape VRAM from logarithmic Revolve memory, drag target load u*₄ to watch λ₀..λ₅ update together, and answer the check.",
      presetPatch: {
        mode: "adjoint",
        paramDim: 512,
        horizonT: 120,
        alpha: 0.1,
        sigmaShift: 0.38,
        testShift: 0.0
      },
      visibleControls: ["horizonT"],
      visibleLayers: ["chain", "adjoint_pulse", "fd_cost", "revolve"],
      canvasStage: "adjoint-revolve",
      focusHandles: ["targetLoad"],
      hudIndices: [0, 2, 3, 4],
      usesClock: false,
      autoPlay: false,
      goal: {
        prompt: "Push the simulation into a long rollout horizon where linear O(T) AD Tape VRAM dramatically exceeds logarithmic O(log₂ T) Revolve checkpointing.",
        hint: "Increase Rollout Horizon T past 300 steps and watch the orange Tape bar outrun the compact green Revolve bar.",
        check: (_sim, params) => Number(params.horizonT ?? 120) >= 320,
        progressText: (_sim, params) => {
          const T = Math.round(Number(params.horizonT ?? 120));
          const s = computeAdjointScaling(Number(params.paramDim ?? 512), T);
          return `T=${T} · Tape=${s.adTapeVramMB.toFixed(0)}MB vs Revolve=${s.adjointVramMB.toFixed(0)}MB (${s.revolveSnapshots} ckpt)`;
        },
        insight:
          "Adjoint sensitivities match finite differences to machine precision in 2 solves while Revolve keeps GPU memory logarithmic in rollout length."
      },
      microCheck: {
        question:
          "An aerospace engineer optimizes a 3D wing with `2,048` independent surface control points to reduce one scalar drag objective $J$. How many linear PDE solves does the adjoint method require per gradient step?",
        options: [
          "Exactly `2` solves (`1` forward state pass plus `1` backward adjoint pass), completely independent of $|\\theta|$.",
          "`2,049` solves (`1` baseline solve plus `1` perturbed forward solve for each control point).",
          "Roughly $\\log_2(2048) \\approx 11$ forward passes, one per hierarchical mesh level.",
          "`2,048` squared solves because every surface control point interacts with every other point."
        ],
        correctIndex: 0,
        hint: "Check whether the right-hand side $-\\partial J / \\partial u$ of the adjoint equation $A^\\top \\lambda = -\\partial J / \\partial u$ depends on the number of input knobs $|\\theta|$.",
        explanation:
          "Because the adjoint system $A^\\top \\lambda = -\\partial J / \\partial u$ is driven only by the single scalar objective $J$, solving it once produces the multiplier vector $\\lambda$, which yields every component of $dJ / d\\theta$ via one fast inner product."
      },
      takeaway:
        "One forward pass and one backward adjoint pass compute all $|\\theta|$ sensitivities together while Revolve keeps rollout VRAM at $O(\\log_2 T)$.",
      whyExplanation:
        "You just observed both pillars of scalable differentiable physics: reverse-mode adjoint sensitivity and binomial checkpointing. Solving $A^\\top \\lambda = -\\partial J / \\partial u$ propagated station `4`'s mismatch backward across the entire coupled chain in a single solve matching finite differences to `1e-14`. Meanwhile, growing horizon $T$ caused naive AD Tape memory to expand linearly while Revolve held VRAM logarithmic by storing only a handful of keyframes.",
      camera: { scale: 1.05, nx: 0.52, ny: 0.52 },
      formalization: {
        label: "Formalize the Adjoint State Equation",
        formula:
          "A^T \\lambda = -\\frac{\\partial J}{\\partial u}, \\qquad \\frac{dJ}{d\\theta} = \\lambda^T \\frac{\\partial R}{\\partial \\theta}",
        note: "Introducing Lagrange multipliers $\\lambda$ for $R(u,\\theta) = Au - b(\\theta) = 0$ eliminates the expensive Jacobian $du/d\\theta$, and Revolve stores $\\lceil\\log_2 T\\rceil$ checkpoints.",
        citations: ["giles2000"]
      }
    },
    {
      id: "split-conformal",
      title: "Split Conformal Error Envelopes",
      bridgePages: [
        {
          id: "bridge-3a-uq-cloud",
          kicker: "Concept Bridge 1 of 2",
          title: "From Fast Optimization to Honest Safety Bounds (Calibration Cloud)",
          body: "Steps 1 and 2 showed how engineers optimize physical designs rapidly with adjoint gradients. In practice, teams often accelerate design loops further by replacing slow PDE solvers with a fast neural surrogate $\\hat{f}(x)$. Before trusting that neural prediction on a real wing or robot, we need **Uncertainty Quantification (UQ)**: a rigorous guarantee on how big the prediction error can be, without blindly assuming errors follow a clean Gaussian bell curve.\n\nOn screen now, we switch to the **Conformal UQ** view. Each of the `120` blue dots represents a past held-out calibration simulation where we already ran the exact physics solver $y$ and measured the surrogate's true absolute error, called its **nonconformity residual** $s_i = |y_i - \\hat{f}(x_i)|$. Notice the draggable test query $x_{\\text{test}}$ sitting inside the cloud. Next, we turn those `120` measured residuals into a mathematically certified safety radius.",
          callout: "Conformal prediction calibrates distribution-free safety margins directly from `120` held-out physics residuals $s_i = |y_i - \\hat{f}(x_i)|$.",
          presetPatch: {
            mode: "conformal",
            paramDim: 512,
            horizonT: 180,
            alpha: 0.1,
            sigmaShift: 0.38,
            testShift: 0.0
          },
          visibleLayers: ["cloud", "split_band"],
          canvasStage: "split-conformal",
          focusHandles: ["testPoint"],
          hudIndices: [0, 1],
          autoPlay: false,
          camera: { scale: 1.08, nx: 0.50, ny: 0.50 }
        },
        {
          id: "bridge-3b-sorted-cdf",
          kicker: "Concept Bridge 2 of 2",
          title: "Sorting Residuals Into a Finite-Sample Safety Margin (τ̂_split)",
          body: "Bridge 1 introduced `120` held-out calibration runs with known true errors $s_i = |y_i - \\hat{f}(x_i)|$. How does **Split Conformal Prediction** turn those past errors into a rock-solid guarantee for a brand-new input? It sorts all `120` errors from smallest to largest to plot the gray **Sorted Residual CDF** (cumulative distribution curve) on the right/bottom panel.\n\nNext, you choose an allowed miss rate called **miscoverage** $\\alpha$ (for example, $\\alpha = 10\\%$ sets a target coverage of $1 - \\alpha = 90\\%$, shown by the dashed green horizontal line). Wherever the gray sorted curve crosses that green line sets the empirical **quantile** radius $\\hat{\\tau}_{\\text{split}}$. Remarkably, as long as the new test point comes from the same distribution as the calibration cloud (**exchangeability**, meaning shuffling the test run among calibration runs changes nothing), the true physical answer is mathematically guaranteed to land within $\\pm\\hat{\\tau}_{\\text{split}}$ at least $1 - \\alpha$ of the time. Next, you will tighten that reliability target yourself.",
          callout: "Smaller miscoverage $\\alpha$ raises the green $1 - \\alpha$ target line, pushing safety radius $\\hat{\\tau}_{\\text{split}}$ deeper into the upper error tail.",
          presetPatch: {
            mode: "conformal",
            paramDim: 512,
            horizonT: 180,
            alpha: 0.1,
            sigmaShift: 0.38,
            testShift: 0.0
          },
          visibleLayers: ["cloud", "split_band", "cdf_panel"],
          canvasStage: "split-conformal",
          focusHandles: ["testPoint"],
          hudIndices: [0, 1],
          autoPlay: false,
          camera: { scale: 1.05, nx: 0.50, ny: 0.50 }
        }
      ],
      body: "On screen are the `120` blue held-out calibration runs alongside the **Sorted Residual CDF** sorting every past surrogate error $s_i = |y_i - \\hat{f}(x_i)|$. Under **exchangeability**, every calibration point carries equal weight `1/120`, and the dashed green line at height $1 - \\alpha$ picks out the split conformal safety radius $\\hat{\\tau}_{\\text{split}}$.\n\nSuppose this surrogate is promoted from offline exploration to a safety-critical design loop where a `10%` miss rate is far too risky and engineers demand at least **`95%` finite-sample coverage**. Adjust the allowed **Miscoverage** control to meet that stricter safety bar, watching the green target line rise on the CDF and the certified error band expand into the upper residual tail. Next, Step 4 reveals what breaks when a new query leaves the blue cloud altogether.",
      tryPrompt: "Tighten the allowed miscoverage rate to demand at least 95% finite-sample coverage and watch the Split Conformal error radius expand.",
      presetPatch: {
        mode: "conformal",
        paramDim: 512,
        horizonT: 180,
        alpha: 0.1,
        sigmaShift: 0.38,
        testShift: 0.0
      },
      visibleControls: ["alpha"],
      visibleLayers: ["cloud", "split_band", "cdf_panel"],
      canvasStage: "split-conformal",
      focusHandles: ["testPoint"],
      hudIndices: [0, 1, 4],
      usesClock: false,
      autoPlay: false,
      goal: {
        prompt: "Configure Split Conformal calibration for a strict high-reliability regime (at least 95% certified finite-sample coverage).",
        hint: "Target coverage equals 1 - α, so lower the Miscoverage α slider until allowed misses drop to 5% or less and watch Split τ̂ widen.",
        check: (_sim, params) => Number(params.alpha ?? 0.1) <= 0.05,
        progressText: (sim, params) => {
          const conf = ensureConformal(sim, params);
          return `Coverage=${Math.round((1 - conf.alpha) * 100)}% (α=${Math.round(conf.alpha * 100)}%) · Split τ̂=${conf.splitQuantile.toFixed(3)}`;
        },
        insight:
          "Demanding higher coverage (fewer allowed misses) lifts the 1 - α threshold and pulls the certified quantile deeper into the tail of past residuals."
      },
      takeaway:
        "Split conformal prediction guarantees finite-sample coverage under exchangeability by picking the empirical $(1 - \\alpha)$ residual quantile.",
      whyExplanation:
        "You just traded band tightness for higher finite-sample reliability on the empirical residual CDF. Reducing allowed miscoverage $\\alpha$ lifted the green $1 - \\alpha$ horizontal line, forcing $\\hat{\\tau}_{\\text{split}}$ further right along the sorted residuals so at least `95%` of exchangeable future queries fall inside the certified interval without any Gaussian error assumption.",
      camera: { scale: 1.05, nx: 0.50, ny: 0.50 },
      formalization: {
        label: "Formalize Split Conformal Coverage",
        formula:
          "\\mathbb{P}\\!\\left(|Y - \\hat{f}(X)| \\le \\hat{\\tau}_{\\mathrm{split}}\\right) \\ge 1 - \\alpha",
        note: "With held-out residuals $s_i = |y_i - \\hat{f}(x_i)|$, the $\\lceil(n+1)(1-\\alpha)\\rceil$ order statistic guarantees distribution-free coverage under exchangeability.",
        citations: ["vovk2005", "angelopoulos2021"]
      }
    },
    {
      id: "weighted-conformal-ess",
      title: "Covariate Shift & +∞ Abstention Brake",
      bridgePages: [
        {
          id: "bridge-4a-covariate-shift",
          kicker: "Concept Bridge",
          title: "Leaving the Cloud: Shift Kernel σ, Kish ESS & p_{n+1} Abstention",
          body: "Step 3's split conformal guarantee relied on **exchangeability**: the new test input looked just like the `120` blue calibration dots. In real engineering, flight envelopes shift and new geometries move **out-of-distribution (OOD)**, a regime called **covariate shift**. When $x_{\\text{test}}$ drifts away from the cloud, trusting equal weights across all `120` distant past runs silently breaks the safety guarantee.\n\n**Weighted conformal prediction** repairs this by weighting each past calibration dot according to how close it lies to $x_{\\text{test}}$, controlled by **Shift Kernel** width $\\sigma$ (smaller $\\sigma$ fades distant dots faster). **Kish Effective Sample Size (`ESS`)**, defined as $(\\sum w_i)^2 / \\sum w_i^2$, counts how many truly relevant nearby runs still support our query. If one lonely edge dot dominates, `ESS` collapses toward `1` (tripping the red guardrail brake below `30`). Better still, weighted conformal places reserved probability mass $p_{n+1}$ at $+\\infty$ for the unseen test point itself: once $p_{n+1} > \\alpha$, the certified radius snaps to **`+∞ ABSTAIN`**, signaling the system to hand control back to an exact physics solver. Next, trigger that safety brake yourself.",
          callout: "As $x_{\\text{test}}$ leaves the calibration cloud, distant blue dots fade, Kish ESS collapses, and $\\hat{\\tau}_w$ snaps to `+∞ ABSTAIN`.",
          presetPatch: {
            mode: "conformal",
            paramDim: 512,
            horizonT: 180,
            alpha: 0.1,
            sigmaShift: 0.32,
            testShift: 0.65
          },
          visibleLayers: ["cloud", "split_band", "weighted_band", "ess_banner", "cdf_panel"],
          canvasStage: "synthesis",
          focusHandles: ["testPoint"],
          hudIndices: [0, 2, 3, 4],
          autoPlay: false,
          camera: { scale: 1.0, nx: 0.50, ny: 0.50 }
        }
      ],
      body: "Right now, the test query $x_{\\text{test}}$ sits close to the center of the `120` blue calibration runs, so plenty of nearby evidence keeps Kish **ESS** healthy and the weighted conformal band $\\hat{\\tau}_w$ finite and narrow. Recall that a trustworthy surrogate must recognize when a new input leaves its training experience instead of guessing with false confidence.\n\nMove the query out-of-distribution by dragging $x_{\\text{test}}$ away from the blue cloud (or using the shift and kernel controls below) until nearby evidence thins out completely and reserved test mass $p_{n+1}$ exceeds allowed miscoverage $\\alpha$. Watch the blue dots fade, the weighted CDF curve flatten below the green $1 - \\alpha$ line, and the guardrail engage **`+∞ ABSTAIN`** so an exact physics solver safely takes over.",
      tryPrompt: "Move the test query far enough out-of-distribution that local calibration support vanishes and the weighted conformal guardrail triggers +∞ ABSTAIN.",
      presetPatch: {
        mode: "conformal",
        paramDim: 512,
        horizonT: 180,
        alpha: 0.1,
        sigmaShift: 0.32,
        testShift: 0.15
      },
      visibleControls: ["testShift", "sigmaShift"],
      visibleLayers: ["cloud", "split_band", "weighted_band", "ess_banner", "cdf_panel"],
      canvasStage: "synthesis",
      focusHandles: ["testPoint"],
      hudIndices: [0, 2, 3, 4],
      usesClock: false,
      autoPlay: false,
      goal: {
        prompt: "Drive the test query into severe covariate shift until no finite calibration bound can certify safety and the guardrail snaps to +∞ ABSTAIN.",
        hint: "Drag the x_test handle far outside the blue calibration cloud (or increase Test Shift and tighten Shift Kernel σ) until Weighted τ̂_w reads +∞ ABSTAIN.",
        check: (sim, params) =>
          !Number.isFinite(ensureConformal(sim, params).weightedQuantile),
        progressText: (sim, params) => {
          const conf = ensureConformal(sim, params);
          return `ESS=${conf.ess.toFixed(1)} · Weighted τ̂_w=${Number.isFinite(conf.weightedQuantile) ? conf.weightedQuantile.toFixed(3) : "+∞ ABSTAIN"}`;
        },
        insight:
          "Once reserved test likelihood mass p_{n+1} exceeds allowed miscoverage α, no finite residual quantile can certify coverage, so the guardrail abstains."
      },
      takeaway:
        "Under severe covariate shift, weighted conformal prediction collapses Kish ESS and triggers $+\\infty$ abstention rather than issuing unsafe guesses.",
      whyExplanation:
        "You just triggered a mathematically certified out-of-distribution safety brake. Moving $x_{\\text{test}}$ away from the calibration cloud starved neighbor likelihood weights, collapsing Kish ESS and pushing the weighted empirical CDF ceiling below $1 - \\alpha$. Because reserved test mass $p_{n+1}$ exceeded $\\alpha$, weighted conformal prediction refused to output a misleading finite error bar and snapped to $+\\infty$ abstention so control hands back to an exact solver.",
      camera: { scale: 1.0, nx: 0.50, ny: 0.50 },
      formalization: {
        label: "Formalize Weighted Conformal & Kish ESS",
        formula:
          "\\mathrm{ESS} = \\frac{(\\sum_{i=1}^n w_i)^2}{\\sum_{i=1}^n w_i^2}, \\qquad p_{n+1}(x) > \\alpha \\implies \\hat{\\tau}_w = +\\infty",
        note: "Weighted exchangeability places mass $p_{n+1}$ at $+\\infty$, letting runtime guardrails fall back to exact solvers whenever $\\mathrm{ESS} < 30$ or $\\hat{\\tau}_w = +\\infty$.",
        citations: ["tibshirani2019", "jia2026conformal"]
      }
    }
  ],
  masteryQuiz: [
    {
      id: "quiz-03-fd-vs-adjoint",
      title: "When Adjoints Beat Finite Differences",
      question:
        "A structural design team wants gradients of **1 scalar stress objective** $J$ with respect to **`2,000` CAD mesh parameters** $\\theta$. Why does the adjoint method dramatically outperform forward finite differences?",
      options: [
        "Finite differences require `2,001` full PDE solves (scaling with inputs), whereas the adjoint needs just `1` forward and `1` backward solve (scaling with outputs).",
        "Adjoints skip solving the forward physics equation altogether and read sensitivities directly from the target load.",
        "Finite differences only apply to 1D systems with fewer than `10` nodes.",
        "Adjoints approximate all `2,000` gradients by dropping the coupling matrix $A$."
      ],
      correctIndex: 0,
      hint: "Compare how many inputs (`2,000`) versus how many scalar outputs (`1`) enter the problem, and recall the scaling law $|\\theta| + 1$ versus `2`.",
      explanation:
        "Forward finite differences scale linearly with input dimension ($|\\theta| + 1$ solves), whereas reverse-mode adjoints scale with output dimension (`1` scalar objective $J$). Solving one forward system and one transpose adjoint system delivers all `2,000` exact gradients in just `2` passes.",
      presetPatch: {
        mode: "adjoint",
        paramDim: 2000,
        horizonT: 180,
        alpha: 0.1,
        sigmaShift: 0.38,
        testShift: 0.0
      },
      visibleLayers: ["chain", "adjoint_pulse", "fd_cost"],
      hudIndices: [0, 1],
      autoPlay: false
    },
    {
      id: "quiz-03-revolve-memory",
      title: "Why Revolve Checkpointing Exists",
      question:
        "When differentiating through a long unsteady fluid rollout of $T = 500$ time steps, what specific engineering tradeoff does **Revolve checkpointing** make compared to a naive autodiff tape?",
      options: [
        "It increases GPU VRAM by a factor of `500` so the backward sweep never has to recompute any state.",
        "It slashes GPU VRAM from linear $O(T)$ down to logarithmic $O(\\log_2 T)$ snapshots by replaying short forward segments between checkpoints.",
        "It drops the backward Lagrange multiplier $\\lambda$ and estimates gradients via random perturbations.",
        "It freezes all design parameters after step `10` so no memory is needed for later steps."
      ],
      correctIndex: 1,
      hint: "Compare the growth rate of the orange Tape VRAM bar versus the green Revolve VRAM bar as horizon $T$ grows large.",
      explanation:
        "A naive reverse-mode AD tape stores all $T$ forward states in GPU VRAM ($O(T)$ memory). Revolve stores only $\\lceil\\log_2 T\\rceil$ checkpoints and recomputes short sub-intervals during backpropagation, trading modest extra compute for huge VRAM savings.",
      presetPatch: {
        mode: "adjoint",
        paramDim: 512,
        horizonT: 480,
        alpha: 0.1,
        sigmaShift: 0.38,
        testShift: 0.0
      },
      visibleLayers: ["chain", "adjoint_pulse", "revolve"],
      hudIndices: [2, 3],
      autoPlay: false
    },
    {
      id: "quiz-03-split-conformal-alpha",
      title: "Miscoverage α and Band Width",
      question:
        "In **Split Conformal Prediction** over `120` exchangeable calibration runs, what happens to the certified error radius $\\hat{\\tau}_{\\text{split}}$ when you tighten allowed miscoverage $\\alpha$ from `20%` down to `2%`?",
      options: [
        "The safety band shrinks sharply because demanding stricter coverage makes the surrogate more accurate.",
        "The safety band stays completely unchanged because the `120` calibration residuals did not move.",
        "The safety band widens into the upper tail of past residuals so at least `98%` of exchangeable test runs fall inside.",
        "The algorithm discards the `18%` largest calibration errors before taking the quantile."
      ],
      correctIndex: 2,
      hint: "Target coverage is $1 - \\alpha$. Moving from `80%` coverage up to `98%` coverage raises the horizontal green line on the Sorted Residual CDF.",
      explanation:
        "Split conformal picks the $\\lceil(n + 1)(1 - \\alpha)\\rceil$ order statistic of held-out residuals. Tightening $\\alpha$ from `20%` to `2%` lifts target coverage from `80%` to `98%`, pulling $\\hat{\\tau}_{\\text{split}}$ further into the upper error tail without needing Gaussian assumptions.",
      presetPatch: {
        mode: "conformal",
        paramDim: 512,
        horizonT: 180,
        alpha: 0.02,
        sigmaShift: 0.38,
        testShift: 0.0
      },
      visibleLayers: ["cloud", "split_band"],
      hudIndices: [0, 1],
      autoPlay: false
    },
    {
      id: "quiz-03-ess-collapse",
      title: "Interpreting Kish Effective Sample Size",
      question:
        "As a new flight-test query $x_{\\text{test}}$ moves far outside the `120`-point calibration cloud, why does **Kish Effective Sample Size (`ESS`)** collapse toward `1`?",
      options: [
        "The calibration dataset automatically deletes points once shift distance exceeds `0.5`.",
        "Choosing a small miscoverage $\\alpha$ forces `ESS` to approach zero regardless of query position.",
        "Weighted conformal assigns equal weight `1/120` to every calibration point at all distances.",
        "Distance-decaying likelihood weights concentrate nearly all mass onto just one or two closest edge points."
      ],
      correctIndex: 3,
      hint: "Evaluate $\\mathrm{ESS} = (\\sum w_i)^2 / \\sum w_i^2$ when one nearest neighbor has weight `1` and the other `119` weights are practically `0`.",
      explanation:
        "Under covariate shift, importance weighting down-weights distant calibration runs so only the single nearest boundary dot keeps significant weight. That drives $(\\sum w_i)^2 / \\sum w_i^2 \\to 1$, warning that local evidence is exhausted.",
      presetPatch: {
        mode: "conformal",
        paramDim: 512,
        horizonT: 180,
        alpha: 0.1,
        sigmaShift: 0.30,
        testShift: 0.96
      },
      visibleLayers: ["cloud", "split_band", "weighted_band", "ess_banner"],
      hudIndices: [0, 2, 4],
      autoPlay: false
    },
    {
      id: "quiz-03-abstain-meaning",
      title: "What +∞ Abstention Tells a System",
      question:
        "Under severe covariate shift ($p_{n+1} > \\alpha$), a deployed neural CFD surrogate outputs **`τ̂_w = +∞` (ABSTAIN)**. Why is this the desired safety behavior rather than a software bug?",
      options: [
        "It refuses to fabricate a false finite error guarantee on unsupported inputs and signals the router to fall back to an exact solver or safe controller.",
        "It certifies that the surrogate's true prediction error at $x_{\\text{test}}$ equals zero.",
        "It indicates that the backward adjoint equation converged to machine precision (`1e-14`).",
        "It tells the optimizer to multiply the learning rate by ten to leave the local minimum."
      ],
      correctIndex: 0,
      hint: "Compare returning a falsely narrow safety bar on an unseen wing regime against explicitly flagging missing evidence.",
      explanation:
        "Weighted conformal prediction assigns probability mass $p_{n+1}$ at $+\\infty$ for the unseen test query. When $p_{n+1} > \\alpha$, no finite bound calibrated on past data can guarantee $1 - \\alpha$ coverage, so triggering an abstention brake prevents silent surrogate failures.",
      presetPatch: {
        mode: "conformal",
        paramDim: 512,
        horizonT: 180,
        alpha: 0.1,
        sigmaShift: 0.28,
        testShift: 1.05
      },
      visibleLayers: ["cloud", "split_band", "weighted_band", "ess_banner"],
      hudIndices: [0, 2, 3, 4],
      autoPlay: false
    }
  ],
  diveDeeper: [
    {
      id: "dd-intro-1-hook",
      slideId: "intro-1-hook",
      title: "PDE-Constrained Shape Optimization & Surrogate Risk",
      category: "theory",
      markdown:
        "Engineering inverse design minimizes a scalar performance functional $J(u(\\theta), \\theta)$ subject to governing physics $R(u, \\theta) = 0$ [@giles2000]. Modern workflows combine adjoint-informed neural operators [@shapedino2026] with distribution-free uncertainty bounds so designers can explore high-dimensional CAD manifolds rapidly without trusting unverified extrapolations.",
      formula:
        "\\min_{\\theta \\in \\mathbb{R}^p} J\\big(u(\\theta), \\theta\\big) \\quad \\text{subject to} \\quad R\\big(u(\\theta), \\theta\\big) = 0",
      citations: ["giles2000", "shapedino2026"]
    },
    {
      id: "dd-intro-2-chain",
      slideId: "intro-2-chain",
      title: "Finite-Difference Truncation vs. Round-Off Tradeoff",
      category: "theory",
      markdown:
        "Beyond its $O(|\\theta|)$ solve cost, forward finite-differencing $(J(\\theta + \\epsilon e_i) - J(\\theta)) / \\epsilon$ suffers from a delicate step-size dilemma [@giles2000]. Choosing $\\epsilon$ too large introduces $O(\\epsilon)$ Taylor truncation error, while choosing $\\epsilon$ too small causes catastrophic floating-point cancellation ($O(\\epsilon_{\\mathrm{mach}} / \\epsilon)$), capping float64 accuracy near `1e-8` compared to machine-precision adjoints.",
      formula:
        "\\frac{J(\\theta + \\epsilon e_i) - J(\\theta)}{\\epsilon} = \\frac{dJ}{d\\theta_i} + \\mathcal{O}(\\epsilon) + \\mathcal{O}\\!\\left(\\frac{\\epsilon_{\\mathrm{mach}}}{\\epsilon}\\right)",
      citations: ["giles2000"]
    },
    {
      id: "dd-intro-3-adjoint",
      slideId: "intro-3-adjoint",
      title: "Lagrangian Derivation of the Adjoint State Equation",
      category: "theory",
      markdown:
        "Form the augmented Lagrangian $\\mathcal{L}(u, \\theta, \\lambda) = J(u) + \\lambda^\\top R(u, \\theta)$, where $R(u, \\theta) = 0$ on the solution manifold [@giles2000]. Taking the total derivative with respect to $\\theta$ gives $d\\mathcal{L}/d\\theta = (\\partial J/\\partial u + \\lambda^\\top \\partial R/\\partial u)(du/d\\theta) + \\lambda^\\top \\partial R/\\partial\\theta$. Choosing $\\lambda$ to zero the bracket eliminates the expensive $n \\times |\\theta|$ Jacobian $du/d\\theta$ completely.",
      formula:
        "\\left(\\frac{\\partial R}{\\partial u}\\right)^T\\!\\lambda = -\\frac{\\partial J}{\\partial u}, \\qquad \\frac{dJ}{d\\theta} = \\lambda^T\\frac{\\partial R}{\\partial \\theta}",
      citations: ["giles2000"]
    },
    {
      id: "dd-intro-4-roadmap",
      slideId: "intro-4-roadmap",
      title: "Unifying Differentiable Solvers With Calibrated UQ",
      category: "systems",
      markdown:
        "Fast optimization and reliable deployment require two complementary mechanisms: adjoint differentiation scales gradient-based design to thousands of variables [@giles2000], while split and weighted conformal prediction provide finite-sample coverage guarantees that hold for any black-box neural surrogate [@angelopoulos2021]. Combining both creates closed-loop design pipelines that know when to accelerate with surrogates and when to query exact physics.",
      formula:
        "\\text{Design Loop} = \\underbrace{\\mathcal{O}(1)\\text{ Adjoint } \\nabla_\\theta J}_{\\text{fast optimization}} \\;+\\; \\underbrace{\\mathbb{P}(|Y - \\hat{f}(X)| \\le \\hat{\\tau}) \\ge 1 - \\alpha}_{\\text{certified safety}}",
      citations: ["giles2000", "angelopoulos2021"]
    },
    {
      id: "dd-scaling-wall",
      slideId: "scaling-wall",
      title: "Forward-Mode vs. Reverse-Mode Differentiation Complexity",
      category: "systems",
      markdown:
        "For a mapping $\\mathbb{R}^p \\to \\mathbb{R}^m$ governed by a coupled PDE, forward-mode sensitivities (tangent linear or finite differences) cost $O(p)$ linear solves, whereas reverse-mode adjoints cost $O(m)$ solves [@giles2000]. Differentiable physics engines such as DiffTaichi [@hu2020difftaichi] exploit reverse-mode kernels whenever parameter count $p$ greatly exceeds the number of scalar loss terms $m$, reversing the rule only when $m \\gg p$.",
      formula:
        "\\mathrm{Cost}_{\\mathrm{fwd}} = \\mathcal{O}(p \\cdot C_{\\mathrm{solve}}), \\qquad \\mathrm{Cost}_{\\mathrm{rev}} = \\mathcal{O}(m \\cdot C_{\\mathrm{solve}})",
      citations: ["giles2000", "hu2020difftaichi"]
    },
    {
      id: "dd-bridge-2a-revolve",
      slideId: "bridge-2a-revolve",
      title: "Binomial Revolve Checkpointing Schedule & Recomputation Factor",
      category: "systems",
      markdown:
        "Reverse-mode backpropagation through a nonlinear $T$-step simulation needs forward state $u^k$ to assemble the local Jacobian transpose at step $k$ [@hu2020difftaichi]. Griewank and Walther's **Revolve** schedule places $s$ checkpoints optimally using binomial numbers $\\binom{s + r}{s} \\ge T$, achieving logarithmic memory $s = O(\\log T)$ while bounding total forward recomputation overhead to a small factor $r \\approx 2\\text{-}3\\times$ [@giles2000].",
      formula:
        "\\binom{s + r}{s} \\ge T \\;\\implies\\; \\text{VRAM} = \\mathcal{O}(\\log_2 T), \\quad \\text{Compute} = \\mathcal{O}(r\\,T)",
      citations: ["giles2000", "hu2020difftaichi"]
    },
    {
      id: "dd-adjoint-equation",
      slideId: "adjoint-equation",
      title: "Discrete vs. Continuous Adjoints & Derivative-Informed Surrogates",
      category: "theory",
      markdown:
        "Two flavors of adjoint exist: **continuous adjoints** derive the adjoint PDE analytically and then discretize, whereas **discrete adjoints** transpose the exact discretized linear operator $A^\\top$, guaranteeing agreement with discrete finite differences to machine precision (`~1e-14`) [@giles2000]. Modern operator learners like Shape-DINO [@shapedino2026] supervise neural surrogates directly with adjoint derivatives to keep optimization trajectories faithful to true physics.",
      formula:
        "\\left|\\left(\\nabla_\\theta J\\right)_{\\text{discrete adj}} - \\left(\\nabla_\\theta J\\right)_{\\text{exact}}\\right| \\approx 10^{-14}",
      citations: ["giles2000", "shapedino2026"]
    },
    {
      id: "dd-bridge-3a-uq-cloud",
      slideId: "bridge-3a-uq-cloud",
      title: "Nonconformity Scores & Split Calibration Architecture",
      category: "architecture",
      markdown:
        "Split conformal prediction partitions data into a training fold (used to fit any neural surrogate $\\hat{f}$) and an untouched calibration fold $\\{(X_i, Y_i)\\}_{i=1}^n$ [@vovk2005; @angelopoulos2021]. Evaluating any scalar nonconformity score such as $s_i = |Y_i - \\hat{f}(X_i)|$ (or normalized error $|Y_i - \\hat{f}(X_i)| / \\hat{\\sigma}(X_i)$ for heteroscedastic physics) requires zero retraining and only a single forward pass over the calibration set.",
      formula:
        "s_i = \\left|y_i - \\hat{f}(x_i)\\right|, \\qquad \\mathcal{D}_{\\mathrm{cal}} \\perp\\!\\!\\!\\perp \\mathcal{D}_{\\mathrm{train}}",
      citations: ["vovk2005", "angelopoulos2021"]
    },
    {
      id: "dd-bridge-3b-sorted-cdf",
      slideId: "bridge-3b-sorted-cdf",
      title: "Exchangeability & Finite-Sample Order-Statistic Proof",
      category: "theory",
      markdown:
        "Under exchangeability, the test residual $s_{n+1}$ is equally likely to fall into any of the $n + 1$ rank positions among $\\{s_1, \\dots, s_n, s_{n+1}\\}$ [@vovk2005]. Selecting $\\hat{\\tau}_{\\mathrm{split}}$ as the $\\lceil(n + 1)(1 - \\alpha)\\rceil$-th smallest calibration residual guarantees that the probability of $s_{n+1} \\le \\hat{\\tau}_{\\mathrm{split}}$ is at least $1 - \\alpha$ for every finite $n$, and also at most $1 - \\alpha + 1/(n+1)$ when scores have no ties [@angelopoulos2021].",
      formula:
        "1 - \\alpha \\le \\mathbb{P}\\!\\left(s_{n+1} \\le s_{(\\lceil(n+1)(1-\\alpha)\\rceil)}\\right) \\le 1 - \\alpha + \\frac{1}{n+1}",
      citations: ["vovk2005", "angelopoulos2021"]
    },
    {
      id: "dd-split-conformal",
      slideId: "split-conformal",
      title: "Calibration Sample Size & Quantile Variance at Tight α",
      category: "theory",
      markdown:
        "Although split conformal guarantees marginal coverage for any finite $n$, the random quantile $\\hat{\\tau}_{\\mathrm{split}}$ fluctuates more strongly when $\\alpha$ is tiny (`2%-5%`) and $n$ is small [@angelopoulos2021]. Specifically, conditional coverage given the calibration set follows a Beta distribution $\\mathrm{Beta}(n + 1 - l, l)$ with $l = \\lfloor(n + 1)\\alpha\\rfloor$, so demanding `98%` reliability requires hundreds of held-out physics runs to keep band width stable [@vovk2005].",
      formula:
        "\\mathbb{P}\\!\\left(Y \\in \\hat{C}(X) \\mid \\mathcal{D}_{\\mathrm{cal}}\\right) \\sim \\mathrm{Beta}\\big(n + 1 - l,\\; l\\big), \\qquad l = \\lfloor(n+1)\\alpha\\rfloor",
      citations: ["vovk2005", "angelopoulos2021"]
    },
    {
      id: "dd-bridge-4a-covariate-shift",
      slideId: "bridge-4a-covariate-shift",
      title: "Likelihood-Ratio Weighting & Weighted Exchangeability",
      category: "architecture",
      markdown:
        "When test inputs come from a shifted density $q(x) \\neq p(x)$ while conditional physics $p(y \\mid x)$ remains unchanged (covariate shift), standard split conformal loses coverage [@tibshirani2019]. Weighting each calibration residual by the density ratio $w(x) = q(x)/p(x)$ yields normalized masses $p_i(x) = w(X_i) / (\\sum_j w(X_j) + w(x))$ and places remaining mass $p_{n+1}(x)$ at $+\\infty$, restoring exact finite-sample validity [@jia2026conformal].",
      formula:
        "p_i(x) = \\frac{w(X_i)}{\\sum_{j=1}^n w(X_j) + w(x)}, \\qquad p_{n+1}(x) = \\frac{w(x)}{\\sum_{j=1}^n w(X_j) + w(x)}",
      citations: ["tibshirani2019", "jia2026conformal"]
    },
    {
      id: "dd-weighted-conformal-ess",
      slideId: "weighted-conformal-ess",
      title: "Runtime ESS Brakes & Exact-Solver Fallback Routers",
      category: "systems",
      markdown:
        "Production neural CFD and robotics guardrails [@jia2026conformal; @prinster2026cpc] monitor both Kish's Effective Sample Size $\\mathrm{ESS} = (\\sum w_i)^2 / \\sum w_i^2$ and test mass $p_{n+1}(x)$ in latent feature space on every query. While $\\mathrm{ESS} \\ge 30$ and $p_{n+1} \\le \\alpha$, the fast surrogate serves certified intervals; once $\\mathrm{ESS}$ collapses or $\\hat{\\tau}_w = +\\infty$, the router seamlessly hands control back to an exact solver or safe fallback policy [@tibshirani2019].",
      formula:
        "\\hat{C}_w(x) = \\left\\{y : |y - \\hat{f}(x)| \\le \\mathrm{Quantile}_{1-\\alpha}\\!\\left(\\sum_{i=1}^n p_i\\delta_{s_i} + p_{n+1}\\delta_{\\infty}\\right)\\right\\}",
      citations: ["tibshirani2019", "jia2026conformal", "prinster2026cpc"]
    }
  ],
  initSim(params) {
    const sim: Lab03Sim = {
      targetNodeIdx: 4,
      targetLoad: 1.25,
      testX: 0,
      testY: 0,
      lastParamShift: Number(params.testShift ?? 0),
      cloud: generateCalibrationCloud(120),
      pulsePhase: 0,
      adjointRes: null as unknown as AdjointChainResult,
      conformalRes: null as unknown as ConformalResult,
      lastAdjointKey: "",
      lastConformalKey: ""
    };
    syncTestShiftFromParams(sim, params);
    ensureAdjoint(sim);
    ensureConformal(sim, params);
    return sim;
  },
  resetSim(sim, params) {
    sim.targetNodeIdx = 4;
    sim.targetLoad = 1.25;
    const paramShift = Number(params.testShift ?? 0);
    sim.lastParamShift = paramShift;
    sim.testX = paramShift * 0.92;
    sim.testY = paramShift * 0.39;
    sim.pulsePhase = 0;
    sim.lastAdjointKey = "";
    sim.lastConformalKey = "";
    ensureAdjoint(sim);
    ensureConformal(sim, params);
  },
  stepSim(sim, dt) {
    if (dt > 0) {
      sim.pulsePhase = (sim.pulsePhase + dt * 0.55) % 1;
    }
  },
  getHud(sim, params) {
    const mode = String(params.mode ?? "adjoint");
    if (mode === "adjoint") {
      const adj = ensureAdjoint(sim);
      const scaling = computeAdjointScaling(
        Number(params.paramDim ?? 512),
        Number(params.horizonT ?? 180)
      );
      return [
        { label: "Adjoint Solves", value: String(scaling.adjointSolves), tone: "green" },
        { label: "FD Solves", value: String(scaling.fdSolves), tone: "red" },
        {
          label: "AD VRAM",
          value: `${scaling.adTapeVramMB.toFixed(0)}`,
          unit: "MB",
          tone: "orange"
        },
        {
          label: "Revolve VRAM",
          value: `${scaling.adjointVramMB.toFixed(0)}`,
          unit: `MB (${scaling.revolveSnapshots} ckpt)`,
          tone: "green"
        },
        {
          label: "|Adj−FD|",
          value: adj.maxGradError.toExponential(1),
          tone: "blue"
        }
      ];
    }

    const conf = ensureConformal(sim, params);
    return [
      {
        label: "ESS",
        value: `${conf.ess.toFixed(1)}`,
        unit: `/ ${conf.nCal}`,
        tone: conf.fallbackTriggered ? "red" : "green"
      },
      {
        label: "Split τ̂",
        value: conf.splitQuantile.toFixed(3),
        tone: "ink"
      },
      {
        label: "Weighted τ̂_w",
        value: Number.isFinite(conf.weightedQuantile) ? conf.weightedQuantile.toFixed(3) : "+∞ ABSTAIN",
        tone: !Number.isFinite(conf.weightedQuantile) || conf.fallbackTriggered ? "red" : "blue"
      },
      {
        label: "Shift ||x||",
        value: conf.shiftDistance.toFixed(2),
        tone: conf.shiftDistance > 0.65 ? "orange" : "blue"
      },
      {
        label: "Guardrail",
        value: !Number.isFinite(conf.weightedQuantile) || conf.fallbackTriggered ? "BRAKE" : "NOMINAL",
        tone: !Number.isFinite(conf.weightedQuantile) || conf.fallbackTriggered ? "red" : "green"
      }
    ];
  },
  getHandles: buildHandles,
  onDrag(handleId, ctx: PointerCtx, sim) {
    const frame = getPanelInnerFromSafe(ctx.safe);
    if (handleId === "testPoint") {
      const showCdf = String(ctx.params.mode ?? "adjoint") === "conformal";
      const { cloudFrame } = getConformalPanels(frame, showCdf);
      const vp = getConformalViewport(cloudFrame);
      const c = pxToCloud(vp, ctx.x, ctx.y);
      sim.testX = c.x;
      sim.testY = c.y;
      ensureConformal(sim, ctx.params);
    } else if (handleId === "targetLoad") {
      const showBottom = sim.activeShowBottom ?? true;
      const stackCards = sim.activeStackCards ?? (showBottom && frame.w < 500);
      const layout = getAdjointNodeLayout(frame, showBottom, stackCards);
      const rawLoad =
        ((layout.baseY - ctx.y) / (layout.scaleY * 1.4)) * ADJOINT_MAX_BAR;
      sim.targetLoad = clamp(rawLoad, 0.2, ADJOINT_MAX_BAR);
      ensureAdjoint(sim);
    }
  },
  draw(ctx, safe, state) {
    const mode = String(state.params.mode ?? "adjoint");

    if (mode === "adjoint") {
      const adj = ensureAdjoint(state.sim);
      const paramDim = Number(state.params.paramDim ?? 512);
      const horizonT = Number(state.params.horizonT ?? 180);
      const scaling = computeAdjointScaling(paramDim, horizonT);

      const frame = drawPanelFrame(
        ctx,
        safe.x + 16,
        safe.y + 16,
        safe.w - 32,
        safe.h - 32,
        safe.w < 460
          ? "6-Node PDE Chain R(u,θ) = 0"
          : "Coupled Linear PDE Chain R(u,θ) = Au − b(θ) = 0",
        `|θ|=${paramDim} · T=${horizonT} · max|Adj−FD|=${adj.maxGradError.toExponential(1)}`,
        PALETTE.green
      );

      const showAdjoint = hasLayer(state, "adjoint_pulse");
      const showFdCost = hasLayer(state, "fd_cost");
      const showRevolve = hasLayer(state, "revolve");
      const showBottomCards = showFdCost || showRevolve;
      const stackCards = showFdCost && showRevolve && frame.w < 500;
      state.sim.activeShowBottom = showBottomCards;
      state.sim.activeStackCards = stackCards;
      const layout = getAdjointNodeLayout(frame, showBottomCards, stackCards);
      const nodes = layout.nodePositions;

      ctx.save();
      ctx.beginPath();
      ctx.rect(frame.x, frame.y, frame.w, frame.h);
      ctx.clip();

      // Baseline axis
      ctx.strokeStyle = PALETTE.line;
      ctx.lineWidth = 1.2;
      ctx.beginPath();
      ctx.moveTo(nodes[0].x - 16, layout.baseY);
      ctx.lineTo(nodes[5].x + 16, layout.baseY);
      ctx.stroke();

      // Forward coupling edges (top blue) & backward adjoint edges (bottom green when revealed)
      const fwdArrowY = layout.compactChain ? 10 : 14;
      const bwdArrowY = layout.compactChain ? 20 : 28;
      for (let i = 0; i < 5; i++) {
        const a = nodes[i];
        const b = nodes[i + 1];
        drawArrow(ctx, a.x + 14, a.y + fwdArrowY, b.x - 14, b.y + fwdArrowY, {
          color: "rgba(42, 120, 214, 0.55)",
          lineWidth: 1.6,
          headLen: 5.5
        });
        if (showAdjoint) {
          drawArrow(ctx, b.x - 14, b.y + bwdArrowY, a.x + 14, a.y + bwdArrowY, {
            color: "rgba(27, 175, 122, 0.7)",
            lineWidth: 1.6,
            headLen: 5.5
          });
        }
      }

      // Animated forward/backward pulses only when actively playing
      if (state.playing) {
        const fPos = state.sim.pulsePhase * 5;
        const fIdx = Math.min(4, Math.floor(fPos));
        const fFrac = fPos - fIdx;
        const fxPulse = nodes[fIdx].x + fFrac * (nodes[fIdx + 1].x - nodes[fIdx].x);
        ctx.fillStyle = PALETTE.blue;
        ctx.beginPath();
        ctx.arc(fxPulse, layout.baseY + fwdArrowY, 4.2, 0, Math.PI * 2);
        ctx.fill();

        if (showAdjoint) {
          const bPos = (1 - state.sim.pulsePhase) * 5;
          const bIdx = Math.min(4, Math.floor(bPos));
          const bFrac = bPos - bIdx;
          const bxPulse = nodes[bIdx].x + bFrac * (nodes[bIdx + 1].x - nodes[bIdx].x);
          ctx.fillStyle = PALETTE.green;
          ctx.beginPath();
          ctx.arc(bxPulse, layout.baseY + bwdArrowY, 4.2, 0, Math.PI * 2);
          ctx.fill();
        }
      }

      // Draw each node state bar u_i, target u*_i, and sensitivity dJ/dtheta_i
      const uLabelOffset = layout.compactChain ? (showAdjoint ? 30 : 24) : 42;
      const lamStepY = layout.compactChain ? 10 : 12;
      for (let i = 0; i < 6; i++) {
        const pt = nodes[i];
        const uH = loadBarHeight(layout.scaleY, adj.u[i]);
        const tH = loadBarHeight(layout.scaleY, adj.uTarget[i]);

        // State bar u_i
        drawRoundedBox(ctx, pt.x - 11, layout.baseY - uH, 22, uH, 5, {
          fill: "rgba(42, 120, 214, 0.22)",
          stroke: PALETTE.blue,
          lineWidth: 1.5
        });

        // Target marker line
        ctx.strokeStyle = PALETTE.orange;
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.moveTo(pt.x - 14, layout.baseY - tH);
        ctx.lineTo(pt.x + 14, layout.baseY - tH);
        ctx.stroke();

        // Node & adjoint sensitivity labels (staggered cleanly on narrow widths without touching cards)
        const staggerY = frame.w < 380 && i % 2 === 1 ? (layout.compactChain ? 8 : 10) : 0;
        ctx.fillStyle = PALETTE.ink;
        ctx.font =
          frame.w < 380
            ? '600 8.5px ui-monospace, SFMono-Regular, Menlo, monospace'
            : '600 10.5px ui-monospace, SFMono-Regular, Menlo, monospace';
        ctx.textAlign = "center";
        ctx.fillText(`u${i}=${adj.u[i].toFixed(2)}`, pt.x, layout.baseY + uLabelOffset + staggerY);
        if (showAdjoint) {
          ctx.fillStyle = PALETTE.green;
          ctx.fillText(`λ${i}=${adj.lambda[i].toFixed(2)}`, pt.x, layout.baseY + uLabelOffset + lamStepY + staggerY);
        }
      }

      // Bottom comparison cards gated on fd_cost / revolve
      if (showBottomCards) {
        const cardY = layout.cardY;
        const totalBotH = layout.cardH;
        const cardH = stackCards ? Math.max(42, (totalBotH - 6) * 0.5) : totalBotH;
        const bothCards = showFdCost && showRevolve;
        const cardW = bothCards && !stackCards ? (frame.w - 16) * 0.5 : frame.w - 8;

        if (showFdCost) {
          drawRoundedBox(ctx, frame.x + 4, cardY, cardW, cardH, 10, {
            fill: "#f8fafc",
            stroke: PALETTE.line
          });
          ctx.textAlign = "left";
          ctx.fillStyle = PALETTE.ink;
          ctx.font = cardH < 52 ? '600 10px Inter, ui-sans-serif, sans-serif' : '600 11px Inter, ui-sans-serif, sans-serif';
          ctx.fillText(`Solve Cost (|θ| = ${paramDim})`, frame.x + 12, cardY + (cardH < 52 ? 14 : 18));

          const barW = Math.max(32, cardW - 132);
          const logMaxSolves = Math.log10(2050);
          const fdBarW = clamp(
            (Math.log10(Math.max(1, scaling.fdSolves)) / logMaxSolves) * barW,
            6,
            barW
          );
          const adjBarW = clamp((Math.log10(2) / logMaxSolves) * barW, 6, barW);
          const barY1 = cardY + (cardH < 52 ? 21 : 28);
          const barY2 = cardY + (cardH < 52 ? 32 : 42);
          ctx.fillStyle = PALETTE.red;
          ctx.fillRect(frame.x + 12, barY1, fdBarW, 7);
          ctx.fillStyle = PALETTE.green;
          ctx.fillRect(frame.x + 12, barY2, adjBarW, 7);
          ctx.font = '600 9.5px ui-monospace, monospace';
          ctx.fillStyle = PALETTE.red;
          ctx.fillText(`FD: ${scaling.fdSolves}`, frame.x + 18 + fdBarW, barY1 + 7);
          ctx.fillStyle = PALETTE.green;
          ctx.fillText(`Adjoint: 2 (O(1))`, frame.x + 18 + adjBarW, barY2 + 7);
        }

        if (showRevolve) {
          const revX = !showFdCost || stackCards ? frame.x + 4 : frame.x + 12 + cardW;
          const revY = !showFdCost || !stackCards ? cardY : cardY + cardH + 6;
          drawRoundedBox(ctx, revX, revY, cardW, cardH, 10, {
            fill: "#f8fafc",
            stroke: PALETTE.line
          });
          const rx = revX + 10;
          ctx.textAlign = "left";
          ctx.fillStyle = PALETTE.ink;
          ctx.font = cardH < 52 ? '600 10px Inter, ui-sans-serif, sans-serif' : '600 11px Inter, ui-sans-serif, sans-serif';
          ctx.fillText(
            cardW < 230 ? `Revolve (T=${horizonT})` : `Revolve Checkpointing (T=${horizonT})`,
            rx,
            revY + (cardH < 52 ? 14 : 18)
          );

          const maxMem = 260;
          const memBarW = Math.max(26, cardW - 160);
          const adMemW = clamp((scaling.adTapeVramMB / maxMem) * memBarW, 8, memBarW);
          const adjMemW = clamp((scaling.adjointVramMB / maxMem) * memBarW, 8, memBarW);
          const rY1 = revY + (cardH < 52 ? 21 : 28);
          const rY2 = revY + (cardH < 52 ? 32 : 42);
          ctx.fillStyle = PALETTE.orange;
          ctx.fillRect(rx, rY1, adMemW, 7);
          ctx.fillStyle = PALETTE.green;
          ctx.fillRect(rx, rY2, adjMemW, 7);
          ctx.font = '600 9px ui-monospace, monospace';
          ctx.fillStyle = PALETTE.orange;
          ctx.fillText(`Tape O(T): ${scaling.adTapeVramMB.toFixed(0)}MB`, rx + adMemW + 6, rY1 + 7);
          ctx.fillStyle = PALETTE.green;
          ctx.fillText(
            cardW < 290
              ? `Rev ${scaling.revolveSnapshots}ckpt: ${scaling.adjointVramMB.toFixed(0)}MB`
              : `Revolve ${scaling.revolveSnapshots}ckpt (${scaling.revolveRecomputeFactor.toFixed(1)}×): ${scaling.adjointVramMB.toFixed(0)}MB`,
            rx + adjMemW + 6,
            rY2 + 7
          );
        }
      }

      ctx.restore();

      drawPillLabel(
        ctx,
        showAdjoint
          ? "Forward u →  |  ← Backward Adjoint λ"
          : frame.w < 420
          ? "Forward u → (6 coupled nodes)"
          : "Forward PDE State u → (6 coupled stations)",
        frame.cx,
        frame.y + 12,
        {
          color: showAdjoint ? PALETTE.green : PALETTE.blue,
          border: showAdjoint ? PALETTE.green : PALETTE.blue,
          maxWidth: Math.max(120, frame.w - 16),
          bounds: { x: frame.x, y: frame.y, w: frame.w, h: frame.h }
        }
      );

      const handles = buildHandles(safe, state);
      for (const h of handles) {
        drawDragHandle(ctx, h, {
          accent: PALETTE.orange,
          hovered: state.hoveredHandle === h.id,
          active: state.activeHandle === h.id,
          bounds: { x: frame.x, y: frame.y + 22, w: frame.w, h: Math.max(40, frame.h - 22) }
        });
      }
      return;
    }

    // Conformal Mode
    const conf = ensureConformal(state.sim, state.params);
    const frame = drawPanelFrame(
      ctx,
      safe.x + 16,
      safe.y + 16,
      safe.w - 32,
      safe.h - 32,
      safe.w < 460
        ? "Conformal UQ: Split vs. Weighted"
        : "Covariate-Shift Calibration Cloud: Split vs Weighted Conformal",
      `N=${conf.nCal} · α=${Math.round(conf.alpha * 100)}% · ESS=${conf.ess.toFixed(1)}`,
      conf.fallbackTriggered || !Number.isFinite(conf.weightedQuantile) ? PALETTE.red : PALETTE.blue
    );

    const showCdfPanel = hasLayer(state, "cdf_panel");
    const { cloudFrame, cdfFrame } = getConformalPanels(frame, showCdfPanel);
    const vp = getConformalViewport(cloudFrame);

    ctx.save();
    ctx.beginPath();
    ctx.rect(vp.x0, vp.y0, vp.w, vp.h);
    ctx.clip();

    // 1. Concentric training distribution rings around (0, 0)
    const origin = cloudToPx(vp, 0, 0);
    for (const sig of [0.36, 0.72, 1.08]) {
      ctx.beginPath();
      ctx.arc(origin.x, origin.y, sig * vp.scale, 0, Math.PI * 2);
      ctx.strokeStyle = "rgba(148, 163, 184, 0.35)";
      ctx.lineWidth = 1;
      ctx.setLineDash([4, 3]);
      ctx.stroke();
    }
    ctx.setLineDash([]);

    const showWeighted = hasLayer(state, "weighted_band");
    const showEssBanner = hasLayer(state, "ess_banner");

    // 2. Calibration points sized & tinted by likelihood ratio weight w(x_i)
    const maxW = Math.max(1e-6, ...conf.samples.map((s) => s.weight));
    for (const s of conf.samples) {
      const pt = cloudToPx(vp, s.x, s.y);
      const wNorm = showWeighted ? clamp(s.weight / maxW, 0, 1) : 0.65;
      const rad = showWeighted ? 2.2 + wNorm * 5.2 : 4.0;
      ctx.beginPath();
      ctx.arc(pt.x, pt.y, rad, 0, Math.PI * 2);
      ctx.fillStyle =
        !showWeighted || wNorm > 0.45
          ? `rgba(42, 120, 214, ${0.28 + wNorm * 0.62})`
          : `rgba(100, 116, 139, ${0.18 + wNorm * 0.45})`;
      ctx.fill();
      if (showWeighted && wNorm > 0.55) {
        ctx.strokeStyle = PALETTE.blue;
        ctx.lineWidth = 1;
        ctx.stroke();
      }
    }

    // Shift vector from origin to x_test
    const testPx = cloudToPx(vp, state.sim.testX, state.sim.testY);
    if (showWeighted && conf.shiftDistance > 0.04) {
      drawArrow(ctx, origin.x, origin.y, testPx.x, testPx.y, {
        color: conf.fallbackTriggered ? PALETTE.red : PALETTE.orange,
        lineWidth: 1.8,
        dash: [4, 3],
        headLen: 6
      });
    }

    ctx.strokeStyle = PALETTE.line;
    ctx.lineWidth = 1.2;
    ctx.strokeRect(vp.x0, vp.y0, vp.w, vp.h);
    ctx.restore();

    // Bottom Split vs Weighted error band comparison bar inside cloudFrame
    const bandY = vp.y0 + vp.h + 8;
    const wqFinite = Number.isFinite(conf.weightedQuantile);
    const maxQ = 1.25;
    const barMaxW = Math.max(50, vp.w - 155);
    const splitW = clamp((conf.splitQuantile / maxQ) * barMaxW, 8, barMaxW);
    const weightW = wqFinite ? clamp((conf.weightedQuantile / maxQ) * barMaxW, 8, barMaxW) : barMaxW;

    ctx.save();
    ctx.font = '600 9.5px ui-monospace, SFMono-Regular, Menlo, monospace';
    ctx.textAlign = "left";
    ctx.fillStyle = PALETTE.sub;
    ctx.fillText("Split τ̂:", vp.x0, bandY + 8);
    ctx.fillStyle = PALETTE.slate;
    ctx.fillRect(vp.x0 + 78, bandY + 1, splitW, 8);
    ctx.fillText(conf.splitQuantile.toFixed(3), vp.x0 + 84 + splitW, bandY + 8);

    if (showWeighted) {
      ctx.fillStyle = !wqFinite ? PALETTE.amber : conf.fallbackTriggered ? PALETTE.red : PALETTE.blue;
      ctx.fillText("Wtd τ̂_w:", vp.x0, bandY + 23);
      ctx.fillRect(vp.x0 + 78, bandY + 16, weightW, 8);
      ctx.fillText(
        wqFinite ? conf.weightedQuantile.toFixed(3) : "ABSTAIN (+∞)",
        vp.x0 + 84 + weightW,
        bandY + 23
      );
    }
    ctx.restore();

    // Compact Sorted Residual CDF sub-panel on canvas (right on desktop, bottom on mobile)
    if (cdfFrame) {
      const cdfInner = drawPanelFrame(
        ctx,
        cdfFrame.x,
        cdfFrame.y,
        cdfFrame.w,
        cdfFrame.h,
        "Sorted Residual CDF",
        `Target 1−α = ${((1 - conf.alpha) * 100).toFixed(0)}%`,
        PALETTE.blue
      );
      const padL = 26;
      const padR = 10;
      const padT = cdfInner.h < 100 ? 18 : 22;
      const padB = 18;
      const px0 = cdfInner.x + padL;
      const py0 = cdfInner.y + padT;
      const pw = Math.max(40, cdfInner.w - padL - padR);
      const ph = Math.max(30, cdfInner.h - padT - padB);

      drawPillRow(
        ctx,
        [
          { text: "1−α", color: PALETTE.green, border: `${PALETTE.green}66` },
          { text: `τ̂=${conf.splitQuantile.toFixed(2)}`, color: PALETTE.slate, border: PALETTE.line },
          ...(showWeighted
            ? [
                {
                  text: wqFinite ? `τ̂w=${conf.weightedQuantile.toFixed(2)}` : "τ̂w=+∞",
                  color: wqFinite ? PALETTE.blue : PALETTE.red,
                  border: wqFinite ? `${PALETTE.blue}66` : `${PALETTE.red}66`
                }
              ]
            : [])
        ],
        cdfInner.x,
        cdfInner.y + 1,
        cdfInner.w,
        { align: "left", rowH: 17 }
      );

      ctx.save();
      drawRoundedBox(ctx, px0, py0, pw, ph, 6, { fill: "#f8fafc", stroke: PALETTE.line });

      const maxS = Math.max(0.28, ...conf.cdfPoints.map((p) => p.s));
      const targetY = py0 + (1 - (1 - conf.alpha)) * ph;

      // Green 1 - alpha target line
      ctx.beginPath();
      ctx.setLineDash([4, 3]);
      ctx.moveTo(px0, targetY);
      ctx.lineTo(px0 + pw, targetY);
      ctx.strokeStyle = PALETTE.green;
      ctx.lineWidth = 1.4;
      ctx.stroke();
      ctx.setLineDash([]);

      // Split CDF (gray dashed)
      ctx.beginPath();
      conf.cdfPoints.forEach((p, idx) => {
        const cx = px0 + (p.s / maxS) * pw;
        const cy = py0 + (1 - p.splitCdf) * ph;
        if (idx === 0) ctx.moveTo(cx, cy);
        else ctx.lineTo(cx, cy);
      });
      ctx.strokeStyle = PALETTE.slate;
      ctx.lineWidth = showWeighted ? 1.5 : 2.2;
      if (showWeighted) ctx.setLineDash([4, 3]);
      ctx.stroke();
      ctx.setLineDash([]);

      // Vertical marker at tau_split
      const splitX = px0 + clamp(conf.splitQuantile / maxS, 0, 1) * pw;
      ctx.beginPath();
      ctx.setLineDash([2, 2]);
      ctx.moveTo(splitX, targetY);
      ctx.lineTo(splitX, py0 + ph);
      ctx.strokeStyle = PALETTE.slate;
      ctx.lineWidth = 1.2;
      ctx.stroke();
      ctx.setLineDash([]);

      // Weighted CDF (solid blue/red)
      if (showWeighted) {
        ctx.beginPath();
        conf.cdfPoints.forEach((p, idx) => {
          const cx = px0 + (p.s / maxS) * pw;
          const cy = py0 + (1 - p.weightedCdf) * ph;
          if (idx === 0) ctx.moveTo(cx, cy);
          else ctx.lineTo(cx, cy);
        });
        ctx.strokeStyle = conf.fallbackTriggered || !wqFinite ? PALETTE.red : PALETTE.blue;
        ctx.lineWidth = 2.1;
        ctx.stroke();
      }

      ctx.font = '500 8.5px ui-monospace, SFMono-Regular, Menlo, monospace';
      ctx.fillStyle = PALETTE.mute;
      ctx.textAlign = "right";
      ctx.fillText("1.0", px0 - 3, py0 + 6);
      ctx.fillText("0.0", px0 - 3, py0 + ph);
      ctx.textAlign = "center";
      ctx.fillText("Residual s = |y − f̂(x)|", px0 + pw * 0.5, py0 + ph + 12);
      ctx.restore();
    }

    // OOD Brake Banner when ESS < 30 (or Exchangeable certification in Step 3)
    drawPillLabel(
      ctx,
      showEssBanner
        ? conf.fallbackTriggered
          ? `ESS < 30: OOD BRAKE (${conf.ess.toFixed(1)})`
          : `CERTIFIED (ESS=${conf.ess.toFixed(1)} ≥ 30)`
        : `EXCHANGEABLE (${((1 - conf.alpha) * 100).toFixed(0)}% COV)`,
      cloudFrame.cx,
      cloudFrame.y + 12,
      {
        color: showEssBanner && conf.fallbackTriggered ? PALETTE.red : PALETTE.green,
        border: showEssBanner && conf.fallbackTriggered ? PALETTE.red : PALETTE.green,
        bg:
          showEssBanner && conf.fallbackTriggered
            ? "rgba(254, 242, 242, 0.96)"
            : "rgba(255, 255, 255, 0.94)",
        maxWidth: Math.max(110, cloudFrame.w - 12),
        bounds: { x: cloudFrame.x, y: cloudFrame.y, w: cloudFrame.w, h: cloudFrame.h }
      }
    );

    const handles = buildHandles(safe, state);
    for (const h of handles) {
      drawDragHandle(ctx, h, {
        accent: conf.fallbackTriggered ? PALETTE.red : PALETTE.blue,
        hovered: state.hoveredHandle === h.id,
        active: state.activeHandle === h.id,
        bounds: { x: cloudFrame.x, y: cloudFrame.y + 22, w: cloudFrame.w, h: Math.max(40, cloudFrame.h - 22) }
      });
    }
  },
  Inspector: Lab03Inspector
};
