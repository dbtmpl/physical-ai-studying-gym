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
      id: "intro-0-overview",
      kicker: "Big Picture",
      title: "Overview: Adjoints & UQ",
      body: "Imagine sculpting a commercial aircraft wing whose curved skin is controlled by `1,000` adjustable shape knobs $\\theta$ to cut aerodynamic drag $J(u)$. Every time you test one candidate wing, a physics solver must run from scratch to compute the airflow state $u$. How can you learn which way to turn all `1,000` knobs at once without paying for `1,001` expensive simulations?",
      callout: "O(1) PDE-constrained sensitivities via the adjoint state equation and finite-sample distribution-free safety envelopes under covariate shift.",
      camera: { scale: 1.01 }
    },
    {
      id: "intro-1-hook",
      kicker: "Design Sensitivity & UQ",
      title: "How Do You Tune 1,000 Wing Knobs Without 1,001 Runs?",
      body: "In this lab, you will explore two essential tools for trustworthy Physical AI: computing thousands of design gradients in just `2` passes, and wrapping fast neural surrogates in honest, distribution-free safety alarms. On screen right now is a clean 6-station coupled physical chain, like six connected sections of a heated rod or flexing wing spar. Each blue bar shows the solved physical state $u_0 \\dots u_5$ at its station, while orange horizontal ticks mark the target load profile $u^*$.\n\nNext, we see why the naive way of tuning knobs hits an impossible scaling wall.",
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
      body: "Slide 1 introduced the 6-station coupled chain on screen. Because neighboring stations push and pull on one another, the whole structure settles into equilibrium where force balance holds everywhere. Writing that balance compactly gives $R(u, \\theta) = A u - b(\\theta) = 0$. Here $A$ is the coupling matrix linking adjacent stations, $b(\\theta)$ is the external load set by knobs $\\theta$, and $R = 0$ means physics is satisfied.\n\nTo improve the design, we need **sensitivity** $dJ / d\\theta_i$: how much total mismatch $J$ shifts when you nudge knob $\\theta_i$. The naive approach you might try first is **Finite Differences**: wiggle one knob slightly, re-solve the entire physics equation from scratch, and measure the change.\n\nLook at the red Solve Cost bar at the bottom. As a quick gut check, `10` knobs need `11` runs (`1` baseline plus `10` wiggles), and `512` knobs need `513` runs ($|\\theta| + 1$). High-resolution CAD optimization becomes impossibly slow. Next, we reverse the calculation so all sensitivities arrive in one single backward wave.",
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
      body: "Slide 2 showed that wiggling knobs one by one scales linearly with $|\\theta|$. How do we break that wall? Notice that we only care about *one* scalar score $J$ (total drag or mismatch), not how every single knob perturbs every single node.\n\nInstead of pushing perturbations forward from every knob, we run **one forward solve** for the blue states $u$, then send **one backward sensitivity wave** $\\lambda$ (shown by the green leftward arrows) across all stations at once. That backward wave solves a single transpose system, $A^\\top \\lambda = -\\partial J / \\partial u$, called the **Adjoint Method**. Each value $\\lambda_i$ tells you how much $J$ shifts if station $i$'s force balance is nudged by `+1`.\n\nOnce you have $\\lambda$, one fast dot product $dJ/d\\theta = \\lambda^\\top (\\partial R/\\partial\\theta)$ produces all `1,024` gradients together. Look at the HUD and bottom card: total solve cost stays frozen at **2 solves** ($O(1)$ in $|\\theta|$), and $|\\text{Adj} - \\text{FD}| \\sim 10^{-14}$ confirms machine precision. Next, we see how long time rollouts keep GPU memory from overflowing.",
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
      kicker: "Checkpointing & Safety",
      title: "Memory Checkpointing for Long Rollouts, Then Safety Bounds",
      body: "Slide 3 showed how one backward adjoint wave computes thousands of sensitivities in just `2` solves. Real simulations also march forward across $T$ time steps, creating a hidden memory trap. Saving every single intermediate frame on an automatic-differentiation tape consumes $O(T)$ GPU video memory (**VRAM**) and quickly overflows on long rollouts.\n\nLook at the bottom-right **Revolve** card. Instead of saving all `320` frames, Revolve keeps only $\\lceil\\log_2 T\\rceil$ periodic keyframes and quickly replays short gaps during the backward pass. That keeps VRAM logarithmic while preserving exact gradients.\n\nFast optimization is only half of trustworthy Physical AI. Once teams accelerate design loops with neural surrogates, they still need distribution-free **Conformal Uncertainty Quantification (UQ)** to bound prediction error and trip a safety brake whenever a new query drifts out-of-distribution. Next, you will put adjoint scaling, Revolve checkpointing, and conformal guardrails to the test.",
      callout: "Revolve cuts rollout VRAM from $O(T)$ to $O(\\log_2 T)$; Conformal UQ later wraps fast surrogates in distribution-free safety brakes.",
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
      body: "On screen is our 6-node coupled physical chain $u_0 \\dots u_5$ (kept at 6 stations so every state bar stays easy to read), paired with the bottom **Solve Cost** card tracking how gradient computation scales with design dimension $|\\theta|$. At the starting baseline ($|\\theta| = 64$), brute-force **Finite Differences** require `65` solves, which can still appear manageable.\n\nA colleague conjectures that adjoint solve count must also grow noticeably once a realistic CAD surface mesh exceeds a thousand independent shape parameters. Put that conjecture to the test by exploring the thousand-parameter design regime and comparing how the red Finite Difference solve counter and the green Adjoint counter each respond.",
      tryPrompt: "Test the colleague's scaling claim in the thousand-parameter CAD regime and compare how Finite Difference and Adjoint solve counts respond.",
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
        prompt: "Explore the thousand-parameter CAD design regime to contrast linear Finite Difference solve growth against constant Adjoint cost.",
        hint: "For a single scalar objective $J$, how many PDE solves does finite differencing require as design dimension $|\\theta|$ grows past a thousand, and why does the adjoint solve count stay unchanged?",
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
        "You just refuted the colleague's claim and exposed the bottleneck of forward-mode sensitivity analysis. Because finite differences perturb one shape parameter at a time and re-solve the entire coupled system, solve count grows strictly linearly as $|\\theta| + 1$. In contrast, the adjoint method scales with the number of scalar objectives (`1` drag metric) rather than the number of inputs, holding total cost at `2` passes even past a thousand parameters.",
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
          body: "In Step 1, the adjoint method collapsed solve count from $|\\theta| + 1$ down to `2`. Yet when a simulation evolves over $T$ time steps, the backward sensitivity wave needs the forward states in reverse order. The naive approach, **automatic differentiation (`AD Tape`)**, stores every single forward frame in GPU video memory (**VRAM**). Memory balloons linearly as $O(T)$ and crashes on long fluid or crash rollouts.\n\nHow do we trade a little extra compute for massive memory savings? Instead of saving all $T$ frames, **Revolve checkpointing** keeps only $\\lceil\\log_2 T\\rceil$ sparse keyframes (**`ckpt`**) in VRAM and replays short forward gaps between them during the backward sweep. As a gut check, for `T = 320` steps, $\\lceil\\log_2 320\\rceil = 9$ keyframes replace `320` stored frames, shrinking memory from linear $O(T)$ to logarithmic $O(\\log_2 T)$ for roughly `2.4x` forward work. Next, you will watch both the live backward wave $\\lambda$ and Revolve memory scaling together.",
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
      body: "On our 6-node chain right now, dragging the orange **target load** handle $u^*_4$ changes station `4`'s mismatch and sends one backward **Lagrange multiplier** wave $\\lambda_0 \\dots \\lambda_5$ leftward via $A^\\top \\lambda = -\\partial J / \\partial u$, matching finite differences to `~1e-14`. At the starting short horizon (`T = 120`), orange `AD Tape` VRAM and green `Revolve` VRAM sit relatively close together.\n\nAn engineer claims that storing every forward frame on a naive autodiff tape remains nearly as memory-efficient as binomial checkpointing even on long unsteady simulations. Test that claim in the multi-hundred-step rollout regime while probing $u^*_4$, then answer the concept check.",
      tryPrompt: "Test the autodiff-tape memory claim in a long multi-hundred-step rollout regime, probe target load u*₄ to watch λ₀..λ₅ update together, and answer the check.",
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
        prompt: "Reach a long unsteady rollout regime where linear O(T) AD Tape VRAM dramatically exceeds logarithmic O(log₂ T) Revolve checkpointing.",
        hint: "Because naive AD Tape memory scales linearly with horizon $T$ while Revolve stores only $\\lceil\\log_2 T\\rceil$ checkpoints, how does the gap between the orange and green VRAM bars grow as $T$ enters the multi-hundred-step regime?",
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
        hint: "Does the right-hand side $-\\partial J / \\partial u$ of the adjoint system $A^\\top \\lambda = -\\partial J / \\partial u$ depend on the number of input knobs $|\\theta|$ or only on the number of scalar objectives?",
        explanation:
          "Because the adjoint system $A^\\top \\lambda = -\\partial J / \\partial u$ is driven only by the single scalar objective $J$, solving it once produces the multiplier vector $\\lambda$, which yields every component of $dJ / d\\theta$ via one fast inner product."
      },
      takeaway:
        "One forward pass and one backward adjoint pass compute all $|\\theta|$ sensitivities together while Revolve keeps rollout VRAM at $O(\\log_2 T)$.",
      whyExplanation:
        "You just refuted the tape-memory claim and observed both pillars of scalable differentiable physics: reverse-mode adjoint sensitivity and binomial checkpointing. Solving $A^\\top \\lambda = -\\partial J / \\partial u$ propagated station `4`'s mismatch backward across the coupled chain in a single pass matching finite differences to `1e-14`, while growing $T$ drove naive AD Tape memory linearly upward as Revolve held VRAM logarithmic with only a handful of keyframes.",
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
          body: "Steps 1 and 2 showed how adjoint gradients optimize physical designs rapidly. To go even faster, teams often replace slow PDE solvers with a neural surrogate $\\hat{f}(x)$. Before trusting that neural prediction on a real wing or robot, we need **Uncertainty Quantification (UQ)**: a rigorous guarantee on how big the prediction error can be, without blindly assuming errors follow a clean Gaussian bell curve.\n\nOn screen now, we switch to the **Conformal UQ** view. Each of the `120` blue dots is a past held-out calibration run where we ran the exact physics solver $y$ and measured the surrogate's true absolute error, called its **nonconformity residual** $s_i = |y_i - \\hat{f}(x_i)|$. Notice the draggable test query $x_{\\text{test}}$ sitting inside the cloud. Next, we turn those `120` measured errors into a mathematically certified safety radius.",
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
          body: "Bridge 1 introduced `120` held-out calibration runs with known true errors $s_i = |y_i - \\hat{f}(x_i)|$. How does **Split Conformal Prediction** turn those past errors into a rock-solid guarantee for a brand-new input? It sorts all `120` errors from smallest to largest to draw the gray **Sorted Residual CDF** (cumulative distribution curve) on the panel.\n\nNext, pick an allowed miss rate called **miscoverage** $\\alpha$. For example, $\\alpha = 10\\%$ sets a target coverage of $1 - \\alpha = 90\\%$, shown by the dashed green horizontal line. Where the gray sorted curve crosses that green line sets the empirical **quantile** radius $\\hat{\\tau}_{\\text{split}}$.\n\nHere is the magic: as long as the new test run looks like a random draw from the same distribution as the calibration cloud (**exchangeability**, meaning shuffling their order changes nothing), the true physical answer is guaranteed to fall within $\\pm\\hat{\\tau}_{\\text{split}}$ at least $1 - \\alpha$ of the time. Next, you will tighten that reliability target yourself.",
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
      body: "On screen are `120` blue held-out calibration runs alongside the **Sorted Residual CDF** sorting every past surrogate error $s_i = |y_i - \\hat{f}(x_i)|$. Under **exchangeability**, every calibration point carries equal weight `1/120`, and the starting `10%` miscoverage rate certifies `90%` finite-sample coverage.\n\nA product manager wants to deploy this surrogate in a safety-critical flight loop requiring at least **`95%` certified finite-sample coverage**, claiming that demanding stricter reliability will shrink the certified error radius $\\hat{\\tau}_{\\text{split}}$. Put their claim to the test by configuring the calibration for at least `95%` coverage and checking which way the error band actually moves.",
      tryPrompt: "Test the product manager's claim by achieving at least `95%` certified finite-sample coverage and observing how $\\hat{\\tau}_{\\text{split}}$ responds.",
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
        prompt: "Achieve a high-reliability Split Conformal calibration with at least `95%` certified finite-sample coverage.",
        hint: "If target coverage equals $1 - \\alpha$, what allowed miss rate $\\alpha$ achieves `95%` coverage, and does lifting the $1 - \\alpha$ threshold on the sorted residual CDF widen or narrow $\\hat{\\tau}_{\\text{split}}$?",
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
        "You just refuted the product manager's claim and observed the core coverage-versus-width tradeoff on the empirical residual CDF. Reducing allowed miscoverage $\\alpha$ lifted the green $1 - \\alpha$ horizontal line, pulling $\\hat{\\tau}_{\\text{split}}$ further right into the upper tail of sorted residuals so at least `95%` of exchangeable future queries fall inside the certified interval without any Gaussian error assumption.",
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
          title: "Leaving the Cloud: Shift Kernel σ, Kish ESS & pₙ₊₁ Abstention",
          body: "Step 3's split conformal guarantee relied on **exchangeability**: the new test input looked just like the `120` blue calibration dots. In real engineering, flight envelopes shift and new geometries move **out-of-distribution (OOD)**, a regime called **covariate shift**. When $x_{\\text{test}}$ drifts away from the cloud, giving equal weight to `120` distant past runs silently breaks the safety guarantee.\n\n**Weighted conformal prediction** fixes this by weighting each past dot according to how close it lies to $x_{\\text{test}}$, controlled by **Shift Kernel** width $\\sigma$ (smaller $\\sigma$ fades distant dots faster). To count how many nearby runs still support our query, we compute **Kish Effective Sample Size (`ESS`)**, $(\\sum w_i)^2 / \\sum w_i^2$. As a gut check, `120` equal weights give `ESS = 120`, while `1` lonely edge dot dominating the rest collapses `ESS` toward `1` (tripping the red brake below `30`).\n\nBetter still, weighted conformal reserves probability mass $p_{n+1}$ at $+\\infty$ for the unseen test point itself. Once $p_{n+1} > \\alpha$, the certified radius snaps to **`+∞ ABSTAIN`**, telling the system to hand control back to an exact physics solver. Next, trigger that safety brake yourself.",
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
      body: "Right now, the test query $x_{\\text{test}}$ sits close to the center of the `120` blue calibration runs, so plenty of nearby evidence keeps Kish **ESS** healthy and the weighted conformal band $\\hat{\\tau}_w$ finite and narrow.\n\nA skeptical engineer claims that weighted conformal prediction can always issue a finite certified error bar for any test query simply by enlarging the interval slightly. Falsify that claim directly: find an out-of-distribution regime where local calibration support collapses and the weighted conformal guardrail refuses any finite bound (`+∞ ABSTAIN`).",
      tryPrompt: "Falsify the always-finite-bound claim by finding an out-of-distribution regime where weighted conformal calibration triggers `+∞ ABSTAIN`.",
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
        prompt: "Find a severe covariate-shift regime where no finite calibration bound can certify safety and the guardrail snaps to `+∞ ABSTAIN`.",
        hint: "As a test query moves far outside the calibration cloud (or as the shift kernel localizes more tightly), what happens to the reserved test probability mass $p_{n+1}$ relative to allowed miscoverage $\\alpha$?",
        check: (sim, params) =>
          !Number.isFinite(ensureConformal(sim, params).weightedQuantile),
        progressText: (sim, params) => {
          const conf = ensureConformal(sim, params);
          return `ESS=${conf.ess.toFixed(1)} · Weighted τ̂_w=${Number.isFinite(conf.weightedQuantile) ? conf.weightedQuantile.toFixed(3) : "+∞ ABSTAIN"}`;
        },
        insight:
          "Once reserved test likelihood mass $p_{n+1}$ exceeds allowed miscoverage $\\alpha$, no finite residual quantile can certify coverage, so the guardrail abstains."
      },
      takeaway:
        "Under severe covariate shift, weighted conformal prediction collapses Kish ESS and triggers $+\\infty$ abstention rather than issuing unsafe guesses.",
      whyExplanation:
        "You just refuted the always-finite-bound claim and triggered a certified out-of-distribution safety brake. Moving $x_{\\text{test}}$ far from the calibration cloud starved neighbor likelihood weights, collapsing Kish ESS and pushing the weighted empirical CDF ceiling below $1 - \\alpha$. Because reserved test mass $p_{n+1}$ exceeded $\\alpha$, weighted conformal prediction refused to fabricate a finite error bar and snapped to $+\\infty$ abstention so control hands back to an exact solver.",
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
      title: "When Forward Beats Reverse (and Vice Versa)",
      question:
        "Suppose an engineering task flips from optimizing `1` scalar drag objective over `2,000` CAD knobs to computing the full sensitivity Jacobian of `2,000` sensor outputs with respect to just `3` actuator inputs. A teammate insists reverse-mode adjoints are still orders of magnitude faster than forward sensitivities. What is the flaw in their claim?",
      options: [
        "Reverse-mode adjoints scale with output count $m$ (`2,000` backward solves), whereas forward sensitivities scale with input count $p$ (`3` forward tangent solves), so forward mode wins whenever $p \\ll m$.",
        "Adjoints cannot differentiate through coupled linear systems once the number of actuators drops below `10`.",
        "Forward finite differences always require `2,001` PDE solves regardless of how few inputs exist.",
        "Both forward and reverse modes cost exactly `2` PDE solves for any input dimension $p$ and output dimension $m$."
      ],
      correctIndex: 0,
      hint: "Compare forward-mode cost $O(p)$ against reverse-mode adjoint cost $O(m)$ when input dimension is $p = 3$ and output dimension is $m = 2,000$?",
      explanation:
        "Forward sensitivities (tangent linear or finite differences) require $O(p)$ solves while reverse-mode adjoints require $O(m)$ solves. Adjoints dominate shape optimization because $p \\gg m$ (`2,000` knobs, `1` scalar drag), but forward mode wins decisively when $p = 3 \\ll m = 2,000$.",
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
      title: "Horizon Scaling in Revolve Checkpointing",
      question:
        "Doubling an unsteady fluid rollout from $T = 250$ to $T = 500$ time steps doubles naive `AD Tape` VRAM. Under logarithmic **Revolve checkpointing** ($\\lceil\\log_2 T\\rceil$ snapshots), how does VRAM change and what engineering price do you pay?",
      options: [
        "Revolve VRAM also doubles, while total forward compute drops in half.",
        "Revolve needs only `1` additional checkpoint snapshot (logarithmic $O(\\log_2 T)$ VRAM), trading modest extra forward recomputation (`~2-3x`) between keyframes.",
        "Revolve requires zero GPU memory by discarding all forward states and approximating gradients via finite differences.",
        "Revolve freezes parameter gradients after step `250` so memory stays constant with zero recomputation."
      ],
      correctIndex: 1,
      hint: "By how much does $\\lceil\\log_2 T\\rceil$ increase when horizon $T$ doubles from `250` to `500`, and how does the backward pass recover unstored states between checkpoints?",
      explanation:
        "Because $\\log_2(2T) = \\log_2(T) + 1$, doubling a rollout horizon adds just one extra stored keyframe under Revolve. In exchange for cutting VRAM from $O(T)$ to $O(\\log_2 T)$, the solver replays short forward segments between checkpoints during backpropagation.",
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
      title: "Miscoverage α and Certified Band Width",
      question:
        "A colleague tightens allowed miscoverage $\\alpha$ from `20%` down to `2%` on `120` held-out calibration runs and predicts that the certified radius $\\hat{\\tau}_{\\text{split}}$ will shrink because the model is held to a stricter standard. What is the flaw in their prediction?",
      options: [
        "Tightening $\\alpha$ retrains the surrogate weights online, shrinking residuals before taking the quantile.",
        "The certified radius stays completely unchanged because the `120` held-out residuals did not move.",
        "Raising target coverage $1 - \\alpha$ from `80%` to `98%` pulls the order statistic deeper into the upper error tail, widening $\\hat{\\tau}_{\\text{split}}$.",
        "Split conformal discards the largest `18%` of calibration residuals whenever $\\alpha$ drops below `5%`."
      ],
      correctIndex: 2,
      hint: "On a monotonically increasing Sorted Residual CDF, what happens to the horizontal crossing point $\\hat{\\tau}_{\\text{split}}$ when target coverage $1 - \\alpha$ rises from `0.80` to `0.98`?",
      explanation:
        "Split conformal selects the $\\lceil(n + 1)(1 - \\alpha)\\rceil$ order statistic of untouched calibration residuals. Raising $1 - \\alpha$ from `80%` to `98%` demands covering almost every past error, which strictly widens $\\hat{\\tau}_{\\text{split}}$ into the upper tail.",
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
      title: "Evaluating Kish ESS Under Covariate Shift",
      question:
        "Out of `120` calibration runs, severe covariate shift leaves one nearest boundary point with weight $w_1 = 1.0$ and the other `119` runs with $w_i \\approx 0$. What value does **Kish ESS** $= (\\sum w_i)^2 / \\sum w_i^2$ report, and why does it trip the safety brake?",
      options: [
        "It stays near `120` because all `120` calibration runs remain stored in memory.",
        "It drops to `0` because the numerator $(\\sum w_i)^2$ vanishes whenever one weight dominates.",
        "It equals `1 / 120`, meaning every calibration point now receives uniform weight.",
        "It collapses to `1.0`, warning that effectively only a single calibration point supports the query so local error bounds are unreliable."
      ],
      correctIndex: 3,
      hint: "Plug $w_1 = 1$ and $w_2 = \\dots = w_{120} = 0$ into $(\\sum w_i)^2 / \\sum w_i^2$: what number emerges, and how many independent neighbors does it represent?",
      explanation:
        "When a single point carries weight `1` and all others are near `0`, $(\\sum w_i)^2 / \\sum w_i^2 = 1^2 / 1^2 = 1.0$. Even with `120` stored points, an ESS near `1` proves local evidence is exhausted and triggers fallback below the guardrail threshold (`ESS < 30`).",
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
        "Under severe covariate shift ($p_{n+1} > \\alpha$), a deployed neural CFD surrogate outputs **`τ̂_w = +∞` (ABSTAIN)**. A software engineer opens a bug ticket to clamp $\\hat{\\tau}_w$ to the largest finite calibration error instead. Why would clamping break the system's safety guarantee?",
      options: [
        "Clamping fabricates an uncertified finite bound on unsupported out-of-distribution inputs, defeating the `+∞` abstention signal that routes control back to an exact physics solver.",
        "Clamping drives the backward adjoint gradient error above `1e-14` during forward inference.",
        "Clamping shrinks Kish ESS further by setting all calibration weights to zero.",
        "Clamping forces miscoverage $\\alpha$ to exceed `1.0`, making the empirical CDF decrease."
      ],
      correctIndex: 0,
      hint: "If reserved probability mass $p_{n+1}$ at $+\\infty$ already exceeds allowed miscoverage $\\alpha$, can any finite residual from past calibration data still certify $1 - \\alpha$ coverage?",
      explanation:
        "Weighted conformal prediction places probability mass $p_{n+1}$ at $+\\infty$ for the unseen test query. Once $p_{n+1} > \\alpha$, the weighted CDF never reaches $1 - \\alpha$ at any finite residual, so returning `+∞ ABSTAIN` is the exact mathematical mechanism that prevents silent OOD extrapolation and triggers exact-solver fallback.",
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
      slideIds: ["intro-0-overview", "intro-1-hook"],
      title: "PDE-Constrained KKT Optimality & Surrogate Risk",
      category: "theory",
      markdown:
        "Engineering inverse design minimizes a scalar functional $J(u(\\theta), \\theta)$ subject to the state constraint $R(u, \\theta) = 0$ [@giles2000]. First-order Karush-Kuhn-Tucker (KKT) stationarity of $\\mathcal{L}(u, \\theta, \\lambda) = J + \\lambda^\\top R$ couples three equations: primal feasibility ($R = 0$), dual adjoint feasibility ($(\\partial_u R)^\\top\\lambda = -\\partial_u J$), and reduced-gradient optimality ($\\partial_\\theta J + \\lambda^\\top \\partial_\\theta R = 0$). Modern pipelines accelerate this reduced-space search with derivative-informed neural operators [@shapedino2026] paired with conformal uncertainty envelopes to guard against out-of-distribution extrapolations.",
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
      title: "Trust-Region Surrogate Optimization With Conformal Guardrails",
      category: "systems",
      markdown:
        "Fast optimization and reliable deployment form a closed-loop trust-region architecture: adjoint differentiation delivers $O(1)$ reduced gradients for high-dimensional design updates [@giles2000], while split and weighted conformal prediction certify finite-sample error bounds around any black-box surrogate without Gaussian assumptions [@angelopoulos2021]. Whenever an optimization step pushes $\\theta$ into an under-sampled regime where conformal radius widens or abstains, the outer trust-region controller invokes the exact PDE solver and appends the new run to the calibration bank.",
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
