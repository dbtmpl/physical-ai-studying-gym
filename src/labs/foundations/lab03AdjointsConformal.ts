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
      body: "Suppose you are shaping an aircraft wing with 1,000 adjustable surface knobs `θ` to minimize drag `J(u)`. How do you learn which way to turn all 1,000 knobs without re-running airflow 1,001 times? And later, once you deploy a fast neural surrogate, how do you build an honest alarm when a new flight test leaves past data? Right now on screen is a 6-station coupled physical wing/rod chain: blue bars show physical state `u₀..u₅` and orange ticks mark target loads `u*`.",
      callout: "Adjoint gradients solve all 1,000 sensitivities in 2 passes; conformal guardrails later certify when a surrogate can be trusted.",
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
      body: "In equilibrium `R(u, θ) = Au − b(θ) = 0`, matrix `A` couples neighboring stations `u₀..u₅`, while `b(θ)` is the force/shape input controlled by knobs `θ` (`R = 0` means physics is balanced). **Sensitivity** asks: if I nudge knob `θᵢ`, how much does total mismatch `J` change? Brute-force **Finite Differences** wiggle one knob at a time and re-solve the physics, so the red bottom Solve Cost bar climbs linearly as `|θ| + 1` solves.",
      callout: "Blue bars = physical states `u₀..u₅` along 6 coupled stations; red bar = brute-force Finite Difference solves (`|θ| + 1`).",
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
      body: "Instead of nudging 1,000 inputs individually, the **Adjoint Method** runs **one forward solve** for `u`, then sends **one backward sensitivity wave `λ`** (green arrows) from output objective `J` across all nodes at once (`λᵢ` answers how much `J` shifts if station `i`'s force balance is nudged by `+1`). Total compute stays fixed at **2 solves** (`O(1)` in `|θ|`), and **`|Adj − FD|`** near `1e-14` proves both methods compute the exact same slope.",
      callout: "Green Adjoint bar stays fixed at 2 solves for any `|θ|`, matching Finite Differences to machine precision (`~1e-14`).",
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
      body: "Real simulations also unroll across `T` time steps: saving every step on an autodiff tape overflows GPU memory, so **Revolve checkpointing** (previewed bottom-right) keeps only `log₂(T)` snapshots. Steps 1 and 2 test parameter scaling and adjoint checkpointing; then Step 3 switches to **Conformal Uncertainty Quantification (UQ)** to certify when a fast surrogate's predictions are safe.",
      callout: "Steps 1–2 master O(1) adjoint gradients and Revolve memory; Steps 3–4 build distribution-free Conformal UQ safety brakes.",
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
      body: "Starting from the 6-node PDE chain `u₀..u₅` (kept at 6 nodes for visual clarity), imagine optimizing a real wing or CAD mesh with hundreds of design knobs `|θ|` modeled in the bottom Solve Cost card. Finite differences estimate each sensitivity by nudging one knob at a time and re-running the solver. Raise **Parameter Dim `|θ|`** past `1024` and watch the red Finite Difference bar explode while the green Adjoint bar stays at 2.",
      tryPrompt: "Raise Parameter Dim |θ| up to ≥ 1024 and watch Finite Difference solve cost explode.",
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
        prompt: "Raise Parameter Dim |θ| ≥ 1024 to expose the O(|θ|) Finite Difference scaling wall.",
        check: (_sim, params) => Number(params.paramDim ?? 64) >= 1024,
        progressText: (_sim, params) => {
          const d = Math.round(Number(params.paramDim ?? 64));
          return `|θ|=${d} (target ≥ 1024) · FD Solves=${d + 1} vs Adjoint=2`;
        },
        insight:
          "Finite differences scale linearly with parameter count |θ|, whereas the adjoint cost stays flat at 2 solves."
      },
      takeaway:
        "Forward finite differences require one extra PDE solve for every single design parameter.",
      whyExplanation:
        "We evaluated gradient solve counts across parameter dimension `|θ|`. Cranking `|θ|` up made the Finite Difference solve bar skyrocket as `|θ| + 1` while the Adjoint bar stayed flat at `2` solves, proving brute-force perturbations cannot scale to high-dimensional CAD meshes.",
      camera: { scale: 1.10, nx: 0.45, ny: 0.65 },
      formalization: {
        label: "Formalize FD Scaling vs Reverse Memory",
        formula:
          "\\text{FD Cost} = |\\theta| + 1\\text{ solves}, \\qquad \\text{Naive AD VRAM} = \\mathcal{O}(T)",
        note: "Forward finite differences scale linearly in $|\\theta|$, while storing every intermediate state in naive autodiff scales linearly in horizon $T$ [@giles2000].",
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
          body: "In Step 1, the adjoint method fixed solve count at `2`, yet time-dependent rollouts of `T` steps create a memory problem. **Automatic differentiation (`AD Tape`)** records every intermediate step on a memory tape inside GPU video memory (**`VRAM`**), growing linearly as `O(T)`. **Revolve** saves only `log₂(T)` keyframes (**`ckpt`**) and replays short gaps during the backward pass, trading a modest **`2.4×`** forward-recompute factor to shrink memory from `O(T)` down to `O(log₂ T)`.",
          callout: "AD Tape = store all `T` steps in VRAM; Revolve = save `⌈log₂ T⌉` checkpoints (`ckpt`) with ~`2.4×` recompute.",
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
      body: "Now test both sensitivity and memory together on the 6-node chain. Raising **target load `u*₄`** increases mismatch at node 4, sending one backward **Lagrange multiplier `λ`** wave across coupled nodes `λ₀..λ₅` in a single adjoint solve (`Aᵀλ = −∂J/∂u`, keeping `|Adj − FD| ~ 1e-14`). Meanwhile, raise **Rollout Horizon `T` ≥ 320** to watch linear orange `AD Tape` VRAM outgrow logarithmic green `Revolve` checkpoint memory.",
      tryPrompt: "Raise Rollout Horizon T ≥ 320, drag u*₄ to watch λ₀..λ₅ update together, and answer the check.",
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
        prompt: "Raise Rollout Horizon T ≥ 320 to compare O(T) AD Tape VRAM against O(log₂ T) Revolve.",
        check: (_sim, params) => Number(params.horizonT ?? 120) >= 320,
        progressText: (_sim, params) => {
          const T = Math.round(Number(params.horizonT ?? 120));
          const s = computeAdjointScaling(Number(params.paramDim ?? 512), T);
          return `T=${T} (≥320) · Tape=${s.adTapeVramMB.toFixed(0)}MB vs Revolve=${s.adjointVramMB.toFixed(0)}MB (${s.revolveSnapshots} ckpt)`;
        },
        insight:
          "Adjoint sensitivities match finite differences to machine precision in 2 solves while Revolve keeps memory O(log₂ T)."
      },
      microCheck: {
        question:
          "For a PDE with 2,048 shape parameters, how many linear solves does the adjoint method need per gradient step?",
        options: [
          "Just 2 solves (1 forward state + 1 backward adjoint), independent of |θ|",
          "2,049 solves (one perturbed forward solve per parameter)",
          "O(log |θ|) Krylov restarts proportional to parameter dimension",
          "2,048 squared solves because every pair of parameters interacts"
        ],
        correctIndex: 0,
        hint: "Notice the adjoint equation only depends on ∂J/∂u at the output objective, never on how many parameters θ feed into the PDE.",
        explanation:
          "Because Aᵀλ = -∂J/∂u depends only on the scalar objective J, solving for λ once gives dJ/dθ for every parameter via a cheap inner product."
      },
      takeaway:
        "One forward and one backward adjoint pass compute all |θ| gradients simultaneously with O(log₂ T) Revolve memory.",
      whyExplanation:
        "We solved the adjoint state equation `Aᵀλ = −∂J/∂u` alongside Revolve checkpointing across horizon `T`. Raising `T` showed naive AD Tape VRAM growing linearly while Revolve stayed logarithmic (`ckpt`), and dragging `u*₄` confirmed one backward `λ` wave updates every node's sensitivity with `|Adj − FD| ~ 1e-14`.",
      camera: { scale: 1.05, nx: 0.52, ny: 0.52 },
      formalization: {
        label: "Formalize the Adjoint State Equation",
        formula:
          "A^T \\lambda = -\\frac{\\partial J}{\\partial u}, \\qquad \\frac{dJ}{d\\theta} = \\lambda^T \\frac{\\partial R}{\\partial \\theta}",
        note: "Introducing Lagrange multipliers $\\lambda$ for $R(u,\\theta) = Au - b(\\theta) = 0$ eliminates $du/d\\theta$ [@giles2000], and Revolve stores $\\lceil\\log_2 T\\rceil$ checkpoints.",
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
          body: "Steps 1 and 2 showed how engineers optimize physical designs rapidly with adjoint gradients. Teams often replace slow PDE solves with a fast neural surrogate, so before trusting it we need **UQ (Uncertainty Quantification)**: proving how large a prediction error could be without assuming Gaussian bell curves. On the canvas, each of the 120 blue dots is a past held-out calibration run where we know the surrogate's true error `s = |y − f̂(x)|` against the exact physics solver `y`.",
          callout: "Conformal prediction calibrates safety margins directly from 120 past held-out residuals `s = |y − f̂(x)|`.",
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
          body: "How does **Split Conformal Prediction** turn those 120 past errors into a guarantee? It sorts all residuals `s = |y − f̂(x)|` from smallest to largest in the **Sorted Residual CDF** chart (right/bottom) and draws a horizontal cutoff at target coverage `1 − α` (where `α` is the allowed miss rate, e.g., `α = 10%` gives `90%` coverage). Where the sorted gray curve crosses green `1 − α` sets the **quantile** safety margin **`τ̂_split`**, guaranteed whenever new runs match the calibration distribution (**exchangeability**, meaning test order does not matter).",
          callout: "Smaller miscoverage `α` raises the `1 − α` target line, pushing safety margin `τ̂_split` into the upper tail of past errors.",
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
      body: "On the canvas are the 120 blue calibration runs with draggable test point `x_test`, alongside the **Sorted Residual CDF** chart sorting all 120 true surrogate errors `s = |y − f̂(x)|`. Under **exchangeability**, every calibration dot receives equal weight. Lower **Miscoverage `α`** from `10%` down to `5%` or less (demanding **95% coverage**) and watch the green `1 − α` target rise so both `Split τ̂` and the CDF cutoff widen outward.",
      tryPrompt: "Tighten Miscoverage α ≤ 5% (95% coverage) to watch the Split Conformal band widen.",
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
        prompt: "Tighten Miscoverage α ≤ 5% (at least 95% target coverage).",
        check: (_sim, params) => Number(params.alpha ?? 0.1) <= 0.05,
        progressText: (sim, params) => {
          const conf = ensureConformal(sim, params);
          return `α=${Math.round(conf.alpha * 100)}% (target ≤ 5%) · Split τ̂=${conf.splitQuantile.toFixed(3)}`;
        },
        insight:
          "Demanding fewer allowed misses (smaller α) shifts the empirical quantile further into the residual tail."
      },
      takeaway:
        "Split conformal guarantees finite-sample coverage under exchangeability by taking the (1 - α) residual quantile.",
      whyExplanation:
        "We computed the empirical `(1 − α)` quantile of 120 held-out calibration residuals. Lowering `α` raised the green `1 − α` line on the Sorted Residual CDF, pushing `τ̂_split` further into the upper tail so at least 95% of exchangeable test runs fall inside the certified error band with no Gaussian assumption.",
      camera: { scale: 1.05, nx: 0.50, ny: 0.50 },
      formalization: {
        label: "Formalize Split Conformal Coverage",
        formula:
          "\\mathbb{P}\\!\\left(|Y - \\hat{f}(X)| \\le \\hat{\\tau}_{\\mathrm{split}}\\right) \\ge 1 - \\alpha",
        note: "With calibration residuals $s_i = |y_i - \\hat{f}(x_i)|$, the $\\lceil(n+1)(1-\\alpha)\\rceil$ order statistic guarantees distribution-free coverage under exchangeability [@vovk2005; @angelopoulos2021].",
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
          body: "Step 3 assumed new test inputs match the calibration cloud (**exchangeability**). Under **covariate shift**, a new input `x_test` moves **out-of-distribution (OOD)** away from the 120 blue dots. Weighted conformal prediction weights each past dot by closeness controlled by **Shift Kernel `σ`** (smaller `σ` decays neighbor weights faster with distance). **Kish ESS** (`(∑w)² / ∑w²`) counts effective nearby runs supporting `x_test`: when one edge dot dominates, `ESS` drops near `1` (`ESS < 30` triggers the red brake), and if the reserved test mass **`p_{n+1}`** exceeds `α`, the weighted bound snaps to **`+∞ ABSTAIN`** so the system hands back to an exact solver.",
          callout: "Watch distant blue dots shrink and fade as `x_test` leaves the cloud, collapsing Kish ESS and snapping `τ̂_w` to `+∞ ABSTAIN`.",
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
      body: "When a new test input `x_test` moves away from the 120 blue calibration runs (**covariate shift**), nearby runs thin out. **Kish Effective Sample Size (`ESS`)** counts how many weighted runs still support `x_test`, and **conformal miscoverage `α`** sets the allowed miss rate. Drag **`x_test`** outward (or raise **Test Shift `||x_test||`** and tune **Shift Kernel `σ`**) to watch distant dots fade and `ESS` collapse below `30`. Once reserved test-point probability mass **`p_{n+1} > α`**, no finite bound can certify `1 − α` coverage, triggering **`+∞ ABSTAIN`**.",
      tryPrompt: "Push Test Shift ||x_test|| outward (or drag x_test) until +∞ ABSTAIN triggers.",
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
        prompt: "Shift x_test outward until Weighted τ̂_w hits +∞ ABSTAIN (OOD guardrail brake).",
        check: (sim, params) =>
          !Number.isFinite(ensureConformal(sim, params).weightedQuantile),
        progressText: (sim, params) => {
          const conf = ensureConformal(sim, params);
          return `ESS=${conf.ess.toFixed(1)} · τ̂_w=${Number.isFinite(conf.weightedQuantile) ? conf.weightedQuantile.toFixed(3) : "+∞ ABSTAIN ✓"}`;
        },
        insight:
          "When test likelihood mass p_{n+1} exceeds α, no finite calibration quantile can certify safety, so the surrogate abstains."
      },
      takeaway:
        "Under severe covariate shift, weighted conformal prediction collapses ESS and abstains rather than guessing unsafely.",
      whyExplanation:
        "We evaluated likelihood-weighted conformal calibration under covariate shift. Moving `x_test` outside the calibration cloud starved neighbor weights (`σ`), collapsing Kish `ESS` until reserved test mass `p_{n+1}` exceeded `α` and forced `τ̂_w = +∞ ABSTAIN` so control safely hands back to an exact physics solver.",
      camera: { scale: 1.0, nx: 0.50, ny: 0.50 },
      formalization: {
        label: "Formalize Weighted Conformal & Kish ESS",
        formula:
          "\\mathrm{ESS} = \\frac{(\\sum_{i=1}^n w_i)^2}{\\sum_{i=1}^n w_i^2}, \\qquad p_{n+1}(x) > \\alpha \\implies \\hat{\\tau}_w = +\\infty",
        note: "Weighted exchangeability [@tibshirani2019] places mass $p_{n+1}$ at $+\\infty$, letting runtime guardrails [@jia2026conformal] fall back when $\\mathrm{ESS} < 30$ or $\\hat{\\tau}_w = +\\infty$.",
        citations: ["tibshirani2019", "jia2026conformal"]
      }
    }
  ],
  masteryQuiz: [
    {
      id: "quiz-03-fd-vs-adjoint",
      title: "When Adjoints Beat Finite Differences",
      question:
        "You have a wing simulation with **1 scalar drag objective `J`** and **2,000 shape parameters `θ`**. Why is the adjoint method vastly cheaper than finite differences?",
      options: [
        "Finite differences require 2,001 full PDE solves, whereas the adjoint needs just 1 forward and 1 backward solve",
        "Adjoints skip solving the forward PDE entirely and guess `u` from the target load",
        "Finite differences only work on 1D problems with fewer than 10 grid points",
        "Adjoints ignore how the boundary conditions depend on the shape parameters"
      ],
      correctIndex: 0,
      hint: "Compare the scaling law: `|θ| + 1` versus `2` solves.",
      explanation:
        "Forward finite differences scale linearly with the number of *inputs* (`|θ|`), whereas reverse-mode adjoints scale with the number of *outputs* (just 1 scalar drag `J`), delivering all 2,000 sensitivities in 2 linear solves.",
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
        "For a long time-dependent rollout of `T = 500` steps, what engineering tradeoff does **Revolve checkpointing** make compared to naive reverse-mode autodiff?",
      options: [
        "It uses 500 times more GPU memory in exchange for skipping the forward pass",
        "It slashes GPU VRAM from `O(T)` down to `O(log₂ T)` snapshots by recomputing short segments between checkpoints",
        "It replaces the PDE residual with a constant random guess during backpropagation",
        "It forces the simulation to run strictly forward in time with zero gradients"
      ],
      correctIndex: 1,
      hint: "Compare the orange Tape bar against the green Revolve bar when Horizon `T` grows large.",
      explanation:
        "Naive autodiff saves all `T` intermediate states in GPU memory (`O(T)` VRAM). Revolve stores only `⌈log₂ T⌉` checkpoints and recomputes missing sub-intervals during the backward sweep, trading modest extra compute for massive memory savings.",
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
        "In **Split Conformal Prediction**, what happens to the certified error radius `τ̂_split` when you lower allowed miscoverage **`α`** from `20%` down to `2%`?",
      options: [
        "The band shrinks dramatically because the model becomes more confident",
        "The band stays exactly unchanged because residuals are fixed",
        "The band widens into the upper residual tail so at least 98% of exchangeable cases fall inside",
        "The calibration cloud deletes the 18% largest errors before ranking"
      ],
      correctIndex: 2,
      hint: "Coverage target equals `1 − α`. Going from 80% coverage to 98% coverage means capturing more extreme past errors.",
      explanation:
        "Split conformal takes the `⌈(n + 1)(1 − α)⌉` order statistic of held-out residuals. Smaller `α` demands higher coverage (`1 − α`), pulling `τ̂_split` further into the tail of past errors without assuming Gaussian noise.",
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
        "Why does **Kish's Effective Sample Size (`ESS`)** collapse toward `1` when a new test point `x_test` moves far outside the calibration cloud?",
      options: [
        "The calibration dataset gets erased from disk when Test Shift ||x_test|| > 0.5",
        "Lowering `α` always forces `ESS` to equal zero",
        "Every calibration point receives identical weight `1 / n` regardless of distance",
        "Likelihood-ratio weighting concentrates almost all weight onto just one or two closest edge points"
      ],
      correctIndex: 3,
      hint: "Check `ESS = (∑w)² / ∑w²`: when one weight is `1.0` and 119 weights are near `0`, what does `ESS` equal?",
      explanation:
        "When `x_test` shifts far away, a single nearest neighbor dominates the importance weights `w_i`, causing `(∑w)² / ∑w²` to collapse toward `1`. That reveals we no longer have enough nearby evidence for reliable coverage.",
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
        "Under severe covariate shift (`p_{n+1} > α`), weighted conformal prediction outputs **`τ̂_w = +∞` (ABSTAIN)**. Why is that the safest behavior for a deployed physics surrogate?",
      options: [
        "It refuses to certify an unsupported guess and signals the system to fall back to an exact solver or safe controller",
        "It proves the true physical error at `x_test` is guaranteed to be zero",
        "It indicates the adjoint equation has converged to machine precision",
        "It tells the optimizer to increase the learning rate tenfold"
      ],
      correctIndex: 0,
      hint: "Think about the difference between claiming false confidence on an unseen wing shape versus honestly flagging lack of evidence.",
      explanation:
        "Weighted conformal theory places probability mass `p_{n+1}` at `+∞` for the unseen test point itself. When `p_{n+1} > α`, no finite bound from past data can guarantee `1 − α` coverage, so triggering an exact-solver fallback prevents silent failures.",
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
      id: "lagrangian-adjoint",
      title: "Lagrangian Derivation of the Adjoint Equation",
      category: "theory",
      markdown:
        "Define the augmented Lagrangian $\\mathcal{L}(u, \\theta, \\lambda) = J(u) + \\lambda^T R(u, \\theta)$. Differentiating with respect to $\\theta$ gives $\\frac{d\\mathcal{L}}{d\\theta} = (\\frac{\\partial J}{\\partial u} + \\lambda^T \\frac{\\partial R}{\\partial u})\\frac{du}{d\\theta} + \\lambda^T \\frac{\\partial R}{\\partial\\theta}$. Choosing $\\lambda$ to zero the bracket eliminates the expensive $\\frac{du}{d\\theta}$ Jacobian [@giles2000].",
      formula:
        "\\left(\\frac{\\partial R}{\\partial u}\\right)^T\\!\\lambda = -\\frac{\\partial J}{\\partial u}, \\qquad \\frac{dJ}{d\\theta} = \\lambda^T\\frac{\\partial R}{\\partial\\theta}",
      citations: ["giles2000"]
    },
    {
      id: "weighted-conformal-math",
      title: "Finite-Sample Exchangeability & Weighted Quantiles",
      category: "architecture",
      markdown:
        "Split Conformal [@vovk2005; @angelopoulos2021] relies on equal weights $1/(n+1)$. Under weighted exchangeability [@tibshirani2019], point masses are scaled by normalized likelihood ratios $p_i(x) = w(X_i) / (\\sum_j w(X_j) + w(x))$, placing $p_{n+1}(x)$ at $+\\infty$ so intervals naturally widen or become infinite when support vanishes.",
      formula:
        "\\hat{C}_w(x_{\\mathrm{test}}) = \\Big\\{y : |y - \\hat{f}(x_{\\mathrm{test}})| \\le \\mathrm{Quantile}_{1-\\alpha}\\!\\Big(\\sum_{i=1}^n p_i\\delta_{s_i} + p_{n+1}\\delta_{\\infty}\\Big)\\Big\\}",
      citations: ["vovk2005", "angelopoulos2021", "tibshirani2019"]
    },
    {
      id: "runtime-guardrails-systems",
      title: "Runtime Guardrails in CFD & Robotics",
      category: "systems",
      markdown:
        "Conformalized neural CFD surrogates [@jia2026conformal] monitor Kish ESS in latent/geometric feature space at runtime. While $\\mathrm{ESS} \\ge 30$, the fast surrogate serves predictions with calibrated uncertainty tubes; once $\\mathrm{ESS} < 30$, the router hands control back to an exact classical solver or conservative fallback policy.",
      formula:
        "\\mathrm{ESS} = \\frac{(\\sum_{i=1}^{N} w_i)^2}{\\sum_{i=1}^{N} w_i^2} < 30 \\implies \\text{Trigger Exact Solver / Safe Fallback}",
      citations: ["jia2026conformal"]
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
