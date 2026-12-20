import React from "react";
import {
  PALETTE,
  clamp,
  drawArrow,
  drawDragHandle,
  drawPanelFrame,
  drawPillLabel,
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

function getConformalViewport(safe: SafeRect): CloudViewport {
  const fx = safe.x + 16 + 12;
  const fy = safe.y + 16 + 36;
  const fw = Math.max(20, safe.w - 32 - 24);
  const fh = Math.max(20, safe.h - 32 - 36 - 12);
  const availW = Math.max(100, fw - 24);
  const availH = Math.max(100, fh - 56);
  const scale = Math.min(availW / CLOUD_W, availH / CLOUD_H);
  const w = CLOUD_W * scale;
  const h = CLOUD_H * scale;
  const x0 = fx + (fw - w) * 0.5;
  const y0 = fy + 8 + (fh - 52 - h) * 0.5;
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

function getAdjointNodeLayout(safe: SafeRect): {
  nodePositions: Vec2[];
  baseY: number;
  scaleY: number;
} {
  const fx = safe.x + 16 + 12;
  const fy = safe.y + 16 + 36;
  const fw = Math.max(20, safe.w - 32 - 24);
  const fh = Math.max(20, safe.h - 32 - 36 - 12);
  const topH = fh * 0.58;
  const baseY = fy + topH * 0.72;
  const scaleY = topH * 0.32;
  const padX = Math.max(36, fw * 0.09);
  const spanX = Math.max(80, fw - padX * 2);
  const nodePositions: Vec2[] = [];
  for (let i = 0; i < 6; i++) {
    nodePositions.push({
      x: fx + padX + (i / 5) * spanX,
      y: baseY
    });
  }
  return { nodePositions, baseY, scaleY };
}

function buildHandles(safe: SafeRect, state: LabRenderState<Lab03Sim>): DragHandle[] {
  const mode = String(state.params.mode ?? "adjoint");
  if (mode === "conformal") {
    const vp = getConformalViewport(safe);
    const pt = cloudToPx(vp, state.sim.testX, state.sim.testY);
    const all: DragHandle[] = [
      { id: "testPoint", x: pt.x, y: pt.y, radius: 9, label: "x_test" }
    ];
    return all.filter((h) => isHandleFocused(state, h.id));
  }
  const layout = getAdjointNodeLayout(safe);
  const node = layout.nodePositions[state.sim.targetNodeIdx];
  const handleY = clamp(
    layout.baseY - state.sim.targetLoad * layout.scaleY,
    safe.y + 58,
    layout.baseY - 12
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
      title: "Two Big Questions: How to Improve Fast, and When to Trust",
      body: "On screen, the 6 blue bars represent a coupled physical rod or wing chain and the bottom bars compare gradient solve counts. Suppose you are designing an aircraft wing with 1,000 adjustable surface knobs `θ` to minimize drag `J(u)`. How do you know which direction to turn all 1,000 knobs without running 1,001 separate airflow simulations? And once you deploy a fast neural surrogate trained on past runs, how do you build an honest safety alarm that knows when a new flight condition is too unfamiliar to trust?",
      callout: "Adjoint gradients compute all sensitivities in 2 passes; conformal guardrails raise an alarm under distribution shift.",
      presetPatch: {
        mode: "adjoint",
        paramDim: 512,
        horizonT: 180,
        alpha: 0.1,
        sigmaShift: 0.38,
        testShift: 0.0
      },
      visibleLayers: ["chain", "adjoint_pulse"],
      focusHandles: [],
      hudIndices: [],
      autoPlay: true,
      camera: { scale: 1.12, nx: 0.50, ny: 0.44 }
    },
    {
      id: "intro-2-chain",
      kicker: "Visual Guide: Coupled Physics",
      title: "Reading the 6-Node Chain and Finite-Difference Wall",
      body: "Think of the 6 blue bars as temperatures (or displacements) along 6 coupled stations in a physical rod or wing section `u₁..u₆`; orange markers show the desired target loads. **Sensitivity** means asking: 'If I nudge input knob `θᵢ` slightly, how much does final error `J` change?' Brute-force **Finite Differences** wiggle one knob at a time and re-solve the physics, so the red bottom bar grows linearly as `|θ| + 1` solves.",
      callout: "Blue bars = physical states across 6 coupled nodes; red bar = brute-force Finite Difference solves (`|θ| + 1`).",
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
      title: "One Backward Wave Finds Every Gradient (Plus Revolve Memory)",
      body: "Instead of nudging 1,000 inputs one by one, the **Adjoint Method** runs **one forward simulation** to compute the state `u`, then sends **one backward sensitivity signal `λ`** (green arrows) from the single scalar objective `J` back through the chain to every knob at once. That fixes compute cost at **2 solves**, no matter how large `|θ|` grows! For time-dependent simulations of `T` steps, **Revolve checkpointing** saves only `log₂(T)` snapshots so GPU memory stays tiny instead of storing every step.",
      callout: "Green Adjoint bar stays fixed at 2 solves for any `|θ|`. Revolve keeps memory logarithmic in horizon `T`.",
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
      camera: { scale: 1.06, nx: 0.50, ny: 0.54 }
    },
    {
      id: "intro-4-conformal",
      kicker: "Uncertainty Quantification",
      title: "Calibration Clouds and Out-of-Distribution (OOD) Safety Brakes",
      body: "The second half of this lab switches from design gradients to **UQ (Uncertainty Quantification)**: proving how large a surrogate's error might be. Blue dots represent 120 past test runs where we already know the true physics error. **Conformal Prediction** sets a guaranteed safety margin `τ̂` that covers at least `1 − α` of new cases. When a new test point `x_test` slides far outside the blue cloud (**covariate shift / OOD**), nearby evidence evaporates, **Kish's Effective Sample Size (ESS)** collapses, and the guardrail turns red.",
      callout: "When `ESS` drops below 30 or `τ̂_w` reaches `+∞`, the surrogate abstains and hands control to an exact solver.",
      presetPatch: {
        mode: "conformal",
        paramDim: 512,
        horizonT: 180,
        alpha: 0.1,
        sigmaShift: 0.32,
        testShift: 0.96
      },
      visibleLayers: ["cloud", "split_band", "weighted_band", "ess_banner"],
      focusHandles: [],
      hudIndices: [0, 4],
      autoPlay: false,
      camera: { scale: 1.14, nx: 0.50, ny: 0.48 }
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
      body: "Starting from the 6-node PDE chain in our visual guide, imagine optimizing a wing shape or CAD mesh with hundreds of design parameters |θ|. Finite differences estimate each sensitivity by nudging one parameter at a time and re-running the full solver. Compare the blue state bars above with the bottom red bar, which climbs linearly with |θ|.",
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
        "Cranking up the parameter dimension made the Finite Difference solve bar skyrocket while the Adjoint bar stayed flat at two solves. Because real engineering meshes and inverse-design problems have thousands to millions of parameters, brute-force perturbations cannot scale.",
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
      body: "Step 1 showed that perturbing parameters individually hits a compute wall as |θ| grows. The adjoint method solves one backward sensitivity pass for **Lagrange multipliers λ** (weights measuring how strongly final error J reacts to a tiny push at each station) to get every gradient at once. For time rollouts, naive autodiff **Tape** stores every step like a full video (linear O(T) VRAM), whereas **Revolve** saves only log₂(T) keyframes and replays short gaps. Raise T ≥ 320 and compare both bars.",
      tryPrompt: "Raise Rollout Horizon T ≥ 320, drag u*₄, and answer the concept check.",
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
        prompt: "Raise Rollout Horizon T ≥ 320 to compare O(T) Tape VRAM against O(log₂ T) Revolve.",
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
        "Raising the rollout horizon showed that storing every intermediate state in naive autodiff blows up VRAM linearly, whereas Revolve checkpointing keeps memory logarithmic with a small recomputation trade-off. Meanwhile, dragging the target load confirmed that one backward pass recovers exact sensitivities for every node at once.",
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
          id: "bridge-adjoint-to-uq",
          kicker: "Concept Bridge",
          title: "From Fast Optimization to Honest Safety Bounds",
          body: "Steps 1 and 2 showed how engineers optimize physical designs rapidly with adjoint gradients. Teams often replace slow PDE solves with a fast neural surrogate, so before trusting it we need an honest error bound with no Gaussian bell-curve assumption. **Split Conformal Prediction** holds out n = 120 real runs, measures each absolute error (`residual`), sorts them, and picks the **quantile** (sorted rank cutoff, e.g., the 114th smallest error for 95% coverage) as safety margin `τ̂_split` when future runs match calibration (**exchangeability**).",
          callout: "Smaller miscoverage `α` means fewer allowed misses, pushing the error band `τ̂` outward into the tail of past residuals.",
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
          focusHandles: [],
          hudIndices: [0, 1],
          autoPlay: false,
          camera: { scale: 1.12, nx: 0.50, ny: 0.48 }
        }
      ],
      body: "Now switch to the two-panel Uncertainty Quantification view: the left plot shows 120 past blue calibration runs in 2D operating space plus draggable test point `x_test`, and the right plot sorts past residual errors to draw the safety margin `τ̂`. Each dot contributes equal weight when test inputs match training (**exchangeability**). Lower **Miscoverage `α`** from `10%` down to `5%` or less (demanding at least **95% guaranteed coverage**) and watch the gray `Split τ̂` bar widen to guard against rarer outlier errors.",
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
      visibleLayers: ["cloud", "split_band"],
      canvasStage: "split-conformal",
      focusHandles: [],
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
        "Tightening the allowed miss rate pushed the error band further into the tail of past calibration residuals, guaranteeing fewer surprises on in-distribution cases. This gives fast neural surrogates a distribution-free safety margin without assuming Gaussian noise.",
      camera: { scale: 1.12, nx: 0.50, ny: 0.48 },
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
      body: "Step 3's split bound assumed new test inputs match the calibration cloud. Under **covariate shift**, operating conditions drift outside the blue calibration cloud into unfamiliar territory. Weighted conformal prediction reweights past runs by closeness to `x_test`, shrinking **Effective Sample Size (ESS, the effective count of nearby neighbors)**. Drag `x_test` along the dashed arrow until ESS collapses and `τ̂_w` hits `+∞ ABSTAIN`.",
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
      visibleLayers: ["cloud", "split_band", "weighted_band", "ess_banner"],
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
        "Pushing the test point outside the calibration cloud starved the likelihood weights until Effective Sample Size collapsed and the weighted band snapped to infinity. In safety-critical CFD and robotics, that abstention signal hands control back to an exact solver or safe fallback.",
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
        "The calibration dataset gets erased from disk when `testShift > 0.5`",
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
    if (handleId === "testPoint") {
      const vp = getConformalViewport(ctx.safe);
      const c = pxToCloud(vp, ctx.x, ctx.y);
      sim.testX = c.x;
      sim.testY = c.y;
      ensureConformal(sim, ctx.params);
    } else if (handleId === "targetLoad") {
      const layout = getAdjointNodeLayout(ctx.safe);
      const rawLoad = (layout.baseY - ctx.y) / layout.scaleY;
      sim.targetLoad = clamp(rawLoad, 0.2, 2.1);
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
        "Coupled Linear PDE Chain R(u,θ) = Au − b(θ) = 0",
        `|θ|=${paramDim} · T=${horizonT} · max|Adj−FD|=${adj.maxGradError.toExponential(1)}`,
        PALETTE.green
      );

      const layout = getAdjointNodeLayout(safe);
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

      const showAdjoint = hasLayer(state, "adjoint_pulse");
      const showRevolve = hasLayer(state, "revolve");

      // Forward coupling edges (top blue) & backward adjoint edges (bottom green when revealed)
      for (let i = 0; i < 5; i++) {
        const a = nodes[i];
        const b = nodes[i + 1];
        drawArrow(ctx, a.x + 16, a.y + 14, b.x - 16, b.y + 14, {
          color: "rgba(42, 120, 214, 0.55)",
          lineWidth: 1.6,
          headLen: 5.5
        });
        if (showAdjoint) {
          drawArrow(ctx, b.x - 16, b.y + 28, a.x + 16, a.y + 28, {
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
        ctx.arc(fxPulse, layout.baseY + 14, 4.5, 0, Math.PI * 2);
        ctx.fill();

        if (showAdjoint) {
          const bPos = (1 - state.sim.pulsePhase) * 5;
          const bIdx = Math.min(4, Math.floor(bPos));
          const bFrac = bPos - bIdx;
          const bxPulse = nodes[bIdx].x + bFrac * (nodes[bIdx + 1].x - nodes[bIdx].x);
          ctx.fillStyle = PALETTE.green;
          ctx.beginPath();
          ctx.arc(bxPulse, layout.baseY + 28, 4.5, 0, Math.PI * 2);
          ctx.fill();
        }
      }

      // Draw each node state bar u_i, target u*_i, and sensitivity dJ/dtheta_i
      const maxBar = Math.max(2.0, state.sim.targetLoad);
      for (let i = 0; i < 6; i++) {
        const pt = nodes[i];
        const uH = clamp((adj.u[i] / maxBar) * layout.scaleY * 1.4, 4, layout.scaleY * 1.6);
        const tH = clamp(
          (adj.uTarget[i] / maxBar) * layout.scaleY * 1.4,
          4,
          layout.scaleY * 1.6
        );

        // State bar u_i
        drawRoundedBox(ctx, pt.x - 12, layout.baseY - uH, 24, uH, 5, {
          fill: "rgba(42, 120, 214, 0.22)",
          stroke: PALETTE.blue,
          lineWidth: 1.5
        });

        // Target marker line
        ctx.strokeStyle = PALETTE.orange;
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.moveTo(pt.x - 15, layout.baseY - tH);
        ctx.lineTo(pt.x + 15, layout.baseY - tH);
        ctx.stroke();

        // Node pill & adjoint sensitivity label (staggered on narrow widths)
        const staggerY = frame.w < 360 && i % 2 === 1 ? 10 : 0;
        ctx.fillStyle = PALETTE.ink;
        ctx.font =
          frame.w < 360
            ? '600 9px ui-monospace, SFMono-Regular, Menlo, monospace'
            : '600 10.5px ui-monospace, SFMono-Regular, Menlo, monospace';
        ctx.textAlign = "center";
        ctx.fillText(`u${i}=${adj.u[i].toFixed(2)}`, pt.x, layout.baseY + 42 + staggerY);
        if (showAdjoint) {
          ctx.fillStyle = PALETTE.green;
          ctx.fillText(`λ${i}=${adj.lambda[i].toFixed(2)}`, pt.x, layout.baseY + 54 + staggerY);
        }
      }

      // Bottom comparison cards inside safe (stacked vertically on narrow widths)
      const stackCards = showRevolve && frame.w < 500;
      const cardY = layout.baseY + 76;
      const totalBotH = Math.max(stackCards ? 116 : 58, frame.y + frame.h - cardY - 6);
      const cardH = stackCards ? Math.max(54, (totalBotH - 8) * 0.5) : totalBotH;
      const cardW = showRevolve && !stackCards ? (frame.w - 16) * 0.5 : frame.w - 8;

      drawRoundedBox(ctx, frame.x + 4, cardY, cardW, cardH, 10, {
        fill: "#f8fafc",
        stroke: PALETTE.line
      });
      const revX = stackCards ? frame.x + 4 : frame.x + 12 + cardW;
      const revY = stackCards ? cardY + cardH + 8 : cardY;
      if (showRevolve) {
        drawRoundedBox(ctx, revX, revY, cardW, cardH, 10, {
          fill: "#f8fafc",
          stroke: PALETTE.line
        });
      }

      // Left (or top) card: Solve count comparison
      ctx.textAlign = "left";
      ctx.fillStyle = PALETTE.ink;
      ctx.font = '600 11px Inter, ui-sans-serif, sans-serif';
      ctx.fillText(`Solve Cost (|θ| = ${paramDim})`, frame.x + 14, cardY + 18);

      const barW = Math.max(36, cardW - 140);
      const adjBarW = Math.max(6, (2 / scaling.fdSolves) * barW);
      ctx.fillStyle = PALETTE.red;
      ctx.fillRect(frame.x + 14, cardY + 28, barW, 8);
      ctx.fillStyle = PALETTE.green;
      ctx.fillRect(frame.x + 14, cardY + 42, adjBarW, 8);
      ctx.font = '600 10px ui-monospace, monospace';
      ctx.fillStyle = PALETTE.red;
      ctx.fillText(`FD: ${scaling.fdSolves}`, frame.x + 20 + barW, cardY + 35);
      ctx.fillStyle = PALETTE.green;
      ctx.fillText(`Adjoint: 2 (O(1))`, frame.x + 20 + adjBarW, cardY + 49);

      if (showRevolve) {
        // Right (or bottom) card: Revolve binomial checkpointing VRAM comparison O(T) vs O(log2 T)
        const rx = revX + 10;
        ctx.fillStyle = PALETTE.ink;
        ctx.font = '600 11px Inter, ui-sans-serif, sans-serif';
        ctx.fillText(
          cardW < 230 ? `Revolve (T=${horizonT})` : `Revolve Checkpointing (T=${horizonT})`,
          rx,
          revY + 18
        );

        const maxMem = Math.max(30, scaling.adTapeVramMB);
        const memBarW = Math.max(28, cardW - 166);
        const adMemW = clamp((scaling.adTapeVramMB / maxMem) * memBarW, 8, memBarW);
        const adjMemW = clamp((scaling.adjointVramMB / maxMem) * memBarW, 8, memBarW);
        ctx.fillStyle = PALETTE.orange;
        ctx.fillRect(rx, revY + 28, adMemW, 8);
        ctx.fillStyle = PALETTE.green;
        ctx.fillRect(rx, revY + 42, adjMemW, 8);
        ctx.font = '600 9.5px ui-monospace, monospace';
        ctx.fillStyle = PALETTE.orange;
        ctx.fillText(`Tape O(T): ${scaling.adTapeVramMB.toFixed(0)}MB`, rx + adMemW + 6, revY + 35);
        ctx.fillStyle = PALETTE.green;
        ctx.fillText(
          cardW < 280
            ? `Rev ${scaling.revolveSnapshots}ckpt: ${scaling.adjointVramMB.toFixed(0)}MB`
            : `Revolve ${scaling.revolveSnapshots}ckpt (${scaling.revolveRecomputeFactor.toFixed(1)}×): ${scaling.adjointVramMB.toFixed(0)}MB`,
          rx + adjMemW + 6,
          revY + 49
        );
      }

      ctx.restore();

      drawPillLabel(
        ctx,
        showAdjoint
          ? "Forward u →  |  ← Backward Adjoint λ (Exact)"
          : frame.w < 420
          ? "Forward u → (FD needs |θ|+1 solves)"
          : "Forward PDE State u → (Perturbing each θ requires |θ|+1 solves)",
        frame.cx,
        frame.y + 14,
        {
          color: showAdjoint ? PALETTE.green : PALETTE.blue,
          border: showAdjoint ? PALETTE.green : PALETTE.blue,
          maxWidth: Math.max(120, frame.w - 16),
          bounds: { x: frame.x, w: frame.w }
        }
      );

      const handles = buildHandles(safe, state);
      for (const h of handles) {
        drawDragHandle(ctx, h, {
          accent: PALETTE.orange,
          hovered: state.hoveredHandle === h.id,
          active: state.activeHandle === h.id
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
      "Covariate-Shift Calibration Cloud: Split vs Weighted Conformal",
      `N=${conf.nCal} · α=${Math.round(conf.alpha * 100)}% · ESS=${conf.ess.toFixed(1)}`,
      conf.fallbackTriggered || !Number.isFinite(conf.weightedQuantile) ? PALETTE.red : PALETTE.blue
    );

    const vp = getConformalViewport(safe);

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

    // 2. Calibration points sized & tinted by likelihood ratio weight w(x_i) (uniform in split-only view)
    const maxW = Math.max(1e-6, ...conf.samples.map((s) => s.weight));
    for (const s of conf.samples) {
      const pt = cloudToPx(vp, s.x, s.y);
      const wNorm = showWeighted ? clamp(s.weight / maxW, 0, 1) : 0.65;
      const rad = showWeighted ? 2.4 + wNorm * 5.8 : 4.4;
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

    // Bottom Split vs Weighted error band comparison bar inside frame
    const bandY = vp.y0 + vp.h + 10;
    const wqFinite = Number.isFinite(conf.weightedQuantile);
    const maxQ = Math.max(
      0.45,
      conf.splitQuantile,
      showWeighted && wqFinite ? conf.weightedQuantile : conf.splitQuantile * 1.4
    );
    const barMaxW = Math.max(80, vp.w - 190);
    const splitW = clamp((conf.splitQuantile / maxQ) * barMaxW, 8, barMaxW);
    const weightW = wqFinite ? clamp((conf.weightedQuantile / maxQ) * barMaxW, 8, barMaxW) : barMaxW;

    ctx.save();
    ctx.font = '600 10px ui-monospace, SFMono-Regular, Menlo, monospace';
    ctx.textAlign = "left";
    ctx.fillStyle = PALETTE.sub;
    ctx.fillText("Split τ̂:", vp.x0, bandY + 9);
    ctx.fillStyle = PALETTE.slate;
    ctx.fillRect(vp.x0 + 82, bandY + 1, splitW, 9);
    ctx.fillText(conf.splitQuantile.toFixed(3), vp.x0 + 88 + splitW, bandY + 9);

    if (showWeighted) {
      ctx.fillStyle = !wqFinite || conf.fallbackTriggered ? PALETTE.red : PALETTE.blue;
      ctx.fillText("Weighted τ̂_w:", vp.x0, bandY + 25);
      ctx.fillRect(vp.x0 + 82, bandY + 17, weightW, 9);
      ctx.fillText(
        wqFinite ? conf.weightedQuantile.toFixed(3) : "+∞ ABSTAIN",
        vp.x0 + 88 + weightW,
        bandY + 25
      );
    }
    ctx.restore();

    // OOD Brake Banner when ESS < 30 (or Exchangeable certification in Step 3)
    drawPillLabel(
      ctx,
      showEssBanner
        ? conf.fallbackTriggered
          ? `ESS < 30: OOD FALLBACK BRAKE (ESS=${conf.ess.toFixed(1)})`
          : `IN-DISTRIBUTION CERTIFIED (ESS=${conf.ess.toFixed(1)} ≥ 30)`
        : `EXCHANGEABLE SPLIT CONFORMAL (${((1 - conf.alpha) * 100).toFixed(0)}% COVERAGE)`,
      frame.cx,
      vp.y0 + 16,
      {
        color: showEssBanner && conf.fallbackTriggered ? PALETTE.red : PALETTE.green,
        border: showEssBanner && conf.fallbackTriggered ? PALETTE.red : PALETTE.green,
        bg:
          showEssBanner && conf.fallbackTriggered
            ? "rgba(254, 242, 242, 0.96)"
            : "rgba(255, 255, 255, 0.94)"
      }
    );

    const handles = buildHandles(safe, state);
    for (const h of handles) {
      drawDragHandle(ctx, h, {
        accent: conf.fallbackTriggered ? PALETTE.red : PALETTE.blue,
        hovered: state.hoveredHandle === h.id,
        active: state.activeHandle === h.id
      });
    }
  }
};
