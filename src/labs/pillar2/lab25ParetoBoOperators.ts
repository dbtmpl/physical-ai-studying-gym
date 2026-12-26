import React from "react";
import {
  PALETTE,
  clamp,
  drawArrow,
  drawDashedLeader,
  drawDragHandle,
  drawPanelFrame,
  drawPillLabel,
  drawPillRow,
  drawRoundedBox,
  hasLayer,
  isHandleFocused
} from "../../components/canvasPrimitives";
import {
  computeExpectedImprovement,
  computeParetoFrontier,
  evaluateOperatorPermutationBenchmark,
  fitMatern52Gp,
  hiddenEgoObjective,
  type Matern52GpResult,
  type Vec2
} from "../../sim/cadOptExt";
import type {
  DragHandle,
  LabDefinition,
  LabInspectorProps,
  LabParams,
  SafeRect
} from "../../types/lab";

export type Lab25Mode = "pareto" | "ego" | "operators";

const INITIAL_EGO_X = [0.08, 0.34, 0.62, 0.92];

export interface ParetoBoOperatorsSim {
  weight: number;
  epsilonBound: number;
  lastWeightParam: number;
  lastEpsParam: number;
  egoX: number[];
  egoY: number[];
  probeX: number;
  gpLengthscale: number;
  lastLengthParam: number;
  camber: number;
  thickness: number;
  egoAccum: number;
}

function insetSafe(safe: SafeRect, pad = 16): SafeRect {
  const x = safe.x + pad;
  const y = safe.y + pad;
  const w = Math.max(240, safe.w - pad * 2);
  const h = Math.max(220, safe.h - pad * 2);
  return {
    x,
    y,
    w,
    h,
    cx: x + w * 0.5,
    cy: y + h * 0.5,
    fullW: safe.fullW,
    fullH: safe.fullH
  };
}

function getEffectiveWeight(sim: ParetoBoOperatorsSim, params: LabParams): number {
  const p = Number(params.paretoWeight ?? 0.52);
  if (Math.abs(p - sim.lastWeightParam) > 1e-6) {
    sim.weight = p;
    sim.lastWeightParam = p;
  }
  return clamp(sim.weight, 0.04, 0.96);
}

function getEffectiveEps(sim: ParetoBoOperatorsSim, params: LabParams): number {
  const p = Number(params.epsilonBound ?? 0.62);
  if (Math.abs(p - sim.lastEpsParam) > 1e-6) {
    sim.epsilonBound = p;
    sim.lastEpsParam = p;
  }
  return clamp(sim.epsilonBound, 0.14, 0.96);
}

function getEffectiveLengthscale(sim: ParetoBoOperatorsSim, params: LabParams): number {
  const p = Number(params.gpLengthscale ?? 0.15);
  if (Math.abs(p - sim.lastLengthParam) > 1e-6) {
    sim.gpLengthscale = p;
    sim.lastLengthParam = p;
  }
  return clamp(sim.gpLengthscale, 0.05, 0.35);
}

function evalGpOnGrid(
  sim: ParetoBoOperatorsSim,
  params: LabParams,
  nGrid = 101
): Matern52GpResult {
  const lengthscale = getEffectiveLengthscale(sim, params);
  const xTest = Array.from({ length: nGrid }, (_, i) => i / (nGrid - 1));
  return fitMatern52Gp(sim.egoX, sim.egoY, xTest, {
    lengthscale,
    noiseVar: 1e-7,
    signalStd: 0.35,
    xi: 0.01
  });
}

function appendEgoSample(sim: ParetoBoOperatorsSim, xRaw: number): void {
  const x = clamp(xRaw, 0.01, 0.99);
  // Avoid duplicate points closer than 0.008 so Cholesky remains well-conditioned
  if (sim.egoX.some((xi) => Math.abs(xi - x) < 0.008)) return;
  if (sim.egoX.length >= 24) return;
  sim.egoX.push(x);
  sim.egoY.push(hiddenEgoObjective(x));
}

// ============================================================================
// Mode Layouts
// ============================================================================

const lastParetoLegendMap = new WeakMap<ParetoBoOperatorsSim, boolean>();

function computeParetoLayout(safe: SafeRect, showLegend = true) {
  const pad = safe.w < 450 || safe.h < 360 ? 10 : 16;
  const box = insetSafe(safe, pad);
  const compactH = safe.h < 500;
  const footerH = showLegend
    ? compactH
      ? Math.min(72, Math.max(58, Math.round(box.h * 0.21)))
      : Math.min(92, Math.max(76, Math.round(box.h * 0.20)))
    : 0;
  const gap = showLegend ? (compactH ? 8 : 12) : 0;
  const topH = Math.max(140, box.h - footerH - gap);

  const topFrame: SafeRect = {
    x: box.x,
    y: box.y,
    w: box.w,
    h: topH,
    cx: box.cx,
    cy: box.y + topH * 0.5,
    fullW: safe.fullW,
    fullH: safe.fullH
  };
  const fPad = box.w < 460 || topH < 148 ? 10 : 12;
  const hH = topH < 148 ? 22 : box.w < 460 ? 34 : 34;
  const arena: SafeRect = {
    x: box.x + fPad,
    y: box.y + hH,
    w: Math.max(60, box.w - fPad * 2),
    h: Math.max(60, topH - hH - fPad),
    cx: box.cx,
    cy: box.y + hH + Math.max(60, topH - hH - fPad) * 0.5,
    fullW: safe.fullW,
    fullH: safe.fullH
  };

  const padL = safe.w < 420 ? 40 : 54;
  const padR = safe.w < 420 ? 18 : 32;
  const padT = safe.w < 450 ? 28 : 18;
  const padB = 30;
  const plot = {
    x: arena.x + padL,
    y: arena.y + padT,
    w: Math.max(100, arena.w - padL - padR),
    h: Math.max(80, arena.h - padT - padB)
  };
  const footer = { x: box.x, y: box.y + topH + gap, w: box.w, h: footerH };
  return { topFrame, arena, plot, footer, compactH };
}

function paretoToScreen(j1: number, j2: number, plot: { x: number; y: number; w: number; h: number }): Vec2 {
  const nx = clamp((j1 - 0.1) / 1.15, 0, 1);
  const ny = clamp((j2 - 0.05) / 1.15, 0, 1);
  return {
    x: plot.x + nx * plot.w,
    y: plot.y + (1 - ny) * plot.h
  };
}

function computeEgoLayout(safe: SafeRect) {
  const pad = safe.w < 450 || safe.h < 360 ? 10 : 16;
  const box = insetSafe(safe, pad);
  const compact = safe.w < 450 || safe.h < 500;
  const gap = compact ? 8 : 12;
  const gpH = Math.max(115, Math.round((box.h - gap) * 0.60));
  const eiH = Math.max(88, box.h - gap - gpH);

  const gpFrame: SafeRect = {
    x: box.x,
    y: box.y,
    w: box.w,
    h: gpH,
    cx: box.cx,
    cy: box.y + gpH * 0.5,
    fullW: safe.fullW,
    fullH: safe.fullH
  };
  const eiFrame: SafeRect = {
    x: box.x,
    y: box.y + gpH + gap,
    w: box.w,
    h: eiH,
    cx: box.cx,
    cy: box.y + gpH + gap + eiH * 0.5,
    fullW: safe.fullW,
    fullH: safe.fullH
  };

  const padL = safe.w < 420 ? 34 : 46;
  const padR = safe.w < 420 ? 14 : 24;
  const gpTop = compact ? 54 : 42;
  const gpPlot = {
    x: gpFrame.x + 10 + padL,
    y: gpFrame.y + gpTop,
    w: Math.max(90, gpFrame.w - 20 - padL - padR),
    h: Math.max(48, gpFrame.h - gpTop - 18)
  };
  const eiTop = eiFrame.h < 148 ? 28 : 38;
  const eiPlot = {
    x: eiFrame.x + 10 + padL,
    y: eiFrame.y + eiTop,
    w: gpPlot.w,
    h: Math.max(36, eiFrame.h - eiTop - 14)
  };
  const lsW = Math.min(126, gpPlot.w * 0.42);
  const lsBar = compact
    ? {
        x: gpFrame.x + gpFrame.w - lsW - 14,
        y: gpFrame.y + 34,
        w: lsW
      }
    : {
        x: gpPlot.x + gpPlot.w - lsW - 4,
        y: gpFrame.y + 20,
        w: lsW
      };
  return { gpFrame, eiFrame, gpPlot, eiPlot, lsBar, compact };
}

function computeOpLayout(safe: SafeRect) {
  const pad = safe.w < 450 || safe.h < 360 ? 10 : 16;
  const box = insetSafe(safe, pad);
  const compact = safe.w < 460 || safe.h < 500;
  const gap = compact ? 8 : 12;
  const topH = Math.max(125, Math.round((box.h - gap) * 0.58));
  const botH = Math.max(94, box.h - gap - topH);

  const topFrame: SafeRect = {
    x: box.x,
    y: box.y,
    w: box.w,
    h: topH,
    cx: box.cx,
    cy: box.y + topH * 0.5,
    fullW: safe.fullW,
    fullH: safe.fullH
  };
  const botFrame: SafeRect = {
    x: box.x,
    y: box.y + topH + gap,
    w: box.w,
    h: botH,
    cx: box.cx,
    cy: box.y + topH + gap + botH * 0.5,
    fullW: safe.fullW,
    fullH: safe.fullH
  };
  const padL = safe.w < 420 ? 44 : 58;
  const padR = safe.w < 420 ? 16 : 24;
  const cpTop = compact ? 52 : 56;
  const cpPlot = {
    x: topFrame.x + padL,
    y: topFrame.y + cpTop,
    w: Math.max(90, topFrame.w - padL - padR),
    h: Math.max(52, topFrame.h - cpTop - 24)
  };
  const barBox = {
    x: botFrame.x + 14,
    y: botFrame.y + (botFrame.h < 148 ? 28 : 38),
    w: Math.max(90, botFrame.w - 28),
    h: Math.max(46, botFrame.h - (botFrame.h < 148 ? 36 : 48))
  };
  return { topFrame, botFrame, cpPlot, barBox, compact };
}

// ============================================================================
// Coupled SVG Inspector (NO JSX)
// ============================================================================

const Lab25Inspector: React.FC<LabInspectorProps<ParetoBoOperatorsSim>> = ({
  sim,
  params,
  bump
}) => {
  const e = React.createElement;
  const mode = String(params.mode ?? "pareto") as Lab25Mode;

  if (mode === "pareto") {
    const w = getEffectiveWeight(sim, params);
    const eps = getEffectiveEps(sim, params);
    const res = computeParetoFrontier({ weight: w, epsilonBound: eps });

    const W = 272;
    const H = 122;
    const padL = 26;
    const padR = 10;
    const padT = 12;
    const padB = 20;
    const pw = W - padL - padR;
    const ph = H - padT - padB;

    const toSvg = (j1: number, j2: number) => ({
      x: padL + clamp((j1 - 0.1) / 1.15, 0, 1) * pw,
      y: padT + (1 - clamp((j2 - 0.05) / 1.15, 0, 1)) * ph
    });

    const dAll = res.frontier
      .map((p, i) => {
        const q = toSvg(p.j1, p.j2);
        return `${i === 0 ? "M" : "L"}${q.x.toFixed(1)},${q.y.toFixed(1)}`;
      })
      .join(" ");
    const pLin = toSvg(res.linearChoice.j1, res.linearChoice.j2);
    const pCheb = toSvg(res.chebyshevChoice.j1, res.chebyshevChoice.j2);
    const pEps = toSvg(res.epsilonChoice.j1, res.epsilonChoice.j2);

    return e(
      "div",
      { style: { display: "flex", flexDirection: "column", gap: 8 } },
      e(
        "div",
        { style: { fontSize: 11, fontWeight: 600, color: PALETTE.sub } },
        "Pareto Reachability (Linear vs Chebyshev / ε)"
      ),
      e(
        "svg",
        {
          viewBox: `0 0 ${W} ${H}`,
          style: {
            width: "100%",
            height: "auto",
            background: "#f8fafc",
            borderRadius: 8,
            border: "1px solid #e2e8f0"
          }
        },
        e("path", { d: dAll, fill: "none", stroke: PALETTE.slate, strokeWidth: "1.8" }),
        e("circle", { cx: pLin.x, cy: pLin.y, r: 4.5, fill: PALETTE.red }),
        e("circle", { cx: pCheb.x, cy: pCheb.y, r: 4.5, fill: PALETTE.green }),
        e("circle", { cx: pEps.x, cy: pEps.y, r: 3.5, fill: PALETTE.purple }),
        e("text", { x: padL, y: H - 5, fontSize: "8", fill: "#64748b", fontFamily: "monospace" }, "Drag J₁ →"),
        e("text", { x: 4, y: padT + 8, fontSize: "8", fill: "#64748b", fontFamily: "monospace" }, "J₂")
      ),
      e(
        "div",
        { style: { fontSize: 11, fontFamily: "monospace", color: PALETTE.ink } },
        `Linear skips ${(res.linearSkippedFraction * 100).toFixed(0)}% indent · Cheb t=${res.chebyshevChoice.t.toFixed(2)}`
      )
    );
  }

  if (mode === "ego") {
    const gp = evalGpOnGrid(sim, params, 101);
    const W = 272;
    const H = 104;
    const padL = 30;
    const padR = 10;
    const padT = 12;
    const padB = 18;
    const pw = W - padL - padR;
    const ph = H - padT - padB;
    const maxEi = 0.16;
    const rawMaxEi = Math.max(0, ...gp.ei);

    const eiPath = gp.xTest
      .map((x, i) => {
        const sx = padL + x * pw;
        const sy = padT + (1 - clamp(gp.ei[i] / maxEi, 0, 1)) * ph;
        return `${i === 0 ? "M" : "L"}${sx.toFixed(1)},${sy.toFixed(1)}`;
      })
      .join(" ");

    const probeEi = (() => {
      const idx = Math.min(
        gp.xTest.length - 1,
        Math.max(0, Math.round(sim.probeX * (gp.xTest.length - 1)))
      );
      return computeExpectedImprovement(gp.mean[idx], gp.std[idx], gp.fMin, 0.01);
    })();

    return e(
      "div",
      { style: { display: "flex", flexDirection: "column", gap: 8 } },
      e(
        "div",
        { style: { fontSize: 11, fontWeight: 600, color: PALETTE.sub } },
        `Expected Improvement EI(x) · ${sim.egoX.length} evals`
      ),
      e(
        "svg",
        {
          viewBox: `0 0 ${W} ${H}`,
          style: {
            width: "100%",
            height: "auto",
            background: "#f8fafc",
            borderRadius: 8,
            border: "1px solid #e2e8f0"
          }
        },
        e("line", { x1: padL, y1: padT, x2: padL, y2: padT + ph, stroke: PALETTE.line }),
        e("line", { x1: padL, y1: padT + ph, x2: padL + pw, y2: padT + ph, stroke: PALETTE.line }),
        e(
          "text",
          { x: padL - 4, y: padT + 4, textAnchor: "end", fontSize: "8", fill: PALETTE.sub, fontFamily: "ui-monospace, monospace" },
          "0.16"
        ),
        e(
          "text",
          { x: padL - 4, y: padT + ph, textAnchor: "end", fontSize: "8", fill: PALETTE.sub, fontFamily: "ui-monospace, monospace" },
          "0"
        ),
        rawMaxEi > maxEi
          ? e(
              "text",
              { x: padL + pw, y: padT + 7, textAnchor: "end", fontSize: "8", fill: PALETTE.purple, fontFamily: "ui-monospace, monospace" },
              `↑ ${rawMaxEi.toFixed(2)}`
            )
          : null,
        e("path", { d: eiPath, fill: "none", stroke: PALETTE.purple, strokeWidth: "2" }),
        e("line", {
          x1: padL + gp.bestEiX * pw,
          y1: padT,
          x2: padL + gp.bestEiX * pw,
          y2: padT + ph,
          stroke: PALETTE.green,
          strokeDasharray: "3 2",
          strokeWidth: "1.4"
        }),
        e("text", { x: padL, y: H - 4, fontSize: "8", fill: "#64748b", fontFamily: "monospace" }, `Next EI* = ${gp.bestEiX.toFixed(2)}`)
      ),
      e(
        "div",
        { style: { display: "flex", gap: 6 } },
        e(
          "button",
          {
            type: "button",
            onClick: () => {
              appendEgoSample(sim, gp.bestEiX);
              sim.probeX = gp.bestEiX;
              bump?.();
            },
            style: {
              flex: 1,
              padding: "5px 6px",
              borderRadius: 6,
              border: `1px solid ${PALETTE.purple}`,
              background: "#f3e8ff",
              color: PALETTE.purple,
              fontSize: 10.5,
              fontWeight: 700,
              cursor: "pointer"
            }
          },
          "Step EGO (argmax EI)"
        ),
        e(
          "button",
          {
            type: "button",
            onClick: () => {
              appendEgoSample(sim, sim.probeX);
              bump?.();
            },
            style: {
              flex: 1,
              padding: "5px 6px",
              borderRadius: 6,
              border: `1px solid ${PALETTE.blue}`,
              background: "#eff6ff",
              color: PALETTE.blue,
              fontSize: 10.5,
              fontWeight: 700,
              cursor: "pointer"
            }
          },
          `Probe x=${sim.probeX.toFixed(2)}`
        )
      ),
      e(
        "div",
        { style: { fontSize: 10.5, fontFamily: "monospace", color: PALETTE.sub } },
        `f_min=${gp.fMin.toFixed(3)} · Probe EI=${probeEi.toFixed(4)} · Reset:`
      ),
      e(
        "button",
        {
          type: "button",
          onClick: () => {
            sim.egoX = [...INITIAL_EGO_X];
            sim.egoY = INITIAL_EGO_X.map(hiddenEgoObjective);
            bump?.();
          },
          style: {
            padding: "4px 6px",
            borderRadius: 6,
            border: "1px solid #cbd5e1",
            background: "#ffffff",
            color: PALETTE.ink,
            fontSize: 10.5,
            cursor: "pointer"
          }
        },
        "Reset GP to 4 Initial Points"
      )
    );
  }

  // Operator Permutation SVG comparison
  const permuted = Boolean(params.permuteMesh ?? true);
  const bench = evaluateOperatorPermutationBenchmark({
    camber: sim.camber,
    thickness: sim.thickness,
    permuted
  });
  const W = 272;
  const H = 112;
  const padL = 28;
  const padR = 10;
  const padT = 14;
  const padB = 22;
  const pw = W - padL - padR;
  const ph = H - padT - padB;

  const errs = bench.rows.map((r) => (permuted ? r.permutedL2 : r.canonicalL2));
  const maxLog = Math.log10(300);
  const minLog = Math.log10(0.005);

  return e(
    "div",
    { style: { display: "flex", flexDirection: "column", gap: 8 } },
    e(
      "div",
      { style: { fontSize: 11, fontWeight: 600, color: PALETTE.sub } },
      `Log₁₀ Field Error (${permuted ? "Permuted IDs" : "Canonical Mesh"})`
    ),
    e(
      "svg",
      {
        viewBox: `0 0 ${W} ${H}`,
        style: {
          width: "100%",
          height: "auto",
          background: "#f8fafc",
          borderRadius: 8,
          border: "1px solid #e2e8f0"
        }
      },
      ...bench.rows.map((r, i) => {
        const val = errs[i];
        const frac = clamp((Math.log10(val) - minLog) / (maxLog - minLog), 0.05, 1);
        const bw = pw / 4.2;
        const bx = padL + i * (pw / 3) + 8;
        const bh = frac * ph;
        const by = padT + ph - bh;
        const col =
          r.id === "fixed_pod" && permuted
            ? PALETTE.red
            : r.id === "shape_dino"
            ? PALETTE.green
            : PALETTE.blue;
        return e(
          React.Fragment,
          { key: r.id },
          e("rect", { x: bx, y: by, width: bw, height: bh, rx: 4, fill: col }),
          e(
            "text",
            { x: bx + bw * 0.5, y: by - 3, fontSize: "7.5", textAnchor: "middle", fill: col, fontFamily: "monospace", fontWeight: "700" },
            val > 10 ? val.toFixed(1) : val.toFixed(4)
          ),
          e(
            "text",
            { x: bx + bw * 0.5, y: H - 6, fontSize: "7.5", textAnchor: "middle", fill: PALETTE.ink, fontFamily: "monospace" },
            r.id === "fixed_pod" ? "POD" : r.id === "deeponet" ? "DeepONet" : "Shape-DINO"
          )
        );
      })
    )
  );
};

// ============================================================================
// Lab 2.5 Definition
// ============================================================================

export const lab25ParetoBoOperators: LabDefinition<ParetoBoOperatorsSim> = {
  slug: "pareto-bayesian-opt-operators",
  code: "2.5",
  pillarId: "pillar2",
  title: "Pareto Frontiers, Bayesian EGO & Neural Operators",
  shortTitle: "Pareto, EGO & Operators",
  subtitle:
    "Non-convex Chebyshev/ε Pareto reachability, exact Cholesky Matérn-5/2 GP + Expected Improvement, and permutation-invariant Shape-DINO operators.",
  tags: ["ML Architecture", "Physics Theory", "2026 Frontier"],
  previewKind: "pareto",
  controlsSummary: "Lab View · Weight w & ε · GP Lengthscale l · Permute Mesh IDs",
  landmarkPapers: [
    "jones1998ego",
    "rasmussen2006gp",
    "lu2021deeponet",
    "shapedino2026",
    "gano2026",
    "alexandrov1998"
  ],
  hasTransport: true,
  defaultParams: {
    mode: "pareto",
    paretoWeight: 0.52,
    epsilonBound: 0.62,
    gpLengthscale: 0.15,
    permuteMesh: true,
    showGroundTruth: true
  },
  controls: [
    {
      kind: "segment",
      key: "mode",
      label: "Lab View",
      options: [
        { value: "pareto", label: "Pareto" },
        { value: "ego", label: "Matérn GP + EGO" },
        { value: "operators", label: "Neural Operators" }
      ]
    },
    {
      kind: "slider",
      key: "paretoWeight",
      label: "Scalarization Weight w",
      min: 0.05,
      max: 0.95,
      step: 0.02,
      visibleWhen: (p) => String(p.mode ?? "pareto") === "pareto"
    },
    {
      kind: "slider",
      key: "epsilonBound",
      label: "ε-Constraint Bound J₂ ≤ ε",
      min: 0.16,
      max: 0.95,
      step: 0.02,
      visibleWhen: (p) => String(p.mode ?? "pareto") === "pareto"
    },
    {
      kind: "slider",
      key: "gpLengthscale",
      label: "Matérn-5/2 Lengthscale l",
      min: 0.05,
      max: 0.35,
      step: 0.01,
      visibleWhen: (p) => String(p.mode ?? "pareto") === "ego"
    },
    {
      kind: "toggle",
      key: "permuteMesh",
      label: "Permute Mesh Vertex IDs",
      onLabel: "IDs Permuted",
      offLabel: "Canonical Order",
      visibleWhen: (p) => String(p.mode ?? "pareto") === "operators"
    },
    {
      kind: "toggle",
      key: "showGroundTruth",
      label: "Show Hidden Objective f(x)",
      onLabel: "Truth Visible",
      offLabel: "Truth Hidden",
      visibleWhen: (p) => String(p.mode ?? "pareto") === "ego"
    }
  ],
  presets: [
    {
      id: "pareto-indent-trap",
      label: "Linear Scalarization Indent Trap",
      description: "At w=0.52, Linear scalarization jumps across the non-convex indent while Chebyshev lands inside it.",
      params: { mode: "pareto", paretoWeight: 0.52, epsilonBound: 0.68 }
    },
    {
      id: "ego-matern-active",
      label: "Matérn-5/2 GP + EGO Probing",
      description: "Exact Cholesky GP posterior with Expected Improvement acquisition peaks away from observed points.",
      params: { mode: "ego", gpLengthscale: 0.15, showGroundTruth: true }
    },
    {
      id: "operator-perm-blowup",
      label: "Mesh Permutation Blowup",
      description: "Vertex-ID shuffling explodes Fixed-Mesh POD (0.0134 → 277.12) while DeepONet & Shape-DINO stay invariant.",
      params: { mode: "operators", permuteMesh: true }
    },
    {
      id: "operator-canonical",
      label: "Canonical Mesh Comparison",
      description: "All 3 models look accurate on canonical meshes, exposing why permutation & Fréchet checks matter.",
      params: { mode: "operators", permuteMesh: false }
    }
  ],
  introPages: [
    {
      id: "intro-1-pareto-hook",
      kicker: "Design Optimization",
      title: "Pareto Frontiers, Dominated Designs, and Hypervolume",
      body: "In Lab 2.4, making a beam lighter always made it bend slightly farther. Real aircraft and vehicle design faces that same tension everywhere: cutting aerodynamic **drag** $J_1$ (horizontal axis) often requires a wider, stiffer wing that raises structural **mass** $J_2$ (vertical axis), so the bottom-left corner is best on both goals.\n\nLook at the scatter plot on screen right now. Each gray dot is a **dominated** design, meaning another feasible wing achieves both lower drag and lower mass at the same time. The solid blue-and-orange curve is the **Pareto frontier**, the set of unbeatable compromises where improving drag forces you to accept extra mass. Engineers score how well an optimizer explores that curve using **hypervolume** (the faint shaded area between the frontier and a poor reference corner $r$) and sweep across tradeoffs using **scalarization** (blending multiple goals into one number). Next, we see why the simplest linear blend misses the best middle compromises.",
      callout: "Every gray dot is beaten on both drag and mass; maximizing hypervolume pushes the Pareto curve closer to bottom-left.",
      presetPatch: {
        mode: "pareto",
        paretoWeight: 0.52,
        epsilonBound: 0.68
      },
      visibleLayers: ["pareto", "linear", "legend"],
      focusHandles: [],
      hudIndices: [0, 3],
      autoPlay: false,
      camera: { scale: 1.08, nx: 0.50, ny: 0.48 }
    },
    {
      id: "intro-2-chebyshev-eps",
      kicker: "Pareto Geometry",
      title: "Reaching Inside Curved Indents With Chebyshev and ε-Caps",
      body: "Slide 1 drew the Pareto curve with a thick orange inward curve right in the middle. Imagine laying a straight ruler against that curve from below: a flat ruler rests on the two outer blue shoulders and bridges right over the orange dent without ever touching it. That is the exact geometric flaw of **linear scalarization** $w J_1 + (1 - w) J_2$: sliding a straight dashed tangent line inward can only hit points on the outer **lower convex hull**, silently discarding the entire orange non-convex indent.\n\nHow do engineers reach inside curved dents? **Weighted Chebyshev scalarization** replaces the straight ruler with a right-angle green box corner expanding outward from the unreachable **utopia point** $z^*$ (the ideal lowest drag and lowest mass combined), pushing straight into the indent using the $L_\\infty$ maximum norm (with tiny tie-breaker $\\rho$). Equally direct is the **epsilon-constraint method** ($\\varepsilon$-cap), which places a hard purple horizontal mass ceiling $J_2 \\le \\varepsilon$ and minimizes drag $J_1$ underneath it. Next, we ask how to search for optimal designs when each physics simulation takes hours.",
      callout: "Expanding square Chebyshev corners from utopia $z^*$ and horizontal mass caps $J_2 \\le \\varepsilon$ reach every point inside curved indents.",
      presetPatch: {
        mode: "pareto",
        paretoWeight: 0.52,
        epsilonBound: 0.62
      },
      visibleLayers: ["pareto", "linear", "chebyshev", "epsilon", "legend"],
      focusHandles: [],
      hudIndices: [1, 2, 3],
      autoPlay: false,
      camera: { scale: 1.12, nx: 0.52, ny: 0.50 }
    },
    {
      id: "intro-3-ego-gp",
      kicker: "Surrogate Search",
      title: "Gaussian Process Posteriors and Cholesky Conditioning",
      body: "Slides 1 and 2 assumed we could evaluate thousands of designs quickly to trace a full Pareto frontier. When a single wind-tunnel CFD run takes hours, we can afford only a handful of simulations. **Efficient Global Optimization (EGO)** solves this by fitting a **Gaussian Process (GP)**, a probabilistic surrogate that predicts not just an average cost curve $\\mu(x)$ (solid blue line) but also an honest uncertainty ribbon $\\pm 2\\sigma(x)$ (shaded blue band) across untested designs.\n\nHere we use a **Matérn-5/2 kernel**, which generates twice-differentiable ($C^2$) curves smooth enough for real physics yet flexible enough to follow sharp aerodynamic bends without artificial ringing. Conditioning the GP via exact **Cholesky factorization** ($K + \\sigma_n^2 I = L L^T$) solves the covariance system cleanly so the ribbon pinches shut right at the noiseless black observed dots and widens across empty gaps. Meanwhile, **Log Marginal Likelihood** in the HUD scores how well the smoothness lengthscale $l$ explains the observations without overfitting. Next, we use that uncertainty band to pick the single smartest simulation to run next.",
      callout: "At noiseless observed dots, posterior uncertainty $\\sigma(x)$ pinches to zero and widens cleanly across unexplored gaps.",
      presetPatch: {
        mode: "ego",
        gpLengthscale: 0.15,
        showGroundTruth: true
      },
      visibleLayers: [],
      focusHandles: [],
      hudIndices: [0, 3],
      autoPlay: false,
      camera: { scale: 1.0, nx: 0.50, ny: 0.50 }
    },
    {
      id: "intro-4-ego-ei",
      kicker: "Acquisition Strategy",
      title: "Balancing Exploration and Exploitation With Expected Improvement",
      body: "Slide 3 gave us a Gaussian Process posterior with mean $\\mu(x)$ and uncertainty $\\sigma(x)$ at every candidate design $x$. Now we must decide where to spend our next expensive simulation hour: should we exploit a spot where predicted drag $\\mu(x)$ is already low, or explore a wide uncertain gap where an even better valley might hide?\n\n**Expected Improvement** $\\mathrm{EI}(x)$, shown as the purple curve in the bottom panel, answers that question in closed form by combining the normal cumulative distribution $\\Phi(Z)$ and density $\\phi(Z)$. It rewards both predicted gain below the best point found so far ($f_{\\min} - \\mu(x) - \\xi$, with small jitter $\\xi = 0.01$ preventing stagnation) and wide uncertainty $\\sigma(x)$. Because $\\sigma(x) = 0$ at every already-tested dot, $\\mathrm{EI}(x)$ drops to zero there and peaks sharply in promising unexplored valleys, marked by the green vertical dashed line. Next, we scale up from predicting one scalar number to predicting entire aerodynamic pressure fields across morphing wings.",
      callout: "The green vertical dashed line marks $\\arg\\max \\mathrm{EI}(x)$, pointing directly to the most promising untested valley.",
      presetPatch: {
        mode: "ego",
        gpLengthscale: 0.24,
        showGroundTruth: false
      },
      visibleLayers: [],
      focusHandles: [],
      hudIndices: [0, 1],
      autoPlay: true,
      camera: { scale: 1.0, nx: 0.50, ny: 0.50 }
    },
    {
      id: "intro-5-cp-wing",
      kicker: "Aerodynamic Fields",
      title: "Wing Camber, Thickness, and Surface Pressure",
      body: "Slides 3 and 4 optimized a single scalar number using Gaussian Processes. In full wing design, engineers want to predict the entire surface pressure profile along the airfoil from nose ($x/c = 0$) to tail ($x/c = 1$). Aerodynamicists normalize surface pressure into the dimensionless **pressure coefficient** $C_p(x/c) = (p - p_\\infty) / (\\tfrac{1}{2}\\rho U^2)$ and plot it **negative-up** ($-C_p$) so low-pressure suction lift appears as a tall peak near the leading edge.\n\nLook at the airfoil cross-section inset inside the top plot: **camber** arches the wing's centerline upward to generate extra lift, while **thickness** widens the spacing between the upper and lower skins. On this canonical, cleanly ordered mesh, all three surrogate models listed in the bottom chart look accurate. Next, we see what breaks instantly when a real CAD remesher changes vertex numbering.",
      callout: "Negative-up pressure plotting places the leading-edge suction peak at the top alongside the live morphing wing cross-section.",
      presetPatch: {
        mode: "operators",
        permuteMesh: false
      },
      visibleLayers: ["operators", "table"],
      focusHandles: [],
      hudIndices: [1, 2, 3],
      autoPlay: false,
      camera: { scale: 1.0, nx: 0.50, ny: 0.50 }
    },
    {
      id: "intro-6-operators",
      kicker: "Field Surrogates",
      title: "Coordinate Neural Operators vs Fixed-Mesh POD Blowups",
      body: "Slide 5 showed three field surrogates matching true wing pressure $C_p(x/c)$ when every mesh shares the exact same node numbering. Whenever a CAD remesher rebuilds a morphed wing in practice, however, vertex IDs shuffle unpredictably. That triggers a devastating **array-slot indexing artifact** in **Fixed-Mesh POD** (Proper Orthogonal Decomposition built via Singular Value Decomposition over fixed vector indices): shuffling node IDs scrambles nose and tail coordinates and blows POD error from `0.013` up to `277.12`, more than `100` times larger than the entire pressure signal!\n\nCoordinate-queried **neural operators** eliminate this failure completely. **DeepONet** multiplies a shape-encoding **branch network** $b_k(a)$ by a coordinate **trunk network** $t_k(x)$ that evaluates continuous physical positions $(x, y)$ rather than array indices, staying `100%` invariant to mesh renumbering. **Shape-DINO** goes one step further by supervising **Hilbert-Schmidt Fréchet shape derivatives** (connecting directly back to Lab 2.2), cutting shape-gradient error roughly `9x` so inverse optimizers stay smooth. Next, you will take the controls across Pareto indents, EGO probing, and mesh permutations.",
      callout: "Coordinate-queried trunks ignore vertex renumbering completely; Shape-DINO further cuts shape-gradient error roughly 9x.",
      presetPatch: {
        mode: "operators",
        permuteMesh: true
      },
      visibleLayers: ["operators", "table"],
      focusHandles: [],
      hudIndices: [0, 2],
      autoPlay: false,
      camera: { scale: 1.0, nx: 0.50, ny: 0.50 }
    }
  ],
  steps: [
    {
      id: "nonconvex-pareto",
      title: "Linear Scalarization Skips Non-Convex Indents",
      body: "Let us test the linear-scalarization trap from Slide 2 directly on the drag-versus-mass frontier. Here frontier coordinate $t$ runs from `0` (lowest drag, heaviest wing) to `1` (lightest wing, highest drag), and the red dashed line shows the tangent of the weighted sum $w J_1 + (1 - w) J_2$. Right now, low weight $w$ keeps the red Linear choice anchored on the upper-left blue shoulder.\n\nNotice how the middle of the frontier curves inward along the thick orange arc. Tilt the linear trade-off weight rightward and watch the red dashed tangent pivot across the outer shoulders until the red Linear dot leaps straight across the orange concave indent without ever landing inside it.",
      tryPrompt:
        "Sweep the linear scalarization weight rightward until the red tangent line pivots to the opposite shoulder and jumps blindly over the orange indent.",
      presetPatch: { mode: "pareto", paretoWeight: 0.35, epsilonBound: 0.80 },
      visibleControls: ["paretoWeight"],
      visibleLayers: ["pareto", "linear", "legend"],
      focusHandles: ["weight"],
      hudIndices: [0, 3],
      usesClock: false,
      resetSimOnEnter: true,
      camera: { scale: 1.10, nx: 0.50, ny: 0.50 },
      goal: {
        prompt: "Pivot the linear tangent past balance so the red Linear optimum leaps over the non-convex orange indent",
        hint: "Drag the blue weight handle rightward (or raise the Scalarization Weight slider) across the midpoint and watch the red dot jump from the left shoulder to the right shoulder.",
        check: (sim, params) => getEffectiveWeight(sim, params) >= 0.55,
        progressText: (sim, params) => {
          const w = getEffectiveWeight(sim, params);
          const res = computeParetoFrontier({ weight: w, epsilonBound: getEffectiveEps(sim, params) });
          return `Weight w = ${w.toFixed(2)} · Linear pos t = ${res.linearChoice.t.toFixed(2)} (skips ${(res.linearSkippedFraction * 100).toFixed(0)}% of front)`;
        },
        insight:
          "Supporting hyperplanes of a linear sum can only touch the lower convex hull, skipping concave Pareto indents completely."
      },
      whyExplanation:
        "You just demonstrated the lower-convex-hull limit of linear scalarization. Because every point recessed inside the orange concave indent lies strictly above the straight chord joining the two outer shoulders, tilting weight $w$ flips the red optimum directly from one shoulder to the other and skips every balanced middle compromise.",
      takeaway:
        "Linear scalarization only recovers convex-hull points and jumps blindly over non-convex Pareto indents.",
      formalization: {
        label: "Supporting Hyperplane Convex-Hull Limit",
        formula:
          "\\min_{x \\in \\mathcal{X}} \\; w J_1(x) + (1-w) J_2(x) \\implies \\text{lower convex hull only}",
        note: "Any Pareto design sitting inside a concave indent lies strictly above the convex-hull chord and never minimizes a linear sum for any $w \\in [0, 1]$.",
        citations: ["alexandrov1998"]
      }
    },
    {
      id: "chebyshev-epsilon-indent",
      title: "Chebyshev & ε-Constraint Enter the Indent",
      bridgePages: [
        {
          id: "bridge-linear-to-chebyshev",
          kicker: "Concept Bridge",
          title: "Trading Straight Lines for Square Corners and Hard Caps",
          body: "Step 1 showed that sliding a flat straight line against a curved dent can only touch its two outer rims. Think physically about pushing a sharp right-angle square corner into that same dent instead: the corner point reaches cleanly into the deepest recess of the curve.\n\n**Weighted Chebyshev scalarization** builds that exact right-angle corner by expanding a green $L_\\infty$ rectangle outward from the labeled utopia point $z^*$ (ideal lowest drag and mass combined), landing directly inside the orange arc. The **epsilon-constraint method** is just as transparent: freeze a purple horizontal mass ceiling $J_2 \\le \\varepsilon$ and choose the lowest-drag design sitting below it. Next, lower that mass ceiling into the orange indent yourself.",
          callout: "Where flat linear tangents bridge over concave indents, Chebyshev corners and $\\varepsilon$-caps step cleanly inside.",
          presetPatch: { mode: "pareto", paretoWeight: 0.52, epsilonBound: 0.72 },
          visibleLayers: ["pareto", "linear", "chebyshev", "epsilon", "legend"],
          focusHandles: [],
          hudIndices: [1, 2, 3],
          autoPlay: false,
          camera: { scale: 1.08, nx: 0.50, ny: 0.50 }
        }
      ],
      body: "Look at all three optimizers competing on the same non-convex frontier: red Linear is still stranded on the outer shoulder, while green Chebyshev's $L_\\infty$ corner from utopia $z^*$ sits comfortably inside the orange indent (with tiny $\\rho$ breaking ties along flat edges). Right now, the purple horizontal mass cap $J_2 \\le \\varepsilon$ sits too high, letting the purple $\\varepsilon$-constraint choice pick the upper shoulder too.\n\nTighten the mass ceiling by lowering the purple $\\varepsilon$ handle (or its slider) until the cap slices directly through the orange concave arc and guides the purple optimal point cleanly into the recessed compromise region that linear weighting could never reach.",
      tryPrompt:
        "Tighten the purple mass ceiling (via the handle or slider) until the ε-constraint optimum lands cleanly inside the orange non-convex indent.",
      presetPatch: { mode: "pareto", paretoWeight: 0.52, epsilonBound: 0.80 },
      visibleControls: ["epsilonBound", "paretoWeight"],
      visibleLayers: ["pareto", "linear", "chebyshev", "epsilon", "legend"],
      focusHandles: ["eps", "weight"],
      hudIndices: [0, 1, 2, 3],
      usesClock: false,
      resetSimOnEnter: true,
      camera: { scale: 1.10, nx: 0.50, ny: 0.50 },
      goal: {
        prompt: "Lower the mass cap so the purple ε-constraint solution enters the non-convex orange indent",
        hint: "Pull the purple ε handle downward (or decrease the ε-Constraint Bound slider) until the dashed horizontal ceiling cuts into the orange arc.",
        check: (sim, params) => getEffectiveEps(sim, params) <= 0.62,
        progressText: (sim, params) => {
          const eps = getEffectiveEps(sim, params);
          const res = computeParetoFrontier({ weight: getEffectiveWeight(sim, params), epsilonBound: eps });
          return `Mass cap ε = ${eps.toFixed(2)} · Status: ${res.epsilonChoice.inNonConvexIndent ? "inside non-convex indent" : "still on outer shoulder"}`;
        },
        insight:
          "Axis-aligned $L_\\infty$ Chebyshev contours and $J_2 \\le \\varepsilon$ caps isolate non-dominated designs anywhere along concave Pareto fronts."
      },
      whyExplanation:
        "You just proved visually how non-linear scalarizations unlock non-convex Pareto frontiers. Lowering the purple mass ceiling cuts off the high-mass outer shoulder directly, forcing minimum-drag optimization smoothly into the orange concave region. Together with expanding Chebyshev $L_\\infty$ boxes, these methods guarantee zero blind spots along any Pareto curve.",
      takeaway:
        "Weighted Chebyshev L_∞ boxes and ε-constraints reach every design inside non-convex Pareto frontiers.",
      formalization: {
        label: "Augmented Chebyshev & ε-Constraint",
        formula:
          "\\min_{x \\in \\mathcal{X}} \\max_{i \\in \\{1,2\\}} w_i\\big(J_i(x) - z_i^*\\big) + \\rho\\,(J_1 + J_2), \\qquad \\min_x J_1(x) \\;\\text{s.t.}\\; J_2(x) \\le \\varepsilon",
        note: "By the Bowman / Miettinen theorem, every Pareto point (convex or concave) is reachable by weighted Chebyshev or $\\varepsilon$-constraint sweeps.",
        citations: ["alexandrov1998"]
      }
    },
    {
      id: "matern-gp-ego",
      title: "Matérn-5/2 GP & Expected Improvement EGO",
      bridgePages: [
        {
          id: "bridge-pareto-to-ego",
          kicker: "Concept Bridge",
          title: "Finding Optimal Shapes When Each Simulation Costs Hours",
          body: "Steps 1 and 2 traced dense Pareto curves assuming thousands of cheap evaluations. When each CFD or structural FEA simulation costs hours on a cluster, we switch to **Bayesian Optimization (EGO)** to find the global optimum in just a few careful queries.\n\nOn the top plot, a **Matérn-5/2 Gaussian Process (GP)** interpolates the already-run black dots via exact Cholesky conditioning ($K + \\sigma_n^2 I = L L^T$), drawing predicted mean $\\mu(x)$ surrounded by a blue $\\pm 2\\sigma(x)$ uncertainty ribbon. Underneath, closed-form **Expected Improvement** $\\mathrm{EI}(x)$ uses normal CDF $\\Phi(Z)$ and PDF $\\phi(Z)$ to highlight where low predicted cost and wide uncertainty combine. Next, sample new points directly on the GP plot and watch both curves update live.",
          callout: "Lengthscale $l$ controls smoothness; noiseless conditioning shrinks uncertainty $\\sigma(x)$ to zero at every already-run dot.",
          presetPatch: { mode: "ego", gpLengthscale: 0.15, showGroundTruth: true },
          visibleLayers: ["ego"],
          focusHandles: [],
          hudIndices: [0, 1, 3],
          autoPlay: false,
          camera: { scale: 1.0, nx: 0.50, ny: 0.50 }
        }
      ],
      body: "Here the hidden true physics curve starts invisible, mimicking a real black-box simulator where you only see the four initial black evaluations and the Matérn-5/2 GP posterior (`±2σ` blue band) connecting them. Notice the tall purple Expected Improvement peak underneath pointing into an unexplored gap.\n\nClick directly on the top GP plot (or click `Step EGO` in the Inspector) to evaluate a new design point, and optionally toggle **Truth Visible** to compare the GP belief against the hidden dashed curve. Watch what happens to both the blue `±2σ` ribbon and the purple $\\mathrm{EI}(x)$ curve right at every newly sampled dot, then answer the Concept Check.",
      tryPrompt:
        "Click on the GP plot to add new evaluations, watch the uncertainty ribbon and Expected Improvement peak respond, and answer the Concept Check.",
      presetPatch: { mode: "ego", gpLengthscale: 0.15, showGroundTruth: false },
      visibleControls: ["gpLengthscale", "showGroundTruth"],
      visibleLayers: ["ego"],
      focusHandles: ["probe", "lengthscale"],
      hudIndices: [0, 1, 2, 3],
      usesClock: false,
      resetSimOnEnter: true,
      camera: { scale: 1.0, nx: 0.50, ny: 0.50 },
      microCheck: {
        question:
          "After running a noiseless CFD evaluation at candidate design $x_i$, why does the purple Expected Improvement curve $\\mathrm{EI}(x)$ plunge straight to zero at $x_i$?",
        options: [
          "Matérn-5/2 kernels assign negative variance to every observed data point.",
          "Exact noiseless GP conditioning collapses posterior uncertainty $\\sigma(x_i) \\to 0$ there, leaving zero probability of beating $f_{\\min}$ at an already-known spot.",
          "EGO artificially overwrites the posterior mean $\\mu(x_i)$ to $+1.0$ immediately after sampling.",
          "Expected Improvement ignores posterior uncertainty $\\sigma(x)$ and depends only on lengthscale $l$."
        ],
        correctIndex: 1,
        hint: "Watch the width of the blue $\\pm 2\\sigma$ uncertainty ribbon right at any black sampled dot and check how $\\sigma$ enters $\\mathrm{EI}(x)$.",
        explanation:
          "Without observation noise, exact GP conditioning forces the posterior to pass straight through every evaluated dot with zero remaining uncertainty ($\\sigma(x_i) = 0$). Since there is zero chance of discovering a lower value at an already-measured point, $\\mathrm{EI}(x_i) = 0$ and EGO shifts attention to unexplored valleys."
      },
      whyExplanation:
        "You just observed how Bayesian Optimization avoids wasting duplicate simulations. Adding a noiseless evaluation pinches the blue $\\pm 2\\sigma$ band shut right at that point, driving $\\mathrm{EI}(x)$ to zero there and shifting the next acquisition peak automatically into promising unexplored gaps where low predicted cost meets wide uncertainty.",
      takeaway:
        "Exact GP uncertainty pinches to zero at sampled points, steering Expected Improvement toward unexplored low-mean valleys.",
      formalization: {
        label: "Matérn-5/2 Kernel & Expected Improvement",
        formula:
          "k_{5/2}(r) = \\sigma_f^2\\left(1 + \\sqrt{5}r + \\frac{5}{3}r^2\\right)e^{-\\sqrt{5}r}, \\quad \\mathrm{EI}(x) = (f_{\\min}-\\mu-\\xi)\\Phi(Z) + \\sigma\\phi(Z)",
        note: "Matérn-$5/2$ produces $C^2$ sample paths without over-smoothing sharp transitions, with small exploration jitter $\\xi = 0.01$ and normal CDF/PDF $\\Phi(Z), \\phi(Z)$.",
        citations: ["jones1998ego", "rasmussen2006gp"]
      }
    },
    {
      id: "operator-permutation",
      title: "Fixed-Mesh POD Explosion vs Shape-DINO",
      bridgePages: [
        {
          id: "bridge-ego-to-operators",
          kicker: "Concept Bridge",
          title: "Predicting Full Airfoil Pressure Fields Across Changing Meshes",
          body: "Step 3 used a Gaussian Process to optimize one scalar number. Now we scale up to predicting the entire aerodynamic pressure profile $C_p(x/c)$ along a morphing wing (plotted negative-up so suction lift sits at the top, paired with the live wing cross-section inset).\n\nWhen a CAD remesher regenerates a surface mesh after camber or thickness changes, it frequently shuffles vertex numbering (`[v_0, v_1, ...]`). Slot-indexed **Fixed-Mesh POD** suffers a catastrophic **array-slot indexing artifact** when vertex IDs permute, scrambling nose and tail entries into huge errors, whereas coordinate-queried **DeepONet** and **Shape-DINO** read continuous $(x, y)$ positions directly and stay completely invariant. Next, trigger vertex permutation live to watch the contrast.",
          callout: "Querying continuous $(x, y)$ coordinates defeats vertex renumbering; Fréchet derivative supervision keeps shape gradients trustworthy.",
          presetPatch: { mode: "operators", permuteMesh: false },
          visibleLayers: ["operators", "table"],
          focusHandles: [],
          hudIndices: [0, 1, 2],
          autoPlay: false,
          camera: { scale: 1.0, nx: 0.50, ny: 0.50 }
        }
      ],
      body: "On this canonical mesh order, Fixed-Mesh POD, DeepONet, and Shape-DINO all match the true surface pressure $C_p(x/c)$ accurately. Remember how coordinate neural operators work: a **branch network** $b_k(a)$ encodes the wing shape parameters (camber and thickness), while a **trunk network** $t_k(x)$ evaluates continuous spatial coordinates $(x, y)$ rather than fixed array slots.\n\nTry dragging the **Camber** or **Thickness** handles on the canvas to watch the wing and suction peak morph, then trigger mesh vertex-ID shuffling to simulate an industrial remesher and compare how Fixed-Mesh POD responds versus DeepONet and Shape-DINO. In Lab 2.6 next, we go beyond single point predictions to recover full probabilistic inverse distributions.",
      tryPrompt:
        "Trigger mesh vertex-ID shuffling (and optionally morph wing camber or thickness) to compare Fixed-Mesh POD against coordinate-invariant neural operators.",
      presetPatch: { mode: "operators", permuteMesh: false },
      visibleControls: ["permuteMesh"],
      visibleLayers: ["operators", "table"],
      focusHandles: ["camber", "thickness"],
      hudIndices: [0, 1, 2, 3],
      usesClock: false,
      resetSimOnEnter: true,
      camera: { scale: 1.0, nx: 0.50, ny: 0.50 },
      goal: {
        prompt: "Simulate CAD remeshing by permuting mesh vertex IDs to expose POD failure versus neural operator invariance",
        hint: "Turn on the Permute Mesh Vertex IDs toggle and watch the red POD error jump by four orders of magnitude while DeepONet and Shape-DINO remain steady.",
        check: (_sim, params) => Boolean(params.permuteMesh),
        progressText: (_sim, params) =>
          Boolean(params.permuteMesh)
            ? "Vertex IDs permuted: POD exploded while coordinate operators stayed invariant"
            : "Canonical mesh order active (permute vertex IDs to test invariance)",
        insight:
          "Coordinate-queried trunks evaluate physics at continuous positions $(x, y)$, staying 100% invariant under arbitrary mesh renumbering."
      },
      whyExplanation:
        "You just exposed why fixed-vector surrogates break inside real CAD remeshing workflows. Shuffling vertex IDs destroys Fixed-Mesh POD because its linear SVD basis assumes every physical point stays locked to the exact same array index. DeepONet and Shape-DINO evaluate continuous coordinates $(x, y)$ directly so renumbering changes nothing, and Shape-DINO's Hilbert-Schmidt Fréchet supervision further cuts shape-gradient error roughly `9x`.",
      takeaway:
        "Coordinate-queried neural operators stay invariant under mesh vertex permutation and preserve accurate shape derivatives.",
      formalization: {
        label: "Operator Trunk Invariance & Shape-DINO Fréchet Loss",
        formula:
          "\\mathcal{G}_\\theta(a)(x) = \\sum_{k=1}^p b_k(a)\\,t_k(x), \\qquad \\mathcal{L}_{\\text{DINO}} = \\|\\mathcal{G}_\\theta - \\mathcal{G}\\|^2 + \\lambda\\,\\|D\\mathcal{G}_\\theta - D\\mathcal{G}\\|_{\\text{HS}}^2",
        note: "Supervising Fréchet shape derivatives via the Hilbert-Schmidt norm $\\|\\cdot\\|_{\\text{HS}}$ cuts gradient error to $0.028$ vs $0.245$ for unregularized DeepONet.",
        citations: ["lu2021deeponet", "shapedino2026", "gano2026"]
      }
    }
  ],
  masteryQuiz: [
    {
      id: "lab25-q1",
      kicker: "Concept Check",
      title: "Identifying the Pareto Frontier",
      question:
        "In a drag-versus-mass trade-off plot where lower values are better on both axes, what strictly defines a design lying on the Pareto frontier?",
      options: [
        "It achieves strictly lower drag and lower mass simultaneously than the unreachable utopia point $z^*$.",
        "It is strictly beaten on both drag and mass by at least one nearby gray feasible design.",
        "No feasible design can improve one objective (such as drag $J_1$) without making the other objective (mass $J_2$) worse.",
        "It always minimizes the equal-weight linear sum $0.5 J_1 + 0.5 J_2$."
      ],
      correctIndex: 2,
      hint: "Ask what distinguishes the solid frontier curve from the dominated gray cloud lying above and to the right of it.",
      explanation:
        "Pareto-optimal designs are non-dominated: any feasible move that reduces aerodynamic drag $J_1$ must accept higher structural mass $J_2$, and vice versa.",
      presetPatch: { mode: "pareto", paretoWeight: 0.52, epsilonBound: 0.68 },
      visibleLayers: ["pareto", "linear", "legend"],
      camera: { scale: 1.05, nx: 0.50, ny: 0.50 }
    },
    {
      id: "lab25-q2",
      kicker: "Concept Check",
      title: "Why Weighted Sums Skip Concave Indents",
      question:
        "Why does sweeping weight $w \\in [0, 1]$ in linear scalarization $w J_1 + (1 - w) J_2$ jump straight across an inward-curving (non-convex) Pareto indent without ever selecting a design inside it?",
      options: [
        "Linear scalarization forces structural mass $J_2 = 0$ whenever $w$ passes $0.50$.",
        "Minimizing a linear weighted sum slides a straight supporting line inward, which can only touch points on the lower convex hull and skips points recessed behind the chord.",
        "Points lying inside a concave indent are always dominated by gray interior designs.",
        "Aerodynamic drag $J_1$ becomes undefined whenever two objectives trade off nonlinearly."
      ],
      correctIndex: 1,
      hint: "Picture resting a flat straight ruler against an inward dent from below: which points on the curve can the ruler actually touch?",
      explanation:
        "Level sets of $w J_1 + (1 - w) J_2$ are straight lines, so their minimizers lie strictly on the lower convex hull. Every Pareto point tucked inside a concave indent sits strictly above the outer chord and can never minimize any linear combination.",
      presetPatch: { mode: "pareto", paretoWeight: 0.52, epsilonBound: 0.80 },
      visibleLayers: ["pareto", "linear", "legend"],
      camera: { scale: 1.08, nx: 0.50, ny: 0.50 }
    },
    {
      id: "lab25-q3",
      kicker: "Concept Check",
      title: "Chebyshev and ε-Constraint Reachability",
      question:
        "How do augmented weighted Chebyshev scalarization and the $\\varepsilon$-constraint method succeed in reaching balanced designs tucked inside non-convex Pareto indents?",
      options: [
        "They discard dominated gray designs until the underlying physics turns linear and convex.",
        "They fit a Matérn-5/2 Gaussian Process directly through the unreachable utopia point $z^*$.",
        "They double aerodynamic drag inside concave segments to push the indent outward.",
        "Chebyshev pushes an axis-aligned $L_\\infty$ corner outward from utopia $z^*$, while $\\varepsilon$-constraint enforces a hard ceiling $J_2 \\le \\varepsilon$ and minimizes $J_1$ underneath."
      ],
      correctIndex: 3,
      hint: "Compare pushing a flat line against a curved dent versus pushing a right-angle box corner or cutting off the upper shoulder with a horizontal cap.",
      explanation:
        "By the Bowman and Miettinen characterization, expanding axis-aligned $L_\\infty$ Chebyshev boxes from $z^*$ and solving $\\min J_1$ subject to $J_2 \\le \\varepsilon$ can both isolate every non-dominated design on convex or non-convex frontiers.",
      presetPatch: { mode: "pareto", paretoWeight: 0.52, epsilonBound: 0.62 },
      visibleLayers: ["pareto", "linear", "chebyshev", "epsilon", "legend"],
      camera: { scale: 1.08, nx: 0.50, ny: 0.50 }
    },
    {
      id: "lab25-q4",
      kicker: "Concept Check",
      title: "Gaussian Process Exploration vs Exploitation",
      question:
        "In Matérn-5/2 GP + EGO optimization, what region of design space produces the tallest peak in the Expected Improvement acquisition curve $\\mathrm{EI}(x)$?",
      options: [
        "An unexplored gap where predicted mean $\\mu(x)$ is low relative to $f_{\\min}$ and posterior uncertainty $\\sigma(x)$ remains wide.",
        "An already-evaluated noiseless design point $x_i$ where posterior uncertainty $\\sigma(x_i)$ has collapsed to zero.",
        "The point with the highest observed drag $f_{\\max}$ and narrowest variance band.",
        "Any design where the hidden ground-truth overlay has been toggled off in the UI."
      ],
      correctIndex: 0,
      hint: "Inspect both terms in $\\mathrm{EI}(x) = (f_{\\min} - \\mu - \\xi)\\Phi(Z) + \\sigma\\phi(Z)$.",
      explanation:
        "Expected Improvement naturally balances exploitation (low predicted mean $\\mu$ near or below $f_{\\min}$) with exploration (wide posterior spread $\\sigma$), while assigning zero acquisition value to already-evaluated noiseless points.",
      presetPatch: { mode: "ego", gpLengthscale: 0.15, showGroundTruth: true },
      visibleLayers: ["ego"],
      camera: { scale: 1.0, nx: 0.50, ny: 0.50 }
    },
    {
      id: "lab25-q5",
      kicker: "Concept Check",
      title: "Mesh Renumbering and Fréchet Derivatives",
      question:
        "Why do DeepONet and Shape-DINO keep their exact pressure accuracy when a CAD remesher shuffles vertex IDs, whereas Fixed-Mesh POD explodes by over four orders of magnitude?",
      options: [
        "DeepONet automatically re-sorts shuffled vertex IDs back into canonical order using Expected Improvement.",
        "Fixed-Mesh POD is mathematically restricted to 3D structural brackets and cannot run on 2D airfoils.",
        "Coordinate neural operator trunks evaluate continuous spatial positions $(x, y)$ rather than fixed array slots, and Shape-DINO further supervises Fréchet shape derivatives.",
        "Permuting vertex indices changes the physical Navier-Stokes airflow around the wing skin."
      ],
      correctIndex: 2,
      hint: "Compare what input a slot-indexed SVD vector expects against what a coordinate-based trunk network $t_k(x)$ takes.",
      explanation:
        "Fixed-Mesh POD ties every learned SVD mode directly to fixed array indices, so vertex renumbering scrambles unrelated points across the airfoil. Coordinate trunks depend only on physical $(x, y)$ location, guaranteeing permutation invariance, while Shape-DINO adds Fréchet derivative supervision for accurate shape gradients.",
      presetPatch: { mode: "operators", permuteMesh: true },
      visibleLayers: ["operators", "table"],
      camera: { scale: 1.0, nx: 0.50, ny: 0.50 }
    }
  ],
  diveDeeper: [
    {
      id: "dd-25-intro-1",
      slideId: "intro-1-pareto-hook",
      title: "Pareto Dominance & Hypervolume Indicator Geometry",
      category: "theory",
      formula: "\\mathrm{HV}(\\mathcal{P}, r) = \\operatorname{Vol}\\!\\left(\\bigcup_{p \\in \\mathcal{P}} [p_1, r_1] \\times [p_2, r_2]\\right)",
      markdown:
        "Design $x_a$ strictly dominates $x_b$ if $J_i(x_a) \\le J_i(x_b)$ for all objectives and strictly improves at least one. The hypervolume indicator $\\mathrm{HV}(\\mathcal{P}, r)$ measures the Lebesgue area dominated by Pareto set $\\mathcal{P}$ bounded by reference point $r$; it is strictly monotonic with respect to Pareto dominance, rewarding both proximity to bottom-left and diverse coverage across tradeoffs [@alexandrov1998].",
      citations: ["alexandrov1998"]
    },
    {
      id: "dd-25-intro-2",
      slideId: "intro-2-chebyshev-eps",
      title: "Bowman & Miettinen Reachability for Non-Convex Pareto Fronts",
      category: "theory",
      formula: "\\min_{x \\in \\mathcal{X}} \\max_{i \\in \\{1,2\\}} w_i\\big(J_i(x) - z_i^*\\big) + \\rho\\,(J_1(x) + J_2(x))",
      markdown:
        "The Bowman-Miettinen theorem proves that every Pareto-optimal solution (even on disconnected or strongly concave frontiers) is an exact global minimizer of the augmented weighted Chebyshev scalarization anchored at utopia $z^*$ for some weight $w > 0$ and sufficiently small augmentation $\\rho > 0$. The tiny linear augmentation $\\rho(J_1 + J_2)$ rules out weakly Pareto-optimal points lying along horizontal or vertical box edges [@alexandrov1998].",
      citations: ["alexandrov1998"]
    },
    {
      id: "dd-25-intro-3",
      slideId: "intro-3-ego-gp",
      title: "Cholesky Conditioning & Log Marginal Likelihood in Matérn-5/2 GPs",
      category: "theory",
      formula: "\\log p(y \\mid X, l) = -\\frac{1}{2}y^T K_y^{-1} y - \\sum_{i=1}^N \\log L_{ii} - \\frac{N}{2}\\log(2\\pi), \\qquad K_y = L L^T",
      markdown:
        "Exact Gaussian Process regression [@rasmussen2006gp] computes the Cholesky factor $L$ of $K_y = K(X, X) + \\sigma_n^2 I$ in $O(N^3)$ time, avoiding unstable explicit matrix inversion. Unlike the infinitely smooth squared-exponential kernel, Matérn-$5/2$ yields twice mean-square differentiable ($C^2$) paths that reflect realistic engineering PDE responses. Maximizing the log marginal likelihood automatically balances data fit ($-\\tfrac{1}{2}y^T K_y^{-1} y$) against model complexity ($-\\sum \\log L_{ii}$).",
      citations: ["rasmussen2006gp"]
    },
    {
      id: "dd-25-intro-4",
      slideId: "intro-4-ego-ei",
      title: "Closed-Form Expected Improvement & Exploration-Exploitation Balance",
      category: "theory",
      formula: "\\mathrm{EI}(x) = \\mathbb{E}\\!\\left[\\max\\big(0,\\; f_{\\min} - Y(x) - \\xi\\big)\\right] = (f_{\\min} - \\mu(x) - \\xi)\\Phi(Z) + \\sigma(x)\\phi(Z)",
      markdown:
        "Introduced by Jones, Schonlau, and Welch [@jones1998ego], Efficient Global Optimization evaluates the exact Gaussian expectation of improvement below the incumbent minimum $f_{\\min}$, where $Z = (f_{\\min} - \\mu(x) - \\xi)/\\sigma(x)$. Because $\\mathrm{EI}(x)$ is smooth and inexpensive to evaluate compared to CFD or FEA, multi-start optimization finds $\\arg\\max_x \\mathrm{EI}(x)$ in milliseconds before launching the next expensive physics run [@rasmussen2006gp].",
      citations: ["jones1998ego", "rasmussen2006gp"]
    },
    {
      id: "dd-25-intro-5",
      slideId: "intro-5-cp-wing",
      title: "Aerodynamic Pressure Coefficient & Lift/Drag Field Integration",
      category: "systems",
      formula: "C_p(x) = \\frac{p(x) - p_\\infty}{\\frac{1}{2}\\rho_\\infty U_\\infty^2}, \\qquad C_L = \\oint (C_{p,\\text{lower}} - C_{p,\\text{upper}})\\,d(x/c)",
      markdown:
        "Predicting the full surface pressure distribution $C_p(x/c)$ instead of a single scalar drag value lets engineers inspect leading-edge suction peaks, adverse pressure recovery gradients, and shock locations directly. Integrating $C_p$ around the airfoil recovers lift and pressure drag while feeding aerodynamic surface loads into coupled structural wing-box optimization [@shapedino2026; @gano2026].",
      citations: ["shapedino2026", "gano2026"]
    },
    {
      id: "dd-25-intro-6",
      slideId: "intro-6-operators",
      title: "Why Coordinate Neural Operators Defeat Mesh Permutation Artifacts",
      category: "architecture",
      formula: "\\mathcal{G}_\\theta(a)(x) = \\sum_{k=1}^p b_k(a)\\,t_k(x) \\implies \\mathcal{G}_\\theta(a)(\\pi(X)) = \\pi\\big(\\mathcal{G}_\\theta(a)(X)\\big)",
      markdown:
        "Proper Orthogonal Decomposition (POD) stores spatial modes as fixed-length vectors indexed by mesh node ID, so any permutation $\\pi$ applied by an adaptive CAD remesher multiplies mismatched entries and causes catastrophic $L^2$ blowup. DeepONet [@lu2021deeponet] evaluates basis functions continuously at physical coordinates $x$, making the operator strictly permutation-equivariant and resolution-independent across arbitrary meshes [@gano2026].",
      citations: ["lu2021deeponet", "gano2026"]
    },
    {
      id: "dd-25-step-1",
      slideId: "nonconvex-pareto",
      title: "Supporting Hyperplanes & Duality Gap of Linear Scalarization",
      category: "theory",
      formula: "\\mathcal{P}_{\\text{linear}} = \\mathcal{P} \\cap \\partial\\operatorname{conv}(\\mathcal{P} + \\mathbb{R}_+^2)",
      markdown:
        "Minimizing $w^T J(x)$ over all positive weights $w \\in \\mathbb{R}_+^2$ characterizes strictly the intersection of the Pareto frontier with the boundary of the convex hull of the dominated epigraph $\\mathcal{P} + \\mathbb{R}_+^2$. Whenever structural buckling, transonic wave drag, or discrete manufacturing constraints create a concave indent, linear weights exhibit a jump discontinuity across the chord, leaving a large duality gap of unreachable designs [@alexandrov1998].",
      citations: ["alexandrov1998"]
    },
    {
      id: "dd-25-bridge-2",
      slideId: "bridge-linear-to-chebyshev",
      title: "Geometric Equivalence of L∞ Contours and ε-Constraint Slices",
      category: "theory",
      formula: "\\{J : \\max_i w_i(J_i - z_i^*) \\le \\alpha\\} = \\left(-\infty, z_1^* + \\frac{\\alpha}{w_1}\\right] \\times \\left(-\infty, z_2^* + \\frac{\\alpha}{w_2}\\right]",
      markdown:
        "Sublevel sets of the weighted $L_\\infty$ Chebyshev objective are axis-aligned lower-left quadrants anchored at $z^*$ whose upper-right corner moves along ray $z^* + \\alpha (w_1^{-1}, w_2^{-1})$. Similarly, the $\\varepsilon$-constraint method slices the feasible set with a half-space $J_2 \\le \\varepsilon$ and finds its leftmost point. Neither geometry relies on convexity of the frontier, guaranteeing complete Pareto reachability [@alexandrov1998].",
      citations: ["alexandrov1998"]
    },
    {
      id: "dd-25-step-2",
      slideId: "chebyshev-epsilon-indent",
      title: "Practical Tradeoffs: Chebyshev Sweeps vs ε-Constraint Budgets",
      category: "systems",
      formula: "\\min_{x \\in \\mathcal{X}} J_1(x) \\quad \\text{subject to} \\quad J_2(x) \\le \\varepsilon_m, \\quad m = 1, \\dots, M",
      markdown:
        "In engineering design reviews, $\\varepsilon$-constraint sweeps often map directly onto physical requirements (for example, minimizing aerodynamic drag subject to a strict `12 kg` wing-mass ceiling), whereas augmented Chebyshev requires estimating the utopia anchor $z^*$ first. However, $\\varepsilon$-constraint solves become infeasible if $\\varepsilon$ is set below $z_2^*$, whereas Chebyshev always remains feasible for every positive weight vector [@alexandrov1998].",
      citations: ["alexandrov1998"]
    },
    {
      id: "dd-25-bridge-3",
      slideId: "bridge-pareto-to-ego",
      title: "Sample-Efficient Multi-Objective Bayesian Optimization (EHVI)",
      category: "architecture",
      formula: "\\mathrm{EHVI}(x) = \\mathbb{E}_{Y \\sim \\mathcal{N}(\\mu(x), \\Sigma(x))}\\!\\left[\\mathrm{HV}(\\mathcal{P} \\cup \\{Y\\}, r) - \\mathrm{HV}(\\mathcal{P}, r)\\right]",
      markdown:
        "Combining Gaussian Process posteriors [@rasmussen2006gp] with Pareto hypervolume generalizes single-objective EGO [@jones1998ego] into Expected Hypervolume Improvement (EHVI). Fitting independent Matérn-5/2 GPs to drag $J_1$ and mass $J_2$ lets the optimizer choose each expensive CFD/FEA simulation to maximize expected area gained along the non-convex Pareto frontier in tens rather than thousands of solves.",
      citations: ["jones1998ego", "rasmussen2006gp"]
    },
    {
      id: "dd-25-step-3",
      slideId: "matern-gp-ego",
      title: "Lengthscale Misspecification & Cholesky Jitter Stabilization",
      category: "systems",
      formula: "K_y = K_l(X, X) + (\\sigma_n^2 + 10^{-7}) I, \\qquad \\sigma^2(x_*) = k(x_*, x_*) - \\|L^{-1} k(X, x_*)\\|_2^2",
      markdown:
        "In EGO [@jones1998ego], choosing a lengthscale $l$ that is far too small causes $\\sigma(x)$ to rebound almost everywhere between dots (excessive random exploration), while an overly large $l$ over-smooths narrow valleys and under-estimates uncertainty. Adding tiny diagonal jitter ($10^{-7}$) preserves positive definiteness during Cholesky factorization as EGO clusters new samples tightly around the global minimum [@rasmussen2006gp].",
      citations: ["jones1998ego", "rasmussen2006gp"]
    },
    {
      id: "dd-25-bridge-4",
      slideId: "bridge-ego-to-operators",
      title: "Universal Operator Approximation in DeepONet",
      category: "theory",
      formula: "\\mathcal{G}(a)(x) \\approx \\sum_{k=1}^p \\underbrace{b_k(a)}_{\\text{branch}} \\underbrace{t_k(x)}_{\\text{trunk}}, \\qquad x \\in \\Omega \\subset \\mathbb{R}^d",
      markdown:
        "Grounded in the Chen-Chen universal approximation theorem for nonlinear operators, DeepONet [@lu2021deeponet] decouples input function/geometry encoding (branch $b_k(a)$) from output evaluation coordinates (trunk $t_k(x)$). Because the trunk acts pointwise on continuous coordinates $x$, a single trained operator predicts pressure on arbitrary remeshed CAD grids without retraining or interpolating back to a canonical index order.",
      citations: ["lu2021deeponet"]
    },
    {
      id: "dd-25-step-4",
      slideId: "operator-permutation",
      title: "Hilbert-Schmidt Fréchet Derivative Supervision in Shape-DINO & GANO",
      category: "architecture",
      formula: "\\mathcal{L}_{\\text{DINO}} = \\|\\mathcal{G}_\\theta(a) - \\mathcal{G}(a)\\|_{L^2}^2 + \\lambda\\,\\|D_a\\mathcal{G}_\\theta(a) - D_a\\mathcal{G}(a)\\|_{\\text{HS}}^2",
      markdown:
        "While vanilla DeepONet [@lu2021deeponet] is permutation-invariant, training on field values alone still leaves shape derivatives noisy (the exact Lab 2.2 Jacobian pathology). Shape-DINO [@shapedino2026] and GANO [@gano2026] generalize Sobolev training [@czarnecki2017] to infinite-dimensional operators by matching the Fréchet derivative $D_a\\mathcal{G}$ in the Hilbert-Schmidt norm, slashing shape-gradient error nearly `9x` for trust-region aerodynamic optimization [@alexandrov1998].",
      citations: ["lu2021deeponet", "shapedino2026", "gano2026", "czarnecki2017", "alexandrov1998"]
    }
  ],
  initSim(params): ParetoBoOperatorsSim {
    return {
      weight: Number(params.paretoWeight ?? 0.52),
      epsilonBound: Number(params.epsilonBound ?? 0.62),
      lastWeightParam: Number(params.paretoWeight ?? 0.52),
      lastEpsParam: Number(params.epsilonBound ?? 0.62),
      egoX: [...INITIAL_EGO_X],
      egoY: INITIAL_EGO_X.map(hiddenEgoObjective),
      probeX: 0.48,
      gpLengthscale: Number(params.gpLengthscale ?? 0.15),
      lastLengthParam: Number(params.gpLengthscale ?? 0.15),
      camber: 0.05,
      thickness: 0.12,
      egoAccum: 0
    };
  },
  resetSim(sim, params) {
    sim.weight = Number(params.paretoWeight ?? 0.52);
    sim.epsilonBound = Number(params.epsilonBound ?? 0.62);
    sim.lastWeightParam = sim.weight;
    sim.lastEpsParam = sim.epsilonBound;
    sim.egoX = [...INITIAL_EGO_X];
    sim.egoY = INITIAL_EGO_X.map(hiddenEgoObjective);
    sim.probeX = 0.48;
    sim.gpLengthscale = Number(params.gpLengthscale ?? 0.15);
    sim.lastLengthParam = sim.gpLengthscale;
    sim.camber = 0.05;
    sim.thickness = 0.12;
  },
  stepSim(sim, dt, params) {
    const mode = String(params.mode ?? "pareto") as Lab25Mode;
    if (mode !== "ego") return;
    sim.egoAccum += dt;
    if (sim.egoAccum >= 0.9 && sim.egoX.length < 12) {
      sim.egoAccum = 0;
      const gp = evalGpOnGrid(sim, params, 101);
      appendEgoSample(sim, gp.bestEiX);
      sim.probeX = gp.bestEiX;
    }
  },
  getHud(sim, params) {
    const mode = String(params.mode ?? "pareto") as Lab25Mode;
    if (mode === "pareto") {
      const w = getEffectiveWeight(sim, params);
      const eps = getEffectiveEps(sim, params);
      const res = computeParetoFrontier({ weight: w, epsilonBound: eps });
      return [
        {
          label: "Linear Choice",
          value: `(${res.linearChoice.j1.toFixed(2)}, ${res.linearChoice.j2.toFixed(2)})`,
          unit: res.linearChoice.inNonConvexIndent ? "INDENT" : "HULL ONLY",
          tone: "red"
        },
        {
          label: "Chebyshev",
          value: `(${res.chebyshevChoice.j1.toFixed(2)}, ${res.chebyshevChoice.j2.toFixed(2)})`,
          unit: res.chebyshevChoice.inNonConvexIndent ? "IN INDENT" : "PARETO",
          tone: "green"
        },
        {
          label: "ε-Constraint",
          value: `(${res.epsilonChoice.j1.toFixed(2)}, ${res.epsilonChoice.j2.toFixed(2)})`,
          tone: "purple"
        },
        {
          label: "Linear Skipped",
          value: `${(res.linearSkippedFraction * 100).toFixed(0)}%`,
          unit: "of Pareto front",
          tone: "orange"
        }
      ];
    }

    if (mode === "ego") {
      const gp = evalGpOnGrid(sim, params, 101);
      return [
        {
          label: "Best Observed f_min",
          value: gp.fMin.toFixed(3),
          tone: "green"
        },
        {
          label: "Next EI Peak x*",
          value: gp.bestEiX.toFixed(3),
          unit: `EI=${gp.bestEiVal.toFixed(3)}`,
          tone: "purple"
        },
        {
          label: "GP Samples",
          value: `${sim.egoX.length}`,
          tone: "blue"
        },
        {
          label: "Log Marg Lik",
          value: gp.logMarginalLikelihood.toFixed(2),
          tone: "ink"
        }
      ];
    }

    const permuted = Boolean(params.permuteMesh ?? true);
    const bench = evaluateOperatorPermutationBenchmark({
      camber: sim.camber,
      thickness: sim.thickness,
      permuted
    });
    const pod = bench.rows[0];
    const deep = bench.rows[1];
    const dino = bench.rows[2];
    return [
      {
        label: "Fixed-Mesh POD",
        value: permuted ? pod.permutedL2.toFixed(2) : pod.canonicalL2.toFixed(4),
        unit: permuted ? "BLOWUP!" : "canonical",
        tone: permuted ? "red" : "blue"
      },
      {
        label: "DeepONet L2",
        value: (permuted ? deep.permutedL2 : deep.canonicalL2).toFixed(4),
        unit: "INVARIANT",
        tone: "blue"
      },
      {
        label: "Shape-DINO L2",
        value: (permuted ? dino.permutedL2 : dino.canonicalL2).toFixed(4),
        unit: `∇err=${dino.frechetGradError.toFixed(3)}`,
        tone: "green"
      },
      {
        label: "Camber / Thick",
        value: `${(sim.camber * 100).toFixed(1)}% / ${(sim.thickness * 100).toFixed(0)}%`,
        tone: "purple"
      }
    ];
  },
  draw(ctx, safe, state) {
    const { sim, params, hoveredHandle, activeHandle } = state;
    const mode = String(params.mode ?? "pareto") as Lab25Mode;

    if (mode === "pareto") {
      const showLegend = hasLayer(state, "legend");
      const showCheb = hasLayer(state, "chebyshev");
      const showEps = hasLayer(state, "epsilon");
      lastParetoLegendMap.set(sim, showLegend);
      const L = computeParetoLayout(safe, showLegend);
      const w = getEffectiveWeight(sim, params);
      const eps = getEffectiveEps(sim, params);
      const res = computeParetoFrontier({ weight: w, epsilonBound: eps });

      drawPanelFrame(
        ctx,
        L.topFrame.x,
        L.topFrame.y,
        L.topFrame.w,
        L.topFrame.h,
        L.topFrame.w < 430
          ? "Non-Convex Pareto Frontier (J₁ vs J₂)"
          : "Non-Convex Pareto Frontier (Drag J₁ vs Structural Mass J₂)",
        showEps
          ? `w=${w.toFixed(2)} · ε=${eps.toFixed(2)} · SKIPS ${(res.linearSkippedFraction * 100).toFixed(0)}%`
          : `w=${w.toFixed(2)} · SKIPS ${(res.linearSkippedFraction * 100).toFixed(0)}%`,
        PALETTE.blue
      );

      const pl = L.plot;
      ctx.save();
      ctx.beginPath();
      ctx.rect(L.arena.x, L.arena.y, L.arena.w, L.arena.h);
      ctx.clip();

      // Subtle hypervolume intuition shading above Pareto frontier inside reference r=(1.18, 1.12)
      const refScr = paretoToScreen(1.18, 1.12, pl);
      ctx.beginPath();
      res.frontier.forEach((pt, idx) => {
        const s = paretoToScreen(pt.j1, pt.j2, pl);
        if (idx === 0) ctx.moveTo(s.x, s.y);
        else ctx.lineTo(s.x, s.y);
      });
      ctx.lineTo(refScr.x, paretoToScreen(res.frontier[res.frontier.length - 1].j1, res.frontier[res.frontier.length - 1].j2, pl).y);
      ctx.lineTo(refScr.x, refScr.y);
      ctx.lineTo(paretoToScreen(res.frontier[0].j1, res.frontier[0].j2, pl).x, refScr.y);
      ctx.closePath();
      ctx.fillStyle = "rgba(42, 120, 214, 0.05)";
      ctx.fill();

      // Axes
      ctx.strokeStyle = PALETTE.mute;
      ctx.lineWidth = 1.2;
      ctx.beginPath();
      ctx.moveTo(pl.x, pl.y);
      ctx.lineTo(pl.x, pl.y + pl.h);
      ctx.lineTo(pl.x + pl.w, pl.y + pl.h);
      ctx.stroke();

      ctx.font = '600 10px ui-monospace, SFMono-Regular, Menlo, monospace';
      ctx.fillStyle = PALETTE.sub;
      ctx.textAlign = "center";
      ctx.fillText("Objective J₁ (Aerodynamic Drag C_D) →", pl.x + pl.w * 0.5, pl.y + pl.h + 20);
      ctx.save();
      ctx.translate(pl.x - (safe.w < 420 ? 24 : 32), pl.y + pl.h * 0.5);
      ctx.rotate(-Math.PI / 2);
      ctx.fillText("Objective J₂ (Mass) →", 0, 0);
      ctx.restore();

      // Dominated feasible cloud
      for (const d of res.dominatedCloud) {
        const s = paretoToScreen(d.x, d.y, pl);
        ctx.beginPath();
        ctx.arc(s.x, s.y, 3, 0, Math.PI * 2);
        ctx.fillStyle = "rgba(148, 163, 184, 0.38)";
        ctx.fill();
      }
      ctx.font = '500 8.5px ui-monospace, SFMono-Regular, Menlo, monospace';
      ctx.fillStyle = PALETTE.mute;
      ctx.textAlign = "right";
      ctx.fillText("Dominated (HV ref r)", refScr.x - 4, refScr.y + 10);

      // Draw Pareto curve segments (blue on convex hull, amber/orange inside non-convex indent)
      for (let i = 0; i < res.frontier.length - 1; i++) {
        const a = res.frontier[i];
        const b = res.frontier[i + 1];
        const sa = paretoToScreen(a.j1, a.j2, pl);
        const sb = paretoToScreen(b.j1, b.j2, pl);
        ctx.beginPath();
        ctx.moveTo(sa.x, sa.y);
        ctx.lineTo(sb.x, sb.y);
        ctx.strokeStyle = a.inNonConvexIndent ? PALETTE.orange : PALETTE.blue;
        ctx.lineWidth = a.inNonConvexIndent ? 3.5 : 3.0;
        ctx.stroke();
      }

      // Linear scalarization tangent line w*J1 + (1-w)*J2 = c_lin clipped to [0.1, 1.25] x [0.05, 1.20]
      const cLin = w * res.linearChoice.j1 + (1 - w) * res.linearChoice.j2;
      const clipPts: { j1: number; j2: number }[] = [];
      const addIfInBox = (j1: number, j2: number) => {
        if (j1 >= 0.1 - 1e-9 && j1 <= 1.25 + 1e-9 && j2 >= 0.05 - 1e-9 && j2 <= 1.20 + 1e-9) {
          const c1 = clamp(j1, 0.1, 1.25);
          const c2 = clamp(j2, 0.05, 1.20);
          if (!clipPts.some((p) => Math.hypot(p.j1 - c1, p.j2 - c2) < 1e-6)) {
            clipPts.push({ j1: c1, j2: c2 });
          }
        }
      };
      if (Math.abs(1 - w) > 1e-6) {
        addIfInBox(0.1, (cLin - w * 0.1) / (1 - w));
        addIfInBox(1.25, (cLin - w * 1.25) / (1 - w));
      }
      if (Math.abs(w) > 1e-6) {
        addIfInBox((cLin - (1 - w) * 0.05) / w, 0.05);
        addIfInBox((cLin - (1 - w) * 1.20) / w, 1.20);
      }
      if (clipPts.length >= 2) {
        clipPts.sort((a, b) => a.j1 - b.j1 || a.j2 - b.j2);
        const sL0 = paretoToScreen(clipPts[0].j1, clipPts[0].j2, pl);
        const sL1 = paretoToScreen(clipPts[clipPts.length - 1].j1, clipPts[clipPts.length - 1].j2, pl);
        ctx.beginPath();
        ctx.moveTo(sL0.x, sL0.y);
        ctx.lineTo(sL1.x, sL1.y);
        ctx.strokeStyle = "rgba(227, 73, 72, 0.55)";
        ctx.lineWidth = 1.6;
        ctx.setLineDash([6, 4]);
        ctx.stroke();
        ctx.setLineDash([]);
      }

      // Epsilon bound line J2 = eps
      const epsRight = paretoToScreen(1.22, eps, pl);
      if (showEps) {
        const epsLeft = paretoToScreen(0.1, eps, pl);
        ctx.beginPath();
        ctx.moveTo(epsLeft.x, epsLeft.y);
        ctx.lineTo(epsRight.x, epsRight.y);
        ctx.strokeStyle = "rgba(98, 80, 214, 0.6)";
        ctx.lineWidth = 1.5;
        ctx.setLineDash([4, 3]);
        ctx.stroke();
        ctx.setLineDash([]);
      }

      // Utopia point z* (always visible when chebyshev or pareto shown, explicitly labeled!)
      const utScr = paretoToScreen(res.utopia.x, res.utopia.y, pl);
      ctx.beginPath();
      ctx.arc(utScr.x, utScr.y, 4.5, 0, Math.PI * 2);
      ctx.fillStyle = PALETTE.slate;
      ctx.fill();
      drawPillLabel(ctx, "z* (Utopia)", utScr.x + 28, utScr.y - 10, {
        color: PALETTE.slate,
        bg: "#f8fafc",
        border: PALETTE.line,
        font: '600 8.5px ui-monospace, SFMono-Regular, Menlo, monospace',
        bounds: pl
      });

      // Chebyshev L_inf box corner at chebyshevChoice
      const chebScr = paretoToScreen(res.chebyshevChoice.j1, res.chebyshevChoice.j2, pl);
      if (showCheb) {
        drawDashedLeader(ctx, utScr.x, utScr.y, chebScr.x, chebScr.y, PALETTE.green);
        ctx.beginPath();
        ctx.moveTo(chebScr.x, pl.y);
        ctx.lineTo(chebScr.x, chebScr.y);
        ctx.lineTo(pl.x + pl.w, chebScr.y);
        ctx.strokeStyle = "rgba(27, 175, 122, 0.55)";
        ctx.lineWidth = 1.4;
        ctx.stroke();
      }

      // Highlight solution markers
      const linScr = paretoToScreen(res.linearChoice.j1, res.linearChoice.j2, pl);
      const epsScr = paretoToScreen(res.epsilonChoice.j1, res.epsilonChoice.j2, pl);

      const drawDot = (p: Vec2, color: string, r: number) => {
        ctx.beginPath();
        ctx.arc(p.x, p.y, r, 0, Math.PI * 2);
        ctx.fillStyle = color;
        ctx.fill();
        ctx.strokeStyle = PALETTE.white;
        ctx.lineWidth = 2;
        ctx.stroke();
      };

      drawDot(linScr, PALETTE.red, 6.5);
      if (showCheb) drawDot(chebScr, PALETTE.green, 7);
      if (showEps) drawDot(epsScr, PALETTE.purple, 5.5);

      drawPillLabel(ctx, "Linear", linScr.x - 24, linScr.y - 16, {
        color: PALETTE.red,
        bg: "#fef2f2",
        border: "#fecaca",
        bounds: pl
      });
      if (showCheb) {
        drawPillLabel(ctx, "Chebyshev", chebScr.x + 36, chebScr.y - 16, {
          color: PALETTE.green,
          bg: "#f0fdf4",
          border: "#bbf7d0",
          bounds: pl
        });
      }

      // Drag handles: weight slider placed cleanly in upper margin when < 450px so it never overlaps curves
      const wBarX = pl.x + pl.w * (0.18 + 0.64 * w);
      const wBarY = safe.w < 450 ? L.arena.y + 12 : pl.y + 12;
      if (isHandleFocused(state, "weight")) {
        ctx.strokeStyle = PALETTE.line;
        ctx.lineWidth = 3;
        ctx.beginPath();
        ctx.moveTo(pl.x + pl.w * 0.18, wBarY);
        ctx.lineTo(pl.x + pl.w * 0.82, wBarY);
        ctx.stroke();

        drawDragHandle(
          ctx,
          { id: "weight", x: wBarX, y: wBarY, radius: 7.5, label: `w=${w.toFixed(2)}` },
          {
            hovered: hoveredHandle === "weight",
            active: activeHandle === "weight",
            accent: PALETTE.blue,
            labelOffsetY: 16,
            bounds: L.arena
          }
        );
      }
      if (showEps && isHandleFocused(state, "eps")) {
        drawDragHandle(
          ctx,
          { id: "eps", x: epsRight.x - 6, y: epsRight.y, radius: 7.5, label: `ε=${eps.toFixed(2)}` },
          {
            hovered: hoveredHandle === "eps",
            active: activeHandle === "eps",
            accent: PALETTE.purple,
            labelOffsetY: -18,
            bounds: L.arena
          }
        );
      }

      ctx.restore();

      if (!showLegend) {
        return;
      }

      // Footer (Sandbox / legend layer)
      drawRoundedBox(ctx, L.footer.x, L.footer.y, L.footer.w, L.footer.h, 12, {
        fill: "rgba(255,255,255,0.92)",
        stroke: PALETTE.line,
        shadow: true
      });
      ctx.save();
      const narrowFoot = L.footer.w < 460;
      ctx.font = narrowFoot
        ? '600 9px Inter, ui-sans-serif, system-ui, sans-serif'
        : L.compactH
        ? '600 10px Inter, ui-sans-serif, system-ui, sans-serif'
        : '600 11px Inter, ui-sans-serif, system-ui, sans-serif';
      ctx.fillStyle = PALETTE.ink;
      ctx.textAlign = "left";
      ctx.textBaseline = "middle";
      ctx.fillText(
        narrowFoot
          ? "Orange Arc = Non-Convex Indent (Linear Skips)"
          : "Orange Arc = Non-Convex Pareto Indent (Skipped by Linear w·J₁ + (1−w)·J₂)",
        L.footer.x + 12,
        L.footer.y + (L.compactH ? 18 : 22),
        Math.max(120, L.footer.w - 24)
      );
      ctx.font = narrowFoot
        ? '500 8.5px ui-monospace, SFMono-Regular, Menlo, monospace'
        : L.compactH
        ? '500 9.5px ui-monospace, SFMono-Regular, Menlo, monospace'
        : '500 10.5px ui-monospace, SFMono-Regular, Menlo, monospace';
      ctx.fillStyle = PALETTE.sub;
      ctx.fillText(
        narrowFoot
          ? `Chebyshev t=${res.chebyshevChoice.t.toFixed(2)} · ε-cap J₂≤${eps.toFixed(2)} → t=${res.epsilonChoice.t.toFixed(2)}`
          : `Chebyshev lands inside indent at t=${res.chebyshevChoice.t.toFixed(2)} · ε-cap J₂ ≤ ${eps.toFixed(2)} at t=${res.epsilonChoice.t.toFixed(2)}`,
        L.footer.x + 12,
        L.footer.y + (L.compactH ? 42 : 48),
        Math.max(120, L.footer.w - 24)
      );
      ctx.restore();
      return;
    }

    if (mode === "ego") {
      const L = computeEgoLayout(safe);
      const gp = evalGpOnGrid(sim, params, 101);
      const ls = getEffectiveLengthscale(sim, params);
      const showTruth = Boolean(params.showGroundTruth ?? true);

      drawPanelFrame(
        ctx,
        L.gpFrame.x,
        L.gpFrame.y,
        L.gpFrame.w,
        L.gpFrame.h,
        L.gpFrame.w < 430
          ? "Matérn-5/2 GP Posterior (Tap Plot)"
          : "Exact Cholesky Matérn-5/2 GP Posterior (Click Plot to Evaluate)",
        `N=${sim.egoX.length} · l=${ls.toFixed(2)}`,
        PALETTE.blue
      );
      drawPanelFrame(
        ctx,
        L.eiFrame.x,
        L.eiFrame.y,
        L.eiFrame.w,
        L.eiFrame.h,
        L.eiFrame.w < 430
          ? "Expected Improvement EI(x)"
          : "Closed-Form Expected Improvement Acquisition EI(x)",
        `argmax EI = ${gp.bestEiX.toFixed(3)}`,
        PALETTE.purple
      );

      const gpp = L.gpPlot;
      const yMin = -0.05;
      const yMax = 1.15;
      const toGpScr = (x: number, y: number): Vec2 => ({
        x: gpp.x + x * gpp.w,
        y: gpp.y + (1 - clamp((y - yMin) / (yMax - yMin), 0, 1)) * gpp.h
      });

      ctx.save();
      ctx.beginPath();
      ctx.rect(L.gpFrame.x + 8, L.gpFrame.y + 34, L.gpFrame.w - 16, L.gpFrame.h - 42);
      ctx.clip();

      // +/- 2 sigma confidence ribbon
      ctx.beginPath();
      gp.xTest.forEach((x, i) => {
        const p = toGpScr(x, gp.mean[i] + 2 * gp.std[i]);
        if (i === 0) ctx.moveTo(p.x, p.y);
        else ctx.lineTo(p.x, p.y);
      });
      for (let i = gp.xTest.length - 1; i >= 0; i--) {
        const p = toGpScr(gp.xTest[i], gp.mean[i] - 2 * gp.std[i]);
        ctx.lineTo(p.x, p.y);
      }
      ctx.closePath();
      ctx.fillStyle = "rgba(42, 120, 214, 0.16)";
      ctx.fill();

      // Ground truth hidden objective
      if (showTruth) {
        ctx.beginPath();
        gp.xTest.forEach((x, i) => {
          const p = toGpScr(x, hiddenEgoObjective(x));
          if (i === 0) ctx.moveTo(p.x, p.y);
          else ctx.lineTo(p.x, p.y);
        });
        ctx.strokeStyle = "rgba(100, 116, 139, 0.6)";
        ctx.lineWidth = 1.5;
        ctx.setLineDash([5, 4]);
        ctx.stroke();
        ctx.setLineDash([]);
      }

      // f_min horizontal line
      const fMinY = toGpScr(0, gp.fMin).y;
      ctx.beginPath();
      ctx.moveTo(gpp.x, fMinY);
      ctx.lineTo(gpp.x + gpp.w, fMinY);
      ctx.strokeStyle = "rgba(27, 175, 122, 0.55)";
      ctx.lineWidth = 1.2;
      ctx.setLineDash([3, 3]);
      ctx.stroke();
      ctx.setLineDash([]);

      // Posterior mean curve
      ctx.beginPath();
      gp.xTest.forEach((x, i) => {
        const p = toGpScr(x, gp.mean[i]);
        if (i === 0) ctx.moveTo(p.x, p.y);
        else ctx.lineTo(p.x, p.y);
      });
      ctx.strokeStyle = PALETTE.blue;
      ctx.lineWidth = 2.4;
      ctx.stroke();

      // Observed points
      for (let i = 0; i < sim.egoX.length; i++) {
        const sp = toGpScr(sim.egoX[i], sim.egoY[i]);
        const isBest = Math.abs(sim.egoY[i] - gp.fMin) < 1e-9;
        ctx.beginPath();
        ctx.arc(sp.x, sp.y, isBest ? 6 : 4.5, 0, Math.PI * 2);
        ctx.fillStyle = isBest ? PALETTE.green : PALETTE.ink;
        ctx.fill();
        ctx.strokeStyle = PALETTE.white;
        ctx.lineWidth = 1.6;
        ctx.stroke();
      }

      // Probe drag handle & Lengthscale handle
      const pIdx = Math.min(
        gp.xTest.length - 1,
        Math.max(0, Math.round(sim.probeX * (gp.xTest.length - 1)))
      );
      const pScr = toGpScr(sim.probeX, gp.mean[pIdx]);
      if (isHandleFocused(state, "probe")) {
        drawDragHandle(
          ctx,
          { id: "probe", x: pScr.x, y: pScr.y, radius: 8, label: `Probe x=${sim.probeX.toFixed(2)}` },
          {
            hovered: hoveredHandle === "probe",
            active: activeHandle === "probe",
            accent: PALETTE.orange,
            bounds: L.gpFrame
          }
        );
      }

      // Lengthscale mini-bar (above plot on compact screens so it never touches GP curves)
      if (isHandleFocused(state, "lengthscale")) {
        const lsNorm = clamp((ls - 0.05) / 0.3, 0, 1);
        const lsX = L.lsBar.x + lsNorm * L.lsBar.w;
        const barY = L.compact ? L.lsBar.y + 8 : L.lsBar.y + 18;
        ctx.strokeStyle = PALETTE.line;
        ctx.lineWidth = 3;
        ctx.beginPath();
        ctx.moveTo(L.lsBar.x, barY);
        ctx.lineTo(L.lsBar.x + L.lsBar.w, barY);
        ctx.stroke();
        drawDragHandle(
          ctx,
          { id: "lengthscale", x: lsX, y: barY, radius: 6.5, label: `l=${ls.toFixed(2)}` },
          {
            hovered: hoveredHandle === "lengthscale",
            active: activeHandle === "lengthscale",
            accent: PALETTE.purple,
            labelOffsetY: 16,
            bounds: L.gpFrame
          }
        );
      }

      ctx.restore();

      // EI Panel
      const eip = L.eiPlot;
      const maxEi = 0.16;
      const rawMaxEi = Math.max(0, ...gp.ei);

      // Compact 0 and 0.16 y-ticks inside EI frame
      ctx.save();
      ctx.font = "500 8px ui-monospace, monospace";
      ctx.fillStyle = PALETTE.sub;
      ctx.textAlign = "right";
      ctx.textBaseline = "middle";
      ctx.fillText("0.16", eip.x - 4, eip.y + 3);
      if (eip.h >= 18) {
        ctx.fillText("0", eip.x - 4, eip.y + eip.h);
      }
      ctx.restore();

      ctx.save();
      ctx.beginPath();
      ctx.rect(eip.x, eip.y, eip.w, eip.h);
      ctx.clip();

      ctx.beginPath();
      ctx.moveTo(eip.x, eip.y + eip.h);
      gp.xTest.forEach((x, i) => {
        const sx = eip.x + x * eip.w;
        const sy = eip.y + (1 - clamp(gp.ei[i] / maxEi, 0, 1)) * eip.h;
        ctx.lineTo(sx, sy);
      });
      ctx.lineTo(eip.x + eip.w, eip.y + eip.h);
      ctx.closePath();
      ctx.fillStyle = "rgba(98, 80, 214, 0.18)";
      ctx.fill();

      ctx.beginPath();
      gp.xTest.forEach((x, i) => {
        const sx = eip.x + x * eip.w;
        const sy = eip.y + (1 - clamp(gp.ei[i] / maxEi, 0, 1)) * eip.h;
        if (i === 0) ctx.moveTo(sx, sy);
        else ctx.lineTo(sx, sy);
      });
      ctx.strokeStyle = PALETTE.purple;
      ctx.lineWidth = 2.2;
      ctx.stroke();

      // Peak EI marker
      const bestX = eip.x + gp.bestEiX * eip.w;
      ctx.beginPath();
      ctx.moveTo(bestX, eip.y);
      ctx.lineTo(bestX, eip.y + eip.h);
      ctx.strokeStyle = PALETTE.green;
      ctx.lineWidth = 1.6;
      ctx.setLineDash([4, 3]);
      ctx.stroke();
      ctx.setLineDash([]);
      if (rawMaxEi > maxEi) {
        ctx.font = "600 8px ui-monospace, monospace";
        ctx.fillStyle = PALETTE.purple;
        ctx.textAlign = "left";
        ctx.textBaseline = "top";
        ctx.fillText(`↑ ${rawMaxEi.toFixed(2)}`, eip.x + 4, eip.y + 2);
      }
      drawPillLabel(
        ctx,
        `Next EI* x=${gp.bestEiX.toFixed(2)}`,
        clamp(bestX, eip.x + 56, eip.x + eip.w - 56),
        eip.y + 12,
        { color: PALETTE.green, bg: "#f0fdf4", border: "#bbf7d0", bounds: L.eiFrame }
      );
      ctx.restore();
      return;
    }

    // Operators: Generalization & Permutation Test
    const L = computeOpLayout(safe);
    const permuted = Boolean(params.permuteMesh ?? true);
    const bench = evaluateOperatorPermutationBenchmark({
      camber: sim.camber,
      thickness: sim.thickness,
      permuted
    });

    drawPanelFrame(
      ctx,
      L.topFrame.x,
      L.topFrame.y,
      L.topFrame.w,
      L.topFrame.h,
      L.topFrame.w < 430
        ? "Surface C_p(x/c) vs Vertex Permutation"
        : "Surface C_p(x/c) Surrogates Under Vertex-ID Permutation",
      permuted ? "VERTEX IDs PERMUTED" : "CANONICAL ORDER",
      permuted ? PALETTE.red : PALETTE.green
    );

    const cp = L.cpPlot;
    const toCpScr = (xc: number, val: number): Vec2 => ({
      x: cp.x + xc * cp.w,
      // Inverted Cp axis (suction peak negative up)
      y: cp.y + clamp((val + 1.9) / 2.4, -0.05, 1.05) * cp.h
    });

    ctx.save();
    ctx.beginPath();
    ctx.rect(L.topFrame.x + 6, L.topFrame.y + 24, L.topFrame.w - 12, L.topFrame.h - 28);
    ctx.clip();

    // 4-curve legend row above plot
    drawPillRow(
      ctx,
      [
        { text: "True Cp", color: PALETTE.ink, border: PALETTE.line, bg: "#ffffff" },
        { text: "Fixed-Mesh POD", color: PALETTE.red, border: "#fecaca", bg: "#fef2f2" },
        { text: "DeepONet", color: PALETTE.blue, border: "#bfdbfe", bg: "#eff6ff" },
        { text: "Shape-DINO", color: PALETTE.green, border: "#bbf7d0", bg: "#f0fdf4" }
      ],
      cp.x,
      L.topFrame.y + (L.topFrame.h < 148 ? 24 : 33),
      cp.w,
      {
        align: "left",
        font: '600 8.5px ui-monospace, SFMono-Regular, Menlo, monospace',
        rowH: 16,
        padX: 4,
        padY: 1
      }
    );

    // Axes & axis titles
    ctx.strokeStyle = PALETTE.line;
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(cp.x, cp.y);
    ctx.lineTo(cp.x, cp.y + cp.h);
    ctx.lineTo(cp.x + cp.w, cp.y + cp.h);
    ctx.stroke();

    ctx.font = '600 8.5px ui-monospace, SFMono-Regular, Menlo, monospace';
    ctx.fillStyle = PALETTE.sub;
    ctx.textAlign = "center";
    ctx.fillText("Chord x/c (0 → 1)", cp.x + cp.w * 0.5, cp.y + cp.h + 13);
    ctx.save();
    ctx.translate(cp.x - (safe.w < 420 ? 22 : 28), cp.y + cp.h * 0.5);
    ctx.rotate(-Math.PI / 2);
    ctx.fillText("-Cp (suction up)", 0, 0);
    ctx.restore();

    const drawSeries = (vals: number[], color: string, lw: number, dash: number[] = []) => {
      ctx.beginPath();
      bench.xCoords.forEach((xc, i) => {
        const s = toCpScr(xc, vals[i]);
        if (i === 0) ctx.moveTo(s.x, s.y);
        else ctx.lineTo(s.x, s.y);
      });
      ctx.strokeStyle = color;
      ctx.lineWidth = lw;
      ctx.setLineDash(dash);
      ctx.stroke();
      ctx.setLineDash([]);
    };

    const podVals = permuted ? bench.predPermuted.fixed_pod : bench.predCanonical.fixed_pod;
    const deepVals = permuted ? bench.predPermuted.deeponet : bench.predCanonical.deeponet;
    const dinoVals = permuted ? bench.predPermuted.shape_dino : bench.predCanonical.shape_dino;

    drawSeries(podVals, PALETTE.red, permuted ? 1.3 : 1.8, permuted ? [2, 2] : []);
    drawSeries(bench.trueCp, PALETTE.ink, 2.5);
    drawSeries(deepVals, PALETTE.blue, 1.8, [5, 3]);
    drawSeries(dinoVals, PALETTE.green, 2.0);

    // Airfoil silhouette inset morphing live with sim.camber and sim.thickness
    const insW = Math.min(cp.w * 0.44, 150);
    const insH = Math.min(cp.h * 0.36, 44);
    const insX = cp.x + cp.w - insW - 6;
    const insY = cp.y + 6;
    drawRoundedBox(ctx, insX, insY, insW, insH, 8, {
      fill: "rgba(248, 250, 252, 0.92)",
      stroke: PALETTE.line
    });
    const afX0 = insX + 10;
    const afW = insW - 20;
    const afCy = insY + insH * 0.56;
    const afScaleY = insH * 1.45;
    const camberAt = (xc: number) => sim.camber * 4 * xc * (1 - xc);
    const halfThickAt = (xc: number) =>
      sim.thickness * (0.2969 * Math.sqrt(Math.max(1e-4, xc)) - 0.126 * xc - 0.3516 * xc * xc + 0.2843 * xc ** 3 - 0.1015 * xc ** 4) * 2.4;
    ctx.beginPath();
    for (let i = 0; i <= 28; i++) {
      const xc = i / 28;
      const sx = afX0 + xc * afW;
      const sy = afCy - (camberAt(xc) + halfThickAt(xc)) * afScaleY;
      if (i === 0) ctx.moveTo(sx, sy);
      else ctx.lineTo(sx, sy);
    }
    for (let i = 28; i >= 0; i--) {
      const xc = i / 28;
      const sx = afX0 + xc * afW;
      const sy = afCy - (camberAt(xc) - halfThickAt(xc)) * afScaleY;
      ctx.lineTo(sx, sy);
    }
    ctx.closePath();
    ctx.fillStyle = "rgba(42, 120, 214, 0.20)";
    ctx.fill();
    ctx.strokeStyle = PALETTE.blue;
    ctx.lineWidth = 1.6;
    ctx.stroke();
    ctx.font = '600 7.5px ui-monospace, SFMono-Regular, Menlo, monospace';
    ctx.fillStyle = PALETTE.sub;
    ctx.textAlign = "left";
    ctx.fillText("Airfoil Profile", insX + 6, insY + 9);

    if (permuted) {
      drawPillLabel(ctx, "Fixed-Mesh POD EXPLODED!", cp.x + cp.w * 0.34, cp.y + 16, {
        color: PALETTE.red,
        bg: "#fef2f2",
        border: "#fecaca",
        bounds: L.topFrame
      });
    }

    // Draggable handles for camber & thickness
    const camX = cp.x + (sim.camber / 0.1) * cp.w * 0.45 + 16;
    const thkX = cp.x + cp.w * 0.55 + ((sim.thickness - 0.06) / 0.14) * cp.w * 0.38;
    const ctrlY = cp.y + cp.h - 14;
    if (isHandleFocused(state, "camber")) {
      drawDragHandle(
        ctx,
        { id: "camber", x: camX, y: ctrlY, radius: 7.5, label: `Camber ${(sim.camber * 100).toFixed(1)}%` },
        { hovered: hoveredHandle === "camber", active: activeHandle === "camber", accent: PALETTE.purple, bounds: L.topFrame }
      );
    }
    if (isHandleFocused(state, "thickness")) {
      drawDragHandle(
        ctx,
        { id: "thickness", x: thkX, y: ctrlY, radius: 7.5, label: `Thick ${(sim.thickness * 100).toFixed(0)}%` },
        { hovered: hoveredHandle === "thickness", active: activeHandle === "thickness", accent: PALETTE.orange, bounds: L.topFrame }
      );
    }

    ctx.restore();

    // Bottom Comparison Table Panel
    drawPanelFrame(
      ctx,
      L.botFrame.x,
      L.botFrame.y,
      L.botFrame.w,
      L.botFrame.h,
      L.botFrame.w < 430
        ? "Benchmark: L2 & Fréchet Error"
        : "Benchmark Comparison: Generalization & Fréchet Derivative Error",
      "DeepONet vs Shape-DINO vs Fixed-Mesh POD",
      PALETTE.purple
    );

    const bb = L.barBox;
    const rowH = bb.h / 3;
    ctx.save();
    bench.rows.forEach((row, idx) => {
      const ry = bb.y + idx * rowH + rowH * 0.5;
      const err = permuted ? row.permutedL2 : row.canonicalL2;
      const isBad = row.id === "fixed_pod" && permuted;
      const cleanName =
        row.id === "fixed_pod"
          ? "Fixed-Mesh POD"
          : row.id === "deeponet"
            ? L.compact
              ? "DeepONet"
              : "DeepONet (branch·trunk)"
            : L.compact
              ? "Shape-DINO"
              : "Shape-DINO (Fréchet)";

      ctx.font = L.compact
        ? '700 9.5px ui-monospace, SFMono-Regular, Menlo, monospace'
        : '700 11px ui-monospace, SFMono-Regular, Menlo, monospace';
      ctx.fillStyle = isBad ? PALETTE.red : PALETTE.ink;
      ctx.textAlign = "left";
      ctx.textBaseline = "middle";
      ctx.fillText(cleanName, bb.x, ry, bb.w * 0.34);

      ctx.font = L.compact
        ? '600 9px ui-monospace, SFMono-Regular, Menlo, monospace'
        : '600 10.5px ui-monospace, SFMono-Regular, Menlo, monospace';
      ctx.fillStyle = isBad ? PALETTE.red : row.id === "shape_dino" ? PALETTE.green : PALETTE.blue;
      ctx.fillText(
        `L2=${err > 10 ? err.toFixed(1) : err.toFixed(4)} · ∇=${row.frechetGradError.toFixed(2)}`,
        bb.x + bb.w * 0.36,
        ry,
        bb.w * 0.36
      );

      drawPillLabel(
        ctx,
        row.permutationInvariant ? "INVARIANT" : isBad ? "20,680×" : "FRAGILE",
        bb.x + bb.w - (L.compact ? 36 : 54),
        ry,
        {
          color: row.permutationInvariant ? PALETTE.green : PALETTE.red,
          bg: row.permutationInvariant ? "#f0fdf4" : "#fef2f2",
          border: row.permutationInvariant ? "#bbf7d0" : "#fecaca",
          font: L.compact ? '600 8px ui-monospace, SFMono-Regular, Menlo, monospace' : undefined,
          bounds: L.botFrame
        }
      );
    });
    ctx.restore();
  },
  getHandles(safe, state) {
    const { sim, params } = state;
    const mode = String(params.mode ?? "pareto") as Lab25Mode;

    if (mode === "pareto") {
      const showLegend = hasLayer(state, "legend");
      const showEps = hasLayer(state, "epsilon");
      const L = computeParetoLayout(safe, showLegend);
      const w = getEffectiveWeight(sim, params);
      const eps = getEffectiveEps(sim, params);
      const wBarX = L.plot.x + L.plot.w * (0.18 + 0.64 * w);
      const wBarY = safe.w < 450 ? L.arena.y + 12 : L.plot.y + 12;
      const epsRight = paretoToScreen(1.22, eps, L.plot);
      const out: DragHandle[] = [];
      if (isHandleFocused(state, "weight")) {
        out.push({ id: "weight", x: wBarX, y: wBarY, radius: 8.5 });
      }
      if (showEps && isHandleFocused(state, "eps")) {
        out.push({ id: "eps", x: epsRight.x - 6, y: epsRight.y, radius: 8.5 });
      }
      return out;
    }

    if (mode === "ego") {
      const L = computeEgoLayout(safe);
      const gp = evalGpOnGrid(sim, params, 101);
      const ls = getEffectiveLengthscale(sim, params);
      const pIdx = Math.min(
        gp.xTest.length - 1,
        Math.max(0, Math.round(sim.probeX * (gp.xTest.length - 1)))
      );
      const pScrX = L.gpPlot.x + sim.probeX * L.gpPlot.w;
      const pScrY =
        L.gpPlot.y +
        (1 - clamp((gp.mean[pIdx] + 0.05) / 1.2, 0, 1)) * L.gpPlot.h;
      const lsNorm = clamp((ls - 0.05) / 0.3, 0, 1);
      const lsBarY = L.compact ? L.lsBar.y + 8 : L.lsBar.y + 18;
      return [
        { id: "probe", x: pScrX, y: pScrY, radius: 8.5 },
        { id: "lengthscale", x: L.lsBar.x + lsNorm * L.lsBar.w, y: lsBarY, radius: 7.5 }
      ].filter((h) => isHandleFocused(state, h.id));
    }

    const L = computeOpLayout(safe);
    const camX = L.cpPlot.x + (sim.camber / 0.1) * L.cpPlot.w * 0.45 + 16;
    const thkX =
      L.cpPlot.x +
      L.cpPlot.w * 0.55 +
      ((sim.thickness - 0.06) / 0.14) * L.cpPlot.w * 0.38;
    const ctrlY = L.cpPlot.y + L.cpPlot.h - 14;
    return [
      { id: "camber", x: camX, y: ctrlY, radius: 8.5 },
      { id: "thickness", x: thkX, y: ctrlY, radius: 8.5 }
    ].filter((h) => isHandleFocused(state, h.id));
  },
  onDrag(handleId, ctx, sim) {
    const mode = String(ctx.params.mode ?? "pareto") as Lab25Mode;
    if (mode === "pareto") {
      const showLegend = lastParetoLegendMap.get(sim) ?? true;
      const L = computeParetoLayout(ctx.safe, showLegend);
      if (handleId === "weight") {
        const norm = (ctx.x - (L.plot.x + L.plot.w * 0.18)) / (L.plot.w * 0.64);
        sim.weight = clamp(norm, 0.05, 0.95);
      } else if (handleId === "eps") {
        const ny = 1 - (ctx.y - L.plot.y) / L.plot.h;
        sim.epsilonBound = clamp(0.05 + ny * 1.15, 0.16, 0.95);
      }
      return;
    }

    if (mode === "ego") {
      const L = computeEgoLayout(ctx.safe);
      if (handleId === "probe") {
        sim.probeX = clamp((ctx.x - L.gpPlot.x) / L.gpPlot.w, 0.01, 0.99);
      } else if (handleId === "lengthscale") {
        const norm = clamp((ctx.x - L.lsBar.x) / L.lsBar.w, 0, 1);
        sim.gpLengthscale = 0.05 + norm * 0.3;
      }
      return;
    }

    const L = computeOpLayout(ctx.safe);
    if (handleId === "camber") {
      const norm = clamp((ctx.x - L.cpPlot.x - 16) / (L.cpPlot.w * 0.45), 0, 1);
      sim.camber = norm * 0.1;
    } else if (handleId === "thickness") {
      const norm = clamp(
        (ctx.x - (L.cpPlot.x + L.cpPlot.w * 0.55)) / (L.cpPlot.w * 0.38),
        0,
        1
      );
      sim.thickness = 0.06 + norm * 0.14;
    }
  },
  onClick(ctx, sim) {
    const mode = String(ctx.params.mode ?? "pareto") as Lab25Mode;
    if (mode !== "ego") return false;
    const L = computeEgoLayout(ctx.safe);
    if (
      ctx.x >= L.gpPlot.x &&
      ctx.x <= L.gpPlot.x + L.gpPlot.w &&
      ctx.y >= L.gpPlot.y &&
      ctx.y <= L.gpPlot.y + L.gpPlot.h
    ) {
      const x = clamp((ctx.x - L.gpPlot.x) / L.gpPlot.w, 0.01, 0.99);
      sim.probeX = x;
      appendEgoSample(sim, x);
      return true;
    }
    return false;
  },
  Inspector: Lab25Inspector
};
