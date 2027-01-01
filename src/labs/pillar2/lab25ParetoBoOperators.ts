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
      id: "intro-0-overview",
      kicker: "Big Picture",
      title: "Overview: Pareto, EGO & Operators",
      body: "In real aircraft design, you rarely optimize just one number: making a wing lighter almost always raises aerodynamic drag. In this lab, you will explore three pillars of modern engineering optimization: sweeping multi-objective tradeoffs without blind spots, searching expensive simulators with Gaussian Processes, and predicting full wing pressure fields with coordinate neural operators.",
      callout: "Non-convex Chebyshev/ε Pareto reachability, exact Cholesky Matérn-5/2 GP + Expected Improvement, and permutation-invariant Shape-DINO operators.",
      camera: { scale: 1.01 }
    },
    {
      id: "intro-1-pareto-hook",
      kicker: "Design Optimization",
      title: "Pareto Frontiers, Dominated Designs, and Hypervolume",
      body: "Plot aerodynamic **drag** $J_1(x)$ horizontally against structural **mass** $J_2(x)$ vertically, where bottom-left is better on both goals. Design $x_a$ **dominates** $x_b$ if it is at least as good on both axes and strictly better on at least one.\n\nLook at the scatter plot right now. Every gray dot is a **dominated** design beaten by a better wing, while the solid blue-and-orange curve is the **Pareto frontier** $\\mathcal{P}$ of best possible compromises. We score frontier quality by **hypervolume** $\\mathrm{HV}(\\mathcal{P}, r)$ (the faint shaded area dominated relative to poor reference corner $r$) and sweep compromises via **scalarization** (blending $J_1$ and $J_2$ into one score). Next, we see why the simplest weighted sum skips the best balanced designs.",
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
      body: "Slide 1 highlighted a thick orange inward-curving dent in the middle of the Pareto frontier. Imagine sliding a straight ruler upward from below against that curved bowl: the straight edge rests on the two outer blue shoulders and bridges straight across the dent without ever touching the middle.\n\nThat ruler is **linear scalarization** $\\min_x \\, w J_1(x) + (1 - w) J_2(x)$. Straight supporting lines can only touch the **lower convex hull**, silently skipping every balanced wing inside a non-convex indent.\n\nTwo simple fixes reach every single point on the frontier. **Weighted Chebyshev scalarization** pushes a green right-angle $L_\\infty$ box corner outward from the unreachable **utopia point** $z^* = (\\min J_1, \\min J_2)$ straight into the dent: $\\min_x \\max_{i \\in \\{1,2\\}} w_i(J_i(x) - z_i^*) + \\rho(J_1 + J_2)$ (with tiny tie-breaker $\\rho > 0$). Equally direct, the **epsilon-constraint method** minimizes drag $J_1(x)$ under a hard purple mass cap $J_2(x) \\le \\varepsilon$. Next, we ask how to optimize when every single physics run takes hours.",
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
      body: "Slides 1 and 2 traced dense Pareto curves assuming thousands of cheap runs. When one high-fidelity fluid or structural simulation costs hours, we only get a handful of black observed dots $(X, y)$. **Efficient Global Optimization (EGO)** fits a **Gaussian Process (GP)** to those sparse runs, giving both a smooth predicted mean $\\mu(x)$ (solid blue curve) and a calibrated uncertainty band $\\pm 2\\sigma(x)$ (shaded blue ribbon).\n\nHow does the GP decide how strongly two designs $x$ and $x'$ correlate? Using scaled distance $r = |x - x'| / l$ (with smoothness **lengthscale** $l > 0$ and signal variance $\\sigma_f^2$), the **Matérn-5/2 kernel** gives:\n\n$k_{5/2}(r) = \\sigma_f^2(1 + \\sqrt{5}r + \\tfrac{5}{3}r^2)e^{-\\sqrt{5}r}$\n\nGut-check its limits: at $r = 0$, correlation is maximal ($\\sigma_f^2$); as $r \\to \\infty$, it decays cleanly to `0`, yielding realistic twice-differentiable ($C^2$) curves without wavy ringing. Conditioning via exact **Cholesky factorization** $K + \\sigma_n^2 I = L L^T$ pinches uncertainty to $\\sigma(x_i) = 0$ at noiseless black dots and widens it across empty gaps, while **Log Marginal Likelihood** in the HUD scores lengthscale fit. Next, we turn that uncertainty ribbon into a smart next-query rule.",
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
      body: "Slide 3 gave us a predicted mean $\\mu(x)$ and uncertainty spread $\\sigma(x)$ at every untested design $x$. Where should we spend our next expensive cluster hour? Checking only where $\\mu(x)$ is lowest misses hidden valleys, while checking only where $\\sigma(x)$ is widest wastes runs on terrible hills.\n\n**Expected Improvement** balances both by computing the exact expected gain below our current best observation $f_{\\min}$:\n\n$\\mathrm{EI}(x) = (f_{\\min} - \\mu(x) - \\xi)\\Phi(Z) + \\sigma(x)\\phi(Z)$, where $Z = (f_{\\min} - \\mu(x) - \\xi) / \\sigma(x)$.\n\nUnpack both pieces: jitter $\\xi = 0.01$ guards against stagnation, and $\\Phi, \\phi$ are the standard normal CDF and PDF. The first term rewards **exploitation** (low predicted drag $\\mu(x) < f_{\\min}$), while the second rewards **exploration** (wide uncertainty $\\sigma(x)$). Gut-check an observed noiseless dot: there $\\sigma(x_i) = 0$ and $\\mu(x_i) \\ge f_{\\min}$, so purple $\\mathrm{EI}(x)$ plunges to `0` and never wastes duplicate runs, peaking at the green dashed line $\\arg\\max \\mathrm{EI}(x)$. Next, we scale from one scalar number to full surface pressure fields.",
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
      body: "Slides 3 and 4 optimized a single scalar drag value with Gaussian Processes. Full aerodynamic design predicts the entire pressure distribution along chord fraction $x/c \\in [0, 1]$ from nose to tail.\n\nEngineers normalize surface pressure into the dimensionless **pressure coefficient** $C_p(x/c) = (p(x) - p_\\infty) / (\\tfrac{1}{2}\\rho_\\infty U_\\infty^2)$, where $p_\\infty$, $\\rho_\\infty$, and $U_\\infty$ are freestream pressure, air density, and flight speed. We plot it **negative-up** ($-C_p$) so strong leading-edge suction lift rises as a tall peak.\n\nLook at the live wing inset inside the top panel: **camber** arches the centerline upward to boost lift, while **thickness** separates the upper and lower skins. On this canonical, fixed-order surface mesh, all three field surrogates below match true $-C_p(x/c)$ accurately. Next, we see what explodes when an automated CAD remesher changes vertex numbering.",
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
      body: "Slide 5 showed three field surrogates agreeing on a fixed canonical mesh. In automated CAD loops, however, remeshing a morphed wing shuffles vertex IDs unpredictably. That exposes a brutal **array-slot indexing artifact** in **Fixed-Mesh POD** (linear SVD modes tied to fixed array positions): shuffling node IDs scrambles nose and tail slots and explodes POD $L^2$ error from `0.013` up to `277.12`.\n\nHow do we make a field surrogate ignore vertex numbering? Evaluate it at continuous physical coordinates $(x, y)$ instead of array slots! **DeepONet** does exactly this via $\\mathcal{G}_\\theta(a)(x) = \\sum_{k=1}^p b_k(a)\\,t_k(x)$, pairing a shape-encoding **branch** $b_k(a)$ with a coordinate-query **trunk** $t_k(x)$ so predictions stay `100%` permutation-invariant.\n\n**Shape-DINO** goes one step further by adding **Hilbert-Schmidt Fréchet derivative supervision** $\\mathcal{L}_{\\text{DINO}} = \\|\\mathcal{G}_\\theta - \\mathcal{G}\\|^2 + \\lambda\\|D\\mathcal{G}_\\theta - D\\mathcal{G}\\|_{\\text{HS}}^2$ (echoing Sobolev training in Lab 2.2), cutting shape-gradient error roughly `9x`. Next, you will put Pareto indents, EGO probing, and mesh permutations to the test.",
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
      body: "On screen right now, the drag-versus-mass Pareto frontier runs from $t = 0$ (lowest drag, heaviest wing) to $t = 1$ (lightest wing, highest drag), with a recessed orange inward-curving arc in the middle. At starting weight $w = 0.35$, the red dashed linear tangent $w J_1 + (1 - w) J_2$ places the red optimum on the upper-left blue shoulder.\n\nAn optimization engineer claims that sweeping trade-off weight $w$ smoothly across $(0, 1)$ in a weighted linear sum will walk the optimal design continuously through every compromise on the frontier, including the balanced middle orange arc.\n\nFalsify that claim on the live frontier by exploring higher drag weights to see whether the red linear choice enters the orange indent or leaps straight across it.",
      tryPrompt:
        "Falsify the continuous-sweep claim by testing whether shifting linear trade-off priority toward drag guides the red choice into the orange indent or leaps past it.",
      presetPatch: { mode: "pareto", paretoWeight: 0.35, epsilonBound: 0.80 },
      visibleControls: ["paretoWeight"],
      visibleLayers: ["pareto", "linear", "legend"],
      focusHandles: ["weight"],
      hudIndices: [0, 3],
      usesClock: false,
      resetSimOnEnter: true,
      camera: { scale: 1.10, nx: 0.50, ny: 0.50 },
      goal: {
        prompt: "Falsify smooth Pareto traversal by pivoting linear priority past balance so the red choice leaps across the orange indent",
        hint: "As you tilt the straight supporting line $w J_1 + (1 - w) J_2 = c$ toward heavier drag weight $w$, can a flat line sliding up from below ever touch points recessed above the outer chord?",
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
        "You just refuted the continuous-sweep claim and exposed the lower-convex-hull limit of linear scalarization. Because every balanced wing inside the orange concave indent lies strictly above the straight chord connecting the two outer shoulders, no straight supporting line $w J_1 + (1 - w) J_2 = c$ can touch it for any $w \\in [0, 1]$, forcing a sudden jump from shoulder to shoulder.\n\nLinear weighting stays popular for its simplicity and smooth gradients, yet fails whenever nonlinear physics creates non-convex Pareto tradeoffs.",
      takeaway:
        "Linear weighted sums minimize along straight supporting hyperplanes, so they recover only the lower convex hull and jump blindly across concave Pareto indents.",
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
          body: "Step 1 proved that flat supporting lines bridge over concave indents. Pushing a sharp axis-aligned square corner into that same dent instead reaches cleanly into its deepest recess.\n\n**Weighted Chebyshev scalarization** builds that exact right-angle corner by expanding a green $L_\\infty$ box outward from utopia $z^*$ with tie-breaker $\\rho$, landing directly inside the orange arc. The **epsilon-constraint method** takes a second route: enforce a hard purple mass cap $J_2(x) \\le \\varepsilon$ and minimize drag $J_1(x)$ underneath. Next, test whether a simple mass cap can also unlock the concave compromise region.",
          callout: "Where flat linear tangents bridge over concave indents, Chebyshev corners and $\\varepsilon$-caps can step inside.",
          presetPatch: { mode: "pareto", paretoWeight: 0.52, epsilonBound: 0.72 },
          visibleLayers: ["pareto", "linear", "chebyshev", "epsilon", "legend"],
          focusHandles: [],
          hudIndices: [1, 2, 3],
          autoPlay: false,
          camera: { scale: 1.08, nx: 0.50, ny: 0.50 }
        }
      ],
      body: "On screen right now, all three methods appear on the same non-convex frontier. Red Linear sits stranded on the outer shoulder, green Chebyshev's $L_\\infty$ box reaches inside the orange arc, and the purple $\\varepsilon$-constraint ceiling currently sits high at $\\varepsilon = 0.80$, leaving the purple optimum on the upper shoulder too.\n\nA colleague claims that enforcing a plain mass cap $J_2 \\le \\varepsilon$ cannot enter the concave orange indent without rewriting the objective into a Chebyshev $L_\\infty$ max-norm.\n\nFalsify that claim on the live frontier by finding a mass-budget regime where the purple $\\varepsilon$-constraint optimum lands cleanly inside the orange non-convex indent.",
      tryPrompt:
        "Falsify the claim that mass caps cannot enter concave indents by finding a mass-ceiling regime where the purple ε-constraint optimum lands inside the orange indent.",
      presetPatch: { mode: "pareto", paretoWeight: 0.52, epsilonBound: 0.80 },
      visibleControls: ["epsilonBound", "paretoWeight"],
      visibleLayers: ["pareto", "linear", "chebyshev", "epsilon", "legend"],
      focusHandles: ["eps", "weight"],
      hudIndices: [0, 1, 2, 3],
      usesClock: false,
      resetSimOnEnter: true,
      camera: { scale: 1.10, nx: 0.50, ny: 0.50 },
      goal: {
        prompt: "Find a mass-ceiling regime where the purple ε-constraint optimum steps cleanly into the non-convex orange indent",
        hint: "In $\\min J_1(x)$ subject to $J_2(x) \\le \\varepsilon$, where must the horizontal purple line $J_2 = \\varepsilon$ slice relative to the orange arc to exclude the upper-left shoulder?",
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
        "You just proved that both non-linear formulations conquer concave Pareto indents. Slicing the feasible set with $J_2 \\le \\varepsilon$ chops off the heavy upper-left shoulder directly, steering minimum-drag optimization smoothly through every recessed orange compromise, matching the Bowman-Miettinen reachability of Chebyshev $L_\\infty$ boxes.\n\nThe practical tradeoff is feasibility versus anchor tuning: $\\varepsilon$-constraints map directly onto engineering mass limits yet turn infeasible if $\\varepsilon < z_2^*$, whereas Chebyshev stays feasible for every weight vector but requires estimating utopia $z^*$.",
      takeaway:
        "Both weighted Chebyshev $L_\\infty$ boxes and $\\varepsilon$-constraints recover every non-convex Pareto design, trading utopia-anchor estimation against hard-budget infeasibility risk.",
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
          body: "Steps 1 and 2 traced dense Pareto frontiers assuming thousands of fast evaluations. When each CFD or FEA run takes hours, **Efficient Global Optimization (EGO)** uses a **Matérn-5/2 Gaussian Process** conditioned via exact Cholesky factorization ($K + \\sigma_n^2 I = L L^T$) to model both predicted mean $\\mu(x)$ and uncertainty $\\pm 2\\sigma(x)$ from just a handful of black observed dots.\n\nBeneath the GP plot, closed-form **Expected Improvement** $\\mathrm{EI}(x) = (f_{\\min} - \\mu(x) - \\xi)\\Phi(Z) + \\sigma(x)\\phi(Z)$ scores where to run the next expensive simulation. Next, add new noiseless evaluations directly on the GP plot to test how uncertainty and acquisition peaks react.",
          callout: "Lengthscale $l$ governs smoothness; noiseless conditioning links posterior uncertainty $\\sigma(x)$ directly to where $\\mathrm{EI}(x)$ peaks.",
          presetPatch: { mode: "ego", gpLengthscale: 0.15, showGroundTruth: true },
          visibleLayers: ["ego"],
          focusHandles: [],
          hudIndices: [0, 1, 3],
          autoPlay: false,
          camera: { scale: 1.0, nx: 0.50, ny: 0.50 }
        }
      ],
      body: "On screen right now, the true physics curve starts hidden, leaving only four initial black evaluations, the Matérn-5/2 GP posterior (`±2σ` blue band), and the purple Expected Improvement curve $\\mathrm{EI}(x)$ underneath.\n\nA student spots the lowest already-evaluated black dot $f_{\\min}$ and predicts that $\\mathrm{EI}(x)$ should peak right at that winning dot so the optimizer concentrates further samples there.\n\nClick on the GP plot (or step EGO forward) to add new noiseless evaluations, optionally compare against the hidden truth curve, and check what happens to $\\sigma(x)$ and $\\mathrm{EI}(x)$ at every sampled dot before answering the Concept Check.",
      tryPrompt:
        "Add new noiseless evaluations on the GP plot to test where uncertainty and Expected Improvement peak relative to observed dots, then answer the Concept Check.",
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
          "After running a noiseless CFD evaluation at candidate $x_i$ that achieves the new best value $f_{\\min}$, why does Expected Improvement $\\mathrm{EI}(x_i)$ drop to exactly `0` at $x_i$ rather than peaking there, and what changes if measurements carry significant observation noise $\\sigma_n > 0$?",
        options: [
          "Matérn-5/2 kernels assign negative posterior variance at observed points, forcing $\\mathrm{EI}(x_i) = 0$ regardless of noise.",
          "With zero observation noise, exact GP conditioning collapses $\\sigma(x_i) \\to 0$ and $\\mu(x_i) = f_{\\min}$, leaving zero probability of beating $f_{\\min}$ at $x_i$; with nonzero noise $\\sigma_n > 0$, $\\sigma(x_i) > 0$ so re-sampling $x_i$ can still yield positive EI.",
          "EGO hard-codes a permanent exclusion radius of length $l$ around every evaluated dot even when $\\sigma_n > 0$.",
          "Expected Improvement depends only on lengthscale $l$ and ignores both $\\mu(x)$ and $\\sigma(x)$."
        ],
        correctIndex: 1,
        hint: "In $\\mathrm{EI}(x) = (f_{\\min} - \\mu(x) - \\xi)\\Phi(Z) + \\sigma(x)\\phi(Z)$, what are $\\mu(x_i)$ and $\\sigma(x_i)$ at a noiseless observation versus a noisy observation?",
        explanation:
          "In noiseless GP regression ($\\sigma_n = 0$), conditioning forces $\\mu(x_i) = y_i \\ge f_{\\min}$ and $\\sigma(x_i) = 0$, driving both terms of $\\mathrm{EI}(x_i)$ to zero so EGO shifts immediately to unexplored gaps. Under noisy physics ($\\sigma_n > 0$), posterior spread remains nonzero at $x_i$, allowing re-measurement to reduce noise uncertainty."
      },
      whyExplanation:
        "You just refuted the claim that EGO should re-sample the incumbent dot in noiseless optimization. Exact Cholesky conditioning collapses $\\sigma(x_i) \\to 0$ at every noiseless evaluation, driving $\\mathrm{EI}(x_i) = 0$ there and steering the next query peak into unexplored gaps combining low predicted mean $\\mu(x)$ with wide spread $\\sigma(x)$.\n\nThe practical caveat is lengthscale sensitivity: too small an $l$ forces wasted random exploration, whereas too large an $l$ over-smooths narrow valleys and under-estimates uncertainty.",
      takeaway:
        "Noiseless GP conditioning collapses $\\sigma(x_i) \\to 0$ and $\\mathrm{EI}(x_i) = 0$ at sampled dots, automatically steering EGO toward promising unexplored valleys.",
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
          body: "Step 3 used a Gaussian Process to optimize one scalar number. Now we scale up to predicting the entire aerodynamic pressure profile $-C_p(x/c)$ along a morphing wing paired with its live cross-section inset.\n\nIn automated CAD-to-CFD workflows, remeshing a morphed wing routinely shuffles vertex numbering (`[v_0, v_1, ...]`). Here we compare slot-indexed **Fixed-Mesh POD** (linear SVD modes) against coordinate-queried **DeepONet** ($\\sum_k b_k(a)t_k(x)$) and **Shape-DINO** (which adds Fréchet shape-derivative supervision). Next, test how all three field surrogates behave when a remesher shuffles mesh vertex IDs.",
          callout: "Compare Fixed-Mesh POD against coordinate-queried DeepONet and Shape-DINO as mesh numbering changes.",
          presetPatch: { mode: "operators", permuteMesh: false },
          visibleLayers: ["operators", "table"],
          focusHandles: [],
          hudIndices: [0, 1, 2],
          autoPlay: false,
          camera: { scale: 1.0, nx: 0.50, ny: 0.50 }
        }
      ],
      body: "On this canonical mesh order, Fixed-Mesh POD (`0.013` $L^2$ error), DeepONet, and Shape-DINO all match true wing pressure $-C_p(x/c)$ closely (you can also drag the Camber or Thickness handles to watch the wing and suction peak morph).\n\nSeeing POD's low canonical error, a simulation lead argues that simple fixed-mesh SVD modes are just as trustworthy as coordinate neural operators inside an automated CAD remeshing loop.\n\nFalsify that claim by subjecting all three field surrogates to vertex-ID permutation and comparing both field $L^2$ error and Fréchet gradient accuracy.",
      tryPrompt:
        "Falsify the fixed-mesh POD reliability claim by testing all three surrogates under CAD vertex-ID permutation (and optionally morphing camber or thickness).",
      presetPatch: { mode: "operators", permuteMesh: false },
      visibleControls: ["permuteMesh"],
      visibleLayers: ["operators", "table"],
      focusHandles: ["camber", "thickness"],
      hudIndices: [0, 1, 2, 3],
      usesClock: false,
      resetSimOnEnter: true,
      camera: { scale: 1.0, nx: 0.50, ny: 0.50 },
      goal: {
        prompt: "Test all three field surrogates under permuted mesh vertex IDs to expose POD failure versus coordinate operator invariance",
        hint: "What input does a fixed-vector POD mode read (array slot index $i$) versus what a DeepONet or Shape-DINO trunk network $t_k(x, y)$ reads when vertex IDs are shuffled?",
        check: (_sim, params) => Boolean(params.permuteMesh),
        progressText: (_sim, params) =>
          Boolean(params.permuteMesh)
            ? "Vertex IDs permuted: POD exploded while coordinate operators stayed invariant"
            : "Canonical mesh order active (test vertex-ID permutation)",
        insight:
          "Coordinate-queried trunks evaluate physics at continuous positions $(x, y)$, staying 100% invariant under arbitrary mesh renumbering."
      },
      whyExplanation:
        "You just refuted the claim that fixed-mesh POD survives automated CAD remeshing. Because POD ties each SVD basis entry to a fixed array index, shuffling vertex IDs pairs leading-edge coefficients with trailing-edge nodes and explodes $L^2$ error by four orders of magnitude (`0.013 -> 277.12`).\n\nDeepONet and Shape-DINO query continuous spatial coordinates $(x, y)$ through trunk $t_k(x)$, guaranteeing exact permutation equivariance $\\mathcal{G}_\\theta(a)(\\pi(X)) = \\pi(\\mathcal{G}_\\theta(a)(X))$, while Shape-DINO's Hilbert-Schmidt Fréchet supervision further cuts shape-gradient error `~9x`. The engineering tradeoff is inference cost: POD is blazingly fast when a fixed structured grid never changes, whereas coordinate operators buy remesh invariance and trustworthy adjoint gradients.",
      takeaway:
        "Coordinate-queried neural operators stay invariant under arbitrary CAD remeshing where fixed-mesh POD explodes, and Fréchet supervision keeps shape derivatives accurate.",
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
      title: "Pareto Dominance & Non-Convex Frontier Points",
      question:
        "Three feasible wing designs have (drag $J_1$, mass $J_2$) scores: $A = (0.20, 0.80)$, $B = (0.55, 0.55)$, and $C = (0.80, 0.20)$. Notice $B$ lies *above* the straight line connecting $A$ and $C$ (midpoint $(0.50, 0.50)$). A colleague claims $B$ must therefore be dominated and excluded from the Pareto frontier. What is the flaw in their claim?",
      options: [
        "$B$ is dominated because $(0.50, 0.50)$ is always a feasible wing design.",
        "$B$ is dominated by $A$ on both drag and mass.",
        "Neither $A$ nor $C$ beats $B$ on both objectives ($B$ beats $A$ in mass and beats $C$ in drag), so $B$ IS strictly Pareto-optimal and simply sits inside a non-convex indent unreachable by linear scalarization.",
        "$B$ lies on the Pareto frontier only if drag weight $w$ equals exactly $0.50$."
      ],
      correctIndex: 2,
      hint: "Does $A = (0.20, 0.80)$ beat $B = (0.55, 0.55)$ on both axes, or does $C = (0.80, 0.20)$ beat $B$ on both axes?",
      explanation:
        "Pareto dominance checks only feasible designs: $A$ has higher mass than $B$ (`0.80 > 0.55`) and $C$ has higher drag than $B$ (`0.80 > 0.55`), so neither dominates $B$. Sitting above the straight chord $AC$ merely means $B$ lies in a concave indent where linear scalarization skips it (`0.5(0.2+0.8) = 0.50 < 0.55`), while Chebyshev and $\\varepsilon$-constraint recover it cleanly.",
      presetPatch: { mode: "pareto", paretoWeight: 0.52, epsilonBound: 0.68 },
      visibleLayers: ["pareto", "linear", "legend"],
      camera: { scale: 1.05, nx: 0.50, ny: 0.50 }
    },
    {
      id: "lab25-q2",
      kicker: "Concept Check",
      title: "Evaluating Linear vs Chebyshev on a Concave Indent",
      question:
        "Using the same three designs $A = (0.20, 0.80)$, $B = (0.55, 0.55)$, $C = (0.80, 0.20)$ with utopia point $z^* = (0.20, 0.20)$ and equal weights $w_1 = w_2 = 0.5$, which design wins linear scalarization $0.5 J_1 + 0.5 J_2$, and which design wins Chebyshev scalarization $\\max_i 0.5(J_i - z_i^*)$?",
      options: [
        "Both linear and Chebyshev select $B = (0.55, 0.55)$.",
        "Linear picks $A$ or $C$ (score $0.50 < 0.55$ for $B$), whereas Chebyshev picks $B$ (score $\\max(0.175, 0.175) = 0.175 < 0.30$ for $A$ and $C$).",
        "Linear picks $B$ ($0.55$), whereas Chebyshev picks $A$ ($0.30$).",
        "Chebyshev cannot distinguish $A$, $B$, and $C$ because all three tie at $0.50$."
      ],
      correctIndex: 1,
      hint: "Compute $0.5(J_1 + J_2)$ versus $\\max(0.5(J_1 - 0.20),\\, 0.5(J_2 - 0.20))$ for $A$, $B$, and $C$?",
      explanation:
        "For linear sum, $A$ and $C$ score $0.50$ while $B$ scores $0.55$, so $B$ loses. For Chebyshev relative to $z^* = (0.20, 0.20)$, $A$ and $C$ score $0.5(0.80 - 0.20) = 0.30$, while $B$ scores $0.5(0.55 - 0.20) = 0.175$, winning easily inside the concave indent.",
      presetPatch: { mode: "pareto", paretoWeight: 0.52, epsilonBound: 0.80 },
      visibleLayers: ["pareto", "linear", "legend"],
      camera: { scale: 1.08, nx: 0.50, ny: 0.50 }
    },
    {
      id: "lab25-q3",
      kicker: "Concept Check",
      title: "Tradeoff Between ε-Constraint Infeasibility and Chebyshev",
      question:
        "Both augmented Chebyshev and the $\\varepsilon$-constraint method reach every point on a non-convex Pareto frontier. What operational edge case can break an $\\varepsilon$-constraint sweep that never breaks an augmented Chebyshev sweep?",
      options: [
        "An $\\varepsilon$-constraint solve can only recover points on the lower convex hull.",
        "An $\\varepsilon$-constraint solve fails whenever the frontier is convex.",
        "Augmented Chebyshev becomes infeasible whenever $w_1 + w_2 = 1$.",
        "Setting the hard cap $\\varepsilon$ below the minimum achievable mass $z_2^*$ renders the $\\varepsilon$-constraint problem strictly infeasible, whereas weighted Chebyshev stays feasible for every positive weight vector."
      ],
      correctIndex: 3,
      hint: "What happens to the feasible set $\\{x \\in \\mathcal{X} : J_2(x) \\le \\varepsilon\\}$ if an engineer accidentally sets mass budget $\\varepsilon$ smaller than the lightest possible wing $z_2^*$?",
      explanation:
        "While $\\varepsilon$-constraints translate naturally to physical budgets, choosing $\\varepsilon < z_2^*$ empties the feasible set completely. Weighted Chebyshev optimizes an unconstrained objective anchored at $z^*$ and always returns a valid feasible Pareto point for any $w > 0$.",
      presetPatch: { mode: "pareto", paretoWeight: 0.52, epsilonBound: 0.62 },
      visibleLayers: ["pareto", "linear", "chebyshev", "epsilon", "legend"],
      camera: { scale: 1.08, nx: 0.50, ny: 0.50 }
    },
    {
      id: "lab25-q4",
      kicker: "Concept Check",
      title: "Lengthscale Misspecification in Matérn-5/2 EGO",
      question:
        "Suppose you fit a Matérn-5/2 GP to four sparse drag evaluations and accidentally fix the kernel lengthscale $l$ to `10x` smaller than the true physical scale of the landscape. How do the posterior uncertainty band $\\sigma(x)$ and Expected Improvement $\\mathrm{EI}(x)$ behave?",
      options: [
        "The GP reverts rapidly to the prior mean with wide $\\sigma(x)$ almost everywhere between dots, flattening $\\mathrm{EI}(x)$ into unguided random space-filling rather than focused valley search.",
        "Posterior uncertainty $\\sigma(x)$ collapses to zero everywhere across the domain, halting EGO immediately.",
        "Expected Improvement peaks exclusively on top of the four already-evaluated noiseless dots.",
        "The Cholesky factor $L$ becomes strictly diagonal with zero entries, making $\\mu(x)$ constant everywhere including at the observed dots."
      ],
      correctIndex: 0,
      hint: "In $k_{5/2}(|x - x'|/l)$, what happens to covariance between a test point $x$ and nearby training points $x_i$ when $l$ is tiny?",
      explanation:
        "When $l$ is far too small, $r = |x - x_i|/l$ grows large even close to observed dots, sending $k_{5/2}(r) \\to 0$. The GP forgets nearby data almost immediately, creating sharp spikes at observed points and wide uniform prior uncertainty everywhere else, degrading EGO toward uninformative random search (which maximizing Log Marginal Likelihood prevents).",
      presetPatch: { mode: "ego", gpLengthscale: 0.15, showGroundTruth: true },
      visibleLayers: ["ego"],
      camera: { scale: 1.0, nx: 0.50, ny: 0.50 }
    },
    {
      id: "lab25-q5",
      kicker: "Concept Check",
      title: "Connecting Mesh Permutation Invariance to Lab 2.2 Gradient Alignment",
      question:
        "Why does Shape-DINO outperform *both* Fixed-Mesh POD and vanilla DeepONet when deployed inside a closed-loop gradient-based aerodynamic optimizer over remeshed CAD wings?",
      options: [
        "Because Shape-DINO re-sorts shuffled mesh IDs into canonical order so Fixed-Mesh POD can run underneath.",
        "Because vanilla DeepONet cannot evaluate continuous $(x, y)$ coordinates without fixed vertex numbering.",
        "Because coordinate trunks make both DeepONet and Shape-DINO invariant to CAD remesh vertex shuffling (where POD explodes), and Shape-DINO additionally supervises Fréchet shape derivatives to prevent the Lab 2.2 adversarial-Jacobian ripple trap.",
        "Because Shape-DINO eliminates the need for any branch network encoding wing camber or thickness."
      ],
      correctIndex: 2,
      hint: "What failure mode separates Fixed-Mesh POD from DeepONet under remeshing, and what second failure mode from Lab 2.2 separates vanilla DeepONet from Shape-DINO during inverse optimization?",
      explanation:
        "Both DeepONet and Shape-DINO query continuous spatial coordinates $(x, y)$, achieving exact permutation invariance where slot-indexed POD blows up (`277.12`). However, value-only DeepONet still harbors noisy shape gradients (`0.245`), whereas Shape-DINO's Hilbert-Schmidt Fréchet supervision slashes gradient error nearly `9x` (`0.028`) for clean inverse shape design.",
      presetPatch: { mode: "operators", permuteMesh: true },
      visibleLayers: ["operators", "table"],
      camera: { scale: 1.0, nx: 0.50, ny: 0.50 }
    }
  ],
  diveDeeper: [
    {
      id: "dd-25-intro-1",
      slideIds: ["intro-0-overview", "intro-1-pareto-hook"],
      title: "Pareto Dominance Partial Order & Monotonicity of Hypervolume",
      category: "theory",
      formula: "\\mathrm{HV}(\\mathcal{P}, r) = \\lambda_m\\!\\left(\\bigcup_{p \\in \\mathcal{P}} [p_1, r_1] \\times \\dots \\times [p_m, r_m]\\right)",
      markdown:
        "Pareto dominance induces a strict partial order on $\\mathbb{R}^m$: $x_a \\prec x_b$ iff $J_i(x_a) \\le J_i(x_b)$ for all $i$ with strict inequality for at least one objective. The hypervolume indicator $\\mathrm{HV}(\\mathcal{P}, r)$ (the $m$-dimensional Lebesgue measure $\\lambda_m$ dominated by $\\mathcal{P}$ inside reference corner $r$) is the unique known unary set metric that is strictly Pareto-compliant: adding any new non-dominated point strictly increases $\\mathrm{HV}$, though exact computation scales exponentially in $m$, requiring Monte Carlo slicing for $m > 4$ [@alexandrov1998].",
      citations: ["alexandrov1998"]
    },
    {
      id: "dd-25-intro-2",
      slideId: "intro-2-chebyshev-eps",
      title: "Bowman-Miettinen Theorem & Why Augmentation ρ > 0 Eliminates Weak Optima",
      category: "theory",
      formula: "\\min_{x \\in \\mathcal{X}} \\max_{i \\in \\{1,2\\}} w_i\\big(J_i(x) - z_i^*\\big) + \\rho\\sum_{i=1}^2 w_i\\big(J_i(x) - z_i^*\\big)",
      markdown:
        "The Bowman-Miettinen theorem proves that every Pareto-optimal design (including points inside strongly concave or disconnected frontiers) is a global minimizer of weighted Chebyshev scalarization anchored at utopia $z^*$ for some weight $w > 0$ [@alexandrov1998]. Subtlety: pure unaugmented Chebyshev ($\\rho = 0$) has flat horizontal and vertical $L_\\infty$ box walls that can return **weakly Pareto-optimal** points where one objective could still be improved for free. Adding tiny linear augmentation $\\rho > 0$ tilts those flat walls slightly inward, certifying strict Pareto optimality.",
      citations: ["alexandrov1998"]
    },
    {
      id: "dd-25-intro-3",
      slideId: "intro-3-ego-gp",
      title: "Matérn Spectral Regularity, Cholesky Conditioning & Marginal Likelihood Occam's Razor",
      category: "theory",
      formula: "\\log p(y \\mid X, l) = \\underbrace{-\\frac{1}{2}y^T K_y^{-1} y}_{\\text{data fit}} \\underbrace{- \\sum_{i=1}^N \\log L_{ii}}_{\\text{complexity penalty}} - \\frac{N}{2}\\log(2\\pi), \\qquad K_y = L L^T",
      markdown:
        "In exact GP regression [@rasmussen2006gp], solving $K_y = K(X, X) + \\sigma_n^2 I = L L^T$ via Cholesky costs $O(N^3)$ (limiting exact GPs to $N \\lesssim 10^4$ without inducing-point approximations) and keeps condition numbers square-root better than explicit inversion. By Bochner's theorem, the Matérn-$\\nu$ family produces sample paths that are $\\lceil \\nu \\rceil - 1$ times mean-square differentiable: $\\nu = 5/2$ gives realistic $C^2$ physical responses without the unphysical analytic rigidity of squared-exponential ($\\nu \\to \\infty$). Maximizing $\\log p(y \\mid X, l)$ balances data fit against the log-determinant volume penalty automatically.",
      citations: ["rasmussen2006gp"]
    },
    {
      id: "dd-25-intro-4",
      slideId: "intro-4-ego-ei",
      title: "Analytical Derivation of Expected Improvement & Non-Convex Acquisition Landscapes",
      category: "theory",
      formula: "\\mathrm{EI}(x) = \\int_{-\\infty}^{f_{\\min}-\\xi} (f_{\\min} - \\xi - y)\\,\\mathcal{N}(y; \\mu, \\sigma^2)\\,dy = (f_{\\min} - \\mu - \\xi)\\Phi(Z) + \\sigma\\phi(Z)",
      markdown:
        "Substituting $z = (y - \\mu)/\\sigma$ and using $\\int z\\phi(z)\\,dz = -\\phi(z)$ integrates the truncated Gaussian expectation in closed form [@jones1998ego]. Systems caveat: even when the underlying GP posterior is smooth, $\\mathrm{EI}(x)$ is highly multimodal and numerically flat (vanishing exponentially as $e^{-Z^2/2}$) across unpromising regions, causing naive single-start gradient ascent on $\\mathrm{EI}$ to stall. Production BO libraries therefore optimize $\\log \\mathrm{EI}(x)$ using multi-start L-BFGS-B initialized from Sobol quasi-random grids [@rasmussen2006gp].",
      citations: ["jones1998ego", "rasmussen2006gp"]
    },
    {
      id: "dd-25-intro-5",
      slideId: "intro-5-cp-wing",
      title: "Thin-Airfoil Suction Peaks, Adverse Recovery & Coupled Aero-Structural Loads",
      category: "systems",
      formula: "C_p(x) = \\frac{p(x) - p_\\infty}{\\frac{1}{2}\\rho_\\infty U_\\infty^2}, \\qquad C_L = \\oint (C_{p,\\text{lower}} - C_{p,\\text{upper}})\\,d(x/c)",
      markdown:
        "Predicting the full spatial pressure distribution $C_p(x/c)$ rather than a single scalar $C_D$ exposes localized physical hazards (steep leading-edge suction spikes, adverse pressure-recovery gradients triggering boundary-layer separation, and transonic shock waves) that scalar averages conceal. Integrating $C_p$ around the airfoil recovers lift, pitching moment, and distributed pressure tractions required for coupled fluid-structure wing-box design [@shapedino2026; @gano2026].",
      citations: ["shapedino2026", "gano2026"]
    },
    {
      id: "dd-25-intro-6",
      slideId: "intro-6-operators",
      title: "Permutation Equivariance & Resolution Independence of Coordinate Neural Operators",
      category: "architecture",
      formula: "\\mathcal{G}_\\theta(a)(x) = \\sum_{k=1}^p b_k(a)\\,t_k(x) \\implies \\mathcal{G}_\\theta(a)(\\pi(X)) = \\pi\\big(\\mathcal{G}_\\theta(a)(X)\\big)",
      markdown:
        "Fixed-Mesh POD computes spatial eigenmodes via SVD on snapshot matrix $U \\in \\mathbb{R}^{N_{\\text{nodes}} \\times M}$, hard-wiring every row strictly to a fixed mesh index. Any remeshing vertex permutation $\\pi$ multiplies mismatched spatial locations and destroys orthogonality, blowing up $L^2$ error by orders of magnitude. By parameterizing spatial basis functions continuously via trunk $t_k(x)$ [@lu2021deeponet], neural operators commute strictly with arbitrary node permutations and generalize zero-shot across variable mesh resolutions [@gano2026].",
      citations: ["lu2021deeponet", "gano2026"]
    },
    {
      id: "dd-25-step-1",
      slideId: "nonconvex-pareto",
      title: "Supporting Hyperplanes & Non-Convex Duality Gap of Weighted Sums",
      category: "theory",
      formula: "\\mathcal{P}_{\\text{linear}} = \\mathcal{P} \\cap \\partial\\operatorname{conv}(\\mathcal{P} + \\mathbb{R}_+^2)",
      markdown:
        "By convex separation theory, minimizing $w^T J(x)$ over positive weights $w \\in \\mathbb{R}_+^2$ recovers strictly the supported Pareto points lying on the boundary of the convex hull of the dominated epigraph $\\mathcal{P} + \\mathbb{R}_+^2$ [@alexandrov1998]. Whenever transonic wave drag, Euler buckling, or discrete sizing creates an inward indent, the linear minimizer undergoes a discontinuous jump across the chord as $w$ crosses the chord's normal slope, creating an irreducible duality gap of unreachable balanced designs.",
      citations: ["alexandrov1998"]
    },
    {
      id: "dd-25-bridge-2",
      slideId: "bridge-linear-to-chebyshev",
      title: "Level-Set Geometry of L∞ Quadrants vs Half-Space ε-Slices",
      category: "theory",
      formula: "\\{J : \\max_i w_i(J_i - z_i^*) \\le \\alpha\\} = \\left(-\\infty, z_1^* + \\frac{\\alpha}{w_1}\\right] \\times \\left(-\\infty, z_2^* + \\frac{\\alpha}{w_2}\\right]",
      markdown:
        "Sublevel sets of weighted Chebyshev scalarization are lower-left quadrants anchored at $z^*$ whose upper-right vertex advances along the ray $z^* + \\alpha(w_1^{-1}, w_2^{-1})$. Similarly, $\\varepsilon$-constraint intersects the Pareto frontier with half-space $J_2 \\le \\varepsilon$ and selects the leftmost feasible point. Neither set requires a global supporting hyperplane, so both penetrate arbitrary non-convex recessions, though Chebyshev introduces a nondifferentiable kink along $w_1(J_1 - z_1^*) = w_2(J_2 - z_2^*)$ that gradient optimizers resolve via an epigraph slack variable $\\min \\alpha$ s.t. $w_i(J_i - z_i^*) \\le \\alpha$ [@alexandrov1998].",
      citations: ["alexandrov1998"]
    },
    {
      id: "dd-25-step-2",
      slideId: "chebyshev-epsilon-indent",
      title: "Systems Tradeoffs: Epigraph Chebyshev vs Hard ε-Constraint Budgets",
      category: "systems",
      formula: "\\min_{x \\in \\mathcal{X}} J_1(x) \\quad \\text{subject to} \\quad J_2(x) \\le \\varepsilon_m, \\quad m = 1, \\dots, M",
      markdown:
        "In real design reviews, $\\varepsilon$-constraint sweeps align directly with fixed subsystem budgets (for instance, minimizing wing drag subject to a hard `12 kg` mass cap) and preserve differentiability of both $J_1$ and $J_2$ for SQP or adjoint solvers. Its failure mode is strict infeasibility whenever $\\varepsilon_m < z_2^*$. Conversely, augmented Chebyshev stays feasible for every weight vector $w > 0$, yet requires estimating utopia $z^*$ accurately and introducing an epigraph slack variable to avoid $L_\\infty$ corner nonsmoothness [@alexandrov1998].",
      citations: ["alexandrov1998"]
    },
    {
      id: "dd-25-bridge-3",
      slideId: "bridge-pareto-to-ego",
      title: "Expected Hypervolume Improvement (EHVI) for Expensive Multi-Objective Physics",
      category: "architecture",
      formula: "\\mathrm{EHVI}(x) = \\mathbb{E}_{Y \\sim \\mathcal{N}(\\mu(x), \\Sigma(x))}\\!\\left[\\mathrm{HV}(\\mathcal{P} \\cup \\{Y\\}, r) - \\mathrm{HV}(\\mathcal{P}, r)\\right]",
      markdown:
        "Expected Hypervolume Improvement (EHVI) unifies Steps 1 through 3 by fitting independent Matérn-5/2 GPs [@rasmussen2006gp] to drag $J_1$ and mass $J_2$ and generalizing single-objective EGO [@jones1998ego] to maximize expected Pareto hypervolume gain per expensive simulation. Because $\\mathrm{HV}$ is sensitive to concave indents too, EHVI populates both convex shoulders and non-convex recesses in tens rather than thousands of PDE solves, using quasi-Monte Carlo box decompositions (`qEHVI`) for parallel batch cluster execution.",
      citations: ["jones1998ego", "rasmussen2006gp"]
    },
    {
      id: "dd-25-step-3",
      slideId: "matern-gp-ego",
      title: "Numerical Conditioning, Cholesky Jitter & Lengthscale Boundaries in EGO",
      category: "systems",
      formula: "K_y = K_l(X, X) + (\\sigma_n^2 + \\delta_{\\text{jit}}) I, \\qquad \\sigma^2(x_*) = k(x_*, x_*) - \\|L^{-1} k(X, x_*)\\|_2^2",
      markdown:
        "As EGO converges [@jones1998ego], sequential queries cluster tightly around the global minimum $x^*$, driving rows of $K_l(X, X)$ nearly collinear and pushing condition number $\\kappa(K_l) > 10^{12}$ where float64 Cholesky breaks down. Adding diagonal jitter $\\delta_{\\text{jit}} \\approx 10^{-7}$ (and using the numerically stable predictive variance form $k_{**} - \\|L^{-1}k_*\\|_2^2$ rather than explicit subtraction after matrix inversion) prevents negative variance roundoff while preserving sharp conditioning [@rasmussen2006gp].",
      citations: ["jones1998ego", "rasmussen2006gp"]
    },
    {
      id: "dd-25-bridge-4",
      slideId: "bridge-ego-to-operators",
      title: "Chen-Chen Operator Universality & Low-Rank Bilinear Bottlenecks in DeepONet",
      category: "theory",
      formula: "\\mathcal{G}(a)(x) \\approx \\sum_{k=1}^p \\underbrace{b_k(a)}_{\\text{branch}} \\underbrace{t_k(x)}_{\\text{trunk}}, \\qquad x \\in \\Omega \\subset \\mathbb{R}^d",
      markdown:
        "Grounded in the Chen-Chen universal approximation theorem for nonlinear continuous operators, DeepONet [@lu2021deeponet] factorizes the solution field into a $p$-term inner product of geometry-dependent coefficients $b_k(a)$ and coordinate-dependent spatial basis functions $t_k(x)$. Subtlety: while coordinate querying grants exact remesh invariance, this linear $p$-rank trunk bottleneck exhibits slow Kolmogorov $n$-width decay on sharp moving shocks unless width $p$ is large or nonlinear trunk-branch fusion (such as shift-aware coordinate warps or attention) is added.",
      citations: ["lu2021deeponet"]
    },
    {
      id: "dd-25-step-4",
      slideId: "operator-permutation",
      title: "Hilbert-Schmidt Fréchet Derivative Supervision in Shape-DINO & GANO",
      category: "architecture",
      formula: "\\mathcal{L}_{\\text{DINO}} = \\|\\mathcal{G}_\\theta(a) - \\mathcal{G}(a)\\|_{L^2}^2 + \\lambda\\,\\|D_a\\mathcal{G}_\\theta(a) - D_a\\mathcal{G}(a)\\|_{\\text{HS}}^2",
      markdown:
        "Vanilla DeepONet [@lu2021deeponet] eliminates POD's vertex-permutation blowup yet trains solely on $L^2$ field values, leaving shape derivatives $D_a\\mathcal{G}_\\theta$ vulnerable to the Lab 2.2 spectral amplification trap. Shape-DINO [@shapedino2026] and GANO [@gano2026] extend Sobolev training [@czarnecki2017] to infinite-dimensional operators by supervising the reduced-basis Fréchet Jacobian in the Hilbert-Schmidt norm (via randomized SVD / adjoint vector-Jacobian products), slashing shape-gradient error nearly `9x` (`0.245 -> 0.028`) for trust-region inverse design [@alexandrov1998].",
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
          label: "Best Obs f_min",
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
