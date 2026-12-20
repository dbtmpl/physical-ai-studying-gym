import React from "react";
import {
  PALETTE,
  clamp,
  drawArrow,
  drawDashedLeader,
  drawDragHandle,
  drawPanelFrame,
  drawPillLabel,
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
  const box = insetSafe(safe, 16);
  const footerH = showLegend ? Math.min(92, Math.max(78, Math.round(box.h * 0.20))) : 0;
  const gap = showLegend ? 12 : 0;
  const topH = Math.max(160, box.h - footerH - gap);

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
  const arena: SafeRect = {
    x: box.x + 12,
    y: box.y + 36,
    w: Math.max(60, box.w - 24),
    h: Math.max(60, topH - 48),
    cx: box.cx,
    cy: box.y + 36 + Math.max(60, topH - 48) * 0.5,
    fullW: safe.fullW,
    fullH: safe.fullH
  };

  const padL = 54;
  const padR = 32;
  const padT = 18;
  const padB = 34;
  const plot = {
    x: arena.x + padL,
    y: arena.y + padT,
    w: Math.max(120, arena.w - padL - padR),
    h: Math.max(100, arena.h - padT - padB)
  };
  const footer = { x: box.x, y: box.y + topH + gap, w: box.w, h: footerH };
  return { topFrame, arena, plot, footer };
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
  const box = insetSafe(safe, 16);
  const gap = 12;
  const gpH = Math.max(130, Math.round((box.h - gap) * 0.62));
  const eiH = Math.max(95, box.h - gap - gpH);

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

  const padL = 48;
  const padR = 24;
  const gpPlot = {
    x: gpFrame.x + 12 + padL,
    y: gpFrame.y + 42,
    w: Math.max(100, gpFrame.w - 24 - padL - padR),
    h: Math.max(60, gpFrame.h - 76)
  };
  const eiPlot = {
    x: eiFrame.x + 12 + padL,
    y: eiFrame.y + 40,
    w: gpPlot.w,
    h: Math.max(40, eiFrame.h - 62)
  };
  const lsBar = {
    x: gpPlot.x + gpPlot.w - 150,
    y: gpFrame.y + 16,
    w: 130
  };
  return { gpFrame, eiFrame, gpPlot, eiPlot, lsBar };
}

function computeOpLayout(safe: SafeRect) {
  const box = insetSafe(safe, 16);
  const gap = 12;
  const topH = Math.max(130, Math.round((box.h - gap) * 0.58));
  const botH = Math.max(100, box.h - gap - topH);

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
  const cpPlot = {
    x: topFrame.x + 60,
    y: topFrame.y + 44,
    w: Math.max(100, topFrame.w - 86),
    h: Math.max(60, topFrame.h - 74)
  };
  const barBox = {
    x: botFrame.x + 18,
    y: botFrame.y + 42,
    w: Math.max(100, botFrame.w - 36),
    h: Math.max(50, botFrame.h - 56)
  };
  return { topFrame, botFrame, cpPlot, barBox };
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
      x: padL + ((j1 - 0.1) / 1.0) * pw,
      y: padT + (1 - (j2 - 0.05) / 1.0) * ph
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
    const gp = evalGpOnGrid(sim, params, 65);
    const W = 272;
    const H = 104;
    const padL = 26;
    const padR = 10;
    const padT = 10;
    const padB = 18;
    const pw = W - padL - padR;
    const ph = H - padT - padB;
    const maxEi = Math.max(1e-4, ...gp.ei);

    const eiPath = gp.xTest
      .map((x, i) => {
        const sx = padL + x * pw;
        const sy = padT + (1 - gp.ei[i] / maxEi) * ph;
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

  // Mode C: Operator Permutation SVG comparison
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
  controlsSummary: "Mode A/B/C · Weight w & ε · GP Lengthscale l · Permute Mesh IDs",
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
      label: "Lab Module",
      options: [
        { value: "pareto", label: "A: Pareto" },
        { value: "ego", label: "B: Matérn GP + EGO" },
        { value: "operators", label: "C: Operators" }
      ]
    },
    {
      kind: "slider",
      key: "paretoWeight",
      label: "Scalarization Weight w (Mode A)",
      min: 0.05,
      max: 0.95,
      step: 0.02,
      visibleWhen: (p) => String(p.mode ?? "pareto") === "pareto"
    },
    {
      kind: "slider",
      key: "epsilonBound",
      label: "ε-Constraint Bound J₂ ≤ ε (Mode A)",
      min: 0.16,
      max: 0.95,
      step: 0.02,
      visibleWhen: (p) => String(p.mode ?? "pareto") === "pareto"
    },
    {
      kind: "slider",
      key: "gpLengthscale",
      label: "Matérn-5/2 Lengthscale l (Mode B)",
      min: 0.05,
      max: 0.35,
      step: 0.01,
      visibleWhen: (p) => String(p.mode ?? "pareto") === "ego"
    },
    {
      kind: "toggle",
      key: "permuteMesh",
      label: "Permute Mesh Vertex IDs (Mode C)",
      onLabel: "IDs Permuted",
      offLabel: "Canonical Order",
      visibleWhen: (p) => String(p.mode ?? "pareto") === "operators"
    },
    {
      kind: "toggle",
      key: "showGroundTruth",
      label: "Show Hidden Objective f(x) (Mode B)",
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
      id: "operator-perm-e006",
      label: "Mesh Permutation Blowup",
      description: "Vertex-ID shuffling explodes FixedMesh_POD_Oracle (0.0134 → 277.12) while DeepONet & Shape-DINO stay invariant.",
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
      id: "intro-1-hook",
      kicker: "Design Optimization",
      title: "Balancing Competing Goals Along the Pareto Frontier",
      body: "Real engineering parts always face trade-offs: cutting aerodynamic drag (objective J1) often requires thinner wings that increase structural stress or mass (objective J2). In the plot, gray dots represent dominated designs where another part beats them on both drag and mass at once. The solid blue-and-orange curve is the Pareto frontier: the set of no-free-lunch designs where improving one goal forces the other to worsen. When that curve bends inward like the orange arc, sweeping a simple weighted average skips right past the best balanced compromises.",
      callout: "Every gray dot is strictly beaten on both drag and mass; only points along the Pareto curve deserve engineering trade-off decisions.",
      presetPatch: {
        mode: "pareto",
        paretoWeight: 0.52,
        epsilonBound: 0.68
      },
      visibleLayers: ["pareto", "linear"],
      focusHandles: [],
      hudIndices: [0, 3],
      autoPlay: false,
      camera: { scale: 1.08, nx: 0.50, ny: 0.48 }
    },
    {
      id: "intro-2-chebyshev-eps",
      kicker: "Pareto Geometry",
      title: "Reaching Inside Curved Indents With Chebyshev and ε-Caps",
      body: "Why does a straight weighted-sum line miss the orange dent? Picture stretching a rubber band underneath the curve: a straight line only touches outer shoulders (the convex hull). To land inside concave indents, engineers use two tools. Weighted Chebyshev expands a square L-infinity box outward from the utopia point z* (the unreachable dream corner pairing lowest drag with lowest mass) until its corner touches the curve. The ε-constraint method sets a hard budget cap J2 <= ε on mass and minimizes drag J1 below it.",
      callout: "Expanding square Chebyshev boxes and horizontal mass caps J2 <= ε reach every single point inside curved Pareto indents.",
      presetPatch: {
        mode: "pareto",
        paretoWeight: 0.52,
        epsilonBound: 0.62
      },
      visibleLayers: ["pareto", "linear", "chebyshev", "epsilon"],
      focusHandles: [],
      hudIndices: [1, 2, 3],
      autoPlay: false,
      camera: { scale: 1.12, nx: 0.52, ny: 0.50 }
    },
    {
      id: "intro-3-ego",
      kicker: "Surrogate Search",
      title: "Searching Expensive Simulations With Bayesian Optimization",
      body: "Suppose each fluid or structural simulation takes hours, so you can afford only a handful of runs. Efficient Global Optimization (EGO) fits a smooth Matérn-5/2 Gaussian Process (GP) surrogate through the black dots you already evaluated. Its solid blue line is the mean prediction μ(x), while the shaded blue ribbon (±2σ) tracks uncertainty between points. Below, Expected Improvement EI(x) peaks where predicted cost is low AND uncertainty is still wide, telling you which single shape to simulate next.",
      callout: "At noiseless observed points, uncertainty σ shrinks to zero, forcing EI(x) down and steering search toward unexplored valleys.",
      presetPatch: {
        mode: "ego",
        gpLengthscale: 0.15,
        showGroundTruth: true
      },
      visibleLayers: [],
      focusHandles: [],
      hudIndices: [0, 1],
      autoPlay: true,
      camera: { scale: 1.0, nx: 0.50, ny: 0.50 }
    },
    {
      id: "intro-4-operators",
      kicker: "Field Surrogates",
      title: "Full-Field Neural Operators and Mesh Renumbering",
      body: "Instead of predicting one scalar score, engineers often want the entire airfoil surface pressure curve C_p(x/c) from leading edge (0) to trailing edge (1), plotted negative-up so suction peaks rise. Whenever a CAD tool tweaks wing camber or thickness, remeshers routinely shuffle vertex index IDs. Fixed-slot baselines like FixedMesh_POD (Proper Orthogonal Decomposition, a classic SVD linear modal basis tied to fixed vertex array slots) blow up purely from an **array-slot indexing artifact** when IDs change on the exact same wing. Coordinate-based neural operators (DeepONet and Shape-DINO) query spatial positions directly and stay immune to vertex shuffling.",
      callout: "Coordinate-based operators read continuous positions (x, y) instead of array indices, staying accurate even after arbitrary remeshing.",
      presetPatch: {
        mode: "operators",
        permuteMesh: true
      },
      visibleLayers: [],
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
      body: "We begin with multi-objective trade-offs between aerodynamic drag $J_1$ and structural mass $J_2$. Linear scalarization minimizes the weighted sum $w J_1 + (1-w) J_2$, which geometrically slides a straight dashed tangent line inward until it hits the Pareto curve. Because a straight line can touch only outer shoulders (the lower convex hull), it jumps right over the thick orange concave indent. Sweep weight $w$ past $0.50$ to watch the red Linear dot skip across.",
      tryPrompt:
        "Sweep Scalarization Weight w across 0.50 (from 0.35 to ≥ 0.55) and watch the red Linear dot jump across the orange indent.",
      presetPatch: { mode: "pareto", paretoWeight: 0.35, epsilonBound: 0.80 },
      visibleControls: ["paretoWeight"],
      visibleLayers: ["pareto", "linear"],
      focusHandles: ["weight"],
      hudIndices: [0, 3],
      usesClock: false,
      resetSimOnEnter: true,
      camera: { scale: 1.10, nx: 0.50, ny: 0.50 },
      goal: {
        prompt: "Sweep Scalarization Weight w across 0.50 (to ≥ 0.55) to watch Linear jump the indent",
        check: (sim, params) => getEffectiveWeight(sim, params) >= 0.55,
        progressText: (sim, params) => {
          const w = getEffectiveWeight(sim, params);
          const res = computeParetoFrontier({ weight: w, epsilonBound: getEffectiveEps(sim, params) });
          return `w = ${w.toFixed(2)} / 0.55 · Linear at t = ${res.linearChoice.t.toFixed(2)} (skips ${(res.linearSkippedFraction * 100).toFixed(0)}%)`;
        },
        insight:
          "Supporting hyperplanes of a linear sum can only touch the lower convex hull, skipping concave Pareto indents completely."
      },
      whyExplanation:
        "Sweeping the weight slider past 0.50 tilts the dashed tangent line from one outer shoulder straight across to the other, jumping completely over the orange indent. Because any point tucked inside a concave valley lies strictly above the straight chord joining those shoulders, no choice of linear weight w in [0, 1] can ever minimize w*J1 + (1-w)*J2 there. Real design workflows need non-linear scalarizations to uncover balanced compromise designs.",
      takeaway:
        "Linear scalarization only recovers convex-hull points and jumps blindly over non-convex Pareto indents.",
      formalization: {
        label: "Supporting Hyperplane Convex-Hull Limit",
        formula:
          "\\min_{x \\in \\mathcal{X}} \\; w J_1(x) + (1-w) J_2(x) \\implies \\text{lower convex hull only}",
        note: "Any Pareto design sitting inside a concave indent lies strictly above the convex-hull chord and never minimizes a linear sum for any $w \\in [0, 1]$ [@alexandrov1998].",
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
          body: "Think about fitting a corner rather than a flat plank into a curved dent. A straight plank spans across the gap, touching only the two outer rims. A sharp right-angle corner pushes straight into the middle of the indentation. Weighted Chebyshev builds that corner with an expanding green L-infinity rectangle anchored at the unreachable utopia point z* (lowest possible drag and lowest possible mass). The ε-constraint method is just as direct: freeze a hard horizontal ceiling J2 <= ε on mass and pick the lowest-drag design lying underneath it.",
          callout: "Where flat linear tangents bridge over concave indents, Chebyshev corners and ε-caps step cleanly inside.",
          presetPatch: { mode: "pareto", paretoWeight: 0.52, epsilonBound: 0.72 },
          visibleLayers: ["pareto", "linear", "chebyshev", "epsilon"],
          focusHandles: [],
          hudIndices: [1, 2, 3],
          autoPlay: false,
          camera: { scale: 1.08, nx: 0.50, ny: 0.50 }
        }
      ],
      body: "Now we replace straight tangent lines with corners and budget caps. Weighted Chebyshev grows a green $L_\\infty$ box outward from the utopia corner $z^*$ until it kisses the frontier inside the indent. The purple $\\varepsilon$-constraint minimizes drag $J_1$ subject to mass cap $J_2 \\le \\varepsilon$. Lower the purple handle below $0.62$ to drive its solution straight into the orange indent.",
      tryPrompt:
        "Lower ε-Constraint Bound J₂ ≤ ε to ≤ 0.62 (or drag the purple ε handle) so the purple point enters the orange indent.",
      presetPatch: { mode: "pareto", paretoWeight: 0.52, epsilonBound: 0.80 },
      visibleControls: ["epsilonBound", "paretoWeight"],
      visibleLayers: ["pareto", "linear", "chebyshev", "epsilon"],
      focusHandles: ["eps", "weight"],
      hudIndices: [0, 1, 2, 3],
      usesClock: false,
      resetSimOnEnter: true,
      camera: { scale: 1.10, nx: 0.50, ny: 0.50 },
      goal: {
        prompt: "Lower ε-Constraint Bound J₂ ≤ ε to ≤ 0.62 to land inside the non-convex indent",
        check: (sim, params) => getEffectiveEps(sim, params) <= 0.62,
        progressText: (sim, params) => {
          const eps = getEffectiveEps(sim, params);
          const res = computeParetoFrontier({ weight: getEffectiveWeight(sim, params), epsilonBound: eps });
          return `ε = ${eps.toFixed(2)} / ≤0.62 · ${res.epsilonChoice.inNonConvexIndent ? "IN INDENT ✓" : "above indent"}`;
        },
        insight:
          "Axis-aligned L_∞ Chebyshev contours and J₂ ≤ ε caps isolate non-dominated designs anywhere along concave Pareto fronts."
      },
      whyExplanation:
        "Lowering the purple mass ceiling cuts off the high-mass outer shoulder directly, forcing the minimum-drag solution smoothly into the orange concave region that linear weighting skipped. Both the L-infinity Chebyshev box and the epsilon-constraint cap can isolate every design point along curved or indented frontiers. That guarantees engineers can inspect balanced trade-offs without blind spots.",
      takeaway:
        "Weighted Chebyshev L_∞ boxes and ε-constraints reach every design inside non-convex Pareto frontiers.",
      formalization: {
        label: "Augmented Chebyshev & ε-Constraint",
        formula:
          "\\min_{x \\in \\mathcal{X}} \\max_{i \\in \\{1,2\\}} w_i\\big(J_i(x) - z_i^*\\big) + \\rho\\,(J_1 + J_2), \\qquad \\min_x J_1(x) \\;\\text{s.t.}\\; J_2(x) \\le \\varepsilon",
        note: "By the Bowman / Miettinen theorem, every Pareto point (convex or concave) is reachable by weighted Chebyshev or $\\varepsilon$-constraint sweeps [@alexandrov1998].",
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
          body: "Drawing a dense Pareto curve assumes you can run thousands of simulations cheaply. When a single CFD or FEA solve takes hours, you need Bayesian Optimization (EGO): fit a cheap probabilistic surrogate, called a Gaussian Process (GP), through the few designs already tested. The Matérn-5/2 kernel sets how wiggly that surrogate can be via its lengthscale l (small l allows sharp bends; large l assumes smooth slopes). Exact Cholesky conditioning pins the curve right onto noiseless observed points so uncertainty σ collapses to zero there and widens in untested gaps.",
          callout: "Lengthscale l controls curve smoothness; exact noiseless conditioning shrinks uncertainty σ to zero at every already-run design.",
          presetPatch: { mode: "ego", gpLengthscale: 0.15, showGroundTruth: true },
          visibleLayers: ["ego"],
          focusHandles: [],
          hudIndices: [0, 1, 2],
          autoPlay: false,
          camera: { scale: 1.0, nx: 0.50, ny: 0.50 }
        }
      ],
      body: "Now we shift to expensive black-box simulations where every evaluation counts. Efficient Global Optimization [@jones1998ego] fits a Matérn-5/2 Gaussian Process [@rasmussen2006gp] whose blue `±2σ` ribbon tracks uncertainty between known runs (black dots). The purple Expected Improvement curve `EI(x)` below rewards both low predicted mean `μ` and wide uncertainty `σ`. Click the GP plot to evaluate a new point and watch `EI(x)` pinch shut there and relocate its peak.",
      tryPrompt:
        "Click directly on the GP plot to add a sample evaluation, toggle Truth Visible if desired, and answer the Concept Check.",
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
          "Why does Expected Improvement EI(x) drop to zero at every already-observed design point xᵢ?",
        options: [
          "Matérn-5/2 kernels assign negative variance to observed points.",
          "Exact Cholesky GP conditioning collapses posterior uncertainty σ(xᵢ) → 0 there, leaving zero chance of improvement.",
          "EGO hard-codes the posterior mean μ(xᵢ) = 1.0 immediately after each query.",
          "Expected Improvement ignores uncertainty σ(x) and depends strictly on lengthscale l."
        ],
        correctIndex: 1,
        hint: "Click the GP plot to sample a new point and watch the blue ±2σ ribbon pinch shut right at that dot. What happens to EI(x) underneath?",
        explanation:
          "Without observation noise, exact GP interpolation makes σ(xᵢ) = 0 at observed points, forcing EI(xᵢ) = 0 and steering search toward unexplored valleys."
      },
      whyExplanation:
        "Sampling a new point collapses the blue ±2σ uncertainty band right down to zero at that location, driving Expected Improvement to zero there as well. With known ground ruled out, the purple acquisition peak jumps automatically to unexplored low-mean valleys where a better minimum might hide. Balancing exploitation and exploration lets engineers locate strong optima in a fraction of the CFD or FEA runs.",
      takeaway:
        "Exact GP uncertainty pinches to zero at sampled points, steering Expected Improvement toward unexplored low-mean valleys.",
      formalization: {
        label: "Matérn-5/2 Kernel & Expected Improvement",
        formula:
          "k_{5/2}(r) = \\sigma_f^2\\left(1 + \\sqrt{5}r + \\frac{5}{3}r^2\\right)e^{-\\sqrt{5}r}, \\quad \\mathrm{EI}(x) = (f_{\\min}-\\mu-\\xi)\\Phi(Z) + \\sigma\\phi(Z)",
        note: "Matérn-$5/2$ produces $C^2$ sample paths without over-smoothing sharp transitions, driving sample-efficient global search [@jones1998ego; @rasmussen2006gp].",
        citations: ["jones1998ego", "rasmussen2006gp"]
      }
    },
    {
      id: "operator-permutation",
      title: "FixedMesh_POD Explosion vs Shape-DINO",
      bridgePages: [
        {
          id: "bridge-ego-to-operators",
          kicker: "Concept Bridge",
          title: "Predicting Full Airfoil Pressure Fields Across Changing Meshes",
          body: "Gaussian Processes shine for single scalar objectives like total drag. When optimizing wing shapes, however, engineers want the entire surface pressure coefficient curve C_p(x/c) from leading edge (0) to trailing edge (1), plotted negative-up so low-pressure suction peaks rise to the top. Because CAD remeshers routinely shuffle vertex IDs whenever camber or thickness shifts, array-indexed baselines like FixedMesh_POD match the wrong points together. Coordinate-based neural operators (DeepONet and Shape-DINO) evaluate physics directly at continuous coordinates (x, y) and match Fréchet shape derivatives (∇_shape) so gradient-based optimization stays reliable.",
          callout: "Querying continuous (x, y) coordinates defeats vertex renumbering; Fréchet derivative supervision keeps surrogate gradients trustworthy.",
          presetPatch: { mode: "operators", permuteMesh: false },
          visibleLayers: ["operators", "table"],
          focusHandles: [],
          hudIndices: [0, 1, 2],
          autoPlay: false,
          camera: { scale: 1.0, nx: 0.50, ny: 0.50 }
        }
      ],
      body: "Finally, we scale from scalar Bayesian search to full-field neural operators on morphing airfoil meshes. Coordinate-based operators [@lu2021deeponet; @shapedino2026] pair a geometry branch with a spatial trunk that reads continuous coordinates `(x, y)` instead of fixed vertex IDs. Toggle **Permute Mesh Vertex IDs** ON to watch the red `FixedMesh_POD` curve explode from `0.0134` to `277.12` while DeepONet and Shape-DINO hold steady.",
      tryPrompt:
        "Toggle Permute Mesh Vertex IDs ON to witness FixedMesh_POD explode from 0.0134 → 277.12 while DeepONet & Shape-DINO stay invariant.",
      presetPatch: { mode: "operators", permuteMesh: false },
      visibleControls: ["permuteMesh"],
      visibleLayers: ["operators", "table"],
      focusHandles: ["camber", "thickness"],
      hudIndices: [0, 1, 2, 3],
      usesClock: false,
      resetSimOnEnter: true,
      camera: { scale: 1.0, nx: 0.50, ny: 0.50 },
      goal: {
        prompt: "Toggle Permute Mesh Vertex IDs ON to observe the 0.0134 → 277.12 POD blowup",
        check: (_sim, params) => Boolean(params.permuteMesh),
        progressText: (_sim, params) =>
          Boolean(params.permuteMesh)
            ? "Permuted IDs ON: FixedMesh_POD = 277.12 vs Shape-DINO = 0.0108 ✓"
            : "Canonical Order active (toggle Permute Mesh Vertex IDs ON)",
        insight:
          "Coordinate-queried trunks evaluate physics at continuous positions (x, y), staying 100% invariant under arbitrary mesh renumbering."
      },
      whyExplanation:
        "Shuffling vertex IDs breaks FixedMesh_POD completely because its linear basis expects every node to remain in the exact same array slot. DeepONet and Shape-DINO evaluate continuous coordinates directly, producing identical pressure fields regardless of how a remesher numbers the surface. Adding Fréchet shape-derivative supervision (∇_shape) in Shape-DINO cuts gradient error roughly 9× compared to unregularized DeepONet, keeping shape optimizers on track.",
      takeaway:
        "Coordinate-queried neural operators stay invariant under mesh vertex permutation and preserve accurate shape derivatives.",
      formalization: {
        label: "Operator Trunk Invariance & Shape-DINO Fréchet Loss",
        formula:
          "\\mathcal{G}_\\theta(a)(x) = \\sum_{k=1}^p b_k(a)\\,t_k(x), \\qquad \\mathcal{L}_{\\text{DINO}} = \\|\\mathcal{G}_\\theta - \\mathcal{G}\\|^2 + \\lambda\\,\\|D\\mathcal{G}_\\theta - D\\mathcal{G}\\|_{\\text{HS}}^2",
        note: "Supervising Fréchet shape derivatives cuts gradient error to $0.028$ vs $0.245$ for unregularized DeepONet [@lu2021deeponet; @shapedino2026; @gano2026].",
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
        "In a drag-vs-mass design plot where lower values are better on both axes, what defines a point on the Pareto frontier?",
      options: [
        "It achieves lower drag and lower mass simultaneously than the utopia point z*.",
        "It is strictly beaten on both drag and mass by nearby gray feasible designs.",
        "No feasible design can improve one objective (such as drag) without making the other objective (mass) worse.",
        "It always maximizes the linear weighted sum 0.5*J1 + 0.5*J2."
      ],
      correctIndex: 2,
      hint: "Think about what separates the solid curve from the dominated gray cloud behind it.",
      explanation:
        "Pareto-optimal designs are non-dominated: you can only reduce drag further by accepting higher mass, and vice versa.",
      presetPatch: { mode: "pareto", paretoWeight: 0.52, epsilonBound: 0.68 },
      visibleLayers: ["pareto", "linear"],
      camera: { scale: 1.05, nx: 0.50, ny: 0.50 }
    },
    {
      id: "lab25-q2",
      kicker: "Concept Check",
      title: "Why Weighted Sums Skip Concave Indents",
      question:
        "Why does sweeping weight w from 0 to 1 in linear scalarization w*J1 + (1-w)*J2 jump right over an inward-curving (non-convex) Pareto indent?",
      options: [
        "Linear scalarization sets mass J2 = 0 whenever w crosses 0.50.",
        "Minimizing a linear sum slides a straight line inward, so it can only touch points on the lower convex hull and skips designs recessed behind a chord.",
        "The Pareto frontier does not exist inside inward-curving segments.",
        "Drag J1 becomes undefined whenever a wing design has finite mass."
      ],
      correctIndex: 1,
      hint: "Picture resting a flat ruler against the outer curve from below: can it touch the middle of a dent?",
      explanation:
        "Supporting hyperplanes of a weighted linear sum can only touch the lower convex hull; any point inside a concave indent lies strictly above the outer chord.",
      presetPatch: { mode: "pareto", paretoWeight: 0.52, epsilonBound: 0.80 },
      visibleLayers: ["pareto", "linear"],
      camera: { scale: 1.08, nx: 0.50, ny: 0.50 }
    },
    {
      id: "lab25-q3",
      kicker: "Concept Check",
      title: "Chebyshev and ε-Constraint Reachability",
      question:
        "How do weighted Chebyshev scalarization and the ε-constraint method successfully land inside non-convex Pareto indents?",
      options: [
        "They delete dominated gray points until the frontier turns convex.",
        "They fit a Matérn-5/2 Gaussian Process through the utopia point z*.",
        "They double the aerodynamic drag objective inside concave regions.",
        "Chebyshev expands an axis-aligned L-infinity corner box from utopia z*, while ε-constraint caps J2 <= ε and minimizes J1 directly."
      ],
      correctIndex: 3,
      hint: "Compare pushing a flat ruler against a dent versus pushing a right-angle corner or capping mass below a horizontal ceiling.",
      explanation:
        "By the Bowman and Miettinen theorem, both right-angle L-infinity Chebyshev contours and J2 <= ε caps isolate every non-dominated point, convex or concave.",
      presetPatch: { mode: "pareto", paretoWeight: 0.52, epsilonBound: 0.62 },
      visibleLayers: ["pareto", "linear", "chebyshev", "epsilon"],
      camera: { scale: 1.08, nx: 0.50, ny: 0.50 }
    },
    {
      id: "lab25-q4",
      kicker: "Concept Check",
      title: "Gaussian Process Exploration vs Exploitation",
      question:
        "In Mode B (Matérn-5/2 GP + EGO), what combination produces the tallest peak in the purple Expected Improvement EI(x) acquisition curve?",
      options: [
        "An unexplored region where predicted mean μ(x) is low relative to f_min and uncertainty σ(x) is still wide.",
        "An already-evaluated noiseless point x_i where uncertainty σ(x_i) has collapsed to zero.",
        "The point with the largest observed cost f_max and zero variance.",
        "Any point where the hidden ground-truth curve has been toggled invisible."
      ],
      correctIndex: 0,
      hint: "Check the two terms of EI(x): low predicted cost (f_min - μ) and wide posterior spread σ.",
      explanation:
        "Expected Improvement balances exploitation (promising low mean) and exploration (wide uncertainty ribbon), ignoring already-sampled noiseless points.",
      presetPatch: { mode: "ego", gpLengthscale: 0.15, showGroundTruth: true },
      visibleLayers: ["ego"],
      camera: { scale: 1.0, nx: 0.50, ny: 0.50 }
    },
    {
      id: "lab25-q5",
      kicker: "Concept Check",
      title: "Mesh Renumbering and Fréchet Derivatives",
      question:
        "Why do DeepONet and Shape-DINO remain accurate when a CAD remesher randomly permutes vertex IDs, while FixedMesh_POD blows up by >20,000×?",
      options: [
        "DeepONet sorts vertex IDs back into canonical order using Expected Improvement.",
        "FixedMesh_POD only runs on 3D structural brackets, not airfoils.",
        "Neural operator trunks evaluate continuous spatial coordinates (x, y) rather than fixed array slots, and Shape-DINO further supervises Fréchet shape derivatives.",
        "Permuting vertex IDs changes the physical laws of airflow around a wing."
      ],
      correctIndex: 2,
      hint: "Ask what input a fixed-vector POD basis expects versus what a coordinate-based trunk network takes.",
      explanation:
        "Because coordinate trunks depend only on physical location (x, y), arbitrary vertex renumbering leaves predictions unchanged, while Fréchet supervision keeps shape gradients accurate.",
      presetPatch: { mode: "operators", permuteMesh: true },
      visibleLayers: ["operators", "table"],
      camera: { scale: 1.0, nx: 0.50, ny: 0.50 }
    }
  ],
  diveDeeper: [
    {
      id: "pareto-chebyshev",
      title: "Non-Convex Pareto Geometry & Augmented Chebyshev",
      category: "theory",
      formula: "\\min_{x \\in \\mathcal{X}} \\max_{i \\in \\{1,2\\}} w_i\\big(J_i(x) - z_i^*\\big) + \\rho\\,(J_1(x) + J_2(x))",
      markdown:
        "By the Miettinen / Bowman characterization, every point on a potentially non-convex Pareto frontier is an exact global minimizer of the augmented weighted Chebyshev problem for some weight vector $w > 0$ anchored at utopia $z^*$. In contrast, linear scalarization can only recover points on the lower convex hull, silently discarding the entire non-convex indent.",
      citations: ["alexandrov1998"]
    },
    {
      id: "matern-ego-math",
      title: "Matérn-5/2 Kernel & Closed-Form Expected Improvement",
      category: "theory",
      formula: "k_{5/2}(r) = \\sigma_f^2\\left(1 + \\sqrt{5}r + \\frac{5}{3}r^2\\right)e^{-\\sqrt{5}r}, \\quad \\mathrm{EI}(x) = (f_{\\min}-\\mu-\\xi)\\Phi(Z) + \\sigma\\phi(Z)",
      markdown:
        "Unlike the infinitely differentiable RBF kernel, the Matérn-$5/2$ kernel [@rasmussen2006gp] generates twice mean-square differentiable sample paths ($C^2$), matching physical engineering responses without over-smoothing sharp transitions. Combining exact Cholesky posterior $(\\mu, \\sigma)$ with Expected Improvement [@jones1998ego] drives sample-efficient global search.",
      citations: ["jones1998ego", "rasmussen2006gp"]
    },
    {
      id: "operator-frechet",
      title: "DeepONet, GANO & Shape-DINO Fréchet Supervision",
      category: "architecture",
      formula: "\\mathcal{G}_\\theta(a)(x) = \\sum_{k=1}^p b_k(a)\\,t_k(x), \\qquad \\mathcal{L}_{\\text{DINO}} = \\|\\mathcal{G}_\\theta - \\mathcal{G}\\|^2 + \\lambda\\,\\|D\\mathcal{G}_\\theta - D\\mathcal{G}\\|_{\\text{HS}}^2",
      markdown:
        "[@lu2021deeponet] decomposes operators into a geometry branch $b(a)$ and continuous spatial trunk $t(x)$, guaranteeing mesh-index permutation invariance. [@gano2026] and [@shapedino2026] push further by conditioning on continuous CAD/shape representations and matching Fréchet shape derivatives, preventing spurious surrogate gradients inside trust-region shape optimization [@alexandrov1998].",
      citations: ["lu2021deeponet", "shapedino2026", "gano2026", "alexandrov1998"]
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
      const gp = evalGpOnGrid(sim, params, 81);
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
      const gp = evalGpOnGrid(sim, params, 81);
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
        label: "FixedMesh_POD",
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
        "Mode A: Non-Convex Pareto Frontier (Drag J₁ vs Structural Mass J₂)",
        showEps
          ? `w=${w.toFixed(2)} · ε=${eps.toFixed(2)} · LINEAR SKIPS ${(res.linearSkippedFraction * 100).toFixed(0)}%`
          : `w=${w.toFixed(2)} · LINEAR SKIPS ${(res.linearSkippedFraction * 100).toFixed(0)}%`,
        PALETTE.blue
      );

      const pl = L.plot;
      ctx.save();
      ctx.beginPath();
      ctx.rect(L.arena.x, L.arena.y, L.arena.w, L.arena.h);
      ctx.clip();

      // Axes
      ctx.strokeStyle = PALETTE.mute;
      ctx.lineWidth = 1.2;
      ctx.beginPath();
      ctx.moveTo(pl.x, pl.y);
      ctx.lineTo(pl.x, pl.y + pl.h);
      ctx.lineTo(pl.x + pl.w, pl.y + pl.h);
      ctx.stroke();

      ctx.font = '600 10.5px ui-monospace, SFMono-Regular, Menlo, monospace';
      ctx.fillStyle = PALETTE.sub;
      ctx.textAlign = "center";
      ctx.fillText("Objective J₁ (Aerodynamic Drag C_D) →", pl.x + pl.w * 0.5, pl.y + pl.h + 22);
      ctx.save();
      ctx.translate(pl.x - 32, pl.y + pl.h * 0.5);
      ctx.rotate(-Math.PI / 2);
      ctx.fillText("Objective J₂ (Mass / Stress) →", 0, 0);
      ctx.restore();

      // Dominated feasible cloud
      for (const d of res.dominatedCloud) {
        const s = paretoToScreen(d.x, d.y, pl);
        ctx.beginPath();
        ctx.arc(s.x, s.y, 3, 0, Math.PI * 2);
        ctx.fillStyle = "rgba(148, 163, 184, 0.35)";
        ctx.fill();
      }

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

      // Linear scalarization tangent line w*J1 + (1-w)*J2 = c_lin
      const cLin = w * res.linearChoice.j1 + (1 - w) * res.linearChoice.j2;
      const linP0 = { j1: 0.12, j2: (cLin - w * 0.12) / (1 - w) };
      const linP1 = { j1: 1.15, j2: (cLin - w * 1.15) / (1 - w) };
      const sL0 = paretoToScreen(linP0.j1, linP0.j2, pl);
      const sL1 = paretoToScreen(linP1.j1, linP1.j2, pl);
      ctx.beginPath();
      ctx.moveTo(sL0.x, sL0.y);
      ctx.lineTo(sL1.x, sL1.y);
      ctx.strokeStyle = "rgba(227, 73, 72, 0.55)";
      ctx.lineWidth = 1.6;
      ctx.setLineDash([6, 4]);
      ctx.stroke();
      ctx.setLineDash([]);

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

      // Chebyshev L_inf box corner at chebyshevChoice
      const chebScr = paretoToScreen(res.chebyshevChoice.j1, res.chebyshevChoice.j2, pl);
      if (showCheb) {
        const utScr = paretoToScreen(res.utopia.x, res.utopia.y, pl);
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
        border: "#fecaca"
      });
      if (showCheb) {
        drawPillLabel(ctx, "Chebyshev", chebScr.x + 36, chebScr.y - 16, {
          color: PALETTE.green,
          bg: "#f0fdf4",
          border: "#bbf7d0"
        });
      }

      // Drag handles: weight slider along top bar & eps slider along right axis
      const wBarX = pl.x + pl.w * (0.18 + 0.64 * w);
      const wBarY = pl.y + 12;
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
          { hovered: hoveredHandle === "weight", active: activeHandle === "weight", accent: PALETTE.blue, labelOffsetY: 18 }
        );
      }
      if (showEps && isHandleFocused(state, "eps")) {
        drawDragHandle(
          ctx,
          { id: "eps", x: epsRight.x - 6, y: epsRight.y, radius: 7.5, label: `ε=${eps.toFixed(2)}` },
          { hovered: hoveredHandle === "eps", active: activeHandle === "eps", accent: PALETTE.purple, labelOffsetY: -18 }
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
      ctx.font = '600 11px Inter, ui-sans-serif, system-ui, sans-serif';
      ctx.fillStyle = PALETTE.ink;
      ctx.textAlign = "left";
      ctx.textBaseline = "middle";
      ctx.fillText(
        "Orange Arc = Non-Convex Pareto Indent (Skipped by Linear w·J₁ + (1−w)·J₂)",
        L.footer.x + 14,
        L.footer.y + 22,
        Math.max(120, L.footer.w - 28)
      );
      ctx.font = '500 10.5px ui-monospace, SFMono-Regular, Menlo, monospace';
      ctx.fillStyle = PALETTE.sub;
      ctx.fillText(
        `Chebyshev lands inside indent at t=${res.chebyshevChoice.t.toFixed(2)}  ·  ε-constraint isolates J₂ ≤ ${eps.toFixed(2)} at t=${res.epsilonChoice.t.toFixed(2)}`,
        L.footer.x + 14,
        L.footer.y + 48,
        L.footer.w - 28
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
        "Mode B: Exact Cholesky Matérn-5/2 GP Posterior (Click Plot to Evaluate)",
        `N=${sim.egoX.length} · l=${ls.toFixed(2)}`,
        PALETTE.blue
      );
      drawPanelFrame(
        ctx,
        L.eiFrame.x,
        L.eiFrame.y,
        L.eiFrame.w,
        L.eiFrame.h,
        "Closed-Form Expected Improvement Acquisition EI(x)",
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
          { hovered: hoveredHandle === "probe", active: activeHandle === "probe", accent: PALETTE.orange }
        );
      }

      // Lengthscale mini-bar
      if (isHandleFocused(state, "lengthscale")) {
        const lsNorm = clamp((ls - 0.05) / 0.3, 0, 1);
        const lsX = L.lsBar.x + lsNorm * L.lsBar.w;
        ctx.strokeStyle = PALETTE.line;
        ctx.lineWidth = 3;
        ctx.beginPath();
        ctx.moveTo(L.lsBar.x, L.lsBar.y + 18);
        ctx.lineTo(L.lsBar.x + L.lsBar.w, L.lsBar.y + 18);
        ctx.stroke();
        drawDragHandle(
          ctx,
          { id: "lengthscale", x: lsX, y: L.lsBar.y + 18, radius: 6.5, label: `l=${ls.toFixed(2)}` },
          { hovered: hoveredHandle === "lengthscale", active: activeHandle === "lengthscale", accent: PALETTE.purple, labelOffsetY: 16 }
        );
      }

      ctx.restore();

      // EI Panel
      const eip = L.eiPlot;
      const maxEi = Math.max(1e-4, ...gp.ei);
      ctx.save();
      ctx.beginPath();
      ctx.rect(L.eiFrame.x + 8, L.eiFrame.y + 34, L.eiFrame.w - 16, L.eiFrame.h - 42);
      ctx.clip();

      ctx.beginPath();
      ctx.moveTo(eip.x, eip.y + eip.h);
      gp.xTest.forEach((x, i) => {
        const sx = eip.x + x * eip.w;
        const sy = eip.y + (1 - gp.ei[i] / maxEi) * eip.h;
        ctx.lineTo(sx, sy);
      });
      ctx.lineTo(eip.x + eip.w, eip.y + eip.h);
      ctx.closePath();
      ctx.fillStyle = "rgba(98, 80, 214, 0.18)";
      ctx.fill();

      ctx.beginPath();
      gp.xTest.forEach((x, i) => {
        const sx = eip.x + x * eip.w;
        const sy = eip.y + (1 - gp.ei[i] / maxEi) * eip.h;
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
      drawPillLabel(
        ctx,
        `Next EI* x=${gp.bestEiX.toFixed(2)}`,
        clamp(bestX, eip.x + 56, eip.x + eip.w - 56),
        eip.y + 12,
        { color: PALETTE.green, bg: "#f0fdf4", border: "#bbf7d0" }
      );
      ctx.restore();
      return;
    }

    // Mode C: Operator Generalization & Permutation Test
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
      "Mode C: Surface C_p(x/c) Surrogates Under Vertex-ID Permutation",
      permuted ? "VERTEX IDs PERMUTED" : "CANONICAL MESH ORDERING",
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
    ctx.rect(L.topFrame.x + 8, L.topFrame.y + 34, L.topFrame.w - 16, L.topFrame.h - 42);
    ctx.clip();

    // Axes
    ctx.strokeStyle = PALETTE.line;
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(cp.x, cp.y);
    ctx.lineTo(cp.x, cp.y + cp.h);
    ctx.lineTo(cp.x + cp.w, cp.y + cp.h);
    ctx.stroke();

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

    if (permuted) {
      drawPillLabel(ctx, "FixedMesh_POD EXPLODED (L2=277.12!)", cp.x + cp.w * 0.56, cp.y + 18, {
        color: PALETTE.red,
        bg: "#fef2f2",
        border: "#fecaca"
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
        { hovered: hoveredHandle === "camber", active: activeHandle === "camber", accent: PALETTE.purple }
      );
    }
    if (isHandleFocused(state, "thickness")) {
      drawDragHandle(
        ctx,
        { id: "thickness", x: thkX, y: ctrlY, radius: 7.5, label: `Thick ${(sim.thickness * 100).toFixed(0)}%` },
        { hovered: hoveredHandle === "thickness", active: activeHandle === "thickness", accent: PALETTE.orange }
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
      "Benchmark Comparison: Generalization & Fréchet Derivative Error",
      "DeepONet vs Shape-DINO vs FixedMesh_POD",
      PALETTE.purple
    );

    const bb = L.barBox;
    const rowH = bb.h / 3;
    ctx.save();
    bench.rows.forEach((row, idx) => {
      const ry = bb.y + idx * rowH + rowH * 0.5;
      const err = permuted ? row.permutedL2 : row.canonicalL2;
      const isBad = row.id === "fixed_pod" && permuted;

      ctx.font = '700 11px ui-monospace, SFMono-Regular, Menlo, monospace';
      ctx.fillStyle = isBad ? PALETTE.red : PALETTE.ink;
      ctx.textAlign = "left";
      ctx.textBaseline = "middle";
      ctx.fillText(row.label, bb.x, ry);

      ctx.font = '600 10.5px ui-monospace, SFMono-Regular, Menlo, monospace';
      ctx.fillStyle = isBad ? PALETTE.red : row.id === "shape_dino" ? PALETTE.green : PALETTE.blue;
      ctx.fillText(
        `L2=${err > 10 ? err.toFixed(2) : err.toFixed(4)}  ·  ∇_shape=${row.frechetGradError.toFixed(3)}`,
        bb.x + Math.min(220, bb.w * 0.42),
        ry
      );

      drawPillLabel(
        ctx,
        row.permutationInvariant ? "PERM INVARIANT" : isBad ? "20,680× BLOWUP" : "FRAGILE IDs",
        bb.x + bb.w - 64,
        ry,
        {
          color: row.permutationInvariant ? PALETTE.green : PALETTE.red,
          bg: row.permutationInvariant ? "#f0fdf4" : "#fef2f2",
          border: row.permutationInvariant ? "#bbf7d0" : "#fecaca"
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
      const epsRight = paretoToScreen(1.22, eps, L.plot);
      const out: DragHandle[] = [];
      if (isHandleFocused(state, "weight")) {
        out.push({ id: "weight", x: wBarX, y: L.plot.y + 12, radius: 8.5 });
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
      return [
        { id: "probe", x: pScrX, y: pScrY, radius: 8.5 },
        { id: "lengthscale", x: L.lsBar.x + lsNorm * L.lsBar.w, y: L.lsBar.y + 18, radius: 7.5 }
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
