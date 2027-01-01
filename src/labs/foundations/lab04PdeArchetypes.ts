import React from "react";
import {
  PALETTE,
  clamp,
  divergingColor,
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
  type PdeArchetype,
  type PdeSolverParams,
  type PdeSolverResult,
  solvePdeArchetype
} from "../../sim/foundationsPdeMech";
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

export interface Lab04Sim {
  x0: number;
  impulseAmp: number;
  uRight: number;
  mgIter: number;
  timeStepCount: number;
  lastParamIter: number;
  lastParamTimeSteps: number;
  activeSinglePde: boolean;
  res: PdeSolverResult;
  lastKey: string;
}

function getArchetype(params: LabParams): PdeArchetype {
  const raw = String(params.archetype ?? "elliptic");
  return raw === "parabolic" || raw === "hyperbolic" ? raw : "elliptic";
}

function syncFromParams(sim: Lab04Sim, params: LabParams): void {
  const pIter = clamp(Math.round(Number(params.mgIter ?? 8)), 1, 25);
  if (pIter !== sim.lastParamIter) {
    sim.mgIter = pIter;
    sim.lastParamIter = pIter;
  }
  const pSteps = clamp(Math.round(Number(params.timeStepCount ?? 48)), 0, 180);
  if (pSteps !== sim.lastParamTimeSteps) {
    sim.timeStepCount = pSteps;
    sim.lastParamTimeSteps = pSteps;
  }
}

function toSolverParams(sim: Lab04Sim, params: LabParams): PdeSolverParams {
  syncFromParams(sim, params);
  return {
    archetype: getArchetype(params),
    x0: sim.x0,
    impulseAmp: sim.impulseAmp,
    uLeft: Number(params.uLeft ?? 0.0),
    uRight: sim.uRight,
    mgIter: sim.mgIter,
    nu: Number(params.nu ?? 0.012),
    cSpeed: Number(params.cSpeed ?? 0.9),
    dt: Number(params.dt ?? 0.012),
    timeStepCount: sim.timeStepCount,
    show2DSlice: Boolean(params.show2DSlice ?? false)
  };
}

function ensureResult(sim: Lab04Sim, params: LabParams): PdeSolverResult {
  const sp = toSolverParams(sim, params);
  const key = [
    sp.archetype,
    sp.x0.toFixed(3),
    sp.impulseAmp.toFixed(3),
    sp.uLeft.toFixed(3),
    sp.uRight.toFixed(3),
    sp.mgIter,
    sp.nu.toFixed(4),
    sp.cSpeed.toFixed(3),
    sp.dt.toFixed(4),
    sp.timeStepCount
  ].join("|");
  if (key !== sim.lastKey) {
    sim.res = solvePdeArchetype(sp);
    sim.lastKey = key;
  }
  return sim.res;
}

interface Lab04Layout {
  topFrame: { x: number; y: number; w: number; h: number };
  topInner: { x: number; y: number; w: number; h: number };
  plot1D: { x: number; y: number; w: number; h: number; yMin: number; yMax: number; legendY: number };
  slice2D: { x: number; y: number; w: number; h: number } | null;
  botLeftFrame: { x: number; y: number; w: number; h: number };
  botLeftPlot: { x: number; y: number; w: number; h: number };
  botRightFrame: { x: number; y: number; w: number; h: number };
  botRightPlot: { x: number; y: number; w: number; h: number };
}

function getPanelFrameInner(box: { x: number; y: number; w: number; h: number }): {
  x: number;
  y: number;
  w: number;
  h: number;
} {
  const isCompactH = box.h < 148;
  const isNarrowW = box.w < 460;
  const pad = isCompactH || isNarrowW ? (isCompactH ? 8 : 10) : 12;
  const headerH = isCompactH ? 22 : isNarrowW ? 38 : 34;
  return {
    x: box.x + pad,
    y: box.y + headerH,
    w: Math.max(20, box.w - pad * 2),
    h: Math.max(20, box.h - headerH - pad)
  };
}

function computeLayout(
  safe: SafeRect,
  show2D: boolean,
  singlePde = false,
  legendRows = 1
): Lab04Layout {
  const margin = safe.w < 460 || safe.h < 340 ? 8 : 16;
  const gap = safe.h < 340 ? 6 : 10;
  const innerSafeW = Math.max(180, safe.w - margin * 2);
  const innerSafeH = Math.max(150, safe.h - margin * 2);
  const baseX = safe.x + margin;
  const baseY = safe.y + margin;

  const stackBot = !singlePde && (safe.w < 560 || safe.w < safe.h * 0.95);
  const topH = singlePde
    ? innerSafeH
    : stackBot
    ? Math.max(120, Math.round((innerSafeH - gap * 2) * (show2D ? 0.48 : 0.43)))
    : Math.round((innerSafeH - gap) * 0.54);
  const botH = singlePde
    ? 0
    : stackBot
    ? Math.max(72, Math.round((innerSafeH - topH - gap * 2) * 0.5))
    : Math.max(116, innerSafeH - topH - gap);
  const topFrame = { x: baseX, y: baseY, w: innerSafeW, h: topH };
  const topInner = getPanelFrameInner(topFrame);

  // Reserved legend band at top of plot1D so curves never hit legend pills
  const legendBandH = legendRows > 1 ? 38 : 22;

  let plot1DBox = {
    x: topInner.x + 28,
    y: topInner.y + 4,
    w: Math.max(80, topInner.w - 36),
    h: Math.max(46, topInner.h - 22)
  };
  let slice2D: Lab04Layout["slice2D"] = null;

  if (show2D) {
    if (topInner.w >= 500) {
      const sqSize = Math.min(topInner.h - 10, Math.round(topInner.w * 0.34));
      slice2D = {
        x: topInner.x + topInner.w - sqSize - 2,
        y: topInner.y + Math.max(2, (topInner.h - sqSize) * 0.5),
        w: sqSize,
        h: sqSize
      };
      plot1DBox = {
        x: topInner.x + 32,
        y: topInner.y + 4,
        w: Math.max(110, slice2D.x - (topInner.x + 32) - 14),
        h: Math.max(48, topInner.h - 24)
      };
    } else if (topInner.h >= 145) {
      // Mobile portrait / tall safe area: stack 1D on top, square 2D slice below
      const sliceGap = 18;
      const sqSize = clamp(Math.floor((topInner.h - sliceGap) * 0.42), 54, Math.min(topInner.w - 16, 120));
      const p1H = Math.max(46, topInner.h - sqSize - sliceGap);
      plot1DBox = {
        x: topInner.x + 24,
        y: topInner.y + 2,
        w: Math.max(80, topInner.w - 30),
        h: p1H
      };
      slice2D = {
        x: topInner.x + (topInner.w - sqSize) * 0.5,
        y: plot1DBox.y + plot1DBox.h + sliceGap,
        w: sqSize,
        h: sqSize
      };
    } else {
      // Short mobile height (< 145): side-by-side compact 1D + square 2D
      const sqSize = clamp(topInner.h - 6, 48, Math.floor(topInner.w * 0.34));
      slice2D = {
        x: topInner.x + topInner.w - sqSize - 2,
        y: topInner.y + Math.max(2, (topInner.h - sqSize) * 0.5),
        w: sqSize,
        h: sqSize
      };
      plot1DBox = {
        x: topInner.x + 24,
        y: topInner.y + 2,
        w: Math.max(80, slice2D.x - (topInner.x + 24) - 8),
        h: Math.max(42, topInner.h - 20)
      };
    }
  }

  const clampedLegendBand = Math.min(legendBandH, Math.max(16, plot1DBox.h * 0.34));
  const plot1D = {
    x: plot1DBox.x,
    y: plot1DBox.y + clampedLegendBand,
    w: plot1DBox.w,
    h: Math.max(28, plot1DBox.h - clampedLegendBand),
    yMin: -1.4,
    yMax: 2.25,
    legendY: plot1DBox.y + 2
  };

  const botY = topFrame.y + topFrame.h + gap;
  const botLeftFrame = stackBot
    ? { x: baseX, y: botY, w: innerSafeW, h: botH }
    : { x: baseX, y: botY, w: Math.round((innerSafeW - gap) * 0.52), h: botH };
  const botRightFrame = stackBot
    ? { x: baseX, y: botY + botH + gap, w: innerSafeW, h: Math.max(72, innerSafeH - topH - botH - gap * 2) }
    : { x: baseX + botLeftFrame.w + gap, y: botY, w: innerSafeW - gap - botLeftFrame.w, h: botH };

  const blInner = getPanelFrameInner(botLeftFrame);
  const brInner = getPanelFrameInner(botRightFrame);

  const botLeftPlot = {
    x: blInner.x + 28,
    y: blInner.y + 2,
    w: Math.max(70, blInner.w - 34),
    h: Math.max(26, blInner.h - 18)
  };
  const botRightPlot = {
    x: brInner.x + 30,
    y: brInner.y + 2,
    w: Math.max(70, brInner.w - 36),
    h: Math.max(26, brInner.h - 18)
  };

  return {
    topFrame,
    topInner,
    plot1D,
    slice2D,
    botLeftFrame,
    botLeftPlot,
    botRightFrame,
    botRightPlot
  };
}

function map1DX(p: Lab04Layout["plot1D"], xVal: number): number {
  return p.x + clamp(xVal, 0, 1) * p.w;
}

function map1DY(p: Lab04Layout["plot1D"], yVal: number): number {
  const t = (yVal - p.yMin) / (p.yMax - p.yMin);
  return p.y + (1 - t) * p.h;
}

function buildHandles(safe: SafeRect, state: LabRenderState<Lab04Sim>): DragHandle[] {
  const arch = getArchetype(state.params);
  const show2D = arch === "elliptic" && Boolean(state.params.show2DSlice);
  const singlePde = !hasLayer(state, "fft") && !hasLayer(state, "residual");
  state.sim.activeSinglePde = singlePde;
  const legendRows = !singlePde && arch === "elliptic" && safe.w < 460 ? 2 : 1;
  const layout = computeLayout(safe, show2D, singlePde, legendRows);
  const { plot1D, botRightPlot } = layout;

  const srcX = map1DX(plot1D, state.sim.x0);
  const srcY = map1DY(plot1D, clamp(state.sim.impulseAmp, -0.95, 1.45));
  const bcX = map1DX(plot1D, 1.0);
  const bcY = map1DY(plot1D, clamp(state.sim.uRight, -1.0, 1.2));

  const scrubT =
    arch === "elliptic"
      ? (state.sim.mgIter - 1) / 24
      : state.sim.timeStepCount / 180;
  const scrubX = botRightPlot.x + clamp(scrubT, 0, 1) * botRightPlot.w;
  const scrubY = botRightPlot.y + botRightPlot.h * 0.5;

  const all: DragHandle[] = [
    {
      id: "source",
      x: srcX,
      y: srcY,
      radius: 9,
      label: `x₀=${state.sim.x0.toFixed(2)}`
    },
    {
      id: "bcRight",
      x: bcX,
      y: bcY,
      radius: 8,
      label: `u(1)=${state.sim.uRight.toFixed(2)}`
    }
  ];
  if (!singlePde && hasLayer(state, "residual")) {
    all.push({
      id: "scrub",
      x: scrubX,
      y: scrubY,
      radius: 8,
      label: arch === "elliptic" ? `k=${state.sim.mgIter}` : `step=${state.sim.timeStepCount}`
    });
  }
  return all.filter((h) => isHandleFocused(state, h.id));
}

const Lab04Inspector: React.FC<LabInspectorProps<Lab04Sim>> = ({ sim, params }) => {
  const h = React.createElement;
  const res = ensureResult(sim, params);
  const arch = getArchetype(params);
  const svgW = 264;
  const svgH = 104;
  const padL = 30;
  const padR = 10;
  const padT = 12;
  const padB = 22;
  const pw = svgW - padL - padR;
  const ph = svgH - padT - padB;

  const maxIter = 25;
  const jacLogs = res.jacobiResidualHistory.map((r) => Math.log10(Math.max(1e-12, r)));
  const mgLogs = res.mgResidualHistory.map((r) => Math.log10(Math.max(1e-12, r)));
  const logMax = Math.max(2, ...jacLogs, ...mgLogs);
  const logMin = -11;

  const toPath = (arr: number[]) =>
    arr
      .map((lv, idx) => {
        const px = padL + (idx / maxIter) * pw;
        const t = clamp((lv - logMin) / (logMax - logMin), 0, 1);
        const py = padT + (1 - t) * ph;
        return `${idx === 0 ? "M" : "L"}${px.toFixed(1)},${py.toFixed(1)}`;
      })
      .join(" ");

  const curX = padL + (sim.mgIter / maxIter) * pw;
  const lowKJac = 0.5 * (res.errorSpectrumJacobi[0] + res.errorSpectrumJacobi[1]);
  const lowKMg = 0.5 * (res.errorSpectrumMg[0] + res.errorSpectrumMg[1]);
  const highKJac =
    res.errorSpectrumJacobi.slice(7, 16).reduce((a, b) => a + b, 0) / 9;
  const highKMg = res.errorSpectrumMg.slice(7, 16).reduce((a, b) => a + b, 0) / 9;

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
      h("span", null, "2-Grid V-Cycle vs Jacobi Residual (log₁₀)"),
      h(
        "span",
        { style: { fontFamily: "ui-monospace, monospace", color: PALETTE.green } },
        `MG ${res.mgResidualInf.toExponential(1)}`
      )
    ),
    h(
      "svg",
      { viewBox: `0 0 ${svgW} ${svgH}`, width: "100%", style: { display: "block" } },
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
      h("path", { d: toPath(jacLogs), fill: "none", stroke: PALETTE.orange, strokeWidth: 2 }),
      h("path", { d: toPath(mgLogs), fill: "none", stroke: PALETTE.green, strokeWidth: 2.2 }),
      h("text", { x: padL - 4, y: padT + 8, textAnchor: "end", fontSize: 8, fill: PALETTE.mute }, logMax.toFixed(0)),
      h("text", { x: padL - 4, y: padT + ph, textAnchor: "end", fontSize: 8, fill: PALETTE.mute }, String(logMin)),
      h("text", { x: padL + pw * 0.5, y: svgH - 4, textAnchor: "middle", fontSize: 8, fill: PALETTE.mute }, "Solver Iterations (0..25)")
    ),
    h(
      "div",
      { style: { borderTop: `1px solid ${PALETTE.line}`, paddingTop: 7, fontSize: 10, color: PALETTE.sub } },
      h(
        "div",
        { style: { display: "flex", justifyContent: "space-between", marginBottom: 4, fontWeight: 600 } },
        h("span", null, "Modal Error Split (DST k=1..2 vs k=8..16)"),
        h(
          "span",
          { style: { fontFamily: "ui-monospace, monospace", color: PALETTE.blue } },
          arch.toUpperCase()
        )
      ),
      h(
        "div",
        {
          style: {
            display: "grid",
            gridTemplateColumns: "1fr 1fr",
            gap: 6,
            fontFamily: "ui-monospace, monospace",
            fontSize: 9.5
          }
        },
        h(
          "div",
          { style: { background: "#fff7ed", border: `1px solid ${PALETTE.orange}55`, borderRadius: 6, padding: "4px 6px" } },
          h("div", { style: { color: PALETTE.orange, fontWeight: 700 } }, "Jacobi (ω=2/3)"),
          h("div", null, `Low k: ${lowKJac.toExponential(1)}`),
          h("div", null, `High k: ${highKJac.toExponential(1)}`)
        ),
        h(
          "div",
          { style: { background: "#ecfdf5", border: `1px solid ${PALETTE.green}55`, borderRadius: 6, padding: "4px 6px" } },
          h("div", { style: { color: PALETTE.green, fontWeight: 700 } }, "2-Grid V-Cycle"),
          h("div", null, `Low k: ${lowKMg.toExponential(1)}`),
          h("div", null, `High k: ${highKMg.toExponential(1)}`)
        )
      )
    )
  );
};

export const lab04PdeArchetypes: LabDefinition<Lab04Sim> = {
  slug: "pde-archetypes-greens-solvers",
  code: "0.4",
  pillarId: "foundations",
  title: "PDE Archetypes, Green's Functions & Multigrid",
  shortTitle: "PDE Archetypes & MG",
  subtitle:
    "Elliptic Poisson (global Green's kernels & 2-grid V-cycle multigrid), parabolic heat diffusion, and hyperbolic wave propagation across physical and spectral bases.",
  tags: ["Physics Theory", "Foundational"],
  previewKind: "pde",
  controlsSummary: "Drag Impulse x₀, Boundary u(1) & Iteration/Time Scrub · Toggle 2D Poisson Slice",
  landmarkPapers: ["leveque2002", "ferziger2020", "chorin1968", "tancik2020fourier", "li2021fno"],
  hasTransport: true,
  introPages: [
    {
      id: "intro-0-overview",
      kicker: "Big Picture",
      title: "Overview: PDE Archetypes & MG",
      body: "Picture a taut 1-meter guitar string pinned tightly to rigid pegs at both ends ($x = 0$ and $x = 1$, height $u = 0$), drawn flat on screen right now.\n\nIn this lab, you will explore the three great families of physical laws on this exact same grid: steady equilibrium, spreading heat, and traveling waves. Engineers simulate wing pressure, hot silicon chips, and sound waves using these same three models.",
      callout: "Elliptic Poisson (global Green's kernels & 2-grid V-cycle multigrid), parabolic heat diffusion, and hyperbolic wave propagation across physical and spectral bases.",
      camera: { scale: 1.01 }
    },
    {
      id: "intro-1-purpose",
      kicker: "PDE Fundamentals",
      title: "Three Behaviors of Physics (and Why Your Solver Must Match)",
      body: "All three are **partial differential equations (PDEs)** built around spatial curvature $u''(x)$, which measures how sharply a curve bends relative to its neighbors. Surprisingly, changing how curvature connects to time splits physics into three completely different worlds: **instant global balance** (elliptic), **one-way smoothing** (parabolic), and **energy-preserving travel** (hyperbolic). Knowing which family you face decides how fast signals travel and which numerical solver succeeds without stalling or exploding. Next, we press on this string to meet Family 1.",
      callout: "On screen right now: a flat 1-meter physical domain $x \\in [0, 1]$ pinned to rigid boundary pegs at $u(0) = u(1) = 0$.",
      presetPatch: {
        archetype: "elliptic",
        mgIter: 8,
        timeStepCount: 48,
        uLeft: 0.0,
        nu: 0.012,
        cSpeed: 0.9,
        dt: 0.012,
        show2DSlice: false
      },
      visibleLayers: [],
      canvasStage: "intro-setup",
      focusHandles: [],
      hudIndices: [],
      autoPlay: false,
      camera: { scale: 1.12, nx: 0.50, ny: 0.45 }
    },
    {
      id: "intro-2-elliptic-poisson",
      kicker: "Family 1: Elliptic Equilibrium",
      title: "Steady Balance: Poisson's Equation and Global Coupling",
      body: "Slide 1 introduced our pinned 1-meter string at rest. Now push upward with one fingertip at $x_0 = 0.42$ (the shaded orange force spike $f(x)$) and wait until every vibration dies out. At steady balance, string tension cancels the applied push everywhere at once. Writing that force balance compactly gives $-u''(x) = f(x)$, known as **Poisson's equation** (where the 1D Laplacian $\\nabla^2 u$ is simply curvature $u''$).\n\nNotice what is missing from this equation: there is no time variable $t$. Physicists call this an **elliptic PDE**. Because steady balance links the entire string simultaneously, information effectively has **infinite signal speed**.\n\nPressing at one single spot tilts the entire green curve $u(x)$ all the way to both pegs at $x = 0$ and $x = 1$ at once. As a gut check, pressing dead-center at $x_0 = 0.5$ makes a symmetric tent; sliding left steepens the left slope and flattens the right. The HUD readout `Exact ||r||∞ ≈ 1e-14` confirms force balance holds across all `64` grid intervals. Next, we see why this simple tent unlocks every linear load in 1D and 2D.",
      callout: "Shaded orange $f(x)$ is the input push; solid green $u(x)$ is steady equilibrium height solving $-u''(x) = f(x)$ across both pegs at once.",
      presetPatch: {
        archetype: "elliptic",
        mgIter: 8,
        timeStepCount: 48,
        uLeft: 0.0,
        nu: 0.012,
        cSpeed: 0.9,
        dt: 0.012,
        show2DSlice: false
      },
      visibleLayers: ["pde"],
      canvasStage: "intro-elliptic",
      focusHandles: [],
      hudIndices: [0],
      autoPlay: false,
      camera: { scale: 1.18, nx: 0.46, ny: 0.44 }
    },
    {
      id: "intro-3-greens-purpose",
      kicker: "Green's Functions & 2D Slices",
      title: "What Green's Function G(x, x₀) Is For (and the 2D Plate)",
      body: "Slide 2 showed that a single upward push at $x_0$ lifts the pinned string into a crisp two-segment tent. Mathematicians call that single-push response **Green's function**, written $G(x, x_0)$. Why does one tent matter so much? Because Poisson's equation is **linear**: once you know the response to one push, you can build the exact steady answer for *any* complicated force $f(x)$ by stacking weighted tents together, $u(x) = \\int G(x, x_0) f(x_0)\\,dx_0$.\n\nIn Step 2, that exact curve also gives us ground truth for judging iterative solvers. Now look at the square **2D Poisson Slice** beside the 1D curve. Picture a rubber drumhead clamped at height `0` on all four edges and poked at $(x_0, 0.5)$, colored red for positive lift, white for zero, and blue for negative dip.\n\nThe 1D green tent is simply the horizontal centerline cut straight across that 2D plate. Next, we leave steady balance behind to meet Family 2: heat spreading in time.",
      callout: "Green's function $G(x, x_0)$ is a linear superposition building block; the 1D curve is the centerline cut of the 2D clamped plate.",
      presetPatch: {
        archetype: "elliptic",
        mgIter: 8,
        timeStepCount: 48,
        uLeft: 0.0,
        nu: 0.012,
        cSpeed: 0.9,
        dt: 0.012,
        show2DSlice: true
      },
      visibleLayers: ["pde"],
      canvasStage: "intro-greens-purpose",
      focusHandles: [],
      hudIndices: [0],
      autoPlay: false,
      camera: { scale: 1.04, nx: 0.50, ny: 0.48 }
    },
    {
      id: "intro-4-parabolic-heat",
      kicker: "Family 2: Parabolic Diffusion",
      title: "Heat Flow: Why Sharp Temperature Spikes Melt First",
      body: "Slides 2 and 3 explored timeless steady balance. Now dip both ends of that same 1-meter metal rod into ice water (`0 °C`). We start from the jagged dashed gray profile $u_0$: one broad warm hill covered with tight ripples. Temperature evolves via $\\partial u / \\partial t = \\nu\\,\\partial^2 u / \\partial x^2$, called the **parabolic heat equation**, where **thermal diffusivity** $\\nu$ sets how fast heat conducts.\n\nWhy do tiny spikes melt almost instantly while the broad hill cools slowly? Because the rate of change equals curvature. Sharp narrow spikes bend steeply and pour heat into cooler neighbors fast, while broad hills are nearly flat and drain sluggishly. In fact, a tight `k = 10` ripple bends $10^2 = 100$ times harder than a broad `k = 1` arch, so it fades `100` times faster!\n\nUnlike steady Poisson balance, heat flow is strictly one-way and drains **thermal energy** ($L^2$ norm) continuously. Try running heat backward in time and tiny noise explodes. Next, we meet Family 3, where curvature drives motion that never fades.",
      callout: "Sharp temperature spikes have steep curvature, so parabolic diffusion melts fine ripples first while total thermal energy decays.",
      presetPatch: {
        archetype: "parabolic",
        mgIter: 8,
        timeStepCount: 18,
        uLeft: 0.0,
        nu: 0.014,
        cSpeed: 0.9,
        dt: 0.012,
        show2DSlice: false
      },
      visibleLayers: ["pde"],
      canvasStage: "intro-parabolic",
      focusHandles: [],
      hudIndices: [2],
      autoPlay: true,
      camera: { scale: 1.12, nx: 0.50, ny: 0.44 }
    },
    {
      id: "intro-5-hyperbolic-wave",
      kicker: "Family 3: Hyperbolic Waves",
      title: "Wave Motion: Carrying Energy at Finite Speed c",
      body: "Slide 4 showed parabolic diffusion melting sharp ripples and draining energy. Now pluck our pinned guitar string and let go. Its motion obeys $\\partial^2 u / \\partial t^2 = c^2\\,\\partial^2 u / \\partial x^2$, the **hyperbolic wave equation**.\n\nNotice the crucial upgrade on the left side: curvature now drives *acceleration* (second time derivative) instead of velocity. Because inertia carries the moving string right past flat, pulses split cleanly and race left and right at finite **wave speed** $c$, with blue arrows showing local vertical velocity.\n\nUnlike decaying heat, an ideal wave keeps its total **Wave Energy** constant as pulses bounce cleanly off both pegs without smearing away. That finite speed $c$ also imposes a strict speed limit on explicit computer solvers, which we will break on purpose in Step 4. First, Step 1 lets you test elliptic global coupling with your own hands.",
      callout: "Hyperbolic waves transport energy cleanly at finite speed $c$ and reflect off boundaries without smearing out.",
      presetPatch: {
        archetype: "hyperbolic",
        mgIter: 8,
        timeStepCount: 36,
        uLeft: 0.0,
        nu: 0.012,
        cSpeed: 0.9,
        dt: 0.012,
        show2DSlice: false
      },
      visibleLayers: ["pde"],
      canvasStage: "intro-hyperbolic",
      focusHandles: [],
      hudIndices: [2],
      autoPlay: true,
      camera: { scale: 1.08, nx: 0.50, ny: 0.42 }
    }
  ],
  defaultParams: {
    archetype: "elliptic",
    mgIter: 8,
    timeStepCount: 48,
    uLeft: 0.0,
    nu: 0.012,
    cSpeed: 0.9,
    dt: 0.012,
    show2DSlice: false
  },
  controls: [
    {
      kind: "segment",
      key: "archetype",
      label: "PDE Archetype",
      options: [
        { value: "elliptic", label: "Elliptic (Poisson)" },
        { value: "parabolic", label: "Parabolic (Heat)" },
        { value: "hyperbolic", label: "Hyperbolic (Wave)" }
      ]
    },
    {
      kind: "slider",
      key: "mgIter",
      label: "Solver Iterations (MG vs Jacobi)",
      visibleWhen: (p) => getArchetype(p) === "elliptic",
      min: 1,
      max: 25,
      step: 1
    },
    {
      kind: "slider",
      key: "timeStepCount",
      label: "Time Steps (Heat / Wave)",
      visibleWhen: (p) => getArchetype(p) !== "elliptic",
      min: 0,
      max: 180,
      step: 2
    },
    {
      kind: "slider",
      key: "nu",
      label: "Diffusivity ν (Heat)",
      visibleWhen: (p) => getArchetype(p) === "parabolic",
      min: 0.002,
      max: 0.04,
      step: 0.002
    },
    {
      kind: "slider",
      key: "cSpeed",
      label: "Wave Speed c (CFL = cΔt/Δx)",
      visibleWhen: (p) => getArchetype(p) === "hyperbolic",
      min: 0.2,
      max: 1.45,
      step: 0.05
    },
    {
      kind: "toggle",
      key: "show2DSlice",
      label: "2D Poisson Slice",
      visibleWhen: (p) => getArchetype(p) === "elliptic",
      onLabel: "2D Slice On",
      offLabel: "1D Profile"
    }
  ],
  presets: [
    {
      id: "elliptic-greens-mg",
      label: "Elliptic Green's vs Multigrid",
      description: "Localized Dirac source at x₀=0.42: Jacobi stalls on k=1..2 while 2-grid V-cycle converges exponentially.",
      params: {
        archetype: "elliptic",
        mgIter: 6,
        uLeft: 0.0,
        show2DSlice: false
      }
    },
    {
      id: "elliptic-2d-slice",
      label: "2D Poisson Slice + BCs",
      description: "Couple 1D centerline Green's profile with a live 17×17 Red-Black SOR 2D Poisson slice.",
      params: {
        archetype: "elliptic",
        mgIter: 10,
        uLeft: -0.3,
        show2DSlice: true
      }
    },
    {
      id: "parabolic-heat-cn",
      label: "Parabolic Heat (Crank-Nicolson)",
      description: "Unconditionally stable implicit diffusion damps high-k modes as exp(-ν k² π² t).",
      params: {
        archetype: "parabolic",
        timeStepCount: 44,
        nu: 0.015,
        dt: 0.012,
        show2DSlice: false
      }
    },
    {
      id: "hyperbolic-wave-cfl",
      label: "Hyperbolic Wave & CFL Limit",
      description: "Leapfrog/Verlet propagates ±c d'Alembert fronts cleanly below CFL = 1; push c > 1.3 to break CFL.",
      params: {
        archetype: "hyperbolic",
        timeStepCount: 54,
        cSpeed: 0.9,
        dt: 0.012,
        show2DSlice: false
      }
    }
  ],
  steps: [
    {
      id: "elliptic-greens",
      title: "Elliptic Poisson & Global Green's Tent",
      body: "On screen right now, we are solving the 1D Poisson equilibrium equation $-u''(x) = f(x)$ on our pinned 1-meter string, where the shaded orange spike at $x_0 = 0.42$ is the localized push $f(x)$ and the solid green tent is **Green's function** $G(x, x_0)$ (you can also toggle **2D Poisson Slice** to view the clamped square plate).\n\nA student conjectures that because the applied force acts at a single localized spot $x_0$, shifting $x_0$ along the string should deform only the region near the fingertip while leaving the slopes at both far boundary pegs ($x = 0$ and $x = 1$) unchanged. Put that locality conjecture to the test by relocating $x_0$ noticeably along the string and checking how both pinned ends respond.",
      tryPrompt: "Test the locality conjecture by relocating the point push $x_0$ noticeably along the string and checking whether both pinned-end slopes respond simultaneously.",
      presetPatch: {
        archetype: "elliptic",
        mgIter: 8,
        timeStepCount: 48,
        uLeft: 0.0,
        nu: 0.012,
        cSpeed: 0.9,
        dt: 0.012,
        show2DSlice: false
      },
      visibleControls: ["show2DSlice"],
      visibleLayers: ["pde"],
      canvasStage: "elliptic-greens",
      focusHandles: ["source"],
      hudIndices: [0, 3],
      usesClock: false,
      autoPlay: false,
      goal: {
        prompt: "Relocate the point push noticeably along the string to test whether steady elliptic equilibrium alters slopes across both boundaries at once.",
        hint: "In $G(x, x_0) = \\min(x, x_0)(1 - \\max(x, x_0))$, how do the left slope $(1 - x_0)$ and right slope $(-x_0)$ respond when the push $x_0$ moves noticeably closer to either peg?",
        check: (sim) => Math.abs(sim.x0 - 0.42) >= 0.16,
        progressText: (sim) =>
          `x₀ = ${sim.x0.toFixed(2)} (shift |Δx₀| = ${Math.abs(sim.x0 - 0.42).toFixed(2)})`,
        insight:
          "Because elliptic PDEs balance forces everywhere at once (infinite signal speed), moving a single point push tilts the solution across both boundaries immediately."
      },
      takeaway:
        "Elliptic PDEs couple every point across the entire domain globally through a non-local Green's kernel.",
      whyExplanation:
        "You just refuted the locality conjecture and demonstrated **non-local elliptic coupling** on the 1D Poisson force-balance equation $-u''(x) = f(x)$. Because steady equilibrium contains no finite propagation speed, shifting the single push instantaneously altered both boundary slopes ($u'(0) = 1 - x_0$ and $u'(1) = -x_0$) across the entire string. That global reach explains why Step 2's local neighbor-averaging solvers stall on fine grids.",
      camera: { scale: 1.12, nx: 0.50, ny: 0.46 },
      formalization: {
        label: "Formalize the 1D Green's Kernel",
        formula:
          "-\\nabla^2 u = \\delta(x - x_0) \\implies G(x, x_0) = \\min(x, x_0)\\big(1 - \\max(x, x_0)\\big)",
        note: "With zero Dirichlet boundary conditions, the 1D Poisson Green's function is a piecewise-linear tent peaking at $x_0$.",
        citations: ["ferziger2020"]
      }
    },
    {
      id: "jacobi-vs-multigrid",
      title: "Why Local Smoothers Stall & Multigrid Wins",
      bridgePages: [
        {
          id: "bridge-2a-grid-diagnostics",
          kicker: "Concept Bridge 1 of 2",
          title: "Measuring Iterative Guesses: Modal Error e(x) and Residual ||r||∞",
          body: "In Step 1, we solved 1D Poisson directly to get the exact dashed tent $u_{\\text{exact}}(x)$ (now with a faint background ripple $\\sin(7\\pi x)$ added to $f(x)$ so solvers must handle both broad hills and fine zig-zags). In real 2D and 3D engineering, grids have millions of cells, so computers cannot invert one giant matrix directly. Instead, they polish an initial guess step by step.\n\nTo see which error shapes survive, two charts now appear below the string. Bottom-left splits the true error $e(x) = u_{\\text{guess}} - u_{\\text{exact}}$ into sine waves using the **Discrete Sine Transform (DST)** across **wavenumber** $k = 1 \\dots 16$. Here $k = 1$ is one broad arch spanning the whole string, while $k = 16$ is a tight zig-zag.\n\nBecause real solvers do not know $u_{\\text{exact}}$ ahead of time, bottom-right tracks the observable **residual** $\\|r\\|_\\infty = \\max |-u_{\\text{guess}}'' - f|$ (worst force-balance mismatch) on a powers-of-10 $\\log_{10}$ scale. Next, we compare two solvers on these exact diagnostics.",
          callout: "Bottom-left $k = 1 \\dots 16$ splits error $u_{\\text{guess}} - u_{\\text{exact}}$ by wave scale; bottom-right tracks observable force-balance violation $\\|r\\|_\\infty$.",
          presetPatch: {
            archetype: "elliptic",
            mgIter: 4,
            timeStepCount: 48,
            uLeft: 0.0,
            nu: 0.012,
            cSpeed: 0.9,
            dt: 0.012,
            show2DSlice: false
          },
          visibleLayers: ["pde", "fft", "residual"],
          canvasStage: "multigrid",
          focusHandles: [],
          hudIndices: [1, 2],
          autoPlay: false,
          camera: { scale: 1.0, nx: 0.50, ny: 0.50 }
        },
        {
          id: "bridge-2b-jacobi-vs-mg",
          kicker: "Concept Bridge 2 of 2",
          title: "Weighted Jacobi (ω = 2/3) vs. the 2-Grid V-Cycle",
          body: "Bridge 1 introduced our modal error bars and residual plot. Now meet the two competing solvers on screen. The simplest thing you might try first is **Weighted Jacobi** ($\\omega = 2/3$, orange): every grid point moves `2/3` of the way toward the average of its left and right neighbors. That crushes tight zig-zags ($k = 8 \\dots 16$) in just a couple of sweeps.\n\nWhy does Jacobi stall on broad arches ($k = 1, 2$)? Because from one cell to the next, a broad arch looks almost flat, so local neighbor averages barely notice it (`Jac k=1 Err` stays huge).\n\nA **2-Grid Multigrid V-cycle** (green) solves this with a clever trick. After a couple of local sweeps, it **restricts** (downsamples) the smooth leftover residual onto a half-resolution coarse grid of spacing $2h$. On that coarse grid, a broad $k = 1$ arch spans half as many cells, looks twice as steep, and gets solved directly! Multigrid then **prolongates** (interpolates) that coarse fix back up to the fine grid and smooths again. In the HUD, **MG Gain** tells you how many times smaller Multigrid's residual is than Jacobi's.",
          callout: "Orange Jacobi stalls on broad $k = 1, 2$ arches; green 2-Grid Multigrid uses a coarse grid to erase every scale together.",
          presetPatch: {
            archetype: "elliptic",
            mgIter: 6,
            timeStepCount: 48,
            uLeft: 0.0,
            nu: 0.012,
            cSpeed: 0.9,
            dt: 0.012,
            show2DSlice: false
          },
          visibleLayers: ["pde", "fft", "residual"],
          canvasStage: "multigrid",
          focusHandles: ["scrub"],
          hudIndices: [1, 2, 3, 4],
          autoPlay: false,
          camera: { scale: 1.0, nx: 0.50, ny: 0.50 }
        }
      ],
      body: "On screen right now, orange **Weighted Jacobi** ($\\omega = 2/3$) and green **2-Grid Multigrid** are `4` sweeps into solving our 64-interval Poisson system against dashed $u_{\\text{exact}}$. On the bottom-left DST modal bars, orange Jacobi has already damped fine zig-zags ($k \\ge 8$), while its broad-arch bars ($k = 1, 2$) remain tall.\n\nA colleague claims that simply giving local Weighted Jacobi extra iterations will let it catch up to 2-Grid Multigrid across every wavenumber. Test that claim directly by advancing both solvers deeper into the run (via the iteration control or the blue **scrub handle** on the residual plot) and comparing how low-$k$ error and `MG Gain` evolve, then answer the concept check.",
      tryPrompt: "Test whether running more iterations lets local Weighted Jacobi catch up to 2-Grid Multigrid on broad low-$k$ modes, then answer the check.",
      presetPatch: {
        archetype: "elliptic",
        mgIter: 4,
        timeStepCount: 48,
        uLeft: 0.0,
        nu: 0.012,
        cSpeed: 0.9,
        dt: 0.012,
        show2DSlice: false
      },
      visibleControls: ["mgIter"],
      visibleLayers: ["pde", "fft", "residual"],
      canvasStage: "multigrid",
      focusHandles: ["scrub", "source"],
      hudIndices: [1, 2, 3, 4],
      usesClock: false,
      autoPlay: false,
      goal: {
        prompt: "Advance both iterative solvers far enough to expose the persistent multi-scale convergence gap between local Jacobi and 2-Grid Multigrid.",
        hint: "How fast does local neighbor averaging shrink a smooth $k = 1$ arch spanning `64` fine cells compared to a coarse-grid V-cycle as iteration count grows?",
        check: (sim, params) => {
          ensureResult(sim, params);
          return sim.mgIter >= 10;
        },
        progressText: (sim, params) => {
          const res = ensureResult(sim, params);
          return `Iter k=${sim.mgIter} · MG ||r||∞=${res.mgResidualInf.toExponential(1)} vs Jac=${res.jacobiResidualInf.toExponential(1)}`;
        },
        insight:
          "On the bottom-left modal spectrum, orange Jacobi stalls on broad k = 1, 2 arches while green Multigrid drops uniformly across every wavenumber."
      },
      microCheck: {
        question:
          "An engineer uses local Weighted Jacobi ($\\omega = 2/3$) on a fine Poisson grid and finds that jagged noise vanishes in `3` sweeps, yet global error barely drops after `20` sweeps. Why does adding a `2h` coarse grid in a 2-Grid V-cycle fix this?",
        options: [
          "Restricting the residual onto a `2h` coarse grid halves the cells per arch so smooth modes look twice as oscillatory and get removed directly by the coarse solve.",
          "Weighted Jacobi diverges on high wavenumbers unless relaxation weight $\\omega$ exceeds `2`.",
          "The coarse grid removes jagged high-$k$ zig-zags first so fine-grid Jacobi can converge directly on $k = 1$.",
          "Linear prolongation converts Poisson's elliptic equation into a hyperbolic wave equation that radiates global error out the pegs."
        ],
        correctIndex: 0,
        hint: "Imagine a smooth single arch spanning `64` fine grid cells: how many cells wide does that exact same arch look on a half-resolution coarse grid?",
        explanation:
          "On a coarse grid of spacing $2h$, broad low-$k$ errors span half as many cells and appear twice as steep relative to cell spacing. Solving the restricted residual equation on the coarse grid annihilates the global modes that local fine-grid stencils miss."
      },
      takeaway:
        "Multigrid pairs a local smoother for fine zig-zags with a coarse-grid solve that annihilates broad global error in $O(N)$ work.",
      whyExplanation:
        "You just refuted the extra-iterations claim and uncovered the multi-scale secret of fast elliptic solvers. Local neighbor averaging (`Weighted Jacobi`) damps high-frequency modes (`k = 8..16`) cleanly yet crawls on broad arches (`k = 1, 2`) whose amplification factor sits near $1 - O(h^2)$. Restricting the smooth residual onto a `2h` coarse grid turns broad arches into steep modes solved directly, driving `MG ||r||∞` down exponentially.",
      camera: { scale: 1.0, nx: 0.50, ny: 0.50 },
      formalization: {
        label: "Formalize 2-Grid V-Cycle Operators",
        formula:
          "\\mathcal{I}_h^{2h} = \\frac{1}{4}\\begin{bmatrix}1 & 2 & 1\\end{bmatrix}, \\qquad \\mathcal{I}_{2h}^h = \\frac{1}{2}\\begin{bmatrix}1 & 2 & 1\\end{bmatrix}^\\top",
        note: "Weighted Jacobi ($\\omega = 2/3$) damps high-frequency $k \\ge N/2$ modes locally while coarse-grid restriction eliminates the smooth $k = 1, 2$ modes directly.",
        citations: ["ferziger2020", "chorin1968"]
      }
    },
    {
      id: "parabolic-diffusion",
      title: "Parabolic Heat Diffusion & Spectral Damping",
      bridgePages: [
        {
          id: "bridge-3a-heat-diagnostics",
          kicker: "Concept Bridge",
          title: "Switching Diagnostics for Heat Flow: Modal Ripples & L² Decay",
          body: "Steps 1 and 2 solved timeless Poisson balance, so the bottom charts measured iterative solver error. Now we switch to time-evolving **parabolic** heat flow ($\\partial u / \\partial t = \\nu\\,\\partial^2 u / \\partial x^2$), so **both bottom charts switch to physical quantities**. Bottom-left $|\\hat{u}_k|$ now tracks the **actual temperature ripples** (gray bars for the jagged start $u_0$, blue bars for current $u(t)$). Bottom-right tracks **thermal energy** ($L^2$ norm $\\int \\frac{1}{2} u^2\\,dx$) draining smoothly into the cold ends.\n\nKeep an eye on the dimensionless **Diffusion number**, $r = \\nu\\,\\Delta t / \\Delta x^2$. It compares how far heat spreads in one tick $\\Delta t$ against cell width $\\Delta x$. A naive explicit **FTCS** (Forward-Time Central-Space, unplotted) update explodes into sawtooth noise as soon as $r > 0.5$.\n\nOur plotted blue **Crank-Nicolson** solver avoids that explosion by averaging curvature implicitly between step $n$ and step $n+1$. It stays rock-solid smooth for *any* $r > 0$. Next, push right past that explicit `0.5` barrier yourself.",
          callout: "Bottom charts now display real physical temperature modes $|\\hat{u}_k|$ and decaying thermal $L^2$ energy under implicit Crank-Nicolson.",
          presetPatch: {
            archetype: "parabolic",
            mgIter: 8,
            timeStepCount: 8,
            uLeft: 0.0,
            nu: 0.008,
            cSpeed: 0.9,
            dt: 0.012,
            show2DSlice: false
          },
          visibleLayers: ["pde", "fft", "residual"],
          canvasStage: "parabolic",
          focusHandles: ["scrub"],
          hudIndices: [0, 1, 2, 3],
          autoPlay: false,
          camera: { scale: 1.06, nx: 0.50, ny: 0.44 }
        }
      ],
      body: "On screen is our 1-meter metal rod cooled to `0 °C` at both ends under $\\partial u / \\partial t = \\nu\\,\\partial^2 u / \\partial x^2$, where each sine mode decays as $e^{-\\nu (k\\pi)^2 t}$ so tight ripples ($k = 8 \\dots 16$) melt far faster than the broad hill ($k = 1$). At the starting diffusivity, the dimensionless **Diffusion number** $r = \\nu\\,\\Delta t / \\Delta x^2$ sits safely below the `0.50` stability ceiling of explicit FTCS schemes.\n\nA student worries that any finite-difference heat solver must erupt into numerical sawtooth blowup once $r$ climbs well past `0.50`. Test that claim on our implicit **Crank-Nicolson** solver by driving the rod firmly into the high-$r$ regime past the explicit barrier and checking whether the blue temperature profile stays smooth as thermal $L^2$ energy drains.",
      tryPrompt: "Test whether implicit Crank-Nicolson breaks down in the high-diffusivity regime well past the `0.50` explicit FTCS stability barrier.",
      presetPatch: {
        archetype: "parabolic",
        mgIter: 8,
        timeStepCount: 8,
        uLeft: 0.0,
        nu: 0.008,
        cSpeed: 0.9,
        dt: 0.012,
        show2DSlice: false
      },
      visibleControls: ["nu", "timeStepCount"],
      visibleLayers: ["pde", "fft", "residual"],
      canvasStage: "parabolic",
      focusHandles: ["scrub"],
      hudIndices: [0, 1, 2, 3],
      usesClock: true,
      autoPlay: true,
      goal: {
        prompt: "Drive the thermal Diffusion number $r$ firmly beyond the `0.50` explicit FTCS barrier and verify whether implicit Crank-Nicolson stays smooth.",
        hint: "In $r = \\nu\\,\\Delta t / \\Delta x^2$, which physical property of the rod controls $r$ for fixed grid spacing $\\Delta x$ and step $\\Delta t$, and what does $|G_{\\mathrm{CN}}|$ stay bounded by past $r = 0.50$?",
        check: (sim, params) => ensureResult(sim, params).diffusionNumber > 0.75,
        progressText: (sim, params) => {
          const res = ensureResult(sim, params);
          return `Diffusion r = ${res.diffusionNumber.toFixed(2)} · L² Energy=${res.heatEnergy.toFixed(4)}`;
        },
        insight:
          "Explicit FTCS blows up numerically above r = 0.50, whereas implicit Crank-Nicolson remains unconditionally stable and smooth for every r > 0."
      },
      takeaway:
        "Parabolic diffusion damps fine ripples quadratically faster ($k^2$) than broad hills, and implicit Crank-Nicolson stays stable past $r = 0.5$.",
      whyExplanation:
        "You just refuted the universal-blowup worry and verified **unconditional implicit stability** on $u_t = \\nu u_{xx}$. Pushing $r = \\nu\\,\\Delta t / \\Delta x^2$ well past `0.50` would have triggered explosive sawtooth oscillations in explicit FTCS ($|G_{\\mathrm{FTCS}}| > 1$), yet Crank-Nicolson's centered tridiagonal solve keeps $|G_{\\mathrm{CN}}| = |(1 - 2r\\sin^2\\theta)/(1 + 2r\\sin^2\\theta)| \\le 1$ for every $r > 0$ while quadratic $k^2$ decay melts sharp spikes first.",
      camera: { scale: 1.06, nx: 0.50, ny: 0.44 },
      formalization: {
        label: "Formalize Modal Heat Decay",
        formula:
          "u_t = \\nu u_{xx} \\implies \\hat{u}_k(t) = \\hat{u}_k(0)\\,e^{-\\nu (k\\pi)^2 t}",
        note: "High wavenumbers decay quadratically faster ($k^2$), and Crank-Nicolson averages steps $n$ and $n+1$ for unconditional stability.",
        citations: ["leveque2002"]
      }
    },
    {
      id: "hyperbolic-cfl",
      title: "Hyperbolic Waves & the CFL Cone",
      bridgePages: [
        {
          id: "bridge-4a-wave-cfl",
          kicker: "Concept Bridge",
          title: "Finite-Speed Waves, 3-Point Verlet & the CFL Limit",
          body: "Unlike Step 3's decaying heat rod, the **hyperbolic wave equation** ($u_{tt} = c^2 u_{xx}$) preserves total energy. Look at the bottom charts now: modal bars stay steady in height instead of melting, and bottom-right **Wave Energy** $E(t)$ (kinetic $\\frac{1}{2} u_t^2$ plus elastic tension $\\frac{1}{2} c^2 u_x^2$) holds flat while the solver stays stable.\n\nTo step the plucked string forward explicitly, our **3-point Verlet stencil** updates cell $i$ by reading only its immediate left and right neighbors ($i - 1, i, i + 1$). Now check the ratio $\\mathrm{CFL} = c\\,\\Delta t / \\Delta x$, called the **CFL (Courant-Friedrichs-Lewy) number**. It counts how many grid cells of width $\\Delta x$ the real wave travels in one tick $\\Delta t$.\n\nDo a quick gut check: at $\\mathrm{CFL} = 1$, the wave travels exactly `1` cell per tick, right on the edge of the 3-point stencil. Push $\\mathrm{CFL} > 1$ and the physical wave outruns the stencil, triggering a purely **numerical red checkerboard blowup** (never real guitar physics). Next, cross that exact threshold yourself.",
          callout: "Below $\\mathrm{CFL} = 1$, Wave Energy $E(t)$ stays flat; above $\\mathrm{CFL} = 1$, the physical wave outruns the 3-point Verlet stencil and explodes.",
          presetPatch: {
            archetype: "hyperbolic",
            mgIter: 8,
            timeStepCount: 36,
            uLeft: 0.0,
            nu: 0.012,
            cSpeed: 0.85,
            dt: 0.012,
            show2DSlice: false
          },
          visibleLayers: ["pde", "fft", "residual"],
          canvasStage: "hyperbolic",
          focusHandles: ["scrub"],
          hudIndices: [0, 1, 2, 3],
          autoPlay: false,
          camera: { scale: 1.0, nx: 0.50, ny: 0.50 }
        }
      ],
      body: "On screen right now, a purple plucked wave travels cleanly back and forth at finite speed $c$, keeping its total **Wave Energy** $E(t)$ flat because the **CFL ratio** $c\\,\\Delta t / \\Delta x$ sits below `1.0` so the explicit 3-point Verlet stencil encloses the physical **cone of dependence**.\n\nAfter watching Crank-Nicolson stay smooth at large $r$ in Step 3, a colleague guesses that this explicit 3-point wave solver will merely blur slightly if a physical wave outruns one grid cell per tick. Falsify that guess directly by pushing the wave past the geometric causality limit and inspecting both the string profile and total Wave Energy.",
      tryPrompt: "Falsify the mild-blurring guess by driving the explicit 3-point wave solver past its geometric causality limit and observing what happens to the wave and energy.",
      presetPatch: {
        archetype: "hyperbolic",
        mgIter: 8,
        timeStepCount: 54,
        uLeft: 0.0,
        nu: 0.012,
        cSpeed: 0.85,
        dt: 0.012,
        show2DSlice: false
      },
      visibleControls: ["cSpeed", "timeStepCount"],
      visibleLayers: ["pde", "fft", "residual"],
      canvasStage: "hyperbolic",
      focusHandles: ["scrub", "source"],
      hudIndices: [0, 1, 2, 3],
      usesClock: true,
      autoPlay: true,
      goal: {
        prompt: "Breach the explicit causality limit ($\\mathrm{CFL} > 1$) so the physical wave outruns the 3-point Verlet stencil and exposes numerical instability.",
        hint: "With grid spacing $\\Delta x$ and step $\\Delta t$ fixed, what happens to the physical travel distance $c\\,\\Delta t$ compared to one stencil cell $\\Delta x$ as wave speed $c$ grows?",
        check: (sim, params) => ensureResult(sim, params).cflNumber > 1.0,
        progressText: (sim, params) => {
          const res = ensureResult(sim, params);
          return `CFL = ${res.cflNumber.toFixed(2)} (${res.cflNumber > 1.0 ? "Unstable blowup" : "Stable bounded"})`;
        },
        insight:
          "When cΔt exceeds Δx, physical waves outrun the 3-point spatial stencil, amplifying high-wavenumber checkerboard modes exponentially."
      },
      takeaway:
        "Explicit hyperbolic solvers must keep $\\mathrm{CFL} = c\\,\\Delta t / \\Delta x \\le 1$ so the discrete stencil encloses the physical cone of dependence.",
      whyExplanation:
        "You just refuted the mild-blurring guess by triggering a **Courant-Friedrichs-Lewy (CFL) numerical instability** on $u_{tt} = c^2 u_{xx}$. Once $c\\,\\Delta t > \\Delta x$, real physical signals jump farther than one grid cell per tick, leaving the 3-point Verlet stencil blind to its own causal inputs. Unlike implicit heat damping, that explicit causality violation amplifies high-wavenumber sawtooth errors exponentially and explodes numerical Wave Energy $E(t)$.",
      camera: { scale: 1.0, nx: 0.50, ny: 0.50 },
      formalization: {
        label: "Formalize the CFL Stability Condition",
        formula:
          "u_{tt} = c^2 u_{xx}, \\qquad \\mathrm{CFL} = \\frac{c\\,\\Delta t}{\\Delta x} \\le 1",
        note: "Respecting the physical domain of dependence mirrors why multi-scale neural operators and Fourier features carefully match global vs. local wave propagation.",
        citations: ["leveque2002", "li2021fno", "tancik2020fourier"]
      }
    }
  ],
  masteryQuiz: [
    {
      id: "quiz-04-greens-meaning",
      title: "Linear Superposition with Green's Function",
      question:
        "You already computed the 1D Poisson Green's tents $G(x, 0.25)$ and $G(x, 0.75)$ on a pinned string. A colleague claims you must re-solve the entire PDE from scratch if you apply a push of `+3` at $x = 0.25$ and `-2` at $x = 0.75$ simultaneously. What is the flaw in their claim?",
      options: [
        "Green's functions only describe decaying heat spikes, so steady loads need a Crank-Nicolson time loop.",
        "Because Poisson's equation $-u'' = f$ is linear, the exact steady response is simply the weighted sum $3\\,G(x, 0.25) - 2\\,G(x, 0.75)$.",
        "Simultaneous opposite pushes cancel out at both boundary pegs, forcing $u(x) = 0$ everywhere.",
        "Each extra point push multiplies the discrete Laplacian condition number by a factor of `2`."
      ],
      correctIndex: 1,
      hint: "If $-G''(x, x_0) = \\delta(x - x_0)$ and the operator $-d^2/dx^2$ is linear, what does $-d^2/dx^2$ give when applied to $3\\,G(x, 0.25) - 2\\,G(x, 0.75)$?",
      explanation:
        "Green's function $G(x, x_0)$ is the unit-impulse response of a linear elliptic operator. By linearity, any combination of point pushes or distributed load $f(x)$ produces the exact steady solution by superposition: $u(x) = \\int G(x, x_0) f(x_0)\\,dx_0$.",
      presetPatch: {
        archetype: "elliptic",
        mgIter: 8,
        timeStepCount: 48,
        uLeft: 0.0,
        nu: 0.012,
        cSpeed: 0.9,
        dt: 0.012,
        show2DSlice: false
      },
      visibleLayers: ["pde"],
      hudIndices: [0],
      autoPlay: false
    },
    {
      id: "quiz-04-elliptic-global",
      title: "Linking Global Coupling to Local Smoother Stall",
      question:
        "Shifting a single point push $x_0$ on the steady Poisson string immediately changes the slope all the way at both pinned ends ($x = 0$ and $x = 1$). Why does this exact elliptic property cause purely local neighbor-averaging solvers like Weighted Jacobi to stall on fine meshes?",
      options: [
        "Because Weighted Jacobi violates the parabolic $r \\le 0.5$ limit whenever $N > 32$.",
        "Because acoustic waves reflect off the boundary pegs faster than the iteration counter advances.",
        "Because elliptic balance couples every cell globally (infinite signal speed), while a local 3-point stencil communicates across only `1` cell per sweep, taking $O(N^2)$ sweeps to settle broad $k = 1$ arches.",
        "Because implicit Crank-Nicolson averages past and future iterations together."
      ],
      correctIndex: 2,
      hint: "If steady elliptic equilibrium needs information to cross all $N$ grid intervals, how far can a single local neighbor-averaging sweep carry a boundary correction?",
      explanation:
        "Elliptic PDEs contain no finite propagation speed: every cell balances against the entire domain simultaneously. A local smoother shifts information by only one grid cell per sweep, damping high-$k$ zig-zags quickly while leaving $k = 1$ global modes to crawl at $O(N^2)$ unless paired with a coarse multigrid level.",
      presetPatch: {
        archetype: "elliptic",
        mgIter: 12,
        timeStepCount: 48,
        uLeft: 0.0,
        nu: 0.012,
        cSpeed: 0.9,
        dt: 0.012,
        show2DSlice: true
      },
      visibleLayers: ["pde", "fft", "residual"],
      hudIndices: [0, 1],
      autoPlay: false
    },
    {
      id: "quiz-04-heat-damping",
      title: "Modal Decay Scaling in Heat Diffusion",
      question:
        "A heated metal rod starts with both a broad temperature arch ($k = 1$) and a sharp ripple ($k = 8$) evolving under $\\partial u / \\partial t = \\nu\\,\\partial^2 u / \\partial x^2$. How much faster does the $k = 8$ ripple decay?",
      options: [
        "At the exact same rate as $k = 1$, since both share the same thermal diffusivity $\\nu$.",
        "`8` times faster, because parabolic decay rate scales linearly with wavenumber $k$.",
        "It never decays at all because the heat equation strictly conserves Hamiltonian energy.",
        "`64` times faster, because the modal decay rate scales quadratically as $k^2$."
      ],
      correctIndex: 3,
      hint: "In the exponential decay rate $\\nu (k\\pi)^2$ inside $e^{-\\nu (k\\pi)^2 t}$, what ratio do you get when substituting $k = 8$ versus $k = 1$?",
      explanation:
        "Because spatial curvature is a second derivative ($\\partial^2 / \\partial x^2$), each sine mode decays as $e^{-\\nu (k\\pi)^2 t}$. Mode $k = 8$ therefore decays $8^2 = 64$ times faster than mode $k = 1$, melting fine spikes almost instantaneously.",
      presetPatch: {
        archetype: "parabolic",
        mgIter: 8,
        timeStepCount: 28,
        uLeft: 0.0,
        nu: 0.016,
        cSpeed: 0.9,
        dt: 0.012,
        show2DSlice: false
      },
      visibleLayers: ["pde", "fft", "residual"],
      hudIndices: [0, 3],
      autoPlay: false
    },
    {
      id: "quiz-04-cfl-meaning",
      title: "Mesh Refinement and the CFL Causality Limit",
      question:
        "An explicit 3-point Verlet wave solver is barely stable at $\\mathrm{CFL} = 0.95$. An engineer halves the grid spacing ($\\Delta x \\to \\Delta x / 2$) to capture sharper acoustic pulses while leaving wave speed $c$ and time step $\\Delta t$ unchanged. What happens and why?",
      options: [
        "The CFL ratio doubles to `1.90 > 1`, so the physical wave outruns the 3-point stencil in one tick and triggers violent numerical checkerboard blowup unless $\\Delta t$ is also halved.",
        "The simulation becomes twice as stable because smaller grid cells always shrink discretization error.",
        "Wave Energy $E(t)$ decays smoothly to zero as the finer mesh turns the wave equation parabolic.",
        "Only the boundary pegs become unstable while interior waves continue propagating cleanly at speed $c$."
      ],
      correctIndex: 0,
      hint: "What happens to $\\mathrm{CFL} = c\\,\\Delta t / \\Delta x$ when the denominator $\\Delta x$ is cut in half while $c$ and $\\Delta t$ remain fixed?",
      explanation:
        "Halving $\\Delta x$ without halving $\\Delta t$ doubles $\\mathrm{CFL} = c\\,\\Delta t / \\Delta x$ from `0.95` to `1.90`. Now physical signals travel `1.9` grid cells per tick, escaping the 3-point Verlet stencil's domain of dependence and driving exponential high-$k$ numerical blowup.",
      presetPatch: {
        archetype: "hyperbolic",
        mgIter: 8,
        timeStepCount: 54,
        uLeft: 0.0,
        nu: 0.012,
        cSpeed: 1.38,
        dt: 0.012,
        show2DSlice: false
      },
      visibleLayers: ["pde", "fft", "residual"],
      hudIndices: [0, 1, 2],
      autoPlay: false
    },
    {
      id: "quiz-04-pde-matching",
      title: "Matching Engineering Physics to PDE Solvers",
      question:
        "Which row correctly matches a real engineering problem, its governing PDE family, and the numerical solver property that controls it?",
      options: [
        "Acoustic shock wave in air -> Elliptic PDE -> solve with timeless 2-Grid Multigrid V-cycles.",
        "Incompressible steady pressure field -> Hyperbolic PDE -> keep Diffusion number $r \\le 0.5$.",
        "Steady electrostatic potential inside fixed metal walls -> Elliptic PDE -> pair local smoothing with a coarse grid to kill low-$k$ error.",
        "Heat cooling inside a steel turbine blade -> Hyperbolic PDE -> total thermal energy stays strictly constant forever."
      ],
      correctIndex: 2,
      hint: "Which physical system obeys timeless global balance (elliptic), which dissipates sharp ripples irreversibly (parabolic), and which carries energy at finite speed $c$ (hyperbolic)?",
      explanation:
        "Fixed-wall electrostatics (and incompressible Pressure-Poisson) are elliptic equilibrium problems where multigrid eliminates both fine and global error scales in $O(N)$ work. Heat conduction is parabolic (energy-damping), and acoustics are hyperbolic (finite speed $c$ with a CFL bound).",
      presetPatch: {
        archetype: "elliptic",
        mgIter: 12,
        timeStepCount: 48,
        uLeft: -0.2,
        nu: 0.012,
        cSpeed: 0.9,
        dt: 0.012,
        show2DSlice: true
      },
      visibleLayers: ["pde", "fft", "residual"],
      hudIndices: [0, 1, 2],
      autoPlay: false
    }
  ],
  diveDeeper: [
    {
      id: "dd-intro-1-purpose",
      slideIds: ["intro-0-overview", "intro-1-purpose"],
      title: "Second-Order PDE Classification via Characteristic Discriminant",
      category: "theory",
      markdown:
        "Any linear second-order PDE $A u_{xx} + B u_{xt} + C u_{tt} + \\dots = 0$ is classified by its characteristic discriminant $\\Delta = B^2 - 4AC$, mirroring conic sections [@leveque2002; @ferziger2020]. **Elliptic** equations ($\\Delta < 0$) have no real characteristics and couple globally; **parabolic** equations ($\\Delta = 0$) have one repeated characteristic and smooth irreversibly; **hyperbolic** equations ($\\Delta > 0$) have two real characteristic families along which signals travel at finite speed $\\pm c$.",
      formula:
        "\\Delta = B^2 - 4AC \\;\\Longrightarrow\\; \\begin{cases} < 0 & \\text{Elliptic (global balance)} \\\\ = 0 & \\text{Parabolic (diffusion)} \\\\ > 0 & \\text{Hyperbolic (waves at } \\pm c\\text{)} \\end{cases}",
      citations: ["leveque2002", "ferziger2020"]
    },
    {
      id: "dd-intro-2-elliptic-poisson",
      slideId: "intro-2-elliptic-poisson",
      title: "Maximum Principle & Discrete Tridiagonal Poisson Conditioning",
      category: "theory",
      markdown:
        "Harmonic functions ($-\\nabla^2 u = 0$) obey the **maximum principle**: extrema can occur only on domain boundaries, reflecting the global averaging nature of elliptic balance [@ferziger2020]. On an $N$-interval grid, the discrete 1D Laplacian matrix has condition number $\\kappa(A_h) = O(N^2) = O(h^{-2})$, which is why naive iterative solvers slow down quadratically as grids refine in Pressure-Poisson projection [@chorin1968].",
      formula:
        "\\lambda_k(A_h) = \\frac{4}{h^2}\\sin^2\\!\\left(\\frac{k\\pi h}{2}\\right), \\qquad \\kappa(A_h) = \\frac{\\lambda_{N-1}}{\\lambda_1} \\approx \\frac{4 N^2}{\\pi^2}",
      citations: ["ferziger2020", "chorin1968"]
    },
    {
      id: "dd-intro-3-greens-purpose",
      slideId: "intro-3-greens-purpose",
      title: "Green's Kernels in 1D vs. 2D/3D & Neural Kernel Operators",
      category: "theory",
      markdown:
        "The Green's function $G(x, x_0)$ is the continuous inverse kernel of the linear elliptic operator: $u(x) = \\int_\\Omega G(x, x_0) f(x_0)\\,dx_0$ [@ferziger2020]. While 1D Poisson has a bounded tent kernel, 2D and 3D free-space kernels develop logarithmic ($-\\frac{1}{2\\pi}\\ln r$) and inverse-distance ($\\frac{1}{4\\pi r}$) singularities near the source. Modern neural PDE architectures like GLOBE [@globe2025] embed analytical Green's-function basis expansions directly so surrogates generalize across unbounded external flow domains.",
      formula:
        "u(x) = \\int_\\Omega G(x, x_0)\\,f(x_0)\\,dx_0, \\qquad G_{2D}(r) = -\\frac{1}{2\\pi}\\ln r",
      citations: ["ferziger2020", "globe2025"]
    },
    {
      id: "dd-intro-4-parabolic-heat",
      slideId: "intro-4-parabolic-heat",
      title: "Energy Dissipation & Ill-Posedness of Backward Heat Flow",
      category: "theory",
      markdown:
        "Multiplying $u_t = \\nu u_{xx}$ by $u$ and integrating by parts with zero Dirichlet boundaries proves that thermal $L^2$ energy shrinks monotonically: $\\frac{d}{dt}\\int \\frac{1}{2}u^2\\,dx = -\\nu\\int (u_x)^2\\,dx \\le 0$ [@leveque2002]. Because each Fourier mode shrinks by $e^{-\\nu (k\\pi)^2 t}$, attempting to invert heat flow backward in time multiplies tiny high-$k$ rounding errors by $e^{+\\nu (k\\pi)^2 t}$, making backward diffusion catastrophically ill-posed [@ferziger2020].",
      formula:
        "\\frac{d}{dt}\\left(\\frac{1}{2}\\int_0^1 u^2\\,dx\\right) = -\\nu\\int_0^1 \\left(\\frac{\\partial u}{\\partial x}\\right)^2 dx \\le 0",
      citations: ["leveque2002", "ferziger2020"]
    },
    {
      id: "dd-intro-5-hyperbolic-wave",
      slideId: "intro-5-hyperbolic-wave",
      title: "d'Alembert Traveling Waves & Symplectic Hamiltonian Energy",
      category: "theory",
      markdown:
        "On an infinite line, every solution of $u_{tt} = c^2 u_{xx}$ splits via **d'Alembert's formula** into right-moving and left-moving waves $f(x - ct) + g(x + ct)$ traveling undistorted at speed $c$ [@leveque2002]. Integrating with time-reversible **Velocity-Verlet** (a symplectic integrator) preserves a shadow Hamiltonian with zero secular energy drift for millions of oscillations whenever $\\mathrm{CFL} \\le 1$ [@hairer2006].",
      formula:
        "E(t) = \\frac{1}{2}\\int_0^1 \\Big(u_t^2 + c^2 u_x^2\\Big)\\,dx = \\text{const}, \\qquad u(x,t) = f(x - ct) + g(x + ct)",
      citations: ["leveque2002", "hairer2006"]
    },
    {
      id: "dd-elliptic-greens",
      slideId: "elliptic-greens",
      title: "O(N) Tridiagonal Thomas Solve vs. 2D Red-Black SOR",
      category: "systems",
      markdown:
        "In 1D, the discrete Poisson stencil forms a sparse tridiagonal system that the **Thomas algorithm** solves directly in $O(N)$ flops to machine precision (`~1e-14`) [@ferziger2020]. Moving to the **2D Poisson Slice** couples four neighbors per cell and destroys tridiagonal bandwidth, requiring iterative relaxation (such as Red-Black SOR on our `17x17` slice), multigrid, or analytical Green's-function expansions [@globe2025].",
      formula:
        "-\\frac{u_{i-1} - 2u_i + u_{i+1}}{h^2} = f_i \\;\\xrightarrow{\\text{Thomas}}\\; \\mathcal{O}(N)\\text{ exact flops}",
      citations: ["ferziger2020", "globe2025"]
    },
    {
      id: "dd-bridge-2a-grid-diagnostics",
      slideId: "bridge-2a-grid-diagnostics",
      title: "Error vs. Residual & Discrete Sine Eigenbasis",
      category: "theory",
      markdown:
        "The algebraic error $e = u_{\\text{guess}} - u_{\\text{exact}}$ and observable residual $r = f - A u_{\\text{guess}}$ obey the residual equation $A e = -r$ [@ferziger2020]. Expanding in the Discrete Sine Transform eigenbasis $\\sin(k\\pi x)$ diagonalizes $A$: because eigenvalues grow as $k^2$, a tiny residual can still hide a large smooth $k = 1$ error! This same frequency imbalance explains spectral bias in coordinate neural networks [@tancik2020fourier].",
      formula:
        "A e = -r \\;\\implies\\; \\hat{e}_k = -\\frac{\\hat{r}_k}{\\lambda_k}, \\qquad \\lambda_k \\propto k^2",
      citations: ["ferziger2020", "tancik2020fourier"]
    },
    {
      id: "dd-bridge-2b-jacobi-vs-mg",
      slideId: "bridge-2b-jacobi-vs-mg",
      title: "Local Fourier Analysis of Weighted Jacobi (ω = 2/3)",
      category: "architecture",
      markdown:
        "For weighted Jacobi with damping parameter $\\omega$, mode $k$ shrinks per sweep by amplification factor $g_k(\\omega) = 1 - 2\\omega\\sin^2(k\\pi h / 2)$ [@ferziger2020]. Choosing $\\omega = 2/3$ minimizes the worst-case damping across the entire upper half of the spectrum ($N/2 \\le k \\le N-1$) to $|g_k| \\le 1/3$, wiping out high-frequency error in `2-3` sweeps while leaving $k = 1$ at $g_1 \\approx 1 - O(h^2)$ for the coarse grid to eliminate [@chorin1968].",
      formula:
        "g_k(\\omega) = 1 - 2\\omega\\sin^2\\!\\left(\\frac{k\\pi h}{2}\\right), \\qquad \\max_{k \\ge N/2}\\left|g_k(2/3)\\right| = \\frac{1}{3}",
      citations: ["ferziger2020", "chorin1968"]
    },
    {
      id: "dd-jacobi-vs-multigrid",
      slideId: "jacobi-vs-multigrid",
      title: "Multigrid V-Cycles vs. Neural Operators (FNO / RFF)",
      category: "architecture",
      markdown:
        "Multigrid achieves mesh-independent $O(N)$ convergence by combining local fine-grid smoothers with global coarse-grid solves via full-weighting restriction $\\mathcal{I}_h^{2h}$ and linear prolongation $\\mathcal{I}_{2h}^h$ [@ferziger2020]. Neural PDE models face the exact opposite spectral bias: vanilla MLPs learn low-$k$ modes first and stall on high-$k$ details unless given Random Fourier Features [@tancik2020fourier], while Fourier Neural Operators [@li2021fno] pair global spectral convolutions with local skip connections to cover every frequency simultaneously.",
      formula:
        "\\mathcal{I}_{h}^{2h} = \\frac{1}{4}\\begin{bmatrix}1 & 2 & 1\\end{bmatrix}, \\quad \\mathcal{I}_{2h}^{h} = \\frac{1}{2}\\begin{bmatrix}1 & 2 & 1\\end{bmatrix}^\\top, \\quad \\mathcal{K}(v) = \\mathcal{F}^{-1}\\!\\big(R_\\phi \\cdot \\mathcal{F}(v)\\big)",
      citations: ["ferziger2020", "tancik2020fourier", "li2021fno"]
    },
    {
      id: "dd-bridge-3a-heat-diagnostics",
      slideId: "bridge-3a-heat-diagnostics",
      title: "Von Neumann Stability: Explicit FTCS vs. Implicit Crank-Nicolson",
      category: "systems",
      markdown:
        "Applying von Neumann Fourier stability analysis to explicit FTCS yields amplification factor $G_{\\mathrm{FTCS}}(k) = 1 - 4r\\sin^2(k\\pi h / 2)$, which drops below $-1$ and explodes whenever $r = \\nu\\,\\Delta t / \\Delta x^2 > 1/2$ [@leveque2002]. Implicit **Crank-Nicolson** instead yields $G_{\\mathrm{CN}}(k) = (1 - 2r\\sin^2\\theta) / (1 + 2r\\sin^2\\theta)$, guaranteeing $|G_{\\mathrm{CN}}| \\le 1$ for every $r > 0$ at $O(N)$ tridiagonal solve cost [@ferziger2020].",
      formula:
        "G_{\\mathrm{FTCS}} = 1 - 4r\\sin^2\\theta \\;(|G|\\le 1 \\iff r \\le \\tfrac{1}{2}), \\qquad G_{\\mathrm{CN}} = \\frac{1 - 2r\\sin^2\\theta}{1 + 2r\\sin^2\\theta}",
      citations: ["leveque2002", "ferziger2020"]
    },
    {
      id: "dd-parabolic-diffusion",
      slideId: "parabolic-diffusion",
      title: "Second-Order Accuracy & High-r Ringing Caveat in Crank-Nicolson",
      category: "systems",
      markdown:
        "Crank-Nicolson achieves second-order accuracy $O(\\Delta t^2 + \\Delta x^2)$ and unconditional $L^2$ stability for all $r > 0$ [@leveque2002]. One subtle systems nuance: as $r \\to \\infty$, the amplification factor for the sharpest sawtooth mode approaches $-1$ rather than `0`, so very huge time steps on discontinuous jumps can show small alternating sign flips (which fully implicit Backward Euler or Rannacher startup damping avoids) [@ferziger2020].",
      formula:
        "\\left(I - \\frac{r}{2}L_h\\right)u^{n+1} = \\left(I + \\frac{r}{2}L_h\\right)u^{n}, \\qquad \\lim_{r\\to\\infty} G_{\\mathrm{CN}}(\\pi/2) = -1",
      citations: ["leveque2002", "ferziger2020"]
    },
    {
      id: "dd-bridge-4a-wave-cfl",
      slideId: "bridge-4a-wave-cfl",
      title: "Courant-Friedrichs-Lewy Domain of Dependence Theorem",
      category: "theory",
      markdown:
        "For the hyperbolic wave equation, the exact solution at $(x_i, t + \\Delta t)$ depends on initial data inside the physical **domain of dependence** $[x_i - c\\,\\Delta t,\\, x_i + c\\,\\Delta t]$ [@leveque2002]. An explicit 3-point Verlet stencil reads only $[x_i - \\Delta x,\\, x_i + \\Delta x]$. The CFL theorem proves that convergence is impossible unless the numerical stencil encloses the physical cone ($c\\,\\Delta t \\le \\Delta x$), and von Neumann analysis confirms exact unit-modulus eigenvalues only for $\\mathrm{CFL} \\le 1$ [@hairer2006].",
      formula:
        "u_i^{n+1} = 2u_i^n - u_i^{n-1} + \\mathrm{CFL}^2\\,(u_{i+1}^n - 2u_i^n + u_{i-1}^n), \\qquad \\mathrm{CFL} = \\frac{c\\,\\Delta t}{\\Delta x} \\le 1",
      citations: ["leveque2002", "hairer2006"]
    },
    {
      id: "dd-hyperbolic-cfl",
      slideId: "hyperbolic-cfl",
      title: "Dispersion Error, CFL Limits & Neural Operator Receptive Fields",
      category: "systems",
      markdown:
        "Below $\\mathrm{CFL} = 1$, finite-difference wave stencils still exhibit **numerical dispersion** (short wavelengths travel slightly slower than long ones unless $\\mathrm{CFL} = 1$ exactly) [@leveque2002]. Deep learning PDE surrogates inherit the exact same causality law: local graph networks or CNNs must stack enough message-passing layers so their spatial receptive field covers $c\\,\\Delta t$, whereas global spectral layers like FNO [@li2021fno] and Fourier features [@tancik2020fourier] span the entire domain in one layer.",
      formula:
        "\\sin\\!\\left(\\frac{\\omega\\,\\Delta t}{2}\\right) = \\mathrm{CFL}\\,\\sin\\!\\left(\\frac{k\\,\\Delta x}{2}\\right) \\;\\implies\\; \\text{complex } \\omega \\text{ when } \\mathrm{CFL} > 1",
      citations: ["leveque2002", "li2021fno", "tancik2020fourier"]
    }
  ],
  initSim(params) {
    const sim: Lab04Sim = {
      x0: 0.42,
      impulseAmp: 0.9,
      uRight: 0.0,
      mgIter: clamp(Math.round(Number(params.mgIter ?? 8)), 1, 25),
      timeStepCount: clamp(Math.round(Number(params.timeStepCount ?? 48)), 0, 180),
      lastParamIter: clamp(Math.round(Number(params.mgIter ?? 8)), 1, 25),
      lastParamTimeSteps: clamp(Math.round(Number(params.timeStepCount ?? 48)), 0, 180),
      activeSinglePde: false,
      res: null as unknown as PdeSolverResult,
      lastKey: ""
    };
    ensureResult(sim, params);
    return sim;
  },
  resetSim(sim, params) {
    sim.x0 = 0.42;
    sim.impulseAmp = 0.9;
    sim.uRight = 0.0;
    sim.mgIter = clamp(Math.round(Number(params.mgIter ?? 8)), 1, 25);
    sim.timeStepCount = clamp(Math.round(Number(params.timeStepCount ?? 48)), 0, 180);
    sim.lastParamIter = sim.mgIter;
    sim.lastParamTimeSteps = sim.timeStepCount;
    sim.lastKey = "";
    ensureResult(sim, params);
  },
  stepSim(sim, dt, params) {
    syncFromParams(sim, params);
    const arch = getArchetype(params);
    if (arch === "parabolic" || arch === "hyperbolic") {
      const next = sim.timeStepCount + Math.max(1, Math.round(dt * 28));
      sim.timeStepCount = next > 180 ? 0 : next;
      sim.lastParamTimeSteps = clamp(Math.round(Number(params.timeStepCount ?? 48)), 0, 180);
    }
    ensureResult(sim, params);
  },
  getHud(sim, params) {
    const res = ensureResult(sim, params);
    const arch = getArchetype(params);
    if (arch === "elliptic") {
      const speedup =
        res.jacobiResidualInf / Math.max(1e-12, res.mgResidualInf);
      return [
        {
          label: "Exact ||r||∞",
          value: res.exactResidualInf.toExponential(1),
          tone: "green"
        },
        {
          label: "MG ||r||∞",
          value: res.mgResidualInf.toExponential(1),
          tone: res.mgResidualInf < 1e-4 ? "green" : "blue"
        },
        {
          label: "Jacobi ||r||∞",
          value: res.jacobiResidualInf.toExponential(1),
          tone: "orange"
        },
        {
          label: "MG Gain",
          value: speedup > 999 ? `${speedup.toExponential(1)}×` : `${speedup.toFixed(1)}×`,
          tone: "purple"
        },
        {
          label: "Jac k=1 Err",
          value: res.errorSpectrumJacobi[0].toFixed(3),
          tone: "amber"
        }
      ];
    }
    if (arch === "parabolic") {
      return [
        {
          label: "Diffusion r",
          value: res.diffusionNumber.toFixed(2),
          tone: res.diffusionNumber > 0.5 ? "blue" : "green"
        },
        {
          label: "Scheme",
          value: "Crank-Nicolson",
          tone: "blue"
        },
        {
          label: "L² Energy",
          value: res.heatEnergy.toFixed(4),
          tone: "green"
        },
        {
          label: "Time t",
          value: (sim.timeStepCount * Number(params.dt ?? 0.012)).toFixed(2),
          unit: "s",
          tone: "ink"
        }
      ];
    }
    return [
      {
        label: "CFL (cΔt/Δx)",
        value: res.cflNumber.toFixed(2),
        tone: res.cflNumber <= 1.0 ? "green" : "red"
      },
      {
        label: "Stability",
        value: res.cflNumber <= 1.0 ? "Bounded" : "CFL Blowup",
        tone: res.cflNumber <= 1.0 ? "green" : "red"
      },
      {
        label: "Wave Energy",
        value: res.waveEnergy.toFixed(3),
        tone: "purple"
      },
      {
        label: "Time t",
        value: (sim.timeStepCount * Number(params.dt ?? 0.012)).toFixed(2),
        unit: "s",
        tone: "ink"
      }
    ];
  },
  getHandles: buildHandles,
  onDrag(handleId, ctx: PointerCtx, sim) {
    const arch = getArchetype(ctx.params);
    const show2D = arch === "elliptic" && Boolean(ctx.params.show2DSlice);
    const legendRows = !sim.activeSinglePde && arch === "elliptic" && ctx.safe.w < 460 ? 2 : 1;
    const layout = computeLayout(ctx.safe, show2D, sim.activeSinglePde, legendRows);
    const { plot1D, botRightPlot } = layout;

    if (handleId === "source") {
      sim.x0 = clamp((ctx.x - plot1D.x) / plot1D.w, 0.12, 0.88);
      const tY = 1 - (ctx.y - plot1D.y) / plot1D.h;
      const val = plot1D.yMin + tY * (plot1D.yMax - plot1D.yMin);
      sim.impulseAmp = clamp(val, -0.95, 1.45);
    } else if (handleId === "bcRight") {
      const tY = 1 - (ctx.y - plot1D.y) / plot1D.h;
      const val = plot1D.yMin + tY * (plot1D.yMax - plot1D.yMin);
      sim.uRight = clamp(val, -1.0, 1.2);
    } else if (handleId === "scrub") {
      const t = clamp((ctx.x - botRightPlot.x) / botRightPlot.w, 0, 1);
      if (arch === "elliptic") {
        sim.mgIter = clamp(Math.round(1 + t * 24), 1, 25);
        sim.lastParamIter = clamp(Math.round(Number(ctx.params.mgIter ?? 8)), 1, 25);
      } else {
        sim.timeStepCount = clamp(Math.round(t * 180), 0, 180);
        sim.lastParamTimeSteps = clamp(Math.round(Number(ctx.params.timeStepCount ?? 48)), 0, 180);
      }
    }
    ensureResult(sim, ctx.params);
  },
  draw(ctx, safe, state) {
    const res = ensureResult(state.sim, state.params);
    const arch = getArchetype(state.params);
    const show2D = arch === "elliptic" && Boolean(state.params.show2DSlice);
    const showFft = hasLayer(state, "fft");
    const showResidual = hasLayer(state, "residual");
    const singlePde = !showFft && !showResidual;
    state.sim.activeSinglePde = singlePde;
    const legendRows = !singlePde && arch === "elliptic" && safe.w < 460 ? 2 : 1;
    const layout = computeLayout(safe, show2D, singlePde, legendRows);

    const isIntroSetup = state.canvasStage === "intro-setup";
    const titleMap: Record<PdeArchetype, string> = {
      elliptic: isIntroSetup
        ? "1D Physical Domain x ∈ [0, 1]: Taut String Pinned at Both Ends"
        : singlePde
          ? "Elliptic Poisson (−∇²u = f): Green's Tent G(x, x₀) Under Point Push"
          : layout.topFrame.w < 460
            ? "Elliptic Poisson: Exact vs Jacobi vs 2-Grid MG"
            : "64-Interval Elliptic Poisson (−∇²u = f): Exact Green's vs Jacobi vs 2-Grid V-Cycle",
      parabolic:
        layout.topFrame.w < 460
          ? "Parabolic Heat: Implicit Crank-Nicolson"
          : "64-Interval Parabolic Heat (u_t = ν u_xx): Implicit Crank-Nicolson Diffusion",
      hyperbolic:
        layout.topFrame.w < 460
          ? "Hyperbolic Wave: Verlet & CFL Cone"
          : "64-Interval Hyperbolic Wave (u_tt = c² u_xx): Velocity-Verlet & CFL Cone"
    };
    const subMap: Record<PdeArchetype, string> = {
      elliptic: isIntroSetup
        ? "u(0)=0 · u(1)=0 · f(x)=0"
        : singlePde
          ? `x₀=${state.sim.x0.toFixed(2)} · Exact ||r||=${res.exactResidualInf.toExponential(1)}`
          : `iter=${state.sim.mgIter} · MG ||r||=${res.mgResidualInf.toExponential(1)}`,
      parabolic: `r=${res.diffusionNumber.toFixed(2)} · steps=${state.sim.timeStepCount}`,
      hyperbolic: `CFL=${res.cflNumber.toFixed(2)} · steps=${state.sim.timeStepCount}`
    };

    drawPanelFrame(
      ctx,
      layout.topFrame.x,
      layout.topFrame.y,
      layout.topFrame.w,
      layout.topFrame.h,
      titleMap[arch],
      subMap[arch],
      arch === "elliptic" ? PALETTE.green : arch === "parabolic" ? PALETTE.blue : PALETTE.purple
    );

    const { plot1D } = layout;
    const outerPlotY = plot1D.legendY - 2;
    const outerPlotH = plot1D.y + plot1D.h - outerPlotY;
    drawRoundedBox(ctx, plot1D.x, outerPlotY, plot1D.w, outerPlotH, 8, {
      fill: "#f8fafc",
      stroke: PALETTE.line
    });

    // Zero baseline & y-axis ticks
    ctx.save();
    const zeroY = map1DY(plot1D, 0);
    ctx.strokeStyle = PALETTE.line;
    ctx.lineWidth = 1;
    ctx.setLineDash([4, 3]);
    ctx.beginPath();
    ctx.moveTo(plot1D.x, zeroY);
    ctx.lineTo(plot1D.x + plot1D.w, zeroY);
    ctx.stroke();
    ctx.setLineDash([]);

    ctx.font = '500 9px ui-monospace, SFMono-Regular, Menlo, monospace';
    ctx.fillStyle = PALETTE.mute;
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    for (const tick of [-1, 0, 1]) {
      const ty = map1DY(plot1D, tick);
      ctx.fillText(tick.toFixed(0), plot1D.x - 5, ty);
    }
    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    for (const xt of [0, 0.25, 0.5, 0.75, 1.0]) {
      ctx.fillText(xt.toFixed(2), map1DX(plot1D, xt), plot1D.y + plot1D.h + 3);
    }

    // Clip inside plot1D curve region (below reserved legend band)
    ctx.beginPath();
    ctx.rect(plot1D.x, plot1D.y, plot1D.w, plot1D.h);
    ctx.clip();

    const drawCurve = (
      ys: number[],
      color: string,
      width: number,
      dash?: number[]
    ) => {
      ctx.save();
      ctx.strokeStyle = color;
      ctx.lineWidth = width;
      if (dash) ctx.setLineDash(dash);
      ctx.beginPath();
      for (let i = 0; i < ys.length; i++) {
        const px = map1DX(plot1D, res.x[i]);
        const py = map1DY(plot1D, ys[i]);
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }
      ctx.stroke();
      ctx.restore();
    };

    if (isIntroSetup) {
      // Slide 1: clean flat pinned 1-meter string at u = 0 with rigid pegs at x = 0, 1
      ctx.save();
      ctx.strokeStyle = PALETTE.green;
      ctx.lineWidth = 2.8;
      ctx.beginPath();
      ctx.moveTo(map1DX(plot1D, 0), zeroY);
      ctx.lineTo(map1DX(plot1D, 1), zeroY);
      ctx.stroke();
      for (const pegX of [map1DX(plot1D, 0), map1DX(plot1D, 1)]) {
        ctx.beginPath();
        ctx.arc(pegX, zeroY, 4.5, 0, Math.PI * 2);
        ctx.fillStyle = PALETTE.ink;
        ctx.fill();
      }
      ctx.restore();
    } else if (arch === "elliptic") {
      const uL = Number(state.params.uLeft ?? 0.0);
      const uR = state.sim.uRight;
      if (singlePde) {
        // Pure localized Dirac push f(x) + exact analytical razor-straight Green's tent G(x, x0)
        const sigmaD = 0.035;
        const amp = state.sim.impulseAmp;
        const x0 = clamp(state.sim.x0, 0.1, 0.9);
        ctx.fillStyle = "rgba(235, 104, 52, 0.16)";
        ctx.beginPath();
        ctx.moveTo(map1DX(plot1D, 0), zeroY);
        for (let i = 0; i < res.x.length; i++) {
          const xi = res.x[i];
          const d = xi - x0;
          const pureDirac =
            (amp * 6.0) / (Math.sqrt(2 * Math.PI) * sigmaD) *
            Math.exp((-0.5 * d * d) / (sigmaD * sigmaD));
          const fNorm = clamp(pureDirac * 0.012, -0.55, 0.55);
          ctx.lineTo(map1DX(plot1D, xi), map1DY(plot1D, fNorm));
        }
        ctx.lineTo(map1DX(plot1D, 1), zeroY);
        ctx.closePath();
        ctx.fill();

        const pureTent = res.x.map(
          (xi) =>
            uL * (1 - xi) +
            uR * xi +
            amp * 6.0 * Math.min(xi, x0) * (1 - Math.max(xi, x0))
        );
        drawCurve(pureTent, PALETTE.green, 2.8);
      } else {
        // Step 2 / Sandbox: full multi-frequency rhs (Dirac + sin(7πx)) so both low-k and high-k error appear
        ctx.fillStyle = "rgba(235, 104, 52, 0.14)";
        ctx.beginPath();
        ctx.moveTo(map1DX(plot1D, 0), zeroY);
        for (let i = 0; i < res.rhs.length; i++) {
          const xi = (i + 1) / 64;
          const fNorm = clamp(res.rhs[i] * 0.012, -0.55, 0.55);
          ctx.lineTo(map1DX(plot1D, xi), map1DY(plot1D, fNorm));
        }
        ctx.lineTo(map1DX(plot1D, 1), zeroY);
        ctx.closePath();
        ctx.fill();

        drawCurve(res.uExact, PALETTE.ink, 2.0, [5, 4]);
        drawCurve(res.uJacobi, PALETTE.orange, 2.3);
        drawCurve(res.uMultigrid, PALETTE.green, 2.6);
      }
    } else if (arch === "parabolic") {
      drawCurve(res.uSecondary, PALETTE.mute, 1.8, [4, 4]);
      drawCurve(res.uCurrent, PALETTE.blue, 2.7);
    } else {
      // Hyperbolic wave + velocity arrows
      drawCurve(res.uCurrent, res.cflNumber <= 1 ? PALETTE.purple : PALETTE.red, 2.7);
      for (let i = 4; i < res.x.length - 4; i += 6) {
        const px = map1DX(plot1D, res.x[i]);
        const py = map1DY(plot1D, res.uCurrent[i]);
        const v = clamp(res.uSecondary[i] * 6, -24, 24);
        if (Math.abs(v) > 2.2) {
          drawArrow(ctx, px, py, px, py - v, {
            color: PALETTE.blue,
            lineWidth: 1.3,
            headLen: 4.5,
            alpha: 0.75
          });
        }
      }
    }
    ctx.restore();

    // Reserved-band legend pills at top of plot1D (never collide with curves)
    const legendPills: { text: string; color?: string; border?: string }[] = [];
    if (isIntroSetup) {
      legendPills.push({
        text: "── Pinned String u(x) = 0",
        color: PALETTE.green,
        border: PALETTE.green + "66"
      });
    } else if (arch === "elliptic") {
      if (singlePde) {
        legendPills.push({
          text: plot1D.w < 240 ? "── Green's Tent" : "── Exact Green's Tent G(x, x₀)",
          color: PALETTE.green,
          border: PALETTE.green + "66"
        });
      } else {
        legendPills.push(
          { text: "── Exact", color: PALETTE.ink },
          { text: "── Jacobi", color: PALETTE.orange, border: PALETTE.orange + "66" },
          { text: "── 2-Grid MG", color: PALETTE.green, border: PALETTE.green + "66" }
        );
      }
    } else if (arch === "parabolic") {
      legendPills.push(
        { text: "── Initial u₀", color: PALETTE.sub },
        {
          text: plot1D.w < 260 ? "── CN u(t)" : "── Crank-Nicolson u(t)",
          color: PALETTE.blue,
          border: PALETTE.blue + "66"
        }
      );
    } else {
      legendPills.push({
        text: res.cflNumber <= 1 ? "── Verlet Wave u(t)" : "⚠ CFL > 1 Instability",
        color: res.cflNumber <= 1 ? PALETTE.purple : PALETTE.red,
        border: (res.cflNumber <= 1 ? PALETTE.purple : PALETTE.red) + "66"
      });
    }
    drawPillRow(ctx, legendPills, plot1D.x + 4, plot1D.legendY, Math.max(60, plot1D.w - 8), {
      align: "right",
      rowH: 18,
      font: '600 9px ui-monospace, SFMono-Regular, Menlo, monospace'
    });

    // Optional 2D Poisson slice (always renders when show2D is active, including mobile)
    if (layout.slice2D) {
      const s2 = layout.slice2D;
      const { nx, ny, values, maxAbs } = res.slice2D;
      drawRoundedBox(ctx, s2.x, s2.y, s2.w, s2.h, 6, {
        fill: "#ffffff",
        stroke: PALETTE.line
      });
      const cw = s2.w / (nx - 1);
      const ch = s2.h / (ny - 1);
      ctx.save();
      ctx.beginPath();
      ctx.rect(s2.x, s2.y, s2.w, s2.h);
      ctx.clip();
      for (let j = 0; j < ny - 1; j++) {
        for (let i = 0; i < nx - 1; i++) {
          const v = values[j * nx + i];
          ctx.fillStyle = divergingColor(clamp(v / maxAbs, -1, 1), 0.92);
          ctx.fillRect(
            s2.x + i * cw,
            s2.y + (ny - 2 - j) * ch,
            cw + 0.8,
            ch + 0.8
          );
        }
      }
      // Impulse marker at (x0, 0.5)
      const mx = s2.x + state.sim.x0 * s2.w;
      const my = s2.y + 0.5 * s2.h;
      ctx.strokeStyle = PALETTE.ink;
      ctx.lineWidth = 1.4;
      ctx.beginPath();
      ctx.arc(mx, my, 4.2, 0, Math.PI * 2);
      ctx.stroke();
      ctx.restore();
      drawPillLabel(
        ctx,
        s2.w < 116 ? "2D Slice" : "2D Poisson Slice",
        s2.x + s2.w * 0.5,
        s2.y + 10,
        {
          color: PALETTE.ink,
          font: '600 9px ui-monospace, SFMono-Regular, Menlo, monospace',
          maxWidth: Math.max(48, s2.w - 4),
          bounds: { x: s2.x, y: s2.y, w: s2.w, h: s2.h }
        }
      );
    }

    // Bottom-Left Panel: FFT Wavenumber Spectrum (k = 1..16)
    if (showFft) {
      drawPanelFrame(
        ctx,
        layout.botLeftFrame.x,
        layout.botLeftFrame.y,
        layout.botLeftFrame.w,
        layout.botLeftFrame.h,
        arch === "elliptic"
          ? "FFT / DST Error Spectrum (k = 1..16)"
          : "Modal Spectrum |û_k| (k = 1..16)",
        arch === "elliptic" ? "k=1..2 stall" : "High-k vs wave",
        PALETTE.orange
      );
      const blp = layout.botLeftPlot;
      drawRoundedBox(ctx, blp.x, blp.y, blp.w, blp.h, 6, {
        fill: "#f8fafc",
        stroke: PALETTE.line
      });

      const nBars = 16;
      const groupW = blp.w / nBars;
      const barW = Math.max(2.5, groupW * 0.34);

      if (arch === "elliptic") {
        // Log-scaled error magnitude from 10^-6 to 10^0
        const logBot = -6;
        const logTop = 0.0;
        const mapBarH = (v: number) => {
          const lv = Math.log10(Math.max(1e-6, v));
          const frac = clamp((lv - logBot) / (logTop - logBot), 0.02, 1);
          return frac * (blp.h - 6);
        };
        ctx.save();
        ctx.beginPath();
        ctx.rect(blp.x, blp.y, blp.w, blp.h);
        ctx.clip();
        for (let k = 0; k < nBars; k++) {
          const gx = blp.x + k * groupW + groupW * 0.14;
          const hJac = mapBarH(res.errorSpectrumJacobi[k]);
          const hMg = mapBarH(res.errorSpectrumMg[k]);
          ctx.fillStyle = PALETTE.orange;
          ctx.fillRect(gx, blp.y + blp.h - hJac, barW, hJac);
          ctx.fillStyle = PALETTE.green;
          ctx.fillRect(gx + barW + 1.2, blp.y + blp.h - hMg, barW, hMg);
        }
        ctx.restore();
        ctx.font = '500 8px ui-monospace, SFMono-Regular, Menlo, monospace';
        ctx.fillStyle = PALETTE.mute;
        ctx.textAlign = "right";
        ctx.fillText("10⁰", blp.x - 3, blp.y + 8);
        ctx.fillText("10⁻⁶", blp.x - 3, blp.y + blp.h - 2);
      } else {
        // Physical solution modal amplitudes
        const modes = res.uCurrent.slice(1, -1);
        const specCurr = discreteModesHelper(modes, 16);
        const initArr =
          arch === "hyperbolic"
            ? solvePdeArchetype({ ...toSolverParams(state.sim, state.params), timeStepCount: 0 }).uCurrent.slice(1, -1)
            : res.uSecondary.slice(1, -1);
        const specInit = discreteModesHelper(initArr, 16);
        const maxM = 0.85;
        ctx.save();
        ctx.beginPath();
        ctx.rect(blp.x, blp.y, blp.w, blp.h);
        ctx.clip();
        for (let k = 0; k < nBars; k++) {
          const gx = blp.x + k * groupW + groupW * 0.14;
          const h0 = clamp((specInit[k] / maxM) * (blp.h - 6), 2, blp.h - 6);
          const h1 = clamp((specCurr[k] / maxM) * (blp.h - 6), 2, blp.h - 6);
          ctx.fillStyle = "rgba(148, 163, 184, 0.45)";
          ctx.fillRect(gx, blp.y + blp.h - h0, barW, h0);
          const overflow = arch === "hyperbolic" && res.cflNumber > 1 && specCurr[k] > maxM;
          ctx.fillStyle = overflow ? PALETTE.red : arch === "parabolic" ? PALETTE.blue : PALETTE.purple;
          ctx.fillRect(gx + barW + 1.2, blp.y + blp.h - h1, barW, h1);
        }
        ctx.restore();
        ctx.font = '500 8px ui-monospace, SFMono-Regular, Menlo, monospace';
        ctx.fillStyle = PALETTE.mute;
        ctx.textAlign = "right";
        ctx.textBaseline = "middle";
        const mTicks = blp.h >= 44 ? [0, 0.4, 0.8] : [0, 0.8];
        for (const mt of mTicks) {
          const ty = clamp(blp.y + blp.h - (mt / maxM) * (blp.h - 6), blp.y + 6, blp.y + blp.h - 3);
          ctx.fillText(mt === 0 ? "0" : mt.toFixed(1), blp.x - 3, ty);
        }
      }
      ctx.font = '500 8px ui-monospace, SFMono-Regular, Menlo, monospace';
      ctx.fillStyle = PALETTE.mute;
      ctx.textAlign = "center";
      ctx.textBaseline = "top";
      for (const kTick of [1, 4, 8, 12, 16]) {
        const tx = blp.x + (kTick - 0.5) * groupW;
        ctx.fillText(`k=${kTick}`, tx, blp.y + blp.h + 3);
      }
    }

    // Bottom-Right Panel: Residual Convergence or Energy History
    if (showResidual) {
      drawPanelFrame(
        ctx,
        layout.botRightFrame.x,
        layout.botRightFrame.y,
        layout.botRightFrame.w,
        layout.botRightFrame.h,
        arch === "elliptic"
          ? "Residual Convergence (log₁₀ ||r||∞)"
          : arch === "parabolic"
          ? "Thermal L² Energy Decay E(t)"
          : "Wave Hamiltonian Energy E(t)",
        arch === "elliptic" ? "Scrub k" : "Scrub step",
        PALETTE.blue
      );
      const brp = layout.botRightPlot;
      drawRoundedBox(ctx, brp.x, brp.y, brp.w, brp.h, 6, {
        fill: "#f8fafc",
        stroke: PALETTE.line
      });

      if (arch === "elliptic") {
        const jacLogs = res.jacobiResidualHistory.map((r) => Math.log10(Math.max(1e-11, r)));
        const mgLogs = res.mgResidualHistory.map((r) => Math.log10(Math.max(1e-11, r)));
        const lMax = 3.0;
        const lMin = -10.0;
        const drawLogCurve = (logs: number[], col: string) => {
          ctx.save();
          ctx.beginPath();
          ctx.rect(brp.x, brp.y, brp.w, brp.h);
          ctx.clip();
          ctx.strokeStyle = col;
          ctx.lineWidth = 2.2;
          ctx.beginPath();
          logs.forEach((lv, idx) => {
            const px = brp.x + (idx / 25) * brp.w;
            const t = (lv - lMin) / (lMax - lMin);
            const py = brp.y + (1 - t) * brp.h;
            if (idx === 0) ctx.moveTo(px, py);
            else ctx.lineTo(px, py);
          });
          ctx.stroke();
          ctx.restore();
        };
        drawLogCurve(jacLogs, PALETTE.orange);
        drawLogCurve(mgLogs, PALETTE.green);
        ctx.font = '500 8px ui-monospace, SFMono-Regular, Menlo, monospace';
        ctx.fillStyle = PALETTE.mute;
        ctx.textAlign = "right";
        ctx.fillText("10³", brp.x - 3, brp.y + 8);
        ctx.fillText("10⁻¹⁰", brp.x - 3, brp.y + brp.h - 2);
      } else {
        const eHist = res.energyHistory;
        const eMax = Math.max(0.05, (eHist[0] ?? 0.5) * 1.4);
        ctx.save();
        ctx.beginPath();
        ctx.rect(brp.x, brp.y, brp.w, brp.h);
        ctx.clip();
        ctx.strokeStyle = arch === "parabolic" ? PALETTE.blue : PALETTE.purple;
        ctx.lineWidth = 2.2;
        ctx.beginPath();
        eHist.forEach((ev, idx) => {
          const px = brp.x + (idx / 180) * brp.w;
          const t = ev / eMax;
          const py = brp.y + (1 - t) * brp.h;
          if (idx === 0) ctx.moveTo(px, py);
          else ctx.lineTo(px, py);
        });
        ctx.stroke();
        ctx.restore();
        ctx.font = '500 8px ui-monospace, SFMono-Regular, Menlo, monospace';
        ctx.fillStyle = PALETTE.mute;
        ctx.textAlign = "right";
        ctx.textBaseline = "middle";
        ctx.fillText(eMax.toFixed(1), brp.x - 3, brp.y + 6);
        ctx.fillText("0", brp.x - 3, brp.y + brp.h - 4);
      }

      // Scrubber vertical line
      const scrubT =
        arch === "elliptic"
          ? (state.sim.mgIter - 1) / 24
          : state.sim.timeStepCount / 180;
      const sx = brp.x + clamp(scrubT, 0, 1) * brp.w;
      ctx.save();
      ctx.strokeStyle = PALETTE.blue;
      ctx.lineWidth = 1.4;
      ctx.setLineDash([4, 3]);
      ctx.beginPath();
      ctx.moveTo(sx, brp.y);
      ctx.lineTo(sx, brp.y + brp.h);
      ctx.stroke();
      ctx.restore();
    }

    // Draw interactive handles with proper bounds so pills never collide with headers or axes
    const handles = buildHandles(safe, state);
    for (const h of handles) {
      const accent =
        h.id === "source"
          ? PALETTE.orange
          : h.id === "bcRight"
          ? PALETTE.green
          : PALETTE.blue;
      const hBounds =
        h.id === "scrub"
          ? layout.botRightPlot
          : {
              x: layout.plot1D.x,
              y: layout.plot1D.y,
              w: layout.plot1D.w,
              h: layout.plot1D.h
            };
      drawDragHandle(ctx, h, {
        accent,
        hovered: state.hoveredHandle === h.id,
        active: state.activeHandle === h.id,
        bounds: hBounds
      });
    }
  },
  Inspector: Lab04Inspector
};

function discreteModesHelper(arr: number[], maxK: number): number[] {
  const n = arr.length;
  const out = new Array<number>(maxK);
  const scale = 2 / (n + 1);
  for (let k = 1; k <= maxK; k++) {
    let sum = 0;
    for (let i = 0; i < n; i++) {
      sum += arr[i] * Math.sin((k * Math.PI * (i + 1)) / (n + 1));
    }
    out[k - 1] = Math.abs(scale * sum);
  }
  return out;
}
