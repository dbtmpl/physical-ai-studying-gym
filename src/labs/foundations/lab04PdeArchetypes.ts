import React from "react";
import {
  PALETTE,
  clamp,
  divergingColor,
  drawArrow,
  drawDragHandle,
  drawPanelFrame,
  drawPillLabel,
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
  plot1D: { x: number; y: number; w: number; h: number; yMin: number; yMax: number };
  slice2D: { x: number; y: number; w: number; h: number } | null;
  botLeftFrame: { x: number; y: number; w: number; h: number };
  botLeftPlot: { x: number; y: number; w: number; h: number };
  botRightFrame: { x: number; y: number; w: number; h: number };
  botRightPlot: { x: number; y: number; w: number; h: number };
}

function computeLayout(
  safe: SafeRect,
  show2D: boolean,
  singlePde = false
): Lab04Layout {
  const margin = 16;
  const gap = 10;
  const innerSafeW = Math.max(180, safe.w - margin * 2);
  const innerSafeH = Math.max(180, safe.h - margin * 2);
  const baseX = safe.x + margin;
  const baseY = safe.y + margin;

  const stackBot = !singlePde && (safe.w < 560 || safe.w < safe.h * 0.95);
  const topH = singlePde
    ? innerSafeH
    : stackBot
    ? Math.max(120, Math.round((innerSafeH - gap * 2) * 0.42))
    : Math.round((innerSafeH - gap) * 0.54);
  const botH = singlePde
    ? 0
    : stackBot
    ? Math.max(76, Math.round((innerSafeH - topH - gap * 2) * 0.5))
    : Math.max(120, innerSafeH - topH - gap);
  const topFrame = { x: baseX, y: baseY, w: innerSafeW, h: topH };
  const topInner = {
    x: topFrame.x + 12,
    y: topFrame.y + 36,
    w: Math.max(120, topFrame.w - 24),
    h: Math.max(72, topFrame.h - 48)
  };

  let plot1DW = topInner.w - 50;
  let slice2D: Lab04Layout["slice2D"] = null;
  if (show2D && topInner.w >= 500) {
    const sqSize = Math.min(topInner.h - 14, Math.round(topInner.w * 0.34));
    slice2D = {
      x: topInner.x + topInner.w - sqSize - 4,
      y: topInner.y + Math.max(4, (topInner.h - sqSize) * 0.5),
      w: sqSize,
      h: sqSize
    };
    plot1DW = Math.max(140, slice2D.x - (topInner.x + 42) - 18);
  }

  const plot1D = {
    x: topInner.x + 38,
    y: topInner.y + 12,
    w: Math.max(100, plot1DW),
    h: Math.max(52, topInner.h - 32),
    yMin: -1.4,
    yMax: 1.8
  };

  const botY = topFrame.y + topFrame.h + gap;
  const botLeftFrame = stackBot
    ? { x: baseX, y: botY, w: innerSafeW, h: botH }
    : { x: baseX, y: botY, w: Math.round((innerSafeW - gap) * 0.52), h: botH };
  const botRightFrame = stackBot
    ? { x: baseX, y: botY + botH + gap, w: innerSafeW, h: Math.max(76, innerSafeH - topH - botH - gap * 2) }
    : { x: baseX + botLeftFrame.w + gap, y: botY, w: innerSafeW - gap - botLeftFrame.w, h: botH };

  const botLeftPlot = {
    x: botLeftFrame.x + 42,
    y: botLeftFrame.y + 40,
    w: Math.max(80, botLeftFrame.w - 54),
    h: Math.max(36, botLeftFrame.h - 58)
  };
  const botRightPlot = {
    x: botRightFrame.x + 42,
    y: botRightFrame.y + 40,
    w: Math.max(80, botRightFrame.w - 54),
    h: Math.max(36, botRightFrame.h - 58)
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
  const t = (clamp(yVal, p.yMin, p.yMax) - p.yMin) / (p.yMax - p.yMin);
  return p.y + (1 - t) * p.h;
}

function buildHandles(safe: SafeRect, state: LabRenderState<Lab04Sim>): DragHandle[] {
  const arch = getArchetype(state.params);
  const show2D = arch === "elliptic" && Boolean(state.params.show2DSlice);
  const singlePde = !hasLayer(state, "fft") && !hasLayer(state, "residual");
  state.sim.activeSinglePde = singlePde;
  const layout = computeLayout(safe, show2D, singlePde);
  const { plot1D, botRightPlot } = layout;

  const srcX = map1DX(plot1D, state.sim.x0);
  const srcY = map1DY(plot1D, clamp(state.sim.impulseAmp, -1.1, 1.55));
  const bcX = map1DX(plot1D, 1.0);
  const bcY = map1DY(plot1D, clamp(state.sim.uRight, -1.1, 1.3));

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
      id: "intro-1-setup",
      kicker: "PDE Fundamentals",
      title: "Setting the Stage: A 1-Meter String Pinned at Both Ends",
      body: "Look at the graph below. The horizontal axis `x` runs from `0.00` to `1.00` meters: imagine a taut guitar string pinned to rigid pegs at `x = 0` and `x = 1`, or a metal rod whose two ends are held steady at `0 °C`. The vertical axis `u(x)` records the physical state at each spot (height of the string, or temperature of the rod). A **partial differential equation (PDE)** links how sharply `u(x)` bends in space to external pushes or change over time, dividing classical physics into three families: steady balance, spreading heat, and traveling waves.",
      callout: "Every curve in this lab lives on the same 1-meter domain `x ∈ [0, 1]` with both ends pinned at `u = 0`.",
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
      id: "intro-2-elliptic-greens",
      kicker: "Family 1: Elliptic Equilibrium",
      title: "Steady Balance, Poisson's Equation, and the Green's Tent",
      body: "Suppose you press upward with one fingertip at `x₀ = 0.42` (the shaded orange spike beneath the curve) and hold the string completely still. Tension pulls every tiny piece of string against its neighbors until upward and downward forces balance everywhere from `x = 0` to `x = 1`. That steady-balance law is **Poisson's equation** (`-u''(x) = f(x)`), an **elliptic PDE**. Because the whole string must stay in force balance simultaneously, pushing at one point tilts the entire curve all the way to both pegs at once. Mathematicians call the exact triangular shape produced by a single unit point push a **Green's function** `G(x, x₀)` (here, literally a **Green's Tent** peaking at `x₀`).",
      callout: "One point push shapes the whole string at once. Green's function `G(x, x₀)` is that exact tent response.",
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
      id: "intro-3-parabolic-heat",
      kicker: "Family 2: Parabolic Diffusion",
      title: "Heat Flow: Why Sharp Temperature Spikes Melt First",
      body: "Now switch the same 1-meter domain from a guitar string to a cold metal rod whose ends are dipped in ice water (`0 °C`). Imagine touching it briefly with several narrow hot tips, leaving the jagged dashed gray temperature profile `u₀` you see behind the blue curve. The **heat equation** (`∂u/∂t = ν ∂²u/∂x²`) is a **parabolic PDE**: where temperature peaks sharply, curvature is huge, so heat pours rapidly into cooler neighbors. **Thermal diffusivity `ν`** controls how fast heat spreads; over time, sharp spikes always flatten out first into a smooth blue arch `u(t)`.",
      callout: "Sharp temperature spikes have steep curvature, so heat diffusion smooths fine bumps long before broad hills.",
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
      hudIndices: [0, 3],
      autoPlay: true,
      camera: { scale: 1.12, nx: 0.50, ny: 0.44 }
    },
    {
      id: "intro-4-hyperbolic-waves",
      kicker: "Family 3: Hyperbolic Waves",
      title: "Wave Motion: Carrying Pulses at Finite Speed c",
      body: "Finally, pluck that pinned guitar string and let go (or clap inside a narrow air pipe). In the **wave equation** (`∂²u/∂t² = c² ∂²u/∂x²`), a **hyperbolic PDE**, curvature causes *acceleration* instead of pure smoothing. Inertia carries the string right past flat, so a single bump splits into pulses gliding left and right at finite **wave speed `c`** (blue vertical arrows show local upward or downward string velocity). When a pulse hits a pinned end at `x = 0` or `x = 1`, it reflects cleanly instead of smearing away, conserving total wave energy.",
      callout: "Unlike spreading heat, an ideal wave transports energy at finite speed `c` and reflects cleanly off walls.",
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
      hudIndices: [0, 1],
      autoPlay: true,
      camera: { scale: 1.08, nx: 0.50, ny: 0.42 }
    },
    {
      id: "intro-5-reading-solvers",
      kicker: "How to Read the Diagnostics",
      title: "Frequency Bars (Wavenumber k) and Solver Residual ||r||",
      body: "When a computer solves any PDE on a grid of 64 points, we need two diagnostic charts to see what goes right or wrong. On the top right, the **2D Poisson Slice** extends our 1-meter force balance to a square metal plate (or membrane) pushed at its center. Below, the bottom-left bar chart sorts curves and errors by **spatial wavenumber `k`**: `k = 1` is one broad arch spanning the whole meter, `k = 2` is an S-curve, and `k = 16` is a tight 16-tooth ripple. The bottom-right chart tracks **residual `||r||`** (how badly force balance is still violated) or total energy over time.",
      callout: "Left bars (`k = 1..16`) separate broad smooth shapes from fine ripples; the right chart tracks remaining error or energy.",
      presetPatch: {
        archetype: "elliptic",
        mgIter: 8,
        timeStepCount: 48,
        uLeft: -0.2,
        nu: 0.012,
        cSpeed: 0.9,
        dt: 0.012,
        show2DSlice: true
      },
      visibleLayers: ["pde", "fft", "residual"],
      canvasStage: "intro-diagnostics",
      focusHandles: [],
      hudIndices: [1, 2],
      autoPlay: false,
      camera: { scale: 1.02, nx: 0.50, ny: 0.50 }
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
      body: "Start with the first PDE family: steady balance on our 1-meter pinned string (`-u''(x) = f(x)`). The orange circle `x₀` marks the single fingertip push driving the system; the green curve is its exact **Green's tent** `G(x, x₀)`, which satisfies force balance at every grid point while staying pinned at `0` at both ends. Slide `x₀` across the meter and watch both straight segments pivot together instantaneously, because steady tension couples the whole string from `x = 0` to `x = 1`.",
      tryPrompt: "Drag x₀ left or right by at least 0.16 to shift the Green's tent apex.",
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
        prompt: "Drag the orange x₀ impulse handle at least 0.16 away from 0.42.",
        check: (sim) => Math.abs(sim.x0 - 0.42) >= 0.16,
        progressText: (sim) =>
          `x₀ = ${sim.x0.toFixed(2)} (|Δx₀| = ${Math.abs(sim.x0 - 0.42).toFixed(2)} / 0.16)`,
        insight:
          "Because elliptic PDEs have infinite signal speed, moving a single point source tilts the solution across both boundaries immediately."
      },
      takeaway:
        "Elliptic PDEs couple every point globally through a non-local Green's kernel.",
      whyExplanation:
        "Moving the single point push shifted both straight segments all the way to the two rigid pegs at once. In real physics, static tension (or electric potential in electrostatics) transmits influence across the entire domain simultaneously, which is why purely local guessing rules struggle to compute global equilibrium quickly.",
      camera: { scale: 1.12, nx: 0.50, ny: 0.46 },
      formalization: {
        label: "Formalize the 1D Green's Kernel",
        formula:
          "-\\nabla^2 u = \\delta(x - x_0) \\implies G(x, x_0) = \\min(x, x_0)\\big(1 - \\max(x, x_0)\\big)",
        note: "With Dirichlet boundary conditions, the 1D Poisson Green's function is a piecewise-linear tent peaking at $x_0$ [@ferziger2020].",
        citations: ["ferziger2020"]
      }
    },
    {
      id: "jacobi-vs-multigrid",
      title: "Why Local Smoothers Stall & Multigrid Wins",
      bridgePages: [
        {
          id: "bridge-jacobi-multigrid",
          kicker: "Concept Bridge",
          title: "Local Neighbor Averaging vs. Coarse-Grid Multigrid",
          body: "In Step 1, we saw the exact Green's tent solved by math. In 3D engineering (airflow pressure around a wing or electric fields in a microchip), computers cannot write down an exact formula, so they guess on a grid and refine iteratively. **Weighted Jacobi** is the simplest guess-refiner: each grid point replaces itself with a weighted average of its immediate left and right neighbors. That wipes out sharp zig-zags (`k = 16`) quickly because adjacent points disagree loudly, yet broad arches (`k = 1, 2`) look almost flat to a single neighbor step and stall! A **2-Grid Multigrid V-cycle** solves this tradeoff by sending the leftover smooth error onto a half-resolution grid, where a broad arch looks twice as bent and is removed in one cheap coarse solve.",
          callout: "Orange = local Jacobi averaging (simple, stalls on smooth arches). Green = 2-Grid Multigrid V-cycle (adds a coarse grid to kill smooth error fast).",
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
        }
      ],
      body: "Now compare those two solvers head-to-head on our 64-interval Poisson grid. The dashed tent is the real string's unique equilibrium, while the orange **Jacobi** and green **2-Grid Multigrid** curves are in-progress iterative computer guesses converging toward it. As you step **Solver Iterations k** upward, watch the bottom-left wavenumber bars (`k = 1..16`): orange fine ripples on the right drop immediately, yet tall orange bars on `k = 1, 2` linger stubbornly while green Multigrid crushes every bar together.",
      tryPrompt: "Raise Solver Iterations k ≥ 10 (or drag the scrub handle) and answer the concept check.",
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
        prompt: "Step Solver Iterations k ≥ 10 to watch 2-Grid MG crush low-k error while Jacobi stalls.",
        check: (sim, params) => {
          ensureResult(sim, params);
          return sim.mgIter >= 10;
        },
        progressText: (sim, params) => {
          const res = ensureResult(sim, params);
          return `k=${sim.mgIter} (target ≥ 10) · MG ||r||∞=${res.mgResidualInf.toExponential(1)}`;
        },
        insight:
          "On the bottom-left FFT spectrum, orange Jacobi bars stall on k=1..2 while green Multigrid drops uniformly across all modes."
      },
      microCheck: {
        question:
          "Why does a 2-grid V-cycle eliminate low-wavenumber (k = 1, 2) errors that stall weighted Jacobi?",
        options: [
          "Coarse-grid restriction doubles the effective wavenumber relative to grid spacing, letting an exact coarse solve remove smooth modes",
          "Jacobi diverges on high wavenumbers unless ω > 2",
          "Linear prolongation [1/2, 1, 1/2] sets all Dirichlet boundary values to zero",
          "It replaces the Poisson equation with the wave equation on the coarse grid"
        ],
        correctIndex: 0,
        hint: "A smooth wave spanning 64 fine cells spans only 32 coarse cells, so relative to the coarse grid spacing 2h, it looks twice as oscillatory.",
        explanation:
          "On a coarse grid of spacing 2h, smooth low-k errors appear twice as oscillatory, so solving the restricted residual equation annihilates the global modes that local stencil sweeps miss."
      },
      takeaway:
        "Multigrid pairs a local high-frequency smoother with a coarse-grid solve that eliminates smooth global error.",
      whyExplanation:
        "Advancing the iterations showed orange Jacobi wiping out fine ripples quickly while leaving broad low-frequency error stuck, whereas the 2-grid V-cycle eliminated all modes together. Pairing local smoothers with coarse-grid solves is what gives multigrid linear O(N) speed on elliptic PDEs.",
      camera: { scale: 1.0, nx: 0.50, ny: 0.50 },
      formalization: {
        label: "Formalize 2-Grid V-Cycle Operators",
        formula:
          "\\mathcal{I}_h^{2h} = \\frac{1}{4}\\begin{bmatrix}1 & 2 & 1\\end{bmatrix}, \\qquad \\mathcal{I}_{2h}^h = \\frac{1}{2}\\begin{bmatrix}1 & 2 & 1\\end{bmatrix}^\\top",
        note: "Weighted Jacobi ($\\omega = 2/3$) damps $k \\ge N/2$ modes locally while coarse-grid restriction solves the $k = 1, 2$ modes directly [@ferziger2020; @chorin1968].",
        citations: ["ferziger2020", "chorin1968"]
      }
    },
    {
      id: "parabolic-diffusion",
      title: "Parabolic Heat Diffusion & Spectral Damping",
      body: "Moving from steady equilibrium in Steps 1 and 2 to time-evolving physics, consider a **parabolic PDE**: heat conduction along our 1-meter rod starting from the jagged dashed gray profile `u₀`. Notice how fast the tall right-hand bars (`k = 8..16`) collapse compared to `k = 1`: diffusion damps each sine mode as `exp(-ν k² π² t)`, killing sharp spikes quadratically faster! Note that real heat in a rod only smooths out: the explosive wiggles when **Explicit FTCS** crosses **diffusion number `r = ν Δt / Δx² > 0.5`** are a **purely numerical time-stepping instability**, whereas implicit **Crank-Nicolson** stays smooth at any `r`.",
      tryPrompt: "Raise Diffusivity ν ≥ 0.016 to push Diffusion r > 0.75 while Crank-Nicolson stays smooth.",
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
        prompt: "Raise Diffusivity ν ≥ 0.016 (Diffusion r > 0.75) to test unconditional Crank-Nicolson stability.",
        check: (sim, params) => ensureResult(sim, params).diffusionNumber > 0.75,
        progressText: (sim, params) => {
          const res = ensureResult(sim, params);
          return `r = ${res.diffusionNumber.toFixed(2)} (target > 0.75) · L² Energy=${res.heatEnergy.toFixed(4)}`;
        },
        insight:
          "Explicit FTCS blows up above r = 0.5, whereas implicit Crank-Nicolson damps high-k Fourier modes smoothly for any r > 0."
      },
      takeaway:
        "Parabolic diffusion exponentially damps high-k modes first, and implicit Crank-Nicolson stays stable past r = 0.5.",
      whyExplanation:
        "Pushing diffusivity past the explicit stability limit `r = 0.5` left Crank-Nicolson completely smooth while the high-frequency bars disappeared first. In physics, diffusion acts as a natural low-pass filter, which is also why running heat flow backward in time blows up tiny measurement noise.",
      camera: { scale: 1.06, nx: 0.50, ny: 0.44 },
      formalization: {
        label: "Formalize Modal Heat Decay",
        formula:
          "u_t = \\nu u_{xx} \\implies \\hat{u}_k(t) = \\hat{u}_k(0)\\,e^{-\\nu (k\\pi)^2 t}",
        note: "High wavenumbers decay quadratically faster ($k^2$), and Crank-Nicolson averages steps $n$ and $n+1$ for unconditional stability [@leveque2002].",
        citations: ["leveque2002"]
      }
    },
    {
      id: "hyperbolic-cfl",
      title: "Hyperbolic Waves & the CFL Cone",
      body: "Unlike Step 3's heat diffusion that erases spikes forever, our third family, the **hyperbolic wave equation** (`u_tt = c² u_xx`), preserves energy and carries pulses at finite **wave speed `c`**. The **CFL (Courant-Friedrichs-Lewy) number `c Δt / Δx`** measures how many grid cells of width `Δx` the real wave crosses during one clock tick `Δt`. Each explicit **Verlet** update only checks immediate neighbors one cell away: when `CFL > 1.0`, wild checkerboard blowup erupts as a **purely numerical instability** (a real plucked string always conserves energy!).",
      tryPrompt: "Push Wave Speed c past 1.30 until CFL > 1.0 and watch high-k instability erupt.",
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
        prompt: "Raise Wave Speed c until CFL > 1.0 to cross the Courant stability boundary.",
        check: (sim, params) => ensureResult(sim, params).cflNumber > 1.0,
        progressText: (sim, params) => {
          const res = ensureResult(sim, params);
          return `CFL = ${res.cflNumber.toFixed(2)} (${res.cflNumber > 1.0 ? "BLOWUP ✓" : "target > 1.00"})`;
        },
        insight:
          "When cΔt > Δx, physical waves outrun the 3-point spatial stencil, amplifying checkerboard modes exponentially."
      },
      takeaway:
        "Explicit hyperbolic solvers require CFL = cΔt/Δx ≤ 1 so the numerical stencil encloses the physical cone of dependence.",
      whyExplanation:
        "Once wave speed pushed CFL past 1.0, energy exploded and jagged checkerboard oscillations overtook the domain because information traveled farther in one step than the 3-point grid stencil could inspect. Every explicit wave or airflow simulator must shrink `Δt` whenever grid spacing `Δx` shrinks or speed `c` rises.",
      camera: { scale: 1.0, nx: 0.50, ny: 0.50 },
      formalization: {
        label: "Formalize the CFL Stability Condition",
        formula:
          "u_{tt} = c^2 u_{xx}, \\qquad \\mathrm{CFL} = \\frac{c\\,\\Delta t}{\\Delta x} \\le 1",
        note: "Respecting the physical domain of dependence [@leveque2002] mirrors why Fourier Neural Operators [@li2021fno] and Fourier features [@tancik2020fourier] model multi-scale waves.",
        citations: ["leveque2002", "li2021fno", "tancik2020fourier"]
      }
    }
  ],
  masteryQuiz: [
    {
      id: "quiz-04-greens-meaning",
      title: "Interpreting Green's Function",
      question:
        "On a taut 1-meter string pinned at `x = 0` and `x = 1`, what does the **Green's tent `G(x, x₀)`** physically represent?",
      options: [
        "The decaying temperature spike left after a soldering iron cools down",
        "The exact steady displacement of the whole string under a single unit point push at `x₀`",
        "The speed at which a pluck travels toward the nearest fixed peg",
        "The numerical round-off error left behind by weighted Jacobi smoothing"
      ],
      correctIndex: 1,
      hint: "Look at the shaded orange force spike underneath the peak `x₀` and the two straight segments reaching both pinned pegs.",
      explanation:
        "Green's function `G(x, x₀)` is the exact steady-state impulse response of a linear elliptic PDE to a single localized push `δ(x - x₀)`. Any distributed load across the string is simply a weighted sum of these tents.",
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
      title: "Why Elliptic PDEs Couple Globally",
      question:
        "Why does dragging the single push `x₀` on the Poisson string immediately move the height everywhere from `x = 0` to `x = 1`?",
      options: [
        "Because numerical heat diffusivity `ν` is set above 0.5",
        "Because waves reflect back from `x = 1` before the frame finishes drawing",
        "Because steady equilibrium requires forces to balance everywhere at once (infinite signal speed)",
        "Because Crank-Nicolson averages past and future time steps"
      ],
      correctIndex: 2,
      hint: "Does steady equilibrium have a time variable `t` or a finite propagation speed `c`?",
      explanation:
        "Elliptic PDEs like Poisson's equation contain no time derivative: the final equilibrium balances tension across every point in the domain simultaneously, giving them infinite effective propagation speed.",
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
      title: "Modal Decay in Heat Diffusion",
      question:
        "In the 1D heat equation (`∂u/∂t = ν ∂²u/∂x²`), suppose a jagged rod contains both a broad arch (`k = 1`) and a tight ripple (`k = 8`). How much faster does the `k = 8` ripple decay?",
      options: [
        "It decays at the exact same rate as `k = 1`, just with opposite sign",
        "8 times faster, because decay rate scales linearly with `k`",
        "It never decays because heat diffusion conserves Hamiltonian wave energy",
        "64 times faster, because the modal decay exponent scales with `k²`"
      ],
      correctIndex: 3,
      hint: "Check the exponent in `exp(-ν k² π² t)`: plugging in `k = 8` squares the wavenumber.",
      explanation:
        "Because spatial curvature is a second derivative (`∂²/∂x²`), each Fourier mode decays as `exp(-ν (kπ)² t)`. Thus `k = 8` has `8² = 64` times the decay rate of `k = 1`, explaining why sharp spikes smooth out almost instantly.",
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
      title: "Physical Meaning of CFL > 1",
      question:
        "What breaks physically inside an explicit 3-point wave solver when wave speed `c` pushes `CFL = c Δt / Δx` above `1.0`?",
      options: [
        "The physical wave travels farther than one grid cell in a single step, outrunning the stencil's domain of dependence",
        "The wave loses all kinetic energy and freezes into a steady Poisson tent",
        "Thermal diffusivity `ν` turns negative and melts the boundary pegs",
        "The 2-grid restriction matrix doubles the mesh spacing inside the wave"
      ],
      correctIndex: 0,
      hint: "Compare the physical distance a wave moves in one step (`c Δt`) with the grid spacing (`Δx`).",
      explanation:
        "The Courant-Friedrichs-Lewy (CFL) condition requires `c Δt ≤ Δx` so that information traveling at speed `c` arrives from within the immediate neighbor cells read by the update formula. Exceeding `1.0` triggers exponential high-frequency instability.",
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
      title: "Choosing the Right PDE & Solver",
      question:
        "Which pairing correctly matches a real physical system, its PDE family, and the numerical property that governs it?",
      options: [
        "Acoustic pulse in air -> Elliptic PDE -> solve with 2-Grid Multigrid V-cycle",
        "Incompressible pressure field -> Hyperbolic PDE -> keep `r = ν Δt / Δx² ≤ 0.5`",
        "Electrostatic potential with fixed walls -> Elliptic PDE -> smooth locally plus coarse grid to kill low-`k` modes",
        "Heat spreading in a steel bar -> Hyperbolic PDE -> wave energy stays strictly constant forever"
      ],
      correctIndex: 2,
      hint: "Match steady force/potential balance to elliptic, spreading temperature to parabolic, and traveling finite-speed pulses to hyperbolic.",
      explanation:
        "Fixed-wall electrostatics (and incompressible pressure projection) are steady elliptic problems where multigrid eliminates all frequency scales in `O(N)` work. Heat conduction is parabolic (damping energy), and acoustics are hyperbolic (finite wave speed `c`).",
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
      id: "pde-classification",
      title: "Characteristics & PDE Classification (Discriminant B² − 4AC)",
      category: "theory",
      markdown:
        "Second-order linear PDEs $A u_{xx} + B u_{xt} + C u_{tt} + \\dots = 0$ divide by their characteristic discriminant $\\Delta = B^2 - 4AC$: **Elliptic** ($\\Delta < 0$, e.g. Pressure-Poisson $\\nabla^2 p = \\nabla\\cdot\\mathbf{u}^*$ [@chorin1968]), **Parabolic** ($\\Delta = 0$, heat/viscous diffusion), and **Hyperbolic** ($\\Delta > 0$, compressible acoustics/waves [@leveque2002]).",
      formula:
        "\\Delta = B^2 - 4AC \\;\\Longrightarrow\\; \\begin{cases} < 0 & \\text{Elliptic (global Green's kernel)} \\\\ = 0 & \\text{Parabolic (diffusive smoothing)} \\\\ > 0 & \\text{Hyperbolic (finite speed } c\\text{)} \\end{cases}",
      citations: ["leveque2002", "chorin1968"]
    },
    {
      id: "multigrid-fourier-bridge",
      title: "Multigrid V-Cycles vs Neural Operators (FNO / RFF)",
      category: "architecture",
      markdown:
        "Classical solvers pair a local smoother with a coarse grid to treat all wavenumbers $k$ uniformly [@ferziger2020]. Similarly, vanilla coordinate MLPs suffer from low-frequency spectral bias unless augmented with Random Fourier Features [@tancik2020fourier], while Fourier Neural Operators [@li2021fno] learn spectral multipliers directly in $k$-space alongside local residual skips.",
      formula:
        "\\mathcal{I}_{2h}^{h} = \\frac{1}{2}\\begin{bmatrix}1 & 2 & 1\\end{bmatrix}^\\top, \\quad \\mathcal{I}_{h}^{2h} = \\frac{1}{4}\\begin{bmatrix}1 & 2 & 1\\end{bmatrix}, \\quad \\mathcal{K}(v) = \\mathcal{F}^{-1}\\!\\big(R_\\phi \\cdot \\mathcal{F}(v)\\big)",
      citations: ["ferziger2020", "tancik2020fourier", "li2021fno"]
    },
    {
      id: "thomas-cfl-numerics",
      title: "O(N) Tridiagonal Thomas Solve & CFL Stability Bounds",
      category: "systems",
      markdown:
        "For 1D elliptic/Crank-Nicolson stencils, the Thomas algorithm solves the $N$-node tridiagonal matrix in $O(N)$ flops to machine precision ($<10^{-14}$). For explicit hyperbolic Verlet, keeping $\\mathrm{CFL} = c\\Delta t/\\Delta x \\le 1$ prevents high-$k$ checkerboard amplification [@leveque2002; @ferziger2020].",
      formula:
        "\\mathrm{CFL} = \\frac{c\\,\\Delta t}{\\Delta x} \\le 1, \\qquad r = \\frac{\\nu\\,\\Delta t}{\\Delta x^2} \\le \\frac{1}{2}\\;\\text{(FTCS)} \\;\\big|\\; \\forall r > 0\\;\\text{(Crank-Nicolson)}",
      citations: ["leveque2002", "ferziger2020"]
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
    const layout = computeLayout(ctx.safe, show2D, sim.activeSinglePde);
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
    const layout = computeLayout(safe, show2D, singlePde);

    const isIntroSetup = state.canvasStage === "intro-setup";
    const titleMap: Record<PdeArchetype, string> = {
      elliptic: isIntroSetup
        ? "1D Physical Domain x ∈ [0, 1]: Taut String Pinned at Both Ends"
        : singlePde
          ? "Elliptic Poisson (−∇²u = f): Green's Tent G(x, x₀) Under Point Push"
          : "64-Interval Elliptic Poisson (−∇²u = f): Exact Green's vs Jacobi vs 2-Grid V-Cycle",
      parabolic: "64-Interval Parabolic Heat (u_t = ν u_xx): Implicit Crank-Nicolson Diffusion",
      hyperbolic: "64-Interval Hyperbolic Wave (u_tt = c² u_xx): Velocity-Verlet & CFL Cone"
    };
    const subMap: Record<PdeArchetype, string> = {
      elliptic: singlePde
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
    drawRoundedBox(ctx, plot1D.x, plot1D.y, plot1D.w, plot1D.h, 8, {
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

    ctx.font = '500 9.5px ui-monospace, SFMono-Regular, Menlo, monospace';
    ctx.fillStyle = PALETTE.mute;
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    for (const tick of [-1, 0, 1]) {
      const ty = map1DY(plot1D, tick);
      ctx.fillText(tick.toFixed(0), plot1D.x - 6, ty);
    }
    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    for (const xt of [0, 0.25, 0.5, 0.75, 1.0]) {
      ctx.fillText(xt.toFixed(2), map1DX(plot1D, xt), plot1D.y + plot1D.h + 4);
    }

    // Clip inside plot1D for curves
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

    if (arch === "elliptic") {
      // Subtle Dirac impulse density bar at bottom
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

      if (singlePde) {
        drawCurve(res.uExact, PALETTE.green, 2.8);
      } else {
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

    // Legend pills at top-right of plot1D (non-overlapping)
    const legendX = plot1D.x + plot1D.w - 8;
    if (arch === "elliptic") {
      if (singlePde) {
        drawPillLabel(
          ctx,
          isIntroSetup ? "── Steady String Height u(x)" : "── Exact Green's Tent G(x, x₀)",
          legendX,
          plot1D.y + 13,
          {
          color: PALETTE.green,
          border: PALETTE.green + "66",
          align: "right",
          maxWidth: Math.max(100, plot1D.w - 12),
          bounds: { x: plot1D.x, w: plot1D.w }
        });
      } else if (plot1D.w < 300) {
        drawPillLabel(ctx, "── Exact", legendX, plot1D.y + 11, {
          color: PALETTE.ink,
          align: "right"
        });
        drawPillLabel(ctx, "── Jacobi", legendX, plot1D.y + 30, {
          color: PALETTE.orange,
          border: PALETTE.orange + "66",
          align: "right"
        });
        drawPillLabel(ctx, "── 2-Grid MG", legendX, plot1D.y + 49, {
          color: PALETTE.green,
          border: PALETTE.green + "66",
          align: "right"
        });
      } else {
        drawPillLabel(ctx, "── Exact", legendX - 188, plot1D.y + 13, {
          color: PALETTE.ink,
          align: "right"
        });
        drawPillLabel(ctx, "── Jacobi", legendX - 102, plot1D.y + 13, {
          color: PALETTE.orange,
          border: PALETTE.orange + "66",
          align: "right"
        });
        drawPillLabel(ctx, "── 2-Grid MG", legendX, plot1D.y + 13, {
          color: PALETTE.green,
          border: PALETTE.green + "66",
          align: "right"
        });
      }
    } else if (arch === "parabolic") {
      drawPillLabel(ctx, "── Initial u₀", legendX - 110, plot1D.y + 13, {
        color: PALETTE.sub,
        align: "right"
      });
      drawPillLabel(ctx, "── Crank-Nicolson u(t)", legendX, plot1D.y + 13, {
        color: PALETTE.blue,
        border: PALETTE.blue + "66",
        align: "right"
      });
    } else {
      drawPillLabel(
        ctx,
        res.cflNumber <= 1 ? "── Verlet Wave u(t)" : "⚠ CFL > 1 Instability",
        legendX,
        plot1D.y + 13,
        {
          color: res.cflNumber <= 1 ? PALETTE.purple : PALETTE.red,
          border: (res.cflNumber <= 1 ? PALETTE.purple : PALETTE.red) + "66",
          align: "right"
        }
      );
    }

    // Optional 2D Poisson slice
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
      ctx.arc(mx, my, 4.5, 0, Math.PI * 2);
      ctx.stroke();
      ctx.restore();
      drawPillLabel(ctx, "2D Poisson Slice", s2.x + s2.w * 0.5, s2.y + 11, {
        color: PALETTE.ink,
        font: '600 9.5px ui-monospace, SFMono-Regular, Menlo, monospace'
      });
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
      const barW = Math.max(3, groupW * 0.34);

      if (arch === "elliptic") {
        // Log-scaled error magnitude from 10^-6 to 10^0
        const logBot = -6;
        const logTop = 0.2;
        const mapBarH = (v: number) => {
          const lv = Math.log10(Math.max(1e-6, v));
          const frac = clamp((lv - logBot) / (logTop - logBot), 0.02, 1);
          return frac * (blp.h - 8);
        };
        for (let k = 0; k < nBars; k++) {
          const gx = blp.x + k * groupW + groupW * 0.14;
          const hJac = mapBarH(res.errorSpectrumJacobi[k]);
          const hMg = mapBarH(res.errorSpectrumMg[k]);
          ctx.fillStyle = PALETTE.orange;
          ctx.fillRect(gx, blp.y + blp.h - hJac, barW, hJac);
          ctx.fillStyle = PALETTE.green;
          ctx.fillRect(gx + barW + 1.5, blp.y + blp.h - hMg, barW, hMg);
        }
        ctx.font = '500 8.5px ui-monospace, SFMono-Regular, Menlo, monospace';
        ctx.fillStyle = PALETTE.mute;
        ctx.textAlign = "right";
        ctx.fillText("10⁰", blp.x - 4, blp.y + 8);
        ctx.fillText("10⁻⁶", blp.x - 4, blp.y + blp.h - 2);
      } else {
        // Physical solution modal amplitudes
        const modes = res.uCurrent.slice(1, -1);
        const specCurr = discreteModesHelper(modes, 16);
        const specInit = discreteModesHelper(res.uSecondary.slice(1, -1), 16);
        const maxM = Math.max(0.15, ...specCurr, ...specInit);
        for (let k = 0; k < nBars; k++) {
          const gx = blp.x + k * groupW + groupW * 0.14;
          const h0 = clamp((specInit[k] / maxM) * (blp.h - 8), 2, blp.h - 8);
          const h1 = clamp((specCurr[k] / maxM) * (blp.h - 8), 2, blp.h - 8);
          ctx.fillStyle = "rgba(148, 163, 184, 0.45)";
          ctx.fillRect(gx, blp.y + blp.h - h0, barW, h0);
          ctx.fillStyle = arch === "parabolic" ? PALETTE.blue : PALETTE.purple;
          ctx.fillRect(gx + barW + 1.5, blp.y + blp.h - h1, barW, h1);
        }
      }
      ctx.font = '500 8.5px ui-monospace, SFMono-Regular, Menlo, monospace';
      ctx.fillStyle = PALETTE.mute;
      ctx.textAlign = "center";
      ctx.textBaseline = "top";
      for (const kTick of [1, 4, 8, 12, 16]) {
        const tx = blp.x + (kTick - 0.5) * groupW;
        ctx.fillText(`k=${kTick}`, tx, blp.y + blp.h + 4);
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
        arch === "elliptic" ? "Scrub mode k" : "Scrub step",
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
        const lMax = Math.max(2, ...jacLogs, ...mgLogs);
        const lMin = -10.5;
        const drawLogCurve = (logs: number[], col: string) => {
          ctx.save();
          ctx.strokeStyle = col;
          ctx.lineWidth = 2.2;
          ctx.beginPath();
          logs.forEach((lv, idx) => {
            const px = brp.x + (idx / 25) * brp.w;
            const t = clamp((lv - lMin) / (lMax - lMin), 0, 1);
            const py = brp.y + (1 - t) * brp.h;
            if (idx === 0) ctx.moveTo(px, py);
            else ctx.lineTo(px, py);
          });
          ctx.stroke();
          ctx.restore();
        };
        drawLogCurve(jacLogs, PALETTE.orange);
        drawLogCurve(mgLogs, PALETTE.green);
        ctx.font = '500 8.5px ui-monospace, SFMono-Regular, Menlo, monospace';
        ctx.fillStyle = PALETTE.mute;
        ctx.textAlign = "right";
        ctx.fillText(`10^${lMax.toFixed(0)}`, brp.x - 4, brp.y + 8);
        ctx.fillText("10⁻¹⁰", brp.x - 4, brp.y + brp.h - 2);
      } else {
        const eHist = res.energyHistory;
        const eMax = Math.max(0.05, ...eHist) * 1.15;
        ctx.save();
        ctx.strokeStyle = arch === "parabolic" ? PALETTE.blue : PALETTE.purple;
        ctx.lineWidth = 2.2;
        ctx.beginPath();
        eHist.forEach((ev, idx) => {
          const px = brp.x + (idx / Math.max(1, eHist.length - 1)) * brp.w;
          const t = clamp(ev / eMax, 0, 1);
          const py = brp.y + (1 - t) * brp.h;
          if (idx === 0) ctx.moveTo(px, py);
          else ctx.lineTo(px, py);
        });
        ctx.stroke();
        ctx.restore();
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

    // Draw interactive handles
    const handles = buildHandles(safe, state);
    for (const h of handles) {
      const accent =
        h.id === "source"
          ? PALETTE.orange
          : h.id === "bcRight"
          ? PALETTE.green
          : PALETTE.blue;
      drawDragHandle(ctx, h, {
        accent,
        hovered: state.hoveredHandle === h.id,
        active: state.activeHandle === h.id
      });
    }
  }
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
