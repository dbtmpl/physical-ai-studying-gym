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
  type HamiltonianKind,
  type IntegratorKind,
  type SymplecticParams,
  type SymplecticResult,
  evalStabilityAmplification,
  hamiltonianEnergy,
  solveSymplecticLab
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

type Lab05LayoutMode = "full_phase" | "top_split" | "full_equiv" | "synthesis";

export interface Lab05Sim {
  q0: number;
  p0: number;
  lambdaRe: number;
  lambdaIm: number;
  rotThetaDeg: number;
  lastParamTheta: number;
  playbackT: number;
  activeLayoutMode: Lab05LayoutMode;
  res: SymplecticResult;
  lastKey: string;
}

function getIntegrator(params: LabParams): IntegratorKind {
  const raw = String(params.integrator ?? "verlet");
  if (
    raw === "forward_euler" ||
    raw === "backward_euler" ||
    raw === "rk4" ||
    raw === "verlet"
  ) {
    return raw;
  }
  return "verlet";
}

function getHamiltonian(params: LabParams): HamiltonianKind {
  return String(params.hamiltonian ?? "pendulum") === "spring" ? "spring" : "pendulum";
}

function syncFromParams(sim: Lab05Sim, params: LabParams): void {
  const pTheta = Number(params.rotThetaDeg ?? 42);
  if (Math.abs(pTheta - sim.lastParamTheta) > 1e-6) {
    sim.rotThetaDeg = pTheta;
    sim.lastParamTheta = pTheta;
  }
}

function toSymplecticParams(sim: Lab05Sim, params: LabParams): SymplecticParams {
  syncFromParams(sim, params);
  return {
    hamiltonian: getHamiltonian(params),
    integrator: getIntegrator(params),
    omega: Number(params.omega ?? 1.8),
    dt: Number(params.dt ?? 0.28),
    steps: Math.round(Number(params.steps ?? 45)),
    q0: sim.q0,
    p0: sim.p0,
    boxHalfQ: 0.28,
    boxHalfP: 0.28,
    lambdaRe: sim.lambdaRe,
    lambdaIm: sim.lambdaIm,
    rotThetaDeg: sim.rotThetaDeg
  };
}

function ensureResult(sim: Lab05Sim, params: LabParams): SymplecticResult {
  const sp = toSymplecticParams(sim, params);
  const key = [
    sp.hamiltonian,
    sp.integrator,
    sp.omega.toFixed(3),
    sp.dt.toFixed(3),
    sp.steps,
    sp.q0.toFixed(3),
    sp.p0.toFixed(3),
    sp.lambdaRe.toFixed(3),
    sp.lambdaIm.toFixed(3),
    sp.rotThetaDeg.toFixed(1)
  ].join("|");
  if (key !== sim.lastKey) {
    sim.res = solveSymplecticLab(sp);
    sim.lastKey = key;
  }
  return sim.res;
}

interface Lab05Layout {
  phaseFrame: { x: number; y: number; w: number; h: number };
  phasePlot: { x: number; y: number; w: number; h: number; qLim: number; pLim: number };
  stabFrame: { x: number; y: number; w: number; h: number };
  stabPlot: {
    x: number;
    y: number;
    w: number;
    h: number;
    reMin: number;
    reMax: number;
    imMin: number;
    imMax: number;
  };
  eqFrame: { x: number; y: number; w: number; h: number };
  eqLeftCenter: { x: number; y: number; scale: number };
  eqRightCenter: { x: number; y: number; scale: number };
  rotDial: { cx: number; cy: number; r: number };
}

function resolveLayoutMode(state: {
  mode?: "guided" | "sandbox";
  visibleLayers?: string[];
}): Lab05LayoutMode {
  const showPhase = hasLayer(state, "phase");
  const showStab = hasLayer(state, "stability");
  const showEquiv = hasLayer(state, "equiv");
  if (showPhase && !showStab && !showEquiv) return "full_phase";
  if (showPhase && showStab && !showEquiv) return "top_split";
  if (!showPhase && !showStab && showEquiv) return "full_equiv";
  return "synthesis";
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

function computeLayoutForMode(safe: SafeRect, layoutMode: Lab05LayoutMode): Lab05Layout {
  const margin = safe.w < 460 || safe.h < 340 ? 8 : 16;
  const gap = safe.h < 340 ? 6 : 10;
  const baseX = safe.x + margin;
  const baseY = safe.y + margin;
  const innerW = Math.max(180, safe.w - margin * 2);
  const innerH = Math.max(150, safe.h - margin * 2);

  const isTopOnly = layoutMode === "full_phase" || layoutMode === "top_split";
  const stackedTop =
    (layoutMode === "top_split" || layoutMode === "synthesis") &&
    (safe.w < 560 || safe.w < safe.h * 0.95);

  const topH =
    layoutMode === "full_equiv"
      ? 0
      : isTopOnly
      ? innerH
      : stackedTop
      ? Math.round((innerH - gap * 2) * 0.62)
      : Math.round((innerH - gap) * 0.58);
  const botH =
    layoutMode === "full_equiv"
      ? innerH
      : isTopOnly
      ? 0
      : Math.max(84, innerH - topH - (stackedTop ? gap * 2 : gap));

  const phaseFrame = stackedTop
    ? { x: baseX, y: baseY, w: innerW, h: Math.max(82, Math.round((topH - gap) * 0.5)) }
    : {
        x: baseX,
        y: baseY,
        w: layoutMode === "full_phase" ? innerW : Math.round((innerW - gap) * 0.52),
        h: topH
      };
  const stabFrame = stackedTop
    ? {
        x: baseX,
        y: baseY + phaseFrame.h + gap,
        w: innerW,
        h: Math.max(82, topH - phaseFrame.h - gap)
      }
    : {
        x: baseX + phaseFrame.w + gap,
        y: baseY,
        w: innerW - gap - phaseFrame.w,
        h: topH
      };

  const pInner = getPanelFrameInner(phaseFrame);
  const sInner = getPanelFrameInner(stabFrame);

  const phasePlot = {
    x: pInner.x + 20,
    y: pInner.y + 2,
    w: Math.max(70, pInner.w - 26),
    h: Math.max(40, pInner.h - 16),
    qLim: 3.1,
    pLim: 3.8
  };

  const stabPlot = {
    x: sInner.x + 20,
    y: sInner.y + 2,
    w: Math.max(70, sInner.w - 26),
    h: Math.max(40, sInner.h - 16),
    reMin: -3.2,
    reMax: 1.4,
    imMin: -2.9,
    imMax: 2.9
  };

  const eqY = layoutMode === "full_equiv" ? baseY : baseY + topH + gap;
  const eqFrame = { x: baseX, y: eqY, w: innerW, h: botH };
  const eqInner = getPanelFrameInner(eqFrame);
  const compactEq = eqFrame.w < 420;
  const dialR = compactEq
    ? Math.min(24, Math.max(16, eqInner.h * 0.28))
    : layoutMode === "full_equiv"
    ? Math.min(50, Math.max(26, eqInner.h * 0.22))
    : Math.min(32, Math.max(20, eqInner.h * 0.34));
  const rotDial = {
    cx: eqInner.x + eqInner.w - dialR - (compactEq ? 8 : 14),
    cy: eqInner.y + eqInner.h * 0.48,
    r: dialR
  };

  const stencilAvailW = Math.max(100, rotDial.cx - dialR - (compactEq ? 10 : 18) - eqInner.x);
  const stencilScale =
    layoutMode === "full_equiv"
      ? Math.min(eqInner.h * 0.32, stencilAvailW * 0.20)
      : Math.min(eqInner.h * 0.42, stencilAvailW * 0.21);
  const eqLeftCenter = {
    x: eqInner.x + stencilAvailW * 0.24,
    y: eqInner.y + eqInner.h * 0.45,
    scale: stencilScale
  };
  const eqRightCenter = {
    x: eqInner.x + stencilAvailW * 0.72,
    y: eqInner.y + eqInner.h * 0.45,
    scale: stencilScale
  };

  return {
    phaseFrame,
    phasePlot,
    stabFrame,
    stabPlot,
    eqFrame,
    eqLeftCenter,
    eqRightCenter,
    rotDial
  };
}

function phaseToPx(plot: Lab05Layout["phasePlot"], q: number, p: number): { x: number; y: number } {
  const tx = (q + plot.qLim) / (2 * plot.qLim);
  const ty = (p + plot.pLim) / (2 * plot.pLim);
  return {
    x: plot.x + tx * plot.w,
    y: plot.y + (1 - ty) * plot.h
  };
}

function stabToPx(plot: Lab05Layout["stabPlot"], reZ: number, imZ: number): { x: number; y: number } {
  const tx = (reZ - plot.reMin) / (plot.reMax - plot.reMin);
  const ty = (imZ - plot.imMin) / (plot.imMax - plot.imMin);
  return {
    x: plot.x + clamp(tx, 0, 1) * plot.w,
    y: plot.y + (1 - clamp(ty, 0, 1)) * plot.h
  };
}

function buildHandles(safe: SafeRect, state: LabRenderState<Lab05Sim>): DragHandle[] {
  const layoutMode = resolveLayoutMode(state);
  state.sim.activeLayoutMode = layoutMode;
  const layout = computeLayoutForMode(safe, layoutMode);
  const dt = Number(state.params.dt ?? 0.28);
  const initPt = phaseToPx(layout.phasePlot, state.sim.q0, state.sim.p0);

  const zRe = state.sim.lambdaRe * dt;
  const zIm = state.sim.lambdaIm * dt;
  const zPt = stabToPx(layout.stabPlot, zRe, zIm);

  const rad = (state.sim.rotThetaDeg * Math.PI) / 180;
  const dialPt = {
    x: layout.rotDial.cx + Math.cos(rad) * layout.rotDial.r,
    y: layout.rotDial.cy - Math.sin(rad) * layout.rotDial.r
  };

  const all: DragHandle[] = [];
  if (hasLayer(state, "phase")) {
    all.push({
      id: "initState",
      x: initPt.x,
      y: initPt.y,
      radius: 8,
      label: "(q₀, p₀)"
    });
  }
  if (hasLayer(state, "stability")) {
    all.push({
      id: "eigenZ",
      x: zPt.x,
      y: zPt.y,
      radius: 8,
      label: `z=(${zRe.toFixed(2)},${zIm.toFixed(2)}i)`
    });
  }
  if (hasLayer(state, "equiv")) {
    all.push({
      id: "rotAngle",
      x: dialPt.x,
      y: dialPt.y,
      radius: 8,
      label: `θ=${Math.round(state.sim.rotThetaDeg)}°`
    });
  }
  return all.filter((h) => isHandleFocused(state, h.id));
}

function integratorAccent(kind: IntegratorKind): string {
  switch (kind) {
    case "forward_euler":
      return PALETTE.red;
    case "backward_euler":
      return PALETTE.amber;
    case "rk4":
      return PALETTE.blue;
    case "verlet":
    default:
      return PALETTE.green;
  }
}

const Lab05Inspector: React.FC<LabInspectorProps<Lab05Sim>> = ({ sim, params }) => {
  const h = React.createElement;
  const res = ensureResult(sim, params);
  const integ = getIntegrator(params);
  const accent = integratorAccent(integ);

  const svgW = 264;
  const svgH = 92;
  const padL = 30;
  const padR = 10;
  const padT = 12;
  const padB = 20;
  const pw = svgW - padL - padR;
  const ph = svgH - padT - padB;

  const e0 = res.energyHistory[0] || 1e-6;
  const relErr = res.energyHistory.map((e) => (e - e0) / Math.max(0.1, e0));
  const verletRel = res.verletEnergyHistory.map((e) => (e - e0) / Math.max(0.1, e0));
  const maxAbsE = Math.max(0.12, ...relErr.map(Math.abs), ...verletRel.map(Math.abs));
  const eLim = 1.5;
  const clippedOverflow = maxAbsE > eLim;

  const toPath = (arr: number[]) =>
    arr
      .map((v, i) => {
        const px = padL + (i / Math.max(1, arr.length - 1)) * pw;
        const norm = v / eLim;
        const py = padT + ph * 0.5 - norm * (ph * 0.45);
        return `${i === 0 ? "M" : "L"}${px.toFixed(1)},${py.toFixed(1)}`;
      })
      .join(" ");

  const areaRatio = res.areaFinal / Math.max(1e-12, res.areaInitial);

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
      h("span", null, "Relative Energy Drift ΔH / H₀"),
      h(
        "span",
        { style: { fontFamily: "ui-monospace, monospace", color: accent } },
        `max=${res.maxEnergyDrift.toFixed(3)}`
      )
    ),
    h(
      "svg",
      { viewBox: `0 0 ${svgW} ${svgH}`, width: "100%", style: { display: "block" } },
      h(
        "defs",
        null,
        h(
          "clipPath",
          { id: "lab05-e-clip" },
          h("rect", { x: padL, y: padT, width: pw, height: ph })
        )
      ),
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
        y1: padT + ph * 0.5,
        x2: padL + pw,
        y2: padT + ph * 0.5,
        stroke: PALETTE.line,
        strokeDasharray: "3 2"
      }),
      h(
        "g",
        { clipPath: "url(#lab05-e-clip)" },
        h("path", {
          d: toPath(verletRel),
          fill: "none",
          stroke: PALETTE.green,
          strokeWidth: 1.4,
          strokeDasharray: "3 2"
        }),
        h("path", {
          d: toPath(relErr),
          fill: "none",
          stroke: accent,
          strokeWidth: 2.2
        })
      ),
      clippedOverflow
        ? h(
            "text",
            {
              x: padL + pw - 4,
              y: padT + 9,
              textAnchor: "end",
              fontSize: 8,
              fontFamily: "ui-monospace, monospace",
              fill: PALETTE.red
            },
            `>${eLim.toFixed(1)} clip`
          )
        : null,
      h("text", { x: padL - 4, y: padT + 8, textAnchor: "end", fontSize: 8, fill: PALETTE.mute }, `+${eLim.toFixed(1)}`),
      h("text", { x: padL - 4, y: padT + ph, textAnchor: "end", fontSize: 8, fill: PALETTE.mute }, `-${eLim.toFixed(1)}`),
      h("text", { x: padL + pw * 0.5, y: svgH - 4, textAnchor: "middle", fontSize: 8, fill: PALETTE.mute }, "Integration Horizon (dashed = Verlet)")
    ),
    h(
      "div",
      {
        style: {
          borderTop: `1px solid ${PALETTE.line}`,
          paddingTop: 7,
          display: "grid",
          gridTemplateColumns: "1fr 1fr",
          gap: 6,
          fontFamily: "ui-monospace, monospace",
          fontSize: 9.5
        }
      },
      h(
        "div",
        { style: { background: "#f8fafc", border: `1px solid ${PALETTE.line}`, borderRadius: 6, padding: "5px 7px" } },
        h("div", { style: { color: PALETTE.sub, fontWeight: 600 } }, "Liouville Quad A_T/A_0"),
        h("div", { style: { color: accent, fontWeight: 700, fontSize: 11 } }, areaRatio.toFixed(4))
      ),
      h(
        "div",
        { style: { background: "#f8fafc", border: `1px solid ${PALETTE.line}`, borderRadius: 6, padding: "5px 7px" } },
        h("div", { style: { color: PALETTE.sub, fontWeight: 600 } }, "SO(2) Equiv Error"),
        h(
          "div",
          { style: { color: PALETTE.green, fontWeight: 700, fontSize: 10.5 } },
          `Eq ${res.equivariance.eqErrorL2.toExponential(0)} vs Raw ${res.equivariance.rawErrorL2.toFixed(2)}`
        )
      )
    )
  );
};

export const lab05SymplecticEquivariance: LabDefinition<Lab05Sim> = {
  slug: "lagrangian-symplectic-equivariance",
  code: "0.5",
  pillarId: "foundations",
  title: "Symplectic Integrators & SO(2) Equivariance",
  shortTitle: "Symplectic & SO(2)",
  subtitle:
    "Liouville phase-space area conservation (Forward Euler, Backward Euler, RK4, Störmer-Verlet), complex stability regions |R(z)| ≤ 1, and geometric SE(2)/SO(2) equivariance.",
  tags: ["Physics Theory", "Robotics", "Foundational"],
  previewKind: "contour",
  controlsSummary: "Drag Phase State (q₀,p₀), Eigenvalue z=λΔt & Frame Angle θ · Switch Integrators",
  landmarkPapers: ["hairer2006", "lynch2017", "pfaff2021", "barfoot2017"],
  hasTransport: true,
  introPages: [
    {
      id: "intro-1-phase-space",
      kicker: "Classical Mechanics",
      title: "Tracking a Frictionless Pendulum in Phase Space (q, p)",
      body: "This plot shows a frictionless pendulum in **phase space**: horizontal `q` is angle (how far left or right it leans), and vertical `p` is momentum (how fast and which way it swings). Each dot is one complete snapshot of motion derived from **Lagrangian** action (`L = T − V`, kinetic minus potential energy) recast into total **Hamiltonian energy `H = T + V`**. The faint gray ovals mark constant-energy contour lines `H = const`: a real frictionless pendulum loops around one closed oval forever, making it our ground-truth benchmark for catching numerical time-stepping bugs and (later in Step 3) testing rotation symmetry.",
      callout: "One point (q, p) captures both position and speed; a closed gray oval means total energy H stays constant.",
      presetPatch: {
        hamiltonian: "pendulum",
        integrator: "verlet",
        omega: 1.8,
        dt: 0.28,
        steps: 45,
        rotThetaDeg: 42
      },
      visibleLayers: ["phase"],
      focusHandles: [],
      hudIndices: [],
      autoPlay: true,
      camera: { scale: 1.12, nx: 0.50, ny: 0.50 }
    },
    {
      id: "intro-2-liouville",
      kicker: "Area Conservation",
      title: "Why Naive Time Steppers Invent or Drain Energy",
      body: "Follow a tiny dashed box of nearby starting states (initial area `A₀` at `t = 0`), traced through faint intermediate ghost boxes to the filled final box (`A_T` at `t = T`). By Liouville's theorem, frictionless physics may **shear** that box like sliding a deck of cards sideways, yet area ratio `A_T / A₀` must stay `1.0000`. Forward Euler's outward red spiral (`A_T / A₀ > 1`) is a **numerical time-stepping artifact** whose one-step area multiplier **`det J`** exceeds `1`.",
      callout: "A swelling red box reveals artificial numerical energy growth; exact frictionless flow shears area with A_T / A₀ = 1.0000.",
      presetPatch: {
        hamiltonian: "pendulum",
        integrator: "forward_euler",
        omega: 1.8,
        dt: 0.26,
        steps: 35,
        rotThetaDeg: 0
      },
      visibleLayers: ["phase"],
      focusHandles: [],
      hudIndices: [0, 1],
      autoPlay: true,
      camera: { scale: 1.08, nx: 0.50, ny: 0.50 }
    },
    {
      id: "intro-3-four-integrators",
      kicker: "Comparing Steppers",
      title: "Four Time Steppers: Fwd Euler, Bwd Euler, RK4 & Störmer-Verlet",
      body: "Simulation codes choose among four integrators: **Forward Euler** steps along the current tangent (gaining fake energy, with `det J = 1 + ω²Δt²` on a linear spring), **Backward Euler** solves an implicit future slope (draining energy like fake friction, `det J < 1`), **RK4** averages 4 slopes per tick for high short-term accuracy, and **Störmer-Verlet** alternates half-kick, full-drift, half-kick shears to lock `det J = 1` exactly.",
      callout: "Notice amber Backward Euler spiraling inward like hidden friction on the spring orbit (`A_T / A₀ < 1`).",
      presetPatch: {
        hamiltonian: "spring",
        integrator: "backward_euler",
        omega: 1.8,
        dt: 0.28,
        steps: 45,
        rotThetaDeg: 0
      },
      visibleLayers: ["phase"],
      focusHandles: [],
      hudIndices: [0, 1],
      autoPlay: false,
      camera: { scale: 1.06, nx: 0.50, ny: 0.50 }
    },
    {
      id: "intro-4-roadmap",
      kicker: "Lab Roadmap",
      title: "Beyond Area: Step-Size Limits and Frame Rotation Symmetry",
      body: "Locking phase-space area **`A_T / A₀ = 1.0000`** is only the first pillar of reliable mechanics. Step 1 tests Liouville area conservation across all four time steppers; Step 2 moves to the right **complex stability map**, checking how large a step size `Δt` survives a stiff vibration frequency `ω` without exponential blowup; Step 3 checks **`SO(2)` rotation symmetry**, ensuring internal forces turn rigidly with coordinate axes; and Step 4 combines all three over long horizons.",
      callout: "Step 1 locks Liouville area; Step 2 tests max safe step size `Δt`; Step 3 verifies rotation symmetry.",
      presetPatch: {
        hamiltonian: "spring",
        integrator: "verlet",
        omega: 1.8,
        dt: 0.28,
        steps: 45,
        rotThetaDeg: 0
      },
      visibleLayers: ["phase", "stability"],
      focusHandles: [],
      hudIndices: [0, 1, 2],
      autoPlay: false,
      camera: { scale: 1.04, nx: 0.50, ny: 0.50 }
    }
  ],
  defaultParams: {
    hamiltonian: "pendulum",
    integrator: "verlet",
    omega: 1.8,
    dt: 0.28,
    steps: 45,
    rotThetaDeg: 42
  },
  controls: [
    {
      kind: "segment",
      key: "integrator",
      label: "Time Integrator",
      options: [
        { value: "forward_euler", label: "Fwd Euler" },
        { value: "backward_euler", label: "Bwd Euler" },
        { value: "rk4", label: "RK4" },
        { value: "verlet", label: "Störmer-Verlet" }
      ]
    },
    {
      kind: "segment",
      key: "hamiltonian",
      label: "Hamiltonian System",
      options: [
        { value: "pendulum", label: "Nonlinear Pendulum" },
        {
        value: "spring",
        label: "Stiff Spring Orbit"
      }
      ]
    },
    {
      kind: "slider",
      key: "dt",
      label: "Step Size Δt",
      min: 0.06,
      max: 0.55,
      step: 0.02,
      unit: "s"
    },
    {
      kind: "slider",
      key: "omega",
      label: "Natural Freq ω",
      min: 0.8,
      max: 2.8,
      step: 0.1
    },
    {
      kind: "slider",
      key: "steps",
      label: "Horizon Steps",
      min: 10,
      max: 120,
      step: 5
    },
    {
      kind: "slider",
      key: "rotThetaDeg",
      label: "Frame Rotation θ",
      min: -180,
      max: 180,
      step: 3,
      unit: "°"
    }
  ],
  presets: [
    {
      id: "verlet-symplectic",
      label: "Störmer-Verlet (Liouville Exact)",
      description: "det J ≡ 1 preserves exact 4-corner shoelace area and bounds Hamiltonian drift.",
      params: {
        hamiltonian: "pendulum",
        integrator: "verlet",
        omega: 1.8,
        dt: 0.28,
        steps: 45,
        rotThetaDeg: 42
      }
    },
    {
      id: "forward-euler-blowup",
      label: "Forward Euler Area Expansion",
      description: "det J = 1 + ω²Δt² > 1 spirals outward, inflating phase-space volume and energy.",
      params: {
        hamiltonian: "pendulum",
        integrator: "forward_euler",
        omega: 1.8,
        dt: 0.26,
        steps: 35,
        rotThetaDeg: 60
      }
    },
    {
      id: "backward-euler-damping",
      label: "Backward Euler Artificial Damping",
      description: "Newton-solved implicit step is A-stable (|R| ≤ 1 across LHP) but shrinks phase area (det J < 1).",
      params: {
        hamiltonian: "spring",
        integrator: "backward_euler",
        omega: 2.2,
        dt: 0.34,
        steps: 45,
        rotThetaDeg: -45
      }
    },
    {
      id: "rk4-secular-drift",
      label: "RK4 vs Long-Horizon Drift",
      description: "4th-order accurate locally, yet non-symplectic at large Δt: compare |R(iωΔt)| < 1 vs Verlet.",
      params: {
        hamiltonian: "pendulum",
        integrator: "rk4",
        omega: 2.4,
        dt: 0.44,
        steps: 60,
        rotThetaDeg: 110
      }
    }
  ],
  steps: [
    {
      id: "liouville-phase-quad",
      title: "Liouville's Theorem & Symplectic Area",
      body: "In our intro, we tracked angle `q` and momentum `p` along constant-energy ovals (`H = const`). Start with the dashed initial box (`A₀` at `t = 0`), traced through faint ghost boxes to the filled final box (`A_T` at `t = T`). Under Forward Euler, each step pushes along the old tangent so `det J = 1 + ω²Δt²` (exact for a linear spring, and first-order for small pendulum swings) inflates the red box. Switch to **Störmer-Verlet** (half-kick, full-drift, half-kick shears) to lock `A_T / A₀ = 1.0000`, and drag `(q₀, p₀)` to test larger swing amplitudes.",
      tryPrompt: "Switch Time Integrator from Fwd Euler to Störmer-Verlet and compare Area A_T/A₀.",
      presetPatch: {
        hamiltonian: "pendulum",
        integrator: "forward_euler",
        omega: 1.8,
        dt: 0.28,
        steps: 40,
        rotThetaDeg: 0
      },
      visibleControls: ["integrator"],
      visibleLayers: ["phase"],
      canvasStage: "phase-quad",
      focusHandles: ["initState"],
      hudIndices: [0, 1],
      usesClock: false,
      autoPlay: false,
      goal: {
        prompt: "Switch Time Integrator to Störmer-Verlet to lock phase-space area A_T/A₀ to 1.0000.",
        check: (_sim, params) => String(params.integrator ?? "forward_euler") === "verlet",
        progressText: (sim, params) => {
          const res = ensureResult(sim, params);
          const ratio = res.areaFinal / Math.max(1e-12, res.areaInitial);
          return `Integrator=${String(params.integrator ?? "forward_euler")} · A_T/A₀=${ratio.toFixed(4)}`;
        },
        insight:
          "Störmer-Verlet composes shear maps with det J ≡ 1, preserving phase-space volume exactly even over long horizons."
      },
      takeaway:
        "Symplectic integrators preserve phase-space area exactly and bound energy drift without artificial damping.",
      whyExplanation:
        "We tested Liouville phase-space area preservation on the pendulum. Switching from Forward Euler to Störmer-Verlet snapped `A_T / A₀` from spiraling red inflation back to `1.0000` (whereas Backward Euler shrinks `A_T / A₀ < 1` like hidden friction), keeping conservative motion bounded over long horizons.",
      camera: { scale: 1.10, nx: 0.50, ny: 0.50 },
      formalization: {
        label: "Formalize Liouville Area & Störmer-Verlet",
        formula:
          "\\det\\!\\left(\\frac{\\partial(q_{n+1}, p_{n+1})}{\\partial(q_n, p_n)}\\right) = 1, \\qquad p_{n+1/2} = p_n - \\frac{\\Delta t}{2}\\nabla V(q_n)",
        note: "On a linear spring, Forward Euler has $\\det J = 1 + \\omega^2\\Delta t^2 > 1$ and Backward Euler has $\\det J < 1$, whereas Störmer-Verlet preserves a nearby shadow Hamiltonian [@hairer2006].",
        citations: ["hairer2006"]
      }
    },
    {
      id: "stability-region",
      title: "Complex Stability Regions |R(z)| ≤ 1",
      bridgePages: [
        {
          id: "bridge-2a-stability-plane",
          kicker: "Concept Bridge",
          title: "Testing Step-Size Blowup With the Complex z-Plane",
          body: "Step 1 showed how each stepper treats phase-space area; next we ask how large a step `Δt` a solver can survive before blowing up. Linearizing a vibrating or decaying mode gives scalar test equation `ẏ = λy`, where `Re(λ) < 0` is friction decay and `Im(λ) = ω` is swing speed. Multiplying by step size gives `z = λΔt`, and each step scales amplitude by `R(z)` (staying bounded inside the shaded `|R(z)| ≤ 1` footprint). Note: dragging the blue `z` handle probes a standalone test mode on the right panel independent of the left spring orbit, whereas `Δt` or `ω` sliders move both!",
          callout: "Drag blue `z` to probe the standalone `|R(z)| ≤ 1` stability footprint; adjust `Δt` or `ω` to move both panels together.",
          presetPatch: {
            hamiltonian: "spring",
            integrator: "rk4",
            omega: 1.8,
            dt: 0.28,
            steps: 45,
            rotThetaDeg: 0
          },
          visibleLayers: ["phase", "stability"],
          canvasStage: "stability",
          focusHandles: ["eigenZ"],
          hudIndices: [2, 0],
          autoPlay: false,
          camera: { scale: 1.06, nx: 0.55, ny: 0.50 }
        }
      ],
      body: "Step 1 tested phase-space area; now test step-size blowup on the right complex plane. Multiplying a mode's eigenvalue `λ` (decay rate plus oscillation frequency) by step size `Δt` gives the **scaled eigenvalue `z = λΔt`**. Each time step multiplies amplitude by the **amplification factor `|R(z)|`**, so trajectories stay bounded only inside the shaded **RK4 contour `|R(z)| ≤ 1`**. Drag the standalone blue **`z` handle** outside the contour (or raise `Δt` and `ω`) until `|R(z)| > 1.0` triggers exponential growth.",
      tryPrompt: "Drag the standalone z probe outside the shaded |R(z)| ≤ 1 region (or raise Δt).",
      presetPatch: {
        hamiltonian: "spring",
        integrator: "rk4",
        omega: 1.8,
        dt: 0.28,
        steps: 45,
        rotThetaDeg: 0
      },
      visibleControls: ["dt", "omega"],
      visibleLayers: ["phase", "stability"],
      canvasStage: "stability",
      focusHandles: ["eigenZ", "initState"],
      hudIndices: [2, 0, 1],
      usesClock: false,
      autoPlay: false,
      goal: {
        prompt: "Drag z = λΔt outside the shaded |R(z)| ≤ 1 region until |R(z)| > 1.0.",
        check: (sim, params) => !ensureResult(sim, params).isStableZ,
        progressText: (sim, params) => {
          const res = ensureResult(sim, params);
          return `|R(z)| = ${res.amplificationMag.toFixed(3)} (${res.isStableZ ? "inside ≤ 1, drag outside" : "UNSTABLE > 1 ✓"})`;
        },
        insight:
          "Crossing the |R(z)| = 1 contour flips the amplification factor above 1, causing exponential blowup."
      },
      takeaway:
        "Linear step stability requires eigenvalues z = λΔt to remain inside the integrator's |R(z)| ≤ 1 contour.",
      whyExplanation:
        "We probed the complex stability function `R(z)` for `z = λΔt`. Crossing outside the shaded `|R(z)| ≤ 1` boundary flipped amplification above `1`, proving even 4th-order RK4 blows up if `Δt` is too large for a system's fastest frequency `ω`.",
      camera: { scale: 1.12, nx: 0.72, ny: 0.48 },
      formalization: {
        label: "Formalize Stability Amplification Factor R(z)",
        formula:
          "y_{n+1} = R(z)\\,y_n, \\qquad z = \\lambda\\,\\Delta t \\in \\mathbb{C}, \\qquad |R(z)| \\le 1",
        note: "Forward Euler has $|1+z| \\le 1$ (unstable on the imaginary axis), Backward Euler covers the left half-plane, and Verlet keeps $|\\mu|=1$ along $[-2i, 2i]$ [@hairer2006].",
        citations: ["hairer2006"]
      }
    },
    {
      id: "so2-equivariance",
      title: "SE(2) / SO(2) Rotation Equivariance",
      bridgePages: [
        {
          id: "bridge-3a-spatial-symmetry",
          kicker: "Concept Bridge 1 of 2",
          title: "Spatial Symmetry: Forces Must Rotate With the System",
          body: "Steps 1 and 2 tackled time symmetry (`A_T/A₀ = 1` and `|R(z)| ≤ 1`). Now turn to spatial symmetry: by Newton's laws, empty space has no preferred North, so rotating a particle cluster `X` by angle `θ` (a 2D rotation matrix `R(θ)` in **`SO(2)`**; adding shifts gives **`SE(2)`**, and 3D rigid poses give **`SE(3)`**) must rotate every internal force identically: **`f(RX) = R f(X)`**. Using invariant pairwise distances `‖x_j − x_i‖` times relative vectors `(x_j − x_i)` guarantees `f(RX) = R f(X)` automatically.",
          callout: "Empty space has no preferred compass direction: pairwise relative vectors guarantee `f(RX) = R f(X)` under `SO(2)` rotation.",
          presetPatch: {
            hamiltonian: "pendulum",
            integrator: "verlet",
            omega: 1.8,
            dt: 0.28,
            steps: 45,
            rotThetaDeg: 0
          },
          visibleLayers: ["equiv"],
          focusHandles: [],
          hudIndices: [3, 4],
          autoPlay: false,
          camera: { scale: 1.08, nx: 0.50, ny: 0.50 }
        },
        {
          id: "bridge-3b-reading-clusters",
          kicker: "Concept Bridge 2 of 2",
          title: "Reading the Reference vs. Rotated Frames & Raw MLP Error",
          body: "On screen, the left cluster shows reference orientation `θ = 0°` and the right cluster rotates purely by `θ` (`SO(2)` without translation). Solid **green** arrows come from the pairwise relative-vector law; dashed **orange** arrows come from a raw-coordinate **MLP** (neural network) fed absolute `(x, y)` coordinates (which already disagrees subtly at `0°` and breaks badly as `θ` turns, a coordinate artifact!). Read **`‖f_eq(RX) − Rf_eq(X)‖`** in the panel subtitle and HUD (`SO(2) Eq Err` vs `Raw MLP Err`).",
          callout: "Green arrows stay exact (~`10⁻¹⁶`) under any rotation; dashed orange raw-MLP arrows distort as soon as you turn the purple `Drag θ` dial.",
          presetPatch: {
            hamiltonian: "pendulum",
            integrator: "verlet",
            omega: 1.8,
            dt: 0.28,
            steps: 45,
            rotThetaDeg: 45
          },
          visibleLayers: ["equiv"],
          focusHandles: ["rotAngle"],
          hudIndices: [3, 4],
          autoPlay: false,
          camera: { scale: 1.08, nx: 0.52, ny: 0.50 }
        }
      ],
      body: "Leaving time stepping behind, **`SO(2)` planar rotation equivariance** demands that turning a particle cluster by angle `θ` rotates every predicted force vector rigidly (`f(RX) = R f(X)`). Compare the left reference frame (`θ = 0°`) to the right rotated frame (`θ`): solid **green** arrows use invariant pairwise distances and relative vectors, whereas dashed **orange** arrows come from a coordinate-sensitive **raw MLP** fed absolute `(x, y)`. Spin the purple **`Drag θ`** dial past `±60°` to see green `SO(2) Eq Err` stay `~10⁻¹⁶` while orange `Raw MLP Err` diverges.",
      tryPrompt: "Rotate Frame Rotation θ to at least ±60° (slider or dial) to expose raw MLP error.",
      presetPatch: {
        hamiltonian: "pendulum",
        integrator: "verlet",
        omega: 1.8,
        dt: 0.28,
        steps: 45,
        rotThetaDeg: 0
      },
      visibleControls: ["rotThetaDeg"],
      visibleLayers: ["equiv"],
      canvasStage: "so2-equivariance",
      focusHandles: ["rotAngle"],
      hudIndices: [3, 4],
      usesClock: false,
      autoPlay: false,
      goal: {
        prompt: "Rotate frame angle |θ| ≥ 60° to verify green Equivariant error stays ~0 while orange Raw MLP diverges.",
        check: (sim, params) =>
          Math.abs(ensureResult(sim, params).equivariance.thetaDeg) >= 60,
        progressText: (sim, params) => {
          const eq = ensureResult(sim, params).equivariance;
          return `|θ|=${Math.abs(Math.round(eq.thetaDeg))}° (≥60°) · Eq=${eq.eqErrorL2.toExponential(0)} vs Raw=${eq.rawErrorL2.toFixed(2)}`;
        },
        insight:
          "Conditioning messages on pairwise distances and multiplying by relative vectors (x_j - x_i) guarantees exact SO(2) equivariance."
      },
      takeaway:
        "Relative-vector graph kernels guarantee exact rotation equivariance, whereas raw coordinate MLPs break when rotated.",
      whyExplanation:
        "We tested `SO(2)` frame rotation equivariance `f(RX) = R f(X)` across angles `θ`. Because pairwise distances `‖x_j − x_i‖` are invariant and relative displacements `(x_j − x_i)` turn linearly with `R`, green arrows stayed exact to `~10⁻¹⁶` while the raw `(x, y)` MLP broke.",
      camera: { scale: 1.10, nx: 0.54, ny: 0.50 },
      formalization: {
        label: "Formalize Pairwise SO(2) Equivariance",
        formula:
          "f_{\\mathrm{eq}}(\\mathbf{X})_i = \\sum_j \\psi(\\|\\mathbf{x}_j - \\mathbf{x}_i\\|)(\\mathbf{x}_j - \\mathbf{x}_i) \\implies f_{\\mathrm{eq}}(R\\mathbf{X}) = R\\,f_{\\mathrm{eq}}(\\mathbf{X})",
        note: "Pairwise relative displacements transform linearly under $R(\\theta) \\in SO(2)$ as in MeshGraphNets [@pfaff2021] and Lie-group robotics [@lynch2017; @barfoot2017].",
        citations: ["pfaff2021", "lynch2017", "barfoot2017"]
      }
    },
    {
      id: "robotics-lie-groups",
      title: "Shadow Hamiltonians & Long-Horizon Rollouts",
      bridgePages: [
        {
          id: "bridge-4a-shadow-hamiltonian",
          kicker: "Concept Bridge",
          title: "Shadow Hamiltonians H̃ and Verlet's [−2i, +2i] Segment",
          body: "Steps 1 to 3 separated Liouville area, complex stability `R(z)`, and `SO(2)` rotation symmetry. Now all three panels run together. Why can 2nd-order Störmer-Verlet beat 4th-order **RK4** over long horizons at large `Δt`? Along the pure-oscillation axis (`z = iωΔt`), RK4 has `|R(z)| < 1` so energy slowly drains (**secular drift**), whereas Störmer-Verlet keeps two-step amplification root **`|μ| = 1`** along the green segment **`[−2i, +2i]`** (`ωΔt ≤ 2`) and conserves a nearby **shadow Hamiltonian `H̃ = H + Δt²H₂ + ...`**, keeping `Max |ΔH|` bounded forever.",
          callout: "RK4 is locally 4th-order yet drifts over long horizons; Verlet keeps `|μ| = 1` on `[−2i, +2i]` and tracks a shadow Hamiltonian `H̃`.",
          presetPatch: {
            hamiltonian: "spring",
            integrator: "rk4",
            omega: 2.2,
            dt: 0.44,
            steps: 100,
            rotThetaDeg: -60
          },
          visibleLayers: ["phase", "stability", "equiv"],
          canvasStage: "synthesis",
          focusHandles: [],
          hudIndices: [0, 1, 2, 3],
          autoPlay: false,
          camera: { scale: 1.0, nx: 0.50, ny: 0.50 }
        }
      ],
      body: "Now all three panels run together for a long 100-step stiff spring rollout at `Δt = 0.44 s`. Despite 4th-order local accuracy, dissipative **RK4** has `|R(iωΔt)| < 1` on the pure-oscillation axis, so its phase-space orbit spirals inward (`A_T / A₀ < 1`) and steadily drains energy. Switch **Time Integrator** to symplectic **Störmer-Verlet** (keeping `Horizon Steps ≥ 80`) to lock Liouville area at **`A_T / A₀ = 1.0000`**, stay on the green `[−2i, +2i]` stability segment, and keep **`Max |ΔH|`** bounded around a nearby shadow Hamiltonian.",
      tryPrompt: "Switch Time Integrator from RK4 to Störmer-Verlet at Steps ≥ 80 and compare Max |ΔH|.",
      presetPatch: {
        hamiltonian: "spring",
        integrator: "rk4",
        omega: 2.2,
        dt: 0.44,
        steps: 100,
        rotThetaDeg: -60
      },
      visibleControls: ["integrator", "steps", "dt"],
      visibleLayers: ["phase", "stability", "equiv"],
      canvasStage: "synthesis",
      focusHandles: ["initState", "eigenZ", "rotAngle"],
      hudIndices: [0, 1, 2, 3],
      usesClock: true,
      autoPlay: true,
      goal: {
        prompt: "Compare long-horizon drift: switch from RK4 to Störmer-Verlet with Horizon Steps ≥ 80.",
        check: (_sim, params) =>
          String(params.integrator ?? "rk4") === "verlet" &&
          Number(params.steps ?? 100) >= 80,
        progressText: (sim, params) => {
          const res = ensureResult(sim, params);
          return `Integ=${String(params.integrator ?? "rk4")} · Max |ΔH|=${res.maxEnergyDrift.toFixed(3)} · Steps=${Math.round(Number(params.steps ?? 100))}`;
        },
        insight:
          "Störmer-Verlet preserves shadow Hamiltonian H̃ with |μ| = 1 on [−2i, +2i], avoiding RK4's secular energy drift."
      },
      microCheck: {
        question:
          "For conservative oscillatory physics (λ = iω), why does Störmer-Verlet avoid the long-term energy drift of Forward and Backward Euler?",
        options: [
          "Its symplectic Jacobian satisfies det J ≡ 1 and eigenvalues lie on the unit circle |μ| = 1 for ωΔt ≤ 2",
          "It uses an implicit Newton solve that forces kinetic energy to zero as Δt → 0",
          "It replaces sin(q) with a linear Taylor expansion at every half-step",
          "It adds artificial velocity friction proportional to step size Δt at every drift"
        ],
        correctIndex: 0,
        hint: "Look at the highlighted green vertical segment [-2i, 2i] in the Stability panel: Verlet sits right on |R(z)| = 1 along the imaginary axis.",
        explanation:
          "Störmer-Verlet preserves a nearby shadow Hamiltonian H̃ and keeps unit-circle spectral radius |μ| = 1 along [-2i, 2i], preventing both artificial expansion and artificial damping over long rollouts."
      },
      takeaway:
        "Combining symplectic time integration with SE(2)/SE(3) equivariant message passing keeps physical rollouts energy-bounded and frame-invariant.",
      whyExplanation:
        "We compared long-horizon RK4 vs. Störmer-Verlet integration on a stiff oscillator. Unlike RK4's secular energy drift, Störmer-Verlet keeps `|μ| = 1` along `[−2i, +2i]` and preserves a nearby shadow Hamiltonian `H̃` (`T_{k+1} = T_k exp(Δt [V_k])` in `SE(3)` robotics), pairing naturally with `SO(2)`/`SE(3)` equivariant forces.",
      camera: { scale: 1.0, nx: 0.50, ny: 0.50 },
      formalization: {
        label: "Formalize Shadow Hamiltonian & SE(3) Rollouts",
        formula:
          "\\tilde{H} = H + \\Delta t^2 H_2 + \\dots, \\qquad T_{k+1} = T_k \\exp\\!\\big(\\Delta t\\,[\\mathcal{V}_k]\\big) \\in SE(3)",
        note: "Lie-group exponential integration [@lynch2017; @barfoot2017] paired with equivariant graph networks [@pfaff2021] and symplectic splitting [@hairer2006] avoids drift in stiff contact.",
        citations: ["hairer2006", "pfaff2021", "lynch2017", "barfoot2017"]
      }
    }
  ],
  masteryQuiz: [
    {
      id: "lab05-q1-liouville-euler",
      title: "Forward vs Backward Euler Phase Area",
      question:
        "On a frictionless pendulum, what happens to the phase-space patch area ratio A_T / A₀ under Forward Euler versus Backward Euler?",
      options: [
        "Forward Euler shrinks area to zero while Backward Euler inflates it exponentially",
        "Forward Euler inflates area (det J > 1, fake energy gain) while Backward Euler shrinks it (det J < 1, fake damping)",
        "Both preserve area exactly at 1.0000 for any step size Δt < 1",
        "Forward Euler preserves energy exactly while Backward Euler shifts only angle q"
      ],
      correctIndex: 1,
      hint: "Compare the sign of (det J − 1): Forward Euler steps outward along tangents while Backward Euler damps inward.",
      explanation:
        "For linear oscillations, Forward Euler gives Jacobian determinant det J = 1 + ω²Δt² > 1 so phase area spirals outward with fake energy, whereas implicit Backward Euler gives det J = 1 / (1 + ω²Δt²) < 1 so area shrinks like artificial friction.",
      presetPatch: {
        hamiltonian: "pendulum",
        integrator: "forward_euler",
        omega: 1.8,
        dt: 0.28,
        steps: 40,
        rotThetaDeg: 0
      },
      visibleLayers: ["phase"],
      hudIndices: [0, 1]
    },
    {
      id: "lab05-q2-rk4-vs-verlet",
      title: "High Local Accuracy vs Symplectic Structure",
      question:
        "RK4 is 4th-order accurate per step, whereas Störmer-Verlet is only 2nd-order accurate. Why can Störmer-Verlet outperform RK4 over thousands of conservative orbits at moderate Δt?",
      options: [
        "RK4 only works for linear springs and crashes immediately on sin(q)",
        "Verlet computes exact analytical trigonometric solutions at every step",
        "Verlet conserves a nearby shadow Hamiltonian H̃ with bounded oscillation, whereas RK4 is non-symplectic and slowly drifts energy",
        "Verlet uses a smaller time step internally by dividing Δt by 100 automatically"
      ],
      correctIndex: 2,
      hint: "Compare |R(iωΔt)| for RK4 and Verlet along the imaginary axis over many periods.",
      explanation:
        "Local accuracy order measures error over a single step, not long-horizon invariants. Because RK4 is non-symplectic, tiny amplitude errors accumulate monotonically (secular drift) as steps grow into thousands, whereas Störmer-Verlet tracks a nearby shadow Hamiltonian H̃ with bounded O(Δt²) oscillation.",
      presetPatch: {
        hamiltonian: "pendulum",
        integrator: "rk4",
        omega: 2.4,
        dt: 0.44,
        steps: 60,
        rotThetaDeg: 0
      },
      visibleLayers: ["phase", "stability"],
      hudIndices: [0, 1, 2]
    },
    {
      id: "lab05-q3-stability-limit",
      title: "Verlet Imaginary-Axis Step Limit",
      question:
        "Along the imaginary axis (pure oscillation λ = iω), Störmer-Verlet keeps |μ| = 1 inside [−2i, +2i]. What is the largest stable step size Δt for natural frequency ω = 2.0 rad/s?",
      options: [
        "Δt ≤ 0.25 s because |R(z)| ≤ 0.5 is required",
        "Δt ≤ 4.0 s because ω multiplies the imaginary bound 2",
        "Unlimited Δt because Verlet is unconditionally A-stable across the whole complex plane",
        "Δt ≤ 1.0 s because stability requires ωΔt ≤ 2"
      ],
      correctIndex: 3,
      hint: "Set z = iωΔt equal to the green boundary +2i and solve for Δt.",
      explanation:
        "Since z = λΔt = iωΔt must lie inside [−2i, +2i], stability requires ωΔt ≤ 2, or Δt ≤ 2/ω. At ω = 2.0 rad/s, the threshold is Δt ≤ 1.0 s; stepping past it pushes the characteristic roots off the unit circle and causes exponential growth.",
      presetPatch: {
        hamiltonian: "spring",
        integrator: "verlet",
        omega: 2.0,
        dt: 0.34,
        steps: 45,
        rotThetaDeg: 0
      },
      visibleLayers: ["stability"],
      hudIndices: [2]
    },
    {
      id: "lab05-q4-equivariance-def",
      title: "Exact Meaning of SO(2) Equivariance",
      question:
        "If X lists particle positions and R(θ) ∈ SO(2) is a 2D rotation matrix, which condition defines an SO(2)-equivariant force law f?",
      options: [
        "f(R X) = R f(X): rotating input positions rotates every predicted force vector by the same angle θ",
        "f(R X) = f(X): rotating input positions leaves every force arrow pointing in its original fixed compass direction",
        "f(R X) = −f(X): rotating the cluster flips all internal forces backward",
        "f(R X) = 0 whenever θ ≠ 0° so forces vanish outside the training frame"
      ],
      correctIndex: 0,
      hint: "Total energy is invariant (unchanged by rotation), whereas directional force vectors must rotate with the body.",
      explanation:
        "Scalar quantities like energy are invariant (E(RX) = E(X)), while vector outputs like forces and velocities must be equivariant (f(RX) = R f(X)) so they turn rigidly alongside the physical object. Leaving forces fixed in world axes (option B) breaks Newton's laws as soon as the frame rotates.",
      presetPatch: {
        hamiltonian: "pendulum",
        integrator: "verlet",
        omega: 1.8,
        dt: 0.28,
        steps: 45,
        rotThetaDeg: 75
      },
      visibleLayers: ["equiv"],
      hudIndices: [3, 4]
    },
    {
      id: "lab05-q5-pairwise-design",
      title: "Building Equivariance Into Force Models",
      question:
        "Why does computing forces as Σ_j ψ(‖x_j − x_i‖)(x_j − x_i) eliminate rotation error compared to feeding raw (x_i, y_i) coordinates into an MLP?",
      options: [
        "Because summing over neighbors always cancels every vector down to zero",
        "Because scalar distances ‖x_j − x_i‖ stay unchanged under rotation and translation, while multiplying by relative vector (x_j − x_i) rotates linearly with R",
        "Because neural weights automatically invert every rotation matrix during Adam updates",
        "Because subtracting x_i forces all particles onto the positive x-axis"
      ],
      correctIndex: 1,
      hint: "Check how both factors behave when you replace every x_k with R x_k + t.",
      explanation:
        "Under a rigid transform x_k → R x_k + t, the translation t cancels inside (x_j − x_i), the Euclidean length ‖R(x_j − x_i)‖ = ‖x_j − x_i‖ is invariant so the learned weight ψ stays identical, and R factors straight outside the sum: f(RX + t) = R f(X).",
      presetPatch: {
        hamiltonian: "pendulum",
        integrator: "verlet",
        omega: 1.8,
        dt: 0.28,
        steps: 45,
        rotThetaDeg: -90
      },
      visibleLayers: ["equiv"],
      hudIndices: [3, 4]
    }
  ],
  diveDeeper: [
    {
      id: "shadow-hamiltonian",
      title: "Modified (Shadow) Hamiltonian & Backward Error Analysis",
      category: "theory",
      markdown:
        "Symplectic integrators like Störmer-Verlet do not conserve $H(q, p)$ identically; instead, backward error analysis shows they follow the exact flow of a nearby **shadow Hamiltonian** $\\tilde{H} = H + \\Delta t^2 H_2 + \\dots$ [@hairer2006]. Consequently, energy errors remain bounded $O(\\Delta t^2)$ over exponentially long horizons with zero secular drift.",
      formula:
        "p_{n+\\frac{1}{2}} = p_n - \\frac{\\Delta t}{2}\\nabla V(q_n), \\quad q_{n+1} = q_n + \\Delta t\\,M^{-1}p_{n+\\frac{1}{2}}, \\quad \\det J \\equiv 1",
      citations: ["hairer2006"]
    },
    {
      id: "equivariant-mpnn",
      title: "Why Raw-Coordinate MLPs Fail SO(2)/SE(3) Generalization",
      category: "architecture",
      markdown:
        "Feeding absolute coordinates $(x_i, y_i)$ to an MLP memorizes frame orientation. Conditioning edge messages solely on invariant relative distances $\\|\\mathbf{x}_j - \\mathbf{x}_i\\|$ and multiplying by relative displacements $(\\mathbf{x}_j - \\mathbf{x}_i)$ guarantees $f(R\\mathbf{X}+\\mathbf{t}) = R f(\\mathbf{X})$ to floating-point precision [@pfaff2021; @barfoot2017].",
      formula:
        "f_{\\mathrm{eq}}(\\mathbf{X})_i = \\sum_{j \\in \\mathcal{N}(i)} \\psi\\!\\big(\\|\\mathbf{x}_j - \\mathbf{x}_i\\|_2, m_i, m_j\\big)\\,(\\mathbf{x}_j - \\mathbf{x}_i) \\implies f_{\\mathrm{eq}}(R\\mathbf{X}) = R f_{\\mathrm{eq}}(\\mathbf{X})",
      citations: ["pfaff2021", "barfoot2017"]
    },
    {
      id: "lie-group-robotics",
      title: "Screw Theory, Twists & Symplectic Rollouts in Robotics",
      category: "systems",
      markdown:
        "Rigid-body simulators evolve poses $T \\in SE(3)$ and spatial twists $\\mathcal{V} \\in \\mathfrak{se}(3)$ [@lynch2017; @barfoot2017]. Integrating angular momentum in body coordinates via exponential maps $\\exp([\\omega]\\Delta t)$ preserves the $SO(3)$ manifold without quaternion drift, pairing naturally with symplectic contact splitting.",
      formula:
        "T_{k+1} = T_k \\exp\\!\\big(\\Delta t\\,[\\mathcal{V}_k]\\big) \\in SE(3), \\qquad R^\\top R = I,\\;\\det R = +1",
      citations: ["lynch2017", "barfoot2017"]
    }
  ],
  initSim(params) {
    const sim: Lab05Sim = {
      q0: 1.35,
      p0: 0.45,
      lambdaRe: -0.4,
      lambdaIm: 4.5,
      rotThetaDeg: Number(params.rotThetaDeg ?? 42),
      lastParamTheta: Number(params.rotThetaDeg ?? 42),
      playbackT: 0,
      activeLayoutMode: "synthesis",
      res: null as unknown as SymplecticResult,
      lastKey: ""
    };
    ensureResult(sim, params);
    return sim;
  },
  resetSim(sim, params) {
    sim.q0 = 1.35;
    sim.p0 = 0.45;
    sim.lambdaRe = -0.4;
    sim.lambdaIm = 4.5;
    sim.rotThetaDeg = Number(params.rotThetaDeg ?? 42);
    sim.lastParamTheta = sim.rotThetaDeg;
    sim.playbackT = 0;
    sim.lastKey = "";
    ensureResult(sim, params);
  },
  stepSim(sim, dt, params) {
    sim.playbackT = (sim.playbackT + dt * 0.35) % 1;
    ensureResult(sim, params);
  },
  getHud(sim, params) {
    const res = ensureResult(sim, params);
    const integ = getIntegrator(params);
    const areaRatio = res.areaFinal / Math.max(1e-12, res.areaInitial);
    return [
      {
        label: "Quad Area A_T/A₀",
        value: areaRatio.toFixed(4),
        tone: integ === "verlet" ? "green" : areaRatio > 1.05 ? "red" : "amber"
      },
      {
        label: "Max |ΔH|",
        value: res.maxEnergyDrift.toFixed(3),
        tone: res.maxEnergyDrift < 0.12 ? "green" : "orange"
      },
      {
        label: "|R(z)|",
        value: res.amplificationMag.toFixed(3),
        tone: res.isStableZ ? "green" : "red"
      },
      {
        label: "SO(2) Eq Err",
        value: res.equivariance.eqErrorL2.toExponential(1),
        tone: "green"
      },
      {
        label: "Raw MLP Err",
        value: res.equivariance.rawErrorL2.toFixed(3),
        tone: res.equivariance.rawErrorL2 < 0.05 ? "ink" : "orange"
      }
    ];
  },
  getHandles: buildHandles,
  onDrag(handleId, ctx: PointerCtx, sim) {
    const layout = computeLayoutForMode(ctx.safe, sim.activeLayoutMode);
    const dt = Math.max(0.05, Number(ctx.params.dt ?? 0.28));

    if (handleId === "initState") {
      const tx = clamp((ctx.x - layout.phasePlot.x) / layout.phasePlot.w, 0.08, 0.92);
      const ty = 1 - clamp((ctx.y - layout.phasePlot.y) / layout.phasePlot.h, 0.08, 0.92);
      sim.q0 = (tx * 2 - 1) * layout.phasePlot.qLim;
      sim.p0 = (ty * 2 - 1) * layout.phasePlot.pLim;
    } else if (handleId === "eigenZ") {
      const tx = clamp((ctx.x - layout.stabPlot.x) / layout.stabPlot.w, 0, 1);
      const ty = 1 - clamp((ctx.y - layout.stabPlot.y) / layout.stabPlot.h, 0, 1);
      const zRe = layout.stabPlot.reMin + tx * (layout.stabPlot.reMax - layout.stabPlot.reMin);
      const zIm = layout.stabPlot.imMin + ty * (layout.stabPlot.imMax - layout.stabPlot.imMin);
      sim.lambdaRe = zRe / dt;
      sim.lambdaIm = zIm / dt;
    } else if (handleId === "rotAngle") {
      const ang = Math.atan2(-(ctx.y - layout.rotDial.cy), ctx.x - layout.rotDial.cx);
      sim.rotThetaDeg = (ang * 180) / Math.PI;
    }
    ensureResult(sim, ctx.params);
  },
  draw(ctx, safe, state) {
    const res = ensureResult(state.sim, state.params);
    const integ = getIntegrator(state.params);
    const ham = getHamiltonian(state.params);
    const omega = Number(state.params.omega ?? 1.8);
    const accent = integratorAccent(integ);
    const layoutMode = resolveLayoutMode(state);
    state.sim.activeLayoutMode = layoutMode;
    const layout = computeLayoutForMode(safe, layoutMode);
    const showPhase = hasLayer(state, "phase");
    const showStab = hasLayer(state, "stability");
    const showEquiv = hasLayer(state, "equiv");

    // 1. Phase Space Panel
    if (showPhase) {
      const areaRatio = res.areaFinal / Math.max(1e-12, res.areaInitial);
      drawPanelFrame(
        ctx,
        layout.phaseFrame.x,
        layout.phaseFrame.y,
        layout.phaseFrame.w,
        layout.phaseFrame.h,
        `Phase Space (q, p): ${ham === "pendulum" ? "Pendulum" : "Stiff Spring"}`,
        `A_T/A₀=${areaRatio.toFixed(4)} · det J ${integ === "verlet" ? "=1" : integ === "forward_euler" ? ">1" : integ === "backward_euler" ? "<1" : "~1"}`,
        accent
      );
      const pp = layout.phasePlot;
      drawRoundedBox(ctx, pp.x, pp.y, pp.w, pp.h, 8, {
        fill: "#f8fafc",
        stroke: PALETTE.line
      });

      ctx.save();
      ctx.beginPath();
      ctx.rect(pp.x, pp.y, pp.w, pp.h);
      ctx.clip();

      // Axes
      const originP = phaseToPx(pp, 0, 0);
      ctx.strokeStyle = PALETTE.line;
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(pp.x, originP.y);
      ctx.lineTo(pp.x + pp.w, originP.y);
      ctx.moveTo(originP.x, pp.y);
      ctx.lineTo(originP.x, pp.y + pp.h);
      ctx.stroke();

      // Subtle Hamiltonian energy level isolines
      const eInit = hamiltonianEnergy(state.sim.q0, state.sim.p0, omega, ham);
      ctx.strokeStyle = "rgba(100, 116, 139, 0.18)";
      ctx.lineWidth = 1;
      for (const scale of [0.5, 1.0, 1.6]) {
        const targetE = Math.max(0.4, eInit * scale);
        ctx.beginPath();
        let started = false;
        for (let s = 0; s <= 64; s++) {
          const q = -pp.qLim + (s / 64) * 2 * pp.qLim;
          const vq =
            ham === "pendulum"
              ? omega * omega * (1 - Math.cos(q))
              : 0.5 * omega * omega * q * q;
          if (targetE >= vq) {
            const p = Math.sqrt(2 * (targetE - vq));
            const pt = phaseToPx(pp, q, p);
            if (!started) {
              ctx.moveTo(pt.x, pt.y);
              started = true;
            } else {
              ctx.lineTo(pt.x, pt.y);
            }
          } else {
            started = false;
          }
        }
        ctx.stroke();
        ctx.beginPath();
        started = false;
        for (let s = 0; s <= 64; s++) {
          const q = -pp.qLim + (s / 64) * 2 * pp.qLim;
          const vq =
            ham === "pendulum"
              ? omega * omega * (1 - Math.cos(q))
              : 0.5 * omega * omega * q * q;
          if (targetE >= vq) {
            const p = -Math.sqrt(2 * (targetE - vq));
            const pt = phaseToPx(pp, q, p);
            if (!started) {
              ctx.moveTo(pt.x, pt.y);
              started = true;
            } else {
              ctx.lineTo(pt.x, pt.y);
            }
          } else {
            started = false;
          }
        }
        ctx.stroke();
      }

      // Trajectory
      ctx.strokeStyle = accent;
      ctx.lineWidth = 2.0;
      ctx.beginPath();
      res.trajectory.forEach((pt, idx) => {
        const px = phaseToPx(pp, pt.q, pt.p);
        if (idx === 0) ctx.moveTo(px.x, px.y);
        else ctx.lineTo(px.x, px.y);
      });
      ctx.stroke();

      // Intermediate ghost quads
      res.cornerHistory.forEach((quad, qIdx) => {
        const isFirst = qIdx === 0;
        const isLast = qIdx === res.cornerHistory.length - 1;
        ctx.beginPath();
        quad.forEach((c, idx) => {
          const px = phaseToPx(pp, c.q, c.p);
          if (idx === 0) ctx.moveTo(px.x, px.y);
          else ctx.lineTo(px.x, px.y);
        });
        ctx.closePath();
        if (isFirst) {
          ctx.strokeStyle = PALETTE.slate;
          ctx.lineWidth = 1.4;
          ctx.setLineDash([4, 3]);
          ctx.stroke();
          ctx.setLineDash([]);
        } else if (isLast) {
          ctx.fillStyle = `${accent}30`;
          ctx.fill();
          ctx.strokeStyle = accent;
          ctx.lineWidth = 2.2;
          ctx.stroke();
        } else {
          ctx.strokeStyle = `${accent}44`;
          ctx.lineWidth = 1;
          ctx.stroke();
        }
      });

      // Live animated marker along trajectory when playing
      if (state.playing && res.trajectory.length > 1) {
        const idx = Math.floor(state.sim.playbackT * (res.trajectory.length - 1));
        const cur = res.trajectory[idx];
        const cpx = phaseToPx(pp, cur.q, cur.p);
        ctx.fillStyle = accent;
        ctx.beginPath();
        ctx.arc(cpx.x, cpx.y, 4, 0, Math.PI * 2);
        ctx.fill();
      }
      ctx.restore();

      // Axis captions (moved Area badge into panel header so it never covers phase orbits)
      ctx.font = '500 8.5px ui-monospace, SFMono-Regular, Menlo, monospace';
      ctx.fillStyle = PALETTE.mute;
      ctx.textAlign = "center";
      ctx.fillText("q (angle / disp)", pp.x + pp.w * 0.5, pp.y + pp.h + 10);
      ctx.textAlign = "right";
      ctx.fillText("p", pp.x - 5, pp.y + 10);
    }

    // 2. Complex Stability Region Panel
    if (showStab) {
      drawPanelFrame(
        ctx,
        layout.stabFrame.x,
        layout.stabFrame.y,
        layout.stabFrame.w,
        layout.stabFrame.h,
        "Complex Stability Region |R(z)| ≤ 1",
        `|R(z)| = ${res.amplificationMag.toFixed(3)} (${res.isStableZ ? "STABLE" : "UNSTABLE"})`,
        PALETTE.blue
      );
      const sp = layout.stabPlot;
      drawRoundedBox(ctx, sp.x, sp.y, sp.w, sp.h, 8, {
        fill: "#f8fafc",
        stroke: PALETTE.line
      });

      ctx.save();
      ctx.beginPath();
      ctx.rect(sp.x, sp.y, sp.w, sp.h);
      ctx.clip();

      // Rasterize stability region on crisp 48x38 grid
      const nx = 48;
      const ny = 38;
      const cw = sp.w / nx;
      const ch = sp.h / ny;
      for (let j = 0; j < ny; j++) {
        const imZ = sp.imMax - ((j + 0.5) / ny) * (sp.imMax - sp.imMin);
        for (let i = 0; i < nx; i++) {
          const reZ = sp.reMin + ((i + 0.5) / nx) * (sp.reMax - sp.reMin);
          const mag = evalStabilityAmplification(reZ, imZ, integ);
          if (mag <= 1.001) {
            ctx.fillStyle = `${accent}30`;
            ctx.fillRect(sp.x + i * cw, sp.y + j * ch, cw + 0.6, ch + 0.6);
          }
        }
      }

      // For Verlet highlight exact imaginary-axis stability segment [-2i, +2i]
      if (integ === "verlet") {
        const top2i = stabToPx(sp, 0, 2);
        const bot2i = stabToPx(sp, 0, -2);
        ctx.strokeStyle = PALETTE.green;
        ctx.lineWidth = 4;
        ctx.beginPath();
        ctx.moveTo(top2i.x, top2i.y);
        ctx.lineTo(bot2i.x, bot2i.y);
        ctx.stroke();
      }

      // Complex axes
      const origZ = stabToPx(sp, 0, 0);
      ctx.strokeStyle = PALETTE.slate;
      ctx.lineWidth = 1;
      ctx.setLineDash([3, 3]);
      ctx.beginPath();
      ctx.moveTo(sp.x, origZ.y);
      ctx.lineTo(sp.x + sp.w, origZ.y);
      ctx.moveTo(origZ.x, sp.y);
      ctx.lineTo(origZ.x, sp.y + sp.h);
      ctx.stroke();
      ctx.setLineDash([]);
      ctx.restore();

      ctx.font = '500 9px ui-monospace, SFMono-Regular, Menlo, monospace';
      ctx.fillStyle = PALETTE.mute;
      ctx.textAlign = "center";
      ctx.fillText("Re(z = λΔt)", sp.x + sp.w * 0.5, sp.y + sp.h + 10);
      ctx.textAlign = "right";
      ctx.fillText("Im", sp.x - 6, sp.y + 10);
    }

    // 3. Bottom (or Full-Screen) Panel: SO(2) Equivariant Kernel vs Raw MLP
    if (showEquiv) {
      const eq = res.equivariance;
      drawPanelFrame(
        ctx,
        layout.eqFrame.x,
        layout.eqFrame.y,
        layout.eqFrame.w,
        layout.eqFrame.h,
        "SE(2) / SO(2) Rotation Equivariance: Pairwise Kernel vs Raw-Coordinate MLP",
        `||f_eq(RX)−Rf_eq(X)|| = ${eq.eqErrorL2.toExponential(1)} · ||f_raw(RX)−Rf_raw(X)|| = ${eq.rawErrorL2.toFixed(3)}`,
        PALETTE.green
      );

      const drawStencil = (
        cx: number,
        cy: number,
        scale: number,
        nodes: { x: number; y: number; mass: number }[],
        fGreen: { x: number; y: number }[],
        fOrange: { x: number; y: number }[] | null,
        caption: string
      ) => {
        ctx.save();
        ctx.strokeStyle = PALETTE.line;
        ctx.lineWidth = 1;
        for (let i = 0; i < nodes.length; i++) {
          for (let j = i + 1; j < nodes.length; j++) {
            ctx.beginPath();
            ctx.moveTo(cx + nodes[i].x * scale, cy - nodes[i].y * scale);
            ctx.lineTo(cx + nodes[j].x * scale, cy - nodes[j].y * scale);
            ctx.stroke();
          }
        }
        for (let i = 0; i < nodes.length; i++) {
          const px = cx + nodes[i].x * scale;
          const py = cy - nodes[i].y * scale;
          drawArrow(
            ctx,
            px,
            py,
            px + fGreen[i].x * scale * 0.28,
            py - fGreen[i].y * scale * 0.28,
            { color: PALETTE.green, lineWidth: 2, headLen: 5.5 }
          );
          if (fOrange) {
            drawArrow(
              ctx,
              px,
              py,
              px + fOrange[i].x * scale * 0.35,
              py - fOrange[i].y * scale * 0.35,
              { color: PALETTE.orange, lineWidth: 1.7, headLen: 5, dash: [3, 2] }
            );
          }
          ctx.fillStyle = PALETTE.ink;
          ctx.beginPath();
          ctx.arc(px, py, 3.2, 0, Math.PI * 2);
          ctx.fill();
        }
        ctx.restore();
        drawPillLabel(ctx, caption, cx, layout.eqFrame.y + layout.eqFrame.h - 16, {
          color: PALETTE.sub,
          font: '600 9.5px ui-monospace, SFMono-Regular, Menlo, monospace',
          maxWidth: Math.max(96, layout.eqFrame.w * 0.44),
          bounds: { x: layout.eqFrame.x, w: layout.eqFrame.w }
        });
      };

      drawStencil(
        layout.eqLeftCenter.x,
        layout.eqLeftCenter.y,
        layout.eqLeftCenter.scale,
        eq.nodes,
        eq.eqForceBase,
        eq.rawForceBase,
        layout.eqFrame.w < 460 ? "Ref θ=0°" : "Reference Frame θ = 0°"
      );

      drawStencil(
        layout.eqRightCenter.x,
        layout.eqRightCenter.y,
        layout.eqRightCenter.scale,
        eq.rotatedNodes,
        eq.eqForceRotatedInput,
        eq.rawForceRotatedInput,
        layout.eqFrame.w < 540
          ? `Rot θ=${Math.round(eq.thetaDeg)}°`
          : `Rotated Frame θ = ${Math.round(eq.thetaDeg)}° (Green=Equiv, Orange=Raw MLP)`
      );

      // Rotation dial circle + clear "Drag θ" label
      ctx.save();
      ctx.strokeStyle = PALETTE.line;
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.arc(layout.rotDial.cx, layout.rotDial.cy, layout.rotDial.r, 0, Math.PI * 2);
      ctx.stroke();
      const rad = (eq.thetaDeg * Math.PI) / 180;
      ctx.strokeStyle = PALETTE.purple;
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(layout.rotDial.cx, layout.rotDial.cy);
      ctx.lineTo(
        layout.rotDial.cx + Math.cos(rad) * layout.rotDial.r,
        layout.rotDial.cy - Math.sin(rad) * layout.rotDial.r
      );
      ctx.stroke();
      ctx.font = '600 8.5px ui-monospace, SFMono-Regular, Menlo, monospace';
      ctx.fillStyle = PALETTE.purple;
      ctx.textAlign = "center";
      ctx.fillText("Drag θ", layout.rotDial.cx, layout.rotDial.cy + layout.rotDial.r + 12);
      ctx.restore();
    }

    // Handles with bounds clamping
    const handles = buildHandles(safe, state);
    for (const h of handles) {
      const hAccent =
        h.id === "initState"
          ? accent
          : h.id === "eigenZ"
          ? PALETTE.blue
          : PALETTE.purple;
      const hBounds =
        h.id === "initState"
          ? layout.phaseFrame
          : h.id === "eigenZ"
          ? layout.stabFrame
          : layout.eqFrame;
      drawDragHandle(ctx, h, {
        accent: hAccent,
        hovered: state.hoveredHandle === h.id,
        active: state.activeHandle === h.id,
        bounds: hBounds
      });
    }
  },
  Inspector: Lab05Inspector
};
