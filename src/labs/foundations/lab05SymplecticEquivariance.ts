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
      title: "1. Watching a Frictionless Pendulum Move in Phase Space",
      body: "Imagine a heavy brass pendulum swinging inside a vacuum chamber with zero air drag and frictionless bearings. Once you release it, the bob trades height for speed and speed back for height forever without losing a single joule of energy. The plot on screen captures that motion in **phase space**, a map whose horizontal axis $q$ is the pendulum angle in radians (negative means left, positive means right) and whose vertical axis $p$ is angular momentum (how fast and in which direction the bob swings).\n\nEvery single dot $(q, p)$ on this map represents one complete snapshot of motion. Classical mechanics derives these equations from the **Lagrangian** $L = T - V$ (kinetic motion energy minus potential height energy) and recasts them into total **Hamiltonian energy** $H = T + V$. The faint gray ovals are constant-energy contours where $H$ stays fixed. Because a real frictionless pendulum loops around one closed gray oval forever, any computer simulation that drifts off that oval exposes a numerical solver artifact rather than real physics.",
      callout:
        "One point $(q, p)$ captures both angle and speed; a closed gray oval marks constant total energy $H$ in real frictionless motion.",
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
      title: "2. Liouville Area and Why Naive Time Steppers Invent Energy",
      body: "Slide 1 tracked one pendulum state around a closed energy oval. Now ask what happens when we launch a whole tiny rectangle of nearby starting states at the same instant. On screen, the dashed gray rectangle marks that initial patch with area $A_0$ at time $t = 0$. Faint ghost outlines show how the patch travels at intermediate ticks until it lands on the filled final box with area $A_T$ at horizon time $t = T$.\n\nIn real frictionless physics, **Liouville's theorem** guarantees that the flow can stretch and **shear** this patch like sliding a deck of playing cards sideways, yet its total area must never grow or shrink, keeping the area ratio $A_T / A_0 = 1.0000$. Look at the red path and swollen red box produced by **Forward Euler** on screen right now. Because each discrete step shoots straight along the old tangent direction, its one-step Jacobian area multiplier $\\det J$ exceeds `1`. That outward spiral and rising energy is strictly a **numerical time-stepping artifact**, not real physical energy creation. Next, we compare four classic time steppers to see which ones respect this area law.",
      callout:
        "A swelling red box ($A_T / A_0 > 1$) is artificial numerical energy growth; true frictionless flow shears area while locking $A_T / A_0 = 1.0000$.",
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
      title: "3. Four Time Steppers: Fwd Euler, Bwd Euler, RK4 & Störmer-Verlet",
      body: "Slide 2 showed Forward Euler inflating phase-space area and inventing fake energy. What happens if we switch to other standard integrators on a frictionless spring orbit? On screen right now, amber **Backward Euler** spirals steadily inward toward rest, shrinking the amber box so $A_T / A_0 < 1$. Even though the spring has zero real friction, Backward Euler drains energy through artificial numerical damping.\n\nPhysics engines choose among four classic steppers with very different geometry. **Forward Euler** marches along the current slope and inflates area ($\\det J = 1 + \\omega^2 \\Delta t^2 > 1$ for natural frequency $\\omega$ and step size $\\Delta t$). **Backward Euler** solves an implicit equation at the future slope, which prevents blowup at the cost of shrinking area ($\\det J < 1$). Fourth-order **Runge-Kutta (RK4)** blends four slope evaluations per tick for sharp short-term accuracy, yet it still is not area-preserving over long horizons. **Störmer-Verlet** alternates momentum kicks and position drifts, which are pure area-preserving shears that lock $\\det J = 1$ exactly. Next, we look beyond area to step-size limits and rotation symmetry.",
      callout:
        "Amber Backward Euler spirals inward on the frictionless spring ($A_T / A_0 < 1$), exposing artificial numerical damping.",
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
      kicker: "Structural Pillars",
      title: "4. Beyond Area: Step-Size Stability and Frame Rotation Symmetry",
      body: "Slides 1 through 3 focused on the left phase-space panel and how integrators treat energy and area $A_T / A_0$. Reliable mechanics requires two more geometric checks. A second panel has now opened on the right: the **complex stability map**. Its horizontal axis shows real decay or growth rates $\\mathrm{Re}(z)$ and its vertical axis shows pure oscillation rates $\\mathrm{Im}(z)$, where $z = \\lambda \\Delta t$ multiplies a vibration mode's rate $\\lambda$ by step size $\\Delta t$. The bright green vertical bar along $[-2i, +2i]$ marks where Störmer-Verlet stays neutrally stable without blowing up or decaying.\n\nIn the guided steps ahead, you will test all three structural pillars in sequence. Step 1 tests Liouville area conservation across time steppers. Step 2 probes this complex stability map to see how excessive step sizes trigger exponential blowup. Step 3 shifts to **spatial rotation symmetry** ($SO(2)$ equivariance), checking that internal forces rotate rigidly with the coordinate frame. Step 4 unites all three views over long horizons.",
      callout:
        "The bright green vertical bar $[-2i, +2i]$ on the right shows the exact pure-oscillation step sizes where Störmer-Verlet stays neutrally stable.",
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
      body: "Let us test Liouville's area law directly on the nonlinear pendulum. The dashed gray rectangle marks a patch of nearby initial angles and momenta with area $A_0$ at $t = 0$, and the filled box shows where those four corners land after `40` discrete steps with area $A_T$. Right now, **Forward Euler** marches straight along each old tangent so its one-step Jacobian determinant exceeds `1`, inflating the red patch outward and inventing fake energy.\n\nCycle through the four **Time Integrator** choices and compare the `Quad Area A_T/A₀` readout and `Max |ΔH|` energy drift. You can also drag the initial state handle $(q_0, p_0)$ to test wider, more nonlinear swings. Notice which method inflates the patch, which method shrinks it like hidden friction, and which symplectic method locks phase-space area exactly while keeping energy bounded.",
      tryPrompt:
        "Compare the four time-stepping methods on the pendulum and select the one that preserves exact phase-space area $A_T / A_0 = 1.0000$ without energy inflation or damping.",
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
        prompt:
          "Choose the symplectic time integrator that locks the Liouville area ratio $A_T / A_0$ to exactly `1.0000`.",
        hint: "Watch how the filled final patch changes across the four integrators: Forward Euler swells it, Backward Euler shrinks it, and only the kick-drift-kick symplectic method preserves exact area.",
        check: (_sim, params) => String(params.integrator ?? "forward_euler") === "verlet",
        progressText: (sim, params) => {
          const res = ensureResult(sim, params);
          const ratio = res.areaFinal / Math.max(1e-12, res.areaInitial);
          return `Integrator=${String(params.integrator ?? "forward_euler")} · A_T/A₀=${ratio.toFixed(4)}`;
        },
        insight:
          "Störmer-Verlet composes alternating momentum kicks and position drifts whose Jacobian determinants equal `1`, preserving phase-space volume exactly."
      },
      microCheck: {
        question:
          "A frictionless pendulum is simulated with Backward Euler and its swing amplitude steadily shrinks toward zero. What caused the pendulum to slow down?",
        options: [
          "Real gravitational potential energy vanishes over long times in nonlinear pendulums.",
          "Backward Euler shrinks phase-space area on every step ($\\det J < 1$), introducing artificial numerical damping even with zero physical friction.",
          "Liouville's theorem requires phase-space patches to collapse to a point as $t \\to \\infty$.",
          "The pendulum crossed the top dead-center unstable equilibrium and reversed gravity."
        ],
        correctIndex: 1,
        hint: "Separate real physical friction from how an implicit backward-slope update scales the Jacobian determinant.",
        explanation:
          "A frictionless pendulum conserves energy and phase-space area forever. Backward Euler's inward spiral is a numerical discretization artifact caused by its contracting Jacobian ($\\det J < 1$), which acts like fake viscosity."
      },
      takeaway:
        "Symplectic integrators preserve phase-space area exactly ($\\det J = 1$) and keep conservative energy bounded without artificial damping.",
      whyExplanation:
        "You just verified Liouville's conservation law numerically on a nonlinear pendulum. Because Störmer-Verlet splits each step into alternating momentum kicks and position drifts, every substep is a unit-determinant shear map. Multiplying shears keeps the total Jacobian determinant fixed at `1`, stopping both Forward Euler's fake energy growth and Backward Euler's fake friction.",
      camera: { scale: 1.10, nx: 0.50, ny: 0.50 },
      formalization: {
        label: "Formalize Liouville Area & Störmer-Verlet",
        formula:
          "\\det\\!\\left(\\frac{\\partial(q_{n+1}, p_{n+1})}{\\partial(q_n, p_n)}\\right) = 1, \\qquad p_{n+1/2} = p_n - \\frac{\\Delta t}{2}\\nabla V(q_n)",
        note: "On a linear spring, Forward Euler expands area with $\\det J = 1 + \\omega^2\\Delta t^2 > 1$ and Backward Euler contracts area with $\\det J < 1$, whereas Störmer-Verlet locks $\\det J = 1$ exactly.",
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
          title: "Testing Step-Size Blowup on the Complex z-Plane",
          body: "Step 1 showed how each integrator treats phase-space area at a safe step size. Even an accurate method can explode if the step size $\\Delta t$ is too large for a fast vibration. To measure that limit cleanly, numerical analysts linearize any oscillating or decaying mode into the scalar test equation $\\dot{y} = \\lambda y$. Here the real part $\\mathrm{Re}(\\lambda) < 0$ represents physical damping, while the imaginary part $\\mathrm{Im}(\\lambda) = \\omega$ represents oscillation speed in radians per second.\n\nMultiplying the mode rate by step size creates one dimensionless complex number $z = \\lambda \\Delta t$. Each discrete tick multiplies the amplitude by the **amplification factor** $R(z)$, so $y_{n+1} = R(z) y_n$. Errors stay bounded only when $|R(z)| \\le 1$, shown as the shaded footprint on the right panel. Note how the two panels work: dragging the blue $z$ handle probes a standalone test mode on the right chart independently of the left spring, whereas moving the $\\Delta t$ or $\\omega$ sliders shifts both panels together.",
          callout:
            "The shaded footprint marks every $z = \\lambda\\Delta t$ with $|R(z)| \\le 1$; outside that boundary, errors multiply by more than `1` on every step.",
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
      body: "Now test linear step-size stability directly on the right complex plane using **RK4**. The shaded blue lobe encloses every scaled eigenvalue $z = \\lambda \\Delta t$ whose one-step amplification factor satisfies $|R(z)| \\le 1$. Inside this region, a damped or oscillatory mode remains bounded; outside it, each step multiplies the state magnitude by $|R(z)| > 1$ and triggers exponential blowup.\n\nUse the standalone blue $z$ probe handle on the right chart (or adjust **Step Size** $\\Delta t$ and **Natural Freq** $\\omega$) to explore where the stability boundary sits. Find a regime where the RK4 integrator crosses out of its safe footprint and becomes linearly unstable, then watch how the `|R(z)|` readout changes as you move farther from the origin.",
      tryPrompt:
        "Probe the complex $z$-plane (or tune step size and oscillation frequency) to push the test mode into RK4's linearly unstable blowup regime.",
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
        prompt:
          "Drive the scaled test mode $z = \\lambda \\Delta t$ into an unstable regime where errors amplify on every time step.",
        hint: "Drag the blue $z$ probe beyond the edge of the shaded blue RK4 stability contour, or raise step size $\\Delta t$ and natural frequency $\\omega$, until $|R(z)|$ exceeds `1.0`.",
        check: (sim, params) => !ensureResult(sim, params).isStableZ,
        progressText: (sim, params) => {
          const res = ensureResult(sim, params);
          return `|R(z)| = ${res.amplificationMag.toFixed(3)} (${res.isStableZ ? "stable ≤ 1" : "UNSTABLE > 1 ✓"})`;
        },
        insight:
          "Leaving the shaded $|R(z)| = 1$ contour pushes the per-step multiplier above `1`, causing rapid exponential blowup."
      },
      takeaway:
        "Linear numerical stability requires every scaled mode $z = \\lambda \\Delta t$ to stay inside the integrator's $|R(z)| \\le 1$ stability region.",
      whyExplanation:
        "You just located the sharp boundary between stable integration and exponential explosion. Because discrete stepping multiplies a mode by $R(z)^n$ after $n$ ticks, even a tiny step past $|R(z)| = 1$ makes errors compound geometrically. That is why stiff springs with large $\\omega$ force explicit solvers like RK4 to take tiny time steps $\\Delta t$.",
      camera: { scale: 1.12, nx: 0.72, ny: 0.48 },
      formalization: {
        label: "Formalize Stability Amplification Factor R(z)",
        formula:
          "y_{n+1} = R(z)\\,y_n, \\qquad z = \\lambda\\,\\Delta t \\in \\mathbb{C}, \\qquad |R(z)| \\le 1",
        note: "Forward Euler is stable only inside the disk $|1+z| \\le 1$ (missing the imaginary axis), Backward Euler stabilizes the entire left half-plane, and Verlet stays neutrally stable along $[-2i, 2i]$.",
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
          title: "Spatial Symmetry: Internal Forces Must Rotate With the Body",
          body: "Steps 1 and 2 examined how physics behaves across time (area preservation and step-size stability). Now we turn to symmetry across space. Newton's laws work identically no matter which way you point your compass: rotating an isolated cluster of interacting particles by an angle $\\theta$ cannot change its scalar energy and must rotate every internal force vector by that exact same angle $\\theta$.\n\nMathematically, 2D rotations form the **special orthogonal group** $SO(2)$, represented by $2 \\times 2$ rotation matrices $R(\\theta)$. Adding 2D translations produces the planar rigid-motion group $SE(2)$, and extending to 3D rotations plus shifts gives $SE(3)$, the everyday pose group of robotics. A force law $f$ is $SO(2)$ **equivariant** when rotating inputs rotates outputs identically: $f(R X) = R f(X)$. Building forces from invariant pairwise distances $\\|\\mathbf{x}_j - \\mathbf{x}_i\\|$ multiplied by relative displacement vectors $(\\mathbf{x}_j - \\mathbf{x}_i)$ satisfies this symmetry by construction.",
          callout:
            "Empty space has no preferred compass axis: scalar energy is invariant ($E(RX)=E(X)$) while vector forces are equivariant ($f(RX)=R f(X)$).",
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
          title: "Reading the Reference Frame vs. Rotated Frame & Raw MLP Error",
          body: "Look at the two particle clusters drawn on screen right now. The left cluster sits in the **reference frame** at $\\theta = 0^\\circ$. The right cluster is the exact same physical object turned by angle $\\theta$ via a pure $SO(2)$ rotation with no shift. On every particle, solid **green** arrows show forces predicted by the pairwise relative-vector kernel, while dashed **orange** arrows show forces predicted by a **raw-coordinate MLP** (a standard neural network fed absolute $(x, y)$ coordinates).\n\nNotice how the dashed orange arrows already distort once $\\theta$ turns away from zero. That distortion is purely a coordinate-representation artifact: because the raw MLP memorized specific $(x, y)$ axes rather than relative geometry, it breaks Newton's rotational symmetry. The panel header and HUD compare the two equivariance errors $\\|f(RX) - R f(X)\\|$ directly (`SO(2) Eq Err` vs `Raw MLP Err`). Next, you will spin the frame yourself to test this gap.",
          callout:
            "Green pairwise-vector arrows stay exact to machine precision (~$10^{-16}$) at every angle, whereas dashed orange raw-MLP arrows twist incorrectly.",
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
      body: "Right now both particle clusters sit aligned at $\\theta = 0^\\circ$, so the raw-coordinate MLP error looks deceptively small. Physical simulators and learned force models must remain accurate no matter how a robot, molecule, or bridge rotates in space, obeying $f(RX) = R f(X)$ across every orientation.\n\nUse the purple rotation dial on the right or the **Frame Rotation** slider to turn the particle cluster well away from its reference orientation. Watch how the solid green arrows from the pairwise relative-vector kernel rotate rigidly with the cluster (`SO(2) Eq Err` near $10^{-16}$), while the dashed orange arrows from the raw-coordinate MLP warp and drive `Raw MLP Err` sharply upward.",
      tryPrompt:
        "Turn the particle cluster far away from its zero-degree reference frame to expose how badly the raw-coordinate MLP violates rotational symmetry while the pairwise kernel stays exact.",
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
        prompt:
          "Rotate the cluster by a large angle away from the reference frame to contrast exact $SO(2)$ equivariance against raw-coordinate MLP failure.",
        hint: "Spin the purple rotation dial or move the Frame Rotation slider well away from `0°` (at least a sixth of a full turn in either direction) and compare the green and orange arrows.",
        check: (sim, params) =>
          Math.abs(ensureResult(sim, params).equivariance.thetaDeg) >= 60,
        progressText: (sim, params) => {
          const eq = ensureResult(sim, params).equivariance;
          return `|θ|=${Math.abs(Math.round(eq.thetaDeg))}° · Eq=${eq.eqErrorL2.toExponential(0)} vs Raw=${eq.rawErrorL2.toFixed(2)}`;
        },
        insight:
          "Weighting relative vectors $(x_j - x_i)$ by invariant distances $\\|x_j - x_i\\|$ guarantees exact $SO(2)$ equivariance at every angle."
      },
      takeaway:
        "Pairwise relative-vector laws enforce exact $SO(2)$ rotation equivariance by construction, whereas raw coordinate MLPs break whenever the frame turns.",
      whyExplanation:
        "Spinning the cluster far from its training orientation exposed why coordinate architecture matters. Because Euclidean distances $\\|\\mathbf{x}_j - \\mathbf{x}_i\\|$ never change under rotation and relative vectors $(\\mathbf{x}_j - \\mathbf{x}_i)$ rotate linearly with $R(\\theta)$, the matrix $R$ factors cleanly outside the sum. A raw $(x, y)$ MLP lacks that algebraic structure, so its predicted forces drift off physically valid directions.",
      camera: { scale: 1.10, nx: 0.54, ny: 0.50 },
      formalization: {
        label: "Formalize Pairwise SO(2) Equivariance",
        formula:
          "f_{\\mathrm{eq}}(\\mathbf{X})_i = \\sum_j \\psi(\\|\\mathbf{x}_j - \\mathbf{x}_i\\|)(\\mathbf{x}_j - \\mathbf{x}_i) \\implies f_{\\mathrm{eq}}(R\\mathbf{X}) = R\\,f_{\\mathrm{eq}}(\\mathbf{X})",
        note: "Pairwise scalar weights depend only on rotation-invariant distances, so multiplying by relative displacements forces the output vector to transform linearly under every $R(\\theta) \\in SO(2)$.",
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
          title: "Shadow Hamiltonians and Why 2nd-Order Verlet Beats 4th-Order RK4",
          body: "Steps 1 through 3 examined Liouville area, complex stability $R(z)$, and $SO(2)$ rotation symmetry separately. Now all three panels run together on a long stiff-spring rollout. Here is a classic puzzle of computational physics: **RK4** is 4th-order accurate on a single step, whereas **Störmer-Verlet** is only 2nd-order accurate. Why does Verlet still win over hundreds or thousands of frictionless orbits?\n\nLook at the imaginary axis ($z = i\\omega\\Delta t$) on the right stability map. For pure oscillations, RK4 has $|R(i\\omega\\Delta t)| < 1$ slightly inside the boundary, so every tick chips away a tiny fraction of amplitude. Over many steps, those tiny one-way losses add up into steady **secular drift**, spiraling the blue orbit inward. By contrast, Störmer-Verlet keeps its two-step characteristic roots strictly on the unit circle ($|\\mu| = 1$) along the green segment $[-2i, +2i]$ whenever $\\omega \\Delta t \\le 2$. Backward error analysis proves Verlet exactly conserves a nearby **shadow Hamiltonian** $\\tilde{H} = H + \\Delta t^2 H_2 + \\dots$, keeping energy oscillations bounded forever.",
          callout:
            "Local order measures one-step error, not long-horizon invariants: RK4 slowly leaks energy on pure oscillations while Verlet tracks a conserved shadow Hamiltonian.",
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
      body: "All three structural panels are now live together on a long stiff-spring simulation at large step size $\\Delta t = 0.44\\text{ s}$. Under **RK4**, notice how the blue trajectory spirals slowly inward and `Quad Area A_T/A₀` falls below `1.0` even though the spring has zero real friction. Because RK4 is non-symplectic, its small one-step damping compounds over a long horizon.\n\nKeep the integration horizon long enough to make gradual energy drift unmistakable, and switch the **Time Integrator** to the structure-preserving method that eliminates secular inward drift. Compare the `Quad Area A_T/A₀` ratio, the `Max |ΔH|` energy drift curve, and the green $[-2i, +2i]$ stability segment while verifying that the bottom $SO(2)$ rotation panel remains exact.",
      tryPrompt:
        "Maintain a long simulation horizon and switch to the symplectic integrator that stops RK4's inward energy spiral and locks Liouville area.",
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
        prompt:
          "Over a long horizon, eliminate RK4's secular inward energy drain by switching to the symplectic integrator that locks phase-space area.",
        hint: "Keep Horizon Steps in the long-rollout range (around its starting value) and select Störmer-Verlet so the orbit stays on a closed shadow-energy loop.",
        check: (_sim, params) =>
          String(params.integrator ?? "rk4") === "verlet" &&
          Number(params.steps ?? 100) >= 80,
        progressText: (sim, params) => {
          const res = ensureResult(sim, params);
          return `Integ=${String(params.integrator ?? "rk4")} · Max |ΔH|=${res.maxEnergyDrift.toFixed(3)} · Steps=${Math.round(Number(params.steps ?? 100))}`;
        },
        insight:
          "Störmer-Verlet conserves a nearby shadow Hamiltonian $\\tilde{H}$ with $|\\mu| = 1$ along $[-2i, +2i]$, preventing secular energy decay."
      },
      microCheck: {
        question:
          "For conservative oscillatory physics ($\\lambda = i\\omega$), why does Störmer-Verlet avoid the long-horizon energy drift seen in Forward Euler, Backward Euler, and RK4?",
        options: [
          "Its symplectic Jacobian satisfies $\\det J = 1$ and its two-step roots stay on the unit circle $|\\mu| = 1$ for $\\omega\\Delta t \\le 2$, conserving a nearby shadow Hamiltonian.",
          "It runs an implicit Newton solver that forces kinetic energy down to zero as $\\Delta t \\to 0$.",
          "It replaces $\\sin(q)$ with a constant force at every half-step.",
          "It adds compensating velocity friction proportional to $\\Delta t$ at every position update."
        ],
        correctIndex: 0,
        hint: "Look at the bright green vertical segment $[-2i, +2i]$ in the Stability panel: Verlet sits right on unit amplification along the imaginary axis.",
        explanation:
          "Störmer-Verlet preserves phase-space area ($\\det J = 1$) and follows the exact trajectory of a nearby shadow Hamiltonian $\\tilde{H} = H + \\Delta t^2 H_2 + \\dots$, keeping energy errors small and oscillatory rather than drifting monotonically."
      },
      takeaway:
        "Pairing symplectic time integration with $SE(2)/SE(3)$ equivariant force laws keeps long physical rollouts both energy-bounded and frame-consistent.",
      whyExplanation:
        "Switching from 4th-order RK4 to 2nd-order Störmer-Verlet on a long horizon demonstrates the power of geometric structure over raw local order. Instead of leaking energy on every oscillation cycle, Verlet stays locked onto a nearby shadow Hamiltonian with $|\\mu| = 1$ on $[-2i, +2i]$. In 3D robotics, pairing this symplectic mindset with Lie-group pose updates $T_{k+1} = T_k \\exp(\\Delta t [\\mathcal{V}_k])$ and equivariant force networks prevents both energy and orientation drift.",
      camera: { scale: 1.0, nx: 0.50, ny: 0.50 },
      formalization: {
        label: "Formalize Shadow Hamiltonian & SE(3) Rollouts",
        formula:
          "\\tilde{H} = H + \\Delta t^2 H_2 + \\dots, \\qquad T_{k+1} = T_k \\exp\\!\\big(\\Delta t\\,[\\mathcal{V}_k]\\big) \\in SE(3)",
        note: "Symplectic splitting preserves a nearby shadow Hamiltonian over exponentially long horizons, while Lie-group exponential integration keeps rigid-body poses strictly on $SE(3)$.",
        citations: ["hairer2006", "pfaff2021", "lynch2017", "barfoot2017"]
      }
    }
  ],
  masteryQuiz: [
    {
      id: "lab05-q1-liouville-euler",
      title: "Forward vs Backward Euler Phase Area",
      question:
        "You simulate a frictionless spring oscillator with Forward Euler and then with Backward Euler. How does the phase-space patch area ratio $A_T / A_0$ behave in each case?",
      options: [
        "Forward Euler shrinks area toward zero while Backward Euler inflates it exponentially.",
        "Forward Euler inflates area ($\\det J > 1$, artificial energy gain) while Backward Euler shrinks it ($\\det J < 1$, artificial damping).",
        "Both integrators lock $A_T / A_0 = 1.0000$ whenever $\\Delta t < 1$.",
        "Forward Euler conserves total energy exactly while Backward Euler only shifts the angle $q$."
      ],
      correctIndex: 1,
      hint: "Compare whether each method steps outward along the old tangent or damps inward toward the origin.",
      explanation:
        "On a linear oscillator, Forward Euler has Jacobian determinant $\\det J = 1 + \\omega^2\\Delta t^2 > 1$, spiraling outward with fake energy. Implicit Backward Euler has $\\det J = 1 / (1 + \\omega^2\\Delta t^2) < 1$, shrinking area and draining energy like hidden friction.",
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
        "An engineer simulates `10,000` planetary orbits at moderate step size $\\Delta t$. Why can 2nd-order Störmer-Verlet keep orbital energy far more faithful than 4th-order RK4?",
      options: [
        "RK4 is restricted to linear springs and crashes immediately on nonlinear forces.",
        "Störmer-Verlet computes closed-form analytical solutions with zero error at every step.",
        "Störmer-Verlet is symplectic and conserves a nearby shadow Hamiltonian $\\tilde{H}$ with bounded oscillations, whereas non-symplectic RK4 accumulates one-way secular energy drift.",
        "Störmer-Verlet automatically subdivides every time step into `100` hidden substeps."
      ],
      correctIndex: 2,
      hint: "Contrast single-step truncation order against long-term conservation of geometric invariants.",
      explanation:
        "Local accuracy order governs single-step error, not long-horizon invariants. Because RK4 is non-symplectic, small one-way amplitude losses along the imaginary axis accumulate steadily into secular drift, whereas Störmer-Verlet tracks a conserved shadow Hamiltonian $\\tilde{H}$ with bounded $O(\\Delta t^2)$ oscillations.",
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
        "For pure frictionless oscillation ($\\lambda = i\\omega$), Störmer-Verlet stays neutrally stable with $|\\mu| = 1$ along the segment $[-2i, +2i]$. What is the largest stable step size $\\Delta t$ for a spring with natural frequency $\\omega = 2.0\\text{ rad/s}$?",
      options: [
        "$\\Delta t \\le 0.25\\text{ s}$ because stability requires $|R(z)| \\le 0.5$.",
        "$\\Delta t \\le 4.0\\text{ s}$ because $\\omega$ multiplies the imaginary bound `2`.",
        "Any arbitrarily large $\\Delta t$ because Verlet is unconditionally A-stable across the entire complex plane.",
        "$\\Delta t \\le 1.0\\text{ s}$ because stability requires $\\omega \\Delta t \\le 2$."
      ],
      correctIndex: 3,
      hint: "Set the scaled eigenvalue $z = i\\omega\\Delta t$ equal to the upper endpoint $+2i$ of the green segment and solve for $\\Delta t$.",
      explanation:
        "Staying inside $[-2i, +2i]$ requires $|\\omega \\Delta t| \\le 2$, so $\\Delta t \\le 2 / \\omega$. When $\\omega = 2.0\\text{ rad/s}$, the stability ceiling is $\\Delta t \\le 1.0\\text{ s}$; exceeding it pushes a root off the unit circle and triggers exponential growth.",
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
      title: "Invariance vs. SO(2) Equivariance",
      question:
        "If $\\mathbf{X}$ lists particle positions in 2D and $R(\\theta) \\in SO(2)$ rotates the coordinate frame by angle $\\theta$, which condition must a physically valid internal force law $f$ obey?",
      options: [
        "$f(R\\mathbf{X}) = R\\,f(\\mathbf{X})$: rotating the particle positions rotates every predicted force vector by the same angle $\\theta$.",
        "$f(R\\mathbf{X}) = f(\\mathbf{X})$: rotating the particle positions leaves every force arrow pointing in its original world compass direction.",
        "$f(R\\mathbf{X}) = -f(\\mathbf{X})$: rotating the cluster reverses every internal force vector.",
        "$f(R\\mathbf{X}) = 0$ whenever $\\theta \\neq 0^\\circ$ so forces vanish outside the training frame."
      ],
      correctIndex: 0,
      hint: "Distinguish scalar quantities like energy (which stay unchanged) from directional vectors like force (which must turn with the object).",
      explanation:
        "Scalars such as total energy are rotation-invariant ($E(R\\mathbf{X}) = E(\\mathbf{X})$), whereas vector quantities such as force and velocity must be rotation-equivariant ($f(R\\mathbf{X}) = R\\,f(\\mathbf{X})$) so they turn rigidly alongside the physical body.",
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
        "Why does predicting particle forces as $\\sum_j \\psi(\\|\\mathbf{x}_j - \\mathbf{x}_i\\|)(\\mathbf{x}_j - \\mathbf{x}_i)$ achieve zero rotation error, unlike an MLP fed raw $(x_i, y_i)$ coordinates?",
      options: [
        "Because summing over neighbor pairs forces every net vector to cancel to zero.",
        "Because pairwise distances $\\|\\mathbf{x}_j - \\mathbf{x}_i\\|$ are invariant to rotations and shifts, while multiplying by relative vectors $(\\mathbf{x}_j - \\mathbf{x}_i)$ factors $R$ linearly outside the sum.",
        "Because gradient descent automatically learns the inverse of every rotation matrix during training.",
        "Because subtracting $\\mathbf{x}_i$ projects all particles onto the horizontal axis."
      ],
      correctIndex: 1,
      hint: "Substitute $\\mathbf{x}_k \\mapsto R\\mathbf{x}_k + \\mathbf{t}$ into both factors inside the sum.",
      explanation:
        "Under any rigid transform $\\mathbf{x}_k \\mapsto R\\mathbf{x}_k + \\mathbf{t}$, the translation $\\mathbf{t}$ cancels inside $(\\mathbf{x}_j - \\mathbf{x}_i)$, the scalar distance $\\|R(\\mathbf{x}_j - \\mathbf{x}_i)\\| = \\|\\mathbf{x}_j - \\mathbf{x}_i\\|$ leaves the learned weight $\\psi$ unchanged, and $R$ pulls straight outside the sum so $f(R\\mathbf{X}+\\mathbf{t}) = R\\,f(\\mathbf{X})$.",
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
      id: "dd-intro-1-phase-space",
      slideId: "intro-1-phase-space",
      title: "Legendre Transform From Lagrangian Action to Hamiltonian Phase Space",
      category: "theory",
      markdown:
        "Classical mechanics starts from the Lagrangian $L(q, \\dot{q}) = T(\\dot{q}) - V(q)$ and defines conjugate momentum $p = \\partial L / \\partial \\dot{q}$. Applying the Legendre transform $H(q, p) = p\\dot{q} - L(q, \\dot{q})$ converts the second-order Euler-Lagrange equation into two symmetric first-order equations on phase space [@hairer2006]. Because $\\dot{H} = (\\partial H/\\partial q)\\dot{q} + (\\partial H/\\partial p)\\dot{p} = 0$, every true trajectory stays confined to a single constant-energy level set $H(q, p) = H_0$.",
      formula:
        "\\dot{q} = \\frac{\\partial H}{\\partial p}, \\qquad \\dot{p} = -\\frac{\\partial H}{\\partial q}, \\qquad \\frac{dH}{dt} = 0",
      citations: ["hairer2006"]
    },
    {
      id: "dd-intro-2-liouville",
      slideId: "intro-2-liouville",
      title: "Liouville's Theorem and Divergence-Free Hamiltonian Flows",
      category: "theory",
      markdown:
        "Treat Hamilton's equations as a velocity field $\\mathbf{v}(q, p) = (\\partial H / \\partial p, -\\partial H / \\partial q)$ across phase space. By equality of mixed second derivatives, its divergence vanishes identically: $\\nabla \\cdot \\mathbf{v} = \\partial^2 H / (\\partial q \\partial p) - \\partial^2 H / (\\partial p \\partial q) = 0$ [@hairer2006; @neal2011hmc]. Just like an incompressible fluid, Hamiltonian flow preserves phase-space area (and symplectic two-form $dq \\wedge dp$), so any discrete map with $\\det J \\neq 1$ violates conservative mechanics.",
      formula:
        "\\nabla_{(q,p)} \\cdot \\mathbf{v} = \\frac{\\partial^2 H}{\\partial q\\,\\partial p} - \\frac{\\partial^2 H}{\\partial p\\,\\partial q} = 0 \\implies \\det\\!\\left(\\frac{\\partial \\Phi_t}{\\partial (q_0, p_0)}\\right) \\equiv 1",
      citations: ["hairer2006", "neal2011hmc"]
    },
    {
      id: "dd-intro-3-four-integrators",
      slideId: "intro-3-four-integrators",
      title: "One-Step Jacobian Determinants Across Four Classic Integrators",
      category: "theory",
      markdown:
        "For the harmonic oscillator $\\dot{q} = p, \\dot{p} = -\\omega^2 q$, the one-step update matrices reveal why non-symplectic methods drift [@hairer2006]. Forward Euler has update matrix $M_{\\text{FE}}$ with $\\det M_{\\text{FE}} = 1 + \\omega^2\\Delta t^2 > 1$, steadily pumping fake energy. Backward Euler is its inverse with $\\det M_{\\text{BE}} = (1 + \\omega^2\\Delta t^2)^{-1} < 1$, causing artificial damping. RK4 matches the Taylor series to $O(\\Delta t^4)$ yet gives $|R(i\\omega\\Delta t)|^2 = 1 - \\frac{1}{72}(\\omega\\Delta t)^6 + O(\\Delta t^8) < 1$ at moderate steps, whereas Störmer-Verlet composes triangular shear matrices whose product has determinant identically `1`.",
      formula:
        "\\det M_{\\text{FE}} = 1 + \\omega^2\\Delta t^2, \\quad \\det M_{\\text{BE}} = \\frac{1}{1 + \\omega^2\\Delta t^2}, \\quad \\det M_{\\text{Verlet}} \\equiv 1",
      citations: ["hairer2006"]
    },
    {
      id: "dd-intro-4-roadmap",
      slideId: "intro-4-roadmap",
      title: "Three Geometric Invariants of Trustworthy Physics Solvers",
      category: "systems",
      markdown:
        "Production physics engines and neural simulators must jointly respect three structural invariants [@hairer2006; @lynch2017]. First, symplectic phase-volume preservation keeps conservative dynamics bounded over long rollouts. Second, linear stability keeps stiff eigenvalues inside $|R(z)| \\le 1$ so high-frequency modes never blow up. Third, Euclidean symmetry ($SE(2)/SE(3)$ equivariance) guarantees that forces, torques, and contact impulses do not depend on an arbitrary world coordinate origin or compass heading.",
      formula:
        "\\det J = 1, \\qquad |R(\\lambda\\Delta t)| \\le 1, \\qquad f(R\\mathbf{X} + \\mathbf{t}) = R\\,f(\\mathbf{X})",
      citations: ["hairer2006", "lynch2017"]
    },
    {
      id: "dd-step-1-liouville-phase-quad",
      slideId: "liouville-phase-quad",
      title: "Kick-Drift-Kick Splitting and Symplectic Shear Composition",
      category: "theory",
      markdown:
        "Velocity Störmer-Verlet splits the Hamiltonian $H(q, p) = T(p) + V(q)$ into exact subflows: a half-step momentum kick $\\Phi_{\\Delta t/2}^V$, a full-step position drift $\\Phi_{\\Delta t}^T$, and a second half-step kick $\\Phi_{\\Delta t/2}^V$ [@hairer2006; @neal2011hmc]. Each substep changes only one coordinate as a function of the other, giving a unit-diagonal triangular Jacobian with determinant `1`. Their symmetric composition is time-reversible, 2nd-order accurate, and exactly symplectic for any nonlinear potential $V(q)$.",
      formula:
        "p_{n+\\frac{1}{2}} = p_n - \\frac{\\Delta t}{2}\\nabla V(q_n), \\quad q_{n+1} = q_n + \\Delta t\\,M^{-1}p_{n+\\frac{1}{2}}, \\quad p_{n+1} = p_{n+\\frac{1}{2}} - \\frac{\\Delta t}{2}\\nabla V(q_{n+1})",
      citations: ["hairer2006", "neal2011hmc"]
    },
    {
      id: "dd-bridge-2a-stability-plane",
      slideId: "bridge-2a-stability-plane",
      title: "Dahlquist Test Equation and A-Stability of Implicit Solvers",
      category: "theory",
      markdown:
        "Linearizing a coupled dynamical system $\\dot{\\mathbf{y}} = A\\mathbf{y}$ in its eigenbasis yields independent scalar modes $\\dot{y} = \\lambda y$ with complex eigenvalues $\\lambda = \\alpha + i\\omega$ [@hairer2006]. A one-step Runge-Kutta method yields $y_{n+1} = R(\\lambda\\Delta t) y_n$, where $R(z)$ is a polynomial for explicit methods (so $|R(z)| \\to \\infty$ as $|z| \\to \\infty$, bounding $\\Delta t$) and a rational function for implicit methods. Backward Euler satisfies $|1/(1-z)| \\le 1$ across the entire left half-plane $\\mathrm{Re}(z) \\le 0$, making it unconditionally A-stable for stiff dissipative PDEs.",
      formula:
        "R_{\\text{FE}}(z) = 1 + z, \\qquad R_{\\text{BE}}(z) = \\frac{1}{1 - z}, \\qquad R_{\\text{RK4}}(z) = 1 + z + \\frac{z^2}{2} + \\frac{z^3}{6} + \\frac{z^4}{24}",
      citations: ["hairer2006"]
    },
    {
      id: "dd-step-2-stability-region",
      slideId: "stability-region",
      title: "Imaginary-Axis Stability Limits of RK4 vs. Störmer-Verlet",
      category: "systems",
      markdown:
        "For explicit RK4 along the pure-oscillation axis $z = iy$, the stability boundary intersects the imaginary axis at $|y| = 2\\sqrt{2} \\approx 2.828$, slightly wider than Störmer-Verlet's limit $|y| = 2$ [@hairer2006]. However, RK4 has $|R(iy)| < 1$ strictly inside $(0, 2\\sqrt{2})$, introducing weak dissipation, whereas Störmer-Verlet's two-step recurrence $q_{n+1} - (2 - \\omega^2\\Delta t^2)q_n + q_{n-1} = 0$ has characteristic roots $|\\mu_{\\pm}| = 1$ identically across the entire interval $\\omega\\Delta t < 2$.",
      formula:
        "\\mu^2 - (2 - \\omega^2\\Delta t^2)\\mu + 1 = 0 \\implies |\\mu_{\\pm}| = 1 \\iff \\omega\\Delta t \\le 2",
      citations: ["hairer2006"]
    },
    {
      id: "dd-bridge-3a-spatial-symmetry",
      slideId: "bridge-3a-spatial-symmetry",
      title: "Group Representations, Invariance, and Equivariance on SO(2) and SE(3)",
      category: "architecture",
      markdown:
        "Given a symmetry group $G$ (such as 2D rotations $SO(2)$ or 3D rigid motions $SE(3)$) acting on inputs via $\\rho_{\\text{in}}(g)$ and outputs via $\\rho_{\\text{out}}(g)$, a map $f$ is equivariant if $f(\\rho_{\\text{in}}(g)\\mathbf{x}) = \\rho_{\\text{out}}(g)f(\\mathbf{x})$ [@cohen2016group; @weiler2019e2cnn]. Scalar fields like potential energy use the trivial representation $\\rho_{\\text{out}}(g) = 1$ (invariance), while 2D/3D vector forces use the standard rotation matrix $\\rho_{\\text{out}}(R) = R$. Baking group structure directly into neural layers removes the need to augment datasets over every orientation.",
      formula:
        "f\\big(\\rho_{\\text{in}}(g)\\mathbf{x}\\big) = \\rho_{\\text{out}}(g)\\,f(\\mathbf{x}) \\quad \\forall g \\in G",
      citations: ["cohen2016group", "weiler2019e2cnn"]
    },
    {
      id: "dd-bridge-3b-reading-clusters",
      slideId: "bridge-3b-reading-clusters",
      title: "Why Raw-Coordinate MLPs Memorize World Axes",
      category: "architecture",
      markdown:
        "A standard MLP applying affine layers $W\\mathbf{x} + \\mathbf{b}$ and elementwise nonlinearities directly to absolute coordinates $(x_i, y_i)$ couples each neuron to fixed horizontal and vertical world axes [@pfaff2021; @weiler2019e2cnn]. Even if trained perfectly at $\\theta = 0^\\circ$, rotating the cluster mixes $x$ and $y$ across weights that never saw rotated inputs, creating large non-physical torque and force errors. Switching to edge-relative coordinates eliminates axis memorization at every orientation.",
      formula:
        "\\mathcal{E}_{\\text{equiv}}(\\theta) = \\frac{1}{N}\\sum_{i=1}^N \\big\\|f(R(\\theta)\\mathbf{X})_i - R(\\theta)f(\\mathbf{X})_i\\big\\|_2",
      citations: ["pfaff2021", "weiler2019e2cnn"]
    },
    {
      id: "dd-step-3-so2-equivariance",
      slideId: "so2-equivariance",
      title: "Pairwise Message Passing and Exact Euclidean Equivariance",
      category: "architecture",
      markdown:
        "Conditioning pairwise edge functions $\\psi$ solely on scalar invariants such as Euclidean distance $\\|\\mathbf{x}_j - \\mathbf{x}_i\\|_2$ and particle masses, then multiplying by the relative displacement vector $(\\mathbf{x}_j - \\mathbf{x}_i)$, guarantees both translation invariance and exact rotation equivariance to floating-point precision [@pfaff2021; @barfoot2017]. Moreover, using symmetric weights $\\psi_{ij} = \\psi_{ji}$ makes every internal force pair equal and opposite ($\\mathbf{f}_{ij} = -\\mathbf{f}_{ji}$), conserving total linear momentum identically.",
      formula:
        "f_{\\mathrm{eq}}(\\mathbf{X})_i = \\sum_{j \\in \\mathcal{N}(i)} \\psi\\!\\big(\\|\\mathbf{x}_j - \\mathbf{x}_i\\|_2, m_i, m_j\\big)\\,(\\mathbf{x}_j - \\mathbf{x}_i) \\implies f_{\\mathrm{eq}}(R\\mathbf{X} + \\mathbf{t}) = R f_{\\mathrm{eq}}(\\mathbf{X})",
      citations: ["pfaff2021", "barfoot2017"]
    },
    {
      id: "dd-bridge-4a-shadow-hamiltonian",
      slideId: "bridge-4a-shadow-hamiltonian",
      title: "Backward Error Analysis and Modified (Shadow) Hamiltonians",
      category: "theory",
      markdown:
        "Symplectic integrators like Störmer-Verlet do not conserve the original Hamiltonian $H(q, p)$ identically at finite $\\Delta t$; instead, backward error analysis via the Baker-Campbell-Hausdorff formula proves their discrete snapshots lie exponentially close to the exact flow of a modified **shadow Hamiltonian** $\\tilde{H} = H + \\Delta t^2 H_2 + \\Delta t^4 H_4 + \\dots$ [@hairer2006]. Because $\\tilde{H}$ stays within $O(\\Delta t^2)$ of $H$, energy error oscillates cleanly within a fixed band over exponentially long horizons with zero secular drift.",
      formula:
        "\\tilde{H}(q, p) = H(q, p) + \\frac{\\Delta t^2}{12}\\left(\\frac{1}{2}\\{T, \\{T, V\\}\\} - \\{V, \\{V, T\\}\\}\\right) + O(\\Delta t^4)",
      citations: ["hairer2006"]
    },
    {
      id: "dd-step-4-robotics-lie-groups",
      slideId: "robotics-lie-groups",
      title: "Lie-Group Exponential Integration on SE(3) in Robotics",
      category: "systems",
      markdown:
        "Rigid-body simulators evolve 3D poses $T \\in SE(3)$ and spatial twists $\\mathcal{V} = (\\omega, v) \\in \\mathfrak{se}(3)$ rather than unconstrained Euclidean vectors [@lynch2017; @barfoot2017]. Naively adding $R_{k+1} = R_k + \\Delta t\\,\\dot{R}_k$ breaks orthogonality ($R^\\top R \\neq I$) and shears rigid links. Updating poses via the matrix exponential $T_{k+1} = T_k \\exp(\\Delta t [\\mathcal{V}_k])$ keeps every step strictly on the $SE(3)$ manifold and pairs cleanly with symplectic momentum splitting.",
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
