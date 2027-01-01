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
      id: "intro-0-overview",
      kicker: "Big Picture",
      title: "Overview: Symplectic & SO(2)",
      body: "Imagine a heavy brass pendulum swinging inside a vacuum chamber with zero air drag and frictionless bearings. It should swing forever without gaining or losing a shred of energy.\n\nIn this lab, you will explore why naive computer time steppers secretly invent or drain energy on frictionless motion, how area-preserving steppers stop that drift, and why spatial force laws must rotate cleanly with the body. The plot on screen maps the pendulum in **phase space**. Its horizontal axis $q$ is the pendulum angle in radians (negative is left, positive is right), and its vertical axis $p$ is angular momentum (how fast and which way the bob swings).",
      callout: "Liouville phase-space area conservation (Forward Euler, Backward Euler, RK4, Störmer-Verlet), complex stability regions |R(z)| ≤ 1, and geometric SE(2)/SO(2) equivariance.",
      camera: { scale: 1.01 }
    },
    {
      id: "intro-1-phase-space",
      kicker: "Classical Mechanics",
      title: "1. Watching a Frictionless Pendulum Move in Phase Space",
      body: "Classical mechanics builds this motion from the **Lagrangian** $L = T - V$ (kinetic minus potential energy) and recasts it into total **Hamiltonian energy** $H(q, p) = T + V$, giving Hamilton's equations $\\dot{q} = \\partial H / \\partial p$ and $\\dot{p} = -\\partial H / \\partial q$. Because total energy never changes ($dH/dt = 0$), the faint gray ovals mark constant-energy orbits. Any simulated path drifting off its starting oval is a numerical artifact, not real physics. Next, we launch a whole patch of nearby starting states at once.",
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
      body: "Slide 1 tracked one pendulum state around a closed energy oval. Now launch a whole tiny rectangle of nearby starting states at the same instant. On screen, the dashed gray rectangle is that starting patch with area $A_0$ at $t = 0$. Faint ghost outlines show how it moves until it lands on the filled final box with area $A_T$ at time $t = T$.\n\nIn real frictionless physics, **Liouville's theorem** says Hamiltonian flow can stretch and **shear** this patch like sliding a deck of playing cards sideways, yet its area never changes. Mathematically, its one-step area multiplier (the Jacobian determinant $\\det J = \\det(\\partial(q_{n+1}, p_{n+1}) / \\partial(q_n, p_n))$) equals exactly `1`, locking $A_T / A_0 = 1.0000$.\n\nNow look at the red spiral and swollen red box produced by **Forward Euler** on screen. Because each naive step shoots straight along the old tangent, it steps slightly outside the oval so $\\det J > 1$. That outward spiral and rising energy is purely a **numerical time-stepping artifact**, not real energy creation. Next, we compare four classic steppers against this area law.",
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
      body: "Slide 2 showed Forward Euler inflating phase-space area and inventing fake energy. What happens if we try other standard steppers on a frictionless spring? On screen right now, amber **Backward Euler** spirals steadily inward toward rest, shrinking the amber box so $A_T / A_0 < 1$. Even with zero real friction, Backward Euler drains energy through artificial numerical damping.\n\nPhysics engines choose among four classic steppers with distinct geometry. For frequency $\\omega$ and step $\\Delta t$, **Forward Euler** shoots along the current slope and swells area ($\\det J = 1 + \\omega^2 \\Delta t^2 > 1$). **Backward Euler** solves implicitly at the future slope, preventing blowup at the cost of shrinking area ($\\det J = (1 + \\omega^2 \\Delta t^2)^{-1} < 1$). Notice the gut check: as $\\Delta t \\to 0$, both approach `1`, yet at any finite step size both break area conservation.\n\nFourth-order **Runge-Kutta (RK4)** blends four slopes per tick for sharp short-term accuracy, yet still drifts over long horizons. **Störmer-Verlet** alternates momentum kicks and position drifts, pure card-deck shears that lock $\\det J = 1$ identically. Next, we check step-size stability and rotation symmetry.",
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
      camera: { scale: 1.06, nx: 0.50, ny: 0.50 },
      manimVideo: {
        src: "manim/lab05_hamiltonian_energy_bowl.mp4",
        caption:
          "Forward Euler climbs up the 3D energy bowl and Backward Euler drains toward the bottom, while symplectic Störmer-Verlet orbits cleanly along a constant-energy level ring."
      }
    },
    {
      id: "intro-4-roadmap",
      kicker: "Structural Pillars",
      title: "4. Beyond Area: Step-Size Stability and Frame Rotation Symmetry",
      body: "Slides 1 through 3 focused on the left phase-space panel and how integrators treat energy and area $A_T / A_0$. Reliable mechanics needs two more geometric checks.\n\nA second panel has now opened on the right: the **complex stability map** for linear mode updates $y_{n+1} = R(z) y_n$. Here $z = \\lambda \\Delta t$ multiplies a vibration mode's complex rate $\\lambda$ by step size $\\Delta t$. The horizontal axis shows decay or growth $\\mathrm{Re}(z)$, while the vertical axis shows pure oscillation $\\mathrm{Im}(z)$. Amplitudes stay bounded only where the **amplification factor** satisfies $|R(z)| \\le 1$. The bright green vertical bar along $[-2i, +2i]$ shows the exact pure-oscillation steps where Störmer-Verlet stays neutrally stable.\n\nIn the guided experiments ahead, you will test all three structural pillars yourself: Liouville area conservation across steppers, step-size blowup on the complex $z$-plane, **spatial rotation symmetry** ($SO(2)$ equivariance) for internal forces, and long-horizon rollouts combining all three views.",
      callout:
        "The bright green vertical bar $[-2i, +2i]$ on the right shows the exact pure-oscillation step sizes where Störmer-Verlet stays neutrally stable ($|R(z)| = 1$).",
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
      body: "Slide 4 framed Liouville area conservation as the first pillar of conservative mechanics. On screen right now, the nonlinear pendulum starts under **Forward Euler** for `40` discrete steps: the dashed gray starting patch (area $A_0$) swells into a large red final quad ($A_T / A_0 > 1$) while `Max |ΔH|` climbs steadily.\n\nA simulation engineer inspects that red blowup and argues that switching to the highest local-order solver on the panel (4th-order RK4) is the way to lock exact phase-space area $A_T / A_0 = 1.0000$. Put that claim to the test across the four **Time Integrator** choices (and optionally drag the initial state $(q_0, p_0)$ into wider nonlinear swings) to identify which method truly preserves Liouville area identically.",
      tryPrompt:
        "Test the highest-local-order claim across all four integrators on the nonlinear pendulum and find which method locks exact phase-space area $A_T / A_0 = 1.0000$.",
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
          "Identify the time integrator that locks the Liouville phase-space area ratio strictly at $A_T / A_0 = 1.0000$.",
        hint: "As you compare the four integrators, which method keeps the final filled quad's area strictly equal to the dashed gray starting quad ($A_T / A_0 = 1.0000$) even at large nonlinear swings?",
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
          "A frictionless harmonic spring ($\\omega = 2.0\\text{ rad/s}$) is integrated with Backward Euler at step size $\\Delta t = 0.5\\text{ s}$. Given its one-step Jacobian determinant $\\det J = (1 + \\omega^2 \\Delta t^2)^{-1}$, how does the phase-space patch area $A_T / A_0$ behave after `3` steps, and what causes it?",
        options: [
          "Area grows by $2^3 = 8\\times$ because implicit steps inject artificial potential energy.",
          "Area shrinks to $(1/2)^3 = 1/8$ of $A_0$ due to artificial numerical damping ($\\det J < 1$), despite zero physical friction.",
          "Area stays locked at $1.0000$ because a frictionless spring obeys Liouville's theorem regardless of integrator.",
          "Area shrinks linearly by $1 - 3\\omega\\Delta t$ because Backward Euler removes kinetic energy only on the first step."
        ],
        correctIndex: 1,
        hint: "Evaluate $\\det J = (1 + \\omega^2 \\Delta t^2)^{-1}$ for $\\omega \\Delta t = 1$, then consider how determinants multiply over `3` consecutive steps?",
        explanation:
          "With $\\omega \\Delta t = 2.0 \\times 0.5 = 1$, Backward Euler's one-step Jacobian determinant is $(1 + 1^2)^{-1} = 1/2$. Composing `3` steps multiplies phase-space area by $(1/2)^3 = 1/8$, an artificial numerical damping artifact rather than physical friction."
      },
      takeaway:
        "Symplectic integrators preserve phase-space area exactly ($\\det J = 1$) and keep conservative energy bounded without artificial damping.",
      whyExplanation:
        "Your test refuted the claim that local truncation order guarantees phase-space conservation. Because Störmer-Verlet splits each step into alternating momentum kicks and position drifts, every substep is a unit-determinant shear map whose product locks $\\det J = 1$ exactly, eliminating both Forward Euler's fake energy gain ($\\det J > 1$) and Backward Euler's fake friction ($\\det J < 1$). The honest engineering tradeoff: Störmer-Verlet is only 2nd-order accurate locally and targets separable Hamiltonians, whereas RK4 delivers tighter short-term accuracy on general non-Hamiltonian ODEs.",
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
          body: "Step 1 showed how each integrator treats phase-space area at a safe step size. Yet even an accurate method explodes if $\\Delta t$ is too large for a fast vibration. To measure that speed limit cleanly, we reduce any linear mode to the scalar test equation $\\dot{y} = \\lambda y$. Here $\\mathrm{Re}(\\lambda) < 0$ means physical damping, while $\\mathrm{Im}(\\lambda) = \\omega$ means oscillation speed in radians per second.\n\nMultiplying mode rate by step size gives one dimensionless complex number $z = \\lambda \\Delta t$. Each discrete tick multiplies the amplitude by the **amplification factor** $R(z)$, so $y_{n+1} = R(z) y_n$. As a gut check, if $|R(z)| = 1.05$, errors grow by $1.05^{50} > 11\\times$ in just `50` steps! Errors stay bounded only inside the shaded $|R(z)| \\le 1$ footprint on the right panel.\n\nThe blue $z$ handle probes a standalone test mode on the right chart, while $\\Delta t$ and $\\omega$ shift both panels together. Next, you will put RK4's stability boundary to the test.",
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
      body: "On the right complex plane right now, **RK4** starts with a scaled test mode $z = \\lambda \\Delta t$ safely inside its shaded blue footprint ($|R(z)| \\le 1$), while the left spring runs cleanly at $\\omega = 1.8$ and $\\Delta t = 0.28\\text{ s}$.\n\nA colleague inspects that wide blue lobe and claims that because RK4 is 4th-order accurate, any physically damped or oscillatory mode with $\\mathrm{Re}(\\lambda) \\le 0$ stays linearly stable regardless of stiffness $\\omega$ or step size $\\Delta t$. Test that claim on the live complex plane (or via $\\Delta t$ and $\\omega$) to locate a regime where RK4 crosses into linear blowup.",
      tryPrompt:
        "Falsify the unconditional-stability claim by finding a scaled test mode $z = \\lambda \\Delta t$ where RK4 crosses into linear blowup ($|R(z)| > 1$).",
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
          "Locate a scaled mode $z = \\lambda \\Delta t$ where RK4 loses linear stability and amplifies errors on every time step.",
        hint: "Because $z = \\lambda \\Delta t$ scales with both mode rate $\\lambda$ and step size $\\Delta t$, where on the right complex plane does RK4's amplification magnitude $|R(z)|$ cross above `1.0`?",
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
        "You just refuted unconditional stability for explicit higher-order solvers. Because RK4's amplification factor $R(z) = 1 + z + z^2/2 + z^3/6 + z^4/24$ is a degree-4 polynomial, $|R(z)|$ inevitably diverges as $|z| \\to \\infty$, capping pure-oscillation steps at $|\\mathrm{Im}(z)| \\le 2\\sqrt{2} \\approx 2.828$ and real damping near $\\mathrm{Re}(z) \\ge -2.785$. Once $|R(z)| > 1$, errors compound geometrically as $|R(z)|^n$. The systems tradeoff: explicit RK4 is cheap per step yet forced to shrink $\\Delta t$ on stiff modes, whereas implicit A-stable solvers like Backward Euler stabilize the whole left half-plane at the cost of a nonlinear solve each tick.",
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
          body: "Steps 1 and 2 examined how physics behaves across time (area preservation and step-size stability). Now we turn to symmetry across space. Newton's laws work identically no matter which way you point your compass. Rotating an isolated cluster of interacting particles by angle $\\theta$ cannot change its scalar energy, and it must rotate every internal force arrow by that exact same angle $\\theta$.\n\nIn mathematics, 2D rotations form the **special orthogonal group** $SO(2)$, written as $2 \\times 2$ matrices $R(\\theta)$. Adding 2D translations gives planar rigid motions $SE(2)$, and extending to 3D gives $SE(3)$. A force law $f$ that rotates in lockstep with the body, $f(R \\mathbf{X}) = R\\,f(\\mathbf{X})$, is called $SO(2)$ **equivariant**.\n\nHow do we guarantee that symmetry automatically? Build forces from rotation-invariant pairwise distances $\\|\\mathbf{x}_j - \\mathbf{x}_i\\|$ multiplied by relative displacement vectors $(\\mathbf{x}_j - \\mathbf{x}_i)$. Because relative vectors rotate by $R(\\theta)$ while distances never change, equivariance holds by construction. Next, we compare this law against a standard coordinate MLP on screen.",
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
          body: "Look at the two particle clusters drawn on screen right now. The left cluster sits in the **reference frame** at $\\theta = 0^\\circ$. The right cluster is the exact same object turned by angle $\\theta$ with a pure $SO(2)$ rotation. On every particle, solid **green** arrows show forces from the pairwise relative-vector kernel, while dashed **orange** arrows show forces from a **raw-coordinate MLP** (a standard neural network fed absolute $(x, y)$ coordinates).\n\nNotice how the dashed orange arrows already twist off target once $\\theta$ turns away from zero. That distortion is purely a coordinate-representation artifact. Because the raw MLP memorized specific $(x, y)$ world axes instead of relative geometry, it breaks Newton's rotational symmetry.\n\nThe HUD readouts compare both equivariance errors $\\|f(RX) - R f(X)\\|$ directly (`SO(2) Eq Err` vs `Raw MLP Err`). Next, you will test whether accuracy at $\\theta = 0^\\circ$ carries over to large rotations.",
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
      body: "Right now both particle clusters sit aligned at $\\theta = 0^\\circ$, so the raw-coordinate MLP and the pairwise kernel look nearly indistinguishable (`Raw MLP Err` near zero).\n\nA developer inspects that aligned baseline and argues that if a raw $(x, y)$ neural network fits particle forces accurately in the $\\theta = 0^\\circ$ reference frame, it will keep predicting physically valid rotated forces at arbitrary planar orientations without needing geometric constraints. Test that claim far from the aligned orientation and compare `SO(2) Eq Err` against `Raw MLP Err`.",
      tryPrompt:
        "Falsify the reference-frame generalization claim by testing both force models at a large rotation angle away from $\\theta = 0^\\circ$.",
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
          "Test the cluster at a large rotation angle away from $\\theta = 0^\\circ$ to contrast exact $SO(2)$ equivariance against raw-coordinate MLP drift.",
        hint: "When both models match at $\\theta = 0^\\circ$, what happens to the orange arrows versus the green arrows once the frame turns a substantial fraction of a circle away from zero?",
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
        "Rotating far away from $\\theta = 0^\\circ$ exposed why fitting one world frame never guarantees physical symmetry. Because Euclidean distances $\\|\\mathbf{x}_j - \\mathbf{x}_i\\|$ are invariant under rotation and relative displacements $(\\mathbf{x}_j - \\mathbf{x}_i)$ rotate linearly as $R(\\theta)(\\mathbf{x}_j - \\mathbf{x}_i)$, the rotation matrix $R$ factors cleanly outside the pairwise sum so `SO(2) Eq Err` stays at floating-point precision ($\\sim 10^{-16}$). A raw $(x, y)$ MLP mixes memorized world axes and warps force directions. The tradeoff: equivariant layers add pairwise graph or tensor-product compute and require explicit symmetry-breaking inputs whenever external fields like gravity act along a fixed axis.",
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
          body: "Steps 1 through 3 examined Liouville area, complex stability $R(z)$, and $SO(2)$ rotation symmetry separately. Now all three panels run together on a long stiff-spring rollout. This reveals a classic puzzle of computational physics: **RK4** is 4th-order accurate on a single step, while **Störmer-Verlet** is only 2nd-order accurate. Why does Verlet still win over hundreds or thousands of frictionless orbits?\n\nLook at the imaginary axis ($z = i\\omega\\Delta t$) on the right stability map. For pure oscillations, RK4 has $|R(i\\omega\\Delta t)| < 1$ slightly inside the boundary. Every tick chips away a tiny fraction of amplitude into steady **secular drift**, spiraling the blue orbit inward.\n\nBy contrast, Störmer-Verlet keeps its two-step characteristic roots strictly on the unit circle ($|\\mu| = 1$) along the green segment $[-2i, +2i]$ whenever $\\omega \\Delta t \\le 2$. Backward error analysis proves Verlet exactly conserves a nearby **shadow Hamiltonian** $\\tilde{H} = H + \\Delta t^2 H_2 + \\dots$, keeping energy bounded forever. Next, put this long-horizon distinction to the test across all three panels.",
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
      body: "All three structural panels are now live together on a long `100`-step stiff-spring rollout at large step size $\\Delta t = 0.44\\text{ s}$. Starting under 4th-order **RK4**, the blue trajectory spirals slowly inward and `Quad Area A_T/A₀` drops below `1.0` even though the spring has zero physical friction.\n\nA practitioner observes that inward spiral and concludes that over long horizons at large $\\Delta t = 0.44\\text{ s}$, every explicit time stepper must leak energy monotonically unless you shrink $\\Delta t$ drastically. Keeping the horizon long (`80+` steps), test whether another explicit integrator on the panel eliminates this secular energy drain while keeping phase-space area locked and $SO(2)$ equivariance intact.",
      tryPrompt:
        "Keeping the simulation in the long-horizon regime, falsify the claim that every explicit integrator leaks energy monotonically at this step size.",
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
          "Over a long horizon, eliminate secular inward energy drain by finding the explicit integrator that keeps phase-space area conserved.",
        hint: "Comparing the imaginary-axis stability footprints on the right chart, which explicit method places pure-oscillation roots strictly on the unit circle ($|\\mu| = 1$) while preserving $A_T/A_0 = 1.0000$ over a long rollout?",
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
          "At $\\Delta t = 0.40\\text{ s}$ on a frictionless oscillator, an engineer notes that Störmer-Verlet's energy fluctuates by $\\pm 0.04$ on the first orbit while RK4's energy error is only $-0.002$, and concludes RK4 must preserve energy better over `10,000` orbits. What is the flaw in their reasoning?",
        options: [
          "RK4's negative energy error compounds monotonically in one direction (secular drift, $|R(i\\omega\\Delta t)| < 1$), whereas Störmer-Verlet's $O(\\Delta t^2)$ error oscillates around a conserved shadow Hamiltonian $\\tilde{H}$ without secular decay.",
          "RK4's energy error flips positive on even orbits so its long-term average drift is strictly zero.",
          "Störmer-Verlet has 6th-order local truncation error on pure springs, making its single-step error smaller than RK4.",
          "Both methods eventually reach exact zero energy drift once the oscillator completes `100` cycles."
        ],
        correctIndex: 0,
        hint: "How does a tiny one-way amplitude contraction $|R(i\\omega\\Delta t)| < 1$ behave when raised to the `10,000`th power, versus an oscillation bounded by a conserved shadow Hamiltonian $\\tilde{H}$?",
        explanation:
          "One-orbit error reflects local truncation order, not long-horizon invariant preservation. Because RK4 has $|R(i\\omega\\Delta t)| < 1$, its tiny per-step energy loss accumulates monotonically across `10,000` orbits into large secular decay, whereas symplectic Störmer-Verlet tracks a nearby shadow Hamiltonian $\\tilde{H}$ whose energy oscillations stay bounded for exponentially long times."
      },
      takeaway:
        "Pairing symplectic time integration with $SE(2)/SE(3)$ equivariant force laws keeps long physical rollouts both energy-bounded and frame-consistent.",
      whyExplanation:
        "Switching from 4th-order RK4 to 2nd-order Störmer-Verlet over `100` steps proved that geometric structure beats raw local order on long conservative rollouts. Because Verlet locks $|\\mu| = 1$ along $[-2i, +2i]$ and preserves a nearby shadow Hamiltonian $\\tilde{H} = H + \\Delta t^2 H_2 + \\dots$, energy oscillates within a tight band rather than spiraling downward. In 3D robotics, pairing symplectic momentum updates with Lie-group pose steps $T_{k+1} = T_k \\exp(\\Delta t [\\mathcal{V}_k]) \\in SE(3)$ and equivariant force networks stops both energy and orientation drift. The honest tradeoff: Verlet remains conditionally stable ($\\omega\\Delta t \\le 2$) and carries larger short-horizon phase error than RK4.",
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
      title: "Quantitative Euler Area Scaling",
      question:
        "A frictionless harmonic spring ($\\omega = 2.0\\text{ rad/s}$) is simulated for `2` steps at $\\Delta t = 0.5\\text{ s}$ using Forward Euler ($\\det J = 1 + \\omega^2\\Delta t^2$) and then Backward Euler ($\\det J = (1 + \\omega^2\\Delta t^2)^{-1}$). What are the final phase-space area ratios $A_2 / A_0$?",
      options: [
        "Forward Euler gives `2.0` and Backward Euler gives `0.5`, because area error grows linearly with step count.",
        "Forward Euler gives `4.0` (artificial energy expansion) and Backward Euler gives `0.25` (artificial numerical damping), because determinants multiply across steps.",
        "Both give `1.0000` because $\\omega \\Delta t = 1$ lies inside the conservative threshold $\\omega \\Delta t \\le 2$.",
        "Forward Euler gives `0.25` while Backward Euler gives `4.0` because implicit updates invert the time direction."
      ],
      correctIndex: 1,
      hint: "Evaluate $\\det J$ for $\\omega \\Delta t = 1.0$ on one step, then what happens to the determinant of the `2`-step composite map?",
      explanation:
        "At $\\omega \\Delta t = 1.0$, Forward Euler multiplies phase-space area by $1 + 1^2 = 2$ on every step, giving $2^2 = 4.0$ after `2` steps. Backward Euler multiplies area by $(1 + 1^2)^{-1} = 0.5$ per step, shrinking area to $0.5^2 = 0.25$ via artificial numerical damping."
      ,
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
        "A teammate runs `10,000` frictionless spring orbits at moderate step size $\\Delta t$ and argues that because RK4's one-step error is $O(\\Delta t^4)$ while Störmer-Verlet's is only $O(\\Delta t^2)$, RK4 must stay closer to initial energy $H_0$ at step `10,000`. What is the flaw in their argument?",
      options: [
        "RK4's local error degrades to $O(\\Delta t)$ whenever the potential energy is quadratic.",
        "Störmer-Verlet conserves the exact original Hamiltonian $H(q, p)$ with zero oscillation at any finite $\\Delta t$.",
        "Non-symplectic RK4 has $|R(i\\omega\\Delta t)| < 1$ on pure oscillations, accumulating one-way secular energy loss over thousands of cycles, whereas Verlet conserves a nearby shadow Hamiltonian $\\tilde{H}$ with bounded $O(\\Delta t^2)$ oscillations.",
        "RK4 cannot integrate past $\\omega \\Delta t = 0.5$, whereas Verlet is unconditionally stable for all $\\Delta t > 0$."
      ],
      correctIndex: 2,
      hint: "How does a non-symplectic method's per-step amplitude contraction $|R(i\\omega\\Delta t)| < 1$ accumulate over `10,000` orbits compared to a symplectic shadow Hamiltonian $\\tilde{H}$?",
      explanation:
        "Local truncation order measures single-step error, not long-term invariant preservation. RK4's slight imaginary-axis dissipation ($|R(i\\omega\\Delta t)|^2 \\approx 1 - (\\omega\\Delta t)^6/72$) compounds into steady secular drift over `10,000` orbits, whereas Störmer-Verlet remains exponentially close to a conserved shadow Hamiltonian $\\tilde{H}$."
      ,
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
        "For pure frictionless oscillation ($\\lambda = i\\omega$), Störmer-Verlet keeps its two-step roots on the unit circle ($|\\mu| = 1$) along $[-2i, +2i]$. What is the largest stable step size $\\Delta t$ for a stiff spring with $\\omega = 2.0\\text{ rad/s}$?",
      options: [
        "$\\Delta t \\le \\pi\\text{ s}$, matching one full oscillation period $2\\pi / \\omega$.",
        "$\\Delta t \\le \\sqrt{2}\\text{ s} \\approx 1.41\\text{ s}$, matching RK4's imaginary-axis intersection $2\\sqrt{2}/\\omega$.",
        "$\\Delta t \\le 0.5\\text{ s}$, because Verlet requires $\\omega \\Delta t \\le 1$ to keep $\\det J = 1$.",
        "$\\Delta t \\le 1.0\\text{ s}$, because neutral stability requires $\\omega \\Delta t \\le 2$."
      ],
      correctIndex: 3,
      hint: "If the scaled eigenvalue $z = i\\omega\\Delta t$ must stay inside the green segment $[-2i, +2i]$, what inequality does that impose on $\\Delta t$ when $\\omega = 2.0\\text{ rad/s}$?",
      explanation:
        "Verlet's two-step characteristic polynomial $\\mu^2 - (2 - \\omega^2\\Delta t^2)\\mu + 1 = 0$ has unit-magnitude roots if and only if $|\\omega \\Delta t| \\le 2$, giving $\\Delta t \\le 2/\\omega = 1.0\\text{ s}$. Beyond $\\omega\\Delta t = 2$, a real root exceeds magnitude `1` and blows up exponentially."
      ,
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
        "Engineer A designs a rotation-invariant potential $E_\\theta(R\\mathbf{X}) = E_\\theta(\\mathbf{X})$ and derives forces via $\\mathbf{f} = -\\nabla_{\\mathbf{X}} E_\\theta(\\mathbf{X})$. Engineer B instead constrains a force network to be rotation-invariant: $\\mathbf{f}_\\theta(R\\mathbf{X}) = \\mathbf{f}_\\theta(\\mathbf{X})$. Why is Engineer B's force law unphysical?",
      options: [
        "Forces are directional vectors that must rotate with the body ($\\mathbf{f}(R\\mathbf{X}) = R\\,\\mathbf{f}(\\mathbf{X})$); making $\\mathbf{f}$ invariant freezes force arrows to fixed world compass axes when the object turns.",
        "Potential energy must be equivariant ($E(R\\mathbf{X}) = R\\,E(\\mathbf{X})$), so Engineer A's invariant scalar energy is the one that violates Newton's laws.",
        "Taking the gradient of a rotation-invariant scalar always yields zero force everywhere.",
        "Both designs produce identical rotated forces whenever $R(\\theta) \\in SO(2)$ has $\\det R = +1$."
      ],
      correctIndex: 0,
      hint: "If you rotate an entire spring-mass cluster by `90°`, should the internal tension arrows keep pointing in their old world direction or turn by `90°` along with the springs?",
      explanation:
        "Scalar energy is rotation-invariant ($E(R\\mathbf{X}) = E(\\mathbf{X})$), and by the chain rule its gradient transforms equivariantly ($\\nabla E(R\\mathbf{X}) = R\\nabla E(\\mathbf{X})$). Forcing vector outputs to be invariant ($\\mathbf{f}(R\\mathbf{X}) = \\mathbf{f}(\\mathbf{X})$) leaves forces pinned to world axes instead of turning with the rotated body."
      ,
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
      title: "Breaking Symmetry Inside Pairwise Force Laws",
      question:
        "Consider the pairwise force model $f_i(\\mathbf{X}) = \\sum_j \\psi(\\|\\mathbf{x}_j - \\mathbf{x}_i\\|)(\\mathbf{x}_j - \\mathbf{x}_i)$, which has zero $SE(2)$ equivariance error. What happens if a developer adds the raw vertical coordinate $y_i$ as an extra input to $\\psi(\\|\\mathbf{x}_j - \\mathbf{x}_i\\|, y_i)$ for an isolated zero-gravity particle cluster?",
      options: [
        "Nothing changes, because the outer factor $(\\mathbf{x}_j - \\mathbf{x}_i)$ still forces exact $SE(2)$ equivariance.",
        "Both translation invariance and $SO(2)$ rotation equivariance break, because rotating or shifting the cluster alters $y_i$ and changes the scalar weight $\\psi$ inside the sum.",
        "Rotation equivariance stays exact, while only horizontal translations along $x$ break.",
        "Total linear momentum increases by a constant factor of $\\det R = 1$, keeping force errors at $10^{-16}$."
      ],
      correctIndex: 1,
      hint: "Substitute $\\mathbf{x}_k \\mapsto R\\mathbf{x}_k + \\mathbf{t}$ into $\\psi(\\|\\mathbf{x}_j - \\mathbf{x}_i\\|, y_i)$: does the raw coordinate $y_i$ remain unchanged so $R$ can factor cleanly outside the sum?",
      explanation:
        "For $R$ to factor outside $\\sum_j \\psi(\\cdot)(\\mathbf{x}_j - \\mathbf{x}_i)$, every input to the scalar weight $\\psi$ must be strictly invariant under rigid motions $\\mathbf{x}_k \\mapsto R\\mathbf{x}_k + \\mathbf{t}$. Injecting raw $y_i$ makes $\\psi$ depend on frame origin and compass orientation, breaking both translation invariance and $SO(2)$ equivariance."
      ,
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
      slideIds: ["intro-0-overview", "intro-1-phase-space"],
      title: "Legendre Transform From Lagrangian Action to Hamiltonian Phase Space",
      category: "theory",
      markdown:
        "Stationarity of the action $S[q] = \\int L(q, \\dot{q})\\,dt$ yields the second-order Euler-Lagrange equation $\\frac{d}{dt}(\\partial L / \\partial \\dot{q}) = \\partial L / \\partial q$. Defining conjugate momentum $p = \\partial L / \\partial \\dot{q}$ (invertible when the mass matrix $\\partial^2 L / \\partial \\dot{q}^2$ is non-singular) and applying the Legendre transform $H(q, p) = p\\dot{q} - L$ converts the system into canonical Hamiltonian form $\\dot{z} = J^{-1}\\nabla H(z)$ [@hairer2006]. Skew-symmetry of $J$ makes $\\dot{H} = \\nabla H^\\top J^{-1} \\nabla H \\equiv 0$ identically; note that this breaks for time-dependent $H(q, p, t)$ or non-holonomic constraints.",
      formula:
        "\\dot{q} = \\frac{\\partial H}{\\partial p}, \\qquad \\dot{p} = -\\frac{\\partial H}{\\partial q}, \\qquad \\frac{dH}{dt} = \\nabla H^\\top J^{-1}\\nabla H = 0",
      citations: ["hairer2006"]
    },
    {
      id: "dd-intro-2-liouville",
      slideId: "intro-2-liouville",
      title: "Symplectic Two-Form Conservation vs. Volume Preservation",
      category: "theory",
      markdown:
        "By equality of mixed partials, Hamiltonian phase velocity $\\mathbf{v} = (\\partial H/\\partial p, -\\partial H/\\partial q)$ is divergence-free ($\\nabla \\cdot \\mathbf{v} = 0$), proving Liouville's theorem $\\det(\\partial \\Phi_t / \\partial z_0) = 1$ [@hairer2006; @neal2011hmc]. A crucial mathematical subtlety in $d > 1$ degrees of freedom: volume preservation ($\\det J = 1$) is weaker than symplecticity ($J^\\top \\Omega J = \\Omega$, preserving the two-form $\\sum_i dq_i \\wedge dp_i$). By Gromov's non-squeezing theorem, symplectic maps preserve every 2D canonical projection area, which is why Hamiltonian Monte Carlo and long-horizon physics engines require symplectic integrators rather than merely volume-preserving ones.",
      formula:
        "J^\\top \\Omega J = \\Omega, \\qquad \\Omega = \\begin{pmatrix} 0 & I \\\\ -I & 0 \\end{pmatrix} \\implies \\det J = +1",
      citations: ["hairer2006", "neal2011hmc"]
    },
    {
      id: "dd-intro-3-four-integrators",
      slideId: "intro-3-four-integrators",
      title: "One-Step Jacobian Determinants Across Four Classic Integrators",
      category: "theory",
      markdown:
        "For the harmonic oscillator $\\dot{q} = p, \\dot{p} = -\\omega^2 q$, the one-step transition matrices expose each method's invariant error [@hairer2006]. Forward Euler gives $\\det M_{\\text{FE}} = 1 + \\omega^2\\Delta t^2 > 1$ (monotone energy injection), while Backward Euler is its inverse with $\\det M_{\\text{BE}} = (1 + \\omega^2\\Delta t^2)^{-1} < 1$ (artificial viscosity). RK4 matches the exact exponential through $O(\\Delta t^4)$, yet $|R(i\\omega\\Delta t)|^2 = 1 - \\frac{1}{72}(\\omega\\Delta t)^6 + \\frac{1}{576}(\\omega\\Delta t)^8 < 1$ for $0 < \\omega\\Delta t < 2\\sqrt{2}$, leaking energy slowly. Störmer-Verlet composes unit-diagonal triangular shears whose product satisfies $M^\\top \\Omega M = \\Omega$ identically.",
      formula:
        "\\det M_{\\text{FE}} = 1 + \\omega^2\\Delta t^2, \\quad \\det M_{\\text{BE}} = \\frac{1}{1 + \\omega^2\\Delta t^2}, \\quad \\det M_{\\text{Verlet}} \\equiv 1",
      citations: ["hairer2006"]
    },
    {
      id: "dd-intro-4-roadmap",
      slideId: "intro-4-roadmap",
      title: "Coupled Geometric Invariants and Stiffness-Symmetry Tradeoffs",
      category: "systems",
      markdown:
        "Production physics engines and learned neural simulators must jointly balance three competing constraints [@hairer2006; @lynch2017]. Symplectic time-stepping preserves phase-space structure yet suffers conditional stability limits ($\\omega_{\\max}\\Delta t \\le 2$) when stiff contact springs create large eigenvalue ratios $\\omega_{\\max}/\\omega_{\\min} \\gg 1$, forcing substepping or implicit midpoint schemes (which are both A-stable and symplectic, at nonlinear-solve cost). Pairing these integrators with $SE(2)/SE(3)$-equivariant force laws eliminates frame-dependent drift across arbitrary 3D robot poses.",
      formula:
        "J^\\top \\Omega J = \\Omega, \\qquad \\max_k |R(\\lambda_k\\Delta t)| \\le 1, \\qquad f(R\\mathbf{X} + \\mathbf{t}) = R\\,f(\\mathbf{X})",
      citations: ["hairer2006", "lynch2017"]
    },
    {
      id: "dd-step-1-liouville-phase-quad",
      slideId: "liouville-phase-quad",
      title: "Kick-Drift-Kick Splitting, Time Reversibility & Higher-Order Composition",
      category: "theory",
      markdown:
        "Velocity Störmer-Verlet approximates the exact flow $e^{\\Delta t(D_T + D_V)}$ of a separable Hamiltonian $H = T(p) + V(q)$ via symmetric Strang splitting $\\Phi_{\\Delta t/2}^V \\circ \\Phi_{\\Delta t}^T \\circ \\Phi_{\\Delta t/2}^V$ [@hairer2006; @neal2011hmc]. Each substep is an exact Hamiltonian flow (a triangular shear with $\\det J = 1$), so their composition is automatically symplectic and time-reversible ($\\Phi_{-\\Delta t} = \\Phi_{\\Delta t}^{-1}$), canceling all odd-order error terms. Higher-order symplectic methods (such as Yoshida's 4th-order triple composition) require at least one negative intermediate substep, which breaks positivity for dissipative or irreversible terms.",
      formula:
        "p_{n+\\frac{1}{2}} = p_n - \\frac{\\Delta t}{2}\\nabla V(q_n), \\quad q_{n+1} = q_n + \\Delta t\\,M^{-1}p_{n+\\frac{1}{2}}, \\quad p_{n+1} = p_{n+\\frac{1}{2}} - \\frac{\\Delta t}{2}\\nabla V(q_{n+1})",
      citations: ["hairer2006", "neal2011hmc"]
    },
    {
      id: "dd-bridge-2a-stability-plane",
      slideId: "bridge-2a-stability-plane",
      title: "Dahlquist Test Equation, Polynomial Blowup & Implicit A-Stability",
      category: "theory",
      markdown:
        "Diagonalizing $\\dot{\\mathbf{y}} = A\\mathbf{y}$ decouples linear dynamics into scalar Dahlquist modes $\\dot{y} = \\lambda y$ [@hairer2006]. Every explicit $s$-stage Runge-Kutta method produces a degree-$s$ polynomial $R(z) = \\sum_{k=0}^s c_k z^k$, so the maximum modulus principle guarantees $|R(z)| \\to \\infty$ as $|z| \\to \\infty$: no explicit RK method can be A-stable. Implicit methods produce rational Padé approximants $R(z) = P(z)/Q(z)$; Backward Euler ($R(z) = 1/(1-z)$) is not only A-stable across $\\mathrm{Re}(z) \\le 0$ but also L-stable ($\\lim_{z \\to -\\infty} R(z) = 0$), aggressively damping unresolved stiff transients.",
      formula:
        "R_{\\text{FE}}(z) = 1 + z, \\qquad R_{\\text{BE}}(z) = \\frac{1}{1 - z}, \\qquad R_{\\text{RK4}}(z) = 1 + z + \\frac{z^2}{2} + \\frac{z^3}{6} + \\frac{z^4}{24}",
      citations: ["hairer2006"]
    },
    {
      id: "dd-step-2-stability-region",
      slideId: "stability-region",
      title: "Imaginary-Axis Stability Limits & Dispersion Error of RK4 vs. Verlet",
      category: "systems",
      markdown:
        "Along the pure-oscillation axis $z = iy$, RK4 satisfies $|R(iy)| \\le 1$ up to $|y| = 2\\sqrt{2} \\approx 2.828$, slightly exceeding Störmer-Verlet's limit $|y| = 2$ [@hairer2006]. However, RK4 introduces weak amplitude decay ($|R(iy)| < 1$) across $(0, 2\\sqrt{2})$, whereas Störmer-Verlet's recurrence $q_{n+1} - (2 - \\omega^2\\Delta t^2)q_n + q_{n-1} = 0$ places both characteristic roots strictly on the unit circle ($|\\mu_{\\pm}| = 1$) for all $\\omega\\Delta t < 2$. Its main pathology is **numerical phase dispersion**: the discrete frequency $\\tilde{\\omega} = \\frac{1}{\\Delta t}\\arccos(1 - \\omega^2\\Delta t^2/2)$ speeds up as $\\omega\\Delta t \\to 2$, diverging right before the $\\omega\\Delta t = 2$ parametric resonance blowup.",
      formula:
        "\\mu^2 - (2 - \\omega^2\\Delta t^2)\\mu + 1 = 0 \\implies |\\mu_{\\pm}| = 1 \\iff \\omega\\Delta t \\le 2",
      citations: ["hairer2006"]
    },
    {
      id: "dd-bridge-3a-spatial-symmetry",
      slideId: "bridge-3a-spatial-symmetry",
      title: "Group Representations, Chirality & Equivariance on SO(2) vs. O(2)",
      category: "architecture",
      markdown:
        "Given a symmetry group $G$ acting via input representation $\\rho_{\\text{in}}(g)$ and output representation $\\rho_{\\text{out}}(g)$, equivariance requires $f(\\rho_{\\text{in}}(g)\\mathbf{x}) = \\rho_{\\text{out}}(g)f(\\mathbf{x})$ [@cohen2016group; @weiler2019e2cnn]. Scalars (potential energy) transform under the trivial representation $\\rho_{\\text{out}} = 1$, whereas vectors (forces) transform by the rotation matrix $R$. A subtle edge case arises with mirror reflections ($O(2)/O(3)$ vs $SO(2)/SO(3)$): polar vectors like force reverse under reflection, whereas axial pseudovectors like angular momentum and magnetic torque carry an extra $\\det(R)$ sign flip and require steerable irreducible representations.",
      formula:
        "f\\big(\\rho_{\\text{in}}(g)\\mathbf{x}\\big) = \\rho_{\\text{out}}(g)\\,f(\\mathbf{x}) \\quad \\forall g \\in G",
      citations: ["cohen2016group", "weiler2019e2cnn"]
    },
    {
      id: "dd-bridge-3b-reading-clusters",
      slideId: "bridge-3b-reading-clusters",
      title: "Axis Memorization vs. Data Augmentation Sample Complexity",
      category: "architecture",
      markdown:
        "An unconstrained MLP applying affine maps $W\\mathbf{x} + \\mathbf{b}$ and coordinate-wise ReLUs to absolute positions $(x_i, y_i)$ entangles weights with world axes [@pfaff2021; @weiler2019e2cnn]. Rotating the cluster mixes $x$ and $y$ into regions of input space the network never saw, producing spurious net forces and torques that violate momentum conservation. While $SO(2)$ data augmentation can approximate equivariance in 2D, covering the 3D rotation manifold $SO(3)$ uniformly requires orders of magnitude more samples and still leaves residual symmetry errors that compound exponentially across autoregressive rollout steps.",
      formula:
        "\\mathcal{E}_{\\text{equiv}}(\\theta) = \\frac{1}{N}\\sum_{i=1}^N \\big\\|f(R(\\theta)\\mathbf{X})_i - R(\\theta)f(\\mathbf{X})_i\\big\\|_2",
      citations: ["pfaff2021", "weiler2019e2cnn"]
    },
    {
      id: "dd-step-3-so2-equivariance",
      slideId: "so2-equivariance",
      title: "Pairwise Equivariant Message Passing & Exact Momentum Conservation",
      category: "architecture",
      markdown:
        "Parameterizing pairwise edge forces as $\\mathbf{f}_{ij} = \\psi(\\|\\mathbf{x}_j - \\mathbf{x}_i\\|_2, m_i, m_j)(\\mathbf{x}_j - \\mathbf{x}_i)$ guarantees exact $SE(2)/SE(3)$ equivariance to machine precision [@pfaff2021; @barfoot2017]. When $\\psi$ is symmetric in node attributes ($\\psi_{ij} = \\psi_{ji}$), every interaction satisfies Newton's third law ($\\mathbf{f}_{ij} = -\\mathbf{f}_{ji}$), conserving total linear momentum $\\sum_i \\mathbf{f}_i = \\mathbf{0}$ and angular momentum $\\sum_i \\mathbf{x}_i \\times \\mathbf{f}_i = \\mathbf{0}$ identically because $\\mathbf{f}_{ij}$ is central (parallel to $\\mathbf{x}_j - \\mathbf{x}_i$). Note the expressive limit: central-force layers cannot represent chiral or non-central multi-body torques without higher-order angular or steerable features.",
      formula:
        "f_{\\mathrm{eq}}(\\mathbf{X})_i = \\sum_{j \\in \\mathcal{N}(i)} \\psi\\!\\big(\\|\\mathbf{x}_j - \\mathbf{x}_i\\|_2, m_i, m_j\\big)\\,(\\mathbf{x}_j - \\mathbf{x}_i) \\implies \\sum_i f_{\\mathrm{eq}}(\\mathbf{X})_i = \\mathbf{0}",
      citations: ["pfaff2021", "barfoot2017"]
    },
    {
      id: "dd-bridge-4a-shadow-hamiltonian",
      slideId: "bridge-4a-shadow-hamiltonian",
      title: "Backward Error Analysis and Exponentially Long Shadow-Energy Bounds",
      category: "theory",
      markdown:
        "Symplectic integrators do not preserve the original Hamiltonian $H$ identically at finite $\\Delta t$; instead, Baker-Campbell-Hausdorff expansion of $\\Phi_{\\Delta t/2}^V \\circ \\Phi_{\\Delta t}^T \\circ \\Phi_{\\Delta t/2}^V$ yields an asymptotic modified **shadow Hamiltonian** $\\tilde{H} = H + \\Delta t^2 H_2 + \\Delta t^4 H_4 + \\dots$ [@hairer2006]. Although this series generally diverges, optimal truncation proves that for analytic $H$ and fixed $\\Delta t$, discrete trajectories conserve $\\tilde{H}$ to within $O(e^{-c/\\Delta t})$ over exponentially long times $t \\le O(e^{c/\\Delta t})$. Beware an important edge case: adaptive step sizes $\\Delta t_n$ chosen naively break this fixed shadow Hamiltonian and reintroduce secular energy drift.",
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
        "Rigid-body physics engines evolve 3D poses $T = (R, \\mathbf{p}) \\in SE(3)$ driven by spatial twists $\\mathcal{V} = (\\omega, v) \\in \\mathfrak{se}(3)$ [@lynch2017; @barfoot2017]. Naive Euclidean stepping $R_{k+1} = R_k + \\Delta t\\,\\dot{R}_k$ leaves the rotation manifold ($R^\\top R \\neq I$), introducing artificial scaling and shear that corrupt inertia tensors and contact normals. Updating via the closed-form Rodrigues matrix exponential $T_{k+1} = T_k \\exp(\\Delta t [\\mathcal{V}_k])$ stays strictly on $SE(3)$ without gimbal lock, and variational Lie-group integrators extend symplectic momentum conservation directly onto curved configuration manifolds.",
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
