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

function computeLayoutForMode(safe: SafeRect, layoutMode: Lab05LayoutMode): Lab05Layout {
  const margin = 16;
  const gap = 10;
  const baseX = safe.x + margin;
  const baseY = safe.y + margin;
  const innerW = Math.max(180, safe.w - margin * 2);
  const innerH = Math.max(180, safe.h - margin * 2);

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
      ? Math.round((innerH - gap * 2) * 0.64)
      : Math.round((innerH - gap) * 0.6);
  const botH =
    layoutMode === "full_equiv"
      ? innerH
      : isTopOnly
      ? 0
      : Math.max(96, innerH - topH - (stackedTop ? gap * 2 : gap));

  const phaseFrame = stackedTop
    ? { x: baseX, y: baseY, w: innerW, h: Math.max(90, Math.round((topH - gap) * 0.5)) }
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
        h: Math.max(90, topH - phaseFrame.h - gap)
      }
    : {
        x: baseX + phaseFrame.w + gap,
        y: baseY,
        w: innerW - gap - phaseFrame.w,
        h: topH
      };

  const phasePlot = {
    x: phaseFrame.x + 36,
    y: phaseFrame.y + 40,
    w: Math.max(80, phaseFrame.w - 48),
    h: Math.max(52, phaseFrame.h - 56),
    qLim: 3.1,
    pLim: 3.8
  };

  const stabPlot = {
    x: stabFrame.x + 36,
    y: stabFrame.y + 40,
    w: Math.max(80, stabFrame.w - 48),
    h: Math.max(52, stabFrame.h - 56),
    reMin: -3.2,
    reMax: 1.4,
    imMin: -2.9,
    imMax: 2.9
  };

  const eqY = layoutMode === "full_equiv" ? baseY : baseY + topH + gap;
  const eqFrame = { x: baseX, y: eqY, w: innerW, h: botH };
  const eqInnerY = eqFrame.y + 38;
  const eqInnerH = Math.max(64, eqFrame.h - 46);
  const compactEq = eqFrame.w < 420;
  const dialR = compactEq
    ? Math.min(26, Math.max(20, eqInnerH * 0.28))
    : layoutMode === "full_equiv"
    ? Math.min(52, Math.max(28, eqInnerH * 0.22))
    : Math.min(34, Math.max(24, eqInnerH * 0.36));
  const rotDial = {
    cx: eqFrame.x + eqFrame.w - dialR - (compactEq ? 14 : 24),
    cy: eqInnerY + eqInnerH * 0.5,
    r: dialR
  };

  const stencilAvailW = Math.max(120, rotDial.cx - dialR - (compactEq ? 12 : 24) - (eqFrame.x + 12));
  const stencilScale =
    layoutMode === "full_equiv"
      ? Math.min(eqInnerH * 0.36, stencilAvailW * 0.21)
      : Math.min(eqInnerH * 0.48, stencilAvailW * 0.22);
  const eqLeftCenter = {
    x: eqFrame.x + 12 + stencilAvailW * 0.25,
    y: eqInnerY + eqInnerH * 0.5,
    scale: stencilScale
  };
  const eqRightCenter = {
    x: eqFrame.x + 12 + stencilAvailW * 0.72,
    y: eqInnerY + eqInnerH * 0.5,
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
    x: plot.x + clamp(tx, 0, 1) * plot.w,
    y: plot.y + (1 - clamp(ty, 0, 1)) * plot.h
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
  const eLim = Math.min(2.5, maxAbsE * 1.15);

  const toPath = (arr: number[]) =>
    arr
      .map((v, i) => {
        const px = padL + (i / Math.max(1, arr.length - 1)) * pw;
        const norm = clamp(v / eLim, -1, 1);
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
      }),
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
      title: "Tracking a Swinging Pendulum in Phase Space",
      body: "On the left is a physical frictionless swinging pendulum; on the right is its **phase space** map, plotting momentum `p` (speed) vertically against angle `q` (lean) horizontally. Each dot in phase space is one complete snapshot of motion, and the faint gray ovals mark closed constant-energy orbits `H` (kinetic plus potential) that a real frictionless pendulum traces forever.",
      callout: "One point (q, p) captures both position and speed; a closed gray oval means energy stays perfectly constant.",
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
      title: "Why Standard Time Steppers Leak Energy",
      body: "Suppose instead of tracking one pendulum, you start a tiny dashed box of slightly different nearby initial states (area A₀). Liouville's theorem states that exact frictionless physics can stretch or twist that box into a thin ribbon, yet its area never changes (A_T / A₀ = 1.0000). Forward Euler's outward spiral (inventing fake energy) and Backward Euler's inward shrink (acting like fake friction) are **purely numerical time-stepping artifacts**; Störmer-Verlet splits each step into kick-drift-kick shears with Jacobian det J = 1 exactly.",
      callout: "A swelling red box reveals artificial energy growth; Störmer-Verlet locks area ratio A_T / A₀ at 1.0000.",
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
      id: "intro-3-stability",
      kicker: "Visual Guide",
      title: "Reading the Complex Stability Map |R(z)| ≤ 1",
      body: "Beyond area drift, every numerical stepper fails if time step Δt is too large for the fastest vibration frequency ω. Writing a small linear mode as ẏ = λy, damped decay has negative real part Re(λ) < 0 and pure lossless swings sit right on the vertical imaginary axis (λ = iω). One time step multiplies that mode by an amplification factor R(z) at scaled step z = λΔt. Inside the shaded region on the right, |R(z)| ≤ 1 keeps solutions bounded; outside, errors explode exponentially.",
      callout: "Pure oscillations live on the vertical imaginary axis; crossing outside |R(z)| ≤ 1 triggers runaway blowup.",
      presetPatch: {
        hamiltonian: "spring",
        integrator: "rk4",
        omega: 1.8,
        dt: 0.28,
        steps: 45,
        rotThetaDeg: 0
      },
      visibleLayers: ["phase", "stability"],
      focusHandles: [],
      hudIndices: [0, 2],
      autoPlay: false,
      camera: { scale: 1.04, nx: 0.50, ny: 0.50 }
    },
    {
      id: "intro-4-equiv",
      kicker: "Geometric Symmetry",
      title: "Force Laws That Rotate With the Physical System",
      body: "A second fundamental law governs space rather than time: if you rotate a physical cluster of interacting particles by angle θ (a 2D rotation in the group SO(2)), every internal force arrow must rotate by the exact same angle θ. Green arrows built only from pairwise distances ‖x_j − x_i‖ and relative vectors (x_j − x_i) turn in lockstep with the cluster. Dashed orange arrows come from a raw-coordinate model fed absolute (x, y) numbers, which memorizes screen orientation and points the wrong way when rotated.",
      callout: "Relative pairwise vectors keep rotation error near zero while raw absolute coordinates break as soon as the frame turns.",
      presetPatch: {
        hamiltonian: "pendulum",
        integrator: "verlet",
        omega: 1.8,
        dt: 0.28,
        steps: 45,
        rotThetaDeg: 75
      },
      visibleLayers: ["equiv"],
      focusHandles: [],
      hudIndices: [3, 4],
      autoPlay: false,
      camera: { scale: 1.12, nx: 0.52, ny: 0.50 }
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
      body: "In our intro, we tracked a pendulum's angle q and momentum p as a point orbiting along constant-energy ovals. Start with a tiny dashed box of nearby initial states (area A₀). By Liouville's theorem, exact frictionless mechanics can shear or stretch that box, yet its area never changes. One step of Forward Euler pushes straight along the old tangent, so the Jacobian determinant det J = 1 + ω²Δt² exceeds 1 and inflates the red box. Störmer-Verlet alternates half-kick, full-drift, and half-kick shears so det J = 1 exactly. Switch to Störmer-Verlet to lock area ratio A_T/A₀ at 1.0000.",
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
        "Switching from Forward Euler to Störmer-Verlet snapped the phase-space area ratio from spiraling inflation back to 1.0000. Forward Euler adds fake energy every step, while Backward Euler drains it like hidden friction. In long-horizon orbital, molecular, and rigid-body simulations, symplectic splitting keeps conservative oscillations bounded without distorting the physics.",
      camera: { scale: 1.10, nx: 0.50, ny: 0.50 },
      formalization: {
        label: "Formalize Liouville Area & Störmer-Verlet",
        formula:
          "\\det\\!\\left(\\frac{\\partial(q_{n+1}, p_{n+1})}{\\partial(q_n, p_n)}\\right) = 1, \\qquad p_{n+1/2} = p_n - \\frac{\\Delta t}{2}\\nabla V(q_n)",
        note: "Forward Euler has $\\det J > 1$ (blowup) and Backward Euler has $\\det J < 1$ (damping), whereas Störmer-Verlet preserves a nearby shadow Hamiltonian [@hairer2006].",
        citations: ["hairer2006"]
      }
    },
    {
      id: "stability-region",
      title: "Complex Stability Regions |R(z)| ≤ 1",
      body: "Step 1 showed how each integrator treats phase-space area; next we ask how large a time step Δt a solver can survive before blowing up. Linearizing a vibrating mode gives ẏ = λy, where the eigenvalue λ encodes both damping (negative horizontal part Re(λ) < 0) and oscillation frequency (vertical imaginary part Im(λ) = ω). Multiplying by step size gives dimensionless z = λΔt, and each step multiplies amplitude by R(z). Drag the blue z handle outside the shaded |R(z)| ≤ 1 contour to watch growth exceed 1.0.",
      tryPrompt: "Drag the eigenvalue handle z outside the shaded |R(z)| ≤ 1 region (or raise Δt).",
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
        "Dragging the scaled eigenvalue z = λΔt across the shaded boundary flipped |R(z)| above 1, showing why even 4th-order RK4 blows up when Δt is too large for stiff modes. Every explicit solver has a finite stability footprint, so step size must be matched to the system's fastest frequency ω.",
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
          id: "bridge-time-to-space",
          kicker: "Concept Bridge",
          title: "From Time Symmetry to Spatial Rotation Symmetry",
          body: "Steps 1 and 2 tackled time discretization: preserving phase-space area (A_T/A₀ = 1) and keeping scaled eigenvalues z = λΔt inside |R(z)| ≤ 1. Now we switch from time symmetry to spatial symmetry. In 2D geometry, SO(2) means all pure rotations by angle θ around the origin, while SE(2) adds translations. Writing particle positions as X and rotation matrix as R(θ), an equivariant force law obeys f(RX) = Rf(X), meaning rotating the cluster rotates every output force arrow identically. In the next screen, read ||f_eq(RX) − Rf_eq(X)|| as the exact misalignment error.",
          callout: "Green arrows compute pairwise relative vectors (x_j − x_i) so rotation error stays ~10⁻¹⁶; orange arrows read raw (x, y) coordinates.",
          presetPatch: {
            hamiltonian: "pendulum",
            integrator: "verlet",
            omega: 1.8,
            dt: 0.28,
            steps: 45,
            rotThetaDeg: 36
          },
          visibleLayers: ["equiv"],
          focusHandles: [],
          hudIndices: [3, 4],
          autoPlay: false,
          camera: { scale: 1.08, nx: 0.52, ny: 0.50 }
        }
      ],
      body: "On the left, you see a cluster of particles at reference orientation θ = 0° with internal force arrows. On the right, the exact same cluster is rotated by angle θ. Because a pairwise kernel builds forces from invariant distances ‖x_j − x_i‖ multiplied by relative vectors (x_j − x_i), its green arrows turn identically with the cluster. A raw-coordinate MLP takes absolute (x, y) numbers, so rotating the frame produces distorted orange dashed arrows. Spin the purple dial to ≥ 60° and watch both errors.",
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
        "Spinning the coordinate frame left the green relative-vector force model exact to machine precision (~10⁻¹⁶) while the raw-coordinate model's predictions drifted badly. Encoding pairwise geometric symmetry directly into the model guarantees physical laws behave identically from any viewpoint without needing augmented training rotations.",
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
      title: "Hamiltonian Rollouts & Equivariant Control",
      body: "Steps 1 to 3 separated three pillars of trustworthy simulation: phase-space area preservation, eigenvalue step stability, and rotation equivariance. Here all three panels appear coupled together. Backward error analysis shows Störmer-Verlet follows a nearby conserved energy called a shadow Hamiltonian H̃ = H + Δt²H₂ + ..., keeping oscillations bounded indefinitely. On the stability map, notice Verlet's highlighted green vertical segment [−2i, +2i] along the imaginary axis where amplification stays exactly |μ| = 1.",
      tryPrompt: "Explore the coupled Phase, Stability, and SO(2) views, then answer the concept check.",
      presetPatch: {
        hamiltonian: "spring",
        integrator: "verlet",
        omega: 2.2,
        dt: 0.34,
        steps: 60,
        rotThetaDeg: -60
      },
      visibleControls: ["hamiltonian", "integrator", "dt"],
      visibleLayers: ["phase", "stability", "equiv"],
      canvasStage: "synthesis",
      focusHandles: ["initState", "eigenZ", "rotAngle"],
      hudIndices: [0, 1, 2, 3],
      usesClock: true,
      autoPlay: true,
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
        "Störmer-Verlet keeps its amplification factor exactly on the unit circle along the imaginary axis while preserving a nearby shadow Hamiltonian, avoiding both blowup and artificial damping. Pairing symplectic time stepping with equivariant forces gives rigid-body and molecular rollouts both long-term energy stability and frame invariance.",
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
      drawPanelFrame(
        ctx,
        layout.phaseFrame.x,
        layout.phaseFrame.y,
        layout.phaseFrame.w,
        layout.phaseFrame.h,
        `Phase Space (q, p): ${ham === "pendulum" ? "Nonlinear Pendulum" : "Stiff Spring"}`,
        `det J: ${integ === "verlet" ? "1.0000" : integ === "forward_euler" ? "> 1" : integ === "backward_euler" ? "< 1" : "~1"}`,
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

      const areaRatio = res.areaFinal / Math.max(1e-12, res.areaInitial);
      drawPillLabel(
        ctx,
        `Area A_T/A₀ = ${areaRatio.toFixed(4)}`,
        pp.x + pp.w - 8,
        pp.y + 13,
        {
          align: "right",
          color: integ === "verlet" ? PALETTE.green : accent,
          border: (integ === "verlet" ? PALETTE.green : accent) + "66"
        }
      );

      // Axis captions
      ctx.font = '500 9px ui-monospace, SFMono-Regular, Menlo, monospace';
      ctx.fillStyle = PALETTE.mute;
      ctx.textAlign = "center";
      ctx.fillText("q (angle / disp)", pp.x + pp.w * 0.5, pp.y + pp.h + 10);
      ctx.textAlign = "right";
      ctx.fillText("p", pp.x - 6, pp.y + 10);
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
        null,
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

      // Rotation dial circle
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
      ctx.restore();
    }

    // Handles
    const handles = buildHandles(safe, state);
    for (const h of handles) {
      const hAccent =
        h.id === "initState"
          ? accent
          : h.id === "eigenZ"
          ? PALETTE.blue
          : PALETTE.purple;
      drawDragHandle(ctx, h, {
        accent: hAccent,
        hovered: state.hoveredHandle === h.id,
        active: state.activeHandle === h.id
      });
    }
  }
};
