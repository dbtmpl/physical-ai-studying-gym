import React from "react";
import {
  clamp,
  drawBadge,
  drawDashedLeader,
  drawDragHandle,
  drawPanelFrame,
  drawPillLabel,
  drawRoundedBox,
  hasLayer,
  isHandleFocused,
  PALETTE
} from "../../components/canvasPrimitives";
import {
  runFourBarLinkage,
  runWaveChainIntegrators,
  solveContactTower,
  type ContactTowerMethodResult
} from "../../sim/solidSolversExt";
import type {
  DragHandle,
  HudMetric,
  LabDefinition,
  LabInspectorProps,
  LabParams,
  SafeRect
} from "../../types/lab";

const h = React.createElement;

export interface Lab36Sim {
  playAccum: number;
  lastShowRight: boolean;
}

const WAVE_MASS = 1.0;
const WAVE_STIFF = 400;
const WAVE_N = 10;
const WAVE_OMEGA_MAX =
  2 *
  Math.sqrt(WAVE_STIFF / WAVE_MASS) *
  Math.sin(((2 * WAVE_N - 1) * Math.PI) / (2 * (2 * WAVE_N + 1)));
const WAVE_DT_CRIT = 2 / WAVE_OMEGA_MAX;

function getLab36Geometry(safe: SafeRect, showRight = true) {
  const pad = 16;
  const ax = safe.x + pad;
  const ay = safe.y + pad;
  const aw = Math.max(260, safe.w - pad * 2);
  const ah = Math.max(200, safe.h - pad * 2);
  const twoCol = showRight && aw >= 540;
  const leftW = showRight ? (twoCol ? Math.round(aw * 0.54) : aw) : aw;
  const rightX = twoCol ? ax + leftW + 12 : ax;
  const rightW = twoCol ? aw - leftW - 12 : aw;
  const topH = showRight ? (twoCol ? ah : Math.round(ah * 0.5)) : ah;
  const botY = twoCol ? ay : ay + topH + 10;
  const botH = twoCol ? ah : ah - topH - 10;
  return { ax, ay, aw, ah, twoCol, leftW, rightX, rightW, topH, botY, botH };
}

function evalWave(params: LabParams) {
  const cflFactor = Number(params.cflFactor ?? 0.75);
  return runWaveChainIntegrators({
    numMasses: WAVE_N,
    mass: WAVE_MASS,
    stiffness: WAVE_STIFF,
    dt: cflFactor * WAVE_DT_CRIT,
    steps: 80
  });
}

function evalLinkage(params: LabParams) {
  const dtMs = Number(params.linkageDtMs ?? 16);
  return runFourBarLinkage({
    dt: dtMs / 1000,
    steps: 80,
    gravity: 9.81
  });
}

function evalTower(params: LabParams) {
  const iters = Number(params.solverIters ?? 6);
  const topMassRatio = Number(params.topMassRatio ?? 6);
  return solveContactTower({
    dt: 0.016,
    iterations: iters,
    topMassRatio,
    stiffness: 10000,
    steps: 45,
    dHat: 0.016
  });
}

const Lab36Inspector: React.FC<LabInspectorProps<Lab36Sim>> = ({ params }) => {
  const mode = String(params.mode ?? "wave");
  const W = 276;
  const H = 140;

  if (mode === "contact") {
    const tower = evalTower(params);
    const methods: { label: string; res: ContactTowerMethodResult; col: string }[] = [
      { label: "Penalty", res: tower.penalty, col: PALETTE.red },
      { label: "PGS", res: tower.pgs, col: PALETTE.orange },
      { label: "XPBD", res: tower.xpbd, col: PALETTE.blue },
      { label: "MuJoCo", res: tower.mujoco, col: PALETTE.purple },
      { label: "IPC Barrier", res: tower.ipc, col: PALETTE.green }
    ];

    return h(
      "div",
      { style: { display: "flex", flexDirection: "column", gap: 8 } },
      h(
        "svg",
        {
          viewBox: `0 0 ${W} ${H}`,
          style: { width: "100%", height: "auto", display: "block" }
        },
        h("rect", {
          x: 1,
          y: 1,
          width: W - 2,
          height: H - 2,
          rx: 8,
          fill: "#f8fafc",
          stroke: PALETTE.line
        }),
        h(
          "text",
          {
            x: 12,
            y: 16,
            fontSize: 9,
            fontWeight: 700,
            fill: PALETTE.ink,
            fontFamily: "ui-monospace, monospace"
          },
          `Min Gap d_min (iters=${tower.iterations}, m=${tower.masses[3]}x)`
        ),
        h("line", {
          x1: 120,
          y1: 24,
          x2: 120,
          y2: 128,
          stroke: PALETTE.ink,
          strokeWidth: 1.3,
          strokeDasharray: "3 2"
        }),
        ...methods.map((m, idx) => {
          const y = 30 + idx * 20;
          const gapMm = m.res.minGap * 1000;
          const pxOff = clamp(gapMm * 5.0, -48, 92);
          return h(
            React.Fragment,
            { key: m.label },
            h(
              "text",
              {
                x: 12,
                y: y + 10,
                fontSize: 9.5,
                fontWeight: 600,
                fill: m.col,
                fontFamily: "ui-monospace, monospace"
              },
              m.label
            ),
            h("rect", {
              x: pxOff >= 0 ? 120 : 120 + pxOff,
              y: y + 2,
              width: Math.max(3, Math.abs(pxOff)),
              height: 10,
              rx: 3,
              fill: gapMm > 0 ? PALETTE.green : m.col
            }),
            h(
              "text",
              {
                x: 266,
                y: y + 10,
                textAnchor: "end",
                fontSize: 9,
                fill: gapMm > 0 ? PALETTE.green : PALETTE.red,
                fontFamily: "ui-monospace, monospace"
              },
              `${gapMm >= 0 ? "+" : ""}${gapMm.toFixed(2)}mm`
            )
          );
        })
      )
    );
  }

  if (mode === "linkage") {
    const link = evalLinkage(params);
    const stepIdx = clamp(Math.round(Number(params.stepCursor ?? 48)), 0, 80);
    const uSnap = link.uncorrected[stepIdx];
    const bSnap = link.baumgarte[stepIdx];
    const pSnap = link.padmm[stepIdx];

    return h(
      "div",
      { style: { display: "flex", flexDirection: "column", gap: 8 } },
      h(
        "svg",
        {
          viewBox: `0 0 ${W} ${H}`,
          style: { width: "100%", height: "auto", display: "block" }
        },
        h("rect", {
          x: 1,
          y: 1,
          width: W - 2,
          height: H - 2,
          rx: 8,
          fill: "#f8fafc",
          stroke: PALETTE.line
        }),
        h(
          "text",
          {
            x: 12,
            y: 17,
            fontSize: 10,
            fontWeight: 700,
            fill: PALETTE.ink,
            fontFamily: "ui-monospace, monospace"
          },
          `Joint Drift ||g(q)|| at Step ${stepIdx} (dt=${Number(params.linkageDtMs ?? 16)}ms)`
        ),
        ...[
          { name: "Uncorrected Vel", val: uSnap.maxDrift * 1000, col: PALETTE.red, y: 34 },
          { name: "Baumgarte Stab", val: bSnap.maxDrift * 1000, col: PALETTE.purple, y: 66 },
          { name: "P-ADMM (Kamino)", val: pSnap.maxDrift * 1000, col: PALETTE.green, y: 98 }
        ].map((row) =>
          h(
            React.Fragment,
            { key: row.name },
            h(
              "text",
              { x: 14, y: row.y + 8, fontSize: 9.5, fontWeight: 600, fill: row.col },
              `${row.name}: ${row.val.toFixed(3)} mm`
            ),
            h("rect", {
              x: 14,
              y: row.y + 13,
              width: W - 28,
              height: 10,
              rx: 5,
              fill: PALETTE.soft,
              stroke: PALETTE.line
            }),
            h("rect", {
              x: 14,
              y: row.y + 13,
              width: clamp((row.val / 120) * (W - 28), 3, W - 28),
              height: 10,
              rx: 5,
              fill: row.col
            })
          )
        )
      )
    );
  }

  // Mode A: Wave chain energy inspector
  const wave = evalWave(params);
  const stepIdx = clamp(Math.round(Number(params.stepCursor ?? 48)), 0, 80);
  const e0 = wave.newmark.initialEnergy;
  const cdRatio = wave.centralDiff.energyHistory[stepIdx] / e0;
  const beRatio = wave.backwardEuler.energyHistory[stepIdx] / e0;
  const nmRatio = wave.newmark.energyHistory[stepIdx] / e0;

  return h(
    "div",
    { style: { display: "flex", flexDirection: "column", gap: 8 } },
    h(
      "svg",
      {
        viewBox: `0 0 ${W} ${H}`,
        style: { width: "100%", height: "auto", display: "block" }
      },
      h("rect", {
        x: 1,
        y: 1,
        width: W - 2,
        height: H - 2,
        rx: 8,
        fill: "#f8fafc",
        stroke: PALETTE.line
      }),
      h(
        "text",
        {
          x: 12,
          y: 17,
          fontSize: 10,
          fontWeight: 700,
          fill: PALETTE.ink,
          fontFamily: "ui-monospace, monospace"
        },
        `Energy Ratio E(step ${stepIdx}) / E_0 · CFL=${wave.cflRatio.toFixed(2)}x`
      ),
      ...[
        {
          name: "Newmark (1/4, 1/2)",
          ratio: nmRatio,
          col: PALETTE.green,
          y: 34,
          note: `err=${(wave.newmark.maxRelativeEnergyError * 1e6).toFixed(2)}e-6`
        },
        {
          name: "Backward Euler",
          ratio: beRatio,
          col: PALETTE.blue,
          y: 66,
          note: "A-stable damped"
        },
        {
          name: "Central Diff (Exp)",
          ratio: cdRatio,
          col: wave.centralDiff.diverged ? PALETTE.red : PALETTE.orange,
          y: 98,
          note: wave.centralDiff.diverged ? "CFL BLOW-UP!" : "Symplectic"
        }
      ].map((row) =>
        h(
          React.Fragment,
          { key: row.name },
          h(
            "text",
            { x: 14, y: row.y + 8, fontSize: 9.5, fontWeight: 600, fill: row.col },
            `${row.name}: ${Number.isFinite(row.ratio) && row.ratio < 99 ? `${(row.ratio * 100).toFixed(1)}%` : ">9900%"} (${row.note})`
          ),
          h("rect", {
            x: 14,
            y: row.y + 13,
            width: W - 28,
            height: 10,
            rx: 5,
            fill: PALETTE.soft,
            stroke: PALETTE.line
          }),
          h("rect", {
            x: 14,
            y: row.y + 13,
            width: clamp((Math.min(row.ratio, 2.0) / 2.0) * (W - 28), 3, W - 28),
            height: 10,
            rx: 5,
            fill: row.col
          })
        )
      )
    )
  );
};

export const lab36IntegratorsContactSolvers: LabDefinition<Lab36Sim> = {
  slug: "time-integrators-contact-solvers",
  code: "3.6",
  pillarId: "pillar3",
  title: "Time Integrators, Linkage & Contact Solvers",
  shortTitle: "Integrators & Contact Solvers",
  subtitle:
    "Explicit CFL limits vs Backward Euler damping & Newmark-beta conservation, 4-bar P-ADMM projection, and Penalty/PGS/XPBD/MuJoCo/IPC contact.",
  tags: ["Physics Theory", "Robotics", "2026 Frontier"],
  previewKind: "newmark",
  controlsSummary:
    "Scrub step cursor and CFL dt ratio in Wave mode; dt in 4-Bar Linkage; top mass & iterations in Contact Tower.",
  landmarkPapers: ["macklin2016xpbd", "li2020ipc", "acary2008", "hughes2000fem", "deformer2026"],
  hasTransport: true,
  introPages: [
    {
      id: "intro-1-hook",
      kicker: "Numerical Mechanics",
      title: "How Timestepping Choices Decide If Vibrations Hold or Explode",
      body: "Real lossless springs conserve 100% energy, real 4-bar steel pins stay locked on circles, and real stacked blocks never interpenetrate. Every computational mechanics engine advances motion in discrete time slices `Δt`: explicit Central Difference CFL blowup, Backward Euler energy drain, linearized velocity-constraint pin tearing, and negative contact-gap sag are **purely numerical solver artifacts**.",
      callout: "Compare three time integrators carrying the exact same elastic pulse: stability alone does not guarantee energy accuracy.",
      presetPatch: {
        mode: "wave",
        cflFactor: 0.75,
        stepCursor: 15,
        linkageDtMs: 16,
        solverIters: 6,
        topMassRatio: 6
      },
      visibleLayers: ["waveChain"],
      focusHandles: [],
      hudIndices: [0, 3],
      autoPlay: true,
      camera: { scale: 1.1, nx: 0.5, ny: 0.5 }
    },
    {
      id: "intro-2-damping-guide",
      kicker: "Energy Conservation",
      title: "Backward Euler Dissipation vs Newmark-beta Conservation",
      body: "Open the Total Mechanical Energy plot underneath the spring chains. Implicit Backward Euler never blows up, yet its one-sided backward slope acts like numerical molasses, steadily draining genuine elastic energy E/E_0. Newmark-beta (with β = 1/4, γ = 1/2, equivalent to the symmetric trapezoidal rule) keeps amplification magnitude |ζ| = 1 identically, conserving energy flat at 100%.",
      callout: "Flat green Newmark-beta preserves real vibrations; decaying blue Backward Euler adds artificial damping.",
      presetPatch: {
        mode: "wave",
        cflFactor: 0.75,
        stepCursor: 60,
        linkageDtMs: 16,
        solverIters: 6,
        topMassRatio: 6
      },
      visibleLayers: ["waveChain", "energyPlot"],
      focusHandles: [],
      hudIndices: [2, 3],
      autoPlay: false,
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
    },
    {
      id: "intro-3-linkage-guide",
      kicker: "Closed Mechanisms",
      title: "Keeping 4-Bar Linkages From Tearing Off Curved Manifolds",
      body: "In a rigid 4-bar linkage, every pin must stay on a circle defined by nonlinear constraint g(q) = 0. Velocity-only projections keep joint motion tangent to the circle (J v = 0), so large timesteps drift straight off the arc and pull pins apart (red dashed chain). Baumgarte adds PD feedback spring corrections (purple), while Proximal ADMM (P-ADMM, green) iterates primal positions and dual forces together directly onto g(q) = 0.",
      callout: "Green P-ADMM locks tightly onto the exact circular joint path even under large 24 ms timesteps.",
      presetPatch: {
        mode: "linkage",
        cflFactor: 0.75,
        stepCursor: 60,
        linkageDtMs: 24,
        solverIters: 6,
        topMassRatio: 6
      },
      visibleLayers: ["linkage", "driftPlot"],
      focusHandles: [],
      hudIndices: [0, 2],
      autoPlay: false,
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
    },
    {
      id: "intro-4-contact-guide",
      kicker: "Multi-Body Contact",
      title: "Five Contact Solvers Under an 8:1 Mass Stack",
      body: "Stacking an 8 kg block on top of light 1 kg blocks exposes how five major contact solvers handle stiff mass ratios. Penalty springs sag below zero gap, Projected Gauss-Seidel (PGS) converges slowly across mass jumps, XPBD softens constraints via compliance α, and MuJoCo trades tiny slip for smooth convex optimization. Incremental Potential Contact (IPC) wraps surfaces in a C^2 log-barrier paired with continuous collision detection (CCD) so gap d_min stays strictly > 0.",
      callout: "On the gap chart, bars left of zero mean overlap; green IPC guarantees strict non-penetration.",
      presetPatch: {
        mode: "contact",
        cflFactor: 0.75,
        stepCursor: 48,
        linkageDtMs: 16,
        solverIters: 4,
        topMassRatio: 8
      },
      visibleLayers: ["tower", "gapChart"],
      focusHandles: [],
      hudIndices: [0, 4],
      autoPlay: false,
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
    }
  ],
  defaultParams: {
    mode: "wave",
    cflFactor: 0.75,
    stepCursor: 48,
    linkageDtMs: 16,
    solverIters: 6,
    topMassRatio: 6
  },
  controls: [
    {
      kind: "segment",
      key: "mode",
      label: "Solver Benchmark Mode",
      options: [
        { value: "wave", label: "A: 10-Mass Wave" },
        { value: "linkage", label: "B: 4-Bar Linkage" },
        { value: "contact", label: "C: Contact Tower" }
      ]
    },
    {
      kind: "slider",
      key: "cflFactor",
      label: "Wave Step dt / (2/w_max)",
      min: 0.3,
      max: 1.35,
      step: 0.05,
      unit: "x",
      format: (v) => v.toFixed(2),
      visibleWhen: (p) => String(p.mode ?? "wave") === "wave"
    },
    {
      kind: "slider",
      key: "stepCursor",
      label: "Time Step Cursor",
      min: 5,
      max: 80,
      step: 1,
      visibleWhen: (p) => String(p.mode ?? "wave") !== "contact"
    },
    {
      kind: "slider",
      key: "linkageDtMs",
      label: "Linkage Step dt",
      min: 4,
      max: 32,
      step: 2,
      unit: "ms",
      visibleWhen: (p) => String(p.mode ?? "wave") === "linkage"
    },
    {
      kind: "slider",
      key: "solverIters",
      label: "Contact Iterations",
      min: 2,
      max: 32,
      step: 2,
      visibleWhen: (p) => String(p.mode ?? "wave") === "contact"
    },
    {
      kind: "slider",
      key: "topMassRatio",
      label: "Top Block Mass Ratio",
      min: 1,
      max: 10,
      step: 1,
      unit: "x",
      visibleWhen: (p) => String(p.mode ?? "wave") === "contact"
    }
  ],
  presets: [
    {
      id: "wave-cfl-safe",
      label: "Wave Chain CFL Safe (0.75x)",
      description: "Newmark-beta (1/4, 1/2) preserves exact energy while Backward Euler damps high frequencies.",
      params: {
        mode: "wave",
        cflFactor: 0.75,
        stepCursor: 52,
        linkageDtMs: 16,
        solverIters: 6,
        topMassRatio: 6
      }
    },
    {
      id: "wave-cfl-blowup",
      label: "Central Diff CFL Blow-Up (1.12x)",
      description: "Crossing dt > 2 / omega_max causes checkerboard exponential divergence in Explicit Central Diff.",
      params: {
        mode: "wave",
        cflFactor: 1.12,
        stepCursor: 48,
        linkageDtMs: 16,
        solverIters: 6,
        topMassRatio: 6
      }
    },
    {
      id: "linkage-tear",
      label: "4-Bar Uncorrected Tear (24 ms)",
      description: "Velocity-only projection drifts off the circular constraint manifold while P-ADMM locks error to ~0.",
      params: {
        mode: "linkage",
        cflFactor: 0.75,
        stepCursor: 48,
        linkageDtMs: 24,
        solverIters: 6,
        topMassRatio: 6
      }
    },
    {
      id: "contact-tower-heavy",
      label: "4-Block Tower (8x Top Mass)",
      description: "Compare Penalty, low-iter PGS, XPBD, MuJoCo soft dual, and IPC strict log-barrier.",
      params: {
        mode: "contact",
        cflFactor: 0.75,
        stepCursor: 48,
        linkageDtMs: 16,
        solverIters: 4,
        topMassRatio: 8
      }
    }
  ],
  initSim: () => ({ playAccum: 0, lastShowRight: true }),
  resetSim: (sim) => {
    sim.playAccum = 0;
  },
  stepSim: (sim, dt, params) => {
    if (dt <= 0) return;
    sim.playAccum += dt;
    const mode = String(params.mode ?? "wave");
    if (mode === "wave" || mode === "linkage") {
      let cur = Number(params.stepCursor ?? 48) + dt * 14;
      if (cur > 80) cur = 5;
      params.stepCursor = Math.round(cur);
    }
  },
  getHud: (_sim, params) => {
    const mode = String(params.mode ?? "wave");

    if (mode === "contact") {
      const t = evalTower(params);
      return [
        {
          label: "Penalty min gap",
          value: (t.penalty.minGap * 1000).toFixed(2),
          unit: "mm",
          tone: t.penalty.minGap < 0 ? "red" : "green"
        },
        {
          label: "PGS min gap",
          value: (t.pgs.minGap * 1000).toFixed(2),
          unit: "mm",
          tone: t.pgs.minGap < -0.5e-3 ? "orange" : "blue"
        },
        {
          label: "XPBD min gap",
          value: (t.xpbd.minGap * 1000).toFixed(2),
          unit: "mm",
          tone: "blue"
        },
        {
          label: "MuJoCo min gap",
          value: (t.mujoco.minGap * 1000).toFixed(2),
          unit: "mm",
          tone: "purple"
        },
        {
          label: "IPC Barrier gap",
          value: `+${(t.ipc.minGap * 1000).toFixed(2)}`,
          unit: "mm",
          tone: "green"
        }
      ];
    }

    if (mode === "linkage") {
      const link = evalLinkage(params);
      const stepIdx = clamp(Math.round(Number(params.stepCursor ?? 48)), 0, 80);
      return [
        {
          label: "Uncorrected Drift",
          value: (link.uncorrected[stepIdx].maxDrift * 1000).toFixed(2),
          unit: "mm",
          tone: "red"
        },
        {
          label: "Baumgarte Drift",
          value: (link.baumgarte[stepIdx].maxDrift * 1000).toFixed(3),
          unit: "mm",
          tone: "purple"
        },
        {
          label: "P-ADMM Drift",
          value: (link.padmm[stepIdx].maxDrift * 1000).toFixed(4),
          unit: "mm",
          tone: "green"
        },
        {
          label: "Step dt",
          value: Number(params.linkageDtMs ?? 16).toFixed(0),
          unit: "ms",
          tone: "ink"
        }
      ];
    }

    const wave = evalWave(params);
    const stepIdx = clamp(Math.round(Number(params.stepCursor ?? 48)), 0, 80);
    const e0 = wave.newmark.initialEnergy;
    const cdE = wave.centralDiff.energyHistory[stepIdx] / e0;
    const beE = wave.backwardEuler.energyHistory[stepIdx] / e0;
    const nmE = wave.newmark.energyHistory[stepIdx] / e0;

    return [
      {
        label: "dt / (2/w_max)",
        value: wave.cflRatio.toFixed(2),
        unit: "x",
        tone: wave.cflRatio > 1 ? "red" : "green"
      },
      {
        label: "Central Diff E/E0",
        value: Number.isFinite(cdE) && cdE < 99 ? `${(cdE * 100).toFixed(1)}%` : "BLOWUP",
        tone: wave.centralDiff.diverged ? "red" : "orange"
      },
      {
        label: "Backward Euler E/E0",
        value: `${(beE * 100).toFixed(1)}%`,
        tone: "blue"
      },
      {
        label: "Newmark-beta E/E0",
        value: `${(nmE * 100).toFixed(4)}%`,
        tone: "green"
      }
    ];
  },
  getHandles: (safe, state) => {
    const mode = String(state.params.mode ?? "wave");

    if (mode === "contact") {
      const showRight = hasLayer(state, "gapChart");
      state.sim.lastShowRight = showRight;
      const g = getLab36Geometry(safe, showRight);
      const topMass = Number(state.params.topMassRatio ?? 6);
      const iters = Number(state.params.solverIters ?? 6);
      const leftInner = {
        x: g.ax + 12,
        y: g.ay + 36,
        w: g.leftW - 24,
        h: g.topH - 48
      };
      const rightInner = {
        x: g.rightX + 12,
        y: g.botY + 36,
        w: g.rightW - 24,
        h: g.botH - 48
      };
      const allHandles: DragHandle[] = [
        {
          id: "top_mass",
          x: leftInner.x + leftInner.w * 0.84,
          y: leftInner.y + 32 + (1 - (topMass - 1) / 9) * (leftInner.h * 0.45),
          radius: 8.5,
          label: `m_top=${topMass}x`
        }
      ];
      if (showRight) {
        allHandles.push({
          id: "solver_iters",
          x: rightInner.x + 26 + ((iters - 2) / 30) * Math.max(60, rightInner.w - 52),
          y: rightInner.y + rightInner.h - 14,
          radius: 8.5,
          label: `iters=${iters}`
        });
      }
      return allHandles.filter((hd) => isHandleFocused(state, hd.id));
    }

    if (mode === "linkage") {
      const showRight = hasLayer(state, "driftPlot");
      state.sim.lastShowRight = showRight;
      const g = getLab36Geometry(safe, showRight);
      const stepIdx = clamp(Math.round(Number(state.params.stepCursor ?? 48)), 5, 80);
      const dtMs = Number(state.params.linkageDtMs ?? 16);
      const rightInner = {
        x: g.rightX + 12,
        y: g.botY + 36,
        w: g.rightW - 24,
        h: g.botH - 48
      };
      const px0 = rightInner.x + 42;
      const pw = Math.max(60, rightInner.w - 58);
      const py0 = rightInner.y + 18;
      const ph = Math.max(60, rightInner.h - 46);
      const allHandles: DragHandle[] = showRight
        ? [
            {
              id: "step_cursor",
              x: px0 + (stepIdx / 80) * pw,
              y: py0 + ph * 0.5,
              radius: 8.5,
              label: `step=${stepIdx}`
            },
            {
              id: "linkage_dt",
              x: px0 + clamp((dtMs - 4) / 28, 0, 1) * pw,
              y: py0 + ph + 16,
              radius: 8,
              label: `dt=${dtMs} ms`
            }
          ]
        : [];
      return allHandles.filter((hd) => isHandleFocused(state, hd.id));
    }

    // Wave mode
    const showRight = hasLayer(state, "energyPlot");
    state.sim.lastShowRight = showRight;
    const g = getLab36Geometry(safe, showRight);
    const stepIdx = clamp(Math.round(Number(state.params.stepCursor ?? 48)), 5, 80);
    const cfl = Number(state.params.cflFactor ?? 0.75);
    const leftInner = {
      x: g.ax + 12,
      y: g.ay + 36,
      w: g.leftW - 24,
      h: g.topH - 48
    };
    const rightInner = {
      x: g.rightX + 12,
      y: g.botY + 36,
      w: g.rightW - 24,
      h: g.botH - 48
    };
    const px0 = rightInner.x + 42;
    const pw = Math.max(60, rightInner.w - 58);
    const py0 = rightInner.y + 18;
    const ph = Math.max(60, rightInner.h - 46);

    const allHandles: DragHandle[] = [
      {
        id: "cfl_factor",
        x: leftInner.x + 28 + clamp((cfl - 0.3) / 1.05, 0, 1) * Math.max(60, leftInner.w - 56),
        y: leftInner.y + leftInner.h - 14,
        radius: 8.5,
        label: `CFL=${cfl.toFixed(2)}x`
      }
    ];
    if (showRight) {
      allHandles.push({
        id: "step_cursor",
        x: px0 + (stepIdx / 80) * pw,
        y: py0 + ph * 0.5,
        radius: 8.5,
        label: `step=${stepIdx}`
      });
    }
    return allHandles.filter((hd) => isHandleFocused(state, hd.id));
  },
  onDrag: (handleId, ctx, sim) => {
    const g = getLab36Geometry(ctx.safe, sim.lastShowRight);

    if (handleId === "cfl_factor") {
      const leftInnerW = g.leftW - 24;
      const x0 = g.ax + 12 + 28;
      const w = Math.max(60, leftInnerW - 56);
      const frac = clamp((ctx.x - x0) / w, 0, 1);
      ctx.params.cflFactor = Math.round((0.3 + frac * 1.05) * 20) / 20;
    } else if (handleId === "step_cursor") {
      const rightInnerW = g.rightW - 24;
      const px0 = g.rightX + 12 + 42;
      const pw = Math.max(60, rightInnerW - 58);
      const frac = clamp((ctx.x - px0) / pw, 0, 1);
      ctx.params.stepCursor = clamp(Math.round(5 + frac * 75), 5, 80);
    } else if (handleId === "linkage_dt") {
      const rightInnerW = g.rightW - 24;
      const px0 = g.rightX + 12 + 42;
      const pw = Math.max(60, rightInnerW - 58);
      const frac = clamp((ctx.x - px0) / pw, 0, 1);
      ctx.params.linkageDtMs = clamp(Math.round((4 + frac * 28) / 2) * 2, 4, 32);
    } else if (handleId === "top_mass") {
      const leftInnerY = g.ay + 36;
      const leftInnerH = g.topH - 48;
      const frac = 1 - clamp((ctx.y - (leftInnerY + 32)) / (leftInnerH * 0.45), 0, 1);
      ctx.params.topMassRatio = clamp(Math.round(1 + frac * 9), 1, 10);
    } else if (handleId === "solver_iters") {
      const rightInnerW = g.rightW - 24;
      const x0 = g.rightX + 12 + 26;
      const w = Math.max(60, rightInnerW - 52);
      const frac = clamp((ctx.x - x0) / w, 0, 1);
      ctx.params.solverIters = clamp(Math.round((2 + frac * 30) / 2) * 2, 2, 32);
    }
  },
  draw: (ctx, safe, state) => {
    const mode = String(state.params.mode ?? "wave");

    if (mode === "contact") {
      const showGap = hasLayer(state, "gapChart");
      state.sim.lastShowRight = showGap;
      const g = getLab36Geometry(safe, showGap);
      const tower = evalTower(state.params);
      const leftInner = drawPanelFrame(
        ctx,
        g.ax,
        g.ay,
        g.leftW,
        g.topH,
        "4-Block Vertical Contact Stack (5 Solvers)",
        `m_top = ${tower.masses[3]}x · iters = ${tower.iterations}`,
        PALETTE.blue
      );

      ctx.save();
      ctx.beginPath();
      ctx.rect(leftInner.x, leftInner.y, leftInner.w, leftInner.h);
      ctx.clip();

      const floorY = leftInner.y + leftInner.h - 24;
      const meterScale = clamp((leftInner.h - 56) / 1.15, 70, 180);
      const cols: { label: string; res: ContactTowerMethodResult; color: string }[] = [
        { label: "Penalty", res: tower.penalty, color: PALETTE.red },
        { label: "PGS", res: tower.pgs, color: PALETTE.orange },
        { label: "XPBD", res: tower.xpbd, color: PALETTE.blue },
        { label: "MuJoCo", res: tower.mujoco, color: PALETTE.purple },
        { label: "IPC", res: tower.ipc, color: PALETTE.green }
      ];

      // Floor line
      ctx.strokeStyle = PALETTE.slate;
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(leftInner.x + 8, floorY);
      ctx.lineTo(leftInner.x + leftInner.w - 8, floorY);
      ctx.stroke();

      const colStep = (leftInner.w - 28) / cols.length;
      const blockW = clamp(colStep * 0.62, 22, 46);

      cols.forEach((col, cIdx) => {
        const cx = leftInner.x + 14 + colStep * (cIdx + 0.5);
        for (let b = 0; b < 4; b++) {
          const z = col.res.centersZ[b];
          const bh = col.res.heights[b];
          const topY = floorY - (z + 0.5 * bh) * meterScale;
          const hPx = bh * meterScale;
          const isTop = b === 3;
          drawRoundedBox(
            ctx,
            cx - blockW * 0.5,
            topY,
            blockW,
            hPx,
            3,
            {
              fill: isTop ? col.color + "38" : col.color + "1c",
              stroke: col.color,
              lineWidth: isTop ? 2.0 : 1.4
            }
          );
          if (isTop) {
            ctx.font = '700 9px ui-monospace, monospace';
            ctx.fillStyle = PALETTE.ink;
            ctx.textAlign = "center";
            ctx.fillText(`${tower.masses[3]}kg`, cx, topY + hPx * 0.5 + 3);
          }
        }
        ctx.font = '700 9.5px ui-monospace, monospace';
        ctx.fillStyle = col.color;
        ctx.textAlign = "center";
        ctx.fillText(col.label, cx, floorY + 14);
      });
      ctx.restore();

      // Right Panel: Min Gap Comparison
      if (showGap) {
        const rightInner = drawPanelFrame(
          ctx,
          g.rightX,
          g.botY,
          g.rightW,
          g.botH,
          "Minimum Contact Gap d_min (mm)",
          "IPC Log-Barrier guarantees d > 0",
          PALETTE.green
        );

        ctx.save();
        ctx.beginPath();
        ctx.rect(rightInner.x, rightInner.y, rightInner.w, rightInner.h);
        ctx.clip();

        const zeroX = rightInner.x + rightInner.w * 0.48;
        ctx.strokeStyle = PALETTE.ink;
        ctx.lineWidth = 1.4;
        ctx.setLineDash([4, 3]);
        ctx.beginPath();
        ctx.moveTo(zeroX, rightInner.y + 12);
        ctx.lineTo(zeroX, rightInner.y + rightInner.h - 28);
        ctx.stroke();
        ctx.setLineDash([]);

        const rowH = Math.max(24, (rightInner.h - 52) / cols.length);
        cols.forEach((col, idx) => {
          const y = rightInner.y + 18 + idx * rowH;
          const gapMm = col.res.minGap * 1000;
          const barW = clamp(gapMm * 9, -zeroX + rightInner.x + 64, rightInner.w - zeroX + rightInner.x - 56);
          ctx.font = '700 10px ui-monospace, monospace';
          ctx.fillStyle = col.color;
          ctx.textAlign = "left";
          ctx.fillText(col.label, rightInner.x + 8, y + 10);

          drawRoundedBox(
            ctx,
            barW >= 0 ? zeroX : zeroX + barW,
            y + 1,
            Math.max(4, Math.abs(barW)),
            13,
            4,
            { fill: gapMm > 0 ? PALETTE.green : col.color }
          );

          ctx.font = '600 9.5px ui-monospace, monospace';
          ctx.fillStyle = gapMm > 0 ? PALETTE.green : PALETTE.red;
          ctx.textAlign = "right";
          ctx.fillText(
            `${gapMm >= 0 ? "+" : ""}${gapMm.toFixed(2)} mm`,
            rightInner.x + rightInner.w - 8,
            y + 11
          );
        });
        ctx.restore();
      }

      const handles = lab36IntegratorsContactSolvers.getHandles!(safe, state);
      for (const hd of handles) {
        drawDragHandle(ctx, hd, {
          hovered: state.hoveredHandle === hd.id,
          active: state.activeHandle === hd.id,
          accent: hd.id === "top_mass" ? PALETTE.orange : PALETTE.blue
        });
      }
      return;
    }

    if (mode === "linkage") {
      const showDrift = hasLayer(state, "driftPlot");
      state.sim.lastShowRight = showDrift;
      const g = getLab36Geometry(safe, showDrift);
      const link = evalLinkage(state.params);
      const stepIdx = clamp(Math.round(Number(state.params.stepCursor ?? 48)), 0, 80);

      const leftInner = drawPanelFrame(
        ctx,
        g.ax,
        g.ay,
        g.leftW,
        g.topH,
        "4-Bar Closed Kinematic Linkage",
        `Step ${stepIdx} · dt = ${Number(state.params.linkageDtMs ?? 16)} ms`,
        PALETTE.purple
      );

      ctx.save();
      ctx.beginPath();
      ctx.rect(leftInner.x, leftInner.y, leftInner.w, leftInner.h);
      ctx.clip();

      const scale = clamp(Math.min(leftInner.w, leftInner.h) * 0.42, 48, 120);
      const ox = leftInner.cx - link.L4 * 0.5 * scale;
      const oy = leftInner.cy + scale * 0.48;
      const toPx = (x: number, y: number): [number, number] => [ox + x * scale, oy - y * scale];

      const pA = toPx(link.ax, link.ay);
      const pD = toPx(link.dx, link.dy);

      // Ground link A-D
      ctx.strokeStyle = PALETTE.slate;
      ctx.lineWidth = 3;
      ctx.beginPath();
      ctx.moveTo(pA[0], pA[1]);
      ctx.lineTo(pD[0], pD[1]);
      ctx.stroke();

      const drawBarChain = (
        snap: { xb: number; yb: number; xc: number; yc: number },
        color: string,
        dash: number[],
        lw: number
      ) => {
        const pB = toPx(snap.xb, snap.yb);
        const pC = toPx(snap.xc, snap.yc);
        ctx.save();
        ctx.strokeStyle = color;
        ctx.lineWidth = lw;
        ctx.setLineDash(dash);
        ctx.lineCap = "round";
        ctx.lineJoin = "round";
        ctx.beginPath();
        ctx.moveTo(pA[0], pA[1]);
        ctx.lineTo(pB[0], pB[1]);
        ctx.lineTo(pC[0], pC[1]);
        ctx.lineTo(pD[0], pD[1]);
        ctx.stroke();
        ctx.setLineDash([]);
        for (const [jx, jy] of [pB, pC]) {
          ctx.beginPath();
          ctx.arc(jx, jy, 4, 0, Math.PI * 2);
          ctx.fillStyle = color;
          ctx.fill();
        }
        ctx.restore();
      };

      drawBarChain(link.uncorrected[stepIdx], PALETTE.red, [5, 3], 2.2);
      drawBarChain(link.baumgarte[stepIdx], PALETTE.purple, [2, 2], 2.0);
      drawBarChain(link.padmm[stepIdx], PALETTE.green, [], 3.0);

      for (const [gx, gy] of [pA, pD]) {
        ctx.beginPath();
        ctx.arc(gx, gy, 5, 0, Math.PI * 2);
        ctx.fillStyle = PALETTE.ink;
        ctx.fill();
      }

      drawPillLabel(
        ctx,
        "Green = P-ADMM · Purple = Baumgarte · Red = Uncorrected Drift",
        leftInner.cx,
        leftInner.y + leftInner.h - 12,
        { color: PALETTE.ink, border: PALETTE.line }
      );
      ctx.restore();

      // Right Panel: Constraint Drift Curve
      if (showDrift) {
        const rightInner = drawPanelFrame(
          ctx,
          g.rightX,
          g.botY,
          g.rightW,
          g.botH,
          "Constraint Manifold Drift ||g(q)|| (mm)",
          "P-ADMM enforces zero gap",
          PALETTE.red
        );

        ctx.save();
        ctx.beginPath();
        ctx.rect(rightInner.x, rightInner.y, rightInner.w, rightInner.h);
        ctx.clip();

        const px0 = rightInner.x + 42;
        const pw = Math.max(60, rightInner.w - 58);
        const py0 = rightInner.y + 18;
        const ph = Math.max(60, rightInner.h - 46);
        const maxDriftMm = Math.max(
          20,
          ...link.uncorrected.map((s) => s.maxDrift * 1000)
        );

        ctx.strokeStyle = PALETTE.slate;
        ctx.lineWidth = 1.2;
        ctx.beginPath();
        ctx.moveTo(px0, py0);
        ctx.lineTo(px0, py0 + ph);
        ctx.lineTo(px0 + pw, py0 + ph);
        ctx.stroke();

        const plotDrift = (
          arr: { maxDrift: number }[],
          color: string
        ) => {
          ctx.beginPath();
          arr.forEach((s, idx) => {
            const x = px0 + (idx / 80) * pw;
            const y = py0 + ph * (1 - clamp((s.maxDrift * 1000) / maxDriftMm, 0, 1));
            if (idx === 0) ctx.moveTo(x, y);
            else ctx.lineTo(x, y);
          });
          ctx.strokeStyle = color;
          ctx.lineWidth = 2.2;
          ctx.stroke();
        };

        plotDrift(link.uncorrected, PALETTE.red);
        plotDrift(link.baumgarte, PALETTE.purple);
        plotDrift(link.padmm, PALETTE.green);

        const curX = px0 + (stepIdx / 80) * pw;
        drawDashedLeader(ctx, curX, py0, curX, py0 + ph, PALETTE.ink);

        ctx.restore();
      }

      const handles = lab36IntegratorsContactSolvers.getHandles!(safe, state);
      for (const hd of handles) {
        drawDragHandle(ctx, hd, {
          hovered: state.hoveredHandle === hd.id,
          active: state.activeHandle === hd.id,
          accent: PALETTE.purple
        });
      }
      return;
    }

    // MODE A: 10-Mass 1D Elastic Wave Chain
    const showEnergyPlot = hasLayer(state, "energyPlot");
    state.sim.lastShowRight = showEnergyPlot;
    const g = getLab36Geometry(safe, showEnergyPlot);
    const wave = evalWave(state.params);
    const stepIdx = clamp(Math.round(Number(state.params.stepCursor ?? 48)), 0, 80);

    const leftInner = drawPanelFrame(
      ctx,
      g.ax,
      g.ay,
      g.leftW,
      g.topH,
      "10-Mass 1D Elastic Wave Chain",
      `dt / (2/w_max) = ${wave.cflRatio.toFixed(2)}x · step ${stepIdx}`,
      wave.cflRatio > 1 ? PALETTE.red : PALETTE.blue
    );

    ctx.save();
    ctx.beginPath();
    ctx.rect(leftInner.x, leftInner.y, leftInner.w, leftInner.h);
    ctx.clip();

    const rows = [
      {
        label: "Explicit Central Diff",
        u: wave.centralDiff.displacementHistory[stepIdx],
        col: wave.centralDiff.diverged ? PALETTE.red : PALETTE.orange,
        y: leftInner.y + leftInner.h * 0.2
      },
      {
        label: "Implicit Backward Euler (Damped)",
        u: wave.backwardEuler.displacementHistory[stepIdx],
        col: PALETTE.blue,
        y: leftInner.y + leftInner.h * 0.46
      },
      {
        label: "Newmark-beta (1/4, 1/2 Exact Energy)",
        u: wave.newmark.displacementHistory[stepIdx],
        col: PALETTE.green,
        y: leftInner.y + leftInner.h * 0.72
      }
    ];

    const wallX = leftInner.x + 20;
    const spanW = Math.max(80, leftInner.w - 44);
    const spacing = spanW / (WAVE_N + 0.5);
    const uScale = spacing * 3.8;

    rows.forEach((row) => {
      ctx.font = '700 9.5px ui-monospace, monospace';
      ctx.fillStyle = row.col;
      ctx.textAlign = "left";
      ctx.fillText(row.label, wallX, row.y - 16);

      // Fixed left wall tick
      ctx.strokeStyle = PALETTE.slate;
      ctx.lineWidth = 2.2;
      ctx.beginPath();
      ctx.moveTo(wallX, row.y - 9);
      ctx.lineTo(wallX, row.y + 9);
      ctx.stroke();

      // Springs & masses
      let prevX = wallX;
      const pts: [number, number][] = [];
      for (let i = 0; i < WAVE_N; i++) {
        const restX = wallX + (i + 1) * spacing;
        const disp = clamp(row.u[i], -0.45, 0.45);
        const mx = clamp(restX + disp * uScale, wallX + 6, leftInner.x + leftInner.w - 10);
        const my = row.y - disp * 110;
        pts.push([mx, my]);

        ctx.strokeStyle = row.col + "88";
        ctx.lineWidth = 1.4;
        ctx.beginPath();
        ctx.moveTo(prevX, i === 0 ? row.y : pts[i - 1][1]);
        ctx.lineTo(mx, my);
        ctx.stroke();
        prevX = mx;
      }

      for (const [mx, my] of pts) {
        ctx.beginPath();
        ctx.arc(mx, my, 4.5, 0, Math.PI * 2);
        ctx.fillStyle = row.col;
        ctx.fill();
        ctx.strokeStyle = "#fff";
        ctx.lineWidth = 1.2;
        ctx.stroke();
      }
    });

    // Subtle CFL track along bottom of wave chain panel
    const trackX0 = leftInner.x + 28;
    const trackW = Math.max(60, leftInner.w - 56);
    const trackY = leftInner.y + leftInner.h - 14;
    const critFrac = (1.0 - 0.3) / 1.05;
    ctx.strokeStyle = PALETTE.line;
    ctx.lineWidth = 3;
    ctx.beginPath();
    ctx.moveTo(trackX0, trackY);
    ctx.lineTo(trackX0 + trackW, trackY);
    ctx.stroke();
    ctx.strokeStyle = PALETTE.red;
    ctx.lineWidth = 1.6;
    ctx.beginPath();
    ctx.moveTo(trackX0 + critFrac * trackW, trackY - 7);
    ctx.lineTo(trackX0 + critFrac * trackW, trackY + 7);
    ctx.stroke();

    ctx.restore();

    // Right Panel: Energy Conservation Plot E(t) / E_0
    if (showEnergyPlot) {
      const rightInner = drawPanelFrame(
        ctx,
        g.rightX,
        g.botY,
        g.rightW,
        g.botH,
        "Total Mechanical Energy E(t) / E_0",
        `Newmark err = ${wave.newmark.maxRelativeEnergyError.toExponential(1)}`,
        PALETTE.green
      );

      ctx.save();
      ctx.beginPath();
      ctx.rect(rightInner.x, rightInner.y, rightInner.w, rightInner.h);
      ctx.clip();

      const px0 = rightInner.x + 42;
      const pw = Math.max(60, rightInner.w - 58);
      const py0 = rightInner.y + 18;
      const ph = Math.max(60, rightInner.h - 46);
      const maxY = 2.0;

      ctx.strokeStyle = PALETTE.slate;
      ctx.lineWidth = 1.2;
      ctx.beginPath();
      ctx.moveTo(px0, py0);
      ctx.lineTo(px0, py0 + ph);
      ctx.lineTo(px0 + pw, py0 + ph);
      ctx.stroke();

      // Exact 1.0 reference line
      const yOne = py0 + ph * (1 - 1.0 / maxY);
      ctx.save();
      ctx.strokeStyle = PALETTE.ink;
      ctx.setLineDash([4, 3]);
      ctx.beginPath();
      ctx.moveTo(px0, yOne);
      ctx.lineTo(px0 + pw, yOne);
      ctx.stroke();
      ctx.restore();

      const e0 = wave.newmark.initialEnergy;
      const plotE = (hist: number[], color: string) => {
        ctx.beginPath();
        hist.forEach((e, idx) => {
          const x = px0 + (idx / 80) * pw;
          const ratio = Number.isFinite(e) ? clamp(e / e0, 0, maxY) : maxY;
          const y = py0 + ph * (1 - ratio / maxY);
          if (idx === 0) ctx.moveTo(x, y);
          else ctx.lineTo(x, y);
        });
        ctx.strokeStyle = color;
        ctx.lineWidth = 2.2;
        ctx.stroke();
      };

      plotE(
        wave.centralDiff.energyHistory,
        wave.centralDiff.diverged ? PALETTE.red : PALETTE.orange
      );
      plotE(wave.backwardEuler.energyHistory, PALETTE.blue);
      plotE(wave.newmark.energyHistory, PALETTE.green);

      const curX = px0 + (stepIdx / 80) * pw;
      drawDashedLeader(ctx, curX, py0, curX, py0 + ph, PALETTE.ink);

      ctx.font = '600 9.5px ui-monospace, monospace';
      ctx.fillStyle = PALETTE.sub;
      ctx.textAlign = "right";
      ctx.fillText("2.0", px0 - 5, py0 + 5);
      ctx.fillText("1.0", px0 - 5, yOne + 3);
      ctx.fillText("0.0", px0 - 5, py0 + ph + 3);

      drawPillLabel(ctx, "Newmark (exact 1.0)", px0 + 8, yOne - 14, {
        align: "left",
        color: PALETTE.green,
        bg: "#ffffff",
        border: PALETTE.green + "55",
        font: '600 10px ui-monospace, SFMono-Regular, Menlo, monospace',
        padX: 7,
        padY: 3
      });
      drawBadge(ctx, "Backward Euler", px0 + pw - 58, py0 + ph - 18, PALETTE.blue);

      ctx.restore();
    }

    const handles = lab36IntegratorsContactSolvers.getHandles!(safe, state);
    for (const hd of handles) {
      drawDragHandle(ctx, hd, {
        hovered: state.hoveredHandle === hd.id,
        active: state.activeHandle === hd.id,
        accent: hd.id === "cfl_factor" && wave.cflRatio > 1 ? PALETTE.red : PALETTE.blue,
        labelOffsetY: hd.id === "step_cursor" ? 24 : undefined
      });
    }
  },
  Inspector: Lab36Inspector,
  steps: [
    {
      id: "wave-cfl-explicit",
      title: "Explicit CFL Limit on a 10-Mass Elastic Chain",
      body: "We begin this solver benchmark by testing how three time-stepping schemes carry a pulse down a ten-mass spring chain. Explicit Central Difference avoids linear matrix solves, but its CFL limit requires each step to stay below the fastest spring vibration period. Drag the bottom CFL handle past the red 1.05x tick and watch the top chain turn red and blow up.",
      tryPrompt:
        "Drag the **CFL** handle (or **Wave Step**) past 1.05x to trigger the orange-to-red Central Difference blow-up.",
      presetPatch: {
        mode: "wave",
        cflFactor: 0.8,
        stepCursor: 56,
        linkageDtMs: 16,
        solverIters: 6,
        topMassRatio: 6
      },
      visibleControls: ["cflFactor", "stepCursor"],
      visibleLayers: ["waveChain"],
      focusHandles: ["cfl_factor"],
      hudIndices: [0, 1],
      usesClock: false,
      autoPlay: false,
      resetSimOnEnter: true,
      goal: {
        prompt: "Push Wave Step ratio cflFactor > 1.05x to trigger Explicit Central Difference blow-up",
        check: (_sim, params) => Number(params.cflFactor ?? 0.8) > 1.05,
        progressText: (_sim, params) => {
          const w = evalWave(params);
          return `dt / (2/w_max) = ${w.cflRatio.toFixed(2)}x / 1.05x · ${w.centralDiff.diverged ? "BLOW-UP!" : "stable"}`;
        },
        insight:
          "Exceeding 2 / omega_max amplifies the highest checkerboard eigenmode on every step until displacements blow up."
      },
      takeaway:
        "Explicit Central Difference is strictly stable only below dt <= 2 / omega_max, exploding exponentially once the fastest mesh mode is crossed.",
      whyExplanation:
        "Crossing the critical step ratio made the explicit central-difference chain explode because neighboring masses amplify the fastest mesh oscillation on every tick. Explicit solvers avoid matrix solves per step, yet this stability ceiling forces tiny timesteps on stiff structural meshes.",
      camera: { scale: 1.12, nx: 0.5, ny: 0.5 },
      formalization: {
        label: "Formalize Explicit CFL Spectral Limit",
        formula:
          "\\Delta t \\le \\Delta t_{\\text{CFL}} = \\frac{2}{\\omega_{\\max}}, \\qquad |\\zeta(\\omega\\Delta t)| \\le 1",
        note: "Beyond $\\omega_{\\max}\\Delta t > 2$, Central Difference's amplification factor leaves the unit circle and diverges on high-frequency modes [@hughes2000fem].",
        citations: ["hughes2000fem"]
      }
    },
    {
      id: "wave-damping-newmark",
      title: "Backward Euler Damping vs Newmark-beta Conservation",
      body: "While explicit stepping blows up past the CFL limit, implicit solvers remain stable at large steps, yet not all preserve energy. Numerical damping is artificial energy loss caused when a one-sided timestep rule smooths out real oscillations. Scrub the step cursor past 60 on the newly opened energy plot to contrast decaying blue Backward Euler against flat green Newmark-beta.",
      tryPrompt:
        "Scrub **Time Step Cursor** past step 60 to compare Backward Euler decay against flat Newmark energy, then answer the check.",
      presetPatch: {
        mode: "wave",
        cflFactor: 0.75,
        stepCursor: 20,
        linkageDtMs: 16,
        solverIters: 6,
        topMassRatio: 6
      },
      visibleControls: ["stepCursor", "cflFactor"],
      visibleLayers: ["waveChain", "energyPlot"],
      focusHandles: ["step_cursor", "cfl_factor"],
      hudIndices: [2, 3, 1, 0],
      usesClock: false,
      autoPlay: false,
      resetSimOnEnter: true,
      goal: {
        prompt: "Scrub Time Step Cursor to >= 60 to contrast Backward Euler damping with Newmark-beta conservation",
        check: (_sim, params) => Number(params.stepCursor ?? 20) >= 60,
        progressText: (_sim, params) => {
          const w = evalWave(params);
          const s = clamp(Math.round(Number(params.stepCursor ?? 20)), 0, 80);
          const e0 = w.newmark.initialEnergy;
          return `Step ${s}/60 · BE E/E0 = ${((w.backwardEuler.energyHistory[s] / e0) * 100).toFixed(1)}% · Newmark = ${((w.newmark.energyHistory[s] / e0) * 100).toFixed(2)}%`;
        },
        insight:
          "Newmark (1/4, 1/2) keeps spectral radius |zeta| = 1 identically, preserving quadratic mechanical energy across arbitrarily large dt."
      },
      microCheck: {
        question:
          "Which integrator solves a linear elastodynamic system unconditionally stably WITHOUT artificial numerical energy damping?",
        options: [
          "Explicit Central Difference at dt = 1.2 * (2 / omega_max)",
          "Implicit Backward Euler",
          "Newmark-beta with beta = 1/4, gamma = 1/2",
          "First-order Forward Euler"
        ],
        correctIndex: 2,
        hint: "Look at the green E/E_0 = 1.000 line in the Total Mechanical Energy plot.",
        explanation:
          "Newmark-beta with beta = 1/4, gamma = 1/2 coincides with the trapezoidal rule on linear elastodynamics: unconditionally stable for all dt > 0 with zero algorithmic damping [@hughes2000fem]."
      },
      takeaway:
        "Newmark-beta (1/4, 1/2) achieves unconditional stability with exact energy conservation, avoiding Backward Euler's artificial dissipation.",
      whyExplanation:
        "Stepping through time revealed the hidden price of Backward Euler: while it never explodes, its numerical damping steadily drains genuine elastic motion. Newmark-beta balances velocities symmetrically across each step to stay unconditionally stable while conserving mechanical energy exactly.",
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 },
      formalization: {
        label: "Formalize Newmark-beta Trapezoidal Conservation",
        formula:
          "\\mathbf{u}_{n+1} - \\mathbf{u}_n = \\frac{\\Delta t}{2}(\\mathbf{v}_n + \\mathbf{v}_{n+1}), \\qquad |\\zeta_{\\text{Newmark}}| = 1, \\quad |\\zeta_{\\text{BE}}| < 1",
        note: "Setting $\\gamma = 1/2$ eliminates numerical dissipation while $\\beta = 1/4$ ensures unconditional stability [@hughes2000fem].",
        citations: ["hughes2000fem"]
      }
    },
    {
      id: "four-bar-padmm",
      title: "4-Bar Kinematic Constraints: Baumgarte vs P-ADMM",
      bridgePages: [
        {
          id: "bridge-wave-to-linkage",
          kicker: "Concept Bridge",
          title: "From Linear Elastic Waves to Closed Rigid-Body Loops",
          body: "Steps 1 and 2 tracked unconstrained springs moving back and forth. Real machines and robot arms also contain closed kinematic loops like a 4-bar linkage, where pins must stay locked along circular arcs satisfying g(q) = 0. Enforcing only the linearized velocity rule J v = 0 pushes joints along straight tangents, so finite steps wander outward and pull pins apart. Primal-dual Proximal ADMM (P-ADMM) updates positions and constraint impulses together until g(q) = 0 holds tightly.",
          callout: "Straight-line velocity constraints drift off curved circles; nonlinear manifold projection (P-ADMM) pins joints back accurately.",
          presetPatch: { mode: "linkage", cflFactor: 0.75, stepCursor: 48, linkageDtMs: 18, solverIters: 6, topMassRatio: 6 },
          visibleLayers: ["linkage", "driftPlot"],
          focusHandles: [],
          hudIndices: [0, 2],
          autoPlay: false,
          camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
        }
      ],
      body: "Moving from linear springs to multibody mechanisms, we now test how solvers keep rigid joint loops from pulling apart. Velocity-only constraints enforce pin speeds along straight tangents, so finite steps drift off circular paths; `P-ADMM` iterates positions directly onto the exact joint circle `g(q) = 0`. Raise `dt` past `22 ms` to watch the red chain tear away from green `P-ADMM`.",
      tryPrompt:
        "Push **Linkage Step dt** to >= 22 ms (slider or bottom handle) to expose joint tearing vs green **P-ADMM**.",
      presetPatch: {
        mode: "linkage",
        cflFactor: 0.75,
        stepCursor: 48,
        linkageDtMs: 8,
        solverIters: 6,
        topMassRatio: 6
      },
      visibleControls: ["linkageDtMs", "stepCursor"],
      visibleLayers: ["linkage", "driftPlot"],
      focusHandles: ["linkage_dt", "step_cursor"],
      hudIndices: [0, 1, 2, 3],
      usesClock: true,
      autoPlay: false,
      resetSimOnEnter: true,
      goal: {
        prompt: "Raise Linkage Step dt >= 22 ms to separate uncorrected joints while P-ADMM holds drift near 0",
        check: (_sim, params) => Number(params.linkageDtMs ?? 8) >= 22,
        progressText: (_sim, params) => {
          const link = evalLinkage(params);
          const s = clamp(Math.round(Number(params.stepCursor ?? 48)), 0, 80);
          return `dt = ${Number(params.linkageDtMs ?? 8).toFixed(0)} / 22 ms · Uncorrected = ${(link.uncorrected[s].maxDrift * 1000).toFixed(1)} mm · P-ADMM = ${(link.padmm[s].maxDrift * 1000).toFixed(4)} mm`;
        },
        insight:
          "Velocity-only projections wander off curved constraint manifolds, whereas P-ADMM solves g(q) = 0 directly."
      },
      takeaway:
        "Primal-dual nonlinear projection (P-ADMM) eliminates curved joint drift where velocity-only and Baumgarte steppers tear apart.",
      whyExplanation:
        "Increasing the linkage timestep exposed how velocity-only constraints wander off curved joint paths and pull pins apart. Primal-dual P-ADMM iterates positions and constraint forces together onto the exact nonlinear manifold, keeping closed multibody mechanisms airtight at large step sizes.",
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 },
      formalization: {
        label: "Formalize Nonlinear Manifold Projection",
        formula:
          "\\mathbf{g}(\\mathbf{q}_{n+1}) = \\mathbf{0}, \\qquad \\mathbf{J}\\mathbf{v} = \\mathbf{0} \\;\\text{(tangent only)}",
        note: "Baumgarte stabilization adds tuned PD feedback against drift, whereas P-ADMM alternates primal and dual updates onto the exact nonlinear manifold [@acary2008].",
        citations: ["acary2008"]
      }
    },
    {
      id: "contact-tower-ipc",
      title: "Contact Solvers & IPC Strict Non-Penetration",
      bridgePages: [
        {
          id: "bridge-linkage-to-tower",
          kicker: "Concept Bridge",
          title: "From Two-Sided Pin Joints to One-Sided Contact Stacks",
          body: "Pinned joints act in both directions (push and pull). Stacked boxes on a floor are unilateral: surfaces can push apart when distance d approaches zero, never pull together, and high mass ratios (like an 8 kg block atop 1 kg blocks) make iterative solvers converge painfully slowly. Penalty springs sag into negative overlap, PGS and XPBD soften or drift under few iterations, and MuJoCo trades slight softness for smooth convex convergence. Incremental Potential Contact (IPC) adds a smooth log-barrier diverging to infinity as d -> 0 plus continuous collision detection (CCD) so boxes never interpenetrate.",
          callout: "Watch the gap chart: any bar below zero means overlapping solids; IPC's barrier enforces strictly positive gap d_min > 0.",
          presetPatch: { mode: "contact", cflFactor: 0.75, stepCursor: 48, linkageDtMs: 16, solverIters: 4, topMassRatio: 6 },
          visibleLayers: ["tower", "gapChart"],
          focusHandles: [],
          hudIndices: [0, 4],
          autoPlay: false,
          camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
        }
      ],
      body: "Having kept pinned joints locked together, we finish by stress-testing five solvers that keep stacked bodies from sinking into one another. Incremental Potential Contact (`IPC`) wraps surfaces in a smooth log-barrier `b(d)` rising toward infinity at zero distance, forbidding overlap altogether. Drag the top mass handle past `7x` and compare negative red/orange bars against green `IPC`.",
      tryPrompt:
        "Raise **Top Block Mass Ratio** to >= 7x (or drag **m_top** upward) and compare negative penetrations against green **IPC**.",
      presetPatch: {
        mode: "contact",
        cflFactor: 0.75,
        stepCursor: 48,
        linkageDtMs: 16,
        solverIters: 6,
        topMassRatio: 2
      },
      visibleControls: ["topMassRatio", "solverIters"],
      visibleLayers: ["tower", "gapChart"],
      focusHandles: ["top_mass", "solver_iters"],
      hudIndices: [0, 1, 3, 4],
      usesClock: false,
      autoPlay: false,
      resetSimOnEnter: true,
      goal: {
        prompt: "Raise Top Block Mass Ratio >= 7x to stress the stack and verify IPC keeps d_min > 0",
        check: (_sim, params) => Number(params.topMassRatio ?? 2) >= 7,
        progressText: (_sim, params) => {
          const t = evalTower(params);
          return `m_top = ${t.masses[3]}x / 7x · Penalty = ${(t.penalty.minGap * 1000).toFixed(2)} mm · IPC = +${(t.ipc.minGap * 1000).toFixed(2)} mm`;
        },
        insight:
          "IPC's C^2 log-barrier diverges as d -> 0, pairing with CCD line search so penetration is impossible at any mass ratio."
      },
      takeaway:
        "IPC log-barrier potentials and CCD step filtering guarantee strict non-penetration d > 0 where Penalty, PGS, XPBD, and MuJoCo soften or sag.",
      whyExplanation:
        "Piling a heavy block on top with few iterations caused penalty springs and iterative solvers to sag into penetration, whereas IPC's log-barrier held a strictly positive gap. Strict non-penetration guarantees eliminate mesh tunneling and preserve clean contact geometry under extreme mass ratios.",
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 },
      formalization: {
        label: "Formalize XPBD Compliance, MuJoCo Dual & IPC Barrier",
        formula:
          "\\tilde{\\alpha} = \\frac{1}{k\\,\\Delta t^2}, \\qquad b(d) = -(d - \\hat{d})^2 \\ln\\!\\left(\\frac{d}{\\hat{d}}\\right) \\; (0 < d < \\hat{d})",
        note: "XPBD regularizes constraints via compliance [@macklin2016xpbd], while IPC enforces $d > 0$ via $C^2$ log-barriers and CCD, which is vital for differentiable contact [@li2020ipc; @deformer2026].",
        citations: ["macklin2016xpbd", "li2020ipc", "deformer2026"]
      }
    }
  ],
  masteryQuiz: [
    {
      id: "lab36-q1",
      kicker: "Concept Check",
      title: "Explicit Central Difference Stability Limit",
      question:
        "On a 10-mass elastic spring chain whose highest modal frequency is ω_max, what happens when Explicit Central Difference uses timestep Δt > 2 / ω_max?",
      options: [
        "It adds harmless numerical damping that settles vibrations smoothly.",
        "It conserves total energy at exactly 1.000 indefinitely.",
        "Its amplification factor leaves the unit circle, making the highest frequency mode blow up exponentially.",
        "It automatically switches to Newmark-beta integration."
      ],
      correctIndex: 2,
      hint: "Check the red-zone CFL ratio threshold on the wave benchmark.",
      explanation:
        "Explicit Central Difference requires |ζ(ωΔt)| <= 1, which fails strictly when ω_max * Δt > 2, causing exponential checkerboard blowup.",
      presetPatch: { mode: "wave", cflFactor: 1.15, stepCursor: 56, linkageDtMs: 16, solverIters: 6, topMassRatio: 6 },
      visibleLayers: ["waveChain"],
      camera: { scale: 1.08, nx: 0.5, ny: 0.5 }
    },
    {
      id: "lab36-q2",
      kicker: "Concept Check",
      title: "Hidden Drawback of Implicit Backward Euler",
      question:
        "Implicit Backward Euler stays stable even for very large timesteps Δt. What unwanted artifact does it introduce on an undamped elastic spring chain?",
      options: [
        "Artificial numerical damping (|ζ| < 1) that steadily drains real mechanical vibration energy.",
        "Exponential energy gain that doubles amplitude every step.",
        "Strict interpenetration of adjacent masses.",
        "Zero stability above Δt = 2 / ω_max."
      ],
      correctIndex: 0,
      hint: "Watch the blue energy curve drop below E/E_0 = 1.0 as step cursor moves rightward.",
      explanation:
        "Backward Euler has spectral radius |ζ| = 1 / sqrt(1 + ω^2 Δt^2) < 1, which stabilizes stiff systems by artificially dissipating genuine oscillatory energy.",
      presetPatch: { mode: "wave", cflFactor: 0.75, stepCursor: 65, linkageDtMs: 16, solverIters: 6, topMassRatio: 6 },
      visibleLayers: ["waveChain", "energyPlot"],
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
    },
    {
      id: "lab36-q3",
      kicker: "Concept Check",
      title: "Why Velocity-Only 4-Bar Constraints Tear Apart",
      question:
        "Why does enforcing only the tangent velocity constraint J v = 0 let a 4-bar linkage pull its pins apart at large timesteps?",
      options: [
        "Because velocity constraints force all joint angles to zero degrees.",
        "Because Newmark-beta breaks circular geometry.",
        "Because pins lose mass whenever angular velocity increases.",
        "Because stepping along straight velocity tangents drifts linearly off the curved circular constraint manifold g(q) = 0."
      ],
      correctIndex: 3,
      hint: "Imagine walking one big step straight along the tangent line of a circle: where do you end up relative to the circle?",
      explanation:
        "A straight tangent move always lands outside a circle of finite curvature; without nonlinear position projection (such as P-ADMM), errors accumulate every step.",
      presetPatch: { mode: "linkage", cflFactor: 0.75, stepCursor: 60, linkageDtMs: 24, solverIters: 6, topMassRatio: 6 },
      visibleLayers: ["linkage", "driftPlot"],
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
    },
    {
      id: "lab36-q4",
      kicker: "Concept Check",
      title: "Role of Compliance in XPBD",
      question:
        "In Extended Position-Based Dynamics (XPBD), how does inverse stiffness compliance α_tilde = 1 / (k * Δt^2) improve over classic PBD?",
      options: [
        "It decouples effective physical stiffness from iteration count and timestep Δt.",
        "It guarantees zero gap penetration without collision detection.",
        "It eliminates gravity on top blocks of a heavy stack.",
        "It turns unilateral contact into bilateral pin joints."
      ],
      correctIndex: 0,
      hint: "Think about what changes if you halve Δt or double solver iterations in unregularized position constraints.",
      explanation:
        "Scaling compliance by 1 / (k * Δt^2) links constraint softness directly to physical spring stiffness k instead of making parts artificially stiffer at small timesteps.",
      presetPatch: { mode: "contact", cflFactor: 0.75, stepCursor: 48, linkageDtMs: 16, solverIters: 6, topMassRatio: 6 },
      visibleLayers: ["tower", "gapChart"],
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
    },
    {
      id: "lab36-q5",
      kicker: "Concept Check",
      title: "How IPC Guarantees Strict Non-Penetration",
      question:
        "What two mechanisms allow Incremental Potential Contact (IPC) to guarantee strictly positive gap d > 0 even under an 8:1 heavy-on-light block stack?",
      options: [
        "Increasing explicit CFL step size and turning off friction.",
        "A smooth C^2 log-barrier potential diverging as d -> 0 combined with continuous collision detection (CCD) line search.",
        "Replacing lower blocks with infinitely heavy walls.",
        "Applying Backward Euler damping until the top block stops moving."
      ],
      correctIndex: 1,
      hint: "Look at the ln(d / d_hat) barrier formula and ask how line search avoids stepping across d = 0.",
      explanation:
        "IPC makes overlap infinitely costly via a C^2 log-barrier activated inside d_hat, while CCD caps each Newton line search step so surfaces can never tunnel past d = 0.",
      presetPatch: { mode: "contact", cflFactor: 0.75, stepCursor: 48, linkageDtMs: 16, solverIters: 4, topMassRatio: 8 },
      visibleLayers: ["tower", "gapChart"],
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
    }
  ],
  diveDeeper: [
    {
      id: "dd-newmark-cfl",
      title: "Spectral Radius, CFL & Newmark-beta",
      category: "theory",
      markdown:
        "For modal frequency $\\omega$, Explicit Central Difference amplification has $|\\zeta| \\le 1$ iff $\\omega\\Delta t \\le 2$. Backward Euler satisfies $|\\zeta| = (1 + \\omega^2\\Delta t^2)^{-1/2} < 1$ (dissipative), whereas Newmark $(\\frac{1}{4}, \\frac{1}{2})$ preserves $|\\zeta| = 1$ identically [@hughes2000fem].",
      formula:
        "\\Delta t_{\\text{CFL}} = \\frac{2}{\\omega_{\\max}}, \\qquad \\mathbf{u}_{n+1} - \\mathbf{u}_n = \\frac{\\Delta t}{2}(\\mathbf{v}_n + \\mathbf{v}_{n+1})",
      citations: ["hughes2000fem"]
    },
    {
      id: "dd-xpbd-mujoco",
      title: "XPBD Compliance & MuJoCo Convex Dual",
      category: "architecture",
      markdown:
        "XPBD [@macklin2016xpbd] achieves timestep-consistent stiffness via $\\tilde{\\alpha} = (k \\Delta t^2)^{-1}$, while MuJoCo and nonsmooth mechanics solvers [@acary2008] regularize the Delassus matrix $\\mathbf{W} + \\mathbf{R}$ to guarantee strict convexity.",
      formula:
        "\\Delta\\lambda = \\frac{-C(\\mathbf{x}) - \\tilde{\\alpha}\\lambda}{\\nabla C \\mathbf{M}^{-1}\\nabla C^T + \\tilde{\\alpha}}, \\qquad \\min_{\\boldsymbol{\\lambda}\\ge 0} \\tfrac{1}{2}\\boldsymbol{\\lambda}^T(\\mathbf{W}+\\mathbf{R})\\boldsymbol{\\lambda} + \\boldsymbol{\\lambda}^T\\mathbf{r}",
      citations: ["macklin2016xpbd", "acary2008"]
    },
    {
      id: "dd-ipc-barrier",
      title: "IPC Log-Barrier & Differentiable Contact",
      category: "systems",
      markdown:
        "By keeping every Newton step inside the strictly feasible interior $d > 0$ via continuous collision detection (`CCD`), IPC [@li2020ipc] eliminates tunneling and provides smooth gradients for neural contact correctors such as DeFormer [@deformer2026].",
      formula:
        "b(d) = \\begin{cases} -(d - \\hat{d})^2 \\ln(d / \\hat{d}), & 0 < d < \\hat{d} \\\\ 0, & d \\ge \\hat{d} \\end{cases}",
      citations: ["li2020ipc", "deformer2026"]
    }
  ]
};
