import React from "react";
import {
  clamp,
  computeResponsiveTwoPanels,
  drawDashedLeader,
  drawDragHandle,
  drawPanelFrame,
  drawPillLabel,
  drawPillRow,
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
  const layout = computeResponsiveTwoPanels(safe, true, showRight, {
    pad: 14,
    gap: 10,
    leftFrac: 0.54,
    topFrac: 0.5,
    minSideBySideW: 540
  });
  return {
    left: layout.left,
    right: layout.right,
    stacked: layout.stacked
  };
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
          const isZeroGap = Math.abs(gapMm) < 1e-4;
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
            isZeroGap
              ? h("line", {
                  x1: 120,
                  y1: y + 1,
                  x2: 120,
                  y2: y + 13,
                  stroke: m.col,
                  strokeWidth: 1.5
                })
              : h("rect", {
                  x: pxOff >= 0 ? 120 : 120 + pxOff,
                  y: y + 2,
                  width: Math.abs(pxOff),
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
          `Joint Drift ‖g(q)‖ at Step ${stepIdx} (Δt=${Number(params.linkageDtMs ?? 16)}ms)`
        ),
        ...[
          { name: "Uncorrected Vel", val: uSnap.maxDrift * 1000, col: PALETTE.red, y: 34 },
          { name: "Baumgarte Stab", val: bSnap.maxDrift * 1000, col: PALETTE.purple, y: 66 },
          { name: "P-ADMM", val: pSnap.maxDrift * 1000, col: PALETTE.green, y: 98 }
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
              width: row.val <= 1e-4 ? 0 : clamp((row.val / 120) * (W - 28), 3, W - 28),
              height: 10,
              rx: 5,
              fill: row.col
            }),
            row.val <= 1e-4
              ? h("line", {
                  x1: 14,
                  y1: row.y + 12,
                  x2: 14,
                  y2: row.y + 24,
                  stroke: row.col,
                  strokeWidth: 1.5
                })
              : null
          )
        )
      )
    );
  }

  // Wave chain energy inspector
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
        `Energy Ratio E(step ${stepIdx}) / E₀ · CFL=${wave.cflRatio.toFixed(2)}x`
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
    "Explicit CFL limits vs Backward Euler damping & Newmark-β conservation, 4-bar P-ADMM projection, and Penalty/PGS/XPBD/MuJoCo/IPC contact.",
  tags: ["Physics Theory", "Robotics", "2026 Frontier"],
  previewKind: "newmark",
  controlsSummary:
    "Scrub step cursor and CFL Δt ratio in Wave mode; Δt in 4-Bar Linkage; top mass & iterations in Contact Tower.",
  landmarkPapers: ["macklin2016xpbd", "li2020ipc", "acary2008", "hughes2000fem", "deformer2026"],
  hasTransport: true,
  introPages: [
    {
      id: "intro-0-overview",
      kicker: "Big Picture",
      title: "Overview: Integrators & Contact Solvers",
      body: "In real physics, an ideal frictionless spring keeps `100%` of its mechanical energy forever, rigid steel linkage pins never pull apart, and heavy stacked blocks never sink through each other. In this lab, you will explore how discrete computer solvers march elastic waves, closed robot linkages, and heavy block stacks forward in time, and why each solver's design choice trades stability, energy, and strict non-penetration.",
      callout: "Explicit CFL limits vs Backward Euler damping & Newmark-β conservation, 4-bar P-ADMM projection, and Penalty/PGS/XPBD/MuJoCo/IPC contact.",
      camera: { scale: 1.01 }
    },
    {
      id: "intro-1-hook",
      kicker: "Numerical Mechanics",
      title: "How Timestepping Choices Decide If Vibrations Hold or Explode",
      body: "Whenever a computer slices continuous time into finite steps $\\Delta t$, every explosion, artificial slowdown, torn pin, or negative-gap sag you see is a **purely numerical solver artifact**.\n\nLook at the canvas right now. Three identical 10-mass elastic spring chains carry the exact same compression pulse (drawn with an amplified vertical bow so you can read the wave clearly). Each row uses a different time-stepping rule: orange **Central Difference**, blue **Backward Euler**, and green **Newmark-beta**. Next, we see how the chain's fastest vibration sets a hard speed limit on explicit stepping.",
      callout: "Compare three time integrators carrying the exact same elastic pulse: staying stable alone does not guarantee energy accuracy.",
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
      hudIndices: [0, 1],
      autoPlay: true,
      camera: { scale: 1.1, nx: 0.5, ny: 0.5 }
    },
    {
      id: "intro-2-wave-rules",
      kicker: "Explicit vs Implicit",
      title: "Highest Frequency, Checkerboard Modes, and Stepping Rules",
      body: "Slide 1 showed three discrete steppers marching an elastic wave across ten masses. Every spring chain has a fastest natural vibration frequency $\\omega_{\\max}$, called the **checkerboard eigenmode** because neighboring masses bounce in strictly opposite directions ($+\\,-\\,+\\,-$). That fastest mode sets the explicit **Courant-Friedrichs-Lewy (CFL)** limit $\\Delta t_{\\text{CFL}} = 2 / \\omega_{\\max}$, the discrete spring analog of Lab 3.1's acoustic wave limit.\n\nEach stepping rule handles that ceiling differently. Naive **Forward Euler** blows up on undamped springs for *any* step size. **Central Difference** updates each mass explicitly from neighbors and stays stable only below $2 / \\omega_{\\max}$; notice it already turning red at `1.10x` on screen!\n\nImplicit solvers couple all masses together at the end of the step. **Backward Euler** stays stable for any $\\Delta t$, while **Newmark-beta** ($\\beta = 1/4, \\gamma = 1/2$) averages start and end accelerations symmetrically. Next, we plot total mechanical energy to see what Backward Euler secretly sacrifices.",
      callout: "Stepping explicit Central Difference beyond $\\Delta t > 2 / \\omega_{\\max}$ drives the alternating checkerboard mode into exponential blowup.",
      presetPatch: {
        mode: "wave",
        cflFactor: 1.1,
        stepCursor: 36,
        linkageDtMs: 16,
        solverIters: 6,
        topMassRatio: 6
      },
      visibleLayers: ["waveChain"],
      focusHandles: [],
      hudIndices: [0, 1],
      autoPlay: false,
      camera: { scale: 1.05, nx: 0.5, ny: 0.5 }
    },
    {
      id: "intro-3-spectral-energy",
      kicker: "Energy Conservation",
      title: "Spectral Amplification, A-Stability, and Symplectic Balance",
      body: "Slide 2 showed explicit stepping exploding past `1.00x` while both implicit methods survived. Now the right panel opens **Total Mechanical Energy** $E(t) / E_0$ across `80` steps below the CFL ceiling (`0.75x`).\n\nOn every tick, a linear time stepper multiplies each oscillation mode's amplitude by a complex number called its **spectral amplification factor** $\\zeta$. Gut-check the three regimes: $|\\zeta| > 1$ explodes, $|\\zeta| < 1$ drains energy artificially, and $|\\zeta| = 1$ conserves energy exactly.\n\nA stepper that stays bounded for every $\\Delta t > 0$ is called **A-stable**. Blue **Backward Euler** is A-stable yet has $|\\zeta| < 1$, bleeding real elastic energy downward like numerical molasses. By contrast, **symplectic** and symmetric integrators preserve phase-space area long-term: orange **Central Difference** (below CFL) stays bounded, and green **Newmark-beta** ($\\beta = 1/4, \\gamma = 1/2$) holds $|\\zeta| = 1$ flat at `100%` for any timestep! Next, we move from unconstrained springs to closed mechanical linkages.",
      callout: "Flat green Newmark-beta preserves real vibrations at `1.000`, whereas decaying blue Backward Euler injects artificial numerical damping.",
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
      id: "intro-4-linkage",
      kicker: "Closed Mechanisms",
      title: "4-Bar Linkages, Joint Manifolds, and Primal-Dual P-ADMM",
      body: "Slides 1 through 3 studied unconstrained elastic chains. Real robots, suspensions, and presses also contain closed rigid-body loops like the **4-bar linkage** on screen (fixed ground `A-D`, crank, coupler, and rocker). Every pin joint enforces a curved distance rule $\\mathbf{g}(\\mathbf{q}) = \\mathbf{0}$ on joint coordinates $\\mathbf{q}$, with Jacobian $\\mathbf{J} = \\partial \\mathbf{g} / \\partial \\mathbf{q}$.\n\nWatch what breaks if a simulator enforces only the linearized velocity rule $\\mathbf{J}\\mathbf{v} = \\mathbf{0}$ (red dashed bars). Walking along a straight tangent line drifts off a curved circle by $O(\\Delta t^2)$ every step, visibly tearing the pins apart!\n\nPurple **Baumgarte stabilization** adds spring-damper proportional-derivative (`PD`) feedback to tug drifted pins back, yet still lags or oscillates at large steps. Green **Primal-Dual P-ADMM** (used in engines like `Kamino`) iterates positions $\\mathbf{q}$ and joint forces $\\boldsymbol{\\lambda}$ together directly onto $\\mathbf{g}(\\mathbf{q}) = \\mathbf{0}$. Next, we move from two-sided pins to one-sided stacked block contact.",
      callout: "Green `P-ADMM` locks tightly onto the exact circular joint manifold even under large `24 ms` timesteps where velocity stepping tears apart.",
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
      id: "intro-5-contact-iterative",
      kicker: "Multi-Body Contact",
      title: "Penalty, PGS, XPBD Compliance, and MuJoCo Convex Duals",
      body: "Slide 4 solved two-sided pin joints. Stacked objects are harder because contact is **unilateral** ($d \\ge 0$, push-only). Here an `8 kg` heavy block rests atop three `1 kg` light blocks, a classic **high mass-ratio** stress test for five contact solvers.\n\n**Penalty** springs $F = k\\max(0, -d)$ must sag into negative overlap ($d < 0$) just to generate upward force. **Projected Gauss-Seidel (`PGS`)** sweeps contacts one by one, converging painfully slowly when a heavy block crushes light ones.\n\nClassic Position-Based Dynamics (`PBD`) makes stiffness depend awkwardly on timestep size. **Extended PBD (`XPBD`)** fixes that with inverse-stiffness **compliance** $\\tilde{\\alpha} = 1 / (k\\,\\Delta t^2)$, decoupling physical stiffness $k$ from $\\Delta t$! Meanwhile, **MuJoCo** solves a regularized convex quadratic dual over the Delassus inverse-mass matrix $\\mathbf{W} + \\mathbf{R}$, trading tiny controllable softness for fast guaranteed convergence. Next, we inspect the one solver that forbids overlap altogether.",
      callout: "XPBD scales compliance by $1 / (k\\,\\Delta t^2)$ so physical stiffness stays consistent across different timesteps and iteration budgets.",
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
      hudIndices: [0, 2, 3],
      autoPlay: false,
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
    },
    {
      id: "intro-6-ipc",
      kicker: "Strict Non-Penetration",
      title: "IPC Log-Barrier Cutoff and Continuous Collision Detection",
      body: "Slide 5 showed how Penalty, low-iteration PGS, XPBD, and MuJoCo all allow slight negative overlap ($d < 0$) when an `8:1` heavy block slams down with few iterations. In cloth, surgery, or differentiable contact planning, even one millimeter of overlap can tangle meshes permanently.\n\n**Incremental Potential Contact (`IPC`)** guarantees strictly positive clearance ($d_{\\min} > 0$) using two safeguards. First, whenever separation $d$ drops inside an activation cutoff $\\hat{d}$ (`16 mm` here), IPC turns on a smooth $C^2$ **log-barrier potential**:\n\n$b(d) = -(d - \\hat{d})^2 \\ln\\!\\left(\\frac{d}{\\hat{d}}\\right)$\n\nGut-check its limits: at $d = \\hat{d}$, $b(\\hat{d}) = 0$ seamlessly; as $d \\to 0^+$, $-\\ln(d / \\hat{d}) \\to +\\infty$, erecting an infinite repulsive wall! Second, **Continuous Collision Detection (`CCD`)** caps every Newton line-search step so bodies can never leap across $d = 0$ in one update. Next, you will benchmark all three solver arenas yourself.",
      callout: "On the gap chart, bars left of `0 mm` indicate overlap; green `IPC` stays strictly positive ($d > 0$) by construction.",
      presetPatch: {
        mode: "contact",
        cflFactor: 0.75,
        stepCursor: 48,
        linkageDtMs: 16,
        solverIters: 6,
        topMassRatio: 9
      },
      visibleLayers: ["tower", "gapChart"],
      focusHandles: [],
      hudIndices: [0, 4],
      autoPlay: false,
      camera: { scale: 1.06, nx: 0.68, ny: 0.5 }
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
        { value: "wave", label: "10-Mass Wave" },
        { value: "linkage", label: "4-Bar Linkage" },
        { value: "contact", label: "Contact Tower" }
      ]
    },
    {
      kind: "slider",
      key: "cflFactor",
      label: "Wave Step Δt / (2/ω_max)",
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
      label: "Linkage Step Δt",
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
      description: "Newmark-β (1/4, 1/2) preserves exact energy while Backward Euler damps high frequencies.",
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
      description: "Crossing Δt > 2 / ω_max causes checkerboard exponential divergence in Explicit Central Diff.",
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
          label: "Step Δt",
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
        label: "Δt / (2/ω_max)",
        value: wave.cflRatio.toFixed(2),
        unit: "x",
        tone: wave.cflRatio > 1 ? "red" : "green"
      },
      {
        label: "Central Diff E/E₀",
        value: Number.isFinite(cdE) && cdE < 99 ? `${(cdE * 100).toFixed(1)}%` : "BLOWUP",
        tone: wave.centralDiff.diverged ? "red" : "orange"
      },
      {
        label: "Bwd Euler E/E₀",
        value: `${(beE * 100).toFixed(1)}%`,
        tone: "blue"
      },
      {
        label: "Newmark-β E/E₀",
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
      const lHeaderH = g.left.h < 148 ? 22 : g.left.w < 460 ? 32 : 34;
      const leftInner = {
        x: g.left.x + 12,
        y: g.left.y + lHeaderH,
        w: Math.max(40, g.left.w - 24),
        h: Math.max(40, g.left.h - lHeaderH - 12)
      };
      const rHeaderH = g.right.h < 148 ? 22 : g.right.w < 460 ? 32 : 34;
      const rightInner = {
        x: g.right.x + 12,
        y: g.right.y + rHeaderH,
        w: Math.max(40, g.right.w - 24),
        h: Math.max(40, g.right.h - rHeaderH - 12)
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
          x: rightInner.x + 26 + ((iters - 2) / 30) * Math.max(48, rightInner.w - 52),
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
      const rHeaderH = g.right.h < 148 ? 22 : g.right.w < 460 ? 32 : 34;
      const rightInner = {
        x: g.right.x + 12,
        y: g.right.y + rHeaderH,
        w: Math.max(40, g.right.w - 24),
        h: Math.max(40, g.right.h - rHeaderH - 12)
      };
      const px0 = rightInner.x + 42;
      const pw = Math.max(48, rightInner.w - 58);
      const py0 = rightInner.y + 18;
      const ph = Math.max(40, rightInner.h - 46);
      const allHandles: DragHandle[] = showRight
        ? [
            {
              id: "step_cursor",
              x: px0 + (stepIdx / 80) * pw,
              y: py0 + ph * 0.25,
              radius: 8.5,
              label: `step=${stepIdx}`
            },
            {
              id: "linkage_dt",
              x: px0 + clamp((dtMs - 4) / 28, 0, 1) * pw,
              y: py0 + ph + 14,
              radius: 8,
              label: `Δt=${dtMs} ms`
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
    const lHeaderH = g.left.h < 148 ? 22 : g.left.w < 460 ? 32 : 34;
    const leftInner = {
      x: g.left.x + 12,
      y: g.left.y + lHeaderH,
      w: Math.max(40, g.left.w - 24),
      h: Math.max(40, g.left.h - lHeaderH - 12)
    };
    const rHeaderH = g.right.h < 148 ? 22 : g.right.w < 460 ? 32 : 34;
    const rightInner = {
      x: g.right.x + 12,
      y: g.right.y + rHeaderH,
      w: Math.max(40, g.right.w - 24),
      h: Math.max(40, g.right.h - rHeaderH - 12)
    };
    const px0 = rightInner.x + 42;
    const pw = Math.max(48, rightInner.w - 58);
    const legendReserve = rightInner.w < 360 ? 38 : 22;
    const py0 = rightInner.y + legendReserve + 8;
    const ph = Math.max(36, rightInner.h - legendReserve - 32);

    const allHandles: DragHandle[] = [
      {
        id: "cfl_factor",
        x: leftInner.x + 28 + clamp((cfl - 0.3) / 1.05, 0, 1) * Math.max(48, leftInner.w - 56),
        y: leftInner.y + leftInner.h - 14,
        radius: 8.5,
        label: `CFL=${cfl.toFixed(2)}x`
      }
    ];
    if (showRight) {
      allHandles.push({
        id: "step_cursor",
        x: px0 + (stepIdx / 80) * pw,
        y: py0 + ph * 0.25,
        radius: 8.5,
        label: `step=${stepIdx}`
      });
    }
    return allHandles.filter((hd) => isHandleFocused(state, hd.id));
  },
  onDrag: (handleId, ctx, sim) => {
    const g = getLab36Geometry(ctx.safe, sim.lastShowRight);

    if (handleId === "cfl_factor") {
      const leftInnerW = Math.max(40, g.left.w - 24);
      const x0 = g.left.x + 12 + 28;
      const w = Math.max(48, leftInnerW - 56);
      const frac = clamp((ctx.x - x0) / w, 0, 1);
      ctx.params.cflFactor = Math.round((0.3 + frac * 1.05) * 20) / 20;
    } else if (handleId === "step_cursor") {
      const rightInnerW = Math.max(40, g.right.w - 24);
      const px0 = g.right.x + 12 + 42;
      const pw = Math.max(48, rightInnerW - 58);
      const frac = clamp((ctx.x - px0) / pw, 0, 1);
      ctx.params.stepCursor = clamp(Math.round(5 + frac * 75), 5, 80);
    } else if (handleId === "linkage_dt") {
      const rightInnerW = Math.max(40, g.right.w - 24);
      const px0 = g.right.x + 12 + 42;
      const pw = Math.max(48, rightInnerW - 58);
      const frac = clamp((ctx.x - px0) / pw, 0, 1);
      ctx.params.linkageDtMs = clamp(Math.round((4 + frac * 28) / 2) * 2, 4, 32);
    } else if (handleId === "top_mass") {
      const lHeaderH = g.left.h < 148 ? 22 : g.left.w < 460 ? 32 : 34;
      const leftInnerY = g.left.y + lHeaderH;
      const leftInnerH = Math.max(40, g.left.h - lHeaderH - 12);
      const frac = 1 - clamp((ctx.y - (leftInnerY + 32)) / (leftInnerH * 0.45), 0, 1);
      ctx.params.topMassRatio = clamp(Math.round(1 + frac * 9), 1, 10);
    } else if (handleId === "solver_iters") {
      const rightInnerW = Math.max(40, g.right.w - 24);
      const x0 = g.right.x + 12 + 26;
      const w = Math.max(48, rightInnerW - 52);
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
        g.left.x,
        g.left.y,
        g.left.w,
        g.left.h,
        "4-Block Vertical Contact Stack (5 Solvers)",
        `m_top = ${tower.masses[3]}x · iters = ${tower.iterations}`,
        PALETTE.blue
      );

      ctx.save();
      ctx.beginPath();
      ctx.rect(leftInner.x, leftInner.y, leftInner.w, leftInner.h);
      ctx.clip();

      const floorY = leftInner.y + leftInner.h - 24;
      const meterScale = clamp((leftInner.h - 56) / 1.15, 62, 180);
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

      const colStep = (leftInner.w - 20) / cols.length;
      const blockW = clamp(colStep * 0.62, 18, 46);

      cols.forEach((col, cIdx) => {
        const cx = leftInner.x + 10 + colStep * (cIdx + 0.5);
        for (let b = 0; b < 4; b++) {
          const z = col.res.centersZ[b];
          const bh = col.res.heights[b];
          const rawTopY = floorY - (z + 0.5 * bh) * meterScale;
          const rawHPx = bh * meterScale;
          const topY = clamp(rawTopY, leftInner.y - 120, floorY + 120);
          const hPx = clamp(rawHPx, 2, 300);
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
          if (isTop && topY >= leftInner.y - 2 && topY + hPx <= floorY + 6) {
            ctx.font = leftInner.w < 320 ? '700 8px ui-monospace, monospace' : '700 9px ui-monospace, monospace';
            ctx.fillStyle = PALETTE.ink;
            ctx.textAlign = "center";
            ctx.fillText(`${tower.masses[3]}kg`, cx, topY + hPx * 0.5 + 3);
          }
        }
        ctx.font = leftInner.w < 320 ? '700 8.5px ui-monospace, monospace' : '700 9.5px ui-monospace, monospace';
        ctx.fillStyle = col.color;
        ctx.textAlign = "center";
        ctx.fillText(col.label, cx, floorY + 14);
      });
      ctx.restore();

      // Right Panel: Min Gap Comparison
      if (showGap) {
        const rightInner = drawPanelFrame(
          ctx,
          g.right.x,
          g.right.y,
          g.right.w,
          g.right.h,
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
        ctx.lineTo(zeroX, rightInner.y + rightInner.h - 32);
        ctx.stroke();
        ctx.setLineDash([]);

        const rowH = Math.max(20, (rightInner.h - 56) / cols.length);
        cols.forEach((col, idx) => {
          const y = rightInner.y + 16 + idx * rowH;
          const gapMm = col.res.minGap * 1000;
          const minNegBar = Math.min(0, -zeroX + rightInner.x + 64);
          const maxPosBar = Math.max(0, rightInner.x + rightInner.w - zeroX - 56);
          const barW = clamp(gapMm * 9, minNegBar, maxPosBar);
          ctx.font = '700 10px ui-monospace, monospace';
          ctx.fillStyle = col.color;
          ctx.textAlign = "left";
          ctx.fillText(col.label, rightInner.x + 8, y + 10);

          if (Math.abs(gapMm) < 1e-4) {
            ctx.save();
            ctx.strokeStyle = col.color;
            ctx.lineWidth = 1.6;
            ctx.beginPath();
            ctx.moveTo(zeroX, y);
            ctx.lineTo(zeroX, y + 15);
            ctx.stroke();
            ctx.restore();
          } else {
            drawRoundedBox(
              ctx,
              barW >= 0 ? zeroX : zeroX + barW,
              y + 1,
              Math.abs(barW),
              13,
              4,
              { fill: gapMm > 0 ? PALETTE.green : col.color }
            );
          }

          ctx.font = '600 9.5px ui-monospace, monospace';
          ctx.fillStyle = gapMm > 0 ? PALETTE.green : PALETTE.red;
          ctx.textAlign = "right";
          ctx.fillText(
            `${gapMm >= 0 ? "+" : ""}${gapMm.toFixed(2)} mm`,
            rightInner.x + rightInner.w - 8,
            y + 11
          );
        });

        ctx.font = '600 8.5px ui-monospace, monospace';
        ctx.fillStyle = PALETTE.red;
        ctx.textAlign = "right";
        ctx.fillText("← Overlap (d < 0)", zeroX - 6, rightInner.y + rightInner.h - 22);
        ctx.fillStyle = PALETTE.green;
        ctx.textAlign = "left";
        ctx.fillText("Clearance (d > 0) →", zeroX + 6, rightInner.y + rightInner.h - 22);
        ctx.restore();
      }

      const handles = lab36IntegratorsContactSolvers.getHandles!(safe, state);
      for (const hd of handles) {
        drawDragHandle(ctx, hd, {
          hovered: state.hoveredHandle === hd.id,
          active: state.activeHandle === hd.id,
          accent: hd.id === "top_mass" ? PALETTE.orange : PALETTE.blue,
          bounds: hd.id === "top_mass" ? leftInner : g.right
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
        g.left.x,
        g.left.y,
        g.left.w,
        g.left.h,
        "4-Bar Closed Kinematic Linkage",
        `Step ${stepIdx} · Δt = ${Number(state.params.linkageDtMs ?? 16)} ms`,
        PALETTE.purple
      );

      ctx.save();
      ctx.beginPath();
      ctx.rect(leftInner.x, leftInner.y, leftInner.w, leftInner.h);
      ctx.clip();

      const scale = clamp(Math.min(leftInner.w, leftInner.h - 30) * 0.4, 40, 120);
      const ox = leftInner.cx - link.L4 * 0.5 * scale;
      const oy = leftInner.cy + scale * 0.42;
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

      // Label 4-bar links along the exact P-ADMM configuration
      const pBExact = toPx(link.padmm[stepIdx].xb, link.padmm[stepIdx].yb);
      const pCExact = toPx(link.padmm[stepIdx].xc, link.padmm[stepIdx].yc);
      ctx.font = '600 8.5px ui-monospace, monospace';
      ctx.fillStyle = PALETTE.slate;
      ctx.textAlign = "center";
      ctx.fillText("Ground A-D", 0.5 * (pA[0] + pD[0]), pA[1] + 13);
      ctx.fillStyle = PALETTE.green;
      ctx.fillText("Crank", 0.5 * (pA[0] + pBExact[0]) - 16, 0.5 * (pA[1] + pBExact[1]));
      ctx.fillText("Coupler", 0.5 * (pBExact[0] + pCExact[0]), 0.5 * (pBExact[1] + pCExact[1]) - 8);
      ctx.fillText("Rocker", 0.5 * (pCExact[0] + pD[0]) + 18, 0.5 * (pCExact[1] + pD[1]));

      const linkRows = leftInner.w < 380 ? 2 : 1;
      drawPillRow(
        ctx,
        [
          { text: "Green: P-ADMM", color: PALETTE.green, border: PALETTE.green },
          { text: "Purple: Baumgarte", color: PALETTE.purple, border: PALETTE.purple },
          { text: "Red: Uncorrected", color: PALETTE.red, border: PALETTE.red }
        ],
        leftInner.x + 6,
        leftInner.y + leftInner.h - linkRows * 19 + 2,
        leftInner.w - 12,
        { align: "center", rowH: 18 }
      );
      ctx.restore();

      // Right Panel: Constraint Drift Curve
      if (showDrift) {
        const rightInner = drawPanelFrame(
          ctx,
          g.right.x,
          g.right.y,
          g.right.w,
          g.right.h,
          "Constraint Manifold Drift ‖g(q)‖ (mm)",
          "P-ADMM enforces zero gap",
          PALETTE.red
        );

        ctx.save();
        ctx.beginPath();
        ctx.rect(rightInner.x, rightInner.y, rightInner.w, rightInner.h);
        ctx.clip();

        const px0 = rightInner.x + 42;
        const pw = Math.max(48, rightInner.w - 58);
        const py0 = rightInner.y + 18;
        const ph = Math.max(40, rightInner.h - 46);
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

        ctx.font = '600 9px ui-monospace, monospace';
        ctx.fillStyle = PALETTE.sub;
        ctx.textAlign = "right";
        ctx.fillText(maxDriftMm.toFixed(0), px0 - 5, py0 + 6);
        ctx.fillText("0", px0 - 5, py0 + ph + 3);
        ctx.textAlign = "left";
        ctx.fillText("0", px0, py0 + ph + 12);
        ctx.textAlign = "right";
        ctx.fillText("80 steps", px0 + pw, py0 + ph + 12);

        ctx.restore();
      }

      const handles = lab36IntegratorsContactSolvers.getHandles!(safe, state);
      for (const hd of handles) {
        drawDragHandle(ctx, hd, {
          hovered: state.hoveredHandle === hd.id,
          active: state.activeHandle === hd.id,
          accent: PALETTE.purple,
          bounds: g.right
        });
      }
      return;
    }

    // 10-Mass 1D Elastic Wave Chain
    const showEnergyPlot = hasLayer(state, "energyPlot");
    state.sim.lastShowRight = showEnergyPlot;
    const g = getLab36Geometry(safe, showEnergyPlot);
    const wave = evalWave(state.params);
    const stepIdx = clamp(Math.round(Number(state.params.stepCursor ?? 48)), 0, 80);

    const leftInner = drawPanelFrame(
      ctx,
      g.left.x,
      g.left.y,
      g.left.w,
      g.left.h,
      "10-Mass 1D Elastic Wave Chain",
      `Δt / (2/ω_max) = ${wave.cflRatio.toFixed(2)}x · step ${stepIdx}`,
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
        y: leftInner.y + leftInner.h * 0.45
      },
      {
        label: "Newmark-β (1/4, 1/2 Exact Energy)",
        u: wave.newmark.displacementHistory[stepIdx],
        col: PALETTE.green,
        y: leftInner.y + leftInner.h * 0.7
      }
    ];

    const wallX = leftInner.x + 18;
    const spanW = Math.max(70, leftInner.w - 38);
    const spacing = spanW / (WAVE_N + 0.5);
    const uScale = spacing * 3.8;

    rows.forEach((row) => {
      ctx.font = leftInner.w < 320 ? '700 8.5px ui-monospace, monospace' : '700 9.5px ui-monospace, monospace';
      ctx.fillStyle = row.col;
      ctx.textAlign = "left";
      ctx.fillText(row.label, wallX, row.y - 14);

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
        const my = row.y - disp * 100;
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
        ctx.arc(mx, my, leftInner.w < 320 ? 3.5 : 4.5, 0, Math.PI * 2);
        ctx.fillStyle = row.col;
        ctx.fill();
        ctx.strokeStyle = "#fff";
        ctx.lineWidth = 1.2;
        ctx.stroke();
      }
    });

    drawPillLabel(
      ctx,
      "Vertical bow amplifies horizontal wave pulse",
      leftInner.cx,
      leftInner.y + leftInner.h - 29,
      { color: PALETTE.sub, border: PALETTE.line, bounds: leftInner }
    );

    // Subtle CFL track along bottom of wave chain panel
    const trackX0 = leftInner.x + 28;
    const trackW = Math.max(48, leftInner.w - 56);
    const trackY = leftInner.y + leftInner.h - 12;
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

    // Right Panel: Energy Conservation Plot E(t) / E₀
    if (showEnergyPlot) {
      const rightInner = drawPanelFrame(
        ctx,
        g.right.x,
        g.right.y,
        g.right.w,
        g.right.h,
        "Total Mechanical Energy E(t) / E₀",
        `Newmark err = ${wave.newmark.maxRelativeEnergyError.toExponential(1)}`,
        PALETTE.green
      );

      ctx.save();
      ctx.beginPath();
      ctx.rect(rightInner.x, rightInner.y, rightInner.w, rightInner.h);
      ctx.clip();

      const legendH = drawPillRow(
        ctx,
        [
          {
            text: "Central Diff",
            color: wave.centralDiff.diverged ? PALETTE.red : PALETTE.orange,
            border: wave.centralDiff.diverged ? PALETTE.red : PALETTE.orange
          },
          { text: "Bwd Euler", color: PALETTE.blue, border: PALETTE.blue },
          { text: "Newmark (1.0)", color: PALETTE.green, border: PALETTE.green }
        ],
        rightInner.x + 6,
        rightInner.y + 10,
        rightInner.w - 12,
        { align: "right", rowH: 18 }
      );

      const px0 = rightInner.x + 40;
      const pw = Math.max(48, rightInner.w - 54);
      const py0 = rightInner.y + Math.max(24, legendH + 8);
      const ph = Math.max(36, rightInner.h - Math.max(24, legendH + 8) - 22);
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

      ctx.font = '600 9px ui-monospace, monospace';
      ctx.fillStyle = PALETTE.sub;
      ctx.textAlign = "right";
      ctx.fillText("2.0", px0 - 5, py0 + 5);
      ctx.fillText("1.0", px0 - 5, yOne + 3);
      ctx.fillText("0.0", px0 - 5, py0 + ph + 3);
      ctx.textAlign = "left";
      ctx.fillText("0", px0, py0 + ph + 12);
      ctx.textAlign = "right";
      ctx.fillText("80 steps", px0 + pw, py0 + ph + 12);

      ctx.restore();
    }

    const handles = lab36IntegratorsContactSolvers.getHandles!(safe, state);
    for (const hd of handles) {
      drawDragHandle(ctx, hd, {
        hovered: state.hoveredHandle === hd.id,
        active: state.activeHandle === hd.id,
        accent: hd.id === "cfl_factor" && wave.cflRatio > 1 ? PALETTE.red : PALETTE.blue,
        labelOffsetY: hd.id === "step_cursor" ? 24 : undefined,
        bounds: hd.id === "cfl_factor" ? leftInner : g.right
      });
    }
  },
  Inspector: Lab36Inspector,
  steps: [
    {
      id: "wave-cfl-explicit",
      title: "Explicit CFL Limit on a 10-Mass Elastic Chain",
      body: "On screen right now at `0.80x` of the discrete spectral limit $2 / \\omega_{\\max}$ and step `56`, all three 10-mass elastic spring chains (orange **Central Difference**, blue **Backward Euler**, and green **Newmark-beta**) carry the wave pulse calmly and stay bounded.\n\nA developer sees explicit **Central Difference** running cleanly without linear matrix solves at `0.80x` and argues that stepping slightly above `1.00x` will merely blur the wave pulse a bit while staying safely bounded.\n\nFalsify that claim in the supercritical regime ($\\Delta t / (2/\\omega_{\\max}) > 1.05$) and contrast how the explicit chain reacts against both implicit chains.",
      tryPrompt:
        "Falsify the gentle-blurring claim by testing the 10-mass chain beyond `1.05x` of the explicit spectral threshold and contrasting explicit versus implicit stability.",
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
        prompt: "Enter the supercritical regime (`> 1.05x`) to expose checkerboard divergence in Explicit Central Difference while implicit chains stay bounded.",
        hint: "Why does the fastest alternating eigenmode $\\omega_{\\max}$ govern Central Difference stability, and what happens to its amplification magnitude $|\\zeta|$ once $\\omega_{\\max}\\Delta t > 2$?",
        check: (_sim, params) => Number(params.cflFactor ?? 0.8) > 1.05,
        progressText: (_sim, params) => {
          const w = evalWave(params);
          return `Δt / (2/ω_max) = ${w.cflRatio.toFixed(2)}x · ${w.centralDiff.diverged ? "BLOW-UP!" : "stable"}`;
        },
        insight:
          "Exceeding $2 / \\omega_{\\max}$ amplifies the highest checkerboard eigenmode on every step until displacements blow up."
      },
      takeaway:
        "Explicit Central Difference is strictly stable only below $\\Delta t \\le 2 / \\omega_{\\max}$, exploding exponentially once the fastest mesh mode is crossed.",
      whyExplanation:
        "You just refuted the gentle-blurring claim by triggering the discrete spectral CFL blowup. Real springs never create energy spontaneously; once $\\omega_{\\max}\\Delta t > 2$, Central Difference's characteristic root leaves the unit circle ($|\\zeta| > 1$) and amplifies the alternating checkerboard mode exponentially every step. The engineering tradeoff is cheap matrix-free explicit steps below `2/ω_max` versus coupled linear solves for unconditionally stable implicit steppers. Next, we compare how the two stable implicit schemes treat mechanical energy.",
      camera: { scale: 1.12, nx: 0.5, ny: 0.5 },
      formalization: {
        label: "Formalize Explicit CFL Spectral Limit",
        formula:
          "\\Delta t \\le \\Delta t_{\\text{CFL}} = \\frac{2}{\\omega_{\\max}}, \\qquad |\\zeta(\\omega\\Delta t)| \\le 1",
        note: "Beyond $\\omega_{\\max}\\Delta t > 2$, Central Difference's amplification factor leaves the unit circle and diverges on high-frequency modes.",
        citations: ["hughes2000fem"]
      }
    },
    {
      id: "wave-damping-newmark",
      title: "Backward Euler Damping vs Newmark-beta Conservation",
      bridgePages: [
        {
          id: "bridge-wave-to-energy",
          kicker: "Concept Bridge",
          title: "Opening the Total Mechanical Energy Plot",
          body: "Step 1 showed when explicit Central Difference explodes. Next we return safely below the CFL ceiling (`0.75x`) and open the **Total Mechanical Energy** $E(t) / E_0$ plot on the right across `80` timesteps.\n\nNotice how differently the two implicit integrators behave even though both are unconditionally stable! Green **Newmark-beta** ($\\beta = 1/4, \\gamma = 1/2$) averages start and end accelerations symmetrically so $|\\zeta| = 1$ holds energy flat at `1.000`. Blue **Backward Euler** uses one-sided end-of-step velocities so $|\\zeta| < 1$, steadily bleeding genuine vibrations away. Next, test how wide that energy gap grows over a longer horizon.",
          callout: "Watch blue Backward Euler bleed real vibration energy downward while green Newmark-beta holds flat at `1.000`.",
          presetPatch: { mode: "wave", cflFactor: 0.75, stepCursor: 48, linkageDtMs: 16, solverIters: 6, topMassRatio: 6 },
          visibleLayers: ["waveChain", "energyPlot"],
          focusHandles: [],
          hudIndices: [2, 3],
          autoPlay: false,
          camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
        }
      ],
      body: "On screen right now at early step `20` and `0.75x` CFL, all three chains stay stable and blue **Backward Euler** still retains a substantial share of initial elastic energy $E_0$.\n\nAn engineer inspects this early window and claims that because both **Backward Euler** and **Newmark-beta** ($\\beta = 1/4, \\gamma = 1/2$) are unconditionally A-stable, they conserve the mechanical energy of an undamped elastic wave equally well over long horizons.\n\nTest that claim deep into the rollout (at or beyond step `60`) on the energy plot, then answer the Concept Check.",
      tryPrompt:
        "Test the equal-conservation claim by inspecting the wave rollout deep into the horizon (step `60` or later) on the energy plot, then answer the Concept Check.",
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
        prompt: "Inspect late-horizon elastic wave energy (step `>= 60`) to compare Backward Euler's numerical damping against Newmark-beta conservation.",
        hint: "How do the per-step amplification magnitudes $|\\zeta_{\\text{BE}}| = (1 + \\omega^2\\Delta t^2)^{-1/2}$ and $|\\zeta_{\\text{Newmark}(1/4,1/2)}| = 1$ compound after `60` or more steps?",
        check: (_sim, params) => Number(params.stepCursor ?? 20) >= 60,
        progressText: (_sim, params) => {
          const w = evalWave(params);
          const s = clamp(Math.round(Number(params.stepCursor ?? 20)), 0, 80);
          const e0 = w.newmark.initialEnergy;
          return `Step ${s} · BE E/E₀ = ${((w.backwardEuler.energyHistory[s] / e0) * 100).toFixed(1)}% · Newmark = ${((w.newmark.energyHistory[s] / e0) * 100).toFixed(2)}%`;
        },
        insight:
          "Newmark ($\\frac{1}{4}, \\frac{1}{2}$) keeps spectral radius $|\\zeta| = 1$ identically, preserving quadratic mechanical energy across arbitrarily large $\\Delta t$."
      },
      microCheck: {
        question:
          "An aerospace engineer simulates an undamped vibrating satellite boom with implicit **Backward Euler** at $\\omega\\Delta t = 0.5$ so the solver stays unconditionally stable. A colleague warns that even without physical friction, mode amplitude will decay every tick. By what factor does Backward Euler shrink amplitude per step, and which implicit scheme preserves $|\\zeta| = 1$?",
        options: [
          "Amplitude stays at `1.000` per step; Backward Euler and Newmark-beta conserve identical mechanical energy.",
          "Amplitude grows by $\\sqrt{1 + 0.25} \\approx 1.118$ per step; Explicit Central Difference is required for A-stability.",
          "Amplitude shrinks by $(1 + 0.25)^{-1/2} \\approx 0.894$ per step (draining real energy artificially); symmetric Newmark-beta ($\\beta = 1/4, \\gamma = 1/2$) holds $|\\zeta| = 1$ with unconditional stability.",
          "Amplitude drops by `25%` per step; explicit Forward Euler holds $|\\zeta| = 1$ at all timesteps."
        ],
        correctIndex: 2,
        hint: "Substitute $\\omega\\Delta t = 0.5$ into Backward Euler's amplification factor $|\\zeta_{\\text{BE}}| = (1 + \\omega^2\\Delta t^2)^{-1/2}$, and which Newmark parameters eliminate algorithmic damping?",
        explanation:
          "At $\\omega\\Delta t = 0.5$, Backward Euler shrinks oscillation amplitude by $(1 + 0.5^2)^{-1/2} = 1/\\sqrt{1.25} \\approx 0.894$ every step (`20%` energy lost per step!). Symmetric Newmark-beta ($\\beta = 1/4, \\gamma = 1/2$) coincides with the trapezoidal rule on linear elastodynamics: unconditionally A-stable with $|\\zeta| = 1$."
      },
      takeaway:
        "Newmark-beta ($\\frac{1}{4}, \\frac{1}{2}$) achieves unconditional stability with exact energy conservation, avoiding Backward Euler's artificial dissipation.",
      whyExplanation:
        "You just uncovered the hidden energy tradeoff inside implicit integrators. Backward Euler guarantees A-stability by shrinking high-frequency modes ($|\\zeta| = (1 + \\omega^2\\Delta t^2)^{-1/2} < 1$), which acts like artificial numerical molasses over `60+` steps; symmetric Newmark-beta preserves quadratic energy identically at `1.000`. Real-time cloth engines sometimes welcome Backward Euler damping to kill visual jitter, whereas acoustics and crash energy audits require conservative schemes. Next, we move to nonlinear pin-joint constraints on a closed 4-bar linkage.",
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 },
      formalization: {
        label: "Formalize Newmark-beta Trapezoidal Conservation",
        formula:
          "\\mathbf{u}_{n+1} - \\mathbf{u}_n = \\frac{\\Delta t}{2}(\\mathbf{v}_n + \\mathbf{v}_{n+1}), \\qquad |\\zeta_{\\text{Newmark}}| = 1, \\quad |\\zeta_{\\text{BE}}| < 1",
        note: "Setting $\\gamma = 1/2$ eliminates numerical dissipation while $\\beta = 1/4$ ensures unconditional stability.",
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
          body: "Steps 1 and 2 stepped unconstrained elastic waves forward in time. Real mechanisms and robot limbs also contain closed kinematic loops like the **4-bar linkage** (`Ground A-D`, `Crank`, `Coupler`, and `Rocker`), whose pins must remain locked on curved circular paths $\\mathbf{g}(\\mathbf{q}) = \\mathbf{0}$.\n\nEnforcing only the linearized velocity rule $\\mathbf{J}\\mathbf{v} = \\mathbf{0}$ pushes joints along straight tangent lines, so finite steps wander outward off the circle and visibly pull pins apart. Purple **Baumgarte** adds tuned spring-damper feedback, while green **Primal-Dual P-ADMM** iterates positions $\\mathbf{q}$ and constraint forces $\\boldsymbol{\\lambda}$ directly onto the exact nonlinear manifold. Next, test all three as timestep size grows.",
          callout: "Straight velocity tangents drift off curved circles; nonlinear manifold projection (`P-ADMM`) pins closed joints tightly together.",
          presetPatch: { mode: "linkage", cflFactor: 0.75, stepCursor: 48, linkageDtMs: 18, solverIters: 6, topMassRatio: 6 },
          visibleLayers: ["linkage", "driftPlot"],
          focusHandles: [],
          hudIndices: [0, 2],
          autoPlay: false,
          camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
        }
      ],
      body: "At the starting fine timestep ($\\Delta t = 8\\text{ ms}$), all three 4-bar linkage solvers (red velocity-only, purple **Baumgarte**, and green **P-ADMM**) track closely together because short straight tangent moves barely stray from circular arcs.\n\nA robotics engineer inspects this tidy `8 ms` baseline and claims that enforcing the exact velocity constraint $\\mathbf{J}\\mathbf{v} = \\mathbf{0}$ at every step guarantees closed pin joints can never pull apart, even when stepping at larger real-time intervals ($\\Delta t \\ge 22\\text{ ms}$).\n\nFalsify that velocity-only claim in the large-step regime ($\\Delta t \\ge 22\\text{ ms}$) and compare joint drift across all three solvers.",
      tryPrompt:
        "Falsify the velocity-only invariance claim by testing the 4-bar mechanism at large timesteps ($\\Delta t \\ge 22\\text{ ms}$) and comparing joint drift across all three solvers.",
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
        prompt: "Test the 4-bar linkage at large timesteps ($\\Delta t \\ge 22\\text{ ms}$) to expose curved-manifold tearing in velocity-only stepping versus `P-ADMM`.",
        hint: "If a joint pin moves along a straight line tangent to a circle of radius $r$ for a finite step $\\Delta t$, how does its radial error outside the circle scale with $\\Delta t$?",
        check: (_sim, params) => Number(params.linkageDtMs ?? 8) >= 22,
        progressText: (_sim, params) => {
          const link = evalLinkage(params);
          const s = clamp(Math.round(Number(params.stepCursor ?? 48)), 0, 80);
          return `Δt = ${Number(params.linkageDtMs ?? 8).toFixed(0)} ms · Uncorrected = ${(link.uncorrected[s].maxDrift * 1000).toFixed(1)} mm · P-ADMM = ${(link.padmm[s].maxDrift * 1000).toFixed(4)} mm`;
        },
        insight:
          "Velocity-only projections wander off curved constraint manifolds, whereas `P-ADMM` solves $\\mathbf{g}(\\mathbf{q}) = \\mathbf{0}$ directly."
      },
      takeaway:
        "Primal-dual nonlinear projection (`P-ADMM`) eliminates curved joint drift where velocity-only and Baumgarte steppers tear apart.",
      whyExplanation:
        "You just refuted the velocity-only invariance claim on a curved index-3 DAE mechanism. Any finite step along a circle's tangent $\\mathbf{J}\\mathbf{v} = \\mathbf{0}$ lands radially outside the circle by $O(\\Delta t^2)$, visibly tearing pins apart at large timesteps; purple Baumgarte lags or risks spring-gain instability, whereas green `P-ADMM` iterates primal positions and dual multipliers onto $\\mathbf{g}(\\mathbf{q}_{n+1}) = \\mathbf{0}$ directly at the cost of extra inner iterations. Next, we tackle one-sided stacked block contact.",
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 },
      formalization: {
        label: "Formalize Nonlinear Manifold Projection",
        formula:
          "\\mathbf{g}(\\mathbf{q}_{n+1}) = \\mathbf{0}, \\qquad \\mathbf{J}\\mathbf{v} = \\mathbf{0} \\;\\text{(tangent only)}",
        note: "Baumgarte stabilization adds tuned PD feedback against drift, whereas P-ADMM alternates primal and dual updates onto the exact nonlinear manifold.",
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
          title: "From Two-Sided Pin Joints to XPBD, MuJoCo & IPC Contact Stacks",
          body: "Step 3 solved two-sided pin constraints that both push and pull. Stacked blocks obey **unilateral** non-penetration ($d \\ge 0$) and stress iterative solvers severely when a heavy block sits atop light blocks. Remember how each solver handles this stack: **Penalty** springs sag into overlap, and **PGS** sweeps slowly across high mass ratios.\n\n**XPBD** stabilizes position constraints using inverse-stiffness compliance $\\tilde{\\alpha} = 1 / (k\\,\\Delta t^2)$ so stiffness no longer changes with timestep size. **MuJoCo** solves a regularized convex dual over $\\mathbf{W} + \\mathbf{R}$, while **IPC** wraps surfaces in a smooth $C^2$ log-barrier inside cutoff $\\hat{d} = 16\\text{ mm}$ plus `CCD` line search so penetration is mathematically impossible. Next, stress-test all five solvers under extreme top mass.",
          callout: "On the gap chart, bars left of `0 mm` show overlap ($d < 0$); IPC's barrier plus `CCD` enforce strictly positive clearance ($d > 0$).",
          presetPatch: { mode: "contact", cflFactor: 0.75, stepCursor: 48, linkageDtMs: 16, solverIters: 4, topMassRatio: 6 },
          visibleLayers: ["tower", "gapChart"],
          focusHandles: [],
          hudIndices: [0, 2, 4],
          autoPlay: false,
          camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
        }
      ],
      body: "On screen right now, a mild `2:1` top-to-bottom block mass ratio with `6` solver iterations lets all five contact solvers (**Penalty**, **PGS**, **XPBD**, **MuJoCo**, and **IPC**) hold the 4-block stack with only modest gap differences.\n\nA physics-engine user sees this light `2:1` stack holding up and assumes that iterative solvers like **PGS** and **XPBD** will stay just as non-penetrating when a heavy industrial payload (`>= 7x` mass ratio) rests atop light base blocks.\n\nStress-test all five solvers in the heavy-on-light regime ($m_{\\text{top}} \\ge 7\\times$) and observe which solver alone preserves strictly positive clearance ($d_{\\min} > 0$).",
      tryPrompt:
        "Falsify the mass-ratio-insensitivity claim by testing the 4-block stack in the heavy-on-light regime ($m_{\\text{top}} \\ge 7\\times$) and comparing gap sag across all five solvers.",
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
        prompt: "Enter the severe heavy-on-light mass-ratio regime ($m_{\\text{top}} \\ge 7\\times$) to contrast solver overlap sag against `IPC` strict clearance.",
        hint: "How does placing a heavy block atop light blocks change the condition number $\\kappa(\\mathbf{W})$ of the Delassus matrix $\\mathbf{W} = \\mathbf{J}\\mathbf{M}^{-1}\\mathbf{J}^T$, and what two mechanisms stop `IPC` from ever crossing $d = 0$?",
        check: (_sim, params) => Number(params.topMassRatio ?? 2) >= 7,
        progressText: (_sim, params) => {
          const t = evalTower(params);
          return `m_top = ${t.masses[3]}x · Penalty = ${(t.penalty.minGap * 1000).toFixed(2)} mm · IPC = +${(t.ipc.minGap * 1000).toFixed(2)} mm`;
        },
        insight:
          "IPC's $C^2$ log-barrier diverges as $d \\to 0$ inside activation distance $\\hat{d}$, pairing with `CCD` line search so penetration is impossible."
      },
      takeaway:
        "IPC log-barrier potentials and `CCD` step filtering guarantee strict non-penetration $d > 0$ where Penalty, PGS, XPBD, and MuJoCo soften or sag.",
      whyExplanation:
        "You just reproduced the classic heavy-on-light mass-ratio benchmark across five solver families. High mass ratios blow up the Delassus condition number $\\kappa(\\mathbf{W}) \\propto m_{\\text{top}}/m_{\\text{bottom}}$, stalling few-iteration PGS sweeps while Penalty, XPBD, and MuJoCo compress into slight negative gaps; green `IPC` maintains strictly positive clearance ($d > 0$) via its $C^2$ log-barrier and `CCD` line search, at the honest engineering tradeoff of heavier projected Newton solves per step. This completes our Pillar 3 foundation in solid mechanics and contact solvers.",
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 },
      formalization: {
        label: "Formalize XPBD Compliance, MuJoCo Dual & IPC Barrier",
        formula:
          "\\tilde{\\alpha} = \\frac{1}{k\\,\\Delta t^2}, \\qquad b(d) = -(d - \\hat{d})^2 \\ln\\!\\left(\\frac{d}{\\hat{d}}\\right) \\; (0 < d < \\hat{d})",
        note: "XPBD regularizes constraints via compliance, while IPC enforces $d > 0$ via $C^2$ log-barriers and CCD, which is vital for differentiable contact.",
        citations: ["macklin2016xpbd", "li2020ipc", "deformer2026"]
      }
    }
  ],
  masteryQuiz: [
    {
      id: "lab36-q1",
      kicker: "Concept Check",
      title: "Spring-Stiffness Scaling of the Explicit CFL Limit",
      question:
        "An engineer stiffens every spring in a 10-mass elastic chain by `4x` ($k \\to 4k$) while keeping masses $m$ unchanged. By what factor must they adjust $\\Delta t$ to keep Explicit Central Difference below its spectral stability limit $\\Delta t_{\\text{CFL}} = 2 / \\omega_{\\max}$?",
      options: [
        "Shrink $\\Delta t$ by `4x`, because $\\omega_{\\max}$ scales linearly with spring stiffness $k$.",
        "Keep $\\Delta t$ unchanged, because Central Difference is symplectic and bounded for all $k$.",
        "Cut $\\Delta t$ in half (`2x` smaller), because $\\omega_{\\max} \\propto \\sqrt{k/m}$ doubles when $k$ quadruples.",
        "Double $\\Delta t$, because stiffer springs carry waves with smaller oscillation amplitudes."
      ],
      correctIndex: 2,
      hint: "Inside $\\omega_{\\max} = 2\\sqrt{k/m}\\sin\\!\\left(\\frac{(2N-1)\\pi}{2(2N+1)}\\right)$, how does replacing $k$ with $4k$ scale $\\omega_{\\max}$ and thus $\\Delta t_{\\text{CFL}} = 2 / \\omega_{\\max}$?",
      explanation:
        "Modal frequencies scale with $\\sqrt{k/m}$, so quadrupling $k$ doubles $\\omega_{\\max}$ and cuts $\\Delta t_{\\text{CFL}} = 2 / \\omega_{\\max}$ in half. Stepping above that halved ceiling pushes one root outside $|\\zeta| = 1$ and triggers checkerboard blowup.",
      presetPatch: { mode: "wave", cflFactor: 1.15, stepCursor: 56, linkageDtMs: 16, solverIters: 6, topMassRatio: 6 },
      visibleLayers: ["waveChain"],
      camera: { scale: 1.08, nx: 0.5, ny: 0.5 }
    },
    {
      id: "lab36-q2",
      kicker: "Concept Check",
      title: "Why Tiny Timesteps Cannot Stabilize Forward Euler on Undamped Oscillators",
      question:
        "A student integrates an undamped spring chain with explicit **Forward Euler** at $\\omega_{\\max}\\Delta t = 0.05$ and claims it will remain stable because `0.05` is `40x` below Central Difference's CFL ceiling of `2.0`. What is the flaw in their claim?",
      options: [
        "Forward Euler has spectral amplification $|\\zeta_{\\text{FE}}| = \\sqrt{1 + \\omega^2\\Delta t^2} > 1$ for every $\\Delta t > 0$, so it is unconditionally unstable on undamped oscillators and still spirals outward.",
        "Forward Euler has $|\\zeta_{\\text{FE}}| < 1$ below `2.0`, so it artificially damps the wave to zero like Backward Euler.",
        "Forward Euler is stable only when $\\omega_{\\max}\\Delta t > 2.0$, the exact opposite of Central Difference.",
        "Forward Euler conserves energy identically below `1.0`, matching Newmark-beta."
      ],
      correctIndex: 0,
      hint: "Compute the magnitude of Forward Euler's eigenvalues $\\zeta = 1 \\pm i\\omega\\Delta t$: is $\\sqrt{1 + (0.05)^2}$ less than, equal to, or strictly greater than `1`?",
      explanation:
        "For any nonzero $\\Delta t$, $|\\zeta_{\\text{FE}}| = \\sqrt{1 + \\omega^2\\Delta t^2} > 1$ strictly exceeds unity on undamped oscillators. Shrinking $\\Delta t$ only slows the exponential energy growth rather than making it stable, unlike symplectic Central Difference ($|\\zeta| = 1$ for $\\omega\\Delta t \\le 2$).",
      presetPatch: { mode: "wave", cflFactor: 0.75, stepCursor: 65, linkageDtMs: 16, solverIters: 6, topMassRatio: 6 },
      visibleLayers: ["waveChain", "energyPlot"],
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
    },
    {
      id: "lab36-q3",
      kicker: "Concept Check",
      title: "Why High-Gain Baumgarte Stabilization Fails at Large Steps",
      question:
        "On a 4-bar linkage stepped at $\\Delta t = 24\\text{ ms}$, an engineer tries to eliminate joint drift by cranking Baumgarte's spring-damper feedback gains $(\\alpha, \\beta)$ up by `50x` instead of using `P-ADMM`. What failure mode does that introduce?",
      options: [
        "High Baumgarte gains reduce the system to velocity-only $\\mathbf{J}\\mathbf{v} = \\mathbf{0}$ with zero position correction.",
        "High gains convert the circular pin constraints into one-sided Signorini inequalities.",
        "High gains force the coupler link to freeze at zero kinetic energy immediately.",
        "Huge feedback gains inject stiff artificial spring forces ($\\beta^2\\mathbf{g} + 2\\alpha\\dot{\\mathbf{g}}$) whose high natural frequency destabilizes or over-damps large-step integration, unlike direct nonlinear projection in `P-ADMM`."
      ],
      correctIndex: 3,
      hint: "In Baumgarte's stabilized equation $\\ddot{\\mathbf{g}} + 2\\alpha\\dot{\\mathbf{g}} + \\beta^2\\mathbf{g} = \\mathbf{0}$, what happens to the numerical stiffness of the differential equation when $\\beta\\Delta t \\gg 1$?",
      explanation:
        "Baumgarte stabilization acts like an artificial PD spring pulling drifted pins back toward $\\mathbf{g} = \\mathbf{0}$. Raising $\\beta$ arbitrarily creates stiff high-frequency dynamics that overshoot or destabilize at large $\\Delta t$, whereas primal-dual `P-ADMM` projects directly onto $\\mathbf{g}(\\mathbf{q}_{n+1}) = \\mathbf{0}$ without fragile spring tuning.",
      presetPatch: { mode: "linkage", cflFactor: 0.75, stepCursor: 60, linkageDtMs: 24, solverIters: 6, topMassRatio: 6 },
      visibleLayers: ["linkage", "driftPlot"],
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
    },
    {
      id: "lab36-q4",
      kicker: "Concept Check",
      title: "Timestep-Invariant Compliance Scaling in XPBD",
      question:
        "An animation engineer halves the simulation timestep ($\\Delta t \\to \\Delta t / 2$) in an **XPBD** soft-body simulation while keeping physical spring stiffness $k$ fixed. How does XPBD's effective compliance parameter $\\tilde{\\alpha} = 1 / (k\\,\\Delta t^2)$ adjust so the material feels identically soft?",
      options: [
        "It quadruples (`4x`), compensating exactly for the `4x` stiffer $1/\\Delta t^2$ position-step scaling so physical stiffness $k$ stays timestep-invariant.",
        "It halves (`2x` smaller), preventing XPBD from collapsing into classic PBD.",
        "It stays constant regardless of $\\Delta t$, because physical stiffness $k$ is fixed.",
        "It drops by `4x` so smaller timesteps automatically lock contacts into rigid IPC barriers."
      ],
      correctIndex: 0,
      hint: "Replace $\\Delta t$ with $\\Delta t / 2$ inside $\\tilde{\\alpha} = 1 / (k\\,\\Delta t^2)$: by what exact factor does $\\tilde{\\alpha}$ change?",
      explanation:
        "Because $\\Delta t^2$ sits in the denominator of $\\tilde{\\alpha} = 1 / (k\\,\\Delta t^2)$, halving $\\Delta t$ multiplies $\\tilde{\\alpha}$ by $1 / (1/2)^2 = 4$. That exact `4x` scaling matches implicit backward Euler on a spring of physical stiffness $k$, removing classic PBD's timestep-dependent stiffening.",
      presetPatch: { mode: "contact", cflFactor: 0.75, stepCursor: 48, linkageDtMs: 16, solverIters: 6, topMassRatio: 6 },
      visibleLayers: ["tower", "gapChart"],
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
    },
    {
      id: "lab36-q5",
      kicker: "Concept Check",
      title: "Why IPC Needs Both a Diverging Log-Barrier and CCD Line Search",
      question:
        "In **Incremental Potential Contact (`IPC`)**, the $C^2$ log-barrier $b(d) = -(d - \\hat{d})^2 \\ln(d / \\hat{d})$ already blows up to $+\\infty$ as separation $d \\to 0^+$. A developer argues that this infinite energy wall makes **Continuous Collision Detection (`CCD`)** line search redundant. What is the flaw in their argument?",
      options: [
        "The log-barrier only activates when $d > \\hat{d}$, leaving $0 < d < \\hat{d}$ unprotected.",
        "A discrete Newton update $\\mathbf{x} + \\Delta\\mathbf{x}$ can leap straight over $d = 0$ into negative overlap $d < 0$ where $\\ln(d / \\hat{d})$ is undefined, so `CCD` is required to cap step fraction $\\alpha \\le \\alpha_{\\max}$ strictly inside $d > 0$.",
        "`CCD` is only used to compute Coulomb friction coefficients and does not affect penetration.",
        "Without `CCD`, the log-barrier loses its $C^2$ smoothness at $d = \\hat{d}$."
      ],
      correctIndex: 1,
      hint: "What happens if a full discrete Newton step jumps from $d = +1\\text{ mm}$ straight to $d = -3\\text{ mm}$ without checking whether the linear path crossed $d = 0$?",
      explanation:
        "An infinite barrier at $d = 0^+$ only repels iterates that stay inside the feasible domain $d > 0$. Because a raw Newton step can tunnel straight across $d = 0$ into invalid negative gaps, `CCD` computes the earliest collision fraction $\\alpha_{\\max}$ along $\\Delta\\mathbf{x}$ and filters the line search to guarantee strictly intersection-free states.",
      presetPatch: { mode: "contact", cflFactor: 0.75, stepCursor: 48, linkageDtMs: 16, solverIters: 4, topMassRatio: 8 },
      visibleLayers: ["tower", "gapChart"],
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
    }
  ],
  diveDeeper: [
    {
      id: "dd-intro-1-hook",
      slideIds: ["intro-0-overview", "intro-1-hook"],
      title: "Semi-Discrete Elastodynamics and Modal Decomposition",
      category: "theory",
      markdown:
        "Discretizing an elastic bar or 10-mass spring chain in space yields the second-order ODE system $\\mathbf{M}\\ddot{\\mathbf{u}} + \\mathbf{K}\\mathbf{u} = \\mathbf{0}$ [@hughes2000fem]. Projecting onto the generalized eigenmodes $\\mathbf{K}\\boldsymbol{\\phi}_k = \\omega_k^2 \\mathbf{M}\\boldsymbol{\\phi}_k$ decouples the system into $N$ independent scalar harmonic oscillators $\\ddot{q}_k + \\omega_k^2 q_k = 0$, allowing exact stability analysis of any linear time integrator mode by mode.",
      formula: "\\mathbf{M}\\ddot{\\mathbf{u}} + \\mathbf{K}\\mathbf{u} = \\mathbf{0} \\iff \\ddot{q}_k + \\omega_k^2 q_k = 0, \\quad k = 1, \\dots, N",
      citations: ["hughes2000fem"]
    },
    {
      id: "dd-intro-2-rules",
      slideId: "intro-2-wave-rules",
      title: "Why Forward Euler Always Diverges on Pure Oscillators",
      category: "theory",
      markdown:
        "Writing a scalar harmonic oscillator as a first-order state $[q, v]^T$ and applying Forward Euler yields amplification eigenvalues $\\zeta = 1 \\pm i\\omega\\Delta t$, whose magnitude is $|\\zeta| = \\sqrt{1 + \\omega^2\\Delta t^2} > 1$ for every $\\Delta t > 0$ [@hughes2000fem]. Symplectic (semi-implicit) Euler and Central Difference instead keep $|\\zeta| = 1$ identically across the entire interval $0 < \\omega\\Delta t \\le 2$.",
      formula: "|\\zeta_{\\text{FE}}| = \\sqrt{1 + \\omega^2\\Delta t^2} > 1, \\qquad |\\zeta_{\\text{CD}}| = 1 \\iff \\omega\\Delta t \\le 2",
      citations: ["hughes2000fem"]
    },
    {
      id: "dd-intro-3-spectral",
      slideId: "intro-3-spectral-energy",
      title: "Spectral Radius, Phase Error, and Newmark-beta Parameters",
      category: "theory",
      markdown:
        "The two-parameter Newmark family covers Explicit Central Difference ($\\beta = 0, \\gamma = 1/2$), Constant Average Acceleration ($\\beta = 1/4, \\gamma = 1/2$), and Linear Acceleration ($\\beta = 1/6, \\gamma = 1/2$) [@hughes2000fem]. Unconditional stability requires $2\\beta \\ge \\gamma \\ge 1/2$; setting $\\gamma > 1/2$ introduces controllable high-frequency algorithmic damping to filter spurious mesh ringing without degrading low-frequency waves.",
      formula: "|\\zeta_{\\text{BE}}| = \\frac{1}{\\sqrt{1 + \\omega^2\\Delta t^2}} < 1, \\qquad |\\zeta_{\\text{Newmark}(1/4,1/2)}| = 1",
      citations: ["hughes2000fem"]
    },
    {
      id: "dd-intro-4-linkage",
      slideId: "intro-4-linkage",
      title: "Differential-Algebraic Equations (Index-3 DAE) and Drift",
      category: "theory",
      markdown:
        "Constrained multibody dynamics forms an index-3 Differential-Algebraic Equation pairing $\\mathbf{M}\\ddot{\\mathbf{q}} = \\mathbf{f} + \\mathbf{J}^T\\boldsymbol{\\lambda}$ with $\\mathbf{g}(\\mathbf{q}) = \\mathbf{0}$ [@acary2008]. Differentiating $\\mathbf{g} = \\mathbf{0}$ once gives velocity-level $\\mathbf{J}\\mathbf{v} = \\mathbf{0}$ and twice gives acceleration-level $\\mathbf{J}\\ddot{\\mathbf{q}} + \\dot{\\mathbf{J}}\\mathbf{v} = \\mathbf{0}$; stepping those differentiated forms without nonlinear position projection accumulates quadratic drift off the curved manifold.",
      formula: "\\mathbf{M}\\ddot{\\mathbf{q}} - \\mathbf{J}(\\mathbf{q})^T\\boldsymbol{\\lambda} = \\mathbf{f}, \\qquad \\mathbf{g}(\\mathbf{q}) = \\mathbf{0}",
      citations: ["acary2008"]
    },
    {
      id: "dd-intro-5-contact",
      slideId: "intro-5-contact-iterative",
      title: "XPBD Compliance vs MuJoCo Convex Dual Regularization",
      category: "architecture",
      markdown:
        "XPBD [@macklin2016xpbd] introduces a compliance matrix $\\tilde{\\boldsymbol{\\alpha}} = (\\mathbf{K}\\Delta t^2)^{-1}$ into Lagrange multiplier updates, proving equivalence to implicit backward Euler on a quadratic spring potential while staying fast per iteration. MuJoCo and nonsmooth mechanics solvers [@acary2008] regularize the Delassus matrix $\\mathbf{W} + \\mathbf{R}$ into a strictly convex quadratic program that solves reliably on GPUs even under redundant contacts.",
      formula: "\\Delta\\lambda = \\frac{-C(\\mathbf{x}) - \\tilde{\\alpha}\\lambda}{\\nabla C\\,\\mathbf{M}^{-1}\\nabla C^T + \\tilde{\\alpha}}, \\qquad \\min_{\\boldsymbol{\\lambda}\\ge 0}\\tfrac{1}{2}\\boldsymbol{\\lambda}^T(\\mathbf{W}+\\mathbf{R})\\boldsymbol{\\lambda} + \\boldsymbol{\\lambda}^T\\mathbf{r}",
      citations: ["macklin2016xpbd", "acary2008"]
    },
    {
      id: "dd-intro-6-ipc",
      slideId: "intro-6-ipc",
      title: "IPC C2 Log-Barrier Properties and Differentiable Smoothness",
      category: "systems",
      markdown:
        "Unlike raw $-\\ln(d)$ barriers that exert infinite-range forces across a room, IPC's barrier $b(d) = -(d - \\hat{d})^2 \\ln(d / \\hat{d})$ has compact support strictly inside $0 < d < \\hat{d}$ with continuous value, gradient, and Hessian ($C^2$) right at $d = \\hat{d}$ [@li2020ipc]. That $C^2$ smoothness enables second-order Newton convergence and clean gradients for differentiable contact pipelines and neural correctors [@deformer2026].",
      formula: "b(d) = \\begin{cases} -(d - \\hat{d})^2 \\ln(d / \\hat{d}), & 0 < d < \\hat{d} \\\\ 0, & d \\ge \\hat{d} \\end{cases}",
      citations: ["li2020ipc", "deformer2026"]
    },
    {
      id: "dd-step-1-cfl",
      slideId: "wave-cfl-explicit",
      title: "Exact Discrete Spectrum and Element-Level Eigenvalue Bound",
      category: "theory",
      markdown:
        "For an $N$-mass uniform chain with mass $m$ and spring stiffness $k$ fixed at one end and free at the other, the exact modal frequencies are $\\omega_j = 2\\sqrt{k/m}\\sin\\!\\left(\\frac{(2j-1)\\pi}{2(2N+1)}\\right)$, approaching $2\\sqrt{k/m}$ as $N \\to \\infty$ [@hughes2000fem]. On general unstructured FEM meshes, computing the global $\\omega_{\\max}$ is expensive, so explicit codes invoke the **element-eigenvalue theorem** $\\omega_{\\max}^{\\text{global}} \\le \\max_e \\omega_{\\max}^e$ to compute safe $O(N)$ local CFL bounds.",
      formula: "\\omega_{\\max} = 2\\sqrt{\\frac{k}{m}}\\sin\\!\\left(\\frac{(2N-1)\\pi}{2(2N+1)}\\right) < 2\\sqrt{\\frac{k}{m}}",
      citations: ["hughes2000fem"]
    },
    {
      id: "dd-bridge-1-energy",
      slideId: "bridge-wave-to-energy",
      title: "Symplectic vs Energy-Conserving Integrators on Nonlinear Systems",
      category: "theory",
      markdown:
        "On linear elastodynamics, Newmark ($\\frac{1}{4}, \\frac{1}{2}$) conserves exact quadratic energy $E = \\frac{1}{2}\\mathbf{v}^T\\mathbf{M}\\mathbf{v} + \\frac{1}{2}\\mathbf{u}^T\\mathbf{K}\\mathbf{u}$ identically [@hughes2000fem]. Subtlety: on strongly nonlinear finite-strain hyperelasticity, plain trapezoidal Newmark can actually lose stability and blow up over long horizons, motivating specialized **energy-momentum conserving** schemes (Simo-Tarnow) or generalized-alpha high-frequency dampers.",
      formula: "E_n = \\tfrac{1}{2}\\mathbf{v}_n^T\\mathbf{M}\\mathbf{v}_n + \\tfrac{1}{2}\\mathbf{u}_n^T\\mathbf{K}\\mathbf{u}_n = E_0 \\quad \\forall n \\ge 0",
      citations: ["hughes2000fem"]
    },
    {
      id: "dd-step-2-newmark",
      slideId: "wave-damping-newmark",
      title: "Why Graphics Engines Still Sometimes Choose Backward Euler",
      category: "systems",
      markdown:
        "Despite its artificial numerical damping, single-step linearized Backward Euler remains popular in real-time cloth and soft-body graphics because damping suppresses distracting high-frequency mesh jitter automatically [@macklin2016xpbd]. In scientific vibration, acoustics, or crash energy audits, however, Backward Euler's $|\\zeta| < 1$ bias corrupts physical decay rates, making Newmark-beta or HHT-alpha essential [@hughes2000fem].",
      formula: "\\mathbf{u}_{n+1} - \\mathbf{u}_n = \\frac{\\Delta t}{2}(\\mathbf{v}_n + \\mathbf{v}_{n+1}), \\qquad \\mathbf{v}_{n+1} - \\mathbf{v}_n = \\frac{\\Delta t}{2}(\\mathbf{a}_n + \\mathbf{a}_{n+1})",
      citations: ["macklin2016xpbd", "hughes2000fem"]
    },
    {
      id: "dd-bridge-2-linkage",
      slideId: "bridge-wave-to-linkage",
      title: "Baumgarte Stabilization Tuning Hazards",
      category: "theory",
      markdown:
        "Baumgarte stabilization replaces $\\ddot{\\mathbf{g}} = \\mathbf{0}$ with $\\ddot{\\mathbf{g}} + 2\\alpha\\dot{\\mathbf{g}} + \\beta^2\\mathbf{g} = \\mathbf{0}$ to pull drifted joints back exponentially [@acary2008]. Choosing $\\alpha, \\beta$ too small leaves visible tearing; choosing them too large injects stiff artificial springs that trigger instability or excessive damping, whereas primal-dual projection solves $\\mathbf{g}(\\mathbf{q}_{n+1}) = \\mathbf{0}$ directly without fragile spring gains.",
      formula: "\\mathbf{J}\\ddot{\\mathbf{q}} + \\dot{\\mathbf{J}}\\mathbf{v} + 2\\alpha\\mathbf{J}\\mathbf{v} + \\beta^2\\mathbf{g}(\\mathbf{q}) = \\mathbf{0}",
      citations: ["acary2008"]
    },
    {
      id: "dd-step-3-padmm",
      slideId: "four-bar-padmm",
      title: "Primal-Dual P-ADMM for Coupled Joints and Frictional Contact",
      category: "architecture",
      markdown:
        "Proximal Alternating Direction Method of Multipliers (`P-ADMM`) splits constrained multibody stepping into alternating unconstrained quadratic primal updates for $(\\mathbf{q}, \\mathbf{v})$ and trivial closed-form dual projections onto bilateral joint manifolds and Coulomb friction cones [@acary2008]. Its fixed matrix factorization amortizes cleanly across iterations, making it a strong backbone for unified robotics and CAD mechanism solvers.",
      formula: "\\mathcal{L}_\\rho(\\mathbf{q}, \\boldsymbol{\\lambda}) = E(\\mathbf{q}) + \\boldsymbol{\\lambda}^T\\mathbf{g}(\\mathbf{q}) + \\frac{\\rho}{2}\\|\\mathbf{g}(\\mathbf{q})\\|_2^2",
      citations: ["acary2008"]
    },
    {
      id: "dd-bridge-3-tower",
      slideId: "bridge-linkage-to-tower",
      title: "Why High Mass Ratios Break Iterative PGS Contact Stacks",
      category: "systems",
      markdown:
        "The spectral radius of Projected Gauss-Seidel (`PGS`) on a vertical stack of contacts scales unfavorably with the condition number of the Delassus matrix $\\mathbf{W} = \\mathbf{J}\\mathbf{M}^{-1}\\mathbf{J}^T$ [@acary2008]. Placing an `8x` heavier block atop light blocks makes $\\kappa(\\mathbf{W})$ jump sharply, so `4` to `8` Gauss-Seidel sweeps fail to transmit top-block weight down to the floor, causing bottom contacts to sag into penetration [@macklin2016xpbd].",
      formula: "\\kappa(\\mathbf{W}) = \\frac{\\lambda_{\\max}(\\mathbf{J}\\mathbf{M}^{-1}\\mathbf{J}^T)}{\\lambda_{\\min}(\\mathbf{J}\\mathbf{M}^{-1}\\mathbf{J}^T)} \\propto \\frac{m_{\\text{top}}}{m_{\\text{bottom}}}",
      citations: ["acary2008", "macklin2016xpbd"]
    },
    {
      id: "dd-step-4-ipc",
      slideId: "contact-tower-ipc",
      title: "Continuous Collision Detection (CCD) and Projected Newton",
      category: "systems",
      markdown:
        "Inside each IPC Newton iteration, **Continuous Collision Detection (`CCD`)** computes the largest safe fraction $\\alpha_{\\max} \\in (0, 1]$ along search direction $\\Delta\\mathbf{x}$ before any vertex-face or edge-edge pair reaches distance $d = 0$, guaranteeing an intersection-free feasible interior [@li2020ipc]. Pairing positive-definite Hessian projection with `CCD` backtracking ensures global convergence even for extreme mass ratios and thin-shell folding [@deformer2026].",
      formula: "\\alpha_{\\max} = \\sup\\left\\{\\alpha \\in (0, 1] : d\\big(\\mathbf{x} + s\\,\\Delta\\mathbf{x}\\big) > 0 \\;\\forall s \\in [0, \\alpha]\\right\\}",
      citations: ["li2020ipc", "deformer2026"]
    }
  ]
};
