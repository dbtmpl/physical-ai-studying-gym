import React from "react";
import type {
  DragHandle,
  HudMetric,
  LabDefinition,
  LabInspectorProps,
  LabParams,
  LabRenderState,
  SafeRect
} from "../../types/lab";
import {
  PALETTE,
  clamp,
  drawBadge,
  drawDashedLeader,
  drawDragHandle,
  drawPanelFrame,
  drawPillLabel,
  hasLayer,
  isHandleFocused
} from "../../components/canvasPrimitives";
import {
  computeEulerIntegrals,
  computeTotalVariation,
  estimateShockLocation,
  evaluateFluxLimiter,
  initBurgersProfile,
  initLinearAdvectionProfile,
  initSodTube,
  solveSodExact,
  stepBurgersConservative,
  stepBurgersNonConservative,
  stepEulerSod,
  stepLinearAdvection,
  type Euler1DState,
  type FluxLimiter,
  type HyperbolicPde,
  type HyperbolicScheme
} from "../../sim/cfdDiscretization";

const N_CELLS = 120;
const DX = 1 / N_CELLS;

function insetSafe(safe: SafeRect, margin = 16): SafeRect {
  const x = safe.x + margin;
  const y = safe.y + margin;
  const w = Math.max(120, safe.w - margin * 2);
  const h = Math.max(120, safe.h - margin * 2);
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

function computeSwebyLayout(botX: number, botY: number, botW: number, botH: number) {
  const stacked = botW < 460;
  if (stacked) {
    const swebyH = Math.max(46, Math.floor((botH - 12) * 0.56));
    const tvY = botY + swebyH + 10;
    const tvH = Math.max(36, botH - swebyH - 10);
    return {
      stacked,
      swebyX: botX,
      swebyY: botY,
      swebyW: botW,
      swebyH,
      tvX: botX,
      tvY,
      tvW: botW,
      tvH
    };
  }
  const leftW = botW * 0.44;
  return {
    stacked,
    swebyX: botX,
    swebyY: botY,
    swebyW: leftW,
    swebyH: botH,
    tvX: botX + leftW + 18,
    tvY: botY + 6,
    tvW: Math.max(40, botW - leftW - 22),
    tvH: Math.max(36, botH - 16)
  };
}

export interface HyperbolicSim {
  pde: HyperbolicPde;
  scheme: HyperbolicScheme;
  limiter: FluxLimiter;
  cfl: number;
  simTime: number;
  stepCount: number;
  uLinear: Float64Array;
  uLinearInitTv: number;
  uBurgersCons: Float64Array;
  uBurgersNonCons: Float64Array;
  sod: Euler1DState;
  sodInitMass: number;
  sodInitEnergy: number;
  tvHistory: number[];
  probeX: number; // [0.05..0.95]
  swebyR: number; // [0..3.0]
  showSweby: boolean;
  accumDt: number;
}

function createFreshState(params: LabParams): HyperbolicSim {
  const pde = (String(params.pde ?? "linear") as HyperbolicPde);
  const scheme = (String(params.scheme ?? "muscl_tvd") as HyperbolicScheme);
  const limiter = (String(params.limiter ?? "vanleer") as FluxLimiter);
  const cfl = clamp(Number(params.cfl ?? 0.65), 0.15, 1.35);

  const uLinear = initLinearAdvectionProfile(N_CELLS);
  const uLinearInitTv = computeTotalVariation(uLinear);
  const uBurgersCons = initBurgersProfile(N_CELLS, 1.2, 0.2, 0.2);
  const uBurgersNonCons = initBurgersProfile(N_CELLS, 1.2, 0.2, 0.2);
  const sod = initSodTube(N_CELLS, 1.4);
  const sodInt = computeEulerIntegrals(sod, DX);

  const sim: HyperbolicSim = {
    pde,
    scheme,
    limiter,
    cfl,
    simTime: 0,
    stepCount: 0,
    uLinear,
    uLinearInitTv,
    uBurgersCons,
    uBurgersNonCons,
    sod,
    sodInitMass: sodInt.totalMass,
    sodInitEnergy: sodInt.totalEnergy,
    tvHistory: [uLinearInitTv],
    probeX: 0.45,
    swebyR: 1.4,
    showSweby: true,
    accumDt: 0
  };

  // Pre-advance briefly so initial canvas immediately shows distinct wave physics
  const preSteps = pde === "sod" ? 28 : 22;
  advanceHyperbolicSteps(sim, preSteps);
  return sim;
}

function advanceHyperbolicSteps(sim: HyperbolicSim, count: number): void {
  for (let s = 0; s < count; s++) {
    if (sim.pde === "linear") {
      const dt = (sim.cfl * DX) / 1.0;
      sim.uLinear = stepLinearAdvection(sim.uLinear, 1.0, DX, dt, sim.scheme, sim.limiter);
      sim.simTime += dt;
      sim.tvHistory.push(computeTotalVariation(sim.uLinear));
    } else if (sim.pde === "burgers") {
      let maxSpeed = 1.2;
      for (let i = 0; i < N_CELLS; i++) {
        maxSpeed = Math.max(maxSpeed, Math.abs(sim.uBurgersCons[i]));
      }
      const dt = (sim.cfl * DX) / Math.max(0.5, maxSpeed);
      sim.uBurgersCons = stepBurgersConservative(
        sim.uBurgersCons,
        DX,
        dt,
        sim.scheme,
        sim.limiter
      );
      sim.uBurgersNonCons = stepBurgersNonConservative(sim.uBurgersNonCons, DX, dt);
      sim.simTime += dt;
      sim.tvHistory.push(computeTotalVariation(sim.uBurgersCons));
      // Loop Burgers back cleanly after shock approaches right boundary
      if (sim.simTime > 0.95) {
        sim.uBurgersCons = initBurgersProfile(N_CELLS, 1.2, 0.2, 0.2);
        sim.uBurgersNonCons = initBurgersProfile(N_CELLS, 1.2, 0.2, 0.2);
        sim.simTime = 0;
        sim.tvHistory = [computeTotalVariation(sim.uBurgersCons)];
      }
    } else {
      // 1D Euler Sod Shock Tube
      let maxWave = 1.2;
      for (let i = 0; i < N_CELLS; i++) {
        const r = Math.max(1e-4, sim.sod.rho[i]);
        const u = sim.sod.mom[i] / r;
        const p = Math.max(1e-4, 0.4 * (sim.sod.energy[i] - 0.5 * r * u * u));
        const c = Math.sqrt((1.4 * p) / r);
        maxWave = Math.max(maxWave, Math.abs(u) + c);
      }
      const dt = (sim.cfl * DX) / maxWave;
      sim.sod = stepEulerSod(sim.sod, DX, dt, sim.scheme, sim.limiter, 1.4);
      sim.simTime += dt;
      sim.tvHistory.push(computeTotalVariation(sim.sod.rho));
      if (sim.simTime > 0.23) {
        sim.sod = initSodTube(N_CELLS, 1.4);
        sim.simTime = 0;
        sim.tvHistory = [computeTotalVariation(sim.sod.rho)];
      }
    }
    sim.stepCount += 1;
    if (sim.tvHistory.length > 90) {
      sim.tvHistory.shift();
    }
  }
}

function syncSimParams(sim: HyperbolicSim, params: LabParams): void {
  const pde = (String(params.pde ?? "linear") as HyperbolicPde);
  const scheme = (String(params.scheme ?? "muscl_tvd") as HyperbolicScheme);
  const limiter = (String(params.limiter ?? "vanleer") as FluxLimiter);
  const cfl = clamp(Number(params.cfl ?? 0.65), 0.15, 1.35);

  if (pde !== sim.pde || scheme !== sim.scheme || limiter !== sim.limiter) {
    const fresh = createFreshState(params);
    fresh.probeX = sim.probeX;
    fresh.swebyR = sim.swebyR;
    fresh.showSweby = sim.showSweby;
    Object.assign(sim, fresh);
    return;
  }
  sim.cfl = cfl;
}

const Lab17Inspector: React.FC<LabInspectorProps<HyperbolicSim>> = ({
  sim,
  params
}) => {
  const limiter = (String(params.limiter ?? "vanleer") as FluxLimiter);
  const scheme = (String(params.scheme ?? "muscl_tvd") as HyperbolicScheme);

  // SVG 1: Sweby TVD Diagram φ(r) vs r in [0, 3]
  const W = 264;
  const H = 128;
  const padL = 28;
  const padR = 12;
  const padT = 12;
  const padB = 22;
  const pw = W - padL - padR;
  const ph = H - padT - padB;
  const xOfR = (r: number) => padL + (clamp(r, 0, 3) / 3) * pw;
  const yOfPhi = (phi: number) => padT + ph - (clamp(phi, 0, 2.2) / 2.2) * ph;

  // TVD admissible polygon: (0,0)->(0.5,1)->(1,1)->(2,2)->(3,2)->(3,1)->(1,1)->(0,0)
  const tvdPoly = [
    [0, 0],
    [0.5, 1],
    [1, 1],
    [2, 2],
    [3, 2],
    [3, 1],
    [1, 1],
    [0, 0]
  ]
    .map(([r, p]) => `${xOfR(r).toFixed(1)},${yOfPhi(p).toFixed(1)}`)
    .join(" ");

  const buildCurve = (lim: FluxLimiter) => {
    const pts: string[] = [];
    for (let i = 0; i <= 48; i++) {
      const r = (i / 48) * 3;
      pts.push(`${xOfR(r).toFixed(1)},${yOfPhi(evaluateFluxLimiter(r, lim)).toFixed(1)}`);
    }
    return pts.join(" ");
  };

  const activePhi = evaluateFluxLimiter(sim.swebyR, limiter);
  const tvCur = sim.tvHistory[sim.tvHistory.length - 1] ?? 0;

  return React.createElement(
    "div",
    { style: { display: "flex", flexDirection: "column", gap: "8px" } },
    React.createElement(
      "div",
      { style: { fontSize: "11px", color: PALETTE.sub, fontWeight: 600 } },
      `Sweby TVD Limiter Diagram φ(r): Active ${scheme === "muscl_tvd" ? limiter : scheme}`
    ),
    React.createElement(
      "svg",
      {
        viewBox: `0 0 ${W} ${H}`,
        style: {
          width: "100%",
          height: "auto",
          background: "#f8fafc",
          borderRadius: "8px",
          border: `1px solid ${PALETTE.line}`
        }
      },
      // Shaded 2nd-order TVD region
      React.createElement("polygon", {
        points: tvdPoly,
        fill: "rgba(27, 175, 122, 0.14)",
        stroke: "rgba(27, 175, 122, 0.35)",
        strokeWidth: 1
      }),
      // Axes
      React.createElement("line", {
        x1: padL,
        y1: padT + ph,
        x2: padL + pw,
        y2: padT + ph,
        stroke: PALETTE.line
      }),
      React.createElement("line", {
        x1: padL,
        y1: padT,
        x2: padL,
        y2: padT + ph,
        stroke: PALETTE.line
      }),
      // Background limiters
      React.createElement("polyline", {
        points: buildCurve("minmod"),
        fill: "none",
        stroke: limiter === "minmod" ? PALETTE.blue : "rgba(42,120,214,0.3)",
        strokeWidth: limiter === "minmod" ? 2.4 : 1.2
      }),
      React.createElement("polyline", {
        points: buildCurve("vanleer"),
        fill: "none",
        stroke: limiter === "vanleer" ? PALETTE.purple : "rgba(98,80,214,0.3)",
        strokeWidth: limiter === "vanleer" ? 2.4 : 1.2
      }),
      React.createElement("polyline", {
        points: buildCurve("superbee"),
        fill: "none",
        stroke: limiter === "superbee" ? PALETTE.orange : "rgba(235,104,52,0.3)",
        strokeWidth: limiter === "superbee" ? 2.4 : 1.2
      }),
      // Live probe dot on active curve
      React.createElement("circle", {
        cx: xOfR(sim.swebyR),
        cy: yOfPhi(activePhi),
        r: 4.5,
        fill: PALETTE.ink,
        stroke: "#ffffff",
        strokeWidth: 1.5
      }),
      [0, 1, 2, 3].map((rVal) =>
        React.createElement(
          "text",
          {
            key: rVal,
            x: xOfR(rVal),
            y: H - 6,
            textAnchor: "middle",
            fontSize: "8.5",
            fill: PALETTE.sub,
            fontFamily: "ui-monospace, monospace"
          },
          `r=${rVal}`
        )
      ),
      [0, 1, 2].map((pVal) =>
        React.createElement(
          "text",
          {
            key: pVal,
            x: padL - 4,
            y: yOfPhi(pVal) + 3,
            textAnchor: "end",
            fontSize: "8.5",
            fill: PALETTE.sub,
            fontFamily: "ui-monospace, monospace"
          },
          pVal.toFixed(0)
        )
      )
    ),
    React.createElement(
      "div",
      {
        style: {
          display: "grid",
          gridTemplateColumns: "1fr 1fr",
          gap: "6px",
          fontSize: "10px",
          fontFamily: "ui-monospace, monospace"
        }
      },
      React.createElement(
        "div",
        {
          style: {
            padding: "5px 7px",
            borderRadius: "6px",
            background: "#f8fafc",
            border: `1px solid ${PALETTE.line}`
          }
        },
        `φ(${sim.swebyR.toFixed(2)}) = ${activePhi.toFixed(3)}`
      ),
      React.createElement(
        "div",
        {
          style: {
            padding: "5px 7px",
            borderRadius: "6px",
            background: "#f8fafc",
            border: `1px solid ${PALETTE.line}`
          }
        },
        `TV(u) = ${tvCur.toFixed(3)}`
      )
    )
  );
};

export const lab17UpwindingFluxLimiters: LabDefinition<HyperbolicSim> = {
  slug: "upwinding-shocks-flux-limiters",
  code: "1.7",
  pillarId: "pillar1",
  title: "Upwinding, Shocks & TVD Flux Limiters",
  shortTitle: "Shocks & Limiters",
  subtitle:
    "120-cell 1D Finite-Volume solver for linear advection, conservative vs non-conservative Burgers shocks, and the Euler Sod shock tube.",
  tags: ["Physics Theory", "Foundational"],
  previewKind: "shocktube",
  controlsSummary:
    "Select PDE, numerical flux scheme, TVD limiter, and CFL number; drag the wave probe and Sweby slope-ratio cursor.",
  landmarkPapers: ["leveque2002", "ferziger2020", "anderson2010"],
  hasTransport: true,
  introPages: [
    {
      id: "intro-1-hook",
      kicker: "Shock-Capturing Numerics",
      title: "Keeping Shock Waves Sharp Without Blowing Up",
      body: "Simulating shock waves or steep fronts creates a classic numerical dilemma: naive symmetric grids erupt in wild ripples, while safe first-order averaging smears crisp edges into blurry hills. Modern CFD solvers balance both using nonlinear flux limiters that keep shocks razor-sharp without ringing.",
      callout: "The solid blue curve tracks the dashed exact wave profile without spurious wiggles.",
      presetPatch: { pde: "linear", scheme: "muscl_tvd", limiter: "vanleer", cfl: 0.7 },
      visibleLayers: [],
      focusHandles: [],
      hudIndices: [0],
      autoPlay: true,
      camera: { scale: 1.12, nx: 0.50, ny: 0.48 }
    },
    {
      id: "intro-2-visual",
      kicker: "Visual Guide",
      title: "Reading the Sweby Zone & Total Variation",
      body: "The bottom-left green polygon marks Sweby's safe zone for flux limiters: any curve inside preserves sharpness on smooth hills while flattening corners to prevent overshoot. On the bottom right, the Total Variation line stays flat and green whenever numerical oscillations are suppressed.",
      callout: "A rising red Total Variation line warns that numerical ringing or instability has begun.",
      presetPatch: { pde: "linear", scheme: "muscl_tvd", limiter: "vanleer", cfl: 0.7 },
      visibleLayers: ["sweby"],
      focusHandles: [],
      hudIndices: [1],
      autoPlay: true,
      camera: { scale: 1.0, nx: 0.50, ny: 0.50 }
    },
    {
      id: "intro-3-tool",
      kicker: "Your Tool",
      title: "Upwinding, Shock Speed & Riemann Fans",
      body: "Next you will tame central-difference blowup with upwinding, compare conservative versus non-conservative Burgers shock speed, tune TVD limiters inside Sweby's region, and explore a full three-wave Euler Sod shock tube.",
      callout: "Dashed lines mark exact Riemann waves: rarefaction fan, contact jump, and shock front.",
      presetPatch: { pde: "sod", scheme: "muscl_tvd", limiter: "vanleer", cfl: 0.6 },
      visibleLayers: ["sweby"],
      focusHandles: [],
      hudIndices: [2],
      autoPlay: true,
      camera: { scale: 1.0, nx: 0.50, ny: 0.50 }
    }
  ],
  defaultParams: {
    pde: "linear",
    scheme: "muscl_tvd",
    limiter: "vanleer",
    cfl: 0.65
  },
  controls: [
    {
      kind: "segment",
      key: "pde",
      label: "Hyperbolic PDE",
      options: [
        { value: "linear", label: "Linear Advection" },
        { value: "burgers", label: "Burgers Shock" },
        { value: "sod", label: "Sod Shock Tube" }
      ]
    },
    {
      kind: "segment",
      key: "scheme",
      label: "Discretization Scheme",
      options: [
        { value: "central", label: "Central" },
        { value: "upwind", label: "1st Upwind" },
        { value: "lax_wendroff", label: "Lax-Wendroff" },
        { value: "muscl_tvd", label: "MUSCL-TVD" }
      ]
    },
    {
      kind: "segment",
      key: "limiter",
      label: "TVD Flux Limiter",
      options: [
        { value: "minmod", label: "Minmod" },
        { value: "vanleer", label: "van Leer" },
        { value: "superbee", label: "Superbee" }
      ],
      visibleWhen: (p) => p.scheme === "muscl_tvd"
    },
    {
      kind: "slider",
      key: "cfl",
      label: "Courant Number (CFL)",
      min: 0.2,
      max: 1.25,
      step: 0.05,
      format: (v) => (v > 1 ? `${v.toFixed(2)} (UNSTABLE!)` : v.toFixed(2))
    }
  ],
  presets: [
    {
      id: "central-instability",
      label: "Central Dispersion Blowup",
      description: "Unconditional explicit central instability without upwinding.",
      params: { pde: "linear", scheme: "central", limiter: "vanleer", cfl: 0.65 }
    },
    {
      id: "muscl-tvd-clean",
      label: "MUSCL-TVD (van Leer)",
      description: "Sharp discontinuity with zero spurious Gibbs overshoot.",
      params: { pde: "linear", scheme: "muscl_tvd", limiter: "vanleer", cfl: 0.7 }
    },
    {
      id: "burgers-rh-mismatch",
      label: "Burgers Conservative vs Non-Cons",
      description: "Non-conservative u·uₓ lags behind exact Rankine-Hugoniot speed.",
      params: { pde: "burgers", scheme: "muscl_tvd", limiter: "superbee", cfl: 0.65 }
    },
    {
      id: "sod-shock-tube",
      label: "1D Euler Sod Shock Tube",
      description: "Resolves rarefaction fan, contact discontinuity & shock wave.",
      params: { pde: "sod", scheme: "muscl_tvd", limiter: "vanleer", cfl: 0.6 }
    },
    {
      id: "cfl-violation",
      label: "CFL > 1 Domain-of-Dependence Break",
      description: "Wave travels >1 cell per step, violating explicit stability.",
      params: { pde: "linear", scheme: "upwind", limiter: "minmod", cfl: 1.15 }
    }
  ],
  steps: [
    {
      id: "upwinding-cfl",
      title: "Why Central Differencing Fails & Upwinding",
      body:
        "Starting with linear wave advection, let's see why symmetric stencils explode on sharp fronts. Because waves move strictly downstream, central differences listen ahead of the wave and fill the curve with wild red ripples around the dashed exact shape. Switch to 1st Upwind, which samples upstream cells, to stabilize the wave whenever CFL ≤ 1.",
      tryPrompt:
        "Switch **Discretization Scheme** from `Central` to **1st Upwind** to stop dispersion blowup, then test `CFL > 1.0`.",
      presetPatch: { pde: "linear", scheme: "central", limiter: "vanleer", cfl: 0.65 },
      visibleControls: ["scheme", "cfl"],
      visibleLayers: ["wave"],
      focusHandles: ["waveProbe"],
      hudIndices: [0, 1, 2, 3],
      usesClock: true,
      autoPlay: true,
      camera: { scale: 1.10, nx: 0.50, ny: 0.48 },
      goal: {
        prompt:
          "Switch Discretization Scheme to **1st Upwind** with `CFL ≤ 1.0` to halt central dispersion blowup.",
        check: (sim, params) =>
          params.scheme === "upwind" &&
          Number(params.cfl ?? 0.65) <= 1.0 &&
          computeTotalVariation(sim.uLinear) <= sim.uLinearInitTv + 0.05,
        progressText: (sim, params) => {
          const tv = computeTotalVariation(sim.uLinear);
          return `Scheme: ${params.scheme} · TV(u)=${tv.toFixed(2)} (init ${sim.uLinearInitTv.toFixed(2)})`;
        }
      },
      whyExplanation:
        "Advection waves carry information strictly downstream, so symmetric central differencing listens to downstream cells that have not felt the wave yet and explodes. Upwinding looks into the oncoming flow, stopping instability whenever the Courant number stays at or below one. Respecting this directional domain of dependence is the foundation of stable explicit CFD time-stepping.",
      takeaway:
        "Explicit central advection destabilizes unconditionally, whereas 1st-order upwinding respects characteristic direction for CFL ≤ 1.",
      formalization: {
        label: "Formalize the Math",
        formula:
          "u_t + a\\,u_x = 0, \\qquad F_{i+1/2}^{\\text{upw}} = a\\,u_i\\;(a \\ge 0), \\qquad \\text{CFL} = \\frac{a\\,\\Delta t}{\\Delta x} \\le 1",
        note:
          "Upwinding honors the characteristic domain of dependence at the cost of first-order numerical diffusion [@leveque2002].",
        citations: ["leveque2002"]
      }
    },
    {
      id: "burgers-rankine-hugoniot",
      title: "Conservative Fluxes & Rankine-Hugoniot Speed",
      body:
        "Next, test nonlinear Burgers flow, where fast crests overtake slow air to steepen into a shock. Across that jump, non-conservative differencing loses face-flux cancellation so its red shock lags behind truth. Watch the blue conservative curve lock onto the dashed Rankine-Hugoniot shock line and answer the check.",
      tryPrompt:
        "Watch the blue **Conservative** shock track the dashed **Exact RH** line while red **Non-Cons** lags behind, then answer the check.",
      presetPatch: { pde: "burgers", scheme: "upwind", limiter: "vanleer", cfl: 0.65 },
      visibleControls: ["scheme", "cfl"],
      visibleLayers: ["wave"],
      focusHandles: ["waveProbe"],
      hudIndices: [0, 1, 2, 3],
      usesClock: true,
      autoPlay: true,
      camera: { scale: 1.10, nx: 0.52, ny: 0.48 },
      microCheck: {
        question:
          "Why does non-conservative Burgers ($u_t + u u_x = 0$) propagate shocks slower than conservative FVM?",
        options: [
          "Across a discontinuity, non-conservative differences fail to telescope cell fluxes to $s = \\frac{1}{2}(u_L + u_R)$",
          "Non-conservative schemes violate the ideal gas equation of state",
          "Conservative FVM sets the shock speed to zero"
        ],
        correctIndex: 0,
        hint: "Compare the dashed Exact RH line against the blue conservative and red non-conservative curves on the canvas.",
        explanation:
          "By the Lax-Wendroff theorem, only consistent conservative schemes telescope interior fluxes across jumps to converge to the Rankine-Hugoniot shock speed $s = \\frac{1}{2}(u_L + u_R)$."
      },
      whyExplanation:
        "Across a steep Burgers shock, smooth derivative rules fail so non-conservative finite differences lose flux cancellation and travel too slowly. Conservative finite-volume cells balance incoming and outgoing face fluxes identically, locking onto the exact Rankine-Hugoniot shock speed. That is why compressible CFD solvers always discretize momentum and energy in conservative flux-divergence form.",
      takeaway:
        "Only conservative finite-volume flux telescoping locks onto the exact Rankine-Hugoniot shock speed across discontinuities.",
      formalization: {
        label: "Formalize the Math",
        formula:
          "s\\,(u_R - u_L) = f(u_R) - f(u_L) \\implies s_{\\text{Burgers}} = \\frac{\\frac{1}{2}u_R^2 - \\frac{1}{2}u_L^2}{u_R - u_L} = \\frac{u_L + u_R}{2}",
        note:
          "Conservative telescoping guarantees convergence to weak solutions satisfying jump conditions [@leveque2002; @ferziger2020].",
        citations: ["leveque2002", "ferziger2020"]
      }
    },
    {
      id: "godunov-limiters",
      title: "Godunov's Theorem & Sweby TVD Limiters",
      body:
        "Upwinding prevents blowup yet smears steps, and Godunov's theorem proves no linear high-order scheme avoids ringing at jumps. Nonlinear MUSCL-TVD limiters dodge that limit by blending high-order slopes on smooth waves with flat slopes at corners inside Sweby's green zone. Pick van Leer or Superbee and drag Slope r to keep Total Variation flat.",
      tryPrompt:
        "Switch **TVD Flux Limiter** from `Minmod` to **van Leer** or **Superbee**, and drag the **Slope r** cursor across Sweby's green zone.",
      presetPatch: { pde: "linear", scheme: "muscl_tvd", limiter: "minmod", cfl: 0.7 },
      visibleControls: ["limiter", "scheme"],
      visibleLayers: ["wave", "sweby"],
      focusHandles: ["swebyCursor", "waveProbe"],
      hudIndices: [0, 1, 2, 3],
      usesClock: true,
      autoPlay: true,
      camera: { scale: 1.0, nx: 0.50, ny: 0.50 },
      goal: {
        prompt:
          "Switch **TVD Flux Limiter** to **van Leer** or **Superbee** to sharpen the square step without Gibbs ringing.",
        check: (_sim, params) =>
          params.scheme === "muscl_tvd" &&
          (params.limiter === "vanleer" || params.limiter === "superbee"),
        progressText: (sim, params) => {
          const lim = String(params.limiter ?? "minmod") as FluxLimiter;
          const phi = evaluateFluxLimiter(sim.swebyR, lim);
          return `Limiter: ${lim} · φ(${sim.swebyR.toFixed(2)}) = ${phi.toFixed(2)}`;
        }
      },
      whyExplanation:
        "Godunov's theorem proves no linear scheme can achieve second-order accuracy without creating spurious ripples at sharp jumps. Nonlinear MUSCL-TVD limiters bypass this barrier by dropping smoothly to upwind slopes at sharp corners while keeping second-order slopes across smooth hills. This adaptive slope limiting keeps Total Variation bounded while preserving crisp wave fronts.",
      takeaway:
        "Nonlinear TVD flux limiters drop to 1st-order upwind at extrema while keeping 2nd-order sharpness inside Sweby's admissible zone.",
      formalization: {
        label: "Formalize the Math",
        formula:
          "TV(u^n) = \\sum_{i}|u_{i+1}^n - u_i^n|, \\qquad TV(u^{n+1}) \\le TV(u^n) \\iff 0 \\le \\phi(r) \\le \\min(2r, 2)",
        note:
          "`minmod`, `van Leer`, and `superbee` trace the lower, middle, and upper bounds of Sweby's 2nd-order TVD region [@leveque2002].",
        citations: ["leveque2002"]
      }
    },
    {
      id: "sod-euler-waves",
      title: "1D Euler Sod Shock Tube (3-Wave Riemann Fan)",
      body:
        "Finally, let's apply our MUSCL-TVD solver to the full Euler gas equations in a Sod shock tube. Bursting a pressure diaphragm spawns three waves: a smooth left rarefaction fan, a contact jump in blue density at flat orange pressure, and a sharp right shock. Drag the Wave Probe past x ≥ 0.68 to sample all three waves against the dashed exact Riemann solution.",
      tryPrompt:
        "Drag the **Wave Probe** into the right-moving shock region (`x ≥ 0.68`) or sweep `CFL` to inspect exact Riemann density, pressure, and velocity parity.",
      presetPatch: { pde: "sod", scheme: "muscl_tvd", limiter: "vanleer", cfl: 0.6 },
      visibleControls: ["cfl", "limiter", "scheme"],
      visibleLayers: ["wave", "sweby"],
      focusHandles: ["waveProbe"],
      hudIndices: [0, 1, 2, 3],
      usesClock: true,
      autoPlay: true,
      camera: { scale: 1.0, nx: 0.50, ny: 0.50 },
      goal: {
        prompt:
          "Drag the **Wave Probe** across the contact and shock front (`x ≥ 0.68`) or vary `CFL` by ≥ 0.15 to probe all 3 Riemann waves.",
        check: (sim, params) =>
          sim.probeX >= 0.68 || Math.abs(Number(params.cfl ?? 0.6) - 0.6) >= 0.15,
        progressText: (sim, params) =>
          `Probe x = ${sim.probeX.toFixed(2)} (target ≥ 0.68) · CFL = ${Number(params.cfl ?? 0.6).toFixed(2)}`
      },
      whyExplanation:
        "Popping a high-pressure diaphragm inside a compressible gas tube launches three distinct waves at once: a smooth left-moving expansion fan, a middle contact discontinuity where density jumps at constant pressure, and a sharp right-moving shock. Solving conservative Euler equations with TVD reconstruction resolves all three waves cleanly while conserving total mass and energy to machine precision.",
      takeaway:
        "Conservative MUSCL-TVD Euler solvers resolve rarefaction fans, contact discontinuities, and shocks while conserving total mass and energy.",
      formalization: {
        label: "Formalize the Math",
        formula:
          "\\mathbf{U}_t + \\mathbf{F}(\\mathbf{U})_x = 0, \\qquad \\mathbf{U} = \\begin{bmatrix}\\rho\\\\\\rho u\\\\E\\end{bmatrix}, \\qquad p = (\\gamma - 1)\\!\\left(E - \\tfrac{1}{2}\\rho u^2\\right)",
        note:
          "MUSCL-Hancock reconstruction on primitive $(\\rho, u, p)$ with Rusanov Riemann fluxes captures the 3-wave Sod fan cleanly [@anderson2010; @leveque2002].",
        citations: ["anderson2010", "leveque2002"]
      }
    }
  ],
  diveDeeper: [
    {
      id: "godunov-tvd-theorem",
      title: "Total Variation Diminishing (TVD) & Sweby Region",
      category: "theory",
      formula:
        "TV(u^n) = \\sum_{i}|u_{i+1}^n - u_i^n|, \\qquad TV(u^{n+1}) \\le TV(u^n) \\iff 0 \\le \\phi(r) \\le \\min(2r, 2)",
      markdown:
        "Harten's theorem proves that keeping Total Variation non-increasing prevents new spurious extrema (oscillations) from forming [@leveque2002]. Second-order TVD limiters such as `minmod` ($\\max(0,\\min(1,r))$), `van Leer` ($\\frac{2r}{1+r}$), and `superbee` trace the lower, smooth middle, and upper envelope of Sweby's admissible region.",
      citations: ["leveque2002"]
    },
    {
      id: "rankine-hugoniot-conservation",
      title: "Weak Solutions & the Lax-Wendroff Theorem",
      category: "theory",
      formula:
        "s\\,(u_R - u_L) = f(u_R) - f(u_L) \\implies s_{\\text{Burgers}} = \\frac{\\frac{1}{2}u_R^2 - \\frac{1}{2}u_L^2}{u_R - u_L} = \\frac{u_L + u_R}{2}",
      markdown:
        "The Lax-Wendroff theorem guarantees that if a **consistent, conservative** scheme converges, it converges to a weak solution obeying the Rankine-Hugoniot jump condition [@leveque2002]. Non-conservative finite differences converge to the wrong shock speed, which is one reason modern CFD and Neural Operators emphasize discrete flux conservation [@ferziger2020].",
      citations: ["leveque2002", "ferziger2020"]
    },
    {
      id: "euler-rusanov-riemann",
      title: "MUSCL-Hancock Rusanov Solver for Compressible Euler",
      category: "architecture",
      formula:
        "\\mathbf{F}_{i+1/2} = \\frac{1}{2}\\left(\\mathbf{F}(\\mathbf{U}_L) + \\mathbf{F}(\\mathbf{U}_R)\\right) - \\frac{1}{2}s_{\\max}(\\mathbf{U}_R - \\mathbf{U}_L), \\quad s_{\\max} = \\max(|u_L|+c_L, |u_R|+c_R)",
      markdown:
        "For the 1D Sod shock tube ($\\gamma = 1.4$), reconstructing primitive variables $(\\rho, u, p)$ with TVD slopes and evolving a half-step predictor before applying the local Lax-Friedrichs (Rusanov) flux preserves positivity while sharply capturing rarefaction fans, contact discontinuities, and shocks [@anderson2010; @leveque2002].",
      citations: ["anderson2010", "leveque2002"]
    }
  ],
  initSim: (params) => createFreshState(params),
  stepSim: (sim, dt, params) => {
    syncSimParams(sim, params);
    sim.accumDt += dt;
    if (sim.accumDt >= 0.03) {
      sim.accumDt = 0;
      advanceHyperbolicSteps(sim, 1);
    }
  },
  resetSim: (sim, params) => {
    const fresh = createFreshState(params);
    Object.assign(sim, fresh);
  },
  getHud: (sim, params) => {
    syncSimParams(sim, params);
    const tvNow = sim.tvHistory[sim.tvHistory.length - 1] ?? 0;

    if (sim.pde === "linear") {
      const tvGrow = tvNow - sim.uLinearInitTv;
      const cellIdx = clamp(Math.floor(sim.probeX * N_CELLS), 0, N_CELLS - 1);
      return [
        {
          label: "Total Var TV(u)",
          value: tvNow.toFixed(3),
          tone: tvGrow > 0.05 ? "red" : "green"
        },
        {
          label: "ΔTV vs Initial",
          value: (tvGrow >= 0 ? "+" : "") + tvGrow.toFixed(3),
          tone: tvGrow > 0.05 ? "red" : "green"
        },
        {
          label: "CFL Number",
          value: sim.cfl.toFixed(2),
          tone: sim.cfl > 1 ? "red" : "blue"
        },
        {
          label: "Probe u(x)",
          value: sim.uLinear[cellIdx].toFixed(3),
          tone: "ink"
        }
      ];
    }

    if (sim.pde === "burgers") {
      const xCons = estimateShockLocation(sim.uBurgersCons, DX, 1.2, 0.2);
      const xNon = estimateShockLocation(sim.uBurgersNonCons, DX, 1.2, 0.2);
      const xExact = 0.2 + 0.7 * sim.simTime;
      const lag = xCons - xNon;
      return [
        {
          label: "Exact RH x_s",
          value: xExact.toFixed(3),
          tone: "ink"
        },
        {
          label: "Cons. Shock x",
          value: xCons.toFixed(3),
          tone: Math.abs(xCons - xExact) < 0.03 ? "green" : "amber"
        },
        {
          label: "Non-Cons Lag",
          value: `${lag.toFixed(3)}`,
          tone: lag > 0.02 ? "red" : "blue"
        },
        {
          label: "RH Speed s",
          value: "0.700",
          tone: "purple"
        }
      ];
    }

    const sodInt = computeEulerIntegrals(sim.sod, DX);
    const massErr = Math.abs(sodInt.totalMass - sim.sodInitMass);
    const eErr = Math.abs(sodInt.totalEnergy - sim.sodInitEnergy);
    const cellIdx = clamp(Math.floor(sim.probeX * N_CELLS), 0, N_CELLS - 1);
    const r = sim.sod.rho[cellIdx];
    const u = sim.sod.mom[cellIdx] / Math.max(1e-5, r);
    const p = 0.4 * (sim.sod.energy[cellIdx] - 0.5 * r * u * u);

    return [
      {
        label: "Probe ρ / p",
        value: `${r.toFixed(2)} / ${p.toFixed(2)}`,
        tone: "blue"
      },
      {
        label: "Probe u",
        value: u.toFixed(3),
        tone: "purple"
      },
      {
        label: "Mass Drift",
        value: massErr.toExponential(1),
        tone: massErr < 1e-10 ? "green" : "amber"
      },
      {
        label: "Energy Drift",
        value: eErr.toExponential(1),
        tone: eErr < 1e-10 ? "green" : "amber"
      }
    ];
  },
  getHandles: (safe, state) => {
    const outer = insetSafe(safe, 16);
    const showSweby = hasLayer(state, "sweby");
    state.sim.showSweby = showSweby;
    const topH = showSweby ? Math.floor((outer.h - 12) * 0.65) : outer.h;
    const botY = outer.y + topH + 12;
    const botH = outer.h - topH - 12;

    const topInnerX = outer.x + 12;
    const topInnerY = outer.y + 36;
    const topInnerW = Math.max(60, outer.w - 24);
    const topInnerH = Math.max(60, topH - 48);

    const botInnerX = outer.x + 12;
    const botInnerY = botY + 36;
    const botInnerW = Math.max(60, outer.w - 24);
    const botInnerH = Math.max(60, botH - 48);

    const handles: DragHandle[] = [
      {
        id: "waveProbe",
        x: topInnerX + state.sim.probeX * topInnerW,
        y: topInnerY + topInnerH * 0.28,
        radius: 8,
        label: "Wave Probe"
      }
    ];
    if (showSweby) {
      const sl = computeSwebyLayout(botInnerX, botInnerY, botInnerW, botInnerH);
      const sx = sl.swebyX + 8 + (state.sim.swebyR / 3.0) * Math.max(20, sl.swebyW - 16);
      handles.push({
        id: "swebyCursor",
        x: sx,
        y: sl.swebyY + sl.swebyH * 0.55,
        radius: 8,
        label: "Slope r"
      });
    }
    return handles.filter((h) => isHandleFocused(state, h.id));
  },
  onDrag: (handleId, ctx, sim) => {
    const outer = insetSafe(ctx.safe, 16);
    const topInnerX = outer.x + 12;
    const topInnerW = Math.max(60, outer.w - 24);

    if (handleId === "waveProbe") {
      sim.probeX = clamp((ctx.x - topInnerX) / topInnerW, 0.04, 0.96);
      return;
    }
    if (handleId === "swebyCursor") {
      const topH = sim.showSweby ? Math.floor((outer.h - 12) * 0.65) : outer.h;
      const botY = outer.y + topH + 12;
      const botH = outer.h - topH - 12;
      const sl = computeSwebyLayout(outer.x + 12, botY + 36, Math.max(60, outer.w - 24), Math.max(60, botH - 48));
      sim.swebyR = clamp(((ctx.x - (sl.swebyX + 8)) / Math.max(20, sl.swebyW - 16)) * 3.0, 0, 3.0);
    }
  },
  draw: (ctx, safe, state) => {
    syncSimParams(state.sim, state.params);
    const outer = insetSafe(safe, 16);
    const sim = state.sim;
    const showSweby = hasLayer(state, "sweby");
    sim.showSweby = showSweby;
    const topH = showSweby ? Math.floor((outer.h - 12) * 0.65) : outer.h;
    const botY = outer.y + topH + 12;
    const botH = outer.h - topH - 12;
    const handles = lab17UpwindingFluxLimiters.getHandles!(safe, state);

    const pdeLabel =
      sim.pde === "linear"
        ? "Linear Advection u_t + a u_x = 0"
        : sim.pde === "burgers"
        ? "Inviscid Burgers: Conservative vs Non-Conservative"
        : "1D Euler Sod Shock Tube (ρ, u, p; γ = 1.4)";

    const topInner = drawPanelFrame(
      ctx,
      outer.x,
      outer.y,
      outer.w,
      topH,
      `120-Cell 1D FVM: ${pdeLabel}`,
      `t=${sim.simTime.toFixed(3)} · CFL=${sim.cfl.toFixed(2)} · ${sim.scheme}`,
      sim.cfl > 1 ? PALETTE.red : PALETTE.blue
    );

    ctx.save();
    ctx.beginPath();
    ctx.rect(topInner.x, topInner.y, topInner.w, topInner.h);
    ctx.clip();

    const padX = 16;
    const padY = 20;
    const plotX = topInner.x + padX;
    const plotW = Math.max(40, topInner.w - padX * 2);
    const plotY = topInner.y + padY;
    const plotH = Math.max(40, topInner.h - padY * 2);

    const xPx = (xNorm: number) => plotX + xNorm * plotW;
    const yPx = (val: number, lo: number, hi: number) =>
      plotY + plotH - ((clamp(val, lo - 0.2, hi + 0.3) - lo) / (hi - lo)) * plotH;

    // Baseline axes
    ctx.strokeStyle = PALETTE.line;
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(plotX, plotY + plotH);
    ctx.lineTo(plotX + plotW, plotY + plotH);
    ctx.stroke();

    if (sim.pde === "linear") {
      // Exact periodic advection shift
      ctx.beginPath();
      for (let i = 0; i < N_CELLS; i++) {
        const x = (i + 0.5) * DX;
        const x0 = (((x - 1.0 * sim.simTime) % 1) + 1) % 1;
        const step = x0 >= 0.12 && x0 <= 0.34 ? 1.0 : 0.0;
        const gauss = 0.85 * Math.exp(-Math.pow((x0 - 0.65) / 0.07, 2));
        const px = xPx(x);
        const py = yPx(step + gauss, -0.25, 1.35);
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }
      ctx.strokeStyle = PALETTE.mute;
      ctx.lineWidth = 1.6;
      ctx.setLineDash([5, 4]);
      ctx.stroke();
      ctx.setLineDash([]);

      // Numerical FVM curve
      ctx.beginPath();
      for (let i = 0; i < N_CELLS; i++) {
        const px = xPx((i + 0.5) * DX);
        const py = yPx(sim.uLinear[i], -0.25, 1.35);
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }
      ctx.strokeStyle = sim.cfl > 1 || sim.scheme === "central" ? PALETTE.red : PALETTE.blue;
      ctx.lineWidth = 2.4;
      ctx.stroke();

      drawBadge(
        ctx,
        sim.cfl > 1
          ? "CFL > 1 Instability!"
          : sim.scheme === "central"
          ? "Central Blowup (No Upwind)"
          : `Dashed: Exact · Solid: ${sim.scheme}`,
        topInner.x + 115,
        topInner.y + 14,
        sim.cfl > 1 || sim.scheme === "central" ? PALETTE.red : PALETTE.blue
      );
    } else if (sim.pde === "burgers") {
      const xExact = clamp(0.2 + 0.7 * sim.simTime, 0, 1);
      // Exact RH shock front vertical line
      ctx.save();
      ctx.strokeStyle = PALETTE.ink;
      ctx.lineWidth = 1.5;
      ctx.setLineDash([4, 4]);
      ctx.beginPath();
      ctx.moveTo(xPx(xExact), plotY);
      ctx.lineTo(xPx(xExact), plotY + plotH);
      ctx.stroke();
      ctx.restore();

      // Non-conservative Burgers (Red, lags behind!)
      ctx.beginPath();
      for (let i = 0; i < N_CELLS; i++) {
        const px = xPx((i + 0.5) * DX);
        const py = yPx(sim.uBurgersNonCons[i], 0, 1.45);
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }
      ctx.strokeStyle = PALETTE.red;
      ctx.lineWidth = 2.1;
      ctx.stroke();

      // Conservative Burgers (Blue, hits exact RH speed!)
      ctx.beginPath();
      for (let i = 0; i < N_CELLS; i++) {
        const px = xPx((i + 0.5) * DX);
        const py = yPx(sim.uBurgersCons[i], 0, 1.45);
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }
      ctx.strokeStyle = PALETTE.blue;
      ctx.lineWidth = 2.6;
      ctx.stroke();

      drawPillLabel(
        ctx,
        `Blue: Conservative (RH s=0.70) · Red: Non-Cons (lags)`,
        topInner.cx,
        topInner.y + 14,
        { color: PALETTE.ink, border: PALETTE.line }
      );
    } else {
      // 1D Euler Sod Shock Tube: draw exact + numerical rho, p, u
      const xCenters = Array.from({ length: N_CELLS }, (_, i) => (i + 0.5) * DX);
      const exact = solveSodExact(xCenters, sim.simTime, 1.4, 0.5);

      // Exact density dashed
      ctx.beginPath();
      for (let i = 0; i < N_CELLS; i++) {
        const px = xPx(xCenters[i]);
        const py = yPx(exact.rho[i], 0, 1.15);
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }
      ctx.strokeStyle = PALETTE.mute;
      ctx.lineWidth = 1.6;
      ctx.setLineDash([5, 3]);
      ctx.stroke();
      ctx.setLineDash([]);

      // Numerical density (Blue)
      ctx.beginPath();
      for (let i = 0; i < N_CELLS; i++) {
        const px = xPx(xCenters[i]);
        const py = yPx(sim.sod.rho[i], 0, 1.15);
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }
      ctx.strokeStyle = PALETTE.blue;
      ctx.lineWidth = 2.5;
      ctx.stroke();

      // Numerical pressure (Orange)
      ctx.beginPath();
      for (let i = 0; i < N_CELLS; i++) {
        const r = Math.max(1e-4, sim.sod.rho[i]);
        const u = sim.sod.mom[i] / r;
        const p = 0.4 * (sim.sod.energy[i] - 0.5 * r * u * u);
        const px = xPx(xCenters[i]);
        const py = yPx(p, 0, 1.15);
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }
      ctx.strokeStyle = PALETTE.orange;
      ctx.lineWidth = 2.0;
      ctx.stroke();

      // Numerical velocity (Purple)
      ctx.beginPath();
      for (let i = 0; i < N_CELLS; i++) {
        const r = Math.max(1e-4, sim.sod.rho[i]);
        const u = sim.sod.mom[i] / r;
        const px = xPx(xCenters[i]);
        const py = yPx(u, 0, 1.15);
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }
      ctx.strokeStyle = PALETTE.purple;
      ctx.lineWidth = 1.9;
      ctx.stroke();

      drawPillLabel(
        ctx,
        "Blue: ρ · Orange: p · Purple: u · Dashed: Exact Riemann",
        topInner.cx,
        topInner.y + 14,
        { color: PALETTE.ink, border: PALETTE.line }
      );
    }

    // Vertical probe line at probeX
    const probeHandle = handles.find((h) => h.id === "waveProbe") ?? handles[0];
    if (probeHandle) {
      drawDashedLeader(ctx, probeHandle.x, plotY, probeHandle.x, plotY + plotH, PALETTE.purple);
    }
    ctx.restore();

    // Bottom Pane: Left = Sweby TVD Diagram, Right = Total Variation TV(u) History
    if (showSweby) {
      const botInner = drawPanelFrame(
        ctx,
        outer.x,
        botY,
        outer.w,
        botH,
        "Sweby TVD Region φ(r) & Live Total Variation TV(u)",
        `Limiter: ${sim.limiter} · TV=${(sim.tvHistory[sim.tvHistory.length - 1] ?? 0).toFixed(2)}`,
        PALETTE.purple
      );

      ctx.save();
      ctx.beginPath();
      ctx.rect(botInner.x, botInner.y, botInner.w, botInner.h);
      ctx.clip();

      const sl = computeSwebyLayout(botInner.x, botInner.y, botInner.w, botInner.h);
      const sx = (r: number) => sl.swebyX + 8 + (r / 3.0) * Math.max(20, sl.swebyW - 16);
      const sy = (phi: number) => sl.swebyY + sl.swebyH - 10 - (phi / 2.2) * Math.max(20, sl.swebyH - 22);

      ctx.fillStyle = "rgba(27, 175, 122, 0.14)";
      ctx.beginPath();
      [
        [0, 0],
        [0.5, 1],
        [1, 1],
        [2, 2],
        [3, 2],
        [3, 1],
        [1, 1],
        [0, 0]
      ].forEach(([r, p], idx) => {
        if (idx === 0) ctx.moveTo(sx(r), sy(p));
        else ctx.lineTo(sx(r), sy(p));
      });
      ctx.fill();

      ctx.beginPath();
      for (let i = 0; i <= 40; i++) {
        const r = (i / 40) * 3.0;
        const phi = evaluateFluxLimiter(r, sim.limiter);
        if (i === 0) ctx.moveTo(sx(r), sy(phi));
        else ctx.lineTo(sx(r), sy(phi));
      }
      ctx.strokeStyle = PALETTE.purple;
      ctx.lineWidth = 2.2;
      ctx.stroke();

      // Right (or stacked bottom): TV(u) Sparkline
      const maxTv = Math.max(2.5, ...sim.tvHistory);
      ctx.strokeStyle = PALETTE.line;
      ctx.lineWidth = 1;
      ctx.strokeRect(sl.tvX, sl.tvY, sl.tvW, sl.tvH);

      ctx.beginPath();
      sim.tvHistory.forEach((tv, idx) => {
        const px = sl.tvX + 6 + (idx / Math.max(1, sim.tvHistory.length - 1)) * Math.max(10, sl.tvW - 12);
        const py =
          sl.tvY +
          sl.tvH -
          8 -
          (clamp(tv, 0, maxTv) / maxTv) * Math.max(12, sl.tvH - 18);
        if (idx === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      });
      ctx.strokeStyle =
        (sim.tvHistory[sim.tvHistory.length - 1] ?? 0) > sim.uLinearInitTv + 0.1
          ? PALETTE.red
          : PALETTE.green;
      ctx.lineWidth = 2.2;
      ctx.stroke();

      drawPillLabel(ctx, "TV(u) History", sl.tvX + sl.tvW * 0.5, sl.tvY + 12, {
        color: PALETTE.sub,
        border: PALETTE.line,
        bounds: { x: sl.tvX + 2, w: Math.max(60, sl.tvW - 4) }
      });
      ctx.restore();
    }

    for (const h of handles) {
      drawDragHandle(ctx, h, {
        hovered: state.hoveredHandle === h.id,
        active: state.activeHandle === h.id,
        accent: PALETTE.purple,
        labelOffsetY: h.y < (h.id === "waveProbe" ? topInner.y : botY + 36) + 32 ? 22 : -22
      });
    }
  },
  Inspector: Lab17Inspector
};
