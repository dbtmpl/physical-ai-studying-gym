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
  humanizeCanvasLabel,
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

function schemeDisplayLabel(scheme: HyperbolicScheme): string {
  switch (scheme) {
    case "central":
      return "Central";
    case "upwind":
      return "1st Upwind";
    case "lax_wendroff":
      return "Lax-Wendroff";
    case "muscl_tvd":
      return "MUSCL-TVD";
  }
}

function limiterDisplayLabel(limiter: FluxLimiter): string {
  switch (limiter) {
    case "minmod":
      return "Minmod";
    case "vanleer":
      return "van Leer";
    case "superbee":
      return "Superbee";
  }
}

function computePanelInnerRect(x: number, y: number, w: number, h: number) {
  const isCompactH = h < 148;
  const isNarrowW = w < 460;
  const pad = isCompactH || isNarrowW ? (isCompactH ? 8 : 10) : 12;
  const headerH = isCompactH ? 22 : isNarrowW ? 30 : 34;
  return {
    x: x + pad,
    y: y + headerH,
    w: Math.max(20, w - pad * 2),
    h: Math.max(20, h - headerH - pad)
  };
}

function computeSwebyLayout(botX: number, botY: number, botW: number, botH: number) {
  // Keep side-by-side on short mobile panels so neither Sweby nor TV history crushes vertically.
  const stacked = botW < 260 || (botW < 420 && botH >= 136);
  if (stacked) {
    const swebyH = Math.max(44, Math.floor((botH - 10) * 0.56));
    const tvY = botY + swebyH + 8;
    const tvH = Math.max(34, botH - swebyH - 8);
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
  const gap = botW < 420 ? 10 : 16;
  const leftW = Math.floor((botW - gap) * 0.52);
  return {
    stacked,
    swebyX: botX,
    swebyY: botY,
    swebyW: leftW,
    swebyH: botH,
    tvX: botX + leftW + gap,
    tvY: botY,
    tvW: Math.max(40, botW - leftW - gap),
    tvH: Math.max(36, botH)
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
  uBurgersInitTv: number;
  sod: Euler1DState;
  sodInitTv: number;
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
  const uBurgersInitTv = computeTotalVariation(uBurgersCons);
  const sod = initSodTube(N_CELLS, 1.4);
  const sodInitTv = computeTotalVariation(sod.rho);
  const sodInt = computeEulerIntegrals(sod, DX);
  const initTv = pde === "linear" ? uLinearInitTv : pde === "burgers" ? uBurgersInitTv : sodInitTv;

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
    uBurgersInitTv,
    sod,
    sodInitTv,
    sodInitMass: sodInt.totalMass,
    sodInitEnergy: sodInt.totalEnergy,
    tvHistory: [initTv],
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
      id: "intro-0-overview",
      kicker: "Big Picture",
      title: "Overview: Shocks & Limiters",
      body: "Imagine carrying a crisp puff of smoke or a supersonic pressure front down a wind tunnel without losing its sharp shape. In this lab, you will explore why moving a sharp jump across a computer grid forces a classic tradeoff between wild fake ripples and blurry smearing, and how modern nonlinear limiters capture real shock tubes cleanly. You will compare first-order, central, and TVD schemes side by side.",
      callout: "120-cell 1D Finite-Volume solver for linear advection, conservative vs non-conservative Burgers shocks, and the Euler Sod shock tube.",
      camera: { scale: 1.01 }
    },
    {
      id: "intro-1-dilemma",
      kicker: "Shock-Capturing Numerics",
      title: "The Moving-Front Dilemma: Ringing vs. Blurry Soup",
      body: "In 1D, pure transport at constant rightward speed $a > 0$ obeys the **linear advection** equation $u_t + a\\,u_x = 0$, with exact solution $u(x, t) = u_0(x - a t)$. Quick gut check: at $t = 0$ you get the starting shape $u_0(x)$, and after time $t$ the entire profile shifts rightward by distance $a t$ unchanged.\n\nOn screen right now, `120` 1D Finite-Volume cells carry **two test shapes** rightward against the dashed exact profile: a flat-topped **square step** ($x \\in [0.12, 0.34]$) testing sharp jumps, and a **smooth Gaussian bump** (near $x = 0.65$) testing peak accuracy. Watch the blue **1st Upwind** curve stay completely ripple-free while slowly rounding every sharp corner via artificial diffusion. Next, we try a symmetric stencil to see if it stays sharper.",
      callout: "1st Upwind suppresses fake ripples completely, yet numerical smearing gently rounds both square corners and the Gaussian peak.",
      presetPatch: { pde: "linear", scheme: "upwind", limiter: "vanleer", cfl: 0.65 },
      visibleLayers: ["wave"],
      focusHandles: [],
      hudIndices: [0, 2],
      autoPlay: true,
      camera: { scale: 1.12, nx: 0.50, ny: 0.48 }
    },
    {
      id: "intro-2-central-gibbs",
      kicker: "Dispersion & Stability",
      title: "Why Symmetric Central Differencing Rings Wildly",
      body: "Slide 1 showed first-order upwinding gently blurring the square step. The most natural naive fix is to average left and right neighbors equally using a symmetric **Central** face flux $F_{i+1/2} = \\frac{1}{2}a(u_i + u_{i+1})$ (or centered-in-time **Lax-Wendroff**) for higher formal accuracy.\n\nLook at the red curve erupting on screen right now. Those wild zigzags are **Gibbs dispersion** oscillations, a **purely numerical artifact**, never real fluid physics. Why does the symmetric stencil explode? It listens to downstream cells that the rightward wave has not even reached yet, giving Fourier amplification $|G(\\theta)|^2 = 1 + \\text{CFL}^2\\sin^2\\theta > 1$ for every positive timestep.\n\nIn compressible aerospace CFD, those fake ripples are fatal. If an overshoot dips static pressure $p$ or density $\\rho$ below zero, the physical sound speed $c = \\sqrt{\\gamma p / \\rho}$ turns imaginary and crashes the solver instantly. Stable advection must therefore honor wave direction. Next, we check how far an explicit wave can step safely in one tick.",
      callout: "Red Gibbs wiggles are purely numerical artifacts, never real physics; stable advection must respect incoming wave direction.",
      presetPatch: { pde: "linear", scheme: "central", limiter: "vanleer", cfl: 0.65 },
      visibleLayers: ["wave"],
      focusHandles: [],
      hudIndices: [0, 2],
      autoPlay: true,
      camera: { scale: 1.06, nx: 0.50, ny: 0.48 }
    },
    {
      id: "intro-3-cfl",
      kicker: "Step-Size Limit",
      title: "Upwinding and the Courant (CFL) Speed Limit",
      body: "Slide 2 showed why symmetric stencils destabilize traveling waves. Because our wave moves strictly left to right ($a > 0$), **1st-order Upwind** listens exclusively upstream: it sets face flux $F_{i+1/2} = a\\,u_i$ from upstream cell $i$.\n\nThat gives a remarkably clean explicit update: $u_i^{n+1} = (1 - \\text{CFL})\\,u_i^n + \\text{CFL}\\,u_{i-1}^n$. Here $\\text{CFL} = a\\,\\Delta t / \\Delta x$ is the dimensionless **Courant number**, counting how many cell widths $\\Delta x$ the wave crosses in one timestep $\\Delta t$.\n\nDo a quick gut check on three values. At $\\text{CFL} = 0.5$, each new cell is a calm 50/50 average of itself and its left neighbor, so it can never overshoot. At $\\text{CFL} = 1$, it copies its left neighbor cleanly with zero smearing. Push $\\text{CFL} > 1$, however, and the physical wave leapfrogs past the one-cell stencil: $(1 - \\text{CFL})$ turns negative and blows up the solver! Next, we ask whether any fixed linear stencil can be both sharp and ripple-free.",
      callout: "Keeping $\\text{CFL} \\le 1$ guarantees convex nonnegative weights so the wave never outruns the one-cell upwind stencil.",
      presetPatch: { pde: "linear", scheme: "upwind", limiter: "minmod", cfl: 0.65 },
      visibleLayers: ["wave"],
      focusHandles: [],
      hudIndices: [0, 2],
      autoPlay: true,
      camera: { scale: 1.06, nx: 0.50, ny: 0.48 }
    },
    {
      id: "intro-4-tvd-godunov",
      kicker: "TVD Theory",
      title: "Total Variation & Godunov's Linear Barrier",
      body: "Slides 1 through 3 exposed a painful tradeoff: flat first-order upwinding smears sharp corners, while centered second-order rules ring violently. To measure ringing cleanly, picture walking along the wave curve and adding up every vertical step up or down. That total vertical distance is **Total Variation**, $\\text{TV}(u) = \\sum_i |u_{i+1} - u_i|$.\n\nLook at the new bottom-right **TV(u) History** sparkline. A flat or falling green trace confirms **Total Variation Diminishing (TVD)** stability ($\\text{TV}(u^{n+1}) \\le \\text{TV}(u^n)$), meaning zero new wiggles can ever form. A rising red trace immediately exposes fake oscillations.\n\nTo stay sharper than flat stair-steps, **MUSCL** (Monotonic Upstream-Centered Schemes for Conservation Laws) tilts each cell into a **2nd-order** linear ramp. Yet **Godunov's theorem** proves a hard mathematical ceiling: NO fixed *linear* scheme above first order can keep Total Variation from growing near jumps. Bypassing Godunov's barrier requires nonlinear slope adaptation, which we inspect next.",
      callout: "Godunov's barrier forces high-resolution shock solvers to adapt slopes nonlinearly so Total Variation never increases.",
      presetPatch: { pde: "linear", scheme: "muscl_tvd", limiter: "minmod", cfl: 0.7 },
      visibleLayers: ["wave", "sweby"],
      focusHandles: [],
      hudIndices: [0, 1],
      autoPlay: true,
      camera: { scale: 1.0, nx: 0.50, ny: 0.50 }
    },
    {
      id: "intro-5-sweby",
      kicker: "Nonlinear Limiters",
      title: "Slope Ratio r & Sweby's Flux-Limiter Zone",
      body: "Slide 4 explained why sharp shock solvers must adapt slopes nonlinearly to dodge Godunov's barrier. At each cell $i$, **MUSCL-TVD** checks how smoothly the wave is bending by computing the **slope ratio** $r_i = (u_i - u_{i-1}) / (u_{i+1} - u_i)$, dividing the backward jump by the forward jump. Quick gut check: on a straight ramp, both jumps match so $r = 1$; right at a peak or valley (an **extremum**), the slope flips sign so $r \\le 0$.\n\nA nonlinear **flux limiter** $\\phi(r)$ then dials the reconstructed face ramp height: $u_{i+1/2}^L = u_i + \\frac{1}{2}\\phi(r_i)(u_{i+1} - u_i)$. Look at the bottom-left **Sweby diagram**. The green polygon marks the exact safe zone ($0 \\le \\phi(r) \\le \\min(2r, 2)$, with $\\phi(r) = 0$ for $r \\le 0$) that guarantees TVD stability while staying second-order on smooth ramps.\n\nInside that zone, cautious **Minmod** hugs the bottom edge, balanced **van Leer** curves through the middle, and compressive **Superbee** rides the top edge for razor-sharp steps. Next, we apply MUSCL-TVD to real nonlinear gas shocks.",
      callout: "At any peak or trough ($r \\le 0$), every TVD limiter sets $\\phi(r) = 0$ (safe 1st Upwind), while smooth slopes retain 2nd-order crispness.",
      presetPatch: { pde: "linear", scheme: "muscl_tvd", limiter: "vanleer", cfl: 0.7 },
      visibleLayers: ["wave", "sweby"],
      focusHandles: [],
      hudIndices: [0, 1],
      autoPlay: true,
      camera: { scale: 1.0, nx: 0.50, ny: 0.50 }
    },
    {
      id: "intro-6-sod",
      kicker: "Riemann Problem",
      title: "Burgers Shocks & the 3-Wave Sod Shock Tube",
      body: "Slides 1 through 5 carried shapes at one fixed speed $a$. Real compressible gas is nonlinear: in **inviscid Burgers** flow $u_t + (\\frac{1}{2}u^2)_x = 0$, faster fluid catches up to slower fluid ahead and steepens into a real shock. Pushing to full gas dynamics, screen right now solves the **1D Euler Sod shock tube** $\\mathbf{U}_t + \\mathbf{F}(\\mathbf{U})_x = 0$ for conserved mass, momentum, and energy $\\mathbf{U} = [\\rho, \\rho u, E]^T$ in air ($\\gamma = 1.4$), bursting a **diaphragm** at $x = 0.5$ between high-pressure left gas and low-pressure right gas.\n\nBursting that membrane spawns three distinct physical waves. Moving left is a smooth **rarefaction fan** (expansion). In the middle sits a **contact discontinuity** where blue density $\\rho$ drops sharply while orange pressure $p$ and purple velocity $u$ stay completely flat. Racing right is a crisp **shock front** where all three jump together.\n\nConservative MUSCL-TVD locks onto the dashed exact Riemann solution while holding Mass and Energy Drift near `10⁻¹⁴`. Next, you take the controls to test central advection stability.",
      callout: "Solid curves (blue density $\\rho$, orange pressure $p$, purple velocity $u$) lock cleanly onto the dashed exact three-wave Riemann solution.",
      manimVideo: {
        src: "manim/lab17_sod_riemann_spacetime_3d.mp4",
        caption: "Extruding gas density across space and time reveals how characteristic rays from a burst diaphragm form a leftward rarefaction ramp, a middle contact step, and a rightward shock cliff."
      },
      presetPatch: { pde: "sod", scheme: "muscl_tvd", limiter: "vanleer", cfl: 0.6 },
      visibleLayers: ["wave", "sweby"],
      focusHandles: [],
      hudIndices: [0, 2, 3],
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
        "Slides 2 and 3 introduced the advection instability on `120` cells solving $u_t + a u_x = 0$ with rightward speed $a > 0$. Right now, symmetric **Central** differencing runs at $\\text{CFL} = 0.65$, exploding into red Gibbs ripples as **Total Variation** $\\text{TV}(u)$ climbs rapidly above its initial value.\n\nSeeing the blowup at $\\text{CFL} = 0.65$, a student claims that shrinking the timestep will stabilize symmetric central advection without changing the spatial stencil. Test that claim, then locate a monotone first-order discretization inside its explicit stability limit that holds Total Variation non-increasing (and optionally test what happens when $\\text{CFL}$ crosses `1`).",
      tryPrompt:
        "Falsify the small-timestep rescue claim for central differencing, then stabilize the wave with a monotone first-order scheme so Total Variation stays non-increasing.",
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
          "Eliminate the central dispersion blowup using a monotone first-order scheme whose Total Variation stays non-increasing.",
        hint: "In forward-time central advection, $|G(\\theta)|^2 = 1 + \\text{CFL}^2\\sin^2\\theta$ stays above `1` for every positive timestep; which first-order stencil reads strictly from the upstream side of $a > 0$, and what explicit $\\text{CFL}$ bound keeps its update weights nonnegative?",
        check: (sim, params) =>
          params.scheme === "upwind" &&
          Number(params.cfl ?? 0.65) <= 1.0 &&
          computeTotalVariation(sim.uLinear) <= sim.uLinearInitTv + 0.05,
        progressText: (sim, params) => {
          const tv = computeTotalVariation(sim.uLinear);
          return `Scheme: ${schemeDisplayLabel(params.scheme as HyperbolicScheme)} · TV(u)=${tv.toFixed(2)} (init ${sim.uLinearInitTv.toFixed(2)})`;
        }
      },
      whyExplanation:
        "You just refuted the small-timestep central claim and restored causal wave propagation. Forward-time central differencing has amplification $|G|^2 = 1 + \\text{CFL}^2\\sin^2\\theta > 1$, so it destabilizes unconditionally for every nonzero timestep. Reading face fluxes strictly from the upstream neighbor produces a convex combination $u_i^{n+1} = (1 - \\text{CFL})u_i^n + \\text{CFL}\\,u_{i-1}^n$ whenever $\\text{CFL} \\le 1$, eliminating all overshoots at the engineering cost of first-order numerical diffusion $\\nu_{\\text{num}} = \\frac{a\\Delta x}{2}(1 - \\text{CFL})$.",
      takeaway:
        "Explicit central advection destabilizes unconditionally, whereas first-order upwinding stays monotone for $\\text{CFL} \\le 1$ at the price of numerical diffusion.",
      formalization: {
        label: "Formalize the Math",
        formula:
          "u_t + a\\,u_x = 0, \\qquad F_{i+1/2}^{\\text{upw}} = a\\,u_i\\;(a \\ge 0), \\qquad \\text{CFL} = \\frac{a\\,\\Delta t}{\\Delta x} \\le 1",
        note:
          "First-order upwinding honors the characteristic domain of dependence at the price of numerical diffusion proportional to $\\Delta x (1 - \\text{CFL})$.",
        citations: ["leveque2002"]
      }
    },
    {
      id: "burgers-rankine-hugoniot",
      title: "Conservative Fluxes & Rankine-Hugoniot Speed",
      bridgePages: [
        {
          id: "bridge-linear-to-burgers",
          kicker: "Concept Bridge",
          title: "From Constant Speed a to Nonlinear Burgers Shocks",
          body: "Step 1 advected every part of the wave at one constant speed $a$, so fronts never steepened on their own. Now we switch to **inviscid Burgers** flow, $u_t + (\\frac{1}{2}u^2)_x = 0$, the simplest nonlinear conservation law where local wave speed equals wave height $u$ itself. Faster fluid on the left overtakes slower fluid on the right and steepens into a physical shock.\n\nNotice the curves on screen: **blue** solves the conservative Finite-Volume flux $f(u) = \\frac{1}{2}u^2$, **dashed black** marks the exact physical **Rankine-Hugoniot** shock position traveling at $s = (u_L + u_R)/2 = 0.70$, and **red** uses a **non-conservative** finite difference ($u\\,u_x$) that visibly lags behind. Next, you will diagnose why the two algebraically equivalent forms diverge.",
          callout: "Dashed black marks the exact Rankine-Hugoniot front at $s = (u_L + u_R)/2 = 0.70$, while red non-conservative differencing falls behind.",
          presetPatch: { pde: "burgers", scheme: "upwind", limiter: "vanleer", cfl: 0.65 },
          visibleLayers: ["wave"],
          focusHandles: [],
          hudIndices: [0, 1, 3],
          autoPlay: true,
          camera: { scale: 1.10, nx: 0.52, ny: 0.48 }
        }
      ],
      body:
        "On screen right now, an inviscid Burgers shock separates left state $u_L = 1.2$ from right state $u_R = 0.2$: the blue **Conservative** curve tracks the dashed black exact Rankine-Hugoniot line ($s = 0.70$), while the red **Non-Conservative** $u\\,u_x$ curve steadily trails behind.\n\nRecalling from calculus that $(\\frac{1}{2}u^2)_x = u\\,u_x$, a colleague argues that the red shock lag is merely a coarse-grid truncation error that switching schemes or refining the mesh would fix. Compare both fronts with the **Wave Probe** across discretization schemes to test whether the lag is a resolution issue or a deeper structural break, then answer the check.",
      tryPrompt:
        "Probe both the blue Conservative and lagging red Non-Conservative fronts across schemes to test the coarse-grid hypothesis, then answer the check.",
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
          "A student replaces conservative flux differences $(\\frac{1}{2}u^2)_x$ with the smooth chain-rule form $u\\,u_x$ in a 1D Burgers solver. Even as grid spacing $\\Delta x \\to 0$, the simulated shock moves strictly slower than exact speed $s = \\frac{1}{2}(u_L + u_R) = 0.70$. Why?",
        options: [
          "Across a discontinuous jump, chain-rule equivalence breaks and non-conservative differences fail to telescope interior face fluxes, converging to a wrong weak-solution shock speed.",
          "Writing $u\\,u_x$ adds symmetric artificial viscosity that blurs the shock width without altering its true asymptotic speed once refined.",
          "Non-conservative $u\\,u_x$ lags only under first-order upwinding and recovers $s = 0.70$ as soon as you switch to second-order MUSCL reconstruction.",
          "Physical Burgers shocks travel at the faster upstream speed $u_L = 1.2$, so the conservative scheme is actually underestimating speed."
        ],
        correctIndex: 0,
        hint: "What discrete flux-cancellation property does the Lax-Wendroff theorem require for a convergent scheme to satisfy the Rankine-Hugoniot jump condition $s = [f(u_R)-f(u_L)]/(u_R-u_L)$?",
        explanation:
          "The product rule $(\\frac{1}{2}u^2)_x = u\\,u_x$ holds only where $u$ is differentiable. Across a shock jump, the Lax-Wendroff theorem proves that only consistent **conservative** flux-telescoping schemes converge to weak solutions obeying the exact Rankine-Hugoniot speed $s = [f(u_R)-f(u_L)]/(u_R-u_L) = \\frac{1}{2}(u_L + u_R) = 0.70$."
      },
      whyExplanation:
        "You just saw why discrete flux telescoping from Lab 1.6 becomes critical for shock propagation. Across a discontinuity, smooth calculus identities break down and non-conservative $u\\,u_x$ leaks flux across the shock front, converging to a false propagation speed even on arbitrarily fine meshes. Conservative FVM telescopes $f(u) = \\frac{1}{2}u^2$ identically across every interior wall to lock onto exact Rankine-Hugoniot physics, though it still requires an entropy-consistent flux to reject unphysical expansion shocks.",
      takeaway:
        "Only conservative finite-volume flux telescoping converges to the exact Rankine-Hugoniot shock speed across discontinuities.",
      formalization: {
        label: "Formalize the Math",
        formula:
          "s\\,(u_R - u_L) = f(u_R) - f(u_L) \\implies s_{\\text{Burgers}} = \\frac{\\frac{1}{2}u_R^2 - \\frac{1}{2}u_L^2}{u_R - u_L} = \\frac{u_L + u_R}{2}",
        note:
          "By the Lax-Wendroff theorem, consistent conservative flux telescoping guarantees convergence to weak solutions obeying jump conditions.",
        citations: ["leveque2002", "ferziger2020"]
      }
    },
    {
      id: "godunov-limiters",
      title: "Godunov's Theorem & Sweby TVD Limiters",
      bridgePages: [
        {
          id: "bridge-upwind-to-tvd",
          kicker: "Concept Bridge",
          title: "Dodging Godunov's Barrier With Nonlinear Flux Limiters",
          body: "Step 1 showed that first-order upwinding stays ripple-free by smearing sharp corners, while centered second-order **Lax-Wendroff** rings near jumps. **Godunov's theorem** proves no fixed linear rule above first order can remain monotone across discontinuities. Returning to linear advection of the square step and smooth bump, we now activate **MUSCL-TVD** and reveal the **Sweby limiter diagram** (bottom left) alongside **TV(u) History** (bottom right).\n\nAt every cell, MUSCL computes the **slope ratio** $r = (u_i - u_{i-1})/(u_{i+1} - u_i)$ and scales the reconstructed ramp by a nonlinear **flux limiter** $\\phi(r)$ inside Sweby's green safe polygon ($0 \\le \\phi(r) \\le \\min(2r, 2)$, with $\\phi(r) = 0$ at $r \\le 0$). Next, you will test how different curves inside that polygon trade sharpness against peak shape.",
          callout: "Minmod hugs the cautious lower edge, van Leer tracks the smooth middle, and Superbee rides the sharp upper TVD boundary.",
          presetPatch: { pde: "linear", scheme: "muscl_tvd", limiter: "vanleer", cfl: 0.7 },
          visibleLayers: ["wave", "sweby"],
          focusHandles: [],
          hudIndices: [0, 1],
          autoPlay: true,
          camera: { scale: 1.0, nx: 0.50, ny: 0.50 }
        }
      ],
      body:
        "Right now, **MUSCL-TVD** runs with **Minmod** along the lower boundary of Sweby's green TVD polygon (`CFL = 0.70`). Notice that while Total Variation stays flat (zero Gibbs overshoot), Minmod noticeably rounds the square corners and clips the smooth Gaussian peak.\n\nSeeing that rounding, an engineer concludes that *every* TVD scheme is stuck with Minmod-level smearing unless you abandon TVD guarantees for Lax-Wendroff. Falsify that claim inside Sweby's green admissible zone by finding a sharper nonlinear limiter that crisps up the square step while holding $\\text{TV}(u^{n+1}) \\le \\text{TV}(u^n)$, and probe $\\phi(r)$ with the **Slope r** cursor.",
      tryPrompt:
        "Falsify the claim that TVD stability forces Minmod-level smearing by finding a sharper nonlinear limiter inside Sweby's safe polygon while probing $\\phi(r)$.",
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
          "Falsify the diffusive-TVD claim by achieving crisper step capture inside Sweby's second-order TVD polygon with non-increasing Total Variation.",
        hint: "Inside Sweby's green admissible polygon $0 \\le \\phi(r) \\le \\min(2r, 2)$, which nonlinear limiters allow steeper ramps than Minmod for $r > 0$ while still dropping $\\phi(r) = 0$ at extrema ($r \\le 0$)?",
        check: (_sim, params) =>
          params.scheme === "muscl_tvd" &&
          (params.limiter === "vanleer" || params.limiter === "superbee"),
        progressText: (sim, params) => {
          const lim = String(params.limiter ?? "minmod") as FluxLimiter;
          const phi = evaluateFluxLimiter(sim.swebyR, lim);
          return `Limiter: ${limiterDisplayLabel(lim)} · φ(${sim.swebyR.toFixed(2)}) = ${phi.toFixed(2)} · TV=${(sim.tvHistory[sim.tvHistory.length - 1] ?? 0).toFixed(2)}`;
        }
      },
      whyExplanation:
        "You just refuted the diffusive-TVD claim and saw nonlinear slope limiting sidestep Godunov's linear barrier. Climbing higher inside Sweby's green polygon lets cells retain steeper second-order ramps across smooth gradients and steps while still forcing $\\phi(r) = 0$ at extrema ($r \\le 0$) to forbid ripples. Notice the honest limiter tradeoff: **Superbee** rides the compressive upper edge for razor-sharp square jumps yet can slightly square off smooth Gaussian peaks, whereas **van Leer** balances sharp jumps with smooth peak fidelity.",
      takeaway:
        "Nonlinear TVD limiters drop to first-order upwinding at extrema while preserving second-order sharpness inside Sweby's admissible polygon.",
      formalization: {
        label: "Formalize the Math",
        formula:
          "TV(u^n) = \\sum_{i}|u_{i+1}^n - u_i^n|, \\qquad TV(u^{n+1}) \\le TV(u^n) \\iff 0 \\le \\phi(r) \\le \\min(2r, 2)",
        note:
          "Minmod, van Leer, and Superbee trace the lower, smooth middle, and upper envelopes of Sweby's second-order TVD admissible polygon.",
        citations: ["leveque2002"]
      }
    },
    {
      id: "sod-euler-waves",
      title: "1D Euler Sod Shock Tube (3-Wave Riemann Fan)",
      bridgePages: [
        {
          id: "bridge-tvd-to-sod",
          kicker: "Concept Bridge",
          title: "From Scalar Advection to Coupled Euler Gas Waves",
          body: "Step 3 equipped our 120-cell solver with nonlinear MUSCL-TVD limiters on a single scalar $u$. Real compressible aerodynamics couples **three conservation laws** simultaneously in air ($\\gamma = 1.4$): mass density $\\rho$, momentum $\\rho u$, and total energy $E$. At every cell interface, a **Rusanov** Riemann flux averages left and right physical fluxes and adds wave-speed dissipation $\\frac{1}{2}s_{\\max}(\\mathbf{U}_R - \\mathbf{U}_L)$ to stabilize shocks.\n\nBursting the high-pressure **diaphragm** at $x = 0.5$ spawns the classic three-wave **Sod Riemann fan** while conservative telescoping holds Mass and Energy Drift near `10⁻¹⁴`. Next, you will audit those three distinct Euler waves yourself.",
          callout: "Track all three waves: smooth left rarefaction fan, middle density contact jump with flat pressure, and crisp right shock.",
          presetPatch: { pde: "sod", scheme: "muscl_tvd", limiter: "vanleer", cfl: 0.6 },
          visibleLayers: ["wave", "sweby"],
          focusHandles: [],
          hudIndices: [0, 2, 3],
          autoPlay: true,
          camera: { scale: 1.0, nx: 0.50, ny: 0.50 }
        }
      ],
      body:
        "We are now watching the live **1D Euler Sod shock tube** ($\\gamma = 1.4$, `MUSCL-TVD` with van Leer at $\\text{CFL} = 0.60$), where blue density $\\rho$, orange pressure $p$, and purple velocity $u$ evolve against the dashed exact Riemann solution while the **Wave Probe** starts near $x = 0.45$.\n\nInspecting the density cliffs, a student claims that *every* sharp jump in density $\\rho$ must be a compressive shock wave where pressure $p$ and velocity $u$ jump simultaneously. Audit the right-hand wave structure beyond the middle density drop (or test how the three-wave solution responds to a substantially shifted Courant factor) to separate the contact discontinuity from the leading shock while checking global conservation.",
      tryPrompt:
        "Falsify the every-jump-is-a-shock claim by auditing the leading wave past the middle density drop (or testing a shifted Courant factor) while checking mass and energy drift.",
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
          "Audit the leading right-hand shock region past the middle contact jump (or test a noticeably shifted Courant regime) to separate contact and shock signatures.",
        hint: "Moving rightward from the burst diaphragm at $x = 0.50$, across which jump do pressure $p$ and velocity $u$ remain flat while only density $\\rho$ drops, and where farther right do all three jump together?",
        check: (sim, params) =>
          sim.probeX >= 0.68 || Math.abs(Number(params.cfl ?? 0.6) - 0.6) >= 0.15,
        progressText: (sim, params) =>
          `Probe x = ${sim.probeX.toFixed(2)} · CFL = ${Number(params.cfl ?? 0.6).toFixed(2)} · Scheme: ${schemeDisplayLabel(sim.scheme)}`
      },
      whyExplanation:
        "You just separated the three characteristic eigenfields of compressible 1D Euler gas dynamics ($u - c$, $u$, $u + c$). The middle cliff is a **contact discontinuity** (the material interface moving at speed $u$ where $p$ and $u$ remain continuous and only density/temperature jumps), whereas the leading right-hand jump is a true compressive **shock** where $\\rho$, $u$, and $p$ all jump together. Conservative MUSCL-TVD with Rusanov fluxes captures all three with machine-zero mass and energy drift; the tradeoff is that Rusanov smears the contact jump slightly more than exact or HLLC Riemann solvers in exchange for rock-solid positivity.",
      takeaway:
        "Conservative MUSCL-TVD Euler solvers cleanly separate rarefactions, constant-pressure contact discontinuities, and shocks while holding mass and energy drift near machine zero.",
      formalization: {
        label: "Formalize the Math",
        formula:
          "\\mathbf{U}_t + \\mathbf{F}(\\mathbf{U})_x = 0, \\qquad \\mathbf{U} = \\begin{bmatrix}\\rho\\\\\\rho u\\\\E\\end{bmatrix}, \\qquad p = (\\gamma - 1)\\!\\left(E - \\tfrac{1}{2}\\rho u^2\\right)",
        note:
          "MUSCL-Hancock slope reconstruction on primitive $(\\rho, u, p)$ combined with Rusanov Riemann fluxes resolves the 3-wave Sod fan without spurious overshoots.",
        citations: ["anderson2010", "leveque2002"]
      }
    }
  ],
  masteryQuiz: [
    {
      id: "lab17-q1-cfl-meaning",
      title: "Explicit CFL Scaling When Halving Grid Spacing",
      question:
        "An explicit 1D upwind solver runs stably at $\\text{CFL} = 0.80$ with grid spacing $\\Delta x$ and fixed wave speed $a$. To sharpen a front, you halve the cell width to $\\Delta x / 2$ while keeping $\\text{CFL} = 0.80$. How do the timestep $\\Delta t$ and total timesteps needed to reach final time $T$ change?",
      options: [
        "$\\Delta t$ drops by `4x` and total timesteps quadruple, because hyperbolic CFL scales with $\\Delta x^2$.",
        "$\\Delta t$ cuts in half and total timesteps double, because $\\Delta t = \\text{CFL}\\,\\Delta x / a$ scales linearly with $\\Delta x$ (so total 1D cell-updates quadruple).",
        "$\\Delta t$ stays unchanged because wave speed $a$ did not change.",
        "$\\Delta t$ doubles because finer cells allow larger stable Courant numbers above `1.0`."
      ],
      correctIndex: 1,
      hint: "Solve $\\text{CFL} = a\\,\\Delta t / \\Delta x$ for $\\Delta t$ when $\\Delta x$ is replaced by $\\Delta x / 2$ at fixed $\\text{CFL}$ and $a$?",
      explanation:
        "Because $\\Delta t = \\text{CFL}\\,\\Delta x / a$, halving $\\Delta x$ cuts $\\Delta t$ in half and doubles the number of steps to reach time $T$ (distinct from explicit parabolic heat diffusion, where $\\Delta t \\propto \\Delta x^2$ quarters). Combined with `2x` more cells, total 1D work multiplies by `4x` (and `16x` in 3D!).",
      presetPatch: { pde: "linear", scheme: "upwind", limiter: "minmod", cfl: 1.15 },
      visibleLayers: ["wave"],
      hudIndices: [0, 1, 2]
    },
    {
      id: "lab17-q2-godunov-theorem",
      title: "Flaw in Trying to Stabilize a Linear 2nd-Order Scheme via Small CFL",
      question:
        "A researcher implements a fixed-coefficient linear second-order advection scheme (such as Lax-Wendroff) and claims that shrinking $\\text{CFL}$ to `0.10` will eliminate all Gibbs overshoots around a square step. What is the flaw in their claim?",
      options: [
        "Lax-Wendroff becomes unconditionally unstable whenever $\\text{CFL}$ drops below `0.50`.",
        "Second-order linear schemes violate mass conservation across uniform cells whenever $\\text{CFL} < 1$.",
        "Godunov's order barrier proves no fixed linear scheme above first order can remain monotone at any positive $\\text{CFL}$; negative stencil weights still generate dispersive overshoots near jumps.",
        "Shrinking $\\text{CFL}$ turns Lax-Wendroff into a first-order upwind scheme automatically."
      ],
      correctIndex: 2,
      hint: "What does Godunov's theorem require of the linear update weights $c_k$ in $u_i^{n+1} = \\sum_k c_k u_{i+k}^n$ for monotonicity, and can any fixed second-order linear stencil satisfy it?",
      explanation:
        "Godunov proved that any linear scheme guaranteed never to create new extrema must have nonnegative stencil weights $c_k \\ge 0$, capping accuracy at first order. Even at tiny $\\text{CFL}$, Lax-Wendroff retains negative stencil coefficients and dispersive $u_{xxx}$ errors that ring near discontinuities.",
      presetPatch: { pde: "linear", scheme: "muscl_tvd", limiter: "vanleer", cfl: 0.7 },
      visibleLayers: ["wave", "sweby"],
      hudIndices: [0, 1]
    },
    {
      id: "lab17-q3-burgers-rh",
      title: "Rankine-Hugoniot Burgers Shock Speed",
      question:
        "In 1D inviscid Burgers flow with flux $f(u) = \\frac{1}{2}u^2$, a shock separates upstream state $u_L = 1.2$ from downstream state $u_R = -0.4$. What exact propagation speed $s$ and direction does a conservative FVM solver converge to?",
      options: [
        "$s = -0.40$ (moving leftward), matching the slower downstream state $u_R$.",
        "$s = 1.20$ (moving rightward), matching the faster upstream characteristic speed $u_L$.",
        "$s = 0.80$ (moving rightward), equal to half the jump magnitude $\\frac{1}{2}(u_L - u_R)$.",
        "$s = 0.40$ (moving rightward), equal to the Rankine-Hugoniot average $\\frac{1}{2}(u_L + u_R)$."
      ],
      correctIndex: 3,
      hint: "Evaluate the Rankine-Hugoniot flux-jump ratio $s = [f(u_R) - f(u_L)] / (u_R - u_L)$ for $f(u) = \\frac{1}{2}u^2$ at $u_L = 1.2$ and $u_R = -0.4$?",
      explanation:
        "Factoring $[\\frac{1}{2}u_R^2 - \\frac{1}{2}u_L^2] / (u_R - u_L)$ yields $s = \\frac{1}{2}(u_L + u_R) = \\frac{1}{2}(1.2 - 0.4) = +0.40$, moving rightward. Only conservative flux telescoping preserves this exact weak-solution jump speed.",
      presetPatch: { pde: "burgers", scheme: "muscl_tvd", limiter: "superbee", cfl: 0.65 },
      visibleLayers: ["wave"],
      hudIndices: [0, 1, 3]
    },
    {
      id: "lab17-q4-sod-contact",
      title: "Why Pressure Stays Flat Across the Sod Contact Discontinuity",
      question:
        "In the 1D Euler Sod shock tube, why do pressure $p$ and velocity $u$ stay completely continuous across the middle contact discontinuity even though density $\\rho$ drops sharply?",
      options: [
        "Because the contact wave belongs to the linearly degenerate eigenfield $\\lambda_2 = u$ separating two gas parcels moving together in mechanical equilibrium ($p_L = p_R, u_L = u_R$), so only density and temperature jump.",
        "Because the Rusanov flux artificially clamps pressure to a constant across the entire shock tube.",
        "Because air behaves as an incompressible liquid between the rarefaction fan and the leading shock.",
        "Because density drops only inside the leftward rarefaction fan, never across the middle wave."
      ],
      correctIndex: 0,
      hint: "Across a material interface moving at shared gas speed $u$ with zero mass crossing the interface, what would happen immediately if $p_L \\neq p_R$?",
      explanation:
        "A contact discontinuity is the material boundary between gas originally on the left and gas originally on the right. Any pressure mismatch across it would immediately launch acoustic waves; moving together in force balance requires $p_L = p_R$ and $u_L = u_R$, leaving only density $\\rho$ and temperature $T$ (entropy) discontinuous across $\\lambda_2 = u$.",
      presetPatch: { pde: "sod", scheme: "muscl_tvd", limiter: "vanleer", cfl: 0.6 },
      visibleLayers: ["wave"],
      hudIndices: [0, 1]
    },
    {
      id: "lab17-q5-sweby-limiters",
      title: "Smooth-Peak Clipping & Superbee Compression",
      question:
        "Both Minmod and Superbee lie inside Sweby's second-order TVD polygon. When advecting a smooth Gaussian bump alongside a square step, why do *both* limiters slightly clip the Gaussian peak while Superbee additionally tends to flatten smooth peaks into steeper plateaus?",
      options: [
        "Because strict TVD limiters violate $\\text{CFL} \\le 1$ at smooth peaks and drop accuracy to zeroth order.",
        "Because at any local extremum adjacent slopes reverse sign ($r \\le 0$), forcing every strict TVD limiter to set $\\phi(r) = 0$ (first-order clipping), while on the flanks Superbee's upper-edge slope $\\min(2r, 2)$ over-compresses smooth gradients.",
        "Because Minmod lies outside Sweby's TVD polygon at $r = 1$ while Superbee lies inside it.",
        "Because flux limiters act only on linear advection and shut off completely on smooth Gaussian functions."
      ],
      correctIndex: 1,
      hint: "What sign does the slope ratio $r_i = (u_i - u_{i-1}) / (u_{i+1} - u_i)$ take right at the top of a smooth Gaussian peak, and what value must every TVD limiter output there?",
      explanation:
        "At any smooth peak, $u_i - u_{i-1} > 0$ while $u_{i+1} - u_i < 0$, making $r_i < 0$. Every strict TVD limiter enforces $\\phi(r) = 0$ for $r \\le 0$, momentarily dropping to first-order upwinding and clipping the peak slightly; meanwhile Superbee's maximal slope on the flanks sharpens steps dramatically but tends to square off smooth humps.",
      presetPatch: { pde: "linear", scheme: "muscl_tvd", limiter: "superbee", cfl: 0.7 },
      visibleLayers: ["wave", "sweby"],
      hudIndices: [0, 1]
    }
  ],
  diveDeeper: [
    {
      id: "dd-lab17-intro-1",
      slideIds: ["intro-0-overview", "intro-1-dilemma"],
      title: "Modified Equation & Artificial Numerical Diffusion",
      category: "theory",
      formula:
        "u_t + a u_x = \\nu_{\\text{num}} u_{xx} + \\mathcal{O}(\\Delta x^2), \\qquad \\nu_{\\text{num}} = \\frac{a\\Delta x}{2}(1 - \\text{CFL})",
      markdown:
        "Taylor-expanding the 1st-order upwind recurrence in both space and time and substituting $u_{tt} = a^2 u_{xx}$ reveals its **modified PDE**: instead of pure advection, 1st Upwind actually solves an advection-diffusion equation with artificial viscosity $\\nu_{\\text{num}} = \\frac{a\\Delta x}{2}(1 - \\text{CFL})$ [@leveque2002]. That positive even-derivative dissipation damps high wavenumbers monotonically (explaining zero Gibbs ripples), yet smears discontinuities over $\\mathcal{O}(\\sqrt{N_{\\text{steps}}})$ cells unless $\\text{CFL} = 1$ exactly, where $\\nu_{\\text{num}}$ vanishes and the scheme shifts cells verbatim.",
      citations: ["leveque2002"]
    },
    {
      id: "dd-lab17-intro-2",
      slideId: "intro-2-central-gibbs",
      title: "Von Neumann Amplification & Dispersive Phase Lag",
      category: "theory",
      formula:
        "G(\\theta) = 1 - i\\,\\text{CFL}\\sin\\theta \\implies |G(\\theta)|^2 = 1 + \\text{CFL}^2\\sin^2\\theta > 1",
      markdown:
        "Substituting a discrete Fourier mode $u_j^n = G^n e^{i j \\theta}$ into explicit Forward-Time Central-Space (FTCS) advection gives $|G(\\theta)|^2 = 1 + \\text{CFL}^2\\sin^2\\theta$, which exceeds `1` for every nonzero $\\text{CFL}$ and every mode $\\theta \\notin \\{0, \\pi\\}$ [@leveque2002; @ferziger2020]. Stabilizing the centered stencil via Lax-Wendroff restores $|G| \\le 1$ for $\\text{CFL} \\le 1$, yet its modified equation carries a leading third-order dispersive term $-\\frac{a\\Delta x^2}{6}(1 - \\text{CFL}^2)u_{xxx}$ that slows short wavelengths behind jumps and spawns trailing Gibbs oscillations.",
      citations: ["leveque2002", "ferziger2020"]
    },
    {
      id: "dd-lab17-intro-3",
      slideId: "intro-3-cfl",
      title: "Convex Combination & Domain-of-Dependence Stability",
      category: "theory",
      formula:
        "u_i^{n+1} = (1 - \\text{CFL})u_i^n + \\text{CFL}\\,u_{i-1}^n, \\qquad 0 \\le \\text{CFL} \\le 1",
      markdown:
        "For $0 \\le \\text{CFL} \\le 1$, the 1st-order upwind update writes $u_i^{n+1}$ as a convex combination of $u_i^n$ and $u_{i-1}^n$ with nonnegative weights summing to `1` [@leveque2002]. By the discrete maximum principle, $\\min(u_i^n, u_{i-1}^n) \\le u_i^{n+1} \\le \\max(u_i^n, u_{i-1}^n)$, proving strict monotonicity and $\\text{TV}(u^{n+1}) \\le \\text{TV}(u^n)$. Pushing $\\text{CFL} > 1$ turns $(1 - \\text{CFL}) < 0$: the physical characteristic $x_i - a\\Delta t$ exits $[x_{i-1}, x_i]$, violating the Courant-Friedrichs-Lewy domain-of-dependence theorem and amplifying grid-scale modes exponentially.",
      citations: ["leveque2002"]
    },
    {
      id: "dd-lab17-intro-4",
      slideId: "intro-4-tvd-godunov",
      title: "Godunov's Order Barrier & Harten's TVD Sufficiency",
      category: "theory",
      formula:
        "u_i^{n+1} = \\sum_k c_k u_{i+k}^n \\;\\text{ monotone} \\iff c_k \\ge 0 \\implies \\text{order} \\le 1",
      markdown:
        "Godunov proved in 1959 that a linear constant-coefficient scheme $u_i^{n+1} = \\sum_k c_k u_{i+k}^n$ is monotonicity-preserving if and only if $c_k \\ge 0$ for all $k$ [@leveque2002]. Matching second-order accuracy requires $\\sum k c_k = -\\text{CFL}$ and $\\sum k^2 c_k = \\text{CFL}^2$, which forces $\\sum c_k (k + \\text{CFL})^2 = 0$, impossible with nonnegative $c_k$ unless $\\text{CFL}$ is an integer. Harten's TVD framework bypasses this barrier by making coefficients depend nonlinearly on solution gradients, achieving second-order accuracy away from extrema.",
      citations: ["leveque2002"]
    },
    {
      id: "dd-lab17-intro-5",
      slideId: "intro-5-sweby",
      title: "Sweby's Admissible Polygon & Limiter Symmetry",
      category: "theory",
      formula:
        "\\phi_{\\text{mm}}(r) = \\max(0, \\min(1, r)), \\quad \\phi_{\\text{vL}}(r) = \\frac{r+|r|}{1+|r|}, \\quad \\phi_{\\text{sb}}(r) = \\max\\big(0, \\min(2r,1), \\min(r,2)\\big)",
      markdown:
        "Sweby proved that flux limiters passing through $(1, 1)$ inside $0 \\le \\phi(r) \\le \\min(2r, 2)$ (with $\\phi(r) = 0$ for $r \\le 0$) guarantee TVD stability and second-order accuracy on smooth monotone regions [@leveque2002]. Requiring directional symmetry (treating forward and backward gradients identically) enforces $\\phi(r)/r = \\phi(1/r)$, satisfied by Minmod, van Leer, and Superbee. Notice the practical caveat: Superbee's strong compression sharpens contact jumps brilliantly but can turn smooth sine waves into flat-topped trapezoids over long integrations.",
      citations: ["leveque2002"]
    },
    {
      id: "dd-lab17-intro-6",
      slideId: "intro-6-sod",
      title: "Eigenstructure of the 1D Compressible Euler System",
      category: "theory",
      formula:
        "\\lambda_1 = u - c, \\qquad \\lambda_2 = u, \\qquad \\lambda_3 = u + c, \\qquad c = \\sqrt{\\frac{\\gamma p}{\\rho}}",
      markdown:
        "Diagonalizing the flux Jacobian $\\partial\\mathbf{F}/\\partial\\mathbf{U}$ of 1D Euler gas dynamics yields three real eigenvalues: two genuinely nonlinear acoustic fields ($u \\pm c$, where $\\nabla\\lambda_k\\cdot\\mathbf{r}_k \\neq 0$, producing compressive shocks or smooth rarefaction fans) and one linearly degenerate field ($\\lambda_2 = u$, where $\\nabla\\lambda_2\\cdot\\mathbf{r}_2 = 0$, producing constant-pressure, constant-velocity contact discontinuities) [@anderson2010; @leveque2002]. The Sod tube excites all three eigenfields at once, making it the canonical test of shock-capturing Riemann solvers.",
      citations: ["anderson2010", "leveque2002"]
    },
    {
      id: "dd-lab17-step-1",
      slideId: "upwinding-cfl",
      title: "Adaptive CFL Stepping & Local Time-Stepping in Nonlinear CFD",
      category: "systems",
      formula:
        "\\Delta t \\le \\text{CFL}_{\\max}\\,\\frac{\\Delta x}{\\max_i (|u_i| + c_i)}",
      markdown:
        "Unlike constant-speed linear advection, nonlinear Burgers and compressible Euler flows change wave speed continuously across space and time [@leveque2002]. Production explicit codes therefore execute a global reduction over all cells each tick to find $\\max_i(|u_i| + c_i)$ and adapt $\\Delta t$ dynamically. On multi-scale unstructured wing meshes where tiny $y^+ \\approx 1$ prism cells shrink $\\Delta x_{\\min}$ by `10⁴x`, global explicit CFL becomes prohibitive, forcing implicit dual-time stepping or local time-stepping for steady RANS [@ferziger2020].",
      citations: ["leveque2002", "ferziger2020"]
    },
    {
      id: "dd-lab17-bridge-2",
      slideId: "bridge-linear-to-burgers",
      title: "Characteristic Steepening, Shock Formation & Entropy Condition",
      category: "theory",
      formula:
        "\\frac{dx}{dt} = u \\implies t_{\\text{break}} = \\frac{-1}{\\min_x u_0'(x)}, \\qquad u_L > s > u_R",
      markdown:
        "Along characteristics of inviscid Burgers flow, $u$ stays constant while moving at speed $u$ itself [@leveque2002]. Wherever $u_0'(x) < 0$, faster upstream characteristics intersect slower downstream ones in finite time $t_{\\text{break}}$, breaking smooth solutions. Because weak integral solutions are not unique (an upward jump $u_L < u_R$ can satisfy Rankine-Hugoniot as a forbidden expansion shock), physical uniqueness requires the **Lax entropy condition** $f'(u_L) > s > f'(u_R)$, ensuring characteristics enter rather than leave a shock.",
      citations: ["leveque2002"]
    },
    {
      id: "dd-lab17-step-2",
      slideId: "burgers-rankine-hugoniot",
      title: "Weak Solutions & the Lax-Wendroff Convergence Theorem",
      category: "theory",
      formula:
        "s\\,(u_R - u_L) = f(u_R) - f(u_L) \\implies s_{\\text{Burgers}} = \\frac{\\frac{1}{2}u_R^2 - \\frac{1}{2}u_L^2}{u_R - u_L} = \\frac{u_L + u_R}{2}",
      markdown:
        "The Lax-Wendroff theorem proves that if a consistent, **conservative** numerical scheme $u_i^{n+1} = u_i^n - \\frac{\\Delta t}{\\Delta x}(F_{i+1/2} - F_{i-1/2})$ converges boundedly as $\\Delta x \\to 0$, its limit is guaranteed to be a weak solution obeying the Rankine-Hugoniot jump speed [@leveque2002]. Non-conservative finite differences ($u_i(u_i - u_{i-1})/\\Delta x$) fail to telescope across the jump and converge smoothly to the *wrong* shock speed regardless of how finely the grid is refined [@ferziger2020].",
      citations: ["leveque2002", "ferziger2020"]
    },
    {
      id: "dd-lab17-bridge-3",
      slideId: "bridge-upwind-to-tvd",
      title: "Piecewise-Linear MUSCL Reconstruction & Conservation",
      category: "architecture",
      formula:
        "u_{i+1/2}^L = u_i + \\frac{1}{2}\\phi(r_i)(u_{i+1} - u_i), \\qquad r_i = \\frac{u_i - u_{i-1}}{u_{i+1} - u_i}",
      markdown:
        "Van Leer's **MUSCL** framework replaces piecewise-constant cell averages with limited piecewise-linear profiles whose cell integral still equals $u_i$ identically [@leveque2002]. Evaluating limited left and right face states $(u_{i+1/2}^L, u_{i+1/2}^R)$ before calling a single-valued numerical Riemann flux preserves exact discrete conservation while lifting smooth-region accuracy to second order. To retain full second-order accuracy in time as well, MUSCL pairs with either a half-step Hancock predictor or two-stage SSP-RK2 time integration.",
      citations: ["leveque2002"]
    },
    {
      id: "dd-lab17-step-3",
      slideId: "godunov-limiters",
      title: "Strict TVD Clipping at Smooth Extrema & WENO5 Alternatives",
      category: "theory",
      formula:
        "TV(u^n) = \\sum_{i}|u_{i+1}^n - u_i^n|, \\qquad TV(u^{n+1}) \\le TV(u^n) \\iff 0 \\le \\phi(r) \\le \\min(2r, 2)",
      markdown:
        "Harten's theorem proves that keeping Total Variation non-increasing forbids any new oscillations near shocks [@leveque2002]. Its subtle mathematical limitation is that *every* strict TVD scheme drops to first order at smooth peaks and troughs ($r < 0 \\implies \\phi(r) = 0$), clipping smooth extrema regardless of mesh smoothness. High-order aerospace codes therefore relax strict TVD to **TVB** (Total Variation Bounded) or **WENO5** (Weighted Essentially Non-Oscillatory) schemes, blending three quadratic stencils with smoothness indicators to achieve fifth-order accuracy across smooth peaks while staying sharp at shocks.",
      citations: ["leveque2002"]
    },
    {
      id: "dd-lab17-bridge-4",
      slideId: "bridge-tvd-to-sod",
      title: "Primitive vs Characteristic Reconstruction in Coupled Euler",
      category: "architecture",
      formula:
        "\\mathbf{W} = \\begin{bmatrix}\\rho\\\\u\\\\p\\end{bmatrix}, \\qquad \\mathbf{U} = \\begin{bmatrix}\\rho\\\\\\rho u\\\\\\frac{p}{\\gamma-1} + \\frac{1}{2}\\rho u^2\\end{bmatrix}",
      markdown:
        "Applying slope limiters directly to conserved total energy $E$ across a contact discontinuity often creates spurious pressure oscillations because $E$ jumps nonlinearly with $\\rho$ even where $p$ and $u$ are uniform [@leveque2002; @anderson2010]. Reconstructing primitive variables $(\\rho, u, p)$ keeps pressure flat across contacts and guards against negative reconstructed pressures near strong rarefactions; for extreme Mach `> 5` shocks, projecting slopes onto local Roe characteristic eigenvectors eliminates residual cross-wave ringing completely.",
      citations: ["anderson2010", "leveque2002"]
    },
    {
      id: "dd-lab17-step-4",
      slideId: "sod-euler-waves",
      title: "MUSCL-Hancock Predictor, Rusanov vs HLLC Riemann Fluxes",
      category: "architecture",
      formula:
        "\\mathbf{F}_{i+1/2} = \\frac{1}{2}\\left(\\mathbf{F}(\\mathbf{U}_L) + \\mathbf{F}(\\mathbf{U}_R)\\right) - \\frac{1}{2}s_{\\max}(\\mathbf{U}_R - \\mathbf{U}_L), \\quad s_{\\max} = \\max(|u_L|+c_L, |u_R|+c_R)",
      markdown:
        "Advancing limited face states by a half-step predictor before calling the local Lax-Friedrichs (**Rusanov**) flux achieves second-order accuracy in space and time while guaranteeing positivity of $\\rho$ and $p$ and exact machine-zero mass and energy conservation [@anderson2010; @leveque2002]. The engineering tradeoff: because Rusanov applies the fastest acoustic speed $s_{\\max} = |u| + c$ to all three components equally, it smears the slower contact wave ($\\lambda_2 = u$) more than three-wave **HLLC** or **Roe** solvers, which restore sharp shear layers and contacts at modest extra cost.",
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
    const outer = insetSafe(safe, safe.w < 460 ? 10 : 16);
    const showSweby = hasLayer(state, "sweby");
    state.sim.showSweby = showSweby;
    const topH = showSweby ? Math.floor((outer.h - 10) * 0.62) : outer.h;
    const botY = outer.y + topH + 10;
    const botH = outer.h - topH - 10;

    const topInner = computePanelInnerRect(outer.x, outer.y, outer.w, topH);
    const botInner = computePanelInnerRect(outer.x, botY, outer.w, botH);

    const handles: DragHandle[] = [
      {
        id: "waveProbe",
        x: topInner.x + state.sim.probeX * topInner.w,
        y: topInner.y + Math.max(38, topInner.h * 0.62),
        radius: 8,
        label: "Wave Probe"
      }
    ];
    if (showSweby) {
      const sl = computeSwebyLayout(botInner.x, botInner.y, botInner.w, botInner.h);
      const sPadL = 22;
      const sPadR = 8;
      const sPadT = 8;
      const sPadB = 14;
      const sPlotW = Math.max(20, sl.swebyW - sPadL - sPadR);
      const sPlotH = Math.max(16, sl.swebyH - sPadT - sPadB);
      const phi = evaluateFluxLimiter(state.sim.swebyR, state.sim.limiter);
      const sx = sl.swebyX + sPadL + (clamp(state.sim.swebyR, 0, 3.0) / 3.0) * sPlotW;
      const sy = sl.swebyY + sPadT + sPlotH - (clamp(phi, 0, 2.2) / 2.2) * sPlotH;
      handles.push({
        id: "swebyCursor",
        x: sx,
        y: sy,
        radius: 8,
        label: "Slope r"
      });
    }
    return handles.filter((h) => isHandleFocused(state, h.id));
  },
  onDrag: (handleId, ctx, sim) => {
    const outer = insetSafe(ctx.safe, ctx.safe.w < 460 ? 10 : 16);
    const topH = sim.showSweby ? Math.floor((outer.h - 10) * 0.62) : outer.h;
    const topInner = computePanelInnerRect(outer.x, outer.y, outer.w, topH);

    if (handleId === "waveProbe") {
      sim.probeX = clamp((ctx.x - topInner.x) / topInner.w, 0.04, 0.96);
      return;
    }
    if (handleId === "swebyCursor") {
      const botY = outer.y + topH + 10;
      const botH = outer.h - topH - 10;
      const botInner = computePanelInnerRect(outer.x, botY, outer.w, botH);
      const sl = computeSwebyLayout(botInner.x, botInner.y, botInner.w, botInner.h);
      const sPadL = 22;
      const sPadR = 8;
      const sPlotW = Math.max(20, sl.swebyW - sPadL - sPadR);
      sim.swebyR = clamp(((ctx.x - (sl.swebyX + sPadL)) / sPlotW) * 3.0, 0, 3.0);
    }
  },
  draw: (ctx, safe, state) => {
    syncSimParams(state.sim, state.params);
    const outer = insetSafe(safe, safe.w < 460 ? 10 : 16);
    const sim = state.sim;
    const showSweby = hasLayer(state, "sweby");
    sim.showSweby = showSweby;
    const topH = showSweby ? Math.floor((outer.h - 10) * 0.62) : outer.h;
    const botY = outer.y + topH + 10;
    const botH = outer.h - topH - 10;
    const handles = lab17UpwindingFluxLimiters.getHandles!(safe, state);

    const pdeLabel =
      sim.pde === "linear"
        ? "Linear Advection u_t + a u_x = 0"
        : sim.pde === "burgers"
        ? "Inviscid Burgers: Conservative vs Non-Cons"
        : "1D Euler Sod Shock Tube (ρ, u, p; γ = 1.4)";

    const topInner = drawPanelFrame(
      ctx,
      outer.x,
      outer.y,
      outer.w,
      topH,
      `120-Cell 1D FVM: ${pdeLabel}`,
      `t=${sim.simTime.toFixed(3)} · CFL=${sim.cfl.toFixed(2)} · ${schemeDisplayLabel(sim.scheme)}`,
      sim.cfl > 1 ? PALETTE.red : PALETTE.blue
    );

    ctx.save();
    ctx.beginPath();
    ctx.rect(topInner.x, topInner.y, topInner.w, topInner.h);
    ctx.clip();

    const padX = topInner.w < 360 ? 10 : 16;
    const padTop = 26;
    const padBot = 10;
    const plotX = topInner.x + padX;
    const plotW = Math.max(40, topInner.w - padX * 2);
    const plotY = topInner.y + padTop;
    const plotH = Math.max(36, topInner.h - padTop - padBot);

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
          : `Dashed: Exact · Solid: ${schemeDisplayLabel(sim.scheme)}`,
        topInner.cx,
        topInner.y + 11,
        sim.cfl > 1 || sim.scheme === "central" ? PALETTE.red : PALETTE.blue,
        { bounds: { x: topInner.x, y: topInner.y, w: topInner.w, h: topInner.h } }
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
        topInner.w < 360
          ? "Blue: Conserv. (s=0.70) · Red: Non-Cons"
          : `Blue: Conservative (RH s=0.70) · Red: Non-Cons (lags)`,
        topInner.cx,
        topInner.y + 11,
        {
          color: PALETTE.ink,
          border: PALETTE.line,
          bounds: { x: topInner.x, y: topInner.y, w: topInner.w, h: topInner.h }
        }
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
        topInner.w < 360
          ? "Blue: ρ · Orange: p · Purple: u · Dash: Exact"
          : "Blue: ρ · Orange: p · Purple: u · Dashed: Exact Riemann",
        topInner.cx,
        topInner.y + 11,
        {
          color: PALETTE.ink,
          border: PALETTE.line,
          bounds: { x: topInner.x, y: topInner.y, w: topInner.w, h: topInner.h }
        }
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
        `Limiter: ${limiterDisplayLabel(sim.limiter)} · TV=${(sim.tvHistory[sim.tvHistory.length - 1] ?? 0).toFixed(2)}`,
        PALETTE.purple
      );

      ctx.save();
      ctx.beginPath();
      ctx.rect(botInner.x, botInner.y, botInner.w, botInner.h);
      ctx.clip();

      const sl = computeSwebyLayout(botInner.x, botInner.y, botInner.w, botInner.h);
      const sPadL = 22;
      const sPadR = 8;
      const sPadT = 8;
      const sPadB = 14;
      const sPlotW = Math.max(20, sl.swebyW - sPadL - sPadR);
      const sPlotH = Math.max(16, sl.swebyH - sPadT - sPadB);
      const sx = (r: number) => sl.swebyX + sPadL + (clamp(r, 0, 3.0) / 3.0) * sPlotW;
      const sy = (phi: number) => sl.swebyY + sPadT + sPlotH - (clamp(phi, 0, 2.2) / 2.2) * sPlotH;

      // Sweby axes
      ctx.strokeStyle = PALETTE.line;
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(sx(0), sy(2.2));
      ctx.lineTo(sx(0), sy(0));
      ctx.lineTo(sx(3), sy(0));
      ctx.stroke();

      // Axis ticks (r=0..3 and phi=0..2)
      ctx.font = '500 8.5px ui-monospace, SFMono-Regular, Menlo, monospace';
      ctx.fillStyle = PALETTE.sub;
      ctx.textAlign = "center";
      ctx.textBaseline = "top";
      for (const rVal of [0, 1, 2, 3]) {
        ctx.fillText(rVal === 0 ? "r=0" : String(rVal), sx(rVal), sy(0) + 2);
      }
      ctx.textAlign = "right";
      ctx.textBaseline = "middle";
      for (const pVal of [0, 1, 2]) {
        ctx.fillText(String(pVal), sx(0) - 4, sy(pVal));
      }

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

      // Live dot + dashed projection on canvas φ(r) curve
      const livePhi = evaluateFluxLimiter(sim.swebyR, sim.limiter);
      drawDashedLeader(ctx, sx(sim.swebyR), sy(0), sx(sim.swebyR), sy(livePhi), PALETTE.purple);
      ctx.beginPath();
      ctx.arc(sx(sim.swebyR), sy(livePhi), 4.5, 0, Math.PI * 2);
      ctx.fillStyle = PALETTE.ink;
      ctx.fill();
      ctx.strokeStyle = PALETTE.white;
      ctx.lineWidth = 1.5;
      ctx.stroke();

      // Right (or stacked bottom): TV History Sparkline
      const tvBaseline =
        sim.pde === "linear"
          ? sim.uLinearInitTv
          : sim.pde === "burgers"
          ? sim.uBurgersInitTv
          : sim.sodInitTv;
      const maxTv = Math.max(tvBaseline * 1.3, 1.5, ...sim.tvHistory);
      const tvTitle = sim.pde === "sod" ? "TV(ρ) History" : "TV(u) History";
      const tvHeaderOffset = 20;
      const tvBoxY = sl.tvY + tvHeaderOffset;
      const tvBoxH = Math.max(18, sl.tvH - tvHeaderOffset - 2);
      const tvPadL = 26;
      const tvPlotX = sl.tvX + tvPadL;
      const tvPlotW = Math.max(16, sl.tvW - tvPadL - 4);
      const tvYOf = (tv: number) =>
        tvBoxY +
        tvBoxH -
        4 -
        (clamp(tv, 0, maxTv) / maxTv) * Math.max(8, tvBoxH - 8);

      drawPillLabel(ctx, humanizeCanvasLabel(tvTitle), sl.tvX + sl.tvW * 0.5, sl.tvY + 9, {
        color: PALETTE.sub,
        border: PALETTE.line,
        font: '600 9.5px ui-monospace, SFMono-Regular, Menlo, monospace',
        padX: 6,
        padY: 2,
        bounds: { x: sl.tvX, y: sl.tvY, w: sl.tvW, h: sl.tvH }
      });

      ctx.strokeStyle = PALETTE.line;
      ctx.lineWidth = 1;
      ctx.strokeRect(tvPlotX, tvBoxY, tvPlotW, tvBoxH);

      // Baseline dashed reference line (TV_0)
      const tvBaseY = tvYOf(tvBaseline);
      ctx.strokeStyle = PALETTE.mute;
      ctx.lineWidth = 1;
      ctx.setLineDash([4, 3]);
      ctx.beginPath();
      ctx.moveTo(tvPlotX, tvBaseY);
      ctx.lineTo(tvPlotX + tvPlotW, tvBaseY);
      ctx.stroke();
      ctx.setLineDash([]);

      // Y-ticks: 0 and maxTv.toFixed(1)
      ctx.font = "500 8px ui-monospace, monospace";
      ctx.fillStyle = PALETTE.sub;
      ctx.textAlign = "right";
      ctx.textBaseline = "middle";
      const yMaxTv = tvYOf(maxTv);
      const yZeroTv = tvYOf(0);
      ctx.fillText(maxTv.toFixed(1), tvPlotX - 4, yMaxTv);
      if (yZeroTv - yMaxTv >= 18) {
        ctx.fillText("0", tvPlotX - 4, yZeroTv);
      }

      ctx.beginPath();
      sim.tvHistory.forEach((tv, idx) => {
        const px = tvPlotX + 4 + (idx / Math.max(1, sim.tvHistory.length - 1)) * Math.max(8, tvPlotW - 8);
        const py = tvYOf(tv);
        if (idx === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      });
      ctx.strokeStyle =
        (sim.tvHistory[sim.tvHistory.length - 1] ?? 0) > tvBaseline + 0.1
          ? PALETTE.red
          : PALETTE.green;
      ctx.lineWidth = 2.2;
      ctx.stroke();
      ctx.restore();
    }

    for (const h of handles) {
      const hBounds =
        h.id === "waveProbe"
          ? { x: outer.x, y: outer.y, w: outer.w, h: topH }
          : { x: outer.x, y: botY, w: outer.w, h: botH };
      const topSafeY = h.id === "waveProbe" ? topInner.y + 24 : hBounds.y + 30;
      drawDragHandle(ctx, h, {
        hovered: state.hoveredHandle === h.id,
        active: state.activeHandle === h.id,
        accent: PALETTE.purple,
        bounds: hBounds,
        labelOffsetY: h.y - 26 < topSafeY ? 20 : -20
      });
    }
  },
  Inspector: Lab17Inspector
};
