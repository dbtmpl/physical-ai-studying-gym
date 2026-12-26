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
      id: "intro-1-dilemma",
      kicker: "Shock-Capturing Numerics",
      title: "The Moving-Front Dilemma: Ringing vs. Blurry Soup",
      body: "Imagine carrying a crisp puff of smoke or a sharp supersonic pressure front down a wind tunnel without losing its shape. When engineers divide that tunnel into finite computer cells, moving any sharp edge triggers an immediate numerical dilemma: formulas that keep corners razor-sharp tend to ring with fake ripples, while formulas that stay ripple-free smear crisp edges into blurry soup.\n\nOn screen right now, `120` 1D Finite-Volume cells carry **two test shapes** rightward at constant wave speed $a$, compared against the dashed exact profile: a flat-topped **square step** (on $x \\in [0.12, 0.34]$) that tests sharp jumps, and a **smooth Gaussian bump** (centered near $x = 0.65$) that tests whether smooth peaks keep their height. Watch the blue **1st Upwind** curve stay completely ripple-free while slowly rounding every sharp corner. Next, we see what happens when a centered stencil tries to stay sharper.",
      callout: "1st Upwind eliminates fake ripples completely, yet notice how its numerical smearing gently rounds both square corners and the peak.",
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
      body: "Slide 1 showed first-order upwinding gently blurring the square step. A tempting fix is to use a symmetric **Central** stencil (averaging left and right neighbors equally, or using centered-in-time **Lax-Wendroff**) to gain higher formal accuracy. Look at the red curve erupting on screen right now: those wild zigzags are **Gibbs dispersion** oscillations, a **purely numerical artifact** caused because a symmetric stencil listens equally to downstream cells the wave has not even reached yet.\n\nWhy are these fake ripples fatal in real aerospace CFD? When a shock simulation rings below zero pressure or zero density, the physical sound speed $c = \\sqrt{\\gamma p / \\rho}$ turns imaginary and crashes the entire solver on the next step. Only direction-aware stencils that respect which way waves travel can prevent this blowup. Next, we examine how far an explicit wave can safely step in one tick.",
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
      body: "Slide 2 showed why symmetric stencils fail on traveling waves. Because this wave moves strictly left to right ($a > 0$), **1st-order Upwind** looks only upstream: it sets the flow rate (**flux**) crossing wall $i + 1/2$ (between cell $i$ and cell $i+1$) strictly from upstream cell $i$, modeling each cell as a flat constant bar. That simple rule eliminates dispersion ringing completely, provided the timestep $\\Delta t$ is small enough.\n\nIn one explicit update of duration $\\Delta t$, the real wave travels distance $a\\,\\Delta t$. Dividing that travel distance by grid cell width $\\Delta x$ gives the dimensionless **Courant number** $\\text{CFL} = a\\,\\Delta t / \\Delta x$, which counts how many cells the wave crosses per step. Keeping $\\text{CFL} \\le 1$ guarantees the true wave stays inside the one-cell neighbor stencil; exceeding `1` lets physics leapfrog past the stencil and triggers instant numerical blowup. Next, we ask whether any fixed linear rule can be both sharp and ripple-free.",
      callout: "Keeping CFL at or below 1 ensures the real wave never outruns the one-cell upwind stencil during an explicit step.",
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
      body: "Slides 1 through 3 exposed a painful choice: flat first-order upwinding smears sharp corners, while centered second-order rules ring violently. To measure ringing mathematically, engineers track **Total Variation** $\\text{TV}(u) = \\sum |u_{i+1} - u_i|$, which simply sums every vertical step up or down across the entire wave profile. On the new bottom-right **TV(u) History** sparkline, a flat green trace confirms zero new ripples, whereas a climbing red trace exposes fake oscillations.\n\nTo stay sharper than flat bars, **MUSCL** (Monotonic Upstream-Centered Schemes for Conservation Laws) tilts each cell into a **2nd-order** linear ramp. Yet **Godunov's theorem** proves a startling barrier: NO fixed *linear* scheme above first order can guarantee non-increasing Total Variation near jumps. To beat Godunov's theorem, solvers must become *nonlinear* and adapt their cell slopes locally, which we visualize next.",
      callout: "Godunov's barrier forces shock-capturing solvers to adapt slopes nonlinearly so Total Variation never increases.",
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
      body: "Slide 4 explained why shock-capturing schemes must switch slopes nonlinearly to dodge Godunov's linear barrier. **MUSCL-TVD** inspects the local **slope ratio** $r = (u_i - u_{i-1}) / (u_{i+1} - u_i)$, which compares the backward difference to the forward difference at cell $i$. On a smooth ramp, neighboring slopes match so $r \\approx 1$; right at a sharp peak or valley (an **extremum**), the slope flips sign so $r \\le 0$.\n\nA nonlinear **flux limiter** $\\phi(r)$ then dials each cell's ramp height according to $r$. On the bottom-left **Sweby diagram**, the green shaded polygon marks the exact mathematical zone ($0 \\le \\phi(r) \\le \\min(2r, 2)$) that guarantees **Total Variation Diminishing (TVD)** stability while staying second-order on smooth waves. Inside that safe zone, cautious **Minmod** hugs the bottom edge, balanced **van Leer** curves cleanly through the middle, and compressive **Superbee** hugs the top edge for crisp steps. Next, we apply these tools to real nonlinear gas shocks.",
      callout: "At any peak or trough (r <= 0), every TVD limiter drops phi(r) to 0 (safe 1st Upwind), while smooth slopes keep 2nd-order crispness.",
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
      body: "Slides 1 through 5 carried test shapes at one fixed speed $a$. Real compressible gas moves nonlinearly: in **inviscid Burgers** flow ($f(u) = \\frac{1}{2}u^2$), taller faster fluid crests catch slower fluid ahead and steepen into true physical shocks. Pushing to full gas dynamics, screen right now shows the classic **1D Euler Sod shock tube** in air (heat-capacity ratio $\\gamma = 1.4$), where bursting a thin **diaphragm** at $x = 0.5$ separates high-pressure left gas from low-pressure right gas.\n\nPopping that diaphragm launches three distinct real waves: a smooth left-moving **rarefaction fan** (expansion), a middle **contact discontinuity** where blue density $\\rho$ drops sharply while orange pressure $p$ and purple speed $u$ stay flat, and a crisp right-moving **shock front** where all three jump. Conservative MUSCL-TVD tracks every dashed exact curve while holding global Mass and Energy Drift near `10⁻¹⁴`. Next, you take the controls to tame central blowup yourself.",
      callout: "Solid curves (blue density, orange pressure, purple velocity) lock cleanly onto the dashed exact three-wave Riemann solution.",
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
        "Now let us test the advection instability from Slides 2 and 3 live on `120` cells solving $u_t + a u_x = 0$ with rightward speed $a > 0$. Right now, symmetric **Central** differencing is active, polling downstream cells the wave has not reached yet and exploding into red Gibbs ripples that drive **Total Variation** $\\text{TV}(u)$ skyward.\n\nChoose a direction-aware first-order scheme that reads cell-face fluxes strictly from the oncoming upstream side while keeping the explicit step inside its single-cell stability envelope, so fake ripples vanish and Total Variation stays non-increasing. After stabilizing the wave, feel free to push the Courant number past the stability cliff to watch domain-of-dependence blowup firsthand.",
      tryPrompt:
        "Stabilize the ringing linear wave using a direction-aware first-order scheme inside its explicit stability limit so Total Variation stops climbing.",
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
          "Eliminate the central dispersion blowup by selecting a stable first-order upstream scheme whose Total Variation stays non-increasing.",
        hint: "Replace the symmetric Central stencil with 1st Upwind while keeping the Courant number inside the one-cell-per-step explicit limit.",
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
        "You just restored causal wave propagation. Pure advection carries information strictly downstream along characteristics, so explicit symmetric central differences destabilize unconditionally for any timestep. Reading face fluxes strictly from the upstream neighbor honors the physical domain of dependence whenever $\\text{CFL} \\le 1$, suppressing all ripples at the cost of gentle first-order numerical smearing.",
      takeaway:
        "Explicit central advection destabilizes unconditionally, whereas first-order upwinding stays monotone for $\\text{CFL} \\le 1$.",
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
          body: "Step 1 carried every part of the wave at one constant speed $a$, so shapes never steepened on their own. Now we switch to **inviscid Burgers** flow, $u_t + (\\frac{1}{2}u^2)_x = 0$, the simplest nonlinear conservation law where local wave speed equals wave height $u$ itself. High fast fluid on the left overtakes slow low fluid on the right and naturally piles up into a true physical shock wave.\n\nWatch the updated color meaning on screen: **blue** is a conservative Finite-Volume solver balancing face fluxes $f(u) = \\frac{1}{2}u^2$, **dashed black** marks the exact physical **Rankine-Hugoniot** shock position moving at speed $s = (u_L + u_R)/2 = 0.70$, and **red** is a **non-conservative** finite difference ($u\\,u_x$) that visibly lags behind reality. Next, we diagnose why.",
          callout: "Dashed black marks the exact Rankine-Hugoniot front at speed s = (uL + uR)/2 = 0.70, while red non-conservative differencing falls behind.",
          presetPatch: { pde: "burgers", scheme: "upwind", limiter: "vanleer", cfl: 0.65 },
          visibleLayers: ["wave"],
          focusHandles: [],
          hudIndices: [0, 1, 3],
          autoPlay: true,
          camera: { scale: 1.10, nx: 0.52, ny: 0.48 }
        }
      ],
      body:
        "Across a sharp Burgers shock jumping from left state $u_L = 1.2$ down to right state $u_R = 0.2$, calculus chain-rule identities ($(\\frac{1}{2}u^2)_x = u\\,u_x$) silently break down because $u$ is no longer differentiable at the cliff. Compare the two moving curves against the dashed exact shock line on screen: the blue **Conservative** FVM shock stays glued to the true Rankine-Hugoniot speed $s = (u_L + u_R)/2 = 0.70$, whereas the red **Non-Conservative** $u\\,u_x$ shock falls steadily behind.\n\nSlide the **Wave Probe** across both fronts or switch discretization schemes to verify that this speed error is a deep mathematical flaw of non-conservative differencing rather than mere grid coarseness, then answer the check.",
      tryPrompt:
        "Track the blue Conservative shock against the dashed exact Rankine-Hugoniot line while watching the red Non-Conservative front lag behind, then answer the check.",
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
          "A student replaces conservative flux differences $(\\frac{1}{2}u^2)_x$ with the algebraically equivalent smooth form $u\\,u_x$ in a 1D Burgers solver. Even as the mesh is refined, the simulated shock moves noticeably slower than exact speed $s = \\frac{1}{2}(u_L + u_R)$. Why?",
        options: [
          "Across a discontinuous jump, non-conservative differences fail to telescope shared face fluxes and therefore converge to the wrong weak-solution shock speed.",
          "Non-conservative schemes violate the ideal gas law by driving temperature below absolute zero.",
          "Conservative FVM artificially pins every shock wave at zero speed regardless of $u_L$ and $u_R$.",
          "Writing $u\\,u_x$ doubles the Courant number automatically so the solver runs at $\\text{CFL} = 2.0$."
        ],
        correctIndex: 0,
        hint: "Recall what the Lax-Wendroff theorem requires for a discrete solver to satisfy the Rankine-Hugoniot jump condition across a discontinuity.",
        explanation:
          "Chain-rule equivalence holds only for smooth functions. Across a shock jump, the Lax-Wendroff theorem shows that only consistent **conservative** flux-telescoping schemes converge to weak solutions obeying the exact Rankine-Hugoniot speed $s = [f(u_R)-f(u_L)]/(u_R-u_L) = \\frac{1}{2}(u_L + u_R)$."
      },
      whyExplanation:
        "You just saw why discrete flux conservation from Lab 1.6 becomes a matter of life and death for shock waves. Across a discontinuity, smooth product rules fail and non-conservative $u\\,u_x$ leaks momentum across the shock front, locking onto the wrong propagation speed even on ultra-fine meshes. Conservative FVM telescopes $f(u) = \\frac{1}{2}u^2$ cleanly across every interior wall to hit the exact Rankine-Hugoniot speed.",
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
          body: "Step 1 showed that first-order upwinding stays ripple-free by smearing crisp corners, while centered second-order **Lax-Wendroff** rings near jumps. **Godunov's theorem** proves no fixed linear rule above first order can avoid ringing at discontinuities. Returning to linear advection of the square step and smooth bump, we now activate **MUSCL-TVD** and reveal the **Sweby limiter diagram** (bottom left) alongside **TV(u) History** (bottom right).\n\nAt every cell, MUSCL measures the **slope ratio** $r = (u_i - u_{i-1})/(u_{i+1} - u_i)$ and multiplies the reconstructed ramp by a nonlinear **flux limiter** $\\phi(r)$ inside Sweby's green safe polygon: $\\phi(r) = 0$ at sharp peaks ($r \\le 0$) to prevent ripples, and second-order on smooth ramps ($r \\approx 1$). Next, you will compare cautious and compressive limiters firsthand.",
          callout: "Minmod hugs the cautious bottom edge, van Leer tracks the balanced middle, and Superbee rides the sharp upper TVD boundary.",
          presetPatch: { pde: "linear", scheme: "muscl_tvd", limiter: "vanleer", cfl: 0.7 },
          visibleLayers: ["wave", "sweby"],
          focusHandles: [],
          hudIndices: [0, 1],
          autoPlay: true,
          camera: { scale: 1.0, nx: 0.50, ny: 0.50 }
        }
      ],
      body:
        "Right now, **MUSCL-TVD** is running with **Minmod**, the most cautious slope limiter sitting along the lower edge of Sweby's green TVD polygon. Notice that while Total Variation stays strictly flat (zero Gibbs overshoot), Minmod still clips the smooth Gaussian peak slightly and gently rounds the corners of the square step.\n\nUpgrade the active **TVD Flux Limiter** from this cautious lower-bound choice to a sharper nonlinear limiter inside Sweby's green zone so the square step stays crisp without breaking $\\text{TV}(u^{n+1}) \\le \\text{TV}(u^n)$. Drag the **Slope r** cursor along the Sweby diagram to inspect how each limiter smoothly dials down $\\phi(r)$ toward zero near extrema.",
      tryPrompt:
        "Upgrade the TVD Flux Limiter from the most diffusive lower-bound option to a sharper nonlinear limiter inside Sweby's zone, and slide Slope r to compare their curves.",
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
          "Replace the cautious lower-bound TVD limiter with a sharper nonlinear limiter inside Sweby's admissible region to crisp up the square step without creating Gibbs ripples.",
        hint: "Stay in the MUSCL-TVD scheme and switch away from Minmod to either the balanced middle curve or the compressive upper curve in the TVD Flux Limiter control.",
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
        "You just saw nonlinear slope limiting sidestep Godunov's linear barrier cleanly. Moving upward inside Sweby's green polygon lets cells retain steeper linear ramps across smooth regions and sharp jumps while still dropping $\\phi(r)$ to zero whenever $r \\le 0$ at an extremum. That balances crisp shock capture against flat, non-increasing Total Variation, with van Leer favoring smooth bumps and Superbee favoring razor-sharp steps.",
      takeaway:
        "Nonlinear TVD flux limiters drop to first-order upwinding at extrema while preserving second-order sharpness inside Sweby's safe region.",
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
          body: "Step 3 equipped our 120-cell solver with nonlinear MUSCL-TVD limiters on a single scalar variable $u$. Real compressible aerodynamics couples **three conservation laws** simultaneously in air ($\\gamma = 1.4$): mass density $\\rho$, momentum $\\rho u$, and total energy $E$. At every cell interface, the solver resolves the jump between left and right states using a **Rusanov** Riemann flux, which averages the two physical fluxes and adds just enough wave-speed damping $\\frac{1}{2}s_{\\max}(\\mathbf{U}_R - \\mathbf{U}_L)$ to stabilize shocks.\n\nBursting the high-pressure **diaphragm** at $x = 0.5$ spawns the classic three-wave **Sod Riemann fan** while conservative telescoping holds global Mass Drift and Energy Drift near `10⁻¹⁴`. Next, you will probe across all three waves yourself.",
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
        "We are now watching the live **1D Euler Sod shock tube**, where blue density $\\rho$, orange pressure $p$, and purple velocity $u$ evolve from a burst diaphragm in air ($\\gamma = 1.4$). Read the three physical waves from left to right against the dashed exact Riemann solution: a smooth leftward **rarefaction fan**, a middle **contact discontinuity** where blue density drops abruptly while orange pressure and purple speed stay completely flat, and a crisp rightward **shock front** where all three variables jump together.\n\nDrag the **Wave Probe** rightward across the middle contact discontinuity into the leading shock-wave region (or substantially adjust the Courant stability factor) to verify that conservative MUSCL-TVD matches exact theory while holding Mass and Energy Drift near machine zero.",
      tryPrompt:
        "Slide the Wave Probe rightward past the middle contact jump into the leading shock region (or vary the Courant number noticeably) to audit all three Euler waves.",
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
          "Inspect the leading shock front past the middle contact discontinuity with the Wave Probe (or substantially shift the Courant number) to verify three-wave Riemann accuracy.",
        hint: "Pull the Wave Probe handle rightward past the center density drop into the right-hand shock jump, or slide the Courant Number well away from its starting value.",
        check: (sim, params) =>
          sim.probeX >= 0.68 || Math.abs(Number(params.cfl ?? 0.6) - 0.6) >= 0.15,
        progressText: (sim, params) =>
          `Probe x = ${sim.probeX.toFixed(2)} · CFL = ${Number(params.cfl ?? 0.6).toFixed(2)} · Scheme: ${schemeDisplayLabel(sim.scheme)}`
      },
      whyExplanation:
        "You just audited a complete compressible Euler shock-tube benchmark combining every tool from this lab. Popping the diaphragm excites three characteristic acoustic and material wave families simultaneously: a smooth expansion fan, a constant-pressure contact slip in density, and a compressive shock front. Pairing MUSCL-TVD reconstruction with conservative Rusanov fluxes captures all three cleanly while conserving total mass and energy to machine precision.",
      takeaway:
        "Conservative MUSCL-TVD Euler solvers capture rarefaction fans, contact discontinuities, and shocks sharply while holding mass and energy drift near machine zero.",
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
      title: "Physical Meaning of CFL <= 1",
      question:
        "An explicit 1D upwind advection solver uses grid spacing $\\Delta x$ and wave speed $a$. What breaks physically and numerically when you raise the timestep so that $\\text{CFL} = a\\,\\Delta t / \\Delta x$ exceeds `1.0`?",
      options: [
        "The physical wave automatically slows down to match grid spacing $\\Delta x$ without error.",
        "In one timestep, the true wave travels farther than one cell width, outrunning the one-cell stencil and triggering exponential blowup.",
        "Total Variation $\\text{TV}(u)$ drops smoothly to zero in a single step.",
        "Numerical smearing vanishes while formal accuracy jumps to fourth order."
      ],
      correctIndex: 1,
      hint: "Compare the physical distance $a\\,\\Delta t$ covered in one step against the width $\\Delta x$ of the neighbor stencil.",
      explanation:
        "Explicit nearest-neighbor stencils can only pull information from one cell upstream per step. When $\\text{CFL} = a\\,\\Delta t / \\Delta x > 1$, the true characteristic domain of dependence lies outside that numerical stencil, violating the Courant-Friedrichs-Lewy condition and causing immediate instability.",
      presetPatch: { pde: "linear", scheme: "upwind", limiter: "minmod", cfl: 1.15 },
      visibleLayers: ["wave"],
      hudIndices: [0, 1, 2]
    },
    {
      id: "lab17-q2-godunov-theorem",
      title: "What Godunov's Theorem Forbids",
      question:
        "Why do production supersonic CFD codes rely on nonlinear TVD flux limiters (such as van Leer or Superbee) rather than a fixed linear second-order stencil?",
      options: [
        "Fixed linear stencils cannot be evaluated on standard IEEE floating-point processors.",
        "Nonlinear limiters deliberately drive spatial accuracy down to zero everywhere in the domain.",
        "Godunov's theorem proves no linear scheme above first order can remain monotone (oscillation-free) across sharp discontinuities.",
        "Linear stencils fail to preserve even a constant uniform flow $u(x) = 1$."
      ],
      correctIndex: 2,
      hint: "Think about the fundamental conflict observed between crisp Lax-Wendroff ringing and smooth 1st-order upwind blurring.",
      explanation:
        "Godunov proved that any linear advection scheme guaranteed never to create new peaks or valleys is at most first-order accurate. Nonlinear TVD limiters adapt to local slope ratio $r$, reverting to safe first-order upwinding at extrema while staying second-order across smooth regions.",
      presetPatch: { pde: "linear", scheme: "muscl_tvd", limiter: "vanleer", cfl: 0.7 },
      visibleLayers: ["wave", "sweby"],
      hudIndices: [0, 1]
    },
    {
      id: "lab17-q3-burgers-rh",
      title: "Rankine-Hugoniot Burgers Shock Speed",
      question:
        "In 1D inviscid Burgers flow with flux $f(u) = \\frac{1}{2}u^2$, a shock separates upstream state $u_L = 1.2$ from downstream state $u_R = 0.2$. What exact shock speed $s$ does a conservative FVM solver converge to?",
      options: [
        "$s = 0.20$, matching the slower downstream state $u_R$.",
        "$s = 1.20$, matching the faster upstream state $u_L$.",
        "$s = 1.00$, equal to the jump amplitude $u_L - u_R$.",
        "$s = 0.70$, equal to the Rankine-Hugoniot average $\\frac{1}{2}(u_L + u_R)$."
      ],
      correctIndex: 3,
      hint: "Compute the Rankine-Hugoniot flux-jump ratio $s = [f(u_R) - f(u_L)] / (u_R - u_L)$ for $f(u) = \\frac{1}{2}u^2$.",
      explanation:
        "Factoring $f(u_R) - f(u_L) = \\frac{1}{2}(u_R - u_L)(u_R + u_L)$ cancels $(u_R - u_L)$, leaving $s = (u_L + u_R)/2 = (1.2 + 0.2)/2 = 0.70$. Only conservative flux telescoping preserves this exact speed across the jump.",
      presetPatch: { pde: "burgers", scheme: "muscl_tvd", limiter: "superbee", cfl: 0.65 },
      visibleLayers: ["wave"],
      hudIndices: [0, 1, 3]
    },
    {
      id: "lab17-q4-sod-contact",
      title: "Distinguishing a Contact Discontinuity From a Shock",
      question:
        "While inspecting a 1D Euler Sod shock tube right after the diaphragm bursts, how can you distinguish the middle contact discontinuity from the leading right-moving shock wave?",
      options: [
        "Across a contact discontinuity, density $\\rho$ jumps abruptly while pressure $p$ and velocity $u$ stay continuous; across a shock, all three jump together.",
        "Across a contact discontinuity, pressure jumps by tenfold while density stays completely flat.",
        "A contact discontinuity travels backward toward the left wall faster than the speed of sound.",
        "A shock wave gradually spreads into a wide smooth ramp while a contact stays pinned at $x = 0$."
      ],
      correctIndex: 0,
      hint: "Compare the blue density curve against the orange pressure and purple velocity curves right in the middle of the Sod tube.",
      explanation:
        "A contact discontinuity is the material interface between originally left and originally right gas moving together at shared velocity $u$ and balanced pressure $p$, so only density $\\rho$ (and temperature) jumps. Across a compressive shock wave, $\\rho$, $u$, and $p$ all jump discontinuously.",
      presetPatch: { pde: "sod", scheme: "muscl_tvd", limiter: "vanleer", cfl: 0.6 },
      visibleLayers: ["wave"],
      hudIndices: [0, 1]
    },
    {
      id: "lab17-q5-sweby-limiters",
      title: "Minmod vs Superbee Tradeoff",
      question:
        "Both Minmod and Superbee lie strictly inside Sweby's second-order TVD polygon. How does switching from Minmod to Superbee change a moving square step and smooth bump?",
      options: [
        "Minmod creates violent Gibbs overshoot while Superbee smears the square step completely flat.",
        "Minmod hugs the cautious lower TVD edge (more smearing), whereas Superbee rides the compressive upper TVD edge to keep square steps razor-sharp without violating TVD.",
        "Superbee removes the $\\text{CFL} \\le 1$ stability limit completely.",
        "Both limiters output identical $\\phi(r)$ values whenever $r > 0$."
      ],
      correctIndex: 1,
      hint: "Compare the height of the Minmod curve (bottom border of the green Sweby polygon) against the Superbee curve (top border).",
      explanation:
        "Minmod selects the smallest-magnitude slope among neighbors, maximizing robustness at the price of extra diffusion. Superbee selects the largest slope still permitted inside Sweby's TVD bound, sharpening square jumps dramatically (though occasionally squaring off smooth peaks).",
      presetPatch: { pde: "linear", scheme: "muscl_tvd", limiter: "superbee", cfl: 0.7 },
      visibleLayers: ["wave", "sweby"],
      hudIndices: [0, 1]
    }
  ],
  diveDeeper: [
    {
      id: "dd-lab17-intro-1",
      slideId: "intro-1-dilemma",
      title: "Modified Equation & Artificial Numerical Diffusion",
      category: "theory",
      formula:
        "u_t + a u_x = \\nu_{\\text{num}} u_{xx} + \\mathcal{O}(\\Delta x^2), \\qquad \\nu_{\\text{num}} = \\frac{a\\Delta x}{2}(1 - \\text{CFL})",
      markdown:
        "Taylor-expanding the 1st-order upwind update reveals that it actually solves an advection-diffusion equation with artificial viscosity $\\nu_{\\text{num}} = \\frac{a\\Delta x}{2}(1 - \\text{CFL})$ [@leveque2002]. That positive diffusion explains why 1st Upwind never rings with ripples, yet smears square corners and damps smooth Gaussian peaks unless $\\text{CFL} = 1$ exactly.",
      citations: ["leveque2002"]
    },
    {
      id: "dd-lab17-intro-2",
      slideId: "intro-2-central-gibbs",
      title: "Von Neumann Amplification Factor for Explicit Central Advection",
      category: "theory",
      formula:
        "G(\\theta) = 1 - i\\,\\text{CFL}\\sin\\theta \\implies |G(\\theta)|^2 = 1 + \\text{CFL}^2\\sin^2\\theta > 1",
      markdown:
        "Substituting a Fourier mode $e^{ikx}$ into explicit Forward-Time Central-Space (FTCS) advection yields an amplification factor whose magnitude strictly exceeds `1` for every nonzero Courant number [@leveque2002; @ferziger2020]. Even Lax-Wendroff, which stabilizes $|G| \\le 1$, introduces third-order dispersive phase errors ($u_{xxx}$) that lag short wavelengths behind jumps and spawn Gibbs ringing.",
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
        "When $0 \\le \\text{CFL} \\le 1$, the 1st-order upwind update is a pure convex combination of $u_i^n$ and $u_{i-1}^n$, with both weights nonnegative and summing to `1` [@leveque2002]. By the discrete maximum principle, $u_i^{n+1}$ can never overshoot the local max or undershoot the local min. Pushing $\\text{CFL} > 1$ turns $(1 - \\text{CFL})$ negative and breaks monotonicity immediately.",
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
        "Godunov proved in 1959 that any linear constant-coefficient scheme preserving monotonicity requires nonnegative stencil weights $c_k \\ge 0$, which mathematically caps spatial accuracy at first order [@leveque2002]. Harten's Total Variation Diminishing framework relaxes linearity by letting stencil coefficients depend nonlinearly on local solution gradients, unlocking second-order accuracy away from extrema.",
      citations: ["leveque2002"]
    },
    {
      id: "dd-lab17-intro-5",
      slideId: "intro-5-sweby",
      title: "Sweby's Admissible Polygon & Classic Limiter Formulas",
      category: "theory",
      formula:
        "\\phi_{\\text{mm}}(r) = \\max(0, \\min(1, r)), \\quad \\phi_{\\text{vL}}(r) = \\frac{r+|r|}{1+|r|}, \\quad \\phi_{\\text{sb}}(r) = \\max\\big(0, \\min(2r,1), \\min(r,2)\\big)",
      markdown:
        "Sweby characterized all second-order TVD flux limiters as curves passing through $(1, 1)$ inside the polygon $0 \\le \\phi(r) \\le \\min(2r, 2)$ and $\\phi(r) = 0$ for $r \\le 0$ [@leveque2002]. Minmod traces the lower edge, smooth van Leer curves through the middle while preserving symmetry $\\phi(r)/r = \\phi(1/r)$, and Superbee rides the compressive upper envelope.",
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
        "The 1D Euler equations form a strictly hyperbolic system with three real characteristic wave speeds: two genuinely nonlinear acoustic fields ($u \\pm c$) that form shocks or rarefaction fans, and one linearly degenerate entropy/contact field ($u$) across which pressure and velocity stay invariant while density jumps [@anderson2010; @leveque2002]. Every Sod tube test excites all three eigenfields simultaneously.",
      citations: ["anderson2010", "leveque2002"]
    },
    {
      id: "dd-lab17-step-1",
      slideId: "upwinding-cfl",
      title: "CFL Condition for General Nonlinear Hyperbolic PDEs",
      category: "systems",
      formula:
        "\\Delta t \\le \\text{CFL}_{\\max}\\,\\frac{\\Delta x}{\\max_i (|u_i| + c_i)}",
      markdown:
        "In linear advection the speed $a$ is fixed, but in nonlinear Burgers or Euler gas dynamics the fastest signal speed changes every step and every cell [@leveque2002]. Production explicit CFD codes therefore scan the entire mesh each tick to compute the global maximum wave speed $\\max_i(|u_i| + c_i)$ and adapt $\\Delta t$ dynamically so $\\text{CFL}$ stays safely below `1`.",
      citations: ["leveque2002", "ferziger2020"]
    },
    {
      id: "dd-lab17-bridge-2",
      slideId: "bridge-linear-to-burgers",
      title: "Characteristic Steepening & Shock Formation Time",
      category: "theory",
      formula:
        "\\frac{dx}{dt} = u \\implies t_{\\text{break}} = \\frac{-1}{\\min_x u_0'(x)}",
      markdown:
        "Along characteristics of inviscid Burgers flow, $u$ stays constant while moving at speed $u$ itself [@leveque2002]. Wherever the initial profile slopes downward ($u_0'(x) < 0$), faster upstream characteristics inevitably catch slower downstream ones in finite time $t_{\\text{break}}$, destroying classical smooth derivatives and forcing weak integral solutions.",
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
        "The Lax-Wendroff theorem guarantees that if a **consistent, conservative** numerical scheme converges as $\\Delta x \\to 0$, its limit is guaranteed to be a weak solution obeying the Rankine-Hugoniot jump condition [@leveque2002]. Non-conservative finite differences violate discrete flux telescoping and converge to false shock speeds regardless of mesh resolution [@ferziger2020].",
      citations: ["leveque2002", "ferziger2020"]
    },
    {
      id: "dd-lab17-bridge-3",
      slideId: "bridge-upwind-to-tvd",
      title: "Piecewise-Linear MUSCL Interface Reconstruction",
      category: "architecture",
      formula:
        "u_{i+1/2}^L = u_i + \\frac{1}{2}\\phi(r_i)(u_{i+1} - u_i), \\qquad r_i = \\frac{u_i - u_{i-1}}{u_{i+1} - u_i}",
      markdown:
        "Instead of taking cell averages $u_i$ directly to cell walls, van Leer's **MUSCL** approach reconstructs limited left and right states $(u_{i+1/2}^L, u_{i+1/2}^R)$ at every face [@leveque2002]. Because limiting operates on local slope ratios before calling the Riemann flux, MUSCL preserves exact discrete conservation while lifting smooth-region accuracy to second order.",
      citations: ["leveque2002"]
    },
    {
      id: "dd-lab17-step-3",
      slideId: "godunov-limiters",
      title: "Total Variation Diminishing (TVD) & Clipping at Smooth Extrema",
      category: "theory",
      formula:
        "TV(u^n) = \\sum_{i}|u_{i+1}^n - u_i^n|, \\qquad TV(u^{n+1}) \\le TV(u^n) \\iff 0 \\le \\phi(r) \\le \\min(2r, 2)",
      markdown:
        "Harten's theorem proves that keeping Total Variation non-increasing forbids any new spurious oscillations from forming [@leveque2002]. One subtle side effect is that every strict TVD limiter sets $\\phi(r) = 0$ at smooth peaks too ($r < 0$), clipping smooth extrema slightly to first order. High-order WENO schemes relax strict TVD slightly to preserve smooth peaks at fifth order.",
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
        "Limiting conserved total energy $E$ directly across a contact discontinuity can introduce slight pressure wiggles because $E$ jumps while $p$ is flat [@leveque2002; @anderson2010]. Reconstructing primitive variables $(\\rho, u, p)$ (or local characteristic projections) keeps pressure flat across contacts and prevents unphysical negative pressures near strong rarefactions.",
      citations: ["anderson2010", "leveque2002"]
    },
    {
      id: "dd-lab17-step-4",
      slideId: "sod-euler-waves",
      title: "MUSCL-Hancock Predictor & Rusanov Riemann Flux",
      category: "architecture",
      formula:
        "\\mathbf{F}_{i+1/2} = \\frac{1}{2}\\left(\\mathbf{F}(\\mathbf{U}_L) + \\mathbf{F}(\\mathbf{U}_R)\\right) - \\frac{1}{2}s_{\\max}(\\mathbf{U}_R - \\mathbf{U}_L), \\quad s_{\\max} = \\max(|u_L|+c_L, |u_R|+c_R)",
      markdown:
        "In the 1D Sod shock tube ($\\gamma = 1.4$), advancing limited face states by a half-step predictor before evaluating the local Lax-Friedrichs (Rusanov) flux achieves second-order accuracy in both space and time [@anderson2010; @leveque2002]. Because every internal face sends one shared flux vector $\\mathbf{F}_{i+1/2}$, total mass, momentum, and energy are conserved to floating-point machine precision.",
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
