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
      body: "Simulating a sharp moving edge (a supersonic shock wave or a crisp smoke front) on a grid of finite cells faces an immediate trap: recipes that stay sharp near jumps tend to ring with fake ripples, while recipes that stay smooth smear corners into mush. On screen right now, 120 finite-volume cells carry **two test shapes** rightward at constant speed `a` (dashed exact curve): a **square step** (`x ∈ [0.12, 0.34]`) that stress-tests sharp jumps, and a **smooth Gaussian bump** (`x = 0.65`) that checks whether smooth peaks stay tall.",
      callout: "Watch how well 1st Upwind carries the two shapes: zero ripples, yet notice how the square corners and Gaussian peak gently round off.",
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
      body: "Why not use a symmetric centered stencil (or centered-in-time **Lax-Wendroff**) to keep corners sharp? Look at the red curve on screen right now: symmetric Central differencing listens equally to downstream cells the wave has not reached yet, scrambling ripple speeds into violent **Gibbs dispersion** oscillations! In real compressible CFD, undershoots below zero pressure crash the solver immediately because sound speed `c = √(γ p / ρ)` turns imaginary.",
      callout: "Red Gibbs wiggles are purely numerical artifacts, never real physics. Only upstream-biased stencils respect wave direction.",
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
      body: "Since the wave moves left to right (`a > 0`), **1st-order Upwind** sets the flux at face `i+1/2` (between cell `i` and `i+1`) strictly from the upstream cell `i`, treating each cell as a flat **1st-order** constant bar. In one explicit time step `Δt`, the true wave advances distance `a Δt`. The dimensionless Courant number `CFL = a Δt / Δx` measures how many cells it crosses per step; keeping `CFL ≤ 1` guarantees the true wave stays inside the one-cell stencil.",
      callout: "Pushing CFL > 1 lets the real wave leapfrog past adjacent cells in a single update, triggering instant instability.",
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
      body: "How do solvers prove they never invent fake peaks? **Total Variation** `TV(u) = Σ |u_{i+1} − u_i|` sums every vertical step across the wave, plotted live on the bottom-right **TV(u) History** sparkline (flat green = zero new ripples; climbing red = fake oscillations). To beat 1st-order smearing, **MUSCL** (Monotonic Upstream-Centered Schemes for Conservation Laws) tilts each cell into a **2nd-order** linear ramp, yet **Godunov's theorem** proves NO fixed *linear* scheme above 1st order can avoid ringing near jumps.",
      callout: "Godunov's theorem forces shock-capturing solvers to become nonlinear, adapting slopes locally to keep TV(u) non-increasing.",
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
      body: "To dodge Godunov's barrier, **MUSCL-TVD** inspects the **slope ratio** `r = (u_i − u_{i−1}) / (u_{i+1} − u_i)` (`r ≈ 1` on smooth hills, `r ≤ 0` at sharp **extrema** like peaks or valleys) and scales cell slopes by a nonlinear **flux limiter `φ(r)`**. Inside Sweby's green safe polygon on the bottom left (`0 ≤ φ(r) ≤ min(2r, 2)`), cautious **Minmod** hugs the bottom bound, balanced **van Leer** rides the middle, and compressive **Superbee** hugs the top bound to sharpen steps.",
      callout: "At any extremum (r ≤ 0), φ(r) drops to 0 (safe 1st Upwind), while smooth slopes keep 2nd-order accuracy.",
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
      body: "Real gas moves nonlinearly: in **inviscid Burgers** flow (`f(u) = ½u²`), tall fast crests overtake slow gas ahead to form true shocks. In the full **1D Euler Sod Riemann problem**, popping a thin **diaphragm** at `x = 0.5` inside air (heat-capacity ratio `γ = 1.4`) spawns three real waves: a left **rarefaction fan**, a middle **contact discontinuity** (density `ρ` jumps while pressure `p` and speed `u` stay flat), and a sharp right **shock**. Conservative flux telescoping holds Mass and Energy Drift near `10⁻¹⁴`.",
      callout: "Solid curves (density ρ blue, pressure p orange, speed u purple) lock onto the dashed exact Riemann solution.",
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
        "Starting with 1D linear advection `u_t + a u_x = 0` (`a > 0`), symmetric Central differencing listens downstream where the wave has not arrived yet, launching wild red Gibbs ripples. Switching to **1st Upwind** sets each cell interface flux `F_{i+1/2} = a u_i` strictly from the upstream cell `i`, keeping Total Variation `TV(u)` flat whenever `CFL = a Δt / Δx ≤ 1`. Switch to **1st Upwind** first to stabilize the wave.",
      tryPrompt:
        "Switch **Discretization Scheme** from `Central` to **1st Upwind** (`CFL ≤ 1.0`) to complete the goal; afterwards nudge `CFL > 1.0` briefly to watch blowup.",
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
          "Switch Discretization Scheme to **1st Upwind** with `CFL ≤ 1.0` to halt central dispersion blowup (then optionally test `CFL > 1.0`).",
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
        "Advection carries information strictly downstream, so symmetric central differences listen ahead of the wave and destabilize unconditionally. Upwinding looks into the oncoming stream, keeping explicit updates stable for CFL ≤ 1 at the cost of gentle numerical smearing.",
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
      bridgePages: [
        {
          id: "bridge-linear-to-burgers",
          kicker: "Concept Bridge",
          title: "From Constant Speed a to Nonlinear Burgers Shocks",
          body: "Step 1 advected every crest and trough at one fixed speed `a`. Now switch to **inviscid Burgers** (`u_t + (½u²)_x = 0`), where wave speed equals height `u` itself: tall fast crests catch slow low gas ahead and steepen into a true shock. Note the new color key on screen: **red** now marks a **non-conservative** finite difference (`u·u_x`) propagating at the **wrong shock speed**, rather than Gibbs blowup.",
          callout: "Dashed black marks the exact Rankine-Hugoniot shock front moving at speed s = (u_L + u_R)/2 = 0.70.",
          presetPatch: { pde: "burgers", scheme: "upwind", limiter: "vanleer", cfl: 0.65 },
          visibleLayers: ["wave"],
          focusHandles: [],
          hudIndices: [0, 1, 3],
          autoPlay: true,
          camera: { scale: 1.10, nx: 0.52, ny: 0.48 }
        }
      ],
      body:
        "Across a Burgers shock separating left state `u_L = 1.2` from right state `u_R = 0.2`, smooth derivative rules break down. Non-conservative differencing (`u·u_x`, red curve) fails to telescope shared face fluxes `f(u) = ½u²` and lags behind the true Rankine-Hugoniot shock speed `s = (u_L + u_R)/2 = 0.70` (vertical dashed line). Watch the blue conservative FVM curve stay locked on truth, then answer the check.",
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
          "Conservative FVM sets the shock speed to zero",
          "Non-conservative schemes automatically set CFL equal to 2.0"
        ],
        correctIndex: 0,
        hint: "Compare the dashed Exact RH line against the blue conservative and red non-conservative curves on the canvas.",
        explanation:
          "By the Lax-Wendroff theorem, only consistent conservative schemes telescope interior fluxes across jumps to converge to the Rankine-Hugoniot shock speed $s = \\frac{1}{2}(u_L + u_R)$."
      },
      whyExplanation:
        "Smooth derivative rules break across a discontinuity, so non-conservative u·u_x loses face-flux telescoping and moves shocks at the wrong speed. Conservative FVM balances f(u) = ½u² across shared faces to hit the exact Rankine-Hugoniot speed s = (u_L + u_R)/2.",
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
      bridgePages: [
        {
          id: "bridge-upwind-to-tvd",
          kicker: "Concept Bridge",
          title: "Dodging Godunov's Barrier With Nonlinear Flux Limiters",
          body: "Returning to linear advection of the square step and smooth bump, Step 1 showed 1st Upwind smears corners into ramps, yet centered 2nd-order **Lax-Wendroff** rings near jumps. Godunov's theorem proves NO fixed linear scheme above 1st order stays oscillation-free. **MUSCL-TVD** dodges that rule nonlinearly using slope ratio `r = (u_i − u_{i−1}) / (u_{i+1} − u_i)` (`r ≈ 1` on smooth ramps; `r ≤ 0` at sharp extrema). A flux limiter `φ(r)` stays inside Sweby's green polygon: `φ = 0` at corners and 2nd-order on smooth hills.",
          callout: "Minmod hugs the cautious bottom edge; van Leer sits smoothly in the middle; compressive Superbee hugs the crisp top edge.",
          presetPatch: { pde: "linear", scheme: "muscl_tvd", limiter: "vanleer", cfl: 0.7 },
          visibleLayers: ["wave", "sweby"],
          focusHandles: [],
          hudIndices: [0, 1],
          autoPlay: true,
          camera: { scale: 1.0, nx: 0.50, ny: 0.50 }
        }
      ],
      body:
        "To capture sharp moving fronts without Gibbs ringing or blurry smearing, modern solvers enforce **Total Variation Diminishing (`TVD`)**: `TV(u) = Σ|u_{i+1} − u_i|` must never grow. Each cell scales its slope via the **Sweby limiter diagram `φ(r)`** of the **consecutive slope ratio `r`** (`(u_i − u_{i−1})/(u_{i+1} − u_i)`). Switch **TVD Flux Limiter** from cautious **Minmod** (smears corners slightly) to balanced **van Leer** (smooth middle) or compressive **Superbee** (sharpest step inside the green TVD bound), and drag **Slope r** along `φ(r)` to compare them.",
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
        "Godunov's theorem forbids linear second-order schemes from eliminating Gibbs ringing at discontinuities. Nonlinear limiters like van Leer and Superbee drop cleanly to first-order upwind at extrema while staying second-order across smooth slopes, preserving flat Total Variation.",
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
      bridgePages: [
        {
          id: "bridge-tvd-to-sod",
          kicker: "Concept Bridge",
          title: "From Scalar Advection to Coupled Euler Gas Waves",
          body: "Step 3 armed our 120-cell FVM solver with MUSCL-TVD slope limiters on a single scalar `u`. Now couple **three conservation laws** for compressible air (`γ = 1.4`): mass `ρ`, momentum `ρu`, and total energy `E`, solving face jumps with a **Rusanov** Riemann flux (average of left/right fluxes minus wave-speed dissipation `½ s_max (U_R − U_L)`). Popping a **diaphragm** at `x = 0.5` launches a 3-wave fan while holding `Mass Drift` and `Energy Drift` near `10⁻¹⁴`.",
          callout: "Track all three waves: smooth left rarefaction, middle contact jump in ρ (flat p and u), and sharp right shock.",
          presetPatch: { pde: "sod", scheme: "muscl_tvd", limiter: "vanleer", cfl: 0.6 },
          visibleLayers: ["wave", "sweby"],
          focusHandles: [],
          hudIndices: [0, 2, 3],
          autoPlay: true,
          camera: { scale: 1.0, nx: 0.50, ny: 0.50 }
        }
      ],
      body:
        "In the **1D Euler Sod shock tube** (`ρ` blue, `p` orange, `u` purple; `γ = 1.4`), the popped diaphragm splits into three distinct waves: a smooth left rarefaction fan, a middle contact discontinuity where density drops sharply while pressure and speed remain flat, and a right-moving shock where all three jump. Drag **Wave Probe** past `x ≥ 0.68` to sample the shock against exact dashed theory.",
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
        "Popping a diaphragm inside a gas tube spawns a rarefaction fan, a constant-pressure contact discontinuity in density, and a sharp shock front. Conservative MUSCL-TVD with Rusanov Riemann fluxes resolves all three cleanly while holding mass and energy drift near machine zero.",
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
  masteryQuiz: [
    {
      id: "lab17-q1-cfl-meaning",
      title: "Physical Meaning of CFL ≤ 1",
      question:
        "In explicit 1D advection with cell width Δx and wave speed a, what happens physically when you push Courant number CFL = a Δt / Δx above 1.0?",
      options: [
        "The wave automatically slows down to match grid spacing Δx",
        "In one time step, the true wave jumps farther than one cell width, leaving the neighbor stencil behind and causing instability",
        "Total Variation TV(u) shrinks smoothly to zero in one step",
        "Numerical diffusion disappears while accuracy improves to 4th order"
      ],
      correctIndex: 1,
      hint: "Compare physical distance traveled (a Δt) against grid spacing Δx.",
      explanation:
        "Explicit stencils look only one cell away per time step. If CFL = a Δt / Δx > 1, the real physical wave travels outside that neighbor stencil in a single update (violating the domain of dependence), triggering rapid blowup.",
      presetPatch: { pde: "linear", scheme: "upwind", limiter: "minmod", cfl: 1.15 },
      visibleLayers: ["wave"],
      hudIndices: [0, 1, 2]
    },
    {
      id: "lab17-q2-godunov-theorem",
      title: "What Godunov's Theorem Forbids",
      question:
        "Why do modern shock-capturing solvers use nonlinear flux limiters (like van Leer or Superbee) instead of a fixed linear 2nd-order formula?",
      options: [
        "Fixed linear formulas cannot run on floating-point CPUs",
        "Nonlinear limiters lower spatial resolution down to zero everywhere",
        "Godunov's theorem proves NO linear scheme above 1st order is monotone (oscillation-free) at sharp jumps",
        "Only nonlinear limiters can solve constant flat fields u(x) = 1"
      ],
      correctIndex: 2,
      hint: "Remember the tradeoff between central/Lax-Wendroff ringing versus 1st-order upwind smearing.",
      explanation:
        "Godunov proved any linear monotone (no new extrema) advection scheme is at most first-order accurate. Nonlinear TVD limiters depend on local slope ratio r, dropping to 1st-order at discontinuities while delivering 2nd-order sharpness on smooth regions.",
      presetPatch: { pde: "linear", scheme: "muscl_tvd", limiter: "vanleer", cfl: 0.7 },
      visibleLayers: ["wave", "sweby"],
      hudIndices: [0, 1]
    },
    {
      id: "lab17-q3-burgers-rh",
      title: "Rankine-Hugoniot Burgers Shock Speed",
      question:
        "A Burgers shock separates left height u_L = 1.2 from right height u_R = 0.2. What exact shock speed s does conservative FVM converge to?",
      options: [
        "s = 0.20 (right speed)",
        "s = 1.20 (left speed)",
        "s = 1.00 (difference u_L − u_R)",
        "s = 0.70 (average ½(u_L + u_R))"
      ],
      correctIndex: 3,
      hint: "Apply s = [f(u_R) − f(u_L)] / (u_R − u_L) with f(u) = ½ u².",
      explanation:
        "Factoring f(u_R) − f(u_L) = ½(u_R − u_L)(u_R + u_L) cancels (u_R − u_L), yielding s = (u_L + u_R) / 2 = (1.2 + 0.2) / 2 = 0.70. Non-conservative differencing fails to preserve this telescoping ratio.",
      presetPatch: { pde: "burgers", scheme: "muscl_tvd", limiter: "superbee", cfl: 0.65 },
      visibleLayers: ["wave"],
      hudIndices: [0, 1, 3]
    },
    {
      id: "lab17-q4-sod-contact",
      title: "Distinguishing a Contact Discontinuity From a Shock",
      question:
        "In the 1D Euler Sod shock tube, how can you tell the middle contact discontinuity apart from the right-moving shock front?",
      options: [
        "Across a contact discontinuity, density ρ jumps sharply while pressure p and velocity u stay continuous (flat); across a shock, all three jump",
        "Across a contact discontinuity, pressure jumps tenfold while density stays flat",
        "A contact discontinuity travels backward toward the left wall faster than sound",
        "A shock front smooths out gradually while a contact stays stationary at x = 0"
      ],
      correctIndex: 0,
      hint: "Watch the blue density curve versus the orange pressure curve right in the middle of the Sod tube.",
      explanation:
        "A contact discontinuity separates two gas parcels moving together at the same speed u and same pressure p, differing only in density ρ (and temperature). Across a shock front, ρ, u, and p all jump abruptly together.",
      presetPatch: { pde: "sod", scheme: "muscl_tvd", limiter: "vanleer", cfl: 0.6 },
      visibleLayers: ["wave"],
      hudIndices: [0, 1]
    },
    {
      id: "lab17-q5-sweby-limiters",
      title: "Minmod vs Superbee Tradeoff",
      question:
        "Inside Sweby's admissible TVD polygon, how do cautious Minmod and compressive Superbee differ on a moving square step?",
      options: [
        "Minmod produces wild Gibbs overshoot while Superbee smears the step flat",
        "Minmod is more diffusive (lower TVD boundary) while Superbee stays sharpest on steps (upper TVD boundary) without violating TV(u^{n+1}) ≤ TV(u^n)",
        "Superbee ignores the CFL ≤ 1 limit completely",
        "Both produce the exact same curve for every slope ratio r"
      ],
      correctIndex: 1,
      hint: "Compare the height φ(r) of Minmod (lower edge of green polygon) vs Superbee (upper edge).",
      explanation:
        "Minmod picks the smallest-magnitude slope to maximize robustness (more smearing). Superbee picks the largest slope still inside Sweby's TVD zone, keeping contact jumps and square steps razor sharp without introducing new overshoots.",
      presetPatch: { pde: "linear", scheme: "muscl_tvd", limiter: "superbee", cfl: 0.7 },
      visibleLayers: ["wave", "sweby"],
      hudIndices: [0, 1]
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
