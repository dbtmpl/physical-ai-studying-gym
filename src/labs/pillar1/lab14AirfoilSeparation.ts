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
  computeResponsiveTwoPanels,
  drawArrow,
  drawDashedLeader,
  drawDragHandle,
  drawPanelFrame,
  drawPillLabel,
  drawPillRow,
  hasLayer,
  isHandleFocused,
  lerp
} from "../../components/canvasPrimitives";
import {
  evaluatePohlhausenProfile,
  solveAirfoilAeroBL,
  solveThwaitesHowarth,
  type AirfoilAeroBLResult,
  type HowarthBenchmarkResult
} from "../../sim/cfdAeroThermo";

interface BoxRect {
  x: number;
  y: number;
  w: number;
  h: number;
}

export interface AirfoilSeparationSim {
  probeXc: number; // [0.05..0.95] chordwise probe
  aoaOverride: number | null;
  camberOverride: number | null;
  probeXcOverride: number | null;
  howarthXLOverride: number | null;
  lastParamAoa: number;
  lastParamCamber: number;
  lastParamProbeXc: number;
  lastParamHowarthXL: number;
  flowPhase: number;
  lastAeroKey: string;
  cachedAero: AirfoilAeroBLResult | null;
  cachedHowarth: HowarthBenchmarkResult | null;
  _airfoilTopBox?: BoxRect;
}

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

function getEffectiveAoa(sim: AirfoilSeparationSim, params: LabParams): number {
  const p = Number(params.aoaDeg ?? 5.0);
  if (Math.abs(p - sim.lastParamAoa) > 1e-6) {
    sim.aoaOverride = null;
    sim.lastParamAoa = p;
  }
  return clamp(sim.aoaOverride ?? p, -4, 18);
}

function getEffectiveCamber(sim: AirfoilSeparationSim, params: LabParams): number {
  const p = Number(params.camberPct ?? 2.0);
  if (Math.abs(p - sim.lastParamCamber) > 1e-6) {
    sim.camberOverride = null;
    sim.lastParamCamber = p;
  }
  return clamp(sim.camberOverride ?? p, 0, 6);
}

function getEffectiveProbeXc(sim: AirfoilSeparationSim, params: LabParams): number {
  const p = Number(params.probeXc ?? 0.48);
  if (Math.abs(p - sim.lastParamProbeXc) > 1e-6) {
    sim.probeXcOverride = null;
    sim.lastParamProbeXc = p;
  }
  return clamp(sim.probeXcOverride ?? sim.probeXc ?? p, 0.05, 0.95);
}

function getEffectiveHowarthXL(sim: AirfoilSeparationSim, params: LabParams): number {
  const p = Number(params.howarthXL ?? 0.15);
  if (Math.abs(p - sim.lastParamHowarthXL) > 1e-6) {
    sim.howarthXLOverride = null;
    sim.lastParamHowarthXL = p;
  }
  return clamp(sim.howarthXLOverride ?? p, 0.015, 0.285);
}

function getAeroResult(sim: AirfoilSeparationSim, params: LabParams): AirfoilAeroBLResult {
  const aoaDeg = getEffectiveAoa(sim, params);
  const camberPct = getEffectiveCamber(sim, params);
  const thicknessPct = clamp(Number(params.thicknessPct ?? 12), 6, 20);
  const reExp = clamp(Number(params.reynoldsExp ?? 5.6), 4.5, 6.8);
  const blRegime = String(params.blRegime ?? "laminar") === "turbulent" ? "turbulent" : "laminar";
  const key = `${aoaDeg.toFixed(2)}|${camberPct.toFixed(2)}|${thicknessPct.toFixed(1)}|${reExp.toFixed(2)}|${blRegime}`;

  if (sim.cachedAero && sim.lastAeroKey === key) {
    return sim.cachedAero;
  }
  const res = solveAirfoilAeroBL({
    aoaDeg,
    camberPct,
    thicknessPct,
    reynolds: Math.pow(10, reExp),
    blRegime,
    nPanels: 44
  });
  sim.cachedAero = res;
  sim.lastAeroKey = key;
  return res;
}

function getHowarthResult(sim: AirfoilSeparationSim): HowarthBenchmarkResult {
  if (!sim.cachedHowarth) {
    sim.cachedHowarth = solveThwaitesHowarth({ nPoints: 401 });
  }
  return sim.cachedHowarth;
}

function sampleUpperAtXc(
  aero: AirfoilAeroBLResult,
  xcTarget: number
): { xc: number; yc: number; cp: number; cf: number; lambda: number; separated: boolean } {
  const xcArr = aero.panel.xcUpper;
  const ycArr = aero.panel.ycUpper;
  const cpArr = aero.cpUpperViscous;
  const cfArr = aero.blUpper.cf;
  const lamArr = aero.blUpper.lambdaTheta;
  const sepIdx = aero.blUpper.sepIndex;

  let best = 0;
  let bestDist = Infinity;
  for (let i = 0; i < xcArr.length; i++) {
    const d = Math.abs(xcArr[i] - xcTarget);
    if (d < bestDist) {
      bestDist = d;
      best = i;
    }
  }
  return {
    xc: xcArr[best],
    yc: ycArr[best],
    cp: cpArr[best],
    cf: cfArr[best],
    lambda: lamArr[best],
    separated: sepIdx !== null && best >= sepIdx
  };
}

function airfoilLayout(
  outer: SafeRect,
  showBottom: boolean,
  showPohlhausen: boolean
): {
  topBox: BoxRect;
  botBox: BoxRect | null;
} {
  if (!showBottom) {
    return {
      topBox: { x: outer.x, y: outer.y, w: outer.w, h: outer.h },
      botBox: null
    };
  }
  const isNarrowTriple = showPohlhausen && outer.w < 520;
  const gap = outer.w < 460 ? 8 : 12;
  const topFrac = isNarrowTriple ? 0.36 : 0.54;
  const topH = Math.max(96, Math.floor((outer.h - gap) * topFrac));
  const botY = outer.y + topH + gap;
  const botH = Math.max(84, outer.h - topH - gap);
  return {
    topBox: { x: outer.x, y: outer.y, w: outer.w, h: topH },
    botBox: { x: outer.x, y: botY, w: outer.w, h: botH }
  };
}

function innerFromPanel(box: { x: number; y: number; w: number; h: number }, fullW: number, fullH: number): SafeRect {
  const isCompactH = box.h < 148;
  const isNarrowW = box.w < 460;
  const pad = isCompactH ? 8 : isNarrowW ? 10 : 12;
  const headerH = isCompactH ? 22 : isNarrowW ? 30 : 34;
  const ix = box.x + pad;
  const iy = box.y + headerH;
  const iw = Math.max(40, box.w - pad * 2);
  const ih = Math.max(36, box.h - headerH - pad);
  return { x: ix, y: iy, w: iw, h: ih, cx: ix + iw * 0.5, cy: iy + ih * 0.5, fullW, fullH };
}

function airfoilScreenMap(inner: SafeRect, aoaDeg: number) {
  const chordPx = clamp(inner.w * 0.58, 120, 420);
  const pivotX = inner.x + inner.w * 0.24 + chordPx * 0.25;
  const pivotY = inner.cy + inner.h * 0.04;
  const alpha = (aoaDeg * Math.PI) / 180;
  const cosA = Math.cos(alpha);
  const sinA = Math.sin(alpha);
  const toScreen = (xc: number, yc: number) => {
    const dx = (xc - 0.25) * chordPx;
    const dy = -yc * chordPx;
    // Pitch nose-up (+alpha): LE moves up (-y), TE moves down (+y)
    return {
      x: pivotX + dx * cosA - dy * sinA,
      y: pivotY + dx * sinA + dy * cosA
    };
  };
  return { chordPx, pivotX, pivotY, toScreen };
}

const Lab14Inspector: React.FC<LabInspectorProps<AirfoilSeparationSim>> = ({
  sim,
  params
}) => {
  const mode = String(params.mode ?? "airfoil");
  const aero = getAeroResult(sim, params);
  const probeXc = getEffectiveProbeXc(sim, params);

  let lambdaTheta: number;
  let separated: boolean;
  let stationLabel: string;

  if (mode === "howarth") {
    const hw = getHowarthResult(sim);
    const xProbe = getEffectiveHowarthXL(sim, params);
    let idx = 0;
    let bestD = Infinity;
    for (let i = 0; i < hw.xOverL.length; i++) {
      const d = Math.abs(hw.xOverL[i] - xProbe);
      if (d < bestD) {
        bestD = d;
        idx = i;
      }
    }
    lambdaTheta = hw.lambdaNumeric[idx];
    separated = hw.xOverL[idx] >= hw.xSepOverL;
    stationLabel = `Howarth x/L = ${hw.xOverL[idx].toFixed(3)} · λθ = ${lambdaTheta.toFixed(3)}`;
  } else {
    const sample = sampleUpperAtXc(aero, probeXc);
    lambdaTheta = sample.lambda;
    separated = sample.separated;
    stationLabel = `Upper x/c = ${sample.xc.toFixed(2)} · λθ = ${lambdaTheta.toFixed(3)}`;
  }

  const pohl = evaluatePohlhausenProfile({ lambdaTheta, separated });

  const W = 264;
  const H = 138;
  const padL = 34;
  const padR = 14;
  const padT = 14;
  const padB = 22;
  const pw = W - padL - padR;
  const ph = H - padT - padB;

  const uMin = -0.35;
  const uMax = 1.15;
  const xOfU = (u: number) => padL + ((clamp(u, uMin, uMax) - uMin) / (uMax - uMin)) * pw;
  const yOfEta = (eta: number) => padT + ph - clamp(eta, 0, 1) * ph;
  const zeroX = xOfU(0);

  const profPts = pohl.eta
    .map((e, i) => `${xOfU(pohl.uOverUe[i]).toFixed(1)},${yOfEta(e).toFixed(1)}`)
    .join(" ");

  const toneColor = separated
    ? PALETTE.red
    : lambdaTheta < 0
    ? PALETTE.amber
    : PALETTE.green;

  const dfFrac = aero.cdFriction / Math.max(1e-5, aero.cdTotal);
  const dpFrac = aero.cdPressure / Math.max(1e-5, aero.cdTotal);

  return React.createElement(
    "div",
    { style: { display: "flex", flexDirection: "column", gap: "8px" } },
    React.createElement(
      "div",
      { style: { fontSize: "11px", color: PALETTE.sub, fontWeight: 600 } },
      `Pohlhausen Profile u(η)/Ue (${stationLabel})`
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
      // Backflow zone (u < 0)
      React.createElement("rect", {
        x: padL,
        y: padT,
        width: Math.max(0, zeroX - padL),
        height: ph,
        fill: "rgba(227, 73, 72, 0.08)"
      }),
      // Zero velocity axis u=0
      React.createElement("line", {
        x1: zeroX,
        y1: padT,
        x2: zeroX,
        y2: padT + ph,
        stroke: PALETTE.mute,
        strokeWidth: 1,
        strokeDasharray: "3 3"
      }),
      // Wall y=0
      React.createElement("line", {
        x1: padL,
        y1: padT + ph,
        x2: padL + pw,
        y2: padT + ph,
        stroke: PALETTE.ink,
        strokeWidth: 1.4
      }),
      // Edge Ue = 1 line
      React.createElement("line", {
        x1: xOfU(1),
        y1: padT,
        x2: xOfU(1),
        y2: padT + ph,
        stroke: PALETTE.line,
        strokeWidth: 1,
        strokeDasharray: "2 2"
      }),
      // Velocity profile curve
      React.createElement("polyline", {
        points: profPts,
        fill: "none",
        stroke: toneColor,
        strokeWidth: 2.3
      }),
      // Inflection point dot
      pohl.inflectionEta !== null
        ? (() => {
            const idx = Math.round(pohl.inflectionEta * (pohl.eta.length - 1));
            const ix = xOfU(pohl.uOverUe[idx]);
            const iy = yOfEta(pohl.eta[idx]);
            return React.createElement("circle", {
              cx: ix,
              cy: iy,
              r: 4,
              fill: PALETTE.purple,
              stroke: "#fff",
              strokeWidth: 1.3
            });
          })()
        : null,
      React.createElement(
        "text",
        {
          x: zeroX,
          y: H - 6,
          textAnchor: "middle",
          fontSize: "8.5",
          fill: PALETTE.sub,
          fontFamily: "ui-monospace, monospace"
        },
        "u=0"
      ),
      React.createElement(
        "text",
        {
          x: xOfU(1),
          y: H - 6,
          textAnchor: "middle",
          fontSize: "8.5",
          fill: PALETTE.sub,
          fontFamily: "ui-monospace, monospace"
        },
        "Ue"
      ),
      React.createElement(
        "text",
        {
          x: padL - 4,
          y: padT + 8,
          textAnchor: "end",
          fontSize: "8.5",
          fill: PALETTE.sub,
          fontFamily: "ui-monospace, monospace"
        },
        "δ"
      ),
      React.createElement(
        "text",
        {
          x: padL + pw - 2,
          y: padT + 10,
          textAnchor: "end",
          fontSize: "8.5",
          fill: toneColor,
          fontFamily: "ui-monospace, monospace"
        },
        pohl.hasBackflow
          ? "Backflow Stall"
          : pohl.inflectionEta !== null
          ? `Inflection η=${pohl.inflectionEta.toFixed(2)}`
          : "Favorable ∂p/∂x<0"
      )
    ),
    React.createElement(
      "div",
      { style: { fontSize: "10.5px", color: PALETTE.sub, fontWeight: 600 } },
      `Drag Breakdown: Cd,f=${(aero.cdFriction * 1e4).toFixed(1)} · Cd,p=${(aero.cdPressure * 1e4).toFixed(1)} cts`
    ),
    React.createElement(
      "div",
      {
        style: {
          display: "flex",
          height: "10px",
          borderRadius: "999px",
          overflow: "hidden",
          border: `1px solid ${PALETTE.line}`
        }
      },
      React.createElement("div", {
        style: { width: `${(dfFrac * 100).toFixed(1)}%`, background: PALETTE.green }
      }),
      React.createElement("div", {
        style: { width: `${(dpFrac * 100).toFixed(1)}%`, background: PALETTE.orange }
      })
    ),
    React.createElement(
      "div",
      {
        style: {
          fontSize: "10px",
          color: PALETTE.mute,
          fontFamily: "ui-monospace, monospace"
        }
      },
      `Kutta res=${aero.panel.kuttaResidual.toExponential(1)} · Λ=${pohl.lambdaPohlhausen.toFixed(1)}`
    )
  );
};

export const lab14AirfoilSeparation: LabDefinition<AirfoilSeparationSim> = {
  slug: "airfoil-cp-cf-separation",
  code: "1.4",
  pillarId: "pillar1",
  title: "Airfoil Cp, Skin Friction & BL Separation",
  shortTitle: "Airfoil & Separation",
  subtitle:
    "2D vortex-panel Kutta solver coupled with Thwaites laminar / Head turbulent boundary layers, Pohlhausen wall profiles, and Howarth ramp.",
  tags: ["Physics Theory", "Foundational"],
  previewKind: "airfoil",
  controlsSummary:
    "Drag AoA pitch, upper-surface camber, or chord probe x/c; switch between Airfoil and Howarth ramp modes.",
  landmarkPapers: ["anderson2010", "pope2000", "ferziger2020", "dixon2014turbo"],
  hasTransport: true,
  introPages: [
    {
      id: "intro-0-overview",
      kicker: "Big Picture",
      title: "Overview: Airfoil & Separation",
      body: "Hold a flat hand slightly tilted out a moving car window and feel the air push it upward. In this lab, you will explore how wing tilt and curvature generate lift, why rising pressure near the tail peels air off the wing into stall, and how chaotic turbulence actually helps wings stay flying longer. You will inspect live surface pressure and skin-friction curves to spot separation before lift collapses.",
      callout: "2D vortex-panel Kutta solver coupled with Thwaites laminar / Head turbulent boundary layers, Pohlhausen wall profiles, and Howarth ramp.",
      camera: { scale: 1.01 }
    },
    {
      id: "intro-1-lift",
      kicker: "Aerodynamics",
      title: "How Tilting and Camber Generate Wing Lift",
      body: "On screen right now is a 2D slice of a classic **NACA 2412** wing moving through blue streamlines from left to right. In four-digit NACA codes, `2` means `2%` max arch (**camber** $m / c$), `4` places that arch at `40%` chord, and `12` means `12%` thickness ($t / c$). Chord fraction $x / c$ runs from nose (`0`) to tail (`1`), and nose-up tilt is **angle of attack** $\\alpha$.\n\nTo compare wings of any size or airspeed, engineers divide upward lift $L'$ and drag $D'$ by dynamic pressure $\\frac{1}{2}\\rho U_\\infty^2 c$. That gives dimensionless **lift coefficient** $C_l$, **drag coefficient** $C_d$, efficiency $L / D = C_l / C_d$, and integer **drag counts** ($1\\text{ ct} = 10^{-4}$, or $10^4 C_d$). Along the upper skin, green shading marks smooth attached air at the current **Reynolds number** $\\mathrm{Re}$ (inertia over viscosity), while red warns of stalled flow peeling away. Over the next five slides, we unpack how lift forms and why air suddenly stalls.",
      callout: "Green shading along the upper NACA 2412 surface marks smooth attached flow from nose (x/c = 0) to tail (x/c = 1).",
      presetPatch: {
        mode: "airfoil",
        aoaDeg: 3.5,
        camberPct: 2.0,
        thicknessPct: 12,
        reynoldsExp: 6.0,
        blRegime: "turbulent",
        probeXc: 0.42
      },
      visibleLayers: ["airfoil"],
      focusHandles: [],
      hudIndices: [0, 1, 2],
      autoPlay: true,
      camera: { scale: 1.12, nx: 0.48, ny: 0.48 }
    },
    {
      id: "intro-2-kutta-stagnation",
      kicker: "Trailing-Edge Exit",
      title: "The Kutta Condition, Circulation, and Nose Stagnation",
      body: "Slide 1 showed a tilted cambered wing deflecting streamlines cleanly to create lift. Yet if you try solving pure frictionless fluid equations first, you hit an embarrassing mathematical artifact: without viscosity, air whips around the knife-sharp trailing edge at infinite speed and produces zero lift!\n\nReal air has just enough viscosity to forbid infinite acceleration around a sharp corner. Instead, top and bottom streams meet and leave the sharp tail smoothly, a physical rule called the **Kutta condition**. Enforcing that smooth exit uniquely locks a net swirl around the wing called **bound circulation** $\\Gamma$. That swirl speeds air up over the arched top, slows it along the flatter bottom, and sets lift directly as $C_l = 2\\Gamma / (U_\\infty c)$. Quick gut check: zero circulation ($\\Gamma = 0$) gives zero lift.\n\nLook closely near the rounded leading edge for the **blue stagnation dot**. That exact spot is where incoming air splits top versus bottom and comes briefly to a dead stop ($U_e = 0$, peak static pressure $C_p = +1$). Next, we plot the pressure footprint this circulation paints across the entire wing.",
      callout: "Smooth trailing-edge exit (the Kutta condition) fixes bound circulation Γ and pins the blue stagnation dot near the nose.",
      presetPatch: {
        mode: "airfoil",
        aoaDeg: 5.0,
        camberPct: 2.0,
        thicknessPct: 12,
        reynoldsExp: 5.6,
        blRegime: "laminar",
        probeXc: 0.42
      },
      visibleLayers: ["airfoil"],
      focusHandles: [],
      hudIndices: [0, 2, 3],
      autoPlay: true,
      camera: { scale: 1.22, nx: 0.50, ny: 0.50 }
    },
    {
      id: "intro-3-cp-curves",
      kicker: "Surface Pressure",
      title: "Reading Inverted Suction (-Cp) Across Three Curves",
      body: "Slide 2 showed how the Kutta condition speeds air up over the upper wing arch. Now look at the chart that just opened underneath the airfoil, mapping surface pressure from nose ($x/c = 0$) to tail ($x/c = 1$).\n\nEngineers pack local pressure into the dimensionless **pressure coefficient** $C_p = 1 - (U_e / U_\\infty)^2$, comparing edge speed $U_e$ (just outside the thin boundary layer) against undisturbed upstream speed $U_\\infty$. Quick gut check: at the nose stagnation dot ($U_e = 0$), $C_p = +1$; where air accelerates to twice upstream speed ($U_e = 2 U_\\infty$), $C_p = -3$, pulling strongly upward as suction. Because suction lifts the wing, aerodynamicists flip the vertical axis and plot $-C_p$ **upward** so stronger suction draws as a taller peak.\n\nRead all **three curves** on this chart: **solid blue** shows real viscous upper suction, **dashed light-blue** shows idealized frictionless (inviscid) upper suction, and **dashed slate** traces the lower surface. Notice how solid blue shoots up near the nose and then slopes back down toward the tail. Next, we discover why that downhill return on $-C_p$ is actually an uphill battle for air near the wall.",
      callout: "Solid blue tracks viscous upper suction (-Cp), dashed light-blue tracks inviscid upper suction, and dashed slate tracks the lower surface.",
      presetPatch: {
        mode: "airfoil",
        aoaDeg: 5.0,
        camberPct: 2.0,
        thicknessPct: 12,
        reynoldsExp: 5.6,
        blRegime: "laminar",
        probeXc: 0.42
      },
      visibleLayers: ["airfoil", "cp"],
      focusHandles: [],
      hudIndices: [0, 1],
      autoPlay: true,
      camera: { scale: 1.04, nx: 0.50, ny: 0.48 }
    },
    {
      id: "intro-4-cf-adverse",
      kicker: "Wall Friction",
      title: "Adverse Pressure Gradients and Skin Friction (Cf)",
      body: "Slide 3 revealed a tall blue suction peak near the leading edge, followed by pressure climbing back up toward ambient air near the tail. Picture riding a bicycle up a steep hill after coasting through a valley: rising pressure ahead ($dp / dx > 0$) pushes backward against oncoming air. Aerodynamicists call this uphill climb an **adverse pressure gradient**. Fast outer air carries plenty of momentum to reach the top, yet sticky air inside the thin boundary layer has already lost speed to wall friction.\n\nNow look at the new **solid green curve** on the lower chart. It tracks dimensionless **skin friction** $C_f = \\tau_w / (\\frac{1}{2}\\rho U_\\infty^2)$, which scales wall shear stress $\\tau_w$ by dynamic pressure (displayed in parts per thousand, $\\times 10^3$). As tired near-wall air fights the pressure hill, its forward pull weakens and green $C_f$ falls steadily toward zero.\n\nThe instant $C_f$ touches zero at the vertical **red line**, forward motion at the skin stops dead. Real physical **boundary-layer separation (stall)** begins, turning the wing wake red and slashing lift. Next, we zoom inside the boundary layer to see the exact velocity shape that triggers stall.",
      callout: "Green skin friction Cf falls steadily along the uphill pressure climb until Cf = 0 at the vertical red separation line.",
      presetPatch: {
        mode: "airfoil",
        aoaDeg: 7.5,
        camberPct: 2.0,
        thicknessPct: 12,
        reynoldsExp: 5.5,
        blRegime: "laminar",
        probeXc: 0.42
      },
      visibleLayers: ["airfoil", "cp", "cf"],
      focusHandles: [],
      hudIndices: [0, 1, 3],
      autoPlay: true,
      camera: { scale: 1.02, nx: 0.50, ny: 0.50 }
    },
    {
      id: "intro-5-pohlhausen",
      kicker: "Wall Profile",
      title: "Boundary Thickness δ, Inflection Dots, and Backflow",
      body: "Slide 4 watched green skin friction $C_f$ drop to zero where stall begins. Now look at the bottom-right **Pohlhausen profile**. It zooms vertically inside the boundary layer (thickness $\\delta$, where speed reaches `99%` of $U_e$) at **Chord Probe** $x / c$, plotting $u / U_e$ horizontally against dimensionless height $\\eta = y / \\delta$ vertically.\n\nWhy does rising pressure bend the velocity curve backward? Right at the solid skin ($u = 0$), momentum balance collapses to $\\mu\\,\\partial^2 u / \\partial y^2|_{y=0} = dp / dx$, where $\\mu$ is dynamic viscosity. Under uphill pressure ($dp / dx > 0$), wall curvature turns positive while outer curvature stays negative, forcing the profile through a purple **inflection dot** ($\\partial^2 u / \\partial y^2 = 0$).\n\nEngineers track this push with pressure parameter $\\lambda_\\theta$ (paired with Pohlhausen's shape parameter $\\Lambda = (\\delta^2/\\nu)(dU_e/dx)$). Quick gut check: $\\lambda_\\theta$ is positive when air accelerates, `0` on a flat plate, negative uphill, and stalls at $\\lambda_\\theta \\le -0.09$ ($\\Lambda = -12$). Past stall, the curve crosses left of $u = 0$ into reversed **backflow**, matching the dashed red reverse arrow above the wing. Next, we test this law on an exact analytical benchmark.",
      callout: "Crossing left of dashed u = 0 marks reversed wall backflow matching the dashed red stall arrow above the wing.",
      presetPatch: {
        mode: "airfoil",
        aoaDeg: 8.5,
        camberPct: 2.0,
        thicknessPct: 12,
        reynoldsExp: 5.4,
        blRegime: "laminar",
        probeXc: 0.45
      },
      visibleLayers: ["airfoil", "cp", "cf", "pohlhausen"],
      focusHandles: [],
      hudIndices: [3],
      autoPlay: true,
      camera: { scale: 1.0, nx: 0.50, ny: 0.50 }
    },
    {
      id: "intro-6-howarth",
      kicker: "Analytical Benchmark",
      title: "Exact Separation Yardstick: Howarth's Linear Ramp",
      body: "Slides 1 through 5 explored lift and stall on a curved wing where pressure shifts constantly. Before trusting any boundary-layer solver on a real wing, engineers check it against an exact textbook yardstick: **Howarth's linear ramp** (shown on screen). Here outer speed slows linearly with distance $x / L$: $U_e(x) = U_0 (1 - x / L)$, starting from speed $U_0$ over length $L$.\n\nTo predict stall cleanly, **Thwaites' method** packs all upstream friction loss into **momentum thickness** $\\theta$ inside $\\lambda_\\theta = (\\theta^2 / \\nu)(dU_e / ds)$. On Howarth's ramp, Thwaites' integral solves in closed form to $\\lambda_\\theta(x) = -0.075[(1 - x / L)^{-6} - 1]$. Quick gut check: at $x = 0$, $(1 - 0)^{-6} - 1 = 0$, so $\\lambda_\\theta(0) = 0$.\n\nSetting $\\lambda_\\theta = -0.09$ pins exact laminar separation to $x_{\\text{sep}} / L = 1 - 2.2^{-1/6} \\approx 0.123$. On screen, blue $\\lambda_\\theta$ crosses the red dashed limit on top at the exact station where green $C_f$ hits zero below. Next, you take the controls to pitch the wing, trigger stall, and test turbulent mixing.",
      callout: "On Howarth's linear deceleration ramp, Thwaites' parameter λθ crosses -0.09 and green Cf hits zero at exact x_sep/L = 0.123.",
      presetPatch: {
        mode: "howarth",
        aoaDeg: 5.0,
        camberPct: 2.0,
        thicknessPct: 12,
        reynoldsExp: 5.6,
        blRegime: "laminar",
        probeXc: 0.41,
        howarthXL: 0.123
      },
      visibleLayers: ["howarth"],
      focusHandles: [],
      hudIndices: [0, 1],
      autoPlay: false,
      camera: { scale: 1.0, nx: 0.50, ny: 0.50 }
    }
  ],
  defaultParams: {
    mode: "airfoil",
    aoaDeg: 5.0,
    camberPct: 2.0,
    thicknessPct: 12,
    reynoldsExp: 5.6,
    blRegime: "laminar",
    probeXc: 0.48,
    howarthXL: 0.15
  },
  controls: [
    {
      kind: "segment",
      key: "mode",
      label: "Analysis Mode",
      options: [
        { value: "airfoil", label: "NACA Airfoil + BL" },
        { value: "howarth", label: "Howarth Ramp" }
      ]
    },
    {
      kind: "segment",
      key: "blRegime",
      label: "Boundary Layer Closure",
      options: [
        { value: "laminar", label: "Thwaites Laminar" },
        { value: "turbulent", label: "Head Turbulent" }
      ],
      visibleWhen: (p) => String(p.mode ?? "airfoil") === "airfoil"
    },
    {
      kind: "slider",
      key: "aoaDeg",
      label: "Angle of Attack (α)",
      min: -4,
      max: 18,
      step: 0.5,
      format: (v) => `${v.toFixed(1)}°`,
      visibleWhen: (p) => String(p.mode ?? "airfoil") === "airfoil"
    },
    {
      kind: "slider",
      key: "camberPct",
      label: "Max Camber (m/c)",
      min: 0,
      max: 6,
      step: 0.5,
      format: (v) => `${v.toFixed(1)}%`,
      visibleWhen: (p) => String(p.mode ?? "airfoil") === "airfoil"
    },
    {
      kind: "slider",
      key: "thicknessPct",
      label: "Thickness (t/c)",
      min: 6,
      max: 20,
      step: 1,
      format: (v) => `${Math.round(v)}%`,
      visibleWhen: (p) => String(p.mode ?? "airfoil") === "airfoil"
    },
    {
      kind: "slider",
      key: "reynoldsExp",
      label: "Reynolds Number (Re)",
      min: 4.5,
      max: 6.8,
      step: 0.1,
      format: (v) => `10^${v.toFixed(1)}`,
      visibleWhen: (p) => String(p.mode ?? "airfoil") === "airfoil"
    },
    {
      kind: "slider",
      key: "probeXc",
      label: "Chord Probe (x/c)",
      min: 0.05,
      max: 0.95,
      step: 0.01,
      format: (v) => v.toFixed(2),
      visibleWhen: (p) => String(p.mode ?? "airfoil") === "airfoil"
    },
    {
      kind: "slider",
      key: "howarthXL",
      label: "Howarth Probe (x/L)",
      min: 0.015,
      max: 0.285,
      step: 0.005,
      format: (v) => v.toFixed(3),
      visibleWhen: (p) => String(p.mode ?? "airfoil") === "howarth"
    }
  ],
  presets: [
    {
      id: "cruise-attached",
      label: "Attached Cruise (NACA 2412)",
      description: "Turbulent BL resists adverse gradient up to TE at α = 3.5°.",
      params: { mode: "airfoil", aoaDeg: 3.5, camberPct: 2.0, thicknessPct: 12, reynoldsExp: 6.2, blRegime: "turbulent", probeXc: 0.42 }
    },
    {
      id: "laminar-stall",
      label: "Laminar Adverse-Gradient Stall",
      description: "Steep suction recovery triggers early Thwaites λθ ≤ -0.09 separation.",
      params: { mode: "airfoil", aoaDeg: 8.5, camberPct: 2.0, thicknessPct: 12, reynoldsExp: 5.4, blRegime: "laminar", probeXc: 0.45 }
    },
    {
      id: "camber-high-lift",
      label: "High-Camber Suction Peak",
      description: "5% camber shifts zero-lift AoA negative and boosts Cl.",
      params: { mode: "airfoil", aoaDeg: 6.0, camberPct: 5.0, thicknessPct: 14, reynoldsExp: 6.0, blRegime: "turbulent", probeXc: 0.28 }
    },
    {
      id: "howarth-ramp",
      label: "Howarth Linear Ramp (x/L ≈ 0.12)",
      description: "Exact Ue(x) = U0(1 - x/L) benchmark separating at x/L = 0.123.",
      params: { mode: "howarth", aoaDeg: 5.0, camberPct: 2.0, thicknessPct: 12, reynoldsExp: 5.6, blRegime: "laminar", probeXc: 0.41, howarthXL: 0.123 }
    }
  ],
  steps: [
    {
      id: "panel-kutta",
      title: "Why Tilting Makes Lift, Until It Doesn't",
      body: "Start with a gently pitched NACA 2412 wing ($\\alpha = 2.0^\\circ$, `2%` camber). A **44-panel vortex solver** enforces zero flow through the solid skin plus the trailing-edge **Kutta condition** to lock bound circulation $\\Gamma$. Below the wing, solid blue tracks viscous upper suction ($-C_p$), dashed light-blue tracks inviscid upper suction, and dashed slate tracks the lower surface.\n\nA beginner inspects this gentle $-C_p$ plot and claims that wing lift comes mostly from air pushing up against the lower belly. They predict that loading the wing harder will raise lower-surface pressure while leaving upper-surface suction modest ($-C_p < 2.0$). Falsify that claim by driving the airfoil into a high-lift state where the upper suction peak climbs past $-C_p = 2.0$, and watch how the laminar skin behind that peak responds.",
      tryPrompt:
        "Falsify the underside-push claim by loading the airfoil into a high-lift state where upper-surface suction clearly dominates ($-C_p > 2.0$).",
      presetPatch: { mode: "airfoil", blRegime: "laminar", aoaDeg: 2.0, camberPct: 2.0, thicknessPct: 12, reynoldsExp: 5.6, probeXc: 0.48 },
      visibleControls: ["aoaDeg", "camberPct"],
      visibleLayers: ["airfoil", "cp"],
      focusHandles: ["aoa", "camber"],
      hudIndices: [0, 2, 3],
      usesClock: true,
      autoPlay: true,
      camera: { scale: 1.0, nx: 0.50, ny: 0.50 },
      goal: {
        prompt: "Falsify the underside-push claim by reaching a high-lift state where upper-surface suction climbs past $-C_p = 2.0$.",
        hint: "In $C_l = 2\\Gamma/(U_\\infty c)$ and $C_p = 1 - (U_e/U_\\infty)^2$, how do incidence $\\alpha$ and wing arch alter upper-nose speed $U_e$ to satisfy smooth trailing-edge Kutta exit?",
        check: (sim, params) => {
          const aoa = getEffectiveAoa(sim as AirfoilSeparationSim, params);
          const aero = getAeroResult(sim as AirfoilSeparationSim, params);
          const maxNegCp = Math.max(...aero.cpUpperViscous.map((c) => -c));
          return aoa >= 7.0 || maxNegCp > 2.0;
        },
        progressText: (sim, params) => {
          const aoa = getEffectiveAoa(sim as AirfoilSeparationSim, params);
          const aero = getAeroResult(sim as AirfoilSeparationSim, params);
          const maxNegCp = Math.max(...aero.cpUpperViscous.map((c) => -c));
          return `α = ${aoa.toFixed(1)}° · Peak -Cp = ${maxNegCp.toFixed(2)}`;
        }
      },
      whyExplanation:
        "You just refuted the underside-push misconception and verified how geometry governs circulation via the Kutta condition. Raising incidence or camber requires stronger bound circulation Gamma so top and bottom streams still meet smoothly at the sharp tail, accelerating air around the upper leading edge into a towering suction peak (-Cp > 2.0) that contributes most of the wing's lift. The aerodynamic tradeoff is immediate: every extra unit of leading-edge suction steepens the uphill pressure recovery downstream, setting up the adverse-gradient stall explored next.",
      takeaway:
        "Tilting or cambering a wing raises bound circulation to satisfy smooth trailing-edge exit, sharpening the upper-surface suction peak that generates lift.",
      formalization: {
        label: "Vortex-Panel Circulation & Kutta Condition",
        formula:
          "U_{t,\\text{upper}} + U_{t,\\text{lower}} = 0, \\qquad C_l = \\frac{2\\Gamma}{U_\\infty c}, \\qquad C_p = 1 - \\left(\\frac{U_e}{U_\\infty}\\right)^2",
        note:
          "A 44-panel source-vortex solver enforces zero normal wall flow plus the trailing-edge **Kutta condition**, uniquely fixing bound circulation $\\Gamma$ and surface pressure $C_p$.",
        citations: ["anderson2010", "ferziger2020"]
      }
    },
    {
      id: "pohlhausen-curvature",
      title: "Make the Flow Quit Early (Stall!)",
      bridgePages: [
        {
          id: "bridge-inviscid-to-bl",
          kicker: "Concept Bridge",
          title: "From Suction Peak Lift to Adverse-Pressure Stall",
          body: "Step 1 showed how tilting a wing builds a towering blue suction peak near the nose. Now follow an air parcel right after it rounds that peak: pressure climbs steadily back uphill ($dp / dx > 0$) toward the trailing edge. Inside the viscous boundary layer, air has already lost momentum to dynamic viscosity $\\mu$ right against the solid skin.\n\nBecause wall velocity is zero, the momentum equation at $y = 0$ simplifies to $\\mu\\,\\partial^2 u / \\partial y^2|_{y=0} = dp / dx > 0$. Positive wall curvature bends the **Pohlhausen velocity profile** $u(\\eta)/U_e$ through a purple **inflection dot** ($\\partial^2 u / \\partial y^2 = 0$) as $\\lambda_\\theta$ turns negative. Once $\\lambda_\\theta$ hits `-0.09`, wall skin friction $C_f$ vanishes and near-wall air reverses into red separated backflow. Next, you test how far forward laminar stall can advance.",
          callout: "Watch green Cf fall to zero while the dashed purple Chord Probe displays the bending Pohlhausen wall profile at the bottom right.",
          presetPatch: { mode: "airfoil", blRegime: "laminar", aoaDeg: 7.5, camberPct: 2.0, thicknessPct: 12, reynoldsExp: 5.5, probeXc: 0.45 },
          visibleLayers: ["airfoil", "cp", "cf", "pohlhausen"],
          focusHandles: [],
          hudIndices: [1, 3],
          autoPlay: true,
          camera: { scale: 1.0, nx: 0.50, ny: 0.50 }
        }
      ],
      body: "The previous bridge linked rising pressure $dp/dx > 0$ to positive wall curvature and inflectional stall. Right now the laminar wing sits at gentle pitch ($\\alpha = 2.0^\\circ$) with green attached flow, healthy positive green skin friction $C_f$, and a convex Pohlhausen profile at the dashed purple **Chord Probe**.\n\nA wing designer claims that because the trailing-edge Kutta condition keeps air exiting cleanly at low pitch, laminar separation stays confined near the rear tail even under heavier loading and cannot invade the forward `40%` of the chord. Falsify that claim by finding a wing incidence where laminar separation marches into the front `40%` of the chord, then sweep the **Chord Probe** across the red separation line to inspect the wall velocity anatomy.",
      tryPrompt:
        "Falsify the rear-only-stall claim by reaching a laminar incidence where separation advances into the forward `40%` of the chord, then sweep the Chord Probe across the stall line.",
      presetPatch: { mode: "airfoil", blRegime: "laminar", aoaDeg: 2.0, camberPct: 2.0, thicknessPct: 12, reynoldsExp: 5.6, probeXc: 0.42 },
      visibleControls: ["aoaDeg", "probeXc"],
      visibleLayers: ["airfoil", "cp", "cf", "pohlhausen"],
      focusHandles: ["aoa", "probe"],
      hudIndices: [0, 1, 3],
      usesClock: true,
      autoPlay: true,
      camera: { scale: 1.0, nx: 0.50, ny: 0.50 },
      goal: {
        prompt: "Falsify the rear-only-stall claim by driving laminar separation into the forward `40%` of the wing chord.",
        hint: "How does sharpening the leading-edge suction peak change the adverse slope $dp/dx > 0$ right behind the nose, and how does that shift the chord station where $C_f$ reaches zero?",
        check: (sim, params) => {
          const aero = getAeroResult(sim as AirfoilSeparationSim, params);
          return aero.xSepUpper !== null && aero.xSepUpper <= 0.40;
        },
        progressText: (sim, params) => {
          const aero = getAeroResult(sim as AirfoilSeparationSim, params);
          return aero.xSepUpper !== null
            ? `Upper separation at x/c = ${(aero.xSepUpper * 100).toFixed(0)}%`
            : "Flow fully attached";
        }
      },
      whyExplanation:
        "You just refuted the rear-only-stall claim and inspected the exact wall-velocity anatomy of real adverse-pressure-gradient separation. Sharpening the leading-edge suction peak steepened dp/dx > 0 right behind the nose, forcing positive wall curvature, an interior inflection point, zero wall shear (Cf = 0), and reversed backflow inside the front 40% of the chord. The design tradeoff is classic: laminar airfoils enjoy ultra-low cruise skin friction yet suffer abrupt forward stall migration under steep adverse gradients.",
      takeaway:
        "A steep adverse pressure gradient bends the wall velocity profile through an inflection point until skin friction vanishes and near-wall flow reverses into stall.",
      formalization: {
        label: "Pohlhausen Wall Curvature & Inflection",
        formula:
          "\\mu\\left.\\frac{\\partial^2 u}{\\partial y^2}\\right|_{y=0} = \\frac{\\partial p}{\\partial x}, \\qquad \\frac{u}{U_e} = (2\\eta - 2\\eta^3 + \\eta^4) + \\frac{\\Lambda}{6}\\eta(1-\\eta)^3",
        note:
          "Whenever $\\partial p/\\partial x > 0$, wall curvature turns positive, forcing an interior inflection point before wall shear hits zero and reverses into backflow.",
        citations: ["pope2000"]
      }
    },
    {
      id: "thwaites-howarth",
      title: "Predict the Exact Separation Point",
      bridgePages: [
        {
          id: "bridge-wing-to-howarth",
          kicker: "Concept Bridge",
          title: "Testing the Separation Law on an Exact Benchmark",
          body: "Step 2 watched adverse pressure peel a laminar boundary layer off a curved wing. Before trusting any boundary-layer solver on complex wings, aerospace engineers verify it on **Howarth's linear ramp**, where the outer edge speed slows uniformly along distance: $U_e(x) = U_0 (1 - x / L)$. Because the pressure gradient is mathematically clean, we can check numerical integration against a closed-form analytical truth.\n\n**Thwaites' momentum integral** bundles all upstream viscous drag into momentum thickness $\\theta$ and evaluates $\\lambda_\\theta = (\\theta^2 / \\nu)(dU_e / ds)$. Integrating $U_e^5$ along Howarth's linear ramp yields $\\lambda_\\theta(x) = -0.075[(1 - x / L)^{-6} - 1]$. Setting $\\lambda_\\theta = -0.09$ gives $(1 - x / L)^{-6} = 2.2$, pinning exact laminar separation to $x_{\\text{sep}} / L = 1 - 2.2^{-1/6} \\approx 0.123$. Next, you verify this exact threshold directly on the ramp.",
          callout: "Top chart shows blue λθ crossing the red -0.09 limit; bottom chart shows linear Ue/U0 and green Cf dropping to zero at the exact same station.",
          presetPatch: { mode: "howarth", blRegime: "laminar", aoaDeg: 5.0, camberPct: 2.0, thicknessPct: 12, reynoldsExp: 5.6, probeXc: 0.41, howarthXL: 0.123 },
          visibleLayers: ["howarth"],
          focusHandles: [],
          hudIndices: [0, 1],
          autoPlay: false,
          camera: { scale: 1.0, nx: 0.50, ny: 0.50 }
        }
      ],
      body: "The previous bridge derived Thwaites' exact separation benchmark on Howarth's linear deceleration ramp $U_e(x) = U_0(1 - x/L)$. On screen right now, the dashed purple **Howarth Probe** starts at $x / L = 0.150$ while the top pane plots blue $\\lambda_\\theta$ against the dashed red separation threshold and the bottom pane plots linear $U_e / U_0$ alongside green skin friction $C_f$.\n\nA student sees that the outer stream has lost only `15%` of its starting speed at $x / L = 0.150$ and claims laminar flow must still be safely attached there, arguing stall should not begin until $U_e$ drops by half ($x / L = 0.50$). Check the probe status at $x / L = 0.150$, pinpoint the exact transition station where green $C_f$ vanishes and $\\lambda_\\theta$ crosses its critical threshold, and answer the verification check.",
      tryPrompt:
        "Falsify the halfway-stall claim by locating the exact station $x_{\\text{sep}}/L$ on Howarth's ramp where green $C_f$ hits zero and $\\lambda_\\theta$ crosses its critical threshold.",
      presetPatch: { mode: "howarth", blRegime: "laminar", aoaDeg: 5.0, camberPct: 2.0, thicknessPct: 12, reynoldsExp: 5.6, probeXc: 0.50, howarthXL: 0.15 },
      visibleControls: ["howarthXL"],
      visibleLayers: ["howarth"],
      focusHandles: ["probe"],
      hudIndices: [0, 2, 3],
      usesClock: false,
      autoPlay: false,
      camera: { scale: 1.0, nx: 0.50, ny: 0.50 },
      goal: {
        prompt: "Pinpoint the exact laminar separation station on Howarth's ramp where wall skin friction vanishes and $\\lambda_\\theta$ hits its limit.",
        hint: "Check the probe status at $x / L = 0.150$: has $\\lambda_\\theta$ already fallen past $-0.09$, and which side of $0.150$ satisfies $(1 - x/L)^{-6} = 2.2$?",
        check: (sim, params) => {
          const hw = getHowarthResult(sim as AirfoilSeparationSim);
          const xProbe = getEffectiveHowarthXL(sim as AirfoilSeparationSim, params);
          return Math.abs(xProbe - hw.xSepOverL) <= 0.012;
        },
        progressText: (sim, params) => {
          const hw = getHowarthResult(sim as AirfoilSeparationSim);
          const xProbe = getEffectiveHowarthXL(sim as AirfoilSeparationSim, params);
          const diff = xProbe - hw.xSepOverL;
          const status =
            Math.abs(diff) <= 0.012
              ? "Locked on separation point"
              : diff > 0
              ? "Downstream (separated)"
              : "Upstream (attached)";
          return `Probe x/L = ${xProbe.toFixed(3)} · ${status}`;
        }
      },
      whyExplanation:
        "You just refuted the halfway-stall intuition and aligned numerical quadrature with Howarth's exact closed-form benchmark. At x/L = 1 - 2.2^(-1/6) = 0.1231, a laminar boundary layer stalls after the outer stream has slowed by only 12.3 percent, proving how fragile laminar momentum is under sustained adverse pressure. Notably, viscosity nu cancels identically in Thwaites' separation location on Howarth's ramp, though in real wings higher Reynolds numbers eventually trigger transition to turbulence before laminar separation can occur.",
      microCheck: {
        question:
          "On Howarth's decelerating ramp $U_e(x) = U_0(1 - x/L)$, Thwaites' integral gives $\\lambda_\\theta(x) = -0.075[(1 - x/L)^{-6} - 1]$ with separation at $\\lambda_\\theta = -0.09$. Roughly what fraction of outer speed $U_e / U_0$ STILL remains when laminar flow separates, and how does kinematic viscosity $\\nu$ change $x_{\\text{sep}}/L$?",
        options: [
          "About `87.7%` of outer speed remains ($x_{\\text{sep}}/L = 1 - 2.2^{-1/6} \\approx 0.123$), and $x_{\\text{sep}}/L$ is strictly independent of $\\nu$ because $\\nu$ cancels between $\\theta^2 \\propto \\nu$ and $\\lambda_\\theta = (\\theta^2/\\nu)(dU_e/ds)$",
          "Exactly `50.0%` of outer speed remains ($x_{\\text{sep}}/L = 0.500$), and halving $\\nu$ pushes separation twice as far downstream",
          "About `12.3%` of outer speed remains ($x_{\\text{sep}}/L \\approx 0.877$), and higher $\\nu$ prevents laminar separation completely",
          "Zero outer speed remains ($U_e = 0$ at $x_{\\text{sep}}/L = 1.000$), because laminar flow detaches only at stagnation"
        ],
        correctIndex: 0,
        hint: "When you solve $-0.075[(1 - x/L)^{-6} - 1] = -0.09$ for $U_e/U_0 = 1 - x/L$, what fraction remains, and does $\\nu$ appear anywhere in $\\lambda_\\theta(x)$?",
        explanation:
          "Setting $-0.075[(1 - x/L)^{-6} - 1] = -0.09$ gives $(1 - x/L)^{-6} = 2.2$, so $U_e/U_0 = 1 - x/L = 2.2^{-1/6} \\approx 0.877$ ($x_{\\text{sep}}/L \\approx 0.123$). Remarkably, $\\nu$ cancels identically in laminar Thwaites theory: thicker viscosity increases $\\theta^2$ proportionally to $\\nu$, leaving $\\lambda_\\theta = (\\theta^2/\\nu)(dU_e/ds)$ invariant."
      },
      takeaway:
        "Thwaites' momentum integral collapses laminar separation onto the threshold λθ <= -0.09, matching Howarth's analytical benchmark at x/L = 0.123.",
      formalization: {
        label: "Thwaites Momentum Integral Quadrature",
        formula:
          "\\theta^2(s) = \\frac{0.45\\nu}{U_e^6(s)}\\int_0^s U_e^5(\\xi)\\,d\\xi, \\qquad \\lambda_\\theta = \\frac{\\theta^2}{\\nu}\\frac{dU_e}{ds} \\le -0.09",
        note:
          "Thwaites integrates $U_e^5$ along the surface from stagnation and predicts laminar separation wherever $\\lambda_\\theta$ crosses $-0.09$.",
        citations: ["pope2000"]
      }
    },
    {
      id: "turbulent-stall-drag",
      title: "Can 'Messier' Flow Stay Attached Longer?",
      bridgePages: [
        {
          id: "bridge-laminar-to-turbulent",
          kicker: "Concept Bridge",
          title: "Why Chaotic Eddies Delay Stall (Golf-Ball Physics)",
          body: "Steps 2 and 3 proved that smooth **laminar** boundary layers, where air slides in quiet, orderly sheets, run out of near-wall momentum quickly on uphill pressure climbs and peel off into early stall. That raises a famous paradox in sports and aviation: why does a dimpled golf ball fly much farther than a mirror-smooth ball?\n\nDimples intentionally trip the boundary layer from smooth laminar sheets into churning **turbulent** eddies. Chaotic vertical mixing pulls fast outer-stream air down toward the solid surface (modeled here by **Head's turbulent entrainment closure**). That fresh momentum re-energizes sluggish wall air so it climbs much steeper pressure hills before detaching.\n\nNext, compare the two pieces of total wing drag $C_d = C_{d,f} + C_{d,p}$: direct **skin-friction drag** $C_{d,f}$ along the surface versus wide wake **pressure (form) drag** $C_{d,p}$ caused by separation.",
          callout: "Turbulent mixing raises skin friction Cd,f slightly while shrinking the separated wake so drastically that pressure drag Cd,p plummets.",
          presetPatch: { mode: "airfoil", blRegime: "laminar", aoaDeg: 8.5, camberPct: 2.0, thicknessPct: 12, reynoldsExp: 5.6, probeXc: 0.48 },
          visibleLayers: ["airfoil", "cp", "cf"],
          focusHandles: [],
          hudIndices: [1, 3],
          autoPlay: true,
          camera: { scale: 1.04, nx: 0.50, ny: 0.48 }
        }
      ],
      body: "On screen right now, the NACA 2412 airfoil is pitched to a steep `8.5` degree angle of attack under smooth laminar closure, peeling off early into a broad red stall wake with high total drag $C_d$ and poor $L / D$.\n\nA student remembers that turbulent boundary layers carry higher surface skin friction $C_{d,f}$ than smooth laminar sheets, and therefore claims that switching to a turbulent boundary layer at $\\alpha = 8.5^\\circ$ must increase total drag $C_d = C_{d,f} + C_{d,p}$ and lower wing efficiency $L / D$. Put that claim to the test at the same steep incidence and compare how separation position, skin friction $C_{d,f}$, and wake pressure drag $C_{d,p}$ respond.",
      tryPrompt:
        "Falsify the higher-total-drag claim at steep stall incidence by achieving delayed separation and sharply reduced total drag $C_d$, then compare $C_{d,f}$ against $C_{d,p}$.",
      presetPatch: { mode: "airfoil", blRegime: "laminar", aoaDeg: 8.5, camberPct: 2.0, thicknessPct: 12, reynoldsExp: 5.6, probeXc: 0.48 },
      visibleControls: ["blRegime", "reynoldsExp"],
      visibleLayers: ["airfoil", "cp", "cf", "pohlhausen"],
      focusHandles: ["probe"],
      hudIndices: [0, 1, 2, 3],
      usesClock: true,
      autoPlay: true,
      camera: { scale: 1.0, nx: 0.50, ny: 0.50 },
      goal: {
        prompt: "Falsify the higher-total-drag claim at steep incidence by energizing the boundary layer so separation retreats aft and total drag drops sharply.",
        hint: "In total drag $C_d = C_{d,f} + C_{d,p}$, how does turbulent mixing of high-momentum outer air affect wake width ($C_{d,p}$) relative to the modest increase in wall shear ($C_{d,f}$)?",
        check: (_sim, params) => String(params.blRegime ?? "laminar") === "turbulent",
        progressText: (sim, params) => {
          const aero = getAeroResult(sim as AirfoilSeparationSim, params);
          const sepStr = aero.xSepUpper !== null ? `${(aero.xSepUpper * 100).toFixed(0)}%c` : "Attached";
          return `Closure: ${String(params.blRegime)} · Sep = ${sepStr} · Cd = ${Math.round(aero.cdTotal * 1e4)} cts`;
        }
      },
      whyExplanation:
        "You just refuted the higher-total-drag claim and uncovered the central drag tradeoff of aerodynamics. Head's turbulent entrainment mixes high-speed outer momentum down to the skin, producing a fuller velocity profile that climbs steep pressure recoveries far longer than laminar sheets. Although turbulent eddies slightly increase skin friction Cd,f, collapsing the broad dead-air wake cuts pressure drag Cd,p by an order of magnitude at steep angles; the honest tradeoff is the reverse at gentle cruise angles where flow is already attached, so gliders preserve laminar skins at cruise while high-lift systems trip turbulence ahead of steep recoveries.",
      microCheck: {
        question:
          "At $\\alpha = 8.5^\\circ$, a turbulent boundary layer stays attached much farther back along the NACA 2412 upper surface than a laminar boundary layer. What physical mechanism gives turbulent flow this extra resistance to adverse-pressure stall?",
        options: [
          "Turbulent flow lowers local kinematic viscosity near the wall so the adverse pressure gradient $dp/dx$ weakens",
          "Chaotic turbulent eddies continuously mix high-momentum outer-stream air down toward the wall, keeping a fuller velocity profile with higher wall shear that pushes farther uphill",
          "Turbulence reverses the sign of $dp/dx$ behind the suction peak into a favorable downhill gradient",
          "Turbulent mixing eliminates the leading-edge suction peak so no pressure recovery is required"
        ],
        correctIndex: 1,
        hint: "How does turbulent cross-stream mixing (entrainment) replenish sluggish near-wall momentum compared to unmixed laminar sheets?",
        explanation:
          "Turbulent eddies transport high-momentum fluid from the outer stream down toward the solid skin, creating a fuller velocity profile (lower shape factor $H$) with higher wall shear that endures much steeper adverse pressure gradients before $C_f$ drops to zero."
      },
      takeaway:
        "Turbulent eddies mix high-momentum outer air down to the wall, delaying stall and slashing wake pressure drag far more than skin friction increases.",
      formalization: {
        label: "Total Drag Decomposition & Turbulent Entrainment",
        formula:
          "C_d = C_{d,f} + C_{d,p}, \\qquad C_{d,f} = \\int_{\\text{surf}} C_f\\,\\frac{ds}{c}",
        note:
          "Transitioning from laminar Thwaites to **Head turbulent entrainment** trades a modest rise in skin friction $C_{d,f}$ for a massive drop in separated wake pressure drag $C_{d,p}$.",
        citations: ["dixon2014turbo", "ferziger2020"]
      }
    }
  ],
  masteryQuiz: [
    {
      id: "lab14-q1-inverted-cp",
      title: "Evaluating Pressure Coefficient at a Suction Peak",
      question:
        "At the upper-surface suction peak of an airfoil, edge velocity accelerates to $U_e = 1.5\\,U_\\infty$. Using Bernoulli's coefficient $C_p = 1 - (U_e / U_\\infty)^2$, what is $C_p$ and how does it appear on an inverted $-C_p$ chart?",
      options: [
        "$C_p = +1.25$, drawing below the axis because accelerated air compresses to higher static pressure",
        "$C_p = -1.25$ (strong sub-ambient suction), so $-C_p = +1.25$ plots as a tall upward lift-producing peak",
        "$C_p = -0.50$, because $C_p$ varies linearly with $1 - U_e/U_\\infty$",
        "$C_p = +1.00$, matching the leading-edge stagnation point where air comes to rest"
      ],
      correctIndex: 1,
      hint: "If $(U_e / U_\\infty)^2 = 1.5^2 = 2.25$, what value does $C_p = 1 - (U_e / U_\\infty)^2$ take and where does its negative $-C_p$ plot?",
      explanation:
        "Substituting $U_e / U_\\infty = 1.5$ gives $C_p = 1 - 2.25 = -1.25$, confirming static pressure drops strongly below ambient pressure. Because aerodynamicists plot $-C_p$ upward, $-C_p = +1.25$ stands out as a tall upward suction peak generating lift."
      ,
      presetPatch: { mode: "airfoil", aoaDeg: 6.0, camberPct: 3.0, thicknessPct: 12, reynoldsExp: 6.0, blRegime: "turbulent", probeXc: 0.25 },
      visibleLayers: ["airfoil", "cp"],
      hudIndices: [0, 1]
    },
    {
      id: "lab14-q2-adverse-curvature",
      title: "Why Adverse Pressure Guarantees an Inflection Point",
      question:
        "A student argues that because wall speed is zero ($u = 0$), an adverse pressure gradient ($dp/dx > 0$) simply lowers wall slope $\\partial u/\\partial y$ while keeping the velocity profile strictly concave ($\\partial^2 u/\\partial y^2 < 0$) everywhere. What does the wall momentum balance $\\mu(\\partial^2 u/\\partial y^2)|_{y=0} = dp/dx$ prove instead?",
      options: [
        "Wall curvature stays zero at $y = 0$ regardless of $dp/dx$ because no-slip eliminates all wall derivatives",
        "Outer-edge curvature turns positive while wall curvature stays negative, preventing separation",
        "Because $dp/dx > 0$ forces positive curvature at the wall while outer matching requires negative curvature near $y = \\delta$, continuity guarantees an interior inflection point ($\\partial^2 u/\\partial y^2 = 0$) on the path to $C_f = 0$ and backflow",
        "Positive $dp/dx$ makes dynamic viscosity $\\mu$ negative right at the wall"
      ],
      correctIndex: 2,
      hint: "If $\\partial^2 u/\\partial y^2 > 0$ at $y = 0$ yet $\\partial^2 u/\\partial y^2 < 0$ approaching the outer edge $y = \\delta$, what must happen to $\\partial^2 u/\\partial y^2$ somewhere in between?",
      explanation:
        "At the solid wall ($u = v = 0$), Prandtl's momentum equation reduces exactly to $\\mu u''(0) = dp/dx$. Under $dp/dx > 0$, $u''(0) > 0$, whereas approaching $U_e$ at $y = \\delta$ requires $u'' < 0$. By the intermediate value theorem, an interior inflection point $u''(\\eta_i) = 0$ must exist, destabilizing the profile and leading to $C_f = 0$ stall."
      ,
      presetPatch: { mode: "airfoil", aoaDeg: 8.5, camberPct: 2.0, thicknessPct: 12, reynoldsExp: 5.4, blRegime: "laminar", probeXc: 0.45 },
      visibleLayers: ["airfoil", "cp", "pohlhausen"],
      hudIndices: [3]
    },
    {
      id: "lab14-q3-kutta-condition",
      title: "What Breaks in Potential Flow Without the Kutta Condition",
      question:
        "A teammate runs a 2D inviscid Laplace potential-flow solver around a pitched sharp-tailed airfoil *without* imposing the trailing-edge Kutta condition and sets bound circulation $\\Gamma = 0$. What unphysical artifact appears at the sharp trailing edge, and what lift does the solver predict?",
      options: [
        "Air exits smoothly off the trailing edge and predicts the exact viscous lift $C_l = 2\\pi\\alpha$",
        "A standing Rankine-Hugoniot normal shock forms at the trailing edge even in incompressible flow",
        "Bound circulation automatically self-adjusts to match wind-tunnel lift without any trailing-edge rule",
        "Streamlines whip around the knife-sharp trailing edge at infinite velocity while the solver predicts zero lift ($C_l = 0$)"
      ],
      correctIndex: 3,
      hint: "In frictionless potential flow with $\\Gamma = 0$, where does the rear stagnation point sit on a pitched airfoil, and what happens as flow turns around a $0^\\circ$ sharp corner?",
      explanation:
        "Without the Kutta condition, setting $\\Gamma = 0$ puts the rear stagnation point on the upper surface ahead of the tail, forcing lower-surface air to whip around the knife-sharp trailing edge at infinite velocity and predicting zero lift ($L' = \\rho_\\infty U_\\infty \\Gamma = 0$). Real viscosity enforces smooth tangential exit, uniquely fixing $\\Gamma$."
      ,
      presetPatch: { mode: "airfoil", aoaDeg: 5.0, camberPct: 2.0, thicknessPct: 12, reynoldsExp: 6.0, blRegime: "turbulent", probeXc: 0.90 },
      visibleLayers: ["airfoil", "cp"],
      hudIndices: [0, 2]
    },
    {
      id: "lab14-q4-cf-zero",
      title: "Connecting Pohlhausen Λ = -12 to Zero Skin Friction",
      question:
        "In Pohlhausen's quartic velocity family $u/U_e = (2\\eta - 2\\eta^3 + \\eta^4) + (\\Lambda/6)\\eta(1 - \\eta)^3$, the dimensionless wall slope is $u'(0) = 2 + \\Lambda/6$. What occurs physically and mathematically when adverse pressure drives $\\Lambda$ down to $-12$?",
      options: [
        "Wall slope $u'(0)$ hits exact zero, driving wall shear $\\tau_w = \\mu(\\partial u/\\partial y)|_{y=0}$ and skin friction $C_f$ to zero right at the threshold before reversed backflow ($u < 0$) begins",
        "Wall slope $u'(0)$ doubles to `4`, maximizing attached skin friction along the upper nose",
        "Edge speed $U_e$ drops to zero while skin friction $C_f$ remains strictly positive",
        "The boundary layer collapses to zero thickness $\\delta = 0$ and re-attaches as inviscid flow"
      ],
      correctIndex: 0,
      hint: "What value does wall slope $u'(0) = 2 + \\Lambda/6$ reach at $\\Lambda = -12$, and what does that imply for wall shear $\\tau_w = \\mu(\\partial u/\\partial y)|_{y=0}$ and $C_f$?",
      explanation:
        "At $\\Lambda = -12$, $u'(0) = 2 + (-12)/6 = 0$, meaning $(\\partial u/\\partial y)|_{y=0} = 0$, $\\tau_w = 0$, and $C_f = 0$. Any stronger adverse gradient ($\\Lambda < -12$) drives $u'(0) < 0$, reversing near-wall fluid into separated backflow."
      ,
      presetPatch: { mode: "howarth", aoaDeg: 5.0, camberPct: 2.0, thicknessPct: 12, reynoldsExp: 5.6, blRegime: "laminar", probeXc: 0.41 },
      visibleLayers: ["howarth"],
      hudIndices: [2, 3]
    },
    {
      id: "lab14-q5-drag-tradeoff",
      title: "Why Turbulent Tripping Helps at Stall Yet Hurts at Cruise",
      question:
        "Tripping a boundary layer from laminar to turbulent slashes total drag $C_d$ on our NACA 2412 airfoil at steep angle $\\alpha = 8.5^\\circ$, yet sailplane engineers polish wings smooth to preserve laminar flow at gentle cruise $\\alpha = 2^\\circ$. Why does tripping help at $8.5^\\circ$ yet hurt at $2^\\circ$?",
      options: [
        "Because turbulent boundary layers actually have lower skin friction $C_{d,f}$ than laminar layers at high angles only",
        "Because Reynolds number drops to zero at cruise so turbulent eddies cannot form at $\\alpha = 2^\\circ$",
        "At $\\alpha = 2^\\circ$ flow is already attached so there is no broad stall wake ($C_{d,p}$) to shrink, leaving only the extra turbulent skin friction $C_{d,f}$; at $\\alpha = 8.5^\\circ$ shrinking the massive wake cuts $C_{d,p}$ far more than $C_{d,f}$ rises",
        "Because pressure drag $C_{d,p}$ vanishes identically whenever angle of attack exceeds `8` degrees"
      ],
      correctIndex: 2,
      hint: "Inside $C_d = C_{d,f} + C_{d,p}$, how does the separated wake drag $C_{d,p}$ compare at attached cruise ($2^\\circ$) versus stalled high pitch ($8.5^\\circ$)?",
      explanation:
        "Total drag splits as $C_d = C_{d,f} + C_{d,p}$. At gentle attached cruise, form drag $C_{d,p}$ is tiny, so tripping laminar flow to turbulent purely adds unwanted skin friction $C_{d,f}$. At steep $\\alpha = 8.5^\\circ$, laminar separation creates a huge wake where $C_{d,p}$ dwarfs $C_{d,f}$, so turbulent entrainment saves far more pressure drag than the extra skin friction costs."
      ,
      presetPatch: { mode: "airfoil", aoaDeg: 8.5, camberPct: 2.0, thicknessPct: 12, reynoldsExp: 5.6, blRegime: "turbulent", probeXc: 0.48 },
      visibleLayers: ["airfoil", "cp", "pohlhausen"],
      hudIndices: [1, 2, 3]
    }
  ],
  diveDeeper: [
    {
      id: "dd-intro-1-lift",
      slideIds: ["intro-0-overview", "intro-1-lift"],
      title: "NACA 4-Digit Geometry Parameterization and Drag Counts",
      category: "theory",
      formula:
        "y_t(x) = 5t\\left(0.2969\\sqrt{x} - 0.1260x - 0.3516x^2 + 0.2843x^3 - 0.1015x^4\\right), \\qquad \\text{counts} = 10^4 C_d",
      markdown:
        "The classical NACA four-digit family builds airfoil coordinates by superimposing a symmetric thickness envelope $y_t(x)$ perpendicular to a piecewise-parabolic mean camber line defined by max camber $m$ and chordwise peak $p$ [@anderson2010]. Note that the original `-0.1015 x^4` coefficient leaves a tiny finite trailing-edge thickness of `0.002t` for structural manufacturability (often tweaked to `-0.1036` for closed-tail panel solvers). Because transport wings cruise near $C_d \\approx 0.0080$ to `0.0250`, aerospace teams track integer **drag counts** ($1\\text{ ct} = 10^{-4}$), where saving `5` counts saves millions in annual fleet fuel burn [@anderson2010].",
      citations: ["anderson2010"]
    },
    {
      id: "dd-intro-2-kutta-stagnation",
      slideId: "intro-2-kutta-stagnation",
      title: "Kutta-Joukowski Lift Theorem and Potential-Flow Uniqueness",
      category: "theory",
      formula:
        "L' = \\rho_\\infty U_\\infty \\Gamma, \\qquad C_l = \\frac{2\\Gamma}{U_\\infty c} \\approx 2\\pi(\\alpha - \\alpha_{L=0})",
      markdown:
        "In 2D incompressible potential flow around a sharp-tailed body, Laplace's equation admits a one-parameter family of solutions indexed by bound circulation $\\Gamma$ [@anderson2010]. Every choice except one produces a $1/\\sqrt{r}$ velocity singularity around the knife-sharp trailing edge. Enforcing finite, equal upper and lower exit speeds (**Kutta condition**) selects the unique physical $\\Gamma$, yielding the Kutta-Joukowski lift law $L' = \\rho_\\infty U_\\infty \\Gamma$ and thin-airfoil lift slope $dC_l/d\\alpha = 2\\pi\\text{ rad}^{-1}$ (slightly trimmed by viscous boundary-layer thickness in real wings) [@anderson2010].",
      citations: ["anderson2010"]
    },
    {
      id: "dd-intro-3-cp-curves",
      slideId: "intro-3-cp-curves",
      title: "Bernoulli Pressure Coefficient and Viscous-Inviscid Decambering",
      category: "theory",
      formula:
        "C_p(x) = \\frac{p(x) - p_\\infty}{\\frac{1}{2}\\rho_\\infty U_\\infty^2} = 1 - \\left(\\frac{U_e(x)}{U_\\infty}\\right)^2, \\qquad C_n = \\int_0^1 \\big(C_{p,\\text{lower}} - C_{p,\\text{upper}}\\big)\\,d(x/c)",
      markdown:
        "Integrating the gap between lower-surface and upper-surface pressure coefficients yields the normal force coefficient directly, so the area enclosed between curves on an inverted $-C_p$ plot visually equals lift [@anderson2010]. Comparing solid blue viscous $-C_p$ against dashed light-blue inviscid $-C_p$ exposes **viscous decambering**: because the upper suction boundary layer grows thicker than the lower layer, its displacement thickness $\\delta^*$ effectively flattens the aft camber line and trims $C_l$ by `5` to `15%` even while fully attached [@ferziger2020].",
      citations: ["anderson2010", "ferziger2020"]
    },
    {
      id: "dd-intro-4-cf-adverse",
      slideId: "intro-4-cf-adverse",
      title: "Prandtl Boundary-Layer Equations and Parabolic Marching Breakdown",
      category: "theory",
      formula:
        "u\\frac{\\partial u}{\\partial x} + v\\frac{\\partial u}{\\partial y} = -\\frac{1}{\\rho}\\frac{dp}{dx} + \\nu\\frac{\\partial^2 u}{\\partial y^2}, \\qquad C_f = \\frac{\\tau_w}{\\frac{1}{2}\\rho U_\\infty^2}",
      markdown:
        "Prandtl's high-Reynolds-number asymptotics drop streamwise viscous diffusion and show $\\partial p/\\partial y = O(\\delta/c) \\approx 0$, imprinting outer inviscid pressure $dp/dx = -\\rho U_e dU_e/dx$ unchanged straight onto the wall [@pope2000]. That converts Navier-Stokes into a fast downstream-marching parabolic PDE while $u > 0$. However, the instant adverse pressure drives wall shear $\\tau_w = \\mu(\\partial u/\\partial y)|_{y=0}$ to zero ($C_f = 0$), reversed backflow carries signals upstream and breaks uncoupled parabolic marching (the Goldstein singularity), requiring full Navier-Stokes or coupled viscous-inviscid solvers [@anderson2010; @ferziger2020].",
      citations: ["pope2000", "anderson2010", "ferziger2020"]
    },
    {
      id: "dd-intro-5-pohlhausen",
      slideId: "intro-5-pohlhausen",
      title: "Pohlhausen Quartic Velocity Family and Rayleigh Inflection Instability",
      category: "theory",
      formula:
        "\\frac{u}{U_e} = (2\\eta - 2\\eta^3 + \\eta^4) + \\frac{\\Lambda}{6}\\eta(1 - \\eta)^3, \\qquad \\Lambda = \\frac{\\delta^2}{\\nu}\\frac{dU_e}{dx} \\in [-12, +12]",
      markdown:
        "Pohlhausen fits a quartic polynomial in $\\eta = y/\\delta$ matching five conditions: no-slip $u(0) = 0$, wall curvature $\\mu u''(0) = dp/dx$, and smooth outer matching $u(1) = U_e, u'(1) = u''(1) = 0$ [@pope2000]. For $\\Lambda > +12$, the polynomial unphysically overshoots $u > U_e$; for $\\Lambda < 0$ (adverse gradient), an interior inflection point $u''(\\eta_i) = 0$ appears, triggering inviscid **Rayleigh inflectional instability** that accelerates transition to turbulence (often forming a laminar separation bubble with turbulent reattachment). At $\\Lambda = -12$, wall slope $u'(0) = 2 + \\Lambda/6$ hits exact zero, marking incipient stall [@pope2000].",
      citations: ["pope2000"]
    },
    {
      id: "dd-intro-6-howarth",
      slideId: "intro-6-howarth",
      title: "Closed-Form Derivation of Howarth's Linear Deceleration Benchmark",
      category: "theory",
      formula:
        "\\theta^2(x) = \\frac{0.45\\nu}{U_e^6}\\int_0^x U_0^5\\left(1 - \\frac{\\xi}{L}\\right)^5 d\\xi = \\frac{0.075\\nu L}{U_0}\\left[\\left(1-\\frac{x}{L}\\right)^{-6} - 1\\right]",
      markdown:
        "Substituting Howarth's linear ramp $U_e(x) = U_0(1 - x/L)$ ($dU_e/dx = -U_0/L$) into Thwaites' quadrature integrates cleanly in closed form to $\\lambda_\\theta(x) = -0.075[(1 - x/L)^{-6} - 1]$ [@pope2000]. Setting $\\lambda_\\theta = -0.09$ gives $(1 - x_{\\text{sep}}/L)^{-6} = 2.2$, or $x_{\\text{sep}}/L \\approx 0.1231$, within `2.5%` of Howarth's exact power-series solution of the full Prandtl PDE ($x_{\\text{sep}}/L \\approx 0.120$). Notice that $\\nu$ cancels out completely for laminar flow, making Howarth's ramp a pure, Reynolds-independent verification yardstick for viscous CFD codes [@ferziger2020].",
      citations: ["pope2000", "ferziger2020"]
    },
    {
      id: "dd-step-1-panel-kutta",
      slideId: "panel-kutta",
      title: "2D Source-Vortex Panel Linear System and d'Alembert's Paradox",
      category: "systems",
      formula:
        "\\sum_{j=1}^{N} A_{ij} q_j + \\gamma B_i = -\\mathbf{U}_\\infty\\cdot\\mathbf{n}_i, \\qquad U_{t,1} + U_{t,N} = 0",
      markdown:
        "A 44-panel Hess-Smith solver distributes constant source strength $q_j$ on each panel plus a shared vortex sheet $\\gamma$, solving a $(44 + 1) \\times (44 + 1)$ dense linear system for zero normal velocity at panel midpoints plus the Kutta exit condition [@anderson2010]. Cosine panel clustering near nose and tail resolves high leading-edge curvature with minimal panels. Pure inviscid potential flow predicts exact zero drag (**d'Alembert's paradox**); only coupling outer speeds $U_e(s)$ to a viscous boundary-layer march recovers realistic friction and separation drag [@ferziger2020].",
      citations: ["anderson2010", "ferziger2020"]
    },
    {
      id: "dd-bridge-inviscid-to-bl",
      slideId: "bridge-inviscid-to-bl",
      title: "Von Karman Momentum Integral Equation and Shape Factor H",
      category: "theory",
      formula:
        "\\frac{d\\theta}{ds} + (2 + H)\\frac{\\theta}{U_e}\\frac{dU_e}{ds} = \\frac{C_f}{2}, \\qquad H = \\frac{\\delta^*}{\\theta}",
      markdown:
        "Integrating Prandtl's boundary-layer equation across $y \\in [0, \\infty)$ eliminates wall-normal velocity $v$ and yields the **von Karman momentum integral equation**, coupling momentum thickness growth $d\\theta/ds$, shape factor $H = \\delta^*/\\theta$ (displacement over momentum thickness), external deceleration $dU_e/ds$, and skin friction $C_f$ [@pope2000]. Because $(2 + H)$ multiplies the adverse deceleration term, a rising shape factor ($H > 3.5$ laminar, $H > 2.4$ turbulent) creates a positive feedback loop that accelerates momentum-thickness growth straight into separation [@anderson2010].",
      citations: ["pope2000", "anderson2010"]
    },
    {
      id: "dd-step-2-pohlhausen-curvature",
      slideId: "pohlhausen-curvature",
      title: "Viscous-Inviscid Interaction and Avoiding the Goldstein Singularity",
      category: "systems",
      formula:
        "v_n(s) = \\frac{d}{ds}\\!\\big(U_e(s)\\,\\delta^*(s)\\big), \\qquad \\lambda_\\theta = \\frac{\\theta^2}{\\nu}\\frac{dU_e}{ds} \\le -0.09",
      markdown:
        "When a boundary layer thickens rapidly approaching stall, its displacement thickness $\\delta^*$ pushes outer streamlines outward like a surface transpiration velocity $v_n = d(U_e\\delta^*)/ds$, relieving the suction peak in a tight feedback loop [@ferziger2020]. Prescribing a fixed outer $U_e(s)$ across $C_f \\to 0$ triggers the **Goldstein square-root singularity** where $d\\delta^*/ds \\to \\infty$. Production airfoil codes such as XFOIL solve the inviscid panel equations and integral boundary layer simultaneously in a coupled Newton system, sailing cleanly through laminar separation bubbles and trailing-edge stall [@ferziger2020; @dixon2014turbo].",
      citations: ["ferziger2020", "dixon2014turbo"]
    },
    {
      id: "dd-bridge-wing-to-howarth",
      slideId: "bridge-wing-to-howarth",
      title: "Thwaites Universal Correlation Functions l(λθ) and H(λθ)",
      category: "theory",
      formula:
        "\\frac{U_e}{\\nu}\\frac{d(\\theta^2)}{ds} \\approx 0.45 - 6\\lambda_\\theta, \\qquad C_f = \\frac{2\\nu U_e}{U_\\infty^2\\theta}\\,l(\\lambda_\\theta)",
      markdown:
        "Thwaites compiled exact laminar similarity and non-similar boundary-layer solutions and discovered that the nonlinear term $2[l(\\lambda_\\theta) - (H(\\lambda_\\theta) + 2)\\lambda_\\theta]$ collapses tightly onto the linear fit $0.45 - 6\\lambda_\\theta$ [@pope2000]. Multiplying by the integrating factor $U_e^5$ reduces the nonlinear ODE to one explicit quadrature from stagnation ($\\theta_0^2 = 0.075\\nu / (dU_e/ds)_0$). Universal curves $l(\\lambda_\\theta)$ and $H(\\lambda_\\theta)$ then recover $C_f$ and $\\delta^*$ within `3%` of full PDE solutions across arbitrary smooth laminar wings [@pope2000].",
      citations: ["pope2000"]
    },
    {
      id: "dd-step-3-thwaites-howarth",
      slideId: "thwaites-howarth",
      title: "Verification vs Validation on Analytical CFD Benchmarks",
      category: "systems",
      formula:
        "\\epsilon_{\\text{ver}} = \\left|\\frac{x_{\\text{sep,num}} - x_{\\text{sep,exact}}}{x_{\\text{sep,exact}}}\\right| \\ll 10^{-3}",
      markdown:
        "In computational engineering, **verification** proves a solver integrates its mathematical equations right, whereas **validation** tests whether those equations match wind-tunnel physics [@ferziger2020]. Testing Thwaites' numerical quadrature against the closed-form Howarth separation point $1 - 2.2^{-1/6}$ performs strict code verification: any quadrature-order defect, missing factor of two, or buggy stagnation initialization immediately shifts $x_{\\text{sep}}/L$ away from `0.1231`, catching bugs long before noisy wind-tunnel validation begins [@ferziger2020].",
      citations: ["ferziger2020"]
    },
    {
      id: "dd-bridge-laminar-to-turbulent",
      slideId: "bridge-laminar-to-turbulent",
      title: "Head's Turbulent Entrainment Method and Shape Factor H1",
      category: "theory",
      formula:
        "\\frac{d}{ds}\\big(U_e\\,\\theta\\,H_1\\big) = U_e\\,F(H_1), \\qquad H_1 = \\frac{\\delta - \\delta^*}{\\theta}, \\qquad C_f = 0.246\\times 10^{-0.678 H}\\mathrm{Re}_\\theta^{-0.268}",
      markdown:
        "To model turbulent boundary layers without a full 3D RANS grid, **Head's entrainment method** pairs the von Karman momentum integral with an empirical transport equation for the rate $F(H_1)$ at which outer potential air is entrained into the turbulent shear layer [@ferziger2020]. Coupled with the Ludwieg-Tillmann skin-friction law, turbulent mixing keeps attached shape factor $H$ near `1.3` to `1.5` instead of letting it climb past `2.4`, enabling wings and compressor blades to endure far steeper adverse pressure gradients before detaching [@dixon2014turbo].",
      citations: ["ferziger2020", "dixon2014turbo"]
    },
    {
      id: "dd-step-4-turbulent-stall-drag",
      slideId: "turbulent-stall-drag",
      title: "Squire-Young Wake Drag and Turbomachinery Stall Margin",
      category: "systems",
      formula:
        "C_d = C_{d,f} + C_{d,p}, \\qquad C_{d,\\text{SY}} = \\frac{2\\theta_{\\text{TE}}}{c}\\left(\\frac{U_{e,\\text{TE}}}{U_\\infty}\\right)^{(H_{\\text{TE}}+5)/2}",
      markdown:
        "Near design cruise on streamlined wings, viscous skin friction $C_{d,f}$ dominates total drag; once adverse pressure triggers separation, trailing-edge momentum thickness $\\theta_{\\text{TE}}$ balloons and Squire-Young wake drag $C_{d,\\text{SY}}$ (mostly form pressure drag $C_{d,p}$) leaps by `5` to `10x` [@dixon2014turbo]. Note the modeling edge case: Squire-Young assumes an attached or mildly separated trailing-edge wake and underpredicts bluff deep-stall drag once massive shedding dominates. Engineers deploy vortex generators or trip strips selectively whenever preventing separation saves far more $C_{d,p}$ than the extra turbulent $C_{d,f}$ costs [@dixon2014turbo; @ferziger2020].",
      citations: ["dixon2014turbo", "ferziger2020"]
    }
  ],
  initSim: (params) => ({
    probeXc: clamp(Number(params.probeXc ?? 0.48), 0.05, 0.95),
    aoaOverride: null,
    camberOverride: null,
    probeXcOverride: null,
    howarthXLOverride: null,
    lastParamAoa: Number(params.aoaDeg ?? 5.0),
    lastParamCamber: Number(params.camberPct ?? 2.0),
    lastParamProbeXc: Number(params.probeXc ?? 0.48),
    lastParamHowarthXL: Number(params.howarthXL ?? 0.15),
    flowPhase: 0,
    lastAeroKey: "",
    cachedAero: null,
    cachedHowarth: null
  }),
  stepSim: (sim, dt) => {
    sim.flowPhase = (sim.flowPhase + dt * 0.9) % 1000;
  },
  resetSim: (sim, params) => {
    sim.probeXc = clamp(Number(params.probeXc ?? 0.48), 0.05, 0.95);
    sim.aoaOverride = null;
    sim.camberOverride = null;
    sim.probeXcOverride = null;
    sim.howarthXLOverride = null;
    sim.lastParamAoa = Number(params.aoaDeg ?? 5.0);
    sim.lastParamCamber = Number(params.camberPct ?? 2.0);
    sim.lastParamProbeXc = Number(params.probeXc ?? 0.48);
    sim.lastParamHowarthXL = Number(params.howarthXL ?? 0.15);
    sim.flowPhase = 0;
    sim.lastAeroKey = "";
    sim.cachedAero = null;
  },
  getHud: (sim, params) => {
    const mode = String(params.mode ?? "airfoil");
    if (mode === "howarth") {
      const hw = getHowarthResult(sim);
      const xProbe = getEffectiveHowarthXL(sim, params);
      let idx = 0;
      let bd = Infinity;
      for (let i = 0; i < hw.xOverL.length; i++) {
        const d = Math.abs(hw.xOverL[i] - xProbe);
        if (d < bd) {
          bd = d;
          idx = i;
        }
      }
      const sep = hw.xOverL[idx] >= hw.xSepOverL;
      return [
        { label: "Howarth x_sep/L", value: hw.xSepOverL.toFixed(4), tone: "orange" },
        { label: "Exact 1-2.2^-1/6", value: hw.xSepExact.toFixed(4), tone: "blue" },
        { label: "Probe λθ", value: hw.lambdaNumeric[idx].toFixed(3), tone: sep ? "red" : "green" },
        { label: "Probe Status", value: sep ? "Separated" : "Attached", tone: sep ? "red" : "green" }
      ];
    }

    const aero = getAeroResult(sim, params);
    const sepStr = aero.xSepUpper !== null ? `${(aero.xSepUpper * 100).toFixed(0)}% c` : "Attached";
    return [
      { label: "Lift Cl", value: aero.cl.toFixed(2), tone: "blue" },
      { label: "Drag Cd (counts)", value: Math.round(aero.cdTotal * 1e4).toString(), tone: aero.stalled ? "red" : "ink" },
      { label: "L / D", value: aero.lOverD.toFixed(1), tone: aero.stalled ? "amber" : "green" },
      { label: "Upper Sep", value: sepStr, tone: aero.xSepUpper !== null ? "orange" : "green" }
    ];
  },
  getHandles: (safe, state) => {
    const outer = insetSafe(safe, 16);
    const mode = String(state.params.mode ?? "airfoil");
    const showCp = hasLayer(state, "cp");
    const showCf = hasLayer(state, "cf");
    const showPohlhausen = hasLayer(state, "pohlhausen");
    const showBottom = mode === "howarth" ? true : showCp || showCf || showPohlhausen;
    const { topBox } = airfoilLayout(outer, showBottom, showPohlhausen);
    state.sim._airfoilTopBox = topBox;
    const inner = innerFromPanel(topBox, outer.fullW, outer.fullH);

    if (mode === "howarth") {
      const hw = getHowarthResult(state.sim);
      const xProbe = getEffectiveHowarthXL(state.sim, state.params);
      const padL = 44;
      const padR = 16;
      const padT = 14;
      const padB = 24;
      const pw = Math.max(40, inner.w - padL - padR);
      const ph = Math.max(30, inner.h - padT - padB);
      let idx = 0;
      let bd = Infinity;
      for (let i = 0; i < hw.xOverL.length; i++) {
        const d = Math.abs(hw.xOverL[i] - xProbe);
        if (d < bd) {
          bd = d;
          idx = i;
        }
      }
      const px = inner.x + padL + (xProbe / 0.30) * pw;
      const py = inner.y + padT + ((0.02 - clamp(hw.lambdaNumeric[idx], -0.18, 0.02)) / 0.20) * ph;
      return [
        {
          id: "probe",
          x: clamp(px, inner.x + padL + 6, inner.x + padL + pw - 6),
          y: clamp(py, inner.y + 14, inner.y + inner.h - 14),
          radius: 8,
          label: `x/L=${xProbe.toFixed(3)}`
        }
      ];
    }

    const aoaDeg = getEffectiveAoa(state.sim, state.params);
    const camberPct = getEffectiveCamber(state.sim, state.params);
    const probeXc = getEffectiveProbeXc(state.sim, state.params);
    const aero = getAeroResult(state.sim, state.params);
    const { toScreen } = airfoilScreenMap(inner, aoaDeg);

    const tePt = toScreen(1.0, 0.0);
    const midSample = sampleUpperAtXc(aero, 0.25);
    const cambPt = toScreen(midSample.xc, midSample.yc);
    const probeSample = sampleUpperAtXc(aero, probeXc);
    const probePt = toScreen(probeSample.xc, probeSample.yc);

    const allHandles: DragHandle[] = [
      {
        id: "aoa",
        x: clamp(tePt.x, inner.x + 16, inner.x + inner.w - 16),
        y: clamp(tePt.y, inner.y + 16, inner.y + inner.h - 16),
        radius: 8,
        label: `α=${aoaDeg.toFixed(1)}°`
      },
      {
        id: "camber",
        x: clamp(cambPt.x, inner.x + 16, inner.x + inner.w - 16),
        y: clamp(cambPt.y, inner.y + 16, inner.y + inner.h - 16),
        radius: 8,
        label: `Camber ${camberPct.toFixed(1)}%`
      },
      {
        id: "probe",
        x: clamp(probePt.x, inner.x + 16, inner.x + inner.w - 16),
        y: clamp(probePt.y - 16, inner.y + 16, inner.y + inner.h - 16),
        radius: 8,
        label: `x/c=${probeSample.xc.toFixed(2)}`
      }
    ];
    return state.mode === "guided"
      ? allHandles.filter((h) => isHandleFocused(state, h.id))
      : allHandles;
  },
  onDrag: (handleId, ctx, sim) => {
    const outer = insetSafe(ctx.safe, 16);
    const topBox = sim._airfoilTopBox ?? airfoilLayout(outer, true, true).topBox;
    const inner = innerFromPanel(topBox, outer.fullW, outer.fullH);
    const mode = String(ctx.params.mode ?? "airfoil");

    if (mode === "howarth") {
      if (handleId === "probe") {
        const padL = 44;
        const padR = 16;
        const pw = Math.max(40, inner.w - padL - padR);
        const frac = clamp((ctx.x - (inner.x + padL)) / pw, 0.05, 0.95);
        sim.howarthXLOverride = clamp(frac * 0.30, 0.015, 0.285);
      }
      return;
    }

    const aoaDeg = getEffectiveAoa(sim, ctx.params);
    const { chordPx, pivotX, pivotY } = airfoilScreenMap(inner, aoaDeg);

    if (handleId === "aoa") {
      const dx = Math.max(40, ctx.x - pivotX);
      const dy = ctx.y - pivotY;
      const deg = (Math.atan2(dy, dx) * 180) / Math.PI;
      sim.aoaOverride = clamp(deg, -4, 18);
      return;
    }

    if (handleId === "camber") {
      const relY = pivotY - ctx.y;
      const frac = clamp(relY / (chordPx * 0.14), 0, 1);
      sim.camberOverride = clamp(frac * 6.0, 0, 6);
      return;
    }

    if (handleId === "probe") {
      const leX = pivotX - 0.25 * chordPx;
      const frac = clamp((ctx.x - leX) / chordPx, 0.05, 0.95);
      sim.probeXc = frac;
      sim.probeXcOverride = frac;
    }
  },
  draw: (ctx, safe, state) => {
    const outer = insetSafe(safe, 16);
    const mode = String(state.params.mode ?? "airfoil");
    const showCp = hasLayer(state, "cp");
    const showCf = hasLayer(state, "cf");
    const showPohlhausen = hasLayer(state, "pohlhausen");
    const showBottom = mode === "howarth" ? true : showCp || showCf || showPohlhausen;
    const { topBox, botBox } = airfoilLayout(outer, showBottom, showPohlhausen);
    state.sim._airfoilTopBox = topBox;
    const probeXc = getEffectiveProbeXc(state.sim, state.params);

    if (mode === "howarth") {
      const hw = getHowarthResult(state.sim);
      const topInner = drawPanelFrame(
        ctx,
        topBox.x,
        topBox.y,
        topBox.w,
        topBox.h,
        "Howarth Ramp: Ue(x) = U₀(1 - x/L)",
        `x_sep/L = ${hw.xSepOverL.toFixed(4)} (Exact ${hw.xSepExact.toFixed(4)})`,
        PALETTE.orange
      );

      ctx.save();
      ctx.beginPath();
      ctx.rect(topInner.x, topInner.y, topInner.w, topInner.h);
      ctx.clip();

      const padL = 42;
      const padR = 14;
      const padT = 14;
      const padB = 22;
      const pw = Math.max(40, topInner.w - padL - padR);
      const ph = Math.max(28, topInner.h - padT - padB);
      const xOf = (xL: number) => topInner.x + padL + (clamp(xL, 0, 0.30) / 0.30) * pw;
      const yOfLam = (lam: number) =>
        topInner.y + padT + ((0.02 - clamp(lam, -0.18, 0.02)) / 0.20) * ph;

      // Separation line lambda = -0.09
      const ySep = yOfLam(-0.09);
      ctx.fillStyle = "rgba(227, 73, 72, 0.07)";
      ctx.fillRect(topInner.x + padL, ySep, pw, topInner.y + padT + ph - ySep);
      ctx.strokeStyle = PALETTE.red;
      ctx.setLineDash([5, 4]);
      ctx.lineWidth = 1.4;
      ctx.beginPath();
      ctx.moveTo(topInner.x + padL, ySep);
      ctx.lineTo(topInner.x + padL + pw, ySep);
      ctx.stroke();
      ctx.setLineDash([]);

      // Numerical lambda_theta curve
      ctx.beginPath();
      for (let i = 0; i < hw.xOverL.length; i++) {
        if (hw.xOverL[i] > 0.30) break;
        const px = xOf(hw.xOverL[i]);
        const py = yOfLam(hw.lambdaNumeric[i]);
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }
      ctx.strokeStyle = PALETTE.blue;
      ctx.lineWidth = 2.4;
      ctx.stroke();

      // Separation marker
      const sepX = xOf(hw.xSepOverL);
      ctx.beginPath();
      ctx.arc(sepX, ySep, 5.5, 0, Math.PI * 2);
      ctx.fillStyle = PALETTE.orange;
      ctx.fill();
      ctx.strokeStyle = PALETTE.white;
      ctx.lineWidth = 1.5;
      ctx.stroke();

      const xProbe = getEffectiveHowarthXL(state.sim, state.params);
      ctx.strokeStyle = PALETTE.purple;
      ctx.setLineDash([4, 3]);
      ctx.lineWidth = 1.3;
      ctx.beginPath();
      ctx.moveTo(xOf(xProbe), topInner.y + padT);
      ctx.lineTo(xOf(xProbe), topInner.y + padT + ph);
      ctx.stroke();
      ctx.setLineDash([]);

      const topBounds = {
        x: topInner.x + 2,
        y: topInner.y + 2,
        w: Math.max(40, topInner.w - 4),
        h: Math.max(30, topInner.h - 4)
      };
      drawPillLabel(
        ctx,
        topInner.w < 420 ? `Sep ${hw.xSepOverL.toFixed(3)}` : `Separation x/L = ${hw.xSepOverL.toFixed(3)}`,
        sepX + 10,
        ySep - 16,
        {
          align: "left",
          color: PALETTE.orange,
          border: PALETTE.orange,
          bounds: topBounds
        }
      );
      drawPillLabel(
        ctx,
        topInner.w < 420 ? "λθ=-0.09" : "λθ = -0.09 limit",
        topInner.x + padL + pw - 4,
        ySep + 14,
        {
          align: "right",
          color: PALETTE.red,
          border: `${PALETTE.red}55`,
          bounds: topBounds
        }
      );

      // Axis ticks
      ctx.font = "500 9.5px ui-monospace, monospace";
      ctx.fillStyle = PALETTE.sub;
      ctx.textAlign = "center";
      for (const t of [0, 0.06, 0.12, 0.18, 0.24, 0.30]) {
        ctx.fillText(t.toFixed(2), xOf(t), topInner.y + topInner.h - 5);
      }
      ctx.textAlign = "right";
      for (const lv of [0, -0.05, -0.09, -0.15]) {
        ctx.fillText(lv.toFixed(2), topInner.x + padL - 6, yOfLam(lv) + 3);
      }
      ctx.restore();

      // Bottom pane: Ue(x)/U0 & scaled Cf
      const hwBot = botBox!;
      const botInner = drawPanelFrame(
        ctx,
        hwBot.x,
        hwBot.y,
        hwBot.w,
        hwBot.h,
        "Howarth Edge Velocity Ue/U₀ & Cf",
        "Probe drags across attached → separated transition",
        PALETTE.blue
      );

      ctx.save();
      ctx.beginPath();
      ctx.rect(botInner.x, botInner.y, botInner.w, botInner.h);
      ctx.clip();

      const pillsH = drawPillRow(
        ctx,
        [
          { text: "Ue/U₀ (ramp)", color: PALETTE.blue, border: `${PALETTE.blue}55` },
          { text: "Cf (→0 at 0.123)", color: PALETTE.green, border: `${PALETTE.green}55` }
        ],
        botInner.x + padL,
        botInner.y + 10,
        Math.max(40, botInner.w - padL - padR),
        { align: "left", gapX: 6, rowH: 18 }
      );

      const bPadT = Math.max(20, pillsH + 6);
      const bPadR = 26;
      const bpw = Math.max(40, botInner.w - padL - bPadR);
      const bph = Math.max(24, botInner.h - bPadT - padB);
      const bxOf = (xL: number) => botInner.x + padL + (clamp(xL, 0, 0.30) / 0.30) * bpw;
      const byOf = (v: number) => botInner.y + bPadT + (1 - clamp(v, 0, 1.1) / 1.1) * bph;

      ctx.beginPath();
      for (let i = 0; i < hw.xOverL.length; i++) {
        if (hw.xOverL[i] > 0.30) break;
        const px = bxOf(hw.xOverL[i]);
        const py = byOf(hw.ueOverU0[i]);
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }
      ctx.strokeStyle = PALETTE.blue;
      ctx.lineWidth = 2.2;
      ctx.stroke();

      ctx.beginPath();
      for (let i = 1; i < hw.xOverL.length; i++) {
        if (hw.xOverL[i] > 0.30) break;
        const px = bxOf(hw.xOverL[i]);
        const py = byOf(clamp(hw.cfScaled[i] * 0.25, 0, 1.05));
        if (i === 1) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }
      ctx.strokeStyle = PALETTE.green;
      ctx.lineWidth = 2.2;
      ctx.stroke();

      ctx.strokeStyle = PALETTE.purple;
      ctx.setLineDash([4, 3]);
      ctx.beginPath();
      ctx.moveTo(bxOf(xProbe), botInner.y + bPadT);
      ctx.lineTo(bxOf(xProbe), botInner.y + bPadT + bph);
      ctx.stroke();
      ctx.setLineDash([]);

      // Y and X axis ticks
      ctx.font = "500 9.5px ui-monospace, monospace";
      ctx.fillStyle = PALETTE.blue;
      ctx.textAlign = "right";
      for (const uv of [0.0, 0.5, 1.0]) {
        ctx.fillText(uv.toFixed(1), botInner.x + padL - 6, byOf(uv) + 3);
      }
      ctx.font = "500 8.5px ui-monospace, monospace";
      ctx.fillStyle = PALETTE.green;
      ctx.textAlign = "left";
      for (const cfTick of bph >= 42 ? [0, 2, 4] : [0, 4]) {
        ctx.fillText(cfTick.toFixed(0), botInner.x + padL + bpw + 5, byOf(cfTick * 0.25) + 3);
      }
      ctx.font = "500 9.5px ui-monospace, monospace";
      ctx.fillStyle = PALETTE.sub;
      ctx.textAlign = "center";
      for (const t of [0, 0.06, 0.12, 0.18, 0.24, 0.30]) {
        ctx.fillText(t.toFixed(2), bxOf(t), botInner.y + botInner.h - 5);
      }

      ctx.restore();

      const handles = lab14AirfoilSeparation.getHandles!(safe, state);
      for (const h of handles) {
        drawDragHandle(ctx, h, {
          hovered: state.hoveredHandle === h.id,
          active: state.activeHandle === h.id,
          accent: PALETTE.purple,
          labelOffsetY: h.y < topInner.y + 30 ? 22 : -22,
          bounds: topInner
        });
      }
      return;
    }

    // ========================================================================
    // AIRFOIL VORTEX-PANEL + COUPLED THWAITES / HEAD BL MODE
    // ========================================================================
    const aoaDeg = getEffectiveAoa(state.sim, state.params);
    const camberPct = getEffectiveCamber(state.sim, state.params);
    const thicknessPct = clamp(Number(state.params.thicknessPct ?? 12), 6, 20);
    const aero = getAeroResult(state.sim, state.params);

    const topInner = drawPanelFrame(
      ctx,
      topBox.x,
      topBox.y,
      topBox.w,
      topBox.h,
      `NACA ${Math.round(camberPct)}4${Math.round(thicknessPct).toString().padStart(2, "0")}: Kutta & BL`,
      `α=${aoaDeg.toFixed(1)}° · Cl=${aero.cl.toFixed(2)} · Cd=${Math.round(aero.cdTotal * 1e4)} cts`,
      aero.stalled ? PALETTE.red : PALETTE.blue
    );

    const { chordPx, toScreen } = airfoilScreenMap(topInner, aoaDeg);
    const handles = lab14AirfoilSeparation.getHandles!(safe, state);

    ctx.save();
    ctx.beginPath();
    ctx.rect(topInner.x, topInner.y, topInner.w, topInner.h);
    ctx.clip();

    // Animated streamlines deflected smoothly around airfoil circulation
    const nStreams = 7;
    for (let s = 0; s < nStreams; s++) {
      const yFrac = (s + 0.7) / (nStreams + 0.4);
      const yBase = lerp(topInner.y + 18, topInner.y + topInner.h - 18, yFrac);
      const distFromMid = yBase - topInner.cy;
      ctx.beginPath();
      for (let i = 0; i <= 44; i++) {
        const fx = i / 44;
        const sx = topInner.x + fx * topInner.w;
        const xcApprox = (sx - (topInner.x + topInner.w * 0.22)) / chordPx;
        const bodyBump =
          Math.exp(-Math.pow((xcApprox - 0.38) / 0.45, 2)) *
          (distFromMid >= 0 ? 18 : -22) *
          Math.exp(-Math.abs(distFromMid) / 65);
        const circDeflect = -aero.cl * 9 * Math.tanh((xcApprox - 0.25) * 2.2) * Math.exp(-Math.abs(distFromMid) / 90);
        const sy = yBase + bodyBump + circDeflect;
        if (i === 0) ctx.moveTo(sx, sy);
        else ctx.lineTo(sx, sy);
      }
      ctx.strokeStyle = "rgba(42, 120, 214, 0.22)";
      ctx.lineWidth = 1.25;
      ctx.stroke();

      // Advected particle
      const tracerFx = ((state.sim.flowPhase * 0.42 + s * 0.17) % 1);
      const tx = topInner.x + tracerFx * topInner.w;
      const xcApprox = (tx - (topInner.x + topInner.w * 0.22)) / chordPx;
      const bodyBump =
        Math.exp(-Math.pow((xcApprox - 0.38) / 0.45, 2)) *
        (distFromMid >= 0 ? 18 : -22) *
        Math.exp(-Math.abs(distFromMid) / 65);
      const circDeflect = -aero.cl * 9 * Math.tanh((xcApprox - 0.25) * 2.2) * Math.exp(-Math.abs(distFromMid) / 90);
      ctx.fillStyle = PALETTE.blue;
      ctx.beginPath();
      ctx.arc(tx, yBase + bodyBump + circDeflect, 2.2, 0, Math.PI * 2);
      ctx.fill();
    }

    // Boundary-layer displacement envelope on upper surface (magnified cleanly)
    const blScale = 14.0;
    ctx.beginPath();
    for (let i = 0; i < aero.panel.xcUpper.length; i++) {
      const xc = aero.panel.xcUpper[i];
      const yc = aero.panel.ycUpper[i];
      const sepBoost = aero.blUpper.sepIndex !== null && i >= aero.blUpper.sepIndex ? (i - aero.blUpper.sepIndex) * 0.008 : 0;
      const disp = clamp(aero.blUpper.deltaStarOverC[i] * blScale + sepBoost, 0.004, 0.14);
      const pt = toScreen(xc, yc + disp);
      if (i === 0) ctx.moveTo(pt.x, pt.y);
      else ctx.lineTo(pt.x, pt.y);
    }
    for (let i = aero.panel.xcUpper.length - 1; i >= 0; i--) {
      const pt = toScreen(aero.panel.xcUpper[i], aero.panel.ycUpper[i]);
      ctx.lineTo(pt.x, pt.y);
    }
    ctx.closePath();
    ctx.fillStyle = aero.stalled ? "rgba(227, 73, 72, 0.22)" : "rgba(27, 175, 122, 0.20)";
    ctx.fill();

    // Solid cambered airfoil body
    const geom = aero.panel.geometry;
    ctx.beginPath();
    for (let i = 0; i < geom.x.length; i++) {
      const pt = toScreen(geom.x[i], geom.y[i]);
      if (i === 0) ctx.moveTo(pt.x, pt.y);
      else ctx.lineTo(pt.x, pt.y);
    }
    ctx.closePath();
    ctx.fillStyle = "#e2e8f0";
    ctx.fill();
    ctx.strokeStyle = PALETTE.ink;
    ctx.lineWidth = 2;
    ctx.stroke();

    // Stagnation point marker
    const stagIdx = aero.panel.stagnationPanelIdx;
    const stagPt = toScreen(aero.panel.xcMid[stagIdx], aero.panel.ycMid[stagIdx]);
    ctx.beginPath();
    ctx.arc(stagPt.x, stagPt.y, 4.5, 0, Math.PI * 2);
    ctx.fillStyle = PALETTE.blue;
    ctx.fill();
    ctx.strokeStyle = PALETTE.white;
    ctx.lineWidth = 1.4;
    ctx.stroke();

    // Separation point marker & reverse wake arrow if separated
    if (aero.xSepUpper !== null && aero.blUpper.sepIndex !== null) {
      const si = aero.blUpper.sepIndex;
      const sepPt = toScreen(aero.panel.xcUpper[si], aero.panel.ycUpper[si]);
      ctx.beginPath();
      ctx.arc(sepPt.x, sepPt.y, 5.5, 0, Math.PI * 2);
      ctx.fillStyle = PALETTE.red;
      ctx.fill();
      ctx.strokeStyle = PALETTE.white;
      ctx.lineWidth = 1.5;
      ctx.stroke();

      drawPillLabel(ctx, `Sep ${(aero.xSepUpper * 100).toFixed(0)}%c`, sepPt.x - 8, sepPt.y - 20, {
        align: "right",
        color: PALETTE.red,
        border: PALETTE.red,
        bounds: { x: topInner.x + 4, y: topInner.y + 2, w: Math.max(60, topInner.w - 8), h: topInner.h - 4 }
      });

      const teWake = toScreen(0.95, 0.06);
      drawArrow(ctx, teWake.x, teWake.y, sepPt.x + 14, sepPt.y - 8, {
        color: PALETTE.red,
        lineWidth: 1.6,
        dash: [4, 3],
        headLen: 6
      });
    }

    // Dashed probe leader from probe handle to airfoil upper surface
    const probeSample = sampleUpperAtXc(aero, probeXc);
    const probeSurf = toScreen(probeSample.xc, probeSample.yc);
    const probeHandle = handles.find((h) => h.id === "probe");
    if (probeHandle) {
      drawDashedLeader(ctx, probeHandle.x, probeHandle.y, probeSurf.x, probeSurf.y, PALETTE.purple);
    }

    // Freestream U_inf reference arrow
    drawArrow(ctx, topInner.x + 16, topInner.cy, topInner.x + 68, topInner.cy, {
      color: PALETTE.slate,
      lineWidth: 2
    });
    drawPillLabel(ctx, "U∞", topInner.x + 24, topInner.y + 14, {
      color: PALETTE.slate,
      border: PALETTE.line,
      bounds: { x: topInner.x + 4, y: topInner.y + 2, w: topInner.w - 8, h: topInner.h - 4 }
    });

    if (showCf || showPohlhausen) {
      drawPillLabel(
        ctx,
        `Cd,f=${(aero.cdFriction * 1e4).toFixed(0)} · Cd,p=${(aero.cdPressure * 1e4).toFixed(0)} cts`,
        topInner.x + 6,
        topInner.y + topInner.h - 12,
        {
          align: "left",
          color: aero.stalled ? PALETTE.orange : PALETTE.green,
          border: `${aero.stalled ? PALETTE.orange : PALETTE.green}55`,
          font: "600 9.5px ui-monospace, monospace",
          padX: 6,
          padY: 2,
          bounds: { x: topInner.x + 4, y: topInner.y + 2, w: topInner.w - 8, h: topInner.h - 4 }
        }
      );
    }

    ctx.restore();

    // ========================================================================
    // BOTTOM ROW: -Cp(x/c) & Cf(x/c) (Left/Full) + Promoted Pohlhausen (Right)
    // ========================================================================
    let cpBox: BoxRect | null = null;
    let pohlBox: BoxRect | null = null;
    if (botBox) {
      const botSafe: SafeRect = {
        x: botBox.x,
        y: botBox.y,
        w: botBox.w,
        h: botBox.h,
        cx: botBox.x + botBox.w * 0.5,
        cy: botBox.y + botBox.h * 0.5,
        fullW: outer.fullW,
        fullH: outer.fullH
      };
      const showCpOrCf = showCp || showCf;
      const botPanels = computeResponsiveTwoPanels(botSafe, showCpOrCf, showPohlhausen, {
        pad: 0,
        gap: botBox.w < 460 ? 8 : 12,
        leftFrac: 0.58,
        topFrac: 0.54,
        minSideBySideW: 520
      });
      cpBox = showCpOrCf ? botPanels.left : null;
      pohlBox = showPohlhausen ? botPanels.right : null;
    }

    if (cpBox) {
      const botInner = drawPanelFrame(
        ctx,
        cpBox.x,
        cpBox.y,
        cpBox.w,
        cpBox.h,
        showCf ? "Surface -Cp(x/c) & Skin Friction Cf" : "Surface Pressure Suction -Cp(x/c)",
        `x/c=${probeSample.xc.toFixed(2)}: Cp=${probeSample.cp.toFixed(2)}`,
        PALETTE.purple
      );

      ctx.save();
      ctx.beginPath();
      ctx.rect(botInner.x, botInner.y, botInner.w, botInner.h);
      ctx.clip();

      const padL = 34;
      const padR = showCf ? 34 : 16;
      const padT = 14;
      const padB = 20;
      const pw = Math.max(40, botInner.w - padL - padR);
      const ph = Math.max(24, botInner.h - padT - padB);
      const xOfC = (xc: number) => botInner.x + padL + clamp(xc, 0, 1) * pw;

      const minNegCp = -1.1;
      const maxNegCp = 2.8;
      const yOfNegCp = (negCp: number) =>
        botInner.y + padT + (1 - (clamp(negCp, minNegCp, maxNegCp) - minNegCp) / (maxNegCp - minNegCp)) * ph;

      // Cp = 0 reference line
      const yZeroCp = yOfNegCp(0);
      ctx.strokeStyle = PALETTE.line;
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(botInner.x + padL, yZeroCp);
      ctx.lineTo(botInner.x + padL + pw, yZeroCp);
      ctx.stroke();

      // Lower surface -Cp (slate dashed)
      ctx.beginPath();
      for (let i = 0; i < aero.panel.xcLower.length; i++) {
        const px = xOfC(aero.panel.xcLower[i]);
        const py = yOfNegCp(-aero.cpLowerViscous[i]);
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }
      ctx.strokeStyle = PALETTE.sub;
      ctx.lineWidth = 1.6;
      ctx.setLineDash([4, 3]);
      ctx.stroke();
      ctx.setLineDash([]);

      // Inviscid upper -Cp (light blue dashed)
      ctx.beginPath();
      for (let i = 0; i < aero.panel.xcUpper.length; i++) {
        const px = xOfC(aero.panel.xcUpper[i]);
        const py = yOfNegCp(-aero.panel.cpUpper[i]);
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }
      ctx.strokeStyle = "rgba(42, 120, 214, 0.35)";
      ctx.lineWidth = 1.5;
      ctx.setLineDash([3, 3]);
      ctx.stroke();
      ctx.setLineDash([]);

      // Viscous upper -Cp (solid blue)
      ctx.beginPath();
      for (let i = 0; i < aero.panel.xcUpper.length; i++) {
        const px = xOfC(aero.panel.xcUpper[i]);
        const py = yOfNegCp(-aero.cpUpperViscous[i]);
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }
      ctx.strokeStyle = PALETTE.blue;
      ctx.lineWidth = 2.4;
      ctx.stroke();

      // Upper surface skin-friction Cf (solid green) gated on showCf
      const yOfCf = (cfVal: number) =>
        botInner.y + padT + (1 - clamp(cfVal * 1e3, 0, 15) / 15) * ph;
      if (showCf) {
        ctx.beginPath();
        for (let i = 0; i < aero.panel.xcUpper.length; i++) {
          const px = xOfC(aero.panel.xcUpper[i]);
          const py = yOfCf(aero.blUpper.cf[i]);
          if (i === 0) ctx.moveTo(px, py);
          else ctx.lineTo(px, py);
        }
        ctx.strokeStyle = PALETTE.green;
        ctx.lineWidth = 2.1;
        ctx.stroke();
      }

      // Probe cursor vertical line
      const probeXpx = xOfC(probeSample.xc);
      ctx.strokeStyle = PALETTE.purple;
      ctx.lineWidth = 1.3;
      ctx.setLineDash([4, 3]);
      ctx.beginPath();
      ctx.moveTo(probeXpx, botInner.y + padT);
      ctx.lineTo(probeXpx, botInner.y + padT + ph);
      ctx.stroke();
      ctx.setLineDash([]);

      // Separation line on Cp/Cf plot
      if (aero.xSepUpper !== null) {
        const sx = xOfC(aero.xSepUpper);
        ctx.strokeStyle = PALETTE.red;
        ctx.lineWidth = 1.5;
        ctx.beginPath();
        ctx.moveTo(sx, botInner.y + padT);
        ctx.lineTo(sx, botInner.y + padT + ph);
        ctx.stroke();
      }

      // Legends & axes
      ctx.font = "500 9.5px ui-monospace, monospace";
      ctx.fillStyle = PALETTE.blue;
      ctx.textAlign = "right";
      for (const val of [-1, 0, 1, 2]) {
        ctx.fillText(val.toFixed(0), botInner.x + padL - 5, yOfNegCp(val) + 3);
      }
      if (showCf) {
        ctx.fillStyle = PALETTE.green;
        ctx.textAlign = "left";
        for (const cfT of ph >= 54 ? [0, 5, 10, 15] : [0, 15]) {
          ctx.fillText(`${cfT}‰`, botInner.x + padL + pw + 4, yOfCf(cfT * 1e-3) + 3);
        }
      }
      ctx.fillStyle = PALETTE.sub;
      ctx.textAlign = "center";
      for (const xcT of [0, 0.25, 0.5, 0.75, 1.0]) {
        ctx.fillText(xcT.toFixed(2), xOfC(xcT), botInner.y + botInner.h - 4);
      }

      const cpBounds = {
        x: botInner.x + 2,
        y: botInner.y + 2,
        w: Math.max(40, botInner.w - 4),
        h: Math.max(24, botInner.h - 4)
      };
      drawPillLabel(ctx, "-Cp Upper", botInner.x + padL + 6, botInner.y + padT + 8, {
        align: "left",
        color: PALETTE.blue,
        border: `${PALETTE.blue}55`,
        font: "600 9px ui-monospace, monospace",
        padX: 6,
        padY: 2,
        bounds: cpBounds
      });
      if (showCf) {
        drawPillLabel(ctx, "Cf×10³", botInner.x + padL + pw - 6, botInner.y + padT + 8, {
          align: "right",
          color: PALETTE.green,
          border: `${PALETTE.green}55`,
          font: "600 9px ui-monospace, monospace",
          padX: 6,
          padY: 2,
          bounds: cpBounds
        });
      }

      ctx.restore();
    }

    // Promoted Inline Pohlhausen Wall Profile (Steps 2 & 4 & Sandbox)
    if (pohlBox) {
      const pohl = evaluatePohlhausenProfile({
        lambdaTheta: probeSample.lambda,
        separated: probeSample.separated
      });
      const pTone = probeSample.separated
        ? PALETTE.red
        : probeSample.lambda < 0
        ? PALETTE.amber
        : PALETTE.green;

      const pInner = drawPanelFrame(
        ctx,
        pohlBox.x,
        pohlBox.y,
        pohlBox.w,
        pohlBox.h,
        "Pohlhausen u(η)/Ue",
        `x/c=${probeSample.xc.toFixed(2)} · λθ=${probeSample.lambda.toFixed(2)}`,
        pTone
      );

      ctx.save();
      ctx.beginPath();
      ctx.rect(pInner.x, pInner.y, pInner.w, pInner.h);
      ctx.clip();

      const ppL = 26;
      const ppR = 12;
      const ppT = 14;
      const ppB = 18;
      const ppw = Math.max(40, pInner.w - ppL - ppR);
      const pph = Math.max(24, pInner.h - ppT - ppB);
      const uMin = -0.35;
      const uMax = 1.15;
      const xOfU = (u: number) => pInner.x + ppL + ((clamp(u, uMin, uMax) - uMin) / (uMax - uMin)) * ppw;
      const yOfEta = (eta: number) => pInner.y + ppT + (1 - clamp(eta, 0, 1)) * pph;
      const zeroX = xOfU(0);

      // Shaded backflow region (u < 0)
      ctx.fillStyle = "rgba(227, 73, 72, 0.08)";
      ctx.fillRect(pInner.x + ppL, pInner.y + ppT, Math.max(0, zeroX - (pInner.x + ppL)), pph);

      // u = 0 dashed axis
      ctx.strokeStyle = PALETTE.mute;
      ctx.setLineDash([3, 3]);
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(zeroX, pInner.y + ppT);
      ctx.lineTo(zeroX, pInner.y + ppT + pph);
      ctx.stroke();
      ctx.setLineDash([]);

      // Wall baseline
      ctx.strokeStyle = PALETTE.ink;
      ctx.lineWidth = 1.4;
      ctx.beginPath();
      ctx.moveTo(pInner.x + ppL, pInner.y + ppT + pph);
      ctx.lineTo(pInner.x + ppL + ppw, pInner.y + ppT + pph);
      ctx.stroke();

      // Velocity curve u(eta)/Ue
      ctx.beginPath();
      for (let i = 0; i < pohl.eta.length; i++) {
        const px = xOfU(pohl.uOverUe[i]);
        const py = yOfEta(pohl.eta[i]);
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }
      ctx.strokeStyle = pTone;
      ctx.lineWidth = 2.4;
      ctx.stroke();

      // Inflection point marker
      if (pohl.inflectionEta !== null) {
        const idx = Math.round(pohl.inflectionEta * (pohl.eta.length - 1));
        ctx.beginPath();
        ctx.arc(xOfU(pohl.uOverUe[idx]), yOfEta(pohl.eta[idx]), 4.2, 0, Math.PI * 2);
        ctx.fillStyle = PALETTE.purple;
        ctx.fill();
        ctx.strokeStyle = PALETTE.white;
        ctx.lineWidth = 1.3;
        ctx.stroke();
      }

      const statusLabel = pohl.hasBackflow
        ? "Backflow Stall"
        : pohl.inflectionEta !== null
        ? `Inflection η=${pohl.inflectionEta.toFixed(2)}`
        : "Attached ∂p/∂x<0";
      drawPillLabel(ctx, statusLabel, pInner.x + pInner.w - 6, pInner.y + 10, {
        align: "right",
        color: pTone,
        border: `${pTone}55`,
        font: "600 9px ui-monospace, monospace",
        padX: 6,
        padY: 2,
        bounds: { x: pInner.x + 2, y: pInner.y + 2, w: Math.max(40, pInner.w - 4), h: Math.max(20, pInner.h - 4) }
      });

      ctx.font = "500 9px ui-monospace, monospace";
      ctx.fillStyle = PALETTE.sub;
      ctx.textAlign = "center";
      ctx.fillText("u=0", zeroX, pInner.y + pInner.h - 4);
      ctx.fillText("Ue", xOfU(1), pInner.y + pInner.h - 4);
      ctx.textAlign = "right";
      ctx.fillText("δ", pInner.x + ppL - 5, pInner.y + ppT + 8);

      ctx.restore();
    }

    // Drag handles drawn last on top
    for (const h of handles) {
      const accent =
        h.id === "aoa" ? PALETTE.orange : h.id === "camber" ? PALETTE.blue : PALETTE.purple;
      const labelOffsetY =
        h.id === "camber"
          ? 22
          : h.id === "probe"
          ? -22
          : h.y < topInner.y + 34
          ? 22
          : -22;
      drawDragHandle(ctx, h, {
        hovered: state.hoveredHandle === h.id,
        active: state.activeHandle === h.id,
        accent,
        labelOffsetY,
        bounds: topInner
      });
    }
  },
  Inspector: Lab14Inspector
};
