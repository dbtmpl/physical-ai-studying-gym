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
  drawArrow,
  drawDashedLeader,
  drawDragHandle,
  drawPanelFrame,
  drawPillLabel,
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
  lastParamAoa: number;
  lastParamCamber: number;
  lastParamProbeXc: number;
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

function airfoilLayout(outer: SafeRect) {
  const topH = Math.floor((outer.h - 12) * 0.56);
  const botY = outer.y + topH + 12;
  const botH = outer.h - topH - 12;
  return {
    topBox: { x: outer.x, y: outer.y, w: outer.w, h: topH },
    botBox: { x: outer.x, y: botY, w: outer.w, h: botH }
  };
}

function innerFromPanel(box: { x: number; y: number; w: number; h: number }, fullW: number, fullH: number): SafeRect {
  const pad = 12;
  const ix = box.x + pad;
  const iy = box.y + 36;
  const iw = Math.max(40, box.w - pad * 2);
  const ih = Math.max(40, box.h - 36 - pad);
  return { x: ix, y: iy, w: iw, h: ih, cx: ix + iw * 0.5, cy: iy + ih * 0.5, fullW, fullH };
}

function airfoilScreenMap(inner: SafeRect, aoaDeg: number) {
  const chordPx = clamp(inner.w * 0.62, 160, 420);
  const pivotX = inner.x + inner.w * 0.22 + chordPx * 0.25;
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
    const xProbe = clamp(probeXc * 0.30, 0.01, 0.28);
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
      id: "intro-1-lift",
      kicker: "Aerodynamics",
      title: "How Tilting and Camber Generate Wing Lift",
      body: "Picture steady air flowing over a curved wing cross-section (NACA airfoil) of chord length c, where x/c runs from nose (0) to trailing edge (1). Tilting the nose up sets angle of attack α, while centerline curve sets camber m/c and thickness sets t/c. Air must leave the sharp trailing edge smoothly (the Kutta condition), creating net circulation Γ that speeds top air faster than bottom air. Lift coefficient Cl measures upward force, drag coefficient Cd (in drag counts, 1 ct = 0.0001) measures resistance, and L/D measures glide efficiency.",
      callout: "Green shading hugs the wing when viscous air flows cleanly from nose to tail without peeling off.",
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
      hudIndices: [0, 2],
      autoPlay: true,
      camera: { scale: 1.16, nx: 0.48, ny: 0.36 }
    },
    {
      id: "intro-2-cp-cf",
      kicker: "Surface Pressure",
      title: "Reading Inverted Suction (-Cp) and Skin Friction (Cf)",
      body: "By Bernoulli's law, fast air above the wing drops static pressure p below ambient. Dimensionless pressure coefficient Cp = 1 − (U_e / U_∞)² turns negative over the top suction zone. Aerodynamicists plot −Cp upward so the tall blue suction peak points up, matching where lift pulls hardest. Behind that peak, air must climb back uphill against rising pressure (an adverse pressure gradient, dp/dx > 0). The green curve tracks dimensionless wall friction Cf (scaled ×10³, denoted ‰); stall begins when Cf drops to zero.",
      callout: "Higher blue −Cp peaks generate stronger lift, yet force air into a steeper uphill climb toward the tail.",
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
      id: "intro-3-pohlhausen",
      kicker: "Wall Profile",
      title: "Inflection Dots, Backflow, and Wing Stall",
      body: "The bottom-right panel zooms straight into the boundary layer at the Chord Probe x/c, plotting velocity ratio u/U_e horizontally against normalized wall height η = y/δ (0 = wall, 1 = layer edge). Under rising downstream pressure (dp/dx > 0), sluggish wall fluid slows first, curving the Pohlhausen velocity profile into an S-shape with a purple inflection dot. If it pushes past zero into the shaded red zone (u < 0), air reverses backward, lifting the boundary layer off the wing into a high-drag stall wake.",
      callout: "Crossing left of the dashed u = 0 axis marks backflow reversal and local boundary-layer separation.",
      presetPatch: {
        mode: "airfoil",
        aoaDeg: 8.5,
        camberPct: 2.0,
        thicknessPct: 12,
        reynoldsExp: 5.4,
        blRegime: "laminar",
        probeXc: 0.45
      },
      visibleLayers: ["airfoil", "cp", "pohlhausen"],
      focusHandles: [],
      hudIndices: [3],
      autoPlay: true,
      camera: { scale: 1.0, nx: 0.50, ny: 0.50 }
    },
    {
      id: "intro-4-howarth",
      kicker: "Analytical Benchmark",
      title: "Exact Separation Yardstick: Howarth's Linear Ramp",
      body: "Before trusting any boundary-layer solver on curved wings, aerodynamicists test it on Howarth's classic ramp where outer flow slows linearly: U_e(x) = U₀(1 − x/L). Thwaites' momentum integral summarizes the entire uphill pressure history into one dimensionless number λθ = (θ²/ν)(dU_e/ds), where θ is momentum thickness. Exact integration hits the red dashed separation line λθ = −0.09 at x_sep/L = 1 − 2.2^(−1/6) ≈ 0.123, right where green skin friction Cf hits zero.",
      callout: "Thwaites predicts laminar separation wherever blue λθ crosses the red horizontal −0.09 threshold.",
      presetPatch: {
        mode: "howarth",
        aoaDeg: 5.0,
        camberPct: 2.0,
        thicknessPct: 12,
        reynoldsExp: 5.6,
        blRegime: "laminar",
        probeXc: 0.41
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
    probeXc: 0.48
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
      format: (v) => v.toFixed(2)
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
      params: { mode: "howarth", aoaDeg: 5.0, camberPct: 2.0, thicknessPct: 12, reynoldsExp: 5.6, blRegime: "laminar", probeXc: 0.41 }
    }
  ],
  steps: [
    {
      id: "panel-kutta",
      title: "Why Tilting Makes Lift, Until It Doesn't",
      body:
        "Starting with a gently pitched wing, let's see how lift builds before stall strikes. A 44-panel vortex solver enforces the Kutta condition (smooth exit off the sharp trailing edge), fixing circulation Γ and speeding air over the top nose into a low-pressure suction peak. Because aerodynamic plots draw −Cp upward, stronger suction climbs higher on the blue curve. Drag the AoA Pitch handle upward to ≥ 7.0° or add camber until peak −Cp exceeds 2.0.",
      tryPrompt:
        "Drag the **AoA Pitch** handle (or slider) to `≥ 7.0°`, or increase **Max Camber** until upper suction `-Cp` exceeds `2.0`.",
      presetPatch: { mode: "airfoil", blRegime: "laminar", aoaDeg: 2.0, camberPct: 2.0, thicknessPct: 12, reynoldsExp: 5.6, probeXc: 0.48 },
      visibleControls: ["aoaDeg", "camberPct"],
      visibleLayers: ["airfoil", "cp"],
      focusHandles: ["aoa", "camber"],
      hudIndices: [0, 2, 3],
      usesClock: true,
      autoPlay: true,
      camera: { scale: 1.0, nx: 0.50, ny: 0.50 },
      goal: {
        prompt: "Pitch `Angle of Attack` to `≥ 7.0°` or raise camber until peak `-Cp > 2.0`.",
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
          return `α = ${aoa.toFixed(1)}° · Peak -Cp = ${maxNegCp.toFixed(2)} (target > 2.0)`;
        }
      },
      whyExplanation:
        "Tilting the wing or adding camber forces flow off the sharp trailing edge smoothly, shifting bound circulation Γ upward and accelerating air over the top nose. Faster surface air drops static pressure into a sharp suction peak (−Cp > 2) that pulls upward as lift, while forcing downstream air to climb back uphill toward ambient pressure.",
      takeaway:
        "Tilting or cambering a foil shifts circulation to keep trailing-edge exit smooth, sharpening the upper-surface suction peak that generates lift.",
      formalization: {
        label: "Vortex-Panel Circulation & Kutta Condition",
        formula:
          "U_{t,\\text{upper}} + U_{t,\\text{lower}} = 0, \\qquad C_l = \\frac{2\\Gamma}{U_\\infty c}, \\qquad C_p = 1 - \\left(\\frac{U_e}{U_\\infty}\\right)^2",
        note:
          "A 44-panel source-vortex solver enforces zero normal wall flow plus the trailing-edge **Kutta condition**, fixing bound circulation $\\Gamma$ and surface pressure $C_p$ [@anderson2010; @ferziger2020].",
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
          body: "Step 1 showed how a tall blue −Cp suction peak creates strong lift. Behind that peak, pressure must climb back up to ambient near the trailing edge: this uphill climb is called an adverse pressure gradient (dp/dx > 0). Inside the viscous boundary layer right next to the wall, air already lost speed to friction, so positive dp/dx slows it fastest. Momentum balance gives wall curvature μ ∂²u/∂y²|_{y=0} = dp/dx > 0, bending the Pohlhausen velocity curve u(η)/U_e into an S-shape with a purple inflection dot. Once slope at the wall hits zero (Cf = 0), flow reverses backward (u < 0) and stalls.",
          callout: "Watch green skin friction Cf (scaled ×10³, labeled ‰) drop toward zero while the Pohlhausen curve pushes left into red backflow.",
          presetPatch: { mode: "airfoil", blRegime: "laminar", aoaDeg: 7.5, camberPct: 2.0, thicknessPct: 12, reynoldsExp: 5.5, probeXc: 0.45 },
          visibleLayers: ["airfoil", "cp", "pohlhausen"],
          focusHandles: [],
          hudIndices: [1, 3],
          autoPlay: true,
          camera: { scale: 1.0, nx: 0.50, ny: 0.50 }
        }
      ],
      body:
        "Pitch the wing upward (Angle of Attack α) to steepen the uphill climb behind the nose suction peak. Watch the red laminar separation line march forward ahead of x/c ≤ 0.40 as the green Cf curve touches zero, and sweep the Chord Probe past the red line to see the Pohlhausen profile bend into a purple inflection dot and cross into red backflow.",
      tryPrompt:
        "Pull **Angle of Attack** upward until laminar separation moves ahead of `x/c ≤ 0.40`, and sweep the **Chord Probe** past the red stall marker.",
      presetPatch: { mode: "airfoil", blRegime: "laminar", aoaDeg: 2.0, camberPct: 2.0, thicknessPct: 12, reynoldsExp: 5.6, probeXc: 0.42 },
      visibleControls: ["aoaDeg", "probeXc"],
      visibleLayers: ["airfoil", "cp", "pohlhausen"],
      focusHandles: ["aoa", "probe"],
      hudIndices: [0, 1, 3],
      usesClock: true,
      autoPlay: true,
      camera: { scale: 1.0, nx: 0.50, ny: 0.50 },
      goal: {
        prompt: "Raise `Angle of Attack` until upper laminar separation advances ahead of `x/c ≤ 0.40`.",
        check: (sim, params) => {
          const aero = getAeroResult(sim as AirfoilSeparationSim, params);
          return aero.xSepUpper !== null && aero.xSepUpper <= 0.40;
        },
        progressText: (sim, params) => {
          const aero = getAeroResult(sim as AirfoilSeparationSim, params);
          return aero.xSepUpper !== null
            ? `Separation at x/c = ${(aero.xSepUpper * 100).toFixed(0)}% (target ≤ 40%)`
            : "Attached (raise α)";
        }
      },
      whyExplanation:
        "Behind the nose suction peak, air climbs uphill against rising pressure (dp/dx > 0), turning wall velocity curvature positive and bending the Pohlhausen curve through an interior inflection point. Once wall shear hits zero, surface fluid reverses backward into a thick red stall wake. Pinpointing this detachment location is vital because small errors near the wall shift stall angles and drag dramatically.",
      takeaway:
        "An adverse pressure gradient bends the wall velocity profile into an S-curve inflection point and then reverses it into separation backflow.",
      formalization: {
        label: "Pohlhausen Wall Curvature & Inflection",
        formula:
          "\\mu\\left.\\frac{\\partial^2 u}{\\partial y^2}\\right|_{y=0} = \\frac{\\partial p}{\\partial x}, \\qquad \\frac{u}{U_e} = (2\\eta - 2\\eta^3 + \\eta^4) + \\frac{\\Lambda}{6}\\eta(1-\\eta)^3",
        note:
          "Whenever $\\partial p/\\partial x > 0$, wall curvature turns positive, forcing an interior inflection point before wall shear hits zero and reverses [@pope2000].",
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
          body: "Step 2 showed adverse pressure detaching a curved wing. How do engineers verify their boundary-layer code computes separation accurately? They test it on Howarth's textbook ramp, where outer flow slows in a straight line: U_e(x) = U₀(1 − x/L). Thwaites' method compresses the entire upstream velocity history into momentum thickness θ and parameter λθ = (θ²/ν)(dU_e/ds). Solving it exactly hits the red dashed separation limit λθ = −0.09 at x_sep/L = 1 − 2.2^(−1/6) ≈ 0.123.",
          callout: "Top panel plots blue λθ crossing −0.09; bottom panel shows linear velocity ramp U_e/U₀ and green skin friction Cf dropping to zero.",
          presetPatch: { mode: "howarth", blRegime: "laminar", aoaDeg: 5.0, camberPct: 2.0, thicknessPct: 12, reynoldsExp: 5.6, probeXc: 0.41 },
          visibleLayers: ["howarth"],
          focusHandles: [],
          hudIndices: [0, 1],
          autoPlay: false,
          camera: { scale: 1.0, nx: 0.50, ny: 0.50 }
        }
      ],
      body:
        "Drag the purple Howarth Probe along the blue λθ curve until it lands on the orange separation dot near x/L = 0.123 (within ±0.012). Watch the bottom panel link that exact spot to green skin friction Cf hitting zero under the straight blue velocity ramp U_e/U₀.",
      tryPrompt:
        "Drag the **Howarth Probe** onto the orange separation dot near `x/L = 0.123`.",
      presetPatch: { mode: "howarth", blRegime: "laminar", aoaDeg: 5.0, camberPct: 2.0, thicknessPct: 12, reynoldsExp: 5.6, probeXc: 0.50 },
      visibleControls: ["probeXc"],
      visibleLayers: ["howarth"],
      focusHandles: ["probe"],
      hudIndices: [0, 2, 3],
      usesClock: false,
      autoPlay: false,
      camera: { scale: 1.0, nx: 0.50, ny: 0.50 },
      goal: {
        prompt: "Position the **Howarth Probe** within `±0.012` of the exact separation point `x/L = 0.123`.",
        check: (sim, params) => {
          const hw = getHowarthResult(sim as AirfoilSeparationSim);
          const xProbe = clamp(getEffectiveProbeXc(sim as AirfoilSeparationSim, params) * 0.30, 0.01, 0.28);
          return Math.abs(xProbe - hw.xSepOverL) <= 0.012;
        },
        progressText: (sim, params) => {
          const xProbe = clamp(getEffectiveProbeXc(sim as AirfoilSeparationSim, params) * 0.30, 0.01, 0.28);
          return `Probe x/L = ${xProbe.toFixed(3)} (target 0.123 ± 0.012)`;
        }
      },
      whyExplanation:
        "Howarth's linear deceleration gives an exact analytical benchmark where Thwaites' parameter λθ crosses −0.09 at x/L ≈ 0.123. Landing on that zero-skin-friction point confirms the solver integrates adverse pressure gradients correctly before trusting it on complex wings.",
      microCheck: {
        question:
          "For Howarth's linear deceleration $U_e(x) = U_0(1 - x/L)$, what is the exact Thwaites laminar separation location $x_{\\text{sep}}/L$ where $\\lambda_\\theta = -0.09$?",
        options: [
          "$x_{\\text{sep}}/L = 1 - 2.2^{-1/6} \\approx 0.123$",
          "$x_{\\text{sep}}/L = 0.500$",
          "$x_{\\text{sep}}/L = 0.875$",
          "$x_{\\text{sep}}/L = 1.000$ (flow never separates)"
        ],
        correctIndex: 0,
        hint: "Solve $-0.075[(1 - x/L)^{-6} - 1] = -0.09$ for $x/L$.",
        explanation:
          "With $\\lambda_\\theta(x) = -0.075[(1 - x/L)^{-6} - 1] = -0.09$, we get $(1 - x/L)^{-6} = 2.2$, yielding $x_{\\text{sep}}/L = 1 - 2.2^{-1/6} \\approx 0.1231$."
      },
      takeaway:
        "Thwaites' momentum integral collapses laminar separation onto a single threshold λθ ≤ −0.09, matching Howarth's exact ramp at x/L = 0.123.",
      formalization: {
        label: "Thwaites Momentum Integral Quadrature",
        formula:
          "\\theta^2(s) = \\frac{0.45\\nu}{U_e^6(s)}\\int_0^s U_e^5(\\xi)\\,d\\xi, \\qquad \\lambda_\\theta = \\frac{\\theta^2}{\\nu}\\frac{dU_e}{ds} \\le -0.09",
        note:
          "Thwaites integrates $U_e^5$ along the surface from stagnation and predicts laminar separation wherever $\\lambda_\\theta$ crosses $-0.09$ [@pope2000].",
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
          body: "Steps 2 and 3 proved smooth laminar layers detach easily when climbing uphill pressure hills. That is why golf balls have dimples! Chaotic turbulent eddies constantly pull fast outer-stream air down to the wall (a process called turbulent entrainment), energizing sluggish near-wall fluid. Next, you return to the NACA wing stuck in laminar stall at α = 8.5° and flip Boundary Layer Closure from Thwaites Laminar to Head Turbulent to compare total drag Cd = Cd,f (friction) + Cd,p (separated wake pressure drag).",
          callout: "Turbulent mixing raises skin friction slightly yet shrinks the wide stall wake so drastically that total drag plummets.",
          presetPatch: { mode: "airfoil", blRegime: "laminar", aoaDeg: 8.5, camberPct: 2.0, thicknessPct: 12, reynoldsExp: 5.6, probeXc: 0.48 },
          visibleLayers: ["airfoil", "cp"],
          focusHandles: [],
          hudIndices: [1, 3],
          autoPlay: true,
          camera: { scale: 1.04, nx: 0.50, ny: 0.48 }
        }
      ],
      body:
        "Keep angle of attack fixed at α = 8.5° where laminar flow detaches early in red shading. Flip Boundary Layer Closure from Thwaites Laminar to Head Turbulent and watch the red stall zone retreat dramatically while drag counts (Cd × 10⁴) drop sharply.",
      tryPrompt:
        "Keep `α = 8.5°` and switch **Boundary Layer Closure** from `Thwaites Laminar` to `Head Turbulent`.",
      presetPatch: { mode: "airfoil", blRegime: "laminar", aoaDeg: 8.5, camberPct: 2.0, thicknessPct: 12, reynoldsExp: 5.6, probeXc: 0.48 },
      visibleControls: ["blRegime", "reynoldsExp"],
      visibleLayers: ["airfoil", "cp", "pohlhausen"],
      focusHandles: ["probe"],
      hudIndices: [0, 1, 2, 3],
      usesClock: true,
      autoPlay: true,
      camera: { scale: 1.0, nx: 0.50, ny: 0.50 },
      goal: {
        prompt: "Flip `Boundary Layer Closure` to `Head Turbulent` to delay separation and slash total drag.",
        check: (_sim, params) => String(params.blRegime ?? "laminar") === "turbulent",
        progressText: (sim, params) => {
          const aero = getAeroResult(sim as AirfoilSeparationSim, params);
          const sepStr = aero.xSepUpper !== null ? `${(aero.xSepUpper * 100).toFixed(0)}%c` : "Attached";
          return `Regime: ${String(params.blRegime)} · Sep=${sepStr} · Cd=${Math.round(aero.cdTotal * 1e4)} cts`;
        }
      },
      whyExplanation:
        "Switching from smooth laminar flow to Head's turbulent closure mixes fast outer-stream air down toward the wing surface, energizing sluggish near-wall fluid against rising pressure. Skin friction rises modestly, yet keeping flow attached collapses the wide low-pressure stall wake and slashes total drag dramatically.",
      microCheck: {
        question:
          "Why does a turbulent boundary layer stay attached much farther aft than a laminar layer at $\\alpha = 8.5^\\circ$?",
        options: [
          "Turbulent eddies mix fast outer-stream momentum down toward the wall",
          "Turbulent air has zero viscosity near the surface",
          "Turbulence reverses the adverse pressure gradient into a favorable one",
          "Turbulence deletes the wing's upper-surface suction peak completely"
        ],
        correctIndex: 0,
        hint: "Compare how Head's turbulent entrainment feeds high-speed fluid into the near-wall layer versus a sluggish laminar profile.",
        explanation:
          "Turbulent momentum exchange energizes near-wall fluid against rising pressure, delaying stall and cutting form pressure drag $C_{d,p}$ sharply [@dixon2014turbo; @ferziger2020]."
      },
      takeaway:
        "Turbulent eddies transport high-momentum outer air to the wall, delaying stall and slashing pressure drag far more than skin friction rises.",
      formalization: {
        label: "Total Drag Decomposition & Turbulent Entrainment",
        formula:
          "C_d = C_{d,f} + C_{d,p}, \\qquad C_{d,f} = \\int_{\\text{surf}} C_f\\,\\frac{ds}{c}",
        note:
          "Transitioning from laminar Thwaites to **Head turbulent entrainment** trades a modest rise in skin friction $C_{d,f}$ for a massive drop in separated wake pressure drag $C_{d,p}$ [@dixon2014turbo; @ferziger2020].",
        citations: ["dixon2014turbo", "ferziger2020"]
      }
    }
  ],
  masteryQuiz: [
    {
      id: "lab14-q1-inverted-cp",
      title: "Why Aerodynamic Plots Invert -Cp",
      question:
        "On the airfoil surface pressure plot, a tall upward peak in the blue −Cp curve corresponds to what physical condition on the upper wing?",
      options: [
        "Stagnation air moving at zero speed with maximum positive pressure",
        "Fast-moving air creating strong low-pressure suction pulling upward for lift",
        "Reversed backflow inside a completely stalled wake",
        "Infinite skin friction drag along the leading edge"
      ],
      correctIndex: 1,
      hint: "Recall Cp = 1 − (U_e / U_∞)²: when U_e > U_∞, Cp turns negative so −Cp turns large and positive.",
      explanation:
        "By Bernoulli's relation, higher local velocity U_e lowers static pressure p below ambient, making Cp negative. Plotting −Cp upward places the strongest suction (lift-generating low pressure) as a tall peak at the top of the chart.",
      presetPatch: { mode: "airfoil", aoaDeg: 6.0, camberPct: 3.0, thicknessPct: 12, reynoldsExp: 6.0, blRegime: "turbulent", probeXc: 0.25 },
      visibleLayers: ["airfoil", "cp"],
      hudIndices: [0, 1]
    },
    {
      id: "lab14-q2-adverse-curvature",
      title: "Wall Curvature Under Adverse Pressure Gradient",
      question:
        "Using μ (∂²u/∂y²)|_{y=0} = dp/dx, what happens to the boundary-layer velocity profile u(η) right downstream of the suction peak where pressure rises (dp/dx > 0)?",
      options: [
        "Velocity stays strictly concave everywhere with zero inflection point",
        "Wall shear stress jumps to infinity automatically",
        "Wall curvature turns positive, creating an S-shaped inflection point that leads toward Cf → 0 and backflow reversal",
        "Air stops feeling viscosity and accelerates faster than potential flow"
      ],
      correctIndex: 2,
      hint: "A positive second derivative at the wall followed by negative curvature at the outer edge forces an inflection point in between.",
      explanation:
        "Near the outer edge of the boundary layer, ∂²u/∂y² < 0 as u levels off to U_e. When dp/dx > 0 makes wall curvature ∂²u/∂y²|_{y=0} > 0, the curve must switch concavity at an interior inflection dot before reversing into separated backflow (u < 0).",
      presetPatch: { mode: "airfoil", aoaDeg: 8.5, camberPct: 2.0, thicknessPct: 12, reynoldsExp: 5.4, blRegime: "laminar", probeXc: 0.45 },
      visibleLayers: ["airfoil", "cp", "pohlhausen"],
      hudIndices: [3]
    },
    {
      id: "lab14-q3-kutta-condition",
      title: "Role of the Kutta Trailing-Edge Condition",
      question:
        "In potential-flow vortex panel modeling, what physical behavior does the Kutta condition enforce at an airfoil's sharp trailing edge?",
      options: [
        "Zero velocity everywhere along the upper curved surface",
        "A standing normal shock wave perpendicular to the trailing edge",
        "Symmetrical zero-lift circulation regardless of angle of attack α",
        "Smooth finite-velocity exit off the sharp trailing edge, fixing bound circulation Γ and lift Cl"
      ],
      correctIndex: 3,
      hint: "Without the Kutta condition, inviscid air would whip around the knife-sharp trailing edge at infinite speed.",
      explanation:
        "Real air cannot negotiate infinite curvature around a sharp trailing edge at infinite speed. Enforcing smooth tangential exit (Kutta condition) uniquely determines bound circulation Γ = (1/2) U_∞ c Cl as a function of angle of attack and camber.",
      presetPatch: { mode: "airfoil", aoaDeg: 5.0, camberPct: 2.0, thicknessPct: 12, reynoldsExp: 6.0, blRegime: "turbulent", probeXc: 0.90 },
      visibleLayers: ["airfoil", "cp"],
      hudIndices: [0, 2]
    },
    {
      id: "lab14-q4-cf-zero",
      title: "Zero Skin Friction as the Stall Signal",
      question:
        "Right at the separation point where flow begins peeling off the upper wing surface, what value does dimensionless skin friction Cf reach?",
      options: [
        "Cf = 0, because velocity slope (∂u/∂y)|_{y=0} drops to zero before turning negative in backflow",
        "Cf reaches its maximum positive peak along the whole wing",
        "Cf equals exactly Cp multiplied by chord length c",
        "Cf jumps discontinuously to +100 drag counts"
      ],
      correctIndex: 0,
      hint: "Skin friction is proportional to wall shear stress τ_w = μ (∂u/∂y)|_{y=0}.",
      explanation:
        "At the exact boundary between forward attached flow (u > 0 just above wall) and reversed backflow (u < 0 just above wall), the wall velocity slope ∂u/∂y vanishes, driving τ_w = 0 and Cf = 0.",
      presetPatch: { mode: "howarth", aoaDeg: 5.0, camberPct: 2.0, thicknessPct: 12, reynoldsExp: 5.6, blRegime: "laminar", probeXc: 0.41 },
      visibleLayers: ["howarth"],
      hudIndices: [2, 3]
    },
    {
      id: "lab14-q5-drag-tradeoff",
      title: "Skin Friction vs Pressure Drag Tradeoff",
      question:
        "Why does switching a stalled wing at α = 8.5° from laminar to turbulent boundary layer slash TOTAL drag Cd even though turbulent skin friction is higher?",
      options: [
        "Turbulent flow makes airfoil thickness t/c shrink physically",
        "Turbulent drag counts are divided by Reynolds number Re",
        "Delaying separation collapses the huge low-pressure stall wake, cutting pressure drag Cd,p far more than skin friction Cd,f rises",
        "Turbulent flow cancels gravity acting on the wing"
      ],
      correctIndex: 2,
      hint: "Recall Cd = Cd,f + Cd,p and compare the size of the separated wake behind the wing.",
      explanation:
        "Once a wing separates early, the broad dead-air wake behind it fails to recover pressure, making form pressure drag Cd,p dominate total drag by an order of magnitude. Turbulent entrainment keeps flow attached, slashing Cd,p drastically at a tiny cost in extra Cd,f.",
      presetPatch: { mode: "airfoil", aoaDeg: 8.5, camberPct: 2.0, thicknessPct: 12, reynoldsExp: 5.6, blRegime: "turbulent", probeXc: 0.48 },
      visibleLayers: ["airfoil", "cp", "pohlhausen"],
      hudIndices: [1, 2, 3]
    }
  ],
  diveDeeper: [
    {
      id: "vortex-panel-kutta",
      title: "2D Source-Vortex Panel System & Kutta Condition",
      category: "theory",
      formula:
        "\\sum_{j=1}^{N} A_{ij} q_j + \\gamma B_i = -\\mathbf{U}_\\infty\\cdot\\mathbf{n}_i, \\qquad U_{t,1} + U_{t,N} = 0",
      markdown:
        "Distributed source panels $q_j$ enforce solid-body impermeability while a bound circulation $\\gamma$ enforces finite velocity at the sharp trailing edge (**Kutta condition**) [@anderson2010]. Integrating surface pressure gives $C_l$ and $C_{p}(x/c) = 1 - (U_e/U_\\infty)^2$, with zero inviscid drag (d'Alembert's paradox) until coupled to viscous boundary layers [@ferziger2020].",
      citations: ["anderson2010", "ferziger2020"]
    },
    {
      id: "thwaites-pohlhausen",
      title: "Thwaites Quadrature & Pohlhausen Wall Curvature",
      category: "theory",
      formula:
        "\\theta^2(s) = \\frac{0.45\\nu}{U_e^6(s)}\\int_0^s U_e^5(\\xi)\\,d\\xi, \\qquad \\lambda_\\theta = \\frac{\\theta^2}{\\nu}\\frac{dU_e}{ds} \\le -0.09",
      markdown:
        "Thwaites collapses the Karman momentum integral into a single quadrature accurate across accelerating and decelerating external flows [@pope2000]. Coupling $\\lambda_\\theta$ to Pohlhausen's 4th-order polynomial $\\frac{u}{U_e} = (2\\eta - 2\\eta^3 + \\eta^4) + \\frac{\\Lambda}{6}\\eta(1-\\eta)^3$ links adverse pressure gradient directly to wall curvature $\\mu u''(0) = dp/dx$.",
      citations: ["pope2000", "anderson2010"]
    },
    {
      id: "aero-drag-separation",
      title: "Skin-Friction vs Separation Pressure Drag on Blades",
      category: "systems",
      formula:
        "C_d = C_{d,f} + C_{d,p}, \\qquad C_{d,f} = \\int_{\\text{surf}} C_f\\,\\frac{ds}{c}, \\qquad C_f = \\frac{2\\nu U_e}{U_\\infty^2 \\theta} l(\\lambda_\\theta)",
      markdown:
        "On streamlined wings and turbomachinery blades at cruise, skin friction $C_{d,f}$ dominates; once adverse pressure gradients trigger boundary-layer separation, the wake pressure fails to recover and form drag $C_{d,p}$ balloons by an order of magnitude while lift collapses [@dixon2014turbo; @ferziger2020].",
      citations: ["dixon2014turbo", "ferziger2020"]
    }
  ],
  initSim: (params) => ({
    probeXc: clamp(Number(params.probeXc ?? 0.48), 0.05, 0.95),
    aoaOverride: null,
    camberOverride: null,
    probeXcOverride: null,
    lastParamAoa: Number(params.aoaDeg ?? 5.0),
    lastParamCamber: Number(params.camberPct ?? 2.0),
    lastParamProbeXc: Number(params.probeXc ?? 0.48),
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
    sim.lastParamAoa = Number(params.aoaDeg ?? 5.0);
    sim.lastParamCamber = Number(params.camberPct ?? 2.0);
    sim.lastParamProbeXc = Number(params.probeXc ?? 0.48);
    sim.flowPhase = 0;
    sim.lastAeroKey = "";
    sim.cachedAero = null;
  },
  getHud: (sim, params) => {
    const mode = String(params.mode ?? "airfoil");
    if (mode === "howarth") {
      const hw = getHowarthResult(sim);
      const probeXc = getEffectiveProbeXc(sim, params);
      const xProbe = clamp(probeXc * 0.30, 0.01, 0.28);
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
    const { topBox } = airfoilLayout(outer);
    state.sim._airfoilTopBox = topBox;
    const inner = innerFromPanel(topBox, outer.fullW, outer.fullH);
    const mode = String(state.params.mode ?? "airfoil");

    if (mode === "howarth") {
      const hw = getHowarthResult(state.sim);
      const probeXc = getEffectiveProbeXc(state.sim, state.params);
      const xProbe = clamp(probeXc * 0.30, 0.015, 0.285);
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
        x: clamp(tePt.x, inner.x + 14, inner.x + inner.w - 14),
        y: clamp(tePt.y, inner.y + 14, inner.y + inner.h - 14),
        radius: 8,
        label: `α=${aoaDeg.toFixed(1)}°`
      },
      {
        id: "camber",
        x: clamp(cambPt.x, inner.x + 14, inner.x + inner.w - 14),
        y: clamp(cambPt.y, inner.y + 14, inner.y + inner.h - 14),
        radius: 8,
        label: `Camber ${camberPct.toFixed(1)}%`
      },
      {
        id: "probe",
        x: clamp(probePt.x, inner.x + 14, inner.x + inner.w - 14),
        y: clamp(probePt.y - 16, inner.y + 14, inner.y + inner.h - 14),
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
    const topBox = sim._airfoilTopBox ?? airfoilLayout(outer).topBox;
    const inner = innerFromPanel(topBox, outer.fullW, outer.fullH);
    const mode = String(ctx.params.mode ?? "airfoil");

    if (mode === "howarth") {
      if (handleId === "probe") {
        const padL = 44;
        const padR = 16;
        const pw = Math.max(40, inner.w - padL - padR);
        const frac = clamp((ctx.x - (inner.x + padL)) / pw, 0.05, 0.95);
        sim.probeXc = frac;
        sim.probeXcOverride = frac;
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
    const { topBox, botBox } = airfoilLayout(outer);
    state.sim._airfoilTopBox = topBox;
    const mode = String(state.params.mode ?? "airfoil");
    const probeXc = getEffectiveProbeXc(state.sim, state.params);

    if (mode === "howarth") {
      const hw = getHowarthResult(state.sim);
      const topInner = drawPanelFrame(
        ctx,
        topBox.x,
        topBox.y,
        topBox.w,
        topBox.h,
        "Howarth Linear-Deceleration Benchmark: Ue(x) = U₀(1 - x/L)",
        `x_sep/L = ${hw.xSepOverL.toFixed(4)} (Exact ${hw.xSepExact.toFixed(4)})`,
        PALETTE.orange
      );

      ctx.save();
      ctx.beginPath();
      ctx.rect(topInner.x, topInner.y, topInner.w, topInner.h);
      ctx.clip();

      const padL = 44;
      const padR = 16;
      const padT = 14;
      const padB = 24;
      const pw = topInner.w - padL - padR;
      const ph = topInner.h - padT - padB;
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

      const xProbe = clamp(probeXc * 0.30, 0.015, 0.285);
      ctx.strokeStyle = PALETTE.purple;
      ctx.setLineDash([4, 3]);
      ctx.lineWidth = 1.3;
      ctx.beginPath();
      ctx.moveTo(xOf(xProbe), topInner.y + padT);
      ctx.lineTo(xOf(xProbe), topInner.y + padT + ph);
      ctx.stroke();
      ctx.setLineDash([]);

      drawPillLabel(ctx, `Separation x/L = ${hw.xSepOverL.toFixed(3)}`, sepX + 12, ySep - 16, {
        align: "left",
        color: PALETTE.orange,
        border: PALETTE.orange
      });
      drawPillLabel(ctx, "λθ = -0.09 limit", topInner.x + padL + pw - 6, ySep + 14, {
        align: "right",
        color: PALETTE.red,
        border: `${PALETTE.red}55`
      });

      // Axis ticks
      ctx.font = "500 10px ui-monospace, monospace";
      ctx.fillStyle = PALETTE.sub;
      ctx.textAlign = "center";
      for (const t of [0, 0.06, 0.12, 0.18, 0.24, 0.30]) {
        ctx.fillText(t.toFixed(2), xOf(t), topInner.y + topInner.h - 6);
      }
      ctx.textAlign = "right";
      for (const lv of [0, -0.05, -0.09, -0.15]) {
        ctx.fillText(lv.toFixed(2), topInner.x + padL - 6, yOfLam(lv) + 3);
      }
      ctx.restore();

      // Bottom pane: Ue(x)/U0 & scaled Cf
      const botInner = drawPanelFrame(
        ctx,
        botBox.x,
        botBox.y,
        botBox.w,
        botBox.h,
        "Howarth Edge Velocity Ue/U₀ & Skin Friction Cf",
        "Probe drags across attached → separated transition",
        PALETTE.blue
      );

      ctx.save();
      ctx.beginPath();
      ctx.rect(botInner.x, botInner.y, botInner.w, botInner.h);
      ctx.clip();

      const bpw = botInner.w - padL - padR;
      const bph = botInner.h - padT - padB;
      const bxOf = (xL: number) => botInner.x + padL + (clamp(xL, 0, 0.30) / 0.30) * bpw;
      const byOf = (v: number) => botInner.y + padT + (1 - clamp(v, 0, 1.1) / 1.1) * bph;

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
      ctx.moveTo(bxOf(xProbe), botInner.y + padT);
      ctx.lineTo(bxOf(xProbe), botInner.y + padT + bph);
      ctx.stroke();
      ctx.setLineDash([]);

      drawPillLabel(ctx, "Ue/U₀ (linear ramp)", botInner.x + padL + 8, botInner.y + padT + 10, {
        align: "left",
        color: PALETTE.blue,
        border: `${PALETTE.blue}55`
      });
      drawPillLabel(ctx, "Cf (drops to 0 at x/L=0.123)", botInner.x + padL + bpw - 6, botInner.y + padT + 10, {
        align: "right",
        color: PALETTE.green,
        border: `${PALETTE.green}55`
      });
      ctx.restore();

      const handles = lab14AirfoilSeparation.getHandles!(safe, state);
      for (const h of handles) {
        drawDragHandle(ctx, h, {
          hovered: state.hoveredHandle === h.id,
          active: state.activeHandle === h.id,
          accent: PALETTE.purple,
          labelOffsetY: h.y < topInner.y + 30 ? 22 : -22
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
    const showPohlhausen = hasLayer(state, "pohlhausen");

    const topInner = drawPanelFrame(
      ctx,
      topBox.x,
      topBox.y,
      topBox.w,
      topBox.h,
      `NACA ${Math.round(camberPct)}4${Math.round(thicknessPct).toString().padStart(2, "0")}: 44-Panel Kutta Flow & Boundary Layer`,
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

      drawPillLabel(ctx, `Sep ${(aero.xSepUpper * 100).toFixed(0)}%c`, sepPt.x - 8, sepPt.y - 22, {
        align: "right",
        color: PALETTE.red,
        border: PALETTE.red,
        bounds: { x: topInner.x + 4, w: Math.max(60, topInner.w - 8) }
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
    drawPillLabel(ctx, "U∞", topInner.x + 42, topInner.cy - 16, {
      color: PALETTE.slate,
      border: PALETTE.line
    });

    ctx.restore();

    // ========================================================================
    // BOTTOM ROW: -Cp(x/c) & Cf(x/c) (Left/Full) + Promoted Pohlhausen (Right)
    // ========================================================================
    const stackBottom = showPohlhausen && botBox.w < 520;
    const cpBox: BoxRect = showPohlhausen
      ? stackBottom
        ? { x: botBox.x, y: botBox.y, w: botBox.w, h: Math.floor((botBox.h - 10) * 0.56) }
        : { x: botBox.x, y: botBox.y, w: Math.floor((botBox.w - 12) * 0.58), h: botBox.h }
      : botBox;
    const pohlBox: BoxRect | null = showPohlhausen
      ? stackBottom
        ? { x: botBox.x, y: botBox.y + cpBox.h + 10, w: botBox.w, h: botBox.h - cpBox.h - 10 }
        : { x: botBox.x + cpBox.w + 12, y: botBox.y, w: botBox.w - cpBox.w - 12, h: botBox.h }
      : null;

    const botInner = drawPanelFrame(
      ctx,
      cpBox.x,
      cpBox.y,
      cpBox.w,
      cpBox.h,
      showPohlhausen ? "Surface -Cp(x/c) & Skin Friction Cf" : "Surface Pressure Suction Peak -Cp(x/c)",
      `x/c=${probeSample.xc.toFixed(2)}: Cp=${probeSample.cp.toFixed(2)}`,
      PALETTE.purple
    );

    ctx.save();
    ctx.beginPath();
    ctx.rect(botInner.x, botInner.y, botInner.w, botInner.h);
    ctx.clip();

    const padL = 36;
    const padR = showPohlhausen ? 36 : 18;
    const padT = 14;
    const padB = 22;
    const pw = botInner.w - padL - padR;
    const ph = botInner.h - padT - padB;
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

    // Upper surface skin-friction Cf (solid green) when Pohlhausen/BL details are shown
    const yOfCf = (cfVal: number) =>
      botInner.y + padT + (1 - clamp(cfVal * 1e3, 0, 10) / 10) * ph;
    if (showPohlhausen) {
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
    if (showPohlhausen) {
      ctx.fillStyle = PALETTE.green;
      ctx.textAlign = "left";
      for (const cfT of [0, 5, 10]) {
        ctx.fillText(`${cfT}‰`, botInner.x + padL + pw + 5, yOfCf(cfT * 1e-3) + 3);
      }
    }
    ctx.fillStyle = PALETTE.sub;
    ctx.textAlign = "center";
    for (const xcT of [0, 0.25, 0.5, 0.75, 1.0]) {
      ctx.fillText(xcT.toFixed(2), xOfC(xcT), botInner.y + botInner.h - 6);
    }

    drawPillLabel(ctx, "-Cp Upper", botInner.x + padL + 8, botInner.y + padT + 10, {
      align: "left",
      color: PALETTE.blue,
      border: `${PALETTE.blue}55`
    });
    if (showPohlhausen) {
      drawPillLabel(ctx, "Cf×10³", botInner.x + padL + pw - 8, botInner.y + padT + 10, {
        align: "right",
        color: PALETTE.green,
        border: `${PALETTE.green}55`
      });
    }

    ctx.restore();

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
      const ppT = 16;
      const ppB = 20;
      const ppw = Math.max(40, pInner.w - ppL - ppR);
      const pph = Math.max(30, pInner.h - ppT - ppB);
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
        border: `${pTone}55`
      });

      ctx.font = "500 9px ui-monospace, monospace";
      ctx.fillStyle = PALETTE.sub;
      ctx.textAlign = "center";
      ctx.fillText("u=0", zeroX, pInner.y + pInner.h - 5);
      ctx.fillText("Ue", xOfU(1), pInner.y + pInner.h - 5);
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
        labelOffsetY
      });
    }
  },
  Inspector: Lab14Inspector
};
