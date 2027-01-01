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
  hasLayer,
  isHandleFocused,
  lerp
} from "../../components/canvasPrimitives";
import {
  computeVkiLs59Kpis,
  nozzleAreaRatio,
  solveQuasi1DNozzle,
  type Quasi1DNozzleResult,
  type VkiLs59Kpis
} from "../../sim/cfdAeroThermo";

export interface TurbomachineryChokingSim {
  probeNx: number; // [0.05..0.95] axial probe along nozzle
  pbOverride: number | null;
  areaOverride: number | null;
  bladeUOverride: number | null;
  lastParamPb: number;
  lastParamArea: number;
  lastParamBladeU: number;
  flowPhase: number;
  lastKey: string;
  cachedNozzle: Quasi1DNozzleResult | null;
  cachedKpis: VkiLs59Kpis | null;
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

function getEffectivePb(sim: TurbomachineryChokingSim, params: LabParams): number {
  const p = Number(params.pbRatio ?? 0.64);
  if (Math.abs(p - sim.lastParamPb) > 1e-6) {
    sim.pbOverride = null;
    sim.lastParamPb = p;
  }
  return clamp(sim.pbOverride ?? p, 0.05, 0.98);
}

function getEffectiveArea(sim: TurbomachineryChokingSim, params: LabParams): number {
  const p = Number(params.exitAreaRatio ?? 2.2);
  if (Math.abs(p - sim.lastParamArea) > 1e-6) {
    sim.areaOverride = null;
    sim.lastParamArea = p;
  }
  return clamp(sim.areaOverride ?? p, 1.3, 3.2);
}

function getEffectiveBladeSpeed(sim: TurbomachineryChokingSim, params: LabParams): number {
  const p = Number(params.bladeSpeedU ?? 260);
  if (Math.abs(p - sim.lastParamBladeU) > 1e-6) {
    sim.bladeUOverride = null;
    sim.lastParamBladeU = p;
  }
  return clamp(sim.bladeUOverride ?? p, 120, 420);
}

function getThermoState(
  sim: TurbomachineryChokingSim,
  params: LabParams
): { nozzle: Quasi1DNozzleResult; kpis: VkiLs59Kpis } {
  const pbRatio = getEffectivePb(sim, params);
  const exitAreaRatio = getEffectiveArea(sim, params);
  const t01K = clamp(Number(params.t01K ?? 900), 450, 1400);
  const bladeSpeedU = getEffectiveBladeSpeed(sim, params);
  const key = `${pbRatio.toFixed(3)}|${exitAreaRatio.toFixed(3)}|${t01K.toFixed(0)}|${bladeSpeedU.toFixed(0)}`;

  if (sim.cachedNozzle && sim.cachedKpis && sim.lastKey === key) {
    return { nozzle: sim.cachedNozzle, kpis: sim.cachedKpis };
  }

  const nozzle = solveQuasi1DNozzle({
    pbRatio,
    exitAreaRatio,
    p01Bar: 4.0,
    t01K,
    throatAreaCm2: 20.0,
    nStations: 81
  });
  const kpis = computeVkiLs59Kpis({
    nozzle,
    t01K,
    bladeSpeedU,
    statorAngleDeg: 70,
    rotorBeta2Deg: -62
  });
  sim.cachedNozzle = nozzle;
  sim.cachedKpis = kpis;
  sim.lastKey = key;
  return { nozzle, kpis };
}

function regimeLabel(regime: Quasi1DNozzleResult["regime"]): { text: string; color: string; tone: HudMetric["tone"] } {
  switch (regime) {
    case "subsonic":
      return { text: "Subsonic Venturi", color: PALETTE.blue, tone: "blue" };
    case "normal-shock":
      return { text: "In-Nozzle Normal Shock", color: PALETTE.orange, tone: "orange" };
    case "over-expanded":
      return { text: "Over-Expanded (Oblique)", color: PALETTE.amber, tone: "amber" };
    case "design-supersonic":
      return { text: "Design Isentropic", color: PALETTE.green, tone: "green" };
    case "under-expanded":
      return { text: "Under-Expanded Fan", color: PALETTE.purple, tone: "purple" };
  }
}

function splitPanels(
  outer: SafeRect,
  showBottom = true,
  isTripleStacked = false
): {
  topBox: { x: number; y: number; w: number; h: number };
  botBox: { x: number; y: number; w: number; h: number } | null;
} {
  if (!showBottom) {
    return {
      topBox: { x: outer.x, y: outer.y, w: outer.w, h: outer.h },
      botBox: null
    };
  }
  const gap = outer.w < 460 ? 8 : 12;
  const topFrac = isTripleStacked ? 0.36 : 0.48;
  const topH = Math.max(92, Math.floor((outer.h - gap) * topFrac));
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

function getNozzlePbTrackX(topInner: SafeRect): number {
  return topInner.x + topInner.w - 34;
}

function getRefMaxMdot(exitAreaRatio: number): number {
  const refNozzle = solveQuasi1DNozzle({
    pbRatio: 0.1,
    exitAreaRatio,
    p01Bar: 4.0,
    t01K: 500,
    throatAreaCm2: 20.0,
    nStations: 21
  });
  return Math.max(1e-4, refNozzle.mDotChoked * 1.12);
}

const Lab15Inspector: React.FC<LabInspectorProps<TurbomachineryChokingSim>> = ({
  sim,
  params
}) => {
  const { nozzle, kpis } = getThermoState(sim, params);
  const exitAR = nozzle.exitAreaRatio;
  const pb = nozzle.pbRatio;
  const mDotRefMax = getRefMaxMdot(exitAR);

  // SVG Choked Mass-Flow Plateau Curve: mDot vs pb/p01
  const W = 264;
  const H = 122;
  const padL = 36;
  const padR = 12;
  const padT = 14;
  const padB = 22;
  const pw = W - padL - padR;
  const ph = H - padT - padB;

  const xOfPb = (r: number) => padL + ((1.0 - clamp(r, 0.05, 1.0)) / 0.95) * pw; // right = low pb (expansion)
  const yOfMdot = (m: number) =>
    padT + ph - clamp(m / mDotRefMax, 0, 1) * ph;

  const pts: string[] = [];
  for (let i = 0; i <= 40; i++) {
    const r = 0.98 - (i / 40) * 0.93;
    const simPt = solveQuasi1DNozzle({
      pbRatio: r,
      exitAreaRatio: exitAR,
      t01K: Number(params.t01K ?? 900),
      nStations: 41
    });
    pts.push(`${xOfPb(r).toFixed(1)},${yOfMdot(simPt.mDot).toFixed(1)}`);
  }
  const critX = xOfPb(nozzle.pb1Critical);
  const curX = xOfPb(pb);
  const curY = yOfMdot(nozzle.mDot);
  const reg = regimeLabel(nozzle.regime);

  const kpiCells: [string, string][] = [
    ["Q (ṁ)", `${kpis.Q.toFixed(3)} kg/s`],
    ["Power", `${kpis.power.toFixed(1)} kW`],
    ["Pr (p₀₁/pₑ)", `${kpis.Pr.toFixed(2)}`],
    ["Tr (T₀₁/Tₑ)", `${kpis.Tr.toFixed(2)}`],
    ["η_is", `${(kpis.eth_is * 100).toFixed(1)}%`],
    ["α₂ (out)", `${kpis.angle_out.toFixed(1)}°`]
  ];

  return React.createElement(
    "div",
    { style: { display: "flex", flexDirection: "column", gap: "8px" } },
    React.createElement(
      "div",
      { style: { fontSize: "11px", color: PALETTE.sub, fontWeight: 600 } },
      "Choked Mass-Flow Plateau ṁ vs p_b/p₀₁"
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
      // Choked zone shaded
      React.createElement("rect", {
        x: critX,
        y: padT,
        width: Math.max(0, padL + pw - critX),
        height: ph,
        fill: "rgba(235, 104, 52, 0.08)"
      }),
      React.createElement("line", {
        x1: critX,
        y1: padT,
        x2: critX,
        y2: padT + ph,
        stroke: PALETTE.mute,
        strokeDasharray: "3 3",
        strokeWidth: 1
      }),
      React.createElement("line", {
        x1: padL,
        y1: padT,
        x2: padL,
        y2: padT + ph,
        stroke: PALETTE.line,
        strokeWidth: 1
      }),
      React.createElement("line", {
        x1: padL,
        y1: padT + ph,
        x2: padL + pw,
        y2: padT + ph,
        stroke: PALETTE.line,
        strokeWidth: 1
      }),
      [0, mDotRefMax * 0.5, mDotRefMax].map((mVal, idx) =>
        React.createElement(
          "text",
          {
            key: idx,
            x: padL - 4,
            y: yOfMdot(mVal) + 3,
            textAnchor: "end",
            fontSize: "8",
            fill: PALETTE.sub,
            fontFamily: "ui-monospace, monospace"
          },
          mVal === 0 ? "0" : mVal.toFixed(1)
        )
      ),
      React.createElement("polyline", {
        points: pts.join(" "),
        fill: "none",
        stroke: PALETTE.blue,
        strokeWidth: 2.2
      }),
      React.createElement("circle", {
        cx: curX,
        cy: curY,
        r: 4.5,
        fill: reg.color,
        stroke: "#ffffff",
        strokeWidth: 1.5
      }),
      React.createElement(
        "text",
        {
          x: critX + 6,
          y: padT + 24,
          fontSize: "8.5",
          fill: PALETTE.sub,
          fontFamily: "ui-monospace, monospace"
        },
        `pb1=${nozzle.pb1Critical.toFixed(2)}`
      ),
      React.createElement(
        "text",
        {
          x: padL,
          y: H - 5,
          fontSize: "8.5",
          fill: PALETTE.sub,
          fontFamily: "ui-monospace, monospace"
        },
        "pb/p₀₁=1.0"
      ),
      React.createElement(
        "text",
        {
          x: padL + pw,
          y: H - 5,
          textAnchor: "end",
          fontSize: "8.5",
          fill: PALETTE.sub,
          fontFamily: "ui-monospace, monospace"
        },
        "0.05 (Choked)"
      )
    ),
    React.createElement(
      "div",
      { style: { fontSize: "10.5px", color: PALETTE.sub, fontWeight: 600 } },
      "VKI-LS59 6 Turbomachinery KPIs"
    ),
    React.createElement(
      "div",
      {
        style: {
          display: "grid",
          gridTemplateColumns: "1fr 1fr",
          gap: "5px",
          fontSize: "10px",
          fontFamily: "ui-monospace, monospace"
        }
      },
      kpiCells.map(([k, v]) =>
        React.createElement(
          "div",
          {
            key: k,
            style: {
              padding: "4px 6px",
              borderRadius: "6px",
              background: "#f8fafc",
              border: `1px solid ${PALETTE.line}`,
              display: "flex",
              justifyContent: "space-between",
              gap: "4px"
            }
          },
          React.createElement("span", { style: { color: PALETTE.sub } }, k),
          React.createElement("span", { style: { color: PALETTE.ink, fontWeight: 700 } }, v)
        )
      )
    )
  );
};

function drawChokedPlateauPanel(
  ctx: CanvasRenderingContext2D,
  botBox: { x: number; y: number; w: number; h: number },
  nozzle: Quasi1DNozzleResult,
  kpis: VkiLs59Kpis,
  t01K: number,
  accentColor: string,
  showKpiTitle: boolean
): void {
  const botInner = drawPanelFrame(
    ctx,
    botBox.x,
    botBox.y,
    botBox.w,
    botBox.h,
    showKpiTitle
      ? "Choked Mass-Flow Plateau ṁ(pb/p₀₁) & VKI-LS59 Stage KPIs"
      : "Choked Mass-Flow Plateau ṁ(pb/p₀₁)",
    showKpiTitle
      ? `Pr=${kpis.Pr.toFixed(2)} · Tr=${kpis.Tr.toFixed(2)} · pb₁=${nozzle.pb1Critical.toFixed(2)}`
      : `ṁ=${nozzle.mDot.toFixed(3)} kg/s · pb₁=${nozzle.pb1Critical.toFixed(2)}`,
    accentColor
  );

  ctx.save();
  ctx.beginPath();
  ctx.rect(botInner.x, botInner.y, botInner.w, botInner.h);
  ctx.clip();

  const padL = 44;
  const padR = 16;
  const padT = 24;
  const padB = 22;
  const pw = Math.max(40, botInner.w - padL - padR);
  const ph = Math.max(24, botInner.h - padT - padB);
  const mDotRefMax = getRefMaxMdot(nozzle.exitAreaRatio);
  const xOfPb = (r: number) => botInner.x + padL + ((1.0 - clamp(r, 0.05, 1.0)) / 0.95) * pw;
  const yOfMdot = (m: number) =>
    botInner.y + padT + ph - clamp(m / mDotRefMax, 0, 1) * ph;

  const critX = xOfPb(nozzle.pb1Critical);
  ctx.fillStyle = "rgba(235, 104, 52, 0.08)";
  ctx.fillRect(critX, botInner.y + padT, Math.max(0, botInner.x + padL + pw - critX), ph);

  ctx.beginPath();
  for (let i = 0; i <= 50; i++) {
    const r = 0.98 - (i / 50) * 0.93;
    const simPt = solveQuasi1DNozzle({
      pbRatio: r,
      exitAreaRatio: nozzle.exitAreaRatio,
      t01K,
      nStations: 41
    });
    const px = xOfPb(r);
    const py = yOfMdot(simPt.mDot);
    if (i === 0) ctx.moveTo(px, py);
    else ctx.lineTo(px, py);
  }
  ctx.strokeStyle = PALETTE.blue;
  ctx.lineWidth = 2.5;
  ctx.stroke();

  ctx.strokeStyle = PALETTE.orange;
  ctx.setLineDash([4, 3]);
  ctx.beginPath();
  ctx.moveTo(critX, botInner.y + padT);
  ctx.lineTo(critX, botInner.y + padT + ph);
  ctx.stroke();
  ctx.setLineDash([]);

  // Current operating point marker
  const curX = xOfPb(nozzle.pbRatio);
  const curY = yOfMdot(nozzle.mDot);
  ctx.beginPath();
  ctx.arc(curX, curY, 5.5, 0, Math.PI * 2);
  ctx.fillStyle = accentColor;
  ctx.fill();
  ctx.strokeStyle = PALETTE.white;
  ctx.lineWidth = 1.6;
  ctx.stroke();

  // Positioned cleanly in top margin above plot & critX line
  drawPillLabel(
    ctx,
    `Choked Plateau ṁ_max = ${nozzle.mDotChoked.toFixed(3)} kg/s`,
    botInner.x + botInner.w - 6,
    botInner.y + 10,
    {
      align: "right",
      color: PALETTE.orange,
      border: PALETTE.orange,
      font: "600 9.5px ui-monospace, monospace",
      padX: 6,
      padY: 2,
      bounds: { x: botInner.x + 2, y: botInner.y + 2, w: Math.max(40, botInner.w - 4), h: Math.max(20, botInner.h - 4) }
    }
  );

  // Y-axis ticks for ṁ
  ctx.font = "500 9px ui-monospace, monospace";
  ctx.fillStyle = PALETTE.sub;
  ctx.textAlign = "right";
  ctx.fillText("0", botInner.x + padL - 6, botInner.y + padT + ph + 3);
  ctx.fillText(`${nozzle.mDotChoked.toFixed(2)}`, botInner.x + padL - 6, yOfMdot(nozzle.mDotChoked) + 3);

  ctx.font = "500 9.5px ui-monospace, monospace";
  ctx.textAlign = "center";
  for (const r of [0.95, 0.7, 0.45, 0.2, 0.05]) {
    ctx.fillText(r.toFixed(2), xOfPb(r), botInner.y + botInner.h - 5);
  }
  ctx.textAlign = "left";
  ctx.fillStyle = PALETTE.mute;
  ctx.fillText("pb/p₀₁ ↓", botInner.x + 4, botInner.y + botInner.h - 5);
  ctx.restore();
}

export const lab15TurbomachineryChoking: LabDefinition<TurbomachineryChokingSim> = {
  slug: "turbomachinery-thermo-kpis",
  code: "1.5",
  pillarId: "pillar1",
  title: "Turbomachinery Choking, Shocks & Mollier",
  shortTitle: "Choking & Mollier",
  subtitle:
    "Quasi-1D compressible Area-Mach solver, Rankine-Hugoniot normal-shock placement, Mollier (h, s) entropy jump, and VKI-LS59 Euler KPIs.",
  tags: ["Physics Theory", "Foundational"],
  previewKind: "nozzle",
  controlsSummary:
    "Drag back-pressure pb/p₀₁, nozzle exit area Ae/A*, or axial station probe; toggle Euler VKI-LS59 Triangles.",
  landmarkPapers: ["anderson2010", "dixon2014turbo", "ferziger2020", "geotransolver2025"],
  hasTransport: true,
  introPages: [
    {
      id: "intro-0-overview",
      kicker: "Big Picture",
      title: "Overview: Choking & Mollier",
      body: "Pinching a garden hose speeds up water, and a jet engine or rocket nozzle uses that same squeeze on hot, compressible gas. In this lab, you will explore why nozzles hit a hard sonic speed limit on mass flow, how standing shocks waste usable pressure, and how spinning turbine blades turn swirling gas into shaft power. You will test back-pressure sweeps directly to watch choking and shocks form in real time.",
      callout: "Quasi-1D compressible Area-Mach solver, Rankine-Hugoniot normal-shock placement, Mollier (h, s) entropy jump, and VKI-LS59 Euler KPIs.",
      camera: { scale: 1.01 }
    },
    {
      id: "intro-1-jet-flow",
      kicker: "Turbomachinery Physics",
      title: "How Nozzles Squeeze Flow and Why Shocks Waste Fuel",
      body: "On screen right now is a lengthwise cut through a converging-diverging nozzle, with blue shading marking **subsonic** gas moving slower than local sound speed $a$. Pressurized gas starts in a reservoir at **stagnation pressure** $p_{01}$ and **total temperature** $T_{01}$ (the values reached if brought smoothly to rest), squeezes through a narrow **throat** $A^*$, and enters a widening cone ending at **exit** $A_e$.\n\nTwo conservation laws govern every slice. Mass conservation locks **mass flow rate** $\\dot{m} = \\rho u A$ (in `kg/s`, with density $\\rho$, axial speed $u$, and area $A$), while insulated energy conservation preserves **total enthalpy** $h_0 = h + \\frac{1}{2}u^2 = c_p T_0$. Quick gut check: when speed $u = 0$ in the reservoir, static enthalpy $h$ equals $h_0$. Propulsion engineers must answer two questions: what peak $\\dot{m}$ can pass through a fixed throat, and how shocks waste usable pressure. Next, we lower outside exhaust pressure to test that limit.",
      callout: "Gas accelerates toward the dashed narrow throat $A^*$ and enters the widening exit cone $A_e$; blue shading marks subsonic speed.",
      presetPatch: { mode: "nozzle", pbRatio: 0.97, exitAreaRatio: 2.2, t01K: 900, bladeSpeedU: 260 },
      visibleLayers: ["nozzle"],
      focusHandles: [],
      hudIndices: [0, 1],
      autoPlay: true,
      camera: { scale: 1.12, nx: 0.48, ny: 0.48 }
    },
    {
      id: "intro-2-choked-plateau",
      kicker: "Sonic Choking",
      title: "Why Lowering Back-Pressure Hits a Choked Plateau",
      body: "Slide 1 showed slow subsonic gas drifting through the nozzle when outside pressure sits near the reservoir. To pull more gas through, we lower the **back-pressure ratio** $p_b / p_{01}$, comparing outside exhaust pressure $p_b$ against upstream stagnation pressure $p_{01}$. Look at the bottom chart: it plots mass flow $\\dot{m}$ (in `kg/s`) against $p_b / p_{01}$, running from `1.0` on the left down to `0.05` on the right so stronger downstream suction moves rightward.\n\nLowering $p_b / p_{01}$ raises throat **Mach number** $Ma = u / a$ (flow speed $u$ over local sound speed $a$). Yet that climb slams into a wall at critical pressure $p_{b1}$ (vertical orange dashed line), where the throat hits $Ma = 1$.\n\nWhy does pulling harder past $p_{b1}$ fail to add a single gram of flow? Pressure drops signal upstream at wave speed $u - a$. Quick gut check: the moment $u = a$, upstream signal speed $u - a = 0$ stalls dead at the throat, so the reservoir never hears about lower exhaust pressure! This real physical barrier locks flow onto the flat orange **choked plateau** $\\dot{m}_{\\max} \\propto p_{01} A^* / \\sqrt{T_{01}}$. Next, we inspect what supersonic gas does past the sonic throat.",
      callout: "On the reversed axis (`1.0` down to `0.05` rightward), crossing critical pressure $p_{b1}$ locks mass flow onto the flat orange choked plateau.",
      presetPatch: { mode: "nozzle", pbRatio: 0.72, exitAreaRatio: 2.2, t01K: 900, bladeSpeedU: 260 },
      visibleLayers: ["nozzle", "plateau"],
      focusHandles: [],
      hudIndices: [0, 1],
      autoPlay: true,
      camera: { scale: 1.04, nx: 0.50, ny: 0.48 }
    },
    {
      id: "intro-3-axial-regimes",
      kicker: "Shock Placement",
      title: "Axial Mach Jumps, Shocks, and Nozzle Exit Regimes",
      body: "Slide 2 showed that once the throat hits $Ma = 1$, mass flow locks flat no matter how low exhaust pressure drops. Combining steady continuity and momentum gives the **area-velocity relation** $dA / A = (Ma^2 - 1)\\,du / u$, which flips intuition across Mach 1. Quick gut check: for subsonic gas ($Ma < 1$), $(Ma^2 - 1)$ is negative so widening area ($dA > 0$) slows flow down; for **supersonic** gas ($Ma > 1$, orange shading), $(Ma^2 - 1)$ is positive so widening the cone accelerates gas even faster!\n\nWhat if outside pressure $p_b$ is too high for smooth supersonic exhaust? Nature inserts a **standing normal shock**, a real compression front that snaps supersonic gas back to subsonic speed so exit pressure rises to match $p_b$.\n\nOn the bottom chart, orange $Ma(x)$ (left axis, `0` to `2.8`) plunges across $Ma = 1$ at the glowing shock bar while green $p / p_{01}$ (right axis, `0` to `1.0`) leaps upward. Across back-pressures, the duct spans five physical regimes: **Subsonic Venturi**, **In-Nozzle Normal Shock**, external **Over-Expanded** oblique shocks, shock-free **Design Isentropic** ($p_e = p_b$), and **Under-Expanded** fans. Next, we measure the thermodynamic cost of that shock.",
      callout: "Orange $Ma(x)$ snaps from supersonic $Ma_1$ to subsonic $Ma_2$ at the glowing shock bar while green pressure $p/p_{01}$ jumps up.",
      presetPatch: { mode: "nozzle", pbRatio: 0.64, exitAreaRatio: 2.2, t01K: 900, bladeSpeedU: 260 },
      visibleLayers: ["nozzle", "axial"],
      focusHandles: [],
      hudIndices: [0, 2],
      autoPlay: true,
      camera: { scale: 1.0, nx: 0.50, ny: 0.50 }
    },
    {
      id: "intro-4-mollier",
      kicker: "Second Law",
      title: "Measuring Shock Waste on the Mollier (h, s) Diagram",
      body: "Slide 3 revealed a sharp pressure jump across a standing normal shock, raising a neat puzzle. If the nozzle walls are insulated (**adiabatic**, meaning zero heat enters or leaves), why do shocks hurt jet-engine fuel efficiency? In an insulated duct, total thermal energy per kilogram, **total enthalpy** $h_0 = c_p T_0$ (with air specific heat $c_p \\approx 1005\\text{ J/(kg}\\cdot\\text{K)}$), stays strictly conserved. What a real shock destroys is usable **stagnation pressure** ($p_{02} < p_{01}$), turning ordered mechanical potential into disordered heat.\n\nWe track that irreversible waste with **specific entropy** $s$ (in `J/(kg·K)`), scaled by the gas constant $R \\approx 287\\text{ J/(kg}\\cdot\\text{K)}$. On the bottom-right **Mollier diagram**, static **enthalpy** $h = c_p T$ (thermal energy not yet turned into speed) plots vertically against entropy $s$ horizontally, while the purple dot tracks axial **Probe** $x/L$.\n\nIdeal **isentropic** (reversible, zero-loss) expansion drops straight down ($\\Delta s = 0$). A normal shock kicks rightward by $\\Delta s = -R\\ln(p_{02}/p_{01}) > 0$. Quick gut check: when no stagnation pressure is lost ($p_{02} = p_{01}$), $\\ln(1) = 0$ and $\\Delta s = 0$. Next, we connect this stationary nozzle to spinning turbine blades.",
      callout: "Along Probe $x/L$, straight downward motion is ideal reversible expansion ($\\Delta s = 0$), while rightward motion is irreversible shock loss.",
      presetPatch: { mode: "nozzle", pbRatio: 0.60, exitAreaRatio: 2.2, t01K: 900, bladeSpeedU: 260 },
      visibleLayers: ["nozzle", "axial", "mollier"],
      focusHandles: [],
      hudIndices: [2, 3],
      autoPlay: true,
      camera: { scale: 1.0, nx: 0.50, ny: 0.50 }
    },
    {
      id: "intro-5-euler-triangles",
      kicker: "Turbine Stage",
      title: "Euler Velocity Triangles: Stator to Spinning Rotor",
      body: "Picture rain falling straight past a moving train window. From inside the cabin, every raindrop appears slanted backward because the train carries you sideways. Inside a jet turbine, the stationary nozzle from Slides 1 through 4 acts as the **stator** guide-vane row: hot gas leaves the stator (station `1`, flow angle $\\alpha_1$ from axial) and strikes a spinning wheel of **rotor** blades moving sideways at wheel speed $U$, before exiting at station `2` (angle $\\alpha_2$).\n\nEngineers capture this moving-frame shift with the **Euler velocity triangle** $\\mathbf{V} = \\mathbf{W} + \\mathbf{U}$ drawn in the top panel. Blue $\\mathbf{V}$ is **absolute velocity** seen from the engine casing, green $\\mathbf{U}$ is sideways rotor speed, and orange $\\mathbf{W} = \\mathbf{V} - \\mathbf{U}$ is **relative velocity** seen riding on a blade. Quick gut check: if the rotor stops ($U = 0$), relative velocity $\\mathbf{W}$ equals absolute velocity $\\mathbf{V}$.\n\nOn the dashed orientation guide at left, downward **axial velocity** $V_x$ carries mass through the stage while sideways **tangential swirl** $V_\\theta$ pushes the wheel. Next, we turn that swirl change into shaft power.",
      callout: "Riding on the spinning rotor transforms absolute gas velocity $\\mathbf{V}$ into blade-relative velocity $\\mathbf{W} = \\mathbf{V} - \\mathbf{U}$.",
      presetPatch: { mode: "euler", pbRatio: 0.52, exitAreaRatio: 1.9, t01K: 950, bladeSpeedU: 280 },
      visibleLayers: ["euler"],
      focusHandles: [],
      hudIndices: [1, 4],
      autoPlay: false,
      camera: { scale: 1.08, nx: 0.50, ny: 0.42 }
    },
    {
      id: "intro-6-vki-kpis",
      kicker: "Stage Performance",
      title: "Euler Shaft Power and the 6 VKI-LS59 KPIs",
      body: "Slide 5 showed how stationary guide vanes and spinning rotor blades turn gas swirl from inlet $V_{\\theta 1}$ to exit $V_{\\theta 2}$. By **Euler's turbomachinery equation**, torque on the shaft comes straight from changing tangential momentum across the rotor, giving shaft power $\\text{Power} = \\dot{m}\\,U\\,(V_{\\theta 1} - V_{\\theta 2})$. Quick gut check: if blades fail to turn the swirl ($V_{\\theta 1} = V_{\\theta 2}$), shaft power drops to zero.\n\nTo judge how cleanly the stage converts thermal energy into work, engineers compute **isentropic efficiency** $\\eta_{\\text{is}} = (h_{01} - h_{02}) / (h_{01} - h_{02,\\text{is}})$. It compares the real total-enthalpy drop against the ideal zero-entropy drop across the same pressure ratio.\n\nOn screen now, the velocity triangles sit above the choked mass-flow plateau for the classic **VKI-LS59** turbine cascade benchmark. Because tiny wake-angle errors near a blade tail can skew torque and mass balance severely, engineers audit all **6 VKI-LS59 KPIs** together: mass flow $Q$, shaft `Power`, pressure ratio $Pr = p_{01}/p_e$, temperature ratio $Tr = T_{01}/T_e$, efficiency $\\eta_{\\text{is}}$, and exit angle $\\alpha_2$. Next, you take the controls to test sonic choking yourself.",
      callout: "Shifting blade speed $U$ or back-pressure reshapes the velocity triangles and moves all six VKI-LS59 stage metrics together.",
      presetPatch: { mode: "euler", pbRatio: 0.52, exitAreaRatio: 1.9, t01K: 950, bladeSpeedU: 280 },
      visibleLayers: ["euler", "plateau"],
      focusHandles: [],
      hudIndices: [1, 4],
      autoPlay: false,
      camera: { scale: 1.0, nx: 0.50, ny: 0.50 }
    }
  ],
  defaultParams: {
    mode: "nozzle",
    pbRatio: 0.64,
    exitAreaRatio: 2.2,
    t01K: 900,
    bladeSpeedU: 260
  },
  controls: [
    {
      kind: "segment",
      key: "mode",
      label: "Diagnostic View",
      options: [
        { value: "nozzle", label: "Nozzle & Mollier (h,s)" },
        { value: "euler", label: "VKI-LS59 Euler & Plateau" }
      ]
    },
    {
      kind: "slider",
      key: "pbRatio",
      label: "Back-Pressure Ratio (pb/p₀₁)",
      min: 0.05,
      max: 0.98,
      step: 0.01,
      format: (v) => v.toFixed(2)
    },
    {
      kind: "slider",
      key: "exitAreaRatio",
      label: "Exit Area Ratio (Ae/A*)",
      min: 1.3,
      max: 3.2,
      step: 0.05,
      format: (v) => `${v.toFixed(2)}×`,
      visibleWhen: (p) => String(p.mode ?? "nozzle") === "nozzle"
    },
    {
      kind: "slider",
      key: "t01K",
      label: "Stagnation Temp (T₀₁)",
      min: 450,
      max: 1400,
      step: 25,
      format: (v) => `${Math.round(v)} K`
    },
    {
      kind: "slider",
      key: "bladeSpeedU",
      label: "Rotor Blade Speed (U)",
      min: 120,
      max: 420,
      step: 10,
      format: (v) => `${Math.round(v)} m/s`,
      visibleWhen: (p) => String(p.mode ?? "nozzle") === "euler"
    }
  ],
  presets: [
    {
      id: "subsonic-venturi",
      label: "Subsonic Venturi (Unchoked)",
      description: "High pb/p₀₁ keeps throat Ma < 1; mass flow responds to back pressure.",
      params: { mode: "nozzle", pbRatio: 0.97, exitAreaRatio: 2.2, t01K: 900, bladeSpeedU: 260 }
    },
    {
      id: "normal-shock-diverger",
      label: "Standing Normal Shock in Diverger",
      description: "Choked throat with Rankine-Hugoniot shock matched to exit back pressure.",
      params: { mode: "nozzle", pbRatio: 0.64, exitAreaRatio: 2.2, t01K: 900, bladeSpeedU: 260 }
    },
    {
      id: "design-supersonic",
      label: "Design Isentropic Supersonic",
      description: "Shock-free expansion down to Ma > 2.2 with Δs = 0 across passage.",
      params: { mode: "nozzle", pbRatio: 0.09, exitAreaRatio: 2.2, t01K: 900, bladeSpeedU: 260 }
    },
    {
      id: "vki-ls59-triangles",
      label: "VKI-LS59 Euler Stage & KPIs",
      description: "Inspect (U, V, W) velocity triangles, choking plateau, and 6 VKI-LS59 KPIs.",
      params: { mode: "euler", pbRatio: 0.52, exitAreaRatio: 1.9, t01K: 950, bladeSpeedU: 280 }
    }
  ],
  steps: [
    {
      id: "area-mach-choking",
      title: "Why Lowering Pressure Stops Increasing Flow",
      body:
        "Slide 2 introduced the sonic choking ceiling on a converging-diverging nozzle. Right now, exhaust back-pressure sits at $p_b / p_{01} = 0.97$ (air heat-capacity ratio $\\gamma = 1.4$), so gas drifts gently through the duct in the blue **Subsonic Venturi** regime and the operating dot rests near the left edge of the reversed $p_b / p_{01}$ axis (`1.0` down to `0.05` rightward).\n\nSeeing mass flow climb steeply at the start of the curve, a junior engineer conjectures that creating stronger downstream suction will keep boosting mass flow $\\dot{m}$ without limit. Test that conjecture across the back-pressure range to find the regime where downstream exhaust pressure loses all control over throat mass flow.",
      tryPrompt:
        "Falsify the unbounded-suction claim by exploring back-pressure until mass flow locks completely flat on the choked plateau.",
      presetPatch: { mode: "nozzle", pbRatio: 0.97, exitAreaRatio: 2.2, t01K: 900, bladeSpeedU: 260 },
      visibleControls: ["pbRatio"],
      visibleLayers: ["nozzle", "plateau"],
      focusHandles: ["pb"],
      hudIndices: [0, 1, 2],
      usesClock: false,
      autoPlay: false,
      camera: { scale: 1.0, nx: 0.50, ny: 0.50 },
      goal: {
        prompt: "Falsify the unbounded-suction conjecture by reaching a firmly choked regime on the flat orange plateau.",
        hint: "When the operating dot crosses the vertical dashed critical line $p_{b1}$, what Mach number does the throat reach, and how fast can an upstream acoustic wave ($u - a$) still travel toward the reservoir?",
        check: (sim, params) => {
          const pb = getEffectivePb(sim as TurbomachineryChokingSim, params);
          const { nozzle } = getThermoState(sim as TurbomachineryChokingSim, params);
          return nozzle.choked && pb <= 0.72;
        },
        progressText: (sim, params) => {
          const { nozzle } = getThermoState(sim as TurbomachineryChokingSim, params);
          return `pb/p₀₁ = ${nozzle.pbRatio.toFixed(2)} · ṁ = ${nozzle.mDot.toFixed(3)} / ${nozzle.mDotChoked.toFixed(3)} kg/s (${nozzle.choked ? "Choked" : "Subsonic"})`;
        }
      },
      whyExplanation:
        "You just refuted the unbounded-suction claim and hit compressible gas dynamics' acoustic speed limit. Downstream pressure changes travel upstream along acoustic characteristics at speed $u - a$. Once throat speed reaches $u = a$ ($Ma = 1$), upstream waves stall at the throat, isolating the reservoir and pinning $\\dot{m}_{\\max} \\propto p_{01} A^* / \\sqrt{T_{01}}$. The engineering tradeoff is direct: throttling a choked propulsion duct requires changing chamber pressure $p_{01}$, temperature $T_{01}$, or variable throat geometry $A^*$ rather than exhaust back-pressure.",
      takeaway:
        "Once a nozzle throat hits Mach 1, upstream acoustic signals stall ($u - a = 0$) and cap mass flow at its choked ceiling.",
      formalization: {
        label: "Area-Mach Relation & Choked Mass Flow",
        formula:
          "\\left(\\frac{A}{A^*}\\right)^2 = \\frac{1}{M^2}\\left[\\frac{2}{\\gamma+1}\\left(1+\\frac{\\gamma-1}{2}M^2\\right)\\right]^{\\frac{\\gamma+1}{\\gamma-1}}, \\qquad \\dot{m}_{\\max} = \\frac{p_{01}A^*}{\\sqrt{T_{01}}}\\sqrt{\\frac{\\gamma}{R}}\\left(\\frac{2}{\\gamma+1}\\right)^{\\frac{\\gamma+1}{2(\\gamma-1)}}",
        note:
          "Whenever $p_b/p_{01}$ drops at or below the critical sonic knee $p_{b1}/p_{01}$, the throat stays pinned at $M = 1$ and $\\dot{m} = \\dot{m}_{\\max}$ regardless of further exhaust suction.",
        citations: ["anderson2010"]
      }
    },
    {
      id: "normal-shock-location",
      title: "Marching the Normal Shock Downstream",
      bridgePages: [
        {
          id: "bridge-plateau-to-axial",
          kicker: "Concept Bridge",
          title: "Switching From Mass-Flow Plateau to Axial Ma(x) & p/p01",
          body: "Step 1 proved that mass flow locks completely flat once back-pressure crosses the sonic knee $p_{b1}$. Yet downstream exhaust conditions still reshape the flow dramatically inside the widening diverger past the throat.\n\nTo inspect that internal structure, the bottom panel swaps the mass-flow plateau for two curves along the duct axis $x/L$: orange **Mach number** $Ma(x)$ (left axis, `0` to `2.8`) and green **static pressure ratio** $p / p_{01}$ (right axis, `0` to `1.0`). Notice the glowing vertical shock bar where orange $Ma(x)$ plunges from supersonic to subsonic speed and green pressure jumps up to meet the exhaust boundary. Next, you test whether back-pressure and exit area ratio $A_e / A^*$ can still steer that standing shock even while throat mass flow stays frozen.",
          callout: "Orange $Ma(x)$ and green $p/p_{01}$ pinpoint where supersonic expansion snaps through a standing normal shock inside the cone.",
          presetPatch: { mode: "nozzle", pbRatio: 0.74, exitAreaRatio: 2.2, t01K: 900, bladeSpeedU: 260 },
          visibleLayers: ["nozzle", "axial"],
          focusHandles: [],
          hudIndices: [0, 2, 1],
          autoPlay: false,
          camera: { scale: 1.0, nx: 0.50, ny: 0.50 }
        }
      ],
      body:
        "Right now, the throat is choked ($p_b/p_{01} = 0.74$, $A_e/A^* = 2.2$) and a standing **normal shock** sits partway down the diverging cone, snapping orange $Ma(x)$ below `1` and lifting green $p / p_{01}$ so subsonic diffusion lands cleanly on $p_e = p_b$.\n\nBecause throat mass flow is completely frozen past choking, a colleague argues that downstream exhaust conditions can no longer move the standing shock inside the cone. Test that claim by driving the standing shock out to the nozzle exit rim (or expelling it from the cone entirely) while observing how pre-shock Mach number $Ma_1$ changes as the shock shifts.",
      tryPrompt:
        "Falsify the pinned-shock claim by steering the standing normal shock out to the exit rim or expelling it from the diverging cone completely.",
      presetPatch: { mode: "nozzle", pbRatio: 0.74, exitAreaRatio: 2.2, t01K: 900, bladeSpeedU: 260 },
      visibleControls: ["pbRatio", "exitAreaRatio"],
      visibleLayers: ["nozzle", "axial"],
      focusHandles: ["pb", "area"],
      hudIndices: [0, 2, 1],
      usesClock: false,
      autoPlay: false,
      camera: { scale: 1.0, nx: 0.50, ny: 0.50 },
      goal: {
        prompt: "Steer the standing normal shock to the exit lip or clear it completely out of the diverging cone.",
        hint: "Behind a normal shock, subsonic diffusion must raise static pressure up to $p_b$; if the shock sits farther downstream in wider area with higher $Ma_1$, does exit pressure need to be higher or lower?",
        check: (sim, params) => {
          const { nozzle } = getThermoState(sim as TurbomachineryChokingSim, params);
          return (nozzle.xShock !== null && nozzle.xShock >= 0.85) || (nozzle.choked && nozzle.xShock === null);
        },
        progressText: (sim, params) => {
          const { nozzle } = getThermoState(sim as TurbomachineryChokingSim, params);
          return nozzle.xShock !== null
            ? `Shock at x/L = ${nozzle.xShock.toFixed(2)} · Pre-shock Ma₁ = ${(nozzle.shockMach1 ?? nozzle.exitMach).toFixed(2)}`
            : `Shock cleared exit! (${regimeLabel(nozzle.regime).text})`;
        }
      },
      whyExplanation:
        "You just refuted the pinned-shock claim and balanced the exact Rankine-Hugoniot boundary condition. Although sonic choking isolates the reservoir, the subsonic gas *behind* the shock still senses $p_b$. Lowering exhaust pressure shrinks the subsonic pressure rise needed after the shock, letting supersonic gas expand to a wider cross-section and higher pre-shock $Ma_1$ until the shock exits the lip. In real rocket engines at sea level, over-expansion pushes shocks inside the bell, causing thrust loss and unsteady side-load separation.",
      takeaway:
        "Lower exit back-pressure demands less post-shock subsonic pressure rise, marching the normal shock into wider area ratios until it clears the duct.",
      formalization: {
        label: "Exact Normal-Shock Placement via Effective Throat",
        formula:
          "\\frac{A^*_2}{A^*_1} = \\frac{p_{01}}{p_{02}}(M_1), \\qquad p_e = p_b",
        note:
          "Between upper and lower critical pressures $p_{b2} \\le p_b < p_{b1}$, a standing shock locates at the unique area $A_s$ whose downstream subsonic recovery satisfies $p_e = p_b$.",
        citations: ["anderson2010", "dixon2014turbo"]
      }
    },
    {
      id: "mollier-entropy",
      title: "The Entropy Tax on the Mollier Diagram",
      bridgePages: [
        {
          id: "bridge-shock-to-mollier",
          kicker: "Concept Bridge",
          title: "Measuring Shock Waste With the Mollier (h, s) Diagram",
          body: "Step 2 expelled a standing normal shock out of the diverging cone, raising a natural question: why do propulsion engineers work so hard to eliminate internal shocks? Even though an insulated (**adiabatic**) shock preserves total enthalpy $h_0 = c_p T_0$, violent compression across the thin shock front is irreversible and permanently destroys stagnation pressure ($p_{02} < p_{01}$).\n\nTo make that hidden penalty visible, the bottom-right panel adds the **Mollier diagram**. Static **enthalpy** $h = c_p T$ plots vertically against **specific entropy** $s$ horizontally. Ideal reversible expansion drops straight down ($\\Delta s = 0$), whereas a real normal shock kicks the purple path sharply rightward by $\\Delta s = -R\\ln(p_{02}/p_{01}) > 0$. Next, you probe that entropy tax directly.",
          callout: "Rightward motion on the bottom-right Mollier $(h, s)$ chart directly measures irreversible work lost to the shock.",
          presetPatch: { mode: "nozzle", pbRatio: 0.60, exitAreaRatio: 2.2, t01K: 900, bladeSpeedU: 260 },
          visibleLayers: ["nozzle", "axial", "mollier"],
          focusHandles: [],
          hudIndices: [3],
          autoPlay: false,
          camera: { scale: 1.0, nx: 0.50, ny: 0.50 }
        }
      ],
      body:
        "Right now ($p_b/p_{01} = 0.60$), a strong standing normal shock sits inside the diverging cone and imposes an irreversible entropy tax exceeding `100 J/(kg·K)`. On the bottom-right **Mollier diagram**, the purple trace drops vertically during smooth expansion, then kicks sharply rightward across the shock front.\n\nInspecting that large jump, an intern argues that because the throat is choked and flow enters the cone supersonically, *every* choked supersonic operating point must pay a steep internal entropy tax ($\\Delta s > 0$). Probe across the shock with the axial **Probe**, then test whether you can place the choked nozzle into a supersonic expansion regime whose Mollier trace drops cleanly vertical with negligible entropy loss.",
      tryPrompt:
        "Inspect the shock jump with the axial Probe, then falsify the intern's claim by finding a choked supersonic regime with negligible entropy tax.",
      presetPatch: { mode: "nozzle", pbRatio: 0.60, exitAreaRatio: 2.2, t01K: 900, bladeSpeedU: 260 },
      visibleControls: ["pbRatio", "t01K"],
      visibleLayers: ["nozzle", "axial", "mollier"],
      focusHandles: ["pb", "probe"],
      hudIndices: [0, 2, 3],
      usesClock: false,
      autoPlay: false,
      camera: { scale: 1.0, nx: 0.50, ny: 0.50 },
      goal: {
        prompt: "Falsify the unavoidable-entropy claim by reaching a choked supersonic regime with negligible internal entropy jump.",
        hint: "In an adiabatic nozzle without wall friction, what internal flow feature generates $\\Delta s = -R\\ln(p_{02}/p_{01}) > 0$, and what operating regime removes it from the duct while keeping the throat choked?",
        check: (sim, params) => {
          const { nozzle } = getThermoState(sim as TurbomachineryChokingSim, params);
          return nozzle.choked && nozzle.deltaS < 1.0;
        },
        progressText: (sim, params) => {
          const { nozzle } = getThermoState(sim as TurbomachineryChokingSim, params);
          return `Entropy jump Δs = ${nozzle.deltaS.toFixed(1)} J/kgK · Regime: ${regimeLabel(nozzle.regime).text}`;
        }
      },
      whyExplanation:
        "You just refuted the intern's claim and verified the Second Law on a supersonic duct. An insulated normal shock conserves total enthalpy $h_0 = c_p T_0$, rebounding static temperature upward, yet irreversible viscous dissipation inside the thin shock destroys stagnation pressure ($p_{02} < p_{01}$) and adds $\\Delta s = -R\\ln(p_{02}/p_{01}) > 0$. Clearing the shock restores vertical isentropic expansion ($\\Delta s = 0$) inside the cone, maximizing kinetic energy $\\frac{1}{2}u_e^2 = h_0 - h_e$; in real engines, thin wall boundary layers still add modest friction entropy even without shocks.",
      microCheck: {
        question:
          "Across a stationary normal shock inside an insulated nozzle, stagnation pressure drops to half its upstream value ($p_{02}/p_{01} = 0.50$). A student argues that because zero heat crosses the insulated walls, specific entropy must stay unchanged ($\\Delta s = 0$) and static enthalpy must keep falling. What is the flaw in their argument?",
        options: [
          "Adiabatic walls keep total enthalpy $h_0$ constant, but internal shock irreversibility lowers $p_{02} < p_{01}$, creating $\\Delta s = -R\\ln(0.50) > 0$ while static enthalpy $h$ rebounds upward as flow decelerates.",
          "An adiabatic shock conserves $p_0$ identically while losing half of total enthalpy $h_0$ to acoustic radiation.",
          "Entropy stays strictly zero across any adiabatic process, and only static pressure rises across a normal shock.",
          "Total temperature $T_0$ doubles when $p_{02}/p_{01} = 0.50$ so that $p_0 / T_0$ stays invariant."
        ],
        correctIndex: 0,
        hint: "Does zero external heat transfer ($\\delta q = 0$) guarantee zero internal entropy generation ($\\Delta s = 0$) when irreversible compression destroys $p_0$?",
        explanation:
          "Adiabatic means $\\delta q = 0$, not reversible: by the Second Law, $\\Delta s = \\int \\delta q/T + s_{\\text{gen}} = s_{\\text{gen}} > 0$. First-Law energy keeps $h_0 = h + \\frac{1}{2}u^2$ constant (so slowing from supersonic to subsonic raises static enthalpy $h$), while destroying $p_0$ kicks the Mollier state rightward by $\\Delta s = -R\\ln(0.50) \\approx 199\\text{ J/(kg}\\cdot\\text{K)}$."
      },
      takeaway:
        "Adiabatic shocks conserve total enthalpy while destroying stagnation pressure, imposing an irreversible entropy tax $\\Delta s = -R\\ln(p_{02}/p_{01})$.",
      formalization: {
        label: "Mollier (h, s) Second-Law Shock Loss",
        formula:
          "h = c_p T, \\qquad \\Delta s = s_2 - s_1 = -R\\ln\\!\\left(\\frac{p_{02}}{p_{01}}\\right) \\ge 0",
        note:
          "Reversible aerodynamic expansion drops vertically on the Mollier chart ($\\Delta s = 0$), whereas shock irreversibility shifts right and directly reduces turbine stage efficiency.",
        citations: ["dixon2014turbo", "ferziger2020"]
      }
    },
    {
      id: "euler-vki-kpis",
      title: "VKI-LS59 Euler Stage & 6 Turbine KPIs",
      bridgePages: [
        {
          id: "bridge-nozzle-to-euler",
          kicker: "Concept Bridge",
          title: "Turning Swirling Gas Into Shaft Power (Velocity Triangles)",
          body: "Steps 1 through 3 studied a stationary nozzle duct, where gas accelerates but produces zero shaft work. Inside a real jet turbine, that stationary stator feeds hot, swirling gas directly into a spinning rotor wheel moving sideways at blade speed $U$. Because the blades move, engineers connect absolute gas velocity $\\mathbf{V}$ (blue), blade speed $\\mathbf{U}$ (green), and blade-relative velocity $\\mathbf{W}$ (orange) through the vector triangle $\\mathbf{V} = \\mathbf{W} + \\mathbf{U}$.\n\nBy **Euler's turbomachinery equation**, shaft power equals $\\dot{m}\\,U\\,(V_{\\theta 1} - V_{\\theta 2})$, tying tangential swirl turning directly to pressure ratio $Pr$, temperature ratio $Tr$, isentropic efficiency $\\eta_{\\text{is}}$, and exit angle $\\alpha_2$. Next, you will test how rotor speed reshapes all six **VKI-LS59** metrics.",
          callout: "Shifting rotor speed $U$ tilts relative vector $\\mathbf{W} = \\mathbf{V} - \\mathbf{U}$ and couples all six VKI-LS59 turbine metrics together.",
          presetPatch: { mode: "euler", pbRatio: 0.50, exitAreaRatio: 2.2, t01K: 900, bladeSpeedU: 260 },
          visibleLayers: ["euler", "plateau"],
          focusHandles: [],
          hudIndices: [1, 4],
          autoPlay: false,
          camera: { scale: 1.0, nx: 0.50, ny: 0.50 }
        }
      ],
      body:
        "We are now in the **VKI-LS59** turbine stage view at starting blade speed $U = 260\\text{ m/s}$, showing the stator-exit (angle $\\alpha_1$) and rotor-exit (angle $\\alpha_2$) velocity triangles above the choked mass-flow plateau.\n\nInspecting Euler's shaft-power law $\\text{Power} = \\dot{m}\\,U\\,(V_{\\theta 1} - V_{\\theta 2})$, a designer assumes that changing wheel speed $U$ leaves the relative velocity geometry and exit angle $\\alpha_2$ intact while scaling shaft power simply in proportion to $U$. Put that assumption to the test by exploring a strongly off-design rotor speed and tracking how the orange relative vectors and all six VKI-LS59 stage metrics respond.",
      tryPrompt:
        "Test the linear-power assumption by exploring a strongly off-design rotor speed and tracking how the velocity triangles and six VKI-LS59 KPIs co-vary.",
      presetPatch: { mode: "euler", pbRatio: 0.50, exitAreaRatio: 2.2, t01K: 900, bladeSpeedU: 260 },
      visibleControls: ["bladeSpeedU", "t01K"],
      visibleLayers: ["euler", "plateau"],
      focusHandles: ["bladeU", "pb"],
      hudIndices: [1, 2, 3, 4],
      usesClock: false,
      autoPlay: false,
      camera: { scale: 1.0, nx: 0.50, ny: 0.50 },
      goal: {
        prompt: "Explore a strongly off-design rotor-speed regime to test how swirl turning, exit angle, and shaft power couple.",
        hint: "In $\\mathbf{W} = \\mathbf{V} - \\mathbf{U}$, when rotor speed $U$ departs far from its `260 m/s` baseline at fixed stator velocity $\\mathbf{V}_1$, how do relative incidence $\\mathbf{W}$ and tangential swirl extraction $(V_{\\theta 1} - V_{\\theta 2})$ change?",
        check: (sim, params) => Math.abs(getEffectiveBladeSpeed(sim as TurbomachineryChokingSim, params) - 260) >= 60,
        progressText: (sim, params) => {
          const u = getEffectiveBladeSpeed(sim as TurbomachineryChokingSim, params);
          const { kpis } = getThermoState(sim as TurbomachineryChokingSim, params);
          return `Blade U = ${Math.round(u)} m/s · Shift = ${Math.round(Math.abs(u - 260))} m/s · Power = ${kpis.power.toFixed(1)} kW`;
        }
      },
      whyExplanation:
        "You just refuted the simple linear-power assumption and saw why turbine stages peak near a narrow design speed. Shifting wheel speed $U$ tilts the blade-relative inflow $\\mathbf{W}_1 = \\mathbf{V}_1 - \\mathbf{U}$ and shifts absolute exit swirl $V_{\\theta 2} = W_{\\theta 2} + U$, altering exit angle $\\alpha_2$, incidence loss, and efficiency $\\eta_{\\text{is}}$ simultaneously. Designers trade higher $U$ (better aerodynamic work extraction up to optimum loading) against centrifugal blade stress and off-design incidence stall, which is why all six VKI-LS59 metrics must be audited together.",
      takeaway:
        "Changing rotor speed $U$ tilts blade-relative vectors $\\mathbf{W} = \\mathbf{V} - \\mathbf{U}$, coupling swirl turning, incidence loss, and all six VKI-LS59 KPIs.",
      formalization: {
        label: "Euler Turbomachinery Work & VKI-LS59 KPIs",
        formula:
          "\\mathbf{V} = \\mathbf{W} + \\mathbf{U}, \\qquad \\text{Power} = \\dot{m}\\,U\\,(V_{\\theta 1} - V_{\\theta 2}), \\qquad \\eta_{is} = \\frac{h_{01} - h_{02}}{h_{01} - h_{02,is}}",
        note:
          "VKI-LS59 turbine cascades are audited across six integrated engineering metrics: mass flow $Q$, shaft power, pressure ratio $Pr$, temperature ratio $Tr$, isentropic efficiency $\\eta_{\\text{is}}$, and exit angle $\\alpha_2$.",
        citations: ["dixon2014turbo", "geotransolver2025"]
      }
    }
  ],
  masteryQuiz: [
    {
      id: "lab15-q1-choked-plateau",
      title: "Choked Mass-Flow Scaling With Pressure and Temperature",
      question:
        "A choked rocket nozzle operates at reservoir pressure $p_{01}$ and total temperature $T_{01}$ with fixed throat area $A^*$. An engineer proposes two ways to boost mass flow $\\dot{m}_{\\max}$: (A) cut exhaust back-pressure $p_b$ in half, or (B) quadruple reservoir temperature $T_{01}$ at constant $p_{01}$ so throat sound speed doubles. What actually happens to $\\dot{m}_{\\max}$?",
      options: [
        "Option A doubles $\\dot{m}_{\\max}$ via stronger suction, while Option B doubles $\\dot{m}_{\\max}$ because sound speed $a \\propto \\sqrt{T_{01}}$ doubles.",
        "Option A leaves $\\dot{m}_{\\max}$ completely unchanged (upstream acoustic signals stall at $Ma = 1$), while Option B cuts $\\dot{m}_{\\max}$ in half because density falls as $1/T_{01}$ faster than sound speed rises ($\\dot{m}_{\\max} \\propto p_{01} A^* / \\sqrt{T_{01}}$).",
        "Option A leaves $\\dot{m}_{\\max}$ unchanged, while Option B doubles $\\dot{m}_{\\max}$ because hotter gas accelerates faster through the sonic throat.",
        "Both options leave $\\dot{m}_{\\max}$ strictly unchanged because choked mass flow depends solely on throat area $A^*$."
      ],
      correctIndex: 1,
      hint: "How do throat density $\\rho^* \\propto p_{01}/T_{01}$ and throat sound speed $a^* \\propto \\sqrt{T_{01}}$ combine inside $\\dot{m}_{\\max} = \\rho^* a^* A^*$, and can a downstream pressure drop cross $Ma = 1$?",
      explanation:
        "At $Ma = 1$, upstream acoustic characteristics stall ($u - a = 0$), so halving $p_b$ cannot reach the reservoir and leaves $\\dot{m}_{\\max}$ unchanged. Quadrupling $T_{01}$ at fixed $p_{01}$ doubles $a^* \\propto \\sqrt{T_{01}}$ but quarters density $\\rho^* \\propto 1/T_{01}$, cutting $\\dot{m}_{\\max} = \\rho^* a^* A^* \\propto 1/\\sqrt{T_{01}}$ in half.",
      presetPatch: { mode: "nozzle", pbRatio: 0.50, exitAreaRatio: 2.2, t01K: 900, bladeSpeedU: 260 },
      visibleLayers: ["nozzle", "plateau"],
      hudIndices: [0, 1]
    },
    {
      id: "lab15-q2-shock-motion",
      title: "Flawed Prediction About Shock Direction",
      question:
        "A standing normal shock sits partway down a choked nozzle diverger at $x/L = 0.65$. When an operator lowers outside back-pressure $p_b/p_{01}$, a student predicts the shock must move *upstream* toward the throat so pre-shock $Ma_1$ weakens and drops less total pressure. What is the flaw in their prediction?",
      options: [
        "Because the throat is choked, no downstream pressure change can move the shock at all.",
        "Lowering $p_b$ unchokes the throat first, collapsing the entire diverging cone back to subsonic Venturi flow.",
        "Lower $p_b$ requires less post-shock subsonic pressure recovery, so supersonic gas expands farther downstream into wider area with higher $Ma_1$ until the shock exits the lip.",
        "Shocks always sit at the minimum cross-section $A^*$ regardless of exit back-pressure."
      ],
      correctIndex: 2,
      hint: "As the shock moves downstream into larger area ratio $A_s / A^*$, does pre-shock static pressure fall further and does post-shock exit pressure $p_e$ decrease or increase?",
      explanation:
        "Although throat mass flow is frozen, subsonic flow behind the shock still communicates with $p_b$. Lowering $p_b$ reduces the pressure boost needed across the shock and subsonic diffuser, marching the shock downstream into larger $A_s/A^*$ (stronger $Ma_1$, larger $A^*_2 = A^*_1 p_{01}/p_{02}$) until it clears the exit plane.",
      presetPatch: { mode: "nozzle", pbRatio: 0.64, exitAreaRatio: 2.2, t01K: 900, bladeSpeedU: 260 },
      visibleLayers: ["nozzle", "axial"],
      hudIndices: [0, 2]
    },
    {
      id: "lab15-q3-entropy-sign",
      title: "Why Adiabatic Shocks Reduce Exit Kinetic Energy",
      question:
        "Two insulated nozzles expand air from the same reservoir $(p_{01}, T_{01})$ to the same exhaust pressure $p_e$: Nozzle A is shock-free ($\\Delta s = 0$), while Nozzle B has an internal normal shock ($\\Delta s > 0$). Since both ducts are adiabatic and conserve total enthalpy $h_{0e} = h_{01}$, why does Nozzle B exit with lower kinetic energy $\\frac{1}{2}u_e^2$?",
      options: [
        "Because the shock cools the gas below $T_{01}$, reducing $h_{0e}$ by $T_{01}\\Delta s$ before the exit plane.",
        "Because constant-pressure isobars slope downward with $s$ on the Mollier chart, lowering static enthalpy below its isentropic value.",
        "Because Nozzle B's choked mass flow drops proportionally to $p_{02}/p_{01}$, halving its exit momentum.",
        "Because constant-pressure isobars rise as entropy increases on the Mollier $(h, s)$ chart, so Nozzle B meets the $p_e$ isobar at a higher static enthalpy $h_e > h_{e,\\text{is}}$, leaving a smaller kinetic-energy drop $h_{01} - h_e$."
      ],
      correctIndex: 3,
      hint: "On a Mollier $(h, s)$ diagram where $h_{01} = h_e + \\frac{1}{2}u_e^2$ is fixed, how does the $p_e$ isobar slope as entropy $s$ increases rightward?",
      explanation:
        "Along a constant-pressure isobar, $(\\partial h / \\partial s)_p = T > 0$, so isobars fan upward and rightward. Shifting right by $\\Delta s = -R\\ln(p_{02}/p_{01}) > 0$ forces the exhaust state to hit the $p_e$ isobar at a higher static enthalpy $h_e > h_{e,\\text{is}}$, directly shrinking available exit kinetic energy $\\frac{1}{2}u_e^2 = h_{01} - h_e$.",
      presetPatch: { mode: "nozzle", pbRatio: 0.60, exitAreaRatio: 2.2, t01K: 900, bladeSpeedU: 260 },
      visibleLayers: ["nozzle", "axial", "mollier"],
      hudIndices: [3]
    },
    {
      id: "lab15-q4-velocity-triangle",
      title: "Computing Relative Velocity in a Spinning Rotor",
      question:
        "Hot gas leaves a stationary stator vane with axial velocity $V_x = 200\\text{ m/s}$ and tangential swirl $V_{\\theta 1} = 450\\text{ m/s}$, entering a rotor moving tangentially at $U = 250\\text{ m/s}$ in the same direction. What are the blade-relative components $(W_x, W_{\\theta 1})$ felt by the spinning rotor?",
      options: [
        "$W_x = 200\\text{ m/s}$ and $W_{\\theta 1} = 200\\text{ m/s}$, because $\\mathbf{W} = \\mathbf{V} - \\mathbf{U}$ subtracts wheel motion only from the tangential component.",
        "$W_x = 200\\text{ m/s}$ and $W_{\\theta 1} = 700\\text{ m/s}$, because rotor wheel speed adds to incoming tangential swirl.",
        "$W_x = -50\\text{ m/s}$ and $W_{\\theta 1} = 450\\text{ m/s}$, because blade motion opposes axial flow through the stage.",
        "$W_x = 450\\text{ m/s}$ and $W_{\\theta 1} = 200\\text{ m/s}$, because frame rotation swaps axial and tangential velocity components."
      ],
      correctIndex: 0,
      hint: "In the vector relation $\\mathbf{V} = \\mathbf{W} + \\mathbf{U}$, along which coordinate axis does blade velocity $\\mathbf{U}$ point, and which sign isolates $\\mathbf{W}$?",
      explanation:
        "The rotor wheel translates purely along the tangential direction ($U_x = 0, U_\\theta = 250\\text{ m/s}$). Subtracting $\\mathbf{U}$ from $\\mathbf{V}$ leaves axial speed unchanged ($W_x = V_x = 200\\text{ m/s}$) and reduces tangential swirl to $W_{\\theta 1} = V_{\\theta 1} - U = 450 - 250 = 200\\text{ m/s}$.",
      presetPatch: { mode: "euler", pbRatio: 0.52, exitAreaRatio: 1.9, t01K: 950, bladeSpeedU: 280 },
      visibleLayers: ["euler", "plateau"],
      hudIndices: [1, 4]
    },
    {
      id: "lab15-q5-euler-work",
      title: "Why Small Exit-Angle Errors Distort VKI-LS59 Shaft Power",
      question:
        "A fast CFD surrogate achieves `< 1%` surface-pressure error on the VKI-LS59 turbine cascade, yet mispredicts Euler shaft power $\\text{Power} = \\dot{m}\\,U\\,(V_{\\theta 1} - V_{\\theta 2})$ by `18%`. Why can low surface-pressure error still mask a huge shaft-power error?",
      options: [
        "Because Euler shaft power depends solely on inlet stagnation temperature $T_{01}$ and ignores trailing-edge flow angles.",
        "Because tiny biases in trailing-edge exit angle $\\alpha_2$ or choked mass flow $Q$ shift tangential swirl $V_{\\theta 2} = V_x \\tan\\alpha_2$ and directly compound inside $\\dot{m}\\,U\\,(V_{\\theta 1} - V_{\\theta 2})$.",
        "Because surface pressure decouples from tangential momentum whenever a turbine stator is choked.",
        "Because isentropic efficiency $\\eta_{\\text{is}}$ is constant for every blade geometry once $U$ is fixed."
      ],
      correctIndex: 1,
      hint: "How sensitively does tangential exit swirl $V_{\\theta 2} = V_x \\tan\\alpha_2$ respond to a few degrees of error in a steeply turned trailing-edge angle $\\alpha_2$?",
      explanation:
        "Near steep turbine turning angles ($|\\alpha_2| \\approx 60^\\circ\\text{ to }70^\\circ$), $\\tan\\alpha_2$ has a steep derivative $\\sec^2\\alpha_2 \\gg 1$, so a `2°` to `3°` wake-angle bias shifts $V_{\\theta 2}$ dramatically and multiplies with mass flow $Q$ inside Euler's equation. Auditing all six VKI-LS59 KPIs together catches these global conservation and work errors immediately.",
      presetPatch: { mode: "euler", pbRatio: 0.50, exitAreaRatio: 2.2, t01K: 900, bladeSpeedU: 260 },
      visibleLayers: ["euler", "plateau"],
      hudIndices: [1, 4]
    }
  ],
  diveDeeper: [
    {
      id: "dd-lab15-intro-1",
      slideIds: ["intro-0-overview", "intro-1-jet-flow"],
      title: "Quasi-1D Compressible Conservation & Stagnation Relations",
      category: "theory",
      formula:
        "\\frac{T_0}{T} = 1 + \\frac{\\gamma - 1}{2}M^2, \\qquad \\frac{p_0}{p} = \\left(1 + \\frac{\\gamma - 1}{2}M^2\\right)^{\\frac{\\gamma}{\\gamma - 1}}",
      markdown:
        "Quasi-1D nozzle theory integrates steady continuity $\\rho u A = \\dot{m}$, Euler momentum, and adiabatic energy $c_p T + \\frac{1}{2}u^2 = c_p T_0$ across gently varying area $A(x)$ using $a^2 = \\gamma R T$ [@anderson2010]. Factoring $u^2/(2 c_p T) = \\frac{\\gamma-1}{2}M^2$ yields $T_0/T$, and inserting the isentropic law $p/p_0 = (T/T_0)^{\\gamma/(\\gamma-1)}$ gives $p_0/p$. Note the calorically perfect-gas edge case: above `~1000 K`, vibrational excitation lowers $\\gamma(T)$, so high-temperature turbine solvers tabulate real-gas enthalpy $h(T)$ instead of fixed $c_p$.",
      citations: ["anderson2010"]
    },
    {
      id: "dd-lab15-intro-2",
      slideId: "intro-2-choked-plateau",
      title: "Characteristic Eigenvalues & Acoustic Isolation at Mach 1",
      category: "theory",
      formula:
        "\\lambda_{\\pm} = u \\pm a, \\qquad u = a \\implies \\lambda_- = u - a = 0",
      markdown:
        "Linearizing the unsteady 1D Euler equations yields three Riemann characteristics with speeds $u - a$, $u$, and $u + a$ [@anderson2010]. Subsonic flow ($u < a$) maintains $\\lambda_- < 0$, allowing downstream exhaust perturbations to propagate upstream into the chamber; once the throat reaches $u = a$, the upstream characteristic stalls ($\\lambda_- = 0$) and turns into a one-way acoustic horizon. In real viscous ducts, boundary-layer displacement thickness $\\delta^*$ shrinks the effective sonic area $A^*_{\\text{eff}} < A^*_{\\text{geom}}$, slightly lowering true choked mass flow via a discharge coefficient $C_d < 1$.",
      citations: ["anderson2010"]
    },
    {
      id: "dd-lab15-intro-3",
      slideId: "intro-3-axial-regimes",
      title: "Derivation of the Area-Velocity Sign Flip Across Mach 1",
      category: "theory",
      formula:
        "\\frac{dA}{A} = (M^2 - 1)\\frac{du}{u}",
      markdown:
        "Taking the logarithmic differential of $\\rho u A = \\text{const}$ gives $d\\rho/\\rho + du/u + dA/A = 0$; substituting Euler momentum $dp = -\\rho u\\,du$ and isentropic sound speed $d\\rho = dp / a^2 = -(\\rho u / a^2)\\,du$ yields $dA/A = (M^2 - 1)\\,du/u$ [@anderson2010]. At $M = 1$, smooth acceleration ($du/dx > 0$) requires $dA/dx = 0$ (a geometric throat), while $dA/dx = 0$ with $M < 1$ yields $du/dx = 0$ (subsonic Venturi peak). Because $dM/dx$ has a $0/0$ removable singularity at the throat, explicit marching schemes must handle sonic points carefully.",
      citations: ["anderson2010"]
    },
    {
      id: "dd-lab15-intro-4",
      slideId: "intro-4-mollier",
      title: "Gibbs Identity, Entropy Generation & Why Expansion Shocks Are Forbidden",
      category: "theory",
      formula:
        "T\\,ds = dh - \\frac{dp}{\\rho} \\implies s_2 - s_1 = c_p\\ln\\frac{T_{02}}{T_{01}} - R\\ln\\frac{p_{02}}{p_{01}} = -R\\ln\\frac{p_{02}}{p_{01}}",
      markdown:
        "Integrating Gibbs' relation $ds = c_p\\,dT/T - R\\,dp/p$ between stagnation states yields $\\Delta s$ directly from total ratios because isentropic deceleration to $(p_0, T_0)$ preserves $s$ [@dixon2014turbo]. Across a stationary adiabatic shock, $T_{02} = T_{01}$ cancels the first term, leaving $\\Delta s = -R\\ln(p_{02}/p_{01})$. Although the Rankine-Hugoniot jump equations mathematically admit a reversed subsonic-to-supersonic branch ($M_1 < 1 \\to M_2 > 1$), that branch produces $\\Delta s < 0$ and violates the Second Law, so numerical Riemann solvers must enforce an entropy fix to reject expansion shocks [@anderson2010].",
      citations: ["dixon2014turbo", "anderson2010"]
    },
    {
      id: "dd-lab15-intro-5",
      slideId: "intro-5-euler-triangles",
      title: "Rotating Reference Frames & Rothalpy Conservation",
      category: "theory",
      formula:
        "\\mathbf{V} = \\mathbf{W} + \\mathbf{U}, \\qquad I = h + \\frac{1}{2}W^2 - \\frac{1}{2}U^2 = h_0 - U V_\\theta",
      markdown:
        "Inside a spinning rotor, moving blades perform shaft work on the fluid, so absolute stagnation enthalpy $h_0$ drops along streamlines and is no longer invariant [@dixon2014turbo]. Substituting $V^2 = W^2 + U^2 + 2 U W_\\theta$ into Euler's work law $\\Delta h_0 = \\Delta(U V_\\theta)$ proves that **rothalpy** $I = h_0 - U V_\\theta = h + \\frac{1}{2}W^2 - \\frac{1}{2}U^2$ stays strictly conserved across an adiabatic, steady rotor row even when blade radius $r$ changes (as in centrifugal impellers). CFD codes solve rotating passages in the relative frame by adding Coriolis and centrifugal source terms.",
      citations: ["dixon2014turbo"]
    },
    {
      id: "dd-lab15-intro-6",
      slideId: "intro-6-vki-kpis",
      title: "VKI-LS59 Cascade Benchmark & Integrated KPI Audits",
      category: "systems",
      formula:
        "\\text{Power} = \\dot{m}\\,U\\,(V_{\\theta 1} - V_{\\theta 2}), \\qquad \\eta_{is} = \\frac{h_{01} - h_{02}}{h_{01} - h_{02,is}}",
      markdown:
        "The von Karman Institute LS59 transonic turbine guide vane is a standard benchmark for validating compressible CFD solvers and neural surrogates such as `GeoTransolver` [@geotransolver2025]. Because trailing-edge shock-wake interactions sit in a tiny fraction of mesh cells, low domain-averaged pressure $L_2$ error routinely hides systematic biases in exit flow angle $\\alpha_2$ and total-pressure loss. Production qualification therefore audits all six integrated engineering KPIs simultaneously: mass flow $Q$, shaft power, pressure ratio $Pr$, temperature ratio $Tr$, isentropic efficiency $\\eta_{\\text{is}}$, and exit angle $\\alpha_2$ [@dixon2014turbo].",
      citations: ["dixon2014turbo", "geotransolver2025"]
    },
    {
      id: "dd-lab15-step-1",
      slideId: "area-mach-choking",
      title: "Derivation of Choked Mass-Flow Scaling & Thermal Tradeoff",
      category: "theory",
      formula:
        "\\dot{m}_{\\max} = \\frac{p_{01} A^*}{\\sqrt{T_{01}}}\\sqrt{\\frac{\\gamma}{R}}\\left(\\frac{2}{\\gamma+1}\\right)^{\\frac{\\gamma+1}{2(\\gamma-1)}}",
      markdown:
        "Evaluating $\\dot{m} = \\rho^* a^* A^*$ at $M = 1$ inserts $T^*/T_{01} = 2/(\\gamma+1)$ and $\\rho^*/\\rho_{01} = (2/(\\gamma+1))^{1/(\\gamma-1)}$ alongside $\\rho_{01} = p_{01}/(R T_{01})$ and $a^* = \\sqrt{\\gamma R T^*}$ [@anderson2010]. Notice the counterintuitive $1/\\sqrt{T_{01}}$ scaling: raising combustor temperature boosts sound speed as $\\sqrt{T_{01}}$ but thins gas density as $1/T_{01}$, cutting choked mass flux unless chamber pressure $p_{01}$ rises proportionally. In gas turbines, this links compressor pressure ratio and turbine inlet temperature directly to fixed first-stage nozzle throat area $A^*$ [@ferziger2020].",
      citations: ["anderson2010", "ferziger2020"]
    },
    {
      id: "dd-lab15-bridge-2",
      slideId: "bridge-plateau-to-axial",
      title: "Dual Roots of the Area-Mach Relation & Root-Finding Stability",
      category: "theory",
      formula:
        "\\frac{A}{A^*} = \\frac{1}{M}\\left[\\frac{2}{\\gamma+1}\\left(1+\\frac{\\gamma-1}{2}M^2\\right)\\right]^{\\frac{\\gamma+1}{2(\\gamma-1)}}",
      markdown:
        "Because $f(M) = A/A^*$ has a unique global minimum $f(1) = 1$ with $f'(1) = 0$ and diverges as $M \\to 0^+$ and $M \\to \\infty$, every downstream area ratio $A/A^* > 1$ admits exactly one subsonic root ($M < 1$) and one supersonic root ($M > 1$) [@anderson2010]. Numerically, $f'(M) = 0$ at $M = 1$ breaks naive Newton iterations near the throat by overshooting across branches, so robust solvers bracket each branch separately (e.g., bisection or safeguarded Newton on $(0, 1)$ and $(1, \\infty)$) using the exit back-pressure to select the physical branch.",
      citations: ["anderson2010"]
    },
    {
      id: "dd-lab15-step-2",
      slideId: "normal-shock-location",
      title: "Rankine-Hugoniot Effective Throat & Boundary-Layer Separation",
      category: "systems",
      formula:
        "\\frac{A^*_2}{A^*_1} = \\frac{p_{01}}{p_{02}}(M_1), \\qquad M_2^2 = \\frac{1 + \\frac{\\gamma-1}{2}M_1^2}{\\gamma M_1^2 - \\frac{\\gamma-1}{2}}",
      markdown:
        "Since $\\dot{m}$ and $T_0$ stay invariant across an adiabatic normal shock while stagnation pressure drops to $p_{02}$, the choked mass-flow formula requires $p_{01} A^*_1 = p_{02} A^*_2$, enlarging the effective downstream sonic throat to $A^*_2 = A^*_1 (p_{01}/p_{02})$ [@anderson2010]. Quasi-1D solvers locate $x_{\\text{shock}}$ by root-finding $A_s$ so subsonic recovery at $A_e / A^*_2$ hits $p_e = p_b$. In real 3D nozzles, strong adverse shock pressure jumps ($p_2/p_1 \\gtrsim 2$) detach turbulent wall boundary layers into lambda-shock separation (Summerfield criterion), creating violent asymmetric side loads during rocket ignition [@ferziger2020].",
      citations: ["anderson2010", "ferziger2020"]
    },
    {
      id: "dd-lab15-bridge-3",
      slideId: "bridge-shock-to-mollier",
      title: "Cubic Growth of Weak-Shock Entropy Loss",
      category: "theory",
      formula:
        "\\frac{\\Delta s}{R} \\approx \\frac{2\\gamma}{3(\\gamma + 1)^2}(M_1^2 - 1)^3 \\quad (M_1 \\to 1^+)",
      markdown:
        "Taylor-expanding the exact Rankine-Hugoniot total-pressure ratio around $M_1 = 1^+$ cancels both the first- and second-order terms in $(M_1^2 - 1)$, leaving a leading cubic entropy jump $\\Delta s / R \\propto (M_1^2 - 1)^3$ [@anderson2010]. Consequently, weak transonic shocks at $M_1 = 1.10$ incur negligible entropy loss (`~0.1%` total-pressure drop), whereas raising $M_1$ to `1.50` multiplies entropy loss by more than `200x`. Transonic supercritical airfoils and turbine vanes exploit this cubic knee by shaping suction surfaces to hold pre-shock $M_1 \\lesssim 1.25$ [@dixon2014turbo].",
      citations: ["anderson2010", "dixon2014turbo"]
    },
    {
      id: "dd-lab15-step-3",
      slideId: "mollier-entropy",
      title: "Mollier Isobar Divergence & Available Work Loss",
      category: "theory",
      formula:
        "\\left(\\frac{\\partial h}{\\partial s}\\right)_p = T > 0, \\qquad \\Delta h_{\\text{lost}} \\approx T_e\\,\\Delta s = -R T_e\\ln\\!\\left(\\frac{p_{02}}{p_{01}}\\right)",
      markdown:
        "From Gibbs' identity $dh = T\\,ds + dp/\\rho$, constant-pressure isobars on the Mollier $(h, s)$ plane have positive slope $T$ and fan apart as temperature rises [@dixon2014turbo]. Any irreversible rightward shift $\\Delta s > 0$ therefore intersects the target exhaust isobar $p_e$ at a higher static enthalpy $h_e > h_{e,\\text{is}}$ by roughly $T_e\\,\\Delta s$, reducing exit kinetic energy $\\frac{1}{2}u_e^2 = h_{01} - h_e$ directly. In multi-stage turbines, this upward isobar fanning also creates the **reheat factor**: waste heat from an upstream stage stays available for partial work recovery in downstream stages.",
      citations: ["dixon2014turbo"]
    },
    {
      id: "dd-lab15-bridge-4",
      slideId: "bridge-nozzle-to-euler",
      title: "Degree of Reaction & Stator-Rotor Pressure Split",
      category: "theory",
      formula:
        "R_{\\text{deg}} = \\frac{h_1 - h_2}{h_{01} - h_{02}}, \\qquad \\Delta h_0 = U(V_{\\theta 1} - V_{\\theta 2})",
      markdown:
        "Turbine designers partition static enthalpy drop between stationary stator vanes and spinning rotor blades using the **degree of reaction** $R_{\\text{deg}}$ [@dixon2014turbo]. Zero-reaction impulse stages drop all pressure in the stator and turn high-speed flow at constant static pressure in the rotor, extracting high work per stage ($\\psi \\approx 2$) at higher Mach losses; `50%`-reaction stages split expansion evenly so both blade rows stay in favorable accelerating pressure gradients, suppressing boundary-layer separation and achieving peak efficiency.",
      citations: ["dixon2014turbo"]
    },
    {
      id: "dd-lab15-step-4",
      slideId: "euler-vki-kpis",
      title: "Stage Loading, Off-Design Incidence & Surrogate Qualification",
      category: "systems",
      formula:
        "\\psi = \\frac{\\Delta h_0}{U^2} = \\frac{V_{\\theta 1} - V_{\\theta 2}}{U}, \\qquad \\phi = \\frac{V_x}{U}",
      markdown:
        "Normalizing Euler work by $U^2$ defines the stage loading coefficient $\\psi$ and flow coefficient $\\phi$, which govern the Smith chart efficiency contours of axial turbines [@dixon2014turbo]. Shifting wheel speed $U$ away from design tilts the relative inflow angle $\\beta_1 = \\arctan((V_{\\theta 1} - U)/V_x)$ off the rotor leading edge, triggering separation and shock losses that shift all six VKI-LS59 KPIs together. Differentiable surrogates like `GeoTransolver` [@geotransolver2025] therefore couple surface-field training with integrated flux and torque audits before inverse blade optimization.",
      citations: ["dixon2014turbo", "geotransolver2025"]
    }
  ],
  initSim: (params) => ({
    probeNx: 0.65,
    pbOverride: null,
    areaOverride: null,
    bladeUOverride: null,
    lastParamPb: Number(params.pbRatio ?? 0.64),
    lastParamArea: Number(params.exitAreaRatio ?? 2.2),
    lastParamBladeU: Number(params.bladeSpeedU ?? 260),
    flowPhase: 0,
    lastKey: "",
    cachedNozzle: null,
    cachedKpis: null
  }),
  stepSim: (sim, dt) => {
    sim.flowPhase = (sim.flowPhase + dt * 1.1) % 1000;
  },
  resetSim: (sim, params) => {
    sim.probeNx = 0.65;
    sim.pbOverride = null;
    sim.areaOverride = null;
    sim.bladeUOverride = null;
    sim.lastParamPb = Number(params.pbRatio ?? 0.64);
    sim.lastParamArea = Number(params.exitAreaRatio ?? 2.2);
    sim.lastParamBladeU = Number(params.bladeSpeedU ?? 260);
    sim.flowPhase = 0;
    sim.lastKey = "";
    sim.cachedNozzle = null;
    sim.cachedKpis = null;
  },
  getHud: (sim, params) => {
    const { nozzle, kpis } = getThermoState(sim, params);
    const reg = regimeLabel(nozzle.regime);
    return [
      { label: "Regime", value: reg.text.split(" ")[0], tone: reg.tone },
      { label: "Mass Flow Q", value: `${kpis.Q.toFixed(3)} kg/s`, tone: nozzle.choked ? "orange" : "blue" },
      {
        label: nozzle.xShock !== null ? "Shock x/L" : "Exit Ma",
        value: nozzle.xShock !== null ? nozzle.xShock.toFixed(2) : nozzle.exitMach.toFixed(2),
        tone: nozzle.xShock !== null ? "orange" : "ink"
      },
      { label: "Δs Entropy", value: `${nozzle.deltaS.toFixed(1)} J/kgK`, tone: nozzle.deltaS > 1 ? "red" : "green" },
      { label: "VKI η_is", value: `${(kpis.eth_is * 100).toFixed(1)}%`, tone: "purple" }
    ];
  },
  getHandles: (safe, state) => {
    const outer = insetSafe(safe, 16);
    const mode = String(state.params.mode ?? "nozzle");
    const showAxial = hasLayer(state, "axial");
    const showMollier = hasLayer(state, "mollier");
    const showPlateau = hasLayer(state, "plateau") && (mode === "euler" || !showAxial);
    const showBottom = mode === "euler" ? showPlateau : showPlateau || showAxial;
    const isTripleStacked = mode === "nozzle" && showAxial && showMollier && outer.w < 520;
    const { topBox, botBox } = splitPanels(outer, showBottom, isTripleStacked);
    const topInner = innerFromPanel(topBox, outer.fullW, outer.fullH);
    const { nozzle, kpis } = getThermoState(state.sim, state.params);

    if (mode === "euler") {
      const botInner = botBox ? innerFromPanel(botBox, outer.fullW, outer.fullH) : topInner;
      const padL = 44;
      const padR = 16;
      const padT = 24;
      const padB = 22;
      const pw = Math.max(40, botInner.w - padL - padR);
      const ph = Math.max(24, botInner.h - padT - padB);
      const mDotRefMax = getRefMaxMdot(nozzle.exitAreaRatio);
      const px = botInner.x + padL + ((1.0 - clamp(nozzle.pbRatio, 0.05, 1.0)) / 0.95) * pw;
      const py = botInner.y + padT + ph - clamp(nozzle.mDot / mDotRefMax, 0, 1) * ph;

      const tri = kpis.inletTriangle;
      const cx = topInner.x + topInner.w * 0.28;
      const topY = topInner.y + 4;
      const maxTriH = Math.max(36, topInner.h - 46);
      const scale = Math.min(maxTriH * 0.85, topInner.w * 0.28, 92) / Math.max(250, tri.Vx, Math.abs(tri.Vtheta), tri.U);
      const ox = cx - tri.Vtheta * scale * 0.35;
      const oy = topY + 20;
      const vxEndX = ox + tri.Vtheta * scale;
      const vxEndY = oy + tri.Vx * scale;
      const wEndX = vxEndX - tri.U * scale;

      const eulerHandles: DragHandle[] = [
        {
          id: "bladeU",
          x: clamp(wEndX, topInner.x + 14, topInner.x + topInner.w - 14),
          y: clamp(vxEndY, topInner.y + 14, topInner.y + topInner.h - 20),
          radius: 8,
          label: `U=${Math.round(tri.U)} m/s`
        },
        ...(botBox
          ? [
              {
                id: "pb",
                x: clamp(px, botInner.x + padL, botInner.x + padL + pw),
                y: clamp(py, botInner.y + padT, botInner.y + padT + ph),
                radius: 8,
                label: `pb/p₀₁=${nozzle.pbRatio.toFixed(2)}`
              }
            ]
          : [])
      ];
      return state.mode === "guided"
        ? eulerHandles.filter((h) => isHandleFocused(state, h.id))
        : eulerHandles;
    }

    const nozW = topInner.w * 0.84;
    const nozX0 = topInner.x + 12;
    const exitAR = nozzle.exitAreaRatio;
    const maxScale = topInner.h * 0.36;
    const halfH = (ar: number) => clamp((ar / 3.4) * maxScale, 12, topInner.h * 0.42);

    const pbX = getNozzlePbTrackX(topInner);
    const pbY = lerp(topInner.y + topInner.h - 14, topInner.y + 14, (nozzle.pbRatio - 0.05) / 0.93);
    const exitTopY = topInner.cy - halfH(exitAR);
    const probeX = nozX0 + clamp(state.sim.probeNx, 0.05, 0.95) * nozW;

    const allHandles: DragHandle[] = [
      {
        id: "pb",
        x: pbX,
        y: clamp(pbY, topInner.y + 12, topInner.y + topInner.h - 12),
        radius: 8,
        label: `pb/p₀₁=${nozzle.pbRatio.toFixed(2)}`
      },
      {
        id: "area",
        x: nozX0 + nozW,
        y: clamp(exitTopY, topInner.y + 12, topInner.cy - 14),
        radius: 8,
        label: `Ae/A*=${exitAR.toFixed(2)}`
      },
      {
        id: "probe",
        x: clamp(probeX, nozX0 + 14, nozX0 + nozW - 14),
        y: topInner.cy,
        radius: 8,
        label: `Probe x/L=${state.sim.probeNx.toFixed(2)}`
      }
    ];
    return state.mode === "guided"
      ? allHandles.filter((h) => isHandleFocused(state, h.id))
      : allHandles;
  },
  onDrag: (handleId, ctx, sim) => {
    const outer = insetSafe(ctx.safe, 16);
    const { topBox, botBox } = splitPanels(outer, true, false);
    const mode = String(ctx.params.mode ?? "nozzle");

    if (mode === "euler") {
      if (handleId === "pb" && botBox) {
        const botInner = innerFromPanel(botBox, outer.fullW, outer.fullH);
        const padL = 44;
        const padR = 16;
        const pw = Math.max(40, botInner.w - padL - padR);
        const frac = clamp((ctx.x - (botInner.x + padL)) / pw, 0, 1);
        sim.pbOverride = clamp(1.0 - frac * 0.95, 0.05, 0.98);
        return;
      }
      if (handleId === "bladeU") {
        const topInner = innerFromPanel(topBox, outer.fullW, outer.fullH);
        const { kpis } = getThermoState(sim, ctx.params);
        const tri = kpis.inletTriangle;
        const cx = topInner.x + topInner.w * 0.28;
        const maxTriH = Math.max(36, topInner.h - 46);
        const scale = Math.min(maxTriH * 0.85, topInner.w * 0.28, 92) / Math.max(250, tri.Vx, Math.abs(tri.Vtheta), tri.U);
        const ox = cx - tri.Vtheta * scale * 0.35;
        const vxEndX = ox + tri.Vtheta * scale;
        const uPx = vxEndX - ctx.x;
        sim.bladeUOverride = clamp(Math.round(uPx / Math.max(1e-3, scale) / 5) * 5, 120, 420);
        return;
      }
    }

    const topInner = innerFromPanel(topBox, outer.fullW, outer.fullH);
    const nozW = topInner.w * 0.84;
    const nozX0 = topInner.x + 12;

    if (handleId === "pb") {
      const t = clamp((topInner.y + topInner.h - 14 - ctx.y) / Math.max(20, topInner.h - 28), 0, 1);
      sim.pbOverride = clamp(0.05 + t * 0.93, 0.05, 0.98);
      return;
    }
    if (handleId === "area") {
      const maxScale = topInner.h * 0.36;
      const dy = Math.max(12, topInner.cy - ctx.y);
      const ar = (dy / maxScale) * 3.4;
      sim.areaOverride = clamp(ar, 1.3, 3.2);
      return;
    }
    if (handleId === "probe") {
      sim.probeNx = clamp((ctx.x - nozX0) / nozW, 0.05, 0.95);
    }
  },
  draw: (ctx, safe, state) => {
    const outer = insetSafe(safe, 16);
    const { nozzle, kpis } = getThermoState(state.sim, state.params);
    const reg = regimeLabel(nozzle.regime);
    const mode = String(state.params.mode ?? "nozzle");
    const t01K = clamp(Number(state.params.t01K ?? 900), 450, 1400);

    const showAxial = hasLayer(state, "axial");
    const showMollier = hasLayer(state, "mollier");
    const showPlateau = hasLayer(state, "plateau") && (mode === "euler" || !showAxial);
    const showBottom = mode === "euler" ? showPlateau : showPlateau || showAxial;
    const isTripleStacked = mode === "nozzle" && showAxial && showMollier && outer.w < 520;
    const { topBox, botBox } = splitPanels(outer, showBottom, isTripleStacked);

    if (mode === "euler") {
      // ======================================================================
      // MODE B: VKI-LS59 Euler Velocity Triangles + 6 KPIs + Choked Plateau
      // ======================================================================
      const topInner = drawPanelFrame(
        ctx,
        topBox.x,
        topBox.y,
        topBox.w,
        topBox.h,
        "VKI-LS59 Euler Velocity Triangles (V = W + U)",
        `Q=${kpis.Q.toFixed(3)} kg/s · Power=${kpis.power.toFixed(1)} kW · η_is=${(kpis.eth_is * 100).toFixed(1)}%`,
        PALETTE.purple
      );

      ctx.save();
      ctx.beginPath();
      ctx.rect(topInner.x, topInner.y, topInner.w, topInner.h);
      ctx.clip();

      const topBounds = {
        x: topInner.x + 2,
        y: topInner.y + 2,
        w: Math.max(40, topInner.w - 4),
        h: Math.max(30, topInner.h - 4)
      };

      const maxTriH = Math.max(36, topInner.h - 46);
      const compactTri = topInner.w < 440;
      const drawTriangle = (
        cx: number,
        topY: number,
        title: string,
        tri: VkiLs59Kpis["inletTriangle"],
        accent: string,
        showAxesGuide: boolean
      ) => {
        const scale = Math.min(maxTriH * 0.85, topInner.w * 0.28, 92) / Math.max(250, tri.Vx, Math.abs(tri.Vtheta), tri.U);
        const ax = topY + 20;
        const ox = cx - tri.Vtheta * scale * 0.35;
        const oy = ax;

        const vxEndX = ox + tri.Vtheta * scale;
        const vxEndY = oy + tri.Vx * scale;
        const wEndX = vxEndX - tri.U * scale;
        const wEndY = vxEndY;

        if (showAxesGuide) {
          // Axial Vx (down) and Blade motion U (right) orientation guide
          const gx = topInner.x + 12;
          const gy = oy;
          const gLen = clamp(tri.Vx * scale * 0.65, 22, 46);
          ctx.save();
          ctx.strokeStyle = PALETTE.mute;
          ctx.setLineDash([3, 2]);
          drawArrow(ctx, gx, gy, gx, gy + gLen, { color: PALETTE.mute, lineWidth: 1.4, headLen: 5 });
          drawArrow(ctx, gx, gy, gx + gLen * 0.85, gy, { color: PALETTE.mute, lineWidth: 1.4, headLen: 5 });
          ctx.restore();
          ctx.font = "600 8.5px ui-monospace, monospace";
          ctx.fillStyle = PALETTE.sub;
          ctx.textAlign = "left";
          ctx.fillText("Vx↓", gx + 3, gy + gLen - 2);
          ctx.fillText("U→", gx + gLen * 0.85 + 2, gy + 3);
        }

        drawPillLabel(ctx, title, cx, topY + 8, {
          color: accent,
          border: `${accent}55`,
          font: compactTri ? "600 9px ui-monospace, monospace" : "600 10px ui-monospace, monospace",
          padX: compactTri ? 5 : 7,
          padY: 2,
          bounds: topBounds
        });
        drawArrow(ctx, ox, oy, vxEndX, vxEndY, { color: PALETTE.blue, lineWidth: 2.3 });
        drawArrow(ctx, ox, oy, wEndX, wEndY, { color: PALETTE.orange, lineWidth: 2.1 });
        drawArrow(ctx, wEndX, wEndY, vxEndX, vxEndY, { color: PALETTE.green, lineWidth: 2.1 });

        const lblOpts = {
          font: compactTri ? "600 8.8px ui-monospace, monospace" : "600 9.5px ui-monospace, monospace",
          padX: compactTri ? 4 : 6,
          padY: 2,
          bounds: topBounds
        };
        drawPillLabel(ctx, `V=${Math.round(tri.V)}`, 0.5 * (ox + vxEndX) + (compactTri ? 12 : 18), 0.5 * (oy + vxEndY) - 6, {
          color: PALETTE.blue,
          border: PALETTE.line,
          ...lblOpts
        });
        drawPillLabel(ctx, `W=${Math.round(tri.W)}`, 0.5 * (ox + wEndX) - (compactTri ? 14 : 22), 0.5 * (oy + wEndY) + 6, {
          color: PALETTE.orange,
          border: PALETTE.line,
          ...lblOpts
        });
        drawPillLabel(ctx, `U=${Math.round(tri.U)}`, 0.5 * (wEndX + vxEndX), vxEndY + 13, {
          color: PALETTE.green,
          border: PALETTE.line,
          ...lblOpts
        });
      };

      drawTriangle(
        topInner.x + topInner.w * 0.28,
        topInner.y + 4,
        compactTri ? `Stator α₁=${kpis.inletTriangle.alphaDeg.toFixed(0)}°` : `Stator Exit (α₁=${kpis.inletTriangle.alphaDeg.toFixed(0)}°)`,
        kpis.inletTriangle,
        PALETTE.blue,
        true
      );
      drawTriangle(
        topInner.x + topInner.w * 0.74,
        topInner.y + 4,
        compactTri ? `Rotor α₂=${kpis.angle_out.toFixed(1)}°` : `Rotor Exit (α₂=${kpis.angle_out.toFixed(1)}°)`,
        kpis.outletTriangle,
        PALETTE.purple,
        false
      );

      if (topInner.w < 500) {
        drawPillLabel(
          ctx,
          `Q=${kpis.Q.toFixed(2)}kg/s · P=${kpis.power.toFixed(0)}kW · Pr=${kpis.Pr.toFixed(2)}`,
          topInner.cx,
          topInner.y + topInner.h - 24,
          { color: PALETTE.ink, border: PALETTE.line, font: "600 9px ui-monospace, monospace", padY: 2, bounds: topBounds }
        );
        drawPillLabel(
          ctx,
          `Tr=${kpis.Tr.toFixed(2)} · η_is=${(kpis.eth_is * 100).toFixed(1)}% · α₂=${kpis.angle_out.toFixed(1)}°`,
          topInner.cx,
          topInner.y + topInner.h - 8,
          { color: PALETTE.ink, border: PALETTE.line, font: "600 9px ui-monospace, monospace", padY: 2, bounds: topBounds }
        );
      } else {
        const kpiStrip = `KPIs: Q=${kpis.Q.toFixed(2)}kg/s · Power=${kpis.power.toFixed(0)}kW · Pr=${kpis.Pr.toFixed(2)} · Tr=${kpis.Tr.toFixed(2)} · η_is=${(kpis.eth_is * 100).toFixed(1)}% · α₂=${kpis.angle_out.toFixed(1)}°`;
        drawPillLabel(ctx, kpiStrip, topInner.cx, topInner.y + topInner.h - 10, {
          color: PALETTE.ink,
          border: PALETTE.line,
          bounds: topBounds
        });
      }

      ctx.restore();

      if (botBox) {
        drawChokedPlateauPanel(ctx, botBox, nozzle, kpis, t01K, reg.color, true);
      }

      const handles = lab15TurbomachineryChoking.getHandles!(safe, state);
      for (const h of handles) {
        drawDragHandle(ctx, h, {
          hovered: state.hoveredHandle === h.id,
          active: state.activeHandle === h.id,
          accent: h.id === "bladeU" ? PALETTE.green : reg.color,
          bounds: h.id === "bladeU" ? topInner : botBox ? innerFromPanel(botBox, outer.fullW, outer.fullH) : topInner
        });
      }
      return;
    }

    // ========================================================================
    // MODE A: QUASI-1D CONVERGING-DIVERGING NOZZLE + PROGRESSIVE BOTTOM PANELS
    // ========================================================================
    const topInner = drawPanelFrame(
      ctx,
      topBox.x,
      topBox.y,
      topBox.w,
      topBox.h,
      "Quasi-1D Converging-Diverging Nozzle",
      `${reg.text} · pb/p₀₁=${nozzle.pbRatio.toFixed(2)}`,
      reg.color
    );

    const handles = lab15TurbomachineryChoking.getHandles!(safe, state);
    const nozW = topInner.w * 0.84;
    const nozX0 = topInner.x + 12;
    const exitAR = nozzle.exitAreaRatio;
    const maxScale = topInner.h * 0.36;
    const halfH = (ar: number) => clamp((ar / 3.4) * maxScale, 12, topInner.h * 0.42);

    ctx.save();
    ctx.beginPath();
    ctx.rect(topInner.x, topInner.y, topInner.w, topInner.h);
    ctx.clip();

    // Fill nozzle interior with local Mach gradient
    const nSeg = nozzle.nx.length - 1;
    for (let i = 0; i < nSeg; i++) {
      const x0 = nozX0 + nozzle.nx[i] * nozW;
      const x1 = nozX0 + nozzle.nx[i + 1] * nozW;
      const h0 = halfH(nozzle.areaRatio[i]);
      const h1 = halfH(nozzle.areaRatio[i + 1]);
      const mAvg = 0.5 * (nozzle.mach[i] + nozzle.mach[i + 1]);
      const supFrac = clamp((mAvg - 1.0) / 1.4, 0, 1);
      const subFrac = clamp(mAvg, 0, 1);
      ctx.fillStyle =
        mAvg >= 1.0
          ? `rgba(235, 104, 52, ${(0.12 + 0.34 * supFrac).toFixed(2)})`
          : `rgba(42, 120, 214, ${(0.08 + 0.18 * subFrac).toFixed(2)})`;
      ctx.beginPath();
      ctx.moveTo(x0, topInner.cy - h0);
      ctx.lineTo(x1, topInner.cy - h1);
      ctx.lineTo(x1, topInner.cy + h1);
      ctx.lineTo(x0, topInner.cy + h0);
      ctx.closePath();
      ctx.fill();
    }

    // Animated streamlines inside nozzle
    for (let s = 0; s < 5; s++) {
      const frac = (s - 2) / 2.6;
      ctx.beginPath();
      for (let i = 0; i <= 40; i++) {
        const nx = i / 40;
        const hh = halfH(nozzleAreaRatio(nx, exitAR));
        const px = nozX0 + nx * nozW;
        const py = topInner.cy + frac * (hh - 5);
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }
      ctx.strokeStyle = "rgba(15, 23, 42, 0.14)";
      ctx.lineWidth = 1.1;
      ctx.stroke();

      const tNx = (state.sim.flowPhase * 0.45 + s * 0.19) % 1;
      const th = halfH(nozzleAreaRatio(tNx, exitAR));
      ctx.fillStyle = PALETTE.blue;
      ctx.beginPath();
      ctx.arc(nozX0 + tNx * nozW, topInner.cy + frac * (th - 5), 2.1, 0, Math.PI * 2);
      ctx.fill();
    }

    // Solid upper & lower nozzle walls
    const drawWall = (sign: -1 | 1) => {
      ctx.beginPath();
      ctx.moveTo(nozX0, sign < 0 ? topInner.y : topInner.y + topInner.h);
      for (let i = 0; i <= 50; i++) {
        const nx = i / 50;
        const hh = halfH(nozzleAreaRatio(nx, exitAR));
        ctx.lineTo(nozX0 + nx * nozW, topInner.cy + sign * hh);
      }
      ctx.lineTo(nozX0 + nozW, sign < 0 ? topInner.y : topInner.y + topInner.h);
      ctx.closePath();
      ctx.fillStyle = "#e2e8f0";
      ctx.fill();
      ctx.strokeStyle = PALETTE.ink;
      ctx.lineWidth = 2;
      ctx.stroke();
    };
    drawWall(-1);
    drawWall(1);

    // Throat dashed line at nx = 0.40
    const throatX = nozX0 + 0.4 * nozW;
    const throatH = halfH(1.0);
    ctx.strokeStyle = PALETTE.sub;
    ctx.setLineDash([4, 3]);
    ctx.lineWidth = 1.2;
    ctx.beginPath();
    ctx.moveTo(throatX, topInner.cy - throatH);
    ctx.lineTo(throatX, topInner.cy + throatH);
    ctx.stroke();
    ctx.setLineDash([]);
    drawPillLabel(ctx, nozzle.choked ? "Throat Ma=1" : "Throat", throatX, topInner.y + 12, {
      color: nozzle.choked ? PALETTE.orange : PALETTE.blue,
      border: PALETTE.line,
      bounds: { x: topInner.x + 2, y: topInner.y + 2, w: topInner.w - 4, h: topInner.h - 4 }
    });

    // Normal shock wave inside diverger OR exit oblique waves
    if (nozzle.regime === "normal-shock" && nozzle.xShock !== null) {
      const sx = nozX0 + nozzle.xShock * nozW;
      const shH = halfH(nozzleAreaRatio(nozzle.xShock, exitAR));
      ctx.save();
      ctx.strokeStyle = PALETTE.orange;
      ctx.lineWidth = 3.2;
      ctx.beginPath();
      ctx.moveTo(sx, topInner.cy - shH + 1);
      ctx.lineTo(sx, topInner.cy + shH - 1);
      ctx.stroke();
      ctx.strokeStyle = "rgba(235, 104, 52, 0.25)";
      ctx.lineWidth = 10;
      ctx.stroke();
      ctx.restore();

      const shockLo = nozX0 + Math.min(135, nozW * 0.45);
      const shockHi = Math.max(shockLo, nozX0 + nozW - Math.min(115, nozW * 0.35));
      drawPillLabel(
        ctx,
        `Shock x/L=${nozzle.xShock.toFixed(2)} · Ma₁=${nozzle.shockMach1?.toFixed(2)} → ${nozzle.shockMach2?.toFixed(2)}`,
        clamp(sx, shockLo, shockHi),
        topInner.y + topInner.h - 14,
        {
          color: PALETTE.orange,
          border: PALETTE.orange,
          bounds: { x: topInner.x + 4, w: Math.max(80, topInner.w - 8) }
        }
      );
    } else if (nozzle.regime === "over-expanded" || nozzle.regime === "under-expanded") {
      const exX = nozX0 + nozW;
      const exH = halfH(exitAR);
      ctx.save();
      ctx.strokeStyle = nozzle.regime === "over-expanded" ? PALETTE.amber : PALETTE.purple;
      ctx.lineWidth = 1.6;
      ctx.setLineDash([4, 3]);
      ctx.beginPath();
      ctx.moveTo(exX, topInner.cy - exH);
      ctx.lineTo(exX + 36, topInner.cy + (nozzle.regime === "over-expanded" ? 12 : -18));
      ctx.moveTo(exX, topInner.cy + exH);
      ctx.lineTo(exX + 36, topInner.cy + (nozzle.regime === "over-expanded" ? -12 : 18));
      ctx.stroke();
      ctx.restore();
    }

    // Back-pressure vertical track on right
    const pbX = getNozzlePbTrackX(topInner);
    ctx.strokeStyle = PALETTE.line;
    ctx.lineWidth = 3;
    ctx.beginPath();
    ctx.moveTo(pbX, topInner.y + 14);
    ctx.lineTo(pbX, topInner.y + topInner.h - 14);
    ctx.stroke();
    ctx.font = "600 8.5px ui-monospace, monospace";
    ctx.fillStyle = PALETTE.mute;
    ctx.textAlign = "center";
    ctx.fillText("pb", pbX, topInner.y + 9);

    // Probe vertical dashed line + readout
    const pIdx = clamp(Math.round(state.sim.probeNx * (nozzle.nx.length - 1)), 0, nozzle.nx.length - 1);
    const probeX = nozX0 + state.sim.probeNx * nozW;
    drawDashedLeader(ctx, probeX, topInner.cy - 22, probeX, topInner.cy + 22, PALETTE.purple);
    drawPillLabel(
      ctx,
      `Ma=${nozzle.mach[pIdx].toFixed(2)} · p/p₀₁=${nozzle.pOverP01[pIdx].toFixed(2)}`,
      nozX0 + 8,
      topInner.w < 460 ? topInner.y + topInner.h - 34 : topInner.y + topInner.h - 14,
      {
        align: "left",
        color: PALETTE.purple,
        border: `${PALETTE.purple}55`,
        bounds: { x: topInner.x + 2, y: topInner.y + 2, w: topInner.w - 4, h: topInner.h - 4 }
      }
    );

    ctx.restore();

    // ========================================================================
    // BOTTOM PANEL(S): Step 1 Plateau OR Step 2 Axial OR Step 3/Sandbox Split
    // ========================================================================
    if (botBox && showPlateau) {
      drawChokedPlateauPanel(ctx, botBox, nozzle, kpis, t01K, reg.color, false);
    } else if (botBox && showAxial) {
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
      const botPanels = computeResponsiveTwoPanels(botSafe, true, showMollier, {
        pad: 0,
        gap: botBox.w < 460 ? 8 : 12,
        leftFrac: 0.5,
        topFrac: 0.52,
        minSideBySideW: 520
      });
      const leftBox = botPanels.left;
      const leftInner = drawPanelFrame(
        ctx,
        leftBox.x,
        leftBox.y,
        leftBox.w,
        leftBox.h,
        "Axial Mach & Pressure p/p₀₁",
        `Exit Ma=${nozzle.exitMach.toFixed(2)}`,
        PALETTE.blue
      );

      ctx.save();
      ctx.beginPath();
      ctx.rect(leftInner.x, leftInner.y, leftInner.w, leftInner.h);
      ctx.clip();

      const lpL = 30;
      const lpR = 28;
      const lpT = 22;
      const lpB = 18;
      const lpw = Math.max(40, leftInner.w - lpL - lpR);
      const lph = Math.max(24, leftInner.h - lpT - lpB);
      const lxOf = (nx: number) => leftInner.x + lpL + nx * lpw;
      const lyOfM = (m: number) => leftInner.y + lpT + (1 - clamp(m, 0, 2.8) / 2.8) * lph;
      const lyOfP = (p: number) => leftInner.y + lpT + (1 - clamp(p, 0, 1)) * lph;

      const ySonic = lyOfM(1.0);
      ctx.strokeStyle = PALETTE.line;
      ctx.setLineDash([3, 3]);
      ctx.beginPath();
      ctx.moveTo(leftInner.x + lpL, ySonic);
      ctx.lineTo(leftInner.x + lpL + lpw, ySonic);
      ctx.stroke();
      ctx.setLineDash([]);

      ctx.beginPath();
      for (let i = 0; i < nozzle.nx.length; i++) {
        const px = lxOf(nozzle.nx[i]);
        const py = lyOfP(nozzle.pOverP01[i]);
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }
      ctx.strokeStyle = PALETTE.green;
      ctx.lineWidth = 2;
      ctx.stroke();

      ctx.beginPath();
      for (let i = 0; i < nozzle.nx.length; i++) {
        const px = lxOf(nozzle.nx[i]);
        const py = lyOfM(nozzle.mach[i]);
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }
      ctx.strokeStyle = PALETTE.orange;
      ctx.lineWidth = 2.3;
      ctx.stroke();

      // Y-axis ticks (left = Ma 0..2.8, right = p/p01 0..1.0) & X-axis ticks
      ctx.font = "500 9px ui-monospace, monospace";
      ctx.fillStyle = PALETTE.orange;
      ctx.textAlign = "right";
      for (const mv of [0, 1, 2, 2.8]) {
        ctx.fillText(mv === 2.8 ? "2.8" : mv.toFixed(0), leftInner.x + lpL - 4, lyOfM(mv) + 3);
      }
      ctx.fillStyle = PALETTE.green;
      ctx.textAlign = "left";
      for (const pv of [0.0, 0.5, 1.0]) {
        ctx.fillText(pv.toFixed(1), leftInner.x + lpL + lpw + 4, lyOfP(pv) + 3);
      }
      ctx.fillStyle = PALETTE.sub;
      ctx.textAlign = "center";
      for (const xt of [0, 0.4, 1.0]) {
        ctx.fillText(xt === 0.4 ? "A*" : xt.toFixed(1), lxOf(xt), leftInner.y + leftInner.h - 4);
      }

      const leftBounds = {
        x: leftInner.x + 2,
        y: leftInner.y + 2,
        w: Math.max(40, leftInner.w - 4),
        h: Math.max(20, leftInner.h - 4)
      };
      drawPillLabel(ctx, "Ma(x) [0..2.8]", leftInner.x + lpL, leftInner.y + 10, {
        align: "left",
        color: PALETTE.orange,
        border: `${PALETTE.orange}55`,
        font: "600 9px ui-monospace, monospace",
        padX: 5,
        padY: 2,
        bounds: leftBounds
      });
      drawPillLabel(ctx, "p/p₀₁ [0..1]", leftInner.x + lpL + lpw, leftInner.y + 10, {
        align: "right",
        color: PALETTE.green,
        border: `${PALETTE.green}55`,
        font: "600 9px ui-monospace, monospace",
        padX: 5,
        padY: 2,
        bounds: leftBounds
      });
      ctx.restore();

      if (showMollier) {
        const rightBox = botPanels.right;
        const rightInner = drawPanelFrame(
          ctx,
          rightBox.x,
          rightBox.y,
          rightBox.w,
          rightBox.h,
          "Mollier (h, s) Diagram",
          `Δs = ${nozzle.deltaS.toFixed(1)} J/(kg·K)`,
          PALETTE.orange
        );

        ctx.save();
        ctx.beginPath();
        ctx.rect(rightInner.x, rightInner.y, rightInner.w, rightInner.h);
        ctx.clip();

        const rpL = 44;
        const rpR = 14;
        const rpT = 22;
        const rpB = 18;
        const rpw = Math.max(40, rightInner.w - rpL - rpR);
        const rph = Math.max(24, rightInner.h - rpT - rpB);

        const sMax = 260;
        const hMin = 150_000;
        const hMax = 1_500_000;
        const rxOfS = (s: number) => rightInner.x + rpL + (clamp(s, -5, sMax) / sMax) * rpw;
        const ryOfH = (h: number) =>
          rightInner.y + rpT + (1 - (clamp(h, hMin, hMax) - hMin) / (hMax - hMin)) * rph;

        const yH0 = ryOfH(nozzle.h0Jkg);
        ctx.strokeStyle = PALETTE.slate;
        ctx.setLineDash([4, 3]);
        ctx.lineWidth = 1.2;
        ctx.beginPath();
        ctx.moveTo(rightInner.x + rpL, yH0);
        ctx.lineTo(rightInner.x + rpL + rpw, yH0);
        ctx.stroke();
        ctx.setLineDash([]);

        ctx.beginPath();
        for (let i = 0; i < nozzle.nx.length; i++) {
          const px = rxOfS(nozzle.sJkgK[i]);
          const py = ryOfH(nozzle.hJkg[i]);
          if (i === 0) ctx.moveTo(px, py);
          else ctx.lineTo(px, py);
        }
        ctx.strokeStyle = PALETTE.purple;
        ctx.lineWidth = 2.4;
        ctx.stroke();

        ctx.beginPath();
        ctx.arc(rxOfS(nozzle.sJkgK[pIdx]), ryOfH(nozzle.hJkg[pIdx]), 4.5, 0, Math.PI * 2);
        ctx.fillStyle = PALETTE.purple;
        ctx.fill();
        ctx.strokeStyle = PALETTE.white;
        ctx.lineWidth = 1.5;
        ctx.stroke();

        // Y-axis ticks for static enthalpy h (kJ/kg)
        ctx.font = "500 8.5px ui-monospace, monospace";
        ctx.fillStyle = PALETTE.sub;
        ctx.textAlign = "right";
        for (const hVal of rph >= 44 ? [200_000, 800_000, 1_400_000] : [200_000, 1_400_000]) {
          ctx.fillText(`${Math.round(hVal / 1000)}`, rightInner.x + rpL - 5, ryOfH(hVal) + 3);
        }
        ctx.fillStyle = PALETTE.purple;
        ctx.textAlign = "left";
        ctx.fillText("h (kJ/kg)", rightInner.x + 4, rightInner.y + 10);

        const rightBounds = {
          x: rightInner.x + 2,
          y: rightInner.y + 2,
          w: Math.max(40, rightInner.w - 4),
          h: Math.max(20, rightInner.h - 4)
        };
        drawPillLabel(ctx, `h₀ = ${(nozzle.h0Jkg / 1000).toFixed(0)} kJ/kg`, rightInner.x + rpL + rpw, rightInner.y + 10, {
          align: "right",
          color: PALETTE.slate,
          border: PALETTE.line,
          font: "600 9px ui-monospace, monospace",
          padX: 5,
          padY: 2,
          bounds: rightBounds
        });

        ctx.font = "500 9.5px ui-monospace, monospace";
        ctx.fillStyle = PALETTE.sub;
        ctx.textAlign = "center";
        ctx.fillText("s = 0", rxOfS(0), rightInner.y + rightInner.h - 4);
        ctx.textAlign = "right";
        ctx.fillText(`${Math.round(sMax)} J/kgK`, rightInner.x + rpL + rpw, rightInner.y + rightInner.h - 4);
        ctx.restore();
      }
    }

    for (const h of handles) {
      const accent =
        h.id === "pb" ? reg.color : h.id === "area" ? PALETTE.blue : PALETTE.purple;
      const flipBelow =
        h.id === "pb"
          ? h.y < topInner.cy
          : h.y < topInner.y + 34;
      drawDragHandle(ctx, h, {
        hovered: state.hoveredHandle === h.id,
        active: state.activeHandle === h.id,
        accent,
        labelOffsetY: flipBelow ? 22 : -22,
        bounds: topInner
      });
    }
  },
  Inspector: Lab15Inspector
};
