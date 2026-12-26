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
      id: "intro-1-jet-flow",
      kicker: "Turbomachinery Physics",
      title: "How Nozzles Squeeze Flow and Why Shocks Waste Fuel",
      body: "Pinching the tip of a garden hose speeds up water, and a jet engine or rocket nozzle uses that same squeeze on hot, compressible gas. Inside this duct, pressurized gas starts in a high-pressure chamber defined by its **stagnation pressure** $p_{01}$ and **total temperature** $T_{01}$, which are the pressure and temperature the gas would reach if slowed gently to rest with zero loss. From that chamber, gas accelerates through a narrow waist called the **throat** $A^*$ and then enters a widening cone ending at the **exit** $A_e$.\n\nOn screen right now is a clean lengthwise cut through this converging-diverging nozzle, with blue shading marking **subsonic** gas moving slower than the local speed of sound. Engineers designing propulsion ducts must answer two urgent physical questions: what maximum **mass flow rate** $\\dot{m}$ (in kilograms per second) can pass through a fixed throat, and how sudden shock waves waste usable pressure before the gas reaches spinning turbine blades. Next, we lower the outside exhaust pressure to see how fast the throat can pull gas through.",
      callout: "Gas accelerates toward the dashed narrow throat A* and then enters the widening exit cone Ae; blue shading indicates subsonic speed.",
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
      body: "Slide 1 showed slow subsonic gas flowing gently through the nozzle when outside pressure sits close to the reservoir. To pull more gas through the duct, we reduce the **back-pressure ratio** $p_b / p_{01}$, which compares outside exhaust pressure $p_b$ to upstream stagnation pressure $p_{01}$. On screen now, the bottom chart plots mass flow $\\dot{m}$ (in `kg/s`) against $p_b / p_{01}$. Read the **reversed horizontal axis** carefully: $p_b / p_{01}$ drops from `1.0` on the left down to `0.05` on the right so stronger downstream suction moves rightward.\n\nAt first, lowering $p_b / p_{01}$ pulls more gas through the throat and raises its **Mach number** $Ma$, the ratio of flow speed to local sound speed. Surprisingly, the climb stops dead at the critical pressure $p_{b1}$ (vertical orange dashed line), where the throat hits $Ma = 1$. Because pressure signals travel only at the speed of sound, downstream suction can no longer swim upstream against sonic gas. This real physical barrier locks mass flow permanently onto the flat orange **choked plateau** $\\dot{m}_{\\max}$, and next we inspect what happens inside the widening cone once choking begins.",
      callout: "Watch the reversed axis (1.0 down to 0.05 rightward): past critical pressure pb1, extra suction adds zero mass flow.",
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
      body: "Slide 2 showed that once the throat hits $Ma = 1$, mass flow locks flat no matter how low outside pressure drops. Inside the widening cone downstream of a sonic throat, compressible gas flips everyday intuition upside down: density falls faster than area expands, so **supersonic** gas ($Ma > 1$, orange shading) accelerates even faster as the duct widens. If outside pressure $p_b$ is still too high for smooth supersonic exhaust, nature inserts a **standing normal shock** inside the cone. That real physical compression wall abruptly slams supersonic flow back to subsonic speed so the exit pressure rises smoothly to match $p_b$.\n\nOn the new bottom chart, read two curves from inlet to exit: orange $Ma(x)$ (left axis, `0` to `2.8`) plunges across $Ma = 1$ right at the glowing shock bar, while green $p / p_{01}$ (right axis, `0` to `1.0`) jumps sharply upward. Across back-pressures, the nozzle transitions through five physical regimes: **Subsonic Venturi**, **In-Nozzle Normal Shock**, external **Over-Expanded** oblique shocks, shock-free **Design Isentropic** ($p_e = p_b$), and flaring **Under-Expanded** fans. Next, we measure the exact energy cost of that shock.",
      callout: "Orange Ma(x) drops abruptly from supersonic Ma1 to subsonic Ma2 at the glowing shock bar while green pressure jumps up.",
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
      body: "Slide 3 revealed a sharp pressure jump across a standing normal shock, which raises a subtle puzzle: if the nozzle walls are insulated (**adiabatic**, meaning zero heat enters or leaves), why do shocks hurt jet-engine fuel efficiency? In an insulated duct, total thermal energy per kilogram, called **total enthalpy** $h_0 = c_p T_0$ (with air specific heat $c_p \\approx 1005\\text{ J/(kg}\\cdot\\text{K)}$), stays completely conserved. What a real shock destroys is usable **stagnation pressure** ($p_{02} < p_{01}$), permanently degrading ordered energy into disorderly heat.\n\nWe track that irreversible waste using **specific entropy** $s$ (in `J/(kg·K)`), linked to the gas constant $R \\approx 287\\text{ J/(kg}\\cdot\\text{K)}$. On the new bottom-right **Mollier diagram**, static **enthalpy** $h = c_p T$ (thermal energy still unconverted into speed) plots vertically against entropy $s$ horizontally, while the purple dot tracks the axial **Probe** $x/L$. Ideal **isentropic** (reversible, zero-loss) expansion drops straight down ($\\Delta s = 0$), whereas a normal shock kicks rightward by $\\Delta s = -R\\ln(p_{02}/p_{01}) > 0$. Next, we connect this nozzle to spinning turbine blades.",
      callout: "Follow the purple dot along Probe x/L: straight downward motion is ideal reversible expansion, while rightward drift is shock loss.",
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
      body: "Slides 1 through 4 analyzed a stationary nozzle duct, which acts like the **stator** row of fixed guide vanes inside a jet turbine. Next, hot high-speed gas leaves those stator vanes (station `1`, angle $\\alpha_1$) and strikes a spinning wheel of **rotor** blades moving sideways at wheel speed $U$, before exiting at station `2` (angle $\\alpha_2$). To understand how the gas strikes moving metal, picture rain falling straight down past a moving train window: from inside the train, the raindrops appear slanted backward.\n\nEngineers capture this frame change with the **Euler velocity triangle** $\\mathbf{V} = \\mathbf{W} + \\mathbf{U}$ drawn in the top panel. Blue $\\mathbf{V}$ is the **absolute velocity** seen from the stationary engine casing, green $\\mathbf{U}$ is the sideways rotor speed, and orange $\\mathbf{W} = \\mathbf{V} - \\mathbf{U}$ is the **relative velocity** seen riding on a blade. Notice the dashed reference guide on the left: downward **axial velocity** $V_x$ carries mass straight through the stage, while sideways **tangential swirl** $V_\\theta$ pushes the wheel around. Next, we convert that swirl change into shaft power.",
      callout: "Riding on the spinning rotor transforms absolute gas velocity V into blade-relative velocity W via the triangle V = W + U.",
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
      body: "Slide 5 showed how stationary guide vanes and spinning rotor blades turn gas velocity from inlet swirl $V_{\\theta 1}$ to exit swirl $V_{\\theta 2}$. By **Euler's turbomachinery equation**, torque on the shaft comes directly from changing tangential momentum across the rotor, giving shaft power $\\text{Power} = \\dot{m}\\,U\\,(V_{\\theta 1} - V_{\\theta 2})$. To judge how cleanly the stage converts thermal drop into mechanical work, engineers compute **isentropic efficiency** $\\eta_{\\text{is}}$, the ratio of real total-enthalpy drop $(h_{01} - h_{02})$ to the ideal zero-entropy-loss drop $(h_{01} - h_{02,\\text{is}})$ across the same pressure ratio.\n\nOn screen now, the velocity triangles sit above the choked mass-flow plateau for the classic **VKI-LS59** turbine cascade benchmark. Because small angle errors near a blade trailing edge can badly distort torque or mass balance, engineers audit all **6 VKI-LS59 KPIs** together: mass flow $Q$, shaft `Power`, pressure ratio $Pr = p_{01}/p_e$, temperature ratio $Tr = T_{01}/T_e$, efficiency $\\eta_{\\text{is}}$, and exit angle $\\alpha_2$. Next, you take the controls to trigger sonic choking yourself.",
      callout: "Shifting blade speed U or back-pressure reshapes the velocity triangles and moves all six VKI-LS59 performance metrics together.",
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
        "Now let us test the sonic choking ceiling from Slide 2 directly on the live nozzle. Right now, exhaust pressure sits nearly equal to reservoir stagnation pressure $p_{01}$, so air (with heat-capacity ratio $\\gamma = 1.4$) drifts gently through the duct in the blue **Subsonic Venturi** regime. On the bottom chart, the operating dot starts on the steep left ramp of the reversed $p_b / p_{01}$ axis.\n\nUse the **Back-Pressure Handle** on the right edge of the nozzle (or the slider) to increase downstream suction until the throat hits $Ma = 1$ and the dot travels firmly onto the shaded orange **choked plateau** $\\dot{m}_{\\max}$. Watch how mass flow climbs rapidly at first, then freezes completely even as you pull harder.",
      tryPrompt:
        "Increase downstream suction with the Back-Pressure handle or slider until the throat chokes at Mach 1 and the operating dot sits firmly on the flat orange plateau.",
      presetPatch: { mode: "nozzle", pbRatio: 0.97, exitAreaRatio: 2.2, t01K: 900, bladeSpeedU: 260 },
      visibleControls: ["pbRatio"],
      visibleLayers: ["nozzle", "plateau"],
      focusHandles: ["pb"],
      hudIndices: [0, 1, 2],
      usesClock: false,
      autoPlay: false,
      camera: { scale: 1.0, nx: 0.50, ny: 0.50 },
      goal: {
        prompt: "Drive the nozzle well past its sonic throat knee so mass flow locks firmly onto the flat orange choked plateau.",
        hint: "Pull the Back-Pressure handle downward (lowering back-pressure ratio) so the operating dot moves rightward past the vertical dashed critical pressure line and well into the shaded choked zone.",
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
        "You just hit the acoustic speed limit of compressible gas dynamics. Downstream suction communicates upstream via pressure waves moving at local sound speed $a$. Once throat velocity reaches $u = a$ ($Ma = 1$), upstream pressure waves stand frozen at the throat and can never reach the reservoir, locking $\\dot{m}_{\\max}$ strictly to $p_{01}$, $T_{01}$, and throat area $A^*$.",
      takeaway:
        "Once a nozzle throat hits Mach 1, downstream pressure signals cannot travel upstream, capping mass flow at its choked ceiling.",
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
          body: "Step 1 proved that mass flow locks completely flat once back-pressure drops past the sonic knee $p_{b1}$. Yet lowering outside pressure even further still changes the flow dramatically inside the widening diverger downstream of the throat. To watch that internal motion directly, the bottom panel swaps the mass-flow plateau for two curves plotted along the duct axis $x/L$: orange **Mach number** $Ma(x)$ (left axis, `0` to `2.8`) and green **static pressure ratio** $p / p_{01}$ (right axis, `0` to `1.0`).\n\nNotice the glowing vertical shock bar where orange $Ma(x)$ plunges from supersonic to subsonic speed and green pressure jumps up. Lowering back-pressure or reshaping the **exit area ratio** $A_e / A^*$ moves that shock toward the exit lip (critical pressure $p_{b2}$), which we control next.",
          callout: "Orange Ma(x) and green p/p01 show exactly where supersonic expansion snaps through a standing normal shock inside the cone.",
          presetPatch: { mode: "nozzle", pbRatio: 0.74, exitAreaRatio: 2.2, t01K: 900, bladeSpeedU: 260 },
          visibleLayers: ["nozzle", "axial"],
          focusHandles: [],
          hudIndices: [0, 2, 1],
          autoPlay: false,
          camera: { scale: 1.0, nx: 0.50, ny: 0.50 }
        }
      ],
      body:
        "In Step 1, you choked the throat so supersonic gas (orange shading) expands into the widening cone. Right now, downstream pressure sits high enough that a standing **normal shock** forms partway down the diverger: orange $Ma(x)$ drops below `1` and green $p / p_{01}$ jumps up so the remaining subsonic duct can diffuse pressure up to match $p_e = p_b$.\n\nRemember that the shock moves automatically to whatever duct cross-section balances exit pressure. Adjust downstream back-pressure or the exit cone width until you push the standing shock nearly to the nozzle exit rim (or expel it out of the duct entirely), watching how the pre-shock Mach number $Ma_1$ strengthens as the shock marches into wider area.",
      tryPrompt:
        "Use the Back-Pressure handle or exit area control to push the glowing normal shock almost to the nozzle exit lip or clear it out of the duct completely.",
      presetPatch: { mode: "nozzle", pbRatio: 0.74, exitAreaRatio: 2.2, t01K: 900, bladeSpeedU: 260 },
      visibleControls: ["pbRatio", "exitAreaRatio"],
      visibleLayers: ["nozzle", "axial"],
      focusHandles: ["pb", "area"],
      hudIndices: [0, 2, 1],
      usesClock: false,
      autoPlay: false,
      camera: { scale: 1.0, nx: 0.50, ny: 0.50 },
      goal: {
        prompt: "Sweep the standing normal shock near the exit rim or clear it completely out of the diverging cone.",
        hint: "Lowering outside back-pressure reduces the pressure rise needed after the shock, letting supersonic gas expand farther down the cone before snapping through the shock.",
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
        "You just controlled the exact Rankine-Hugoniot shock balance inside a compressible duct. Lowering exhaust pressure shrinks the pressure boost that subsonic diffusion must supply after the shock. That lets supersonic expansion continue into wider cross-sections with higher pre-shock Mach number $Ma_1$, marching the shock steadily downstream until it clears the exit plane.",
      takeaway:
        "Lower exit back-pressure requires less post-shock subsonic pressure rise, marching the normal shock into wider area ratios until it exits the duct.",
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
          body: "Step 2 pushed a standing normal shock out of the nozzle cone, but why do propulsion engineers spend years eliminating shocks inside turbine passages? Even though an insulated (**adiabatic**) shock preserves total enthalpy $h_0 = c_p T_0$, violent compression across the thin shock wall is thermodynamically irreversible and destroys usable stagnation pressure ($p_{02} < p_{01}$).\n\nTo make that hidden loss visible, we now add the **Mollier diagram** on the bottom right, plotting static **enthalpy** $h = c_p T$ vertically against **specific entropy** $s$ horizontally. Ideal reversible expansion drops straight down ($\\Delta s = 0$), whereas a real normal shock kicks the purple path sharply rightward by $\\Delta s = -R\\ln(p_{02}/p_{01}) > 0$. Next, you will probe across the shock and then eliminate its entropy tax.",
          callout: "Rightward motion on the bottom-right Mollier (h, s) chart directly measures irreversible work lost to the shock.",
          presetPatch: { mode: "nozzle", pbRatio: 0.60, exitAreaRatio: 2.2, t01K: 900, bladeSpeedU: 260 },
          visibleLayers: ["nozzle", "axial", "mollier"],
          focusHandles: [],
          hudIndices: [3],
          autoPlay: false,
          camera: { scale: 1.0, nx: 0.50, ny: 0.50 }
        }
      ],
      body:
        "Right now, a strong standing normal shock sits inside the diverging cone and imposes an irreversible entropy tax $\\Delta s$ exceeding `100 J/(kg·K)`. Notice the purple path on the bottom-right **Mollier diagram**: it falls vertically during smooth supersonic expansion, then leaps horizontally rightward right at the shock front.\n\nFirst, slide the purple axial **Probe** $x/L$ across the glowing shock bar to see static enthalpy $h$ jump upward while entropy $s$ shifts right. Then adjust downstream back-pressure until the choked nozzle switches to shock-free supersonic expansion and the Mollier curve collapses into a pure vertical isentropic drop with near-zero entropy jump.",
      tryPrompt:
        "Slide the axial Probe across the shock to inspect the Mollier jump, then transition the choked nozzle into shock-free expansion so the entropy tax collapses to zero.",
      presetPatch: { mode: "nozzle", pbRatio: 0.60, exitAreaRatio: 2.2, t01K: 900, bladeSpeedU: 260 },
      visibleControls: ["pbRatio", "t01K"],
      visibleLayers: ["nozzle", "axial", "mollier"],
      focusHandles: ["pb", "probe"],
      hudIndices: [0, 2, 3],
      usesClock: false,
      autoPlay: false,
      camera: { scale: 1.0, nx: 0.50, ny: 0.50 },
      goal: {
        prompt: "Eliminate the internal shock so the choked nozzle expands vertically along the Mollier chart with negligible entropy jump.",
        hint: "Keep lowering downstream back-pressure until the glowing shock bar clears the exit lip, collapsing the rightward entropy jump into a vertical constant-entropy line.",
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
        "You just verified the Second Law of Thermodynamics directly on a supersonic duct. An insulated normal shock conserves total enthalpy $h_0$, so static temperature and enthalpy rebound upward after the shock, yet irreversible compression permanently destroys stagnation pressure $p_0$. Sweeping the shock out of the duct restores a vertical $\\Delta s = 0$ expansion that converts the maximum possible heat into exit kinetic energy.",
      microCheck: {
        question:
          "A jet-engine designer checks the Mollier $(h, s)$ trace of an insulated supersonic diffuser containing a standing normal shock. Why does the curve jump sharply rightward instead of dropping straight down?",
        options: [
          "Irreversible compression lowers stagnation pressure ($p_{02} < p_{01}$), creating a positive entropy jump $\\Delta s = -R\\ln(p_{02}/p_{01}) > 0$ even though total enthalpy $h_0$ is conserved",
          "The thin shock front absorbs external heat through the insulated nozzle walls, raising total temperature $T_0$",
          "Total enthalpy $h_0$ drops by half across the shock while stagnation pressure stays constant",
          "Static pressure becomes negative behind the shock, reversing the horizontal entropy axis"
        ],
        correctIndex: 0,
        hint: "Remember that an adiabatic shock adds zero heat (so $h_0$ is unchanged), while irreversible losses reduce $p_{02}/p_{01}$ below `1`.",
        explanation:
          "With no heat transfer or shaft work across a stationary normal shock, First-Law energy keeps $h_0 = c_p T_0$ constant. Second-Law irreversibility destroys stagnation pressure ($p_{02} < p_{01}$), making $\\Delta s = -R\\ln(p_{02}/p_{01})$ strictly positive and kicking the Mollier trace rightward."
      },
      takeaway:
        "Normal shocks preserve total enthalpy while destroying stagnation pressure, imposing an irreversible entropy tax $\\Delta s = -R\\ln(p_{02}/p_{01})$.",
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
          body: "Steps 1 through 3 studied a stationary nozzle duct, where gas accelerates but produces zero shaft work. Inside a real jet turbine, that stationary stator nozzle feeds hot, swirling gas directly into a spinning rotor wheel moving sideways at blade speed $U$. Because the blades move, engineers connect absolute gas velocity $\\mathbf{V}$ (blue), blade motion $\\mathbf{U}$ (green), and blade-relative gas velocity $\\mathbf{W}$ (orange) with the vector triangle $\\mathbf{V} = \\mathbf{W} + \\mathbf{U}$.\n\nBy **Euler's turbomachinery equation**, shaft power equals $\\dot{m}\\,U\\,(V_{\\theta 1} - V_{\\theta 2})$, tying tangential swirl turning directly to torque, pressure ratio $Pr$, temperature ratio $Tr$, isentropic efficiency $\\eta_{\\text{is}}$, and exit angle $\\alpha_2$. Next, you will drive the rotor off-design to see all six **VKI-LS59** metrics respond together.",
          callout: "Drag the green blade-speed handle U to watch relative angles W and all six VKI-LS59 turbine metrics shift simultaneously.",
          presetPatch: { mode: "euler", pbRatio: 0.50, exitAreaRatio: 2.2, t01K: 900, bladeSpeedU: 260 },
          visibleLayers: ["euler", "plateau"],
          focusHandles: [],
          hudIndices: [1, 4],
          autoPlay: false,
          camera: { scale: 1.0, nx: 0.50, ny: 0.50 }
        }
      ],
      body:
        "We are now in the **VKI-LS59** turbine stage view, showing the stator-exit (inlet, angle $\\alpha_1$) and rotor-exit (angle $\\alpha_2$) velocity triangles above the choked mass-flow plateau. Notice how changing the wheel speed $U$ tilts the orange blade-relative velocity vector $\\mathbf{W}$, changing how cleanly the flow enters the spinning blades and how much tangential swirl $V_\\theta$ is extracted.\n\nDrive this turbine stage substantially off its starting operating speed by spinning the rotor much faster or much slower using the green blade-speed handle or slider. Watch how shaft power (`kW`), pressure ratio $Pr$, temperature ratio $Tr$, isentropic efficiency $\\eta_{\\text{is}}$, and exit flow angle $\\alpha_2$ all shift together in the Inspector and header.",
      tryPrompt:
        "Drive the rotor wheel substantially faster or slower than its starting speed using the green U handle or slider, then watch the velocity triangles and all six VKI-LS59 KPIs shift.",
      presetPatch: { mode: "euler", pbRatio: 0.50, exitAreaRatio: 2.2, t01K: 900, bladeSpeedU: 260 },
      visibleControls: ["bladeSpeedU", "t01K"],
      visibleLayers: ["euler", "plateau"],
      focusHandles: ["bladeU", "pb"],
      hudIndices: [1, 2, 3, 4],
      usesClock: false,
      autoPlay: false,
      camera: { scale: 1.0, nx: 0.50, ny: 0.50 },
      goal: {
        prompt: "Push the turbine stage into an off-design operating regime by shifting rotor blade speed substantially faster or slower than its starting speed.",
        hint: "Drag the green U vector handle left or right (or slide Rotor Blade Speed well away from its mid-range starting value) until the triangles tilt noticeably and shaft power shifts.",
        check: (sim, params) => Math.abs(getEffectiveBladeSpeed(sim as TurbomachineryChokingSim, params) - 260) >= 60,
        progressText: (sim, params) => {
          const u = getEffectiveBladeSpeed(sim as TurbomachineryChokingSim, params);
          const { kpis } = getThermoState(sim as TurbomachineryChokingSim, params);
          return `Blade U = ${Math.round(u)} m/s · Shift = ${Math.round(Math.abs(u - 260))} m/s · Power = ${kpis.power.toFixed(1)} kW`;
        }
      },
      whyExplanation:
        "You just observed why turbine stages operate best near a narrow design wheel speed. Changing rotor speed $U$ alters both the direct torque lever $U$ and the relative incidence vector $\\mathbf{W} = \\mathbf{V} - \\mathbf{U}$, which reshapes exit swirl $V_{\\theta 2}$, exit angle $\\alpha_2$, and shock or incidence losses. Auditing all six integrated VKI-LS59 metrics together ensures any solver or surrogate respects global work and conservation.",
      takeaway:
        "Turbine shaft power depends on Euler swirl turning $\\dot{m} U (V_{\\theta 1} - V_{\\theta 2})$, coupling rotor speed directly to all six VKI-LS59 stage metrics.",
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
      title: "Why Mass Flow Stops Climbing Once Choked",
      question:
        "During a rocket nozzle test, engineers lower exhaust back-pressure $p_b/p_{01}$ from `0.68` down to `0.18` while holding chamber pressure $p_{01}$ and temperature $T_{01}$ fixed, yet the mass-flow gauge stays completely frozen. Why?",
      options: [
        "Air density inside the diverging cone drops instantly to zero once $p_b/p_{01}$ falls below `0.70`.",
        "Once the throat reaches $Ma = 1$, pressure waves cannot travel upstream against sonic gas, locking mass flow at $\\dot{m}_{\\max}$ set by $p_{01}$, $T_{01}$, and $A^*$.",
        "Static enthalpy $h$ turns negative inside the widening cone and cancels incoming momentum.",
        "Wall friction automatically doubles whenever exhaust pressure drops below half of reservoir pressure."
      ],
      correctIndex: 1,
      hint: "Ask how fast a downstream pressure drop can send a signal upstream through gas already moving at the speed of sound.",
      explanation:
        "Pressure disturbances travel at local sound speed $a$. Once throat velocity reaches $u = a$ ($Ma = 1$), downstream suction cannot propagate upstream past the throat, so the reservoir never feels lower exhaust pressures and mass flow stays pinned at $\\dot{m}_{\\max}$.",
      presetPatch: { mode: "nozzle", pbRatio: 0.50, exitAreaRatio: 2.2, t01K: 900, bladeSpeedU: 260 },
      visibleLayers: ["nozzle", "plateau"],
      hudIndices: [0, 1]
    },
    {
      id: "lab15-q2-shock-motion",
      title: "Moving the Normal Shock With Back-Pressure",
      question:
        "A standing normal shock sits partway down a choked nozzle diverger at $x/L = 0.65$. As an operator slowly lowers the outside back-pressure $p_b/p_{01}$, how does the shock respond?",
      options: [
        "It marches upstream into the converging inlet and unchokes the throat immediately.",
        "It vanishes immediately while reversing the flow direction inside the exit cone.",
        "It marches downstream into wider area ratios with higher pre-shock $Ma_1$ until it exits the nozzle lip.",
        "It remains pinned at $x/L = 0.65$ because the throat is already choked."
      ],
      correctIndex: 2,
      hint: "Lower outside pressure requires less subsonic pressure rise after the shock, allowing supersonic flow to expand farther down the cone.",
      explanation:
        "Even though throat mass flow is frozen, the diverging cone still adjusts to match exit pressure $p_e = p_b$. Lowering $p_b$ lets supersonic gas expand to a wider area and higher $Ma_1$ before snapping through a stronger shock until the shock clears the exit plane.",
      presetPatch: { mode: "nozzle", pbRatio: 0.64, exitAreaRatio: 2.2, t01K: 900, bladeSpeedU: 260 },
      visibleLayers: ["nozzle", "axial"],
      hudIndices: [0, 2]
    },
    {
      id: "lab15-q3-entropy-sign",
      title: "Adiabatic Shock Enthalpy vs Entropy",
      question:
        "Hot gas crosses a stationary normal shock inside an insulated nozzle duct. Which statement correctly pairs what happens to total enthalpy $h_0$ and specific entropy $s$?",
      options: [
        "Total enthalpy $h_0$ drops steeply across the shock while specific entropy $s$ stays unchanged.",
        "Both total enthalpy $h_0$ and specific entropy $s$ drop because kinetic energy converts back into heat.",
        "Total enthalpy $h_0$ increases above inlet $h_{01}$ while entropy drops below zero.",
        "Total enthalpy $h_0$ remains strictly conserved while entropy jumps upward by $\\Delta s = -R\\ln(p_{02}/p_{01}) > 0$."
      ],
      correctIndex: 3,
      hint: "Separate First-Law energy conservation in an insulated duct from Second-Law irreversibility when stagnation pressure drops.",
      explanation:
        "Because no heat or shaft work crosses a stationary insulated shock, First-Law energy keeps $h_0 = c_p T_0$ constant. Meanwhile, irreversible viscous dissipation inside the thin shock destroys stagnation pressure ($p_{02} < p_{01}$), producing a strictly positive entropy jump $\\Delta s > 0$.",
      presetPatch: { mode: "nozzle", pbRatio: 0.60, exitAreaRatio: 2.2, t01K: 900, bladeSpeedU: 260 },
      visibleLayers: ["nozzle", "axial", "mollier"],
      hudIndices: [3]
    },
    {
      id: "lab15-q4-velocity-triangle",
      title: "Reading the Euler Velocity Triangle",
      question:
        "Gas leaves a stationary stator vane at absolute velocity $\\mathbf{V}$ and enters a turbine rotor moving sideways at velocity $\\mathbf{U}$. Which vector relation defines the blade-relative velocity $\\mathbf{W}$ felt by the spinning metal?",
      options: [
        "$\\mathbf{V} = \\mathbf{W} + \\mathbf{U}$, so riding on the moving rotor gives $\\mathbf{W} = \\mathbf{V} - \\mathbf{U}$.",
        "$\\mathbf{W} = \\mathbf{V} + \\mathbf{U}$, because spinning faster pushes relative velocity further forward in the wheel direction.",
        "$\\mathbf{V} = \\mathbf{W} \\times \\mathbf{U}$, because rotational torque acts perpendicular to the axial plane.",
        "$\\mathbf{U} = \\mathbf{V} + \\mathbf{W}$, so blade speed always exceeds absolute gas speed."
      ],
      correctIndex: 0,
      hint: "Use the train analogy: absolute speed seen from the ground equals your velocity inside the train plus the train's own velocity.",
      explanation:
        "Transforming between the stationary casing frame and the spinning rotor frame adds the frame's motion: $\\mathbf{V} = \\mathbf{W} + \\mathbf{U}$. Rearranging gives the relative velocity $\\mathbf{W} = \\mathbf{V} - \\mathbf{U}$ that determines blade incidence angle and shock losses.",
      presetPatch: { mode: "euler", pbRatio: 0.52, exitAreaRatio: 1.9, t01K: 950, bladeSpeedU: 280 },
      visibleLayers: ["euler", "plateau"],
      hudIndices: [1, 4]
    },
    {
      id: "lab15-q5-euler-work",
      title: "Why Six KPIs Matter Beyond Local Field Accuracy",
      question:
        "A fast CFD surrogate achieves low average surface-pressure error on the VKI-LS59 turbine blade, yet predicts shaft power off by `18%`. Using Euler's equation $\\text{Power} = \\dot{m}\\,U\\,(V_{\\theta 1} - V_{\\theta 2})$, why does that happen?",
      options: [
        "Euler's shaft power depends solely on inlet temperature $T_{01}$ and ignores gas velocity completely.",
        "Small systematic errors in predicted exit flow angle $\\alpha_2$ or choked mass flow $Q$ distort tangential swirl turning $(V_{\\theta 1} - V_{\\theta 2})$ and integrated shaft work directly.",
        "Surface pressure errors always vanish automatically once a turbine throat becomes choked.",
        "Euler's equation applies only to incompressible water pumps and breaks down in air."
      ],
      correctIndex: 1,
      hint: "Look at which integrated quantities multiply together inside $\\text{Power} = \\dot{m}\\,U\\,(V_{\\theta 1} - V_{\\theta 2})$.",
      explanation:
        "Shaft power and isentropic efficiency $\\eta_{\\text{is}}$ depend sensitively on integrated mass flow $Q$ and net tangential swirl turning $(V_{\\theta 1} - V_{\\theta 2})$ set by exit angle $\\alpha_2$. Even tiny local wake-angle biases compound into large errors in global stage power.",
      presetPatch: { mode: "euler", pbRatio: 0.50, exitAreaRatio: 2.2, t01K: 900, bladeSpeedU: 260 },
      visibleLayers: ["euler", "plateau"],
      hudIndices: [1, 4]
    }
  ],
  diveDeeper: [
    {
      id: "dd-lab15-intro-1",
      slideId: "intro-1-jet-flow",
      title: "Quasi-1D Compressible Conservation & Stagnation Relations",
      category: "theory",
      formula:
        "\\frac{T_0}{T} = 1 + \\frac{\\gamma - 1}{2}M^2, \\qquad \\frac{p_0}{p} = \\left(1 + \\frac{\\gamma - 1}{2}M^2\\right)^{\\frac{\\gamma}{\\gamma - 1}}",
      markdown:
        "Quasi-1D nozzle theory assumes properties vary primarily along the axial coordinate $x$ with smoothly changing cross-section $A(x)$ [@anderson2010]. Combining steady mass conservation $\\rho u A = \\dot{m}$, isentropic gas relations, and adiabatic energy conservation $h + \\frac{1}{2}u^2 = h_0$ maps every local static state $(p, T)$ uniquely from reservoir stagnation values $(p_{01}, T_{01})$ and local Mach number $M$.",
      citations: ["anderson2010"]
    },
    {
      id: "dd-lab15-intro-2",
      slideId: "intro-2-choked-plateau",
      title: "Characteristic Speeds & Why Sonic Throats Block Upstream Signals",
      category: "theory",
      formula:
        "\\lambda_{\\pm} = u \\pm a, \\qquad u = a \\implies \\lambda_- = u - a = 0",
      markdown:
        "In compressible gas dynamics, small pressure waves travel along two acoustic characteristics moving at $u + a$ (downstream) and $u - a$ (upstream) [@anderson2010]. In subsonic flow ($u < a$), $\\lambda_- < 0$ allows downstream exhaust pressure to signal the reservoir. Exactly at a sonic throat ($u = a$), the upstream characteristic stalls ($\\lambda_- = 0$), acoustically isolating the converging inlet and capping mass flow at $\\dot{m}_{\\max}$.",
      citations: ["anderson2010"]
    },
    {
      id: "dd-lab15-intro-3",
      slideId: "intro-3-axial-regimes",
      title: "Area-Velocity Sign Flip Across Mach 1",
      category: "theory",
      formula:
        "\\frac{dA}{A} = (M^2 - 1)\\frac{du}{u}",
      markdown:
        "Differentiating steady continuity $\\rho u A = \\text{const}$ alongside Euler momentum $dp = -\\rho u\\,du$ and isentropic sound speed $a^2 = dp/d\\rho$ produces the area-velocity equation [@anderson2010]. For $M < 1$, $(M^2 - 1) < 0$ so shrinking area accelerates flow. For $M > 1$, $(M^2 - 1) > 0$ so widening area accelerates supersonic gas, explaining why rocket nozzles must converge to a sonic throat before diverging.",
      citations: ["anderson2010"]
    },
    {
      id: "dd-lab15-intro-4",
      slideId: "intro-4-mollier",
      title: "Gibbs Relation & Entropy Generation Across Shocks",
      category: "theory",
      formula:
        "T\\,ds = dh - \\frac{dp}{\\rho} \\implies s_2 - s_1 = c_p\\ln\\frac{T_{02}}{T_{01}} - R\\ln\\frac{p_{02}}{p_{01}} = -R\\ln\\frac{p_{02}}{p_{01}}",
      markdown:
        "Integrating the Gibbs thermodynamic identity between upstream and downstream stagnation states gives $\\Delta s$ directly in terms of total temperature and total pressure ratios [@dixon2014turbo]. Across an adiabatic shock, $T_{02} = T_{01}$ cancels the temperature log term, leaving $\\Delta s = -R\\ln(p_{02}/p_{01}) > 0$. Because entropy cannot decrease in an isolated system, only compression shocks ($M_1 > 1 \\to M_2 < 1$) exist in nature.",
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
        "Inside a spinning turbine rotor, absolute stagnation enthalpy $h_0$ drops as shaft work is extracted, so $h_0$ is no longer conserved along blade streamlines [@dixon2014turbo]. Instead, the relative-frame invariant **rothalpy** $I = h_0 - U V_\\theta$ stays constant across an adiabatic rotor blade row, connecting velocity-triangle turning directly to static enthalpy and pressure changes.",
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
        "The von Karman Institute LS59 transonic turbine guide vane is a classic benchmark for validating compressible CFD solvers and neural surrogates such as `GeoTransolver` [@geotransolver2025]. Auditing local wall pressure alone hides trailing-edge wake errors that distort mass flow $Q$, shaft power, pressure ratio $Pr$, temperature ratio $Tr$, efficiency $\\eta_{is}$ (stored as `eth_is`), and exit angle $\\alpha_2$ (`angle_out`) [@dixon2014turbo].",
      citations: ["dixon2014turbo", "geotransolver2025"]
    },
    {
      id: "dd-lab15-step-1",
      slideId: "area-mach-choking",
      title: "Choked Mass Flow Scaling With Reservoir Conditions",
      category: "theory",
      formula:
        "\\dot{m}_{\\max} = \\frac{p_{01} A^*}{\\sqrt{T_{01}}}\\sqrt{\\frac{\\gamma}{R}}\\left(\\frac{2}{\\gamma+1}\\right)^{\\frac{\\gamma+1}{2(\\gamma-1)}}",
      markdown:
        "Once choked, mass flow cannot be raised by lowering exhaust pressure, leaving only three physical levers: raising reservoir pressure $p_{01}$, enlarging throat area $A^*$, or lowering stagnation temperature $T_{01}$ [@anderson2010]. Note the counterintuitive $1/\\sqrt{T_{01}}$ factor: hotter gas raises sound speed like $\\sqrt{T_{01}}$ but drops density like $1/T_{01}$, reducing choked mass flux overall.",
      citations: ["anderson2010", "ferziger2020"]
    },
    {
      id: "dd-lab15-bridge-2",
      slideId: "bridge-plateau-to-axial",
      title: "Dual Subsonic & Supersonic Branches of Area-Mach",
      category: "theory",
      formula:
        "\\frac{A}{A^*} = \\frac{1}{M}\\left[\\frac{2}{\\gamma+1}\\left(1+\\frac{\\gamma-1}{2}M^2\\right)\\right]^{\\frac{\\gamma+1}{2(\\gamma-1)}}",
      markdown:
        "For every area ratio $A/A^* > 1$ downstream of a sonic throat, the Area-Mach relation has exactly two positive real roots: one subsonic root ($M < 1$) and one supersonic root ($M > 1$) [@anderson2010]. Which branch the flow follows depends on the exit back-pressure $p_b$: subsonic diffusion traces the upper pressure curve down to $p_{b1}$, while shock-free expansion traces the lower supersonic branch down to $p_{b3}$.",
      citations: ["anderson2010"]
    },
    {
      id: "dd-lab15-step-2",
      slideId: "normal-shock-location",
      title: "Rankine-Hugoniot Matching via Effective Sonic Throat",
      category: "systems",
      formula:
        "\\frac{A^*_2}{A^*_1} = \\frac{p_{01}}{p_{02}}(M_1), \\qquad M_2^2 = \\frac{1 + \\frac{\\gamma-1}{2}M_1^2}{\\gamma M_1^2 - \\frac{\\gamma-1}{2}}",
      markdown:
        "Because mass flow $\\dot{m}$ and stagnation temperature $T_0$ stay constant across an adiabatic normal shock while stagnation pressure drops from $p_{01}$ to $p_{02}$, the effective downstream sonic area grows to $A^*_2 = A^*_1 (p_{01}/p_{02})$ [@anderson2010]. Quasi-1D solvers locate the unique shock station $x_{\\text{shock}}$ by root-finding the area $A_s$ whose downstream subsonic diffusion at $A_e / A^*_2$ lands exactly on $p_e = p_b$ [@ferziger2020].",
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
        "Expanding the exact Rankine-Hugoniot total-pressure loss for weak shocks just above Mach 1 shows that entropy generation scales with $(M_1^2 - 1)^3$ [@anderson2010]. That cubic scaling explains why transonic compressor and turbine blades tolerate weak shocks near $M_1 \\approx 1.15$ with minor loss, whereas pushing $M_1$ above `1.4` causes shock losses to skyrocket on the Mollier diagram [@dixon2014turbo].",
      citations: ["anderson2010", "dixon2014turbo"]
    },
    {
      id: "dd-lab15-step-3",
      slideId: "mollier-entropy",
      title: "Mollier (h, s) Thermodynamics & Total-to-Static Efficiency",
      category: "theory",
      formula:
        "h = c_p T, \\qquad \\Delta s = s_2 - s_1 = -R\\ln\\!\\left(\\frac{p_{02}}{p_{01}}\\right) \\ge 0",
      markdown:
        "On the Mollier enthalpy-entropy chart, constant-pressure isobars fan upward and rightward as $s$ increases [@dixon2014turbo]. Because any rightward entropy jump $\\Delta s > 0$ intersects the target exhaust pressure isobar $p_e$ at a higher static enthalpy $h_2 > h_{2,\\text{is}}$, less thermal energy converts into exit kinetic energy $\\frac{1}{2}u_e^2 = h_0 - h_2$, directly penalizing nozzle thrust and stage efficiency.",
      citations: ["dixon2014turbo"]
    },
    {
      id: "dd-lab15-bridge-4",
      slideId: "bridge-nozzle-to-euler",
      title: "Degree of Reaction & Stator-Rotor Energy Split",
      category: "theory",
      formula:
        "R_{\\text{deg}} = \\frac{h_1 - h_2}{h_{01} - h_{02}}, \\qquad \\Delta h_0 = U(V_{\\theta 1} - V_{\\theta 2})",
      markdown:
        "Turbine designers partition static enthalpy drop between the stationary stator and spinning rotor via the **degree of reaction** $R_{\\text{deg}}$ [@dixon2014turbo]. Impulse stages ($R_{\\text{deg}} = 0$) perform all expansion in the stator and only deflect swirl in the rotor, while `50%`-reaction stages split expansion evenly so both rows accelerate flow smoothly and suppress boundary-layer separation.",
      citations: ["dixon2014turbo"]
    },
    {
      id: "dd-lab15-step-4",
      slideId: "euler-vki-kpis",
      title: "Off-Design Incidence Losses & Neural Surrogate Audits",
      category: "systems",
      formula:
        "\\psi = \\frac{\\Delta h_0}{U^2} = \\frac{V_{\\theta 1} - V_{\\theta 2}}{U}, \\qquad \\phi = \\frac{V_x}{U}",
      markdown:
        "Non-dimensionalizing Euler work by $U^2$ yields the stage loading coefficient $\\psi$ and flow coefficient $\\phi$ [@dixon2014turbo]. Moving blade speed $U$ far off design tilts the relative velocity angle $\\beta_1$ away from the rotor leading edge, raising incidence loss and shifting all six VKI-LS59 metrics simultaneously. Modern physics transformers like `GeoTransolver` [@geotransolver2025] therefore evaluate both local field residuals and integrated stage KPIs.",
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
