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

function splitPanels(outer: SafeRect) {
  const topH = Math.floor((outer.h - 12) * 0.48);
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

function getNozzlePbTrackX(topInner: SafeRect): number {
  return topInner.x + topInner.w - 34;
}

const Lab15Inspector: React.FC<LabInspectorProps<TurbomachineryChokingSim>> = ({
  sim,
  params
}) => {
  const { nozzle, kpis } = getThermoState(sim, params);
  const exitAR = nozzle.exitAreaRatio;
  const pb = nozzle.pbRatio;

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
    padT + ph - clamp(m / Math.max(1e-4, nozzle.mDotChoked * 1.12), 0, 1) * ph;

  const pts: string[] = [];
  for (let i = 0; i <= 40; i++) {
    const r = 0.98 - (i / 40) * 0.92;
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
    ["power", `${kpis.power.toFixed(1)} kW`],
    ["Pr (p₀₁/pₑ)", `${kpis.Pr.toFixed(2)}`],
    ["Tr (T₀₁/Tₑ)", `${kpis.Tr.toFixed(2)}`],
    ["eth_is", `${(kpis.eth_is * 100).toFixed(1)}%`],
    ["angle_out", `${kpis.angle_out.toFixed(1)}°`]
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

  const padL = 48;
  const padR = 20;
  const padT = 16;
  const padB = 24;
  const pw = botInner.w - padL - padR;
  const ph = botInner.h - padT - padB;
  const xOfPb = (r: number) => botInner.x + padL + ((1.0 - clamp(r, 0.05, 1.0)) / 0.95) * pw;
  const yOfMdot = (m: number) =>
    botInner.y + padT + ph - (m / Math.max(1e-4, nozzle.mDotChoked * 1.12)) * ph;

  const critX = xOfPb(nozzle.pb1Critical);
  ctx.fillStyle = "rgba(235, 104, 52, 0.08)";
  ctx.fillRect(critX, botInner.y + padT, Math.max(0, botInner.x + padL + pw - critX), ph);

  ctx.beginPath();
  for (let i = 0; i <= 50; i++) {
    const r = 0.98 - (i / 50) * 0.92;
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

  drawPillLabel(ctx, `Choked Plateau ṁ_max = ${nozzle.mDotChoked.toFixed(3)} kg/s`, critX + 12, botInner.y + padT + 14, {
    align: "left",
    color: PALETTE.orange,
    border: PALETTE.orange
  });

  ctx.font = "500 10px ui-monospace, monospace";
  ctx.fillStyle = PALETTE.sub;
  ctx.textAlign = "center";
  for (const r of [0.95, 0.7, 0.45, 0.2, 0.05]) {
    ctx.fillText(r.toFixed(2), xOfPb(r), botInner.y + botInner.h - 6);
  }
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
      id: "intro-1-nozzle",
      kicker: "Turbomachinery Physics",
      title: "Converging-Diverging Nozzles and Choking",
      body: "On screen, the top view cuts through a converging-diverging jet nozzle (blue = subsonic, orange = supersonic gas) while the chart plots mass flow `ṁ` (kg/s) against exit back-pressure ratio `pb/p₀₁`. Jet engines accelerate hot pressurized gas (stagnation pressure `p₀₁`, total temperature `T₀₁`) through the narrowest waist, the throat (area `A*`), toward outlet area `Ae`. Lowering `pb/p₀₁` draws more mass flow only until the throat hits Mach 1 (choked): beyond that sonic limit, exit pressure drops cannot travel upstream against sonic air, locking mass flow onto the flat orange plateau `ṁ_max`.",
      callout: "Blue shading shows subsonic flow; once the throat hits Ma = 1, mass flow locks onto the flat plateau.",
      presetPatch: { mode: "nozzle", pbRatio: 0.97, exitAreaRatio: 2.2, t01K: 900, bladeSpeedU: 260 },
      visibleLayers: ["nozzle", "plateau"],
      focusHandles: [],
      hudIndices: [0, 1],
      autoPlay: true,
      camera: { scale: 1.12, nx: 0.48, ny: 0.34 }
    },
    {
      id: "intro-2-axial",
      kicker: "Shock Placement",
      title: "Reading Axial Mach Jumps and Standing Shocks",
      body: "After choking, gas expands supersonically (orange shading, Ma > 1) past the throat. If exit back-pressure pb/p₀₁ sits too high for smooth supersonic exit, a standing normal shock forms inside the widening diverger. On the bottom-left plot, the orange Mach curve Ma(x) drops abruptly across the dashed sonic line (Ma = 1) while green static pressure ratio p/p₀₁ leaps up. At very low pb, flow leaves supersonically with external over- or under-expanded oblique waves.",
      callout: "Notice orange Ma(x) plunges from supersonic Ma₁ to subsonic Ma₂ at the exact glowing shock bar x/L.",
      presetPatch: { mode: "nozzle", pbRatio: 0.64, exitAreaRatio: 2.2, t01K: 900, bladeSpeedU: 260 },
      visibleLayers: ["nozzle", "axial"],
      focusHandles: [],
      hudIndices: [2],
      autoPlay: true,
      camera: { scale: 1.0, nx: 0.50, ny: 0.50 }
    },
    {
      id: "intro-3-mollier",
      kicker: "Second Law",
      title: "Entropy Loss on the Mollier (h, s) Diagram",
      body: "Total energy (stagnation enthalpy h₀ = c_p T₀) stays conserved through an insulated nozzle, yet shock waves destroy usable pressure. On the bottom-right Mollier diagram, static enthalpy h = c_p T plots vertically against entropy s horizontally. Ideal reversible expansion drops straight down (constant entropy, Δs = 0). A normal shock destroys stagnation pressure (p₀₂ < p₀₁), kicking the purple path rightward by entropy tax Δs = −R ln(p₀₂ / p₀₁) > 0.",
      callout: "A straight vertical drop means zero wasted energy; rightward shifts measure irreversible shock loss Δs.",
      presetPatch: { mode: "nozzle", pbRatio: 0.60, exitAreaRatio: 2.2, t01K: 900, bladeSpeedU: 260 },
      visibleLayers: ["nozzle", "axial", "mollier"],
      focusHandles: [],
      hudIndices: [3],
      autoPlay: true,
      camera: { scale: 1.0, nx: 0.50, ny: 0.50 }
    },
    {
      id: "intro-4-euler",
      kicker: "Turbine Stage",
      title: "VKI-LS59 Velocity Triangles and 6 Engineering KPIs",
      body: "A real turbine stage (here modeled on the classic von Karman Institute LS-59 cascade benchmark, VKI-LS59) pairs stationary nozzle vanes (stator) with spinning blades (rotor) moving sideways at speed U. To follow gas into the moving blades, we form velocity triangles linking absolute gas velocity V, blade velocity U, and blade-relative velocity W via V = W + U. By Euler's turbine equation, shaft power equals ṁ U (V_θ1 − V_θ2). Engineers audit stage designs across 6 integrated KPIs: mass flow Q, power, pressure ratio Pr, temperature ratio Tr, isentropic efficiency η_is, and exit angle α₂.",
      callout: "Changing rotor speed U reshapes both inlet and outlet triangles, coupling torque, power, and efficiency.",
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
        "In our intro, we defined stagnation inlet conditions (p₀₁, T₀₁), throat area A*, and exit back-pressure ratio pb/p₀₁. Lowering pb/p₀₁ pulls more gas through the dashed throat only until throat speed reaches Mach 1 (choked). Once the throat hits sound speed, further downstream pressure drops cannot travel upstream, locking mass flow ṁ onto the flat orange plateau ṁ_max. Drag the Back-Pressure handle down to ≤ 0.72 to observe choking lock in.",
      tryPrompt:
        "Drag the **Back-Pressure Handle** (or slider) down to `≤ 0.72` and watch the promoted curve lock onto the choked plateau.",
      presetPatch: { mode: "nozzle", pbRatio: 0.97, exitAreaRatio: 2.2, t01K: 900, bladeSpeedU: 260 },
      visibleControls: ["pbRatio"],
      visibleLayers: ["nozzle", "plateau"],
      focusHandles: ["pb"],
      hudIndices: [0, 1, 2],
      usesClock: false,
      autoPlay: false,
      camera: { scale: 1.0, nx: 0.50, ny: 0.50 },
      goal: {
        prompt: "Lower `Back-Pressure Ratio` to `≤ 0.72` until mass flow locks onto the flat choked plateau.",
        check: (sim, params) => {
          const pb = getEffectivePb(sim as TurbomachineryChokingSim, params);
          const { nozzle } = getThermoState(sim as TurbomachineryChokingSim, params);
          return nozzle.choked && pb <= 0.72;
        },
        progressText: (sim, params) => {
          const { nozzle } = getThermoState(sim as TurbomachineryChokingSim, params);
          return `pb/p₀₁ = ${nozzle.pbRatio.toFixed(2)} (target ≤ 0.72) · ṁ = ${nozzle.mDot.toFixed(3)} / ${nozzle.mDotChoked.toFixed(3)} kg/s`;
        }
      },
      whyExplanation:
        "Lowering downstream exit pressure pulls more gas through the nozzle only until the narrowest throat hits Mach 1. Beyond that sonic cliff, downstream pressure drops cannot race upstream against sonic flow, locking mass flow onto a flat plateau ṁ_max set purely by p₀₁, T₀₁, and throat area A*.",
      takeaway:
        "Once the nozzle throat hits Mach 1, downstream pressure changes cannot propagate upstream, locking mass flow at its choked maximum.",
      formalization: {
        label: "Area-Mach Relation & Choked Mass Flow",
        formula:
          "\\left(\\frac{A}{A^*}\\right)^2 = \\frac{1}{M^2}\\left[\\frac{2}{\\gamma+1}\\left(1+\\frac{\\gamma-1}{2}M^2\\right)\\right]^{\\frac{\\gamma+1}{\\gamma-1}}, \\qquad \\dot{m}_{\\max} = \\frac{p_{01}A^*}{\\sqrt{T_{01}}}\\sqrt{\\frac{\\gamma}{R}}\\left(\\frac{2}{\\gamma+1}\\right)^{\\frac{\\gamma+1}{2(\\gamma-1)}}",
        note:
          "For $p_b/p_{01} \\le p_{b,1}/p_{01}$, the throat locks at $M = 1$ and $\\dot{m} = \\dot{m}_{\\max}$ regardless of further back-pressure drops [@anderson2010].",
        citations: ["anderson2010"]
      }
    },
    {
      id: "normal-shock-location",
      title: "Marching the Normal Shock Downstream",
      body:
        "Step 1 locked mass flow at the sonic throat. Inside the widening diverging section, supersonic gas accelerates past Mach 1 (orange shading). When exit back-pressure pb/p₀₁ is too high for smooth supersonic exit, a standing normal shock forms inside the duct so post-shock subsonic diffusion reaches p_e = p_b. Below, orange Ma(x) plunges across the dashed sonic line while green p/p₀₁ jumps upward. Lower pb/p₀₁ to march the shock past x/L ≥ 0.85 or out the exit.",
      tryPrompt:
        "Lower `pb/p₀₁` to `≤ 0.45` (or adjust `Ae/A*`) to march the orange normal shock past `x/L ≥ 0.85` and out the exit.",
      presetPatch: { mode: "nozzle", pbRatio: 0.74, exitAreaRatio: 2.2, t01K: 900, bladeSpeedU: 260 },
      visibleControls: ["pbRatio", "exitAreaRatio"],
      visibleLayers: ["nozzle", "axial"],
      focusHandles: ["pb", "area"],
      hudIndices: [0, 2, 1],
      usesClock: false,
      autoPlay: false,
      camera: { scale: 1.0, nx: 0.50, ny: 0.50 },
      goal: {
        prompt: "Push `pb/p₀₁` low enough (`≤ 0.52`) to march the shock past `x/L ≥ 0.85` or out of the nozzle.",
        check: (sim, params) => {
          const { nozzle } = getThermoState(sim as TurbomachineryChokingSim, params);
          return (nozzle.xShock !== null && nozzle.xShock >= 0.85) || (nozzle.choked && nozzle.xShock === null);
        },
        progressText: (sim, params) => {
          const { nozzle } = getThermoState(sim as TurbomachineryChokingSim, params);
          return nozzle.xShock !== null
            ? `Shock at x/L = ${nozzle.xShock.toFixed(2)} (target ≥ 0.85 or exit)`
            : `Shock exited nozzle! (${regimeLabel(nozzle.regime).text})`;
        }
      },
      whyExplanation:
        "When exit back pressure sits too high for shock-free supersonic exhaust, a standing normal shock forms inside the diverger to match p_e = p_b. Lowering back pressure reduces the needed subsonic pressure rise, marching the shock downstream into wider area ratios with stronger pre-shock Ma₁ until it clears the exit.",
      takeaway:
        "Lower exit back pressure demands less post-shock subsonic recovery, marching the normal shock downstream to larger area ratios and stronger pre-shock Mach numbers.",
      formalization: {
        label: "Exact Normal-Shock Placement via Effective Throat",
        formula:
          "\\frac{A^*_2}{A^*_1} = \\frac{p_{01}}{p_{02}}(M_1), \\qquad p_e = p_b",
        note:
          "Between critical pressures $p_{b,2} \\le p_b < p_{b,1}$, a Rankine-Hugoniot shock stands at the unique area $A_s$ whose downstream subsonic diffusion reaches $p_e = p_b$ [@anderson2010; @dixon2014turbo].",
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
          body: "Step 2 moved the normal shock out of the nozzle. Why do turbine designers care so much where that shock stands? Even though an insulated shock keeps total enthalpy h₀ = c_p T₀ unchanged, irreversible compression destroys usable stagnation pressure (p₀₂ < p₀₁). The Mollier diagram plots static enthalpy h = c_p T vertically against specific entropy s horizontally. Ideal reversible expansion drops straight down (Δs = 0), whereas a shock kicks the purple line rightward by Δs = −R ln(p₀₂ / p₀₁) > 0.",
          callout: "Notice how rightward drift on the bottom-right (h, s) chart directly measures wasted mechanical work potential.",
          presetPatch: { mode: "nozzle", pbRatio: 0.60, exitAreaRatio: 2.2, t01K: 900, bladeSpeedU: 260 },
          visibleLayers: ["nozzle", "axial", "mollier"],
          focusHandles: [],
          hudIndices: [3],
          autoPlay: false,
          camera: { scale: 1.0, nx: 0.50, ny: 0.50 }
        }
      ],
      body:
        "Start at pb/p₀₁ = 0.60 where a standing shock drives Δs > 100 J/(kg·K) rightward on the purple Mollier curve. Lower Back-Pressure Ratio below 0.46 to sweep the shock cleanly out the exit and watch Δs collapse down to 0.0 J/(kg·K) as expansion becomes vertical and reversible.",
      tryPrompt:
        "Lower `pb/p₀₁` below `0.46` to clear the shock and watch `Δs` collapse from `> 100` to `0.0 J/kgK` on the Mollier plot.",
      presetPatch: { mode: "nozzle", pbRatio: 0.60, exitAreaRatio: 2.2, t01K: 900, bladeSpeedU: 260 },
      visibleControls: ["pbRatio", "t01K"],
      visibleLayers: ["nozzle", "axial", "mollier"],
      focusHandles: ["pb", "probe"],
      hudIndices: [0, 2, 3],
      usesClock: false,
      autoPlay: false,
      camera: { scale: 1.0, nx: 0.50, ny: 0.50 },
      goal: {
        prompt: "Compare shock loss (`Δs > 0`) vs shock-free expansion (`Δs = 0`) by lowering `pb/p₀₁` until `Δs < 1 J/kgK`.",
        check: (sim, params) => {
          const { nozzle } = getThermoState(sim as TurbomachineryChokingSim, params);
          return nozzle.choked && nozzle.deltaS < 1.0;
        },
        progressText: (sim, params) => {
          const { nozzle } = getThermoState(sim as TurbomachineryChokingSim, params);
          return `Entropy jump Δs = ${nozzle.deltaS.toFixed(1)} J/kgK (target 0.0)`;
        }
      },
      whyExplanation:
        "Total enthalpy h₀ stays conserved across an adiabatic shock, yet irreversible compression destroys usable stagnation pressure p₀ and jumps entropy rightward on the Mollier chart. Clearing the shock restores a vertical constant-entropy expansion (Δs = 0) with maximum usable exit kinetic energy.",
      microCheck: {
        question:
          "On the Mollier $(h, s)$ diagram, why does a normal shock appear as a rightward jump while an ideal expansion is vertical?",
        options: [
          "Stagnation pressure drops ($p_{02} < p_{01}$), generating irreversible entropy $\\Delta s = -R\\ln(p_{02}/p_{01}) > 0$",
          "The nozzle adds heat to the flow across the shock front",
          "Enthalpy $h_0$ drops to zero inside the shock",
          "Static pressure drops below zero across the standing shock"
        ],
        correctIndex: 0,
        hint: "Watch the purple `(h, s)` curve at `pb/p₀₁ = 0.60` vs `0.40`: vertical means constant entropy `s`, rightward means entropy increase.",
        explanation:
          "An adiabatic shock conserves $h_0 = c_p T_0$, but irreversible compression destroys $p_0$, shifting entropy right by $\\Delta s = -R\\ln(p_{02}/p_{01}) > 0$ [@dixon2014turbo; @ferziger2020]."
      },
      takeaway:
        "Normal shocks preserve stagnation enthalpy h₀ while destroying stagnation pressure p₀, paying an irreversible entropy tax Δs = −R ln(p₀₂/p₀₁).",
      formalization: {
        label: "Mollier (h, s) Second-Law Shock Loss",
        formula:
          "h = c_p T, \\qquad \\Delta s = s_2 - s_1 = -R\\ln\\!\\left(\\frac{p_{02}}{p_{01}}\\right) \\ge 0",
        note:
          "Reversible aerodynamic expansion drops vertically on the Mollier chart ($\\Delta s = 0$), whereas shock irreversibility shifts right and penalizes stage efficiency [@dixon2014turbo; @ferziger2020].",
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
          body: "Steps 1 to 3 analyzed a stationary nozzle duct. A real jet turbine follows that stator nozzle with a spinning wheel of rotor blades moving sideways at speed U. To track flow angles entering and leaving the moving blades, engineers draw velocity triangles satisfying V = W + U: absolute gas velocity V (blue), blade speed U (green), and gas velocity relative to the moving blade W (orange). By Euler's turbomachinery equation, shaft power equals ṁ U (V_θ1 − V_θ2), linking tangential swirl turning straight to torque, pressure ratio Pr, temperature ratio Tr, isentropic efficiency η_is, and exit angle α₂.",
          callout: "Drag the green U vector tip to see how matching blade speed to gas swirl reshapes all 6 VKI-LS59 KPIs at once.",
          presetPatch: { mode: "euler", pbRatio: 0.50, exitAreaRatio: 2.2, t01K: 900, bladeSpeedU: 260 },
          visibleLayers: ["euler", "plateau"],
          focusHandles: [],
          hudIndices: [1, 4],
          autoPlay: false,
          camera: { scale: 1.0, nx: 0.50, ny: 0.50 }
        }
      ],
      body:
        "Inspect both Stator Exit (α₁) and Rotor Exit (α₂) velocity triangles alongside the choked plateau and the KPI strip below. Sweep Rotor Blade Speed U by at least 60 m/s away from 260 m/s (slider or green U handle) to see shaft power (kW), pressure ratio Pr, temperature ratio Tr, efficiency η_is, and exit angle α₂ shift together.",
      tryPrompt:
        "Sweep **Rotor Blade Speed (U)** by `≥ 60 m/s` from `260 m/s` (slider or green `U` handle) to inspect power, pressure ratio, and efficiency.",
      presetPatch: { mode: "euler", pbRatio: 0.50, exitAreaRatio: 2.2, t01K: 900, bladeSpeedU: 260 },
      visibleControls: ["bladeSpeedU", "t01K"],
      visibleLayers: ["euler", "plateau"],
      focusHandles: ["bladeU", "pb"],
      hudIndices: [1, 2, 3, 4],
      usesClock: false,
      autoPlay: false,
      camera: { scale: 1.0, nx: 0.50, ny: 0.50 },
      goal: {
        prompt: "Tune `Rotor Blade Speed (U)` away from `260 m/s` by `≥ 60 m/s` (`≤ 200` or `≥ 320 m/s`).",
        check: (sim, params) => Math.abs(getEffectiveBladeSpeed(sim as TurbomachineryChokingSim, params) - 260) >= 60,
        progressText: (sim, params) => {
          const u = getEffectiveBladeSpeed(sim as TurbomachineryChokingSim, params);
          const { kpis } = getThermoState(sim as TurbomachineryChokingSim, params);
          return `U = ${Math.round(u)} m/s (Δ = ${Math.round(Math.abs(u - 260))}/60) · Power = ${kpis.power.toFixed(1)} kW`;
        }
      },
      whyExplanation:
        "In a spinning turbine stage, rotor blade speed U reshapes relative velocity W and controls how much tangential swirl V_θ converts into shaft work. Shifting U alters mass flow Q, power, Pr, Tr, efficiency η_is, and exit angle α₂ simultaneously, which is why turbomachinery designs are always judged across all six integrated KPIs.",
      takeaway:
        "Turbine shaft power depends on Euler whirl turning U(Vθ1 − Vθ2), so engineering models must preserve all 6 VKI-LS59 KPIs alongside local field accuracy.",
      formalization: {
        label: "Euler Turbomachinery Work & VKI-LS59 KPIs",
        formula:
          "\\mathbf{V} = \\mathbf{W} + \\mathbf{U}, \\qquad \\text{Power} = \\dot{m}\\,U\\,(V_{\\theta 1} - V_{\\theta 2}), \\qquad \\eta_{is} = \\frac{h_{01} - h_{02}}{h_{01} - h_{02,is}}",
        note:
          "Neural surrogates like `GeoTransolver` on VKI-LS59 blades are audited on 6 integrated KPIs: `Q`, `power`, `Pr`, `Tr`, `eth_is`, and `angle_out` [@dixon2014turbo; @geotransolver2025].",
        citations: ["dixon2014turbo", "geotransolver2025"]
      }
    }
  ],
  masteryQuiz: [
    {
      id: "lab15-q1-choked-plateau",
      title: "Why Mass Flow Stops Climbing Once Choked",
      question:
        "Once a converging-diverging nozzle throat reaches Ma = 1, why does lowering exit back-pressure pb/p₀₁ from 0.70 down to 0.20 NOT increase mass flow ṁ?",
      options: [
        "Because air density drops to zero instantaneously at pb/p₀₁ = 0.70",
        "Because sonic throat speed blocks downstream pressure drops from traveling upstream to pull extra mass through A*",
        "Because static enthalpy h becomes negative inside the diverging cone",
        "Because rotor blade speed U automatically brakes mass flow"
      ],
      correctIndex: 1,
      hint: "Think about how fast pressure warnings can travel against gas already moving at Mach 1 inside the throat.",
      explanation:
        "Pressure disturbances propagate at the speed of sound a. When throat gas speed reaches u = a (Ma = 1), exit pressure drops cannot travel upstream past the throat, so inlet flow and mass flow lock onto ṁ_max determined solely by p₀₁, T₀₁, and A*.",
      presetPatch: { mode: "nozzle", pbRatio: 0.50, exitAreaRatio: 2.2, t01K: 900, bladeSpeedU: 260 },
      visibleLayers: ["nozzle", "plateau"],
      hudIndices: [0, 1]
    },
    {
      id: "lab15-q2-shock-motion",
      title: "Moving the Normal Shock With Back-Pressure",
      question:
        "A standing normal shock sits halfway down the diverging section at x/L = 0.65. What happens when you slowly lower exit back-pressure pb/p₀₁?",
      options: [
        "The shock marches upstream into the converging inlet",
        "The shock disappears and mass flow reverses backward",
        "The shock marches downstream into a wider area ratio (stronger pre-shock Ma₁) until it exits the nozzle",
        "The shock stays frozen at x/L = 0.65 for all back-pressures"
      ],
      correctIndex: 2,
      hint: "Lower exit pressure requires less post-shock subsonic pressure rise, allowing supersonic expansion to continue farther down the duct.",
      explanation:
        "Between the upper and lower critical exit pressures, lowering pb lets the flow expand to a wider area ratio (higher Ma₁) before snapping through a stronger shock so downstream subsonic recovery still lands at p_e = p_b.",
      presetPatch: { mode: "nozzle", pbRatio: 0.64, exitAreaRatio: 2.2, t01K: 900, bladeSpeedU: 260 },
      visibleLayers: ["nozzle", "axial"],
      hudIndices: [0, 2]
    },
    {
      id: "lab15-q3-entropy-sign",
      title: "Adiabatic Shock Enthalpy vs Entropy",
      question:
        "Across an insulated normal shock wave, which thermodynamic pair accurately describes total enthalpy h₀ and specific entropy s?",
      options: [
        "h₀ drops sharply while s stays exactly zero",
        "Both h₀ and s decrease by half",
        "h₀ rises above inlet h₀₁ while s decreases",
        "h₀ stays conserved (constant) while s jumps strictly upward (Δs = −R ln(p₀₂/p₀₁) > 0)"
      ],
      correctIndex: 3,
      hint: "No heat crosses the thin shock front (adiabatic), yet p₀₂ < p₀₁ is strictly less than 1.",
      explanation:
        "With zero heat transfer or shaft work across a stationary normal shock, First-Law energy keeps h₀ = c_p T₀ unchanged. Meanwhile, Second-Law irreversibility destroys stagnation pressure (p₀₂/p₀₁ < 1), making Δs = −R ln(p₀₂/p₀₁) strictly positive.",
      presetPatch: { mode: "nozzle", pbRatio: 0.60, exitAreaRatio: 2.2, t01K: 900, bladeSpeedU: 260 },
      visibleLayers: ["nozzle", "axial", "mollier"],
      hudIndices: [3]
    },
    {
      id: "lab15-q4-velocity-triangle",
      title: "Reading the Euler Velocity Triangle",
      question:
        "In a VKI-LS59 rotor blade row moving sideways at speed U, which vector sum connects absolute gas velocity V and blade-relative gas velocity W?",
      options: [
        "V = W + U (absolute velocity equals relative velocity plus blade motion)",
        "V = W × U (cross product sets exit angle α₂)",
        "W = V + U (relative velocity adds blade speed forward)",
        "U = V + W (blade speed equals the sum of gas velocities)"
      ],
      correctIndex: 0,
      hint: "Imagine walking at velocity W inside a moving train traveling at velocity U: what is your speed seen from the ground?",
      explanation:
        "Just like walking inside a moving train, the gas velocity seen by the stationary ground frame (V) equals the gas velocity seen riding on the blade (W) plus the blade's own velocity (U): V = W + U.",
      presetPatch: { mode: "euler", pbRatio: 0.52, exitAreaRatio: 1.9, t01K: 950, bladeSpeedU: 280 },
      visibleLayers: ["euler", "plateau"],
      hudIndices: [1, 4]
    },
    {
      id: "lab15-q5-euler-work",
      title: "Why Six KPIs Matter Beyond Field RMSE",
      question:
        "According to Euler's turbomachinery equation Power = ṁ U (V_θ1 − V_θ2), why can a turbine stage model with low local pressure RMSE still mispredict shaft power badly?",
      options: [
        "Because shaft power depends only on inlet temperature T₀₁ and ignores flow speed",
        "Because tiny errors in exit flow angle α₂ or mass flow Q shift tangential whirl turning (V_θ1 − V_θ2) and integrated power directly",
        "Because pressure RMSE always equals zero inside choked nozzles",
        "Because Euler's equation only applies to stationary wind-tunnel plates"
      ],
      correctIndex: 1,
      hint: "Notice which quantities multiply together inside Power = ṁ U (V_θ1 − V_θ2).",
      explanation:
        "Integrated engineering quantities like shaft power and efficiency η_is depend delicately on mass flow balance Q and exit turning angle α₂ across the blade trailing edge. Even small systematic biases in predicted wake angles compound into big errors in turbine power and efficiency.",
      presetPatch: { mode: "euler", pbRatio: 0.50, exitAreaRatio: 2.2, t01K: 900, bladeSpeedU: 260 },
      visibleLayers: ["euler", "plateau"],
      hudIndices: [1, 4]
    }
  ],
  diveDeeper: [
    {
      id: "area-mach-shock-math",
      title: "Quasi-1D Area-Mach & Rankine-Hugoniot Matching",
      category: "theory",
      formula:
        "\\dot{m}_{\\max} = \\frac{p_{01} A^*}{\\sqrt{T_{01}}}\\sqrt{\\frac{\\gamma}{R}}\\left(\\frac{2}{\\gamma+1}\\right)^{\\frac{\\gamma+1}{2(\\gamma-1)}}, \\qquad \\frac{A^*_2}{A^*_1} = \\frac{p_{01}}{p_{02}}",
      markdown:
        "Because mass flow and stagnation temperature are conserved across an adiabatic normal shock, the effective sonic throat shifts from $A^*_1$ to $A^*_2 = A^*_1 (p_{01}/p_{02})$ [@anderson2010]. Root-finding $A_s$ so that downstream isentropic subsonic diffusion at $A_e / A^*_2$ equals $p_b/p_{01}$ yields the exact shock position $x_{\\text{shock}}$.",
      citations: ["anderson2010", "ferziger2020"]
    },
    {
      id: "mollier-second-law",
      title: "Mollier (h, s) Thermodynamics & Shock Loss",
      category: "theory",
      formula:
        "h = c_p T, \\qquad \\Delta s = s_2 - s_1 = -R\\ln\\!\\left(\\frac{p_{02}}{p_{01}}\\right) \\ge 0",
      markdown:
        "In turbomachinery design, the **Mollier enthalpy-entropy chart** separates reversible aerodynamic expansion (vertical lines) from irreversible shock and profile losses (rightward shifts $\\Delta s > 0$) [@dixon2014turbo]. Higher pre-shock Mach numbers cause cubic entropy growth, severely penalizing stage isentropic efficiency $\\eta_{is}$.",
      citations: ["dixon2014turbo"]
    },
    {
      id: "vki-ls59-surrogates",
      title: "VKI-LS59 Turbomachinery KPIs for Neural Surrogates",
      category: "systems",
      formula:
        "\\text{Power} = \\dot{m}\\,U\\,(V_{\\theta 1} - V_{\\theta 2}), \\qquad \\eta_{is} = \\frac{h_{01} - h_{02}}{h_{01} - h_{02,is}}",
      markdown:
        "Evaluating neural CFD surrogates like `GeoTransolver` [@geotransolver2025] on field RMSE alone can mask catastrophic errors in integrated engineering quantities. Tracking the 6 **VKI-LS59** KPIs (`Q`, `power`, `Pr`, `Tr`, `eth_is`, `angle_out`) ensures conservation of mass, Euler work, and exit flow turning.",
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
    const { topBox, botBox } = splitPanels(outer);
    const topInner = innerFromPanel(topBox, outer.fullW, outer.fullH);
    const { nozzle, kpis } = getThermoState(state.sim, state.params);
    const mode = String(state.params.mode ?? "nozzle");

    if (mode === "euler") {
      const botInner = innerFromPanel(botBox, outer.fullW, outer.fullH);
      const padL = 48;
      const padR = 20;
      const padT = 16;
      const padB = 24;
      const pw = botInner.w - padL - padR;
      const ph = botInner.h - padT - padB;
      const px = botInner.x + padL + ((1.0 - clamp(nozzle.pbRatio, 0.05, 1.0)) / 0.95) * pw;
      const py = botInner.y + padT + ph - (nozzle.mDot / Math.max(1e-4, nozzle.mDotChoked * 1.12)) * ph;

      const tri = kpis.inletTriangle;
      const cx = topInner.x + topInner.w * 0.27;
      const topY = topInner.y + 6;
      const scale = Math.min(topInner.h * 0.48, 96) / Math.max(250, tri.Vx, Math.abs(tri.Vtheta), tri.U);
      const ox = cx - tri.Vtheta * scale * 0.35;
      const oy = topY + 24;
      const vxEndX = ox + tri.Vtheta * scale;
      const vxEndY = oy + tri.Vx * scale;
      const wEndX = vxEndX - tri.U * scale;

      const eulerHandles: DragHandle[] = [
        {
          id: "bladeU",
          x: clamp(wEndX, topInner.x + 14, topInner.x + topInner.w - 14),
          y: clamp(vxEndY, topInner.y + 14, topInner.y + topInner.h - 22),
          radius: 8,
          label: `U=${Math.round(tri.U)} m/s`
        },
        {
          id: "pb",
          x: clamp(px, botInner.x + padL, botInner.x + padL + pw),
          y: clamp(py, botInner.y + padT, botInner.y + padT + ph),
          radius: 8,
          label: `pb/p₀₁=${nozzle.pbRatio.toFixed(2)}`
        }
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
    const pbY = lerp(topInner.y + topInner.h - 14, topInner.y + 14, (nozzle.pbRatio - 0.05) / 0.91);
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
    const { topBox, botBox } = splitPanels(outer);
    const mode = String(ctx.params.mode ?? "nozzle");

    if (mode === "euler") {
      if (handleId === "pb") {
        const botInner = innerFromPanel(botBox, outer.fullW, outer.fullH);
        const padL = 48;
        const padR = 20;
        const pw = botInner.w - padL - padR;
        const frac = clamp((ctx.x - (botInner.x + padL)) / pw, 0, 1);
        sim.pbOverride = clamp(1.0 - frac * 0.95, 0.05, 0.96);
        return;
      }
      if (handleId === "bladeU") {
        const topInner = innerFromPanel(topBox, outer.fullW, outer.fullH);
        const { kpis } = getThermoState(sim, ctx.params);
        const tri = kpis.inletTriangle;
        const cx = topInner.x + topInner.w * 0.27;
        const scale = Math.min(topInner.h * 0.48, 96) / Math.max(250, tri.Vx, Math.abs(tri.Vtheta), tri.U);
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
      sim.pbOverride = clamp(0.05 + t * 0.91, 0.05, 0.96);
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
    const { topBox, botBox } = splitPanels(outer);
    const { nozzle, kpis } = getThermoState(state.sim, state.params);
    const reg = regimeLabel(nozzle.regime);
    const mode = String(state.params.mode ?? "nozzle");
    const t01K = clamp(Number(state.params.t01K ?? 900), 450, 1400);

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
        "VKI-LS59 Euler Turbomachinery Velocity Triangles (V = W + U)",
        `Q=${kpis.Q.toFixed(3)} kg/s · Power=${kpis.power.toFixed(1)} kW · η_is=${(kpis.eth_is * 100).toFixed(1)}%`,
        PALETTE.purple
      );

      ctx.save();
      ctx.beginPath();
      ctx.rect(topInner.x, topInner.y, topInner.w, topInner.h);
      ctx.clip();

      const drawTriangle = (
        cx: number,
        topY: number,
        title: string,
        tri: VkiLs59Kpis["inletTriangle"],
        accent: string
      ) => {
        const scale = Math.min(topInner.h * 0.48, 96) / Math.max(250, tri.Vx, Math.abs(tri.Vtheta), tri.U);
        const ax = topY + 24;
        const ox = cx - tri.Vtheta * scale * 0.35;
        const oy = ax;

        const vxEndX = ox + tri.Vtheta * scale;
        const vxEndY = oy + tri.Vx * scale;
        const wEndX = vxEndX - tri.U * scale;
        const wEndY = vxEndY;

        drawPillLabel(ctx, title, cx, topY + 8, { color: accent, border: `${accent}55` });
        drawArrow(ctx, ox, oy, vxEndX, vxEndY, { color: PALETTE.blue, lineWidth: 2.3 });
        drawArrow(ctx, ox, oy, wEndX, wEndY, { color: PALETTE.orange, lineWidth: 2.1 });
        drawArrow(ctx, wEndX, wEndY, vxEndX, vxEndY, { color: PALETTE.green, lineWidth: 2.1 });

        drawPillLabel(ctx, `V=${Math.round(tri.V)}`, 0.5 * (ox + vxEndX) + 18, 0.5 * (oy + vxEndY) - 6, {
          color: PALETTE.blue,
          border: PALETTE.line
        });
        drawPillLabel(ctx, `W=${Math.round(tri.W)}`, 0.5 * (ox + wEndX) - 22, 0.5 * (oy + wEndY) + 6, {
          color: PALETTE.orange,
          border: PALETTE.line
        });
        drawPillLabel(ctx, `U=${Math.round(tri.U)}`, 0.5 * (wEndX + vxEndX), vxEndY + 14, {
          color: PALETTE.green,
          border: PALETTE.line
        });
      };

      drawTriangle(
        topInner.x + topInner.w * 0.27,
        topInner.y + 6,
        `Stator Exit (α₁=${kpis.inletTriangle.alphaDeg.toFixed(0)}°)`,
        kpis.inletTriangle,
        PALETTE.blue
      );
      drawTriangle(
        topInner.x + topInner.w * 0.72,
        topInner.y + 6,
        `Rotor Exit (α₂=${kpis.angle_out.toFixed(1)}°)`,
        kpis.outletTriangle,
        PALETTE.purple
      );

      if (topInner.w < 500) {
        drawPillLabel(
          ctx,
          `Q=${kpis.Q.toFixed(2)}kg/s · P=${kpis.power.toFixed(0)}kW · Pr=${kpis.Pr.toFixed(2)}`,
          topInner.cx,
          topInner.y + topInner.h - 24,
          { color: PALETTE.ink, border: PALETTE.line, bounds: { x: topInner.x + 4, w: topInner.w - 8 } }
        );
        drawPillLabel(
          ctx,
          `Tr=${kpis.Tr.toFixed(2)} · η_is=${(kpis.eth_is * 100).toFixed(1)}% · α₂=${kpis.angle_out.toFixed(1)}°`,
          topInner.cx,
          topInner.y + topInner.h - 8,
          { color: PALETTE.ink, border: PALETTE.line, bounds: { x: topInner.x + 4, w: topInner.w - 8 } }
        );
      } else {
        const kpiStrip = `KPIs: Q=${kpis.Q.toFixed(2)}kg/s · Power=${kpis.power.toFixed(0)}kW · Pr=${kpis.Pr.toFixed(2)} · Tr=${kpis.Tr.toFixed(2)} · η_is=${(kpis.eth_is * 100).toFixed(1)}% · α₂=${kpis.angle_out.toFixed(1)}°`;
        drawPillLabel(ctx, kpiStrip, topInner.cx, topInner.y + topInner.h - 10, {
          color: PALETTE.ink,
          border: PALETTE.line,
          bounds: { x: topInner.x + 4, w: topInner.w - 8 }
        });
      }

      ctx.restore();

      drawChokedPlateauPanel(ctx, botBox, nozzle, kpis, t01K, reg.color, true);

      const handles = lab15TurbomachineryChoking.getHandles!(safe, state);
      for (const h of handles) {
        drawDragHandle(ctx, h, {
          hovered: state.hoveredHandle === h.id,
          active: state.activeHandle === h.id,
          accent: h.id === "bladeU" ? PALETTE.green : reg.color
        });
      }
      return;
    }

    // ========================================================================
    // MODE A: QUASI-1D CONVERGING-DIVERGING NOZZLE + PROGRESSIVE BOTTOM PANELS
    // ========================================================================
    const showAxial = hasLayer(state, "axial");
    const showMollier = hasLayer(state, "mollier");
    const showPlateau = hasLayer(state, "plateau") && !showAxial;

    const topInner = drawPanelFrame(
      ctx,
      topBox.x,
      topBox.y,
      topBox.w,
      topBox.h,
      "Quasi-1D Converging-Diverging Nozzle: Area-Mach & Normal Shock",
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
    drawPillLabel(ctx, nozzle.choked ? "Throat Ma=1" : "Throat", throatX, topInner.y + 14, {
      color: nozzle.choked ? PALETTE.orange : PALETTE.blue,
      border: PALETTE.line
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

    // Probe vertical dashed line + readout
    const pIdx = clamp(Math.round(state.sim.probeNx * (nozzle.nx.length - 1)), 0, nozzle.nx.length - 1);
    const probeX = nozX0 + state.sim.probeNx * nozW;
    drawDashedLeader(ctx, probeX, topInner.cy - 22, probeX, topInner.cy + 22, PALETTE.purple);
    drawPillLabel(
      ctx,
      `Ma=${nozzle.mach[pIdx].toFixed(2)} · p/p₀₁=${nozzle.pOverP01[pIdx].toFixed(2)}`,
      nozX0 + 8,
      topInner.y + topInner.h - 14,
      { align: "left", color: PALETTE.purple, border: `${PALETTE.purple}55` }
    );

    ctx.restore();

    // ========================================================================
    // BOTTOM PANEL(S): Step 1 Plateau OR Step 2 Axial OR Step 3/Sandbox Split
    // ========================================================================
    if (showPlateau) {
      drawChokedPlateauPanel(ctx, botBox, nozzle, kpis, t01K, reg.color, false);
    } else if (showAxial) {
      const stackBot = showMollier && botBox.w < 520;
      const leftBox = showMollier
        ? stackBot
          ? { x: botBox.x, y: botBox.y, w: botBox.w, h: Math.floor((botBox.h - 10) * 0.56) }
          : { x: botBox.x, y: botBox.y, w: Math.floor((botBox.w - 12) * 0.5), h: botBox.h }
        : botBox;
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

      const lpL = 32;
      const lpR = 12;
      const lpT = 12;
      const lpB = 20;
      const lpw = leftInner.w - lpL - lpR;
      const lph = leftInner.h - lpT - lpB;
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

      drawPillLabel(ctx, "Ma(x)", leftInner.x + lpL + 6, leftInner.y + lpT + 8, {
        align: "left",
        color: PALETTE.orange,
        border: `${PALETTE.orange}55`
      });
      drawPillLabel(ctx, "p/p₀₁", leftInner.x + lpL + lpw - 4, leftInner.y + lpT + 8, {
        align: "right",
        color: PALETTE.green,
        border: `${PALETTE.green}55`
      });
      ctx.restore();

      if (showMollier) {
        const rightBox = stackBot
          ? { x: botBox.x, y: botBox.y + leftBox.h + 10, w: botBox.w, h: botBox.h - leftBox.h - 10 }
          : { x: botBox.x + leftBox.w + 12, y: botBox.y, w: botBox.w - leftBox.w - 12, h: botBox.h };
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

        const rpL = 40;
        const rpR = 14;
        const rpT = 14;
        const rpB = 20;
        const rpw = rightInner.w - rpL - rpR;
        const rph = rightInner.h - rpT - rpB;

        const sMax = Math.max(80, nozzle.deltaS * 1.35);
        const hMin = nozzle.h0Jkg * 0.42;
        const hMax = nozzle.h0Jkg * 1.05;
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

        drawPillLabel(ctx, `h₀ = ${(nozzle.h0Jkg / 1000).toFixed(0)} kJ/kg`, rightInner.x + rpL + rpw - 4, yH0 + 11, {
          align: "right",
          color: PALETTE.slate,
          border: PALETTE.line
        });

        ctx.font = "500 9.5px ui-monospace, monospace";
        ctx.fillStyle = PALETTE.sub;
        ctx.textAlign = "center";
        ctx.fillText("s = 0", rxOfS(0), rightInner.y + rightInner.h - 5);
        ctx.fillText(`${Math.round(sMax)} J/kgK`, rightInner.x + rpL + rpw - 18, rightInner.y + rightInner.h - 5);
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
        labelOffsetY: flipBelow ? 22 : -22
      });
    }
  },
  Inspector: Lab15Inspector
};
