import React from "react";
import type {
  DragHandle,
  HudMetric,
  LabDefinition,
  LabInspectorProps,
  LabParams,
  PointerCtx,
  SafeRect
} from "../../types/lab";
import {
  PALETTE,
  clamp,
  computeResponsiveTwoPanels,
  drawArrow,
  drawBadge,
  drawDragHandle,
  drawPanelFrame,
  drawPillLabel,
  drawRoundedBox,
  hasLayer,
  isHandleFocused
} from "../../components/canvasPrimitives";
import {
  DEFAULT_TACTILE_INDENTER_RADIUS_M,
  computeCattaneoMindlin,
  computeGelSightImageAndMarkers,
  computeHertzContact,
  evaluateSlipModalities,
  simulateSlipRamp,
  type GelSightSampleGrid
} from "../../sim/manipulatorTactile";

export interface TactileSimState {
  fn: number;
  ft: number;
  stictionNm: number;
  lastParamFn: number;
  lastParamFt: number;
  lastParamStiction: number;
  rampHoldTimer: number;
  // Cached GelSight grid keyed on (fn, E*)
  cachedKey: string;
  cachedGrid: GelSightSampleGrid | null;
  layoutMode: "gelsight" | "two" | "full";
  fnTrackTop: number;
  fnTrackBot: number;
}

function syncTactileState(sim: TactileSimState, params: LabParams) {
  const pFn = Number(params.normalForceN ?? 6.0);
  const pFt = Number(params.tangentialForceN ?? 1.6);
  const pStic = Number(params.stictionTorqueNm ?? 1.6);

  if (Math.abs(pFn - sim.lastParamFn) > 1e-6) {
    sim.fn = pFn;
    sim.lastParamFn = pFn;
  }
  if (Math.abs(pFt - sim.lastParamFt) > 1e-6) {
    sim.ft = pFt;
    sim.lastParamFt = pFt;
  }
  if (Math.abs(pStic - sim.lastParamStiction) > 1e-6) {
    sim.stictionNm = pStic;
    sim.lastParamStiction = pStic;
  }

  const mu = Number(params.frictionMu ?? 0.45);
  const modulusPa = Number(params.elastomerModulusKpa ?? 420) * 1000;
  return { fn: sim.fn, ft: sim.ft, mu, modulusPa, stictionNm: sim.stictionNm };
}

function evaluateTactile(sim: TactileSimState, params: LabParams) {
  const { fn, ft, mu, modulusPa, stictionNm } = syncTactileState(sim, params);
  const hertz = computeHertzContact({
    normalForceN: fn,
    radiusM: DEFAULT_TACTILE_INDENTER_RADIUS_M,
    effectiveModulusPa: modulusPa
  });
  const cm = computeCattaneoMindlin({
    normalForceN: fn,
    tangentialForceN: ft,
    frictionMu: mu,
    contactRadiusM: hertz.contactRadiusM,
    peakPressurePa: hertz.peakPressurePa
  });
  const mod = evaluateSlipModalities(hertz, cm, ft, stictionNm);
  const ramp = simulateSlipRamp(
    fn,
    mu,
    stictionNm,
    DEFAULT_TACTILE_INDENTER_RADIUS_M,
    modulusPa
  );
  return { fn, ft, mu, modulusPa, stictionNm, hertz, cm, mod, ramp };
}

function getLayout(
  safe: SafeRect,
  state?: { mode?: "guided" | "sandbox"; visibleLayers?: string[] }
) {
  const pad = safe.w < 460 || safe.h < 340 ? 8 : 16;
  const headerH = safe.h < 180 ? 22 : 34;
  const innerPad = safe.h < 180 || safe.w < 460 ? 10 : 12;
  const innerX = safe.x + pad + innerPad;
  const innerY = safe.y + pad + headerH;
  const innerW = Math.max(140, safe.w - pad * 2 - innerPad * 2);
  const innerH = Math.max(120, safe.h - pad * 2 - headerH - innerPad);
  const innerRect: SafeRect = {
    x: innerX,
    y: innerY,
    w: innerW,
    h: innerH,
    cx: innerX + innerW * 0.5,
    cy: innerY + innerH * 0.5,
    fullW: safe.w - pad * 2,
    fullH: safe.h - pad * 2
  };

  const showHertz = state ? hasLayer(state, "hertz") : true;
  const showRace = state ? hasLayer(state, "race") : true;
  const layoutMode: "gelsight" | "two" | "full" =
    !showHertz && !showRace ? "gelsight" : !showRace ? "two" : "full";
  const stacked = safe.w < 560 || safe.w < safe.h * 0.95;

  if (layoutMode === "gelsight") {
    const gap = stacked ? 10 : 20;
    const maxPadH = Math.max(72, innerH - 46);
    const padSize = stacked
      ? clamp(Math.min(innerW * 0.54, maxPadH), 84, 210)
      : clamp(Math.min(innerW * 0.56, innerH - 64), 140, 310);
    const gaugeW = stacked
      ? Math.max(84, innerW - padSize - gap)
      : clamp(innerW * 0.24, 118, 178);
    const totalW = padSize + gap + gaugeW;
    const groupX = innerX + Math.max(0, (innerW - totalW) * 0.5);
    const padX = groupX;
    const padY = innerY + Math.max(20, (innerH - padSize - 24) * 0.5);
    const fnGaugeX = padX + padSize + gap;
    const fnTrackX = fnGaugeX + gaugeW * 0.5;
    const fnTrackTop = padY + 32;
    const fnTrackBot = padY + padSize - 24;

    return {
      pad,
      layoutMode,
      stacked,
      sideInfoPad: false,
      innerX,
      innerY,
      innerW,
      innerH,
      gelBox: { x: padX - 6, y: innerY, w: padSize + 12, h: innerH },
      leftW: padSize,
      padSize,
      padX,
      padY,
      fnGaugeX,
      gaugeW,
      fnTrackX,
      fnTrackTop,
      fnTrackBot,
      rightX: fnGaugeX,
      rightW: gaugeW,
      hertzY: innerY,
      topH: innerH,
      botY: innerY + innerH,
      botH: 0,
      forceOriginX: fnTrackX,
      forceOriginY: fnTrackBot,
      barX: fnGaugeX,
      barW: gaugeW,
      gelSightBarY: innerY,
      stictionBarY: innerY,
      rgbBarY: innerY
    };
  }

  if (stacked) {
    const gap = 8;
    const twoSplit = computeResponsiveTwoPanels(innerRect, true, true, {
      pad: 0,
      gap,
      topFrac: layoutMode === "two" ? 0.48 : 0.34,
      minSideBySideW: 99999
    });
    const gelBox = twoSplit.left;
    const rightArea = twoSplit.right;
    const sideInfoPad = gelBox.w > gelBox.h * 1.35;
    const padSize = sideInfoPad
      ? clamp(Math.min(gelBox.h - 12, gelBox.w * 0.44), 60, 150)
      : clamp(Math.min(gelBox.w * 0.46, gelBox.h - 38), 64, 165);
    const padX = sideInfoPad
      ? gelBox.x + 8
      : gelBox.x + (gelBox.w - padSize) * 0.5;
    const padY = sideInfoPad
      ? gelBox.y + (gelBox.h - padSize) * 0.5
      : gelBox.y + Math.max(18, (gelBox.h - padSize) * 0.5);

    const rightSub = computeResponsiveTwoPanels(
      { ...rightArea, cx: rightArea.x + rightArea.w * 0.5, cy: rightArea.y + rightArea.h * 0.5, fullW: rightArea.w, fullH: rightArea.h },
      true,
      layoutMode === "full",
      { pad: 0, gap, topFrac: 0.50, minSideBySideW: 99999 }
    );
    const hertzBox = rightSub.left;
    const raceBox = rightSub.right;

    const forceOriginX = hertzBox.x + hertzBox.w * 0.5;
    const forceOriginY = hertzBox.y + hertzBox.h * 0.54;
    const barLabelW = innerW < 340 ? 68 : 88;
    const barX = raceBox.x + barLabelW;
    const barW = Math.max(54, raceBox.w - barLabelW - 10);
    const rowStart = raceBox.y + 22;
    const availRaceH = Math.max(48, raceBox.h - 24);
    const rowGap = clamp(availRaceH / 3, 16, 28);
    const gelSightBarY = rowStart;
    const stictionBarY = gelSightBarY + rowGap;
    const rgbBarY = stictionBarY + rowGap;

    return {
      pad,
      layoutMode,
      stacked,
      sideInfoPad,
      innerX,
      innerY,
      innerW,
      innerH,
      gelBox,
      leftW: innerW,
      padSize,
      padX,
      padY,
      fnGaugeX: innerX,
      gaugeW: innerW,
      fnTrackX: forceOriginX,
      fnTrackTop: hertzBox.y + 18,
      fnTrackBot: forceOriginY - 6,
      rightX: hertzBox.x,
      rightW: hertzBox.w,
      hertzY: hertzBox.y,
      topH: hertzBox.h,
      botY: raceBox.y,
      botH: raceBox.h,
      forceOriginX,
      forceOriginY,
      barX,
      barW,
      gelSightBarY,
      stictionBarY,
      rgbBarY
    };
  }

  const cols = computeResponsiveTwoPanels(innerRect, true, true, {
    pad: 0,
    gap: 12,
    leftFrac: 0.45,
    minSideBySideW: 400
  });
  const gelBox = cols.left;
  const rightArea = cols.right;

  const padSize = clamp(Math.min(gelBox.w - 14, gelBox.h - 68), 110, 290);
  const padX = gelBox.x + (gelBox.w - padSize) * 0.5;
  const padY = gelBox.y + Math.max(22, (gelBox.h - padSize - 26) * 0.5);

  const rightSub = computeResponsiveTwoPanels(
    { ...rightArea, cx: rightArea.x + rightArea.w * 0.5, cy: rightArea.y + rightArea.h * 0.5, fullW: rightArea.w, fullH: rightArea.h },
    true,
    layoutMode === "full",
    { pad: 0, gap: 12, topFrac: 0.52, minSideBySideW: 99999 }
  );
  const hertzBox = rightSub.left;
  const raceBox = rightSub.right;

  const forceOriginX = hertzBox.x + hertzBox.w * 0.5;
  const forceOriginY = hertzBox.y + (layoutMode === "two" ? hertzBox.h * 0.54 : hertzBox.h * 0.44);

  const barX = raceBox.x + 92;
  const barW = Math.max(60, raceBox.w - 106);
  const rowGap = clamp((Math.max(raceBox.h, 80) - 34) / 3, 24, 42);
  const gelSightBarY = raceBox.y + 26;
  const stictionBarY = gelSightBarY + rowGap;
  const rgbBarY = stictionBarY + rowGap;

  return {
    pad,
    layoutMode,
    stacked,
    sideInfoPad: false,
    innerX,
    innerY,
    innerW,
    innerH,
    gelBox,
    leftW: gelBox.w,
    padSize,
    padX,
    padY,
    fnGaugeX: hertzBox.x,
    gaugeW: hertzBox.w,
    fnTrackX: forceOriginX,
    fnTrackTop: hertzBox.y + 24,
    fnTrackBot: forceOriginY - 8,
    rightX: hertzBox.x,
    rightW: hertzBox.w,
    hertzY: hertzBox.y,
    topH: hertzBox.h,
    botY: raceBox.y,
    botH: raceBox.h,
    forceOriginX,
    forceOriginY,
    barX,
    barW,
    gelSightBarY,
    stictionBarY,
    rgbBarY
  };
}

const TactileInspector: React.FC<LabInspectorProps<TactileSimState>> = ({ sim, params }) => {
  const { fn, ft, mu, hertz, cm, mod, ramp } = evaluateTactile(sim, params);
  const W = 276;
  const H = 144;
  const padL = 34;
  const padR = 12;
  const padT = 16;
  const padB = 24;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;
  const maxUtil = 1.25;

  const toX = (u: number) => padL + (clamp(u, 0, maxUtil) / maxUtil) * plotW;
  const toY = (v: number) => padT + plotH - clamp(v, 0, 1) * plotH;

  const tactilePath = ramp.samples
    .map((s, i) => `${i === 0 ? "M" : "L"} ${toX(s.utilization).toFixed(1)} ${toY(s.tactileSignal).toFixed(1)}`)
    .join(" ");
  const currentPath = ramp.samples
    .map((s, i) => `${i === 0 ? "M" : "L"} ${toX(s.utilization).toFixed(1)} ${toY(s.currentObserverSignal).toFixed(1)}`)
    .join(" ");

  const grossX = toX(1.0);
  const warnX = toX(ramp.tactileDetectFtN / ramp.grossSlipFtN);
  const nowX = toX(cm.tractionUtilization);

  return React.createElement(
    "div",
    { style: { display: "flex", flexDirection: "column", gap: "9px" } },
    React.createElement(
      "div",
      { style: { fontSize: "11px", fontWeight: 600, color: PALETTE.sub } },
      "Incipient Slip Lead: GelSight vs Motor Current I_m"
    ),
    React.createElement(
      "svg",
      {
        viewBox: `0 0 ${W} ${H}`,
        style: {
          width: "100%",
          height: "auto",
          background: "#f8fafc",
          borderRadius: "10px",
          border: `1px solid ${PALETTE.line}`
        }
      },
      // Gross slip vertical marker (F_t = mu F_n)
      React.createElement("line", {
        x1: grossX,
        y1: padT,
        x2: grossX,
        y2: padT + plotH,
        stroke: PALETTE.red,
        strokeWidth: 1.3,
        strokeDasharray: "4 3"
      }),
      // Early tactile detection marker
      React.createElement("line", {
        x1: warnX,
        y1: padT,
        x2: warnX,
        y2: padT + plotH,
        stroke: PALETTE.green,
        strokeWidth: 1.3,
        strokeDasharray: "3 3"
      }),
      // Current F_t / (mu F_n) marker
      React.createElement("line", {
        x1: nowX,
        y1: padT,
        x2: nowX,
        y2: padT + plotH,
        stroke: PALETTE.ink,
        strokeWidth: 1.6
      }),
      // Axes
      React.createElement("line", {
        x1: padL,
        y1: padT,
        x2: padL,
        y2: padT + plotH,
        stroke: PALETTE.mute,
        strokeWidth: 1
      }),
      React.createElement("line", {
        x1: padL,
        y1: padT + plotH,
        x2: W - padR,
        y2: padT + plotH,
        stroke: PALETTE.mute,
        strokeWidth: 1
      }),
      React.createElement(
        "text",
        {
          x: padL - 4,
          y: padT + 5,
          textAnchor: "end",
          fontSize: 8.5,
          fill: PALETTE.sub,
          fontFamily: "ui-monospace, monospace"
        },
        "1.0"
      ),
      React.createElement(
        "text",
        {
          x: padL - 4,
          y: padT + plotH * 0.5 + 3,
          textAnchor: "end",
          fontSize: 8.5,
          fill: PALETTE.sub,
          fontFamily: "ui-monospace, monospace"
        },
        "0.5"
      ),
      React.createElement(
        "text",
        {
          x: padL - 4,
          y: padT + plotH + 2,
          textAnchor: "end",
          fontSize: 8.5,
          fill: PALETTE.sub,
          fontFamily: "ui-monospace, monospace"
        },
        "0"
      ),
      React.createElement("path", {
        d: tactilePath,
        fill: "none",
        stroke: PALETTE.green,
        strokeWidth: 2.3
      }),
      React.createElement("path", {
        d: currentPath,
        fill: "none",
        stroke: PALETTE.orange,
        strokeWidth: 2
      }),
      React.createElement(
        "text",
        { x: padL + 4, y: padT + 10, fontSize: 8.5, fontWeight: 700, fill: PALETTE.green },
        "GelSight Slip Ring 1-(c/a)²"
      ),
      React.createElement(
        "text",
        { x: padL + 4, y: padT + 22, fontSize: 8.5, fontWeight: 700, fill: PALETTE.orange },
        "Motor Current I_m (post-stiction)"
      ),
      React.createElement(
        "text",
        { x: grossX - 3, y: padT + 34, textAnchor: "end", fontSize: 8, fontWeight: 700, fill: PALETTE.red },
        "Gross Slip"
      ),
      React.createElement(
        "text",
        { x: padL, y: H - 7, fontSize: 8.5, fill: PALETTE.sub },
        "0"
      ),
      React.createElement(
        "text",
        { x: W - padR, y: H - 7, textAnchor: "end", fontSize: 8.5, fill: PALETTE.sub },
        "F_t / (μ F_n) = 1.25"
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
          fontFamily: "monospace"
        }
      },
      React.createElement(
        "div",
        {
          style: {
            padding: "6px 8px",
            borderRadius: "8px",
            background: "#f8fafc",
            border: `1px solid ${PALETTE.line}`
          }
        },
        `Tactile Warn: ${ramp.tactileDetectFtN.toFixed(2)} N`
      ),
      React.createElement(
        "div",
        {
          style: {
            padding: "6px 8px",
            borderRadius: "8px",
            background: "#f8fafc",
            border: `1px solid ${PALETTE.line}`
          }
        },
        `Gross Slip: ${(mu * fn).toFixed(2)} N`
      ),
      React.createElement(
        "div",
        {
          style: {
            padding: "6px 8px",
            borderRadius: "8px",
            background: "#f8fafc",
            border: `1px solid ${PALETTE.line}`
          }
        },
        `a=${hertz.contactRadiusMm.toFixed(2)}mm c=${cm.stickRadiusMm.toFixed(2)}mm`
      ),
      React.createElement(
        "div",
        {
          style: {
            padding: "6px 8px",
            borderRadius: "8px",
            background: mod.currentBuriedInStiction ? "#fff7ed" : "#f8fafc",
            border: `1px solid ${mod.currentBuriedInStiction ? PALETTE.orange : PALETTE.line}`
          }
        },
        `τ_load=${mod.loadTorqueNm.toFixed(2)} / τ_s=${mod.stictionDeadbandNm.toFixed(2)}`
      )
    )
  );
};

export const lab55TactileVisuotactileSlip: LabDefinition<TactileSimState> = {
  slug: "tactile-visuotactile-slip",
  code: "5.5",
  pillarId: "pillar5",
  title: "Visuotactile Sensors, Hertz Contact & Incipient Slip",
  shortTitle: "Tactile & Incipient Slip",
  subtitle:
    "Hertzian sphere-on-elastomer contact, Cattaneo-Mindlin partial-slip annulus, RGB photometric-stereo GelSight/DIGIT & Stribeck stiction limits.",
  tags: ["Physics Theory", "Robotics", "2026 Frontier"],
  previewKind: "tactile",
  controlsSummary: "Drag Force Vector (F_t, F_n) & Stiction τ_s · Tune μ, E*",
  landmarkPapers: ["yuan2017gelsight", "lambeta2020digit", "hogan1985", "fact2026"],
  hasTransport: true,
  defaultParams: {
    normalForceN: 6.0,
    tangentialForceN: 1.6,
    frictionMu: 0.45,
    elastomerModulusKpa: 420,
    stictionTorqueNm: 1.6,
    autoRamp: false
  },
  controls: [
    {
      kind: "slider",
      key: "normalForceN",
      label: "Normal Force F_n",
      min: 1.0,
      max: 15.0,
      step: 0.5,
      unit: "N"
    },
    {
      kind: "slider",
      key: "tangentialForceN",
      label: "Tangential Shear F_t",
      min: 0.0,
      max: 10.0,
      step: 0.1,
      unit: "N",
      visibleWhen: (p) => !Boolean(p.autoRamp)
    },
    {
      kind: "slider",
      key: "frictionMu",
      label: "Friction μ",
      min: 0.15,
      max: 0.85,
      step: 0.02
    },
    {
      kind: "slider",
      key: "elastomerModulusKpa",
      label: "Elastomer E*",
      min: 150,
      max: 1200,
      step: 25,
      unit: "kPa"
    },
    {
      kind: "slider",
      key: "stictionTorqueNm",
      label: "Gearbox Stiction τ_s",
      min: 0.2,
      max: 3.0,
      step: 0.1,
      unit: "N·m"
    },
    {
      kind: "toggle",
      key: "autoRamp",
      label: "Auto Shear Ramp"
    }
  ],
  presets: [
    {
      id: "pure-stick",
      label: "Pure Stick Preload",
      description:
        "High normal squeeze F_n=7 N with minimal shear F_t=0.15 N keeps the Cattaneo-Mindlin stick core c/a > 99%.",
      params: {
        normalForceN: 7.0,
        tangentialForceN: 0.15,
        frictionMu: 0.45,
        elastomerModulusKpa: 420,
        stictionTorqueNm: 1.6,
        autoRamp: false
      }
    },
    {
      id: "incipient-slip",
      label: "Incipient Slip Warning",
      description:
        "F_t=1.6 N reaches 59% of μF_n: the outer partial-slip annulus triggers GelSight early while motor current sits buried inside gearbox stiction.",
      params: {
        normalForceN: 6.0,
        tangentialForceN: 1.6,
        frictionMu: 0.45,
        elastomerModulusKpa: 420,
        stictionTorqueNm: 1.6,
        autoRamp: false
      }
    },
    {
      id: "delicate-stiction",
      label: "Delicate Grasp (Stiction Blind)",
      description:
        "Light F_n=2.0 N slips at F_t=0.8 N (τ_load=0.26 N·m ≪ τ_s=1.8 N·m), proving joint current observers cannot protect fragile objects.",
      params: {
        normalForceN: 2.0,
        tangentialForceN: 0.7,
        frictionMu: 0.4,
        elastomerModulusKpa: 420,
        stictionTorqueNm: 1.8,
        autoRamp: false
      }
    },
    {
      id: "gross-slip-drop",
      label: "Gross Slip & Object Drop",
      description:
        "Tangential shear exceeds μF_n: stick core collapses to c=0, full patch slips, and only now does occluded RGB detect object drop.",
      params: {
        normalForceN: 4.0,
        tangentialForceN: 2.2,
        frictionMu: 0.45,
        elastomerModulusKpa: 420,
        stictionTorqueNm: 1.6,
        autoRamp: false
      }
    }
  ],
  introPages: [
    {
      id: "intro-0-overview",
      kicker: "Big Picture",
      title: "Overview: Tactile & Incipient Slip",
      body: "Pick up a cold, wet drinking glass and your fingertips feel faint micro-skids along the outer edge of your skin long before the glass drops. In this lab, you will explore how optical tactile fingertips turn rubber dimples into 3D contact maps, why micro-slip always starts at the outer rim first, and why fingertip skin beats both joint motor current and occluded cameras in a live slip race.",
      callout: "Hertzian sphere-on-elastomer contact, Cattaneo-Mindlin partial-slip annulus, RGB photometric-stereo GelSight/DIGIT & Stribeck stiction limits.",
      camera: { scale: 1.01 }
    },
    {
      id: "intro-1-wet-glass",
      kicker: "Contact & Tactile Physics",
      title: "Why Robot Fingers Need Skin When Cameras Get Blocked",
      body: "On real robot grippers, overhead and wrist cameras are routinely blocked by the mug handle or the fingers right where contact occurs. That early rim micro-skid is **real physical contact mechanics**, not sensor noise. Without skin at the fingertip, a robot misses the warning completely.\n\nOn screen right now is the live camera view inside a **GelSight / DIGIT** visuotactile fingertip: a soft silicone elastomer pad dotted with painted tracking markers, paired with a vertical normal squeeze gauge $F_n$ (measured in newtons `N`). Because the camera sits directly behind the gel, it watches skin indentation and surface stretch even when outside cameras see nothing. Next, we see how three colored LEDs turn that dimple into 3D shape.",
      callout:
        "Optical fingertip skin senses contact and rim micro-slip directly at the finger even when external cameras are blocked.",
      presetPatch: {
        normalForceN: 6.0,
        tangentialForceN: 0.0,
        frictionMu: 0.45,
        elastomerModulusKpa: 420,
        stictionTorqueNm: 1.6,
        autoRamp: false
      },
      visibleLayers: ["gelsight"],
      focusHandles: [],
      hudIndices: [0, 1],
      autoPlay: false,
      camera: { scale: 1.08, nx: 0.46, ny: 0.50 }
    },
    {
      id: "intro-2-photometric-stereo",
      kicker: "Optical Tactile Sensing",
      title: "Turning 120° Colored LEDs Into 3D Dimple Shape",
      body: "Slide 1 introduced the soft silicone pad inside a GelSight or DIGIT fingertip. How does a single tiny camera hidden behind a slab of rubber measure exact 3D surface indentation without stereo lenses? Picture shining a red flashlight from the left, a green flashlight from the right, and a blue flashlight from above onto a small hill: each slope catches a unique color blend.\n\nInside the fingertip, three colored LEDs (Red, Green, and Blue) sit `120°` apart around the clear elastomer rim, shining sideways across a reflective metallic skin along unit directions $\\mathbf{l}_k$. Pixel brightness obeys $I_k = \\rho_k(\\mathbf{n}\\cdot\\mathbf{l}_k)$, where $\\rho_k$ is surface reflectance and $\\mathbf{n}$ is the local surface normal. Quick gut check: a flat spot perpendicular to an LED reflects its baseline neutral tint, while a steep dimple slope tilts directly toward one LED and lights up brightly in that color. Vision engineers call this **RGB photometric stereo**.\n\nLook at the tri-color shaded circle on screen: pixel color $(I_R, I_G, I_B)$ inverts directly into surface slopes, reconstructing 3D indentation depth $\\delta$ and contact patch radius $a$ (in millimeters) with micron precision. Next, we see how squeeze force and gel softness size that circular patch.",
      callout:
        "Directional 120° RGB lighting encodes surface slopes directly as pixel colors to reconstruct 3D contact shape and patch radius.",
      presetPatch: {
        normalForceN: 7.5,
        tangentialForceN: 0.0,
        frictionMu: 0.45,
        elastomerModulusKpa: 420,
        stictionTorqueNm: 1.6,
        autoRamp: false
      },
      visibleLayers: ["gelsight"],
      focusHandles: [],
      hudIndices: [1, 3],
      autoPlay: false,
      camera: { scale: 1.08, nx: 0.46, ny: 0.50 }
    },
    {
      id: "intro-3-hertz-patch",
      kicker: "Hertzian Mechanics",
      title: "How Squeeze Force and Gel Softness Size the Patch",
      body: "Slide 2 showed how colored shading reveals the circular contact dimple on screen. Now connect that visual circle to real solid mechanics. Press a curved object of radius $R$ with normal squeeze force $F_n$ into soft silicone whose stiffness is measured by its **effective elastic modulus** $E^*$ (in kilopascals `kPa`, where low $E^*$ feels like soft marshmallow and high $E^*$ feels like firm tire rubber).\n\nUnder **Hertzian contact mechanics**, the circular contact patch radius grows with squeeze force and shrinks with gel stiffness according to the cube-root law $a = (3 F_n R / (4 E^*))^{1/3}$. Quick gut check: at zero squeeze ($F_n = 0$), the patch radius is `0 mm`; doubling squeeze force widens radius by only $2^{1/3} \\approx 26\\%$, not `2x`. On screen, softening the gel ($E^*$ down to `250 kPa`) widens the dashed white contact circle while lowering peak center pressure $p_0$ (`kPa`). Next, we apply sideways pull to see where slip starts inside that patch.",
      callout:
        "Hertzian contact radius scales as the cube root of normal force divided by elastomer stiffness, widening the dimple as load rises or gel softens.",
      presetPatch: {
        normalForceN: 6.0,
        tangentialForceN: 0.0,
        frictionMu: 0.45,
        elastomerModulusKpa: 250,
        stictionTorqueNm: 1.6,
        autoRamp: false
      },
      visibleLayers: ["gelsight"],
      focusHandles: [],
      hudIndices: [1, 3],
      autoPlay: false,
      camera: { scale: 1.08, nx: 0.46, ny: 0.50 }
    },
    {
      id: "intro-4-pressure-and-rim-slip",
      kicker: "Partial Slip Warning",
      title: "Reading Pressure p(r), Shear Traction q(r), and Rim Micro-Slip",
      body: "Slide 3 pressed straight down onto the silicone fingertip. Now look at the new right-hand stress plot as sideways pull $F_t$ arrives. The blue dome $p(r) = p_0\\sqrt{1 - r^2/a^2}$ shows **normal contact pressure** at radial distance $r$ from the center. Quick gut check: pressure peaks at $p_0$ in the center ($r = 0$) and falls smoothly to `0` at the outer rim ($r = a$). Because local Coulomb grip equals $\\mu p(r)$, grip is strongest in the middle and vanishes completely at the edge.\n\nAs sideways pull $F_t$ builds, local shear traction $q(r)$ (purple curve) hits that weak friction ceiling $\\mu p(r)$ around the outer rim first. That real physical effect creates **Cattaneo-Mindlin partial slip**: an inner green **stick core** of radius $c = a(1 - |F_t|/(\\mu F_n))^{1/3}$ stays locked while an outer amber **partial-slip annulus** ($c < r \\le a$) begins micro-skidding. Quick gut check: at $F_t = 0$, $c = a$ (pure stick); as $|F_t| \\to \\mu F_n$, $c \\to 0$ (gross drop). The slip-ring area fraction $1 - (c/a)^2$ gives a graded early warning long before the glass drops. Next, we compare fingertip skin against arm motor current.",
      callout:
        "Because normal pressure p(r) falls to zero at the outer rim, shear hits the friction ceiling around the edge first while the center still sticks.",
      presetPatch: {
        normalForceN: 6.0,
        tangentialForceN: 1.6,
        frictionMu: 0.45,
        elastomerModulusKpa: 420,
        stictionTorqueNm: 1.6,
        autoRamp: false
      },
      visibleLayers: ["gelsight", "hertz"],
      focusHandles: [],
      hudIndices: [0, 2],
      autoPlay: false,
      camera: { scale: 1.04, nx: 0.50, ny: 0.50 }
    },
    {
      id: "intro-5-stiction-blindness",
      kicker: "Gearbox Deadband",
      title: "Why Harmonic-Drive Stribeck Stiction Blinds Motor Current",
      body: "Slide 4 showed GelSight catching rim micro-slip early. A practical engineer might ask: why add delicate optical skin at the fingertip when every robot arm already reads motor current $I_m$ at its joints? Picture shoving a heavy sofa across a rug: you have to push hard just to break it loose before it begins to glide.\n\nReal robot joints transmit torque through high-ratio **harmonic-drive gearboxes**, which suffer from that exact breakaway drag called **Stribeck stiction** $\\tau_s$. Look at the bottom-right sensor panel on a fragile `2 N` grasp. Sideways fingertip pull creates joint torque $\\tau_{\\text{load}} = r_{\\text{arm}} F_t$, which sits completely inside the gearbox stiction deadband $\\tau_s$. Because real drivetrain friction absorbs small loads before they ever reach the motor rotor, joint current reads `STICTION BLIND` while GelSight spots the amber slip ring immediately. Next, we race all three sensing modalities up to gross drop.",
      callout:
        "Real harmonic-drive stiction τ_s absorbs delicate fingertip shear loads before they reach the motor, blinding joint current observers.",
      presetPatch: {
        normalForceN: 2.0,
        tangentialForceN: 0.7,
        frictionMu: 0.4,
        elastomerModulusKpa: 420,
        stictionTorqueNm: 1.8,
        autoRamp: false
      },
      visibleLayers: ["gelsight", "hertz", "race"],
      focusHandles: [],
      hudIndices: [4, 5],
      autoPlay: false,
      camera: { scale: 1.04, nx: 0.52, ny: 0.52 }
    },
    {
      id: "intro-6-sensor-race",
      kicker: "3-Way Sensor Race",
      title: "Tactile Lead Time Before Gross Slip and Object Drop",
      body: "Slides 1 through 5 built every piece of tactile physics, from Hertzian dimples to gearbox stiction. Now watch the live three-bar **sensor race** in the bottom right as sideways pull sweeps upward toward gross sliding ($F_t = \\mu F_n$). We track progress using **traction utilization** $F_t / (\\mu F_n)$, the fraction of available static grip consumed before `1.0` gross slip.\n\nNotice the dramatic timing gap across the three bars. **GelSight** sounds an early warning as soon as the amber slip ring covers `12%` of the contact disc. **Motor Current** wakes up only after load torque breaks past gearbox stiction $\\tau_s$. An **Occluded RGB** camera reacts dead last, only after the object has already dropped by `> 1.5 mm`. The **Tactile Lead** metric in the HUD measures how much safety margin fingertip skin buys before the grasp breaks loose. Next, you will run every experiment yourself.",
      callout:
        "GelSight detects outer-rim micro-slip early across traction utilization, giving controllers vital reflex lead time before gross drop.",
      presetPatch: {
        normalForceN: 5.0,
        tangentialForceN: 0.2,
        frictionMu: 0.45,
        elastomerModulusKpa: 420,
        stictionTorqueNm: 1.6,
        autoRamp: true
      },
      visibleLayers: ["gelsight", "hertz", "race"],
      focusHandles: [],
      hudIndices: [0, 4, 5],
      autoPlay: true,
      camera: { scale: 1.04, nx: 0.52, ny: 0.52 }
    }
  ],
  steps: [
    {
      id: "hertz-photometric",
      title: "Press the Gel: Hertzian Contact Patch",
      body: "Let us start with pure normal indentation before any sideways shear arrives. On screen right now, the curved object presses lightly (`4.0 N`) into the silicone pad ($E^* = 420\\,\\text{kPa}$), forming a modest RGB photometric dimple bounded by the dashed white contact circle of radius $a = (3 F_n R / (4 E^*))^{1/3}$.\n\nA student inspects that circle and conjectures that expanding the contact footprint past `5.50 mm` requires crushing the object much harder, arguing that elastomer material stiffness barely affects patch size. Test Hertz's cube-root ratio $F_n / E^*$ to reach a contact patch radius of at least `5.50 mm`.",
      tryPrompt:
        "Test Hertz's ratio $F_n / E^*$ by finding a pure normal-contact configuration whose RGB photometric dimple expands to radius `>= 5.50 mm`.",
      presetPatch: {
        normalForceN: 4.0,
        tangentialForceN: 0.0,
        frictionMu: 0.45,
        elastomerModulusKpa: 420,
        stictionTorqueNm: 1.6,
        autoRamp: false
      },
      visibleControls: ["normalForceN", "elastomerModulusKpa"],
      visibleLayers: ["gelsight"],
      focusHandles: ["force-handle"],
      hudIndices: [1, 3, 0],
      usesClock: false,
      autoPlay: false,
      resetSimOnEnter: true,
      camera: { scale: 1.12, nx: 0.48, ny: 0.50 },
      goal: {
        prompt: "Reach a pure normal-contact state whose Hertzian patch radius is at least `5.50 mm`.",
        hint: "In $a = (3 F_n R / (4 E^*))^{1/3}$, which two physical quantities inside the ratio $F_n / E^*$ can widen contact radius $a$ under pure normal indentation?",
        check: (sim, params) => {
          const { fn, hertz } = evaluateTactile(sim, params);
          return fn >= 7.0 || hertz.contactRadiusMm >= 5.5;
        },
        progressText: (sim, params) => {
          const { fn, modulusPa, hertz } = evaluateTactile(sim, params);
          return `Patch a = ${hertz.contactRadiusMm.toFixed(2)} mm · F_n = ${fn.toFixed(1)} N · E* = ${(modulusPa / 1000).toFixed(0)} kPa`;
        },
        insight:
          "Contact radius scales as the cube root of F_n / E*, expanding the photometric RGB dimple without increasing shear."
      },
      whyExplanation:
        "You just verified Hertz's nonlinear cube-root law directly inside an optical tactile fingertip. Increasing $F_n / E^*$ (either by squeezing harder or by choosing a softer elastomer) widened the circular contact patch while `120°` RGB LEDs converted the curved surface normals into high-contrast color gradients. The hardware tradeoff is durability: softer silicone improves low-force sensitivity at the cost of faster wear on sharp edges.",
      takeaway:
        "Higher normal force or softer elastomer expands the Hertzian contact radius as (F_n / E*)^(1/3) and widens the RGB stereo dimple.",
      formalization: {
        label: "Hertzian Contact Patch & Photometric Stereo",
        formula:
          "a = \\left(\\frac{3 F_n R}{4 E^*}\\right)^{\\!1/3}, \\qquad p(r) = p_0\\sqrt{1 - \\frac{r^2}{a^2}}, \\qquad p_0 = \\frac{3 F_n}{2\\pi a^2}",
        note: "GelSight and DIGIT illuminate the deformed gel with $120^\\circ$-spaced RGB LEDs so pixel colors invert directly to local 3D surface normals.",
        citations: ["yuan2017gelsight", "lambeta2020digit"]
      }
    },
    {
      id: "cattaneo-mindlin-annulus",
      title: "Shear Until the Outer Ring Micro-Slips",
      bridgePages: [
        {
          id: "bridge-hertz-to-slip",
          kicker: "Concept Bridge",
          title: "Why Slip Starts at the Rim Long Before the Whole Object Drops",
          body: "Step 1 pressed straight down to create a circular contact patch with dome-shaped normal pressure $p(r)$ that peaks at the center and vanishes at the outer edge $r = a$. Now we bring in the right-hand stress plot to watch what happens when sideways shear $F_t$ pulls across the fingertip.\n\nBecause local static grip $\\mu p(r)$ drops to zero at the perimeter, sideways shear traction $q(r)$ (purple curve) hits the friction ceiling around the outer rim first and marches inward, shrinking the green stick core $c = a(1 - |F_t|/(\\mu F_n))^{1/3}$. Next, test whether partial slip can exist stably while the object is still firmly held.",
          callout:
            "Watch purple shear traction saturate at the low-pressure rim first, growing an amber micro-slip ring around the green stick core.",
          presetPatch: { normalForceN: 6.0, tangentialForceN: 0.9, frictionMu: 0.45, elastomerModulusKpa: 420, stictionTorqueNm: 1.6, autoRamp: false },
          visibleLayers: ["gelsight", "hertz"],
          focusHandles: [],
          hudIndices: [0, 2],
          autoPlay: false,
          camera: { scale: 1.08, nx: 0.50, ny: 0.50 }
        }
      ],
      body: "On screen right now, the fingertip holds a firm `6.0 N` normal squeeze with minimal sideways shear, leaving almost the entire patch inside the green stick core (`PURE STICK`).\n\nA student looking at classical rigid-body friction argues that contact is binary: either `100%` of the fingertip sticks rigidly, or the entire object breaks free into gross sliding all at once. Falsify that binary-friction claim by finding an incipient-slip state where the outer amber slip ring covers at least `35%` of the patch while a cohesive green stick core ($c > 0$) still prevents gross drop, then complete the Concept Check.",
      tryPrompt:
        "Falsify the binary-friction claim by finding an incipient-slip state where the amber outer slip ring reaches `>= 35%` while the green stick core still holds without gross slip, then complete the Concept Check.",
      presetPatch: {
        normalForceN: 6.0,
        tangentialForceN: 0.25,
        frictionMu: 0.45,
        elastomerModulusKpa: 420,
        stictionTorqueNm: 1.6,
        autoRamp: false
      },
      visibleControls: ["tangentialForceN", "frictionMu"],
      visibleLayers: ["gelsight", "hertz"],
      focusHandles: ["force-handle"],
      hudIndices: [0, 2, 1],
      usesClock: false,
      autoPlay: false,
      resetSimOnEnter: true,
      camera: { scale: 1.08, nx: 0.50, ny: 0.50 },
      goal: {
        prompt: "Falsify all-or-nothing sliding by achieving an incipient-slip ring covering `>= 35%` of the patch with an intact green stick core (`c > 0`, no gross slip).",
        hint: "In $c/a = (1 - |F_t|/(\\mu F_n))^{1/3}$, how does raising traction utilization $|F_t|/(\\mu F_n)$ shrink the green stick core while keeping $|F_t|$ strictly below the gross-slip ceiling $\\mu F_n$?",
        check: (sim, params) => {
          const { cm } = evaluateTactile(sim, params);
          return !cm.grossSlip && cm.stickRadiusMm > 0 && cm.slipRingAreaFraction >= 0.35;
        },
        progressText: (sim, params) => {
          const { cm } = evaluateTactile(sim, params);
          return `Slip ring ${(cm.slipRingAreaFraction * 100).toFixed(0)}% · Stick c/a ${(cm.stickRatio * 100).toFixed(0)}%${cm.grossSlip ? " (GROSS SLIP!)" : ""}`;
        },
        insight:
          "Micro-slip always initiates at the low-pressure rim r = a and grows inward long before |F_t| reaches μ F_n."
      },
      whyExplanation:
        "You just refuted binary rigid-body friction on an elastic fingertip via Cattaneo-Mindlin partial slip. Because Hertzian normal pressure $p(r)$ vanishes continuously at $r = a$, local shear traction $q(r)$ saturates $\\mu p(r)$ around the perimeter first while the central core ($r \\le c$) stays locked. Tracking that continuously growing amber annulus gives robots graded pre-drop warning, though very stiff surfaces narrow the observable marker-lag signal.",
      microCheck: {
        question:
          "A colleague claims that when a spherical fingertip pulls sideways on an elastomer pad, micro-slip starts right at the center $r = 0$ because contact stress is highest there. What is the physical flaw in their claim?",
        options: [
          "Center pressure $p_0$ produces the *strongest* local static friction $\\mu p_0$; slip always starts around the outer rim $r = a$ where Hertzian normal pressure $p(r)$ drops to zero and local grip vanishes.",
          "Tangential shear traction $q(r)$ is identically zero everywhere outside the center point $r = 0$.",
          "No micro-slip can occur anywhere on an elastic fingertip until $|F_t|$ strictly exceeds $\\mu F_n$.",
          "The three `120°` RGB LEDs heat the rim elastomer until friction drops to zero."
        ],
        correctIndex: 0,
        hint: "Compare the local Coulomb friction ceiling $\\mu p(r) = \\mu p_0\\sqrt{1 - r^2/a^2}$ at the center $r = 0$ versus at the outer perimeter $r = a$: where is grip weakest?",
        explanation:
          "High normal pressure at $r = 0$ anchors the central stick core with maximum Coulomb resistance $\\mu p_0$. Because $p(r) \\to 0$ as $r \\to a$, the outer perimeter always yields first and spreads inward as an annulus."
      },
      takeaway:
        "Tangential shear creates an inward-growing partial-slip annulus at the contact rim long before gross sliding begins.",
      formalization: {
        label: "Cattaneo-Mindlin Partial-Slip Annulus",
        formula:
          "c = a\\left(1 - \\frac{|F_t|}{\\mu F_n}\\right)^{\\!1/3}, \\qquad f_{\\text{ring}} = 1 - \\left(\\frac{c}{a}\\right)^{\\!2}",
        note: "Where $c < r \\le a$, tangential shear saturates at $\\mu p(r)$ and the $8\\times 8$ surface markers lag behind the cohesive stick core.",
        citations: ["yuan2017gelsight"]
      }
    },
    {
      id: "stribeck-stiction-blindness",
      title: "Why Motor Current Misses Delicate Slip",
      bridgePages: [
        {
          id: "bridge-slip-to-stiction",
          kicker: "Concept Bridge",
          title: "Comparing Optical Skin Against Joint Motor-Current Sensing",
          body: "Step 2 showed GelSight tracking outer-rim micro-slip directly at the contact face. You might still ask why a robot cannot avoid optical skin hardware by estimating fingertip shear from its existing joint motor currents $I_m$.\n\nNow look at the bottom-right three-bar comparison panel. Inside a high-ratio harmonic-drive gearbox, **Stribeck stiction** $\\tau_s$ creates a static breakaway deadband that absorbs torques with $|\\tau_{\\text{load}}| = r_{\\text{arm}}|F_t| < \\tau_s$ before they ever perturb motor current. Next, test whether motor current can guard a fragile grasp.",
          callout:
            "Gearbox stiction masks gentle fingertip shear forces below τ_s / r_arm, testing the limits of joint-current observers.",
          presetPatch: { normalForceN: 2.0, tangentialForceN: 0.3, frictionMu: 0.45, elastomerModulusKpa: 420, stictionTorqueNm: 1.8, autoRamp: false },
          visibleLayers: ["gelsight", "hertz", "race"],
          focusHandles: [],
          hudIndices: [4, 5],
          autoPlay: false,
          camera: { scale: 1.06, nx: 0.56, ny: 0.58 }
        }
      ],
      body: "On screen right now, the gripper holds a fragile object at a light `2.0 N` normal squeeze while harmonic-drive breakaway stiction sits at $\\tau_s = 1.8\\,\\text{N}\\cdot\\text{m}$ (the dashed orange wall across the **Motor Current** bar).\n\nA hardware architect argues that optical fingertip sensors are unnecessary because any sideways pull large enough to warn of imminent slip will also produce a readable change in joint motor current $I_m$. Falsify their claim on this delicate grasp by finding a pre-drop regime where **GelSight** flags incipient slip while **Motor Current** remains `STICTION BLIND`, then complete the Concept Check.",
      tryPrompt:
        "Falsify the joint-current sufficiency claim on this fragile grasp by reaching an incipient-slip state where **GelSight** warns while **Motor Current** stays `STICTION BLIND` (before gross drop), then answer the Concept Check.",
      presetPatch: {
        normalForceN: 2.0,
        tangentialForceN: 0.12,
        frictionMu: 0.45,
        elastomerModulusKpa: 420,
        stictionTorqueNm: 1.8,
        autoRamp: false
      },
      visibleControls: ["tangentialForceN", "stictionTorqueNm"],
      visibleLayers: ["gelsight", "hertz", "race"],
      focusHandles: ["force-handle", "stiction-handle"],
      hudIndices: [4, 5, 0],
      usesClock: false,
      autoPlay: false,
      resetSimOnEnter: true,
      camera: { scale: 1.06, nx: 0.56, ny: 0.58 },
      goal: {
        prompt: "Falsify motor-current observability on a fragile grasp by triggering a GelSight slip warning while Motor Current stays `STICTION BLIND` before gross drop.",
        hint: "On a gentle `2.0 N` grasp with $\\mu = 0.45$, gross slip happens at $\\mu F_n = 0.90\\,\\text{N}$; what happens to GelSight versus $r_{\\text{arm}} F_t < \\tau_s$ when shear climbs into the middle of that pre-drop window?",
        check: (sim, params) => {
          const { cm, mod } = evaluateTactile(sim, params);
          return mod.tactileAlert && mod.currentBuriedInStiction && !cm.grossSlip;
        },
        progressText: (sim, params) => {
          const { mod } = evaluateTactile(sim, params);
          return `GelSight: ${mod.tactileLabel} · Motor I_m: ${mod.currentLabel}`;
        },
        insight:
          "Because τ_load = r · F_t remains far below gearbox breakaway stiction τ_s, joint current reads zero even during slip."
      },
      whyExplanation:
        "You just refuted joint-current observability on delicate manipulation. Even when incipient slip clearly widened the amber ring on GelSight, the induced joint torque $r_{\\text{arm}} |F_t|$ remained buried far below harmonic-drive Stribeck stiction $\\tau_s$, leaving motor current completely blind. Distal optical skin bypasses drivetrain friction altogether, at the engineering tradeoff of adding wiring and delicate gel pads at the fingertips.",
      microCheck: {
        question:
          "A harmonic-drive arm ($r_{\\text{arm}} = 0.38\\,\\text{m}$, stiction $\\tau_s = 1.8\\,\\text{N}\\cdot\\text{m}$) holds a fragile strawberry at $F_n = 2.0\\,\\text{N}$ and $\\mu = 0.45$. At sideways pull $F_t = 0.70\\,\\text{N}$, why does joint motor current still read zero while the berry nears drop?",
        options: [
          "The induced joint torque $\\tau_{\\text{load}} = 0.38 \\times 0.70 \\approx 0.27\\,\\text{N}\\cdot\\text{m}$ sits nearly `7x` below gearbox breakaway stiction $\\tau_s = 1.8\\,\\text{N}\\cdot\\text{m}$, so drivetrain friction absorbs the entire load.",
          "GelSight RGB LEDs induce electromagnetic interference that zeroes out motor phase current.",
          "Light normal loads push silicone modulus $E^*$ to infinity, blocking force transmission.",
          "Motor current sensors automatically cut off whenever $F_n < 5.0\\,\\text{N}$."
        ],
        correctIndex: 0,
        hint: "What joint torque does $r_{\\text{arm}} F_t = 0.38 \\times 0.70$ produce, and how does it compare against gearbox breakaway stiction $\\tau_s = 1.8\\,\\text{N}\\cdot\\text{m}$?",
        explanation:
          "Fingertip shear `0.70 N` generates only `0.266 N·m` at the joint, far below the `1.8 N·m` harmonic-drive Stribeck deadband (which blinds all shear below $1.8 / 0.38 \\approx 4.7\\,\\text{N}$). Meanwhile, `0.70 N` is already `78%` of the berry's `0.90 N` gross-slip limit."
      },
      takeaway:
        "Gearbox Stribeck stiction blinds motor-current observers to delicate slip, making fingertip visuotactile sensing essential.",
      formalization: {
        label: "Stribeck Gearbox Stiction Deadband",
        formula: "\\tau_{\\text{load}} = r_{\\text{arm}}|F_t| < \\tau_s \\implies I_m = 0",
        note: "Harmonic-drive breakaway stiction $\\tau_s$ masks fingertip loads below $\\tau_s / r_{\\text{arm}}$, leaving proprioceptive observers blind on fragile grasps.",
        citations: ["hogan1985"]
      }
    },
    {
      id: "tactile-vla-control",
      title: "Gross Slip & Tactile Safety Reflex",
      bridgePages: [
        {
          id: "bridge-stiction-to-reflex",
          kicker: "Concept Bridge",
          title: "Closing the Tactile Reflex Loop Before Gross Slip",
          body: "Step 3 proved that joint motor current misses delicate slip hidden under gearbox stiction. Modern tactile-VLA policies (such as **FACT** from Lab 5.1) therefore close a fast local reflex directly on fingertip skin: once the partial-slip ring reaches $f_{\\text{ring}} = 1 - (c/a)^2 \\ge 12\\%$, the gripper adds normal squeeze $\\Delta F_n > 0$ to expand its static grip ceiling $\\mu F_n$ before gross sliding starts.\n\nNext, we run the full three-way sensor race all the way past static friction so you can measure the exact lead margin between GelSight, Motor Current, and an occluded RGB camera.",
          callout:
            "Closing a fast squeeze reflex on 12% rim micro-slip saves the grasp long before an occluded RGB camera ever sees the object fall.",
          presetPatch: { normalForceN: 5.0, tangentialForceN: 0.2, frictionMu: 0.45, elastomerModulusKpa: 420, stictionTorqueNm: 1.6, autoRamp: false },
          visibleLayers: ["gelsight", "hertz", "race"],
          focusHandles: [],
          hudIndices: [0, 4, 5],
          autoPlay: false,
          camera: { scale: 1.04, nx: 0.52, ny: 0.52 }
        }
      ],
      body: "On screen right now, the grasp starts safely in `PURE STICK` at `5.0 N` normal squeeze while all three sensor bars sit at low traction utilization $F_t / (\\mu F_n)$.\n\nA vision researcher claims that once sideways shear ramps toward object drop, an occluded wrist RGB camera and GelSight will trigger almost simultaneously near `100%` utilization. Test that claim by driving tangential load all the way past the static friction boundary into **GROSS SLIP** (`c = 0`) and comparing where each sensor bar fires.",
      tryPrompt:
        "Test the simultaneous-detection claim by driving tangential shear past static friction until the stick core collapses into **GROSS SLIP** (`c = 0`), comparing all three sensor trigger points.",
      presetPatch: {
        normalForceN: 5.0,
        tangentialForceN: 0.2,
        frictionMu: 0.45,
        elastomerModulusKpa: 420,
        stictionTorqueNm: 1.6,
        autoRamp: false
      },
      visibleControls: ["autoRamp", "tangentialForceN", "normalForceN"],
      visibleLayers: ["gelsight", "hertz", "race"],
      focusHandles: ["force-handle", "stiction-handle"],
      hudIndices: [0, 2, 4, 5],
      usesClock: true,
      autoPlay: false,
      resetSimOnEnter: true,
      camera: { scale: 1.04, nx: 0.52, ny: 0.52 },
      goal: {
        prompt: "Reach the gross-slip transition (`c = 0`) across the three-way sensor race to expose the timing gap between GelSight, Motor Current, and occluded RGB.",
        hint: "In $c = a(1 - |F_t|/(\\mu F_n))^{1/3}$, how high must tangential shear climb relative to $\\mu F_n$ (using either **Auto Shear Ramp** + **Play** or direct force control) for the green stick core to collapse to zero?",
        check: (sim, params) => evaluateTactile(sim, params).cm.grossSlip,
        progressText: (sim, params) => {
          const { fn, ft, mu, cm } = evaluateTactile(sim, params);
          return `Utilization = ${((ft / Math.max(0.01, mu * fn)) * 100).toFixed(0)}% · ${cm.grossSlip ? "GROSS SLIP ✓" : Boolean(params.autoRamp) ? "Press Play to sweep..." : "Sweep or drag shear"}`;
        },
        insight:
          "Occluded RGB only fires after macroscopic object drop (> 1.5 mm), whereas GelSight warns at 12% slip-ring area."
      },
      whyExplanation:
        "You just refuted simultaneous detection across the full slip transition. GelSight fired its `12%` partial-slip warning below `18%` traction utilization (leaving over `80%` safety lead margin), Motor Current stayed delayed behind gearbox stiction, and occluded RGB fired only after $c = 0$ gross slip dropped the object (`> 1.5 mm`). Triggering corrective squeeze $\\Delta F_n > 0$ on early rim micro-slip prevents drops while avoiding unnecessary crushing forces.",
      takeaway:
        "Closing the loop on incipient slip-ring fraction triggers corrective squeeze before gross slip and object drop occur.",
      formalization: {
        label: "Visuotactile Safety Reflex & Force Policies",
        formula:
          "f_{\\text{ring}} = 1 - \\left(\\frac{c}{a}\\right)^{\\!2} \\ge 0.12 \\implies \\Delta F_n > 0 \\quad (F_t < \\mu F_n)",
        note: "Wrist-wrench and visuotactile heads like FACT pair Hogan compliance with early slip-ring feedback strictly before gross slip.",
        citations: ["hogan1985", "fact2026"]
      }
    }
  ],
  masteryQuiz: [
    {
      id: "lab55-q1",
      kicker: "Concept Check",
      title: "Hertzian Scaling of Patch Radius and Peak Pressure",
      question:
        "Under Hertzian contact $a = (3 F_n R / (4 E^*))^{1/3}$ and peak pressure $p_0 = 3 F_n / (2\\pi a^2)$, a gripper multiplies normal squeeze force $F_n$ by `8x` on the same silicone fingertip. How do contact patch radius $a$ and peak center pressure $p_0$ each scale?",
      options: [
        "Both patch radius $a$ and peak pressure $p_0$ grow by `8x` linearly with force.",
        "Patch radius $a$ doubles ($8^{1/3} = 2\\times$), and peak pressure $p_0 \\propto F_n / a^2$ also doubles ($8 / 2^2 = 2\\times$) because area quadruples.",
        "Patch radius $a$ grows by $\\sqrt{8} \\approx 2.83\\times$ while peak pressure $p_0$ stays constant.",
        "Patch radius $a$ stays fixed while peak pressure $p_0$ multiplies by `8x`."
      ],
      correctIndex: 1,
      hint: "How does $a \\propto F_n^{1/3}$ scale at $8 F_n$, and what happens when you substitute that new radius into $p_0 = 3 F_n / (2\\pi a^2)$?",
      explanation:
        "Because $a \\propto F_n^{1/3}$, multiplying force by `8x` doubles radius ($2a$) and quadruples contact area ($4\\pi a^2$). Dividing `8x` force by `4x` area leaves peak center pressure $p_0$ only `2x` higher ($p_0 \\propto F_n^{1/3}$).",
      presetPatch: { normalForceN: 7.0, tangentialForceN: 0.0, frictionMu: 0.45, elastomerModulusKpa: 420, stictionTorqueNm: 1.6, autoRamp: false },
      visibleLayers: ["gelsight"],
      camera: { scale: 1.12, nx: 0.48, ny: 0.5 }
    },
    {
      id: "lab55-q2",
      kicker: "Concept Check",
      title: "Why Photometric Stereo Needs Three Separated LED Directions",
      question:
        "An engineer tries to reduce GelSight cost by replacing the three `120°`-spaced RGB LEDs with a single bright white LED shining straight down from above the reflective gel. Why does reconstructing exact 2D surface slopes $(\\partial z/\\partial x, \\partial z/\\partial y)$ break?",
      options: [
        "White light cannot pass through clear silicone elastomers.",
        "Removing two LEDs disables Cattaneo-Mindlin partial slip along the outer rim.",
        "One scalar intensity equation $I = \\rho(\\mathbf{n}\\cdot\\mathbf{l})$ leaves the azimuth direction of a tilted normal completely ambiguous; three non-coplanar RGB lighting vectors (`0°`, `120°`, `240°`) make the linear system invertible for $\\mathbf{n}(x,y)$.",
        "A single LED forces the sensor to quantize pressure into `256` discrete tokens."
      ],
      correctIndex: 2,
      hint: "How many independent unknown components does a 3D unit surface normal $\\mathbf{n}(x,y)$ (plus albedo) have, versus how many measurements does one monochrome brightness value give?",
      explanation:
        "A single illumination direction maps an entire cone of tilted normals to the exact same pixel brightness. Illuminating with three azimuthally separated R, G, and B LEDs yields three independent equations $(I_R, I_G, I_B)$ that invert cleanly to surface normal $\\mathbf{n}$ and gradients $(p, q)$.",
      presetPatch: { normalForceN: 6.0, tangentialForceN: 0.2, frictionMu: 0.45, elastomerModulusKpa: 420, stictionTorqueNm: 1.6, autoRamp: false },
      visibleLayers: ["gelsight"],
      camera: { scale: 1.12, nx: 0.48, ny: 0.5 }
    },
    {
      id: "lab55-q3",
      kicker: "Concept Check",
      title: "Computing Partial-Slip Ring Area Before Gross Drop",
      question:
        "A fingertip grasp reaches traction utilization $|F_t| / (\\mu F_n) = 0.875$ (`7/8` of the way to gross sliding). Using $c/a = (1 - |F_t|/(\\mu F_n))^{1/3}$ and $f_{\\text{ring}} = 1 - (c/a)^2$, what fraction of the contact patch area is already micro-slipping while the center still holds?",
      options: [
        "`0%` of the patch is slipping because $|F_t|$ is still strictly below $\\mu F_n$.",
        "`12.5%` of the patch is slipping, equal to $1 - 0.875$.",
        "`50%` of the patch is slipping because $c/a = 0.50$.",
        "`75%` of the patch area is already micro-slipping, since $c/a = (1/8)^{1/3} = 0.50$ leaves inner stick area $(0.50)^2 = 25\\%$."
      ],
      correctIndex: 3,
      hint: "What is the cube root of $1 - 7/8 = 1/8$ for $c/a$, and what slip-ring fraction does $f_{\\text{ring}} = 1 - (c/a)^2$ give?",
      explanation:
        "At $u = 7/8$, $c/a = (1/8)^{1/3} = 0.50$, meaning the cohesive inner stick disc occupies only $(0.50)^2 = 25\\%$ of total patch area while the outer `75%` annulus is actively micro-slipping before gross drop.",
      presetPatch: { normalForceN: 5.0, tangentialForceN: 2.2, frictionMu: 0.45, elastomerModulusKpa: 420, stictionTorqueNm: 1.6, autoRamp: false },
      visibleLayers: ["gelsight", "hertz", "race"],
      camera: { scale: 1.04, nx: 0.52, ny: 0.52 }
    },
    {
      id: "lab55-q4",
      kicker: "Concept Check",
      title: "Quantifying GelSight's Pre-Drop Lead Margin Over RGB",
      question:
        "GelSight's safety reflex triggers as soon as the partial-slip ring covers $f_{\\text{ring}} = 12\\%$ of the contact area ($f_{\\text{ring}} = 1 - (1 - u)^{2/3}$), whereas an occluded wrist RGB camera reacts only after gross drop ($u = 1.0$). Roughly how much traction utilization $u = |F_t|/(\\mu F_n)$ has been used when GelSight fires?",
      options: [
        "Under `18%` ($u = 1 - 0.88^{3/2} \\approx 0.174$), leaving over `82%` of the static grip margin intact to command corrective squeeze $\\Delta F_n > 0$ before drop.",
        "Exactly `88%` ($u = 1 - 0.12$), leaving almost no time before macroscopic object drop.",
        "Exactly `50%` of gross slip load regardless of elastomer geometry.",
        "Over `100%`, because GelSight requires macroscopic sliding across the full disc first."
      ],
      correctIndex: 0,
      hint: "Solve $1 - (1 - u)^{2/3} = 0.12$ for $u = 1 - (0.88)^{3/2}$: is $u$ small or close to `1`?",
      explanation:
        "Solving $(1 - u)^{2/3} = 0.88$ gives $1 - u = 0.88^{3/2} \\approx 0.826$, so $u \\approx 0.174$. Because rim slip grows steeply from zero shear ($df_{\\text{ring}}/du = 2/3$ at $u = 0$), tactile skin fires with over `82%` traction margin remaining.",
      presetPatch: { normalForceN: 5.0, tangentialForceN: 1.1, frictionMu: 0.45, elastomerModulusKpa: 420, stictionTorqueNm: 1.6, autoRamp: false },
      visibleLayers: ["gelsight", "hertz", "race"],
      camera: { scale: 1.04, nx: 0.52, ny: 0.52 }
    },
    {
      id: "lab55-q5",
      kicker: "Concept Check",
      title: "Calculating the Gearbox Stiction Blindness Threshold",
      question:
        "A robot arm has lever arm $r_{\\text{arm}} = 0.40\\,\\text{m}$ and harmonic-drive breakaway stiction $\\tau_s = 1.6\\,\\text{N}\\cdot\\text{m}$. It holds a fragile glass ($F_n = 2.0\\,\\text{N}$, $\\mu = 0.45$, gross slip at `0.90 N` shear). Why does upgrading the motor current ADC to 24-bit precision still fail to detect slip?",
      options: [
        "Higher ADC precision slows the `1 kHz` torque loop below `1 Hz`.",
        "Breakaway stiction masks all fingertip shear below $\\tau_s / r_{\\text{arm}} = 1.6 / 0.40 = 4.0\\,\\text{N}$, so the entire `0` to `0.90 N` grasp lives inside a mechanical deadband where true motor-side signal is zero.",
        "A 24-bit ADC introduces photometric stereo blur into the silicone pad.",
        "Raising ADC precision lowers surface friction $\\mu$ from `0.45` to `0.05`."
      ],
      correctIndex: 1,
      hint: "If you divide gearbox stiction $\\tau_s = 1.6\\,\\text{N}\\cdot\\text{m}$ by lever arm $r_{\\text{arm}} = 0.40\\,\\text{m}$, how does that minimum detectable shear compare to the `0.90 N` drop load?",
      explanation:
        "Any fingertip pull below $F_{t,\\min} = \\tau_s / r_{\\text{arm}} = 4.0\\,\\text{N}$ is completely absorbed inside the harmonic drive before reaching the motor shaft. Because the glass drops at `0.90 N << 4.0 N`, no ADC resolution can read a zero signal; distal fingertip sensing is physically required.",
      presetPatch: { normalForceN: 2.0, tangentialForceN: 0.35, frictionMu: 0.45, elastomerModulusKpa: 420, stictionTorqueNm: 1.8, autoRamp: false },
      visibleLayers: ["gelsight", "hertz", "race"],
      camera: { scale: 1.06, nx: 0.56, ny: 0.58 }
    }
  ],
  diveDeeper: [
    {
      id: "dd-55-intro-1",
      slideIds: ["intro-0-overview", "intro-1-wet-glass"],
      title: "Why Proximal Vision Fails Under Self-Occlusion and Elastomer Wear Tradeoffs",
      category: "systems",
      markdown:
        "During in-hand manipulation, the robot's own fingers and the grasped object occlude the exact contact patch from wrist and head cameras. **GelSight** [@yuan2017gelsight] and **DIGIT** [@lambeta2020digit] invert the sensing geometry by mounting a compact camera *inside* the fingertip behind a soft elastomer skin, turning millimeter-scale contact mechanics into high-resolution tactile images immune to external lighting or line-of-sight occlusion. The practical hardware subtleties are elastomer viscoelastic hysteresis (slow rebound after sustained heavy loads) and reflective-coating abrasion on sharp metallic burrs, which necessitate modular snap-in replacement gel pads.",
      formula: "\\text{Occlusion-free contact state: } \\big(z(x,y),\\; \\mathbf{u}_{xy}(x,y)\\big) = \\mathcal{F}^{-1}\\!\\big(I_{\\text{RGB}}(x,y)\\big)",
      citations: ["yuan2017gelsight", "lambeta2020digit"]
    },
    {
      id: "dd-55-intro-2",
      slideId: "intro-2-photometric-stereo",
      title: "Three-Color Photometric Stereo and Poisson Height Integration",
      category: "architecture",
      markdown:
        "In **GelSight** [@yuan2017gelsight] and **DIGIT** [@lambeta2020digit], three directional LEDs positioned at azimuths $0^\\circ, 120^\\circ, 240^\\circ$ illuminate a Lambertian reflective coating with unit lighting vectors $\\mathbf{l}_k$. Measuring $(I_R, I_G, I_B)$ solves a linear system for surface normal $\\mathbf{n}(x,y)$ and gradients $(p, q) = (\\partial z/\\partial x, \\partial z/\\partial y)$, which integrate via a fast 2D Poisson solver (FFT) into micron-accurate 3D depth $z(x,y)$.",
      formula: "I_k(x,y) = \\rho_k\\max\\!\\big(0,\\; \\mathbf{n}(x,y)\\cdot\\mathbf{l}_k\\big), \\qquad \\nabla^2 z = \\frac{\\partial p}{\\partial x} + \\frac{\\partial q}{\\partial y}",
      citations: ["yuan2017gelsight", "lambeta2020digit"]
    },
    {
      id: "dd-55-intro-3",
      slideId: "intro-3-hertz-patch",
      title: "Hertzian Elasticity: Effective Modulus E* and Indentation Depth",
      category: "theory",
      markdown:
        "For a rigid sphere of radius $R$ indenting an elastic half-space with Young's modulus $E$ and Poisson's ratio $\\nu$ (nearly $0.5$ for incompressible silicone elastomer), the effective modulus is $E^* = E / (1 - \\nu^2)$. Integrating the semi-ellipsoidal pressure $p(r) = p_0\\sqrt{1 - r^2/a^2}$ across $[0, a]$ satisfies $\\int_0^a 2\\pi r\\,p(r)\\,dr = \\frac{2}{3}\\pi a^2 p_0 = F_n$, yielding indentation depth $\\delta = a^2 / R$ and $a = (3 F_n R / (4 E^*))^{1/3}$.",
      formula: "E^* = \\frac{E}{1 - \\nu^2}, \\qquad a = \\left(\\frac{3 F_n R}{4 E^*}\\right)^{\\!1/3}, \\qquad \\delta = \\frac{a^2}{R}, \\qquad p_0 = \\frac{3 F_n}{2\\pi a^2}",
      citations: ["yuan2017gelsight", "acary2008"]
    },
    {
      id: "dd-55-intro-4",
      slideId: "intro-4-pressure-and-rim-slip",
      title: "Cattaneo-Mindlin Traction Superposition Derivation",
      category: "theory",
      markdown:
        "Assuming no slip anywhere would produce an unphysical infinite shear traction at the rim $r = a$. **Cattaneo-Mindlin theory** resolves this by superposing full Coulomb traction $\\mu p_0\\sqrt{1 - r^2/a^2}$ across $[0, a]$ with an opposing negative traction $-\\mu p_0(c/a)\\sqrt{1 - r^2/c^2}$ inside the inner stick disc $[0, c]$. Integrating the difference equals total shear $F_t$, yielding $c = a(1 - |F_t|/(\\mu F_n))^{1/3}$ exactly [@acary2008; @yuan2017gelsight].",
      formula: "q(r) = \\begin{cases} \\mu p_0\\!\\left(\\sqrt{1 - r^2/a^2} - \\frac{c}{a}\\sqrt{1 - r^2/c^2}\\right), & r \\le c \\\\ \\mu p_0\\sqrt{1 - r^2/a^2}, & c < r \\le a \\end{cases}",
      citations: ["acary2008", "yuan2017gelsight"]
    },
    {
      id: "dd-55-intro-5",
      slideId: "intro-5-stiction-blindness",
      title: "Stribeck Friction Curve in Harmonic-Drive Transmissions",
      category: "systems",
      markdown:
        "High gear ratios ($100:1$) multiply both motor torque and internal flexspline bearing drag. Near zero velocity ($\\omega \\approx 0$), lubrication films thin out so breakaway stiction $\\tau_s$ exceeds running Coulomb friction $\\tau_c$, following the exponential **Stribeck curve** $\\tau_f(\\omega) = \\tau_c + (\\tau_s - \\tau_c)e^{-(\\omega/\\omega_s)^2} + b\\omega$. Any fingertip load with $r_{\\text{arm}} |F_t| < \\tau_s$ dissipates completely inside the gearbox without perturbing motor current [@hogan1985; @siciliano2009].",
      formula: "\\tau_f(\\omega) = \\tau_c + (\\tau_s - \\tau_c)\\,e^{-(\\omega/\\omega_s)^2} + b\\omega, \\qquad |\\tau_{\\text{load}}| < \\tau_s \\implies \\Delta I_m = 0",
      citations: ["hogan1985", "siciliano2009"]
    },
    {
      id: "dd-55-intro-6",
      slideId: "intro-6-sensor-race",
      title: "Quantifying Incipient-Slip Lead Margin Over Traction Utilization",
      category: "systems",
      markdown:
        "Define dimensionless traction utilization $u = |F_t| / (\\mu F_n) \\in [0, 1]$. From $f_{\\text{ring}} = 1 - (1 - u)^{2/3}$, reaching a `12%` partial-slip ring warning requires only $u_{\\text{warn}} = 1 - (0.88)^{3/2} \\approx 0.174$ (under `18%` of gross slip load!). That huge lead margin $1 - u_{\\text{warn}} > 80\\%$ explains why visuotactile fingers react hundreds of milliseconds before occluded cameras observe gross drop [@yuan2017gelsight; @fact2026].",
      formula: "f_{\\text{ring}}(u) = 1 - (1 - u)^{2/3} = 0.12 \\implies u_{\\text{warn}} = 1 - (0.88)^{3/2} \\approx 0.174",
      citations: ["yuan2017gelsight", "fact2026"]
    },
    {
      id: "dd-55-step-1",
      slideId: "hertz-photometric",
      title: "Designing Elastomer Hardness E* for Sensitivity vs Durability",
      category: "systems",
      markdown:
        "Choosing silicone shore hardness $E^*$ trades tactile sensitivity against wear life. Softer gels ($E^* \\approx 200\\,\\text{kPa}$) produce wide contact patches $a \\propto (E^*)^{-1/3}$ and deep high-contrast RGB slopes even at `1 N` light touch, improving incipient-slip visibility on delicate items, whereas stiffer elastomers resist tearing on sharp metallic edges [@yuan2017gelsight; @lambeta2020digit].",
      formula: "\\frac{\\partial a}{\\partial F_n} = \\frac{1}{3}\\left(\\frac{3 R}{4 E^*}\\right)^{\\!1/3} F_n^{-2/3}",
      citations: ["yuan2017gelsight", "lambeta2020digit"]
    },
    {
      id: "dd-55-bridge-2",
      slideId: "bridge-hertz-to-slip",
      title: "Tracking Surface Marker Flow Fields vs Photometric Geometry",
      category: "architecture",
      markdown:
        "Printing a black dot grid onto the silicone surface adds a second independent sensing channel on top of RGB photometric depth. Under pure normal squeeze, dots expand radially outward symmetrically; under tangential shear $F_t$, markers inside the inner stick disc translate uniformly while markers across the outer slip ring $c < r \\le a$ lag behind, directly revealing divergence and curl of the shear displacement field [@yuan2017gelsight].",
      formula: "\\Delta \\mathbf{u}_{\\text{slip}}(r) = \\mathbf{u}_{\\text{core}} - \\mathbf{u}(r) > 0 \\quad \\text{for } c < r \\le a",
      citations: ["yuan2017gelsight", "lambeta2020digit"]
    },
    {
      id: "dd-55-step-2",
      slideId: "cattaneo-mindlin-annulus",
      title: "Why Partial Slip Starts at Zero Shear for Every Smooth Hertz Contact",
      category: "theory",
      markdown:
        "A remarkable consequence of $c = a(1 - |F_t|/(\\mu F_n))^{1/3}$ is that for *any* nonzero tangential pull $|F_t| > 0$, strictly $c < a$. Because normal pressure vanishes continuously at the boundary $r = a$, an infinitesimal rim annulus always yields immediately, growing nonlinearly inward as shear builds. This continuous physical signal is far richer than a binary slip switch [@acary2008; @yuan2017gelsight].",
      formula: "\\lim_{F_t \\to 0^+} \\frac{d f_{\\text{ring}}}{d u} = \\left.\\frac{2}{3}(1 - u)^{-1/3}\\right|_{u=0} = \\frac{2}{3} > 0",
      citations: ["acary2008", "yuan2017gelsight"]
    },
    {
      id: "dd-55-bridge-3",
      slideId: "bridge-slip-to-stiction",
      title: "Direct-Drive / Quasi-Direct-Drive Actuators vs Harmonic Drives",
      category: "systems",
      markdown:
        "Industrial arms rely on high-ratio harmonic drives for compact payload capacity at the cost of large stiction $\\tau_s \\approx 1.5$ to $3.0\\,\\text{N}\\cdot\\text{m}$. Legged robots and newer low-inertia manipulators adopt **quasi-direct-drive (QDD)** gear ratios (`6:1` to `10:1`) to shrink $\\tau_s$ tenfold for better transparency, yet fingertip tactile sensing still delivers orders of magnitude finer force sensitivity on sub-newton grasps [@siciliano2009; @lynch2017].",
      formula: "F_{t,\\min}^{\\text{joint}} = \\frac{\\tau_s}{r_{\\text{arm}}} \\gg F_{t,\\min}^{\\text{GelSight}}",
      citations: ["siciliano2009", "lynch2017"]
    },
    {
      id: "dd-55-step-3",
      slideId: "stribeck-stiction-blindness",
      title: "Lever-Arm Attenuation and Why Distal Sensing Wins",
      category: "theory",
      markdown:
        "At a fingertip distance $r_{\\text{arm}} \\approx 0.38\\,\\text{m}$ from the elbow joint, a `0.5 N` shear pull creates only $\\tau_{\\text{load}} = 0.19\\,\\text{N}\\cdot\\text{m}$ of torque, nearly `10x` below typical harmonic-drive stiction $\\tau_s = 1.8\\,\\text{N}\\cdot\\text{m}$. Even adding a 6-axis wrist load cell still leaves link inertia and gripper mass between sensor and contact; optical fingertip pads sit directly at $r = 0$ from the contact patch [@hogan1985; @yuan2017gelsight].",
      formula: "\\text{SNR}_{\\text{joint}} = \\max\\!\\left(0,\\; \\frac{r_{\\text{arm}} |F_t| - \\tau_s}{\\sigma_{\\text{noise}}}\\right) = 0 \\quad \\text{whenever } |F_t| < \\frac{\\tau_s}{r_{\\text{arm}}}",
      citations: ["hogan1985", "yuan2017gelsight"]
    },
    {
      id: "dd-55-bridge-4",
      slideId: "bridge-stiction-to-reflex",
      title: "Minimum Safe Squeeze Control Law Under Incipient Slip",
      category: "architecture",
      markdown:
        "Gripping fragile items requires minimizing normal force $F_n$ (so berries or glassware do not crush) while keeping traction utilization $F_t / (\\mu F_n)$ safely below `1`. A closed-loop tactile controller holds light baseline squeeze until $f_{\\text{ring}} \\ge 0.12$, then ramps $F_n \\leftarrow F_n + k_f (f_{\\text{ring}} - 0.12)$ smoothly to restore the safety margin without over-crushing [@hogan1985; @fact2026].",
      formula: "\\dot{F}_n = k_f\\,\\max\\!\\big(0,\\; f_{\\text{ring}} - f_{\\text{thresh}}\\big), \\qquad F_{n,\\text{safe}} > \\frac{|F_t|}{\\mu}",
      citations: ["hogan1985", "fact2026"]
    },
    {
      id: "dd-55-step-4",
      slideId: "tactile-vla-control",
      title: "Fusing Visuotactile Streams Into Force-Aware VLA Policies",
      category: "architecture",
      markdown:
        "Modern manipulation stacks feed both high-resolution visuotactile patches (**GelSight** [@yuan2017gelsight] / **DIGIT** [@lambeta2020digit]) and wrist force-torque histories into multimodal policies like **FACT** [@fact2026] and **CompVLA** [@compvla2026]. High-level VLA chunks plan semantic re-grasps at `20` to `50 Hz`, while a deterministic inner tactile reflex modulates grip squeeze at `100` to `500 Hz` whenever incipient slip flares.",
      formula: "a_t = \\pi_{\\text{VLA}}(I_{\\text{RGB}}, I_{\\text{tactile}}, F_{t-H:t}) + \\Delta a_{\\text{reflex}}(f_{\\text{ring}})",
      citations: ["yuan2017gelsight", "lambeta2020digit", "fact2026", "compvla2026"]
    }
  ],
  initSim(params: LabParams): TactileSimState {
    const fn = Number(params.normalForceN ?? 6.0);
    const ft = Number(params.tangentialForceN ?? 1.6);
    const stic = Number(params.stictionTorqueNm ?? 1.6);
    return {
      fn,
      ft,
      stictionNm: stic,
      lastParamFn: fn,
      lastParamFt: ft,
      lastParamStiction: stic,
      rampHoldTimer: 0,
      cachedKey: "",
      cachedGrid: null,
      layoutMode: "full",
      fnTrackTop: 120,
      fnTrackBot: 260
    };
  },
  resetSim(sim: TactileSimState, params: LabParams) {
    sim.fn = Number(params.normalForceN ?? 6.0);
    sim.ft = Boolean(params.autoRamp) ? 0 : Number(params.tangentialForceN ?? 1.6);
    sim.stictionNm = Number(params.stictionTorqueNm ?? 1.6);
    sim.lastParamFn = sim.fn;
    sim.lastParamFt = Number(params.tangentialForceN ?? 1.6);
    sim.lastParamStiction = sim.stictionNm;
    sim.rampHoldTimer = 0;
  },
  stepSim(sim: TactileSimState, dt: number, params: LabParams) {
    if (dt <= 0) return;
    const { fn, mu } = syncTactileState(sim, params);
    if (Boolean(params.autoRamp)) {
      const maxSweep = Math.min(10.0, mu * fn * 1.24);
      if (sim.ft < maxSweep) {
        sim.ft = Math.min(maxSweep, sim.ft + dt * Math.max(0.55, maxSweep * 0.28));
      } else {
        sim.rampHoldTimer += dt;
        if (sim.rampHoldTimer > 1.0) {
          sim.ft = 0;
          sim.rampHoldTimer = 0;
        }
      }
    }
  },
  getHud(sim: TactileSimState, params: LabParams): HudMetric[] {
    const { hertz, cm, mod, ramp } = evaluateTactile(sim, params);
    const regimeText =
      cm.regime === "gross-slip"
        ? "GROSS SLIP"
        : cm.regime === "incipient-slip"
          ? "INCIPIENT SLIP"
          : cm.regime === "pure-stick"
            ? "PURE STICK"
            : "NO CONTACT";
    const regimeTone =
      cm.regime === "gross-slip"
        ? "red"
        : cm.regime === "incipient-slip"
          ? "amber"
          : "green";

    return [
      { label: "Regime", value: regimeText, tone: regimeTone },
      { label: "Contact a", value: hertz.contactRadiusMm.toFixed(2), unit: "mm", tone: "blue" },
      { label: "Stick c/a", value: `${(cm.stickRatio * 100).toFixed(0)}%`, tone: "green" },
      { label: "Peak p₀", value: hertz.peakPressureKpa.toFixed(1), unit: "kPa", tone: "purple" },
      {
        label: "Current I_m",
        value: mod.currentBuriedInStiction ? "STICTION BLIND" : `${mod.observedCurrentAmps.toFixed(2)} A`,
        tone: mod.currentBuriedInStiction ? "orange" : "ink"
      },
      {
        label: "Tactile Lead",
        value: `${(ramp.leadMarginRatio * 100).toFixed(0)}%`,
        unit: "pre-drop",
        tone: "green"
      }
    ];
  },
  getHandles(safe: SafeRect, state): DragHandle[] {
    const { fn, ft, stictionNm } = evaluateTactile(state.sim, state.params);
    const layout = getLayout(safe, state);
    state.sim.layoutMode = layout.layoutMode;
    state.sim.fnTrackTop = layout.fnTrackTop;
    state.sim.fnTrackBot = layout.fnTrackBot;

    const candidates: DragHandle[] = [];

    if (layout.layoutMode === "gelsight") {
      const tFn = clamp((fn - 1.0) / 14.0, 0, 1);
      const fyPx = layout.fnTrackBot - tFn * Math.max(20, layout.fnTrackBot - layout.fnTrackTop);
      candidates.push({
        id: "force-handle",
        x: clamp(layout.fnTrackX, layout.innerX + 16, layout.innerX + layout.innerW - 16),
        y: clamp(fyPx, layout.innerY + 16, layout.innerY + layout.innerH - 16),
        radius: 8,
        label: `F_n=${fn.toFixed(1)} N`
      });
    } else {
      const fxPx = clamp(layout.forceOriginX + ft * (layout.rightW < 340 ? 11 : 16), layout.rightX + 18, layout.rightX + layout.rightW - 18);
      const fyPx = clamp(layout.forceOriginY - fn * (layout.topH < 120 ? 2.2 : 3.6), layout.hertzY + 20, layout.forceOriginY - 6);
      candidates.push({
        id: "force-handle",
        x: fxPx,
        y: fyPx,
        radius: 8,
        label: layout.rightW < 340 ? `F_n=${fn.toFixed(1)} F_t=${ft.toFixed(1)}` : `F_n=${fn.toFixed(1)}N · F_t=${ft.toFixed(1)}N`
      });
    }

    if (hasLayer(state, "race")) {
      const maxTq = 3.2;
      const sticX = clamp(
        layout.barX + (stictionNm / maxTq) * layout.barW,
        layout.barX + 6,
        layout.barX + layout.barW - 6
      );
      candidates.push({
        id: "stiction-handle",
        x: sticX,
        y: layout.stictionBarY + 8,
        radius: 7,
        label: `τ_s=${stictionNm.toFixed(1)} N·m`
      });
    }

    return candidates.filter((h) => isHandleFocused(state, h.id));
  },
  onDrag(handleId: string, ctx: PointerCtx, sim: TactileSimState) {
    if (handleId === "force-handle" && sim.layoutMode === "gelsight") {
      const span = Math.max(20, sim.fnTrackBot - sim.fnTrackTop);
      const t = clamp((sim.fnTrackBot - ctx.y) / span, 0, 1);
      sim.fn = Math.round((1.0 + t * 14.0) * 2) / 2;
      return;
    }
    const layout = getLayout(ctx.safe, {
      mode: sim.layoutMode === "full" ? "sandbox" : "guided",
      visibleLayers: sim.layoutMode === "two" ? ["gelsight", "hertz"] : ["gelsight", "hertz", "race"]
    });
    if (handleId === "force-handle") {
      const ftScale = layout.rightW < 340 ? 11 : 16;
      const fnScale = layout.topH < 120 ? 2.2 : 3.6;
      const nextFt = clamp((ctx.x - layout.forceOriginX) / ftScale, 0, 10.0);
      const nextFn = clamp((layout.forceOriginY - ctx.y) / fnScale, 1.0, 15.0);
      sim.ft = Math.round(nextFt * 20) / 20;
      sim.fn = Math.round(nextFn * 2) / 2;
    } else if (handleId === "stiction-handle") {
      const frac = clamp((ctx.x - layout.barX) / layout.barW, 0.2 / 3.2, 3.0 / 3.2);
      sim.stictionNm = Math.round(frac * 3.2 * 10) / 10;
    }
  },
  draw(ctx: CanvasRenderingContext2D, safe: SafeRect, state) {
    const { fn, ft, mu, modulusPa, stictionNm, hertz, cm, mod } = evaluateTactile(
      state.sim,
      state.params
    );
    const showGel = hasLayer(state, "gelsight");
    const showHertz = hasLayer(state, "hertz");
    const showRace = hasLayer(state, "race");
    const layout = getLayout(safe, state);
    state.sim.layoutMode = layout.layoutMode;
    state.sim.fnTrackTop = layout.fnTrackTop;
    state.sim.fnTrackBot = layout.fnTrackBot;

    const frameTitle =
      layout.layoutMode === "gelsight"
        ? "GelSight / DIGIT 120° RGB Stereo & Hertz Contact Patch"
        : layout.layoutMode === "two"
          ? "GelSight Shear Field & Cattaneo-Mindlin Partial Slip"
          : "Visuotactile GelSight/DIGIT & Cattaneo-Mindlin Slip";
    const frameSub =
      layout.layoutMode === "gelsight"
        ? `a = ${hertz.contactRadiusMm.toFixed(2)} mm · p₀ = ${hertz.peakPressureKpa.toFixed(0)} kPa`
        : layout.layoutMode === "two"
          ? `Stick c/a = ${(cm.stickRatio * 100).toFixed(0)}% · Slip Ring = ${(cm.slipRingAreaFraction * 100).toFixed(0)}%`
          : "Hertz + Partial-Slip Annulus vs Stribeck Stiction";

    const inner = drawPanelFrame(
      ctx,
      safe.x + layout.pad,
      safe.y + layout.pad,
      safe.w - layout.pad * 2,
      safe.h - layout.pad * 2,
      frameTitle,
      frameSub,
      PALETTE.purple
    );
    const innerBounds = { x: inner.x + 2, y: inner.y + 2, w: Math.max(60, inner.w - 4), h: Math.max(60, inner.h - 4) };

    // 1. Left/Top: 3-Directional RGB Photometric-Stereo GelSight/DIGIT Pad + 8x8 Shear Markers
    if (showGel) {
      const cacheKey = `${fn.toFixed(2)}_${Math.round(modulusPa)}`;
      let grid = state.sim.cachedGrid;
      if (!grid || state.sim.cachedKey !== cacheKey) {
        grid = computeGelSightImageAndMarkers(hertz, cm, ft, 44, 10.5);
        state.sim.cachedKey = cacheKey;
        state.sim.cachedGrid = grid;
      } else {
        const fresh = computeGelSightImageAndMarkers(hertz, cm, ft, 44, 10.5);
        grid = { ...grid, markers: fresh.markers };
      }

      drawRoundedBox(ctx, layout.padX - 4, layout.padY - 4, layout.padSize + 8, layout.padSize + 8, 10, {
        fill: "#0f172a",
        stroke: PALETTE.slate,
        lineWidth: 1.5
      });

      const n = grid.size;
      const cell = layout.padSize / n;
      for (let py = 0; py < n; py++) {
        for (let px = 0; px < n; px++) {
          const idx = (py * n + px) * 4;
          ctx.fillStyle = `rgb(${grid.rgbPixels[idx]},${grid.rgbPixels[idx + 1]},${grid.rgbPixels[idx + 2]})`;
          ctx.fillRect(layout.padX + px * cell, layout.padY + py * cell, Math.ceil(cell), Math.ceil(cell));
        }
      }

      const padCx = layout.padX + layout.padSize * 0.5;
      const padCy = layout.padY + layout.padSize * 0.5;
      const mmToPx = layout.padSize / (2 * grid.padHalfWidthMm);
      const aPx = hertz.contactRadiusMm * mmToPx;
      const cPx = cm.stickRadiusMm * mmToPx;

      ctx.save();
      if (aPx > 2 && cm.slipRingAreaFraction > 0.02) {
        ctx.beginPath();
        ctx.arc(padCx, padCy, aPx, 0, Math.PI * 2);
        if (cPx > 1) {
          ctx.arc(padCx, padCy, cPx, 0, Math.PI * 2, true);
        }
        ctx.fillStyle = cm.grossSlip ? "rgba(227, 73, 72, 0.34)" : "rgba(237, 161, 0, 0.28)";
        ctx.fill();
      }

      if (aPx > 1) {
        ctx.beginPath();
        ctx.arc(padCx, padCy, aPx, 0, Math.PI * 2);
        ctx.strokeStyle = "rgba(255, 255, 255, 0.9)";
        ctx.lineWidth = 1.6;
        ctx.setLineDash([4, 3]);
        ctx.stroke();
        ctx.setLineDash([]);
      }

      if (cPx > 1.5 && showHertz) {
        ctx.beginPath();
        ctx.arc(padCx, padCy, cPx, 0, Math.PI * 2);
        ctx.strokeStyle = "#34d399";
        ctx.lineWidth = 2;
        ctx.stroke();
      }

      for (const m of grid.markers) {
        const mx = padCx + m.xMm * mmToPx;
        const my = padCy + m.yMm * mmToPx;
        const vx = m.dxMm * mmToPx * 2.2;
        const vy = m.dyMm * mmToPx * 2.2;
        ctx.beginPath();
        ctx.arc(mx, my, 1.6, 0, Math.PI * 2);
        ctx.fillStyle = m.inSlipRing
          ? "#fbbf24"
          : m.inStickCore
            ? "#34d399"
            : "rgba(255,255,255,0.65)";
        ctx.fill();
        if (Math.hypot(vx, vy) > 1.5) {
          drawArrow(ctx, mx, my, mx + vx, my + vy, {
            color: m.inSlipRing ? "#f59e0b" : "#e2e8f0",
            lineWidth: 1.2,
            headLen: 4
          });
        }
      }
      ctx.restore();

      const infoLabel = showHertz
        ? `a=${hertz.contactRadiusMm.toFixed(1)} c=${cm.stickRadiusMm.toFixed(1)} · Slip ${(cm.slipRingAreaFraction * 100).toFixed(0)}%`
        : `a=${hertz.contactRadiusMm.toFixed(2)}mm · δ=${hertz.indentationDepthMm.toFixed(2)}mm`;
      const infoColor = showHertz
        ? cm.grossSlip
          ? PALETTE.red
          : cm.incipientSlip
            ? PALETTE.amber
            : PALETTE.green
        : PALETTE.blue;

      if (layout.sideInfoPad) {
        const infoX = layout.padX + layout.padSize + 14;
        const infoW = Math.max(80, layout.gelBox.x + layout.gelBox.w - infoX - 4);
        const infoBounds = { x: infoX, y: layout.gelBox.y, w: infoW, h: layout.gelBox.h };
        drawPillLabel(ctx, "GelSight 120° RGB", infoX + infoW * 0.5, layout.padY + 14, {
          color: PALETTE.ink,
          border: PALETTE.line,
          font: '600 9px ui-monospace, SFMono-Regular, Menlo, monospace',
          bounds: infoBounds
        });
        drawPillLabel(ctx, infoLabel, infoX + infoW * 0.5, layout.padY + 38, {
          color: infoColor,
          border: showHertz && cm.grossSlip ? PALETTE.red : PALETTE.line,
          font: '600 9px ui-monospace, SFMono-Regular, Menlo, monospace',
          bounds: infoBounds
        });
        drawPillLabel(ctx, `p₀=${hertz.peakPressureKpa.toFixed(0)}kPa · E*=${(modulusPa / 1000).toFixed(0)}kPa`, infoX + infoW * 0.5, layout.padY + 62, {
          color: PALETTE.sub,
          border: PALETTE.line,
          font: '600 8.5px ui-monospace, SFMono-Regular, Menlo, monospace',
          bounds: infoBounds
        });
      } else {
        drawPillLabel(ctx, layout.stacked ? "GelSight 120° RGB" : "GelSight / DIGIT 120° RGB Stereo", padCx, layout.padY - 14, {
          color: PALETTE.ink,
          border: PALETTE.line,
          font: '600 9.5px ui-monospace, SFMono-Regular, Menlo, monospace',
          bounds: layout.gelBox
        });
        drawPillLabel(ctx, infoLabel, padCx, layout.padY + layout.padSize + 16, {
          color: infoColor,
          border: showHertz && cm.grossSlip ? PALETTE.red : PALETTE.line,
          font: '600 9.5px ui-monospace, SFMono-Regular, Menlo, monospace',
          bounds: layout.gelBox
        });
      }

      // Spacious vertical Normal Load gauge when GelSight-only is focused (Step 1)
      if (layout.layoutMode === "gelsight") {
        drawRoundedBox(ctx, layout.fnGaugeX, layout.padY - 4, layout.gaugeW, layout.padSize + 8, 12, {
          fill: "#f8fafc",
          stroke: PALETTE.line,
          lineWidth: 1.2
        });
        ctx.save();
        ctx.font = layout.stacked
          ? '600 9.5px Inter, ui-sans-serif, system-ui, sans-serif'
          : '600 10.5px Inter, ui-sans-serif, system-ui, sans-serif';
        ctx.fillStyle = PALETTE.ink;
        ctx.textAlign = "center";
        ctx.fillText(layout.stacked ? "Squeeze F_n" : "Normal Squeeze F_n", layout.fnTrackX, layout.padY + 14, Math.max(40, layout.gaugeW - 8));

        ctx.beginPath();
        ctx.moveTo(layout.fnTrackX, layout.fnTrackTop);
        ctx.lineTo(layout.fnTrackX, layout.fnTrackBot);
        ctx.strokeStyle = PALETTE.line;
        ctx.lineWidth = 6;
        ctx.lineCap = "round";
        ctx.stroke();

        const tFn = clamp((fn - 1.0) / 14.0, 0, 1);
        const fyPx = layout.fnTrackBot - tFn * Math.max(20, layout.fnTrackBot - layout.fnTrackTop);
        ctx.beginPath();
        ctx.moveTo(layout.fnTrackX, layout.fnTrackBot);
        ctx.lineTo(layout.fnTrackX, fyPx);
        ctx.strokeStyle = PALETTE.blue;
        ctx.lineWidth = 6;
        ctx.stroke();

        ctx.font = '600 9px ui-monospace, SFMono-Regular, Menlo, monospace';
        ctx.fillStyle = PALETTE.sub;
        ctx.fillText(`E*=${(modulusPa / 1000).toFixed(0)} kPa`, layout.fnTrackX, layout.padY + layout.padSize - 4, Math.max(40, layout.gaugeW - 8));
        ctx.restore();
      }
    }

    // 2. Top-Right (or Middle on Mobile): Hertzian Pressure p(r) & Cattaneo-Mindlin Shear q(r) Cross-Section
    if (showHertz) {
      drawRoundedBox(ctx, layout.rightX, layout.hertzY, layout.rightW, layout.topH, 10, {
        fill: "#f8fafc",
        stroke: PALETTE.line,
        lineWidth: 1.2
      });
      ctx.save();
      ctx.font = layout.topH < 120
        ? '600 9.5px Inter, ui-sans-serif, system-ui, sans-serif'
        : '600 10.5px Inter, ui-sans-serif, system-ui, sans-serif';
      ctx.fillStyle = PALETTE.ink;
      ctx.textAlign = "left";
      ctx.fillText(
        layout.rightW < 300 ? "Hertz p(r) & Shear q(r)" : "Hertz p(r) & Cattaneo-Mindlin Shear q(r)",
        layout.rightX + 10,
        layout.hertzY + 14,
        Math.max(60, layout.rightW - 20)
      );

      const baseLineY = layout.hertzY + layout.topH - 18;
      const plotHalfW = layout.rightW * 0.36;
      const rMaxMm = 11.0;
      const maxCurveH = Math.max(24, layout.topH - 42);
      const pScale = maxCurveH / 280;

      // Subtle kPa reference grid and ticks (0, 140, 280 kPa)
      ctx.save();
      ctx.strokeStyle = PALETTE.line;
      ctx.lineWidth = 0.8;
      ctx.font = '500 8px ui-monospace, monospace';
      ctx.fillStyle = PALETTE.sub;
      ctx.textAlign = "left";
      for (const kpa of [0, 140, 280]) {
        if (kpa === 140 && maxCurveH < 36) continue;
        const gy = baseLineY - kpa * pScale;
        ctx.beginPath();
        ctx.moveTo(layout.forceOriginX - plotHalfW, gy);
        ctx.lineTo(layout.forceOriginX + plotHalfW, gy);
        ctx.stroke();
        ctx.fillText(kpa === 280 ? "280 kPa" : `${kpa}`, layout.rightX + 8, gy + 3);
      }
      ctx.restore();

      ctx.beginPath();
      ctx.moveTo(layout.forceOriginX - plotHalfW, baseLineY);
      for (let i = -36; i <= 36; i++) {
        const rMm = (i / 36) * rMaxMm;
        const pKpa = hertz.pressureAt(rMm / 1000) / 1000;
        const px = layout.forceOriginX + (rMm / rMaxMm) * plotHalfW;
        const py = baseLineY - pKpa * pScale;
        ctx.lineTo(px, py);
      }
      ctx.lineTo(layout.forceOriginX + plotHalfW, baseLineY);
      ctx.closePath();
      ctx.fillStyle = "rgba(42, 120, 214, 0.16)";
      ctx.fill();
      ctx.strokeStyle = PALETTE.blue;
      ctx.lineWidth = 1.8;
      ctx.stroke();

      ctx.beginPath();
      ctx.moveTo(layout.forceOriginX - plotHalfW, baseLineY);
      for (let i = -36; i <= 36; i++) {
        const rMm = (i / 36) * rMaxMm;
        const qKpa = Math.abs(cm.shearTractionAt(rMm / 1000)) / 1000;
        const px = layout.forceOriginX + (rMm / rMaxMm) * plotHalfW;
        const py = baseLineY - qKpa * pScale;
        ctx.lineTo(px, py);
      }
      ctx.lineTo(layout.forceOriginX + plotHalfW, baseLineY);
      ctx.closePath();
      ctx.fillStyle = cm.grossSlip ? "rgba(227, 73, 72, 0.28)" : "rgba(98, 80, 214, 0.25)";
      ctx.fill();
      ctx.strokeStyle = cm.grossSlip ? PALETTE.red : PALETTE.purple;
      ctx.lineWidth = 1.8;
      ctx.stroke();

      const fxPx = clamp(
        layout.forceOriginX + ft * (layout.rightW < 340 ? 11 : 16),
        layout.rightX + 18,
        layout.rightX + layout.rightW - 18
      );
      const fyPx = clamp(
        layout.forceOriginY - fn * (layout.topH < 120 ? 2.2 : 3.6),
        layout.hertzY + 20,
        layout.forceOriginY - 6
      );
      drawArrow(ctx, fxPx, fyPx, layout.forceOriginX, baseLineY - 2, {
        color: cm.grossSlip ? PALETTE.red : PALETTE.blue,
        lineWidth: 2.2,
        headLen: 7
      });
      ctx.font = '600 9px ui-monospace, SFMono-Regular, Menlo, monospace';
      ctx.fillStyle = PALETTE.blue;
      ctx.textAlign = "left";
      ctx.fillText(`p₀=${hertz.peakPressureKpa.toFixed(0)}kPa`, layout.rightX + 10, baseLineY + 11);
      ctx.fillStyle = PALETTE.purple;
      ctx.textAlign = "right";
      ctx.fillText(
        `q(r) ≤ μF_n=${(mu * fn).toFixed(2)}N`,
        layout.rightX + layout.rightW - 10,
        baseLineY + 11
      );
      ctx.restore();
    }

    // 3. Bottom-Right (or Bottom on Mobile): 3-Way Sensor Race (GelSight vs Motor Current Stribeck Deadband vs RGB)
    if (showRace) {
      drawRoundedBox(ctx, layout.rightX, layout.botY, layout.rightW, layout.botH, 10, {
        fill: "#ffffff",
        stroke: PALETTE.line,
        lineWidth: 1.2
      });
      ctx.save();
      ctx.font = layout.botH < 100
        ? '600 9.5px Inter, ui-sans-serif, system-ui, sans-serif'
        : '600 10.5px Inter, ui-sans-serif, system-ui, sans-serif';
      ctx.fillStyle = PALETTE.ink;
      ctx.textAlign = "left";
      ctx.fillText("Sensor Detection Race", layout.rightX + 10, layout.botY + 13);

      const barH = layout.botH < 95 ? 14 : 18;
      const rows = [
        {
          name: "GelSight",
          y: layout.gelSightBarY,
          frac: clamp(cm.slipRingAreaFraction, 0, 1),
          color: mod.tactileAlert ? PALETTE.green : PALETTE.blue,
          status: mod.tactileLabel
        },
        {
          name: "Motor I_m",
          y: layout.stictionBarY,
          frac: clamp(mod.loadTorqueNm / 3.2, 0, 1),
          color: mod.currentBuriedInStiction ? PALETTE.orange : PALETTE.ink,
          status: mod.currentLabel,
          showStiction: true
        },
        {
          name: "Occl. RGB",
          y: layout.rgbBarY,
          frac: mod.rgbAlert ? clamp(mod.objectDropMm / 5.0, 0.35, 1) : 0,
          color: mod.rgbAlert ? PALETTE.red : PALETTE.mute,
          status: mod.rgbLabel
        }
      ];

      for (const r of rows) {
        ctx.font = layout.rightW < 340
          ? '600 9px ui-monospace, SFMono-Regular, Menlo, monospace'
          : '600 10px ui-monospace, SFMono-Regular, Menlo, monospace';
        ctx.fillStyle = PALETTE.ink;
        ctx.textAlign = "left";
        ctx.fillText(r.name, layout.rightX + 8, r.y + barH * 0.65);

        drawRoundedBox(ctx, layout.barX, r.y, layout.barW, barH, 4, {
          fill: PALETTE.soft,
          stroke: PALETTE.line,
          lineWidth: 1
        });
        if (r.showStiction) {
          const deadW = clamp((stictionNm / 3.2) * layout.barW, 4, layout.barW);
          drawRoundedBox(ctx, layout.barX, r.y, deadW, barH, 4, {
            fill: "rgba(235, 104, 52, 0.16)",
            stroke: PALETTE.orange,
            lineWidth: 1,
            dash: [3, 2]
          });
        }
        const fillW = ft <= 1e-6 || r.frac <= 0 ? 0 : Math.max(4, r.frac * layout.barW);
        if (fillW > 0) {
          drawRoundedBox(ctx, layout.barX, r.y, fillW, barH, 4, {
            fill: `${r.color}33`,
            stroke: r.color,
            lineWidth: 1.3
          });
        }
        ctx.font = '600 8.5px ui-monospace, SFMono-Regular, Menlo, monospace';
        ctx.fillStyle = r.color === PALETTE.mute ? PALETTE.sub : r.color;
        ctx.textAlign = "right";
        ctx.fillText(r.status, layout.barX + layout.barW - 5, r.y + barH * 0.65, Math.max(30, layout.barW - 10));
      }

      if (cm.grossSlip) {
        drawBadge(
          ctx,
          `DROP (${mod.objectDropMm.toFixed(1)}mm)`,
          layout.rightX + layout.rightW - 60,
          layout.botY + 13,
          PALETTE.red,
          { bounds: { x: layout.rightX, y: layout.botY, w: layout.rightW, h: layout.botH } }
        );
      }
      ctx.restore();
    }

    // 4. Drag Handles (drawn after gauge & bar strokes so pills sit cleanly on top)
    const handles = this.getHandles!(safe, state);
    for (const h of handles) {
      const labelOffsetY =
        h.id === "stiction-handle"
          ? -18
          : layout.layoutMode === "gelsight" && h.y < layout.fnTrackTop + 28
            ? 20
            : -18;
      drawDragHandle(ctx, h, {
        hovered: state.hoveredHandle === h.id,
        active: state.activeHandle === h.id,
        accent: h.id === "force-handle" ? PALETTE.blue : PALETTE.orange,
        labelOffsetY,
        bounds: innerBounds
      });
    }
  },
  Inspector: TactileInspector
};
