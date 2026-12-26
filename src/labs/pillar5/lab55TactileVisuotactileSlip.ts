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
      id: "intro-1-wet-glass",
      kicker: "Contact & Tactile Physics",
      title: "Why Robot Fingers Need Skin When Cameras Get Blocked",
      body: "Pick up a cold, wet drinking glass and your fingertips feel faint micro-skids along the outer edge of your skin long before the glass ever starts sliding downward. That early outer-rim slip is **real physical contact mechanics**, not sensor noise. On real robot grippers, overhead and wrist cameras are routinely blocked by the mug handle or the gripper fingers right where contact happens.\n\nOn screen right now is the live camera view inside a **GelSight / DIGIT** visuotactile fingertip: a soft silicone elastomer pad dotted with an array of painted tracking markers, paired with a vertical normal squeeze gauge $F_n$ (measured in newtons `N`). Because the sensor sits directly at the contact face, it watches skin indentation and surface stretch even when external cameras are completely occluded. Next, we see how three colored LEDs turn that dimple into 3D shape.",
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
      body: "Slide 1 introduced the soft silicone pad inside a GelSight or DIGIT fingertip. How does a single tiny camera hidden behind a slab of rubber measure exact 3D surface indentation without stereo lenses? The secret is **RGB photometric stereo**: three colored LEDs (Red, Green, and Blue) sit `120°` apart around the rim of the clear elastomer, shining sideways across a reflective metallic skin coating.\n\nWhen a curved object presses into the gel, every tilted slope on the dimple catches a unique mix of Red, Green, and Blue light. Look at the tri-color shaded circle on screen: pixel color $(I_R, I_G, I_B)$ converts directly into surface slope, letting the sensor reconstruct 3D indentation depth $\\delta$ and contact patch radius $a$ (in millimeters) with micron-level precision. Next, we see how squeeze force and gel softness size that contact patch.",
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
      body: "Slide 2 showed how photometric shading reveals the circular contact dimple on screen. Now connect that visual circle to real solid mechanics. When a curved object of radius $R$ presses with normal squeeze force $F_n$ into soft silicone of **effective elastic modulus** $E^*$ (measured in kilopascals `kPa`, where low $E^*$ feels like soft marshmallow and high $E^*$ feels like firm tire rubber), **Hertzian contact mechanics** predicts the exact patch radius $a = (3 F_n R / (4 E^*))^{1/3}$.\n\nNotice the cube-root scaling: softening the gel ($E^*$ down to `250 kPa` here) or squeezing harder widens the dashed white contact circle smoothly while shifting peak center pressure $p_0$ (`kPa`). Because this scaling is nonlinear, doubling normal force widens radius by only about `26%`. Next, we apply sideways pull to watch where slip begins inside that circular patch.",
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
      body: "Slide 3 pressed straight down onto the silicone fingertip. Now look at the new right-hand stress plot as sideways pull $F_t$ arrives. The blue dome $p(r)$ shows **normal contact pressure** as a function of distance $r$ from the center: pressure peaks at $r = 0$ and falls smoothly to zero right at the outer rim $r = a$. Because local Coulomb grip equals $\\mu p(r)$, grip is strongest in the middle and vanishes at the perimeter.\n\nWhen sideways pull $F_t$ builds, local sideways shear stress $q(r)$ (purple curve) hits the weak friction ceiling $\\mu p(r)$ around the outer rim first. That real physical effect creates **Cattaneo-Mindlin partial slip**: an inner green **stick core** of radius $c$ stays locked to the object, while an outer amber **partial-slip annulus** ($c < r \\le a$) begins micro-skidding. The slip-ring area fraction $1 - (c/a)^2$ gives a crisp early warning long before the object drops. Next, we compare fingertip skin against arm motor current.",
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
      body: "Slide 4 showed GelSight catching rim micro-slip early. A reasonable engineer might ask: why add delicate optical skin at the fingertip when every robot arm already measures motor current $I_m$ at its joints? Real robot joints transmit torque through high-ratio **harmonic-drive gearboxes**, which suffer from **Stribeck stiction** $\\tau_s$ (extra static breakaway friction from rest, just like shoving a heavy sofa before it begins to glide).\n\nLook at the bottom-right sensor panel on a fragile `2 N` grasp. The sideways pull at the fingertip creates joint torque $\\tau_{\\text{load}} = r_{\\text{arm}} F_t$, which sits completely inside the gearbox stiction deadband $\\tau_s$. Because that real hardware friction absorbs small loads before they ever reach the motor rotor, joint current reads `STICTION BLIND` while GelSight flags the amber slip ring immediately. Next, we race all three sensing modalities up to gross object drop.",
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
      body: "Slides 1 through 5 built every piece of contact sensing from Hertzian indentation to gearbox stiction. Now watch the live three-bar **sensor race** in the bottom right as tangential pull sweeps upward toward gross sliding ($F_t = \\mu F_n$). We track progress using **traction utilization** $F_t / (\\mu F_n)$, the fraction of available static grip consumed before `1.0` gross slip.\n\nNotice the dramatic timing gap across the three bars: **GelSight** sounds an early warning as soon as the amber slip ring covers `12%` of the contact disc, **Motor Current** wakes up only after load torque breaks past gearbox stiction $\\tau_s$, and an **Occluded RGB** camera reacts only after macroscopic object drop (`> 1.5 mm`). The **Tactile Lead** metric in the HUD measures how much safety margin fingertip skin buys before the grasp breaks loose. Next, you will run every experiment yourself.",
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
      body: "Let us start with pure normal indentation before any sideways shear arrives. On screen right now, the curved object presses lightly (`4.0 N`) into the silicone pad, forming a modest RGB photometric dimple surrounded by the dashed white contact circle of radius $a$. Remember from Slide 3 that Hertzian contact radius grows as the cube root of normal squeeze divided by elastomer stiffness, $a \\propto (F_n / E^*)^{1/3}$.\n\nNotice how the tri-color shading intensifies along the steeper slopes of the dimple as indentation deepens. Increase squeeze load or make the silicone elastomer softer until the contact patch radius expands clearly past `5.50 mm`.",
      tryPrompt:
        "Expand the Hertzian contact patch and RGB photometric dimple past `5.50 mm` by increasing squeeze force or softening the silicone elastomer.",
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
        prompt: "Expand the Hertzian contact patch radius to at least `5.50 mm` using normal load or gel softness.",
        hint: "Either raise the Normal Force slider (or drag the vertical force handle upward) or lower Elastomer stiffness E* so the ratio F_n / E* grows.",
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
        "You just verified Hertz's nonlinear cube-root indentation law directly inside an optical tactile fingertip. Raising normal force or softening the silicone elastomer increased $F_n / E^*$, spreading the dimple across a wider circular footprint while directional RGB LEDs converted the curved gel slope straight into pixel color gradients without needing any external camera view.",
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
          body: "Step 1 pressed straight down to create a circular contact patch with dome-shaped normal pressure $p(r)$ that peaks at the center and vanishes at the outer edge $r = a$. Now we bring in the right-hand stress plot to watch what happens when sideways shear $F_t$ pulls across the fingertip.\n\nBecause local static grip $\\mu p(r)$ drops to zero at the perimeter, sideways shear traction $q(r)$ (purple curve) hits the friction ceiling around the outer rim first and marches steadily inward. That **Cattaneo-Mindlin partial-slip annulus** shrinks the green stick core $c = a(1 - |F_t|/(\\mu F_n))^{1/3}$ while the center still holds fast. Next, grow that early warning ring yourself without dropping the object.",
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
      body: "On screen right now, the fingertip holds a firm `6.0 N` normal squeeze with barely any sideways shear, so almost the entire contact patch sits inside the green stick core (`PURE STICK`). Remember that outer-rim micro-slip begins immediately as shear traction $q(r)$ reaches the weak perimeter ceiling $\\mu p(r)$.\n\nBuild an unmistakable **incipient-slip** regime without crossing into gross drop: increase sideways shear (or reduce surface friction) so the amber outer slip ring expands past `35%` of the contact area while a cohesive green stick core ($c > 0$) still holds the object securely, then complete the Concept Check.",
      tryPrompt:
        "Drive the grasp into a clear incipient-slip state (outer amber slip ring `>= 35%` while the green stick core still holds without gross slip), then complete the Concept Check.",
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
        prompt: "Create an incipient-slip state where the outer partial-slip ring covers at least `35%` of the patch while the inner stick core remains intact.",
        hint: "Increase Tangential Shear (or drag the force arrow rightward) gradually until the amber ring grows past 35%, stopping before traction reaches full gross slip.",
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
        "You just created Cattaneo-Mindlin partial slip right on the elastomer surface. Raising tangential load pushed shear traction against the vanishing friction ceiling $\\mu p(r)$ around the outer perimeter, making outer tracking dots lag behind the still-locked inner core. Observing that growing amber annulus lets a robot sense imminent drop while the center still grips firmly.",
      microCheck: {
        question:
          "As tangential pull $F_t$ increases from zero on a spherical fingertip pressed against a soft elastomer pad, where does Cattaneo-Mindlin micro-slip begin first?",
        options: [
          "Along the outer perimeter annulus ($c < r \\le a$), where normal pressure $p(r)$ approaches zero, then spreading inward toward the center.",
          "Right at the center point $r = 0$, where normal pressure $p_0$ reaches its peak.",
          "Simultaneously across the entire circular patch only after $|F_t|$ exceeds $\\mu F_n$.",
          "Along a single straight chord aligned with the blue photometric LED."
        ],
        correctIndex: 0,
        hint: "Check where the blue Hertz pressure dome $p(r)$ is smallest, making local Coulomb grip $\\mu p(r)$ easiest to overcome.",
        explanation:
          "Because Hertzian pressure $p(r) = p_0\\sqrt{1 - r^2/a^2}$ drops to zero at $r = a$, local static friction $\\mu p(r)$ is weakest at the outer rim, launching an inward-growing slip annulus well before gross sliding."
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
          body: "Step 2 showed GelSight tracking outer-rim micro-slip directly at the contact face. You might still wonder why a robot cannot save hardware cost by estimating fingertip shear from its existing joint motor currents $I_m$.\n\nNow look at the bottom-right three-bar comparison panel. Inside a real high-ratio harmonic-drive gearbox, **Stribeck stiction** $\\tau_s$ creates a static breakaway deadband. On a delicate `2 N` grasp of a berry or glass, fingertip torque $\\tau_{\\text{load}} = r_{\\text{arm}} |F_t|$ stays strictly below $\\tau_s$, hiding the entire shear load from the motor current sensor even while the object approaches slip.",
          callout:
            "Gearbox stiction masks gentle fingertip shear forces completely, making optical skin essential for fragile grasps.",
          presetPatch: { normalForceN: 2.0, tangentialForceN: 0.3, frictionMu: 0.45, elastomerModulusKpa: 420, stictionTorqueNm: 1.8, autoRamp: false },
          visibleLayers: ["gelsight", "hertz", "race"],
          focusHandles: [],
          hudIndices: [4, 5],
          autoPlay: false,
          camera: { scale: 1.06, nx: 0.56, ny: 0.58 }
        }
      ],
      body: "On screen right now, the gripper holds a fragile object with a gentle `2.0 N` normal squeeze while gearbox Stribeck stiction $\\tau_s$ sits at a realistic `1.8 N·m`. Notice the dashed orange stiction wall sitting across the **Motor Current** bar in the bottom right: any joint torque below that line never breaks static gear friction and leaves $I_m$ reading zero.\n\nIncrease sideways shear gently on this delicate grasp until **GelSight** triggers an incipient-slip warning while **Motor Current** stays completely blind inside the gearbox stiction deadband (without triggering gross slip), then complete the Concept Check.",
      tryPrompt:
        "Apply gentle sideways shear on this fragile grasp until **GelSight** flags incipient slip while **Motor Current** remains `STICTION BLIND` (before gross drop), then answer the Concept Check.",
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
        prompt: "Trigger an incipient-slip warning on GelSight while keeping joint motor current completely blind inside the gearbox stiction deadband.",
        hint: "Nudge Tangential Shear upward slightly from its low starting value while keeping shear below gross slip, watching GelSight turn amber while Current I_m stays STICTION BLIND.",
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
        "You just proved why proximal joint-torque sensing fails on delicate manipulation. Even as outer-rim micro-slip warned clearly on the fingertip camera, the induced joint torque $r_{\\text{arm}} F_t$ stayed trapped far beneath harmonic-drive breakaway stiction $\\tau_s$. Measuring contact deformation directly at the fingertip bypasses the entire transmission friction chain.",
      microCheck: {
        question:
          "A robot arm with a harmonic-drive gearbox holds a fragile strawberry at $F_n = 2.0\\,\\text{N}$. Why does its joint motor-current observer stay completely blind as the berry starts to slip?",
        options: [
          "The fingertip shear torque $\\tau_{\\text{load}} = r_{\\text{arm}} F_t$ falls inside the gearbox Stribeck stiction deadband $\\tau_s$, absorbing the force before motor current changes.",
          "GelSight RGB LEDs induce electromagnetic noise that cancels out motor phase current readings.",
          "Light normal forces drive the elastomer elastic modulus $E^*$ to infinity, freezing the arm.",
          "Joint current amplifiers automatically disable themselves whenever normal force is below `5 N`."
        ],
        correctIndex: 0,
        hint: "Compare the fingertip load torque $\\tau_{\\text{load}}$ against the dashed orange Stribeck stiction threshold $\\tau_s$ in the race panel.",
        explanation:
          "High-ratio gearboxes impose a real static friction threshold $\\tau_s$ between the arm link and the motor rotor. Delicate fingertip forces produce $\\tau_{\\text{load}} < \\tau_s$, making them invisible in joint current."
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
          body: "Step 3 proved that joint motor current misses delicate slip hidden under gearbox stiction. Modern tactile-VLA policies (such as **FACT** from Lab 5.1) therefore close a fast local reflex loop directly on the fingertip skin: as soon as the partial-slip ring reaches $f_{\\text{ring}} = 1 - (c/a)^2 \\ge 12\\%$, the gripper increases normal squeeze $\\Delta F_n > 0$ to expand its static grip ceiling $\\mu F_n$ before gross sliding starts.\n\nNext, we run the full three-way sensor race all the way past the static friction boundary so you can compare exactly when GelSight, Motor Current, and an occluded RGB camera each detect a dropping object.",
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
      body: "Now bring Hertzian contact, Cattaneo-Mindlin rim slip, and gearbox stiction together in one complete sweep up to object drop. Right now the grasp starts safely in `PURE STICK` with `5.0 N` normal squeeze. As tangential pull climbs toward the Coulomb ceiling $\\mu F_n$, watch the three bars race across traction utilization $F_t / (\\mu F_n)$: first GelSight warns on early rim slip, then motor current wakes only after breaking stiction, and finally gross slip collapses the green stick core to $c = 0$.\n\nDrive the shear load all the way past static friction (either using **Auto Shear Ramp** plus **Play** or by dragging shear upward directly) to trigger **GROSS SLIP** and observe the full tactile lead margin.",
      tryPrompt:
        "Sweep sideways shear past the static friction limit (via **Auto Shear Ramp** + **Play** or direct force dragging) to collapse the stick core into **GROSS SLIP** and compare all three sensor bars.",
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
        prompt: "Push the contact all the way past static friction into gross sliding so the cohesive stick core collapses to zero.",
        hint: "Turn on Auto Shear Ramp and click Play, or increase Tangential Shear until traction utilization reaches 100% and Regime turns red GROSS SLIP.",
        check: (sim, params) => evaluateTactile(sim, params).cm.grossSlip,
        progressText: (sim, params) => {
          const { fn, ft, mu, cm } = evaluateTactile(sim, params);
          return `Utilization = ${((ft / Math.max(0.01, mu * fn)) * 100).toFixed(0)}% · ${cm.grossSlip ? "GROSS SLIP ✓" : Boolean(params.autoRamp) ? "Press Play to sweep..." : "Sweep or drag shear"}`;
        },
        insight:
          "Occluded RGB only fires after macroscopic object drop (> 1.5 mm), whereas GelSight warns at 12% slip-ring area."
      },
      whyExplanation:
        "You just watched the full transition from pure stick through partial slip into gross sliding. Once shear reached $\\mu F_n$, the inner stick core collapsed to $c = 0$ and the whole patch broke free, leaving an occluded wrist camera reacting only after visible drop. Triggering corrective normal squeeze $\\Delta F_n > 0$ on GelSight's `12%` partial-slip ring saves fragile objects with huge lead margin.",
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
      title: "Hertzian Contact Radius Scaling",
      question:
        "According to Hertzian contact mechanics $a = (3 F_n R / (4 E^*))^{1/3}$, if a gripper multiplies normal squeeze force $F_n$ by `8x` on the same silicone pad, how does contact patch radius $a$ change?",
      options: [
        "It grows by `8x` because contact radius scales linearly with normal force.",
        "It doubles (`2x`), because $8^{1/3} = 2$.",
        "It grows by $\\sqrt{8} \\approx 2.83\\times$ because circular area scales with $a^2$.",
        "It shrinks by half because soft silicone pulls inward under compression."
      ],
      correctIndex: 1,
      hint: "Compute the cube root of `8` inside the Hertzian radius relation $a \\propto F_n^{1/3}$.",
      explanation:
        "Because sphere-on-elastomer contact area grows nonlinearly with indentation depth, contact radius scales with the cube root of load ($F_n^{1/3}$), so `8x` normal force exactly doubles patch radius $a$.",
      presetPatch: { normalForceN: 7.0, tangentialForceN: 0.0, frictionMu: 0.45, elastomerModulusKpa: 420, stictionTorqueNm: 1.6, autoRamp: false },
      visibleLayers: ["gelsight"],
      camera: { scale: 1.12, nx: 0.48, ny: 0.5 }
    },
    {
      id: "lab55-q2",
      kicker: "Concept Check",
      title: "How GelSight Reconstructs 3D Surface Normals",
      question:
        "How do compact visuotactile fingertips like GelSight and DIGIT turn mechanical rubber indentation into crisp 3D surface geometry using only one internal camera?",
      options: [
        "They infer 3D shape strictly from joint motor current measurements.",
        "They triangulate wall-mounted laser beams reflected off the back of the gripper.",
        "Three `120°`-spaced internal RGB LEDs shade the deformed reflective gel so pixel color vectors invert directly into surface slopes (photometric stereo).",
        "They quantize fingertip pressure into `256` discrete text tokens before imaging."
      ],
      correctIndex: 2,
      hint: "Recall why the circular dimple on the left tactile panel displays distinct Red, Green, and Blue shading around its tilted slopes.",
      explanation:
        "Photometric stereo illuminates the reflective silicone surface from three separated azimuth angles (`0°`, `120°`, `240°`), allowing each pixel's $(I_R, I_G, I_B)$ brightness to map directly onto surface gradient $(\\partial z/\\partial x, \\partial z/\\partial y)$.",
      presetPatch: { normalForceN: 6.0, tangentialForceN: 0.2, frictionMu: 0.45, elastomerModulusKpa: 420, stictionTorqueNm: 1.6, autoRamp: false },
      visibleLayers: ["gelsight"],
      camera: { scale: 1.12, nx: 0.48, ny: 0.5 }
    },
    {
      id: "lab55-q3",
      kicker: "Concept Check",
      title: "Partial-Slip Ring Fraction Before Gross Drop",
      question:
        "In Cattaneo-Mindlin partial slip, what happens to the green stick core radius $c = a(1 - |F_t|/(\\mu F_n))^{1/3}$ and slip-ring fraction $f_{\\text{ring}} = 1 - (c/a)^2$ right as sideways shear $|F_t|$ reaches $\\mu F_n$?",
      options: [
        "Stick core radius $c$ expands larger than total contact radius $a$.",
        "Slip-ring fraction drops back to `0%` because friction resets.",
        "Peak center pressure $p_0$ drops to negative infinity.",
        "Stick core radius $c$ collapses to zero and $f_{\\text{ring}}$ hits `100%`, transitioning abruptly into gross sliding."
      ],
      correctIndex: 3,
      hint: "Substitute $|F_t| / (\\mu F_n) = 1$ into both formulas and interpret $c = 0$.",
      explanation:
        "When tangential pull saturates static friction across the entire contact disc, the cohesive inner stick core vanishes ($c = 0$, $f_{\\text{ring}} = 1$) and macroscopic gross sliding drops the object.",
      presetPatch: { normalForceN: 5.0, tangentialForceN: 2.2, frictionMu: 0.45, elastomerModulusKpa: 420, stictionTorqueNm: 1.6, autoRamp: false },
      visibleLayers: ["gelsight", "hertz", "race"],
      camera: { scale: 1.04, nx: 0.52, ny: 0.52 }
    },
    {
      id: "lab55-q4",
      kicker: "Concept Check",
      title: "Advantage of Fingertip Tactile Skin Over RGB",
      question:
        "Why can a visuotactile safety reflex command extra squeeze $\\Delta F_n > 0$ before an external wrist RGB camera detects a slipping coffee mug?",
      options: [
        "Fingertip pads observe outer-rim micro-slip ($f_{\\text{ring}} \\ge 12\\%$) directly at the contact interface with zero occlusion while the mug is still held, whereas RGB reacts only after visible macroscopic drop.",
        "Wrist RGB cameras cannot operate under indoor lighting when a gripper moves.",
        "Soft elastomer pads automatically raise surface friction $\\mu$ to infinity upon contact.",
        "External RGB cameras run slower than `0.1 Hz` on modern robot hardware."
      ],
      correctIndex: 0,
      hint: "Compare the physical event that triggers GelSight (`12%` partial slip) versus occluded RGB (`> 1.5 mm` object drop).",
      explanation:
        "Incipient outer-ring micro-slip appears continuously while the central stick core still holds the mug stationary, buying critical reflex lead time long before macroscopic sliding becomes visible to an occluded camera.",
      presetPatch: { normalForceN: 5.0, tangentialForceN: 1.1, frictionMu: 0.45, elastomerModulusKpa: 420, stictionTorqueNm: 1.6, autoRamp: false },
      visibleLayers: ["gelsight", "hertz", "race"],
      camera: { scale: 1.04, nx: 0.52, ny: 0.52 }
    },
    {
      id: "lab55-q5",
      kicker: "Concept Check",
      title: "Overcoming Stiction Blindness in Fragile Grasps",
      question:
        "A robot holds a delicate glass at $F_n = 2.0\\,\\text{N}$ on an arm whose harmonic drives have breakaway stiction $\\tau_s = 1.8\\,\\text{N}\\cdot\\text{m}$. Why is adding fingertip tactile skin far more effective than simply raising motor current amplifier gain?",
      options: [
        "Raising amplifier gain disables Hertzian contact physics inside the silicone pad.",
        "Fingertip shear torques sit strictly inside the $\\tau_s$ deadband where the true joint signal is zero; optical fingertip skin senses contact directly downstream of gearbox friction.",
        "Higher motor current gain drives surface friction $\\mu$ down to zero.",
        "Tactile pads eliminate gravitational pull acting on the glass."
      ],
      correctIndex: 1,
      hint: "Ask whether amplifying a zero signal trapped inside a mechanical stiction deadband can recover information.",
      explanation:
        "Amplifying motor current cannot recover fingertip forces absorbed by static gearbox stiction ($\\tau_{\\text{load}} < \\tau_s$). Placing optical sensing right at the fingertip decouples force measurement from upstream drivetrain friction.",
      presetPatch: { normalForceN: 2.0, tangentialForceN: 0.35, frictionMu: 0.45, elastomerModulusKpa: 420, stictionTorqueNm: 1.8, autoRamp: false },
      visibleLayers: ["gelsight", "hertz", "race"],
      camera: { scale: 1.06, nx: 0.56, ny: 0.58 }
    }
  ],
  diveDeeper: [
    {
      id: "dd-55-intro-1",
      slideId: "intro-1-wet-glass",
      title: "Why Proximal Vision Fails Under Self-Occlusion in Dexterous Grasping",
      category: "systems",
      markdown:
        "During in-hand manipulation, the robot's own fingers and the grasped object occlude the exact contact patch from wrist and head cameras. **GelSight** [@yuan2017gelsight] and **DIGIT** [@lambeta2020digit] invert the sensing geometry by mounting a compact camera *inside* the fingertip behind a soft elastomer skin, turning millimeter-scale contact mechanics into high-resolution tactile images immune to external lighting or line-of-sight occlusion.",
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
