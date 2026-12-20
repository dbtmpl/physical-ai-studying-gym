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
  const pad = 16;
  const innerX = safe.x + pad + 12;
  const innerY = safe.y + pad + 36;
  const innerW = Math.max(180, safe.w - pad * 2 - 24);
  const innerH = Math.max(180, safe.h - pad * 2 - 48);

  const showHertz = state ? hasLayer(state, "hertz") : true;
  const showRace = state ? hasLayer(state, "race") : true;
  const layoutMode: "gelsight" | "two" | "full" =
    !showHertz && !showRace ? "gelsight" : !showRace ? "two" : "full";
  const stacked = safe.w < 580 || safe.w < safe.h * 0.95;

  if (layoutMode === "gelsight") {
    const gap = stacked ? 12 : 22;
    const padSize = stacked
      ? clamp(Math.min(innerW * 0.56, innerH - 64), 120, 220)
      : clamp(Math.min(innerW * 0.58, innerH - 72), 150, 320);
    const gaugeW = stacked
      ? Math.max(92, innerW - padSize - gap)
      : clamp(innerW * 0.24, 118, 178);
    const totalW = padSize + gap + gaugeW;
    const groupX = innerX + Math.max(0, (innerW - totalW) * 0.5);
    const padX = groupX;
    const padY = innerY + Math.max(24, (innerH - padSize - 32) * 0.5);
    const fnGaugeX = padX + padSize + gap;
    const fnTrackX = fnGaugeX + gaugeW * 0.5;
    const fnTrackTop = padY + 34;
    const fnTrackBot = padY + padSize - 26;

    return {
      layoutMode,
      innerX,
      innerY,
      innerW,
      innerH,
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
    const gap = 10;
    const padFrac = layoutMode === "two" ? 0.44 : 0.34;
    const leftH = Math.max(92, Math.floor(innerH * padFrac));
    const padSize = clamp(Math.min(innerW * 0.44, leftH - 22), 78, 170);
    const padX = innerX + (innerW - padSize) * 0.5;
    const padY = innerY + Math.max(12, (leftH - padSize) * 0.5);
    const remH = Math.max(96, innerH - leftH - gap);
    const topH = layoutMode === "two" ? remH : Math.max(58, Math.floor((remH - gap) * 0.52));
    const hertzY = innerY + leftH + gap;
    const botY = hertzY + topH + gap;
    const botH = layoutMode === "two" ? 0 : Math.max(58, remH - topH - gap);
    const forceOriginX = innerX + innerW * 0.5;
    const forceOriginY = hertzY + topH * 0.52;
    const barX = innerX + 94;
    const barW = Math.max(60, innerW - 110);
    const rowGap = clamp((Math.max(botH, 68) - 22) / 3, 18, 32);
    const gelSightBarY = botY + 18;
    const stictionBarY = gelSightBarY + rowGap;
    const rgbBarY = stictionBarY + rowGap;

    return {
      layoutMode,
      innerX,
      innerY,
      innerW,
      innerH,
      leftW: innerW,
      padSize,
      padX,
      padY,
      fnGaugeX: innerX,
      gaugeW: innerW,
      fnTrackX: forceOriginX,
      fnTrackTop: hertzY + 18,
      fnTrackBot: forceOriginY - 6,
      rightX: innerX,
      rightW: innerW,
      topH,
      botY,
      botH,
      forceOriginX,
      forceOriginY,
      barX,
      barW,
      gelSightBarY,
      stictionBarY,
      rgbBarY
    };
  }

  const leftW = Math.max(150, innerW * 0.45);
  const padSize = clamp(Math.min(leftW - 14, innerH - 72), 120, 290);
  const padX = innerX + (leftW - padSize) * 0.5;
  const padY = innerY + Math.max(24, (innerH - padSize - 32) * 0.5);

  const rightX = innerX + leftW + 14;
  const rightW = Math.max(150, innerW - leftW - 14);
  const topH = layoutMode === "two" ? innerH : Math.max(110, innerH * 0.52);
  const botY = innerY + topH + 12;
  const botH = layoutMode === "two" ? 0 : Math.max(90, innerH - topH - 12);

  // Force handle anchor inside top-right Hertz cross-section box
  const forceOriginX = rightX + rightW * 0.5;
  const forceOriginY = innerY + (layoutMode === "two" ? topH * 0.54 : topH * 0.42);

  // Stiction threshold bar geometry inside bottom-right box
  const barX = rightX + 94;
  const barW = Math.max(60, rightW - 110);
  const rowGap = clamp((Math.max(botH, 90) - 36) / 3, 28, 42);
  const gelSightBarY = botY + 28;
  const stictionBarY = gelSightBarY + rowGap;
  const rgbBarY = stictionBarY + rowGap;

  return {
    layoutMode,
    innerX,
    innerY,
    innerW,
    innerH,
    leftW,
    padSize,
    padX,
    padY,
    fnGaugeX: rightX,
    gaugeW: rightW,
    fnTrackX: forceOriginX,
    fnTrackTop: innerY + 26,
    fnTrackBot: forceOriginY - 8,
    rightX,
    rightW,
    topH,
    botY,
    botH,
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
      id: "intro-1-hook",
      kicker: "Contact & Tactile Physics",
      title: "Why Robot Fingers Feel Slip Before Cameras See Anything Drop",
      body: "Lift a heavy wet glass and your fingertips feel the outer edge creep before the glass actually slips down: that outer **micro-slip is real-world contact physics**. On screen is a **GelSight** soft silicone fingertip pad lit by three colored RGB LEDs with a grid of surface marker dots beside the normal squeeze bar `F_n`, letting robots feel incipient slip warnings even when wrist cameras are blocked.",
      callout: "Detecting micro-slip along the outer rim warns a robot well before an object drops.",
      presetPatch: {
        normalForceN: 6.0,
        tangentialForceN: 0.2,
        frictionMu: 0.45,
        elastomerModulusKpa: 420,
        stictionTorqueNm: 1.6,
        autoRamp: true
      },
      visibleLayers: ["gelsight"],
      focusHandles: [],
      hudIndices: [0],
      autoPlay: true,
      camera: { scale: 1.12, nx: 0.44, ny: 0.50 }
    },
    {
      id: "intro-2-hertz",
      kicker: "Elastomer Mechanics",
      title: "Hertzian Contact Patches and RGB Photometric Stereo",
      body: "Pressing a curved object onto silicone (**modulus `E*`**, effective combined softness) with force `F_n` forms a circular dimple of radius `a = (3 F_n R / (4 E*))^(1/3)`. Inside GelSight and DIGIT, **RGB photometric stereo** places three colored LEDs 120° apart so light angles turn surface slope directly into RGB shading read by a tiny camera as crisp 3D depth.",
      callout: "Squeezing harder or softening the elastomer widens the circular Hertzian patch and its RGB-shaded dimple.",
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
      camera: { scale: 1.12, nx: 0.46, ny: 0.50 }
    },
    {
      id: "intro-3-visual",
      kicker: "Partial Slip Warning",
      title: "Reading the Pressure Bell and Amber Micro-Slip Ring",
      body: "Look at the blue Hertz pressure dome on the right: contact pressure peaks at the center (r = 0) and drops all the way to zero at the edge (r = a). When sideways shear F_t pulls on the object, local grip μ p(r) breaks first at the weak rim! Green center dots remain stuck inside stick radius c while amber outer dots creep and lag, forming a visible Cattaneo-Mindlin partial-slip annulus.",
      callout: "Amber dots lag inside the outer ring (c < r <= a) long before gross sliding (|F_t| >= μ F_n) drops the object.",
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
      camera: { scale: 1.08, nx: 0.50, ny: 0.50 }
    },
    {
      id: "intro-4-stiction",
      kicker: "Sensor Race",
      title: "Why Gearbox Stiction Blinds Motor Current on Delicate Grasps",
      body: "Compact **harmonic-drive** robot gearboxes exhibit **Stribeck stiction `τ_s`** (extra breakaway stick friction). On a delicate `2 N` grasp, fingertip shear torque `τ_load = r_arm · F_t` stays buried beneath that dashed orange deadband, blinding motor current `I_m` at zero. GelSight spots the real **Cattaneo-Mindlin** rim micro-slip at `12%` area and triggers a reflex squeeze before occluded RGB sees the drop.",
      callout: "Compare all three bars in the bottom-right race: GelSight warns early, Motor I_m hides in stiction, and RGB sees drop too late.",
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
      camera: { scale: 1.08, nx: 0.54, ny: 0.52 }
    }
  ],
  steps: [
    {
      id: "hertz-photometric",
      title: "Press the Gel: Hertzian Contact Patch",
      body: "We start by pressing a curved object into the soft elastomer pad before any sideways slip begins. Hertzian contact mechanics relates normal squeeze force `F_n` and elastomer stiffness `E*` to contact patch radius `a` as a cube root (`a ~ (F_n/E*)^(1/3)`). Raise **Normal Force** `F_n >= 7.0 N` (or soften `E*`) to expand the dashed white circle and RGB dimple past `a >= 5.50 mm`.",
      tryPrompt:
        "Raise **Normal Force** $F_n$ to $\\ge 7.0\\text{ N}$ (or soften **Elastomer** $E^*$) until the contact patch radius $a$ reaches $\\ge 5.50\\text{ mm}$.",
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
        prompt: "Raise F_n ≥ 7.0 N or soften Elastomer E* until contact radius a ≥ 5.50 mm",
        check: (sim, params) => {
          const { fn, hertz } = evaluateTactile(sim, params);
          return fn >= 7.0 || hertz.contactRadiusMm >= 5.5;
        },
        progressText: (sim, params) => {
          const { fn, modulusPa, hertz } = evaluateTactile(sim, params);
          return `a = ${hertz.contactRadiusMm.toFixed(2)} / 5.50 mm · F_n = ${fn.toFixed(1)} N · E* = ${(modulusPa / 1000).toFixed(0)} kPa`;
        },
        insight:
          "Contact radius scales as the cube root of F_n / E*, expanding the photometric RGB dimple without increasing shear."
      },
      whyExplanation:
        "Squeezing harder or softening the elastomer spread the indentation across a wider circle while shaded RGB highlights directly encoded the curved surface slope. Visuotactile fingers like GelSight and DIGIT turn this mechanical widening into camera images that let robotic grippers measure grasp force and object shape.",
      takeaway:
        "Higher normal force or softer elastomer expands the Hertzian contact radius as (F_n / E*)^(1/3) and widens the RGB stereo dimple.",
      formalization: {
        label: "Hertzian Contact Patch & Photometric Stereo",
        formula:
          "a = \\left(\\frac{3 F_n R}{4 E^*}\\right)^{\\!1/3}, \\qquad p(r) = p_0\\sqrt{1 - \\frac{r^2}{a^2}}, \\qquad p_0 = \\frac{3 F_n}{2\\pi a^2}",
        note: "GelSight [@yuan2017gelsight] and DIGIT [@lambeta2020digit] illuminate the deformed gel with $120^\\circ$-spaced RGB LEDs so pixel colors invert directly to surface normals.",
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
          body: "Step 1 pressed straight down, producing a dome-shaped pressure distribution p(r) that peaks in the middle and drops to zero at r = a. Now pull sideways with tangential shear F_t! Because local grip μ p(r) disappears at the outer rim r = a, micro-slip always starts around the perimeter and marches inward, shrinking the green stick core radius c = a(1 − |F_t|/(μ F_n))^(1/3).",
          callout: "Drag sideways shear next to grow the amber outer micro-slip ring while the center stays locked.",
          presetPatch: { normalForceN: 6.0, tangentialForceN: 0.9, frictionMu: 0.45, elastomerModulusKpa: 420, stictionTorqueNm: 1.6, autoRamp: false },
          visibleLayers: ["gelsight", "hertz"],
          focusHandles: [],
          hudIndices: [0, 2],
          autoPlay: false,
          camera: { scale: 1.08, nx: 0.50, ny: 0.50 }
        }
      ],
      body: "With the contact patch established, we apply sideways shear `F_t` to see where sliding starts. Because Hertzian normal pressure `p(r)` drops to zero at the edge `r = a`, friction breaks at the rim first and forms a Cattaneo-Mindlin partial-slip annulus. Drag the force arrow right until the amber outer ring covers `>= 35%` around the green stick core.",
      tryPrompt:
        "Raise **Tangential Shear** $F_t$ (or lower **Friction** $\\mu$) until the amber outer slip ring covers $\\ge 35\\%$ while the green stick core $c > 0$ remains intact.",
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
        prompt: "Push tangential shear until outer slip ring ≥ 35% while stick core c > 0",
        check: (sim, params) => {
          const { cm } = evaluateTactile(sim, params);
          return !cm.grossSlip && cm.stickRadiusMm > 0 && cm.slipRingAreaFraction >= 0.35;
        },
        progressText: (sim, params) => {
          const { cm } = evaluateTactile(sim, params);
          return `Slip ring ${(cm.slipRingAreaFraction * 100).toFixed(0)}% / 35% · Stick c/a ${(cm.stickRatio * 100).toFixed(0)}%${cm.grossSlip ? " (GROSS SLIP!)" : ""}`;
        },
        insight:
          "Micro-slip always initiates at the low-pressure rim r = a and grows inward long before |F_t| reaches μ F_n."
      },
      whyExplanation:
        "Adding sideways shear caused the low-pressure outer rim of the gel to micro-slip first while the high-pressure core held firm. Because tactile dot arrays track that growing amber annulus directly on the fingertip, a robot receives a clear early warning well before the whole grasp breaks loose.",
      microCheck: {
        question:
          "Under Cattaneo-Mindlin partial slip, where does micro-slip first initiate as tangential force F_t increases from zero?",
        options: [
          "At the outer perimeter annulus (c < r <= a), where normal pressure p(r) approaches zero, then grows inward toward r = 0",
          "At the center point r = 0, where normal pressure p_0 is highest",
          "Uniformly across the entire contact disc only after |F_t| > mu F_n",
          "Along a single horizontal line perpendicular to the RGB LEDs"
        ],
        correctIndex: 0,
        hint: "Look at the blue Hertz pressure curve p(r) near the contact edge r = a: where is the local friction limit μ p(r) weakest?",
        explanation:
          "Because Hertzian normal pressure p(r) = p_0 sqrt(1 - r^2/a^2) vanishes at the rim r = a, the local Coulomb limit mu p(r) is smallest at the boundary, initiating an inward-growing slip ring before gross slip."
      },
      takeaway:
        "Tangential shear creates an inward-growing partial-slip annulus at the contact rim long before gross sliding begins.",
      formalization: {
        label: "Cattaneo-Mindlin Partial-Slip Annulus",
        formula:
          "c = a\\left(1 - \\frac{|F_t|}{\\mu F_n}\\right)^{\\!1/3}, \\qquad f_{\\text{ring}} = 1 - \\left(\\frac{c}{a}\\right)^{\\!2}",
        note: "Where $c < r \\le a$, tangential shear saturates at $\\mu p(r)$ and $8\\times 8$ surface markers lag behind the cohesive stick core [@yuan2017gelsight].",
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
          body: "Wait: if shear pulls on the fingertip, shouldn't joint motors feel that torque automatically? Inside a high-ratio harmonic drive, breakaway static friction (Stribeck stiction τ_s) eats any torque below its threshold. On a light 2 N grasp, τ_load = r_arm |F_t| sits squarely below τ_s, blinding motor current I_m completely while GelSight flags the amber slip ring directly at the contact face.",
          callout: "Joint torque sensing cannot replace fingertip skin on fragile objects whose loads hide under gearbox stiction.",
          presetPatch: { normalForceN: 2.0, tangentialForceN: 0.3, frictionMu: 0.45, elastomerModulusKpa: 420, stictionTorqueNm: 1.8, autoRamp: false },
          visibleLayers: ["gelsight", "hertz", "race"],
          focusHandles: [],
          hudIndices: [4, 5],
          autoPlay: false,
          camera: { scale: 1.06, nx: 0.56, ny: 0.58 }
        }
      ],
      body: "If fingertip pads spot early rim slip, why can't a robot simply read shear forces from its joint motor current? Stribeck stiction `τ_s` is static breakaway friction inside a harmonic-drive gearbox that hides torques below a deadband. On a light `2 N` grasp, push `F_t > 0.20 N` so **GelSight** warns while **Motor I_m** stays trapped inside the dashed orange deadband.",
      tryPrompt:
        "Raise **Tangential Shear** $F_t$ past $0.20\\text{ N}$ so **GelSight** warns while **Motor** $I_m$ stays `BURIED IN STICTION`, then answer the Concept Check.",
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
        prompt: "Push F_t so GelSight detects incipient slip while Motor I_m remains buried in stiction",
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
        "On a gentle 2 N grasp, fingertip shear triggered an immediate tactile warning while joint motor current stayed completely flat inside the gearbox stiction deadband. This explains why joint-only torque sensing crushes or drops fragile items and why dexterous hands place optical tactile sensors directly at the fingertips.",
      microCheck: {
        question:
          "Why does a joint motor-current observer fail to detect slip on a delicate 2.0 N grasp?",
        options: [
          "The resulting joint torque τ_load = r_arm F_t is smaller than the gearbox Stribeck stiction deadband τ_s, masking the force signal",
          "GelSight LEDs interfere electromagnetically with motor phase currents",
          "Normal force F_n = 2.0 N drives the elastomer modulus E* to infinity",
          "Motor current sensors shut off whenever tangential shear is below 10 N"
        ],
        correctIndex: 0,
        hint: "Compare the load torque bar in Motor I_m against the dashed orange Stribeck stiction threshold τ_s.",
        explanation:
          "Gearbox static friction τ_s creates a torque deadband at the joint; delicate fingertip shear forces produce τ_load < τ_s and never register in motor current."
      },
      takeaway:
        "Gearbox Stribeck stiction blinds motor-current observers to delicate slip, making fingertip visuotactile sensing essential.",
      formalization: {
        label: "Stribeck Gearbox Stiction Deadband",
        formula: "\\tau_{\\text{load}} = r_{\\text{arm}}|F_t| < \\tau_s \\implies I_m = 0",
        note: "Harmonic-drive breakaway stiction $\\tau_s$ masks fingertip loads below $\\tau_s / r_{\\text{arm}}$, leaving proprioceptive observers blind on fragile grasps [@hogan1985].",
        citations: ["hogan1985"]
      }
    },
    {
      id: "tactile-vla-control",
      title: "Gross Slip & Tactile Safety Reflex",
      body: "Partial-slip physics and gearbox blindness explain why tactile-VLA policies like **FACT** fuse fingertip feedback into fast squeeze reflexes. Once shear hits `μ F_n`, the green stick core vanishes into gross slip before occluded RGB sees the drop. Run **Auto Shear Ramp** to race all three bars and watch GelSight fire at `12%` slip-ring area.",
      tryPrompt:
        "Toggle **Auto Shear Ramp** ON and press **Play** (or drag $F_t \\ge \\mu F_n$) to trigger gross slip and watch the full sensor race.",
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
        prompt: "Trigger gross slip (F_t ≥ μ F_n) via Auto Shear Ramp + Play or by dragging F_t",
        check: (sim, params) => evaluateTactile(sim, params).cm.grossSlip,
        progressText: (sim, params) => {
          const { fn, ft, mu, cm } = evaluateTactile(sim, params);
          return `F_t = ${ft.toFixed(2)} / ${(mu * fn).toFixed(2)} N · ${cm.grossSlip ? "GROSS SLIP (RGB Drop!)" : Boolean(params.autoRamp) ? "Press Play to sweep..." : "Ramp or drag F_t"}`;
        },
        insight:
          "Occluded RGB only fires after macroscopic object drop (> 1.5 mm), whereas GelSight warns at 12% slip-ring area."
      },
      whyExplanation:
        "Ramping shear past static friction collapsed the stick core to zero and caused macroscopic object drop before an occluded external camera could intervene. Closing a fast reflexive squeeze loop on early partial-slip readings gives tactile VLAs a crucial lead margin to save the grasp.",
      takeaway:
        "Closing the loop on incipient slip-ring fraction triggers corrective squeeze before gross slip and object drop occur.",
      formalization: {
        label: "Visuotactile Safety Reflex & Force Policies",
        formula:
          "f_{\\text{ring}} = 1 - \\left(\\frac{c}{a}\\right)^{\\!2} \\ge 0.12 \\implies \\Delta F_n > 0 \\quad (F_t < \\mu F_n)",
        note: "Wrist-wrench and visuotactile heads like FACT [@fact2026] pair Hogan compliance [@hogan1985] with early slip-ring feedback strictly before gross slip.",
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
        "According to Hertzian contact mechanics a = (3 F_n R / (4 E*))^(1/3), if you multiply normal squeeze force F_n by 8 while keeping elastomer stiffness E* fixed, how does patch radius a change?",
      options: [
        "It multiplies by 8× linearly.",
        "It doubles (2×), because 8^(1/3) = 2.",
        "It increases by sqrt(8) ≈ 2.83×.",
        "It shrinks by half because soft gel compresses inward."
      ],
      correctIndex: 1,
      hint: "Compute the cube root of 8 inside a ~ F_n^(1/3).",
      explanation:
        "Because sphere-on-elastomer contact area grows nonlinearly with squeeze depth, patch radius scales as F_n^(1/3), so 8× force doubles radius a.",
      presetPatch: { normalForceN: 7.0, tangentialForceN: 0.0, frictionMu: 0.45, elastomerModulusKpa: 420, stictionTorqueNm: 1.6, autoRamp: false },
      visibleLayers: ["gelsight"],
      camera: { scale: 1.12, nx: 0.48, ny: 0.5 }
    },
    {
      id: "lab55-q2",
      kicker: "Concept Check",
      title: "How GelSight Reconstructs 3D Surface Normals",
      question:
        "How do visuotactile pads like GelSight and DIGIT turn mechanical elastomer indentation into crisp 3D surface geometry?",
      options: [
        "They weigh the object using joint motor current alone.",
        "They project laser beams across the room from a wall-mounted stereo rig.",
        "Three 120°-spaced internal RGB LEDs shade the deformed gel so pixel color maps directly to surface slope (photometric stereo).",
        "They discretize force into 256 text tokens before rendering."
      ],
      correctIndex: 2,
      hint: "Look at the red, green, and blue lighting inside the left tactile camera view.",
      explanation:
        "Photometric stereo converts directional RGB shading intensities along the reflective elastomer surface directly into local normal gradients.",
      presetPatch: { normalForceN: 6.0, tangentialForceN: 0.2, frictionMu: 0.45, elastomerModulusKpa: 420, stictionTorqueNm: 1.6, autoRamp: false },
      visibleLayers: ["gelsight"],
      camera: { scale: 1.12, nx: 0.48, ny: 0.5 }
    },
    {
      id: "lab55-q3",
      kicker: "Concept Check",
      title: "Partial-Slip Ring Fraction Before Gross Drop",
      question:
        "In Cattaneo-Mindlin partial slip, what happens to the stick core radius c = a(1 - |F_t|/(μ F_n))^(1/3) and slip-ring fraction f_ring = 1 - (c/a)² right as shear |F_t| hits μ F_n?",
      options: [
        "Stick radius c grows larger than contact radius a.",
        "Slip-ring fraction drops to zero permanently.",
        "Normal pressure p_0 drops to negative infinity.",
        "Stick core c collapses to zero and f_ring reaches 100%, transitioning abruptly into gross sliding."
      ],
      correctIndex: 3,
      hint: "Substitute |F_t| / (μ F_n) = 1 into both formulas.",
      explanation:
        "When tangential pull saturates static friction across the whole disc, the cohesive stick core disappears completely and the object drops.",
      presetPatch: { normalForceN: 5.0, tangentialForceN: 2.2, frictionMu: 0.45, elastomerModulusKpa: 420, stictionTorqueNm: 1.6, autoRamp: false },
      visibleLayers: ["gelsight", "hertz", "race"],
      camera: { scale: 1.04, nx: 0.52, ny: 0.52 }
    },
    {
      id: "lab55-q4",
      kicker: "Concept Check",
      title: "Advantage of Fingertip Tactile Skin Over RGB",
      question:
        "Why can a tactile reflex trigger corrective squeeze ΔF_n > 0 before an external wrist RGB camera detects a dropped mug?",
      options: [
        "Tactile pads observe rim micro-slip (f_ring >= 12%) directly at the contact interface with zero occlusion, whereas RGB reacts only after >1.5 mm gross drop.",
        "Wrist RGB cameras cannot measure colors under indoor LED lighting.",
        "Tactile pads increase coefficient of friction μ automatically to infinity.",
        "RGB frames run slower than 0.1 Hz on modern robots."
      ],
      correctIndex: 0,
      hint: "Compare the trigger condition of GelSight versus occluded RGB in the sensor race chart.",
      explanation:
        "Incipient outer-ring micro-slip appears continuously while the mug is still securely held, giving tactile loops vital reaction lead time.",
      presetPatch: { normalForceN: 5.0, tangentialForceN: 1.1, frictionMu: 0.45, elastomerModulusKpa: 420, stictionTorqueNm: 1.6, autoRamp: false },
      visibleLayers: ["gelsight", "hertz", "race"],
      camera: { scale: 1.04, nx: 0.52, ny: 0.52 }
    },
    {
      id: "lab55-q5",
      kicker: "Concept Check",
      title: "Overcoming Stiction Blindness in Fragile Grasps",
      question:
        "Suppose a robot gripper holds a berry at F_n = 2 N with gearbox stiction τ_s = 1.8 Nm. Why is a tactile fingertip sensor more informative than raising motor current gain?",
      options: [
        "Raising gain disables Hertzian contact physics.",
        "Because fingertip shear torques sit well inside the τ_s deadband where motor current reads zero; optical pads bypass gearbox friction completely.",
        "Higher motor gain decreases friction coefficient μ to zero.",
        "Tactile pads eliminate gravity acting on the berry."
      ],
      correctIndex: 1,
      hint: "Ask whether torque signals hidden below τ_s ever escape a harmonic drive gearbox.",
      explanation:
        "Measuring deformation directly at the fingertip decouples sensing from upstream actuator and transmission stiction.",
      presetPatch: { normalForceN: 2.0, tangentialForceN: 0.35, frictionMu: 0.45, elastomerModulusKpa: 420, stictionTorqueNm: 1.8, autoRamp: false },
      visibleLayers: ["gelsight", "hertz", "race"],
      camera: { scale: 1.06, nx: 0.56, ny: 0.58 }
    }
  ],
  diveDeeper: [
    {
      id: "dd-hertz-cattaneo",
      title: "Hertzian Indentation & Cattaneo-Mindlin Partial Slip",
      category: "theory",
      markdown:
        "Integrating $p(r) = p_0\\sqrt{1 - r^2/a^2}$ over the circular disc $[0, a]$ recovers exactly $\\int_0^a 2\\pi r\\,p(r)\\,dr = F_n$. Superposing an opposing tangential traction inside $[0, c]$ keeps tangential displacement constant on the stick core while saturating $q(r) = \\mu p(r)$ across the outer slip ring $c < r \\le a$.",
      formula:
        "a = \\left(\\frac{3 F_n R}{4 E^*}\\right)^{\\!1/3}, \\quad p_0 = \\frac{3 F_n}{2\\pi a^2}, \\quad c = a\\left(1 - \\frac{|F_t|}{\\mu F_n}\\right)^{\\!1/3}",
      citations: ["yuan2017gelsight", "hogan1985"]
    },
    {
      id: "dd-photometric-stereo",
      title: "3-Color Photometric Stereo in GelSight & DIGIT",
      category: "architecture",
      markdown:
        "Both **GelSight** [@yuan2017gelsight] and **DIGIT** [@lambeta2020digit] embed a camera behind a reflective elastomer illuminated by three azimuthally separated LEDs ($0^\\circ, 120^\\circ, 240^\\circ$). Each pixel's RGB vector $(I_R, I_G, I_B)$ inverts directly to surface gradient $(\\partial z/\\partial x, \\partial z/\\partial y)$, while printed surface dot arrays track tangential shear displacement.",
      formula:
        "I_k(x,y) = \\rho_k\\,\\max\\!\\big(0,\\; \\mathbf{n}(x,y)\\cdot \\mathbf{l}_k\\big), \\qquad k \\in \\{R, G, B\\}",
      citations: ["yuan2017gelsight", "lambeta2020digit"]
    },
    {
      id: "dd-stribeck-vs-tactile",
      title: "Stribeck Gearbox Stiction vs Tactile Force Policies",
      category: "systems",
      markdown:
        "Joint current estimation suffers from a static Stribeck breakaway threshold $\\tau_s$ that masks small fingertip forces ($r_{\\text{arm}} F_t < \\tau_s$). Combining fingertip visuotactile slip observers with force/impedance policies [@hogan1985; @fact2026] closes the control loop directly at the contact interface.",
      formula:
        "\\tau_f(\\omega) = \\tau_c + (\\tau_s - \\tau_c)e^{-(\\omega/\\omega_s)^2} + b\\omega, \\qquad F_{t,\\text{warn}} \\ll \\mu F_n",
      citations: ["hogan1985", "fact2026"]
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
        x: clamp(layout.fnTrackX, safe.x + 20, safe.x + safe.w - 20),
        y: clamp(fyPx, safe.y + 20, safe.y + safe.h - 20),
        radius: 8,
        label: `F_n=${fn.toFixed(1)} N`
      });
    } else {
      const fxPx = clamp(layout.forceOriginX + ft * 16, layout.rightX + 20, layout.rightX + layout.rightW - 20);
      const fyPx = clamp(layout.forceOriginY - fn * 3.8, layout.innerY + 26, layout.forceOriginY - 8);
      candidates.push({
        id: "force-handle",
        x: fxPx,
        y: fyPx,
        radius: 8,
        label: `F_n=${fn.toFixed(1)}N · F_t=${ft.toFixed(1)}N`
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
        y: layout.stictionBarY + 9,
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
      const nextFt = clamp((ctx.x - layout.forceOriginX) / 16, 0, 10.0);
      const nextFn = clamp((layout.forceOriginY - ctx.y) / 3.8, 1.0, 15.0);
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

    const pad = 16;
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

    drawPanelFrame(
      ctx,
      safe.x + pad,
      safe.y + pad,
      safe.w - pad * 2,
      safe.h - pad * 2,
      frameTitle,
      frameSub,
      PALETTE.purple
    );

    // 1. Left: 3-Directional RGB Photometric-Stereo GelSight/DIGIT Pad + 8x8 Shear Markers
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

      drawRoundedBox(ctx, layout.padX - 6, layout.padY - 6, layout.padSize + 12, layout.padSize + 12, 12, {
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
        ctx.arc(mx, my, 1.8, 0, Math.PI * 2);
        ctx.fillStyle = m.inSlipRing
          ? "#fbbf24"
          : m.inStickCore
            ? "#34d399"
            : "rgba(255,255,255,0.65)";
        ctx.fill();
        if (Math.hypot(vx, vy) > 1.5) {
          drawArrow(ctx, mx, my, mx + vx, my + vy, {
            color: m.inSlipRing ? "#f59e0b" : "#e2e8f0",
            lineWidth: 1.3,
            headLen: 4.5
          });
        }
      }
      ctx.restore();

      drawPillLabel(ctx, "GelSight / DIGIT 120° RGB Stereo", padCx, layout.padY - 16, {
        color: PALETTE.ink,
        border: PALETTE.line
      });
      drawPillLabel(
        ctx,
        showHertz
          ? `a=${hertz.contactRadiusMm.toFixed(2)}mm · c=${cm.stickRadiusMm.toFixed(2)}mm · Slip ${(cm.slipRingAreaFraction * 100).toFixed(0)}%`
          : `Contact Patch a = ${hertz.contactRadiusMm.toFixed(2)} mm · Depth δ = ${hertz.indentationDepthMm.toFixed(2)} mm`,
        padCx,
        layout.padY + layout.padSize + 19,
        {
          color: showHertz
            ? cm.grossSlip
              ? PALETTE.red
              : cm.incipientSlip
                ? PALETTE.amber
                : PALETTE.green
            : PALETTE.blue,
          border: showHertz && cm.grossSlip ? PALETTE.red : PALETTE.line
        }
      );

      // Spacious vertical Normal Load gauge when GelSight-only is focused (Step 1)
      if (layout.layoutMode === "gelsight") {
        drawRoundedBox(ctx, layout.fnGaugeX, layout.padY - 6, layout.gaugeW, layout.padSize + 12, 12, {
          fill: "#f8fafc",
          stroke: PALETTE.line,
          lineWidth: 1.2
        });
        ctx.save();
        ctx.font = '600 10.5px Inter, ui-sans-serif, system-ui, sans-serif';
        ctx.fillStyle = PALETTE.ink;
        ctx.textAlign = "center";
        ctx.fillText("Normal Squeeze F_n", layout.fnTrackX, layout.padY + 14);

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

        ctx.font = '600 9.5px ui-monospace, SFMono-Regular, Menlo, monospace';
        ctx.fillStyle = PALETTE.sub;
        ctx.fillText(`E*=${(modulusPa / 1000).toFixed(0)} kPa`, layout.fnTrackX, layout.padY + layout.padSize - 4);
        ctx.restore();
      }
    }

    // 2. Top-Right: Hertzian Pressure p(r) & Cattaneo-Mindlin Shear q(r) Cross-Section
    if (showHertz) {
      drawRoundedBox(ctx, layout.rightX, layout.innerY, layout.rightW, layout.topH, 10, {
        fill: "#f8fafc",
        stroke: PALETTE.line,
        lineWidth: 1.2
      });
      ctx.save();
      ctx.font = '600 10.5px Inter, ui-sans-serif, system-ui, sans-serif';
      ctx.fillStyle = PALETTE.ink;
      ctx.textAlign = "left";
      ctx.fillText("Hertz p(r) & Cattaneo-Mindlin Shear q(r)", layout.rightX + 10, layout.innerY + 16);

      const baseLineY = layout.innerY + layout.topH - 22;
      const plotHalfW = layout.rightW * 0.4;
      const rMaxMm = 9.0;
      const pScale = clamp((layout.layoutMode === "two" ? 130 : 74) / Math.max(hertz.peakPressureKpa, 80), 0.12, 1.15);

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
        layout.forceOriginX + ft * 16,
        layout.rightX + 20,
        layout.rightX + layout.rightW - 20
      );
      const fyPx = clamp(
        layout.forceOriginY - fn * 3.8,
        layout.innerY + 26,
        layout.forceOriginY - 8
      );
      drawArrow(ctx, fxPx, fyPx, layout.forceOriginX, baseLineY - 2, {
        color: cm.grossSlip ? PALETTE.red : PALETTE.blue,
        lineWidth: 2.2,
        headLen: 8
      });
      ctx.font = '600 9.5px ui-monospace, SFMono-Regular, Menlo, monospace';
      ctx.fillStyle = PALETTE.blue;
      ctx.textAlign = "left";
      ctx.fillText(`p₀=${hertz.peakPressureKpa.toFixed(0)}kPa`, layout.rightX + 10, baseLineY + 13);
      ctx.fillStyle = PALETTE.purple;
      ctx.textAlign = "right";
      ctx.fillText(
        `μF_n=${(mu * fn).toFixed(2)}N`,
        layout.rightX + layout.rightW - 10,
        baseLineY + 13
      );
      ctx.restore();
    }

    // 3. Bottom-Right: 3-Way Sensor Race (GelSight vs Motor Current Stribeck Deadband vs RGB)
    if (showRace) {
      drawRoundedBox(ctx, layout.rightX, layout.botY, layout.rightW, layout.botH, 10, {
        fill: "#ffffff",
        stroke: PALETTE.line,
        lineWidth: 1.2
      });
      ctx.save();
      ctx.font = '600 10.5px Inter, ui-sans-serif, system-ui, sans-serif';
      ctx.fillStyle = PALETTE.ink;
      ctx.textAlign = "left";
      ctx.fillText("Sensor Detection Race", layout.rightX + 10, layout.botY + 16);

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
          frac: mod.rgbAlert ? clamp(mod.objectDropMm / 5.0, 0.35, 1) : 0.03,
          color: mod.rgbAlert ? PALETTE.red : PALETTE.mute,
          status: mod.rgbLabel
        }
      ];

      for (const r of rows) {
        ctx.font = '600 10px ui-monospace, SFMono-Regular, Menlo, monospace';
        ctx.fillStyle = PALETTE.ink;
        ctx.textAlign = "left";
        ctx.fillText(r.name, layout.rightX + 10, r.y + 11);

        drawRoundedBox(ctx, layout.barX, r.y, layout.barW, 18, 5, {
          fill: PALETTE.soft,
          stroke: PALETTE.line,
          lineWidth: 1
        });
        if (r.showStiction) {
          const deadW = clamp((stictionNm / 3.2) * layout.barW, 4, layout.barW);
          drawRoundedBox(ctx, layout.barX, r.y, deadW, 18, 5, {
            fill: "rgba(235, 104, 52, 0.16)",
            stroke: PALETTE.orange,
            lineWidth: 1,
            dash: [3, 2]
          });
        }
        const fillW = Math.max(4, r.frac * layout.barW);
        drawRoundedBox(ctx, layout.barX, r.y, fillW, 18, 5, {
          fill: `${r.color}33`,
          stroke: r.color,
          lineWidth: 1.3
        });
        ctx.font = '600 9px ui-monospace, SFMono-Regular, Menlo, monospace';
        ctx.fillStyle = r.color === PALETTE.mute ? PALETTE.sub : r.color;
        ctx.textAlign = "right";
        ctx.fillText(r.status, layout.barX + layout.barW - 5, r.y + 12);
      }

      if (cm.grossSlip) {
        drawBadge(
          ctx,
          `OBJECT DROPPING (${mod.objectDropMm.toFixed(1)} mm)`,
          layout.rightX + layout.rightW - 94,
          layout.botY + 15,
          PALETTE.red
        );
      }
      ctx.restore();
    }

    // 4. Drag Handles (drawn after gauge & bar strokes so pills sit cleanly on top)
    const handles = this.getHandles!(safe, state);
    for (const h of handles) {
      const labelOffsetY =
        h.id === "stiction-handle"
          ? -22
          : layout.layoutMode === "gelsight" && h.y < layout.fnTrackTop + 28
            ? 22
            : -18;
      drawDragHandle(ctx, h, {
        hovered: state.hoveredHandle === h.id,
        active: state.activeHandle === h.id,
        accent: h.id === "force-handle" ? PALETTE.blue : PALETTE.orange,
        labelOffsetY
      });
    }
  },
  Inspector: TactileInspector
};
