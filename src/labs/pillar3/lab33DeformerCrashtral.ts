import React from "react";
import {
  clamp,
  drawBadge,
  drawDragHandle,
  drawPanelFrame,
  drawPillLabel,
  drawRoundedBox,
  hasLayer,
  isHandleFocused,
  PALETTE
} from "../../components/canvasPrimitives";
import {
  evaluateCrashFrame,
  type CrashFrameState,
  type CrashModelKind,
  type CrashParams
} from "../../sim/contactCrash";
import type {
  DragHandle,
  HudMetric,
  LabDefinition,
  LabInspectorProps,
  LabParams,
  SafeRect
} from "../../types/lab";

const h = React.createElement;

export interface Lab33Sim {
  offsetX: number;
  impactDepth: number;
  liveTimeMs: number;
  lastParamTimeMs: number;
  hudTimeMs: number | null;
  lastShowEnergy: boolean;
}

function getEffectiveTimeMs(sim: Lab33Sim, params: LabParams): number {
  const paramT = Number(params.timeMs ?? 28);
  if (Math.abs(paramT - sim.lastParamTimeMs) > 1e-4) {
    sim.liveTimeMs = clamp(paramT, 0, 40);
    sim.lastParamTimeMs = paramT;
    sim.hudTimeMs = sim.liveTimeMs;
  }
  return sim.liveTimeMs;
}

function toCrashParams(sim: Lab33Sim, params: LabParams): CrashParams {
  return {
    v0Kmh: Number(params.v0Kmh ?? 56),
    offsetX: sim.offsetX,
    impactDepth: sim.impactDepth,
    sigmaY_MPa: Number(params.sigmaY ?? 340),
    weldThreshold: Number(params.weldThreshold ?? 0.62),
    timeMs: getEffectiveTimeMs(sim, params)
  };
}

function getCrashMapper(safe: SafeRect, showEnergy = false) {
  const pad = 16;
  const ax = safe.x + pad;
  const ay = safe.y + pad;
  const aw = Math.max(240, safe.w - pad * 2);
  const ah = Math.max(200, safe.h - pad * 2);

  const sideBySide = showEnergy && aw >= 560;
  const beamW = showEnergy ? (sideBySide ? Math.round(aw * 0.58) : aw) : aw;
  const beamH = showEnergy ? (sideBySide ? ah : Math.round(ah * 0.56)) : ah;
  const energyX = sideBySide ? ax + beamW + 12 : ax;
  const energyY = sideBySide ? ay : ay + beamH + 10;
  const energyW = sideBySide ? aw - beamW - 12 : aw;
  const energyH = sideBySide ? ah : ah - beamH - 10;

  return { ax, ay, aw, ah, beamW, beamH, energyX, energyY, energyW, energyH };
}

function worldToCanvas(inner: SafeRect) {
  // X in [-0.82, 0.82] m, Y in [-0.36, 0.36] m (top-down bumper coordinate)
  const xSpan = 1.64;
  const ySpan = 0.72;
  const scale = Math.min((inner.w - 36) / xSpan, (inner.h - 86) / ySpan);
  const ox = inner.cx;
  const oy = inner.cy + 14;
  const toPx = (wx: number, wy: number): [number, number] => [
    ox + wx * scale,
    oy - wy * scale
  ];
  const toWorld = (px: number, py: number): [number, number] => [
    (px - ox) / scale,
    (oy - py) / scale
  ];
  return { toPx, toWorld, scale, ox, oy };
}

const PATCH_COLORS = ["#2a78d6", "#6250d6", "#1baf7a", "#eda100", "#eb6834"];

const Lab33Inspector: React.FC<LabInspectorProps<Lab33Sim>> = ({ sim, params }) => {
  const model = String(params.model ?? "crashtral") as CrashModelKind;
  const cp = toCrashParams(sim, params);
  const frame = evaluateCrashFrame(cp, model);
  const gnnRef = evaluateCrashFrame(cp, "gnn");

  const W = 276;
  const H = 140;
  const px0 = 32;
  const py0 = H - 22;
  const pw = W - 44;
  const ph = H - 40;

  const series = frame.energySeries;
  const e0 = Math.max(1, frame.energy.eInitial_kJ);
  const eMax = Math.max(e0 * 1.32, ...series.map((s) => s.eTotal_kJ * 1.05));

  const xAt = (tMs: number) => px0 + (tMs / 40) * pw;
  const yAt = (eKj: number) => py0 - clamp(eKj / eMax, 0, 1) * ph;

  // Stacked areas: bottom = E_int, middle = E_int + W_fric, top = E_total
  const areaPath = (
    topVals: number[],
    botVals: number[]
  ): string => {
    const fwd = series
      .map((s, i) => `${i === 0 ? "M" : "L"} ${xAt(s.timeMs).toFixed(1)} ${yAt(topVals[i]).toFixed(1)}`)
      .join(" ");
    const rev = [...series]
      .reverse()
      .map((s, ri) => {
        const idx = series.length - 1 - ri;
        return `L ${xAt(s.timeMs).toFixed(1)} ${yAt(botVals[idx]).toFixed(1)}`;
      })
      .join(" ");
    return `${fwd} ${rev} Z`;
  };

  const eIntArr = series.map((s) => s.eInt_kJ);
  const eIntFricArr = series.map((s) => s.eInt_kJ + s.wFric_kJ);
  const eTotArr = series.map((s) => s.eTotal_kJ);
  const zeros = series.map(() => 0);

  const yE0 = yAt(e0);
  const curX = xAt(frame.timeMs);
  const rupturedCount = frame.welds.filter((w) => w.ruptured).length;
  const driftPct = frame.energy.relError * 100;
  const reductionPct =
    gnnRef.gnnCrossingSeverity > 1e-4
      ? clamp((1 - frame.crossingOverlap.reduce((a, b) => a + b * 1000, 0) / gnnRef.gnnCrossingSeverity) * 100, 0, 100)
      : 100;

  return h(
    "div",
    { style: { display: "flex", flexDirection: "column", gap: 8 } },
    h(
      "svg",
      { viewBox: `0 0 ${W} ${H}`, style: { width: "100%", height: "auto", display: "block" } },
      h("rect", {
        x: 1,
        y: 1,
        width: W - 2,
        height: H - 2,
        rx: 8,
        fill: "#f8fafc",
        stroke: PALETTE.line
      }),
      h(
        "text",
        { x: 10, y: 14, fontSize: 9.5, fontWeight: 700, fill: PALETTE.ink },
        "Work-Energy Balance (0..40 ms)"
      ),
      h("path", { d: areaPath(eIntArr, zeros), fill: "rgba(235, 104, 52, 0.45)" }),
      h("path", { d: areaPath(eIntFricArr, eIntArr), fill: "rgba(98, 80, 214, 0.38)" }),
      h("path", { d: areaPath(eTotArr, eIntFricArr), fill: "rgba(42, 120, 214, 0.35)" }),
      h("line", {
        x1: px0,
        y1: yE0,
        x2: px0 + pw,
        y2: yE0,
        stroke: PALETTE.ink,
        strokeWidth: 1.4,
        strokeDasharray: "4 3"
      }),
      h(
        "text",
        { x: px0 + 6, y: yE0 - 4, textAnchor: "start", fontSize: 8.5, fontWeight: 700, fill: PALETTE.ink },
        `E_0 = ${e0.toFixed(1)} kJ`
      ),
      h("line", { x1: curX, y1: 20, x2: curX, y2: py0, stroke: PALETTE.red, strokeWidth: 1.4 }),
      h("line", { x1: px0, y1: py0, x2: px0 + pw, y2: py0, stroke: PALETTE.line }),
      h(
        "text",
        { x: px0, y: H - 6, fontSize: 8.5, fill: PALETTE.sub },
        "Orange: E_int · Purple: W_fric · Blue: E_kin"
      )
    ),
    h(
      "div",
      {
        style: {
          display: "grid",
          gridTemplateColumns: "1fr 1fr",
          gap: 6,
          fontSize: 11
        }
      },
      h(
        "div",
        {
          style: {
            padding: "6px 8px",
            borderRadius: 8,
            background: PALETTE.soft,
            border: `1px solid ${PALETTE.line}`
          }
        },
        h("div", { style: { fontSize: 9.5, color: PALETTE.sub } }, "Shell Crossing"),
        h(
          "b",
          {
            style: {
              color: frame.maxCrossing_mm > 2 ? PALETTE.red : PALETTE.green,
              fontFamily: "ui-monospace, monospace"
            }
          },
          `${frame.maxCrossing_mm.toFixed(1)} mm (${reductionPct.toFixed(0)}% cut)`
        )
      ),
      h(
        "div",
        {
          style: {
            padding: "6px 8px",
            borderRadius: 8,
            background: PALETTE.soft,
            border: `1px solid ${PALETTE.line}`
          }
        },
        h("div", { style: { fontSize: 9.5, color: PALETTE.sub } }, "Energy Drift |dE|/E0"),
        h(
          "b",
          {
            style: {
              color: driftPct > 3 ? PALETTE.red : PALETTE.green,
              fontFamily: "ui-monospace, monospace"
            }
          },
          `${driftPct.toFixed(2)}% · Welds ${rupturedCount}/5`
        )
      )
    )
  );
};

export const lab33DeformerCrashtral: LabDefinition<Lab33Sim> = {
  slug: "deformer-crashtral",
  code: "3.3",
  pillarId: "pillar3",
  title: "Crash Foundation Models: DeFormer & Crashtral",
  shortTitle: "DeFormer & Crashtral",
  subtitle:
    "Double-wall bumper beam pole crash comparing GNN rollout drift & illegal crossings against DeFormer contact edges and Crashtral geodesic/weld tokens.",
  tags: ["ML Architecture", "2026 Frontier"],
  previewKind: "crash",
  controlsSummary:
    "Drag the Rigid Impact Pole horizontally (offsetX) & vertically (impactDepth), or scrub crash time t in [0, 40] ms.",
  landmarkPapers: [
    "sanchez2020gns",
    "pfaff2021",
    "deformer2026",
    "geotransolver2025",
    "crashtral2026",
    "carcrashnet2026"
  ],
  hasTransport: true,
  introPages: [
    {
      id: "intro-1-hook",
      kicker: "Crash Foundation Models",
      title: "Can Neural Networks Replace Hours of Car Crash Simulation?",
      body: "Automotive safety teams run nonlinear crash simulations taking hours each because steel bends plastically and hollow walls smash together in milliseconds. On screen, the circular rigid pole crushes a hollow double-wall steel bumper beam (solid curves) against the dashed ground-truth outline. Crash foundation models like DeFormer and Crashtral predict that folding orders of magnitude faster, provided they respect physical contact and energy balance.",
      callout: "Watch the rigid pole crush a double-wall steel bumper compared directly against dashed ground-truth lines.",
      presetPatch: {
        model: "deformer",
        v0Kmh: 62,
        sigmaY: 340,
        weldThreshold: 0.62,
        timeMs: 8
      },
      visibleLayers: ["beam"],
      focusHandles: [],
      hudIndices: [0, 1],
      autoPlay: true,
      camera: { scale: 1.14, nx: 0.5, ny: 0.52 }
    },
    {
      id: "intro-2-walls-welds",
      kicker: "Physical Setup",
      title: "Double-Wall Bumpers, Spot Welds, and Yield Strength",
      body: "A real bumper beam is a hollow box made of an outer steel wall (black curve) and an inner wall (gray curve) joined by discrete diamond spot welds. During impact, the beam slows down by turning initial kinetic energy E_0 = 0.5 * M * v_0^2 into internal plastic bending E_int and sliding friction W_fric. When shear pull between walls exceeds the weld limit, diamond connectors snap red (RUPTURED), changing how load flows to the cabin.",
      callout: "Diamond spot welds link outer and inner walls; snapping them decouples the two layers and shifts crumpling paths.",
      presetPatch: {
        model: "deformer",
        v0Kmh: 68,
        sigmaY: 340,
        weldThreshold: 0.58,
        timeMs: 28
      },
      visibleLayers: ["beam", "welds"],
      focusHandles: [],
      hudIndices: [1, 4],
      autoPlay: false,
      camera: { scale: 1.16, nx: 0.48, ny: 0.52 }
    },
    {
      id: "intro-3-gnn-failure",
      kicker: "Visual Guide",
      title: "Illegal Shell Crossings and the Work-Energy Chart",
      body: "Standard MeshGraphNets (GNN) pass messages only along fixed mesh edges wired at `t = 0`. When separate outer and inner bumper walls fly toward each other, nodes lack edges warning of impending contact, so the outer wall slices straight through the inner wall (red hatched zones). Those **shell crossings and any energy drift off `E_0` are neural rollout artifacts**, never real steel behavior.",
      callout: "Red hatched overlaps reveal unphysical interpenetration; any drift off the dashed E_0 line exposes energy leakage.",
      presetPatch: {
        model: "gnn",
        v0Kmh: 68,
        sigmaY: 300,
        weldThreshold: 0.62,
        timeMs: 32
      },
      visibleLayers: ["beam", "welds", "energyChart"],
      focusHandles: [],
      hudIndices: [2, 3],
      autoPlay: false,
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
    },
    {
      id: "intro-4-deformer-crashtral",
      kicker: "2026 Architectures",
      title: "Dynamic Contact Edges vs Direct Geodesic Snapshots",
      body: "Two leading designs fix crash failures differently. **DeFormer** rebuilds dynamic proximity contact edges between approaching walls at each step to keep energy drift below 1%. **Crashtral** groups million-element shells into **geodesic patches** (walking along the connected sheet, never jumping across air gaps) plus weld tokens to predict one direct snapshot in milliseconds, trading speed for drift on unseen oblique hits.",
      callout: "Compare DeFormer (< 1% drift, active green contact edges) against Crashtral (fast snapshot, sensitive to off-center hits).",
      presetPatch: {
        model: "crashtral",
        v0Kmh: 62,
        sigmaY: 340,
        weldThreshold: 0.56,
        timeMs: 32
      },
      visibleLayers: ["beam", "welds", "energyChart"],
      focusHandles: [],
      hudIndices: [0, 3],
      autoPlay: false,
      camera: { scale: 1.04, nx: 0.52, ny: 0.5 }
    }
  ],
  defaultParams: {
    model: "deformer",
    v0Kmh: 56,
    sigmaY: 340,
    weldThreshold: 0.62,
    timeMs: 28
  },
  controls: [
    {
      kind: "segment",
      key: "model",
      label: "Crash Surrogate Model",
      options: [
        { value: "gnn", label: "GNN (MGN)" },
        { value: "deformer", label: "DeFormer" },
        { value: "crashtral", label: "Crashtral" }
      ]
    },
    {
      kind: "slider",
      key: "v0Kmh",
      label: "Impact Speed v_0",
      min: 15,
      max: 90,
      step: 1,
      unit: "km/h"
    },
    {
      kind: "slider",
      key: "sigmaY",
      label: "Shell Yield sigma_y",
      min: 180,
      max: 650,
      step: 10,
      unit: "MPa"
    },
    {
      kind: "slider",
      key: "weldThreshold",
      label: "Spot-Weld Strength",
      min: 0.2,
      max: 1.0,
      step: 0.02,
      visibleWhen: (p) => String(p.model ?? "deformer") !== "gnn"
    },
    {
      kind: "slider",
      key: "timeMs",
      label: "Crash Time t",
      min: 0,
      max: 40,
      step: 0.5,
      unit: "ms"
    }
  ],
  presets: [
    {
      id: "gnn-failure",
      label: "GNN Illegal Shell Crossings",
      description: "Unlinked GNN shells interpenetrate and energy drifts upward past +20%.",
      params: { model: "gnn", v0Kmh: 68, sigmaY: 300, timeMs: 36 }
    },
    {
      id: "deformer-edges",
      label: "DeFormer Contact & Energy",
      description: "Dynamic proximity contact edges + physics-constrained rollout (< 1% energy error, zero crossing).",
      params: { model: "deformer", v0Kmh: 68, sigmaY: 300, timeMs: 36 }
    },
    {
      id: "crashtral-weld",
      label: "Crashtral Frontal Snapshot",
      description: "Direct geodesic/connector snapshot (trained at 56.3 km/h frontal) drifts on unseen oblique pole impacts.",
      params: { model: "crashtral", v0Kmh: 62, sigmaY: 340, weldThreshold: 0.52, timeMs: 32 }
    }
  ],
  initSim: (params) => {
    const t = Number(params.timeMs ?? 28);
    const sim: Lab33Sim = {
      offsetX: 0.08,
      impactDepth: 1.0,
      liveTimeMs: t,
      lastParamTimeMs: t,
      hudTimeMs: null,
      lastShowEnergy: false
    };
    lab33DeformerCrashtral.resetSim!(sim, params);
    return sim;
  },
  resetSim: (sim, params) => {
    const t = Number(params.timeMs ?? 28);
    const isCrashtralFrontalStart =
      String(params.model ?? "deformer") === "crashtral" &&
      Math.abs(Number(params.v0Kmh ?? 56) - 56) < 0.5;
    sim.offsetX = isCrashtralFrontalStart ? 0.0 : 0.08;
    sim.impactDepth = 1.0;
    sim.liveTimeMs = t;
    sim.lastParamTimeMs = t;
    sim.hudTimeMs = null;
  },
  stepSim: (sim, dt, params) => {
    // Sync with slider changes first
    getEffectiveTimeMs(sim, params);
    if (dt <= 0) return;
    sim.liveTimeMs += dt * 15;
    if (sim.liveTimeMs > 40) sim.liveTimeMs = 0;
  },
  getHud: (sim, params) => {
    const model = String(params.model ?? "crashtral") as CrashModelKind;
    const cp = toCrashParams(sim, params);
    const f: CrashFrameState = evaluateCrashFrame(cp, model);
    sim.hudTimeMs = f.timeMs;
    const ruptured = f.welds.filter((w) => w.ruptured).length;
    return [
      { label: "Crash Time", value: f.timeMs.toFixed(1), unit: "ms", tone: "blue" },
      { label: "Intrusion", value: (f.intrusion_m * 1000).toFixed(0), unit: "mm", tone: "ink" },
      {
        label: "Max Crossing",
        value: f.maxCrossing_mm.toFixed(1),
        unit: "mm",
        tone: f.maxCrossing_mm > 2 ? "red" : "green"
      },
      {
        label: "Energy Drift",
        value: `${(f.energy.relError * 100).toFixed(2)}%`,
        tone: f.energy.relError > 0.03 ? "red" : "green"
      },
      {
        label: "Ruptured Welds",
        value: `${ruptured}/5`,
        tone: ruptured > 0 ? "orange" : "purple"
      }
    ];
  },
  getHandles: (safe, state) => {
    const showEnergy = hasLayer(state, "energyChart");
    state.sim.lastShowEnergy = showEnergy;
    const g = getCrashMapper(safe, showEnergy);
    const inner: SafeRect = {
      x: g.ax + 12,
      y: g.ay + 36,
      w: Math.max(40, g.beamW - 24),
      h: Math.max(40, g.beamH - 48),
      cx: g.ax + g.beamW * 0.5,
      cy: g.ay + 36 + (g.beamH - 48) * 0.5,
      fullW: g.beamW,
      fullH: g.beamH
    };
    const map = worldToCanvas(inner);
    const model = String(state.params.model ?? "crashtral") as CrashModelKind;
    const frame = evaluateCrashFrame(toCrashParams(state.sim, state.params), model);
    const [px, py] = map.toPx(frame.poleX, frame.poleY);

    const allHandles: DragHandle[] = [
      {
        id: "pole_handle",
        x: clamp(px, inner.x + 20, inner.x + inner.w - 20),
        y: clamp(py, inner.y + 40, inner.y + inner.h - 24),
        radius: 10,
        label: `Pole x=${state.sim.offsetX.toFixed(2)}m`
      }
    ];
    return allHandles.filter((hd) => isHandleFocused(state, hd.id));
  },
  onDrag: (handleId, ctx, sim) => {
    if (handleId !== "pole_handle") return;
    const g = getCrashMapper(ctx.safe, sim.lastShowEnergy);
    const inner: SafeRect = {
      x: g.ax + 12,
      y: g.ay + 36,
      w: Math.max(40, g.beamW - 24),
      h: Math.max(40, g.beamH - 48),
      cx: g.ax + g.beamW * 0.5,
      cy: g.ay + 36 + (g.beamH - 48) * 0.5,
      fullW: g.beamW,
      fullH: g.beamH
    };
    const map = worldToCanvas(inner);
    const [wx, wy] = map.toWorld(ctx.x, ctx.y);
    sim.offsetX = clamp(wx, -0.45, 0.45);
    // Dragging closer/downward deepens pole impact stroke
    sim.impactDepth = clamp(1.25 - wy * 2.2, 0.5, 1.35);
  },
  draw: (ctx, safe, state) => {
    const showEnergy = hasLayer(state, "energyChart");
    const showWelds = hasLayer(state, "welds");
    state.sim.lastShowEnergy = showEnergy;
    const g = getCrashMapper(safe, showEnergy);
    const model = String(state.params.model ?? "crashtral") as CrashModelKind;
    const baseCp = toCrashParams(state.sim, state.params);
    const cp = {
      ...baseCp,
      timeMs: state.sim.hudTimeMs ?? baseCp.timeMs
    };
    const frame = evaluateCrashFrame(cp, model);

    const modelTitle =
      model === "gnn"
        ? "GNN (MeshGraphNets)"
        : model === "deformer"
        ? "DeFormer (Contact Corrector)"
        : "Crashtral (Geodesic + Weld Tokens)";
    const accent =
      model === "gnn" ? PALETTE.red : model === "deformer" ? PALETTE.green : PALETTE.purple;

    const inner = drawPanelFrame(
      ctx,
      g.ax,
      g.ay,
      g.beamW,
      g.beamH,
      `Double-Wall Bumper Crash: ${modelTitle}`,
      `t = ${frame.timeMs.toFixed(1)} ms · v_0 = ${cp.v0Kmh.toFixed(0)} km/h`,
      accent
    );

    ctx.save();
    ctx.beginPath();
    ctx.rect(inner.x, inner.y, inner.w, inner.h);
    ctx.clip();

    const map = worldToCanvas(inner);

    // Clamped side mounting brackets at x = +/- 0.7 m
    for (const side of [-0.7, 0.7]) {
      const [bx, byTop] = map.toPx(side, 0.14);
      const [, byBot] = map.toPx(side, -0.18);
      drawRoundedBox(ctx, bx - 7, byTop, 14, byBot - byTop, 3, {
        fill: "#e2e8f0",
        stroke: PALETTE.slate,
        lineWidth: 1.4
      });
    }

    // Ground truth faint dashed reference lines
    ctx.save();
    ctx.strokeStyle = PALETTE.mute;
    ctx.lineWidth = 1.2;
    ctx.setLineDash([4, 4]);
    ctx.beginPath();
    frame.nodeX.forEach((nx, i) => {
      const [px, py] = map.toPx(nx, frame.truthOuterY[i]);
      if (i === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    });
    ctx.stroke();
    ctx.beginPath();
    frame.nodeX.forEach((nx, i) => {
      const [px, py] = map.toPx(nx, frame.truthInnerY[i]);
      if (i === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    });
    ctx.stroke();
    ctx.restore();

    // Red hatched illegal shell-crossing overlap zones (especially visible in GNN)
    for (let i = 0; i < frame.nodeX.length - 1; i++) {
      if (frame.crossingOverlap[i] > 1e-4 || frame.crossingOverlap[i + 1] > 1e-4) {
        const [x0, yOut0] = map.toPx(frame.nodeX[i], frame.outerY[i]);
        const [x1, yOut1] = map.toPx(frame.nodeX[i + 1], frame.outerY[i + 1]);
        const [, yIn1] = map.toPx(frame.nodeX[i + 1], frame.innerY[i + 1]);
        const [, yIn0] = map.toPx(frame.nodeX[i], frame.innerY[i]);

        ctx.save();
        ctx.beginPath();
        ctx.moveTo(x0, yOut0);
        ctx.lineTo(x1, yOut1);
        ctx.lineTo(x1, yIn1);
        ctx.lineTo(x0, yIn0);
        ctx.closePath();
        ctx.fillStyle = "rgba(227, 73, 72, 0.34)";
        ctx.fill();
        ctx.strokeStyle = PALETTE.red;
        ctx.lineWidth = 1.3;
        ctx.stroke();
        ctx.restore();
      }
    }

    // DeFormer overlay: green/blue dynamic contact-edge springs
    if (model === "deformer") {
      for (const idx of frame.contactEdgeIndices) {
        const [ox, oy] = map.toPx(frame.nodeX[idx], frame.outerY[idx]);
        const [ix, iy] = map.toPx(frame.nodeX[idx], frame.innerY[idx]);
        ctx.beginPath();
        ctx.moveTo(ox, oy);
        ctx.lineTo(ix, iy);
        ctx.strokeStyle = PALETTE.green;
        ctx.lineWidth = 2;
        ctx.stroke();

        ctx.beginPath();
        ctx.arc(ox, oy, 2.8, 0, Math.PI * 2);
        ctx.arc(ix, iy, 2.8, 0, Math.PI * 2);
        ctx.fillStyle = PALETTE.blue;
        ctx.fill();
      }
    }

    // Crashtral overlay: colored geodesic patch token brackets
    if (model === "crashtral") {
      frame.geodesicPatches.forEach((p, idx) => {
        const pCol = PATCH_COLORS[idx % PATCH_COLORS.length];
        ctx.beginPath();
        for (let ni = p.startIdx; ni <= p.endIdx; ni++) {
          const [px, py] = map.toPx(frame.nodeX[ni], frame.outerY[ni]);
          if (ni === p.startIdx) ctx.moveTo(px, py - 8);
          else ctx.lineTo(px, py - 8);
        }
        ctx.strokeStyle = pCol;
        ctx.lineWidth = 3.2;
        ctx.lineCap = "round";
        ctx.stroke();
      });
    }

    // Draw Outer & Inner steel shells
    const drawShell = (yArr: number[], color: string) => {
      ctx.beginPath();
      frame.nodeX.forEach((nx, i) => {
        const [px, py] = map.toPx(nx, yArr[i]);
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      });
      ctx.strokeStyle = color;
      ctx.lineWidth = 3.4;
      ctx.lineJoin = "round";
      ctx.lineCap = "round";
      ctx.stroke();
    };
    drawShell(frame.outerY, PALETTE.ink);
    drawShell(frame.innerY, PALETTE.slate);

    // Draw 5 spot-weld connector diamond tokens
    for (const w of frame.welds) {
      const [wx, wOutY] = map.toPx(w.x, w.outerY);
      const [, wInY] = map.toPx(w.x, w.innerY);
      const midY = 0.5 * (wOutY + wInY);

      ctx.save();
      ctx.strokeStyle = w.ruptured ? PALETTE.red : model === "crashtral" ? PALETTE.purple : PALETTE.mute;
      ctx.lineWidth = 1.6;
      if (w.ruptured) ctx.setLineDash([2, 2]);
      ctx.beginPath();
      ctx.moveTo(wx, wOutY);
      ctx.lineTo(wx, wInY);
      ctx.stroke();
      ctx.restore();

      const sz = model === "crashtral" ? 6.5 : 4.5;
      ctx.save();
      ctx.translate(wx, midY);
      ctx.rotate(Math.PI / 4);
      ctx.fillStyle = w.ruptured ? PALETTE.red : w.stressRatio > 0.45 ? PALETTE.amber : "#ffffff";
      ctx.strokeStyle = w.ruptured ? PALETTE.red : PALETTE.ink;
      ctx.lineWidth = 1.5;
      ctx.fillRect(-sz, -sz, sz * 2, sz * 2);
      ctx.strokeRect(-sz, -sz, sz * 2, sz * 2);
      ctx.restore();

      if (w.ruptured && (showWelds || model === "crashtral" || model === "deformer")) {
        drawPillLabel(ctx, "RUPTURED", wx, midY + 18, {
          color: PALETTE.red,
          border: PALETTE.red,
          font: "700 8.5px ui-monospace, monospace",
          padX: 5,
          padY: 2
        });
      }
    }

    // Draw rigid impact pole
    const [polePx, polePy] = map.toPx(frame.poleX, frame.poleY);
    const poleRadPx = frame.poleRadius * map.scale;
    ctx.beginPath();
    ctx.arc(polePx, polePy, poleRadPx, 0, Math.PI * 2);
    ctx.fillStyle = "rgba(51, 65, 85, 0.16)";
    ctx.fill();
    ctx.strokeStyle = PALETTE.ink;
    ctx.lineWidth = 2.4;
    ctx.stroke();

    // Non-overlapping corner status badges inside inner panel
    const rupturedCount = frame.welds.filter((w) => w.ruptured).length;
    const statusText =
      model === "gnn"
        ? `Crossings: ${frame.crossingCount} nodes (${frame.maxCrossing_mm.toFixed(1)} mm)`
        : model === "deformer"
        ? `DeFormer: |dE|/E0 = ${(frame.energy.relError * 100).toFixed(2)}% · ${frame.contactEdgeIndices.length} edges · ${rupturedCount}/5 welds`
        : `Crashtral Snapshot: |dE|/E0 = ${(frame.energy.relError * 100).toFixed(2)}% · ${rupturedCount}/5 welds`;

    drawBadge(ctx, statusText, inner.x + inner.w * 0.5, inner.y + 18, accent);

    drawPillLabel(
      ctx,
      "Dashed: Ground-Truth FEA · Solid: Surrogate",
      inner.cx,
      inner.y + inner.h - 14,
      { color: PALETTE.sub, border: PALETTE.line }
    );

    ctx.restore();

    // Promoted Canvas Work-Energy Balance Panel (Step 3, Step 4 & Sandbox)
    if (showEnergy) {
      const driftPct = frame.energy.relError * 100;
      const eInner = drawPanelFrame(
        ctx,
        g.energyX,
        g.energyY,
        g.energyW,
        g.energyH,
        "Work-Energy Balance (0..40 ms)",
        `|dE|/E0 = ${driftPct.toFixed(2)}%`,
        driftPct > 3 ? PALETTE.red : PALETTE.green
      );

      ctx.save();
      ctx.beginPath();
      ctx.rect(eInner.x, eInner.y, eInner.w, eInner.h);
      ctx.clip();

      const px0 = eInner.x + 38;
      const pw = Math.max(60, eInner.w - 54);
      const py0 = eInner.y + 24;
      const ph = Math.max(60, eInner.h - 62);
      const series = frame.energySeries;
      const e0 = Math.max(1, frame.energy.eInitial_kJ);
      const eMax = Math.max(e0 * 1.32, ...series.map((s) => s.eTotal_kJ * 1.06));
      const xAt = (tMs: number) => px0 + (tMs / 40) * pw;
      const yAt = (eKj: number) => py0 + ph * (1 - clamp(eKj / eMax, 0, 1));

      const fillBand = (topVals: number[], botVals: number[], fill: string) => {
        if (series.length < 2) return;
        ctx.beginPath();
        series.forEach((s, i) => {
          const x = xAt(s.timeMs);
          const y = yAt(topVals[i]);
          if (i === 0) ctx.moveTo(x, y);
          else ctx.lineTo(x, y);
        });
        for (let i = series.length - 1; i >= 0; i--) {
          ctx.lineTo(xAt(series[i].timeMs), yAt(botVals[i]));
        }
        ctx.closePath();
        ctx.fillStyle = fill;
        ctx.fill();
      };

      const eIntArr = series.map((s) => s.eInt_kJ);
      const eIntFricArr = series.map((s) => s.eInt_kJ + s.wFric_kJ);
      const eTotArr = series.map((s) => s.eTotal_kJ);
      const zeros = series.map(() => 0);

      fillBand(eIntArr, zeros, "rgba(235, 104, 52, 0.42)");
      fillBand(eIntFricArr, eIntArr, "rgba(98, 80, 214, 0.36)");
      fillBand(eTotArr, eIntFricArr, "rgba(42, 120, 214, 0.32)");

      // Total energy trace
      ctx.beginPath();
      series.forEach((s, i) => {
        const x = xAt(s.timeMs);
        const y = yAt(s.eTotal_kJ);
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      });
      ctx.strokeStyle = accent;
      ctx.lineWidth = 2;
      ctx.stroke();

      // Axes
      ctx.strokeStyle = PALETTE.slate;
      ctx.lineWidth = 1.2;
      ctx.beginPath();
      ctx.moveTo(px0, py0);
      ctx.lineTo(px0, py0 + ph);
      ctx.lineTo(px0 + pw, py0 + ph);
      ctx.stroke();

      // Initial energy E_0 dashed line
      const yE0 = yAt(e0);
      ctx.save();
      ctx.strokeStyle = PALETTE.ink;
      ctx.lineWidth = 1.5;
      ctx.setLineDash([5, 3]);
      ctx.beginPath();
      ctx.moveTo(px0, yE0);
      ctx.lineTo(px0 + pw, yE0);
      ctx.stroke();
      ctx.restore();

      // Current time marker
      const curX = xAt(frame.timeMs);
      ctx.strokeStyle = PALETTE.red;
      ctx.lineWidth = 1.6;
      ctx.beginPath();
      ctx.moveTo(curX, py0);
      ctx.lineTo(curX, py0 + ph);
      ctx.stroke();

      ctx.font = '600 9.5px ui-monospace, monospace';
      ctx.fillStyle = PALETTE.ink;
      ctx.textAlign = "left";
      ctx.fillText(`E_0 = ${e0.toFixed(1)} kJ`, px0 + 6, Math.max(py0 + 10, yE0 - 6));
      ctx.fillStyle = PALETTE.sub;
      ctx.textAlign = "right";
      ctx.fillText("0", px0 - 5, py0 + ph + 3);
      ctx.fillText(`${eMax.toFixed(0)}`, px0 - 5, py0 + 6);
      ctx.textAlign = "center";
      ctx.fillText("0 ms", px0 + 12, py0 + ph + 14);
      ctx.fillText("40 ms", px0 + pw - 14, py0 + ph + 14);

      drawPillLabel(
        ctx,
        "Orange: E_int · Purple: W_fric · Blue: E_kin",
        eInner.cx,
        eInner.y + eInner.h - 10,
        { color: PALETTE.sub, border: PALETTE.line }
      );

      ctx.restore();
    }

    const handles = lab33DeformerCrashtral.getHandles!(safe, state);
    for (const hd of handles) {
      drawDragHandle(ctx, hd, {
        hovered: state.hoveredHandle === hd.id,
        active: state.activeHandle === hd.id,
        accent,
        labelOffsetY: -(hd.radius ?? 10) - 14
      });
    }
  },
  Inspector: Lab33Inspector,
  steps: [
    {
      id: "gnn-crossings",
      title: "Rollout Error & Illegal Shell Crossings",
      body: "We open this crash-surrogate arc with a classic graph network failure during high-speed impact. Message-passing GNNs update each node using only fixed mesh neighbors, so separate bumper walls cannot sense each other closing in. Scrub Crash Time past 26 ms and watch the black outer shell slice through the gray inner wall, lighting up red crossing zones.",
      tryPrompt:
        "Scrub **Crash Time t** past 26 ms (or press **Play**) to expose red hatched illegal shell crossings.",
      presetPatch: { model: "gnn", v0Kmh: 68, sigmaY: 300, weldThreshold: 0.62, timeMs: 6 },
      visibleControls: ["timeMs", "v0Kmh"],
      visibleLayers: ["beam"],
      focusHandles: ["pole_handle"],
      hudIndices: [0, 1, 2, 3],
      usesClock: true,
      autoPlay: false,
      resetSimOnEnter: true,
      goal: {
        prompt: "Advance Crash Time t until unlinked GNN shells interpenetrate by at least 4.0 mm",
        check: (sim, params) => {
          const f = evaluateCrashFrame(toCrashParams(sim, params), String(params.model ?? "gnn") as CrashModelKind);
          return f.maxCrossing_mm >= 4.0;
        },
        progressText: (sim, params) => {
          const f = evaluateCrashFrame(toCrashParams(sim, params), String(params.model ?? "gnn") as CrashModelKind);
          return `t = ${f.timeMs.toFixed(1)} ms · Max Crossing = ${f.maxCrossing_mm.toFixed(1)} / 4.0 mm`;
        },
        insight:
          "Fixed mesh edges ignore spatial proximity between separate walls, allowing the outer shell to pass straight through the inner shell."
      },
      takeaway:
        "Fixed-topology GNNs miss dynamically formed shell-to-shell collisions, causing illegal interpenetration and rollout drift.",
      whyExplanation:
        "Advancing the crash proved that standard graph networks only pass messages along fixed mesh edges, so separate walls pass straight through each other without feeling contact. Preventing these phantom crossings requires dynamic spatial proximity edges that detect newly colliding surfaces on the fly.",
      camera: { scale: 1.14, nx: 0.5, ny: 0.52 },
      formalization: {
        label: "Formalize Autoregressive GNN Rollout Drift",
        formula:
          "\\mathbf{a}_i^{(t)} = f_\\theta\\!\\left(\\mathbf{x}_i^{(t)}, \\mathcal{N}_{\\text{mesh}}(i)\\right), \\qquad g_{ij}(t) = (\\mathbf{x}_i - \\mathbf{x}_j)\\cdot\\mathbf{n} < 0",
        note: "Without dynamic proximity edges across separate shells, `GNS` and `MeshGraphNets` accumulate penetration and super-linear energy drift [@sanchez2020gns; @pfaff2021].",
        citations: ["sanchez2020gns", "pfaff2021"]
      }
    },
    {
      id: "spot-weld-rupture",
      title: "Spot-Weld Rupture & Load Decoupling",
      body: "Beyond preventing walls from passing through each other, a crash model must capture how fasteners fail under load. Spot welds are discrete steel nuggets joining the outer and inner bumper channels that snap once relative stretch exceeds their strength limit. Lower Spot-Weld Strength or yield stress until a diamond connector turns red and flashes RUPTURED.",
      tryPrompt:
        "Lower **Spot-Weld Strength** (or **Shell Yield sigma_y**) until at least one diamond weld snaps red.",
      presetPatch: { model: "deformer", v0Kmh: 68, sigmaY: 420, weldThreshold: 0.85, timeMs: 32 },
      visibleControls: ["weldThreshold", "sigmaY"],
      visibleLayers: ["beam", "welds"],
      focusHandles: ["pole_handle"],
      hudIndices: [4, 1, 2],
      usesClock: false,
      autoPlay: false,
      resetSimOnEnter: true,
      goal: {
        prompt: "Lower Spot-Weld Strength or sigma_y until at least 1 spot-weld ruptures",
        check: (sim, params) => {
          const f = evaluateCrashFrame(toCrashParams(sim, params), String(params.model ?? "deformer") as CrashModelKind);
          return f.welds.filter((w) => w.ruptured).length >= 1;
        },
        progressText: (sim, params) => {
          const f = evaluateCrashFrame(toCrashParams(sim, params), String(params.model ?? "deformer") as CrashModelKind);
          const n = f.welds.filter((w) => w.ruptured).length;
          return `Ruptured Welds: ${n} / 5 (goal >= 1) · max stress ratio = ${Math.max(...f.welds.map((w) => w.stressRatio)).toFixed(2)}`;
        },
        insight:
          "Severing overloaded welds releases elastic coupling between channels, letting the outer wall buckle locally before re-contact."
      },
      takeaway:
        "Spot-weld failure thresholds dynamically sever inter-shell couplings and redirect crash intrusion paths.",
      whyExplanation:
        "Weakening the connectors caused overloaded spot welds to snap, immediately decoupling the outer and inner bumper walls and changing how the beam folds. Real crash surrogates must model discrete fastener failure alongside continuous plasticity, or they will mispredict cabin intrusion.",
      camera: { scale: 1.14, nx: 0.5, ny: 0.52 },
      formalization: {
        label: "Formalize Spot-Weld Connector Rupture",
        formula:
          "r_{\\text{weld}} = \\frac{|\\Delta y_{\\text{out}} - \\Delta y_{\\text{in}}|}{\\delta_{\\text{ref}}}\\frac{\\sigma_{\\text{ref}}}{\\sigma_y} > \\tau_{\\text{weld}} \\implies k_{\\text{weld}} \\to 0",
        note: "Accurate crash surrogates must represent discrete connector severance alongside shell plasticity [@crashtral2026; @carcrashnet2026].",
        citations: ["crashtral2026", "carcrashnet2026"]
      }
    },
    {
      id: "deformer-corrector",
      title: "DeFormer Contact Edges & Energy Balance",
      bridgePages: [
        {
          id: "bridge-defects-to-deformer",
          kicker: "Concept Bridge",
          title: "Fixing Shell Crossings With Dynamic Proximity Edges",
          body: "Steps 1 and 2 surfaced two core failure modes in double-wall crashes: unlinked graph networks let steel sheets slice right through each other, and snapping spot welds decouple structural walls mid-impact. DeFormer solves this by rebuilding dynamic contact edges whenever non-adjacent shell patches approach closely, injecting green repulsion forces before crossing occurs. At the same time, its rollout enforces work-energy accounting so kinetic, plastic internal, and friction energies always sum to E_0 within 1%.",
          callout: "Dynamic proximity edges catch newly forming shell contacts on the fly; work-energy balance stops long-horizon drift.",
          presetPatch: { model: "deformer", v0Kmh: 56, sigmaY: 340, weldThreshold: 0.62, timeMs: 22 },
          visibleLayers: ["beam", "welds", "energyChart"],
          focusHandles: [],
          hudIndices: [2, 3],
          autoPlay: false,
          camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
        }
      ],
      body: "Knowing that fixed graphs cross shells and welds can snap, we now inspect how DeFormer stays physically consistent. DeFormer adds dynamic proximity contact edges between approaching walls and constrains rollouts to conserve total work and energy (`E_kin + E_int + W_fric = E_0`). Scrub Crash Time past `30 ms` to see green contact springs block overlap while the stacked energy chart holds flat at `E_0`.",
      tryPrompt:
        "Scrub **Crash Time t** past 30 ms (or toggle **GNN** vs **DeFormer**) and inspect the Work-Energy Balance chart on the right.",
      presetPatch: { model: "deformer", v0Kmh: 56, sigmaY: 340, weldThreshold: 0.62, timeMs: 10 },
      visibleControls: ["timeMs", "model"],
      visibleLayers: ["beam", "welds", "energyChart"],
      focusHandles: ["pole_handle"],
      hudIndices: [3, 2, 0, 1],
      usesClock: true,
      autoPlay: false,
      resetSimOnEnter: true,
      goal: {
        prompt: "Reach t >= 30 ms in DeFormer mode with active contact edges and energy drift < 1%",
        check: (sim, params) => {
          const m = String(params.model ?? "deformer") as CrashModelKind;
          const f = evaluateCrashFrame(toCrashParams(sim, params), m);
          return m === "deformer" && f.timeMs >= 30 && f.contactEdgeIndices.length >= 2 && f.energy.relError < 0.01;
        },
        progressText: (sim, params) => {
          const f = evaluateCrashFrame(toCrashParams(sim, params), String(params.model ?? "deformer") as CrashModelKind);
          return `t = ${f.timeMs.toFixed(1)}/30 ms · Edges: ${f.contactEdgeIndices.length} · Drift: ${(f.energy.relError * 100).toFixed(2)}%`;
        },
        insight:
          "Dynamic proximity edges prevent crossings while physics-constrained rollout keeps E_kin + E_int + W_fric locked to E_0."
      },
      takeaway:
        "Dynamic proximity contact edges plus physics-constrained rollout eliminate shell crossings and hold work-energy drift below 1%.",
      whyExplanation:
        "Running DeFormer through peak impact showed how dynamic proximity contact edges block shell overlap while physics-constrained rollout keeps energy drift below one percent. Enforcing work-energy balance prevents autoregressive neural predictors from drifting or exploding over long crash horizons.",
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 },
      formalization: {
        label: "Formalize Work-Energy Conservation & Contact Corrector",
        formula:
          "E_{\\text{kin}}(t) + E_{\\text{int}}(t) + W_{\\text{fric}}(t) = E_0 = \\tfrac{1}{2}M v_0^2 \\qquad (|\\Delta E|/E_0 < 1\\%)",
        note: "`DeFormer` combines `GeoTransolver` multi-scale slice tokens with a local proximity contact-edge corrector [@deformer2026; @geotransolver2025].",
        citations: ["deformer2026", "geotransolver2025"]
      }
    },
    {
      id: "crashtral-tokens",
      title: "Crashtral Geodesic Snapshots & Oblique Drift",
      bridgePages: [
        {
          id: "bridge-deformer-to-crashtral",
          kicker: "Concept Bridge",
          title: "Trading Time-Stepped Rollouts for Million-Element Snapshots",
          body: "DeFormer steps forward carefully in time, which keeps energy error tiny. Full passenger vehicles, however, contain millions of shell elements, making step-by-step prediction costly. Crashtral takes a different shortcut: it partitions the steel body into geodesic surface patches (grouped by distance along the sheet, not straight-line Euclidean distance) plus discrete weld tokens, and predicts a single deformed snapshot directly. Trained on centered ~56 km/h frontal hits, it runs fast, yet off-center oblique pole impacts push it out of distribution.",
          callout: "Geodesic patches avoid mixing inner and outer walls across thin air gaps, while single-shot prediction loses step-by-step conservation.",
          presetPatch: { model: "crashtral", v0Kmh: 56, sigmaY: 340, weldThreshold: 0.52, timeMs: 32 },
          visibleLayers: ["beam", "welds", "energyChart"],
          focusHandles: [],
          hudIndices: [3, 0],
          autoPlay: false,
          camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
        }
      ],
      body: "DeFormer steps forward accurately in time, so we finish by testing Crashtral's direct snapshot approach. Crashtral encodes shells into colored geodesic patch tokens plus spot-weld tokens and predicts one crash frame trained on centered `56 km/h` hits. Drag the impact pole sideways or raise speed to see its energy trace drift off the dashed `E_0` line.",
      tryPrompt:
        "Drag the **Pole** sideways (|x| >= 0.22 m) or raise **Impact Speed v_0**, then answer the Concept Check.",
      presetPatch: { model: "crashtral", v0Kmh: 56, sigmaY: 340, weldThreshold: 0.52, timeMs: 32 },
      visibleControls: ["v0Kmh", "model", "timeMs"],
      visibleLayers: ["beam", "welds", "energyChart"],
      focusHandles: ["pole_handle"],
      hudIndices: [3, 2, 4, 0],
      usesClock: true,
      autoPlay: false,
      resetSimOnEnter: true,
      goal: {
        prompt: "Shift the Pole off-center (|x| >= 0.22 m) or raise v_0 >= 72 km/h to expose >= 2.8% snapshot energy drift",
        check: (sim, params) => {
          const m = String(params.model ?? "crashtral") as CrashModelKind;
          const f = evaluateCrashFrame(toCrashParams(sim, params), m);
          return (Math.abs(sim.offsetX) >= 0.22 || Number(params.v0Kmh ?? 56) >= 72) && f.energy.relError >= 0.028;
        },
        progressText: (sim, params) => {
          const f = evaluateCrashFrame(toCrashParams(sim, params), String(params.model ?? "crashtral") as CrashModelKind);
          return `Pole x = ${sim.offsetX.toFixed(2)} m · v_0 = ${Number(params.v0Kmh ?? 56).toFixed(0)} km/h · Drift = ${(f.energy.relError * 100).toFixed(2)}%`;
        },
        insight:
          "Direct snapshot predictors trained at one canonical frontal speed drift when tested on unseen oblique pole offsets."
      },
      microCheck: {
        question:
          "Why does Crashtral exhibit noticeable energy drift and weld-rupture mismatch on unseen oblique pole impacts compared with DeFormer?",
        options: [
          "Crashtral solves explicit microsecond finite elements at inference time",
          "Crashtral predicts direct snapshots trained on canonical frontal hits without timestepping energy conservation",
          "Geodesic patches cannot represent steel Young's modulus",
          "DeFormer freezes all spot welds permanently"
        ],
        correctIndex: 1,
        hint: "Compare the Work-Energy curve of Crashtral (purple/red drift away from E_0) with DeFormer (< 1% error).",
        explanation:
          "Crashtral uses fast direct-snapshot prediction over geodesic surface patches and connector tokens trained near 56.3 km/h frontal impacts, without explicit timestepping conservation [@crashtral2026; @deformer2026]."
      },
      takeaway:
        "Direct-snapshot surrogates scale to million-element meshes but drift off E_0 under unseen oblique impacts without physics-constrained rollout.",
      whyExplanation:
        "Shifting the pole off-center exposed the tradeoff of direct-snapshot models like Crashtral: geodesic compression scales to million-element car bodies, yet single-shot predictions drift away from initial energy on unseen oblique hits. Frontier crash AI bridges this gap by combining fast geometric tokenization with physics-consistent constraints.",
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 },
      formalization: {
        label: "Formalize Geodesic Patch Snapshots vs Rollout Conservation",
        formula:
          "\\hat{\\mathbf{u}}(t_{\\text{snap}}) = \\mathcal{G}_\\theta\\!\\left(\\mathcal{P}_{\\text{geo}},\\; \\mathcal{T}_{\\text{weld}},\\; v_0\\right), \\qquad \\frac{|E_{\\text{total}} - E_0|}{E_0} \\sim 2\\text{--}6\\%",
        note: "Balancing `Crashtral` patch compression [@crashtral2026] with `DeFormer`/`CarCrashNet` energy-conserving rollouts [@deformer2026; @carcrashnet2026] defines the 2026 crashworthiness frontier.",
        citations: ["crashtral2026", "deformer2026", "carcrashnet2026"]
      }
    }
  ],
  masteryQuiz: [
    {
      id: "lab33-q1",
      kicker: "Concept Check",
      title: "Why Fixed-Topology GNNs Cross Shells",
      question:
        "Why does a standard MeshGraphNet (GNN) let the outer bumper wall pass illegally through the inner wall during a pole crash?",
      options: [
        "Standard GNNs delete gravity and mass from outer shell vertices.",
        "Graph edges always act as attractive springs pulling walls together.",
        "Steel yield strength σ_y is undefined on triangle meshes.",
        "Message passing uses only fixed rest-mesh edges, so approaching separate walls lack edges to exchange contact repulsion."
      ],
      correctIndex: 3,
      hint: "Ask which neighbors share edges with an outer-wall node at t = 0 before the gap closes.",
      explanation:
        "Fixed mesh adjacency connects neighbors along the same sheet, missing dynamically formed shell-to-shell collisions across air gaps until dynamic proximity edges are added.",
      presetPatch: { model: "gnn", v0Kmh: 68, sigmaY: 300, weldThreshold: 0.62, timeMs: 32 },
      visibleLayers: ["beam", "welds"],
      camera: { scale: 1.12, nx: 0.5, ny: 0.52 }
    },
    {
      id: "lab33-q2",
      kicker: "Concept Check",
      title: "Effect of Spot-Weld Rupture",
      question:
        "In a double-wall steel bumper beam, what happens physically right after an overloaded diamond spot weld ruptures?",
      options: [
        "Both steel walls fuse into one rigid solid slab.",
        "Load coupling between outer and inner walls disconnects locally, shifting buckling paths and intrusion.",
        "All kinetic energy instantly vanishes into zero heat and zero strain.",
        "The pole reverses direction without losing speed."
      ],
      correctIndex: 1,
      hint: "Think about the job of a spot weld tying two separate sheets of steel together.",
      explanation:
        "Severing a spot weld sets its connector stiffness to zero, releasing shear coupling between channels and redirecting plastic collapse locally.",
      presetPatch: { model: "deformer", v0Kmh: 68, sigmaY: 340, weldThreshold: 0.45, timeMs: 30 },
      visibleLayers: ["beam", "welds"],
      camera: { scale: 1.14, nx: 0.5, ny: 0.52 }
    },
    {
      id: "lab33-q3",
      kicker: "Concept Check",
      title: "Work-Energy Audit in Crash Rollouts",
      question:
        "During an unpowered pole crash with initial kinetic energy E_0 = 0.5 * M * v_0^2, what must the stacked sum E_kin + E_int + W_fric equal at every instant?",
      options: [
        "It must stay equal to initial kinetic energy E_0 (conservation of total work and energy).",
        "It must double every 10 milliseconds as plastic folds multiply.",
        "It must drop to zero once the outer wall contacts the pole.",
        "It must stay strictly below internal plastic energy E_int."
      ],
      correctIndex: 0,
      hint: "Check the horizontal dashed reference line across the stacked energy chart on the right.",
      explanation:
        "Kinetic energy converts into internal plastic deformation E_int and frictional dissipation W_fric, so their total must track E_0 closely (drift < 1% in DeFormer).",
      presetPatch: { model: "deformer", v0Kmh: 56, sigmaY: 340, weldThreshold: 0.62, timeMs: 30 },
      visibleLayers: ["beam", "welds", "energyChart"],
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
    },
    {
      id: "lab33-q4",
      kicker: "Concept Check",
      title: "DeFormer Contact Corrector Mechanism",
      question:
        "How does DeFormer prevent the interpenetration and long-horizon drift seen in baseline MeshGraphNets?",
      options: [
        "It freezes all nodes after t = 10 ms so shells cannot collide.",
        "It replaces the bumper with a single solid beam with zero air gap.",
        "It inserts dynamic proximity contact edges between approaching walls and applies a physics-constrained energy-preserving rollout.",
        "It doubles initial impact speed so collisions finish in one step."
      ],
      correctIndex: 2,
      hint: "Watch the green springs bridging outer and inner walls as the bumper folds.",
      explanation:
        "Dynamic contact edges sense spatial proximity across separate shells, stopping crossings, while physics-constrained rollout keeps energy drift below 1%.",
      presetPatch: { model: "deformer", v0Kmh: 56, sigmaY: 340, weldThreshold: 0.62, timeMs: 32 },
      visibleLayers: ["beam", "welds", "energyChart"],
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
    },
    {
      id: "lab33-q5",
      kicker: "Concept Check",
      title: "Why Geodesic Patch Tokens Matter",
      question:
        "In Crashtral, why are thin-walled car body meshes grouped by geodesic surface distance instead of straight-line Euclidean proximity?",
      options: [
        "Euclidean distance ignores steel density ρ in frontal hits.",
        "Geodesic patches guarantee zero energy drift under all unseen impact angles.",
        "Straight-line distance cannot be computed on 3D coordinates.",
        "Geodesic distance follows the sheet surface, preventing inner and outer walls separated by a thin air gap from merging into one token."
      ],
      correctIndex: 3,
      hint: "Imagine two parallel sheets of paper 5 mm apart: their Euclidean gap is tiny, while walking along the sheet around the seam is long.",
      explanation:
        "Thin double-wall shells lie close in 3D Euclidean space while being structurally distinct sheets; geodesic patching keeps separate walls and weld attachments cleanly separated.",
      presetPatch: { model: "crashtral", v0Kmh: 56, sigmaY: 340, weldThreshold: 0.52, timeMs: 32 },
      visibleLayers: ["beam", "welds", "energyChart"],
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
    }
  ],
  diveDeeper: [
    {
      id: "dd-gnn-drift",
      title: "GNS / MeshGraphNets Drift Limits",
      category: "architecture",
      markdown:
        "Graph Network Simulators [@sanchez2020gns] and `MeshGraphNets` [@pfaff2021] pass messages across local mesh edges. Over 40+ ms crash rollouts, small one-step prediction errors compound super-linearly, violating work-energy conservation and missing non-adjacent shell self-contact unless dynamic collision edges are recomputed.",
      citations: ["sanchez2020gns", "pfaff2021"]
    },
    {
      id: "dd-deformer-geotransolver",
      title: "DeFormer: Contact Corrector & Energy Conservation",
      category: "architecture",
      markdown:
        "`DeFormer` [@deformer2026] builds on multi-scale physics-attention slice tokens (`GeoTransolver`) [@geotransolver2025] to propagate global stress waves across large thin-walled geometries, then applies a local proximity contact-edge corrector and physics-constrained rollout that preserves non-penetration and work-energy balance ($|\\Delta E|/E_0 < 1\\%$).",
      formula: "E_{\\text{kin}}(t) + E_{\\text{int}}(t) + W_{\\text{fric}}(t) = E_0 \\quad (|\\Delta E|/E_0 < 1\\%)",
      citations: ["deformer2026", "geotransolver2025"]
    },
    {
      id: "dd-crashtral-carcrashnet",
      title: "Crashtral (arXiv:2612.04257) & CarCrashNet",
      category: "systems",
      markdown:
        "`Crashtral` [@crashtral2026] compresses million-node FEA meshes into geodesic surface patch tokens and connector tokens for fast direct-snapshot inference (trained on 56.3 km/h full-frontal impact). Because it predicts direct snapshots without explicit timestepping conservation or erosion/weld physics, it shows small energy drift and limited generalization to unseen oblique pole impacts compared with physics-constrained rollout models like `DeFormer` and `CarCrashNet` [@carcrashnet2026].",
      citations: ["crashtral2026", "carcrashnet2026"]
    }
  ]
};
