import React from "react";
import {
  clamp,
  computeResponsiveTwoPanels,
  drawBadge,
  drawDragHandle,
  drawPanelFrame,
  drawPillLabel,
  drawPillRow,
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
  lastShowEnergy: boolean;
}

function getEffectiveTimeMs(sim: Lab33Sim, params: LabParams): number {
  const paramT = Number(params.timeMs ?? 28);
  if (Math.abs(paramT - sim.lastParamTimeMs) > 1e-4) {
    sim.liveTimeMs = clamp(paramT, 0, 40);
    sim.lastParamTimeMs = paramT;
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
  const layout = computeResponsiveTwoPanels(safe, true, showEnergy, {
    pad: 14,
    gap: 10,
    leftFrac: 0.58,
    topFrac: 0.54,
    minSideBySideW: 560
  });
  return {
    beam: layout.left,
    energy: layout.right,
    stacked: layout.stacked
  };
}

function worldToCanvas(inner: SafeRect) {
  // X in [-0.82, 0.82] m, Y in [-0.36, 0.36] m (top-down bumper coordinate)
  const xSpan = 1.64;
  const ySpan = 0.72;
  const padX = inner.w < 340 ? 18 : 34;
  const padY = inner.h < 200 ? 54 : 84;
  const scale = Math.max(
    40,
    Math.min((inner.w - padX) / xSpan, (inner.h - padY) / ySpan)
  );
  const ox = inner.cx;
  const oy = inner.cy + (inner.h < 200 ? 6 : 12);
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
  const model = String(params.model ?? "deformer") as CrashModelKind;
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
  const eMax = e0 * 1.9;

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
      h(
        "defs",
        null,
        h(
          "clipPath",
          { id: "lab33-energy-clip" },
          h("rect", { x: px0, y: 18, width: pw, height: ph })
        )
      ),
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
      h(
        "g",
        { clipPath: "url(#lab33-energy-clip)" },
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
          `E₀ = ${e0.toFixed(1)} kJ`
        ),
        h("line", { x1: curX, y1: 20, x2: curX, y2: py0, stroke: PALETTE.red, strokeWidth: 1.4 })
      ),
      h("line", { x1: px0, y1: 18, x2: px0, y2: py0, stroke: PALETTE.line }),
      h("line", { x1: px0, y1: py0, x2: px0 + pw, y2: py0, stroke: PALETTE.line }),
      h(
        "text",
        {
          x: px0 - 4,
          y: 23,
          textAnchor: "end",
          fontSize: 8,
          fill: PALETTE.sub,
          fontFamily: "ui-monospace, monospace"
        },
        `${eMax.toFixed(0)}`
      ),
      h(
        "text",
        {
          x: px0 - 4,
          y: py0 - ph * 0.5 + 3,
          textAnchor: "end",
          fontSize: 8,
          fill: PALETTE.sub,
          fontFamily: "ui-monospace, monospace"
        },
        `${(eMax * 0.5).toFixed(0)}`
      ),
      h(
        "text",
        {
          x: px0 - 4,
          y: py0 + 2,
          textAnchor: "end",
          fontSize: 8,
          fill: PALETTE.sub,
          fontFamily: "ui-monospace, monospace"
        },
        "0"
      ),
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
        h("div", { style: { fontSize: 9.5, color: PALETTE.sub } }, "Crossing (vs GNN cut)"),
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
        h("div", { style: { fontSize: 9.5, color: PALETTE.sub } }, "Energy Drift |ΔE|/E₀"),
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
    "Drag the Rigid Impact Pole horizontally and vertically, or scrub crash time across the 0 to 40 ms window.",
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
      kicker: "Crash Simulation Surrogates",
      title: "Can Fast Neural Surrogates Replace Hours of Car Crash Simulation?",
      body: "Designing a safe car requires testing hundreds of crash variations, yet a single nonlinear finite-element crash run takes hours on a supercomputer because thin steel folds plastically in milliseconds. Fast neural surrogates promise to predict full crashes in seconds instead of hours, provided they obey real contact and energy laws.\n\nOn screen, a circular rigid impact pole crushes a hollow double-wall steel bumper beam (solid dark lines) drawn directly over the faint dashed ground-truth reference. Safety engineers track **intrusion** (how many millimeters the bumper caves inward toward the passenger cabin) and impact energy measured in **kilojoules** (`kJ`) for a vehicle of mass $M$. Next, we look inside this double-wall bumper to see how its layers and spot welds carry the blow.",
      callout: "Watch the rigid pole crush the double-wall steel bumper compared directly against faint dashed ground-truth outlines.",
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
      title: "Double-Wall Bumpers, Spot Welds, and Energy Balance",
      body: "Slide 1 introduced the pole impact test and cabin intrusion. Real automotive bumpers are not solid bars; they are lightweight hollow boxes made of an outer steel sheet (black curve) and an inner sheet (gray curve) pinned together by discrete **diamond spot welds**. Those welds force both walls to bend together until the local stretch exceeds a weld's strength, snapping the diamond red ($k_{\\text{weld}} \\to 0$) and letting the walls separate.\n\nAt the same time, conservation of energy governs every millisecond of the impact. The vehicle starts with initial kinetic energy $E_0 = \\frac{1}{2} M v_0^2$. As the bumper folds, that budget converts smoothly into three buckets: remaining motion $E_{\\text{kin}}$ (blue), permanent plastic steel bending $E_{\\text{int}}$ (orange), and sliding friction heat $W_{\\text{fric}}$ (purple). In real physics, those three always sum cleanly back to $E_0$. Next, we see how standard graph neural networks break both geometry and energy.",
      callout: "Diamond spot welds link outer and inner walls; snapping an overloaded weld decouples the two layers and shifts crumpling paths.",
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
      title: "Message-Passing GNNs, Shell Crossings, and Rollout Drift",
      body: "Slide 2 showed how real double-wall beams absorb energy without ever passing through themselves. Early neural physics simulators such as **MeshGraphNets (`GNN`)** predict motion using **message passing**, where each mesh node updates its acceleration by reading only its fixed neighbors wired together at $t = 0$. They then run an **autoregressive rollout**, feeding each predicted frame back as the input to the next millisecond.\n\nLook at what breaks on screen when a fixed-topology GNN predicts this impact. Because the outer and inner walls start separated by an air gap with no mesh wire linking them, the outer shell slices illegally straight through the inner wall (red hatched crossing zones). Meanwhile, small one-step prediction errors compound on the right-hand energy chart so total energy drifts far off the horizontal dashed $E_0$ line. Both crossings and energy drift are **neural rollout artifacts**, never real steel. Next, we see how **DeFormer** repairs both failures.",
      callout: "Red hatched overlaps expose unphysical shell interpenetration, and climbing off the dashed $E_0$ line reveals neural energy drift.",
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
      id: "intro-4-deformer",
      kicker: "Contact Correctors",
      title: "DeFormer: Dynamic Proximity Edges and Energy Conservation",
      body: "Slide 3 exposed why fixed rest-mesh graphs pass through separate walls and leak energy. **DeFormer** solves both weaknesses by combining long-range physics attention with live collision sensing. First, global `GeoTransolver` slice tokens summarize stress waves traveling rapidly across the entire bumper so distant brackets feel the impact immediately.\n\nSecond, whenever two separate sheets approach within a close threshold, DeFormer creates **dynamic proximity contact edges** (drawn as **green vertical bars** between approaching walls, distinct from the diamond spot welds) so the shells exchange repulsive contact forces on the fly. Paired with a physics-constrained rollout that audits $E_{\\text{kin}} + E_{\\text{int}} + W_{\\text{fric}} = E_0$, DeFormer eliminates shell crossings and holds energy drift under `1%`. Next, we contrast this step-by-step rollout with a single-shot foundation model built for million-element car bodies.",
      callout: "Green vertical contact bars stop phantom shell crossings on the fly while work-energy constraints hold total drift under `1%`.",
      presetPatch: {
        model: "deformer",
        v0Kmh: 68,
        sigmaY: 300,
        weldThreshold: 0.62,
        timeMs: 32
      },
      visibleLayers: ["beam", "welds", "energyChart"],
      focusHandles: [],
      hudIndices: [2, 3],
      autoPlay: false,
      camera: { scale: 1.02, nx: 0.5, ny: 0.5 }
    },
    {
      id: "intro-5-crashtral",
      kicker: "Million-Element Snapshots",
      title: "Crashtral: Geodesic Patches, Weld Tokens, and Off-Center Hits",
      body: "Slide 4 showed DeFormer stepping accurately millisecond by millisecond. Full production vehicles, however, contain millions of shell elements, making long step-by-step rollouts expensive during rapid design screening. **Crashtral** takes an alternative foundation-model approach by compressing the mesh into **geodesic surface patches** (drawn as **colored brackets** grouped by walking distance along each steel sheet, never jumping across thin air gaps) plus dedicated **weld tokens** for every diamond fastener.\n\nInstead of rolling out frame by frame, Crashtral predicts a **direct single-shot snapshot** of the deformed crash frame in milliseconds. Here is the honest engineering tradeoff: trained heavily on canonical centered `56.3 km/h` frontal tests (standard Euro NCAP / FMVSS 208 impacts), it excels near those conditions yet exhibits noticeable energy drift when an unseen **off-center** pole strike shifts the crumple pattern. Next, you will stress-test all three crash models yourself.",
      callout: "Colored geodesic patch brackets keep separated steel sheets distinct, while direct snapshots trade strict energy conservation for speed.",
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
      label: "Impact Speed v₀",
      min: 15,
      max: 90,
      step: 1,
      unit: "km/h"
    },
    {
      kind: "slider",
      key: "sigmaY",
      label: "Shell Yield σ_y",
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
      description: "Direct geodesic/connector snapshot (trained at 56.3 km/h frontal) drifts on unseen off-center pole hits.",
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
  },
  stepSim: (sim, dt, params) => {
    // Sync with slider changes first
    getEffectiveTimeMs(sim, params);
    if (dt <= 0) return;
    sim.liveTimeMs += dt * 15;
    if (sim.liveTimeMs > 40) sim.liveTimeMs = 0;
  },
  getHud: (sim, params) => {
    const model = String(params.model ?? "deformer") as CrashModelKind;
    const cp = toCrashParams(sim, params);
    const f: CrashFrameState = evaluateCrashFrame(cp, model);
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
    const headerH = g.beam.h < 148 ? 22 : g.beam.w < 460 ? 32 : 34;
    const inner: SafeRect = {
      x: g.beam.x + 12,
      y: g.beam.y + headerH,
      w: Math.max(40, g.beam.w - 24),
      h: Math.max(40, g.beam.h - headerH - 12),
      cx: g.beam.x + g.beam.w * 0.5,
      cy: g.beam.y + headerH + (g.beam.h - headerH - 12) * 0.5,
      fullW: g.beam.w,
      fullH: g.beam.h
    };
    const map = worldToCanvas(inner);
    const model = String(state.params.model ?? "deformer") as CrashModelKind;
    const frame = evaluateCrashFrame(toCrashParams(state.sim, state.params), model);
    const [px, py] = map.toPx(frame.poleX, frame.poleY);

    const allHandles: DragHandle[] = [
      {
        id: "pole_handle",
        x: clamp(px, inner.x + 20, inner.x + inner.w - 20),
        y: clamp(py, inner.y + 38, inner.y + inner.h - 24),
        radius: safe.w < 400 ? 8 : 10,
        label: `Pole x=${state.sim.offsetX.toFixed(2)}m`
      }
    ];
    return allHandles.filter((hd) => isHandleFocused(state, hd.id));
  },
  onDrag: (handleId, ctx, sim) => {
    if (handleId !== "pole_handle") return;
    const g = getCrashMapper(ctx.safe, sim.lastShowEnergy);
    const headerH = g.beam.h < 148 ? 22 : g.beam.w < 460 ? 32 : 34;
    const inner: SafeRect = {
      x: g.beam.x + 12,
      y: g.beam.y + headerH,
      w: Math.max(40, g.beam.w - 24),
      h: Math.max(40, g.beam.h - headerH - 12),
      cx: g.beam.x + g.beam.w * 0.5,
      cy: g.beam.y + headerH + (g.beam.h - headerH - 12) * 0.5,
      fullW: g.beam.w,
      fullH: g.beam.h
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
    const model = String(state.params.model ?? "deformer") as CrashModelKind;
    const cp = toCrashParams(state.sim, state.params);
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
      g.beam.x,
      g.beam.y,
      g.beam.w,
      g.beam.h,
      `Bumper Crash: ${modelTitle}`,
      `t = ${frame.timeMs.toFixed(1)} ms · v₀ = ${cp.v0Kmh.toFixed(0)} km/h`,
      accent
    );

    const isNarrow = safe.w < 420;
    const edgeDotR = isNarrow ? 2.1 : 2.8;
    const weldSz = model === "crashtral" ? (isNarrow ? 4.6 : 6.5) : isNarrow ? 3.4 : 4.5;
    const shellLw = isNarrow ? 2.5 : 3.4;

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
        ctx.arc(ox, oy, edgeDotR, 0, Math.PI * 2);
        ctx.arc(ix, iy, edgeDotR, 0, Math.PI * 2);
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
        ctx.lineWidth = isNarrow ? 2.4 : 3.2;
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
      ctx.lineWidth = shellLw;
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

      ctx.save();
      ctx.translate(wx, midY);
      ctx.rotate(Math.PI / 4);
      ctx.fillStyle = w.ruptured ? PALETTE.red : w.stressRatio > 0.45 ? PALETTE.amber : "#ffffff";
      ctx.strokeStyle = w.ruptured ? PALETTE.red : PALETTE.ink;
      ctx.lineWidth = 1.5;
      ctx.fillRect(-weldSz, -weldSz, weldSz * 2, weldSz * 2);
      ctx.strokeRect(-weldSz, -weldSz, weldSz * 2, weldSz * 2);
      ctx.restore();

      if (w.ruptured && (showWelds || model === "crashtral" || model === "deformer")) {
        drawPillLabel(ctx, "RUPTURED", wx, midY + 16, {
          color: PALETTE.red,
          border: PALETTE.red,
          font: "700 8.5px ui-monospace, monospace",
          padX: 5,
          padY: 2,
          bounds: inner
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
        ? `DeFormer: |ΔE|/E₀ = ${(frame.energy.relError * 100).toFixed(2)}% · ${frame.contactEdgeIndices.length} edges · ${rupturedCount}/5 welds`
        : `Crashtral Snapshot: |ΔE|/E₀ = ${(frame.energy.relError * 100).toFixed(2)}% · ${rupturedCount}/5 welds`;

    drawBadge(ctx, statusText, inner.x + inner.w * 0.5, inner.y + 16, accent, {
      bounds: inner
    });

    const legendItems: { text: string; color: string; border: string }[] = [
      { text: "Dashed: FEA Truth", color: PALETTE.sub, border: PALETTE.line },
      { text: "◇ Spot Weld", color: PALETTE.ink, border: PALETTE.line }
    ];
    if (model === "deformer") {
      legendItems.push({
        text: "Green Bar: Contact Edge",
        color: PALETTE.green,
        border: PALETTE.green
      });
    } else if (model === "crashtral") {
      legendItems.push({
        text: "Color Bracket: Geodesic Patch",
        color: PALETTE.purple,
        border: PALETTE.purple
      });
    }
    const estRows = inner.w < 430 ? 2 : 1;
    drawPillRow(
      ctx,
      legendItems,
      inner.x + 6,
      inner.y + inner.h - estRows * 19 + 4,
      inner.w - 12,
      { align: "center", rowH: 19 }
    );

    ctx.restore();

    // Promoted Canvas Work-Energy Balance Panel (Step 3, Step 4 & Sandbox)
    if (showEnergy) {
      const driftPct = frame.energy.relError * 100;
      const eInner = drawPanelFrame(
        ctx,
        g.energy.x,
        g.energy.y,
        g.energy.w,
        g.energy.h,
        "Work-Energy Balance (0..40 ms)",
        `|ΔE|/E₀ = ${driftPct.toFixed(2)}%`,
        driftPct > 3 ? PALETTE.red : PALETTE.green
      );

      ctx.save();
      ctx.beginPath();
      ctx.rect(eInner.x, eInner.y, eInner.w, eInner.h);
      ctx.clip();

      const px0 = eInner.x + (eInner.w < 300 ? 30 : 38);
      const pw = Math.max(48, eInner.w - (eInner.w < 300 ? 42 : 54));
      const py0 = eInner.y + 18;
      const ph = Math.max(36, eInner.h - 56);
      const series = frame.energySeries;
      const e0 = Math.max(1, frame.energy.eInitial_kJ);
      const eMax = e0 * 1.9;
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
      ctx.fillText(`E₀ = ${e0.toFixed(1)} kJ`, px0 + 6, Math.max(py0 + 10, yE0 - 6));
      ctx.fillStyle = PALETTE.sub;
      ctx.textAlign = "right";
      ctx.fillText("0", px0 - 5, py0 + ph + 3);
      ctx.fillText(`${eMax.toFixed(0)}`, px0 - 5, py0 + 6);
      ctx.textAlign = "center";
      ctx.fillText("0 ms", px0 + 12, py0 + ph + 13);
      ctx.fillText("40 ms", px0 + pw - 14, py0 + ph + 13);

      drawPillLabel(
        ctx,
        "Orange: E_int · Purple: W_fric · Blue: E_kin",
        eInner.cx,
        eInner.y + eInner.h - 10,
        { color: PALETTE.sub, border: PALETTE.line, bounds: eInner }
      );

      ctx.restore();
    }

    const handles = lab33DeformerCrashtral.getHandles!(safe, state);
    for (const hd of handles) {
      drawDragHandle(ctx, hd, {
        hovered: state.hoveredHandle === hd.id,
        active: state.activeHandle === hd.id,
        accent,
        labelOffsetY: -(hd.radius ?? 10) - 14,
        bounds: inner
      });
    }
  },
  Inspector: Lab33Inspector,
  steps: [
    {
      id: "gnn-crossings",
      title: "Rollout Error & Illegal Shell Crossings",
      body: "We begin our live crash-surrogate experiments by reproducing the classic failure mode of fixed-topology graph networks. In a baseline **MeshGraphNet (`GNN`)**, each node passes force and motion clues strictly along the fixed mesh wires constructed at $t = 0$.\n\nBecause the outer and inner bumper walls are separate steel sheets across an air gap, no rest edge connects them when the pole closes the box. Advance the crash timeline forward into deep impact (or press **Play**) and watch the black outer wall slice straight through the gray inner wall, lighting up red hatched crossing zones that could never happen in real steel.",
      tryPrompt:
        "Advance the crash timeline (or press **Play**) into deep pole impact until the unlinked GNN shells visibly interpenetrate in red.",
      presetPatch: { model: "gnn", v0Kmh: 68, sigmaY: 300, weldThreshold: 0.62, timeMs: 6 },
      visibleControls: ["timeMs", "v0Kmh"],
      visibleLayers: ["beam"],
      focusHandles: ["pole_handle"],
      hudIndices: [0, 1, 2],
      usesClock: true,
      autoPlay: false,
      resetSimOnEnter: true,
      goal: {
        prompt: "Expose clear unphysical shell interpenetration during the fixed-topology GNN rollout.",
        hint: "Scrub the Crash Time slider further into peak pole crush (or increase Impact Speed) until red hatched overlap zones appear between the outer and inner walls.",
        check: (sim, params) => {
          const f = evaluateCrashFrame(toCrashParams(sim, params), String(params.model ?? "gnn") as CrashModelKind);
          return f.maxCrossing_mm >= 4.0;
        },
        progressText: (sim, params) => {
          const f = evaluateCrashFrame(toCrashParams(sim, params), String(params.model ?? "gnn") as CrashModelKind);
          return `t = ${f.timeMs.toFixed(1)} ms · Max Crossing = ${f.maxCrossing_mm.toFixed(1)} mm`;
        },
        insight:
          "Fixed rest-mesh edges ignore spatial proximity between separate walls, allowing the outer shell to pass straight through the inner shell."
      },
      takeaway:
        "Fixed-topology GNNs miss dynamically formed shell-to-shell collisions, causing illegal interpenetration and rollout drift.",
      whyExplanation:
        "You just uncovered why rest-mesh message passing breaks in thin-walled crash dynamics. Without dynamic spatial edges linking surfaces that newly approach each other, separate sheets have zero communication path and pass right through one another. Next, we switch to a contact-aware surrogate so we can inspect real physical fastener rupture cleanly.",
      camera: { scale: 1.14, nx: 0.5, ny: 0.52 },
      formalization: {
        label: "Formalize Autoregressive GNN Rollout Drift",
        formula:
          "\\mathbf{a}_i^{(t)} = f_\\theta\\!\\left(\\mathbf{x}_i^{(t)}, \\mathcal{N}_{\\text{mesh}}(i)\\right), \\qquad g_{ij}(t) = (\\mathbf{x}_i - \\mathbf{x}_j)\\cdot\\mathbf{n} < 0",
        note: "Without dynamic proximity edges across separate shells, fixed-graph simulators accumulate interpenetration and super-linear energy drift.",
        citations: ["sanchez2020gns", "pfaff2021"]
      }
    },
    {
      id: "spot-weld-rupture",
      title: "Spot-Weld Rupture & Load Decoupling",
      bridgePages: [
        {
          id: "bridge-gnn-to-welds",
          kicker: "Concept Bridge",
          title: "Switching to DeFormer to Isolate Real Spot-Weld Failure",
          body: "Step 1 revealed artificial shell crossings caused by a fixed-topology GNN. To study genuine physical fastener failure without neural overlap artifacts getting in the way, we now switch the surrogate model to **DeFormer**, whose green dynamic contact bars stop phantom wall crossings.\n\nSpanning the gap between the outer and inner steel sheets sit five discrete diamond **spot welds** of stiffness $k_{\\text{weld}}$. Whenever the normalized relative stretch between the two walls ($|\\Delta y_{\\text{out}} - \\Delta y_{\\text{in}}| / \\delta_{\\text{ref}}$ weighted by steel strength $\\sigma_{\\text{ref}} / \\sigma_y$) exceeds the weld's capacity $\\tau_{\\text{weld}}$, the nugget snaps ($k_{\\text{weld}} \\to 0$). Next, you will push a spot weld past its breaking threshold.",
          callout: "With DeFormer blocking illegal crossings, weakening spot welds reveals how genuine fastener rupture redirects crumpling.",
          presetPatch: { model: "deformer", v0Kmh: 68, sigmaY: 420, weldThreshold: 0.85, timeMs: 32 },
          visibleLayers: ["beam", "welds"],
          focusHandles: [],
          hudIndices: [4, 1, 2],
          autoPlay: false,
          camera: { scale: 1.14, nx: 0.5, ny: 0.52 }
        }
      ],
      body: "Now that **DeFormer** keeps the outer and inner sheets from illegally passing through each other, we examine a real physical failure mode that crash engineers care deeply about: **spot-weld rupture**. Each diamond nugget binds the two steel walls so they share bending resistance during impact.\n\nIf the local pull and shear across a weld exceeds its failure threshold $\\tau_{\\text{weld}}$, its stiffness drops to zero ($k_{\\text{weld}} \\to 0$), instantly uncoupling the outer wall from the inner wall and redirecting how the beam folds. Adjust the connector or steel strength controls until at least one diamond nugget turns red and flashes **RUPTURED**.",
      tryPrompt:
        "Weaken the spot-weld joints or reduce shell yield strength until an overloaded diamond connector snaps red and decouples the walls.",
      presetPatch: { model: "deformer", v0Kmh: 68, sigmaY: 420, weldThreshold: 0.85, timeMs: 32 },
      visibleControls: ["weldThreshold", "sigmaY"],
      visibleLayers: ["beam", "welds"],
      focusHandles: ["pole_handle"],
      hudIndices: [4, 1, 2],
      usesClock: false,
      autoPlay: false,
      resetSimOnEnter: true,
      goal: {
        prompt: "Trigger physical spot-weld rupture so at least one connector severs between the outer and inner walls.",
        hint: "Lower the Spot-Weld Strength slider (or reduce Shell Yield so the beam deforms deeper) until one of the five diamond welds turns red.",
        check: (sim, params) => {
          const f = evaluateCrashFrame(toCrashParams(sim, params), String(params.model ?? "deformer") as CrashModelKind);
          return f.welds.filter((w) => w.ruptured).length >= 1;
        },
        progressText: (sim, params) => {
          const f = evaluateCrashFrame(toCrashParams(sim, params), String(params.model ?? "deformer") as CrashModelKind);
          const n = f.welds.filter((w) => w.ruptured).length;
          return `Ruptured Welds: ${n} / 5 · max stress ratio = ${Math.max(...f.welds.map((w) => w.stressRatio)).toFixed(2)}`;
        },
        insight:
          "Severing overloaded welds releases elastic coupling between channels, letting the outer wall buckle locally before re-contact."
      },
      takeaway:
        "Spot-weld failure thresholds dynamically sever inter-shell couplings and redirect crash intrusion paths.",
      whyExplanation:
        "You just triggered real discrete connector failure inside a double-wall box beam. Once a spot weld snaps, the two steel sheets lose shear transfer right at the load path, raising peak cabin intrusion. That is why production crash surrogates must explicitly represent discrete weld and rivet tokens alongside continuous sheet deformation.",
      camera: { scale: 1.14, nx: 0.5, ny: 0.52 },
      formalization: {
        label: "Formalize Spot-Weld Connector Rupture",
        formula:
          "r_{\\text{weld}} = \\frac{|\\Delta y_{\\text{out}} - \\Delta y_{\\text{in}}|}{\\delta_{\\text{ref}}}\\frac{\\sigma_{\\text{ref}}}{\\sigma_y} > \\tau_{\\text{weld}} \\implies k_{\\text{weld}} \\to 0",
        note: "Accurate crash surrogates must model discrete connector severance alongside shell plasticity and element erosion (deleting fractured elements).",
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
          title: "Opening the Work-Energy Balance Chart (0 to 40 ms)",
          body: "Steps 1 and 2 showed why neural crash models need both dynamic contact edges and discrete weld tracking. Now the right panel opens the **Work-Energy Balance** audit across the full `0` to `40 ms` impact window, plotting energy in kilojoules against the horizontal dashed initial kinetic energy $E_0$.\n\nStacked shaded regions show where every kilojoule goes as the pole slows down: blue remaining kinetic energy $E_{\\text{kin}}$, orange plastic bending energy $E_{\\text{int}}$, and purple sliding friction $W_{\\text{fric}}$. In a physically faithful rollout like DeFormer, the top of the stack hugs $E_0$ within `1%` error. Next, run DeFormer into deep impact and compare its energy budget against the baseline GNN.",
          callout: "Watch orange $E_{\\text{int}}$, purple $W_{\\text{fric}}$, and blue $E_{\\text{kin}}$ stack cleanly to the dashed $E_0$ line within `1%`.",
          presetPatch: { model: "deformer", v0Kmh: 56, sigmaY: 340, weldThreshold: 0.62, timeMs: 22 },
          visibleLayers: ["beam", "welds", "energyChart"],
          focusHandles: [],
          hudIndices: [2, 3],
          autoPlay: false,
          camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
        }
      ],
      body: "Knowing that fixed graphs cross shells and leak energy over time, we now audit **DeFormer** directly on the stacked energy balance chart. As the pole drives the outer sheet toward the inner sheet, DeFormer inserts green vertical **dynamic proximity contact edges** right where the gap closes, keeping max crossing at zero.\n\nSimultaneously, its physics-constrained rollout keeps the stacked sum $E_{\\text{kin}} + E_{\\text{int}} + W_{\\text{fric}}$ locked tightly to $E_0$. Advance the crash timeline into late-stage impact under DeFormer (and toggle briefly to **GNN** if you want to see the contrast!) so multiple contact bars engage while energy drift stays below one percent.",
      tryPrompt:
        "Advance the crash deep into late-stage crush under **DeFormer** (optionally toggling **GNN** to compare) until active green contact edges engage with flat work-energy balance.",
      presetPatch: { model: "deformer", v0Kmh: 56, sigmaY: 340, weldThreshold: 0.62, timeMs: 10 },
      visibleControls: ["timeMs", "model"],
      visibleLayers: ["beam", "welds", "energyChart"],
      focusHandles: ["pole_handle"],
      hudIndices: [3, 2, 0, 1],
      usesClock: true,
      autoPlay: false,
      resetSimOnEnter: true,
      goal: {
        prompt: "Reach late-stage pole impact in DeFormer mode with active dynamic contact edges and tight work-energy conservation.",
        hint: "Keep the model set to DeFormer and move the Crash Time slider into the final quarter of the impact window so green vertical bars connect the walls while drift stays under 1%.",
        check: (sim, params) => {
          const m = String(params.model ?? "deformer") as CrashModelKind;
          const f = evaluateCrashFrame(toCrashParams(sim, params), m);
          return m === "deformer" && f.timeMs >= 30 && f.contactEdgeIndices.length >= 2 && f.energy.relError < 0.01;
        },
        progressText: (sim, params) => {
          const f = evaluateCrashFrame(toCrashParams(sim, params), String(params.model ?? "deformer") as CrashModelKind);
          return `t = ${f.timeMs.toFixed(1)} ms · Edges: ${f.contactEdgeIndices.length} · Drift: ${(f.energy.relError * 100).toFixed(2)}%`;
        },
        insight:
          "Dynamic proximity edges prevent crossings while physics-constrained rollout keeps $E_{\\text{kin}} + E_{\\text{int}} + W_{\\text{fric}}$ locked to $E_0$."
      },
      takeaway:
        "Dynamic proximity contact edges plus physics-constrained rollout eliminate shell crossings and hold work-energy drift below `1%`.",
      whyExplanation:
        "You just verified both halves of DeFormer's architecture across a full impact horizon. Recomputing spatial proximity edges prevents phantom interpenetration as new surfaces collide, while enforcing work-energy conservation stops autoregressive errors from amplifying over dozens of milliseconds. Next, we examine the speed-versus-generalization tradeoff in single-shot foundation models.",
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 },
      formalization: {
        label: "Formalize Work-Energy Conservation & Contact Corrector",
        formula:
          "E_{\\text{kin}}(t) + E_{\\text{int}}(t) + W_{\\text{fric}}(t) = E_0 = \\tfrac{1}{2}M v_0^2 \\qquad (|\\Delta E|/E_0 < 1\\%)",
        note: "`DeFormer` combines `GeoTransolver` multi-scale slice tokens with a local proximity contact-edge corrector.",
        citations: ["deformer2026", "geotransolver2025"]
      }
    },
    {
      id: "crashtral-tokens",
      title: "Crashtral Geodesic Snapshots & Off-Center Drift",
      bridgePages: [
        {
          id: "bridge-deformer-to-crashtral",
          kicker: "Concept Bridge",
          title: "Trading Time-Stepped Rollouts for Million-Element Snapshots",
          body: "Step 3 showed DeFormer holding energy drift under `1%` by stepping carefully through time. Full passenger vehicles, however, contain millions of shell elements, where rolling out dozens of frames can still be too slow for interactive engineering loops.\n\n**Crashtral** solves scale by grouping elements into colored **geodesic surface patches** (walking along each sheet so opposite walls across a thin air gap never blend into one token) plus diamond **weld tokens**, then predicting a single deformed crash frame in one forward pass. Because it trains heavily on centered `56.3 km/h` frontal hits without step-by-step energy enforcement, pushing it onto an unseen **off-center** strike exposes its honest generalization limit. Next, test that boundary yourself.",
          callout: "Geodesic patches keep thin parallel walls cleanly separated, while single-shot snapshots trade strict energy conservation for speed.",
          presetPatch: { model: "crashtral", v0Kmh: 56, sigmaY: 340, weldThreshold: 0.52, timeMs: 32 },
          visibleLayers: ["beam", "welds", "energyChart"],
          focusHandles: [],
          hudIndices: [3, 0],
          autoPlay: false,
          camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
        }
      ],
      body: "Right now, **Crashtral** sits comfortably inside its canonical training regime: a centered frontal strike near standard crash-test speed, where its colored geodesic patch brackets and diamond weld tokens match the dashed reference well in one fast shot.\n\nWhat happens when a designer asks for an out-of-distribution scenario, such as an **off-center** pole hit or a much faster collision? Drag the rigid impact pole sideways away from center (or raise impact speed significantly), watch the energy stack pull away from the dashed $E_0$ reference line, and then answer the Concept Check.",
      tryPrompt:
        "Shift the impact pole off-center or test a substantially faster impact speed to expose out-of-distribution snapshot energy drift, then answer the Concept Check.",
      presetPatch: { model: "crashtral", v0Kmh: 56, sigmaY: 340, weldThreshold: 0.52, timeMs: 32 },
      visibleControls: ["v0Kmh", "model", "timeMs"],
      visibleLayers: ["beam", "welds", "energyChart"],
      focusHandles: ["pole_handle"],
      hudIndices: [3, 2, 4, 0],
      usesClock: true,
      autoPlay: false,
      resetSimOnEnter: true,
      goal: {
        prompt: "Push Crashtral out of its canonical centered training regime until noticeable work-energy drift appears on the right chart.",
        hint: "Drag the pole handle noticeably left or right from center (or raise the Impact Speed slider well above standard frontal speed) and watch Energy Drift climb.",
        check: (sim, params) => {
          const m = String(params.model ?? "crashtral") as CrashModelKind;
          const f = evaluateCrashFrame(toCrashParams(sim, params), m);
          return (Math.abs(sim.offsetX) >= 0.22 || Number(params.v0Kmh ?? 56) >= 72) && f.energy.relError >= 0.028;
        },
        progressText: (sim, params) => {
          const f = evaluateCrashFrame(toCrashParams(sim, params), String(params.model ?? "crashtral") as CrashModelKind);
          return `Pole x = ${sim.offsetX.toFixed(2)} m · v₀ = ${Number(params.v0Kmh ?? 56).toFixed(0)} km/h · Drift = ${(f.energy.relError * 100).toFixed(2)}%`;
        },
        insight:
          "Direct snapshot predictors trained at one canonical frontal speed drift when tested on unseen off-center pole impacts."
      },
      microCheck: {
        question:
          "A safety team evaluates Crashtral on an unseen oblique off-center pole strike and sees larger energy drift than DeFormer. What architectural difference explains this gap?",
        options: [
          "Crashtral runs explicit microsecond finite elements during inference, which amplifies CFL noise.",
          "Crashtral predicts direct single-shot snapshots trained primarily on canonical centered frontal hits without step-by-step work-energy enforcement.",
          "Geodesic surface patches cannot encode steel Young's modulus or yield stress.",
          "DeFormer locks all spot welds permanently so energy cannot change."
        ],
        correctIndex: 1,
        hint: "Compare how Crashtral generates a crash frame (single-shot snapshot) versus how DeFormer rolls out with work-energy constraints.",
        explanation:
          "Crashtral compresses million-element meshes into geodesic surface patches and weld tokens for fast direct-snapshot inference trained near centered `56.3 km/h` frontal hits, without timestepping energy balance. On unseen off-center impacts, single-shot predictions drift more than physics-constrained rollouts."
      },
      takeaway:
        "Direct-snapshot surrogates scale to million-element meshes but drift off $E_0$ under unseen off-center impacts without physics-constrained rollout.",
      whyExplanation:
        "You just uncovered the core engineering frontier in neural crashworthiness. Geodesic patch compression lets foundation models handle million-element full-car bodies in milliseconds, yet removing time-stepped conservation opens an energy-drift gap on out-of-distribution impacts. Next, Lab 3.4 dives deeper into internal stress tensors and finite-element locking pathologies.",
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 },
      formalization: {
        label: "Formalize Geodesic Patch Snapshots vs Rollout Conservation",
        formula:
          "\\hat{\\mathbf{u}}(t_{\\text{snap}}) = \\mathcal{G}_\\theta\\!\\left(\\mathcal{P}_{\\text{geo}},\\; \\mathcal{T}_{\\text{weld}},\\; v_0\\right), \\qquad \\frac{|E_{\\text{total}} - E_0|}{E_0} \\sim 2\\text{--}6\\%",
        note: "Balancing fast geodesic patch compression with energy-conserving contact rollouts defines the current automotive crash-surrogate frontier.",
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
        "Why does a baseline MeshGraphNet (`GNN`) allow the outer steel bumper wall to pass illegally through the inner wall during a high-speed pole impact?",
      options: [
        "Standard GNNs zero out mass and inertia on every outer shell vertex.",
        "Rest-mesh edges always act as attractive springs pulling parallel walls together.",
        "Yield strength $\\sigma_y$ cannot be represented on triangle or quad meshes.",
        "Message passing uses only fixed rest-mesh edges from $t = 0$, so approaching separate walls lack edges to exchange contact repulsion."
      ],
      correctIndex: 3,
      hint: "Ask which nodes share a graph edge with the outer wall at $t = 0$ before the air gap closes.",
      explanation:
        "Fixed mesh adjacency connects neighbors along the same steel sheet, missing dynamically formed collisions across air gaps until spatial proximity contact edges are built on the fly.",
      presetPatch: { model: "gnn", v0Kmh: 68, sigmaY: 300, weldThreshold: 0.62, timeMs: 32 },
      visibleLayers: ["beam", "welds"],
      camera: { scale: 1.12, nx: 0.5, ny: 0.52 }
    },
    {
      id: "lab33-q2",
      kicker: "Concept Check",
      title: "Effect of Spot-Weld Rupture",
      question:
        "In a hollow double-wall steel bumper beam, what changes mechanically right after an overloaded diamond spot weld ruptures?",
      options: [
        "Both steel walls fuse permanently into one solid rigid slab.",
        "Shear and peel coupling between outer and inner walls severs locally ($k_{\\text{weld}} \\to 0$), shifting folding paths and cabin intrusion.",
        "All vehicle kinetic energy disappears instantly without deforming the beam.",
        "The rigid impact pole bounces backward without losing any speed."
      ],
      correctIndex: 1,
      hint: "Think about the structural job of a spot weld tying two parallel sheets together during bending.",
      explanation:
        "Rupturing a spot weld drops its connector stiffness to zero, releasing load transfer between the outer and inner sheets and allowing localized buckling and higher intrusion.",
      presetPatch: { model: "deformer", v0Kmh: 68, sigmaY: 340, weldThreshold: 0.45, timeMs: 30 },
      visibleLayers: ["beam", "welds"],
      camera: { scale: 1.14, nx: 0.5, ny: 0.52 }
    },
    {
      id: "lab33-q3",
      kicker: "Concept Check",
      title: "Work-Energy Audit in Crash Rollouts",
      question:
        "During an unpowered pole crash with initial kinetic energy $E_0 = \\frac{1}{2} M v_0^2$, what physical invariant must the stacked sum $E_{\\text{kin}} + E_{\\text{int}} + W_{\\text{fric}}$ satisfy at every instant?",
      options: [
        "It must stay equal to initial kinetic energy $E_0$, auditing conservation of total work and energy.",
        "It must double every `10 ms` as plastic hinge folds multiply.",
        "It must drop immediately to zero the moment the outer wall touches the pole.",
        "It must stay strictly smaller than plastic bending energy $E_{\\text{int}}$."
      ],
      correctIndex: 0,
      hint: "Check the horizontal dashed line running across the stacked energy chart on the right.",
      explanation:
        "Initial kinetic energy transforms into internal plastic deformation $E_{\\text{int}}$ and frictional dissipation $W_{\\text{fric}}$. Their total must stay anchored at $E_0$, and any departure reveals numerical or neural energy drift.",
      presetPatch: { model: "deformer", v0Kmh: 56, sigmaY: 340, weldThreshold: 0.62, timeMs: 30 },
      visibleLayers: ["beam", "welds", "energyChart"],
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
    },
    {
      id: "lab33-q4",
      kicker: "Concept Check",
      title: "DeFormer Contact Corrector Mechanism",
      question:
        "How does DeFormer eliminate the illegal wall crossings and runaway energy drift seen in baseline MeshGraphNets?",
      options: [
        "It freezes all node positions after `10 ms` so the outer wall can never reach the inner wall.",
        "It replaces the double-wall hollow box with a single solid beam containing no air gap.",
        "It inserts dynamic proximity contact edges between approaching walls and applies a physics-constrained rollout keeping energy drift under `1%`.",
        "It doubles impact speed so the simulation ends in a single step."
      ],
      correctIndex: 2,
      hint: "Recall what the green vertical bars between the two walls do during DeFormer's rollout.",
      explanation:
        "Dynamic proximity edges sense newly colliding surfaces across air gaps to enforce non-penetration, while physics-constrained rollout preserves work-energy balance within `1%`.",
      presetPatch: { model: "deformer", v0Kmh: 56, sigmaY: 340, weldThreshold: 0.62, timeMs: 32 },
      visibleLayers: ["beam", "welds", "energyChart"],
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
    },
    {
      id: "lab33-q5",
      kicker: "Concept Check",
      title: "Why Geodesic Patch Tokens Matter",
      question:
        "When Crashtral compresses a million-element car body into patch tokens, why does it group nodes by geodesic surface distance rather than straight-line 3D Euclidean distance?",
      options: [
        "Euclidean distance cannot be evaluated on 3D coordinates.",
        "Geodesic patches automatically guarantee zero energy drift on every unseen oblique crash angle.",
        "Euclidean grouping ignores steel density during frontal impacts.",
        "Geodesic distance follows the sheet surface, preventing separate inner and outer walls across a thin air gap from merging into one token."
      ],
      correctIndex: 3,
      hint: "Picture two sheets of paper `5 mm` apart: their straight-line gap is tiny, while walking along the sheet to the seam is far longer.",
      explanation:
        "Thin parallel car-body panels sit millimeters apart in Euclidean 3D space yet belong to structurally distinct sheets. Geodesic surface patching keeps opposite walls separated cleanly while explicit weld tokens capture the true physical joints.",
      presetPatch: { model: "crashtral", v0Kmh: 56, sigmaY: 340, weldThreshold: 0.52, timeMs: 32 },
      visibleLayers: ["beam", "welds", "energyChart"],
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
    }
  ],
  diveDeeper: [
    {
      id: "dd-intro-1-hook",
      slideId: "intro-1-hook",
      title: "Why Explicit Full-Car Crash FEA Takes Hours",
      category: "systems",
      markdown:
        "Production automotive crash models contain `2` to `10` million thin-shell elements with millimeter minimum edge lengths to resolve sharp fold hinges. As seen in Lab 3.1, steel's acoustic wave speed (~`5,170 m/s`) forces explicit central-difference codes like LS-DYNA or OpenRadioss to step below `1` microsecond, requiring `100,000+` sequential steps per `100 ms` crash [@carcrashnet2026]. Neural surrogates aim to compress hours of HPC cluster compute into sub-second interactive design exploration.",
      formula: "N_{\\text{steps}} = \\frac{T_{\\text{crash}}}{\\Delta t_{\\text{CFL}}} \\approx \\frac{0.10\\text{ s}}{0.5\\times 10^{-6}\\text{ s}} = 2\\times 10^5",
      citations: ["carcrashnet2026"]
    },
    {
      id: "dd-intro-2-welds",
      slideId: "intro-2-walls-welds",
      title: "Double-Wall Energy Absorption and Spot-Weld Constitutive Models",
      category: "theory",
      markdown:
        "Hollow box bumpers absorb kinetic energy $E_0 = \\frac{1}{2}Mv_0^2$ through coupled plastic bending ($E_{\\text{int}}$) and sheet-to-sheet sliding friction ($W_{\\text{fric}}$). Discrete spot-weld nuggets transfer both normal peel and tangential shear between flanges, typically modeled via ellipsoidal force-moment failure criteria where exceeding critical load sets $k_{\\text{weld}} \\to 0$ permanently [@carcrashnet2026; @crashtral2026].",
      formula: "\\left(\\frac{F_n}{F_{n,\\max}}\\right)^2 + \\left(\\frac{F_s}{F_{s,\\max}}\\right)^2 \\ge 1 \\implies k_{\\text{weld}} \\to 0",
      citations: ["carcrashnet2026", "crashtral2026"]
    },
    {
      id: "dd-intro-3-gnn",
      slideId: "intro-3-gnn-failure",
      title: "Autoregressive Error Compounding in MeshGraphNets",
      category: "architecture",
      markdown:
        "Graph Network Simulators [@sanchez2020gns] and `MeshGraphNets` [@pfaff2021] update nodal accelerations using $K$ rounds of message passing over fixed mesh edges $\\mathcal{E}_{\\text{mesh}}$. Without dynamically rebuilt spatial contact edges $\\mathcal{E}_{\\text{world}}(t)$, separate shells pass through each other invisibly, and unguarded autoregressive rollouts compound small velocity biases super-linearly over dozens of milliseconds.",
      formula: "\\mathbf{x}^{(t+1)} = \\mathbf{x}^{(t)} + \\Delta t\\,\\mathbf{v}^{(t)} + \\Delta t^2\\,f_\\theta\\!\\left(\\mathbf{x}^{(t)}, \\mathcal{E}_{\\text{mesh}}\\right)",
      citations: ["sanchez2020gns", "pfaff2021"]
    },
    {
      id: "dd-intro-4-deformer",
      slideId: "intro-4-deformer",
      title: "DeFormer: Multi-Scale Physics Attention + Local Contact Corrector",
      category: "architecture",
      markdown:
        "`DeFormer` [@deformer2026] addresses both long-range stress-wave propagation and local shell contact. It first projects nodal states onto global physics-attention slice tokens inherited from `GeoTransolver` [@geotransolver2025] (propagating boundary loads across the entire bumper in $O(N)$ time), then adds a dynamic spatial-proximity edge corrector that resolves approaching wall gaps and enforces work-energy consistency within `1%`.",
      formula: "\\mathcal{E}(t) = \\mathcal{E}_{\\text{mesh}} \\cup \\left\\{(i,j) : \\|\\mathbf{x}_i^{(t)} - \\mathbf{x}_j^{(t)}\\| < r_{\\text{contact}}\\right\\}",
      citations: ["deformer2026", "geotransolver2025"]
    },
    {
      id: "dd-intro-5-crashtral",
      slideId: "intro-5-crashtral",
      title: "Crashtral: Geodesic Surface Patching & Connector Tokens",
      category: "systems",
      markdown:
        "To handle million-node industrial meshes in a single transformer pass, `Crashtral` [@crashtral2026] partitions each sheet along intrinsic geodesic distances so separate parallel walls never collapse into shared tokens, while encoding spot welds and adhesives as dedicated connector tokens. Direct-snapshot inference achieves massive speedups on canonical frontal impact distributions while trading away explicit step-by-step energy enforcement.",
      formula: "d_{\\text{geo}}(i,j) = \\inf_{\\gamma \\subset \\mathcal{M}} \\operatorname{Length}(\\gamma) \\gg \\|\\mathbf{x}_i - \\mathbf{x}_j\\|_2",
      citations: ["crashtral2026"]
    },
    {
      id: "dd-step-1-gnn",
      slideId: "gnn-crossings",
      title: "Why World-Space Contact Graphs Are Essential for Thin Shells",
      category: "architecture",
      markdown:
        "In original `MeshGraphNets` [@pfaff2021], adding world-space proximity edges via a radius query or BVH at every rollout step enables cloth and shell self-contact, whereas omitting them leaves separate surfaces topologically blind. Even with proximity edges, standard MSE training noise causes slight penetration unless explicit repulsive projection or contact loss regularization is applied [@sanchez2020gns].",
      formula: "\\mathcal{L}_{\\text{pen}} = \\sum_{(i,j)\\in\\mathcal{E}_{\\text{world}}} \\max\\!\\left(0,\\; -(\\mathbf{x}_i - \\mathbf{x}_j)\\cdot\\mathbf{n}_{ij}\\right)^2",
      citations: ["pfaff2021", "sanchez2020gns"]
    },
    {
      id: "dd-bridge-1-welds",
      slideId: "bridge-gnn-to-welds",
      title: "Separating Physical Failure From Discretization Artifacts",
      category: "theory",
      markdown:
        "Auditing a neural crash model requires cleanly separating **physical failure** (plastic hinging, spot-weld rupture, element erosion) from **surrogate artifacts** (shell interpenetration, energy creation). Only after contact edges eliminate phantom crossings can an engineer trust whether predicted intrusion spikes stem from real weld severance or numerical drift [@carcrashnet2026].",
      formula: "\\delta_{\\text{intrusion}}(t) = \\max_{i \\in \\text{inner wall}} \\left(y_i(0) - y_i(t)\\right)",
      citations: ["carcrashnet2026"]
    },
    {
      id: "dd-step-2-welds",
      slideId: "spot-weld-rupture",
      title: "Element Erosion and Discrete Topology Changes in Crash AI",
      category: "systems",
      markdown:
        "When metal tears or spot welds snap in real crashes, the underlying mesh topology changes mid-simulation (called **element erosion** or connector deletion). Neural operators operating on static graphs struggle with vanishing edges unless they pass explicit binary or continuous health flags $h_e(t) \\in [0, 1]$ on every connector token so severed joints stop transmitting force [@crashtral2026; @carcrashnet2026].",
      formula: "\\mathbf{f}_{\\text{weld}}(t) = h_e(t)\\,k_{\\text{weld}}\\,(\\Delta\\mathbf{u}_{\\text{out}} - \\Delta\\mathbf{u}_{\\text{in}}), \\qquad h_e \\in \\{0, 1\\}",
      citations: ["crashtral2026", "carcrashnet2026"]
    },
    {
      id: "dd-bridge-2-energy",
      slideId: "bridge-defects-to-deformer",
      title: "The Work-Energy Audit as a Physics Health Check",
      category: "theory",
      markdown:
        "In explicit crash engineering (such as Euro NCAP validation), analysts always inspect the global energy balance $E_{\\text{kin}} + E_{\\text{int}} + W_{\\text{fric}} + E_{\\text{hourglass}} = E_0$. Standard industrial QA rejects any finite-element or neural simulation whose energy ratio drifts beyond a few percent or whose hourglass energy exceeds `5%` of internal energy [@deformer2026; @carcrashnet2026].",
      formula: "\\varepsilon_E(t) = \\frac{\\left|E_{\\text{kin}}(t) + E_{\\text{int}}(t) + W_{\\text{fric}}(t) - E_0\\right|}{E_0}",
      citations: ["deformer2026", "carcrashnet2026"]
    },
    {
      id: "dd-step-3-deformer",
      slideId: "deformer-corrector",
      title: "Physics-Constrained Rollouts & GeoTransolver Slice Attention",
      category: "architecture",
      markdown:
        "Standard quadratic self-attention over `100,000+` mesh nodes is computationally infeasible ($O(N^2)$). `GeoTransolver` [@geotransolver2025] maps nodes softly onto $M \\ll N$ latent physical slices (`M ~ 64..256`), performs self-attention across slices in $O(M^2)$, and projects back to nodes in $O(NM)$. `DeFormer` [@deformer2026] pairs this global stress-wave backbone with local proximity contact correction to keep energy error below `1%`.",
      formula: "\\mathbf{Z}_m = \\frac{\\sum_{i=1}^N w_{im}\\,\\mathbf{h}_i}{\\sum_{i=1}^N w_{im}}, \\qquad \\mathcal{O}(NM + M^2) \\ll \\mathcal{O}(N^2)",
      citations: ["geotransolver2025", "deformer2026"]
    },
    {
      id: "dd-bridge-3-crashtral",
      slideId: "bridge-deformer-to-crashtral",
      title: "Direct-Snapshot vs Autoregressive Rollout Tradeoffs",
      category: "systems",
      markdown:
        "Direct-snapshot architectures [@crashtral2026] eliminate autoregressive error accumulation completely and predict arbitrary target timestamps in one forward pass, making them attractive for rapid concept screening. However, because they do not integrate velocities and internal work step by step, physical conservation laws are enforced only softly through training data coverage rather than by construction [@deformer2026].",
      formula: "\\text{Rollout: } \\mathbf{u}^{(t+1)} = \\Phi(\\mathbf{u}^{(t)}) \\quad\\text{vs}\\quad \\text{Snapshot: } \\mathbf{u}(t) = \\mathcal{G}_\\theta(\\mathbf{u}_0, t)",
      citations: ["crashtral2026", "deformer2026"]
    },
    {
      id: "dd-step-4-crashtral",
      slideId: "crashtral-tokens",
      title: "Out-of-Distribution Generalization on Oblique & Off-Center Impacts",
      category: "systems",
      markdown:
        "Crash datasets such as `CarCrashNet` [@carcrashnet2026] highlight that shifting a pole impact laterally by `20` to `30 cm` changes which rail buckles first, triggering a different bifurcation branch and weld-rupture sequence. Foundation models trained predominantly on centered frontal crashes [@crashtral2026] exhibit rising energy drift on off-center strikes unless augmented with diverse impact angles and physics-guided test-time correction [@deformer2026].",
      formula: "\\Delta E_{\\text{OOD}}(x_{\\text{pole}}, v_0) \\propto \\operatorname{dist}\\!\\big((x_{\\text{pole}}, v_0),\\; \\mathcal{D}_{\\text{train}}\\big)",
      citations: ["carcrashnet2026", "crashtral2026", "deformer2026"]
    }
  ]
};
