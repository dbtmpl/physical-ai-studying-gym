import React from "react";
import {
  PALETTE,
  clamp,
  divergingColor,
  drawArrow,
  drawDragHandle,
  drawPillLabel,
  hasLayer,
  isHandleFocused,
  viridis
} from "../../components/canvasPrimitives";
import {
  CELL_H,
  DOMAIN_H,
  DOMAIN_W,
  GRID_NX,
  GRID_NY,
  type ConservationField,
  type ConservationParams,
  type Vec2,
  evalAnalyticField,
  sampleCellField,
  solveConservationField,
  windingAroundPolygon
} from "../../sim/foundations";
import type {
  DragHandle,
  HudMetric,
  LabDefinition,
  LabInspectorProps,
  LabParams,
  LabRenderState,
  PointerCtx,
  SafeRect
} from "../../types/lab";

interface DyeParticle {
  x: number;
  y: number;
  age: number;
  maxAge: number;
  trail: Vec2[];
}

export interface Lab01Sim {
  srcX: number;
  srcY: number;
  vorX: number;
  vorY: number;
  probeX: number;
  probeY: number;
  particles: DyeParticle[];
  field: ConservationField;
  lastKey: string;
}

const SAMPLE_POLYGON: Vec2[] = [
  { x: 0.62, y: 0.22 },
  { x: 0.82, y: 0.17 },
  { x: 0.88, y: 0.36 },
  { x: 0.77, y: 0.54 },
  { x: 0.59, y: 0.44 }
];

function seedParticles(count = 200): DyeParticle[] {
  const out: DyeParticle[] = [];
  for (let i = 0; i < count; i++) {
    const u1 = ((Math.sin(i * 12.9898 + 1.23) * 43758.5453) % 1 + 1) % 1;
    const u2 = ((Math.sin(i * 78.233 + 4.56) * 29431.7123) % 1 + 1) % 1;
    const x = -1.05 + u1 * (DOMAIN_W + 2.1);
    const y = -0.6 + u2 * (DOMAIN_H + 1.2);
    out.push({
      x,
      y,
      age: (i / count) * 3.5,
      maxAge: 3.5 + (i % 5) * 0.4,
      trail: [{ x, y }]
    });
  }
  return out;
}

function toConservationParams(sim: Lab01Sim, params: LabParams): ConservationParams {
  return {
    srcX: sim.srcX,
    srcY: sim.srcY,
    srcStrength: Number(params.srcStrength ?? 1.4),
    vorX: sim.vorX,
    vorY: sim.vorY,
    vorStrength: Number(params.vorStrength ?? 1.3),
    crossflow: Number(params.crossflow ?? 0.2),
    projFrac: Number(params.projFrac ?? 0.0),
    probeX: sim.probeX,
    probeY: sim.probeY,
    probeR: Number(params.probeR ?? 0.14)
  };
}

function ensureField(sim: Lab01Sim, params: LabParams): ConservationField {
  const cp = toConservationParams(sim, params);
  const key = [
    cp.srcX.toFixed(3),
    cp.srcY.toFixed(3),
    cp.srcStrength.toFixed(2),
    cp.vorX.toFixed(3),
    cp.vorY.toFixed(3),
    cp.vorStrength.toFixed(2),
    cp.crossflow.toFixed(2),
    cp.projFrac.toFixed(2),
    cp.probeX.toFixed(3),
    cp.probeY.toFixed(3),
    cp.probeR.toFixed(3)
  ].join("|");
  if (key !== sim.lastKey) {
    sim.field = solveConservationField(cp);
    sim.lastKey = key;
  }
  return sim.field;
}

interface ViewportMap {
  x0: number;
  y0: number;
  w: number;
  h: number;
  scale: number;
}

function computeDomainMap(safe: SafeRect): ViewportMap {
  // Generous full-bleed framing centered inside the unoccluded stage area
  const availW = Math.max(160, safe.w);
  const availH = Math.max(160, safe.h);
  const scale = Math.min(availW / DOMAIN_W, availH / DOMAIN_H) * 0.96;
  const w = DOMAIN_W * scale;
  const h = DOMAIN_H * scale;
  const x0 = safe.x + (safe.w - w) * 0.5;
  const y0 = safe.y + (safe.h - h) * 0.5;
  return { x0, y0, w, h, scale };
}

function sampleExtendedField(
  sim: Lab01Sim,
  params: LabParams,
  field: ConservationField,
  x: number,
  y: number
): Vec2 {
  const inside =
    x >= CELL_H * 0.5 &&
    x <= DOMAIN_W - CELL_H * 0.5 &&
    y >= CELL_H * 0.5 &&
    y <= DOMAIN_H - CELL_H * 0.5;
  if (inside) {
    return sampleCellField(field.uCenter, field.vCenter, field.nx, field.ny, field.h, x, y);
  }
  const cp = toConservationParams(sim, params);
  return evalAnalyticField(x, y, {
    ...cp,
    srcStrength: cp.srcStrength * (1 - clamp(cp.projFrac, 0, 1))
  });
}

function domToPx(m: ViewportMap, x: number, y: number): Vec2 {
  return {
    x: m.x0 + x * m.scale,
    y: m.y0 + (DOMAIN_H - y) * m.scale
  };
}

function pxToDom(m: ViewportMap, px: number, py: number): Vec2 {
  return {
    x: clamp((px - m.x0) / m.scale, 0.04, DOMAIN_W - 0.04),
    y: clamp(DOMAIN_H - (py - m.y0) / m.scale, 0.04, DOMAIN_H - 0.04)
  };
}

const Lab01Inspector: React.FC<LabInspectorProps<Lab01Sim>> = ({ sim, params }) => {
  const field = ensureField(sim, params);
  const maxDiv = 6.0;
  const beforePct = clamp((field.divNormBefore / maxDiv) * 100, 0, 100);
  const afterPct = clamp((field.divNormAfter / maxDiv) * 100, 0, 100);
  const fluxMax = 1.6;
  const fluxHalfW = clamp(Math.abs(field.loopFlux) / fluxMax, 0, 1) * (264 * 0.5);
  const fluxX = field.loopFlux >= 0 ? 264 * 0.5 : 264 * 0.5 - fluxHalfW;
  const fluxBarColor = field.loopFlux >= 0 ? PALETTE.orange : PALETTE.blue;
  const eStar = Math.max(1e-9, field.energyStar);
  const solPct = clamp((field.energySol / eStar) * 100, 0, 100);
  const gradPct = clamp((field.energyGradP / eStar) * 100, 0, 100);
  const chkMax = 2.5;
  const macChkPct = clamp((field.macCheckerboardGradNorm / chkMax) * 100, 0, 100);
  const colChkPct = clamp((field.collocatedCheckerboardGradNorm / chkMax) * 100, 0, 100);

  // Pressure-Poisson residual decay curve in log10 space
  const resHist = field.residualHistory;
  const svgW = 264;
  const svgH = 82;
  const padL = 28;
  const padR = 10;
  const padT = 12;
  const padB = 20;
  const plotW = svgW - padL - padR;
  const plotH = svgH - padT - padB;
  const logs = resHist.map((r) => Math.log10(Math.max(1e-14, r)));
  const logMax = Math.max(0.5, ...logs);
  const logMin = Math.min(-12, ...logs);

  const pathD = logs
    .map((lv, idx) => {
      const px = padL + (idx / Math.max(1, logs.length - 1)) * plotW;
      const t = (lv - logMin) / Math.max(1e-6, logMax - logMin);
      const py = padT + (1 - t) * plotH;
      return `${idx === 0 ? "M" : "L"}${px.toFixed(1)},${py.toFixed(1)}`;
    })
    .join(" ");

  const h = React.createElement;
  return h(
    "div",
    { style: { display: "flex", flexDirection: "column", gap: 9 } },
    h(
      "svg",
      {
        viewBox: `0 0 ${svgW} 136`,
        width: "100%",
        style: { display: "block" },
        "aria-label": "Conservation metric bars"
      },
      h("text", { x: 0, y: 11, fontSize: 10, fontWeight: 600, fill: PALETTE.sub }, "Divergence ||∇·u||₂"),
      h(
        "text",
        {
          x: svgW,
          y: 11,
          textAnchor: "end",
          fontSize: 10,
          fontFamily: "ui-monospace, monospace",
          fill: field.divReductionPct > 90 ? PALETTE.green : PALETTE.orange
        },
        `${field.divNormBefore.toFixed(2)} → ${field.divNormAfter.toExponential(1)} (${field.divReductionPct.toFixed(0)}% ↓)`
      ),
      h("rect", { x: 0, y: 16, width: svgW, height: 6, rx: 3, fill: PALETTE.soft }),
      h("rect", { x: 0, y: 16, width: (beforePct / 100) * svgW, height: 6, rx: 3, fill: `${PALETTE.orange}55` }),
      h("rect", {
        x: 0,
        y: 16,
        width: (afterPct / 100) * svgW,
        height: 6,
        rx: 3,
        fill: field.divReductionPct > 90 ? PALETTE.green : PALETTE.orange
      }),
      h("text", { x: 0, y: 40, fontSize: 10, fontWeight: 600, fill: PALETTE.sub }, "Loop Flux ∮(u·n) ds"),
      h(
        "text",
        {
          x: svgW,
          y: 40,
          textAnchor: "end",
          fontSize: 10,
          fontFamily: "ui-monospace, monospace",
          fill: Math.abs(field.loopFlux) < 0.04 ? PALETTE.green : fluxBarColor
        },
        `${field.loopFlux >= 0 ? "+" : ""}${field.loopFlux.toFixed(3)}`
      ),
      h("rect", { x: 0, y: 45, width: svgW, height: 6, rx: 3, fill: PALETTE.soft }),
      fluxHalfW > 0
        ? h("rect", { x: fluxX, y: 45, width: fluxHalfW, height: 6, rx: 3, fill: fluxBarColor })
        : null,
      h("line", {
        x1: svgW * 0.5,
        y1: 43,
        x2: svgW * 0.5,
        y2: 53,
        stroke: PALETTE.mute,
        strokeWidth: 1
      }),
      h(
        "text",
        { x: 0, y: 69, fontSize: 10, fontWeight: 600, fill: PALETTE.sub },
        "Pythagorean Split"
      ),
      h(
        "text",
        { x: svgW, y: 69, textAnchor: "end", fontSize: 9.5, fontFamily: "ui-monospace, monospace", fill: PALETTE.purple },
        `${field.energyStar.toFixed(3)} = ${field.energySol.toFixed(3)} + ${field.energyGradP.toFixed(3)}`
      ),
      h("rect", { x: 0, y: 74, width: svgW, height: 7, rx: 3.5, fill: PALETTE.soft }),
      h("rect", { x: 0, y: 74, width: (solPct / 100) * svgW, height: 7, rx: 3.5, fill: PALETTE.green }),
      h("rect", {
        x: (solPct / 100) * svgW,
        y: 74,
        width: (gradPct / 100) * svgW,
        height: 7,
        rx: 3.5,
        fill: PALETTE.orange
      }),
      h(
        "text",
        { x: 0, y: 92, fontSize: 8.8, fontFamily: "ui-monospace, monospace", fill: PALETTE.mute },
        `Δorth=${field.energyOrthogonalityErr.toExponential(1)} · max|∇ₕ×∇ₕp|=${field.curlGradPMax.toExponential(1)}`
      ),
      h(
        "text",
        { x: 0, y: 112, fontSize: 10, fontWeight: 600, fill: PALETTE.sub },
        "Checkerboard ±p"
      ),
      h(
        "text",
        { x: svgW, y: 112, textAnchor: "end", fontSize: 9.5, fontFamily: "ui-monospace, monospace", fill: PALETTE.red },
        `Col=${field.collocatedCheckerboardGradNorm.toFixed(1)} vs MAC=${field.macCheckerboardGradNorm.toFixed(1)}`
      ),
      h("rect", { x: 0, y: 118, width: svgW, height: 6, rx: 3, fill: PALETTE.soft }),
      h("rect", { x: 0, y: 118, width: (macChkPct / 100) * svgW, height: 6, rx: 3, fill: PALETTE.green }),
      h("rect", { x: 0, y: 126, width: svgW, height: 5, rx: 2.5, fill: PALETTE.soft }),
      h("rect", { x: 0, y: 126, width: (colChkPct / 100) * svgW, height: 5, rx: 2.5, fill: PALETTE.red })
    ),
    h(
      "div",
      { style: { borderTop: `1px solid ${PALETTE.line}`, paddingTop: 7 } },
      h(
        "div",
        {
          style: {
            display: "flex",
            justifyContent: "space-between",
            fontSize: 10,
            fontWeight: 600,
            color: PALETTE.sub,
            marginBottom: 4
          }
        },
        h("span", null, "Poisson SOR Residual (log₁₀)"),
        h(
          "span",
          { style: { fontFamily: "ui-monospace, monospace", color: PALETTE.green } },
          resHist[resHist.length - 1]?.toExponential(1) ?? "0"
        )
      ),
      h(
        "svg",
        { viewBox: `0 0 ${svgW} ${svgH}`, width: "100%", style: { display: "block" } },
        h("rect", { x: padL, y: padT, width: plotW, height: plotH, rx: 4, fill: "#f8fafc", stroke: PALETTE.line }),
        h(
          "text",
          { x: padL - 4, y: padT + 8, textAnchor: "end", fontSize: 8.5, fontFamily: "ui-monospace, monospace", fill: PALETTE.mute },
          logMax.toFixed(0)
        ),
        h(
          "text",
          { x: padL - 4, y: padT + plotH, textAnchor: "end", fontSize: 8.5, fontFamily: "ui-monospace, monospace", fill: PALETTE.mute },
          logMin.toFixed(0)
        ),
        h(
          "text",
          { x: padL + plotW * 0.5, y: svgH - 4, textAnchor: "middle", fontSize: 8.5, fill: PALETTE.mute },
          `${field.sorIterations} Red-Black SOR Iterations (24×18 MAC)`
        ),
        pathD
          ? h("path", {
              d: pathD,
              fill: "none",
              stroke: PALETTE.green,
              strokeWidth: 2,
              strokeLinecap: "round"
            })
          : null
      )
    )
  );
};

function buildLab01Handles(
  safe: SafeRect,
  state: LabRenderState<Lab01Sim>
): DragHandle[] {
  const map = computeDomainMap(safe);
  const sPt = domToPx(map, state.sim.srcX, state.sim.srcY);
  const vPt = domToPx(map, state.sim.vorX, state.sim.vorY);
  const pPt = domToPx(map, state.sim.probeX, state.sim.probeY);
  const all: DragHandle[] = [
    { id: "source", x: sPt.x, y: sPt.y, radius: 9, label: "Fluid Source" },
    { id: "vortex", x: vPt.x, y: vPt.y, radius: 9, label: "Swirling Vortex" },
    { id: "probe", x: pPt.x, y: pPt.y, radius: 8, label: "Measuring Loop" }
  ];
  return all.filter((h) => isHandleFocused(state, h.id));
}

export const lab01Conservation: LabDefinition<Lab01Sim> = {
  slug: "conservation-projection",
  code: "0.1",
  pillarId: "foundations",
  title: "Conservation Laws & Leray Projection",
  shortTitle: "Leray Projection",
  subtitle:
    "Divergence-free PDE invariants, Pythagorean Helmholtz-Hodge splitting, staggered MAC vs collocated checkerboard modes, and winding numbers.",
  tags: ["Physics Theory", "Foundational"],
  previewKind: "vector",
  controlsSummary: "Drag Fluid Source, Swirling Vortex & Measuring Loop · Tune α, Γ, σ, U∞ & discretization",
  landmarkPapers: ["chorin1968", "pope2000", "barill2018", "jacobson2013"],
  hasTransport: true,
  introPages: [
    {
      id: "intro-1-hook",
      kicker: "Fluid Fundamentals",
      title: "Why Real Water Never Suffers Mass or Volume Leaks",
      body: "Here you are looking at a top-down 2D slice of flowing water: each arrow shows local fluid velocity `u` (speed and direction), and drifting dye dots trace the current. Try squeezing a sealed plastic bottle full of water: unlike air, water practically refuses to compress. In bulk real water or slow air below Mach 0.3 (about 30% of the speed of sound, where pressure barely squeezes the fluid), **mass and volume leaks never happen in nature**. Internal pressure pushes back instantaneously so local expansion rate (divergence `∇·u`, net outward flow per unit area) stays zero everywhere. Next, we build the two-step fix every simulator uses to enforce that rule: catch artificial volume leaks, then subtract pressure push to erase them without killing real whirlpools.",
      callout: "Real incompressible fluids never invent or lose volume: internal pressure enforces conservation instantaneously.",
      presetPatch: {
        geomMode: "mac",
        projFrac: 1.0,
        srcStrength: 0.0,
        vorStrength: 1.3,
        crossflow: 0.45,
        probeR: 0.14
      },
      visibleLayers: ["vectors"],
      canvasStage: "intro-hook",
      focusHandles: [],
      hudIndices: [],
      autoPlay: true,
      camera: { scale: 1.12, nx: 0.56, ny: 0.48, allowBleed: true }
    },
    {
      id: "intro-2-source",
      kicker: "Simulations vs. Nature",
      title: "Why Fluid Simulations Leak Volume (and Why Physicists Care)",
      body: "If real water never leaks volume, why do we study leaks? Because **mass and volume leaks DO happen inside computer simulations**! At each short simulation tick `Δt`, a standard fluid solver first advances velocity using inertia, gravity, and viscosity *before* knowing the new pressure, producing a tentative velocity field `u*`. That raw prediction `u*` creates **artificial numerical volume leaks** (positive divergence `∇·u* > 0`, drawn here as the orange **Fluid Source** acting like a phantom faucet inventing water, or `< 0` like a phantom drain). Left uncorrected, simulated oceans, weather models, and wind tunnels gain fake mass and blow up.",
      callout: "This orange Fluid Source is a simulation-only leak from an unprojected step `u*`, never real water appearing out of nowhere.",
      presetPatch: {
        geomMode: "mac",
        projFrac: 0.0,
        srcStrength: 1.6,
        vorStrength: 0.0,
        crossflow: 0.05,
        probeR: 0.14
      },
      visibleLayers: ["source", "vectors"],
      canvasStage: "intro-source",
      focusHandles: [],
      hudIndices: [],
      autoPlay: true,
      camera: { scale: 1.34, nx: 0.28, ny: 0.48, allowBleed: true }
    },
    {
      id: "intro-3-loop",
      kicker: "Measuring Conservation",
      title: "How a Closed Loop Catches Simulation Leaks (Out − In)",
      body: "To locate artificial leaks inside a solver's unprojected velocity field `u*`, physicists draw an imaginary closed hoop (this blue dashed **Measuring Loop**) and tally every drop crossing its rim. Blue arrows pointing inward subtract from orange arrows pointing outward to give **Net Outward Flow (`Out − In`)**, called **flux**. In real open water, every loop gives `Out − In = 0` because pass-through flow cancels cleanly; inside an unprojected simulation step, a nonzero reading pinpoints exactly where the solver invented or lost volume.",
      callout: "Zero `Out − In` matches real incompressible flow; nonzero `Out − In` catches artificial volume creation or loss inside `u*`.",
      presetPatch: {
        geomMode: "mac",
        projFrac: 0.0,
        srcStrength: 1.5,
        vorStrength: 0.0,
        crossflow: 0.05,
        probeR: 0.14
      },
      visibleLayers: ["source", "vectors", "probe"],
      canvasStage: "intro-loop",
      focusHandles: [],
      hudIndices: [2],
      autoPlay: true,
      camera: { scale: 1.18, nx: 0.40, ny: 0.52, allowBleed: true }
    },
    {
      id: "intro-4-vortex",
      kicker: "Real Motion vs. Artifacts",
      title: "Real Physical Whirlpools Spin Without Leaking Volume",
      body: "Now contrast the simulator's unphysical orange Fluid Source with the purple **Swirling Vortex** on the right (where small purple/green corner dots mark local spin, or **vorticity**: purple = counter-clockwise, green = clockwise). Unlike a phantom source, a vortex IS a **real physical flow feature** (like a river whirlpool or wingtip swirl): fluid races fast in tight circles *tangent* to the hoop instead of bursting outward across it. That keeps `Out − In = 0` while tangential **circulation `Γ`** (flow speed summed along the rim) is large, so pressure projection must erase artificial leaks without killing real eddies.",
      callout: "Orange source = simulation-only leak (`Out − In > 0`). Purple vortex = real physical swirl (`|Γ| > 0`, `Out − In = 0`).",
      presetPatch: {
        geomMode: "mac",
        projFrac: 0.0,
        srcStrength: 1.5,
        vorStrength: 1.4,
        crossflow: 0.05,
        probeR: 0.14
      },
      visibleLayers: ["source", "vortex", "vectors", "vorticity", "probe"],
      canvasStage: "intro-vortex",
      focusHandles: [],
      hudIndices: [2, 3],
      autoPlay: true,
      camera: { scale: 1.16, nx: 0.62, ny: 0.48, allowBleed: true }
    }
  ],
  defaultParams: {
    geomMode: "mac",
    projFrac: 0.0,
    srcStrength: 1.5,
    vorStrength: 1.2,
    crossflow: 0.15,
    probeR: 0.14
  },
  controls: [
    {
      kind: "segment",
      key: "geomMode",
      label: "Discretization",
      options: [
        { value: "mac", label: "MAC Staggered" },
        { value: "collocated", label: "Collocated ±p" },
        { value: "lagrangian", label: "Lagrangian" },
        { value: "unstructured", label: "Dual + Winding" }
      ]
    },
    {
      kind: "slider",
      key: "projFrac",
      label: "Leray Projection α",
      min: 0,
      max: 1,
      step: 0.02,
      format: (v) => `${Math.round(v * 100)}%`
    },
    {
      kind: "slider",
      key: "srcStrength",
      label: "Source / Sink σ",
      min: -2,
      max: 2,
      step: 0.1
    },
    {
      kind: "slider",
      key: "vorStrength",
      label: "Vortex Circulation Γ",
      min: -2,
      max: 2,
      step: 0.1
    },
    {
      kind: "slider",
      key: "crossflow",
      label: "Crossflow U∞",
      min: -1,
      max: 1,
      step: 0.1
    },
    {
      kind: "slider",
      key: "probeR",
      label: "Flux Loop Radius",
      min: 0.08,
      max: 0.25,
      step: 0.01
    }
  ],
  presets: [
    {
      id: "raw-source",
      label: "Raw Compressible Source",
      description: "Unprojected source (α = 0): large divergence and positive loop flux.",
      params: {
        geomMode: "mac",
        projFrac: 0.0,
        srcStrength: 1.6,
        vorStrength: 0.0,
        crossflow: 0.0,
        probeR: 0.15
      }
    },
    {
      id: "collocated-checkerboard",
      label: "Collocated Checkerboard ±p",
      description: "Central diff (p[i+1]-p[i-1])/2h misses alternating (-1)^(i+j) pressure modes.",
      params: {
        geomMode: "collocated",
        projFrac: 1.0,
        srcStrength: 1.5,
        vorStrength: 1.2,
        crossflow: 0.15,
        probeR: 0.14
      }
    },
    {
      id: "vortex-source-projected",
      label: "MAC Leray Projected (α = 1)",
      description: "Staggered MAC fluxes (p[i+1]-p[i])/h couple neighbors and satisfy Pythagorean split.",
      params: {
        geomMode: "mac",
        projFrac: 1.0,
        srcStrength: 1.5,
        vorStrength: 1.5,
        crossflow: 0.2,
        probeR: 0.14
      }
    }
  ],
  steps: [
    {
      id: "conservation-flux",
      title: "Step 1 · Catching Volume Creation with Gauss's Flux Law",
      body: "You are inspecting a raw unprojected simulation velocity field `u*`, before pressure correction runs. Gauss's Divergence Theorem gives solvers a direct conservation test: net flow crossing a closed rim (`Out − In`) equals the total fluid volume being created or destroyed inside it. Test this hypothesis: does fast pass-through wind alone make `Out − In > 0`, or only an internal leak? Compare empty crossflow against the orange Fluid Source.",
      tryPrompt: "Drag the blue Measuring Loop from empty pass-through flow onto the orange Fluid Source until Out − In > +0.35.",
      presetPatch: {
        geomMode: "mac",
        projFrac: 0.0,
        srcStrength: 1.5,
        vorStrength: 0.0,
        crossflow: 0.05,
        probeR: 0.14
      },
      visibleControls: ["srcStrength", "probeR"],
      visibleLayers: ["source", "vectors", "probe"],
      canvasStage: "source-flux",
      focusHandles: ["probe"],
      hudIndices: [2],
      usesClock: true,
      autoPlay: true,
      camera: { scale: 1.15, nx: 0.39, ny: 0.50, allowBleed: true },
      goal: {
        prompt: "Test Gauss's Flux Law: drag the Measuring Loop from empty wind onto the orange Fluid Source until Out − In > +0.35.",
        check: (sim, params) => ensureField(sim, params).loopFlux > 0.35,
        progressText: (sim, params) =>
          `Out − In: ${ensureField(sim, params).loopFlux.toFixed(3)} (target > +0.350)`,
        insight:
          "Only unprojected numerical sources/sinks (or external pipes entering a 2D slice) create net boundary flux; pass-through flow cancels out."
      },
      whyExplanation:
        "We evaluated Gauss's Divergence Theorem (`Out − In`) on the unprojected velocity `u*`. Away from the orange Fluid Source, every drop entering the left side of the loop exits the right side, so net outward flow stays near zero. Enclosing the source traps outward arrows because `u*` artificially adds fluid volume inside the rim; in real bulk water, instantaneous pressure keeps `Out − In = 0` everywhere.",
      takeaway:
        "Net boundary flux measures the total fluid created or destroyed inside a closed loop.",
      formalization: {
        label: "Formalize the Divergence Theorem",
        formula:
          "\\oint_{\\partial\\Omega} \\mathbf{u}\\cdot\\mathbf{n}\\,ds = \\iint_\\Omega (\\nabla\\cdot\\mathbf{u})\\,dA",
        note: "Mass conservation in an incompressible fluid requires $\\nabla\\cdot\\mathbf{u} = 0$, so any closed loop encloses zero net flux [@anderson2010].",
        citations: ["anderson2010"]
      }
    },
    {
      id: "vortex-circulation",
      title: "Step 2 · Why Whirling Vortices Conserve Volume",
      body: "In Step 1, enclosing `u*`'s artificial orange faucet drove `Out − In > +0.35`. Now test whether fast spinning motion also looks like a volume leak: compare the orange source with the purple Swirling Vortex (surrounded by purple/green corner vorticity dots). A real river whirlpool spins fast, yet solvers must separate tangential circulation `Γ` from artificial divergence so pressure correction never kills real eddies.",
      tryPrompt: "Drag the blue Measuring Loop onto the purple Swirling Vortex so |Out − In| < 0.08 and |Swirl| > 0.30.",
      presetPatch: {
        geomMode: "mac",
        projFrac: 0.0,
        srcStrength: 1.5,
        vorStrength: 1.4,
        crossflow: 0.05,
        probeR: 0.14
      },
      visibleControls: ["vorStrength", "probeR"],
      visibleLayers: ["source", "vortex", "vectors", "vorticity", "probe"],
      canvasStage: "vortex-circulation",
      focusHandles: ["probe"],
      hudIndices: [2, 3],
      usesClock: true,
      autoPlay: true,
      camera: { scale: 1.15, nx: 0.62, ny: 0.48, allowBleed: true },
      goal: {
        prompt:
          "Test circulation vs. flux: drag the Measuring Loop onto the purple Swirling Vortex so |Out − In| < 0.08 and |Swirl| > 0.30.",
        check: (sim, params) => {
          const f = ensureField(sim, params);
          return Math.abs(f.loopFlux) < 0.08 && Math.abs(f.loopCirculation) > 0.3;
        },
        progressText: (sim, params) => {
          const f = ensureField(sim, params);
          return `|flux|=${Math.abs(f.loopFlux).toFixed(3)} (<0.08) · |Γ|=${Math.abs(f.loopCirculation).toFixed(3)} (>0.30)`;
        },
        insight:
          "A pure vortex is already divergence-free (zero net flux), carrying all its energy in tangential circulation."
      },
      whyExplanation:
        "We measured both normal flux (`Out − In`) and tangential circulation (`Γ`) around the purple vortex. Even though fluid whips fast around its core, arrows run tangent to the blue loop instead of bursting outward across it. That keeps `Out − In` near zero (zero volume leak) while `|Γ|` is large, proving projection must erase sources while leaving vortices intact.",
      takeaway:
        "Incompressible projection must remove outward source flux without killing swirling vorticity.",
      formalization: {
        label: "Formalize Circulation & Curl",
        formula:
          "\\Gamma = \\oint_{\\partial\\Omega} \\mathbf{u}\\cdot\\mathbf{t}\\,ds = \\iint_\\Omega (\\nabla\\times\\mathbf{u})_z\\,dA",
        note: "Stokes' theorem links tangential loop circulation to enclosed vorticity $\\omega_z = \\partial_x v - \\partial_y u$ [@anderson2010; @chorin1968].",
        citations: ["anderson2010", "chorin1968"]
      }
    },
    {
      id: "leray-projection",
      title: "Step 3 · Computing Pressure on a Grid: Collocated vs. Staggered MAC",
      bridgePages: [
        {
          id: "bridge-3a-collocated",
          kicker: "Concept Bridge 1 of 2",
          title: "Slicing Space Into Cells & the Collocated Blind Spot",
          body: "In Steps 1 and 2, we worked on a smooth sheet and separated an artificial simulation leak (`Out − In > 0`) from a real whirlpool (`Out − In = 0`). To solve for pressure `p` on a computer, we slice space into square cells. In a **collocated grid**, pressure `p` and velocity `(u, v)` live together at cell centers: simple on curved meshes, yet wide slope math `(p[i+1] − p[i−1]) / (2h)` skips cell `i` completely! The red banner metric `∇₂ₕp_chk` measures that wide central-difference slope on an alternating `+p / −p` checkerboard stripe (a purely numerical artifact): it drops near zero so red-blue stripes hide unseen.",
          callout: "Collocated central differences skip cell `i`, leaving alternating `±p` stripes invisible (`∇₂ₕp_chk ≈ 0`).",
          presetPatch: {
            geomMode: "collocated",
            projFrac: 1.0,
            srcStrength: 1.5,
            vorStrength: 1.4,
            crossflow: 0.15,
            probeR: 0.14
          },
          visibleLayers: ["grid", "checkerboard", "vectors"],
          canvasStage: "discretization",
          focusHandles: [],
          hudIndices: [0, 4],
          autoPlay: false,
          camera: { scale: 1.10, nx: 0.5, ny: 0.5, allowBleed: true }
        },
        {
          id: "bridge-3b-mac",
          kicker: "Concept Bridge 2 of 2",
          title: "The Staggered MAC Grid & Zero Spurious Spin",
          body: "How do we cure that collocated blind spot? A **Marker-and-Cell (MAC) staggered grid** (Harlow & Welch, 1965) keeps pressure `p` at cell centers, but shifts horizontal velocity `u` onto **vertical cell walls** and vertical velocity `v` onto **horizontal cell walls**. Now pressure push uses touching neighbors `(p[i+1] − p[i]) / h`, so checkerboard stripes cannot hide! It also keeps HUD metric `max|∇×∇p|` (the worst spurious spin invented by a pressure push) at machine zero (`~1e-14`), at the cost of tracking separate face arrays compared to collocated curved-mesh solvers.",
          callout: "Staggered MAC couples adjacent cells directly (`∇×∇p = 0`), whereas collocated grids simplify curved meshes at the cost of needing Rhie-Chow stabilization.",
          presetPatch: {
            geomMode: "mac",
            projFrac: 1.0,
            srcStrength: 1.5,
            vorStrength: 1.4,
            crossflow: 0.15,
            probeR: 0.14
          },
          visibleLayers: ["grid", "vectors"],
          canvasStage: "discretization",
          focusHandles: [],
          hudIndices: [0, 4],
          autoPlay: false,
          camera: { scale: 1.10, nx: 0.5, ny: 0.5, allowBleed: true }
        }
      ],
      body: "On screen is a **collocated** pressure grid where alternating red-blue `±p` checkerboard stripes (a numerical grid artifact, never real water pressure) sit undetected because wide slope `∇₂ₕp_chk` skips cell `i`. Switch **Discretization** to **MAC Staggered** to move velocities onto shared cell walls, coupling touching neighbors `(p[i+1] − p[i]) / h` while keeping `max|∇×∇p|` near zero.",
      tryPrompt: "Switch Discretization from Collocated ±p to MAC Staggered to see staggered edge velocities eliminate the checkerboard defect.",
      presetPatch: {
        geomMode: "collocated",
        projFrac: 1.0,
        srcStrength: 1.5,
        vorStrength: 1.4,
        crossflow: 0.15,
        probeR: 0.14
      },
      visibleControls: ["geomMode"],
      visibleLayers: ["grid", "checkerboard", "vectors"],
      canvasStage: "discretization",
      focusHandles: [],
      hudIndices: [0, 4, 1],
      usesClock: false,
      autoPlay: false,
      camera: { scale: 1.12, nx: 0.5, ny: 0.5, allowBleed: true },
      goal: {
        prompt: "Switch Discretization to MAC Staggered to eliminate the red-blue checkerboard pressure defect.",
        check: (_sim, params) => String(params.geomMode ?? "collocated") === "mac",
        progressText: (_sim, params) =>
          `Mode: ${String(params.geomMode ?? "collocated") === "mac" ? "MAC Staggered ✓" : "Collocated ±p"}`,
        insight:
          "Staggered face differences couple adjacent cells so checkerboards cannot hide in the discrete gradient nullspace."
      },
      whyExplanation:
        "We compared collocated vs. staggered MAC pressure discretizations. On a collocated grid, `(p[i+1] − p[i−1]) / (2h)` skips cell `i`, so alternating `+1 / −1 / +1` stripes cancel to zero slope (industrial collocated codes fix this with **Rhie-Chow** stabilization, mixing face pressure differences). Placing `u` and `v` on staggered MAC cell walls computes `(p[i+1] − p[i]) / h` directly across shared faces, eliminating checkerboards and keeping `max|∇×∇p| = 0` so pressure pushes never invent fake swirls.",
      microCheck: {
        question:
          "Why does a collocated central-difference pressure Poisson solver permit spurious checkerboard pressure oscillations?",
        options: [
          "Because `(p[i+1] - p[i-1]) / (2h)` vanishes identically on alternating `(-1)^(i+j)` modes",
          "Because staggered MAC grids store vorticity at cell centers instead of corners",
          "Because Red-Black SOR diverges whenever crossflow `U∞ > 0`",
          "Because incompressible water cannot sustain a pressure gradient across flat walls"
        ],
        correctIndex: 0,
        hint: "Look at which neighbors `(p[i+1] - p[i-1]) / (2h)` samples: on an alternating `+1, -1, +1` pattern, cell `i+1` and cell `i-1` always share the same sign.",
        explanation:
          "Central differences skip adjacent cells, placing `(-1)^(i+j)` checkerboard modes in the discrete nullspace of both gradient and wide Laplacian operators."
      },
      takeaway:
        "Staggered MAC face differences eliminate pressure checkerboards and keep discrete curl(grad p) equal to zero.",
      formalization: {
        label: "Formalize MAC Staggered Operators",
        formula:
          "(\\nabla_h p)_{i+1/2,j} = \\frac{p_{i+1,j} - p_{i,j}}{h}, \\qquad \\nabla_h \\times \\nabla_h p \\equiv 0",
        note: "On a staggered MAC grid [@chorin1968], face gradients couple adjacent cells and corner curl of a gradient vanishes to machine precision (`~1e-14`).",
        citations: ["chorin1968"]
      }
    },
    {
      id: "helmholtz-hodge",
      title: "Step 4 · Leray Projection: Subtracting Pressure Push to Recover Pure Flow",
      bridgePages: [
        {
          id: "bridge-4a-pressure-poisson",
          kicker: "Concept Bridge 1 of 2",
          title: "How Subtracting Pressure Push Kills Leaks (Pressure-Poisson)",
          body: "Why does subtracting `α∇p` from the raw prediction `u*` erase volume leaks? Taking the divergence of `u = u* − ∇p` and demanding `∇·u = 0` yields the **Pressure-Poisson** equation `∇²p = ∇·u*`, which the solver relaxes iteratively using Red-Black SOR on our MAC grid. Because a pure divergence-free flow `u_sol` and a pure pressure gradient `∇p` are perpendicular (orthogonal), kinetic energy obeys a right-triangle Pythagorean split `||u*||² = ||u_sol||² + ||∇p||²` shown in the top green banner.",
          callout: "Solving `∇²p = ∇·u*` and subtracting `∇p` removes the artificial leak cleanly while keeping the orthogonal vortex intact.",
          presetPatch: {
            geomMode: "mac",
            projFrac: 1.0,
            srcStrength: 1.5,
            vorStrength: 1.4,
            crossflow: 0.15,
            probeR: 0.14
          },
          visibleLayers: ["source", "vortex", "vectors", "pythagorean"],
          canvasStage: "synthesis",
          focusHandles: [],
          hudIndices: [0, 1],
          autoPlay: true,
          camera: { scale: 1.0, nx: 0.5, ny: 0.5, allowBleed: true }
        },
        {
          id: "bridge-4b-winding-lagrangian",
          kicker: "Concept Bridge 2 of 2",
          title: "Particle Views & Winding Numbers on Unstructured Obstacles",
          body: "Beyond Eulerian grids, fluid simulators often switch representations depending on geometry. **Lagrangian** mode follows drifting fluid particles along their flow paths rather than holding fixed cells. **Dual + Winding** mode handles messy triangle meshes around irregular solid obstacles by computing the generalized winding number `W(probe)`: it sums the signed angles swept by every polygon edge around a point (`|W| ≈ 1` inside the solid obstacle, `W ≈ 0` outside in fluid), giving a rock-solid inside/outside mask.",
          callout: "Try **Dual + Winding** (`W(probe) ≈ 1` inside, `0` outside) and **Lagrangian** in the Discretization control or Sandbox.",
          presetPatch: {
            geomMode: "unstructured",
            projFrac: 1.0,
            srcStrength: 1.5,
            vorStrength: 1.4,
            crossflow: 0.15,
            probeR: 0.14
          },
          visibleLayers: ["unstructured", "vectors", "probe"],
          canvasStage: "synthesis",
          focusHandles: ["probe"],
          hudIndices: [0, 5],
          autoPlay: false,
          camera: { scale: 1.0, nx: 0.5, ny: 0.5, allowBleed: true }
        }
      ],
      body: "Now put Steps 1 to 3 together on our checkerboard-free **MAC grid**. The solver solves the Pressure-Poisson equation `∇²p = ∇·u*` wherever Step 1's unprojected step `u*` invented volume, then applies **Leray projection** (`u = u* − α∇p`). Slide **Leray Projection α** toward `100%` to watch divergence plunge (`Div ↓`), Step 2's vortex stay spinning, and the green banner verify `||u*||² = ||u_sol||² + ||∇p||²` (you can also inspect **Lagrangian** or **Dual + Winding** in Discretization).",
      tryPrompt: "Raise Leray Projection α to 95% or higher so domain divergence drops by at least 95%.",
      presetPatch: {
        geomMode: "mac",
        projFrac: 0.0,
        srcStrength: 1.5,
        vorStrength: 1.4,
        crossflow: 0.15,
        probeR: 0.14
      },
      visibleControls: ["projFrac", "geomMode"],
      visibleLayers: [
        "source",
        "vortex",
        "vectors",
        "divergence",
        "vorticity",
        "probe",
        "pythagorean",
        "unstructured"
      ],
      canvasStage: "synthesis",
      focusHandles: ["source", "vortex", "probe"],
      hudIndices: [0, 1, 2, 4],
      usesClock: true,
      autoPlay: true,
      camera: { scale: 1.0, nx: 0.5, ny: 0.5, allowBleed: true },
      goal: {
        prompt: "Raise Leray Projection α ≥ 95% so domain divergence drops by at least 95%.",
        check: (sim, params) =>
          Number(params.projFrac ?? 0) >= 0.95 &&
          ensureField(sim, params).divReductionPct >= 95,
        progressText: (sim, params) =>
          `α=${Math.round(Number(params.projFrac ?? 0) * 100)}% · Div ↓=${ensureField(sim, params).divReductionPct.toFixed(1)}% (target ≥ 95%)`,
        insight:
          "At α = 100%, the projected field is strictly solenoidal and obeys the exact Pythagorean energy split."
      },
      whyExplanation:
        "We solved the Pressure-Poisson equation `∇²p = ∇·u*` and subtracted `α∇p` from the unprojected field `u*`. By the **Helmholtz-Hodge theorem**, any velocity splits into an orthogonal **solenoidal** (divergence-free) part `u_sol` preserving Step 2's vortex and an **irrotational** (curl-free) pressure push `∇p` canceling Step 1's source, giving the exact Pythagorean energy split `||u*||² = ||u_sol||² + ||∇p||²`.",
      takeaway:
        "Leray projection subtracts the pressure gradient to isolate the orthogonal divergence-free velocity field.",
      formalization: {
        label: "Formalize Helmholtz-Hodge & Winding",
        formula:
          "\\mathbf{u}^* = \\mathbf{u}_{\\mathrm{sol}} + \\nabla p, \\qquad \\|\\mathbf{u}^*\\|_2^2 = \\|\\mathbf{u}_{\\mathrm{sol}}\\|_2^2 + \\|\\nabla p\\|_2^2",
        note: "Chorin's projection [@chorin1968] solves $\\nabla^2 p = \\nabla\\cdot\\mathbf{u}^*$ while generalized winding numbers $W(\\mathbf{x})$ [@jacobson2013; @barill2018] classify unstructured solids in Dual + Winding mode.",
        citations: ["chorin1968", "jacobson2013", "barill2018"]
      }
    }
  ],
  masteryQuiz: [
    {
      id: "quiz-01-divergence-loop",
      title: "Interpreting Net Boundary Flux",
      question:
        "If you draw the blue Measuring Loop around an empty patch of fast, straight left-to-right wind with no sources or sinks inside, what is `Out − In`?",
      options: [
        "Positive and proportional to the wind speed `U∞`",
        "Zero, because every drop crossing in on the left exits on the right",
        "Negative, because fast air lowers pressure inside the loop",
        "Equal to the tangential circulation `Γ` around the rim"
      ],
      correctIndex: 1,
      hint: "Trace an arrow entering the left side (blue, inward) and the matching arrow exiting the right side (orange, outward).",
      explanation:
        "By Gauss's Divergence Theorem, `Out − In` measures any artificial simulation volume leak (or external pipe inflow into a 2D slice) *inside* the loop. Uniform crossflow simply passes through, so inflow and outflow cancel to zero.",
      presetPatch: {
        geomMode: "mac",
        projFrac: 0.0,
        srcStrength: 0.0,
        vorStrength: 0.0,
        crossflow: 0.8,
        probeR: 0.14
      },
      visibleLayers: ["vectors", "probe"],
      hudIndices: [2],
      autoPlay: true
    },
    {
      id: "quiz-01-vortex-vs-source",
      title: "Vortex vs. Volume Leak",
      question:
        "Why does placing the Measuring Loop over a pure Swirling Vortex produce high circulation `|Γ|` while keeping `Out − In` near zero?",
      options: [
        "A vortex cancels out pressure on a collocated grid",
        "Fluid velocity stops completely inside the measuring loop",
        "Velocity arrows spin tangent to the circular rim instead of bursting outward across it",
        "Water molecules compress tightly inside the vortex core"
      ],
      correctIndex: 2,
      hint: "Focus on the angle between the spinning fluid arrows and the outward normal of the dashed blue circle.",
      explanation:
        "Flux (`Out − In`) adds up only the *normal* velocity crossing the rim, while circulation `Γ` adds up only the *tangential* velocity along the rim. A pure whirlpool has zero divergence, so projection must preserve it.",
      presetPatch: {
        geomMode: "mac",
        projFrac: 0.0,
        srcStrength: 0.0,
        vorStrength: 1.8,
        crossflow: 0.0,
        probeR: 0.14
      },
      visibleLayers: ["vortex", "vectors", "vorticity", "probe"],
      hudIndices: [2, 3],
      autoPlay: true
    },
    {
      id: "quiz-01-mac-tradeoff",
      title: "Engineering Tradeoff: Collocated vs. MAC",
      question:
        "When choosing between a **Collocated** grid and a **Staggered MAC** grid, which statement accurately captures the tradeoff?",
      options: [
        "Collocated grids never suffer checkerboards, whereas MAC grids require Rhie-Chow stabilization",
        "MAC grids store all velocities and pressures at one point, making curved unstructured car meshes trivial",
        "Collocated grids cannot represent nonzero crossflow `U∞`",
        "MAC grids couple adjacent cells to prevent checkerboards automatically, while collocated grids simplify data structures on unstructured meshes"
      ],
      correctIndex: 3,
      hint: "Compare where `u`, `v`, and `p` live in memory and which two pressure cells appear in `(p[i+1] - p[i]) / h` versus `(p[i+1] - p[i-1]) / (2h)`.",
      explanation:
        "Staggered MAC grids store velocities on cell faces for exact checkerboard-free coupling and `curl(grad p) = 0`, while collocated grids keep all variables at cell centers (simpler on curved unstructured meshes, provided extra stabilization is added).",
      presetPatch: {
        geomMode: "collocated",
        projFrac: 1.0,
        srcStrength: 1.5,
        vorStrength: 1.4,
        crossflow: 0.15,
        probeR: 0.14
      },
      visibleLayers: ["grid", "checkerboard", "vectors"],
      hudIndices: [0, 4],
      autoPlay: false
    },
    {
      id: "quiz-01-pythagorean-energy",
      title: "Helmholtz-Hodge Energy Split",
      question:
        "After a full (`α = 100%`) Leray projection splits raw velocity `u* = u_sol + ∇p`, how does the kinetic energy of `u*` relate to `u_sol` and `∇p`?",
      options: [
        "`||u*||² = ||u_sol||² + ||∇p||²` because the divergence-free and curl-free parts are orthogonal",
        "`||u_sol||²` always increases above `||u*||²` because pressure adds work",
        "`||u*||² = ||u_sol||² - ||∇p||²` because vortices cancel sources",
        "`||∇p||²` must always equal zero before projection can start"
      ],
      correctIndex: 0,
      hint: "Think about the right-triangle identity shown in the green banner at the top of Step 4.",
      explanation:
        "By integration by parts (with matching boundary conditions), a divergence-free field and a pure gradient field are orthogonal (`⟨u_sol, ∇p⟩ = 0`), so projection obeys the Pythagorean theorem `||u*||² = ||u_sol||² + ||∇p||²` and never invents energy.",
      presetPatch: {
        geomMode: "mac",
        projFrac: 1.0,
        srcStrength: 1.5,
        vorStrength: 1.4,
        crossflow: 0.15,
        probeR: 0.14
      },
      visibleLayers: ["source", "vortex", "vectors", "pythagorean"],
      hudIndices: [0, 1],
      autoPlay: true
    },
    {
      id: "quiz-01-winding-number",
      title: "Inside/Outside Masks on Unstructured Shapes",
      question:
        "In **Dual + Winding** mode, how does the generalized winding number `W(probe)` tell whether a grid point sits inside or outside a closed 2D obstacle polygon?",
      options: [
        "It checks whether `W` exceeds the maximum speed `|u|` on the grid",
        "It sums the signed angle swept by every boundary edge around the probe: `|W| ≈ 1` inside, `W ≈ 0` outside",
        "It counts how many horizontal checkerboard stripes cross the polygon",
        "It runs 50 steps of backward heat diffusion from the polygon boundary"
      ],
      correctIndex: 1,
      hint: "Stand inside a closed room and trace your finger 360° around the walls (`2π / 2π = 1`); stand outside and back-and-forth angles cancel to `0`.",
      explanation:
        "The winding number sums signed angles subtended by polygon segments divided by `2π`. Points inside wrap a full turn (`|W| = 1`), while points outside cancel (`W = 0`), robustly separating fluid from solid even on messy geometry.",
      presetPatch: {
        geomMode: "unstructured",
        projFrac: 1.0,
        srcStrength: 1.5,
        vorStrength: 1.4,
        crossflow: 0.15,
        probeR: 0.14
      },
      visibleLayers: ["unstructured", "vectors", "probe"],
      hudIndices: [0, 2],
      autoPlay: false
    }
  ],
  diveDeeper: [
    {
      id: "chorin-equations",
      title: "Chorin (1968) Navier-Stokes & Leray Projection",
      category: "theory",
      markdown:
        "Incompressible Navier-Stokes couples momentum advection-diffusion with the kinematic constraint $\\nabla\\cdot\\mathbf{u} = 0$ [@chorin1968; @anderson2010]. Fractional-step projection computes an unconstrained velocity $\\mathbf{u}^*$, solves the elliptic Pressure-Poisson equation, and projects onto the divergence-free manifold $\\mathbb{P}(\\mathbf{u}^*)$.",
      formula:
        "\\nabla^2 p = \\frac{1}{\\Delta t}\\nabla\\cdot\\mathbf{u}^*, \\qquad \\mathbf{u}^{n+1} = \\mathbf{u}^* - \\Delta t\\,\\nabla p \\implies \\nabla\\cdot\\mathbf{u}^{n+1} = 0",
      citations: ["chorin1968", "anderson2010"]
    },
    {
      id: "representations-winding",
      title: "Staggered MAC vs Collocated Grids & Winding Numbers",
      category: "architecture",
      markdown:
        "Staggered MAC grids store normal velocities on faces and pressure at cell centers so $p_{i+1}-p_i$ kills checkerboard modes and corner curl satisfies $\\nabla_h\\times\\nabla_h p \\equiv 0$. On unstructured CAD soups, fast winding numbers evaluate signed solid angle $\\Omega_j$ per face to separate fluid from solid cleanly [@jacobson2013; @barill2018].",
      formula:
        "W(\\mathbf{x}) = \\frac{1}{2\\pi}\\sum_{j=1}^{M} \\operatorname{atan2}\\!\\left(\\det(\\mathbf{a}_j, \\mathbf{b}_j),\\; \\mathbf{a}_j \\cdot \\mathbf{b}_j\\right) \\in \\{0, 1\\}",
      citations: ["jacobson2013", "barill2018"]
    },
    {
      id: "tensor-shapes-cross-pillar",
      title: "Tensor Shapes & Cross-Pillar PDE Constraints",
      category: "systems",
      markdown:
        "A 2D staggered MAC solver stores velocity faces `(B, 2, H+1, W)` and cell pressure `(B, 1, H, W)`. Neural surrogates like Physics-Based Flow Matching [@pbfm2026] embed a differentiable projection layer or residual penalty directly at inference time so generated turbulent spectra obey Kolmogorov & mass conservation laws [@pope2000].",
      formula:
        "\\mathcal{L}_{\\mathrm{phys}}(\\hat{\\mathbf{u}}) = \\|\\nabla\\cdot\\hat{\\mathbf{u}}\\|_2^2 + \\lambda_{\\mathrm{res}}\\|\\mathcal{R}(\\hat{\\mathbf{u}})\\|_2^2",
      citations: ["pbfm2026", "pope2000"]
    }
  ],
  initSim(params) {
    const sim: Lab01Sim = {
      srcX: 0.28,
      srcY: 0.52,
      vorX: 0.68,
      vorY: 0.54,
      probeX: 0.47,
      probeY: 0.36,
      particles: seedParticles(200),
      field: null as unknown as ConservationField,
      lastKey: ""
    };
    ensureField(sim, params);
    return sim;
  },
  resetSim(sim, params) {
    sim.srcX = 0.28;
    sim.srcY = 0.52;
    sim.vorX = 0.68;
    sim.vorY = 0.54;
    sim.probeX = 0.47;
    sim.probeY = 0.36;
    sim.particles = seedParticles(200);
    sim.lastKey = "";
    ensureField(sim, params);
  },
  stepSim(sim, dt, params) {
    const field = ensureField(sim, params);
    if (dt <= 0) return;
    const subDt = Math.min(0.03, dt) * 0.45;
    for (let i = 0; i < sim.particles.length; i++) {
      const p = sim.particles[i];
      const vel = sampleExtendedField(sim, params, field, p.x, p.y);
      // Midpoint RK2 advection across full unbounded viewport (including 0.55x zoom out)
      const mx = p.x + 0.5 * subDt * vel.x;
      const my = p.y + 0.5 * subDt * vel.y;
      const velMid = sampleExtendedField(sim, params, field, mx, my);
      p.x += subDt * velMid.x;
      p.y += subDt * velMid.y;
      p.age += dt;
      p.trail.push({ x: p.x, y: p.y });
      if (p.trail.length > 16) p.trail.shift();

      const outOfBounds =
        p.x < -1.1 ||
        p.x > DOMAIN_W + 1.1 ||
        p.y < -0.65 ||
        p.y > DOMAIN_H + 0.65;
      if (outOfBounds || p.age > p.maxAge) {
        const u1 = ((Math.sin((i + p.age * 17) * 12.9898) * 43758.5453) % 1 + 1) % 1;
        const u2 = ((Math.sin((i + p.age * 31) * 78.233) * 29431.7123) % 1 + 1) % 1;
        p.x = -1.05 + u1 * (DOMAIN_W + 2.1);
        p.y = -0.6 + u2 * (DOMAIN_H + 1.2);
        p.age = 0;
        p.trail = [{ x: p.x, y: p.y }];
      }
    }
  },
  getHud(sim, params) {
    const field = ensureField(sim, params);
    const wProbe = windingAroundPolygon(sim.probeX, sim.probeY, SAMPLE_POLYGON);
    return [
      {
        label: "||∇·u||₂",
        value: field.divNormAfter.toFixed(3),
        tone: field.divReductionPct > 90 ? "green" : "orange"
      },
      {
        label: "Div ↓",
        value: `${field.divReductionPct.toFixed(1)}%`,
        tone: field.divReductionPct > 90 ? "green" : "amber"
      },
      {
        label: "Loop Flux",
        value: `${field.loopFlux >= 0 ? "+" : ""}${field.loopFlux.toFixed(3)}`,
        tone: Math.abs(field.loopFlux) < 0.04 ? "green" : "blue"
      },
      {
        label: "Circulation",
        value: `${field.loopCirculation >= 0 ? "+" : ""}${field.loopCirculation.toFixed(3)}`,
        tone: "purple"
      },
      {
        label: "max|∇×∇p|",
        value: field.curlGradPMax.toExponential(0),
        tone: field.curlGradPMax < 1e-10 ? "green" : "orange"
      },
      {
        label: "W(probe)",
        value: Math.round(wProbe).toString(),
        tone: Math.abs(wProbe) > 0.5 ? "green" : "ink"
      }
    ];
  },
  getHandles: buildLab01Handles,
  onDrag(handleId, ctx: PointerCtx, sim) {
    const map = computeDomainMap(ctx.safe);
    const dom = pxToDom(map, ctx.x, ctx.y);
    if (handleId === "source") {
      sim.srcX = dom.x;
      sim.srcY = dom.y;
    } else if (handleId === "vortex") {
      sim.vorX = dom.x;
      sim.vorY = dom.y;
    } else if (handleId === "probe") {
      sim.probeX = dom.x;
      sim.probeY = dom.y;
    }
    ensureField(sim, ctx.params);
  },
  draw(ctx, safe, state) {
    const field = ensureField(state.sim, state.params);
    const rawMode = String(state.params.geomMode ?? "mac");
    const geomMode = rawMode === "eulerian" ? "mac" : rawMode;
    const probeR = Number(state.params.probeR ?? 0.14);
    const innerMap = computeDomainMap(safe);

    // Unbounded viewport cell span so the vector field fills edge-to-edge even when zoomed out to 0.55x
    const padX = Math.ceil((safe.fullW * 1.25) / (CELL_H * innerMap.scale));
    const padY = Math.ceil((safe.fullH * 1.15) / (CELL_H * innerMap.scale));
    const iMin = -padX;
    const iMax = GRID_NX + padX;
    const jMin = -padY;
    const jMax = GRID_NY + padY;

    // 1. Cell background heatmap: checkerboard pressure in collocated mode, divergence when revealed
    const cellW = CELL_H * innerMap.scale;
    const divScale = Math.max(2.5, field.divNormBefore * 1.4);
    let maxColP = 1e-4;
    if (geomMode === "collocated") {
      for (let k = 0; k < field.collocatedPressure.length; k++) {
        maxColP = Math.max(maxColP, Math.abs(field.collocatedPressure[k]));
      }
    }
    if (geomMode === "collocated" || hasLayer(state, "divergence")) {
      for (let j = 0; j < GRID_NY; j++) {
        for (let i = 0; i < GRID_NX; i++) {
          const idx = j * GRID_NX + i;
          const tl = domToPx(innerMap, i * CELL_H, (j + 1) * CELL_H);
          if (geomMode === "collocated") {
            const pNorm = clamp(field.collocatedPressure[idx] / maxColP, -1, 1);
            ctx.fillStyle = divergingColor(pNorm, 0.56);
          } else {
            const divVal = field.divProj[idx];
            const norm = clamp(divVal / divScale, -1, 1);
            ctx.fillStyle = divergingColor(norm, 0.26);
          }
          ctx.fillRect(tl.x, tl.y, cellW + 0.6, cellW + 0.6);
        }
      }
    }

    // 2. Representation-specific field rendering (unbounded: no clip box or border!)
    if (geomMode === "unstructured") {
      ctx.strokeStyle = "rgba(51, 65, 85, 0.20)";
      ctx.lineWidth = 0.9;
      ctx.beginPath();
      for (let j = 0; j < GRID_NY - 1; j++) {
        for (let i = 0; i < GRID_NX - 1; i++) {
          const jx0 = (i + 0.5 + ((j & 1) === 0 ? 0.18 : -0.18)) * CELL_H;
          const jy0 = (j + 0.5) * CELL_H;
          const jx1 = (i + 1.5 + ((j & 1) === 0 ? 0.18 : -0.18)) * CELL_H;
          const jy1 = (j + 0.5) * CELL_H;
          const jx2 = (i + 0.5 + (((j + 1) & 1) === 0 ? 0.18 : -0.18)) * CELL_H;
          const jy2 = (j + 1.5) * CELL_H;
          const p0 = domToPx(innerMap, jx0, jy0);
          const p1 = domToPx(innerMap, jx1, jy1);
          const p2 = domToPx(innerMap, jx2, jy2);
          ctx.moveTo(p0.x, p0.y);
          ctx.lineTo(p1.x, p1.y);
          ctx.lineTo(p2.x, p2.y);
          ctx.lineTo(p0.x, p0.y);
        }
      }
      ctx.stroke();

      ctx.save();
      ctx.beginPath();
      SAMPLE_POLYGON.forEach((pt, idx) => {
        const p = domToPx(innerMap, pt.x, pt.y);
        if (idx === 0) ctx.moveTo(p.x, p.y);
        else ctx.lineTo(p.x, p.y);
      });
      ctx.closePath();
      const wVal = windingAroundPolygon(state.sim.probeX, state.sim.probeY, SAMPLE_POLYGON);
      const inside = Math.abs(wVal) > 0.5;
      ctx.fillStyle = inside ? "rgba(27, 175, 122, 0.14)" : "rgba(42, 120, 214, 0.08)";
      ctx.fill();
      ctx.strokeStyle = inside ? PALETTE.green : PALETTE.blue;
      ctx.lineWidth = 1.8;
      ctx.stroke();
      ctx.restore();
    }

    if (geomMode === "mac" || geomMode === "unstructured") {
      // Unbounded vector field arrows across the entire window
      const step = geomMode === "unstructured" ? 2 : 1;
      for (let j = jMin; j <= jMax; j += step) {
        for (let i = iMin; i <= iMax; i += step) {
          const cx = (i + 0.5) * CELL_H;
          const cy = (j + 0.5) * CELL_H;
          const vel = sampleExtendedField(state.sim, state.params, field, cx, cy);
          const mag = Math.hypot(vel.x, vel.y);
          if (mag < 0.015) continue;
          const p0 = domToPx(innerMap, cx, cy);
          const insideSolver = i >= 0 && i < GRID_NX && j >= 0 && j < GRID_NY;
          const arrowLen = Math.min(
            cellW * (step === 2 ? 1.4 : 0.84),
            mag * innerMap.scale * 0.12
          );
          const ux = (vel.x / mag) * arrowLen;
          const uy = (-vel.y / mag) * arrowLen;
          const tMag = clamp(mag / 1.35, 0, 1);
          drawArrow(
            ctx,
            p0.x - ux * 0.35,
            p0.y - uy * 0.35,
            p0.x + ux * 0.65,
            p0.y + uy * 0.65,
            {
              color: viridis(0.15 + tMag * 0.65, insideSolver ? 0.88 : 0.44),
              lineWidth: step === 2 ? 1.5 : 1.15,
              headLen: step === 2 ? 5.5 : 4.2
            }
          );
        }
      }

      // Subtle staggered corner vorticity pips when vorticity layer is visible
      if (geomMode === "mac" && hasLayer(state, "vorticity")) {
        for (let j = 2; j < GRID_NY - 1; j += 2) {
          for (let i = 2; i < GRID_NX - 1; i += 2) {
            const w = field.vorticityCorner[j * (GRID_NX + 1) + i];
            if (Math.abs(w) < 0.8) continue;
            const cPx = domToPx(innerMap, i * CELL_H, j * CELL_H);
            ctx.beginPath();
            ctx.arc(cPx.x, cPx.y, clamp(Math.abs(w) * 0.35, 1.4, 3.6), 0, Math.PI * 2);
            ctx.fillStyle = w >= 0 ? "rgba(98, 80, 214, 0.48)" : "rgba(27, 175, 122, 0.48)";
            ctx.fill();
          }
        }
      }

      // Lush animated dye trails when playing in MAC mode
      if (geomMode === "mac" && state.playing) {
        for (const pt of state.sim.particles) {
          if (pt.trail.length > 1) {
            ctx.beginPath();
            pt.trail.forEach((tr, k) => {
              const tp = domToPx(innerMap, tr.x, tr.y);
              if (k === 0) ctx.moveTo(tp.x, tp.y);
              else ctx.lineTo(tp.x, tp.y);
            });
            ctx.strokeStyle = "rgba(42, 120, 214, 0.22)";
            ctx.lineWidth = 1.4;
            ctx.stroke();
          }
          const head = domToPx(innerMap, pt.x, pt.y);
          ctx.fillStyle = "rgba(42, 120, 214, 0.56)";
          ctx.beginPath();
          ctx.arc(head.x, head.y, 2.2, 0, Math.PI * 2);
          ctx.fill();
        }
      }
    } else if (geomMode === "collocated") {
      ctx.strokeStyle = "rgba(15, 23, 42, 0.12)";
      ctx.lineWidth = 0.8;
      ctx.beginPath();
      for (let i = 0; i <= GRID_NX; i++) {
        const a = domToPx(innerMap, i * CELL_H, 0);
        const b = domToPx(innerMap, i * CELL_H, DOMAIN_H);
        ctx.moveTo(a.x, a.y);
        ctx.lineTo(b.x, b.y);
      }
      for (let j = 0; j <= GRID_NY; j++) {
        const a = domToPx(innerMap, 0, j * CELL_H);
        const b = domToPx(innerMap, DOMAIN_W, j * CELL_H);
        ctx.moveTo(a.x, a.y);
        ctx.lineTo(b.x, b.y);
      }
      ctx.stroke();

      for (let j = 1; j < GRID_NY - 1; j += 2) {
        for (let i = 1; i < GRID_NX - 1; i += 2) {
          const idx = j * GRID_NX + i;
          const u = field.uCenter[idx];
          const v = field.vCenter[idx];
          const mag = Math.hypot(u, v);
          if (mag < 0.02) continue;
          const p0 = domToPx(innerMap, (i + 0.5) * CELL_H, (j + 0.5) * CELL_H);
          const arrowLen = Math.min(cellW * 1.3, mag * innerMap.scale * 0.11);
          const ux = (u / mag) * arrowLen;
          const uy = (-v / mag) * arrowLen;
          drawArrow(ctx, p0.x - ux * 0.35, p0.y - uy * 0.35, p0.x + ux * 0.65, p0.y + uy * 0.65, {
            color: "rgba(15, 23, 42, 0.72)",
            lineWidth: 1.3,
            headLen: 4.5
          });
        }
      }
    } else if (geomMode === "lagrangian") {
      for (const pt of state.sim.particles) {
        if (pt.trail.length < 2) continue;
        ctx.beginPath();
        pt.trail.forEach((tr, k) => {
          const px = domToPx(innerMap, tr.x, tr.y);
          if (k === 0) ctx.moveTo(px.x, px.y);
          else ctx.lineTo(px.x, px.y);
        });
        const vel = sampleExtendedField(state.sim, state.params, field, pt.x, pt.y);
        const speedT = clamp(Math.hypot(vel.x, vel.y) / 1.2, 0, 1);
        ctx.strokeStyle = viridis(0.15 + speedT * 0.72, 0.78);
        ctx.lineWidth = 1.8;
        ctx.stroke();

        const head = domToPx(innerMap, pt.x, pt.y);
        ctx.fillStyle = PALETTE.ink;
        ctx.beginPath();
        ctx.arc(head.x, head.y, 1.8, 0, Math.PI * 2);
        ctx.fill();
      }
    }

    // 2.5 Visual markers for visible singularities even when their drag handle isn't focused
    if (hasLayer(state, "source") && !isHandleFocused(state, "source")) {
      const sPx = domToPx(innerMap, state.sim.srcX, state.sim.srcY);
      ctx.save();
      ctx.beginPath();
      ctx.arc(sPx.x, sPx.y, 16, 0, Math.PI * 2);
      ctx.fillStyle = "rgba(235, 104, 52, 0.16)";
      ctx.fill();
      ctx.strokeStyle = PALETTE.orange;
      ctx.lineWidth = 2.2;
      ctx.stroke();
      ctx.beginPath();
      ctx.arc(sPx.x, sPx.y, 5, 0, Math.PI * 2);
      ctx.fillStyle = PALETTE.orange;
      ctx.fill();
      ctx.restore();
    }
    if (hasLayer(state, "vortex") && !isHandleFocused(state, "vortex")) {
      const vPx = domToPx(innerMap, state.sim.vorX, state.sim.vorY);
      ctx.save();
      ctx.beginPath();
      ctx.arc(vPx.x, vPx.y, 16, 0, Math.PI * 2);
      ctx.fillStyle = "rgba(98, 80, 214, 0.16)";
      ctx.fill();
      ctx.strokeStyle = PALETTE.purple;
      ctx.lineWidth = 2.2;
      ctx.stroke();
      ctx.beginPath();
      ctx.arc(vPx.x, vPx.y, 5, 0, Math.PI * 2);
      ctx.fillStyle = PALETTE.purple;
      ctx.fill();
      ctx.restore();
    }

    // 3. Measuring Loop Probe circle & normal flux arrows (orange = out, blue = in)
    const probePx = domToPx(innerMap, state.sim.probeX, state.sim.probeY);
    const probeRPx = probeR * innerMap.scale;
    if (hasLayer(state, "probe")) {
      ctx.save();
      ctx.beginPath();
      ctx.arc(probePx.x, probePx.y, probeRPx, 0, Math.PI * 2);
      ctx.fillStyle = "rgba(42, 120, 214, 0.08)";
      ctx.fill();
      ctx.strokeStyle = PALETTE.blue;
      ctx.lineWidth = 2.4;
      ctx.setLineDash([7, 5]);
      ctx.stroke();
      ctx.restore();

      for (let k = 0; k < 12; k++) {
        const th = (2 * Math.PI * k) / 12;
        const nxDir = Math.cos(th);
        const nyDir = Math.sin(th);
        const sampleDomX = state.sim.probeX + probeR * nxDir;
        const sampleDomY = state.sim.probeY + probeR * nyDir;
        const vel = sampleCellField(
          field.uCenter,
          field.vCenter,
          field.nx,
          field.ny,
          field.h,
          sampleDomX,
          sampleDomY
        );
        const vn = vel.x * nxDir + vel.y * nyDir;
        const basePx = domToPx(innerMap, sampleDomX, sampleDomY);
        const nPxLen = clamp(vn * 24, -22, 22);
        if (Math.abs(nPxLen) > 1.8) {
          drawArrow(
            ctx,
            basePx.x,
            basePx.y,
            basePx.x + nxDir * nPxLen,
            basePx.y - nyDir * nPxLen,
            {
              color: vn >= 0 ? PALETTE.orange : PALETTE.blue,
              lineWidth: 2.0,
              headLen: 5.5
            }
          );
        }
      }
    }

    const pillBounds = { x: safe.x, y: safe.y, w: safe.w, h: safe.h };
    const topBannerClearY =
      geomMode === "collocated" || (geomMode === "mac" && hasLayer(state, "pythagorean"))
        ? safe.y + 34
        : safe.y + 14;

    if (hasLayer(state, "source") && !isHandleFocused(state, "source")) {
      const sPx = domToPx(innerMap, state.sim.srcX, state.sim.srcY);
      const sPillY = sPx.y - 26 < topBannerClearY ? sPx.y + 26 : sPx.y - 26;
      drawPillLabel(ctx, "Fluid Source", sPx.x, sPillY, {
        color: PALETTE.orange,
        border: `${PALETTE.orange}66`,
        bounds: pillBounds
      });
    }
    if (hasLayer(state, "vortex") && !isHandleFocused(state, "vortex")) {
      const vPx = domToPx(innerMap, state.sim.vorX, state.sim.vorY);
      const vPillY = vPx.y - 26 < topBannerClearY ? vPx.y + 26 : vPx.y - 26;
      drawPillLabel(ctx, "Swirling Vortex", vPx.x, vPillY, {
        color: PALETTE.purple,
        border: `${PALETTE.purple}66`,
        bounds: pillBounds
      });
    }

    if (geomMode === "collocated") {
      drawPillLabel(
        ctx,
        safe.w < 440
          ? `Collocated ±p=${field.collocatedCheckerboardGradNorm.toFixed(1)} vs MAC ${field.macCheckerboardGradNorm.toFixed(1)}`
          : `Collocated ∇₂ₕp_chk = ${field.collocatedCheckerboardGradNorm.toFixed(1)} (decoupled ±p!) vs MAC ${field.macCheckerboardGradNorm.toFixed(1)}`,
        safe.cx,
        safe.y + 18,
        {
          color: PALETTE.red,
          border: `${PALETTE.red}66`,
          maxWidth: Math.max(120, safe.w - 16),
          bounds: pillBounds
        }
      );
    } else if (geomMode === "mac" && hasLayer(state, "pythagorean")) {
      drawPillLabel(
        ctx,
        safe.w < 440
          ? `||u*||²=${field.energyStar.toFixed(2)} = ${field.energySol.toFixed(2)} + ${field.energyGradP.toFixed(2)}`
          : `||u*||²=${field.energyStar.toFixed(3)} = ||u_sol||²(${field.energySol.toFixed(3)}) + ||∇p||²(${field.energyGradP.toFixed(3)})`,
        safe.cx,
        safe.y + 18,
        {
          color: PALETTE.green,
          border: `${PALETTE.green}66`,
          maxWidth: Math.max(120, safe.w - 16),
          bounds: pillBounds
        }
      );
    } else if (geomMode === "unstructured") {
      const polyCenter = domToPx(innerMap, 0.74, 0.57);
      const wProbe = windingAroundPolygon(state.sim.probeX, state.sim.probeY, SAMPLE_POLYGON);
      drawPillLabel(
        ctx,
        `W(probe) = ${wProbe.toFixed(2)} (${Math.abs(wProbe) > 0.5 ? "INSIDE" : "OUTSIDE"})`,
        polyCenter.x,
        clamp(polyCenter.y, safe.y + 16, safe.y + safe.h - 16),
        {
          color: Math.abs(wProbe) > 0.5 ? PALETTE.green : PALETTE.sub,
          border: Math.abs(wProbe) > 0.5 ? PALETTE.green : PALETTE.line,
          bounds: pillBounds
        }
      );
    }

    if (hasLayer(state, "probe")) {
      const fluxPillY =
        probePx.y + probeRPx + 20 > safe.y + safe.h - 14
          ? probePx.y - probeRPx - 16
          : probePx.y + probeRPx + 20;
      drawPillLabel(
        ctx,
        `Out − In = ${field.loopFlux >= 0 ? "+" : ""}${field.loopFlux.toFixed(3)}`,
        probePx.x,
        fluxPillY,
        {
          color: Math.abs(field.loopFlux) < 0.04 ? PALETTE.green : PALETTE.blue,
          border: Math.abs(field.loopFlux) < 0.04 ? PALETTE.green : PALETTE.blue,
          bounds: pillBounds
        }
      );
    }

    const handleBounds = {
      x: safe.x,
      y: topBannerClearY - 6,
      w: safe.w,
      h: Math.max(40, safe.y + safe.h - (topBannerClearY - 6))
    };
    const handles = buildLab01Handles(safe, state);
    for (const h of handles) {
      const accent =
        h.id === "source"
          ? PALETTE.orange
          : h.id === "vortex"
          ? PALETTE.purple
          : PALETTE.blue;
      drawDragHandle(ctx, h, {
        accent,
        hovered: state.hoveredHandle === h.id,
        active: state.activeHandle === h.id,
        bounds: handleBounds
      });
    }
  },
  Inspector: Lab01Inspector
};
