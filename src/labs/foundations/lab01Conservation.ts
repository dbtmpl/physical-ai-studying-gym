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
      body: "Try squeezing a sealed plastic bottle filled to the brim with water. Unlike air inside a bicycle pump, water refuses to compress under everyday pushes. On screen right now is a top-down 2D slice of flowing water where every arrow shows local **velocity** $\\mathbf{u}$ (speed and direction at that spot) and drifting blue dye dots trace the current.\n\nBecause water keeps a constant density, any fluid entering a small region must immediately push an equal amount out. Physicists measure local expansion using **divergence**, written $\\nabla\\cdot\\mathbf{u}$, which counts net outward flow per unit area. In bulk real water or slow air moving below `Mach 0.3` (less than `30%` of the speed of sound), internal pressure pushes back instantaneously so **mass and volume leaks never happen in nature** and $\\nabla\\cdot\\mathbf{u} = 0$ everywhere. Next, we uncover why computer fluid simulators accidentally break that law and how pressure fixes it.",
      callout: "Real incompressible fluids never invent or lose volume: internal pressure pushes back instantaneously to keep divergence at zero.",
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
      body: "Slide 1 showed that real water never creates or destroys volume on its own. Surprisingly, **mass and volume leaks happen all the time inside computer simulations** unless we actively stop them. At every short time step $\\Delta t$, a standard fluid solver first predicts a tentative velocity field $\\mathbf{u}^*$ using inertia, gravity, and viscosity before knowing the new pressure.\n\nWithout that pressure push, the raw prediction $\\mathbf{u}^*$ develops **artificial numerical volume leaks**. On screen, the glowing orange **Fluid Source** represents a region of positive divergence ($\\nabla\\cdot\\mathbf{u}^* > 0$), acting like a phantom faucet inventing fake water inside the grid (a negative value acts like a phantom drain). Left uncorrected, simulated weather models, blood-flow solvers, and wind tunnels gain phantom mass and explode. Next, we build a simple geometric detector that catches these hidden simulation leaks anywhere in the domain.",
      callout: "The orange Fluid Source is a simulation-only artifact from an unprojected step $\\mathbf{u}^*$, never real water appearing out of nowhere.",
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
      body: "Slide 2 showed how an unprojected solver step $\\mathbf{u}^*$ can invent phantom fluid volume. To locate those leaks without guessing, physicists draw an imaginary closed hoop around any region and count every drop crossing the rim. On screen, that detector is the blue dashed **Measuring Loop**, ringed with small arrows pointing straight across its border.\n\nOrange arrows pointing outward add to the tally while blue arrows pointing inward subtract from it, producing **net outward flux** (labeled `Out − In` below the hoop). Why is this boundary check so useful? In real open water, every drop entering one side of the loop exits the other side, so `Out − In` cancels cleanly to zero no matter how fast the river flows. Inside an unprojected simulation, however, any nonzero flux reading pinpoints an artificial leak trapped inside the loop. Next, we test whether a fast real whirlpool fools this detector.",
      callout: "Zero net flux (`Out − In = 0`) matches real incompressible flow; nonzero flux catches artificial volume creation or loss inside $\\mathbf{u}^*$.",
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
      body: "Slide 3 showed how a closed loop flags the simulator's unphysical orange Fluid Source with positive outward flux. Now look to the right at the purple **Swirling Vortex**, surrounded by tiny colored corner dots that mark local spin, called **vorticity** (purple spins counter-clockwise, green spins clockwise). Unlike the phantom orange source, a vortex is a **real physical flow feature**, like a river eddy or an airplane wingtip swirl.\n\nWhy does a fast whirlpool not trigger a volume leak? Because its fluid races in tight circles *along* the rim of the hoop rather than bursting straight across it. Adding up velocity along the rim gives **circulation** $\\Gamma$, which measures total swirling strength and stays large even while `Out − In` stays zero. That contrast defines the central challenge of fluid simulation: our pressure fix must erase artificial leaks while leaving real swirling eddies completely alive. Next, you will take control of the Measuring Loop to test both laws yourself.",
      callout: "Orange source = simulation-only volume leak (positive `Out − In`). Purple vortex = real physical swirl (large circulation $|\\Gamma|$, zero `Out − In`).",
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
      body: "Now put Slide 3's conservation detector to work on an unprojected simulation velocity field $\\mathbf{u}^*$, before any pressure correction runs. **Gauss's Divergence Theorem** states that net flow crossing a closed boundary (`Out − In`) equals the total fluid volume being invented or destroyed inside that boundary.\n\nRight now, the blue **Measuring Loop** sits in calm pass-through current, where inward blue arrows and outward orange arrows roughly cancel. Test the theorem directly: move the loop to capture the simulator's artificial leak so net outward flux climbs strongly positive. Notice how changing source strength or loop radius changes the reading once the leak sits inside, preparing us for Step 2's comparison against real swirling eddies.",
      tryPrompt: "Move the blue Measuring Loop into the region where the unprojected solver invents fluid volume so net outward boundary flux climbs strongly positive.",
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
        prompt: "Trap the unprojected solver's artificial volume leak inside the Measuring Loop so net outward flux rises strongly above zero.",
        hint: "Look for the glowing orange Fluid Source where velocity arrows radiate outward in every direction, and drag the blue dashed hoop directly over it.",
        check: (sim, params) => ensureField(sim, params).loopFlux > 0.35,
        progressText: (sim, params) =>
          `Out − In: ${ensureField(sim, params).loopFlux >= 0 ? "+" : ""}${ensureField(sim, params).loopFlux.toFixed(3)}`,
        insight:
          "Only unprojected numerical sources or sinks (or external pipes entering a 2D slice) create net boundary flux; pure pass-through flow cancels cleanly."
      },
      whyExplanation:
        "You just verified Gauss's Divergence Theorem directly on an unprojected velocity field $\\mathbf{u}^*$. In open pass-through current, every drop entering the left arc of the hoop exits the right arc, keeping net boundary flux near zero. Centering the loop on the orange Fluid Source enclosed a region with positive divergence ($\\nabla\\cdot\\mathbf{u}^* > 0$), flipping every rim arrow outward and producing a strong positive reading; in real bulk water, instantaneous pressure prevents this leak everywhere.",
      takeaway:
        "Net boundary flux measures the exact total volume created or destroyed inside a closed loop, ignoring pass-through current.",
      formalization: {
        label: "Formalize the Divergence Theorem",
        formula:
          "\\oint_{\\partial\\Omega} \\mathbf{u}\\cdot\\mathbf{n}\\,ds = \\iint_\\Omega (\\nabla\\cdot\\mathbf{u})\\,dA",
        note: "Mass conservation in an incompressible fluid requires $\\nabla\\cdot\\mathbf{u} = 0$, so every closed boundary encloses zero net flux.",
        citations: ["anderson2010"]
      }
    },
    {
      id: "vortex-circulation",
      title: "Step 2 · Why Whirling Vortices Conserve Volume",
      body: "In Step 1, enclosing the simulator's artificial orange leak drove net outward flux sharply positive. Now test whether fast spinning water also registers as a volume leak by comparing the orange source on the left against the purple **Swirling Vortex** on the right, surrounded by corner vorticity dots.\n\nA real river whirlpool or hurricane spins rapidly, yet it does not invent or destroy water. **Circulation** $\\Gamma$ sums the fluid velocity running *tangent* to the loop rim, whereas flux (`Out − In`) sums only the velocity punching *straight across* the rim. Reposition the Measuring Loop to isolate the real swirling eddy so circulation grows strong while net outward flux stays near zero, confirming what Step 4's pressure projection must preserve.",
      tryPrompt: "Reposition the blue Measuring Loop to enclose pure swirling motion so tangential circulation is strong while net outward flux stays near zero.",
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
          "Isolate a divergence-free swirling eddy inside the Measuring Loop so circulation is large while net outward volume leak remains near zero.",
        hint: "Move the dashed blue hoop away from the outward-pushing orange leak and center it over the purple Swirling Vortex whose arrows run tangent to the circle.",
        check: (sim, params) => {
          const f = ensureField(sim, params);
          return Math.abs(f.loopFlux) < 0.08 && Math.abs(f.loopCirculation) > 0.3;
        },
        progressText: (sim, params) => {
          const f = ensureField(sim, params);
          return `|Out − In|=${Math.abs(f.loopFlux).toFixed(3)} · |Γ|=${Math.abs(f.loopCirculation).toFixed(3)}`;
        },
        insight:
          "A pure vortex is already divergence-free (zero net flux), carrying its motion in tangential circulation rather than radial expansion."
      },
      whyExplanation:
        "You separated normal boundary flux from tangential circulation around a real physical eddy. Because arrows around the purple vortex sweep parallel to the circular rim instead of crossing outward through it, the normal component vanishes and `Out − In` stays near zero while tangential circulation $|\\Gamma|$ grows large. By Stokes' theorem, circulation equals the total enclosed vorticity, proving that pressure projection must strip out divergent leaks without damping real swirl.",
      takeaway:
        "Pure vortices conserve volume with zero net flux, so incompressible solvers must remove sources while preserving swirling circulation.",
      formalization: {
        label: "Formalize Circulation & Curl",
        formula:
          "\\Gamma = \\oint_{\\partial\\Omega} \\mathbf{u}\\cdot\\mathbf{t}\\,ds = \\iint_\\Omega (\\nabla\\times\\mathbf{u})_z\\,dA",
        note: "Stokes' theorem links tangential loop circulation to enclosed vorticity $\\omega_z = \\partial_x v - \\partial_y u$.",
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
          body: "In Steps 1 and 2, we worked on a smooth sheet and separated an artificial simulation leak from a real whirlpool. To compute pressure $p$ on a computer, we must slice space into a grid of square cells of width $h$. The most natural layout is a **collocated grid**, which stores pressure $p$ and both velocity components $(u, v)$ together at the center of every cell.\n\nWhy does that tidy layout hide a nasty **numerical discretization artifact**? To estimate pressure slope at cell $i$, a symmetric central difference reads left and right neighbors, $(p_{i+1} - p_{i-1}) / (2h)$, skipping cell $i$ itself. If pressure alternates in a red-blue checkerboard (`+1, -1, +1`), cells $i+1$ and $i-1$ always have the same sign, so the computed slope drops to zero! Watch the red top banner: the collocated checkerboard gradient norm collapses, letting fake red-blue pressure stripes sit completely invisible to the velocity arrows. Next, we see how shifting velocities onto cell walls closes this blind spot.",
          callout: "Collocated central differences skip cell $i$, leaving alternating $\\pm p$ checkerboard stripes completely invisible to the fluid velocity.",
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
          body: "Bridge 1 revealed how storing pressure and velocity at the same cell center blinds the solver to alternating red-blue checkerboard stripes. How do fluid solvers fix that blind spot? A **Marker-and-Cell (MAC) staggered grid** keeps pressure $p$ at cell centers, but shifts horizontal velocity $u$ onto **vertical cell walls** and vertical velocity $v$ onto **horizontal cell walls**.\n\nBecause each wall sits directly between two touching cells, the pressure slope uses immediate neighbors $(p_{i+1} - p_i) / h$, so alternating `+1, -1` stripes create huge push forces and vanish immediately. Even better, MAC preserves a key vector identity: taking the discrete curl of a discrete pressure gradient (`max|∇×∇p|` in the HUD) equals machine zero (`~1e-14`), guaranteeing that pressure pushes never invent fake whirlpools. The engineering tradeoff is real: MAC avoids checkerboards automatically at the cost of tracking separate face arrays, whereas collocated grids stay popular on curved unstructured car meshes once stabilized with **Rhie-Chow** face interpolation.",
          callout: "Staggered MAC couples touching cells directly so checkerboards cannot hide and discrete $\\nabla\\times\\nabla p = 0$ holds to machine precision.",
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
      body: "On screen right now is a **collocated** pressure grid filled with alternating red and blue squares. Remember that this checkerboard pattern is purely a **computer grid artifact**, never a real physical pressure wave in water. Because the wide collocated slope skips cell $i$, adjacent positive and negative squares cancel out and the fluid feels zero restoring push.\n\nUse the **Discretization** control below to change from the cell-centered layout to the staggered face-velocity layout so touching pressure cells couple directly across shared walls. Watch the red-blue checkerboard disappear while `max|∇×∇p|` stays at machine zero, giving us the clean discrete foundation needed for Step 4's full pressure projection.",
      tryPrompt: "Switch Discretization to the staggered face-velocity grid layout so adjacent pressure cells couple directly and eliminate the checkerboard defect.",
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
        prompt: "Eliminate the numerical red-blue pressure checkerboard by switching to the staggered cell-wall discretization.",
        hint: "In the Discretization control bar, choose the Marker-and-Cell (MAC) staggered option where velocity lives on cell faces instead of cell centers.",
        check: (_sim, params) => String(params.geomMode ?? "collocated") === "mac",
        progressText: (_sim, params) =>
          `Layout: ${String(params.geomMode ?? "collocated") === "mac" ? "MAC Staggered (coupled)" : "Collocated (decoupled ±p)"}`,
        insight:
          "Staggered face differences couple immediate neighbor cells so alternating checkerboards can no longer hide in the discrete gradient nullspace."
      },
      whyExplanation:
        "You just resolved the classic collocated checkerboard decoupling problem. On a cell-centered collocated grid, the wide difference $(p_{i+1} - p_{i-1}) / (2h)$ skips cell $i$, allowing alternating $+1, -1, +1$ pressure modes to produce zero force unless extra **Rhie-Chow** face stabilization is added. Shifting velocity components onto staggered MAC cell faces computes $(p_{i+1} - p_i) / h$ across touching neighbors, wiping out checkerboards automatically and keeping discrete $\\nabla_h\\times\\nabla_h p$ at machine zero so pressure never fabricates fake spin.",
      microCheck: {
        question:
          "A fluid engineer tests a brand-new cell-centered (collocated) incompressible solver and spots wild alternating `+10, -10, +10` pressure stripes that leave velocity arrows completely unaffected. What is causing this failure?",
        options: [
          "The centered difference $(p_{i+1} - p_{i-1}) / (2h)$ samples two cells of identical sign and yields zero pressure gradient on alternating $(-1)^{i+j}$ modes.",
          "Real incompressible water naturally breaks into microscopic high- and low-pressure squares whenever crossflow is present.",
          "Staggered MAC grids store pressure on cell corners, which amplifies vorticity when solving the Poisson equation.",
          "The Measuring Loop radius was too small to enclose the fluid source during the forward advection tick."
        ],
        correctIndex: 0,
        hint: "Plug alternating values `+1, -1, +1` for cells `i-1, i, i+1` into the wide central-difference formula $(p_{i+1} - p_{i-1}) / (2h)$.",
        explanation:
          "In a collocated central-difference stencil, cells $i+1$ and $i-1$ always share the same sign on a checkerboard pattern $(-1)^{i+j}$, so their difference vanishes identically. That places checkerboards inside the discrete gradient nullspace, a purely numerical artifact cured by MAC staggering or Rhie-Chow interpolation."
      },
      takeaway:
        "Staggered MAC face differences couple adjacent pressure cells directly, eliminating checkerboards and keeping discrete curl of a pressure gradient equal to zero.",
      formalization: {
        label: "Formalize MAC Staggered Operators",
        formula:
          "(\\nabla_h p)_{i+1/2,j} = \\frac{p_{i+1,j} - p_{i,j}}{h}, \\qquad \\nabla_h \\times \\nabla_h p \\equiv 0",
        note: "On a staggered MAC grid, face gradients couple adjacent cells and corner curl of a gradient vanishes to machine precision ($\\sim 10^{-14}$).",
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
          body: "Step 3 gave us a checkerboard-free staggered MAC grid. Now we finally solve the puzzle from Slide 2: how do we compute the exact pressure $p$ that erases artificial volume leaks from the tentative velocity $\\mathbf{u}^*$? We subtract a pressure-gradient push, writing $\\mathbf{u} = \\mathbf{u}^* - \\nabla p$, and demand that the corrected velocity satisfy zero divergence ($\\nabla\\cdot\\mathbf{u} = 0$).\n\nApplying divergence to both sides gives the **Pressure-Poisson equation**, $\\nabla^2 p = \\nabla\\cdot\\mathbf{u}^*$, where $\\nabla^2 p$ measures how sharply pressure curves compared to its neighbors. Everywhere $\\mathbf{u}^*$ invents fake water, pressure rises into a smooth hill whose outward downhill slope pushes flow back in sync. Even more remarkably, the **Helmholtz-Hodge theorem** guarantees that the divergence-free result $\\mathbf{u}_{\\mathrm{sol}}$ and the pure pressure gradient $\\nabla p$ are perpendicular (orthogonal), so kinetic energy obeys an exact right-triangle Pythagorean split $\\|\\mathbf{u}^*\\|^2 = \\|\\mathbf{u}_{\\mathrm{sol}}\\|^2 + \\|\\nabla p\\|^2$, tracked in the green top banner. Next, we preview two extra representations for particles and complex solid shapes.",
          callout: "Solving $\\nabla^2 p = \\nabla\\cdot\\mathbf{u}^*$ and subtracting $\\nabla p$ erases artificial leaks cleanly while leaving orthogonal vortices intact.",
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
          body: "So far, we viewed fluid on fixed grid cells, called an **Eulerian** frame (watching water rush past stationary posts). In real engineering and robotics, simulators switch representations whenever objects move or bend. **Lagrangian** mode instead rides along with drifting fluid parcels, making splashes and long trails effortless to track without grid blur.\n\nWhat happens when fluid must wrap around a jagged CAD wing or car body instead of a flat box? **Dual + Winding** mode uses an irregular triangle mesh plus a geometric detector called the **generalized winding number**, $W(\\text{probe})$. Imagine standing at a test point and tracing your finger all the way around the obstacle's polygon boundary: if you stand inside the solid, your finger sweeps a full `360` degree turn ($|W| \\approx 1$), whereas outside the solid the forward and backward angles cancel ($W \\approx 0$). That gives CFD solvers and neural physics models a rock-solid inside/outside mask even on messy geometry. Now let us combine everything in Step 4.",
          callout: "Try **Dual + Winding** ($|W| \\approx 1$ inside, $0$ outside) and **Lagrangian** modes in Discretization alongside Leray projection.",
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
      body: "Now bring Steps 1 through 3 together on our checkerboard-free staggered MAC grid. Both Step 1's unphysical orange Fluid Source and Step 2's real purple Swirling Vortex are active inside the raw velocity field $\\mathbf{u}^*$. The solver computes the pressure field $p$ from $\\nabla^2 p = \\nabla\\cdot\\mathbf{u}^*$ and applies **Leray projection**, $\\mathbf{u} = \\mathbf{u}^* - \\alpha\\nabla p$, where blending fraction $\\alpha$ controls how much of the pressure correction is applied.\n\nUse the projection control to drive the fluid into the nearly incompressible regime where almost all artificial domain divergence disappears. Watch three things happen together: domain divergence plunges (`Div ↓`), the purple vortex keeps spinning cleanly, and the green top banner confirms the exact Pythagorean energy split $\\|\\mathbf{u}^*\\|^2 = \\|\\mathbf{u}_{\\mathrm{sol}}\\|^2 + \\|\\nabla p\\|^2$. This exact projection step reappears across later fluid solvers and physics-constrained neural models.",
      tryPrompt: "Apply Leray pressure projection until almost all artificial volume divergence vanishes across the domain while the real swirling vortex survives intact.",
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
        prompt: "Eliminate almost all artificial volume divergence across the domain using Leray projection to recover pure divergence-free flow.",
        hint: "Advance Leray Projection toward full strength on the MAC grid and watch the divergence reduction percentage climb past 95% while the vortex keeps spinning.",
        check: (sim, params) =>
          Number(params.projFrac ?? 0) >= 0.95 &&
          ensureField(sim, params).divReductionPct >= 95,
        progressText: (sim, params) =>
          `Projection α=${Math.round(Number(params.projFrac ?? 0) * 100)}% · Div ↓=${ensureField(sim, params).divReductionPct.toFixed(1)}%`,
        insight:
          "At full projection, the corrected velocity field is strictly solenoidal (divergence-free) and satisfies the exact Pythagorean kinetic-energy split."
      },
      whyExplanation:
        "You just executed Chorin's fractional-step Leray projection on a staggered MAC grid. Solving $\\nabla^2 p = \\nabla\\cdot\\mathbf{u}^*$ built the exact pressure hill whose gradient $\\nabla p$ cancels Step 1's divergent source without touching Step 2's curl. By the Helmholtz-Hodge decomposition, the solenoidal component $\\mathbf{u}_{\\mathrm{sol}}$ and irrotational gradient $\\nabla p$ are strictly orthogonal, guaranteeing that kinetic energy splits cleanly as $\\|\\mathbf{u}^*\\|^2 = \\|\\mathbf{u}_{\\mathrm{sol}}\\|^2 + \\|\\nabla p\\|^2$ with zero invented energy.",
      takeaway:
        "Leray projection subtracts the Poisson pressure gradient to strip out artificial volume leaks while preserving orthogonal swirling flow.",
      formalization: {
        label: "Formalize Helmholtz-Hodge & Winding",
        formula:
          "\\mathbf{u}^* = \\mathbf{u}_{\\mathrm{sol}} + \\nabla p, \\qquad \\|\\mathbf{u}^*\\|_2^2 = \\|\\mathbf{u}_{\\mathrm{sol}}\\|_2^2 + \\|\\nabla p\\|_2^2",
        note: "Chorin's projection solves $\\nabla^2 p = \\nabla\\cdot\\mathbf{u}^*$ while generalized winding numbers $W(\\mathbf{x})$ classify unstructured solid boundaries in Dual + Winding mode.",
        citations: ["chorin1968", "jacobson2013", "barill2018"]
      }
    }
  ],
  masteryQuiz: [
    {
      id: "quiz-01-divergence-loop",
      title: "Interpreting Net Boundary Flux",
      question:
        "You place the blue Measuring Loop inside a fast, uniform wind tunnel stream moving left-to-right with zero internal sources or sinks. What value does net outward flux (`Out − In`) report?",
      options: [
        "A large positive number proportional to the crossflow speed $U_\\infty$.",
        "Zero, because every unit of fluid entering the left side exits through the right side.",
        "A negative number, because faster wind automatically compresses water inside the loop.",
        "A value equal to the tangential circulation $\\Gamma$ measured around the loop perimeter."
      ],
      correctIndex: 1,
      hint: "Compare the inward blue normal arrows on the upstream half of the hoop against the outward orange normal arrows on the downstream half.",
      explanation:
        "By Gauss's Divergence Theorem, net outward flux measures total volume creation or destruction strictly inside the loop. Uniform pass-through flow enters and exits at equal rates, so inflow and outflow cancel identically to zero regardless of speed.",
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
        "Why does centering the Measuring Loop over a fast, pure Swirling Vortex register large circulation $|\\Gamma|$ while keeping net outward flux (`Out − In`) near zero?",
      options: [
        "Swirling vortices automatically switch the grid from collocated to staggered MAC layout.",
        "Fluid velocity drops to zero everywhere along the dashed circle around a vortex core.",
        "Fluid arrows sweep tangent to the circular rim instead of bursting outward across the boundary.",
        "Internal viscosity immediately compresses water volume inside every whirlpool core."
      ],
      correctIndex: 2,
      hint: "Compare the direction of the spinning velocity arrows against the outward normal vector $\\mathbf{n}$ of the circular loop.",
      explanation:
        "Boundary flux integrates only the normal velocity component $\\mathbf{u}\\cdot\\mathbf{n}$ crossing the rim, whereas circulation integrates the tangential component $\\mathbf{u}\\cdot\\mathbf{t}$ along the rim. A pure eddy spins parallel to the circle, so divergence is zero and Leray projection preserves it.",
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
        "An aerospace CFD team is choosing between a **Collocated** layout and a **Staggered MAC** layout for an incompressible flow solver. Which statement describes their real engineering tradeoff?",
      options: [
        "Collocated grids prevent pressure checkerboards automatically, while MAC grids require Rhie-Chow stabilization.",
        "MAC grids store pressure and all velocity components at one shared point, making unstructured car meshes trivial.",
        "Collocated grids cannot simulate uniform crossflow $U_\\infty$ without violating Gauss's theorem.",
        "MAC grids prevent checkerboards and preserve $\\nabla_h\\times\\nabla_h p = 0$ naturally, while collocated grids simplify data structures on curved unstructured meshes when paired with stabilization."
      ],
      correctIndex: 3,
      hint: "Think about both accuracy (how neighboring pressures couple) and software geometry (how easy each layout is on complex curved meshes).",
      explanation:
        "Staggered MAC grids place normal velocities on cell faces so touching cells couple directly and discrete curl of a gradient vanishes. Collocated grids keep all fields at cell centers, which simplifies irregular unstructured meshes at the cost of needing Rhie-Chow face stabilization to suppress checkerboards.",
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
        "After a full Leray projection splits an unprojected velocity field into $\\mathbf{u}^* = \\mathbf{u}_{\\mathrm{sol}} + \\nabla p$, what happens to the total kinetic energy $\\|\\mathbf{u}^*\\|_2^2$?",
      options: [
        "It splits cleanly as $\\|\\mathbf{u}^*\\|_2^2 = \\|\\mathbf{u}_{\\mathrm{sol}}\\|_2^2 + \\|\\nabla p\\|_2^2$ because the divergence-free and curl-free fields are orthogonal.",
        "The projected flow energy $\\|\\mathbf{u}_{\\mathrm{sol}}\\|_2^2$ always exceeds $\\|\\mathbf{u}^*\\|_2^2$ because pressure injects fresh kinetic energy.",
        "It obeys $\\|\\mathbf{u}^*\\|_2^2 = \\|\\mathbf{u}_{\\mathrm{sol}}\\|_2^2 - \\|\\nabla p\\|_2^2$ because vortices subtract from sources.",
        "Both $\\|\\mathbf{u}_{\\mathrm{sol}}\\|_2^2$ and $\\|\\nabla p\\|_2^2$ drop to zero whenever a vortex is present."
      ],
      correctIndex: 0,
      hint: "Recall what perpendicular (orthogonal) vectors satisfy in a right triangle, and check the green banner in Step 4.",
      explanation:
        "Integration by parts shows that a divergence-free field $\\mathbf{u}_{\\mathrm{sol}}$ and a pure pressure gradient $\\nabla p$ have zero inner product under compatible boundary conditions. Therefore Leray projection is an orthogonal $L^2$ projection that strictly obeys the Pythagorean identity and never fabricates kinetic energy.",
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
        "In **Dual + Winding** mode, a mesh around an irregular 2D obstacle has tiny gaps and tricky corners. How does the generalized winding number $W(\\mathbf{x})$ decide whether a probe sits inside the solid or out in the fluid?",
      options: [
        "It tests whether local fluid speed $|\\mathbf{u}|$ exceeds the domain's maximum vorticity.",
        "It sums the signed angle swept by every boundary edge around the probe, giving $|W| \\approx 1$ inside and $W \\approx 0$ outside.",
        "It counts how many alternating red-blue checkerboard stripes cross the obstacle boundary.",
        "It integrates outward normal flux around the polygon until divergence exceeds `0.35`."
      ],
      correctIndex: 1,
      hint: "Stand inside a closed room and sweep your gaze around every wall (`360` degrees total); stand outside the building and compare how the angles add up.",
      explanation:
        "The winding number totals the signed angles subtended by every oriented boundary segment around the query point divided by $2\\pi$. Interior points accumulate one full turn ($|W| = 1$), whereas exterior points see opposite sides cancel cleanly ($W = 0$), remaining robust even on imperfect CAD soups.",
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
      id: "dd-intro-1-hook",
      slideId: "intro-1-hook",
      title: "Low-Mach Incompressibility & Continuity Equation",
      category: "theory",
      markdown:
        "Conservation of mass in any continuum obeys the continuity equation $\\partial_t \\rho + \\nabla\\cdot(\\rho\\mathbf{u}) = 0$ [@anderson2010]. Expanding the material derivative shows that fractional density variations scale with the squared Mach number, $\\Delta\\rho / \\rho \\sim \\mathrm{Ma}^2$. Below $\\mathrm{Ma} \\approx 0.3$, density changes stay under roughly `5%`, so $\\rho$ is treated as constant and mass conservation collapses to the kinematic constraint $\\nabla\\cdot\\mathbf{u} = 0$, enforced instantaneously by pressure waves traveling much faster than the bulk flow [@chorin1968].",
      formula:
        "\\frac{D\\rho}{Dt} + \\rho(\\nabla\\cdot\\mathbf{u}) = 0 \\;\\xrightarrow{\\mathrm{Ma}\\ll 0.3}\\; \\nabla\\cdot\\mathbf{u} = 0",
      citations: ["anderson2010", "chorin1968"]
    },
    {
      id: "dd-intro-2-source",
      slideId: "intro-2-source",
      title: "Why Fractional-Step Solvers Create Unprojected Divergence u*",
      category: "systems",
      markdown:
        "In incompressible Navier-Stokes, pressure has no time-derivative evolution equation of its own; it acts as a Lagrange multiplier enforcing $\\nabla\\cdot\\mathbf{u} = 0$ [@chorin1968]. Operator-splitting (fractional-step) integrators avoid solving a giant coupled saddle-point system by first advancing advection and viscosity without the new pressure, producing an intermediate field $\\mathbf{u}^*$ [@ferziger2020]. Because nonlinear advection $\\mathbf{u}\\cdot\\nabla\\mathbf{u}$ does not preserve zero divergence, $\\nabla\\cdot\\mathbf{u}^* \\neq 0$ appears as artificial local sources and sinks that must be removed every tick.",
      formula:
        "\\frac{\\mathbf{u}^* - \\mathbf{u}^n}{\\Delta t} = -(\\mathbf{u}^n\\cdot\\nabla)\\mathbf{u}^n + \\nu\\nabla^2\\mathbf{u}^n \\;\\implies\\; \\nabla\\cdot\\mathbf{u}^* \\neq 0",
      citations: ["chorin1968", "ferziger2020"]
    },
    {
      id: "dd-intro-3-loop",
      slideId: "intro-3-loop",
      title: "Finite-Volume Conservation & Gauss's Divergence Theorem",
      category: "theory",
      markdown:
        "Gauss's Divergence Theorem converts the area integral of divergence inside any control volume $\\Omega$ into the closed boundary integral of normal flux [@anderson2010]. Finite-Volume CFD codes exploit this identity cell by cell: because every interior face is shared by two adjacent cells with opposite outward normals, summing flux balances across the entire mesh telescopes identically so interior fluxes cancel to machine precision [@ferziger2020]. That guarantees global mass conservation even on stretched or curved meshes.",
      formula:
        "\\sum_{c \\in \\mathcal{M}} \\oint_{\\partial c} \\mathbf{u}\\cdot\\mathbf{n}\\,ds = \\oint_{\\partial\\mathcal{M}} \\mathbf{u}\\cdot\\mathbf{n}\\,ds",
      citations: ["anderson2010", "ferziger2020"]
    },
    {
      id: "dd-intro-4-vortex",
      slideId: "intro-4-vortex",
      title: "Point Vortices, Vorticity Transport & Zero Divergence",
      category: "theory",
      markdown:
        "A 2D regularized Lamb-Oseen or point vortex of circulation $\\Gamma$ induces purely azimuthal velocity $u_\\theta(r) = \\Gamma / (2\\pi r)$ (smoothed at its core radius) [@anderson2010]. Its radial velocity is identically zero, so its divergence vanishes everywhere while its curl concentrates vorticity $\\omega_z = \\partial_x v - \\partial_y u$ inside the core. In turbulent flows, vortex stretching and eddy cascades transfer kinetic energy across scales without ever creating net volume [@pope2000].",
      formula:
        "\\mathbf{u}_{\\mathrm{vor}}(\\mathbf{r}) = \\frac{\\Gamma}{2\\pi(r^2 + r_c^2)}\\begin{bmatrix}-y \\\\ x\\end{bmatrix}, \\qquad \\nabla\\cdot\\mathbf{u}_{\\mathrm{vor}} \\equiv 0",
      citations: ["anderson2010", "pope2000"]
    },
    {
      id: "dd-conservation-flux",
      slideId: "conservation-flux",
      title: "Integral vs. Differential Continuity on Discrete Loops",
      category: "theory",
      markdown:
        "Evaluating $\\oint \\mathbf{u}\\cdot\\mathbf{n}\\,ds$ around the circular Measuring Loop samples normal velocity along the perimeter and integrates numerically via midpoint quadrature [@anderson2010]. For a regularized 2D source of strength $\\sigma$, enclosing the core captures almost the entire strength $\\iint (\\nabla\\cdot\\mathbf{u})\\,dA \\approx \\sigma$, whereas shifting the loop outside the core lets the $1/r$ radial flux entering the near arc cancel the flux leaving the far arc to zero [@ferziger2020].",
      formula:
        "\\Phi(\\partial\\Omega) = \\oint_{\\partial\\Omega} \\mathbf{u}\\cdot\\mathbf{n}\\,ds \\approx \\sum_{k=1}^{M} (\\mathbf{u}_k\\cdot\\mathbf{n}_k)\\,\\Delta s_k",
      citations: ["anderson2010", "ferziger2020"]
    },
    {
      id: "dd-vortex-circulation",
      slideId: "vortex-circulation",
      title: "Stokes' Theorem & Kelvin's Circulation Invariance",
      category: "theory",
      markdown:
        "Stokes' theorem equates the tangential line integral $\\Gamma = \\oint \\mathbf{u}\\cdot\\mathbf{t}\\,ds$ to the area integral of vorticity $\\omega_z = (\\nabla\\times\\mathbf{u})_z$ enclosed by the curve [@anderson2010]. Because taking the curl of any gradient vanishes identically ($\\nabla\\times\\nabla p \\equiv 0$), subtracting a pressure gradient during Leray projection changes neither local vorticity nor loop circulation in the interior [@chorin1968]. That exact invariance lets inviscid eddies survive thousands of projection steps.",
      formula:
        "\\nabla\\times(\\mathbf{u}^* - \\nabla p) = \\nabla\\times\\mathbf{u}^* - \\underbrace{\\nabla\\times\\nabla p}_{\\equiv\\,0} = \\boldsymbol{\\omega}^*",
      citations: ["anderson2010", "chorin1968"]
    },
    {
      id: "dd-bridge-3a-collocated",
      slideId: "bridge-3a-collocated",
      title: "Collocated Checkerboard Nullspace & Rhie-Chow Stabilization",
      category: "architecture",
      markdown:
        "On a collocated mesh, applying centered divergence to a centered pressure gradient yields the wide `2h` Laplacian $(p_{i+2} - 2p_i + p_{i-2})/(4h^2)$, which completely decouples even- and odd-indexed cells [@ferziger2020]. As a result, alternating modes $p_{i,j} = (-1)^{i+j}$ lie in the operator's nullspace and persist as sawtooth oscillations. Production unstructured finite-volume codes keep collocated storage for memory simplicity and restore neighbor coupling using **Rhie-Chow interpolation**, adding a fourth-order pressure-dissipation term at cell faces.",
      formula:
        "\\left(\\nabla_{2h}\\cdot\\nabla_{2h} p\\right)_{i} = \\frac{p_{i+2} - 2p_i + p_{i-2}}{4h^2} = 0 \\quad \\text{for } p_i = (-1)^i",
      citations: ["ferziger2020"]
    },
    {
      id: "dd-bridge-3b-mac",
      slideId: "bridge-3b-mac",
      title: "Mimetic Discrete Calculus on the Staggered MAC Grid",
      category: "architecture",
      markdown:
        "Harlow and Welch's Marker-and-Cell (MAC) layout is an early example of **mimetic** (structure-preserving) discretization: pressures live on cell centers (0-forms), normal velocities on faces (1-forms), and vorticity on corners (2-forms) [@chorin1968; @ferziger2020]. With this staggering, the discrete gradient $G$ and negative discrete divergence $-D$ are exact matrix transposes ($D = -G^\\top$), making the Pressure-Poisson matrix $L = -DG = G^\\top G$ symmetric positive semi-definite and enforcing discrete $\\nabla_h\\times\\nabla_h p \\equiv 0$ identically.",
      formula:
        "D = -G^\\top \\implies L_h = D G = -G^\\top G, \\qquad (\\nabla_h\\times\\nabla_h p)_{i+1/2,j+1/2} \\equiv 0",
      citations: ["chorin1968", "ferziger2020"]
    },
    {
      id: "dd-leray-projection",
      slideId: "leray-projection",
      title: "Memory Layouts & Matrix Bandwidth: MAC vs. Collocated Solvers",
      category: "systems",
      markdown:
        "A 2D staggered MAC grid of `H x W` pressure cells stores three distinct tensors: cell pressure `(B, 1, H, W)`, horizontal face velocity `u` of shape `(B, 1, H, W+1)`, and vertical face velocity `v` of shape `(B, 1, H+1, W)` [@chorin1968]. While the extra face indexing complicates unstructured polyhedral meshes compared to collocated `(B, 3, H, W)` storage, its compact 5-point Pressure-Poisson stencil has half the spatial span of a wide collocated stencil, yielding tighter condition numbers and faster Red-Black SOR or multigrid convergence [@ferziger2020].",
      formula:
        "\\left(L_h p\\right)_{i,j} = \\frac{p_{i+1,j} + p_{i-1,j} + p_{i,j+1} + p_{i,j-1} - 4p_{i,j}}{h^2}",
      citations: ["chorin1968", "ferziger2020"]
    },
    {
      id: "dd-bridge-4a-pressure-poisson",
      slideId: "bridge-4a-pressure-poisson",
      title: "Orthogonal Helmholtz-Hodge Decomposition & Energy Contraction",
      category: "theory",
      markdown:
        "The Helmholtz-Hodge theorem states that any smooth vector field on a bounded domain decomposes uniquely into a divergence-free (solenoidal) component $\\mathbf{u}_{\\mathrm{sol}}$ tangent to walls plus a curl-free (irrotational) gradient $\\nabla p$ [@chorin1968]. Integrating $\\langle \\mathbf{u}_{\\mathrm{sol}}, \\nabla p \\rangle$ by parts yields $-\\iint (\\nabla\\cdot\\mathbf{u}_{\\mathrm{sol}}) p\\,dA + \\oint p (\\mathbf{u}_{\\mathrm{sol}}\\cdot\\mathbf{n})\\,ds = 0$. Orthogonality guarantees $\\|\\mathbf{u}_{\\mathrm{sol}}\\|_2 \\le \\|\\mathbf{u}^*\\|_2$, meaning Leray projection is strictly non-expansive in kinetic energy [@pope2000].",
      formula:
        "\\langle \\mathbf{u}_{\\mathrm{sol}}, \\nabla p \\rangle_{L^2} = 0 \\implies \\|\\mathbf{u}^*\\|_2^2 = \\|\\mathbf{u}_{\\mathrm{sol}}\\|_2^2 + \\|\\nabla p\\|_2^2",
      citations: ["chorin1968", "pope2000"]
    },
    {
      id: "dd-bridge-4b-winding-lagrangian",
      slideId: "bridge-4b-winding-lagrangian",
      title: "Generalized Winding Numbers for Imperfect CAD & Dual Meshes",
      category: "architecture",
      markdown:
        "Ray-casting inside/outside tests fail catastrophically on real industrial CAD meshes containing cracks, overlapping triangles, or flipped normals. Generalized winding numbers solve this by summing the signed angle (in 2D) or solid angle $\\Omega_j$ (in 3D) subtended by every oriented boundary element [@jacobson2013]. Even on open or noisy triangle soups, $W(\\mathbf{x})$ remains a smooth harmonic function that evaluates to $\\approx 1$ inside and $\\approx 0$ outside, and hierarchical dipole approximations evaluate it in $O(\\log M)$ time per query [@barill2018].",
      formula:
        "W(\\mathbf{x}) = \\frac{1}{2\\pi}\\sum_{j=1}^{M} \\operatorname{atan2}\\!\\left(\\det(\\mathbf{a}_j, \\mathbf{b}_j),\\; \\mathbf{a}_j \\cdot \\mathbf{b}_j\\right)",
      citations: ["jacobson2013", "barill2018"]
    },
    {
      id: "dd-helmholtz-hodge",
      slideId: "helmholtz-hodge",
      title: "Embedding Leray Projection Inside Neural Physics Surrogates",
      category: "systems",
      markdown:
        "Unconstrained neural fluid surrogates trained with plain pixel MSE accumulate divergence errors over autoregressive rollouts, violating mass conservation and distorting turbulent energy cascades [@pope2000]. Modern architectures like Physics-Based Flow Matching [@pbfm2026] and differentiable CFD solvers embed a hard Leray projection layer $\\mathbb{P}(\\hat{\\mathbf{u}}) = \\hat{\\mathbf{u}} - \\nabla\\Delta^{-1}(\\nabla\\cdot\\hat{\\mathbf{u}})$ or soft residual loss directly during inference, guaranteeing exact discrete incompressibility on every generated frame [@chorin1968].",
      formula:
        "\\mathbb{P}(\\hat{\\mathbf{u}}) = \\hat{\\mathbf{u}} - \\nabla\\!\\left(\\nabla^2\\right)^{-1}(\\nabla\\cdot\\hat{\\mathbf{u}}), \\qquad \\nabla\\cdot\\mathbb{P}(\\hat{\\mathbf{u}}) = 0",
      citations: ["chorin1968", "pbfm2026", "pope2000"]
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
