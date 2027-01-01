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
      id: "intro-0-overview",
      kicker: "Big Picture",
      title: "Overview: Leray Projection",
      body: "Try squeezing a sealed plastic bottle filled to the brim with water. It feels rock-solid because everyday pushes cannot compress a liquid.\n\nIn this lab, you will explore how real fluids preserve volume, why computer simulations accidentally leak it, and how pressure restores balance. On screen right now is a top-down 2D slice of flowing water. Each arrow shows local **velocity** $\\mathbf{u} = (u, v)$ (horizontal and vertical flow speed at that spot), while drifting blue dye dots trace the current.",
      callout: "Divergence-free PDE invariants, Pythagorean Helmholtz-Hodge splitting, staggered MAC vs collocated checkerboard modes, and winding numbers.",
      camera: { scale: 1.01 }
    },
    {
      id: "intro-1-hook",
      kicker: "Fluid Fundamentals",
      title: "Why Real Water Never Suffers Mass or Volume Leaks",
      body: "Because water keeps a constant density, any fluid entering a tiny region must push an equal amount right back out. If you add the horizontal stretch $\\partial_x u$ and vertical stretch $\\partial_y v$, you get the net outward flow per unit area, which physicists call **divergence**, written $\\nabla\\cdot\\mathbf{u} = \\partial_x u + \\partial_y v$. As a quick gut check, if flow speeds up to the right ($\\partial_x u > 0$), it must squeeze inward vertically ($\\partial_y v < 0$) by the exact same amount so the sum stays `0`. In real water or slow air below `Mach 0.3` (under `30%` of the speed of sound), internal pressure pushes back instantaneously so **mass and volume leaks never happen in nature** and $\\nabla\\cdot\\mathbf{u} = 0$ everywhere. Next, we see why computer simulators accidentally break that law.",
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
      body: "Slide 1 showed that real water never creates or destroys volume on its own. Surprisingly, **mass and volume leaks happen all the time inside computer simulations** unless we actively stop them.\n\nWhy? A standard fluid solver splits each short time step $\\Delta t$ into two moves. First, it predicts a tentative velocity field $\\mathbf{u}^*$ using inertia, gravity, and viscosity before solving for the new pressure. Without pressure pushing back, that raw guess $\\mathbf{u}^*$ develops **artificial numerical volume leaks**.\n\nOn screen right now, the glowing orange **Fluid Source** marks a spot of positive divergence ($\\nabla\\cdot\\mathbf{u}^* > 0$). It acts like a phantom faucet inventing fake water inside the grid, while negative divergence acts like a phantom drain. Left uncorrected, simulated weather models, blood-flow solvers, and wind tunnels gain fake mass and blow up. Next, we build a simple geometric detector that catches these hidden leaks anywhere in the flow.",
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
      body: "Slide 2 showed how an unprojected solver step $\\mathbf{u}^*$ can invent phantom water. How do we catch a hidden leak without inspecting every single point inside a region? Draw an imaginary closed fence around it and count how much water crosses the fence.\n\nOn screen right now, the blue dashed **Measuring Loop** forms that boundary $\\partial\\Omega$ around an interior patch $\\Omega$. Short arrows along the rim point along the outward unit normal $\\mathbf{n}$, measuring flow straight across the fence. Orange outward arrows add to the tally while blue inward arrows subtract from it, giving the **net outward flux** $\\Phi = \\oint_{\\partial\\Omega} \\mathbf{u}\\cdot\\mathbf{n}\\,ds$ (labeled `Out − In` below the hoop).\n\nBy **Gauss's Divergence Theorem**, that rim tally $\\Phi$ equals the exact total divergence $\\iint_\\Omega (\\nabla\\cdot\\mathbf{u})\\,dA$ summed inside the hoop. Do a quick gut check in a uniform river: every drop entering the left arc exits the right arc, so `Out − In` cancels to `0` at any river speed. Only an artificial leak trapped inside makes `Out − In` nonzero. Next, we test whether a fast real whirlpool fools this detector.",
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
      body: "Slide 3 showed how a closed hoop catches the simulator's phantom orange Fluid Source. Now look to the right at the purple **Swirling Vortex**, surrounded by tiny colored corner dots. Unlike the phantom orange source, a vortex is a **real physical flow feature**, like a river eddy or an airplane wingtip swirl. Those corner dots measure local spin, called **vorticity** $\\omega_z = \\partial_x v - \\partial_y u$ (purple spins counter-clockwise, green spins clockwise).\n\nWhy does a fast whirlpool not trigger a volume leak? Because its fluid races in tight circles *along* the rim's unit tangent $\\mathbf{t}$ rather than crossing outward along $\\mathbf{n}$. If you sum velocity along the rim instead of across it, you get **circulation** $\\Gamma = \\oint_{\\partial\\Omega} \\mathbf{u}\\cdot\\mathbf{t}\\,ds$.\n\nNotice the contrast: for a pure circular eddy, $\\mathbf{u}$ is everywhere perpendicular to $\\mathbf{n}$, so `Out − In` stays `0` even when $|\\Gamma|$ is huge. That sets up the core puzzle of fluid simulation: our pressure fix must erase artificial leaks while leaving real swirling eddies completely alive. Next, you will take control of the Measuring Loop to test both laws yourself.",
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
      body: "Now put Slide 3's leak detector to work on an unprojected velocity field $\\mathbf{u}^*$, before any pressure fix runs. Right now, the blue **Measuring Loop** sits in calm pass-through current. Inward blue arrows and outward orange arrows nearly cancel, keeping net outward flux (`Out − In`) close to `0`.\n\nA student watches those canceling rim arrows and conjectures that because fluid streams smoothly across the sheet, any placement of the Measuring Loop will keep `Out − In` near zero unless the background crossflow speeds up. Put that conjecture to the test on $\\mathbf{u}^*$: explore the domain with the Measuring Loop to find where boundary flux cancellation breaks and `Out − In` climbs strongly positive.",
      tryPrompt: "Falsify the uniform-cancellation conjecture by positioning the blue Measuring Loop where net outward boundary flux (`Out − In`) rises strongly above zero.",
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
        prompt: "Falsify uniform flux cancellation by finding a loop position where net outward flux (`Out − In`) climbs strongly above zero.",
        hint: "Where on the sheet do velocity arrows radiate outward in every direction rather than entering one side and exiting the other, and what happens to $\\mathbf{u}\\cdot\\mathbf{n}$ along the rim if you enclose that spot?",
        check: (sim, params) => ensureField(sim, params).loopFlux > 0.35,
        progressText: (sim, params) =>
          `Out − In: ${ensureField(sim, params).loopFlux >= 0 ? "+" : ""}${ensureField(sim, params).loopFlux.toFixed(3)}`,
        insight:
          "Only unprojected numerical sources or sinks (or external pipes entering a 2D slice) create net boundary flux; pure pass-through flow cancels cleanly."
      },
      whyExplanation:
        "You just refuted the uniform-cancellation conjecture using **Gauss's Divergence Theorem**, $\\oint_{\\partial\\Omega} \\mathbf{u}\\cdot\\mathbf{n}\\,ds = \\iint_\\Omega (\\nabla\\cdot\\mathbf{u})\\,dA$. In open pass-through flow, every drop entering the upstream arc exits the downstream arc, so `Out − In` cancels to `0`. Enclosing the orange Fluid Source trapped positive divergence ($\\nabla\\cdot\\mathbf{u}^* > 0$), flipping every rim arrow outward and driving flux strongly positive. In real bulk water, instantaneous pressure eliminates this leak everywhere.",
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
      body: "In Step 1, enclosing the simulator's artificial orange leak drove net outward flux sharply positive. Now two active features share the sheet: the orange **Fluid Source** on the left and the purple **Swirling Vortex** on the right, ringed by corner vorticity dots. Recall that tangential **circulation** $\\Gamma = \\oint \\mathbf{u}\\cdot\\mathbf{t}\\,ds$ sums flow *along* the rim, while flux (`Out − In`) sums only flow *crossing* it.\n\nA colleague claims that any region with strong swirling speeds must also register a large outward volume leak. Test that claim directly with the Measuring Loop: find a placement where tangential circulation $|\\Gamma|$ grows strong while net outward flux (`Out − In`) stays near zero.",
      tryPrompt: "Falsify the colleague's claim by finding a Measuring Loop placement with strong tangential circulation $|\\Gamma|$ and near-zero net outward flux.",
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
          "Find a loop placement where tangential circulation $|\\Gamma|$ is large while net outward volume flux (`Out − In`) remains near zero.",
        hint: "Around which flow feature do velocity arrows sweep parallel to a circular rim (large $\\mathbf{u}\\cdot\\mathbf{t}$) while crossing neither in nor out ($\\mathbf{u}\\cdot\\mathbf{n} \\approx 0$)?",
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
        "You refuted the claim by separating normal flux from tangential circulation around a real physical eddy. Around the purple vortex, arrows sweep parallel to the circular rim instead of crossing outward through it, so the normal component $\\mathbf{u}\\cdot\\mathbf{n}$ vanishes and `Out − In` stays near zero while $|\\Gamma|$ grows large. By Stokes' theorem, $\\Gamma$ equals enclosed vorticity $\\iint \\omega_z\\,dA$, proving that pressure projection must strip divergent leaks without damping real swirl.",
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
          body: "In Steps 1 and 2, we worked on a smooth sheet and separated an artificial leak from a real whirlpool. To compute pressure $p$ on a computer, we must slice space into a grid of square cells of width $h$. The simplest layout you might try first stores pressure $p$ and both velocities $(u, v)$ together at every cell center, called a **collocated grid**.\n\nWhy does that tidy layout break? To estimate the pressure slope at cell $i$, a symmetric central difference reads left and right neighbors, $(p_{i+1} - p_{i-1}) / (2h)$, skipping cell $i$ itself. Plug in an alternating red-blue checkerboard (`+1, -1, +1`) as a gut check: cells $i+1$ and $i-1$ both equal `+1`, so $(1 - 1)/(2h) = 0$!\n\nWatch the red top banner on screen: the computed checkerboard gradient collapses to zero. Fake red-blue pressure stripes sit completely invisible to the velocity arrows, creating a pure **numerical discretization artifact**. Next, we see how shifting velocities onto cell walls closes this blind spot.",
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
          body: "Bridge 1 revealed how storing pressure and velocity at the same cell center blinds the solver to alternating red-blue stripes. How do fluid solvers fix that blind spot? They keep pressure $p$ at cell centers, but shift horizontal velocity $u$ onto **vertical cell walls** and vertical velocity $v$ onto **horizontal cell walls**. This layout is called a **Marker-and-Cell (MAC) staggered grid**.\n\nNow do the same checkerboard gut check (`+1, -1, +1`). Each wall sits directly between two touching cells, so the pressure slope uses immediate neighbors $(p_{i+1} - p_i) / h$. Plugging in `+1` and `-1` gives $(-1 - 1)/h = -2/h$, a huge restoring push that wipes out checkerboard stripes immediately.\n\nEven better, MAC preserves a key vector identity: taking the discrete curl of a pressure gradient (`max|∇×∇p|` in the HUD) equals machine zero (`~1e-14`), so pressure pushes never invent fake whirlpools. The tradeoff is real: MAC avoids checkerboards automatically at the cost of tracking separate face arrays, while collocated grids stay popular on curved car meshes once stabilized with **Rhie-Chow** face interpolation.",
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
      body: "On screen right now is a **collocated** pressure grid filled with alternating red and blue squares. Remember that this checkerboard pattern is purely a **numerical discretization artifact**, never a real physical pressure wave in water: because the wide collocated slope $(p_{i+1} - p_{i-1}) / (2h)$ skips cell $i$, adjacent positive and negative squares cancel out and the fluid feels zero restoring push.\n\nA junior developer argues that any fixed Cartesian grid discretization suffers from this same pressure-velocity blind spot unless you abandon grids for particles. Test the available **Discretization** layouts below to find an Eulerian grid representation that eliminates the numerical checkerboard while keeping `max|∇×∇p|` at machine zero.",
      tryPrompt: "Falsify the developer's claim by finding an Eulerian grid discretization that eliminates the numerical pressure checkerboard while keeping `max|∇×∇p|` at machine zero.",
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
        prompt: "Eliminate the numerical red-blue pressure checkerboard using an Eulerian grid discretization that couples adjacent pressure cells directly.",
        hint: "Which grid discretization places pressure at cell centers and velocity on shared cell walls so the pressure slope reads immediate neighbors $(p_{i+1} - p_i)/h$ instead of skipping cell $i$?",
        check: (_sim, params) => String(params.geomMode ?? "collocated") === "mac",
        progressText: (_sim, params) =>
          `Layout: ${String(params.geomMode ?? "collocated") === "mac" ? "MAC Staggered (coupled)" : "Collocated (decoupled ±p)"}`,
        insight:
          "Staggered face differences couple immediate neighbor cells so alternating checkerboards can no longer hide in the discrete gradient nullspace."
      },
      whyExplanation:
        "You just refuted the developer's claim by resolving the classic collocated checkerboard decoupling problem. On a cell-centered collocated grid, the wide difference $(p_{i+1} - p_{i-1}) / (2h)$ skips cell $i$, allowing alternating $+1, -1, +1$ pressure modes to produce zero force unless extra **Rhie-Chow** face stabilization is added. Shifting velocity components onto staggered MAC cell faces computes $(p_{i+1} - p_i) / h$ across touching neighbors, wiping out checkerboards automatically and keeping discrete $\\nabla_h\\times\\nabla_h p$ at machine zero so pressure never fabricates fake spin.",
      microCheck: {
        question:
          "A fluid engineer tests a cell-centered (collocated) incompressible solver and spots alternating `+10, -10, +10` pressure stripes that leave velocity arrows completely unaffected. A colleague blames the Poisson tolerance and recommends running `10x` more SOR iterations. What is the real root cause?",
        options: [
          "The centered difference $(p_{i+1} - p_{i-1}) / (2h)$ samples two cells of identical sign and yields zero pressure gradient on alternating $(-1)^{i+j}$ modes, placing checkerboards in the discrete nullspace.",
          "Insufficient Red-Black SOR sweeps leave high-frequency pressure waves unconverged until residual drops below `1e-12`.",
          "Real incompressible water spontaneously splits into microscopic high- and low-pressure cells whenever vorticity interacts with crossflow.",
          "The collocated discrete curl of a pressure gradient $\\nabla_h\\times\\nabla_h p$ becomes nonzero and cancels out the pressure push."
        ],
        correctIndex: 0,
        hint: "What value does $(p_{i+1} - p_{i-1}) / (2h)$ evaluate to when you plug in alternating cell pressures `+10, -10, +10` for `i-1, i, i+1`?",
        explanation:
          "In a collocated central-difference stencil, cells $i+1$ and $i-1$ always share the same sign on a checkerboard pattern $(-1)^{i+j}$, so their difference vanishes identically regardless of how many SOR iterations run. Because checkerboards sit inside the discrete gradient nullspace, curing this purely numerical artifact requires MAC staggering or Rhie-Chow face interpolation."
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
          body: "Step 3 gave us a checkerboard-free staggered MAC grid. Now we can finally solve Slide 2's puzzle: how do we compute the exact pressure $p$ that erases artificial volume leaks from the tentative velocity $\\mathbf{u}^*$? We subtract a pressure-gradient push, writing $\\mathbf{u} = \\mathbf{u}^* - \\nabla p$, and demand zero divergence ($\\nabla\\cdot\\mathbf{u} = 0$).\n\nTaking the divergence of both sides yields $\\nabla^2 p = \\nabla\\cdot\\mathbf{u}^*$, known as the **Pressure-Poisson equation**. Here $\\nabla^2 p$ measures how sharply pressure curves relative to its neighbors. Everywhere $\\mathbf{u}^*$ invents fake water ($\\nabla\\cdot\\mathbf{u}^* > 0$), pressure rises into a smooth hill whose downhill slope pushes flow back into balance.\n\nRemarkably, the **Helmholtz-Hodge theorem** guarantees that the divergence-free result $\\mathbf{u}_{\\mathrm{sol}}$ and the pressure gradient $\\nabla p$ are perpendicular (orthogonal). That means kinetic energy obeys an exact right-triangle Pythagorean split, $\\|\\mathbf{u}^*\\|^2 = \\|\\mathbf{u}_{\\mathrm{sol}}\\|^2 + \\|\\nabla p\\|^2$, tracked in the green top banner. As a gut check, if $\\mathbf{u}^*$ already has zero leaks, $\\nabla p = 0$ and `100%` of the energy stays in $\\mathbf{u}_{\\mathrm{sol}}$. Next, we preview two extra representations for moving particles and curved obstacles.",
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
          body: "So far, we watched water rush past fixed grid cells, a viewpoint called an **Eulerian** frame. In real robotics and engineering, simulators often switch viewpoints when objects bend or splash. **Lagrangian** mode instead rides along with drifting fluid parcels, making long trails and splashes effortless to follow without grid blur.\n\nWhat if fluid must wrap around a jagged CAD wing or car body instead of a flat box? **Dual + Winding** mode uses an irregular triangle mesh paired with a geometric inside/outside detector. Imagine standing at a test point and pointing your finger all the way around the obstacle's boundary. If you stand inside the solid, your finger sweeps a full `360` degree turn ($|W| \\approx 1$). Outside the solid, forward and backward angles cancel back to `0` ($W \\approx 0$).\n\nMathematicians call this signed turn count the **generalized winding number**, $W(\\text{probe})$. It gives CFD solvers and neural physics models a rock-solid solid mask even on messy geometry. Now let us combine everything in Step 4.",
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
      body: "On our checkerboard-free staggered MAC grid, both Step 1's unphysical orange Fluid Source and Step 2's real purple Swirling Vortex are active inside the raw velocity field $\\mathbf{u}^*$. Starting with zero pressure correction ($\\alpha = 0\\%$) in $\\mathbf{u} = \\mathbf{u}^* - \\alpha\\nabla p$, domain divergence sits high (`Div ↓ = 0%`).\n\nA skeptical student worries that applying pressure projection strongly enough to erase artificial divergence will also damp out the real swirling vortex or inject extra kinetic energy. Put that worry to the test on the MAC grid: drive the domain into the nearly incompressible regime (`Div ↓` past `95%`) and inspect whether the purple vortex survives and how kinetic energy splits across $\\|\\mathbf{u}_{\\mathrm{sol}}\\|^2$ and $\\|\\nabla p\\|^2$.",
      tryPrompt: "Test whether erasing artificial divergence preserves the real vortex by driving domain divergence reduction past `95%` on the staggered MAC grid.",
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
        prompt: "Recover a nearly divergence-free flow (`Div ↓` past `95%`) on the MAC grid while verifying that the swirling vortex and Pythagorean energy balance remain intact.",
        hint: "In $\\mathbf{u} = \\mathbf{u}^* - \\alpha\\nabla p$ where $\\nabla^2 p = \\nabla\\cdot\\mathbf{u}^*$, what does $\\nabla\\cdot\\mathbf{u} = (1 - \\alpha)\\nabla\\cdot\\mathbf{u}^*$ tell you about how much pressure gradient must be subtracted to eliminate more than `95%` of divergence?",
        check: (sim, params) =>
          Number(params.projFrac ?? 0) >= 0.95 &&
          ensureField(sim, params).divReductionPct >= 95,
        progressText: (sim, params) =>
          `Projection α=${Math.round(Number(params.projFrac ?? 0) * 100)}% · Div ↓=${ensureField(sim, params).divReductionPct.toFixed(1)}%`,
        insight:
          "At full projection, the corrected velocity field is strictly solenoidal (divergence-free) and satisfies the exact Pythagorean kinetic-energy split."
      },
      whyExplanation:
        "You just refuted the student's worry by executing Chorin's fractional-step Leray projection on a staggered MAC grid. Solving $\\nabla^2 p = \\nabla\\cdot\\mathbf{u}^*$ constructed the exact pressure hill whose gradient $\\nabla p$ cancels Step 1's divergent source while leaving Step 2's curl untouched ($\\nabla_h\\times\\nabla_h p \\equiv 0$). By Helmholtz-Hodge orthogonality, $\\langle \\mathbf{u}_{\\mathrm{sol}}, \\nabla p \\rangle = 0$, guaranteeing $\\|\\mathbf{u}^*\\|^2 = \\|\\mathbf{u}_{\\mathrm{sol}}\\|^2 + \\|\\nabla p\\|^2$ so projection never fabricates kinetic energy.",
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
      title: "Crossflow Scaling and Net Boundary Flux",
      question:
        "Inside a source-free wind tunnel channel, an engineer doubles the uniform crossflow speed $U_\\infty$ from `0.4` to `0.8` and predicts that net outward flux (`Out − In`) through the Measuring Loop will double. What is the flaw in this prediction?",
      options: [
        "Net outward flux quadruples instead of doubling because kinetic energy scales with $U_\\infty^2$.",
        "Net outward flux remains identically zero at both speeds because uniform pass-through inflow on the upstream arc cancels outflow on the downstream arc.",
        "Net outward flux turns negative at higher crossflow because faster flow compresses incompressible water inside the hoop.",
        "Net outward flux equals the loop's tangential circulation $\\Gamma$, which scales linearly with $U_\\infty$."
      ],
      correctIndex: 1,
      hint: "By Gauss's Divergence Theorem, if $\\nabla\\cdot\\mathbf{u} = 0$ everywhere inside the loop, what happens to the difference between upstream inflow and downstream outflow when $U_\\infty$ doubles?",
      explanation:
        "Gauss's Divergence Theorem equates $\\oint_{\\partial\\Omega} \\mathbf{u}\\cdot\\mathbf{n}\\,ds$ to $\\iint_\\Omega (\\nabla\\cdot\\mathbf{u})\\,dA$. Doubling a uniform stream doubles both inward flux on the left arc and outward flux on the right arc equally, so their sum cancels identically to zero at any speed.",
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
      title: "Doubling Vortex Circulation vs. Volume Leak",
      question:
        "Suppose you double the circulation strength $\\Gamma$ of a pure regularized vortex centered inside the Measuring Loop while keeping source strength $\\sigma = 0$. How do tangential circulation and net outward flux (`Out − In`) each respond?",
      options: [
        "Both circulation and net outward flux double because faster rotation flings fluid across the rim.",
        "Circulation doubles while net outward flux turns negative because low vortex-core pressure draws fluid inward.",
        "Circulation doubles while net outward flux remains zero because purely azimuthal velocity stays tangent to the circular rim ($\\mathbf{u}\\cdot\\mathbf{n} = 0$).",
        "Both circulation and net outward flux stay unchanged until Leray projection is turned on."
      ],
      correctIndex: 2,
      hint: "For a circular loop centered on a vortex whose arrows sweep purely tangent to the rim, how do $\\mathbf{u}\\cdot\\mathbf{t}$ and $\\mathbf{u}\\cdot\\mathbf{n}$ each scale when $\\Gamma$ doubles?",
      explanation:
        "Flux integrates the normal projection $\\mathbf{u}\\cdot\\mathbf{n}$, which vanishes identically around a centered pure vortex regardless of swirl speed. Circulation integrates the tangential projection $\\mathbf{u}\\cdot\\mathbf{t}$, so doubling $\\Gamma$ doubles circulation while divergence and net flux stay zero.",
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
        "An aerospace CFD team is choosing between a **Collocated** layout and a **Staggered MAC** layout for an incompressible flow solver over a curved car body. Which statement describes their real engineering tradeoff?",
      options: [
        "Collocated grids suppress pressure checkerboards automatically, while MAC grids need Rhie-Chow face stabilization.",
        "MAC grids store pressure and all velocity components at one shared cell center, making unstructured polyhedral meshes simpler.",
        "Collocated grids violate Gauss's theorem on uniform crossflows unless switched to Lagrangian particles.",
        "MAC grids prevent checkerboards and preserve $\\nabla_h\\times\\nabla_h p = 0$ naturally on Cartesian cells, while collocated grids simplify unstructured mesh storage once paired with Rhie-Chow stabilization."
      ],
      correctIndex: 3,
      hint: "How do the two layouts trade off natural neighbor pressure coupling on structured cells against data-structure simplicity on curved unstructured meshes?",
      explanation:
        "Staggered MAC grids place normal velocities on cell faces so touching cells couple directly and discrete curl of a gradient vanishes identically. Collocated grids co-locate all variables at cell centers, simplifying irregular unstructured meshes at the cost of needing Rhie-Chow stabilization to kill checkerboard modes.",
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
      title: "Helmholtz-Hodge Kinetic Energy Accounting",
      question:
        "Before Leray projection on a MAC grid, an unprojected field has kinetic energy $\\|\\mathbf{u}^*\\|_2^2 = 10.0$, and the pressure-gradient correction carries $\\|\\nabla p\\|_2^2 = 3.6$. A colleague claims the projected divergence-free flow could still hold energy `7.5` if vorticity is strong. Why is that impossible?",
      options: [
        "Because $\\mathbf{u}_{\\mathrm{sol}}$ and $\\nabla p$ are $L^2$-orthogonal, exact Pythagorean splitting fixes $\\|\\mathbf{u}_{\\mathrm{sol}}\\|_2^2 = 10.0 - 3.6 = 6.4$ regardless of vorticity.",
        "Because Leray projection always cuts kinetic energy in half to guarantee numerical stability.",
        "Because strong vorticity makes $\\langle \\mathbf{u}_{\\mathrm{sol}}, \\nabla p \\rangle$ strictly positive, lowering $\\|\\mathbf{u}_{\\mathrm{sol}}\\|_2^2$ below `3.6`.",
        "Because $\\|\\mathbf{u}^*\\|_2^2$ must equal $\\|\\mathbf{u}_{\\mathrm{sol}}\\|_2^2 - \\|\\nabla p\\|_2^2$, forcing projected energy above `13.6`."
      ],
      correctIndex: 0,
      hint: "If $\\mathbf{u}^* = \\mathbf{u}_{\\mathrm{sol}} + \\nabla p$ with inner product $\\langle \\mathbf{u}_{\\mathrm{sol}}, \\nabla p \\rangle = 0$, what exact value must $\\|\\mathbf{u}_{\\mathrm{sol}}\\|_2^2$ take?",
      explanation:
        "Integration by parts guarantees $\\langle \\mathbf{u}_{\\mathrm{sol}}, \\nabla p \\rangle = 0$ under compatible boundary conditions. Expanding $\\|\\mathbf{u}_{\\mathrm{sol}} + \\nabla p\\|_2^2$ leaves zero cross term, so $\\|\\mathbf{u}_{\\mathrm{sol}}\\|_2^2 = \\|\\mathbf{u}^*\\|_2^2 - \\|\\nabla p\\|_2^2 = 10.0 - 3.6 = 6.4$ exactly; projection is strictly energy non-expansive.",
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
      title: "Robust Inside/Outside Masks on Imperfect CAD",
      question:
        "An industrial CAD obstacle mesh contains a small missing gap along one edge. Why does the generalized winding number $W(\\mathbf{x})$ still separate interior points from exterior points cleanly where a single ray-casting parity test flips erratically?",
      options: [
        "Winding numbers automatically weld missing CAD edges by solving a global Pressure-Poisson equation first.",
        "Winding numbers integrate the signed angle subtended by every boundary element, so a tiny gap shifts $W(\\mathbf{x})$ smoothly by only a small fraction instead of flipping odd/even ray parity.",
        "Winding numbers classify any cell with high vorticity as solid and any cell with zero vorticity as fluid.",
        "Winding numbers discard all boundary segments near corners so only flat walls contribute."
      ],
      correctIndex: 1,
      hint: "If a ray shoots straight through a tiny crack, parity flips abruptly from `1` to `0`; how much does the total `360`-degree signed angle sum change when one tiny boundary segment is missing?",
      explanation:
        "Generalized winding numbers average signed angles (or 3D solid angles) over the entire oriented boundary divided by $2\\pi$ (or $4\\pi$). A tiny crack only removes a tiny fraction of the total solid angle, leaving $W(\\mathbf{x}) \\approx 1$ inside and $W(\\mathbf{x}) \\approx 0$ outside, whereas ray-casting parity flips discontinuously whenever a ray escapes through the gap.",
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
      slideIds: ["intro-0-overview", "intro-1-hook"],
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
        "Evaluating $\\oint \\mathbf{u}\\cdot\\mathbf{n}\\,ds$ around the circular Measuring Loop samples normal velocity along the perimeter and integrates numerically via periodic midpoint quadrature, which achieves $O(M^{-2})$ convergence (and exponential convergence for smooth periodic integrands) [@anderson2010]. For a regularized 2D source of strength $\\sigma$ and core radius $r_c$, enclosing $r \\gg r_c$ captures $\\iint (\\nabla\\cdot\\mathbf{u})\\,dA = \\sigma r^2/(r^2+r_c^2) \\to \\sigma$, whereas shifting the loop strictly outside the core cancels the $1/r$ radial flux between the near and far arcs to zero [@ferziger2020].",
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
