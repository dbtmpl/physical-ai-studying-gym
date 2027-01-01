import React from "react";
import {
  PALETTE,
  clamp,
  drawArrow,
  drawDashedLeader,
  drawDragHandle,
  drawPanelFrame,
  drawPillLabel,
  drawRoundedBox,
  hasLayer,
  isHandleFocused
} from "../../components/canvasPrimitives";
import {
  computeCheckerboardIndex,
  evalCsgSdf,
  evaluateCsgEikonalGrid,
  initSimpState,
  runThinAirfoilNormalRepair,
  stepSimpIteration,
  type CsgCombineMode,
  type CsgSceneParams,
  type SimpState,
  type ThinAirfoilRepairResult,
  type Vec2
} from "../../sim/cadOptExt";
import type {
  DragHandle,
  LabDefinition,
  LabInspectorProps,
  LabParams,
  SafeRect
} from "../../types/lab";

export type Lab24Mode = "csg" | "airfoil" | "simp";

export interface SdfEikonalSimpSim {
  circleCenter: Vec2;
  boxCenter: Vec2;
  probePt: Vec2;
  airfoilThick: number;
  airfoilCamber: number;
  probeElemRatio: number;
  lastThickParam: number;
  simpState: SimpState;
  loadYNorm: number;
  loadAngleDeg: number;
  lastSimpConfigKey: string;
  simpAccum: number;
  cachedAirfoilKey: string;
  cachedAirfoil: ThinAirfoilRepairResult | null;
}

function insetSafe(safe: SafeRect, pad = 16): SafeRect {
  const x = safe.x + pad;
  const y = safe.y + pad;
  const w = Math.max(240, safe.w - pad * 2);
  const h = Math.max(220, safe.h - pad * 2);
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

function getEffectiveThick(sim: SdfEikonalSimpSim, params: LabParams): number {
  const p = Number(params.airfoilThick ?? 0.042);
  if (Math.abs(p - sim.lastThickParam) > 1e-6) {
    sim.airfoilThick = p;
    sim.lastThickParam = p;
  }
  return clamp(sim.airfoilThick, 0.018, 0.16);
}

function getCsgScene(sim: SdfEikonalSimpSim, params: LabParams): CsgSceneParams {
  const sminRaw = String(params.sminMethod ?? "poly");
  const mode: CsgCombineMode =
    sminRaw === "hard" ? "hard" : sminRaw === "lse" ? "lse" : "poly";
  return {
    circleCenter: sim.circleCenter,
    circleRadius: 0.36,
    boxCenter: sim.boxCenter,
    boxHalf: { x: 0.34, y: 0.24 },
    boxCornerRadius: 0.06,
    blendK: clamp(Number(params.blendK ?? 0.24), 0, 0.55),
    mode
  };
}

function getAirfoilRepair(
  sim: SdfEikonalSimpSim,
  params: LabParams
): ThinAirfoilRepairResult {
  const thickness = getEffectiveThick(sim, params);
  const camber = sim.airfoilCamber;
  const key = `${thickness.toFixed(4)}|${camber.toFixed(4)}`;
  if (sim.cachedAirfoil && sim.cachedAirfoilKey === key) {
    return sim.cachedAirfoil;
  }
  const res = runThinAirfoilNormalRepair({
    thickness,
    camber,
    nChordSamples: 16,
    seed: 2026
  });
  sim.cachedAirfoil = res;
  sim.cachedAirfoilKey = key;
  return res;
}

function syncSimpParams(sim: SdfEikonalSimpSim, params: LabParams): void {
  const volFrac = clamp(Number(params.volFrac ?? 0.45), 0.2, 0.7);
  const useFilter = Boolean(params.useFilter ?? true);
  const key = `${volFrac.toFixed(2)}|${useFilter ? 1 : 0}|${sim.loadYNorm.toFixed(2)}|${sim.loadAngleDeg.toFixed(0)}`;
  if (sim.lastSimpConfigKey !== key) {
    sim.lastSimpConfigKey = key;
    sim.simpState = initSimpState(18, 9, volFrac);
    for (let i = 0; i < 18; i++) {
      stepSimpIteration(sim.simpState, {
        volFrac,
        penaltyP: 3.0,
        filterEnabled: useFilter,
        rMin: 1.5,
        loadYNorm: sim.loadYNorm,
        loadAngleDeg: sim.loadAngleDeg
      });
    }
  }
}

// ============================================================================
// Mode Layouts
// ============================================================================

const lastCsgLegendMap = new WeakMap<SdfEikonalSimpSim, boolean>();
const lastSimpSparkMap = new WeakMap<SdfEikonalSimpSim, boolean>();

function computeCsgLayout(safe: SafeRect, showLegend = true) {
  const pad = safe.w < 400 || safe.h < 340 ? 10 : 16;
  const box = insetSafe(safe, pad);
  const compactH = safe.h < 500;
  const footerH = showLegend
    ? compactH
      ? Math.min(72, Math.max(58, Math.round(box.h * 0.21)))
      : Math.min(92, Math.max(76, Math.round(box.h * 0.20)))
    : 0;
  const gap = showLegend ? (compactH ? 8 : 12) : 0;
  const topH = Math.max(136, box.h - footerH - gap);

  const topFrame: SafeRect = {
    x: box.x,
    y: box.y,
    w: box.w,
    h: topH,
    cx: box.cx,
    cy: box.y + topH * 0.5,
    fullW: safe.fullW,
    fullH: safe.fullH
  };
  const fPad = box.w < 460 || topH < 148 ? 10 : 12;
  const hH = topH < 148 ? 22 : box.w < 460 ? 34 : 34;
  const arena: SafeRect = {
    x: box.x + fPad,
    y: box.y + hH,
    w: Math.max(40, box.w - fPad * 2),
    h: Math.max(40, topH - hH - fPad),
    cx: box.cx,
    cy: box.y + hH + Math.max(40, topH - hH - fPad) * 0.5,
    fullW: safe.fullW,
    fullH: safe.fullH
  };
  const footer = { x: box.x, y: box.y + topH + gap, w: box.w, h: footerH };
  const scale = Math.min(arena.w / 2.5, arena.h / 1.65);
  return { topFrame, arena, footer, scale, compactH };
}

function csgWorldToScreen(p: Vec2, L: ReturnType<typeof computeCsgLayout>): Vec2 {
  return {
    x: L.arena.cx + p.x * L.scale,
    y: L.arena.cy - p.y * L.scale
  };
}

function csgScreenToWorld(sx: number, sy: number, L: ReturnType<typeof computeCsgLayout>): Vec2 {
  return {
    x: clamp((sx - L.arena.cx) / L.scale, -0.95, 0.95),
    y: clamp((L.arena.cy - sy) / L.scale, -0.58, 0.58)
  };
}

function computeAirfoilLayout(safe: SafeRect) {
  const pad = safe.w < 400 || safe.h < 340 ? 10 : 16;
  const box = insetSafe(safe, pad);
  const gap = safe.h < 500 ? 8 : 12;
  const halfH = Math.max(96, Math.floor((box.h - gap) * 0.5));
  const topFrame: SafeRect = {
    x: box.x,
    y: box.y,
    w: box.w,
    h: halfH,
    cx: box.cx,
    cy: box.y + halfH * 0.5,
    fullW: safe.fullW,
    fullH: safe.fullH
  };
  const botFrame: SafeRect = {
    x: box.x,
    y: box.y + halfH + gap,
    w: box.w,
    h: box.h - halfH - gap,
    cx: box.cx,
    cy: box.y + halfH + gap + (box.h - halfH - gap) * 0.5,
    fullW: safe.fullW,
    fullH: safe.fullH
  };
  const fPad = box.w < 460 || halfH < 148 ? 8 : 12;
  const hH = halfH < 148 ? 22 : box.w < 460 ? 34 : 34;
  const topInner: SafeRect = {
    x: topFrame.x + fPad,
    y: topFrame.y + hH,
    w: Math.max(40, topFrame.w - fPad * 2),
    h: Math.max(36, topFrame.h - hH - fPad),
    cx: topFrame.cx,
    cy: topFrame.y + hH + Math.max(36, topFrame.h - hH - fPad) * 0.5,
    fullW: safe.fullW,
    fullH: safe.fullH
  };
  const botInner: SafeRect = {
    x: botFrame.x + fPad,
    y: botFrame.y + hH,
    w: Math.max(40, botFrame.w - fPad * 2),
    h: Math.max(36, botFrame.h - hH - fPad),
    cx: botFrame.cx,
    cy: botFrame.y + hH + Math.max(36, botFrame.h - hH - fPad) * 0.5,
    fullW: safe.fullW,
    fullH: safe.fullH
  };
  const chordPx = Math.min(topInner.w * 0.78, topInner.h * 2.4);
  return { topFrame, botFrame, topInner, botInner, chordPx };
}

function airfoilWorldToScreen(
  p: Vec2,
  inner: SafeRect,
  chordPx: number
): Vec2 {
  // Magnify y slightly so thin airfoil gap is inspectable while preserving aspect cues
  const yScale = chordPx * 1.45;
  return {
    x: inner.cx + p.x * chordPx,
    y: inner.cy + 6 - p.y * yScale
  };
}

function computeSimpLayout(safe: SafeRect, showSparkline = true) {
  const pad = safe.w < 400 || safe.h < 340 ? 10 : 16;
  const box = insetSafe(safe, pad);
  const compactH = safe.h < 500;
  const footerH = showSparkline
    ? compactH
      ? Math.min(76, Math.max(62, Math.round(box.h * 0.22)))
      : Math.min(110, Math.max(88, Math.round(box.h * 0.24)))
    : 0;
  const gap = showSparkline ? (compactH ? 8 : 12) : 0;
  const topH = Math.max(136, box.h - footerH - gap);

  const topFrame: SafeRect = {
    x: box.x,
    y: box.y,
    w: box.w,
    h: topH,
    cx: box.cx,
    cy: box.y + topH * 0.5,
    fullW: safe.fullW,
    fullH: safe.fullH
  };
  const fPad = box.w < 460 || topH < 148 ? 10 : 12;
  const hH = topH < 148 ? 22 : box.w < 460 ? 34 : 34;
  const arena: SafeRect = {
    x: box.x + fPad,
    y: box.y + hH,
    w: Math.max(60, box.w - fPad * 2),
    h: Math.max(50, topH - hH - fPad),
    cx: box.cx,
    cy: box.y + hH + Math.max(50, topH - hH - fPad) * 0.5,
    fullW: safe.fullW,
    fullH: safe.fullH
  };
  // 18x9 aspect ratio = 2:1, leave right padding for tip force arrow
  const maxMeshW = Math.max(90, arena.w - (safe.w < 420 ? 64 : 92));
  const maxMeshH = Math.max(45, arena.h - 24);
  const cell = Math.max(6, Math.min(maxMeshW / 18, maxMeshH / 9));
  const meshW = cell * 18;
  const meshH = cell * 9;
  const meshBox = {
    x: arena.cx - meshW * 0.5 - 12,
    y: arena.cy - meshH * 0.5,
    w: meshW,
    h: meshH,
    cell
  };
  const footer = { x: box.x, y: box.y + topH + gap, w: box.w, h: footerH };
  return { topFrame, arena, meshBox, footer };
}

// ============================================================================
// Coupled SVG Inspector (NO JSX)
// ============================================================================

const Lab24Inspector: React.FC<LabInspectorProps<SdfEikonalSimpSim>> = ({
  sim,
  params,
  bump
}) => {
  const e = React.createElement;
  const mode = String(params.mode ?? "csg") as Lab24Mode;

  if (mode === "csg") {
    const scene = getCsgScene(sim, params);
    const W = 272;
    const H = 118;
    const padL = 28;
    const padR = 26;
    const padT = 12;
    const padB = 20;
    const pw = W - padL - padR;
    const ph = H - padT - padB;
    const yOfPhi = (phi: number) => padT + (1 - (clamp(phi, -1.5, 1.5) + 1.5) / 3.0) * ph;
    const yOfGrad = (g: number) => padT + (1 - clamp(g, 0, 1.5) / 1.5) * ph;

    // Sample 1D slice from Circle center to Box center
    const steps = 48;
    let dPhi = "";
    let dGrad = "";
    for (let i = 0; i <= steps; i++) {
      const s = -0.3 + (i / steps) * 1.6;
      const px = scene.circleCenter.x + s * (scene.boxCenter.x - scene.circleCenter.x);
      const py = scene.circleCenter.y + s * (scene.boxCenter.y - scene.circleCenter.y);
      const ev = evalCsgSdf({ x: px, y: py }, scene);
      const sx = padL + (i / steps) * pw;
      const yPhi = yOfPhi(ev.phi);
      const yGrad = yOfGrad(ev.gradNorm);
      dPhi += `${i === 0 ? "M" : "L"}${sx.toFixed(1)},${yPhi.toFixed(1)} `;
      dGrad += `${i === 0 ? "M" : "L"}${sx.toFixed(1)},${yGrad.toFixed(1)} `;
    }
    const yOne = yOfGrad(1.0);
    const probeEval = evalCsgSdf(sim.probePt, scene);

    return e(
      "div",
      { style: { display: "flex", flexDirection: "column", gap: 8 } },
      e(
        "div",
        { style: { fontSize: 11, fontWeight: 600, color: PALETTE.sub } },
        "1D Slice: SDF φ(s) & Gradient Norm ||∇φ||"
      ),
      e(
        "svg",
        {
          viewBox: `0 0 ${W} ${H}`,
          style: {
            width: "100%",
            height: "auto",
            background: "#f8fafc",
            borderRadius: 8,
            border: "1px solid #e2e8f0"
          }
        },
        e("line", {
          x1: padL,
          y1: yOne,
          x2: padL + pw,
          y2: yOne,
          stroke: PALETTE.green,
          strokeDasharray: "4 2",
          strokeWidth: "1.2"
        }),
        e("path", { d: dPhi, fill: "none", stroke: PALETTE.blue, strokeWidth: "1.8" }),
        e("path", { d: dGrad, fill: "none", stroke: PALETTE.red, strokeWidth: "1.8" }),
        ...[1.5, 0, -1.5].map((phiTick) =>
          e(
            "text",
            {
              key: `phi-${phiTick}`,
              x: padL - 4,
              y: yOfPhi(phiTick) + 3,
              textAnchor: "end",
              fontSize: "8",
              fill: PALETTE.blue,
              fontFamily: "ui-monospace, monospace"
            },
            phiTick > 0 ? "+1.5" : phiTick === 0 ? "0" : "-1.5"
          )
        ),
        ...[1.5, 1.0, 0].map((gTick) =>
          e(
            "text",
            {
              key: `grad-${gTick}`,
              x: padL + pw + 4,
              y: yOfGrad(gTick) + 3,
              textAnchor: "start",
              fontSize: "8",
              fill: PALETTE.red,
              fontFamily: "ui-monospace, monospace"
            },
            gTick === 0 ? "0" : gTick.toFixed(1)
          )
        ),
        e(
          "text",
          { x: padL + 2, y: yOne - 3, fontSize: "8", fill: PALETTE.green, fontFamily: "monospace" },
          "Eikonal ||∇φ||=1"
        ),
        e(
          "text",
          { x: padL, y: H - 5, fontSize: "8", fill: "#64748b", fontFamily: "monospace" },
          "Circle → Blend → Box"
        )
      ),
      e(
        "div",
        {
          style: {
            display: "grid",
            gridTemplateColumns: "1fr 1fr",
            gap: 6,
            fontSize: 11,
            fontFamily: "monospace"
          }
        },
        e(
          "div",
          { style: { padding: "6px 8px", borderRadius: 8, background: "#f8fafc", border: "1px solid #e2e8f0" } },
          e("div", { style: { fontSize: 10, color: PALETTE.sub } }, "Probe φ(q)"),
          e("div", { style: { fontWeight: 700, color: PALETTE.blue } }, probeEval.phi.toFixed(3))
        ),
        e(
          "div",
          { style: { padding: "6px 8px", borderRadius: 8, background: "#f8fafc", border: "1px solid #e2e8f0" } },
          e("div", { style: { fontSize: 10, color: PALETTE.sub } }, "||∇φ(q)||"),
          e(
            "div",
            {
              style: {
                fontWeight: 700,
                color: probeEval.eikonalViolation > 0.05 ? PALETTE.red : PALETTE.green
              }
            },
            probeEval.gradNorm.toFixed(3)
          )
        )
      )
    );
  }

  if (mode === "airfoil") {
    const thickNow = getEffectiveThick(sim, params);
    const W = 272;
    const H = 118;
    const padL = 30;
    const padR = 10;
    const padT = 12;
    const padB = 20;
    const pw = W - padL - padR;
    const ph = H - padT - padB;

    let dKnn = "";
    let dTopo = "";
    const tSamples = [0.02, 0.03, 0.04, 0.055, 0.075, 0.1, 0.13, 0.16];
    tSamples.forEach((tv, idx) => {
      const r = runThinAirfoilNormalRepair({
        thickness: tv,
        camber: sim.airfoilCamber,
        nChordSamples: 16,
        seed: 2026
      });
      const sx = padL + ((tv - 0.02) / 0.14) * pw;
      const yKnn = padT + (1 - r.knnAccuracy) * ph;
      const yTopo = padT + (1 - r.topoAccuracy) * ph;
      dKnn += `${idx === 0 ? "M" : "L"}${sx.toFixed(1)},${yKnn.toFixed(1)} `;
      dTopo += `${idx === 0 ? "M" : "L"}${sx.toFixed(1)},${yTopo.toFixed(1)} `;
    });

    const curX = padL + clamp((thickNow - 0.02) / 0.14, 0, 1) * pw;
    const curRes = getAirfoilRepair(sim, params);

    return e(
      "div",
      { style: { display: "flex", flexDirection: "column", gap: 8 } },
      e(
        "div",
        { style: { fontSize: 11, fontWeight: 600, color: PALETTE.sub } },
        "Side-Faithful Accuracy vs Thickness t/c"
      ),
      e(
        "svg",
        {
          viewBox: `0 0 ${W} ${H}`,
          style: {
            width: "100%",
            height: "auto",
            background: "#f8fafc",
            borderRadius: 8,
            border: "1px solid #e2e8f0"
          }
        },
        e("path", { d: dTopo, fill: "none", stroke: PALETTE.green, strokeWidth: "2.2" }),
        e("path", { d: dKnn, fill: "none", stroke: PALETTE.red, strokeWidth: "2.0" }),
        e("line", {
          x1: curX,
          y1: padT,
          x2: curX,
          y2: padT + ph,
          stroke: PALETTE.blue,
          strokeDasharray: "3 2",
          strokeWidth: "1.2"
        }),
        e("text", { x: 4, y: padT + 8, fontSize: "8", fill: "#64748b", fontFamily: "monospace" }, "100%"),
        e("text", { x: 4, y: padT + ph, fontSize: "8", fill: "#64748b", fontFamily: "monospace" }, "0%"),
        e("text", { x: padL, y: H - 5, fontSize: "8", fill: "#64748b", fontFamily: "monospace" }, "t/c=0.02 (thin)"),
        e("text", { x: padL + pw - 52, y: H - 5, fontSize: "8", fill: "#64748b", fontFamily: "monospace" }, "t/c=0.16")
      ),
      e(
        "div",
        { style: { fontSize: 11, fontFamily: "monospace", color: PALETTE.ink } },
        `Euclidean k-NN: ${(curRes.knnAccuracy * 100).toFixed(0)}% (${curRes.gapJumps} gap jumps) · Mesh-Adjacency BFS: 100%`
      )
    );
  }

  // SIMP Compliance History SVG + Step Controls
  syncSimpParams(sim, params);
  const hist = sim.simpState.complianceHistory;
  const W = 272;
  const H = 110;
  const padL = 32;
  const padR = 10;
  const padT = 10;
  const padB = 20;
  const pw = W - padL - padR;
  const ph = H - padT - padB;

  const maxC = Math.max(1e-3, ...hist);
  const minC = Math.max(0, Math.min(...hist) * 0.9);
  const spanC = Math.max(1e-3, maxC - minC);
  let dPath = "";
  hist.forEach((cVal, i) => {
    const sx = padL + (hist.length > 1 ? (i / (hist.length - 1)) * pw : 0);
    const sy = padT + (1 - (cVal - minC) / spanC) * ph;
    dPath += `${i === 0 ? "M" : "L"}${sx.toFixed(1)},${sy.toFixed(1)} `;
  });

  const volFrac = clamp(Number(params.volFrac ?? 0.45), 0.2, 0.7);
  const useFilter = Boolean(params.useFilter ?? true);

  return e(
    "div",
    { style: { display: "flex", flexDirection: "column", gap: 8 } },
    e(
      "div",
      { style: { fontSize: 11, fontWeight: 600, color: PALETTE.sub } },
      `Q4 SIMP Compliance History (iter ${sim.simpState.iteration})`
    ),
    e(
      "svg",
      {
        viewBox: `0 0 ${W} ${H}`,
        style: {
          width: "100%",
          height: "auto",
          background: "#f8fafc",
          borderRadius: 8,
          border: "1px solid #e2e8f0"
        }
      },
      e("path", { d: dPath, fill: "none", stroke: PALETTE.blue, strokeWidth: "2" }),
      e("text", { x: 3, y: padT + 8, fontSize: "8", fill: "#64748b", fontFamily: "monospace" }, maxC.toFixed(0)),
      e("text", { x: 3, y: padT + ph, fontSize: "8", fill: "#64748b", fontFamily: "monospace" }, minC.toFixed(0)),
      e("text", { x: padL, y: H - 5, fontSize: "8", fill: "#64748b", fontFamily: "monospace" }, `c = ${sim.simpState.compliance.toFixed(1)} · Vf=${sim.simpState.volumeFraction.toFixed(2)}`)
    ),
    e(
      "div",
      { style: { display: "flex", gap: 6 } },
      e(
        "button",
        {
          type: "button",
          onClick: () => {
            stepSimpIteration(sim.simpState, {
              volFrac,
              penaltyP: 3.0,
              filterEnabled: useFilter,
              rMin: 1.5,
              loadYNorm: sim.loadYNorm,
              loadAngleDeg: sim.loadAngleDeg
            });
            bump?.();
          },
          style: {
            flex: 1,
            padding: "5px 8px",
            borderRadius: 6,
            border: `1px solid ${PALETTE.blue}`,
            background: "#eff6ff",
            color: PALETTE.blue,
            fontSize: 11,
            fontWeight: 700,
            cursor: "pointer"
          }
        },
        "Step +1 OC"
      ),
      e(
        "button",
        {
          type: "button",
          onClick: () => {
            sim.simpState = initSimpState(18, 9, volFrac);
            sim.simpState.checkerboardIndex = computeCheckerboardIndex(
              sim.simpState.densities,
              18,
              9
            );
            bump?.();
          },
          style: {
            flex: 1,
            padding: "5px 8px",
            borderRadius: 6,
            border: "1px solid #cbd5e1",
            background: "#ffffff",
            color: PALETTE.ink,
            fontSize: 11,
            fontWeight: 600,
            cursor: "pointer"
          }
        },
        "Reset ρ = Vf"
      )
    )
  );
};

// ============================================================================
// Lab 2.4 Definition
// ============================================================================

export const lab24SdfEikonalSimp: LabDefinition<SdfEikonalSimpSim> = {
  slug: "sdf-eikonal-levelset-simp",
  code: "2.4",
  pillarId: "pillar2",
  title: "SDF Eikonal Fields, Airfoil Normals & SIMP FEM",
  shortTitle: "SDF & SIMP FEM",
  subtitle:
    "Smooth-min CSG Eikonal breaks, thin-airfoil topology-faithful normal repair, and live 18×9 Q4 plane-stress SIMP topology optimization.",
  tags: ["Physics Theory", "Foundational", "ML Architecture"],
  previewKind: "simp",
  controlsSummary: "Lab View · Blend k · Airfoil t/c · Vol Fraction Vf · Cone Filter",
  landmarkPapers: ["bendsoe2003", "hughes2000fem", "jacobson2013", "occt", "barill2018"],
  hasTransport: true,
  defaultParams: {
    mode: "csg",
    sminMethod: "poly",
    blendK: 0.24,
    airfoilThick: 0.042,
    volFrac: 0.45,
    useFilter: true
  },
  controls: [
    {
      kind: "segment",
      key: "mode",
      label: "Lab View",
      options: [
        { value: "csg", label: "CSG Eikonal" },
        { value: "airfoil", label: "Normal Repair" },
        { value: "simp", label: "Q4 SIMP FEM" }
      ]
    },
    {
      kind: "segment",
      key: "sminMethod",
      label: "CSG Union Law",
      options: [
        { value: "hard", label: "Hard min" },
        { value: "poly", label: "Poly smin" },
        { value: "lse", label: "LSE smin" }
      ],
      visibleWhen: (p) => String(p.mode ?? "csg") === "csg"
    },
    {
      kind: "slider",
      key: "blendK",
      label: "Smooth-Min Blend k",
      min: 0.0,
      max: 0.52,
      step: 0.02,
      visibleWhen: (p) =>
        String(p.mode ?? "csg") === "csg" && String(p.sminMethod ?? "poly") !== "hard"
    },
    {
      kind: "slider",
      key: "airfoilThick",
      label: "Airfoil Thickness t/c",
      min: 0.02,
      max: 0.15,
      step: 0.005,
      visibleWhen: (p) => String(p.mode ?? "csg") === "airfoil"
    },
    {
      kind: "slider",
      key: "volFrac",
      label: "Target Volume Vf",
      min: 0.25,
      max: 0.65,
      step: 0.05,
      visibleWhen: (p) => String(p.mode ?? "csg") === "simp"
    },
    {
      kind: "toggle",
      key: "useFilter",
      label: "Cone Sensitivity Filter r_min",
      onLabel: "Filter ON (r=1.5)",
      offLabel: "Filter OFF",
      visibleWhen: (p) => String(p.mode ?? "csg") === "simp"
    }
  ],
  presets: [
    {
      id: "csg-smin-break",
      label: "CSG Smooth-Min Eikonal Break",
      description: "Polynomial smooth-min fillets the CSG union while breaking ||∇φ|| = 1 across the blend zone.",
      params: { mode: "csg", sminMethod: "poly", blendK: 0.28 }
    },
    {
      id: "csg-hard-min",
      label: "Exact Hard-Min CSG",
      description: "Hard union preserves ||∇φ|| = 1 everywhere outside primitive centers and the medial axis.",
      params: { mode: "csg", sminMethod: "hard", blendK: 0.0 }
    },
    {
      id: "airfoil-thin-trap",
      label: "Thin-Airfoil Normal Trap",
      description: "At t/c = 0.036, Euclidean k-NN jumps the thin trailing gap and flips normals backward.",
      params: { mode: "airfoil", airfoilThick: 0.036 }
    },
    {
      id: "simp-clean-truss",
      label: "Q4 SIMP Truss (Filter ON)",
      description: "18×9 plane-stress cantilever with cone filter r_min=1.5 yields clean diagonal ribs.",
      params: { mode: "simp", volFrac: 0.45, useFilter: true }
    },
    {
      id: "simp-checkerboard",
      label: "SIMP Checkerboard (Filter OFF)",
      description: "Disabling the sensitivity filter exposes classic Q4 single-node hinge checkerboarding.",
      params: { mode: "simp", volFrac: 0.45, useFilter: false }
    }
  ],
  introPages: [
    {
      id: "intro-0-overview",
      kicker: "Big Picture",
      title: "Overview: SDF & SIMP FEM",
      body: "Designing a lightweight turbine mount poses three interlocking geometric puzzles: measuring exact distance to curved walls, pointing surface normals outward on paper-thin skins, and placing metal strictly along real load paths. In this lab, you will explore all three tools, see how subtle mathematical shortcuts break each one, and test the exact fixes.",
      callout: "Smooth-min CSG Eikonal breaks, thin-airfoil topology-faithful normal repair, and live 18×9 Q4 plane-stress SIMP topology optimization.",
      camera: { scale: 1.01 }
    },
    {
      id: "intro-1-problem",
      kicker: "Implicit & Structural Geometry",
      title: "Why Engineering Geometry Needs Valid Fields and Clean Trusses",
      body: "Instead of storing only static triangles, engineers often encode shapes as smooth scalar fields: a distance field $\\phi(x)$ measuring how far point $x$ sits from the wall $\\partial\\Omega$, or a density field $\\rho(x) \\in [0, 1]$ deciding where metal belongs. Small breaks in those fields corrupt collision clearance, flip pressure loads backward, or spawn unbuildable checkerboard trusses.\n\nLook at the canvas right now to meet our first implicit solid, a circle joined with a rounded box. Blue fills the interior ($\\phi < 0$), soft green tints exterior air ($\\phi > 0$), solid black traces the surface ($\\phi = 0$), and dashed contours trace constant-distance offset shells. Next, we state the single slope rule that keeps every distance map metrically exact.",
      callout: "Exact distance fields, side-faithful skin normals, and filtered finite-element layouts work together across solid modeling.",
      presetPatch: {
        mode: "csg",
        sminMethod: "hard",
        blendK: 0.0
      },
      visibleLayers: ["csg"],
      focusHandles: [],
      hudIndices: [0, 1],
      autoPlay: false,
      camera: { scale: 1.14, nx: 0.50, ny: 0.48 }
    },
    {
      id: "intro-2-sdf-eikonal",
      kicker: "Implicit Geometry",
      title: "Signed Distance Fields, Offsets, and the Eikonal Rule",
      body: "Slide 1 united a circle and a rounded box without a single triangle. How does that field measure true distance? Assign every point $x$ its shortest straight-line distance to the wall $\\partial\\Omega$, negative inside metal (blue, $\\phi < 0$), zero right on the black wall ($\\phi = 0$), and positive in open air (green, $\\phi > 0$). That map is a **Signed Distance Field (SDF)**, and the dashed curves show $\\phi = \\pm 0.16$ offset shells.\n\nEvery exact SDF obeys one crisp rule almost everywhere: if you step `1` meter straight away from the wall, your distance value must grow by exactly `1` meter. In calculus, that unit-slope condition is the **Eikonal equation**:\n\n$\\|\\nabla\\phi(x)\\|_2 = 1$\n\nWhy do we care? **Sphere-tracing** ray marchers leap forward by the safe step size $\\phi(x)$. Gut-check the two failure limits: if $\\|\\nabla\\phi\\| > 1$, rays overshoot and tunnel through walls; if $\\|\\nabla\\phi\\| < 1$, rays crawl too slowly and moving fronts $\\phi_t + v_n\\|\\nabla\\phi\\| = 0$ move at the wrong speed. Hard union $\\phi = \\min(d_1, d_2)$ keeps $\\|\\nabla\\phi\\| = 1$ everywhere except right along the sharp **medial axis** where $d_1 = d_2$. Next, we see what breaks when we round that sharp crease.",
      callout: "Blue marks interior ($\\phi < 0$), soft green marks exterior ($\\phi > 0$), dashed lines trace $\\pm 0.16$ offset shells, and solid black marks $\\phi = 0$.",
      presetPatch: {
        mode: "csg",
        sminMethod: "hard",
        blendK: 0.0
      },
      visibleLayers: ["csg", "legend"],
      focusHandles: [],
      hudIndices: [0, 1, 3],
      autoPlay: false,
      camera: { scale: 1.0, nx: 0.50, ny: 0.50 }
    },
    {
      id: "intro-3-smin-tradeoff",
      kicker: "Smooth CSG Blending",
      title: "Hard Min vs Poly Smooth-Min vs Log-Sum-Exp",
      body: "Slide 2 showed that hard union $\\min(d_1, d_2)$ keeps exact unit slope, yet it leaves a sharp $C^0$ crease where the circle meets the box. To round that seam into a smooth $C^1$ fillet, engineers replace `min` with a **smooth minimum**. **Polynomial smooth-min** (`Poly smin`) blends only inside a band $|d_1 - d_2| < k$ using weight $h = \\operatorname{clamp}(0.5 + (d_2 - d_1)/(2k), 0, 1)$, while **Log-Sum-Exp** (`LSE smin`) blends globally with softmax weights.\n\nDifferentiating either blend gives a weighted average of the two primitive unit normals:\n\n$\\nabla\\phi = h\\nabla d_1 + (1 - h)\\nabla d_2$\n\nDo a quick gut check on two opposing unit arrows: average $(+1, 0)$ and $(-1, 0)$ with $h = 0.5$, and you get `(0, 0)`, length zero! Whenever $\\nabla d_1$ and $\\nabla d_2$ point in different directions, averaging them shrinks $\\|\\nabla\\phi\\|$ strictly below `1`, lighting up the red **Eikonal violation** glow on screen. That glow is a **geometric formulation artifact** that requires **redistancing** back to $\\|\\nabla\\phi\\| = 1$ before sphere tracing or boundary PDE solves. Next, we jump from continuous gradients to discrete normals on thin wings.",
      callout: "Red glow marks where convexly averaging non-parallel primitive normals shrinks $\\|\\nabla\\phi\\|$ strictly below $1$.",
      manimVideo: {
        src: "manim/lab24_sdf_smin_eikonal_3d.mp4",
        caption: "Plotting the 3D height surface z = φ(x, y) reveals why hard union keeps constant 45° unit slope (‖∇φ‖ = 1) while smooth-min blending flattens the medial crease into a dome (‖∇φ‖ < 1)."
      },
      presetPatch: {
        mode: "csg",
        sminMethod: "poly",
        blendK: 0.28
      },
      visibleLayers: ["csg", "legend"],
      focusHandles: [],
      hudIndices: [0, 1, 3],
      autoPlay: false,
      camera: { scale: 1.0, nx: 0.50, ny: 0.50 }
    },
    {
      id: "intro-4-thin-airfoil",
      kicker: "Surface Normals",
      title: "Why Thin Wings Trick Nearest-Neighbor Normals",
      body: "Slide 3 tracked continuous gradients of smooth implicit unions. On discrete meshes of thin airplane wings or stamped sheet metal, solvers need consistent outward **unit surface normals** $\\hat{n}$ so integrating pressure lift $\\mathbf{F} = -\\oint p\\,\\hat{n}\\,dS$ never flips force signs backward.\n\nCheck two lengths near the thin trailing tail: **chord** $c$ is nose-to-tail length, orange $t$ is the hollow vertical gap between upper and lower skins (giving **thickness ratio** $t/c$), and blue $\\Delta s$ is the spacing between neighboring vertices along the same skin.\n\nCompare the two panels on screen. A real wing never swaps its top and bottom walls, yet the top panel shows a **point-cloud proximity artifact**: whenever hollow gap $t$ is narrower than along-skin spacing $\\Delta s$ ($t < \\Delta s$), straight-line **Euclidean k-NN** jumps straight across the empty core (red dashed lines) and copies an inverted normal from the opposite skin! The bottom panel fixes this completely with **Mesh-Adjacency BFS**, walking connected B-Rep edges along each skin at `100%` accuracy. Next, we move from boundary orientation to discovering optimal load-bearing structures.",
      callout: "Red dashed lines mark cross-gap jumps in Euclidean k-NN where $t < \\Delta s$; green arrows in Mesh-Adjacency BFS stay 100% outward.",
      presetPatch: {
        mode: "airfoil",
        airfoilThick: 0.036
      },
      visibleLayers: ["airfoil"],
      focusHandles: [],
      hudIndices: [0, 1],
      autoPlay: false,
      camera: { scale: 1.0, nx: 0.50, ny: 0.50 }
    },
    {
      id: "intro-5-simp-penalty",
      kicker: "Topology Optimization",
      title: "SIMP Penalization and Unfiltered Q4 Checkerboards",
      body: "Slides 1 through 4 ensured valid distance fields and skin normals. Now picture carving a lightweight bracket out of a clamped metal plate pulled at its right edge by force $f$. We slice the plate into an `18 x 9` grid of 4-node square finite elements (`Q4`, `190` nodes, `380` displacement unknowns $u$ solving $K(\\rho)u = f$) and ask where to put metal using `45%` of the plate's volume ($V_f = 0.45$) to minimize **compliance** $c = f^T u$ (flexibility; lower means stiffer).\n\nIf you assign each cell a gray density $\\rho_e \\in [0, 1]$ with linear stiffness, the solver smears gray mush everywhere. To push densities toward crisp `0` (void) or `1` (solid), **SIMP (Solid Isotropic Material with Penalization)** raises density to power $p = 3$:\n\n$E_e(\\rho_e) = E_{\\min} + \\rho_e^p (E_0 - E_{\\min})$ (with void floor $E_{\\min} = 10^{-9}E_0$).\n\nGut-check $\\rho_e = 0.5$: a half-gray cell pays `50%` of the mass budget for only $0.5^3 = 12.5\\%$ stiffness, so the optimizer hates gray! Yet look at the alternating black-and-white squares forming on screen without filtering: real blocks touching only at razor-sharp corners would collapse immediately, but bilinear Q4 elements suffer a **numerical corner-hinge shear-locking artifact** that makes checkerboards look artificially rigid. Next, we filter them out.",
      callout: "Alternating black-and-white squares meet only at single corner nodes, a numerical stiffness illusion in unfiltered Q4 FEM.",
      presetPatch: {
        mode: "simp",
        volFrac: 0.45,
        useFilter: false
      },
      visibleLayers: ["simp"],
      focusHandles: [],
      hudIndices: [0, 2],
      autoPlay: true,
      camera: { scale: 1.08, nx: 0.50, ny: 0.48 }
    },
    {
      id: "intro-6-simp-filter",
      kicker: "Filtered Truss Design",
      title: "Cone Sensitivity Filtering and Optimality Criteria",
      body: "Slide 5 exposed the Q4 checkerboard discretization artifact. How do we forbid `1-0-1-0` corner hinges and enforce a real manufacturable strut width? Instead of letting each cell update in isolation, we blur its sensitivity across its local neighborhood inside radius $r_{\\min} = 1.5$ elements using tapering cone weights $w(x_i) = \\max(0, r_{\\min} - \\|x_i - x_e\\|_2)$.\n\nEach cell's raw self-adjoint sensitivity is $\\partial c / \\partial \\rho_e = -p\\rho_e^{p-1}(E_0 - E_{\\min})u_e^T k_0 u_e$ (always negative: adding metal always lowers flexibility). Averaging it with this **cone sensitivity filter** couples adjacent cells so isolated checkerboards vanish immediately.\n\nWatch the canvas now: clean dark diagonal ribs emerge to carry tension and compression from tip force $F$ back to the clamped left wall, while white void clears unloaded metal. At each step, the **Optimality Criteria (OC)** update bisects Lagrange multiplier $\\lambda > 0$ to hit target volume $V_f$, while the bottom sparkline tracks compliance $f^T u$ falling smoothly. Next, you will put all three views to the test directly.",
      callout: "Dark solid ribs carry tension and compression back to the clamped left edge; white void clears out unloaded weight.",
      presetPatch: {
        mode: "simp",
        volFrac: 0.45,
        useFilter: true
      },
      visibleLayers: ["simp", "sparkline"],
      focusHandles: [],
      hudIndices: [0, 2],
      autoPlay: true,
      camera: { scale: 1.0, nx: 0.50, ny: 0.50 }
    }
  ],
  steps: [
    {
      id: "csg-eikonal",
      title: "CSG Hard-Min vs Smooth-Min Eikonal Break",
      body: "On screen right now, the circle-and-box union starts under **Hard min**. It keeps exact unit slope $\\|\\nabla\\phi(q)\\| = 1.000$ at the probe with zero red violation zones, at the cost of a sharp crease where the two shapes meet.\n\nA geometry engineer argues that replacing hard union with a smooth-min fillet must still yield an exact Signed Distance Field ($\\|\\nabla\\phi\\| = 1$) everywhere, because both input shapes individually obey $\\|\\nabla d_1\\| = \\|\\nabla d_2\\| = 1$.\n\nFalsify that claim on the live union by forming a wide smooth fillet that exposes a clear red Eikonal slope breakdown (and optionally drag probe $q$ or either primitive to inspect the 1D gradient slice).",
      tryPrompt:
        "Falsify the exact-SDF claim by creating a smooth CSG fillet wide enough to expose a vivid red Eikonal slope violation across the blend zone.",
      presetPatch: { mode: "csg", sminMethod: "hard", blendK: 0.08 },
      visibleControls: ["sminMethod", "blendK"],
      visibleLayers: ["csg"],
      focusHandles: ["probe", "circle", "box"],
      hudIndices: [0, 1, 2, 3],
      usesClock: false,
      resetSimOnEnter: true,
      camera: { scale: 1.12, nx: 0.50, ny: 0.48 },
      goal: {
        prompt: "Falsify unit-slope preservation by creating a smooth CSG fillet wide enough to trigger a strong red Eikonal breakdown",
        hint: "When two unit gradients $\\nabla d_1$ and $\\nabla d_2$ meet at an angle inside a smooth union, what happens to $\\|h\\nabla d_1 + (1 - h)\\nabla d_2\\|$ as you enable smooth blending and widen the transition band $k$?",
        check: (_sim, params) =>
          String(params.sminMethod ?? "hard") !== "hard" && Number(params.blendK ?? 0) >= 0.22,
        progressText: (sim, params) => {
          const method = String(params.sminMethod ?? "hard");
          const k = Number(params.blendK ?? 0);
          const probe = evalCsgSdf(sim.probePt, getCsgScene(sim, params));
          return `Union: ${method} · Blend k = ${k.toFixed(2)} · Probe ||∇φ(q)|| = ${probe.gradNorm.toFixed(2)}`;
        },
        insight:
          "Averaging opposing primitive gradients inside a smooth-min blend band strictly drops $\\|\\nabla\\phi\\|$ below $1$, breaking unit-step ray marching."
      },
      whyExplanation:
        "You just refuted the claim that smooth-min preserves exact signed distance. Differentiating either `Poly smin` or `LSE smin` yields $\\nabla\\phi = h\\nabla d_1 + (1 - h)\\nabla d_2$. By the triangle inequality, averaging two non-parallel unit vectors strictly shrinks length to $\\sqrt{h^2 + (1 - h)^2 + 2h(1 - h)\\nabla d_1\\cdot\\nabla d_2} < 1$ across the blend zone (dropping all the way to `0` where normals oppose).\n\nThe engineering tradeoff is smoothness versus metric accuracy: `Poly smin` confines the violation to $|d_1 - d_2| < k$ while `LSE smin` perturbs distances globally, and both need redistancing before exact sphere tracing.",
      takeaway:
        "Smooth-min CSG creates $C^1$ fillets at the cost of convexly averaging opposing normals so $\\|\\nabla\\phi\\| < 1$, requiring redistancing for exact distance queries.",
      formalization: {
        label: "Smooth-Min Eikonal Breakdown",
        formula:
          "\\operatorname{smin}_k(d_1, d_2) = d_2 + (d_1 - d_2)h - k\\,h(1-h), \\quad \\operatorname{LSE}_{\\beta} = -\\frac{1}{\\beta}\\ln(e^{-\\beta d_1} + e^{-\\beta d_2})",
        note: "Here $h = \\operatorname{clamp}(0.5 + (d_2 - d_1)/(2k), 0, 1)$ turns blending on only inside $|d_1 - d_2| < k$, whereas LSE blends globally. Convex averaging yields $\\|\\nabla\\phi\\| < 1$, requiring redistancing.",
        citations: ["jacobson2013", "barill2018"]
      }
    },
    {
      id: "thin-airfoil-normals",
      title: "Thin-Airfoil Normal Flip vs Coedge BFS",
      bridgePages: [
        {
          id: "bridge-csg-to-airfoil",
          kicker: "Concept Bridge",
          title: "From Continuous Field Gradients to Thin Mesh Normals",
          body: "Step 1 showed how smooth blending shrinks continuous SDF gradients $\\nabla\\phi$. Now we switch to a discrete surface mesh wrapped around a thin airplane wing, where every panel needs a consistent outward normal $\\hat{n}$ before pressure integration or structural loads can run.\n\nWatch the two length brackets near the trailing tail: blue $\\Delta s$ measures spacing between adjacent samples along the same skin, while orange $t$ measures the hollow gap between upper and lower skins. Compare Euclidean $k$-NN (top) against Mesh-Adjacency BFS (bottom). Next, vary airfoil thickness to pinpoint the exact failure threshold.",
          callout: "Compare red flipped arrows in Euclidean k-NN (top) against outward green arrows in Mesh-Adjacency BFS (bottom).",
          presetPatch: { mode: "airfoil", airfoilThick: 0.036 },
          visibleLayers: ["airfoil"],
          focusHandles: [],
          hudIndices: [0, 1],
          autoPlay: false,
          camera: { scale: 1.0, nx: 0.50, ny: 0.50 }
        }
      ],
      body: "On screen right now, the thin airfoil starts at thickness ratio $t/c = 0.036$. Red dashed jump lines and inverted normals appear along the trailing edge in the top Euclidean $k$-NN panel, while the bottom Mesh-Adjacency BFS panel stays `100%` outward.\n\nA meshing engineer assumes those flipped trailing-edge normals come purely from high local curvature rather than cross-gap spacing.\n\nExplore varying airfoil thickness across thin and thick regimes while comparing orange gap $t$ against blue along-skin spacing $\\Delta s$ and tracking the side-faithful accuracy curve, then diagnose the exact threshold in the Concept Check.",
      tryPrompt:
        "Sweep airfoil thickness across thin and thick regimes to test whether normal flips track curvature or the t vs Δs proximity crossover, then answer the Concept Check.",
      presetPatch: { mode: "airfoil", airfoilThick: 0.036 },
      visibleControls: ["airfoilThick"],
      visibleLayers: ["airfoil"],
      focusHandles: ["thick", "probeElem"],
      hudIndices: [0, 1, 2, 3],
      usesClock: false,
      resetSimOnEnter: true,
      camera: { scale: 1.0, nx: 0.50, ny: 0.50 },
      microCheck: {
        question:
          "On a thin turbine blade trailing edge with along-skin vertex spacing $\\Delta s = 3.0\\text{ mm}$ and hollow cross-gap thickness $t = 1.2\\text{ mm}$, Euclidean $k$-NN flips normals inward while Mesh-Adjacency BFS stays `100%` outward. A colleague claims refining along-skin spacing to $\\Delta s = 0.5\\text{ mm}$ will not help Euclidean $k$-NN because the blade is still `1.2 mm` thin. What is wrong with their claim?",
        options: [
          "Nothing is wrong: Euclidean $k$-NN always flips whenever thickness is under `2 mm` regardless of $\\Delta s$.",
          "Euclidean $k$-NN jumps across the gap specifically when $t < \\Delta s$; refining along-skin spacing to $\\Delta s = 0.5\\text{ mm} < t = 1.2\\text{ mm}$ restores the nearest neighbor to the same skin, though Mesh-Adjacency BFS avoids cross-gap jumps at any $\\Delta s$ without expensive oversampling.",
          "Refining $\\Delta s$ makes $k$-NN worse because smaller $\\Delta s$ shrinks the blade's physical thickness $t$.",
          "Mesh-Adjacency BFS fails whenever $\\Delta s < t$ because manifold edge lengths shrink below $t$."
        ],
        correctIndex: 1,
        hint: "Compare ambient cross-gap distance $t = 1.2\\text{ mm}$ against along-skin neighbor distance $\\Delta s$ before and after refining $\\Delta s$ to $0.5\\text{ mm}$?",
        explanation:
          "Cross-gap jumps occur precisely when ambient distance $t$ across the hollow core is shorter than geodesic neighbor spacing $\\Delta s$ along the same skin ($t < \\Delta s$). Refining $\\Delta s$ below $t$ fixes $k$-NN locally at massive mesh-count cost, whereas Mesh-Adjacency BFS uses explicit edge/Coedge topology and stays `100%` side-faithful at coarse resolution."
      },
      whyExplanation:
        "You just pinpointed the dimensionless crossover $t / \\Delta s < 1$ governing thin-wall normal inversion. Euclidean $k$-NN compares straight-line distances through empty space, so whenever hollow wall thickness $t$ falls below along-skin spacing $\\Delta s$, the opposite skin lies strictly closer than the next neighbor on the same wall.\n\nWalking explicit B-Rep Coedge or mesh-adjacency links eliminates cross-gap jumps at any coarse spacing without forcing expensive oversampling along razor-thin trailing edges.",
      takeaway:
        "Euclidean k-NN jumps thin shells whenever $t < \\Delta s$, whereas topological Coedge BFS stays side-faithful at any coarse mesh spacing.",
      formalization: {
        label: "Topological Coedge Orientation vs k-NN",
        formula:
          "t_{\\text{wall}} < \\Delta s \\implies \\arg\\min_{j \\ne i}\\|x_i - x_j\\|_2 \\text{ crosses interior gap}",
        note: "OpenCASCADE B-Rep loops track explicit vertex-edge incidence (Mesh-Adjacency BFS), propagating coherent outward normals along each skin.",
        citations: ["occt", "jacobson2013"]
      }
    },
    {
      id: "q4-fem-simp",
      title: "18×9 Q4 SIMP Unfiltered Checkerboarding",
      bridgePages: [
        {
          id: "bridge-airfoil-to-simp",
          kicker: "Concept Bridge",
          title: "From Valid Shape Boundaries to Discovering Optimal Load Paths",
          body: "Steps 1 and 2 ensured our implicit fields and thin surface normals are metrically and topologically valid. Now we switch to the **Q4 SIMP FEM** view to discover an optimal load-bearing structure inside an `18 x 9` clamped cantilever plate pulled by tip force $F$.\n\nEach square cell is a 4-node bilinear finite element (`Q4`) integrated by exact `2 x 2` Gauss quadrature into an `8 x 8` stiffness matrix $k_0$, with cubic SIMP stiffness $E_e = E_{\\min} + \\rho_e^3(E_0 - E_{\\min})$ and self-adjoint sensitivity $\\partial c / \\partial \\rho_e = -3\\rho_e^2(E_0 - E_{\\min})u_e^T k_0 u_e$. With spatial filtering OFF, watch what pattern emerges as the solver drives compliance $f^T u$ downward.",
          callout: "With spatial filtering OFF, watch alternating black-and-white cells emerge as the Q4 solver minimizes compliance.",
          presetPatch: { mode: "simp", useFilter: false, volFrac: 0.45 },
          visibleLayers: ["simp"],
          focusHandles: [],
          hudIndices: [0, 2],
          autoPlay: true,
          camera: { scale: 1.08, nx: 0.50, ny: 0.48 }
        }
      ],
      body: "On screen right now, the unfiltered `18 x 9` bilinear Q4 cantilever plate carries orange tip force $F$ (draggable vertically and in angle to redirect load paths). As compliance $f^T u$ drops, the plate rapidly settles into alternating black-and-white `1-0-1-0` checkerboard zones.\n\nSeeing compliance fall lower with checkerboards than with smooth struts, a student claims that diagonally touching square blocks must form a genuinely superior physical metamaterial lattice.\n\nInspect the rising Checkerboard HUD index and the corner-only contacts between solid squares, then test that claim in the Concept Check.",
      tryPrompt:
        "Inspect the unfiltered Q4 checkerboard pattern and rising checkerboard index (and optionally drag Load F to redirect load paths), then test the student's claim in the Concept Check.",
      presetPatch: { mode: "simp", useFilter: false, volFrac: 0.45 },
      visibleControls: ["useFilter", "volFrac"],
      visibleLayers: ["simp"],
      focusHandles: ["loadTip", "loadAngle"],
      hudIndices: [0, 1, 2, 3],
      usesClock: true,
      autoPlay: true,
      resetSimOnEnter: true,
      camera: { scale: 1.12, nx: 0.50, ny: 0.46 },
      microCheck: {
        question:
          "On an unfiltered `18 x 9` Q4 plane-stress SIMP mesh, alternating `1-0-1-0` black-and-white checkerboards achieve a *lower* numerical compliance $f^T u$ than a smooth filtered truss at the same `45%` volume. Why should an engineer reject that lower-compliance checkerboard design?",
        options: [
          "Because bilinear Q4 shape functions artificially lock shear across single-node corner hinges, making an unbuildable corner-touching pattern look stiff numerically even though it would collapse in real continuum mechanics.",
          "Because the SIMP cubic penalty $\\rho_e^3$ drives element stiffness $E_e$ negative inside alternating cells.",
          "Because Optimality Criteria bisection ignores the `45%` volume constraint whenever filtering is disabled.",
          "Because checkerboards have strictly zero stiffness in bilinear Q4 elements, so compliance actually diverges to infinity."
        ],
        correctIndex: 0,
        hint: "In real metal, how much bending or shear moment can a zero-area corner point transmit versus what bilinear Q4 edge interpolation enforces across a shared node?",
        explanation:
          "In real continuum mechanics, solid squares touching only at zero-width corner points act as unstable pin hinges that collapse under shear. Bilinear Q4 elements impose linear displacement continuity along edges, artificially over-predicting shear stiffness across diagonal corner contacts and letting the optimizer exploit a pure finite-element discretization artifact."
      },
      whyExplanation:
        "You just separated a finite-element discretization artifact from real structural physics. Bilinear Q4 elements suffer shear locking across diagonal single-node contacts, awarding artificially low numerical compliance to `1-0-1-0` checkerboards that have zero load-bearing area at their corners in physical reality.\n\nSuppressing this numerical illusion requires either sensitivity or density filtering, or higher-order elements (such as Q8/Q9) paired with an explicit length-scale constraint.",
      takeaway:
        "Unfiltered Q4 SIMP achieves artificially low numerical compliance by exploiting bilinear corner-hinge shear locking rather than genuine continuum stiffness.",
      formalization: {
        label: "SIMP Compliance & Adjoint Sensitivity",
        formula:
          "E_e(\\rho_e) = E_{\\min} + \\rho_e^p (E_0 - E_{\\min}), \\quad \\frac{\\partial c}{\\partial \\rho_e} = -p\\rho_e^{p-1}(E_0 - E_{\\min})\\,u_e^T k_0 u_e",
        note: "Exact $2\\times 2$ Gauss quadrature yields an $8\\times 8$ stiffness matrix $k_0$ with 3 zero rigid-body modes and 5 positive deformation modes.",
        citations: ["bendsoe2003", "hughes2000fem"]
      }
    },
    {
      id: "checkerboard-filter",
      title: "Cone-Filtered Diagonal Truss Optimization",
      bridgePages: [
        {
          id: "bridge-checker-to-filter",
          kicker: "Concept Bridge",
          title: "Reading the Live Compliance Sparkline and OC Updates",
          body: "Step 3 exposed unfiltered Q4 checkerboards. Enabling the **cone sensitivity filter** replaces each cell's gradient with a distance-weighted average inside radius $r_{\\min} = 1.5$ using weights $w(x_i) = \\max(0, r_{\\min} - \\|x_i - x_e\\|_2)$, erasing single-node hinges and enforcing a minimum strut width.\n\nLook at the **compliance sparkline** just revealed below the cantilever: vertical height tracks total compliance $c = f^T u$ (flexibility, where lower means stiffer) across Optimality Criteria (`OC`) iterations on the horizontal axis. Next, keep the cone filter active and test how material volume fraction $V_f$ governs the physical stiffness-versus-weight tradeoff.",
          callout: "Watch compliance drop monotonically along the sparkline as clean diagonal ribs settle into stiff equilibrium.",
          presetPatch: { mode: "simp", useFilter: true, volFrac: 0.45 },
          visibleLayers: ["simp", "sparkline"],
          focusHandles: [],
          hudIndices: [0, 2],
          autoPlay: true,
          camera: { scale: 1.0, nx: 0.50, ny: 0.50 }
        }
      ],
      body: "On screen right now, cone sensitivity filtering (`Filter ON`) carves clean diagonal struts at baseline volume fraction $V_f = 0.45$, leaving `55%` of the plate as empty white void while the bottom sparkline tracks compliance $f^T u$ dropping to equilibrium.\n\nA designer notes that over half the plate is already empty and predicts that cutting the allowed material budget significantly leaner will barely raise tip compliance, because the solver will simply trim idle material.\n\nKeeping sensitivity filtering active so checkerboards stay suppressed, test a decisively leaner or heavier material budget away from `0.45` to measure how strut thickness and compliance $f^T u$ actually respond.",
      tryPrompt:
        "Keeping sensitivity filtering active, test a decisively leaner or heavier material volume budget away from 0.45 to measure the true compliance-versus-mass tradeoff.",
      presetPatch: { mode: "simp", useFilter: true, volFrac: 0.45 },
      visibleControls: ["volFrac", "useFilter"],
      visibleLayers: ["simp", "sparkline"],
      focusHandles: ["loadTip", "loadAngle"],
      hudIndices: [0, 1, 2, 3],
      usesClock: true,
      autoPlay: true,
      resetSimOnEnter: true,
      camera: { scale: 1.0, nx: 0.50, ny: 0.50 },
      goal: {
        prompt: "Keep cone sensitivity filtering active and explore a significantly leaner or heavier volume fraction to measure how compliance fᵀu trades against weight",
        hint: "With the cone filter staying ON to block checkerboards, how does shifting allowed material budget $V_f$ well below or above `0.45` alter diagonal strut thickness and equilibrium compliance $f^T u$?",
        check: (_sim, params) => {
          const vf = Number(params.volFrac ?? 0.45);
          return Boolean(params.useFilter) && (vf <= 0.35 || vf >= 0.55);
        },
        progressText: (sim, params) =>
          `Filter ${Boolean(params.useFilter) ? "ON" : "OFF (enable filter)"} · Volume Vf = ${Number(params.volFrac ?? 0.45).toFixed(2)} · Compliance fᵀu = ${sim.simpState.compliance.toFixed(1)}`,
        insight:
          "Filtering enforces a minimum member thickness while lower $V_f$ forces leaner trusses at higher compliance $f^T u$."
      },
      whyExplanation:
        "You just measured the real physical stiffness-versus-mass Pareto curve on a filtered finite-element truss. Once the `55%` unloaded void is already cleared at $V_f = 0.45$, tightening $V_f$ further forces the solver to thin active tension and compression diagonals, raising elastic tip deflection $u$ and compliance $c = f^T u$. Raising $V_f$ thickens those ribs and stiffens the beam.\n\nThe tradeoff of cone filtering is a narrow gray transition band of width $\\approx r_{\\min}$ along rib edges, which production workflows sharpen via Heaviside projection before CAD export.",
      takeaway:
        "Cone sensitivity filtering enforces a manufacturable length scale $r_{\\min}$ and reveals the true physical tradeoff between material volume $V_f$ and compliance $f^T u$.",
      formalization: {
        label: "Cone Sensitivity Filter & OC Update",
        formula:
          "\\widehat{\\frac{\\partial c}{\\partial \\rho_e}} = \\frac{\\sum_{i \\in \\mathcal{N}_e} w(x_i)\\,\\rho_i\\,\\frac{\\partial c}{\\partial \\rho_i}}{\\rho_e\\sum_{i \\in \\mathcal{N}_e} w(x_i)}, \\quad \\rho_e^{\\text{new}} = \\rho_e\\sqrt{\\frac{-\\widehat{\\partial c / \\partial \\rho_e}}{\\lambda\\, v_e}}",
        note: "Cone filtering imposes a mesh-independent length scale $r_{\\min}$, producing smooth trusses ready for fast winding-number CAD export.",
        citations: ["bendsoe2003", "barill2018"]
      }
    }
  ],
  masteryQuiz: [
    {
      id: "lab24-q1-eikonal-break",
      title: "Quantitative Eikonal Drop at a 90° Smooth-Min Seam",
      question:
        "At the midpoint ($h = 0.5$) of a polynomial smooth-min fillet where the circle's outward unit normal $\\nabla d_1$ and the box's outward unit normal $\\nabla d_2$ meet perpendicularly ($\\nabla d_1 \\cdot \\nabla d_2 = 0$), what is the exact gradient magnitude $\\|\\nabla\\phi\\|_2$?",
      options: [
        "$\\|\\nabla\\phi\\|_2 = 1.000$, because both primitive normals have unit length.",
        "$\\|\\nabla\\phi\\|_2 = \\sqrt{0.5^2 + 0.5^2} = \\sqrt{2}/2 \\approx 0.707 < 1$, breaking the Eikonal equation.",
        "$\\|\\nabla\\phi\\|_2 = 0.000$, because orthogonal vectors cancel completely.",
        "$\\|\\nabla\\phi\\|_2 = \\sqrt{2} \\approx 1.414 > 1$, causing ray-marching overshoot."
      ],
      correctIndex: 1,
      hint: "Substitute $h = 0.5$ and $\\nabla d_1 \\cdot \\nabla d_2 = 0$ into $\\|h\\nabla d_1 + (1 - h)\\nabla d_2\\| = \\sqrt{h^2 + (1 - h)^2 + 2h(1 - h)\\nabla d_1\\cdot\\nabla d_2}$?",
      explanation:
        "With $h = 0.5$ and orthogonal unit normals ($\\nabla d_1 \\cdot \\nabla d_2 = 0$), $\\|\\nabla\\phi\\| = \\sqrt{0.25 + 0.25} = 1/\\sqrt{2} \\approx 0.707$. Smooth-min convexly averages primitive normals, so $\\|\\nabla\\phi\\|$ drops strictly below `1` wherever $\\nabla d_1 \\neq \\nabla d_2$ (reaching `0` only if normals directly oppose at $180^\\circ$).",
      presetPatch: { mode: "csg", sminMethod: "poly", blendK: 0.28 },
      visibleLayers: ["csg"],
      hudIndices: [0, 1]
    },
    {
      id: "lab24-q2-raymarch-consequence",
      title: "Sphere-Tracing Behavior When ||∇φ|| < 1 vs ||∇φ|| > 1",
      question:
        "Suppose a sphere-tracing ray marcher advances each step by distance $\\Delta s = \\phi(x)$. How does its behavior differ in a smooth-min blend zone where $\\|\\nabla\\phi\\| = 0.5 < 1$ versus an unnormalized implicit field where $\\|\\nabla\\phi\\| = 2.0 > 1$?",
      options: [
        "Both regimes overshoot straight through the solid boundary equally.",
        "When $\\|\\nabla\\phi\\| = 0.5$, steps overshoot through the wall; when $\\|\\nabla\\phi\\| = 2.0$, steps converge safely but slowly.",
        "When $\\|\\nabla\\phi\\| = 0.5$, $\\phi(x)$ underestimates true distance so sphere tracing stays conservative yet stalls in tiny steps; when $\\|\\nabla\\phi\\| = 2.0$, $\\phi(x)$ overestimates distance and rays can tunnel straight through thin walls.",
        "Neither regime affects sphere tracing as long as the zero contour $\\phi = 0$ is smooth."
      ],
      correctIndex: 2,
      hint: "If true wall distance is $d$, how does $\\phi(x) \\approx \\|\\nabla\\phi\\|\\,d$ compare to $d$ when $\\|\\nabla\\phi\\| < 1$ versus $\\|\\nabla\\phi\\| > 1$?",
      explanation:
        "By the mean value theorem, a field with $\\|\\nabla\\phi\\| < 1$ underestimates Euclidean wall distance ($\\phi < d$), keeping sphere tracing safe from tunneling at the cost of sluggish convergence. Conversely, $\\|\\nabla\\phi\\| > 1$ overestimates clearance ($\\phi > d$), letting rays step past $\\phi = 0$ and tunnel through thin shells.",
      presetPatch: { mode: "csg", sminMethod: "lse", blendK: 0.34 },
      visibleLayers: ["csg"],
      hudIndices: [0, 2]
    },
    {
      id: "lab24-q3-thin-wall-condition",
      title: "Thin-Shell Crossover Between Ambient and Geodesic Proximity",
      question:
        "A hollow wing skin has chordwise sample spacing $\\Delta s = 4.0\\text{ mm}$ along each surface. Moving toward the tapered trailing edge, upper-to-lower wall thickness $t$ narrows from $8.0\\text{ mm}$ down to $1.5\\text{ mm}$. At what point does Euclidean $k$-NN begin flipping normals, and how does Mesh-Adjacency BFS behave across the same taper?",
      options: [
        "Euclidean $k$-NN flips immediately at $t = 8.0\\text{ mm}$ because any hollow wing breaks $k$-NN.",
        "Both Euclidean $k$-NN and Mesh-Adjacency BFS fail once $t$ drops below $4.0\\text{ mm}$.",
        "Euclidean $k$-NN stays accurate down to $t = 1.5\\text{ mm}$ because $t > 0$, while Mesh-Adjacency BFS flips at the trailing tip.",
        "Euclidean $k$-NN begins jumping across the hollow core as soon as $t < \\Delta s = 4.0\\text{ mm}$, whereas Mesh-Adjacency BFS follows connected surface edges and stays `100%` outward all the way to $1.5\\text{ mm}$."
      ],
      correctIndex: 3,
      hint: "At what thickness $t$ does the straight-line distance to the opposite skin become shorter than the along-skin step $\\Delta s = 4.0\\text{ mm}$?",
      explanation:
        "Ambient Euclidean proximity selects a neighbor on the opposing wall as soon as cross-gap thickness $t$ falls below along-skin spacing $\\Delta s$ (`4.0 mm`). Mesh-Adjacency BFS traverses explicit surface connectivity rather than ambient $\\mathbb{R}^2$ distance, staying `100%` side-faithful regardless of how thin $t$ gets.",
      presetPatch: { mode: "airfoil", airfoilThick: 0.032 },
      visibleLayers: ["airfoil"],
      hudIndices: [0, 1]
    },
    {
      id: "lab24-q4-simp-penalty",
      title: "Quantitative Stiffness-to-Mass Efficiency Under SIMP p = 3",
      question:
        "Under SIMP interpolation $E_e(\\rho_e) = E_{\\min} + \\rho_e^p(E_0 - E_{\\min})$ with $p = 3$ (ignoring tiny $E_{\\min}$), compare two designs using the exact same total mass: one solid element ($\\rho = 1.0$) plus one void element ($\\rho = 0.0$), versus two half-density gray elements ($\\rho = 0.5$ each). How does the combined stiffness compare?",
      options: [
        "The solid-plus-void pair delivers total stiffness $1.0\\,E_0$, whereas the two gray elements deliver only $2 \\times 0.5^3 E_0 = 0.25\\,E_0$ (`4x` worse stiffness for the exact same mass), driving SIMP toward crisp `0/1` struts.",
        "Both designs deliver identical combined stiffness $1.0\\,E_0$, because total mass $\\sum \\rho_e = 1.0$ is unchanged.",
        "The two gray elements deliver `2x` more stiffness because stress is spread across twice as many cells.",
        "With $p = 3$, the void element carries negative stiffness that cancels half the solid element."
      ],
      correctIndex: 0,
      hint: "Compute $1^3 + 0^3$ versus $0.5^3 + 0.5^3$ for equal total density $\\rho_1 + \\rho_2 = 1.0$?",
      explanation:
        "For equal mass ($\\rho_1 + \\rho_2 = 1$), concentrating mass into one solid cell gives $1^3 + 0^3 = 1.0\\,E_0$ of stiffness, while splitting it into two gray cells gives $0.5^3 + 0.5^3 = 0.25\\,E_0$. That `4x` stiffness penalty makes intermediate gray densities uneconomical and steers Optimality Criteria cleanly to discrete `0/1` ribs.",
      presetPatch: { mode: "simp", volFrac: 0.45, useFilter: true },
      visibleLayers: ["simp", "sparkline"],
      hudIndices: [0, 2]
    },
    {
      id: "lab24-q5-compliance-volume",
      title: "Linking Cone Filtering, Mesh Refinement, and Volume Tradeoffs",
      question:
        "Why does cone sensitivity filtering with fixed physical radius $r_{\\min}$ simultaneously eliminate Q4 checkerboards AND prevent topology optimization from splintering into infinitely fine micro-struts as you refine the finite-element mesh?",
      options: [
        "Because cone filtering locks target volume fraction $V_f$ at `0.50` across every mesh resolution.",
        "Because averaging sensitivities within physical radius $r_{\\min}$ suppresses high-frequency `1-0-1-0` modes and imposes a mesh-independent minimum member length scale, making the continuum problem well-posed.",
        "Because cone filtering increases the SIMP exponent $p$ automatically from $3$ to $9$ on finer meshes.",
        "Because cone filtering replaces Q4 stiffness matrices with exact signed distance fields."
      ],
      correctIndex: 1,
      hint: "What spatial frequency does averaging over a fixed physical radius $r_{\\min}$ damp out, whether the grid has `18 x 9` or `180 x 90` elements?",
      explanation:
        "Without a length-scale filter, refining a continuum mesh always allows finer micro-ribs that lower compliance slightly further, so no mesh-independent optimal shape exists. Fixing a physical cone radius $r_{\\min}$ damps grid-scale checkerboards and sets a consistent minimum strut thickness across all mesh resolutions.",
      presetPatch: { mode: "simp", volFrac: 0.30, useFilter: true },
      visibleLayers: ["simp", "sparkline"],
      hudIndices: [0, 2]
    }
  ],
  diveDeeper: [
    {
      id: "dd-24-intro-1",
      slideIds: ["intro-0-overview", "intro-1-problem"],
      title: "Bridging Explicit B-Rep Kernels, Implicit SDFs & Density Fields",
      category: "systems",
      formula: "\\Omega = \\{x \\in \\mathbb{R}^d : \\phi(x) < 0\\}, \\qquad \\partial\\Omega = \\{x : \\phi(x) = 0\\}, \\qquad \\rho : \\Omega_{\\text{box}} \\to [0, 1]",
      markdown:
        "Production mechanical design pipelines unify three complementary geometric representations: explicit B-Rep NURBS solids [@occt] for exact CNC toolpaths, implicit Signed Distance Fields $\\phi(x)$ for robust Booleans and collision clearance, and voxel/FEM density fields $\\rho(x)$ [@bendsoe2003] for topology discovery. Each representation has a characteristic failure mode (trimmed-face cracks in B-Rep, Eikonal drift in blended SDFs, and checkerboards in density FEM), requiring rigorous mathematical guards at every handoff.",
      citations: ["occt", "bendsoe2003"]
    },
    {
      id: "dd-24-intro-2",
      slideId: "intro-2-sdf-eikonal",
      title: "Viscosity Solutions of the Eikonal PDE & Medial Axis Singularities",
      category: "theory",
      formula: "\\|\\nabla\\phi(x)\\|_2 = 1 \\quad \\text{a.e.}, \\qquad \\frac{\\partial\\phi}{\\partial t} + v_n \\|\\nabla\\phi\\| = 0",
      markdown:
        "By Rademacher's theorem, the true signed distance function to any compact boundary $\\partial\\Omega$ is `1`-Lipschitz and is the unique Crandall-Lions viscosity solution to the nonlinear Eikonal PDE $\\|\\nabla\\phi\\|_2 = 1$ with $\\phi|_{\\partial\\Omega} = 0$. Differentiability fails strictly on the **medial axis** (skeleton points equidistant from two or more boundary points, where $\\nabla\\phi$ jumps discontinuously). Hard union $\\min(d_1, d_2)$ preserves the viscosity solution everywhere off the medial axis, keeping exact offset shells and safe sphere-tracing steps [@jacobson2013].",
      citations: ["jacobson2013"]
    },
    {
      id: "dd-24-intro-3",
      slideId: "intro-3-smin-tradeoff",
      title: "Exact Gradient Norm Derivation for Polynomial vs Log-Sum-Exp Smooth-Min",
      category: "theory",
      formula: "\\nabla\\operatorname{smin}_k(d_1, d_2) = h\\nabla d_1 + (1-h)\\nabla d_2, \\qquad \\|\\nabla\\operatorname{smin}_k\\| = \\sqrt{h^2 + (1-h)^2 + 2h(1-h)\\cos\\theta}",
      markdown:
        "Differentiating polynomial smooth-min $\\operatorname{smin}_k(d_1, d_2) = d_2 + (d_1 - d_2)h - kh(1-h)$ with $h = \\operatorname{clamp}(0.5 + (d_2 - d_1)/(2k), 0, 1)$ produces exact cancellation of the $\\nabla h$ terms, leaving $\\nabla\\operatorname{smin}_k = h\\nabla d_1 + (1 - h)\\nabla d_2$. At the seam midpoint ($h = 0.5$), $\\|\\nabla\\phi\\| = \\cos(\\theta/2)$ where $\\theta$ is the angle between primitive normals, dropping to $0$ when normals oppose ($\\theta = \\pi$). Unlike `Poly smin`, `LSE` softmax weights never hit exact `0` or `1`, perturbing distance globally and incurring floating-point overflow unless stabilized via log-sum-exp shifting [@jacobson2013; @barill2018].",
      citations: ["jacobson2013", "barill2018"]
    },
    {
      id: "dd-24-intro-4",
      slideId: "intro-4-thin-airfoil",
      title: "Local Feature Size, Reach & Ambient vs Geodesic Proximity on Thin Shells",
      category: "systems",
      formula: "d_{\\text{Euclid}}(x_{\\text{top}}, x_{\\text{bot}}) = t \\ll \\Delta s = d_{\\text{manifold}}(x_i, x_{i+1}), \\qquad \\tau(\\partial\\Omega) = \\text{reach}",
      markdown:
        "In computational geometry, the **local feature size** (or reach $\\tau$) of a smooth surface is the distance to its medial axis; on a thin airfoil skin of thickness $t$, the interior medial axis sits at distance $t/2$ from both walls. Point-cloud normal propagation via Euclidean $k$-NN minimum spanning trees provably fails unless sample spacing obeys $\\Delta s < t$ (requiring huge vertex counts along sharp trailing edges). Walking explicit OpenCASCADE Coedge adjacency [@occt] respects manifold geodesics directly and eliminates cross-gap flips at any resolution [@jacobson2013].",
      citations: ["occt", "jacobson2013"]
    },
    {
      id: "dd-24-intro-5",
      slideId: "intro-5-simp-penalty",
      title: "Hashin-Shtrikman Microstructure Realizability & Non-Convexity of SIMP",
      category: "theory",
      formula: "E_e(\\rho_e) = E_{\\min} + \\rho_e^p (E_0 - E_{\\min}), \\qquad p \\ge \\max\\!\\left(\\frac{2}{1-\\nu}, \\frac{4}{1+\\nu}\\right)",
      markdown:
        "Bendsøe and Sigmund [@bendsoe2003] proved that SIMP power-law stiffness corresponds to physically realizable two-phase composite microstructures if and only if exponent $p$ satisfies the Hashin-Shtrikman bound (for Poisson's ratio $\\nu = 0.3$ in 2D plane stress, $p \\ge 3$ suffices). Subtlety: while $p = 1$ yields a convex variable-thickness-sheet problem with a unique global optimum, raising $p = 3$ makes compliance minimization non-convex with multiple local optima, which is why industrial workflows often use continuation ($p = 1 \\to 3$) and set $E_{\\min} = 10^{-9}E_0$ to prevent singular stiffness matrices [@hughes2000fem].",
      citations: ["bendsoe2003", "hughes2000fem"]
    },
    {
      id: "dd-24-intro-6",
      slideId: "intro-6-simp-filter",
      title: "Continuum Ill-Posedness, Sensitivity vs Density Filters & Heaviside Projection",
      category: "theory",
      formula: "w(x_i) = \\max\\!\\big(0,\\; r_{\\min} - \\|x_i - x_e\\|_2\\big), \\qquad \\bar{\\rho}_e = \\frac{\\tanh(\\beta\\eta) + \\tanh(\\beta(\\tilde{\\rho}_e - \\eta))}{\\tanh(\\beta\\eta) + \\tanh(\\beta(1 - \\eta))}",
      markdown:
        "Unfiltered compliance minimization lacks a solution in the continuum limit because inserting infinitely fine rank-2 laminate microstructures strictly lowers compliance on every mesh refinement [@bendsoe2003]. Sensitivity filtering restores mesh independence and kills Q4 checkerboards, though it is technically a heuristic modification of the gradient rather than the exact derivative of a filtered objective; density filtering paired with smooth Heaviside projection ($\\beta \\to \\infty$) preserves exact adjoint consistency while sharpening blurred gray boundary rims into crisp `0/1` manufacturable struts.",
      citations: ["bendsoe2003"]
    },
    {
      id: "dd-24-step-1",
      slideId: "csg-eikonal",
      title: "Hyperbolic Sussman Redistancing vs Fast Marching Eikonal Solvers",
      category: "theory",
      formula: "\\frac{\\partial\\phi}{\\partial\\tau} + S(\\phi_0)\\big(\\|\\nabla\\phi\\|_2 - 1\\big) = 0, \\qquad S(\\phi_0) = \\frac{\\phi_0}{\\sqrt{\\phi_0^2 + \\Delta x^2}}",
      markdown:
        "To restore $\\|\\nabla\\phi\\| = 1$ after smooth-min CSG without shifting the zero surface $\\phi = 0$, engineers evolve Sussman's hyperbolic redistancing PDE in pseudo-time $\\tau$ using high-order upwind WENO schemes, or solve the Eikonal equation directly in $O(N \\log N)$ via Dijkstra-like Fast Marching. Subtlety: naive finite-difference redistancing slowly drifts the zero iso-surface over many iterations, causing volume loss in moving-interface simulations unless anchored by sub-cell interface constraints or fast winding-number trees [@jacobson2013; @barill2018].",
      citations: ["jacobson2013", "barill2018"]
    },
    {
      id: "dd-24-bridge-2",
      slideId: "bridge-csg-to-airfoil",
      title: "Boundary Flux Conservation & Pressure Traction Errors From Flipped Normals",
      category: "systems",
      formula: "\\mathbf{F}_{\\text{pressure}} = -\\oint_{\\partial\\Omega} p\\,\\hat{n}\\,dS, \\qquad \\oint_{\\partial\\Omega} \\hat{n}\\,dS = \\mathbf{0}",
      markdown:
        "By the divergence theorem, integrating a uniform ambient pressure $p_0$ over any closed, consistently oriented surface must yield identically zero net force ($-p_0 \\oint \\hat{n}\\,dS = \\mathbf{0}$). If Euclidean $k$-NN flips even a small patch of trailing-edge normals $\\hat{n} \\to -\\hat{n}$, that surface integral becomes nonzero under uniform pressure, injecting phantom aerodynamic thrust or drag and reversing Neumann traction loads in coupled fluid-structure FEM solves [@occt; @hughes2000fem].",
      citations: ["occt", "hughes2000fem"]
    },
    {
      id: "dd-24-step-2",
      slideId: "thin-airfoil-normals",
      title: "Linear-Time Coedge BFS Orientation & Non-Manifold Edge Handling",
      category: "systems",
      formula: "\\text{Coedge}(f_1, e) = -\\text{Coedge}(f_2, e) \\implies \\text{consistent } \\hat{n}_{f_1}, \\hat{n}_{f_2}",
      markdown:
        "In an OpenCASCADE manifold B-Rep [@occt], every interior seam edge $e$ connects exactly two faces whose Coedges must traverse $e$ in opposite directions for consistent outward normals. Seeding one known exterior face (e.g., an extreme bounding-box vertex) and running Breadth-First Search over face-edge adjacency orients every connected shell in $O(|F| + |E|)$ time with zero dependence on ambient thickness $t$. When industrial meshes contain non-manifold T-junctions or disconnected floating shells, combining Coedge BFS per component with Generalized Winding Numbers [@jacobson2013] establishes global outward sign.",
      citations: ["occt", "jacobson2013"]
    },
    {
      id: "dd-24-bridge-3",
      slideId: "bridge-airfoil-to-simp",
      title: "Exact 2×2 Gauss Quadrature, Spectral Structure & Hourglass Modes in Q4 FEM",
      category: "theory",
      formula: "k_0 = \\int_{-1}^1 \\int_{-1}^1 B(\\xi,\\eta)^T D\\, B(\\xi,\\eta)\\, |J|\\, d\\xi\\, d\\eta = \\sum_{a,b=1}^2 w_a w_b\\, B^T D B\\, |J|",
      markdown:
        "Integrating the 4-node bilinear isoparametric quad (`Q4`) with full $2\\times 2$ Gauss quadrature [@hughes2000fem] integrates quadratic strain-energy polynomials exactly, yielding an $8\\times 8$ symmetric positive semidefinite stiffness matrix $k_0$ whose spectrum has `3` zero eigenvalues (two translations plus in-plane rotation) and `5` strictly positive deformation modes. Using cheap `1 x 1` reduced integration instead drops rank to `3`, introducing two spurious zero-energy **hourglass modes** that destroy stability unless explicitly stabilized.",
      citations: ["hughes2000fem"]
    },
    {
      id: "dd-24-step-3",
      slideId: "q4-fem-simp",
      title: "Self-Adjoint Compliance Sensitivity & Bilinear Q4 Checkerboard Locking",
      category: "theory",
      formula: "\\frac{\\partial c}{\\partial \\rho_e} = -u^T \\frac{\\partial K}{\\partial \\rho_e} u = -p\\rho_e^{p-1}(E_0 - E_{\\min})\\,u_e^T k_0 u_e \\le 0",
      markdown:
        "Differentiating $c = f^T u$ subject to $K(\\rho)u = f$ introduces adjoint $\\psi$ solving $K^T \\psi = f$; because elastic stiffness $K$ is symmetric ($K^T = K$), $\\psi = u$ immediately (**self-adjointness**), giving exact sensitivities across all elements with zero extra linear solves [@bendsoe2003]. On bilinear `Q4` meshes, however, linear edge interpolation prevents solid squares touching at a single corner node from rotating freely past one another, artificially locking shear and making `1-0-1-0` checkerboards score lower numerical compliance than any physically buildable truss [@hughes2000fem].",
      citations: ["bendsoe2003", "hughes2000fem"]
    },
    {
      id: "dd-24-bridge-4",
      slideId: "bridge-checker-to-filter",
      title: "KKT Derivation of Optimality Criteria & Dual Lagrange Multiplier Bisection",
      category: "theory",
      formula: "B_e = \\frac{-\\widehat{\\partial c / \\partial \\rho_e}}{\\lambda\\, v_e}, \\qquad \\rho_e^{\\text{new}} = \\operatorname{clamp}\\!\\big(\\rho_e B_e^{\\eta},\\; \\max(\\rho_{\\min}, \\rho_e - m),\\; \\min(1, \\rho_e + m)\\big)",
      markdown:
        "Forming the Lagrangian $\\mathcal{L}(\\rho, \\lambda) = c(\\rho) + \\lambda(\\sum_e v_e \\rho_e - V_f V_{\\text{tot}})$ yields stationarity condition $B_e = (-\\partial c/\\partial\\rho_e)/(\\lambda v_e) = 1$ on active intermediate cells ($0 < \\rho_e < 1$) [@bendsoe2003]. The Optimality Criteria fixed-point update multiplies $\\rho_e$ by $B_e^\\eta$ (damping $\\eta = 0.5$ prevents oscillation; move limit $m = 0.2$ enforces trust-region stability). Because total volume $\\sum_e v_e \\rho_e^{\\text{new}}(\\lambda)$ is strictly decreasing in $\\lambda > 0$, binary bisection converges to volume feasibility $< 10^{-4}$ in ~35 microsecond evaluations.",
      citations: ["bendsoe2003"]
    },
    {
      id: "dd-24-step-4",
      slideId: "checkerboard-filter",
      title: "Voxel-to-CAD Reconstruction: Iso-Surfacing, Winding Checks & Pareto Sweeps",
      category: "systems",
      formula: "\\mathcal{T}(\\rho) = \\{x : \\tilde{\\rho}(x) \\ge 0.5\\} \\xrightarrow{\\text{Marching / GWN}} \\text{Watertight B-Rep CAD}",
      markdown:
        "Translating a converged SIMP density field back into CNC-machinable CAD requires extracting the $\\tilde{\\rho} = 0.5$ iso-surface via Marching Squares/Cubes, smoothing staircase boundaries while preserving minimum member thickness $r_{\\min}$, and auditing watertightness with Fast Winding Numbers [@barill2018] before NURBS surface fitting [@bendsoe2003]. Repeating filtered SIMP across volume targets $V_f \\in [0.25, 0.65]$ traces the structural compliance-versus-mass Pareto frontier formalized next in Lab 2.5.",
      citations: ["bendsoe2003", "barill2018"]
    }
  ],
  initSim(params): SdfEikonalSimpSim {
    const volFrac = clamp(Number(params.volFrac ?? 0.45), 0.2, 0.7);
    const sim: SdfEikonalSimpSim = {
      circleCenter: { x: -0.28, y: 0.04 },
      boxCenter: { x: 0.28, y: -0.02 },
      probePt: { x: 0.0, y: 0.24 },
      airfoilThick: Number(params.airfoilThick ?? 0.042),
      airfoilCamber: 0.075,
      probeElemRatio: 0.42,
      lastThickParam: Number(params.airfoilThick ?? 0.042),
      simpState: initSimpState(18, 9, volFrac),
      loadYNorm: 0.5,
      loadAngleDeg: -90,
      lastSimpConfigKey: "",
      simpAccum: 0,
      cachedAirfoilKey: "",
      cachedAirfoil: null
    };
    syncSimpParams(sim, params);
    return sim;
  },
  resetSim(sim, params) {
    const volFrac = clamp(Number(params.volFrac ?? 0.45), 0.2, 0.7);
    sim.circleCenter = { x: -0.28, y: 0.04 };
    sim.boxCenter = { x: 0.28, y: -0.02 };
    sim.probePt = { x: 0.0, y: 0.24 };
    sim.airfoilThick = Number(params.airfoilThick ?? 0.042);
    sim.lastThickParam = sim.airfoilThick;
    sim.probeElemRatio = 0.42;
    sim.loadYNorm = 0.5;
    sim.loadAngleDeg = -90;
    sim.lastSimpConfigKey = "";
    sim.simpState = initSimpState(18, 9, volFrac);
    syncSimpParams(sim, params);
  },
  stepSim(sim, dt, params) {
    const mode = String(params.mode ?? "csg") as Lab24Mode;
    if (mode !== "simp") return;
    syncSimpParams(sim, params);
    sim.simpAccum += dt;
    if (sim.simpAccum >= 0.14 && sim.simpState.iteration < 45) {
      sim.simpAccum = 0;
      stepSimpIteration(sim.simpState, {
        volFrac: clamp(Number(params.volFrac ?? 0.45), 0.2, 0.7),
        penaltyP: 3.0,
        filterEnabled: Boolean(params.useFilter ?? true),
        rMin: 1.5,
        loadYNorm: sim.loadYNorm,
        loadAngleDeg: sim.loadAngleDeg
      });
    }
  },
  getHud(sim, params) {
    const mode = String(params.mode ?? "csg") as Lab24Mode;
    if (mode === "csg") {
      const scene = getCsgScene(sim, params);
      const grid = evaluateCsgEikonalGrid(scene, 36, 26);
      const probe = evalCsgSdf(sim.probePt, scene);
      return [
        {
          label: "Probe ||∇φ||",
          value: probe.gradNorm.toFixed(3),
          unit: probe.eikonalViolation > 0.05 ? "EIKONAL BREAK" : "UNIT",
          tone: probe.eikonalViolation > 0.05 ? "red" : "green"
        },
        {
          label: "Mean |‖∇φ‖-1|",
          value: grid.bandMeanViolation.toFixed(3),
          tone: grid.bandMeanViolation > 0.05 ? "orange" : "green"
        },
        {
          label: "Max Violation",
          value: grid.bandMaxViolation.toFixed(3),
          tone: grid.bandMaxViolation > 0.2 ? "red" : "blue"
        },
        {
          label: "Blend k",
          value: scene.mode === "hard" ? "0.00" : scene.blendK.toFixed(2),
          unit: scene.mode.toUpperCase(),
          tone: "purple"
        }
      ];
    }

    if (mode === "airfoil") {
      const res = getAirfoilRepair(sim, params);
      return [
        {
          label: "Mesh-Adj BFS",
          value: `${(res.topoAccuracy * 100).toFixed(0)}%`,
          unit: "SIDE-FAITHFUL",
          tone: "green"
        },
        {
          label: "Euclidean k-NN",
          value: `${(res.knnAccuracy * 100).toFixed(0)}%`,
          unit: `${res.knnFlippedCount} FLIPPED`,
          tone: res.knnFlippedCount > 0 ? "red" : "green"
        },
        {
          label: "Gap Jumps",
          value: `${res.gapJumps}`,
          unit: "across skins",
          tone: res.gapJumps > 0 ? "orange" : "green"
        },
        {
          label: "Thickness t/c",
          value: res.thickness.toFixed(3),
          tone: "blue"
        }
      ];
    }

    syncSimpParams(sim, params);
    const s = sim.simpState;
    return [
      {
        label: "Compliance fᵀu",
        value: s.compliance.toFixed(2),
        tone: "blue"
      },
      {
        label: "Volume Frac",
        value: s.volumeFraction.toFixed(3),
        unit: "TARGET MET",
        tone: "green"
      },
      {
        label: "Checkerboard",
        value: s.checkerboardIndex.toFixed(3),
        unit: s.checkerboardIndex > 0.14 ? "HIGH" : "CLEAN",
        tone: s.checkerboardIndex > 0.14 ? "red" : "green"
      },
      {
        label: "Solve Time",
        value: `${s.solveTimeMs.toFixed(2)}`,
        unit: "ms (380 DOF)",
        tone: "purple"
      }
    ];
  },
  draw(ctx, safe, state) {
    const { sim, params, hoveredHandle, activeHandle } = state;
    const mode = String(params.mode ?? "csg") as Lab24Mode;

    if (mode === "csg") {
      const showLegend = hasLayer(state, "legend");
      lastCsgLegendMap.set(sim, showLegend);
      const L = computeCsgLayout(safe, showLegend);
      const scene = getCsgScene(sim, params);
      const grid = evaluateCsgEikonalGrid(scene, 56, 38, {
        xMin: -1.25,
        xMax: 1.25,
        yMin: -0.82,
        yMax: 0.82
      });

      drawPanelFrame(
        ctx,
        L.topFrame.x,
        L.topFrame.y,
        L.topFrame.w,
        L.topFrame.h,
        L.topFrame.w < 420
          ? "CSG SDF & Eikonal |‖∇φ‖ − 1|"
          : "Smooth-Min CSG Signed Distance Field & Eikonal Violation |‖∇φ‖ − 1|",
        scene.mode === "hard"
          ? "HARD MIN (EXACT EIKONAL)"
          : `${scene.mode.toUpperCase()} SMIN (k=${scene.blendK.toFixed(2)})`,
        scene.mode === "hard" ? PALETTE.green : PALETTE.orange
      );

      ctx.save();
      ctx.beginPath();
      ctx.rect(L.arena.x, L.arena.y, L.arena.w, L.arena.h);
      ctx.clip();

      // Render Eikonal violation + interior field
      const cw = L.arena.w / grid.nx;
      const ch = L.arena.h / grid.ny;
      for (let iy = 0; iy < grid.ny; iy++) {
        for (let ix = 0; ix < grid.nx; ix++) {
          const gIdx = (grid.ny - 1 - iy) * grid.nx + ix;
          const phi = grid.phi[gIdx];
          const viol = grid.violation[gIdx];
          const sx = L.arena.x + ix * cw;
          const sy = L.arena.y + iy * ch;

          if (viol > 0.04) {
            const vAlpha = clamp(viol * 0.85, 0.06, 0.58);
            ctx.fillStyle = `rgba(227, 73, 72, ${vAlpha.toFixed(3)})`;
            ctx.fillRect(sx, sy, cw + 0.7, ch + 0.7);
          } else if (phi < 0) {
            ctx.fillStyle = "rgba(42, 120, 214, 0.16)";
            ctx.fillRect(sx, sy, cw + 0.7, ch + 0.7);
          } else {
            const band = Math.max(0, 1 - phi / 0.6);
            if (band > 0.05) {
              ctx.fillStyle = `rgba(27, 175, 122, ${(band * 0.08).toFixed(3)})`;
              ctx.fillRect(sx, sy, cw + 0.7, ch + 0.7);
            }
          }
        }
      }

      // Iso-contours (phi = 0 crisp, phi = ±0.15, ±0.30 dashed)
      const levels = [
        { lv: 0, color: PALETTE.ink, lw: 2.4, dash: [] as number[] },
        { lv: 0.16, color: "rgba(42,120,214,0.45)", lw: 1.1, dash: [4, 3] },
        { lv: -0.16, color: "rgba(42,120,214,0.45)", lw: 1.1, dash: [4, 3] }
      ];
      for (const { lv, color, lw, dash } of levels) {
        ctx.beginPath();
        ctx.strokeStyle = color;
        ctx.lineWidth = lw;
        ctx.setLineDash(dash);
        for (let iy = 0; iy < grid.ny - 1; iy++) {
          for (let ix = 0; ix < grid.nx - 1; ix++) {
            const r0 = grid.ny - 1 - iy;
            const r1 = grid.ny - 2 - iy;
            const v00 = grid.phi[r0 * grid.nx + ix] - lv;
            const v10 = grid.phi[r0 * grid.nx + ix + 1] - lv;
            const v11 = grid.phi[r1 * grid.nx + ix + 1] - lv;
            const v01 = grid.phi[r1 * grid.nx + ix] - lv;
            const x0 = L.arena.x + (ix + 0.5) * cw;
            const y0 = L.arena.y + (iy + 0.5) * ch;
            const pts: Vec2[] = [];
            const edge = (va: number, vb: number, ax: number, ay: number, bx: number, by: number) => {
              if ((va >= 0 && vb < 0) || (va < 0 && vb >= 0)) {
                const t = va / (va - vb);
                pts.push({ x: ax + t * (bx - ax), y: ay + t * (by - ay) });
              }
            };
            edge(v00, v10, x0, y0, x0 + cw, y0);
            edge(v10, v11, x0 + cw, y0, x0 + cw, y0 + ch);
            edge(v11, v01, x0 + cw, y0 + ch, x0, y0 + ch);
            edge(v01, v00, x0, y0 + ch, x0, y0);
            if (pts.length >= 2) {
              ctx.moveTo(pts[0].x, pts[0].y);
              ctx.lineTo(pts[1].x, pts[1].y);
            }
          }
        }
        ctx.stroke();
        ctx.setLineDash([]);
      }

      // Probe gradient vector ∇φ(q)
      const qScr = csgWorldToScreen(sim.probePt, L);
      const qEval = evalCsgSdf(sim.probePt, scene);
      const gLen = 44;
      drawArrow(
        ctx,
        qScr.x,
        qScr.y,
        qScr.x + qEval.gradX * gLen,
        qScr.y - qEval.gradY * gLen,
        {
          color: qEval.eikonalViolation > 0.05 ? PALETTE.red : PALETTE.green,
          lineWidth: 2.4,
          headLen: 8
        }
      );

      // Drag handles
      const c1Scr = csgWorldToScreen(sim.circleCenter, L);
      const c2Scr = csgWorldToScreen(sim.boxCenter, L);
      if (isHandleFocused(state, "circle")) {
        drawDragHandle(
          ctx,
          { id: "circle", x: c1Scr.x, y: c1Scr.y, radius: 8, label: "Circle SDF" },
          {
            hovered: hoveredHandle === "circle",
            active: activeHandle === "circle",
            accent: PALETTE.blue,
            labelOffsetY: 18,
            bounds: L.arena
          }
        );
      }
      if (isHandleFocused(state, "box")) {
        drawDragHandle(
          ctx,
          { id: "box", x: c2Scr.x, y: c2Scr.y, radius: 8, label: "Rounded Box" },
          {
            hovered: hoveredHandle === "box",
            active: activeHandle === "box",
            accent: PALETTE.purple,
            labelOffsetY: 18,
            bounds: L.arena
          }
        );
      }
      if (isHandleFocused(state, "probe")) {
        drawDragHandle(
          ctx,
          {
            id: "probe",
            x: qScr.x,
            y: qScr.y,
            radius: 8,
            label: `‖∇φ‖=${qEval.gradNorm.toFixed(2)}`
          },
          {
            hovered: hoveredHandle === "probe",
            active: activeHandle === "probe",
            accent: qEval.eikonalViolation > 0.05 ? PALETTE.red : PALETTE.green,
            labelOffsetY: -18,
            bounds: L.arena
          }
        );
      }

      ctx.restore();

      if (!showLegend) {
        return;
      }

      // Footer strip (Sandbox / legend layer)
      drawRoundedBox(ctx, L.footer.x, L.footer.y, L.footer.w, L.footer.h, 12, {
        fill: "rgba(255,255,255,0.92)",
        stroke: PALETTE.line,
        shadow: true
      });
      ctx.save();
      const narrowFoot = L.footer.w < 460;
      ctx.font = narrowFoot
        ? '600 9px Inter, ui-sans-serif, system-ui, sans-serif'
        : L.compactH
        ? '600 10px Inter, ui-sans-serif, system-ui, sans-serif'
        : '600 11px Inter, ui-sans-serif, system-ui, sans-serif';
      ctx.fillStyle = PALETTE.ink;
      ctx.textAlign = "left";
      ctx.textBaseline = "middle";
      ctx.fillText(
        narrowFoot
          ? "Blue=In (φ<0) · Green=Out · Dash=±0.16"
          : "Eikonal Legend · Blue=Inside (φ<0) · Green=Out · Dashed=±0.16",
        L.footer.x + 12,
        L.footer.y + (L.compactH ? 15 : 20),
        Math.max(120, L.footer.w - 24)
      );
      ctx.font = narrowFoot
        ? '500 8.5px ui-monospace, SFMono-Regular, Menlo, monospace'
        : L.compactH
        ? '500 9.5px ui-monospace, SFMono-Regular, Menlo, monospace'
        : '500 10.5px ui-monospace, SFMono-Regular, Menlo, monospace';
      ctx.fillStyle = PALETTE.sub;
      ctx.fillText(
        narrowFoot
          ? `Red: |‖∇φ‖−1|>0.05 · Viol ${grid.bandViolationPct.toFixed(1)}% · Max ${grid.bandMaxViolation.toFixed(2)}`
          : `Red glow = |‖∇φ‖ − 1| > 0.05 · Viol: ${grid.bandViolationPct.toFixed(1)}% · Max err: ${grid.bandMaxViolation.toFixed(3)}`,
        L.footer.x + 12,
        L.footer.y + (L.compactH ? 34 : 44),
        Math.max(120, L.footer.w - 24)
      );
      if (!L.compactH) {
        ctx.fillText(
          narrowFoot
            ? "Hard min keeps |∇φ|=1; smooth-min blurs blend zones."
            : "Hard min preserves unit gradient away from medial axis; smooth-min collapses gradient in blend zones.",
          L.footer.x + 12,
          L.footer.y + 64,
          Math.max(120, L.footer.w - 24)
        );
      }
      ctx.restore();
      return;
    }

    if (mode === "airfoil") {
      const L = computeAirfoilLayout(safe);
      const res = getAirfoilRepair(sim, params);
      const selIdx = Math.min(
        res.elements.length - 1,
        Math.max(0, Math.round(sim.probeElemRatio * (res.elements.length - 1)))
      );

      drawPanelFrame(
        ctx,
        L.topFrame.x,
        L.topFrame.y,
        L.topFrame.w,
        L.topFrame.h,
        L.topFrame.w < 440
          ? "Broken: Euclidean k-NN (Jumps Thin Gap)"
          : "Broken Baseline: Euclidean k-NN Normal Propagation (Jumps Thin Gap)",
        `${(res.knnAccuracy * 100).toFixed(0)}% FAITHFUL · ${res.gapJumps} GAP JUMPS`,
        PALETTE.red
      );
      drawPanelFrame(
        ctx,
        L.botFrame.x,
        L.botFrame.y,
        L.botFrame.w,
        L.botFrame.h,
        L.botFrame.w < 440
          ? "Topology-Aware: Mesh-Adjacency BFS"
          : "Topology-Aware: Face-Edge Mesh-Adjacency BFS",
        "100% SIDE-FAITHFUL",
        PALETTE.green
      );

      const drawAirfoilPanel = (
        inner: SafeRect,
        useTopo: boolean
      ) => {
        ctx.save();
        ctx.beginPath();
        ctx.rect(inner.x, inner.y, inner.w, inner.h);
        ctx.clip();

        // Draw cross-gap jump lines for Euclidean k-NN
        if (!useTopo) {
          for (const el of res.elements) {
            if (el.knnJumpedGap && el.knnParentId >= 0) {
              const par = res.elements[el.knnParentId];
              const a = airfoilWorldToScreen(par.mid, inner, L.chordPx);
              const b = airfoilWorldToScreen(el.mid, inner, L.chordPx);
              drawDashedLeader(ctx, a.x, a.y, b.x, b.y, PALETTE.red);
            }
          }
        }

        // Draw segments and normals
        for (const el of res.elements) {
          const a = airfoilWorldToScreen(el.p0, inner, L.chordPx);
          const b = airfoilWorldToScreen(el.p1, inner, L.chordPx);
          const m = airfoilWorldToScreen(el.mid, inner, L.chordPx);
          const n = useTopo ? el.topoNormal : el.knnNormal;
          const ok = useTopo ? el.topoCorrect : el.knnCorrect;

          ctx.beginPath();
          ctx.moveTo(a.x, a.y);
          ctx.lineTo(b.x, b.y);
          ctx.strokeStyle = ok ? PALETTE.ink : PALETTE.red;
          ctx.lineWidth = el.id === selIdx ? 3.2 : 2.1;
          ctx.stroke();

          drawArrow(ctx, m.x, m.y, m.x + n.x * 22, m.y - n.y * 22, {
            color: ok ? PALETTE.green : PALETTE.red,
            lineWidth: el.id === selIdx ? 2.4 : 1.5,
            headLen: 5.5
          });
        }

        // Draw Δs vs t bracket near the trailing edge in the top panel
        if (!useTopo && res.elements.length >= 4) {
          const upperTail = res.elements[2];
          const lowerTail = res.elements.find(
            (el) => el.side === "lower" && Math.abs(el.mid.x - upperTail.mid.x) < 0.08
          );
          const dsA = airfoilWorldToScreen(upperTail.p0, inner, L.chordPx);
          const dsB = airfoilWorldToScreen(upperTail.p1, inner, L.chordPx);
          const dsY = Math.min(dsA.y, dsB.y) - 10;
          ctx.save();
          ctx.strokeStyle = PALETTE.blue;
          ctx.lineWidth = 1.3;
          ctx.beginPath();
          ctx.moveTo(dsB.x, dsY);
          ctx.lineTo(dsA.x, dsY);
          ctx.moveTo(dsB.x, dsY - 3);
          ctx.lineTo(dsB.x, dsY + 3);
          ctx.moveTo(dsA.x, dsY - 3);
          ctx.lineTo(dsA.x, dsY + 3);
          ctx.stroke();
          ctx.font = '700 8.5px ui-monospace, SFMono-Regular, Menlo, monospace';
          ctx.fillStyle = PALETTE.blue;
          ctx.textAlign = "center";
          ctx.textBaseline = "bottom";
          ctx.fillText("Δs", 0.5 * (dsA.x + dsB.x), dsY - 2);

          if (lowerTail) {
            const tTop = airfoilWorldToScreen(upperTail.mid, inner, L.chordPx);
            const tBot = airfoilWorldToScreen(lowerTail.mid, inner, L.chordPx);
            const brX = Math.min(inner.x + inner.w - 22, Math.max(dsA.x, dsB.x) + 12);
            ctx.strokeStyle = PALETTE.orange;
            ctx.beginPath();
            ctx.moveTo(brX, tTop.y);
            ctx.lineTo(brX, tBot.y);
            ctx.moveTo(brX - 3, tTop.y);
            ctx.lineTo(brX + 3, tTop.y);
            ctx.moveTo(brX - 3, tBot.y);
            ctx.lineTo(brX + 3, tBot.y);
            ctx.stroke();
            ctx.fillStyle = PALETTE.orange;
            ctx.textAlign = "left";
            ctx.textBaseline = "middle";
            ctx.fillText("t", brX + 5, 0.5 * (tTop.y + tBot.y));
          }
          ctx.restore();
        }

        const selEl = res.elements[selIdx];
        const selScr = airfoilWorldToScreen(selEl.mid, inner, L.chordPx);
        drawPillLabel(
          ctx,
          useTopo ? "Coedge BFS OK" : selEl.knnCorrect ? "Side OK" : "FLIPPED n→-n!",
          clamp(selScr.x, inner.x + 64, inner.x + inner.w - 64),
          inner.y + 14,
          {
            color: useTopo || selEl.knnCorrect ? PALETTE.green : PALETTE.red,
            bg: useTopo || selEl.knnCorrect ? "#f0fdf4" : "#fef2f2",
            border: useTopo || selEl.knnCorrect ? "#bbf7d0" : "#fecaca",
            bounds: inner
          }
        );

        ctx.restore();
      };

      drawAirfoilPanel(L.topInner, false);
      drawAirfoilPanel(L.botInner, true);

      // Drag handles on bottom/top panels
      const thickHandleScr = airfoilWorldToScreen(
        { x: 0.0, y: res.thickness * 0.5 + sim.airfoilCamber },
        L.topInner,
        L.chordPx
      );
      const probeScr = airfoilWorldToScreen(
        res.elements[selIdx].mid,
        L.botInner,
        L.chordPx
      );
      if (isHandleFocused(state, "thick")) {
        drawDragHandle(
          ctx,
          {
            id: "thick",
            x: thickHandleScr.x,
            y: thickHandleScr.y,
            radius: 8,
            label: `t/c=${res.thickness.toFixed(3)}`
          },
          {
            hovered: hoveredHandle === "thick",
            active: activeHandle === "thick",
            accent: PALETTE.orange,
            bounds: L.topInner
          }
        );
      }
      if (isHandleFocused(state, "probeElem")) {
        drawDragHandle(
          ctx,
          {
            id: "probeElem",
            x: probeScr.x,
            y: probeScr.y,
            radius: 7.5,
            label: `Elem #${selElLabel(selIdx, res.elements[selIdx].side)}`
          },
          {
            hovered: hoveredHandle === "probeElem",
            active: activeHandle === "probeElem",
            accent: PALETTE.blue,
            labelOffsetY: 20,
            bounds: L.botInner
          }
        );
      }
      return;
    }

    // SIMP: 18x9 Q4 Plane-Stress Cantilever
    syncSimpParams(sim, params);
    const showSparkline = hasLayer(state, "sparkline");
    lastSimpSparkMap.set(sim, showSparkline);
    const L = computeSimpLayout(safe, showSparkline);
    const s = sim.simpState;
    const useFilter = Boolean(params.useFilter ?? true);

    drawPanelFrame(
      ctx,
      L.topFrame.x,
      L.topFrame.y,
      L.topFrame.w,
      L.topFrame.h,
      L.topFrame.w < 440
        ? "18×9 Q4 SIMP Cantilever (380 DOFs)"
        : "Live 18×9 Q4 Plane-Stress SIMP Cantilever Optimizer (380 DOFs)",
      useFilter ? `FILTER ON (r=1.5) · ITER ${s.iteration}` : `FILTER OFF (CHECKERBOARD) · ITER ${s.iteration}`,
      useFilter ? PALETTE.blue : PALETTE.red
    );

    const mb = L.meshBox;
    // Left clamped wall hatching
    ctx.save();
    ctx.strokeStyle = PALETTE.slate;
    ctx.lineWidth = 2.2;
    ctx.beginPath();
    ctx.moveTo(mb.x, mb.y - 6);
    ctx.lineTo(mb.x, mb.y + mb.h + 6);
    ctx.stroke();
    ctx.lineWidth = 1.1;
    for (let hy = mb.y; hy <= mb.y + mb.h; hy += 10) {
      ctx.beginPath();
      ctx.moveTo(mb.x - 10, hy + 6);
      ctx.lineTo(mb.x, hy);
      ctx.stroke();
    }

    // Render Q4 element densities
    for (let ex = 0; ex < s.nelx; ex++) {
      for (let ey = 0; ey < s.nely; ey++) {
        const rho = s.densities[ex * s.nely + ey];
        // Note: ey=0 is bottom (y=0), so screen y flips
        const sx = mb.x + ex * mb.cell;
        const sy = mb.y + (s.nely - 1 - ey) * mb.cell;
        const shade = Math.round(248 - rho * 230);
        ctx.fillStyle = `rgb(${shade}, ${shade + Math.round((1 - rho) * 2)}, ${Math.min(255, shade + 12)})`;
        ctx.fillRect(sx, sy, mb.cell + 0.4, mb.cell + 0.4);
        ctx.strokeStyle = "rgba(148, 163, 184, 0.25)";
        ctx.lineWidth = 0.6;
        ctx.strokeRect(sx, sy, mb.cell, mb.cell);
      }
    }

    // Tip load handle & vector
    const tipX = mb.x + mb.w;
    const tipY = mb.y + (1 - sim.loadYNorm) * mb.h;
    const angRad = (sim.loadAngleDeg * Math.PI) / 180;
    const fLen = 46;
    const fEndX = tipX + Math.cos(angRad) * fLen;
    const fEndY = tipY - Math.sin(angRad) * fLen;
    drawArrow(ctx, tipX, tipY, fEndX, fEndY, {
      color: PALETTE.orange,
      lineWidth: 2.6,
      headLen: 8
    });

    if (isHandleFocused(state, "loadTip")) {
      drawDragHandle(
        ctx,
        { id: "loadTip", x: tipX, y: tipY, radius: 8.5, label: "Load F" },
        {
          hovered: hoveredHandle === "loadTip",
          active: activeHandle === "loadTip",
          accent: PALETTE.orange,
          labelOffsetY: -18,
          bounds: L.arena
        }
      );
    }
    if (isHandleFocused(state, "loadAngle")) {
      drawDragHandle(
        ctx,
        { id: "loadAngle", x: fEndX, y: fEndY, radius: 7, label: `${sim.loadAngleDeg.toFixed(0)}°` },
        {
          hovered: hoveredHandle === "loadAngle",
          active: activeHandle === "loadAngle",
          accent: PALETTE.purple,
          labelOffsetY: 18,
          bounds: L.arena
        }
      );
    }
    ctx.restore();

    if (!showSparkline) {
      return;
    }

    // Footer compliance curve & checkerboard summary
    drawRoundedBox(ctx, L.footer.x, L.footer.y, L.footer.w, L.footer.h, 12, {
      fill: "rgba(255,255,255,0.92)",
      stroke: PALETTE.line,
      shadow: true
    });
    ctx.save();
    const compactFooter = L.footer.h < 84;
    ctx.font = compactFooter
      ? '600 9.5px Inter, ui-sans-serif, system-ui, sans-serif'
      : '600 11px Inter, ui-sans-serif, system-ui, sans-serif';
    ctx.fillStyle = PALETTE.ink;
    ctx.textAlign = "left";
    ctx.textBaseline = "middle";
    ctx.fillText(
      `Compliance fᵀu = ${s.compliance.toFixed(1)} · Vf = ${s.volumeFraction.toFixed(2)} · Checker = ${s.checkerboardIndex.toFixed(3)}`,
      L.footer.x + 12,
      L.footer.y + (compactFooter ? 14 : 18),
      Math.max(120, L.footer.w - 24)
    );

    // Sparkline of compliance history
    const spPadL = 34;
    const spX = L.footer.x + 12 + spPadL;
    const spY = L.footer.y + (compactFooter ? 26 : 34);
    const spW = Math.max(60, L.footer.w - 24 - spPadL);
    const spH = Math.max(18, L.footer.h - (compactFooter ? 38 : 50));
    const hist = s.complianceHistory;
    if (hist.length > 1) {
      const hMax = Math.max(1e-3, ...hist);
      const hMin = Math.min(...hist) * 0.92;
      const span = Math.max(1e-3, hMax - hMin);
      ctx.beginPath();
      hist.forEach((v, i) => {
        const px = spX + (i / (hist.length - 1)) * spW;
        const py = spY + (1 - (v - hMin) / span) * spH;
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      });
      ctx.strokeStyle = useFilter ? PALETTE.blue : PALETTE.red;
      ctx.lineWidth = 2;
      ctx.stroke();

      ctx.font = '500 8px ui-monospace, SFMono-Regular, Menlo, monospace';
      ctx.fillStyle = PALETTE.sub;
      ctx.textAlign = "right";
      ctx.textBaseline = "middle";
      const fmtC = (v: number) => (v >= 100 ? v.toFixed(0) : v.toFixed(1));
      ctx.fillText(fmtC(hMax), spX - 4, spY + 3);
      ctx.fillText(fmtC(hMin), spX - 4, spY + spH);

      ctx.font = '500 8.5px ui-monospace, SFMono-Regular, Menlo, monospace';
      ctx.fillStyle = PALETTE.mute;
      ctx.textBaseline = "alphabetic";
      ctx.textAlign = "left";
      ctx.fillText("OC iter 0", spX, L.footer.y + L.footer.h - 7);
      ctx.textAlign = "right";
      ctx.fillText(`iter ${s.iteration} (fᵀu ↓)`, spX + spW, L.footer.y + L.footer.h - 7);
    }
    ctx.restore();
  },
  getHandles(safe, state) {
    const { sim, params } = state;
    const mode = String(params.mode ?? "csg") as Lab24Mode;

    if (mode === "csg") {
      const L = computeCsgLayout(safe, hasLayer(state, "legend"));
      const c1 = csgWorldToScreen(sim.circleCenter, L);
      const c2 = csgWorldToScreen(sim.boxCenter, L);
      const q = csgWorldToScreen(sim.probePt, L);
      return [
        { id: "circle", x: c1.x, y: c1.y, radius: 9 },
        { id: "box", x: c2.x, y: c2.y, radius: 9 },
        { id: "probe", x: q.x, y: q.y, radius: 8 }
      ].filter((h) => isHandleFocused(state, h.id));
    }

    if (mode === "airfoil") {
      const L = computeAirfoilLayout(safe);
      const res = getAirfoilRepair(sim, params);
      const selIdx = Math.min(
        res.elements.length - 1,
        Math.max(0, Math.round(sim.probeElemRatio * (res.elements.length - 1)))
      );
      const thickScr = airfoilWorldToScreen(
        { x: 0.0, y: res.thickness * 0.5 + sim.airfoilCamber },
        L.topInner,
        L.chordPx
      );
      const probeScr = airfoilWorldToScreen(
        res.elements[selIdx].mid,
        L.botInner,
        L.chordPx
      );
      return [
        { id: "thick", x: thickScr.x, y: thickScr.y, radius: 8.5 },
        { id: "probeElem", x: probeScr.x, y: probeScr.y, radius: 8 }
      ].filter((h) => isHandleFocused(state, h.id));
    }

    const L = computeSimpLayout(safe, hasLayer(state, "sparkline"));
    const tipX = L.meshBox.x + L.meshBox.w;
    const tipY = L.meshBox.y + (1 - sim.loadYNorm) * L.meshBox.h;
    const angRad = (sim.loadAngleDeg * Math.PI) / 180;
    return [
      { id: "loadTip", x: tipX, y: tipY, radius: 9 },
      {
        id: "loadAngle",
        x: tipX + Math.cos(angRad) * 46,
        y: tipY - Math.sin(angRad) * 46,
        radius: 8
      }
    ].filter((h) => isHandleFocused(state, h.id));
  },
  onDrag(handleId, ctx, sim) {
    const mode = String(ctx.params.mode ?? "csg") as Lab24Mode;
    if (mode === "csg") {
      const showLegend = lastCsgLegendMap.get(sim) ?? true;
      const L = computeCsgLayout(ctx.safe, showLegend);
      const w = csgScreenToWorld(ctx.x, ctx.y, L);
      if (handleId === "circle") sim.circleCenter = w;
      else if (handleId === "box") sim.boxCenter = w;
      else if (handleId === "probe") sim.probePt = w;
      return;
    }

    if (mode === "airfoil") {
      const L = computeAirfoilLayout(ctx.safe);
      if (handleId === "thick") {
        const yScale = L.chordPx * 1.45;
        const worldY = (L.topInner.cy + 6 - ctx.y) / yScale;
        sim.airfoilThick = clamp((worldY - sim.airfoilCamber) * 2, 0.02, 0.15);
      } else if (handleId === "probeElem") {
        const xNorm = clamp((ctx.x - (L.botInner.cx - L.chordPx * 0.5)) / L.chordPx, 0, 1);
        sim.probeElemRatio = ctx.y < L.botInner.cy + 6 ? 0.45 * (1 - xNorm) : 0.5 + 0.48 * xNorm;
      }
      return;
    }

    const showSparkline = lastSimpSparkMap.get(sim) ?? true;
    const L = computeSimpLayout(ctx.safe, showSparkline);
    if (handleId === "loadTip") {
      sim.loadYNorm = clamp(1 - (ctx.y - L.meshBox.y) / L.meshBox.h, 0.05, 0.95);
      syncSimpParams(sim, ctx.params);
    } else if (handleId === "loadAngle") {
      const tipX = L.meshBox.x + L.meshBox.w;
      const tipY = L.meshBox.y + (1 - sim.loadYNorm) * L.meshBox.h;
      const ang = (Math.atan2(tipY - ctx.y, ctx.x - tipX) * 180) / Math.PI;
      sim.loadAngleDeg = clamp(ang, -165, 165);
      syncSimpParams(sim, ctx.params);
    }
  },
  Inspector: Lab24Inspector
};

function selElLabel(idx: number, side: "upper" | "lower"): string {
  return `${idx} (${side === "upper" ? "top" : "bot"})`;
}
