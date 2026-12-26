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
      id: "intro-1-problem",
      kicker: "Implicit & Structural Geometry",
      title: "Why Engineering Geometry Needs Valid Fields and Clean Trusses",
      body: "Before a mechanical part ever reaches a milling machine or 3D printer, engineers must solve three linked geometric puzzles: measuring exact distance to curved walls for collision clearance, orienting outward normals on paper-thin wing skins, and deciding where solid metal should go to support a load with minimum weight. A small numerical flaw in any one of these steps can stall a simulator or produce an unbuildable part.\n\nLook at the canvas right now to meet the first building block: a solid circle and a rounded box merged together into one combined shape. Blue shading fills the interior, soft green tints the open air outside, the solid black outline marks the exact surface boundary, and the dashed contours mark constant-distance offset shells. Next, we learn the single rule that keeps every distance map physically accurate.",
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
      body: "Slide 1 displayed a circle united with a rounded box. How does a computer store that combined shape without any triangle mesh? A **Signed Distance Field (SDF)** $\\phi(x)$ assigns every point $x$ in space its shortest straight-line distance to the nearest wall: negative inside solid metal (blue shading, $\\phi < 0$), exactly zero right on the black outline ($\\phi = 0$), and positive outside in air (soft green, $\\phi > 0$), with dashed blue lines marking the $\\phi = \\pm 0.16$ offset shells.\n\nEvery exact SDF obeys the **Eikonal equation** $\\|\\nabla \\phi\\| = 1$: walking `1` meter directly away from a wall increases your distance value by exactly `1` meter. Why does unit slope matter so much? Fast **sphere-tracing** ray marchers leap forward by distance $\\phi(x)$ (overshooting through walls if $\\|\\nabla\\phi\\| > 1$ or creeping too slowly if $\\|\\nabla\\phi\\| < 1$), robot collision checks rely on exact clearance meters, and moving level-set fronts advance at true speed only when $\\|\\nabla\\phi\\| = 1$. Using exact **hard min** preserves unit slope everywhere except right along the **medial axis** (the sharp ridge equidistant from two walls). Next, we see what breaks when we round that sharp seam.",
      callout: "Blue marks interior ($\\phi < 0$), soft green marks exterior ($\\phi > 0$), dashed lines trace $\\pm 0.16$ offset shells, and solid black marks the surface ($\\phi = 0$).",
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
      body: "Slide 2 showed that taking the hard minimum $\\min(d_1, d_2)$ keeps $\\|\\nabla\\phi\\| = 1$, yet leaves a sharp crease where the circle meets the box. To round that crease into a smooth $C^1$ fillet (where slopes match continuously across the seam), engineers replace hard min with a **smooth minimum**. **Polynomial smooth-min** (`Poly smin`) blends only inside a compact transition band $|d_1 - d_2| < k$ and stays exact outside it, whereas **Log-Sum-Exp** (`LSE smin`) blurs smoothly everywhere and is never strictly exact.\n\nLook at the vivid red glow now appearing between the circle and box: that glow marks an **Eikonal violation** where $\\|\\nabla\\phi\\|$ drops strictly below `1`. Why does blending break unit slope? Inside the fillet band, smooth-min averages the outward unit normal of the circle with the opposing outward normal of the box, and averaging two arrows pointing in different directions produces a shorter arrow! That creates a **geometric formulation artifact** requiring **redistancing** (recomputing exact wall distance from $\\phi = 0$) before ray marching or boundary PDE solves. Next, we jump from continuous distance fields to discrete normals on thin aerodynamic skins.",
      callout: "Red glow marks where averaging opposing primitive normals inside the blend band shrinks $\\|\\nabla\\phi\\|$ strictly below $1$.",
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
      body: "Slide 3 examined gradients of smooth implicit fields. Now look at a second geometry hazard that strikes thin airplane wings and stamped sheet-metal panels: orienting outward **surface normals** so airflow and structural solvers know which side faces open air. An airfoil's length from nose to tail is its **chord** $c$, and its **thickness ratio** $t/c$ measures how thin the gap is between its upper and lower skins.\n\nCompare the two panels on screen. A real wing skin never swaps its top and bottom surfaces, yet the top panel shows a classic **point-cloud proximity artifact**: whenever hollow across-wall thickness $t$ shrinks below along-skin sample spacing $\\Delta s$, **Euclidean nearest neighbors** ($k$-NN) grabs a point on the opposite skin (red dashed jump lines) because it is closer in straight-line distance than the next neighbor along its own wall, flipping normal arrows backward! The bottom panel fixes this completely using **Mesh-Adjacency BFS**, which walks connected face-edge links along each skin to stay `100%` side-faithful. Next, we move from valid boundaries to carving optimal load-bearing structures inside them.",
      callout: "Red dashed lines mark cross-gap jumps in Euclidean k-NN; green outward arrows along Mesh-Adjacency BFS stay exact.",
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
      body: "Slides 1 through 4 ensured our boundaries and normals are trustworthy. Now we ask a classic structural physics question: given a flat metal plate clamped on its left wall and pulled downward at its right tip, where should solid metal go to make the stiffest possible truss using only `45%` of the material? **SIMP (Solid Isotropic Material with Penalization)** divides the plate into an `18 x 9` grid of 4-node square finite elements (`Q4`, giving `190` nodes and `380` displacement degrees of freedom) and assigns each cell a density $\\rho_e$ from `0` (empty void) to `1` (solid metal).\n\nWhy does SIMP raise stiffness proportionally to $\\rho_e^3$? Because a half-density gray cell pays `50%` of the weight budget yet delivers only $0.5^3 = 0.125$ (`12.5%`) of the stiffness, pushing the optimizer to minimize **compliance** $c = f^T u$ (flexibility, where lower means stiffer) using crisp black-and-white `0/1` metal ribs. Look closely at the alternating black-and-white squares now forming on screen: without filtering, bilinear Q4 elements suffer a **numerical corner-hinge stiffness illusion**! Real blocks touching only at sharp corners would snap immediately, yet unfiltered Q4 math treats those checkerboards as artificially rigid. Next, we apply a spatial filter to erase them.",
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
      body: "Slide 5 exposed the checkerboard illusion caused by unfiltered Q4 finite elements. To remove those unbuildable single-node hinges, engineers apply a **cone sensitivity filter** of radius $r_{\\min} = 1.5$ elements: each cell's stiffness gradient is replaced by a distance-weighted average over its nearby neighbors. That spatial smoothing forbids alternating `1-0-1-0` squares and enforces a clean minimum strut width ready for manufacturing.\n\nLook at the live plate now: dark solid diagonal ribs emerge cleanly, channeling tension and compression from the right tip force straight back to the clamped left wall while white void clears out unloaded weight. At every step, the **Optimality Criteria (OC)** solver updates densities and bisects a volume multiplier $\\lambda$ to hit the exact target volume fraction $V_f$, while the bottom sparkline tracks structural compliance $f^T u$ (vertical, lower is stiffer) dropping across OC iterations (horizontal). Next, you will take the controls across all three views: CSG Eikonal fields, thin-airfoil normal repair, and Q4 SIMP topology optimization.",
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
      body: "Let us test the fillet-versus-Eikonal tradeoff from Slides 2 and 3 directly on the circle-and-box union. Right now, **Hard min** keeps exact unit slope $\\|\\nabla\\phi\\| = 1$ everywhere away from the sharp seam ridge, so no red violation region appears and the probe readout sits cleanly at `1.000`.\n\nRemember that replacing hard min with **Poly smin** (which blends inside a finite band $k$) or **LSE smin** (which blends globally) creates a smooth $C^1$ fillet by averaging opposing primitive normals. Switch to a smooth union law and widen the blend radius until opposing gradient cancellation lights up a strong red Eikonal violation band where $\\|\\nabla\\phi\\|$ drops well below `1`. You can also drag the probe $q$, circle, or box to inspect the 1D slice in the Inspector.",
      tryPrompt:
        "Switch from hard union to a smooth-min law and widen the fillet blend until opposing normal cancellation creates a vivid red Eikonal violation band.",
      presetPatch: { mode: "csg", sminMethod: "hard", blendK: 0.08 },
      visibleControls: ["sminMethod", "blendK"],
      visibleLayers: ["csg"],
      focusHandles: ["probe", "circle", "box"],
      hudIndices: [0, 1, 2, 3],
      usesClock: false,
      resetSimOnEnter: true,
      camera: { scale: 1.12, nx: 0.50, ny: 0.48 },
      goal: {
        prompt: "Create a smooth CSG fillet wide enough to trigger a clear red Eikonal slope breakdown",
        hint: "Switch CSG Union Law from Hard min to Poly smin or LSE smin, then raise the Smooth-Min Blend slider until the red ||∇φ|| < 1 region spreads across the seam.",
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
        "You just provoked an Eikonal violation inside a smooth Constructive Solid Geometry blend. Smoothing the corner takes a convex combination of the circle's outward normal and the box's outward normal; wherever those unit vectors point in different directions, their weighted average has length strictly less than `1`, stalling sphere-tracing ray marchers until the field is redistanced.",
      takeaway:
        "Smooth-min CSG creates C¹ fillets at the cost of breaking the Eikonal equation ||∇φ|| = 1 across the blend zone.",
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
          body: "Step 1 showed how smooth blending shrinks continuous SDF gradients $\\nabla\\phi$. Now we switch views to a discrete surface mesh wrapped around a thin aerodynamic airfoil, where every panel needs a reliable outward normal arrow before fluid or stress solvers can run.\n\nLook at the two length brackets drawn near the thin trailing edge: blue $\\Delta s$ measures the spacing between neighboring nodes along the same skin, while orange $t$ measures the hollow gap separating the upper and lower skins. Whenever $t$ becomes shorter than $\\Delta s$, raw straight-line **Euclidean k-NN** commits a point-cloud jump artifact, reaching straight across the empty core to copy an inward-pointing normal from the opposite wall. Below, **Mesh-Adjacency BFS** walks explicit edge connectivity and stays `100%` accurate. Next, vary airfoil thickness and compare both methods.",
          callout: "Compare the red flipped arrows in Euclidean k-NN (top) against 100% outward green arrows in Mesh-Adjacency BFS (bottom).",
          presetPatch: { mode: "airfoil", airfoilThick: 0.036 },
          visibleLayers: ["airfoil"],
          focusHandles: [],
          hudIndices: [0, 1],
          autoPlay: false,
          camera: { scale: 1.0, nx: 0.50, ny: 0.50 }
        }
      ],
      body: "On screen right now, the airfoil is thin enough near the trailing edge that hollow wall thickness $t$ (orange bracket) drops below along-skin sample spacing $\\Delta s$ (blue bracket). In the top panel, red dashed connectors reveal **Euclidean k-NN** jumping straight across the interior gap and flipping outward normals backward. In the bottom panel, **Mesh-Adjacency BFS** walks connected face-edge links along each skin, ignoring Euclidean shortcuts.\n\nDrag the airfoil thickness handle (or adjust the thickness slider) from very thin to thick and watch the Inspector's accuracy curve track how Euclidean $k$-NN collapses whenever $t < \\Delta s$ while topological BFS stays pinned at `100%`. Once you see the geometric crossover, answer the Concept Check.",
      tryPrompt:
        "Vary the airfoil thickness handle or slider to compare cross-gap Euclidean k-NN flips against side-faithful Mesh-Adjacency BFS, then answer the Concept Check.",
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
          "An automated mesher propagates outward surface normals on a thin turbine blade trailing edge using Euclidean k-nearest neighbors, causing half the trailing edge normals to flip inward. Why did this occur?",
        options: [
          "The trailing edge surface curvature exceeds double-precision floating-point limits.",
          "Where across-wall thickness $t$ is smaller than along-skin spacing $\\Delta s$, the closest straight-line neighbor sits on the opposite skin with an opposite normal.",
          "Thin airfoils lack mathematically defined tangent planes along their upper surface.",
          "OpenCASCADE Coedge pointers intentionally invert every second face along sharp trailing edges."
        ],
        correctIndex: 1,
        hint: "Compare the orange vertical gap thickness $t$ across the hollow core against the blue chordwise step $\\Delta s$ along the same skin.",
        explanation:
          "Euclidean $k$-NN measures raw straight-line distance in space rather than distance along the surface. Wherever wall thickness $t < \\Delta s$, the opposite skin lies closer than the next neighbor on the same wall, causing proximity-based propagation to jump the gap and invert normals."
      },
      whyExplanation:
        "You just pinpointed the geometric threshold $t < \\Delta s$ behind thin-wall normal inversion. Raw Euclidean proximity is blind to surface connectivity, so it leaps across narrow hollow cores to copy opposing normals from the opposite skin. Walking explicit B-Rep Coedge or mesh-adjacency links follows the manifold skin continuously and eliminates cross-gap flips.",
      takeaway:
        "Topological coedge traversal prevents across-gap normal flips on thin walls where Euclidean k-NN fails.",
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
          body: "Steps 1 and 2 ensured our implicit distances and thin surface normals are clean. Now we switch to the **Q4 SIMP FEM** view to solve a full structural design problem: finding the stiffest material layout inside a clamped cantilever plate pulled by tip force $F$.\n\nEach square cell is a 4-node bilinear finite element (`Q4`) integrated by exact `2 x 2` Gauss quadrature to form its `8 x 8` stiffness matrix $k_0$. SIMP scales cell stiffness as $E_e = E_{\\min} + \\rho_e^3(E_0 - E_{\\min})$ and uses exact **adjoint sensitivities** $\\partial c / \\partial \\rho_e$ to move material where strain energy $u_e^T k_0 u_e$ is highest. With spatial filtering currently OFF, watch a famous numerical discretization bug appear: alternating `1-0-1-0` checkerboards!",
          callout: "Alternating black-and-white squares touch only at single corner points, a numerical stiffness illusion impossible to machine cleanly.",
          presetPatch: { mode: "simp", useFilter: false, volFrac: 0.45 },
          visibleLayers: ["simp"],
          focusHandles: [],
          hudIndices: [0, 2],
          autoPlay: true,
          camera: { scale: 1.08, nx: 0.50, ny: 0.48 }
        }
      ],
      body: "Look at the live `18 x 9` bilinear Q4 cantilever plate carrying the orange tip load $F$ on the right edge (you can drag $F$ vertically or tilt its pull angle to watch load paths shift in real time). Because the cone sensitivity filter is OFF, the optimizer rapidly fills parts of the beam with alternating black-and-white `1-0-1-0` checkerboard squares.\n\nSeparate real physics from finite-element artifact here: in the physical world, solid metal cubes touching only at razor-sharp corner points would collapse like loose dominoes. Inside bilinear Q4 finite elements, however, linear edge interpolation artificially overestimates shear stiffness across single-node corner hinges, tricking the solver into thinking checkerboards are ultra-stiff! Watch the checkerboard index rise in the HUD, then answer the Concept Check.",
      tryPrompt:
        "Observe the unfiltered Q4 mesh form diagonal checkerboard hinges (and drag the right-edge Load F handle to redirect load paths), then answer the Concept Check.",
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
          "When spatial sensitivity filtering is disabled on an `18 x 9` Q4 plane-stress SIMP mesh, alternating `1-0-1-0` black-and-white checkerboard zones appear. What causes this artifact?",
        options: [
          "Bilinear Q4 shape functions artificially overestimate stiffness across single-node corner hinges, making unbuildable checkerboards look numerically rigid.",
          "The clamped left wall undergoes rigid-body rotation whenever volume fraction drops below 50%.",
          "Log-sum-exp smooth-min overflow leaks negative distances into the finite-element stiffness matrix.",
          "Raising density to the cubic penalty $\\rho_e^3$ forces element stiffness $E_e$ below zero."
        ],
        correctIndex: 0,
        hint: "Ask how bilinear 4-node quads interpolate displacements across two solid squares that share only a single corner node.",
        explanation:
          "In bilinear Q4 elements, alternating solid-void checkerboards connected only at corner nodes exhibit spuriously high numerical shear stiffness compared to real continuum mechanics. Sensitivity filtering removes this discretization artifact by enforcing a minimum spatial length scale."
      },
      whyExplanation:
        "You just witnessed the classic Q4 checkerboard pathology of unfiltered topology optimization. Bilinear finite elements over-predict stiffness across diagonal single-node corner hinges, letting the optimizer score artificially low compliance with an unmanufacturable alternating `1-0-1-0` pattern that would fall apart in physical reality.",
      takeaway:
        "Unfiltered Q4 SIMP exploits spurious corner-node hinge stiffness, generating unmanufacturable checkerboard patterns.",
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
          body: "Step 3 exposed unfiltered Q4 checkerboards. Turning on the **cone sensitivity filter** averages each cell's adjoint gradient with neighboring elements inside radius $r_{\\min} = 1.5$, using weights $w(x_i) = r_{\\min} - \\text{dist}$ that peak at the center and taper to zero at the edge of the cone. That spatial coupling erases single-node hinges immediately and carves smooth diagonal ribs.\n\nLook at the new **compliance sparkline** below the beam: the vertical axis shows total compliance $c = f^T u$ (flexibility, where lower means a stiffer beam), and the horizontal axis tracks **Optimality Criteria (OC)** iterations. You can also click `Step +1 OC` inside the Inspector to step the truss manually. Next, vary the allowed material volume budget to explore the physical stiffness-versus-weight tradeoff.",
          callout: "Watch compliance drop monotonically along the sparkline as clean diagonal ribs settle into stiff equilibrium.",
          presetPatch: { mode: "simp", useFilter: true, volFrac: 0.45 },
          visibleLayers: ["simp", "sparkline"],
          focusHandles: [],
          hudIndices: [0, 2],
          autoPlay: true,
          camera: { scale: 1.0, nx: 0.50, ny: 0.50 }
        }
      ],
      body: "With cone sensitivity filtering turned ON, the alternating checkerboards vanish and the plate converges into crisp diagonal struts channeling tip force back to the clamped left wall. Remember the two competing physical quantities in the HUD: **target volume fraction** $V_f$ sets the share of solid metal allowed (`0` is empty, `1` is a solid block), while **compliance** $c = f^T u$ measures the elastic deflection work done by tip force $F$ (lower compliance means a stiffer beam).\n\nKeeping the sensitivity filter active so the truss stays clean and manufacturable, shift the material budget decisively leaner or heavier away from its middle `0.45` setting and watch both the rib thickness and the live compliance sparkline respond. In Lab 2.5 next, we formalize this exact stiffness-versus-mass tradeoff on full multi-objective Pareto frontiers.",
      tryPrompt:
        "Keep the cone filter active and shift the material volume budget substantially leaner or heavier to observe how rib thickness trades weight against compliance.",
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
        prompt: "Explore a significantly leaner or heavier filtered truss to measure the stiffness-versus-weight tradeoff",
        hint: "Keep Cone Sensitivity Filter ON and slide Target Volume noticeably below 0.36 or above 0.54, then watch compliance fᵀu shift on the sparkline.",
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
        "You just traced a real physical stiffness-versus-mass tradeoff on a filtered finite-element truss. Keeping the cone filter ON couples neighboring Q4 sensitivities within radius $r_{\\min}$, blocking checkerboard hinges and carving clean load-bearing struts. Tightening $V_f$ trims structural weight at the expense of higher deflection (larger compliance $f^T u$), whereas raising $V_f$ thickens the ribs and stiffens the cantilever.",
      takeaway:
        "Cone sensitivity filtering suppresses checkerboards and yields clean diagonal trusses trading material volume against compliance.",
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
      title: "Why Smooth-Min Breaks Unit Eikonal Slope",
      question:
        "Inside the fillet transition band between a circle SDF $d_1$ and a rounded-box SDF $d_2$, why does polynomial smooth-min push gradient magnitude $\\|\\nabla\\phi\\|$ strictly below $1$?",
      options: [
        "Because smooth-min automatically doubles the radius of both shapes so distance shrinks by half.",
        "Because its gradient blends distinct unit normals $h\\nabla d_1 + (1 - h)\\nabla d_2$, and averaging two vectors pointing in different directions strictly shortens the resulting length below $1$.",
        "Because signed distances become strictly positive everywhere inside the circle.",
        "Because bilinear Q4 finite elements suppress Eikonal slopes whenever $k > 0$."
      ],
      correctIndex: 1,
      hint: "Compute the length of $0.5\\,u + 0.5\\,v$ when two unit vectors $u$ and $v$ do not point in the exact same direction.",
      explanation:
        "By the strict triangle inequality, any convex blend $h\\nabla d_1 + (1 - h)\\nabla d_2$ of two non-parallel unit vectors has norm strictly less than `1`. Where the circle and box face each other directly, opposing normals can cancel completely so $\\|\\nabla\\phi\\| \\to 0$.",
      presetPatch: { mode: "csg", sminMethod: "poly", blendK: 0.28 },
      visibleLayers: ["csg"],
      hudIndices: [0, 1]
    },
    {
      id: "lab24-q2-raymarch-consequence",
      title: "Consequence of Eikonal Violation",
      question:
        "Why do exact sphere-tracing ray marchers and moving level-set PDE solvers degrade when $\\|\\nabla\\phi\\|$ falls well below $1$ inside a smooth-min CSG blend?",
      options: [
        "It deletes all OpenCASCADE Coedges from the CAD kernel permanently.",
        "It forces the solid's mass to become zero during finite-element stiffness assembly.",
        "Because $\\|\\nabla\\phi\\| \\neq 1$ breaks the one-to-one relation between $\\phi(x)$ and true Euclidean wall distance, stalling sphere-tracing steps and distorting normal interface speeds.",
        "It raises the SIMP target volume fraction $V_f$ automatically from $0.45$ to $0.90$."
      ],
      correctIndex: 2,
      hint: "Think about stepping forward by $\\phi(x)$ meters when the slope of $\\phi$ is only $0.4$ instead of $1.0$ meter per meter.",
      explanation:
        "When $\\|\\nabla\\phi\\| < 1$, $\\phi(x)$ changes slower than true Euclidean distance to the wall, so sphere tracing takes overly conservative tiny steps and level-set fronts $\\phi_t + v_n\\|\\nabla\\phi\\| = 0$ move at the wrong speed unless $\\phi$ is redistanced.",
      presetPatch: { mode: "csg", sminMethod: "lse", blendK: 0.34 },
      visibleLayers: ["csg"],
      hudIndices: [0, 2]
    },
    {
      id: "lab24-q3-thin-wall-condition",
      title: "When Euclidean k-NN Flips Normals",
      question:
        "On a thin airfoil skin or stamped sheet-metal rib with along-surface element spacing $\\Delta s$ and hollow wall thickness $t$, what geometric condition triggers cross-gap normal flips in Euclidean $k$-NN?",
      options: [
        "Only when wall thickness $t$ exceeds ten times the surface spacing $\\Delta s$.",
        "Only when the airfoil chord is rotated vertically to $90^\\circ$.",
        "Never, because Euclidean $k$-NN always follows connected manifold surfaces.",
        "Whenever across-gap thickness $t$ shrinks below along-surface neighbor spacing $\\Delta s$ ($t < \\Delta s$)."
      ],
      correctIndex: 3,
      hint: "Compare the straight-line distance across the hollow interior against the step along the skin to the next node on the same side.",
      explanation:
        "Euclidean $k$-NN looks only at straight-line distance in $\\mathbb{R}^2$ or $\\mathbb{R}^3$. As soon as $t < \\Delta s$, a node on the opposite skin lies closer than the next node on the same side, causing $k$-NN to jump across the core and flip normals inward.",
      presetPatch: { mode: "airfoil", airfoilThick: 0.032 },
      visibleLayers: ["airfoil"],
      hudIndices: [0, 1]
    },
    {
      id: "lab24-q4-simp-penalty",
      title: "Purpose of SIMP Penalization",
      question:
        "In SIMP stiffness interpolation $E_e(\\rho_e) = E_{\\min} + \\rho_e^p (E_0 - E_{\\min})$ with exponent $p = 3$, why raise element density $\\rho_e$ to the third power?",
      options: [
        "To make intermediate gray densities inefficient in stiffness per unit weight, steering the solver cleanly toward crisp solid ($1$) or void ($0$) struts.",
        "To keep every element in the beam uniformly gray at $\\rho_e = 0.5$ so no sharp holes form.",
        "To remove the left clamped-wall boundary condition from the finite-element system.",
        "To double structural compliance $c = f^T u$ regardless of how ribs are placed."
      ],
      correctIndex: 0,
      hint: "Evaluate $0.5^3 = 0.125$: how much stiffness does a half-density gray cell buy for $50\\%$ of the weight budget?",
      explanation:
        "With $p = 3$, a half-density cell consumes $50\\%$ of the mass budget while delivering only $12.5\\%$ of solid stiffness. That poor stiffness-to-weight ratio drives the Optimality Criteria solver away from gray fog toward crisp, manufacturable `0/1` trusses.",
      presetPatch: { mode: "simp", volFrac: 0.45, useFilter: true },
      visibleLayers: ["simp", "sparkline"],
      hudIndices: [0, 2]
    },
    {
      id: "lab24-q5-compliance-volume",
      title: "Compliance vs Volume Fraction Tradeoff",
      question:
        "On the cone-filtered Q4 SIMP cantilever beam, what happens physically to tip compliance $c = f^T u$ when you tighten the allowed material budget $V_f$ from $0.55$ down to $0.30$?",
      options: [
        "Compliance drops toward zero because removing mass makes the beam infinitely stiff.",
        "Compliance increases because a leaner truss with thinner struts bends farther under the same tip force $F$.",
        "Compliance stays identical because void cells ($\\rho_e = 0$) carry the same bending load as solid ribs.",
        "Checkerboard hinges immediately reappear even though cone sensitivity filtering stays active."
      ],
      correctIndex: 1,
      hint: "Remember compliance $c = f^T u$ equals work done by the applied force: larger tip deflection $u$ means larger $c$ (less stiff).",
      explanation:
        "Removing solid material narrows the load-bearing diagonal struts, allowing larger elastic tip deflection $u$ under the same applied load $F$ and therefore higher compliance $c = f^T u$. Sweeping $V_f$ traces the structural stiffness-versus-weight Pareto frontier.",
      presetPatch: { mode: "simp", volFrac: 0.30, useFilter: true },
      visibleLayers: ["simp", "sparkline"],
      hudIndices: [0, 2]
    }
  ],
  diveDeeper: [
    {
      id: "dd-24-intro-1",
      slideId: "intro-1-problem",
      title: "Implicit Fields, Oriented Surfaces & Structural Topology in CAD",
      category: "systems",
      formula: "\\Omega = \\{x \\in \\mathbb{R}^d : \\phi(x) < 0\\}, \\qquad \\partial\\Omega = \\{x : \\phi(x) = 0\\}",
      markdown:
        "Modern geometry pipelines bridge explicit B-Rep boundary kernels [@occt] with implicit level-set fields $\\phi(x)$ and finite-element density fields $\\rho(x)$ [@bendsoe2003]. Implicit SDFs simplify Boolean unions and collision queries, oriented meshes supply outward flux normals for CFD/FEA boundary conditions, and topology optimization discovers load-bearing structures that are later reconstructed into watertight CAD.",
      citations: ["occt", "bendsoe2003"]
    },
    {
      id: "dd-24-intro-2",
      slideId: "intro-2-sdf-eikonal",
      title: "The Eikonal PDE, Medial Axis & Level-Set Front Evolution",
      category: "theory",
      formula: "\\|\\nabla\\phi(x)\\|_2 = 1 \\quad \\text{a.e.}, \\qquad \\frac{\\partial\\phi}{\\partial t} + v_n \\|\\nabla\\phi\\| = 0",
      markdown:
        "By Rademacher's theorem, the true signed distance function to any closed boundary $\\partial\\Omega$ is Lipschitz-1 and satisfies the Eikonal PDE $\\|\\nabla\\phi\\| = 1$ almost everywhere, failing differentiability only along the medial axis (where two or more boundary points tie for nearest). Under hard-min union $\\phi = \\min(d_1, d_2)$, the gradient equals $\\nabla d_1$ or $\\nabla d_2$ almost everywhere, preserving exact distance offsets and unit-step sphere tracing [@jacobson2013].",
      citations: ["jacobson2013"]
    },
    {
      id: "dd-24-intro-3",
      slideId: "intro-3-smin-tradeoff",
      title: "Eikonal Breakdown in Polynomial vs Log-Sum-Exp Smooth-Min",
      category: "theory",
      formula: "\\nabla\\operatorname{smin}_k(d_1, d_2) = h\\nabla d_1 + (1-h)\\nabla d_2, \\qquad \\|\\nabla\\operatorname{smin}_k\\| = \\sqrt{h^2 + (1-h)^2 + 2h(1-h)\\nabla d_1\\cdot\\nabla d_2} < 1",
      markdown:
        "Polynomial smooth-min uses $h = \\operatorname{clamp}(0.5 + (d_2 - d_1)/(2k), 0, 1)$, confining blending strictly to $|d_1 - d_2| < k$, whereas Log-Sum-Exp ($-\\frac{1}{\\beta}\\ln(e^{-\\beta d_1}+e^{-\\beta d_2})$) yields softmax weights $(w_1, w_2)$ everywhere and never equals exact distance. Whenever $\\nabla d_1 \\cdot \\nabla d_2 < 1$, convex averaging drops $\\|\\nabla\\phi\\| < 1$, requiring Fast Marching redistancing or exact winding-number queries [@jacobson2013; @barill2018].",
      citations: ["jacobson2013", "barill2018"]
    },
    {
      id: "dd-24-intro-4",
      slideId: "intro-4-thin-airfoil",
      title: "Manifold Geodesic Distance vs Ambient Euclidean Distance on Thin Shells",
      category: "systems",
      formula: "d_{\\text{Euclid}}(x_{\\text{top}}, x_{\\text{bot}}) = t \\ll \\Delta s = d_{\\text{manifold}}(x_i, x_{i+1})",
      markdown:
        "Point-cloud normal orientation algorithms often build a Euclidean $k$-NN graph and run minimum spanning tree propagation. On thin aerodynamic trailing edges, stamped sheet metal, or cooling channels, the ambient Euclidean distance $t$ across the gap is much smaller than geodesic sample spacing $\\Delta s$ along one skin. Topological Coedge adjacency [@occt] traverses manifold edges directly, staying immune to thin-wall shortcuts [@jacobson2013].",
      citations: ["occt", "jacobson2013"]
    },
    {
      id: "dd-24-intro-5",
      slideId: "intro-5-simp-penalty",
      title: "SIMP Material Interpolation & Hashin-Shtrikman Physical Bounds",
      category: "theory",
      formula: "E_e(\\rho_e) = E_{\\min} + \\rho_e^p (E_0 - E_{\\min}), \\qquad p \\ge \\max\\!\\left(\\frac{2}{1-\\nu}, \\frac{4}{1+\\nu}\\right)",
      markdown:
        "Bendsøe and Sigmund [@bendsoe2003] proved that SIMP power-law densities correspond to physically realizable composite microstructures whenever exponent $p$ satisfies the Hashin-Shtrikman bound (for Poisson's ratio $\\nu = 0.3$ in 2D plane stress, $p \\ge 3$ suffices). Setting $E_{\\min} = 10^{-9} E_0$ prevents the global stiffness matrix $K(\\rho)$ from becoming singular when elements approach void ($\\rho_e \\to 0$).",
      citations: ["bendsoe2003", "hughes2000fem"]
    },
    {
      id: "dd-24-intro-6",
      slideId: "intro-6-simp-filter",
      title: "Mesh-Independent Length Scales via Sensitivity & Density Filters",
      category: "theory",
      formula: "w(x_i) = \\max\\!\\big(0,\\; r_{\\min} - \\|x_i - x_e\\|_2\\big)",
      markdown:
        "Unfiltered compliance minimization is mathematically ill-posed in the continuum limit: refining the mesh spawns infinitely fine micro-struts without converging to a unique layout [@bendsoe2003]. Applying a cone filter of physical radius $r_{\\min}$ (either to adjoint sensitivities or directly to projected densities) restores well-posedness, eliminates Q4 checkerboards, and enforces a consistent minimum member thickness across mesh resolutions.",
      citations: ["bendsoe2003"]
    },
    {
      id: "dd-24-step-1",
      slideId: "csg-eikonal",
      title: "Redistancing Non-Eikonal Level Sets via Sussman PDE",
      category: "theory",
      formula: "\\frac{\\partial\\phi}{\\partial\\tau} + \\operatorname{sign}(\\phi_0)\\big(\\|\\nabla\\phi\\| - 1\\big) = 0",
      markdown:
        "After smoothing a CSG union with `Poly smin` or `LSE smin`, engineers can restore $\\|\\nabla\\phi\\| = 1$ without moving the zero surface $\\phi = 0$ by evolving the hyperbolic Sussman redistancing PDE in pseudo-time $\\tau$, or by solving the Eikonal equation directly with Fast Marching or Fast Sweeping methods. When meshes are already present, fast winding-number trees [@barill2018] bypass level-set drift entirely.",
      citations: ["jacobson2013", "barill2018"]
    },
    {
      id: "dd-24-bridge-2",
      slideId: "bridge-csg-to-airfoil",
      title: "Why Boundary Orientation Drives Both CFD Fluxes and FEM Pressure Loads",
      category: "systems",
      formula: "\\mathbf{F}_{\\text{pressure}} = -\\oint_{\\partial\\Omega} p\\,\\hat{n}\\,dS",
      markdown:
        "Integrating aerodynamic surface pressure $p$ into lift and drag requires every boundary face to carry an accurately signed outward unit normal $\\hat{n}$. If Euclidean $k$-NN flips normals along a thin trailing edge, pressure forces reverse sign locally, corrupting both lift integration and structural surface-traction boundary conditions [@occt; @hughes2000fem].",
      citations: ["occt", "hughes2000fem"]
    },
    {
      id: "dd-24-step-2",
      slideId: "thin-airfoil-normals",
      title: "Topological Coedge BFS in OpenCASCADE B-Rep Kernels",
      category: "systems",
      formula: "\\text{Coedge}(f_1, e) = -\\text{Coedge}(f_2, e) \\implies \\text{consistent } \\hat{n}_{f_1}, \\hat{n}_{f_2}",
      markdown:
        "In OpenCASCADE [@occt], each shared seam edge binds two adjacent faces through oppositely directed Coedges. Running Breadth-First Search across edge-adjacent faces propagates consistent outward orientation in $O(|F| + |E|)$ time using pure manifold topology, staying `100%` side-faithful on razor-thin turbine trailing edges where ambient $\\mathbb{R}^3$ proximity fails [@jacobson2013].",
      citations: ["occt", "jacobson2013"]
    },
    {
      id: "dd-24-bridge-3",
      slideId: "bridge-airfoil-to-simp",
      title: "Exact 2×2 Gauss Quadrature for Plane-Stress Q4 Stiffness",
      category: "theory",
      formula: "k_0 = \\int_{-1}^1 \\int_{-1}^1 B(\\xi,\\eta)^T D\\, B(\\xi,\\eta)\\, |J|\\, d\\xi\\, d\\eta",
      markdown:
        "Integrating the 4-node bilinear isoparametric quad (`Q4`) with exact $2\\times 2$ Gauss quadrature [@hughes2000fem] produces an $8\\times 8$ symmetric positive semidefinite element stiffness matrix $k_0$ with exactly `3` zero eigenvalues (rigid-body translations and rotation) and `5` positive deformation modes. Under plane stress, the constitutive matrix $D$ relates in-plane strains to stresses using Young's modulus $E_0$ and Poisson's ratio $\\nu$.",
      citations: ["hughes2000fem"]
    },
    {
      id: "dd-24-step-3",
      slideId: "q4-fem-simp",
      title: "Why Bilinear Q4 Elements Over-Predict Checkerboard Shear Stiffness",
      category: "theory",
      formula: "\\frac{\\partial c}{\\partial \\rho_e} = -u^T \\frac{\\partial K}{\\partial \\rho_e} u = -p\\rho_e^{p-1}(E_0 - E_{\\min})\\,u_e^T k_0 u_e \\le 0",
      markdown:
        "Because the compliance problem is self-adjoint ($K u = f$), its exact adjoint sensitivity requires zero extra linear solves: $\\partial c / \\partial \\rho_e$ depends purely on element strain energy $u_e^T k_0 u_e$ [@bendsoe2003]. On bilinear `Q4` meshes, shear locking across diagonally touching solid quads makes alternating `1-0-1-0` patches resist shear far better numerically than a real corner-hinged lattice, driving unfiltered solvers straight into checkerboards [@hughes2000fem].",
      citations: ["bendsoe2003", "hughes2000fem"]
    },
    {
      id: "dd-24-bridge-4",
      slideId: "bridge-checker-to-filter",
      title: "Optimality Criteria (OC) Fixed-Point Update & Lagrange Bisection",
      category: "theory",
      formula: "B_e = \\frac{-\\widehat{\\partial c / \\partial \\rho_e}}{\\lambda\\, v_e}, \\qquad \\rho_e^{\\text{new}} = \\operatorname{clamp}\\!\\big(\\rho_e B_e^{\\eta},\\; \\rho_e - m,\\; \\rho_e + m\\big)",
      markdown:
        "The Optimality Criteria (OC) heuristic [@bendsoe2003] derives from the KKT stationarity condition $\\partial c / \\partial \\rho_e + \\lambda v_e = 0$ for compliance minimization under a single volume constraint. Using damping exponent $\\eta = 0.5$ and move limit $m = 0.2$, each iteration runs a fast inner bisection over Lagrange multiplier $\\lambda > 0$ so the average density matches target $V_f$ to better than $10^{-4}$ while compliance decreases monotonically.",
      citations: ["bendsoe2003"]
    },
    {
      id: "dd-24-step-4",
      slideId: "checkerboard-filter",
      title: "From Filtered SIMP Voxels Back to Watertight B-Rep CAD",
      category: "systems",
      formula: "\\mathcal{T}(\\rho) = \\{x : \\tilde{\\rho}(x) \\ge 0.5\\} \\xrightarrow{\\text{GWN / Marching}} \\text{Watertight CAD}",
      markdown:
        "Once cone-filtered SIMP converges to a clean diagonal truss [@bendsoe2003], engineers extract the $\\rho = 0.5$ iso-surface, smooth its boundary, and check watertightness using fast Generalized Winding Numbers [@barill2018] before fitting NURBS faces for CNC machining or additive manufacturing. Sweeping $V_f$ across runs directly traces the minimum-compliance Pareto curve explored next in Lab 2.5.",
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
