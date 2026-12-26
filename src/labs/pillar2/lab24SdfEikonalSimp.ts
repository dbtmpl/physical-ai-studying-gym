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
      body: "Engineers rely on three connected geometric tools before manufacturing parts: smooth **Signed Distance Fields (`SDF`)** for ray marching and collision clearance, side-faithful outward **surface normals** on thin aerodynamic skins, and **topology optimization** to carve stiff lightweight trusses under load. On screen right now is the first building block: a circle and rounded box united by exact distance rules.",
      callout: "Clean distance slopes, accurate skin normals, and filtered finite-element layouts work together across solid modeling.",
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
      body: "A **Signed Distance Field `φ(x)`** stores each point's shortest distance to the solid wall (`φ < 0` inside blue shading, `φ = 0` on the solid black outline, `φ > 0` outside in soft green, with dashed blue `φ = ±0.16` offset shells). Exact SDFs obey the **Eikonal rule `||∇φ|| = 1`**: stepping 1 meter changes distance by 1 meter. Why does `||∇φ|| = 1` matter? Sphere-tracing ray marchers step forward by `φ(x)` (tunneling if `||∇φ|| > 1` or stalling if `||∇φ|| < 1`), collision clearance needs exact meters, and level-set fronts `φ_t + v_n ||∇φ|| = 0` advance at true normal speed `v_n` only when `||∇φ|| = 1`. Hard-min preserves unit slope away from the **medial axis** (the ridge equidistant from two walls).",
      callout: "Blue = interior (φ < 0), soft green = exterior (φ > 0), dashed lines = ±0.16 offset shells, solid black = surface (φ = 0).",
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
      body: "To round sharp corners with a smooth `C¹` fillet (matching slopes across the seam), **Polynomial smooth-min (`Poly smin`)** blends only inside a compact band `|d₁ − d₂| < k` and stays exact outside, whereas **Log-Sum-Exp (`LSE smin`)** (`−(1/β) log(exp(−β d₁) + exp(−β d₂))`) blurs gently everywhere and is never strictly exact. Whenever smooth blending averages opposing circle and box normals, vector length shrinks below 1 (`||∇φ|| < 1`, red glow), requiring **redistancing** (recomputing true wall distance from `φ = 0`).",
      callout: "Red glow marks where opposing primitive gradients cancel inside the blend band, breaking ||∇φ|| = 1.",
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
      body: "Outward surface normals tell fluid and stress solvers which side faces open air. On a thin airfoil of **chord `c`** and thickness ratio **`t/c`** (top panel), whenever wall gap `t` drops below along-skin element spacing `Δs`, **Euclidean `k`-NN** commits a **point-cloud jump artifact**: it grabs the opposite skin closer in straight-line distance than the next neighbor along its own wall, flipping arrows inward! Real wing skins never swap sides. Walking connected mesh edges via **Breadth-First Search (`Mesh-Adjacency BFS`, bottom)** stays 100% side-faithful.",
      callout: "Red dashed lines mark cross-gap jumps in Euclidean k-NN; green arrows along Mesh-Adjacency BFS stay exact.",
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
      title: "SIMP Penalization (0.5³ = 0.125) and Q4 Checkerboards",
      body: "Once geometry is clean, **SIMP (Solid Isotropic Material with Penalization)** decides where solid metal belongs in a **plane-stress** plate (thin flat plate with zero through-thickness stress) discretized into `18×9` **4-node bilinear quad (`Q4`)** elements (`19×10 = 190` nodes × `2` displacements = **`380 DOFs`**). Raising element density `ρ_e ∈ [0, 1]` to `p = 3` (`E_e ∝ ρ_e³`) penalizes half-density gray cells (`0.5³ = 0.125` stiffness for 50% mass), pushing designs toward crisp 0/1 metal-or-void while minimizing **compliance `c = fᵀu`** (flexibility, lower is stiffer). Without filtering, Q4 creates 1-0-1-0 checkerboards: a **numerical corner-hinge stiffness illusion** (real blocks touching at corners would snap!).",
      callout: "Alternating dark-and-white squares meet only at corner nodes, a numerical stiffness illusion in unfiltered Q4 FEM.",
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
      body: "Enabling a **cone sensitivity filter** (`w(x_i)`, radius `r_min = 1.5` elements) averages each cell's gradient with neighbors, erasing corner hinges and enforcing a clean minimum strut width. The **Optimality Criteria (`OC`)** solver then bisects Lagrange multiplier `λ` to meet volume fraction `Vf`, converging into diagonal ribs channeling tip force back to the clamped left wall while the bottom sparkline plots compliance `fᵀu` (vertical) against `OC` iteration (horizontal).",
      callout: "Dark solid ribs carry tension and compression back to the clamped left edge; white cells clear out unloaded weight.",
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
      body: "We begin with Constructive Solid Geometry (`CSG`) uniting a circle and rounded box via Signed Distance Fields `φ(x)`. **Hard min** keeps exact unit slope `||∇φ|| = 1` away from the medial axis, whereas **Poly smin** (exact outside blend band `k`) and **LSE smin** (globally blurred) average opposing gradients and drop `||∇φ|| < 1` in red. Switch to `Poly smin` or `LSE smin` and raise `k ≥ 0.22` to see unit-step sphere tracing break.",
      tryPrompt:
        "Switch CSG Union Law from Hard min to Poly smin or LSE smin, then raise Smooth-Min Blend k to ≥ 0.22 to expose the red Eikonal break.",
      presetPatch: { mode: "csg", sminMethod: "hard", blendK: 0.08 },
      visibleControls: ["sminMethod", "blendK"],
      visibleLayers: ["csg"],
      focusHandles: ["probe", "circle", "box"],
      hudIndices: [0, 1, 2, 3],
      usesClock: false,
      resetSimOnEnter: true,
      camera: { scale: 1.12, nx: 0.50, ny: 0.48 },
      goal: {
        prompt: "Switch to Poly smin or LSE smin and raise blend k ≥ 0.22 to break ||∇φ|| = 1",
        check: (_sim, params) =>
          String(params.sminMethod ?? "hard") !== "hard" && Number(params.blendK ?? 0) >= 0.22,
        progressText: (sim, params) => {
          const method = String(params.sminMethod ?? "hard");
          const k = Number(params.blendK ?? 0);
          const probe = evalCsgSdf(sim.probePt, getCsgScene(sim, params));
          return `Law: ${method} · k=${k.toFixed(2)} / 0.22 · ||∇φ(q)||=${probe.gradNorm.toFixed(2)}`;
        },
        insight:
          "Averaging opposing primitive gradients inside a smooth-min blend band strictly drops ||∇φ|| below 1, breaking unit-step ray marching."
      },
      whyExplanation:
        "Smooth-min creates a C¹ fillet by taking a convex average of the circle and box gradients. Whenever opposing arrows cancel in the blend zone, gradient magnitude drops strictly below 1, stalling sphere-tracing ray-marchers and violating boundary PDE slope assumptions until redistanced.",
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
          body: "Step 1 showed how smooth implicit blends distort continuous surface normals `∇φ`. Now we test how **discrete mesh surface normals** behave on a thin airfoil trailing edge. When skin thickness `t` drops below along-surface element spacing `Δs` (shown by the bracket on screen), straight-line **Euclidean `k`-NN** commits a **point-cloud jump artifact**, grabbing a node across the hollow interior gap whose normal points opposite! Walking topological **Mesh-Adjacency BFS** never crosses the gap.",
          callout: "Notice the red flipped arrows in Euclidean k-NN vs 100% outward green arrows in Mesh-Adjacency BFS.",
          presetPatch: { mode: "airfoil", airfoilThick: 0.036 },
          visibleLayers: ["airfoil"],
          focusHandles: [],
          hudIndices: [0, 1],
          autoPlay: false,
          camera: { scale: 1.0, nx: 0.50, ny: 0.50 }
        }
      ],
      body: "Drag the airfoil thickness handle (or slider) and inspect the two trailing-edge brackets: blue **`Δs`** marks along-skin sample spacing between neighboring elements, while orange **`t`** marks the hollow airfoil thickness separating upper and lower walls. Whenever `t < Δs`, straight-line **Euclidean `k`-NN** finds the opposite skin closer than the next neighbor on its own side, jumping across the gap and flipping red normals inward. Below, **Mesh-Adjacency BFS** walks connected face-edge links instead of raw distance, staying 100% side-faithful. Inspect the jumps, then answer the Concept Check.",
      tryPrompt:
        "Drag the thickness handle (or slider) to inspect red gap-jump connectors in Euclidean k-NN vs 100% green Mesh-Adjacency BFS, then answer the Concept Check.",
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
          "Why does Euclidean k-NN normal propagation fail on a thin turbine trailing edge or airfoil skin?",
        options: [
          "The trailing edge curvature exceeds machine precision.",
          "When skin thickness t is smaller than surface element spacing Δs, the closest Euclidean neighbor lies on the opposite skin with an opposing normal.",
          "Airfoils do not have a well-defined tangent vector.",
          "Topological coedge pointers delete every second surface triangle."
        ],
        correctIndex: 1,
        hint: "Follow the red dashed jump lines in the top panel: across the thin core, vertical gap t is shorter than chord step Δs along the skin.",
        explanation:
          "In thin-walled geometry, across-wall Euclidean distance t is shorter than along-surface spacing Δs, causing k-NN to jump across the interior gap and invert orientation."
      },
      whyExplanation:
        "On thin aerodynamic skins, the hollow vertical distance t between upper and lower walls shrinks shorter than chordwise spacing Δs. Euclidean k-NN crosses the gap and flips outward normals inward, whereas topological B-Rep coedge traversal follows each skin faithfully.",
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
          body: "Steps 1 and 2 kept implicit distances and thin surface normals faithful. Next we ask where solid metal actually belongs inside a clamped beam pulled by tip force `F`. **SIMP** discretizes the beam into `18×9` **Q4** bilinear elements (`2×2 Gauss quadrature` integrates each `8×8` element stiffness `k₀`, giving element strain energy `u_eᵀ k₀ u_e` between void stiffness `E_min` and solid `E₀`) and computes **adjoint sensitivities `∂c/∂ρ_e`** to minimize compliance `c = fᵀu`. With filtering OFF, Q4 creates fake corner-hinge checkerboards!",
          callout: "Notice alternating dark-and-white squares meet diagonally at single nodes, an artifact impossible to machine cleanly.",
          presetPatch: { mode: "simp", useFilter: false, volFrac: 0.45 },
          visibleLayers: ["simp"],
          focusHandles: [],
          hudIndices: [0, 2],
          autoPlay: true,
          camera: { scale: 1.08, nx: 0.50, ny: 0.48 }
        }
      ],
      body: "Here the cantilevered plate uses an **`18×9` mesh of bilinear `Q4` finite elements** (4-node quads with linear edges) carrying tip **load `F`** on the right edge (drag `F` vertically to redirect the load path). With filtering OFF, the optimizer exploits a numerical flaw: alternating **`1-0-1-0` checkerboard modes** where solid squares meet only at single corner nodes. Bilinear `Q4` shape functions overestimate stiffness across those point hinges, making unbuildable checkerboards look artificially rigid. Watch them emerge, then answer the check.",
      tryPrompt:
        "Watch the unfiltered Q4 mesh develop diagonal checkerboards (and drag Load F along the right edge), then answer the Concept Check.",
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
          "What numerical artifact causes alternating 1-0-1-0 checkerboard patterns when the sensitivity filter is OFF in Q4 SIMP?",
        options: [
          "Bilinear Q4 elements overestimate shear stiffness across single-node corner hinges.",
          "Rigid-body rotation of the clamped left boundary.",
          "Log-sum-exp overflow in smooth-min CSG.",
          "Negative density penalties setting E_e below zero."
        ],
        correctIndex: 0,
        hint: "Look at how solid black Q4 squares meet diagonally at corner nodes: bilinear shape functions make corner-hinged grids artificially stiff.",
        explanation:
          "Bilinear Q4 elements connected only at corner nodes exhibit artificially high stiffness in checkerboard layouts; sensitivity filtering suppresses these spurious high-frequency modes."
      },
      whyExplanation:
        "Unfiltered bilinear Q4 elements overestimate stiffness across single-node corner hinges, letting alternating 1-0-1-0 checkerboards look spuriously rigid numerically while being unmanufacturable in reality.",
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
          body: "Step 3 exposed unfiltered Q4 checkerboards. Turning on the **cone sensitivity filter** (`w(x_i) = r_min − dist`) averages adjoint sensitivities across neighbors within `r_min = 1.5`, carving clean manufacturable ribs. Below the beam, the newly opened **sparkline** plots structural **compliance `fᵀu`** (vertical, lower = stiffer) across **Optimality Criteria (`OC`)** iterations (horizontal), which you can also advance manually in the Inspector via **Step +1 OC**.",
          callout: "Watch compliance drop monotonically along the sparkline as diagonal ribs settle into stiff equilibrium.",
          presetPatch: { mode: "simp", useFilter: true, volFrac: 0.45 },
          visibleLayers: ["simp", "sparkline"],
          focusHandles: [],
          hudIndices: [0, 2],
          autoPlay: true,
          camera: { scale: 1.0, nx: 0.50, ny: 0.50 }
        }
      ],
      body: "Turning **cone sensitivity filtering** ON replaces each cell's raw sensitivity with a distance-weighted average inside radius `r_min = 1.5`, suppressing single-node corner hinges and carving clean diagonal ribs above the live sparkline. **Target volume fraction `Vf`** sets the allowed share of solid material (`0` = empty, `1` = full plate), while **compliance `fᵀu`** measures the total deflection work done under tip load `F` (lower means stiffer). Keeping the filter ON, shift **`Vf`** to `≤ 0.35` or `≥ 0.55` to observe how a leaner truss trades mass for extra deflection.",
      tryPrompt:
        "Keep Cone Filter ON and adjust Target Volume Vf away from 0.45 (to ≤ 0.35 or ≥ 0.55) to compare Compliance fᵀu against weight.",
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
        prompt: "Keep Filter ON and tune Target Volume Vf to ≤ 0.35 or ≥ 0.55 to observe compliance vs weight",
        check: (_sim, params) => {
          const vf = Number(params.volFrac ?? 0.45);
          return Boolean(params.useFilter) && (vf <= 0.35 || vf >= 0.55);
        },
        progressText: (sim, params) =>
          `Filter ${Boolean(params.useFilter) ? "ON ✓" : "OFF (turn ON)"} · Vf = ${Number(params.volFrac ?? 0.45).toFixed(2)} (≤0.35 or ≥0.55) · c = ${sim.simpState.compliance.toFixed(1)}`,
        insight:
          "Filtering enforces a minimum member thickness while lower Vf forces leaner trusses at higher compliance fᵀu."
      },
      whyExplanation:
        "Cone sensitivity filtering couples neighboring Q4 densities within radius r_min, eliminating fake corner hinges and carving clean diagonal ribs ready for CAD export. Reducing volume fraction Vf trims weight while raising compliance fᵀu (more deflection).",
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
      title: "Why Smooth-Min Breaks ||∇φ|| = 1",
      question:
        "Inside the fillet blend zone between a circle and a box, why does polynomial smooth-min push ||∇φ|| strictly below 1?",
      options: [
        "Because smooth-min doubles the radius of both primitives automatically",
        "Because its gradient blends opposing normal vectors h∇d₁ + (1−h)∇d₂, and averaging two different unit directions shortens vector length below 1",
        "Because signed distances become positive everywhere inside the circle",
        "Because Q4 finite elements suppress Eikonal slopes"
      ],
      correctIndex: 1,
      hint: "What is the length of 0.5·u + 0.5·v when unit vectors u and v point in different directions?",
      explanation:
        "By the strict triangle inequality, any convex blend of two distinct unit normals satisfies ||h∇d₁ + (1−h)∇d₂|| < 1. Where primitives face each other oppositely, the gradient can even vanish completely (||∇φ|| = 0).",
      presetPatch: { mode: "csg", sminMethod: "poly", blendK: 0.28 },
      visibleLayers: ["csg"],
      hudIndices: [0, 1]
    },
    {
      id: "lab24-q2-raymarch-consequence",
      title: "Consequence of Eikonal Violation",
      question:
        "Why do exact sphere-tracing ray-marchers and PDE solvers care when ||∇φ|| drops well below 1 inside a smooth-min CSG blend?",
      options: [
        "It forces B-Rep Coedges to disappear from OpenCASCADE",
        "It makes the part weight exactly zero in finite-element solves",
        "Because ||∇φ|| ≠ 1 under- or over-estimates true Euclidean distance to the wall, stalling steps or distorting surface normals and boundary conditions",
        "It changes the SIMP volume fraction Vf from 0.45 to 0.90"
      ],
      correctIndex: 2,
      hint: "Think about trusting φ(x) directly as distance in meters when the slope of φ is only 0.4 instead of 1.0.",
      explanation:
        "When ||∇φ|| < 1, φ changes slower than real Euclidean distance, so signed distance values mislead algorithms expecting exact wall distance (requiring redistancing or winding-number evaluation).",
      presetPatch: { mode: "csg", sminMethod: "lse", blendK: 0.34 },
      visibleLayers: ["csg"],
      hudIndices: [0, 2]
    },
    {
      id: "lab24-q3-thin-wall-condition",
      title: "When Euclidean k-NN Flips Normals",
      question:
        "On a thin airfoil or stamped sheet-metal rib with surface spacing Δs and wall thickness t, when does Euclidean k-NN jump across the gap and flip normals?",
      options: [
        "Only when thickness t exceeds 10 × Δs",
        "Only when the airfoil sits completely vertical at 90°",
        "Never, because Euclidean distance always follows manifold surfaces",
        "Whenever across-gap thickness t shrinks smaller than along-surface neighbor spacing Δs (t < Δs)"
      ],
      correctIndex: 3,
      hint: "Compare the straight-line shortcut across the thin hollow core against the step length along the skin.",
      explanation:
        "Euclidean k-NN checks raw straight-line distance in ℝ²/ℝ³. As soon as wall thickness t < Δs, the opposite skin lies closer than the next node on the same side, causing k-NN to jump the gap and invert normals.",
      presetPatch: { mode: "airfoil", airfoilThick: 0.032 },
      visibleLayers: ["airfoil"],
      hudIndices: [0, 1]
    },
    {
      id: "lab24-q4-simp-penalty",
      title: "Purpose of SIMP Penalization ρ^p (p = 3)",
      question:
        "In SIMP stiffness interpolation E_e(ρ_e) = E_min + ρ_e^p (E₀ − E_min) with p = 3, why raise density ρ_e to the 3rd power?",
      options: [
        "To penalize intermediate gray densities (yielding low stiffness per unit weight) so the optimizer pushes cells toward crisp solid (1) or void (0)",
        "To force every element in the beam to stay uniformly at ρ_e = 0.5 gray",
        "To eliminate the left clamped wall boundary condition",
        "To double element compliance c = fᵀu automatically"
      ],
      correctIndex: 0,
      hint: "Check 0.5³ = 0.125: a half-density gray cell pays 50% of the mass budget for only 12.5% of the stiffness!",
      explanation:
        "With p = 3, intermediate gray material gives poor stiffness-to-weight efficiency (0.5³ = 0.125 stiffness for 0.50 mass). That pushes the Optimality Criteria solver cleanly toward manufacturable 0/1 solid-and-void trusses.",
      presetPatch: { mode: "simp", volFrac: 0.45, useFilter: true },
      visibleLayers: ["simp", "sparkline"],
      hudIndices: [0, 2]
    },
    {
      id: "lab24-q5-compliance-volume",
      title: "Compliance vs Volume Fraction Tradeoff",
      question:
        "In the filtered Q4 SIMP cantilever beam, what happens physically to tip compliance c = fᵀu (inverse stiffness) when you reduce target volume fraction Vf from 0.55 down to 0.30?",
      options: [
        "Compliance drops toward zero because a lighter beam deflects less",
        "Compliance increases because removing solid load-bearing material makes the leaner truss bend farther under the same tip force F",
        "Compliance stays identical because only density ρ_e = 0 cells carry force",
        "Diagonal checkerboards return automatically even with cone filtering ON"
      ],
      correctIndex: 1,
      hint: "Remember compliance c = fᵀu equals work done by the tip load: larger tip deflection u means larger c (less stiff).",
      explanation:
        "Removing material reduces cross-sectional load path area, allowing larger deflection u under the same tip force F and therefore higher compliance c = fᵀu. Topology optimization traces the optimal stiffness-vs-weight Pareto curve.",
      presetPatch: { mode: "simp", volFrac: 0.30, useFilter: true },
      visibleLayers: ["simp", "sparkline"],
      hudIndices: [0, 2]
    }
  ],
  diveDeeper: [
    {
      id: "eikonal-smin",
      title: "Eikonal PDE & Gradient Collapse in Smooth-Min CSG",
      category: "theory",
      formula: "\\operatorname{smin}_k(d_1, d_2) = d_2 + (d_1 - d_2)h - k\\,h(1-h), \\quad h = \\operatorname{clamp}\\!\\left(\\frac{1}{2} + \\frac{d_2 - d_1}{2k},\\,0,\\,1\\right)",
      markdown:
        "Because $\\nabla \\operatorname{smin}_k = h\\nabla d_1 + (1-h)\\nabla d_2$, whenever two primitive normals oppose ($\\nabla d_1 \\cdot \\nabla d_2 < 1$) inside the blend band $|d_1 - d_2| < k$, we strictly get $\\|\\nabla \\operatorname{smin}_k\\| < 1$. Downstream ray-marchers and PDE boundary conditions that assume unit Eikonal gradients require redistancing or exact winding-number queries [@jacobson2013; @barill2018].",
      citations: ["jacobson2013", "barill2018"]
    },
    {
      id: "brep-normal-repair",
      title: "Topological Coedge Traversal vs Euclidean Proximity",
      category: "systems",
      markdown:
        "In [@occt] B-Rep kernels, every face boundary loop carries oriented `Coedge` pointers sharing topological vertices. Propagating orientation via face-edge BFS (Mesh-Adjacency BFS) follows manifold adjacency rather than $\\mathbb{R}^2$ Euclidean distance, preventing thin-wall normal inversion on turbine trailing edges, stamped sheet metal, and micro-channels.",
      citations: ["occt", "jacobson2013"]
    },
    {
      id: "simp-oc-math",
      title: "Exact Q4 Gauss Quadrature & Optimality Criteria",
      category: "theory",
      formula: "k_0 = \\int_{-1}^1 \\int_{-1}^1 B(\\xi,\\eta)^T D\\, B(\\xi,\\eta)\\, |J|\\, d\\xi\\, d\\eta, \\quad \\rho_e^{\\text{new}} = \\rho_e \\sqrt{\\frac{-\\widehat{\\partial c / \\partial \\rho_e}}{\\lambda\\, v_e}}",
      markdown:
        "Integrating the bilinear Q4 element with $2\\times 2$ Gauss quadrature [@hughes2000fem] yields an $8\\times 8$ symmetric positive semidefinite matrix with $3$ zero rigid-body eigenvalues and $5$ positive deformation modes. Each Optimality Criteria step [@bendsoe2003] solves $K(\\rho)u = f$ and bisects the volume Lagrange multiplier $\\lambda > 0$ to enforce $\\frac{1}{N}\\sum_e \\rho_e = V_f$ to $< 10^{-4}$.",
      citations: ["bendsoe2003", "hughes2000fem"]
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
