import { describe, expect, it } from "vitest";
import { computeSafeRect } from "../../components/DraftingCanvas";
import { PALETTE } from "../../components/canvasPrimitives";
import { lab01Conservation } from "../foundations/lab01Conservation";
import { lab02FlowMatching } from "../foundations/lab02FlowMatching";
import { lab03AdjointsConformal } from "../foundations/lab03AdjointsConformal";
import { lab04PdeArchetypes } from "../foundations/lab04PdeArchetypes";
import { lab05SymplecticEquivariance } from "../foundations/lab05SymplecticEquivariance";
import { labG5CausalScmCitris } from "../geomDynamical/labG5CausalScmCitris";
import { labM1DecisionKl } from "../mlTheory/labM1DecisionKl";
import { lab16FvmFdmLbm } from "../pillar1/lab16FvmFdmLbm";
import { computeTopKSubsetSampling } from "../../sim/discreteSamplingCore";
import { computeCausalScmAndCitris } from "../../sim/dynamicalCausalSeqCore";
import { runLab07Comparison } from "../../sim/foundationsControlSys";
import { computeDecisionKl } from "../../sim/mlTheoryCore";
import { computeBnnVsEnsembleOod } from "../../sim/mlTheoryPartB";
import { computeMdpBellmanAndGae } from "../../sim/rlMetaLlmCore";

interface RectRecord {
  x: number;
  y: number;
  w: number;
  h: number;
  fillStyle: string;
}

interface LineRecord {
  x1: number;
  y1: number;
  x2: number;
  y2: number;
  strokeStyle: string;
  lineWidth: number;
}

function createGeomRecorder() {
  const fillRects: RectRecord[] = [];
  const roundRects: RectRecord[] = [];
  const lines: LineRecord[] = [];
  const texts: { text: string; x: number; y: number }[] = [];
  let fillStyle = "#000000";
  let strokeStyle = "#000000";
  let lineWidth = 1;
  let lastRoundRect: { x: number; y: number; w: number; h: number } | null = null;
  let lastMoveTo: { x: number; y: number } | null = null;
  let pendingSegments: { x1: number; y1: number; x2: number; y2: number }[] = [];
  const stack: { fillStyle: string; strokeStyle: string; lineWidth: number }[] = [];
  const grad = { addColorStop() {} };

  const ctx: Record<string, any> = {
    get fillStyle() {
      return fillStyle;
    },
    set fillStyle(v: unknown) {
      fillStyle = typeof v === "string" ? v : "";
    },
    get strokeStyle() {
      return strokeStyle;
    },
    set strokeStyle(v: unknown) {
      strokeStyle = typeof v === "string" ? v : "";
    },
    get lineWidth() {
      return lineWidth;
    },
    set lineWidth(v: number) {
      lineWidth = v;
    },
    lineCap: "butt",
    lineJoin: "miter",
    miterLimit: 10,
    globalAlpha: 1,
    globalCompositeOperation: "source-over",
    font: "11px Inter, sans-serif",
    textAlign: "left",
    textBaseline: "alphabetic",
    shadowColor: "transparent",
    shadowBlur: 0,
    shadowOffsetX: 0,
    shadowOffsetY: 0,
    save() {
      stack.push({ fillStyle, strokeStyle, lineWidth });
    },
    restore() {
      const prev = stack.pop();
      if (prev) {
        fillStyle = prev.fillStyle;
        strokeStyle = prev.strokeStyle;
        lineWidth = prev.lineWidth;
      }
    },
    translate() {},
    scale() {},
    rotate() {},
    transform() {},
    setTransform() {},
    resetTransform() {},
    beginPath() {
      lastRoundRect = null;
      lastMoveTo = null;
      pendingSegments = [];
    },
    closePath() {},
    moveTo(x: number, y: number) {
      lastMoveTo = { x, y };
    },
    lineTo(x: number, y: number) {
      if (lastMoveTo) {
        pendingSegments.push({ x1: lastMoveTo.x, y1: lastMoveTo.y, x2: x, y2: y });
      }
      lastMoveTo = { x, y };
    },
    arc() {},
    arcTo(x1: number, y1: number, x2: number, y2: number, r: number) {
      void r;
      if (lastMoveTo && !lastRoundRect) {
        lastRoundRect = {
          x: Math.min(lastMoveTo.x, x1, x2),
          y: Math.min(lastMoveTo.y, y1, y2),
          w: Math.max(lastMoveTo.x, x1, x2) - Math.min(lastMoveTo.x, x1, x2),
          h: Math.max(lastMoveTo.y, y1, y2) - Math.min(lastMoveTo.y, y1, y2)
        };
      } else if (lastRoundRect) {
        const minX = Math.min(lastRoundRect.x, x1, x2);
        const minY = Math.min(lastRoundRect.y, y1, y2);
        const maxX = Math.max(lastRoundRect.x + lastRoundRect.w, x1, x2);
        const maxY = Math.max(lastRoundRect.y + lastRoundRect.h, y1, y2);
        lastRoundRect = { x: minX, y: minY, w: maxX - minX, h: maxY - minY };
      }
      lastMoveTo = { x: x2, y: y2 };
    },
    ellipse() {},
    quadraticCurveTo() {},
    bezierCurveTo() {},
    rect() {},
    roundRect(x: number, y: number, w: number, h: number) {
      lastRoundRect = { x, y, w, h };
    },
    fill() {
      if (lastRoundRect) {
        roundRects.push({ ...lastRoundRect, fillStyle });
      }
    },
    stroke() {
      for (const seg of pendingSegments) {
        lines.push({ ...seg, strokeStyle, lineWidth });
      }
    },
    clip() {},
    fillRect(x: number, y: number, w: number, h: number) {
      fillRects.push({ x, y, w, h, fillStyle });
    },
    strokeRect() {},
    clearRect() {},
    setLineDash() {},
    getLineDash() {
      return [];
    },
    fillText(text: string, x: number, y: number) {
      texts.push({ text: String(text ?? ""), x, y });
    },
    strokeText() {},
    measureText(text: string) {
      return { width: String(text ?? "").length * 6 };
    },
    createLinearGradient() {
      return grad;
    },
    createRadialGradient() {
      return grad;
    },
    createPattern() {
      return null;
    },
    drawImage() {},
    getImageData() {
      return { data: new Uint8ClampedArray(4), width: 1, height: 1 };
    },
    putImageData() {}
  };

  return { ctx: ctx as unknown as CanvasRenderingContext2D, fillRects, roundRects, lines, texts };
}

describe("Cross-lab fixed-scale bar & metric regression audit", () => {
  const safe = computeSafeRect(1440, 900, false, "guided", 164);

  it("dynamically scales Lab M.1 y-axis in nats with unclipped stacking and exact H[p] proportion", () => {
    const muVals = [-3.0, -1.5, 0.0, 1.45, 3.0];
    const sigmaVals = [0.25, 0.55, 1.25, 2.5];
    const sameCeilingHpHeights: number[] = [];

    for (const muQ of muVals) {
      for (const sigmaQ of sigmaVals) {
        const params = { ...labM1DecisionKl.defaultParams, view: "kl", muQ, sigmaQ };
        const sim = labM1DecisionKl.initSim(params);
        const res = computeDecisionKl({
          muQ: sim.muQ,
          sigmaQ: sim.sigmaQ,
          lambda: sim.lambdaReject,
          L12: sim.l12,
          L21: sim.l21,
          pi1: sim.pi1,
          rho: sim.rho
        });
        const rec = createGeomRecorder();
        labM1DecisionKl.draw(rec.ctx, safe, {
          sim,
          params,
          stepIndex: 0,
          time: 0,
          dt: 0.016,
          playing: false,
          hoveredHandle: null,
          activeHandle: null,
          mode: "sandbox",
          focusHandles: []
        });
        const blueBar = rec.fillRects.find((r) => r.fillStyle === PALETTE.blue);
        const purpleBar = rec.fillRects.find((r) => r.fillStyle === PALETTE.purple);
        const amberBar = rec.fillRects.find((r) => r.fillStyle === PALETTE.amber);
        expect(blueBar, `missing H[p] blue bar for muQ=${muQ}, sigmaQ=${sigmaQ}`).toBeDefined();
        expect(purpleBar, `missing H(p,q) purple bar for muQ=${muQ}, sigmaQ=${sigmaQ}`).toBeDefined();
        expect(amberBar, `missing KL(p||q) amber bar for muQ=${muQ}, sigmaQ=${sigmaQ}`).toBeDefined();

        // Explicit "nats" unit label and numeric y-axis ticks must be drawn
        expect(rec.texts.some((t) => t.text === "nats")).toBe(true);
        expect(rec.texts.some((t) => t.text === "0")).toBe(true);

        // No clipping: H(p,q) bar height === H[p] bar height + KL(p||q) bar height
        expect(Math.abs(purpleBar!.h - (blueBar!.h + amberBar!.h))).toBeLessThan(0.5);

        // True scale ratio matches computeDecisionKl exactly across every dynamic yAxisMax
        const geomRatio = blueBar!.h / purpleBar!.h;
        const mathRatio = res.entropyP / res.crossEntropy;
        expect(Math.abs(geomRatio - mathRatio)).toBeLessThan(1e-2);

        if (sigmaQ === 1.25 && Math.abs(muQ) <= 0.5) {
          sameCeilingHpHeights.push(blueBar!.h);
        }
      }
    }

    // Verify strictly constant pixel height when yAxisMax ceiling does not need to step up
    for (const muQ of [-0.5, 0.0, 0.5]) {
      const params = { ...labM1DecisionKl.defaultParams, view: "kl", muQ, sigmaQ: 1.25 };
      const sim = labM1DecisionKl.initSim(params);
      const rec = createGeomRecorder();
      labM1DecisionKl.draw(rec.ctx, safe, {
        sim,
        params,
        stepIndex: 0,
        time: 0,
        dt: 0.016,
        playing: false,
        hoveredHandle: null,
        activeHandle: null,
        mode: "sandbox",
        focusHandles: []
      });
      const blueBar = rec.fillRects.find((r) => r.fillStyle === PALETTE.blue);
      expect(blueBar).toBeDefined();
      sameCeilingHpHeights.push(blueBar!.h);
    }
    const refH = sameCeilingHpHeights[0];
    for (const h of sameCeilingHpHeights) {
      expect(Math.abs(h - refH)).toBeLessThan(1e-6);
    }

    // Verify y-axis ceiling visibly scales upward when cross-entropy grows (e.g., muQ=3, sigmaQ=0.25)
    const highParams = { ...labM1DecisionKl.defaultParams, view: "kl", muQ: 3.0, sigmaQ: 0.25 };
    const highSim = labM1DecisionKl.initSim(highParams);
    const highRec = createGeomRecorder();
    labM1DecisionKl.draw(highRec.ctx, safe, {
      sim: highSim,
      params: highParams,
      stepIndex: 0,
      time: 0,
      dt: 0.016,
      playing: false,
      hoveredHandle: null,
      activeHandle: null,
      mode: "sandbox",
      focusHandles: []
    });
    expect(highRec.texts.some((t) => /^\d+$/.test(t.text) && Number(t.text) >= 16)).toBe(true);
    expect(highRec.texts.some((t) => t.text.includes("↑"))).toBe(false);
  });

  it("attaches Inspector components on Foundations Labs 0.1 through 0.5", () => {
    for (const lab of [
      lab01Conservation,
      lab02FlowMatching,
      lab03AdjointsConformal,
      lab04PdeArchetypes,
      lab05SymplecticEquivariance
    ]) {
      expect(lab.Inspector, `${lab.code} must attach Inspector`).toBeDefined();
    }
  });

  it("varies Lab 0.7 Cart-Pole DARE maxEigMag when lqrQ changes", () => {
    const base = {
      start: { x: -0.86, y: 0.02 },
      goal: { x: 0.86, y: 0.0 },
      obs: { x: 0.0, y: 0.0 },
      obsR: 0.24,
      kp: 8.5,
      ki: 0.9,
      kd: 4.2,
      tauMs: 30,
      uMax: 6.0,
      lqrR: 0.25,
      mppiLambda: 0.9
    };
    const lowQ = runLab07Comparison({ ...base, lqrQ: 2.0 });
    const highQ = runLab07Comparison({ ...base, lqrQ: 16.0 });
    expect(Math.abs(highQ.cartPoleDare.maxEigMag - lowQ.cartPoleDare.maxEigMag)).toBeGreaterThan(1e-4);
  });

  it("keeps Lab 1.6 24 GB cap line and FVM bar width constant across voxelSizeMm = 2.0 vs 0.4", () => {
    const measureVram = (voxelSizeMm: number) => {
      const params = { ...lab16FvmFdmLbm.defaultParams, mode: "vram_trap", voxelSizeMm };
      const sim = lab16FvmFdmLbm.initSim(params);
      const rec = createGeomRecorder();
      lab16FvmFdmLbm.draw(rec.ctx, safe, {
        sim,
        params,
        stepIndex: 0,
        time: 0,
        dt: 0.016,
        playing: false,
        hoveredHandle: null,
        activeHandle: null,
        mode: "sandbox",
        focusHandles: []
      });
      const fvmBar = rec.roundRects.find((r) => r.fillStyle === PALETTE.green);
      const capLine = rec.lines.find(
        (l) => l.strokeStyle === PALETTE.ink && l.lineWidth === 2 && Math.abs(l.x1 - l.x2) < 1e-6 && l.y2 > safe.y + safe.h * 0.5
      );
      expect(fvmBar).toBeDefined();
      expect(capLine).toBeDefined();
      return { fvmW: fvmBar!.w, capX: capLine!.x1 };
    };

    const coarse = measureVram(2.0);
    const fine = measureVram(0.4);
    expect(Math.abs(fine.fvmW - coarse.fvmW)).toBeLessThan(1e-6);
    expect(Math.abs(fine.capX - coarse.capX)).toBeLessThan(1e-6);
  });

  it("conserves Lab D.5 Top-K relaxed inclusion sum strictly at cold tau = 0.08, kSelect = 4", () => {
    const res = computeTopKSubsetSampling({ kSelect: 4, tau: 0.08 });
    const total = res.relaxedInclusion.reduce((a, b) => a + b, 0);
    expect(Math.abs(total - 4)).toBeLessThan(1e-9);
    for (const p of res.relaxedInclusion) {
      expect(p).toBeGreaterThanOrEqual(0);
      expect(p).toBeLessThanOrEqual(1);
    }
  });

  it("tracks Lab G.5 mixAngle & interventionRate and draws Simpson Obs/Do bars on opposite sides of zero", () => {
    const unmixed = computeCausalScmAndCitris({ mixAngle: 0.0, interventionRate: 0.5, causalBeta: -0.5, confounderStrength: 1.2 });
    const mixed = computeCausalScmAndCitris({ mixAngle: 0.75, interventionRate: 0.5, causalBeta: -0.5, confounderStrength: 1.2 });
    const noInt = computeCausalScmAndCitris({ mixAngle: 0.65, interventionRate: 0.0, causalBeta: -0.5, confounderStrength: 1.2 });

    expect(Math.abs(mixed.unintervenedCrossCorr[0][1] - unmixed.unintervenedCrossCorr[0][1])).toBeGreaterThan(0.01);
    expect(mixed.citrisIdentifiability).toBeGreaterThan(noInt.citrisIdentifiability + 0.15);

    const params = {
      ...labG5CausalScmCitris.defaultParams,
      view: "scm",
      causalBeta: -0.5,
      confounderStrength: 1.4
    };
    const sim = labG5CausalScmCitris.initSim(params);
    const rec = createGeomRecorder();
    labG5CausalScmCitris.draw(rec.ctx, safe, {
      sim,
      params,
      stepIndex: 0,
      time: 0,
      dt: 0.016,
      playing: false,
      hoveredHandle: null,
      activeHandle: null,
      mode: "sandbox",
      focusHandles: []
    });

    const obsBar = rec.fillRects.find((r) => r.fillStyle === PALETTE.blue);
    const doBar = rec.fillRects.find((r) => r.fillStyle === PALETTE.orange);
    expect(obsBar).toBeDefined();
    expect(doBar).toBeDefined();
    // Positive Obs bar starts at zeroX (right side); negative Do bar ends at zeroX (left side)
    expect(obsBar!.x).toBeGreaterThan(doBar!.x + doBar!.w - 1e-6);
  });

  it("varies Lab M.7 bnnPredictiveVar across klWeight = 0.02 vs 0.50", () => {
    const lowKl = computeBnnVsEnsembleOod({ klWeight: 0.02 });
    const highKl = computeBnnVsEnsembleOod({ klWeight: 0.5 });
    const maxDiff = Math.max(
      ...lowKl.bnnPredictiveVar.map((v, i) => Math.abs(v - highKl.bnnPredictiveVar[i]))
    );
    expect(maxDiff).toBeGreaterThan(1e-3);
  });

  it("computes non-zero Lab R.2 GAE stats at non-grid gaeLambda = 0.43", () => {
    const res = computeMdpBellmanAndGae({ gaeLambda: 0.43 });
    expect(res.gaeVariance).toBeGreaterThan(0);
    expect(res.gaeMse).toBeGreaterThan(0);
  });
});
