import katex from "katex";
import { describe, expect, it } from "vitest";
import { extractCiteKeys, extractMathBlocks } from "../../components/Rich";
import { CITATIONS } from "../../data/citations";
import { lab56ActDiffusionLineage } from "../../labs/pillar5/lab56ActDiffusionLineage";
import { lab57EdgeSplitCompute } from "../../labs/pillar5/lab57EdgeSplitCompute";
import type { LabDefinition, SafeRect } from "../../types/lab";
import {
  EDGE_HARDWARE_SPECS,
  VLA_LINEAGE_MODELS,
  calibrateKlEntropyThreshold,
  computeActEnsembleWeights,
  computeSqnrDb,
  evaluateActivationQuantizationSweep,
  evaluateEdgeRoofline,
  evaluateVlaParetoBudget,
  generateHeavyTailActivations,
  quantizeAffineInt8,
  simulateActEnsemble,
  simulateDiffusionPolicy,
  simulatePendulumControlLoop
} from "../policyLineageEdge";

describe("policyLineageEdge — Pillar 5.6 & 5.7 math, quantization & real-time control", () => {
  it("computes normalized ACT weights exp(-m*j) summing to 1 and captures obstacle collision on mode flip / z=0 collapse", () => {
    for (const m of [0.005, 0.02, 0.15, 0.6]) {
      const w = computeActEnsembleWeights(16, m);
      expect(w).toHaveLength(16);
      const sum = w.reduce((a, b) => a + b, 0);
      expect(sum).toBeCloseTo(1.0, 12);
      for (let j = 1; j < w.length; j++) {
        expect(w[j]).toBeLessThanOrEqual(w[j - 1]);
      }
    }

    // Single consistent mode z = +1.5 avoids obstacle
    const clearRight = simulateActEnsemble({
      latentZ: 1.5,
      klBeta: 0.0,
      ensembleM: 0.02,
      modeSwitch: false
    });
    expect(clearRight.collided).toBe(false);
    expect(clearRight.minObstacleDist).toBeGreaterThan(clearRight.obstacleRadius);

    // z = 0 hits obstacle dead-center
    const zZeroCrash = simulateActEnsemble({
      latentZ: 0.0,
      klBeta: 0.0,
      ensembleM: 0.02,
      modeSwitch: false
    });
    expect(zZeroCrash.collided).toBe(true);
    expect(zZeroCrash.minObstacleDist).toBeLessThan(0.05);

    // High beta posterior collapse pulls z_eff -> 0 and crashes
    const betaCollapse = simulateActEnsemble({
      latentZ: 1.5,
      klBeta: 1.8,
      ensembleM: 0.02,
      modeSwitch: false
    });
    expect(betaCollapse.posteriorCollapsed).toBe(true);
    expect(betaCollapse.collided).toBe(true);

    // Switching modes across consecutive chunks averages Left + Right straight into obstacle
    const modeFlipCrash = simulateActEnsemble({
      latentZ: 1.5,
      klBeta: 0.1,
      ensembleM: 0.01,
      modeSwitch: true
    });
    expect(modeFlipCrash.collided).toBe(true);
    expect(modeFlipCrash.minObstacleDist).toBeLessThan(modeFlipCrash.obstacleRadius);
  });

  it("reduces trajectory RMSE via DDIM reverse process and preserves sharper reversal peaks with Temporal Attention vs 1D Conv", () => {
    const res = simulateDiffusionPolicy({
      ddimSteps: 10,
      backbone: "attention",
      cornerAmp: 0.9,
      obsHorizon: 2,
      predHorizon: 32,
      execHorizon: 8
    });

    expect(res.finalRmse).toBeLessThan(res.initialRmse * 0.25);
    expect(res.convFinalRmse).toBeLessThan(res.initialRmse * 0.35);
    expect(res.peakPreservedAttn).toBeGreaterThan(res.peakPreservedConv);
    expect(res.cornerSharpnessAttn).toBeGreaterThan(res.cornerSharpnessConv);
    expect(res.attnFinalRmse).toBeLessThan(res.convFinalRmse);
  });

  it("includes all 7 2026 VLA/WAM models and evaluates latency/VRAM Pareto budgets", () => {
    expect(VLA_LINEAGE_MODELS.map((m) => m.name)).toEqual([
      "RT-2",
      "OpenVLA",
      "π0-FAST",
      "OpenVLA-OFT",
      "SmolVLA",
      "π0.5",
      "DreamZero (14B)"
    ]);
    const tight = evaluateVlaParetoBudget(25, 8);
    expect(tight.feasibleIds).toContain("smolvla");
    expect(tight.feasibleIds).toContain("pi05");
    expect(tight.feasibleIds).not.toContain("rt2");
    expect(tight.fastestFeasible?.id).toBe("smolvla");
  });

  it("matches exact Jetson Xavier NX / Orin Nano Super / Thor Roofline specs and bottleneck physics", () => {
    expect(EDGE_HARDWARE_SPECS.xavier_nx.int8Tops).toBe(21);
    expect(EDGE_HARDWARE_SPECS.xavier_nx.bandwidthGBs).toBe(51.2);
    expect(EDGE_HARDWARE_SPECS.orin_nano_super.int8Tops).toBe(67);
    expect(EDGE_HARDWARE_SPECS.orin_nano_super.bandwidthGBs).toBe(102);
    expect(EDGE_HARDWARE_SPECS.thor.fp4Tflops).toBe(2070);
    expect(EDGE_HARDWARE_SPECS.thor.bandwidthGBs).toBe(273);

    const xavier = evaluateEdgeRoofline({
      hardwareId: "xavier_nx",
      modelParamsB: 3.0,
      precision: "INT8",
      vlaCacheReuse: 0.0
    });
    expect(xavier.ridgeIntensity).toBeCloseTo((21 / 51.2) * 1000, 6);
    expect(xavier.latencyMs).toBeCloseTo(Math.max(xavier.computeMs, xavier.bandwidthMs), 10);

    const thorFp4 = evaluateEdgeRoofline({
      hardwareId: "thor",
      modelParamsB: 7.0,
      precision: "FP4",
      vlaCacheReuse: 0.5
    });
    expect(thorFp4.ridgeIntensity).toBeCloseTo((2070 / 273) * 1000, 6);
    expect(thorFp4.bottleneck).toBe("Memory-Bound");
    expect(thorFp4.maxControlHz).toBeGreaterThan(xavier.maxControlHz * 4);

    // BitVLA + VLA-Cache speeds up Orin Nano Super substantially vs FP16 uncached
    const orinFp16 = evaluateEdgeRoofline({
      hardwareId: "orin_nano_super",
      modelParamsB: 3.0,
      precision: "FP16",
      vlaCacheReuse: 0.0
    });
    const orinBitVla = evaluateEdgeRoofline({
      hardwareId: "orin_nano_super",
      modelParamsB: 3.0,
      precision: "BitVLA",
      vlaCacheReuse: 0.65
    });
    expect(orinBitVla.maxControlHz).toBeGreaterThan(orinFp16.maxControlHz * 3);
  });

  it("achieves strictly higher INT8 SQNR via KL-Entropy calibration than Min-Max on 512 heavy-tailed activations", () => {
    const acts = generateHeavyTailActivations(512, 2026);
    expect(acts).toHaveLength(512);

    const cal = calibrateKlEntropyThreshold(acts);
    expect(cal.optimalAlpha).toBeLessThan(cal.minMaxAlpha);

    const sweep = evaluateActivationQuantizationSweep(cal.optimalAlpha);
    expect(sweep.klCoreSqnrDb).toBeGreaterThan(sweep.minMaxCoreSqnrDb + 5.0);
    expect(sweep.coreSqnrGainDb).toBeGreaterThan(5.0);
    expect(sweep.klQuant.scale).toBeLessThan(sweep.minMaxQuant.scale * 0.6);

    // Verify computeSqnrDb exact formula parity on uniform/clipped vectors
    const manualSqnr = computeSqnrDb(acts, sweep.klQuant.dequantized);
    expect(sweep.klQuant.sqnrDb).toBeCloseTo(manualSqnr, 12);
    const minMaxRes = quantizeAffineInt8(acts, cal.minMaxAlpha);
    expect(minMaxRes.sqnrDb).toBeCloseTo(computeSqnrDb(acts, minMaxRes.dequantized), 12);
  });

  it("stabilizes 100 Hz pendulum during 200 ms Wi-Fi dropout under AsyncVLA while Python GC and unbuffered remote fall over", () => {
    const res = simulatePendulumControlLoop({
      mode: "async_vla",
      dropoutMs: 200,
      theta0: 0.14
    });

    expect(res.deterministicRt.stabilized).toBe(true);
    expect(res.deterministicRt.fellOver).toBe(false);

    expect(res.asyncVla.stabilized).toBe(true);
    expect(res.asyncVla.fellOver).toBe(false);
    expect(res.asyncVla.maxLatencyMs).toBeLessThan(15);

    expect(res.pythonGc.fellOver).toBe(true);
    expect(res.pythonGc.stabilized).toBe(false);

    expect(res.unbufferedRemote.fellOver).toBe(true);
    expect(res.unbufferedRemote.stabilized).toBe(false);
  });
});

describe("Pillar 5.6 & 5.7 Lab Contracts (KaTeX, Citations, Presets, Handles, HUD)", () => {
  const LABS: LabDefinition<any>[] = [lab56ActDiffusionLineage, lab57EdgeSplitCompute];
  const dummySafe: SafeRect = {
    x: 0,
    y: 0,
    w: 900,
    h: 560,
    cx: 450,
    cy: 280,
    fullW: 900,
    fullH: 560
  };

  it("satisfies metadata, strict KaTeX, verified citations, presets, steps, handles, and HUD invariants", () => {
    expect(LABS.map((l) => l.code)).toEqual(["5.6", "5.7"]);
    expect(LABS.map((l) => l.slug)).toEqual([
      "act-diffusion-policy-lineage",
      "edge-split-compute-determinism"
    ]);
    expect(LABS.map((l) => l.previewKind)).toEqual(["diffusion", "roofline"]);

    for (const lab of LABS) {
      expect(lab.pillarId).toBe("pillar5");
      expect(lab.presets.length).toBeGreaterThanOrEqual(3);
      expect(lab.steps).toHaveLength(4);
      expect(lab.steps.filter((s) => Boolean(s.microCheck)).length).toBeGreaterThanOrEqual(1);
      expect(lab.diveDeeper.length).toBeGreaterThanOrEqual(3);

      for (const k of lab.landmarkPapers) {
        expect(CITATIONS[k], `${lab.code} missing landmarkPaper ${k}`).toBeDefined();
      }

      for (const step of lab.steps) {
        for (const k of extractCiteKeys(step.body)) {
          expect(CITATIONS[k], `${lab.code} missing step cite ${k}`).toBeDefined();
        }
        for (const blk of extractMathBlocks(step.body)) {
          const html = katex.renderToString(blk.tex, { displayMode: blk.display, throwOnError: true });
          expect(html).not.toContain("katex-error");
        }
        for (const blk of extractMathBlocks(step.tryPrompt)) {
          const html = katex.renderToString(blk.tex, { displayMode: blk.display, throwOnError: true });
          expect(html).not.toContain("katex-error");
        }
      }

      for (const dd of lab.diveDeeper) {
        for (const k of dd.citations ?? []) {
          expect(CITATIONS[k], `${lab.code} missing dd cite ${k}`).toBeDefined();
        }
        for (const k of extractCiteKeys(dd.markdown)) {
          expect(CITATIONS[k], `${lab.code} missing dd markdown cite ${k}`).toBeDefined();
        }
        for (const blk of extractMathBlocks(dd.markdown)) {
          const html = katex.renderToString(blk.tex, { displayMode: blk.display, throwOnError: true });
          expect(html).not.toContain("katex-error");
        }
        if (dd.formula) {
          const html = katex.renderToString(dd.formula, { displayMode: true, throwOnError: true });
          expect(html).not.toContain("katex-error");
        }
      }

      // Check every preset mode/view for valid HUD (3..6) and Handles (2..4)
      for (const preset of lab.presets) {
        const params = { ...lab.defaultParams, ...preset.params };
        const sim = lab.initSim(params);
        const hud = lab.getHud(sim, params, 0, 0);
        expect(hud.length, `${lab.code} preset ${preset.id} HUD`).toBeGreaterThanOrEqual(3);
        expect(hud.length, `${lab.code} preset ${preset.id} HUD`).toBeLessThanOrEqual(6);

        const handles = lab.getHandles?.(dummySafe, {
          sim,
          params,
          stepIndex: 0,
          time: 0,
          dt: 0.02,
          playing: false,
          hoveredHandle: null,
          activeHandle: null
        });
        expect(handles, `${lab.code} preset ${preset.id} handles`).toBeDefined();
        expect(handles!.length).toBeGreaterThanOrEqual(2);
        expect(handles!.length).toBeLessThanOrEqual(4);

        for (const h of handles!) {
          lab.onDrag?.(
            h.id,
            {
              x: h.x + 18,
              y: h.y - 12,
              dx: 18,
              dy: -12,
              safe: dummySafe,
              params,
              time: 0
            },
            sim
          );
        }
        lab.stepSim?.(sim, 0.02, params, 0.02);
      }
    }
  });
});
