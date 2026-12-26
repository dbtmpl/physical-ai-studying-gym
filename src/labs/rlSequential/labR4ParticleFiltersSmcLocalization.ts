import React from "react";
import {
  PALETTE,
  clamp,
  computeResponsiveTwoPanels,
  drawDragHandle,
  drawPanelFrame,
  isHandleFocused
} from "../../components/canvasPrimitives";
import { computeParticleFilterSmcCorridor } from "../../sim/dynamicalCausalSeqCore";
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

export interface LabR4Sim {
  view: "corridor" | "neff";
  stepCount: number;
  numParticles: number;
  motionNoise: number;
  sensorNoise: number;
  resampleThreshold: number;
  lastParamsKey: string;
}

const DEFAULT_PARAMS: LabParams = {
  view: "corridor",
  stepCount: 1,
  numParticles: 120,
  motionNoise: 0.18,
  sensorNoise: 0.35,
  resampleThreshold: 0.5
};

const CORRIDOR_LEN = 12.0;

function toSimParams(params: LabParams): LabR4Sim {
  const viewRaw = String(params.view ?? "corridor");
  const view: "corridor" | "neff" = viewRaw === "neff" ? "neff" : "corridor";
  const stepCount = clamp(Math.round(Number(params.stepCount ?? 1)), 0, 12);
  const numParticles = clamp(Math.round(Number(params.numParticles ?? 120)), 20, 200);
  const motionNoise = clamp(Number(params.motionNoise ?? 0.18), 0.02, 0.5);
  const sensorNoise = clamp(Number(params.sensorNoise ?? 0.35), 0.15, 0.8);
  const resampleThreshold = clamp(Number(params.resampleThreshold ?? 0.5), 0.0, 0.9);
  const lastParamsKey = `${view}|${stepCount}|${numParticles}|${motionNoise.toFixed(3)}|${sensorNoise.toFixed(3)}|${resampleThreshold.toFixed(3)}`;
  return {
    view,
    stepCount,
    numParticles,
    motionNoise,
    sensorNoise,
    resampleThreshold,
    lastParamsKey
  };
}

function syncSimWithParams(sim: LabR4Sim, params: LabParams): void {
  const next = toSimParams(params);
  if (sim.lastParamsKey !== next.lastParamsKey) {
    Object.assign(sim, next);
  }
}

function estimateInnerBox(panel: { x: number; y: number; w: number; h: number }) {
  const headerH = panel.h < 148 ? (panel.h < 120 ? 19 : 22) : panel.w < 460 ? 30 : 34;
  const pad = panel.h < 148 ? (panel.h < 120 ? 6 : 8) : panel.w < 460 ? 10 : 12;
  return {
    x: panel.x + pad,
    y: panel.y + headerH,
    w: Math.max(40, panel.w - pad * 2),
    h: Math.max(36, panel.h - headerH - pad)
  };
}

function getCorridorPlotRect(inner: { x: number; y: number; w: number; h: number }) {
  const leftPad = inner.w < 260 ? 24 : 30;
  const rightPad = inner.w < 260 ? 8 : 12;
  const topPad = inner.h < 140 ? 4 : 8;
  const botPad = inner.h < 140 ? 16 : 20;
  return {
    plotX: inner.x + leftPad,
    plotY: inner.y + topPad,
    plotW: Math.max(48, inner.w - leftPad - rightPad),
    plotH: Math.max(34, inner.h - topPad - botPad)
  };
}

function getNeffPlotRect(inner: { x: number; y: number; w: number; h: number }) {
  const leftPad = inner.w < 260 ? 22 : 28;
  const rightPad = 10;
  const topPad = inner.h < 140 ? 14 : 18;
  const botPad = inner.h < 140 ? 16 : 20;
  return {
    plotX: inner.x + leftPad,
    plotY: inner.y + topPad,
    plotW: Math.max(44, inner.w - leftPad - rightPad),
    plotH: Math.max(28, inner.h - topPad - botPad)
  };
}

const LabR4Inspector: React.FC<LabInspectorProps<LabR4Sim>> = ({ params, setParam }) => {
  const p = toSimParams(params);
  return React.createElement(
    "div",
    { style: { display: "flex", flexDirection: "column", gap: "10px", fontSize: "12px" } },
    React.createElement(
      "div",
      { style: { display: "flex", gap: "6px" } },
      [
        { key: "corridor", label: "Corridor Belief" },
        { key: "neff", label: "Degeneracy Trace" }
      ].map((v) =>
        React.createElement(
          "button",
          {
            key: v.key,
            onClick: () => setParam("view", v.key),
            style: {
              flex: 1,
              padding: "6px 10px",
              borderRadius: "6px",
              fontSize: "11px",
              fontWeight: 600,
              cursor: "pointer",
              background: p.view === v.key ? PALETTE.blue : PALETTE.soft,
              color: p.view === v.key ? "#ffffff" : PALETTE.ink,
              border: `1px solid ${PALETTE.line}`
            }
          },
          v.label
        )
      )
    ),
    React.createElement(
      "div",
      null,
      React.createElement("label", { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } }, `Rollout Step: ${p.stepCount} / 12`),
      React.createElement("input", {
        type: "range",
        min: 0,
        max: 12,
        step: 1,
        value: p.stepCount,
        onChange: (e: React.ChangeEvent<HTMLInputElement>) => setParam("stepCount", parseInt(e.target.value, 10)),
        style: { width: "100%" }
      })
    ),
    React.createElement(
      "div",
      null,
      React.createElement("label", { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } }, `Resample Threshold: ${p.resampleThreshold.toFixed(1)}`),
      React.createElement("input", {
        type: "range",
        min: 0.0,
        max: 0.9,
        step: 0.1,
        value: p.resampleThreshold,
        onChange: (e: React.ChangeEvent<HTMLInputElement>) => setParam("resampleThreshold", parseFloat(e.target.value)),
        style: { width: "100%" }
      })
    ),
    React.createElement(
      "div",
      null,
      React.createElement("label", { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } }, `Motion Jitter: ${p.motionNoise.toFixed(2)} m`),
      React.createElement("input", {
        type: "range",
        min: 0.02,
        max: 0.5,
        step: 0.02,
        value: p.motionNoise,
        onChange: (e: React.ChangeEvent<HTMLInputElement>) => setParam("motionNoise", parseFloat(e.target.value)),
        style: { width: "100%" }
      })
    ),
    React.createElement(
      "div",
      null,
      React.createElement("label", { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } }, `Sensor Noise: ${p.sensorNoise.toFixed(2)} m`),
      React.createElement("input", {
        type: "range",
        min: 0.15,
        max: 0.8,
        step: 0.05,
        value: p.sensorNoise,
        onChange: (e: React.ChangeEvent<HTMLInputElement>) => setParam("sensorNoise", parseFloat(e.target.value)),
        style: { width: "100%" }
      })
    ),
    React.createElement(
      "div",
      null,
      React.createElement("label", { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } }, `Particle Count: ${p.numParticles}`),
      React.createElement("input", {
        type: "range",
        min: 20,
        max: 200,
        step: 10,
        value: p.numParticles,
        onChange: (e: React.ChangeEvent<HTMLInputElement>) => setParam("numParticles", parseInt(e.target.value, 10)),
        style: { width: "100%" }
      })
    )
  );
};

export const labR4ParticleFiltersSmcLocalization: LabDefinition<LabR4Sim> = {
  slug: "particle-filters-smc-multimodal-localization",
  code: "R.4",
  pillarId: "rl_sequential",
  title: "Particle Filters, SMC & Multimodal Robot Localization",
  shortTitle: "Particle Filters & SMC",
  subtitle: "Sequential Monte Carlo tracking of multimodal doorway hypotheses, effective sample size collapse, systematic resampling, and symmetry breaking.",
  tags: ["ML Theory", "Robotics", "Foundational"],
  previewKind: "smc-particle",
  controlsSummary: "Scrub rollout steps along the 12-meter hallway, switch between corridor belief and degeneracy trace views, and tune resampling threshold, motion jitter, sensor noise, and particle count.",
  landmarkPapers: ["gordon1993bootstrap", "bishop2006prml"],

  defaultParams: DEFAULT_PARAMS,

  initSim: (params: LabParams): LabR4Sim => toSimParams(params),
  resetSim: (sim: LabR4Sim, params: LabParams) => {
    Object.assign(sim, toSimParams(params));
  },

  presets: [
    {
      id: "smc-multimodal-door",
      label: "Multimodal Doorway",
      description: "At step 1, sensing an identical door splits the particle cloud into three modes while the unimodal EKF fails.",
      params: { view: "corridor", stepCount: 1, numParticles: 120, motionNoise: 0.18, sensorNoise: 0.35, resampleThreshold: 0.5 }
    },
    {
      id: "smc-degeneracy",
      label: "Weight Degeneracy",
      description: "Disabling resampling causes importance weights to collapse onto a tiny fraction of particles.",
      params: { view: "neff", stepCount: 9, numParticles: 120, motionNoise: 0.18, sensorNoise: 0.35, resampleThreshold: 0.0 }
    },
    {
      id: "smc-impoverished",
      label: "Low-Jitter Impoverishment",
      description: "Resampling with near-zero motion noise collapses duplicates onto isolated points.",
      params: { view: "corridor", stepCount: 9, numParticles: 80, motionNoise: 0.02, sensorNoise: 0.35, resampleThreshold: 0.8 }
    },
    {
      id: "smc-symmetry-break",
      label: "End-Wall Collapse",
      description: "Reaching the unique end wall at 11.4 m breaks doorway symmetry and collapses particles onto true pose.",
      params: { view: "corridor", stepCount: 12, numParticles: 120, motionNoise: 0.18, sensorNoise: 0.35, resampleThreshold: 0.5 }
    }
  ],

  controls: [
    {
      kind: "segment",
      key: "view",
      label: "View Mode",
      options: [
        { label: "Corridor Belief", value: "corridor" },
        { label: "Degeneracy Trace", value: "neff" }
      ]
    },
    {
      kind: "slider",
      key: "stepCount",
      label: "Rollout Step",
      min: 0,
      max: 12,
      step: 1
    },
    {
      kind: "slider",
      key: "resampleThreshold",
      label: "Resample Threshold",
      min: 0.0,
      max: 0.9,
      step: 0.1
    },
    {
      kind: "slider",
      key: "motionNoise",
      label: "Motion Jitter",
      min: 0.02,
      max: 0.5,
      step: 0.02
    },
    {
      kind: "slider",
      key: "sensorNoise",
      label: "Sensor Noise",
      min: 0.15,
      max: 0.8,
      step: 0.05
    },
    {
      kind: "slider",
      key: "numParticles",
      label: "Particle Count",
      min: 20,
      max: 200,
      step: 10
    }
  ],

  introPages: [
    {
      id: "intro-1",
      kicker: "Multimodal Localization",
      title: "Three Identical Doors & the Unimodal Trap",
      body: "A robot wakes up in a 12-meter hallway with three identical doors at `2`, `6`, and `9` m (amber bands `D1`, `D2`, `D3`). Seeing a door creates a **multimodal** belief with three peaks. The **Extended Kalman Filter (EKF)**, extending [Lab R.1](#lab=hmm-forward-backward-kalman-rts) with one Gaussian, fails here (`3.96 m` off at step `1`). A **Particle Filter** (**Sequential Monte Carlo / SMC**) tracks a **nonparametric** blue cloud and histogram covering every peak at once. Right bars compare `SMC Error`, `EKF Error`, and `Eff Sample Ratio`.",
      callout: "A nonparametric particle cloud holds multiple competing doorway peaks where a single Gaussian cannot.",
      presetPatch: { view: "corridor", stepCount: 1, numParticles: 120, motionNoise: 0.18, sensorNoise: 0.35, resampleThreshold: 0.5 }
    },
    {
      id: "intro-2",
      kicker: "Importance Sampling",
      title: "Predict, Weight, and Normalize",
      body: "Sequential Monte Carlo approximates the robot's belief with $N$ weighted samples $(x_t^{(i)}, w_t^{(i)})$ whose weights sum to `1`. Every tick runs a **predict-weight-normalize loop**. First, **predict**: each particle moves forward by the robot's **odometry** step (`0.85 m`) plus random motion noise, $x_t^{(i)} \\sim p(x_t \\mid x_{t-1}^{(i)})$. Second, **weight**: each particle multiplies its old weight by the **sensor likelihood** $p(y_t \\mid x_t^{(i)})$ measuring how well that location matches what the sensor sees (open hall, door, or end wall). Third, **normalize**: divide every weight by the total sum so the weighted cloud stays a valid probability distribution.",
      callout: "Every step predicts via noisy odometry, reweights by sensor likelihood, and renormalizes to sum to one.",
      presetPatch: { view: "corridor", stepCount: 6, numParticles: 120, motionNoise: 0.18, sensorNoise: 0.35, resampleThreshold: 0.5 }
    },
    {
      id: "intro-3",
      kicker: "Weight Degeneracy",
      title: "Effective Sample Size Collapse",
      body: "Repeating predict-weight-normalize without resampling causes **weight degeneracy**. One lucky particle absorbs nearly all probability mass while $N - 1$ others sit near zero. SMC monitors **Effective Sample Size** $N_{\\mathrm{eff}} = 1 / \\sum_{i=1}^N (w_t^{(i)})^2$, which equals $N$ for uniform weights and shrinks toward `1` as one weight dominates. With resampling off (`0.0`), $N_{\\mathrm{eff}} / N$ plunges to `6%` (`6.7 / 120`) by step `9`, turning dots red below `25%`.",
      callout: "Effective sample size flags when nearly all probability mass collapses onto a single particle.",
      presetPatch: { view: "neff", stepCount: 9, numParticles: 120, motionNoise: 0.18, sensorNoise: 0.35, resampleThreshold: 0.0 }
    },
    {
      id: "intro-4",
      kicker: "Symmetry Breaking",
      title: "Resampling, Jitter & Landmark Collapse",
      body: "When $N_{\\mathrm{eff}} / N$ drops below the dashed orange line, **systematic resampling** lays an evenly spaced $N$-pointer comb across cumulative weights `[0, 1]` to duplicate winners and drop dead particles. Copying exact spots alone causes **sample impoverishment**, so **motion roughening jitter** adds slight spread to preserve diversity. Reaching the unique purple `Wall` at `11.4 m` (step `12`) triggers **symmetry breaking**. SMC locks on at `0.00 m` error while EKF lags `0.55 m` behind.",
      callout: "Systematic resampling plus motion jitter maintains healthy diversity until a unique landmark breaks symmetry.",
      presetPatch: { view: "corridor", stepCount: 12, numParticles: 120, motionNoise: 0.18, sensorNoise: 0.35, resampleThreshold: 0.5 }
    }
  ],

  steps: [
    {
      id: "step-1",
      title: "Multimodal Belief Under Doorway Ambiguity",
      body: "Why does a single Gaussian mean fail the moment a robot sees one of several identical doors? At step `0`, the robot sits at `1.20 m` while the blue particle cloud starts spread uniformly across the 12-meter hallway (`4.80 m` initial error). Advance Rollout Step into `1` to `8` by dragging the green corridor handle or moving the slider. At step `1` (`2.05 m`, Door `D1`), watch the blue histogram split into `3` distinct doorway peaks (`D1`, `D2`, `D3`) while the orange EKF remains `3.96 m` off across steps `1` to `5`; by step `6` (`6.30 m`, Door `D2`), asymmetric door spacing eliminates false modes for SMC (`0.00 m`) while EKF stays `3.08 m` behind.",
      tryPrompt: "Advance Rollout Step to between 1 and 8 in Corridor Belief view.",
      presetPatch: { view: "corridor", stepCount: 0, numParticles: 120, motionNoise: 0.18, sensorNoise: 0.35, resampleThreshold: 0.5 },
      visibleControls: ["stepCount", "sensorNoise", "numParticles"],
      visibleLayers: ["corridor"],
      focusHandles: ["sim-handle"],
      whyExplanation: "Because all three doors share the exact same observation likelihood, Bayes' rule concentrates particle weights around `2`, `6`, and `9 m` at once instead of averaging between them. Meanwhile, the unimodal EKF applies nearest-neighbor updates to one bell curve, getting trapped at the wrong position.",
      takeaway: "Particle filters represent multiple symmetric hypotheses simultaneously without premature averaging.",
      goal: {
        prompt: "Set Rollout Step between 1 and 8 in Corridor Belief view.",
        check: (sim: LabR4Sim) => sim.view === "corridor" && sim.stepCount >= 1 && sim.stepCount <= 8,
        progressText: (sim: LabR4Sim) => `Rollout step = ${sim.stepCount} (target 1..8)`
      },
      formalization: {
        label: "Bootstrap Importance Weight Update",
        formula: "w_t^{(i)} \\propto w_{t-1}^{(i)} \\, p(y_t \\mid x_t^{(i)}), \\quad \\sum_{i=1}^N w_t^{(i)} = 1",
        citations: ["gordon1993bootstrap"]
      },
      microCheck: {
        question: "Why does a unimodal Gaussian Kalman filter fail when a robot sees one of three identical doors?",
        options: [
          "It runs out of floating-point precision after two steps",
          "A single mean and variance cannot represent separate peaks, forcing it onto one door or between doors",
          "It requires infinite particles to evaluate linear motion",
          "It ignores all odometry motion commands"
        ],
        correctIndex: 1,
        explanation: "A single Gaussian enforces unimodality, either averaging between symmetric modes or committing to a single wrong door."
      }
    },
    {
      id: "step-2",
      title: "Weight Degeneracy & Effective Sample Size",
      body: "Keeping a cloud of `120` particles only helps if many of them still carry meaningful weight. Switch View Mode to Degeneracy Trace to inspect the blue effective sample ratio $N_{\\mathrm{eff}} / N$ over steps `0` to `9` alongside the dashed orange Resample Threshold (currently `0.6`, keeping `N_eff / N` at `65%`). Lower Resample Threshold to `0.1` or below to shut off resampling. Watch the blue curve dive below `25%` into red dots (`6%`, or only `6.7` effective particles out of `120` at step `9`), revealing severe weight degeneracy.",
      tryPrompt: "Switch to Degeneracy Trace view and lower Resample Threshold to 0.1 or below.",
      presetPatch: { view: "corridor", stepCount: 9, numParticles: 120, motionNoise: 0.18, sensorNoise: 0.35, resampleThreshold: 0.6 },
      bridgePages: [
        {
          id: "bridge-2",
          kicker: "Sample Health",
          title: "Measuring Particle Weight Collapse",
          body: "Without resampling, each particle multiplies its old weight by the new sensor likelihood on every step. Even tiny mismatches compound exponentially across `9` updates. Soon one lucky survivor holds nearly all mass while the rest become dead weight. The **Effective Sample Size** $N_{\\mathrm{eff}} = 1 / \\sum_{i=1}^N (w_t^{(i)})^2$ diagnoses this: uniform weights give $N$, whereas one dominant particle drives $N_{\\mathrm{eff}}$ toward `1` (ratio `1 / N`).",
          callout: "Switch to Degeneracy Trace and turn resampling off to watch N_eff collapse toward zero."
        }
      ],
      visibleControls: ["view", "resampleThreshold", "stepCount", "numParticles"],
      visibleLayers: ["neff"],
      focusHandles: ["sim-handle"],
      whyExplanation: "Lowering the threshold below `0.1` keeps the adaptive trigger off across all nine updates, allowing multiplicative likelihood factors to compound unpruned. A handful of lucky trajectories capture nearly unit weight, spiking the sum of squared weights and collapsing effective sample count toward one.",
      takeaway: "Effective sample size detects weight degeneracy before the particle ensemble becomes useless.",
      goal: {
        prompt: "Switch to Degeneracy Trace view and set Resample Threshold to 0.1 or below.",
        check: (sim: LabR4Sim) => sim.view === "neff" && sim.resampleThreshold <= 0.1,
        progressText: (sim: LabR4Sim) =>
          `View: ${sim.view === "neff" ? "Degeneracy Trace" : "Corridor Belief"}, Threshold = ${sim.resampleThreshold.toFixed(1)} (target <= 0.1)`
      },
      formalization: {
        label: "Effective Sample Size",
        formula: "N_{\\text{eff}} = \\frac{1}{\\sum_{i=1}^N \\left(w_t^{(i)}\\right)^2}",
        citations: ["gordon1993bootstrap", "bishop2006prml"]
      },
      microCheck: {
        question: "What does an effective sample size ratio near 1 / N indicate?",
        options: [
          "All particles have equal uniform weights",
          "The particle filter has broken doorway symmetry correctly",
          "Nearly all weight has collapsed onto a single particle",
          "Sensor noise has dropped to zero"
        ],
        correctIndex: 2,
        explanation: "When one particle carries weight near 1 and all others carry near 0, $1 / \\sum w_i^2 \\approx 1$, giving ratio $1/N$."
      }
    },
    {
      id: "step-3",
      title: "Systematic Resampling & Rejuvenation Jitter",
      body: "Resampling stops weight collapse, yet it creates a second failure mode whenever motion noise is too tight. Currently resampling is off (`0.0`) and Motion Jitter sits at `0.02 m` with `80` particles at step `9`: if you turn resampling on without adding jitter, duplicated particles pile onto identical coordinates (**sample impoverishment**). Raise Resample Threshold to `0.5` or above and increase Motion Jitter to `0.16 m` or above. This triggers low-variance systematic resampling while dispersing offspring across each active region to protect diversity.",
      tryPrompt: "Set Resample Threshold >= 0.5 and Motion Jitter >= 0.16 m.",
      presetPatch: { view: "corridor", stepCount: 9, numParticles: 80, motionNoise: 0.02, sensorNoise: 0.35, resampleThreshold: 0.0 },
      bridgePages: [
        {
          id: "bridge-3",
          kicker: "Sample Impoverishment",
          title: "Why Resampling Needs Roughening Jitter",
          body: "**Systematic (stratified) resampling** picks one offset $u_0 \\in [0, 1/N)$ and lays an evenly spaced $N$-pointer comb $u_j = u_0 + (j - 1)/N$ over cumulative weights `[0, 1]`. Promising particles are duplicated and reset to weight $1/N$, pruning dead samples with low variance. Exact copying alone shrinks unique support, causing **sample impoverishment**. Adding **motion roughening jitter** spreads offspring slightly across each active mode to preserve cloud diversity.",
          callout: "Pair adaptive resampling (>= 0.5) with healthy motion jitter (>= 0.16 m) to prevent collapse."
        }
      ],
      visibleControls: ["view", "resampleThreshold", "motionNoise", "numParticles"],
      visibleLayers: ["corridor", "neff"],
      focusHandles: ["sim-handle"],
      whyExplanation: "Adaptive systematic resampling fires whenever $N_{\\mathrm{eff}} / N$ dips under `0.5`, pruning near-zero weights and restoring equal mass (`65%` effective ratio at step `9`). Raising motion jitter to `0.16 m` injects local noise after duplication so clones explore neighboring coordinates instead of collapsing to single points.",
      takeaway: "Pairing systematic resampling with motion jitter prevents both weight degeneracy and sample impoverishment.",
      goal: {
        prompt: "Raise Resample Threshold to 0.5+ and Motion Jitter to 0.16+ m.",
        check: (sim: LabR4Sim) => sim.resampleThreshold >= 0.5 && sim.motionNoise >= 0.16,
        progressText: (sim: LabR4Sim) =>
          `Threshold = ${sim.resampleThreshold.toFixed(1)} (>= 0.5), Jitter = ${sim.motionNoise.toFixed(2)} m (>= 0.16)`
      },
      formalization: {
        label: "Systematic Stratified Resampling",
        formula: "u_j = u_0 + \\frac{j - 1}{N}, \\quad u_0 \\sim \\mathcal{U}\\left[0, \\frac{1}{N}\\right)",
        citations: ["gordon1993bootstrap"]
      },
      microCheck: {
        question: "What problem occurs if you resample particles frequently when motion noise is nearly zero?",
        options: [
          "Particle weights become negative",
          "Sample impoverishment: many copies collapse onto identical discrete coordinates",
          "The EKF covariance becomes multimodal",
          "Rollout step count resets to zero"
        ],
        correctIndex: 1,
        explanation: "Repeated copying without motion jitter collapses particle diversity onto a few identical points."
      }
    },
    {
      id: "step-4",
      title: "Symmetry Breaking at the Unique End Wall",
      body: "How does global localization confirm one exact pose after walking past look-alike hallway doors? At step `6`, the green robot sits near `D2` (`6.30 m`), where asymmetric door spacing (`4 m` between `D1` and `D2` vs `3 m` between `D2` and `D3`) already helped SMC collapse to `0.00 m` error while the orange EKF lags `3.08 m` behind. Advance Rollout Step to `12` in Corridor Belief view so the robot arrives at the unique purple `Wall` at `11.4 m`. Confirming this distinct landmark locks SMC tightly at `0.00 m` error against `0.55 m` for the EKF.",
      tryPrompt: "Advance Rollout Step to 12 so the unique wall breaks doorway ambiguity.",
      presetPatch: { view: "corridor", stepCount: 6, numParticles: 120, motionNoise: 0.18, sensorNoise: 0.35, resampleThreshold: 0.5 },
      bridgePages: [
        {
          id: "bridge-4",
          kicker: "Global Localization",
          title: "Collapsing Ambiguity with a Unique Landmark",
          body: "In symmetric corridors, localization stays ambiguous until a landmark appears nowhere else on the map. The purple `Wall` at `11.4 m` provides that **symmetry-breaking** cue. Its sensor likelihood peaks near `1.0` at the end wall and drops to `0.01` elsewhere. Because SMC kept particles on the true trajectory instead of discarding them early, normalization and resampling concentrate all mass cleanly onto the green robot.",
          callout: "Advance to step 12 to confirm the robot pose against the unique purple end wall."
        }
      ],
      visibleControls: ["view", "stepCount", "resampleThreshold", "sensorNoise"],
      visibleLayers: ["corridor"],
      focusHandles: ["sim-handle"],
      whyExplanation: "At `11.4 m`, the unique wall sensor likelihood gives high weight exclusively to particles sitting next to the hallway end and penalizes every competing coordinate by roughly a factor of `100`. Resampling then locks all `120` particles tightly onto the true pose with zero mean error, outperforming the lagging EKF.",
      takeaway: "A single distinctive observation resolves global multimodal ambiguity into a sharp unimodal track.",
      goal: {
        prompt: "Advance Rollout Step to 12 in Corridor Belief view.",
        check: (sim: LabR4Sim) => {
          const res = computeParticleFilterSmcCorridor({
            numParticles: sim.numParticles,
            motionNoise: sim.motionNoise,
            sensorNoise: sim.sensorNoise,
            resampleThreshold: sim.resampleThreshold,
            stepCount: sim.stepCount,
            seed: 42
          });
          return sim.view === "corridor" && sim.stepCount === 12 && res.smcErr < 0.45 && res.smcErr < res.ekfErr;
        },
        progressText: (sim: LabR4Sim) => {
          const res = computeParticleFilterSmcCorridor({
            numParticles: sim.numParticles,
            motionNoise: sim.motionNoise,
            sensorNoise: sim.sensorNoise,
            resampleThreshold: sim.resampleThreshold,
            stepCount: sim.stepCount,
            seed: 42
          });
          return `Step = ${sim.stepCount}/12, SMC Err = ${res.smcErr.toFixed(2)} m vs EKF = ${res.ekfErr.toFixed(2)} m`;
        }
      },
      formalization: {
        label: "Bayesian Posterior Collapse",
        formula: "p(x_T \\mid y_{1:T}) \\approx \\sum_{i=1}^N w_T^{(i)} \\delta(x_T - x_T^{(i)})",
        citations: ["gordon1993bootstrap", "bishop2006prml"]
      },
      microCheck: {
        question: "Why does the particle filter suddenly outperform the EKF at step 12?",
        options: [
          "The particle filter carried the true hypothesis cluster forward until the unique wall observation selected it",
          "The EKF stopped receiving motion commands at step 6",
          "Particle counts double automatically at the end wall",
          "The end wall turns the system into a linear-Gaussian chain"
        ],
        correctIndex: 0,
        explanation: "Because SMC kept all doorway hypotheses alive, particles at the true position survived to be confirmed by the unique wall."
      }
    }
  ],

  masteryQuiz: [
    {
      id: "quiz-1",
      title: "Multimodal Representation",
      kicker: "Non-Gaussian Filtering",
      question: "Why do particle filters handle symmetric environments like identical hallway doors better than an Extended Kalman Filter?",
      options: [
        "They assume zero process noise between steps",
        "They represent arbitrary multimodal densities with discrete weighted samples rather than a single Gaussian",
        "They compute closed-form matrix inverses over all doors",
        "They discard sensor measurements whenever ambiguity arises"
      ],
      correctIndex: 1,
      hint: "Think about how many peaks a single Gaussian can represent versus a cloud of particles.",
      explanation: "Weighted particles can cluster around multiple separated hypotheses simultaneously, whereas a single Gaussian is strictly unimodal."
    },
    {
      id: "quiz-2",
      title: "Importance Weight Normalization",
      kicker: "SMC Mechanics",
      question: "In sequential importance sampling, how are particle weights updated when a new sensor observation $y_t$ arrives?",
      options: [
        "All weights are reset to 1/N before reading the sensor",
        "Weights are set equal to the robot velocity",
        "Particles are sorted by position and assigned linear ranks",
        "Prior weights are multiplied by the observation likelihood p(y_t | x_t) and renormalized to sum to 1"
      ],
      correctIndex: 3,
      hint: "Bayes' rule multiplies the prior weight by the measurement likelihood.",
      explanation: "Importance weights scale by $p(y_t \\mid x_t^{(i)})$ and normalize so the empirical distribution sums to unity."
    },
    {
      id: "quiz-3",
      title: "Effective Sample Size Diagnostic",
      kicker: "Degeneracy",
      question: "What happens to $N_{\\text{eff}} = 1 / \\sum_i w_i^2$ as weights concentrate onto a single particle?",
      options: [
        "It drops toward 1, signaling severe weight degeneracy",
        "It grows toward N^2",
        "It stays constant at N / 2 regardless of weights",
        "It becomes negative"
      ],
      correctIndex: 0,
      hint: "Evaluate $1 / \\sum w_i^2$ when $w_1 = 1$ and all other $w_i = 0$.",
      explanation: "When one particle carries weight $1$, $\\sum w_i^2 = 1$, so $N_{\\text{eff}} = 1$ regardless of total particle count $N$."
    },
    {
      id: "quiz-4",
      title: "Sample Impoverishment",
      kicker: "Resampling Tradeoffs",
      question: "Why is stochastic motion jitter (roughening) essential alongside systematic resampling?",
      options: [
        "To force the Kalman gain to equal one",
        "To eliminate the observation likelihood function",
        "To diversify replicated particles so they do not collapse onto identical coordinates",
        "To make weights grow exponentially without normalization"
      ],
      correctIndex: 2,
      hint: "Resampling duplicates high-weight particles at the exact same location before the next prediction.",
      explanation: "Motion jitter spreads duplicated offspring locally across each mode, preventing collapse onto a few distinct points."
    },
    {
      id: "quiz-5",
      title: "Symmetry Breaking",
      kicker: "Global Localization",
      question: "How does a unique landmark resolve multimodal ambiguity in a particle filter?",
      options: [
        "It resets all particles uniformly across the map",
        "It assigns high likelihood only to the true mode, causing false modes to vanish upon resampling",
        "It disables the prediction step permanently",
        "It increases sensor noise variance to infinity"
      ],
      correctIndex: 1,
      hint: "Consider what the likelihood ratio looks like when only one corridor location matches the sensor.",
      explanation: "Particles near false landmarks receive near-zero likelihood, so normalization and resampling concentrate mass onto the true mode."
    }
  ],

  diveDeeper: [
    {
      id: "dd-1",
      title: "The Bootstrap Particle Filter (Gordon, Salmond & Smith, 1993)",
      category: "theory",
      markdown: "The landmark bootstrap filter [@gordon1993bootstrap] introduced resampling into sequential importance sampling, solving non-Gaussian and nonlinear Bayesian state estimation problems where Kalman linearizations diverge.",
      formula: "w_t^{(i)} \\propto w_{t-1}^{(i)} \\, p(y_t \\mid x_t^{(i)}), \\quad N_{\\text{eff}} = \\frac{1}{\\sum_{i=1}^N (w_t^{(i)})^2}",
      citations: ["gordon1993bootstrap"]
    },
    {
      id: "dd-2",
      title: "Sequential Monte Carlo & Graphical Models (Bishop, 2006)",
      category: "architecture",
      markdown: "Bishop Chapter 13 [@bishop2006prml] frames particle filtering as Monte Carlo message passing over continuous state-space chains, contrasting exact Gaussian filtering with nonparametric sampling approximations.",
      formula: "p(x_t \\mid y_{1:t}) \\approx \\sum_{i=1}^N w_t^{(i)} \\delta(x_t - x_t^{(i)})",
      citations: ["bishop2006prml"]
    },
    {
      id: "dd-3",
      title: "Systematic Resampling & Monte Carlo Localization",
      category: "systems",
      markdown: "In robotic global localization [@gordon1993bootstrap; @bishop2006prml], low-variance systematic resampling combined with adaptive $N_{\\text{eff}}$ gating and motion roughening keeps real-time multimodal tracking stable across ambiguous corridors.",
      formula: "\\text{Resample iff } \\frac{N_{\\text{eff}}}{N} < \\tau_{\\text{res}}",
      citations: ["gordon1993bootstrap", "bishop2006prml"]
    }
  ],

  getHandles: (safe: SafeRect, state: LabRenderState<LabR4Sim>): DragHandle[] => {
    syncSimWithParams(state.sim, state.params);
    const sim = state.sim;
    const panels = computeResponsiveTwoPanels(safe, true, true);
    const innerLeft = estimateInnerBox(panels.left);

    if (sim.view === "corridor") {
      const { plotX, plotY, plotW, plotH } = getCorridorPlotRect(innerLeft);
      const res = computeParticleFilterSmcCorridor({
        numParticles: sim.numParticles,
        motionNoise: sim.motionNoise,
        sensorNoise: sim.sensorNoise,
        resampleThreshold: sim.resampleThreshold,
        stepCount: sim.stepCount,
        seed: 42
      });
      const hx = plotX + (res.trueX / CORRIDOR_LEN) * plotW;
      const hy = plotY + plotH * 0.36;
      return [
        {
          id: "sim-handle",
          x: clamp(hx, plotX + 10, plotX + plotW - 10),
          y: clamp(hy, plotY + 14, plotY + plotH - 14),
          radius: 11,
          label: `step ${sim.stepCount}`
        }
      ];
    } else {
      const { plotX, plotY, plotW, plotH } = getNeffPlotRect(innerLeft);
      const ty = plotY + plotH - sim.resampleThreshold * plotH;
      return [
        {
          id: "sim-handle",
          x: clamp(plotX + plotW - 16, plotX + 20, plotX + plotW - 10),
          y: clamp(ty, plotY + 8, plotY + plotH - 8),
          radius: 11,
          label: `thresh ${sim.resampleThreshold.toFixed(1)}`
        }
      ];
    }
  },

  onDrag: (handleId: string, pointer: PointerCtx, sim: LabR4Sim) => {
    if (handleId !== "sim-handle") return;
    const panels = computeResponsiveTwoPanels(pointer.safe, true, true);
    const innerLeft = estimateInnerBox(panels.left);

    if (sim.view === "corridor") {
      const { plotX, plotW } = getCorridorPlotRect(innerLeft);
      const worldX = clamp(((pointer.x - plotX) / Math.max(20, plotW)) * CORRIDOR_LEN, 0, CORRIDOR_LEN);
      const nextStep = clamp(Math.round((worldX - 1.2) / 0.85), 0, 12);
      sim.stepCount = nextStep;
      pointer.setParam?.("stepCount", nextStep);
    } else {
      const { plotY, plotH } = getNeffPlotRect(innerLeft);
      const rawThresh = 1.0 - (pointer.y - plotY) / Math.max(20, plotH);
      const nextThresh = Number(clamp(Math.round(rawThresh * 10) / 10, 0.0, 0.9).toFixed(1));
      sim.resampleThreshold = nextThresh;
      pointer.setParam?.("resampleThreshold", nextThresh);
    }
    sim.lastParamsKey = `${sim.view}|${sim.stepCount}|${sim.numParticles}|${sim.motionNoise.toFixed(3)}|${sim.sensorNoise.toFixed(3)}|${sim.resampleThreshold.toFixed(3)}`;
  },

  getHud: (sim: LabR4Sim, params: LabParams): HudMetric[] => {
    syncSimWithParams(sim, params);
    const res = computeParticleFilterSmcCorridor({
      numParticles: sim.numParticles,
      motionNoise: sim.motionNoise,
      sensorNoise: sim.sensorNoise,
      resampleThreshold: sim.resampleThreshold,
      stepCount: sim.stepCount,
      seed: 42
    });
    const activeModes = res.trace[res.trace.length - 1]?.modesActive ?? 0;
    return [
      { label: "Eff Sample Ratio", value: `${(res.nEffRatio * 100).toFixed(0)}%`, tone: res.nEffRatio < 0.25 ? "red" : "green" },
      { label: "Active Modes", value: String(activeModes), tone: activeModes > 1 ? "purple" : "blue" },
      { label: "SMC Error", value: `${res.smcErr.toFixed(2)} m`, tone: "blue" },
      { label: "EKF Error", value: `${res.ekfErr.toFixed(2)} m`, tone: "orange" }
    ];
  },

  draw: (ctx: CanvasRenderingContext2D, safe: SafeRect, state: LabRenderState<LabR4Sim>) => {
    syncSimWithParams(state.sim, state.params);
    const sim = state.sim;
    const panels = computeResponsiveTwoPanels(safe, true, true);
    const res = computeParticleFilterSmcCorridor({
      numParticles: sim.numParticles,
      motionNoise: sim.motionNoise,
      sensorNoise: sim.sensorNoise,
      resampleThreshold: sim.resampleThreshold,
      stepCount: sim.stepCount,
      seed: 42
    });

    if (sim.view === "corridor") {
      const left = drawPanelFrame(ctx, panels.left.x, panels.left.y, panels.left.w, panels.left.h, "Corridor Belief & Particle Cloud", undefined, PALETTE.blue);
      const right = drawPanelFrame(ctx, panels.right.x, panels.right.y, panels.right.w, panels.right.h, "Localization Error & Sample Health", undefined, PALETTE.purple);
      const isCompact = left.w < 260 || left.h < 180;
      const isRightCompact = right.w < 260 || right.h < 160;

      // Left panel: Corridor landmarks, EKF unimodal Gaussian, SMC histogram + weighted particles
      ctx.save();
      ctx.beginPath();
      ctx.rect(left.x, left.y, left.w, left.h);
      ctx.clip();

      const { plotX, plotY, plotW, plotH } = getCorridorPlotRect(left);
      const xToScreen = (wx: number) => plotX + (clamp(wx, 0, CORRIDOR_LEN) / CORRIDOR_LEN) * plotW;

      ctx.fillStyle = "#f8fafc";
      ctx.fillRect(plotX, plotY, plotW, plotH);

      // Clip interior geometry strictly to plot box
      ctx.save();
      ctx.beginPath();
      ctx.rect(plotX, plotY, plotW, plotH);
      ctx.clip();

      const trackTop = plotY;
      const trackH = plotH * 0.36;
      const trackFloorY = trackTop + trackH;
      const histTop = trackFloorY + 4;
      const histH = plotY + plotH - histTop;

      // Hallway floor separator
      ctx.strokeStyle = PALETTE.line;
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(plotX, trackFloorY);
      ctx.lineTo(plotX + plotW, trackFloorY);
      ctx.stroke();

      // Draw 3 identical doorway bands (amber) + unique end wall (purple)
      for (let d = 0; d < res.doorPositions.length; d++) {
        const dx = xToScreen(res.doorPositions[d]);
        const bandW = Math.max(8, (0.7 / CORRIDOR_LEN) * plotW);
        ctx.fillStyle = "rgba(237, 161, 0, 0.22)";
        ctx.fillRect(dx - bandW * 0.5, trackTop, bandW, trackH);
        ctx.strokeStyle = PALETTE.amber;
        ctx.lineWidth = 1;
        ctx.strokeRect(dx - bandW * 0.5, trackTop, bandW, trackH);
        ctx.fillStyle = "#9a6700";
        ctx.font = isCompact ? "600 8px sans-serif" : "600 9px sans-serif";
        ctx.textAlign = "center";
        ctx.textBaseline = "top";
        ctx.fillText(`D${d + 1}`, dx, trackTop + 2);
      }

      // Unique end wall at 11.4 m
      const wallX = xToScreen(res.wallPosition);
      const wallW = Math.max(6, (0.4 / CORRIDOR_LEN) * plotW);
      ctx.fillStyle = "rgba(98, 80, 214, 0.24)";
      ctx.fillRect(wallX - wallW * 0.5, trackTop, wallW, trackH);
      ctx.strokeStyle = PALETTE.purple;
      ctx.lineWidth = 1.5;
      ctx.strokeRect(wallX - wallW * 0.5, trackTop, wallW, trackH);
      ctx.fillStyle = PALETTE.purple;
      ctx.font = isCompact ? "600 8px sans-serif" : "600 9px sans-serif";
      ctx.textAlign = "right";
      ctx.textBaseline = "top";
      ctx.fillText("Wall", Math.min(plotX + plotW - 2, wallX + wallW * 0.4), trackTop + 2);

      // Posterior histogram bars (24 bins) on shared fixed maxBin = 0.55
      const numBins = res.histBins.length;
      const maxBin = 0.55;
      const binW = plotW / numBins;
      const binWidthM = CORRIDOR_LEN / numBins;
      for (let b = 0; b < numBins; b++) {
        const bh = clamp((res.histBins[b] / maxBin) * (histH - 8), 0, histH - 4);
        const bx = plotX + b * binW;
        const by = plotY + plotH - bh;
        ctx.fillStyle = "rgba(42, 120, 214, 0.24)";
        ctx.fillRect(bx + 0.5, by, Math.max(1, binW - 1), bh);
        if (bh > 1) {
          ctx.fillStyle = PALETTE.blue;
          ctx.fillRect(bx + 0.5, by, Math.max(1, binW - 1), 1.5);
        }
      }

      // Unimodal EKF Gaussian bell curve overlay in orange, scaled to true bin-mass units
      const ekfStdSafe = Math.max(0.25, res.ekfStd);
      const normConst = 1 / (ekfStdSafe * Math.sqrt(2 * Math.PI));
      ctx.strokeStyle = PALETTE.orange;
      ctx.lineWidth = 1.8;
      ctx.beginPath();
      const samples = 72;
      for (let s = 0; s <= samples; s++) {
        const wx = (s / samples) * CORRIDOR_LEN;
        const z = (wx - res.ekfMean) / ekfStdSafe;
        const binMass = binWidthM * normConst * Math.exp(-0.5 * z * z);
        const sx = xToScreen(wx);
        const sy = plotY + plotH - (binMass / maxBin) * (histH - 8);
        if (s === 0) ctx.moveTo(sx, sy);
        else ctx.lineTo(sx, sy);
      }
      ctx.stroke();

      // EKF mean dashed vertical marker
      const ekfX = xToScreen(res.ekfMean);
      ctx.strokeStyle = PALETTE.orange;
      ctx.lineWidth = 1.5;
      ctx.setLineDash([3, 3]);
      ctx.beginPath();
      ctx.moveTo(ekfX, trackTop + 12);
      ctx.lineTo(ekfX, plotY + plotH);
      ctx.stroke();
      ctx.setLineDash([]);

      // Individual weighted particles along lower cloud band
      const N = res.particles.length;
      const particleYBase = plotY + plotH - 8;
      for (let i = 0; i < N; i++) {
        const p = res.particles[i];
        const px = xToScreen(p.x);
        const relW = p.w * N;
        const jitterY = ((i * 37) % 11) - 5;
        const py = particleYBase - Math.min(histH * 0.45, relW * 4) + jitterY * 0.8;
        const r = clamp(1.6 + Math.sqrt(relW) * 1.4, 1.5, 4.5);
        ctx.fillStyle = `rgba(42, 120, 214, ${clamp(0.28 + relW * 0.45, 0.25, 0.92).toFixed(2)})`;
        ctx.beginPath();
        ctx.arc(px, clamp(py, histTop + 4, plotY + plotH - 3), r, 0, Math.PI * 2);
        ctx.fill();
      }

      // True robot pose (green triangle on corridor track)
      const trueSx = xToScreen(res.trueX);
      const triY = trackFloorY - 5;
      ctx.fillStyle = PALETTE.green;
      ctx.strokeStyle = PALETTE.ink;
      ctx.lineWidth = 1.2;
      ctx.beginPath();
      ctx.moveTo(trueSx, triY - 8);
      ctx.lineTo(trueSx + 6, triY + 3);
      ctx.lineTo(trueSx - 6, triY + 3);
      ctx.closePath();
      ctx.fill();
      ctx.stroke();

      ctx.restore();

      ctx.strokeStyle = PALETTE.line;
      ctx.lineWidth = 1;
      ctx.strokeRect(plotX, plotY, plotW, plotH);

      // Shared bin-mass y-axis ticks (0, 0.25, 0.50)
      ctx.fillStyle = PALETTE.mute;
      ctx.font = "8px ui-monospace, monospace";
      ctx.textAlign = "right";
      ctx.textBaseline = "middle";
      const binTickY = (v: number) => plotY + plotH - (v / 0.55) * (histH - 8);
      ctx.fillText("0.50", plotX - 4, binTickY(0.50));
      if (histH >= 38) {
        ctx.fillText("0.25", plotX - 4, binTickY(0.25));
      }
      ctx.fillText("0", plotX - 4, plotY + plotH - 3);

      // Axis labels cleanly below plot box
      ctx.fillStyle = PALETTE.sub;
      ctx.font = isCompact ? "8.5px sans-serif" : "9.5px sans-serif";
      ctx.textBaseline = "alphabetic";
      ctx.textAlign = "left";
      ctx.fillText("0 m", plotX, plotY + plotH + 12);
      ctx.textAlign = "center";
      ctx.fillText("6 m (Doors: 2, 6, 9 m)", plotX + plotW * 0.5, plotY + plotH + 12);
      ctx.textAlign = "right";
      ctx.fillText("12 m", plotX + plotW, plotY + plotH + 12);
      ctx.restore();

      // Right panel: SMC vs EKF Error + Effective Sample Ratio gauge
      ctx.save();
      ctx.beginPath();
      ctx.rect(right.x, right.y, right.w, right.h);
      ctx.clip();

      const rx = right.x + 12;
      const rw = Math.max(60, right.w - 24);
      const availH = Math.max(40, right.h - 8);
      const titleH = isRightCompact ? 15 : 20;
      const showFooter = availH >= 138;
      const footerH = showFooter ? 18 : 0;
      const slotH = clamp(Math.floor((availH - titleH - footerH) / 3), 18, 36);
      const barH = clamp(Math.floor(slotH * 0.36), 5, 12);

      let ry = right.y + (isRightCompact ? 12 : 16);
      ctx.fillStyle = PALETTE.ink;
      ctx.font = isRightCompact ? "600 9.5px sans-serif" : "600 11px sans-serif";
      ctx.textAlign = "left";
      ctx.textBaseline = "alphabetic";
      ctx.fillText(
        res.obsIsDoor ? "Sensor: Identical Door" : Math.abs(res.trueX - res.wallPosition) <= 0.55 ? "Sensor: Unique Wall" : "Sensor: Open Corridor",
        rx,
        ry
      );
      ry += titleH - 4;

      const maxErr = 5.5;
      const bars = [
        { label: "SMC Error", valText: `${res.smcErr.toFixed(2)} m`, val: res.smcErr, frac: res.smcErr / maxErr, color: PALETTE.blue, marker: -1 },
        { label: "EKF Error", valText: `${res.ekfErr.toFixed(2)} m`, val: res.ekfErr, frac: res.ekfErr / maxErr, color: PALETTE.orange, marker: -1 },
        {
          label: "Eff Sample Ratio",
          valText: `${(res.nEffRatio * 100).toFixed(0)}%`,
          val: res.nEffRatio,
          frac: res.nEffRatio,
          color: res.nEffRatio < 0.25 ? PALETTE.red : PALETTE.green,
          marker: sim.resampleThreshold
        }
      ];

      for (const b of bars) {
        const labelY = ry + Math.min(10, Math.floor(slotH * 0.4));
        const barY = labelY + 3;
        const bw = b.val <= 1e-6 ? 0 : Math.min(rw, clamp(b.frac, 0, 1) * rw);

        ctx.fillStyle = PALETTE.ink;
        ctx.font = isRightCompact ? "9px sans-serif" : "10px sans-serif";
        ctx.textAlign = "left";
        ctx.fillText(b.label, rx, labelY);
        ctx.textAlign = "right";
        ctx.fillText(b.valText, rx + rw, labelY);

        ctx.fillStyle = PALETTE.soft;
        ctx.fillRect(rx, barY, rw, barH);
        if (bw > 0) {
          ctx.fillStyle = b.color;
          ctx.fillRect(rx, barY, bw, barH);
        }

        if (b.marker >= 0) {
          const mx = rx + clamp(b.marker, 0, 1) * rw;
          ctx.strokeStyle = PALETTE.ink;
          ctx.lineWidth = 1.5;
          ctx.setLineDash([2, 2]);
          ctx.beginPath();
          ctx.moveTo(mx, barY - 2);
          ctx.lineTo(mx, barY + barH + 2);
          ctx.stroke();
          ctx.setLineDash([]);
        }
        ry += slotH;
      }

      if (showFooter) {
        ctx.fillStyle = PALETTE.sub;
        ctx.font = "9.5px sans-serif";
        ctx.textAlign = "left";
        ctx.fillText(
          `Resampled: ${res.resampled ? "Yes" : "No"} | Active Modes: ${res.trace[res.trace.length - 1]?.modesActive ?? 0}`,
          rx,
          ry + 10
        );
      }
      ctx.restore();
    } else {
      // Neff & Error Trace View
      const left = drawPanelFrame(ctx, panels.left.x, panels.left.y, panels.left.w, panels.left.h, "Effective Sample Size Trace", undefined, PALETTE.blue);
      const right = drawPanelFrame(ctx, panels.right.x, panels.right.y, panels.right.w, panels.right.h, "Localization Error Over Steps", undefined, PALETTE.purple);
      const isCompact = left.w < 260 || left.h < 180;
      const isRightCompact = right.w < 260 || right.h < 160;

      // Left panel: nEffRatio trace vs resampleThreshold
      ctx.save();
      ctx.beginPath();
      ctx.rect(left.x, left.y, left.w, left.h);
      ctx.clip();

      const { plotX, plotY, plotW, plotH } = getNeffPlotRect(left);

      ctx.fillStyle = PALETTE.ink;
      ctx.font = isCompact ? "600 9px sans-serif" : "600 10.5px sans-serif";
      ctx.textAlign = "left";
      ctx.textBaseline = "alphabetic";
      ctx.fillText(isCompact ? "Eff Ratio (B) vs Thresh" : "Effective Sample Ratio (Blue) vs Threshold", plotX, plotY - 5);

      ctx.fillStyle = PALETTE.soft;
      ctx.fillRect(plotX, plotY, plotW, plotH);
      ctx.strokeStyle = PALETTE.line;
      ctx.strokeRect(plotX, plotY, plotW, plotH);

      ctx.fillStyle = PALETTE.mute;
      ctx.font = "8px sans-serif";
      ctx.textAlign = "right";
      ctx.textBaseline = "middle";
      ctx.fillText("1.0", plotX - 3, plotY + 4);
      ctx.fillText("0.0", plotX - 3, plotY + plotH - 3);

      ctx.save();
      ctx.beginPath();
      ctx.rect(plotX, plotY, plotW, plotH);
      ctx.clip();

      // Dashed threshold line
      const threshY = plotY + plotH - clamp(sim.resampleThreshold, 0, 1) * plotH;
      ctx.strokeStyle = PALETTE.orange;
      ctx.lineWidth = 1.6;
      ctx.setLineDash([4, 3]);
      ctx.beginPath();
      ctx.moveTo(plotX, threshY);
      ctx.lineTo(plotX + plotW, threshY);
      ctx.stroke();
      ctx.setLineDash([]);

      // nEffRatio curve
      const trace = res.trace;
      ctx.strokeStyle = PALETTE.blue;
      ctx.lineWidth = 2.2;
      ctx.beginPath();
      for (let i = 0; i < trace.length; i++) {
        const px = plotX + (trace[i].step / 12) * plotW;
        const py = plotY + plotH - clamp(trace[i].nEffRatio, 0, 1) * plotH;
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }
      ctx.stroke();

      for (let i = 0; i < trace.length; i++) {
        const px = plotX + (trace[i].step / 12) * plotW;
        const py = plotY + plotH - clamp(trace[i].nEffRatio, 0, 1) * plotH;
        ctx.fillStyle = trace[i].nEffRatio < 0.25 ? PALETTE.red : PALETTE.blue;
        ctx.beginPath();
        ctx.arc(px, py, 2.8, 0, Math.PI * 2);
        ctx.fill();
      }
      ctx.restore();

      ctx.fillStyle = PALETTE.sub;
      ctx.font = isCompact ? "8.5px sans-serif" : "9.5px sans-serif";
      ctx.textAlign = "left";
      ctx.textBaseline = "alphabetic";
      ctx.fillText(`Steps 0..${sim.stepCount} (Effective N = ${res.nEff.toFixed(1)})`, plotX, plotY + plotH + 12);
      ctx.restore();

      // Right panel: SMC vs EKF Error over trace
      ctx.save();
      ctx.beginPath();
      ctx.rect(right.x, right.y, right.w, right.h);
      ctx.clip();

      const rp = getNeffPlotRect(right);
      ctx.fillStyle = PALETTE.ink;
      ctx.font = isRightCompact ? "600 9px sans-serif" : "600 10.5px sans-serif";
      ctx.textAlign = "left";
      ctx.textBaseline = "alphabetic";
      ctx.fillText("SMC Error (Blue) vs EKF Error (Orange)", rp.plotX, rp.plotY - 5);

      ctx.fillStyle = PALETTE.soft;
      ctx.fillRect(rp.plotX, rp.plotY, rp.plotW, rp.plotH);
      ctx.strokeStyle = PALETTE.line;
      ctx.strokeRect(rp.plotX, rp.plotY, rp.plotW, rp.plotH);

      let maxErr = 4.0;
      for (const pt of trace) {
        maxErr = Math.max(maxErr, Math.abs(pt.smcMean - pt.trueX), Math.abs(pt.ekfMean - pt.trueX));
      }

      ctx.fillStyle = PALETTE.mute;
      ctx.font = "8px sans-serif";
      ctx.textAlign = "right";
      ctx.textBaseline = "middle";
      ctx.fillText(`${maxErr.toFixed(0)}m`, rp.plotX - 3, rp.plotY + 4);
      ctx.fillText("0m", rp.plotX - 3, rp.plotY + rp.plotH - 3);

      ctx.save();
      ctx.beginPath();
      ctx.rect(rp.plotX, rp.plotY, rp.plotW, rp.plotH);
      ctx.clip();

      const drawErrCurve = (getErr: (pt: typeof trace[0]) => number, color: string) => {
        ctx.strokeStyle = color;
        ctx.lineWidth = 2.1;
        ctx.beginPath();
        for (let i = 0; i < trace.length; i++) {
          const px = rp.plotX + (trace[i].step / 12) * rp.plotW;
          const py = rp.plotY + rp.plotH - clamp(getErr(trace[i]) / maxErr, 0, 1) * (rp.plotH - 6) - 3;
          if (i === 0) ctx.moveTo(px, py);
          else ctx.lineTo(px, py);
        }
        ctx.stroke();
      };

      drawErrCurve((pt) => Math.abs(pt.ekfMean - pt.trueX), PALETTE.orange);
      drawErrCurve((pt) => Math.abs(pt.smcMean - pt.trueX), PALETTE.blue);
      ctx.restore();

      ctx.fillStyle = PALETTE.sub;
      ctx.font = isRightCompact ? "8.5px sans-serif" : "9.5px sans-serif";
      ctx.textAlign = "left";
      ctx.textBaseline = "alphabetic";
      ctx.fillText(
        `SMC: ${res.smcErr.toFixed(2)}m | EKF: ${res.ekfErr.toFixed(2)}m`,
        rp.plotX,
        rp.plotY + rp.plotH + 12
      );
      ctx.restore();
    }

    const handles = labR4ParticleFiltersSmcLocalization.getHandles
      ? labR4ParticleFiltersSmcLocalization.getHandles(safe, state)
      : [];
    const innerLeftBounds = estimateInnerBox(panels.left);
    for (const h of handles) {
      drawDragHandle(ctx, h, {
        hovered: isHandleFocused(state, h.id) || state.hoveredHandle === h.id,
        labelOffsetY: sim.view === "corridor" ? 20 : undefined,
        bounds: innerLeftBounds
      });
    }
  },

  Inspector: LabR4Inspector
};
