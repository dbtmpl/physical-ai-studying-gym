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
      title: "1. Three Identical Doors & the Unimodal Trap",
      body: "Imagine waking up blindfolded in a `12`-meter hallway with three identical doors at `2`, `6`, and `9` meters plus one unique end wall at `11.4` meters. Sensing \"doorway\" creates a **multimodal** belief with three separated peaks. On the left, the hallway spans `0` to `12` m with amber bands (`D1`, `D2`, `D3`), a purple `Wall`, and a green robot triangle.\n\nA standard **Extended Kalman Filter (EKF)** (extending [Lab R.1](#lab=hmm-forward-backward-kalman-rts) with one bell curve) fails here because one Gaussian can hold only one peak, stranding the orange curve `3.96 m` off (an estimator failure, not a physical robot jump). A **Particle Filter** (**Sequential Monte Carlo / SMC**) solves this with a **nonparametric** blue particle cloud and histogram covering all three doors at once. Right bars compare `SMC Error` and `EKF Error` against green truth alongside `Eff Sample Ratio`. Next, we see how each tick updates those particles.",
      callout: "A nonparametric cloud of weighted particles tracks multiple separated doorway hypotheses simultaneously where a single Gaussian fails.",
      presetPatch: { view: "corridor", stepCount: 1, numParticles: 120, motionNoise: 0.18, sensorNoise: 0.35, resampleThreshold: 0.5 }
    },
    {
      id: "intro-2",
      kicker: "Importance Sampling",
      title: "2. Predict, Weight, and Normalize",
      body: "Slide 1 tracked multimodal belief with $N$ weighted samples $(x_t^{(i)}, w_t^{(i)})$, where $x_t^{(i)}$ is particle $i$'s guessed coordinate at step $t$ and $w_t^{(i)}$ is its weight (summing to `1`). Every tick runs a three-stage **predict-weight-normalize loop**.\n\nFirst, **predict**: each particle advances by the robot's **odometry** step (`0.85 m`) plus wheel-slip jitter from $p(x_t \\mid x_{t-1}^{(i)})$. Second, **weight**: each particle multiplies its old weight by the **sensor likelihood** $p(y_t \\mid x_t^{(i)})$ scoring how well coordinate $x_t^{(i)}$ explains reading $y_t$ (open hall, door, or wall). Third, **normalize**: divide every weight by the sum so the cloud stays a valid probability distribution. At step `6` on screen, asymmetric door spacing (`4 m` between `D1` and `D2` vs `3 m` between `D2` and `D3`) already locks blue particles onto the robot. Yet repeating this loop without pruning causes a hidden collapse we uncover next.",
      callout: "Every step advances particles via noisy odometry, reweights them by sensor likelihood, and renormalizes weights to sum to one.",
      presetPatch: { view: "corridor", stepCount: 6, numParticles: 120, motionNoise: 0.18, sensorNoise: 0.35, resampleThreshold: 0.5 }
    },
    {
      id: "intro-3",
      kicker: "Weight Degeneracy",
      title: "3. Effective Sample Size Collapse",
      body: "Slide 2 updated weights by multiplying by sensor likelihood on every tick. Repeating this without pruning triggers **weight degeneracy**, an estimator artifact where one lucky particle absorbs nearly `100%` of the mass while $N - 1$ others sit near zero as wasted compute.\n\nSMC tracks this with **Effective Sample Size** $N_{\\mathrm{eff}} = 1 / \\sum_{i=1}^N (w_t^{(i)})^2$, estimating how many unweighted particles the cloud is worth. Uniform weights give $N_{\\mathrm{eff}} = N$ (`100%`); one dominant weight drives $N_{\\mathrm{eff}}$ toward `1`. In this newly switched **Degeneracy Trace** view with resampling off, the left blue curve plots $N_{\\mathrm{eff}} / N$ over steps `0` to `9` against the dashed orange trigger, plunging to `6%` (`6.7 / 120`) and turning dots red below `25%`. On the right, blue `SMC Error` and orange `EKF Error` track error in meters over time. Next, we cure collapse without losing diversity.",
      callout: "Without resampling, multiplicative likelihood updates collapse almost all probability mass onto a tiny fraction of particles.",
      presetPatch: { view: "neff", stepCount: 9, numParticles: 120, motionNoise: 0.18, sensorNoise: 0.35, resampleThreshold: 0.0 }
    },
    {
      id: "intro-4",
      kicker: "Symmetry Breaking",
      title: "4. Resampling, Jitter & Landmark Collapse",
      body: "Slide 3 showed how unpruned weights collapse $N_{\\mathrm{eff}}$ toward `1`. Whenever the effective sample ratio $N_{\\mathrm{eff}} / N$ dips below the adaptive trigger line, **systematic resampling** fixes degeneracy by laying an evenly spaced $N$-pointer comb across cumulative weights `[0, 1]`. High-weight winners get duplicated in proportion to their weight, dead particles get dropped, and every survivor resets to equal weight $1/N$.\n\nCopying particles onto exact duplicate coordinates introduces a second artifact called **sample impoverishment**, where the entire cloud collapses onto a few discrete spikes. Adding **motion roughening jitter** spreads offspring slightly across each active peak to keep the cloud healthy and diverse. Look at the hallway at step `12`: once the robot reaches the unique purple `Wall` at `11.4 m`, **symmetry breaking** wipes out every false hypothesis because no other spot matches the wall. SMC locks cleanly onto the green robot at `0.00 m` error while the orange EKF still lags `0.55 m` behind. Next, you will take the controls across all four phenomena.",
      callout: "Adaptive systematic resampling plus motion roughening keeps particles healthy until a unique landmark collapses global ambiguity.",
      presetPatch: { view: "corridor", stepCount: 12, numParticles: 120, motionNoise: 0.18, sensorNoise: 0.35, resampleThreshold: 0.5 }
    }
  ],

  steps: [
    {
      id: "step-1",
      title: "Multimodal Belief Under Doorway Ambiguity",
      body: "Let us watch global localization unfold from complete initial ignorance on the 12-meter corridor from Slide 1. Right now at step `0`, the green robot sits at `1.20 m` while all `120` blue particles start spread uniformly across the hallway (`4.80 m` initial error for both SMC and the orange EKF).\n\nAdvance the robot forward along the corridor past Door `D1` while staying before the purple end wall (by dragging the green robot handle rightward or moving the rollout control). At step `1` (`D1`), watch the blue histogram split into `3` competing doorway peaks (`D1`, `D2`, `D3`) while the single-peaked orange EKF stays `3.96 m` off. Continue toward Door `D2` (`6.30 m`) to watch the asymmetric spacing between doors eliminate the false peaks for SMC (`0.00 m` error) while the EKF remains stranded `3.08 m` behind.",
      tryPrompt: "Move the robot forward along the corridor past the first identical doorway (before reaching the end wall) to observe multimodal doorway hypotheses and asymmetric disambiguation.",
      presetPatch: { view: "corridor", stepCount: 0, numParticles: 120, motionNoise: 0.18, sensorNoise: 0.35, resampleThreshold: 0.5 },
      visibleControls: ["stepCount", "sensorNoise", "numParticles"],
      visibleLayers: ["corridor"],
      focusHandles: ["sim-handle"],
      whyExplanation: "You just saw why nonparametric clouds outclass unimodal Gaussians in symmetric environments. Because all three doors emit identical sensor likelihoods, Bayes' rule concentrates blue particle weights around `2`, `6`, and `9 m` simultaneously without averaging them into empty space. Once subsequent odometry steps match the unique `4 m` gap between `D1` and `D2`, surviving particles lock onto the true robot while the unimodal EKF stays trapped.",
      takeaway: "Particle filters carry competing multimodal hypotheses forward simultaneously instead of prematurely averaging them into one wrong Gaussian.",
      goal: {
        prompt: "Advance the robot into the multi-doorway corridor region in Corridor Belief view (past initialization and before the final end wall).",
        hint: "Drag the green robot handle rightward or advance the Rollout Step slider past step `0` to see the three doorway peaks appear at `D1` and evolve past `D2`.",
        check: (sim: LabR4Sim) => sim.view === "corridor" && sim.stepCount >= 1 && sim.stepCount <= 8,
        progressText: (sim: LabR4Sim) => {
          const res = computeParticleFilterSmcCorridor({
            numParticles: sim.numParticles,
            motionNoise: sim.motionNoise,
            sensorNoise: sim.sensorNoise,
            resampleThreshold: sim.resampleThreshold,
            stepCount: sim.stepCount,
            seed: 42
          });
          const activeModes = res.trace[res.trace.length - 1]?.modesActive ?? 0;
          return `Step = ${sim.stepCount}/12, Active Modes = ${activeModes}, SMC Err = ${res.smcErr.toFixed(2)} m`;
        }
      },
      formalization: {
        label: "Bootstrap Importance Weight Update",
        formula: "w_t^{(i)} \\propto w_{t-1}^{(i)} \\, p(y_t \\mid x_t^{(i)}), \\quad \\sum_{i=1}^N w_t^{(i)} = 1",
        citations: ["gordon1993bootstrap"]
      },
      microCheck: {
        question: "At step `1`, the hallway robot detects a doorway identical to `D1`, `D2`, and `D3`. Why does the Extended Kalman Filter suffer a huge `3.96 m` error right away?",
        options: [
          "The EKF runs out of floating-point precision after multiplying two numbers",
          "A single Gaussian belief has only one peak, forcing the EKF onto a single wrong guess or an empty average between doors",
          "The EKF requires infinitely many particles to integrate linear hallway motion",
          "The EKF ignores odometry motion commands whenever a door is detected"
        ],
        correctIndex: 1,
        hint: "Count how many probability peaks a single Gaussian bell curve can represent compared with three separated doors.",
        explanation: "Because a Gaussian density is strictly unimodal, the EKF cannot maintain three separated doorway peaks at once. It either averages across empty hallway or commits prematurely to the wrong door."
      }
    },
    {
      id: "step-2",
      title: "Weight Degeneracy & Effective Sample Size",
      body: "Step 1 kept `120` particles healthy because adaptive resampling was turned on. Now inspect what breaks when resampling is disabled. Switch to the **Degeneracy Trace** view to see the blue effective sample ratio $N_{\\mathrm{eff}} / N$ across steps `0` through `9` alongside the dashed orange resampling threshold (currently keeping the final ratio healthy at `65%`).\n\nShut off adaptive resampling by pulling the threshold down into the disabled regime near the bottom of the chart. Watch the blue curve plunge below `25%` into red warning dots (collapsing to `6%`, or only `6.7` effective particles out of `120` at step `9`), diagnosing severe weight degeneracy directly.",
      tryPrompt: "Switch to Degeneracy Trace view and disable adaptive resampling until the effective sample ratio plunges into red degeneracy dots below `10%`.",
      presetPatch: { view: "corridor", stepCount: 9, numParticles: 120, motionNoise: 0.18, sensorNoise: 0.35, resampleThreshold: 0.6 },
      bridgePages: [
        {
          id: "bridge-2",
          kicker: "Sample Health",
          title: "Measuring Particle Weight Collapse",
          body: "In Step 1, you saw particles reweight around matching doorways. What happens if you run `9` consecutive likelihood updates without ever pruning weak particles? On every step, each particle multiplies its old weight by a new sensor likelihood, so even tiny mismatches compound exponentially across time.\n\nSoon one lucky trajectory hoards nearly all probability mass while the remaining $N - 1$ particles become dead weight. SMC diagnoses this collapse using the **Effective Sample Size** $N_{\\mathrm{eff}} = 1 / \\sum_{i=1}^N (w_t^{(i)})^2$: uniform weights give $N_{\\mathrm{eff}} = N$, whereas one dominant weight drives $N_{\\mathrm{eff}}$ down toward `1` (ratio `1 / N`). Next, switch to the trace plot and trigger this collapse deliberately.",
          callout: "Effective sample size exposes when multiplicative reweighting has silently starved almost the entire particle cloud."
        }
      ],
      visibleControls: ["view", "resampleThreshold", "stepCount", "numParticles"],
      visibleLayers: ["neff"],
      focusHandles: ["sim-handle"],
      whyExplanation: "You just triggered classic sequential importance sampling degeneracy. Dropping the adaptive threshold near zero keeps systematic resampling turned off across all nine ticks, allowing multiplicative likelihood factors to compound unpruned. A handful of lucky particles capture nearly unit weight, inflating $\\sum_i (w_t^{(i)})^2$ and collapsing effective sample count toward one.",
      takeaway: "Monitoring effective sample size catches weight degeneracy immediately when unpruned likelihood multiplications starve the particle cloud.",
      goal: {
        prompt: "Switch to Degeneracy Trace view and turn off adaptive resampling to trigger severe weight degeneracy.",
        hint: "Select Degeneracy Trace in View Mode, then drag the threshold handle down (or lower Resample Threshold near zero) so the blue curve dives into red dots.",
        check: (sim: LabR4Sim) => sim.view === "neff" && sim.resampleThreshold <= 0.1,
        progressText: (sim: LabR4Sim) => {
          const res = computeParticleFilterSmcCorridor({
            numParticles: sim.numParticles,
            motionNoise: sim.motionNoise,
            sensorNoise: sim.sensorNoise,
            resampleThreshold: sim.resampleThreshold,
            stepCount: sim.stepCount,
            seed: 42
          });
          return `View: ${sim.view === "neff" ? "Degeneracy Trace" : "Corridor Belief"}, Eff Ratio = ${(res.nEffRatio * 100).toFixed(0)}%`;
        }
      },
      formalization: {
        label: "Effective Sample Size",
        formula: "N_{\\text{eff}} = \\frac{1}{\\sum_{i=1}^N \\left(w_t^{(i)}\\right)^2}",
        citations: ["gordon1993bootstrap", "bishop2006prml"]
      },
      microCheck: {
        question: "While debugging a robot localization run with $N = 120$ particles, you observe the effective sample ratio $N_{\\mathrm{eff}} / N$ plunge close to $1 / N$. What has happened to the particle cloud?",
        options: [
          "All `120` particles hold identical uniform weights $1 / 120$",
          "The particle filter has converged cleanly to three balanced doorway peaks",
          "Nearly `100%` of the weight has collapsed onto a single particle, leaving the other `119` particles as dead weight",
          "Physical sensor noise in the hallway has dropped to zero"
        ],
        correctIndex: 2,
        hint: "Evaluate $1 / \\sum_{i=1}^N w_i^2$ when one weight equals `1` and all other weights equal `0`.",
        explanation: "When one particle holds weight $w_1 \\approx 1$ and the rest sit near `0`, $\\sum w_i^2 \\approx 1$, driving $N_{\\mathrm{eff}} \\approx 1$ and ratio $N_{\\mathrm{eff}} / N \\approx 1 / N$."
      }
    },
    {
      id: "step-3",
      title: "Systematic Resampling & Rejuvenation Jitter",
      body: "Step 2 showed that turning off resampling causes weight degeneracy. Yet turning resampling back on creates a subtle second failure mode whenever motion noise is nearly zero. Look at the corridor right now at step `9` with `80` particles: resampling is disabled (`Eff Sample Ratio` is collapsed at `5%`) and motion jitter sits at its tiny floor (`0.02 m`). If you turn resampling on without adding motion spread, duplicated survivors pile onto identical coordinates (**sample impoverishment**).\n\nFix both failure modes simultaneously: activate a healthy adaptive resampling threshold AND add sufficient motion roughening jitter so cloned offspring fan out across the active peak. Watch `Eff Sample Ratio` rebound cleanly above `60%` while `SMC Error` tightens to `0.00 m`.",
      tryPrompt: "Cure both weight degeneracy and sample impoverishment by enabling active adaptive resampling and adding healthy motion roughening jitter until Eff Sample Ratio rebounds above `60%`.",
      presetPatch: { view: "corridor", stepCount: 9, numParticles: 80, motionNoise: 0.02, sensorNoise: 0.35, resampleThreshold: 0.0 },
      bridgePages: [
        {
          id: "bridge-3",
          kicker: "Sample Impoverishment",
          title: "Why Resampling Needs Roughening Jitter",
          body: "In Step 2, unpruned weights collapsed effective sample size. **Systematic (stratified) resampling** fixes that efficiently: it draws one random offset $u_0 \\in [0, 1/N)$ and lays an evenly spaced $N$-pointer comb $u_j = u_0 + (j - 1)/N$ over cumulative weights `[0, 1]`. Strong particles are duplicated, dead ones vanish, and weights reset uniformly to $1/N$ with minimal Monte Carlo variance.\n\nHowever, duplicating a particle copies its exact coordinate, shrinking the number of unique locations (**sample impoverishment**). If motion noise is near zero, every clone moves in lockstep onto one brittle spike. Pairing systematic resampling with **motion roughening jitter** spreads offspring gently across each active peak, protecting diversity without blurring the belief.",
          callout: "Systematic resampling restores uniform weights, while motion roughening jitter prevents clones from collapsing onto identical points."
        }
      ],
      visibleControls: ["view", "resampleThreshold", "motionNoise", "numParticles"],
      visibleLayers: ["corridor", "neff"],
      focusHandles: ["sim-handle"],
      whyExplanation: "You just balanced the twin failure modes of Sequential Monte Carlo. Raising the adaptive trigger activates low-variance systematic resampling whenever $N_{\\mathrm{eff}} / N$ dips, restoring uniform weights and lifting `Eff Sample Ratio` from `5%` back above `60%`. Raising motion jitter injects local rejuvenation noise after duplication so clones explore the neighborhood instead of collapsing onto single discrete coordinates.",
      takeaway: "Healthy particle filters pair adaptive systematic resampling (to prevent weight degeneracy) with motion roughening jitter (to prevent sample impoverishment).",
      goal: {
        prompt: "Restore a healthy, diverse particle cloud by enabling adaptive systematic resampling and adding sufficient motion roughening jitter.",
        hint: "Raise Resample Threshold into the upper half of its range so resampling triggers regularly, and raise Motion Jitter well above its near-zero floor so cloned particles spread across the mode.",
        check: (sim: LabR4Sim) => sim.resampleThreshold >= 0.5 && sim.motionNoise >= 0.16,
        progressText: (sim: LabR4Sim) => {
          const res = computeParticleFilterSmcCorridor({
            numParticles: sim.numParticles,
            motionNoise: sim.motionNoise,
            sensorNoise: sim.sensorNoise,
            resampleThreshold: sim.resampleThreshold,
            stepCount: sim.stepCount,
            seed: 42
          });
          return `Eff Ratio = ${(res.nEffRatio * 100).toFixed(0)}%, Resampled: ${res.resampled ? "Yes" : "No"}, SMC Err = ${res.smcErr.toFixed(2)} m`;
        }
      },
      formalization: {
        label: "Systematic Stratified Resampling",
        formula: "u_j = u_0 + \\frac{j - 1}{N}, \\quad u_0 \\sim \\mathcal{U}\\left[0, \\frac{1}{N}\\right)",
        citations: ["gordon1993bootstrap"]
      },
      microCheck: {
        question: "A student turns on frequent systematic resampling while setting motion jitter almost to zero. After several steps, every particle has equal weight $1/N$, yet the filter misses the moving robot. Which failure occurred?",
        options: [
          "Particle weights turned negative during normalization",
          "Sample impoverishment: repeated exact copying collapsed the entire cloud onto a handful of identical coordinates with no diversity left",
          "The EKF covariance became multimodal and overwrote the particles",
          "The effective sample size dropped to zero permanently"
        ],
        correctIndex: 1,
        hint: "Ask how many distinct $x$ positions remain after repeatedly copying high-weight particles with near-zero noise.",
        explanation: "Resampling resets weights to $1/N$ (making $N_{\\mathrm{eff}} = N$ look healthy), yet without motion jitter all duplicated particles occupy identical spots, starving spatial diversity (**sample impoverishment**)."
      }
    },
    {
      id: "step-4",
      title: "Symmetry Breaking at the Unique End Wall",
      body: "Steps 1 through 3 built a healthy, diverse particle cloud that tracks multimodal doorway beliefs without degenerating. Now watch how global localization finishes the job when the robot encounters an unmistakable landmark. Right now at step `6`, the robot sits near Door `D2` (`6.30 m`), where SMC already tracks the green triangle at `0.00 m` error while the orange EKF lags `3.08 m` behind.\n\nDrive the robot all the way to the purple `Wall` at the far right end of the 12-meter corridor in **Corridor Belief** view. Confirming this unique end wall collapses any residual ambiguity cleanly onto the true robot (`0.00 m` SMC error), decisively beating the lagging orange EKF (`0.55 m`).",
      tryPrompt: "Advance the robot to the unique purple end wall in Corridor Belief view to trigger final symmetry breaking and lock SMC onto the true pose.",
      presetPatch: { view: "corridor", stepCount: 6, numParticles: 120, motionNoise: 0.18, sensorNoise: 0.35, resampleThreshold: 0.5 },
      bridgePages: [
        {
          id: "bridge-4",
          kicker: "Global Localization",
          title: "Collapsing Ambiguity with a Unique Landmark",
          body: "In perfectly repetitive corridors, even an exact Bayesian filter must stay uncertain until a distinctive clue appears. The purple `Wall` at `11.4 m` supplies that **symmetry-breaking** observation because it exists at only one coordinate along the entire `12`-meter map.\n\nWhen the robot's sensor detects the wall, its likelihood peaks near `1.0` around `11.4 m` and drops roughly a hundredfold to `0.01` everywhere else. Because SMC preserved particles along the true trajectory while keeping the cloud diverse through resampling and jitter, normalization and resampling snap the entire cloud onto the green robot with virtually zero error.",
          callout: "A single distinctive landmark assigns near-zero likelihood to false modes, snapping global localization onto the true pose."
        }
      ],
      visibleControls: ["view", "stepCount", "resampleThreshold", "sensorNoise"],
      visibleLayers: ["corridor"],
      focusHandles: ["sim-handle"],
      whyExplanation: "You just completed full global localization from uniform ignorance to a sharp unimodal lock. At the unique purple wall (`11.4 m`), the measurement likelihood rewards only particles adjacent to the hallway end and suppresses every other location by roughly `100x`. Because SMC kept particles alive on the true trajectory all along, it locks cleanly at `0.00 m` error while the unimodal EKF still lags `0.55 m` behind.",
      takeaway: "Preserving competing modes until a unique symmetry-breaking landmark arrives allows SMC to achieve global localization where unimodal filters lag.",
      goal: {
        prompt: "Reach the unique purple end wall in Corridor Belief view so symmetry breaking locks SMC onto the true robot pose ahead of the EKF.",
        hint: "Drag the green robot handle all the way to the purple Wall at the far right of the corridor (or advance Rollout Step to the final step).",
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
        question: "Why does the Particle Filter lock onto the true robot pose with `0.00 m` error at the end wall while the EKF still lags behind?",
        options: [
          "The Particle Filter carried a healthy cluster on the true trajectory all along, so the unique wall likelihood confirmed it immediately",
          "The EKF stopped integrating odometry motion commands halfway down the corridor",
          "The particle count automatically doubled when the wall was sensed",
          "Reaching the end wall converted the hallway into a linear-Gaussian measurement model"
        ],
        correctIndex: 0,
        hint: "Think about which hypotheses were still alive inside the blue cloud versus inside the single orange Gaussian before step `12`.",
        explanation: "Because SMC never collapsed prematurely onto a single wrong door, particles on the true path survived until the unique wall observation suppressed every competing location and snapped the estimate onto the true robot."
      }
    }
  ],

  masteryQuiz: [
    {
      id: "quiz-1",
      title: "Why Unimodal EKF Fails in Symmetric Hallways",
      kicker: "Non-Gaussian Filtering",
      question: "A warehouse robot wakes up with unknown location and immediately senses one of three identical loading doors. Why does a Particle Filter represent this moment accurately while an Extended Kalman Filter fails?",
      options: [
        "Particle filters assume zero wheel-slip noise between odometry steps",
        "Weighted particles approximate arbitrary multimodal densities with separated clusters, whereas an EKF fits only one Gaussian bell curve",
        "Particle filters solve closed-form matrix inverses over every doorway simultaneously",
        "Particle filters ignore doorway measurements until the robot reaches the end wall"
      ],
      correctIndex: 1,
      hint: "Compare how many distinct peaks a weighted sample cloud versus a single Gaussian distribution can hold.",
      explanation: "A single Gaussian is strictly unimodal, forcing the EKF to commit to one wrong door or average in between. A nonparametric particle cloud naturally maintains three separated peaks at once."
    },
    {
      id: "quiz-2",
      title: "Predict-Weight-Normalize Loop",
      kicker: "SMC Mechanics",
      question: "In a bootstrap Particle Filter, how are particle weights updated when a new hallway sensor observation $y_t$ arrives after moving the particles with odometry?",
      options: [
        "Every weight is reset to $1 / N$ before checking the sensor",
        "Each particle's weight is replaced by its horizontal velocity in meters per second",
        "Particles are sorted from left to right and assigned linearly increasing ranks",
        "Each prior weight $w_{t-1}^{(i)}$ is multiplied by the measurement likelihood $p(y_t \\mid x_t^{(i)})$ and renormalized so all weights sum to `1`"
      ],
      correctIndex: 3,
      hint: "Recall Bayes' rule: posterior is proportional to prior times observation likelihood.",
      explanation: "Importance sampling updates weights via $w_t^{(i)} \\propto w_{t-1}^{(i)} p(y_t \\mid x_t^{(i)})$ and divides by the total sum so the weighted particles remain a valid discrete probability distribution."
    },
    {
      id: "quiz-3",
      title: "Diagnosing Weight Degeneracy",
      kicker: "Degeneracy",
      question: "After running nine steps without resampling in a `120`-particle filter, one particle carries weight `0.99` while the other `119` share `0.01`. What value does the Effective Sample Size $N_{\\mathrm{eff}} = 1 / \\sum_{i=1}^N w_i^2$ report?",
      options: [
        "Slightly above `1` (nearly `1%` of $N$), signaling severe weight degeneracy",
        "Approximately $N^2 = 14{,}400$, signaling maximum diversity",
        "Exactly $N / 2 = 60$, regardless of how skewed the weights become",
        "A negative number that forces the filter to reset uniformly"
      ],
      correctIndex: 0,
      hint: "Compute $1 / (0.99^2 + \\text{tiny})$.",
      explanation: "Because $0.99^2 \\approx 0.98$, $N_{\\mathrm{eff}} \\approx 1 / 0.98 \\approx 1.02$. Nearly all `119` remaining particles contribute nothing, proving severe weight collapse."
    },
    {
      id: "quiz-4",
      title: "Preventing Sample Impoverishment",
      kicker: "Resampling Tradeoffs",
      question: "Why must adaptive systematic resampling be paired with stochastic motion roughening jitter in real robotic localization?",
      options: [
        "To push the Kalman gain to `1.0` on every sensor ping",
        "To disable the sensor likelihood function after the first doorway",
        "To spread duplicated offspring locally across each active mode so repeated resampling does not collapse the cloud onto a few identical points",
        "To make particle weights grow exponentially without needing normalization"
      ],
      correctIndex: 2,
      hint: "Ask what happens to particle positions when the same high-weight particle is copied twenty times with zero noise.",
      explanation: "Systematic resampling duplicates promising particles at identical coordinates. Motion jitter rejuvenates those copies locally across the mode, preventing sample impoverishment."
    },
    {
      id: "quiz-5",
      title: "Global Symmetry Breaking",
      kicker: "Global Localization",
      question: "How does reaching the unique purple end wall at `11.4 m` collapse a multimodal corridor belief onto one sharp robot pose?",
      options: [
        "It scatters all `120` particles uniformly back across the `12`-meter hallway",
        "It assigns high sensor likelihood exclusively to particles near `11.4 m` and tiny likelihood elsewhere, so normalization and resampling wipe out false modes",
        "It turns off the prediction step permanently so particles freeze in place",
        "It inflates sensor noise variance to infinity so all landmarks look identical"
      ],
      correctIndex: 1,
      hint: "Compare the likelihood ratio between a particle at `11.4 m` and a particle at `6.0 m` when the wall sensor fires.",
      explanation: "Because only the end wall matches the wall observation, particles near false modes receive near-zero likelihood (`~0.01`), allowing normalization and resampling to concentrate all mass onto the true pose."
    }
  ],

  diveDeeper: [
    {
      id: "dd-intro-1",
      slideId: "intro-1",
      title: "Empirical Point-Mass Posterior Approximation & Monte Carlo Localization",
      category: "theory",
      markdown:
        "A particle filter replaces a parametric Gaussian density with an empirical mixture of weighted Dirac delta spikes: $p(x_t \\mid y_{1:t}) \\approx \\sum_{i=1}^N w_t^{(i)} \\delta(x_t - x_t^{(i)})$. Because this representation places zero parametric restriction on shape, skew, or number of peaks, it solves the **kidnapped-robot** and **global localization** problems effortlessly where unimodal EKF/UKF estimators diverge. For any bounded test function $g(x)$, expectations reduce directly to the weighted sum $\\sum_i w_t^{(i)} g(x_t^{(i)})$.",
      formula: "p(x_t \\mid y_{1:t}) \\approx \\sum_{i=1}^N w_t^{(i)} \\delta\\!\\left(x_t - x_t^{(i)}\\right), \\quad \\mathbb{E}[g(x_t)] \\approx \\sum_{i=1}^N w_t^{(i)} g\\!\\left(x_t^{(i)}\\right)",
      citations: ["gordon1993bootstrap", "bishop2006prml"]
    },
    {
      id: "dd-intro-2",
      slideId: "intro-2",
      title: "Sequential Importance Sampling (SIS) & Proposal Choice",
      category: "theory",
      markdown:
        "In general Sequential Importance Sampling, particles are proposed from $q(x_t \\mid x_{t-1}^{(i)}, y_t)$ and reweighted by $w_t^{(i)} \\propto w_{t-1}^{(i)} \\frac{p(y_t \\mid x_t^{(i)}) p(x_t^{(i)} \\mid x_{t-1}^{(i)})}{q(x_t^{(i)} \\mid x_{t-1}^{(i)}, y_t)}$. Gordon, Salmond, and Smith's **bootstrap filter** chooses the transition prior $q = p(x_t \\mid x_{t-1})$ as proposal, cancelling the transition ratio cleanly and leaving $w_t^{(i)} \\propto w_{t-1}^{(i)} p(y_t \\mid x_t^{(i)})$. While simple, the prior proposal can waste particles when the sensor likelihood is much sharper than motion noise.",
      formula: "w_t^{(i)} \\propto w_{t-1}^{(i)} \\frac{p(y_t \\mid x_t^{(i)})\\, p(x_t^{(i)} \\mid x_{t-1}^{(i)})}{q(x_t^{(i)} \\mid x_{t-1}^{(i)}, y_t)} \\xrightarrow{q = p(x_t \\mid x_{t-1})} w_{t-1}^{(i)}\\, p(y_t \\mid x_t^{(i)})",
      citations: ["gordon1993bootstrap", "barfoot2017"]
    },
    {
      id: "dd-intro-3",
      slideId: "intro-3",
      title: "Why Importance Weight Variance Grows Unboundedly Without Resampling",
      category: "theory",
      markdown:
        "In pure SIS without resampling, the unnormalized importance weights track the full path density $p(x_{0:t} \\mid y_{1:t}) / q(x_{0:t} \\mid y_{1:t})$. A classic theorem proves that the variance of these importance weights can only increase monotonically over time $t$, forcing $N_{\\mathrm{eff}}$ to decay exponentially toward `1` as trajectory length grows. Thus resampling is mathematically unavoidable for long-horizon sequential filtering, not merely an optional heuristic.",
      formula: "\\mathrm{Var}_{q}\\!\\left(w_t\\right) \\ge \\mathrm{Var}_{q}\\!\\left(w_{t-1}\\right), \\quad N_{\\mathrm{eff}} = \\frac{1}{\\sum_{i=1}^N (w_t^{(i)})^2} \\in [1, N]",
      citations: ["gordon1993bootstrap", "bishop2006prml"]
    },
    {
      id: "dd-intro-4",
      slideId: "intro-4",
      title: "Adaptive Gating, Systematic Resampling & Curse of Dimensionality",
      category: "systems",
      markdown:
        "Resampling at every single step introduces unnecessary Monte Carlo noise when weights are already nearly balanced; **adaptive resampling** triggers only when $N_{\\mathrm{eff}} / N < \\tau_{\\mathrm{res}}$ (commonly `0.5`). While particle filters excel in 2D/3D robot localization (`x, y, yaw`), sample count needed to cover a $d$-dimensional space grows exponentially with $d$. High-dimensional SLAM therefore pairs particles over robot pose with analytical Kalman filters per landmark (**Rao-Blackwellized Particle Filters / FastSLAM**).",
      formula: "\\text{Resample iff } \\frac{N_{\\mathrm{eff}}}{N} < \\tau_{\\mathrm{res}}, \\quad p(x_{1:t}, m \\mid y_{1:t}) = p(x_{1:t} \\mid y_{1:t})\\, p(m \\mid x_{1:t}, y_{1:t})",
      citations: ["barfoot2017", "bishop2006prml"]
    },
    {
      id: "dd-step-1",
      slideId: "step-1",
      title: "Why EKF Linearization Fails on Non-Convex Corridor Likelihoods",
      category: "architecture",
      markdown:
        "An Extended Kalman Filter computes a first-order Taylor Jacobian of the measurement model around its single current mean $\\hat{x}_{t\\mid t-1}$. When the true observation likelihood $p(y_t \\mid x)$ has three identical peaks at `2`, `6`, and `9 m`, local linearization sees only whichever single peak sits nearest to the current mean (or zero gradient in the flat hallway between them). As a result, EKF posterior covariance becomes severely overconfident around a false mode while ignoring competing peaks completely.",
      formula: "y_t \\approx h(\\hat{x}_{t\\mid t-1}) + H_t (x_t - \\hat{x}_{t\\mid t-1}) + v_t, \\quad H_t = \\left.\\frac{\\partial h}{\\partial x}\\right|_{\\hat{x}_{t\\mid t-1}}",
      citations: ["kalman1960filter", "barfoot2017"]
    },
    {
      id: "dd-bridge-2",
      slideId: "bridge-2",
      title: "Derivation of Effective Sample Size From Importance Weight Variance",
      category: "theory",
      markdown:
        "For normalized weights $w_i$ summing to `1`, the coefficient of variation squared is $\\mathrm{CV}^2 = \\frac{1}{N}\\sum_{i=1}^N (N w_i - 1)^2 = N \\sum_{i=1}^N w_i^2 - 1$. The approximate effective sample size is defined as $N_{\\mathrm{eff}} = \\frac{N}{1 + \\mathrm{CV}^2} = \\frac{1}{\\sum_{i=1}^N w_i^2}$. Checking both endpoints confirms the intuition: uniform weights ($w_i = 1/N$) give $\\mathrm{CV}^2 = 0$ and $N_{\\mathrm{eff}} = N$, whereas a single spike ($w_1 = 1$) gives $\\mathrm{CV}^2 = N - 1$ and $N_{\\mathrm{eff}} = 1$.",
      formula: "N_{\\mathrm{eff}} = \\frac{N}{1 + \\mathrm{CV}^2(w)} = \\frac{1}{\\sum_{i=1}^N (w_t^{(i)})^2}",
      citations: ["bishop2006prml", "gordon1993bootstrap"]
    },
    {
      id: "dd-step-2",
      slideId: "step-2",
      title: "Log-Space Weight Updates & Log-Sum-Exp Normalization",
      category: "systems",
      markdown:
        "Just like forward HMM messages in Lab R.1, multiplying tiny likelihoods $p(y_t \\mid x_t^{(i)})$ across many steps or dozens of lidar beams can underflow every particle weight to `0.0` in floating-point memory, producing `0/0 = NaN` during normalization. Production SMC implementations therefore accumulate log-weights $\\ell_t^{(i)} = \\ell_{t-1}^{(i)} + \\ln p(y_t \\mid x_t^{(i)})$ and subtract $m = \\max_j \\ell_t^{(j)}$ before exponentiating via the **log-sum-exp** trick.",
      formula: "w_t^{(i)} = \\frac{\\exp(\\ell_t^{(i)} - m)}{\\sum_{j=1}^N \\exp(\\ell_t^{(j)} - m)}, \\quad m = \\max_j \\ell_t^{(j)}",
      citations: ["bishop2006prml", "barfoot2017"]
    },
    {
      id: "dd-bridge-3",
      slideId: "bridge-3",
      title: "Multinomial vs Stratified vs Systematic Resampling Complexity",
      category: "systems",
      markdown:
        "Naive **multinomial resampling** draws $N$ independent uniform numbers in `[0, 1]` and binary-searches the cumulative weight array in $O(N \\log N)$ time, introducing high sampling variance that can accidentally drop modest modes. **Systematic resampling** draws only *one* uniform offset $u_0 \\sim \\mathcal{U}[0, 1/N)$ and steps a single pointer linearly across the cumulative distribution in $O(N)$ time, guaranteeing that any particle with weight $w_i$ gets either $\\lfloor N w_i \\rfloor$ or $\\lceil N w_i \\rceil$ copies.",
      formula: "u_j = u_0 + \\frac{j - 1}{N}, \\quad N_i \\in \\left\\{\\lfloor N w_i \\rfloor,\\, \\lceil N w_i \\rceil\\right\\}",
      citations: ["gordon1993bootstrap", "barfoot2017"]
    },
    {
      id: "dd-step-3",
      slideId: "step-3",
      title: "Roughening Jitter, KLD-Sampling & Resample-Move MCMC",
      category: "architecture",
      markdown:
        "When motion noise is small or the robot stands stationary, Gordon et al. (1993) recommended **roughening**: adding zero-mean Gaussian jitter proportional to sample spread $K \\cdot E \\cdot N^{-1/d}$ after resampling to prevent particle collapse. Advanced robotics filters also use **KLD-sampling** (dynamically shrinking $N$ once the cloud collapses from three doors to one tight peak) or a **resample-move** Metropolis-Hastings kernel that rejuvenates particles without perturbing the exact posterior.",
      formula: "\\tilde{x}_t^{(i)} = x_t^{(a_i)} + \\varepsilon_i, \\quad \\varepsilon_i \\sim \\mathcal{N}\\!\\left(0,\\, \\sigma_{\\mathrm{rough}}^2\\right)",
      citations: ["gordon1993bootstrap", "barfoot2017"]
    },
    {
      id: "dd-bridge-4",
      slideId: "bridge-4",
      title: "Likelihood Ratios, Asymmetric Spacing & Global Identifiability",
      category: "theory",
      markdown:
        "Global localization resolves ambiguity through two mechanisms visible in this corridor: **metric asymmetry** (doors spaced `4 m` then `3 m` apart mean only one starting door yields a second door hit after `4` meters of odometry) and **unique landmarks** (the end wall at `11.4 m` with likelihood ratio `1.0 / 0.01 = 100` against non-wall coordinates). Both multiply the posterior odds of the true mode over every false mode until competing clusters drop below `1/N` and vanish upon resampling.",
      formula: "\\frac{p(x_{\\mathrm{true}} \\mid y_{1:t})}{p(x_{\\mathrm{false}} \\mid y_{1:t})} = \\frac{p(x_{\\mathrm{true}})}{p(x_{\\mathrm{false}})} \\prod_{k=1}^t \\frac{p(y_k \\mid x_{\\mathrm{true}, k})}{p(y_k \\mid x_{\\mathrm{false}, k})}",
      citations: ["bishop2006prml", "barfoot2017"]
    },
    {
      id: "dd-step-4",
      slideId: "step-4",
      title: "Monte Carlo Convergence Rate & Particle Count Tradeoffs",
      category: "systems",
      markdown:
        "Under mild regularity conditions, the empirical mean of an $N$-particle filter converges to the exact Bayesian posterior mean at the Monte Carlo rate $O(1/\\sqrt{N})$, independent of state dimension once modes are populated. Too few particles risk **mode extinction** (accidentally dropping the true doorway cluster before symmetry breaks), whereas excessive particles burn CPU budget linearly per step. Choosing $N$ alongside adaptive resampling balances global reliability against real-time control rates.",
      formula: "\\mathbb{E}\\!\\left[\\left(\\sum_{i=1}^N w_t^{(i)} x_t^{(i)} - \\mathbb{E}[x_t \\mid y_{1:t}]\\right)^2\\right] = O\\!\\left(\\frac{1}{N}\\right)",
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
