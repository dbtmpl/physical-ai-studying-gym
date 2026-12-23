import React from "react";
import {
  PALETTE,
  clamp,
  computeResponsiveTwoPanels,
  drawDragHandle,
  drawPanelFrame,
  isHandleFocused
} from "../../components/canvasPrimitives";
import { computeGenerativePerceptionEigWorldEval } from "../../sim/spatialCvCore";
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

export interface LabV4Sim {
  view: "eig" | "eval";
  camAngleDeg: number;
  numRays: number;
  diffusionNoiseScale: number;
  rolloutHorizon: number;
  numEvalSeeds: number;
  lastParamsKey: string;
}

const DEFAULT_PARAMS: LabParams = {
  view: "eig",
  camAngleDeg: 20,
  numRays: 18,
  diffusionNoiseScale: 0.45,
  rolloutHorizon: 12,
  numEvalSeeds: 12
};

function toSimParams(params: LabParams): LabV4Sim {
  const viewRaw = String(params.view ?? "eig");
  const view: "eig" | "eval" = viewRaw === "eval" ? "eval" : "eig";
  const camAngleDeg = clamp(Math.round(Number(params.camAngleDeg ?? 20)), 0, 350);
  const numRays = clamp(Math.round(Number(params.numRays ?? 18)), 8, 36);
  const diffusionNoiseScale = clamp(Number(params.diffusionNoiseScale ?? 0.45), 0.05, 1.0);
  const rolloutHorizon = clamp(Math.round(Number(params.rolloutHorizon ?? 12)), 2, 24);
  const numEvalSeeds = clamp(Math.round(Number(params.numEvalSeeds ?? 12)), 4, 40);
  const lastParamsKey = `${view}|${camAngleDeg}|${numRays}|${diffusionNoiseScale.toFixed(2)}|${rolloutHorizon}|${numEvalSeeds}`;
  return { view, camAngleDeg, numRays, diffusionNoiseScale, rolloutHorizon, numEvalSeeds, lastParamsKey };
}

function syncSimWithParams(sim: LabV4Sim, params: LabParams): void {
  const next = toSimParams(params);
  if (sim.lastParamsKey !== next.lastParamsKey) {
    Object.assign(sim, next);
  }
}

const LabV4Inspector: React.FC<LabInspectorProps<LabV4Sim>> = ({ params, setParam }) => {
  const p = toSimParams(params);
  return React.createElement(
    "div",
    { style: { display: "flex", flexDirection: "column", gap: "10px", fontSize: "12px" } },
    React.createElement(
      "div",
      { style: { display: "flex", gap: "6px" } },
      [
        { key: "eig", label: "Active EIG" },
        { key: "eval", label: "World Eval" }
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
    p.view === "eig"
      ? React.createElement(
          "div",
          { style: { display: "flex", flexDirection: "column", gap: "8px" } },
          React.createElement(
            "div",
            null,
            React.createElement("label", { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } }, `Camera Angle: ${p.camAngleDeg} deg`),
            React.createElement("input", {
              type: "range",
              min: 0,
              max: 350,
              step: 10,
              value: p.camAngleDeg,
              onChange: (e: React.ChangeEvent<HTMLInputElement>) => setParam("camAngleDeg", parseInt(e.target.value, 10)),
              style: { width: "100%" }
            })
          ),
          React.createElement(
            "div",
            null,
            React.createElement("label", { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } }, `Ray Count: ${p.numRays}`),
            React.createElement("input", {
              type: "range",
              min: 8,
              max: 36,
              step: 2,
              value: p.numRays,
              onChange: (e: React.ChangeEvent<HTMLInputElement>) => setParam("numRays", parseInt(e.target.value, 10)),
              style: { width: "100%" }
            })
          )
        )
      : React.createElement(
          "div",
          { style: { display: "flex", flexDirection: "column", gap: "8px" } },
          React.createElement(
            "div",
            null,
            React.createElement("label", { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } }, `Diffusion Noise: ${p.diffusionNoiseScale.toFixed(2)}`),
            React.createElement("input", {
              type: "range",
              min: 0.05,
              max: 1.0,
              step: 0.05,
              value: p.diffusionNoiseScale,
              onChange: (e: React.ChangeEvent<HTMLInputElement>) => setParam("diffusionNoiseScale", parseFloat(e.target.value)),
              style: { width: "100%" }
            })
          ),
          React.createElement(
            "div",
            null,
            React.createElement("label", { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } }, `Rollout Horizon: ${p.rolloutHorizon}`),
            React.createElement("input", {
              type: "range",
              min: 2,
              max: 24,
              step: 2,
              value: p.rolloutHorizon,
              onChange: (e: React.ChangeEvent<HTMLInputElement>) => setParam("rolloutHorizon", parseInt(e.target.value, 10)),
              style: { width: "100%" }
            })
          ),
          React.createElement(
            "div",
            null,
            React.createElement("label", { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } }, `Eval Seeds: ${p.numEvalSeeds}`),
            React.createElement("input", {
              type: "range",
              min: 4,
              max: 40,
              step: 2,
              value: p.numEvalSeeds,
              onChange: (e: React.ChangeEvent<HTMLInputElement>) => setParam("numEvalSeeds", parseInt(e.target.value, 10)),
              style: { width: "100%" }
            })
          )
        )
  );
};

export const labV4GenerativePerceptionActiveEigWorldEval: LabDefinition<LabV4Sim> = {
  slug: "generative-perception-active-eig-world-eval",
  code: "V.4",
  pillarId: "pillar7_cv",
  title: "Generative Perception, Active Next-Best-View EIG & Closed-Loop World-Model Eval",
  shortTitle: "Active EIG & World Eval",
  subtitle: "Maximize ray-cast Expected Information Gain around occluders, inspect diffusion depth edge variance, and test closed-loop policy rank reversal with bootstrap CIs.",
  tags: ["Spatial CV", "Robotics", "2026 Frontier"],
  previewKind: "active-eig",
  controlsSummary: "Switch between active EIG viewpoint planning and diffusion depth / closed-loop policy evaluation; tune camera angle, ray count, noise scale, horizon, and seed count.",
  landmarkPapers: ["ke2024marigold", "bishop2006prml"],

  defaultParams: DEFAULT_PARAMS,

  initSim: (params: LabParams): LabV4Sim => toSimParams(params),
  resetSim: (sim: LabV4Sim, params: LabParams) => {
    Object.assign(sim, toSimParams(params));
  },

  presets: [
    {
      id: "occluded-front",
      label: "Occluded Front View",
      description: "Camera stalled behind the occluder wall with near-zero information gain.",
      params: { view: "eig", camAngleDeg: 0, numRays: 18, diffusionNoiseScale: 0.45, rolloutHorizon: 12, numEvalSeeds: 12 }
    },
    {
      id: "nbv-orbit",
      label: "Next-Best-View Orbit",
      description: "Camera orbiting to the far side behind the wall to inspect unknown cells directly.",
      params: { view: "eig", camAngleDeg: 180, numRays: 24, diffusionNoiseScale: 0.45, rolloutHorizon: 12, numEvalSeeds: 12 }
    },
    {
      id: "noisy-depth-edge",
      label: "Noisy Depth Edge",
      description: "Stochastic latent diffusion depth samples fanning out sharply at the occlusion step.",
      params: { view: "eval", camAngleDeg: 20, numRays: 18, diffusionNoiseScale: 0.85, rolloutHorizon: 12, numEvalSeeds: 12 }
    },
    {
      id: "closed-loop-reversal",
      label: "Closed-Loop Reversal",
      description: "Long rollout horizon with 32 paired seeds tightening bootstrap CI around rank reversal.",
      params: { view: "eval", camAngleDeg: 20, numRays: 18, diffusionNoiseScale: 0.45, rolloutHorizon: 18, numEvalSeeds: 32 }
    }
  ],

  controls: [
    {
      kind: "segment",
      key: "view",
      label: "View Mode",
      options: [
        { label: "Active EIG", value: "eig" },
        { label: "World Eval", value: "eval" }
      ]
    },
    {
      kind: "slider",
      key: "camAngleDeg",
      label: "Camera Angle",
      min: 0,
      max: 350,
      step: 10,
      visibleWhen: (p: LabParams) => String(p.view ?? "eig") === "eig"
    },
    {
      kind: "slider",
      key: "numRays",
      label: "Ray Count",
      min: 8,
      max: 36,
      step: 2,
      visibleWhen: (p: LabParams) => String(p.view ?? "eig") === "eig"
    },
    {
      kind: "slider",
      key: "diffusionNoiseScale",
      label: "Diffusion Noise",
      min: 0.05,
      max: 1.0,
      step: 0.05,
      visibleWhen: (p: LabParams) => String(p.view ?? "eig") === "eval"
    },
    {
      kind: "slider",
      key: "rolloutHorizon",
      label: "Rollout Horizon",
      min: 2,
      max: 24,
      step: 2,
      visibleWhen: (p: LabParams) => String(p.view ?? "eig") === "eval"
    },
    {
      kind: "slider",
      key: "numEvalSeeds",
      label: "Eval Seeds",
      min: 4,
      max: 40,
      step: 2,
      visibleWhen: (p: LabParams) => String(p.view ?? "eig") === "eval"
    }
  ],

  introPages: [
    {
      id: "intro-1",
      kicker: "Active Perception",
      title: "Choosing Camera Views by Information Gain",
      body: "Static cameras miss whatever hides behind an occluder wall. Active next-best-view planning casts candidate rays over an occupancy belief grid and moves the camera toward the angle that reduces Shannon binary entropy the most.",
      callout: "Expected Information Gain scores viewpoints in exact bits of uncertainty removed.",
      presetPatch: { view: "eig", camAngleDeg: 0, numRays: 18 }
    },
    {
      id: "intro-2",
      kicker: "Belief Mapping",
      title: "Clearing Unknown Cells Behind Obstacles",
      body: "Each unknown voxel behind the central wall begins at occupancy probability $p = 0.5$ with maximum entropy $H = 1.0$ bit. Orbiting the camera past 100 to 250 degrees lets rays bypass the wall and collapse uncertainty, building on [Lab V.3](#lab=lidar-sparse-conv-bev-occupancy-fusion).",
      callout: "A camera blocked by a wall reads near-zero EIG until it orbits around the edge.",
      presetPatch: { view: "eig", camAngleDeg: 180, numRays: 24 }
    },
    {
      id: "intro-3",
      kicker: "Diffusion Depth",
      title: "Generative Depth Ensembles Flag Occlusion Edges",
      body: "Latent diffusion depth estimators like Marigold sample multiple stochastic denoising trajectories, building on score SDEs from [Lab D.3](#lab=score-sdes-probability-flow-cfg-dit). Flat walls agree tightly across samples, while sharp foreground-background edges show bimodal variance spikes.",
      callout: "Multi-sample depth standard deviation pinpoints risky occlusion step edges automatically.",
      presetPatch: { view: "eval", diffusionNoiseScale: 0.8, rolloutHorizon: 6, numEvalSeeds: 12 }
    },
    {
      id: "intro-4",
      kicker: "Closed-Loop Eval",
      title: "Why Open-Loop Benchmarks Reverse Policy Rankings",
      body: "As seen in world-model planning ([Lab 4.3](#lab=world-models-jepa-mpc)) and sim-to-real noise ([Lab 4.8](#lab=sensor-physics-sim-to-real)), single-step open-loop accuracy masks compounding drift. Over long closed-loop horizons, a slightly noisier predictor with lower drift rate overtakes the open-loop winner.",
      callout: "Open-loop validation scores often crown the wrong policy once actions feed back into state.",
      presetPatch: { view: "eval", diffusionNoiseScale: 0.45, rolloutHorizon: 18, numEvalSeeds: 12 }
    },
    {
      id: "intro-5",
      kicker: "Statistical Rigor",
      title: "Paired Bootstrap Confidence Intervals",
      body: "Comparing policies on just a handful of noisy seeds can flip rankings by pure luck. Running paired bootstrap resampling over more evaluation seeds shrinks the 95% confidence interval for the closed-loop performance gap until the winner is statistically certified.",
      callout: "More paired evaluation seeds tighten bootstrap CIs around true closed-loop gains.",
      presetPatch: { view: "eval", diffusionNoiseScale: 0.45, rolloutHorizon: 18, numEvalSeeds: 32 }
    }
  ],

  steps: [
    {
      id: "step-1",
      title: "Orbit Around the Wall to Maximize EIG",
      body: "The left panel displays a 12x12 occupancy belief map with a dark occluder wall blocking an amber unknown pocket ($H = 1$ bit/cell). Starting at 20 degrees, the camera stares straight into the wall. Orbit Camera Angle into the 100 to 250 degree arc to maximize ray-cast Expected Information Gain.",
      tryPrompt: "Orbit Camera Angle between 100 and 250 degrees in Active EIG view.",
      presetPatch: { view: "eig", camAngleDeg: 20, numRays: 18 },
      visibleControls: ["view", "camAngleDeg", "numRays"],
      focusHandles: ["sim-handle"],
      takeaway: "Moving behind the occluder maximizes bits of entropy cleared by the camera frustum.",
      whyExplanation: "Rays starting at 20 degrees terminate on the dark occluder before touching any unknown cell, yielding zero EIG; orbiting past 100 degrees opens direct line-of-sight into the amber unknown region.",
      goal: {
        prompt: "Set Camera Angle between 100 and 250 degrees in Active EIG view.",
        check: (sim: LabV4Sim) => sim.view === "eig" && sim.camAngleDeg >= 100 && sim.camAngleDeg <= 250,
        progressText: (sim: LabV4Sim) => `Angle = ${sim.camAngleDeg} deg (target 100..250)`
      },
      formalization: {
        label: "Expected Information Gain",
        formula: "\\text{EIG}(\\theta) = \\sum_{i \\in \\mathcal{R}(\\theta)} \\left[ H(p_i) - H(p_i^{\\text{obs}}) \\right]",
        citations: ["bishop2006prml"]
      },
      microCheck: {
        question: "What does Expected Information Gain measure for a candidate camera pose?",
        options: [
          "The total pixel count rendered on the GPU monitor",
          "The reduction in Shannon entropy across unknown occupancy cells observed by its rays",
          "The shortest Euclidean distance from the robot to the nearest wall",
          "The frame rate of the latent diffusion denoising schedule"
        ],
        correctIndex: 1,
        explanation: "EIG sums the drop in binary entropy from unknown occupancy belief ($p = 0.5$) down to observed belief over every cell intersected by rays from that pose."
      }
    },
    {
      id: "step-2",
      title: "Inspect Diffusion Depth Variance at Edges",
      body: "Switch to the World Eval view to inspect six latent diffusion depth samples crossing a sharp step edge from 2.0m to 6.5m. The shaded blue band shows $\\pm 1\\sigma$ standard deviation. Raise Diffusion Noise to 0.75 or higher to watch variance amplify most sharply right at the occlusion jump.",
      tryPrompt: "Switch to World Eval view and raise Diffusion Noise to 0.75 or higher.",
      presetPatch: { view: "eval", diffusionNoiseScale: 0.3, rolloutHorizon: 12, numEvalSeeds: 12 },
      bridgePages: [
        {
          id: "bridge-2",
          kicker: "Epistemic Uncertainty",
          title: "Why Ensembles Disagree at Occlusion Steps",
          body: "Foreground-background boundaries are ambiguous under monocular noise. Sampling multiple latent diffusion trajectories exposes that bimodal depth uncertainty directly instead of hiding it inside one point estimate.",
          callout: "Ensemble spread flags depth discontinuities before planners collide with thin edges."
        }
      ],
      visibleControls: ["view", "diffusionNoiseScale", "rolloutHorizon"],
      focusHandles: ["sim-handle"],
      takeaway: "Latent diffusion ensembles reveal high epistemic depth variance right at occlusion boundaries.",
      whyExplanation: "Each sample denoises independently across the step discontinuity, splitting between near and far depths around x = 9..11 while staying tightly clustered over flat surfaces.",
      goal: {
        prompt: "Switch to World Eval view and set Diffusion Noise >= 0.75.",
        check: (sim: LabV4Sim) => sim.view === "eval" && sim.diffusionNoiseScale >= 0.75,
        progressText: (sim: LabV4Sim) => `Noise = ${sim.diffusionNoiseScale.toFixed(2)} (target >= 0.75)`
      },
      formalization: {
        label: "Empirical Depth Uncertainty",
        formula: "\\sigma(x) = \\sqrt{\\frac{1}{S - 1} \\sum_{s=1}^{S} \\left(d_s(x) - \\bar{d}(x)\\right)^2}",
        citations: ["ke2024marigold"]
      }
    },
    {
      id: "step-3",
      title: "Certify Closed-Loop Rank Reversal",
      body: "On the right panel in World Eval view, Policy A beats Policy B in single-step open-loop evaluation, yet Policy B compounds errors more slowly in closed loop. Increase Rollout Horizon to 18 or higher and Eval Seeds to 30 or more to trigger rank reversal and shrink the paired bootstrap 95% CI.",
      tryPrompt: "Set Rollout Horizon >= 18 and Eval Seeds >= 30 in World Eval view.",
      presetPatch: { view: "eval", diffusionNoiseScale: 0.45, rolloutHorizon: 6, numEvalSeeds: 8 },
      bridgePages: [
        {
          id: "bridge-3",
          kicker: "Evaluation Rigor",
          title: "Open-Loop Wins Can Lose in Closed Loop",
          body: "Open-loop replay feeds ground-truth observations at every tick, hiding how tiny prediction errors compound. Multi-seed closed-loop rollouts with paired bootstrap CIs expose the true winner.",
          callout: "Always rank embodied world models using closed-loop rollouts and uncertainty intervals."
        }
      ],
      visibleControls: ["view", "rolloutHorizon", "numEvalSeeds"],
      focusHandles: ["sim-handle"],
      takeaway: "Paired bootstrap confidence intervals shrink with more seeds while revealing closed-loop rank reversal.",
      whyExplanation: "Policy A starts stronger open-loop yet decays faster per step ($0.085$ vs $0.032$), so long horizons flip the winner toward B while more seeds narrow bootstrap uncertainty around B minus A.",
      goal: {
        prompt: "Set Rollout Horizon >= 18 and Eval Seeds >= 30 in World Eval view.",
        check: (sim: LabV4Sim) => sim.view === "eval" && sim.rolloutHorizon >= 18 && sim.numEvalSeeds >= 30,
        progressText: (sim: LabV4Sim) => `H=${sim.rolloutHorizon}, Seeds=${sim.numEvalSeeds}`
      },
      formalization: {
        label: "Paired Bootstrap Difference",
        formula: "\\Delta^*_b = \\frac{1}{M} \\sum_{i=1}^{M} \\left(R^{(B)}_{\\pi_b(i)} - R^{(A)}_{\\pi_b(i)}\\right)",
        citations: ["bishop2006prml"]
      }
    }
  ],

  masteryQuiz: [
    {
      id: "q1",
      title: "Expected Information Gain",
      question: "What does Expected Information Gain (EIG) quantify when choosing the next-best-view camera angle?",
      options: [
        "The total GPU memory required to render a 3D mesh",
        "The physical wheel torque needed to rotate the robot base",
        "The expected reduction in Shannon entropy across unknown occupancy cells seen by camera rays",
        "The number of RGB color channels captured per pixel"
      ],
      correctIndex: 2,
      hint: "Measure uncertainty before vs after ray-casting unknown voxels.",
      explanation: "EIG sums the drop in binary entropy from unknown occupancy ($p = 0.5$) down to observed probability over all cells reached from that viewpoint."
    },
    {
      id: "q2",
      title: "Diffusion Depth Ensembles",
      question: "How does a latent diffusion depth model like Marigold expose epistemic uncertainty around sharp object edges?",
      options: [
        "By drawing multiple stochastic denoising samples and computing per-pixel spread",
        "By freezing the noise seed so every run produces identical pixels",
        "By replacing depth values with constant room temperature",
        "By disabling the denoising U-Net on boundary pixels"
      ],
      correctIndex: 0,
      hint: "Compare sample variance over flat walls vs sharp foreground-background jumps.",
      explanation: "Multiple reverse-diffusion draws agree closely on smooth surfaces but spread widely across ambiguous occlusion edges, highlighting epistemic uncertainty."
    },
    {
      id: "q3",
      title: "Closed-Loop Rank Reversal",
      question: "Why can Policy B outperform Policy A in closed-loop rollouts even when Policy A scores higher on open-loop single-step tests?",
      options: [
        "Open-loop datasets always sort policies alphabetically",
        "Open-loop replay resets to ground truth each tick, masking faster compounding error decay in Policy A",
        "Closed-loop execution disables all camera sensors permanently",
        "Bootstrap resampling always reverses the ordering of positive numbers"
      ],
      correctIndex: 1,
      hint: "Think about how per-step error rates multiply over a long horizon H.",
      explanation: "Because open-loop tests inject ground-truth state at every step, they hide compounding drift that causes a higher-drift model to fall behind over long closed-loop horizons."
    },
    {
      id: "q4",
      title: "Bootstrap Seed Scaling",
      question: "What happens to the width of a paired bootstrap 95% confidence interval when you increase the number of independent evaluation seeds?",
      options: [
        "It grows linearly with the seed count",
        "It oscillates randomly between zero and infinity",
        "It stays permanently fixed regardless of sample size",
        "It narrows as sampling variance around the mean difference shrinks"
      ],
      correctIndex: 3,
      hint: "Recall how standard error scales with $1/\\sqrt{M}$ evaluation trials.",
      explanation: "Increasing evaluation seeds provides more independent paired samples, shrinking standard error and narrowing the 95% bootstrap confidence interval."
    },
    {
      id: "q5",
      title: "CI Containing Zero",
      question: "What does it mean if a 95% paired bootstrap confidence interval for Policy B minus Policy A spans zero?",
      options: [
        "Both policies achieved exactly 100% success on every seed",
        "The observed difference is not yet statistically separable from random seed noise at the 0.05 level",
        "Policy A suffered a fatal NaN overflow in the ray-caster",
        "Active EIG dropped to negative infinity bits"
      ],
      correctIndex: 1,
      hint: "Zero inside the interval means positive and negative gaps remain plausible.",
      explanation: "When zero lies inside the 95% confidence interval, the evidence does not yet reject zero true difference between the two policies."
    }
  ],

  diveDeeper: [
    {
      id: "dd-eig",
      title: "Entropy & Bayesian Active Perception",
      category: "theory",
      markdown: "Bishop (2006) covers Shannon entropy and mutual information as the foundation of Bayesian experimental design. Active viewpoint selection evaluates candidate sensor poses by summing entropy drops across hidden occupancy cells.",
      formula: "H(p) = -p \\log_2 p - (1 - p)\\log_2(1 - p)",
      citations: ["bishop2006prml"]
    },
    {
      id: "dd-marigold",
      title: "Marigold Latent Diffusion Depth Estimation",
      category: "architecture",
      markdown: "Ke et al. (2024) repurpose pretrained latent diffusion generators for affine-invariant monocular depth estimation, yielding sharp occlusion boundaries and natural ensemble uncertainty from multiple denoising seeds.",
      citations: ["ke2024marigold"]
    },
    {
      id: "dd-eval",
      title: "Paired Bootstrap CIs in World-Model Evaluation",
      category: "systems",
      markdown: "Evaluating embodied world models requires closed-loop rollouts on shared initial seeds plus paired bootstrap intervals so compounding drift and rank reversals are measured rigorously before deployment.",
      citations: ["bishop2006prml", "ke2024marigold"]
    }
  ],

  getHandles: (safe: SafeRect, state: LabRenderState<LabV4Sim>): DragHandle[] => {
    syncSimWithParams(state.sim, state.params);
    const { left } = computeResponsiveTwoPanels(safe, true, true);
    return [
      {
        id: "sim-handle",
        x: left.x + left.w * 0.5,
        y: left.y + left.h - 14,
        radius: 9,
        label: state.sim.view === "eig" ? "drag angle" : "drag noise"
      }
    ];
  },

  onDrag: (handleId: string, pointer: PointerCtx, sim: LabV4Sim) => {
    if (handleId === "sim-handle") {
      if (sim.view === "eig") {
        sim.camAngleDeg = ((Math.round(sim.camAngleDeg + pointer.dx * 1.2) % 360) + 360) % 360;
      } else {
        sim.diffusionNoiseScale = clamp(sim.diffusionNoiseScale + pointer.dx * 0.005, 0.05, 1.0);
      }
    }
  },

  getHud: (sim: LabV4Sim, params: LabParams): HudMetric[] => {
    syncSimWithParams(sim, params);
    const res = computeGenerativePerceptionEigWorldEval({
      camAngleDeg: sim.camAngleDeg,
      numRays: sim.numRays,
      diffusionNoiseScale: sim.diffusionNoiseScale,
      rolloutHorizon: sim.rolloutHorizon,
      numEvalSeeds: sim.numEvalSeeds
    });
    if (sim.view === "eig") {
      return [
        { label: "Angle", value: `${sim.camAngleDeg} deg`, tone: "blue" },
        { label: "Cam EIG", value: `${res.eigBits.toFixed(1)}b`, tone: "green" },
        { label: "Best Ang", value: `${res.bestAngleDeg} deg`, tone: "purple" },
        { label: "Rays", value: `${sim.numRays}`, tone: "ink" }
      ];
    }
    return [
      { label: "B - A Gap", value: (res.policyBClosed - res.policyAClosed).toFixed(2), tone: res.policyBClosed > res.policyAClosed ? "green" : "orange" },
      { label: "CI Low", value: res.ciLow.toFixed(2), tone: "blue" },
      { label: "CI High", value: res.ciHigh.toFixed(2), tone: "purple" },
      { label: "Rank Rev", value: res.rankReversed ? "YES" : "NO", tone: res.rankReversed ? "red" : "green" }
    ];
  },

  draw: (ctx: CanvasRenderingContext2D, safe: SafeRect, state: LabRenderState<LabV4Sim>) => {
    syncSimWithParams(state.sim, state.params);
    const sim = state.sim;
    const res = computeGenerativePerceptionEigWorldEval({
      camAngleDeg: sim.camAngleDeg,
      numRays: sim.numRays,
      diffusionNoiseScale: sim.diffusionNoiseScale,
      rolloutHorizon: sim.rolloutHorizon,
      numEvalSeeds: sim.numEvalSeeds
    });

    const { left, right } = computeResponsiveTwoPanels(safe, true, true);
    const isCompact = left.w < 260 || left.h < 220;

    drawPanelFrame(
      ctx,
      left.x,
      left.y,
      left.w,
      left.h,
      sim.view === "eig" ? "Belief Map & Camera FOV" : "Diffusion Depth Ensemble",
      undefined,
      PALETTE.blue
    );
    drawPanelFrame(
      ctx,
      right.x,
      right.y,
      right.w,
      right.h,
      sim.view === "eig" ? "EIG vs Orbital Angle" : "Open vs Closed-Loop Policy",
      undefined,
      PALETTE.purple
    );

    ctx.save();
    ctx.textAlign = "left";
    ctx.textBaseline = "alphabetic";

    if (sim.view === "eig") {
      const mapN = 12;
      const cell = Math.max(5, Math.min((left.w - 32) / mapN, (left.h - 86) / mapN));
      const gW = mapN * cell;
      const startX = left.x + (left.w - gW) * 0.5;
      const startY = left.y + (isCompact ? 22 : 30);

      for (let r = 0; r < mapN; r++) {
        for (let c = 0; c < mapN; c++) {
          const val = res.beliefMap[r][c];
          const isOcc = res.occluderMask[r][c] === 1;
          ctx.fillStyle = isOcc ? "#334155" : val > 0.4 ? "rgba(235, 104, 52, 0.72)" : PALETTE.soft;
          ctx.fillRect(startX + c * cell, startY + r * cell, cell - 1, cell - 1);
        }
      }

      const cx = startX + (res.cameraPos[0] + 0.5) * cell;
      const cy = startY + (res.cameraPos[1] + 0.5) * cell;
      const lookAng = Math.atan2(5.5 - res.cameraPos[1], 5.5 - res.cameraPos[0]);
      const halfFov = (45 * Math.PI) / 180;

      ctx.fillStyle = "rgba(42, 120, 214, 0.25)";
      ctx.beginPath();
      ctx.moveTo(cx, cy);
      ctx.arc(cx, cy, cell * 4.2, lookAng - halfFov, lookAng + halfFov);
      ctx.closePath();
      ctx.fill();

      ctx.fillStyle = PALETTE.blue;
      ctx.beginPath();
      ctx.arc(cx, cy, 4.5, 0, Math.PI * 2);
      ctx.fill();

      ctx.fillStyle = PALETTE.ink;
      ctx.font = "9px sans-serif";
      ctx.fillText(`EIG ${res.eigBits.toFixed(1)}b | Best ${res.bestAngleDeg} deg`, left.x + 14, left.y + left.h - 46);

      // Right: EIG curve over 0..350 deg
      const gx = right.x + 18;
      const gy = right.y + (isCompact ? 26 : 36);
      const gw = Math.max(80, right.w - 36);
      const gh = Math.max(44, right.h - (isCompact ? 64 : 78));
      const maxBits = Math.max(1, ...res.eigCurve.map((pt) => pt.eigBits));

      ctx.strokeStyle = PALETTE.line;
      ctx.lineWidth = 1;
      ctx.strokeRect(gx, gy, gw, gh);

      ctx.strokeStyle = PALETTE.blue;
      ctx.lineWidth = 2;
      ctx.beginPath();
      res.eigCurve.forEach((pt, i) => {
        const px = gx + (pt.angleDeg / 350) * gw;
        const py = gy + gh - (pt.eigBits / maxBits) * (gh - 6) - 3;
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      });
      ctx.stroke();

      const curPx = gx + (sim.camAngleDeg / 350) * gw;
      const curPy = gy + gh - (res.eigBits / maxBits) * (gh - 6) - 3;
      ctx.fillStyle = PALETTE.red;
      ctx.beginPath();
      ctx.arc(curPx, curPy, 4.5, 0, Math.PI * 2);
      ctx.fill();

      const bestPt = res.eigCurve.find((pt) => pt.angleDeg === res.bestAngleDeg) ?? res.eigCurve[0];
      const bestPx = gx + (bestPt.angleDeg / 350) * gw;
      const bestPy = gy + gh - (bestPt.eigBits / maxBits) * (gh - 6) - 3;
      ctx.fillStyle = PALETTE.green;
      ctx.beginPath();
      ctx.arc(bestPx, bestPy, 4.5, 0, Math.PI * 2);
      ctx.fill();

      ctx.fillStyle = PALETTE.sub;
      ctx.font = "9px sans-serif";
      ctx.fillText("Red=Now", gx, gy + gh + 14);
      ctx.textAlign = "right";
      ctx.fillText(`Green=Best (${res.bestAngleDeg} deg)`, gx + gw, gy + gh + 14);
      ctx.textAlign = "left";
    } else {
      // Left: Diffusion depth ensemble
      const gx = left.x + 18;
      const gy = left.y + (isCompact ? 24 : 32);
      const gw = Math.max(80, left.w - 36);
      const gh = Math.max(40, left.h - (isCompact ? 90 : 104));

      ctx.strokeStyle = PALETTE.line;
      ctx.lineWidth = 1;
      ctx.strokeRect(gx, gy, gw, gh);

      ctx.fillStyle = "rgba(42, 120, 214, 0.22)";
      ctx.beginPath();
      for (let x = 0; x < 20; x++) {
        const px = gx + (x / 19) * gw;
        const pyTop = gy + gh - clamp((res.depthMean[x] + res.depthStd[x]) / 9.0, 0, 1) * gh;
        if (x === 0) ctx.moveTo(px, pyTop);
        else ctx.lineTo(px, pyTop);
      }
      for (let x = 19; x >= 0; x--) {
        const px = gx + (x / 19) * gw;
        const pyBot = gy + gh - clamp((res.depthMean[x] - res.depthStd[x]) / 9.0, 0, 1) * gh;
        ctx.lineTo(px, pyBot);
      }
      ctx.closePath();
      ctx.fill();

      for (let s = 0; s < res.depthSamples.length; s++) {
        ctx.strokeStyle = s % 2 === 0 ? "rgba(235, 104, 52, 0.45)" : "rgba(27, 175, 122, 0.45)";
        ctx.lineWidth = 1.2;
        ctx.beginPath();
        for (let x = 0; x < 20; x++) {
          const px = gx + (x / 19) * gw;
          const py = gy + gh - clamp(res.depthSamples[s][x] / 9.0, 0, 1) * gh;
          if (x === 0) ctx.moveTo(px, py);
          else ctx.lineTo(px, py);
        }
        ctx.stroke();
      }

      ctx.strokeStyle = PALETTE.red;
      ctx.lineWidth = 2;
      ctx.beginPath();
      for (let x = 0; x < 20; x++) {
        const px = gx + (x / 19) * gw;
        const py = gy + gh - clamp(res.depthTrue[x] / 9.0, 0, 1) * gh;
        if (x === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }
      ctx.stroke();

      ctx.fillStyle = PALETTE.ink;
      ctx.font = "9px sans-serif";
      ctx.fillText(
        isCompact
          ? `n=${sim.diffusionNoiseScale.toFixed(2)} | Red=True`
          : `Noise ${sim.diffusionNoiseScale.toFixed(2)} | Red=True | Band=+/-1s`,
        gx,
        left.y + left.h - 46
      );

      // Right: Open-loop vs closed-loop bars + stacked CI/Rank reversal badges
      const rx = right.x + 16;
      const rw = Math.max(80, right.w - 32);
      const topY = right.y + (isCompact ? 24 : 32);

      ctx.fillStyle = res.rankReversed ? PALETTE.red : PALETTE.green;
      ctx.font = isCompact ? "bold 9px sans-serif" : "bold 10px sans-serif";
      ctx.fillText(res.rankReversed ? "Rank Reversal: YES" : "Rank Reversal: NO", rx, topY);
      ctx.fillStyle = PALETTE.sub;
      ctx.font = "9px sans-serif";
      ctx.fillText(`95% CI (B-A): [${res.ciLow.toFixed(2)}, ${res.ciHigh.toFixed(2)}]`, rx, topY + 13);

      const bY = topY + 24;
      const bH = Math.max(40, right.y + right.h - bY - 24);
      const slotW = rw / 4;
      const barW = Math.max(10, slotW * 0.56);
      const bars = [
        { label: "A-Op", val: res.policyAOpen, color: "rgba(42, 120, 214, 0.55)" },
        { label: "B-Op", val: res.policyBOpen, color: "rgba(27, 175, 122, 0.55)" },
        { label: "A-Cl", val: res.policyAClosed, color: PALETTE.blue },
        { label: "B-Cl", val: res.policyBClosed, color: PALETTE.green }
      ];

      bars.forEach((b, i) => {
        const bx = rx + i * slotW + (slotW - barW) * 0.5;
        const h = clamp(b.val, 0, 1) * (bH - 14);
        const by = bY + bH - h;
        ctx.fillStyle = b.color;
        ctx.fillRect(bx, by, barW, h);
        ctx.fillStyle = PALETTE.ink;
        ctx.font = "8.5px sans-serif";
        ctx.textAlign = "center";
        ctx.fillText(b.val.toFixed(2), bx + barW * 0.5, by - 3);
        ctx.fillText(b.label, bx + barW * 0.5, bY + bH + 11);
      });
      ctx.textAlign = "left";
    }

    const handles = labV4GenerativePerceptionActiveEigWorldEval.getHandles
      ? labV4GenerativePerceptionActiveEigWorldEval.getHandles(safe, state)
      : [];
    for (const h of handles) {
      drawDragHandle(ctx, h, { hovered: isHandleFocused(state, h.id) || state.hoveredHandle === h.id });
    }

    ctx.restore();
  },

  Inspector: LabV4Inspector
};
