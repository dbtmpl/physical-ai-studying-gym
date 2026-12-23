import React from "react";
import {
  PALETTE,
  clamp,
  computeResponsiveTwoPanels,
  drawDragHandle,
  drawPanelFrame,
  isHandleFocused,
  type PanelBox
} from "../../components/canvasPrimitives";
import {
  computeImportanceSampling,
  computeMhGibbsHmc2D,
  computeEbmContrastiveDivergence
} from "../../sim/genDiffusionCore";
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

export interface LabD1Sim {
  view: "is" | "mcmc" | "ebm";
  proposalScale: number;
  dim: number;
  method: "mh" | "gibbs" | "hmc";
  stepSize: number;
  leapfrogL: number;
  corrRho: number;
  cdSteps: number;
  lrSteps: number;
  animTime: number;
  lastParamsSig: string;
}

const DEFAULT_PARAMS: LabParams = {
  view: "is",
  proposalScale: 1.4,
  dim: 10,
  method: "hmc",
  stepSize: 0.08,
  leapfrogL: 10,
  corrRho: 0.65,
  cdSteps: 8,
  lrSteps: 12
};

function toSimParams(params: LabParams): Omit<LabD1Sim, "animTime"> {
  const viewRaw = String(params.view ?? "is");
  const view: "is" | "mcmc" | "ebm" =
    viewRaw === "mcmc" ? "mcmc" : viewRaw === "ebm" ? "ebm" : "is";
  const proposalScale = clamp(Number(params.proposalScale ?? 1.4), 0.5, 2.6);
  const dim = clamp(Math.round(Number(params.dim ?? 10)), 1, 20);
  const methodRaw = String(params.method ?? "hmc");
  const method: "mh" | "gibbs" | "hmc" =
    methodRaw === "mh" ? "mh" : methodRaw === "gibbs" ? "gibbs" : "hmc";
  const stepSize = clamp(Number(params.stepSize ?? 0.08), 0.01, 0.18);
  const leapfrogL = clamp(Math.round(Number(params.leapfrogL ?? 10)), 1, 20);
  const corrRho = clamp(Number(params.corrRho ?? 0.65), 0.1, 0.85);
  const cdSteps = clamp(Math.round(Number(params.cdSteps ?? 8)), 5, 12);
  const lrSteps = clamp(Math.round(Number(params.lrSteps ?? 12)), 1, 25);
  const lastParamsSig = `${view}|${proposalScale.toFixed(3)}|${dim}|${method}|${stepSize.toFixed(3)}|${leapfrogL}|${corrRho.toFixed(3)}|${cdSteps}|${lrSteps}`;
  return {
    view,
    proposalScale,
    dim,
    method,
    stepSize,
    leapfrogL,
    corrRho,
    cdSteps,
    lrSteps,
    lastParamsSig
  };
}

function syncSimWithParams(sim: LabD1Sim, params: LabParams): void {
  const next = toSimParams(params);
  if (sim.lastParamsSig !== next.lastParamsSig) {
    Object.assign(sim, next);
  }
}

interface TrackGeom {
  x0: number;
  x1: number;
  y: number;
  radius: number;
}

function getPanelTrack(panel: PanelBox): TrackGeom {
  const isCompactH = panel.h < 120;
  const padX = panel.w < 260 ? 18 : 26;
  const x0 = panel.x + padX;
  const x1 = Math.max(x0 + 30, panel.x + panel.w - padX);
  const y = panel.y + panel.h - (isCompactH ? 11 : 16);
  const radius = isCompactH ? 7 : 10;
  return { x0, x1, y, radius };
}

function trackXFromValue(track: TrackGeom, val: number, min: number, max: number): number {
  const t = clamp((val - min) / Math.max(1e-6, max - min), 0, 1);
  return track.x0 + t * (track.x1 - track.x0);
}

function valueFromTrackX(track: TrackGeom, px: number, min: number, max: number): number {
  const t = clamp((px - track.x0) / Math.max(1, track.x1 - track.x0), 0, 1);
  return min + t * (max - min);
}

function drawSliderRail(
  ctx: CanvasRenderingContext2D,
  track: TrackGeom,
  accent: string,
  minLabel?: string,
  maxLabel?: string
): void {
  ctx.save();
  ctx.strokeStyle = PALETTE.line;
  ctx.lineWidth = 3;
  ctx.lineCap = "round";
  ctx.beginPath();
  ctx.moveTo(track.x0, track.y);
  ctx.lineTo(track.x1, track.y);
  ctx.stroke();

  ctx.strokeStyle = `${accent}44`;
  ctx.lineWidth = 1.5;
  ctx.beginPath();
  ctx.moveTo(track.x0, track.y - 3);
  ctx.lineTo(track.x0, track.y + 3);
  ctx.moveTo(track.x1, track.y - 3);
  ctx.lineTo(track.x1, track.y + 3);
  ctx.stroke();

  if (minLabel && maxLabel && track.x1 - track.x0 >= 140) {
    ctx.fillStyle = PALETTE.mute;
    ctx.font = "500 9px ui-monospace, SFMono-Regular, Menlo, monospace";
    ctx.textBaseline = "middle";
    ctx.textAlign = "right";
    ctx.fillText(minLabel, track.x0 - 5, track.y);
    ctx.textAlign = "left";
    ctx.fillText(maxLabel, track.x1 + 5, track.y);
  }
  ctx.restore();
}

export const labD1McmcHmcEbm: LabDefinition<LabD1Sim> = {
  slug: "mcmc-gibbs-hmc-ebm-langevin",
  code: "D.1",
  pillarId: "gen_diffusion",
  title: "MCMC, Hamiltonian Monte Carlo & Energy-Based Models",
  shortTitle: "MCMC, HMC & EBM",
  subtitle: "Explore high-dimensional importance sampling collapse, MCMC chain dynamics on curved valleys, and contrastive divergence learning for energy-based models.",
  tags: ["ML Theory", "Foundational"],
  previewKind: "hmc-ebm",
  controlsSummary: "Compare importance sampling degeneracy in high dimensions, Metropolis vs Gibbs vs Symplectic HMC on curved banana distributions, and 1D EBM contrastive divergence training.",
  landmarkPapers: ["bishop2006prml", "neal2011hmc", "lippe2025uvadlc"],

  defaultParams: DEFAULT_PARAMS,

  initSim: (params: LabParams): LabD1Sim => ({
    ...toSimParams(params),
    animTime: 0
  }),

  resetSim: (sim: LabD1Sim, params: LabParams) => {
    Object.assign(sim, toSimParams(params));
    sim.animTime = 0;
  },

  stepSim: (sim: LabD1Sim, dt: number) => {
    sim.animTime += dt;
  },

  presets: [
    {
      id: "is-collapse",
      label: "High-Dim IS Collapse",
      description: "Observe exponential effective sample size collapse as dimensionality grows to 16.",
      params: { view: "is", proposalScale: 1.6, dim: 16 }
    },
    {
      id: "hmc-banana",
      label: "Symplectic HMC on Banana",
      description: "Traverse difficult curved valley geometry with high acceptance and low autocorrelation.",
      params: { view: "mcmc", method: "hmc", stepSize: 0.09, leapfrogL: 12, corrRho: 0.75 }
    },
    {
      id: "mh-random-walk",
      label: "Metropolis Random Walk",
      description: "Witness slow exploration and high lag-1 autocorrelation in a curved valley.",
      params: { view: "mcmc", method: "mh", stepSize: 0.04, leapfrogL: 5, corrRho: 0.5 }
    },
    {
      id: "ebm-cd",
      label: "EBM Contrastive Divergence",
      description: "Shape unnormalized energy function to match data distribution via Langevin particles.",
      params: { view: "ebm", cdSteps: 10, lrSteps: 18 }
    }
  ],

  controls: [
    {
      kind: "segment",
      key: "view",
      label: "Simulation View",
      options: [
        { label: "Importance Samp", value: "is" },
        { label: "MCMC & HMC", value: "mcmc" },
        { label: "EBM Divergence", value: "ebm" }
      ]
    },
    {
      kind: "slider",
      key: "proposalScale",
      label: "Proposal Scale s",
      min: 0.5,
      max: 2.6,
      step: 0.05,
      visibleWhen: (p: LabParams) => String(p.view ?? "is") === "is"
    },
    {
      kind: "slider",
      key: "dim",
      label: "Dimension d",
      min: 1,
      max: 20,
      step: 1,
      visibleWhen: (p: LabParams) => String(p.view ?? "is") === "is"
    },
    {
      kind: "segment",
      key: "method",
      label: "Sampler Method",
      options: [
        { label: "MH", value: "mh" },
        { label: "Gibbs", value: "gibbs" },
        { label: "HMC", value: "hmc" }
      ],
      visibleWhen: (p: LabParams) => String(p.view ?? "is") === "mcmc"
    },
    {
      kind: "slider",
      key: "stepSize",
      label: "Step Size eps",
      min: 0.01,
      max: 0.18,
      step: 0.01,
      visibleWhen: (p: LabParams) => String(p.view ?? "is") === "mcmc"
    },
    {
      kind: "slider",
      key: "leapfrogL",
      label: "Leapfrog Steps L",
      min: 1,
      max: 20,
      step: 1,
      visibleWhen: (p: LabParams) => String(p.view ?? "is") === "mcmc"
    },
    {
      kind: "slider",
      key: "corrRho",
      label: "Valley Curvature Rho",
      min: 0.1,
      max: 0.85,
      step: 0.05,
      visibleWhen: (p: LabParams) => String(p.view ?? "is") === "mcmc"
    },
    {
      kind: "slider",
      key: "cdSteps",
      label: "CD Langevin Steps",
      min: 5,
      max: 12,
      step: 1,
      visibleWhen: (p: LabParams) => String(p.view ?? "is") === "ebm"
    },
    {
      kind: "slider",
      key: "lrSteps",
      label: "Learning Iterations",
      min: 1,
      max: 25,
      step: 1,
      visibleWhen: (p: LabParams) => String(p.view ?? "is") === "ebm"
    }
  ],

  introPages: [
    {
      id: "intro-1",
      kicker: "High Dimensions",
      title: "Why Darts Miss High-Dimensional Shells",
      body: "Imagine throwing random darts from a flashlight beam to measure the volume of a thin soap-bubble shell in 10 dimensions: almost every dart misses the shell or lands on one rare hit that swamps the average. On screen right now, the left/top panel plots the blue Effective Sample Size (ESS) ratio curve collapsing from dimension 1 to 20, with a green dot at $d = 10$ and a draggable Scale $s$ handle along the bottom rail. The right/bottom panel displays 24 normalized sample weights where the tallest amber bar already dominates the blue bars.",
      callout: "See [Lab M.1](#lab=bayes-decision-kl-divergence) for foundational KL divergence properties.",
      presetPatch: { view: "is", proposalScale: 1.4, dim: 10 }
    },
    {
      id: "intro-2",
      kicker: "Markov Chains",
      title: "From Importance Weights to Chains",
      body: "When independent darts waste almost all their weights, we switch to a Markov chain that walks locally inside high-probability regions. In the left/top panel, blue contours shade a curved banana valley while the amber trail traces random-walk Metropolis proposals crawling slowly around the bend. The right/bottom bars track acceptance, lag-1 autocorrelation, and Hamiltonian energy drift.",
      callout: "High lag-1 autocorrelation means successive samples barely move to fresh regions.",
      presetPatch: { view: "mcmc", method: "mh", stepSize: 0.08, leapfrogL: 10, corrRho: 0.65 }
    },
    {
      id: "intro-3",
      kicker: "Symplectic HMC",
      title: "Hamiltonian Dynamics & Leapfrog",
      body: "Instead of stumbling blindly in random directions, Hamiltonian Monte Carlo pairs position with auxiliary momentum and slides along energy contours like a frictionless marble on a curved track. Notice the bright green leapfrog arc leaping smoothly across the curved banana valley while keeping acceptance high and autocorrelation low.",
      callout: "Compare with [Lab 0.5](#lab=lagrangian-symplectic-equivariance) for symplectic integrator invariants.",
      presetPatch: { view: "mcmc", method: "hmc", stepSize: 0.08, leapfrogL: 10, corrRho: 0.65 }
    },
    {
      id: "intro-4",
      kicker: "Energy-Based Models",
      title: "Unnormalized Boltzmann Densities",
      body: "What if we do not know the target density formula in advance and must learn it from data? Energy-based models define probability via an unnormalized Boltzmann density $p_\\theta(x) = \\frac{1}{Z_\\theta} e^{-E_\\theta(x)}$. On screen, the blue curve shows the bimodal target density, the purple curve shows the learned model density, and the right panel tracks discrete KL divergence across gradient updates.",
      callout: "Computing the normalizing partition function $Z_\\theta$ requires integrating over all states.",
      presetPatch: { view: "ebm", cdSteps: 8, lrSteps: 12 }
    },
    {
      id: "intro-5",
      kicker: "Contrastive Divergence",
      title: "Langevin Particles & CD Training",
      body: "Contrastive Divergence avoids computing $Z_\\theta$ directly by pulling down energy at true data points while pushing up energy at negative particles (shown as amber ticks along the bottom axis) generated by short Langevin chains. Increasing Langevin steps and training iterations carves two deeper energy wells around the bimodal data peaks.",
      callout: "Short-run Langevin dynamics approximates the intractable model expectation gradient.",
      presetPatch: { view: "ebm", cdSteps: 11, lrSteps: 18 }
    }
  ],

  steps: [
    {
      id: "step-1",
      title: "Importance Sampling Collapse",
      body: "In the left panel, the blue curve traces the analytical Effective Sample Size (ESS) ratio across dimensions 1 to 20 for your chosen proposal width $s$, with a green dot marking the active dimension. In the right panel, 24 vertical bars show normalized sample weights where a single amber spike swallows most of the total mass whenever the proposal scale mismatches the target.",
      tryPrompt: "Drag the Scale s handle or adjust Proposal Scale and Dimension until ESS ratio exceeds 50%.",
      presetPatch: { view: "is", proposalScale: 1.6, dim: 12 },
      bridgePages: [
        {
          id: "bridge-1",
          kicker: "Curse of Dimensionality",
          title: "Thin Shells in High-Dimensional Space",
          body: "In 1D or 2D, a slightly wide Gaussian proposal still overlaps the target peak. By 12 to 20 dimensions, volume grows exponentially with radius so probability mass concentrates in a narrow spherical shell; any variance mismatch puts nearly all proposal draws outside that shell, collapsing Effective Sample Size toward one single lucky sample.",
          callout: "Watch how tightening proposal scale s toward 1.0 restores balanced weights across all draws."
        }
      ],
      visibleControls: ["view", "proposalScale", "dim"],
      visibleLayers: ["is-curve", "weights-bar"],
      focusHandles: ["proposalScale"],
      takeaway: "Effective sample size drops exponentially as dimension increases whenever proposal variance mismatches the target.",
      whyExplanation: "In high dimensions, probability mass sits on a thin radial shell rather than near the origin. Matching proposal scale s toward 1.0 aligns the proposal shell with the target shell, preventing one exponential likelihood ratio from dominating and lifting the ESS ratio above 50%.",
      goal: {
        prompt: "Reduce proposal scale or dimension until ESS ratio exceeds 50%",
        check: (sim: LabD1Sim) => {
          const res = computeImportanceSampling({ proposalScale: sim.proposalScale, dim: sim.dim });
          return res.analyticalEssRatio > 0.5;
        },
        progressText: (sim: LabD1Sim) =>
          `ESS Ratio: ${(computeImportanceSampling({ proposalScale: sim.proposalScale, dim: sim.dim }).analyticalEssRatio * 100).toFixed(1)}%`
      },
      formalization: {
        label: "Effective Sample Size Formula",
        formula: "\\text{ESS} = \\frac{1}{\\sum_{l=1}^L (w^{(l)})^2}, \\quad w^{(l)} \\propto \\frac{p(z^{(l)})}{q(z^{(l)})}",
        note: "Measures how many independent draws an importance-weighted sample is worth.",
        citations: ["bishop2006prml"]
      },
      microCheck: {
        question: "What happens to the Effective Sample Size (ESS) ratio as dimension d increases from 1 to 20 with a mismatched proposal scale?",
        options: [
          "It remains constant near 1.0",
          "It collapses exponentially toward zero due to weight degeneracy",
          "It increases linearly with dimension",
          "It oscillates periodically with zero decay"
        ],
        correctIndex: 1,
        explanation: "Weight variance grows exponentially with dimension whenever proposal and target variances differ, concentrating all mass on a single draw."
      }
    },
    {
      id: "step-2",
      title: "MCMC & Symplectic HMC on Curved Valleys",
      body: "Switching from independent importance weights to a Markov chain, the left panel plots a curved 2D banana density in blue with the sampled chain path in amber and the latest leapfrog momentum arc in green. Right now Metropolis random-walk proposals crawl slowly along the valley (`Lag-1 Autocorr` near 0.94). Switch to HMC to let gradients steer distant proposals.",
      tryPrompt: "Switch Sampler Method to HMC so acceptance exceeds 90% and lag-1 autocorrelation drops below 0.75.",
      presetPatch: { view: "mcmc", method: "mh", stepSize: 0.14, leapfrogL: 10, corrRho: 0.78 },
      bridgePages: [
        {
          id: "bridge-2",
          kicker: "Weights to Chains",
          title: "Replacing Global Darts with Gradient-Guided Dynamics",
          body: "Importance sampling fails in high dimensions because unguided draws miss thin target manifolds. Markov Chain Monte Carlo stays on the manifold by taking sequential steps, yet isotropic random-walk Metropolis proposals still bounce off steep valley walls. By introducing auxiliary momentum and following energy gradients, Hamiltonian Monte Carlo glides smoothly along curved contours.",
          callout: "Compare the meandering amber chain in Metropolis against the sweeping green leapfrog arc in HMC."
        }
      ],
      visibleControls: ["view", "method", "stepSize", "leapfrogL"],
      visibleLayers: ["density-grid", "mcmc-path", "leapfrog-arc"],
      focusHandles: ["stepSize", "leapfrogL"],
      takeaway: "HMC exploits energy gradients to traverse curved probability valleys with high acceptance and low autocorrelation.",
      whyExplanation: "Metropolis random walks make blind isotropic jumps that either stay tiny (high autocorrelation) or hit steep walls. HMC integrates Hamiltonian equations with analytical potential gradients, proposing distant states along constant-energy contours so acceptance exceeds 90% while lag-1 autocorrelation falls.",
      goal: {
        prompt: "Switch to HMC with acceptance above 90% and lag-1 autocorrelation below 0.75",
        check: (sim: LabD1Sim) => {
          if (sim.method !== "hmc") return false;
          const res = computeMhGibbsHmc2D({
            method: sim.method,
            steps: 100,
            stepSize: sim.stepSize,
            leapfrogL: sim.leapfrogL,
            corrRho: sim.corrRho
          });
          return res.acceptanceRate > 0.9 && res.lag1Autocorr < 0.75;
        },
        progressText: (sim: LabD1Sim) => {
          const res = computeMhGibbsHmc2D({
            method: sim.method,
            steps: 100,
            stepSize: sim.stepSize,
            leapfrogL: sim.leapfrogL,
            corrRho: sim.corrRho
          });
          return `${sim.method.toUpperCase()} | Acc ${(res.acceptanceRate * 100).toFixed(0)}% | AC ${res.lag1Autocorr.toFixed(2)}`;
        }
      },
      formalization: {
        label: "Hamiltonian Equations of Motion",
        formula: "H(q, p) = U(q) + \\frac{1}{2} p^T M^{-1} p, \\quad \\frac{dq}{dt} = \\frac{\\partial H}{\\partial p}, \\quad \\frac{dp}{dt} = -\\frac{\\partial H}{\\partial q}",
        note: "Phase-space volume preservation enables reversible Metropolis proposals.",
        citations: ["neal2011hmc"]
      },
      microCheck: {
        question: "Why does Symplectic HMC outperform random-walk Metropolis on curved valleys?",
        options: [
          "It replaces the target with a uniform box distribution",
          "It avoids evaluating potential energy altogether",
          "It uses energy gradients and momentum to propose distant states along contours with high acceptance",
          "It requires zero tuning of step size or trajectory length"
        ],
        correctIndex: 2,
        explanation: "HMC uses analytical potential gradients to follow Hamiltonian trajectories along constant-energy contours rather than blind isotropic steps."
      }
    },
    {
      id: "step-3",
      title: "Tuning Step Size and Trajectory Length",
      body: "Here the valley curvature is steepened and the leapfrog step size $\\epsilon$ starts at 0.18, creating visible discretization error in total Hamiltonian energy (`Mean Ham Error` in the right panel). Drag the step size handle left or lower the slider below 0.10 to watch the purple energy error bar shrink while preserving high acceptance.",
      tryPrompt: "Lower Step Size eps below 0.10 so Mean Hamiltonian Error drops below 0.015.",
      presetPatch: { view: "mcmc", method: "hmc", stepSize: 0.18, leapfrogL: 18, corrRho: 0.85 },
      visibleControls: ["view", "method", "stepSize", "leapfrogL"],
      visibleLayers: ["mcmc-metrics"],
      focusHandles: ["stepSize", "leapfrogL"],
      takeaway: "Symplectic leapfrog error scales quadratically with step size, requiring balanced tuning for accuracy and mixing.",
      whyExplanation: "Although the leapfrog integrator is symplectic and volume-preserving, its finite step size introduces $O(\\epsilon^2)$ local Hamiltonian energy error. Reducing $\\epsilon$ below 0.10 cuts discretization drift below 0.015 so proposals stay tightly on the constant-energy shell.",
      goal: {
        prompt: "Lower step size below 0.10 until mean Hamiltonian error drops below 0.015",
        check: (sim: LabD1Sim) => {
          if (sim.method !== "hmc") return false;
          const res = computeMhGibbsHmc2D({
            method: sim.method,
            steps: 100,
            stepSize: sim.stepSize,
            leapfrogL: sim.leapfrogL,
            corrRho: sim.corrRho
          });
          return sim.stepSize < 0.1 && res.meanHamiltonianError < 0.015;
        },
        progressText: (sim: LabD1Sim) => {
          const res = computeMhGibbsHmc2D({
            method: sim.method,
            steps: 100,
            stepSize: sim.stepSize,
            leapfrogL: sim.leapfrogL,
            corrRho: sim.corrRho
          });
          return `eps: ${sim.stepSize.toFixed(2)} | Ham Err: ${res.meanHamiltonianError.toFixed(4)}`;
        }
      },
      formalization: {
        label: "Symplectic Energy Conservation",
        formula: "\\Delta H = H(q(T), p(T)) - H(q(0), p(0)) = \\mathcal{O}(\\epsilon^2)",
        note: "Bounded energy error over long leapfrog trajectories.",
        citations: ["neal2011hmc", "bishop2006prml"]
      }
    },
    {
      id: "step-4",
      title: "Energy-Based Models & Contrastive Divergence",
      body: "In the left panel, the blue curve shows the bimodal target density, the purple curve shows the learned Boltzmann density $p_\\theta(x)$, and amber tick marks along the bottom show Langevin negative particles. The right panel tracks discrete KL divergence across iterations. Raise Langevin steps and learning iterations so Contrastive Divergence deepens both energy wells.",
      tryPrompt: "Increase CD Langevin Steps and Learning Iterations until final KL drops below 0.46.",
      presetPatch: { view: "ebm", cdSteps: 5, lrSteps: 2 },
      bridgePages: [
        {
          id: "bridge-4",
          kicker: "Sampling to Learning",
          title: "Using Short-Run MCMC to Train Unknown Energies",
          body: "In Steps 2 and 3, the energy landscape was fixed and known in advance. In Energy-Based Models, we flip the problem: we observe data samples and want to learn an energy function whose peaks match the data. Because the partition function gradient is intractable, Contrastive Divergence runs short Langevin MCMC chains to generate negative particles whose energy gets pushed up while data energy gets pulled down.",
          callout: "Notice how both the purple Boltzmann curve and green KL history respond as training progresses."
        }
      ],
      visibleControls: ["view", "cdSteps", "lrSteps"],
      visibleLayers: ["ebm-density", "energy-curve", "negative-particles", "kl-history"],
      focusHandles: ["cdSteps", "lrSteps"],
      takeaway: "Contrastive divergence aligns an unnormalized energy landscape with data by contrasting true samples against Langevin negative particles.",
      whyExplanation: "Maximum likelihood updates require expectations under the current model, which are intractable due to the partition function. Running longer Langevin chains and more gradient iterations moves negative particles closer to the model modes, lowering KL divergence between true and learned densities below 0.46.",
      goal: {
        prompt: "Raise CD Langevin steps and learning iterations until final KL drops below 0.46",
        check: (sim: LabD1Sim) => {
          const res = computeEbmContrastiveDivergence({ cdSteps: sim.cdSteps, lrSteps: sim.lrSteps });
          return sim.lrSteps >= 10 && res.finalKl < 0.46;
        },
        progressText: (sim: LabD1Sim) => {
          const res = computeEbmContrastiveDivergence({ cdSteps: sim.cdSteps, lrSteps: sim.lrSteps });
          return `Final KL: ${res.finalKl.toFixed(3)}`;
        }
      },
      formalization: {
        label: "Contrastive Divergence Gradient",
        formula: "\\nabla_\\theta \\log p_\\theta(x) = - \\mathbb{E}_{p_{\\text{data}}}[\\nabla_\\theta E_\\theta(x)] + \\mathbb{E}_{p_{\\text{model}}}[\\nabla_\\theta E_\\theta(x)]",
        note: "Pulls data energy down and pushes model particle energy up.",
        citations: ["lippe2025uvadlc"]
      },
      microCheck: {
        question: "What is the role of negative particles in Energy-Based Model Contrastive Divergence training?",
        options: [
          "They act as random jitter added to training labels",
          "They approximate samples from the current model distribution whose energy is raised by the gradient step",
          "They replace the training dataset after epoch one",
          "They evaluate the exact analytical partition function Z"
        ],
        correctIndex: 1,
        explanation: "Negative particles approximate expectations under the current model density so gradient ascent can raise energy on spurious modes."
      }
    }
  ],

  masteryQuiz: [
    {
      id: "quiz-1",
      title: "Importance Sampling Collapse",
      kicker: "High Dimensions",
      question: "Why does Importance Sampling suffer severe variance explosion in high dimensions (d > 10)?",
      options: [
        "Proposal distributions draw too few points overall",
        "High-dimensional volume concentrates in thin radial shells where proposal and target densities mismatch exponentially",
        "Floating-point arithmetic loses precision above 10 dimensions",
        "Importance weights are always uniformly distributed"
      ],
      correctIndex: 1,
      hint: "Think about where spherical shell volume concentrates as dimension grows.",
      explanation: "Exponential volume concentration in high dimensions causes importance weight ratios to spike on rare draws, collapsing ESS."
    },
    {
      id: "quiz-2",
      title: "Hamiltonian Dynamics",
      kicker: "Auxiliary Momentum",
      question: "How does Hamiltonian Monte Carlo utilize auxiliary momentum variables?",
      options: [
        "To inject uncorrelated white noise into deterministic updates",
        "To replace the target potential energy with a linear Taylor expansion",
        "To turn position-space sampling into conservative phase-space trajectories guided by energy gradients",
        "To eliminate the Metropolis acceptance step entirely"
      ],
      correctIndex: 2,
      hint: "Momentum turns gradient information into smooth trajectories across contours.",
      explanation: "Augmenting position with momentum turns blind random walks into Hamiltonian phase-space motion along constant-energy contours."
    },
    {
      id: "quiz-3",
      title: "Metropolis Acceptance",
      kicker: "Proposal Scale",
      question: "In Metropolis-Hastings sampling, what primarily causes proposals to be rejected?",
      options: [
        "Proposing steps that land in regions of much lower target probability density",
        "Using a step size that is excessively small",
        "Running the chain for too many iterations",
        "Computing density ratios in logarithmic space"
      ],
      correctIndex: 0,
      hint: "Acceptance depends on the ratio of target density at the proposed state versus current state.",
      explanation: "Proposals landing in steep low-density walls have small target ratios and are rejected by the Metropolis test."
    },
    {
      id: "quiz-4",
      title: "Partition Function",
      kicker: "Intractability",
      question: "What is the main computational bottleneck in maximum likelihood training of Energy-Based Models?",
      options: [
        "Evaluating the unnormalized energy E(x) at one point",
        "Differentiating E(x) with respect to network parameters",
        "Generating mini-batches from the training dataset",
        "Computing the normalizing partition function Z over all possible states"
      ],
      correctIndex: 3,
      hint: "Normalizing an arbitrary energy landscape requires integrating over the entire space.",
      explanation: "Computing the partition function Z requires integrating exp(-E(x)) across the full domain, which is intractable in high dimensions."
    },
    {
      id: "quiz-5",
      title: "Contrastive Divergence",
      kicker: "CD-k Approximation",
      question: "How does Contrastive Divergence (CD-k) approximate the intractable model expectation gradient?",
      options: [
        "By permanently fixing Z equal to 1.0",
        "By running short-run Langevin MCMC chains to sample negative particles from the current model",
        "By replacing the Boltzmann density with an isotropic Gaussian",
        "By using uniform importance weights across a fixed grid"
      ],
      correctIndex: 1,
      hint: "Short Langevin chains supply negative samples without computing Z.",
      explanation: "CD-k runs k steps of Langevin MCMC to obtain negative particles that estimate the model gradient term."
    }
  ],

  diveDeeper: [
    {
      id: "dd-1",
      title: "Bishop PRML Chapter 11: Sampling Methods",
      category: "theory",
      markdown: "Comprehensive treatment of basic sampling algorithms, importance sampling, Markov chain Monte Carlo, Metropolis-Hastings, Gibbs sampling, and simulated annealing.",
      formula: "p(z) = \\frac{1}{Z_p} \\tilde{p}(z)",
      citations: ["bishop2006prml"]
    },
    {
      id: "dd-2",
      title: "Neal (2011): MCMC Using Hamiltonian Dynamics",
      category: "theory",
      markdown: "The definitive reference on Hamiltonian Monte Carlo and leapfrog symplectic integrators for exploring complex curved probability landscapes.",
      formula: "H(q, p) = U(q) + K(p)",
      citations: ["neal2011hmc"]
    },
    {
      id: "dd-3",
      title: "UvA Deep Learning Course: Energy-Based Models & Diffusion",
      category: "architecture",
      markdown: "Modern deep learning perspective connecting energy-based models, score matching, Langevin dynamics, and continuous diffusion generative models.",
      formula: "p_\\theta(x) = \\frac{1}{Z_\\theta} e^{-E_\\theta(x)}",
      citations: ["lippe2025uvadlc"]
    }
  ],

  getHud: (sim: LabD1Sim, params: LabParams): HudMetric[] => {
    syncSimWithParams(sim, params);
    if (sim.view === "is") {
      const isRes = computeImportanceSampling({ proposalScale: sim.proposalScale, dim: sim.dim });
      return [
        { label: "View", value: "Importance Samp", tone: "blue" },
        { label: "Dim", value: `${sim.dim}`, tone: "ink" },
        { label: "Scale s", value: sim.proposalScale.toFixed(2), tone: "orange" },
        { label: "ESS Ratio", value: `${(isRes.analyticalEssRatio * 100).toFixed(1)}%`, tone: "green" }
      ];
    } else if (sim.view === "mcmc") {
      const simRes = computeMhGibbsHmc2D({
        method: sim.method,
        steps: 100,
        stepSize: sim.stepSize,
        leapfrogL: sim.leapfrogL,
        corrRho: sim.corrRho
      });
      return [
        { label: "Method", value: sim.method.toUpperCase(), tone: "purple" },
        { label: "Acceptance", value: `${(simRes.acceptanceRate * 100).toFixed(1)}%`, tone: "green" },
        { label: "Autocorr", value: simRes.lag1Autocorr.toFixed(2), tone: "blue" },
        { label: "Ham Error", value: simRes.meanHamiltonianError.toFixed(3), tone: "orange" }
      ];
    } else {
      const ebmRes = computeEbmContrastiveDivergence({ cdSteps: sim.cdSteps, lrSteps: sim.lrSteps });
      return [
        { label: "View", value: "EBM Divergence", tone: "purple" },
        { label: "CD Steps", value: `${sim.cdSteps}`, tone: "blue" },
        { label: "Iterations", value: `${sim.lrSteps}`, tone: "ink" },
        { label: "Final KL", value: ebmRes.finalKl.toFixed(3), tone: "green" }
      ];
    }
  },

  getHandles: (safe: SafeRect, state: LabRenderState<LabD1Sim>): DragHandle[] => {
    syncSimWithParams(state.sim, state.params);
    const sim = state.sim;
    const panels = computeResponsiveTwoPanels(safe, true, true);
    const leftTrack = getPanelTrack(panels.left);
    const rightTrack = getPanelTrack(panels.right);

    if (sim.view === "is") {
      return [
        {
          id: "proposalScale",
          x: trackXFromValue(leftTrack, sim.proposalScale, 0.5, 2.6),
          y: leftTrack.y,
          radius: leftTrack.radius,
          label: `Scale s: ${sim.proposalScale.toFixed(2)}`
        }
      ];
    } else if (sim.view === "mcmc") {
      return [
        {
          id: "stepSize",
          x: trackXFromValue(leftTrack, sim.stepSize, 0.01, 0.18),
          y: leftTrack.y,
          radius: leftTrack.radius,
          label: `eps: ${sim.stepSize.toFixed(2)}`
        },
        {
          id: "leapfrogL",
          x: trackXFromValue(rightTrack, sim.leapfrogL, 1, 20),
          y: rightTrack.y,
          radius: rightTrack.radius,
          label: `L: ${sim.leapfrogL}`
        }
      ];
    } else {
      return [
        {
          id: "cdSteps",
          x: trackXFromValue(leftTrack, sim.cdSteps, 5, 12),
          y: leftTrack.y,
          radius: leftTrack.radius,
          label: `CD k: ${sim.cdSteps}`
        },
        {
          id: "lrSteps",
          x: trackXFromValue(rightTrack, sim.lrSteps, 1, 25),
          y: rightTrack.y,
          radius: rightTrack.radius,
          label: `Iter: ${sim.lrSteps}`
        }
      ];
    }
  },

  onDrag: (handleId: string, pointer: PointerCtx, sim: LabD1Sim) => {
    const panels = computeResponsiveTwoPanels(pointer.safe, true, true);
    const leftTrack = getPanelTrack(panels.left);
    const rightTrack = getPanelTrack(panels.right);

    if (handleId === "proposalScale") {
      const next = Math.round(valueFromTrackX(leftTrack, pointer.x, 0.5, 2.6) * 20) / 20;
      sim.proposalScale = clamp(next, 0.5, 2.6);
      pointer.setParam?.("proposalScale", sim.proposalScale);
    } else if (handleId === "stepSize") {
      const next = Math.round(valueFromTrackX(leftTrack, pointer.x, 0.01, 0.18) * 100) / 100;
      sim.stepSize = clamp(next, 0.01, 0.18);
      pointer.setParam?.("stepSize", sim.stepSize);
    } else if (handleId === "leapfrogL") {
      const next = Math.round(valueFromTrackX(rightTrack, pointer.x, 1, 20));
      sim.leapfrogL = clamp(next, 1, 20);
      pointer.setParam?.("leapfrogL", sim.leapfrogL);
    } else if (handleId === "cdSteps") {
      const next = Math.round(valueFromTrackX(leftTrack, pointer.x, 5, 12));
      sim.cdSteps = clamp(next, 5, 12);
      pointer.setParam?.("cdSteps", sim.cdSteps);
    } else if (handleId === "lrSteps") {
      const next = Math.round(valueFromTrackX(rightTrack, pointer.x, 1, 25));
      sim.lrSteps = clamp(next, 1, 25);
      pointer.setParam?.("lrSteps", sim.lrSteps);
    }
  },

  Inspector: ({ sim, params, setParam }: LabInspectorProps<LabD1Sim>) => {
    syncSimWithParams(sim, params);
    const activeView = sim.view;
    const isRes = computeImportanceSampling({ proposalScale: sim.proposalScale, dim: sim.dim });
    const mcmcRes = computeMhGibbsHmc2D({
      method: sim.method,
      steps: 100,
      stepSize: sim.stepSize,
      leapfrogL: sim.leapfrogL,
      corrRho: sim.corrRho
    });
    const ebmRes = computeEbmContrastiveDivergence({ cdSteps: sim.cdSteps, lrSteps: sim.lrSteps });
    return React.createElement(
      "div",
      { style: { display: "flex", flexDirection: "column", gap: "8px", fontSize: "12px" } },
      React.createElement(
        "div",
        { style: { fontWeight: 600, color: PALETTE.ink } },
        activeView === "is"
          ? `Importance Sampling (d=${sim.dim})`
          : activeView === "mcmc"
            ? `Sampler: ${sim.method.toUpperCase()}`
            : `EBM Contrastive Divergence (k=${sim.cdSteps})`
      ),
      React.createElement(
        "div",
        { style: { color: PALETTE.sub } },
        activeView === "is"
          ? `Analytical ESS: ${(isRes.analyticalEssRatio * 100).toFixed(1)}% (s=${sim.proposalScale.toFixed(2)})`
          : activeView === "mcmc"
            ? `Accept: ${(mcmcRes.acceptanceRate * 100).toFixed(1)}% | Autocorr: ${mcmcRes.lag1Autocorr.toFixed(2)} | dH: ${mcmcRes.meanHamiltonianError.toFixed(3)}`
            : `Final KL: ${ebmRes.finalKl.toFixed(3)} after ${sim.lrSteps} iterations`
      ),
      React.createElement(
        "button",
        {
          onClick: () =>
            setParam(
              "view",
              activeView === "is" ? "mcmc" : activeView === "mcmc" ? "ebm" : "is"
            ),
          style: {
            padding: "6px 10px",
            borderRadius: "6px",
            border: `1px solid ${PALETTE.line}`,
            background: PALETTE.soft,
            color: PALETTE.ink,
            cursor: "pointer",
            fontWeight: 600,
            fontSize: "11px"
          }
        },
        "Cycle View (IS / MCMC / EBM)"
      )
    );
  },

  draw: (ctx: CanvasRenderingContext2D, safe: SafeRect, state: LabRenderState<LabD1Sim>) => {
    syncSimWithParams(state.sim, state.params);
    const sim = state.sim;
    const panels = computeResponsiveTwoPanels(safe, true, true);

    const isRes =
      sim.view === "is"
        ? computeImportanceSampling({ proposalScale: sim.proposalScale, dim: sim.dim })
        : null;
    const ebmRes =
      sim.view === "ebm"
        ? computeEbmContrastiveDivergence({ cdSteps: sim.cdSteps, lrSteps: sim.lrSteps })
        : null;

    const leftTitle =
      sim.view === "is"
        ? "IS ESS Collapse vs Dim"
        : sim.view === "mcmc"
          ? `2D Banana (${sim.method.toUpperCase()})`
          : "1D EBM vs Data Density";
    const leftSub =
      sim.view === "is"
        ? `d=${sim.dim} | ESS ${(isRes!.analyticalEssRatio * 100).toFixed(1)}%`
        : sim.view === "mcmc"
          ? `eps=${sim.stepSize.toFixed(2)} | rho=${sim.corrRho.toFixed(2)}`
          : `CD k=${sim.cdSteps}`;

    const rightTitle =
      sim.view === "is"
        ? "Normalized Weights"
        : sim.view === "mcmc"
          ? "Sampler Metrics"
          : "KL Divergence History";
    const rightSub =
      sim.view === "is"
        ? `ESS: ${isRes!.ess.toFixed(1)} / 120`
        : sim.view === "mcmc"
          ? `L=${sim.leapfrogL} steps`
          : `Final KL: ${ebmRes!.finalKl.toFixed(3)}`;

    const left = drawPanelFrame(
      ctx,
      panels.left.x,
      panels.left.y,
      panels.left.w,
      panels.left.h,
      leftTitle,
      leftSub,
      PALETTE.blue
    );
    const right = drawPanelFrame(
      ctx,
      panels.right.x,
      panels.right.y,
      panels.right.w,
      panels.right.h,
      rightTitle,
      rightSub,
      PALETTE.purple
    );

    const leftTrack = getPanelTrack(panels.left);
    const rightTrack = getPanelTrack(panels.right);

    if (sim.view === "is") {
      renderImportanceSamplingView(ctx, left, right, sim, leftTrack);
      drawSliderRail(ctx, leftTrack, PALETTE.blue, "0.5", "2.6");
    } else if (sim.view === "mcmc") {
      renderMcmcHmcView(ctx, left, right, sim, leftTrack, rightTrack);
      drawSliderRail(ctx, leftTrack, PALETTE.blue, "0.01", "0.18");
      drawSliderRail(ctx, rightTrack, PALETTE.purple, "1", "20");
    } else {
      renderEbmView(ctx, left, right, sim, leftTrack, rightTrack);
      drawSliderRail(ctx, leftTrack, PALETTE.blue, "5", "12");
      drawSliderRail(ctx, rightTrack, PALETTE.purple, "1", "25");
    }

    const handles = labD1McmcHmcEbm.getHandles ? labD1McmcHmcEbm.getHandles(safe, state) : [];
    for (const h of handles) {
      const targetBounds =
        h.id === "leapfrogL" || h.id === "lrSteps" ? right : left;
      const accent =
        h.id === "leapfrogL" || h.id === "lrSteps" ? PALETTE.purple : PALETTE.blue;
      drawDragHandle(ctx, h, {
        hovered: state.hoveredHandle === h.id || isHandleFocused(state, h.id),
        active: state.activeHandle === h.id,
        accent,
        bounds: targetBounds
      });
    }
  }
};

function renderImportanceSamplingView(
  ctx: CanvasRenderingContext2D,
  left: SafeRect,
  right: SafeRect,
  sim: LabD1Sim,
  leftTrack: TrackGeom
) {
  ctx.save();
  const isRes = computeImportanceSampling({ proposalScale: sim.proposalScale, dim: sim.dim });
  const isCompactL = left.h < 95;
  const padL = isCompactL ? 22 : 34;
  const padR = isCompactL ? 8 : 14;
  const topPad = 4;
  const railReserve = isCompactL
    ? Math.max(12, left.y + left.h - (leftTrack.y - leftTrack.radius - 4))
    : Math.max(38, left.y + left.h - (leftTrack.y - leftTrack.radius - 28));
  const xLabelH = isCompactL ? 2 : 16;

  const plotX = left.x + padL;
  const plotY = left.y + topPad;
  const plotW = Math.max(40, left.w - padL - padR);
  const plotH = Math.max(28, left.h - topPad - railReserve - xLabelH);

  ctx.fillStyle = "#ffffff";
  ctx.fillRect(plotX, plotY, plotW, plotH);
  ctx.strokeStyle = PALETTE.line;
  ctx.lineWidth = 1;
  ctx.strokeRect(plotX, plotY, plotW, plotH);

  // Y-axis ticks
  ctx.fillStyle = PALETTE.mute;
  ctx.font = "500 9px ui-monospace, SFMono-Regular, Menlo, monospace";
  ctx.textAlign = "right";
  ctx.textBaseline = "middle";
  ctx.fillText("1.0", plotX - 4, plotY + 5);
  if (plotH >= 48) {
    ctx.fillText("0.5", plotX - 4, plotY + plotH * 0.5);
  }
  ctx.fillText("0", plotX - 4, plotY + plotH - 4);

  if (!isCompactL) {
    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    ctx.fillText("d=1", plotX, plotY + plotH + 3);
    ctx.fillText("10", plotX + (9 / 19) * plotW, plotY + plotH + 3);
    ctx.fillText("20", plotX + plotW, plotY + plotH + 3);
  }

  ctx.save();
  ctx.beginPath();
  ctx.rect(plotX, plotY, plotW, plotH);
  ctx.clip();

  ctx.strokeStyle = PALETTE.soft;
  ctx.lineWidth = 1;
  for (let d = 1; d <= 20; d += 4) {
    const x = plotX + ((d - 1) / 19) * plotW;
    ctx.beginPath();
    ctx.moveTo(x, plotY);
    ctx.lineTo(x, plotY + plotH);
    ctx.stroke();
  }
  ctx.beginPath();
  ctx.moveTo(plotX, plotY + plotH * 0.5);
  ctx.lineTo(plotX + plotW, plotY + plotH * 0.5);
  ctx.stroke();

  ctx.strokeStyle = PALETTE.blue;
  ctx.lineWidth = 2.4;
  ctx.beginPath();
  for (let d = 1; d <= 20; d++) {
    const res = computeImportanceSampling({ proposalScale: sim.proposalScale, dim: d });
    const x = plotX + ((d - 1) / 19) * plotW;
    const y = plotY + plotH * (1 - clamp(res.analyticalEssRatio, 0, 1));
    if (d === 1) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  }
  ctx.stroke();

  const curX = plotX + ((sim.dim - 1) / 19) * plotW;
  const curY = plotY + plotH * (1 - clamp(isRes.analyticalEssRatio, 0, 1));
  ctx.fillStyle = PALETTE.green;
  ctx.beginPath();
  ctx.arc(curX, curY, isCompactL ? 4.5 : 6, 0, Math.PI * 2);
  ctx.fill();
  ctx.strokeStyle = PALETTE.white;
  ctx.lineWidth = 1.5;
  ctx.stroke();
  ctx.restore();

  // Right panel: Normalized Weights Degeneracy
  const isCompactR = right.h < 90;
  const rPadX = isCompactR ? 8 : 16;
  const footerH = isCompactR ? 2 : 16;
  const barX = right.x + rPadX;
  const barY = right.y + 4;
  const barW = Math.max(40, right.w - rPadX * 2);
  const barH = Math.max(28, right.h - 4 - footerH);

  ctx.fillStyle = "#ffffff";
  ctx.fillRect(barX, barY, barW, barH);
  ctx.strokeStyle = PALETTE.line;
  ctx.lineWidth = 1;
  ctx.strokeRect(barX, barY, barW, barH);

  const weights = isRes.normalizedWeights.slice(0, 24);
  const nW = weights.length;
  const colW = barW / nW;
  const maxW = Math.max(...weights, 0.05);

  ctx.save();
  ctx.beginPath();
  ctx.rect(barX, barY, barW, barH);
  ctx.clip();

  for (let i = 0; i < nW; i++) {
    const wVal = weights[i];
    const hRatio = clamp(wVal / maxW, 0, 1);
    const h = Math.max(1, hRatio * Math.max(4, barH - 4));
    const x = barX + i * colW + 1.5;
    const y = barY + barH - h;

    ctx.fillStyle = i === 0 ? PALETTE.amber : PALETTE.blue;
    ctx.fillRect(x, y, Math.max(2, colW - 3), h);
  }
  ctx.restore();

  if (!isCompactR) {
    ctx.fillStyle = PALETTE.sub;
    ctx.font = "500 10.5px ui-monospace, SFMono-Regular, Menlo, monospace";
    ctx.textAlign = "left";
    ctx.textBaseline = "top";
    ctx.fillText(
      `ESS: ${isRes.ess.toFixed(1)} / 120 (${(isRes.analyticalEssRatio * 100).toFixed(1)}%)`,
      barX,
      barY + barH + 4
    );
  }

  ctx.restore();
}

function renderMcmcHmcView(
  ctx: CanvasRenderingContext2D,
  left: SafeRect,
  right: SafeRect,
  sim: LabD1Sim,
  leftTrack: TrackGeom,
  rightTrack: TrackGeom
) {
  ctx.save();
  const simRes = computeMhGibbsHmc2D({
    method: sim.method,
    steps: 150,
    stepSize: sim.stepSize,
    leapfrogL: sim.leapfrogL,
    corrRho: sim.corrRho
  });

  const isCompactL = left.h < 95;
  const padX = isCompactL ? 8 : 14;
  const railReserveL = Math.max(12, left.y + left.h - (leftTrack.y - leftTrack.radius - 4));
  const gridX = left.x + padX;
  const gridY = left.y + 4;
  const gridW = Math.max(40, left.w - padX * 2);
  const gridH = Math.max(28, left.h - 4 - railReserveL);

  ctx.fillStyle = "#f8fafc";
  ctx.fillRect(gridX, gridY, gridW, gridH);
  ctx.strokeStyle = PALETTE.line;
  ctx.lineWidth = 1;
  ctx.strokeRect(gridX, gridY, gridW, gridH);

  ctx.save();
  ctx.beginPath();
  ctx.rect(gridX, gridY, gridW, gridH);
  ctx.clip();

  const cellW = gridW / 24;
  const cellH = gridH / 24;
  simRes.densityGrid.forEach((cell) => {
    const cx = gridX + ((cell.x + 3.5) / 7.0) * gridW;
    const cy = gridY + gridH - ((cell.y + 2.5) / 7.0) * gridH;
    const alpha = clamp(cell.density * 0.8, 0.04, 0.85);
    ctx.fillStyle = `rgba(42, 120, 214, ${alpha})`;
    ctx.fillRect(cx - cellW * 0.5, cy - cellH * 0.5, cellW + 0.6, cellH + 0.6);
  });

  if (simRes.path.length > 1) {
    ctx.strokeStyle = PALETTE.amber;
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    simRes.path.forEach((pt, idx: number) => {
      const px = gridX + ((pt[0] + 3.5) / 7.0) * gridW;
      const py = gridY + gridH - ((pt[1] + 2.5) / 7.0) * gridH;
      if (idx === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    });
    ctx.stroke();
  }

  if (sim.method === "hmc" && simRes.lastLeapfrogArc.length > 1) {
    ctx.strokeStyle = PALETTE.green;
    ctx.lineWidth = 2.4;
    ctx.beginPath();
    simRes.lastLeapfrogArc.forEach((pt, idx: number) => {
      const px = gridX + ((pt[0] + 3.5) / 7.0) * gridW;
      const py = gridY + gridH - ((pt[1] + 2.5) / 7.0) * gridH;
      if (idx === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    });
    ctx.stroke();
  }
  ctx.restore();

  // Right panel: Sampler Performance Metrics
  const isCompactR = right.h < 95;
  const mPadX = isCompactR ? 8 : 14;
  const railReserveR = Math.max(12, right.y + right.h - (rightTrack.y - rightTrack.radius - 4));
  const mX = right.x + mPadX;
  const mY = right.y + 4;
  const mW = Math.max(40, right.w - mPadX * 2);
  const mH = Math.max(28, right.h - 4 - railReserveR);

  ctx.fillStyle = "#ffffff";
  ctx.fillRect(mX, mY, mW, mH);
  ctx.strokeStyle = PALETTE.line;
  ctx.lineWidth = 1;
  ctx.strokeRect(mX, mY, mW, mH);

  const metrics = [
    {
      label: "Acceptance",
      short: "Acc",
      val: simRes.acceptanceRate,
      col: PALETTE.green,
      fmt: `${(simRes.acceptanceRate * 100).toFixed(1)}%`
    },
    {
      label: "Lag-1 Autocorr",
      short: "Autocorr",
      val: clamp(simRes.lag1Autocorr, 0, 1),
      col: PALETTE.blue,
      fmt: simRes.lag1Autocorr.toFixed(2)
    },
    {
      label: "Mean Ham Error",
      short: "Ham Err",
      val: clamp(simRes.meanHamiltonianError * 5, 0, 1),
      col: PALETTE.purple,
      fmt: simRes.meanHamiltonianError.toFixed(3)
    }
  ];

  ctx.save();
  ctx.beginPath();
  ctx.rect(mX, mY, mW, mH);
  ctx.clip();

  if (mH >= 105) {
    const slotH = mH / 3;
    metrics.forEach((m, i) => {
      const sy = mY + i * slotH + Math.max(8, slotH * 0.22);
      ctx.fillStyle = PALETTE.ink;
      ctx.font = "600 11px Inter, sans-serif";
      ctx.textAlign = "left";
      ctx.textBaseline = "top";
      ctx.fillText(`${m.label}: ${m.fmt}`, mX + 12, sy);

      const barW_ = Math.max(20, mW - 24);
      const fillW = barW_ * clamp(m.val, 0, 1);
      const barTop = sy + 16;
      const barHeight = Math.min(14, Math.max(8, slotH - 28));
      ctx.fillStyle = PALETTE.soft;
      ctx.fillRect(mX + 12, barTop, barW_, barHeight);
      ctx.fillStyle = m.col;
      ctx.fillRect(mX + 12, barTop, fillW, barHeight);
    });
  } else {
    // Compact 3-column layout so metrics never overlap on short mobile viewports
    const colW = mW / 3;
    metrics.forEach((m, i) => {
      const cx = mX + i * colW + 6;
      const cw = Math.max(16, colW - 12);
      ctx.fillStyle = PALETTE.sub;
      ctx.font = "600 9.5px Inter, sans-serif";
      ctx.textAlign = "left";
      ctx.textBaseline = "top";
      ctx.fillText(`${m.short}: ${m.fmt}`, cx, mY + 4);

      const barTop = mY + 18;
      const barHeight = Math.min(8, Math.max(4, mH - 22));
      ctx.fillStyle = PALETTE.soft;
      ctx.fillRect(cx, barTop, cw, barHeight);
      ctx.fillStyle = m.col;
      ctx.fillRect(cx, barTop, cw * clamp(m.val, 0, 1), barHeight);
    });
  }
  ctx.restore();
  ctx.restore();
}

function renderEbmView(
  ctx: CanvasRenderingContext2D,
  left: SafeRect,
  right: SafeRect,
  sim: LabD1Sim,
  leftTrack: TrackGeom,
  rightTrack: TrackGeom
) {
  ctx.save();
  const ebmRes = computeEbmContrastiveDivergence({
    cdSteps: sim.cdSteps,
    lrSteps: sim.lrSteps
  });

  const isCompactL = left.h < 95;
  const padX = isCompactL ? 8 : 14;
  const railReserveL = Math.max(12, left.y + left.h - (leftTrack.y - leftTrack.radius - 4));
  const plotX = left.x + padX;
  const plotY = left.y + 4;
  const plotW = Math.max(40, left.w - padX * 2);
  const plotH = Math.max(28, left.h - 4 - railReserveL);

  ctx.fillStyle = "#ffffff";
  ctx.fillRect(plotX, plotY, plotW, plotH);
  ctx.strokeStyle = PALETTE.line;
  ctx.lineWidth = 1;
  ctx.strokeRect(plotX, plotY, plotW, plotH);

  const nGrid = ebmRes.trueDensity.length;
  const gridDx = 7.0 / Math.max(1, nGrid - 1);
  const boltzmannPdf = ebmRes.boltzmannDensity.map((m) => m / gridDx);
  const maxDens = Math.max(...ebmRes.trueDensity, ...boltzmannPdf, 0.5);
  const dx = plotW / Math.max(1, nGrid - 1);

  ctx.save();
  ctx.beginPath();
  ctx.rect(plotX, plotY, plotW, plotH);
  ctx.clip();

  ctx.strokeStyle = PALETTE.blue;
  ctx.lineWidth = 2.4;
  ctx.beginPath();
  ebmRes.trueDensity.forEach((val, i) => {
    const px = plotX + i * dx;
    const py = plotY + plotH - (val / maxDens) * (plotH - 8);
    if (i === 0) ctx.moveTo(px, py);
    else ctx.lineTo(px, py);
  });
  ctx.stroke();

  ctx.strokeStyle = PALETTE.purple;
  ctx.lineWidth = 2.0;
  ctx.beginPath();
  boltzmannPdf.forEach((val, i) => {
    const px = plotX + i * dx;
    const py = plotY + plotH - (val / maxDens) * (plotH - 8);
    if (i === 0) ctx.moveTo(px, py);
    else ctx.lineTo(px, py);
  });
  ctx.stroke();

  ctx.fillStyle = PALETTE.amber;
  const tickH = Math.min(10, Math.max(5, plotH * 0.16));
  ebmRes.negativeParticles.forEach((p) => {
    const px = plotX + ((p + 3.5) / 7.0) * plotW;
    ctx.fillRect(px - 1.5, plotY + plotH - tickH - 1, 3, tickH);
  });

  if (plotH >= 48) {
    ctx.font = "600 9.5px ui-monospace, SFMono-Regular, Menlo, monospace";
    ctx.textBaseline = "top";
    ctx.textAlign = "left";
    ctx.fillStyle = PALETTE.blue;
    ctx.fillText("Data", plotX + 6, plotY + 4);
    ctx.fillStyle = PALETTE.purple;
    ctx.fillText("Model", plotX + 40, plotY + 4);
    ctx.fillStyle = PALETTE.amber;
    ctx.fillText("Neg", plotX + 82, plotY + 4);
  }
  ctx.restore();

  // Right panel: KL Divergence Reduction
  const isCompactR = right.h < 95;
  const rPadL = isCompactR ? 24 : 34;
  const rPadR = isCompactR ? 8 : 14;
  const railReserveR = Math.max(12, right.y + right.h - (rightTrack.y - rightTrack.radius - 4));
  const klX = right.x + rPadL;
  const klY = right.y + 4;
  const klW = Math.max(40, right.w - rPadL - rPadR);
  const klH = Math.max(28, right.h - 4 - railReserveR);

  ctx.fillStyle = "#ffffff";
  ctx.fillRect(klX, klY, klW, klH);
  ctx.strokeStyle = PALETTE.line;
  ctx.lineWidth = 1;
  ctx.strokeRect(klX, klY, klW, klH);

  const klHist = ebmRes.klHistory;
  const maxKl = Math.max(...klHist, 0.65);
  const minKl = Math.min(...klHist, 0);
  const spanKl = Math.max(0.15, maxKl - minKl);
  const yLo = Math.max(0, minKl - spanKl * 0.12);
  const yHi = maxKl + spanKl * 0.12;

  ctx.fillStyle = PALETTE.mute;
  ctx.font = "500 9px ui-monospace, SFMono-Regular, Menlo, monospace";
  ctx.textAlign = "right";
  ctx.textBaseline = "middle";
  ctx.fillText(yHi.toFixed(2), klX - 4, klY + 5);
  ctx.fillText(yLo.toFixed(2), klX - 4, klY + klH - 4);

  ctx.save();
  ctx.beginPath();
  ctx.rect(klX, klY, klW, klH);
  ctx.clip();

  const kDx = klW / Math.max(1, klHist.length - 1);
  ctx.strokeStyle = PALETTE.green;
  ctx.lineWidth = 2.4;
  ctx.beginPath();
  klHist.forEach((kl, i) => {
    const px = klHist.length === 1 ? klX + klW * 0.5 : klX + i * kDx;
    const py = klY + klH - ((kl - yLo) / Math.max(1e-6, yHi - yLo)) * (klH - 8) - 4;
    if (i === 0) ctx.moveTo(px, py);
    else ctx.lineTo(px, py);
  });
  ctx.stroke();

  const lastKl = klHist[klHist.length - 1];
  const lastPx = klHist.length === 1 ? klX + klW * 0.5 : klX + (klHist.length - 1) * kDx;
  const lastPy = klY + klH - ((lastKl - yLo) / Math.max(1e-6, yHi - yLo)) * (klH - 8) - 4;
  ctx.fillStyle = PALETTE.green;
  ctx.beginPath();
  ctx.arc(lastPx, lastPy, 4.5, 0, Math.PI * 2);
  ctx.fill();
  ctx.restore();

  ctx.restore();
}
