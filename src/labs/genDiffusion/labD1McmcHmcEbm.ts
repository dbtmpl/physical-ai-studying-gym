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
      id: "intro-0-overview",
      kicker: "Big Picture",
      title: "Overview: MCMC, HMC & EBM",
      body: "Modern generative models and Bayesian physics solvers constantly need to draw samples from complex probability landscapes in hundreds or thousands of dimensions. In this lab, you will explore why naive global sampling fails in high dimensions, how local random walkers and physics-inspired momentum glide through curved valleys, and how neural networks learn unknown energy landscapes from raw data. We care because these exact sampling loops sit underneath Bayesian inference, molecular dynamics, and score-based diffusion.",
      callout: "Explore high-dimensional importance sampling collapse, MCMC chain dynamics on curved valleys, and contrastive divergence learning for energy-based models.",
      camera: { scale: 1.03 }
    },
    {
      id: "intro-1",
      kicker: "High Dimensions",
      title: "Why Darts Miss High-Dimensional Shells",
      body: "Start with the simplest idea: throw $N$ darts from an easy Gaussian proposal $q(x)$ of width $s$, then reweight each dart by $w_i \\propto p(x_i)/q(x_i)$ to match a target density $p(x)$. This method is called **Importance Sampling**. To measure how many equal-weight draws those $N$ darts are actually worth, we compute **Effective Sample Size**, $\\mathrm{ESS} = 1 / \\sum_{i=1}^N w_i^2$. Gut-check the extremes: if all $N$ weights tie at $1/N$, $\\mathrm{ESS} = N$; if one dart grabs weight `1`, $\\mathrm{ESS} = 1$.\n\nWhy does this break as dimension $d$ grows? Volume scales as $r^d$, pulling Gaussian mass away from the origin into a paper-thin shell near radius $\\sqrt{d}$. If proposal width $s$ mismatches target width `1.0`, the two thin shells barely overlap and one lucky dart swallows almost all weight, an estimator variance artifact rather than a flaw in $p(x)$. Look at both panels right now: on the left, the blue curve shows $\\mathrm{ESS}/N$ plunging with $d$ (green dot at $d = 10, s = 1.40$ sits at `25.4%`); on the right, 24 normalized weight bars (sample 0 amber, others blue) spike unevenly. Next, we swap global darts for a local walker.",
      callout: "Because shell volume grows as $r^d$, modest width mismatches collapse effective sample size exponentially; see [Lab M.1](#lab=bayes-decision-kl-divergence) for KL divergence intuition.",
      presetPatch: { view: "is", proposalScale: 1.4, dim: 10 }
    },
    {
      id: "intro-2",
      kicker: "Markov Chains",
      title: "From Importance Weights to Chains",
      body: "Slide 1 showed why blind global darts miss thin high-dimensional shells. Instead of restarting from scratch every draw, what if we drop a local walker inside the high-density region and let it take small steps? A sequence of steps where each move depends only on the current position is called a **Markov chain**.\n\nThe simplest version, **Random-Walk Metropolis** (`MH`), proposes a random Gaussian hop from $x$ to $x'$ and accepts it with probability $\\alpha = \\min(1, p(x')/p(x))$. Notice how intuitive that rule is: uphill moves ($p(x') > p(x)$) always succeed, while downhill moves succeed occasionally so long-run visits match $p(x)$.\n\nNow watch what breaks when $p(x)$ forms a narrow curved canyon. On the left, blue contours shade a curved 2D banana valley while the amber trail traces the walker's cramped path. On the right, bars report **Acceptance** (green, fraction of accepted hops), **lag-1 autocorrelation** (blue, how strongly consecutive draws repeat, from `0` independent to `1` frozen), and **Mean Ham Error** (purple, zero for MH). Blind hops ignore the canyon's curve: big jumps hit walls and get rejected, while tiny hops crawl with lag-1 autocorrelation near `0.92`. Next, we borrow classical physics to glide along the bend.",
      callout: "Rejections happen when blind isotropic hops jump off the curved ridge into steep low-density walls.",
      presetPatch: { view: "mcmc", method: "mh", stepSize: 0.08, leapfrogL: 10, corrRho: 0.65 }
    },
    {
      id: "intro-3",
      kicker: "Symplectic HMC",
      title: "Hamiltonian Dynamics & Leapfrog",
      body: "Slide 2 showed that blind random walks waste moves bouncing off curved canyon walls. Picture a frictionless bobsled gliding effortlessly along a banked ice track instead of staggering sideways. We can bring that exact physics to sampling.\n\nTreat negative log-density as a height landscape, or **potential energy** $U(x) = -\\ln p(x)$, so high-probability valleys sit low. Give the walker a random Gaussian **momentum** $v$, creating total **Hamiltonian** energy $H = U(x) + \\frac{1}{2}\\|v\\|^2$. Now the slope gradient $\\nabla U(x)$ steers the bobsled smoothly around the canyon bend instead of slamming into the walls. This physics-guided sampler is **Hamiltonian Monte Carlo (HMC)**.\n\nComputers cannot simulate continuous motion exactly, so HMC advances $L$ discrete steps of size $\\epsilon$ using a **symplectic leapfrog integrator**. Alternating momentum half-steps with position full-steps keeps the trajectory reversible and holds numerical energy drift tiny (an integration artifact of finite $\\epsilon$, not a breakdown of exact physics). On screen, the bright green leapfrog arc sweeps across the blue banana valley, pushing acceptance to `99%` with tiny purple energy error. So far we assumed a known formula for $U(x)$; next, we learn unknown densities from raw data.",
      callout: "Compare with [Lab 0.5](#lab=lagrangian-symplectic-equivariance) to see why symplectic integrators preserve geometric invariants.",
      manimVideo: {
        src: "manim/labD1_hmc_canyon_3d.mp4",
        caption: "Random-Walk Metropolis bounces off steep curved canyon walls, whereas momentum-driven Hamiltonian Monte Carlo glides smoothly around the bend along constant-energy contours."
      },
      presetPatch: { view: "mcmc", method: "hmc", stepSize: 0.08, leapfrogL: 10, corrRho: 0.65 }
    },
    {
      id: "intro-4",
      kicker: "Energy-Based Models",
      title: "Unnormalized Boltzmann Densities",
      body: "Slides 2 and 3 assumed someone handed us a neat formula for $U(x)$. In real machine learning, we only have raw examples like images or robot poses, with no closed-form density.\n\nLet's flip the problem around. Train a neural network with weights $\\theta$ to output a single scalar energy $E_\\theta(x)$ that carves deep valleys where real data lives and tall hills everywhere else. Turning energy into probability via $p_\\theta(x) = \\exp(-E_\\theta(x)) / Z_\\theta$ gives a **Boltzmann density**, and the whole setup is an **Energy-Based Model (EBM)**. Quick gut check: lower energy $E_\\theta(x)$ means exponentially higher probability, while tall hills push probability toward zero.\n\nHere $Z_\\theta = \\int \\exp(-E_\\theta(x))\\,dx$ is the **partition function**, the normalizing constant making total probability equal `1`. Any unconstrained network can express $E_\\theta(x)$, yet integrating $Z_\\theta$ over high-dimensional space is intractable and blocks direct maximum likelihood. On the left, blue `Data` shows a true two-peaked density while purple `Model` shows the learned curve. On the right, the green trace tracks **KL divergence** in **nats** (natural-log surprise units, where one nat equals about `1.44` bits). Next, we see how short MCMC runs train an EBM without ever computing $Z_\\theta$.",
      callout: "Low energy means high probability; raising energy carves out forbidden gaps between real data peaks.",
      presetPatch: { view: "ebm", cdSteps: 8, lrSteps: 12 }
    },
    {
      id: "intro-5",
      kicker: "Contrastive Divergence",
      title: "Langevin Particles & CD Training",
      body: "Slide 4 left us stuck on an intractable partition function $Z_\\theta$. Here is the mathematical rescue: differentiating $\\log p_\\theta(x)$ turns $\\nabla_\\theta \\log Z_\\theta$ into an average over samples drawn from the current model.\n\nInstead of running a slow MCMC chain to full equilibrium, **Contrastive Divergence** (`CD-k`) runs a short $k$-step **Langevin MCMC** chain. Particles slide downhill along the energy gradient while receiving tiny Gaussian kicks, producing **negative particles** that reveal where the model wrongly places extra probability.\n\nEach training step works like a two-handed sculptor. One hand pushes $E_\\theta(x)$ downward on real blue `Data` points, while the other lifts $E_\\theta(x)$ upward on the amber `Neg` ticks along the bottom axis, erasing false valleys without ever integrating $Z_\\theta$. With `11` Langevin steps and `18` iterations on screen, both purple model humps match the blue data peaks and green KL divergence falls to `0.445` nats. This gradient-plus-noise loop also powers score-based diffusion in [Lab D.3](#lab=score-sdes-probability-flow-cfg-dit). Next, you take the controls starting with high-dimensional shells.",
      callout: "Short-run Langevin dynamics supplies negative particles so training sculpts energy valleys without integrating Z.",
      presetPatch: { view: "ebm", cdSteps: 11, lrSteps: 18 }
    }
  ],

  steps: [
    {
      id: "step-1",
      title: "Importance Sampling Collapse",
      body: "Slide 1 showed how high-dimensional volume packs Gaussian probability onto a thin radial shell. On screen, we estimate expectations under a unit Gaussian target $p(x)$ (`width = 1.0`) using `120` draws from a Gaussian proposal $q(x)$ of width $s$.\n\nAt the baseline (`d = 12`, `s = 1.60`), the blue analytical $\\mathrm{ESS}/N$ curve on the left sits collapsed at `6.2%`. On the right, a few tall spikes dominate the 24 normalized weight bars, an estimator variance artifact rather than a defect in smooth $p(x)$.\n\nA colleague inspects those spikes and claims that a wider proposal ($s > 1$) is always safer because it covers the tails of $p(x)$ generously. They argue that widening $s$ further should cure weight collapse in $d = 12$. Test that claim on the live curve and bring the importance sampler into a healthy regime where analytical $\\mathrm{ESS}/N$ exceeds `50%`.",
      tryPrompt: "Falsify the 'wider is always safer' claim and bring the importance sampler into a healthy regime with analytical ESS ratio above 50%.",
      presetPatch: { view: "is", proposalScale: 1.6, dim: 12 },
      bridgePages: [
        {
          id: "bridge-1",
          kicker: "Curse of Dimensionality",
          title: "Thin Shells in High-Dimensional Space",
          body: "In one or two dimensions, a slightly wider bell curve still covers the target peak comfortably, so most importance weights stay moderate and well-behaved. Move up to 12 or 20 dimensions and geometry flips dramatically.\n\nBecause spherical volume grows as $r^d$, almost all Gaussian probability mass evacuates the origin and packs into a razor-thin shell near radius $\\sqrt{d}$. Whenever proposal width $s$ mismatches target width `1.0`, the two thin shells barely intersect.\n\nAlmost every dart lands in empty space with near-zero weight, while one lucky dart grazing the target shell grabs nearly all total weight. That weight degeneracy is purely an estimator variance collapse. Next, you will test it interactively before moving on to Markov chains.",
          callout: "Aligning the proposal typical shell with the target shell restores balanced heights across all 24 normalized weight bars."
        }
      ],
      visibleControls: ["view", "proposalScale", "dim"],
      visibleLayers: ["is-curve", "weights-bar"],
      focusHandles: ["proposalScale"],
      takeaway: "Effective sample size collapses exponentially with dimension whenever proposal width mismatches the target shell.",
      whyExplanation: "You just refuted the 'wider is always safer' intuition in high dimensions. Because isotropic Gaussian mass concentrates onto a thin shell at radius $\\sqrt{d}$, widening $s$ pushes the proposal shell outward to $s\\sqrt{d}$. That multiplies log-weight variance linearly in $d$ and drives $\\mathrm{ESS}/N = (s^4/(2s^2 - 1))^{-d/2}$ exponentially toward zero.\n\nAligning $s$ near unit width `1.0` (or reducing $d$) restores shell overlap above `50%`. Notice the asymmetric tradeoff too: shrinking $s$ below $1/\\sqrt{2} \\approx 0.71$ blows up second-moment weight variance to infinity even faster because target tails go uncovered.",
      goal: {
        prompt: "Restore the importance sampler from weight collapse to an analytical ESS ratio above 50%.",
        hint: "In $d = 12$ dimensions, the unit target shell sits at radius $\\sqrt{12}$ while the proposal shell sits at $s\\sqrt{12}$; what happens to their overlap when $s$ moves toward versus away from `1.0`, or when $d$ changes?",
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
        question: "For a unit Gaussian target and isotropic proposal of width $s > 1/\\sqrt{2}$, analytical efficiency obeys $\\mathrm{ESS}/N = (s^4/(2s^2 - 1))^{-d/2}$. If a fixed width mismatch gives $\\mathrm{ESS}/N = 0.25$ at $d = 10$, what happens when dimensionality doubles to $d = 20$?",
        options: [
          "It drops in half to `0.125`, because efficiency decays inversely with $d$.",
          "It squares downward to `0.0625`, because doubling $d$ doubles the negative exponent $-d/2$.",
          "It stays at `0.25`, because the width ratio $s$ per coordinate did not change.",
          "It drops to zero immediately only if $s < 1$, while staying near `0.25` for $s > 1$."
        ],
        correctIndex: 1,
        hint: "Substitute $2d$ into $r^{-d/2}$: how does $(r^{-d/2})^2$ compare to $r^{-d/2}$ when $r^{-d/2} = 0.25$?",
        explanation: "Because each dimension multiplies the density-ratio second moment by the same factor $r = s^4/(2s^2-1) > 1$, doubling $d$ from `10` to `20` squares the efficiency ratio: $(0.25)^2 = 0.0625$, illustrating exponential high-dimensional collapse."
      }
    },
    {
      id: "step-2",
      title: "MCMC & Symplectic HMC on Curved Valleys",
      body: "Step 1 showed that unguided global darts miss thin high-dimensional shells. Local Markov chains stay inside high-density territory, yet curved geometry still challenges naive proposals.\n\nOn the left, blue contours shade a steep 2D banana valley ($\\rho = 0.78$) while the amber trail traces **Random-Walk Metropolis** (`MH`). On the right bar chart, `Acceptance` sits high at `89%`, yet `Lag-1 Autocorr` stays pinned near `0.94`.\n\nSeeing `89%` acceptance, an engineer concludes that the chain is already exploring efficiently. They add that if any correlation remains, switching to axis-aligned Gibbs updates should fix it without needing gradients. Test both parts of that claim on the curved valley and find a sampler configuration achieving both `Acceptance > 90%` and `Lag-1 Autocorr < 0.75`.",
      tryPrompt: "Test whether high Metropolis acceptance or axis-aligned updates give fast mixing on the curved valley, and reach Acceptance above 90% with Lag-1 Autocorr below 0.75.",
      presetPatch: { view: "mcmc", method: "mh", stepSize: 0.14, leapfrogL: 10, corrRho: 0.78 },
      bridgePages: [
        {
          id: "bridge-2",
          kicker: "Weights to Chains",
          title: "Replacing Global Darts with Gradient-Guided Dynamics",
          body: "In Step 1, independent global darts missed thin high-dimensional shells. That failure motivates **Markov Chain Monte Carlo (MCMC)** walkers that explore sequentially from valid states.\n\nEven so, isotropic Random-Walk Metropolis still struggles on curved banana valleys. Large blind jumps hit steep low-density walls and get rejected, while tiny jumps creep slowly along the ridge with high lag-1 autocorrelation.\n\n**Hamiltonian Monte Carlo (HMC)** cures this geometric bottleneck by pairing position with auxiliary momentum $v$ (written $p$ alongside position $q$ in physics textbooks, as on the formula card). Following the potential gradient $\\nabla U(x)$ turns blind stumbling into long, curved arcs that conserve total energy and deliver distant, nearly independent samples.",
          callout: "Compare the cramped amber random-walk trail in Metropolis against the sweeping green leapfrog arc in HMC."
        }
      ],
      visibleControls: ["view", "method", "stepSize", "leapfrogL"],
      visibleLayers: ["density-grid", "mcmc-path", "leapfrog-arc"],
      focusHandles: ["stepSize", "leapfrogL"],
      takeaway: "HMC exploits energy gradients and momentum to traverse curved valleys with high acceptance and low autocorrelation.",
      whyExplanation: "You just disproved the 'high acceptance equals fast mixing' fallacy on curved geometry. Small random-walk hops earn `89%` acceptance precisely because they barely move (`Lag-1 Autocorr = 0.94`), while axis-aligned Gibbs updates stall inside narrow diagonal corridors.\n\nSwitching to HMC uses $\\nabla U(x)$ at every leapfrog sub-step to bend auxiliary momentum around the canyon, pushing `Acceptance` above `90%` and cutting `Lag-1 Autocorr` below `0.75`. The honest tradeoff is paying $L$ gradient evaluations per accepted sample and requiring differentiable densities.",
      goal: {
        prompt: "Achieve fast curved-valley mixing with Acceptance above 90% and Lag-1 Autocorr below 0.75.",
        hint: "Why do blind isotropic hops and axis-aligned coordinate updates stay trapped along a curved ridge, and which sampler uses the potential gradient $\\nabla U(x)$ to curve proposals along the valley?",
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
        question: "A practitioner runs Random-Walk Metropolis on a strongly correlated curved posterior and sees `94%` acceptance, concluding the chain is mixing rapidly. What is the flaw in their conclusion?",
        options: [
          "High acceptance in MH guarantees zero lag-1 autocorrelation, so their conclusion is actually correct.",
          "MH acceptance above `50%` violates detailed balance and biases the stationary distribution.",
          "Tiny random-walk proposals are accepted almost every time precisely because $x' \\approx x$, leaving consecutive samples nearly identical with lag-1 autocorrelation near `1`.",
          "Acceptance rate only depends on the dimension $d$ and never depends on proposal step size."
        ],
        correctIndex: 2,
        hint: "If proposal step size approaches zero so $x' \\approx x$, what happen simultaneously to $\\min(1, p(x')/p(x))$ and to the distance traveled per step?",
        explanation: "When isotropic proposals are tiny, $p(x')/p(x) \\approx 1$ so nearly every hop is accepted, yet the chain barely moves and lag-1 autocorrelation approaches `1`. Mixing speed requires large accepted jumps, which HMC achieves by following $\\nabla U(x)$ along constant-energy contours."
      }
    },
    {
      id: "step-3",
      title: "Tuning Step Size and Trajectory Length",
      body: "Step 2 showed HMC gliding smoothly along a curved canyon, yet HMC still relies on a discrete numerical integrator. Here the banana valley bends even more sharply ($\\rho = 0.85$), and the leapfrog solver starts at coarse resolution ($\\epsilon = 0.18$, $L = 18$).\n\nBecause discrete hops overshoot tight canyon bends, total Hamiltonian energy $H = U(x) + \\frac{1}{2}\\|v\\|^2$ drifts. That lifts the purple `Mean Ham Error` bar on the right to `0.065`, a numerical discretization artifact rather than a flaw in exact Hamiltonian physics.\n\nA teammate notices the long trajectory ($L = 18$) and claims that energy drift accumulates linearly with step count. They argue that shortening $L$ alone while leaving $\\epsilon$ coarse should eliminate `Mean Ham Error`. Test that hypothesis on the steep valley and bring the integrator into tight energy conservation (`Mean Ham Error < 0.015` with fine enough temporal resolution).",
      tryPrompt: "Test whether shortening trajectory length alone cures Hamiltonian drift on this steep bend, and reach tight conservation with Mean Ham Error below 0.015.",
      presetPatch: { view: "mcmc", method: "hmc", stepSize: 0.18, leapfrogL: 18, corrRho: 0.85 },
      visibleControls: ["view", "method", "stepSize", "leapfrogL"],
      visibleLayers: ["mcmc-metrics"],
      focusHandles: ["stepSize", "leapfrogL"],
      takeaway: "Symplectic leapfrog discretization error scales quadratically with step size, trading accuracy against compute per trajectory.",
      whyExplanation: "You just verified why symplectic integrators behave completely differently from naive Euler drift. Because leapfrog follows an exact shadow Hamiltonian within $\\mathcal{O}(\\epsilon^2)$, its energy error stays bounded over long $L$ yet shrinks quadratically with step size $\\epsilon$.\n\nRefining $\\epsilon$ below `0.10` slashes sharp-curvature overshoots and pulls `Mean Ham Error` below `0.015`. The honest systems tradeoff is compute: smaller $\\epsilon$ requires proportionally more leapfrog sub-steps $L$ to travel the same physical distance $T = L\\epsilon$.",
      goal: {
        prompt: "Bring the steep-valley HMC integrator into tight energy conservation with Mean Ham Error below 0.015.",
        hint: "Because symplectic leapfrog shadows a modified Hamiltonian within $\\mathcal{O}(\\epsilon^2)$ error regardless of $L$, which discretization parameter governs per-step curvature overshoot?",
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
      microCheck: {
        question: "To keep physical trajectory duration $T = L\\epsilon$ fixed on a curved posterior, you halve the leapfrog step size $\\epsilon \\to \\epsilon/2$ and double the step count $L \\to 2L$. Roughly how do discretization energy error $\\Delta H$ and gradient evaluations per proposal change?",
        options: [
          "Energy error $\\Delta H$ drops by roughly `4x` (from $\\mathcal{O}(\\epsilon^2)$ scaling), while gradient evaluations double (`2x`).",
          "Energy error $\\Delta H$ stays unchanged because doubling $L$ exactly cancels halving $\\epsilon$.",
          "Energy error $\\Delta H$ drops by `2x`, while gradient evaluations stay constant because $T$ is fixed.",
          "Energy error $\\Delta H$ drops identically to zero once $\\epsilon < 0.1$."
        ],
        correctIndex: 0,
        hint: "If global symplectic leapfrog energy error scales as $\\mathcal{O}(\\epsilon^2)$ independent of $L$ while each step calls $\\nabla U(x)$ once, what happens to $\\Delta H$ and gradient calls when $\\epsilon$ halves and $L$ doubles?",
        explanation: "Because leapfrog is second-order symplectic, its shadow-Hamiltonian energy error scales as $\\mathcal{O}(\\epsilon^2)$ and does not grow secularly with $L$. Halving $\\epsilon$ cuts $\\Delta H$ by roughly `4x`, while doubling $L$ to preserve path length $T = L\\epsilon$ doubles gradient calls per trajectory."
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
      body: "Now we shift from sampling a known potential bowl to learning an unknown energy landscape $E_\\theta(x)$ directly from data. On the left, blue `Data` shows a two-peaked target density, purple `Model` displays the learned Boltzmann density $p_\\theta(x) = \\exp(-E_\\theta(x)) / Z_\\theta$, and amber `Neg` ticks mark Langevin negative particles.\n\nAt the starting baseline (`5` CD steps, `2` learning iterations), the model sits severely underfit. On the right chart, `Final KL` stays stalled at `0.554` nats.\n\nA student conjectures that because the positive gradient already pulls energy down on real data, minimal negative-particle chains and just a few updates should match both peaks easily. Test that conjecture and train the Energy-Based Model into a well-fit bimodal regime where `Final KL` falls below `0.46` nats.",
      tryPrompt: "Test whether minimal updates and short chains suffice to sculpt both data modes, and train the EBM until Final KL drops below 0.46 nats.",
      presetPatch: { view: "ebm", cdSteps: 5, lrSteps: 2 },
      bridgePages: [
        {
          id: "bridge-4",
          kicker: "Sampling to Learning",
          title: "Using Short-Run MCMC to Train Unknown Energies",
          body: "In Steps 2 and 3, the potential valley $U(x)$ was fixed ahead of time and MCMC only drew samples from it. In **Energy-Based Models (EBMs)**, we reverse that workflow: we observe raw data and shape a learnable energy $E_\\theta(x)$ so its Boltzmann density matches reality.\n\nTaking the gradient of log-likelihood creates a clear two-force tug-of-war. A positive force pushes energy $E_\\theta(x)$ downward on real data points, while a negative force lifts $E_\\theta(x)$ upward on samples drawn from the current model.\n\nBecause exact normalization $Z_\\theta$ is intractable, **Contrastive Divergence** runs short $k$-step Langevin chains to supply amber negative particles cheaply. Next, test how chain length and training duration cooperate to erase spurious modes.",
          callout: "Both purple density humps rise onto the blue peaks as Contrastive Divergence drives the green KL divergence curve downward."
        }
      ],
      visibleControls: ["view", "cdSteps", "lrSteps"],
      visibleLayers: ["ebm-density", "energy-curve", "negative-particles", "kl-history"],
      focusHandles: ["cdSteps", "lrSteps"],
      takeaway: "Contrastive divergence sculpts an unnormalized energy landscape by contrasting real data against Langevin negative particles.",
      whyExplanation: "You just trained an Energy-Based Model without ever integrating its partition function $Z_\\theta$. With only a few updates and short chains, negative particles barely reach spurious model valleys, leaving probability mass stranded between modes (`0.554` nats).\n\nGiving the model enough optimization iterations (`>= 10`) alongside richer Langevin mixing lets amber negative ticks find false humps so the contrastive gradient lifts their energy and drives `Final KL` below `0.46` nats. The honest tradeoff is extra per-step MCMC compute and subtle short-run bias if distant basins stay unvisited.",
      goal: {
        prompt: "Sculpt the bimodal Boltzmann density out of underfitting so Final KL drops below 0.46 nats.",
        hint: "Why do short Langevin chains miss spurious probability peaks, and what happens to the energy landscape if training stops after only a couple of gradient iterations?",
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
        question: "Suppose you train an EBM with very short `CD-1` Langevin chains initialized strictly at the training data, never letting particles wander far away. What failure mode can silently survive even when training loss looks flat?",
        options: [
          "The partition function $Z_\\theta$ becomes exact in closed form, stopping gradient updates.",
          "Distant spurious low-energy basins far from the training data are never visited by 1-step negative particles, so the model leaves false probability pockets unpenalized.",
          "The positive data term vanishes identically whenever $k = 1$.",
          "The learned energy function collapses into a single quadratic Gaussian bowl."
        ],
        correctIndex: 1,
        hint: "If negative particles only take one tiny step from real data points, which regions of input space never receive an upward energy push?",
        explanation: "Contrastive Divergence only raises $E_\\theta(x)$ where negative particles actually land. Very short chains initialized on data fail to reach distant false valleys, creating short-run CD bias that persistent replay buffers (PCD) or longer chains help cure."
      }
    }
  ],

  masteryQuiz: [
    {
      id: "quiz-1",
      title: "High-Dimensional Shell Collapse",
      kicker: "High Dimensions",
      question: "A Monte Carlo engineer uses an isotropic Gaussian proposal $q(x) = \\mathcal{N}(0, s^2 I_d)$ to sample a unit target $p(x) = \\mathcal{N}(0, I_d)$. Why does shrinking $s$ to `0.60` in $d = 12$ fail even more catastrophically than widening $s$ to `1.40`?",
      options: [
        "Because $s = 0.60$ violates $2s^2 > 1$, making the second moment $\\mathbb{E}_q[(p/q)^2]$ diverge to infinity as target tails carry unbounded importance weights.",
        "Because importance weights turn strictly negative whenever $s < 1$.",
        "Because Gaussian typical-set shells disappear completely whenever $s < 1$.",
        "Because $s = 1.40$ always matches the unit target shell exactly regardless of $d$."
      ],
      correctIndex: 0,
      hint: "For the Gaussian importance-weight variance integral $\\mathbb{E}_q[w(x)^2]$ to stay finite, what must be true of $2s^2$ relative to `1`?",
      explanation: "For $p = \\mathcal{N}(0, I_d)$ and $q = \\mathcal{N}(0, s^2 I_d)$, $w^2 q \\propto \\exp(-(1 - (2s^2)^{-1})\\|x\\|^2)$ is integrable only when $2s^2 > 1$ ($s > 0.707$). At $s = 0.60$, target tails decay slower than $q$, causing infinite estimator variance."
    },
    {
      id: "quiz-2",
      title: "Hamiltonian Scaling Advantage",
      kicker: "Auxiliary Momentum",
      question: "On a strongly correlated $d$-dimensional posterior, optimal-scaling theory gives $\\mathcal{O}(d^2)$ target evaluations per independent draw for Random-Walk Metropolis versus $\\mathcal{O}(d^{5/4})$ gradient calls for HMC. What geometric mechanism drives that speedup?",
      options: [
        "HMC discards the Metropolis acceptance correction so every proposed move succeeds automatically.",
        "HMC couples potential gradients $\\nabla U(q)$ with auxiliary momentum $p$ to coast along constant-energy contours over long distances without random-walk backtracking.",
        "HMC projects the $d$-dimensional density onto a 1D marginal before sampling.",
        "HMC replaces curved valleys with a fixed isotropic Gaussian approximation."
      ],
      correctIndex: 1,
      hint: "Why does diffusive random-walk exploration grow only as $\\sqrt{N}$ steps along a narrow ridge, whereas momentum-guided Hamiltonian flow glides linearly along iso-energy contours?",
      explanation: "Isotropic random walks diffuse slowly with step variance $\\mathcal{O}(d^{-1})$ and backtrack constantly, costing $\\mathcal{O}(d^2)$. HMC converts local gradients $\\nabla U(q)$ into curved momentum trajectories that conserve total energy $H$ and scale as $\\mathcal{O}(d^{5/4})$."
    },
    {
      id: "quiz-3",
      title: "Symplectic Leapfrog Stability",
      kicker: "Numerical Integration",
      question: "An engineer replaces HMC's symplectic leapfrog integrator with standard explicit Euler integration at the same small step size $\\epsilon$, keeping the Metropolis check $\\min(1, \\exp(-\\Delta H))$. What two failures break the sampler?",
      options: [
        "Explicit Euler requires twice as many gradient calls per step and cannot evaluate $U(q)$.",
        "Explicit Euler shrinks energy drift to zero too quickly, freezing momentum at the origin.",
        "Explicit Euler fails both volume preservation ($\\det J \\neq 1$) and time-reversibility, invalidating the simple $\\exp(-\\Delta H)$ acceptance rule while drifting energy systematically outward.",
        "Explicit Euler only works on bimodal distributions and fails on unimodal Gaussians."
      ],
      correctIndex: 2,
      hint: "Which two geometric properties of leapfrog let HMC drop the Jacobian determinant from the Metropolis acceptance ratio and avoid secular energy blowup?",
      explanation: "HMC's simple check $\\min(1, \\exp(-\\Delta H))$ relies on unit Jacobian determinant (Liouville volume preservation) and exact time-reversibility. Explicit Euler violates both and spirals monotonically outward in energy instead of shadowing a bounded modified Hamiltonian."
    },
    {
      id: "quiz-4",
      title: "Why Spatial Gradients Cancel Z",
      kicker: "Boltzmann Densities",
      question: "An EBM defines $p_\\theta(x) = \\exp(-E_\\theta(x))/Z_\\theta$ over high-dimensional images, where $Z_\\theta$ is intractable. How can Langevin MCMC sample from $p_\\theta(x)$ without ever computing $Z_\\theta$?",
      options: [
        "Langevin MCMC assumes $Z_\\theta = 1$ approximately for all neural networks.",
        "Langevin dynamics uses discrete Metropolis proposals that never evaluate gradients.",
        "Langevin dynamics integrates $Z_\\theta$ analytically via Gaussian quadrature on each step.",
        "The spatial score $\\nabla_x \\log p_\\theta(x) = -\\nabla_x E_\\theta(x) - \\nabla_x \\log Z_\\theta$ drops $\\log Z_\\theta$ identically because $Z_\\theta$ does not depend on $x$."
      ],
      correctIndex: 3,
      hint: "When you differentiate $\\log p_\\theta(x) = -E_\\theta(x) - \\log Z_\\theta$ with respect to input $x$, what happens to $\\nabla_x \\log Z_\\theta$?",
      explanation: "Because $Z_\\theta$ integrates over all $x'$, it depends only on weights $\\theta$, not on input $x$. Taking $\\nabla_x \\log p_\\theta(x)$ therefore yields $-\\nabla_x E_\\theta(x)$ directly, powering both Langevin EBM sampling and score-based diffusion."
    },
    {
      id: "quiz-5",
      title: "Contrastive Divergence Tug-of-War",
      kicker: "CD-k Approximation",
      question: "A student implements EBM training but accidentally flips the sign of the negative-particle gradient, minimizing $\\mathbb{E}_{p_{\\mathrm{data}}}[E_\\theta(x)] + \\mathbb{E}_{p_{\\mathrm{model}}}[E_\\theta(x)]$ instead of subtracting the model term. What happens to the energy landscape?",
      options: [
        "The model converges twice as fast to the exact true Boltzmann density.",
        "Both terms push $E_\\theta(x)$ downward without raising energy on false peaks, collapsing contrast as raw energies drift toward $-\\infty$.",
        "The partition function $Z_\\theta$ cancels out and locks every state to uniform probability.",
        "Langevin negative particles automatically reverse direction and restore the correct sign."
      ],
      correctIndex: 1,
      hint: "In $\\nabla_\\theta \\log p_\\theta = -\\mathbb{E}_{\\mathrm{data}}[\\nabla_\\theta E_\\theta] + \\mathbb{E}_{\\mathrm{model}}[\\nabla_\\theta E_\\theta]$, what keeps $E_\\theta$ from falling everywhere?",
      explanation: "Maximizing log-likelihood requires pulling $E_\\theta$ *down* on real data while pushing $E_\\theta$ *up* on model samples. Adding both terms digs energy downward on both real and spurious regions, destroying probability contrast."
    }
  ],

  diveDeeper: [
    {
      id: "dd-intro-1",
      slideIds: ["intro-0-overview", "intro-1"],
      title: "Analytical ESS Collapse for Isotropic Gaussian Proposals",
      category: "theory",
      markdown: "When target $p(x) = \\mathcal{N}(0, I_d)$ and proposal $q(x) = \\mathcal{N}(0, s^2 I_d)$ in $d$ dimensions, the unnormalized weight is $w(x) = s^d \\exp(-\\frac{1}{2}(1 - s^{-2})\\|x\\|^2)$. Computing the second moment $\\mathbb{E}_q[w^2]$ yields a finite integral only when $2s^2 > 1$, where the asymptotic ratio obeys $\\mathrm{ESS}/N = (s^4/(2s^2 - 1))^{-d/2}$. For $s = 1.40$ and $d = 10$, the base factor is $3.8416 / 2.92 \\approx 1.3156$, giving $1.3156^{-5} \\approx 0.254$, matching the `25.4%` readout on screen.",
      formula: "\\frac{\\mathrm{ESS}}{N} = \\left(\\frac{s^4}{2s^2 - 1}\\right)^{-d/2} \\quad \\text{for } s^2 > \\frac{1}{2}",
      citations: ["bishop2006prml"]
    },
    {
      id: "dd-intro-2",
      slideId: "intro-2",
      title: "Detailed Balance and Random-Walk Scaling in Metropolis-Hastings",
      category: "theory",
      markdown: "Metropolis-Hastings guarantees that the target $p(x)$ is stationary by enforcing **detailed balance**: $p(x)T(x \\to x') = p(x')T(x' \\to x)$. For a symmetric Gaussian proposal $q(x' \\mid x) = q(x \\mid x')$, the acceptance probability simplifies to $\\alpha(x, x') = \\min(1, p(x')/p(x))$. Because random walks have no directional persistence, traveling distance $L$ along a narrow corridor requires $\\mathcal{O}((L/\\sigma_{\\min})^2)$ steps, explaining why lag-1 autocorrelation approaches `1` on curved valleys.",
      formula: "\\alpha(x, x') = \\min\\!\\left(1, \\frac{p(x')\\,q(x \\mid x')}{p(x)\\,q(x' \\mid x)}\\right)",
      citations: ["bishop2006prml"]
    },
    {
      id: "dd-intro-3",
      slideId: "intro-3",
      title: "Liouville's Theorem, Reversibility, and Symplectic HMC",
      category: "theory",
      markdown: "Hamilton's equations define an incompressible phase-space flow: $\\nabla_q \\cdot \\dot{q} + \\nabla_p \\cdot \\dot{p} = 0$, so **Liouville's theorem** guarantees unit Jacobian determinant for any trajectory length. Each discrete leapfrog sub-step is a shear map in $q$ or $p$ alone, so its Jacobian determinant is identically `1` and reversing momentum $p \\mapsto -p$ retraces the path exactly. Together, volume preservation and time-reversibility make the simple energy-difference check $\\min(1, \\exp(-\\Delta H))$ exact without any Jacobian correction factor.",
      formula: "\\det\\!\\left(\\frac{\\partial(q_L, p_L)}{\\partial(q_0, p_0)}\\right) = 1, \\quad \\alpha = \\min\\!\\left(1, e^{-(H_L - H_0)}\\right)",
      citations: ["neal2011hmc", "hairer2006"]
    },
    {
      id: "dd-intro-4",
      slideId: "intro-4",
      title: "Gibbs-Boltzmann Parameterization and Partition Function Intractability",
      category: "architecture",
      markdown: "Parameterizing a density via $p_\\theta(x) = \\exp(-E_\\theta(x))/Z_\\theta$ frees the neural network $E_\\theta(x)$ from positivity and normalization constraints, making EBMs natural for structured physics and compositional constraints (adding energies multiplies densities). However, evaluating $Z_\\theta = \\int_{\\mathbb{R}^D} \\exp(-E_\\theta(x))\\,dx$ requires quadrature over $D$ dimensions, which scales exponentially with $D$ unless replaced by sampling or score-matching objectives that cancel $Z_\\theta$.",
      formula: "p_\\theta(x) = \\frac{e^{-E_\\theta(x)}}{Z_\\theta}, \\quad Z_\\theta = \\int_{\\mathbb{R}^D} e^{-E_\\theta(x)}\\,dx",
      citations: ["lippe2025uvadlc", "bishop2006prml"]
    },
    {
      id: "dd-intro-5",
      slideId: "intro-5",
      title: "Overdamped Langevin Dynamics and Score-Based Connection",
      category: "architecture",
      markdown: "Because $\\nabla_x \\log p_\\theta(x) = -\\nabla_x E_\\theta(x)$, the normalizing constant $Z_\\theta$ drops out completely from the spatial gradient (the **score**). Discretizing the overdamped Langevin SDE gives $x_{t+1} = x_t - \\frac{\\eta}{2}\\nabla_x E_\\theta(x_t) + \\sqrt{\\eta}\\,\\xi_t$ with $\\xi_t \\sim \\mathcal{N}(0, I)$, whose stationary distribution approaches $p_\\theta(x)$ as $\\eta \\to 0$. In practice, Persistent Contrastive Divergence (PCD) maintains a replay buffer of negative particles across updates so short chains explore separated modes.",
      formula: "x_{t+1} = x_t - \\frac{\\eta}{2}\\nabla_x E_\\theta(x_t) + \\sqrt{\\eta}\\,\\xi_t, \\quad \\xi_t \\sim \\mathcal{N}(0, I)",
      citations: ["lippe2025uvadlc", "song2021"]
    },
    {
      id: "dd-bridge-1",
      slideId: "bridge-1",
      title: "Concentration of Measure and the Gaussian Typical Set",
      category: "theory",
      markdown: "For $X \\sim \\mathcal{N}(0, I_d)$, the squared norm $\\|X\\|^2$ follows a $\\chi^2_d$ distribution with mean $d$ and standard deviation $\\sqrt{2d}$. Dividing by $d$ shows that radius $\\|X\\|/\\sqrt{d}$ concentrates tightly around `1` with relative width $\\mathcal{O}(d^{-1/2})$: the **typical set** is a thin spherical shell of radius $\\sqrt{d}$ and constant thickness $\\mathcal{O}(1)$ even though peak density sits at the origin. Importance sampling fails whenever the proposal's typical shell at $s\\sqrt{d}$ separates from the target shell at $\\sqrt{d}$.",
      formula: "\\mathbb{E}[\\|X\\|^2] = d, \\quad \\mathrm{Std}(\\|X\\|) \\approx \\frac{1}{\\sqrt{2}} \\text{ as } d \\to \\infty",
      citations: ["bishop2006prml"]
    },
    {
      id: "dd-step-1",
      slideId: "step-1",
      title: "Self-Normalized Importance Sampling and LogSumExp Stability",
      category: "systems",
      markdown: "When target density is known only up to a normalizing constant $\\tilde{p}(x) = Z_p p(x)$, self-normalized importance sampling computes weights $w_i = \\tilde{w}_i / \\sum_j \\tilde{w}_j$ with $\\tilde{w}_i = \\tilde{p}(x_i)/q(x_i)$. In floating-point code, exponentiating raw log-weights directly overflows or underflows in high dimensions, so production implementations subtract $m = \\max_j \\log \\tilde{w}_j$ before exponentiating via the **LogSumExp** trick, preserving exact normalized ratios even when $\\mathrm{ESS} \\approx 1$.",
      formula: "w_i = \\frac{\\exp(\\log \\tilde{w}_i - m)}{\\sum_{j=1}^N \\exp(\\log \\tilde{w}_j - m)}, \\quad m = \\max_j \\log \\tilde{w}_j",
      citations: ["bishop2006prml"]
    },
    {
      id: "dd-bridge-2",
      slideId: "bridge-2",
      title: "Dimension Scaling: Random-Walk Metropolis vs HMC",
      category: "theory",
      markdown: "Optimal scaling theory shows that isotropic Random-Walk Metropolis must shrink proposal variance as $\\mathcal{O}(d^{-1})$ to keep acceptance nonzero, requiring $\\mathcal{O}(d^2)$ target evaluations per independent draw (or $\\mathcal{O}(d)$ if only evaluating scalar shifts). By contrast, HMC maintains high acceptance with step size $\\epsilon = \\mathcal{O}(d^{-1/4})$, needing only $\\mathcal{O}(d^{5/4})$ gradient evaluations per independent draw. That asymptotic advantage is why HMC and NUTS power modern probabilistic programming systems like Stan and NumPyro.",
      formula: "\\text{Cost}_{\\mathrm{MH}} = \\mathcal{O}(d^2) \\quad \\text{vs} \\quad \\text{Cost}_{\\mathrm{HMC}} = \\mathcal{O}(d^{5/4})",
      citations: ["neal2011hmc"]
    },
    {
      id: "dd-step-2",
      slideId: "step-2",
      title: "Rosenbrock Banana Geometry and Mass-Matrix Preconditioning",
      category: "systems",
      markdown: "The 2D curved valley here sets $U(x_1, x_2) = \\frac{1}{2}(x_1/1.6)^2 + \\frac{1}{2}((x_2 - b(x_1^2 - 1.5))/0.55)^2$, coupling $x_1$ and $x_2$ nonlinearly along a parabola whose sharpness grows with curvature parameter $\\rho$. Because the local Hessian rotates along the bend, a fixed diagonal mass matrix $M$ cannot align everywhere; Riemannian Manifold HMC adapts $M(q)$ locally, while standard HMC tunes $\\epsilon$ and $L$ to balance path length against avoiding U-turns back to the starting point.",
      formula: "U(x_1, x_2) = \\frac{1}{2}\\left(\\frac{x_1}{1.6}\\right)^2 + \\frac{1}{2}\\left(\\frac{x_2 - b(x_1^2 - 1.5)}{0.55}\\right)^2",
      citations: ["neal2011hmc"]
    },
    {
      id: "dd-step-3",
      slideId: "step-3",
      title: "Shadow Hamiltonians and Bounded Long-Horizon Drift",
      category: "theory",
      markdown: "Unlike explicit Euler integration, whose energy drifts monotonically outward until trajectories blow up, the symplectic leapfrog integrator follows an exact modified **shadow Hamiltonian** $\\tilde{H}(q, p) = H(q, p) + \\epsilon^2 H_2(q, p) + \\mathcal{O}(\\epsilon^4)$. Consequently, energy error $|H(q_L, p_L) - H(q_0, p_0)|$ oscillates inside a bounded $\\mathcal{O}(\\epsilon^2)$ band even over long trajectories, provided $\\epsilon$ stays below the linear stability limit $\\epsilon < 2/\\omega_{\\max}$ set by the steepest local curvature.",
      formula: "\\tilde{H}(q, p) = H(q, p) + \\mathcal{O}(\\epsilon^2), \\quad \\epsilon_{\\text{stab}} < \\frac{2}{\\sqrt{\\lambda_{\\max}(\\nabla^2 U)}}",
      citations: ["neal2011hmc", "hairer2006"]
    },
    {
      id: "dd-bridge-4",
      slideId: "bridge-4",
      title: "Deriving the EBM Log-Likelihood Gradient Identity",
      category: "theory",
      markdown: "Differentiating $\\log p_\\theta(x) = -E_\\theta(x) - \\log Z_\\theta$ with respect to $\\theta$ gives $-\\nabla_\\theta E_\\theta(x) - Z_\\theta^{-1}\\nabla_\\theta Z_\\theta$. Pushing the gradient inside $Z_\\theta = \\int e^{-E_\\theta(x')}\\,dx'$ produces $-\\int p_\\theta(x')\\nabla_\\theta E_\\theta(x')\\,dx' = -\\mathbb{E}_{p_\\theta}[\\nabla_\\theta E_\\theta]$. Averaging over training data yields the exact contrastive identity: decrease expected energy on data and increase expected energy on samples from the current model.",
      formula: "\\nabla_\\theta \\log Z_\\theta = -\\mathbb{E}_{x' \\sim p_\\theta}\\!\\left[\\nabla_\\theta E_\\theta(x')\\right]",
      citations: ["lippe2025uvadlc", "bishop2006prml"]
    },
    {
      id: "dd-step-4",
      slideId: "step-4",
      title: "Short-Run CD Bias, Spectral Regularization, and Stability",
      category: "systems",
      markdown: "When Langevin chains run for only $k$ steps without reaching equilibrium, Contrastive Divergence introduces a subtle bias: the learned energy matches short-run MCMC trajectories well yet can still hide deep unvisited basins far from the data. Production EBMs stabilize training with L2 energy regularization ($\\alpha \\mathbb{E}[E_\\theta(x)^2]$ to stop raw energy values from drifting to $\\pm\\infty$), gradient clipping on $\\nabla_x E_\\theta(x)$, and persistent particle replay buffers.",
      formula: "\\mathcal{L}_{\\mathrm{reg}} = \\mathbb{E}_{p_{\\mathrm{data}}}[E_\\theta] - \\mathbb{E}_{q_k}[E_\\theta] + \\alpha\\!\\left(\\mathbb{E}_{p_{\\mathrm{data}}}[E_\\theta^2] + \\mathbb{E}_{q_k}[E_\\theta^2]\\right)",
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
  const rPadL = isCompactR ? 24 : 30;
  const rPadR = isCompactR ? 8 : 14;
  const footerH = isCompactR ? 2 : 16;
  const barX = right.x + rPadL;
  const barY = right.y + 4;
  const barW = Math.max(40, right.w - rPadL - rPadR);
  const barH = Math.max(28, right.h - 4 - footerH);

  ctx.fillStyle = PALETTE.white;
  ctx.fillRect(barX, barY, barW, barH);
  ctx.strokeStyle = PALETTE.line;
  ctx.lineWidth = 1;
  ctx.strokeRect(barX, barY, barW, barH);

  // Fixed y-axis ticks (0, 0.5, 1.0)
  ctx.fillStyle = PALETTE.mute;
  ctx.font = "8.5px ui-monospace, monospace";
  ctx.textAlign = "right";
  ctx.textBaseline = "middle";
  ctx.fillText("1.0", barX - 4, barY + 5);
  if (barH >= 36) {
    ctx.fillText("0.5", barX - 4, barY + barH * 0.5);
  }
  ctx.fillText("0", barX - 4, barY + barH - 4);

  const weights = isRes.normalizedWeights.slice(0, 24);
  const nW = weights.length;
  const colW = barW / nW;
  const maxW = 1.0;

  ctx.save();
  ctx.beginPath();
  ctx.rect(barX, barY, barW, barH);
  ctx.clip();

  for (let i = 0; i < nW; i++) {
    const wVal = weights[i];
    const hRatio = clamp(wVal / maxW, 0, 1);
    const h = wVal <= 0 ? 0 : Math.max(1, hRatio * Math.max(4, barH - 4));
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
    steps: 100,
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
      label: "Mean Ham Error [0..0.25]",
      short: "Ham [0..0.25]",
      val: clamp(simRes.meanHamiltonianError * 4, 0, 1),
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
  const padL = isCompactL ? 26 : 32;
  const padR = isCompactL ? 8 : 14;
  const railReserveL = Math.max(12, left.y + left.h - (leftTrack.y - leftTrack.radius - 4));
  const plotX = left.x + padL;
  const plotY = left.y + 4;
  const plotW = Math.max(40, left.w - padL - padR);
  const plotH = Math.max(28, left.h - 4 - railReserveL);

  ctx.fillStyle = PALETTE.white;
  ctx.fillRect(plotX, plotY, plotW, plotH);
  ctx.strokeStyle = PALETTE.line;
  ctx.lineWidth = 1;
  ctx.strokeRect(plotX, plotY, plotW, plotH);

  const nGrid = ebmRes.trueDensity.length;
  const gridDx = 7.0 / Math.max(1, nGrid - 1);
  const boltzmannPdf = ebmRes.boltzmannDensity.map((m) => m / gridDx);
  const maxDens = 0.70;
  const dx = plotW / Math.max(1, nGrid - 1);

  ctx.fillStyle = PALETTE.mute;
  ctx.font = "8.5px ui-monospace, monospace";
  ctx.textAlign = "right";
  ctx.textBaseline = "middle";
  ctx.fillText("0.70", plotX - 4, plotY + 5);
  if (plotH >= 36) {
    ctx.fillText("0.35", plotX - 4, plotY + plotH * 0.5);
  }
  ctx.fillText("0", plotX - 4, plotY + plotH - 4);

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
