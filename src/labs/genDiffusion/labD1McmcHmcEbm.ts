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
      body: "Imagine tossing darts blindfolded at a target whose bullseye shrinks into a paper-thin ring as you add more spatial axes. **Importance Sampling** tries to estimate averages under a target distribution $p(x)$ by throwing random darts from a simpler Gaussian proposal $q(x)$ of width $s$, then correcting each draw with a ratio weight $w_i \\propto p(x_i)/q(x_i)$. To judge whether those weighted darts are trustworthy, we compute **Effective Sample Size**, $\\mathrm{ESS} = 1 / \\sum_{i=1}^N w_i^2$, which tells you how many equal-weight samples your $N$ darts are actually worth.\n\nWhy does this simple trick fail in high dimensions? In $d$ dimensions, spherical shell volume grows like $r^d$, pulling Gaussian probability mass away from the origin into a thin shell near radius $\\sqrt{d}$. When proposal width $s$ mismatches the unit target width, almost every dart misses the target shell and gets near-zero weight, while one lucky dart swallows nearly everything. On the left (top on mobile), the blue curve traces the analytical $\\mathrm{ESS}/N$ ratio across $d = 1..20$, with a green dot at $d = 10, s = 1.40$ sitting at `25.4%` above a draggable `Scale s` handle. On the right (bottom on mobile), 24 vertical bars plot normalized weights for the first 24 of 120 draws (sample 0 amber, others blue), showing tall spikes dwarfing flat neighbors. Next, we replace global blind darts with a local walker that stays inside high-density regions.",
      callout: "Drag the Scale s handle below to align shells, or visit [Lab M.1](#lab=bayes-decision-kl-divergence) for KL divergence intuition.",
      presetPatch: { view: "is", proposalScale: 1.4, dim: 10 }
    },
    {
      id: "intro-2",
      kicker: "Markov Chains",
      title: "From Importance Weights to Chains",
      body: "Slide 1 showed why throwing independent global darts collapses in high dimensions: almost every dart misses the thin shell where probability lives. To stay inside high-density territory, we switch to a **Markov chain**, a random walker whose next step depends only on its current position rather than its entire history. **Random-Walk Metropolis** (`MH`) is the simplest version: from position $x$, it proposes a small isotropic Gaussian hop to $x'$ and accepts the move with probability $\\min(1, p(x')/p(x))$. Moving uphill in probability is always accepted, while moving downhill is accepted only occasionally so the walker visits regions in proportion to $p(x)$.\n\nWhat goes wrong when the target distribution is a narrow curved ridge? On the left (top on mobile), blue shading maps a curved 2D banana-shaped probability valley, and the amber trail tracks the walker's cramped path around the bend. On the right (bottom on mobile), three horizontal bars report **Acceptance** (green, share of proposed hops accepted), **lag-1 autocorrelation** (blue, measuring how strongly each draw copies the previous draw from `0` independent to `1` frozen), and **Mean Ham Error** (purple, zero for MH). Because blind proposals ignore the canyon's curve, large jumps slam into steep low-density walls while tiny hops creep forward with lag-1 autocorrelation stuck near `0.92`. Next, we borrow physics to glide smoothly along the ridge.",
      callout: "Rejections happen when blind isotropic hops jump off the curved ridge into steep low-density walls.",
      presetPatch: { view: "mcmc", method: "mh", stepSize: 0.08, leapfrogL: 10, corrRho: 0.65 }
    },
    {
      id: "intro-3",
      kicker: "Symplectic HMC",
      title: "Hamiltonian Dynamics & Leapfrog",
      body: "Slide 2 showed that blind random walks waste most steps bouncing off the walls of a curved valley. Picture a frictionless bobsled gliding effortlessly along a banked ice track instead of staggering sideways. **Hamiltonian Monte Carlo (HMC)** brings that exact physics into sampling by turning negative log-density into a height bowl, called **potential energy** $U(x) = -\\ln p(x)$, and giving the walker a random velocity kick, called **momentum** $v$, with kinetic energy $\\frac{1}{2}\\|v\\|^2$. Total energy is the **Hamiltonian** $H = U(x) + \\frac{1}{2}\\|v\\|^2$, and following the slope gradient $\\nabla U(x)$ steers the bobsled cleanly around curved contours.\n\nBecause computers cannot simulate continuous motion with infinitely tiny steps, HMC uses a **symplectic leapfrog integrator** that takes $L$ discrete hops of step size $\\epsilon$, alternating momentum half-steps with position full-steps. This reversible scheme preserves phase-space volume exactly and keeps any numerical energy drift small (an integration artifact of finite $\\epsilon$, not a flaw in exact physics). On screen, the bright green leapfrog arc sweeps cleanly across the blue banana valley, lifting acceptance to `99%` while keeping purple energy error tiny. So far we assumed we already know the exact formula for $U(x)$; next, we ask what happens when we only have raw data samples.",
      callout: "Compare with [Lab 0.5](#lab=lagrangian-symplectic-equivariance) to see why symplectic integrators preserve geometric invariants.",
      presetPatch: { view: "mcmc", method: "hmc", stepSize: 0.08, leapfrogL: 10, corrRho: 0.65 }
    },
    {
      id: "intro-4",
      kicker: "Energy-Based Models",
      title: "Unnormalized Boltzmann Densities",
      body: "Slides 2 and 3 assumed someone handed us a clean formula for the energy valley $U(x)$, yet real machine learning gives us raw datasets like images or robot poses with no density equation attached. An **Energy-Based Model (EBM)** flips the problem: a neural network with weights $\\theta$ assigns a scalar energy score $E_\\theta(x)$ to every point $x$, aiming to carve deep low-energy valleys where real data lives and tall hills everywhere else. To turn energies into probabilities, we form the **Boltzmann density** $p_\\theta(x) = \\exp(-E_\\theta(x)) / Z_\\theta$.\n\nHere $Z_\\theta = \\int \\exp(-E_\\theta(x))\\,dx$ is the **partition function**, a single normalizing number that forces total probability across all states to equal `1`. Why is this interesting yet notoriously hard? Any network architecture can define a valid energy $E_\\theta(x)$ without awkward constraints, but integrating $Z_\\theta$ over every possible high-dimensional input is computationally intractable. On the left (top on mobile), the blue curve (`Data`) shows a true two-peaked distribution while the purple curve (`Model`) shows the learned Boltzmann density. On the right (bottom on mobile), the green line tracks **KL divergence** in **nats** (natural-logarithm surprise units, where one nat equals about `1.44` bits) falling as the model improves. Next, we see how short MCMC runs train an EBM without ever computing $Z_\\theta$.",
      callout: "Low energy means high probability; raising energy carves out forbidden gaps between real data peaks.",
      presetPatch: { view: "ebm", cdSteps: 8, lrSteps: 12 }
    },
    {
      id: "intro-5",
      kicker: "Contrastive Divergence",
      title: "Langevin Particles & CD Training",
      body: "Slide 4 left us with an intractable partition function $Z_\\theta$ blocking direct maximum-likelihood training. Fortunately, differentiating $\\log p_\\theta(x)$ turns the intractable integral into an average over samples drawn from the current model. **Contrastive Divergence** (`CD-k`) approximates those model draws using short $k$-step **Langevin MCMC** chains, where particles slide downhill along the energy gradient while receiving tiny Gaussian thermal kicks. Those simulated points are called **negative particles** because they reveal where the current model mistakenly places too much probability.\n\nEach training update then acts like a sculptor using two opposing hands: it pulls $E_\\theta(x)$ downward on real blue `Data` points and pushes $E_\\theta(x)$ upward on the amber `Neg` ticks drawn along the bottom axis. That contrast erases false peaks without ever integrating $Z_\\theta$ explicitly. With `11` Langevin steps and `18` iterations on screen, both purple model humps align cleanly with the blue data peaks and green KL divergence drops to `0.383` nats. This gradient-plus-noise recipe also lays the foundation for score-based diffusion in [Lab D.3](#lab=score-sdes-probability-flow-cfg-dit). Next, you take the controls starting with high-dimensional shells.",
      callout: "Short-run Langevin dynamics supplies negative particles so training sculpts energy valleys without integrating Z.",
      presetPatch: { view: "ebm", cdSteps: 11, lrSteps: 18 }
    }
  ],

  steps: [
    {
      id: "step-1",
      title: "Importance Sampling Collapse",
      body: "Let us test high-dimensional shell collapse from Slide 1 directly on the live plots. We want to estimate expectations under a standard Gaussian target $p(x)$ (width `1.0`) by throwing `120` darts from a proposal $q(x)$ of adjustable width $s$. On the left, the blue curve traces the analytical **Effective Sample Size** ratio $\\mathrm{ESS}/N$ across dimension $d = 1..20$, with a green marker sitting at `d = 12` and `s = 1.60` where efficiency has collapsed to `6.2%` (only `16` effective draws out of `120`). On the right, 24 vertical bars display normalized weights $w_i$ (sample 0 amber, others blue), and a handful of sharp spikes tower over flat near-zero neighbors.\n\nNotice that this weight degeneracy is a Monte Carlo estimator artifact caused by shell mismatch, not an irregularity in the smooth Gaussian target itself. Use the draggable `Scale s` handle or the sliders to align the proposal shell with the target (or explore how lower dimensionality eases the curse) until the analytical $\\mathrm{ESS}/N$ ratio exceeds `50%` and the 24 weight bars level out into healthy, balanced heights.",
      tryPrompt: "Adjust the proposal width or dimensionality until the sampling shells align enough to push the analytical ESS ratio past 50% and flatten the weight spikes.",
      presetPatch: { view: "is", proposalScale: 1.6, dim: 12 },
      bridgePages: [
        {
          id: "bridge-1",
          kicker: "Curse of Dimensionality",
          title: "Thin Shells in High-Dimensional Space",
          body: "In one or two dimensions, a bell curve that is slightly too wide still covers the target peak generously, so most importance weights stay moderate and well-behaved. Move up to 12 or 20 dimensions and geometry flips dramatically: because volume scales like $r^d$, almost all Gaussian probability mass evacuates the origin and packs into a razor-thin spherical shell near radius $\\sqrt{d}$.\n\nWhenever proposal width $s$ mismatches target width `1.0`, the two thin shells barely intersect. Nearly every dart lands in empty space with negligible weight, while one lucky dart grazing the target shell swallows almost all total weight. That weight degeneracy is purely an estimator variance collapse, and next you will repair it interactively before moving on to Markov chains.",
          callout: "Watch how aligning the proposal shell restores balanced heights across all 24 normalized weight bars."
        }
      ],
      visibleControls: ["view", "proposalScale", "dim"],
      visibleLayers: ["is-curve", "weights-bar"],
      focusHandles: ["proposalScale"],
      takeaway: "Effective sample size collapses exponentially with dimension whenever proposal width mismatches the target shell.",
      whyExplanation: "You just reversed high-dimensional weight degeneracy directly. Because Gaussian probability concentrates onto a thin shell at radius $\\sqrt{d}$, any variance mismatch multiplies log-weight variance linearly in $d$, driving analytical $\\mathrm{ESS}/N$ down exponentially. Bringing the proposal width close to the unit target shell (or working in fewer dimensions) restores strong overlap so many draws share weight evenly above `50%`.",
      goal: {
        prompt: "Eliminate severe importance weight degeneracy so the analytical ESS ratio exceeds 50%.",
        hint: "Compare the proposal width against the standard Gaussian target's unit width of 1.0, or inspect how dimensionality scales the exponential decay curve.",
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
        question: "A robotics engineer uses an isotropic Gaussian proposal that is 25% wider than a 20-dimensional Gaussian posterior target. Why do 10,000 importance samples produce noisy, unreliable state estimates?",
        options: [
          "The proposal generates too few samples to evaluate the mean in 20 dimensions.",
          "Spherical shell volume grows as $r^d$, so the 25% width mismatch concentrates nearly all normalized weight onto a tiny handful of lucky draws.",
          "Importance weights become negative whenever dimension exceeds 10.",
          "The analytical target distribution loses its smooth Gaussian peak in high dimensions."
        ],
        correctIndex: 1,
        hint: "Think about how radial shell mismatch compounds across all 20 coordinates when multiplying densities.",
        explanation: "Each coordinate contributes a multiplicative density ratio factor, so log-weight variance grows proportionally to dimension $d$. Even a modest width mismatch collapses $\\mathrm{ESS}/N$ exponentially toward a single dominant draw."
      }
    },
    {
      id: "step-2",
      title: "MCMC & Symplectic HMC on Curved Valleys",
      body: "Step 1 showed that unguided global darts fail when high-dimensional shells misalign. Local Markov chains stay inside high-density regions, yet geometry still trips up naive random walks. On the left, blue contours shade a steep curved 2D banana valley ($\\rho = 0.78$), and the amber trail traces **Random-Walk Metropolis** (`MH`). Because blind Gaussian jumps do not know which way the valley bends, consecutive draws stay glued together with `Lag-1 Autocorr` stuck near `0.94` on the right bar chart.\n\nWhy does that matter in practice? High autocorrelation means a chain of 100 steps produces only a few truly independent samples, wasting compute. Use the sampler controls to replace blind isotropic proposals with gradient-guided Hamiltonian momentum dynamics so the bright green leapfrog arc glides smoothly around the bend, pushing `Acceptance` above `90%` while cutting `Lag-1 Autocorr` below `0.75`.",
      tryPrompt: "Replace blind random-walk proposals with gradient-guided momentum sampling to achieve both high acceptance (above 90%) and fast mixing (lag-1 autocorrelation below 0.75).",
      presetPatch: { view: "mcmc", method: "mh", stepSize: 0.14, leapfrogL: 10, corrRho: 0.78 },
      bridgePages: [
        {
          id: "bridge-2",
          kicker: "Weights to Chains",
          title: "Replacing Global Darts with Gradient-Guided Dynamics",
          body: "In Step 1, independent global darts missed thin high-dimensional shells, motivating **Markov Chain Monte Carlo (MCMC)** walkers that explore sequentially from valid states. However, isotropic Random-Walk Metropolis still struggles on curved banana valleys: large blind jumps hit steep low-density walls and get rejected, while tiny jumps creep slowly along the ridge with high lag-1 autocorrelation.\n\n**Hamiltonian Monte Carlo (HMC)** solves this geometric bottleneck by pairing position with auxiliary momentum $v$ (often written $p$ alongside position $q$ in physics textbooks, as on the formula card). Using the potential gradient $\\nabla U(x)$ turns blind stumbling into long, curved arcs that conserve total energy and deliver distant, nearly independent samples.",
          callout: "Compare the cramped amber random-walk trail in Metropolis against the sweeping green leapfrog arc in HMC."
        }
      ],
      visibleControls: ["view", "method", "stepSize", "leapfrogL"],
      visibleLayers: ["density-grid", "mcmc-path", "leapfrog-arc"],
      focusHandles: ["stepSize", "leapfrogL"],
      takeaway: "HMC exploits energy gradients and momentum to traverse curved valleys with high acceptance and low autocorrelation.",
      whyExplanation: "You just saw why gradient information beats blind isotropic proposals on curved geometry. Random-Walk Metropolis has no knowledge of the banana ridge's local tangent, so small steps leave consecutive states tightly correlated (`0.94`). HMC evaluates $\\nabla U(x)$ at every leapfrog sub-step to steer momentum trajectories along constant-energy contours, jumping across the canyon with high acceptance and low lag-1 autocorrelation.",
      goal: {
        prompt: "Achieve fast curved-valley mixing with acceptance above 90% and lag-1 autocorrelation below 0.75 using gradient-guided dynamics.",
        hint: "Switch the sampler method away from blind Metropolis toward the momentum-based Hamiltonian sampler.",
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
        question: "A Bayesian physicist switches from Random-Walk Metropolis to HMC on a strongly correlated 50-dimensional curved posterior. What is the main reason effective samples per gradient call jump dramatically?",
        options: [
          "HMC approximates the curved valley with a flat uniform box so every jump succeeds.",
          "HMC skips evaluating the potential energy $U(x)$ to save compute.",
          "HMC couples potential gradients $\\nabla U(x)$ with auxiliary momentum to glide far along constant-energy contours with high acceptance.",
          "HMC works identically for any step size without needing integrator tuning."
        ],
        correctIndex: 2,
        hint: "Ask how momentum changes the trajectory direction when the sampler encounters a curved canyon wall.",
        explanation: "Analytical potential gradients bend the momentum vector along the valley's curved iso-density contours, producing distant proposals that conserve total energy $H$ and pass the Metropolis check."
      }
    },
    {
      id: "step-3",
      title: "Tuning Step Size and Trajectory Length",
      body: "Step 2 showed HMC gliding smoothly across a curved canyon, yet HMC is not magic: it still relies on a discrete numerical solver. Here the banana valley is curved even more sharply ($\\rho = 0.85$), and the leapfrog integrator starts with a coarse time hop and a long trajectory. Because finite hops overshoot tight canyon bends, total Hamiltonian energy $H = U(x) + \\frac{1}{2}\\|v\\|^2$ drifts along each arc, pushing the purple `Mean Ham Error` bar on the right up to `0.065`.\n\nRemember that this energy drift is a numerical discretization artifact, not a breakdown of continuous Hamiltonian physics. Symplectic leapfrog error scales quadratically with step size as $\\mathcal{O}(\\epsilon^2)$, meaning halving the time step shrinks energy drift by roughly four times. Refine the integrator's temporal resolution using the left handle or slider until the bobsled hugs the energy shell tightly and `Mean Ham Error` falls below `0.015`.",
      tryPrompt: "Refine the leapfrog integrator's step resolution on this steep curved valley until numerical energy drift drops Mean Ham Error below 0.015.",
      presetPatch: { view: "mcmc", method: "hmc", stepSize: 0.18, leapfrogL: 18, corrRho: 0.85 },
      visibleControls: ["view", "method", "stepSize", "leapfrogL"],
      visibleLayers: ["mcmc-metrics"],
      focusHandles: ["stepSize", "leapfrogL"],
      takeaway: "Symplectic leapfrog discretization error scales quadratically with step size, trading accuracy against compute per trajectory.",
      whyExplanation: "You just controlled the core accuracy-versus-compute tradeoff in symplectic HMC. Although leapfrog integration preserves phase-space volume exactly, finite step size $\\epsilon$ leaves an $\\mathcal{O}(\\epsilon^2)$ oscillation in the true Hamiltonian $H$. Refining $\\epsilon$ suppresses sharp-curvature overshoots quadratically, pulling `Mean Ham Error` below `0.015` and keeping Metropolis acceptance near `98%`.",
      goal: {
        prompt: "Tighten leapfrog energy conservation on the steep valley so Mean Ham Error drops below 0.015.",
        hint: "Shortening the leapfrog step count alone does not fix coarse per-step curvature overshoot; refine the integration step size itself and watch the purple energy error bar shrink quadratically.",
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
        question: "While running HMC on a steep curved valley, you notice Metropolis acceptance plunging because `Mean Ham Error` has grown large. If you cut the leapfrog step size $\\epsilon$ in half, roughly how does the discretization energy error $\\Delta H$ respond?",
        options: [
          "It shrinks by roughly a factor of four, because leapfrog is a second-order $\\mathcal{O}(\\epsilon^2)$ symplectic integrator.",
          "It stays unchanged, because symplectic integrators never depend on step size.",
          "It doubles, because taking smaller steps accumulates more rounding error immediately.",
          "It drops identically to zero for any finite $\\epsilon > 0$."
        ],
        correctIndex: 0,
        hint: "Check the exponent on $\\epsilon$ in the global leapfrog energy-error scaling law.",
        explanation: "Because the leapfrog scheme is time-reversible and second-order accurate, its energy-conservation error scales as $\\mathcal{O}(\\epsilon^2)$, so halving $\\epsilon$ cuts $\\Delta H$ by roughly four times."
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
      body: "Now we shift from sampling a fixed, known potential bowl to learning an unknown energy landscape $E_\\theta(x)$ straight from observed data. On the left, the blue curve (`Data`) shows a true bimodal target distribution, the purple curve (`Model`) displays the current Boltzmann density $p_\\theta(x) = \\exp(-E_\\theta(x)) / Z_\\theta$, and the amber ticks (`Neg`) along the bottom mark Langevin negative particles. Right now, the model starts severely undertrained: short Langevin chains barely wander onto spurious model humps and only a couple of gradient steps have run, leaving discrete KL divergence on the right stalled near `0.553` nats.\n\nUse the two handles or sliders to give Contrastive Divergence better negative-particle mixing and enough optimization iterations so the purple model carves valleys under both blue data modes and lowers `Final KL` below `0.46` nats.",
      tryPrompt: "Provide richer Langevin negative-particle mixing and enough optimization updates so both data modes emerge cleanly and Final KL falls below 0.46 nats.",
      presetPatch: { view: "ebm", cdSteps: 5, lrSteps: 2 },
      bridgePages: [
        {
          id: "bridge-4",
          kicker: "Sampling to Learning",
          title: "Using Short-Run MCMC to Train Unknown Energies",
          body: "In Steps 2 and 3, the potential valley $U(x)$ was fixed ahead of time and MCMC only drew samples from it. In **Energy-Based Models (EBMs)**, we reverse that workflow: we observe raw data samples and want to shape a learnable energy $E_\\theta(x)$ so its Boltzmann density matches reality.\n\nTaking the gradient of log-likelihood creates a clear two-force tug-of-war: a positive force pushes energy $E_\\theta(x)$ downward on real data points, while a negative force lifts $E_\\theta(x)$ upward on samples drawn from the current model. Because exact normalization $Z_\\theta$ is intractable, **Contrastive Divergence** runs short $k$-step Langevin chains to supply amber negative particles cheaply. Next, watch how chain length and training iterations work together to erase spurious modes.",
          callout: "Watch both purple density humps rise onto the blue peaks while the green KL divergence curve slopes downward."
        }
      ],
      visibleControls: ["view", "cdSteps", "lrSteps"],
      visibleLayers: ["ebm-density", "energy-curve", "negative-particles", "kl-history"],
      focusHandles: ["cdSteps", "lrSteps"],
      takeaway: "Contrastive divergence sculpts an unnormalized energy landscape by contrasting real data against Langevin negative particles.",
      whyExplanation: "You just trained an Energy-Based Model without ever integrating its partition function $Z_\\theta$. With too few gradient steps and very short chains, negative particles fail to populate false model valleys, leaving probability mass stranded between modes. Longer Langevin runs place amber negative ticks right on spurious humps so repeated gradient updates raise their energy accurately and push discrete KL below `0.46` nats.",
      goal: {
        prompt: "Train the Energy-Based Model out of underfitting so both data peaks align and Final KL drops below 0.46 nats.",
        hint: "Both training duration and negative-particle quality matter: allow enough learning iterations for the energy to reshape and enough Langevin steps for negative particles to find false peaks.",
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
        question: "Suppose you accidentally drop the negative-particle term from Contrastive Divergence and only minimize $E_\\theta(x)$ on real training data. What fails immediately?",
        options: [
          "The energy network learns exact normalized probabilities faster because it skips MCMC.",
          "The model collapses by driving $E_\\theta(x)$ downward everywhere without pushing up energy on false regions, destroying contrast.",
          "The partition function $Z_\\theta$ automatically equals `1.0` for all parameter values.",
          "Langevin chains become deterministic and stop needing gradient evaluations."
        ],
        correctIndex: 1,
        hint: "Think about what happens to a landscape if you only dig holes without raising the surrounding hills.",
        explanation: "Without negative particles pushing $E_\\theta(x)$ upward on current model samples, nothing penalizes spurious low-energy valleys outside the data manifold, so the energy function drifts downward globally."
      }
    }
  ],

  masteryQuiz: [
    {
      id: "quiz-1",
      title: "Importance Sampling Collapse",
      kicker: "High Dimensions",
      question: "A Monte Carlo engineer tests an importance sampler in 2D and gets an ESS ratio of 88%, then runs the exact same width mismatch in 18D and watches ESS collapse below 2%. What geometric cause explains this crash?",
      options: [
        "Random number generators lose precision above 10 spatial dimensions.",
        "Spherical shell volume grows like $r^d$, pulling Gaussian mass onto a thin radial shell where small width mismatches multiply into extreme weight spikes.",
        "Importance sampling becomes mathematically biased whenever $d > 10$.",
        "All normalized importance weights converge to $1/N$ as dimension increases."
      ],
      correctIndex: 1,
      hint: "Consider where Gaussian probability mass concentrates in $d$-dimensional space and how density ratios compound across axes.",
      explanation: "In high dimensions, Gaussian mass sits in a thin shell around radius $\\sqrt{d}$. Multiplying density ratios across $d$ axes causes log-weight variance to scale linearly with $d$, concentrating weight on a single lucky draw."
    },
    {
      id: "quiz-2",
      title: "Hamiltonian Dynamics",
      kicker: "Auxiliary Momentum",
      question: "Why does augmenting position $q$ with Gaussian momentum $p$ let Hamiltonian Monte Carlo explore narrow curved canyons far faster than Random-Walk Metropolis?",
      options: [
        "Auxiliary momentum injects extra random-walk diffusion to jump out of the canyon.",
        "Momentum replaces the nonlinear potential energy $U(q)$ with a linear approximation.",
        "Momentum pairs with potential gradients $\\nabla U(q)$ so trajectories coast smoothly along curved constant-energy contours to distant accepted states.",
        "Momentum removes the Metropolis acceptance check completely so every proposal succeeds."
      ],
      correctIndex: 2,
      hint: "Think of how a frictionless bobsled uses both velocity and the banked wall's slope to round a bend.",
      explanation: "Hamiltonian dynamics converts local slope gradients into curved phase-space arcs that approximately conserve total energy $H$, delivering distant proposals with low autocorrelation and high acceptance."
    },
    {
      id: "quiz-3",
      title: "Leapfrog Symplectic Scaling",
      kicker: "Numerical Integration",
      question: "On a sharply curved 2D banana valley, an HMC chain suffers high `Mean Ham Error` and frequent rejections. Why does shrinking the leapfrog step size $\\epsilon$ restore high acceptance so rapidly?",
      options: [
        "Leapfrog is a second-order symplectic scheme whose energy error scales as $\\mathcal{O}(\\epsilon^2)$, so moderate reductions in $\\epsilon$ shrink energy drift quadratically.",
        "Shrinking $\\epsilon$ turns HMC into blind Random-Walk Metropolis, which has zero energy error.",
        "Smaller $\\epsilon$ flattens the true target distribution's curvature $\\rho$ directly.",
        "Smaller $\\epsilon$ forces the Metropolis ratio $\\exp(-\\Delta H)$ to ignore potential energy."
      ],
      correctIndex: 0,
      hint: "Recall the power of $\\epsilon$ governing energy conservation in a reversible leapfrog integrator.",
      explanation: "Because leapfrog alternates momentum half-steps and position full-steps symmetrically, its discretization energy error scales as $\\mathcal{O}(\\epsilon^2)$. Reducing $\\epsilon$ sharply cuts $\\Delta H$ and lifts $\\min(1, \\exp(-\\Delta H))$ back near `1`."
    },
    {
      id: "quiz-4",
      title: "Partition Function Bottleneck",
      kicker: "Intractability",
      question: "An Energy-Based Model defines $p_\\theta(x) = \\exp(-E_\\theta(x))/Z_\\theta$ on 64x64 images. Why can we not train it by direct closed-form maximum likelihood?",
      options: [
        "Evaluating a neural network's scalar output $E_\\theta(x)$ on one image takes exponential time.",
        "Backpropagation cannot differentiate $E_\\theta(x)$ with respect to network weights $\\theta$.",
        "Mini-batch gradient descent requires discrete labels rather than continuous images.",
        "Computing the normalizing partition function $Z_\\theta = \\int \\exp(-E_\\theta(x))\\,dx$ requires integrating over all possible high-dimensional images."
      ],
      correctIndex: 3,
      hint: "Identify the one term in the Boltzmann density that sums over the entire input space.",
      explanation: "While evaluating $E_\\theta(x)$ and its gradient at a single input is fast, computing $Z_\\theta$ integrates $\\exp(-E_\\theta(x))$ over the entire high-dimensional domain, which is computationally intractable."
    },
    {
      id: "quiz-5",
      title: "Contrastive Divergence Mechanics",
      kicker: "CD-k Approximation",
      question: "During Contrastive Divergence (`CD-k`) training, why does increasing the number of Langevin steps $k$ from very tiny chains improve the learned energy landscape?",
      options: [
        "Larger $k$ evaluates the exact analytical partition function $Z_\\theta$ in closed form.",
        "Longer Langevin chains let negative particles travel to spurious low-energy valleys of the current model so gradient ascent accurately raises those false peaks.",
        "Larger $k$ forces the Boltzmann density to become a unimodal isotropic Gaussian.",
        "Longer chains eliminate the positive data term so training runs unsupervised."
      ],
      correctIndex: 1,
      hint: "Ask where negative particles must sit so that raising their energy actually removes false probability peaks.",
      explanation: "Short chains that barely move miss distant spurious modes of $p_\\theta$. Running more Langevin steps lets negative particles settle in false model valleys so the negative gradient term pushes their energy back up."
    }
  ],

  diveDeeper: [
    {
      id: "dd-intro-1",
      slideId: "intro-1",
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
