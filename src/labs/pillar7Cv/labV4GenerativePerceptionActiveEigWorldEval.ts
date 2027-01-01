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

function buildParamsKey(sim: LabV4Sim): string {
  return `${sim.view}|${sim.camAngleDeg}|${sim.numRays}|${sim.diffusionNoiseScale.toFixed(2)}|${sim.rolloutHorizon}|${sim.numEvalSeeds}`;
}

function toSimParams(params: LabParams): LabV4Sim {
  const viewRaw = String(params.view ?? "eig");
  const view: "eig" | "eval" = viewRaw === "eval" ? "eval" : "eig";
  const camAngleDeg = clamp(Math.round(Number(params.camAngleDeg ?? 20)), 0, 350);
  const numRays = clamp(Math.round(Number(params.numRays ?? 18)), 8, 36);
  const diffusionNoiseScale = clamp(Number(params.diffusionNoiseScale ?? 0.45), 0.05, 1.0);
  const rolloutHorizon = clamp(Math.round(Number(params.rolloutHorizon ?? 12)), 2, 24);
  const numEvalSeeds = clamp(Math.round(Number(params.numEvalSeeds ?? 12)), 4, 40);
  const sim: LabV4Sim = { view, camAngleDeg, numRays, diffusionNoiseScale, rolloutHorizon, numEvalSeeds, lastParamsKey: "" };
  sim.lastParamsKey = buildParamsKey(sim);
  return sim;
}

function syncSimWithParams(sim: LabV4Sim, params: LabParams): void {
  const next = toSimParams(params);
  if (sim.lastParamsKey !== next.lastParamsKey) {
    Object.assign(sim, next);
  }
}

function getPanelInnerRect(p: { x: number; y: number; w: number; h: number }) {
  const isCompactH = p.h < 148;
  const isUltraCompact = p.h < 120;
  const isNarrowW = p.w < 460;
  const pad = isCompactH ? (isUltraCompact ? 6 : 8) : isNarrowW ? 10 : 12;
  const headerH = isCompactH ? (isUltraCompact ? 19 : 22) : isNarrowW ? 30 : 34;
  const x = p.x + pad;
  const y = p.y + headerH;
  const w = Math.max(20, p.w - pad * 2);
  const h = Math.max(20, p.h - headerH - pad);
  return { x, y, w, h };
}

function getV4TrackBounds(left: { x: number; y: number; w: number; h: number }) {
  const isSideTrack = left.w >= 220 && left.h < 185;
  if (isSideTrack) {
    const sideW = clamp(Math.round(left.w * 0.38), 106, 138);
    const sideX = left.x + left.w - sideW;
    const trackX = sideX + 12;
    const trackW = Math.max(44, sideW - 24);
    const handleY = left.y + left.h - 14;
    return {
      isSideTrack: true,
      sideX,
      sideW,
      trackX,
      trackW,
      handleY,
      bounds: { x: sideX, y: left.y, w: sideW, h: left.h }
    };
  }
  const trackW = clamp(left.w - 48, 80, 260);
  const trackX = left.x + (left.w - trackW) * 0.5;
  const handleY = left.y + left.h - 14;
  return {
    isSideTrack: false,
    sideX: left.x,
    sideW: left.w,
    trackX,
    trackW,
    handleY,
    bounds: left
  };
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
      id: "intro-0-overview",
      kicker: "Big Picture",
      title: "Overview: Active EIG & World Eval",
      body: "Imagine stepping into a dark warehouse with a flashlight and facing a tall stack of crates hiding the aisle behind it. In this lab, you will explore how active robots choose their next camera viewpoint by maximizing **information gain**, how diffusion depth ensembles flag treacherous silhouette edges, and why closed-loop rollouts with paired bootstrap intervals catch policy failures that open-loop benchmarks miss.",
      callout: "Maximize ray-cast Expected Information Gain around occluders, inspect diffusion depth edge variance, and test closed-loop policy rank reversal with bootstrap CIs.",
      camera: { scale: 1.03 }
    },
    {
      id: "intro-1",
      kicker: "Active Perception",
      title: "Choosing Camera Views by Information Gain",
      body: "To plan where to look next, a robot stores an **occupancy belief map** where every unexplored cell starts at a `50/50` toss-up ($p_i = 0.5$). We score each cell's uncertainty with binary **Shannon entropy**, $H(p) = -p\\log_2 p - (1-p)\\log_2(1-p)$ ([Lab M.1](#lab=bayes-decision-kl-divergence)). Quick gut check: an unexplored `50/50` cell holds `1.0` full bit of uncertainty, whereas a known wall ($p = 1$) or known empty cell ($p = 0$) holds `0.0` bits. **Expected Information Gain (EIG)** grades each camera angle $\\theta$ by summing how many bits its unobstructed rays $\\mathcal{R}(\\theta)$ will erase: $\\text{EIG}(\\theta) = \\sum_{i \\in \\mathcal{R}(\\theta)} [H(p_i) - H(p_i^{\\text{obs}})]$.\n\nOn the left $12 \\times 12$ belief map, a dark slate wall blocks the blue camera cone from `24` amber unknown cells behind it. On the right panel, the blue curve plots EIG in bits across orbital angles, marking the current blocked pose (`0` deg, `0.0` bits) with a red dot and the best viewpoint (`100` deg, `12.6` bits) with a green dot. Next, we orbit around the wall to watch information gain surge.",
      callout: "Expected Information Gain scores each pose $\\theta$ by the total Shannon entropy bits $\\sum_{i \\in \\mathcal{R}(\\theta)} [H(p_i) - H(p_i^{\\text{obs}})]$ erased by its rays.",
      presetPatch: { view: "eig", camAngleDeg: 0, numRays: 18 }
    },
    {
      id: "intro-2",
      kicker: "Belief Mapping",
      title: "Clearing Unknown Cells Behind Obstacles",
      body: "Slide 1 parked the camera at `0` degrees staring straight into solid concrete. Every viewing ray ended on already-known wall ($H(1) = 0$), pinning EIG dead at `0.0` bits. Glancing sideways at `10` to `20` degrees clipped only the edge (`0.6` to `1.8` bits). Now we orbit to `180` degrees behind the obstacle with `24` rays, opening direct line of sight into the `24` amber unknown cells.\n\nWatch both panels respond: EIG jumps to `10.8` bits at `180` degrees and peaks at `12.6` bits near `100` degrees where rays sweep across the longest unobstructed diagonal of hidden cells. Unlike passive Bird's-Eye-View mapping in [Lab V.3](#lab=lidar-sparse-conv-bev-occupancy-fusion), **active Next-Best-View (NBV) perception** invests robot motion to shrink map uncertainty before committing to a path. Because real travel costs time and battery, physical robots discount gain by path length: $\\text{EIG}(\\theta)\\exp(-\\lambda d_{\\text{path}})$. Next, we measure uncertainty inside a single camera frame.",
      callout: "An occluded camera gains near-zero bits until orbiting around the barrier exposes unexplored $p = 0.5$ cells directly.",
      presetPatch: { view: "eig", camAngleDeg: 180, numRays: 24 }
    },
    {
      id: "intro-3",
      kicker: "Diffusion Depth",
      title: "Generative Depth Ensembles Flag Occlusion Edges",
      body: "Slides 1 and 2 mapped unknown cells behind walls, yet even visible pixels carry depth ambiguity right on sharp object silhouettes. Try a naive deterministic depth regressor trained with MSE loss: on a `50/50` edge between a `2.0 m` ledge and a `6.5 m` wall, squared error averages them into blurry `4.25 m` \"flying pixels\" hovering in empty air (a **loss-objective averaging artifact**).\n\nBuilding on score SDEs ([Lab D.3](#lab=score-sdes-probability-flow-cfg-dit)), generative depth models like **Marigold** draw $S = 6$ independent reverse-diffusion depth curves $d_s(x)$ from one RGB photo and track their **epistemic standard deviation**: $\\sigma(x) = \\sqrt{\\frac{1}{S-1}\\sum_{s=1}^S (d_s(x) - \\bar{d}(x))^2}$. Quick gut check: where all six draws agree on a flat wall, $\\sigma(x)$ stays tiny; where draws split across a sharp edge, $\\sigma(x)$ spikes immediately.\n\nOn the left panel in **World Eval** view, six orange and green sample curves trace a sharp red ground-truth step from `2.0 m` to `6.5 m`, wrapped by a shaded blue $\\pm 1\\sigma$ band. Samples agree closely along flat walls ($\\sigma \\approx 0.61$ m here) yet split bimodally across the occlusion step (`x = 9..11`, peaking past `2.5 m`), giving planners an automatic collision-margin signal at the cost of $S\\times$ sampling compute. Next, we see why ranking robot policies requires closed-loop rollouts.",
      callout: "Multi-sample diffusion depth spread $\\sigma(x)$ flags bimodal occlusion edges automatically instead of blurring them into mid-air.",
      presetPatch: { view: "eval", diffusionNoiseScale: 0.8, rolloutHorizon: 6, numEvalSeeds: 12 }
    },
    {
      id: "intro-4",
      kicker: "Closed-Loop Eval",
      title: "Why Open-Loop Benchmarks Reverse Policy Rankings",
      body: "Slides 1 through 3 built active perception and calibrated depth uncertainty. Now we benchmark competing policies inside learned world models ([Lab 4.3](#lab=world-models-jepa-mpc)) under real sensor noise ([Lab 4.8](#lab=sensor-physics-sim-to-real)). **Open-loop replay** resets the simulator to ground truth after every single tick, creating a **benchmark evaluation artifact** that hides compounding covariate shift whenever a policy must live with its own mistakes.\n\nIn **closed-loop rollouts**, survival across horizon $H$ decays multiplicatively as $R_{\\text{closed}}(H) \\approx R_0 (1 - e)^H$, where $e$ is the per-step drift rate. Quick gut check: at $H = 1$, a tiny difference in $e$ barely shows; by $H = 18$, compounding magnifies small drift gaps exponentially.\n\nOn the right bar chart, faded open-loop bars crown Policy A (`A-Op = 0.94`) over Policy B (`B-Op = 0.86`). Because Policy A suffers steeper per-step drift ($e_A = 0.085$ vs $e_B = 0.032$), solid closed-loop bars flip the winner by horizon $H = 6$ (`0.51` vs `0.67`), and at $H = 18$ Policy B dominates (`0.44` vs `0.15`). Next, we make sure observed policy gaps are statistically real rather than lucky random seeds.",
      callout: "Because closed-loop survival scales as $(1 - e)^H$, open-loop replay masks compounding drift and can crown the wrong policy.",
      presetPatch: { view: "eval", diffusionNoiseScale: 0.45, rolloutHorizon: 18, numEvalSeeds: 12 }
    },
    {
      id: "intro-5",
      kicker: "Statistical Rigor",
      title: "Paired Bootstrap Confidence Intervals",
      body: "Slide 4 showed that closed-loop rollouts expose rank reversal hidden by open-loop replay. Yet noisy rollouts can still fool you if you test only a handful of random seeds. **Paired bootstrap resampling** runs both policies from the exact same $M$ starting scenes, records each paired gap $\\Delta_i = R_i^{(B)} - R_i^{(A)}$, and resamples those $M$ gaps with replacement `200` times to build a nonparametric **95% confidence interval** whose width shrinks as $\\text{SE}(\\bar{\\Delta}) \\propto 1/\\sqrt{M}$.\n\nWhy pair identical starting scenes? Hard rooms hurt both policies together, so subtracting paired scores cancels shared task-difficulty variance ($-2\\,\\text{Cov}(R^{(A)}, R^{(B)})$) and isolates genuine policy skill. Quick gut check: quadrupling seed count $M$ cuts interval width in half. Tiny seed budgets leave wide intervals that risk straddling `0`, making a lead indistinguishable from luck at the `0.05` significance level. Raising trials to `32` paired seeds at $H = 18$ tightens the 95% interval on the right panel to `[0.26, 0.31]`, strictly above zero. Next, you will test active EIG, diffusion edge spread, and closed-loop rank reversal directly.",
      callout: "Paired evaluation cancels shared task variance while larger seed budgets narrow bootstrap intervals as $1/\\sqrt{M}$.",
      presetPatch: { view: "eval", diffusionNoiseScale: 0.45, rolloutHorizon: 18, numEvalSeeds: 32 }
    }
  ],

  steps: [
    {
      id: "step-1",
      title: "Falsify Ray-Density-Only Exploration Behind a Wall",
      body: "Slides 1 and 2 modeled Expected Information Gain $\\text{EIG}(\\theta) = \\sum_{i \\in \\mathcal{R}(\\theta)} [H(p_i) - H(p_i^{\\text{obs}})]$ on the $12 \\times 12$ occupancy map. At the starting `20`-degree pose with `18` rays, almost every ray strikes the dark slate occluder wall before reaching the `24` amber unknown cells ($p = 0.5$, $H = 1.0$ bit), leaving EIG stuck at `1.8` bits compared to the green optimum dot (`12.6` bits) on the right curve.\n\nA robotics intern notices the sparse ray fan and proposes simply doubling `Ray Count` from `18` to `36` at the same `20`-degree pose to reveal the hidden pocket without moving the robot. Test that proposal in the Active EIG view and find a viewpoint regime that actually penetrates the hidden amber pocket behind the wall.",
      tryPrompt: "Falsify the ray-density-only proposal in the Active EIG view by reaching a camera viewpoint where rays shine directly into the hidden amber pocket behind the wall.",
      presetPatch: { view: "eig", camAngleDeg: 20, numRays: 18 },
      visibleControls: ["view", "camAngleDeg", "numRays"],
      focusHandles: ["sim-handle"],
      takeaway: "Adding rays at an occluded pose cannot see through a wall; orbiting into an unoccluded rear arc maximizes erased occupancy entropy.",
      whyExplanation: "You just refuted the ray-density-only proposal and demonstrated why Next-Best-View planning requires physical viewpoint motion. At `20` degrees, the opaque wall terminates rays regardless of whether you cast `18` or `36` beams, leaving almost all `24` hidden cells locked at $H(0.5) = 1.0$ bit. Moving into the unoccluded rear arc (`100` to `250` degrees) gives rays direct line of sight across the amber pocket, dropping cell entropy from $H(0.5) = 1.0$ bit to $H(0.08) \\approx 0.40$ bits and lifting EIG into the `10` to `12.6`-bit range. The tradeoff on real robots is weighing those gained bits against travel distance and odometry drift.",
      goal: {
        prompt: "Falsify the ray-density-only proposal by moving into an unoccluded viewpoint behind the wall where rays clear the amber pocket directly.",
        hint: "If an opaque wall stops every beam cast from `20` degrees, can casting more rays at `20` degrees see behind it, or which orbital angle arc has unobstructed line of sight to the amber pocket?",
        check: (sim: LabV4Sim) => sim.view === "eig" && sim.camAngleDeg >= 100 && sim.camAngleDeg <= 250,
        progressText: (sim: LabV4Sim) => `Angle = ${sim.camAngleDeg} deg`
      },
      formalization: {
        label: "Expected Information Gain",
        formula: "\\text{EIG}(\\theta) = \\sum_{i \\in \\mathcal{R}(\\theta)} \\left[ H(p_i) - H(p_i^{\\text{obs}}) \\right]",
        citations: ["bishop2006prml"]
      },
      microCheck: {
        question: "Two candidate viewpoints both cast `24` unobstructed rays. View A sweeps across `20` already-mapped concrete cells (`p = 0.99`), while View B sweeps across `10` unexplored cells (`p = 0.50`) and `10` known free cells (`p = 0.01`). Why does View B score dramatically higher EIG despite seeing fewer occupied wall cells?",
        options: [
          "Occupied cells (`p = 0.99`) contribute negative Shannon entropy to the sum.",
          "EIG sums entropy *reduction*: already-known cells (`p = 0.99` or `0.01`) have $H(p) \\approx 0.08$ bits left to lose, whereas each unexplored cell at `p = 0.50` holds `1.00` full bit available to erase.",
          "View B multiplies its score by the total ray length before hitting a wall.",
          "Concrete walls block binary entropy from being defined on occupied cells."
        ],
        correctIndex: 1,
        hint: "How much binary Shannon entropy $H(p)$ remains to be erased in a known cell ($H(0.99) = H(0.01) \\approx 0.08$ bits) compared to an unexplored cell ($H(0.50) = 1.00$ bit)?",
        explanation: "Expected Information Gain depends on how much uncertainty *disappears*, not on whether a cell is occupied or empty. Known wall cells (`p = 0.99`) are already nearly certain, whereas unexplored cells (`p = 0.50`) release the largest entropy drop when observed."
      }
    },
    {
      id: "step-2",
      title: "Test Diffusion Depth Variance Across an Occlusion Step",
      body: "Step 1 planned where to move a camera next; now in the **World Eval** view, the left panel displays six stochastic reverse-diffusion depth trajectories (orange and green curves) over a sharp red ground-truth jump from a `2.0 m` foreground ledge to a `6.5 m` background wall, wrapped by the shaded blue $\\pm 1\\sigma(x)$ epistemic ribbon.\n\nAt the calm starting noise scale (`0.30`), wall spread sits at `0.23 m` while edge spread already sits at `2.13 m`. A colleague argues that varying stochastic sampling noise merely adds small uniform jitter everywhere without swelling edge spread past `2.5 m`. Test that claim in World Eval view by pushing the ensemble into a high-variance sampling regime and comparing wall versus edge spread.",
      tryPrompt: "Test the uniform-jitter claim in the World Eval view by reaching a high-variance sampling regime where bimodal edge disagreement swells prominently across the occlusion step.",
      presetPatch: { view: "eval", diffusionNoiseScale: 0.3, rolloutHorizon: 12, numEvalSeeds: 12 },
      bridgePages: [
        {
          id: "bridge-2",
          kicker: "Epistemic Uncertainty",
          title: "Why Ensembles Disagree at Occlusion Steps",
          body: "Step 1 showed how active viewpoint selection moves a robot around barriers to resolve occluded map cells. Even within a single visible frame, however, planners must distinguish reliable flat surfaces from ambiguous depth silhouettes. A deterministic MSE depth predictor hides that ambiguity by outputting the conditional mean hovering in mid-air between foreground and background.\n\nIn the **World Eval** view, a **latent diffusion depth ensemble** draws $S = 6$ independent denoising trajectories over a `2.0 m` to `6.5 m` depth jump and tracks empirical spread $\\sigma(x)$. Next, you will test how stochastic sampling scale affects ensemble disagreement along smooth walls versus sharp occlusion edges.",
          callout: "Ensemble spread $\\sigma(x)$ exposes sharp depth discontinuities before a robot planner collides with thin silhouettes."
        }
      ],
      visibleControls: ["view", "diffusionNoiseScale", "rolloutHorizon"],
      focusHandles: ["sim-handle"],
      takeaway: "Latent diffusion depth ensembles concentrate epistemic standard deviation sharply at bimodal occlusion boundaries while keeping individual draws crisp.",
      whyExplanation: "You just observed how stochastic generative perception encodes spatial uncertainty across depth discontinuities. Along flat wall interiors (`x < 9` or `x > 11`), every denoising seed follows a single unimodal surface cue, so raising sampling noise to `>= 0.75` increases wall spread moderately (`~0.6 m`). Right on the occlusion jump (`x = 9..11`), stochastic perturbations tip independent trajectories onto either the `2.0 m` ledge or `6.5 m` wall, expanding $\\sigma(x)$ prominently past `2.5 m`. The practical tradeoff is inference latency: drawing $S$ samples multiplies denoising FLOPs by $S$ unless batched or distilled to few-step flow matching.",
      goal: {
        prompt: "Reach a high-variance diffusion sampling regime where bimodal ensemble spread swells prominently across the `2.0 m` to `6.5 m` occlusion step.",
        hint: "In $\\sigma(x) = \\sqrt{\\frac{1}{S-1}\\sum_s (d_s(x) - \\bar{d}(x))^2}$, which parameter amplifies per-trajectory stochasticity across the six denoising runs?",
        check: (sim: LabV4Sim) => sim.view === "eval" && sim.diffusionNoiseScale >= 0.75,
        progressText: (sim: LabV4Sim) => `Diffusion Noise = ${sim.diffusionNoiseScale.toFixed(2)}`
      },
      formalization: {
        label: "Empirical Depth Uncertainty",
        formula: "\\sigma(x) = \\sqrt{\\frac{1}{S - 1} \\sum_{s=1}^{S} \\left(d_s(x) - \\bar{d}(x)\\right)^2}",
        citations: ["ke2024marigold"]
      },
      microCheck: {
        question: "At an occlusion boundary where true depth is `2.0 m` with `50%` posterior probability and `6.5 m` with `50%` probability, compare what a deterministic MSE predictor outputs versus a `6`-sample latent diffusion ensemble.",
        options: [
          "The MSE predictor outputs `2.0 m`, while the diffusion ensemble outputs `4.25 m` on every sample.",
          "The MSE predictor outputs the conditional mean `4.25 m` (a mid-air flying-pixel artifact), whereas each diffusion draw lands near `2.0 m` or `6.5 m` and flags high spread $\\sigma \\approx 2.25\\text{ m}$.",
          "Both models output `4.25 m`, because diffusion sampling always minimizes pixelwise MSE.",
          "The diffusion ensemble deletes edge pixels whose variance exceeds `1.0 m`."
        ],
        correctIndex: 1,
        hint: "What single value $d$ minimizes $\\frac{1}{2}(d - 2.0)^2 + \\frac{1}{2}(d - 6.5)^2$, versus drawing independent samples from that bimodal posterior?",
        explanation: "Minimizing squared error over a 50/50 bimodal edge forces the conditional mean $(2.0 + 6.5)/2 = 4.25\\text{ m}$ in empty mid-air. Generative diffusion samples from the distribution itself, keeping individual depth maps sharp while $\\sigma(x)$ warns the planner."
      }
    },
    {
      id: "step-3",
      title: "Certify Closed-Loop Rank Reversal Statistically",
      body: "Step 2 inspected single-frame depth uncertainty; now focus on the right policy evaluation chart in **World Eval** view. Faded bars show open-loop single-step accuracy (`A-Op = 0.94` beating `B-Op = 0.86`, a benchmark reset artifact), while solid bars show closed-loop rollouts (`A-Cl` vs `B-Cl`). At this starting short horizon (`H = 6`) and small paired trial budget (`8` seeds), Policy B's closed-loop edge (`0.67` vs `0.51`) carries a wide bootstrap confidence interval.\n\nA benchmark author dismisses Policy B's closed-loop lead as a short-horizon fluke driven by `8` lucky seeds, insisting Policy A will catch up over longer rollouts and more trials. Falsify that claim in World Eval view by certifying severe long-horizon closed-loop rank reversal with a tightly narrowed 95% paired bootstrap confidence interval.",
      tryPrompt: "Falsify the benchmark author's claim in the World Eval view by certifying severe long-horizon closed-loop rank reversal with a tightly narrowed 95% bootstrap confidence interval.",
      presetPatch: { view: "eval", diffusionNoiseScale: 0.45, rolloutHorizon: 6, numEvalSeeds: 8 },
      bridgePages: [
        {
          id: "bridge-3",
          kicker: "Evaluation Rigor",
          title: "Open-Loop Wins Can Lose in Closed Loop",
          body: "Step 2 measured single-frame perceptual spread at tricky edges. Now we evaluate full policies inside learned world models. **Open-loop replay** resets the state to ground truth every tick, masking which policy silently drifts out of distribution.\n\n**Closed-loop rollouts** feed predicted states back into subsequent actions so per-step error rates compound as $(1 - e)^H$, while **paired bootstrap 95% confidence intervals** over $M$ shared initial states separate genuine skill gaps from random seed variance. Next, you will test whether Policy B's closed-loop advantage is a small-seed fluke or a statistically decisive long-horizon reversal.",
          callout: "Rank embodied world-model policies using long closed-loop rollouts and paired bootstrap confidence intervals."
        }
      ],
      visibleControls: ["view", "rolloutHorizon", "numEvalSeeds"],
      focusHandles: ["sim-handle"],
      takeaway: "Long closed-loop horizons expose exponential compounding rank reversal while larger paired seed budgets shrink bootstrap CI width as $1/\\sqrt{M}$.",
      whyExplanation: "You just refuted the fluke claim and certified statistically decisive closed-loop rank reversal. Because survival decays as $(1 - e)^H$, extending rollout horizon to $H \\ge 18$ compounds Policy A's higher drift rate ($e_A = 0.085$ vs $e_B = 0.032$) exponentially, turning its open-loop win (`0.94` vs `0.86`) into a heavy closed-loop loss (`~0.15` to `0.17` vs `~0.44` to `0.46`). Meanwhile, scaling paired evaluation seeds to $M \\ge 30$ cuts standard error by roughly $2\\times$ ($1/\\sqrt{M}$) while cancelling shared scene difficulty, locking the 95% CI tightly above zero. The compute tradeoff is running $2M$ full long-horizon rollouts rather than cheap single-step replays.",
      goal: {
        prompt: "Certify severe long-horizon closed-loop rank reversal with a tightly narrowed 95% paired bootstrap confidence interval.",
        hint: "How does $(1 - e)^H$ widen the gap between $e_A = 0.085$ and $e_B = 0.032$ as horizon $H$ grows, and how does bootstrap interval width scale with paired seed count $M$?",
        check: (sim: LabV4Sim) => sim.view === "eval" && sim.rolloutHorizon >= 18 && sim.numEvalSeeds >= 30,
        progressText: (sim: LabV4Sim) => `Horizon = ${sim.rolloutHorizon}, Seeds = ${sim.numEvalSeeds}`
      },
      formalization: {
        label: "Paired Bootstrap Difference",
        formula: "\\Delta^*_b = \\frac{1}{M} \\sum_{i=1}^{M} \\left(R^{(B)}_{\\pi_b(i)} - R^{(A)}_{\\pi_b(i)}\\right)",
        citations: ["bishop2006prml"]
      },
      microCheck: {
        question: "Two engineers each budget `20` rollouts per policy. Engineer 1 evaluates Policy A and Policy B on the *same* `20` initial room layouts (paired), while Engineer 2 uses `20` independent random layouts for A and `20` different layouts for B (unpaired). Why does Engineer 1 get a much narrower 95% confidence interval for the mean gap $\\bar{\\Delta}$?",
        options: [
          "Pairing doubles the effective sample size from `20` to `40` independent rooms.",
          "Because hard rooms hurt both policies together ($\\text{Cov}(R^{(A)}, R^{(B)}) > 0$), subtracting paired scores cancels shared room-difficulty variance via $\\text{Var}(R^{(B)} - R^{(A)}) = \\text{Var}(R^{(B)}) + \\text{Var}(R^{(A)}) - 2\\,\\text{Cov}(R^{(B)}, R^{(A)})$.",
          "Unpaired rollouts cannot be resampled with replacement in a nonparametric bootstrap.",
          "Pairing eliminates compounding drift $(1 - e)^H$ across long horizons."
        ],
        correctIndex: 1,
        hint: "How does $\\text{Var}(B - A) = \\text{Var}(B) + \\text{Var}(A) - 2\\,\\text{Cov}(B, A)$ behave when $A$ and $B$ share strong positive covariance versus zero covariance?",
        explanation: "Easy and hard initial scenes push both policies in the same direction, giving positive covariance. Pairing subtracts out that shared task difficulty ($-2\\,\\text{Cov}$), yielding a far tighter confidence interval for the same rollout compute."
      }
    }
  ],

  masteryQuiz: [
    {
      id: "q1",
      title: "Submodular Diminishing Returns in Multi-View NBV",
      question: "A mobile robot selects a sequence of two camera views around a crate. View 1 from `100` degrees clears `12.6` bits of occupancy entropy across the hidden pocket; View 2 from `140` degrees overlaps `80%` of the same cells already seen by View 1. What does submodularity predict about the marginal EIG of adding View 2 after View 1?",
      options: [
        "View 2 gains the exact same `12.6` bits again because its rays still intersect the pocket.",
        "View 2 gains more than `12.6` bits because two views double the focal length.",
        "View 2 yields much smaller marginal EIG than viewing alone, because cells already observed by View 1 dropped near $H \\approx 0$ and cannot release `1` bit twice.",
        "View 2 produces negative EIG because overlapping rays double-count entropy."
      ],
      correctIndex: 2,
      hint: "Once View 1 reduces an unknown cell from $p = 0.50$ ($H = 1.0$ bit) down to $p = 0.08$ ($H \\approx 0.40$ bits), how much entropy remains for View 2 to erase?",
      explanation: "Total entropy reduction over a set of views is monotone submodular: each cell's uncertainty can only be erased once, so overlapping viewpoints yield diminishing marginal information gain."
    },
    {
      id: "q2",
      title: "Separating Epistemic Edge Spread from Sensor Noise",
      question: "A robot planner inspects a Marigold diffusion depth ensemble ($S = 6$ draws) and sees $\\sigma(x) = 0.15\\text{ m}$ on a smooth tabletop but $\\sigma(x) = 2.40\\text{ m}$ along the tabletop's front edge overlooking a distant floor. How should the motion planner interpret that `16x` jump in $\\sigma(x)$?",
      options: [
        "Independent denoising trajectories split bimodally between foreground table and background floor across the occlusion discontinuity, signaling the planner to inflate clearance margins or take an active view there.",
        "The camera lens is out of focus exclusively along a 3-pixel vertical strip.",
        "The tabletop surface is physically vibrating by `2.40 m` between consecutive frames.",
        "The diffusion model diverged numerically and all tabletop depth values must be discarded."
      ],
      correctIndex: 0,
      hint: "Why do independent reverse-diffusion seeds agree on smooth interiors yet diverge across a sharp foreground-background jump?",
      explanation: "On flat surfaces, visual cues constrain every seed tightly; at sharp occlusion steps, stochastic denoising tips samples onto either the near or far surface, producing a sharp epistemic spike that warns planners of edge ambiguity."
    },
    {
      id: "q3",
      title: "Quantitative Horizon Crossover for Rank Reversal",
      question: "Policy A starts stronger open-loop ($R_{0,A} = 0.94$) with per-step drift $e_A = 0.085$, while Policy B starts lower ($R_{0,B} = 0.86$) with lower drift $e_B = 0.032$. Using $R(H) = R_0(1 - e)^H$, why does Policy B overtake Policy A around $H = 2$ to $6$ steps and crush it at $H = 18$?",
      options: [
        "Because open-loop baseline $R_0$ gets squared at every closed-loop step.",
        "Because Policy B's per-step survival ratio $(1 - 0.032)/(1 - 0.085) \\approx 1.058$ compounds multiplicatively as $1.058^H$, overcoming the initial $0.94/0.86 \\approx 1.093$ gap after just `2` steps and growing to $2.75\\times$ by $H = 18$.",
        "Because bootstrap resampling systematically penalizes policies whose open-loop score exceeds `0.90`.",
        "Because closed-loop rollouts add a constant linear penalty $0.085 \\cdot H$ to Policy A only."
      ],
      correctIndex: 1,
      hint: "How does the ratio $(R_{0,B}/R_{0,A}) \\cdot ((1 - e_B)/(1 - e_A))^H$ evolve as horizon $H$ increases from `1` to `18`?",
      explanation: "Each closed-loop step multiplies Policy B's relative advantage by $(1 - 0.032)/(1 - 0.085) \\approx 1.058$. Just two steps ($1.058^2 \\approx 1.12 > 1.093$) reverse the ranking, and by $H = 18$ Policy B leads by more than $2.5\\times$."
    },
    {
      id: "q4",
      title: "Bootstrap Resamples vs Independent Seeds",
      question: "A benchmark evaluates `8` paired seeds and reports a wide 95% bootstrap confidence interval of `[-0.04, +0.24]`. A teammate proposes increasing bootstrap resamples from `B = 200` to `B = 20,000` on the same `8` seeds to cut the interval width in half. What is wrong with their plan, and what actually halves the width?",
      options: [
        "Increasing `B` to `20,000` works, because CI width shrinks as $1/\\sqrt{B}$.",
        "Doubling seeds to `16` halves CI width because standard error scales as $1/M$.",
        "Dropping the worst `2` seeds halves CI width without biasing the estimator.",
        "More bootstrap draws `B` only reduce Monte Carlo resampling jitter on the same `8` data points; halving true CI width requires quadrupling independent paired seeds to $M = 32$ since $\\text{SE} \\propto 1/\\sqrt{M}$."
      ],
      correctIndex: 3,
      hint: "Can resampling the same `8` numbers `20,000` times create new independent information, and how does $\\text{SE}(\\bar{\\Delta})$ depend on $M$?",
      explanation: "Bootstrap replicates `B` approximate the sampling distribution of the existing $M = 8$ observations; they cannot shrink true sampling variance. Because standard error scales as $1/\\sqrt{M}$, cutting CI width in half requires $4\\times$ as many independent paired seeds (`32`)."
    },
    {
      id: "q5",
      title: "Interpreting a Confidence Interval Straddling Zero",
      question: "After `12` paired closed-loop rollouts, Policy B beats Policy A by `+0.08` on average with a 95% paired bootstrap confidence interval of `[-0.03, +0.19]`. A team lead wants to ship Policy B immediately because its mean score is higher. What is the rigorous statistical verdict?",
      options: [
        "Ship immediately: any positive mean gap above `+0.05` proves superiority at the `0.05` significance level.",
        "Do not claim a statistically significant win yet: because `0.00` lies inside `[-0.03, +0.19]`, the `+0.08` lead cannot be separated from finite-seed noise at the `95%` confidence level without more paired seeds.",
        "Reject Policy B permanently: a CI containing zero mathematically proves both policies are identical.",
        "Switch back to open-loop replay because closed-loop intervals always contain zero."
      ],
      correctIndex: 1,
      hint: "If `0.00` (and even `-0.02`) lies inside the 95% confidence interval, is a zero or slightly negative true difference still compatible with the data?",
      explanation: "A 95% CI spanning `[-0.03, +0.19]` means the observed data remain consistent with zero improvement (or a small regression). Rigorous evaluation requires collecting more paired rollouts until the lower bound $Q_{0.025}$ clears `0`."
    }
  ],

  diveDeeper: [
    {
      id: "dd-intro-1",
      slideIds: ["intro-0-overview", "intro-1"],
      title: "Bayesian Experimental Design and Ray-Cast Mutual Information",
      category: "theory",
      markdown: "In Bayesian optimal experimental design (Bishop, 2006), the expected utility of sensing from pose $\\theta$ is the mutual information $I(M; z \\mid \\theta) = H(M) - \\mathbb{E}_{z \\mid \\theta}[H(M \\mid z)]$ between the unknown occupancy map $M$ and future sensor return $z$. Under a factored Bernoulli grid prior, mutual information decomposes additively over cells intersected by unobstructed viewing rays $\\mathcal{R}(\\theta)$, weighting unexplored cells ($p_i = 0.5, H = 1$ bit) maximally while assigning zero gain to known wall or free cells ($p_i \\in \\{0, 1\\}$).",
      formula: "H(p) = -p\\log_2 p - (1 - p)\\log_2(1 - p), \\qquad \\text{EIG}(\\theta) = \\sum_{i \\in \\mathcal{R}(\\theta)} \\left[H(p_i) - \\mathbb{E}_{z}\\!\\left[H(p_i \\mid z)\\right]\\right]",
      citations: ["bishop2006prml"]
    },
    {
      id: "dd-intro-2",
      slideId: "intro-2",
      title: "Next-Best-View Utility: Balancing Information Gain Against Motion Cost",
      category: "systems",
      markdown: "Greedy Next-Best-View (NBV) planners rarely optimize raw EIG alone on physical mobile robots, because orbiting `180` degrees around a wide aisle burns battery, slows task completion, and accumulates wheel/VIO odometry drift. Practical active perception maximizes information rate $\\text{EIG}(\\theta) / (c_0 + t_{\\text{travel}})$ or exponentially discounted utility $\\text{EIG}(\\theta)\\exp(-\\lambda d_{\\text{path}})$, coupling ray-cast information theory directly with collision-free motion planning.",
      formula: "\\theta^* = \\arg\\max_{\\theta} \\, \\text{EIG}(\\theta)\\,\\exp\\!\\left(-\\lambda \\, d_{\\text{path}}(\\theta_{\\text{cur}}, \\theta)\\right)",
      citations: ["bishop2006prml"]
    },
    {
      id: "dd-intro-3",
      slideId: "intro-3",
      title: "Marigold Latent Diffusion for Monocular Depth and Ensembles",
      category: "architecture",
      markdown: "Ke et al. (2024) repurpose a pretrained Stable Diffusion latent U-Net (DDPM/score SDE) for affine-invariant monocular depth by concatenating encoded RGB image latents with noisy depth latents during fine-tuning on clean synthetic depth. Because latent diffusion models the full conditional density $p(d \\mid I)$ rather than a unimodal point mean, running $S$ reverse-diffusion trajectories from distinct Gaussian seeds yields both a sharp consensus median map and an empirical epistemic spread $\\sigma(x)$ that peaks cleanly on occlusion boundaries.",
      formula: "d_s = \\mathcal{D}\\!\\left(\\text{ReverseSDE}(z_T^{(s)},\\, \\mathcal{E}(I))\\right), \\qquad \\hat{\\sigma}(x) = \\sqrt{\\frac{1}{S-1}\\sum_{s=1}^{S}(d_s(x) - \\bar{d}(x))^2}",
      citations: ["ke2024marigold", "song2021", "ho2020"]
    },
    {
      id: "dd-intro-4",
      slideId: "intro-4",
      title: "Covariate Shift and Exponential Compounding in Closed-Loop Rollouts",
      category: "theory",
      markdown: "Open-loop replay evaluates single-step accuracy on expert trajectories $s_t \\sim d^{\\pi^*}$, whereas closed-loop execution feeds predicted actions back into dynamics so states shift onto $s_t \\sim d^{\\hat{\\pi}}$ (echoing DAgger's $O(H^2 \\epsilon)$ compounding regret). When per-step failure rate $e$ acts multiplicatively, closed-loop survival decays as $R_0(1 - e)^H \\approx R_0 \\exp(-e H)$. Consequently, a policy with slightly worse open-loop accuracy but lower drift rate $e_B < e_A$ overtakes once $H > \\ln(R_{0,A}/R_{0,B}) / \\ln((1 - e_B)/(1 - e_A))$.",
      formula: "R_{\\text{closed}}(H) \\approx R_0 \\,(1 - e)^H, \\qquad \\frac{R_{\\text{closed}}^{(B)}(H)}{R_{\\text{closed}}^{(A)}(H)} \\approx \\left(\\frac{1 - e_B}{1 - e_A}\\right)^H",
      citations: ["ha2018", "hafner2023dreamerv3"]
    },
    {
      id: "dd-intro-5",
      slideId: "intro-5",
      title: "Nonparametric Paired Bootstrap and Variance Reduction",
      category: "theory",
      markdown: "Given $M$ paired rollout gaps $\\Delta_i = R_i^{(B)} - R_i^{(A)}$ evaluated on identical initial states, nonparametric percentile bootstrapping draws $B$ resamples of size $M$ with replacement and takes the `2.5`th and `97.5`th replicate percentiles without assuming Gaussian returns (important for bounded `[0, 1]` success rates). Pairing reduces variance by $-2\\,\\text{Cov}(R^{(A)}, R^{(B)})/M$, dramatically cutting the rollout budget needed to separate competing policies compared to unpaired testing.",
      formula: "\\text{Var}(\\bar{\\Delta}) = \\frac{\\text{Var}(R^{(B)}) + \\text{Var}(R^{(A)}) - 2\\,\\text{Cov}(R^{(B)}, R^{(A)})}{M}",
      citations: ["bishop2006prml"]
    },
    {
      id: "dd-step-1",
      slideId: "step-1",
      title: "Ray-Casting Submodularity and Multi-View Diminishing Returns",
      category: "theory",
      markdown: "In multi-step Next-Best-View planning, total information gain $F(S) = H(M) - H(M \\mid z_S)$ over a set of camera poses $S$ is monotone submodular whenever sensor observations are conditionally independent given the map: adding a viewpoint behind an obstacle yields large initial gain, whereas overlapping follow-up views yield diminishing marginal bits. By Nemhauser-Wolsey-Fisher's theorem, greedy NBV selection guarantees at least $(1 - 1/e) \\approx 63.2\\%$ of the NP-hard globally optimal multi-view horizon score.",
      formula: "F(S \\cup \\{\\theta\\}) - F(S) \\ge F(T \\cup \\{\\theta\\}) - F(T) \\quad \\forall S \\subseteq T",
      citations: ["bishop2006prml"]
    },
    {
      id: "dd-bridge-2",
      slideId: "bridge-2",
      title: "Epistemic vs Aleatoric Uncertainty in Generative Depth Models",
      category: "architecture",
      markdown: "Deterministic heteroscedastic depth heads predict a single Gaussian mean and variance per pixel, conflating irreducible sensor noise (aleatoric uncertainty) with multimodal foreground-background discontinuities and model ignorance (epistemic uncertainty) while still predicting an impossible mean in empty mid-air. Latent diffusion depth ensembles represent full multimodal posteriors $p(d \\mid I)$ via sampling, preserving sharp depth hypotheses while letting risk-averse motion planners inflate safety margins strictly where $\\sigma(x)$ spikes.",
      formula: "p(d \\mid I) = \\int p(d \\mid z_0)\\,p_\\theta(z_0 \\mid I)\\,dz_0",
      citations: ["ke2024marigold", "peebles2023dit"]
    },
    {
      id: "dd-step-2",
      slideId: "step-2",
      title: "Compute-Uncertainty Tradeoff of Multi-Seed Diffusion Inference",
      category: "systems",
      markdown: "Running $S = 6$ to $10$ multi-step denoising trajectories multiplies inference FLOPs by $S \\cdot N_{\\text{steps}}$ unless batched across GPU streams, creating a severe latency hurdle for `30` Hz robotics. Production generative perception pipelines compress this overhead using 1-to-4-step DDIM or flow-matching distillation, running batched ensembles selectively on keyframes or cropped manipulation regions where thin-edge collision uncertainty is safety-critical.",
      formula: "\\text{Latency}_{\\text{ens}} \\approx \\frac{S \\cdot N_{\\text{steps}}}{\\text{BatchParallelism}} \\cdot t_{\\text{UNet}}",
      citations: ["ke2024marigold", "ho2020"]
    },
    {
      id: "dd-bridge-3",
      slideId: "bridge-3",
      title: "Why World-Model Evaluators Need Action-Conditioned Consistency",
      category: "systems",
      markdown: "Evaluating embodied policies inside a learned world model instead of physical hardware only avoids rank reversal if the world model faithfully preserves contact physics, occlusion, and out-of-distribution drift across long horizons. An overly optimistic world model that hallucinates recovery masks instability just like open-loop replay. Modern benchmarks therefore validate world-model evaluators via Spearman or Kendall rank correlation $\\rho_{\\text{rank}}$ between simulated closed-loop rankings and real-robot hardware rankings.",
      formula: "\\rho_{\\text{rank}} = \\text{Spearman}\\!\\left(R_{\\text{sim}}^{\\text{closed}}(\\pi_k),\\; R_{\\text{real}}^{\\text{closed}}(\\pi_k)\\right)",
      citations: ["hafner2023dreamerv3", "ha2018"]
    },
    {
      id: "dd-step-3",
      slideId: "step-3",
      title: "Stratified Paired Bootstrap, IQM, and Multiple-Comparison Discipline",
      category: "systems",
      markdown: "Across multi-task robotics suites spanning diverse rooms and objects, naive unstratified pooling can mask regressions on rare hard tasks. Stratified paired bootstrap resamples seeds within each task before aggregating (often via interquartile mean, IQM, to resist heavy-tailed outlier rollouts). Requiring the full 95% confidence interval lower bound $Q_{0.025} > 0$ (and adjusting thresholds when comparing many candidate checkpoints simultaneously) prevents shipping noisy regressions disguised as breakthroughs.",
      formula: "\\text{CI}_{0.95} = \\left[Q_{0.025}(\\{\\Delta_b^*\\}),\\; Q_{0.975}(\\{\\Delta_b^*\\})\\right], \\qquad \\text{Significant} \\iff Q_{0.025} > 0",
      citations: ["bishop2006prml", "ke2024marigold"]
    }
  ],

  getHandles: (safe: SafeRect, state: LabRenderState<LabV4Sim>): DragHandle[] => {
    syncSimWithParams(state.sim, state.params);
    const panels = computeResponsiveTwoPanels(safe, true, true);
    const leftInner = getPanelInnerRect(panels.left);
    const track = getV4TrackBounds(leftInner);
    const t =
      state.sim.view === "eig"
        ? clamp(state.sim.camAngleDeg / 350, 0, 1)
        : clamp((state.sim.diffusionNoiseScale - 0.05) / (1.0 - 0.05), 0, 1);
    return [
      {
        id: "sim-handle",
        x: track.trackX + t * track.trackW,
        y: track.handleY,
        radius: 9,
        label: state.sim.view === "eig" ? "drag angle" : "drag noise"
      }
    ];
  },

  onDrag: (handleId: string, pointer: PointerCtx, sim: LabV4Sim) => {
    if (handleId !== "sim-handle") return;
    const panels = computeResponsiveTwoPanels(pointer.safe, true, true);
    const leftInner = getPanelInnerRect(panels.left);
    const track = getV4TrackBounds(leftInner);
    const t = clamp((pointer.x - track.trackX) / Math.max(1, track.trackW), 0, 1);
    if (sim.view === "eig") {
      const nextAngle = clamp(Math.round((t * 350) / 10) * 10, 0, 350);
      sim.camAngleDeg = nextAngle;
      pointer.setParam?.("camAngleDeg", nextAngle);
    } else {
      const nextNoise = Math.round(clamp(0.05 + t * 0.95, 0.05, 1.0) * 20) / 20;
      sim.diffusionNoiseScale = nextNoise;
      pointer.setParam?.("diffusionNoiseScale", nextNoise);
    }
    sim.lastParamsKey = buildParamsKey(sim);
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

    const panels = computeResponsiveTwoPanels(safe, true, true);
    const left = drawPanelFrame(
      ctx,
      panels.left.x,
      panels.left.y,
      panels.left.w,
      panels.left.h,
      sim.view === "eig" ? "Belief Map & Camera FOV" : "Diffusion Depth Ensemble",
      undefined,
      PALETTE.blue
    );
    const right = drawPanelFrame(
      ctx,
      panels.right.x,
      panels.right.y,
      panels.right.w,
      panels.right.h,
      sim.view === "eig" ? "EIG vs Orbital Angle" : "Open vs Closed-Loop Policy",
      undefined,
      PALETTE.purple
    );

    const track = getV4TrackBounds(left);
    const isRightCompact = right.w < 260 || right.h < 130;

    // Left panel content clipped strictly inside left inner rect
    ctx.save();
    ctx.beginPath();
    ctx.rect(left.x, left.y, left.w, left.h);
    ctx.clip();
    ctx.textAlign = "left";
    ctx.textBaseline = "alphabetic";

    if (sim.view === "eig") {
      const mapN = 12;
      const gridAreaW = track.isSideTrack ? Math.max(40, track.sideX - left.x - 8) : Math.max(40, left.w - 12);
      const gridAreaH = track.isSideTrack ? Math.max(40, left.h - 4) : Math.max(40, left.h - 84);
      const cell = Math.max(4, Math.min(gridAreaW / mapN, gridAreaH / mapN));
      const gW = mapN * cell;
      const startX = left.x + (gridAreaW - gW) * 0.5;
      const startY = track.isSideTrack
        ? left.y + (left.h - gW) * 0.5
        : left.y + Math.max(2, (gridAreaH - gW) * 0.5);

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

      ctx.save();
      ctx.beginPath();
      ctx.rect(startX, startY, gW, gW);
      ctx.clip();

      ctx.fillStyle = "rgba(42, 120, 214, 0.25)";
      ctx.beginPath();
      ctx.moveTo(cx, cy);
      ctx.arc(cx, cy, cell * 4.2, lookAng - halfFov, lookAng + halfFov);
      ctx.closePath();
      ctx.fill();

      ctx.fillStyle = PALETTE.blue;
      ctx.beginPath();
      ctx.arc(cx, cy, Math.min(4.5, Math.max(2.8, cell * 0.35)), 0, Math.PI * 2);
      ctx.fill();
      ctx.restore();

      ctx.fillStyle = PALETTE.ink;
      ctx.font = "9px sans-serif";
      if (track.isSideTrack) {
        const sx = track.sideX + 6;
        if (left.h >= 76) ctx.fillText(`EIG: ${res.eigBits.toFixed(1)}b`, sx, left.y + 11);
        if (left.h >= 90) ctx.fillText(`Best: ${res.bestAngleDeg} deg`, sx, left.y + 23);
        if (left.h >= 106) ctx.fillText("Amber: Unknown", sx, left.y + 35);
      } else {
        ctx.fillText(
          `EIG ${res.eigBits.toFixed(1)}b | Best ${res.bestAngleDeg} deg | Amber=Unknown`,
          left.x + 6,
          left.y + left.h - 68
        );
      }
    } else {
      const gx = left.x + 6;
      const gy = left.y + 4;
      const gw = track.isSideTrack ? Math.max(60, track.sideX - left.x - 14) : Math.max(60, left.w - 12);
      const gh = track.isSideTrack ? Math.max(36, left.h - 8) : Math.max(40, left.h - 84);

      ctx.strokeStyle = PALETTE.line;
      ctx.lineWidth = 1;
      ctx.strokeRect(gx, gy, gw, gh);

      ctx.save();
      ctx.beginPath();
      ctx.rect(gx, gy, gw, gh);
      ctx.clip();

      ctx.fillStyle = "rgba(42, 120, 214, 0.22)";
      ctx.beginPath();
      for (let x = 0; x < 20; x++) {
        const px = gx + (x / 19) * gw;
        const pyTop = gy + gh - clamp((res.depthMean[x] + res.depthStd[x]) / 11.0, 0, 1) * gh;
        if (x === 0) ctx.moveTo(px, pyTop);
        else ctx.lineTo(px, pyTop);
      }
      for (let x = 19; x >= 0; x--) {
        const px = gx + (x / 19) * gw;
        const pyBot = gy + gh - clamp((res.depthMean[x] - res.depthStd[x]) / 11.0, 0, 1) * gh;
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
          const py = gy + gh - clamp(res.depthSamples[s][x] / 11.0, 0, 1) * gh;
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
        const py = gy + gh - clamp(res.depthTrue[x] / 11.0, 0, 1) * gh;
        if (x === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }
      ctx.stroke();
      ctx.restore();

      ctx.fillStyle = PALETTE.ink;
      ctx.font = "9px sans-serif";
      if (track.isSideTrack) {
        const sx = track.sideX + 6;
        if (left.h >= 76) ctx.fillText(`Noise: ${sim.diffusionNoiseScale.toFixed(2)}`, sx, left.y + 11);
        if (left.h >= 90) ctx.fillText("Red: True Depth", sx, left.y + 23);
        if (left.h >= 106) ctx.fillText("Band: +/-1 sigma", sx, left.y + 35);
      } else {
        ctx.fillText(
          `Noise ${sim.diffusionNoiseScale.toFixed(2)} | Red=True | Band=+/-1 sigma`,
          gx,
          left.y + left.h - 68
        );
      }
    }

    // Slider track inside left panel
    const handles = labV4GenerativePerceptionActiveEigWorldEval.getHandles
      ? labV4GenerativePerceptionActiveEigWorldEval.getHandles(safe, state)
      : [];
    const activeHandleX = handles[0]?.x ?? track.trackX + track.trackW * 0.5;
    ctx.strokeStyle = PALETTE.line;
    ctx.lineWidth = 3;
    ctx.lineCap = "round";
    ctx.beginPath();
    ctx.moveTo(track.trackX, track.handleY);
    ctx.lineTo(track.trackX + track.trackW, track.handleY);
    ctx.stroke();

    ctx.strokeStyle = PALETTE.blue;
    ctx.beginPath();
    ctx.moveTo(track.trackX, track.handleY);
    ctx.lineTo(clamp(activeHandleX, track.trackX, track.trackX + track.trackW), track.handleY);
    ctx.stroke();
    ctx.restore();

    // Right panel content clipped strictly inside right inner rect
    ctx.save();
    ctx.beginPath();
    ctx.rect(right.x, right.y, right.w, right.h);
    ctx.clip();
    ctx.textAlign = "left";
    ctx.textBaseline = "alphabetic";

    if (sim.view === "eig") {
      const gx = right.x + 24;
      const gy = right.y + 6;
      const gw = Math.max(60, right.w - 30);
      const gh = Math.max(30, right.h - 26);
      const maxBits = 28;

      ctx.strokeStyle = PALETTE.line;
      ctx.lineWidth = 1;
      ctx.strokeRect(gx, gy, gw, gh);

      ctx.font = "8px ui-monospace, monospace";
      ctx.fillStyle = PALETTE.sub;
      ctx.textAlign = "right";
      ctx.textBaseline = "middle";
      const bitTicks = gh >= 38 ? [0, 14, 28] : [0, 28];
      for (const bv of bitTicks) {
        const ty = gy + gh - (bv / maxBits) * (gh - 6) - 3;
        ctx.fillText(String(bv), gx - 4, ty);
      }
      ctx.textAlign = "left";
      ctx.textBaseline = "alphabetic";

      ctx.save();
      ctx.beginPath();
      ctx.rect(gx - 5, gy - 5, gw + 10, gh + 10);
      ctx.clip();

      ctx.strokeStyle = PALETTE.blue;
      ctx.lineWidth = 2;
      ctx.beginPath();
      res.eigCurve.forEach((pt, i) => {
        const px = gx + (pt.angleDeg / 350) * gw;
        const py = gy + gh - clamp(pt.eigBits / maxBits, 0, 1) * (gh - 6) - 3;
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      });
      ctx.stroke();

      const curPx = gx + (sim.camAngleDeg / 350) * gw;
      const curPy = gy + gh - clamp(res.eigBits / maxBits, 0, 1) * (gh - 6) - 3;
      ctx.fillStyle = PALETTE.red;
      ctx.beginPath();
      ctx.arc(curPx, curPy, 4.5, 0, Math.PI * 2);
      ctx.fill();

      const bestPt = res.eigCurve.find((pt) => pt.angleDeg === res.bestAngleDeg) ?? res.eigCurve[0];
      const bestPx = gx + (bestPt.angleDeg / 350) * gw;
      const bestPy = gy + gh - clamp(bestPt.eigBits / maxBits, 0, 1) * (gh - 6) - 3;
      ctx.fillStyle = PALETTE.green;
      ctx.beginPath();
      ctx.arc(bestPx, bestPy, 4.5, 0, Math.PI * 2);
      ctx.fill();
      ctx.restore();

      ctx.fillStyle = PALETTE.sub;
      ctx.font = "9px sans-serif";
      ctx.fillText("Red=Now", gx, gy + gh + 13);
      ctx.textAlign = "right";
      ctx.fillText(`Green=Best (${res.bestAngleDeg} deg)`, gx + gw, gy + gh + 13);
      ctx.textAlign = "left";
    } else {
      const rx = right.x + 6;
      const rw = Math.max(60, right.w - 12);
      const topY = right.y + 11;

      ctx.fillStyle = res.rankReversed ? PALETTE.red : PALETTE.green;
      ctx.font = isRightCompact ? "bold 9px sans-serif" : "bold 10px sans-serif";
      ctx.fillText(res.rankReversed ? "Rank Reversal: YES" : "Rank Reversal: NO", rx, topY);

      ctx.fillStyle = PALETTE.sub;
      ctx.font = "9px sans-serif";
      const singleLineHeader = rw >= 230;
      if (singleLineHeader) {
        ctx.textAlign = "right";
        ctx.fillText(`95% CI: [${res.ciLow.toFixed(2)}, ${res.ciHigh.toFixed(2)}]`, rx + rw, topY);
        ctx.textAlign = "left";
      } else {
        ctx.fillText(`95% CI: [${res.ciLow.toFixed(2)}, ${res.ciHigh.toFixed(2)}]`, rx, topY + 12);
      }

      const bY = topY + (singleLineHeader ? 8 : 19);
      const bH = Math.max(24, right.y + right.h - bY - 14);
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
        const h = clamp(b.val, 0, 1) * Math.max(10, bH - 13);
        const by = bY + bH - h;
        ctx.fillStyle = b.color;
        ctx.fillRect(bx, by, barW, h);
        ctx.fillStyle = PALETTE.ink;
        ctx.font = "8.5px sans-serif";
        ctx.textAlign = "center";
        ctx.fillText(b.val.toFixed(2), bx + barW * 0.5, Math.max(bY + 8, by - 2));
        ctx.fillText(b.label, bx + barW * 0.5, bY + bH + 10);
      });
      ctx.textAlign = "left";
    }
    ctx.restore();

    for (const h of handles) {
      drawDragHandle(ctx, h, {
        hovered: isHandleFocused(state, h.id) || state.hoveredHandle === h.id,
        active: state.activeHandle === h.id,
        bounds: track.bounds
      });
    }
  },

  Inspector: LabV4Inspector
};
