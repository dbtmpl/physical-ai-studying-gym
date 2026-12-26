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
      id: "intro-1",
      kicker: "Active Perception",
      title: "Choosing Camera Views by Information Gain",
      body: "Imagine stepping into a dark warehouse with a flashlight and facing a tall stack of crates. Shining the beam straight at the front of the stack teaches you nothing about what hides behind it until you walk around the corner for a better angle. Robots use an **occupancy belief map** to track what they know, assigning each unexplored cell probability $p = 0.5$ (a coin flip with maximum Shannon entropy $H = 1.0$ bit per cell, see [Lab M.1](#lab=bayes-decision-kl-divergence)). **Expected Information Gain (EIG)** scores any candidate camera pose by counting how many bits of uncertainty its viewing rays will erase.\n\nLook at what is drawn on this screen right now. On the left (or top), a $12 \\times 12$ belief map shows a dark slate occluder wall blocking the blue camera cone from `32` amber unknown cells behind it. On the right (or bottom), a blue curve maps EIG in bits (`0` to `28`) across all orbital angles, marking your current pose (`0` deg) with a red dot and the best viewpoint (`100` deg) with a green dot above the draggable angle handle. Next, we orbit the camera around the wall to see information gain jump.",
      callout: "Expected Information Gain scores candidate camera viewpoints by the exact bits of map uncertainty their rays erase.",
      presetPatch: { view: "eig", camAngleDeg: 0, numRays: 18 }
    },
    {
      id: "intro-2",
      kicker: "Belief Mapping",
      title: "Clearing Unknown Cells Behind Obstacles",
      body: "Slide 1 parked the camera at `0` degrees staring flat into concrete, so every viewing ray stopped on already-known wall and EIG sat dead at `0.0` bits; even glancing slightly sideways at `10` to `20` degrees leaked only `0.6` to `1.8` bits around the corner. Now we orbit the camera to `180` degrees behind the obstacle with `24` rays, opening an unobstructed line of sight straight into the amber unknown pocket.\n\nWatch both panels respond: EIG jumps to `10.8` bits at `180` degrees and reaches its `12.6`-bit maximum near `100` degrees where rays sweep across the longest diagonal of hidden cells. Unlike passive Bird's-Eye-View mapping in [Lab V.3](#lab=lidar-sparse-conv-bev-occupancy-fusion), **active Next-Best-View (NBV) perception** deliberately invests robot motion to shrink map uncertainty before committing to a navigation path. The practical engineering tradeoff is motion cost versus information: moving the robot burns time and battery, so real planners weigh bits gained per meter traveled. Next, we ask how a single camera frame can quantify its own depth uncertainty.",
      callout: "A camera blocked by a wall gains near-zero bits until it orbits around the edge to see hidden cells directly.",
      presetPatch: { view: "eig", camAngleDeg: 180, numRays: 24 }
    },
    {
      id: "intro-3",
      kicker: "Diffusion Depth",
      title: "Generative Depth Ensembles Flag Occlusion Edges",
      body: "Slides 1 and 2 mapped unknown cells behind walls, yet even visible pixels carry depth ambiguity near sharp edges. A deterministic depth network trained with squared error averages near and far hypotheses together, producing blurry \"flying pixels\" right where a foreground object drops off to a distant wall. Building on score SDEs from [Lab D.3](#lab=score-sdes-probability-flow-cfg-dit), generative perception models like **Marigold** draw multiple stochastic reverse-diffusion depth samples from the exact same RGB image.\n\nLook at the left (or top) panel in **World Eval** view right now. Six orange and green sample curves trace a sharp red ground-truth depth step jumping from `2.0 m` to `6.5 m`, wrapped by a shaded blue $\\pm 1\\sigma$ band showing **epistemic standard deviation** (disagreement across independent denoising runs). Every sample agrees closely along flat wall interiors ($\\sigma \\approx 0.61$ m here), yet independent runs split bimodally right across the occlusion step (`x = 9..11`, peaking past `2.5 m`). That ensemble spread hands planners an automatic danger signal at thin edges. Next, we examine why evaluating robot policies requires closed-loop rollouts rather than single-step replays.",
      callout: "Multi-sample diffusion depth standard deviation flags ambiguous occlusion edges automatically instead of blurring them.",
      presetPatch: { view: "eval", diffusionNoiseScale: 0.8, rolloutHorizon: 6, numEvalSeeds: 12 }
    },
    {
      id: "intro-4",
      kicker: "Closed-Loop Eval",
      title: "Why Open-Loop Benchmarks Reverse Policy Rankings",
      body: "Slides 1 through 3 gave our robot active perception and calibrated depth uncertainty, so now we evaluate competing policies inside learned world models ([Lab 4.3](#lab=world-models-jepa-mpc)) under real sensor noise ([Lab 4.8](#lab=sensor-physics-sim-to-real)). A common shortcut is **open-loop replay**, which resets the simulator back to the recorded ground-truth state after every single step. That reset creates a dangerous **benchmark evaluation artifact**: it hides how small prediction mistakes snowball once a robot must live with its own previous actions.\n\nLook at the right (or bottom) bar chart right now. Faded bars show open-loop accuracy, where Policy A (`A-Op = 0.94`) comfortably beats Policy B (`B-Op = 0.86`). Solid bars run **closed-loop rollouts** where each predicted state feeds directly into the next step. Because Policy A suffers a higher per-step error rate ($e_A = 0.085$ vs $e_B = 0.032$), survival decays multiplicatively as $(1 - e)^H$: rankings already reverse by horizon $H = 6$ (`0.51` vs `0.67`), and at $H = 18$ Policy B crushes Policy A (`0.44` vs `0.15`). Next, we make sure observed policy gaps are statistically reliable rather than lucky random seeds.",
      callout: "Open-loop replay masks compounding drift and can crown the wrong policy once actions feed back into future states.",
      presetPatch: { view: "eval", diffusionNoiseScale: 0.45, rolloutHorizon: 18, numEvalSeeds: 12 }
    },
    {
      id: "intro-5",
      kicker: "Statistical Rigor",
      title: "Paired Bootstrap Confidence Intervals",
      body: "Slide 4 showed that closed-loop rollouts expose rank reversal hidden by open-loop replay, yet noisy physical rollouts can still mislead you if you test only a handful of random initial states. **Paired bootstrap resampling** solves this by running both Policy A and Policy B from the exact same $M$ initial states, computing the paired return gap $\\Delta_i = R_i^{(B)} - R_i^{(A)}$ on each trial $i = 1..M$, and resampling those $M$ gaps with replacement `200` times to build a **95% confidence interval**.\n\nWhy does pairing matter so much? Comparing both policies on identical initial layouts cancels out shared task difficulty (easy rooms vs hard rooms), isolating pure policy skill. Because standard error shrinks as $1/\\sqrt{M}$, tiny seed counts leave wide intervals that risk containing `0`, meaning the apparent win could be random luck at the `0.05` significance level. Raising the trial budget to `32` paired seeds at $H = 18$ tightens the 95% confidence interval on the right (or bottom) to `[0.26, 0.31]`, strictly above zero. Next, you will take the controls across active EIG, diffusion depth, and closed-loop evaluation.",
      callout: "More paired evaluation seeds shrink bootstrap confidence intervals as $1/\\sqrt{M}$ around true closed-loop gains.",
      presetPatch: { view: "eval", diffusionNoiseScale: 0.45, rolloutHorizon: 18, numEvalSeeds: 32 }
    }
  ],

  steps: [
    {
      id: "step-1",
      title: "Orbit Around the Wall to Maximize EIG",
      body: "Let us test active Next-Best-View planning from Slides 1 and 2 directly on the $12 \\times 12$ occupancy belief map. On the left (or top), the dark slate occluder wall stands right between your blue camera cone and `32` amber unknown cells (each at coin-flip uncertainty $p = 0.5$, holding $H = 1.0$ bit of entropy). At the starting `20`-degree pose, almost every ray crashes into the front wall and EIG reads only `1.8` bits, far below the green peak dot (`12.6` bits) on the right (or bottom) orbital curve.\n\nNotice that geometric visibility governs information gain rather than how close the camera sits to the wall. Orbit the camera around the corner using the bottom handle or slider until viewing rays penetrate directly into the hidden amber pocket behind the wall and clear a large share of its uncertainty.",
      tryPrompt: "Orbit the camera around the occluder wall in the Active EIG view until rays shine directly into the amber unknown pocket behind the barrier.",
      presetPatch: { view: "eig", camAngleDeg: 20, numRays: 18 },
      visibleControls: ["view", "camAngleDeg", "numRays"],
      focusHandles: ["sim-handle"],
      takeaway: "Orbiting behind an occluder maximizes the bits of occupancy entropy erased by camera viewing rays.",
      whyExplanation: "You just demonstrated why Next-Best-View planning relies on ray-cast visibility rather than distance alone. From front angles near `0` to `20` degrees, rays terminate on known wall concrete and leave hidden cells stuck at $H(0.5) = 1.0$ bit. Once the camera clears the barrier corner into the rear arc, rays sweep unobstructed through the amber pocket, updating beliefs toward certainty and summing a large drop in total Shannon entropy.",
      goal: {
        prompt: "Move the camera into the unoccluded rear orbital arc behind the wall where rays clear the hidden amber pocket directly.",
        hint: "Watch the blue camera cone on the left grid and the green optimum marker on the right curve. Sweep Camera Angle around the back side of the dark wall.",
        check: (sim: LabV4Sim) => sim.view === "eig" && sim.camAngleDeg >= 100 && sim.camAngleDeg <= 250,
        progressText: (sim: LabV4Sim) => `Angle = ${sim.camAngleDeg} deg`
      },
      formalization: {
        label: "Expected Information Gain",
        formula: "\\text{EIG}(\\theta) = \\sum_{i \\in \\mathcal{R}(\\theta)} \\left[ H(p_i) - H(p_i^{\\text{obs}}) \\right]",
        citations: ["bishop2006prml"]
      },
      microCheck: {
        question: "Two candidate camera poses both cast `24` rays into the room. Pose 1 faces an already-mapped concrete wall (`p = 0.99`), while Pose 2 peers around the wall into `12` unexplored amber cells (`p = 0.50`). Why does Pose 2 score far higher EIG?",
        options: [
          "Pose 2 uses a wider lens focal length so each ray covers twice as many pixels.",
          "Already-known wall cells have near-zero Shannon entropy left to remove, whereas unexplored cells at `p = 0.50` each yield nearly `1` full bit of entropy reduction when observed.",
          "EIG only counts rays whose camera angle exceeds `180` degrees.",
          "Observed concrete walls contribute negative Shannon entropy to the sum."
        ],
        correctIndex: 1,
        hint: "Compare binary entropy $H(0.99)$ on known cells against $H(0.50) = 1.0$ bit on unexplored cells.",
        explanation: "Information gain measures the *drop* in entropy from before to after observation. Known wall cells already have entropy near zero, whereas unknown cells at $p = 0.5$ release large entropy drops when struck by unobstructed rays."
      }
    },
    {
      id: "step-2",
      title: "Inspect Diffusion Depth Variance at Edges",
      body: "Step 1 planned where to move a camera next; now switch to the **World Eval** view to inspect uncertainty inside a single camera frame. On the left (or top), six latent diffusion depth samples (orange and green curves) estimate a sharp red ground-truth depth step jumping from a `2.0 m` foreground ledge to a `6.5 m` background wall. The shaded blue ribbon wraps $\\pm 1\\sigma$ empirical standard deviation across those independent denoising seeds, measuring epistemic disagreement.\n\nAt the calm starting noise scale, flat walls show tight agreement (`0.23 m` spread) while the occlusion jump already widens to `2.13 m`. Amplify the stochastic sampling noise using the bottom handle or slider until bimodal disagreement across independent trajectories expands prominently past `2.5 m` right at the depth step edge.",
      tryPrompt: "In the World Eval view, amplify stochastic diffusion sampling noise until ensemble disagreement expands sharply across the foreground-to-background depth step.",
      presetPatch: { view: "eval", diffusionNoiseScale: 0.3, rolloutHorizon: 12, numEvalSeeds: 12 },
      bridgePages: [
        {
          id: "bridge-2",
          kicker: "Epistemic Uncertainty",
          title: "Why Ensembles Disagree at Occlusion Steps",
          body: "Step 1 showed how active viewpoint planning moves a robot to clear occluded map cells. Even within one visible frame, however, planners need to know which depth pixels are trustworthy and which sit on ambiguous silhouettes. A deterministic regressor trained with squared error hides ambiguity by predicting an impossible average hovering in mid-air between foreground and background.\n\nSwitching into **World Eval** view replaces a single blurry estimate with a **latent diffusion depth ensemble** drawing six independent denoising trajectories over a `2.0 m` to `6.5 m` step edge. Where surfaces are smooth, samples agree tightly; right at an occlusion jump, samples split cleanly between near and far modes, turning ensemble spread into an actionable safety signal.",
          callout: "Ensemble spread exposes sharp depth discontinuities before a robot planner collides with thin foreground edges."
        }
      ],
      visibleControls: ["view", "diffusionNoiseScale", "rolloutHorizon"],
      focusHandles: ["sim-handle"],
      takeaway: "Latent diffusion ensembles reveal high epistemic depth variance specifically at sharp occlusion boundaries.",
      whyExplanation: "You just saw why stochastic generative perception provides built-in edge uncertainty. On flat wall interiors, unambiguous visual texture steers every reverse-diffusion seed toward nearly the same depth value. Directly across the step boundary at `x = 9..11`, injected sampling noise tips different runs onto either the `2.0 m` foreground ledge or the `6.5 m` background wall, inflating per-pixel standard deviation far faster at the edge than on smooth surfaces.",
      goal: {
        prompt: "Push the diffusion depth ensemble in World Eval view into a high-variance regime where bimodal edge spread swells clearly across the occlusion step.",
        hint: "Drag the noise handle rightward or increase Diffusion Noise well into the upper quarter of its range while watching the blue band widen at the red step.",
        check: (sim: LabV4Sim) => sim.view === "eval" && sim.diffusionNoiseScale >= 0.75,
        progressText: (sim: LabV4Sim) => `Diffusion Noise = ${sim.diffusionNoiseScale.toFixed(2)}`
      },
      formalization: {
        label: "Empirical Depth Uncertainty",
        formula: "\\sigma(x) = \\sqrt{\\frac{1}{S - 1} \\sum_{s=1}^{S} \\left(d_s(x) - \\bar{d}(x)\\right)^2}",
        citations: ["ke2024marigold"]
      },
      microCheck: {
        question: "Why does a multi-sample latent diffusion depth model avoid the mid-air \"flying pixels\" artifact common in deterministic MSE depth predictors at sharp edges?",
        options: [
          "Diffusion models force every depth pixel in the image to share the same constant value.",
          "Each denoising draw commits to either the near foreground mode or the far background mode rather than averaging both into empty mid-air space, while disagreement flags edge uncertainty.",
          "Diffusion models delete all background pixels farther than `2.0` meters.",
          "Deterministic MSE predictors cannot output continuous floating-point meters."
        ],
        correctIndex: 1,
        hint: "Compare taking the mean of a bimodal distribution (`2.0 m` and `6.5 m`) against drawing separate samples from it.",
        explanation: "Minimizing MSE over a bimodal edge predicts the conditional mean (`4.25 m`, hovering in empty air). Generative diffusion samples from the distribution itself, keeping each draw sharp while ensemble standard deviation flags the ambiguous boundary."
      }
    },
    {
      id: "step-3",
      title: "Certify Closed-Loop Rank Reversal",
      body: "Step 2 measured single-frame depth uncertainty; now focus on the right (or bottom) policy evaluation bar chart in **World Eval** view. Faded bars compare open-loop single-step accuracy (`A-Op = 0.94` beating `B-Op = 0.86`), while solid bars measure closed-loop multi-step returns (`A-Cl` vs `B-Cl`) when each policy's actions feed directly into future states. Remember that open-loop validation crowning Policy A is a **benchmark evaluation artifact** created by resetting away compounding error every tick.\n\nRight now, the rollout horizon is short and the paired trial count is small (`8` seeds), leaving noticeable sampling noise around the narrow closed-loop gap (`0.51` vs `0.67`). Lengthen the closed-loop rollout horizon to expose long-term compounding drift AND scale up paired evaluation seeds so the 95% bootstrap confidence interval tightens decisively above zero.",
      tryPrompt: "In the World Eval view, extend the closed-loop rollout horizon and expand paired evaluation seeds to expose severe compounding rank reversal with a tight 95% confidence interval.",
      presetPatch: { view: "eval", diffusionNoiseScale: 0.45, rolloutHorizon: 6, numEvalSeeds: 8 },
      bridgePages: [
        {
          id: "bridge-3",
          kicker: "Evaluation Rigor",
          title: "Open-Loop Wins Can Lose in Closed Loop",
          body: "Step 2 showed how perception errors concentrate at tricky boundaries. Now we ask how to judge full robot policies fairly inside world models. **Open-loop replay** resets the simulator to ground truth after every tick, masking which policy quietly drifts off distribution over time.\n\n**Closed-loop rollouts** instead feed every action back into the next state, allowing per-step drift rates to compound exponentially across the horizon. Evaluating both policies on matched initial states and computing **paired bootstrap 95% confidence intervals** ensures an observed closed-loop winner is genuine rather than lucky random seeds. Next, you will scale both horizon and seed count to certify rank reversal.",
          callout: "Always rank embodied world-model policies with long closed-loop rollouts and paired bootstrap confidence intervals."
        }
      ],
      visibleControls: ["view", "rolloutHorizon", "numEvalSeeds"],
      focusHandles: ["sim-handle"],
      takeaway: "Long closed-loop rollouts expose compounding rank reversal while larger paired seed budgets tighten bootstrap confidence intervals.",
      whyExplanation: "You just certified a statistically decisive closed-loop rank reversal. Because survival decays multiplicatively as $(1 - e)^H$, extending the horizon punishes Policy A's higher per-step drift ($0.085$ vs $0.032$) exponentially, turning its open-loop win (`0.94` vs `0.86`) into a heavy closed-loop loss (`0.17` vs `0.46`). Pairing identical initial states cancels task-difficulty variance, and expanding the seed budget shrinks standard error as $1/\\sqrt{M}$, locking the 95% interval tightly above zero.",
      goal: {
        prompt: "Certify long-horizon closed-loop rank reversal in World Eval view with a large enough paired seed budget to narrow the 95% bootstrap interval tightly.",
        hint: "Raise Rollout Horizon into the long-horizon regime to widen the closed-loop gap between B-Cl and A-Cl, and raise Eval Seeds toward the upper end of its range to shrink the 95% CI width.",
        check: (sim: LabV4Sim) => sim.view === "eval" && sim.rolloutHorizon >= 18 && sim.numEvalSeeds >= 30,
        progressText: (sim: LabV4Sim) => `Horizon = ${sim.rolloutHorizon}, Seeds = ${sim.numEvalSeeds}`
      },
      formalization: {
        label: "Paired Bootstrap Difference",
        formula: "\\Delta^*_b = \\frac{1}{M} \\sum_{i=1}^{M} \\left(R^{(B)}_{\\pi_b(i)} - R^{(A)}_{\\pi_b(i)}\\right)",
        citations: ["bishop2006prml"]
      },
      microCheck: {
        question: "Why does pairing Policy A and Policy B on the exact same $M$ initial states yield tighter bootstrap confidence intervals than running them on two independent random sets of $M$ states?",
        options: [
          "Pairing forces both policies to achieve identical closed-loop returns.",
          "Subtracting returns on matched initial states cancels shared scene-difficulty variance, leaving only the genuine performance gap between policies.",
          "Independent random sets cannot be resampled with replacement.",
          "Pairing eliminates compounding drift over long rollout horizons."
        ],
        correctIndex: 1,
        hint: "Think about $\\text{Var}(R^{(B)} - R^{(A)}) = \\text{Var}(R^{(B)}) + \\text{Var}(R^{(A)}) - 2\\,\\text{Cov}(R^{(B)}, R^{(A)})$.",
        explanation: "Hard initial states hurt both policies together and easy states help both together, creating positive covariance. Subtracting paired outcomes cancels that shared difficulty noise and narrows the confidence interval."
      }
    }
  ],

  masteryQuiz: [
    {
      id: "q1",
      title: "Expected Information Gain",
      question: "A mobile robot chooses its next camera pose around a cluttered table using Expected Information Gain (EIG). What exact quantity does EIG maximize?",
      options: [
        "The total number of known occupied wall cells struck by its camera rays.",
        "The shortest physical travel distance from the robot's current pose.",
        "The expected reduction in Shannon entropy across unknown occupancy cells observed along rays from that pose.",
        "The variance of the latent diffusion denoising schedule."
      ],
      correctIndex: 2,
      hint: "Compare map belief entropy before and after casting camera rays from a candidate pose.",
      explanation: "EIG sums the drop in binary Shannon entropy from unexplored cells ($p = 0.5$, $H = 1$ bit) toward observed certainty across every cell intersected by rays from the candidate viewpoint."
    },
    {
      id: "q2",
      title: "Diffusion Depth Ensembles",
      question: "Why does running six independent reverse-diffusion depth draws in a model like Marigold produce a much wider $\\pm 1\\sigma$ band at an object edge than on a smooth wall?",
      options: [
        "Because smooth walls constrain every seed to the same depth, whereas sharp occlusion boundaries split independent draws bimodally between near foreground and far background.",
        "Because the denoising U-Net runs with a frozen identical random seed on walls and a different network architecture on edges.",
        "Because flat walls always have zero metric distance from the camera lens.",
        "Because diffusion ensembles average all six draws before measuring standard deviation."
      ],
      correctIndex: 0,
      hint: "Contrast unimodal surface depth against bimodal foreground-background ambiguity at a step jump.",
      explanation: "On smooth interiors, local cues pin all denoising trajectories tightly together. At sharp occlusion steps, stochastic noise tips different runs onto either the foreground or background depth, creating large epistemic spread."
    },
    {
      id: "q3",
      title: "Closed-Loop Rank Reversal",
      question: "Policy A scores `0.94` vs Policy B's `0.86` on open-loop single-step validation, yet Policy B wins `0.46` vs `0.17` over an `18`-step closed-loop rollout. What explains this rank reversal?",
      options: [
        "Bootstrap resampling always inverts policy rankings when horizon exceeds `12`.",
        "Open-loop replay resets to ground truth every tick, hiding Policy A's higher per-step drift rate that compounds multiplicatively over long closed-loop horizons.",
        "Closed-loop evaluation turns off Policy A's camera inputs after step one.",
        "Policy B has zero per-step error on every possible initial state."
      ],
      correctIndex: 1,
      hint: "Compare single-step accuracy against compounding survival $(1 - e)^H$ when no ground-truth reset occurs.",
      explanation: "Open-loop resets prevent errors from accumulating. Once actions feed back into future states over $H = 18$ steps, Policy A's higher drift rate decays exponentially faster than Policy B's, reversing their ranking."
    },
    {
      id: "q4",
      title: "Bootstrap Seed Scaling",
      question: "A benchmark reports a wide 95% paired bootstrap confidence interval of `[-0.04, 0.24]` from `8` evaluation seeds. To cut the interval width roughly in half, how should you change the paired seed count $M$?",
      options: [
        "Cut the seed count in half to `4` so outliers disappear.",
        "Double the seed count to `16`, because confidence interval width shrinks linearly as $1/M$.",
        "Keep `8` seeds and increase the number of bootstrap resamples from `200` to `20,000`.",
        "Quadruple the seed count to `32`, because standard error of the mean scales as $1/\\sqrt{M}$."
      ],
      correctIndex: 3,
      hint: "Recall how standard error depends on sample size $M$ (and note that more bootstrap draws cannot invent new independent data).",
      explanation: "Because standard error scales as $1/\\sqrt{M}$, halving confidence interval width requires $4\\times$ as many independent paired evaluation seeds (`32` instead of `8`)."
    },
    {
      id: "q5",
      title: "CI Containing Zero",
      question: "After running paired closed-loop rollouts, Policy B beats Policy A on average by `+0.08`, with a 95% paired bootstrap confidence interval of `[-0.03, +0.19]`. What is the rigorous conclusion?",
      options: [
        "Policy B is proven superior at the `0.05` significance level because its mean gap is positive.",
        "Because `0.00` falls inside the 95% interval, the observed `+0.08` lead is not yet statistically separable from random seed noise; more paired trials are needed.",
        "Policy A and Policy B are mathematically proven to have identical weights.",
        "Closed-loop rank reversal cannot occur whenever a confidence interval spans zero."
      ],
      correctIndex: 1,
      hint: "Check whether a true difference of zero remains plausible inside `[-0.03, +0.19]`.",
      explanation: "When a 95% confidence interval straddles zero, both a slight disadvantage and a genuine advantage remain consistent with the finite sample, so you cannot claim statistical significance at the `0.05` level yet."
    }
  ],

  diveDeeper: [
    {
      id: "dd-intro-1",
      slideId: "intro-1",
      title: "Bayesian Experimental Design and Ray-Cast Mutual Information",
      category: "theory",
      markdown: "In Bayesian optimal experimental design (Bishop, 2006), the value of a candidate measurement at pose $\\theta$ is the mutual information $I(M; z \\mid \\theta)$ between the hidden occupancy map $M$ and sensor observation $z$. Under independent occupancy grid cells with Bernoulli beliefs $p_i$, Expected Information Gain reduces to summing the expected drop in binary Shannon entropy $H(p_i) - \\mathbb{E}[H(p_i \\mid z)]$ across all cells traversed by rays $\\mathcal{R}(\\theta)$ before hitting an occluder.",
      formula: "H(p) = -p\\log_2 p - (1 - p)\\log_2(1 - p), \\qquad \\text{EIG}(\\theta) = \\sum_{i \\in \\mathcal{R}(\\theta)} \\left[H(p_i) - \\mathbb{E}_{z}\\!\\left[H(p_i \\mid z)\\right]\\right]",
      citations: ["bishop2006prml"]
    },
    {
      id: "dd-intro-2",
      slideId: "intro-2",
      title: "Next-Best-View Utility: Balancing Information Gain Against Motion Cost",
      category: "systems",
      markdown: "Greedy Next-Best-View (NBV) planners rarely maximize raw EIG alone on physical mobile robots, because orbiting `180` degrees around a wide aisle burns travel time and battery while exposing the robot to odometry drift. Practical active perception optimizes information gain per unit travel cost, $\\text{EIG}(\\theta) / (c_0 + d(\\theta_{\\text{cur}}, \\theta))$, or uses exponential distance discounting $\\text{EIG}(\\theta)\\exp(-\\lambda d)$ to balance exploration efficiency with reachability.",
      formula: "\\theta^* = \\arg\\max_{\\theta} \\, \\text{EIG}(\\theta)\\,\\exp\\!\\left(-\\lambda \\, d_{\\text{path}}(\\theta_{\\text{cur}}, \\theta)\\right)",
      citations: ["bishop2006prml"]
    },
    {
      id: "dd-intro-3",
      slideId: "intro-3",
      title: "Marigold Latent Diffusion for Monocular Depth and Ensembles",
      category: "architecture",
      markdown: "Ke et al. (2024) adapt a pretrained Stable Diffusion latent U-Net (connecting to DDPM/score SDEs) to predict affine-invariant monocular depth by concatenating encoded RGB image latents with noisy depth latents during fine-tuning on synthetic ground truth. Running $S$ independent reverse-diffusion trajectories from distinct Gaussian noise seeds yields both a sharp consensus median depth map and a per-pixel empirical standard deviation $\\sigma(x)$ that peaks naturally on thin silhouettes and occlusion boundaries.",
      formula: "d_s = \\mathcal{D}\\!\\left(\\text{ReverseSDE}(z_T^{(s)},\\, \\mathcal{E}(I))\\right), \\qquad \\hat{\\sigma}(x) = \\sqrt{\\frac{1}{S-1}\\sum_{s=1}^{S}(d_s(x) - \\bar{d}(x))^2}",
      citations: ["ke2024marigold", "song2021", "ho2020"]
    },
    {
      id: "dd-intro-4",
      slideId: "intro-4",
      title: "Covariate Shift and Exponential Compounding in Closed-Loop Rollouts",
      category: "theory",
      markdown: "Open-loop validation evaluates single-step error on expert states $s_t \\sim d^{\\pi^*}$, whereas closed-loop execution feeds predicted actions back into the environment so state trajectories drift into out-of-distribution states $s_t \\sim d^{\\hat{\\pi}}$. Even if per-step failure probability $e$ looks modest, survival across horizon $H$ decays roughly as $(1 - e)^H \\approx \\exp(-e H)$ (echoing DAgger's $O(H^2 \\epsilon)$ compounding bound), causing policies with slightly higher step drift to collapse rapidly at long horizons.",
      formula: "R_{\\text{closed}}(H) \\approx R_0 \\,(1 - e)^H, \\qquad \\frac{R_{\\text{closed}}^{(B)}(H)}{R_{\\text{closed}}^{(A)}(H)} \\approx \\left(\\frac{1 - e_B}{1 - e_A}\\right)^H",
      citations: ["ha2018", "hafner2023dreamerv3"]
    },
    {
      id: "dd-intro-5",
      slideId: "intro-5",
      title: "Nonparametric Paired Bootstrap and Variance Reduction",
      category: "theory",
      markdown: "Given $M$ paired rollout gaps $\\Delta_i = R_i^{(B)} - R_i^{(A)}$ evaluated on identical initial seeds, nonparametric percentile bootstrapping draws $B$ resamples of size $M$ with replacement, computes each replicate mean $\\Delta^*_b$, and takes the `2.5`th and `97.5`th percentiles without assuming Gaussian returns. Because pairing subtracts shared environment variance $2\\,\\text{Cov}(R^{(A)}, R^{(B)})$, it requires far fewer simulator rollouts to achieve a given CI width than unpaired testing.",
      formula: "\\text{Var}(\\bar{\\Delta}) = \\frac{\\text{Var}(R^{(B)}) + \\text{Var}(R^{(A)}) - 2\\,\\text{Cov}(R^{(B)}, R^{(A)})}{M}",
      citations: ["bishop2006prml"]
    },
    {
      id: "dd-step-1",
      slideId: "step-1",
      title: "Ray-Casting Submodularity and Multi-View diminishing Returns",
      category: "theory",
      markdown: "In multi-step Next-Best-View planning, the total information gained by a set of viewpoints $S$ is a monotone submodular set function: adding a new view behind an obstacle gives a large jump initially, while each additional overlapping view yields diminishing marginal bits because cells already observed drop from $H = 1$ toward $0$. Classic submodular maximization guarantees that greedy NBV selection achieves at least $(1 - 1/e) \\approx 63.2\\%$ of the optimal multi-view horizon score.",
      formula: "F(S \\cup \\{\\theta\\}) - F(S) \\ge F(T \\cup \\{\\theta\\}) - F(T) \\quad \\forall S \\subseteq T",
      citations: ["bishop2006prml"]
    },
    {
      id: "dd-bridge-2",
      slideId: "bridge-2",
      title: "Epistemic vs Aleatoric Uncertainty in Generative Depth Models",
      category: "architecture",
      markdown: "Deterministic heteroscedastic heads predict a Gaussian variance parameter per pixel, which conflates sensor noise (aleatoric uncertainty) with multimodal depth discontinuities and model ignorance (epistemic uncertainty). Diffusion depth ensembles naturally represent full multimodal posteriors across sharp edges: drawing multiple seeds samples both near and far surfaces cleanly, letting risk-averse motion planners inflate collision margins strictly where $\\sigma(x)$ spikes.",
      formula: "p(d \\mid I) = \\int p(d \\mid z_0)\\,p_\\theta(z_0 \\mid I)\\,dz_0",
      citations: ["ke2024marigold", "peebles2023dit"]
    },
    {
      id: "dd-step-2",
      slideId: "step-2",
      title: "Compute-Uncertainty Tradeoff of Multi-Seed Diffusion Inference",
      category: "systems",
      markdown: "Running $S = 6$ to $10$ full iterative denoising passes multiplies inference latency by $S\\times$ unless batched on GPU, creating a real-time robotics bottleneck. Modern generative depth deployments cut this overhead using few-step DDIM or flow-matching distillation (1 to 4 steps per sample) and running ensemble sampling only on keyframes or cropped regions around manipulation targets where edge collisions are safety-critical.",
      formula: "\\text{Latency}_{\\text{ens}} \\approx \\frac{S \\cdot N_{\\text{steps}}}{\\text{BatchParallelism}} \\cdot t_{\\text{UNet}}",
      citations: ["ke2024marigold", "ho2020"]
    },
    {
      id: "dd-bridge-3",
      slideId: "bridge-3",
      title: "Why World-Model Rollouts Need Action-Conditioned Consistency",
      category: "systems",
      markdown: "When evaluating embodied policies inside a learned world model rather than a physical robot, evaluator accuracy depends on whether the world model preserves realistic contact physics and drift across long horizons. A world model that blurs errors away or hallucinates recovery hides policy instability just like open-loop replay. Validating world models with closed-loop policy rank correlation (Spearman/Kendall rank agreement against real hardware) is now standard practice.",
      formula: "\\rho_{\\text{rank}} = \\text{Spearman}\\!\\left(R_{\\text{sim}}^{\\text{closed}}(\\pi_k),\\; R_{\\text{real}}^{\\text{closed}}(\\pi_k)\\right)",
      citations: ["hafner2023dreamerv3", "ha2018"]
    },
    {
      id: "dd-step-3",
      slideId: "step-3",
      title: "Stratified Bootstrap and Multiple-Comparison Discipline",
      category: "systems",
      markdown: "In multi-task robotics benchmarks spanning diverse rooms and objects, pooling all seeds without stratification can hide failures on rare tasks. Stratified paired bootstrap resamples seeds within each task before averaging across tasks, producing tighter, unbiased confidence intervals (and interquartile mean metrics such as IQM). Checking that the entire 95% confidence interval clears zero prevents shipping regressions disguised by lucky random seeds.",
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
