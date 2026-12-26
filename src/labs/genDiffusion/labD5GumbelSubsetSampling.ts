import React from "react";
import {
  PALETTE,
  clamp,
  computeResponsiveTwoPanels,
  drawDragHandle,
  drawPanelFrame,
  isHandleFocused
} from "../../components/canvasPrimitives";
import {
  computeGumbelSimplex,
  computeTopKSubsetSampling,
  type Vec3
} from "../../sim/discreteSamplingCore";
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

export interface LabD5Sim {
  view: "simplex" | "topk";
  tau: number;
  logit0: number;
  kSelect: number;
  lastParamsKey: string;
}

const DEFAULT_PARAMS: LabParams = {
  view: "simplex",
  tau: 1.2,
  logit0: 1.2,
  kSelect: 3
};

function toSimParams(params: LabParams): LabD5Sim {
  const viewRaw = String(params.view ?? "simplex");
  const view: "simplex" | "topk" = viewRaw === "topk" ? "topk" : "simplex";
  const tau = clamp(Number(params.tau ?? 1.2), 0.1, 3.0);
  const logit0 = clamp(Number(params.logit0 ?? 1.2), -1.5, 2.5);
  const kSelect = clamp(Math.round(Number(params.kSelect ?? 3)), 1, 6);
  const lastParamsKey = `${view}|${tau.toFixed(3)}|${logit0.toFixed(2)}|${kSelect}`;
  return { view, tau, logit0, kSelect, lastParamsKey };
}

function syncSimWithParams(sim: LabD5Sim, params: LabParams): void {
  const next = toSimParams(params);
  if (sim.lastParamsKey !== next.lastParamsKey) {
    Object.assign(sim, next);
  }
}

function getHandleTrack(panel: { x: number; y: number; w: number; h: number }): {
  x0: number;
  x1: number;
  y: number;
} {
  const padX = Math.min(40, Math.max(24, panel.w * 0.12));
  const x0 = panel.x + padX;
  const x1 = Math.max(x0 + 24, panel.x + panel.w - padX);
  const y = panel.y + panel.h - 16;
  return { x0, x1, y };
}

const LabD5Inspector: React.FC<LabInspectorProps<LabD5Sim>> = ({ params, setParam }) => {
  const p = toSimParams(params);
  return React.createElement(
    "div",
    { style: { display: "flex", flexDirection: "column", gap: "10px", fontSize: "12px" } },
    React.createElement(
      "div",
      { style: { display: "flex", gap: "6px" } },
      [
        { key: "simplex", label: "Simplex" },
        { key: "topk", label: "Top-K Subset" }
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
      React.createElement("label", { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } }, `Temperature tau: ${p.tau.toFixed(2)}`),
      React.createElement("input", {
        type: "range",
        min: 0.1,
        max: 3.0,
        step: 0.05,
        value: p.tau,
        onChange: (e: React.ChangeEvent<HTMLInputElement>) => setParam("tau", parseFloat(e.target.value)),
        style: { width: "100%" }
      })
    ),
    React.createElement(
      "div",
      null,
      React.createElement("label", { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } }, `Primary Logit l0: ${p.logit0.toFixed(2)}`),
      React.createElement("input", {
        type: "range",
        min: -1.5,
        max: 2.5,
        step: 0.1,
        value: p.logit0,
        onChange: (e: React.ChangeEvent<HTMLInputElement>) => setParam("logit0", parseFloat(e.target.value)),
        style: { width: "100%" }
      })
    )
  );
};

export const labD5GumbelSubsetSampling: LabDefinition<LabD5Sim> = {
  slug: "gumbel-softmax-subset-graph-sampling",
  code: "D.5",
  pillarId: "gen_diffusion",
  title: "Gumbel-Softmax, Straight-Through & Differentiable Subset Sampling",
  shortTitle: "Gumbel-Softmax & Subsets",
  subtitle: "Relax discrete categorical choices onto the simplex with temperature annealing, variance comparison, and top-k subsets.",
  tags: ["ML Theory", "Foundational"],
  previewKind: "gumbel-sinkhorn",
  controlsSummary: "Switch between simplex sampling and top-k subset views, tune Gumbel temperature tau, primary logit, and subset cardinality k.",
  landmarkPapers: ["jang2017gumbel", "lippe2025uvadlc"],

  defaultParams: DEFAULT_PARAMS,

  initSim: (params: LabParams): LabD5Sim => toSimParams(params),
  resetSim: (sim: LabD5Sim, params: LabParams) => {
    Object.assign(sim, toSimParams(params));
  },

  presets: [
    {
      id: "high-tau-smooth",
      label: "High Temp Smooth",
      description: "Smooth continuous distribution across the simplex interior with high entropy.",
      params: { view: "simplex", tau: 2.2, logit0: 1.0, kSelect: 3 }
    },
    {
      id: "low-tau-sharp",
      label: "Low Temp Sharp",
      description: "Sharp distribution concentrating near simplex corners with larger 1/tau gradient Jacobian.",
      params: { view: "simplex", tau: 0.25, logit0: 1.2, kSelect: 3 }
    },
    {
      id: "topk-relaxed",
      label: "Top-K Relaxed",
      description: "Differentiable continuous relaxation of top-k subset selection summing to k.",
      params: { view: "topk", tau: 0.8, logit0: 1.2, kSelect: 3 }
    },
    {
      id: "topk-crisp",
      label: "Top-K Crisp",
      description: "Near-binary indicator bars matching the exact combinatorial top-k mask.",
      params: { view: "topk", tau: 0.18, logit0: 1.2, kSelect: 4 }
    }
  ],

  controls: [
    {
      kind: "segment",
      key: "view",
      label: "View",
      options: [
        { label: "Simplex View", value: "simplex" },
        { label: "Top-K Subset", value: "topk" }
      ]
    },
    {
      kind: "slider",
      key: "tau",
      label: "Temperature tau",
      min: 0.1,
      max: 3.0,
      step: 0.05
    },
    {
      kind: "slider",
      key: "logit0",
      label: "Primary Logit",
      min: -1.5,
      max: 2.5,
      step: 0.1
    },
    {
      kind: "slider",
      key: "kSelect",
      label: "Subset Size k",
      min: 1,
      max: 6,
      step: 1,
      visibleWhen: (p: LabParams) => String(p.view ?? "simplex") === "topk"
    }
  ],

  introPages: [
    {
      id: "intro-1",
      kicker: "Discrete Bottleneck",
      title: "Routing Gradients Through Discrete Choices",
      body: "Suppose a robot controller picks one of three actuators (`Cat 0`, `Cat 1`, `Cat 2`) using unnormalized log-scores called **logits** $s_i$. Standard `argmax` is a flat staircase jump, so its zero derivative blocks backpropagation. Left (top on mobile) plots 50 purple draws inside the equilateral **2-simplex** ($y_i \\ge 0$, $y_0 + y_1 + y_2 = 1$), where corners are one-hot picks and the interior holds blends, plus an orange mean ring and blue handle. Right (bottom on mobile) compares amber **REINFORCE** and blue pathwise variance bars above probability bars.",
      callout: "Relaxing discrete decisions onto the 2-simplex restores smooth gradient flow into upstream logits.",
      presetPatch: { view: "simplex", tau: 2.2, logit0: 1.0, kSelect: 3 }
    },
    {
      id: "intro-2",
      kicker: "Reparameterization",
      title: "The Gumbel-Max Trick",
      body: "How do you differentiate through a random draw without differentiating through the dice roll itself? Draw independent uniform numbers $u_i \\sim \\mathrm{Uniform}(0, 1)$ and transform them into **Gumbel noise** $g_i = -\\ln(-\\ln u_i)$, inverting the double-exponential CDF $F(g) = \\exp(-\\exp(-g))$. Adding $g_i$ to each logit $s_i$ and taking $\\arg\\max_i (s_i + g_i)$ produces exact samples from `softmax(s)`. Just like the Gaussian reparameterization trick in variational autoencoders ([Lab D.2](#lab=vae-hierarchical-iwae-flow-priors)), this **Gumbel-Max reparameterization** moves all randomness outside the learnable parameters.",
      callout: "Gumbel noise isolates stochasticity outside the logit node so the sampling step is deterministic given g.",
      presetPatch: { view: "simplex", tau: 1.2, logit0: 1.2, kSelect: 3 }
    },
    {
      id: "intro-3",
      kicker: "Continuous Relaxation",
      title: "Gumbel-Softmax on the Probability Simplex",
      body: "Gumbel-Max solves the randomness placement problem, yet `argmax` itself is still a flat jump with zero gradient. The **Gumbel-Softmax (Concrete) relaxation** swaps `argmax` for a temperature-scaled softmax, $y_i = \\exp((s_i + g_i)/\\tau) / \\sum_j \\exp((s_j + g_j)/\\tau)$, governed by positive **temperature** $\\tau > 0$. Warm values like $\\tau = 2.20$ squash gaps between noisy logits, parking purple dots in the triangle interior as soft blends. Cooling $\\tau$ toward `0.45` and below magnifies the gap for the winning score, snapping samples sharply into the discrete corners.",
      callout: "Temperature τ smoothly interpolates between discrete one-hot corners and soft interior averages.",
      presetPatch: { view: "simplex", tau: 0.45, logit0: 1.2, kSelect: 3 }
    },
    {
      id: "intro-4",
      kicker: "Bias vs Variance",
      title: "Pathwise Jacobian vs REINFORCE Score Function",
      body: "With a smooth sample $y$ available, two estimators compete to compute logit gradients for a payoff vector $r$. **REINFORCE** (amber bar) is an unbiased score-function estimator that avoids differentiating through sampling, but single-draw reward feedback creates high noise. The **Gumbel-Softmax pathwise gradient** (blue bar) differentiates directly through softmax, picking up an explicit $1/\\tau$ Jacobian factor that keeps variance tiny at warm $\\tau$ (`0.003` at $\\tau = 2.20$) at the cost of relaxation bias. Cool $\\tau$ too hard and $1/\\tau$ spikes variance above REINFORCE; compare score-function basics in [Lab M.1](#lab=bayes-decision-kl-divergence).",
      callout: "Cooling τ lowers relaxation bias while inflating the 1/τ Jacobian variance.",
      presetPatch: { view: "simplex", tau: 0.25, logit0: 1.5, kSelect: 3 }
    },
    {
      id: "intro-5",
      kicker: "Combinatorial Subsets",
      title: "Differentiable Top-K Subset Selection",
      body: "Many robot perception and routing layers must pick $k$ distinct items out of $N$ (here $N = 8$ sensors) rather than just one winner. Repeating temperature-scaled softmax $k$ times while subtracting previously chosen probability mass yields continuous **inclusion probabilities** $p_i \\in [0, 1]$ (blue bars) without replacement. Normalization preserves the exact **subset cardinality** $\\sum_{i=1}^8 p_i = k$ at every temperature, matching the orange exact top-$k$ mask boxes more sharply as $\\tau$ cools. This extends directly to discrete reward optimization in [Lab 2.3](#lab=agentic-cad-grpo).",
      callout: "Relaxed top-k selection keeps exact subset budgets differentiable with respect to item scores.",
      presetPatch: { view: "topk", tau: 0.8, logit0: 1.2, kSelect: 3 }
    }
  ],

  steps: [
    {
      id: "step-1",
      title: "Cool Temperature to Vertex Concentration",
      body: "At warm temperature $\\tau = 2.20$, dividing noisy logits $(s_i + g_i)$ by a large number shrinks every gap. Consequently, all 50 purple dots gather inside the 2-simplex (`Cat 0`, `Cat 1`, `Cat 2`). Interior points represent soft fractional blends rather than crisp single actuators, creating relaxation bias during training. Drag the blue handle left or lower Temperature tau to `0.45` or below so samples migrate into the discrete corners and the orange mean ring follows the winner.",
      tryPrompt: "Lower temperature tau to 0.45 or below so samples concentrate near simplex vertices.",
      presetPatch: { view: "simplex", tau: 2.2, logit0: 1.0, kSelect: 3 },
      visibleControls: ["tau", "logit0"],
      visibleLayers: ["simplex"],
      focusHandles: ["sim-handle"],
      whyExplanation: "Shrinkage of $\\tau$ amplifies exponential gaps inside softmax, forcing the largest noisy entry $s_i + g_i$ to dominate and pushing purple dots tightly toward one-hot triangle vertices.",
      takeaway: "Annealing $\\tau$ transitions training from smooth continuous optimization to sharp discrete decisions.",
      goal: {
        prompt: "Cool temperature tau to 0.45 or lower in Simplex view.",
        check: (sim: LabD5Sim) => sim.view === "simplex" && sim.tau <= 0.45,
        progressText: (sim: LabD5Sim) => `tau = ${sim.tau.toFixed(2)} (target <= 0.45)`
      },
      formalization: {
        label: "Gumbel-Softmax Relaxation",
        formula: "y_i = \\frac{\\exp((s_i + g_i)/\\tau)}{\\sum_j \\exp((s_j + g_j)/\\tau)}",
        citations: ["jang2017gumbel", "lippe2025uvadlc"]
      },
      microCheck: {
        question: "What happens to Gumbel-Softmax samples as temperature tau approaches zero?",
        options: [
          "Samples spread uniformly across the interior of the triangle",
          "Samples concentrate at the discrete one-hot vertices of the simplex",
          "Samples collapse to the exact center (1/3, 1/3, 1/3)",
          "Gumbel noise disappears completely"
        ],
        correctIndex: 1,
        explanation: "Dividing noisy logits by tiny $\\tau$ amplifies gaps between the largest and remaining entries, pushing softmax outputs toward one-hot corners."
      }
    },
    {
      id: "step-2",
      title: "Pathwise 1/tau Variance Blowup",
      body: "Now look closely at the right panel while starting at cold temperature $\\tau = 0.35$. Why is the blue Gumbel Pathwise variance bar (`0.405`) nearly four times taller than the amber REINFORCE bar (`0.108`)? Cold $\\tau$ sharpens the softmax cliff so the chain rule multiplies every sample fluctuation by $1/\\tau$, destabilizing gradient steps even though bias looks small. Raise Temperature tau to `0.90` or higher to calm that Jacobian multiplier and watch the blue bar drop cleanly below amber REINFORCE.",
      tryPrompt: "Raise temperature tau to 0.90 or higher to lower pathwise gradient variance.",
      presetPatch: { view: "simplex", tau: 0.35, logit0: 1.2, kSelect: 3 },
      bridgePages: [
        {
          id: "bridge-2",
          kicker: "Jacobian Scaling",
          title: "Why Very Low Temperature Hurts Gradients",
          body: "Differentiating the relaxed sample $y(s, g; \\tau)$ with respect to logit $s_i$ produces the exact Jacobian multiplier $(y_i / \\tau)(r_i - y \\cdot r)$. Near a sharp transition, tiny Gumbel noise shifts make that slope huge, causing cold temperatures to suffer worse gradient variance than unbiased REINFORCE. In practice, models train warm early on for calm gradients and anneal $\\tau$ down gradually. Watch the blue bar shrink below amber as you warm $\\tau$ next.",
          callout: "Compare the blue Gumbel pathwise bar against the amber REINFORCE bar while warming τ."
        }
      ],
      visibleControls: ["tau", "logit0"],
      visibleLayers: ["variance"],
      focusHandles: ["sim-handle"],
      whyExplanation: "Warming $\\tau$ from 0.35 to 0.90 cuts the explicit $1/\\tau$ multiplier by more than half, collapsing blue pathwise variance from 0.405 down to 0.053 (well under amber REINFORCE at 0.108) at the cost of modest relaxation bias.",
      takeaway: "Warm temperatures stabilize pathwise gradients while cold temperatures reduce bias.",
      goal: {
        prompt: "Raise temperature tau to 0.90 or higher in Simplex view.",
        check: (sim: LabD5Sim) => sim.view === "simplex" && sim.tau >= 0.9,
        progressText: (sim: LabD5Sim) => `tau = ${sim.tau.toFixed(2)} (target >= 0.90)`
      },
      formalization: {
        label: "Pathwise Logit Gradient",
        formula: "\\frac{\\partial (y \\cdot r)}{\\partial s_i} = \\frac{y_i}{\\tau} (r_i - y \\cdot r)",
        citations: ["jang2017gumbel", "lippe2025uvadlc"]
      },
      microCheck: {
        question: "Why does lowering tau too far destabilize Gumbel-Softmax training?",
        options: [
          "It removes the bias term permanently",
          "The 1/tau Jacobian factor inflates pathwise gradient variance sharply",
          "It converts logits into negative probabilities",
          "It prevents the simplex coordinates from summing to 1"
        ],
        correctIndex: 1,
        explanation: "Differentiating through $(s_i + g_i)/\\tau$ introduces a $1/\\tau$ factor that blows up gradient variance near zero temperature."
      }
    },
    {
      id: "step-3",
      title: "Relaxed Top-K Subset Matching",
      body: "Switching to Top-K Subset view shows eight ranked candidates (`Item 0` through `Item 7`, scores `2.2` down to `-1.4`). Each blue bar displays its continuous inclusion probability $p_i \\in [0, 1]$, while orange boxes outline the true discrete top-$k$ set (currently $k = 3$). At warm $\\tau = 1.20$, mass smears across all eight bars (`0.53` down to `0.20`), blurring winners and losers together. Cool Temperature tau to `0.35` or below to push mass strongly onto the highest-ranked items and drain the tail.",
      tryPrompt: "Lower temperature tau to 0.35 or below in Top-K view.",
      presetPatch: { view: "topk", tau: 1.2, logit0: 1.2, kSelect: 3 },
      bridgePages: [
        {
          id: "bridge-3",
          kicker: "Subsets",
          title: "Selecting k Items Differentiably",
          body: "Picking one actuator uses a single categorical draw, but selecting a sparse bank of $k$ sensors requires choosing $k$ distinct candidates without replacement. To keep that selection differentiable, the layer runs $k$ sequential temperature-scaled softmax passes, subtracting prior probability mass after each round so winners are not picked twice. Normalization then ensures every item stays in $[0, 1]$ and the total matches $k$ exactly. Next, cool $\\tau$ to watch relaxed blue bars sharpen inside the orange exact boxes.",
          callout: "Watch blue probability bars sharpen onto top-ranked candidates as τ cools."
        }
      ],
      visibleControls: ["view", "tau", "kSelect"],
      visibleLayers: ["topk"],
      focusHandles: ["sim-handle"],
      whyExplanation: "Sharper sequential softmax rounds allocate much higher probability to the top score first (`Item 0` jumps from 0.53 to 0.73) and starve the lowest item (`Item 7` drops from 0.20 to 0.03), while keeping Sum of Prob fixed at 3.000.",
      takeaway: "Differentiable top-k layers approximate hard subset selection with smooth gradients.",
      goal: {
        prompt: "Lower temperature tau to 0.35 or below in Top-K view.",
        check: (sim: LabD5Sim) => sim.view === "topk" && sim.tau <= 0.35,
        progressText: (sim: LabD5Sim) => `tau = ${sim.tau.toFixed(2)} (target <= 0.35)`
      },
      formalization: {
        label: "Cardinality Constraint",
        formula: "\\sum_{i=1}^N \\tilde{p}_i = k, \\quad \\tilde{p}_i \\in [0, 1]",
        citations: ["jang2017gumbel", "lippe2025uvadlc"]
      },
      microCheck: {
        question: "What is the key advantage of a continuous top-k subset relaxation?",
        options: [
          "It allows gradients to flow through discrete subset selection",
          "It eliminates item scoring completely",
          "It forces all items to share equal weight",
          "It ignores the target budget k"
        ],
        correctIndex: 0,
        explanation: "Relaxed inclusion weights remain differentiable with respect to item scores while respecting budget $k$."
      }
    },
    {
      id: "step-4",
      title: "Subset Cardinality Conservation",
      body: "In resource-constrained robots, you might start allowing only $k = 2$ active sensors and later double the compute budget to $k = 4$. Starting at crisp $\\tau = 0.30$ and $k = 2$, look at the right readout: `Target Budget k: 2` and `Sum of Prob: 2.000`. Why does the sum track $k$ instead of `1.000`? Because each of the $k$ selected slots contributes unit expected mass, so total **expected cardinality** equals $\\sum_{i=1}^8 p_i = k$. Raise Subset Size k to `4` or higher and confirm the sum tracks the expanded orange boxes.",
      tryPrompt: "Raise Subset Size k to 4 or higher and inspect the probability sum readout.",
      presetPatch: { view: "topk", tau: 0.3, logit0: 1.2, kSelect: 2 },
      bridgePages: [
        {
          id: "bridge-4",
          kicker: "Budget Conservation",
          title: "Scaling Relaxed Inclusion Mass",
          body: "Standard categorical probabilities sum to `1.0` because exactly one item wins. For a $k$-element subset, every candidate either belongs (`1`) or stays out (`0`). The expected count of chosen items therefore equals the sum of marginal inclusion probabilities $p_i$. Rescaling after $k$ masked softmax passes keeps each entry inside $[0, 1]$ while guaranteeing that `Sum of Prob` matches target budget $k$ identically across every temperature.",
          callout: "Notice Sum of Prob tracks Target Budget k exactly at every budget setting."
        }
      ],
      visibleControls: ["kSelect", "tau"],
      visibleLayers: ["topk"],
      focusHandles: ["sim-handle"],
      whyExplanation: "Expanding $k$ runs additional masked selection rounds and shifts the normalization target to $k$, so orange exact-mask outlines enclose four items instead of two and total continuous mass rises identically to 4.000.",
      takeaway: "Top-k relaxations maintain exact expected cardinality across every temperature.",
      goal: {
        prompt: "Raise Subset Size k to 4 or higher in Top-K view.",
        check: (sim: LabD5Sim) => sim.view === "topk" && sim.kSelect >= 4,
        progressText: (sim: LabD5Sim) => `k = ${sim.kSelect} (target >= 4)`
      },
      formalization: {
        label: "Expected Cardinality",
        formula: "\\sum_{i=1}^N \\bar{p}_i = k",
        citations: ["jang2017gumbel", "lippe2025uvadlc"]
      },
      microCheck: {
        question: "What do the relaxed inclusion probabilities sum to in differentiable top-k selection?",
        options: [
          "Always 1.0 regardless of k",
          "The target subset cardinality k",
          "The total candidate count N",
          "The temperature parameter tau"
        ],
        correctIndex: 1,
        explanation: "Each item has inclusion probability in $[0, 1]$, and their sum equals the selected subset size $k$."
      }
    }
  ],

  masteryQuiz: [
    {
      id: "quiz-1",
      title: "Discrete Bottleneck",
      kicker: "Gradients",
      question: "Why does a standard hard argmax operation block backpropagation in neural networks?",
      options: [
        "It requires complex matrix inversions at every step",
        "Its derivative is zero almost everywhere and undefined at ties",
        "It outputs uniform probabilities across all classes",
        "It cannot execute on parallel GPUs"
      ],
      correctIndex: 1,
      hint: "Think about the slope of a staircase function.",
      explanation: "Piecewise-constant argmax has zero derivative almost everywhere, leaving upstream parameters with no gradient signal."
    },
    {
      id: "quiz-2",
      title: "Gumbel Sampling Formula",
      kicker: "Reparameterization",
      question: "Which transformation generates standard Gumbel(0, 1) noise from uniform samples $u$ in $(0, 1)$?",
      options: [
        "g = ln(u)",
        "g = -ln(u)",
        "g = u^2 - 1",
        "g = -ln(-ln(u))"
      ],
      correctIndex: 3,
      hint: "Invert the double-exponential CDF $F(g) = \\exp(-\\exp(-g))$.",
      explanation: "Solving $u = \\exp(-\\exp(-g))$ gives $g = -\\ln(-\\ln u)$."
    },
    {
      id: "quiz-3",
      title: "Temperature Tradeoff",
      kicker: "Bias vs Variance",
      question: "What happens as the Gumbel-Softmax temperature $\\tau$ increases from 0.2 to 2.0?",
      options: [
        "Samples move closer to the simplex interior and pathwise gradient variance decreases",
        "Samples snap harder onto discrete corners and gradient variance explodes",
        "The approximation bias drops identically to zero",
        "The Gumbel distribution becomes deterministic"
      ],
      correctIndex: 0,
      hint: "Recall the $1/\\tau$ factor in the pathwise gradient.",
      explanation: "Warming $\\tau$ smooths samples away from vertices and shrinks the $1/\\tau$ softmax Jacobian variance."
    },
    {
      id: "quiz-4",
      title: "Pathwise vs Score Function",
      kicker: "Estimators",
      question: "How does Gumbel-Softmax compare to REINFORCE for optimizing discrete expectations?",
      options: [
        "REINFORCE is biased while Gumbel-Softmax is strictly unbiased at all temperatures",
        "Both estimators have zero variance for small sample counts",
        "Gumbel-Softmax trades small relaxation bias at positive temperature for pathwise gradient flow",
        "REINFORCE requires taking derivatives through argmax"
      ],
      correctIndex: 2,
      hint: "Compare unbiased score-function variance against smooth reparameterization.",
      explanation: "REINFORCE is unbiased but noisy; Gumbel-Softmax introduces controlled temperature bias to differentiate along the sample path."
    },
    {
      id: "quiz-5",
      title: "Top-K Subset Conservation",
      kicker: "Subsets",
      question: "In relaxed top-k subset sampling over $N$ items, what exact sum do the inclusion probabilities $p_i$ maintain?",
      options: [
        "Always 1.0",
        "The target subset cardinality k",
        "The total number of items N",
        "The temperature parameter tau"
      ],
      correctIndex: 1,
      hint: "Each selected slot contributes expected mass 1.",
      explanation: "Expectation over a $k$-element subset implies $\\sum_i p_i = k$."
    }
  ],

  diveDeeper: [
    {
      id: "dd-1",
      title: "Categorical Reparameterization with Gumbel-Softmax",
      category: "theory",
      markdown: "Jang, Gu, and Poole (2017) [@jang2017gumbel] introduced the Concrete / Gumbel-Softmax distribution as a continuous differentiable relaxation of categorical sampling, enabling pathwise backpropagation across discrete latent bottlenecks.",
      formula: "y_i = \\frac{\\exp((\\log \\pi_i + g_i) / \\tau)}{\\sum_{j=1}^K \\exp((\\log \\pi_j + g_j) / \\tau)}",
      citations: ["jang2017gumbel"]
    },
    {
      id: "dd-2",
      title: "Straight-Through Estimators & Annealing Schedules",
      category: "architecture",
      markdown: "Straight-Through Gumbel-Softmax [@jang2017gumbel; @lippe2025uvadlc] emits exact one-hot vectors in the forward pass while substituting the continuous softmax Jacobian in the backward pass, pairing discrete decisions with smooth gradient flow.",
      formula: "\\nabla_\\theta z_{\\text{ST}} \\approx \\nabla_\\theta y(\\theta, g; \\tau)",
      citations: ["jang2017gumbel", "lippe2025uvadlc"]
    },
    {
      id: "dd-3",
      title: "Differentiable Subset & Graph Sampling",
      category: "systems",
      markdown: "UvA Deep Learning II [@lippe2025uvadlc] covers relaxing top-k subsets and spanning trees via Gumbel perturbations without replacement, supporting differentiable routing and sparse graph structure learning.",
      formula: "\\sum_{i=1}^N \\mathbb{E}[m_i] = k",
      citations: ["lippe2025uvadlc"]
    }
  ],

  getHandles: (safe: SafeRect, state: LabRenderState<LabD5Sim>): DragHandle[] => {
    syncSimWithParams(state.sim, state.params);
    const panels = computeResponsiveTwoPanels(safe, true, true);
    const track = getHandleTrack(panels.left);
    const frac = clamp((state.sim.tau - 0.1) / 2.9, 0, 1);
    return [
      {
        id: "sim-handle",
        x: track.x0 + frac * (track.x1 - track.x0),
        y: track.y,
        radius: 10,
        label: `tau: ${state.sim.tau.toFixed(2)}`
      }
    ];
  },

  onDrag: (handleId: string, pointer: PointerCtx, sim: LabD5Sim) => {
    if (handleId === "sim-handle") {
      const panels = computeResponsiveTwoPanels(pointer.safe, true, true);
      const track = getHandleTrack(panels.left);
      const frac = clamp((pointer.x - track.x0) / Math.max(1, track.x1 - track.x0), 0, 1);
      const nextTau = Number(clamp(0.1 + frac * 2.9, 0.1, 3.0).toFixed(2));
      const nextLogit0 = Number(clamp(sim.logit0 - pointer.dy * 0.015, -1.5, 2.5).toFixed(2));
      const next = toSimParams({
        ...pointer.params,
        view: sim.view,
        tau: nextTau,
        logit0: nextLogit0,
        kSelect: sim.kSelect
      });
      Object.assign(sim, next);
      pointer.setParam?.("tau", next.tau);
      pointer.setParam?.("logit0", next.logit0);
    }
  },

  getHud: (sim: LabD5Sim, params: LabParams): HudMetric[] => {
    syncSimWithParams(sim, params);
    const res = computeGumbelSimplex({
      logits: [sim.logit0, 0.4, -0.8],
      tau: sim.tau,
      numSamples: 50,
      seed: 42
    });
    return [
      { label: "Temperature tau", value: sim.tau.toFixed(2), tone: "blue" },
      { label: "Primary Logit", value: sim.logit0.toFixed(2), tone: "ink" },
      { label: "Pathwise Var", value: res.gumbelGradVar.toFixed(3), tone: "purple" },
      { label: "Subset Size k", value: String(sim.kSelect), tone: "orange" }
    ];
  },

  draw: (ctx: CanvasRenderingContext2D, safe: SafeRect, state: LabRenderState<LabD5Sim>) => {
    syncSimWithParams(state.sim, state.params);
    const sim = state.sim;
    const panels = computeResponsiveTwoPanels(safe, true, true);

    const logits: Vec3 = [sim.logit0, 0.4, -0.8];
    const gumbelRes = computeGumbelSimplex({
      logits,
      tau: sim.tau,
      numSamples: 50,
      seed: 42
    });
    const topkRes = computeTopKSubsetSampling({
      scores: [2.2, 1.8, 1.3, 0.9, 0.3, -0.2, -0.8, -1.4],
      kSelect: sim.kSelect,
      tau: sim.tau
    });

    let leftBounds = panels.left;

    if (sim.view === "simplex") {
      const left = drawPanelFrame(ctx, panels.left.x, panels.left.y, panels.left.w, panels.left.h, "Gumbel-Softmax 2-Simplex", `tau=${sim.tau.toFixed(2)}`, PALETTE.blue);
      const right = drawPanelFrame(ctx, panels.right.x, panels.right.y, panels.right.w, panels.right.h, "Variance & Cat Probabilities", undefined, PALETTE.purple);
      leftBounds = left;
      const isCompact = left.w < 260 || left.h < 180;
      const isRightCompact = right.w < 260 || right.h < 170;

      const handleReserve = isCompact ? 46 : 48;
      const track = getHandleTrack(panels.left);

      ctx.save();
      ctx.beginPath();
      ctx.rect(left.x, left.y, left.w, left.h);
      ctx.clip();

      // Subtle slider track for tau handle at bottom of left panel
      ctx.strokeStyle = PALETTE.line;
      ctx.lineWidth = 3;
      ctx.lineCap = "round";
      ctx.beginPath();
      ctx.moveTo(track.x0, track.y);
      ctx.lineTo(track.x1, track.y);
      ctx.stroke();

      const availH = Math.max(36, left.h - handleReserve - 20);
      const triR = Math.min(left.w * 0.32, availH * 0.56);
      const cx = left.x + left.w * 0.5;
      const cy = left.y + 11 + triR * 1.02;

      const v0 = [cx, cy - triR];
      const v1 = [cx - triR * 0.866, cy + triR * 0.5];
      const v2 = [cx + triR * 0.866, cy + triR * 0.5];

      ctx.fillStyle = "#f8fafc";
      ctx.strokeStyle = PALETTE.sub;
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.moveTo(v0[0], v0[1]);
      ctx.lineTo(v1[0], v1[1]);
      ctx.lineTo(v2[0], v2[1]);
      ctx.closePath();
      ctx.fill();
      ctx.stroke();

      ctx.fillStyle = PALETTE.ink;
      ctx.font = isCompact ? "9px sans-serif" : "10px sans-serif";
      ctx.textAlign = "center";
      ctx.fillText("Cat 0", v0[0], Math.max(left.y + 10, v0[1] - 5));
      ctx.textAlign = "right";
      ctx.fillText("Cat 1", v1[0] - 4, Math.min(left.y + left.h - handleReserve - 4, v1[1] + 9));
      ctx.textAlign = "left";
      ctx.fillText("Cat 2", v2[0] + 4, Math.min(left.y + left.h - handleReserve - 4, v2[1] + 9));

      for (const sample of gumbelRes.simplexSamples) {
        const sx = sample[1] * v1[0] + sample[2] * v2[0] + sample[0] * v0[0];
        const sy = sample[1] * v1[1] + sample[2] * v2[1] + sample[0] * v0[1];
        ctx.fillStyle = "rgba(124, 58, 237, 0.58)";
        ctx.beginPath();
        ctx.arc(sx, sy, 3.1, 0, Math.PI * 2);
        ctx.fill();
      }

      const sm = gumbelRes.softmaxMean;
      const smx = sm[1] * v1[0] + sm[2] * v2[0] + sm[0] * v0[0];
      const smy = sm[1] * v1[1] + sm[2] * v2[1] + sm[0] * v0[1];
      ctx.strokeStyle = PALETTE.orange;
      ctx.lineWidth = 2.2;
      ctx.beginPath();
      ctx.arc(smx, smy, 5.5, 0, Math.PI * 2);
      ctx.stroke();
      ctx.restore();

      // Right panel: Variance comparison bars + exact/pathwise gradient & categorical probs
      ctx.save();
      ctx.beginPath();
      ctx.rect(right.x, right.y, right.w, right.h);
      ctx.clip();

      const rx = right.x + 10;
      const rw = Math.max(80, right.w - 20);
      let ry = right.y + (isRightCompact ? 12 : 16);
      ctx.textAlign = "left";
      ctx.fillStyle = PALETTE.ink;
      ctx.font = isRightCompact ? "bold 9.5px sans-serif" : "bold 11px sans-serif";
      ctx.fillText(
        isRightCompact
          ? `Grad Var (tau=${sim.tau.toFixed(2)}, 1/tau=${(1 / sim.tau).toFixed(1)})`
          : `Gradient Variance (tau = ${sim.tau.toFixed(2)}, 1/tau = ${(1 / sim.tau).toFixed(2)})`,
        rx,
        ry
      );
      ry += isRightCompact ? 15 : 21;

      const minLogVar = -3.0;
      const maxLogVar = 1.2;
      const varBarWidth = (v: number) =>
        v <= 0 ? 0 : rw * clamp((Math.log10(v) - minLogVar) / (maxLogVar - minLogVar), 0, 1);
      const rW = varBarWidth(gumbelRes.reinforceGradVar);
      const gW = varBarWidth(gumbelRes.gumbelGradVar);
      const barH = isRightCompact ? 10 : 13;

      ctx.fillStyle = PALETTE.ink;
      ctx.font = isRightCompact ? "9px sans-serif" : "10px sans-serif";
      ctx.fillText(`REINFORCE Var: ${gumbelRes.reinforceGradVar.toFixed(3)}`, rx, ry);
      ry += 3;
      ctx.fillStyle = PALETTE.soft;
      ctx.fillRect(rx, ry, rw, barH);
      ctx.fillStyle = PALETTE.amber;
      ctx.fillRect(rx, ry, rW, barH);
      ry += barH + (isRightCompact ? 13 : 17);

      ctx.fillStyle = PALETTE.ink;
      ctx.fillText(`Gumbel Pathwise Var: ${gumbelRes.gumbelGradVar.toFixed(3)}`, rx, ry);
      ry += 3;
      ctx.fillStyle = PALETTE.soft;
      ctx.fillRect(rx, ry, rw, barH);
      ctx.fillStyle = PALETTE.blue;
      ctx.fillRect(rx, ry, gW, barH);

      // Fixed log10 scale ticks (10^-2 .. 10^1)
      const varTicks = rw >= 120
        ? [
            { log: -2, label: "10\u207b\u00b2" },
            { log: -1, label: "10\u207b\u00b9" },
            { log: 0, label: "10\u2070" },
            { log: 1, label: "10\u00b9" }
          ]
        : [
            { log: -2, label: "10\u207b\u00b2" },
            { log: 0, label: "10\u2070" },
            { log: 1, label: "10\u00b9" }
          ];
      ctx.fillStyle = PALETTE.mute;
      ctx.font = "8px ui-monospace, monospace";
      ctx.textBaseline = "top";
      ctx.textAlign = "center";
      let lastTickX = -Infinity;
      for (const tk of varTicks) {
        const tx = clamp(rx + ((tk.log - minLogVar) / (maxLogVar - minLogVar)) * rw, rx + 8, rx + rw - 8);
        if (tx - lastTickX < 28) continue;
        ctx.fillText(tk.label, tx, ry + barH + 2);
        lastTickX = tx;
      }
      ctx.textAlign = "left";
      ctx.textBaseline = "alphabetic";
      ry += barH + (isRightCompact ? 18 : 22);

      const gMag = Math.hypot(
        gumbelRes.gumbelGradMean[0],
        gumbelRes.gumbelGradMean[1],
        gumbelRes.gumbelGradMean[2]
      );
      ctx.fillStyle = PALETTE.sub;
      ctx.font = isRightCompact ? "9px sans-serif" : "10px sans-serif";
      if (ry + 6 <= right.y + right.h) {
        ctx.fillText(
          `Exact g0: ${gumbelRes.exactGrad[0].toFixed(3)} | Pathwise g0: ${gumbelRes.gumbelGradMean[0].toFixed(3)}`,
          rx,
          ry
        );
      }
      ry += isRightCompact ? 12 : 15;
      if (ry + 6 <= right.y + right.h) {
        ctx.fillText(
          `|E[grad]| Mag: ${gMag.toFixed(3)} | Argmax: [${gumbelRes.hardArgmaxCounts.join(",")}]`,
          rx,
          ry
        );
      }
      ry += isRightCompact ? 14 : 18;

      // Mini categorical sample-mean probability bars when space allows
      if (ry + 32 <= right.y + right.h) {
        ctx.fillStyle = PALETTE.ink;
        ctx.font = isRightCompact ? "bold 9px sans-serif" : "bold 10px sans-serif";
        ctx.fillText("Sample Mean Cat Probs", rx, ry);
        ry += 6;
        const gap = 6;
        const colW = Math.max(24, (rw - gap * 2) / 3);
        const catLabels = ["Cat 0", "Cat 1", "Cat 2"];
        const catColors = [PALETTE.blue, PALETTE.purple, PALETTE.green];
        const maxBarH = Math.max(8, Math.min(20, right.y + right.h - ry - 14));
        for (let i = 0; i < 3; i++) {
          const bx = rx + i * (colW + gap);
          const pVal = clamp(gumbelRes.softmaxMean[i], 0, 1);
          ctx.fillStyle = PALETTE.soft;
          ctx.fillRect(bx, ry, colW, maxBarH);
          ctx.fillStyle = catColors[i];
          ctx.fillRect(bx, ry, colW * pVal, maxBarH);
          ctx.fillStyle = PALETTE.sub;
          ctx.font = "8.5px sans-serif";
          ctx.fillText(`${catLabels[i]}:${pVal.toFixed(2)}`, bx, ry + maxBarH + 9);
        }
      }
      ctx.restore();
    } else {
      const left = drawPanelFrame(ctx, panels.left.x, panels.left.y, panels.left.w, panels.left.h, `Top-K Inclusion (k=${sim.kSelect})`, `tau=${sim.tau.toFixed(2)}`, PALETTE.blue);
      const right = drawPanelFrame(ctx, panels.right.x, panels.right.y, panels.right.w, panels.right.h, "Budget Conservation", undefined, PALETTE.purple);
      leftBounds = left;
      const isCompact = left.w < 260 || left.h < 180;
      const handleReserve = isCompact ? 46 : 48;
      const track = getHandleTrack(panels.left);

      ctx.save();
      ctx.beginPath();
      ctx.rect(left.x, left.y, left.w, left.h);
      ctx.clip();

      ctx.strokeStyle = PALETTE.line;
      ctx.lineWidth = 3;
      ctx.lineCap = "round";
      ctx.beginPath();
      ctx.moveTo(track.x0, track.y);
      ctx.lineTo(track.x1, track.y);
      ctx.stroke();

      const N = topkRes.itemScores.length;
      const topPad = 4;
      const availBarH = Math.max(24, left.h - topPad - handleReserve);
      const rowH = availBarH / N;
      const labelW = isCompact ? 34 : 74;
      const valW = 30;
      const barMaxW = Math.max(40, left.w - labelW - valW - 22);
      const startX = left.x + 8;

      let lastLabelY = -Infinity;
      const minLabelGap = rowH < 8 ? 8.5 : 9.5;
      for (let i = 0; i < N; i++) {
        const y = left.y + topPad + i * rowH;
        const centerY = y + rowH * 0.5;
        const showRowLabel = centerY - lastLabelY >= minLabelGap;
        if (showRowLabel) lastLabelY = centerY;
        const inc = clamp(topkRes.relaxedInclusion[i], 0, 1);
        const hard = topkRes.exactHardMask[i];

        ctx.fillStyle = PALETTE.sub;
        ctx.font = rowH < 8 ? "7px sans-serif" : isCompact ? "8.5px sans-serif" : "9.5px sans-serif";
        ctx.textAlign = "right";
        ctx.textBaseline = "middle";
        if (showRowLabel) {
          ctx.fillText(isCompact ? `I${i}` : `Item ${i} (${topkRes.itemScores[i].toFixed(1)})`, startX + labelW - 4, centerY);
        }

        const bx = startX + labelW;
        const bh = Math.max(3, rowH - 2.5);
        const by = y + (rowH - bh) * 0.5;
        ctx.fillStyle = PALETTE.soft;
        ctx.fillRect(bx, by, barMaxW, bh);
        ctx.fillStyle = PALETTE.blue;
        ctx.fillRect(bx, by, barMaxW * inc, bh);

        if (hard === 1) {
          ctx.strokeStyle = PALETTE.orange;
          ctx.lineWidth = 1.4;
          ctx.strokeRect(bx - 1, by - 1, barMaxW + 2, bh + 2);
        }

        ctx.fillStyle = PALETTE.ink;
        ctx.textAlign = "left";
        if (showRowLabel) {
          ctx.fillText(inc.toFixed(2), bx + barMaxW + 4, centerY);
        }
      }
      ctx.restore();

      ctx.save();
      ctx.beginPath();
      ctx.rect(right.x, right.y, right.w, right.h);
      ctx.clip();

      const rx = right.x + 12;
      let ry = right.y + (isCompact ? 16 : 22);
      const sumInc = topkRes.relaxedInclusion.reduce((a, b) => a + b, 0);
      ctx.fillStyle = PALETTE.ink;
      ctx.textAlign = "left";
      ctx.font = isCompact ? "bold 10px sans-serif" : "bold 12px sans-serif";
      ctx.fillText(`Target Budget k: ${sim.kSelect}`, rx, ry);
      ry += isCompact ? 16 : 19;
      ctx.fillStyle = PALETTE.green;
      ctx.fillText(`Sum of Prob: ${sumInc.toFixed(3)}`, rx, ry);
      ry += isCompact ? 18 : 22;

      ctx.fillStyle = PALETTE.sub;
      ctx.font = isCompact ? "9px sans-serif" : "10px sans-serif";
      if (ry + 10 <= right.y + right.h) {
        ctx.fillText("High tau: smooth overlap", rx, ry);
      }
      ry += isCompact ? 13 : 16;
      if (ry + 10 <= right.y + right.h) {
        ctx.fillText("Low tau: crisp top-k mask", rx, ry);
      }
      ry += isCompact ? 13 : 16;
      if (ry + 10 <= right.y + right.h) {
        ctx.fillText("Orange box = exact hard top-k", rx, ry);
      }
      ctx.restore();
    }

    const handles = labD5GumbelSubsetSampling.getHandles
      ? labD5GumbelSubsetSampling.getHandles(safe, state)
      : [];
    for (const h of handles) {
      drawDragHandle(ctx, h, {
        hovered: isHandleFocused(state, h.id) || state.hoveredHandle === h.id,
        active: state.activeHandle === h.id,
        accent: PALETTE.blue,
        bounds: leftBounds
      });
    }
  },

  Inspector: LabD5Inspector
};
