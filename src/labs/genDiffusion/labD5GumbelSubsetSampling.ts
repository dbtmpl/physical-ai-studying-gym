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
      body: "Imagine a robotic arm picking one of three gripper modes (`Cat 0`, `Cat 1`, or `Cat 2`) to grasp a slippery object. A neural network scores each option with an unnormalized number called a **logit**, written $s_i$ where the subscript $i$ indexes the three choices. Choosing the winning mode with a hard `argmax` acts like a staircase step that stays completely flat everywhere except at sudden jumps. Because a flat step has zero slope, standard backpropagation cannot tell the network how to adjust $s_i$ to improve future grasps.\n\nLook at the left panel (top on mobile) right now. The equilateral triangle is the **2-simplex**, the set of all probability triples $(y_0, y_1, y_2)$ with non-negative weights $y_i \\ge 0$ summing to `1`. Its three sharp corners represent pure one-hot picks, while its interior holds soft blends across all three modes. The 50 purple dots show relaxed draws, the orange ring marks their average, and the blue handle at the bottom tunes smoothness. On the right panel (bottom on mobile), amber and blue bars compare gradient noise above the three average mode probabilities. Next, we separate randomness from the learnable logits so gradients can enter this triangle.",
      callout: "Hard `argmax` has zero slope almost everywhere, so relaxing discrete picks onto the 2-simplex restores smooth gradient flow.",
      presetPatch: { view: "simplex", tau: 2.2, logit0: 1.0, kSelect: 3 }
    },
    {
      id: "intro-2",
      kicker: "Reparameterization",
      title: "The Gumbel-Max Trick",
      body: "Slide 1 showed why a hard choice blocks gradients, yet another obstacle sits right behind it: picking a mode randomly is a dice roll, and you cannot take a derivative through a dice roll directly. We need a way to pull randomness out of the network's weights so the sampling step becomes a fixed mathematical formula of the logits $s_i$. Without that separation, we would be stuck with noisy black-box trial and error.\n\nThe **Gumbel-Max trick** solves this by drawing independent uniform numbers $u_i$ between `0` and `1` and transforming each into **Gumbel noise**, $g_i = -\\ln(-\\ln u_i)$. Here $g_i$ follows a skewed bell curve from extreme-value statistics that models the maximum of random fluctuations. Remarkably, adding $g_i$ to each logit $s_i$ and picking the largest total, $\\arg\\max_i (s_i + g_i)$, produces an exact categorical draw matching `softmax(s)`. Just like the Gaussian reparameterization trick in [Lab D.2](#lab=vae-hierarchical-iwae-flow-priors), every source of randomness now enters from outside the learnable parameters. Next, we replace that final hard `argmax` cliff with a smooth slope.",
      callout: "Adding external Gumbel noise $g_i$ to each logit $s_i$ isolates randomness outside the learnable parameters.",
      presetPatch: { view: "simplex", tau: 1.2, logit0: 1.2, kSelect: 3 }
    },
    {
      id: "intro-3",
      kicker: "Continuous Relaxation",
      title: "Gumbel-Softmax on the Probability Simplex",
      body: "Slide 2 moved randomness outside the logits with $s_i + g_i$, yet taking `argmax` over those noisy scores still leaves a flat staircase with zero derivative. To build a trainable bridge, the **Gumbel-Softmax relaxation** (also called the **Concrete distribution**) swaps hard `argmax` for a temperature-scaled softmax. A positive dial called **temperature**, written $\\tau > 0$, divides every noisy logit before exponentiating, producing a smooth probability vector $y_i$ inside the 2-simplex.\n\nWhy is this single dial so interesting? When $\\tau$ is warm (such as `2.20` on Slide 1), dividing by $\\tau$ shrinks the gaps between competing scores and pulls the 50 purple dots into the middle of the triangle as soft fractional mixtures. Those blends never exist on real discrete hardware, creating an approximation artifact called **relaxation bias**. Cooling $\\tau$ down toward `0.45` (shown now on screen) magnifies the winning margin and snaps the purple cloud toward the sharp one-hot corners, shrinking bias. Next, we inspect the hidden cost of cooling $\\tau$ too far.",
      callout: "Cooling temperature $\\tau$ pushes relaxed purple dots out of the soft interior toward the discrete one-hot corners.",
      presetPatch: { view: "simplex", tau: 0.45, logit0: 1.2, kSelect: 3 }
    },
    {
      id: "intro-4",
      kicker: "Bias vs Variance",
      title: "Pathwise Jacobian vs REINFORCE Score Function",
      body: "Slide 3 showed that cooling temperature $\\tau$ makes relaxed samples nearly discrete, so you might wonder why we do not set $\\tau$ near zero immediately. Look at the two horizontal variance bars in the right panel while evaluating reward vector $r = [1, 0, -1]$. The amber bar shows **REINFORCE**, a score-function estimator that avoids differentiating through sampling and stays unbiased on average, yet single-draw reward feedback creates steady gradient noise.\n\nThe blue bar shows the **Gumbel-Softmax pathwise gradient**, which differentiates straight through softmax and multiplies every slope by $1/\\tau$. At warm temperatures, $1/\\tau$ is small and blue variance stays tiny at the price of relaxation bias. At cold $\\tau = 0.25$ on screen right now, the softmax cliff turns razor-sharp and $1/\\tau$ inflates blue variance past amber REINFORCE, echoing the score-function basics in [Lab M.1](#lab=bayes-decision-kl-divergence). Next, we scale from one winner to $k$ distinct items.",
      callout: "Cooling $\\tau$ trims relaxation bias, yet the $1/\\tau$ Jacobian factor can drive pathwise variance above unbiased REINFORCE.",
      presetPatch: { view: "simplex", tau: 0.25, logit0: 1.5, kSelect: 3 }
    },
    {
      id: "intro-5",
      kicker: "Combinatorial Subsets",
      title: "Differentiable Top-K Subset Selection",
      body: "Slides 1 through 4 focused on choosing a single winner out of three categories. Many robotics pipelines face a broader problem: activating a sparse budget of $k$ distinct items out of $N$ candidates, such as selecting the three best cameras out of eight sensors (`Item 0` through `Item 7`). Hard sorting is piecewise constant and blocks gradients just like `argmax`, so neural routing needs a smooth relaxation that picks $k$ items without duplicates.\n\nLook at the switched Top-K Subset view right now. Each horizontal blue bar shows a candidate's continuous **inclusion probability** $p_i$ in $[0, 1]$, built by running $k$ sequential softmax rounds while suppressing prior winners. Orange outlines mark the exact discrete top-$k$ set, and the right panel tracks **subset cardinality**, $\\sum_{i=1}^8 p_i = k$. Normalization preserves that budget at every temperature, feeding into [Lab 2.3](#lab=agentic-cad-grpo) and [Lab D.6](#lab=sinkhorn-birkhoff-ot-permutations).",
      callout: "Differentiable top-k sampling relaxes hard subset masks into smooth inclusion bars whose total always equals the budget $k$.",
      presetPatch: { view: "topk", tau: 0.8, logit0: 1.2, kSelect: 3 }
    }
  ],

  steps: [
    {
      id: "step-1",
      title: "Cool Temperature to Vertex Concentration",
      body: "Now put Slide 3's temperature dial to work on the live 2-simplex. Right now, the sampler starts in a warm, heavily blurred regime where dividing noisy logits $(s_i + g_i)$ by a large $\\tau$ compresses every gap between the three modes. As a result, all 50 purple dots hover near the center of the triangle, representing unrealistic fractional mixtures rather than crisp single-actuator choices.\n\nUse the blue handle on the simplex track or the Temperature slider to transition the sampler out of the blurred interior into a sharp, near-discrete regime. Watch the purple sample cloud migrate into the three one-hot corners and observe how the orange sample-mean ring shifts toward the highest-scoring category (`Cat 0`). Notice also what happens to the right-panel gradient variance bars as the sample cloud sharpens.",
      tryPrompt: "Transition the 2-simplex sampler from a blurred interior cloud into a sharp near-discrete regime concentrated tightly at the one-hot vertices.",
      presetPatch: { view: "simplex", tau: 2.2, logit0: 1.0, kSelect: 3 },
      visibleControls: ["tau", "logit0"],
      visibleLayers: ["simplex"],
      focusHandles: ["sim-handle"],
      whyExplanation: "You just eliminated heavy relaxation bias in the Concrete simplex sampler. Reducing $\\tau$ magnifies the numerical gap between the winning noisy logit and its rivals inside the exponential function, collapsing soft interior mixtures onto one-hot triangle corners where forward samples behave like true discrete choices.",
      takeaway: "Cooling temperature transforms smooth interior mixtures into sharp near-one-hot samples at the simplex corners.",
      goal: {
        prompt: "Concentrate the purple sample cloud tightly onto the discrete one-hot corners of the 2-simplex.",
        hint: "Drag the blue handle leftward (or reduce Temperature tau) so winning noisy logit margins expand inside softmax.",
        check: (sim: LabD5Sim) => sim.view === "simplex" && sim.tau <= 0.45,
        progressText: (sim: LabD5Sim) => {
          const res = computeGumbelSimplex({
            logits: [sim.logit0, 0.4, -0.8],
            tau: sim.tau,
            numSamples: 50,
            seed: 42
          });
          return `tau = ${sim.tau.toFixed(2)} | Cat 0 Mean: ${res.softmaxMean[0].toFixed(2)}`;
        }
      },
      formalization: {
        label: "Gumbel-Softmax Relaxation",
        formula: "y_i = \\frac{\\exp((s_i + g_i)/\\tau)}{\\sum_j \\exp((s_j + g_j)/\\tau)}",
        citations: ["jang2017gumbel", "lippe2025uvadlc"]
      },
      microCheck: {
        question: "A discrete policy trains with Gumbel-Softmax over three robot gaits. If you anneal temperature $\\tau$ close to zero, how do the relaxed outputs $y$ behave inside the 2-simplex?",
        options: [
          "They spread evenly across the entire triangle interior to maximize entropy.",
          "They snap tightly onto the discrete one-hot vertices, matching hard categorical draws.",
          "They collapse onto the uniform center point $(1/3, 1/3, 1/3)$ regardless of logits.",
          "The Gumbel noise terms $g_i$ vanish so the same vertex is always chosen deterministically."
        ],
        correctIndex: 1,
        hint: "Think about what dividing $(s_i + g_i)$ by a tiny positive number does to the largest score inside softmax.",
        explanation: "Dividing noisy logits by a very small $\\tau$ amplifies the gap between the maximum entry and all others. Softmax then pushes nearly `100%` of the weight onto the winning vertex while still keeping stochasticity from the Gumbel noise."
      }
    },
    {
      id: "step-2",
      title: "Pathwise 1/tau Variance Blowup",
      body: "Step 1 showed how cooling $\\tau$ sharpens samples onto the corners, yet that crispness creates a severe numerical artifact for optimization. Look closely at the right panel right now. Starting in a cold regime, the blue Gumbel Pathwise variance bar sits almost four times higher than the amber REINFORCE bar, even though pathwise gradients are normally chosen for their stability.\n\nWhy does the blue bar explode at cold temperatures? Differentiating through a steep softmax cliff introduces a $1/\\tau$ multiplier that turns tiny random Gumbel perturbations into violent gradient spikes. Adjust the temperature control to calm that Jacobian slope until blue pathwise variance drops well below the amber REINFORCE baseline, showing why real training schedules start warm before cooling gradually.",
      tryPrompt: "Calm the softmax Jacobian slope until blue Gumbel pathwise gradient variance falls well below the amber REINFORCE baseline.",
      presetPatch: { view: "simplex", tau: 0.35, logit0: 1.2, kSelect: 3 },
      bridgePages: [
        {
          id: "bridge-2",
          kicker: "Jacobian Scaling",
          title: "Why Very Low Temperature Hurts Gradients",
          body: "Step 1 proved that small $\\tau$ shrinks the visual gap between relaxed samples and discrete corners. Now connect that geometry to the chain rule that updates neural network weights. Differentiating the expected reward $y \\cdot r$ with respect to logit $s_i$ produces the exact pathwise gradient $(y_i / \\tau)(r_i - y \\cdot r)$, where $r_i$ is the payoff of choice $i$.\n\nNotice the explicit $1/\\tau$ factor sitting right in front. Whenever a sample lands near a sharp decision boundary between two corners, small changes in Gumbel noise $g$ swing the slope wildly and inflate gradient variance far past unbiased REINFORCE. That is why practical architectures begin training at a warmer temperature for steady gradient updates and anneal $\\tau$ downward only as logits mature. Next, watch the blue variance bar drop below amber as you warm the sampler.",
          callout: "Watch the blue Gumbel pathwise bar shrink below the amber REINFORCE bar as the $1/\\tau$ slope calms down."
        }
      ],
      visibleControls: ["tau", "logit0"],
      visibleLayers: ["variance"],
      focusHandles: ["sim-handle"],
      whyExplanation: "You just resolved the cold-temperature Jacobian instability of Gumbel-Softmax. Increasing $\\tau$ flattens the softmax transition cliff and cuts the explicit $1/\\tau$ chain-rule factor, shrinking blue pathwise gradient variance far below unbiased REINFORCE while accepting a modest amount of continuous relaxation bias.",
      takeaway: "Warm temperatures keep pathwise gradient variance calm, whereas cold temperatures shrink bias at the risk of $1/\\tau$ variance spikes.",
      goal: {
        prompt: "Stabilize the pathwise estimator so its gradient variance falls well under half of the amber REINFORCE variance.",
        hint: "Move the blue handle rightward (or warm Temperature tau) to reduce the $1/\\tau$ Jacobian factor and watch the blue bar shorten below amber.",
        check: (sim: LabD5Sim) => sim.view === "simplex" && sim.tau >= 0.9,
        progressText: (sim: LabD5Sim) => {
          const res = computeGumbelSimplex({
            logits: [sim.logit0, 0.4, -0.8],
            tau: sim.tau,
            numSamples: 50,
            seed: 42
          });
          return `Pathwise Var: ${res.gumbelGradVar.toFixed(3)} vs REINFORCE: ${res.reinforceGradVar.toFixed(3)}`;
        }
      },
      formalization: {
        label: "Pathwise Logit Gradient",
        formula: "\\frac{\\partial (y \\cdot r)}{\\partial s_i} = \\frac{y_i}{\\tau} (r_i - y \\cdot r)",
        citations: ["jang2017gumbel", "lippe2025uvadlc"]
      },
      microCheck: {
        question: "An engineer trains a discrete latent model with Gumbel-Softmax fixed at a very cold $\\tau = 0.05$ from epoch 1, and the training loss oscillates wildly. What is the root cause?",
        options: [
          "Cold temperature makes the estimator biased toward uniform probabilities.",
          "The $1/\\tau$ factor in the softmax Jacobian amplifies sample fluctuations into high-variance gradient spikes.",
          "Cold temperature turns softmax outputs negative and violates simplex normalization.",
          "Cold temperature removes the reward signal $r_i$ from the chain rule."
        ],
        correctIndex: 1,
        hint: "Inspect how temperature $\\tau$ appears in the denominator of $\\partial(y \\cdot r)/\\partial s_i$.",
        explanation: "Differentiating through $(s_i + g_i)/\\tau$ pulls a $1/\\tau$ factor straight into the gradient. At $\\tau = 0.05$, that twentyfold slope multiplier magnifies noise whenever samples sit near a boundary, destabilizing optimization."
      }
    },
    {
      id: "step-3",
      title: "Relaxed Top-K Subset Matching",
      body: "Now we shift from choosing one actuator on a triangle to selecting a sparse bank of $k = 3$ active sensors out of eight ranked candidates (`Item 0` through `Item 7`). Each horizontal blue bar shows that candidate's continuous inclusion probability $p_i \\in [0, 1]$, while the orange outlines mark the true discrete top-$k$ subset.\n\nRight now, the sampler starts warm, so probability mass leaks across all eight bars (`Item 0` barely passes half probability while low-scoring `Item 7` still collects noticeable weight). Adjust the temperature control to sharpen the relaxed selection so probability concentrates strongly inside the orange exact-mask boxes and drains away from the bottom-ranked tail items.",
      tryPrompt: "Sharpen the relaxed top-k inclusion bars so probability mass concentrates inside the orange exact boxes and drains from the lowest-ranked tail items.",
      presetPatch: { view: "topk", tau: 1.2, logit0: 1.2, kSelect: 3 },
      bridgePages: [
        {
          id: "bridge-3",
          kicker: "Subsets",
          title: "Selecting k Items Differentiably",
          body: "Steps 1 and 2 explored single-choice categorical sampling on the 2-simplex. Real sensor routing, sparse attention, and feature selection often require choosing $k$ distinct items out of $N$ without replacement. A naive trick of taking $k$ independent softmax draws would repeatedly pick the same top-scoring item.\n\nInstead, differentiable top-$k$ relaxation runs $k$ sequential temperature-scaled softmax passes. After each pass, it subtracts a large penalty proportional to the probability just assigned, smoothly masking out earlier winners so subsequent rounds focus on the next best candidates. A final bounded rescaling keeps every inclusion weight $p_i$ inside $[0, 1]$ while locking their sum strictly to $k$. Next, cool $\\tau$ in Top-K Subset view and watch the blue bars snap cleanly toward the orange discrete mask.",
          callout: "Sequential masked softmax passes select $k$ distinct items without replacement while keeping gradients alive."
        }
      ],
      visibleControls: ["view", "tau", "kSelect"],
      visibleLayers: ["topk"],
      focusHandles: ["sim-handle"],
      whyExplanation: "You just tightened a continuous top-k subset relaxation toward the exact discrete mask. Cooling $\\tau$ steepens every sequential softmax round, driving weight upward onto the top three ranked items while starving the lowest-scoring tail candidates near zero without ever breaking smooth differentiability.",
      takeaway: "Cooling temperature pulls continuous top-k inclusion weights tightly onto the exact combinatorial winners while preserving gradients.",
      goal: {
        prompt: "Sharpen the top-k relaxation until the top-ranked candidates dominate inside the orange boxes and the bottom tail drains near zero.",
        hint: "Cool Temperature tau leftward (via the blue handle or slider) in Top-K Subset view and watch the bottom blue bars shrink toward `0.00`.",
        check: (sim: LabD5Sim) => sim.view === "topk" && sim.tau <= 0.35,
        progressText: (sim: LabD5Sim) => {
          const res = computeTopKSubsetSampling({
            scores: [2.2, 1.8, 1.3, 0.9, 0.3, -0.2, -0.8, -1.4],
            kSelect: sim.kSelect,
            tau: sim.tau
          });
          return `Top Item: ${res.relaxedInclusion[0].toFixed(2)} | Tail Item: ${res.relaxedInclusion[7].toFixed(2)}`;
        }
      },
      formalization: {
        label: "Cardinality Constraint",
        formula: "\\sum_{i=1}^N \\tilde{p}_i = k, \\quad \\tilde{p}_i \\in [0, 1]",
        citations: ["jang2017gumbel", "lippe2025uvadlc"]
      },
      microCheck: {
        question: "Why does a differentiable top-k layer subtract previously assigned weight between sequential softmax passes instead of simply multiplying one softmax vector by $k$?",
        options: [
          "Multiplying one softmax vector by $k$ can exceed `1.0` on top items and fails to model selection without replacement.",
          "Sequential passes are required to make all eight candidate scores identical.",
          "One softmax vector cannot be differentiated with respect to item scores.",
          "Subtracting weight removes the temperature parameter $\\tau$ from the layer."
        ],
        correctIndex: 0,
        hint: "Check what happens if a single item has softmax probability `0.6` and you multiply by $k = 3$.",
        explanation: "Scaling one softmax by $k$ would give winning items invalid weights above `1.0` rather than choosing $k$ distinct items. Masking out prior winners across $k$ passes models sampling without replacement while respecting $p_i \\in [0, 1]$."
      }
    },
    {
      id: "step-4",
      title: "Subset Cardinality Conservation",
      body: "In Step 3, you sharpened the selection for a fixed three-sensor budget, and you may have noticed the green `Sum of Prob` line on the right panel holding steady. Real robots often change compute budgets on the fly, activating only a few sensors during quiet cruising and expanding to half or more of the sensor suite during cluttered navigation.\n\nRight now, the layer runs at a crisp temperature with only two active slots, so `Target Budget k: 2` matches `Sum of Prob: 2.000`. Expand the active budget until at least half of the eight available candidates are enclosed by orange exact-mask outlines, and verify that the continuous inclusion probabilities conserve the new expected cardinality identically.",
      tryPrompt: "Expand the active subset budget to at least half of the eight candidates and verify that total inclusion probability tracks the expanded orange mask.",
      presetPatch: { view: "topk", tau: 0.3, logit0: 1.2, kSelect: 2 },
      bridgePages: [
        {
          id: "bridge-4",
          kicker: "Budget Conservation",
          title: "Scaling Relaxed Inclusion Mass",
          body: "Standard single-choice probabilities on the 2-simplex always sum to `1.0` because exactly one category wins. When selecting a $k$-element subset, every item carries a binary membership indicator $m_i \\in \\{0, 1\\}$ that sums to $k$. By linearity of expectation, the sum of marginal inclusion probabilities $\\sum_i \\mathbb{E}[m_i]$ must also equal $k$ exactly.\n\nIn the relaxed layer, clamped rescaling after the $k$ masked passes enforces both constraints at once: no individual bar can exceed `1.0`, and the green `Sum of Prob` readout locks to $k$ across every temperature from blurry to crisp. This conservation law carries directly into [Lab D.6](#lab=sinkhorn-birkhoff-ot-permutations), where every row and column of a matching matrix must sum to `1` simultaneously.",
          callout: "Notice that `Sum of Prob` locks onto `Target Budget k` identically at every budget and temperature."
        }
      ],
      visibleControls: ["kSelect", "tau"],
      visibleLayers: ["topk"],
      focusHandles: ["sim-handle"],
      whyExplanation: "You just confirmed exact cardinality conservation across a changing subset budget. Expanding the target slot count executes additional masked softmax rounds and shifts the bounded normalization sum to match the new $k$, widening the orange exact-mask outlines while keeping total continuous inclusion mass equal to the active budget.",
      takeaway: "Differentiable top-k layers conserve exact expected subset size $\\sum_i p_i = k$ across every budget and temperature.",
      goal: {
        prompt: "Expand the active subset budget to include at least half of the eight candidates while maintaining exact cardinality balance.",
        hint: "Raise the Subset Size k slider until at least four items show orange outlines and confirm Sum of Prob matches that count.",
        check: (sim: LabD5Sim) => sim.view === "topk" && sim.kSelect >= 4,
        progressText: (sim: LabD5Sim) => `Active Budget: ${sim.kSelect} of 8 candidates`
      },
      formalization: {
        label: "Expected Cardinality",
        formula: "\\sum_{i=1}^N \\bar{p}_i = k",
        citations: ["jang2017gumbel", "lippe2025uvadlc"]
      },
      microCheck: {
        question: "A perception network uses a differentiable top-k layer to pick $k = 5$ LiDAR sectors out of $N = 16$ at warm temperature $\\tau = 1.5$. What must the sum of all 16 relaxed inclusion probabilities equal?",
        options: [
          "Always `1.0`, because probabilities across all 16 sectors must form one categorical distribution.",
          "Exactly `5.0`, matching the target subset cardinality $k$ regardless of temperature.",
          "Exactly `16.0`, because every candidate sector is scored during forward inference.",
          "Roughly `1.5`, scaling linearly with the relaxation temperature $\\tau$."
        ],
        correctIndex: 1,
        hint: "Think about the expected count of active `1` indicators inside any $k$-element binary mask.",
        explanation: "Every valid binary mask of size $k$ has exactly $k$ ones, so by linearity of expectation the marginal inclusion probabilities always sum to $k = 5$, even when smoothed at warm temperature."
      }
    }
  ],

  masteryQuiz: [
    {
      id: "quiz-1",
      title: "Discrete Bottleneck",
      kicker: "Gradients",
      question: "A robot planner outputs three actuator logits $s = [s_0, s_1, s_2]$ and chooses an action with hard `argmax`. Why does standard backpropagation fail to train the encoder upstream of `argmax`?",
      options: [
        "Hard `argmax` requires inverting a dense matrix at every training step.",
        "Hard `argmax` is piecewise constant, so its derivative is zero almost everywhere and undefined at ties.",
        "Hard `argmax` always outputs uniform weights $(1/3, 1/3, 1/3)$ regardless of logits.",
        "Hard `argmax` cannot be evaluated deterministically on GPU hardware."
      ],
      correctIndex: 1,
      hint: "Picture the slope along the flat steps of a staircase function.",
      explanation: "Because tiny changes to a logit do not alter which category wins away from a tie, the local derivative of `argmax` is zero almost everywhere, starving upstream weights of any learning signal."
    },
    {
      id: "quiz-2",
      title: "Gumbel Sampling Formula",
      kicker: "Reparameterization",
      question: "To run the Gumbel-Max reparameterization trick from uniform random draws $u \\sim \\mathrm{Uniform}(0, 1)$, which inverse-CDF transform produces standard $\\mathrm{Gumbel}(0, 1)$ noise $g$?",
      options: [
        "$g = \\ln(u)$",
        "$g = -\\ln(u)$",
        "$g = 2u - 1$",
        "$g = -\\ln(-\\ln u)$"
      ],
      correctIndex: 3,
      hint: "Solve $u = F(g) = \\exp(-\\exp(-g))$ for $g$ by taking natural logarithms twice.",
      explanation: "Inverting the Gumbel cumulative distribution $u = \\exp(-\\exp(-g))$ gives $\\ln u = -\\exp(-g)$, and taking a second logarithm yields $g = -\\ln(-\\ln u)$."
    },
    {
      id: "quiz-3",
      title: "Temperature Tradeoff",
      kicker: "Bias vs Variance",
      question: "During Gumbel-Softmax training, an engineer raises temperature $\\tau$ from `0.20` to `1.80`. How do both sample geometry and pathwise gradient variance respond?",
      options: [
        "Samples shift away from discrete vertices into the simplex interior, while pathwise gradient variance decreases sharply.",
        "Samples snap harder onto discrete one-hot corners, while pathwise gradient variance explodes.",
        "Both relaxation bias and pathwise gradient variance drop identically to zero.",
        "Gumbel perturbations vanish and samples become deterministic."
      ],
      correctIndex: 0,
      hint: "Recall both how $\\tau$ smooths softmax margins and how $1/\\tau$ scales the pathwise Jacobian.",
      explanation: "Warming $\\tau$ shrinks differences between noisy logits so samples move into the soft interior (more bias), while shrinking the $1/\\tau$ Jacobian factor so pathwise gradient variance drops dramatically."
    },
    {
      id: "quiz-4",
      title: "Pathwise vs Score Function",
      kicker: "Estimators",
      question: "How does the Gumbel-Softmax pathwise estimator differ fundamentally from the REINFORCE score-function estimator on discrete reward optimization?",
      options: [
        "REINFORCE is biased at every temperature, whereas Gumbel-Softmax is strictly unbiased for all $\\tau > 0$.",
        "Both estimators achieve zero gradient variance even with a single Monte Carlo sample.",
        "Gumbel-Softmax introduces controllable relaxation bias at positive $\\tau$ in exchange for low-variance pathwise derivatives through the sample.",
        "REINFORCE differentiates directly through hard `argmax` without using log-probabilities."
      ],
      correctIndex: 2,
      hint: "Compare unbiased black-box reward weighting against differentiating through a smooth relaxation.",
      explanation: "REINFORCE evaluates the exact discrete choice and stays unbiased, but suffers high variance without baselines. Gumbel-Softmax relaxes the choice continuously, trading modest bias at positive $\\tau$ for smooth pathwise gradients."
    },
    {
      id: "quiz-5",
      title: "Top-K Subset Conservation",
      kicker: "Subsets",
      question: "A sparse routing layer uses differentiable top-$k$ sampling to select $k = 4$ experts out of $N = 12$. Which invariant must the relaxed inclusion probabilities $p_1, \\dots, p_{12}$ satisfy at every temperature?",
      options: [
        "Each $p_i \\in [0, 1]$ and $\\sum_{i=1}^{12} p_i = 1$.",
        "Each $p_i \\in [0, 1]$ and $\\sum_{i=1}^{12} p_i = 4$.",
        "Each $p_i \\ge 0$ and $\\sum_{i=1}^{12} p_i = 12$.",
        "Each $p_i$ equals $4/12$ regardless of candidate scores."
      ],
      correctIndex: 1,
      hint: "Sum the expected values of 12 binary indicators when exactly 4 experts are chosen.",
      explanation: "Each binary indicator lies in $\\{0, 1\\}$ and any valid subset has exactly $k = 4$ active experts, so marginal inclusion probabilities satisfy $p_i \\in [0, 1]$ and $\\sum_i p_i = k = 4$."
    }
  ],

  diveDeeper: [
    {
      id: "dd-intro-1",
      slideId: "intro-1",
      title: "Why Piecewise-Constant Argmax Kills Backpropagation",
      category: "theory",
      markdown: "A categorical decision $z = \\mathrm{one\\_hot}(\\arg\\max_i s_i)$ maps $\\mathbb{R}^K$ onto the $K$ vertices of the $(K-1)$-simplex $\\Delta^{K-1} = \\{y \\in \\mathbb{R}_+^K : \\sum_i y_i = 1\\}$. Inside every open decision region where a single logit dominates, the Jacobian $\\partial z / \\partial s$ is identically the zero matrix, and along tie hyperplanes $s_i = s_j$ it is a Dirac delta spike. Relaxing $z$ from the vertices into the interior of $\\Delta^{K-1}$ turns the discrete bottleneck into a smooth differentiable map [@jang2017gumbel; @lippe2025uvadlc].",
      formula: "\\Delta^{K-1} = \\left\\{ y \\in \\mathbb{R}^K : y_i \\ge 0,\\; \\sum_{i=1}^K y_i = 1 \\right\\}",
      citations: ["jang2017gumbel", "lippe2025uvadlc"]
    },
    {
      id: "dd-intro-2",
      slideId: "intro-2",
      title: "Proof Sketch of the Gumbel-Max Categorical Identity",
      category: "theory",
      markdown: "Let $g_1, \\dots, g_K \\stackrel{\\text{i.i.d.}}{\\sim} \\mathrm{Gumbel}(0, 1)$ with CDF $F(x) = \\exp(-e^{-x})$ and density $f(x) = \\exp(-x - e^{-x})$. Category $k$ wins the perturbed maximum iff $s_j + g_j < s_k + g_k$ for all $j \\neq k$. Integrating the product of CDFs over $g_k$ yields $P(k = \\arg\\max_j (s_j + g_j)) = \\int_{-\\infty}^{\\infty} f(g_k) \\prod_{j \\neq k} F(s_k - s_j + g_k)\\,dg_k = \\exp(s_k) / \\sum_j \\exp(s_j)$. Thus Gumbel-Max isolates all stochasticity in parameter-free noise $g$ [@jang2017gumbel].",
      formula: "\\mathbb{P}\\!\\left(k = \\arg\\max_j (s_j + g_j)\\right) = \\frac{\\exp(s_k)}{\\sum_{j=1}^K \\exp(s_j)}",
      citations: ["jang2017gumbel"]
    },
    {
      id: "dd-intro-3",
      slideId: "intro-3",
      title: "The Concrete Density on the Simplex Interior",
      category: "theory",
      markdown: "Replacing `argmax` in Gumbel-Max with temperature-scaled softmax defines the **Concrete** (Gumbel-Softmax) random variable $y \\in \\Delta^{K-1}$ [@jang2017gumbel]. Its exact closed-form density on the simplex is $p_{\\pi, \\tau}(y) = (K-1)!\\,\\tau^{K-1} \\prod_{i=1}^K (\\pi_i y_i^{-\\tau-1}) / (\\sum_j \\pi_j y_j^{-\\tau})^K$, where $\\pi_i \\propto e^{s_i}$. Unlike a naive Dirichlet relaxation, its samples converge almost surely to exact categorical one-hot vectors as $\\tau \\to 0^+$ and to the uniform centroid $(1/K, \\dots, 1/K)$ as $\\tau \\to \\infty$.",
      formula: "y_i = \\frac{\\exp((s_i + g_i)/\\tau)}{\\sum_{j=1}^K \\exp((s_j + g_j)/\\tau)}, \\quad \\lim_{\\tau \\to 0^+} y = \\mathrm{one\\_hot}(\\arg\\max_j (s_j + g_j))",
      citations: ["jang2017gumbel", "lippe2025uvadlc"]
    },
    {
      id: "dd-intro-4",
      slideId: "intro-4",
      title: "Score-Function (REINFORCE) vs Pathwise Variance",
      category: "theory",
      markdown: "For an objective $J(s) = \\mathbb{E}_{z \\sim \\mathrm{Cat}(\\theta)}[z \\cdot r]$ with $\\theta = \\mathrm{softmax}(s)$, REINFORCE uses the log-derivative identity $\\nabla_s J = \\mathbb{E}[(z - \\theta)(z \\cdot r)]$ [@sutton2018rl]. It is strictly unbiased and works for non-differentiable rewards, yet its variance scales with the squared reward magnitude unless variance-reducing baselines or control variates are subtracted. Gumbel-Softmax replaces $z$ with $y(s, g; \\tau)$ so gradients flow directly through $r$, cutting variance dramatically at moderate $\\tau$ at the price of relaxation bias [@jang2017gumbel].",
      formula: "\\nabla_s^{\\text{REINFORCE}} = (z - \\theta)(z \\cdot r) \\quad \\text{vs.} \\quad \\nabla_s^{\\text{GS}} = \\frac{y}{\\tau} \\odot (r - (y \\cdot r)\\mathbf{1})",
      citations: ["jang2017gumbel", "sutton2018rl"]
    },
    {
      id: "dd-intro-5",
      slideId: "intro-5",
      title: "Differentiable Top-K Subset Selection Without Replacement",
      category: "architecture",
      markdown: "Selecting $k$ distinct candidates from $N$ logits generalizes categorical sampling to the combinatorial $(N, k)$-subset polytope $[0, 1]^N \\cap \\{\\sum_i p_i = k\\}$ [@lippe2025uvadlc]. Sequential masked softmax passes (and Gumbel-Top-$k$ perturbations without replacement) approximate exact subset draws while remaining differentiable end to end. In robotics and large models, this enables learnable sensor pruning, sparse mixture-of-experts routing, and differentiable subgraph selection without resorting to high-variance policy gradients.",
      formula: "p^{(t)} = \\mathrm{softmax}\\!\\left(\\frac{s^{(t)}}{\\tau}\\right), \\quad s^{(t+1)} = s^{(t)} - \\alpha\\, p^{(t)}",
      citations: ["lippe2025uvadlc", "jang2017gumbel"]
    },
    {
      id: "dd-step-1",
      slideId: "step-1",
      title: "Straight-Through Gumbel-Softmax (ST-GS) for Discrete Forward Passes",
      category: "architecture",
      markdown: "Even at $\\tau = 0.45$, relaxed simplex samples remain slightly fractional, which can break downstream modules expecting hard discrete tokens or actuator IDs. **Straight-Through Gumbel-Softmax** resolves this by emitting the exact discrete vector $z_{\\text{hard}} = \\mathrm{one\\_hot}(\\arg\\max_i y_i)$ in the forward pass while substituting the continuous softmax Jacobian $\\partial y / \\partial s$ in the backward pass via `z = y_hard - stop_grad(y) + y` [@jang2017gumbel]. This gives discrete hardware execution during training at the cost of a gradient-mismatch bias whenever $\\tau$ is warm.",
      formula: "z_{\\text{ST}} = \\mathrm{one\\_hot}(\\arg\\max_i y_i) + y - \\mathrm{sg}(y), \\quad \\frac{\\partial z_{\\text{ST}}}{\\partial s} = \\frac{\\partial y}{\\partial s}",
      citations: ["jang2017gumbel", "lippe2025uvadlc"]
    },
    {
      id: "dd-bridge-2",
      slideId: "bridge-2",
      title: "Exact Jacobian Scaling and Temperature Annealing Schedules",
      category: "systems",
      markdown: "Because the softmax Jacobian satisfies $\\partial y_j / \\partial s_i = \\tau^{-1} y_j(\\delta_{ij} - y_i)$, the pathwise gradient norm grows as $O(1/\\tau)$ whenever a perturbed draw lands near a simplex edge where two categories compete ($y_i y_j$ is nontrivial) [@jang2017gumbel]. Production training pipelines therefore anneal $\\tau$ exponentially over steps, $\\tau(t) = \\max(\\tau_{\\min}, \\tau_0 \\exp(-\\gamma t))$ with $\\tau_{\\min} \\approx 0.5$, pairing early low-variance exploration with late low-bias sharpening.",
      formula: "\\frac{\\partial y_j}{\\partial s_i} = \\frac{1}{\\tau}\\,y_j(\\delta_{ij} - y_i), \\quad \\tau(t) = \\max(\\tau_{\\min}, \\tau_0 e^{-\\gamma t})",
      citations: ["jang2017gumbel", "lippe2025uvadlc"]
    },
    {
      id: "dd-step-2",
      slideId: "step-2",
      title: "Numerical Stability via Log-Sum-Exp Shifting and Clamped Uniforms",
      category: "systems",
      markdown: "Implementing Gumbel-Softmax cleanly on floating-point hardware requires two defensive guards [@lippe2025uvadlc]. First, uniform draws $u \\in (0, 1)$ must be clamped away from exact `0` and `1` (for example $[10^{-6}, 1 - 10^{-6}]$) so $-\\ln(-\\ln u)$ never produces `NaN` or `Infinity`. Second, dividing $(s_i + g_i)$ by small $\\tau$ easily overflows `float32` exponentials unless the per-sample maximum $\\max_j (s_j + g_j)/\\tau$ is subtracted before calling `exp`.",
      formula: "\\log y_i = \\tilde{s}_i - \\log \\sum_{j=1}^K \\exp(\\tilde{s}_j - m) - m, \\quad m = \\max_j \\tilde{s}_j",
      citations: ["lippe2025uvadlc"]
    },
    {
      id: "dd-bridge-3",
      slideId: "bridge-3",
      title: "From Single Categorical Draws to Iterative Soft Top-K",
      category: "architecture",
      markdown: "In iterative soft top-$k$ sampling, each round computes a softmax distribution $p^{(t)}$ over currently unchosen scores and accumulates marginal inclusion via $q_i \\leftarrow q_i + p_i^{(t)}(1 - q_i)$, mimicking the union probability of being chosen in at least one of $k$ rounds [@lippe2025uvadlc]. Suppressing already selected scores prevents duplicate picks while keeping every operation composed of smooth exponentials and elementwise multiplications amenable to automatic differentiation on GPUs.",
      formula: "q_i^{(t+1)} = q_i^{(t)} + p_i^{(t)}\\left(1 - q_i^{(t)}\\right)",
      citations: ["lippe2025uvadlc"]
    },
    {
      id: "dd-step-3",
      slideId: "step-3",
      title: "Sensitivity of Top-K Margins to Score Spacing and Temperature",
      category: "theory",
      markdown: "The sharpness of relaxed top-$k$ selection depends on the ratio between score gaps $\\Delta_k = s_{(k)} - s_{(k+1)}$ at the $k$-th boundary and temperature $\\tau$. When $\\tau \\gg \\Delta_k$, items just inside and just outside the top-$k$ cutoff receive nearly equal inclusion weights, spreading gradients across many candidates. Cooling $\\tau$ below $\\Delta_k$ pushes $p_i$ sharply toward `1` above the cutoff and `0` below it, mimicking exact hard sorting while keeping gradients nonzero near boundary ties [@lippe2025uvadlc; @jang2017gumbel].",
      formula: "\\Delta_k = s_{(k)} - s_{(k+1)}, \\quad \\frac{\\Delta_k}{\\tau} \\gg 1 \\implies \\tilde{p} \\approx \\mathbf{1}_{\\text{top-}k}",
      citations: ["lippe2025uvadlc", "jang2017gumbel"]
    },
    {
      id: "dd-bridge-4",
      slideId: "bridge-4",
      title: "Capped Bisection Projection Onto the Cardinality Polytope",
      category: "systems",
      markdown: "After $k$ sequential soft rounds, raw cumulative weights $q_i \\in [0, 1]$ do not automatically sum to $k$ at warm temperatures. To project smoothly onto the bounded cardinality constraint $\\{p \\in [0, 1]^N : \\sum_i p_i = k\\}$, the solver finds a positive scalar $\\alpha$ by bisection such that $\\sum_{i=1}^N \\min(1, \\alpha q_i) = k$ [@lippe2025uvadlc]. Because $f(\\alpha) = \\sum_i \\min(1, \\alpha q_i)$ is continuous and piecewise linear monotonically increasing in $\\alpha$, 50 bisection steps reach machine precision (`1e-12`) deterministically.",
      formula: "p_i = \\min(1, \\alpha q_i), \\quad \\sum_{i=1}^N \\min(1, \\alpha q_i) = k",
      citations: ["lippe2025uvadlc"]
    },
    {
      id: "dd-step-4",
      slideId: "step-4",
      title: "Bridging Cardinality Polytopes to Doubly Stochastic Permutations",
      category: "theory",
      markdown: "A $k$-subset mask enforces a single linear budget $\\sum_i p_i = k$ with box bounds $0 \\le p_i \\le 1$. Generalizing from one vector constraint to simultaneous row and column sums ($P\\mathbf{1} = \\mathbf{1}$ and $P^\\top \\mathbf{1} = \\mathbf{1}$) produces the **Birkhoff polytope** of doubly stochastic matrices studied in Lab D.6 [@mena2018sinkhorn; @lippe2025uvadlc]. Both relaxations turn intractable discrete combinatorics into smooth convex polytopes whose vertices are the exact discrete objects of interest.",
      formula: "\\{p \\in [0,1]^N : \\mathbf{1}^\\top p = k\\} \\;\\longrightarrow\\; \\mathcal{B}_N = \\{P \\in [0,1]^{N\\times N} : P\\mathbf{1}=\\mathbf{1},\\, P^\\top\\mathbf{1}=\\mathbf{1}\\}",
      citations: ["mena2018sinkhorn", "lippe2025uvadlc"]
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
