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
      id: "intro-0-overview",
      kicker: "Big Picture",
      title: "Overview: Gumbel-Softmax & Subsets",
      body: "Neural networks learn by nudging weights along smooth slopes, yet robots and discrete planners constantly make hard yes-or-no picks. In this lab, you will see how to push gradients smoothly through discrete categorical choices and multi-item top-k subsets, exploring the Gumbel-Max trick, temperature-controlled relaxation on a triangle, and the bias-variance tradeoff against REINFORCE. We care because these exact differentiable layers let neural policies choose discrete actions, sensors, and graph edges end to end.",
      callout: "Relax discrete categorical choices onto the simplex with temperature annealing, variance comparison, and top-k subsets.",
      camera: { scale: 1.03 }
    },
    {
      id: "intro-1",
      kicker: "Discrete Bottleneck",
      title: "Routing Gradients Through Discrete Choices",
      body: "Picture a robotic arm picking one of three gripper modes (`Cat 0`, `Cat 1`, or `Cat 2`) to grasp a slippery object. A network scores each mode with a raw number called a **logit**, written $s_i$ for $i \\in \\{0, 1, 2\\}$, and selects a hard one-hot decision $z = \\mathrm{one\\_hot}(\\arg\\max_i s_i)$. Because `argmax` is a flat staircase, its slope $\\partial z / \\partial s$ is zero almost everywhere, starving upstream weights of gradients.\n\nTo restore smooth slopes, we relax those three sharp corners onto the **2-simplex** $\\Delta^2 = \\{y \\in \\mathbb{R}_+^3 : \\sum_{i=0}^2 y_i = 1\\}$, shown as the triangle on the left. Corners hold pure one-hot picks while the interior holds soft blends, with 50 purple draws, an orange mean ring, and a blue smoothness handle below. On the right, amber and blue bars compare gradient variance above the three mode averages. Next, we separate randomness from the learnable logits.",
      callout: "Hard `argmax` has zero slope almost everywhere, so relaxing discrete picks onto the 2-simplex restores smooth gradient flow.",
      presetPatch: { view: "simplex", tau: 2.2, logit0: 1.0, kSelect: 3 }
    },
    {
      id: "intro-2",
      kicker: "Reparameterization",
      title: "The Gumbel-Max Trick",
      body: "Slide 1 showed why a hard decision blocks gradients, yet random sampling creates a second barrier. You cannot differentiate straight through a random draw $z \\sim \\mathrm{Cat}(\\theta)$ whose probabilities $\\theta_i = \\exp(s_i) / \\sum_j \\exp(s_j)$ depend on network weights. Without separating the noise from the logits $s_i$, training falls back on noisy black-box trial and error.\n\nHere is the clever fix: move all randomness *outside* the network parameters. Draw independent uniform numbers $u_i \\sim \\mathrm{Uniform}(0, 1)$ and transform each into **Gumbel noise**, $g_i = -\\ln(-\\ln u_i)$, the extreme-value distribution that governs maximums of random fluctuations.\n\nRemarkably, adding $g_i$ to every logit and picking the largest total, $z = \\mathrm{one\\_hot}(\\arg\\max_i (s_i + g_i))$, gives an *exact* categorical draw matching $\\theta_i = \\exp(s_i)/\\sum_j \\exp(s_j)$. This identity is the **Gumbel-Max trick**. Just like Gaussian reparameterization in [Lab D.2](#lab=vae-hierarchical-iwae-flow-priors), randomness now enters externally. Next, we smooth out that final hard `argmax` cliff.",
      callout: "Adding external Gumbel noise $g_i = -\\ln(-\\ln u_i)$ to each logit $s_i$ isolates randomness outside the learnable parameters.",
      presetPatch: { view: "simplex", tau: 1.2, logit0: 1.2, kSelect: 3 }
    },
    {
      id: "intro-3",
      kicker: "Continuous Relaxation",
      title: "Gumbel-Softmax on the Probability Simplex",
      body: "Slide 2 moved randomness outside the logits via $s_i + g_i$, yet taking `argmax` over those noisy scores still leaves a flat staircase with zero derivative. To build a smooth ramp, we replace hard `argmax` with a temperature-scaled softmax: $y_i = \\exp((s_i + g_i)/\\tau) / \\sum_j \\exp((s_j + g_j)/\\tau)$. This continuous approximation is the **Gumbel-Softmax relaxation** (also called the **Concrete distribution**).\n\nHere **temperature** $\\tau > 0$ divides every noisy logit before exponentiation. Let's gut-check both extremes: at warm $\\tau$ (like `2.20` on Slide 1), dividing by $\\tau$ shrinks score gaps and pulls the 50 purple dots into the triangle middle as soft blends that never exist on discrete hardware, creating **relaxation bias** (an approximation artifact).\n\nCooling $\\tau$ to `0.45` (shown right now) magnifies every winning gap and snaps the purple cloud tightly toward the sharp one-hot corners so $y$ behaves almost like an exact discrete pick. Next, we uncover the hidden gradient cost of cooling $\\tau$ too far.",
      callout: "Cooling temperature $\\tau$ inside $y_i = \\exp((s_i + g_i)/\\tau) / \\sum_j \\exp((s_j + g_j)/\\tau)$ pulls relaxed dots toward discrete corners.",
      presetPatch: { view: "simplex", tau: 0.45, logit0: 1.2, kSelect: 3 }
    },
    {
      id: "intro-4",
      kicker: "Bias vs Variance",
      title: "Pathwise Jacobian vs REINFORCE Score Function",
      body: "Slide 3 showed that cooling temperature $\\tau$ shrinks relaxation bias, so why not set $\\tau$ near zero from step one? Compare the two horizontal variance bars on the right while evaluating expected payoff $J(s) = \\mathbb{E}[y \\cdot r]$ for reward vector $r = [1, 0, -1]$.\n\nThe amber bar shows **REINFORCE**, the score-function estimator $\\nabla_s J = \\mathbb{E}[(z - \\theta)(z \\cdot r)]$ over exact discrete draws $z$. REINFORCE stays strictly unbiased, yet its single-sample variance remains steadily noisy.\n\nThe blue bar shows the **Gumbel-Softmax pathwise gradient**, $\\partial(y \\cdot r)/\\partial s_i = (y_i / \\tau)(r_i - y \\cdot r)$, which differentiates straight through softmax. Notice the $1/\\tau$ factor right in front: at warm $\\tau$, slopes stay gentle and blue variance drops well under REINFORCE; at cold $\\tau = 0.25$ on screen right now, sharp cliffs inflate blue variance past amber REINFORCE, echoing [Lab M.1](#lab=bayes-decision-kl-divergence). Next, we scale from one winner to $k$ distinct items.",
      callout: "Cooling $\\tau$ shrinks relaxation bias, yet the $1/\\tau$ Jacobian factor can drive pathwise variance above unbiased REINFORCE.",
      presetPatch: { view: "simplex", tau: 0.25, logit0: 1.5, kSelect: 3 }
    },
    {
      id: "intro-5",
      kicker: "Combinatorial Subsets",
      title: "Differentiable Top-K Subset Selection",
      body: "Slides 1 through 4 picked a single winner out of three categories. Many robotics pipelines must instead activate a sparse budget of $k$ distinct items out of $N$ candidates, like choosing three cameras out of eight sensors (`Item 0` through `Item 7`).\n\nHard sorting blocks gradients just like `argmax`. What about the naive fix of multiplying one softmax vector by $k$? That breaks immediately: if the top sensor has softmax weight `0.60`, multiplying by `3` gives `1.80 > 1.0`, counting the same sensor nearly twice instead of picking distinct items.\n\nLook at the Top-K Subset view on screen right now. Each blue bar shows a candidate's continuous **inclusion probability** $p_i \\in [0, 1]$, built by running $k$ sequential softmax rounds while suppressing prior winners so draws happen without replacement. Orange outlines mark the exact discrete top-$k$ set, and the right panel checks **subset cardinality**, $\\sum_{i=1}^8 p_i = k$, linking into [Lab 2.3](#lab=agentic-cad-grpo) and [Lab D.6](#lab=sinkhorn-birkhoff-ot-permutations). Next, you take the controls.",
      callout: "Differentiable top-k sampling relaxes hard subset masks into smooth inclusion bars whose total always equals the budget $k$.",
      presetPatch: { view: "topk", tau: 0.8, logit0: 1.2, kSelect: 3 }
    }
  ],

  steps: [
    {
      id: "step-1",
      title: "Test Vertex Concentration on the Simplex",
      body: "Slide 3 introduced Gumbel-Softmax as a continuous bridge between the simplex interior and its three one-hot corners. Right now, the sampler starts warm ($\\tau = 2.20$, primary logit $s_0 = 1.0$). All 50 purple draws hover near the middle of the 2-simplex as soft fractional blends (`Cat 0` mean near `0.44`) instead of crisp single-actuator picks.\n\nA classmate looks at the centered purple cloud and suspects weak logits are the real culprit. They argue that simply boosting the primary logit $s_0$ alone will snap all 50 stochastic draws tightly onto the discrete corners without touching temperature.\n\nTest their conjecture on the live simplex, then find a regime where the purple sample cloud concentrates tightly at the discrete one-hot vertices.",
      tryPrompt: "Test whether boosting the primary logit alone snaps the 50 purple draws onto the corners, then find the simplex regime where samples concentrate tightly at the discrete one-hot vertices.",
      presetPatch: { view: "simplex", tau: 2.2, logit0: 1.0, kSelect: 3 },
      visibleControls: ["tau", "logit0"],
      visibleLayers: ["simplex"],
      focusHandles: ["sim-handle"],
      whyExplanation: "Your experiment refutes the logit-only conjecture. Raising $s_0$ at warm $\\tau = 2.20$ tilts the cloud toward `Cat 0`, yet dividing the noisy scores $(s_i + g_i)$ by a large denominator keeps draws smeared across the interior with heavy relaxation bias.\n\nCooling temperature ($\\tau \\le 0.45$) magnifies every pairwise margin $(s_{\\max} + g_{\\max}) - (s_j + g_j)$ inside the exponential. That collapses soft mixtures onto all three one-hot corners while keeping stochasticity alive, at the tradeoff of a steeper $1/\\tau$ gradient Jacobian.",
      takeaway: "Cooling temperature transforms smooth interior mixtures into sharp near-one-hot samples at the simplex corners, whereas boosting one logit alone leaves warm draws smeared.",
      goal: {
        prompt: "Concentrate the 50 purple draws tightly onto the discrete one-hot vertices of the 2-simplex.",
        hint: "Inside $y_i = \\exp((s_i + g_i)/\\tau) / \\sum_j \\exp((s_j + g_j)/\\tau)$, what happens to every gap between noisy scores $(s_i + g_i)$ when the denominator $\\tau$ shrinks versus when only $s_0$ increases?",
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
        question: "A student anneals Gumbel-Softmax temperature $\\tau \\to 0^+$ over three robot gaits with logits $s = [1.2, 0.4, -0.8]$ and claims the sampler becomes deterministic, always picking `Cat 0`. What is the flaw in their claim?",
        options: [
          "As $\\tau \\to 0^+$, samples collapse to the uniform center $(1/3, 1/3, 1/3)$ instead of `Cat 0`.",
          "External Gumbel noise $g_i$ still perturbs each logit, so outputs snap stochastically onto all three one-hot vertices with exact probabilities $\\mathrm{softmax}(s)$.",
          "Annealing $\\tau \\to 0^+$ eliminates the logits $s_i$ so all three vertices become equally likely.",
          "At small $\\tau$, softmax probabilities can turn negative and leave the 2-simplex."
        ],
        correctIndex: 1,
        hint: "In $\\arg\\max_i((s_i + g_i)/\\tau)$, does dividing every positive-scale term by the same $\\tau > 0$ change which noisy sum $s_i + g_i$ wins?",
        explanation: "Dividing all three scores by the same positive $\\tau$ preserves their ordering while driving the softmax output onto a hard one-hot vector. Because fresh Gumbel draws $g_i$ still perturb $s_i$, the limit $\\tau \\to 0^+$ recovers exact stochastic categorical draws from $\\mathrm{softmax}(s)$, not deterministic selection."
      }
    },
    {
      id: "step-2",
      title: "Pathwise vs REINFORCE Variance Tradeoff",
      body: "Step 1 showed how sharp corners remove relaxation bias, yet the right panel reveals a surprising optimization hazard. Right now, the sampler starts cold ($\\tau = 0.35$, $s_0 = 1.2$). Purple dots hug the vertices cleanly, yet the blue Gumbel pathwise gradient variance bar towers far above the amber REINFORCE baseline.\n\nA colleague expects pathwise gradients to beat REINFORCE automatically. They argue that making `Cat 0` more confident via the primary logit is the only way to calm those spikes.\n\nTest that claim and discover an operating regime where blue pathwise gradient variance falls well below half of the amber REINFORCE baseline without collapsing exploration.",
      tryPrompt: "Test whether raising primary logit confidence alone resolves the variance blowup, then reach a regime where blue Gumbel pathwise variance drops well below half of amber REINFORCE variance.",
      presetPatch: { view: "simplex", tau: 0.35, logit0: 1.2, kSelect: 3 },
      bridgePages: [
        {
          id: "bridge-2",
          kicker: "Jacobian Scaling",
          title: "How Relaxation Slope Enters the Chain Rule",
          body: "Step 1 proved that small $\\tau$ closes the visual gap between relaxed samples and discrete corners. Now connect that simplex geometry to the chain rule updating network weights. Differentiating expected reward $y \\cdot r$ with respect to logit $s_i$ gives the exact pathwise gradient $(y_i / \\tau)(r_i - y \\cdot r)$, where $r_i$ is the payoff of choice $i$.\n\nNotice the explicit $1/\\tau$ factor multiplying every boundary slope. Whenever a noisy draw lands near an edge where two categories compete ($y_i y_j$ is sizable), random Gumbel fluctuations get amplified by $1/\\tau$ and squared inside gradient variance. Next, test a variance-reduction claim in a cold-temperature regime to see what actually brings pathwise variance safely beneath REINFORCE.",
          callout: "The pathwise gradient $\\partial(y \\cdot r)/\\partial s_i = (y_i/\\tau)(r_i - y \\cdot r)$ scales every boundary fluctuation by $1/\\tau$."
        }
      ],
      visibleControls: ["tau", "logit0"],
      visibleLayers: ["variance"],
      focusHandles: ["sim-handle"],
      whyExplanation: "You just resolved the cold-temperature Jacobian instability of Gumbel-Softmax. In $(y_i/\\tau)(r_i - y \\cdot r)$, raising $\\tau$ (to $\\tau \\ge 0.90$) flattens the softmax cliff and cuts the explicit $1/\\tau$ multiplier directly, shrinking squared pathwise variance far below unbiased REINFORCE.\n\nThe honest engineering tradeoff is that warming $\\tau$ brings back interior relaxation bias. Production schedules therefore start warm for calm gradients and anneal $\\tau$ downward only after logits separate.",
      takeaway: "Warm temperatures suppress the $1/\\tau$ pathwise Jacobian factor to keep gradient variance low, trading modest relaxation bias for optimization stability.",
      goal: {
        prompt: "Reach a low-variance operating regime where blue Gumbel pathwise variance sits well below half of amber REINFORCE variance.",
        hint: "In $\\partial(y \\cdot r)/\\partial s_i = (y_i/\\tau)(r_i - y \\cdot r)$, which parameter explicitly scales every boundary slope by its reciprocal, and how does changing it trade variance against relaxation bias?",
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
        question: "On a boundary draw where two modes split mass evenly ($y_0 = y_1 = 0.5$, $y_2 = 0$) with rewards $r = [1, 0, -1]$, cutting temperature $\\tau$ in half from `0.50` to `0.25` changes the pathwise gradient magnitude and its squared variance contribution by what factors?",
        options: [
          "Gradient magnitude halves (`0.5x`) and squared variance drops by `4x`, because smaller $\\tau$ reduces noise.",
          "Gradient magnitude stays unchanged and variance stays flat, because $y_0 = y_1 = 0.5$ did not move.",
          "Gradient magnitude doubles (`2x`) and squared variance quadruples (`4x`), because the softmax Jacobian scales as $1/\\tau$.",
          "Gradient magnitude quadruples (`4x`) while variance drops to zero."
        ],
        correctIndex: 2,
        hint: "If you substitute $\\tau/2$ into $(y_i/\\tau)(r_i - y \\cdot r)$, by what factor does the gradient multiply, and how does variance scale with the square of the gradient?",
        explanation: "Because $\\partial(y \\cdot r)/\\partial s_i = (y_i/\\tau)(r_i - y \\cdot r)$ is inversely proportional to $\\tau$, halving $\\tau$ doubles the instantaneous slope at fixed $y$ and quadruples its squared contribution to gradient variance."
      }
    },
    {
      id: "step-3",
      title: "Relaxed Top-K Subset Matching",
      body: "Steps 1 and 2 worked on single-choice sampling over three modes. Now switch to selecting $k = 3$ active sensors out of eight ranked candidates (`Item 0` through `Item 7`). Horizontal blue bars show relaxed inclusion probabilities $p_i \\in [0, 1]$, and orange boxes outline the exact discrete top-3 set.\n\nAt the starting baseline ($\\tau = 1.20$, $k = 3$), the right panel already reads `Sum of Prob: 3.000`, matching `Target Budget k: 3`. An engineer sees that exact sum and claims the relaxed layer is already reproducing the discrete top-3 mask accurately.\n\nInspect the individual bars (`Item 0` vs tail `Item 7`) to falsify that claim, and find a regime where inclusion mass concentrates tightly inside the three orange boxes while draining the lowest-ranked tail near zero.",
      tryPrompt: "Falsify the claim that conserving `Sum of Prob = 3.000` implies a crisp top-3 mask by driving inclusion mass inside the orange boxes and draining bottom-ranked tail items near zero.",
      presetPatch: { view: "topk", tau: 1.2, logit0: 1.2, kSelect: 3 },
      bridgePages: [
        {
          id: "bridge-3",
          kicker: "Subsets",
          title: "Selecting k Items Differentiably",
          body: "Steps 1 and 2 explored single-choice categorical sampling on the 2-simplex. Real sensor routing, sparse attention, and feature selection often need $k$ distinct items out of $N$ without replacement, where naive $k \\cdot \\mathrm{softmax}(s)$ pushes winning weights past `1.0`.\n\nDifferentiable top-$k$ relaxation runs $k$ sequential temperature-scaled softmax passes. After each pass, it subtracts a large penalty proportional to the probability just assigned, smoothly masking earlier winners so later rounds pick the next highest items, followed by bounded rescaling so every $p_i \\in [0, 1]$ and $\\sum_i p_i = k$. Next, test whether conserving that total budget guarantees a sharp top-$k$ mask.",
          callout: "Sequential masked softmax passes select $k$ distinct items without replacement while keeping gradients alive."
        }
      ],
      visibleControls: ["view", "tau", "kSelect"],
      visibleLayers: ["topk"],
      focusHandles: ["sim-handle"],
      whyExplanation: "You just falsified the budget-equals-accuracy misconception. Cardinality projection locks $\\sum_{i=1}^8 p_i = 3.000$ at every temperature, yet at warm $\\tau = 1.20$ (exceeding the cutoff gap $\\Delta_3 = s_{(3)} - s_{(4)} = 0.40$) mass smears across all eight candidates.\n\nCooling temperature into the sharp regime ($\\tau \\le 0.35$) steepens every sequential softmax pass so top-3 weights saturate inside the orange boxes and tail items drain near zero. The tradeoff is steeper gradients near rank ties.",
      takeaway: "Conserving total inclusion mass $\\sum_i p_i = k$ does not prevent tail leakage; cooling temperature below the cutoff score gap pulls weights onto the exact top-k winners.",
      goal: {
        prompt: "Concentrate inclusion probability tightly inside the orange exact top-k boxes while draining the bottom-ranked tail near zero.",
        hint: "Even when $\\sum_i p_i = k$ holds identically, what parameter controls how sharply each sequential softmax pass separates items above the score gap $\\Delta_k = s_{(k)} - s_{(k+1)}$ from tail items below it?",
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
        question: "Suppose `Item 0` has single-pass softmax probability `0.60` and `Item 1` has `0.25`. A teammate proposes multiplying this one softmax vector by $k = 3$ instead of running sequential masked passes to obtain differentiable top-3 inclusion probabilities. What concrete mathematical failure breaks their shortcut?",
        options: [
          "`Item 0` receives weight `1.80 > 1.0`, violating valid inclusion probabilities $p_i \\in [0, 1]$ and counting the same winner nearly twice instead of sampling without replacement.",
          "Multiplying by `3` forces the sum of probabilities across all eight candidates to equal `1.0`.",
          "A single softmax vector has zero derivative with respect to candidate scores.",
          "Multiplying by `3` turns negative item scores into negative probabilities."
        ],
        correctIndex: 0,
        hint: "What weight does `Item 0` receive from $3 \\times 0.60$, and can a single candidate appear more than once in a subset drawn without replacement?",
        explanation: "Scaling one softmax by $k = 3$ assigns `Item 0` an invalid probability of `1.80`, failing to enforce $p_i \\in [0, 1]$ or pick three distinct items. Sequential masked passes suppress prior winners so inclusion weights represent sampling without replacement."
      }
    },
    {
      id: "step-4",
      title: "Subset Cardinality Conservation",
      body: "In Step 3, you sharpened selection for a fixed three-sensor budget while `Sum of Prob` stayed locked at `3.000`. Right now, the layer starts in a crisp two-sensor regime ($k = 2$, $\\tau = 0.30$). Two orange boxes frame the top items and `Sum of Prob` reads `2.000`.\n\nA teammate accustomed to single-choice softmax classifiers raises a puzzle. Because each bar is a probability, they argue that expanding the active suite to cover at least half of the eight sensors must either keep total probability capped at `1.0` or push individual winning bars past `1.0`.\n\nTest their conjecture by moving the layer to a regime covering at least half of the eight candidates and checking both individual bar ceilings and `Sum of Prob`.",
      tryPrompt: "Test the probability-cap conjecture by reaching an active regime enclosing at least half of the eight candidates while checking individual bar bounds and total inclusion mass.",
      presetPatch: { view: "topk", tau: 0.3, logit0: 1.2, kSelect: 2 },
      bridgePages: [
        {
          id: "bridge-4",
          kicker: "Budget Conservation",
          title: "Scaling Relaxed Inclusion Mass",
          body: "Standard single-choice probabilities on the 2-simplex always sum to `1.0` because exactly one category wins. When selecting a $k$-element subset, every item carries a binary indicator $m_i \\in \\{0, 1\\}$ satisfying $\\sum_{i=1}^N m_i = k$. By linearity of expectation, the marginal inclusion probabilities must obey $\\sum_{i=1}^N \\mathbb{E}[m_i] = k$ identically.\n\nAfter the $k$ masked softmax passes, capped rescaling $p_i = \\min(1, \\alpha q_i)$ enforces both rules at once: every bar stays inside $[0, 1]$ while total mass locks to $k$ at every temperature. This conservation principle extends directly to [Lab D.6](#lab=sinkhorn-birkhoff-ot-permutations), where every row and column of a matching matrix sums to `1`. Next, test how inclusion bounds behave as the active budget grows.",
          callout: "By linearity of expectation, marginal inclusion probabilities satisfy $p_i \\in [0, 1]$ and $\\sum_{i=1}^N p_i = k$ for every budget $k$."
        }
      ],
      visibleControls: ["kSelect", "tau"],
      visibleLayers: ["topk"],
      focusHandles: ["sim-handle"],
      whyExplanation: "Your test refutes the `1.0`-sum misconception from single-label classifiers. Each bar is a *marginal* inclusion probability $\\mathbb{E}[m_i] \\in [0, 1]$, not a mutually exclusive event.\n\nExpanding to $k \\ge 4$ runs extra masked rounds and solves $\\sum_i \\min(1, \\alpha q_i) = k$ via capped bisection, keeping every bar bounded by `1.0` while locking `Sum of Prob` strictly to $k$. The runtime tradeoff is that sequential rounds scale as $O(kN)$.",
      takeaway: "Differentiable top-k layers conserve exact expected subset size $\\sum_i p_i = k$ with every marginal weight bounded in $[0, 1]$ across every budget and temperature.",
      goal: {
        prompt: "Enclose at least half of the eight candidates in the active subset while verifying exact cardinality conservation.",
        hint: "If a binary mask $m \\in \\{0, 1\\}^8$ activates $k$ distinct items, what must $\\sum_{i=1}^8 \\mathbb{E}[m_i]$ equal by linearity of expectation, and which control adjusts the active slot count?",
        check: (sim: LabD5Sim) => sim.view === "topk" && sim.kSelect >= 4,
        progressText: (sim: LabD5Sim) => `Active Budget: ${sim.kSelect} of 8 candidates`
      },
      formalization: {
        label: "Expected Cardinality",
        formula: "\\sum_{i=1}^N \\bar{p}_i = k",
        citations: ["jang2017gumbel", "lippe2025uvadlc"]
      },
      microCheck: {
        question: "A perception network uses a differentiable top-k layer to pick $k = 5$ LiDAR sectors out of $N = 16$. A teammate warms temperature $\\tau$ from `0.20` to `1.50` and claims the sum of all 16 inclusion bars will drop below `5.0` because the top five bars shrink. What is the flaw in their reasoning?",
        options: [
          "Warming $\\tau$ increases every bar toward `1.0`, making the sum climb toward `16.0`.",
          "Top-k layers always force the sum of inclusion probabilities to equal `1.0` at warm temperatures.",
          "Warming $\\tau$ disables capped projection so the sum scales linearly with $\\tau$.",
          "Although the top five bars shrink, capped projection redistributes that exact mass onto the other 11 sectors so $\\sum_{i=1}^{16} p_i$ stays locked at `5.0`."
        ],
        correctIndex: 3,
        hint: "When probability mass leaks out of the top five bars under $\\sum_{i=1}^{16} \\min(1, \\alpha q_i) = 5$, where does that mass go?",
        explanation: "Every valid size-5 binary mask contains exactly five ones, and capped projection enforces $\\sum_{i=1}^{16} p_i = 5.0$ at every temperature. Warming $\\tau$ blurs weights out of the top five sectors and into the remaining 11 tail sectors without changing their sum."
      }
    }
  ],

  masteryQuiz: [
    {
      id: "quiz-1",
      title: "Why Batching Cannot Fix Argmax",
      kicker: "Gradients",
      question: "A robot planner outputs three actuator logits $s = [s_0, s_1, s_2]$ and chooses an action with hard `argmax`. An engineer argues that averaging gradients over a large mini-batch of `256` examples will smooth out the staircase and recover a usable backpropagation signal. What is the flaw in their argument?",
      options: [
        "Hard `argmax` requires inverting a dense matrix inside every mini-batch element.",
        "Hard `argmax` always outputs uniform weights $(1/3, 1/3, 1/3)$ regardless of batch size.",
        "Away from measure-zero ties, $\\partial z / \\partial s$ is identically zero for every sample in the batch, so averaging `256` zeros still produces a zero gradient.",
        "Larger mini-batches force Gumbel noise variance to diverge to infinity."
      ],
      correctIndex: 2,
      hint: "If every individual sample sits in an open region where a tiny nudge to $s$ does not flip the winner, what is the average of `256` local derivatives?",
      explanation: "Because `argmax` is piecewise constant, its derivative is identically zero almost everywhere (with Dirac delta spikes only on measure-zero tie hyperplanes). Averaging zero gradients across any batch size still gives zero, requiring a smooth relaxation or score-function estimator."
    },
    {
      id: "quiz-2",
      title: "Gumbel Extremes and Clamping",
      kicker: "Numerical Edge Cases",
      question: "Inside the Gumbel-Max inverse-CDF transform $g_i = -\\ln(-\\ln u_i)$ for $u_i \\sim \\mathrm{Uniform}(0, 1)$, what happens to $g_i$ as $u_i$ approaches exact `0` versus exact `1`, and why must production code clamp $u_i \\in [\\varepsilon, 1 - \\varepsilon]$?",
      options: [
        "Both $u_i \\to 0^+$ and $u_i \\to 1^-$ map cleanly to $g_i = 0$, so clamping only saves compute.",
        "$g_i$ stays bounded inside $[-1, 1]$ for all $u_i \\in (0, 1)$, so clamping is unnecessary.",
        "$u_i \\to 0^+$ drives $g_i \\to +\\infty$ while $u_i \\to 1^-$ drives $g_i \\to 0$.",
        "$u_i \\to 0^+$ drives $g_i \\to -\\infty$ while $u_i \\to 1^-$ drives $g_i \\to +\\infty$, producing `Infinity` or `NaN` in floating-point arithmetic unless $u_i$ is clamped."
      ],
      correctIndex: 3,
      hint: "What does $-\\ln u_i$ approach as $u_i \\to 0^+$ versus $u_i \\to 1^-$, and what happens when you apply the outer $-\\ln(\\cdot)$ to each limit?",
      explanation: "As $u_i \\to 0^+$, $-\\ln u_i \\to +\\infty$ so $-\\ln(-\\ln u_i) \\to -\\infty$. As $u_i \\to 1^-$, $-\\ln u_i \\to 0^+$ so $-\\ln(-\\ln u_i) \\to +\\infty$. Clamping $u_i$ away from both endpoints prevents `NaN` and `Infinity` from poisoning softmax gradients."
    },
    {
      id: "quiz-3",
      title: "Quantitative Temperature Scaling",
      kicker: "Bias vs Variance",
      question: "During Gumbel-Softmax training, an annealing schedule cuts temperature $\\tau$ by a factor of `4` (from `1.20` down to `0.30`). How do sample geometry and boundary pathwise gradient variance respond?",
      options: [
        "Samples snap closer to discrete one-hot vertices (shrinking relaxation bias), while the $1/\\tau$ boundary Jacobian quadruples (`4x`), inflating boundary variance contributions up to `16x` unless logits have already separated.",
        "Samples drift into the simplex center (raising relaxation bias), while pathwise gradient variance drops by `16x`.",
        "Both relaxation bias and pathwise gradient variance drop identically by a factor of `4`.",
        "Gumbel perturbations shrink by `4x` so samples become deterministic."
      ],
      correctIndex: 0,
      hint: "How does dividing $(s_i + g_i)$ by $\\tau/4$ sharpen simplex margins while $(1/\\tau)^2$ scales pathwise gradient variance at boundary draws?",
      explanation: "Cutting $\\tau$ by `4x` magnifies noisy logit gaps fourfold, pulling samples tightly onto discrete corners and reducing relaxation bias. Simultaneously, the $1/\\tau$ chain-rule factor grows `4x` on boundary draws, scaling squared variance up to `16x` if logits remain unseparated."
    },
    {
      id: "quiz-4",
      title: "Straight-Through Bias vs REINFORCE",
      kicker: "Estimators",
      question: "A researcher runs Straight-Through Gumbel-Softmax ($z_{\\text{ST}} = z_{\\text{hard}} + y - \\mathrm{sg}(y)$) at warm $\\tau = 2.0$ and claims it is an unbiased gradient estimator because the forward pass outputs exact discrete one-hot vectors. What is the flaw in their claim?",
      options: [
        "Straight-Through cannot output one-hot vectors whenever $\\tau > 1$.",
        "The backward pass still differentiates the heavily smoothed $y(\\tau = 2.0)$ rather than the hard forward pick, introducing gradient-mismatch bias unlike unbiased REINFORCE.",
        "REINFORCE is always more biased than Straight-Through at warm temperatures.",
        "Straight-Through forces $\\partial z_{\\text{ST}}/\\partial s = 0$ identically whenever $z_{\\text{hard}}$ is used."
      ],
      correctIndex: 1,
      hint: "In `z_hard + y - sg(y)`, which term supplies the forward value and which term supplies the backward derivative?",
      explanation: "Because `stop_grad` zeroes the derivative of $z_{\\text{hard}} - y$, backpropagation uses $\\partial y / \\partial s$ evaluated at $\\tau = 2.0$ even though the loss was evaluated at $z_{\\text{hard}}$. That forward-backward mismatch creates bias at warm $\\tau$, whereas REINFORCE remains strictly unbiased."
    },
    {
      id: "quiz-5",
      title: "Cutoff Gap vs Temperature in Top-K",
      kicker: "Subsets",
      question: "A differentiable top-$k$ router selects $k = 4$ experts out of $N = 12$ whose scores have a cutoff gap $\\Delta_4 = s_{(4)} - s_{(5)} = 0.20$. At warm temperature $\\tau = 1.50 \\gg \\Delta_4$, which statement accurately describes the 12 relaxed inclusion probabilities $p_1, \\dots, p_{12}$?",
      options: [
        "Every $p_i \\in [0, 1]$ and $\\sum_{i=1}^{12} p_i = 1$, because softmax always sums to one.",
        "The top four experts reach `1.00` while the bottom eight drop to `0.00`, because $\\Delta_4 > 0$.",
        "Every $p_i \\in [0, 1]$ still obeys $\\sum_{i=1}^{12} p_i = 4$ exactly, yet because $\\tau \\gg \\Delta_4$, substantial inclusion mass leaks across the cutoff into lower-ranked experts.",
        "The total inclusion sum drops below `4` in proportion to $\\Delta_4 / \\tau$."
      ],
      correctIndex: 2,
      hint: "What enforces the exact sum $\\sum_i p_i = k$, and how does the dimensionless ratio $\\Delta_k / \\tau$ govern leakage across the rank-4 cutoff?",
      explanation: "Capped projection enforces $p_i \\in [0, 1]$ and $\\sum_{i=1}^{12} p_i = 4$ at every temperature. However, sharpness across the cutoff depends on $\\Delta_4 / \\tau = 0.20 / 1.50 \\ll 1$, so relaxed mass spills broadly across candidates above and below rank 4."
    }
  ],

  diveDeeper: [
    {
      id: "dd-intro-1",
      slideIds: ["intro-0-overview", "intro-1"],
      title: "Why Piecewise-Constant Argmax Kills Backpropagation",
      category: "theory",
      markdown: "A categorical decision $z = \\mathrm{one\\_hot}(\\arg\\max_i s_i)$ maps $\\mathbb{R}^K$ onto the $K$ vertices of the $(K-1)$-simplex $\\Delta^{K-1} = \\{y \\in \\mathbb{R}_+^K : \\sum_i y_i = 1\\}$. Inside every open Voronoi decision cone where a single logit dominates, the Jacobian $\\partial z / \\partial s$ is identically the zero matrix, and along the measure-zero tie hyperplanes $s_i = s_j$ it degenerates to a distributional Dirac delta spike that automatic differentiation cannot evaluate. Consequently, even averaging over huge mini-batches yields zero gradient unless you either route learning through a score-function estimator or relax $z$ into the smooth interior of $\\Delta^{K-1}$ [@jang2017gumbel; @lippe2025uvadlc].",
      formula: "\\Delta^{K-1} = \\left\\{ y \\in \\mathbb{R}^K : y_i \\ge 0,\\; \\sum_{i=1}^K y_i = 1 \\right\\}",
      citations: ["jang2017gumbel", "lippe2025uvadlc"]
    },
    {
      id: "dd-intro-2",
      slideId: "intro-2",
      title: "Proof Sketch of the Gumbel-Max Categorical Identity",
      category: "theory",
      markdown: "Let $g_1, \\dots, g_K \\stackrel{\\text{i.i.d.}}{\\sim} \\mathrm{Gumbel}(0, 1)$ with CDF $F(x) = \\exp(-e^{-x})$ and density $f(x) = \\exp(-x - e^{-x})$. Category $k$ wins the perturbed maximum iff $s_j + g_j < s_k + g_k$ for all $j \\neq k$. Integrating the product of CDFs over $g_k$ gives $\\int_{-\\infty}^{\\infty} e^{-g_k - e^{-g_k}} \\prod_{j \\neq k} \\exp(-e^{-(s_k - s_j + g_k)})\\,dg_k = \\int_0^\\infty \\exp(-t Z_k)\\,dt = 1/Z_k = \\exp(s_k) / \\sum_j \\exp(s_j)$ via $t = e^{-g_k}$ and $Z_k = \\sum_j e^{s_j - s_k}$. Because the inverse CDF $g_i = -\\ln(-\\ln u_i)$ is parameter-free, all stochasticity sits outside $s$, enabling parallel GPU sampling with $O(K)$ draws [@jang2017gumbel].",
      formula: "\\mathbb{P}\\!\\left(k = \\arg\\max_j (s_j + g_j)\\right) = \\frac{\\exp(s_k)}{\\sum_{j=1}^K \\exp(s_j)}",
      citations: ["jang2017gumbel"]
    },
    {
      id: "dd-intro-3",
      slideId: "intro-3",
      title: "The Concrete Density on the Simplex Interior",
      category: "theory",
      markdown: "Replacing `argmax` in Gumbel-Max with temperature-scaled softmax defines the **Concrete** (Gumbel-Softmax) random variable $y \\in \\Delta^{K-1}$ [@jang2017gumbel]. Its exact closed-form density on the simplex is $p_{\\pi, \\tau}(y) = (K-1)!\\,\\tau^{K-1} \\prod_{i=1}^K (\\pi_i y_i^{-\\tau-1}) / (\\sum_j \\pi_j y_j^{-\\tau})^K$, where $\\pi_i \\propto e^{s_i}$. A subtle pathology arises for variational ELBOs: evaluating $\\log p_{\\pi, \\tau}(y)$ directly is numerically unstable near simplex boundaries where $y_i \\approx 0$ raises $y_i^{-\\tau-1}$ to huge powers, so production VAEs compute KL terms in log-Concrete space ($\\log y_i$) or match the exact discrete prior analytically.",
      formula: "y_i = \\frac{\\exp((s_i + g_i)/\\tau)}{\\sum_{j=1}^K \\exp((s_j + g_j)/\\tau)}, \\quad \\lim_{\\tau \\to 0^+} y = \\mathrm{one\\_hot}(\\arg\\max_j (s_j + g_j))",
      citations: ["jang2017gumbel", "lippe2025uvadlc"]
    },
    {
      id: "dd-intro-4",
      slideId: "intro-4",
      title: "Score-Function (REINFORCE) vs Pathwise Variance",
      category: "theory",
      markdown: "For $J(s) = \\mathbb{E}_{z \\sim \\mathrm{Cat}(\\theta)}[z \\cdot r]$ with $\\theta = \\mathrm{softmax}(s)$, REINFORCE applies the log-derivative identity $\\nabla_s J = \\mathbb{E}[(z - \\theta)(z \\cdot r)]$ [@sutton2018rl]. It stays strictly unbiased and handles black-box or non-differentiable rewards, yet its variance scales with $O(r^2)$ and degrades rapidly with large action cardinality $K$ unless variance-reducing baselines or Rao-Blackwellized control variates are subtracted. Pathwise Gumbel-Softmax exploits the exact derivative $\\nabla_y (y \\cdot r) = r$, slashing variance at moderate $\\tau$ at the cost of relaxation bias and requiring a differentiable downstream loss [@jang2017gumbel].",
      formula: "\\nabla_s^{\\text{REINFORCE}} = (z - \\theta)(z \\cdot r) \\quad \\text{vs.} \\quad \\nabla_s^{\\text{GS}} = \\frac{y}{\\tau} \\odot (r - (y \\cdot r)\\mathbf{1})",
      citations: ["jang2017gumbel", "sutton2018rl"]
    },
    {
      id: "dd-intro-5",
      slideId: "intro-5",
      title: "Differentiable Top-K Subset Selection Without Replacement",
      category: "architecture",
      markdown: "Selecting $k$ distinct candidates from $N$ logits generalizes categorical sampling from the $(N-1)$-simplex to the **hypersimplex** (combinatorial $(N, k)$-subset polytope) $\\Delta(N, k) = [0, 1]^N \\cap \\{\\sum_i p_i = k\\}$, whose vertices are the $\\binom{N}{k}$ binary $k$-hot masks [@lippe2025uvadlc]. Sequential masked softmax passes approximate Plackett-Luce sampling without replacement in $O(kN)$ time while keeping gradients intact. An edge-case subtlety is that near-tied logits across the $k$-th cutoff spread gradient mass across competing pairs, powering learnable sensor pruning, sparse mixture-of-experts routing, and differentiable subgraph selection.",
      formula: "p^{(t)} = \\mathrm{softmax}\\!\\left(\\frac{s^{(t)}}{\\tau}\\right), \\quad s^{(t+1)} = s^{(t)} - \\alpha\\, p^{(t)}",
      citations: ["lippe2025uvadlc", "jang2017gumbel"]
    },
    {
      id: "dd-step-1",
      slideId: "step-1",
      title: "Straight-Through Gumbel-Softmax (ST-GS) for Discrete Forward Passes",
      category: "architecture",
      markdown: "Even at $\\tau = 0.45$, relaxed simplex samples remain slightly fractional, which breaks hardware controllers or discrete lookup tables expecting exact one-hot indices. **Straight-Through Gumbel-Softmax** emits exact $z_{\\text{hard}} = \\mathrm{one\\_hot}(\\arg\\max_i y_i)$ in the forward pass while substituting the continuous Jacobian $\\partial y / \\partial s$ backward via `z = y_hard - stop_grad(y) + y` [@jang2017gumbel]. Crucially, ST-GS is *not* unbiased: the forward loss is evaluated at $z_{\\text{hard}}$ while the backward slope comes from $y(\\tau)$, causing gradient-mismatch drift when $\\tau$ is warm; hybrid control-variate estimators (REBAR/RELAX) combine REINFORCE with Concrete surrogates to eliminate this bias.",
      formula: "z_{\\text{ST}} = \\mathrm{one\\_hot}(\\arg\\max_i y_i) + y - \\mathrm{sg}(y), \\quad \\frac{\\partial z_{\\text{ST}}}{\\partial s} = \\frac{\\partial y}{\\partial s}",
      citations: ["jang2017gumbel", "lippe2025uvadlc"]
    },
    {
      id: "dd-bridge-2",
      slideId: "bridge-2",
      title: "Exact Jacobian Scaling and Temperature Annealing Schedules",
      category: "systems",
      markdown: "Because the softmax Jacobian satisfies $\\partial y_j / \\partial s_i = \\tau^{-1} y_j(\\delta_{ij} - y_i)$, the pathwise gradient norm scales as $O(1/\\tau)$ and its variance contribution scales as $O(1/\\tau^2)$ whenever a perturbed draw lands near a simplex edge where two categories compete ($y_i y_j$ is nontrivial) [@jang2017gumbel]. Interestingly, once logits separate strongly ($|s_i - s_j| \\gg 1$), $y_i y_j \\to 0$ exponentially and tames the $1/\\tau$ blowup. Production pipelines exploit this by annealing $\\tau(t) = \\max(\\tau_{\\min}, \\tau_0 \\exp(-\\gamma t))$ with $\\tau_{\\min} \\approx 0.5$, pairing early low-variance exploration with late low-bias sharpening.",
      formula: "\\frac{\\partial y_j}{\\partial s_i} = \\frac{1}{\\tau}\\,y_j(\\delta_{ij} - y_i), \\quad \\tau(t) = \\max(\\tau_{\\min}, \\tau_0 e^{-\\gamma t})",
      citations: ["jang2017gumbel", "lippe2025uvadlc"]
    },
    {
      id: "dd-step-2",
      slideId: "step-2",
      title: "Numerical Stability via Log-Sum-Exp Shifting and Clamped Uniforms",
      category: "systems",
      markdown: "Implementing Gumbel-Softmax cleanly in `float32` or `bfloat16` requires two defensive guards [@lippe2025uvadlc]. First, uniform draws $u \\in (0, 1)$ must be clamped away from exact `0` and `1` (e.g., $[10^{-6}, 1 - 10^{-6}]$) because $-\\ln(-\\ln u) \\to -\\infty$ as $u \\to 0^+$ and $+\\infty$ as $u \\to 1^-$, immediately poisoning gradients with `NaN`. Second, dividing $(s_i + g_i)$ by small $\\tau$ overflows `float32` exponentials whenever $\\tilde{s}_i > 88.7$ unless the per-sample maximum $m = \\max_j (s_j + g_j)/\\tau$ is subtracted before `exp` and log-probabilities are kept in log-space.",
      formula: "\\log y_i = \\tilde{s}_i - \\log \\sum_{j=1}^K \\exp(\\tilde{s}_j - m) - m, \\quad m = \\max_j \\tilde{s}_j",
      citations: ["lippe2025uvadlc"]
    },
    {
      id: "dd-bridge-3",
      slideId: "bridge-3",
      title: "From Single Categorical Draws to Iterative Soft Top-K",
      category: "architecture",
      markdown: "In iterative soft top-$k$ relaxation, each round computes a softmax distribution $p^{(t)}$ over currently unchosen scores and accumulates marginal inclusion via $q_i^{(t+1)} = q_i^{(t)} + p_i^{(t)}(1 - q_i^{(t)})$, which tracks the complement of never being picked across $t$ independent rounds [@lippe2025uvadlc]. Subtracting $\\alpha p^{(t)}$ from scores suppresses earlier winners smoothly without hard indexing. Because the unrolled loop performs $k$ dense vector passes ($O(kN)$ compute and $O(kN)$ autograd memory), large-$N$ routing systems pair it with gradient checkpointing or implicit differentiation when $k$ grows large.",
      formula: "q_i^{(t+1)} = q_i^{(t)} + p_i^{(t)}\\left(1 - q_i^{(t)}\\right)",
      citations: ["lippe2025uvadlc"]
    },
    {
      id: "dd-step-3",
      slideId: "step-3",
      title: "Sensitivity of Top-K Margins to Score Spacing and Temperature",
      category: "theory",
      markdown: "The sharpness of relaxed top-$k$ selection is governed by the dimensionless ratio $\\Delta_k / \\tau$, where $\\Delta_k = s_{(k)} - s_{(k+1)}$ is the score gap separating the $k$-th winner from the first excluded candidate. Whenever $\\tau \\gg \\Delta_k$, items straddling the cutoff earn nearly equal inclusion weights despite exact budget conservation $\\sum_i p_i = k$, spreading gradients across many candidates. Cooling $\\tau$ below $\\Delta_k$ snaps $p_i$ sharply toward `1` above the cutoff and `0` below it, though exact ties ($\\Delta_k = 0$) remain smooth at $\\approx 0.5$ with gradient sensitivity scaling as $1/\\tau$ [@lippe2025uvadlc; @jang2017gumbel].",
      formula: "\\Delta_k = s_{(k)} - s_{(k+1)}, \\quad \\frac{\\Delta_k}{\\tau} \\gg 1 \\implies \\tilde{p} \\approx \\mathbf{1}_{\\text{top-}k}",
      citations: ["lippe2025uvadlc", "jang2017gumbel"]
    },
    {
      id: "dd-bridge-4",
      slideId: "bridge-4",
      title: "Capped Bisection Projection Onto the Cardinality Polytope",
      category: "systems",
      markdown: "After $k$ sequential soft rounds, raw cumulative weights $q_i \\in [0, 1]$ typically sum slightly below $k$ at warm temperatures because overlapping rounds lose mass to the $(1 - q_i)$ damping factor. To project smoothly onto the bounded hypersimplex $\\{p \\in [0, 1]^N : \\sum_i p_i = k\\}$, the solver finds $\\alpha > 0$ via bisection solving $\\sum_{i=1}^N \\min(1, \\alpha q_i) = k$ [@lippe2025uvadlc]. Because $f(\\alpha)$ is continuous, piecewise linear, and strictly increasing before saturation, 50 bisection steps hit `1e-12` precision deterministically, and its backward pass can be differentiated implicitly through the active unsaturated index set.",
      formula: "p_i = \\min(1, \\alpha q_i), \\quad \\sum_{i=1}^N \\min(1, \\alpha q_i) = k",
      citations: ["lippe2025uvadlc"]
    },
    {
      id: "dd-step-4",
      slideId: "step-4",
      title: "Bridging Cardinality Polytopes to Doubly Stochastic Permutations",
      category: "theory",
      markdown: "A $k$-subset mask enforces one linear budget $\\sum_i p_i = k$ with box bounds $0 \\le p_i \\le 1$, forming the hypersimplex $\\Delta(N, k)$ whose extreme points are exact $k$-hot vectors. Extending from a single vector sum to simultaneous row and column sums ($P\\mathbf{1} = \\mathbf{1}$ and $P^\\top \\mathbf{1} = \\mathbf{1}$) produces the **Birkhoff polytope** $\\mathcal{B}_N$ of doubly stochastic matrices studied in Lab D.6 [@mena2018sinkhorn; @lippe2025uvadlc]. Both relaxations share a unifying systems recipe: replace discrete combinatorial extreme points with their convex hull so gradients flow smoothly across the interior during training.",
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
