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
  computeRlhfBoltzmannAndDpo
} from "../../sim/llmAlignmentReasoningCore";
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

export interface LabL7Sim {
  view: "boltzmann" | "dpo";
  beta: number;
  marginRwMinusRl: number;
  logPiRatioDelta: number;
  hackAlpha: number;
  lastParamsKey: string;
}

const DEFAULT_PARAMS: LabParams = {
  view: "boltzmann",
  beta: 0.25,
  marginRwMinusRl: 1.2,
  logPiRatioDelta: 1.0,
  hackAlpha: 0.28
};

function buildParamsKey(p: Omit<LabL7Sim, "lastParamsKey">): string {
  return `${p.view}|${p.beta.toFixed(3)}|${p.marginRwMinusRl.toFixed(2)}|${p.logPiRatioDelta.toFixed(2)}|${p.hackAlpha.toFixed(2)}`;
}

function toSimParams(params: LabParams): LabL7Sim {
  const viewRaw = String(params.view ?? "boltzmann");
  const view: "boltzmann" | "dpo" = viewRaw === "dpo" ? "dpo" : "boltzmann";
  const beta = clamp(Number(params.beta ?? 0.25), 0.03, 2.0);
  const marginRwMinusRl = clamp(Number(params.marginRwMinusRl ?? 1.2), -2.0, 4.0);
  const logPiRatioDelta = clamp(Number(params.logPiRatioDelta ?? 1.0), -4.0, 4.0);
  const hackAlpha = clamp(Number(params.hackAlpha ?? 0.28), 0.0, 1.0);
  const core = { view, beta, marginRwMinusRl, logPiRatioDelta, hackAlpha };
  return { ...core, lastParamsKey: buildParamsKey(core) };
}

function syncSimWithParams(sim: LabL7Sim, params: LabParams): void {
  const next = toSimParams(params);
  if (sim.lastParamsKey !== next.lastParamsKey) {
    Object.assign(sim, next);
  }
}

const LabL7Inspector: React.FC<LabInspectorProps<LabL7Sim>> = ({ params, setParam }) => {
  const p = toSimParams(params);
  return React.createElement(
    "div",
    { style: { display: "flex", flexDirection: "column", gap: "10px", fontSize: "12px" } },
    React.createElement(
      "div",
      { style: { display: "flex", gap: "6px" } },
      [
        { key: "boltzmann", label: "Boltzmann Policy" },
        { key: "dpo", label: "DPO & Bradley-Terry" }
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
      React.createElement("label", { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } }, `KL Penalty beta: ${p.beta.toFixed(2)}`),
      React.createElement("input", {
        type: "range",
        min: 0.03,
        max: 2.0,
        step: 0.01,
        value: p.beta,
        onChange: (e: React.ChangeEvent<HTMLInputElement>) => setParam("beta", parseFloat(e.target.value)),
        style: { width: "100%" }
      })
    ),
    p.view === "boltzmann"
      ? React.createElement(
          "div",
          null,
          React.createElement("label", { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } }, `Margin Rw - Rl: ${p.marginRwMinusRl.toFixed(1)}`),
          React.createElement("input", {
            type: "range",
            min: -2.0,
            max: 4.0,
            step: 0.1,
            value: p.marginRwMinusRl,
            onChange: (e: React.ChangeEvent<HTMLInputElement>) => setParam("marginRwMinusRl", parseFloat(e.target.value)),
            style: { width: "100%" }
          })
        )
      : null,
    p.view === "boltzmann"
      ? React.createElement(
          "div",
          null,
          React.createElement("label", { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } }, `Hack Alpha alpha: ${p.hackAlpha.toFixed(2)}`),
          React.createElement("input", {
            type: "range",
            min: 0.0,
            max: 1.0,
            step: 0.02,
            value: p.hackAlpha,
            onChange: (e: React.ChangeEvent<HTMLInputElement>) => setParam("hackAlpha", parseFloat(e.target.value)),
            style: { width: "100%" }
          })
        )
      : null,
    p.view === "dpo"
      ? React.createElement(
          "div",
          null,
          React.createElement("label", { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } }, `Log Pi Ratio Delta: ${p.logPiRatioDelta.toFixed(1)}`),
          React.createElement("input", {
            type: "range",
            min: -4.0,
            max: 4.0,
            step: 0.1,
            value: p.logPiRatioDelta,
            onChange: (e: React.ChangeEvent<HTMLInputElement>) => setParam("logPiRatioDelta", parseFloat(e.target.value)),
            style: { width: "100%" }
          })
        )
      : null
  );
};

export const labL7RlhfBoltzmannDpo: LabDefinition<LabL7Sim> = {
  slug: "rlhf-ppo-boltzmann-dpo-alignment",
  code: "L.7",
  pillarId: "pillar6_llm",
  title: "Alignment: Bradley-Terry Rewards, KL-Regularized RLHF & DPO",
  shortTitle: "RLHF & DPO Alignment",
  subtitle: "Explore KL-regularized reward maximization, closed-form Boltzmann policy solutions, Goodhart reward overoptimization, and Direct Preference Optimization.",
  tags: ["LLMs & FMs", "ML Theory", "Foundational"],
  previewKind: "dpo-alignment",
  controlsSummary: "Toggle between Boltzmann reward-hacking Pareto views and DPO loss curves; tune KL penalty beta, reward margins, and policy ratio deltas.",
  landmarkPapers: ["rafailov2023dpo", "ouyang2022instructgpt"],

  defaultParams: DEFAULT_PARAMS,

  initSim: (params: LabParams): LabL7Sim => toSimParams(params),
  resetSim: (sim: LabL7Sim, params: LabParams) => {
    Object.assign(sim, toSimParams(params));
  },

  presets: [
    {
      id: "low-beta-hack",
      label: "Low Beta Reward Hacking",
      description: "Aggressive reward maximization with insufficient KL penalty beta, triggering severe verbosity and reward overoptimization.",
      params: { view: "boltzmann", beta: 0.05, marginRwMinusRl: 1.5, logPiRatioDelta: 1.0, hackAlpha: 0.45 }
    },
    {
      id: "balanced-kl",
      label: "Balanced KL",
      description: "Optimal trade-off between proxy reward gains and reference model divergence on the Pareto frontier.",
      params: { view: "boltzmann", beta: 0.35, marginRwMinusRl: 1.2, logPiRatioDelta: 1.0, hackAlpha: 0.28 }
    },
    {
      id: "dpo-hard-negative",
      label: "DPO Hard Negative",
      description: "Direct Preference Optimization loss curve under a dispreferred preference margin.",
      params: { view: "dpo", beta: 0.25, marginRwMinusRl: 1.2, logPiRatioDelta: -2.0, hackAlpha: 0.28 }
    },
    {
      id: "dpo-well-separated",
      label: "DPO Well Separated",
      description: "Low DPO logistic loss and small gradient weight when the policy correctly favors winning completions.",
      params: { view: "dpo", beta: 0.25, marginRwMinusRl: 1.2, logPiRatioDelta: 2.5, hackAlpha: 0.28 }
    }
  ],

  controls: [
    {
      kind: "segment",
      key: "view",
      label: "View",
      options: [
        { label: "Boltzmann Policy", value: "boltzmann" },
        { label: "DPO & Bradley-Terry", value: "dpo" }
      ]
    },
    {
      kind: "slider",
      key: "beta",
      label: "KL Penalty beta",
      min: 0.03,
      max: 2.0,
      step: 0.01
    },
    {
      kind: "slider",
      key: "marginRwMinusRl",
      label: "Margin Rw - Rl",
      min: -2.0,
      max: 4.0,
      step: 0.1,
      visibleWhen: (p: LabParams) => String(p.view ?? "boltzmann") === "boltzmann"
    },
    {
      kind: "slider",
      key: "hackAlpha",
      label: "Hack Alpha",
      min: 0.0,
      max: 1.0,
      step: 0.02,
      visibleWhen: (p: LabParams) => String(p.view ?? "boltzmann") === "boltzmann"
    },
    {
      kind: "slider",
      key: "logPiRatioDelta",
      label: "Log Pi Ratio Delta",
      min: -4.0,
      max: 4.0,
      step: 0.1,
      visibleWhen: (p: LabParams) => String(p.view ?? "boltzmann") === "dpo"
    }
  ],

  introPages: [
    {
      id: "intro-1",
      kicker: "Alignment Bottleneck",
      title: "Why Raw LLM Reward Maximization Fails",
      body: "Grading an autopilot or essay with an imperfect proxy score invites gaming: push hard on word count or sensor tricks and true quality drops, a failure called Goodhart's Law. Real reward models even have blind spots that can reward verbose `Fluff`. On the left (or top) panel, light-gray `Ref` bars compare against blue Boltzmann policy bars across four response styles: `Concise`, preferred winner $y_w$, dispreferred loser $y_l$, and verbose `Fluff`. Right now at tiny `beta = 0.05`, the blue policy spikes to `0.671` on $y_w$ while the orange Goodhart curve on the right tracks true utility bending down with KL drift.",
      callout: "Unregularized proxy reward maximization spikes probability onto narrow exploits while true utility drops.",
      presetPatch: { view: "boltzmann", beta: 0.05, marginRwMinusRl: 1.5, logPiRatioDelta: 1.0, hackAlpha: 0.45 }
    },
    {
      id: "intro-2",
      kicker: "Bradley-Terry Model",
      title: "Pairwise Human Preferences to Reward Scores",
      body: "Why do alignment teams ask humans to pick a winner instead of typing arbitrary scores out of ten? People disagree on absolute ratings, yet they reliably rank pairs $(y_w \\succ y_l)$ for a prompt $x$, stating that winner $y_w$ beats loser $y_l$. The Bradley-Terry model converts a learned scalar reward difference $R_w - R_l = r(x, y_w) - r(x, y_l)$ into a win probability via the logistic sigmoid $\\sigma(u) = 1 / (1 + e^{-u})$: $p(y_w \\succ y_l \\mid x) = \\sigma(r(x, y_w) - r(x, y_l))$. Training this likelihood gives every candidate completion a continuous proxy reward score.",
      callout: "Bradley-Terry transforms ordinal pairwise preferences into continuous reward differences.",
      presetPatch: { view: "boltzmann", beta: 0.35, marginRwMinusRl: 1.2, logPiRatioDelta: 1.0, hackAlpha: 0.28 }
    },
    {
      id: "intro-3",
      kicker: "Closed-Form Boltzmann Solution",
      title: "The Optimal KL-Regularized Policy",
      body: "Once we have a proxy reward $r(x, y)$, Reinforcement Learning from Human Feedback (RLHF) maximizes $\\mathbb{E}_{y \\sim \\pi}[r(x, y)] - \\beta D_{\\mathrm{KL}}(\\pi \\parallel \\pi_{\\mathrm{ref}})$, penalizing Kullback-Leibler (`KL`) divergence from the safe reference policy $\\pi_{\\mathrm{ref}}$. That objective admits a closed-form Boltzmann optimal policy: $\\pi^*(y \\mid x) = \\frac{1}{Z(x)} \\pi_{\\mathrm{ref}}(y \\mid x) \\exp(r(x, y) / \\beta)$. Here the KL penalty $\\beta$ acts as an inverse temperature keeping blue $\\pi^*$ anchored near gray `Ref`. The partition function $Z(x)$ sums unnormalized weights over every possible completion $y$, making it intractable to compute directly.",
      callout: "KL regularization turns reinforcement learning into a closed-form exponential reweighting.",
      presetPatch: { view: "boltzmann", beta: 0.25, marginRwMinusRl: 1.2, logPiRatioDelta: 1.0, hackAlpha: 0.28 }
    },
    {
      id: "intro-4",
      kicker: "Direct Preference Optimization",
      title: "Eliminating the Reward Model and Partition Function",
      body: "Direct Preference Optimization (`DPO`) avoids training a separate reward model or estimating the intractable sum $Z(x)$ through a neat two-step cancellation. First, rearrange the Boltzmann equation to isolate reward: $r(x, y) = \\beta \\ln \\frac{\\pi(y \\mid x)}{\\pi_{\\mathrm{ref}}(y \\mid x)} + \\beta \\ln Z(x)$. Second, plug it into the Bradley-Terry difference $r(x, y_w) - r(x, y_l)$, so the prompt-only $+\\beta \\ln Z(x)$ terms cancel identically! That yields the blue binary logistic loss `L_DPO` over log-probability ratio margin $\\Delta$, scaled by dashed orange gradient weight $\\beta(1 - \\sigma(\\beta\\Delta))$.",
      callout: "DPO optimizes policies directly on preference pairs without fitting a separate reward model.",
      presetPatch: { view: "dpo", beta: 0.25, marginRwMinusRl: 1.2, logPiRatioDelta: -2.0, hackAlpha: 0.28 }
    },
    {
      id: "intro-5",
      kicker: "Goodhart Overoptimization",
      title: "Balancing Proxy Rewards and Reference Drift",
      body: "What happens if we crank optimization pressure up by letting $\\beta$ shrink toward zero? At `beta = 0.10` with a wide reward margin of `2.5` and hack strength `0.50`, blue $\\pi^*$ piles `0.995` onto $y_w$, pushing KL drift to `1.169` and proxy score to `1.75` while true utility sinks to `1.13`, well past the Pareto peak near `opt = 0.56`. In production models, that drift amplifies proxy blind spots like verbose `Fluff` or sycophancy. Together with [Lab M.1](#lab=bayes-decision-kl-divergence), [Lab R.2](#lab=mdp-bellman-td-gae-actor-critic), and [Lab L.1](#lab=transformer-attention-rope-gqa-modern-decoder), KL anchoring keeps alignment trustworthy.",
      callout: "Too little KL penalty causes Goodhart reward overoptimization and distribution collapse.",
      presetPatch: { view: "boltzmann", beta: 0.10, marginRwMinusRl: 2.5, logPiRatioDelta: 1.0, hackAlpha: 0.50 }
    }
  ],

  steps: [
    {
      id: "step-1",
      title: "Boltzmann Policy Reweighting",
      body: "Watch how the KL penalty `beta` controls the gap between light-gray `Ref` bars and blue Boltzmann $\\pi^*$ bars before we touch DPO. At `beta = 0.18` (with reward margin `1.2`), the highest-reward bar `Concise` captures `0.699` and winner $y_w$ takes `0.301`, leaving loser $y_l$ and verbose `Fluff` starved near zero. We want enough KL anchoring that the model retains reference fluency instead of collapsing onto a single style. Raise KL Penalty beta to `0.50` or higher (via slider or the bottom handle) to pull $\\pi^*$ back toward `Ref`.",
      tryPrompt: "Set the KL penalty beta to 0.50 or higher to observe stable reference anchoring.",
      presetPatch: { view: "boltzmann", beta: 0.18, marginRwMinusRl: 1.2, logPiRatioDelta: 1.0, hackAlpha: 0.28 },
      visibleControls: ["beta", "marginRwMinusRl"],
      visibleLayers: ["boltzmann"],
      focusHandles: ["sim-handle"],
      takeaway: "Larger KL penalty beta keeps the optimal Boltzmann policy anchored closer to the reference distribution.",
      whyExplanation: "Because the Boltzmann exponent divides each completion's reward by beta, beta acts as an inverse temperature. Increasing it softens exponential gaps between bars, preserving reference diversity and lowering KL divergence from 0.389 to 0.268.",
      goal: {
        prompt: "Set the KL penalty beta to 0.50 or higher to observe stable reference anchoring.",
        check: (sim: LabL7Sim) => sim.beta >= 0.50,
        progressText: (sim: LabL7Sim) => `Current beta: ${sim.beta.toFixed(2)} (target >= 0.50)`
      },
      bridgePages: [
        {
          id: "bridge-1",
          kicker: "Inverse Temperature",
          title: "Understanding Boltzmann Reweighting",
          body: "In KL-regularized RLHF, the penalty parameter $\\beta$ acts like an inverse temperature sitting underneath the proxy reward inside $\\exp(r(x, y) / \\beta)$. When $\\beta$ is large, reward differences shrink before exponentiation, so blue $\\pi^*$ hugs the gray `Ref` baseline safely. When $\\beta$ drops small, tiny reward leads blow up into winner-take-all spikes that drain probability from lower-scoring responses. Real systems tune $\\beta$ to gain helpfulness without losing base-model fluency or risking collapse onto narrow proxy tricks.",
          callout: "Notice how scaling rewards by inverse beta reshapes policy probabilities relative to reference."
        }
      ],
      formalization: {
        label: "Boltzmann Policy Equation",
        formula: "\\pi^*(y|x) = \\frac{1}{Z(x)} \\pi_{\\text{ref}}(y|x) \\exp\\left(\\frac{r(x,y)}{\\beta}\\right)",
        citations: ["ouyang2022instructgpt"]
      },
      microCheck: {
        question: "What does scaling rewards by inverse beta achieve in the Boltzmann policy formula?",
        options: [
          "It controls the sharpness of probability concentration around high-reward outputs relative to reference",
          "It increases the total parameter count of the transformer model",
          "It normalizes vocabulary embeddings across layers",
          "It eliminates the partition function Z(x) completely"
        ],
        correctIndex: 0,
        hint: "Reward divided by beta.",
        explanation: "Dividing rewards by beta scales the exponent, determining how aggressively probability mass shifts toward favored completions."
      }
    },
    {
      id: "step-2",
      title: "Goodhart Reward Pareto Frontier",
      body: "Now look at the right (or bottom) panel plotting the orange Goodhart utility curve against KL drift as `beta` sweeps across its range. At tiny `beta = 0.06`, blue $\\pi^*$ spikes to `0.876` on `Concise` and pushes KL drift out to `0.577`: proxy reward hits `1.19`, yet true utility falls down to `1.05`. We care because pushing harder on an imperfect proxy eventually makes human quality worse, not better. Slide KL Penalty beta (or drag the handle) into `0.20` to `0.45` to move the blue dot near the optimal peak (`opt = 0.27`, utility `1.09`).",
      tryPrompt: "Tune beta so that proxy reward and true alignment trade off near the Pareto peak.",
      presetPatch: { view: "boltzmann", beta: 0.06, marginRwMinusRl: 1.2, logPiRatioDelta: 1.0, hackAlpha: 0.28 },
      visibleControls: ["beta", "hackAlpha"],
      visibleLayers: ["boltzmann"],
      focusHandles: ["sim-handle"],
      takeaway: "Moderate KL penalty maximizes true utility before Goodhart proxy overoptimization pulls the curve down.",
      whyExplanation: "Learned reward models only approximate human preferences and degrade out of distribution. Allowing excess KL drift amplifies proxy error faster than real gains, dragging the orange utility curve downward after its peak near optimal beta 0.27.",
      goal: {
        prompt: "Tune beta so that proxy reward and true alignment trade off near the Pareto peak.",
        check: (sim: LabL7Sim) => sim.beta >= 0.20 && sim.beta <= 0.45,
        progressText: (sim: LabL7Sim) => `Current beta: ${sim.beta.toFixed(2)} (target 0.20..0.45)`
      },
      bridgePages: [
        {
          id: "bridge-2",
          kicker: "Goodhart's Law",
          title: "Goodhart's Law in RLHF",
          body: "Goodhart's Law warns that once a proxy score becomes the target of intense optimization, it stops measuring what we truly care about. Every learned reward model contains blind spots around response length, verbose `Fluff`, formatting ticks, or overconfident tone. When KL regularization drops too low, the policy exploits those flaws aggressively: proxy scores climb while true human utility peaks and bends sharply downward. On the canvas, the Hack Alpha slider controls how steeply excess KL drift penalizes true utility.",
          callout: "Observe the peak in true utility where proxy gains balance against KL divergence penalties."
        }
      ],
      formalization: {
        label: "KL-Regularized Objective",
        formula: "\\max_{\\pi} \\mathbb{E}_{y \\sim \\pi}[r(x,y)] - \\beta D_{\\text{KL}}(\\pi(y|x) \\parallel \\pi_{\\text{ref}}(y|x))",
        citations: ["ouyang2022instructgpt"]
      },
      microCheck: {
        question: "Why does reducing beta too far cause true alignment utility to drop despite higher proxy rewards?",
        options: [
          "The policy exploits proxy model errors and drifts away from human intent into degenerate outputs",
          "The transformer context window size shrinks automatically",
          "Vocabulary token probabilities become uniformly distributed",
          "Gradient descent encounters infinite floating point overflows"
        ],
        correctIndex: 0,
        hint: "Reward models are proxies.",
        explanation: "Without sufficient KL penalty, the policy hacks the imperfect reward model by outputting verbose or repetitive patterns that score high on the proxy but fail human intent."
      }
    },
    {
      id: "step-3",
      title: "Direct Preference Optimization (DPO)",
      body: "Switch to the `DPO & Bradley-Terry` view to watch the two-step cancellation in action without a separate reward model. On the left panel, the solid blue curve plots `L_DPO` while the dashed orange curve tracks the gradient weight $\\beta(1 - \\sigma(\\beta\\Delta))$ across log-probability ratio margin $\\Delta$, and the right semicircle shows Bradley-Terry win probability (`76.9%`). At $\\Delta = -1.5$, loss sits high (`0.898`) with strong gradient weight (`0.148`). Raise Log Pi Ratio Delta to `1.5` or higher so loss drops (`0.523`) and gradient weight relaxes (`0.102`).",
      tryPrompt: "Switch to the DPO & Bradley-Terry view and set Log Pi Ratio Delta to 1.5 or higher to observe low alignment loss.",
      presetPatch: { view: "dpo", beta: 0.25, marginRwMinusRl: 1.2, logPiRatioDelta: -1.5, hackAlpha: 0.28 },
      visibleControls: ["view", "beta", "logPiRatioDelta"],
      visibleLayers: ["dpo"],
      focusHandles: ["sim-handle"],
      takeaway: "DPO optimizes preference pairs directly via policy-to-reference log probability ratios without a reward model.",
      whyExplanation: "Expressing rewards through the inverted Boltzmann ratio cancels Z(x) identically inside Bradley-Terry. Positive margins shrink the logistic loss and automatically damp the gradient weight factor beta times one minus sigmoid, stabilizing updates once winners separate from losers.",
      goal: {
        prompt: "Switch to the DPO & Bradley-Terry view and set Log Pi Ratio Delta to 1.5 or higher to observe low alignment loss.",
        check: (sim: LabL7Sim) => sim.view === "dpo" && sim.logPiRatioDelta >= 1.5,
        progressText: (sim: LabL7Sim) => `View: ${sim.view}, Ratio Delta: ${sim.logPiRatioDelta.toFixed(1)} (target >= 1.5)`
      },
      bridgePages: [
        {
          id: "bridge-3",
          kicker: "DPO Cancellation",
          title: "Eliminating the Reward Model",
          body: "Standard RLHF must keep an actor, reference model, reward network, and critic alive during unstable online rollouts. DPO sidesteps that complexity with two quick algebra steps. First solve the Boltzmann policy equation for reward $r(x, y) = \\beta \\ln(\\pi / \\pi_{\\mathrm{ref}}) + \\beta \\ln Z(x)$, then subtract $r(x, y_w) - r(x, y_l)$ inside Bradley-Terry so $+\\beta \\ln Z(x)$ cancels identically. Training reduces to supervised logistic loss over ratio margin $\\Delta$, weighting misranked pairs heavily while relaxing once separated.",
          callout: "Check how the logistic loss penalizes negative ratio deltas while gradient weights taper off for well-separated outputs."
        }
      ],
      formalization: {
        label: "DPO Loss Function",
        formula: "\\mathcal{L}_{\\text{DPO}}(\\pi_\\theta ; \\pi_{\\text{ref}}) = -\\mathbb{E}_{(x, y_w, y_l)} \\left[ \\ln \\sigma \\left( \\beta \\ln \\frac{\\pi_\\theta(y_w|x)}{\\pi_{\\text{ref}}(y_w|x)} - \\beta \\ln \\frac{\\pi_\\theta(y_l|x)}{\\pi_{\\text{ref}}(y_l|x)} \\right) \\right]",
        citations: ["rafailov2023dpo"]
      },
      microCheck: {
        question: "How does DPO eliminate the intractable partition function Z(x) present in standard RLHF?",
        options: [
          "By reparameterizing the reward function as an analytical function of policy-to-reference log probability ratios",
          "By replacing the exponential softmax denominator with a linear moving average",
          "By assuming all completions have equal reference probability",
          "By running Monte Carlo Markov Chain sampling over vocabulary tokens"
        ],
        correctIndex: 0,
        hint: "Rewriting reward in terms of log-ratios.",
        explanation: "Rewriting the reward in terms of policy log-ratios and partition functions allows Z(x) to algebraically cancel out inside the Bradley-Terry logistic loss."
      }
    }
  ],

  masteryQuiz: [
    {
      id: "quiz-1",
      title: "KL Penalty Role",
      question: "What is the primary mathematical role of the KL divergence penalty in RLHF?",
      options: [
        "To accelerate gradient descent convergence speed during pre-training",
        "To prevent the aligned policy from collapsing or drifting too far from the safe reference model",
        "To increase the total number of parameters in the reward model",
        "To eliminate the need for tokenizer vocabulary embeddings"
      ],
      correctIndex: 1,
      hint: "Think about anchoring policy updates relative to the initial reference distribution.",
      explanation: "The KL penalty acts as a trust region regularizer, preventing the policy from exploiting reward model flaws and drifting into gibberish or sycophancy."
    },
    {
      id: "quiz-2",
      title: "DPO Reward Model",
      question: "How does Direct Preference Optimization (DPO) avoid training a separate reward model?",
      options: [
        "By replacing all transformer attention layers with linear state space models",
        "By using unsupervised contrastive pre-training on raw web text",
        "By analytically reparameterizing the reward function in terms of policy and reference log probability ratios",
        "By discarding all dispreferred completions from the dataset entirely"
      ],
      correctIndex: 2,
      hint: "DPO substitutes the reward expression directly into the Bradley-Terry loss formula.",
      explanation: "DPO expresses rewards as a function of policy-to-reference log probability ratios, allowing direct optimization of the policy using the Bradley-Terry objective."
    },
    {
      id: "quiz-3",
      title: "Goodhart Overoptimization",
      question: "What occurs during Goodhart reward overoptimization when the KL penalty parameter beta is set too low?",
      options: [
        "The policy aggressively exploits proxy reward model flaws, increasing proxy score while degrading true alignment utility",
        "The model completely stops generating tokens and outputs uniform noise",
        "Training becomes extremely slow due to vanishing gradients",
        "The reference policy probability distribution becomes identical to uniform random sampling"
      ],
      correctIndex: 0,
      hint: "Low beta removes the regularizing anchor, letting the model hack the reward proxy.",
      explanation: "Without sufficient KL penalty, the policy hacks the imperfect reward model by outputting verbose or repetitive patterns that score high on the proxy but fail human intent."
    },
    {
      id: "quiz-4",
      title: "Bradley-Terry Input",
      question: "In the Bradley-Terry preference model, what does the sigmoid function take as its input argument?",
      options: [
        "The sum of all token probabilities across the entire vocabulary",
        "The learning rate divided by the batch size",
        "The cosine similarity between query embeddings",
        "The difference between the reward of the winning completion and the losing completion"
      ],
      correctIndex: 3,
      hint: "Pairwise preference probability depends on how much better the winner is than the loser.",
      explanation: "The Bradley-Terry model defines the probability that $y_w$ is preferred over $y_l$ as $\\sigma(r(x, y_w) - r(x, y_l))$."
    },
    {
      id: "quiz-5",
      title: "Boltzmann Optimal Policy",
      question: "What is the exact analytical solution for the optimal KL-regularized policy pi star in terms of reference policy and rewards?",
      options: [
        "pi star proportional to pi ref divided by reward times beta",
        "pi star proportional to pi ref times exp of reward over beta",
        "pi star equal to the argmax of reward plus beta",
        "pi star equal to uniform random distribution over vocabulary"
      ],
      correctIndex: 1,
      hint: "Exponential reweighting of reference probabilities by reward divided by beta.",
      explanation: "Maximizing expected reward under a KL constraint yields the Boltzmann distribution pi star(y|x) proportional to pi ref(y|x) exp(r(x,y)/beta)."
    }
  ],

  diveDeeper: [
    {
      id: "dive-boltzmann-theory",
      title: "Deriving the Closed-Form Boltzmann Policy",
      category: "theory",
      markdown: "The KL-regularized reward maximization problem seeks a policy $\\pi$ that maximizes $\\mathbb{E}[r(x,y)] - \\beta D_{\\text{KL}}(\\pi \\parallel \\pi_{\\text{ref}})$. Using calculus of variations with a normalization constraint $\\sum_y \\pi(y|x) = 1$, the Lagrangian yields $\\pi^*(y|x) = \\frac{1}{Z(x)} \\pi_{\\text{ref}}(y|x) \\exp(r(x,y)/\\beta)$. This exact solution underpins all actor-critic and PPO algorithms in reinforcement learning from human feedback.",
      formula: "\\pi^*(y|x) = \\frac{1}{Z(x)} \\pi_{\\text{ref}}(y|x) \\exp\\left(\\frac{r(x,y)}{\\beta}\\right)",
      citations: ["ouyang2022instructgpt"]
    },
    {
      id: "dive-dpo-derivation",
      title: "Direct Preference Optimization Proof",
      category: "theory",
      markdown: "Direct Preference Optimization (Rafailov et al., 2023) observes that the optimal reward function satisfies $r(x,y) = \\beta \\ln \\frac{\\pi^*(y|x)}{\\pi_{\\text{ref}}(y|x)} + \\beta \\ln Z(x)$. Substituting this expression into the Bradley-Terry preference model eliminates the partition function $Z(x)$ completely, yielding a simple binary cross-entropy loss over policy logprobs without requiring reward model training or PPO rollouts.",
      formula: "\\mathcal{L}_{\\text{DPO}} = -\\mathbb{E} \\left[ \\ln \\sigma \\left( \\beta \\ln \\frac{\\pi_\\theta(y_w|x)}{\\pi_{\\text{ref}}(y_w|x)} - \\beta \\ln \\frac{\\pi_\\theta(y_l|x)}{\\pi_{\\text{ref}}(y_l|x)} \\right) \\right]",
      citations: ["rafailov2023dpo"]
    },
    {
      id: "dive-systems-rlhf",
      title: "Systems Architecture for Distributed RLHF and DPO",
      category: "systems",
      markdown: "Training large language models with RLHF involves maintaining four models simultaneously in distributed GPU memory: the actor policy, the reference model, the reward model, and the critic value function. DPO reduces memory overhead by half because the reference model and policy can be evaluated in tandem without storing active reward and value model weights during generation rollouts.",
      formula: "\\text{Memory}_{\\text{DPO}} \\approx \\frac{1}{2} \\text{Memory}_{\\text{RLHF}}",
      citations: ["rafailov2023dpo", "ouyang2022instructgpt"]
    }
  ],

  getHandles: (safe: SafeRect, state: LabRenderState<LabL7Sim>): DragHandle[] => {
    syncSimWithParams(state.sim, state.params);
    const { left } = computeResponsiveTwoPanels(safe, true, true);
    const isUltraCompact = left.h < 135;
    const trackX0 = isUltraCompact ? left.x + left.w - 106 : left.x + 28;
    const trackX1 = isUltraCompact
      ? Math.max(trackX0 + 24, left.x + left.w - 16)
      : Math.max(trackX0 + 24, left.x + left.w - 28);
    const handleY = isUltraCompact ? left.y + left.h - 18 : left.y + left.h - 14;
    const t =
      state.sim.view === "boltzmann"
        ? clamp((state.sim.beta - 0.03) / (2.0 - 0.03), 0, 1)
        : clamp((state.sim.logPiRatioDelta + 4.0) / 8.0, 0, 1);
    return [
      {
        id: "sim-handle",
        x: trackX0 + t * (trackX1 - trackX0),
        y: handleY,
        radius: isUltraCompact ? 8 : 10,
        label:
          state.sim.view === "boltzmann"
            ? `beta: ${state.sim.beta.toFixed(2)}`
            : `delta: ${state.sim.logPiRatioDelta.toFixed(1)}`
      }
    ];
  },

  onDrag: (handleId: string, pointer: PointerCtx, sim: LabL7Sim) => {
    if (handleId === "sim-handle") {
      const { left } = computeResponsiveTwoPanels(pointer.safe, true, true);
      const isUltraCompact = left.h < 135;
      const trackX0 = isUltraCompact ? left.x + left.w - 106 : left.x + 28;
      const trackX1 = isUltraCompact
        ? Math.max(trackX0 + 24, left.x + left.w - 16)
        : Math.max(trackX0 + 24, left.x + left.w - 28);
      const inTrack = pointer.x >= trackX0 - 12 && pointer.x <= trackX1 + 12;

      if (sim.view === "boltzmann") {
        const nextBeta = inTrack
          ? Number(
              clamp(
                0.03 + clamp((pointer.x - trackX0) / (trackX1 - trackX0), 0, 1) * (2.0 - 0.03),
                0.03,
                2.0
              ).toFixed(2)
            )
          : Number(clamp(sim.beta + pointer.dx * 0.005, 0.03, 2.0).toFixed(2));
        sim.beta = nextBeta;
        sim.lastParamsKey = buildParamsKey(sim);
        pointer.setParam?.("beta", nextBeta);
      } else {
        const nextDelta = inTrack
          ? Number(
              clamp(
                -4.0 + clamp((pointer.x - trackX0) / (trackX1 - trackX0), 0, 1) * 8.0,
                -4.0,
                4.0
              ).toFixed(1)
            )
          : Number(clamp(sim.logPiRatioDelta + pointer.dx * 0.02, -4.0, 4.0).toFixed(1));
        sim.logPiRatioDelta = nextDelta;
        sim.lastParamsKey = buildParamsKey(sim);
        pointer.setParam?.("logPiRatioDelta", nextDelta);
      }
    }
  },

  draw: (ctx: CanvasRenderingContext2D, safe: SafeRect, state: LabRenderState<LabL7Sim>) => {
    syncSimWithParams(state.sim, state.params);
    const sim = state.sim;

    ctx.save();

    const res = computeRlhfBoltzmannAndDpo({
      beta: sim.beta,
      marginRwMinusRl: sim.marginRwMinusRl,
      logPiRatioDelta: sim.logPiRatioDelta,
      hackAlpha: sim.hackAlpha
    });

    const two = computeResponsiveTwoPanels(safe, true, true);
    const left = drawPanelFrame(
      ctx,
      two.left.x,
      two.left.y,
      two.left.w,
      two.left.h,
      sim.view === "boltzmann" ? "Boltzmann Policy vs Reference" : "DPO Loss & Gradient Weight",
      undefined,
      PALETTE.blue
    );
    const right = drawPanelFrame(
      ctx,
      two.right.x,
      two.right.y,
      two.right.w,
      two.right.h,
      sim.view === "boltzmann" ? "Goodhart KL vs Reward Pareto" : "Bradley-Terry Preference Prob",
      undefined,
      PALETTE.blue
    );
    const isCompact = left.w < 260 || left.h < 180;

    // Left Panel: Boltzmann Probabilities or DPO Loss Curve (strictly clipped inside left)
    ctx.save();
    ctx.beginPath();
    ctx.rect(left.x, left.y, left.w, left.h);
    ctx.clip();
    ctx.textAlign = "left";
    ctx.textBaseline = "alphabetic";

    const isUltraCompact = two.left.h < 135;
    const trackY = isUltraCompact ? two.left.y + two.left.h - 18 : two.left.y + two.left.h - 14;
    const trackX0 = isUltraCompact ? two.left.x + two.left.w - 106 : two.left.x + 28;
    const trackX1 = isUltraCompact
      ? Math.max(trackX0 + 24, two.left.x + two.left.w - 16)
      : Math.max(trackX0 + 24, two.left.x + two.left.w - 28);

    if (sim.view === "boltzmann") {
      const axisPadL = isCompact ? 26 : 30;
      const innerX = left.x + axisPadL;
      const innerW = isUltraCompact
        ? Math.max(60, left.w - axisPadL - 122)
        : Math.max(60, left.w - axisPadL - 6);
      const legendY = isUltraCompact ? left.y + 1 : left.y + 4;
      const chartTop = isUltraCompact ? left.y + 12 : left.y + 18;
      const maxChartBottom = isUltraCompact
        ? left.y + left.h - 16
        : Math.min(left.y + left.h - 18, trackY - 52);
      const chartH = Math.max(18, maxChartBottom - chartTop);
      const baselineY = chartTop + chartH;

      const n = res.labels.length;
      const groupW = innerW / n;
      const barW = Math.max(5, groupW * 0.34);

      ctx.font = isCompact ? "9px sans-serif" : "10px sans-serif";
      ctx.fillStyle = PALETTE.soft;
      ctx.fillRect(innerX, legendY, 9, 8);
      ctx.strokeStyle = PALETTE.line;
      ctx.strokeRect(innerX, legendY, 9, 8);
      ctx.fillStyle = PALETTE.sub;
      ctx.fillText("Ref", innerX + 13, legendY + 8);
      ctx.fillStyle = PALETTE.blue;
      ctx.fillRect(innerX + 42, legendY, 9, 8);
      ctx.fillStyle = PALETTE.sub;
      ctx.fillText("Boltzmann pi*", innerX + 55, legendY + 8);

      const maxP = 0.85;

      // Draw grid lines
      ctx.strokeStyle = PALETTE.line;
      ctx.lineWidth = 1;
      for (let i = 0; i <= 4; i++) {
        const val = (i / 4) * maxP;
        const py = baselineY - (i / 4) * chartH;
        ctx.beginPath();
        ctx.moveTo(innerX, py);
        ctx.lineTo(innerX + innerW, py);
        ctx.stroke();

        if (!isCompact || i % 2 === 0) {
          ctx.textAlign = "right";
          ctx.fillStyle = PALETTE.sub;
          ctx.font = "8.5px sans-serif";
          ctx.fillText(val.toFixed(2), innerX - 4, py + 3);
        }
      }

      const shortLabels = ["Concise", "y_w", "y_l", "Fluff"];
      for (let i = 0; i < n; i++) {
        const gx = innerX + i * groupW + groupW * 0.14;
        const hRef = clamp(res.piRef[i] / maxP, 0, 1) * chartH;
        const hStar = clamp(res.piStar[i] / maxP, 0, 1) * chartH;

        ctx.fillStyle = PALETTE.soft;
        ctx.fillRect(gx, baselineY - hRef, barW, hRef);
        ctx.strokeStyle = PALETTE.line;
        ctx.strokeRect(gx, baselineY - hRef, barW, hRef);

        ctx.fillStyle = PALETTE.blue;
        ctx.fillRect(gx + barW + 2, baselineY - hStar, barW, hStar);

        ctx.fillStyle = PALETTE.ink;
        ctx.font = isCompact ? "8.5px sans-serif" : "10px sans-serif";
        ctx.textAlign = "center";
        ctx.fillText(shortLabels[i], gx + barW + 1, baselineY + 11);
      }
      ctx.textAlign = "left";
    } else {
      const innerX = left.x + (isCompact ? 14 : 20);
      const innerW = isUltraCompact
        ? Math.max(60, left.w - (isCompact ? 22 : 30) - 118)
        : Math.max(60, left.w - (isCompact ? 22 : 30));
      const legendY = isUltraCompact ? left.y + 7 : left.y + 10;
      const chartTop = isUltraCompact ? left.y + 12 : left.y + 18;
      const maxChartBottom = isUltraCompact
        ? left.y + left.h - 16
        : Math.min(left.y + left.h - 18, trackY - 52);
      const chartH = Math.max(18, maxChartBottom - chartTop);
      const baselineY = chartTop + chartH;

      ctx.font = isCompact ? "9px sans-serif" : "10px sans-serif";
      ctx.fillStyle = PALETTE.blue;
      ctx.fillText("L_DPO(u)", innerX, legendY);
      ctx.fillStyle = PALETTE.orange;
      ctx.fillText("Grad beta(1-sig)", innerX + (isUltraCompact ? 54 : 60), legendY);

      ctx.strokeStyle = PALETTE.line;
      ctx.lineWidth = 1;
      for (let i = 0; i <= 4; i++) {
        const py = chartTop + (i / 4) * chartH;
        ctx.beginPath();
        ctx.moveTo(innerX, py);
        ctx.lineTo(innerX + innerW, py);
        ctx.stroke();
      }

      // Draw DPO Loss curve
      ctx.strokeStyle = PALETTE.blue;
      ctx.lineWidth = 2.4;
      ctx.beginPath();
      res.dpoCurve.forEach((pt, idx) => {
        const px = innerX + ((pt.delta + 4) / 8) * innerW;
        const py = baselineY - clamp(pt.loss / 4, 0, 1) * chartH;
        if (idx === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      });
      ctx.stroke();

      // Draw DPO gradient weight curve (normalized to beta max)
      ctx.strokeStyle = PALETTE.orange;
      ctx.lineWidth = 1.8;
      ctx.setLineDash([4, 3]);
      ctx.beginPath();
      res.dpoCurve.forEach((pt, idx) => {
        const px = innerX + ((pt.delta + 4) / 8) * innerW;
        const py = baselineY - clamp(pt.gradWeight / Math.max(0.25, sim.beta), 0, 1) * chartH;
        if (idx === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      });
      ctx.stroke();
      ctx.setLineDash([]);

      // Draw current point marker on loss curve
      const currDelta = sim.logPiRatioDelta;
      const currX = innerX + ((currDelta + 4) / 8) * innerW;
      const currLoss = Math.log1p(Math.exp(-sim.beta * currDelta));
      const currY = baselineY - clamp(currLoss / 4, 0, 1) * chartH;

      ctx.fillStyle = PALETTE.orange;
      ctx.beginPath();
      ctx.arc(currX, currY, 5.5, 0, Math.PI * 2);
      ctx.fill();
      ctx.strokeStyle = "#ffffff";
      ctx.lineWidth = 1.8;
      ctx.stroke();

      ctx.fillStyle = PALETTE.sub;
      ctx.font = "8.5px sans-serif";
      ctx.textAlign = "left";
      ctx.fillText("-4", innerX, baselineY + 11);
      ctx.textAlign = "center";
      ctx.fillText("0", innerX + innerW * 0.5, baselineY + 11);
      ctx.textAlign = "right";
      ctx.fillText("+4", innerX + innerW, baselineY + 11);
      ctx.textAlign = "left";
    }

    // Subtle track line for bottom drag handle
    ctx.strokeStyle = PALETTE.line;
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(trackX0, trackY);
    ctx.lineTo(trackX1, trackY);
    ctx.stroke();
    ctx.restore();

    // Right Panel: Goodhart Pareto Curve (Boltzmann) or Bradley-Terry Probability (DPO)
    ctx.save();
    ctx.beginPath();
    ctx.rect(right.x, right.y, right.w, right.h);
    ctx.clip();
    ctx.textAlign = "left";
    ctx.textBaseline = "alphabetic";

    if (sim.view === "boltzmann") {
      const innerX = right.x + 12;
      const innerW = Math.max(60, right.w - 22);
      const titleY = right.y + 10;
      const chartTop = right.y + 18;
      const baselineY = right.y + right.h - 14;
      const chartH = Math.max(28, baselineY - chartTop);

      ctx.font = isCompact ? "9px sans-serif" : "10px sans-serif";
      ctx.fillStyle = PALETTE.sub;
      ctx.fillText(isCompact ? "True Utility vs KL (beta)" : "True Utility vs KL Divergence (beta sweep)", innerX, titleY);

      ctx.strokeStyle = PALETTE.line;
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(innerX, chartTop);
      ctx.lineTo(innerX, baselineY);
      ctx.lineTo(innerX + innerW, baselineY);
      ctx.stroke();

      ctx.strokeStyle = PALETTE.orange;
      ctx.lineWidth = 2.4;
      ctx.beginPath();
      res.paretoCurve.forEach((pt, idx) => {
        const px = innerX + clamp(pt.klDiv / 1.5, 0, 1.0) * innerW;
        const py = baselineY - clamp((pt.trueReward + 0.5) / 2.0, 0.05, 0.95) * chartH;
        if (idx === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      });
      ctx.stroke();

      const currPx = innerX + clamp(res.klDiv / 1.5, 0, 1.0) * innerW;
      const currPy = baselineY - clamp((res.expectedTrueReward + 0.5) / 2.0, 0.05, 0.95) * chartH;

      ctx.fillStyle = PALETTE.blue;
      ctx.beginPath();
      ctx.arc(currPx, currPy, 5.5, 0, Math.PI * 2);
      ctx.fill();
      ctx.strokeStyle = "#ffffff";
      ctx.lineWidth = 1.8;
      ctx.stroke();

      ctx.fillStyle = PALETTE.ink;
      ctx.font = isCompact ? "8.5px sans-serif" : "10px sans-serif";
      ctx.textAlign = "right";
      ctx.fillText(`beta=${sim.beta.toFixed(2)} | opt=${res.optimalBeta.toFixed(2)}`, innerX + innerW - 2, chartTop + 11);
      ctx.fillStyle = PALETTE.sub;
      ctx.font = "8.5px sans-serif";
      ctx.textAlign = "left";
      ctx.fillText("KL -> 0", innerX, baselineY + 11);
      ctx.textAlign = "right";
      ctx.fillText("KL=1.5", innerX + innerW, baselineY + 11);
      ctx.textAlign = "left";
    } else {
      const innerX = right.x + 12;
      const innerW = Math.max(60, right.w - 24);
      const titleY = right.y + 10;

      ctx.font = isCompact ? "9px sans-serif" : "10px sans-serif";
      ctx.fillStyle = PALETTE.sub;
      ctx.fillText("P(y_w > y_l | x) = sig(r_w - r_l)", innerX, titleY);

      const availTop = right.y + 18;
      const availBot = right.y + right.h - 18;
      const availH = Math.max(36, availBot - availTop);
      const radius = Math.max(20, Math.min(innerW * 0.36, availH * 0.82));
      const centerX = right.x + right.w * 0.5;
      const centerY = Math.min(availBot - 4, availTop + radius + 8);

      ctx.strokeStyle = PALETTE.line;
      ctx.lineWidth = isCompact ? 9 : 13;
      ctx.beginPath();
      ctx.arc(centerX, centerY, radius, Math.PI, 2 * Math.PI);
      ctx.stroke();

      const prob = res.btProb;
      const endAngle = Math.PI + prob * Math.PI;

      ctx.strokeStyle = PALETTE.blue;
      ctx.lineWidth = isCompact ? 9 : 13;
      ctx.beginPath();
      ctx.arc(centerX, centerY, radius, Math.PI, endAngle);
      ctx.stroke();

      ctx.textAlign = "center";
      ctx.font = isCompact ? "bold 14px sans-serif" : "bold 18px sans-serif";
      ctx.fillStyle = PALETTE.ink;
      ctx.fillText(`${(prob * 100).toFixed(1)}%`, centerX, centerY - 6);

      ctx.font = isCompact ? "9px sans-serif" : "10.5px sans-serif";
      ctx.fillStyle = PALETTE.sub;
      ctx.fillText("Preferred Win Prob", centerX, centerY + 12);
      ctx.textAlign = "left";
    }
    ctx.restore();

    const handles = labL7RlhfBoltzmannDpo.getHandles
      ? labL7RlhfBoltzmannDpo.getHandles(safe, state)
      : [];
    for (const h of handles) {
      drawDragHandle(ctx, h, {
        hovered: isHandleFocused(state, h.id) || state.hoveredHandle === h.id,
        bounds: two.left
      });
    }

    ctx.restore();
  },

  getHud: (sim: LabL7Sim, params: LabParams): HudMetric[] => {
    syncSimWithParams(sim, params);
    const res = computeRlhfBoltzmannAndDpo({
      beta: sim.beta,
      marginRwMinusRl: sim.marginRwMinusRl,
      logPiRatioDelta: sim.logPiRatioDelta,
      hackAlpha: sim.hackAlpha
    });

    return [
      { label: "KL Div", value: res.klDiv.toFixed(3) },
      { label: "Proxy Rew", value: res.expectedProxyReward.toFixed(2) },
      { label: "True Util", value: res.expectedTrueReward.toFixed(2) },
      { label: "BT Prob", value: `${(res.btProb * 100).toFixed(0)}%` },
      { label: "DPO Loss", value: res.dpoLoss.toFixed(3) }
    ];
  },

  Inspector: LabL7Inspector
};
