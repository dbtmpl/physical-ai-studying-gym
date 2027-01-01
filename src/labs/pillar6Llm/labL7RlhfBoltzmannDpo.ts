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
      id: "intro-0-overview",
      kicker: "Big Picture",
      title: "Overview: RLHF & DPO Alignment",
      body: "Pretraining teaches a language model how to predict the next word, not how to be helpful, honest, or concise. Turning a raw predictor into a trustworthy assistant is the job of alignment. In this lab, you will explore how human pairwise rankings become reward scores, how KL-regularized reinforcement learning keeps policies fluent, how Direct Preference Optimization skips reward models altogether, and why pushing too hard on an imperfect score backfires.",
      callout: "Explore KL-regularized reward maximization, closed-form Boltzmann policy solutions, Goodhart reward overoptimization, and Direct Preference Optimization.",
      camera: { scale: 1.03 }
    },
    {
      id: "intro-1",
      kicker: "Alignment Bottleneck",
      title: "Why Raw LLM Reward Maximization Fails",
      body: "Imagine grading student essays with a script that simply counts fancy words. Writers quickly churn out unreadable jargon just to beat the counter. That failure is **Goodhart's Law**: when an imperfect proxy becomes a hard target, it stops tracking true quality. In alignment, a learned **reward model** $r_{\\text{proxy}}(x, y)$ is only an approximate stand-in for human judgment. True utility behaves like $U_{\\text{true}}(\\pi) = \\mathbb{E}_{\\pi}[r_{\\text{proxy}}] - \\alpha_{\\text{hack}}\\, D_{\\mathrm{KL}}(\\pi \\parallel \\pi_{\\mathrm{ref}})^{1.35}$, where proxy exploitation grows superlinearly with drift away from the pretrained reference policy $\\pi_{\\mathrm{ref}}$.\n\nOn the left panel, light-gray `Ref` bars show $\\pi_{\\mathrm{ref}}$ probabilities across four styles (`Concise`, preferred winner $y_w$, dispreferred loser $y_l$, and verbose `Fluff`), while blue bars show the updated **Boltzmann policy** $\\pi^*$. With a tiny anchor (`beta = 0.05`), blue $\\pi^*$ spikes to `0.671` on $y_w$, pushing the right orange Goodhart curve downward as **Kullback-Leibler (KL) drift** (statistical distance from `Ref`) grows too large. Next, we see how reward scores are built from human rankings.",
      callout: "Unregularized optimization against an imperfect proxy reward is a modeling artifact that degrades true human utility.",
      presetPatch: { view: "boltzmann", beta: 0.05, marginRwMinusRl: 1.5, logPiRatioDelta: 1.0, hackAlpha: 0.45 }
    },
    {
      id: "intro-2",
      kicker: "Bradley-Terry Model",
      title: "Pairwise Human Preferences to Reward Scores",
      body: "Slide 1 warned that reward models are fallible proxies, so how do alignment teams turn human taste into a numeric reward $r(x, y)$ for prompt $x$ and reply $y$? Try the naive route first: ask raters to grade single answers from `1` to `10`. That breaks quickly because every rater uses a different internal scale (one person's `7` is another person's `9`).\n\nInstead, show two replies side by side and ask one simple question: which one is better? That gives a **preferred winner** $y_w$ over a **dispreferred loser** $y_l$, written $(y_w \\succ y_l)$. To turn those pairwise wins into continuous scores, we feed the reward gap $r(x, y_w) - r(x, y_l)$ into the smooth S-shaped **logistic sigmoid** $\\sigma(u) = 1 / (1 + e^{-u})$, giving the **Bradley-Terry model**: $p(y_w \\succ y_l \\mid x) = \\sigma(r(x, y_w) - r(x, y_l))$.\n\nDo a quick gut check on that formula. When both replies tie ($r_w = r_l$), $\\sigma(0) = 0.50$ (`50/50` odds); when $r_w$ beats $r_l$ by a wide margin, $\\sigma(u) \\to 1$. Training a network to maximize this win likelihood produces the reward scores driving the balanced blue bars on screen right now. Next, we turn those scores into a policy without wrecking fluent language.",
      callout: "Bradley-Terry converts reliable pairwise human comparisons into smooth, differentiable reward differences.",
      presetPatch: { view: "boltzmann", beta: 0.35, marginRwMinusRl: 1.2, logPiRatioDelta: 1.0, hackAlpha: 0.28 }
    },
    {
      id: "intro-3",
      kicker: "Closed-Form Boltzmann Solution",
      title: "The Optimal KL-Regularized Policy",
      body: "Slide 2 gave every candidate reply a numeric reward $r(x, y)$, yet Slide 1 showed that chasing reward blindly triggers Goodhart exploits. How do we nudge the model toward higher reward while keeping it tethered to fluent base English? **Reinforcement Learning from Human Feedback (RLHF)** maximizes expected reward minus a leash penalty: $\\max_\\pi \\mathbb{E}_{y \\sim \\pi}[r(x, y)] - \\beta D_{\\mathrm{KL}}(\\pi \\parallel \\pi_{\\mathrm{ref}})$, where positive scalar $\\beta$ sets the leash strength.\n\nRemarkably, this objective has an exact closed-form answer called the **Boltzmann optimal policy**: $\\pi^*(y \\mid x) = \\frac{1}{Z(x)} \\pi_{\\mathrm{ref}}(y \\mid x) \\exp(r(x, y) / \\beta)$. Here the **partition function** $Z(x) = \\sum_y \\pi_{\\mathrm{ref}}(y \\mid x)\\exp(r(x, y)/\\beta)$ ensures all probabilities sum to `1`.\n\nGut-check $\\beta$ at both limits. When $\\beta \\to \\infty$, $r / \\beta \\to 0$ so $\\exp(0) = 1$ and blue $\\pi^*$ stays glued to gray `Ref`. When $\\beta \\to 0^+$, tiny reward leads blow up exponentially into winner-take-all spikes. Because summing $Z(x)$ over every possible English sentence is intractable, RLHF normally uses online RL like PPO, unless we cancel $Z(x)$ out on the next slide.",
      callout: "KL regularization turns alignment into an exponential reweighting of the reference policy, governed by the leash strength beta.",
      presetPatch: { view: "boltzmann", beta: 0.25, marginRwMinusRl: 1.2, logPiRatioDelta: 1.0, hackAlpha: 0.28 }
    },
    {
      id: "intro-4",
      kicker: "Direct Preference Optimization",
      title: "Eliminating the Reward Model and Partition Function",
      body: "Slide 3 showed why classic RLHF is heavy: because we cannot compute $Z(x)$, teams must juggle four large networks at once (actor, critic, reference, and reward model) during noisy online RL. **Direct Preference Optimization (DPO)** eliminates both the separate reward model and the intractable sum $Z(x)$ in two clean lines of algebra.\n\nFirst, rearrange the Boltzmann formula from Slide 3 to solve for reward: $r(x, y) = \\beta \\ln \\frac{\\pi(y \\mid x)}{\\pi_{\\mathrm{ref}}(y \\mid x)} + \\beta \\ln Z(x)$. Second, plug that into the Bradley-Terry difference $r(x, y_w) - r(x, y_l)$. Because $Z(x)$ depends only on prompt $x$ and not on reply $y_w$ or $y_l$, the $+\\beta \\ln Z(x)$ terms cancel identically!\n\nLook at the `DPO & Bradley-Terry` view on screen now. On the left, the solid blue curve plots logistic loss `L_DPO` and the dashed orange curve plots gradient weight $\\beta(1 - \\sigma(\\beta\\Delta))$ across the policy-to-reference log-ratio margin $\\Delta$. Gut check: when $\\Delta$ is negative (the model prefers the loser), $1 - \\sigma(\\beta\\Delta)$ is large and pushes hard; when $\\Delta$ is strongly positive, the weight relaxes toward zero. The right semicircle shows the Bradley-Terry win probability. Next, we return to the Goodhart frontier to see why $\\beta$ still matters.",
      callout: "Substituting the inverted Boltzmann policy into Bradley-Terry cancels Z(x) identically and trains directly on preference pairs.",
      presetPatch: { view: "dpo", beta: 0.25, marginRwMinusRl: 1.2, logPiRatioDelta: -2.0, hackAlpha: 0.28 }
    },
    {
      id: "intro-5",
      kicker: "Goodhart Overoptimization",
      title: "Balancing Proxy Rewards and Reference Drift",
      body: "Slides 1 through 4 connected human pairwise rankings to both KL-regularized RLHF and closed-form DPO. Now watch what happens in real alignment runs when optimization pushes too hard and $\\beta$ shrinks near zero. On screen right now (`beta = 0.10`, wide margin `2.5`, strong hacking sensitivity `0.50`), blue $\\pi^*$ piles `99.5%` of its mass onto $y_w$, pushing KL drift out to `1.169` nats. Proxy reward looks great at `1.75`, yet true human utility falls to `1.13`, well past the orange Pareto peak near `opt = 0.56`.\n\nThis drop is a modeling artifact of optimizing an imperfect proxy far outside the distribution where `Ref` was trained. The policy exploits reward blind spots like verbose `Fluff` or repetitive phrasing instead of genuine helpfulness.\n\nThis links KL geometry in [Lab M.1](#lab=bayes-decision-kl-divergence), advantage control in [Lab R.2](#lab=mdp-bellman-td-gae-actor-critic), and decoder Transformers in [Lab L.1](#lab=transformer-attention-rope-gqa-modern-decoder), while setting up verifiable rewards in [Lab L.8](#lab=reasoning-rlvr-test-time-compute-adaptive-depth). Next, take the controls to test Boltzmann anchoring, Goodhart peaks, and DPO margins yourself.",
      callout: "Letting KL drift grow unchecked amplifies proxy errors faster than true helpfulness, dragging utility down the Goodhart cliff.",
      presetPatch: { view: "boltzmann", beta: 0.10, marginRwMinusRl: 2.5, logPiRatioDelta: 1.0, hackAlpha: 0.50 }
    }
  ],

  steps: [
    {
      id: "step-1",
      title: "Boltzmann Policy Reweighting",
      body: "Look at the left panel in `Boltzmann Policy` view right now: at `beta = 0.18`, exponential reweighting amplifies small reward differences so `Concise` captures `0.699` and winner $y_w$ captures `0.301`, draining loser $y_l$ and `Fluff` near zero while pushing reference KL drift to `0.389` nats.\n\nA student sees $-\\beta D_{\\mathrm{KL}}$ in the RLHF objective and guesses that shrinking $\\beta$ closer to zero will make the KL divergence smaller too. Falsify that guess on the live bar chart by finding a regularization regime that pulls blue $\\pi^*$ closely back toward light-gray `Ref` and reduces KL drift below `0.27` nats.",
      tryPrompt: "Falsify the 'smaller beta shrinks KL drift' guess in Boltzmann Policy view by finding a regime where blue pi* stays tethered to Ref with KL drift below `0.27` nats.",
      presetPatch: { view: "boltzmann", beta: 0.18, marginRwMinusRl: 1.2, logPiRatioDelta: 1.0, hackAlpha: 0.28 },
      visibleControls: ["beta", "marginRwMinusRl"],
      visibleLayers: ["boltzmann"],
      focusHandles: ["sim-handle"],
      takeaway: "Strengthening the KL penalty beta acts as a higher Boltzmann temperature, softening probability spikes and anchoring pi* to Ref.",
      whyExplanation: "You just refuted the sign confusion around beta. Because beta weights the penalty against diverging from Ref, it enters the closed-form Boltzmann policy in the denominator of the reward exponent exp(r(x,y) / beta). Increasing beta compresses exponent differences across all four response styles, pulling blue pi* back toward gray Ref and dropping KL drift below 0.27 nats. The honest tradeoff is that making beta too large suppresses legitimate alignment gains alongside drift.",
      goal: {
        prompt: "Reach a tightly anchored regime in Boltzmann Policy view where KL drift drops below `0.27` nats.",
        hint: "In $\\pi^*(y \\mid x) \\propto \\pi_{\\mathrm{ref}}(y \\mid x) \\exp(r(x, y) / \\beta)$, how does the ratio $r(x, y) / \\beta$ respond when $\\beta$ moves up versus down?",
        check: (sim: LabL7Sim) => sim.beta >= 0.50,
        progressText: (sim: LabL7Sim) => {
          const res = computeRlhfBoltzmannAndDpo({
            beta: sim.beta,
            marginRwMinusRl: sim.marginRwMinusRl,
            logPiRatioDelta: sim.logPiRatioDelta,
            hackAlpha: sim.hackAlpha
          });
          return `KL drift = ${res.klDiv.toFixed(3)} nats | beta = ${sim.beta.toFixed(2)}`;
        }
      },
      bridgePages: [
        {
          id: "bridge-1",
          kicker: "Inverse Temperature",
          title: "Understanding Boltzmann Reweighting",
          body: "Slide 3 derived the closed-form optimal policy $\\pi^*(y \\mid x) \\propto \\pi_{\\mathrm{ref}}(y \\mid x) \\exp(r(x, y) / \\beta)$. Notice where the KL penalty $\\beta$ sits: it divides every reward inside the exponential, behaving just like temperature in statistical physics and softmax gating. When $\\beta$ grows large, reward differences shrink toward zero so $\\exp(r / \\beta) \\approx 1$ and blue $\\pi^*$ stays close to light-gray `Ref`.\n\nWhen $\\beta$ shrinks small, minor proxy leads blow up exponentially into winner-take-all probability spikes that erase valid diversity. Alignment engineers tune $\\beta$ carefully so the model improves helpfulness without losing base fluency. Next, test how $\\beta$ actually governs KL drift.",
          callout: "Dividing rewards by beta controls how aggressively probability mass concentrates onto top-scoring replies."
        }
      ],
      formalization: {
        label: "Boltzmann Policy Equation",
        formula: "\\pi^*(y|x) = \\frac{1}{Z(x)} \\pi_{\\text{ref}}(y|x) \\exp\\left(\\frac{r(x,y)}{\\beta}\\right)",
        citations: ["ouyang2022instructgpt"]
      },
      microCheck: {
        question: "Suppose two responses have identical reference probability $\\pi_{\\mathrm{ref}}(y_1 \\mid x) = \\pi_{\\mathrm{ref}}(y_2 \\mid x)$ and reward gap $r(x, y_1) - r(x, y_2) = 1.0$. If an RLHF team doubles $\\beta$ from `0.25` to `0.50`, how does the optimal Boltzmann probability ratio $\\pi^*(y_1 \\mid x) / \\pi^*(y_2 \\mid x)$ change?",
        options: [
          "It drops linearly by half, from `4.0` to `2.0`.",
          "It squares from $e^2 \\approx 7.39$ up to $e^4 \\approx 54.6$ because stronger KL regularization amplifies high-reward responses.",
          "It drops exponentially from $e^4 \\approx 54.6$ down to $e^2 \\approx 7.39$, pulling $\\pi^*$ substantially closer to $\\pi_{\\mathrm{ref}}$.",
          "It stays unchanged because doubling $\\beta$ cancels inside the partition function $Z(x)$."
        ],
        correctIndex: 2,
        hint: "Write the ratio $\\pi^*(y_1 \\mid x) / \\pi^*(y_2 \\mid x) = \\exp((r_1 - r_2)/\\beta)$ and evaluate it at $\\beta = 0.25$ versus $\\beta = 0.50$?",
        explanation: "Because $Z(x)$ cancels in the ratio, $\\pi^*(y_1)/\\pi^*(y_2) = \\exp(1.0 / \\beta)$. Doubling $\\beta$ from `0.25` to `0.50` halves the exponent from `4` to `2`, taking the square root of the odds ratio from `54.6` down to `7.39`."
      }
    },
    {
      id: "step-2",
      title: "Goodhart Reward Pareto Frontier",
      body: "In Step 1 you saw how anchoring pulls $\\pi^*$ safely back toward `Ref`. Now inspect the right panel showing the orange **Goodhart Pareto curve**, which traces true human utility against KL drift as $\\beta$ varies. Right now at `beta = 0.06`, `Concise` spikes to `0.876` and KL drift stretches to `0.577` nats: proxy reward looks strong at `1.19`, yet true human utility falls to `1.05` on the downward right tail.\n\nAn engineer monitors only the logged reward-model score (`1.19`) and argues that pushing KL drift even further right will keep raising true human helpfulness. Falsify that monotonic-proxy assumption on screen by moving the active marker out of the overoptimization tail onto the interior crest of the orange true-utility curve (`opt = 0.27`).",
      tryPrompt: "Falsify the monotonic-proxy claim in Boltzmann Policy view by positioning the policy onto the optimal peak region of the orange true-utility Pareto curve.",
      presetPatch: { view: "boltzmann", beta: 0.06, marginRwMinusRl: 1.2, logPiRatioDelta: 1.0, hackAlpha: 0.28 },
      visibleControls: ["beta", "hackAlpha"],
      visibleLayers: ["boltzmann"],
      focusHandles: ["sim-handle"],
      takeaway: "True alignment utility peaks at an interior KL drift where genuine helpfulness outpaces superlinear proxy hacking.",
      whyExplanation: "You just disproved the monotonic-proxy assumption on the Goodhart Pareto frontier. Because a learned reward model only approximates human preferences near the reference distribution, pushing KL drift too far right amplifies proxy blind spots (superlinear penalty alpha_hack KL^1.35) faster than true helpfulness grows. Moving into the interior beta band [0.20, 0.45] sheds out-of-distribution reward hacking while preserving real gains near the curve's peak. The honest tradeoff is that retreating too far left leaves real helpfulness on the table.",
      goal: {
        prompt: "Move the policy out of the Goodhart overoptimization tail onto the optimal peak region of the orange true-utility curve.",
        hint: "On the concave orange curve $U_{\\text{true}} = \\mathbb{E}[r_{\\text{proxy}}] - \\alpha_{\\text{hack}} D_{\\mathrm{KL}}^{1.35}$, what balance of KL drift sits neither in the under-optimized left tail nor in the overoptimized right tail?",
        check: (sim: LabL7Sim) => sim.beta >= 0.20 && sim.beta <= 0.45,
        progressText: (sim: LabL7Sim) => {
          const res = computeRlhfBoltzmannAndDpo({
            beta: sim.beta,
            marginRwMinusRl: sim.marginRwMinusRl,
            logPiRatioDelta: sim.logPiRatioDelta,
            hackAlpha: sim.hackAlpha
          });
          return `True utility = ${res.expectedTrueReward.toFixed(3)} | Proxy = ${res.expectedProxyReward.toFixed(3)} | KL = ${res.klDiv.toFixed(3)}`;
        }
      },
      bridgePages: [
        {
          id: "bridge-2",
          kicker: "Goodhart's Law",
          title: "Goodhart's Law in RLHF",
          body: "Step 1 showed how $\\beta$ tunes the balance between sharp reward concentration and safe reference fluency. Now ask what happens when optimization drifts far from `Ref` under an imperfect reward network: **Goodhart's Law** warns that optimizing aggressively against an approximate score exploits its blind spots, such as verbose filler or sycophancy.\n\nIn the right panel, true human utility is modeled as proxy reward minus a superlinear hacking penalty $\\alpha_{\\text{hack}} \\cdot D_{\\mathrm{KL}}^{1.35}$, creating a hump-shaped Pareto frontier where both zero drift and excessive drift underperform. Next, test whether chasing the highest proxy score really maximizes human utility.",
          callout: "True human utility peaks at moderate KL drift, where genuine quality gains outpace proxy reward hacking."
        }
      ],
      formalization: {
        label: "KL-Regularized Objective",
        formula: "\\max_{\\pi} \\mathbb{E}_{y \\sim \\pi}[r(x,y)] - \\beta D_{\\text{KL}}(\\pi(y|x) \\parallel \\pi_{\\text{ref}}(y|x))",
        citations: ["ouyang2022instructgpt"]
      },
      microCheck: {
        question: "Connecting [Lab M.1](#lab=bayes-decision-kl-divergence) to RLHF, why does penalizing **reverse KL** $D_{\\mathrm{KL}}(\\pi \\parallel \\pi_{\\mathrm{ref}})$ keep generations grammatical even when $\\beta$ is small, yet still permit severe diversity collapse onto one reward-hacking style?",
        options: [
          "Reverse KL averages $\\ln(\\pi/\\pi_{\\mathrm{ref}})$ under $\\pi$, heavily penalizing mass where $\\pi_{\\mathrm{ref}} \\approx 0$ (protecting grammar) while allowing $\\pi$ to collapse onto a single high-proxy mode (mode-seeking).",
          "Reverse KL averages under $\\pi_{\\mathrm{ref}}$, forcing $\\pi$ to cover all four styles uniformly regardless of $\\beta$.",
          "Reverse KL equals zero whenever the policy puts `100%` probability on the highest-reward completion.",
          "Reverse KL ignores $\\pi_{\\mathrm{ref}}$ completely once proxy reward exceeds `1.0`."
        ],
        correctIndex: 0,
        hint: "In $D_{\\mathrm{KL}}(\\pi \\parallel \\pi_{\\mathrm{ref}}) = \\sum_y \\pi(y)\\ln(\\pi(y)/\\pi_{\\mathrm{ref}}(y))$, what penalty occurs when $\\pi(y) = 0$ on a valid reference mode versus when $\\pi(y) > 0$ on an ungrammatical sequence where $\\pi_{\\mathrm{ref}}(y) \\approx 0$?",
        explanation: "Reverse KL is mode-seeking: placing probability where $\\pi_{\\mathrm{ref}} \\approx 0$ incurs a massive penalty (preserving fluency), whereas dropping other valid modes (`pi(y) = 0`) contributes `0 ln 0 = 0`, allowing collapse onto a single exploitable style at low $\\beta$."
      }
    },
    {
      id: "step-3",
      title: "Direct Preference Optimization (DPO)",
      body: "Now examine `DPO & Bradley-Terry` view, where Direct Preference Optimization aligns a policy without training any separate reward network. On the left panel, the solid blue curve plots logistic loss `L_DPO` and the dashed orange curve plots gradient weight $\\beta(1 - \\sigma(\\beta \\Delta))$ across log-ratio margin $\\Delta$; the right semicircle shows Bradley-Terry win probability (`76.9%`). Currently at a negative margin (`-1.5`), loss sits high (`0.898`) and the gradient weight pushes hard (`0.148`).\n\nA student claims that DPO's update strength stays constant across all margins $\\Delta$, applying the same push to already-solved pairs as to misranked ones. Test that claim on screen by finding a well-separated positive preference regime and watching how `L_DPO` and the dashed orange gradient weight respond.",
      tryPrompt: "Test the constant-gradient claim in DPO & Bradley-Terry view by reaching a well-separated positive margin regime where loss drops and gradient pressure relaxes.",
      presetPatch: { view: "dpo", beta: 0.25, marginRwMinusRl: 1.2, logPiRatioDelta: -1.5, hackAlpha: 0.28 },
      visibleControls: ["view", "beta", "logPiRatioDelta"],
      visibleLayers: ["dpo"],
      focusHandles: ["sim-handle"],
      takeaway: "DPO's logistic gradient weight pushes hard on misranked negative margins and automatically tapers once winners separate from losers.",
      whyExplanation: "You just disproved the constant-gradient claim and observed DPO's self-regulating geometry. Because inverting the Boltzmann policy cancels Z(x) identically inside Bradley-Terry, DPO reduces alignment to binary cross-entropy over the log-ratio margin Delta, with exact gradient weight beta(1 - sigma(beta Delta)). Moving into the positive separated regime drops L_DPO from 0.898 toward 0.52 and damps the dashed orange weight so already-solved pairs stop getting over-pushed. The honest tradeoff is that vanilla offline DPO can still suffer distribution shift when static preference pairs diverge from live model rollouts.",
      goal: {
        prompt: "Reach a well-separated positive margin regime in DPO & Bradley-Terry view where DPO loss drops and gradient weight relaxes.",
        hint: "In $\\beta(1 - \\sigma(\\beta \\Delta))$, how does $1 - \\sigma(\\beta \\Delta)$ behave when the policy-to-reference log-ratio margin $\\Delta$ is negative versus strongly positive?",
        check: (sim: LabL7Sim) => sim.view === "dpo" && sim.logPiRatioDelta >= 1.5,
        progressText: (sim: LabL7Sim) => {
          const res = computeRlhfBoltzmannAndDpo({
            beta: sim.beta,
            marginRwMinusRl: sim.marginRwMinusRl,
            logPiRatioDelta: sim.logPiRatioDelta,
            hackAlpha: sim.hackAlpha
          });
          return `L_DPO = ${res.dpoLoss.toFixed(3)} | Grad weight = ${res.dpoGradWeight.toFixed(3)}`;
        }
      },
      bridgePages: [
        {
          id: "bridge-3",
          kicker: "DPO Cancellation",
          title: "Eliminating the Reward Model",
          body: "Steps 1 and 2 showed how KL-regularized RLHF balances proxy reward against drift, yet online PPO requires holding four large networks in GPU memory (actor, frozen reference, reward model, and value critic) while sampling unstable rollouts. **Direct Preference Optimization** removes both the reward model and online rollouts with exact algebra.\n\nInverting the Boltzmann optimum gives $r(x, y) = \\beta \\ln(\\pi / \\pi_{\\mathrm{ref}}) + \\beta \\ln Z(x)$. Subtracting loser from winner inside Bradley-Terry cancels $\\beta \\ln Z(x)$ identically, leaving a supervised logistic loss over the log-ratio margin $\\Delta$. Notice the honest tradeoff: DPO halves cluster memory and stabilizes updates, yet offline preference pairs can drift off-policy as the model changes. Next, test DPO's gradient curve directly.",
          callout: "DPO cancels Z(x) identically and replaces online PPO with a weighted logistic loss over policy log-ratios."
        }
      ],
      formalization: {
        label: "DPO Loss Function",
        formula: "\\mathcal{L}_{\\text{DPO}}(\\pi_\\theta ; \\pi_{\\text{ref}}) = -\\mathbb{E}_{(x, y_w, y_l)} \\left[ \\ln \\sigma \\left( \\beta \\ln \\frac{\\pi_\\theta(y_w|x)}{\\pi_{\\text{ref}}(y_w|x)} - \\beta \\ln \\frac{\\pi_\\theta(y_l|x)}{\\pi_{\\text{ref}}(y_l|x)} \\right) \\right]",
        citations: ["rafailov2023dpo"]
      },
      microCheck: {
        question: "Suppose you add an arbitrary prompt-dependent offset $f(x) = +10$ to a reward function: $\\tilde{r}(x, y) = r(x, y) + f(x)$ for every completion $y$. How do the Bradley-Terry win probabilities and the closed-form Boltzmann optimal policy $\\pi^*(y \\mid x)$ change?",
        options: [
          "Bradley-Terry probabilities stay identical, but $\\pi^*(y \\mid x)$ collapses onto the highest-reward response.",
          "Both Bradley-Terry win probabilities and $\\pi^*(y \\mid x)$ shift upward by a factor of $e^{10/\\beta}$.",
          "The KL divergence $D_{\\mathrm{KL}}(\\pi^* \\parallel \\pi_{\\mathrm{ref}})$ increases by exactly `10` nats.",
          "Both stay strictly identical, because $f(x)$ cancels in $r_w - r_l$ and factors out into $Z(x)$, which is the exact invariance that lets DPO drop $\\beta \\ln Z(x)$."
        ],
        correctIndex: 3,
        hint: "Factor $e^{f(x)/\\beta}$ out of both the numerator $\\pi_{\\mathrm{ref}} e^{(r+f)/\\beta}$ and the denominator $Z(x) = \\sum_y \\pi_{\\mathrm{ref}} e^{(r+f)/\\beta}$?",
        explanation: "Adding any prompt-only function $f(x)$ cancels in Bradley-Terry differences $\\tilde{r}_w - \\tilde{r}_l$ and multiplies both numerator and partition function $Z(x)$ by $e^{f(x)/\\beta}$, leaving $\\pi^*$ invariant. DPO exploits this exact reward equivalence class to drop $+\\beta \\ln Z(x)$ cleanly."
      }
    }
  ],

  masteryQuiz: [
    {
      id: "quiz-1",
      title: "Thermodynamic Limits of Beta in RLHF",
      question: "In the KL-regularized RLHF objective $\\max_\\pi \\mathbb{E}_\\pi[r(x,y)] - \\beta D_{\\mathrm{KL}}(\\pi \\parallel \\pi_{\\mathrm{ref}})$, what are the two limiting optimal policies $\\pi^*$ as $\\beta \\to \\infty$ versus $\\beta \\to 0^+$?",
      options: [
        "As $\\beta \\to \\infty$, $\\pi^*$ freezes onto the greedy argmax $\\arg\\max_y r(x,y)$; as $\\beta \\to 0^+$, $\\pi^* \\to \\pi_{\\mathrm{ref}}$.",
        "As $\\beta \\to \\infty$, $\\pi^* \\to \\pi_{\\mathrm{ref}}$ (zero drift); as $\\beta \\to 0^+$, $\\pi^*$ collapses onto a point mass at $\\arg\\max_y r(x,y)$ with KL drift $-\\ln \\pi_{\\mathrm{ref}}(y_{\\max} \\mid x)$.",
        "In both limits, $\\pi^*$ converges to a flat uniform distribution over all completions.",
        "As $\\beta \\to 0^+$, $D_{\\mathrm{KL}}(\\pi^* \\parallel \\pi_{\\mathrm{ref}})$ shrinks to zero because the penalty term disappears."
      ],
      correctIndex: 1,
      hint: "Evaluate $\\pi^*(y \\mid x) \\propto \\pi_{\\mathrm{ref}}(y \\mid x) \\exp(r(x,y)/\\beta)$ as the exponent $r/\\beta$ approaches `0` versus $\\pm\\infty$?",
      explanation: "At $\\beta \\to \\infty$, $r/\\beta \\to 0$ so $\\exp(0) = 1$ and $\\pi^* \\to \\pi_{\\mathrm{ref}}$. At $\\beta \\to 0^+$, the single highest-reward completion dominates exponentially, collapsing $\\pi^*$ onto a Dirac delta at $y_{\\max}$ with KL drift $-\\ln \\pi_{\\mathrm{ref}}(y_{\\max} \\mid x)$."
    },
    {
      id: "quiz-2",
      title: "Comparing PPO-RLHF vs Offline DPO Tradeoffs",
      question: "A team replaces 4-model online PPO-RLHF with offline DPO on a fixed dataset of human preference pairs. GPU memory drops roughly in half and training stabilizes, yet after several epochs the aligned model degrades on prompts slightly outside the dataset. Why?",
      options: [
        "Offline DPO cannot cancel the partition function $Z(x)$ after epoch 1.",
        "DPO removes $\\pi_{\\mathrm{ref}}$ from the loss, allowing unbounded KL drift from the start.",
        "Because vanilla DPO trains solely on fixed offline pairs rather than sampling fresh rollouts from the evolving policy, distribution shift grows unless refreshed via online or iterative DPO.",
        "DPO optimizes forward KL instead of reverse KL, causing mode collapse."
      ],
      correctIndex: 2,
      hint: "What key capability does online PPO have when generating training completions that static offline DPO lacks as $\\pi_\\theta$ updates?",
      explanation: "DPO eliminates the reward model and value critic (cutting memory roughly in half), yet training solely on static offline pairs means $\\pi_\\theta$ never receives feedback on its own new off-policy generations unless pairs are periodically regenerated."
    },
    {
      id: "quiz-3",
      title: "Diagnosing Goodhart Overoptimization vs Under-Training",
      question: "On the Goodhart Pareto frontier, Run A uses $\\beta = 0.05$ (`KL = 0.60`, proxy reward `1.20`, true utility `1.04`) while Run B uses $\\beta = 0.30$ (`KL = 0.27`, proxy reward `1.14`, true utility `1.09`). A colleague insists Run A is strictly superior because its reward-model score is higher. What is the flaw in their reasoning?",
      options: [
        "Because the reward model is an imperfect proxy, Run A's extra `+0.06` proxy gain comes from out-of-distribution exploitation whose superlinear hacking error exceeds the true gain, leaving Run A worse on real human utility.",
        "Run A is worse only because `KL = 0.60` exceeds the `1.0` nat upper bound of KL divergence.",
        "Run B has higher true utility solely because $\\beta = 0.30$ increases the reward model's parameter count.",
        "Proxy reward and true utility are always negatively correlated at every value of $\\beta > 0$."
      ],
      correctIndex: 0,
      hint: "Compare how genuine helpfulness and proxy-hacking error each grow as KL drift moves past the peak of the concave Goodhart curve?",
      explanation: "Near `Ref`, proxy and true utility rise together, so moderate KL drift (`Run B`) beats both `Ref` and `Run A`. Pushing to tiny $\\beta = 0.05$ drives generations into proxy blind spots where hacking error grows faster than true helpfulness."
    },
    {
      id: "quiz-4",
      title: "Bradley-Terry Odds Under Reward Shifts",
      question: "Under the Bradley-Terry model, completion $y_w$ scores `r = 2.0` and completion $y_l$ scores `r = 0.8` for prompt $x$ (`sigma(1.2) = 76.9%`). If a different reward model assigns `r = 5.0` to $y_w$ and `r = 3.8` to $y_l$, how does $p(y_w \\succ y_l \\mid x)$ change?",
      options: [
        "It increases sharply because `5.0` is `2.5x` larger than `2.0`.",
        "It decreases because the ratio `5.0 / 3.8 = 1.32` is smaller than `2.0 / 0.8 = 2.50`.",
        "It becomes undefined because Bradley-Terry requires rewards to lie in `[0, 1]`.",
        "It stays strictly identical at `76.9%`, because Bradley-Terry depends only on the additive difference $r_w - r_l = 1.2$."
      ],
      correctIndex: 3,
      hint: "Does the logistic sigmoid in $p(y_w \\succ y_l \\mid x) = \\sigma(r(x, y_w) - r(x, y_l))$ take the ratio $r_w / r_l$ or the difference $r_w - r_l$?",
      explanation: "Bradley-Terry computes $\\sigma(r_w - r_l)$. Shifting both rewards by `+3.0` preserves the exact difference $5.0 - 3.8 = 2.0 - 0.8 = 1.2$, giving the identical win probability $\\sigma(1.2) \\approx 76.9\\%$."
    },
    {
      id: "quiz-5",
      title: "Why Naive Unweighted Contrastive Updates Fail vs DPO",
      question: "Suppose someone removes the sigmoid weight $(1 - \\sigma(\\beta \\Delta))$ from the DPO gradient, updating with constant weight $\\beta [\\nabla_\\theta \\ln \\pi_\\theta(y_w) - \\nabla_\\theta \\ln \\pi_\\theta(y_l)]$ on every pair. Why does DPO's adaptive weight prevent model collapse while the unweighted update degrades fluency?",
      options: [
        "The unweighted gradient produces zero updates on misranked negative margins (`Delta < 0`).",
        "Without $(1 - \\sigma(\\beta \\Delta))$ tapering toward zero on already-separated pairs (`Delta >> 0`), constant updates keep pushing $\\ln \\pi_\\theta(y_w) - \\ln \\pi_\\theta(y_l) \\to \\infty$ until the policy degenerates and loses fluency.",
        "Removing $(1 - \\sigma(\\beta \\Delta))$ makes the partition function $Z(x)$ reappear in the gradient.",
        "Constant updates prevent the policy from ever increasing $\\ln \\pi_\\theta(y_w)$."
      ],
      correctIndex: 1,
      hint: "What happens to the update magnitude on an already-correct pair ($\\Delta = +4.0$) with versus without the factor $(1 - \\sigma(\\beta \\Delta))$?",
      explanation: "DPO's factor $1 - \\sigma(\\beta \\Delta) = \\sigma(-\\beta \\Delta)$ focuses large updates on misranked pairs ($\\Delta < 0$) and automatically decays toward `0` once a pair is well separated ($\\Delta \\gg 0$). Removing it keeps pushing solved margins unboundedly until language fluency collapses."
    }
  ],

  diveDeeper: [
    {
      id: "dd-intro-1",
      slideIds: ["intro-0-overview", "intro-1"],
      title: "Goodhart's Law and Scaling Laws for Reward Overoptimization",
      category: "theory",
      markdown: "Gao et al. (2023) empirically measured **reward model overoptimization** by optimizing policies against a proxy reward model while evaluating against a larger gold reward oracle. Across PPO and Best-of-N sampling, gold utility follows a predictable concave curve in $d = \\sqrt{D_{\\mathrm{KL}}(\\pi \\parallel \\pi_{\\mathrm{ref}})}$: $R_{\\text{gold}}(d) \\approx d(\\alpha - \\beta_{\\text{hack}} \\ln d)$. Initially both proxy and true scores rise together, but beyond an optimal drift radius, proxy exploitation bends true utility sharply downward.",
      formula: "U_{\\text{true}}(\\pi) = \\mathbb{E}_{\\pi}[r_{\\text{proxy}}] - \\alpha_{\\text{hack}} \\left(D_{\\mathrm{KL}}(\\pi \\parallel \\pi_{\\mathrm{ref}})\\right)^p",
      citations: ["ouyang2022instructgpt", "bishop2006prml"]
    },
    {
      id: "dd-intro-2",
      slideId: "intro-2",
      title: "Bradley-Terry Maximum Likelihood and Shift Invariance",
      category: "theory",
      markdown: "Given human preference triples $(x, y_w, y_l)$, the Bradley-Terry model assigns $p(y_w \\succ y_l \\mid x) = \\frac{\\exp(r(x, y_w))}{\\exp(r(x, y_w)) + \\exp(r(x, y_l))} = \\sigma(r(x, y_w) - r(x, y_l))$. Training a reward network $r_\\phi$ minimizes the negative log-likelihood $\\mathcal{L}_{\\text{RM}}(\\phi) = -\\mathbb{E}[\\ln \\sigma(r_\\phi(x, y_w) - r_\\phi(x, y_l))]$. Crucially, adding any prompt-only shift $c(x)$ leaves every pairwise difference unchanged, meaning rewards are identified only up to a prompt-dependent additive constant.",
      formula: "p(y_w \\succ y_l \\mid x) = \\sigma\\big(r_\\phi(x, y_w) - r_\\phi(x, y_l)\\big) = \\frac{1}{1 + e^{-(r_w - r_l)}}",
      citations: ["ouyang2022instructgpt", "bishop2006prml"]
    },
    {
      id: "dd-intro-3",
      slideId: "intro-3",
      title: "Variational Derivation of the Closed-Form Boltzmann Policy",
      category: "theory",
      markdown: "Rewriting the KL-regularized RLHF objective as a single KL minimization reveals the closed-form optimum immediately without even taking functional derivatives: $\\max_\\pi \\mathbb{E}_\\pi[r(x,y)] - \\beta D_{\\mathrm{KL}}(\\pi \\parallel \\pi_{\\mathrm{ref}}) = -\\beta \\min_\\pi D_{\\mathrm{KL}}(\\pi \\parallel \\pi^*) + \\beta \\ln Z(x)$, where $\\pi^*(y \\mid x) = \\frac{1}{Z(x)} \\pi_{\\mathrm{ref}}(y \\mid x) \\exp(r(x,y)/\\beta)$ and $Z(x) = \\sum_y \\pi_{\\mathrm{ref}}(y \\mid x) \\exp(r(x,y)/\\beta)$. By Gibbs' inequality ($D_{\\mathrm{KL}} \\ge 0$), $\\pi = \\pi^*$ is the unique global maximizer.",
      formula: "\\pi^*(y \\mid x) = \\frac{1}{Z(x)} \\pi_{\\mathrm{ref}}(y \\mid x) \\exp\\!\\left(\\frac{r(x,y)}{\\beta}\\right), \\quad Z(x) = \\sum_y \\pi_{\\mathrm{ref}}(y \\mid x) e^{r(x,y)/\\beta}",
      citations: ["ouyang2022instructgpt", "rafailov2023dpo"]
    },
    {
      id: "dd-intro-4",
      slideId: "intro-4",
      title: "Equivalence Classes of Rewards and Exact DPO Cancellation",
      category: "theory",
      markdown: "Rafailov et al. (2023) proved that two reward functions differing only by a prompt-dependent function $f(x)$ belong to the same equivalence class: they induce the exact same Bradley-Terry preference probabilities AND the exact same optimal Boltzmann policy $\\pi^*$. Rearranging the Boltzmann solution gives $r(x,y) = \\beta \\ln \\frac{\\pi^*(y|x)}{\\pi_{\\mathrm{ref}}(y|x)} + \\beta \\ln Z(x)$. Because $\\beta \\ln Z(x)$ is purely a function of $x$, plugging $r(x,y_w) - r(x,y_l)$ into Bradley-Terry cancels $Z(x)$ identically and yields the supervised DPO loss.",
      formula: "r(x, y_w) - r(x, y_l) = \\beta \\ln \\frac{\\pi^*(y_w \\mid x)}{\\pi_{\\mathrm{ref}}(y_w \\mid x)} - \\beta \\ln \\frac{\\pi^*(y_l \\mid x)}{\\pi_{\\mathrm{ref}}(y_l \\mid x)}",
      citations: ["rafailov2023dpo"]
    },
    {
      id: "dd-intro-5",
      slideId: "intro-5",
      title: "Reverse-KL Mode Seeking in RLHF vs Forward-KL Supervised Fine-Tuning",
      category: "theory",
      markdown: "Notice that RLHF penalizes **reverse KL** $D_{\\mathrm{KL}}(\\pi \\parallel \\pi_{\\mathrm{ref}})$, which averages log-ratios under the active policy $\\pi$ rather than $\\pi_{\\mathrm{ref}}$. As shown in [Lab M.1](#lab=bayes-decision-kl-divergence), reverse KL is mode-seeking: it strongly forbids placing probability where $\\pi_{\\mathrm{ref}}$ is near zero (preserving grammar), yet it permits $\\pi$ to collapse onto a single high-reward mode and ignore other valid styles when $\\beta$ becomes small, explaining the sharp diversity drop seen during aggressive alignment.",
      formula: "D_{\\mathrm{KL}}(\\pi \\parallel \\pi_{\\mathrm{ref}}) = \\sum_y \\pi(y \\mid x) \\ln \\frac{\\pi(y \\mid x)}{\\pi_{\\mathrm{ref}}(y \\mid x)}",
      citations: ["bishop2006prml", "ouyang2022instructgpt"]
    },
    {
      id: "dd-bridge-1",
      slideId: "bridge-1",
      title: "Thermodynamic Analogy: Free Energy and Inverse Temperature Beta",
      category: "theory",
      markdown: "In statistical mechanics, minimizing Helmholtz free energy $F(\\pi) = -\\mathbb{E}_\\pi[r] + \\beta D_{\\mathrm{KL}}(\\pi \\parallel \\pi_{\\mathrm{ref}})$ balances expected energy (negative reward) against relative entropy scaled by temperature $\\beta$. At high temperature ($\\beta \\to \\infty$), entropy dominates and $\\pi^* \\to \\pi_{\\mathrm{ref}}$; at zero temperature ($\\beta \\to 0^+$), the distribution freezes onto the greedy argmax $\\arg\\max_y r(x,y)$, driving KL divergence to $-\\ln \\pi_{\\mathrm{ref}}(y_{\\max} \\mid x)$.",
      formula: "\\lim_{\\beta \\to \\infty} \\pi^* = \\pi_{\\mathrm{ref}}, \\qquad \\lim_{\\beta \\to 0^+} \\pi^* = \\delta\\!\\left(y - \\arg\\max_{y'} r(x, y')\\right)",
      citations: ["bishop2006prml", "sutton2018rl"]
    },
    {
      id: "dd-step-1",
      slideId: "step-1",
      title: "Token-Level KL Estimation in Online PPO-RLHF",
      category: "systems",
      markdown: "In online RLHF with PPO, we never sum $D_{\\mathrm{KL}}$ over the intractable space of full sequences. Instead, at each sampled rollout $y = (y_1, \\dots, y_T)$, the trainer injects a per-token shaping penalty $-\\beta (\\ln \\pi_\\theta(y_t \\mid y_{<t}) - \\ln \\pi_{\\mathrm{ref}}(y_t \\mid y_{<t}))$ directly into the step reward and applies PPO clipping plus Generalized Advantage Estimation (GAE) from [Lab R.2](#lab=mdp-bellman-td-gae-actor-critic) to keep every update inside a stable trust region.",
      formula: "\\tilde{r}_t = r_{\\text{end}} \\cdot \\mathbb{1}\\{t = T\\} - \\beta \\ln \\frac{\\pi_\\theta(y_t \\mid x, y_{<t})}{\\pi_{\\mathrm{ref}}(y_t \\mid x, y_{<t})}",
      citations: ["ouyang2022instructgpt", "schulman2017ppo", "schulman2016gae"]
    },
    {
      id: "dd-bridge-2",
      slideId: "bridge-2",
      title: "Length Bias, Sycophancy, and Verifiable Reward Alternatives",
      category: "architecture",
      markdown: "Human raters frequently exhibit subtle systematic biases, favoring longer, bulleted, or overly agreeable replies even when factual accuracy is identical. A learned reward model internalizes those spurious correlations, so aggressive optimization amplifies verbosity (`Fluff`) and sycophancy. Modern pipelines mitigate this by length-normalizing rewards, ensembling multiple reward models, or replacing learned proxies with deterministic programmatic verifiers (RLVR, explored in [Lab L.8](#lab=reasoning-rlvr-test-time-compute-adaptive-depth)).",
      formula: "r_{\\text{norm}}(x, y) = r_\\phi(x, y) - \\lambda_{\\text{len}} |y|",
      citations: ["ouyang2022instructgpt", "shao2024"]
    },
    {
      id: "dd-step-2",
      slideId: "step-2",
      title: "Choosing Optimal Beta on the KL-Utility Frontier",
      category: "systems",
      markdown: "On the concave Goodhart curve $U(\\text{KL})$, the optimal regularization strength $\\beta^*$ occurs where marginal true reward gain equals marginal proxy-hacking loss: $d\\mathbb{E}[r_{\\text{proxy}}] / d\\text{KL} = d(\\text{HackPenalty}) / d\\text{KL}$. In production LLM alignment, teams rarely guess $\\beta^*$ analytically; instead they monitor live KL divergence per token against a target budget (commonly `0.02` to `0.15` nats per token) and apply adaptive KL controllers or early stopping before human evaluation scores turn downward.",
      formula: "\\frac{d\\,\\mathbb{E}_{\\pi^*(\\beta)}[r_{\\text{proxy}}]}{d\\,D_{\\mathrm{KL}}} = \\frac{d\\,\\text{Penalty}(D_{\\mathrm{KL}})}{d\\,D_{\\mathrm{KL}}}",
      citations: ["ouyang2022instructgpt", "schulman2017ppo"]
    },
    {
      id: "dd-bridge-3",
      slideId: "bridge-3",
      title: "Memory Footprint and Offline Distribution Shift: RLHF vs DPO",
      category: "systems",
      markdown: "Standard PPO-RLHF keeps four full-scale models active across distributed GPU memory: trainable actor, trainable value critic, frozen reference model, and frozen reward model, plus rollout generation buffers. DPO eliminates the reward model and value critic entirely, cutting cluster memory roughly in half and removing online generation stalls. However, because vanilla DPO trains offline on a static preference dataset, the policy can drift off-distribution unless refreshed periodically via online or iterative DPO.",
      formula: "\\text{Mem}_{\\text{DPO}} \\approx \\text{Mem}(\\pi_\\theta) + \\text{Mem}(\\pi_{\\mathrm{ref}}) \\approx \\frac{1}{2} \\text{Mem}_{\\text{PPO-RLHF}}",
      citations: ["rafailov2023dpo", "ouyang2022instructgpt"]
    },
    {
      id: "dd-step-3",
      slideId: "step-3",
      title: "Exact Gradient Derivation of the DPO Loss",
      category: "theory",
      markdown: "Differentiating $\\mathcal{L}_{\\text{DPO}}(\\theta) = -\\ln \\sigma(\\beta \\Delta_\\theta)$ with $\\Delta_\\theta = \\ln \\frac{\\pi_\\theta(y_w|x)}{\\pi_{\\mathrm{ref}}(y_w|x)} - \\ln \\frac{\\pi_\\theta(y_l|x)}{\\pi_{\\mathrm{ref}}(y_l|x)}$ yields $\\nabla_\\theta \\mathcal{L}_{\\text{DPO}} = -\\beta\\,(1 - \\sigma(\\beta \\Delta_\\theta)) \\left[ \\nabla_\\theta \\ln \\pi_\\theta(y_w \\mid x) - \\nabla_\\theta \\ln \\pi_\\theta(y_l \\mid x) \\right]$. The scalar weight $\\beta(1 - \\sigma(\\beta \\Delta_\\theta))$ automatically amplifies updates whenever the implicit reward model misranks the pair ($\\Delta_\\theta < 0$) and damps updates once the pair is well separated, preventing the degenerate likelihood collapse of naive unweighted contrastive updates.",
      formula: "\\nabla_\\theta \\mathcal{L}_{\\text{DPO}} = -\\beta\\,\\sigma(-\\beta \\Delta_\\theta)\\!\\left[\\nabla_\\theta \\ln \\pi_\\theta(y_w \\mid x) - \\nabla_\\theta \\ln \\pi_\\theta(y_l \\mid x)\\right]",
      citations: ["rafailov2023dpo"]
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

      const maxP = 1.0;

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
        const py = baselineY - clamp(pt.gradWeight / 2.0, 0, 1) * chartH;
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
        const px = innerX + clamp(pt.klDiv / 2.5, 0, 1.0) * innerW;
        const py = baselineY - clamp((pt.trueReward + 0.5) / 2.0, 0.05, 0.95) * chartH;
        if (idx === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      });
      ctx.stroke();

      const currPx = innerX + clamp(res.klDiv / 2.5, 0, 1.0) * innerW;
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
      ctx.fillText("KL=2.5", innerX + innerW, baselineY + 11);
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
