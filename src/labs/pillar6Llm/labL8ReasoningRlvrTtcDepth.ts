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
  computeReasoningTestTimeAndAdaptiveDepth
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

export interface LabL8Sim {
  view: "ttc" | "depth";
  basePassProb: number;
  sampleBudgetK: number;
  verifierAccuracy: number;
  prmBranchFactor: number;
  loopContractionFactor: number;
  haltThreshold: number;
  lastParamsKey: string;
}

const DEFAULT_PARAMS: LabParams = {
  view: "ttc",
  basePassProb: 0.25,
  sampleBudgetK: 16,
  verifierAccuracy: 0.78,
  prmBranchFactor: 4,
  loopContractionFactor: 0.68,
  haltThreshold: 0.05
};

function buildParamsKey(p: Omit<LabL8Sim, "lastParamsKey">): string {
  return `${p.view}|${p.basePassProb.toFixed(3)}|${p.sampleBudgetK}|${p.verifierAccuracy.toFixed(3)}|${p.prmBranchFactor}|${p.loopContractionFactor.toFixed(3)}|${p.haltThreshold.toFixed(3)}`;
}

function toSimParams(params: LabParams): LabL8Sim {
  const viewRaw = String(params.view ?? "ttc");
  const view: "ttc" | "depth" = viewRaw === "depth" ? "depth" : "ttc";
  const basePassProb = clamp(Number(params.basePassProb ?? 0.25), 0.02, 0.95);
  const sampleBudgetK = clamp(Math.round(Number(params.sampleBudgetK ?? 16)), 1, 64);
  const verifierAccuracy = clamp(Number(params.verifierAccuracy ?? 0.78), 0.50, 0.99);
  const prmBranchFactor = clamp(Math.round(Number(params.prmBranchFactor ?? 4)), 2, 8);
  const loopContractionFactor = clamp(Number(params.loopContractionFactor ?? 0.68), 0.20, 0.98);
  const haltThreshold = clamp(Number(params.haltThreshold ?? 0.05), 0.005, 0.30);

  const core = {
    view,
    basePassProb,
    sampleBudgetK,
    verifierAccuracy,
    prmBranchFactor,
    loopContractionFactor,
    haltThreshold
  };

  return {
    ...core,
    lastParamsKey: buildParamsKey(core)
  };
}

function syncSimWithParams(sim: LabL8Sim, params: LabParams): void {
  const next = toSimParams(params);
  if (sim.lastParamsKey !== next.lastParamsKey) {
    Object.assign(sim, next);
  }
}

const LabL8Inspector: React.FC<LabInspectorProps<LabL8Sim>> = ({ params, setParam }) => {
  const p = toSimParams(params);
  return React.createElement(
    "div",
    { style: { display: "flex", flexDirection: "column", gap: "10px", fontSize: "12px" } },
    React.createElement(
      "div",
      { style: { display: "flex", gap: "6px" } },
      [
        { key: "ttc", label: "TTC & RLVR" },
        { key: "depth", label: "Adaptive Depth" }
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
      React.createElement("label", { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } }, `Base Pass Prob p: ${p.basePassProb.toFixed(2)}`),
      React.createElement("input", {
        type: "range",
        min: 0.02,
        max: 0.95,
        step: 0.01,
        value: p.basePassProb,
        onChange: (e: React.ChangeEvent<HTMLInputElement>) => setParam("basePassProb", parseFloat(e.target.value)),
        style: { width: "100%" }
      })
    ),
    p.view === "ttc"
      ? React.createElement(
          "div",
          { style: { display: "flex", flexDirection: "column", gap: "10px" } },
          React.createElement(
            "div",
            null,
            React.createElement("label", { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } }, `Sample Budget K: ${p.sampleBudgetK}`),
            React.createElement("input", {
              type: "range",
              min: 1,
              max: 64,
              step: 1,
              value: p.sampleBudgetK,
              onChange: (e: React.ChangeEvent<HTMLInputElement>) => setParam("sampleBudgetK", parseInt(e.target.value, 10)),
              style: { width: "100%" }
            })
          ),
          React.createElement(
            "div",
            null,
            React.createElement("label", { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } }, `Verifier Accuracy v: ${p.verifierAccuracy.toFixed(2)}`),
            React.createElement("input", {
              type: "range",
              min: 0.50,
              max: 0.99,
              step: 0.01,
              value: p.verifierAccuracy,
              onChange: (e: React.ChangeEvent<HTMLInputElement>) => setParam("verifierAccuracy", parseFloat(e.target.value)),
              style: { width: "100%" }
            })
          ),
          React.createElement(
            "div",
            null,
            React.createElement("label", { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } }, `PRM Branch Factor: ${p.prmBranchFactor}`),
            React.createElement("input", {
              type: "range",
              min: 2,
              max: 8,
              step: 1,
              value: p.prmBranchFactor,
              onChange: (e: React.ChangeEvent<HTMLInputElement>) => setParam("prmBranchFactor", parseInt(e.target.value, 10)),
              style: { width: "100%" }
            })
          )
        )
      : React.createElement(
          "div",
          { style: { display: "flex", flexDirection: "column", gap: "10px" } },
          React.createElement(
            "div",
            null,
            React.createElement("label", { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } }, `Loop Contraction Factor: ${p.loopContractionFactor.toFixed(2)}`),
            React.createElement("input", {
              type: "range",
              min: 0.20,
              max: 0.98,
              step: 0.02,
              value: p.loopContractionFactor,
              onChange: (e: React.ChangeEvent<HTMLInputElement>) => setParam("loopContractionFactor", parseFloat(e.target.value)),
              style: { width: "100%" }
            })
          ),
          React.createElement(
            "div",
            null,
            React.createElement("label", { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } }, `Halt Threshold epsilon: ${p.haltThreshold.toFixed(3)}`),
            React.createElement("input", {
              type: "range",
              min: 0.005,
              max: 0.30,
              step: 0.005,
              value: p.haltThreshold,
              onChange: (e: React.ChangeEvent<HTMLInputElement>) => setParam("haltThreshold", parseFloat(e.target.value)),
              style: { width: "100%" }
            })
          )
        )
  );
};

export const labL8ReasoningRlvrTtcDepth: LabDefinition<LabL8Sim> = {
  slug: "reasoning-rlvr-test-time-compute-adaptive-depth",
  code: "L.8",
  pillarId: "pillar6_llm",
  title: "Reasoning, RLVR, Test-Time Compute & Adaptive Latent Depth",
  shortTitle: "Reasoning & Test-Time",
  subtitle: "Explore Pass@K test-time scaling, Outcome vs Process reward models, GRPO verifiable reinforcement learning, and contractive looped-depth fixed points.",
  tags: ["LLMs & FMs", "ML Architecture", "2026 Frontier"],
  previewKind: "rlvr-tree",
  controlsSummary: "Toggle between TTC/RLVR and adaptive depth views, adjust base pass probability, sample budget K, verifier accuracy, PRM branch factor, loop contraction, and halt thresholds.",
  landmarkPapers: ["deepseekr1_2025", "snell2024ttc"],

  defaultParams: DEFAULT_PARAMS,

  initSim: (params: LabParams): LabL8Sim => toSimParams(params),
  resetSim: (sim: LabL8Sim, params: LabParams) => {
    Object.assign(sim, toSimParams(params));
  },

  presets: [
    {
      id: "hard-problem-prm",
      label: "Hard Problem PRM Win",
      description: "Low base pass probability on a difficult math problem where step-level PRM search outperforms outcome Best-of-N.",
      params: { view: "ttc", basePassProb: 0.12, sampleBudgetK: 32, verifierAccuracy: 0.88, prmBranchFactor: 4, loopContractionFactor: 0.68, haltThreshold: 0.05 }
    },
    {
      id: "high-pass-budget",
      label: "High Pass@K Budget",
      description: "Ample generation budget K=32 scaling pass probability past 95% on moderately challenging reasoning tasks.",
      params: { view: "ttc", basePassProb: 0.45, sampleBudgetK: 32, verifierAccuracy: 0.78, prmBranchFactor: 4, loopContractionFactor: 0.68, haltThreshold: 0.05 }
    },
    {
      id: "fast-contraction-halt",
      label: "Fast Contraction Halt",
      description: "Strong latent contraction factor gamma=0.45 achieving fixed-point convergence within just 4 recurrent steps.",
      params: { view: "depth", basePassProb: 0.25, sampleBudgetK: 16, verifierAccuracy: 0.78, prmBranchFactor: 4, loopContractionFactor: 0.45, haltThreshold: 0.08 }
    },
    {
      id: "slow-contraction-deep",
      label: "Slow Contraction Deep Loop",
      description: "Gentle contraction factor gamma=0.88 requiring extended latent loop iterations before satisfying epsilon halt.",
      params: { view: "depth", basePassProb: 0.25, sampleBudgetK: 16, verifierAccuracy: 0.78, prmBranchFactor: 4, loopContractionFactor: 0.88, haltThreshold: 0.02 }
    }
  ],

  controls: [
    {
      kind: "segment",
      key: "view",
      label: "View Mode",
      options: [
        { label: "TTC & RLVR", value: "ttc" },
        { label: "Adaptive Depth", value: "depth" }
      ]
    },
    {
      kind: "slider",
      key: "basePassProb",
      label: "Base Pass Prob p",
      min: 0.02,
      max: 0.95,
      step: 0.01
    },
    {
      kind: "slider",
      key: "sampleBudgetK",
      label: "Sample Budget K",
      min: 1,
      max: 64,
      step: 1,
      visibleWhen: (p: LabParams) => String(p.view ?? "ttc") === "ttc"
    },
    {
      kind: "slider",
      key: "verifierAccuracy",
      label: "Verifier Accuracy v",
      min: 0.50,
      max: 0.99,
      step: 0.01,
      visibleWhen: (p: LabParams) => String(p.view ?? "ttc") === "ttc"
    },
    {
      kind: "slider",
      key: "prmBranchFactor",
      label: "PRM Branch Factor W",
      min: 2,
      max: 8,
      step: 1,
      visibleWhen: (p: LabParams) => String(p.view ?? "ttc") === "ttc"
    },
    {
      kind: "slider",
      key: "loopContractionFactor",
      label: "Loop Contraction gamma",
      min: 0.20,
      max: 0.98,
      step: 0.02,
      visibleWhen: (p: LabParams) => String(p.view ?? "ttc") === "depth"
    },
    {
      kind: "slider",
      key: "haltThreshold",
      label: "Halt Threshold epsilon",
      min: 0.005,
      max: 0.30,
      step: 0.005,
      visibleWhen: (p: LabParams) => String(p.view ?? "ttc") === "depth"
    }
  ],

  introPages: [
    {
      id: "intro-1",
      kicker: "Test-Time Scaling",
      title: "Unlocking Latent Capability via Pass@K Scaling",
      body: "When a person answers `2 + 2`, they respond instantly, yet when solving a tricky competition proof they grab scratch paper and test several approaches. Standard transformers do the opposite: they spend the exact same forward compute per token on easy facts and hard proofs. **Test-time scaling** fixes this by generating a **sample budget** $K$ of independent **rollouts** (complete step-by-step reasoning attempts) at inference time. If a single attempt solves the problem with **base pass probability** $p$, then all $K$ independent tries miss simultaneously with probability $(1 - p)^K$.\n\nWhenever a reliable verifier can recognize a valid solution, the probability that at least one attempt succeeds is **Pass@K** $= 1 - (1 - p)^K$. Even a modest `25.0%` single-try model (`p = 0.25`) leaps to `99.0%` reliability at `K = 16` without changing a single neural weight! On the left (or top) panel right now, the blue Pass@K curve spans a logarithmic $\\log_2 K$ budget axis (`1` to `64`) with an orange dot at `K = 16` and a `p` drag handle below, while the right (or bottom) panel previews search strategies and verifiable training signals. Next, we ask how to pick the winning trace when grading is imperfect.",
      callout: "Spending extra test-time compute scales verifiable solve rates exponentially without modifying model weights.",
      presetPatch: { view: "ttc", basePassProb: 0.25, sampleBudgetK: 16 }
    },
    {
      id: "intro-2",
      kicker: "ORM vs PRM",
      title: "Outcome Reward Models vs Step-Level Search",
      body: "Slide 1 assumed we have an oracle that effortlessly spots the right answer among $K$ finished rollouts. In practice, grading is noisy and when you grade matters enormously. An **Outcome Reward Model** (ORM) waits until every rollout finishes, then runs **Best-of-N** selection by scoring only the final answer. If a derivation makes an arithmetic mistake on step one, the ORM wastes the rest of that rollout's compute completing a doomed chain.\n\nA **Process Reward Model** (PRM) instead grades every intermediate reasoning step with **verifier accuracy** $v$. During a 4-step beam search of width **branch factor** $W = 4$, the PRM prunes broken prefixes early and reallocates compute toward valid partial proofs. Look at the upper-right (or bottom) bar chart across compute budgets `2` through `64` on this tough task (`p = 0.12`): purple PRM bars pull dramatically ahead of orange ORM bars, lifting `N = 64` success from `31.9%` to `92.7%`. The honest engineering tradeoff is data cost, because step-by-step labels are far harder to collect than final answers. Next, we turn verifiable grading into direct weight training.",
      callout: "Step-level process verification prunes flawed derivations early instead of wasting search budget on doomed chains.",
      presetPatch: { view: "ttc", basePassProb: 0.12, sampleBudgetK: 32, prmBranchFactor: 4 }
    },
    {
      id: "intro-3",
      kicker: "RLVR & GRPO",
      title: "Group Relative Policy Optimization Without Critics",
      body: "Slides 1 and 2 searched over a frozen language model at inference time, yet we also want to bake stronger reasoning straight into the model's weights. **Reinforcement Learning with Verifiable Rewards** (RLVR) trains policies using deterministic graders such as code unit tests or symbolic math checkers that return crisp binary rewards $R_i \\in \\{0, 1\\}$. Because a compiler or proof checker cannot be fooled by verbose filler, RLVR sidesteps the proxy reward hacking we saw in [Lab L.7](#lab=rlhf-ppo-boltzmann-dpo-alignment).\n\nStandard PPO requires training a separate full-size neural **value critic** just to estimate a baseline reward for each prompt, nearly doubling GPU memory. DeepSeek-R1's **Group Relative Policy Optimization** (GRPO) drops that critic entirely: it samples a group of $G = 8$ rollouts for the same prompt and computes each rollout's **standardized advantage** $A_i = (R_i - \\mu_R) / (\\sigma_R + \\epsilon)$ from the group mean $\\mu_R$ and spread $\\sigma_R$. In the lower-right panel, green positive bars reinforce passing rollouts while orange negative bars suppress failed ones. Next, we explore thinking longer without emitting extra text tokens.",
      callout: "GRPO replaces PPO's separate neural critic with group-relative reward normalization across verifiable rollouts.",
      presetPatch: { view: "ttc", basePassProb: 0.35, sampleBudgetK: 16 }
    },
    {
      id: "intro-4",
      kicker: "Recurrent Latent Depth",
      title: "Contractive Looped-Depth Fixed Points",
      body: "Slides 1 through 3 scaled reasoning by emitting more visible text tokens in parallel or long chains. An emerging frontier alternative lets a model think silently inside its continuous hidden vectors via **recurrent latent depth**: instead of passing through a fixed stack of distinct layers, the hidden state $h_t$ loops repeatedly through one shared transformer block, $h_{t+1} = \\gamma R_{\\theta} h_t + (1 - \\gamma) b^*$. Here $R_{\\theta}$ rotates the latent thought vector, $b^*$ anchors the input prompt, and $\\gamma \\in (0, 1)$ is the **contraction factor**.\n\nWhy must $\\gamma$ stay strictly below `1`? If $\\gamma \\ge 1$, looping amplifies tiny perturbations until hidden activations explode or orbit forever, a pure dynamical instability. When $0 < \\gamma < 1$, the update forms a **contraction mapping**, and **Banach's fixed-point theorem** guarantees every trajectory pulls smoothly inward to a unique stable attractor $h^*$. Look at the `Adaptive Depth` left (or top) phase plane right now: orange iterates spiral along the blue curve straight into the equilibrium fixed point. Next, we see how the model knows when to stop looping.",
      callout: "Keeping loop contraction strictly below 1 guarantees hidden-state trajectories converge uniquely to a stable fixed point.",
      presetPatch: { view: "depth", loopContractionFactor: 0.68, haltThreshold: 0.05 }
    },
    {
      id: "intro-5",
      kicker: "Adaptive Halting",
      title: "Dynamic Compute Allocation via Residual Thresholds",
      body: "Slide 4 showed hidden states spiraling smoothly toward a unique equilibrium $h^*$, yet during inference a model does not know $h^*$ beforehand to measure its true remaining error. How does an adaptive-depth network decide when to stop thinking on an easy query versus keep iterating on a hard one? It watches the observable **step residual** $\\|h_{t+1} - h_t\\|_2$, the Euclidean distance the thought vector moved on iteration $t + 1$.\n\nBecause each contraction shrinks errors geometrically, a tiny step residual bounds the remaining distance to the final answer $h^*$. Look at the purple decay curve on the right (or bottom) panel against the dashed orange **halt threshold** $\\epsilon$: computation terminates automatically the first step the residual crosses below $\\epsilon$. Under $\\epsilon = 0.05$, fast-contracting easy queries halt early at step `5` (`gamma = 0.45`) or step `9` (`gamma = 0.68`), whereas slow-contracting hard queries (`gamma = 0.85`, shown now) keep refining all the way to the `16`-step cap. This ties test-time scaling directly to pretraining laws in [Lab L.2](#lab=chinchilla-scaling-laws-mup-emergence) and alignment in [Lab L.7](#lab=rlhf-ppo-boltzmann-dpo-alignment). Next, take the controls to test every scaling lever yourself.",
      callout: "Adaptive residual halting exits early on easy queries while spending deeper recurrent loops on hard ones.",
      presetPatch: { view: "depth", loopContractionFactor: 0.85, haltThreshold: 0.02 }
    }
  ],

  steps: [
    {
      id: "step-1",
      title: "Pass@K Exponential Scaling Curve",
      body: "Right now in the `TTC & RLVR` view, the left (or top) panel plots **Pass@K** $= 1 - (1 - p)^K$ in blue across a $\\log_2 K$ budget axis from `1` to `64`. At the default **base pass probability** `p = 0.25` and budget `K = 8`, the orange marker sits at `90.0%` cumulative solve probability: one in ten problems still slips through.\n\nWhy does parallel sampling work so dramatically on verifiable coding and math tasks? Every independent rollout is another ticket at a valid derivation, so joint failure shrinks geometrically as $(1 - p)^K$. Use the generation budget control (and optionally test dragging the bottom `p` handle) to scale the number of rollouts until cumulative **Pass@K** reaches near-certainty above `99.9%` at `p = 0.25`.",
      tryPrompt: "Expand the test-time rollout budget in TTC & RLVR view until cumulative Pass@K reaches near-certainty (above 99.9%) at the default base solve rate.",
      presetPatch: { view: "ttc", basePassProb: 0.25, sampleBudgetK: 8 },
      visibleControls: ["basePassProb", "sampleBudgetK"],
      visibleLayers: ["passAtK"],
      focusHandles: ["sim-handle"],
      whyExplanation: "You just demonstrated exponential test-time reliability scaling under verifiable grading. Failing across all K independent rollouts requires every attempt to miss simultaneously, which decays geometrically as (1 - p)^K. At p = 0.25, raising the budget to 32 or more independent traces shrinks joint failure below 0.0001, lifting Pass@K above 99.99% without touching a single parameter weight.",
      takeaway: "Independent verifiable rollouts drive joint failure down exponentially as (1 - p)^K without changing model weights.",
      goal: {
        prompt: "Scale test-time sampling in TTC & RLVR view until cumulative Pass@K reaches near-certainty (above 99.9%) at the starting solve rate.",
        hint: "Increase Sample Budget K so the orange marker climbs onto the upper-right plateau of the blue Pass@K curve.",
        check: (sim: LabL8Sim) => sim.view === "ttc" && sim.sampleBudgetK >= 32,
        progressText: (sim: LabL8Sim) => {
          const res = computeReasoningTestTimeAndAdaptiveDepth({
            basePassProb: sim.basePassProb,
            sampleBudgetK: sim.sampleBudgetK,
            verifierAccuracy: sim.verifierAccuracy,
            prmBranchFactor: sim.prmBranchFactor,
            loopContractionFactor: sim.loopContractionFactor,
            haltThreshold: sim.haltThreshold
          });
          return `Pass@K = ${(res.currentPassAtK * 100).toFixed(2)}% | Budget K = ${sim.sampleBudgetK}`;
        }
      },
      formalization: {
        label: "Pass@K Success Probability",
        formula: "\\text{Pass@K} = 1 - (1 - p)^K",
        citations: ["deepseekr1_2025", "snell2024ttc"]
      },
      microCheck: {
        question: "A coding model solves a hard benchmark task on `10%` of single attempts (`p = 0.10`), and every generated program is checked by an exact unit-test suite. What happens to Pass@K as you scale independent rollouts $K$ from `1` to `32`?",
        options: [
          "Success probability decays exponentially toward zero because longer batches accumulate errors.",
          "Success probability stays stuck at `10%` because model weights were not updated.",
          "Joint failure drops geometrically as `0.9^K`, lifting Pass@K from `10%` to roughly `96.6%`.",
          "Success probability increases linearly as `0.10 * K`, reaching `320%` at `K = 32`."
        ],
        correctIndex: 2,
        hint: "Compute the probability that all $K$ independent tries fail, then subtract it from `1`.",
        explanation: "Because attempts are independent and checked deterministically, all 32 fail only with probability $0.9^{32} \\approx 0.034$, so Pass@32 jumps to $1 - 0.9^{32} \\approx 96.6\\%$."
      }
    },
    {
      id: "step-2",
      title: "ORM Best-of-N vs PRM Tree Search",
      body: "In Step 1 we relied on an exact verifier at the end of each trace. Now inspect the upper-right (or bottom) panel comparing compute-matched success rates between **Outcome Reward Models** (orange Best-of-N bars) and **Process Reward Models** (purple 4-step beam search bars) on a tough proof (`p = 0.15`). Because an ORM only scores completed answers, a single step-one slip ruins an entire budget slot.\n\nRight now with moderate verifier reliability (`0.78`), PRM already leads ORM (`95.0%` vs `37.8%` at `N = 64`), yet false positives can still slip past intermediate pruning. Improve step-level verifier reliability so four-step PRM beam search surpasses `97%` success at budget `64` and widens its advantage over final-answer ORM selection.",
      tryPrompt: "Sharpen verifier reliability so four-step PRM beam search surpasses 97% success at budget 64 and widens its lead over ORM Best-of-N.",
      presetPatch: { view: "ttc", basePassProb: 0.15, sampleBudgetK: 32, verifierAccuracy: 0.78, prmBranchFactor: 4 },
      bridgePages: [
        {
          id: "bridge-2",
          kicker: "Reward Granularity",
          title: "Why Step-Level Verification Wins",
          body: "In Step 1 we treated every reasoning chain as an all-or-nothing draw graded only after the final token. On multi-step proofs, an **Outcome Reward Model** wastes most of its compute finishing trajectories that went wrong on step one, and an imperfect final judge can still pick a smooth-sounding blunder over a rare valid proof.\n\nA **Process Reward Model** scores every intermediate step as beam search expands across **PRM Branch Factor W**, cutting broken prefixes early so surviving slots focus on valid partial chains. Notice the honest systems tradeoff: PRMs multiply search efficiency dramatically on hard tasks, yet collecting reliable step-level training annotations is far more expensive than grading only final answers. Next, test how verifier reliability shapes the PRM versus ORM gap.",
          callout: "Step-level PRM pruning concentrates beam slots on valid prefixes instead of spending budget on doomed trajectories."
        }
      ],
      visibleControls: ["verifierAccuracy", "prmBranchFactor", "basePassProb"],
      visibleLayers: ["prmOrm"],
      focusHandles: ["sim-handle"],
      whyExplanation: "You just saw how step-level verification compounds across search depth. Sharpening verifier accuracy reduces false positives at each of the four beam-expansion stages, ensuring valid partial derivations survive inside the top-W beam slots. At budget N = 64, lifting grading reliability pushes PRM success past 97.2% while final-answer ORM selection still lags below 50%.",
      takeaway: "Reliable step-level verification multiplies sample efficiency by pruning broken reasoning prefixes before compute is wasted.",
      goal: {
        prompt: "Sharpen verifier reliability in TTC & RLVR view so PRM tree search exceeds 97% success at budget 64.",
        hint: "Raise the Verifier Accuracy v slider so intermediate beam pruning reliably keeps valid partial chains over noisy distractors.",
        check: (sim: LabL8Sim) => sim.view === "ttc" && sim.verifierAccuracy >= 0.85,
        progressText: (sim: LabL8Sim) => {
          const res = computeReasoningTestTimeAndAdaptiveDepth({
            basePassProb: sim.basePassProb,
            sampleBudgetK: sim.sampleBudgetK,
            verifierAccuracy: sim.verifierAccuracy,
            prmBranchFactor: sim.prmBranchFactor,
            loopContractionFactor: sim.loopContractionFactor,
            haltThreshold: sim.haltThreshold
          });
          const prm64 = res.prmTreeSearch[res.prmTreeSearch.length - 1] * 100;
          const orm64 = res.ormBestOfN[res.ormBestOfN.length - 1] * 100;
          return `PRM@64 = ${prm64.toFixed(1)}% | ORM@64 = ${orm64.toFixed(1)}%`;
        }
      },
      formalization: {
        label: "PRM Tree Search Success",
        formula: "P(\\text{Success}) = 1 - P(\\text{all paths fail in beam } W)",
        citations: ["deepseekr1_2025", "snell2024ttc"]
      },
      microCheck: {
        question: "On a hard 4-step math proof (`p = 0.12`), compute-matched PRM beam search achieves `92.7%` accuracy while ORM Best-of-N reaches only `31.9%`. What causes this gap?",
        options: [
          "PRMs eliminate the need for any verifier network at inference time.",
          "PRMs score intermediate steps and prune flawed prefixes early, whereas ORMs spend full rollout compute on doomed chains before grading only the final answer.",
          "PRMs solve the entire proof in a single deterministic forward pass without branching.",
          "ORMs cannot evaluate numerical math answers and only work on creative essays."
        ],
        correctIndex: 1,
        hint: "Ask when each verifier catches an error made on step 1 of a 4-step derivation.",
        explanation: "Because each step has much higher individual success probability ($p^{1/4}$) than the full chain ($p$), pruning flawed steps immediately prevents wasting budget on broken trajectories."
      }
    },
    {
      id: "step-3",
      title: "GRPO Verifiable Rewards & Advantage Bars",
      body: "Now look at the lower-right (or bottom) panel displaying eight green and orange bars for **Group Relative Policy Optimization** (GRPO). For one prompt, the model samples a group of $G = 8$ rollouts, grades each with deterministic RLVR checks (returning roughly `1` for passing traces and `0` for failing ones plus small formatting variation), and standardizes them into relative advantages $A_i = (R_i - \\mu_R) / (\\sigma_R + \\epsilon)$.\n\nRight now at a low single-try solve rate (`p = 0.20`), only a small minority of rollouts pass, creating tall sparse green spikes over a low group mean. Raise the model's underlying single-attempt solve capability (slider or bottom drag handle) to simulate a stronger policy where more rollouts in the group pass verification and lift the group mean substantially.",
      tryPrompt: "Strengthen the model's single-attempt solve rate in TTC & RLVR view to watch more passing green rollouts appear and lift the eight-rollout GRPO group mean.",
      presetPatch: { view: "ttc", basePassProb: 0.20, sampleBudgetK: 16 },
      bridgePages: [
        {
          id: "bridge-3",
          kicker: "Critic Elimination",
          title: "Group Normalization in GRPO",
          body: "Steps 1 and 2 spent extra inference compute searching over a frozen model; now we move to **training** stronger reasoning weights directly. Standard PPO requires a separate full-size neural value critic just to predict a baseline reward for each prompt, nearly doubling GPU HBM usage on frontier models.\n\n**GRPO** eliminates that critic cleanly: it samples $G$ rollouts per prompt, grades them with programmatic RLVR verifiers, and normalizes each score against the group's own mean and standard deviation: $A_i = (R_i - \\mu_R) / (\\sigma_R + \\epsilon)$ (where tiny $\\epsilon = 10^{-6}$ guards against zero variance when all rollouts tie). Note one subtle edge case: if a prompt is so hard that all $G$ rollouts fail (`0/8`) or so easy that all pass (`8/8`), advantages collapse near zero and provide no learning signal. Next, observe how group advantages shift as policy pass rate rises.",
          callout: "Group-relative standardization supplies a zero-centered RL baseline directly from sampled rollouts without a neural critic."
        }
      ],
      visibleControls: ["basePassProb", "sampleBudgetK"],
      visibleLayers: ["grpo"],
      focusHandles: ["sim-handle"],
      whyExplanation: "You just observed how GRPO converts verifiable pass rates into critic-free policy gradients. Policy optimization needs a zero-centered advantage baseline so above-average rollouts are reinforced (green bars) while below-average ones are pushed down (orange bars). Standardizing rewards within each G = 8 prompt group generates that variance-reduced learning signal directly as pass rates improve, saving the entire memory footprint of a separate value network.",
      takeaway: "GRPO uses group-normalized verifiable rewards to compute policy advantages cleanly without maintaining a separate critic network.",
      goal: {
        prompt: "Raise the policy's single-attempt solve capability in TTC & RLVR view until the eight-rollout GRPO group mean shifts clearly higher with multiple passing green bars.",
        hint: "Increase Base Pass Prob p (via the slider or dragging the bottom handle rightward) so a much larger share of the eight sampled rollouts pass verification.",
        check: (sim: LabL8Sim) => sim.view === "ttc" && sim.basePassProb >= 0.40,
        progressText: (sim: LabL8Sim) => {
          const res = computeReasoningTestTimeAndAdaptiveDepth({
            basePassProb: sim.basePassProb,
            sampleBudgetK: sim.sampleBudgetK,
            verifierAccuracy: sim.verifierAccuracy,
            prmBranchFactor: sim.prmBranchFactor,
            loopContractionFactor: sim.loopContractionFactor,
            haltThreshold: sim.haltThreshold
          });
          return `GRPO group mean = ${res.grpoMean.toFixed(2)} | Pass prob p = ${sim.basePassProb.toFixed(2)}`;
        }
      },
      formalization: {
        label: "GRPO Advantage Normalization",
        formula: "A_i = \\frac{R_i - \\text{mean}(R)}{\\text{std}(R) + \\epsilon}",
        citations: ["deepseekr1_2025", "shao2024"]
      },
      microCheck: {
        question: "Why does GRPO dramatically lower GPU memory compared to standard PPO when training large reasoning models with RLVR?",
        options: [
          "It drops the separate full-size neural value critic by computing baseline advantages from the mean and standard deviation of $G$ rollouts per prompt.",
          "It replaces deterministic unit tests with a smaller continuous neural reward model.",
          "It forces the language model to stop emitting chain-of-thought reasoning tokens.",
          "It restricts sampling to exactly one rollout per prompt during every training step."
        ],
        correctIndex: 0,
        hint: "Recall which of the four PPO networks GRPO removes by using empirical group statistics.",
        explanation: "Standard PPO trains a full-size value critic alongside the actor. GRPO estimates the baseline directly from the empirical mean and spread of $G$ verifiable rollouts for the same prompt, freeing roughly half the trainable model memory."
      }
    },
    {
      id: "step-4",
      title: "Contractive Looped-Depth Trajectory",
      body: "Now switch into the `Adaptive Depth` view to compare token-level reasoning chains against continuous recurrent thinking inside shared layers. On the left (or top) 2D phase plane, each orange dot marks one hidden-state iterate $h_t$ spiraling along the blue path toward the fixed-point attractor $h^*$ and turning green once the loop halts.\n\nRight now the contraction is relatively gentle (`gamma = 0.76`), so the spiral winds loosely and requires `12` recurrent loops before settling below the halting tolerance. Strengthen the recurrent contraction (using the slider or dragging the bottom handle leftward) so the phase spiral snaps tightly into its fixed point in `5` loops or fewer.",
      tryPrompt: "Strengthen recurrent contraction in Adaptive Depth view so the hidden-state spiral snaps onto its fixed-point attractor in 5 or fewer loops.",
      presetPatch: { view: "depth", loopContractionFactor: 0.76, haltThreshold: 0.05 },
      bridgePages: [
        {
          id: "bridge-4",
          kicker: "Recurrent Depth",
          title: "Banach Fixed-Point Contraction",
          body: "Steps 1 through 3 scaled reasoning by generating more visible tokens in text space. **Recurrent latent depth** instead thinks silently inside hidden-vector space by looping state $h_t$ repeatedly through one weight-shared transformer block: $h_{t+1} = \\gamma R_{\\theta} h_t + (1 - \\gamma) b^*$.\n\nHere $\\gamma$ is the **contraction factor** controlling how strongly each loop pulls the state toward the prompt-anchored equilibrium $h^*$. If $\\gamma \\ge 1$, repeated looping can blow up activations or trap them in limit cycles. When $0 < \\gamma < 1$, **Banach's fixed-point theorem** proves that error shrinks geometrically as $\\gamma^t$, guaranteeing unique convergence regardless of starting state. Next, control how quickly the spiral locks onto $h^*$.",
          callout: "Strictly contractive loops (0 < gamma < 1) shrink error geometrically as gamma^t toward a unique fixed point."
        }
      ],
      visibleControls: ["view", "loopContractionFactor", "haltThreshold"],
      visibleLayers: ["depthPhase"],
      focusHandles: ["sim-handle"],
      whyExplanation: "You just experienced Banach contraction rate scaling directly in phase space. Because every recurrent pass shrinks radial distance to the attractor h* by factor gamma, remaining error decays geometrically as gamma^t. Strengthening contraction cuts radial error more than twice as fast per iteration, snapping the trajectory into equilibrium in 5 steps instead of 12.",
      takeaway: "Stronger contractive damping shrinks recurrent latent error geometrically as gamma^t, reaching equilibrium in far fewer loops.",
      goal: {
        prompt: "Strengthen the recurrent contraction in Adaptive Depth view so the phase spiral settles onto its fixed point in 5 or fewer iterations.",
        hint: "Lower Loop Contraction gamma (slider or drag handle left) until the green halting dot appears at step 5 or earlier.",
        check: (sim: LabL8Sim) => sim.view === "depth" && sim.loopContractionFactor <= 0.45,
        progressText: (sim: LabL8Sim) => {
          const res = computeReasoningTestTimeAndAdaptiveDepth({
            basePassProb: sim.basePassProb,
            sampleBudgetK: sim.sampleBudgetK,
            verifierAccuracy: sim.verifierAccuracy,
            prmBranchFactor: sim.prmBranchFactor,
            loopContractionFactor: sim.loopContractionFactor,
            haltThreshold: sim.haltThreshold
          });
          return `Halt step = ${res.haltStep} | Contraction gamma = ${sim.loopContractionFactor.toFixed(2)}`;
        }
      },
      formalization: {
        label: "Contraction Mapping",
        formula: "h_{t+1} = \\gamma W h_t + (1 - \\gamma) b^*",
        citations: ["snell2024ttc"]
      },
      microCheck: {
        question: "What mathematical guarantee ensures that looping a hidden state through a weight-shared recurrent transformer block converges to one unique answer $h^*$ rather than exploding?",
        options: [
          "Banach's fixed-point theorem for contraction mappings ($0 < \\gamma < 1$), which shrinks state distances geometrically on every pass.",
          "Unbounded polynomial growth in layer normalization scale weights.",
          "Injecting random Gaussian noise into every residual connection after step 4.",
          "Replacing matrix multiplications with piecewise-constant lookup tables."
        ],
        correctIndex: 0,
        hint: "Recall what condition on the Lipschitz contraction factor $\\gamma$ forces $\\|h_{t+1} - h^*\\| \\le \\gamma \\|h_t - h^*\\|$.",
        explanation: "When the update operator has contraction factor $0 < \\gamma < 1$, Banach's fixed-point theorem guarantees a unique fixed point $h^*$ and exponential convergence at rate $\\gamma^t$."
      }
    },
    {
      id: "step-5",
      title: "Adaptive Halting via Residual Thresholds",
      body: "In Step 4 you changed how fast the internal thought vector contracts. Now look at the right (or bottom) panel in `Adaptive Depth` view, where the purple curve plots the **step residual** $\\|h_{t+1} - h_t\\|_2$ across loops `1` to `16` against the dashed orange **halt threshold** $\\epsilon$. Because the model stops the first step the purple curve drops at or below the dashed line, the current loose tolerance (`0.080`) halts early at step `8`.\n\nWhy does a practitioner tune this stopping tolerance? Tighter tolerance buys extra latent refinement precision at the honest cost of more inference loops. Tighten the halting tolerance so the solver continues refining through at least `12` recurrent loops before settling.",
      tryPrompt: "Tighten the halting tolerance in Adaptive Depth view so the latent solver continues refining through at least 12 iterations before stopping.",
      presetPatch: { view: "depth", loopContractionFactor: 0.68, haltThreshold: 0.08 },
      bridgePages: [
        {
          id: "bridge-5",
          kicker: "Dynamic Compute",
          title: "Adaptive Halting Criteria",
          body: "Step 4 showed how contraction factor $\\gamma$ controls convergence speed, yet at inference time the network cannot see the unknown target fixed point $h^*$ to check true error directly. Instead, adaptive-depth models monitor the observable **step residual** $\\|h_{t+1} - h_t\\|_2$, measuring how much the hidden state changed on the latest loop.\n\nUnder a Banach contraction with factor $\\gamma$, a small step residual rigorously bounds the unseen distance to equilibrium: $\\|h_t - h^*\\|_2 \\le \\frac{\\gamma}{1 - \\gamma} \\|h_t - h_{t-1}\\|_2$. Comparing that residual against tolerance $\\epsilon$ lets easy fast-contracting prompts exit early to save FLOPs while hard slow-contracting queries keep iterating until they stabilize. Next, tune that precision-versus-latency dial.",
          callout: "Residual thresholding converts unseen convergence error into a live stopping rule that trades latency for precision."
        }
      ],
      visibleControls: ["view", "haltThreshold", "loopContractionFactor"],
      visibleLayers: ["depthResidual"],
      focusHandles: ["sim-handle"],
      whyExplanation: "You just calibrated the precision-versus-latency tradeoff of adaptive halting. Tightening the residual threshold lowers the dashed orange stopping line, forcing the recurrent block to run through extra exponential decay steps (from step 8 out to step 12 or beyond) until successive latent states agree within a much tighter Euclidean tolerance.",
      takeaway: "Residual halting thresholds trade per-query inference latency directly against latent fixed-point convergence precision.",
      goal: {
        prompt: "Demand tighter latent-state convergence in Adaptive Depth view so the loop refines through at least 12 iterations before halting.",
        hint: "Lower Halt Threshold epsilon until the dashed orange line drops low enough on the purple residual curve to push Halt Step to 12 or higher.",
        check: (sim: LabL8Sim) => sim.view === "depth" && sim.haltThreshold <= 0.015,
        progressText: (sim: LabL8Sim) => {
          const res = computeReasoningTestTimeAndAdaptiveDepth({
            basePassProb: sim.basePassProb,
            sampleBudgetK: sim.sampleBudgetK,
            verifierAccuracy: sim.verifierAccuracy,
            prmBranchFactor: sim.prmBranchFactor,
            loopContractionFactor: sim.loopContractionFactor,
            haltThreshold: sim.haltThreshold
          });
          return `Halt step = ${res.haltStep} | Tolerance epsilon = ${sim.haltThreshold.toFixed(3)}`;
        }
      },
      formalization: {
        label: "Halting Condition",
        formula: "\\text{Halt when } \\|h_{t+1} - h_t\\| \\le \\epsilon",
        citations: ["snell2024ttc"]
      },
      microCheck: {
        question: "An adaptive-depth model cannot inspect the unknown true fixed point $h^*$ at inference time. Why can it still stop reliably once $\\|h_{t+1} - h_t\\|_2 \\le \\epsilon$?",
        options: [
          "Because reaching the maximum token limit automatically zeros all hidden vectors.",
          "Because under a contraction mapping ($\\gamma < 1$), a small step-to-step change mathematically bounds the remaining distance to $h^*$.",
          "Because step residuals equal zero whenever batch gradient variance vanishes.",
          "Because halting triggers only when an external PRM verifier exceeds 99% accuracy."
        ],
        correctIndex: 1,
        hint: "Use the triangle inequality on a geometric series of step sizes shrinking by $\\gamma$ each step.",
        explanation: "By the Banach a posteriori error bound, $\\|h_{t+1} - h^*\\|_2 \\le \\frac{\\gamma}{1 - \\gamma} \\|h_{t+1} - h_t\\|_2$, so stopping once the observable step residual drops below $\\epsilon$ guarantees closeness to $h^*$."
      }
    }
  ],

  masteryQuiz: [
    {
      id: "quiz-1",
      title: "Pass@K Independent Rollout Scaling",
      kicker: "Test-Time Compute",
      question: "A reasoning model solves a verifiable math problem with single-attempt probability $p = 0.25$. If you draw $K$ independent rollouts and check them with an exact verifier, which formula gives the probability that at least one succeeds?",
      options: [
        "Linear scaling: $p \\cdot K$, capping abruptly once $pK = 1$.",
        "Logarithmic scaling: $\\ln(1 + pK)$, which grows slowly for large $K$.",
        "Complement of joint failure: $1 - (1 - p)^K$, approaching `1.0` exponentially with $K$.",
        "Inverse square-root scaling: $1 - 1 / \\sqrt{K}$, independent of $p$."
      ],
      correctIndex: 2,
      hint: "Compute the probability that every single one of the $K$ independent rollouts fails simultaneously.",
      explanation: "Each attempt fails independently with probability $(1 - p)$, so all $K$ fail with probability $(1 - p)^K$, leaving Pass@K $= 1 - (1 - p)^K$."
    },
    {
      id: "quiz-2",
      title: "Process vs Outcome Verification",
      kicker: "Verifiers",
      question: "Why does compute-matched Process Reward Model (PRM) beam search beat Outcome Reward Model (ORM) Best-of-N by a wide margin on multi-step proofs?",
      options: [
        "PRMs grade intermediate steps and prune flawed branches early, whereas ORMs wait until full trajectories finish and waste compute on broken chains.",
        "PRMs require no trained neural network while ORMs require a 70B verifier.",
        "ORMs can only rank a single rollout ($N = 1$) at a time.",
        "PRMs operate only on single-token answers without multi-step reasoning."
      ],
      correctIndex: 0,
      hint: "Compare when each grader catches an early derivation error during a 4-step proof.",
      explanation: "Scoring partial prefixes lets PRM beam search discard wrong paths immediately and dedicate remaining compute to valid derivations, multiplying search sample efficiency."
    },
    {
      id: "quiz-3",
      title: "Critic-Free GRPO Advantages",
      kicker: "RLVR",
      question: "In DeepSeek-R1 style RLVR training, how does Group Relative Policy Optimization (GRPO) compute policy advantages without keeping a separate neural value critic in GPU memory?",
      options: [
        "By setting every rollout's advantage equal to the unnormalized sum of rewards across the batch.",
        "By sampling $G$ rollouts per prompt, grading them with deterministic verifiers, and normalizing each reward against the group's mean and standard deviation.",
        "By replacing advantages with a fixed global moving average across the entire pretraining corpus.",
        "By training only on the single longest rollout in each group and discarding shorter correct traces."
      ],
      correctIndex: 1,
      hint: "Recall the formula $A_i = (R_i - \\mu_R) / (\\sigma_R + \\epsilon)$ computed across $G$ rollouts for the same prompt.",
      explanation: "GRPO replaces the learned value network with empirical group statistics across $G$ sampled completions per prompt, delivering zero-centered advantages at roughly half the trainable model memory."
    },
    {
      id: "quiz-4",
      title: "Why Recurrent Depth Requires Contraction",
      kicker: "Adaptive Depth",
      question: "A looped-depth transformer applies $h_{t+1} = \\gamma R_\\theta h_t + (1 - \\gamma) b^*$ repeatedly through a shared block. What happens if $\\gamma \\ge 1$ instead of $0 < \\gamma < 1$?",
      options: [
        "Single-token inference speeds up while convergence becomes instant in 1 step.",
        "The network memorizes the entire training corpus with zero generalization error.",
        "Self-attention automatically simplifies into a 1D convolution.",
        "Banach contraction fails, allowing hidden states to oscillate indefinitely or explode instead of settling to a unique fixed point."
      ],
      correctIndex: 3,
      hint: "Consider how radial error $\\gamma^t$ evolves as $t$ grows when $\\gamma < 1$ versus $\\gamma \\ge 1$.",
      explanation: "Strict contraction ($0 < \\gamma < 1$) guarantees geometric decay $\\gamma^t \\to 0$ toward a unique attractor $h^*$. At $\\gamma \\ge 1$, perturbations persist or blow up across loops."
    },
    {
      id: "quiz-5",
      title: "Tightening the Adaptive Halt Threshold",
      kicker: "Efficiency",
      question: "In an adaptive-depth model with contraction factor $\\gamma = 0.68$, you tighten the halting tolerance $\\epsilon$ from `0.080` down to `0.015`. What is the direct operational effect?",
      options: [
        "The model halts earlier on every query because smaller $\\epsilon$ is easier to cross.",
        "The loop runs more recurrent iterations (e.g., from step `8` to step `12`) until the step residual $\\|h_{t+1} - h_t\\|_2$ drops below `0.015`, trading extra compute for tighter convergence.",
        "The contraction factor $\\gamma$ automatically resets to `0.99` to compensate.",
        "The model switches from continuous latent looping back to Best-of-N text sampling."
      ],
      correctIndex: 1,
      hint: "Trace where a lower horizontal dashed line intersects a monotonically decaying residual curve.",
      explanation: "Lowering $\\epsilon$ moves the stopping threshold closer to zero on the decaying residual curve, requiring more recurrent passes to satisfy $\\|h_{t+1} - h_t\\|_2 \\le \\epsilon$ and yielding higher fixed-point precision."
    }
  ],

  diveDeeper: [
    {
      id: "dd-intro-1",
      slideId: "intro-1",
      title: "Pass@K Estimator, Unbiased Sampling, and Compute-Optimal Scaling",
      category: "theory",
      markdown: "Given $n \\ge K$ independent rollouts of which $c$ pass an exact verifier, the unbiased empirical estimator of Pass@K is $1 - \\binom{n-c}{K} / \\binom{n}{K}$, which equals $1 - (1 - p)^K$ in expectation for i.i.d. Bernoulli($p$) draws. Snell et al. (2024) showed that on problems where $p$ is neither near `0` nor near `1`, investing test-time FLOPs in sampling and verification often matches or beats scaling pretraining parameters by over `10x` at fixed total compute.",
      formula: "\\text{Pass@K} = 1 - (1 - p)^K, \\qquad \\widehat{\\text{Pass@K}} = 1 - \\frac{\\binom{n - c}{K}}{\\binom{n}{K}}",
      citations: ["snell2024ttc", "deepseekr1_2025"]
    },
    {
      id: "dd-intro-2",
      slideId: "intro-2",
      title: "ORM Best-of-N vs 4-Step PRM Beam Markov Chain",
      category: "theory",
      markdown: "In this lab's exact simulation, ORM Best-of-N with $N$ rollouts and verifier sensitivity $v$ succeeds with probability $\\sum_{c=1}^N \\binom{N}{c} p^c (1-p)^{N-c} \\frac{c v}{c v + (N-c)(1-v)}$. By contrast, a 4-step PRM beam search with per-step success $q_{\\text{step}} = p^{1/4}$ and beam width $W$ evolves as a Markov chain over the count $g \\in \\{0, \\dots, W\\}$ of valid prefixes, sampling top-$W$ survivors via Wallenius weighted draws without replacement at each depth.",
      formula: "P_{\\text{ORM}}(N) = \\sum_{c=1}^N \\binom{N}{c} p^c (1-p)^{N-c} \\frac{c v}{c v + (N-c)(1-v)}",
      citations: ["snell2024ttc"]
    },
    {
      id: "dd-intro-3",
      slideId: "intro-3",
      title: "DeepSeek-R1 RLVR Objective and GRPO Surrogate Clipping",
      category: "architecture",
      markdown: "DeepSeekMath and DeepSeek-R1 optimize the clipped GRPO objective over $G$ rollouts $\\{o_1, \\dots, o_G\\}$ sampled from $\\pi_{\\theta_{\\text{old}}}$ for prompt $q$: each rollout receives binary verifiable accuracy plus format reward $R_i$, standardized into $A_i = (R_i - \\mu_R) / (\\sigma_R + \\epsilon)$ and broadcast across all tokens of $o_i$. Combining PPO-style ratio clipping with a direct KL penalty against $\\pi_{\\mathrm{ref}}$ unlocks emergent self-verification and backtracking behaviors without human chain-of-thought labels.",
      formula: "\\mathcal{J}_{\\text{GRPO}}(\\theta) = \\frac{1}{G}\\sum_{i=1}^G \\min\\!\\left(\\rho_i A_i,\\; \\text{clip}(\\rho_i, 1-\\varepsilon, 1+\\varepsilon) A_i\\right) - \\beta D_{\\mathrm{KL}}(\\pi_\\theta \\parallel \\pi_{\\mathrm{ref}})",
      citations: ["deepseekr1_2025", "shao2024"]
    },
    {
      id: "dd-intro-4",
      slideId: "intro-4",
      title: "Banach Fixed-Point Theorem and Deep Equilibrium Transformers",
      category: "theory",
      markdown: "A map $F: \\mathcal{H} \\to \\mathcal{H}$ on a complete metric space is a $\\gamma$-contraction if $\\|F(u) - F(v)\\| \\le \\gamma \\|u - v\\|$ for some $\\gamma \\in (0, 1)$. For the looped update $F(h) = \\gamma R_\\theta h + (1 - \\gamma) b^*$ where $R_\\theta$ is an orthogonal rotation ($\\|R_\\theta\\|_2 = 1$), the Lipschitz constant is exactly $\\gamma$. Banach's theorem guarantees a unique fixed point $h^* = (I - \\gamma R_\\theta)^{-1}(1 - \\gamma) b^*$ and exponential convergence $\\|h_t - h^*\\|_2 = \\gamma^t \\|h_0 - h^*\\|_2$.",
      formula: "h^* = (I - \\gamma R_\\theta)^{-1}(1 - \\gamma) b^*, \\qquad \\|h_t - h^*\\|_2 \\le \\gamma^t \\|h_0 - h^*\\|_2",
      citations: ["snell2024ttc", "vaswani2017attention"]
    },
    {
      id: "dd-intro-5",
      slideId: "intro-5",
      title: "A Posteriori Error Bounds for Residual Halting",
      category: "theory",
      markdown: "Using the triangle inequality over future iterates $h_{t+k}$, a $\\gamma$-contraction satisfies $\\|h_t - h^*\\|_2 \\le \\sum_{k=0}^\\infty \\|h_{t+k+1} - h_{t+k}\\|_2 \\le \\frac{1}{1 - \\gamma} \\|h_{t+1} - h_t\\|_2$ and equivalently $\\|h_{t+1} - h^*\\|_2 \\le \\frac{\\gamma}{1 - \\gamma} \\|h_{t+1} - h_t\\|_2$. Consequently, checking the observable step residual $\\|h_{t+1} - h_t\\|_2 \\le \\epsilon$ provides a rigorous upper bound on unseen distance to the fixed-point solution $h^*$, though notice that slow contractions ($\\gamma \\to 1^-$) inflate the multiplier $\\gamma / (1 - \\gamma)$.",
      formula: "\\|h_{t+1} - h^*\\|_2 \\le \\frac{\\gamma}{1 - \\gamma} \\|h_{t+1} - h_t\\|_2 \\le \\frac{\\gamma}{1 - \\gamma}\\,\\epsilon",
      citations: ["snell2024ttc"]
    },
    {
      id: "dd-step-1",
      slideId: "step-1",
      title: "Coverage vs Precision: Why Pass@K Can Mask Weak Single-Try Calibration",
      category: "theory",
      markdown: "Pass@K measures **coverage** (whether the model can generate a valid answer at least once in $K$ tries), not **selection accuracy** when no oracle verifier is available. On tasks without programmatic unit tests, majority voting (self-consistency) converts Pass@K coverage into single-answer accuracy only when the correct answer is the most frequent mode; if a systematic misconception dominates, scaling $K$ without a verifier can actually sharpen confidence in the wrong answer.",
      formula: "K_{\\text{req}}(p, \\delta) = \\left\\lceil \\frac{\\ln \\delta}{\\ln(1 - p)} \\right\\rceil \\approx \\frac{\\ln(1 / \\delta)}{p}",
      citations: ["snell2024ttc", "deepseekr1_2025"]
    },
    {
      id: "dd-bridge-2",
      slideId: "bridge-2",
      title: "Credit Assignment and Monte Carlo Rollout Labeling for PRMs",
      category: "architecture",
      markdown: "Training a Process Reward Model traditionally required costly human step-level labels (such as PRM800K). Modern automated pipelines replace manual labeling with **Monte Carlo estimation**: from each intermediate prefix $s_{1:t}$, sample $M$ completions and define the step label as the empirical fraction that reach a verifiable final answer. This converts exact final-answer verifiers into dense step-level supervision for PRM training.",
      formula: "\\hat{v}(s_{1:t}) = \\frac{1}{M} \\sum_{m=1}^M \\mathbb{1}\\!\\left\\{\\text{Verify}(s_{1:t} \\oplus c^{(m)}) = 1\\right\\}",
      citations: ["snell2024ttc", "shao2024"]
    },
    {
      id: "dd-step-2",
      slideId: "step-2",
      title: "Compute-Optimal Allocation Between Base Model Size and PRM Search",
      category: "systems",
      markdown: "Snell et al. (2024) demonstrated that optimal test-time strategy depends strongly on prompt difficulty. On easy prompts ($p > 0.5$), sequential revision or lightweight Best-of-N uses fewer FLOPs than tree search. On medium-to-hard prompts ($p \\in [0.05, 0.30]$), a smaller base generator paired with PRM beam search outperforms a `14x` larger model run at $K = 1$, because prefix pruning avoids exponentially wasted token generations.",
      formula: "C_{\\text{search}} = C_{\\text{gen}}(N, S) + C_{\\text{verif}}(N, S_{\\text{steps}})",
      citations: ["snell2024ttc", "kaplan2020scaling"]
    },
    {
      id: "dd-bridge-3",
      slideId: "bridge-3",
      title: "Zero-Variance Groups, Length Bias, and Dr. GRPO Refinements",
      category: "theory",
      markdown: "When all $G$ sampled rollouts for a prompt receive identical verifiable reward (all `0` or all `1`), $\\sigma_R = 0$ and every standardized advantage $A_i = 0$, contributing zero gradient while still spending rollout FLOPs. Dynamic sampling filters out zero-variance prompts during batch construction. Furthermore, dividing by $\\sigma_R$ gives harder prompts with rare `1/8` wins extra gradient weight, and removing length normalization biases prevents models from inflating wrong chains to dilute per-token negative penalties.",
      formula: "\\sigma_R = 0 \\implies A_i = 0 \\;\\;\\forall i \\in \\{1, \\dots, G\\}",
      citations: ["deepseekr1_2025", "shao2024"]
    },
    {
      id: "dd-step-3",
      slideId: "step-3",
      title: "Why RLVR Resists Reward Hacking Compared to Learned RM-RLHF",
      category: "systems",
      markdown: "In preference-based RLHF ([Lab L.7](#lab=rlhf-ppo-boltzmann-dpo-alignment)), the neural reward model is a fallible surrogate whose errors grow under KL drift. In RLVR, the reward function is an exact executable check (unit tests, Lean proof kernel, or canonical symbolic equivalence) with zero out-of-distribution approximation error on correctness, though subtle specification loopholes (like hardcoding test inputs or skipping edge cases) must still be guarded by held-out test suites.",
      formula: "R_{\\text{RLVR}}(x, y) = \\mathbb{1}\\!\\left\\{\\text{Verifier}(x, y) = \\text{Pass}\\right\\} + \\lambda_{\\text{fmt}}\\, R_{\\text{format}}(y)",
      citations: ["deepseekr1_2025", "ouyang2022instructgpt"]
    },
    {
      id: "dd-bridge-4",
      slideId: "bridge-4",
      title: "Parameter Efficiency of Looped Transformers vs Deep Unrolled Stacks",
      category: "architecture",
      markdown: "Unrolling one shared transformer block for $T$ recurrent iterations achieves effective computational depth $T$ while storing only $1/T$ the weights in HBM. During memory-bound decoding ([Lab L.6](#lab=llm-serving-paged-kv-speculative-peft-ptq)), reusing the same block weights across loops keeps them warm in on-chip SRAM/L2 cache, raising arithmetic intensity while decoupling reasoning depth from total parameter count.",
      formula: "N_{\\text{params}}(\\text{Looped-}T) = \\frac{1}{T} N_{\\text{params}}(\\text{Unrolled-}T), \\qquad \\text{Depth}_{\\text{eff}} = T",
      citations: ["vaswani2017attention", "snell2024ttc"]
    },
    {
      id: "dd-step-4",
      slideId: "step-4",
      title: "Spectral Radius Stability and Implicit Differentiation Through Fixed Points",
      category: "theory",
      markdown: "For general nonlinear recurrent blocks $h_{t+1} = F_\\theta(h_t, x)$, local convergence near $h^*$ requires the Jacobian spectral radius $\\rho(\\partial F_\\theta / \\partial h^*) < 1$. During training, backpropagating through $T$ loops costs $O(T)$ activation memory, whereas the **Implicit Function Theorem** computes exact gradients at $h^*$ in $O(1)$ memory by solving a single linear system $(I - J_F^\\top) v = \\partial \\mathcal{L} / \\partial h^*$ at the equilibrium point.",
      formula: "\\frac{\\partial h^*}{\\partial \\theta} = \\left(I - \\frac{\\partial F_\\theta}{\\partial h^*}\\right)^{-1} \\frac{\\partial F_\\theta}{\\partial \\theta}",
      citations: ["snell2024ttc"]
    },
    {
      id: "dd-bridge-5",
      slideId: "bridge-5",
      title: "Batching Heterogeneous Halting Times on Parallel GPUs",
      category: "systems",
      markdown: "Adaptive halting poses a classic GPU systems challenge: inside a batch of $B$ queries, easy prompts may satisfy $\\|h_{t+1} - h_t\\|_2 \\le \\epsilon$ at step `4` while hard prompts continue to step `16`. Naive synchronous batching wastes FLOPs padding halted rows until the slowest prompt finishes. Production adaptive-depth servers solve this with **token/request compaction** (removing converged entries from the active tensor at each loop step) or **ponder-cost regularization** to bound worst-case loop skew.",
      formula: "C_{\\text{avg}} = \\frac{1}{B} \\sum_{i=1}^B T_{\\text{halt}}(x_i) \\ll T_{\\max}",
      citations: ["snell2024ttc"]
    },
    {
      id: "dd-step-5",
      slideId: "step-5",
      title: "Log-Linear Iteration Scaling with Halting Tolerance Epsilon",
      category: "theory",
      markdown: "Because the step residual decays geometrically as $\\|h_{t+1} - h_t\\|_2 = \\gamma^t \\|h_1 - h_0\\|_2$, solving $\\gamma^t r_0 \\le \\epsilon$ gives the exact halting step $T_{\\text{halt}}(\\epsilon) = \\lceil \\ln(\\epsilon / r_0) / \\ln \\gamma \\rceil$. Consequently, cutting tolerance $\\epsilon$ by a factor of `10x` adds only a constant $\\ln(10) / \\ln(1 / \\gamma)$ extra loops, giving practitioners predictable logarithmic latency control over convergence precision.",
      formula: "T_{\\text{halt}}(\\epsilon) = \\left\\lceil \\frac{\\ln(\\epsilon / \\|h_1 - h_0\\|_2)}{\\ln \\gamma} \\right\\rceil",
      citations: ["snell2024ttc"]
    }
  ],

  getHandles: (safe: SafeRect, state: LabRenderState<LabL8Sim>): DragHandle[] => {
    syncSimWithParams(state.sim, state.params);
    const panels = computeResponsiveTwoPanels(safe, true, true);
    const trackX0 = panels.left.x + 28;
    const trackX1 = Math.max(trackX0 + 24, panels.left.x + panels.left.w - 28);
    const isTtc = state.sim.view === "ttc";
    const t = isTtc
      ? clamp((state.sim.basePassProb - 0.02) / (0.95 - 0.02), 0, 1)
      : clamp((state.sim.loopContractionFactor - 0.20) / (0.98 - 0.20), 0, 1);
    return [
      {
        id: "sim-handle",
        x: trackX0 + t * (trackX1 - trackX0),
        y: panels.left.y + panels.left.h - 14,
        radius: 10,
        label: isTtc
          ? `p: ${state.sim.basePassProb.toFixed(2)}`
          : `gamma: ${state.sim.loopContractionFactor.toFixed(2)}`
      }
    ];
  },

  onDrag: (handleId: string, pointer: PointerCtx, sim: LabL8Sim) => {
    if (handleId === "sim-handle") {
      const panels = computeResponsiveTwoPanels(pointer.safe, true, true);
      const trackX0 = panels.left.x + 28;
      const trackX1 = Math.max(trackX0 + 24, panels.left.x + panels.left.w - 28);
      const inTrack = pointer.x >= trackX0 - 12 && pointer.x <= trackX1 + 12;

      if (sim.view === "ttc") {
        const nextP = inTrack
          ? Number(
              clamp(
                0.02 + clamp((pointer.x - trackX0) / (trackX1 - trackX0), 0, 1) * (0.95 - 0.02),
                0.02,
                0.95
              ).toFixed(2)
            )
          : Number(clamp(sim.basePassProb + pointer.dx * 0.002, 0.02, 0.95).toFixed(2));
        sim.basePassProb = nextP;
        sim.lastParamsKey = buildParamsKey(sim);
        pointer.setParam?.("basePassProb", nextP);
      } else {
        const nextGamma = inTrack
          ? Number(
              clamp(
                Math.round(
                  (0.20 + clamp((pointer.x - trackX0) / (trackX1 - trackX0), 0, 1) * (0.98 - 0.20)) *
                    50
                ) / 50,
                0.20,
                0.98
              ).toFixed(2)
            )
          : Number(
              clamp(Math.round((sim.loopContractionFactor + pointer.dx * 0.002) * 50) / 50, 0.20, 0.98).toFixed(2)
            );
        sim.loopContractionFactor = nextGamma;
        sim.lastParamsKey = buildParamsKey(sim);
        pointer.setParam?.("loopContractionFactor", nextGamma);
      }
    }
  },

  getHud: (sim: LabL8Sim, params: LabParams): HudMetric[] => {
    syncSimWithParams(sim, params);
    const res = computeReasoningTestTimeAndAdaptiveDepth({
      basePassProb: sim.basePassProb,
      sampleBudgetK: sim.sampleBudgetK,
      verifierAccuracy: sim.verifierAccuracy,
      prmBranchFactor: sim.prmBranchFactor,
      loopContractionFactor: sim.loopContractionFactor,
      haltThreshold: sim.haltThreshold
    });

    if (sim.view === "ttc") {
      return [
        { label: "Base Pass p", value: sim.basePassProb.toFixed(2), tone: "blue" },
        { label: "Sample K", value: String(sim.sampleBudgetK), tone: "ink" },
        { label: "Pass@K", value: (res.currentPassAtK * 100).toFixed(1) + "%", tone: "green" },
        { label: "PRM Success", value: (res.prmTreeSearch[res.prmTreeSearch.length - 1] * 100).toFixed(1) + "%", tone: "purple" }
      ];
    } else {
      return [
        { label: "Contraction gamma", value: sim.loopContractionFactor.toFixed(2), tone: "blue" },
        { label: "Halt epsilon", value: sim.haltThreshold.toFixed(3), tone: "orange" },
        { label: "Halt Step", value: String(res.haltStep), tone: "green" },
        { label: "Final Residual", value: res.loopTrajectory[res.loopTrajectory.length - 1].residual.toFixed(4), tone: "ink" }
      ];
    }
  },

  draw: (ctx: CanvasRenderingContext2D, safe: SafeRect, state: LabRenderState<LabL8Sim>) => {
    syncSimWithParams(state.sim, state.params);
    const sim = state.sim;
    const panels = computeResponsiveTwoPanels(safe, true, true);

    const res = computeReasoningTestTimeAndAdaptiveDepth({
      basePassProb: sim.basePassProb,
      sampleBudgetK: sim.sampleBudgetK,
      verifierAccuracy: sim.verifierAccuracy,
      prmBranchFactor: sim.prmBranchFactor,
      loopContractionFactor: sim.loopContractionFactor,
      haltThreshold: sim.haltThreshold
    });

    const trackY = panels.left.y + panels.left.h - 14;
    const trackX0 = panels.left.x + 28;
    const trackX1 = Math.max(trackX0 + 24, panels.left.x + panels.left.w - 28);

    if (sim.view === "ttc") {
      const left = drawPanelFrame(ctx, panels.left.x, panels.left.y, panels.left.w, panels.left.h, "Pass@K Test-Time Scaling", undefined, PALETTE.blue);
      const right = drawPanelFrame(ctx, panels.right.x, panels.right.y, panels.right.w, panels.right.h, "ORM vs PRM & GRPO Rewards", undefined, PALETTE.purple);
      const isCompact = left.w < 260 || left.h < 180;

      // Left panel: Pass@K curve on log2 x-axis
      ctx.save();
      ctx.beginPath();
      ctx.rect(left.x, left.y, left.w, left.h);
      ctx.clip();

      const axisPadL = isCompact ? 26 : 30;
      const chartX = left.x + axisPadL;
      const chartW = Math.max(70, left.w - axisPadL - 10);
      const chartY = left.y + 18;
      const maxBot = Math.min(left.y + left.h - 22, trackY - 52);
      const chartH = Math.max(24, maxBot - chartY);

      ctx.textAlign = "left";
      ctx.textBaseline = "alphabetic";
      ctx.fillStyle = PALETTE.ink;
      ctx.font = isCompact ? "bold 9.5px sans-serif" : "bold 10.5px sans-serif";
      ctx.fillText(
        isCompact
          ? `Pass@${sim.sampleBudgetK}: ${(res.currentPassAtK * 100).toFixed(1)}% (p=${sim.basePassProb.toFixed(2)})`
          : `Pass@K (p=${sim.basePassProb.toFixed(2)}, K=${sim.sampleBudgetK}): ${(res.currentPassAtK * 100).toFixed(1)}%`,
        left.x + 6,
        left.y + 10
      );

      ctx.fillStyle = "#f8fafc";
      ctx.strokeStyle = PALETTE.line;
      ctx.lineWidth = 1;
      ctx.fillRect(chartX, chartY, chartW, chartH);
      ctx.strokeRect(chartX, chartY, chartW, chartH);

      // Horizontal percentage grid lines + y-ticks
      ctx.strokeStyle = "#e2e8f0";
      ctx.lineWidth = 1;
      for (let i = 0; i <= 2; i++) {
        const frac = i / 2;
        const gy = chartY + chartH - frac * chartH;
        if (i === 1) {
          ctx.beginPath();
          ctx.moveTo(chartX, gy);
          ctx.lineTo(chartX + chartW, gy);
          ctx.stroke();
        }
        ctx.fillStyle = PALETTE.sub;
        ctx.font = "8.5px sans-serif";
        ctx.textAlign = "right";
        ctx.fillText(`${Math.round(frac * 100)}%`, chartX - 3, gy + 3);
      }

      const toLogX = (k: number) => chartX + (Math.log2(clamp(k, 1, 64)) / 6) * chartW;
      const logTicks = [1, 2, 4, 8, 16, 32, 64];
      ctx.font = "8.5px sans-serif";
      logTicks.forEach((kv, idx) => {
        const tx = toLogX(kv);
        if (idx > 0 && idx < logTicks.length - 1) {
          ctx.strokeStyle = "#e2e8f0";
          ctx.beginPath();
          ctx.moveTo(tx, chartY);
          ctx.lineTo(tx, chartY + chartH);
          ctx.stroke();
        }
        ctx.fillStyle = PALETTE.sub;
        ctx.textAlign = idx === 0 ? "left" : idx === logTicks.length - 1 ? "right" : "center";
        ctx.fillText(String(kv), tx, chartY + chartH + 10);
      });

      // Continuous Pass@K polyline on log2(K) axis
      ctx.strokeStyle = PALETTE.blue;
      ctx.lineWidth = 2.4;
      ctx.beginPath();
      for (let k = 1; k <= 64; k++) {
        const pk = 1 - Math.pow(1 - sim.basePassProb, k);
        const px = toLogX(k);
        const py = chartY + chartH - pk * chartH;
        if (k === 1) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }
      ctx.stroke();

      // Current sample budget K marker (always visible for any K in 1..64)
      const cx = toLogX(sim.sampleBudgetK);
      const cy = chartY + chartH - res.currentPassAtK * chartH;
      ctx.fillStyle = PALETTE.orange;
      ctx.beginPath();
      ctx.arc(cx, cy, 5, 0, Math.PI * 2);
      ctx.fill();
      ctx.strokeStyle = "#ffffff";
      ctx.lineWidth = 1.5;
      ctx.stroke();

      // Subtle track line for bottom handle
      ctx.strokeStyle = PALETTE.line;
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(trackX0, trackY);
      ctx.lineTo(trackX1, trackY);
      ctx.stroke();
      ctx.restore();

      // Right panel: ORM vs PRM & GRPO advantages
      ctx.save();
      ctx.beginPath();
      ctx.rect(right.x, right.y, right.w, right.h);
      ctx.clip();

      const rx = right.x + 8;
      const rw = Math.max(60, right.w - 16);
      const isRightCompact = right.h < 175 || right.w < 250;
      let ry = right.y + 10;

      ctx.textAlign = "left";
      ctx.textBaseline = "alphabetic";
      ctx.fillStyle = PALETTE.ink;
      ctx.font = isRightCompact ? "bold 9.5px sans-serif" : "bold 10.5px sans-serif";
      ctx.fillText(isRightCompact ? "ORM vs PRM Search" : "Compute-Matched ORM vs PRM", rx, ry);

      ctx.font = "8.5px sans-serif";
      ctx.textAlign = "right";
      ctx.fillStyle = PALETTE.orange;
      ctx.fillText("ORM", rx + rw - 28, ry);
      ctx.fillStyle = PALETTE.purple;
      ctx.fillText("PRM", rx + rw, ry);
      ctx.textAlign = "left";
      ry += isRightCompact ? 8 : 11;

      const allBudgets = res.computeBudgets;
      const showIndices = isRightCompact ? [1, 3, 5] : allBudgets.map((_, idx) => idx);
      const barSectionH = Math.max(30, right.h * 0.44);
      const rowStep = Math.min(15, barSectionH / showIndices.length);
      const barRowH = Math.max(7, Math.min(11, rowStep - 2));

      showIndices.forEach((i) => {
        const b = allBudgets[i];
        const ormV = res.ormBestOfN[i];
        const prmV = res.prmTreeSearch[i];

        ctx.fillStyle = PALETTE.sub;
        ctx.font = "8.5px sans-serif";
        ctx.fillText(`N=${b}`, rx, ry + barRowH * 0.8);

        const bx = rx + 28;
        const bMaxW = Math.max(40, rw - 30);
        ctx.fillStyle = PALETTE.soft;
        ctx.fillRect(bx, ry, bMaxW, barRowH);

        ctx.fillStyle = PALETTE.orange;
        ctx.fillRect(bx, ry, bMaxW * ormFSafe(ormV), barRowH * 0.46);
        ctx.fillStyle = PALETTE.purple;
        ctx.fillRect(bx, ry + barRowH * 0.54, bMaxW * ormFSafe(prmV), barRowH * 0.46);

        ry += rowStep;
      });

      ry += 10;
      const remH = right.y + right.h - ry;
      if (remH >= 38) {
        ctx.fillStyle = PALETTE.ink;
        ctx.font = isRightCompact ? "bold 9.5px sans-serif" : "bold 10.5px sans-serif";
        ctx.fillText("GRPO Advantages (G=8)", rx, ry);
        ry += 6;

        const barAreaH = Math.max(16, remH - 22);
        const midY = ry + barAreaH * 0.5;
        const advW = Math.max(50, rw - 4);
        const advBarW = advW / res.grpoAdvantages.length;

        ctx.strokeStyle = PALETTE.line;
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.moveTo(rx, midY);
        ctx.lineTo(rx + advW, midY);
        ctx.stroke();

        res.grpoAdvantages.forEach((adv, i) => {
          const ax = rx + i * advBarW;
          const mag = Math.abs(adv) < 1e-6 ? 0 : clamp(Math.abs(adv) / 2.7, 0, 1) * (barAreaH * 0.46);
          ctx.fillStyle = adv >= 0 ? PALETTE.green : PALETTE.orange;
          if (mag > 0) {
            if (adv >= 0) {
              ctx.fillRect(ax + 1.5, midY - mag, Math.max(2, advBarW - 3), mag);
            } else {
              ctx.fillRect(ax + 1.5, midY, Math.max(2, advBarW - 3), mag);
            }
          }
        });

        ctx.fillStyle = PALETTE.sub;
        ctx.font = "8.5px sans-serif";
        ctx.fillText(`Mean: ${res.grpoMean.toFixed(2)} | Std: ${res.grpoStd.toFixed(2)}`, rx, right.y + right.h - 4);
      }

      ctx.restore();
    } else {
      const left = drawPanelFrame(ctx, panels.left.x, panels.left.y, panels.left.w, panels.left.h, `Looped Phase Trajectory (gamma=${sim.loopContractionFactor.toFixed(2)})`, undefined, PALETTE.blue);
      const right = drawPanelFrame(ctx, panels.right.x, panels.right.y, panels.right.w, panels.right.h, `Adaptive Halting (eps=${sim.haltThreshold.toFixed(3)})`, undefined, PALETTE.purple);
      const isCompact = left.w < 260 || left.h < 180;

      // Left panel: 2D contractive fixed point spiral trajectory
      ctx.save();
      ctx.beginPath();
      ctx.rect(left.x, left.y, left.w, left.h);
      ctx.clip();

      ctx.fillStyle = PALETTE.sub;
      ctx.font = isCompact ? "9px sans-serif" : "10px sans-serif";
      ctx.textAlign = "center";
      ctx.textBaseline = "alphabetic";
      ctx.fillText(`Attractor h* | Halts at step ${res.haltStep}`, left.x + left.w * 0.5, left.y + 10);

      const topAvail = left.y + 18;
      const botAvail = Math.min(left.y + left.h - 8, trackY - 36);
      const availH = Math.max(36, botAvail - topAvail);
      const cx = left.x + left.w * 0.5;
      const cy = topAvail + availH * 0.5;
      const scaleR = Math.max(16, Math.min((left.w - 24) * 0.34, availH * 0.42));

      ctx.strokeStyle = PALETTE.line;
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.arc(cx, cy, scaleR, 0, Math.PI * 2);
      ctx.stroke();

      // Draw trajectory polyline
      ctx.strokeStyle = PALETTE.blue;
      ctx.lineWidth = 2;
      ctx.beginPath();
      res.loopTrajectory.forEach((pt, idx) => {
        const px = cx + pt.x * scaleR * 0.9;
        const py = cy + pt.y * scaleR * 0.9;
        if (idx === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      });
      ctx.stroke();

      // Draw points along trajectory
      res.loopTrajectory.forEach((pt, idx) => {
        const px = cx + pt.x * scaleR * 0.9;
        const py = cy + pt.y * scaleR * 0.9;
        ctx.fillStyle = idx === res.haltStep ? PALETTE.green : PALETTE.orange;
        ctx.beginPath();
        ctx.arc(px, py, idx === res.haltStep ? 5 : 2.8, 0, Math.PI * 2);
        ctx.fill();
      });

      // Subtle track line for bottom handle
      ctx.strokeStyle = PALETTE.line;
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(trackX0, trackY);
      ctx.lineTo(trackX1, trackY);
      ctx.stroke();
      ctx.restore();

      // Right panel: Residual vs haltThreshold
      ctx.save();
      ctx.beginPath();
      ctx.rect(right.x, right.y, right.w, right.h);
      ctx.clip();

      const rx = right.x + 28;
      const rw = Math.max(60, right.w - 36);
      const chartY = right.y + 18;
      const chartH = Math.max(28, right.h - 34);

      ctx.textAlign = "left";
      ctx.textBaseline = "alphabetic";
      ctx.fillStyle = PALETTE.ink;
      ctx.font = isCompact ? "bold 9.5px sans-serif" : "bold 10.5px sans-serif";
      ctx.fillText("State Residual ||h(t+1) - h(t)|| vs eps", right.x + 6, right.y + 10);

      const chartX = rx;
      const chartW = rw;

      ctx.fillStyle = "#f8fafc";
      ctx.strokeStyle = PALETTE.line;
      ctx.lineWidth = 1;
      ctx.fillRect(chartX, chartY, chartW, chartH);
      ctx.strokeRect(chartX, chartY, chartW, chartH);

      const maxRes = 1.4;
      ctx.fillStyle = PALETTE.sub;
      ctx.font = "8px ui-monospace, monospace";
      ctx.textAlign = "right";
      ctx.textBaseline = "middle";
      ctx.fillText("1.4", chartX - 3, chartY + 4);
      if (chartH >= 38) {
        ctx.fillText("0.7", chartX - 3, chartY + chartH * 0.5);
      }
      ctx.fillText("0", chartX - 3, chartY + chartH - 2);
      ctx.textBaseline = "alphabetic";

      // Plot residuals
      ctx.strokeStyle = PALETTE.purple;
      ctx.lineWidth = 2.2;
      ctx.beginPath();
      res.loopTrajectory.forEach((pt, idx) => {
        if (idx === 0) return;
        const px = chartX + ((idx - 1) / (res.loopTrajectory.length - 2)) * chartW;
        const normRes = clamp(pt.residual / maxRes, 0, 1);
        const py = chartY + chartH - normRes * chartH;
        if (idx === 1) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      });
      ctx.stroke();

      // Draw haltThreshold line
      const normEps = clamp(sim.haltThreshold / maxRes, 0, 1);
      const epsY = chartY + chartH - normEps * chartH;
      ctx.strokeStyle = PALETTE.orange;
      ctx.lineWidth = 1.5;
      ctx.setLineDash([4, 4]);
      ctx.beginPath();
      ctx.moveTo(chartX, epsY);
      ctx.lineTo(chartX + chartW, epsY);
      ctx.stroke();
      ctx.setLineDash([]);

      ctx.fillStyle = PALETTE.sub;
      ctx.font = "8.5px sans-serif";
      ctx.textAlign = "left";
      ctx.fillText(`eps=${sim.haltThreshold.toFixed(3)}`, chartX, chartY + chartH + 11);
      ctx.textAlign = "right";
      ctx.fillText(`Halts at step ${res.haltStep}`, chartX + chartW, chartY + chartH + 11);
      ctx.textAlign = "left";

      ctx.restore();
    }

    const handles = labL8ReasoningRlvrTtcDepth.getHandles
      ? labL8ReasoningRlvrTtcDepth.getHandles(safe, state)
      : [];
    for (const h of handles) {
      drawDragHandle(ctx, h, {
        hovered: isHandleFocused(state, h.id) || state.hoveredHandle === h.id,
        bounds: panels.left
      });
    }
  },

  Inspector: LabL8Inspector
};

function ormFSafe(v: number): number {
  return clamp(v, 0, 1);
}
