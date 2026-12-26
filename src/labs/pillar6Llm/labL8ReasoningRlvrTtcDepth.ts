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
      body: "Standard transformers spend identical forward compute on easy arithmetic and hard proofs. Instead, test-time scaling generates a **sample budget** $K$ of independent **rollouts** (complete chain-of-thought attempts). If each rollout has **base pass probability** $p$ of solving the task, all $K$ fail together only with odds $(1 - p)^K$. With a verifier to spot a right trace, Pass@K $= 1 - (1 - p)^K$ jumps from 25.0% at $K = 1$ to 99.0% at $K = 16$ ($p = 0.25$). On the left (or top), the blue Pass@K curve spans $\\log_2 K$ (`1` to `64`) with an orange dot at $K = 16$ and a `p` handle below; the right (or bottom) compares search bars.",
      callout: "Pass@K scales reliability exponentially with test-time compute budgets when answers are verifiable.",
      presetPatch: { view: "ttc", basePassProb: 0.25, sampleBudgetK: 16 }
    },
    {
      id: "intro-2",
      kicker: "ORM vs PRM",
      title: "Outcome Reward Models vs Step-Level Search",
      body: "Generating many independent traces works, yet selecting the best one depends on when you grade it. An **Outcome Reward Model** (ORM) performs Best-of-N selection by scoring only the final answer, wasting entire traces that went off track on step one. A **Process Reward Model** (PRM) grades each intermediate step with **verifier accuracy** $v$, letting a 4-step beam search of **branch factor** $W = 4$ prune dead ends early. In the right (or bottom) panel across budgets `2` to `64`, purple PRM bars outpace orange ORM bars markedly on this hard task ($p = 0.12$, lifting $N = 64$ from 31.9% to 92.7%).",
      callout: "Step-level verification avoids squandering search budget on doomed trajectories.",
      presetPatch: { view: "ttc", basePassProb: 0.12, sampleBudgetK: 32, prmBranchFactor: 4 }
    },
    {
      id: "intro-3",
      kicker: "RLVR & GRPO",
      title: "Group Relative Policy Optimization Without Critics",
      body: "Search boosts inference, while **Reinforcement Learning with Verifiable Rewards** (RLVR) trains reasoning directly into weights. Programmatic unit tests or math checkers return binary rewards $R_i \\in \\{0, 1\\}$ that resist the reward hacking seen in [Lab L.7](#lab=rlhf-ppo-boltzmann-dpo-alignment). DeepSeek-R1 **GRPO** samples a group of $G = 8$ rollouts per prompt and computes standardized advantages $A_i = (R_i - \\mu_R) / (\\sigma_R + \\epsilon)$ from group mean $\\mu_R$ and spread $\\sigma_R$. Lower-right bars plot these values, dropping PPO's separate neural critic.",
      callout: "GRPO computes group-relative advantages without maintaining a separate critic model.",
      presetPatch: { view: "ttc", basePassProb: 0.35, sampleBudgetK: 16 }
    },
    {
      id: "intro-4",
      kicker: "Recurrent Latent Depth",
      title: "Contractive Looped-Depth Fixed Points",
      body: "Instead of emitting more text tokens, a model can think longer inside its latent space via **recurrent latent depth**: looping hidden state $h_t$ through one shared transformer block, $h_{t+1} = \\gamma R_{\\theta} h_t + (1 - \\gamma) b^*$. Here $R_{\\theta}$ rotates the thought vector, $b^*$ anchors the prompt input, and $\\gamma \\in (0, 1)$ is the **contraction factor**. Because each loop shrinks distance to the answer by $\\gamma < 1$, **Banach's fixed-point theorem** guarantees the 2D phase spiral on the left (or top) pulls inward smoothly to a unique fixed-point attractor $h^*$ rather than exploding or oscillating.",
      callout: "Looped residual updates contract state trajectories toward fixed-point solutions.",
      presetPatch: { view: "depth", loopContractionFactor: 0.68, haltThreshold: 0.05 }
    },
    {
      id: "intro-5",
      kicker: "Adaptive Halting",
      title: "Dynamic Compute Allocation via Residual Thresholds",
      body: "Fixed layer stacks overthink simple prompts, so adaptive depth tracks the **step residual** $\\|h_{t+1} - h_t\\|_2$ (how far the latent thought vector moved on loop $t + 1$). Once that purple curve on the right (or bottom) crosses the dashed orange **halt threshold** $\\epsilon$, iteration stops automatically. Under $\\epsilon = 0.05$, easy tasks halt at step `5` ($\\gamma = 0.45$) or step `9` ($\\gamma = 0.68$), while hard prompts ($\\gamma = 0.85$) hit the step-`16` cap. See [Lab L.2](#lab=chinchilla-scaling-laws-mup-emergence) and [Lab L.7](#lab=rlhf-ppo-boltzmann-dpo-alignment).",
      callout: "Adaptive halting terminates loops when step residuals drop below epsilon.",
      presetPatch: { view: "depth", loopContractionFactor: 0.85, haltThreshold: 0.02 }
    }
  ],

  steps: [
    {
      id: "step-1",
      title: "Pass@K Exponential Scaling Curve",
      body: "The left (or top) panel plots **Pass@K** $= 1 - (1 - p)^K$ in blue across a $\\log_2 K$ axis from `1` to `64`, with an orange dot marking the active budget ($K = 8$, giving 90.0% success at **base pass probability** $p = 0.25$). Each additional independent rollout is another ticket at the exit, so even modest single-try accuracy climbs rapidly once a reliable verifier picks the winner. Drag the bottom handle to test how $p$ shifts the whole curve, then raise **Sample Budget K** to `32` or higher so cumulative Pass@K reaches essentially 100.0%.",
      tryPrompt: "Raise Sample Budget K to 32 or higher in TTC view.",
      presetPatch: { view: "ttc", basePassProb: 0.25, sampleBudgetK: 8 },
      visibleControls: ["basePassProb", "sampleBudgetK"],
      visibleLayers: ["passAtK"],
      focusHandles: ["sim-handle"],
      whyExplanation: "Joint failure across $K$ independent attempts demands that every single rollout miss simultaneously, which decays geometrically as $(1 - p)^K$. Multiplying `0.75` thirty-two times drives miss odds near `0.0001`, so a deterministic verifier captures a valid trace almost surely without altering any weights.",
      takeaway: "Test-time compute scaling unlocks higher accuracy without changing model weights.",
      goal: {
        prompt: "Raise Sample Budget K to 32 or higher in TTC & RLVR view.",
        check: (sim: LabL8Sim) => sim.view === "ttc" && sim.sampleBudgetK >= 32,
        progressText: (sim: LabL8Sim) => `Sample Budget K = ${sim.sampleBudgetK} (target >= 32)`
      },
      formalization: {
        label: "Pass@K Success Probability",
        formula: "\\text{Pass@K} = 1 - (1 - p)^K",
        citations: ["deepseekr1_2025", "snell2024ttc"]
      },
      microCheck: {
        question: "What happens to Pass@K success probability as sample budget K increases?",
        options: [
          "It decays exponentially toward zero",
          "It remains constant regardless of K",
          "It approaches 1.0 as 1 - (1 - p)^K",
          "It oscillates indefinitely"
        ],
        correctIndex: 2,
        explanation: "Each independent sample provides an additional chance to hit the correct solution, driving cumulative success toward 1."
      }
    },
    {
      id: "step-2",
      title: "ORM Best-of-N vs PRM Tree Search",
      body: "Now look at the upper right (or bottom) panel comparing compute-matched success rates between **Outcome Reward Models** (orange Best-of-N bars) and **Process Reward Models** (purple 4-step beam search bars) on a harder problem ($p = 0.15$). Because full-trace ORMs only judge the finished answer, one early arithmetic slip ruins the entire budget slot. Starting from **Verifier Accuracy v** $= 0.78$ (37.8% ORM vs 95.0% PRM at $N = 64$), raise **Verifier Accuracy v** to `0.85` or higher and watch PRM pull even further ahead.",
      tryPrompt: "Set Verifier Accuracy v to 0.85 or higher to see PRM tree search advantage.",
      presetPatch: { view: "ttc", basePassProb: 0.15, sampleBudgetK: 32, verifierAccuracy: 0.78, prmBranchFactor: 4 },
      bridgePages: [
        {
          id: "bridge-2",
          kicker: "Reward Granularity",
          title: "Why Step-Level Verification Wins",
          body: "In Step 1, we treated each rollout as an all-or-nothing draw graded only at the end. On multi-step proofs, an Outcome Reward Model wastes compute completing chains that already went wrong on step one, and an imperfect final judge can still pick a plausible-looking mistake over a rare right answer. A Process Reward Model scores each partial derivation as it expands across **PRM Branch Factor W**, letting beam search cut flawed branches early and concentrate compute on valid prefixes. The tradeoff is annotation cost: step labels are harder to gather than final answers.",
          callout: "PRM tree search dominates ORM Best-of-N on multi-step reasoning tasks."
        }
      ],
      visibleControls: ["verifierAccuracy", "prmBranchFactor", "basePassProb"],
      visibleLayers: ["prmOrm"],
      focusHandles: ["sim-handle"],
      whyExplanation: "Higher step-judge reliability cuts false positives during each of the four beam-expansion stages, keeping valid prefixes inside the top-$W$ surviving slots. As a result, lifting verifier accuracy from `0.78` to `0.85` raises $N = 64$ PRM success to 97.2% while ORM still sits at 48.9%.",
      takeaway: "Step-level verification drastically improves search sample efficiency on complex problems.",
      goal: {
        prompt: "Raise Verifier Accuracy v to 0.85 or higher in TTC & RLVR view.",
        check: (sim: LabL8Sim) => sim.view === "ttc" && sim.verifierAccuracy >= 0.85,
        progressText: (sim: LabL8Sim) => `Verifier accuracy: ${sim.verifierAccuracy.toFixed(2)} (target >= 0.85)`
      },
      formalization: {
        label: "PRM Tree Search Success",
        formula: "P(\\text{Success}) = 1 - P(\\text{all paths fail in beam } W)",
        citations: ["deepseekr1_2025", "snell2024ttc"]
      },
      microCheck: {
        question: "Why do Process Reward Models (PRMs) outperform Outcome Reward Models (ORMs)?",
        options: [
          "They require no verifier models during inference",
          "They provide dense step-by-step guidance and prune flawed reasoning paths early",
          "They eliminate the need for sampling multiple rollouts",
          "They run faster than single-token generation"
        ],
        correctIndex: 1,
        explanation: "PRMs evaluate intermediate steps, preventing search budgets from wasting compute on doomed trajectories."
      }
    },
    {
      id: "step-3",
      title: "GRPO Verifiable Rewards & Advantage Bars",
      body: "In the lower right (or bottom) panel, eight green and orange bars show **Group Relative Policy Optimization** (GRPO) standardized advantages across a rollout group of $G = 8$ attempts on one prompt. Because rewards come from deterministic programmatic verifiers (RLVR), correct solutions score near `1` and wrong ones near `0` (plus small formatting jitter), eliminating learned proxy reward hacking. Starting at **Base Pass Prob p** $= 0.20$, raise **Base Pass Prob p** to `0.40` or higher to watch more positive green bars appear and shift the group mean upward.",
      tryPrompt: "Adjust Base Pass Prob p to 0.40 or higher to see how group advantage bars shift.",
      presetPatch: { view: "ttc", basePassProb: 0.20, sampleBudgetK: 16 },
      bridgePages: [
        {
          id: "bridge-3",
          kicker: "Critic Elimination",
          title: "Group Normalization in GRPO",
          body: "Steps 1 and 2 searched over a frozen model; now we train policy weights directly. Standard PPO maintains a separate full-size neural value critic just to predict a reward baseline, nearly doubling memory on large models. GRPO drops that critic by sampling $G$ rollouts per prompt, grading them with deterministic checks, and computing $A_i = (R_i - \\mu_R) / (\\sigma_R + \\epsilon)$ (tiny $\\epsilon = 10^{-6}$ prevents division by zero).",
          callout: "Group-relative normalization replaces the separate critic neural network."
        }
      ],
      visibleControls: ["basePassProb", "sampleBudgetK"],
      visibleLayers: ["grpo"],
      focusHandles: ["sim-handle"],
      whyExplanation: "Policy gradients need a zero-centered baseline so above-average rollouts get reinforced while below-average ones are pushed down. Standardizing rewards within the $G = 8$ sample group supplies that variance-reduced signal directly from verifiable pass rates, saving the HBM memory of a separate critic network.",
      takeaway: "RLVR with GRPO scales reinforcement learning efficiently for frontier reasoning models.",
      goal: {
        prompt: "Set Base Pass Prob p to 0.40 or higher in TTC & RLVR view.",
        check: (sim: LabL8Sim) => sim.view === "ttc" && sim.basePassProb >= 0.40,
        progressText: (sim: LabL8Sim) => `Base pass prob p = ${sim.basePassProb.toFixed(2)} (target >= 0.40)`
      },
      formalization: {
        label: "GRPO Advantage Normalization",
        formula: "A_i = \\frac{R_i - \\text{mean}(R)}{\\text{std}(R) + \\epsilon}",
        citations: ["deepseekr1_2025"]
      },
      microCheck: {
        question: "What is the primary architectural benefit of GRPO compared to standard PPO?",
        options: [
          "It eliminates the separate value critic network",
          "It requires continuous reward models instead of verifiers",
          "It prevents models from generating long reasoning chains",
          "It restricts rollout sampling to a single path per prompt"
        ],
        correctIndex: 0,
        explanation: "GRPO normalizes rewards across the rollout group to compute policy advantages directly without a critic."
      }
    },
    {
      id: "step-4",
      title: "Contractive Looped-Depth Trajectory",
      body: "Switching to the **Adaptive Depth** view trades token-level chains for continuous recurrent thinking inside shared layers. On the left (or top) phase plot, each orange dot traces one hidden-state iterate $h_t$ spiraling inward along the blue curve toward the fixed-point attractor $h^*$, turning green at the stopping step. At **Loop Contraction gamma** $= 0.76$, the spiral winds slowly and does not settle until step `12`. Lower **Loop Contraction gamma** to `0.45` or below (or drag the bottom handle left) to watch the trajectory snap inward in only `5` iterations.",
      tryPrompt: "Switch to Adaptive Depth view and lower Loop Contraction gamma to 0.45 or below.",
      presetPatch: { view: "depth", loopContractionFactor: 0.76, haltThreshold: 0.05 },
      bridgePages: [
        {
          id: "bridge-4",
          kicker: "Recurrent Depth",
          title: "Banach Fixed-Point Contraction",
          body: "Steps 1 to 3 added visible reasoning tokens; here we loop inside hidden-state space instead. Rather than stacking distinct physical layers, a recurrent transformer passes its state repeatedly through one shared block: $h_{t+1} = \\gamma R_{\\theta} h_t + (1 - \\gamma) b^*$. If $\\gamma \\ge 1$, errors can diverge, whereas $0 < \\gamma < 1$ forms a **contraction mapping**. Banach's fixed-point theorem guarantees every trajectory converges uniquely to $h^*$.",
          callout: "Contractive loops ensure stable recurrent reasoning depth."
        }
      ],
      visibleControls: ["view", "loopContractionFactor", "haltThreshold"],
      visibleLayers: ["depthPhase"],
      focusHandles: ["sim-handle"],
      whyExplanation: "Because a contraction shrinks radial error by $\\gamma$ on every iteration, total distance after $t$ loops decays as $\\gamma^t$. Moving from `0.76` down to `0.45` accelerates exponential damping dramatically: $0.45^5 \\approx 0.018$, reaching equilibrium seven iterations sooner than $0.76^{12} \\approx 0.037$.",
      takeaway: "Recurrent latent loops expand reasoning depth dynamically using shared parameters.",
      goal: {
        prompt: "Switch to Adaptive Depth view and lower Loop Contraction gamma to 0.45 or below.",
        check: (sim: LabL8Sim) => sim.view === "depth" && sim.loopContractionFactor <= 0.45,
        progressText: (sim: LabL8Sim) => `Contraction gamma = ${sim.loopContractionFactor.toFixed(2)} (target <= 0.45)`
      },
      formalization: {
        label: "Contraction Mapping",
        formula: "h_{t+1} = \\gamma W h_t + (1 - \\gamma) b^*",
        citations: ["snell2024ttc"]
      },
      microCheck: {
        question: "What mathematical property guarantees convergence in looped latent depth models?",
        options: [
          "Banach fixed-point contraction mapping (0 < gamma < 1)",
          "Divergent polynomial growth",
          "Random stochastic resonance",
          "Piecewise constant step functions"
        ],
        correctIndex: 0,
        explanation: "Banach contraction ensures that repeated application of a contraction mapping converges uniquely to a fixed point."
      }
    },
    {
      id: "step-5",
      title: "Adaptive Halting via Residual Thresholds",
      body: "In the right (or bottom) panel, the purple curve plots the Euclidean **step residual** $\\|h_{t+1} - h_t\\|_2$ across loop iterations `1` to `16`, measuring how strongly the internal thought vector is still moving. The dashed orange horizontal line marks **Halt Threshold epsilon**, the stopping tolerance; computation terminates the first time the curve dips at or below that line. Starting from **Halt Threshold epsilon** $= 0.080$ (halting at step `8` for $\\gamma = 0.68$), lower **Halt Threshold epsilon** to `0.015` or below to demand tighter convergence through step `12`.",
      tryPrompt: "Lower Halt Threshold epsilon to 0.015 or below.",
      presetPatch: { view: "depth", loopContractionFactor: 0.68, haltThreshold: 0.08 },
      bridgePages: [
        {
          id: "bridge-5",
          kicker: "Dynamic Compute",
          title: "Adaptive Halting Criteria",
          body: "Step 4 showed that a stronger contraction pulls the spiral inward faster, yet a real model does not know the hidden answer $h^*$ in advance to check its true error. Instead, it watches the observable **step residual** $\\|h_{t+1} - h_t\\|_2$ between two consecutive iterations. Under a contraction mapping, small movement between successive states bounds the remaining distance to $h^*$. Easy prompts settle quickly and exit early to save FLOPs, while difficult slow-contracting queries keep looping until the residual crosses $\\epsilon$ or hits the maximum step cap.",
          callout: "Residual thresholding halts computation as soon as internal states stabilize."
        }
      ],
      visibleControls: ["view", "haltThreshold", "loopContractionFactor"],
      visibleLayers: ["depthResidual"],
      focusHandles: ["sim-handle"],
      whyExplanation: "Tightening the tolerance $\\epsilon$ lowers the dashed orange stopping line, forcing the solver to wait through extra exponential decay steps until successive updates differ by less than `0.015`. This lets practitioners trade inference latency directly against latent-state precision per query.",
      takeaway: "Adaptive residual halting optimizes test-time compute efficiency per query.",
      goal: {
        prompt: "Lower Halt Threshold epsilon to 0.015 or below in Adaptive Depth view.",
        check: (sim: LabL8Sim) => sim.view === "depth" && sim.haltThreshold <= 0.015,
        progressText: (sim: LabL8Sim) => `Halt threshold = ${sim.haltThreshold.toFixed(3)} (target <= 0.015)`
      },
      formalization: {
        label: "Halting Condition",
        formula: "\\text{Halt when } \\|h_{t+1} - h_t\\| \\le \\epsilon",
        citations: ["snell2024ttc"]
      },
      microCheck: {
        question: "When does an adaptive-depth model decide to halt its recurrent reasoning loop?",
        options: [
          "When the maximum token limit is reached",
          "When the step residual $\\|h_{t+1} - h_t\\|_2$ drops below threshold epsilon",
          "When gradient variance reaches zero",
          "When verifier accuracy exceeds 99%"
        ],
        correctIndex: 1,
        explanation: "Halting triggers automatically as soon as the latent state stabilizes below tolerance $\\epsilon$."
      }
    }
  ],

  masteryQuiz: [
    {
      id: "quiz-1",
      title: "Pass@K Scaling Form",
      kicker: "Test-Time Compute",
      question: "How does the probability of finding at least one correct solution scale with sample budget $K$ given base pass probability $p$?",
      options: [
        "Linear scaling: p * K",
        "Logarithmic scaling: ln(1 + pK)",
        "Exponential reliability: 1 - (1 - p)^K",
        "Inverse square root: 1 / sqrt(K)"
      ],
      correctIndex: 2,
      hint: "Consider the complement probability that all $K$ independent samples fail.",
      explanation: "The probability that all $K$ independent rollouts fail is $(1 - p)^K$, so at least one succeeds with $1 - (1 - p)^K$."
    },
    {
      id: "quiz-2",
      title: "ORM vs PRM",
      kicker: "Verifiers",
      question: "What is the primary architectural distinction between Outcome Reward Models (ORMs) and Process Reward Models (PRMs)?",
      options: [
        "ORMs evaluate final answers only, whereas PRMs score individual intermediate reasoning steps",
        "PRMs require no neural network while ORMs require large language models",
        "ORMs are exclusively used for reinforcement learning without verifiers",
        "PRMs operate only on single-token completions"
      ],
      correctIndex: 0,
      hint: "Think about whether supervision is applied at the end or throughout the trace.",
      explanation: "ORMs inspect only the final outcome, while PRMs provide granular supervision across intermediate proof steps."
    },
    {
      id: "quiz-3",
      title: "GRPO Advantage Calculation",
      kicker: "RLVR",
      question: "How does Group Relative Policy Optimization (GRPO) compute advantages without a separate value critic?",
      options: [
        "By setting all advantages equal to the global reward sum",
        "By normalizing rewards relative to the mean and standard deviation within each rollout group",
        "By using historical running averages across the entire dataset",
        "By eliminating advantage estimation entirely"
      ],
      correctIndex: 1,
      hint: "Look at group statistics across $G$ sampled rollouts.",
      explanation: "GRPO normalizes group rewards to zero mean and unit variance, serving as baseline-free advantage estimates."
    },
    {
      id: "quiz-4",
      title: "Contractive Latent Loops",
      kicker: "Adaptive Depth",
      question: "Why is contractive mapping ($\\gamma < 1$) important in recurrent latent depth models?",
      options: [
        "It speeds up single-token generation without recurrence",
        "It guarantees that all training data is memorized perfectly",
        "It replaces the attention mechanism with convolutions",
        "It prevents hidden states from exploding and ensures convergence to a unique fixed point"
      ],
      correctIndex: 3,
      hint: "Banach fixed-point theorem ensures unique stable attractors under contraction.",
      explanation: "Contractive updates guarantee that recurrent iterations converge stably rather than diverging or oscillating."
    },
    {
      id: "quiz-5",
      title: "Adaptive Halting Criterion",
      kicker: "Efficiency",
      question: "What halting condition determines when a looped reasoning model stops processing further recurrent steps?",
      options: [
        "Fixed maximum iteration count of exactly 100",
        "When the step-to-step hidden state residual $\\|h_{t+1} - h_t\\|_2$ drops at or below epsilon",
        "When the loss function reaches exact zero",
        "When the temperature parameter hits zero"
      ],
      correctIndex: 1,
      hint: "Check when state updates become smaller than tolerance epsilon.",
      explanation: "Adaptive depth models halt dynamically as soon as the state change residual drops below threshold $\\epsilon$."
    }
  ],

  diveDeeper: [
    {
      id: "dd-1",
      title: "DeepSeek-R1 Incentivizing Reasoning Capability via RL",
      category: "architecture",
      markdown: "DeepSeek-R1 demonstrates that large-scale reinforcement learning with verifiable rewards (RLVR) directly unlocks long-chain reasoning, self-correction, and reflection behaviors without requiring extensive human-annotated chain-of-thought demonstrations.",
      formula: "A_i = \\frac{R_i - \\mu(R)}{\\sigma(R) + \\epsilon}",
      citations: ["deepseekr1_2025"]
    },
    {
      id: "dd-2",
      title: "Scaling Test-Time Compute for LLM Reasoning",
      category: "theory",
      markdown: "Snell et al. (2024) formalize test-time compute scaling laws, analyzing trade-offs between Best-of-N outcome search, PRM tree search, and compute-optimal allocation across verification and generation budgets.",
      formula: "\\text{Pass@K} = 1 - (1 - p)^K",
      citations: ["snell2024ttc"]
    },
    {
      id: "dd-3",
      title: "Recurrent Latent Depth & Adaptive Halting Systems",
      category: "systems",
      markdown: "Adaptive computation architectures share transformer weight layers recurrently, applying contractive fixed-point iterations and residual tolerance checks to allocate variable FLOP budgets dynamically per query.",
      formula: "\\|h_{t+1} - h_t\\| \\le \\epsilon",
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
