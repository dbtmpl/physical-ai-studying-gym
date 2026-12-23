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

function toSimParams(params: LabParams): LabL8Sim {
  const viewRaw = String(params.view ?? "ttc");
  const view: "ttc" | "depth" = viewRaw === "depth" ? "depth" : "ttc";
  const basePassProb = clamp(Number(params.basePassProb ?? 0.25), 0.02, 0.95);
  const sampleBudgetK = clamp(Math.round(Number(params.sampleBudgetK ?? 16)), 1, 64);
  const verifierAccuracy = clamp(Number(params.verifierAccuracy ?? 0.78), 0.50, 0.99);
  const prmBranchFactor = clamp(Math.round(Number(params.prmBranchFactor ?? 4)), 2, 8);
  const loopContractionFactor = clamp(Number(params.loopContractionFactor ?? 0.68), 0.20, 0.98);
  const haltThreshold = clamp(Number(params.haltThreshold ?? 0.05), 0.005, 0.30);

  const lastParamsKey = `${view}|${basePassProb.toFixed(3)}|${sampleBudgetK}|${verifierAccuracy.toFixed(3)}|${prmBranchFactor}|${loopContractionFactor.toFixed(3)}|${haltThreshold.toFixed(3)}`;

  return {
    view,
    basePassProb,
    sampleBudgetK,
    verifierAccuracy,
    prmBranchFactor,
    loopContractionFactor,
    haltThreshold,
    lastParamsKey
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
      body: "When single-turn model accuracy is low, generating $K$ independent reasoning rollouts and verifying the final answer unlocks exponential reliability gains. The probability of at least one correct solution follows $1 - (1 - p)^K$, turning hard mathematical reasoning into tractable search.",
      callout: "Pass@K scales reliability exponentially with test-time compute budgets.",
      presetPatch: { view: "ttc", basePassProb: 0.25, sampleBudgetK: 16 }
    },
    {
      id: "intro-2",
      kicker: "ORM vs PRM",
      title: "Outcome Reward Models vs Step-Level Search",
      body: "Outcome Reward Models (ORMs) score complete reasoning trajectories, while Process Reward Models (PRMs) evaluate individual reasoning steps. PRM tree search prunes dead ends early, achieving much higher success rates under compute-matched search budgets.",
      callout: "Step-level verification avoids squandering search budget on doomed trajectories.",
      presetPatch: { view: "ttc", basePassProb: 0.12, sampleBudgetK: 32, prmBranchFactor: 4 }
    },
    {
      id: "intro-3",
      kicker: "RLVR & GRPO",
      title: "Group Relative Policy Optimization Without Critics",
      body: "Reinforcement Learning with Verifiable Rewards (RLVR) leverages programmatic verifiers (such as unit tests or math answer checkers) instead of neural reward models. DeepSeek-R1 style GRPO normalizes rewards within groups of rollouts to eliminate the memory-heavy value critic entirely.",
      callout: "GRPO computes group-relative advantages without maintaining a separate critic model.",
      presetPatch: { view: "ttc", basePassProb: 0.35, sampleBudgetK: 16 }
    },
    {
      id: "intro-4",
      kicker: "Recurrent Latent Depth",
      title: "Contractive Looped-Depth Fixed Points",
      body: "Rather than fixing a rigid transformer depth, reasoning models can loop hidden states recurrently through shared layers. Banach fixed-point contraction ensures trajectories converge smoothly toward a stable reasoning state.",
      callout: "Looped residual updates contract state trajectories toward fixed-point solutions.",
      presetPatch: { view: "depth", loopContractionFactor: 0.68, haltThreshold: 0.05 }
    },
    {
      id: "intro-5",
      kicker: "Adaptive Halting",
      title: "Dynamic Compute Allocation via Residual Thresholds",
      body: "Adaptive computation allows simple queries to halt after few recurrent loops while difficult problems spend deeper compute. Halting occurs automatically as soon as the latent state residual $\\|h_{t+1} - h_t\\| \\le \\epsilon$. Reference [Lab L.7](#lab=rlhf-ppo-boltzmann-dpo-alignment) and [Lab L.2](#lab=chinchilla-scaling-laws-mup-emergence).",
      callout: "Adaptive halting terminates loops when step residuals drop below epsilon.",
      presetPatch: { view: "depth", loopContractionFactor: 0.85, haltThreshold: 0.02 }
    }
  ],

  steps: [
    {
      id: "step-1",
      title: "Pass@K Exponential Scaling Curve",
      body: "In the left panel, the blue curve illustrates Pass@K probability $1 - (1 - p)^K$ as sample budget $K$ grows from 1 to 64. Notice how even with a modest base pass probability $p = 0.25$, scaling $K$ to 16 or 32 drives cumulative success past 95%. Try raising sampleBudgetK to 32 or higher.",
      tryPrompt: "Raise Sample Budget K to 32 or higher in TTC view.",
      presetPatch: { view: "ttc", basePassProb: 0.25, sampleBudgetK: 8 },
      visibleControls: ["basePassProb", "sampleBudgetK"],
      visibleLayers: ["passAtK"],
      focusHandles: ["sim-handle"],
      whyExplanation: "Independent sampling trials compound success probability exponentially, bypassing the limits of single-pass generation.",
      takeaway: "Test-time compute scaling unlocks higher accuracy without changing model weights.",
      goal: {
        prompt: "Raise sampleBudgetK to 32 or higher in TTC view.",
        check: (sim: LabL8Sim) => sim.view === "ttc" && sim.sampleBudgetK >= 32,
        progressText: (sim: LabL8Sim) => `K = ${sim.sampleBudgetK} (target >= 32)`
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
          "It approaches 1.0 as $1 - (1 - p)^K$",
          "It oscillates indefinitely"
        ],
        correctIndex: 2,
        explanation: "Each independent sample provides an additional chance to hit the correct solution, driving cumulative success toward 1."
      }
    },
    {
      id: "step-2",
      title: "ORM Best-of-N vs PRM Tree Search",
      body: "The right panel compares compute-matched success rates between Outcome Reward Models (Best-of-N) and Process Reward Models (4-step tree search). PRMs evaluate intermediate reasoning steps, pruning dead ends early and outperforming ORMs under identical compute budgets.",
      tryPrompt: "Set Verifier Accuracy to 0.85 or higher to see PRM tree search advantage.",
      presetPatch: { view: "ttc", basePassProb: 0.15, sampleBudgetK: 32, verifierAccuracy: 0.78, prmBranchFactor: 4 },
      bridgePages: [
        {
          id: "bridge-2",
          kicker: "Reward Granularity",
          title: "Why Step-Level Verification Wins",
          body: "Scoring only final answers (ORM) penalizes correct reasoning paths that stumble on minor arithmetic errors, whereas PRMs catch mistakes early.",
          callout: "PRM tree search dominates ORM Best-of-N on multi-step reasoning tasks."
        }
      ],
      visibleControls: ["verifierAccuracy", "prmBranchFactor", "basePassProb"],
      visibleLayers: ["prmOrm"],
      focusHandles: ["sim-handle"],
      whyExplanation: "Process reward models guide search trees effectively by providing dense feedback at every intermediate reasoning step.",
      takeaway: "Step-level verification drastically improves search sample efficiency on complex problems.",
      goal: {
        prompt: "Raise verifierAccuracy to 0.85 or higher in TTC view.",
        check: (sim: LabL8Sim) => sim.view === "ttc" && sim.verifierAccuracy >= 0.85,
        progressText: (sim: LabL8Sim) => `verifierAccuracy = ${sim.verifierAccuracy.toFixed(2)} (target >= 0.85)`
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
      body: "Lower down in the TTC view, eight horizontal bars depict Group Relative Policy Optimization (GRPO) rollout rewards normalized to zero mean and unit variance. Because rewards come from deterministic verifiers (RLVR), GRPO eliminates the value critic entirely.",
      tryPrompt: "Adjust Base Pass Prob to 0.40 or higher to see how group advantage bars shift.",
      presetPatch: { view: "ttc", basePassProb: 0.20, sampleBudgetK: 16 },
      bridgePages: [
        {
          id: "bridge-3",
          kicker: "Critic Elimination",
          title: "Group Normalization in GRPO",
          body: "GRPO samples a group of outputs for each prompt, evaluates them with binary verifiers, and normalizes scores across the group to derive policy gradients.",
          callout: "Group-relative normalization replaces the separate critic neural network."
        }
      ],
      visibleControls: ["basePassProb", "sampleBudgetK"],
      visibleLayers: ["grpo"],
      focusHandles: ["sim-handle"],
      whyExplanation: "Normalizing rewards across a rollout group centers advantages around zero without requiring an auxiliary value network.",
      takeaway: "RLVR with GRPO scales reinforcement learning efficiently for frontier reasoning models.",
      goal: {
        prompt: "Set basePassProb to 0.40 or higher in TTC view.",
        check: (sim: LabL8Sim) => sim.view === "ttc" && sim.basePassProb >= 0.40,
        progressText: (sim: LabL8Sim) => `basePassProb = ${sim.basePassProb.toFixed(2)} (target >= 0.40)`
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
      body: "Switch to the Adaptive Depth view to inspect recurrent latent depth. The left phase plot shows hidden states spiraling contractively toward the fixed-point attractor $b^*$. Try reducing the contraction factor gamma to $0.45$ to see faster convergence.",
      tryPrompt: "Switch to Adaptive Depth view and lower Loop Contraction to 0.45 or below.",
      presetPatch: { view: "depth", loopContractionFactor: 0.76, haltThreshold: 0.05 },
      bridgePages: [
        {
          id: "bridge-4",
          kicker: "Recurrent Depth",
          title: "Banach Fixed-Point Contraction",
          body: "Iterative application of contractive transformations guarantees convergence to a unique fixed-point hidden representation.",
          callout: "Contractive loops ensure stable recurrent reasoning depth."
        }
      ],
      visibleControls: ["loopContractionFactor", "haltThreshold"],
      visibleLayers: ["depthPhase"],
      focusHandles: ["sim-handle"],
      whyExplanation: "Stronger contraction rates pull trajectory states toward the fixed-point attractor in fewer iterations.",
      takeaway: "Recurrent latent loops expand reasoning depth dynamically using shared parameters.",
      goal: {
        prompt: "Switch to Adaptive Depth view and lower loopContractionFactor to 0.45 or below.",
        check: (sim: LabL8Sim) => sim.view === "depth" && sim.loopContractionFactor <= 0.45,
        progressText: (sim: LabL8Sim) => `contraction = ${sim.loopContractionFactor.toFixed(2)} (target <= 0.45)`
      },
      formalization: {
        label: "Contraction Mapping",
        formula: "h_{t+1} = \\gamma W h_t + (1 - \\gamma) b^*",
        citations: ["snell2024ttc"]
      },
      microCheck: {
        question: "What mathematical property guarantees convergence in looped latent depth models?",
        options: [
          "Banach fixed-point contraction mapping ($0 < \\gamma < 1$)",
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
      body: "The right panel in the Adaptive Depth view tracks step residuals $\\|h_{t+1} - h_t\\|$ across iterations. When the residual drops below the halt threshold $\\epsilon$, the model halts computation automatically. Try lowering Halt Threshold to $0.015$ to require deeper reasoning loops.",
      tryPrompt: "Lower Halt Threshold epsilon to 0.015 or below.",
      presetPatch: { view: "depth", loopContractionFactor: 0.68, haltThreshold: 0.08 },
      bridgePages: [
        {
          id: "bridge-5",
          kicker: "Dynamic Compute",
          title: "Adaptive Halting Criteria",
          body: "Dynamic computation allocates FLOPs adaptively based on query difficulty by halting when state changes become negligible.",
          callout: "Residual thresholding halts computation as soon as internal states stabilize."
        }
      ],
      visibleControls: ["haltThreshold", "loopContractionFactor"],
      visibleLayers: ["depthResidual"],
      focusHandles: ["sim-handle"],
      whyExplanation: "Monitoring step-by-step state change residuals allows models to expend extra compute only when reasoning hasn't stabilized.",
      takeaway: "Adaptive residual halting optimizes test-time compute efficiency per query.",
      goal: {
        prompt: "Lower haltThreshold to 0.015 or below in Adaptive Depth view.",
        check: (sim: LabL8Sim) => sim.view === "depth" && sim.haltThreshold <= 0.015,
        progressText: (sim: LabL8Sim) => `haltThreshold = ${sim.haltThreshold.toFixed(3)} (target <= 0.015)`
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
          "When the step residual $\\|h_{t+1} - h_t\\|$ drops below threshold $\\epsilon$",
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
        "Linear scaling: $p \\cdot K$",
        "Logarithmic scaling: $\\ln(1 + pK)$",
        "Exponential reliability: $1 - (1 - p)^K$",
        "Inverse square root: $1/\\sqrt{K}$"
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
        "It prevents hidden states from exploding or failing to converge to a stable fixed point",
        "It speeds up single-token generation without recurrence",
        "It guarantees that all training data is memorized perfectly",
        "It replaces the attention mechanism with convolutions"
      ],
      correctIndex: 0,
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
        "When the step-to-step hidden state residual $\\|h_{t+1} - h_t\\|$ satisfies $\\le \\epsilon$",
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
    return [
      {
        id: "sim-handle",
        x: panels.left.x + panels.left.w * 0.5,
        y: panels.left.y + panels.left.h - 20,
        radius: 10,
        label: `p: ${state.sim.basePassProb.toFixed(2)}`
      }
    ];
  },

  onDrag: (handleId: string, pointer: PointerCtx, sim: LabL8Sim) => {
    if (handleId === "sim-handle") {
      sim.basePassProb = clamp(sim.basePassProb + pointer.dx * 0.002, 0.02, 0.95);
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

    if (sim.view === "ttc") {
      const left = drawPanelFrame(ctx, panels.left.x, panels.left.y, panels.left.w, panels.left.h, "Pass@K Test-Time Scaling", undefined, PALETTE.blue);
      const right = drawPanelFrame(ctx, panels.right.x, panels.right.y, panels.right.w, panels.right.h, "ORM vs PRM & GRPO Rewards", undefined, PALETTE.purple);
      const isCompact = left.w < 260 || left.h < 220;

      // Left panel: Pass@K curve
      ctx.save();
      const lx = left.x + 16;
      const lw = Math.max(80, left.w - 32);
      let ly = left.y + (isCompact ? 20 : 28);
      const lh = Math.max(48, left.h - (isCompact ? 86 : 104));

      ctx.textAlign = "left";
      ctx.textBaseline = "alphabetic";
      ctx.fillStyle = PALETTE.ink;
      ctx.font = isCompact ? "bold 10px sans-serif" : "bold 11px sans-serif";
      ctx.fillText(`Pass@K Curve (p = ${sim.basePassProb.toFixed(2)})`, lx, ly);
      ly += isCompact ? 16 : 22;

      // Draw curve coordinate box
      const chartX = lx;
      const chartY = ly;
      const chartW = lw;
      const chartH = lh - 16;

      ctx.fillStyle = "#f8fafc";
      ctx.strokeStyle = PALETTE.line;
      ctx.lineWidth = 1;
      ctx.fillRect(chartX, chartY, chartW, chartH);
      ctx.strokeRect(chartX, chartY, chartW, chartH);

      // Grid lines
      ctx.strokeStyle = "#e2e8f0";
      ctx.lineWidth = 1;
      for (let i = 1; i <= 3; i++) {
        const gy = chartY + (chartH * i) / 4;
        ctx.beginPath();
        ctx.moveTo(chartX, gy);
        ctx.lineTo(chartX + chartW, gy);
        ctx.stroke();
      }

      // Plot Pass@K polyline
      ctx.strokeStyle = PALETTE.blue;
      ctx.lineWidth = 2.5;
      ctx.beginPath();
      res.passAtKCurve.forEach((pt, idx) => {
        const px = chartX + (idx / (res.passAtKCurve.length - 1)) * chartW;
        const py = chartY + chartH - pt.passAtK * chartH;
        if (idx === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      });
      ctx.stroke();

      // Highlight current sampleBudgetK point
      const curIdx = res.kValues.indexOf(sim.sampleBudgetK);
      if (curIdx >= 0) {
        const cx = chartX + (curIdx / (res.kValues.length - 1)) * chartW;
        const cy = chartY + chartH - res.passAtKCurve[curIdx].passAtK * chartH;
        ctx.fillStyle = PALETTE.orange;
        ctx.beginPath();
        ctx.arc(cx, cy, 5, 0, Math.PI * 2);
        ctx.fill();
        ctx.strokeStyle = "#ffffff";
        ctx.lineWidth = 1.5;
        ctx.stroke();
      }

      // Axis labels
      ctx.fillStyle = PALETTE.sub;
      ctx.font = "9px sans-serif";
      ctx.textAlign = "left";
      ctx.textBaseline = "alphabetic";
      ctx.fillText("K=1", chartX, chartY + chartH + 12);
      ctx.textAlign = "right";
      ctx.textBaseline = "alphabetic";
      ctx.fillText("K=64", chartX + chartW, chartY + chartH + 12);
      ctx.textAlign = "left";
      ctx.textBaseline = "alphabetic";
      ctx.fillText(`Pass@K (Current K=${sim.sampleBudgetK}): ${(res.currentPassAtK * 100).toFixed(1)}%`, chartX, chartY + chartH + 26);
      ctx.restore();

      // Right panel: ORM vs PRM & GRPO advantages
      ctx.save();
      const rx = right.x + 14;
      const rw = Math.max(80, right.w - 28);
      let ry = right.y + (isCompact ? 16 : 22);

      ctx.textAlign = "left";
      ctx.textBaseline = "alphabetic";
      ctx.fillStyle = PALETTE.ink;
      ctx.font = isCompact ? "bold 10px sans-serif" : "bold 11px sans-serif";
      ctx.fillText("Compute-Matched ORM vs PRM Search", rx, ry);
      ry += isCompact ? 14 : 18;

      const barRowH = isCompact ? 10 : 11;
      const budgets = res.computeBudgets;
      budgets.forEach((b, i) => {
        if (ry + barRowH > right.y + right.h - 90) return;
        const ormV = res.ormBestOfN[i];
        const prmV = res.prmTreeSearch[i];

        ctx.fillStyle = PALETTE.sub;
        ctx.font = "9px sans-serif";
        ctx.textAlign = "left";
        ctx.textBaseline = "alphabetic";
        ctx.fillText(`N=${b}`, rx, ry + 9);

        const bx = rx + 30;
        const bMaxW = Math.max(50, rw - 35);
        ctx.fillStyle = PALETTE.soft;
        ctx.fillRect(bx, ry + 1, bMaxW, barRowH - 2);

        // ORM bar (orange)
        ctx.fillStyle = PALETTE.orange;
        ctx.fillRect(bx, ry + 1, bMaxW * ormFSafe(ormV), (barRowH - 2) * 0.45);
        // PRM bar (purple)
        ctx.fillStyle = PALETTE.purple;
        ctx.fillRect(bx, ry + 1 + (barRowH - 2) * 0.5, bMaxW * ormFSafe(prmV), (barRowH - 2) * 0.45);

        ry += barRowH + 3;
      });

      ctx.font = "8.5px sans-serif";
      ctx.fillStyle = PALETTE.orange;
      ctx.fillText("ORM", rx, ry + 7);
      ctx.fillStyle = PALETTE.purple;
      ctx.fillText("PRM", rx + 34, ry + 7);
      ry += 24;

      if (ry + 50 <= right.y + right.h - 6) {
        ctx.fillStyle = PALETTE.ink;
        ctx.font = isCompact ? "bold 10px sans-serif" : "bold 11px sans-serif";
        ctx.textAlign = "left";
        ctx.textBaseline = "alphabetic";
        ctx.fillText("GRPO Normalized Advantages (G=8)", rx, ry);
        ry += 14;

        const advW = Math.max(60, rw - 10);
        const advBarW = advW / res.grpoAdvantages.length;
        res.grpoAdvantages.forEach((adv, i) => {
          const ax = rx + i * advBarW;
          const normAdv = clamp((adv + 2) / 4, 0, 1);
          ctx.fillStyle = adv >= 0 ? PALETTE.green : PALETTE.orange;
          const ah = Math.max(4, normAdv * 22);
          ctx.fillRect(ax + 1, ry + 26 - ah, advBarW - 2, ah);
        });

        ctx.fillStyle = PALETTE.sub;
        ctx.font = "9px sans-serif";
        ctx.textAlign = "left";
        ctx.textBaseline = "alphabetic";
        ctx.fillText(`GRPO Mean: ${res.grpoMean.toFixed(2)} | Std: ${res.grpoStd.toFixed(2)}`, rx, ry + 40);
      }

      ctx.restore();
    } else {
      const left = drawPanelFrame(ctx, panels.left.x, panels.left.y, panels.left.w, panels.left.h, `Looped Phase Trajectory (gamma=${sim.loopContractionFactor.toFixed(2)})`, undefined, PALETTE.blue);
      const right = drawPanelFrame(ctx, panels.right.x, panels.right.y, panels.right.w, panels.right.h, `Adaptive Halting (epsilon=${sim.haltThreshold.toFixed(3)})`, undefined, PALETTE.purple);
      const isCompact = left.w < 260 || left.h < 220;

      // Left panel: 2D contractive fixed point spiral trajectory
      ctx.save();
      const cx = left.x + left.w * 0.5;
      const cy = left.y + left.h * 0.5 + 8;
      const scaleR = Math.min(left.w * 0.38, left.h * 0.38);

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
        const px = cx + pt.x * scaleR * 1.2;
        const py = cy + pt.y * scaleR * 1.2;
        if (idx === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      });
      ctx.stroke();

      // Draw points along trajectory
      res.loopTrajectory.forEach((pt, idx) => {
        const px = cx + pt.x * scaleR * 1.2;
        const py = cy + pt.y * scaleR * 1.2;
        ctx.fillStyle = idx === res.haltStep ? PALETTE.green : PALETTE.orange;
        ctx.beginPath();
        ctx.arc(px, py, idx === res.haltStep ? 5 : 3, 0, Math.PI * 2);
        ctx.fill();
      });

      ctx.fillStyle = PALETTE.sub;
      ctx.font = isCompact ? "9px sans-serif" : "10px sans-serif";
      ctx.textAlign = "center";
      ctx.textBaseline = "alphabetic";
      ctx.fillText(`Attractor b* | Halts at step ${res.haltStep}`, cx, left.y + left.h - 42);
      ctx.textAlign = "left";
      ctx.restore();

      // Right panel: Residual vs haltThreshold
      ctx.save();
      const rx = right.x + 16;
      const rw = Math.max(80, right.w - 32);
      let ry = right.y + (isCompact ? 20 : 28);
      const rh = Math.max(48, right.h - (isCompact ? 72 : 90));

      ctx.textAlign = "left";
      ctx.textBaseline = "alphabetic";
      ctx.fillStyle = PALETTE.ink;
      ctx.font = isCompact ? "bold 10px sans-serif" : "bold 11px sans-serif";
      ctx.fillText(`State Residual ||h_{t+1} - h_t|| vs epsilon`, rx, ry);
      ry += isCompact ? 16 : 22;

      const chartX = rx;
      const chartY = ry;
      const chartW = rw;
      const chartH = rh - 16;

      ctx.fillStyle = "#f8fafc";
      ctx.strokeStyle = PALETTE.line;
      ctx.lineWidth = 1;
      ctx.fillRect(chartX, chartY, chartW, chartH);
      ctx.strokeRect(chartX, chartY, chartW, chartH);

      // Plot residuals
      ctx.strokeStyle = PALETTE.purple;
      ctx.lineWidth = 2.2;
      ctx.beginPath();
      res.loopTrajectory.forEach((pt, idx) => {
        if (idx === 0) return;
        const px = chartX + ((idx - 1) / (res.loopTrajectory.length - 2)) * chartW;
        const normRes = clamp(pt.residual / 0.5, 0, 1);
        const py = chartY + chartH - normRes * chartH;
        if (idx === 1) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      });
      ctx.stroke();

      // Draw haltThreshold line
      const normEps = clamp(sim.haltThreshold / 0.5, 0, 1);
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
      ctx.font = "9px sans-serif";
      ctx.textAlign = "left";
      ctx.textBaseline = "alphabetic";
      ctx.fillText(
        isCompact ? `eps=${sim.haltThreshold.toFixed(3)}` : `Halt Threshold epsilon = ${sim.haltThreshold.toFixed(3)}`,
        chartX,
        chartY + chartH + 12
      );
      ctx.textAlign = "right";
      ctx.textBaseline = "alphabetic";
      ctx.fillText(isCompact ? `Step ${res.haltStep}` : `Halts at Step ${res.haltStep}`, chartX + chartW, chartY + chartH + 12);
      ctx.textAlign = "left";

      ctx.restore();
    }

    const handles = labL8ReasoningRlvrTtcDepth.getHandles
      ? labL8ReasoningRlvrTtcDepth.getHandles(safe, state)
      : [];
    for (const h of handles) {
      drawDragHandle(ctx, h, { hovered: isHandleFocused(state, h.id) || state.hoveredHandle === h.id });
    }
  },

  Inspector: LabL8Inspector
};

function ormFSafe(v: number): number {
  return clamp(v, 0, 1);
}
