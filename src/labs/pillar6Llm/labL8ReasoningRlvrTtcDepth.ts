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
      id: "intro-0-overview",
      kicker: "Big Picture",
      title: "Overview: Reasoning & Test-Time",
      body: "For years, making an AI smarter meant one thing: train a bigger model on more data. Reasoning models opened a second frontier: letting a model spend extra compute *thinking* at test time. In this lab, you will explore how Pass@K sampling unlocks hidden solve rates, why step-level verifiers beat final-answer grading, how GRPO trains reasoning without a value critic, and how looped-depth networks think silently in latent space.",
      callout: "Explore Pass@K test-time scaling, Outcome vs Process reward models, GRPO verifiable reinforcement learning, and contractive looped-depth fixed points.",
      camera: { scale: 1.03 }
    },
    {
      id: "intro-1",
      kicker: "Test-Time Scaling",
      title: "Unlocking Latent Capability via Pass@K Scaling",
      body: "When you answer `2 + 2`, you reply instantly, yet on a tricky proof you grab scratch paper and try several paths. Standard transformers spend the exact same compute on every token. **Test-time scaling** changes that by generating a **sample budget** $K$ of independent **rollouts** (complete reasoning attempts). If one attempt passes with **base pass probability** $p$, all $K$ tries miss together with probability $(1 - p)^K$.\n\nWith a reliable verifier to spot a valid answer, the chance that at least one try succeeds is **Pass@K** $= 1 - (1 - p)^K$. Quick gut check: at $K = 1$ you get $p$; at `p = 0.25` and `K = 16`, failure shrinks to $0.75^{16} \\approx 1\\%$, lifting reliability to `99.0%` without touching a single weight! On the left (or top) panel, the blue Pass@K curve spans $\\log_2 K$ (`1` to `64`) with an orange dot at `K = 16` and a `p` handle below; the right (or bottom) panel previews search and RLVR signals. Next, we see what happens when grading is imperfect.",
      callout: "Spending extra test-time compute scales verifiable solve rates exponentially without modifying model weights.",
      presetPatch: { view: "ttc", basePassProb: 0.25, sampleBudgetK: 16 }
    },
    {
      id: "intro-2",
      kicker: "ORM vs PRM",
      title: "Outcome Reward Models vs Step-Level Search",
      body: "Slide 1 assumed a perfect grader that effortlessly spots the right finished answer. In practice, grading is noisy, and *when* you grade makes a massive difference. The naive strategy is an **Outcome Reward Model (ORM)**: wait until all $N$ rollouts finish, then run **Best-of-N** selection by scoring only the final answer. If a proof makes a sign error on line one, the ORM wastes the rest of that rollout finishing a doomed chain.\n\nHow do we stop wasting budget on broken starts? Grade every intermediate step as you go with a **Process Reward Model (PRM)** of **verifier accuracy** $v$. Inside a 4-step beam search of width **branch factor** $W = 4$, the PRM prunes flawed prefixes right away and spends remaining compute only on promising partial proofs.\n\nLook at the upper-right (or bottom) bar chart across budgets `2` through `64` on this tough problem (`p = 0.12`): purple PRM bars pull far ahead of orange ORM bars, lifting `N = 64` success from `31.9%` to `92.7%`. The honest tradeoff is data cost, since step-by-step labels are far pricier to collect than final answers. Next, we turn verifiable checks into weight training.",
      callout: "Step-level process verification prunes flawed derivations early instead of wasting search budget on doomed chains.",
      presetPatch: { view: "ttc", basePassProb: 0.12, sampleBudgetK: 32, prmBranchFactor: 4 }
    },
    {
      id: "intro-3",
      kicker: "RLVR & GRPO",
      title: "Group Relative Policy Optimization Without Critics",
      body: "Slides 1 and 2 searched over a frozen model at inference time, yet we also want to bake stronger reasoning straight into the weights. **Reinforcement Learning with Verifiable Rewards (RLVR)** trains policies using deterministic graders like unit tests or math checkers that return crisp binary rewards $R_i \\in \\{0, 1\\}$. Because a compiler cannot be fooled by pretty prose, RLVR avoids the proxy reward hacking we saw in [Lab L.7](#lab=rlhf-ppo-boltzmann-dpo-alignment).\n\nStandard PPO trains a second full-size neural **value critic** just to estimate a baseline score for each prompt, nearly doubling GPU memory. DeepSeek-R1's **Group Relative Policy Optimization (GRPO)** drops that critic completely. For each prompt, it samples a group of $G = 8$ rollouts and grades each against the group's own average $\\mu_R$ and spread $\\sigma_R$: $A_i = (R_i - \\mu_R) / (\\sigma_R + \\epsilon)$ (the **standardized advantage**).\n\nGut check: if all 8 rollouts tie (`0/8` or `8/8`), $R_i = \\mu_R$ so $A_i = 0$ and the group gives zero gradient. When some pass and some fail, green positive bars on the lower-right panel reinforce winners while orange negative bars suppress failures. Next, we explore thinking longer without emitting extra text tokens.",
      callout: "GRPO replaces PPO's separate neural critic with group-relative reward normalization across verifiable rollouts.",
      presetPatch: { view: "ttc", basePassProb: 0.35, sampleBudgetK: 16 }
    },
    {
      id: "intro-4",
      kicker: "Recurrent Latent Depth",
      title: "Contractive Looped-Depth Fixed Points",
      body: "Slides 1 through 3 scaled reasoning by writing more visible text tokens. What if a model could think silently inside its continuous hidden vectors instead? Under **recurrent latent depth**, a hidden state $h_t$ loops repeatedly through one shared transformer block: $h_{t+1} = \\gamma R_{\\theta} h_t + (1 - \\gamma) b^*$. Here $R_{\\theta}$ rotates the latent thought vector, $b^*$ anchors the input prompt, and $\\gamma \\in (0, 1)$ is the **contraction factor**.\n\nWhy must $\\gamma$ stay strictly below `1`? Gut check: if $\\gamma \\ge 1$, every loop amplifies small errors until hidden states orbit forever or explode (a dynamical instability). When $0 < \\gamma < 1$, each pass shrinks distance to the target by $\\gamma$, forming a **contraction mapping**.\n\nBy **Banach's fixed-point theorem**, any contraction pulls every starting state smoothly inward to one unique equilibrium $h^*$. Look at the `Adaptive Depth` left (or top) phase plane right now: orange iterates spiral along the blue path straight into the stable fixed point. Next, we see how the model decides when to stop looping.",
      callout: "Keeping loop contraction strictly below 1 guarantees hidden-state trajectories converge uniquely to a stable fixed point.",
      presetPatch: { view: "depth", loopContractionFactor: 0.68, haltThreshold: 0.05 }
    },
    {
      id: "intro-5",
      kicker: "Adaptive Halting",
      title: "Dynamic Compute Allocation via Residual Thresholds",
      body: "Slide 4 showed hidden states spiraling smoothly toward a unique equilibrium $h^*$. At test time, however, the network does not know $h^*$ beforehand, so how does it know when it is close enough to stop looping? It watches the observable **step residual** $\\|h_{t+1} - h_t\\|_2$ (how far the thought vector moved on the latest pass) and halts once $\\|h_{t+1} - h_t\\|_2 \\le \\epsilon$.\n\nWhy can we trust a small step to mean small true error? Under a $\\gamma$-contraction, Banach's a posteriori bound proves $\\|h_{t+1} - h^*\\|_2 \\le \\frac{\\gamma}{1 - \\gamma} \\|h_{t+1} - h_t\\|_2$. Gut check: at $\\gamma = 0.5$, the multiplier is `1`, so true error is at most $\\epsilon$; at $\\gamma = 0.9$, the tail multiplier jumps to `9`, meaning slower contractions need tighter **halt thresholds** $\\epsilon$.\n\nLook at the purple decay curve against the dashed orange line on the right panel: easy fast-contracting queries exit early (`step 5` at `gamma = 0.45`), while hard slow queries (`gamma = 0.85`, shown now) keep refining to step `16`. This bridges pretraining scaling ([Lab L.2](#lab=chinchilla-scaling-laws-mup-emergence)) and alignment ([Lab L.7](#lab=rlhf-ppo-boltzmann-dpo-alignment)). Next, test every reasoning lever yourself.",
      callout: "Adaptive residual halting exits early on easy queries while spending deeper recurrent loops on hard ones.",
      presetPatch: { view: "depth", loopContractionFactor: 0.85, haltThreshold: 0.02 }
    }
  ],

  steps: [
    {
      id: "step-1",
      title: "Pass@K Exponential Scaling Curve",
      body: "Right now in `TTC & RLVR` view, the left panel plots **Pass@K** $= 1 - (1 - p)^K$ in blue across a $\\log_2 K$ budget axis (`1` to `64`). At the default **base pass probability** `p = 0.25` and budget `K = 8`, the orange marker sits at `90.0%` cumulative solve probability, leaving one in ten problems unsolved.\n\nA skeptic looks at `p = 0.25` and claims that without retraining the model's weights, independent test-time sampling cannot lift verifiable reliability past `99.9%` because every extra try repeats the same `75%` failure risk. Test that claim at the starting base rate `p = 0.25` by finding a verifiable sampling budget where cumulative **Pass@K** surpasses `99.9%`.",
      tryPrompt: "Falsify the fixed-weights ceiling claim in TTC & RLVR view by reaching above `99.9%` Pass@K at the default single-try solve rate.",
      presetPatch: { view: "ttc", basePassProb: 0.25, sampleBudgetK: 8 },
      visibleControls: ["basePassProb", "sampleBudgetK"],
      visibleLayers: ["passAtK"],
      focusHandles: ["sim-handle"],
      whyExplanation: "You just disproved the claim that frozen weights cap verifiable reliability. Because independent rollouts must all miss simultaneously for Pass@K to fail, joint failure shrinks geometrically as (1 - p)^K. At p = 0.25, reaching K >= 32 drives (0.75)^32 below 0.0001 and lifts Pass@K past 99.99% without changing a single parameter. The honest tradeoff is that Pass@K measures verifiable coverage; without an exact grader, majority voting can still fail if a systematic misconception is the most common mode.",
      takeaway: "Independent verifiable rollouts drive joint failure down exponentially as (1 - p)^K without changing model weights.",
      goal: {
        prompt: "Reach near-certain verifiable reliability (`Pass@K > 99.9%`) in TTC & RLVR view at the starting solve rate.",
        hint: "If each independent attempt misses with probability $1 - p = 0.75$, how small must $(0.75)^K$ get before $1 - (0.75)^K > 0.999$, and what budget $K$ achieves that?",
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
        question: "A coding model solves a hard unit-tested task with single-try probability $p = 0.10$. If you scale independent verifiable rollouts from $K = 8$ to $K = 16$ (doubling test-time compute), how does the *failure probability* $1 - \\text{Pass@K}$ change?",
        options: [
          "The failure probability drops linearly by half.",
          "The failure probability stays fixed at `90%` because model weights are frozen.",
          "The failure probability squares from $(0.9)^8 \\approx 0.430$ down to $(0.9)^{16} \\approx 0.185$, lifting Pass@K from `57.0%` to `81.5%`.",
          "The failure probability drops to zero as soon as $p \\cdot K \\ge 1.0$ (`K = 10`)."
        ],
        correctIndex: 2,
        hint: "Compare $(1 - p)^{2K}$ against $[(1 - p)^K]^2$: what algebra connects doubling $K$ to the joint failure probability?",
        explanation: "Because $(1 - p)^{2K} = [(1 - p)^K]^2$, doubling $K$ squares the joint failure rate (`0.430^2 = 0.185`), driving Pass@K from `57.0%` to `81.5%` under exact verification."
      }
    },
    {
      id: "step-2",
      title: "ORM Best-of-N vs PRM Tree Search",
      body: "In Step 1 we relied on an exact verifier at the end of each rollout. Now inspect the upper-right panel comparing compute-matched success rates between **Outcome Reward Models** (orange Best-of-N bars) and **Process Reward Models** (purple 4-step beam search bars) on a tough proof (`p = 0.15`). At moderate verifier reliability (`0.78`), PRM reaches `95.0%` vs `37.8%` for ORM at `N = 64`.\n\nAn engineer claims that once you switch to step-level PRM beam search, verifier accuracy above `0.78` barely matters because beam width `W = 4` already absorbs grading noise. Test that claim in `TTC & RLVR` view by finding a verifier-reliability regime where four-step PRM beam search surpasses `97%` at budget `64` and compare how both curves shift.",
      tryPrompt: "Test the verifier-insensitivity claim in TTC & RLVR view by reaching above `97%` PRM tree-search success at budget `64`.",
      presetPatch: { view: "ttc", basePassProb: 0.15, sampleBudgetK: 32, verifierAccuracy: 0.78, prmBranchFactor: 4 },
      bridgePages: [
        {
          id: "bridge-2",
          kicker: "Reward Granularity",
          title: "Why Step-Level Verification Wins",
          body: "In Step 1 we treated every reasoning chain as an all-or-nothing draw graded only after the final token. On multi-step proofs, an **Outcome Reward Model** spends full rollout compute finishing trajectories that broke on step one, and a noisy final judge can still select a polished-looking blunder over a rare valid proof.\n\nA **Process Reward Model** scores every intermediate step as beam search expands across **PRM Branch Factor W**, pruning broken prefixes early so surviving slots focus on valid partial chains. Notice the honest systems tradeoff: PRMs multiply sample efficiency dramatically on hard tasks, yet collecting step-level labels is far costlier than grading final answers. Next, test how verifier reliability shapes the PRM versus ORM gap.",
          callout: "Step-level PRM pruning concentrates beam slots on valid prefixes instead of spending budget on doomed trajectories."
        }
      ],
      visibleControls: ["verifierAccuracy", "prmBranchFactor", "basePassProb"],
      visibleLayers: ["prmOrm"],
      focusHandles: ["sim-handle"],
      whyExplanation: "You just observed how step-level verifier accuracy compounds across search depth. At each of the four beam-expansion stages, false positives can crowd valid partial chains out of the top-W surviving slots. Lifting verifier reliability past 0.85 sharply cuts pruning mistakes, pushing PRM@64 past 97.2% while final-answer ORM Best-of-N still lags below 50%. The honest tradeoff is the annotation cost of training high-accuracy step verifiers via human labels or Monte Carlo rollouts.",
      takeaway: "Reliable step-level verification compounds across search depth by keeping valid reasoning prefixes inside the surviving beam.",
      goal: {
        prompt: "Reach a verifier-reliability regime in TTC & RLVR view where PRM tree search exceeds `97%` success at budget `64`.",
        hint: "Across four sequential beam-pruning stages, how does a verifier's false-positive rate $(1 - v)$ affect the odds that valid prefixes survive inside the top-$W$ beam?",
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
        question: "On a 4-step proof with overall single-try pass probability $p = 0.12$, each individual step succeeds with probability $q_{\\text{step}} = p^{1/4} \\approx 0.59$. Why does this decomposition give compute-matched PRM beam search such a large advantage over ORM Best-of-N?",
        options: [
          "Because each step's `59%` solve rate means a small beam reliably finds valid partial steps at every depth and prunes errors immediately, whereas ORM must sample rare `12%` end-to-end wins without intermediate feedback.",
          "Because PRM beam search increases the base model's single-step accuracy from `59%` to `100%` by updating weights mid-search.",
          "Because ORM Best-of-N uses `4x` more verifier calls per rollout than a 4-step PRM.",
          "Because $q_{\\text{step}} = p / 4 = 0.03$, forcing ORM to run slower than PRM."
        ],
        correctIndex: 0,
        hint: "Compare the odds of getting at least one valid next step out of `W = 4` branches at `q = 0.59` (`1 - 0.41^4 = 97.2%`) against completing all four steps blindly at `p = 0.12`?",
        explanation: "Decomposing a `12%` four-step chain into four `59%` local decisions makes finding valid continuations easy at every depth (`1 - 0.41^4 = 97.2%` per branch). Pruning flawed prefixes immediately prevents wasting compute on doomed trajectories."
      }
    },
    {
      id: "step-3",
      title: "GRPO Verifiable Rewards & Advantage Bars",
      body: "Now examine the lower-right panel showing eight green and orange bars for **Group Relative Policy Optimization** (GRPO). For one prompt, the model samples $G = 8$ rollouts, grades each with deterministic RLVR checks, and standardizes them into relative advantages $A_i = (R_i - \\mu_R) / (\\sigma_R + \\epsilon)$. At `p = 0.20`, few rollouts pass, producing tall sparse green spikes over a low group mean (`0.26`).\n\nA student looks at those tall green bars and predicts that when the policy improves (`p >= 0.40`), each passing green advantage bar $A_i$ will grow *even taller* because total reward rises. Test that prediction in `TTC & RLVR` view by exploring a stronger single-attempt solve regime (`p >= 0.40`) and observing both the group mean and the height of each passing bar.",
      tryPrompt: "Test the student's advantage-height prediction in TTC & RLVR view by exploring a stronger single-attempt solve regime with a substantially higher GRPO group mean.",
      presetPatch: { view: "ttc", basePassProb: 0.20, sampleBudgetK: 16 },
      bridgePages: [
        {
          id: "bridge-3",
          kicker: "Critic Elimination",
          title: "Group Normalization in GRPO",
          body: "Steps 1 and 2 spent extra inference compute searching over a frozen model; now we move to **training** stronger reasoning weights directly. Standard PPO maintains a separate full-size neural value critic just to estimate a prompt baseline, nearly doubling GPU HBM memory.\n\n**GRPO** drops that critic cleanly: it samples $G$ rollouts per prompt, grades them with programmatic RLVR verifiers, and normalizes each score against the group's own mean and spread: $A_i = (R_i - \\mu_R) / (\\sigma_R + \\epsilon)$ (tiny $\\epsilon = 10^{-6}$ prevents divide-by-zero when all rollouts tie). Note a crucial edge case: if all $G$ rollouts fail (`0/8`) or all pass (`8/8`), advantages collapse to zero and yield no gradient. Next, test how group advantages shift as policy pass rate rises.",
          callout: "Group-relative standardization supplies a zero-centered RL baseline directly from sampled rollouts without a neural critic."
        }
      ],
      visibleControls: ["basePassProb", "sampleBudgetK"],
      visibleLayers: ["grpo"],
      focusHandles: ["sim-handle"],
      whyExplanation: "You just refuted the student's prediction about advantage height. In GRPO, advantages measure relative surprise above the group mean: A_i = (R_i - mu_R) / (sigma_R + eps). As single-try pass probability climbs past 0.40, more green passing rollouts appear and lift mu_R, which actually shrinks the per-rollout advantage (1 - mu_R)/sigma_R on each win while strengthening negative pressure on remaining failures. The honest tradeoff is that prompts near 0% or 100% pass rate produce zero-variance groups (A_i = 0) and waste rollout FLOPs unless filtered by dynamic sampling.",
      takeaway: "GRPO replaces a separate value critic with group-relative standardization, weighting rare wins heavily and tapering as group pass rate rises.",
      goal: {
        prompt: "Explore a stronger single-attempt solve regime in TTC & RLVR view where multiple passing green rollouts lift the GRPO group mean.",
        hint: "In $A_i = (R_i - \\mu_R) / (\\sigma_R + \\epsilon)$, as more of the $G = 8$ rollouts pass (`R_i = 1`), what happens to the group mean $\\mu_R$ and to the gap $(1 - \\mu_R)$?",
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
        question: "During GRPO training with group size $G = 8$ and binary verifiable rewards $R_i \\in \\{0, 1\\}$, a batch contains an extremely hard prompt (`0/8` pass) and a trivial prompt (`8/8` pass). What gradient contribution do those two prompts produce in the GRPO policy objective?",
        options: [
          "The `0/8` prompt produces massive negative advantages `-1/eps` while the `8/8` prompt produces massive positive advantages `+1/eps`.",
          "The `8/8` prompt reinforces all eight rollouts equally with $A_i = +1.0$.",
          "Both prompts trigger automatic switching back to a separate neural value critic.",
          "Both prompts yield exact zero advantages ($A_i = 0$ for every rollout because $R_i = \\mu_R$), wasting rollout compute unless filtered out by dynamic sampling."
        ],
        correctIndex: 3,
        hint: "Substitute $R_i = \\mu_R$ into $A_i = (R_i - \\mu_R) / (\\sigma_R + \\epsilon)$ when all eight binary rewards tie at `0` or all tie at `1`?",
        explanation: "When all $G$ rollouts achieve identical reward, $R_i - \\mu_R = 0$ and $\\sigma_R = 0$, giving $A_i = 0$ for every rollout. Production RLVR trainers therefore filter out `0/G` and `G/G` prompts via dynamic sampling so compute focuses on informative mixed groups."
      }
    },
    {
      id: "step-4",
      title: "Contractive Looped-Depth Trajectory",
      body: "Now inspect `Adaptive Depth` view, where a shared transformer block loops hidden states via $h_{t+1} = \\gamma R_{\\theta} h_t + (1 - \\gamma) b^*$. On the left 2D phase plane, orange iterates $h_t$ spiral along the blue path toward fixed point $h^*$ and turn green upon halting. At $\\gamma = 0.76$ and $\\epsilon = 0.05$, the spiral winds loosely through `12` loops before settling.\n\nAn engineer claims that cutting loop count more than in half (down to `5` loops or fewer) requires moving $\\gamma$ closer to `1.0` so each step retains more momentum toward $h^*$. Falsify that momentum guess in `Adaptive Depth` view by finding a contraction regime where the phase spiral halts in `5` iterations or fewer.",
      tryPrompt: "Falsify the high-gamma momentum guess in Adaptive Depth view by finding a contraction regime where the phase spiral settles in `5` iterations or fewer.",
      presetPatch: { view: "depth", loopContractionFactor: 0.76, haltThreshold: 0.05 },
      bridgePages: [
        {
          id: "bridge-4",
          kicker: "Recurrent Depth",
          title: "Banach Fixed-Point Contraction",
          body: "Steps 1 through 3 scaled reasoning by emitting more visible tokens in text space. **Recurrent latent depth** instead thinks silently inside continuous hidden vectors by looping state $h_t$ repeatedly through one weight-shared transformer block: $h_{t+1} = \\gamma R_{\\theta} h_t + (1 - \\gamma) b^*$.\n\nHere $\\gamma$ is the **contraction factor** controlling radial decay toward the prompt-anchored attractor $h^*$. If $\\gamma \\ge 1$, looping triggers a dynamical instability where activations orbit forever or blow up. When $0 < \\gamma < 1$, **Banach's fixed-point theorem** proves error decays geometrically as $\\gamma^t$ toward a unique equilibrium $h^*$. Next, test which way $\\gamma$ actually speeds convergence.",
          callout: "Strictly contractive loops (0 < gamma < 1) shrink error geometrically as gamma^t toward a unique fixed point."
        }
      ],
      visibleControls: ["view", "loopContractionFactor", "haltThreshold"],
      visibleLayers: ["depthPhase"],
      focusHandles: ["sim-handle"],
      whyExplanation: "You just refuted the high-gamma momentum intuition. Under a Banach contraction, remaining distance to the unique fixed point shrinks geometrically as gamma^t ||h_0 - h*||_2. Pushing gamma toward 1 makes gamma^t decay sluggishly, whereas lowering gamma to 0.45 or below cuts radial error more than twice as fast per pass, snapping the spiral into equilibrium in 5 loops instead of 12. The honest tradeoff is expressivity: overly strong damping collapses rapidly onto b* before deep multi-step latent reasoning can unfold.",
      takeaway: "Smaller contraction factors gamma shrink latent error faster as gamma^t, trading iterative reasoning depth for rapid convergence.",
      goal: {
        prompt: "Find a recurrent contraction regime in Adaptive Depth view where the phase spiral settles onto its fixed point in `5` iterations or fewer.",
        hint: "Since remaining radial error equals $\\gamma^t \\|h_0 - h^*\\|_2$, does a value of $\\gamma$ closer to `1` or closer to `0` make $\\gamma^t$ vanish faster?",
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
        question: "A looped transformer trains a nonlinear shared block $h_{t+1} = F_\\theta(h_t, x)$ for $T = 32$ latent steps. Why do Deep Equilibrium models apply the **Implicit Function Theorem** at the fixed point $h^*$ instead of standard backpropagation through all `32` unrolled loops?",
        options: [
          "Standard backpropagation fails whenever the Jacobian spectral radius is strictly less than `1`.",
          "Unrolling all `32` steps requires $O(T)$ activation memory to store every intermediate state, whereas implicit differentiation solves $(I - J_F^\\top)v = \\partial \\mathcal{L}/\\partial h^*$ directly at $h^*$ in $O(1)$ activation memory.",
          "The Implicit Function Theorem removes the requirement that $\\rho(\\partial F_\\theta / \\partial h^*) < 1$ for convergence.",
          "Implicit differentiation eliminates weight sharing by creating `32` independent parameter matrices."
        ],
        correctIndex: 1,
        hint: "Compare how activation memory scales with loop depth $T$ when storing every intermediate iterate versus differentiating directly through $h^* = F_\\theta(h^*, x)$?",
        explanation: "Backpropagation through time stores all $T$ intermediate hidden states ($O(T)$ memory). At a stable fixed point ($\\rho(J_F) < 1$), differentiating $h^* = F_\\theta(h^*, x)$ implicitly computes exact parameter gradients in $O(1)$ activation memory."
      }
    },
    {
      id: "step-5",
      title: "Adaptive Halting via Residual Thresholds",
      body: "In Step 4 you altered how quickly the thought vector contracts. Now focus on the right panel in `Adaptive Depth` view, where the purple curve plots the observable **step residual** $\\|h_{t+1} - h_t\\|_2$ across loops `1` to `16` against the dashed orange **halt threshold** $\\epsilon$. At $\\gamma = 0.68$ and $\\epsilon = 0.080$, the curve crosses below the dashed line early and halts at step `8`.\n\nA student wants the solver to refine through at least `12` loops for tighter latent accuracy and guesses they should *raise* $\\epsilon$ to permit deeper loops. Falsify that threshold-direction claim in `Adaptive Depth` view by finding a halting tolerance that keeps the recurrent solver refining through at least `12` iterations.",
      tryPrompt: "Falsify the higher-epsilon claim in Adaptive Depth view by finding a halting tolerance where the latent solver refines through at least `12` iterations.",
      presetPatch: { view: "depth", loopContractionFactor: 0.68, haltThreshold: 0.08 },
      bridgePages: [
        {
          id: "bridge-5",
          kicker: "Dynamic Compute",
          title: "Adaptive Halting Criteria",
          body: "Step 4 showed how contraction factor $\\gamma$ sets convergence speed, yet at inference time the network cannot see the unknown target fixed point $h^*$ to check true error directly. Instead, adaptive-depth models watch the observable **step residual** $\\|h_{t+1} - h_t\\|_2$ and halt once $\\|h_{t+1} - h_t\\|_2 \\le \\epsilon$.\n\nUnder a $\\gamma$-contraction, Banach's a posteriori bound proves $\\|h_{t+1} - h^*\\|_2 \\le \\frac{\\gamma}{1 - \\gamma} \\|h_{t+1} - h_t\\|_2$, turning an observable step difference into a rigorous error guarantee. Next, test which way $\\epsilon$ moves the stopping step on the decaying residual curve.",
          callout: "Residual thresholding converts unseen convergence error into a live stopping rule that trades latency for precision."
        }
      ],
      visibleControls: ["view", "haltThreshold", "loopContractionFactor"],
      visibleLayers: ["depthResidual"],
      focusHandles: ["sim-handle"],
      whyExplanation: "You just refuted the threshold-direction guess and calibrated the adaptive halting precision-latency dial. Because the loop terminates the first iteration the monotonically decaying residual drops at or below epsilon, lowering epsilon to 0.015 or below pushes the intersection rightward from step 8 to step 12 or beyond. By the log-linear rule T_halt = ceil(ln(eps / r_0) / ln gamma), every 10x tighter tolerance adds only a constant ln(10)/ln(1/gamma) loops. The honest systems tradeoff is batch skew: easy queries halt early while hard ones keep looping, wasting GPU FLOPs unless servers compact active batches.",
      takeaway: "Tightening the residual threshold epsilon demands smaller step changes, trading predictable logarithmic extra loops for tighter fixed-point accuracy.",
      goal: {
        prompt: "Reach a stricter convergence regime in Adaptive Depth view where the loop refines through at least `12` iterations before halting.",
        hint: "Because the solver halts the first step the decaying purple curve satisfies $\\|h_{t+1} - h_t\\|_2 \\le \\epsilon$, does moving the horizontal dashed line $\\epsilon$ higher or lower make the curve cross it later?",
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
        question: "Two prompts halt at the exact same observable step residual $\\|h_{t+1} - h_t\\|_2 = \\epsilon = 0.02$: an easy prompt with $\\gamma = 0.50$ and a hard prompt with $\\gamma = 0.90$. Using Banach's a posteriori bound $\\|h_{t+1} - h^*\\|_2 \\le \\frac{\\gamma}{1 - \\gamma} \\epsilon$, how do their worst-case true distances to $h^*$ compare?",
        options: [
          "Both have the exact same worst-case error `0.02` because they share identical $\\epsilon$.",
          "The fast prompt (`gamma = 0.50`) has larger error because it halted in fewer steps.",
          "The slow prompt (`gamma = 0.90`) allows `9x` larger hidden error (`0.18` vs `0.02`) because slow contractions inflate the geometric tail multiplier $\\gamma / (1 - \\gamma)$.",
          "Both have zero remaining error because $\\|h_{t+1} - h_t\\|_2 \\le \\epsilon$ guarantees exact convergence."
        ],
        correctIndex: 2,
        hint: "Evaluate the geometric tail multiplier $\\frac{\\gamma}{1 - \\gamma}$ at $\\gamma = 0.50$ versus $\\gamma = 0.90$?",
        explanation: "At $\\gamma = 0.50$, $\\frac{\\gamma}{1 - \\gamma} = 1$, bounding true error by `0.02`. At $\\gamma = 0.90$, $\\frac{\\gamma}{1 - \\gamma} = 9$, allowing up to `0.18` unseen error from the long geometric tail even when the latest step moved only `0.02`."
      }
    }
  ],

  masteryQuiz: [
    {
      id: "quiz-1",
      title: "Pass@K Coverage vs Verifier-Free Majority Voting",
      kicker: "Test-Time Compute",
      question: "A model achieves `Pass@32 = 96.6%` (`p = 0.10`) on an open-ended reasoning task where no exact unit test or proof checker exists. A teammate claims that taking a majority vote over `32` independent rollouts will automatically recover `96.6%` accuracy. What is the flaw in their claim?",
      options: [
        "Majority voting fails because `Pass@32` requires `32` separate model checkpoints.",
        "Pass@K measures *coverage* (finding at least one valid trace given an exact verifier), whereas majority voting without a verifier amplifies whichever answer is most frequent, even if a systematic misconception beats the `10%` correct mode.",
        "Independent rollouts cannot be generated at `K = 32` without updating model weights.",
        "Pass@32 equals `0.10 * 32 = 320%`, which exceeds valid probability bounds."
      ],
      correctIndex: 1,
      hint: "What happens to majority vote when the correct answer appears `10%` of the time while a single plausible wrong answer appears `40%` of the time?",
      explanation: "Pass@K assumes an oracle verifier can pick the valid trace out of $K$ candidates. Without a verifier, self-consistency (majority vote) only boosts accuracy when the true answer is already the plurality mode; otherwise scaling $K$ sharpens confidence in the wrong answer."
    },
    {
      id: "quiz-2",
      title: "Automated PRM Supervision Without Human Step Labels",
      kicker: "Verifiers",
      question: "PRM beam search dramatically outperforms ORM Best-of-N on hard proofs, yet hiring experts to label every intermediate reasoning step is prohibitively expensive. How do modern RLVR pipelines automate step-level PRM label generation using only a final-answer verifier?",
      options: [
        "By rolling out $M$ Monte Carlo completions from each intermediate prefix $s_{1:t}$ and labeling that step with the empirical fraction that reach a verifiable final answer.",
        "By copying the final ORM score verbatim onto every step with zero rollouts.",
        "By assigning every step a random uniform score and relying on beam width $W$ to average out errors.",
        "By replacing the 4-step proof with a 1-step greedy decode."
      ],
      correctIndex: 0,
      hint: "If you can only check final answers programmatically, how can sampling multiple continuations from a partial prefix $s_{1:t}$ estimate whether that prefix is still on a valid path?",
      explanation: "Monte Carlo rollout estimation estimates a prefix's value $\\hat{v}(s_{1:t}) = \\frac{1}{M} \\sum_m \\mathbb{1}\\{\\text{Verify}(s_{1:t} \\oplus c^{(m)}) = 1\\}$, converting cheap final-answer unit tests or math checkers into dense step-level PRM supervision."
    },
    {
      id: "quiz-3",
      title: "Why RLVR Resists Goodhart Hacking (and Its Remaining Loophole)",
      kicker: "RLVR",
      question: "Comparing [Lab L.7](#lab=rlhf-ppo-boltzmann-dpo-alignment) (learned RM-RLHF) against RLVR with GRPO, why does RLVR resist verbosity/sycophancy reward hacking far better, and what failure mode must engineers still guard against?",
      options: [
        "RLVR eliminates KL regularization completely, which makes reward hacking mathematically impossible.",
        "RLVR replaces human-like preference scores with exact executable graders (unit tests or proof kernels) that ignore verbose fluff, though models can still exploit weak test suites by hardcoding visible test cases unless held-out tests are enforced.",
        "RLVR guarantees zero variance across every GRPO group, eliminating gradient noise.",
        "RLVR trains a `10x` larger neural reward model to eliminate all proxy blind spots."
      ],
      correctIndex: 1,
      hint: "Does a compiler care about polite filler, and what can an RL policy still exploit if the grading test suite only checks two hard-coded examples?",
      explanation: "Deterministic verifiers eliminate learned-proxy blind spots like sycophancy and fluff, yet RL will still exploit specification loopholes (like hardcoding exposed test inputs) if the verifier suite lacks held-out edge cases."
    },
    {
      id: "quiz-4",
      title: "Looped Transformer Memory and Serving Roofline Link",
      kicker: "Adaptive Depth",
      question: "Connecting [Lab L.6](#lab=llm-serving-paged-kv-speculative-peft-ptq) to recurrent latent depth, why can looping one shared transformer block $T = 8$ times improve hardware efficiency during memory-bound single-user decoding compared to an unrolled 8-layer stack with distinct weights?",
      options: [
        "Looping eliminates self-attention so KV cache size becomes zero.",
        "Looping forces the contraction factor $\\gamma$ above `1.0`, doubling HBM bandwidth.",
        "Unrolled 8-layer stacks cannot run in `BF16` precision on tensor cores.",
        "Looping stores `8x` fewer block weights in HBM and keeps that shared block hot in fast on-chip SRAM/L2 cache across recurrent iterations, easing the HBM bandwidth bottleneck."
      ],
      correctIndex: 3,
      hint: "In batch-1 memory-bound decoding, what happens to HBM weight-streaming traffic when `8` layers reuse the exact same weight tensor versus loading `8` distinct weight matrices?",
      explanation: "A weight-shared looped block stores $1/T$ the weights and can reside in fast on-chip cache across recurrent steps instead of streaming fresh distinct layers from HBM every iteration, decoupling effective depth from parameter HBM footprint."
    },
    {
      id: "quiz-5",
      title: "Log-Linear Iteration Cost of Tightening Halt Tolerance",
      kicker: "Efficiency",
      question: "In an adaptive-depth contraction with $\\gamma = 0.50$, the step residual decays as $\\|h_{t+1} - h_t\\|_2 = (0.50)^t r_0$. If you tighten the halting tolerance $\\epsilon$ by a factor of `16x` (from `0.08` down to `0.005`), how many *additional* recurrent loops are needed?",
      options: [
        "`16` additional loops, because iteration count scales linearly with $1/\\epsilon$.",
        "`16x` more total loops, multiplying latency by sixteen.",
        "Only `4` additional loops, because each pass halves the residual and $T_{\\text{halt}}(\\epsilon) = \\lceil \\ln(\\epsilon / r_0) / \\ln \\gamma \\rceil$ grows logarithmically with $1/\\epsilon$ (`log2(16) = 4`).",
        "`0` additional loops, because tightening $\\epsilon$ makes the model halt earlier."
      ],
      correctIndex: 2,
      hint: "How many times must you multiply by $\\gamma = 0.50$ to shrink a residual by a factor of `16`?",
      explanation: "Because residuals shrink geometrically by `0.50` per loop, $(0.50)^4 = 1/16$. Tightening $\\epsilon$ by `16x` therefore adds only `4` extra loops, giving predictable logarithmic compute scaling for exponential precision gains."
    }
  ],

  diveDeeper: [
    {
      id: "dd-intro-1",
      slideIds: ["intro-0-overview", "intro-1"],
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
