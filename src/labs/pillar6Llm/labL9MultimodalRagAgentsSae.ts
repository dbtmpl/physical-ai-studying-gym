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
  computeMultimodalRagAgentsAndSae,
  type MultimodalRagAgentSaeParams,
  type SaeCurvePoint,
  type AgentCurveStep
} from "../../sim/llmAlignmentReasoningCore";
import type {
  ControlDef,
  DragHandle,
  HudMetric,
  LabDefinition,
  LabInspectorProps,
  LabParams,
  LabRenderState,
  PointerCtx,
  SafeRect
} from "../../types/lab";

export interface LabL9Sim extends MultimodalRagAgentSaeParams {
  view: "sae" | "rag_agent";
  lastParamsKey: string;
}

const DEFAULT_PARAMS: LabParams = {
  view: "sae",
  saeL1Lambda: 0.18,
  ragTopK: 4,
  distractorNoise: 0.35,
  stepReliability: 0.85,
  toolVerifyProb: 0.80,
  horizonH: 6,
  imageRes: 224,
  patchSize: 16
};

const LAB_CONTROLS: ControlDef[] = [
  { kind: "segment", key: "view", label: "View Mode", options: [{ value: "sae", label: "SAE & Superposition" }, { value: "rag_agent", label: "RAG & Agents" }] },
  { kind: "slider", key: "saeL1Lambda", label: "SAE L1 Lambda", min: 0.0, max: 0.8, step: 0.02, visibleWhen: (p) => p.view === "sae" },
  { kind: "slider", key: "ragTopK", label: "RAG Top-K", min: 1, max: 12, step: 1, visibleWhen: (p) => p.view === "rag_agent" },
  { kind: "slider", key: "distractorNoise", label: "Distractor Noise", min: 0.0, max: 1.2, step: 0.05, visibleWhen: (p) => p.view === "rag_agent" },
  { kind: "slider", key: "stepReliability", label: "Step Reliability", min: 0.40, max: 0.99, step: 0.01, visibleWhen: (p) => p.view === "rag_agent" },
  { kind: "slider", key: "toolVerifyProb", label: "Tool Verify Prob", min: 0.0, max: 1.0, step: 0.05, visibleWhen: (p) => p.view === "rag_agent" },
  { kind: "slider", key: "horizonH", label: "Horizon H Steps", min: 1, max: 12, step: 1, visibleWhen: (p) => p.view === "rag_agent" },
  { kind: "segment", key: "imageRes", label: "Image Res", options: [{ value: "224", label: "224px" }, { value: "336", label: "336px" }, { value: "448", label: "448px" }] },
  { kind: "segment", key: "patchSize", label: "Patch Size", options: [{ value: "14", label: "14px" }, { value: "16", label: "16px" }, { value: "32", label: "32px" }] }
];

function toSimParams(params: LabParams): LabL9Sim {
  const viewRaw = String(params.view ?? "sae");
  const view: "sae" | "rag_agent" = viewRaw === "rag_agent" ? "rag_agent" : "sae";
  const saeL1Lambda = clamp(Number(params.saeL1Lambda ?? 0.18), 0.0, 0.8);
  const ragTopK = clamp(Math.round(Number(params.ragTopK ?? 4)), 1, 12);
  const distractorNoise = clamp(Number(params.distractorNoise ?? 0.35), 0.0, 1.2);
  const stepReliability = clamp(Number(params.stepReliability ?? 0.85), 0.40, 0.99);
  const toolVerifyProb = clamp(Number(params.toolVerifyProb ?? 0.80), 0.0, 1.0);
  const horizonH = clamp(Math.round(Number(params.horizonH ?? 6)), 1, 12);
  const imageRes = [112, 224, 336, 448].includes(Number(params.imageRes)) ? Number(params.imageRes) : 224;
  const patchSize = [8, 14, 16, 32].includes(Number(params.patchSize)) ? Number(params.patchSize) : 16;

  const lastParamsKey = `${view}|${saeL1Lambda.toFixed(3)}|${ragTopK}|${distractorNoise.toFixed(2)}|${stepReliability.toFixed(2)}|${toolVerifyProb.toFixed(2)}|${horizonH}|${imageRes}|${patchSize}`;
  return {
    view,
    saeL1Lambda,
    ragTopK,
    distractorNoise,
    stepReliability,
    toolVerifyProb,
    horizonH,
    imageRes,
    patchSize,
    lastParamsKey
  };
}

function syncSimWithParams(sim: LabL9Sim, params: LabParams): void {
  const next = toSimParams(params);
  if (sim.lastParamsKey !== next.lastParamsKey) {
    Object.assign(sim, next);
  }
}

const LabL9Inspector: React.FC<LabInspectorProps<LabL9Sim>> = ({ params, setParam }) => {
  const p = toSimParams(params);
  return React.createElement(
    "div",
    { style: { display: "flex", flexDirection: "column", gap: "10px", fontSize: "12px" } },
    React.createElement(
      "div",
      { style: { display: "flex", gap: "6px" } },
      [
        { key: "sae", label: "Sparse Autoencoders" },
        { key: "rag_agent", label: "RAG & Agents" }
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
    p.view === "sae"
      ? React.createElement(
          "div",
          null,
          React.createElement("label", { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } }, `SAE L1 Lambda: ${(p.saeL1Lambda ?? 0.18).toFixed(2)}`),
          React.createElement("input", {
            type: "range",
            min: 0.0,
            max: 0.8,
            step: 0.02,
            value: p.saeL1Lambda ?? 0.18,
            onChange: (e) => setParam("saeL1Lambda", parseFloat(e.target.value)),
            style: { width: "100%", accentColor: PALETTE.blue }
          })
        )
      : React.createElement(
          "div",
          { style: { display: "flex", flexDirection: "column", gap: "8px" } },
          React.createElement(
            "div",
            null,
            React.createElement("label", { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } }, `RAG Top-K Chunks: ${p.ragTopK ?? 4}`),
            React.createElement("input", {
              type: "range",
              min: 1,
              max: 12,
              step: 1,
              value: p.ragTopK ?? 4,
              onChange: (e) => setParam("ragTopK", parseInt(e.target.value, 10)),
              style: { width: "100%", accentColor: PALETTE.blue }
            })
          ),
          React.createElement(
            "div",
            null,
            React.createElement("label", { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } }, `Distractor Noise: ${(p.distractorNoise ?? 0.35).toFixed(2)}`),
            React.createElement("input", {
              type: "range",
              min: 0.0,
              max: 1.2,
              step: 0.05,
              value: p.distractorNoise ?? 0.35,
              onChange: (e) => setParam("distractorNoise", parseFloat(e.target.value)),
              style: { width: "100%", accentColor: PALETTE.blue }
            })
          ),
          React.createElement(
            "div",
            null,
            React.createElement("label", { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } }, `Step Reliability: ${(p.stepReliability ?? 0.85).toFixed(2)}`),
            React.createElement("input", {
              type: "range",
              min: 0.4,
              max: 0.99,
              step: 0.01,
              value: p.stepReliability ?? 0.85,
              onChange: (e) => setParam("stepReliability", parseFloat(e.target.value)),
              style: { width: "100%", accentColor: PALETTE.blue }
            })
          ),
          React.createElement(
            "div",
            null,
            React.createElement("label", { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } }, `Tool Verify Prob: ${(p.toolVerifyProb ?? 0.80).toFixed(2)}`),
            React.createElement("input", {
              type: "range",
              min: 0.0,
              max: 1.0,
              step: 0.05,
              value: p.toolVerifyProb ?? 0.80,
              onChange: (e) => setParam("toolVerifyProb", parseFloat(e.target.value)),
              style: { width: "100%", accentColor: PALETTE.blue }
            })
          ),
          React.createElement(
            "div",
            null,
            React.createElement("label", { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } }, `Horizon H Steps: ${p.horizonH ?? 6}`),
            React.createElement("input", {
              type: "range",
              min: 1,
              max: 12,
              step: 1,
              value: p.horizonH ?? 6,
              onChange: (e) => setParam("horizonH", parseInt(e.target.value, 10)),
              style: { width: "100%", accentColor: PALETTE.blue }
            })
          )
        ),
    React.createElement(
      "div",
      { style: { marginTop: "6px" } },
      React.createElement("label", { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } }, "Image Resolution"),
      React.createElement(
        "div",
        { style: { display: "flex", gap: "6px" } },
        ["224", "336", "448"].map((res) =>
          React.createElement(
            "button",
            {
              key: res,
              onClick: () => setParam("imageRes", Number(res)),
              style: {
                flex: 1,
                padding: "4px 8px",
                borderRadius: "4px",
                fontSize: "11px",
                cursor: "pointer",
                background: String(p.imageRes) === res ? PALETTE.purple : PALETTE.soft,
                color: String(p.imageRes) === res ? "#ffffff" : PALETTE.ink,
                border: `1px solid ${PALETTE.line}`
              }
            },
            `${res}px`
          )
        )
      )
    ),
    React.createElement(
      "div",
      { style: { marginTop: "6px" } },
      React.createElement("label", { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } }, "Patch Size"),
      React.createElement(
        "div",
        { style: { display: "flex", gap: "6px" } },
        ["14", "16", "32"].map((psz) =>
          React.createElement(
            "button",
            {
              key: psz,
              onClick: () => setParam("patchSize", Number(psz)),
              style: {
                flex: 1,
                padding: "4px 8px",
                borderRadius: "4px",
                fontSize: "11px",
                cursor: "pointer",
                background: String(p.patchSize) === psz ? PALETTE.purple : PALETTE.soft,
                color: String(p.patchSize) === psz ? "#ffffff" : PALETTE.ink,
                border: `1px solid ${PALETTE.line}`
              }
            },
            `${psz}px`
          )
        )
      )
    )
  );
};

export const labL9MultimodalRagAgentsSae: LabDefinition<LabL9Sim> = {
  slug: "multimodal-vlm-rag-agents-sae-interpretability",
  code: "L.9",
  pillarId: "pillar6_llm",
  title: "Multimodal VLMs, RAG, Agents & Sparse Autoencoder Interpretability",
  shortTitle: "VLMs, RAG & SAEs",
  subtitle: "Sparse autoencoders, VLM patch scaling, RAG context dilution and multi-step agent reliability",
  previewKind: "sae-superposition",
  tags: ["LLMs & FMs", "ML Architecture", "2026 Frontier"],
  landmarkPapers: ["dosovitskiy2021vit", "lewis2020rag", "yao2023react", "elhage2022superposition"],
  controlsSummary: "Tune SAE L1 lambda, RAG top-k, distractor noise, step reliability, tool verification probability, and vision transformer patch resolution.",
  defaultParams: DEFAULT_PARAMS,
  controls: LAB_CONTROLS,

  initSim: (params: LabParams): LabL9Sim => toSimParams(params),
  resetSim: (sim: LabL9Sim, params: LabParams) => {
    Object.assign(sim, toSimParams(params));
  },

  presets: [
    {
      id: "poly_low_l1",
      label: "Polysemantic Low-L1",
      description: "Low L1 penalty preserves superposition where features interfere across overlapping directions.",
      params: { view: "sae", saeL1Lambda: 0.05, imageRes: 224, patchSize: 16 }
    },
    {
      id: "monosemantic_sweet_spot",
      label: "Monosemantic Sweet Spot",
      description: "Optimal L1 lambda untangles superposition into orthogonal monosemantic feature detectors.",
      params: { view: "sae", saeL1Lambda: 0.32, imageRes: 224, patchSize: 16 }
    },
    {
      id: "distractor_diluted_rag",
      label: "Distractor Diluted RAG",
      description: "High top-k and distractor noise dilute retrieved context, degrading VLM grounding accuracy.",
      params: { view: "rag_agent", ragTopK: 10, distractorNoise: 0.90, imageRes: 224, patchSize: 16 }
    },
    {
      id: "verified_react_agent",
      label: "Verified ReAct Agent",
      description: "High step reliability and tool verification prob ensure reliable multi-step task execution.",
      params: { view: "rag_agent", stepReliability: 0.88, toolVerifyProb: 0.95, horizonH: 10, imageRes: 224, patchSize: 16 }
    }
  ],

  introPages: [
    {
      id: "intro_vit_patch",
      kicker: "Multimodal Foundation Models",
      title: "Vision Transformer Patch Tokenization",
      body: "Vision Transformers process images by splitting resolution $R$ into patches of size $P$, yielding $N = (R/P)^2$ spatial tokens. Attention compute scales quadratically $O(N^2)$, making patch size and image resolution crucial trade-offs for multimodal reasoning.",
      callout: "Quadratically scaling attention makes patch granularity a core bottleneck in multimodal VLM inference.",
      presetPatch: { view: "rag_agent", imageRes: 336, patchSize: 16 }
    },
    {
      id: "intro_rag_dilution",
      kicker: "Retrieval-Augmented Generation",
      title: "RAG Chunk Ranking and Context Dilution",
      body: "Retrieving external passages provides grounded facts but introduces distractor noise. As top-k increases past relevant signal, irrelevant chunks dilute the context window, causing attention dilution and hallucination in downstream LLM reasoning.",
      callout: "Optimal RAG balances high recall against distractor noise to prevent context window dilution.",
      presetPatch: { view: "rag_agent", ragTopK: 8, distractorNoise: 0.6 }
    },
    {
      id: "intro_react_agents",
      kicker: "Autonomous Tool-Using Agents",
      title: "Multi-Step ReAct Reliability and Tool Verification",
      body: "Autonomous agents execute multi-step reasoning horizons $h$. Open-loop execution compounds error exponentially as $p^h$. Introducing tool verification checks and retries bounds failure probability, ensuring robust long-horizon execution.",
      callout: "Tool-verified verification steps prevent exponential error compounding in multi-step agent horizons.",
      presetPatch: { view: "rag_agent", stepReliability: 0.90, toolVerifyProb: 0.90, horizonH: 8 }
    },
    {
      id: "intro_superposition",
      kicker: "Mechanistic Interpretability",
      title: "Neural Networks in Superposition",
      body: "Neural networks store more features than dimensions by packing them into nearly orthogonal directions. For example, 5 regular polygon features in 2D space exhibit non-linear interference unless separated by sparse autoencoders.",
      callout: "Superposition allows overcomplete feature representation at the cost of interference.",
      presetPatch: { view: "sae", saeL1Lambda: 0.05 }
    },
    {
      id: "intro_sae_untangling",
      kicker: "Sparse Autoencoders",
      title: "Untangling Monosemantic Features with L1 Sparsity",
      body: "Sparse Autoencoders project neural activations into an expanded dictionary with an L1 sparsity penalty. Tuning lambda untangles polysemantic superposition into clean monosemantic feature detectors with minimal reconstruction error. Builds on [Lab M.8](#lab=contrastive-infonce-adversarial-pgd) and [Lab L.1](#lab=transformer-attention-rope-gqa-modern-decoder).",
      callout: "L1 regularization forces the autoencoder to discover sparse, monosemantic directions.",
      presetPatch: { view: "sae", saeL1Lambda: 0.32 }
    }
  ],

  steps: [
    {
      id: "step_sae_superposition",
      title: "Exploring Superposition and Sparse Autoencoders",
      body: "Examine how neural models represent 5 polysemantic features in 2D space and how Sparse Autoencoders use L1 regularization to recover clean monosemantic features. Adjust the L1 lambda slider to balance reconstruction MSE, L0 sparsity, and F1 recovery score.",
      tryPrompt: "Set SAE L1 Lambda to 0.32 in the Sparse Autoencoders view to achieve high F1 recovery score.",
      presetPatch: { view: "sae", saeL1Lambda: 0.08 },
      bridgePages: [
        {
          id: "bridge_sae_1",
          kicker: "Superposition Geometry",
          title: "Superposition Geometry",
          body: "When feature dimensionality is smaller than feature count, neural networks pack features into nearly orthogonal directions. Regular pentagons in 2D represent optimal equiangular tight frames for 5 features.",
          callout: "Regular polygon geometry minimizes dot-product interference in low dimensions."
        }
      ],
      visibleControls: ["view", "saeL1Lambda"],
      goal: {
        prompt: "Adjust SAE L1 Lambda to 0.30 or higher to achieve sparse monosemantic recovery.",
        check: (sim) => sim.view === "sae" && (sim.saeL1Lambda ?? 0) >= 0.30,
        progressText: (sim) => `Current L1 Lambda: ${(sim.saeL1Lambda ?? 0).toFixed(2)} (target >= 0.30)`
      },
      takeaway: "L1 regularization successfully untangles polysemantic superposition into monosemantic features.",
      whyExplanation: "Soft-thresholding activations with the L1 penalty suppresses cross-feature pentagon interference ($\\cos 72^\\circ \\approx 0.309$), isolating sparse active feature supports.",
      microCheck: {
        question: "What happens when the L1 penalty lambda is set to 0 in the 2D superposition Sparse Autoencoder?",
        options: [
          "Cross-feature interference fires neighboring directions, increasing L0 above the true sparse support",
          "Every feature vector collapses to the origin with exact zero reconstruction error",
          "The pentagon vectors automatically rotate into 5 mutually orthogonal axes in 2D",
          "Only the single largest feature can ever activate on any input"
        ],
        correctIndex: 0,
        explanation: "Without L1 shrinkage, non-zero dot products between adjacent pentagon directions ($\\cos 72^\\circ \\approx 0.309$) trigger spurious activations across neighboring dictionary units."
      }
    },
    {
      id: "step_rag_dilution",
      title: "Analyzing RAG Retrieval and Context Dilution",
      body: "Switch to the RAG & Agents view to examine how cosine similarity ranks gold knowledge against distractor chunks. Observe how increasing top-k chunks beyond relevant items dilutes the retrieval precision.",
      tryPrompt: "Switch to RAG & Agents view and lower RAG Top-K to 4 or fewer.",
      presetPatch: { view: "rag_agent", ragTopK: 10, distractorNoise: 0.35 },
      bridgePages: [
        {
          id: "bridge_rag_1",
          kicker: "Context Dilution",
          title: "Context Dilution in RAG",
          body: "As retrieval top-k increases, irrelevant distractor chunks flood the transformer context window, drowning out essential factual grounding and degrading downstream generation quality.",
          callout: "More chunks do not always mean better answers due to attention dilution."
        }
      ],
      visibleControls: ["view", "ragTopK", "distractorNoise"],
      goal: {
        prompt: "Switch to RAG & Agents view with top-k set to 4 or fewer.",
        check: (sim) => sim.view === "rag_agent" && (sim.ragTopK ?? 0) <= 4,
        progressText: (sim) => `Current view: ${sim.view}, Top-K: ${sim.ragTopK}`
      },
      takeaway: "Precise retrieval ranking prevents distractor noise from diluting VLM reasoning.",
      whyExplanation: "Once all relevant gold passages are inside top-k, adding more chunks injects only distractor noise into the attention softmax, diluting signal-to-noise ratio and harming answer accuracy.",
      microCheck: {
        question: "Why does end-to-end RAG accuracy peak at moderate top-k and decline as k keeps growing?",
        options: [
          "Recall stops rising once gold chunks are retrieved, while extra distractors dilute attention",
          "Cosine similarity becomes negative for all retrieved chunks past k = 4",
          "Higher k forces the embedding encoder to drop half of its dimensions",
          "Gold chunks are automatically deleted when k exceeds 6"
        ],
        correctIndex: 0,
        explanation: "After retrieving the relevant gold chunks, increasing top-k adds only irrelevant distractors that compete for transformer attention weight and lower accuracy."
      }
    },
    {
      id: "step_react_horizon",
      title: "Multi-Step ReAct Agent Reliability",
      body: "Explore multi-step agent reasoning horizons. Compare open-loop execution failure against tool-verified retry strategies across horizon steps $h$, and inspect ViT token budget metrics.",
      tryPrompt: "Set Horizon H to 8 or higher in the RAG & Agents view.",
      presetPatch: { view: "rag_agent", horizonH: 3, stepReliability: 0.88, toolVerifyProb: 0.95 },
      bridgePages: [
        {
          id: "bridge_agent_1",
          kicker: "Agent Reliability",
          title: "Compounding Agent Errors",
          body: "Open-loop agent execution reliability decays exponentially as $p^h$. Tool verification checkpoints intercept failures and retry erroneous steps, restoring high reliability over long horizons.",
          callout: "Tool verification checkpoints bound error propagation in multi-step agent workflows."
        }
      ],
      visibleControls: ["view", "stepReliability", "toolVerifyProb", "horizonH"],
      goal: {
        prompt: "Set Horizon H to 8 or higher in RAG & Agents view.",
        check: (sim) => sim.view === "rag_agent" && (sim.horizonH ?? 0) >= 8,
        progressText: (sim) => `Current Horizon H: ${sim.horizonH} (target >= 8)`
      },
      takeaway: "Tool-verified agent loops maintain robust reliability across extended reasoning horizons.",
      whyExplanation: "Unchecked step failures multiply exponentially as $p^h$, whereas tool verification catches errors and triggers retries, dramatically raising the effective per-step survival probability.",
      microCheck: {
        question: "How does tool-verified retry improve reliability across a long multi-step horizon H?",
        options: [
          "It reduces the per-step failure rate so survival across H steps decays much more slowly than $p^H$",
          "It eliminates the need to execute intermediate reasoning steps altogether",
          "It makes image patch attention scale linearly instead of quadratically",
          "It guarantees 100% accuracy even when step reliability equals 0"
        ],
        correctIndex: 0,
        explanation: "Catching and retrying a failed step with probability $v$ shrinks the effective failure probability to $(1-p)(1-vp)$, sharply boosting long-horizon success."
      }
    }
  ],

  masteryQuiz: [
    {
      id: "q1_vit_patches",
      title: "Vision Transformer Tokenization",
      question: "In a Vision Transformer with image resolution $R = 224$ and patch size $P = 16$, how many spatial visual tokens are fed into the attention layers?",
      options: ["14 tokens ($14 \\times 1$)", "196 tokens ($14 \\times 14$)", "256 tokens ($16 \\times 16$)", "448 tokens ($28 \\times 16$)"],
      correctIndex: 1,
      hint: "Calculate grid side $R/P = 224/16$, then square it.",
      explanation: "The grid side is $224 / 16 = 14$. Squaring $14$ yields $196$ spatial tokens, which scale quadratically in attention compute."
    },
    {
      id: "q2_rag_dilution",
      title: "RAG Context Dilution",
      question: "Why can retrieving too many distractor chunks in Retrieval-Augmented Generation degrade VLM generation accuracy?",
      options: ["It reduces the embedding vector dimensionality", "It forces the model to use smaller patch sizes", "It increases attention compute without adding relevant facts, diluting context", "It eliminates all token embeddings"],
      correctIndex: 2,
      hint: "Consider how transformer attention weights distribute across relevant vs irrelevant tokens.",
      explanation: "Including excessive irrelevant distractor chunks floods the context window with noise, diluting attention on gold facts and causing hallucination."
    },
    {
      id: "q3_react_reliability",
      title: "ReAct Agent Reliability",
      question: "If an open-loop agent has single-step success probability $p = 0.85$, what is its theoretical success probability over a horizon of $h = 6$ steps?",
      options: ["$0.85^6 \\approx 0.377$", "$0.85 \\times 6 = 5.10$", "$1 - 0.85^6 = 0.623$", "$0.85 / 6 \\approx 0.142$"],
      correctIndex: 0,
      hint: "Compound independent step probabilities multiplicatively: $p^h$.",
      explanation: "Open-loop execution requires all $h$ steps to succeed independently, yielding $0.85^6 \\approx 0.377$ (37.7%)."
    },
    {
      id: "q4_superposition",
      title: "Superposition in Neural Nets",
      question: "What is the primary purpose of feature superposition in neural network hidden layers?",
      options: ["To eliminate all activation sparsity", "To force exact linear independence across all neurons", "To prevent any gradient backpropagation", "To allow networks to represent more features than hidden dimensions by exploiting near-orthogonality"],
      correctIndex: 3,
      hint: "Think about representing 5 features in 2 dimensions.",
      explanation: "Superposition allows overcomplete representation where more features than dimensions are packed into nearly orthogonal directions, accepting minor interference."
    },
    {
      id: "q5_sae_l1",
      title: "Sparse Autoencoder L1 Sparsity",
      question: "How does the L1 regularization lambda parameter affect Sparse Autoencoders during feature recovery?",
      options: ["Higher lambda increases reconstruction MSE to zero and removes all sparsity", "Higher lambda penalizes active features, enforcing higher sparsity (lower L0) and untangling monosemantic directions", "Lambda has no effect on feature activations", "Lambda only adjusts the ViT patch size"],
      correctIndex: 1,
      hint: "L1 penalty acts as a thresholding operator driving small activations to zero.",
      explanation: "A higher L1 lambda penalizes non-zero feature activations, driving spurious polysemantic interference to zero and recovering clean monosemantic features."
    }
  ],

  diveDeeper: [
    {
      id: "dive_vit_rag",
      title: "Multimodal Foundation Architectures and RAG Grounding",
      category: "architecture",
      markdown: "Vision Transformers tokenize spatial images into patches, feeding high-dimensional tokens into joint multimodal LLMs. Retrieval-Augmented Generation bridges parametric knowledge with external non-parametric document stores. However, retrieved chunks introduce distractor noise that requires robust reranking and attention gating.",
      formula: "N = (R / P)^2, \\quad \\text{Attention} = \\text{Softmax}\\left(\\frac{QK^T}{\\sqrt{d_k}}\\right)V",
      citations: ["dosovitskiy2021vit", "lewis2020rag"]
    },
    {
      id: "dive_react_agents",
      title: "Multi-Step ReAct Reasoning and Tool Verification",
      category: "systems",
      markdown: "Autonomous agents alternate between reasoning traces and tool execution (ReAct). Without verification, open-loop error compounds exponentially as $p^h$. Tool-verified execution checkpoints validate intermediate states and execute retries, bounding failure probability over long horizons.",
      formula: "P_{\\text{retry}}(H) = \\prod_{t=1}^{H} \\left[1 - (1 - p)(1 - v \\cdot p)\\right]",
      citations: ["yao2023react"]
    },
    {
      id: "dive_sae_superposition",
      title: "Geometric Superposition and Sparse Autoencoder Interpretability",
      category: "theory",
      markdown: "Neural networks store more features than hidden dimensions by packing them into nearly orthogonal vectors (superposition). Sparse Autoencoders project these activations into an expanded dictionary using L1 regularization, successfully untangling polysemantic superposition into interpretable monosemantic feature detectors.",
      formula: "L = \\|z - \\hat{z}\\|^2 + \\lambda \\sum_i |f_i|, \\quad \\hat{z} = \\sum_i f_i W_i",
      citations: ["elhage2022superposition"]
    }
  ],

  getHud: (sim: LabL9Sim, params: LabParams): HudMetric[] => {
    syncSimWithParams(sim, params);
    const res = computeMultimodalRagAgentsAndSae(sim);
    if (sim.view === "sae") {
      return [
        { label: "View", value: "SAE", tone: "blue" },
        { label: "Lambda", value: (sim.saeL1Lambda ?? 0.18).toFixed(2), tone: "purple" },
        { label: "Recon MSE", value: res.saeReconMse.toFixed(4), tone: "orange" },
        { label: "Mean L0", value: res.saeMeanL0.toFixed(1), tone: "green" },
        { label: "Feature F1", value: `${(res.saeF1 * 100).toFixed(1)}%`, tone: "blue" }
      ];
    } else {
      return [
        { label: "View", value: "RAG / Agent", tone: "blue" },
        { label: "Vis Tokens", value: `${res.visTokens}`, tone: "purple" },
        { label: "Recall@K", value: `${(res.recallAtK * 100).toFixed(0)}%`, tone: "green" },
        { label: "Open-Loop", value: `${(res.openLoopHorizonH * 100).toFixed(1)}%`, tone: "orange" },
        { label: "ReAct Retry", value: `${(res.reactRetryHorizonH * 100).toFixed(1)}%`, tone: "blue" }
      ];
    }
  },

  getHandles: (safe: SafeRect, state: LabRenderState<LabL9Sim>): DragHandle[] => {
    syncSimWithParams(state.sim, state.params);
    const { left } = computeResponsiveTwoPanels(safe, true, true);
    if (state.sim.view === "sae") {
      return [
        {
          id: "handle_lambda",
          x: left.x + left.w * 0.5,
          y: left.y + left.h - 14,
          radius: 9,
          label: "drag lambda"
        }
      ];
    } else {
      return [
        {
          id: "handle_topk",
          x: left.x + left.w * 0.5,
          y: left.y + left.h - 14,
          radius: 9,
          label: "drag top-k"
        }
      ];
    }
  },

  onDrag: (handleId: string, pointer: PointerCtx, sim: LabL9Sim) => {
    if (handleId === "handle_lambda") {
      sim.saeL1Lambda = clamp((sim.saeL1Lambda ?? 0.18) + pointer.dx * 0.003, 0.0, 0.8);
    } else if (handleId === "handle_topk") {
      sim.ragTopK = clamp(Math.round((sim.ragTopK ?? 4) + pointer.dx * 0.05), 1, 12);
    }
  },

  draw: (ctx: CanvasRenderingContext2D, safe: SafeRect, state: LabRenderState<LabL9Sim>) => {
    syncSimWithParams(state.sim, state.params);
    const sim = state.sim;
    const res = computeMultimodalRagAgentsAndSae(sim);

    const { left, right } = computeResponsiveTwoPanels(safe, true, true);
    const isCompact = left.w < 260 || left.h < 220;

    drawPanelFrame(ctx, left.x, left.y, left.w, left.h, sim.view === "sae" ? "Superposition & SAE Features" : "RAG Chunk Ranking & Retrieval", undefined, PALETTE.blue);
    drawPanelFrame(ctx, right.x, right.y, right.w, right.h, sim.view === "sae" ? "SAE Sparsity, MSE & F1 Trade-Off" : "Agent Reliability & ViT Tokens", undefined, PALETTE.purple);

    ctx.save();
    ctx.textAlign = "left";
    ctx.textBaseline = "alphabetic";

    if (sim.view === "sae") {
      const centerX = left.x + left.w * 0.5;
      const centerY = left.y + (left.h - (isCompact ? 68 : 72)) * 0.5 + 10;
      const radius = Math.max(16, Math.min(left.w - 76, left.h - (isCompact ? 124 : 118)) * (isCompact ? 0.35 : 0.39));

      ctx.strokeStyle = PALETTE.line;
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.arc(centerX, centerY, radius, 0, 2 * Math.PI);
      ctx.stroke();

      res.superpositionVectors.forEach((v) => {
        const x = centerX + v.x * radius;
        const y = centerY + v.y * radius;
        ctx.strokeStyle = PALETTE.sub;
        ctx.lineWidth = 1.5;
        ctx.beginPath();
        ctx.moveTo(centerX, centerY);
        ctx.lineTo(x, y);
        ctx.stroke();

        ctx.fillStyle = PALETTE.blue;
        ctx.beginPath();
        ctx.arc(x, y, 5, 0, 2 * Math.PI);
        ctx.fill();

        ctx.fillStyle = PALETTE.ink;
        ctx.font = isCompact ? "9px sans-serif" : "10.5px sans-serif";
        ctx.textAlign = "center";
        ctx.fillText(v.label, x + v.x * 14, y + v.y * 14 + 3);
      });
      ctx.textAlign = "left";

      res.recoveredVectors.forEach((v) => {
        const x = centerX + v.x * radius * 0.85;
        const y = centerY + v.y * radius * 0.85;
        ctx.fillStyle = PALETTE.green;
        ctx.beginPath();
        ctx.arc(x, y, 3.8, 0, 2 * Math.PI);
        ctx.fill();
      });

      ctx.textAlign = "center";
      ctx.fillStyle = PALETTE.sub;
      ctx.font = isCompact ? "9px sans-serif" : "10px sans-serif";
      ctx.fillText(
        isCompact ? "M=5 in d=2 (cos 72=0.309)" : "Superposition M=5 in d=2 (cos 72 deg = 0.309)",
        centerX,
        left.y + left.h - (isCompact ? 46 : 54)
      );
      ctx.textAlign = "left";

      const graphX = right.x + 22;
      const graphY = right.y + (isCompact ? 34 : 42);
      const graphW = Math.max(80, right.w - 44);
      const graphH = Math.max(48, right.h - (isCompact ? 86 : 102));

      ctx.strokeStyle = PALETTE.line;
      ctx.lineWidth = 1;
      ctx.strokeRect(graphX, graphY, graphW, graphH);

      ctx.fillStyle = PALETTE.sub;
      ctx.font = "9px sans-serif";
      ctx.fillText("Lambda (0 -> 0.8)", graphX, graphY + graphH + 13);
      ctx.fillText("0..1", graphX, graphY - 6);

      const drawCurve = (getter: (pt: SaeCurvePoint) => number, color: string) => {
        ctx.strokeStyle = color;
        ctx.lineWidth = 2;
        ctx.beginPath();
        res.saeCurve.forEach((pt, i) => {
          const px = graphX + (pt.lambda / 0.8) * graphW;
          const val = clamp(getter(pt), 0, 1);
          const py = graphY + graphH - val * graphH;
          if (i === 0) ctx.moveTo(px, py);
          else ctx.lineTo(px, py);
        });
        ctx.stroke();
      };

      drawCurve((pt) => pt.f1, PALETTE.green);
      drawCurve((pt) => pt.mse * 2.5, PALETTE.orange);
      drawCurve((pt) => pt.l0 / 5, PALETTE.purple);

      const legItems = [
        { label: "F1", color: PALETTE.green },
        { label: "MSE*2.5", color: PALETTE.orange },
        { label: "L0/5", color: PALETTE.purple }
      ];
      const legStep = Math.max(54, graphW / 3);
      legItems.forEach((item, i) => {
        const lx = graphX + 6 + i * legStep;
        ctx.fillStyle = item.color;
        ctx.fillRect(lx, graphY + 6, 8, 8);
        ctx.fillStyle = PALETTE.ink;
        ctx.font = "9px sans-serif";
        ctx.fillText(item.label, lx + 11, graphY + 13);
      });

      const lam = sim.saeL1Lambda ?? 0.18;
      const markerX = graphX + (lam / 0.8) * graphW;
      ctx.strokeStyle = PALETTE.blue;
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(markerX, graphY);
      ctx.lineTo(markerX, graphY + graphH);
      ctx.stroke();

      ctx.fillStyle = PALETTE.blue;
      ctx.font = "9px sans-serif";
      const rightSide = markerX > graphX + graphW - 60;
      ctx.textAlign = rightSide ? "right" : "left";
      ctx.fillText(`lam=${lam.toFixed(2)}`, markerX + (rightSide ? -5 : 5), graphY + 26);
      ctx.textAlign = "left";

      ctx.fillStyle = PALETTE.sub;
      ctx.font = isCompact ? "9px sans-serif" : "10px sans-serif";
      ctx.fillText(
        isCompact
          ? `F1 ${(res.saeF1 * 100).toFixed(0)}% | L0 ${res.saeMeanL0.toFixed(1)}`
          : `F1: ${(res.saeF1 * 100).toFixed(1)}% | Mean L0: ${res.saeMeanL0.toFixed(1)} | MSE: ${res.saeReconMse.toFixed(4)}`,
        right.x + 16,
        right.y + right.h - 14
      );
    } else {
      const barX = left.x + 14;
      const barY = left.y + (isCompact ? 22 : 28);
      const barW = Math.max(80, left.w - 28);
      const barTotalH = Math.max(60, left.h - (isCompact ? 86 : 96));
      const rowH = barTotalH / 12;
      const labelW = isCompact ? 42 : 52;
      const valW = 30;
      const trackW = Math.max(20, barW - labelW - valW - 8);

      res.ragChunks.forEach((chunk, idx) => {
        const ry = barY + idx * rowH;
        const scoreW = clamp(chunk.score, 0, 1) * trackW;
        const isSelected = idx < (sim.ragTopK ?? 4);

        ctx.fillStyle = isSelected ? (chunk.isGold ? "rgba(40, 160, 90, 0.2)" : "rgba(220, 80, 80, 0.16)") : PALETTE.soft;
        ctx.fillRect(barX, ry, barW, Math.max(4, rowH - 2));

        ctx.fillStyle = chunk.isGold ? PALETTE.green : PALETTE.orange;
        ctx.fillRect(barX + labelW, ry + 2, scoreW, Math.max(2, rowH - 6));

        if (rowH >= 10) {
          ctx.fillStyle = PALETTE.ink;
          ctx.font = "8.5px sans-serif";
          ctx.textBaseline = "middle";
          ctx.textAlign = "left";
          ctx.fillText(chunk.id, barX + 4, ry + rowH * 0.45);
          ctx.textAlign = "right";
          ctx.fillText(chunk.score.toFixed(2), barX + barW - 4, ry + rowH * 0.45);
        }
      });
      ctx.textAlign = "left";
      ctx.textBaseline = "alphabetic";

      ctx.fillStyle = PALETTE.sub;
      ctx.font = isCompact ? "9px sans-serif" : "10px sans-serif";
      ctx.fillText(
        isCompact
          ? `K=${sim.ragTopK ?? 4} P=${(res.precisionAtK * 100).toFixed(0)}% R=${(res.recallAtK * 100).toFixed(0)}%`
          : `Top-K: ${sim.ragTopK ?? 4} | Prec: ${(res.precisionAtK * 100).toFixed(0)}% | Rec: ${(res.recallAtK * 100).toFixed(0)}%`,
        left.x + 14,
        left.y + left.h - 46
      );

      const graphX = right.x + 22;
      const graphY = right.y + (isCompact ? 32 : 40);
      const graphW = Math.max(80, right.w - 44);
      const graphH = Math.max(42, right.h - (isCompact ? 114 : 134));

      ctx.strokeStyle = PALETTE.line;
      ctx.lineWidth = 1;
      ctx.strokeRect(graphX, graphY, graphW, graphH);

      ctx.fillStyle = PALETTE.sub;
      ctx.font = "9px sans-serif";
      ctx.fillText("Horizon H (1 -> 12)", graphX, graphY + graphH + 12);
      ctx.fillText("Reliability", graphX, graphY - 5);

      const drawAgentCurve = (getter: (pt: AgentCurveStep) => number, color: string) => {
        ctx.strokeStyle = color;
        ctx.lineWidth = 2;
        ctx.beginPath();
        res.agentCurve.forEach((pt, i) => {
          const px = graphX + ((pt.h - 1) / 11) * graphW;
          const val = clamp(getter(pt), 0, 1);
          const py = graphY + graphH - val * graphH;
          if (i === 0) ctx.moveTo(px, py);
          else ctx.lineTo(px, py);
        });
        ctx.stroke();
      };

      drawAgentCurve((pt) => pt.openLoop, PALETTE.orange);
      drawAgentCurve((pt) => pt.reactRetry, PALETTE.blue);

      const aLeg = [
        { label: "Open (p^h)", color: PALETTE.orange },
        { label: "ReAct Retry", color: PALETTE.blue }
      ];
      aLeg.forEach((item, i) => {
        const lx = graphX + 6 + i * (graphW * 0.5);
        ctx.fillStyle = item.color;
        ctx.fillRect(lx, graphY + 6, 8, 8);
        ctx.fillStyle = PALETTE.ink;
        ctx.font = "9px sans-serif";
        ctx.fillText(item.label, lx + 11, graphY + 13);
      });

      const markerX = graphX + (((sim.horizonH ?? 6) - 1) / 11) * graphW;
      ctx.strokeStyle = PALETTE.purple;
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(markerX, graphY);
      ctx.lineTo(markerX, graphY + graphH);
      ctx.stroke();

      const boxY = graphY + graphH + 18;
      const boxH = Math.max(20, right.y + right.h - boxY - 24);
      ctx.fillStyle = PALETTE.soft;
      ctx.fillRect(right.x + 14, boxY, right.w - 28, boxH);
      ctx.strokeStyle = PALETTE.line;
      ctx.strokeRect(right.x + 14, boxY, right.w - 28, boxH);

      ctx.fillStyle = PALETTE.ink;
      ctx.font = isCompact ? "9px sans-serif" : "10px sans-serif";
      ctx.fillText(
        isCompact
          ? `ViT ${res.gridSide}x${res.gridSide}=${res.visTokens} tok (${res.attnCostM.toFixed(2)}M)`
          : `ViT Grid: ${res.gridSide}x${res.gridSide} = ${res.visTokens} tokens (${sim.imageRes}px / ${sim.patchSize}px)`,
        right.x + 20,
        boxY + 13
      );
      if (!isCompact && boxH >= 32) {
        ctx.fillText(
          `Attention Cost: ${res.attnCostM.toFixed(2)}M | Text: ${res.textTokens}`,
          right.x + 20,
          boxY + 26
        );
      }

      ctx.fillStyle = PALETTE.sub;
      ctx.font = "9px sans-serif";
      ctx.fillText(
        isCompact
          ? `H=${sim.horizonH ?? 6}: ${(res.openLoopHorizonH * 100).toFixed(0)}% vs ${(res.reactRetryHorizonH * 100).toFixed(0)}%`
          : `Open-Loop H=${sim.horizonH ?? 6}: ${(res.openLoopHorizonH * 100).toFixed(1)}% | ReAct: ${(res.reactRetryHorizonH * 100).toFixed(1)}%`,
        right.x + 14,
        right.y + right.h - 10
      );
    }

    const handles = labL9MultimodalRagAgentsSae.getHandles?.(safe, state) ?? [];
    for (const h of handles) {
      drawDragHandle(ctx, h, { hovered: isHandleFocused(state, h.id) || state.hoveredHandle === h.id });
    }

    ctx.restore();
  },

  Inspector: LabL9Inspector
};
