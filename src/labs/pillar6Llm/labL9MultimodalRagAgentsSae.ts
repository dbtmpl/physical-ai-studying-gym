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
  type AgentCurveStep,
  type MultimodalRagAgentSaeParams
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
  view: "vit_patch" | "rag_agent";
  imageRes: number;
  patchSize: number;
  ragTopK: number;
  distractorNoise: number;
  stepReliability: number;
  toolVerifyProb: number;
  horizonH: number;
  lastParamsKey: string;
}

const DEFAULT_PARAMS: LabParams = {
  view: "vit_patch",
  imageRes: 224,
  patchSize: 16,
  ragTopK: 4,
  distractorNoise: 0.35,
  stepReliability: 0.85,
  toolVerifyProb: 0.80,
  horizonH: 6
};

const LAB_CONTROLS: ControlDef[] = [
  {
    kind: "segment",
    key: "view",
    label: "View Mode",
    options: [
      { value: "vit_patch", label: "ViT Patching" },
      { value: "rag_agent", label: "RAG & Agents" }
    ]
  },
  {
    kind: "segment",
    key: "imageRes",
    label: "Image Res",
    options: [
      { value: "224", label: "224px" },
      { value: "336", label: "336px" },
      { value: "448", label: "448px" }
    ],
    visibleWhen: (p) => String(p.view ?? "vit_patch") === "vit_patch"
  },
  {
    kind: "segment",
    key: "patchSize",
    label: "Patch Size",
    options: [
      { value: "14", label: "14px" },
      { value: "16", label: "16px" },
      { value: "32", label: "32px" }
    ],
    visibleWhen: (p) => String(p.view ?? "vit_patch") === "vit_patch"
  },
  {
    kind: "slider",
    key: "ragTopK",
    label: "RAG Top-K",
    min: 1,
    max: 12,
    step: 1,
    visibleWhen: (p) => String(p.view ?? "vit_patch") === "rag_agent"
  },
  {
    kind: "slider",
    key: "distractorNoise",
    label: "Distractor Noise",
    min: 0.0,
    max: 1.2,
    step: 0.05,
    visibleWhen: (p) => String(p.view ?? "vit_patch") === "rag_agent"
  },
  {
    kind: "slider",
    key: "stepReliability",
    label: "Step Reliability",
    min: 0.40,
    max: 0.99,
    step: 0.01,
    visibleWhen: (p) => String(p.view ?? "vit_patch") === "rag_agent"
  },
  {
    kind: "slider",
    key: "toolVerifyProb",
    label: "Tool Verify Prob",
    min: 0.0,
    max: 1.0,
    step: 0.05,
    visibleWhen: (p) => String(p.view ?? "vit_patch") === "rag_agent"
  },
  {
    kind: "slider",
    key: "horizonH",
    label: "Horizon H Steps",
    min: 1,
    max: 12,
    step: 1,
    visibleWhen: (p) => String(p.view ?? "vit_patch") === "rag_agent"
  }
];

function buildParamsKey(p: Omit<LabL9Sim, "lastParamsKey">): string {
  return `${p.view}|${p.imageRes}|${p.patchSize}|${p.ragTopK}|${p.distractorNoise.toFixed(2)}|${p.stepReliability.toFixed(2)}|${p.toolVerifyProb.toFixed(2)}|${p.horizonH}`;
}

function toSimParams(params: LabParams): LabL9Sim {
  const viewRaw = String(params.view ?? "vit_patch");
  const view: "vit_patch" | "rag_agent" = viewRaw === "rag_agent" ? "rag_agent" : "vit_patch";
  const imageRes = [224, 336, 448].includes(Number(params.imageRes)) ? Number(params.imageRes) : 224;
  const patchSize = [14, 16, 32].includes(Number(params.patchSize)) ? Number(params.patchSize) : 16;
  const ragTopK = clamp(Math.round(Number(params.ragTopK ?? 4)), 1, 12);
  const distractorNoise = clamp(Number(params.distractorNoise ?? 0.35), 0.0, 1.2);
  const stepReliability = clamp(Number(params.stepReliability ?? 0.85), 0.40, 0.99);
  const toolVerifyProb = clamp(Number(params.toolVerifyProb ?? 0.80), 0.0, 1.0);
  const horizonH = clamp(Math.round(Number(params.horizonH ?? 6)), 1, 12);

  const core = {
    view,
    imageRes,
    patchSize,
    ragTopK,
    distractorNoise,
    stepReliability,
    toolVerifyProb,
    horizonH
  };

  return {
    ...core,
    lastParamsKey: buildParamsKey(core)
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
        { key: "vit_patch", label: "ViT Patching" },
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
    p.view === "vit_patch"
      ? React.createElement(
          "div",
          { style: { display: "flex", flexDirection: "column", gap: "8px" } },
          React.createElement(
            "div",
            null,
            React.createElement("label", { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } }, "Image Resolution"),
            React.createElement(
              "div",
              { style: { display: "flex", gap: "6px" } },
              ["224", "336", "448"].map((res) =>
                React.createElement(
                  "button",
                  {
                    key: res,
                    onClick: () => setParam("imageRes", res),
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
            null,
            React.createElement("label", { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } }, "Patch Size"),
            React.createElement(
              "div",
              { style: { display: "flex", gap: "6px" } },
              ["14", "16", "32"].map((psz) =>
                React.createElement(
                  "button",
                  {
                    key: psz,
                    onClick: () => setParam("patchSize", psz),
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
        )
      : React.createElement(
          "div",
          { style: { display: "flex", flexDirection: "column", gap: "8px" } },
          React.createElement(
            "div",
            null,
            React.createElement("label", { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } }, `RAG Top-K Chunks: ${p.ragTopK}`),
            React.createElement("input", {
              type: "range",
              min: 1,
              max: 12,
              step: 1,
              value: p.ragTopK,
              onChange: (e) => setParam("ragTopK", parseInt(e.target.value, 10)),
              style: { width: "100%", accentColor: PALETTE.blue }
            })
          ),
          React.createElement(
            "div",
            null,
            React.createElement("label", { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } }, `Distractor Noise: ${p.distractorNoise.toFixed(2)}`),
            React.createElement("input", {
              type: "range",
              min: 0.0,
              max: 1.2,
              step: 0.05,
              value: p.distractorNoise,
              onChange: (e) => setParam("distractorNoise", parseFloat(e.target.value)),
              style: { width: "100%", accentColor: PALETTE.blue }
            })
          ),
          React.createElement(
            "div",
            null,
            React.createElement("label", { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } }, `Step Reliability: ${p.stepReliability.toFixed(2)}`),
            React.createElement("input", {
              type: "range",
              min: 0.4,
              max: 0.99,
              step: 0.01,
              value: p.stepReliability,
              onChange: (e) => setParam("stepReliability", parseFloat(e.target.value)),
              style: { width: "100%", accentColor: PALETTE.blue }
            })
          ),
          React.createElement(
            "div",
            null,
            React.createElement("label", { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } }, `Tool Verify Prob: ${p.toolVerifyProb.toFixed(2)}`),
            React.createElement("input", {
              type: "range",
              min: 0.0,
              max: 1.0,
              step: 0.05,
              value: p.toolVerifyProb,
              onChange: (e) => setParam("toolVerifyProb", parseFloat(e.target.value)),
              style: { width: "100%", accentColor: PALETTE.blue }
            })
          ),
          React.createElement(
            "div",
            null,
            React.createElement("label", { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } }, `Horizon H Steps: ${p.horizonH}`),
            React.createElement("input", {
              type: "range",
              min: 1,
              max: 12,
              step: 1,
              value: p.horizonH,
              onChange: (e) => setParam("horizonH", parseInt(e.target.value, 10)),
              style: { width: "100%", accentColor: PALETTE.blue }
            })
          )
        )
  );
};

export const labL9MultimodalRagAgentsSae: LabDefinition<LabL9Sim> = {
  slug: "multimodal-vlm-rag-agents-sae-interpretability",
  code: "L.9",
  pillarId: "pillar6_llm",
  title: "Multimodal VLMs: ViT Patching, RAG Dilution & ReAct Agents",
  shortTitle: "VLMs, RAG & Agents",
  subtitle: "Explore Vision Transformer patch tokenization, quadratic attention cost, RAG distractor dilution, and tool-verified ReAct agent horizons.",
  previewKind: "sae-superposition",
  tags: ["LLMs & FMs", "ML Architecture", "2026 Frontier"],
  landmarkPapers: ["dosovitskiy2021vit", "lewis2020rag", "yao2023react"],
  controlsSummary: "Switch between ViT Patching and RAG & Agents views; tune image resolution, patch size, RAG Top-K, distractor noise, step reliability, tool verification probability, and horizon H.",
  defaultParams: DEFAULT_PARAMS,
  controls: LAB_CONTROLS,

  initSim: (params: LabParams): LabL9Sim => toSimParams(params),
  resetSim: (sim: LabL9Sim, params: LabParams) => {
    Object.assign(sim, toSimParams(params));
  },

  presets: [
    {
      id: "vit_coarse_49",
      label: "Coarse ViT (49 Tokens)",
      description: "Low-cost 224px image sliced into 32px patches yielding 49 visual tokens and minimal attention overhead.",
      params: { view: "vit_patch", imageRes: 224, patchSize: 32 }
    },
    {
      id: "vit_dense_1024",
      label: "High-Res ViT (1024 Tokens)",
      description: "Sharp 448px image with 14px patches producing 1024 spatial tokens and heavy quadratic attention cost.",
      params: { view: "vit_patch", imageRes: 448, patchSize: 14 }
    },
    {
      id: "distractor_diluted_rag",
      label: "Distractor Diluted RAG",
      description: "High Top-K and distractor noise flood the prompt window with low-relevance chunks, diluting grounding accuracy.",
      params: { view: "rag_agent", ragTopK: 10, distractorNoise: 0.90, imageRes: 224, patchSize: 16 }
    },
    {
      id: "verified_react_agent",
      label: "Verified ReAct Agent",
      description: "High step reliability and tool verification probability sustain strong success rates over long horizons.",
      params: { view: "rag_agent", stepReliability: 0.88, toolVerifyProb: 0.95, horizonH: 10, imageRes: 224, patchSize: 16 }
    }
  ],

  introPages: [
    {
      id: "intro_vit_patch",
      kicker: "Multimodal Tokenization",
      title: "Slicing Images Into Vision Transformer Patches",
      body: "A camera frame looks continuous, yet a **Vision Transformer** (ViT) reads it like a tiled mosaic. Slicing an $R \\times R$ pixel image into non-overlapping $P \\times P$ squares and linearly projecting each flat patch into a token vector produces $N_{\\text{vis}} = \\lfloor R / P \\rfloor^2$ visual tokens alongside $N_{\\text{text}} = 64$ prompt tokens. On screen right now in **ViT Patching**, the left (or top) panel overlays a `14 x 14` grid (`196` visual tokens for `224 px` / `16 px`) with a resolution handle `R` below; the right (or bottom) plots visual-versus-text share and quadratic attention pairs.",
      callout: "Finer image patches preserve small details while multiplying spatial token count quadratically.",
      presetPatch: { view: "vit_patch", imageRes: 224, patchSize: 16 }
    },
    {
      id: "intro_vit_quadratic",
      kicker: "Attention Compute Wall",
      title: "Why Doubling Resolution Multiplies Attention Over 17x",
      body: "Doubling image resolution $R$ from `224 px` to `448 px` while shrinking patches $P$ to `14 px` explodes the spatial grid from `14 x 14` (`196` visual tokens) to `32 x 32` (`1,024` visual tokens). Because self-attention in [Lab L.1](#lab=transformer-attention-rope-gqa-modern-decoder) compares every token against every other token, total pairwise interactions $(N_{\\text{vis}} + N_{\\text{text}})^2$ jump from `0.068M` ($260^2$) to `1.184M` ($1088^2$), over `17x` higher across the purple bars on the right (or bottom), squeezing context headroom for text and retrieved memory.",
      callout: "Self-attention pairs grow as the square of visual plus text tokens.",
      presetPatch: { view: "vit_patch", imageRes: 448, patchSize: 14 }
    },
    {
      id: "intro_rag_dilution",
      kicker: "Retrieval-Augmented Generation",
      title: "Cosine Ranking and RAG Context Dilution",
      body: "Instead of memorizing every fact inside model weights, **Retrieval-Augmented Generation** (RAG) embeds a query vector $q$ and external passages $d$, then ranks chunks by normalized cosine similarity $s(q, d) = (q \\cdot d) / (\\|q\\| \\|d\\|) \\in [-1, 1]$ ([Lab M.8](#lab=contrastive-infonce-adversarial-pgd)). In the **RAG & Agents** left (or top) panel, three green gold chunks align right of zero while nine distractors cluster near zero or point left (negative scores). Raising Top-K to `8` keeps Recall@K at 100% yet drops Precision@K to 37.5%, causing **context dilution** over softmax attention.",
      callout: "Retrieving past the gold passages injects negative or noisy distractors into the context window.",
      presetPatch: { view: "rag_agent", ragTopK: 8, distractorNoise: 0.65 }
    },
    {
      id: "intro_react_agents",
      kicker: "Autonomous Tool Loops",
      title: "Compounding Error vs Tool-Verified ReAct Retries",
      body: "Suppose an agent executes $H = 8$ sequential actions with single-step **Step Reliability** $p = 0.85$. Running blind open-loop requires every single step to succeed without recovery, so reliability decays exponentially as $p^H = 0.85^8 = 27.2\\%$ along the falling orange curve on the right (or bottom). Interleaving **ReAct** (Reason + Act) tool checks with **Tool Verify Prob** $v = 0.90$ catches a failed step and retries at reliability $p$, shrinking per-step failure from $(1 - p)$ to $(1 - p)(1 - vp)$ and lifting survival to 75.0% on the blue curve.",
      callout: "Tool verification breaks exponential $p^H$ decay over multi-step agent horizons.",
      presetPatch: { view: "rag_agent", stepReliability: 0.85, toolVerifyProb: 0.90, horizonH: 8 }
    },
    {
      id: "intro_interpretability_link",
      kicker: "From Systems to Interpretability",
      title: "Connecting Multimodal Agents to Internal Features",
      body: "Together, patch budgets, clean RAG retrieval, and verified ReAct loops govern how modern Vision-Language Agents spend context and verify external evidence. Each stage builds directly on quadratic self-attention from [Lab L.1](#lab=transformer-attention-rope-gqa-modern-decoder) and unit-sphere cosine geometry from [Lab M.8](#lab=contrastive-infonce-adversarial-pgd). Once you see how external tokens compete for attention mass, continue to [Lab L.11](#lab=superposition-sparse-autoencoders-mechanistic-interp) to inspect how layers pack internal concepts via superposition and sparse autoencoders.",
      callout: "External grounding and tool checks complement mechanistic interpretability of internal representations.",
      presetPatch: { view: "rag_agent", ragTopK: 4, distractorNoise: 0.35, stepReliability: 0.88, toolVerifyProb: 0.95, horizonH: 10 }
    }
  ],

  steps: [
    {
      id: "step_vit_tokenization",
      title: "ViT Patch Grid & Quadratic Attention",
      body: "In the **ViT Patching** view, a coarse `224 px` frame sliced into `32 px` patches forms only a `7 x 7` (`49` visual tokens) mosaic on the left (or top), yielding `113` total tokens with `64` text tokens and just `0.013M` attention pairs on the right (or bottom). Fine objects like small fasteners vanish inside huge squares. Raise **Image Res** or shrink **Patch Size** (or drag the resolution handle `R`) until visual tokens reach at least `256` and track how rapidly total pairwise attention grows.",
      tryPrompt: "Raise Image Res or shrink Patch Size in ViT Patching view until visual tokens reach at least 256.",
      presetPatch: { view: "vit_patch", imageRes: 224, patchSize: 32 },
      bridgePages: [
        {
          id: "bridge_vit_1",
          kicker: "Patch Granularity",
          title: "Trading Spatial Detail for Attention FLOPs",
          body: "Every Vision Transformer faces a geometric tension between visual acuity and quadratic attention compute. Cutting patch width $P$ in half or doubling image side $R$ keeps the same pixel area covered per patch only if you spawn four times as many spatial tokens, because $N_{\\text{vis}} = \\lfloor R / P \\rfloor^2$. Since self-attention compares every token with every other token, quadrupling visual tokens multiplies vision-to-vision interactions by sixteen before text tokens are even added.",
          callout: "Watch the quadratic attention bars jump whenever $(R/P)^2$ crosses a few hundred tokens."
        }
      ],
      visibleControls: ["view", "imageRes", "patchSize"],
      focusHandles: ["handle_vit"],
      goal: {
        prompt: "Reach at least 256 visual tokens in ViT Patching view by adjusting Image Res or Patch Size.",
        check: (sim) => sim.view === "vit_patch" && computeMultimodalRagAgentsAndSae(sim).visTokens >= 256,
        progressText: (sim) => {
          const r = computeMultimodalRagAgentsAndSae(sim);
          return `Visual tokens = ${r.visTokens} (${r.gridSide}x${r.gridSide}, target >= 256)`;
        }
      },
      takeaway: "Visual token count scales as (R/P)^2, driving quadratic self-attention cost in multimodal prompts.",
      whyExplanation: "Because patch grids tile both width and height, dividing side $R$ by a smaller patch $P$ increases row and column counts simultaneously. Squaring that side length turns a `2x` finer grid into `4x` more visual tokens and drives $(N_{\\text{vis}} + 64)^2$ attention pairs sharply higher.",
      formalization: {
        label: "ViT Token & Attention Scaling",
        formula: "N_{\\text{vis}} = \\left(\\frac{R}{P}\\right)^2, \\qquad \\text{Pairs} = (N_{\\text{vis}} + N_{\\text{text}})^2",
        citations: ["dosovitskiy2021vit"]
      },
      microCheck: {
        question: "If you double the image resolution R from 224 px to 448 px at a fixed patch size P = 16 px, how does the visual token count N change?",
        options: [
          "It increases by 4x (from 196 to 784 tokens)",
          "It doubles (from 196 to 392 tokens)",
          "It stays constant at 196 tokens",
          "It drops by half to 98 tokens"
        ],
        correctIndex: 0,
        explanation: "Because visual tokens equal (R / P)^2, doubling R multiplies both grid height and grid width by 2, yielding 4x as many tokens."
      }
    },
    {
      id: "step_rag_dilution",
      title: "RAG Retrieval & Context Dilution",
      body: "Switch to the **RAG & Agents** view to inspect twelve candidate chunks ranked by cosine similarity on the left (or top). The three green gold passages sit near `+1.0` to the right of the dashed zero baseline, while orthogonal orange distractors sit near zero and opposing red distractors stretch left toward `-0.85`. Starting at **RAG Top-K** `= 10` (Recall@K 100%, Precision@K 30%), lower **RAG Top-K** to `4` or fewer (or drag the Top-K handle) to strip away unneeded distractors.",
      tryPrompt: "Switch to RAG & Agents view and lower RAG Top-K to 4 or fewer.",
      presetPatch: { view: "rag_agent", ragTopK: 10, distractorNoise: 0.35 },
      bridgePages: [
        {
          id: "bridge_rag_1",
          kicker: "Context Dilution",
          title: "From Visual Tokens to Retrieved Context",
          body: "Step 1 showed how surplus image patches crowd a fixed self-attention budget; external retrieval creates the same hazard in text form. **Precision@K** measures the fraction of fetched chunks that are truly relevant, whereas **Recall@K** measures the fraction of all gold evidence recovered. Once every gold passage is already inside the cutoff line, adding more low-similarity or negative-cosine chunks cannot raise Recall@K, yet their tokens absorb softmax attention mass and dilute factual grounding.",
          callout: "Signed cosine similarity separates aligned gold chunks from orthogonal or opposing distractors."
        }
      ],
      visibleControls: ["view", "ragTopK", "distractorNoise"],
      focusHandles: ["handle_topk"],
      goal: {
        prompt: "Switch to RAG & Agents view and set RAG Top-K to 4 or fewer.",
        check: (sim) => sim.view === "rag_agent" && (sim.ragTopK ?? 0) <= 4,
        progressText: (sim) => `View: ${sim.view}, Top-K: ${sim.ragTopK} (target <= 4)`
      },
      takeaway: "Trimming RAG Top-K near the relevant passage count preserves high recall while cutting distractor noise.",
      whyExplanation: "At low noise, all three gold passages already rank at the very top. Pulling the blue cutoff line up from `10` to `4` removes six irrelevant distractors from the prompt window, keeping Recall@K at 100% while lifting Precision@K from 30% to 75%.",
      formalization: {
        label: "Precision & Recall at K",
        formula: "\\text{Precision@K} = \\frac{|\\text{Gold} \\cap \\text{Top-}K|}{K}, \\qquad \\text{Recall@K} = \\frac{|\\text{Gold} \\cap \\text{Top-}K|}{|\\text{Gold}|}",
        citations: ["lewis2020rag"]
      },
      microCheck: {
        question: "Why does end-to-end RAG accuracy peak at moderate Top-K and decline as K keeps growing?",
        options: [
          "Recall stops rising once gold chunks are retrieved, while extra distractors dilute attention",
          "Cosine similarity becomes negative for all retrieved chunks past K = 4",
          "Higher K forces the embedding encoder to drop half of its dimensions",
          "Gold chunks are automatically deleted when K exceeds 6"
        ],
        correctIndex: 0,
        explanation: "After retrieving the relevant gold chunks, increasing Top-K adds only irrelevant distractors that compete for transformer attention weight and lower accuracy."
      }
    },
    {
      id: "step_react_horizon",
      title: "Multi-Step ReAct Agent Reliability",
      body: "Now examine the right (or bottom) panel in **RAG & Agents** view, plotting task survival from `H = 1` to `H = 12` steps. With **Step Reliability** `0.88` and **Tool Verify Prob** `0.95`, the orange open-loop curve ($p^H$) starts at 68.1% at **Horizon H Steps** `= 3`, whereas the blue tool-verified ReAct retry curve sits at 94.2%. Raise **Horizon H Steps** to `8` or higher (or drag the horizon handle right) to watch the gap widen drastically as unverified errors compound.",
      tryPrompt: "Set Horizon H Steps to 8 or higher in the RAG & Agents view.",
      presetPatch: { view: "rag_agent", horizonH: 3, stepReliability: 0.88, toolVerifyProb: 0.95 },
      bridgePages: [
        {
          id: "bridge_agent_1",
          kicker: "Agent Reliability",
          title: "Compounding Errors Across Multi-Step Horizons",
          body: "In Step 2 we kept retrieved facts clean; now the agent must chain those facts across sequential tool calls. Without feedback, one bad API call poisons every downstream action, so blind open-loop execution succeeds only if all $H$ steps pass independently ($p^H$). Interleaving a deterministic check after each step with catch probability $v$ gives failed actions a second chance at reliability $p$, shrinking per-step failure from $(1 - p)$ to $(1 - p)(1 - vp)$ at the tradeoff of extra tool latency.",
          callout: "Verification checkpoints turn brittle exponential decay into steady long-horizon execution."
        }
      ],
      visibleControls: ["view", "stepReliability", "toolVerifyProb", "horizonH"],
      focusHandles: ["handle_horizon"],
      goal: {
        prompt: "Set Horizon H Steps to 8 or higher in RAG & Agents view.",
        check: (sim) => sim.view === "rag_agent" && (sim.horizonH ?? 0) >= 8,
        progressText: (sim) => `Horizon H = ${sim.horizonH} (target >= 8)`
      },
      takeaway: "Tool-verified agent loops maintain robust reliability across extended reasoning horizons.",
      whyExplanation: "Extending the chain from three steps to eight exposes exponential decay: unverified $0.88^8$ plunges to 36.0%, while catching failures with probability `0.95` and retrying boosts single-step survival to `0.98032`, raising eight-step success to 85.3%.",
      formalization: {
        label: "Verified ReAct Horizon Survival",
        formula: "P_{\\text{retry}}(H) = \\left[1 - (1 - p)(1 - v \\cdot p)\\right]^H",
        citations: ["yao2023react"]
      },
      microCheck: {
        question: "How does tool-verified retry improve reliability across a long multi-step horizon H?",
        options: [
          "It eliminates the need to execute intermediate reasoning steps altogether",
          "It shrinks effective per-step failure so survival decays much more slowly than p^H",
          "It makes image patch attention scale linearly instead of quadratically",
          "It guarantees 100% accuracy even when step reliability equals 0"
        ],
        correctIndex: 1,
        explanation: "Catching and retrying a failed step with probability v shrinks the effective failure probability to (1 - p)(1 - v * p), sharply boosting long-horizon success."
      }
    }
  ],

  masteryQuiz: [
    {
      id: "q1_vit_patches",
      title: "Vision Transformer Tokenization",
      question: "In a Vision Transformer with image resolution $R = 224$ and patch size $P = 16$, how many spatial visual tokens are fed into the attention layers?",
      options: [
        "14 tokens (14 x 1)",
        "196 tokens (14 x 14)",
        "256 tokens (16 x 16)",
        "448 tokens (28 x 16)"
      ],
      correctIndex: 1,
      hint: "Calculate grid side $R / P = 224 / 16$, then square it.",
      explanation: "The grid side is $224 / 16 = 14$. Squaring $14$ yields $196$ spatial tokens fed into self-attention."
    },
    {
      id: "q2_vit_quadratic",
      title: "Quadratic Visual Attention Cost",
      question: "Why do Vision-Language Models face a steep compute bottleneck when increasing image resolution from 224 px to 448 px?",
      options: [
        "Patch projection weights must be retrained for every image",
        "Text prompt tokens automatically double alongside image width",
        "Cosine similarity embeddings turn negative at higher resolution",
        "Visual tokens quadruple (4x), causing pairwise self-attention compute to grow roughly 16x"
      ],
      correctIndex: 3,
      hint: "Combine $N = (R/P)^2$ with $O(N^2)$ attention scaling.",
      explanation: "Doubling image side $R$ quadruples $N = (R/P)^2$, and self-attention scales as $N^2$, raising vision attention pairs roughly $16\\times$."
    },
    {
      id: "q3_rag_dilution",
      title: "RAG Context Dilution",
      question: "Why can retrieving too many chunks in Retrieval-Augmented Generation degrade VLM generation accuracy?",
      options: [
        "It reduces the embedding vector dimensionality",
        "It forces the model to use smaller patch sizes",
        "It adds distractor noise into the prompt without adding new gold facts, diluting attention",
        "It eliminates all token embeddings"
      ],
      correctIndex: 2,
      hint: "Consider how transformer attention weights distribute across gold vs distractor tokens.",
      explanation: "Including excessive irrelevant distractors floods the context window with noise, diluting attention on gold facts and lowering accuracy."
    },
    {
      id: "q4_negative_cosine",
      title: "Signed Cosine Retrieval Scores",
      question: "In the RAG chunk ranking bar chart, what does a negative cosine similarity score (extending left of zero) indicate?",
      options: [
        "The chunk's embedding points opposite to the query vector in semantic space",
        "The chunk contains corrupted image patch pixels",
        "The retriever failed to compute a valid norm",
        "The chunk is guaranteed to be a gold answer"
      ],
      correctIndex: 0,
      hint: "Recall the geometric sign of the normalized dot product $q \\cdot d$.",
      explanation: "Cosine similarity spans $[-1, +1]$; negative scores mark distractors whose normalized embeddings point in an opposing direction to the query."
    },
    {
      id: "q5_react_reliability",
      title: "Open-Loop Agent Decay",
      question: "If an open-loop agent has single-step success probability $p = 0.85$, what is its theoretical success probability over a horizon of $H = 6$ steps?",
      options: [
        "0.85 * 6 = 5.10",
        "0.85^6 = 0.377 (37.7%)",
        "1 - 0.85^6 = 0.623 (62.3%)",
        "0.85 / 6 = 0.142 (14.2%)"
      ],
      correctIndex: 1,
      hint: "Compound independent step probabilities multiplicatively: $p^H$.",
      explanation: "Open-loop execution requires all $H$ steps to succeed independently, yielding $0.85^6 \\approx 0.377$ ($37.7\\%$)."
    },
    {
      id: "q6_tool_verification",
      title: "ReAct Verification Advantage",
      question: "Why does interleaving tool verification checks dramatically improve long-horizon ReAct agent success?",
      options: [
        "It forces every step to take zero latency",
        "It increases the number of ViT visual patches per frame",
        "It detects failed intermediate steps and retries them before errors compound downstream",
        "It removes all retrieval chunks from the context window"
      ],
      correctIndex: 2,
      hint: "Think about catching an error at step $t$ instead of carrying it through step $H$.",
      explanation: "Verifier checkpoints intercept erroneous tool calls immediately and trigger retries, replacing raw failure rate $(1 - p)$ with $(1 - p)(1 - v \\cdot p)$."
    }
  ],

  diveDeeper: [
    {
      id: "dive_vit_scaling",
      title: "ViT Patch Tokenization & Quadratic Attention Scaling",
      category: "architecture",
      markdown: "Vision Transformers partition an $R \\times R$ image into $P \\times P$ patches, projecting $N_{\\text{vis}} = (R/P)^2$ flat patches into transformer tokens alongside $N_{\\text{text}}$ prompt tokens. Because self-attention computes pairwise affinities over $N = N_{\\text{vis}} + N_{\\text{text}}$, increasing image resolution or shrinking patch size raises compute quadratically as $O(N^2)$.",
      formula: "N_{\\text{vis}} = \\left(\\frac{R}{P}\\right)^2, \\qquad \\text{Attention} = \\text{Softmax}\\left(\\frac{QK^T}{\\sqrt{d_k}}\\right)V",
      citations: ["dosovitskiy2021vit"]
    },
    {
      id: "dive_rag_grounding",
      title: "Dense Retrieval, Cosine Geometry & Context Dilution",
      category: "theory",
      markdown: "Retrieval-Augmented Generation ranks external passages by normalized inner product $\\cos(\\theta) = q \\cdot d \\in [-1, 1]$. While gold passages align positively with the query, distractors can sit orthogonal or opposite ($< 0$). Retrieving too far down the ranked list (high Top-$K$) adds distractors that compete in the attention softmax and dilute factual grounding.",
      formula: "s(q, d) = \\frac{q \\cdot d}{\\|q\\| \\|d\\|} \\in [-1, 1]",
      citations: ["lewis2020rag"]
    },
    {
      id: "dive_react_agents",
      title: "ReAct Loops, Tool Verification & Mechanistic Links",
      category: "systems",
      markdown: "Autonomous agents alternate reasoning traces with external tool calls (ReAct). Without verification, independent failures compound exponentially as $p^H$. Adding deterministic tool verifiers with catch probability $v$ and retry reduces effective per-step failure to $(1-p)(1-vp)$. To study how transformer internals encode and untangle features inside hidden activations, explore [Lab L.11](#lab=superposition-sparse-autoencoders-mechanistic-interp).",
      formula: "P_{\\text{retry}}(H) = \\prod_{t=1}^{H} \\left[1 - (1 - p)(1 - v \\cdot p)\\right]",
      citations: ["yao2023react"]
    }
  ],

  getHud: (sim: LabL9Sim, params: LabParams): HudMetric[] => {
    syncSimWithParams(sim, params);
    const res = computeMultimodalRagAgentsAndSae(sim);
    if (sim.view === "vit_patch") {
      return [
        { label: "Grid Side", value: `${res.gridSide}x${res.gridSide}`, tone: "blue" },
        { label: "Visual Tokens", value: `${res.visTokens}`, tone: "purple" },
        { label: "Text Tokens", value: `${res.textTokens}`, tone: "ink" },
        { label: "Attn Pairs (M)", value: res.attnCostM.toFixed(2), tone: "orange" },
        { label: "Proj FLOPs (M)", value: res.linearProjFlopsM.toFixed(1), tone: "green" }
      ];
    } else {
      return [
        { label: "RAG Top-K", value: `${sim.ragTopK}`, tone: "blue" },
        { label: "Precision@K", value: `${(res.precisionAtK * 100).toFixed(0)}%`, tone: "purple" },
        { label: "Recall@K", value: `${(res.recallAtK * 100).toFixed(0)}%`, tone: "green" },
        { label: "Open-Loop", value: `${(res.openLoopHorizonH * 100).toFixed(1)}%`, tone: "orange" },
        { label: "ReAct Retry", value: `${(res.reactRetryHorizonH * 100).toFixed(1)}%`, tone: "blue" }
      ];
    }
  },

  getHandles: (safe: SafeRect, state: LabRenderState<LabL9Sim>): DragHandle[] => {
    syncSimWithParams(state.sim, state.params);
    const { left, right } = computeResponsiveTwoPanels(safe, true, true);

    if (state.sim.view === "vit_patch") {
      const resStops = [224, 336, 448];
      const idx = Math.max(0, resStops.indexOf(state.sim.imageRes));
      const trackW = Math.min(180, Math.max(60, left.w - 56));
      const trackX0 = left.x + (left.w - trackW) * 0.5;
      const trackX1 = trackX0 + trackW;
      const hx = trackX0 + (idx / 2) * (trackX1 - trackX0);
      return [
        {
          id: "handle_vit",
          x: hx,
          y: left.y + left.h - 14,
          radius: 9,
          label: `R: ${state.sim.imageRes}px`
        }
      ];
    } else {
      const leftTrackX0 = left.x + 28;
      const leftTrackX1 = Math.max(leftTrackX0 + 24, left.x + left.w - 28);
      const topKT = clamp((state.sim.ragTopK - 1) / 11, 0, 1);

      const isRightUltraCompact = right.h < 135;
      const rightTrackX0 = isRightUltraCompact ? right.x + right.w - 90 : right.x + 28;
      const rightTrackX1 = isRightUltraCompact
        ? Math.max(rightTrackX0 + 24, right.x + right.w - 16)
        : Math.max(rightTrackX0 + 24, right.x + right.w - 28);
      const rightHandleY = isRightUltraCompact ? right.y + right.h - 16 : right.y + right.h - 14;
      const horizonT = clamp((state.sim.horizonH - 1) / 11, 0, 1);

      return [
        {
          id: "handle_topk",
          x: leftTrackX0 + topKT * (leftTrackX1 - leftTrackX0),
          y: left.y + left.h - 14,
          radius: 9,
          label: `Top-K: ${state.sim.ragTopK}`
        },
        {
          id: "handle_horizon",
          x: rightTrackX0 + horizonT * (rightTrackX1 - rightTrackX0),
          y: rightHandleY,
          radius: 9,
          label: `H: ${state.sim.horizonH}`
        }
      ];
    }
  },

  onDrag: (handleId: string, pointer: PointerCtx, sim: LabL9Sim) => {
    const { left, right } = computeResponsiveTwoPanels(pointer.safe, true, true);
    if (handleId === "handle_vit") {
      const resStops = [224, 336, 448];
      const trackW = Math.min(180, Math.max(60, left.w - 56));
      const trackX0 = left.x + (left.w - trackW) * 0.5;
      const trackX1 = trackX0 + trackW;
      let nextIdx = resStops.indexOf(sim.imageRes);
      if (nextIdx < 0) nextIdx = 0;

      if (pointer.x >= trackX0 - 12 && pointer.x <= trackX1 + 12) {
        const t = clamp((pointer.x - trackX0) / (trackX1 - trackX0), 0, 1);
        nextIdx = clamp(Math.round(t * 2), 0, 2);
      } else if (Math.abs(pointer.dx) > 2) {
        nextIdx = clamp(nextIdx + (pointer.dx > 0 ? 1 : -1), 0, 2);
      }

      const nextRes = resStops[nextIdx];
      sim.imageRes = nextRes;
      sim.lastParamsKey = buildParamsKey(sim);
      pointer.setParam?.("imageRes", String(nextRes));
    } else if (handleId === "handle_topk") {
      const trackX0 = left.x + 28;
      const trackX1 = Math.max(trackX0 + 24, left.x + left.w - 28);
      const inTrack = pointer.x >= trackX0 - 12 && pointer.x <= trackX1 + 12;
      const nextK = inTrack
        ? clamp(Math.round(1 + clamp((pointer.x - trackX0) / (trackX1 - trackX0), 0, 1) * 11), 1, 12)
        : clamp(Math.round(sim.ragTopK + pointer.dx * 0.08), 1, 12);
      sim.ragTopK = nextK;
      sim.lastParamsKey = buildParamsKey(sim);
      pointer.setParam?.("ragTopK", nextK);
    } else if (handleId === "handle_horizon") {
      const isRightUltraCompact = right.h < 135;
      const trackX0 = isRightUltraCompact ? right.x + right.w - 90 : right.x + 28;
      const trackX1 = isRightUltraCompact
        ? Math.max(trackX0 + 24, right.x + right.w - 16)
        : Math.max(trackX0 + 24, right.x + right.w - 28);
      const inTrack = pointer.x >= trackX0 - 12 && pointer.x <= trackX1 + 12;
      const nextH = inTrack
        ? clamp(Math.round(1 + clamp((pointer.x - trackX0) / (trackX1 - trackX0), 0, 1) * 11), 1, 12)
        : clamp(Math.round(sim.horizonH + pointer.dx * 0.08), 1, 12);
      sim.horizonH = nextH;
      sim.lastParamsKey = buildParamsKey(sim);
      pointer.setParam?.("horizonH", nextH);
    }
  },

  draw: (ctx: CanvasRenderingContext2D, safe: SafeRect, state: LabRenderState<LabL9Sim>) => {
    syncSimWithParams(state.sim, state.params);
    const sim = state.sim;
    const res = computeMultimodalRagAgentsAndSae(sim);

    const two = computeResponsiveTwoPanels(safe, true, true);
    const isCompactOverall = two.left.w < 260 || two.left.h < 180;

    ctx.save();
    ctx.textAlign = "left";
    ctx.textBaseline = "alphabetic";

    if (sim.view === "vit_patch") {
      const left = drawPanelFrame(
        ctx,
        two.left.x,
        two.left.y,
        two.left.w,
        two.left.h,
        "ViT Spatial Patch Grid",
        undefined,
        PALETTE.blue
      );
      const right = drawPanelFrame(
        ctx,
        two.right.x,
        two.right.y,
        two.right.w,
        two.right.h,
        "Token Budget & Attention Cost",
        undefined,
        PALETTE.purple
      );

      const trackY = two.left.y + two.left.h - 14;
      const trackW = Math.min(180, Math.max(60, two.left.w - 56));
      const trackX0 = two.left.x + (two.left.w - trackW) * 0.5;
      const trackX1 = trackX0 + trackW;

      // Left Panel: Visual scene sliced into (R/P)x(R/P) patches
      ctx.save();
      ctx.beginPath();
      ctx.rect(left.x, left.y, left.w, left.h);
      ctx.clip();

      const topInfoY = left.y + 10;
      const gridTop = left.y + 16;
      const gridBot = Math.min(left.y + left.h - 12, trackY - 36);
      const availH = Math.max(36, gridBot - gridTop);
      const availW = Math.max(36, left.w - 16);
      const boxSide = Math.max(36, Math.min(availW, availH));
      const boxX = left.x + (left.w - boxSide) * 0.5;
      const boxY = gridTop + (availH - boxSide) * 0.5;

      ctx.fillStyle = PALETTE.ink;
      ctx.font = isCompactOverall ? "9px sans-serif" : "10px sans-serif";
      ctx.textAlign = "center";
      ctx.fillText(
        `${sim.imageRes}px / ${sim.patchSize}px = ${res.gridSide}x${res.gridSide} (${res.visTokens} tokens)`,
        left.x + left.w * 0.5,
        topInfoY
      );
      ctx.textAlign = "left";

      // Stylized synthetic scene inside the image square
      ctx.save();
      ctx.beginPath();
      ctx.rect(boxX, boxY, boxSide, boxSide);
      ctx.clip();

      const grad = ctx.createLinearGradient(boxX, boxY, boxX, boxY + boxSide);
      grad.addColorStop(0, "#dbeafe");
      grad.addColorStop(0.62, "#eff6ff");
      grad.addColorStop(0.621, "#e2e8f0");
      grad.addColorStop(1, "#cbd5e1");
      ctx.fillStyle = grad;
      ctx.fillRect(boxX, boxY, boxSide, boxSide);

      // Synthetic visual object (target sphere + robot arm link)
      ctx.fillStyle = "rgba(235, 104, 52, 0.72)";
      ctx.beginPath();
      ctx.arc(boxX + boxSide * 0.66, boxY + boxSide * 0.44, boxSide * 0.16, 0, Math.PI * 2);
      ctx.fill();

      ctx.strokeStyle = "rgba(42, 120, 214, 0.85)";
      ctx.lineWidth = Math.max(2, boxSide * 0.045);
      ctx.beginPath();
      ctx.moveTo(boxX + boxSide * 0.16, boxY + boxSide * 0.84);
      ctx.lineTo(boxX + boxSide * 0.44, boxY + boxSide * 0.46);
      ctx.lineTo(boxX + boxSide * 0.64, boxY + boxSide * 0.44);
      ctx.stroke();

      // Overlay (R/P) x (R/P) patch grid
      const nSide = res.gridSide;
      const cell = boxSide / nSide;
      ctx.strokeStyle = nSide > 24 ? "rgba(15, 23, 42, 0.25)" : "rgba(15, 23, 42, 0.35)";
      ctx.lineWidth = nSide > 24 ? 0.6 : 1;
      for (let i = 1; i < nSide; i++) {
        const px = boxX + i * cell;
        ctx.beginPath();
        ctx.moveTo(px, boxY);
        ctx.lineTo(px, boxY + boxSide);
        ctx.stroke();

        const py = boxY + i * cell;
        ctx.beginPath();
        ctx.moveTo(boxX, py);
        ctx.lineTo(boxX + boxSide, py);
        ctx.stroke();
      }

      // Highlight one active patch token
      const hlRow = Math.floor(nSide * 0.4);
      const hlCol = Math.floor(nSide * 0.6);
      ctx.fillStyle = "rgba(98, 80, 214, 0.26)";
      ctx.fillRect(boxX + hlCol * cell, boxY + hlRow * cell, cell, cell);
      ctx.strokeStyle = PALETTE.purple;
      ctx.lineWidth = 1.6;
      ctx.strokeRect(boxX + hlCol * cell, boxY + hlRow * cell, cell, cell);
      ctx.restore();

      ctx.strokeStyle = PALETTE.slate;
      ctx.lineWidth = 1.2;
      ctx.strokeRect(boxX, boxY, boxSide, boxSide);

      // Track & stops for imageRes handle
      ctx.strokeStyle = PALETTE.line;
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(trackX0, trackY);
      ctx.lineTo(trackX1, trackY);
      ctx.stroke();
      [224, 336, 448].forEach((stopVal, idx) => {
        const sx = trackX0 + (idx / 2) * (trackX1 - trackX0);
        ctx.fillStyle = sim.imageRes === stopVal ? PALETTE.blue : PALETTE.mute;
        ctx.beginPath();
        ctx.arc(sx, trackY, 3, 0, Math.PI * 2);
        ctx.fill();
      });

      ctx.restore();

      // Right Panel: Visual vs Text Token Composition & Quadratic Attention Cost
      ctx.save();
      ctx.beginPath();
      ctx.rect(right.x, right.y, right.w, right.h);
      ctx.clip();

      const rx = right.x + 8;
      const rw = Math.max(60, right.w - 16);
      const isRightCompact = right.h < 175 || right.w < 250;
      let ry = right.y + 10;

      ctx.fillStyle = PALETTE.ink;
      ctx.font = isRightCompact ? "bold 9.5px sans-serif" : "bold 10.5px sans-serif";
      ctx.fillText("Visual vs Text Tokens", rx, ry);
      ctx.font = "8.5px sans-serif";
      ctx.textAlign = "right";
      ctx.fillStyle = PALETTE.purple;
      ctx.fillText(`Vis ${res.visTokens}`, rx + rw - 46, ry);
      ctx.fillStyle = PALETTE.blue;
      ctx.fillText(`Txt ${res.textTokens}`, rx + rw, ry);
      ctx.textAlign = "left";
      ry += 6;

      const compH = isRightCompact ? 9 : 16;
      const totalTok = Math.max(1, res.totalTokens);
      const visFrac = res.visTokens / totalTok;
      ctx.fillStyle = PALETTE.soft;
      ctx.fillRect(rx, ry, rw, compH);
      ctx.fillStyle = PALETTE.purple;
      ctx.fillRect(rx, ry, rw * visFrac, compH);
      ctx.fillStyle = PALETTE.blue;
      ctx.fillRect(rx + rw * visFrac, ry, rw * (1 - visFrac), compH);
      ctx.strokeStyle = PALETTE.line;
      ctx.strokeRect(rx, ry, rw, compH);

      ry += compH + (isRightCompact ? 11 : 18);
      ctx.fillStyle = PALETTE.ink;
      ctx.font = isRightCompact ? "bold 9px sans-serif" : "bold 10.5px sans-serif";
      ctx.fillText("Quadratic Attention Pairs (N_vis + 64)^2", rx, ry);
      ry += isRightCompact ? 6 : 11;

      const allConfigs = [
        { r: 224, p: 32, label: "224/32" },
        { r: 224, p: 16, label: "224/16" },
        { r: 336, p: 16, label: "336/16" },
        { r: 448, p: 16, label: "448/16" },
        { r: 448, p: 14, label: "448/14" }
      ];
      const activeCfg = { r: sim.imageRes, p: sim.patchSize, label: `${sim.imageRes}/${sim.patchSize}` };
      const compactConfigs = [
        allConfigs[0],
        allConfigs.some((c) => c.r === activeCfg.r && c.p === activeCfg.p) &&
        activeCfg.label !== "224/32" &&
        activeCfg.label !== "448/14"
          ? activeCfg
          : allConfigs[1],
        allConfigs[4]
      ];
      const configs = right.h < 135 ? compactConfigs : allConfigs;
      const maxPairsM = Math.pow(Math.pow(448 / 14, 2) + 64, 2) / 1e6;
      const footerReserve = 15;
      const availBarsH = Math.max(24, right.y + right.h - ry - footerReserve);
      const rowStep = Math.min(20, availBarsH / configs.length);
      const barH = Math.max(6, Math.min(13, rowStep - 3));
      const lblW = isRightCompact ? 38 : 44;
      const valW = isRightCompact ? 36 : 42;
      const barTrackW = Math.max(30, rw - lblW - valW - 8);

      configs.forEach((cfg) => {
        if (ry + barH > right.y + right.h - footerReserve) return;
        const nVis = Math.pow(Math.floor(cfg.r / cfg.p), 2);
        const pairsM = Math.pow(nVis + res.textTokens, 2) / 1e6;
        const isActive = cfg.r === sim.imageRes && cfg.p === sim.patchSize;

        ctx.fillStyle = isActive ? PALETTE.ink : PALETTE.sub;
        ctx.font = isActive ? "bold 8.5px sans-serif" : "8.5px sans-serif";
        ctx.fillText(cfg.label, rx, ry + barH * 0.8);

        ctx.fillStyle = PALETTE.soft;
        ctx.fillRect(rx + lblW, ry, barTrackW, barH);
        ctx.fillStyle = isActive ? PALETTE.orange : PALETTE.purple;
        ctx.fillRect(rx + lblW, ry, clamp(pairsM / maxPairsM, 0.02, 1) * barTrackW, barH);

        ctx.textAlign = "right";
        ctx.fillStyle = isActive ? PALETTE.orange : PALETTE.sub;
        ctx.fillText(`${pairsM.toFixed(2)}M`, rx + rw, ry + barH * 0.8);
        ctx.textAlign = "left";

        ry += rowStep;
      });

      ctx.fillStyle = PALETTE.sub;
      ctx.font = "8.5px sans-serif";
      ctx.fillText(
        `Current: ${res.totalTokens} total tok -> ${res.attnCostM.toFixed(2)}M attn pairs`,
        rx,
        right.y + right.h - 3
      );
      ctx.restore();
    } else {
      const left = drawPanelFrame(
        ctx,
        two.left.x,
        two.left.y,
        two.left.w,
        two.left.h,
        "RAG Chunk Ranking & Retrieval",
        undefined,
        PALETTE.blue
      );
      const right = drawPanelFrame(
        ctx,
        two.right.x,
        two.right.y,
        two.right.w,
        two.right.h,
        "ReAct Agent Horizon Reliability",
        undefined,
        PALETTE.purple
      );

      const leftTrackY = two.left.y + two.left.h - 14;
      const leftTrackX0 = two.left.x + 28;
      const leftTrackX1 = Math.max(leftTrackX0 + 24, two.left.x + two.left.w - 28);

      // Left panel: Signed cosine similarity RAG bars around 0 baseline
      ctx.save();
      ctx.beginPath();
      ctx.rect(left.x, left.y, left.w, left.h);
      ctx.clip();

      const barX = left.x + 4;
      const barW = Math.max(70, left.w - 8);
      const labelW = isCompactOverall ? 38 : 46;
      const valW = 32;
      const trackX = barX + labelW;
      const trackW = Math.max(36, barW - labelW - valW - 6);
      const minScore = -0.85;
      const maxScore = 1.0;
      const span = maxScore - minScore;
      const zeroX = trackX + ((0 - minScore) / span) * trackW;

      // Signed scale header cleanly inside left
      ctx.fillStyle = PALETTE.sub;
      ctx.font = "8.5px sans-serif";
      ctx.textAlign = "left";
      ctx.fillText(minScore.toFixed(1), trackX, left.y + 8);
      ctx.textAlign = "center";
      ctx.fillText("0.0", zeroX, left.y + 8);
      ctx.textAlign = "right";
      ctx.fillText("+1.0", trackX + trackW, left.y + 8);
      ctx.textAlign = "left";

      const listTop = left.y + 13;
      const listBot = Math.min(left.y + left.h - 24, leftTrackY - 52);
      const barTotalH = Math.max(44, listBot - listTop);
      const rowH = barTotalH / 12;

      res.ragChunks.forEach((chunk, idx) => {
        const ry = listTop + idx * rowH;
        const isSelected = idx < sim.ragTopK;

        ctx.fillStyle = isSelected
          ? chunk.isGold
            ? "rgba(27, 175, 122, 0.16)"
            : "rgba(235, 104, 52, 0.14)"
          : PALETTE.soft;
        ctx.fillRect(barX, ry, barW, Math.max(3, rowH - 1.5));

        const clampedScore = clamp(chunk.score, minScore, maxScore);
        const barColor = chunk.isGold
          ? PALETTE.green
          : clampedScore < 0
          ? PALETTE.red
          : PALETTE.orange;
        ctx.fillStyle = barColor;
        if (clampedScore >= 0) {
          const wPos = (clampedScore / span) * trackW;
          ctx.fillRect(zeroX, ry + 1.5, Math.max(1.5, wPos), Math.max(2, rowH - 4.5));
        } else {
          const wNeg = (Math.abs(clampedScore) / span) * trackW;
          ctx.fillRect(zeroX - wNeg, ry + 1.5, Math.max(1.5, wNeg), Math.max(2, rowH - 4.5));
        }

        if (rowH >= 8.5) {
          ctx.fillStyle = PALETTE.ink;
          ctx.font = isCompactOverall ? "8px sans-serif" : "8.5px sans-serif";
          ctx.textBaseline = "middle";
          ctx.textAlign = "left";
          ctx.fillText(chunk.id, barX + 2, ry + rowH * 0.48);
          ctx.textAlign = "right";
          ctx.fillText(chunk.score.toFixed(2), barX + barW - 2, ry + rowH * 0.48);
        }
      });

      // Vertical zero baseline
      ctx.strokeStyle = PALETTE.slate;
      ctx.lineWidth = 1;
      ctx.setLineDash([2, 2]);
      ctx.beginPath();
      ctx.moveTo(zeroX, listTop);
      ctx.lineTo(zeroX, listTop + barTotalH);
      ctx.stroke();
      ctx.setLineDash([]);

      // Top-K cutoff divider
      const cutY = listTop + sim.ragTopK * rowH;
      ctx.strokeStyle = PALETTE.blue;
      ctx.lineWidth = 1.4;
      ctx.beginPath();
      ctx.moveTo(barX, cutY);
      ctx.lineTo(barX + barW, cutY);
      ctx.stroke();

      ctx.textAlign = "left";
      ctx.textBaseline = "alphabetic";
      ctx.fillStyle = PALETTE.sub;
      ctx.font = isCompactOverall ? "8.5px sans-serif" : "9.5px sans-serif";
      ctx.fillText(
        `Top-K=${sim.ragTopK} | Prec ${(res.precisionAtK * 100).toFixed(0)}% | Rec ${(res.recallAtK * 100).toFixed(0)}%`,
        barX,
        listTop + barTotalH + 11
      );

      // Subtle track line for bottom handle
      ctx.strokeStyle = PALETTE.line;
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(leftTrackX0, leftTrackY);
      ctx.lineTo(leftTrackX1, leftTrackY);
      ctx.stroke();
      ctx.restore();

      // Right panel: ReAct Agent Horizon Reliability
      const isRightUltraCompact = two.right.h < 135;
      const rightTrackY = isRightUltraCompact
        ? two.right.y + two.right.h - 16
        : two.right.y + two.right.h - 14;
      const rightTrackX0 = isRightUltraCompact ? two.right.x + two.right.w - 90 : two.right.x + 28;
      const rightTrackX1 = isRightUltraCompact
        ? Math.max(rightTrackX0 + 24, two.right.x + two.right.w - 16)
        : Math.max(rightTrackX0 + 24, two.right.x + two.right.w - 28);

      ctx.save();
      ctx.beginPath();
      ctx.rect(right.x, right.y, right.w, right.h);
      ctx.clip();

      const graphX = right.x + 28;
      const graphW = isRightUltraCompact
        ? Math.max(60, right.w - 142)
        : Math.max(60, right.w - 36);
      const graphY = isRightUltraCompact ? right.y + 14 : right.y + 18;
      const maxGraphBot = isRightUltraCompact
        ? right.y + right.h - 14
        : Math.min(right.y + right.h - 24, rightTrackY - 52);
      const graphH = Math.max(24, maxGraphBot - graphY);

      ctx.fillStyle = PALETTE.sub;
      ctx.font = "8.5px sans-serif";
      ctx.textAlign = "left";
      ctx.fillText("Reliability (0..1)", right.x + 6, right.y + 10);

      ctx.fillStyle = "#f8fafc";
      ctx.strokeStyle = PALETTE.line;
      ctx.lineWidth = 1;
      ctx.fillRect(graphX, graphY, graphW, graphH);
      ctx.strokeRect(graphX, graphY, graphW, graphH);

      // Y-axis ticks cleanly inside border
      ctx.fillStyle = PALETTE.sub;
      ctx.font = "8.5px sans-serif";
      ctx.textAlign = "right";
      ctx.fillText("1.0", graphX - 3, graphY + 7);
      ctx.fillText("0.5", graphX - 3, graphY + graphH * 0.5 + 3);
      ctx.fillText("0.0", graphX - 3, graphY + graphH);
      ctx.textAlign = "left";

      const drawAgentCurve = (getter: (pt: AgentCurveStep) => number, color: string) => {
        ctx.strokeStyle = color;
        ctx.lineWidth = 2.2;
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

      // Legend inside chart top-right or bottom-left
      const legItems = [
        { label: "Open (p^H)", color: PALETTE.orange },
        { label: "ReAct Retry", color: PALETTE.blue }
      ];
      legItems.forEach((item, i) => {
        const lx = graphX + 6 + i * Math.min(82, graphW * 0.48);
        ctx.fillStyle = item.color;
        ctx.fillRect(lx, graphY + 5, 8, 7);
        ctx.fillStyle = PALETTE.ink;
        ctx.font = "8.5px sans-serif";
        ctx.fillText(item.label, lx + 11, graphY + 11.5);
      });

      const markerX = graphX + ((sim.horizonH - 1) / 11) * graphW;
      ctx.strokeStyle = PALETTE.purple;
      ctx.lineWidth = 1.8;
      ctx.beginPath();
      ctx.moveTo(markerX, graphY);
      ctx.lineTo(markerX, graphY + graphH);
      ctx.stroke();

      // Current H dots
      const curPt = res.agentCurve[sim.horizonH - 1];
      if (curPt) {
        [
          { v: curPt.openLoop, c: PALETTE.orange },
          { v: curPt.reactRetry, c: PALETTE.blue }
        ].forEach((dot) => {
          ctx.fillStyle = dot.c;
          ctx.beginPath();
          ctx.arc(markerX, graphY + graphH - clamp(dot.v, 0, 1) * graphH, 4, 0, Math.PI * 2);
          ctx.fill();
        });
      }

      ctx.fillStyle = PALETTE.sub;
      ctx.font = "8.5px sans-serif";
      ctx.textAlign = "left";
      ctx.fillText("H=1", graphX, graphY + graphH + 10);
      ctx.textAlign = "center";
      ctx.fillText(
        `Open ${(res.openLoopHorizonH * 100).toFixed(0)}% vs ReAct ${(res.reactRetryHorizonH * 100).toFixed(0)}%`,
        graphX + graphW * 0.5,
        graphY + graphH + 10
      );
      ctx.textAlign = "right";
      ctx.fillText("H=12", graphX + graphW, graphY + graphH + 10);
      ctx.textAlign = "left";

      // Subtle track line for bottom handle
      ctx.strokeStyle = PALETTE.line;
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(rightTrackX0, rightTrackY);
      ctx.lineTo(rightTrackX1, rightTrackY);
      ctx.stroke();
      ctx.restore();
    }

    const handles = labL9MultimodalRagAgentsSae.getHandles?.(safe, state) ?? [];
    for (const h of handles) {
      const panelBounds = h.id === "handle_horizon" ? two.right : two.left;
      drawDragHandle(ctx, h, {
        hovered: isHandleFocused(state, h.id) || state.hoveredHandle === h.id,
        bounds: panelBounds
      });
    }

    ctx.restore();
  },

  Inspector: LabL9Inspector
};
