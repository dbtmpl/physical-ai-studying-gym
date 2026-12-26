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
      body: "A photograph looks smooth and continuous to our eyes, yet a language-model transformer can only read a sequence of discrete vectors called tokens. A **Vision Transformer** (ViT) bridges that gap by slicing a square $R \\times R$ pixel image into a non-overlapping tiled mosaic of $P \\times P$ squares, flattening each tile's pixel values, and projecting it linearly into one visual token. That simple grid produces $N_{\\text{vis}} = \\lfloor R / P \\rfloor^2$ visual tokens that enter the transformer right alongside $N_{\\text{text}} = 64$ text prompt tokens.\n\nWhy do we tile into patches instead of feeding every raw pixel as its own token? Even a modest `224 x 224` frame holds over `50,000` pixels, which would overwhelm self-attention immediately. On screen right now in the `ViT Patching` view, the left (or top) panel overlays a `14 x 14` grid (`196` visual tokens at `224 px` resolution and `16 px` patches) with a draggable resolution handle `R` below. The right (or bottom) panel compares visual versus text token share and total quadratic attention pairs. Next, we see how rapidly finer visual detail collides with the attention compute wall.",
      callout: "ViT patch tokenization turns a 2D image into (R/P)^2 discrete tokens that join text inside one transformer.",
      presetPatch: { view: "vit_patch", imageRes: 224, patchSize: 16 }
    },
    {
      id: "intro_vit_quadratic",
      kicker: "Attention Compute Wall",
      title: "Why Doubling Resolution Multiplies Attention Over 17x",
      body: "Slide 1 showed how patch tiling keeps a `224 px` image compact at `196` visual tokens. What happens when a robot or document reader needs to spot tiny text or small screws and doubles image width $R$ from `224 px` to `448 px` while tightening patch size $P$ to `14 px`? Because tiling spans both height and width, the mosaic expands from `14 x 14` (`196` tokens) to `32 x 32` (`1,024` visual tokens).\n\nNow recall self-attention from [Lab L.1](#lab=transformer-attention-rope-gqa-modern-decoder): every token computes a pairwise interaction score against every other token in the prompt. Adding `64` text tokens gives $N = N_{\\text{vis}} + N_{\\text{text}}$, so total attention pairs $N^2$ jump from `0.068M` ($260^2$) to `1.184M` ($1088^2$), more than `17x` higher across the purple bars on the right (or bottom) panel! That steep quadratic surge explains why Vision-Language Models often pool or compress visual tokens before feeding them into the LLM backbone. Next, we see a remarkably similar attention crowding problem when models pull external text into the context window.",
      callout: "Higher visual detail multiplies spatial tokens by (R/P)^2, driving pairwise self-attention compute up quadratically.",
      presetPatch: { view: "vit_patch", imageRes: 448, patchSize: 14 }
    },
    {
      id: "intro_rag_dilution",
      kicker: "Retrieval-Augmented Generation",
      title: "Cosine Ranking and RAG Context Dilution",
      body: "Slide 2 showed how surplus image patches crowd a transformer's fixed attention budget. External knowledge retrieval faces the exact same tradeoff in text form. Instead of freezing every changing fact inside model weights, **Retrieval-Augmented Generation** (RAG) embeds both the user query $q$ and external database passages $d$ as vectors, then ranks chunks by **cosine similarity** $s(q, d) = (q \\cdot d) / (\\|q\\|\\|d\\|) \\in [-1, 1]$ from [Lab M.8](#lab=contrastive-infonce-adversarial-pgd). A score near `+1` means aligned meaning, `0` means unrelated, and negative scores point in an opposing semantic direction.\n\nLook at the left (or top) panel in `RAG & Agents` view right now: three green **gold chunks** carry the true facts to the right of the dashed zero line, while nine distractors cluster near zero or point left into negative territory. Pulling a generous `Top-K = 8` chunks achieves `100%` **Recall@K** (all three gold facts captured), yet **Precision@K** drops to `37.5%` because five noisy distractors now sit inside the prompt. Those irrelevant tokens steal softmax attention mass and cause **context dilution**, degrading answer accuracy. Next, we chain retrieval and tools across multi-step autonomous workflows.",
      callout: "Retrieving past the relevant gold passages injects noisy or opposing distractors that dilute transformer attention.",
      presetPatch: { view: "rag_agent", ragTopK: 8, distractorNoise: 0.65 }
    },
    {
      id: "intro_react_agents",
      kicker: "Autonomous Tool Loops",
      title: "Compounding Error vs Tool-Verified ReAct Retries",
      body: "Slide 3 grounded a single answer in clean retrieved passages, yet real AI agents must execute long chains of $H$ sequential actions, such as reading a schema, querying a database, writing code, and running tests. Suppose each individual step succeeds with **Step Reliability** $p = 0.85$. Running blind **open-loop** without checking intermediate results requires every single step to pass without recovery, so overall survival collapses exponentially as $p^H$. Over just $H = 8$ steps, $0.85^8$ plunges to `27.2%` along the falling orange curve on the right (or bottom) panel!\n\nHow do reliable agents break this exponential cliff? A **ReAct** (Reason + Act) loop pairs each action with an external tool check (such as a compiler error or API status) that catches a failure with **Tool Verify Prob** $v = 0.90$ and triggers a retry at reliability $p$. That simple checkpoint shrinks per-step failure from $(1 - p)$ to $(1 - p)(1 - vp)$, lifting 8-step survival from `27.2%` up to `75.0%` along the blue curve at the modest cost of extra tool calls. Next, we connect these external multimodal and agent loops to what happens inside transformer activations.",
      callout: "Tool-verified ReAct retries catch intermediate errors early, breaking brittle p^H exponential decay over long horizons.",
      presetPatch: { view: "rag_agent", stepReliability: 0.85, toolVerifyProb: 0.90, horizonH: 8 }
    },
    {
      id: "intro_interpretability_link",
      kicker: "From Systems to Interpretability",
      title: "Connecting Multimodal Agents to Internal Features",
      body: "Slides 1 through 4 traced the full external pipeline of a modern Vision-Language Agent: slicing images into spatial patches without blowing up quadratic attention, filtering external RAG memory without context dilution, and verifying multi-step ReAct tool loops against compounding errors. Every bottleneck connects back to foundations from earlier labs: pairwise self-attention in [Lab L.1](#lab=transformer-attention-rope-gqa-modern-decoder), unit-sphere cosine embeddings in [Lab M.8](#lab=contrastive-infonce-adversarial-pgd), and verifiable test-time checking in [Lab L.8](#lab=reasoning-rlvr-test-time-compute-adaptive-depth).\n\nLook at the healthy operating point on screen now (`RAG Top-K = 4`, strong step reliability `0.88`, high tool verification `0.95` across a `10`-step horizon): clean retrieval keeps Precision@K high while verified retries sustain strong long-horizon reliability. Once you master how external tokens and tools compete for attention, continue to [Lab L.11](#lab=superposition-sparse-autoencoders-mechanistic-interp) to peer inside hidden layers and untangle superposed internal features using sparse autoencoders. Next, take the controls across both panels yourself.",
      callout: "Clean patch budgets, sharp RAG cutoffs, and verified ReAct retries work together to keep multimodal agents accurate.",
      presetPatch: { view: "rag_agent", ragTopK: 4, distractorNoise: 0.35, stepReliability: 0.88, toolVerifyProb: 0.95, horizonH: 10 }
    }
  ],

  steps: [
    {
      id: "step_vit_tokenization",
      title: "ViT Patch Grid & Quadratic Attention",
      body: "Right now in the `ViT Patching` view, a coarse `224 px` camera frame sliced into large `32 px` tiles produces only a `7 x 7` mosaic (`49` visual tokens) on the left (or top) panel. Combined with `64` text prompt tokens, total sequence length is only `113` tokens and pairwise attention stays tiny at `0.013M` pairs on the right (or bottom), yet fine visual details like small text or fasteners blur away inside huge squares.\n\nUse the image resolution and patch size controls (or drag the resolution handle `R` horizontally) to increase spatial visual granularity until the frame yields at least `256` visual tokens. Watch closely how rapidly the purple pairwise self-attention bar climbs as $(N_{\\text{vis}} + 64)^2$ responds.",
      tryPrompt: "Increase spatial visual granularity in ViT Patching view until the image produces at least 256 visual tokens, and observe the quadratic surge in attention pairs.",
      presetPatch: { view: "vit_patch", imageRes: 224, patchSize: 32 },
      bridgePages: [
        {
          id: "bridge_vit_1",
          kicker: "Patch Granularity",
          title: "Trading Spatial Detail for Attention FLOPs",
          body: "Every Vision-Language Model confronts a sharp geometric tradeoff between visual acuity and transformer compute. Because patch grids tile both width and height, halving patch width $P$ or doubling image side $R$ quadruples visual token count via $N_{\\text{vis}} = \\lfloor R / P \\rfloor^2$.\n\nSelf-attention then compares every token against every other token, so quadrupling visual tokens multiplies vision-to-vision attention pairs by sixteen before text prompt tokens even enter the sum. Engineers balance this cost with dynamic tiling, token merging, or downsampling projectors so high-resolution frames stay fast. Next, trigger that exact scaling jump yourself.",
          callout: "Doubling spatial grid resolution quadruples visual tokens and multiplies vision-to-vision attention pairs by 16x."
        }
      ],
      visibleControls: ["view", "imageRes", "patchSize"],
      focusHandles: ["handle_vit"],
      goal: {
        prompt: "Reach at least 256 visual tokens in ViT Patching view to capture fine spatial detail and inspect the quadratic attention surge.",
        hint: "Raise Image Res or select a finer Patch Size (or drag the R handle right) so the patch grid side reaches at least 16 tiles across.",
        check: (sim) => sim.view === "vit_patch" && computeMultimodalRagAgentsAndSae(sim).visTokens >= 256,
        progressText: (sim) => {
          const r = computeMultimodalRagAgentsAndSae(sim);
          return `Visual tokens = ${r.visTokens} (${r.gridSide}x${r.gridSide}) | Attn pairs = ${r.attnCostM.toFixed(2)}M`;
        }
      },
      takeaway: "Visual token count grows quadratically as (R/P)^2, driving a fourth-power surge in pairwise vision self-attention cost.",
      whyExplanation: "You just measured the geometric compute wall of Vision Transformers. Because patches tile both rows and columns of the image, raising resolution R or shrinking patch side P squares the increase in visual tokens N_vis = floor(R / P)^2. Feeding those extra spatial tokens into self-attention squares the total token count again, causing pairwise attention cost (N_vis + 64)^2 to jump sharply.",
      formalization: {
        label: "ViT Token & Attention Scaling",
        formula: "N_{\\text{vis}} = \\left(\\frac{R}{P}\\right)^2, \\qquad \\text{Pairs} = (N_{\\text{vis}} + N_{\\text{text}})^2",
        citations: ["dosovitskiy2021vit"]
      },
      microCheck: {
        question: "A robotics team upgrades its VLM camera input from `224 x 224` to `448 x 448` pixels while keeping a fixed `16 x 16` patch size. How do visual token count and vision-to-vision attention pairs change?",
        options: [
          "Visual tokens quadruple (`196` to `784`), multiplying vision-to-vision attention pairs by `16x`.",
          "Visual tokens double (`196` to `392`), doubling self-attention pairs.",
          "Visual tokens stay constant at `196` because patch projection layers absorb the extra pixels.",
          "Visual tokens drop by half to `98` because higher resolution needs fewer patches."
        ],
        correctIndex: 0,
        hint: "First compute $(448/16)^2$ versus $(224/16)^2$, then square the ratio for pairwise self-attention.",
        explanation: "Doubling image width multiplies both grid rows and columns by `2`, quadrupling $N_{\\text{vis}} = (R/P)^2$ from `196` to `784` and multiplying $N_{\\text{vis}}^2$ attention pairs by $4^2 = 16\\times$."
      }
    },
    {
      id: "step_rag_dilution",
      title: "RAG Retrieval & Context Dilution",
      body: "Now inspect the left (or top) panel in the `RAG & Agents` view showing twelve candidate database passages ranked by signed cosine similarity against the query. Three green **gold chunks** align strongly to the right of the dashed zero line, while orthogonal orange distractors sit near zero and opposing red distractors point left toward `-0.85`.\n\nRight now the retrieval cutoff includes ten chunks, capturing all three gold facts (`100%` Recall@K) while dragging seven irrelevant distractors into the prompt (`30%` Precision@K) and diluting attention. Tighten the retrieval cutoff (using the slider or dragging the Top-K handle) to eliminate context dilution so Precision@K climbs to at least `75%` while keeping all three gold passages.",
      tryPrompt: "Tighten the retrieval cutoff in RAG & Agents view to strip away irrelevant distractors so Precision@K reaches at least 75% while retaining all gold passages.",
      presetPatch: { view: "rag_agent", ragTopK: 10, distractorNoise: 0.35 },
      bridgePages: [
        {
          id: "bridge_rag_1",
          kicker: "Context Dilution",
          title: "From Visual Tokens to Retrieved Context",
          body: "Step 1 showed how extra image patches crowd a transformer's finite self-attention budget; retrieved text chunks create the exact same hazard. Two metrics track retrieval quality: **Recall@K** measures what fraction of all true gold facts made it into the top $K$ retrieved chunks, whereas **Precision@K** measures what fraction of the retrieved chunks are actually relevant.\n\nOnce every gold passage already sits above the cutoff line, pulling extra chunks with near-zero or negative cosine similarity cannot improve Recall@K. Instead, those distractor tokens absorb softmax attention weight and confuse generation, a failure known as **context dilution**. Next, tighten the cutoff to cut distractor noise without losing recall.",
          callout: "Once gold passages are captured, extra low-similarity chunks add zero recall while diluting transformer attention."
        }
      ],
      visibleControls: ["view", "ragTopK", "distractorNoise"],
      focusHandles: ["handle_topk"],
      goal: {
        prompt: "Eliminate RAG context dilution in RAG & Agents view so Precision@K reaches at least 75% without dropping the three gold passages.",
        hint: "Pull RAG Top-K lower (slider or Top-K drag handle) so the blue cutoff line sits tightly around the top cluster of green gold bars.",
        check: (sim) => sim.view === "rag_agent" && (sim.ragTopK ?? 0) <= 4,
        progressText: (sim) => {
          const r = computeMultimodalRagAgentsAndSae(sim);
          return `Precision@K = ${(r.precisionAtK * 100).toFixed(0)}% | Recall@K = ${(r.recallAtK * 100).toFixed(0)}%`;
        }
      },
      takeaway: "Tightening RAG retrieval near the true relevant passage count maximizes factual grounding by cutting distractor dilution.",
      whyExplanation: "You just resolved the classic RAG precision-versus-recall tradeoff. Under low embedding noise, all three gold passages already sit at the very top of the cosine ranking. Pulling the retrieval cutoff tighter sheds six irrelevant distractors from the prompt window, holding Recall@K at 100% while lifting Precision@K from 30% to 75% or higher so softmax attention concentrates on factual evidence.",
      formalization: {
        label: "Precision & Recall at K",
        formula: "\\text{Precision@K} = \\frac{|\\text{Gold} \\cap \\text{Top-}K|}{K}, \\qquad \\text{Recall@K} = \\frac{|\\text{Gold} \\cap \\text{Top-}K|}{|\\text{Gold}|}",
        citations: ["lewis2020rag"]
      },
      microCheck: {
        question: "On a knowledge-intensive benchmark with 3 relevant documents in a large corpus, why does end-to-end RAG answer accuracy often peak around `Top-K = 3` to `5` and decline when retrieving `Top-K = 12`?",
        options: [
          "Recall@K saturates at `100%` once the 3 gold passages are included, while extra low-scoring distractors absorb softmax attention mass and dilute grounding.",
          "Cosine similarity automatically flips sign to negative for every passage ranked past `K = 4`.",
          "Increasing `K` forces the dense embedding model to discard half of its vector dimensions.",
          "Retriever indices delete gold chunks from the database whenever `K` exceeds `6`."
        ],
        correctIndex: 0,
        hint: "Track what happens separately to Recall@K and Precision@K after all three gold passages are already inside the window.",
        explanation: "Once all gold evidence is inside the prompt, raising `K` adds only noisy distractors. Those extra tokens compete for attention weight and degrade generation accuracy."
      }
    },
    {
      id: "step_react_horizon",
      title: "Multi-Step ReAct Agent Reliability",
      body: "Now focus on the right (or bottom) panel in `RAG & Agents` view plotting end-to-end task survival across workflow horizons `H = 1` to `12` steps. With strong per-step reliability (`0.88`) and a reliable tool verifier (`0.95`), both curves still look close over a short `3`-step task: unverified open-loop sits at `68.1%` (orange) while tool-verified ReAct sits at `94.2%` (blue).\n\nWhy do short demos mislead teams about autonomous agent reliability? Compounding failure grows exponentially with chain length. Extend the workflow horizon (using the slider or dragging the horizon handle right) into a long multi-step regime where blind open-loop reliability plunges below `40%` while tool-verified ReAct sustains over `80%` success.",
      tryPrompt: "Extend the multi-step workflow horizon in RAG & Agents view until unverified open-loop reliability plunges below 40% while tool-verified ReAct stays above 80%.",
      presetPatch: { view: "rag_agent", horizonH: 3, stepReliability: 0.88, toolVerifyProb: 0.95 },
      bridgePages: [
        {
          id: "bridge_agent_1",
          kicker: "Agent Reliability",
          title: "Compounding Errors Across Multi-Step Horizons",
          body: "In Step 2 we kept retrieved facts clean for a single answer; now an autonomous agent must chain multiple tool calls together across $H$ sequential steps. Without runtime feedback, one bad API call or syntax bug corrupts every downstream step, so open-loop execution passes only if all $H$ steps succeed independently: $P_{\\text{open}}(H) = p^H$.\n\nInterleaving deterministic tool checks inside a **ReAct** loop catches a failed action with probability $v$ and retries it at reliability $p$, shrinking effective per-step failure from $(1 - p)$ to $(1 - p)(1 - vp)$. The honest engineering tradeoff is extra tool latency and token cost on retried steps, paid to turn brittle exponential decay into steady long-horizon execution. Next, stress-test that gap over longer chains.",
          callout: "Verification checkpoints intercept step errors before they compound downstream, protecting long-horizon success."
        }
      ],
      visibleControls: ["view", "stepReliability", "toolVerifyProb", "horizonH"],
      focusHandles: ["handle_horizon"],
      goal: {
        prompt: "Stress-test the agent over a long horizon in RAG & Agents view where unverified open-loop survival falls below 40% while tool-verified ReAct remains above 80%.",
        hint: "Increase Horizon H Steps (slider or right-panel drag handle) until the orange open-loop curve drops steeply below 40%.",
        check: (sim) => sim.view === "rag_agent" && (sim.horizonH ?? 0) >= 8,
        progressText: (sim) => {
          const r = computeMultimodalRagAgentsAndSae(sim);
          return `Open-loop = ${(r.openLoopHorizonH * 100).toFixed(1)}% | ReAct retry = ${(r.reactRetryHorizonH * 100).toFixed(1)}% (H = ${sim.horizonH})`;
        }
      },
      takeaway: "Tool-verified ReAct retries suppress per-step failure rates, turning steep open-loop decay into robust long-horizon execution.",
      whyExplanation: "You just exposed why short 3-step demos hide agent fragility. Extending the workflow to 8 or more steps lets compounding errors crush unverified open-loop reliability (0.88^8 = 36.0%), whereas catching 95% of step failures and retrying lifts single-step survival to 98.03% and sustains 85.3% end-to-end completion.",
      formalization: {
        label: "Verified ReAct Horizon Survival",
        formula: "P_{\\text{retry}}(H) = \\left[1 - (1 - p)(1 - v \\cdot p)\\right]^H",
        citations: ["yao2023react"]
      },
      microCheck: {
        question: "An autonomous coding agent achieves `p = 0.85` single-step accuracy. Adding a compiler check (`v = 0.90`) that retries a failed step once improves 10-step reliability by changing per-step failure how?",
        options: [
          "It removes the need to run intermediate steps by predicting the final output in one shot.",
          "It replaces raw per-step failure $(1 - p) = 0.15$ with $(1 - p)(1 - vp) \\approx 0.035$, curbing exponential decay across all 10 steps.",
          "It changes image-patch self-attention scaling from quadratic to linear.",
          "It guarantees `100%` task completion even when single-step accuracy is `p = 0`."
        ],
        correctIndex: 1,
        hint: "A step fails after one verified retry only if the first try fails AND either the verifier misses it or the retry fails too.",
        explanation: "With verification probability $v$, a first-try failure $(1 - p)$ is recovered with probability $vp$, leaving residual per-step failure $(1 - p)(1 - vp)$ and boosting 10-step survival dramatically."
      }
    }
  ],

  masteryQuiz: [
    {
      id: "q1_vit_patches",
      title: "Vision Transformer Patch Count",
      question: "A Vision Transformer slices a `224 x 224` pixel camera image into non-overlapping `16 x 16` pixel patches. How many spatial visual tokens enter the transformer sequence?",
      options: [
        "14 tokens (`14 x 1`)",
        "196 tokens (`14 x 14`)",
        "256 tokens (`16 x 16`)",
        "448 tokens (`28 x 16`)"
      ],
      correctIndex: 1,
      hint: "Find how many patches fit along one edge ($R / P$), then square it for the 2D grid.",
      explanation: "Each side holds $224 / 16 = 14$ patches, so tiling both width and height yields $N_{\\text{vis}} = 14^2 = 196$ spatial visual tokens."
    },
    {
      id: "q2_vit_quadratic",
      title: "Quadratic Visual Attention Scaling",
      question: "Why does doubling image resolution from `224 px` to `448 px` at fixed patch size create a steep compute bottleneck inside a Vision-Language Model?",
      options: [
        "Linear patch projection matrices must be retrained from scratch for every new image.",
        "Text prompt tokens automatically double whenever image resolution doubles.",
        "Cosine similarity scores turn negative once resolution passes `336 px`.",
        "Visual tokens quadruple (`4x`) as $(R/P)^2$, which drives pairwise self-attention interactions up roughly `16x`."
      ],
      correctIndex: 3,
      hint: "Combine 2D grid scaling $N = (R/P)^2$ with $O(N^2)$ pairwise self-attention.",
      explanation: "Doubling image side $R$ quadruples $N_{\\text{vis}} = (R/P)^2$, and pairwise self-attention scales as $N^2$, multiplying vision attention interactions by $4^2 = 16\\times$."
    },
    {
      id: "q3_rag_dilution",
      title: "RAG Context Dilution Mechanism",
      question: "A RAG system retrieves `Top-K = 10` passages for a query that has only `3` relevant gold facts in the index. Why can lowering `Top-K` to `4` actually improve final answer accuracy?",
      options: [
        "Lowering `K` increases the vector dimensionality of the embedding model.",
        "Lowering `K` forces the ViT encoder to switch to finer `14 px` patches.",
        "Cutting irrelevant distractors raises Precision@K without losing Recall@K, stopping noisy tokens from diluting transformer softmax attention.",
        "Lowering `K` deletes all positional embeddings from the decoder."
      ],
      correctIndex: 2,
      hint: "Ask what extra chunks beyond the 3 gold facts contribute to Recall@K versus attention noise.",
      explanation: "Once all gold facts sit above the cutoff, additional passages add zero recall while injecting distractor tokens that steal softmax attention mass from factual evidence."
    },
    {
      id: "q4_negative_cosine",
      title: "Interpreting Signed Cosine Retrieval Scores",
      question: "In the RAG cosine ranking chart, several red distractor bars extend to the left of the dashed zero line (negative cosine similarity). What does a negative score mean geometrically?",
      options: [
        "The passage's normalized embedding vector points in an opposing semantic direction to the query vector ($q \\cdot d < 0$).",
        "The passage contains corrupted image pixels that failed patch projection.",
        "The vector database suffered a floating-point division-by-zero error.",
        "The passage is guaranteed to be a gold ground-truth document."
      ],
      correctIndex: 0,
      hint: "Recall that cosine similarity $q \\cdot d / (\\|q\\|\\|d\\|)$ equals $\\cos(\\theta)$ for angle $\\theta$ between vectors.",
      explanation: "Cosine similarity spans $[-1, +1]$. Scores near `+1` align with the query, scores near `0` are orthogonal (unrelated), and negative scores indicate vectors pointing past $90^\\circ$ in an opposing direction."
    },
    {
      id: "q5_react_reliability",
      title: "Compounding Open-Loop Error",
      question: "An unverified open-loop agent executes a 6-step workflow where each independent step has reliability `p = 0.85`. What is its theoretical probability of completing the full workflow without error?",
      options: [
        "`0.85 * 6 = 5.10` (`510%`)",
        "`0.85^6 = 0.377` (`37.7%`)",
        "`1 - 0.85^6 = 0.623` (`62.3%`)",
        "`0.85 / 6 = 0.142` (`14.2%`)"
      ],
      correctIndex: 1,
      hint: "All six independent steps must succeed consecutively: multiply step probabilities as $p^H$.",
      explanation: "Without verification or recovery, every step must succeed independently, so end-to-end reliability decays exponentially as $p^H = 0.85^6 \\approx 37.7\\%$."
    },
    {
      id: "q6_tool_verification",
      title: "Why ReAct Checkpoints Beat Blind Execution",
      question: "Why does adding deterministic tool verification checkpoints inside a ReAct loop dramatically extend the reliable operating horizon of an autonomous agent?",
      options: [
        "Because tool checks execute in zero latency and skip LLM forward passes.",
        "Because tool verification increases the number of ViT patches extracted per camera frame.",
        "Because catching a failed step immediately and retrying shrinks effective per-step failure from $(1 - p)$ to $(1 - p)(1 - vp)$ before errors compound downstream.",
        "Because ReAct removes all retrieved RAG passages from the context window."
      ],
      correctIndex: 2,
      hint: "Compare how a single mistake propagates in open-loop execution versus a verified retry loop.",
      explanation: "Detecting failed tool calls at each step with probability $v$ and retrying at reliability $p$ reduces effective per-step failure to $(1 - p)(1 - vp)$, sharply flattening horizon decay."
    }
  ],

  diveDeeper: [
    {
      id: "dd-intro-vit-patch",
      slideId: "intro_vit_patch",
      title: "ViT Patch Embedding Geometry and Projection FLOPs",
      category: "architecture",
      markdown: "Dosovitskiy et al. (2021) replaced convolutional stems with a single strided linear patch projection $E \\in \\mathbb{R}^{(3 P^2) \\times d}$ (implemented as a `P x P` stride-`P` convolution). Slicing an $R \\times R \\times 3$ RGB image yields $N_{\\text{vis}} = \\lfloor R / P \\rfloor^2$ tokens. Notice an interesting invariance: linear patch-projection FLOPs equal $2 N_{\\text{vis}} (3 P^2 d) = 6 R^2 d$, which depends only on total image pixels $R^2$ and stays constant with patch size $P$, whereas downstream attention grows sharply as $P$ shrinks.",
      formula: "N_{\\text{vis}} = \\left\\lfloor \\frac{R}{P} \\right\\rfloor^2, \\qquad \\text{FLOPs}_{\\text{proj}} = 2 N_{\\text{vis}} (3 P^2 d) \\approx 6 R^2 d",
      citations: ["dosovitskiy2021vit"]
    },
    {
      id: "dd-intro-vit-quadratic",
      slideId: "intro_vit_quadratic",
      title: "Fourth-Power Resolution Scaling and VLM Token Compression",
      category: "systems",
      markdown: "Because self-attention computes $QK^\\top \\in \\mathbb{R}^{N \\times N}$ over $N = N_{\\text{vis}} + N_{\\text{text}}$, vision-to-vision attention FLOPs scale as $O(N_{\\text{vis}}^2) = O((R/P)^4)$ with image side length $R$. Doubling $R$ raises vision attention `16x` and KV-cache memory `4x`. Modern VLMs (LLaVA-NeXT, PaliGemma, Qwen-VL) curb this cost via spatial `2 x 2` pixel-unshuffle projectors, Perceiver resamplers, or windowed vision encoders before projecting into the LLM.",
      formula: "\\text{AttnPairs}(R, P) = \\left(\\left\\lfloor\\frac{R}{P}\\right\\rfloor^2 + N_{\\text{text}}\\right)^2 = \\Theta\\!\\left(\\frac{R^4}{P^4}\\right)",
      citations: ["dosovitskiy2021vit", "llava2023", "paligemma2024"]
    },
    {
      id: "dd-intro-rag-dilution",
      slideId: "intro_rag_dilution",
      title: "Dual-Encoder Cosine Geometry and Softmax Attention Dilution",
      category: "theory",
      markdown: "Dense Passage Retrieval (Lewis et al., 2020) maps queries and documents onto the unit hypersphere $\\mathbb{S}^{d-1}$ via contrastive InfoNCE training so $s(q, d) = q \\cdot d \\in [-1, 1]$. Inside the downstream LLM, concatenating $K$ retrieved chunks exposes all $K$ passages to the same softmax denominator $\\sum_{j} \\exp(q_\\text{attn} \\cdot k_j / \\sqrt{d_h})$. Adding $D$ irrelevant distractors inflates that denominator by $D$ nonzero terms, reducing the attention weight on gold tokens (`context dilution`) and exacerbating lost-in-the-middle degradation.",
      formula: "\\alpha_{\\text{gold}} = \\frac{\\sum_{g \\in \\text{Gold}} e^{z_g}}{\\sum_{g \\in \\text{Gold}} e^{z_g} + \\sum_{d \\in \\text{Dist}(K)} e^{z_d}}",
      citations: ["lewis2020rag", "vaswani2017attention"]
    },
    {
      id: "dd-intro-react-agents",
      slideId: "intro_react_agents",
      title: "Stochastic Horizon Survival Under Single-Retry Tool Verification",
      category: "theory",
      markdown: "Model each ReAct step as an initial attempt succeeding with probability $p$. If it fails (probability $1 - p$), the external tool verifier detects the error with sensitivity $v$ and triggers one retry that succeeds with probability $p$. Thus a step succeeds with probability $p_{\\text{eff}} = p + (1 - p) v p = 1 - (1 - p)(1 - vp)$. Across $H$ independent steps, survival scales as $p_{\\text{eff}}^H$, turning exponential collapse $p^H$ into high long-horizon reliability whenever $v$ is close to `1`.",
      formula: "p_{\\text{eff}} = p + (1 - p) v p = 1 - (1 - p)(1 - v p), \\qquad P_{\\text{retry}}(H) = p_{\\text{eff}}^H",
      citations: ["yao2023react"]
    },
    {
      id: "dd-intro-interp-link",
      slideId: "intro_interpretability_link",
      title: "From External Grounding Loops to Internal Feature Superposition",
      category: "architecture",
      markdown: "Multimodal tokenization, RAG retrieval, and ReAct tool loops govern what evidence enters the transformer externally and how actions are verified against the world. Inside the residual stream, however, networks compress far more concepts than hidden dimensions via **superposition** (Elhage et al., 2022). Continue to [Lab L.11](#lab=superposition-sparse-autoencoders-mechanistic-interp) to explore how overcomplete Sparse Autoencoders untangle polysemantic neurons into interpretable monosemantic features.",
      formula: "x \\approx \\sum_{i=1}^M f_i(x)\\, W_{\\text{dec}, i}, \\qquad M \\gg d, \\;\\; \\|f(x)\\|_0 \\ll d",
      citations: ["elhage2022superposition", "radford2021clip"]
    },
    {
      id: "dd-bridge-vit-1",
      slideId: "bridge_vit_1",
      title: "Multimodal Alignment Projectors: CLIP Encoders to LLM Token Space",
      category: "architecture",
      markdown: "Vision-Language Models such as LLaVA and PaliGemma typically couple a contrastively pretrained ViT encoder (CLIP or SigLIP) with a pretrained decoder LLM through a lightweight MLP projector $W_{\\text{proj}}: \\mathbb{R}^{d_{\\text{vis}}} \\to \\mathbb{R}^{d_{\\text{llm}}}$. Freezing the vision backbone during initial alignment aligns visual patch embeddings directly into the LLM's word-embedding geometry so cross-modal attention can query image patches and text words identically.",
      formula: "H_{\\text{prompt}} = \\big[ W_{\\text{proj}}(Z_{\\text{vis}}) \\;\\|\\; E_{\\text{text}}(X_{\\text{text}}) \\big] \\in \\mathbb{R}^{(N_{\\text{vis}} + N_{\\text{text}}) \\times d_{\\text{llm}}}",
      citations: ["radford2021clip", "llava2023", "paligemma2024"]
    },
    {
      id: "dd-step-vit-tokenization",
      slideId: "step_vit_tokenization",
      title: "KV-Cache Footprint of High-Resolution Images in Multi-Turn VLMs",
      category: "systems",
      markdown: "Beyond prefill FLOPs, every visual patch token occupies permanent slots in the decoder's KV cache for the entire conversation. At `448 px` / `14 px`, a single camera frame injects `1,024` tokens into the KV cache, equivalent to roughly `750` words of text; in a multi-frame video or robotics stream at `10 Hz`, unpooled ViT patches would exhaust context limits in seconds. That is why embodied VLAs apply token merging, spatial pooling, or temporal KV eviction.",
      formula: "\\Delta M_{\\text{KV, frame}} = N_{\\text{vis}} \\cdot (2 L H_{\\text{kv}} d_h b_{\\text{dtype}})",
      citations: ["dosovitskiy2021vit", "xiao2024streamingllm"]
    },
    {
      id: "dd-bridge-rag-1",
      slideId: "bridge_rag_1",
      title: "Two-Stage Retrieve-and-Rerank Pipelines for High Precision@K",
      category: "systems",
      markdown: "Bi-encoder cosine search is blazingly fast across millions of chunks (using HNSW or IVF-PQ approximate nearest neighbors), yet independent query and document encoding misses fine-grained word interactions. Production RAG stacks therefore use a **two-stage funnel**: retrieve a broad `Top-50` candidate pool via cosine similarity for near-`100%` recall, then score those `50` pairs with a cross-encoder **reranker** and keep only the crisp `Top-3` to `Top-5` passages for the LLM prompt.",
      formula: "\\mathcal{D}_{\\text{final}} = \\text{Top-}K_{\\text{rerank}}\\Big(\\text{Top-}M_{\\text{cos}}(q, \\mathcal{C})\\Big), \\quad K \\ll M",
      citations: ["lewis2020rag"]
    },
    {
      id: "dd-step-rag-dilution",
      slideId: "step_rag_dilution",
      title: "Distractor Noise, Ranking Inversion, and Calibration Cutoffs",
      category: "theory",
      markdown: "When embedding distractor noise rises, random perturbations can push irrelevant chunks above gold passages (`ranking inversion`), forcing systems to raise `Top-K` just to keep Recall@K intact at the cost of lower Precision@K. Rather than fixing a rigid integer $K$, calibrated RAG systems combine a maximum cap $K_{\\max}$ with a minimum cosine similarity threshold $\\tau$ so low-confidence or negative-cosine distractors are rejected automatically.",
      formula: "\\mathcal{D}_{\\text{kept}} = \\left\\{ d_j \\in \\text{Top-}K_{\\max} \\;:\\; s(q, d_j) \\ge \\tau \\right\\}",
      citations: ["lewis2020rag"]
    },
    {
      id: "dd-bridge-agent-1",
      slideId: "bridge_agent_1",
      title: "Expected Tool Calls and Latency Cost of ReAct Retries",
      category: "systems",
      markdown: "Verification improves reliability at a quantifiable latency cost. Under single-retry ReAct, each step always executes `1` initial attempt plus `1` verifier check, and triggers a retry with probability $(1 - p)v$. Thus expected attempts per step equal $1 + (1 - p)v$, which is only `1.11` attempts when $p = 0.88, v = 0.95$. Paying an `11%` latency overhead to more than double 8-step completion (`36.0%` to `85.3%`) is one of the highest-leverage systems trades in agent engineering.",
      formula: "\\mathbb{E}[\\text{Attempts per step}] = 1 + (1 - p) v, \\qquad \\text{Effective Gain} = \\frac{P_{\\text{retry}}(H)}{p^H}",
      citations: ["yao2023react"]
    },
    {
      id: "dd-step-react-horizon",
      slideId: "step_react_horizon",
      title: "Multi-Retry Geometric Bounds and Correlated Failure Limits",
      category: "theory",
      markdown: "Allowing up to $R$ independent retries per verified step shrinks per-step failure further to $(1 - p)(1 - v + v(1 - p))^R$ when verifier checks are reliable. However, real-world agent failures are rarely purely independent: if the model holds a persistent misconception or hits a broken API, retrying the exact same prompt yields correlated errors. Combining tool error messages (execution feedback) with diverse re-planning breaks error correlation in practical ReAct systems.",
      formula: "P_{\\text{fail, } R\\text{ retries}} = (1 - p)\\big(1 - v p\\big)^R \\quad (\\text{independent retries})",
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
      const minScore = -1.0;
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
