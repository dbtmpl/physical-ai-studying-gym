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
      id: "intro-0-overview",
      kicker: "Big Picture",
      title: "Overview: VLMs, RAG & Agents",
      body: "Real-world AI systems do far more than chat in plain text: they see through cameras, search external documents, and call software tools in multi-step loops. In this lab, you will explore the three engineering bottlenecks that govern multimodal agents: turning images into visual tokens without blowing up attention, retrieving facts without drowning the prompt in noise, and verifying multi-step tool calls so small errors do not compound.",
      callout: "Explore Vision Transformer patch tokenization, quadratic attention cost, RAG distractor dilution, and tool-verified ReAct agent horizons.",
      camera: { scale: 1.03 }
    },
    {
      id: "intro_vit_patch",
      kicker: "Multimodal Tokenization",
      title: "Slicing Images Into Vision Transformer Patches",
      body: "Start with vision. A camera image looks smooth to your eyes, yet a Transformer only reads sequences of discrete vectors called tokens. Feeding every raw pixel of a `224 x 224` photo as its own token would create over `50,000` tokens and choke self-attention immediately. A **Vision Transformer (ViT)** solves this by slicing an $R \\times R$ image into a tiled mosaic of $P \\times P$ squares, flattening each tile, and projecting it into one visual token.\n\nThat grid yields $N_{\\text{vis}} = \\lfloor R / P \\rfloor^2$ visual tokens that enter the Transformer beside $N_{\\text{text}} = 64$ text prompt tokens. On screen right now in `ViT Patching` view, the left (or top) panel overlays a `14 x 14` grid (`196` visual tokens at `224 px` and `16 px` patches) with a resolution handle `R` below. The right (or bottom) panel compares visual vs text token share and total attention pairs. Next, we see how fast finer detail collides with the quadratic compute wall.",
      callout: "ViT patch tokenization turns a 2D image into (R/P)^2 discrete tokens that join text inside one transformer.",
      presetPatch: { view: "vit_patch", imageRes: 224, patchSize: 16 }
    },
    {
      id: "intro_vit_quadratic",
      kicker: "Attention Compute Wall",
      title: "Why Doubling Resolution Multiplies Attention Over 17x",
      body: "Slide 1 showed how `16 px` patch tiling keeps a `224 px` frame compact at `196` visual tokens. Now suppose a robot or document reader needs to read tiny screws or small print, so you double image width $R$ to `448 px` and shrink patch size $P$ to `14 px`. Because tiling spans both height and width, the mosaic jumps from `14 x 14` (`196` tokens) to `32 x 32` (`1,024` visual tokens).\n\nNow recall self-attention from [Lab L.1](#lab=transformer-attention-rope-gqa-modern-decoder): every token scores against every other token in the prompt. With `64` text tokens added ($N = N_{\\text{vis}} + N_{\\text{text}}$), pairwise attention scores scale as $N^2$. Quick gut check: doubling $R$ alone quadruples $N_{\\text{vis}}$ and multiplies vision-to-vision attention by $4^2 = 16\\times$!\n\nOn the right (or bottom) purple bars, total attention pairs leap from `0.068M` ($260^2$) to `1.184M` ($1088^2$), over `17x` higher. That steep fourth-power wall explains why Vision-Language Models pool or compress visual tokens before feeding them to the LLM. Next, we see a remarkably similar attention-crowding trap when retrieving external text.",
      callout: "Higher visual detail multiplies spatial tokens by (R/P)^2, driving pairwise self-attention compute up quadratically.",
      presetPatch: { view: "vit_patch", imageRes: 448, patchSize: 14 }
    },
    {
      id: "intro_rag_dilution",
      kicker: "Retrieval-Augmented Generation",
      title: "Cosine Ranking and RAG Context Dilution",
      body: "Slide 2 showed how surplus image patches crowd a transformer's fixed attention budget. Pulling external documents into the prompt creates the exact same hazard. **Retrieval-Augmented Generation (RAG)** turns query $q$ and database chunks $d$ into vectors and ranks them by **cosine similarity** $s(q, d) = (q \\cdot d) / (\\|q\\|\\|d\\|) \\in [-1, 1]$ from [Lab M.8](#lab=contrastive-infonce-adversarial-pgd): `+1` means aligned meaning, `0` unrelated, and negative opposing.\n\nLook at the left panel in `RAG & Agents` view right now: three green **gold chunks** point right of the dashed zero line, while nine distractors cluster near zero or point left. Two metrics measure retrieval quality: **Recall@K** $= |\\text{Gold} \\cap \\text{Top-}K| / |\\text{Gold}|$ (how many true facts you caught) and **Precision@K** $= |\\text{Gold} \\cap \\text{Top-}K| / K$ (how clean the prompt stays).\n\nGut check: setting `Top-K = 8` captures `100%` Recall@K, yet Precision@K drops to `3/8 = 37.5%`. Those five extra distractors add nonzero mass to the softmax denominator, stealing weight from true facts (**context dilution**). Next, we chain retrieval and tools across multi-step agent loops.",
      callout: "Retrieving past the relevant gold passages injects noisy or opposing distractors that dilute transformer attention.",
      presetPatch: { view: "rag_agent", ragTopK: 8, distractorNoise: 0.65 }
    },
    {
      id: "intro_react_agents",
      kicker: "Autonomous Tool Loops",
      title: "Compounding Error vs Tool-Verified ReAct Retries",
      body: "Slide 3 grounded a single reply in clean passages, yet real agents chain $H$ sequential actions together, like reading a schema, querying a database, and running tests. If each independent step succeeds with **Step Reliability** $p = 0.85$, blind **open-loop** execution needs all $H$ steps to succeed with no recovery. Survival decays exponentially as $P_{\\text{open}}(H) = p^H$: by step `8`, `0.85^8` plunges to just `27.2%` along the falling orange curve on the right panel.\n\nHow do we break that exponential cliff? Pair every action with an external check (like a compiler or API status) inside a **ReAct** (Reason + Act) loop. When a step fails (probability $1 - p$), the tool catches the bug with **Tool Verify Prob** $v = 0.90$ and triggers a retry at reliability $p$.\n\nThat checkpoint cuts per-step failure from $(1 - p)$ to $(1 - p)(1 - vp)$, yielding $P_{\\text{retry}}(H) = [1 - (1 - p)(1 - vp)]^H$. Gut check: at $v = 0$ (no check) this collapses back to $p^H$; at $v = 0.90$, 8-step survival jumps from `27.2%` to `75.0%` along the blue curve for a modest latency fee. Next, we connect these external agent loops to internal transformer features.",
      callout: "Tool-verified ReAct retries catch intermediate errors early, breaking brittle p^H exponential decay over long horizons.",
      presetPatch: { view: "rag_agent", stepReliability: 0.85, toolVerifyProb: 0.90, horizonH: 8 }
    },
    {
      id: "intro_interpretability_link",
      kicker: "From Systems to Interpretability",
      title: "Connecting Multimodal Agents to Internal Features",
      body: "Slides 1 through 4 traced the full external pipeline of a modern Vision-Language Agent: slicing images into patches without blowing up quadratic attention, filtering RAG context without dilution, and verifying ReAct tool loops against compounding errors. Every piece connects back to earlier foundations: pairwise self-attention ([Lab L.1](#lab=transformer-attention-rope-gqa-modern-decoder)), cosine embeddings ([Lab M.8](#lab=contrastive-infonce-adversarial-pgd)), and verifiable checking ([Lab L.8](#lab=reasoning-rlvr-test-time-compute-adaptive-depth)).\n\nLook at the balanced operating point on screen now (`RAG Top-K = 4`, step reliability `0.88`, tool verification `0.95` across `10` steps): tight retrieval keeps Precision@K sharp while verified retries protect long-horizon reliability. Once you master how external tokens and tools compete for attention, continue to [Lab L.11](#lab=superposition-sparse-autoencoders-mechanistic-interp) to peer inside hidden layers and untangle superposed features with sparse autoencoders. Next, take the controls across both panels yourself.",
      callout: "Clean patch budgets, sharp RAG cutoffs, and verified ReAct retries work together to keep multimodal agents accurate.",
      presetPatch: { view: "rag_agent", ragTopK: 4, distractorNoise: 0.35, stepReliability: 0.88, toolVerifyProb: 0.95, horizonH: 10 }
    }
  ],

  steps: [
    {
      id: "step_vit_tokenization",
      title: "ViT Patch Grid & Quadratic Attention",
      body: "Right now in `ViT Patching` view, a coarse `224 px` camera frame sliced into `32 px` tiles produces only a `7 x 7` mosaic (`49` visual tokens) on the left panel. Combined with `64` text tokens, total prompt length is `113` tokens and pairwise self-attention sits at just `0.013M` pairs on the right, yet small text or fasteners blur away inside wide tiles.\n\nA robotics engineer needs at least `256` visual tokens per frame to read fine gauge labels and estimates that multiplying visual tokens by roughly `5x` (`49` to `>= 256`) will raise pairwise self-attention cost by roughly the same `5x` factor. Test that linear-cost estimate in `ViT Patching` view by reaching at least `256` visual tokens and inspecting the actual jump in purple attention pairs.",
      tryPrompt: "Test the linear attention-cost estimate in ViT Patching view by reaching at least `256` visual tokens and observing the actual surge in pairwise attention.",
      presetPatch: { view: "vit_patch", imageRes: 224, patchSize: 32 },
      bridgePages: [
        {
          id: "bridge_vit_1",
          kicker: "Patch Granularity",
          title: "Trading Spatial Detail for Attention FLOPs",
          body: "Every Vision-Language Model confronts a sharp geometric tradeoff between visual acuity and transformer compute. Because patch grids tile both width and height, halving patch width $P$ or doubling image side $R$ quadruples visual token count via $N_{\\text{vis}} = \\lfloor R / P \\rfloor^2$.\n\nSelf-attention then compares every token against every other token, so quadrupling visual tokens multiplies vision-to-vision attention pairs by sixteen before text prompt tokens even enter the sum. Engineers balance this cost with dynamic tiling, token merging, or downsampling projectors so high-resolution frames stay fast. Next, test whether attention really scales linearly with visual token count.",
          callout: "Doubling spatial grid resolution quadruples visual tokens and multiplies vision-to-vision attention pairs by 16x."
        }
      ],
      visibleControls: ["view", "imageRes", "patchSize"],
      focusHandles: ["handle_vit"],
      goal: {
        prompt: "Reach at least `256` visual tokens in ViT Patching view to measure the resulting pairwise attention surge.",
        hint: "In $N_{\\text{vis}} = \\lfloor R / P \\rfloor^2$, what minimum grid side $\\lfloor R / P \\rfloor$ yields at least `256` visual tokens, and how does $(N_{\\text{vis}} + 64)^2$ grow compared to `113^2`?",
        check: (sim) => sim.view === "vit_patch" && computeMultimodalRagAgentsAndSae(sim).visTokens >= 256,
        progressText: (sim) => {
          const r = computeMultimodalRagAgentsAndSae(sim);
          return `Visual tokens = ${r.visTokens} (${r.gridSide}x${r.gridSide}) | Attn pairs = ${r.attnCostM.toFixed(2)}M`;
        }
      },
      takeaway: "Visual token count scales quadratically as (R/P)^2, driving a fourth-power surge in pairwise vision self-attention cost.",
      whyExplanation: "You just refuted the linear attention-cost estimate and measured the ViT geometric wall. Because tiles span both rows and columns, finer spatial grids square visual tokens via N_vis = floor(R/P)^2, and self-attention squares total sequence length again as (N_vis + 64)^2. Reaching 256 or more visual tokens pushes attention pairs from 0.013M past 0.10M (nearly 8x higher, and over 90x higher at 1,024 tokens) while bloating decoder KV cache linearly with N_vis. The honest tradeoff is that spatial pooling projectors curb cost at the expense of fine local acuity.",
      formalization: {
        label: "ViT Token & Attention Scaling",
        formula: "N_{\\text{vis}} = \\left(\\frac{R}{P}\\right)^2, \\qquad \\text{Pairs} = (N_{\\text{vis}} + N_{\\text{text}})^2",
        citations: ["dosovitskiy2021vit"]
      },
      microCheck: {
        question: "A VLM keeps patch size fixed at `16 x 16` pixels while doubling camera input resolution from `224 x 224` to `448 x 448` pixels. How do linear patch-projection FLOPs ($6 R^2 d$) and vision-to-vision self-attention pairs ($N_{\\text{vis}}^2$) each scale?",
        options: [
          "Both linear patch-projection FLOPs and vision-to-vision attention pairs quadruple (`4x`).",
          "Linear patch-projection FLOPs quadruple (`4x`, tracking pixel area $R^2$), whereas vision-to-vision attention pairs jump `16x` (tracking $(R/P)^4$).",
          "Linear patch-projection FLOPs stay constant while vision-to-vision attention pairs double (`2x`).",
          "Both scale by `16x` because every pixel is projected independently against every other pixel."
        ],
        correctIndex: 1,
        hint: "Compare how total image pixels $R^2$ versus squared visual token count $[(R/P)^2]^2 = (R/P)^4$ respond when $R$ doubles?",
        explanation: "Doubling image width $R$ quadruples total pixel count $R^2$ (multiplying linear patch projection FLOPs $6 R^2 d$ by `4x`), while quadrupling $N_{\\text{vis}} = (R/P)^2$ from `196` to `784` multiplies pairwise vision attention $N_{\\text{vis}}^2$ by $4^2 = 16\\times$."
      }
    },
    {
      id: "step_rag_dilution",
      title: "RAG Retrieval & Context Dilution",
      body: "Now inspect the left panel in `RAG & Agents` view showing twelve candidate database passages ranked by signed cosine similarity against the query. Three green **gold chunks** align right of the dashed zero line, while orthogonal orange distractors cluster near zero and opposing red distractors point left toward `-0.85`. Currently at `Top-K = 10`, Recall@K is `100%` yet Precision@K is only `30%`.\n\nA search engineer argues that retrieving `10` chunks can never hurt generation compared to a tighter cutoff because all three gold facts are included and the transformer can simply ignore irrelevant text. Challenge that 'extra chunks are free' claim by finding a retrieval regime that keeps `100%` Recall@K while raising Precision@K to at least `75%`.",
      tryPrompt: "Challenge the 'extra chunks are free' claim in RAG & Agents view by preserving `100%` Recall@K while raising Precision@K to at least `75%`.",
      presetPatch: { view: "rag_agent", ragTopK: 10, distractorNoise: 0.35 },
      bridgePages: [
        {
          id: "bridge_rag_1",
          kicker: "Context Dilution",
          title: "From Visual Tokens to Retrieved Context",
          body: "Step 1 showed how extra image patches crowd a transformer's finite self-attention budget; retrieved text chunks create the same hazard. **Recall@K** $= |\\text{Gold} \\cap \\text{Top-}K| / |\\text{Gold}|$ tracks how many true facts enter the prompt, while **Precision@K** $= |\\text{Gold} \\cap \\text{Top-}K| / K$ tracks what fraction of the prompt is actually relevant.\n\nOnce every gold passage already sits above the cutoff line, adding low-similarity chunks yields zero extra recall while adding nonzero terms to the softmax attention denominator, diluting weight on true evidence. Next, find the precision-recall operating point that eliminates distractor dilution.",
          callout: "Once gold passages are captured, extra low-similarity chunks add zero recall while diluting transformer attention."
        }
      ],
      visibleControls: ["view", "ragTopK", "distractorNoise"],
      focusHandles: ["handle_topk"],
      goal: {
        prompt: "Preserve all three gold passages (`100%` Recall@K) in RAG & Agents view while lifting Precision@K to at least `75%`.",
        hint: "With all `3` gold passages ranked near the top of the list, what is the largest cutoff $K$ that satisfies $\\text{Precision@K} = 3 / K \\ge 0.75$ without dropping a gold chunk?",
        check: (sim) => sim.view === "rag_agent" && (sim.ragTopK ?? 0) <= 4,
        progressText: (sim) => {
          const r = computeMultimodalRagAgentsAndSae(sim);
          return `Precision@K = ${(r.precisionAtK * 100).toFixed(0)}% | Recall@K = ${(r.recallAtK * 100).toFixed(0)}%`;
        }
      },
      takeaway: "Tightening RAG retrieval near the true relevant passage count cuts softmax attention dilution without losing factual recall.",
      whyExplanation: "You just resolved the RAG precision-versus-recall tradeoff against context dilution. Because extra irrelevant tokens add nonzero terms to the transformer's softmax attention denominator, shedding six redundant distractors lifts Precision@K from 30% to 75% or higher while holding Recall@K at 100%, concentrating attention mass on gold evidence. The honest tradeoff appears when embedding distractor noise rises and causes ranking inversions: a rigid tight cutoff then risks dropping gold Recall@K, which is why production stacks use broad initial retrieval followed by a cross-encoder reranker.",
      formalization: {
        label: "Precision & Recall at K",
        formula: "\\text{Precision@K} = \\frac{|\\text{Gold} \\cap \\text{Top-}K|}{K}, \\qquad \\text{Recall@K} = \\frac{|\\text{Gold} \\cap \\text{Top-}K|}{|\\text{Gold}|}",
        citations: ["lewis2020rag"]
      },
      microCheck: {
        question: "When embedding noise causes ranking inversions (pushing some gold documents down to ranks `12` through `25`), why do production RAG pipelines use a two-stage funnel (retrieve `Top-50` via bi-encoder, then rerank to `Top-4` via cross-encoder) instead of directly feeding either `Top-4` or `Top-50` into the LLM?",
        options: [
          "Cross-encoders are faster than approximate nearest-neighbor search across millions of chunks.",
          "Feeding `Top-50` directly lowers Recall@K below `Top-4`.",
          "Direct `Top-4` bi-encoder retrieval misses inverted gold passages (low Recall@K) while direct `Top-50` floods the LLM with distractors (severe context dilution); two-stage reranking captures high recall first and restores high Precision@K before generation.",
          "Rerankers automatically compress every text passage into a `14 x 14` ViT patch grid."
        ],
        correctIndex: 2,
        hint: "Which single metric fails under direct `Top-4` when ranking inversions occur, and which metric fails under direct `Top-50` inside the LLM prompt?",
        explanation: "Direct `Top-4` under noisy embeddings sacrifices Recall@K by missing inverted gold passages, whereas direct `Top-50` sacrifices Precision@K and dilutes LLM softmax attention. Retrieving `50` candidates cheaply and cross-encoder reranking down to `4` delivers both high recall and clean precision."
      }
    },
    {
      id: "step_react_horizon",
      title: "Multi-Step ReAct Agent Reliability",
      body: "Now focus on the right panel in `RAG & Agents` view plotting end-to-end workflow survival across horizons `H = 1` to `12` steps. With strong per-step reliability (`p = 0.88`) and a reliable tool verifier (`v = 0.95`), both curves still look reassuring over a short `3`-step demo: orange open-loop sits at `68.1%` and blue tool-verified ReAct sits at `94.2%`.\n\nSeeing `68.1%` on that `3`-step demo, a team argues that `88%` per-step accuracy is already safe enough to ship autonomous workflows without paying the extra latency of tool verification. Stress-test that short-demo optimism in `RAG & Agents` view by exploring a longer workflow horizon where unverified open-loop survival collapses below `40%` while tool-verified ReAct stays above `80%`.",
      tryPrompt: "Stress-test the short-demo assumption in RAG & Agents view by finding a multi-step horizon where open-loop survival collapses below `40%` while tool-verified ReAct holds above `80%`.",
      presetPatch: { view: "rag_agent", horizonH: 3, stepReliability: 0.88, toolVerifyProb: 0.95 },
      bridgePages: [
        {
          id: "bridge_agent_1",
          kicker: "Agent Reliability",
          title: "Compounding Errors Across Multi-Step Horizons",
          body: "In Step 2 we kept retrieved facts clean for a single answer; now an autonomous agent must chain $H$ sequential tool calls together. Without runtime feedback, one bad API call or syntax bug breaks every downstream step, so open-loop execution decays exponentially as $P_{\\text{open}}(H) = p^H$.\n\nInterleaving deterministic tool checks inside a **ReAct** loop catches a failure with probability $v$ and retries at reliability $p$, shrinking per-step failure from $(1 - p)$ to $(1 - p)(1 - vp)$ and giving $P_{\\text{retry}}(H) = [1 - (1 - p)(1 - vp)]^H$. The honest tradeoff is extra tool latency on retried steps (`(1 - p)v` extra calls per step). Next, stress-test how rapidly short demos hide horizon decay.",
          callout: "Verification checkpoints intercept step errors before they compound downstream, protecting long-horizon success."
        }
      ],
      visibleControls: ["view", "stepReliability", "toolVerifyProb", "horizonH"],
      focusHandles: ["handle_horizon"],
      goal: {
        prompt: "Find a long-horizon regime in RAG & Agents view where unverified open-loop survival falls below `40%` while tool-verified ReAct remains above `80%`.",
        hint: "How fast does $0.88^H$ decay compared to $[1 - (1 - 0.88)(1 - 0.95 \\cdot 0.88)]^H = (0.9803)^H$ as sequential step count $H$ grows past `3`?",
        check: (sim) => sim.view === "rag_agent" && (sim.horizonH ?? 0) >= 8,
        progressText: (sim) => {
          const r = computeMultimodalRagAgentsAndSae(sim);
          return `Open-loop = ${(r.openLoopHorizonH * 100).toFixed(1)}% | ReAct retry = ${(r.reactRetryHorizonH * 100).toFixed(1)}% (H = ${sim.horizonH})`;
        }
      },
      takeaway: "Tool-verified ReAct retries suppress per-step failure rates, turning steep open-loop decay into robust long-horizon execution.",
      whyExplanation: "You just exposed why short 3-step demos hide catastrophic open-loop fragility. Over 8 or more sequential steps, compounding failure crushes unverified open-loop survival (0.88^8 = 36.0%), whereas catching 95% of step failures and retrying lifts effective single-step survival to 98.03% and preserves 85.3% end-to-end completion. The honest tradeoff is an 11% average step-call overhead (1 + (1-p)v = 1.11) plus the real-world limit of correlated errors if the agent retries without informative tool error messages.",
      formalization: {
        label: "Verified ReAct Horizon Survival",
        formula: "P_{\\text{retry}}(H) = \\left[1 - (1 - p)(1 - v \\cdot p)\\right]^H",
        citations: ["yao2023react"]
      },
      microCheck: {
        question: "An autonomous coding agent has single-step reliability `p = 0.85` and a compiler verifier (`v = 0.90`) that triggers one retry upon failure. What is the new per-step failure rate under independent retries, and what real-world condition breaks this independence assumption?",
        options: [
          "Per-step failure drops from `15.0%` to `(0.15)(1 - 0.90 * 0.85) = 3.5%`, yet if the retry repeats the same prompt without compiler traceback feedback, correlated errors cause the same bug to repeat.",
          "Per-step failure drops linearly by `v` to `1.5%`, and independence holds automatically whenever `H <= 10`.",
          "Per-step failure rises to `18.5%` because adding a compiler check introduces a second step that can fail.",
          "Per-step failure drops to exact `0%` regardless of `p` whenever `v = 0.90`."
        ],
        correctIndex: 0,
        hint: "Compute $(1 - p)(1 - vp)$ at $p = 0.85, v = 0.90$, and ask what happens if the model retries blindly without seeing why the first attempt failed?",
        explanation: "With independent retries, residual per-step failure is $(1 - p)(1 - vp) = 0.15 \\times 0.235 \\approx 3.53\\%$. In real deployments, retrying blindly causes correlated mistakes unless ReAct injects concrete execution feedback (compiler errors, API traces) to steer the retry away from the original misconception."
      }
    }
  ],

  masteryQuiz: [
    {
      id: "q1_vit_patches",
      title: "Patch-Size Invariance of Linear Projection vs Attention",
      question: "A Vision Transformer keeps image resolution fixed at `448 x 448` pixels but shrinks patch width $P$ by half (from `32 px` to `16 px`). How do linear patch-projection FLOPs ($6 R^2 d$) and vision-to-vision self-attention pairs ($N_{\\text{vis}}^2$) each change?",
      options: [
        "Linear projection FLOPs quadruple (`4x`) while vision attention pairs double (`2x`).",
        "Linear projection FLOPs stay constant (every pixel is still projected once across fixed $R^2$), whereas visual tokens quadruple (`196` to `784`) and vision-to-vision attention pairs surge `16x`.",
        "Both linear projection FLOPs and vision attention pairs stay unchanged because image resolution $R = 448$ did not change.",
        "Linear projection FLOPs drop by `4x` while vision attention pairs drop by `16x`."
      ],
      correctIndex: 1,
      hint: "In $\\text{FLOPs}_{\\text{proj}} = 2 N_{\\text{vis}} (3 P^2 d) = 6 R^2 d$, does $P$ cancel out, and does $P$ cancel out in $N_{\\text{vis}}^2 = (R/P)^4$?",
      explanation: "Halving $P$ quarters each patch's pixel count $P^2$ while quadrupling the number of patches $N_{\\text{vis}} = (R/P)^2$, so projection FLOPs $6 R^2 d$ stay strictly invariant. Downstream pairwise attention, however, scales as $N_{\\text{vis}}^2 = (R/P)^4$ and explodes `16x`."
    },
    {
      id: "q2_vit_quadratic",
      title: "High-Res ViT Tokens and Multi-Frame KV-Cache Bloat",
      question: "Connecting [Lab L.6](#lab=llm-serving-paged-kv-speculative-peft-ptq) to Vision-Language Models, a robotics VLA ingests a `10 Hz` camera stream at `448 x 448` pixels with `14 x 14` patches (`1,024` visual tokens per frame) and appends every frame into its decoder KV cache without spatial pooling. After just `10` seconds (`100` frames), how many visual tokens sit in the KV cache?",
      options: [
        "`1,024` tokens, because the ViT encoder overwrites prior frames inside one fixed token buffer.",
        "`14,000` tokens, scaling linearly with patch width `14`.",
        "`32,000` tokens, scaling with grid side `32` per frame.",
        "`102,400` visual tokens (`100 * 1,024`), rapidly exhausting context and HBM memory unless frames are spatially pooled or temporally evicted."
      ],
      correctIndex: 3,
      hint: "Multiply visual tokens per frame $(448/14)^2 = 1{,}024$ by `10 frames/sec * 10 sec`?",
      explanation: "Each unpooled `448/14` frame injects `32^2 = 1,024` visual tokens into the decoder KV cache. At `10 Hz` over `10` seconds (`100` frames), visual tokens alone reach `102,400`, forcing practical VLMs and VLAs to apply pixel-unshuffle pooling, token merging, or sliding-window eviction."
    },
    {
      id: "q3_rag_dilution",
      title: "Softmax Denominator Mechanics of Context Dilution",
      question: "A RAG system retrieves `3` gold passages (already giving `100%` Recall@K) and then appends `7` low-relevance distractors (`Top-K = 10`, `Precision@K = 30%`). Why can those irrelevant chunks degrade answer accuracy even when all `3` gold passages remain verbatim in the prompt?",
      options: [
        "Every distractor token contributes a positive exponential term $e^{z_d}$ to the shared softmax denominator $\\sum_{g} e^{z_g} + \\sum_{d} e^{z_d}$, siphoning attention mass away from gold evidence and compounding lost-in-the-middle errors.",
        "Appending distractors forces the retriever to recompute negative cosine similarities for the gold passages.",
        "Adding 7 passages reduces Recall@K from `100%` down to `30%`.",
        "Transformers truncate the first three passages whenever `K` exceeds `8`."
      ],
      correctIndex: 0,
      hint: "Look at the fraction of softmax attention weight on gold tokens $\\alpha_{\\text{gold}} = \\frac{\\sum_{g} e^{z_g}}{\\sum_{g} e^{z_g} + \\sum_{d} e^{z_d}}$ as the distractor sum grows?",
      explanation: "Because $\\exp(z_d) > 0$ for every finite attention logit, adding irrelevant chunks strictly enlarges the softmax denominator and reduces relative attention weight $\\alpha_{\\text{gold}}$ placed on true factual passages."
    },
    {
      id: "q4_negative_cosine",
      title: "Signed Cosine Scores and Threshold Calibration",
      question: "In a RAG index with high embedding distractor noise, a query has `0` genuinely relevant documents in the database, so all `Top-4` returned chunks have cosine similarity below `0.05` (with two negative scores pointing past $90^\\circ$). Why does a fixed integer `Top-K = 4` cutoff still cause hallucinations, and what fixes it?",
      options: [
        "Negative cosine scores mean the embeddings are unnormalized; dividing by `K = 4` makes them relevant.",
        "Fixed `Top-K` blindly injects the `4` least-bad distractors even when none match the query; combining a cap $K_{\\max}$ with a minimum similarity threshold $\\tau$ lets the system reject all low-confidence or opposing chunks.",
        "Increasing `Top-K` from `4` to `12` will recover missing gold facts even when `0` exist in the corpus.",
        "Switching from cosine similarity to Euclidean distance guarantees every query finds a gold passage."
      ],
      correctIndex: 1,
      hint: "If the database contains zero matching passages, how many chunks should a calibrated retriever pass to the LLM when all cosine scores sit near `0` or negative?",
      explanation: "A rigid `Top-K` cutoff always returns `K` chunks even when all scores are near zero (orthogonal) or negative (opposing). Pairing $K_{\\max}$ with a minimum similarity floor $s(q, d) \\ge \\tau$ filters out empty-index noise so the model abstains instead of hallucinating."
    },
    {
      id: "q5_react_reliability",
      title: "Exponential Open-Loop Decay vs Single-Retry ReAct",
      question: "Compare an unverified open-loop agent (`p = 0.85`) against a single-retry verified ReAct agent (`p = 0.85`, `v = 0.90`, effective step survival `p_eff = 0.9648`) over an `8`-step autonomous workflow. How do their end-to-end completion probabilities compare?",
      options: [
        "Both complete with roughly `85%` probability because `p = 0.85` governs both agents.",
        "Open-loop collapses to `0.85^8 = 27.2%`, while ReAct climbs modestly to `35%`.",
        "Open-loop collapses to `0.85^8 = 27.2%`, whereas single-retry verified ReAct sustains `0.9648^8 = 75.0%` (nearly `2.8x` higher end-to-end reliability).",
        "ReAct drops below open-loop because running a verifier doubles the horizon to `16` steps."
      ],
      correctIndex: 2,
      hint: "Compute $p^8$ for `p = 0.85` versus $[1 - (1 - 0.85)(1 - 0.90 \\cdot 0.85)]^8$?",
      explanation: "Raising per-step survival from `0.85` to `1 - 0.15(0.235) = 0.9648` compounds across all `8` steps, lifting end-to-end workflow survival from `27.2%` to `75.0%`."
    },
    {
      id: "q6_tool_verification",
      title: "Latency Overhead of Verified ReAct Retries",
      question: "An agent has per-step reliability `p = 0.88` and tool verification sensitivity `v = 0.95`. Under single-retry ReAct, a retry fires only when the first attempt fails AND the verifier catches it (probability $(1 - p)v$). What is the expected number of action attempts per step, and why is this such a high-leverage tradeoff?",
      options: [
        "It averages `1.95` attempts per step (`95%` overhead), nearly doubling latency.",
        "It averages `2.00` attempts per step because ReAct always executes every action twice.",
        "It averages `0.88` attempts per step because verification skips easy actions.",
        "It averages only `1 + (0.12)(0.95) = 1.114` attempts per step (`~11%` extra action cost) while more than doubling `8`-step task completion from `36.0%` to `85.3%`."
      ],
      correctIndex: 3,
      hint: "Evaluate $\\mathbb{E}[\\text{Attempts}] = 1 + (1 - p) v$ at $p = 0.88, v = 0.95$ and compare that small overhead to the `8`-step reliability gain?",
      explanation: "Because retries trigger only on caught failures (`0.12 * 0.95 = 11.4%` of steps), expected action attempts stay at `1.114` per step while lifting `8`-step completion from `36.0%` to `85.3%`."
    }
  ],

  diveDeeper: [
    {
      id: "dd-intro-vit-patch",
      slideIds: ["intro-0-overview", "intro_vit_patch"],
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
      title: "Johnson-Lindenstrauss Superposition and Sparse Autoencoder Recovery",
      category: "architecture",
      markdown: "While ViT patching, RAG filtering, and ReAct loops govern external evidence and tool verification, inside the residual stream $\\mathbb{R}^d$ networks pack $M \\gg d$ sparse concepts simultaneously via **superposition** (Elhage et al., 2022). By the Johnson-Lindenstrauss lemma, $\\mathbb{R}^d$ accommodates exponentially many ($\\exp(\\Omega(\\epsilon^2 d))$) almost-orthogonal unit feature directions with bounded pairwise interference $|w_i^\\top w_j| \\le \\epsilon$, provided activations are sparse ($\\|f(x)\\|_0 \\ll d$). Overcomplete Sparse Autoencoders ([Lab L.11](#lab=superposition-sparse-autoencoders-mechanistic-interp)) invert this compressed sensing map via $L_1$/Top-K dictionary learning to isolate monosemantic features for auditing and steering multimodal agents.",
      formula: "x \\approx \\sum_{i=1}^M f_i(x)\\, W_{\\text{dec}, i}, \\qquad M \\gg d, \\;\\; \\|f(x)\\|_0 \\ll d, \\;\\; |w_i^\\top w_j| \\le \\epsilon",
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
