import React from "react";
import {
  PALETTE,
  clamp,
  computeResponsiveTwoPanels,
  drawDragHandle,
  drawPanelFrame,
  drawPillLabel,
  isHandleFocused
} from "../../components/canvasPrimitives";
import {
  computeTokenizationLongContextData,
  type TokenizationLongContextParams
} from "../../sim/llmSystemsArchCore";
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

export type LabL12View = "bpe" | "context" | "collapse";
export type LabL12ExtMethod = "rope" | "ntk" | "yarn" | "alibi";

export interface LabL12Sim {
  view: LabL12View;
  bpeMerges: number;
  seqLenK: number;
  extMethod: LabL12ExtMethod;
  trainLenK: number;
  sinkEnabled: boolean;
  mlaRankRatio: number;
  epochs: number;
  synthGen: number;
  lastParamsKey: string;
}

const DEFAULT_PARAMS: LabParams = {
  view: "bpe",
  bpeMerges: 4,
  seqLenK: 16,
  extMethod: "yarn",
  trainLenK: 4,
  sinkEnabled: true,
  mlaRankRatio: 0.125,
  epochs: 4,
  synthGen: 5
};

function toSimParams(params: LabParams): LabL12Sim {
  const viewRaw = String(params.view ?? "bpe");
  const view: LabL12View =
    viewRaw === "context" || viewRaw === "collapse" ? viewRaw : "bpe";
  const bpeMerges = clamp(Math.round(Number(params.bpeMerges ?? 4)), 0, 24);
  const seqLenK = clamp(Math.round(Number(params.seqLenK ?? 16) / 4) * 4, 4, 64);
  const extRaw = String(params.extMethod ?? "yarn");
  const extMethod: LabL12ExtMethod =
    extRaw === "rope" || extRaw === "ntk" || extRaw === "alibi" ? extRaw : "yarn";
  const trainLenK = clamp(Math.round(Number(params.trainLenK ?? 4)), 1, 16);
  const sinkEnabled = Boolean(params.sinkEnabled ?? true);
  const mlaRankRatio = Number(
    clamp(Math.round(Number(params.mlaRankRatio ?? 0.125) / 0.025) * 0.025, 0.05, 1.0).toFixed(3)
  );
  const epochs = clamp(Math.round(Number(params.epochs ?? 4)), 1, 12);
  const synthGen = clamp(Math.round(Number(params.synthGen ?? 5)), 0, 10);

  const lastParamsKey = `${view}|${bpeMerges}|${seqLenK}|${extMethod}|${trainLenK}|${sinkEnabled}|${mlaRankRatio.toFixed(3)}|${epochs}|${synthGen}`;
  return {
    view,
    bpeMerges,
    seqLenK,
    extMethod,
    trainLenK,
    sinkEnabled,
    mlaRankRatio,
    epochs,
    synthGen,
    lastParamsKey
  };
}

function buildParamsKey(sim: LabL12Sim): string {
  return `${sim.view}|${sim.bpeMerges}|${sim.seqLenK}|${sim.extMethod}|${sim.trainLenK}|${sim.sinkEnabled}|${sim.mlaRankRatio.toFixed(3)}|${sim.epochs}|${sim.synthGen}`;
}

function syncSimWithParams(sim: LabL12Sim, params: LabParams): void {
  const next = toSimParams(params);
  if (sim.lastParamsKey !== next.lastParamsKey) {
    Object.assign(sim, next);
  }
}

function computeDomainFertility(bpeMerges: number) {
  const frac = clamp(bpeMerges / 24, 0, 1);
  return {
    english: 4.4 - 3.1 * Math.pow(frac, 0.72),
    codeDigits: 4.1 - 2.35 * Math.pow(frac, 0.78),
    multilingual: 6.4 - 3.55 * Math.pow(frac, 0.85),
    embedComputeRatio: 0.18 + 0.62 * frac
  };
}

const LAB_CONTROLS: ControlDef[] = [
  {
    kind: "segment",
    key: "view",
    label: "View Mode",
    options: [
      { value: "bpe", label: "BPE Tokenizer" },
      { value: "context", label: "Long Context & MLA" },
      { value: "collapse", label: "Data Collapse" }
    ]
  },
  {
    kind: "slider",
    key: "bpeMerges",
    label: "BPE Merge Budget",
    min: 0,
    max: 24,
    step: 1,
    visibleWhen: (p: LabParams) => String(p.view ?? "bpe") === "bpe"
  },
  {
    kind: "segment",
    key: "extMethod",
    label: "Position Method",
    options: [
      { value: "rope", label: "RoPE" },
      { value: "ntk", label: "NTK" },
      { value: "yarn", label: "YaRN" },
      { value: "alibi", label: "ALiBi" }
    ],
    visibleWhen: (p: LabParams) => String(p.view ?? "bpe") === "context"
  },
  {
    kind: "slider",
    key: "seqLenK",
    label: "Context Length (k)",
    min: 4,
    max: 64,
    step: 4,
    unit: "k",
    visibleWhen: (p: LabParams) => String(p.view ?? "bpe") === "context"
  },
  {
    kind: "slider",
    key: "trainLenK",
    label: "Trained Window (k)",
    min: 1,
    max: 16,
    step: 1,
    unit: "k",
    visibleWhen: (p: LabParams) => String(p.view ?? "bpe") === "context"
  },
  {
    kind: "toggle",
    key: "sinkEnabled",
    label: "Attention Sink",
    onLabel: "Anchored",
    offLabel: "Off",
    visibleWhen: (p: LabParams) => String(p.view ?? "bpe") === "context"
  },
  {
    kind: "slider",
    key: "mlaRankRatio",
    label: "MLA Rank Ratio",
    min: 0.05,
    max: 1.0,
    step: 0.025,
    visibleWhen: (p: LabParams) => String(p.view ?? "bpe") === "context"
  },
  {
    kind: "slider",
    key: "synthGen",
    label: "Synthetic Generation",
    min: 0,
    max: 10,
    step: 1,
    visibleWhen: (p: LabParams) => String(p.view ?? "bpe") === "collapse"
  },
  {
    kind: "slider",
    key: "epochs",
    label: "Corpus Epochs",
    min: 1,
    max: 12,
    step: 1,
    visibleWhen: (p: LabParams) => String(p.view ?? "bpe") === "collapse"
  }
];

const LabL12Inspector: React.FC<LabInspectorProps<LabL12Sim>> = ({ params, setParam }) => {
  const p = toSimParams(params);
  return React.createElement(
    "div",
    { style: { display: "flex", flexDirection: "column", gap: "10px", fontSize: "12px" } },
    React.createElement(
      "div",
      { style: { display: "flex", gap: "6px" } },
      [
        { key: "bpe", label: "BPE" },
        { key: "context", label: "Long Context" },
        { key: "collapse", label: "Collapse" }
      ].map((v) =>
        React.createElement(
          "button",
          {
            key: v.key,
            onClick: () => setParam("view", v.key),
            style: {
              flex: 1,
              padding: "6px 8px",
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
    p.view === "bpe"
      ? React.createElement(
          "div",
          null,
          React.createElement("label", { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } }, `BPE Merge Budget: ${p.bpeMerges}`),
          React.createElement("input", {
            type: "range",
            min: 0,
            max: 24,
            step: 1,
            value: p.bpeMerges,
            onChange: (e: React.ChangeEvent<HTMLInputElement>) => setParam("bpeMerges", parseInt(e.target.value, 10)),
            style: { width: "100%" }
          })
        )
      : null,
    p.view === "context"
      ? React.createElement(
          "div",
          { style: { display: "flex", flexDirection: "column", gap: "8px" } },
          React.createElement(
            "div",
            { style: { display: "flex", gap: "4px" } },
            (["rope", "ntk", "yarn", "alibi"] as LabL12ExtMethod[]).map((m) =>
              React.createElement(
                "button",
                {
                  key: m,
                  onClick: () => setParam("extMethod", m),
                  style: {
                    flex: 1,
                    padding: "4px 6px",
                    borderRadius: "4px",
                    fontSize: "11px",
                    fontWeight: 600,
                    cursor: "pointer",
                    background: p.extMethod === m ? PALETTE.purple : PALETTE.soft,
                    color: p.extMethod === m ? "#ffffff" : PALETTE.ink,
                    border: `1px solid ${PALETTE.line}`
                  }
                },
                m.toUpperCase()
              )
            )
          ),
          React.createElement(
            "div",
            null,
            React.createElement("label", { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } }, `Context Length: ${p.seqLenK}k`),
            React.createElement("input", {
              type: "range",
              min: 4,
              max: 64,
              step: 4,
              value: p.seqLenK,
              onChange: (e: React.ChangeEvent<HTMLInputElement>) => setParam("seqLenK", parseInt(e.target.value, 10)),
              style: { width: "100%" }
            })
          ),
          React.createElement(
            "div",
            null,
            React.createElement("label", { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } }, `Trained Window: ${p.trainLenK}k`),
            React.createElement("input", {
              type: "range",
              min: 1,
              max: 16,
              step: 1,
              value: p.trainLenK,
              onChange: (e: React.ChangeEvent<HTMLInputElement>) => setParam("trainLenK", parseInt(e.target.value, 10)),
              style: { width: "100%" }
            })
          ),
          React.createElement(
            "div",
            null,
            React.createElement("label", { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } }, `MLA Rank Ratio: ${p.mlaRankRatio.toFixed(3)}`),
            React.createElement("input", {
              type: "range",
              min: 0.05,
              max: 1.0,
              step: 0.025,
              value: p.mlaRankRatio,
              onChange: (e: React.ChangeEvent<HTMLInputElement>) => setParam("mlaRankRatio", parseFloat(e.target.value)),
              style: { width: "100%" }
            })
          ),
          React.createElement(
            "button",
            {
              onClick: () => setParam("sinkEnabled", !p.sinkEnabled),
              style: {
                padding: "6px 10px",
                borderRadius: "6px",
                fontSize: "11px",
                fontWeight: 600,
                cursor: "pointer",
                background: p.sinkEnabled ? PALETTE.green : PALETTE.soft,
                color: p.sinkEnabled ? "#ffffff" : PALETTE.ink,
                border: `1px solid ${PALETTE.line}`
              }
            },
            p.sinkEnabled ? "Attention Sink: Anchored" : "Attention Sink: Off"
          )
        )
      : null,
    p.view === "collapse"
      ? React.createElement(
          "div",
          { style: { display: "flex", flexDirection: "column", gap: "8px" } },
          React.createElement(
            "div",
            null,
            React.createElement("label", { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } }, `Synthetic Generation: G=${p.synthGen}`),
            React.createElement("input", {
              type: "range",
              min: 0,
              max: 10,
              step: 1,
              value: p.synthGen,
              onChange: (e: React.ChangeEvent<HTMLInputElement>) => setParam("synthGen", parseInt(e.target.value, 10)),
              style: { width: "100%" }
            })
          ),
          React.createElement(
            "div",
            null,
            React.createElement("label", { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } }, `Corpus Epochs: ${p.epochs}`),
            React.createElement("input", {
              type: "range",
              min: 1,
              max: 12,
              step: 1,
              value: p.epochs,
              onChange: (e: React.ChangeEvent<HTMLInputElement>) => setParam("epochs", parseInt(e.target.value, 10)),
              style: { width: "100%" }
            })
          )
        )
      : null
  );
};

export const labL12TokenizationLongContextData: LabDefinition<LabL12Sim> = {
  slug: "tokenization-bpe-long-context-yarn-data-collapse",
  code: "L.12",
  pillarId: "pillar6_llm",
  title: "BPE Tokenization, Long-Context RoPE (YaRN, MLA, Sinks) & Data Collapse",
  shortTitle: "BPE, Long Context & Collapse",
  subtitle:
    "Explore byte-pair merge compression, bits-per-byte normalization, YaRN and Attention Sinks, MLA latent KV compression, and recursive synthetic data collapse.",
  tags: ["LLMs & FMs", "ML Theory", "2026 Frontier"],
  previewKind: "bpe-yarn",
  controlsSummary:
    "Switch between BPE Tokenizer, Long Context & MLA, and Data Collapse views; adjust merge budget, position method, context length, Attention Sink toggle, MLA rank ratio, and synthetic generations.",
  landmarkPapers: [
    "sennrich2016bpe",
    "su2024rope",
    "peng2023yarn",
    "xiao2024streamingllm",
    "deepseekr1_2025",
    "shumailov2024collapse"
  ],

  defaultParams: DEFAULT_PARAMS,

  initSim: (params: LabParams): LabL12Sim => toSimParams(params),
  resetSim: (sim: LabL12Sim, params: LabParams) => {
    Object.assign(sim, toSimParams(params));
  },

  presets: [
    {
      id: "bpe-byte-level",
      label: "Byte-Level BPE (0 Merges)",
      description:
        "Uncompressed byte sequence with high fertility across English, code, and multilingual text, inflating quadratic attention cost.",
      params: {
        view: "bpe",
        bpeMerges: 0,
        seqLenK: 16,
        extMethod: "yarn",
        trainLenK: 4,
        sinkEnabled: true,
        mlaRankRatio: 0.125,
        epochs: 4,
        synthGen: 5
      }
    },
    {
      id: "rope-aliasing-crash",
      label: "Unscaled RoPE Breakdown",
      description:
        "Extending context to 32k beyond a 4k training window without frequency scaling or an Attention Sink causes severe phase aliasing.",
      params: {
        view: "context",
        bpeMerges: 16,
        seqLenK: 32,
        extMethod: "rope",
        trainLenK: 4,
        sinkEnabled: false,
        mlaRankRatio: 0.5,
        epochs: 4,
        synthGen: 5
      }
    },
    {
      id: "yarn-mla-long-context",
      label: "YaRN + Sink + MLA 8x",
      description:
        "Combining YaRN frequency-band ramps, StreamingLLM Attention Sinks, and low-rank MLA latent KV compression for stable 32k context.",
      params: {
        view: "context",
        bpeMerges: 16,
        seqLenK: 32,
        extMethod: "yarn",
        trainLenK: 4,
        sinkEnabled: true,
        mlaRankRatio: 0.125,
        epochs: 4,
        synthGen: 5
      }
    },
    {
      id: "recursive-collapse-g8",
      label: "Synthetic Model Collapse (G=8)",
      description:
        "Eight generations of recursive synthetic training without fresh real data shrink variance and erase rare tail facts.",
      params: {
        view: "collapse",
        bpeMerges: 16,
        seqLenK: 16,
        extMethod: "yarn",
        trainLenK: 4,
        sinkEnabled: true,
        mlaRankRatio: 0.125,
        epochs: 8,
        synthGen: 8
      }
    }
  ],

  controls: LAB_CONTROLS,

  introPages: [
    {
      id: "intro-1",
      kicker: "Data, Context & Tokens",
      title: "Why Tiny Models Trip on Text, Memory & Synthetic Loops",
      body: "Imagine trying to read a foreign book one letter at a time through a tiny peephole, then rewriting the book from memory ten times in a row. Modern language models hit three closely linked bottlenecks of the exact same kind: how text is chopped into pieces, how positional memory stretches beyond training length, and what happens when models train on their own synthetic outputs. Everything starts with **Byte-Pair Encoding (BPE)**, an algorithm that begins with all `256` raw UTF-8 byte values and greedily merges the most frequent adjacent pair of symbols into a new subword token.\n\nLook at the live canvas right now. On the left panel, the blue curve tracks how total token count shrinks on a technical passage as the BPE merge budget climbs from `0` to `24`, with the orange dot marking the current merge count and merged subword chips displayed below. On the right panel, colored bars show **token fertility**, the average number of tokens needed per word, across blue English prose, orange Code and Digits, and purple Multilingual text, above the green **bits-per-byte (BPB)** readout (`1.45`) and **Raw PPL**. Next, we uncover a surprising metric trap hidden inside those numbers.",
      callout: "How text is segmented into subwords sets sequence length, attention cost, and cross-language fairness before a single transformer layer runs.",
      presetPatch: {
        view: "bpe",
        bpeMerges: 4,
        seqLenK: 16,
        extMethod: "yarn",
        trainLenK: 4,
        sinkEnabled: true,
        mlaRankRatio: 0.125,
        epochs: 4,
        synthGen: 5
      }
    },
    {
      id: "intro-2",
      kicker: "Subword Compression",
      title: "Why Raw Perplexity Cannot Compare Two Tokenizers",
      body: "Slide 1 showed how merging common character pairs shrinks a document's token count $L$. Because standard self-attention compares every token with every other token, cutting $L$ slashes quadratic $O(L^2)$ attention compute while adding extra rows to the embedding lookup table. Now watch what happens on the right panel as the merge budget climbs toward `20`: the green `Raw PPL` readout actually gets *worse*, jumping from `2.73` at `0` merges (`137` tokens, `1.00` bytes per token) up to `5.98` at `24` merges (`77` tokens, `1.78` bytes per token)!\n\nWhy does a better-compressed tokenizer look worse under raw perplexity? **Perplexity** ($\\exp(\\text{NLL}_{\\text{token}})$) measures how surprised the model is on each individual token prediction. When one merged subword spans almost two bytes instead of one byte, the model must guess twice as much text in a single step, packing more surprise into each token even though its true understanding of the text did not change at all. Dividing per-token cross-entropy by bytes per token restores **bits-per-byte** ($\\text{BPB} = 1.45$), an invariant compression score that compares models fairly across different vocabularies. Next, we see what breaks when sequences stretch past their training window.",
      callout: "Always compare models with different vocabularies using bits-per-byte rather than raw per-token perplexity.",
      presetPatch: {
        view: "bpe",
        bpeMerges: 20,
        seqLenK: 16,
        extMethod: "yarn",
        trainLenK: 4,
        sinkEnabled: true,
        mlaRankRatio: 0.125,
        epochs: 4,
        synthGen: 5
      }
    },
    {
      id: "intro-3",
      kicker: "Long Context & KV Cache",
      title: "Why Unscaled RoPE Crashes Past Its Training Window",
      body: "Slides 1 and 2 packed more text into each token, yet real tasks like reading whole codebases still stretch context length $L$ far beyond a model's pretraining window. Most modern transformers track token order using **Rotary Position Embeddings (RoPE)** (introduced in [Lab L.1](#lab=transformer-attention-rope-gqa-modern-decoder)), which rotate pairs of query and key dimensions like clock hands spinning at different speeds. On the left panel, the dashed vertical line marks the `4k` trained window while the context extends to `32k`.\n\nWhy does red unscaled **RoPE** collapse to `31.5%` past `4k`? Because its slowest clock hands never completed a full turn during training, so extended positions land on completely unseen rotation angles. Green **ALiBi** replaces rotations with linear distance penalties (`53.3%`), amber **NTK** rescales the rotary base frequency (`84.6%`), and blue **YaRN** smoothly stretches only the slow bands while keeping fast local bands untouched (`96.0%`). On the right panel, notice two hardware companions: **StreamingLLM Attention Sinks** anchor token `0` so sliding-window softmax stays calm (cutting error from `1.22` to `0.02`), and DeepSeek's **Multi-Head Latent Attention (MLA)** compresses cached keys and values into one compact latent vector $c_t^{KV}$ plus a thin 64-dim rotary key (`7.5x` smaller at `0.125`). Next, we examine what happens when training data itself runs dry.",
      callout: "YaRN repairs long-range rotary phases, Attention Sinks stabilize streaming softmax, and MLA shrinks KV cache traffic dramatically.",
      presetPatch: {
        view: "context",
        bpeMerges: 16,
        seqLenK: 32,
        extMethod: "rope",
        trainLenK: 4,
        sinkEnabled: false,
        mlaRankRatio: 0.5,
        epochs: 4,
        synthGen: 5
      }
    },
    {
      id: "intro-4",
      kicker: "Data Scaling Limits",
      title: "Repeated Epochs Saturate While Synthetic Loops Collapse",
      body: "Slide 3 showed how architectures stretch to huge context windows; now we confront the ultimate upstream bottleneck: running out of fresh human training text. What happens if you simply loop over the same corpus again and again, or train new generations of models on text generated by older models? On the right panel, the purple curve traces **Muennighoff saturation** ($R^* = 4$): repeating a fixed dataset gives near-fresh gains for the first few passes, then flattens sharply below the dashed 1:1 fresh-data line (`4.30x` effective data after `8` epochs).\n\nOn the left panel, the red variance curve and orange tail-coverage curve expose a deeper statistical trap called **model collapse**. Every time you draw a finite sample of $N$ synthetic outputs from generation $G$ and retrain generation $G + 1$ without fresh real data, rare facts drop out by chance and empirical variance contracts roughly as $((N-1)/N)^G \\sigma_0^2$. Rare concepts vanish first (**early collapse**) before common phrases degenerate into repetitive loops (**late collapse**), leaving only `31.0%` variance and `50.6%` tail coverage by generation `G = 8` compared to the dashed green real-data anchor. This ties directly to scaling laws in [Lab L.2](#lab=chinchilla-scaling-laws-mup-emergence) and [Lab L.1](#lab=transformer-attention-rope-gqa-modern-decoder); next, you take the controls.",
      callout: "Repeated epochs hit a diminishing-returns ceiling, while unchecked synthetic self-training erases rare tails unless anchored by fresh real data.",
      presetPatch: {
        view: "collapse",
        bpeMerges: 16,
        seqLenK: 16,
        extMethod: "yarn",
        trainLenK: 4,
        sinkEnabled: true,
        mlaRankRatio: 0.125,
        epochs: 8,
        synthGen: 8
      }
    }
  ],

  steps: [
    {
      id: "step-1",
      title: "BPE Merge Budget & Subword Fertility",
      body: "Let us test Byte-Pair Encoding directly inside the **BPE Tokenizer** view. Right now, with only `2` merges applied, the sample passage splits into `126` short tokens (`1.09` bytes per token) on the left blue curve, and all three domain fertility bars on the right sit tall, forcing attention to spend far more compute across extra positions. Notice also the green readout at the bottom right showing invariant `BPB: 1.45` beside `Raw PPL: 2.98`.\n\nUse the merge budget handle or slider to compress the passage until the sequence length drops cleanly below `90` tokens while observing two simultaneous effects: English fertility falls dramatically faster than code digits or multilingual text, and raw per-token perplexity climbs steadily even though true byte-level compression (`BPB`) never moves by a single decimal.",
      tryPrompt: "Compress the sample passage in BPE Tokenizer view until its length falls below 90 tokens while watching bits-per-byte stay invariant.",
      presetPatch: {
        view: "bpe",
        bpeMerges: 2,
        seqLenK: 16,
        extMethod: "yarn",
        trainLenK: 4,
        sinkEnabled: true,
        mlaRankRatio: 0.125,
        epochs: 4,
        synthGen: 5
      },
      visibleControls: ["view", "bpeMerges"],
      visibleLayers: ["bpe"],
      focusHandles: ["bpe-handle"],
      takeaway: "Growing the BPE merge budget cuts token fertility and quadratic attention FLOPs while keeping true bits-per-byte compression unchanged.",
      whyExplanation: "You just demonstrated the vocabulary-size versus sequence-length tradeoff and the perplexity normalization law. Each greedy BPE merge adds one row to the embedding and unembedding matrices in exchange for shortening sequence length $L$, reducing $O(L^2)$ attention cost. Because each merged token now spans more UTF-8 bytes (`1.54` bytes per token at `18` merges vs `1.09` at `2`), per-token surprise $\\text{NLL}_{\\text{token}}$ and Raw PPL climb automatically, whereas dividing by $\\ln(2) \\cdot \\text{bytes/token}$ cancels that granularity artifact and preserves `BPB = 1.45`.",
      goal: {
        prompt: "Compress the sample passage below `90` tokens in BPE Tokenizer view while confirming bits-per-byte remains fixed.",
        hint: "Increase BPE Merge Budget so common byte pairs merge into wider subword chips until the orange marker pulls the token count under 90.",
        check: (sim: LabL12Sim) => sim.view === "bpe" && sim.bpeMerges >= 18,
        progressText: (sim: LabL12Sim) => {
          const res = computeTokenizationLongContextData({ bpeMerges: sim.bpeMerges });
          return `Merges: ${sim.bpeMerges} | Tokens: ${res.tokenCount} | BPB: ${res.bpbNormalized.toFixed(2)}`;
        }
      },
      bridgePages: [
        {
          id: "bridge-1",
          kicker: "Cross-Script Equity",
          title: "Fertility Across Languages and Code",
          body: "Before adjusting the merge budget, look closely at the three colored bars on the right panel: blue **English**, orange **Code & Digits**, and purple **Multilingual**. Because greedy BPE assigns merge slots strictly by character-pair frequency in its training corpus, high-resource English prose wins most early merges and compresses near `1.3` tokens per word at full budget.\n\nIndented code, multi-digit numbers, and non-Latin UTF-8 scripts (whose characters often span two to four raw bytes) occupy smaller shares of typical web corpora and therefore suffer much higher **token fertility** (tokens per word). That tokenizer artifact is not just cosmetic: a language with `2x` higher fertility burns `2x` as much context window, decodes half as fast, and pays twice the API cost for the exact same semantic message.",
          callout: "Lower token fertility directly multiplies effective context length, decoding speed, and multilingual cost fairness."
        }
      ],
      formalization: {
        label: "Bits-Per-Byte Normalization",
        formula: "\\text{BPB} = \\frac{\\text{NLL}_{\\text{token}}}{\\ln(2) \\cdot (\\text{bytes} / \\text{token})}",
        citations: ["sennrich2016bpe"]
      },
      microCheck: {
        question: "Team A trains a byte-level language model (raw perplexity 2.73) and Team B trains a large-vocabulary BPE model (raw perplexity 5.98) on the exact same text, yet both achieve 1.45 bits-per-byte. Which model actually compresses text better?",
        options: [
          "Neither: both achieve identical byte-level compression, because Team B's longer subwords pack more bytes of uncertainty into each token prediction step.",
          "Team A is more than twice as accurate because raw per-token perplexity is strictly invariant across tokenizers.",
          "Team B is broken because increasing vocabulary size disables causal attention masking.",
          "Team A is worse because byte-level models have zero embedding parameters."
        ],
        correctIndex: 0,
        hint: "Check how $\\text{Raw PPL} = \\exp(\\text{BPB} \\cdot \\ln(2) \\cdot \\text{bytes/token})$ changes when bytes per token increases from 1.00 to 1.78.",
        explanation: "Raw per-token perplexity depends directly on token length: predicting a multi-byte chunk in one step carries more surprise per token than predicting a single byte. Normalizing by bytes per token shows both models achieve identical `1.45` BPB compression."
      }
    },
    {
      id: "step-2",
      title: "YaRN Extrapolation, ALiBi & Attention Sinks",
      body: "Step 1 compressed text efficiently into tokens; now switch to **Long Context & MLA** to keep long documents coherent far beyond the `4k` trained window (dashed vertical line on the left panel). Starting at `32k` context length (`8x` past training), red unscaled **RoPE** collapses to `31.5%` mean extrapolation score as slow rotary dimensions spin into unvisited angles. Meanwhile, on the right panel, the red status pill warns of a severe streaming softmax spike (`err = 1.22`) because token `0` was evicted from the cache.\n\nKeep the sequence extended in the far extrapolation regime (`32k` or longer), and repair *both* long-context failures simultaneously: select the frequency-band rotary method that lifts extrapolation accuracy past `95%`, and stabilize the sliding-window softmax distribution so sink collapse error drops near zero.",
      tryPrompt: "In Long Context & MLA view at far-extended context, restore extrapolation accuracy above 95% and eliminate the streaming softmax collapse spike.",
      presetPatch: {
        view: "context",
        bpeMerges: 16,
        seqLenK: 32,
        extMethod: "rope",
        trainLenK: 4,
        sinkEnabled: false,
        mlaRankRatio: 0.5,
        epochs: 4,
        synthGen: 5
      },
      visibleControls: ["view", "extMethod", "seqLenK", "sinkEnabled"],
      visibleLayers: ["context", "yarn"],
      focusHandles: ["ctx-seq-handle"],
      takeaway: "YaRN protects high-frequency local syntax while interpolating slow RoPE wavelengths, and Attention Sinks prevent streaming softmax spikes.",
      whyExplanation: "You just combined two distinct long-context fixes. Fast rotary pairs already finish many full $2\\pi$ cycles inside the `4k` training window, so uniformly stretching every dimension blurs fine local syntax; **YaRN** applies a smooth frequency ramp that interpolates only slow wavelengths longer than training while leaving fast bands sharp, lifting `32k` score from `31.5%` to `96.0%`. Anchoring initial **Attention Sink** tokens restores the neutral parking spot for leftover softmax probability mass, slashing streaming error from `1.22` to `0.02`.",
      goal: {
        prompt: "Keep context extended far past the trained window, raise extrapolation score above `95%`, and eliminate the streaming softmax spike.",
        hint: "Choose YaRN in Position Method to smoothly interpolate slow rotary bands, and toggle Attention Sink to Anchored.",
        check: (sim: LabL12Sim) =>
          sim.view === "context" &&
          sim.extMethod === "yarn" &&
          sim.sinkEnabled &&
          sim.seqLenK >= 32,
        progressText: (sim: LabL12Sim) => {
          const res = computeTokenizationLongContextData({
            seqLenK: sim.seqLenK,
            extMethod: sim.extMethod,
            trainLenK: sim.trainLenK,
            sinkEnabled: sim.sinkEnabled
          });
          return `Method: ${sim.extMethod.toUpperCase()} | Score: ${(res.extrapolationMeanScore * 100).toFixed(0)}% | Sink Err: ${res.sinkCollapseError.toFixed(2)}`;
        }
      },
      bridgePages: [
        {
          id: "bridge-2",
          kicker: "Streaming Softmax",
          title: "Why Softmax Needs an Attention Sink",
          body: "Step 1 shortened token counts, yet streaming chatbots and agents still run indefinitely inside a fixed sliding KV window. Why does simply dropping the oldest tokens from the window cause perplexity to explode even when recent tokens contain all relevant facts? Because causal self-attention runs through **softmax**, which forces attention weights across visible keys to sum strictly to `1.0` on every single head and step.\n\nWhen a query token has no strong semantic match anywhere inside the recent window, it still has to spend `100%` of its softmax probability somewhere. During pretraining, transformers universally solve this constraint by dumping excess attention mass onto the very first token (`token 0`), which stays visible to every position. Evicting `token 0` breaks that learned pressure valve and triggers wild spikes (`err = 1.22`); keeping just a handful of initial **Attention Sink** tokens alongside the sliding window drops error to `0.02`.",
          callout: "Keeping just a few initial Attention Sink tokens gives softmax a stable dump target for infinite-length streaming."
        }
      ],
      formalization: {
        label: "YaRN Frequency-Band Ramp",
        formula: "\\theta'_j = (1 - \\gamma(r_j)) \\frac{\\theta_j}{s} + \\gamma(r_j)\\theta_j, \\quad r_j = \\frac{L_{\\text{train}}}{\\lambda_j}",
        citations: ["su2024rope", "peng2023yarn", "xiao2024streamingllm"]
      },
      microCheck: {
        question: "During long streaming generation with a 4k sliding KV cache, you evict token 0 once the prompt passes 4,096 tokens and the model instantly outputs gibberish. What mechanism broke?",
        options: [
          "The BPE tokenizer reverted all merged subwords back into raw UTF-8 bytes.",
          "Softmax weights must sum to one even when no local key matches, so evicting token 0 removed the learned Attention Sink and forced erratic attention spikes.",
          "Rotary position frequencies automatically doubled to match the sliding window.",
          "The low-rank MLA latent vector expanded back to full 32-head MHA size."
        ],
        correctIndex: 1,
        hint: "Think about where an attention head places leftover softmax probability mass when no recent token is relevant.",
        explanation: "Because softmax probabilities always sum to `1`, transformers learn during pretraining to park excess attention mass on early tokens like `token 0`. Dropping those sink tokens leaves heads nowhere safe to place unused mass, spiking attention entropy error."
      }
    },
    {
      id: "step-3",
      title: "Multi-Head Latent Attention (MLA) KV Compression",
      body: "Step 2 kept attention mathematically accurate at `32k` tokens, yet storing keys and values for every token across 32 layers creates a massive GPU HBM wall. Look at the right memory bars in **Long Context & MLA**, comparing amber **MHA** (32 KV heads, `512 KiB/tok`), blue **GQA** (8 shared KV heads, `128 KiB/tok`), and purple **MLA** (Multi-Head Latent Attention).\n\nRight now, the latent bottleneck starts wide, leaving purple MLA much heavier than necessary. Narrow the shared latent bottleneck until MLA achieves over `6x` KV cache compression relative to standard Multi-Head Attention (pulling purple KV memory below `85 KiB/tok`). Notice how caching one shared low-rank vector $c_t^{KV}$ per token beats even 8-head GQA while preserving full multi-head expressivity.",
      tryPrompt: "Tighten the MLA latent bottleneck in Long Context & MLA view until KV cache compression exceeds 6x relative to Multi-Head Attention.",
      presetPatch: {
        view: "context",
        bpeMerges: 16,
        seqLenK: 32,
        extMethod: "yarn",
        trainLenK: 4,
        sinkEnabled: true,
        mlaRankRatio: 0.6,
        epochs: 4,
        synthGen: 5
      },
      visibleControls: ["view", "mlaRankRatio", "seqLenK"],
      visibleLayers: ["context", "mla"],
      focusHandles: ["ctx-mla-handle"],
      takeaway: "Projecting keys and values into a single shared low-rank latent vector cuts KV cache traffic over 6x below standard MHA.",
      whyExplanation: "You just broke the memory-bandwidth bottleneck of long-context decoding. Generating each new token reads every cached past key and value tensor out of GPU HBM, so memory traffic limits speed far more than arithmetic FLOPs. Compressing hidden state $h_t$ into a skinny shared latent $c_t^{KV} = W^{DKV} h_t$ shrinks bytes read per token past `6.3x` at ratio `0.15` (`80.8 KiB/tok`) and `7.5x` at `0.125` (`68.0 KiB/tok`), while matrix associativity absorbs $W^{UK}$ into query projections so full per-head K and V tensors never need to sit in HBM.",
      goal: {
        prompt: "Tighten the MLA latent bottleneck until KV cache compression exceeds `6x` relative to Multi-Head Attention.",
        hint: "Lower MLA Rank Ratio using the slider or right-panel handle until purple MLA compression rises past 6.0x (below 85 KiB/tok).",
        check: (sim: LabL12Sim) => sim.view === "context" && sim.mlaRankRatio <= 0.15,
        progressText: (sim: LabL12Sim) => {
          const res = computeTokenizationLongContextData({ mlaRankRatio: sim.mlaRankRatio });
          return `MLA Comp: ${res.mlaCompressionRatio.toFixed(1)}x | KV: ${(res.mlaKvBytesPerToken / 1024).toFixed(1)} KiB/tok`;
        }
      },
      bridgePages: [
        {
          id: "bridge-3",
          kicker: "Absorbable Latents",
          title: "Decoupled RoPE Inside Latent KV Caches",
          body: "Step 2 relied on RoPE to track relative positions across `32k` tokens, yet combining RoPE with low-rank KV compression hits a clever linear-algebra obstacle. Without position rotations, attention computes $q_t^\\top k_s = (W^Q h_t)^\\top (W^{UK} c_s^{KV})$, so you can multiply $(W^Q)^\\top W^{UK}$ offline once and run attention directly against the tiny cached latent $c_s^{KV}$ without ever reconstructing full key matrices in HBM.\n\nWhy does standard RoPE break that trick? Because RoPE inserts a position-dependent rotation matrix $R_{t-s}$ right between $W^Q$ and $W^{UK}$, blocking matrix absorption and forcing you to rebuild huge keys at every step. **Multi-Head Latent Attention (MLA)** solves this cleanly with **decoupled RoPE**: it keeps the compressed content latent $c_s^{KV}$ completely unrotated and absorbable, and caches a separate tiny 64-dim rotary key vector beside it solely to carry relative position.",
          callout: "Separating an absorbable content latent from a thin decoupled rotary key unlocks 7x+ KV cache compression."
        }
      ],
      formalization: {
        label: "MLA Low-Rank KV Latent",
        formula: "c_t^{KV} = W^{DKV} h_t, \\quad [k_t^C; v_t^C] = [W^{UK}; W^{UV}] c_t^{KV}",
        citations: ["deepseekr1_2025"]
      },
      microCheck: {
        question: "Why does DeepSeek's Multi-Head Latent Attention cache a small separate 64-dim decoupled rotary key beside the compressed KV latent vector?",
        options: [
          "Applying position-dependent RoPE rotations directly to the latent blocks linear weight absorption into query weights, so decoupling position preserves full absorption.",
          "It expands the BPE vocabulary table for multilingual byte fallback.",
          "It disables causal masking during autoregressive code generation.",
          "It prevents synthetic training loops from shrinking Gaussian variance."
        ],
        correctIndex: 0,
        hint: "Check whether $(W^Q)^\\top R_{t-s} W^{UK}$ can be pre-multiplied offline when $R_{t-s}$ depends on token distance $t - s$.",
        explanation: "Because the rotary matrix $R_{t-s}$ varies with token offset, inserting it between $W^Q$ and $W^{UK}$ breaks matrix associativity and blocks weight absorption. Decoupling a small shared rotary key keeps the content latent $c_t^{KV}$ completely absorbable."
      }
    },
    {
      id: "step-4",
      title: "Recursive Model Collapse & Epoch Saturation",
      body: "Steps 1 through 3 engineered efficient tokenization and long-context memory; now switch to **Data Collapse** to explore the two statistical walls facing finite training corpora. On the left plot, advancing recursive synthetic training tracks red empirical variance and orange tail coverage against the dashed green real-data anchor line. On the right plot, the purple curve compares Muennighoff effective data gain against the dashed 1:1 fresh-data baseline as you repeat the same human corpus across epochs.\n\nRight now, both controls sit in the healthy low-repetition, fresh-data zone. Push both regimes into their failure zones simultaneously: drive recursive self-training into late collapse (pulling red variance below `35%`) AND push corpus repetition deep into the Muennighoff saturation plateau (well past four repeated passes). Watch rare tails evaporate while extra epochs yield tiny marginal return.",
      tryPrompt: "In Data Collapse view, drive recursive synthetic training into severe variance collapse (below 35% variance) while pushing corpus repetition deep into epoch saturation.",
      presetPatch: {
        view: "collapse",
        bpeMerges: 16,
        seqLenK: 16,
        extMethod: "yarn",
        trainLenK: 4,
        sinkEnabled: true,
        mlaRankRatio: 0.125,
        epochs: 2,
        synthGen: 1
      },
      visibleControls: ["view", "synthGen", "epochs"],
      visibleLayers: ["collapse"],
      focusHandles: ["collapse-handle"],
      takeaway: "Pure synthetic self-training contracts variance and erases rare tails, while repeated epochs saturate; fresh real data anchors both.",
      whyExplanation: "You just observed two statistical ceilings that limit frontier scaling. On the left, refitting each generation on $N$ finite samples from its predecessor loses rare tail events to sampling noise and contracts expected variance by $(N-1)/N$ per cycle (falling to `32.7%` variance and `52.6%` tail coverage by generation `7`), whereas anchoring each round with real data holds variance flat near the green dashed line. On the right, seeing the exact same tokens past four epochs adds rapidly shrinking novel information (`3.85x` effective data at `6` epochs, saturating toward `5x`).",
      goal: {
        prompt: "Push recursive self-training into severe collapse (variance below `35%`) and corpus repetition deep into the epoch saturation plateau.",
        hint: "Raise Synthetic Generation until red Model Var drops below 35%, and raise Corpus Epochs well past the 4-epoch Muennighoff bend.",
        check: (sim: LabL12Sim) =>
          sim.view === "collapse" && sim.synthGen >= 7 && sim.epochs >= 6,
        progressText: (sim: LabL12Sim) => {
          const res = computeTokenizationLongContextData({ synthGen: sim.synthGen, epochs: sim.epochs });
          return `Gen: G=${sim.synthGen} (Var ${(res.activeGenVar * 100).toFixed(0)}%) | Eff: ${res.activeEffectiveDataRatio.toFixed(2)}x (${sim.epochs} ep)`;
        }
      },
      bridgePages: [
        {
          id: "bridge-4",
          kicker: "Early vs Late Collapse",
          title: "Early vs Late Collapse Dynamics",
          body: "Step 3 solved hardware memory for long prompts, yet a model is only as rich as the distribution it was trained on. When web scrapes fill up with AI-generated text, recursive self-consumption unfolds in two distinct phases. **Early model collapse** is deceptively quiet: common phrases and the central **modal mean** still look fluent, while low-probability **tails** (rare historical facts, niche coding idioms, and minority styles) silently disappear from finite resamples.\n\n**Late collapse** compounds that sampling loss and likelihood truncation across generations until even broad modes shrink into narrow, repetitive clichés (`8.0%` variance by `G = 10`). Mixing even a modest fraction of fresh, verified real-world data (or grounded execution feedback) back into every training cycle breaks the contraction loop and preserves tail coverage.",
          callout: "Early collapse quietly erases rare tails while fluency still looks fine; fresh real data breaks the contraction loop."
        }
      ],
      formalization: {
        label: "Finite-Sample Variance Decay",
        formula: "\\mathbb{E}[\\hat{\\sigma}_G^2] \\approx \\left(\\frac{N - 1}{N}\\right)^G \\sigma_0^2",
        citations: ["shumailov2024collapse"]
      },
      microCheck: {
        question: "A company trains Generation 2 of its model exclusively on synthetic outputs from Generation 1. Which part of the original knowledge distribution suffers noticeable loss first?",
        options: [
          "The most frequent everyday English phrases near the center of the distribution.",
          "The high-frequency rotary bands inside the attention layers.",
          "Low-probability tails, niche facts, and minority styles that are under-sampled in finite synthetic draws.",
          "The static UTF-8 byte merge table saved inside the tokenizer."
        ],
        correctIndex: 2,
        hint: "In a finite sample drawn from a distribution, ask which events have the highest chance of never being sampled at all.",
        explanation: "Finite synthetic resamples drop rare low-probability events first (**early collapse**). Those missing tails can never be recovered by subsequent generations, while common central phrases linger longer before late collapse hits."
      }
    }
  ],

  masteryQuiz: [
    {
      id: "quiz-1",
      title: "Tokenizer Comparison Metric",
      question: "A model with a 128k BPE vocabulary reports raw per-token perplexity of 6.1, while a smaller 16k vocabulary model reports 3.9 on the same evaluation corpus. Why is declaring the 16k model superior invalid?",
      options: [
        "Coarser vocabularies pack more bytes into each token prediction, inflating per-token cross-entropy and raw perplexity even at identical or better byte compression; only bits-per-byte is comparable.",
        "Per-token perplexity ignores causal attention masking during evaluation.",
        "Larger vocabularies automatically disable rotary position embeddings.",
        "Bits-per-byte measures GPU HBM bandwidth rather than language modeling loss."
      ],
      correctIndex: 0,
      hint: "Normalize per-token negative log-likelihood by the average bytes represented by each token.",
      explanation: "Because $\\text{Raw PPL} = \\exp(\\text{BPB} \\cdot \\ln(2) \\cdot \\text{bytes/token})$, larger vocabularies with higher bytes-per-token naturally produce higher per-token perplexity even when they compress text better. Dividing by $\\ln(2) \\cdot \\text{bytes/token}$ yields fair bits-per-byte."
    },
    {
      id: "quiz-2",
      title: "YaRN vs Naive Position Interpolation",
      question: "When extending a 4k-trained RoPE model to 32k context, why does YaRN outperform uniformly dividing every rotary frequency by 8?",
      options: [
        "YaRN removes causal masking so future tokens can attend backward across all 32k positions.",
        "YaRN preserves fast high-frequency bands for crisp local syntax while smoothly interpolating only slow low-frequency bands that never completed a cycle in training.",
        "YaRN doubles the number of key-value heads stored in GPU HBM.",
        "YaRN replaces rotary embeddings with additive linear distance penalties like ALiBi."
      ],
      correctIndex: 1,
      hint: "Consider which rotary clock hands already completed many full rotations inside the 4k training window versus which ones did not.",
      explanation: "Uniform position interpolation slows down high-frequency bands too, blurring fine local word order and punctuation spacing. YaRN uses an NTK-by-parts frequency ramp to leave high-frequency local bands intact while stretching only slow long-range bands."
    },
    {
      id: "quiz-3",
      title: "StreamingLLM Attention Sinks",
      question: "In a sliding-window streaming decoder, keeping the first four prompt tokens permanently pinned in the KV cache prevents sudden perplexity collapse even when those tokens are semantically irrelevant. Why?",
      options: [
        "Those first tokens store the entire BPE merge dictionary inside their key vectors.",
        "Pinning them forces the MLA latent dimension to expand to full MHA width.",
        "Softmax attention weights must sum to one on every step, so pinned initial tokens act as a learned Attention Sink that absorbs surplus probability mass smoothly.",
        "Pinning them doubles the rotary base frequency theta for all later tokens."
      ],
      correctIndex: 2,
      hint: "Recall the normalization constraint $\\sum_j \\alpha_{ij} = 1$ when no recent token strongly matches the current query.",
      explanation: "Because softmax weights always sum to `1`, pretrained transformers learn to dump unneeded attention weight onto the always-visible initial tokens. Retaining those sink tokens preserves that learned dump valve and prevents erratic local attention spikes."
    },
    {
      id: "quiz-4",
      title: "MLA Memory Advantage",
      question: "How does Multi-Head Latent Attention (MLA) achieve over 6x smaller KV cache memory than standard Multi-Head Attention while retaining multi-head capacity?",
      options: [
        "By dropping all attention heads beyond layer four during long-context inference.",
        "By quantizing token IDs from 32-bit integers down to 4-bit integers.",
        "By retraining the model on synthetic outputs whenever context exceeds 16k.",
        "By compressing keys and values into one shared low-rank latent vector per token (plus a thin decoupled rotary key) and absorbing up-projections into query weights."
      ],
      correctIndex: 3,
      hint: "Think about what is actually written to GPU HBM per token in MLA versus MHA.",
      explanation: "Instead of caching full per-head K and V tensors for every token, MLA stores a single narrow latent $c_t^{KV}$ plus a thin 64-dim decoupled rotary key, using linear associativity to fold up-projections into query weights."
    },
    {
      id: "quiz-5",
      title: "Mitigating Recursive Model Collapse",
      question: "Why does training successive model generations purely on prior synthetic outputs cause progressive model collapse, and what breaks the cycle?",
      options: [
        "Repeating any human corpus for 12 epochs restores infinite fresh statistical entropy.",
        "Finite-sample approximation and filtering truncate rare tails and contract variance each cycle; anchoring training with fresh real-world data (or grounded verification) preserves broad support.",
        "Increasing BPE merges past 20 forces empirical variance to vanish identically.",
        "Using YaRN position scaling deletes minority concepts from the training set."
      ],
      correctIndex: 1,
      hint: "Compare the red recursive curve against the dashed green real-data anchor line in Data Collapse view.",
      explanation: "Each finite synthetic resampling step drops rare tail outcomes and compounds approximation bias, shrinking variance by roughly $(N-1)/N$ per generation. Mixing fresh real observations back into each cycle anchors the distribution and halts collapse."
    }
  ],

  diveDeeper: [
    {
      id: "dd-intro-1",
      slideId: "intro-1",
      title: "Byte-Pair Encoding Algorithm and Merge Complexity",
      category: "architecture",
      markdown: "Sennrich et al. [@sennrich2016bpe] adapted Gage's Byte-Pair Encoding compression algorithm to open-vocabulary neural language models. Byte-level BPE initializes the vocabulary with all `256` UTF-8 bytes so unknown-token errors (`<UNK>`) never occur, then iteratively counts adjacent symbol pairs across the pre-tokenized corpus and merges the most frequent pair into a new vocabulary entry. Each merge monotonically shortens sequence length $L$ at the cost of adding one input embedding row and one output unembedding row ($2 d_{\\text{model}}$ parameters).",
      formula: "(a^*, b^*) = \\arg\\max_{(a,b)} \\operatorname{count}(a, b), \\qquad |V_m| = 256 + m",
      citations: ["sennrich2016bpe"]
    },
    {
      id: "dd-intro-2",
      slideId: "intro-2",
      title: "Bits-Per-Byte Information-Theoretic Invariance",
      category: "theory",
      markdown: "Let a raw byte sequence $x_{1:B}$ be segmented by two lossless tokenizers into $T_1$ or $T_2$ tokens. Because a lossless tokenizer is a bijection between byte strings and token sequences, the total negative log-likelihood $\\sum_{t=1}^T -\\ln p(u_t \\mid u_{<t})$ measures the exact same joint log-probability of the document in nats. Dividing by total bytes $B$ and converting nats to bits via $1/\\ln 2$ gives **bits-per-byte (BPB)**, which is strictly invariant to vocabulary size, whereas raw per-token perplexity $\\exp(\\text{NLL}/T)$ scales exponentially with bytes-per-token $B/T$ [@sennrich2016bpe].",
      formula: "\\text{BPB} = \\frac{\\sum_{t=1}^{T} -\\ln p(u_t \\mid u_{<t})}{B \\ln 2} = \\frac{\\text{NLL}_{\\text{token}}}{\\ln(2)\\,(B / T)}, \\qquad \\text{PPL}_{\\text{raw}} = 2^{\\text{BPB}\\cdot (B/T)}",
      citations: ["sennrich2016bpe"]
    },
    {
      id: "dd-intro-3",
      slideId: "intro-3",
      title: "RoPE Wavelength Spectrum and Out-of-Distribution Phase Angles",
      category: "theory",
      markdown: "RoPE [@su2024rope] rotates each 2D feature pair $j \\in \\{0, \\dots, d_h/2 - 1\\}$ by angle $m \\theta_j$ where $\\theta_j = b^{-2j/d_h}$ (typically $b = 10{,}000$ or $500{,}000$), corresponding to wavelength $\\lambda_j = 2\\pi / \\theta_j$. High-frequency pairs ($\\lambda_j \\ll L_{\\text{train}}$) complete many full $2\\pi$ cycles during training and extrapolate naturally, whereas low-frequency pairs ($\\lambda_j > L_{\\text{train}}$) never finish one rotation. Beyond $L_{\\text{train}}$, those slow pairs enter unseen phase angles, corrupting query-key inner products unless rescaled via NTK or YaRN [@peng2023yarn].",
      formula: "\\lambda_j = \\frac{2\\pi}{\\theta_j} = 2\\pi \\, b^{2j/d_h}, \\qquad \\langle R_m q, R_n k \\rangle = q^\\top R_{n-m} k",
      citations: ["su2024rope", "peng2023yarn"]
    },
    {
      id: "dd-intro-4",
      slideId: "intro-4",
      title: "Data-Constrained Scaling Laws and Synthetic Contraction",
      category: "theory",
      markdown: "Classical compute-optimal scaling [@hoffmann2022chinchilla] assumed infinite fresh single-epoch tokens. When unique human text is finite, Muennighoff et al. showed that repeated tokens decay exponentially in marginal value with decay constant $R^* \\approx 4$ epochs, capping effective dataset expansion near $1 + R^* \\approx 5\\times$. Attempting to bypass the human data wall via unchecked recursive synthetic generation triggers **model collapse** [@shumailov2024collapse], where finite-sample variance shrinks geometrically and statistical estimation error accumulates irreversibly.",
      formula: "D_{\\text{eff}}(E) = D_U \\left[1 + R^*\\left(1 - e^{-(E-1)/R^*}\\right)\\right], \\qquad \\mathbb{E}[\\hat{\\sigma}_G^2] = \\left(\\frac{N-1}{N}\\right)^G \\sigma_0^2",
      citations: ["hoffmann2022chinchilla", "shumailov2024collapse"]
    },
    {
      id: "dd-bridge-1",
      slideId: "bridge-1",
      title: "Cross-Lingual Fertility Tax and Quadratic Attention Inflation",
      category: "systems",
      markdown: "Token fertility $F = T / W$ (tokens per word) directly multiplies inference latency and effective context consumption. Because prefill attention scales as $O(L^2)$ and KV cache memory scales linearly with $L$, a script whose fertility is $2.5\\times$ higher than English pays up to $6.25\\times$ more prefill attention FLOPs and loses `60%` of its usable context window on equivalent content [@sennrich2016bpe; @vaswani2017attention]. Modern multilingual tokenizers mitigate this by expanding vocabularies to `100k` to `256k` tokens and balancing corpus sampling temperatures across languages and code.",
      formula: "\\text{Prefill FLOPs} \\propto (F \\cdot W)^2, \\qquad \\text{Effective Words} = \\frac{L_{\\max}}{F}",
      citations: ["sennrich2016bpe", "vaswani2017attention"]
    },
    {
      id: "dd-step-1",
      slideId: "step-1",
      title: "Vocabulary Sizing Tradeoff: Softmax Output Head vs Sequence Compression",
      category: "systems",
      markdown: "Growing the BPE vocabulary $|V|$ reduces token count $L$ and accelerates autoregressive decoding per byte, yet enlarges the final linear projection (`lm_head`) of shape $|V| \\times d_{\\text{model}}$ [@sennrich2016bpe]. On small `1B` to `3B` models, a `256k` vocabulary can consume over `20%` of total parameters and memory bandwidth solely inside the unembedding matmul. Frontier systems choose $|V|$ where marginal reduction in sequence FLOPs balances embedding memory and unembedding softmax compute.",
      formula: "P_{\\text{embed}} = 2 \\, |V| \\, d_{\\text{model}}, \\qquad \\text{FLOPs}_{\\text{step}} \\approx 2 P_{\\text{body}} + 2 |V| d_{\\text{model}}",
      citations: ["sennrich2016bpe", "hoffmann2022chinchilla"]
    },
    {
      id: "dd-bridge-2",
      slideId: "bridge-2",
      title: "Attention Sink Formation Under Causal Softmax Normalization",
      category: "architecture",
      markdown: "Xiao et al. [@xiao2024streamingllm] revealed that transformer heads allocate disproportionately large attention weights to initial tokens (often token `0` through token `3`) regardless of their semantic content. Because autoregressive causal masking makes initial tokens visible to *every* later position, gradient descent naturally turns them into shared bias-like sink keys that absorb excess mass whenever $\\sum_{j} \\exp(q_i^\\top k_j / \\sqrt{d_h})$ has no strong local match. StreamingLLM retains just `4` sink tokens alongside a rolling window of size $W$, enabling stable generation over millions of tokens.",
      formula: "\\alpha_{i,j} = \\frac{\\exp(q_i^\\top k_j / \\sqrt{d_h})}{\\sum_{m \\in \\mathcal{S} \\cup \\mathcal{W}_i} \\exp(q_i^\\top k_m / \\sqrt{d_h})}, \\qquad \\mathcal{S} = \\{0, 1, 2, 3\\}",
      citations: ["xiao2024streamingllm", "vaswani2017attention"]
    },
    {
      id: "dd-step-2",
      slideId: "step-2",
      title: "YaRN NTK-by-Parts Interpolation and Attention Temperature Scaling",
      category: "architecture",
      markdown: "YaRN [@peng2023yarn] improves over both linear Position Interpolation and pure NTK base scaling by partitioning RoPE dimensions using the training-cycle count $r_j = L_{\\text{train}} / \\lambda_j$. Dimensions with $r_j > \\beta$ (high frequency) keep $\\theta_j$ untouched to protect local syntax; dimensions with $r_j < \\alpha$ (low frequency) are scaled by $1/s$; intermediate bands blend smoothly via piecewise-linear ramp $\\gamma(r_j)$. YaRN also scales attention logits by $1/t$ where $\\sqrt{1/t} = 0.1 \\ln(s) + 1$ to compensate for entropy growth across longer contexts.",
      formula: "\\gamma(r_j) = \\operatorname{clip}\\!\\left(\\frac{r_j - \\alpha}{\\beta - \\alpha},\\, 0,\\, 1\\right), \\qquad \\text{logit}' = \\frac{q^\\top k}{t \\sqrt{d_h}}",
      citations: ["peng2023yarn", "su2024rope"]
    },
    {
      id: "dd-bridge-3",
      slideId: "bridge-3",
      title: "Matrix Absorption Identity and Decoupled RoPE in MLA",
      category: "architecture",
      markdown: "In standard Multi-Head Attention or GQA [@ainslie2023gqa], caching $K$ and $V$ requires storing $2 n_{\\text{kv}} d_h$ elements per layer per token. DeepSeek's Multi-Head Latent Attention [@deepseekr1_2025] down-projects $h_t$ to $c_t^{KV} \\in \\mathbb{R}^{d_c}$ with $d_c \\ll n_h d_h$. For the content channel, $(W_i^Q h_q)^\\top (W_i^{UK} c_s^{KV}) = h_q^\\top ((W_i^Q)^\\top W_i^{UK}) c_s^{KV}$ absorbs $W_i^{UK}$ directly into queries offline. Adding a small separate decoupled rotary key $k_s^R = \\operatorname{RoPE}(W^{KR} h_s)$ preserves exact relative position without blocking content absorption.",
      formula: "q_t^\\top k_s = h_t^\\top \\underbrace{\\big((W^{Q,C})^\\top W^{UK}\\big)}_{\\text{absorbed offline}} c_s^{KV} + \\operatorname{RoPE}(W^{QR} h_t)^\\top \\operatorname{RoPE}(W^{KR} h_s)",
      citations: ["deepseekr1_2025", "ainslie2023gqa"]
    },
    {
      id: "dd-step-3",
      slideId: "step-3",
      title: "KV Cache Compression Ratio and Long-Context Batch Concurrency",
      category: "systems",
      markdown: "In autoregressive serving, maximum concurrent batch size is bounded directly by how many KV cache tokens fit in residual GPU HBM after loading model weights. Standard 32-head BF16 MHA consumes $2 \\times 2 \\times 32 \\times 32 \\times 128 = 512\\text{ KiB/tok}$ (`16 GiB` for a single `32k` request). At latent rank ratio `0.125`, MLA caches only $d_c + d_R$ elements per layer (`68 KiB/tok`, `7.5x` smaller than MHA and nearly `2x` smaller than 8-head GQA [@ainslie2023gqa]), unlocking `7x` larger serving batches or longer context windows on identical GPUs [@deepseekr1_2025].",
      formula: "\\text{Compression}_{\\text{MLA}} = \\frac{2 \\, H \\, d_h}{d_{\\text{latent}} + d_{\\text{rope}}}",
      citations: ["deepseekr1_2025", "ainslie2023gqa"]
    },
    {
      id: "dd-bridge-4",
      slideId: "bridge-4",
      title: "Three Error Sources Driving Early vs Late Model Collapse",
      category: "theory",
      markdown: "Shumailov et al. [@shumailov2024collapse] decompose recursive model collapse into three compounding errors: **statistical approximation error** (finite sample size $N$ misses low-probability events), **functional expressivity error** (the model class cannot represent the true distribution exactly), and **functional approximation error** (imperfect SGD convergence and decoding truncation such as top-$p$/temperature). Even a zero-bias Gaussian estimator suffers martingale random-walk drift of the mean and monotonic variance decay unless real data is mixed into each generation.",
      formula: "\\operatorname{Var}(\\hat{\\mu}_G) = \\sigma_0^2 \\sum_{j=1}^{G} \\frac{1}{N} \\left(\\frac{N-1}{N}\\right)^{j-1}, \\qquad \\lim_{G \\to \\infty} \\hat{\\sigma}_G^2 = 0",
      citations: ["shumailov2024collapse"]
    },
    {
      id: "dd-step-4",
      slideId: "step-4",
      title: "Data Accumulation vs Replacement and Grounded Synthetic Verification",
      category: "systems",
      markdown: "Crucial follow-up theory clarifies *when* synthetic data helps versus hurts [@shumailov2024collapse; @deepseekr1_2025]. **Replacing** real data with unverified synthetic outputs drives irreversible collapse, whereas **accumulating** synthetic data alongside a growing or fixed real dataset bounds test error. Furthermore, synthetic data filtered by an external ground-truth verifier (such as unit tests for code or formal proof checkers for math) injects external environmental information rather than recycling internal noise, enabling strong reasoning gains without collapsing distribution support.",
      formula: "p_{G+1} = (1 - \\alpha)\\, p_{\\text{real}} + \\alpha\\, \\hat{p}_{G,\\text{verified}} \\implies \\liminf_{G \\to \\infty} \\operatorname{Var}(p_G) > 0",
      citations: ["shumailov2024collapse", "deepseekr1_2025"]
    }
  ],

  getHandles: (safe: SafeRect, state: LabRenderState<LabL12Sim>): DragHandle[] => {
    syncSimWithParams(state.sim, state.params);
    const panels = computeResponsiveTwoPanels(safe, true, true);
    if (state.sim.view === "bpe") {
      return [
        {
          id: "bpe-handle",
          x: panels.left.x + panels.left.w - 46,
          y: panels.left.y + panels.left.h - 14,
          radius: 10,
          label: `merges: ${state.sim.bpeMerges}`
        }
      ];
    }
    if (state.sim.view === "context") {
      return [
        {
          id: "ctx-seq-handle",
          x: panels.left.x + panels.left.w - 46,
          y: panels.left.y + panels.left.h - 14,
          radius: 10,
          label: `len: ${state.sim.seqLenK}k`
        },
        {
          id: "ctx-mla-handle",
          x: panels.right.x + panels.right.w - 46,
          y: panels.right.y + panels.right.h - 14,
          radius: 10,
          label: `mla: ${state.sim.mlaRankRatio.toFixed(2)}`
        }
      ];
    }
    return [
      {
        id: "collapse-handle",
        x: panels.left.x + panels.left.w - 46,
        y: panels.left.y + panels.left.h - 14,
        radius: 10,
        label: `gen: G${state.sim.synthGen}`
      },
      {
        id: "epoch-handle",
        x: panels.right.x + panels.right.w - 46,
        y: panels.right.y + panels.right.h - 14,
        radius: 10,
        label: `epochs: ${state.sim.epochs}`
      }
    ];
  },

  onDrag: (handleId: string, pointer: PointerCtx, sim: LabL12Sim) => {
    if (handleId === "bpe-handle") {
      const next = clamp(Math.round(sim.bpeMerges + pointer.dx * 0.08), 0, 24);
      sim.bpeMerges = next;
      sim.lastParamsKey = buildParamsKey(sim);
      pointer.setParam?.("bpeMerges", next);
    } else if (handleId === "ctx-seq-handle") {
      const next = clamp(Math.round((sim.seqLenK + pointer.dx * 0.25) / 4) * 4, 4, 64);
      sim.seqLenK = next;
      sim.lastParamsKey = buildParamsKey(sim);
      pointer.setParam?.("seqLenK", next);
    } else if (handleId === "ctx-mla-handle") {
      const next = Number(
        clamp(Math.round((sim.mlaRankRatio + pointer.dx * 0.004) / 0.025) * 0.025, 0.05, 1.0).toFixed(3)
      );
      sim.mlaRankRatio = next;
      sim.lastParamsKey = buildParamsKey(sim);
      pointer.setParam?.("mlaRankRatio", next);
    } else if (handleId === "collapse-handle") {
      const next = clamp(Math.round(sim.synthGen + pointer.dx * 0.05), 0, 10);
      sim.synthGen = next;
      sim.lastParamsKey = buildParamsKey(sim);
      pointer.setParam?.("synthGen", next);
    } else if (handleId === "epoch-handle") {
      const next = clamp(Math.round(sim.epochs + pointer.dx * 0.05), 1, 12);
      sim.epochs = next;
      sim.lastParamsKey = buildParamsKey(sim);
      pointer.setParam?.("epochs", next);
    }
  },

  getHud: (sim: LabL12Sim, params: LabParams): HudMetric[] => {
    syncSimWithParams(sim, params);
    const res = computeTokenizationLongContextData({
      bpeMerges: sim.bpeMerges,
      seqLenK: sim.seqLenK,
      extMethod: sim.extMethod,
      trainLenK: sim.trainLenK,
      sinkEnabled: sim.sinkEnabled,
      mlaRankRatio: sim.mlaRankRatio,
      epochs: sim.epochs,
      synthGen: sim.synthGen
    } as TokenizationLongContextParams);

    if (sim.view === "bpe") {
      return [
        { label: "Vocab Size", value: String(res.vocabSize), tone: "blue" },
        { label: "Bytes / Token", value: res.bytesPerToken.toFixed(2), tone: "green" },
        { label: "Token Count", value: String(res.tokenCount), tone: "orange" },
        { label: "Bits / Byte", value: res.bpbNormalized.toFixed(2), tone: "purple" }
      ];
    }
    if (sim.view === "context") {
      return [
        { label: "Ext Score", value: `${(res.extrapolationMeanScore * 100).toFixed(0)}%`, tone: "blue" },
        { label: "Context Len", value: `${sim.seqLenK}k`, tone: "purple" },
        { label: "Sink Error", value: res.sinkCollapseError.toFixed(2), tone: sim.sinkEnabled ? "green" : "red" },
        { label: "MLA Comp", value: `${res.mlaCompressionRatio.toFixed(1)}x`, tone: "orange" }
      ];
    }
    return [
      { label: "Synth Gen", value: `G=${sim.synthGen}`, tone: "blue" },
      { label: "Model Var", value: `${(res.activeGenVar * 100).toFixed(0)}%`, tone: res.activeGenVar > 0.5 ? "green" : "red" },
      { label: "Tail Cover", value: `${(res.activeGenTailCoverage * 100).toFixed(0)}%`, tone: "orange" },
      { label: "Eff Data", value: `${res.activeEffectiveDataRatio.toFixed(2)}x`, tone: "purple" }
    ];
  },

  draw: (ctx: CanvasRenderingContext2D, safe: SafeRect, state: LabRenderState<LabL12Sim>) => {
    syncSimWithParams(state.sim, state.params);
    const sim = state.sim;
    const panels = computeResponsiveTwoPanels(safe, true, true);
    const res = computeTokenizationLongContextData({
      bpeMerges: sim.bpeMerges,
      seqLenK: sim.seqLenK,
      extMethod: sim.extMethod,
      trainLenK: sim.trainLenK,
      sinkEnabled: sim.sinkEnabled,
      mlaRankRatio: sim.mlaRankRatio,
      epochs: sim.epochs,
      synthGen: sim.synthGen
    });

    if (sim.view === "bpe") {
      const left = drawPanelFrame(
        ctx,
        panels.left.x,
        panels.left.y,
        panels.left.w,
        panels.left.h,
        "BPE Token Compression & Chips",
        undefined,
        PALETTE.blue
      );
      const right = drawPanelFrame(
        ctx,
        panels.right.x,
        panels.right.y,
        panels.right.w,
        panels.right.h,
        "Domain Fertility & BPB Invariant",
        undefined,
        PALETTE.purple
      );
      const isCompact = left.w < 260 || left.h < 165 || right.h < 165;

      // Left panel: BPE token count curve + sample token chips
      ctx.save();
      ctx.beginPath();
      ctx.rect(left.x, left.y, left.w, left.h);
      ctx.clip();

      const showChips = left.h >= 120;
      const chipStripH = showChips ? (isCompact ? 22 : 34) : 0;
      const plotX = left.x + (isCompact ? 28 : 34);
      const plotY = left.y + (isCompact ? 12 : 16);
      const plotW = Math.max(60, left.w - (isCompact ? 38 : 48));
      const plotH = Math.max(36, left.h - plotY + left.y - chipStripH - (isCompact ? 24 : 30));
      const baseY = plotY + plotH;

      const maxTok = Math.max(140, res.bpeCurve[0].tokenCount);
      const minTok = Math.max(40, res.bpeCurve[res.bpeCurve.length - 1].tokenCount - 10);

      ctx.strokeStyle = PALETTE.line;
      ctx.lineWidth = 1;
      for (let g = 0; g <= 3; g++) {
        const py = plotY + (g / 3) * plotH;
        ctx.beginPath();
        ctx.moveTo(plotX, py);
        ctx.lineTo(plotX + plotW, py);
        ctx.stroke();
      }

      ctx.strokeStyle = PALETTE.blue;
      ctx.lineWidth = 2.4;
      ctx.beginPath();
      res.bpeCurve.forEach((pt, idx) => {
        const px = plotX + (pt.merges / 24) * plotW;
        const norm = clamp((pt.tokenCount - minTok) / Math.max(1, maxTok - minTok), 0, 1);
        const py = baseY - norm * plotH;
        if (idx === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      });
      ctx.stroke();

      const curPx = plotX + (sim.bpeMerges / 24) * plotW;
      const curNorm = clamp((res.tokenCount - minTok) / Math.max(1, maxTok - minTok), 0, 1);
      const curPy = baseY - curNorm * plotH;
      ctx.fillStyle = PALETTE.orange;
      ctx.beginPath();
      ctx.arc(curPx, curPy, 5, 0, Math.PI * 2);
      ctx.fill();
      ctx.strokeStyle = "#ffffff";
      ctx.lineWidth = 1.6;
      ctx.stroke();

      ctx.fillStyle = PALETTE.sub;
      ctx.font = isCompact ? "8.5px sans-serif" : "9.5px sans-serif";
      ctx.textAlign = "right";
      ctx.textBaseline = "middle";
      ctx.fillText(String(maxTok), plotX - 4, plotY + 2);
      ctx.fillText(String(minTok), plotX - 4, baseY);

      ctx.textAlign = "left";
      ctx.textBaseline = "top";
      ctx.fillText("0 merges", plotX, baseY + 4);
      ctx.textAlign = "right";
      ctx.fillText(`24 merges (${res.tokenCount} tok)`, plotX + plotW, baseY + 4);

      if (showChips) {
        const chipY = baseY + (isCompact ? 20 : 28);
        let cx = left.x + 6;
        const maxChipX = left.x + left.w - 64;
        ctx.font = isCompact ? "8.5px monospace" : "9.5px monospace";
        for (let i = 0; i < Math.min(res.bpeTokens.length, 10); i++) {
          const tok = res.bpeTokens[i].trim() || "_";
          const tw = Math.max(16, ctx.measureText(tok).width + 10);
          if (cx + tw > maxChipX) break;
          ctx.fillStyle = tok.length > 1 ? "rgba(42, 120, 214, 0.14)" : PALETTE.soft;
          ctx.strokeStyle = tok.length > 1 ? PALETTE.blue : PALETTE.line;
          ctx.lineWidth = 1;
          ctx.fillRect(cx, chipY, tw, isCompact ? 15 : 18);
          ctx.strokeRect(cx, chipY, tw, isCompact ? 15 : 18);
          ctx.fillStyle = PALETTE.ink;
          ctx.textAlign = "center";
          ctx.textBaseline = "middle";
          ctx.fillText(tok, cx + tw * 0.5, chipY + (isCompact ? 7.5 : 9));
          cx += tw + 4;
        }
      }
      ctx.restore();

      // Right panel: Domain fertility bars + BPB invariant
      ctx.save();
      ctx.beginPath();
      ctx.rect(right.x, right.y, right.w, right.h);
      ctx.clip();

      const fert = computeDomainFertility(sim.bpeMerges);
      const rx = right.x + (isCompact ? 8 : 14);
      const rw = Math.max(60, right.w - (isCompact ? 16 : 28));
      const bars = [
        { label: "English", val: fert.english, color: PALETTE.blue },
        { label: "Code & Digits", val: fert.codeDigits, color: PALETTE.orange },
        { label: "Multilingual", val: fert.multilingual, color: PALETTE.purple }
      ];
      const maxFert = 7.0;
      const rowStep = isCompact ? Math.min(24, Math.max(19, (right.h - 24) / 3.4)) : 36;
      const barH = isCompact ? 9 : 13;
      let ry = right.y + (isCompact ? 10 : 18);

      ctx.textBaseline = "alphabetic";
      for (const b of bars) {
        if (ry + barH + 8 > right.y + right.h) break;
        ctx.font = isCompact ? "600 8.5px sans-serif" : "600 10px sans-serif";
        ctx.fillStyle = PALETTE.ink;
        ctx.textAlign = "left";
        ctx.fillText(b.label, rx, ry);
        ctx.textAlign = "right";
        ctx.fillStyle = PALETTE.sub;
        ctx.fillText(`${b.val.toFixed(2)} tok/w`, rx + rw, ry);

        const barY = ry + 3;
        ctx.fillStyle = PALETTE.soft;
        ctx.fillRect(rx, barY, rw, barH);
        ctx.fillStyle = b.color;
        ctx.fillRect(rx, barY, clamp(b.val / maxFert, 0.04, 1) * rw, barH);
        ry += rowStep;
      }

      if (ry + 14 <= right.y + right.h) {
        ctx.textAlign = "left";
        ctx.font = isCompact ? "9px sans-serif" : "10px sans-serif";
        ctx.fillStyle = PALETTE.green;
        ctx.fillText(
          `BPB Invariant: ${res.bpbNormalized.toFixed(2)} | Raw PPL: ${res.rawPplExample.toFixed(1)}`,
          rx,
          Math.min(right.y + right.h - 6, ry + 8)
        );
      }
      ctx.restore();
    } else if (sim.view === "context") {
      const left = drawPanelFrame(
        ctx,
        panels.left.x,
        panels.left.y,
        panels.left.w,
        panels.left.h,
        `Context Extrapolation (${sim.extMethod.toUpperCase()})`,
        undefined,
        PALETTE.blue
      );
      const right = drawPanelFrame(
        ctx,
        panels.right.x,
        panels.right.y,
        panels.right.w,
        panels.right.h,
        "MLA vs GQA/MHA & Sink Status",
        undefined,
        PALETTE.purple
      );
      const isCompact = left.w < 260 || left.h < 165 || right.h < 165;

      // Left panel: Extrapolation curves + trainLenK boundary
      ctx.save();
      ctx.beginPath();
      ctx.rect(left.x, left.y, left.w, left.h);
      ctx.clip();

      const legendY = left.y + (isCompact ? 8 : 11);
      ctx.font = isCompact ? "8.5px sans-serif" : "9.5px sans-serif";
      ctx.textBaseline = "middle";
      const series = [
        { key: "rope", label: "RoPE", color: PALETTE.red },
        { key: "ntk", label: "NTK", color: PALETTE.amber },
        { key: "yarn", label: "YaRN", color: PALETTE.blue },
        { key: "alibi", label: "ALiBi", color: PALETTE.green }
      ] as const;

      let lx = left.x + 6;
      for (const s of series) {
        ctx.fillStyle = s.color;
        ctx.fillRect(lx, legendY - 2, 10, 3);
        ctx.fillStyle = sim.extMethod === s.key ? PALETTE.ink : PALETTE.sub;
        ctx.textAlign = "left";
        ctx.fillText(s.label, lx + 13, legendY);
        lx += isCompact ? 46 : 56;
      }

      const plotX = left.x + (isCompact ? 26 : 32);
      const plotY = left.y + (isCompact ? 20 : 24);
      const plotW = Math.max(60, left.w - (isCompact ? 34 : 44));
      const plotH = Math.max(36, left.h - (isCompact ? 44 : 52));
      const baseY = plotY + plotH;

      ctx.strokeStyle = PALETTE.line;
      ctx.lineWidth = 1;
      for (let g = 0; g <= 2; g++) {
        const py = plotY + (g / 2) * plotH;
        ctx.beginPath();
        ctx.moveTo(plotX, py);
        ctx.lineTo(plotX + plotW, py);
        ctx.stroke();
      }

      const trainX = plotX + clamp(sim.trainLenK / Math.max(4, sim.seqLenK), 0, 1) * plotW;
      ctx.strokeStyle = PALETTE.slate;
      ctx.setLineDash([4, 3]);
      ctx.beginPath();
      ctx.moveTo(trainX, plotY);
      ctx.lineTo(trainX, baseY);
      ctx.stroke();
      ctx.setLineDash([]);

      const drawCurve = (getter: (pt: typeof res.extrapolationCurve[number]) => number, color: string, active: boolean) => {
        ctx.strokeStyle = color;
        ctx.lineWidth = active ? 2.8 : 1.3;
        ctx.globalAlpha = active ? 1.0 : 0.45;
        ctx.beginPath();
        res.extrapolationCurve.forEach((pt, idx) => {
          const px = plotX + (pt.offsetK / Math.max(1, sim.seqLenK)) * plotW;
          const py = baseY - clamp(getter(pt), 0, 1) * plotH;
          if (idx === 0) ctx.moveTo(px, py);
          else ctx.lineTo(px, py);
        });
        ctx.stroke();
        ctx.globalAlpha = 1.0;
      };

      drawCurve((p) => p.ropeScore, PALETTE.red, sim.extMethod === "rope");
      drawCurve((p) => p.ntkScore, PALETTE.amber, sim.extMethod === "ntk");
      drawCurve((p) => p.yarnScore, PALETTE.blue, sim.extMethod === "yarn");
      drawCurve((p) => p.alibiScore, PALETTE.green, sim.extMethod === "alibi");

      ctx.fillStyle = PALETTE.sub;
      ctx.font = isCompact ? "8.5px sans-serif" : "9.5px sans-serif";
      ctx.textAlign = "right";
      ctx.textBaseline = "middle";
      ctx.fillText("1.0", plotX - 4, plotY + 2);
      ctx.fillText("0.0", plotX - 4, baseY);
      ctx.textBaseline = "top";
      ctx.textAlign = "left";
      ctx.fillText(`Train ${sim.trainLenK}k`, Math.min(plotX + plotW - 48, trainX + 3), baseY + 4);
      ctx.restore();

      // Right panel: MLA vs GQA vs MHA KV cache bars + Sink status pill
      ctx.save();
      ctx.beginPath();
      ctx.rect(right.x, right.y, right.w, right.h);
      ctx.clip();

      const rx = right.x + (isCompact ? 8 : 14);
      const reserveMlaHandleCol = panels.right.h < 135;
      const rw = reserveMlaHandleCol
        ? Math.max(60, right.w - 104)
        : Math.max(60, right.w - (isCompact ? 16 : 28));
      const mhaKiB = res.mhaKvBytesPerToken / 1024;
      const gqaKiB = mhaKiB / 4;
      const mlaKiB = res.mlaKvBytesPerToken / 1024;
      const kvBars = [
        { label: "MHA (32 KV)", val: mhaKiB, color: PALETTE.amber },
        { label: "GQA (8 KV)", val: gqaKiB, color: PALETTE.blue },
        { label: `MLA (${res.mlaCompressionRatio.toFixed(1)}x)`, val: mlaKiB, color: PALETTE.purple }
      ];
      const rowStep = isCompact ? Math.min(22, Math.max(18, (right.h - 24) / 3.5)) : 34;
      const barH = isCompact ? 8 : 12;
      let ry = right.y + (isCompact ? 10 : 16);

      ctx.textBaseline = "alphabetic";
      for (const b of kvBars) {
        if (ry + barH + 8 > right.y + right.h) break;
        ctx.font = isCompact ? "600 8.5px sans-serif" : "600 10px sans-serif";
        ctx.fillStyle = PALETTE.ink;
        ctx.textAlign = "left";
        ctx.fillText(b.label, rx, ry);
        ctx.textAlign = "right";
        ctx.fillStyle = PALETTE.sub;
        ctx.fillText(`${b.val.toFixed(0)} KiB/tok`, rx + rw, ry);

        const barY = ry + 3;
        ctx.fillStyle = PALETTE.soft;
        ctx.fillRect(rx, barY, rw, barH);
        ctx.fillStyle = b.color;
        ctx.fillRect(rx, barY, clamp(b.val / Math.max(1, mhaKiB), 0.03, 1) * rw, barH);
        ry += rowStep;
      }

      if (ry + 14 <= right.y + right.h) {
        drawPillLabel(
          ctx,
          sim.sinkEnabled
            ? `Sink Anchored (H=${res.sinkEntropy.toFixed(2)})`
            : `No Sink Spike (err=${res.sinkCollapseError.toFixed(2)})`,
          rx,
          Math.min(right.y + right.h - 10, ry + 8),
          {
            align: "left",
            color: sim.sinkEnabled ? PALETTE.green : PALETTE.red,
            border: sim.sinkEnabled ? PALETTE.green : PALETTE.red,
            font: isCompact ? "600 8.5px monospace" : "600 9.5px monospace",
            maxWidth: reserveMlaHandleCol ? rw : rw - 60
          }
        );
      }
      ctx.restore();
    } else {
      const left = drawPanelFrame(
        ctx,
        panels.left.x,
        panels.left.y,
        panels.left.w,
        panels.left.h,
        "Recursive Synthetic Model Collapse",
        undefined,
        PALETTE.red
      );
      const right = drawPanelFrame(
        ctx,
        panels.right.x,
        panels.right.y,
        panels.right.w,
        panels.right.h,
        "Epoch Diminishing Returns",
        undefined,
        PALETTE.purple
      );
      const isCompact = left.w < 260 || left.h < 165 || right.h < 165;

      // Left panel: Model collapse curve (empirical variance & tail coverage + anchored baseline)
      ctx.save();
      ctx.beginPath();
      ctx.rect(left.x, left.y, left.w, left.h);
      ctx.clip();

      const legendY = left.y + (isCompact ? 8 : 11);
      ctx.font = isCompact ? "8.5px sans-serif" : "9.5px sans-serif";
      ctx.textBaseline = "middle";
      ctx.textAlign = "left";
      ctx.fillStyle = PALETTE.red;
      ctx.fillText("Var", left.x + 8, legendY);
      ctx.fillStyle = PALETTE.orange;
      ctx.fillText("Tail", left.x + 36, legendY);
      ctx.fillStyle = PALETTE.green;
      ctx.fillText("Real Anchor", left.x + 68, legendY);

      const plotX = left.x + (isCompact ? 26 : 32);
      const plotY = left.y + (isCompact ? 20 : 24);
      const plotW = Math.max(60, left.w - (isCompact ? 34 : 44));
      const plotH = Math.max(36, left.h - (isCompact ? 44 : 52));
      const baseY = plotY + plotH;

      ctx.strokeStyle = PALETTE.line;
      ctx.lineWidth = 1;
      for (let g = 0; g <= 2; g++) {
        const py = plotY + (g / 2) * plotH;
        ctx.beginPath();
        ctx.moveTo(plotX, py);
        ctx.lineTo(plotX + plotW, py);
        ctx.stroke();
      }

      // Real-data anchored reference line (variance stays near 1.0)
      ctx.strokeStyle = PALETTE.green;
      ctx.lineWidth = 1.6;
      ctx.setLineDash([4, 3]);
      ctx.beginPath();
      ctx.moveTo(plotX, plotY + 0.08 * plotH);
      ctx.lineTo(plotX + plotW, plotY + 0.14 * plotH);
      ctx.stroke();
      ctx.setLineDash([]);

      // Empirical variance curve
      ctx.strokeStyle = PALETTE.red;
      ctx.lineWidth = 2.4;
      ctx.beginPath();
      res.collapseCurve.forEach((pt, idx) => {
        const px = plotX + (pt.gen / 10) * plotW;
        const py = baseY - clamp(pt.empiricalVar, 0, 1) * plotH;
        if (idx === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      });
      ctx.stroke();

      // Tail coverage curve
      ctx.strokeStyle = PALETTE.orange;
      ctx.lineWidth = 2.0;
      ctx.beginPath();
      res.collapseCurve.forEach((pt, idx) => {
        const px = plotX + (pt.gen / 10) * plotW;
        const py = baseY - clamp(pt.tailCoverage, 0, 1) * plotH;
        if (idx === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      });
      ctx.stroke();

      const actX = plotX + (sim.synthGen / 10) * plotW;
      const actY = baseY - clamp(res.activeGenVar, 0, 1) * plotH;
      ctx.fillStyle = PALETTE.blue;
      ctx.beginPath();
      ctx.arc(actX, actY, 5, 0, Math.PI * 2);
      ctx.fill();
      ctx.strokeStyle = "#ffffff";
      ctx.lineWidth = 1.6;
      ctx.stroke();

      ctx.fillStyle = PALETTE.sub;
      ctx.font = isCompact ? "8.5px sans-serif" : "9.5px sans-serif";
      ctx.textAlign = "right";
      ctx.textBaseline = "middle";
      ctx.fillText("1.0", plotX - 4, plotY + 2);
      ctx.fillText("0.0", plotX - 4, baseY);
      ctx.textBaseline = "top";
      ctx.textAlign = "left";
      ctx.fillText("G=0", plotX, baseY + 4);
      ctx.restore();

      // Right panel: Muennighoff repeated-epoch diminishing returns
      ctx.save();
      ctx.beginPath();
      ctx.rect(right.x, right.y, right.w, right.h);
      ctx.clip();

      const rPlotX = right.x + (isCompact ? 26 : 32);
      const rPlotY = right.y + (isCompact ? 16 : 20);
      const rPlotW = Math.max(60, right.w - (isCompact ? 34 : 44));
      const rPlotH = Math.max(36, right.h - (isCompact ? 40 : 48));
      const rBaseY = rPlotY + rPlotH;

      ctx.strokeStyle = PALETTE.line;
      ctx.lineWidth = 1;
      for (let g = 0; g <= 2; g++) {
        const py = rPlotY + (g / 2) * rPlotH;
        ctx.beginPath();
        ctx.moveTo(rPlotX, py);
        ctx.lineTo(rPlotX + rPlotW, py);
        ctx.stroke();
      }

      ctx.font = "8px ui-monospace, monospace";
      ctx.fillStyle = PALETTE.sub;
      ctx.textAlign = "right";
      ctx.textBaseline = "middle";
      const ratioTicks = rPlotH >= 38 ? [0, 6, 12] : [0, 12];
      for (const rv of ratioTicks) {
        const ty = rBaseY - (rv / 12) * rPlotH;
        ctx.fillText(String(rv), rPlotX - 4, ty);
      }
      ctx.textBaseline = "alphabetic";

      // Linear 1:1 fresh-data baseline (scaled to max 12)
      ctx.strokeStyle = PALETTE.mute;
      ctx.setLineDash([4, 3]);
      ctx.beginPath();
      ctx.moveTo(rPlotX, rBaseY - (1 / 12) * rPlotH);
      ctx.lineTo(rPlotX + rPlotW, rPlotY);
      ctx.stroke();
      ctx.setLineDash([]);

      // Effective data ratio curve (saturating toward 5x)
      ctx.strokeStyle = PALETTE.purple;
      ctx.lineWidth = 2.5;
      ctx.beginPath();
      res.muennighoffCurve.forEach((pt, idx) => {
        const px = rPlotX + ((pt.epoch - 1) / 11) * rPlotW;
        const py = rBaseY - clamp(pt.effectiveRatio / 12.0, 0, 1) * rPlotH;
        if (idx === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      });
      ctx.stroke();

      const epX = rPlotX + ((sim.epochs - 1) / 11) * rPlotW;
      const epY = rBaseY - clamp(res.activeEffectiveDataRatio / 12.0, 0, 1) * rPlotH;
      ctx.fillStyle = PALETTE.orange;
      ctx.beginPath();
      ctx.arc(epX, epY, 5, 0, Math.PI * 2);
      ctx.fill();
      ctx.strokeStyle = "#ffffff";
      ctx.lineWidth = 1.6;
      ctx.stroke();

      ctx.fillStyle = PALETTE.ink;
      ctx.font = isCompact ? "8.5px sans-serif" : "9.5px sans-serif";
      ctx.textAlign = "left";
      ctx.textBaseline = "top";
      ctx.fillText(`Eff: ${res.activeEffectiveDataRatio.toFixed(2)}x / ${sim.epochs} ep`, rPlotX, rBaseY + 4);
      ctx.restore();
    }

    const handles = labL12TokenizationLongContextData.getHandles
      ? labL12TokenizationLongContextData.getHandles(safe, state)
      : [];
    for (const h of handles) {
      drawDragHandle(ctx, h, {
        hovered: isHandleFocused(state, h.id) || state.hoveredHandle === h.id
      });
    }
  },

  Inspector: LabL12Inspector
};
