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
      body: "Why does a capable transformer split non-English scripts into extra pieces, break beyond its training window, and forget rare facts when retrained on its own outputs? Everything begins with **Byte-Pair Encoding (BPE)**, which starts from 256 UTF-8 byte tokens and greedily merges the most frequent adjacent pair into new subwords. On the left (or top) panel, the blue curve tracks token count beside merged subword chips as BPE Merge Budget grows; on the right (or bottom), bars show **token fertility** (tokens per word) across English, code, and multilingual text above the green invariant `BPB: 1.45` and Raw PPL readout.",
      callout: "Token boundaries, phase wavelengths, and data tails govern every stage of an LLM pipeline.",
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
      body: "Raising BPE Merge Budget shrinks sequence length $L$, slashing quadratic $O(L^2)$ attention compute while adding rows to the token embedding table. However, predicting a longer multi-byte subword in one step packs more surprise into each token, so **raw per-token perplexity** ($\\exp(\\text{NLL}_{\\text{token}})$) climbs from `2.73` at `0` merges (`137` tokens, `1.00` bytes/token) to `5.98` at `24` merges (`77` tokens, `1.78` bytes/token), while byte tokenizers look artificially low! Dividing by bytes per token restores invariant **bits-per-byte** ($\\text{BPB} = 1.45$) for fair comparisons across vocabularies.",
      callout: "Compare models across tokenizers with bits-per-byte, never raw per-token perplexity.",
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
      body: "Unscaled **RoPE** ([Lab L.1](#lab=transformer-attention-rope-gqa-modern-decoder)) fails past Trained Window `4k` as slow pairs hit unseen angles at `32k` (`31.5%`). **ALiBi** linear penalties score `53.3%`, **NTK** base scaling hits `84.6%`, and **YaRN** interpolates slow bands while keeping fast local bands intact (`96.0%`). **StreamingLLM Attention Sinks** anchor token 0 to absorb leftover softmax mass (error `1.22` to `0.02`). DeepSeek **MLA** caches a low-rank latent $c_t^{KV}$ plus a 64-dim decoupled RoPE key (`7.5x` smaller at `0.125`).",
      callout: "YaRN fixes phase extrapolation, Sinks stabilize streaming softmax, and MLA cuts KV memory.",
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
      body: "Repeating data triggers **Muennighoff saturation** ($R^* = 4$): returns flatten past four Corpus Epochs (`4.30x` effective data at `8`). Recursive synthetic training triggers **model collapse**: across Synthetic Generation $G$, finite-sample variance decays as $((N-1)/N)^G \\sigma_0^2$, erasing rare tails (**early collapse**) before common modes (**late collapse**). At `G = 8`, variance is `31.0%` and tails `50.6%` unless anchored by real data. See [Lab L.1](#lab=transformer-attention-rope-gqa-modern-decoder) and [Lab L.2](#lab=chinchilla-scaling-laws-mup-emergence).",
      callout: "Fresh real data anchors variance against recursive tail truncation and model collapse.",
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
      body: "Raise BPE Merge Budget from `2` toward `18` or higher and watch the left (or top) blue curve fall from `126` tokens (`1.09` bytes/token) down to `89` tokens (`1.54` bytes/token) as pairs fold into wider subword chips. On the right (or bottom), English fertility drops sharply toward roughly `1.3` tokens per word at full budget, while code digits and non-Latin UTF-8 scripts stay more fragmented. Notice **Raw PPL** climb alongside longer tokens (`2.98` to `4.70`) even though `BPB` remains locked at `1.45`.",
      tryPrompt: "Raise BPE Merge Budget to 18 or more merges to compress subwords and cut attention compute.",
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
      takeaway: "More BPE merges lower token fertility and $O(L^2)$ attention FLOPs while holding bits-per-byte fixed.",
      whyExplanation:
        "Greedy merges trade extra rows in the input and output embedding matrices for a shorter sequence length $L$, shrinking quadratic attention work by $L^2$. Because each prediction step now spans more UTF-8 bytes, negative log-likelihood per token ($\\text{NLL}_{\\text{token}}$) and raw perplexity rise automatically, yet normalizing by $\\ln(2) \\cdot \\text{bytes/token}$ cancels that granularity shift.",
      goal: {
        prompt: "Raise BPE Merge Budget to 18 or higher in the BPE Tokenizer view.",
        check: (sim: LabL12Sim) => sim.view === "bpe" && sim.bpeMerges >= 18,
        progressText: (sim: LabL12Sim) => `Merges: ${sim.bpeMerges} / 18+ target`
      },
      bridgePages: [
        {
          id: "bridge-1",
          kicker: "Cross-Script Equity",
          title: "Fertility Across Languages and Code",
          body: "Greedy BPE learns merge priorities directly from character frequencies in its training corpus, so high-resource English prose compresses near `1.3` tokens per word at a full vocabulary budget. Indented code, numeric digit strings, and non-Latin UTF-8 scripts occupy smaller corpus fractions and therefore suffer much higher **token fertility** (tokens per word). Extra tokens consume limited context window slots, slow autoregressive decoding, and inflate inference cost proportionally.",
          callout: "Lower fertility directly multiplies effective context length and decoding speed."
        }
      ],
      formalization: {
        label: "Bits-Per-Byte Normalization",
        formula: "\\text{BPB} = \\frac{\\text{NLL}_{\\text{token}}}{\\ln(2) \\cdot (\\text{bytes} / \\text{token})}",
        citations: ["sennrich2016bpe"]
      },
      microCheck: {
        question: "Why does raw per-token perplexity climb as you merge more bytes into a larger BPE vocabulary even when model compression stays unchanged?",
        options: [
          "Longer subword tokens pack more bytes of surprise into each prediction step, raising per-token cross-entropy while bits-per-byte stays fixed",
          "Increasing vocabulary size forces the causal attention mask to become bidirectional",
          "BPE merges eliminate all positional phase errors inside rotary embeddings",
          "Embedding matrices require zero gradient updates once merges exceed sixteen"
        ],
        correctIndex: 0,
        hint: "Compare Raw PPL at 0 merges (1.00 bytes/token) against 24 merges (1.78 bytes/token) when BPB stays locked at 1.45.",
        explanation: "Because Raw PPL equals exp(NLL_token) = exp(BPB * ln(2) * bytes/token), coarser subwords pack more bytes of uncertainty per step and raise Raw PPL (2.73 at 0 merges vs 5.98 at 24 merges), whereas fragmented byte vocabularies look artificially low; dividing by bytes per token restores invariant BPB = 1.45."
      }
    },
    {
      id: "step-2",
      title: "YaRN Extrapolation, ALiBi & Attention Sinks",
      body: "Switch to Long Context & MLA, where Context Length (k) starts at `32k` past Trained Window (k) `4k` (dashed vertical line on the left or top chart). Unscaled RoPE (red) drops to `31.5%` mean score past `4k`, while ALiBi (green) holds `53.3%` and NTK (amber) reaches `84.6%`. Select **YaRN** (blue, `96.0%`) in Position Method and toggle Attention Sink from `Off` (Sink Error `1.22`) to `Anchored` (`0.02`) on the right (or bottom) pill to stabilize sliding-window softmax distributions.",
      tryPrompt: "Switch to Long Context & MLA, select YaRN, keep Context Length (k) at 32k or higher, and anchor Attention Sink.",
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
      takeaway: "YaRN preserves high-frequency local resolution while interpolating low-frequency RoPE bands; Sinks stabilize softmax.",
      whyExplanation:
        "Fast-rotating rotary pairs already spin through many full cycles inside the `4k` pretraining window, so stretching them blurs local syntax order and relative punctuation distances. Applying a smooth band-wise ramp keeps short wavelengths exact while dividing only slow wavelengths that never completed one cycle, and anchoring token 0 supplies a learned neutral target for surplus softmax probability mass.",
      goal: {
        prompt: "Select YaRN in Position Method, enable Attention Sink, and keep Context Length (k) at 32k or above.",
        check: (sim: LabL12Sim) =>
          sim.view === "context" &&
          sim.extMethod === "yarn" &&
          sim.sinkEnabled &&
          sim.seqLenK >= 32,
        progressText: (sim: LabL12Sim) =>
          `Method: ${sim.extMethod.toUpperCase()} | Sink: ${sim.sinkEnabled ? "On" : "Off"} | Len: ${sim.seqLenK}k`
      },
      bridgePages: [
        {
          id: "bridge-2",
          kicker: "Streaming Softmax",
          title: "Why Softmax Needs an Attention Sink",
          body: "Standard causal attention uses **softmax**, forcing weights over all visible keys to sum to exactly `1.0` on every decoding step even when no recent token matches the query. During pretraining, models solve that constraint by parking leftover probability mass on the very first token (`token 0`). When sliding-window streaming evicts `token 0` from the cache, the model loses its dump target and spikes erratically (Sink Error `1.22`); keeping just a few initial sink tokens drops error to `0.02`.",
          callout: "Retaining just a few initial sink tokens restores infinite-length streaming stability."
        }
      ],
      formalization: {
        label: "YaRN Frequency-Band Ramp",
        formula: "\\theta'_j = (1 - \\gamma(r_j)) \\frac{\\theta_j}{s} + \\gamma(r_j)\\theta_j, \\quad r_j = \\frac{L_{\\text{train}}}{\\lambda_j}",
        citations: ["su2024rope", "peng2023yarn", "xiao2024streamingllm"]
      },
      microCheck: {
        question: "What happens if you evict token 0 from the KV cache during sliding-window streaming inference?",
        options: [
          "The BPE tokenizer reverts all merged subwords back into raw UTF-8 bytes",
          "Attention scores lose their learned softmax dump target, causing spikes and perplexity collapse",
          "Rotary frequencies automatically double to compensate for shorter cache length",
          "Low-rank MLA latent vectors expand back to full Multi-Head Attention width"
        ],
        correctIndex: 1,
        hint: "Softmax weights must sum to 1 even when a query finds no strong local match.",
        explanation: "Models routinely assign excess softmax mass to early tokens like token 0; removing that sink forces erratic attention spikes on local window boundaries."
      }
    },
    {
      id: "step-3",
      title: "Multi-Head Latent Attention (MLA) KV Compression",
      body: "Examine the right (or bottom) memory bars in Long Context & MLA comparing standard **Multi-Head Attention (MHA)** (32 KV heads, `512 KiB/tok`), **Grouped-Query Attention (GQA)** (8 KV heads, `128 KiB/tok`), and **Multi-Head Latent Attention (MLA)**. Starting at MLA Rank Ratio `0.60`, MLA still consumes a large fraction of MHA's high-bandwidth GPU memory (**HBM**) footprint. Lower MLA Rank Ratio to `0.15` or below (`0.15` gives `6.3x` compression at `80.8 KiB/tok`; `0.125` hits `7.5x` at `68.0 KiB/tok`) to slash KV cache traffic per token.",
      tryPrompt: "Lower MLA Rank Ratio to 0.15 or below so KV compression exceeds 6x over MHA.",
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
      takeaway: "MLA compresses keys and values into a narrow latent bottleneck, shrinking KV memory far below standard MHA.",
      whyExplanation:
        "During long-context autoregressive decoding, loading cached per-head K and V matrices from GPU HBM dominates step latency far more than arithmetic FLOPs. Compressing hidden states into one shared low-rank vector $c_t^{KV}$ per token shrinks bytes fetched by over 6x, and matrix associativity lets inference fold the linear up-projection directly into query weights without rebuilding full head tensors.",
      goal: {
        prompt: "Reduce MLA Rank Ratio to 0.15 or lower in the Long Context & MLA view.",
        check: (sim: LabL12Sim) => sim.view === "context" && sim.mlaRankRatio <= 0.15,
        progressText: (sim: LabL12Sim) => `MLA rank ratio: ${sim.mlaRankRatio.toFixed(3)} (target <= 0.150)`
      },
      bridgePages: [
        {
          id: "bridge-3",
          kicker: "Absorbable Latents",
          title: "Decoupled RoPE Inside Latent KV Caches",
          body: "In linear attention without position rotations, query matrix $W^Q$ can absorb the key up-projection $W^{UK}$ once offline, so the GPU only stores and reads the tiny latent vector $c_t^{KV}$ from **HBM** (high-bandwidth GPU memory). Because RoPE inserts a position-dependent rotation matrix $R_m$ between $Q$ and $K$, putting RoPE inside the latent breaks associativity and blocks absorption. MLA fixes this by caching a small separate 64-dim **decoupled rotary key** beside the compressed content latent.",
          callout: "Absorbable content latents plus a thin rotary key enable 8x+ KV compression."
        }
      ],
      formalization: {
        label: "MLA Low-Rank KV Latent",
        formula: "c_t^{KV} = W^{DKV} h_t, \\quad [k_t^C; v_t^C] = [W^{UK}; W^{UV}] c_t^{KV}",
        citations: ["deepseekr1_2025"]
      },
      microCheck: {
        question: "Why does MLA allocate a small decoupled rotary key alongside the compressed KV latent vector?",
        options: [
          "To inject position-dependent RoPE rotations without blocking linear weight absorption",
          "To increase vocabulary embedding dimensions for multilingual byte fallback",
          "To disable causal masking during autoregressive code decoding",
          "To ensure synthetic training data preserves heavy-tailed variance"
        ],
        correctIndex: 0,
        hint: "Think about matrix associativity between query projections and position-dependent rotation matrices.",
        explanation: "Position-dependent RoPE rotations break matrix absorption of the up-projection into queries; separating a small rotary key keeps content latents fully absorbable."
      }
    },
    {
      id: "step-4",
      title: "Recursive Model Collapse & Epoch Saturation",
      body: "Switch to Data Collapse to inspect two twin ceilings of finite datasets. On the left (or top) plot, advancing Synthetic Generation $G$ shows recursive variance (red) and rare-event tail coverage (orange) plunging far below the dashed green real-data anchor line (`100%` at `G = 0` down to `32.7%` variance and `52.6%` tails at `G = 7`). On the right (or bottom), purple **Muennighoff effective data** bends sharply below the linear 1:1 dashed baseline (`3.85x` at `6` Corpus Epochs, `4.74x` at `12`). Push to `G >= 7` and `6+` Corpus Epochs.",
      tryPrompt: "Switch to Data Collapse and advance Synthetic Generation to 7+ and Corpus Epochs to 6+.",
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
      takeaway: "Pure recursive synthetic loops collapse distribution tails; fresh real-data anchoring and curated diversity preserve coverage.",
      whyExplanation:
        "Every time a finite sample of size $N$ is drawn from the previous generator and refit, rare outcomes drop out by sampling noise and likelihood bias pulls mass inward, multiplying variance by $(N-1)/N$ per cycle. Mixing verified real observations back into each training round interrupts that contraction loop so the distribution retains broad support rather than collapsing onto a narrow cliché.",
      goal: {
        prompt: "In Data Collapse view, set Synthetic Generation to 7+ and Corpus Epochs to 6+.",
        check: (sim: LabL12Sim) =>
          sim.view === "collapse" && sim.synthGen >= 7 && sim.epochs >= 6,
        progressText: (sim: LabL12Sim) =>
          `Gen: G=${sim.synthGen} (target >=7) | Epochs: ${sim.epochs} (target >=6)`
      },
      bridgePages: [
        {
          id: "bridge-4",
          kicker: "Early vs Late Collapse",
          title: "Early vs Late Collapse Dynamics",
          body: "Recursive degradation unfolds in two distinct stages. **Early model collapse** quietly trims low-probability **tails** (rare historical facts, niche code idioms, and minority styles) while everyday fluency and the central **modal mean** (most common phrases) still look convincing. **Late collapse** compounds sampling loss until even broad modes vanish, shrinking outputs to repetitive high-probability loops (`8.0%` variance at `G = 10`). Grounding each round with fresh real data stabilizes tails across generations.",
          callout: "Even a small fraction of verified real data stabilizes variance across generations."
        }
      ],
      formalization: {
        label: "Finite-Sample Variance Decay",
        formula: "\\mathbb{E}[\\hat{\\sigma}_G^2] \\approx \\left(\\frac{N - 1}{N}\\right)^G \\sigma_0^2",
        citations: ["shumailov2024collapse"]
      },
      microCheck: {
        question: "Which part of a learned data distribution disappears first during recursive synthetic model collapse?",
        options: [
          "The central modal mean of the most common English words",
          "The rotary positional embedding frequencies at short distances",
          "Low-probability tails and minority concepts that are under-sampled each generation",
          "The BPE vocabulary merge table stored in the tokenizer"
        ],
        correctIndex: 2,
        hint: "Finite samples miss rare events first, and filtering concentrates mass near the mode.",
        explanation: "Rare tail events fail to appear in finite synthetic resamples, so tail coverage shrinks immediately while the mean can linger near the original center."
      }
    }
  ],

  masteryQuiz: [
    {
      id: "quiz-1",
      title: "Tokenizer Comparison Metric",
      question: "Why must two language models with different BPE vocabulary sizes be compared using bits-per-byte rather than raw per-token perplexity?",
      options: [
        "Coarser vocabularies pack more bytes per token, inflating per-token cross-entropy and raw perplexity even at identical byte compression",
        "Per-token perplexity ignores the softmax temperature used during inference",
        "Bits-per-byte cancels out the quadratic cost of multi-head causal attention",
        "Larger BPE vocabularies disable gradient flow through the output head"
      ],
      correctIndex: 0,
      hint: "Normalize log-likelihood by the average bytes represented by each token.",
      explanation: "Longer subwords raise raw per-token perplexity (5.98 at 24 merges vs 2.73 at 0 byte merges) while byte tokenizers appear artificially low; dividing NLL by ln(2) times bytes per token holds BPB invariant at 1.45."
    },
    {
      id: "quiz-2",
      title: "YaRN vs Naive Position Interpolation",
      question: "What advantage does YaRN frequency-band interpolation offer over uniformly dividing all RoPE frequencies by a context scale factor?",
      options: [
        "It eliminates the need for causal masking in decoder-only transformers",
        "It preserves fast high-frequency bands for local syntax while smoothly stretching slow low-frequency bands",
        "It doubles the number of key-value heads stored in GPU HBM",
        "It replaces rotary rotations with additive sinusoidal embeddings from layer zero"
      ],
      correctIndex: 1,
      hint: "High-frequency dimensions complete many rotations inside the training window and do not suffer unseen phases.",
      explanation: "Uniform scaling blurs fine local relative distances; YaRN leaves high-frequency components untouched and interpolates only wavelengths longer than the training window."
    },
    {
      id: "quiz-3",
      title: "StreamingLLM Attention Sinks",
      question: "Why does preserving token 0 as an Attention Sink prevent perplexity collapse in sliding-window streaming generation?",
      options: [
        "Token 0 stores the entire BPE merge dictionary inside its value vector",
        "Removing token 0 shrinks the MLA latent dimension below rank one",
        "Softmax weights must sum to one, so retaining token 0 provides a stable sink for unused attention mass",
        "Token 0 forces all rotary wavelengths to become periodic multiples of the window size"
      ],
      correctIndex: 2,
      hint: "Think about the softmax normalization constraint when no recent token strongly matches the query.",
      explanation: "Because attention weights sum to 1, transformers learn to dump excess attention onto initial tokens; keeping those sink tokens stabilizes softmax distributions."
    },
    {
      id: "quiz-4",
      title: "MLA Memory Advantage",
      question: "How does Multi-Head Latent Attention (MLA) reduce KV cache memory during long-context inference?",
      options: [
        "By dropping all attention heads beyond the first four layers",
        "By quantizing BPE token IDs from 32-bit integers down to 4-bit integers",
        "By retraining the model on synthetic outputs at every inference prompt",
        "By projecting keys and values into a shared low-rank latent vector cached per token"
      ],
      correctIndex: 3,
      hint: "Instead of caching full per-head K and V tensors, cache one compact bottleneck vector.",
      explanation: "MLA caches a single low-rank latent vector plus a small decoupled rotary key per token, achieving substantial memory reduction compared to standard MHA."
    },
    {
      id: "quiz-5",
      title: "Mitigating Recursive Model Collapse",
      question: "What causes variance and tail coverage to decay across recursive synthetic training generations, and how is collapse prevented?",
      options: [
        "Finite-sample approximation and filtering truncate rare tails; anchoring each generation with fresh real data preserves support",
        "Increasing BPE merges above 20 forces Gaussian variance to vanish identically",
        "Using ALiBi position biases deletes minority classes from the training set",
        "Repeating the same corpus for 12 epochs restores infinite fresh statistical entropy"
      ],
      correctIndex: 0,
      hint: "Compare recursive self-consumption against mixing real-world observations back into the corpus.",
      explanation: "Each synthetic resampling step loses rare tail samples and compounds approximation error; mixing verified real data breaks the contraction toward a single mode."
    }
  ],

  diveDeeper: [
    {
      id: "dive-bpe-bpb",
      title: "Byte-Pair Encoding & Bits-Per-Byte Normalization",
      category: "architecture",
      markdown:
        "Sennrich et al. (2016) adapted Byte-Pair Encoding (BPE) [@sennrich2016bpe] to open-vocabulary neural language modeling by iteratively merging the most frequent adjacent character or byte pairs. Larger merge budgets compress English prose to roughly 1.3 tokens per word while increasing embedding parameter memory and leaving code or non-Latin text more fragmented. To compare models across different tokenizers fairly, perplexity must be normalized by token compression into bits-per-byte.",
      formula: "\\text{BPB} = \\frac{\\text{NLL}_{\\text{token}}}{\\ln(2) \\cdot \\text{bytes/token}}",
      citations: ["sennrich2016bpe"]
    },
    {
      id: "dive-yarn-sinks-mla",
      title: "RoPE Extrapolation, Attention Sinks & MLA",
      category: "systems",
      markdown:
        "Rotary Position Embeddings [@su2024rope] degrade past their pretraining length because low-frequency dimensions encounter unvisited phase angles. YaRN [@peng2023yarn] blends linear interpolation and unscaled high frequencies via an NTK-by-parts ramp, while StreamingLLM [@xiao2024streamingllm] retains initial Attention Sink tokens to stabilize softmax normalization in bounded windows. Multi-Head Latent Attention, popularized in DeepSeek models [@deepseekr1_2025], pairs a compressed KV latent with a small decoupled rotary key for extreme KV memory savings.",
      formula: "\\text{Compression}_{\\text{MLA}} = \\frac{2 \\cdot H \\cdot d_h}{d_{\\text{latent}} + d_{\\text{rope}}}",
      citations: ["su2024rope", "peng2023yarn", "xiao2024streamingllm", "deepseekr1_2025"]
    },
    {
      id: "dive-collapse-epochs",
      title: "Recursive Model Collapse & Epoch Saturation",
      category: "theory",
      markdown:
        "Shumailov et al. (2024) proved that recursively training generative models on outputs sampled from prior generations induces progressive variance shrinkage and tail loss [@shumailov2024collapse]. Meanwhile, repeating a fixed human corpus yields saturating effective data gains past roughly four epochs. Sustaining frontier scaling therefore demands fresh real-world distributions or grounded verification rather than unchecked synthetic self-consumption.",
      formula: "\\text{Effective Data}(E) \\approx 1 + R^*\\left(1 - e^{-(E-1)/R^*}\\right)",
      citations: ["shumailov2024collapse"]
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
