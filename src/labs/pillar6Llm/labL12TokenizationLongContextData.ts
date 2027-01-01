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
      id: "intro-0-overview",
      kicker: "Big Picture",
      title: "Overview: BPE, Long Context & Collapse",
      body: "Even a perfect Transformer architecture fails if you feed it clunky tokens, stretch it past its training window, or train it on its own recycled outputs. In this lab, you will explore those three upstream pillars of modern LLMs: how **Byte-Pair Encoding (BPE)** compresses text into subwords, how **YaRN**, **Attention Sinks**, and **MLA** unlock ultra-long contexts, and why repeated epochs and synthetic loops hit hard statistical walls.",
      callout: "Explore byte-pair merge compression, bits-per-byte normalization, YaRN and Attention Sinks, MLA latent KV compression, and recursive synthetic data collapse.",
      camera: { scale: 1.03 }
    },
    {
      id: "intro-1",
      kicker: "Data, Context & Tokens",
      title: "Why Tiny Models Trip on Text, Memory & Synthetic Loops",
      body: "Start with tokenization. Picture reading a book one letter at a time through a tiny peephole: every sentence takes forever. **BPE** starts with all `256` raw UTF-8 bytes and greedily merges the most frequent adjacent pair $(a^*, b^*) = \\arg\\max \\operatorname{count}(a, b)$ so $m$ merges build vocabulary size $|V_m| = 256 + m$.\n\nOn the left panel, the blue curve tracks total token count $L$ shrinking across `0` to `24` merges on a technical passage, with an orange dot at your active budget and subword chips below. On the right, bars track **token fertility** (average tokens per word) for blue English, orange Code & Digits, and purple Multilingual text above green **bits-per-byte (BPB)** (`1.45`) and **Raw PPL**. Next, we uncover a metric trap hidden in those two numbers.",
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
      body: "Slide 1 showed how merging frequent byte pairs shortens sequence length $L$, slashing quadratic $O(L^2)$ attention cost at the price of extra embedding rows. Now look at the bottom right as merges climb toward `20`: the green `Raw PPL` number looks worse! It climbs from `2.73` at `0` merges (`137` tokens, `1.00` bytes/token) up to `5.98` at `24` merges (`77` tokens, `1.78` bytes/token).\n\nDid merging make the model dumber? No: that jump is a pure **tokenizer granularity artifact**. Per-token **perplexity** $\\text{PPL}_{\\text{raw}} = \\exp(\\text{NLL}_{\\text{token}})$ measures surprise per single token step. When each subword spans almost two bytes instead of one, every single guess covers twice as much text and carries more surprise per step even at the exact same document probability.\n\nDividing by bytes per token removes that illusion and gives invariant **bits-per-byte**: $\\text{BPB} = \\text{NLL}_{\\text{token}} / (\\ln 2 \\cdot \\text{bytes/token})$. Quick gut check: `BPB` stays rock-steady at `1.45` across every merge count, letting engineers compare models fairly across vocabularies. Next, we see what breaks when context stretches past its training window.",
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
      body: "Slides 1 and 2 packed more text into each token, yet real tasks still push context $L$ far past a model's pretraining window (`4k` dashed line on the left panel versus `32k` active length). Most decoders track word order with **Rotary Position Embeddings (RoPE)** ([Lab L.1](#lab=transformer-attention-rope-gqa-modern-decoder)), spinning each 2D head pair $j$ at frequency $\\theta_j = b^{-2j/d_h}$ (wavelength $\\lambda_j = 2\\pi/\\theta_j$).\n\nWhy does red unscaled **RoPE** crash to `31.5%` past `4k`? Slow frequency pairs ($\\lambda_j > L_{\\text{train}}$) never completed one full circle during training, so long prompts expose them to unseen rotation angles (an out-of-distribution phase artifact). Green **ALiBi** uses linear distance penalties (`53.3%`), amber **NTK** rescales base $b$ (`84.6%`), and blue **YaRN** smoothly stretches only slow bands while keeping fast local bands crisp (`96.0%`).\n\nOn the right, **Attention Sinks** keep `token 0` pinned so causal softmax avoids a normalization spike (`1.22` down to `0.02`). Meanwhile, **Multi-Head Latent Attention (MLA)** packs keys and values into one shared latent $c_t^{KV}$ plus a thin 64-dim rotary key (`7.5x` smaller at `0.125`). Next, we face the upstream data wall.",
      callout: "YaRN repairs long-range rotary phases, Attention Sinks stabilize streaming softmax, and MLA shrinks KV cache traffic dramatically.",
      manimVideo: {
        src: "manim/labL12_rope_yarn_phase_helix.mp4",
        caption: "Slow RoPE frequency bands drift into unseen out-of-distribution phase angles past the 4k training window until YaRN selectively compresses slow rotations back inside the trained arc."
      },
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
      body: "Slide 3 stretched architectures to huge context windows; now we face running out of fresh human text. Repeating a fixed corpus of $D_U$ unique tokens across $E$ epochs obeys **Muennighoff saturation**: $D_{\\text{eff}}(E) = D_U[1 + R^*(1 - e^{-(E-1)/R^*})]$ with decay scale $R^* = 4$. Gut check: at $E = 1$ you get $1\\times D_U$; as $E \\to \\infty$, effective data flattens toward $(1 + R^*) D_U = 5\\times$ (hitting `4.30x` at `8` epochs on the right purple curve).\n\nWhat if you try generating fresh synthetic text with your own model instead? On the left panel, red variance and orange tail coverage expose **model collapse**. Refitting generation $G + 1$ purely on $N$ finite samples from generation $G$ loses rare events to sampling noise, shrinking variance roughly as $\\mathbb{E}[\\hat{\\sigma}_G^2] \\approx ((N-1)/N)^G \\sigma_0^2$.\n\nRare tail facts vanish first (**early collapse**) before broad modes decay into repetitive clichés (**late collapse**), dropping to `31.0%` variance and `50.6%` tail coverage by `G = 8` versus the dashed green real-data anchor. This links directly to [Lab L.2](#lab=chinchilla-scaling-laws-mup-emergence); next, you take the controls.",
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
      body: "We begin inside the **BPE Tokenizer** view at `2` merges, where the technical passage splits into `126` short tokens (`1.09` bytes/token) on the left blue curve, all three domain fertility bars sit tall on the right, and the green readout reports `BPB: 1.45` beside `Raw PPL: 2.98`.\n\nAn engineer sees `Raw PPL: 2.98` at `2` merges and predicts that compressing the passage below `90` tokens will pull `Raw PPL` lower as well while slashing `BPB` dramatically. Test that prediction by finding a merge regime under `90` tokens, and compare how `Raw PPL`, `BPB`, and the three domain fertility bars (English, Code & Digits, Multilingual) actually move.",
      tryPrompt: "Test the engineer's prediction by compressing the passage below `90` tokens and comparing how `Raw PPL`, `BPB`, and domain fertility respond.",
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
      whyExplanation: "You just refuted the engineer's prediction and verified the perplexity normalization law. Compressing the passage below `90` tokens (at `18+` merges, `1.54+` bytes/token) slashes $O(L^2)$ attention cost and drops English fertility sharply while multilingual and code fertility lag behind. Yet `Raw PPL` actually *rises* because each wider subword bundles more bytes of uncertainty into a single step, whereas dividing by $\\ln(2) \\cdot \\text{bytes/token}$ cancels that granularity artifact and holds `BPB` strictly invariant at `1.45`. The honest systems tradeoff is embedding bloat: each merge adds $2 d_{\\text{model}}$ input/output weights and widens the final softmax head.",
      goal: {
        prompt: "Compress the sample passage below `90` tokens to test how `Raw PPL` and invariant `BPB` respond.",
        hint: "If each greedy BPE merge combines a frequent adjacent byte pair into one wider subword, how does changing the merge budget move sequence length $L$ and bytes per token?",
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
          body: "Before adjusting the tokenizer, look closely at the three colored bars on the right panel: blue **English**, orange **Code & Digits**, and purple **Multilingual**. Because greedy BPE assigns merge slots strictly by character-pair frequency in its training corpus, high-resource English prose wins most early merges and compresses near `1.3` tokens per word at full budget.\n\nIndented code, multi-digit numbers, and non-Latin UTF-8 scripts (whose characters often span two to four raw bytes) occupy smaller shares of typical web corpora and therefore suffer much higher **token fertility** (tokens per word). That tokenizer artifact is not cosmetic: a language with `2x` higher fertility burns `2x` as much context window, decodes half as fast, and pays twice the compute cost for the exact same semantic message. Next, you will test how compression changes `Raw PPL` versus `BPB`.",
          callout: "Lower token fertility directly multiplies effective context length, decoding speed, and multilingual cost fairness."
        }
      ],
      formalization: {
        label: "Bits-Per-Byte Normalization",
        formula: "\\text{BPB} = \\frac{\\text{NLL}_{\\text{token}}}{\\ln(2) \\cdot (\\text{bytes} / \\text{token})}",
        citations: ["sennrich2016bpe"]
      },
      microCheck: {
        question: "Model A uses a byte-level tokenizer (`1.0` bytes/token) and Model B uses a BPE tokenizer (`2.0` bytes/token) on the exact same test set, and both achieve identical compression at $\\text{BPB} = 1.50$. How does Model B's raw per-token perplexity compare to Model A's?",
        options: [
          "Model B's raw perplexity is much higher ($2^{3.0} = 8.0$ vs $2^{1.5} \\approx 2.83$), because each token prediction spans twice as many bytes even though byte-level compression is identical.",
          "Model B's raw perplexity is half as large ($\\approx 1.41$) because compressing the sequence halves total token cross-entropy.",
          "Both models report identical raw perplexity (`2.83`) because perplexity is invariant to vocabulary granularity.",
          "Model B's raw perplexity drops to `1.50` because bytes-per-token cancels out inside $\\exp(\\text{NLL}_{\\text{token}})$."
        ],
        correctIndex: 0,
        hint: "What values does $\\text{PPL}_{\\text{raw}} = 2^{\\text{BPB} \\cdot (\\text{bytes/token})}$ give at $\\text{BPB} = 1.50$ for `1.0` versus `2.0` bytes per token?",
        explanation: "Since $\\text{PPL}_{\\text{raw}} = 2^{\\text{BPB} \\cdot (B/T)}$, doubling bytes per token from `1.0` to `2.0` squares the raw perplexity from $2^{1.5} \\approx 2.83$ to $2^{3.0} = 8.0$ even though both models assign the exact same joint probability to every document."
      }
    },
    {
      id: "step-2",
      title: "YaRN Extrapolation, ALiBi & Attention Sinks",
      body: "Step 1 compressed text efficiently into tokens; now enter **Long Context & MLA**, where context runs at `32k` (`8x` past the `4k` dashed training boundary). Right now, red unscaled **RoPE** collapses to `31.5%` extrapolation accuracy on the left, while the right status pill flags a severe streaming softmax spike (`err = 1.22`) after token `0` is evicted from the sliding cache.\n\nA serving engineer claims that switching to linear distance biases (`ALiBi`) or uniform base rescaling (`NTK`) alone solves `32k` streaming without retaining initial prompt tokens. Keeping context in the far extrapolation regime (`32k+`), test the position methods and sink state to find a configuration that clears `95%` extrapolation accuracy AND suppresses the streaming softmax spike near zero.",
      tryPrompt: "At `32k+` extended context, test position methods and cache anchoring to simultaneously exceed `95%` extrapolation accuracy and suppress the streaming softmax spike.",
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
      whyExplanation: "You just refuted the single-fix claim by combining two distinct mechanisms. Fast high-frequency RoPE pairs already complete many $2\\pi$ cycles inside `4k`, so uniformly stretching every band blurs local syntax; **YaRN** applies an NTK-by-parts frequency ramp that interpolates only slow wavelengths ($\\lambda_j > L_{\\text{train}}$) while keeping fast bands intact, lifting `32k` accuracy from `31.5%` to `96.0%` (beating `ALiBi` `53.3%` and `NTK` `84.6%`). Meanwhile, pinning initial **Attention Sink** tokens restores softmax's learned probability dump valve, dropping streaming error from `1.22` to `0.02`. The honest tradeoff: StreamingLLM sinks stabilize infinite generation, yet cannot retrieve exact facts from evicted middle tokens outside the rolling window.",
      goal: {
        prompt: "Keep context at `32k+`, reach over `95%` extrapolation accuracy, and eliminate the streaming softmax collapse spike.",
        hint: "Which rotary scaling method leaves fast local bands untouched while stretching only slow unseen wavelengths, and what must remain pinned in cache so causal softmax can dump excess probability mass?",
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
          body: "Step 1 shortened token counts, yet streaming chatbots and agents still run indefinitely inside a fixed sliding KV window. Why does simply dropping the oldest tokens from the window cause perplexity to explode even when recent tokens contain all relevant facts? Because causal self-attention runs through **softmax**, which forces attention weights across visible keys to sum strictly to `1.0` on every single head and step.\n\nWhen a query token has no strong semantic match anywhere inside the recent window, it still has to spend `100%` of its softmax probability somewhere. During pretraining, transformers universally solve this normalization constraint by dumping excess attention mass onto the very first token (`token 0`), which stays visible to every position. Evicting `token 0` breaks that learned pressure valve and triggers wild spikes (`err = 1.22`); keeping just a handful of initial **Attention Sink** tokens alongside the sliding window drops error to `0.02`. Next, you will pair sinks with long-context RoPE scaling.",
          callout: "Keeping just a few initial Attention Sink tokens gives softmax a stable dump target for infinite-length streaming."
        }
      ],
      formalization: {
        label: "YaRN Frequency-Band Ramp",
        formula: "\\theta'_j = (1 - \\gamma(r_j)) \\frac{\\theta_j}{s} + \\gamma(r_j)\\theta_j, \\quad r_j = \\frac{L_{\\text{train}}}{\\lambda_j}",
        citations: ["su2024rope", "peng2023yarn", "xiao2024streamingllm"]
      },
      microCheck: {
        question: "During streaming generation with a `4k` sliding KV cache, evicting `token 0` once the prompt passes `4,096` tokens causes immediate gibberish even though all facts needed for the next word sit in the last `500` tokens. What failed?",
        options: [
          "Dropping `token 0` shifts all relative RoPE distances between tokens `4,095` and `4,096` to zero.",
          "Causal softmax weights must sum to `1.0` even when no recent key matches, so evicting `token 0` removed the learned Attention Sink and forced erratic attention spikes onto unrelated local tokens.",
          "Evicting `token 0` breaks the upper-triangular causal attention mask so queries attend to future tokens.",
          "Sliding windows halve the rotary base frequency $b$ whenever the cache wraps around."
        ],
        correctIndex: 1,
        hint: "When $\\sum_j \\alpha_{ij} = 1$ must hold for every attention head even with no relevant recent match, what role was `token 0` playing in the denominator?",
        explanation: "Because softmax probabilities always sum to `1`, pretrained causal transformers learn to dump unneeded attention weight onto always-visible initial tokens (`token 0..3`). Evicting those sink tokens breaks that normalization valve and causes attention weights to spike erratically across recent tokens."
      }
    },
    {
      id: "step-3",
      title: "Multi-Head Latent Attention (MLA) KV Compression",
      body: "Step 2 kept attention accurate at `32k` tokens, yet caching keys and values across 32 layers creates a steep GPU HBM wall. On the right panel in **Long Context & MLA**, amber **MHA** (32 KV heads) costs `512 KiB/tok`, blue **GQA** (8 shared KV heads) costs `128 KiB/tok` (`4x` compression), and purple **MLA** (Multi-Head Latent Attention) starts wide at rank ratio `0.600` (`~260 KiB/tok`, only `2.0x` compression).\n\nA systems architect notes that `MLA` still caches an uncompressible 64-dim decoupled rotary key per token and claims `MLA` cannot beat 8-head `GQA` (`4x`) by a wide margin. Falsify that claim by finding an `MLA` latent configuration whose KV compression exceeds `6x` relative to standard `MHA` (below `85 KiB/tok`).",
      tryPrompt: "Falsify the architect's claim by finding an `MLA` latent configuration that exceeds `6x` KV cache compression relative to standard `MHA`.",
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
      whyExplanation: "You just refuted the GQA-ceiling claim and broke the memory-bandwidth bottleneck of long-context decoding. Autoregressive decoding reads every cached key and value vector from HBM per generated token, so KV bytes per token directly bound throughput and batch concurrency. Compressing $h_t$ into one shared latent $c_t^{KV} = W^{DKV} h_t$ at rank ratio `0.15` or below shrinks cached storage to `80.8 KiB/tok` (`6.3x` vs MHA, and `68.0 KiB/tok` / `7.5x` at `0.125`), cleanly beating 8-head `GQA` (`128 KiB/tok`) while absorbing $W^{UK}$ into query projections. The honest tradeoff: squeezing $d_c$ too far eventually bottlenecks head capacity, and weight absorption increases prefill compute slightly to save decode HBM traffic.",
      goal: {
        prompt: "Achieve over `6x` KV cache compression relative to standard `MHA` (below `85 KiB/tok`) in the `MLA` configuration.",
        hint: "In $\\text{Compression}_{\\text{MLA}} = 2 H d_h / (d_{\\text{latent}} + d_{\\text{rope}})$, how does changing the latent rank ratio move cached bytes per token relative to the fixed 64-dim rotary key?",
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
          body: "Step 2 relied on RoPE to track relative positions across `32k` tokens, yet combining RoPE with low-rank KV compression hits a linear-algebra obstacle. Without position rotations, attention computes $q_t^\\top k_s = (W^Q h_t)^\\top (W^{UK} c_s^{KV})$, so you can multiply $(W^Q)^\\top W^{UK}$ offline once and run attention directly against the tiny cached latent $c_s^{KV}$ without reconstructing full key matrices in HBM.\n\nWhy does standard RoPE break that trick? Because RoPE inserts a position-dependent rotation matrix $R_{t-s}$ right between $W^Q$ and $W^{UK}$, blocking matrix absorption and forcing you to rebuild full keys at every step. **Multi-Head Latent Attention (MLA)** solves this cleanly with **decoupled RoPE**: it keeps the compressed content latent $c_s^{KV}$ unrotated and absorbable, and caches a separate thin 64-dim rotary key beside it solely for relative position. Next, you will test how far MLA compresses KV traffic relative to MHA and GQA.",
          callout: "Separating an absorbable content latent from a thin decoupled rotary key unlocks 7x+ KV cache compression."
        }
      ],
      formalization: {
        label: "MLA Low-Rank KV Latent",
        formula: "c_t^{KV} = W^{DKV} h_t, \\quad [k_t^C; v_t^C] = [W^{UK}; W^{UV}] c_t^{KV}",
        citations: ["deepseekr1_2025"]
      },
      microCheck: {
        question: "Why does Multi-Head Latent Attention (MLA) cache a separate thin 64-dim decoupled rotary key beside the compressed latent vector $c_s^{KV}$, instead of applying RoPE directly to the up-projected key $W^{UK} c_s^{KV}$?",
        options: [
          "Inserting position-dependent RoPE rotation $R_{t-s}$ between $W^Q$ and $W^{UK}$ breaks matrix associativity and blocks offline absorption of $W^{UK}$ into $W^Q$, forcing full per-head keys to be rebuilt in HBM.",
          "Applying RoPE to a low-rank vector $c_s^{KV}$ violates causal masking by leaking future token positions.",
          "RoPE rotations can only be stored in FP32, whereas $c_s^{KV}$ requires 4-bit NF4 storage.",
          "Decoupled RoPE doubles the number of KV heads cached per layer to match standard MHA."
        ],
        correctIndex: 0,
        hint: "Can you pre-multiply $(W^Q)^\\top R_{t-s} W^{UK}$ offline into one static matrix when $R_{t-s}$ depends on the dynamic offset $t - s$?",
        explanation: "Because $R_{t-s}$ varies with every token distance $t - s$, placing it between $W^Q$ and $W^{UK}$ prevents folding $W^{UK}$ into $W^Q$ offline. Splitting off a tiny 64-dim decoupled rotary key leaves the content inner product $h_t^\\top ((W^{Q,C})^\\top W^{UK}) c_s^{KV}$ completely absorbable."
      }
    },
    {
      id: "step-4",
      title: "Recursive Model Collapse & Epoch Saturation",
      body: "Steps 1 through 3 engineered tokenization and long-context memory; now enter **Data Collapse** to test the two statistical ceilings facing finite training corpora. On the left, red variance and orange tail coverage track recursive synthetic training against the dashed green real-data anchor. On the right, purple traces Muennighoff effective data gain across corpus epochs against the dashed 1:1 fresh-data line. Both start in the healthy low-repetition regime (`G = 1`, `2` epochs).\n\nA training lead facing a human-text shortage claims two workarounds: repeating a fixed corpus scales effective data nearly linearly past many epochs, and recursively training on synthetic outputs holds distribution variance near the green anchor. Falsify both claims simultaneously by reaching a regime where synthetic variance falls below `35%` AND corpus repetition sits deep in the Muennighoff plateau (`6+` epochs).",
      tryPrompt: "Falsify both data-scaling claims simultaneously by locating a regime with severe variance collapse (below `35%`) and deep multi-epoch saturation.",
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
      whyExplanation: "You just falsified both naive data-wall workarounds. On the left, refitting each generation purely on $N$ finite samples from its predecessor loses rare tail outcomes to sampling noise and contracts expected variance by $(N-1)/N$ per cycle (falling to `32.7%` variance and `52.6%` tail coverage by `G = 7`), whereas anchoring each round with real data holds variance near the dashed green line. On the right, repeating identical tokens past $R^* = 4$ epochs yields sharply diminishing novel signal (`3.85x` effective data at `6` epochs, saturating toward `5x`). The crucial nuance: **accumulating** synthetic data alongside fixed real data or filtering synthetic traces with an external ground-truth verifier (unit tests, math proof checkers) avoids pure replacement collapse.",
      goal: {
        prompt: "Demonstrate both statistical ceilings simultaneously: severe synthetic variance collapse (below `35%`) and deep multi-epoch diminishing returns.",
        hint: "How does expected variance decay as $((N-1)/N)^G \\sigma_0^2$ across synthetic generations $G$, and where does the purple Muennighoff curve flatten past the $R^* = 4$ epoch scale?",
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
          body: "Step 3 solved hardware memory for long prompts, yet a model is only as rich as the distribution it trains on. When web scrapes fill up with AI-generated text, recursive self-consumption unfolds in two distinct phases. **Early model collapse** is deceptively quiet: common phrases and the central **modal mean** still look fluent, while low-probability **tails** (rare historical facts, niche coding idioms, and minority styles) silently disappear from finite resamples.\n\n**Late collapse** compounds that sampling loss and decoding truncation across generations until even broad modes shrink into narrow, repetitive clichés (`8.0%` variance by `G = 10`). Mixing even a modest fraction of fresh, verified real-world data (or grounded execution feedback) back into every training cycle breaks the contraction loop and preserves tail coverage. Next, you will test both collapse and multi-epoch saturation live.",
          callout: "Early collapse quietly erases rare tails while fluency still looks fine; fresh real data breaks the contraction loop."
        }
      ],
      formalization: {
        label: "Finite-Sample Variance Decay",
        formula: "\\mathbb{E}[\\hat{\\sigma}_G^2] \\approx \\left(\\frac{N - 1}{N}\\right)^G \\sigma_0^2",
        citations: ["shumailov2024collapse"]
      },
      microCheck: {
        question: "A lab trains Generation 2 exclusively on finite synthetic draws from Generation 1 and evaluates standard fluent English benchmarks, seeing almost no drop in central fluency. Why can that test hide active **early model collapse**?",
        options: [
          "Because early collapse actually increases variance on rare tails while keeping common phrases fixed.",
          "Because finite resampling shifts the modal mean first before touching rare tail probabilities.",
          "Because finite synthetic draws drop low-probability tail events, niche facts, and minority styles first while high-frequency central phrases remain well sampled until late collapse.",
          "Because Generation 2 automatically doubles its effective dataset size through Muennighoff epoch scaling."
        ],
        correctIndex: 2,
        hint: "In a finite sample of $N$ draws from a distribution, which probability strata have the highest chance of being missed completely on the very first resample?",
        explanation: "Low-probability tail events are the first to go unsampled in finite synthetic draws (**early collapse**). Once dropped, subsequent generations assign them zero probability permanently, even though high-frequency central phrasing still looks fluent until late collapse sets in."
      }
    }
  ],

  masteryQuiz: [
    {
      id: "quiz-1",
      title: "Tokenizer Comparison Metric",
      question: "A `128k`-vocab BPE model (`1.8` bytes/token) reports raw per-token perplexity `6.1`, while a `16k`-vocab model (`1.2` bytes/token) reports `3.9` on the same test corpus. A colleague declares the `16k` model superior. What is the flaw in their verdict?",
      options: [
        "Coarser subwords pack more bytes into each token prediction, inflating per-token perplexity exponentially with bytes-per-token even at equal or better compression; only bits-per-byte is comparable across vocabularies.",
        "Raw perplexity ignores sequence length $L$ unless the model uses Attention Sinks during evaluation.",
        "The `128k` model has higher embedding parameters, which automatically biases cross-entropy upward by $\\ln(128{,}000)$.",
        "Per-token perplexity is only defined for byte-level tokenizers with exactly `256` symbols."
      ],
      correctIndex: 0,
      hint: "Compute $\\text{BPB} = \\ln(\\text{PPL}_{\\text{raw}}) / (\\ln 2 \\cdot \\text{bytes/token})$ for both models (`1.45` vs `1.64` BPB): which model actually compresses bytes better?",
      explanation: "Converting to bits-per-byte gives $\\log_2(6.1)/1.8 \\approx 1.45$ BPB for the `128k` model versus $\\log_2(3.9)/1.2 \\approx 1.64$ BPB for the `16k` model! The `128k` model actually compresses text significantly better; its higher raw PPL was purely a coarser-token granularity artifact."
    },
    {
      id: "quiz-2",
      title: "YaRN vs Uniform Position Interpolation",
      question: "When extending a `4k`-trained RoPE model by $s = 8\\times$ to `32k` context, why does YaRN outperform uniformly dividing every rotary frequency $\\theta_j$ by `8` (linear Position Interpolation)?",
      options: [
        "Uniform interpolation leaves slow wavelengths unchanged while slowing down only high-frequency pairs.",
        "Uniform interpolation slows down fast high-frequency bands too, blurring crisp local word order and punctuation spacing; YaRN leaves fast bands ($\\lambda_j \\ll L_{\\text{train}}$) intact and stretches only slow bands.",
        "YaRN replaces rotary angles with additive linear distance penalties ($-m|i - j|$) beyond position `4k`.",
        "Uniform interpolation doubles KV cache memory per token, whereas YaRN compresses KV vectors via low-rank latents."
      ],
      correctIndex: 1,
      hint: "Which rotary pairs already completed many full $2\\pi$ rotations inside the `4k` training window, and what happens to fine local token resolution if you slow those fast clock hands down by `8x`?",
      explanation: "High-frequency RoPE pairs already completed many full $2\\pi$ cycles inside `4k`, so they extrapolate naturally without distortion; uniformly dividing them by `8` crowds adjacent local tokens together. YaRN's NTK-by-parts ramp stretches only slow bands ($r_j = L_{\\text{train}}/\\lambda_j$) that hit unseen angles past `4k`."
    },
    {
      id: "quiz-3",
      title: "StreamingLLM Attention Sinks vs Recall",
      question: "In a `4k` sliding-window streaming decoder with `4` pinned Attention Sink tokens (`token 0..3`), generation stays fluent past `100k` tokens without perplexity spikes. What critical limitation does this setup still have?",
      options: [
        "Pinning `4` sink tokens causes KV cache memory to grow quadratically with total generated length.",
        "The sink tokens force every attention head to output uniform weights $1/4096$ across the window.",
        "While sinks preserve causal softmax stability for infinite fluency, the model still cannot recall exact facts from evicted middle tokens that fell outside the `4k` rolling window.",
        "Attention sinks disable YaRN rotary scaling on all tokens beyond index `4,096`."
      ],
      correctIndex: 2,
      hint: "If the KV cache holds only tokens `{0..3}` plus the most recent `4,092` tokens, where are the key-value entries for token `5,000` when generating token `50,000`?",
      explanation: "StreamingLLM keeps KV memory strictly $O(W)$ by holding `4` initial sink tokens plus the recent window $W$. That prevents softmax collapse and sustains fluent generation indefinitely, yet evicted middle tokens are gone from the cache and cannot be retrieved verbatim."
    },
    {
      id: "quiz-4",
      title: "MLA Compression Calculation",
      question: "Compare standard 32-head MHA ($H = 32$, $d_h = 128$, caching both $K$ and $V$ = `8,192` scalars/layer/token) against MLA with a shared latent $d_{\\text{latent}} = 512$ and decoupled rotary key $d_{\\text{rope}} = 64$. Roughly what KV cache compression ratio does MLA achieve?",
      options: [
        "About `2.0x`, because caching both $K$ and $V$ requires storing two copies of $d_{\\text{latent}}$.",
        "About `4.0x`, identical to 8-head Grouped-Query Attention (GQA).",
        "About `16.0x`, because $d_{\\text{rope}}$ is absorbed into the query weights and takes zero KV storage.",
        "About `14.2x` (`8,192 / (512 + 64)`), because one shared compressed latent generates both content keys and values while only `64` rotary scalars are cached beside it."
      ],
      correctIndex: 3,
      hint: "What ratio do you get when dividing total cached MHA scalars per layer ($2 H d_h = 2 \\times 32 \\times 128$) by total cached MLA scalars ($d_{\\text{latent}} + d_{\\text{rope}}$)?",
      explanation: "Standard MHA caches $2 \\times 32 \\times 128 = 8{,}192$ scalars per layer per token. MLA caches one shared latent $c_t^{KV}$ (`512` scalars) plus one thin decoupled rotary key (`64` scalars, `576` total), yielding $8{,}192 / 576 \\approx 14.2\\times$ KV cache compression."
    },
    {
      id: "quiz-5",
      title: "Synthetic Replacement vs Grounded Accumulation",
      question: "Why does recursively replacing human data with unverified model outputs drive model collapse, whereas reinforcement learning or self-training with unit-test verified code or accumulated real data avoids collapsing distribution support?",
      options: [
        "Because repeating the original human corpus for `12+` epochs creates unlimited fresh statistical variance without needing new data.",
        "Because pure replacement compounds finite-sample tail loss as $((N-1)/N)^G$, whereas retaining real data anchors support and external verifiers (compilers, proof checkers) inject grounded outside information.",
        "Because synthetic code never triggers finite-sample variance decay even without real data or verifiers.",
        "Because switching from replacement to accumulation removes the need for gradient descent during training."
      ],
      correctIndex: 1,
      hint: "How does a closed self-referential resampling loop differ from a pipeline anchored by real observations or an external ground-truth verifier?",
      explanation: "Replacing real data with unverified synthetic outputs creates a closed statistical feedback loop whose variance decays toward zero as $((N-1)/N)^G$. Accumulating synthetic data alongside real data bounds error, and filtering outputs via external verifiers injects fresh environmental signal rather than recycling internal bias."
    }
  ],

  diveDeeper: [
    {
      id: "dd-intro-1",
      slideIds: ["intro-0-overview", "intro-1"],
      title: "Byte-Pair Encoding Algorithm, Pre-Tokenization, and Non-Optimality",
      category: "architecture",
      markdown: "Sennrich et al. [@sennrich2016bpe] adapted Gage's Byte-Pair Encoding to open-vocabulary neural language models. Byte-level BPE initializes with all `256` UTF-8 bytes so `<UNK>` tokens never occur, then greedily merges the most frequent adjacent pair into $|V_m| = 256 + m$ entries. Two practical subtleties matter in production: greedy merges are not globally minimum-length optimal (unlike Unigram LM), and regex pre-tokenization boundaries strongly affect arithmetic and coding (splitting numbers into fixed 1-to-3 digit chunks prevents arbitrary multi-digit merges that break place-value alignment).",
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
      markdown: "YaRN [@peng2023yarn] improves over both linear Position Interpolation and pure NTK base scaling (or ABF raising RoPE base $b$ from `10k` to `500k`) by partitioning RoPE dimensions using training-cycle count $r_j = L_{\\text{train}} / \\lambda_j$. Dimensions with $r_j > \\beta$ (high frequency) keep $\\theta_j$ untouched to protect local syntax; dimensions with $r_j < \\alpha$ (low frequency) scale by $1/s$; intermediate bands blend smoothly via piecewise-linear ramp $\\gamma(r_j)$. YaRN also scales attention logits by $1/t$ where $\\sqrt{1/t} = 0.1 \\ln(s) + 1$ to compensate for entropy growth across longer contexts.",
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
      markdown: "Shumailov et al. [@shumailov2024collapse] decompose recursive model collapse into three compounding errors: **statistical approximation error** (finite sample size $N$ misses low-probability events), **functional expressivity error** (the model class cannot represent the true distribution exactly), and **functional approximation error** (imperfect SGD convergence and decoding truncation such as top-$p$/temperature). Even an unbiased Gaussian MLE estimator obeys a Wishart/chi-squared recursive contraction: the sample mean drifts as a martingale while expected variance shrinks geometrically to zero unless real data is mixed in.",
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
