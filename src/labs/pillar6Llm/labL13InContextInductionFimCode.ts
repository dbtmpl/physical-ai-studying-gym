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
  computeInContextInductionAndFim,
  type InContextInductionFimParams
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

export type LabL13View = "induction" | "icl" | "fim";

export interface LabL13Sim {
  view: LabL13View;
  headSharpness: number;
  iclShotsK: number;
  fimEnabled: boolean;
  execRetries: number;
  lastParamsKey: string;
}

const DEFAULT_PARAMS: LabParams = {
  view: "induction",
  headSharpness: 5.0,
  iclShotsK: 8,
  fimEnabled: true,
  execRetries: 3
};

function toSimParams(params: LabParams): LabL13Sim {
  const viewRaw = String(params.view ?? "induction");
  const view: LabL13View =
    viewRaw === "icl" || viewRaw === "fim" ? viewRaw : "induction";
  const headSharpness = Number(
    clamp(Math.round(Number(params.headSharpness ?? 5.0) / 0.2) * 0.2, 0.2, 15.0).toFixed(1)
  );
  const iclShotsK = clamp(Math.round(Number(params.iclShotsK ?? 8)), 1, 16);
  const fimEnabled = Boolean(params.fimEnabled ?? true);
  const execRetries = clamp(Math.round(Number(params.execRetries ?? 3)), 1, 8);

  const lastParamsKey = `${view}|${headSharpness.toFixed(1)}|${iclShotsK}|${fimEnabled}|${execRetries}`;
  return {
    view,
    headSharpness,
    iclShotsK,
    fimEnabled,
    execRetries,
    lastParamsKey
  };
}

function buildParamsKey(sim: LabL13Sim): string {
  return `${sim.view}|${sim.headSharpness.toFixed(1)}|${sim.iclShotsK}|${sim.fimEnabled}|${sim.execRetries}`;
}

function syncSimWithParams(sim: LabL13Sim, params: LabParams): void {
  const next = toSimParams(params);
  if (sim.lastParamsKey !== next.lastParamsKey) {
    Object.assign(sim, next);
  }
}

const LAB_CONTROLS: ControlDef[] = [
  {
    kind: "segment",
    key: "view",
    label: "View Mode",
    options: [
      { value: "induction", label: "Induction Circuit" },
      { value: "icl", label: "ICL Regression" },
      { value: "fim", label: "FIM Code" }
    ]
  },
  {
    kind: "slider",
    key: "headSharpness",
    label: "Head Sharpness",
    min: 0.2,
    max: 15.0,
    step: 0.2,
    visibleWhen: (p: LabParams) => String(p.view ?? "induction") === "induction"
  },
  {
    kind: "slider",
    key: "iclShotsK",
    label: "Few-Shot Demos k",
    min: 1,
    max: 16,
    step: 1,
    visibleWhen: (p: LabParams) => String(p.view ?? "induction") === "icl"
  },
  {
    kind: "toggle",
    key: "fimEnabled",
    label: "PSM FIM Ordering",
    onLabel: "PSM FIM",
    offLabel: "L2R Only",
    visibleWhen: (p: LabParams) => String(p.view ?? "induction") === "fim"
  },
  {
    kind: "slider",
    key: "execRetries",
    label: "Execution Retries",
    min: 1,
    max: 8,
    step: 1,
    visibleWhen: (p: LabParams) => String(p.view ?? "induction") === "fim"
  }
];

const LabL13Inspector: React.FC<LabInspectorProps<LabL13Sim>> = ({ params, setParam }) => {
  const p = toSimParams(params);
  return React.createElement(
    "div",
    { style: { display: "flex", flexDirection: "column", gap: "10px", fontSize: "12px" } },
    React.createElement(
      "div",
      { style: { display: "flex", gap: "6px" } },
      [
        { key: "induction", label: "Induction" },
        { key: "icl", label: "ICL" },
        { key: "fim", label: "FIM Code" }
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
    p.view === "induction"
      ? React.createElement(
          "div",
          null,
          React.createElement("label", { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } }, `Head Sharpness: ${p.headSharpness.toFixed(1)}`),
          React.createElement("input", {
            type: "range",
            min: 0.2,
            max: 15.0,
            step: 0.2,
            value: p.headSharpness,
            onChange: (e: React.ChangeEvent<HTMLInputElement>) => setParam("headSharpness", parseFloat(e.target.value)),
            style: { width: "100%" }
          })
        )
      : null,
    p.view === "icl"
      ? React.createElement(
          "div",
          null,
          React.createElement("label", { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } }, `Few-Shot Demos k: ${p.iclShotsK}`),
          React.createElement("input", {
            type: "range",
            min: 1,
            max: 16,
            step: 1,
            value: p.iclShotsK,
            onChange: (e: React.ChangeEvent<HTMLInputElement>) => setParam("iclShotsK", parseInt(e.target.value, 10)),
            style: { width: "100%" }
          })
        )
      : null,
    p.view === "fim"
      ? React.createElement(
          "div",
          { style: { display: "flex", flexDirection: "column", gap: "8px" } },
          React.createElement(
            "button",
            {
              onClick: () => setParam("fimEnabled", !p.fimEnabled),
              style: {
                padding: "6px 10px",
                borderRadius: "6px",
                fontSize: "11px",
                fontWeight: 600,
                cursor: "pointer",
                background: p.fimEnabled ? PALETTE.green : PALETTE.soft,
                color: p.fimEnabled ? "#ffffff" : PALETTE.ink,
                border: `1px solid ${PALETTE.line}`
              }
            },
            p.fimEnabled ? "PSM FIM Ordering: On" : "L2R Only (No Suffix)"
          ),
          React.createElement(
            "div",
            null,
            React.createElement("label", { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } }, `Execution Retries: ${p.execRetries}`),
            React.createElement("input", {
              type: "range",
              min: 1,
              max: 8,
              step: 1,
              value: p.execRetries,
              onChange: (e: React.ChangeEvent<HTMLInputElement>) => setParam("execRetries", parseInt(e.target.value, 10)),
              style: { width: "100%" }
            })
          )
        )
      : null
  );
};

export const labL13InContextInductionFimCode: LabDefinition<LabL13Sim> = {
  slug: "in-context-learning-induction-heads-fim-code",
  code: "L.13",
  pillarId: "pillar6_llm",
  title: "In-Context Learning, Two-Layer Induction Heads & Fill-in-the-Middle Code",
  shortTitle: "ICL, Induction & FIM Code",
  subtitle:
    "Inspect two-layer Previous-Token to Induction Head attention circuits, the pretraining phase transition, k-shot implicit gradient descent in-context learning, and Fill-in-the-Middle code infilling.",
  tags: ["LLMs & FMs", "ML Theory", "Foundational"],
  previewKind: "icl-induction",
  controlsSummary:
    "Switch between Induction Circuit, ICL Regression, and FIM Code views; tune head sharpness, demonstration count k, PSM FIM ordering, and execution retries.",
  landmarkPapers: ["olsson2022induction", "bavarian2022fim", "kaplan2020scaling"],

  defaultParams: DEFAULT_PARAMS,

  initSim: (params: LabParams): LabL13Sim => toSimParams(params),
  resetSim: (sim: LabL13Sim, params: LabParams) => {
    Object.assign(sim, toSimParams(params));
  },

  presets: [
    {
      id: "pre-transition-diffuse",
      label: "Pre-Transition Diffuse Heads",
      description:
        "Low circuit sharpness before the induction phase transition leaves Layer-1 and Layer-2 attention diffuse and in-context copy probability flat.",
      params: {
        view: "induction",
        headSharpness: 1.0,
        iclShotsK: 8,
        fimEnabled: true,
        execRetries: 3
      }
    },
    {
      id: "sharp-induction-circuit",
      label: "Locked Two-Layer Induction",
      description:
        "High head sharpness forms a crisp Previous-Token to Induction Head circuit that predicts [B] from [A][B]...[A] with >95% probability.",
      params: {
        view: "induction",
        headSharpness: 11.0,
        iclShotsK: 8,
        fimEnabled: true,
        execRetries: 3
      }
    },
    {
      id: "few-shot-icl-k14",
      label: "14-Shot Implicit GD",
      description:
        "Fourteen in-context linear regression demonstrations drive implicit gradient descent test MSE closely down toward the Ridge optimum.",
      params: {
        view: "icl",
        headSharpness: 5.0,
        iclShotsK: 14,
        fimEnabled: true,
        execRetries: 3
      }
    },
    {
      id: "fim-psm-exec-retry",
      label: "PSM FIM + 5x Exec Retry",
      description:
        "Prefix-Suffix-Middle token rearrangement exposes the closing bracket and return suffix while 5 execution retries lift pass probability above 99%.",
      params: {
        view: "fim",
        headSharpness: 5.0,
        iclShotsK: 8,
        fimEnabled: true,
        execRetries: 5
      }
    }
  ],

  controls: LAB_CONTROLS,

  introPages: [
    {
      id: "intro-1",
      kicker: "In-Context Learning Puzzle",
      title: "Zero Weight Updates, Yet New Tasks Emerge Inside the Prompt",
      body: "How does a frozen language model infer a brand-new mapping from five prompt examples without a single gradient step, and why is a left-to-right coder blind to the closing line right below the cursor? Look at the canvas now: the left panel shows two 5x5 causal attention matrices for sequence [A, B, C, D, A], where Layer 1 shifts keys one step forward so Layer 2 locks onto B; the right panel tracks the sharp phase transition curve as circuit sharpness rises.",
      callout: "Two-layer key-value composition turns frozen attention weights into an in-context algorithm.",
      presetPatch: {
        view: "induction",
        headSharpness: 5.0,
        iclShotsK: 8,
        fimEnabled: true,
        execRetries: 3
      }
    },
    {
      id: "intro-2",
      kicker: "Two-Layer Circuit Necessity",
      title: "Why One Attention Layer Cannot Copy Patterns",
      body: "A single causal attention layer can only compare the current query $q_i$ at token A against earlier keys at positions containing A, never shifting one step forward to inspect B. Composing a Layer-1 Previous-Token Head with a Layer-2 Induction Head writes the embedding of A into B's residual key so the final A retrieves B directly.",
      callout: "Pattern completion [A][B]...[A] -> [B] strictly requires at least two composed attention layers.",
      presetPatch: {
        view: "induction",
        headSharpness: 1.0,
        iclShotsK: 8,
        fimEnabled: true,
        execRetries: 3
      }
    },
    {
      id: "intro-3",
      kicker: "Implicit Optimization",
      title: "Attention Layers as Few-Shot Ridge & Gradient Descent",
      body: "When given $k$ input-output demonstrations $(x_i, y_i)$ in the prompt, transformer attention layers implement implicit gradient descent updates over the context examples in a single forward pass. As $k$ grows, test MSE falls smoothly toward the closed-form Ridge estimator, though noisy labels or disrupted demonstration structure slow convergence.",
      callout: "Increasing clean prompt demonstrations $k$ drives in-context error down toward Ridge optimality.",
      presetPatch: {
        view: "icl",
        headSharpness: 5.0,
        iclShotsK: 10,
        fimEnabled: true,
        execRetries: 3
      }
    },
    {
      id: "intro-4",
      kicker: "Code Infilling & Retries",
      title: "Seeing Below the Cursor Without Breaking Causal Masking",
      body: "Standard left-to-right pretraining masks out future code lines, blinding autocomplete to return statements or closing brackets below the cursor. Moving the suffix ahead of the middle in a Prefix-Suffix-Middle stream exposes both context sides under exact causal masking. Connects with [Lab L.1](#lab=transformer-attention-rope-gqa-modern-decoder) and [Lab L.11](#lab=superposition-sparse-autoencoders-mechanistic-interp).",
      callout: "PSM token rearrangement unlocks bidirectional code context with zero architectural change.",
      presetPatch: {
        view: "fim",
        headSharpness: 5.0,
        iclShotsK: 8,
        fimEnabled: true,
        execRetries: 3
      }
    }
  ],

  steps: [
    {
      id: "step-1",
      title: "Two-Layer Induction Head Composition",
      body: "Observe the 5x5 attention matrices on the sequence [A, B, C, D, A]. At low sharpness, attention spreads diffusely across past tokens and fails to isolate B. Raising circuit sharpness locks Layer 1 onto $i-1$ (Previous-Token Head) so Layer 2's final A query matches B's copied key instead of stalling at the 1-layer self-match ceiling.",
      tryPrompt: "Increase head sharpness to 6.0 or higher so the 2-layer circuit locks onto token B.",
      presetPatch: {
        view: "induction",
        headSharpness: 1.0,
        iclShotsK: 8,
        fimEnabled: true,
        execRetries: 3
      },
      visibleControls: ["view", "headSharpness"],
      visibleLayers: ["circuit"],
      focusHandles: ["sharpness-handle"],
      takeaway: "Layer-1 key shifting plus Layer-2 query matching solves [A][B]...[A] -> [B] where any 1-layer model fails.",
      whyExplanation:
        "In a 1-layer head, key vectors at position j encode token j itself, so querying with A attends only to A. Layer 1 moves A's representation into B's position, letting Layer 2 attend directly to B and output B as the next token.",
      goal: {
        prompt: "Raise head sharpness to 6.0 or higher in the Induction Circuit view.",
        check: (sim: LabL13Sim) => sim.view === "induction" && sim.headSharpness >= 6.0,
        progressText: (sim: LabL13Sim) => `Sharpness: ${sim.headSharpness.toFixed(1)} (target >= 6.0)`
      },
      bridgePages: [
        {
          id: "bridge-1",
          title: "K-Composition Across Residual Streams",
          body: "Mechanistic interpretability calls this key-composition (K-composition): Layer 1 writes the identity of token $t-1$ into an orthogonal subspace at position $t$, and Layer 2 reads that subspace via its key matrix so every repetition of a prefix triggers instant continuation.",
          callout: "K-composition creates a general associative memory over arbitrary new tokens."
        }
      ],
      formalization: {
        label: "Two-Layer K-Composition",
        formula: "k_j^{(2)} = W_K^{(2)} \\left( x_j + \\text{Attn}^{(1)}(x_j, x_{j-1}) \\right)",
        citations: ["olsson2022induction"]
      },
      microCheck: {
        question: "Why cannot a single-layer causal transformer reliably solve [A][B]...[A] -> [B] for unseen random tokens?",
        options: [
          "Single-layer attention lacks a value projection matrix in decoder blocks",
          "Query A can only match keys containing A, whereas the output value needed sits one position later at B",
          "Causal masking blocks token 4 from attending back to position 0",
          "RoPE positional embeddings force all odd positions to attend to token 0"
        ],
        correctIndex: 1,
        hint: "Which position holds B, and what key does it carry after only one layer?",
        explanation: "After zero prior attention layers, position B holds only B's embedding, so query A cannot locate B without a preceding layer that copies A's key onto B."
      }
    },
    {
      id: "step-2",
      title: "Pretraining Phase Transition Knee",
      body: "Look at the right panel showing how the induction score and in-context loss evolve across circuit sharpness during pretraining. Early in training, the score stays flat and in-context learning is absent; once Layer 1 and Layer 2 align past a critical sharpness threshold, induction probability surges past 90% and loss drops sharply.",
      tryPrompt: "Push head sharpness to 9.0 or higher to cross the phase-transition knee above 90% induction score.",
      presetPatch: {
        view: "induction",
        headSharpness: 2.2,
        iclShotsK: 8,
        fimEnabled: true,
        execRetries: 3
      },
      visibleControls: ["view", "headSharpness"],
      visibleLayers: ["transition"],
      focusHandles: ["sharpness-handle"],
      takeaway: "In-context learning emerges abruptly at a pretraining phase transition when induction heads lock into place.",
      whyExplanation:
        "Because Layer-1 and Layer-2 heads form a coupled bilinear circuit, both heads must sharpen together before softmax concentrates mass onto the shifted target. Once crossed, general few-shot copying activates across the entire context.",
      goal: {
        prompt: "Push head sharpness to 9.0 or above to exceed 90% induction copy score.",
        check: (sim: LabL13Sim) => sim.view === "induction" && sim.headSharpness >= 9.0,
        progressText: (sim: LabL13Sim) => `Sharpness: ${sim.headSharpness.toFixed(1)} (target >= 9.0)`
      },
      bridgePages: [
        {
          id: "bridge-2",
          title: "Coupled Circuit Emergence in Pretraining",
          body: "Olsson et al. (2022) observed a sudden dip in the in-context learning score curve (loss on late tokens minus early tokens) coinciding with the exact training step where Previous-Token and Induction Heads co-crystallize across transformer layers.",
          callout: "Sharp capability jumps often reflect coupled two-layer circuit alignment."
        }
      ],
      formalization: {
        label: "Induction Copy Probability",
        formula: "P(B \\mid A, B, \\dots, A) = \\sum_{j : t_j = B} \\text{softmax}\\left(\\beta \\, q_T^\\top k_j^{(2)}\\right)",
        citations: ["olsson2022induction"]
      },
      microCheck: {
        question: "What macroscopic training phenomenon coincides with the sharp formation of induction heads during pretraining?",
        options: [
          "A sudden increase in BPE vocabulary size without changing tokenizer files",
          "Complete saturation of all multi-layer perceptron activations to zero",
          "A sharp phase-transition drop in in-context learning loss across late sequence tokens",
          "Collapse of KV cache memory consumption to constant O(1) size"
        ],
        correctIndex: 2,
        hint: "Compare token loss near the end of a document against token loss near the start.",
        explanation: "When induction heads lock in, models abruptly start predicting repeated patterns and document structure late in the context window, dropping ICL loss."
      }
    },
    {
      id: "step-3",
      title: "Few-Shot ICL Loss vs Demonstrations, Noise & Order",
      body: "Switch to the ICL Regression view to trace test MSE across $k = 1..16$ prompt demonstrations $(x_i, y_i)$. Notice how clean ordered examples let implicit gradient descent track the exact Ridge curve down as $k$ increases, whereas label noise raises the error floor and broken prompt ordering slows implicit convergence.",
      tryPrompt: "Switch to ICL Regression and raise few-shot demonstrations k to 10 or more.",
      presetPatch: {
        view: "icl",
        headSharpness: 5.0,
        iclShotsK: 2,
        fimEnabled: true,
        execRetries: 3
      },
      visibleControls: ["view", "iclShotsK"],
      visibleLayers: ["icl"],
      focusHandles: ["shots-handle"],
      takeaway: "Clean few-shot demonstrations $k$ act as training steps inside attention, driving MSE toward the Ridge solution.",
      whyExplanation:
        "Linearized self-attention computes inner products between query $x_{\\text{test}}$ and prompt keys $x_i$, weighting prompt values $y_i$ like one or more steps of gradient descent. More clean shots $k$ reduce estimation variance, while label noise adds an irreducible floor.",
      goal: {
        prompt: "In ICL Regression view, increase demonstration count k to 10 or higher.",
        check: (sim: LabL13Sim) => sim.view === "icl" && sim.iclShotsK >= 10,
        progressText: (sim: LabL13Sim) => `Demos k: ${sim.iclShotsK} / 10+ target`
      },
      bridgePages: [
        {
          id: "bridge-3",
          title: "Sensitivity to Label Noise and Example Order",
          body: "Unlike standard batch gradient descent, few-shot ICL relies on positional proximity and clean input-label pairing. Corrupted demonstration labels lift the asymptotic MSE floor, while putting harder or mismatched examples last can bias implicit gradient steps.",
          callout: "Prompt curation and demonstration ordering directly steer the implicit in-context optimizer."
        }
      ],
      formalization: {
        label: "In-Context Ridge Estimator",
        formula: "\\hat{w}_{\\text{Ridge}} = \\left(X_k^\\top X_k + \\lambda I\\right)^{-1} X_k^\\top y_k",
        citations: ["kaplan2020scaling", "olsson2022induction"]
      },
      microCheck: {
        question: "What effect does increasing clean prompt demonstrations k have on implicit gradient descent MSE in ICL?",
        options: [
          "Test MSE decreases monotonically toward the Bayesian Ridge estimator",
          "Test MSE explodes exponentially because weights are frozen",
          "Implicit gradient descent stops attending to the query vector",
          "Context length shrinks back to one token per demonstration"
        ],
        correctIndex: 0,
        hint: "Think of each clean demonstration as an extra sample for the implicit regression solver.",
        explanation: "More clean demonstrations improve conditioning of the implicit context covariance matrix, driving test MSE steadily down toward the Ridge optimum."
      }
    },
    {
      id: "step-4",
      title: "Fill-in-the-Middle (FIM) Code & Execution Retries",
      body: "Switch to FIM Code to compare causal left-to-right (L2R) infilling against Prefix-Suffix-Middle (PSM) rearrangement: `<PRE> p <SUF> s <MID> m`. By placing the suffix ahead of the middle span, every token in `m` attends causally to both prefix and suffix, nearly doubling context accuracy and compounding pass rate across execution retries.",
      tryPrompt: "Switch to FIM Code, enable PSM FIM ordering, and raise execution retries to 4 or higher.",
      presetPatch: {
        view: "fim",
        headSharpness: 5.0,
        iclShotsK: 8,
        fimEnabled: false,
        execRetries: 1
      },
      visibleControls: ["view", "fimEnabled", "execRetries"],
      visibleLayers: ["fim"],
      focusHandles: ["retries-handle"],
      takeaway: "PSM token rearrangement gives causal decoders full suffix visibility, and unit-test retries amplify pass probability.",
      whyExplanation:
        "Because causal masks block tokens from attending rightward, L2R decoding cannot see closing brackets or return types below the cursor. Moving suffix tokens before `<MID>` satisfies causal masking while feeding full surrounding context into every generated middle token.",
      goal: {
        prompt: "Enable PSM FIM ordering and set execution retries to 4 or higher in the FIM Code view.",
        check: (sim: LabL13Sim) =>
          sim.view === "fim" && sim.fimEnabled && sim.execRetries >= 4,
        progressText: (sim: LabL13Sim) =>
          `Mode: ${sim.fimEnabled ? "PSM FIM" : "L2R"} | Retries: ${sim.execRetries} (target >= 4)`
      },
      bridgePages: [
        {
          id: "bridge-4",
          title: "Causal Autoregression Without Architectural Hacks",
          body: "Bavarian et al. (2022) showed that transforming a random fraction of pretraining documents into `<PRE> p <SUF> s <MID> m` costs almost zero L2R perplexity while granting strong bidirectional infilling. Pairing FIM with sandboxed unit-test execution turns 62% single-shot accuracy into >97% pass rates within four retries.",
          callout: "Token-level PSM rearrangement plus execution verification powers modern code assistants."
        }
      ],
      formalization: {
        label: "Execution Retry Pass Probability",
        formula: "\\text{Pass@}R = 1 - (1 - p_{\\text{base}})^R",
        citations: ["bavarian2022fim"]
      },
      microCheck: {
        question: "How does PSM Fill-in-the-Middle allow a strictly causal transformer to condition on code appearing after the cursor?",
        options: [
          "By removing the upper-triangular causal attention mask during code inference",
          "By reversing the entire transformer layer order from top to bottom",
          "By converting all code tokens into unmerged raw UTF-8 byte values",
          "By placing the suffix tokens before the middle sentinel so causal attention can read them"
        ],
        correctIndex: 3,
        hint: "Causal attention can read anything placed to the left of the generation position.",
        explanation: "Rearranging the stream to `<PRE> p <SUF> s <MID> m` puts both prefix and suffix to the left of the generated middle tokens, preserving exact causal masking."
      }
    }
  ],

  masteryQuiz: [
    {
      id: "quiz-1",
      title: "Minimum Depth for Induction",
      question: "Why does the induction pattern [A][B]...[A] -> [B] require at least two stacked attention layers in a causal transformer?",
      options: [
        "Layer 1 must shift A's identity onto B's position so Layer 2's A query can match B directly",
        "One-layer transformers cannot use softmax normalization over token logits",
        "Two layers are needed solely to double the BPE vocabulary embedding width",
        "Causal masking blocks the first token from participating in attention in layer one"
      ],
      correctIndex: 0,
      hint: "Separate locating the predecessor from reading the successor.",
      explanation: "Layer 1 (Previous-Token Head) copies A's embedding into B's key slot, enabling Layer 2 (Induction Head) to match query A against B and copy B."
    },
    {
      id: "quiz-2",
      title: "Phase Transition & ICL",
      question: "What happens at the pretraining phase transition when Previous-Token and Induction Heads lock together?",
      options: [
        "All model weights freeze permanently and gradients vanish to zero",
        "In-context learning loss drops sharply as late-context pattern copying turns on",
        "The context window shrinks back to the training length boundary",
        "Per-token perplexity increases because subword tokens split into bytes"
      ],
      correctIndex: 1,
      hint: "Look at the loss curve for tokens appearing later in a sequence.",
      explanation: "Once the coupled 2-layer circuit sharpens past the threshold, general in-context pattern retrieval emerges abruptly and slashes ICL loss."
    },
    {
      id: "quiz-3",
      title: "Implicit ICL Optimization",
      question: "What happens to few-shot in-context regression error when you supply clean ordered demonstrations vs noisy labels?",
      options: [
        "Adding more clean demonstrations raises test MSE above the zero-shot baseline",
        "Label noise has zero effect because attention ignores the prompt values",
        "Clean demonstrations drive MSE down toward the Ridge optimum, whereas noisy labels lift the error floor",
        "Implicit gradient descent requires retraining weights with Adam after every prompt"
      ],
      correctIndex: 2,
      hint: "Compare clean regression pairs against corrupted target values.",
      explanation: "Clean k-shot examples guide implicit attention gradient steps toward Ridge optimality, while label noise introduces irreducible variance into the prompt estimator."
    },
    {
      id: "quiz-4",
      title: "PSM Token Ordering",
      question: "In code infilling with `<PRE> p <SUF> s <MID> m`, why are the middle tokens generated last?",
      options: [
        "So the compiler ignores the suffix during unit-test execution",
        "So BPE merges only apply to the prefix and never to the suffix",
        "So the KV cache can discard the prefix before generating the middle span",
        "So causal attention at `<MID>` can attend leftward to both prefix `p` and suffix `s`"
      ],
      correctIndex: 3,
      hint: "Causal self-attention only reads tokens at earlier sequence indices.",
      explanation: "Generating `m` after both `p` and `s` ensures every middle token sees both preceding code and trailing constraints under standard causal masking."
    },
    {
      id: "quiz-5",
      title: "FIM + Execution Retry Compounding",
      question: "Why does combining FIM context visibility with an execution retry loop dramatically improve coding task pass rates?",
      options: [
        "FIM raises single-attempt base pass probability, and independent retries shrink failure probability exponentially as (1 - p)^R",
        "Execution retries permanently fine-tune the model weights during inference",
        "Unit tests replace causal masking with bidirectional attention on every retry",
        "Retries reduce the context length needed by deleting the code suffix"
      ],
      correctIndex: 0,
      hint: "Think about combining a higher base success probability with $1 - (1 - p)^R$.",
      explanation: "Raising the base pass rate from 36% (L2R) to 62% (FIM) causes failure probability $(1 - p)^R$ to decay rapidly within just a few sandboxed retries."
    }
  ],

  diveDeeper: [
    {
      id: "dive-induction-circuits",
      title: "Induction Heads & the ICL Phase Transition",
      category: "theory",
      markdown:
        "Olsson et al. (2022) [@olsson2022induction] demonstrated that the emergence of few-shot in-context learning in transformer language models coincides with a sharp pretraining phase transition where two-layer induction circuits crystallize. A Layer-1 Previous-Token Head copies token $t-1$ into the residual stream of token $t$, allowing a Layer-2 Induction Head to match query $t_T$ against shifted keys and retrieve the successor token.",
      formula: "\\text{Score}(i \\to j) = \\text{softmax}\\left(\\beta \\, q_i^\\top W_K^{(2)} h_j^{(1)}\\right)",
      citations: ["olsson2022induction"]
    },
    {
      id: "dive-icl-implicit-gd",
      title: "Implicit Gradient Descent & Scaling Context",
      category: "architecture",
      markdown:
        "Few-shot prompting in large pretrained transformers [@kaplan2020scaling] adapts predictions to novel input-output pairs entirely inside forward activations. Linearized attention blocks act as implicit steps of gradient descent over the in-context pairs $(x_i, y_i)$, tracking the regularized Ridge regression solution as the number of clean demonstrations $k$ grows.",
      formula: "w^{(t+1)} = w^{(t)} - \\frac{\\eta}{k} \\sum_{i=1}^k \\left(x_i^\\top w^{(t)} - y_i\\right) x_i",
      citations: ["olsson2022induction", "kaplan2020scaling"]
    },
    {
      id: "dive-fim-psm",
      title: "Fill-in-the-Middle (FIM) & Execution-Guided Retry",
      category: "systems",
      markdown:
        "Bavarian et al. (2022) [@bavarian2022fim] introduced Fill-in-the-Middle training by rearranging random document spans into Prefix-Suffix-Middle (`<PRE> p <SUF> s <MID> m`) sequences during pretraining. This preserves exact autoregressive causal masking while exposing downstream suffixes to code-completion models, boosting single-shot accuracy and accelerating convergence under unit-test execution retries.",
      formula: "P(\\text{Pass@}R) = 1 - (1 - p_{\\text{FIM}})^R",
      citations: ["bavarian2022fim"]
    }
  ],

  getHandles: (safe: SafeRect, state: LabRenderState<LabL13Sim>): DragHandle[] => {
    syncSimWithParams(state.sim, state.params);
    const panels = computeResponsiveTwoPanels(safe, true, true);
    if (state.sim.view === "induction") {
      return [
        {
          id: "sharpness-handle",
          x: panels.right.x + panels.right.w - 48,
          y: panels.right.y + panels.right.h - 14,
          radius: 10,
          label: `sharp: ${state.sim.headSharpness.toFixed(1)}`
        }
      ];
    }
    if (state.sim.view === "icl") {
      return [
        {
          id: "shots-handle",
          x: panels.left.x + panels.left.w - 48,
          y: panels.left.y + panels.left.h - 14,
          radius: 10,
          label: `k=${state.sim.iclShotsK}`
        }
      ];
    }
    return [
      {
        id: "retries-handle",
        x: panels.right.x + panels.right.w - 48,
        y: panels.right.y + panels.right.h - 14,
        radius: 10,
        label: `retries: ${state.sim.execRetries}`
      }
    ];
  },

  onDrag: (handleId: string, pointer: PointerCtx, sim: LabL13Sim) => {
    if (handleId === "sharpness-handle") {
      const next = Number(
        clamp(Math.round((sim.headSharpness + pointer.dx * 0.08) / 0.2) * 0.2, 0.2, 15.0).toFixed(1)
      );
      sim.headSharpness = next;
      sim.lastParamsKey = buildParamsKey(sim);
      pointer.setParam?.("headSharpness", next);
    } else if (handleId === "shots-handle") {
      const next = clamp(Math.round(sim.iclShotsK + pointer.dx * 0.08), 1, 16);
      sim.iclShotsK = next;
      sim.lastParamsKey = buildParamsKey(sim);
      pointer.setParam?.("iclShotsK", next);
    } else if (handleId === "retries-handle") {
      const next = clamp(Math.round(sim.execRetries + pointer.dx * 0.05), 1, 8);
      sim.execRetries = next;
      sim.lastParamsKey = buildParamsKey(sim);
      pointer.setParam?.("execRetries", next);
    }
  },

  getHud: (sim: LabL13Sim, params: LabParams): HudMetric[] => {
    syncSimWithParams(sim, params);
    const res = computeInContextInductionAndFim({
      headSharpness: sim.headSharpness,
      iclShotsK: sim.iclShotsK,
      fimEnabled: sim.fimEnabled,
      execRetries: sim.execRetries
    } as InContextInductionFimParams);

    if (sim.view === "induction") {
      return [
        { label: "Sharpness", value: sim.headSharpness.toFixed(1), tone: "blue" },
        { label: "Target B Prob", value: `${(res.targetBProb * 100).toFixed(0)}%`, tone: res.targetBProb > 0.75 ? "green" : "orange" },
        { label: "Attn Entropy", value: res.entropy.toFixed(2), tone: "purple" },
        { label: "1-Layer Max B", value: "< 20%", tone: "red" }
      ];
    }
    if (sim.view === "icl") {
      return [
        { label: "Demo Shots k", value: String(sim.iclShotsK), tone: "blue" },
        { label: "Ridge MSE", value: res.activeRidgeMse.toFixed(3), tone: "green" },
        { label: "Impl GD MSE", value: res.activeGdMse.toFixed(3), tone: "orange" },
        { label: "Target B Prob", value: `${(res.targetBProb * 100).toFixed(0)}%`, tone: "purple" }
      ];
    }
    return [
      { label: "Ordering", value: sim.fimEnabled ? "PSM FIM" : "L2R Only", tone: sim.fimEnabled ? "green" : "amber" },
      { label: "Context Acc", value: `${(res.activeContextAcc * 100).toFixed(0)}%`, tone: "blue" },
      { label: "Exec Retries", value: String(sim.execRetries), tone: "purple" },
      { label: "Retry Pass", value: `${(res.retrySuccessRate * 100).toFixed(0)}%`, tone: "orange" }
    ];
  },

  draw: (ctx: CanvasRenderingContext2D, safe: SafeRect, state: LabRenderState<LabL13Sim>) => {
    syncSimWithParams(state.sim, state.params);
    const sim = state.sim;
    const panels = computeResponsiveTwoPanels(safe, true, true);
    const res = computeInContextInductionAndFim({
      headSharpness: sim.headSharpness,
      iclShotsK: sim.iclShotsK,
      fimEnabled: sim.fimEnabled,
      execRetries: sim.execRetries
    });

    if (sim.view === "induction") {
      const left = drawPanelFrame(
        ctx,
        panels.left.x,
        panels.left.y,
        panels.left.w,
        panels.left.h,
        "2-Layer Attention: L1 Prev -> L2 Induction",
        undefined,
        PALETTE.blue
      );
      const right = drawPanelFrame(
        ctx,
        panels.right.x,
        panels.right.y,
        panels.right.w,
        panels.right.h,
        "Phase Transition: Score & ICL Loss",
        undefined,
        PALETTE.purple
      );
      const isCompact = left.w < 260 || left.h < 165 || right.h < 165;

      // Left panel: Two side-by-side 5x5 matrices (Layer 1 Prev-Token & Layer 2 Induction)
      ctx.save();
      ctx.beginPath();
      ctx.rect(left.x, left.y, left.w, left.h);
      ctx.clip();

      const T = res.tokens.length;
      const gapM = isCompact ? 10 : 18;
      const halfW = Math.max(40, (left.w - gapM - 16) * 0.5);
      const matTop = left.y + (isCompact ? 16 : 22);
      const availH = Math.max(40, left.h - (isCompact ? 22 : 34));
      const cellSz = Math.max(6, Math.min((halfW - 14) / T, availH / T));
      const matW = cellSz * T;

      const drawMatrix = (
        mat: number[][],
        ox: number,
        title: string,
        rgb: string,
        highlightFinalB: boolean
      ) => {
        ctx.fillStyle = PALETTE.ink;
        ctx.font = isCompact ? "600 8.5px sans-serif" : "600 10px sans-serif";
        ctx.textAlign = "left";
        ctx.textBaseline = "bottom";
        ctx.fillText(title, ox + 12, matTop - 2);

        for (let i = 0; i < T; i++) {
          ctx.fillStyle = PALETTE.sub;
          ctx.font = isCompact ? "8px monospace" : "9px monospace";
          ctx.textAlign = "right";
          ctx.textBaseline = "middle";
          ctx.fillText(res.tokens[i], ox + 10, matTop + i * cellSz + cellSz * 0.5);

          for (let j = 0; j < T; j++) {
            const w = mat[i][j];
            const cx = ox + 14 + j * cellSz;
            const cy = matTop + i * cellSz;
            ctx.fillStyle = j > i ? PALETTE.soft : `rgba(${rgb}, ${Math.max(0.06, w)})`;
            ctx.fillRect(cx, cy, cellSz - 1, cellSz - 1);

            if (highlightFinalB && i === T - 1 && j === 1) {
              ctx.strokeStyle = PALETTE.orange;
              ctx.lineWidth = 1.6;
              ctx.strokeRect(cx, cy, cellSz - 1, cellSz - 1);
            }
          }
        }
      };

      const m1X = left.x + 2;
      const m2X = left.x + 14 + matW + gapM;
      drawMatrix(res.layer1Attn, m1X, "L1 Prev-Token", "42, 120, 214", false);
      drawMatrix(res.layer2Attn, m2X, "L2 Induction", "98, 80, 214", true);

      if (matTop + T * cellSz + 14 <= left.y + left.h) {
        ctx.fillStyle = PALETTE.ink;
        ctx.font = isCompact ? "8.5px sans-serif" : "9.5px sans-serif";
        ctx.textAlign = "left";
        ctx.textBaseline = "top";
        ctx.fillText(
          `P(B | A,B,C,D,A) = ${(res.targetBProb * 100).toFixed(1)}% (1L ceiling <20%)`,
          left.x + 8,
          matTop + T * cellSz + 4
        );
      }
      ctx.restore();

      // Right panel: Pretraining phase transition curve across sharpness 0.2..15.0
      ctx.save();
      ctx.beginPath();
      ctx.rect(right.x, right.y, right.w, right.h);
      ctx.clip();

      const legendY = right.y + (isCompact ? 8 : 11);
      ctx.font = isCompact ? "8.5px sans-serif" : "9.5px sans-serif";
      ctx.textBaseline = "middle";
      ctx.textAlign = "left";
      ctx.fillStyle = PALETTE.blue;
      ctx.fillText("Induction Score", right.x + 8, legendY);
      ctx.fillStyle = PALETTE.orange;
      ctx.fillText("ICL Loss", right.x + (isCompact ? 92 : 108), legendY);

      const plotX = right.x + (isCompact ? 26 : 32);
      const plotY = right.y + (isCompact ? 20 : 24);
      const plotW = Math.max(60, right.w - (isCompact ? 34 : 44));
      const plotH = Math.max(36, right.h - (isCompact ? 44 : 52));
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

      const sweepPts = Array.from({ length: 24 }, (_, idx) => {
        const s = 0.2 + (idx / 23) * 14.8;
        const r = computeInContextInductionAndFim({ headSharpness: s });
        return {
          s,
          score: r.targetBProb,
          lossNorm: clamp(-Math.log(Math.max(0.05, r.targetBProb)) / 2.2, 0, 1)
        };
      });

      ctx.strokeStyle = PALETTE.blue;
      ctx.lineWidth = 2.4;
      ctx.beginPath();
      sweepPts.forEach((pt, idx) => {
        const px = plotX + ((pt.s - 0.2) / 14.8) * plotW;
        const py = baseY - clamp(pt.score, 0, 1) * plotH;
        if (idx === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      });
      ctx.stroke();

      ctx.strokeStyle = PALETTE.orange;
      ctx.lineWidth = 2.0;
      ctx.setLineDash([4, 3]);
      ctx.beginPath();
      sweepPts.forEach((pt, idx) => {
        const px = plotX + ((pt.s - 0.2) / 14.8) * plotW;
        const py = baseY - pt.lossNorm * plotH;
        if (idx === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      });
      ctx.stroke();
      ctx.setLineDash([]);

      const curPx = plotX + ((sim.headSharpness - 0.2) / 14.8) * plotW;
      const curPy = baseY - clamp(res.targetBProb, 0, 1) * plotH;
      ctx.fillStyle = PALETTE.purple;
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
      ctx.fillText("1.0", plotX - 4, plotY + 2);
      ctx.fillText("0.0", plotX - 4, baseY);
      ctx.textBaseline = "top";
      ctx.textAlign = "left";
      ctx.fillText("Sharpness 0.2..15", plotX, baseY + 4);
      ctx.restore();
    } else if (sim.view === "icl") {
      const left = drawPanelFrame(
        ctx,
        panels.left.x,
        panels.left.y,
        panels.left.w,
        panels.left.h,
        "Few-Shot ICL: Implicit GD vs Ridge",
        undefined,
        PALETTE.blue
      );
      const right = drawPanelFrame(
        ctx,
        panels.right.x,
        panels.right.y,
        panels.right.w,
        panels.right.h,
        "Error Comparison & Label Noise Floor",
        undefined,
        PALETTE.purple
      );
      const isCompact = left.w < 260 || left.h < 165 || right.h < 165;

      // Left panel: k = 1..16 MSE curves
      ctx.save();
      ctx.beginPath();
      ctx.rect(left.x, left.y, left.w, left.h);
      ctx.clip();

      const legendY = left.y + (isCompact ? 8 : 11);
      ctx.font = isCompact ? "8.5px sans-serif" : "9.5px sans-serif";
      ctx.textBaseline = "middle";
      ctx.textAlign = "left";
      ctx.fillStyle = PALETTE.blue;
      ctx.fillText("Ridge", left.x + 8, legendY);
      ctx.fillStyle = PALETTE.orange;
      ctx.fillText("Impl GD", left.x + 48, legendY);
      ctx.fillStyle = PALETTE.red;
      ctx.fillText("Noisy", left.x + 98, legendY);

      const plotX = left.x + (isCompact ? 28 : 34);
      const plotY = left.y + (isCompact ? 20 : 24);
      const plotW = Math.max(60, left.w - (isCompact ? 38 : 48));
      const plotH = Math.max(36, left.h - (isCompact ? 44 : 52));
      const baseY = plotY + plotH;

      const maxMse = Math.max(1.2, res.iclMseCurve[0].ridgeMse * 1.1, res.iclMseCurve[0].gdMse * 1.1);

      ctx.strokeStyle = PALETTE.line;
      ctx.lineWidth = 1;
      for (let g = 0; g <= 2; g++) {
        const py = plotY + (g / 2) * plotH;
        ctx.beginPath();
        ctx.moveTo(plotX, py);
        ctx.lineTo(plotX + plotW, py);
        ctx.stroke();
      }

      // Noisy-label reference curve
      ctx.strokeStyle = PALETTE.red;
      ctx.lineWidth = 1.5;
      ctx.setLineDash([3, 3]);
      ctx.beginPath();
      res.iclMseCurve.forEach((pt, idx) => {
        const px = plotX + ((pt.k - 1) / 15) * plotW;
        const noisyMse = Math.min(maxMse, pt.gdMse + 0.28);
        const py = baseY - clamp(noisyMse / maxMse, 0, 1) * plotH;
        if (idx === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      });
      ctx.stroke();
      ctx.setLineDash([]);

      // Ridge curve
      ctx.strokeStyle = PALETTE.blue;
      ctx.lineWidth = 2.4;
      ctx.beginPath();
      res.iclMseCurve.forEach((pt, idx) => {
        const px = plotX + ((pt.k - 1) / 15) * plotW;
        const py = baseY - clamp(pt.ridgeMse / maxMse, 0, 1) * plotH;
        if (idx === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      });
      ctx.stroke();

      // Implicit GD curve
      ctx.strokeStyle = PALETTE.orange;
      ctx.lineWidth = 2.2;
      ctx.beginPath();
      res.iclMseCurve.forEach((pt, idx) => {
        const px = plotX + ((pt.k - 1) / 15) * plotW;
        const py = baseY - clamp(pt.gdMse / maxMse, 0, 1) * plotH;
        if (idx === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      });
      ctx.stroke();

      const curPx = plotX + ((sim.iclShotsK - 1) / 15) * plotW;
      const curPy = baseY - clamp(res.activeGdMse / maxMse, 0, 1) * plotH;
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
      ctx.fillText(maxMse.toFixed(1), plotX - 4, plotY + 2);
      ctx.fillText("0.0", plotX - 4, baseY);
      ctx.textBaseline = "top";
      ctx.textAlign = "left";
      ctx.fillText("k=1", plotX, baseY + 4);
      ctx.textAlign = "center";
      ctx.fillText(`k=${sim.iclShotsK}`, curPx, baseY + 4);
      ctx.restore();

      // Right panel: Active MSE bars & demo count visual
      ctx.save();
      ctx.beginPath();
      ctx.rect(right.x, right.y, right.w, right.h);
      ctx.clip();

      const rx = right.x + (isCompact ? 8 : 14);
      const rw = Math.max(60, right.w - (isCompact ? 16 : 28));
      const bars = [
        { label: "Ridge MSE", val: res.activeRidgeMse, color: PALETTE.blue },
        { label: "Implicit GD MSE", val: res.activeGdMse, color: PALETTE.orange },
        { label: "Noisy-Label Floor", val: res.activeGdMse + 0.28, color: PALETTE.red }
      ];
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
        ctx.fillText(b.val.toFixed(3), rx + rw, ry);

        const barY = ry + 3;
        ctx.fillStyle = PALETTE.soft;
        ctx.fillRect(rx, barY, rw, barH);
        ctx.fillStyle = b.color;
        ctx.fillRect(rx, barY, clamp(b.val / maxMse, 0.03, 1) * rw, barH);
        ry += rowStep;
      }

      if (ry + 14 <= right.y + right.h) {
        ctx.fillStyle = PALETTE.sub;
        ctx.font = isCompact ? "8.5px sans-serif" : "9.5px sans-serif";
        ctx.textAlign = "left";
        ctx.fillText(
          `Prompt: ${sim.iclShotsK} clean (x, y) pairs -> test query`,
          rx,
          Math.min(right.y + right.h - 6, ry + 8)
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
        sim.fimEnabled ? "PSM FIM Token Stream" : "L2R Causal Blindness",
        undefined,
        sim.fimEnabled ? PALETTE.green : PALETTE.amber
      );
      const right = drawPanelFrame(
        ctx,
        panels.right.x,
        panels.right.y,
        panels.right.w,
        panels.right.h,
        "Context Accuracy & Retry Pass@R",
        undefined,
        PALETTE.purple
      );
      const isCompact = left.w < 260 || left.h < 165 || right.h < 165;

      // Left panel: Token blocks diagram for L2R vs PSM FIM
      ctx.save();
      ctx.beginPath();
      ctx.rect(left.x, left.y, left.w, left.h);
      ctx.clip();

      const rx = left.x + 8;
      const rw = Math.max(80, left.w - 16);
      const boxH = isCompact ? 20 : 28;
      const topY = left.y + (isCompact ? 12 : 22);

      const blocks = sim.fimEnabled
        ? [
            { tag: "<PRE>", text: "def f(x):", bg: "rgba(42, 120, 214, 0.14)", border: PALETTE.blue },
            { tag: "<SUF>", text: "return y", bg: "rgba(27, 175, 122, 0.15)", border: PALETTE.green },
            { tag: "<MID>", text: "y = x * 2", bg: "rgba(98, 80, 214, 0.16)", border: PALETTE.purple }
          ]
        : [
            { tag: "PRE", text: "def f(x):", bg: "rgba(42, 120, 214, 0.14)", border: PALETTE.blue },
            { tag: "MID", text: "y = ???", bg: "rgba(235, 104, 52, 0.15)", border: PALETTE.orange },
            { tag: "BLIND", text: "masked", bg: PALETTE.soft, border: PALETTE.red }
          ];

      const gapB = 6;
      const bw = (rw - gapB * 2) / 3;
      blocks.forEach((b, idx) => {
        const bx = rx + idx * (bw + gapB);
        ctx.fillStyle = b.bg;
        ctx.strokeStyle = b.border;
        ctx.lineWidth = 1.4;
        ctx.fillRect(bx, topY, bw, boxH);
        ctx.strokeRect(bx, topY, bw, boxH);

        ctx.fillStyle = PALETTE.ink;
        ctx.font = isCompact ? "600 8px monospace" : "600 9.5px monospace";
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillText(isCompact ? b.tag : `${b.tag} ${b.text}`, bx + bw * 0.5, topY + boxH * 0.5);
      });

      const infoY = topY + boxH + (isCompact ? 12 : 20);
      if (infoY + 12 <= left.y + left.h) {
        drawPillLabel(
          ctx,
          sim.fimEnabled
            ? `Causal reads PRE + SUF -> ${(res.fimAccuracy * 100).toFixed(0)}% acc`
            : `Suffix masked leftward -> ${(res.l2rAccuracy * 100).toFixed(0)}% acc`,
          rx,
          infoY,
          {
            align: "left",
            color: sim.fimEnabled ? PALETTE.green : PALETTE.red,
            border: sim.fimEnabled ? PALETTE.green : PALETTE.red,
            font: isCompact ? "600 8.5px monospace" : "600 9.5px monospace",
            maxWidth: rw
          }
        );
      }

      if (!isCompact && infoY + 34 <= left.y + left.h) {
        ctx.fillStyle = PALETTE.sub;
        ctx.font = "9.5px sans-serif";
        ctx.textAlign = "left";
        ctx.textBaseline = "top";
        ctx.fillText(
          sim.fimEnabled
            ? "Causal mask preserved: <MID> attends left to both <PRE> and <SUF>."
            : "Causal mask blocks <MID> from inspecting trailing return statements.",
          rx,
          infoY + 18
        );
      }
      ctx.restore();

      // Right panel: Retry success curve across R = 1..8
      ctx.save();
      ctx.beginPath();
      ctx.rect(right.x, right.y, right.w, right.h);
      ctx.clip();

      const plotX = right.x + (isCompact ? 28 : 34);
      const plotY = right.y + (isCompact ? 16 : 20);
      const plotW = Math.max(60, right.w - (isCompact ? 38 : 48));
      const plotH = Math.max(36, right.h - (isCompact ? 40 : 48));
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

      // L2R reference retry curve
      ctx.strokeStyle = PALETTE.amber;
      ctx.lineWidth = 1.6;
      ctx.setLineDash([4, 3]);
      ctx.beginPath();
      for (let r = 1; r <= 8; r++) {
        const px = plotX + ((r - 1) / 7) * plotW;
        const rate = 1 - Math.pow(1 - 0.36, r);
        const py = baseY - rate * plotH;
        if (r === 1) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }
      ctx.stroke();
      ctx.setLineDash([]);

      // Active retry curve
      ctx.strokeStyle = sim.fimEnabled ? PALETTE.green : PALETTE.orange;
      ctx.lineWidth = 2.5;
      ctx.beginPath();
      res.retryCurve.forEach((pt, idx) => {
        const px = plotX + ((pt.retries - 1) / 7) * plotW;
        const py = baseY - clamp(pt.successRate, 0, 1) * plotH;
        if (idx === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      });
      ctx.stroke();

      const curPx = plotX + ((sim.execRetries - 1) / 7) * plotW;
      const curPy = baseY - clamp(res.retrySuccessRate, 0, 1) * plotH;
      ctx.fillStyle = PALETTE.purple;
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
      ctx.fillText("100%", plotX - 4, plotY + 2);
      ctx.fillText("0%", plotX - 4, baseY);
      ctx.textBaseline = "top";
      ctx.textAlign = "left";
      ctx.fillText(`R=${sim.execRetries}: ${(res.retrySuccessRate * 100).toFixed(0)}%`, plotX, baseY + 4);
      ctx.restore();
    }

    const handles = labL13InContextInductionFimCode.getHandles
      ? labL13InContextInductionFimCode.getHandles(safe, state)
      : [];
    for (const h of handles) {
      drawDragHandle(ctx, h, {
        hovered: isHandleFocused(state, h.id) || state.hoveredHandle === h.id
      });
    }
  },

  Inspector: LabL13Inspector
};
