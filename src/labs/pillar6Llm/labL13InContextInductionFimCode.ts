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
      body: "Imagine handing a stranger three examples of a secret made-up cipher on a napkin and watching them decode a fourth message instantly, without changing a single synapse in their brain. Frozen language models perform the exact same feat through **In-Context Learning (ICL)**: they adapt to brand-new patterns purely inside forward activations with zero gradient updates to their weights. How can fixed attention weights run a brand-new algorithm on the fly?\n\nLook at the left panel right now, which shows two side-by-side 5x5 causal attention grids reading the short sequence `[A, B, C, D, A]`. Each row is a query token looking leftward at earlier keys (gray cells on the right are causally masked). The blue **L1 Prev-Token** head shifts each token's identity one step forward, feeding the purple **L2 Induction** head so the final row (`A`) locks brightly onto the orange-bordered `B` cell (`97.2%` probability). On the right panel, the solid blue **Induction Score** curve and dashed orange **ICL Loss** curve trace how sharply this copying ability turns on as Head Sharpness grows. Next, we see why a single attention layer can never pull this off alone.",
      callout: "Chaining two specialized attention heads turns frozen transformer weights into an on-the-fly associative memory.",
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
      body: "Slide 1 showed a two-layer circuit predicting `B` after seeing `[A, B, C, D, A]` with `97.2%` confidence. Why cannot a single causal attention layer do the same job on brand-new random tokens? At the final position (the second `A`), its query vector $q_4$ knows it is looking for `A`, so it can match earlier keys that store `A` (position `0`). Yet the answer we need (`B`) lives one slot *after* `A` at position `1`, which initially stores only `B`'s own embedding! Without a prior layer, a 1-layer model stalls below `20%`.\n\n**Key-Composition (K-composition)** solves this puzzle in two hops. Layer 1 (the Previous-Token Head) copies `A`'s identity into position `1`'s residual stream, stamping `B` with a hidden label saying \"I followed A.\" Layer 2 (the Induction Head) reads that copied label as its search key, matches query `A` straight onto position `1`, and outputs value `B`. Notice how flat and diffuse both grids look right now at low sharpness (`1.0`, giving `30.3%` copy probability and high attention **entropy** `1.58`, which measures how spread-out attention weights are), compared to `97.2%` at `5.0` and `100.0%` past `9.0`. Next, we see how attention generalizes from copying symbols to solving linear regression inside a prompt.",
      callout: "Completing unseen patterns [A][B]...[A] -> [B] requires at least two composed attention layers: one to shift keys, one to match and copy.",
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
      body: "Slides 1 and 2 explained how two attention layers copy arbitrary symbols in context. Even more remarkably, multi-layer transformers can learn continuous mathematical rules from prompt examples without changing any weights. Suppose a prompt lists $k$ clean input-output pairs $(x_i, y_i)$ followed by a new test query $x_{\\text{test}}$. Linearized self-attention computes inner products $(x_{\\text{test}}^T x_i) y_i$ that match the exact algebra of taking **implicit gradient descent** steps over the prompt pairs inside a single forward pass!\n\nOn the left panel, watch mean squared error (MSE) drop steeply as demonstration count $k$ grows from `1` to `16`. The orange **Impl GD** curve closely tracks the solid blue closed-form **Ridge regression** optimum $(X_k^T X_k + \\lambda I)^{-1} X_k^T y_k$, where the small $\\lambda I$ penalty keeps estimates numerically stable when $k$ is small. On the right bar chart, compare clean Ridge and Implicit GD against the red **Noisy-Label Floor** (`+0.28`): corrupted labels inside the prompt inject irreducible error that no forward pass can erase. Next, we see a clever token-ordering trick that lets causal code models read lines *below* the cursor.",
      callout: "Clean prompt demonstrations drive attention's implicit forward-pass optimizer steadily toward the closed-form Ridge solution.",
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
      body: "Slides 1 through 3 studied how causal transformers read leftward across prompts. In real software editing, however, you rarely write files strictly top to bottom: you place your cursor in the middle of a function with existing lines both above and below. Standard left-to-right (**L2R**) causal masking blinds the model to every line below the cursor (`48%` context accuracy and `36%` single-shot pass rate), so it has to guess variable names and return types blindly.\n\n**Fill-in-the-Middle (FIM)** solves this with zero change to the transformer architecture using **Prefix-Suffix-Middle (PSM)** rearrangement: `<PRE> p <SUF> s <MID> m`. Look at the three colored blocks on the left panel: placing the green suffix (`return y`) *to the left* of the purple middle (`y = x * 2`) lets standard causal attention read both above and below the cursor (`91%` accuracy, `62%` single-shot pass). On the right panel, the green curve shows how pairing FIM with sandboxed unit-test **Execution Retries** shrinks failure exponentially via $\\text{Pass@}R = 1 - (1 - p_{\\text{base}})^R$, jumping to `97.9%` in `4` retries versus `83.2%` for dashed amber L2R. This ties together causal masking in [Lab L.1](#lab=transformer-attention-rope-gqa-modern-decoder) and circuit interpretability in [Lab L.11](#lab=superposition-sparse-autoencoders-mechanistic-interp); next, you take the controls.",
      callout: "Prefix-Suffix-Middle token ordering unlocks bidirectional code context under exact causal masking, and test retries compound pass rates.",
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
      body: "Let us watch Key-Composition lock into place inside the **Induction Circuit** view. On the left panel, both 5x5 causal attention grids on `[A, B, C, D, A]` start soft and blurry because Head Sharpness begins at `1.0`. Weight smears across every earlier token, leaving high attention entropy (`1.58`) and only `30.3%` probability on the orange-bordered target `B` cell in Layer 2.\n\nUse the sharpness slider or canvas handle to focus the coupled two-layer circuit until Layer 1 highlights a crisp off-diagonal previous-token lane and Layer 2 predicts target `B` with at least `99%` confidence. Notice how Layer 1 must shift each predecessor forward before Layer 2 can perform its associative lookup.",
      tryPrompt: "Sharpen the coupled two-layer circuit in Induction Circuit view until Layer 2 locks onto target B with at least 99% probability.",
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
      takeaway: "Layer-1 key shifting paired with Layer-2 query matching solves unseen pattern copying [A][B]...[A] -> [B] where any 1-layer model fails.",
      whyExplanation: "You just brought a two-layer **K-composition** circuit online. Without a preceding attention layer, position `1` carries only `B`'s embedding, so query `A` at position `4` can find `A` at position `0` but has no way to point one step forward to `B`. Sharpening Layer 1 writes predecessor `A` cleanly into position `1`'s residual stream, allowing Layer 2's query `A` to match position `1` directly and output `B` at `99.0%` probability.",
      goal: {
        prompt: "Focus the two-layer induction circuit so Layer 2 predicts target `B` with at least `99%` confidence.",
        hint: "Raise Head Sharpness while watching the orange-bordered B cell in Layer 2 darken and the P(B | A,B,C,D,A) readout climb past 99%.",
        check: (sim: LabL13Sim) => sim.view === "induction" && sim.headSharpness >= 6.0,
        progressText: (sim: LabL13Sim) => {
          const res = computeInContextInductionAndFim({ headSharpness: sim.headSharpness });
          return `Target B Prob: ${(res.targetBProb * 100).toFixed(1)}% | Entropy: ${res.entropy.toFixed(2)}`;
        }
      },
      bridgePages: [
        {
          id: "bridge-1",
          kicker: "Key Composition",
          title: "K-Composition Across Residual Streams",
          body: "Before adjusting the circuit, let us name the exact wiring pattern connecting Layer 1 to Layer 2. Because every transformer layer reads from and writes to a shared **residual stream** (a running vector sum at each token position), one attention head can pass a private message downstream to a later head. When Layer 1's output feeds into Layer 2's *key* projection matrix, mechanistic interpretability calls it **Key-Composition (K-composition)**.\n\nSpecifically, Layer 1 (the Previous-Token Head) copies token $t - 1$ into an unused subspace at position $t$ without overwriting token $t$'s own identity. Layer 2 reads that copied subspace as its search key, turning the final query `A` into a general associative memory lookup that fetches whatever arbitrary unseen token followed `A` earlier in the prompt.",
          callout: "K-composition uses the residual stream as a shared message bus to turn two simple heads into a general pattern copier."
        }
      ],
      formalization: {
        label: "Two-Layer K-Composition",
        formula: "k_j^{(2)} = W_K^{(2)} \\left( x_j + \\text{Attn}^{(1)}(x_j, x_{j-1}) \\right)",
        citations: ["olsson2022induction"]
      },
      microCheck: {
        question: "Why is a single-layer causal transformer fundamentally unable to reliably predict B from unseen random tokens [A, B, C, D, A]?",
        options: [
          "Single-layer attention blocks have no value projection matrix V.",
          "Query A at position 4 can only match keys containing A, whereas the successor B sits one index later holding only B's embedding unless a prior layer shifts A's identity onto B.",
          "Causal masking forbids position 4 from attending leftward to position 0.",
          "Rotary position embeddings force every odd token to attend solely to token 0."
        ],
        correctIndex: 1,
        hint: "Trace which token embedding lives at position 1 before any attention layer runs.",
        explanation: "Before Layer 1 runs, position `1` stores only `B`'s embedding and knows nothing about its predecessor `A`. A first attention layer is strictly required to copy `A`'s identity into position `1`'s key slot so Layer 2 can match query `A` onto `B`."
      }
    },
    {
      id: "step-2",
      title: "Pretraining Phase Transition Knee",
      body: "Step 1 showed how sharp Layer-1 and Layer-2 heads work together; now look closely at the right panel plotting **Induction Score** (solid blue) and normalized **ICL Loss** (dashed orange) across sharpness. Starting partway up the ramp (`60.0%` target probability, entropy `1.22`), the circuit still hedges noticeably across earlier distractors.\n\nNotice the steep S-shaped knee on the right plot: this captures the exact pretraining **phase transition** where language models abruptly unlock in-context learning. Drive the circuit completely past the knee until the purple operating dot sits flat on the `100%` induction score ceiling and attention entropy collapses to `0.00`, sending dashed orange ICL loss all the way down to zero.",
      tryPrompt: "Drive the coupled circuit completely past the phase-transition knee until induction copy probability locks at 100% and attention entropy collapses to 0.00.",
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
      takeaway: "In-context learning switches on abruptly at a pretraining phase transition when Previous-Token and Induction Heads co-align.",
      whyExplanation: "You just traversed the coupled bilinear feedback loop behind induction emergence. Because Layer 2's key match quality multiplies directly against Layer 1's previous-token routing quality, weak alignment in either head starves the other of strong gradient signal. Once both heads sharpen past the transition threshold together, softmax concentrates `100.0%` probability onto the shifted successor with `0.00` entropy, triggering an abrupt plunge in late-sequence ICL loss.",
      goal: {
        prompt: "Cross the phase-transition knee completely so induction copy score reaches `100%` and attention entropy drops to `0.00`.",
        hint: "Keep increasing Head Sharpness past the steep bend in the blue curve until the HUD reads 100% Target B Prob and 0.00 Attn Entropy.",
        check: (sim: LabL13Sim) => sim.view === "induction" && sim.headSharpness >= 9.0,
        progressText: (sim: LabL13Sim) => {
          const res = computeInContextInductionAndFim({ headSharpness: sim.headSharpness });
          return `Score: ${(res.targetBProb * 100).toFixed(1)}% | Entropy: ${res.entropy.toFixed(2)}`;
        }
      },
      bridgePages: [
        {
          id: "bridge-2",
          kicker: "Circuit Emergence",
          title: "Coupled Circuit Emergence in Pretraining",
          body: "Step 1 showed how K-composition works once both heads are sharp, yet pretraining starts from random weights. How does gradient descent discover a two-layer circuit where neither head is useful alone? Monitoring pretraining runs reveals a striking phenomenon: instead of rising steadily from step zero, the **in-context learning score** (loss late in a long document minus loss near the start) stays flat for millions of tokens, then plunges abruptly in a narrow training window.\n\nThat sudden capability jump is not magic: it marks the exact moment Layer-1 Previous-Token Heads and Layer-2 Induction Heads reinforce each other through their coupled bilinear gradients and lock into alignment inside the residual stream. Once crystallized, the same copying circuit generalizes instantaneously to arbitrary novel symbols.",
          callout: "Sudden capability jumps during pretraining often mark coupled multi-layer circuits locking together."
        }
      ],
      formalization: {
        label: "Induction Copy Probability",
        formula: "P(B \\mid A, B, \\dots, A) = \\sum_{j : t_j = B} \\text{softmax}\\left(\\beta \\, q_T^\\top k_j^{(2)}\\right)",
        citations: ["olsson2022induction"]
      },
      microCheck: {
        question: "During LLM pretraining, researchers track token loss at position 500 minus token loss at position 50 (the ICL score) and observe a sudden downward cliff. What internal circuit event drives that cliff?",
        options: [
          "The tokenizer automatically doubles its BPE vocabulary mid-training.",
          "All MLP neurons permanently saturate to zero across every layer.",
          "Layer-1 Previous-Token Heads and Layer-2 Induction Heads co-crystallize, abruptly enabling pattern copying across late context positions.",
          "The KV cache shrinks to constant O(1) memory regardless of sequence length."
        ],
        correctIndex: 2,
        hint: "Compare why predicting token 500 benefits far more from an induction head than predicting token 50.",
        explanation: "Tokens late in a document have far more prior context to match repeated patterns against. When two-layer induction circuits lock in during pretraining, late-token loss plunges sharply relative to early-token loss."
      }
    },
    {
      id: "step-3",
      title: "Few-Shot ICL Loss vs Demonstrations, Noise & Order",
      body: "Steps 1 and 2 explained discrete symbol copying; now switch to **ICL Regression** to test continuous in-context optimization across `k = 1` to `16` prompt demonstrations $(x_i, y_i)$. On the left curve and right horizontal bars, blue shows exact **Ridge** regression MSE, orange shows attention's **Implicit GD** MSE, and dashed red shows the **Noisy-Label Floor** (`+0.28`).\n\nStarting with only `2` demonstrations, estimation variance is huge (`2.000` Ridge MSE and `1.978` Implicit GD MSE) because two data points leave the underlying linear function under-constrained. Supply enough clean prompt demonstrations so the implicit covariance estimate stabilizes and exact Ridge MSE collapses cleanly to `0.006` or below while Implicit GD tracks right beside it. Notice that even with plenty of examples, the red noisy-label bar never drops below its irreducible noise floor.",
      tryPrompt: "In ICL Regression view, supply enough clean few-shot demonstrations that exact Ridge MSE collapses to 0.006 or below while Implicit GD tracks closely.",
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
      takeaway: "Adding clean in-context demonstrations acts like extra training steps inside forward attention, driving test error down toward Ridge optimality.",
      whyExplanation: "You just watched frozen self-attention behave like an inner-loop regression solver. Inside linearized attention, inner products between test query $x_{\\text{test}}$ and prompt keys $x_i$ weight target values $y_i$ into the exact algebraic form of gradient updates on a quadratic loss. Providing `10` or more clean pairs conditions the implicit covariance matrix $X_k^T X_k$, collapsing Ridge MSE from `2.000` down to `0.006`, while noisy targets inject permanent irreducible label variance.",
      goal: {
        prompt: "Supply enough clean prompt demonstrations in ICL Regression view that exact Ridge MSE collapses to `0.006` or lower.",
        hint: "Increase Few-Shot Demos so the orange Implicit GD dot slides down into the flat low-error tail of the blue Ridge curve.",
        check: (sim: LabL13Sim) => sim.view === "icl" && sim.iclShotsK >= 10,
        progressText: (sim: LabL13Sim) => {
          const res = computeInContextInductionAndFim({ iclShotsK: sim.iclShotsK });
          return `Demos k=${sim.iclShotsK} | Ridge MSE: ${res.activeRidgeMse.toFixed(3)} | GD MSE: ${res.activeGdMse.toFixed(3)}`;
        }
      },
      bridgePages: [
        {
          id: "bridge-3",
          kicker: "Prompt Sensitivity",
          title: "Sensitivity to Label Noise and Example Order",
          body: "Step 2 unlocked discrete copying; now we ask why prompt engineering quality matters so much when using few-shot demonstrations. In the closed-form **Bayesian Ridge** estimator $(X_k^T X_k + \\lambda I)^{-1} X_k^T y_k$, adding $\\lambda I$ keeps the sample **covariance matrix** invertible and numerically stable when demonstration count $k$ is tiny.\n\nUnlike shuffled gradient descent over thousands of batches, in-context implicit optimization runs inside a handful of layers over a short ordered prompt. Mislabeled examples inject a permanent variance floor (red dashed curve) that extra clean examples cannot fully erase, and poorly chosen examples placed at the end of a prompt can pull the final implicit attention update off target.",
          callout: "Clean, well-ordered demonstrations directly condition the transformer's implicit forward-pass optimizer."
        }
      ],
      formalization: {
        label: "In-Context Ridge Estimator",
        formula: "\\hat{w}_{\\text{Ridge}} = \\left(X_k^\\top X_k + \\lambda I\\right)^{-1} X_k^\\top y_k",
        citations: ["kaplan2020scaling", "olsson2022induction"]
      },
      microCheck: {
        question: "A frozen transformer performs few-shot linear regression from k clean (x, y) pairs in its prompt. Why does test MSE drop rapidly toward the Ridge optimum as k increases, even though model weights never change?",
        options: [
          "Attention dot products combine prompt keys and values to execute implicit gradient descent steps inside forward activations, stabilizing as more clean pairs condition the covariance estimate.",
          "Increasing k secretly triggers AdamW backpropagation inside GPU HBM between tokens.",
          "Larger prompts delete all negative weights from the transformer's MLP layers.",
          "More demonstrations force the model to ignore the test query vector completely."
        ],
        correctIndex: 0,
        hint: "Think of each clean demonstration pair as an extra data point feeding an implicit forward-pass regression step.",
        explanation: "Linearized attention implements implicit gradient steps over the prompt pairs $(x_i, y_i)$ using fixed weights. Adding clean pairs improves the conditioning of the implicit covariance $X_k^T X_k$ and drives MSE down toward Bayesian Ridge."
      }
    },
    {
      id: "step-4",
      title: "Fill-in-the-Middle (FIM) Code & Execution Retries",
      body: "Step 3 showed how prompt structure steers a frozen forward pass; now switch to **FIM Code** to apply that exact insight to real-world software infilling. Right now, the model runs in `L2R Only` mode with a single attempt (`1` retry). On the left block diagram, notice the red `BLIND` box: causal masking blocks the middle span from reading trailing lines (`return y`), capping context accuracy at `48%` and single-shot pass rate at `36%`.\n\nOn the right chart, the dashed amber curve tracks L2R pass rate across retries, while the solid curve tracks your active setup. Make two coordinated improvements: rearrange the token stream so standard causal attention can inspect the trailing suffix without architectural changes, and add enough sandboxed execution retries to push overall `Pass@R` above `97.5%`.",
      tryPrompt: "In FIM Code view, expose the trailing code suffix under causal masking and add enough execution retries to push overall Pass@R past 97.5%.",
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
      takeaway: "Prefix-Suffix-Middle ordering gives strictly causal decoders full suffix visibility, and unit-test retries compound pass rates exponentially.",
      whyExplanation: "You just combined structural prompt rearrangement with test-time verification. An upper-triangular causal mask forbids any token at index $t$ from reading tokens to its right, blinding left-to-right coders to trailing variable names and return signatures. Moving suffix `s` ahead of `<MID>` (`<PRE> p <SUF> s <MID> m`) restores bidirectional visibility with zero architecture edits, lifting single-shot pass probability from `36%` to `62%`; independent unit-test retries then drive total failure probability $(1 - 0.62)^R$ down to `2.1%` (`97.9%` pass rate) by `4` retries.",
      goal: {
        prompt: "Expose the code suffix under causal masking and reach over `97.5%` overall pass probability via execution retries.",
        hint: "Enable PSM FIM Ordering so the green suffix block moves left of <MID>, then raise Execution Retries until the green Pass@R curve clears 97.5%.",
        check: (sim: LabL13Sim) =>
          sim.view === "fim" && sim.fimEnabled && sim.execRetries >= 4,
        progressText: (sim: LabL13Sim) => {
          const res = computeInContextInductionAndFim({ fimEnabled: sim.fimEnabled, execRetries: sim.execRetries });
          return `Mode: ${sim.fimEnabled ? "PSM FIM" : "L2R"} | Pass@R: ${(res.retrySuccessRate * 100).toFixed(1)}%`;
        }
      },
      bridgePages: [
        {
          id: "bridge-4",
          kicker: "Causal Infilling",
          title: "Causal Autoregression Without Architectural Hacks",
          body: "Step 3 showed that a fixed causal transformer can adapt purely through prompt arrangement. Code editors face a similar challenge: a developer types inside the middle of an existing file, yet causal decoder models only look leftward. Switching to bidirectional encoder masks during infilling breaks KV-cache reuse and hurts standard left-to-right fluency.\n\n**Fill-in-the-Middle (FIM)** avoids every architectural hack by randomly shuffling a fraction of training files into `<PRE> p <SUF> s <MID> m` using three sentinel tokens. Because suffix `s` now appears *earlier* in the sequence than middle `m`, ordinary causal attention reads both sides for free, lifting single-shot pass rates from `36%` to `62%`. Pairing that stronger base model with sandboxed unit-test retries compounds reliability as $1 - (1 - p)^R$.",
          callout: "Sentinel token rearrangement plus sandboxed unit-test verification delivers reliable code infilling without changing the causal mask."
        }
      ],
      formalization: {
        label: "Execution Retry Pass Probability",
        formula: "\\text{Pass@}R = 1 - (1 - p_{\\text{base}})^R",
        citations: ["bavarian2022fim"]
      },
      microCheck: {
        question: "How does Prefix-Suffix-Middle (PSM) Fill-in-the-Middle allow a strictly causal decoder transformer to use code lines written below the cursor?",
        options: [
          "By deleting the upper-triangular causal attention mask during code editing.",
          "By running the transformer layers in reverse order from top to bottom.",
          "By splitting all suffix lines into unmerged raw UTF-8 bytes.",
          "By placing the suffix tokens before the <MID> sentinel so causal attention can read both prefix and suffix leftward while generating the middle."
        ],
        correctIndex: 3,
        hint: "Remember the single rule of causal attention: a generated token can read anything placed to its left.",
        explanation: "Ordering the stream as `<PRE> p <SUF> s <MID> m` puts both prefix `p` and suffix `s` at smaller sequence indices than the generated middle tokens `m`, keeping exact causal masking intact."
      }
    }
  ],

  masteryQuiz: [
    {
      id: "quiz-1",
      title: "Minimum Depth for Induction",
      question: "A 1-layer causal transformer sees random unseen tokens [A, B, C, D, A] and tries to predict the next token. Why does reliable pattern completion require at least two stacked attention layers?",
      options: [
        "Layer 1 (Previous-Token Head) must copy A's identity into B's residual key slot so Layer 2 (Induction Head) can match query A onto B and retrieve B's value.",
        "Single-layer transformers cannot apply softmax normalization over attention logits.",
        "Two layers are required purely to double the BPE vocabulary embedding size.",
        "Causal masking blocks token 0 from ever serving as a key in layer one."
      ],
      correctIndex: 0,
      hint: "Separate finding where A occurred from retrieving the successor sitting one index to its right.",
      explanation: "In Layer 1, position `1` carries only `B`'s embedding, so query `A` cannot match it. K-composition copies predecessor `A` onto position `1` in Layer 1, allowing Layer 2 to match query `A` directly onto position `1` and emit `B`."
    },
    {
      id: "quiz-2",
      title: "Phase Transition & ICL",
      question: "Why does in-context learning performance often jump abruptly during a narrow pretraining phase transition rather than improving linearly from step zero?",
      options: [
        "Model weights automatically freeze permanently once the transition begins.",
        "Previous-Token and Induction Heads depend on each other through coupled bilinear gradients, so ICL loss plunges suddenly once both heads lock into alignment.",
        "The context window shrinks back to the first four tokens at the transition.",
        "BPE subwords split back into single bytes once head sharpness increases."
      ],
      correctIndex: 1,
      hint: "Think about how Layer-2's gradient signal depends on whether Layer-1 is already routing predecessors cleanly.",
      explanation: "Because K-composition multiplies Layer-1 routing against Layer-2 matching, neither head gets full reward until both begin sharpening together; once aligned past the knee, late-context copying turns on abruptly and drops ICL loss."
    },
    {
      id: "quiz-3",
      title: "Implicit ICL Optimization",
      question: "You prompt a frozen LLM with k input-output regression examples, but 20% of the prompt labels contain measurement errors. How does test MSE behave as k grows compared to clean prompts?",
      options: [
        "Clean prompts raise MSE above the zero-shot baseline because weights are frozen.",
        "Noisy labels have zero impact because self-attention ignores prompt target values y_i.",
        "Clean prompts drive MSE smoothly down toward the Bayesian Ridge optimum, whereas corrupted prompt labels leave an elevated irreducible error floor.",
        "Implicit gradient descent automatically runs AdamW backpropagation to overwrite model weights."
      ],
      correctIndex: 2,
      hint: "Compare the blue Ridge and orange Implicit GD bars against the red Noisy-Label Floor bar.",
      explanation: "Clean few-shot examples condition the implicit covariance matrix $X_k^T X_k$ and drive test MSE toward Ridge optimality, whereas corrupted labels inject permanent target variance into the forward-pass estimator."
    },
    {
      id: "quiz-4",
      title: "PSM Token Ordering",
      question: "In Fill-in-the-Middle code generation formatted as `<PRE> p <SUF> s <MID> m`, why must the middle tokens `m` be positioned last in the sequence?",
      options: [
        "So the compiler ignores the suffix block when executing unit tests.",
        "So BPE tokenization merges only the prefix while leaving the suffix as raw bytes.",
        "So the GPU KV cache can discard the prefix before decoding begins.",
        "So strictly causal self-attention generating `m` can attend leftward to both prefix `p` and suffix `s`."
      ],
      correctIndex: 3,
      hint: "Ask which tokens lie to the left of `<MID>` under an upper-triangular causal attention mask.",
      explanation: "Causal decoders only attend to earlier indices. Placing `<PRE> p` and `<SUF> s` ahead of `<MID>` exposes both upstream definitions and trailing return statements to every generated middle token."
    },
    {
      id: "quiz-5",
      title: "FIM + Execution Retry Compounding",
      question: "Switching a coding assistant from L2R (36% single-shot pass) to PSM FIM (62% single-shot pass) and allowing 4 independent unit-test retries lifts Pass@4 from 83.2% to 97.9%. Why is the gain so dramatic?",
      options: [
        "Execution retries permanently fine-tune the model's weights after each failed test.",
        "FIM raises single-shot pass probability p via suffix visibility, and independent retries shrink overall failure probability exponentially as (1 - p)^R.",
        "Unit tests switch the transformer from causal masking to bidirectional masking on retry two.",
        "Retries shorten context length by deleting the prefix and suffix."
      ],
      correctIndex: 1,
      hint: "Compare $(1 - 0.36)^4 = 0.168$ against $(1 - 0.62)^4 = 0.021$.",
      explanation: "Because independent retry failure decays exponentially as $(1 - p_{\\text{base}})^R$, lifting single-shot accuracy from `36%` to `62%` cuts 4-try failure probability by `8x` (from `16.8%` down to `2.1%`)."
    }
  ],

  diveDeeper: [
    {
      id: "dd-intro-1",
      slideId: "intro-1",
      title: "Transformer Circuits and the Residual Stream View",
      category: "architecture",
      markdown: "Olsson et al. [@olsson2022induction] analyze transformers [@vaswani2017attention] through the **residual stream** view: every attention head $h$ reads from a low-rank projection of the shared residual vector $x^{(l)}$ via $W_Q, W_K, W_V$ and writes back additively via $W_O$. Separating the query-key (**QK**) circuit $W_Q^\\top W_K$ (which decides *where* to attend) from the output-value (**OV**) circuit $W_O W_V$ (which decides *what* to copy) makes multi-layer composition algebraically transparent.",
      formula: "x^{(l+1)} = x^{(l)} + \\sum_{h} \\underbrace{W_O^h W_V^h}_{\\text{OV circuit}} X^{(l)} \\operatorname{softmax}\\!\\left(\\frac{(W_Q^h x^{(l)})^\\top W_K^h X^{(l)}}{\\sqrt{d_h}}\\right)",
      citations: ["olsson2022induction", "vaswani2017attention"]
    },
    {
      id: "dd-intro-2",
      slideId: "intro-2",
      title: "Why Depth Two Is Necessary and Sufficient for General Induction",
      category: "theory",
      markdown: "In a 1-layer causal transformer [@vaswani2017attention], token $j$'s key depends solely on its own token and position embedding $e(t_j) + p_j$. On random novel pairs `[A, B, ..., A]`, the QK circuit cannot align $q(A)$ with $k(B)$ because $A$ and $B$ share no statistical prior. Adding a second layer enables **K-composition** [@olsson2022induction]: Layer 1 computes an offset-by-one shift $h_j^{(1)} = x_j + W_{OV}^{(1)} x_{j-1}$, writing $t_{j-1}$ into an orthogonal subspace that Layer 2's $W_K^{(2)}$ reads to match $q_T = W_Q^{(2)} x_T$ directly against position $j$.",
      formula: "(W_Q^{(2)} x_T)^\\top \\big(W_K^{(2)} W_{OV}^{(1)} x_{j-1}\\big) \\gg 0 \\iff t_{j-1} = t_T \\implies \\text{emit } W_{OV}^{(2)} x_j",
      citations: ["olsson2022induction", "vaswani2017attention"]
    },
    {
      id: "dd-intro-3",
      slideId: "intro-3",
      title: "Linear Attention as One-Step Implicit Gradient Descent",
      category: "theory",
      markdown: "Pack $k$ prompt demonstrations $(x_i, y_i)$ and test query $(x_{\\text{test}}, 0)$ into token columns $Z_0 = [x_1, \\dots, x_k, x_{\\text{test}};\\; y_1, \\dots, y_k, 0]$. A single linear self-attention layer with block-sparse $W_K^\\top W_Q$ matching the $x$-rows and $W_O W_V$ reading the $y$-rows updates the bottom-right query slot by $\\Delta \\hat{y} = \\frac{\\eta}{k} \\sum_{i=1}^k y_i (x_i^\\top x_{\\text{test}})$, which equals the exact prediction shift after one step of gradient descent from $w_0 = 0$ on squared error $\\frac{1}{2k}\\sum_i (w^\\top x_i - y_i)^2$ [@olsson2022induction; @kaplan2020scaling].",
      formula: "\\hat{y}_{\\text{test}}^{(t+1)} = \\hat{y}_{\\text{test}}^{(t)} - \\frac{\\eta}{k} \\sum_{i=1}^{k} \\left(w^{(t)\\top} x_i - y_i\\right) x_i^\\top x_{\\text{test}}",
      citations: ["olsson2022induction", "kaplan2020scaling"]
    },
    {
      id: "dd-intro-4",
      slideId: "intro-4",
      title: "PSM vs SPM Fill-in-the-Middle and The FIM-for-Free Property",
      category: "systems",
      markdown: "Bavarian et al. [@bavarian2022fim] tested two causal FIM orderings: **PSM** (`<PRE> p <SUF> s <MID> m`) and **SPM** (`<SUF> s <PRE> p <MID> m`). Remarkably, applying FIM transformations to `50%` to `90%` of training documents at the character level produces virtually zero degradation in standard left-to-right perplexity (**FIM-for-free**), because predicting the middle span still demands the exact same underlying code syntax and semantics. SPM is also favored in IDE serving when a prefix changes on every keystroke while the trailing suffix stays cached.",
      formula: "p_{\\text{PSM}}(m \\mid p, s) = \\prod_{t=1}^{|m|} p\\left(m_t \\mid \\langle\\text{PRE}\\rangle, p, \\langle\\text{SUF}\\rangle, s, \\langle\\text{MID}\\rangle, m_{<t}\\right)",
      citations: ["bavarian2022fim"]
    },
    {
      id: "dd-bridge-1",
      slideId: "bridge-1",
      title: "Q-, K-, and V-Composition Taxonomy in Residual Subspaces",
      category: "theory",
      markdown: "Within the transformer circuits framework [@olsson2022induction; @elhage2022superposition], any Layer-2 head can compose with a Layer-1 head along three distinct paths: **Q-composition** (Layer 1 alters Layer 2's query), **K-composition** (Layer 1 alters Layer 2's key, as in induction heads), and **V-composition** (Layer 1 alters Layer 2's copied value). Because residual streams have high dimension $d_{\\text{model}}$, heads communicate cleanly via nearly orthogonal subspaces without overwriting original token embeddings.",
      formula: "\\text{K-Comp}(h_1, h_2) = \\frac{\\|W_K^{(2)} W_{OV}^{(1)}\\|_F}{\\|W_K^{(2)}\\|_F \\, \\|W_{OV}^{(1)}\\|_F}",
      citations: ["olsson2022induction", "elhage2022superposition"]
    },
    {
      id: "dd-step-1",
      slideId: "step-1",
      title: "Attention Entropy Collapse and Fuzzy Induction Generalization",
      category: "theory",
      markdown: "Shannon entropy $H_i = -\\sum_{j \\le i} \\alpha_{ij} \\ln \\alpha_{ij}$ quantifies how sharply an attention head routes information. For $T = 5$ causal tokens, uniform attention has maximum entropy $\\ln 5 \\approx 1.61$ nats (`1.58` at sharpness `1.0`). As sharpness climbs past `6.0`, entropy collapses toward zero and exact copying locks on. In larger models, Olsson et al. [@olsson2022induction] observed **fuzzy induction heads** that match semantically similar tokens (`A'` close to `A`) and emit analogous continuations (`B'`), powering translation and few-shot reasoning.",
      formula: "H(\\alpha_T) = -\\sum_{j=0}^{T-1} \\alpha_{T,j} \\ln \\alpha_{T,j} \\xrightarrow{\\beta \\to \\infty} 0",
      citations: ["olsson2022induction"]
    },
    {
      id: "dd-bridge-2",
      slideId: "bridge-2",
      title: "Bilinear Saddle Dynamics Behind Pretraining Phase Transitions",
      category: "theory",
      markdown: "Why does the induction phase transition appear as a sharp cliff rather than gradual decay? Let $s_1$ measure Layer-1's previous-token alignment and $s_2$ measure Layer-2's induction alignment. Because the copied signal scales bilinearly with the product $s_1 s_2$, gradients behave like $\\dot{s}_1 \\propto s_2$ and $\\dot{s}_2 \\propto s_1$, creating a saddle point near $(0, 0)$ followed by exponential escape once symmetry breaks [@olsson2022induction]. Macroscopic scaling laws [@kaplan2020scaling] look smooth precisely because they average over thousands of such microscopic circuit transitions.",
      formula: "\\frac{d s_1}{dt} \\propto s_2 \\, \\sigma'(s_1 s_2), \\qquad \\frac{d s_2}{dt} \\propto s_1 \\, \\sigma'(s_1 s_2)",
      citations: ["olsson2022induction", "kaplan2020scaling"]
    },
    {
      id: "dd-step-2",
      slideId: "step-2",
      title: "Ablation Proof of Induction Heads Driving ICL Loss",
      category: "architecture",
      markdown: "To prove that induction heads *cause* in-context learning rather than merely correlating with pretraining time, Olsson et al. [@olsson2022induction] performed targeted **head ablation** and shifted the residual architecture (removing attention-only constraints or shuffling token order). Knocking out the handful of identified induction heads after the phase transition immediately erases almost all late-context ICL loss improvement while leaving early-token bigram prediction intact, confirming their causal role in few-shot adaptation.",
      formula: "\\text{ICL Score} = \\mathcal{L}_{\\text{tok } 500} - \\mathcal{L}_{\\text{tok } 50} \\ll 0 \\quad \\text{(reverses toward } 0 \\text{ upon induction ablation)}",
      citations: ["olsson2022induction"]
    },
    {
      id: "dd-bridge-3",
      slideId: "bridge-3",
      title: "Bayesian Ridge Conditioning and Preconditioned Multi-Layer ICL",
      category: "theory",
      markdown: "Stacking $L$ attention layers executes $L$ successive steps of **preconditioned gradient descent** in context, where the learned QK projection matrix acts as a data-adapted preconditioner approximating $(X_k^\\top X_k + \\lambda I)^{-1}$. When prompt demonstration count $k$ is smaller than input dimension $d$, the raw sample covariance $X_k^\\top X_k$ is rank-deficient; implicit prior regularization $\\lambda I$ selects the minimum-norm Ridge solution and prevents test predictions from exploding under finite-sample collinearity [@kaplan2020scaling; @olsson2022induction].",
      formula: "\\mathbb{E}\\!\\left[\\|\\hat{w}_{\\text{Ridge}} - w^*\\|_2^2\\right] = \\underbrace{\\lambda^2 w^{*\\top} (\\Sigma_k + \\lambda I)^{-2} w^*}_{\\text{bias}^2} + \\underbrace{\\sigma_\\varepsilon^2 \\operatorname{tr}\\!\\left((\\Sigma_k + \\lambda I)^{-2} \\Sigma_k\\right)}_{\\text{variance}}",
      citations: ["kaplan2020scaling", "olsson2022induction"]
    },
    {
      id: "dd-step-3",
      slideId: "step-3",
      title: "Task Recognition vs Task Learning and Label-Noise Floors",
      category: "architecture",
      markdown: "Empirical ICL studies distinguish two regimes: **task recognition** (where prompt format merely retrieves a pretrained skill, tolerating some label swaps) and **task learning** (where the model must genuinely fit a novel mapping from $(x_i, y_i)$ pairs, as in our regression curve) [@olsson2022induction; @kaplan2020scaling]. In task learning, additive label noise $\\varepsilon_i \\sim \\mathcal{N}(0, \\sigma_\\varepsilon^2)$ sets a Bayes-optimal irreducible MSE floor $\\sigma_\\varepsilon^2$ (`+0.28` in our chart), proving why cleaning noisy demonstrations often beats simply adding more shots.",
      formula: "\\text{MSE}_{\\text{noisy}}(k) = \\text{MSE}_{\\text{clean}}(k) + \\sigma_\\varepsilon^2 \\left(1 + \\frac{d_{\\text{eff}}}{k}\\right)",
      citations: ["olsson2022induction", "kaplan2020scaling"]
    },
    {
      id: "dd-bridge-4",
      slideId: "bridge-4",
      title: "Token-Boundary Healing and Character-Level FIM Splitting",
      category: "systems",
      markdown: "A subtle systems bug arises when FIM splits a file in the middle of a multi-character BPE token [@sennrich2016bpe; @bavarian2022fim]. If you split strictly on pre-tokenized boundaries during training, the model fails at inference time whenever a user's cursor sits halfway through an identifier (creating partial subword fragments at the boundary of `<PRE>` and `<SUF>`). Production code models therefore split training documents at the *character* level before running BPE tokenization on each piece independently, teaching the model to stitch partial tokens smoothly.",
      formula: "\\text{Encode}_{\\text{FIM}}(s) = \\langle\\text{PRE}\\rangle \\, \\operatorname{BPE}(p) \\, \\langle\\text{SUF}\\rangle \\, \\operatorname{BPE}(u) \\, \\langle\\text{MID}\\rangle \\, \\operatorname{BPE}(m)",
      citations: ["bavarian2022fim", "sennrich2016bpe"]
    },
    {
      id: "dd-step-4",
      slideId: "step-4",
      title: "Execution-Guided Test-Time Compute and Correlated Retry Limits",
      category: "systems",
      markdown: "When a sandboxed compiler or unit-test suite provides an exact binary verifier, drawing $R$ independent completions turns test-time compute into exponential error suppression: $\\text{Pass@}R = 1 - (1 - p_{\\text{base}})^R$ [@bavarian2022fim; @snell2024ttc]. In practice, however, repeated samples from the same model share correlated blind spots when temperature is too low; combining FIM context visibility (raising $p_{\\text{base}}$ from `0.36` to `0.62`) with execution-error feedback (feeding tracebacks back into the next retry prompt) breaks sample correlation and approaches `100%` reliability faster than blind resampling.",
      formula: "P(\\text{Fail all } R) = (1 - p_{\\text{base}})^R \\quad (\\text{independent}) \\;\\le\\; \\mathbb{E}_{\\theta}[(1 - p_\\theta)^R] \\quad (\\text{correlated})",
      citations: ["bavarian2022fim", "snell2024ttc"]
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
      const isCompact = left.w < 360 || left.h < 165 || right.h < 165;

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
      const isCompact = left.w < 360 || left.h < 165 || right.h < 165;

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

      const maxMse = 2.5;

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
      if (sim.iclShotsK > 1 && curPx - plotX > 28) {
        ctx.textAlign = "left";
        ctx.fillText("k=1", plotX, baseY + 4);
      }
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
        const barW = b.val <= 1e-6 ? 0 : clamp(b.val / maxMse, 0, 1) * rw;
        ctx.fillRect(rx, barY, barW, barH);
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
      const isCompact = left.w < 360 || left.h < 165 || right.h < 165;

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

      if (infoY + 34 <= left.y + left.h) {
        ctx.fillStyle = PALETTE.sub;
        ctx.font = left.w < 380 ? "8.5px sans-serif" : "9.5px sans-serif";
        ctx.textAlign = "left";
        ctx.textBaseline = "top";
        const caption =
          left.w < 380
            ? sim.fimEnabled
              ? "FIM: <MID> reads both <PRE> and <SUF>."
              : "L2R mask blocks <MID> from suffix."
            : sim.fimEnabled
            ? "Causal mask preserved: <MID> attends left to both <PRE> and <SUF>."
            : "Causal mask blocks <MID> from inspecting trailing return statements.";
        ctx.fillText(caption, rx, infoY + 18, rw);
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
