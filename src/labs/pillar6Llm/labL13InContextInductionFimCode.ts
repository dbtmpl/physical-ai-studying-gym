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
      id: "intro-0-overview",
      kicker: "Big Picture",
      title: "Overview: ICL, Induction & FIM Code",
      body: "One of the biggest surprises in modern AI is that a completely frozen language model can learn brand-new tasks straight from a few examples typed into its prompt, with zero gradient updates to its weights. In this lab, you will look inside that magic: how two chained attention heads form an **induction circuit**, how forward-pass attention mimics gradient descent on few-shot regression, and how **Fill-in-the-Middle (FIM)** lets causal code models read below the cursor.",
      callout: "Inspect two-layer Previous-Token to Induction Head attention circuits, the pretraining phase transition, k-shot implicit gradient descent in-context learning, and Fill-in-the-Middle code infilling.",
      camera: { scale: 1.03 }
    },
    {
      id: "intro-1",
      kicker: "In-Context Learning Puzzle",
      title: "Zero Weight Updates, Yet New Tasks Emerge Inside the Prompt",
      body: "Picture handing a stranger three examples of a made-up cipher on a napkin and watching them decode a fourth message instantly, without rewiring a single synapse. Frozen transformers pull off that exact feat through **In-Context Learning (ICL)**, routing query $q_T$ against composed keys $k_j^{(2)}$ via $\\operatorname{softmax}(\\beta\\, q_T^\\top k_j^{(2)})$.\n\nOn the left panel, two 5x5 causal grids read `[A, B, C, D, A]` (gray upper-right cells are causally masked). Blue **L1 Prev-Token** shifts each predecessor one step forward, feeding purple **L2 Induction** so final row `A` locks brightly onto the orange-bordered `B` cell (`97.2%` probability). On the right, solid blue **Induction Score** and dashed orange **ICL Loss** show how abruptly this copying circuit switches on with sharpness $\\beta$. Next, we see why one attention layer can never solve this alone.",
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
      body: "Slide 1 showed a two-layer circuit predicting `B` from `[A, B, C, D, A]` with `97.2%` confidence. Why does any single causal attention layer stall below `20%` on unseen random symbols? Stand at position `4` (the second `A`). Query $q_4$ knows it is looking for `A`, so it can match position `0` (the first `A`). Yet the answer `B` lives one step later at position `1`, which initially stores only `B`'s embedding and carries no record that `A` came right before it!\n\nHow do two layers bridge that one-step gap? Layer 1 (a **Previous-Token Head**) copies predecessor `A` into position `1`'s residual stream. Layer 2 then builds a shifted key $k_j^{(2)} = W_K^{(2)}(x_j + \\text{Attn}^{(1)}(x_j, x_{j-1}))$, a wiring pattern called **Key-Composition (K-composition)**, so query `A` matches position `1` directly and copies `B`.\n\nGut-check the sharpness knob $\\beta$. At low sharpness $\\beta = 1.0$, both grids smear out (`30.3%` target probability, Shannon **entropy** $H = -\\sum_j \\alpha_j \\ln \\alpha_j = 1.58$ nats, near uniform $\\ln 5 \\approx 1.61$), compared to `97.2%` at `5.0` and `100.0%` past `9.0`. Next, we see how attention solves continuous linear regression in context.",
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
      body: "Slides 1 and 2 explained discrete symbol copying; amazingly, multi-layer transformers also learn continuous functions from prompt examples with frozen weights. Given $k$ pairs $(x_i, y_i)$ and a test query $x_{\\text{test}}$, linearized self-attention computes $\\sum_i (x_{\\text{test}}^\\top x_i) y_i$, matching the exact algebra of **implicit gradient descent** steps inside a single forward pass.\n\nOn the left panel, test mean squared error (MSE) plunges as demonstration count $k$ grows from `1` to `16`. Orange **Impl GD** closely tracks the solid blue closed-form **Ridge regression** optimum $\\hat{w}_{\\text{Ridge}} = (X_k^\\top X_k + \\lambda I)^{-1} X_k^\\top y_k$. Quick gut check: when $k$ is small, $\\lambda I$ keeps the matrix invertible; as $k$ grows, clean pairs condition $X_k^\\top X_k$ and drive error near zero (the tiny gap between orange and blue is a layer-depth approximation artifact).\n\nOn the right bars, compare both clean curves against the red **Noisy-Label Floor** (`+0.28`): mislabeled prompt examples inject irreducible data noise that extra forward steps cannot erase. Next, we see how token ordering lets causal coders read lines below the cursor.",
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
      body: "Slides 1 through 3 studied causal transformers reading strictly leftward across prompts. Real software editing, however, places your cursor in the middle of an existing function with code both above and below. Standard left-to-right (**L2R**) masking blinds the model to trailing lines (`48%` context accuracy, `36%` single-shot pass rate), forcing blind guesses of variable names and return types.\n\nHow do you let a strictly causal decoder see below the cursor without breaking its attention mask or KV cache? **Fill-in-the-Middle (FIM)** rearranges the prompt into **Prefix-Suffix-Middle (PSM)** order: `<PRE> p <SUF> s <MID> m`. Because the green suffix (`return y`) now sits *to the left* of the purple middle (`y = x * 2`) on the left blocks, ordinary causal attention reads both sides for free (`91%` accuracy, `62%` single-shot pass).\n\nOn the right, pairing FIM with sandboxed unit-test **Execution Retries** cuts failure exponentially as $\\text{Pass@}R = 1 - (1 - p_{\\text{base}})^R$. Gut check: at `R = 4`, FIM hits `97.9%` versus `83.2%` for dashed amber L2R. This unites [Lab L.1](#lab=transformer-attention-rope-gqa-modern-decoder) and [Lab L.11](#lab=superposition-sparse-autoencoders-mechanistic-interp); next, you take the controls.",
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
      body: "We begin in the **Induction Circuit** view on `[A, B, C, D, A]` at low sharpness (`1.0`). Because attention weights smear across earlier tokens in both 5x5 grids, Layer-2 entropy starts high (`1.58` nats) and the orange-bordered target `B` cell holds only `30.3%` probability.\n\nA student inspects this `30.3%` readout and argues that a two-layer causal transformer cannot reliably complete `[A, B, C, D, A] -> B` unless we add a third attention layer or remove the upper-triangular causal mask. Test that claim directly: keeping the exact same two-layer causal circuit, find a regime where Layer 2 locks onto target `B` with at least `99%` confidence.",
      tryPrompt: "Falsify the student's claim by bringing the two-layer causal induction circuit into a regime where Layer 2 predicts target `B` with at least `99%` probability.",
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
      whyExplanation: "You just refuted the three-layer claim by bringing two-layer **K-composition** online. A 1-layer model stalls below `20%` because position `1` holds only `B`'s embedding, whereas two causal layers are both necessary and sufficient: focusing Layer 1 copies predecessor `A` cleanly into position `1`'s residual stream, enabling Layer 2's query `A` to match position `1` directly and emit `B` at `99.0%+` confidence (`sharpness >= 6.0`). The honest tradeoff is generalization versus verbatim precision: hyper-sharp induction heads copy exact repeats cleanly, whereas real-world few-shot analogy often requires moderately softer **fuzzy induction heads** that match semantically similar tokens.",
      goal: {
        prompt: "Bring the coupled two-layer causal circuit into a regime where Layer 2 predicts target `B` with at least `99%` confidence.",
        hint: "In $\\operatorname{softmax}(\\beta\\, q^\\top k)$, how does changing head focus $\\beta$ sharpen Layer 1's off-diagonal predecessor shift and concentrate Layer 2's match onto the shifted `B` key?",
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
          body: "Before testing the circuit, let us name the exact wiring pattern connecting Layer 1 to Layer 2. Because every transformer layer reads from and writes to a shared **residual stream** (a running vector sum at each token position), one attention head can pass a private message downstream to a later head. When Layer 1's output feeds into Layer 2's *key* projection matrix, mechanistic interpretability calls it **Key-Composition (K-composition)**.\n\nSpecifically, Layer 1 (the Previous-Token Head) copies token $t - 1$ into an unused subspace at position $t$ without overwriting token $t$'s own identity. Layer 2 reads that copied subspace as its search key, turning the final query `A` into a general associative memory lookup that fetches whatever arbitrary unseen token followed `A` earlier in the prompt. Next, you will test whether two causal layers suffice for `99%+` copying.",
          callout: "K-composition uses the residual stream as a shared message bus to turn two simple heads into a general pattern copier."
        }
      ],
      formalization: {
        label: "Two-Layer K-Composition",
        formula: "k_j^{(2)} = W_K^{(2)} \\left( x_j + \\text{Attn}^{(1)}(x_j, x_{j-1}) \\right)",
        citations: ["olsson2022induction"]
      },
      microCheck: {
        question: "Why does any 1-layer causal transformer fail to reliably copy unseen random pairs `[A, B, C, D, A] -> B` even if you make its single attention layer infinitely sharp ($\\beta \\to \\infty$)?",
        options: [
          "Because softmax splits probability equally across all five tokens whenever depth equals one.",
          "Because before any prior attention layer runs, position `1` stores only `B`'s embedding (not `A`), so query `A` at position `4` can match `A` at position `0` but cannot identify `B` as `A`'s successor.",
          "Because causal masking prevents position `4` from attending leftward to positions `0` and `1`.",
          "Because a 1-layer transformer lacks the output-value (OV) projection needed to write tokens to the residual stream."
        ],
        correctIndex: 1,
        hint: "Before Layer 1 runs, what information lives inside the key vector at position `1` (`B`), and can it tell query `A` at position `4` that `A` immediately preceded it?",
        explanation: "Without a preceding Previous-Token Head, position `1` carries only `B`'s own embedding and position, sharing no statistical cue with an arbitrary unseen token `A`. Increasing sharpness $\\beta$ in Layer 1 only locks query `A` onto position `0` (`A` itself), never onto its successor `B`."
      }
    },
    {
      id: "step-2",
      title: "Pretraining Phase Transition Knee",
      body: "Step 1 verified that two causal layers suffice for `99%` copying; now inspect the right panel plotting **Induction Score** (solid blue) and normalized **ICL Loss** (dashed orange) across circuit sharpness. Starting partway up the ramp (`60.0%` target probability, entropy `1.22` nats), the purple operating dot sits mid-transition while the circuit still hedges noticeably across earlier distractors.\n\nAn analyst inspects this `60.0%` baseline and claims that because softmax assigns strictly positive weight to every unmasked token, attention entropy on `[A, B, C, D, A]` can never drop below `0.50` nats. Falsify that claim by crossing the S-shaped phase-transition knee into the saturation plateau where induction score reaches `100%` and attention entropy collapses to `0.00`.",
      tryPrompt: "Falsify the hedging claim by locating the post-transition regime where induction copy probability locks at `100%` and attention entropy collapses to `0.00`.",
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
      whyExplanation: "You just traversed the coupled bilinear feedback loop behind induction emergence. Because Layer 2's match quality multiplies directly against Layer 1's previous-token shift quality ($s_1 s_2$), weak alignment in either head starves the other of gradient signal near the origin, creating a saddle plateau followed by an abrupt S-shaped cliff once symmetry breaks. Past the knee (`sharpness >= 9.0`), softmax concentrates `100.0%` weight onto position `1` (`H = 0.00` nats) and drives ICL loss to zero. The honest tradeoff: once softmax saturates completely ($\\alpha_j \\to 1$), its local gradient $\\alpha_j(1 - \\alpha_j)$ vanishes, making an over-saturated head rigid and slow to rewire during downstream fine-tuning.",
      goal: {
        prompt: "Cross the phase-transition knee completely so induction copy probability locks at `100%` and attention entropy collapses to `0.00`.",
        hint: "Along the S-shaped blue transition curve, in which region does softmax concentrate virtually all probability onto a single key so $-\\sum_j \\alpha_j \\ln \\alpha_j \\to 0$?",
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
          body: "Step 1 showed how K-composition works once both heads are sharp, yet pretraining starts from random weights. How does gradient descent discover a two-layer circuit where neither head is useful alone? Monitoring pretraining runs reveals a striking phenomenon: instead of rising steadily from step zero, the **in-context learning score** (loss late in a long document minus loss near the start) stays flat for millions of tokens, then plunges abruptly in a narrow training window.\n\nThat sudden capability jump is not magic: it marks the exact moment Layer-1 Previous-Token Heads and Layer-2 Induction Heads reinforce each other through their coupled bilinear gradients and lock into alignment inside the residual stream. Once crystallized, the same copying circuit generalizes instantaneously to arbitrary novel symbols. Next, you will explore the post-transition saturation plateau.",
          callout: "Sudden capability jumps during pretraining often mark coupled multi-layer circuits locking together."
        }
      ],
      formalization: {
        label: "Induction Copy Probability",
        formula: "P(B \\mid A, B, \\dots, A) = \\sum_{j : t_j = B} \\text{softmax}\\left(\\beta \\, q_T^\\top k_j^{(2)}\\right)",
        citations: ["olsson2022induction"]
      },
      microCheck: {
        question: "During pretraining, researchers measure the **ICL score** as $\\mathcal{L}_{\\text{tok } 500} - \\mathcal{L}_{\\text{tok } 50}$ and observe a sharp downward cliff in a narrow window of steps. Why does loss at token `500` plunge so much faster than loss at token `50` when induction heads form?",
        options: [
          "Because learning-rate warmup always terminates at that exact step, lowering all losses equally at tokens `50` and `500`.",
          "Because rotary position embeddings disable attention before token `50` until the phase transition completes.",
          "Because token `500` has `10x` more preceding context to match repeated patterns against, so once Layer-1 Previous-Token and Layer-2 Induction Heads co-crystallize, late-context prediction improves abruptly.",
          "Because loss at token `50` rises sharply while loss at token `500` stays constant."
        ],
        correctIndex: 2,
        hint: "Why has a repeated pattern `[A][B]...[A]` occurred far more often earlier in a document by token `500` than by token `50`?",
        explanation: "Early tokens like position `50` have little prior context to copy from and rely mostly on static bigram/n-gram statistics. Late tokens like position `500` have rich prior context, so the moment coupled Layer-1/Layer-2 induction circuits crystallize, late-token loss plunges sharply relative to early-token loss."
      }
    },
    {
      id: "step-3",
      title: "Few-Shot ICL Loss vs Demonstrations, Noise & Order",
      body: "Steps 1 and 2 explained discrete symbol copying; now switch to **ICL Regression**, where the left curves and right bars track blue exact **Ridge** MSE, orange **Implicit GD** MSE, and dashed red **Noisy-Label Floor** (`+0.28`) across `k = 1..16` prompt pairs $(x_i, y_i)$. Starting at `k = 2`, both blue Ridge (`2.000`) and orange Implicit GD (`1.978`) suffer huge estimation error.\n\nA skeptic argues two things: first, because a frozen transformer never runs backpropagation, no number of prompt demonstrations can push test MSE down near zero (`<= 0.006`); second, if extra demonstrations *do* lower error, they should erase the red noisy-label curve to zero too. Test both claims on the live curves by finding a demonstration regime where exact Ridge MSE collapses to `0.006` or below while inspecting the red floor.",
      tryPrompt: "Test both skeptic claims in ICL Regression view: locate a demonstration regime where exact Ridge MSE collapses to `0.006` or below and check whether the red noisy floor vanishes.",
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
      whyExplanation: "You just refuted the frozen-weights claim while validating the irreducible noise floor. Inside linearized attention, dot products between test query $x_{\\text{test}}$ and prompt keys $x_i$ weight target values $y_i$ into exact forward-pass gradient steps on squared error. Providing `k >= 10` clean pairs conditions the implicit covariance $X_k^\\top X_k$ and drops Ridge MSE from `2.000` down to `0.006` (with Implicit GD tracking closely), whereas corrupted labels inject permanent real data variance (`+0.28`) that extra shots cannot erase. The honest engineering tradeoff: unlike offline fine-tuning, few-shot prompt examples consume context window and quadratic $O(L^2)$ attention FLOPs on every single query.",
      goal: {
        prompt: "Locate a clean few-shot demonstration regime in ICL Regression view where exact Ridge MSE collapses to `0.006` or below.",
        hint: "When demonstration count $k$ is smaller than the task's effective dimension, $X_k^\\top X_k$ is under-determined; how does changing the number of clean $(x_i, y_i)$ pairs condition that implicit covariance matrix?",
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
          body: "Step 2 unlocked discrete copying; now we ask why prompt curation matters so much for few-shot demonstrations. In the closed-form **Bayesian Ridge** estimator $(X_k^\\top X_k + \\lambda I)^{-1} X_k^\\top y_k$, adding $\\lambda I$ keeps the sample **covariance matrix** invertible and numerically stable when demonstration count $k$ is small.\n\nUnlike shuffled gradient descent over thousands of epochs, in-context implicit optimization runs inside a handful of layers over a short ordered prompt. Mislabeled examples inject a permanent real noise floor (red dashed curve) that extra clean examples cannot fully erase, and poorly chosen examples placed near the end of a prompt can pull the final implicit attention update off target. Next, you will test how clean demonstration count conditions test MSE.",
          callout: "Clean, well-ordered demonstrations directly condition the transformer's implicit forward-pass optimizer."
        }
      ],
      formalization: {
        label: "In-Context Ridge Estimator",
        formula: "\\hat{w}_{\\text{Ridge}} = \\left(X_k^\\top X_k + \\lambda I\\right)^{-1} X_k^\\top y_k",
        citations: ["kaplan2020scaling", "olsson2022induction"]
      },
      microCheck: {
        question: "A frozen transformer is prompted with $k$ clean linear regression pairs $(x_i, y_i)$ and a test query $x_{\\text{test}}$. Why does its forward-pass test MSE track Bayesian Ridge closely as $k$ grows even though zero weight updates occur?",
        options: [
          "Because attention dot products $(x_{\\text{test}}^\\top x_i) y_i$ execute implicit preconditioned gradient steps over the prompt pairs inside forward activations, stabilizing as more clean pairs condition $X_k^\\top X_k$.",
          "Because softmax uniformly averages all prompt labels $y_i$ regardless of $x_{\\text{test}}$, reducing variance by $1/k$.",
          "Because the transformer already memorized every possible linear slope $w^*$ during pretraining and ignores $x_i$.",
          "Because increasing $k$ automatically lowers the model's weight decay penalty $\\lambda$ to zero."
        ],
        correctIndex: 0,
        hint: "In linearized attention, what algebraic operation does $\\Delta \\hat{y} = \\frac{\\eta}{k} \\sum_{i=1}^k y_i (x_i^\\top x_{\\text{test}})$ match from classical optimization?",
        explanation: "Packing $(x_i, y_i)$ into prompt tokens turns linearized self-attention into exact implicit gradient descent steps over the prompt's quadratic loss. Stacked layers act as multi-step preconditioned gradient descent, converging toward Bayesian Ridge as $k$ conditions $X_k^\\top X_k$."
      }
    },
    {
      id: "step-4",
      title: "Fill-in-the-Middle (FIM) Code & Execution Retries",
      body: "Step 3 showed how prompt structure steers a frozen forward pass; now enter **FIM Code**, starting in `L2R Only` mode with `1` retry. On the left diagram, the red `BLIND` box shows causal masking hiding trailing lines (`return y`), capping context accuracy at `48%` and single-shot pass rate at `36%`. On the right, dashed amber tracks L2R pass rate across retries alongside the solid active curve.\n\nAn IDE engineer tries to hit `Pass@R > 97.5%` under `L2R Only` (`p = 0.36`) within `4` unit-test retries, assuming retries alone can overcome missing suffix context. Notice that `1 - (1 - 0.36)^4` reaches only `83.2%`: test what combination of token ordering and sandboxed execution retries breaks `97.5%` overall pass probability while keeping exact causal masking intact.",
      tryPrompt: "Falsify the retries-alone assumption by finding an ordering and execution-retry configuration that clears `97.5%` overall `Pass@R` under exact causal masking.",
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
      whyExplanation: "You just combined prompt rearrangement with test-time verification to beat the `L2R` ceiling. Under an upper-triangular causal mask, moving suffix `s` ahead of `<MID>` (`<PRE> p <SUF> s <MID> m`) exposes trailing variable names and return signatures with zero architecture changes, lifting single-shot pass probability from `36%` to `62%`. Independent unit-test retries then cut failure probability exponentially as $(1 - 0.62)^4 = 2.1\\%$ (`97.9%` `Pass@4`, `8x` lower failure than `L2R`'s `16.8%`). The honest systems tradeoff: real retries can share correlated blind spots at low sampling temperature unless compiler tracebacks are fed back into the next attempt.",
      goal: {
        prompt: "Achieve over `97.5%` overall pass probability while exposing the trailing code suffix under exact causal masking.",
        hint: "Since causal attention only reads tokens at smaller sequence indices, how can token ordering expose suffix `s` before `<MID>` is generated, and how many retries $R$ satisfy $1 - (1 - p_{\\text{base}})^R > 0.975$?",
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
          body: "Step 3 showed that a fixed causal transformer can adapt purely through prompt arrangement. Code editors face a similar challenge: a developer types inside the middle of an existing file, yet causal decoder models only look leftward. Switching to bidirectional encoder masks during infilling breaks KV-cache reuse and hurts standard left-to-right fluency.\n\n**Fill-in-the-Middle (FIM)** avoids every architectural hack by randomly shuffling a fraction of training files into `<PRE> p <SUF> s <MID> m` using three sentinel tokens. Because suffix `s` now appears *earlier* in the sequence than middle `m`, ordinary causal attention reads both sides for free, lifting single-shot pass rates from `36%` to `62%`. Pairing that stronger base model with sandboxed unit-test retries compounds reliability as $1 - (1 - p)^R$. Next, you will test whether retries alone can substitute for suffix visibility.",
          callout: "Sentinel token rearrangement plus sandboxed unit-test verification delivers reliable code infilling without changing the causal mask."
        }
      ],
      formalization: {
        label: "Execution Retry Pass Probability",
        formula: "\\text{Pass@}R = 1 - (1 - p_{\\text{base}})^R",
        citations: ["bavarian2022fim"]
      },
      microCheck: {
        question: "How does Prefix-Suffix-Middle (PSM) Fill-in-the-Middle let a strictly causal decoder attend to trailing lines below the cursor without modifying its attention mask or breaking KV-cache reuse?",
        options: [
          "By temporarily disabling the upper-triangular causal mask inside the `<MID>` span only.",
          "By encoding the suffix with a separate bidirectional encoder and cross-attending into it.",
          "By reversing rotary position indices on the suffix so causal queries look forward in time.",
          "By moving the suffix tokens ahead of `<MID>` (`<PRE> p <SUF> s <MID> m`) so both prefix and suffix sit at smaller sequence indices readable leftward."
        ],
        correctIndex: 3,
        hint: "Under an upper-triangular causal mask, which token positions can a newly generated middle token $m_t$ legally attend to?",
        explanation: "Causal attention allows token $t$ to attend only to indices $\\le t$. Placing `<PRE> p <SUF> s` before `<MID>` puts both surrounding context blocks strictly to the left of every generated middle token, preserving standard causal decoding and KV caching identically."
      }
    }
  ],

  masteryQuiz: [
    {
      id: "quiz-1",
      title: "QK vs OV Circuit Roles in Induction",
      question: "Inside a two-layer induction head circuit completing `[A, B, C, D, A] -> B`, what distinct jobs do Layer 1's Previous-Token Head and Layer 2's QK and OV circuits perform?",
      options: [
        "Layer 1 copies `A`'s identity into position `1`'s residual stream; Layer 2's QK circuit matches query `A` at position `4` against that shifted key at position `1`, and Layer 2's OV circuit copies `B`'s token value to the output.",
        "Layer 1 matches query `A` against position `0` and outputs `B` directly, while Layer 2 merely sharpens softmax temperature.",
        "Layer 1 erases `B`'s embedding from position `1` so Layer 2's OV circuit can retrieve `A` instead.",
        "Layer 1 runs bidirectional attention over the suffix while Layer 2 applies causal masking."
      ],
      correctIndex: 0,
      hint: "Which circuit decides *where* Layer 2 attends (matching shifted key `A`) versus *what* Layer 2 copies out of position `1` (`B`)?",
      explanation: "K-composition splits routing and copying cleanly: Layer 1 stamps position `1` (`B`) with predecessor `A`'s identity; Layer 2's QK circuit matches final query `A` onto position `1`, and Layer 2's OV circuit copies position `1`'s native token `B` into the output logits."
    },
    {
      id: "quiz-2",
      title: "Bilinear Dynamics of the Phase Transition",
      question: "Why does the induction head phase transition look like a flat plateau followed by a sudden cliff in ICL loss rather than smooth steady progress from training step `0`?",
      options: [
        "Because gradient descent freezes Layer 2 completely until Layer 1 reaches `100%` accuracy.",
        "Because Layer-1 routing $s_1$ and Layer-2 matching $s_2$ multiply bilinearly ($s_1 s_2$), creating a saddle near $(0, 0)$ where $\\dot{s}_1 \\propto s_2$ and $\\dot{s}_2 \\propto s_1$ stay tiny until co-alignment triggers exponential escape.",
        "Because the training loss function switches from cross-entropy to Ridge MSE midway through pretraining.",
        "Because attention entropy cannot decrease below `1.0` nat until context length exceeds `4,096` tokens."
      ],
      correctIndex: 1,
      hint: "If Layer 1 has not yet shifted predecessors ($s_1 \\approx 0$), how strong is the gradient reward pushing Layer 2 to become an induction head ($\\dot{s}_2 \\propto s_1$)?",
      explanation: "Neither head alone solves induction: when $s_1 \\approx 0$ and $s_2 \\approx 0$, their coupled bilinear gradients $\\dot{s}_1 \\propto s_2$ and $\\dot{s}_2 \\propto s_1$ stall near a saddle point. Once random alignment nudges both positive, mutual feedback drives rapid exponential crystallization."
    },
    {
      id: "quiz-3",
      title: "Task Learning vs Noisy Prompt Demonstrations",
      question: "You prompt a frozen LLM with $k = 16$ regression demonstrations $(x_i, y_i)$ where additive label noise has variance $\\sigma_\\varepsilon^2 = 0.28$. A teammate insists doubling the prompt to $k = 32$ equally noisy examples will drive test MSE below `0.05`. What is wrong with their prediction?",
      options: [
        "Doubling $k$ breaks linearized attention and forces test MSE back up to `2.00`.",
        "Adding more examples raises the Ridge regularization penalty $\\lambda$ proportionally with $k$.",
        "While more examples shrink parameter-estimation variance $\\sigma_\\varepsilon^2 d_{\\text{eff}}/k$, test MSE can never drop below the Bayes irreducible label-noise floor $\\sigma_\\varepsilon^2 = 0.28$.",
        "Frozen transformers ignore all prompt demonstrations beyond $k = 10$."
      ],
      correctIndex: 2,
      hint: "In $\\text{MSE}_{\\text{noisy}}(k) = \\text{MSE}_{\\text{clean}}(k) + \\sigma_\\varepsilon^2(1 + d_{\\text{eff}}/k)$, what limit remains as $k \\to \\infty$?",
      explanation: "More noisy examples reduce estimation variance ($\\propto 1/k$), yet irreducible target noise $\\sigma_\\varepsilon^2 = 0.28$ sets an absolute lower bound that no amount of extra noisy shots (or even exact Bayes-optimal regression) can beat."
    },
    {
      id: "quiz-4",
      title: "Character-Level FIM Splitting & Token Healing",
      question: "During Fill-in-the-Middle training, why do production code models split documents into `(prefix, middle, suffix)` at the *character* level before running BPE tokenization on each piece, rather than splitting pre-tokenized token arrays?",
      options: [
        "Because BPE cannot encode special sentinel tokens like `<PRE>`, `<SUF>`, and `<MID>`.",
        "Because character-level splitting halves total sequence length compared to BPE tokenization.",
        "Because pre-tokenized splits violate upper-triangular causal masking during training.",
        "Because real IDE cursors often land mid-identifier (splitting a multi-character BPE token); character-level splitting trains the model to heal partial subword fragments at `<PRE>` and `<SUF>` boundaries."
      ],
      correctIndex: 3,
      hint: "What happens in an IDE when a developer pauses halfway through typing a long variable name that BPE would normally merge into one token?",
      explanation: "Splitting strictly on pre-tokenized boundaries never exposes the model to partial subword tokens at the cursor. Character-level splitting before BPE tokenization teaches the model to stitch fragmented identifiers smoothly across `<PRE>`, `<SUF>`, and `<MID>`."
    },
    {
      id: "quiz-5",
      title: "FIM Compounding & Correlated Retries",
      question: "Under independent retries, lifting single-shot pass rate from L2R (`p = 0.36`) to PSM FIM (`p = 0.62`) slashes 4-try failure probability `8x` (`16.8%` down to `2.1%`). Why can real-world `Pass@4` at very low sampling temperature still underperform $1 - (1 - 0.62)^4 = 97.9\\%$?",
      options: [
        "Because unit-test verification changes the base probability from `0.62` back to `0.36` after retry one.",
        "Because low-temperature samples are positively correlated (repeating the same mistake across attempts), and by Jensen's inequality correlated failures exceed the i.i.d. bound $(1 - p)^R$ unless error tracebacks break correlation.",
        "Because `Pass@R` only holds when the model uses left-to-right ordering without FIM sentinels.",
        "Because raising $R$ from `1` to `4` shrinks the KV cache and drops suffix visibility."
      ],
      correctIndex: 1,
      hint: "What happens to `Pass@4` if temperature is `0` (greedy decoding) so all `4` retries generate the exact same failing completion?",
      explanation: "The formula $1 - (1 - p)^R$ assumes statistically independent attempts. At low temperature, repeated draws share correlated blind spots (at $T = 0$, `Pass@4` equals `Pass@1` = `62%`!), so feeding compiler/test tracebacks back into subsequent retries is vital to break sample correlation."
    }
  ],

  diveDeeper: [
    {
      id: "dd-intro-1",
      slideIds: ["intro-0-overview", "intro-1"],
      title: "Transformer Circuits, QK/OV Factoring, and Residual Bandwidth",
      category: "architecture",
      markdown: "Olsson et al. [@olsson2022induction] analyze transformers [@vaswani2017attention] through the **residual stream** view: every attention head $h$ reads a low-rank projection ($d_h \\ll d_{\\text{model}}$) from shared residual vector $x^{(l)}$ via $W_Q, W_K, W_V$ and writes back additively via $W_O$. Factoring each head into its query-key (**QK**) circuit $W_Q^\\top W_K$ (which decides *where* to attend) and output-value (**OV**) circuit $W_O W_V$ (which decides *what* to copy) exposes why heads communicate through nearly orthogonal residual subspaces without colliding.",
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
      markdown: "Pack $k$ prompt demonstrations $(x_i, y_i)$ and test query $(x_{\\text{test}}, 0)$ into token columns $Z_0 = [x_1, \\dots, x_k, x_{\\text{test}};\\; y_1, \\dots, y_k, 0]$. A single linear self-attention layer with block-sparse $W_K^\\top W_Q$ matching the $x$-rows and $W_O W_V$ reading the $y$-rows updates the bottom-right query slot by $\\Delta \\hat{y} = \\frac{\\eta}{k} \\sum_{i=1}^k y_i (x_i^\\top x_{\\text{test}})$, matching one step of gradient descent from $w_0 = 0$ on squared error $\\frac{1}{2k}\\sum_i (w^\\top x_i - y_i)^2$ [@olsson2022induction; @kaplan2020scaling]. With softmax attention, the same construction acts as kernel-weighted Nadaraya-Watson or locally preconditioned GD across layers.",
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
      title: "Execution-Guided Test-Time Compute and Jensen's Retry Bound",
      category: "systems",
      markdown: "When a sandboxed compiler or unit-test suite provides an exact binary verifier, drawing $R$ independent completions yields exponential error suppression $\\text{Pass@}R = 1 - (1 - p_{\\text{base}})^R$ [@bavarian2022fim; @snell2024ttc]. In practice, repeated draws at low temperature share correlated blind spots: by Jensen's inequality on the convex map $u \\mapsto u^R$, latent problem difficulty or shared model bias makes $\\mathbb{E}[(1 - p_\\theta)^R] \\ge (1 - \\mathbb{E}[p_\\theta])^R$, strictly inflating failure rates above the i.i.d. curve unless execution tracebacks are fed back into the next retry prompt.",
      formula: "P(\\text{Fail all } R) = (1 - \\bar{p})^R \\quad (\\text{i.i.d.}) \\;\\le\\; \\mathbb{E}_{\\theta}[(1 - p_\\theta)^R] \\quad (\\text{Jensen / correlated})",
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
