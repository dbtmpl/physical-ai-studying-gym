import React from "react";
import type {
  DragHandle,
  HudMetric,
  LabDefinition,
  LabInspectorProps,
  LabParams,
  LabRenderState,
  PointerCtx,
  SafeRect,
  LabIntroPage,
  LabQuizPage,
  LabStep,
  ControlDef,
  LabPreset,
  DiveDeeperItem
} from "../../types/lab";
import {
  PALETTE,
  clamp,
  computeResponsiveTwoPanels,
  drawDragHandle,
  drawPanelFrame,
  drawPillRow,
  isHandleFocused
} from "../../components/canvasPrimitives";
import {
  computeArVsMaskedDiffusion,
  computeVqCodebook,
  ArMaskedDiffusionResult,
  VqCodebookResult
} from "../../sim/discreteSamplingCore";

export interface LabD4Sim {
  view: "unmask" | "vq";
  mode: "ar" | "masked_random" | "masked_confident";
  lengthL: number;
  unmaskSteps: number;
  temp: number;
  commitmentBeta: number;
  useEma: boolean;
  deadReset: boolean;
  vqSteps: number;
  lastParamsKey: string;
}

const DEFAULT_PARAMS: LabParams = {
  view: "unmask",
  mode: "masked_random",
  lengthL: 12,
  unmaskSteps: 6,
  temp: 0.9,
  commitmentBeta: 0.25,
  useEma: false,
  deadReset: false,
  vqSteps: 20
};

function toSimParams(params: LabParams): LabD4Sim {
  const viewRaw = String(params.view ?? "unmask");
  const view: "unmask" | "vq" = viewRaw === "vq" ? "vq" : "unmask";

  const modeRaw = String(params.mode ?? "masked_random");
  const mode: "ar" | "masked_random" | "masked_confident" =
    modeRaw === "ar" || modeRaw === "masked_confident" ? modeRaw : "masked_random";

  const lengthL = clamp(Math.round(Number(params.lengthL ?? 12)), 4, 16);
  const unmaskSteps = clamp(Math.round(Number(params.unmaskSteps ?? 6)), 2, lengthL);
  const temp = clamp(Number(params.temp ?? 0.9), 0.1, 2.0);
  const commitmentBeta = clamp(Number(params.commitmentBeta ?? 0.25), 0.05, 1.5);
  const useEma = Boolean(params.useEma ?? false);
  const deadReset = Boolean(params.deadReset ?? false);
  const vqSteps = clamp(Math.round(Number(params.vqSteps ?? 20)), 5, 50);

  const lastParamsKey = `${view}|${mode}|${lengthL}|${unmaskSteps}|${temp.toFixed(2)}|${commitmentBeta.toFixed(2)}|${useEma}|${deadReset}|${vqSteps}`;

  return {
    view,
    mode,
    lengthL,
    unmaskSteps,
    temp,
    commitmentBeta,
    useEma,
    deadReset,
    vqSteps,
    lastParamsKey
  };
}

function syncSimWithParams(sim: LabD4Sim, params: LabParams): void {
  const next = toSimParams(params);
  if (sim.lastParamsKey !== next.lastParamsKey) {
    Object.assign(sim, next);
  }
}

const LabD4Inspector: React.FC<LabInspectorProps<LabD4Sim>> = ({ sim, params, setParam }) => {
  const p = toSimParams(params);

  return React.createElement(
    "div",
    { style: { display: "flex", flexDirection: "column", gap: "12px", fontSize: "12px" } },
    React.createElement(
      "div",
      { style: { padding: "10px", background: "#f8fafc", borderRadius: "8px", border: `1px solid ${PALETTE.line}` } },
      React.createElement("div", { style: { fontWeight: 600, marginBottom: "6px", color: PALETTE.ink } }, "Operating View"),
      React.createElement(
        "div",
        { style: { display: "flex", gap: "6px" } },
        [
          { key: "unmask", label: "Masked Diffusion & AR" },
          { key: "vq", label: "VQ Codebook & Collapse" }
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
      )
    ),
    p.view === "unmask"
      ? React.createElement(
          "div",
          { style: { padding: "10px", background: "#f8fafc", borderRadius: "8px", border: `1px solid ${PALETTE.line}`, display: "flex", flexDirection: "column", gap: "8px" } },
          React.createElement("div", { style: { fontWeight: 600, color: PALETTE.ink } }, "Generation Mode"),
          React.createElement(
            "div",
            { style: { display: "flex", gap: "4px" } },
            [
              { key: "ar", label: "Causal AR" },
              { key: "masked_random", label: "Random" },
              { key: "masked_confident", label: "Confident" }
            ].map((m) =>
              React.createElement(
                "button",
                {
                  key: m.key,
                  onClick: () => setParam("mode", m.key),
                  style: {
                    flex: 1,
                    padding: "5px 6px",
                    borderRadius: "6px",
                    fontSize: "10px",
                    fontWeight: 600,
                    cursor: "pointer",
                    background: p.mode === m.key ? PALETTE.purple : PALETTE.soft,
                    color: p.mode === m.key ? "#ffffff" : PALETTE.ink,
                    border: `1px solid ${PALETTE.line}`
                  }
                },
                m.label
              )
            )
          ),
          React.createElement(
            "div",
            null,
            React.createElement("label", { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } }, `Unmasking Steps: ${p.unmaskSteps}`),
            React.createElement("input", {
              type: "range",
              min: 2,
              max: p.lengthL,
              step: 1,
              value: p.unmaskSteps,
              onChange: (e: React.ChangeEvent<HTMLInputElement>) => setParam("unmaskSteps", parseInt(e.target.value, 10)),
              style: { width: "100%" }
            })
          ),
          React.createElement(
            "div",
            null,
            React.createElement("label", { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } }, `Temperature: ${p.temp.toFixed(2)}`),
            React.createElement("input", {
              type: "range",
              min: 0.1,
              max: 2.0,
              step: 0.1,
              value: p.temp,
              onChange: (e: React.ChangeEvent<HTMLInputElement>) => setParam("temp", parseFloat(e.target.value)),
              style: { width: "100%" }
            })
          )
        )
      : React.createElement(
          "div",
          { style: { padding: "10px", background: "#f8fafc", borderRadius: "8px", border: `1px solid ${PALETTE.line}`, display: "flex", flexDirection: "column", gap: "8px" } },
          React.createElement("div", { style: { fontWeight: 600, color: PALETTE.ink } }, "VQ Codebook Hyperparameters"),
          React.createElement(
            "div",
            null,
            React.createElement("label", { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } }, `Commitment Beta: ${p.commitmentBeta.toFixed(2)}`),
            React.createElement("input", {
              type: "range",
              min: 0.05,
              max: 1.5,
              step: 0.05,
              value: p.commitmentBeta,
              onChange: (e: React.ChangeEvent<HTMLInputElement>) => setParam("commitmentBeta", parseFloat(e.target.value)),
              style: { width: "100%" }
            })
          ),
          React.createElement(
            "div",
            { style: { display: "flex", gap: "12px", alignItems: "center" } },
            React.createElement(
              "label",
              { style: { display: "flex", alignItems: "center", gap: "6px", cursor: "pointer" } },
              React.createElement("input", {
                type: "checkbox",
                checked: p.useEma,
                onChange: (e: React.ChangeEvent<HTMLInputElement>) => setParam("useEma", e.target.checked)
              }),
              "EMA Updates"
            ),
            React.createElement(
              "label",
              { style: { display: "flex", alignItems: "center", gap: "6px", cursor: "pointer" } },
              React.createElement("input", {
                type: "checkbox",
                checked: p.deadReset,
                onChange: (e: React.ChangeEvent<HTMLInputElement>) => setParam("deadReset", e.target.checked)
              }),
              "Dead Reset"
            )
          )
        )
  );
};

export const labD4AutoregressiveMaskedDiffusion: LabDefinition<LabD4Sim> = {
  slug: "autoregressive-masked-discrete-diffusion",
  code: "D.4",
  pillarId: "gen_diffusion",
  title: "Autoregressive Modeling, VQ Tokens & Masked Discrete Diffusion",
  shortTitle: "AR, VQ & Masked Diffusion",
  subtitle: "Causal left-to-right token generation, absorbing-state masked discrete diffusion, and VQ-VAE codebook dynamics.",
  tags: ["ML Theory", "LLMs & FMs", "2026 Frontier"],
  previewKind: "score-dit",
  controlsSummary: "Switch between discrete generation unmasking and VQ codebook training, adjust unmasking mode, NFE steps, commitment beta, EMA updates, and dead-code resets.",
  landmarkPapers: ["vandenoord2017vqvae", "sahoo2024mdlm", "lippe2025uvadlc"],

  defaultParams: DEFAULT_PARAMS,

  controls: [
    {
      kind: "segment",
      key: "view",
      label: "View",
      options: [
        { value: "unmask", label: "Masked Diffusion" },
        { value: "vq", label: "VQ Codebook" }
      ]
    },
    {
      kind: "segment",
      key: "mode",
      label: "Mode",
      options: [
        { value: "ar", label: "Causal AR" },
        { value: "masked_random", label: "Random" },
        { value: "masked_confident", label: "Confident" }
      ]
    },
    {
      kind: "slider",
      key: "unmaskSteps",
      label: "Unmask Steps",
      min: 2,
      max: 16,
      step: 1
    },
    {
      kind: "slider",
      key: "commitmentBeta",
      label: "Commitment Beta",
      min: 0.05,
      max: 1.5,
      step: 0.05
    },
    {
      kind: "toggle",
      key: "useEma",
      label: "EMA Updates"
    },
    {
      kind: "toggle",
      key: "deadReset",
      label: "Dead Reset"
    }
  ],

  presets: [
    {
      id: "mdlm-confident",
      label: "MDLM Confident",
      description: "Confidence-guided masked discrete diffusion achieving clean grammar validity.",
      params: { view: "unmask", mode: "masked_confident", unmaskSteps: 6, temp: 0.9 }
    },
    {
      id: "random-seams",
      label: "Random Seams",
      description: "Unstructured random unmasking causing phase-mismatch seams across tokens.",
      params: { view: "unmask", mode: "masked_random", unmaskSteps: 6, temp: 0.9 }
    },
    {
      id: "vq-ema-revival",
      label: "VQ EMA & Revival",
      description: "Vector quantization with EMA cluster centers and dead-code resets preventing collapse.",
      params: { view: "vq", commitmentBeta: 0.25, useEma: true, deadReset: true, vqSteps: 25 }
    },
    {
      id: "vq-collapse",
      label: "VQ Codebook Collapse",
      description: "Unregularized codebook experiencing dead-code collapse where active codes drop.",
      params: { view: "vq", commitmentBeta: 0.5, useEma: false, deadReset: false, vqSteps: 20 }
    }
  ],

  introPages: [
    {
      id: "intro-1",
      kicker: "Foundations",
      title: "Discrete Tokens vs Continuous Vectors",
      body: "Modern generative AI bridges continuous physical and sensory signals with discrete token spaces. While continuous models rely on Gaussian or flow paths, discrete tokenizers convert perception into codebook indices, enabling causal LLMs and masked generative models.",
      callout: "Understanding discrete representation is essential for multimodal perception and action generation.",
      presetPatch: { view: "unmask", mode: "masked_random" }
    },
    {
      id: "intro-2",
      kicker: "Autoregressive Baseline",
      title: "Causal Factorization and Continuous Contrast",
      body: "Autoregressive models factorize joint distributions via chain rule: $P(x_1, \\dots, x_T) = \\prod_t P(x_t \\mid x_{<t})$. While robust, strict causal ordering restricts parallel decoding, contrasting with the continuous score trajectories explored in [Lab D.3](#lab=score-sdes-probability-flow-cfg-dit).",
      callout: "Causal factorization guarantees valid left-to-right generation but introduces sequential generation latency.",
      presetPatch: { view: "unmask", mode: "ar", unmaskSteps: 12 }
    },
    {
      id: "intro-3",
      kicker: "Masked Diffusion",
      title: "Absorbing State MDLM Dynamics",
      body: "Masked Discrete Diffusion Language Models (MDLM) replace noise addition with absorbing MASK tokens. Instead of gradual corruption in continuous space, tokens are unmasked iteratively over discrete denoising steps.",
      callout: "MDLM offers non-autoregressive parallel generation by predicting multiple tokens simultaneously.",
      presetPatch: { view: "unmask", mode: "masked_random", unmaskSteps: 6 }
    },
    {
      id: "intro-4",
      kicker: "Decoding Strategies",
      title: "Random Seams vs Confident Propagation",
      body: "Unstructured random unmasking creates isolated token islands that collide with phase mismatches, producing seams. Confidence-guided unmasking prioritizes high-certainty tokens adjacent to anchors, ensuring flawless syntactic propagation.",
      callout: "Confidence scoring prevents grammar violations by expanding from established contextual boundaries.",
      presetPatch: { view: "unmask", mode: "masked_confident", unmaskSteps: 6 }
    },
    {
      id: "intro-5",
      kicker: "Vector Quantization",
      title: "VQ-VAE Codebook Collapse and Revival",
      body: "Vector quantization maps continuous latents to discrete codebook entries using straight-through estimators. Without commitment loss weighting, exponential moving averages, and dead-code resets, unused codes collapse, linking directly to KL divergence in [Lab M.1](#lab=bayes-decision-kl-divergence) and discrete latent action tokenizers in [Lab 4.7](#lab=genie-lam-cosmos-jepa-internals).",
      callout: "EMA updates and dead-code resets maintain high codebook perplexity and prevent representation collapse.",
      presetPatch: { view: "vq", commitmentBeta: 0.25, useEma: true, deadReset: true }
    }
  ],

  steps: [
    {
      id: "step-1",
      title: "From Random Seams to Confident MDLM",
      body: "Random unmasking fills tokens independently without contextual awareness, resulting in phase collisions and grammatical seams. Switch the generation mode to confident unmasking to propagate tokens coherently from anchor boundaries and achieve perfect grammar validity.",
      tryPrompt: "Switch to Confident mode and observe grammar validity reach 1.0.",
      presetPatch: { view: "unmask", mode: "masked_random", unmaskSteps: 6, temp: 0.9 },
      visibleControls: ["mode", "unmaskSteps"],
      visibleLayers: ["unmask"],
      focusHandles: ["d4-handle"],
      goal: {
        prompt: "Switch mode to Confident and achieve grammar validity === 1.0.",
        check: (sim: LabD4Sim, params: LabParams) => {
          const res = computeArVsMaskedDiffusion({ lengthL: sim.lengthL, unmaskSteps: sim.unmaskSteps, temp: sim.temp, mode: sim.mode });
          return sim.view === "unmask" && sim.mode === "masked_confident" && res.grammarValidity === 1.0;
        },
        progressText: (sim: LabD4Sim) => {
          const res = computeArVsMaskedDiffusion({ lengthL: sim.lengthL, unmaskSteps: sim.unmaskSteps, temp: sim.temp, mode: sim.mode });
          const label = sim.mode === "ar" ? "Causal AR" : sim.mode === "masked_random" ? "Random" : "Confident";
          return `Mode: ${label}, Grammar Validity: ${(res.grammarValidity * 100).toFixed(0)}%`;
        },
        insight: "Confidence-guided unmasking prevents phase collision by filling highest-certainty positions first."
      },
      microCheck: {
        question: "Why does random unmasking produce phase-mismatch seams in absorbing masked diffusion?",
        options: [
          "It always picks tokens left to right",
          "Isolated unmasked islands pick conflicting phases before meeting at a seam",
          "It freezes token 0 to [MASK] forever",
          "It sets temperature to infinity"
        ],
        correctIndex: 1,
        explanation: "Unmasking positions disconnected from known context creates ambiguous local phases that clash when islands merge."
      },
      takeaway: "Confidence scoring ensures robust syntactic alignment across non-autoregressive generation steps.",
      whyExplanation: "Random unmasking leaves isolated token islands that violate grammar rules when neighboring islands merge.",
      formalization: {
        formula: "P(\\text{unmask} \\mid \\text{context}) = \\arg\\max_i \\text{Conf}(x_i \\mid x_{\\backslash i})",
        citations: ["sahoo2024mdlm"]
      }
    },
    {
      id: "step-2",
      title: "Comparing Causal AR and Masked Diffusion",
      body: "Causal autoregressive models enforce strict left-to-right generation, requiring $L-1$ sequential steps. Masked discrete diffusion models achieve parallel generation in far fewer NFE steps. Switch to Confident masked diffusion with at most 6 unmask steps to observe valid parallel decoding.",
      tryPrompt: "Switch to Confident masked diffusion with unmaskSteps <= 6.",
      presetPatch: { view: "unmask", mode: "ar", unmaskSteps: 11, temp: 0.9 },
      visibleControls: ["mode", "unmaskSteps"],
      visibleLayers: ["unmask"],
      focusHandles: ["d4-handle"],
      bridgePages: [
        {
          id: "bridge-2",
          kicker: "Parallel Decoding",
          title: "Decoupling Sequence Length from Steps",
          body: "Causal decoders spend one forward pass per token, while masked diffusion unmasks multiple confident positions simultaneously.",
          callout: "Watch NFE steps drop below sequence length L."
        }
      ],
      goal: {
        prompt: "Switch to Confident masked diffusion with unmaskSteps <= 6.",
        check: (sim: LabD4Sim) => {
          return sim.view === "unmask" && sim.mode === "masked_confident" && sim.unmaskSteps <= 6;
        },
        progressText: (sim: LabD4Sim) => {
          const label = sim.mode === "ar" ? "Causal AR" : sim.mode === "masked_random" ? "Random" : "Confident";
          return `Mode: ${label}, steps: ${sim.unmaskSteps}`;
        },
        insight: "Masked diffusion achieves parallel decoding in fewer steps than causal autoregression."
      },
      takeaway: "MDLM decouples generation length from inference step count.",
      whyExplanation: "Autoregressive generation demands linear time complexity O(L), whereas MDLM allows multi-token parallel unmasking per pass.",
      formalization: {
        formula: "T_{\\text{inf}} \\ll L \\quad \\text{vs} \\quad T_{\\text{inf}} = L",
        citations: ["sahoo2024mdlm", "vandenoord2017vqvae"]
      }
    },
    {
      id: "step-3",
      title: "Preventing VQ Codebook Collapse",
      body: "Vector quantization maps continuous encoder latents to discrete codebook entries. Without exponential moving averages and dead-code resets, unvisited codebook vectors drift and collapse in the corner. Enable EMA updates and dead-resets to keep active codes robust.",
      tryPrompt: "Enable EMA Updates and Dead Reset in VQ view.",
      presetPatch: { view: "vq", commitmentBeta: 0.5, useEma: false, deadReset: false, vqSteps: 20 },
      visibleControls: ["useEma", "deadReset", "commitmentBeta"],
      visibleLayers: ["vq"],
      focusHandles: ["d4-handle"],
      bridgePages: [
        {
          id: "bridge-3",
          kicker: "Codebook Health",
          title: "When Discrete Embeddings Go Dead",
          body: "Poorly initialized codewords receive zero nearest-neighbor assignments and never receive gradient updates unless revived.",
          callout: "Compare active codes before and after dead reset."
        }
      ],
      goal: {
        prompt: "Enable useEma and deadReset so activeCodes >= 5.",
        check: (sim: LabD4Sim) => {
          const res = computeVqCodebook({ commitmentBeta: sim.commitmentBeta, useEma: sim.useEma, deadReset: sim.deadReset, steps: sim.vqSteps });
          return sim.view === "vq" && sim.useEma && sim.deadReset && res.activeCodes >= 5;
        },
        progressText: (sim: LabD4Sim) => {
          const res = computeVqCodebook({ commitmentBeta: sim.commitmentBeta, useEma: sim.useEma, deadReset: sim.deadReset, steps: sim.vqSteps });
          return `Active Codes: ${res.activeCodes}/8, EMA: ${sim.useEma ? "On" : "Off"}`;
        },
        insight: "EMA cluster center updates and dead-code revival ensure high codebook utilization."
      },
      takeaway: "Active codebook management prevents representation collapse during discrete bottleneck training.",
      whyExplanation: "Dead codes occur when vector assignment gradients starve unvisited vectors; EMA and dead resets dynamically reassign them to active latent clusters.",
      formalization: {
        formula: "m_k^{(t)} = \\gamma m_k^{(t-1)} + (1-\\gamma) \\sum_{i \\in C_k} z_i",
        citations: ["vandenoord2017vqvae", "lippe2025uvadlc"]
      }
    },
    {
      id: "step-4",
      title: "Balancing Commitment Loss and Perplexity",
      body: "The VQ commitment loss penalty $\\beta \\|\\text{sg}[z(x)] - e\\|^2$ controls how tightly encoder outputs bind to codebook vectors. Lower commitment beta while maintaining high codebook perplexity to achieve optimal representation entropy without excessive encoder constraint.",
      tryPrompt: "Lower commitmentBeta <= 0.4 while keeping perplexity >= 4.0 with EMA enabled.",
      presetPatch: { view: "vq", commitmentBeta: 1.2, useEma: true, deadReset: true, vqSteps: 25 },
      visibleControls: ["commitmentBeta", "useEma", "deadReset"],
      visibleLayers: ["vq"],
      focusHandles: ["d4-handle"],
      bridgePages: [
        {
          id: "bridge-4",
          kicker: "Stop-Gradient Balance",
          title: "Tuning Commitment Strength",
          body: "Stop-gradient separates encoder commitment from dictionary updates so both latent space and codebook remain stable.",
          callout: "Lower beta while preserving active perplexity."
        }
      ],
      goal: {
        prompt: "Lower commitmentBeta <= 0.4 while keeping perplexity >= 4.0.",
        check: (sim: LabD4Sim, params: LabParams) => {
          const res = computeVqCodebook({ commitmentBeta: sim.commitmentBeta, useEma: sim.useEma, deadReset: sim.deadReset, steps: sim.vqSteps });
          return sim.view === "vq" && sim.commitmentBeta <= 0.4 && res.perplexity >= 4.0;
        },
        progressText: (sim: LabD4Sim, params: LabParams) => {
          const res = computeVqCodebook({ commitmentBeta: sim.commitmentBeta, useEma: sim.useEma, deadReset: sim.deadReset, steps: sim.vqSteps });
          return `Beta: ${sim.commitmentBeta.toFixed(2)}, Perplexity: ${res.perplexity.toFixed(2)}`;
        },
        insight: "Balanced commitment loss preserves latent expressive capacity without codebook fragmentation."
      },
      takeaway: "Proper commitment regularization aligns encoder output variance with discrete codebook granularity.",
      whyExplanation: "Excessive beta restricts encoder representation flexibility, whereas insufficient beta causes codebook instability.",
      formalization: {
        formula: "L_VQ = ||z(x) - sg[e]||_2^2 + beta ||sg[z(x)] - e||_2^2",
        citations: ["vandenoord2017vqvae"]
      }
    }
  ],

  masteryQuiz: [
    {
      id: "q1",
      title: "Autoregressive vs Masked Diffusion",
      kicker: "Architecture Comparison",
      question: "Why do Masked Discrete Diffusion Language Models (MDLM) achieve faster inference than standard causal autoregressive models for long sequences?",
      options: [
        "They utilize continuous Gaussian noise rather than discrete tokens.",
        "They predict multiple unmasked tokens in parallel across iterative denoising steps rather than strictly one token at a time.",
        "They eliminate the need for embedding layers entirely.",
        "They require zero training data compared to AR models."
      ],
      correctIndex: 1,
      hint: "Consider how tokens are revealed during generation.",
      explanation: "MDLM permits non-autoregressive parallel generation by unmasking multiple confident tokens per iteration, reducing NFE steps below sequence length L."
    },
    {
      id: "q2",
      title: "Random Unmasking Seams",
      kicker: "Diffusion Dynamics",
      question: "What causes phase-mismatch seams when using random unmasking in discrete diffusion?",
      options: [
        "Temperature is set exactly to zero.",
        "The codebook size is too large.",
        "Isolated unmasked token islands evolve independently without contextual boundary synchronization, causing syntactic collisions.",
        "The model uses causal left-to-right masking."
      ],
      correctIndex: 2,
      hint: "Think about independent islands merging.",
      explanation: "Random unmasking fills tokens without spatial awareness of neighboring anchor states, creating phase collisions when separate token islands merge."
    },
    {
      id: "q3",
      title: "VQ Codebook Collapse",
      kicker: "Vector Quantization",
      question: "What is codebook collapse in VQ-VAE models, and what mechanism prevents it?",
      options: [
        "Encoder weights exploding; prevented by gradient clipping.",
        "Loss dropping to zero; prevented by adding Gaussian noise.",
        "Token lengths exceeding sequence limits; prevented by attention masking.",
        "Codebook vectors becoming unvisited and inactive; prevented by EMA cluster center updates and dead-code resets."
      ],
      correctIndex: 3,
      hint: "Consider unvisited codewords.",
      explanation: "Codebook collapse occurs when certain codebook vectors receive zero assignments during training. EMA updates and dead-code resets revive dead vectors by reassigning them to active latent clusters."
    },
    {
      id: "q4",
      title: "Commitment Loss Role",
      kicker: "VQ Regularization",
      question: "What is the primary purpose of the commitment loss term beta ||sg[z(x)] - e||^2 in VQ-VAE?",
      options: [
        "To force the encoder output to commit to the chosen codebook vector without backpropagating quantization error directly through the non-differentiable argmin.",
        "To maximize codebook vector magnitudes.",
        "To convert discrete tokens into continuous probability distributions.",
        "To regulate learning rate decay."
      ],
      correctIndex: 0,
      hint: "Look at the stop-gradient operator.",
      explanation: "The commitment loss keeps encoder outputs close to the chosen codebook vector, facilitating stable embedding updates via stop-gradient."
    },
    {
      id: "q5",
      title: "Perplexity Metric",
      kicker: "Codebook Utilization",
      question: "How is codebook perplexity defined, and what does a high perplexity value indicate?",
      options: [
        "The ratio of encoder parameters to decoder parameters; higher means faster execution.",
        "The exponential of the categorical entropy of codebook assignments (exp(-sum p_k ln p_k)); higher values indicate uniform codebook utilization.",
        "The average distance between latent vectors and codebook centroids.",
        "The token error rate during generation."
      ],
      correctIndex: 1,
      hint: "Perplexity measures effective discrete vocabulary usage.",
      explanation: "Perplexity measures effective active codebook usage. A high perplexity close to codebook size K indicates that all codewords are actively utilized."
    }
  ],

  diveDeeper: [
    {
      id: "dd-1",
      title: "Masked Discrete Diffusion Language Models (MDLM)",
      category: "architecture",
      markdown: "Masked Discrete Diffusion Language Models formulate generative modeling over discrete token spaces by defining forward corruption as an absorbing Markov chain transitioning tokens to MASK. The reverse process denoises by predicting original token distributions conditioned on masked context. Unlike continuous diffusion operating in Gaussian latent spaces, MDLM bridges the gap between non-autoregressive parallel generation and categorical language modeling.",
      formula: "q(x_t | x_0) = Categorical(x_t; alpha_t x_0 + (1-alpha_t) m)",
      citations: ["sahoo2024mdlm"]
    },
    {
      id: "dd-2",
      title: "Neural Discrete Representation Learning (VQ-VAE)",
      category: "theory",
      markdown: "Vector Quantized Variational Autoencoders augment standard VAEs with a discrete bottleneck. By mapping continuous encoder outputs to the nearest embedding in a discrete codebook via nearest-neighbor lookup, VQ-VAEs avoid posterior collapse and integrate seamlessly with autoregressive or diffusion priors. Straight-through estimation copies gradients directly from decoder inputs to encoder outputs.",
      formula: "e_k = argmin_j ||z_e(x) - e_j||_2",
      citations: ["vandenoord2017vqvae"]
    },
    {
      id: "dd-3",
      title: "Unified Variational Diffusion & Codebook Dynamics",
      category: "systems",
      markdown: "Recent theoretical frameworks unify continuous score-based generative models, discrete diffusion, and vector quantization under generalized variational energy bounds. Understanding codebook dynamics, commitment regularization, and EMA revival mechanisms is critical for scaling foundation models in multimodal perception and embodied AI.",
      formula: "L_total = L_recon + beta L_commit + lambda L_diffusion",
      citations: ["lippe2025uvadlc"]
    }
  ],

  initSim: (params: LabParams) => toSimParams(params),
  resetSim: (sim: LabD4Sim, params: LabParams) => {
    Object.assign(sim, toSimParams(params));
  },

  getHandles: (safe: SafeRect, state: LabRenderState<LabD4Sim>): DragHandle[] => {
    syncSimWithParams(state.sim, state.params);
    const panels = computeResponsiveTwoPanels(safe, true, true);
    const handleX = panels.left.x + panels.left.w * 0.5;
    const handleY = panels.left.y + panels.left.h - 20;
    return [
      {
        id: "d4-handle",
        x: handleX,
        y: handleY,
        radius: 10,
        label: state.sim.view === "unmask" ? `Steps: ${state.sim.unmaskSteps}` : `Beta: ${state.sim.commitmentBeta.toFixed(2)}`
      }
    ];
  },

  onDrag: (handleId: string, pointer: PointerCtx, sim: LabD4Sim) => {
    if (handleId === "d4-handle") {
      const rect = pointer.safe;
      const frac = clamp((pointer.x - rect.x) / Math.max(1, rect.w), 0, 1);
      if (sim.view === "unmask") {
        sim.unmaskSteps = Math.round(2 + frac * (sim.lengthL - 2));
      } else {
        sim.commitmentBeta = Number((0.05 + frac * 1.45).toFixed(2));
      }
    }
  },

  getHud: (sim: LabD4Sim, params: LabParams): HudMetric[] => {
    syncSimWithParams(sim, params);
    if (sim.view === "unmask") {
      const res = computeArVsMaskedDiffusion({
        lengthL: sim.lengthL,
        unmaskSteps: sim.unmaskSteps,
        temp: sim.temp,
        mode: sim.mode
      });
      const modeLabel = sim.mode === "ar" ? "Causal AR" : sim.mode === "masked_random" ? "Random" : "Confident";
      return [
        { label: "Mode", value: modeLabel, tone: "blue" },
        { label: "Grammar Valid", value: `${(res.grammarValidity * 100).toFixed(0)}%`, tone: res.grammarValidity === 1 ? "green" : "orange" },
        { label: "NFE Steps", value: String(res.nfeStepsUsed), tone: "ink" },
        { label: "Mask Fraction", value: `${(res.maskFractionHistory[res.maskFractionHistory.length - 1] * 100).toFixed(0)}%`, tone: "purple" }
      ];
    } else {
      const res = computeVqCodebook({
        commitmentBeta: sim.commitmentBeta,
        useEma: sim.useEma,
        deadReset: sim.deadReset,
        steps: sim.vqSteps
      });
      return [
        { label: "Active Codes", value: `${res.activeCodes} / 8`, tone: res.activeCodes >= 6 ? "green" : "red" },
        { label: "Perplexity", value: res.perplexity.toFixed(2), tone: "blue" },
        { label: "Quant MSE", value: res.quantizationMse.toFixed(3), tone: "orange" },
        { label: "Commit Loss", value: res.commitmentLoss.toFixed(3), tone: "purple" }
      ];
    }
  },

  draw: (ctx: CanvasRenderingContext2D, safe: SafeRect, state: LabRenderState<LabD4Sim>) => {
    const sim = state.sim;
    syncSimWithParams(sim, state.params);

    const title = sim.view === "unmask" ? "Masked Discrete Diffusion & AR" : "VQ Codebook Dynamics";
    const panels = computeResponsiveTwoPanels(safe, true, true);
    const left = drawPanelFrame(ctx, panels.left.x, panels.left.y, panels.left.w, panels.left.h, title, undefined, PALETTE.blue);
    const right = drawPanelFrame(ctx, panels.right.x, panels.right.y, panels.right.w, panels.right.h, sim.view === "unmask" ? "Token Snapshot Trajectory" : "Codebook Latent Space", undefined, PALETTE.purple);

    const isCompact = left.w < 260 || left.h < 220;

    if (sim.view === "unmask") {
      // Left panel: Simulation overview & parameters
      ctx.fillStyle = PALETTE.ink;
      ctx.font = isCompact ? "bold 11px sans-serif" : "bold 13px sans-serif";
      ctx.fillText("Discrete Generation State", left.x + 12, left.y + 18);

      ctx.fillStyle = PALETTE.sub;
      ctx.font = isCompact ? "10px sans-serif" : "11px sans-serif";
      ctx.fillText(`Length L = ${sim.lengthL} | Steps = ${sim.unmaskSteps}`, left.x + 12, left.y + (isCompact ? 34 : 40));
      ctx.fillText(`Temp T = ${sim.temp.toFixed(1)}`, left.x + 12, left.y + (isCompact ? 48 : 58));

      const modeText = sim.mode === "ar" ? "Causal AR" : sim.mode === "masked_random" ? "Random MDLM" : "Confident MDLM";
      ctx.fillStyle = PALETTE.blue;
      ctx.fillText(`Engine: ${modeText}`, left.x + 12, left.y + (isCompact ? 64 : 80));

      const boxY = left.y + (isCompact ? 74 : 96);
      const boxH = Math.min(54, Math.max(36, left.y + left.h - boxY - 38));
      if (boxH >= 36) {
        ctx.fillStyle = PALETTE.soft;
        ctx.fillRect(left.x + 12, boxY, Math.max(80, left.w - 24), boxH);
        ctx.strokeStyle = PALETTE.line;
        ctx.strokeRect(left.x + 12, boxY, Math.max(80, left.w - 24), boxH);

        ctx.fillStyle = PALETTE.ink;
        ctx.font = "bold 10px sans-serif";
        ctx.fillText("Rule: t[i+1] = (t[i]+1) mod 4", left.x + 18, boxY + 16);
        ctx.fillStyle = PALETTE.sub;
        ctx.font = "9px sans-serif";
        ctx.fillText("0:A  1:B  2:C  3:D  -:MASK", left.x + 18, boxY + 32);
      }

      // Right panel: Token snapshots over time
      const res = computeArVsMaskedDiffusion({
        lengthL: sim.lengthL,
        unmaskSteps: sim.unmaskSteps,
        temp: sim.temp,
        mode: sim.mode
      });

      ctx.fillStyle = PALETTE.ink;
      ctx.font = isCompact ? "bold 11px sans-serif" : "bold 12px sans-serif";
      ctx.fillText(`Snapshots (${res.snapshots.length} rows)`, right.x + 12, right.y + 18);

      const startY = right.y + 28;
      const rowH = Math.min(24, Math.max(11, (right.h - 36) / Math.max(1, res.snapshots.length)));
      const labelW = 28;
      const gap = 2;
      const cellW = Math.max(10, Math.min(30, (right.w - labelW - 22 - gap * (sim.lengthL - 1)) / sim.lengthL));

      res.snapshots.forEach((snap, stepIdx) => {
        const y = startY + stepIdx * rowH;
        if (y + rowH > right.y + right.h - 6) return;

        ctx.fillStyle = PALETTE.sub;
        ctx.font = "9px sans-serif";
        ctx.fillText(`S${stepIdx}`, right.x + 10, y + rowH * 0.65);

        snap.forEach((tok, i) => {
          const x = right.x + 12 + labelW + i * (cellW + gap);
          const isMask = tok === -1;
          ctx.fillStyle = isMask ? "#e2e8f0" : tok === 0 ? "#93c5fd" : tok === 1 ? "#c4b5fd" : tok === 2 ? "#fde68a" : "#fca5a5";
          ctx.fillRect(x, y + 1, cellW, Math.max(8, rowH - 3));
          ctx.strokeStyle = PALETTE.line;
          ctx.strokeRect(x, y + 1, cellW, Math.max(8, rowH - 3));

          if (cellW >= 13 && rowH >= 13) {
            ctx.fillStyle = PALETTE.ink;
            ctx.font = "9px sans-serif";
            ctx.textAlign = "center";
            ctx.fillText(isMask ? "-" : String(tok), x + cellW / 2, y + rowH * 0.66);
            ctx.textAlign = "left";
          }
        });
      });

    } else {
      // VQ View
      ctx.fillStyle = PALETTE.ink;
      ctx.font = isCompact ? "bold 11px sans-serif" : "bold 13px sans-serif";
      ctx.fillText("VQ-VAE Codebook State", left.x + 12, left.y + 18);

      ctx.fillStyle = PALETTE.sub;
      ctx.font = isCompact ? "10px sans-serif" : "11px sans-serif";
      ctx.fillText(`Beta = ${sim.commitmentBeta.toFixed(2)} | EMA = ${sim.useEma ? "On" : "Off"}`, left.x + 12, left.y + (isCompact ? 34 : 40));
      ctx.fillText(`Dead Reset = ${sim.deadReset ? "On" : "Off"}`, left.x + 12, left.y + (isCompact ? 48 : 58));

      const vqRes = computeVqCodebook({
        commitmentBeta: sim.commitmentBeta,
        useEma: sim.useEma,
        deadReset: sim.deadReset,
        steps: sim.vqSteps
      });

      ctx.fillStyle = vqRes.activeCodes >= 6 ? PALETTE.green : PALETTE.orange;
      ctx.font = isCompact ? "bold 11px sans-serif" : "bold 12px sans-serif";
      ctx.fillText(`Active Codes: ${vqRes.activeCodes} / 8`, left.x + 12, left.y + (isCompact ? 68 : 88));
      ctx.fillText(`Perplexity: ${vqRes.perplexity.toFixed(2)}`, left.x + 12, left.y + (isCompact ? 84 : 108));
      ctx.fillText(`Quant MSE: ${vqRes.quantizationMse.toFixed(3)}`, left.x + 12, left.y + (isCompact ? 100 : 128));

      // Right panel: scatter plot of latents & codebook centroids
      ctx.fillStyle = PALETTE.ink;
      ctx.font = isCompact ? "bold 11px sans-serif" : "bold 12px sans-serif";
      ctx.fillText("Latent Space & Centroids", right.x + 12, right.y + 18);

      const plotX = right.x + 18;
      const plotY = right.y + 28;
      const plotW = Math.max(60, right.w - 36);
      const plotH = Math.max(60, right.h - 40);

      ctx.fillStyle = "#ffffff";
      ctx.fillRect(plotX, plotY, plotW, plotH);
      ctx.strokeStyle = PALETTE.line;
      ctx.strokeRect(plotX, plotY, plotW, plotH);

      const toScreen = (v: [number, number]): [number, number] => {
        const sx = plotX + clamp((v[0] + 3) / 6, 0.04, 0.96) * plotW;
        const sy = plotY + plotH - clamp((v[1] + 3) / 6, 0.04, 0.96) * plotH;
        return [sx, sy];
      };

      vqRes.latents.forEach((lat) => {
        const [sx, sy] = toScreen(lat);
        ctx.fillStyle = "rgba(59, 130, 246, 0.4)";
        ctx.beginPath();
        ctx.arc(sx, sy, 3.5, 0, Math.PI * 2);
        ctx.fill();
      });

      const placedLabels: { x: number; y: number }[] = [];
      vqRes.codebook.forEach((cb, k) => {
        const [sx, sy] = toScreen(cb);
        ctx.fillStyle = PALETTE.purple;
        ctx.fillRect(sx - 5, sy - 5, 10, 10);
        ctx.strokeStyle = "#ffffff";
        ctx.lineWidth = 1.5;
        ctx.strokeRect(sx - 5, sy - 5, 10, 10);
        ctx.lineWidth = 1;

        const lx = clamp(sx + 7, plotX + 4, plotX + plotW - 18);
        const ly = clamp(sy + 3, plotY + 11, plotY + plotH - 5);
        const collides = placedLabels.some((p) => Math.abs(p.x - lx) < 18 && Math.abs(p.y - ly) < 12);
        if (!collides && (!isCompact || k % 2 === 0)) {
          ctx.fillStyle = PALETTE.ink;
          ctx.font = "9px sans-serif";
          ctx.fillText(`e${k}`, lx, ly);
          placedLabels.push({ x: lx, y: ly });
        }
      });
    }

    // Draw drag handle
    const handles = labD4AutoregressiveMaskedDiffusion.getHandles ? labD4AutoregressiveMaskedDiffusion.getHandles(safe, state) : [];
    for (const h of handles) {
      drawDragHandle(ctx, h, { hovered: isHandleFocused(state, h.id) || state.hoveredHandle === h.id });
    }
  },

  Inspector: LabD4Inspector
};
