import React from "react";
import type {
  DragHandle,
  HudMetric,
  LabDefinition,
  LabInspectorProps,
  LabParams,
  LabRenderState,
  PointerCtx,
  SafeRect
} from "../../types/lab";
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
  computeArVsMaskedDiffusion,
  computeVqCodebook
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

function buildParamsKey(p: Omit<LabD4Sim, "lastParamsKey">): string {
  return `${p.view}|${p.mode}|${p.lengthL}|${p.unmaskSteps}|${p.temp.toFixed(2)}|${p.commitmentBeta.toFixed(2)}|${p.useEma}|${p.deadReset}|${p.vqSteps}`;
}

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

  const lastParamsKey = buildParamsKey({
    view,
    mode,
    lengthL,
    unmaskSteps,
    temp,
    commitmentBeta,
    useEma,
    deadReset,
    vqSteps
  });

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

interface D4LeftLayout {
  isCompact: boolean;
  inner: SafeRect;
  contentMaxY: number;
  track: { x0: number; x1: number; y: number };
}

function getD4LeftLayout(safe: SafeRect): D4LeftLayout {
  const panels = computeResponsiveTwoPanels(safe, true, true);
  const p = panels.left;
  const pad = p.h < 148 || p.w < 460 ? (p.h < 120 ? 6 : 10) : 12;
  const headerH = p.h < 148 ? (p.h < 120 ? 19 : 22) : p.w < 460 ? 30 : 34;
  const inner: SafeRect = {
    x: p.x + pad,
    y: p.y + headerH,
    w: Math.max(40, p.w - pad * 2),
    h: Math.max(40, p.h - headerH - pad),
    cx: p.x + p.w * 0.5,
    cy: p.y + headerH + Math.max(40, p.h - headerH - pad) * 0.5,
    fullW: p.w,
    fullH: p.h
  };
  const isCompact = inner.w < 260 || inner.h < 185;
  const sliderAreaH = isCompact ? 30 : 48;
  const contentMaxY = inner.y + inner.h - sliderAreaH;
  const sideInset = isCompact ? 24 : 34;
  const track = {
    x0: inner.x + sideInset,
    x1: inner.x + inner.w - sideInset,
    y: inner.y + inner.h - (isCompact ? 12 : 16)
  };
  return { isCompact, inner, contentMaxY, track };
}

const LabD4Inspector: React.FC<LabInspectorProps<LabD4Sim>> = ({ params, setParam }) => {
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
            React.createElement("label", { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } }, `Unmask Steps: ${p.unmaskSteps}`),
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
  controlsSummary: "Switch between Masked Diffusion and VQ Codebook views, choose causal or parallel unmasking mode, adjust unmask steps, commitment beta, EMA updates, and dead-code resets.",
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
      ],
      visibleWhen: (p) => String(p.view ?? "unmask") !== "vq"
    },
    {
      kind: "slider",
      key: "unmaskSteps",
      label: "Unmask Steps",
      min: 2,
      max: 16,
      step: 1,
      visibleWhen: (p) => String(p.view ?? "unmask") !== "vq"
    },
    {
      kind: "slider",
      key: "commitmentBeta",
      label: "Commitment Beta",
      min: 0.05,
      max: 1.5,
      step: 0.05,
      visibleWhen: (p) => String(p.view ?? "unmask") === "vq"
    },
    {
      kind: "toggle",
      key: "useEma",
      label: "EMA Updates",
      visibleWhen: (p) => String(p.view ?? "unmask") === "vq"
    },
    {
      kind: "toggle",
      key: "deadReset",
      label: "Dead Reset",
      visibleWhen: (p) => String(p.view ?? "unmask") === "vq"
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
      title: "Parallel Discrete Tokens & Phase-Mismatch Seams",
      body: "Suppose a robot policy or language model must output a sequence of $L = 12$ discrete symbols without waiting for slow one-by-one decoding. Valid sequences here follow a 4-beat cyclic clock, $x_{i+1} = (x_i + 1) \\bmod 4$, stepping around $0 \\to 1 \\to 2 \\to 3 \\to 0$ from anchor $x_0 = 0$. On the left (top on mobile), you see the grammar rule box, active Random decoding mode, step-by-step mask fraction chart, and bottom step slider. On the right (bottom on mobile), rows `S0` to `S6` show grey masked slots (`-`) turning into colored tokens, where thin red vertical bars flag **phase-mismatch seams** wherever misaligned segments collide.",
      callout: "Two unmasked token islands with misaligned cyclic offsets collide at a red phase-mismatch seam when they merge.",
      presetPatch: { view: "unmask", mode: "masked_random", unmaskSteps: 6, temp: 0.9 }
    },
    {
      id: "intro-2",
      kicker: "Autoregressive Baseline",
      title: "Causal Factorization and Sequential Latency",
      body: "A **Causal Autoregressive (AR)** model writes the joint probability of $L$ tokens via the chain rule, $P(x_1, \\dots, x_L) = \\prod_i P(x_i \\mid x_{<i})$. Each new token $x_i$ conditions only on earlier symbols $x_{<i}$, so decoding starts from anchor $x_0$ and moves strictly left to right. Because every step reads the previous symbol, AR produces clean 100% valid sequences with zero red seams, unlike continuous vector trajectories in [Lab D.3](#lab=score-sdes-probability-flow-cfg-dit). The price is linear latency: filling 11 tokens after $x_0$ takes 11 sequential forward passes, or $O(L)$ **Number of Function Evaluations (NFE)**.",
      callout: "Causal left-to-right decoding guarantees zero seams but forces O(L) sequential forward passes.",
      presetPatch: { view: "unmask", mode: "ar", unmaskSteps: 12 }
    },
    {
      id: "intro-3",
      kicker: "Masked Diffusion",
      title: "Absorbing-State MDLM Dynamics",
      body: "Continuous diffusion adds Gaussian noise to vectors, but discrete token IDs have no smooth middle ground between `1` and `2`. **Masked Discrete Diffusion Language Models (MDLM)** solve this by replacing Gaussian noise with an **absorbing `[MASK]` token** (shown as grey `-` cells): once corrupted into `[MASK]`, a slot stays blank until the reverse model reveals it. Starting from anchor $x_0$ at row `S0`, each denoising pass predicts categorical probabilities over all remaining blanks at once. That lets MDLM unmask multiple tokens in parallel inside a fixed step budget smaller than sequence length $L$.",
      callout: "Replacing Gaussian noise with an absorbing [MASK] state enables parallel multi-token decoding.",
      presetPatch: { view: "unmask", mode: "masked_random", unmaskSteps: 6 }
    },
    {
      id: "intro-4",
      kicker: "Decoding Strategies",
      title: "Random Seams vs Confident Propagation",
      body: "Why does `Random` unmasking leave red seams even after every slot is filled? Because an isolated `[MASK]` cell with no unmasked neighbor has flat predictive uncertainty over `{0, 1, 2, 3}` (high Shannon entropy, see [Lab M.1](#lab=bayes-decision-kl-divergence)), so it guesses an arbitrary phase offset that later clashes with $x_0$. **Confident unmasking** scores every blank slot and reveals the lowest-entropy cells sitting right next to known anchors first. At 6 steps (`S0` to `S6`), it cuts NFE nearly in half vs AR while reducing seams (`73%` valid vs `64%` for Random), and reaches `100%` validity when enough neighbor steps are given.",
      callout: "Confidence-guided unmasking expands outward from known neighbors to avoid blind phase guesses.",
      presetPatch: { view: "unmask", mode: "masked_confident", unmaskSteps: 6 }
    },
    {
      id: "intro-5",
      kicker: "Vector Quantization",
      title: "VQ-VAE Codebook Collapse and Perplexity",
      body: "To feed images or robot actions into discrete diffusion, a **Vector-Quantized Variational Autoencoder (VQ-VAE)** snaps continuous encoder vectors $z(x)$ (blue dots) onto $K = 8$ purple **codebook centroids** $e_k$. Because nearest-neighbor lookup has zero slope, the **straight-through estimator** copies gradients from $e_k$ straight back to $z(x)$. Distant centroids win zero dots and freeze (**codebook collapse**), tracked by **codebook perplexity** $\\exp(H[p])$ where $H[p]$ is usage entropy (`8.0` = balanced, `1.0` = collapsed). See [Lab M.1](#lab=bayes-decision-kl-divergence) and [Lab 4.7](#lab=genie-lam-cosmos-jepa-internals).",
      callout: "Healthy codebooks keep all 8 discrete symbols active so downstream discrete diffusion retains full capacity.",
      presetPatch: { view: "vq", commitmentBeta: 0.25, useEma: true, deadReset: true, vqSteps: 25 }
    }
  ],

  steps: [
    {
      id: "step-1",
      title: "From Random Seams to Confident MDLM",
      body: "Valid sequences obey $x_{i+1} = (x_i + 1) \\bmod 4$, cycling cleanly around $0 \\to 1 \\to 2 \\to 3 \\to 0$ from anchor $x_0$. Why does the right panel currently show red vertical markers and only `64%` grammar validity? In Random mode, unmasking ignores uncertainty and picks isolated blank cells far from $x_0$, so independent islands guess conflicting cyclic offsets before colliding. Switch Mode to Confident while keeping 11 steps so each pass selects the lowest-entropy slot touching a known neighbor and removes every seam.",
      tryPrompt: "Switch Mode to Confident and watch Grammar Valid reach 100%.",
      presetPatch: { view: "unmask", mode: "masked_random", unmaskSteps: 11, temp: 0.9 },
      visibleControls: ["mode", "unmaskSteps"],
      visibleLayers: ["unmask"],
      focusHandles: ["d4-handle"],
      goal: {
        prompt: "Switch Mode to Confident to reach 100% grammar validity.",
        check: (sim: LabD4Sim) => {
          const res = computeArVsMaskedDiffusion({ lengthL: sim.lengthL, unmaskSteps: sim.unmaskSteps, temp: sim.temp, mode: sim.mode });
          return sim.view === "unmask" && sim.mode === "masked_confident" && res.grammarValidity === 1.0;
        },
        progressText: (sim: LabD4Sim) => {
          const res = computeArVsMaskedDiffusion({ lengthL: sim.lengthL, unmaskSteps: sim.unmaskSteps, temp: sim.temp, mode: sim.mode });
          const label = sim.mode === "ar" ? "Causal AR" : sim.mode === "masked_random" ? "Random" : "Confident";
          return `Mode: ${label}, Grammar Valid: ${(res.grammarValidity * 100).toFixed(0)}%`;
        },
        insight: "Confidence-guided unmasking prevents cyclic phase collisions by growing outward from anchors."
      },
      microCheck: {
        question: "Why does random unmasking create phase-mismatch seams under the cyclic mod-4 grammar?",
        options: [
          "It always decodes strictly left to right from index 0",
          "Isolated unmasked islands pick conflicting cyclic offsets before meeting at a boundary",
          "It leaves token 0 permanently masked",
          "It turns discrete tokens into continuous Gaussians"
        ],
        correctIndex: 1,
        explanation: "Positions unmasked without an adjacent neighbor have uniform uncertainty across 0, 1, 2, 3 and clash when growing islands merge."
      },
      takeaway: "Confidence scoring expands context coherently across parallel unmasking steps.",
      whyExplanation: "Neighbor-adjacent blanks carry a peaked categorical distribution instead of a flat four-way guess, so prioritizing high confidence grows one connected wave out from $x_0$ and eliminates every red mismatch bar.",
      formalization: {
        formula: "i^* = \\arg\\max_{i \\in \\mathcal{M}} \\text{Conf}(x_i \\mid x_{\\backslash \\mathcal{M}}), \\quad x_{i+1} = (x_i + 1) \\bmod 4",
        citations: ["sahoo2024mdlm"]
      }
    },
    {
      id: "step-2",
      title: "Comparing Causal AR and Masked Diffusion",
      body: "In Causal AR mode, decoding is locked to one token per forward pass, filling 11 blank slots after $x_0$ across 12 rows (`S0` to `S11`). That guarantees `100%` validity, yet latency grows linearly as $O(L)$ when sequences stretch to hundreds of robot actions. Masked diffusion breaks that rigid lock by updating several blanks simultaneously inside each parallel pass. Switch Mode to Confident and drag Unmask Steps to 6 or fewer to watch the snapshot table shrink to 7 rows (`S0` to `S6`), exposing the speed-versus-seam tradeoff.",
      tryPrompt: "Switch Mode to Confident and set Unmask Steps to 6 or fewer.",
      presetPatch: { view: "unmask", mode: "ar", unmaskSteps: 11, temp: 0.9 },
      visibleControls: ["mode", "unmaskSteps"],
      visibleLayers: ["unmask"],
      focusHandles: ["d4-handle"],
      bridgePages: [
        {
          id: "bridge-2",
          kicker: "Parallel Decoding",
          title: "Decoupling Sequence Length from Inference Steps",
          body: "Wait, if Causal AR already reaches `100%` validity, why bother switching to masked diffusion? Because AR must execute one sequential transformer pass per token, scaling inference latency and NFE count linearly as $O(L)$. Parallel unmasking fills multiple high-confidence slots during every single pass, cutting NFE count well below $L$. In the next step, watch how fewer passes compress the right snapshot table vertically while revealing where aggressive parallelism risks an occasional seam when isolated blanks jump ahead.",
          callout: "Watch snapshot row count shrink from 12 rows to 7 as parallel passes drop to 6."
        }
      ],
      goal: {
        prompt: "Select Confident mode with Unmask Steps at most 6.",
        check: (sim: LabD4Sim) => {
          return sim.view === "unmask" && sim.mode === "masked_confident" && sim.unmaskSteps <= 6;
        },
        progressText: (sim: LabD4Sim) => {
          const label = sim.mode === "ar" ? "Causal AR" : sim.mode === "masked_random" ? "Random" : "Confident";
          return `Mode: ${label}, Steps: ${sim.unmaskSteps}`;
        },
        insight: "Masked diffusion achieves parallel decoding in nearly half as many passes as causal autoregression."
      },
      microCheck: {
        question: "How does Confident MDLM reduce inference latency relative to causal autoregressive decoding?",
        options: [
          "By unmasking multiple confident positions in parallel on each forward pass",
          "By skipping token embeddings completely",
          "By forcing random transitions regardless of context",
          "By training with zero sequence length"
        ],
        correctIndex: 0,
        explanation: "Parallel unmasking reveals several tokens per pass, decoupling inference steps from sequence length $L$."
      },
      takeaway: "MDLM decouples sequence length from forward-pass step count.",
      whyExplanation: "With six parallel budgets for eleven blanks, the model fills two slots per snapshot row instead of one, slashing NFE count from 11 to 6 while occasionally unmasking a low-confidence isolated token that drops validity to 73%.",
      formalization: {
        formula: "T_{\\text{inf}} \\ll L \\quad \\text{vs} \\quad T_{\\text{inf}} = O(L)",
        citations: ["sahoo2024mdlm", "vandenoord2017vqvae"]
      }
    },
    {
      id: "step-3",
      title: "Preventing VQ Codebook Collapse",
      body: "Now look at the discrete vocabulary that feeds physical-world tokenizers. On the right plot, 60 continuous blue dots sit in three clusters, while 8 purple codebook squares (`e0` to `e7`) begin poorly initialized in the bottom-left corner. Without rescue rules, only 2 codes win assignments and perplexity stalls at `1.89` out of `8.0`, starving downstream diffusion of expressive symbols. Enable **EMA Updates** (sliding active centroids toward assigned cluster means) and **Dead Reset** (teleporting unused codes onto active dots) to revive at least 5 codes.",
      tryPrompt: "Enable both EMA Updates and Dead Reset so at least 5 of 8 codebook vectors stay active.",
      presetPatch: { view: "vq", commitmentBeta: 0.5, useEma: false, deadReset: false, vqSteps: 20 },
      visibleControls: ["useEma", "deadReset", "commitmentBeta"],
      visibleLayers: ["vq"],
      focusHandles: ["d4-handle"],
      bridgePages: [
        {
          id: "bridge-3-mdlm-vq",
          kicker: "Concept Bridge: MDLM to VQ-VAE",
          title: "Why Discrete Diffusion Depends on Healthy VQ Codebooks",
          body: "In the previous steps, our grammar used four hand-built symbols, yet camera frames and robot joint trajectories start as continuous vectors. A VQ-VAE connects those two worlds by mapping each continuous latent vector $z(x)$ to its closest discrete entry $e_k$ in a finite codebook of size $K$ (here $K = 8$). That discrete index sequence is exactly what an MDLM masks and denoises. If six of eight entries go dead, the effective vocabulary shrinks sharply and the diffusion model loses fine-grained visual or motion detail.",
          callout: "Healthy EMA updates and dead-code resets preserve the full discrete vocabulary for MDLM."
        },
        {
          id: "bridge-3-revival",
          kicker: "Codebook Health",
          title: "Reviving Dead Discrete Embeddings",
          body: "Why can standard gradient descent never rescue a stranded centroid on its own? Nearest-neighbor lookup awards every data point exclusively to the single closest square, leaving unvisited squares with zero assigned samples and zero gradient forever. **Exponential Moving Average (EMA)** updates track smoothed running means $m_k^{(t)}$ of assigned blue dots, sliding active squares cleanly into cluster centers. Pairing EMA with **Dead Reset** checks for zero-count squares and teleports them near jittered active dots so all 8 codes participate.",
          callout: "Watch purple codebook squares leave the corner and cover all three blue latent clusters."
        }
      ],
      goal: {
        prompt: "Enable EMA Updates and Dead Reset so at least 5 of 8 codes are active.",
        check: (sim: LabD4Sim) => {
          const res = computeVqCodebook({ commitmentBeta: sim.commitmentBeta, useEma: sim.useEma, deadReset: sim.deadReset, steps: sim.vqSteps });
          return sim.view === "vq" && sim.useEma && sim.deadReset && res.activeCodes >= 5;
        },
        progressText: (sim: LabD4Sim) => {
          const res = computeVqCodebook({ commitmentBeta: sim.commitmentBeta, useEma: sim.useEma, deadReset: sim.deadReset, steps: sim.vqSteps });
          return `Active Codes: ${res.activeCodes}/8, EMA: ${sim.useEma ? "On" : "Off"}`;
        },
        insight: "EMA centroid tracking and dead-code revival spread codebook vectors across all latent modes."
      },
      microCheck: {
        question: "Why do unvisited VQ codebook vectors fail to recover under standard nearest-neighbor lookup alone?",
        options: [
          "Dead vectors receive zero assigned latents and therefore zero gradient updates",
          "Their commitment weight automatically drops to negative infinity",
          "They are masked out by causal left-to-right attention",
          "Their perplexity exceeds the total number of training samples"
        ],
        correctIndex: 0,
        explanation: "Because only the winning nearest codeword receives gradients on each sample, unused codewords stay starved unless revived."
      },
      takeaway: "EMA updates and dead-code resets prevent discrete vocabulary collapse.",
      whyExplanation: "EMA averages smoothly pull winning squares onto the centers of populated clusters, while Dead Reset rescues zero-count entries by re-seeding them onto active data points, lifting active count from 2/8 to 8/8 and cutting quantization MSE sharply.",
      formalization: {
        formula: "m_k^{(t)} = \\gamma m_k^{(t-1)} + (1-\\gamma) \\sum_{i \\in C_k} z_i",
        citations: ["vandenoord2017vqvae", "lippe2025uvadlc"]
      }
    },
    {
      id: "step-4",
      title: "Balancing Commitment Loss and Perplexity",
      body: "Even with healthy centroids, the encoder needs a leash so its continuous outputs $z(x)$ stay close to the discrete table. The **stop-gradient operator** $\\operatorname{sg}[\\cdot]$ acts as a one-way wall during backpropagation. The codebook term $\\|\\operatorname{sg}[z(x)] - e\\|_2^2$ moves $e$ toward frozen $z(x)$, while the **commitment penalty** $\\beta \\|z(x) - \\operatorname{sg}[e]\\|_2^2$ pulls $z(x)$ toward frozen $e$. Starting at heavy $\\beta = 1.20$, lower Commitment Beta to `0.40` or below to cut commitment loss from `0.086` to `0.029` while holding perplexity above `4.0`.",
      tryPrompt: "Lower Commitment Beta to 0.40 or below while keeping perplexity at least 4.0.",
      presetPatch: { view: "vq", commitmentBeta: 1.2, useEma: true, deadReset: true, vqSteps: 25 },
      visibleControls: ["commitmentBeta", "useEma", "deadReset"],
      visibleLayers: ["vq"],
      focusHandles: ["d4-handle"],
      bridgePages: [
        {
          id: "bridge-4",
          kicker: "Stop-Gradient Balance",
          title: "Tuning Commitment Strength Without Crushing Latents",
          body: "In a VQ-VAE, two losses must cooperate across a non-differentiable nearest-neighbor jump. The stop-gradient operator $\\operatorname{sg}[\\cdot]$ evaluates normally in the forward pass yet returns zero derivative backward, letting each term train one side cleanly without fighting the other. Weight $\\beta$ scales only the commitment penalty $\\beta \\|z(x) - \\operatorname{sg}[e]\\|_2^2$ pulling encoder latents toward frozen centroids. If $\\beta$ is too large, real encoder training collapses onto rigid spots; moderate $\\beta$ keeps commitment loss small while preserving expressive clustering.",
          callout: "Lower Commitment Beta and verify Commit Loss drops while Perplexity stays at 6.65."
        }
      ],
      goal: {
        prompt: "Lower Commitment Beta to 0.40 or below while keeping perplexity at least 4.0.",
        check: (sim: LabD4Sim) => {
          const res = computeVqCodebook({ commitmentBeta: sim.commitmentBeta, useEma: sim.useEma, deadReset: sim.deadReset, steps: sim.vqSteps });
          return sim.view === "vq" && sim.commitmentBeta <= 0.4 && res.perplexity >= 4.0;
        },
        progressText: (sim: LabD4Sim) => {
          const res = computeVqCodebook({ commitmentBeta: sim.commitmentBeta, useEma: sim.useEma, deadReset: sim.deadReset, steps: sim.vqSteps });
          return `Beta: ${sim.commitmentBeta.toFixed(2)}, Perplexity: ${res.perplexity.toFixed(2)}`;
        },
        insight: "Moderate commitment regularization keeps codebook assignments balanced and expressive."
      },
      microCheck: {
        question: "What role does the commitment term beta ||z(x) - sg[e]||^2 play in VQ-VAE training?",
        options: [
          "It prevents encoder outputs from drifting arbitrarily far from discrete codebook vectors",
          "It forces all codebook vectors to merge into one centroid",
          "It replaces the straight-through estimator with random unmasking",
          "It removes the reconstruction loss term completely"
        ],
        correctIndex: 0,
        explanation: "Because stop-gradient freezes codebook entry $e$, this term sends gradients solely to encoder output $z(x)$, keeping it committed near its chosen symbol."
      },
      takeaway: "Balanced commitment regularization aligns encoder variance with discrete codebook granularity.",
      whyExplanation: "Because the simulated blue clusters stay fixed here, reducing $\\beta$ scales Commit Loss straight down from 0.086 to 0.029 while Perplexity remains 6.65 and Quant MSE stays 0.072; in live encoder training, smaller $\\beta$ prevents over-constraining latent geometry.",
      formalization: {
        formula: "\\mathcal{L}_{\\text{VQ}} = \\|\\operatorname{sg}[z(x)] - e\\|_2^2 + \\beta \\|z(x) - \\operatorname{sg}[e]\\|_2^2",
        citations: ["vandenoord2017vqvae"]
      }
    }
  ],

  masteryQuiz: [
    {
      id: "q1",
      title: "Autoregressive vs Masked Diffusion",
      kicker: "Architecture Comparison",
      question: "Why do Masked Discrete Diffusion Language Models (MDLM) achieve faster inference than causal autoregressive models for long sequences?",
      options: [
        "They replace discrete tokens with continuous Gaussian velocity vectors.",
        "They unmask multiple confident tokens in parallel across iterative denoising passes rather than strictly one token at a time.",
        "They eliminate embedding layers and attention blocks completely.",
        "They require zero training examples compared to causal models."
      ],
      correctIndex: 1,
      hint: "Consider how many tokens are revealed per forward pass.",
      explanation: "MDLM permits parallel generation by unmasking multiple confident positions per iteration, reducing forward passes below sequence length $L$."
    },
    {
      id: "q2",
      title: "Random Unmasking Seams",
      kicker: "Diffusion Dynamics",
      question: "What causes phase-mismatch seams under random unmasking in the cyclic grammar $x_{i+1} = (x_i + 1) \\bmod 4$?",
      options: [
        "Sampling temperature is set exactly to zero.",
        "The discrete codebook contains too many active clusters.",
        "Isolated unmasked token islands choose conflicting cyclic offsets before colliding where they meet.",
        "The decoder enforces strict causal left-to-right masking."
      ],
      correctIndex: 2,
      hint: "Think about independent islands merging without shared context.",
      explanation: "Random unmasking reveals disconnected positions lacking neighbor context, creating incompatible cyclic offsets where islands merge."
    },
    {
      id: "q3",
      title: "VQ Codebook Collapse",
      kicker: "Vector Quantization",
      question: "What is codebook collapse in VQ-VAE models, and which mechanisms prevent it?",
      options: [
        "Encoder weights exploding; prevented by gradient clipping alone.",
        "Reconstruction loss hitting zero; prevented by adding Brownian noise.",
        "Sequence lengths exceeding context limits; prevented by causal masking.",
        "Codebook vectors becoming unvisited and dead; prevented by EMA centroid updates and dead-code resets."
      ],
      correctIndex: 3,
      hint: "Consider starved codewords receiving zero assignments.",
      explanation: "Codebook collapse happens when idle vectors receive zero assignments. EMA updates and dead-code resets reassign starved codes to active clusters."
    },
    {
      id: "q4",
      title: "Commitment Loss Role",
      kicker: "VQ Regularization",
      question: "What is the primary purpose of the commitment loss term $\\beta \\|z(x) - \\operatorname{sg}[e]\\|_2^2$ in a VQ-VAE?",
      options: [
        "To keep encoder outputs bound close to chosen codebook entries without differentiating through the codebook vector.",
        "To maximize codebook vector norms toward infinity.",
        "To convert discrete indices into continuous Gaussian flows.",
        "To anneal learning rates during parallel unmasking."
      ],
      correctIndex: 0,
      hint: "Look at how stop-gradient freezes e so gradients flow strictly into z(x).",
      explanation: "Because stop-gradient wraps $e$, the commitment penalty anchors encoder latents $z(x)$ to selected codebook entries while the first term updates $e$ separately."
    },
    {
      id: "q5",
      title: "Perplexity Metric",
      kicker: "Codebook Utilization",
      question: "What does a high VQ codebook perplexity close to codebook size $K$ indicate?",
      options: [
        "The ratio of encoder parameters to decoder parameters is very large.",
        "Codebook assignments are spread evenly across nearly all discrete entries without collapse.",
        "The average Euclidean distance between latent clusters is growing.",
        "The cyclic grammar error rate has reached its maximum."
      ],
      correctIndex: 1,
      hint: "Perplexity measures effective discrete vocabulary usage.",
      explanation: "Perplexity equals the exponential of assignment entropy; a value near $K$ indicates uniform utilization across the full discrete vocabulary."
    }
  ],

  diveDeeper: [
    {
      id: "dd-1",
      title: "Masked Discrete Diffusion Language Models (MDLM)",
      category: "architecture",
      markdown: "Masked Discrete Diffusion Language Models formulate generative modeling over discrete token spaces by defining forward corruption as an absorbing Markov chain transitioning tokens to `[MASK]`. The reverse process denoises by predicting original token distributions conditioned on unmasked context, bridging non-autoregressive parallel generation and categorical sequence modeling.",
      formula: "q(x_t \\mid x_0) = \\operatorname{Cat}(x_t; \\alpha_t x_0 + (1-\\alpha_t) m)",
      citations: ["sahoo2024mdlm"]
    },
    {
      id: "dd-2",
      title: "Neural Discrete Representation Learning (VQ-VAE)",
      category: "theory",
      markdown: "Vector Quantized Variational Autoencoders augment continuous autoencoders with a discrete bottleneck. By mapping encoder outputs to the nearest embedding in a finite codebook, VQ-VAEs avoid posterior collapse and produce discrete token vocabularies suitable for both autoregressive transformers and masked discrete diffusion.",
      formula: "e_k = \\arg\\min_j \\|z_e(x) - e_j\\|_2",
      citations: ["vandenoord2017vqvae"]
    },
    {
      id: "dd-3",
      title: "Unified Variational Diffusion & Codebook Dynamics",
      category: "systems",
      markdown: "Modern generative frameworks unify continuous score-based models, discrete absorbing diffusion, and vector quantization under variational energy bounds. Maintaining active, high-perplexity codebooks through EMA updates and dead-code resets is essential whenever discrete diffusion models tokenize multimodal perception and embodied actions.",
      formula: "\\mathcal{L}_{\\text{total}} = \\mathcal{L}_{\\text{recon}} + \\beta \\mathcal{L}_{\\text{commit}} + \\lambda \\mathcal{L}_{\\text{diffusion}}",
      citations: ["lippe2025uvadlc"]
    }
  ],

  initSim: (params: LabParams) => toSimParams(params),
  resetSim: (sim: LabD4Sim, params: LabParams) => {
    Object.assign(sim, toSimParams(params));
  },

  getHandles: (safe: SafeRect, state: LabRenderState<LabD4Sim>): DragHandle[] => {
    syncSimWithParams(state.sim, state.params);
    const sim = state.sim;
    const layout = getD4LeftLayout(safe);
    const { track, isCompact } = layout;

    const frac =
      sim.view === "unmask"
        ? clamp((sim.unmaskSteps - 2) / Math.max(1, sim.lengthL - 2), 0, 1)
        : clamp((sim.commitmentBeta - 0.05) / 1.45, 0, 1);

    const handleX = track.x0 + frac * Math.max(1, track.x1 - track.x0);
    return [
      {
        id: "d4-handle",
        x: clamp(handleX, track.x0, track.x1),
        y: track.y,
        radius: isCompact ? 7 : 9,
        label: isCompact
          ? undefined
          : sim.view === "unmask"
            ? `Steps: ${sim.unmaskSteps}`
            : `Beta: ${sim.commitmentBeta.toFixed(2)}`
      }
    ];
  },

  onDrag: (handleId: string, pointer: PointerCtx, sim: LabD4Sim) => {
    if (handleId === "d4-handle") {
      const { track } = getD4LeftLayout(pointer.safe);
      const frac = clamp((pointer.x - track.x0) / Math.max(1, track.x1 - track.x0), 0, 1);
      if (sim.view === "unmask") {
        const nextSteps = clamp(Math.round(2 + frac * (sim.lengthL - 2)), 2, sim.lengthL);
        sim.unmaskSteps = nextSteps;
        sim.lastParamsKey = buildParamsKey({
          view: sim.view,
          mode: sim.mode,
          lengthL: sim.lengthL,
          unmaskSteps: sim.unmaskSteps,
          temp: sim.temp,
          commitmentBeta: sim.commitmentBeta,
          useEma: sim.useEma,
          deadReset: sim.deadReset,
          vqSteps: sim.vqSteps
        });
        pointer.setParam?.("unmaskSteps", nextSteps);
      } else {
        const nextBeta = clamp(Number((0.05 + Math.round((frac * 1.45) / 0.05) * 0.05).toFixed(2)), 0.05, 1.5);
        sim.commitmentBeta = nextBeta;
        sim.lastParamsKey = buildParamsKey({
          view: sim.view,
          mode: sim.mode,
          lengthL: sim.lengthL,
          unmaskSteps: sim.unmaskSteps,
          temp: sim.temp,
          commitmentBeta: sim.commitmentBeta,
          useEma: sim.useEma,
          deadReset: sim.deadReset,
          vqSteps: sim.vqSteps
        });
        pointer.setParam?.("commitmentBeta", nextBeta);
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

    ctx.save();
    ctx.clearRect(0, 0, safe.fullW, safe.fullH);

    const title = sim.view === "unmask" ? "Masked Discrete Diffusion & AR" : "VQ Codebook Dynamics";
    const panels = computeResponsiveTwoPanels(safe, true, true);
    const left = drawPanelFrame(ctx, panels.left.x, panels.left.y, panels.left.w, panels.left.h, title, undefined, PALETTE.blue);
    const right = drawPanelFrame(ctx, panels.right.x, panels.right.y, panels.right.w, panels.right.h, sim.view === "unmask" ? "Token Snapshot Trajectory" : "Codebook Latent Space", undefined, PALETTE.purple);

    const layout = getD4LeftLayout(safe);
    const { isCompact, contentMaxY, track } = layout;

    if (sim.view === "unmask") {
      const res = computeArVsMaskedDiffusion({
        lengthL: sim.lengthL,
        unmaskSteps: sim.unmaskSteps,
        temp: sim.temp,
        mode: sim.mode
      });

      const modeText = sim.mode === "ar" ? "Causal AR" : sim.mode === "masked_random" ? "Random MDLM" : "Confident MDLM";

      ctx.save();
      ctx.beginPath();
      ctx.rect(left.x, left.y, left.w, Math.max(20, contentMaxY - left.y));
      ctx.clip();

      ctx.fillStyle = PALETTE.sub;
      ctx.font = isCompact ? "600 9.5px sans-serif" : "600 11px sans-serif";
      ctx.fillText(`L = ${sim.lengthL}  |  Steps = ${sim.unmaskSteps}  |  T = ${sim.temp.toFixed(1)}`, left.x + 8, left.y + (isCompact ? 10 : 14));

      if (isCompact) {
        drawPillLabel(ctx, `Steps: ${sim.unmaskSteps}`, left.x + left.w - 4, left.y + 10, {
          align: "right",
          color: PALETTE.blue,
          border: PALETTE.blue + "55",
          font: "600 9px ui-monospace, monospace",
          padX: 5,
          padY: 2,
          bounds: left
        });
      }

      ctx.fillStyle = PALETTE.blue;
      ctx.font = isCompact ? "600 10px sans-serif" : "600 11.5px sans-serif";
      ctx.fillText(`Engine: ${modeText}  (${(res.grammarValidity * 100).toFixed(0)}% valid)`, left.x + 8, left.y + (isCompact ? 24 : 32));

      const boxY = left.y + (isCompact ? 34 : 44);
      const boxH = Math.min(44, Math.max(28, contentMaxY - boxY - 6));
      if (boxH >= 28 && boxY + boxH <= contentMaxY + 2) {
        ctx.fillStyle = PALETTE.soft;
        ctx.fillRect(left.x + 8, boxY, Math.max(60, left.w - 16), boxH);
        ctx.strokeStyle = PALETTE.line;
        ctx.strokeRect(left.x + 8, boxY, Math.max(60, left.w - 16), boxH);

        ctx.fillStyle = PALETTE.ink;
        ctx.font = isCompact ? "bold 9.5px sans-serif" : "bold 10.5px sans-serif";
        ctx.fillText("Rule: x[i+1] = (x[i] + 1) mod 4", left.x + 14, boxY + (boxH < 36 ? 12 : 15));
        ctx.fillStyle = PALETTE.sub;
        ctx.font = isCompact ? "8.5px monospace" : "9.5px monospace";
        ctx.fillText("Cycle 0->1->2->3->0  (- = MASK)", left.x + 14, boxY + (boxH < 36 ? 24 : 31));
      }

      // On non-compact viewports, fill middle space with step confidence & mask fraction bars
      const chartTop = boxY + boxH + 10;
      const chartH = contentMaxY - chartTop - 6;
      if (!isCompact && chartH >= 52 && res.maskFractionHistory.length > 1) {
        ctx.fillStyle = "#fafbfc";
        ctx.fillRect(left.x + 8, chartTop, left.w - 16, chartH);
        ctx.strokeStyle = PALETTE.line;
        ctx.strokeRect(left.x + 8, chartTop, left.w - 16, chartH);

        ctx.fillStyle = PALETTE.ink;
        ctx.font = "600 10px sans-serif";
        ctx.fillText("Masked Fraction & Mean Confidence by Step", left.x + 14, chartTop + 13);

        const bars = res.maskFractionHistory.length;
        const yAxisW = 24;
        const plotX = left.x + 12 + yAxisW;
        const innerW = Math.max(40, left.w - 24 - yAxisW);
        const colW = innerW / bars;
        const barW = Math.min(18, colW * 0.6);
        const baseY = chartTop + chartH - 14;
        const maxH = Math.max(12, chartH - 34);

        ctx.fillStyle = PALETTE.mute;
        ctx.font = "8.5px ui-monospace, monospace";
        ctx.textAlign = "right";
        ctx.textBaseline = "middle";
        ctx.fillText("1.0", plotX - 4, baseY - maxH);
        if (maxH >= 36) {
          ctx.fillText("0.5", plotX - 4, baseY - maxH * 0.5);
        }
        ctx.fillText("0.0", plotX - 4, baseY);

        res.maskFractionHistory.forEach((mf, idx) => {
          const bx = plotX + idx * colW + (colW - barW) * 0.5;
          const bh = mf * maxH;
          ctx.fillStyle = "rgba(98, 80, 214, 0.35)";
          ctx.fillRect(bx, baseY - bh, barW, bh);

          const conf = res.stepConfidences[idx] ?? 1;
          const cy = baseY - conf * maxH;
          ctx.fillStyle = PALETTE.blue;
          ctx.beginPath();
          ctx.arc(bx + barW * 0.5, cy, 3, 0, Math.PI * 2);
          ctx.fill();

          if (bars <= 13 || idx % 2 === 0) {
            ctx.fillStyle = PALETTE.sub;
            ctx.font = "8.5px monospace";
            ctx.textAlign = "center";
            ctx.textBaseline = "alphabetic";
            ctx.fillText(`S${idx}`, bx + barW * 0.5, chartTop + chartH - 4);
          }
        });
        ctx.textAlign = "left";
      }
      ctx.restore();

      // Dedicated bottom slider track inside left panel (guaranteed below contentMaxY)
      ctx.strokeStyle = PALETTE.line;
      ctx.lineWidth = 2.5;
      ctx.beginPath();
      ctx.moveTo(track.x0, track.y);
      ctx.lineTo(track.x1, track.y);
      ctx.stroke();
      ctx.lineWidth = 1;

      ctx.fillStyle = PALETTE.sub;
      ctx.font = "9px monospace";
      ctx.textAlign = "right";
      ctx.fillText("2", track.x0 - 6, track.y + 3);
      ctx.textAlign = "left";
      ctx.fillText(String(sim.lengthL), track.x1 + 6, track.y + 3);

      // Right panel: Token snapshots over time
      ctx.save();
      ctx.beginPath();
      ctx.rect(right.x, right.y, right.w, right.h);
      ctx.clip();

      ctx.fillStyle = PALETTE.ink;
      ctx.font = isCompact ? "600 10px sans-serif" : "600 11.5px sans-serif";
      ctx.fillText(`Snapshots (${res.snapshots.length} rows)`, right.x + 10, right.y + 13);

      const startY = right.y + 22;
      const rowH = Math.min(24, Math.max(10, (right.h - 28) / Math.max(1, res.snapshots.length)));
      const labelW = 26;
      const gap = 2;
      const cellW = Math.max(8, Math.min(30, (right.w - labelW - 20 - gap * (sim.lengthL - 1)) / sim.lengthL));

      res.snapshots.forEach((snap, stepIdx) => {
        const y = startY + stepIdx * rowH;
        if (y + rowH > right.y + right.h - 3) return;

        ctx.fillStyle = PALETTE.sub;
        ctx.font = "9px monospace";
        ctx.fillText(`S${stepIdx}`, right.x + 8, y + rowH * 0.66);

        snap.forEach((tok, i) => {
          const x = right.x + 10 + labelW + i * (cellW + gap);
          const isMask = tok === -1;
          ctx.fillStyle = isMask ? "#e2e8f0" : tok === 0 ? "#93c5fd" : tok === 1 ? "#c4b5fd" : tok === 2 ? "#fde68a" : "#fca5a5";
          ctx.fillRect(x, y + 1, cellW, Math.max(7, rowH - 3));
          ctx.strokeStyle = PALETTE.line;
          ctx.strokeRect(x, y + 1, cellW, Math.max(7, rowH - 3));

          if (cellW >= 11 && rowH >= 12) {
            ctx.fillStyle = PALETTE.ink;
            ctx.font = "600 9px monospace";
            ctx.textAlign = "center";
            ctx.fillText(isMask ? "-" : String(tok), x + cellW * 0.5, y + rowH * 0.68);
            ctx.textAlign = "left";
          }

          // Highlight cyclic phase-mismatch seams between adjacent unmasked tokens
          if (i < snap.length - 1) {
            const nextTok = snap[i + 1];
            if (tok !== -1 && nextTok !== -1 && (nextTok - tok + 4) % 4 !== 1) {
              ctx.fillStyle = PALETTE.red;
              ctx.fillRect(x + cellW, y + 1, Math.max(2, gap), Math.max(7, rowH - 3));
            }
          }
        });
      });

      ctx.restore();
    } else {
      // VQ View
      const vqRes = computeVqCodebook({
        commitmentBeta: sim.commitmentBeta,
        useEma: sim.useEma,
        deadReset: sim.deadReset,
        steps: sim.vqSteps
      });

      ctx.save();
      ctx.beginPath();
      ctx.rect(left.x, left.y, left.w, Math.max(20, contentMaxY - left.y));
      ctx.clip();

      ctx.fillStyle = PALETTE.sub;
      ctx.font = isCompact ? "600 9.5px sans-serif" : "600 11px sans-serif";
      ctx.fillText(`Beta = ${sim.commitmentBeta.toFixed(2)}  |  EMA = ${sim.useEma ? "On" : "Off"}  |  Reset = ${sim.deadReset ? "On" : "Off"}`, left.x + 8, left.y + (isCompact ? 10 : 14));

      if (isCompact) {
        drawPillLabel(ctx, `Beta: ${sim.commitmentBeta.toFixed(2)}`, left.x + left.w - 4, left.y + 10, {
          align: "right",
          color: PALETTE.purple,
          border: PALETTE.purple + "55",
          font: "600 9px ui-monospace, monospace",
          padX: 5,
          padY: 2,
          bounds: left
        });
      }

      const activeY = left.y + (isCompact ? 23 : 34);
      if (activeY + 2 <= contentMaxY) {
        ctx.fillStyle = vqRes.activeCodes >= 5 ? PALETTE.green : PALETTE.orange;
        ctx.font = isCompact ? "bold 10px sans-serif" : "bold 12px sans-serif";
        ctx.fillText(`Active Codes: ${vqRes.activeCodes} / 8`, left.x + 8, activeY);
      }

      const perpY = left.y + (isCompact ? 35 : 54);
      if (perpY + 2 <= contentMaxY) {
        ctx.fillStyle = PALETTE.ink;
        ctx.font = isCompact ? "600 9.5px sans-serif" : "600 11px sans-serif";
        ctx.fillText(`Perplexity: ${vqRes.perplexity.toFixed(2)}   |   Quant MSE: ${vqRes.quantizationMse.toFixed(3)}`, left.x + 8, perpY);
      }

      const commitY = left.y + (isCompact ? 47 : 72);
      if (commitY + 2 <= contentMaxY) {
        ctx.fillStyle = PALETTE.sub;
        ctx.font = isCompact ? "600 9.5px sans-serif" : "600 11px sans-serif";
        ctx.fillText(`Commitment Loss: ${vqRes.commitmentLoss.toFixed(3)}`, left.x + 8, commitY);
      }

      // Perplexity history chart on non-compact viewports
      const histTop = left.y + 84;
      const histH = contentMaxY - histTop - 6;
      if (!isCompact && histH >= 52 && vqRes.perplexityHistory.length > 1) {
        ctx.fillStyle = "#fafbfc";
        ctx.fillRect(left.x + 8, histTop, left.w - 16, histH);
        ctx.strokeStyle = PALETTE.line;
        ctx.strokeRect(left.x + 8, histTop, left.w - 16, histH);

        ctx.fillStyle = PALETTE.ink;
        ctx.font = "600 10px sans-serif";
        ctx.fillText("Codebook Perplexity Across Training Steps (max 8.0)", left.x + 14, histTop + 13);

        const px0 = left.x + 16;
        const px1 = left.x + left.w - 16;
        const py0 = histTop + 22;
        const py1 = histTop + histH - 10;

        ctx.strokeStyle = PALETTE.purple;
        ctx.lineWidth = 2;
        ctx.beginPath();
        vqRes.perplexityHistory.forEach((perp, idx) => {
          const x = px0 + (idx / Math.max(1, vqRes.perplexityHistory.length - 1)) * (px1 - px0);
          const y = py1 - clamp((perp - 1) / 7, 0, 1) * Math.max(10, py1 - py0);
          if (idx === 0) ctx.moveTo(x, y);
          else ctx.lineTo(x, y);
        });
        ctx.stroke();
        ctx.lineWidth = 1;
      }
      ctx.restore();

      // Dedicated bottom slider track for Commitment Beta
      ctx.strokeStyle = PALETTE.line;
      ctx.lineWidth = 2.5;
      ctx.beginPath();
      ctx.moveTo(track.x0, track.y);
      ctx.lineTo(track.x1, track.y);
      ctx.stroke();
      ctx.lineWidth = 1;

      ctx.fillStyle = PALETTE.sub;
      ctx.font = "9px monospace";
      ctx.textAlign = "right";
      ctx.fillText("0.05", track.x0 - 5, track.y + 3);
      ctx.textAlign = "left";
      ctx.fillText("1.50", track.x1 + 5, track.y + 3);

      // Right panel: scatter plot of latents & codebook centroids
      ctx.fillStyle = PALETTE.ink;
      ctx.font = isCompact ? "600 10px sans-serif" : "600 11.5px sans-serif";
      ctx.fillText("Latent Clouds (Blue) & Codebook Centroids (Purple)", right.x + 10, right.y + 13);

      const plotX = right.x + 10;
      const plotY = right.y + 22;
      const plotW = Math.max(50, right.w - 20);
      const plotH = Math.max(50, right.h - 28);

      ctx.fillStyle = "#ffffff";
      ctx.fillRect(plotX, plotY, plotW, plotH);
      ctx.strokeStyle = PALETTE.line;
      ctx.strokeRect(plotX, plotY, plotW, plotH);

      ctx.save();
      ctx.beginPath();
      ctx.rect(plotX, plotY, plotW, plotH);
      ctx.clip();

      const toScreen = (v: [number, number]): [number, number] => {
        const sx = plotX + clamp((v[0] + 3) / 6, 0.05, 0.95) * plotW;
        const sy = plotY + plotH - clamp((v[1] + 3) / 6, 0.05, 0.95) * plotH;
        return [sx, sy];
      };

      vqRes.latents.forEach((lat) => {
        const [sx, sy] = toScreen(lat);
        ctx.fillStyle = "rgba(59, 130, 246, 0.42)";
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
        const collides = placedLabels.some((pt) => Math.abs(pt.x - lx) < 18 && Math.abs(pt.y - ly) < 12);
        if (!collides && (!isCompact || k % 2 === 0)) {
          ctx.fillStyle = PALETTE.ink;
          ctx.font = "9px monospace";
          ctx.fillText(`e${k}`, lx, ly);
          placedLabels.push({ x: lx, y: ly });
        }
      });
      ctx.restore();
    }

    ctx.restore();

    const handles = labD4AutoregressiveMaskedDiffusion.getHandles
      ? labD4AutoregressiveMaskedDiffusion.getHandles(safe, state)
      : [];
    for (const h of handles) {
      drawDragHandle(ctx, h, {
        hovered: isHandleFocused(state, h.id) || state.hoveredHandle === h.id,
        active: state.activeHandle === h.id,
        accent: sim.view === "vq" ? PALETTE.purple : PALETTE.blue,
        labelOffsetY: -18,
        bounds: panels.left
      });
    }
  },

  Inspector: LabD4Inspector
};
