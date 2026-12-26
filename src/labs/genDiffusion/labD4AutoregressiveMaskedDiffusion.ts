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
      body: "Imagine assembling a 12-piece interlocking mosaic strip with a partner. If you place pieces strictly one by one from left to right, the pattern always aligns, yet finishing a long strip takes forever. If instead two people fill opposite ends at the same time without talking, their tiles collide awkwardly in the middle. Discrete sequence models in language and robotics face that exact speed-versus-consistency puzzle across $L = 12$ symbols.\n\nHere, a valid sequence obeys a simple 4-beat cyclic rule, $x_{i+1} = (x_i + 1) \\bmod 4$, stepping around $0 \\to 1 \\to 2 \\to 3 \\to 0$ starting from fixed anchor $x_0 = 0$. On the left (top on mobile), you see the grammar box, the active `Random` decoding mode, a bar chart of masked fraction (purple) with step confidence (blue dots), and a bottom step slider. On the right (bottom on mobile), snapshot rows `S0` through `S6` show grey masked blanks (`-`) revealing into colored tokens `0..3`. Thin red vertical bars flag **phase-mismatch seams** wherever two independently guessed islands clash. Next, we compare this parallel guesser against classic left-to-right decoding.",
      callout: "Two unmasked token islands with conflicting cyclic offsets collide at a red phase-mismatch seam when they meet.",
      presetPatch: { view: "unmask", mode: "masked_random", unmaskSteps: 6, temp: 0.9 }
    },
    {
      id: "intro-2",
      kicker: "Autoregressive Baseline",
      title: "Causal Factorization and Sequential Latency",
      body: "Slide 1 showed how filling disconnected slots in parallel creates red clash seams. Standard large language models avoid seams completely with **Causal Autoregressive (AR)** decoding, which splits the joint probability of $L$ tokens into a chain of one-step predictions: $P(x_1, \\dots, x_L) = \\prod_i P(x_i \\mid x_{<i})$. Each new token $x_i$ reads all earlier tokens $x_{<i}$ before choosing its symbol, marching strictly left to right from anchor $x_0$.\n\nWhy does AR produce spotless `100%` valid sequences on screen? Because every new blank always touches an already revealed left neighbor, so uncertainty collapses and zero red seams ever appear. Unlike the continuous vector flows in [Lab D.3](#lab=score-sdes-probability-flow-cfg-dit), discrete AR never needs continuous noise schedules. The catch is linear latency: filling 11 blanks after $x_0$ demands 11 sequential forward passes, or $\\mathcal{O}(L)$ **Number of Function Evaluations (NFE)**, which bottlenecks long video, audio, or multi-step robot action sequences. Next, we see how discrete diffusion breaks that one-token-per-pass lock.",
      callout: "Causal left-to-right decoding guarantees zero seams at the cost of O(L) sequential forward passes.",
      presetPatch: { view: "unmask", mode: "ar", unmaskSteps: 12 }
    },
    {
      id: "intro-3",
      kicker: "Masked Diffusion",
      title: "Absorbing-State MDLM Dynamics",
      body: "Slide 2 showed that causal AR guarantees zero seams yet scales linearly with sequence length $L$. Could we bring parallel diffusion from [Lab D.3](#lab=score-sdes-probability-flow-cfg-dit) into discrete symbols? Continuous diffusion adds Gaussian static to vectors, yet discrete token IDs have no meaningful halfway point between token `1` and token `2`. **Masked Discrete Diffusion Language Models (MDLM)** solve that problem with an **absorbing `[MASK]` state** (drawn as grey `-` cells on screen).\n\nIn the forward corruption direction, tokens randomly flip into `[MASK]` and stay blank once masked, just like ink blotting out words on a page. Starting from anchor $x_0$ at row `S0`, each reverse denoising pass feeds the partially unmasked sequence through a bidirectional Transformer that predicts categorical probabilities for every remaining blank simultaneously. That allows MDLM to unmask multiple tokens in parallel inside a fixed budget smaller than $L$, trading strict left-to-right ordering for much lower latency. Next, we discover why *which* blanks you unmask first makes all the difference.",
      callout: "Replacing Gaussian noise with an absorbing [MASK] state enables parallel multi-token decoding in discrete spaces.",
      presetPatch: { view: "unmask", mode: "masked_random", unmaskSteps: 6 }
    },
    {
      id: "intro-4",
      kicker: "Decoding Strategies",
      title: "Random Seams vs Confident Propagation",
      body: "Slide 3 unlocked parallel multi-token unmasking, yet `Random` mode still leaves red phase-mismatch seams. Why? Look closely at an isolated blank sitting far away from anchor $x_0$: because neither neighbor is revealed yet, all four symbols `{0, 1, 2, 3}` look equally plausible. That flat distribution carries maximum **Shannon entropy** (maximum uncertainty, see [Lab M.1](#lab=bayes-decision-kl-divergence)), so random unmasking rolls a blind four-sided die and plants an island with the wrong cyclic phase.\n\n**Confident unmasking** fixes this by scoring every blank slot's top-token probability and revealing the lowest-entropy (highest-confidence) slots first. Because blanks touching known tokens know their exact cyclic successor, confidence grows outward in a coherent wave from known anchors! At `6` passes (`S0` to `S6`) on screen, `Confident` cuts NFE nearly in half compared to AR while outperforming `Random` (`73%` valid vs `64%`), and hits `100%` validity whenever enough neighbor propagation passes are given. Next, we ask how continuous images and robot motions turn into discrete tokens in the first place.",
      callout: "Confidence-guided unmasking expands outward from known neighbors to avoid blind isolated phase guesses.",
      presetPatch: { view: "unmask", mode: "masked_confident", unmaskSteps: 6 }
    },
    {
      id: "intro-5",
      kicker: "Vector Quantization",
      title: "VQ-VAE Codebook Collapse and Perplexity",
      body: "Slides 1 through 4 assumed our world already came as neat discrete tokens `0, 1, 2, 3`, whereas real camera frames and robot joint angles start as continuous vectors. A **Vector-Quantized Variational Autoencoder (VQ-VAE)** bridges continuous perception to discrete diffusion by snapping each continuous encoder vector $z(x)$ (blue dots on the right) onto its nearest neighbor among $K = 8$ learnable purple **codebook centroids** $e_k$. Because nearest-neighbor lookup is a flat staircase with zero slope, training uses the **straight-through estimator** to copy gradients directly from $e_k$ back to $z(x)$.\n\nA classic training failure lurks here: any centroid initialized far from data wins zero points, gets zero gradients, and freezes forever (**codebook collapse**, an optimization artifact that shrinks the effective vocabulary). We monitor vocabulary health using **codebook perplexity** $\\exp(H[p])$, where $H[p]$ is assignment entropy: `8.0` means all 8 symbols share usage equally, while `1.0` means complete collapse onto one symbol. Notice on screen how healthy stabilization spreads purple squares across all three blue clusters (connects to [Lab M.1](#lab=bayes-decision-kl-divergence) and [Lab 4.7](#lab=genie-lam-cosmos-jepa-internals)). Next, you take the controls starting with masked decoding.",
      callout: "Healthy codebooks keep all 8 discrete symbols active so downstream discrete diffusion retains full expressive capacity.",
      presetPatch: { view: "vq", commitmentBeta: 0.25, useEma: true, deadReset: true, vqSteps: 25 }
    }
  ],

  steps: [
    {
      id: "step-1",
      title: "From Random Seams to Confident MDLM",
      body: "Let us test the phase-collision puzzle from Slides 1 and 4 directly on the live snapshot grid. Every valid strip must follow the 4-beat cyclic clock $x_{i+1} = (x_i + 1) \\bmod 4$ outward from anchor $x_0$. On the right, rows `S0` through `S11` currently run in `Random` unmasking mode, leaving red vertical seam bars and holding `Grammar Valid` down at `64%` even with `11` passes available.\n\nWhy do seams survive even when plenty of passes are allowed? Because `Random` ignores predictive uncertainty and unmasks isolated cells far from $x_0$, forcing blind guesses that later collide when islands merge. Switch to uncertainty-aware unmasking while keeping the step budget intact so each pass picks the highest-confidence blank adjacent to known context, removing every red seam and lifting `Grammar Valid` to `100%`.",
      tryPrompt: "Switch from blind random unmasking to uncertainty-aware unmasking so context propagates coherently from the anchor and Grammar Valid reaches 100%.",
      presetPatch: { view: "unmask", mode: "masked_random", unmaskSteps: 11, temp: 0.9 },
      visibleControls: ["mode", "unmaskSteps"],
      visibleLayers: ["unmask"],
      focusHandles: ["d4-handle"],
      goal: {
        prompt: "Eliminate every red phase-mismatch seam using uncertainty-guided unmasking so Grammar Valid reaches 100%.",
        hint: "Change Mode from Random to Confident so the model unmasks low-entropy neighbor-anchored positions instead of isolated blanks.",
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
        question: "Under the cyclic mod-4 grammar starting from anchor $x_0 = 0$, why does `Random` unmasking still produce red phase-mismatch seams even when given `11` denoising steps?",
        options: [
          "Random mode always decodes strictly left to right from index 0, causing drift.",
          "Random mode unmasks isolated blanks that lack unmasked neighbors and therefore hold flat uniform uncertainty across `{0, 1, 2, 3}`, planting conflicting phase islands that clash when they meet.",
          "Random mode leaves anchor token $x_0$ permanently masked until the final step.",
          "Random mode converts discrete tokens into continuous Gaussian noise."
        ],
        correctIndex: 1,
        hint: "Ask what information an isolated `[MASK]` cell far from $x_0$ has when asked to pick among `0, 1, 2, 3`.",
        explanation: "An isolated blank with masked neighbors on both sides has uniform `0.25` probability across all four values. Guessing blindly creates misaligned cyclic islands that collide at seams when they eventually touch."
      },
      takeaway: "Confidence-guided unmasking expands context coherently from known anchors, eliminating blind phase collisions.",
      whyExplanation: "You just replaced blind island guessing with coherent anchor propagation. Blanks adjacent to an already revealed symbol have peaked, low-entropy distributions (`0.92` confidence) instead of a flat four-way guess (`0.25`), so selecting the most confident slot grows one unified wave outward from $x_0$ and wipes out every red seam.",
      formalization: {
        formula: "i^* = \\arg\\max_{i \\in \\mathcal{M}} \\text{Conf}(x_i \\mid x_{\\backslash \\mathcal{M}}), \\quad x_{i+1} = (x_i + 1) \\bmod 4",
        citations: ["sahoo2024mdlm"]
      }
    },
    {
      id: "step-2",
      title: "Comparing Causal AR and Masked Diffusion",
      body: "Step 1 showed how `Confident` MDLM matches `100%` validity when given one pass per blank. Now look at the baseline on screen: `Causal AR` starts with `11` sequential passes (`S0` through `S11`) to fill 11 blanks after $x_0$. Although causal decoding always hits `100%` validity, running one full Transformer forward pass per token scales latency linearly as $\\mathcal{O}(L)$, becoming sluggish on long token streams.\n\n**Masked Discrete Diffusion** breaks that one-token-per-pass bottleneck by revealing multiple blanks simultaneously on every pass. Switch away from sequential causal decoding to confidence-guided parallel unmasking and compress the step budget down to at most half the sequence length so multiple slots resolve per row, shrinking the right snapshot table vertically while revealing the real-world tradeoff between speed and occasional seams.",
      tryPrompt: "Leave sequential Causal AR behind by switching to Confident parallel unmasking and compressing the pass budget to at most half the sequence length.",
      presetPatch: { view: "unmask", mode: "ar", unmaskSteps: 11, temp: 0.9 },
      visibleControls: ["mode", "unmaskSteps"],
      visibleLayers: ["unmask"],
      focusHandles: ["d4-handle"],
      bridgePages: [
        {
          id: "bridge-2",
          kicker: "Parallel Decoding",
          title: "Decoupling Sequence Length from Inference Steps",
          body: "If Causal AR already guarantees `100%` grammar validity with zero red seams, why bother building Masked Discrete Diffusion at all? Because AR must run one sequential neural forward pass for every single generated symbol, tying inference latency and NFE count linearly to sequence length $L$.\n\nParallel masked diffusion decouples step count from sequence length by unmasking several high-confidence positions inside every single forward pass. That cuts total NFE sharply on long sequences, though pushing parallelism too aggressively can force an isolated low-confidence slot to reveal early and introduce a seam. Next, compress the pass budget directly to observe both the speedup and the tradeoff.",
          callout: "Watch the snapshot table shrink vertically as parallel passes reveal multiple tokens per forward step."
        }
      ],
      goal: {
        prompt: "Switch to confidence-guided parallel unmasking and compress the decoding pass budget to at most half the sequence length.",
        hint: "Select Confident mode and pull the bottom step handle or Unmask Steps slider leftward until the budget reaches half of L = 12 (7 snapshot rows or fewer).",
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
        question: "A speech and action model must generate `256` discrete tokens per second. Why can a Masked Discrete Diffusion model hit tight latency targets that a Causal AR model of identical parameter count misses?",
        options: [
          "MDLM unmasks multiple confident token positions in parallel during each bidirectional forward pass, decoupling NFE step count from sequence length $L$.",
          "MDLM deletes the token embedding and attention layers completely at test time.",
          "MDLM forces random token transitions without reading any surrounding context.",
          "MDLM reduces sequence length $L$ to `1` before running inference."
        ],
        correctIndex: 0,
        hint: "Count how many new tokens get revealed per Transformer forward pass in AR versus parallel MDLM.",
        explanation: "Causal AR generates strictly one token per pass ($\\mathcal{O}(L)$ NFE), whereas MDLM reveals batches of high-confidence slots per pass so $T_{\\text{inf}} \\ll L$."
      },
      takeaway: "Masked discrete diffusion decouples inference forward-pass count from sequence length at an honest speed-versus-consistency tradeoff.",
      whyExplanation: "You just decoupled forward-pass count from sequence length firsthand. Shrinking the step budget to half the sequence length forces each parallel pass to reveal two blanks instead of one, slashing NFE count nearly in half compared to Causal AR (`6` vs `11`) while exposing why revealing a second isolated slot before neighbors arrive can introduce an occasional seam (`73%` validity).",
      formalization: {
        formula: "T_{\\text{inf}} \\ll L \\quad \\text{vs} \\quad T_{\\text{inf}} = O(L)",
        citations: ["sahoo2024mdlm", "vandenoord2017vqvae"]
      }
    },
    {
      id: "step-3",
      title: "Preventing VQ Codebook Collapse",
      body: "Now let us inspect the discrete tokenizer that converts continuous sensor or image features into the symbols fed to AR and MDLM models. On the right scatter plot, `60` continuous blue latent vectors cluster into three groups, while `8` purple codebook squares (`e0` through `e7`) start poorly initialized in the bottom-left corner. Without stabilization, only `2` of `8` centroids win nearest-neighbor assignments, stranding the other `6` as dead codes and pinning codebook perplexity at `1.89` out of `8.0`.\n\nWhy does naive gradient descent never rescue those stranded squares? Because nearest-neighbor lookup sends zero points and zero gradients to any losing centroid! Turn on both stabilization mechanisms (**EMA Updates** to slide active centroids smoothly toward assigned cluster means, and **Dead Reset** to teleport zero-count centroids onto jittered active dots) so the purple squares populate all three blue clusters and revive a clear majority of the 8 discrete codes.",
      tryPrompt: "Activate both codebook stabilization mechanisms so stranded purple centroids migrate into all three blue latent clusters and revive a majority of the 8 codes.",
      presetPatch: { view: "vq", commitmentBeta: 0.5, useEma: false, deadReset: false, vqSteps: 20 },
      visibleControls: ["useEma", "deadReset", "commitmentBeta"],
      visibleLayers: ["vq"],
      focusHandles: ["d4-handle"],
      bridgePages: [
        {
          id: "bridge-3-mdlm-vq",
          kicker: "Concept Bridge: MDLM to VQ-VAE",
          title: "Why Discrete Diffusion Depends on Healthy VQ Codebooks",
          body: "Steps 1 and 2 worked with four neat cyclic symbols `{0, 1, 2, 3}`, yet real camera images, video patches, and robot trajectories begin as continuous vectors. A **VQ-VAE** bridges continuous data and discrete generators by snapping each continuous encoder vector $z(x)$ to its closest discrete codeword $e_k$ inside a finite codebook of size $K$ (`K = 8` here).\n\nThat stream of discrete index IDs is the exact vocabulary an AR Transformer or MDLM masks and denoises! If six of eight codewords die during tokenizer training, the downstream generative model inherits a crippled, coarse vocabulary and loses fine visual or control detail. Next, we look closely at why dead codes freeze and how to revive them.",
          callout: "Healthy EMA updates and dead-code resets preserve the full discrete vocabulary for downstream MDLM."
        },
        {
          id: "bridge-3-revival",
          kicker: "Codebook Health",
          title: "Reviving Dead Discrete Embeddings",
          body: "Why can ordinary gradient descent never rescue a poorly initialized centroid on its own? Nearest-neighbor quantization assigns every blue data vector exclusively to the single closest purple square. Any centroid sitting outside the data cloud wins zero points, receives zero gradient, and remains frozen in the corner forever.\n\nProduction VQ tokenizers pair two complementary fixes. **Exponential Moving Average (EMA)** updates track smoothed running cluster means $m_k^{(t)}$, sliding active squares straight into dense cluster centers without fragile learning-rate tuning. **Dead Reset** monitors assignment counts and teleports zero-count squares onto jittered active latents so every code gets a fair chance to specialize. Next, enable both fixes and watch the purple squares fan out.",
          callout: "Watch purple codebook squares break out of the bottom-left corner and cover all three blue latent clusters."
        }
      ],
      goal: {
        prompt: "Cure VQ codebook collapse by activating both stabilization mechanisms so at least 5 of 8 discrete codes stay active.",
        hint: "Enable both the EMA Updates toggle and the Dead Reset toggle, then check Active Codes and Perplexity on the left panel.",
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
        question: "During VQ-VAE training, six out of eight codebook entries sit far from the encoder's latent cloud and never move across 10,000 gradient steps. Why does standard backpropagation fail to pull them toward the data?",
        options: [
          "Nearest-neighbor quantization assigns zero latent points to losing centroids, so their codebook gradient is identically zero unless an explicit revival rule moves them.",
          "Their commitment weight $\\beta$ automatically diverges to negative infinity.",
          "Causal left-to-right masking hides unused centroids from the loss function.",
          "Their perplexity rises above `8.0`, freezing gradient flow."
        ],
        correctIndex: 0,
        hint: "Check which codebook entry $e_k$ appears in the loss term $\\|\\operatorname{sg}[z(x)] - e_k\\|_2^2$ for a given point $z(x)$.",
        explanation: "Only the winning nearest codeword $e_{k^*}$ enters the quantization loss for each sample. Unselected codewords win zero samples and therefore receive zero gradient until revived by dead-code resets."
      },
      takeaway: "EMA centroid tracking and dead-code resets cure discrete vocabulary collapse and maximize codebook utilization.",
      whyExplanation: "You just rescued a collapsed discrete vocabulary. EMA running averages slide active centroids cleanly onto cluster centers, while Dead Reset detects zero-count entries stranded in the corner and re-seeds them onto active blue dots. Active usage jumps from `2/8` to `8/8`, perplexity climbs sharply, and quantization MSE drops across all three modes.",
      formalization: {
        formula: "m_k^{(t)} = \\gamma m_k^{(t-1)} + (1-\\gamma) \\sum_{i \\in C_k} z_i",
        citations: ["vandenoord2017vqvae", "lippe2025uvadlc"]
      }
    },
    {
      id: "step-4",
      title: "Balancing Commitment Loss and Perplexity",
      body: "Step 3 revived all 8 discrete codebook centroids, yet one crucial training hazard remains: because nearest-neighbor lookup has zero slope, the encoder's continuous outputs $z(x)$ could drift arbitrarily far away from the codebook table. To keep both sides aligned without fighting each other, VQ-VAE uses the **stop-gradient operator** $\\operatorname{sg}[\\cdot]$, a one-way wall that passes values forward normally while blocking derivatives backward.\n\nThe codebook loss $\\|\\operatorname{sg}[z(x)] - e\\|_2^2$ pulls centroids $e$ toward frozen encoder latents, while the **commitment loss** $\\beta \\|z(x) - \\operatorname{sg}[e]\\|_2^2$ pulls encoder outputs $z(x)$ toward frozen centroids $e$. Starting under a heavy commitment penalty (`Commit Loss = 0.086`), ease the commitment leash down into the moderate regularization zone so `Commit Loss` falls below `0.03` while keeping codebook `Perplexity` healthy above `4.0`.",
      tryPrompt: "Relax the heavy commitment leash into the moderate regularization zone so Commit Loss drops below 0.03 while codebook Perplexity stays above 4.0.",
      presetPatch: { view: "vq", commitmentBeta: 1.2, useEma: true, deadReset: true, vqSteps: 25 },
      visibleControls: ["commitmentBeta", "useEma", "deadReset"],
      visibleLayers: ["vq"],
      focusHandles: ["d4-handle"],
      bridgePages: [
        {
          id: "bridge-4",
          kicker: "Stop-Gradient Balance",
          title: "Tuning Commitment Strength Without Crushing Latents",
          body: "In a VQ-VAE, encoder vectors $z(x)$ and codebook entries $e_k$ must meet across a non-differentiable nearest-neighbor jump. The **stop-gradient operator** $\\operatorname{sg}[\\cdot]$ acts as a clean traffic divider during backpropagation: it passes exact numbers forward yet outputs zero derivative backward, letting each squared-error term update only one side cleanly.\n\nThe weight $\\beta$ scales solely the commitment term $\\beta \\|z(x) - \\operatorname{sg}[e]\\|_2^2$, keeping the encoder committed near its chosen symbols. If $\\beta$ is tiny, encoder norms can grow unboundedly; if $\\beta$ is too large, over-constraining the encoder hurts representation quality in live training. Next, dial commitment regularization down from heavy penalty into the gentle sweet spot.",
          callout: "Relax Commitment Beta and verify Commit Loss drops sharply while Perplexity remains healthy at 6.65."
        }
      ],
      goal: {
        prompt: "Ease commitment regularization out of the heavy-penalty regime so Commit Loss drops below 0.03 while Perplexity remains above 4.0.",
        hint: "Slide the Commitment Beta handle (or slider) leftward into the lower third of its range while keeping both EMA Updates and Dead Reset enabled.",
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
        question: "In the VQ-VAE objective $\\|\\operatorname{sg}[z(x)] - e\\|_2^2 + \\beta \\|z(x) - \\operatorname{sg}[e]\\|_2^2$, why does the commitment term wrap $e$ inside the stop-gradient operator $\\operatorname{sg}[e]$?",
        options: [
          "So that gradients from the commitment penalty flow strictly into the encoder output $z(x)$, preventing $z(x)$ from drifting away from the discrete table without distorting codebook updates.",
          "So that all codebook centroids merge together into a single origin vector.",
          "So that the straight-through estimator turns into random absorbing unmasking.",
          "So that the decoder reconstruction loss disappears completely from training."
        ],
        correctIndex: 0,
        hint: "Remember that $\\operatorname{sg}[\\cdot]$ blocks gradients through whatever sits inside its brackets.",
        explanation: "Freezing $e$ with $\\operatorname{sg}[e]$ routes the commitment gradient exclusively into encoder weights producing $z(x)$, anchoring continuous latents near selected symbols while EMA or the first term updates $e$ separately."
      },
      takeaway: "Moderate commitment regularization anchors encoder outputs near discrete centroids without crushing latent expressivity.",
      whyExplanation: "You just balanced encoder commitment regularization against codebook health. Because the simulated latent clusters stay fixed in this sandbox, dialing $\\beta$ down from heavy regularization lowers `Commit Loss` proportionally from `0.086` below `0.03` while holding `Perplexity` steady at `6.65` and `Quant MSE` at `0.072`. In end-to-end neural VQ training (typically using $\\beta \\approx 0.25$), that sweet spot prevents latent explosion without over-stiffening the encoder.",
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
      question: "A world model generates 512 discrete video tokens per frame. Why can a Masked Discrete Diffusion Language Model (MDLM) achieve substantially lower wall-clock latency than a Causal AR Transformer of the exact same size?",
      options: [
        "MDLM converts all discrete tokens into continuous Gaussian noise vectors that need zero attention.",
        "MDLM unmasks multiple confident token slots simultaneously on every bidirectional pass, requiring far fewer forward passes than sequence length $L$.",
        "MDLM removes token embeddings and attention blocks completely during inference.",
        "MDLM uses zero training data compared to causal autoregressive models."
      ],
      correctIndex: 1,
      hint: "Compare how many new tokens get filled per Transformer forward pass in Causal AR versus MDLM.",
      explanation: "Causal AR must run strictly one sequential forward pass per token ($\\mathcal{O}(L)$ NFE). MDLM reveals batches of high-confidence blanks per pass, decoupling inference steps from sequence length $L$."
    },
    {
      id: "q2",
      title: "Random Unmasking Seams",
      kicker: "Diffusion Dynamics",
      question: "When generating a cyclic sequence $x_{i+1} = (x_i + 1) \\bmod 4$ from anchor $x_0$, why does `Random` unmasking repeatedly leave red phase-mismatch seams where `Confident` unmasking succeeds?",
      options: [
        "Random unmasking sets softmax temperature strictly to zero on every pass.",
        "Random unmasking uses too many active VQ codebook entries for a 4-symbol grammar.",
        "Random unmasking reveals isolated blanks with flat four-way uncertainty, spawning misaligned cyclic islands that clash when they grow together.",
        "Random unmasking enforces strict left-to-right causal attention masks."
      ],
      correctIndex: 2,
      hint: "Think about what happens when two disconnected unmasked islands pick incompatible offsets before meeting.",
      explanation: "Without an adjacent unmasked neighbor, an isolated blank has uniform uncertainty over `{0, 1, 2, 3}` and picks an arbitrary phase. Confident unmasking instead expands outward from anchored neighbors so every new token inherits consistent phase."
    },
    {
      id: "q3",
      title: "VQ Codebook Collapse",
      kicker: "Vector Quantization",
      question: "A VQ-VAE tokenizer with $K = 8$ codebook entries finishes training with perplexity `1.4` and blurry decoded images. What failure happened, and which pair of techniques prevents it?",
      options: [
        "Encoder weights exploded to infinity; prevented by gradient clipping alone.",
        "Quantization MSE reached zero too early; prevented by injecting Brownian noise.",
        "Sequence length exceeded the context window; prevented by causal masking.",
        "Codebook collapse left most centroids unvisited with zero gradients; prevented by EMA centroid tracking and dead-code resets."
      ],
      correctIndex: 3,
      hint: "Recall what happens to losing centroids under nearest-neighbor lookup and how they are revived.",
      explanation: "When most centroids win zero points, they receive zero gradients and freeze, collapsing effective vocabulary size (low perplexity). EMA updates track active cluster means smoothly while dead-code resets re-seed idle centroids onto active latents."
    },
    {
      id: "q4",
      title: "Commitment Loss Role",
      kicker: "VQ Regularization",
      question: "Why does the VQ-VAE loss include the commitment penalty $\\beta \\|z(x) - \\operatorname{sg}[e]\\|_2^2$ alongside reconstruction and codebook updates?",
      options: [
        "To anchor continuous encoder outputs $z(x)$ close to their selected codebook entries without backpropagating this term into the codebook vectors $e$.",
        "To push codebook vector norms toward infinity so clusters separate maximally.",
        "To transform discrete token IDs into continuous Rectified Flow velocity chords.",
        "To anneal the learning rate automatically during parallel masked decoding."
      ],
      correctIndex: 0,
      hint: "Notice which variable sits outside versus inside the stop-gradient wall $\\operatorname{sg}[\\cdot]$.",
      explanation: "Because $\\operatorname{sg}[e]$ freezes $e$ during backpropagation, the commitment term sends gradients strictly into encoder output $z(x)$, keeping encoder features committed near discrete centroids rather than drifting away."
    },
    {
      id: "q5",
      title: "Perplexity Metric",
      kicker: "Codebook Utilization",
      question: "During VQ-VAE training with codebook size $K = 8$, perplexity rises from `1.89` to `7.60`. What does that jump tell you about the discrete representation?",
      options: [
        "The encoder now has four times as many parameters as the decoder.",
        "Latent assignments are distributed nearly evenly across all 8 discrete symbols, giving downstream AR or MDLM models full vocabulary capacity.",
        "The Euclidean distance between latent clusters has grown four times larger.",
        "Grammar validity in parallel unmasking has reached its maximum error rate."
      ],
      correctIndex: 1,
      hint: "Remember that perplexity equals $\\exp(H[p])$, the effective number of equally used codewords.",
      explanation: "Codebook perplexity $\\exp(H[p])$ ranges from `1` (all samples mapped to one code) to $K$ (uniform use of all $K$ codes). A jump from `1.89` to `7.60` confirms healthy, balanced utilization of almost the entire 8-code vocabulary."
    }
  ],

  diveDeeper: [
    {
      id: "dd-intro-1",
      slideId: "intro-1",
      title: "Factorization Error in Parallel Non-Autoregressive Decoding",
      category: "theory",
      markdown: "When a parallel decoder unmasks a set of positions $S$ simultaneously given context $c$, it samples from the conditionally independent product $\\prod_{i \\in S} p_\\theta(x_i \\mid c)$ rather than the true joint $p(x_S \\mid c)$. The mismatch equals the conditional **total correlation** $D_{\\mathrm{KL}}(p(x_S \\mid c) \\parallel \\prod_{i \\in S} p(x_i \\mid c))$. Whenever two masked positions depend strongly on each other without shared anchoring context (as in the cyclic mod-4 grammar), parallel independent draws suffer multi-modality collisions visible as phase-mismatch seams.",
      formula: "D_{\\text{KL}}\\!\\left(p(x_S \\mid c) \\,\\Big\\|\\, \\prod_{i \\in S} p(x_i \\mid c)\\right) = \\sum_{i \\in S} H(x_i \\mid c) - H(x_S \\mid c)",
      citations: ["sahoo2024mdlm", "bishop2006prml"]
    },
    {
      id: "dd-intro-2",
      slideId: "intro-2",
      title: "Causal Attention, KV Caching, and Memory-Bandwidth Latency",
      category: "systems",
      markdown: "Autoregressive Transformers enforce the chain-rule factorization $P(x_{1:L}) = \\prod_i P(x_i \\mid x_{<i})$ via a lower-triangular causal attention mask. While **KV caching** avoids recomputing earlier key and value projections, decoding each new token still requires streaming all model weights from GPU HBM once per symbol, making single-stream AR decoding strictly memory-bandwidth bound with latency scaling as $\\mathcal{O}(L)$ wall-clock passes.",
      formula: "\\log P_\\theta(x_1, \\dots, x_L) = \\sum_{i=1}^L \\log P_\\theta(x_i \\mid x_{<i}), \\quad \\mathrm{NFE}_{\\mathrm{AR}} = L",
      citations: ["vaswani2017attention", "sahoo2024mdlm"]
    },
    {
      id: "dd-intro-3",
      slideId: "intro-3",
      title: "Absorbing-State Continuous-Time Markov Chains in MDLM",
      category: "theory",
      markdown: "Sahoo et al. (2024) formulate Masked Diffusion Language Models via an absorbing-state forward kernel $q(x_t \\mid x_0) = \\operatorname{Cat}(x_t; \\alpha_t x_0 + (1 - \\alpha_t) m)$, where $m$ is the one-hot `[MASK]` vector and $\\alpha_t$ decays smoothly from `1` to `0`. Under the **SUBS parameterization** (carrying unmasked tokens forward unchanged and forbidding `[MASK]` output logits), the continuous-time variational lower bound simplifies cleanly to a time-weighted sum of standard masked cross-entropy losses.",
      formula: "\\mathcal{L}_{\\mathrm{MDLM}} = \\int_0^1 \\frac{\\alpha'_t}{1 - \\alpha_t}\\,\\mathbb{E}_{q(x_t \\mid x_0)}\\!\\left[\\sum_{i: x_t^i = m} \\log p_\\theta(x_0^i \\mid x_t)\\right] dt",
      citations: ["sahoo2024mdlm"]
    },
    {
      id: "dd-intro-4",
      slideId: "intro-4",
      title: "Confidence-Guided and Margin-Based Remasking Schedules",
      category: "architecture",
      markdown: "Both MaskGIT and modern MDLM samplers replace uniform random unmasking with **confidence-based decoding**: at each pass, every masked slot $i \\in \\mathcal{M}$ is scored by its maximum predicted probability $\\max_v p_\\theta(v \\mid x_t)$ (or the top-1 minus top-2 probability margin). Unmasking the top-$k$ lowest-entropy slots keeps conditional total correlation small within each batch, trading slight bias in exact ancestral sampling for vastly cleaner structural coherence.",
      formula: "i^* = \\arg\\max_{i \\in \\mathcal{M}} \\max_{v \\in \\mathcal{V}} p_\\theta(x_0^i = v \\mid x_t)",
      citations: ["sahoo2024mdlm"]
    },
    {
      id: "dd-intro-5",
      slideId: "intro-5",
      title: "Straight-Through Estimator and Discrete Bottleneck Geometry",
      category: "theory",
      markdown: "Nearest-neighbor quantization $z_q(x) = e_{k^*}$ with $k^* = \\arg\\min_j \\|z_e(x) - e_j\\|_2$ has piecewise-constant output, so $\\partial z_q / \\partial z_e = 0$ almost everywhere. VQ-VAE resolves this with the **straight-through estimator** written cleanly via stop-gradient as $z_q = z_e + \\operatorname{sg}[e_{k^*} - z_e]$: forward evaluation equals the exact discrete vector $e_{k^*}$, while backward differentiation treats $\\partial z_q / \\partial z_e = I$ as the identity.",
      formula: "z_q(x) = z_e(x) + \\operatorname{sg}\\!\\left[e_{k^*} - z_e(x)\\right], \\quad \\frac{\\partial \\mathcal{L}}{\\partial z_e} \\approx \\frac{\\partial \\mathcal{L}}{\\partial z_q}",
      citations: ["vandenoord2017vqvae", "jang2017gumbel"]
    },
    {
      id: "dd-step-1",
      slideId: "step-1",
      title: "Information Propagation Wavefronts in Cyclic and Spatial Grammars",
      category: "theory",
      markdown: "In a 1D Markov chain with cyclic constraint $x_{i+1} = (x_i + 1) \\bmod 4$, conditional entropy drops from $\\ln 4 \\approx 1.386$ nats on isolated blanks to near `0` nats on positions immediately adjacent to an unmasked token. Confidence-based unmasking therefore acts like a **belief-propagation wavefront** advancing outward from anchored boundaries, ensuring every newly unmasked slot lies inside the information light cone of already committed tokens.",
      formula: "H(x_i \\mid x_{\\backslash \\mathcal{M}}) = \\begin{cases} \\approx 0 & \\text{if } i-1 \\text{ or } i+1 \\notin \\mathcal{M} \\\\ \\ln 4 & \\text{if isolated} \\end{cases}",
      citations: ["sahoo2024mdlm", "bishop2006prml"]
    },
    {
      id: "dd-bridge-2",
      slideId: "bridge-2",
      title: "Any-Order Autoregression, Infilling, and Discrete World Models",
      category: "architecture",
      markdown: "Because MDLM uses bidirectional attention rather than causal masking, it naturally supports **infilling** (fixing start and goal robot states and generating the middle trajectory) without special fill-in-the-middle training tricks. Interactive world models such as Genie (Bruce et al., 2024) pair spatial-temporal VQ tokenizers with MaskGIT/MDLM parallel decoders so every predicted video frame renders in a small fixed number of parallel passes rather than thousands of sequential AR steps.",
      formula: "p_\\theta(x_{\\mathcal{M}} \\mid x_{\\backslash \\mathcal{M}}) \\approx \\prod_{s=1}^{S} \\prod_{i \\in B_s} p_\\theta(x_i \\mid x_{\\backslash \\mathcal{M}_s}), \\quad S \\ll L",
      citations: ["sahoo2024mdlm", "bruce2024genie"]
    },
    {
      id: "dd-step-2",
      slideId: "step-2",
      title: "Adaptive Step Budgets and Throughput vs Coherence Tradeoffs",
      category: "systems",
      markdown: "Unmasking $b = \\lceil (L - 1) / S \\rceil$ tokens per pass cuts forward calls by a factor of $b$, turning memory-bound AR decoding into compute-dense batched matrix multiplications that saturate GPU tensor cores far better. However, whenever $b$ exceeds the number of currently high-confidence frontier slots (for example, $b = 2$ with only one anchored frontier in a 1D strip), the second slot must guess ahead without neighbor context, directly illustrating why real MDLM decoders use dynamic confidence thresholds rather than rigid fixed $b$.",
      formula: "b = \\left\\lceil \\frac{L - 1}{S} \\right\\rceil, \\quad \\text{Coherence holds when } b \\le |\\text{Frontier}(\\mathcal{M})|",
      citations: ["sahoo2024mdlm", "lippe2025uvadlc"]
    },
    {
      id: "dd-bridge-3-mdlm-vq",
      slideId: "bridge-3-mdlm-vq",
      title: "Tokenizing Continuous Perception and Robot Actions via VQ & FAST",
      category: "architecture",
      markdown: "Turning continuous high-dimensional data into discrete tokens allows unified Transformer architectures across text, images, video, and robot control. Vision tokenizers (VQ-VAE, VQGAN, LFQ) quantize spatial feature grids into discrete indices, while action tokenizers like **FAST** (Pertsch et al., 2025) compress continuous robot trajectories via discrete cosine transforms and BPE so discrete generative models can emit smooth high-frequency motor commands.",
      formula: "I(x) = \\left(k_1, k_2, \\dots, k_L\\right) \\in \\{0, \\dots, K-1\\}^L, \\quad k_i = \\arg\\min_j \\|z_i - e_j\\|_2",
      citations: ["vandenoord2017vqvae", "fast2025", "bruce2024genie"]
    },
    {
      id: "dd-bridge-3-revival",
      slideId: "bridge-3-revival",
      title: "EMA Cluster Updates as Online K-Means and Laplace Smoothing",
      category: "systems",
      markdown: "Replacing SGD codebook updates with Exponential Moving Averages tracks smoothed cluster counts $N_k^{(t)} = \\gamma N_k^{(t-1)} + (1 - \\gamma) n_k^{(t)}$ and coordinate sums $m_k^{(t)} = \\gamma m_k^{(t-1)} + (1 - \\gamma)\\sum_{i \\in C_k} z_i$, setting $e_k^{(t)} = m_k^{(t)} / N_k^{(t)}$ (with small Laplace smoothing $\\epsilon$ to avoid division by zero). Pairing EMA with periodic dead-code expiration (re-initializing any centroid whose smoothed count $N_k$ drops below a threshold onto a randomly chosen batch latent plus small noise) eliminates permanent centroid starvation.",
      formula: "N_k^{(t)} = \\gamma N_k^{(t-1)} + (1 - \\gamma) n_k^{(t)}, \\quad e_k^{(t)} = \\frac{m_k^{(t)}}{N_k^{(t)} + \\epsilon}",
      citations: ["vandenoord2017vqvae", "lippe2025uvadlc"]
    },
    {
      id: "dd-step-3",
      slideId: "step-3",
      title: "Codebook Perplexity, Effective Bits, and FSQ Alternatives",
      category: "theory",
      markdown: "If code $k$ receives fraction $p_k$ of encoder assignments, assignment entropy is $H[p] = -\\sum_{k=1}^K p_k \\ln p_k$ nats and **codebook perplexity** is $\\exp(H[p]) \\in [1, K]$. Maximum perplexity $K$ corresponds to $\\log_2 K$ effective bits per token (`3.0` bits for $K = 8$), whereas collapsed perplexity `1.89` wastes over two-thirds of channel capacity. Modern alternatives like Finite Scalar Quantization (FSQ) and Lookup-Free Quantization (LFQ) bound each latent scalar to a fixed grid to guarantee high utilization without explicit dead-code resets.",
      formula: "\\mathrm{Perplexity} = \\exp\\!\\left(-\\sum_{k=1}^K p_k \\ln p_k\\right) \\in [1, K]",
      citations: ["vandenoord2017vqvae", "bishop2006prml"]
    },
    {
      id: "dd-bridge-4",
      slideId: "bridge-4",
      title: "Why Stop-Gradient Splits VQ Optimization Cleanly",
      category: "theory",
      markdown: "Because the encoder output $z_e(x)$ and codebook embedding $e_k$ typically update at very different effective scales, a single unsplit loss $\\|z_e(x) - e_k\\|_2^2$ ties both speeds together and cannot accommodate EMA codebook updates cleanly. Writing $\\|\\operatorname{sg}[z_e(x)] - e_k\\|_2^2 + \\beta \\|z_e(x) - \\operatorname{sg}[e_k]\\|_2^2$ decouples the two gradients completely: when EMA replaces the first term, only $\\beta \\|z_e(x) - \\operatorname{sg}[e_k]\\|_2^2$ remains in the differentiable graph to regularize encoder variance.",
      formula: "\\nabla_{z_e}\\mathcal{L}_{\\mathrm{commit}} = 2\\beta\\bigl(z_e(x) - e_{k^*}\\bigr), \\quad \\nabla_{e_{k^*}}\\mathcal{L}_{\\mathrm{commit}} = 0",
      citations: ["vandenoord2017vqvae"]
    },
    {
      id: "dd-step-4",
      slideId: "step-4",
      title: "Choosing Commitment Beta in End-to-End Neural Tokenizers",
      category: "systems",
      markdown: "In their original VQ-VAE study, van den Oord et al. found training remarkably stable across $\\beta \\in [0.1, 2.0]$ and adopted $\\beta = 0.25$ as a standard default. Setting $\\beta$ near zero lets encoder activations grow arbitrarily large relative to the codebook, making quantization step jumps erratic; setting $\\beta$ much larger than `1.0` prioritizes shrinking encoder-to-centroid distance over pixel or trajectory reconstruction loss, flattening fine latent geometry and degrading downstream generation fidelity.",
      formula: "\\mathcal{L}_{\\text{total}} = -\\log p_\\theta(x \\mid z_q(x)) + \\|\\operatorname{sg}[z_e(x)] - e\\|_2^2 + \\beta \\|z_e(x) - \\operatorname{sg}[e]\\|_2^2",
      citations: ["vandenoord2017vqvae", "lippe2025uvadlc"]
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
