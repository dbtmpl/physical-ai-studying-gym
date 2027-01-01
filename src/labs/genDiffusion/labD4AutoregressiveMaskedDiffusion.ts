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
      id: "intro-0-overview",
      kicker: "Big Picture",
      title: "Overview: AR, VQ & Masked Diffusion",
      body: "Language models, world models, and discrete robot controllers all generate sequences of symbols one step at a time or in parallel bursts. In this lab, you will compare classic left-to-right decoding against parallel masked discrete diffusion on a cyclic token strip, and then inspect how Vector-Quantized Variational Autoencoders (VQ-VAEs) turn continuous signals into healthy discrete vocabularies. We care because decoding speed and codebook health set the latency and fidelity ceiling for modern multimodal AI.",
      callout: "Causal left-to-right token generation, absorbing-state masked discrete diffusion, and VQ-VAE codebook dynamics.",
      camera: { scale: 1.03 }
    },
    {
      id: "intro-1",
      kicker: "Foundations",
      title: "Parallel Discrete Tokens & Phase-Mismatch Seams",
      body: "Picture two people assembling opposite ends of an interlocking 12-tile mosaic without talking until their halves clash in the middle. Generating $L = 12$ tokens strictly left to right guarantees consistency, yet its latency grows linearly with length. Guessing disconnected positions in parallel is faster, yet independent guesses ignore how tokens depend on one another.\n\nHere, every valid strip follows a 4-beat cyclic rule, $x_{i+1} = (x_i + 1) \\bmod 4$, stepping $0 \\to 1 \\to 2 \\to 3 \\to 0$ from anchor $x_0 = 0$. On the left, purple bars track masked fraction alongside blue confidence dots under `Random` decoding. On the right, rows `S0` through `S6` reveal grey blanks (`-`) into colored symbols `0..3`, while thin red vertical bars mark **phase-mismatch seams** where mismatched islands collide (a parallel factorization artifact). Next, we examine the classic causal baseline.",
      callout: "Two unmasked token islands with conflicting cyclic offsets collide at a red phase-mismatch seam when they meet.",
      presetPatch: { view: "unmask", mode: "masked_random", unmaskSteps: 6, temp: 0.9 }
    },
    {
      id: "intro-2",
      kicker: "Autoregressive Baseline",
      title: "Causal Factorization and Sequential Latency",
      body: "Slide 1 showed how filling disconnected slots in parallel creates red clash seams. Standard large language models avoid seams completely by generating one token at a time from left to right. By the chain rule of probability, we factor the whole sequence as $P(x_1, \\dots, x_L) = \\prod_i P(x_i \\mid x_{<i})$, where each new symbol $x_i$ conditions on all earlier symbols $x_{<i}$. This strict left-to-right rule is **Causal Autoregressive (AR)** decoding.\n\nLook at the spotless `100%` grammar validity on screen right now. Every newly revealed blank touches an already revealed left neighbor, collapsing cyclic uncertainty to zero so no red seams ever appear. Unlike the continuous vector flows in [Lab D.3](#lab=score-sdes-probability-flow-cfg-dit), discrete AR needs no continuous noise schedule.\n\nWhat is the catch? Filling 11 blanks after $x_0$ demands `11` sequential neural forward passes, or $\\mathcal{O}(L)$ **Number of Function Evaluations (NFE)**, meaning latency scales linearly with sequence length. On long video or robot action streams, one-token-per-pass decoding becomes a severe bottleneck. Next, discrete diffusion breaks that sequential lock.",
      callout: "Causal left-to-right decoding guarantees zero seams at the cost of O(L) sequential forward passes.",
      presetPatch: { view: "unmask", mode: "ar", unmaskSteps: 12 }
    },
    {
      id: "intro-3",
      kicker: "Masked Diffusion",
      title: "Absorbing-State MDLM Dynamics",
      body: "Slide 2 showed that causal AR guarantees zero seams yet scales linearly with sequence length $L$. Could we bring parallel diffusion to discrete symbols? Continuous diffusion ([Lab D.3](#lab=score-sdes-probability-flow-cfg-dit)) adds Gaussian noise to vectors, yet discrete token IDs have no meaningful midpoint between symbol `1` and symbol `2`.\n\nInstead of adding numbers, picture ink blotting out random words on a page until nothing is legible. In the forward corruption process, tokens flip independently into a special **absorbing `[MASK]` state** (drawn as grey `-` cells on screen) and stay blank once masked. Models trained to reverse this masking process are **Masked Discrete Diffusion Language Models (MDLM)**.\n\nStarting from anchor $x_0$ at row `S0`, each reverse denoising pass feeds the partially unmasked strip through a bidirectional Transformer. That single pass predicts probabilities for every remaining blank at once, letting MDLM unmask several tokens per pass within a small budget $S \\ll L$. Next, we see why *which* blanks you unmask first governs coherence.",
      callout: "Replacing Gaussian noise with an absorbing [MASK] state enables parallel multi-token decoding in discrete spaces.",
      presetPatch: { view: "unmask", mode: "masked_random", unmaskSteps: 6 }
    },
    {
      id: "intro-4",
      kicker: "Decoding Strategies",
      title: "Random Seams vs Confident Propagation",
      body: "Slide 3 unlocked parallel multi-token unmasking, yet `Random` mode still leaves red phase-mismatch seams. Why? Picture an isolated blank sitting far away from anchor $x_0$ with masked neighbors on both sides.\n\nWithout neighbor context, all four symbols `{0, 1, 2, 3}` are equally plausible (`25%` each), giving maximum **Shannon entropy** of $\\ln 4 \\approx 1.39$ nats ([Lab M.1](#lab=bayes-decision-kl-divergence)). Random unmasking rolls a blind four-sided die there and plants an island with the wrong cyclic phase.\n\nHow do we fix that? Score each blank's highest token probability $\\max_v p_\\theta(v \\mid x_t)$ and reveal the most certain slots first, a strategy called **confident unmasking**. Blanks touching known tokens know their exact cyclic successor, so confidence spreads outward like a coherent wave from anchored context. At `6` passes on screen, `Confident` cuts NFE nearly in half versus AR while beating `Random` (`73%` vs `64%`), and hits `100%` whenever frontier propagation keeps pace. Next, we ask how continuous sensors become discrete tokens.",
      callout: "Confidence-guided unmasking expands outward from known neighbors to avoid blind isolated phase guesses.",
      presetPatch: { view: "unmask", mode: "masked_confident", unmaskSteps: 6 }
    },
    {
      id: "intro-5",
      kicker: "Vector Quantization",
      title: "VQ-VAE Codebook Collapse and Perplexity",
      body: "Slides 1 through 4 assumed neat discrete symbols `{0, 1, 2, 3}`, whereas camera frames and robot joint angles start as continuous vectors. To bridge that gap, we snap every continuous encoder vector $z(x)$ (blue dots on the right) to its nearest neighbor among $K = 8$ learnable purple **codebook centroids** $e_k$. This tokenizer architecture is a **Vector-Quantized Variational Autoencoder (VQ-VAE)**.\n\nBecause nearest-neighbor lookup is flat almost everywhere, its slope is zero and normal backpropagation stalls. Training bypasses that cliff with the **straight-through estimator**, copying gradients directly from $e_k$ back to $z(x)$.\n\nWithout stabilization, any centroid starting far from data wins zero points, gets zero gradients, and freezes forever (**codebook collapse**, an optimization artifact). We track vocabulary health with **codebook perplexity** $\\exp(H[p])$, where $H[p]$ is assignment entropy. Quick gut check: `8.0` means all 8 symbols share usage equally, while `1.0` means collapse onto a single code. On screen, healthy stabilization spreads purple centroids across all three blue clusters (`Perplexity = 6.65`, linked to [Lab M.1](#lab=bayes-decision-kl-divergence) and [Lab 4.7](#lab=genie-lam-cosmos-jepa-internals)). Next, you take the controls.",
      callout: "Healthy codebooks keep all 8 discrete symbols active so downstream discrete diffusion retains full expressive capacity.",
      presetPatch: { view: "vq", commitmentBeta: 0.25, useEma: true, deadReset: true, vqSteps: 25 }
    }
  ],

  steps: [
    {
      id: "step-1",
      title: "From Random Seams to Confident MDLM",
      body: "Slides 1 and 4 introduced the 4-beat cyclic grammar $x_{i+1} = (x_i + 1) \\bmod 4$ on an $L = 12$ strip starting from anchor $x_0 = 0$. On screen, `Random` unmasking runs with `11` full passes (`S0` through `S11`), one pass for every blank slot.\n\nEven with one full pass per blank, red phase-mismatch seams still litter the strip and hold `Grammar Valid` down at `64%`. Seeing seams survive at `11` passes, a student concludes that red phase collisions are an unavoidable flaw of bidirectional masked diffusion unless you return to strictly causal left-to-right AR decoding.\n\nFalsify that claim using a non-causal masked decoding strategy that removes every red seam and lifts `Grammar Valid` to `100%`.",
      tryPrompt: "Falsify the claim that bidirectional masked diffusion cannot eliminate phase seams, reaching 100% Grammar Valid without reverting to Causal AR.",
      presetPatch: { view: "unmask", mode: "masked_random", unmaskSteps: 11, temp: 0.9 },
      visibleControls: ["mode", "unmaskSteps"],
      visibleLayers: ["unmask"],
      focusHandles: ["d4-handle"],
      goal: {
        prompt: "Eliminate every red phase-mismatch seam with non-causal masked diffusion to reach 100% Grammar Valid.",
        hint: "Why does an isolated blank far from $x_0$ carry uniform `0.25` uncertainty while a blank touching a revealed token carries peaked probability, and which masked decoding strategy exploits that difference?",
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
        question: "In the cyclic mod-4 grammar from anchor $x_0 = 0$, an isolated `[MASK]` cell at index 7 has entropy $\\ln 4 \\approx 1.39$ nats whereas an anchored blank at index 1 has entropy near `0` nats. Why does `Random` unmasking still fail with `11` passes?",
        options: [
          "Random unmasking resets anchor token $x_0$ to a random value on each pass.",
          "Random unmasking selects isolated high-entropy slots before neighbor context arrives, committing to arbitrary cyclic phases that later clash at red seams when islands merge.",
          "Random unmasking decodes strictly left to right but uses an overly high softmax temperature.",
          "Eleven passes is mathematically insufficient to reveal `11` blanks in a length-12 sequence."
        ],
        correctIndex: 1,
        hint: "When index 7 commits to a random phase before indices 1 through 6 are revealed, what happens once the anchored wave from $x_0$ reaches index 7?",
        explanation: "An isolated blank with masked neighbors has uniform `0.25` probability across `{0, 1, 2, 3}`. Guessing blindly plants an incompatible cyclic offset that creates a phase-mismatch seam when the anchored wavefront reaches it."
      },
      takeaway: "Confidence-guided unmasking expands context coherently from known anchors, eliminating blind phase collisions.",
      whyExplanation: "You just disproved the claim that bidirectional masked diffusion must suffer seams. Choosing the lowest-entropy slot at each pass (`Confident` mode) automatically picks the blank touching the already revealed prefix (`0.92` confidence vs `0.25` on isolated slots).\n\nThat propagates one coherent wavefront outward from $x_0$ to hit `100%` `Grammar Valid`. The honest tradeoff is that greedy confidence ordering slightly biases exact ancestral sampling in exchange for much lower conditional mismatch.",
      formalization: {
        formula: "i^* = \\arg\\max_{i \\in \\mathcal{M}} \\text{Conf}(x_i \\mid x_{\\backslash \\mathcal{M}}), \\quad x_{i+1} = (x_i + 1) \\bmod 4",
        citations: ["sahoo2024mdlm"]
      }
    },
    {
      id: "step-2",
      title: "Comparing Causal AR and Masked Diffusion",
      body: "Step 1 showed `Confident` MDLM hitting `100%` validity at `11` passes. On screen, the baseline now runs `Causal AR`, needing `11` sequential forward passes (`NFE Steps = 11`) to reveal 11 blanks with spotless `100%` `Grammar Valid`. Because AR decodes strictly one symbol per pass, latency scales linearly as $\\mathcal{O}(L)$.\n\nA systems engineer must cut neural forward passes by roughly half for this $L = 12$ strip while keeping confidence-guided ordering. They predict that parallel confident decoding will keep `100%` zero-seam validity even when revealing multiple blanks per pass.\n\nTest that prediction by entering the sub-half-length parallel confident regime and inspecting both NFE savings and `Grammar Valid`.",
      tryPrompt: "Test whether parallel confidence-guided decoding can cut NFE to at most half the sequence length while keeping 100% zero-seam validity.",
      presetPatch: { view: "unmask", mode: "ar", unmaskSteps: 11, temp: 0.9 },
      visibleControls: ["mode", "unmaskSteps"],
      visibleLayers: ["unmask"],
      focusHandles: ["d4-handle"],
      bridgePages: [
        {
          id: "bridge-2",
          kicker: "Parallel Decoding",
          title: "Decoupling Sequence Length from Inference Steps",
          body: "If Causal AR already guarantees `100%` grammar validity with zero red seams, why bother building Masked Discrete Diffusion at all? Because AR must run one sequential neural forward pass for every single generated symbol, tying inference latency and NFE count linearly to sequence length $L$.\n\nParallel masked diffusion breaks that lock by unmasking several high-confidence positions inside each forward pass. That slashes total NFE on long sequences, though pushing parallelism past the current confident frontier forces an isolated slot to reveal early and risk a seam. Next, test that speed-versus-coherence tradeoff directly.",
          callout: "Revealing multiple tokens per forward pass cuts total NFE below sequence length L at an honest coherence tradeoff."
        }
      ],
      goal: {
        prompt: "Reach a confidence-guided parallel decoding regime with at most half the sequence length in forward passes.",
        hint: "Causal AR forces $L - 1 = 11$ sequential passes; which masked strategy reveals batches of blanks per pass so total NFE drops to half of $L = 12$ or fewer?",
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
        question: "On this 1D cyclic strip of length $L = 12$, unmasking $b = 2$ blanks per pass from a single left anchor $x_0$ introduces seams (`73%` validity). Now suppose *both* endpoints $x_0$ and $x_{11}$ are known anchors (infilling). How many blanks can `Confident` MDLM safely unmask per pass without seams?",
        options: [
          "Still at most `1` blank per pass, because bidirectional attention cannot read from the right endpoint.",
          "All `10` blanks at once in a single pass with zero seams.",
          "`2` blanks per pass (one advancing right from $x_0$ and one advancing left from $x_{11}$), cutting NFE in half while preserving `100%` zero-seam validity.",
          "Zero blanks, because two anchors always conflict mathematically."
        ],
        correctIndex: 2,
        hint: "When both $x_0$ and $x_{11}$ are anchored, how many masked positions sit immediately adjacent to a revealed neighbor on each pass?",
        explanation: "Coherence holds whenever batch size $b$ does not exceed the number of low-entropy frontier slots $|\\mathrm{Frontier}(\\mathcal{M})|$. With two anchored endpoints, two distinct frontier slots exist simultaneously, allowing `2x` parallel speedup with zero seams."
      },
      takeaway: "Masked discrete diffusion decouples inference forward-pass count from sequence length at an honest speed-versus-consistency tradeoff.",
      whyExplanation: "You just uncovered the real speed-versus-coherence boundary of parallel MDLM. Cutting passes from `11` down to `6` forces $b = \\lceil 11 / 6 \\rceil = 2$ blanks to reveal per pass, slashing NFE nearly in half compared to Causal AR.\n\nBecause a single left anchor $x_0$ creates only `1` low-entropy frontier slot per step, the second slot in each batch must guess ahead without neighbor context, dropping validity from `100%` to `73%`. That is why production MDLM uses dynamic confidence thresholds rather than rigid batch sizes.",
      formalization: {
        formula: "T_{\\text{inf}} \\ll L \\quad \\text{vs} \\quad T_{\\text{inf}} = O(L)",
        citations: ["sahoo2024mdlm", "vandenoord2017vqvae"]
      }
    },
    {
      id: "step-3",
      title: "Preventing VQ Codebook Collapse",
      body: "Now we inspect the **VQ-VAE** tokenizer that turns continuous sensor or image features into discrete symbols for AR and MDLM models. On the right scatter plot, `60` continuous blue latents form three clusters while `8` purple codebook centroids (`e0..e7`) start crowded in the bottom-left corner.\n\nWith both stabilization toggles off, only `2/8` centroids win assignments. The other `6` codes sit dead, dragging `Perplexity` down to `1.89` (out of `8.0`) and pushing `Quant MSE` up to `1.112`.\n\nAn ML engineer observing those `6` stranded squares argues that enabling smooth cluster tracking alone (or simply tuning commitment weight $\\beta$) will supply enough gradient pull to move the dead corner centroids into all three clusters. Test that claim on the live codebook and cure codebook collapse with full stabilization so at least `5` of `8` codes stay active.",
      tryPrompt: "Test whether smooth centroid tracking or commitment tuning alone rescues stranded dead codes, and cure codebook collapse so at least 5 of 8 codes remain active.",
      presetPatch: { view: "vq", commitmentBeta: 0.5, useEma: false, deadReset: false, vqSteps: 20 },
      visibleControls: ["useEma", "deadReset", "commitmentBeta"],
      visibleLayers: ["vq"],
      focusHandles: ["d4-handle"],
      bridgePages: [
        {
          id: "bridge-3-mdlm-vq",
          kicker: "Concept Bridge: MDLM to VQ-VAE",
          title: "Why Discrete Diffusion Depends on Healthy VQ Codebooks",
          body: "Steps 1 and 2 worked with four neat cyclic symbols `{0, 1, 2, 3}`, yet real camera images, video patches, and robot trajectories begin as continuous vectors. A **VQ-VAE** bridges continuous data and discrete generators by snapping each continuous encoder vector $z(x)$ to its closest discrete codeword $e_k$ inside a finite codebook of size $K$ (`K = 8` here).\n\nThat stream of discrete index IDs is the exact vocabulary an AR Transformer or MDLM masks and denoises. If six of eight codewords die during tokenizer training, the downstream generative model inherits a crippled, coarse vocabulary and loses fine visual or control detail. Next, we examine why dead codes freeze and how to revive them.",
          callout: "Healthy EMA updates and dead-code resets preserve the full discrete vocabulary for downstream MDLM."
        },
        {
          id: "bridge-3-revival",
          kicker: "Codebook Health",
          title: "Reviving Dead Discrete Embeddings",
          body: "Why can ordinary gradient descent never rescue a poorly initialized centroid on its own? Nearest-neighbor quantization assigns every blue data vector strictly to the single closest purple square. Any centroid sitting outside the data cloud wins zero points, gets zero gradient, and stays frozen in the corner forever.\n\nProduction VQ tokenizers pair two complementary fixes. **Exponential Moving Average (EMA)** updates track smoothed running cluster means $m_k^{(t)}$, sliding active squares straight into dense cluster centers without fragile learning-rate tuning. **Dead Reset** watches assignment counts and teleports zero-count squares onto jittered active latents so every code gets a fair chance to specialize. Next, test both mechanisms on the collapsed codebook.",
          callout: "Watch purple codebook squares break out of the bottom-left corner and cover all three blue latent clusters."
        }
      ],
      goal: {
        prompt: "Cure VQ codebook collapse with full stabilization so at least 5 of 8 discrete codes remain active.",
        hint: "If a stranded centroid wins zero nearest-neighbor assignments, what is its gradient or EMA cluster-mean update, and what second mechanism is required alongside EMA tracking to relocate zero-count codes?",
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
        question: "A $K = 8$ VQ-VAE codebook collapses so that `50%` of encoder vectors map to code `e0`, `50%` map to code `e1`, and the remaining `6` codes are never selected. What are the resulting codebook perplexity and effective bits per token?",
        options: [
          "Perplexity `8.0` and `3.0` effective bits, because the codebook table still stores 8 entries.",
          "Perplexity `4.0` and `2.0` effective bits, because half the active vocabulary is used.",
          "Perplexity `1.0` and `0.0` effective bits, because 6 codes are dead.",
          "Perplexity `2.0` and `1.0` effective bit ($\\exp(\\ln 2) = 2$, $\\log_2 2 = 1$), wasting two-thirds of the `3.0`-bit vocabulary capacity."
        ],
        correctIndex: 3,
        hint: "If two codes each carry probability `0.5` ($H[p] = \\ln 2$ nats), what are perplexity $\\exp(H[p])$ and effective bits $\\log_2(\\text{Perplexity})$ out of `3.0` bits?",
        explanation: "With two equally used codes ($p_0 = p_1 = 0.5$), entropy is $\\ln 2$ nats (`1.0` bit) and perplexity is $\\exp(\\ln 2) = 2.0$, forfeiting `2.0` of the `3.0` available bits per token."
      },
      takeaway: "EMA centroid tracking and dead-code resets cure discrete vocabulary collapse and maximize codebook utilization.",
      whyExplanation: "You just disproved the claim that EMA or $\\beta$ tuning alone revives dead codes. Because zero-count centroids receive zero gradient and zero cluster-mean updates, EMA only centers already-active squares while dead squares stay stranded.\n\nPairing EMA tracking with Dead Reset teleports zero-count entries onto jittered active latents. Active usage climbs to `8/8`, `Perplexity` rises from `1.89` to `6.65`, and `Quant MSE` drops from `1.112` to `0.072`. The honest tradeoff is tuning reset thresholds carefully so rare legitimate visual codes are not overwritten too early.",
      formalization: {
        formula: "m_k^{(t)} = \\gamma m_k^{(t-1)} + (1-\\gamma) \\sum_{i \\in C_k} z_i",
        citations: ["vandenoord2017vqvae", "lippe2025uvadlc"]
      }
    },
    {
      id: "step-4",
      title: "Balancing Commitment Loss and Perplexity",
      body: "Step 3 revived all `8/8` discrete centroids (`Perplexity = 6.65`, `Quant MSE = 0.072`). End-to-end VQ-VAE training faces one more balance: keeping continuous encoder outputs $z(x)$ close to discrete centroids $e_k$ using the **stop-gradient operator** $\\operatorname{sg}[\\cdot]$ inside $\\|\\operatorname{sg}[z(x)] - e\\|_2^2 + \\beta \\|z(x) - \\operatorname{sg}[e]\\|_2^2$.\n\nAt the heavy starting baseline ($\\beta = 1.20$), `Commit Loss` sits elevated at `0.086`. A teammate warns that backing away from heavy commitment regularization ($\\beta = 1.20$) will immediately destabilize the revived codebook and crash `Perplexity` below `4.0`.\n\nTest that warning by finding a gentle commitment-regularization regime where `Commit Loss` drops below `0.03` while `Perplexity` remains healthy above `4.0`.",
      tryPrompt: "Test whether relaxing heavy commitment penalty harms codebook utilization by finding a gentle regime with Commit Loss below 0.03 and Perplexity above 4.0.",
      presetPatch: { view: "vq", commitmentBeta: 1.2, useEma: true, deadReset: true, vqSteps: 25 },
      visibleControls: ["commitmentBeta", "useEma", "deadReset"],
      visibleLayers: ["vq"],
      focusHandles: ["d4-handle"],
      bridgePages: [
        {
          id: "bridge-4",
          kicker: "Stop-Gradient Balance",
          title: "Tuning Commitment Strength Without Crushing Latents",
          body: "In a VQ-VAE, encoder vectors $z(x)$ and codebook entries $e_k$ must meet across a non-differentiable nearest-neighbor jump. The **stop-gradient operator** $\\operatorname{sg}[\\cdot]$ acts as a clean traffic divider during backpropagation: it passes exact numbers forward yet outputs zero derivative backward, letting each squared-error term update only one side cleanly.\n\nThe weight $\\beta$ scales solely the commitment term $\\beta \\|z(x) - \\operatorname{sg}[e]\\|_2^2$, keeping the encoder committed near its chosen symbols. If $\\beta$ is tiny, encoder norms can grow unboundedly; if $\\beta$ is too large, over-constraining the encoder hurts representation quality in live training. Next, test how commitment weight interacts with codebook utilization.",
          callout: "Moderate commitment weight keeps Commit Loss low while preserving high codebook perplexity."
        }
      ],
      goal: {
        prompt: "Reach a gentle commitment-regularization regime where Commit Loss drops below 0.03 while Perplexity remains above 4.0.",
        hint: "In $\\beta \\|z(x) - \\operatorname{sg}[e]\\|_2^2$, how does `Commit Loss` scale with $\\beta$ once centroids sit cleanly on cluster centers, and which regime keeps `Commit Loss` low without disabling stabilization?",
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
        question: "In the VQ-VAE loss $\\|\\operatorname{sg}[z(x)] - e\\|_2^2 + \\beta \\|z(x) - \\operatorname{sg}[e]\\|_2^2$, what breaks if you accidentally swap the stop-gradient in the second term to $\\beta \\|\\operatorname{sg}[z(x)] - e\\|_2^2$?",
        options: [
          "The encoder receives zero commitment gradient, allowing continuous outputs $z(x)$ to drift unboundedly away from the codebook while the centroids get pulled with weight $1 + \\beta$.",
          "The codebook centroids freeze completely because both terms now block gradients into $e$.",
          "Nearest-neighbor lookup becomes smoothly differentiable without needing the straight-through estimator.",
          "Codebook perplexity automatically jumps to maximum $K$ regardless of initialization."
        ],
        correctIndex: 0,
        hint: "In $\\|\\operatorname{sg}[z(x)] - e\\|_2^2 + \\beta \\|\\operatorname{sg}[z(x)] - e\\|_2^2$, which variable receives zero gradient and which variable receives a $(1 + \\beta)$-weighted gradient?",
        explanation: "Wrapping $z(x)$ inside $\\operatorname{sg}[\\cdot]$ in both terms blocks all quantization-alignment gradients to the encoder, so $z(x)$ can grow without bound relative to $e$ while $e$ simply receives a $(1 + \\beta)$-scaled update."
      },
      takeaway: "Moderate commitment regularization anchors encoder outputs near discrete centroids without crushing latent expressivity.",
      whyExplanation: "You just refuted the worry that easing heavy $\\beta$ crashes utilization. With EMA and Dead Reset active on fixed latent clusters, lowering $\\beta \\le 0.40$ scales `Commit Loss` linearly downward from `0.086` below `0.03` while holding `Perplexity = 6.65` and `Quant MSE = 0.072`.\n\nIn end-to-end neural VQ training (where $\\beta \\approx 0.25$ is the classic sweet spot), this balances two opposing risks: too small $\\beta$ lets encoder norms drift unboundedly, while too large $\\beta$ stiffens latent features and degrades reconstruction quality.",
      formalization: {
        formula: "\\mathcal{L}_{\\text{VQ}} = \\|\\operatorname{sg}[z(x)] - e\\|_2^2 + \\beta \\|z(x) - \\operatorname{sg}[e]\\|_2^2",
        citations: ["vandenoord2017vqvae"]
      }
    }
  ],

  masteryQuiz: [
    {
      id: "q1",
      title: "Autoregressive vs Masked Diffusion Latency",
      kicker: "Architecture Comparison",
      question: "A world model generates $L = 512$ discrete video tokens per frame on a GPU where single-stream decoding is memory-bandwidth bound. Why can an MDLM decoder slash wall-clock latency compared to a Causal AR Transformer of identical parameter count?",
      options: [
        "MDLM eliminates KV projections and attention scores during inference.",
        "MDLM reveals multiple confident token positions per bidirectional forward pass ($S \\ll L$), reducing the number of times full model weights must stream from HBM.",
        "MDLM compresses all `512` tokens into a single continuous scalar vector before decoding.",
        "MDLM requires strictly causal attention masks that run `10x` faster than bidirectional attention."
      ],
      correctIndex: 1,
      hint: "How many full passes of streaming model weights from GPU HBM are needed for Causal AR ($\\mathcal{O}(L)$) compared to parallel MDLM ($S \\ll L$)?",
      explanation: "Single-stream AR must stream all weights from GPU HBM once per generated token (`512` passes). MDLM unmasks batches of confident slots per bidirectional pass, decoupling wall-clock forward passes from sequence length $L$."
    },
    {
      id: "q2",
      title: "Total Correlation & Phase Seams",
      kicker: "Diffusion Dynamics",
      question: "When a parallel MDLM decoder reveals a batch of masked slots $S$ simultaneously given context $c$, it draws from the conditionally independent product $\\prod_{i \\in S} p_\\theta(x_i \\mid c)$ instead of the true joint $p(x_S \\mid c)$. When does this factorization error trigger phase-mismatch seams?",
      options: [
        "Whenever every slot in $S$ already touches an unmasked anchor with near-zero conditional entropy.",
        "Only when softmax temperature is lowered near zero during causal AR decoding.",
        "Whenever slots in $S$ are strongly interdependent yet unanchored (high conditional total correlation), causing independent draws to commit to conflicting phases.",
        "Only when codebook size $K$ exceeds `8`."
      ],
      correctIndex: 2,
      hint: "When two unanchored slots in $S$ depend strongly on each other, what happens to the KL divergence $D_{\\mathrm{KL}}(p(x_S \\mid c) \\parallel \\prod_{i \\in S} p(x_i \\mid c))$?",
      explanation: "Parallel independent sampling is exact only when slots in $S$ are conditionally independent given context $c$. Unmasking strongly coupled, unanchored blanks together creates high conditional total correlation and visible phase seams."
    },
    {
      id: "q3",
      title: "Why Dead VQ Codes Freeze",
      kicker: "Vector Quantization",
      question: "A VQ-VAE tokenizer with $K = 8$ centroids trains for 10,000 steps yet finishes with perplexity `1.4` and 6 centroids untouched in their initial positions. Why did neither standard SGD nor EMA updates move those 6 centroids?",
      options: [
        "Because the straight-through estimator blocks all gradients to the codebook table.",
        "Because large commitment weight $\\beta$ explicitly zeroes out codebook updates.",
        "Because nearest-neighbor lookup assigns every point equally to all 8 centroids, canceling their updates.",
        "Because losing centroids win zero nearest-neighbor assignments, giving them identically zero gradient and zero EMA cluster-mean count until an explicit dead-code reset relocates them."
      ],
      correctIndex: 3,
      hint: "In $e_k^{(t)} = m_k^{(t)} / (N_k^{(t)} + \\epsilon)$ and $\\|\\operatorname{sg}[z(x)] - e_{k^*}\\|_2^2$, what happens to centroid $k$ if $k^*$ never equals $k$?",
      explanation: "Only the winning nearest centroid receives points in either SGD or EMA updates. Unvisited centroids have zero assignment count and remain permanently frozen until dead-code expiration re-seeds them onto active latents."
    },
    {
      id: "q4",
      title: "Straight-Through Estimator Mechanics",
      kicker: "VQ Regularization",
      question: "How does writing the quantized vector as $z_q(x) = z_e(x) + \\operatorname{sg}[e_{k^*} - z_e(x)]$ solve the zero-gradient problem of discrete nearest-neighbor lookup during backpropagation?",
      options: [
        "In the forward pass $z_e$ cancels so $z_q = e_{k^*}$ exactly, while in the backward pass $\\operatorname{sg}[\\cdot]$ vanishes so $\\partial z_q / \\partial z_e = I$ copies decoder gradients straight to the encoder.",
        "It replaces hard argmin quantization with a soft Gaussian mixture average in the forward pass.",
        "It forces $e_{k^*}$ to equal $z_e(x)$ identically before running the decoder.",
        "It routes decoder reconstruction gradients exclusively into the codebook without updating encoder weights."
      ],
      correctIndex: 0,
      hint: "What does $z_e + (e_{k^*} - z_e)$ evaluate to in the forward pass, and what is the backward derivative of $z_e + \\operatorname{sg}[e_{k^*} - z_e]$ with respect to $z_e$?",
      explanation: "In the forward pass, $z_e + (e_{k^*} - z_e) = e_{k^*}$ passes the exact discrete codeword to the decoder. In the backward pass, $\\operatorname{sg}[\\cdot]$ has zero derivative, leaving $\\partial z_q / \\partial z_e = I$ (the straight-through estimator)."
    },
    {
      id: "q5",
      title: "Codebook Perplexity & Downstream MDLM",
      kicker: "Codebook Utilization",
      question: "During VQ-VAE tokenizer training with $K = 8$ codes, enabling EMA and Dead Reset lifts perplexity from `1.89` to `7.60`. How does this change the discrete channel fed into a downstream MDLM or AR world model?",
      options: [
        "It increases transformer sequence length $L$ by four times.",
        "It raises effective vocabulary usage from under `1` bit per token (`0.92` bits) to nearly full `3`-bit capacity (`2.93` bits), preserving fine continuous detail for discrete generation.",
        "It lowers quantization MSE to zero by turning discrete tokens back into continuous vectors.",
        "It forces downstream MDLM to switch to strictly causal left-to-right decoding."
      ],
      correctIndex: 1,
      hint: "When you convert perplexity to effective bits via $\\log_2(\\mathrm{Perplexity})$, how does `1.89` compare to `7.60` out of the $\\log_2 8 = 3$-bit ceiling?",
      explanation: "Perplexity $\\exp(H[p])$ equals the effective number of equally utilized codewords: rising from `1.89` (`0.92` bits) to `7.60` (`2.93` bits out of `3.0` max) restores nearly full discrete representational capacity for downstream generative modeling."
    }
  ],

  diveDeeper: [
    {
      id: "dd-intro-1",
      slideIds: ["intro-0-overview", "intro-1"],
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
