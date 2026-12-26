import React from "react";
import {
  PALETTE,
  clamp,
  computeResponsiveTwoPanels,
  drawDragHandle,
  drawPanelFrame,
  isHandleFocused
} from "../../components/canvasPrimitives";
import { computePottsMaskSamMemory } from "../../sim/spatialCvCore";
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

export interface LabV2Sim {
  view: "potts" | "sam_mem";
  pottsLambda: number;
  bilateralSigma: number;
  samHasNegClick: boolean;
  memoryBankEnabled: boolean;
  occlusionFrames: number;
  lastParamsKey: string;
}

const DEFAULT_PARAMS: LabParams = {
  view: "potts",
  pottsLambda: 0.0,
  bilateralSigma: 0.25,
  samHasNegClick: false,
  memoryBankEnabled: true,
  occlusionFrames: 3
};

function buildParamsKey(
  s: Pick<
    LabV2Sim,
    "view" | "pottsLambda" | "bilateralSigma" | "samHasNegClick" | "memoryBankEnabled" | "occlusionFrames"
  >
): string {
  return `${s.view}|${s.pottsLambda.toFixed(2)}|${s.bilateralSigma.toFixed(2)}|${s.samHasNegClick ? 1 : 0}|${s.memoryBankEnabled ? 1 : 0}|${s.occlusionFrames}`;
}

function toSimParams(params: LabParams): LabV2Sim {
  const viewRaw = String(params.view ?? "potts");
  const view: "potts" | "sam_mem" = viewRaw === "sam_mem" ? "sam_mem" : "potts";
  const pottsLambda = clamp(Number(params.pottsLambda ?? 0.0), 0.0, 5.0);
  const bilateralSigma = clamp(Number(params.bilateralSigma ?? 0.25), 0.05, 1.0);
  const samHasNegClick = Boolean(params.samHasNegClick ?? false);
  const memoryBankEnabled = Boolean(params.memoryBankEnabled ?? true);
  const occlusionFrames = clamp(Math.round(Number(params.occlusionFrames ?? 3)), 0, 6);
  const lastParamsKey = buildParamsKey({
    view,
    pottsLambda,
    bilateralSigma,
    samHasNegClick,
    memoryBankEnabled,
    occlusionFrames
  });
  return { view, pottsLambda, bilateralSigma, samHasNegClick, memoryBankEnabled, occlusionFrames, lastParamsKey };
}

function syncSimWithParams(sim: LabV2Sim, params: LabParams): void {
  const next = toSimParams(params);
  if (sim.lastParamsKey !== next.lastParamsKey) {
    Object.assign(sim, next);
  }
}

const LabV2Inspector: React.FC<LabInspectorProps<LabV2Sim>> = ({ params, setParam }) => {
  const p = toSimParams(params);
  return React.createElement(
    "div",
    { style: { display: "flex", flexDirection: "column", gap: "10px", fontSize: "12px" } },
    React.createElement(
      "div",
      { style: { display: "flex", gap: "6px" } },
      [
        { key: "potts", label: "Potts ICM" },
        { key: "sam_mem", label: "SAM & Memory" }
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
    ),
    p.view === "potts"
      ? React.createElement(
          "div",
          { style: { display: "flex", flexDirection: "column", gap: "8px" } },
          React.createElement(
            "div",
            null,
            React.createElement("label", { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } }, `Potts Lambda: ${p.pottsLambda.toFixed(1)}`),
            React.createElement("input", {
              type: "range",
              min: 0.0,
              max: 5.0,
              step: 0.1,
              value: p.pottsLambda,
              onChange: (e: React.ChangeEvent<HTMLInputElement>) => setParam("pottsLambda", parseFloat(e.target.value)),
              style: { width: "100%" }
            })
          ),
          React.createElement(
            "div",
            null,
            React.createElement("label", { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } }, `Bilateral Sigma: ${p.bilateralSigma.toFixed(2)}`),
            React.createElement("input", {
              type: "range",
              min: 0.05,
              max: 1.0,
              step: 0.05,
              value: p.bilateralSigma,
              onChange: (e: React.ChangeEvent<HTMLInputElement>) => setParam("bilateralSigma", parseFloat(e.target.value)),
              style: { width: "100%" }
            })
          )
        )
      : React.createElement(
          "div",
          { style: { display: "flex", flexDirection: "column", gap: "8px" } },
          React.createElement(
            "label",
            { style: { display: "flex", alignItems: "center", gap: "8px", cursor: "pointer", color: PALETTE.ink } },
            React.createElement("input", {
              type: "checkbox",
              checked: p.samHasNegClick,
              onChange: (e: React.ChangeEvent<HTMLInputElement>) => setParam("samHasNegClick", e.target.checked)
            }),
            "SAM Neg Click"
          ),
          React.createElement(
            "label",
            { style: { display: "flex", alignItems: "center", gap: "8px", cursor: "pointer", color: PALETTE.ink } },
            React.createElement("input", {
              type: "checkbox",
              checked: p.memoryBankEnabled,
              onChange: (e: React.ChangeEvent<HTMLInputElement>) => setParam("memoryBankEnabled", e.target.checked)
            }),
            "Memory Bank"
          ),
          React.createElement(
            "div",
            null,
            React.createElement("label", { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } }, `Occlusion Span: ${p.occlusionFrames}`),
            React.createElement("input", {
              type: "range",
              min: 0,
              max: 6,
              step: 1,
              value: p.occlusionFrames,
              onChange: (e: React.ChangeEvent<HTMLInputElement>) => setParam("occlusionFrames", parseInt(e.target.value, 10)),
              style: { width: "100%" }
            })
          )
        )
  );
};

export const labV2PottsMaskSamTemporalMemory: LabDefinition<LabV2Sim> = {
  slug: "potts-mask-sam-temporal-memory",
  code: "V.2",
  pillarId: "pillar7_cv",
  title: "Potts/CRF Mask Classification, SAM Prompting & Temporal Video Memory",
  shortTitle: "Potts, SAM & Memory",
  subtitle: "Explore bilateral Potts/CRF energy minimization, Segment Anything prompt ambiguity, and SAM 2 temporal memory banks across occlusions.",
  tags: ["Spatial CV", "ML Architecture", "2026 Frontier"],
  previewKind: "potts-sam",
  controlsSummary: "Switch between Potts ICM mask denoising and SAM/Memory tracking views; tune smoothness lambda, bilateral sigma, negative clicks, and occlusion span.",
  landmarkPapers: ["boykov2001graphcuts", "kirillov2023sam", "ravi2024sam2"],

  defaultParams: DEFAULT_PARAMS,

  initSim: (params: LabParams): LabV2Sim => toSimParams(params),
  resetSim: (sim: LabV2Sim, params: LabParams) => {
    Object.assign(sim, toSimParams(params));
  },

  presets: [
    {
      id: "raw-unary",
      label: "Raw Unary Noise",
      description: "Noisy unary pixel mask with zero pairwise Potts smoothness penalty.",
      params: { view: "potts", pottsLambda: 0.0, bilateralSigma: 0.25, samHasNegClick: false, memoryBankEnabled: true, occlusionFrames: 3 }
    },
    {
      id: "clean-potts",
      label: "Clean Bilateral Potts",
      description: "ICM energy descent cleaning speckles while preserving crisp object edges.",
      params: { view: "potts", pottsLambda: 1.6, bilateralSigma: 0.25, samHasNegClick: false, memoryBankEnabled: true, occlusionFrames: 3 }
    },
    {
      id: "sam-ambig",
      label: "SAM Ambiguous 1-Click",
      description: "Single positive point prompt leaving uncertainty across sub-part, whole object, and background.",
      params: { view: "sam_mem", pottsLambda: 1.6, bilateralSigma: 0.25, samHasNegClick: false, memoryBankEnabled: false, occlusionFrames: 3 }
    },
    {
      id: "sam-memory",
      label: "SAM Resolved + Memory",
      description: "Negative click isolates the sub-part mask while SAM 2 memory tracks cleanly past occlusion.",
      params: { view: "sam_mem", pottsLambda: 1.6, bilateralSigma: 0.25, samHasNegClick: true, memoryBankEnabled: true, occlusionFrames: 3 }
    }
  ],

  controls: [
    {
      kind: "segment",
      key: "view",
      label: "View Mode",
      options: [
        { label: "Potts ICM", value: "potts" },
        { label: "SAM & Memory", value: "sam_mem" }
      ]
    },
    {
      kind: "slider",
      key: "pottsLambda",
      label: "Potts Lambda",
      min: 0.0,
      max: 5.0,
      step: 0.1,
      visibleWhen: (p: LabParams) => String(p.view ?? "potts") === "potts"
    },
    {
      kind: "slider",
      key: "bilateralSigma",
      label: "Bilateral Sigma",
      min: 0.05,
      max: 1.0,
      step: 0.05,
      visibleWhen: (p: LabParams) => String(p.view ?? "potts") === "potts"
    },
    {
      kind: "toggle",
      key: "samHasNegClick",
      label: "SAM Neg Click",
      visibleWhen: (p: LabParams) => String(p.view ?? "potts") === "sam_mem"
    },
    {
      kind: "toggle",
      key: "memoryBankEnabled",
      label: "Memory Bank",
      visibleWhen: (p: LabParams) => String(p.view ?? "potts") === "sam_mem"
    },
    {
      kind: "slider",
      key: "occlusionFrames",
      label: "Occlusion Span",
      min: 0,
      max: 6,
      step: 1,
      visibleWhen: (p: LabParams) => String(p.view ?? "potts") === "sam_mem"
    }
  ],

  introPages: [
    {
      id: "intro-1",
      kicker: "Graphical Models",
      title: "Why Pixelwise Masks Need Spatial Coherence",
      body: "Imagine a warehouse robot reaching into a cluttered bin to pick up a coffee mug. If its vision mask breaks into scattered confetti holes, the fingers can pinch empty air or slam into the bin wall. Scoring each pixel in isolation using a **unary data cost** $\\psi_u(y_i)$ leaves salt-and-pepper speckles whenever lighting flickers, a **pixel-classifier estimation artifact** rather than holes in the real mug. To enforce smooth regions, graphical models from [Lab M.5](#lab=graphical-models-dsep-belief-prop) add a **pairwise Potts penalty** $\\lambda \\cdot \\mathbb{I}[y_i \\ne y_j]$ between adjacent pixels, where $\\mathbb{I}$ equals `1` on disagreement and `0` on agreement while $\\lambda$ sets smoothing strength.\n\nLook at this screen right now. On the left (or top), two $10 \\times 10$ masks compare noisy blue **Unary** guesses (`41%` IoU, where Intersection over Union divides overlapping foreground pixels by combined foreground pixels) against purple **ICM** refinement above the draggable lambda handle. Because $\\lambda = 0$ right now, pairwise smoothing is inactive and the right (or bottom) energy plot stays flat at `0.1`. Next, we add edge-aware weighting so smoothing cleans speckles without blurring crisp object borders.",
      callout: "Unary evidence scores each pixel alone; pairwise Potts penalties reward neighboring pixels that agree.",
      presetPatch: { view: "potts", pottsLambda: 0.0, bilateralSigma: 0.25 }
    },
    {
      id: "intro-2",
      kicker: "Edge Preservation",
      title: "Bilateral Weights Keep Boundaries Sharp",
      body: "Slide 1 added a neighbor penalty to remove scattered speckles, yet uniform smoothing creates a new problem: it also tries to erase real object corners and thin handles. **Bilateral weighting** fixes this by scaling each neighbor penalty with $w_{ij} = \\exp(-(I_i - I_j)^2 / (2\\sigma^2))$, where $\\Delta I = I_i - I_j$ is the brightness jump between pixels $i$ and $j$ and $\\sigma$ controls contrast sensitivity. Across a flat mug interior where brightness barely changes, $w_{ij}$ stays close to `1` and wipes out isolated errors; across a sharp border where brightness jumps, $w_{ij}$ drops near `0` so the boundary stays crisp.\n\nTo minimize this combined energy on the discrete grid, **Iterated Conditional Modes (ICM)** sweeps through pixels one by one for five passes, flipping any pixel whose opposite label lowers total energy. On screen right now at $\\lambda = 1.6$, the purple energy curve on the right (or bottom) drops sharply from `87.0` to `7.9` and **Refined IoU** climbs from `41%` to `100%`. The tradeoff is speed versus optimality: ICM runs rapidly but can settle in local minima, whereas exact graph cuts find global optima on binary energies. Next, we move from static pixel smoothing to interactive promptable segmentation.",
      callout: "Bilateral contrast weights clear noisy interiors while turning smoothing off across sharp intensity edges.",
      presetPatch: { view: "potts", pottsLambda: 1.6, bilateralSigma: 0.25 }
    },
    {
      id: "intro-3",
      kicker: "Prompt Ambiguity",
      title: "One Click Fits Three Nested Masks in SAM",
      body: "Slides 1 and 2 cleaned noisy labels when foreground and background were already defined, yet robots often need to segment an arbitrary part on command. Building on Vision Transformer encoders from [Lab V.1](#lab=detr-set-prediction-dinov2-open-vocab), **Segment Anything (SAM)** lets a person or planner tap a single pixel to pull out an object mask. Here is the fascinating geometric puzzle: tapping once on a shirt pocket lands inside three valid nested regions at the exact same time, namely the pocket (**Sub-part**), the whole shirt (**Whole Object**), and the entire torso (**Full Background**).\n\nIf a model forced one single output, it would blur those three valid boundaries into an unusable smudge. Instead, SAM predicts three nested mask hypotheses together alongside confidence probabilities. Look at the left (or top) bars right now for one positive click $p^+ = (0.48, 0.48)$: probability spreads evenly across Sub-part (`34.9%`), Whole Object (`36.7%`), and Full Background (`28.4%`), keeping posterior Shannon entropy high at `1.58` bits (near $\\log_2 3 \\approx 1.585$ bits). On the right (or bottom), a 12-frame video trace (`f0` to `f11`) previews tracking with memory OFF. Next, we see how one extra click resolves that ambiguity instantly.",
      callout: "A single positive click sits inside multiple nested object scales at once, keeping mask posterior entropy near its maximum.",
      presetPatch: { view: "sam_mem", samHasNegClick: false, memoryBankEnabled: false }
    },
    {
      id: "intro-4",
      kicker: "Disambiguation",
      title: "Negative Clicks Collapse Mask Entropy",
      body: "Slide 3 left SAM genuinely uncertain across three nested scales because a single positive click gives no clue where the desired boundary should stop. **Bayesian prompt disambiguation** solves this cleanly with one exclusion cue. Placing a single **negative click** $p^- = (0.62, 0.48)$ outside the intended Sub-part yet inside both Whole Object and Full Background tells the decoder that neither larger region can be right.\n\nEach candidate mask's prior probability gets multiplied by its point-constraint likelihood before renormalizing. On the left (or top) panel right now, adding that single negative click crashes posterior Shannon entropy from `1.58` bits down to `0.13` bits, locking green **Sub-part** at `98.5%` while Whole Object (`0.9%`) and Full Background (`0.7%`) vanish. Notice the right (or bottom) video chart, however: **Memory Bank** is still OFF, so when an occluder blocks the target starting at frame `f4`, tracking IoU sinks to `15%` at `f6` and recovers only to `53%` by `f11`. Next, we see how streaming video memory bridges multi-frame occlusions.",
      callout: "One negative exclusion click penalizes conflicting outer scales and collapses posterior entropy onto the target sub-part.",
      presetPatch: { view: "sam_mem", samHasNegClick: true, memoryBankEnabled: false }
    },
    {
      id: "intro-5",
      kicker: "Temporal Tracking",
      title: "SAM 2 Streaming Memory Recovers After Occlusion",
      body: "Slide 4 locked onto the exact sub-part in a single static photo, but real robots operate over continuous video where people, arms, or pillars pass in front of the camera. Naive video trackers chain each frame directly from the immediately preceding prediction ($t - 1 \\to t$). Once an occluder blocks the target, that frame-to-frame chain overwrites its object template with occluder pixels, causing **template drift**, a **tracker memory artifact** rather than the real object disappearing.\n\nLook at the right (or bottom) 12-frame IoU trace (`f0` to `f11`), where red shading marks four blocked frames (`f4` to `f7`). The orange **No Mem** curve drops to `10%` at `f7` and limps back only to `44%` by `f11`. **SAM 2** fixes this with a bounded **streaming memory bank** $\\mathcal{M}_{0:t-1}$: cross-attention matches the current frame query $Q = f_t$ against clean pre-occlusion keyframes stored in $K, V$, snapping the blue curve back to `89%` IoU (`90%` across a 3-frame gap). The systems tradeoff is bounded GPU memory and cross-attention compute for storing keyframes. Next, you will take the controls across all three mechanisms.",
      callout: "Cross-attending against stored pre-occlusion keyframes lets SAM 2 recover object identity swiftly once a barrier passes.",
      presetPatch: { view: "sam_mem", samHasNegClick: true, memoryBankEnabled: true, occlusionFrames: 4 }
    }
  ],

  steps: [
    {
      id: "step-1",
      title: "Denoise Unary Speckles with Potts ICM",
      body: "Let us test the graphical-model denoising from Slides 1 and 2 directly on the $10 \\times 10$ pixel grid. On the left (or top), the noisy blue **Unary** mask suffers `18%` random speckles (a pixel-classifier estimation artifact) that drag initial IoU down to `41%`. Right beside it sits the purple **ICM** output after five coordinate-descent sweeps. Currently, the pairwise Potts smoothness penalty is switched off at `0.0`, so the purple grid copies every speckle verbatim and the right (or bottom) energy curve sits flat at `0.1`.\n\nIncrease pairwise smoothness using the bottom handle or slider until bilateral Potts regularization clears every isolated speckle while keeping the object's sharp outer edge intact. Watch the purple energy curve descend monotonically across iterations on the right (or bottom) as Refined IoU climbs cleanly to `100%`.",
      tryPrompt: "Increase pairwise spatial regularization in the Potts ICM view until coordinate descent clears the speckles and drives Refined IoU to 100%.",
      presetPatch: { view: "potts", pottsLambda: 0.0, bilateralSigma: 0.25 },
      visibleControls: ["view", "pottsLambda", "bilateralSigma"],
      focusHandles: ["sim-handle"],
      takeaway: "Bilateral Potts regularization clears isolated classifier speckles while contrast weights protect sharp object edges.",
      whyExplanation: "You just watched Iterated Conditional Modes minimize a bilateral Markov Random Field energy. At each cell, ICM compares foreground versus background cost while holding neighboring labels fixed. An isolated speckle surrounded by uniform interior pixels pays a large neighbor mismatch penalty and flips immediately, while pixels across the high-contrast object border stay decoupled because $\\exp(-\\Delta I^2 / 2\\sigma^2)$ shrinks near zero there.",
      goal: {
        prompt: "Eliminate the noisy unary speckles in Potts ICM view to recover a clean, coherent foreground mask while preserving sharp object edges.",
        hint: "Drag the handle rightward or raise Potts Lambda above its zero baseline while watching the energy trace drop and the refined grid clear.",
        check: (sim: LabV2Sim) => sim.view === "potts" && sim.pottsLambda >= 1.2,
        progressText: (sim: LabV2Sim) => `Potts Lambda = ${sim.pottsLambda.toFixed(1)}`
      },
      formalization: {
        label: "Bilateral Potts Energy",
        formula: "E(y) = \\sum_i \\psi_u(y_i) + \\lambda \\sum_{(i,j)} \\exp\\!\\left(-\\frac{(I_i - I_j)^2}{2\\sigma^2}\\right) \\mathbb{I}[y_i \\ne y_j]",
        citations: ["boykov2001graphcuts"]
      },
      microCheck: {
        question: "Suppose you raise Bilateral Sigma $\\sigma$ to a very large value while keeping Potts Lambda high. What artifact appears on the refined mask?",
        options: [
          "Pairwise neighbor weights drop to zero everywhere so speckles never get removed.",
          "The bilateral exponential stays near `1` even across sharp intensity borders, causing smoothing to bleed across true object edges.",
          "ICM stops descending monotonically and starts increasing total energy each sweep.",
          "Unary pixel evidence automatically doubles on foreground cells."
        ],
        correctIndex: 1,
        hint: "Evaluate $\\exp(-\\Delta I^2 / (2\\sigma^2))$ when $\\sigma$ becomes much larger than any edge jump $\\Delta I$.",
        explanation: "When $\\sigma$ is huge, $\\Delta I^2 / (2\\sigma^2) \\approx 0$ even across sharp edges, turning bilateral weighting into uniform smoothing that erodes crisp boundaries and fine corners."
      }
    },
    {
      id: "step-2",
      title: "Resolve SAM Hierarchy with a Negative Click",
      body: "Step 1 cleaned noisy pixels using local brightness edges on a fixed grid. Now switch into the **SAM & Memory** view to confront hierarchical prompt ambiguity. On the left (or top) panel, a single positive inclusion click $p^+ = (0.48, 0.48)$ falls inside three valid nested scales at once: green **Sub-part** (`34.9%`), blue **Whole Object** (`36.7%`), and orange **Full Background** (`28.4%`), keeping Shannon entropy near its maximum at `1.58` bits.\n\nInstead of forcing the decoder to guess or average incompatible boundaries, supply an exclusion cue that rules out the enclosing outer scales. Watch posterior entropy collapse sharply toward zero as Sub-part captures nearly all probability mass (`98.5%`).",
      tryPrompt: "In the SAM & Memory view, disambiguate the nested three-mask hierarchy so posterior entropy collapses and Sub-part claims nearly all probability mass.",
      presetPatch: { view: "sam_mem", samHasNegClick: false, memoryBankEnabled: false, occlusionFrames: 3 },
      bridgePages: [
        {
          id: "bridge-2",
          kicker: "Interactive Prompting",
          title: "Turning Clicks into Log-Likelihood Updates",
          body: "In Step 1, brightness contrast separated a single object from background on a static grid. Real scenes stack nested parts inside larger objects: clicking once on a car door hits the door, the whole car, and the entire street behind it simultaneously. Averaging those scales produces a blurry mask that matches none of them.\n\n**SAM** preserves all valid scales by treating point prompts as **Bayesian likelihood updates** over candidate masks $m$. A positive inclusion click $p^+$ boosts every mask containing that point, while a negative exclusion click $p^-$ applies likelihood $\\ell(p^- \\notin m)$ that heavily penalizes any outer mask covering the excluded pixel. Next, you will add that exclusion click and watch posterior entropy collapse.",
          callout: "Positive clicks include matching hypotheses; negative clicks prune conflicting enclosing scales."
        }
      ],
      visibleControls: ["view", "samHasNegClick"],
      focusHandles: ["sim-handle"],
      takeaway: "A single negative exclusion prompt sharply collapses SAM mask posterior entropy by ruling out enclosing outer scales.",
      whyExplanation: "You just applied Bayesian prompt disambiguation to a nested object hierarchy. Multiplying each candidate's prior score by the exclusion likelihood at $p^- = (0.62, 0.48)$ severely penalizes both Whole Object and Full Background because both contain that excluded point, while Sub-part avoids it and absorbs `98.5%` of the normalized posterior.",
      goal: {
        prompt: "Resolve the single-click SAM ambiguity so posterior entropy collapses below `0.20` bits and Sub-part locks in as the dominant mask.",
        hint: "A positive click alone hits all three nested scales. Enable the negative exclusion prompt control to rule out the two larger outer masks.",
        check: (sim: LabV2Sim) => sim.view === "sam_mem" && sim.samHasNegClick === true,
        progressText: (sim: LabV2Sim) => `Neg Click = ${sim.samHasNegClick ? "ON" : "OFF"}`
      },
      formalization: {
        label: "Mask Posterior Under Prompts",
        formula: "P(m \\mid p^+, p^-) \\propto P(m) \\, \\ell(p^+ \\in m) \\, \\ell(p^- \\notin m)",
        citations: ["kirillov2023sam"]
      },
      microCheck: {
        question: "Why does SAM output three separate nested masks for a single click instead of training a single mask head with pixelwise cross-entropy?",
        options: [
          "A single-mask head would average across conflicting valid scales (sub-part vs whole object) during training, yielding blurry uncertain boundaries.",
          "Vision Transformers can only emit tensors whose channel count is a multiple of three.",
          "Positive point prompts cannot be encoded unless paired with three separate cameras.",
          "Potts smoothness forces every image to contain exactly three semantic classes."
        ],
        correctIndex: 0,
        hint: "Ask what happens to a unimodal predictor when the same click label sometimes means a door and sometimes means the whole car.",
        explanation: "With one click, multiple nested masks are genuinely valid. Predicting three ranked hypotheses and supervising the best match (winner-takes-all) prevents the decoder from averaging incompatible boundaries together."
      }
    },
    {
      id: "step-3",
      title: "Recover Object Identity with a Memory Bank",
      body: "Step 2 pinned down the exact sub-part on a single static frame. Now examine the right (or bottom) 12-frame video tracking plot (`f0` to `f11`, IoU from `0%` to `100%`). Red shading marks a solid barrier passing in front of the target starting at frame `f4`. Notice that template loss after occlusion is a **tracker memory artifact**, not the object vanishing from the room.\n\nRight now, temporal memory conditioning is inactive, so the blue tracking curve overlaps the orange memoryless baseline, sinking to `15%` at `f6` and recovering only to `53%` by `f11`. Activate temporal keyframe conditioning across a multi-frame occlusion (at least three blocked frames) so the blue curve jumps back cleanly toward `90%` IoU once the barrier clears.",
      tryPrompt: "In the SAM & Memory view, keep a multi-frame occlusion active while restoring high post-occlusion tracking IoU through temporal memory conditioning.",
      presetPatch: { view: "sam_mem", samHasNegClick: true, memoryBankEnabled: false, occlusionFrames: 3 },
      bridgePages: [
        {
          id: "bridge-3",
          kicker: "Video Tracking",
          title: "Why Single-Frame Propagation Drifts",
          body: "Step 2 isolated an object cleanly in one frame, yet embodied robots track moving parts across continuous video where arms or shelves routinely block the lens. A naive tracker propagates the mask strictly from frame $t - 1$ to frame $t$. The instant an occluder enters, frame $t - 1$ contains the barrier instead of the target, so each blocked tick compounds template drift.\n\n**SAM 2** breaks that fragile single-step chain with a bounded **streaming memory bank** $\\mathcal{M}_{0:t-1}$. Instead of trusting only the previous frame, each new frame feature $Q = f_t$ runs cross-attention over clean pre-occlusion keyframes stored as keys and values $K, V$. Next, you will turn memory conditioning on across a multi-frame blockage and compare recovery curves.",
          callout: "Streaming keyframe memory keeps uncorrupted object references available when a multi-frame occlusion clears."
        }
      ],
      visibleControls: ["view", "memoryBankEnabled", "occlusionFrames"],
      focusHandles: ["sim-handle"],
      takeaway: "Cross-attending to stored pre-occlusion keyframes lets SAM 2 snap tracking IoU back rapidly once an occluder leaves view.",
      whyExplanation: "You just contrasted single-frame Markov propagation against cross-frame keyframe memory. Without a memory bank, every occluded frame corrupts the sole template carried forward, leaving the orange trace stuck near `53%` after the barrier passes. Enabling memory attention lets the query at frame `f7` match directly against clean appearances saved before `f4`, re-identifying the target and restoring `90%` IoU within two frames.",
      goal: {
        prompt: "Recover strong post-occlusion tracking IoU across a multi-frame blockage (3+ blocked frames) by enabling temporal memory conditioning.",
        hint: "Keep the red occlusion span at three frames or longer and switch on the Memory Bank toggle so the blue curve separates cleanly above the orange drift trace.",
        check: (sim: LabV2Sim) => sim.view === "sam_mem" && sim.memoryBankEnabled === true && sim.occlusionFrames >= 3,
        progressText: (sim: LabV2Sim) => `Memory = ${sim.memoryBankEnabled ? "ON" : "OFF"}, Span = ${sim.occlusionFrames}f`
      },
      formalization: {
        label: "Memory Attention Conditioning",
        formula: "f_t^{\\text{cond}} = \\text{CrossAttn}\\!\\left(Q = f_t, \\; K,V = \\mathcal{M}_{0:t-1}\\right)",
        citations: ["ravi2024sam2"]
      },
      microCheck: {
        question: "Why does SAM 2 bound its streaming memory bank to a fixed FIFO queue of recent frames plus prompted keyframes instead of storing every past frame forever?",
        options: [
          "Storing older frames would erase the positive point prompt from frame zero.",
          "Attending to an unbounded video history grows compute and VRAM linearly with video length, breaking real-time streaming latency.",
          "Cross-attention can mathematically accept at most two key frames.",
          "Bilateral Potts weights become negative after twelve video frames."
        ],
        correctIndex: 1,
        hint: "Think about what happens to cross-attention memory and latency over a 10-minute robot video stream.",
        explanation: "A bounded FIFO memory queue combined with high-confidence prompted keyframes keeps per-frame cross-attention cost constant in time while retaining clean pre-occlusion appearances."
      }
    }
  ],

  masteryQuiz: [
    {
      id: "q1",
      title: "Potts Smoothness Term",
      question: "A pixelwise segmentation network produces isolated foreground speckles inside a smooth background wall. How does adding a pairwise Potts term clean them up?",
      options: [
        "It raises the overall brightness of foreground pixels until speckles blend into the wall.",
        "It adds an energy penalty whenever adjacent pixels disagree, making isolated single-pixel flips expensive compared to matching their four neighbors.",
        "It deletes the unary likelihood term so every pixel takes the same global label.",
        "It stores previous video frames in a streaming cross-attention queue."
      ],
      correctIndex: 1,
      hint: "Count how many disagreeing neighbor edges surround one isolated speckle pixel.",
      explanation: "An isolated speckle disagrees with all four surrounding neighbors, incurring four Potts penalties; flipping it to match its neighborhood drops total energy immediately."
    },
    {
      id: "q2",
      title: "Bilateral Edge Weight",
      question: "Why does a bilateral CRF multiply the Potts penalty by $\\exp(-(I_i - I_j)^2 / (2\\sigma^2))$ instead of using one constant smoothness weight across the whole image?",
      options: [
        "To blur sharp object edges smoothly across high-contrast boundaries.",
        "To guarantee that ICM runs in a single iteration without checking neighbors.",
        "To weaken smoothing across sharp intensity jumps so object borders stay crisp while flat interiors still denoise.",
        "To force the energy function to become strictly linear in pixel coordinates."
      ],
      correctIndex: 2,
      hint: "Compare the exponential factor inside a flat region ($\\Delta I \\approx 0$) versus across a sharp edge (large $\\Delta I$).",
      explanation: "When adjacent pixels have similar brightness inside an object, the weight stays near `1` and removes noise; across a sharp contrast border, the weight drops toward `0`, allowing labels to switch cleanly."
    },
    {
      id: "q3",
      title: "SAM Negative Prompts",
      question: "After placing one positive click on a robot gripper jaw, SAM reports high entropy spread across Jaw (`35%`), Full Arm (`37%`), and Robot+Table (`28%`). What happens when you add a negative click on the arm wrist?",
      options: [
        "The exclusion likelihood sharply penalizes Full Arm and Robot+Table while sparing Jaw, collapsing posterior entropy onto the jaw mask.",
        "Posterior entropy rises further because two clicks always create more ambiguity than one.",
        "The positive click on the jaw is cancelled so all three probabilities become zero.",
        "SAM switches from mask decoding to 1D Potts coordinate descent."
      ],
      correctIndex: 0,
      hint: "Check which of the three nested hypotheses contain the excluded wrist pixel.",
      explanation: "Because the negative click lies inside Full Arm and Robot+Table but outside Jaw, Bayesian likelihood updating suppresses the two larger masks and concentrates probability on Jaw."
    },
    {
      id: "q4",
      title: "SAM 2 Temporal Memory",
      question: "During a kitchen manipulation video, a person walks in front of a tracked bowl for four frames. Why does SAM 2 recover high IoU far faster than a frame-to-frame mask propagator?",
      options: [
        "SAM 2 discards all mask predictions whenever any pixel changes color.",
        "SAM 2 freezes the camera frame rate until the occluder leaves the kitchen.",
        "SAM 2 ignores the current video frame and replays the mask from frame zero verbatim.",
        "SAM 2 cross-attends the current frame against uncorrupted pre-occlusion keyframes stored in its streaming memory bank."
      ],
      correctIndex: 3,
      hint: "Compare chaining from the occluded frame $t - 1$ against querying clean historical features.",
      explanation: "Frame-to-frame propagation overwrites its template with occluder pixels during the four-frame gap, whereas SAM 2 queries clean historical keyframes from before the blockage to re-identify the bowl immediately."
    },
    {
      id: "q5",
      title: "ICM Coordinate Descent",
      question: "How does Iterated Conditional Modes (ICM) minimize a discrete Potts energy, and what is its main optimization tradeoff?",
      options: [
        "It evaluates all $2^{100}$ labelings exhaustively, guaranteeing the global minimum in exponential time.",
        "It greedily updates one pixel at a time to lower local energy, giving fast monotonic descent that can stop at local minima.",
        "It adds random Gaussian noise to pixel labels each sweep so energy fluctuates upward.",
        "It converts discrete foreground labels into continuous optical flow vectors."
      ],
      correctIndex: 1,
      hint: "ICM is a fast local coordinate-descent scheme rather than a global max-flow solver.",
      explanation: "ICM sequentially picks the lower-energy label for each pixel given fixed neighbors, ensuring rapid monotonic energy decrease, though unlike global graph cuts it can settle in a local optimum."
    }
  ],

  diveDeeper: [
    {
      id: "dd-intro-1",
      slideId: "intro-1",
      title: "Pairwise Markov Random Fields and the Potts Energy",
      category: "theory",
      markdown: "In a pairwise Markov Random Field (MRF) over a pixel grid $\\mathcal{V}$ with 4-connected neighborhood $\\mathcal{E}$, the joint posterior $P(y \\mid I) \\propto \\exp(-E(y))$ turns MAP segmentation into minimizing a Gibbs energy $E(y)$. The unary term $\\psi_u(y_i) = -\\log P(y_i \\mid I_i)$ captures local pixel evidence, while the Potts interaction $\\lambda \\mathbb{I}[y_i \\neq y_j]$ penalizes boundary length. Setting $\\lambda = 0$ assumes conditional independence across pixels, leaving salt-and-pepper classifier errors uncorrected.",
      formula: "P(y \\mid I) = \\frac{1}{Z(I)}\\exp\\!\\left(-\\sum_{i \\in \\mathcal{V}} \\psi_u(y_i) - \\sum_{(i,j) \\in \\mathcal{E}} \\psi_p(y_i, y_j)\\right)",
      citations: ["boykov2001graphcuts", "bishop2006prml"]
    },
    {
      id: "dd-intro-2",
      slideId: "intro-2",
      title: "Submodular Graph Cuts vs Local ICM Optimization",
      category: "theory",
      markdown: "Boykov, Veksler, and Zabih (2001) proved that binary Potts energies with nonnegative contrast-sensitive weights $w_{ij} \\ge 0$ are submodular and can be minimized globally in low-order polynomial time via $s$-$t$ min-cut / max-flow. For multi-label segmentation ($K > 2$), the exact problem becomes NP-hard, motivating $\\alpha$-expansion moves or fast coordinate-descent methods like Iterated Conditional Modes (ICM), which sweep pixels deterministically in $O(|\\mathcal{V}|)$ per pass at the cost of local-minimum sensitivity.",
      formula: "w_{ij} = \\exp\\!\\left(-\\frac{\\|I_i - I_j\\|_2^2}{2\\sigma^2}\\right), \\qquad \\psi_p(0,0) + \\psi_p(1,1) \\le \\psi_p(0,1) + \\psi_p(1,0)",
      citations: ["boykov2001graphcuts"]
    },
    {
      id: "dd-intro-3",
      slideId: "intro-3",
      title: "Segment Anything (SAM) Ambiguity-Aware Multi-Mask Decoding",
      category: "architecture",
      markdown: "Kirillov et al. (2023) decouple heavy ViT image encoding from a lightweight two-way prompt-to-image mask decoder running in milliseconds. To handle single-click part-whole ambiguity without regressing blurry averages, SAM predicts three nested masks (sub-part, part, whole) plus IoU confidence heads and backpropagates loss strictly through the single hypothesis with lowest error (minimum-over-hypotheses training), preserving sharp, multimodal structural boundaries.",
      formula: "\\mathcal{L}_{\\text{ambig}} = \\min_{k \\in \\{1,2,3\\}} \\left(\\mathcal{L}_{\\text{focal}}(\\hat{m}_k, m^*) + \\mathcal{L}_{\\text{dice}}(\\hat{m}_k, m^*)\\right)",
      citations: ["kirillov2023sam", "dosovitskiy2021vit"]
    },
    {
      id: "dd-intro-4",
      slideId: "intro-4",
      title: "Bayesian Likelihood Updates and Information Gain of Exclusion Prompts",
      category: "theory",
      markdown: "Treating prompt clicks as noisy observations over candidate segmentation hypotheses yields $P(m \\mid p^+, p^-) \\propto P(m)\\,\\ell(p^+ \\in m)\\,\\ell(p^- \\notin m)$. An informative negative click placed inside the symmetric difference $m_{\\text{outer}} \\setminus m_{\\text{inner}}$ maximizes conditional entropy reduction $H(m \\mid p^+) - H(m \\mid p^+, p^-)$, steering interactive annotation loops toward the exact pixel that cuts the remaining hypothesis set cleanly.",
      formula: "\\Delta H = H(m \\mid p^+) - H(m \\mid p^+, p^-) = I(m;\\, p^- \\mid p^+)",
      citations: ["kirillov2023sam", "bishop2006prml"]
    },
    {
      id: "dd-intro-5",
      slideId: "intro-5",
      title: "SAM 2 Streaming Memory Architecture and Occlusion Recovery",
      category: "systems",
      markdown: "Ravi et al. (2024) extend promptable image segmentation to real-time video by inserting a memory-attention block between a hierarchical Hiera image encoder and the mask decoder. A bounded FIFO memory bank stores encoded features from the $N$ most recent frames alongside prompted keyframes and an occlusion score token. When the target disappears behind a barrier, the occlusion head suppresses corrupting writes into memory, preserving clean keys so cross-attention restores full mask IoU upon reappearance.",
      formula: "\\mathcal{M}_t = \\text{FIFO}_N\\!\\left(\\{m_{t-1}, \\dots, m_{t-N}\\}\\right) \\cup \\mathcal{M}_{\\text{prompt}}",
      citations: ["ravi2024sam2", "vaswani2017attention"]
    },
    {
      id: "dd-step-1",
      slideId: "step-1",
      title: "Selecting Lambda and Sigma: Denoising vs Over-Smoothing",
      category: "systems",
      markdown: "In bilateral CRF post-processing (including dense Gaussian CRFs used atop early semantic segmentation nets), $\\lambda$ and $\\sigma$ govern distinct physical scales. Raising $\\lambda$ strengthens spatial regularization across all edges proportionally, while $\\sigma$ sets the brightness contrast threshold at which edge stopping activates. If $\\sigma$ is set smaller than sensor camera noise, even interior flat pixels look like edges and speckles survive; if $\\sigma$ is set larger than the foreground-background contrast, true boundaries wash out.",
      formula: "\\Delta E_i = \\left(\\psi_u(1) - \\psi_u(0)\\right) + \\lambda \\sum_{j \\in \\mathcal{N}(i)} w_{ij}\\,(1 - 2 y_j)",
      citations: ["boykov2001graphcuts"]
    },
    {
      id: "dd-bridge-2",
      slideId: "bridge-2",
      title: "Prompt Encoders: Positional Embeddings for Points, Boxes, and Masks",
      category: "architecture",
      markdown: "SAM converts sparse user cues into transformer tokens by summing random Fourier positional encodings of normalized $(x, y)$ coordinates with learned type embeddings distinguishing positive foreground clicks, negative background clicks, and top-left/bottom-right box corners. Dense mask prompts pass through strided convolutions and add directly to the image feature map. Two-way cross-attention then updates both prompt tokens and image embeddings jointly before dot-product mask generation.",
      formula: "e_{\\text{prompt}}(p, c) = \\text{PE}(x_p, y_p) + e_{\\text{type}}(c), \\qquad c \\in \\{\\text{pos}, \\text{neg}, \\text{box}_1, \\text{box}_2\\}",
      citations: ["kirillov2023sam"]
    },
    {
      id: "dd-step-2",
      slideId: "step-2",
      title: "Evaluating Interactive Segmentation Efficiency via NoC Metrics",
      category: "systems",
      markdown: "Interactive segmentation systems are benchmarked by Number of Clicks (NoC@85 and NoC@90), counting how many corrective positive or negative clicks are needed to push mask IoU past `85%` or `90%`. Because SAM's multi-mask head already proposes nested sub-part and whole-object hypotheses on click one, a single strategically placed negative click typically eliminates ambiguity in one step rather than requiring repeated boundary tracing.",
      formula: "H(P) = -\\sum_{k=1}^{3} P(m_k \\mid p^+, p^-) \\log_2 P(m_k \\mid p^+, p^-)",
      citations: ["kirillov2023sam"]
    },
    {
      id: "dd-bridge-3",
      slideId: "bridge-3",
      title: "Compounding Error in Markov Mask Propagation",
      category: "theory",
      markdown: "When a video tracker conditions frame $t$ solely on frame $t - 1$, segmentation accuracy follows a Markov chain whose error accumulates multiplicatively across occlusions or motion blur. Once the predicted mask latches onto an occluding foreground object for even two frames, the appearance prototype drifts away from the original object, making recovery after reappearance slow or impossible without re-prompting or long-horizon memory.",
      formula: "P(M_t \\mid I_{0:t}) \\approx P(M_t \\mid I_t, M_{t-1}) \\quad \\text{(drifts when } I_{t-1} \\text{ is occluded)}",
      citations: ["ravi2024sam2"]
    },
    {
      id: "dd-step-3",
      slideId: "step-3",
      title: "Cross-Attention Memory Scaling and Object Pointers in SAM 2",
      category: "systems",
      markdown: "Conditioning every spatial token of frame $t$ against $K$ stored memory frames via full cross-attention scales as $O(K \\cdot (HW)^2 d)$ unless spatial resolution is kept compact. SAM 2 pairs compact spatial memory maps with lightweight 1D object pointer vectors extracted from each frame's mask decoder output, letting the tracker match both fine spatial detail and high-level semantic identity across occlusions while running above `40` FPS on modern GPUs.",
      formula: "\\text{Attn}(Q_t, K_{\\mathcal{M}}, V_{\\mathcal{M}}) = \\text{softmax}\\!\\left(\\frac{Q_t K_{\\mathcal{M}}^{\\top}}{\\sqrt{d_k}}\\right) V_{\\mathcal{M}}",
      citations: ["ravi2024sam2", "vaswani2017attention"]
    }
  ],

  getHandles: (safe: SafeRect, state: LabRenderState<LabV2Sim>): DragHandle[] => {
    syncSimWithParams(state.sim, state.params);
    const two = computeResponsiveTwoPanels(safe, true, true);
    const isUltraCompact = two.left.h < 135;
    const trackX0 = two.left.x + 28;
    const trackX1 = Math.max(trackX0 + 24, two.left.x + two.left.w - 28);
    const handleY = isUltraCompact ? two.left.y + two.left.h - 10 : two.left.y + two.left.h - 14;
    const t =
      state.sim.view === "potts"
        ? clamp(state.sim.pottsLambda / 5.0, 0, 1)
        : clamp(state.sim.occlusionFrames / 6.0, 0, 1);
    return [
      {
        id: "sim-handle",
        x: trackX0 + t * (trackX1 - trackX0),
        y: handleY,
        radius: isUltraCompact ? 7 : 9,
        label:
          state.sim.view === "potts"
            ? `lambda: ${state.sim.pottsLambda.toFixed(1)}`
            : `span: ${state.sim.occlusionFrames}f`
      }
    ];
  },

  onDrag: (handleId: string, pointer: PointerCtx, sim: LabV2Sim) => {
    if (handleId === "sim-handle") {
      const two = computeResponsiveTwoPanels(pointer.safe, true, true);
      const trackX0 = two.left.x + 28;
      const trackX1 = Math.max(trackX0 + 24, two.left.x + two.left.w - 28);
      const inTrack = pointer.x >= trackX0 - 12 && pointer.x <= trackX1 + 12;

      if (sim.view === "potts") {
        const raw = inTrack
          ? clamp((pointer.x - trackX0) / (trackX1 - trackX0), 0, 1) * 5.0
          : sim.pottsLambda + pointer.dx * 0.02;
        const nextLambda = Number(clamp(raw, 0.0, 5.0).toFixed(1));
        sim.pottsLambda = nextLambda;
        sim.lastParamsKey = buildParamsKey(sim);
        pointer.setParam?.("pottsLambda", nextLambda);
      } else {
        const raw = inTrack
          ? clamp((pointer.x - trackX0) / (trackX1 - trackX0), 0, 1) * 6.0
          : sim.occlusionFrames + pointer.dx * 0.04;
        const nextSpan = clamp(Math.round(raw), 0, 6);
        sim.occlusionFrames = nextSpan;
        sim.lastParamsKey = buildParamsKey(sim);
        pointer.setParam?.("occlusionFrames", nextSpan);
      }
    }
  },

  getHud: (sim: LabV2Sim, params: LabParams): HudMetric[] => {
    syncSimWithParams(sim, params);
    const res = computePottsMaskSamMemory({
      pottsLambda: sim.pottsLambda,
      bilateralSigma: sim.bilateralSigma,
      samHasNegClick: sim.samHasNegClick,
      memoryBankEnabled: sim.memoryBankEnabled,
      occlusionFrames: sim.occlusionFrames
    });

    if (sim.view === "potts") {
      return [
        { label: "Init IoU", value: `${(res.initialIou * 100).toFixed(0)}%`, tone: "orange" },
        { label: "Refined IoU", value: `${(res.refinedIou * 100).toFixed(0)}%`, tone: "green" },
        { label: "Init Energy", value: res.initialEnergy.toFixed(1), tone: "ink" },
        { label: "Final Energy", value: res.finalEnergy.toFixed(1), tone: "blue" }
      ];
    }
    const topScore = Math.max(...res.samMasks.map((m) => m.score));
    const endIou = res.videoTrace[res.videoTrace.length - 1].memBankIou;
    return [
      { label: "SAM Top", value: `${(topScore * 100).toFixed(0)}%`, tone: "blue" },
      { label: "Entropy", value: `${res.samMasks[0].entropy.toFixed(2)}b`, tone: "purple" },
      { label: "End IoU", value: `${(endIou * 100).toFixed(0)}%`, tone: "green" },
      { label: "Memory", value: sim.memoryBankEnabled ? "ON" : "OFF", tone: sim.memoryBankEnabled ? "green" : "orange" }
    ];
  },

  draw: (ctx: CanvasRenderingContext2D, safe: SafeRect, state: LabRenderState<LabV2Sim>) => {
    syncSimWithParams(state.sim, state.params);
    const sim = state.sim;
    const res = computePottsMaskSamMemory({
      pottsLambda: sim.pottsLambda,
      bilateralSigma: sim.bilateralSigma,
      samHasNegClick: sim.samHasNegClick,
      memoryBankEnabled: sim.memoryBankEnabled,
      occlusionFrames: sim.occlusionFrames
    });

    const two = computeResponsiveTwoPanels(safe, true, true);
    const left = drawPanelFrame(
      ctx,
      two.left.x,
      two.left.y,
      two.left.w,
      two.left.h,
      sim.view === "potts" ? "Noisy vs ICM Refined Grid" : "SAM Multimask Posteriors",
      undefined,
      PALETTE.blue
    );
    const right = drawPanelFrame(
      ctx,
      two.right.x,
      two.right.y,
      two.right.w,
      two.right.h,
      sim.view === "potts" ? "ICM Energy & IoU Lift" : "Video Tracking IoU Trace",
      undefined,
      PALETTE.purple
    );

    const isCompactL = left.w < 260 || left.h < 180;
    const isUltraCompact = two.left.h < 135;
    const trackY = isUltraCompact ? two.left.y + two.left.h - 10 : two.left.y + two.left.h - 14;
    const trackX0 = two.left.x + 28;
    const trackX1 = Math.max(trackX0 + 24, two.left.x + two.left.w - 28);
    // Reserve dedicated botPad below grids/bars so handle & pill never overlap content
    const botPad = isUltraCompact ? 45 : 52;
    const contentBottom = Math.min(left.y + left.h - 2, two.left.y + two.left.h - botPad);

    ctx.save();

    // Left panel (strictly clipped inside left inner SafeRect)
    ctx.save();
    ctx.beginPath();
    ctx.rect(left.x, left.y, left.w, left.h);
    ctx.clip();
    ctx.textAlign = "left";
    ctx.textBaseline = "alphabetic";

    if (sim.view === "potts") {
      const H = 10;
      const W = 10;
      const gap = isCompactL ? 12 : 16;
      const startY = left.y + (isUltraCompact ? 13 : 16);
      const maxCellW = (left.w - 20 - gap) / (W * 2);
      const maxCellH = Math.max(4, (contentBottom - startY) / H);
      const cell = Math.max(4, Math.min(maxCellW, maxCellH));
      const startX = left.x + (left.w - (cell * W * 2 + gap)) * 0.5;

      ctx.fillStyle = PALETTE.sub;
      ctx.font = "9px sans-serif";
      ctx.fillText(`Unary (${(res.initialIou * 100).toFixed(0)}%)`, startX, startY - 3);
      ctx.fillStyle = PALETTE.ink;
      ctx.fillText(`ICM (${(res.refinedIou * 100).toFixed(0)}%)`, startX + W * cell + gap, startY - 3);

      for (let r = 0; r < H; r++) {
        for (let c = 0; c < W; c++) {
          ctx.fillStyle = res.noisyLabels[r][c] === 1 ? PALETTE.blue : PALETTE.soft;
          ctx.fillRect(startX + c * cell, startY + r * cell, Math.max(1, cell - 1), Math.max(1, cell - 1));
          ctx.fillStyle = res.refinedLabels[r][c] === 1 ? PALETTE.purple : PALETTE.soft;
          ctx.fillRect(startX + W * cell + gap + c * cell, startY + r * cell, Math.max(1, cell - 1), Math.max(1, cell - 1));
        }
      }
    } else {
      const lx = left.x + 8;
      const lw = Math.max(80, left.w - 16);
      const topY = left.y + (isUltraCompact ? 9 : 11);

      ctx.fillStyle = PALETTE.sub;
      ctx.font = isCompactL ? "9px sans-serif" : "9.5px sans-serif";
      ctx.fillText(`Entropy: ${res.samMasks[0].entropy.toFixed(2)} bits`, lx, topY);

      ctx.textAlign = "right";
      ctx.fillStyle = sim.samHasNegClick ? PALETTE.green : PALETTE.orange;
      ctx.font = isCompactL ? "bold 8.5px sans-serif" : "bold 9.5px sans-serif";
      ctx.fillText(sim.samHasNegClick ? "Neg Click ON" : "1-Click Ambiguous", lx + lw, topY);
      ctx.textAlign = "left";

      const barsTop = left.y + (isUltraCompact ? 15 : 22);
      const availBarsH = Math.max(36, contentBottom - barsTop);

      if (availBarsH < 68) {
        // Compact single-line horizontal bar rows for 375x667 and 844x390
        const rowH = availBarsH / res.samMasks.length;
        const labelW = Math.min(82, lw * 0.34);
        const pctW = 36;
        const barW = Math.max(30, lw - labelW - pctW - 8);
        res.samMasks.forEach((m, idx) => {
          const cy = barsTop + idx * rowH + rowH * 0.5;
          const shortName = m.name === "Full Background" ? "Full Bg" : m.name === "Whole Object" ? "Whole Obj" : m.name;
          ctx.fillStyle = PALETTE.ink;
          ctx.font = "8.5px sans-serif";
          ctx.textBaseline = "middle";
          ctx.fillText(shortName, lx, cy);
          const bx = lx + labelW + 4;
          const barH = Math.min(9, Math.max(6, rowH - 4));
          ctx.fillStyle = PALETTE.soft;
          ctx.fillRect(bx, cy - barH * 0.5, barW, barH);
          ctx.fillStyle = m.name === "Sub-part" ? PALETTE.green : m.name === "Whole Object" ? PALETTE.blue : PALETTE.orange;
          ctx.fillRect(bx, cy - barH * 0.5, barW * clamp(m.score, 0, 1), barH);
          ctx.fillStyle = PALETTE.ink;
          ctx.textAlign = "right";
          ctx.fillText(`${(m.score * 100).toFixed(0)}%`, lx + lw, cy);
          ctx.textAlign = "left";
          ctx.textBaseline = "alphabetic";
        });
      } else {
        const rowStep = Math.min(34, availBarsH / res.samMasks.length);
        let ly = barsTop + 8;
        for (const m of res.samMasks) {
          ctx.fillStyle = PALETTE.ink;
          ctx.font = isCompactL ? "9px sans-serif" : "10px sans-serif";
          ctx.fillText(`${m.name}: ${(m.score * 100).toFixed(1)}%`, lx, ly);
          ctx.fillStyle = PALETTE.soft;
          ctx.fillRect(lx, ly + 4, lw, 10);
          ctx.fillStyle = m.name === "Sub-part" ? PALETTE.green : m.name === "Whole Object" ? PALETTE.blue : PALETTE.orange;
          ctx.fillRect(lx, ly + 4, lw * clamp(m.score, 0, 1), 10);
          ly += rowStep;
        }
      }
    }

    // Subtle track line for bottom drag handle
    ctx.strokeStyle = PALETTE.line;
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(trackX0, trackY);
    ctx.lineTo(trackX1, trackY);
    ctx.stroke();
    ctx.restore();

    // Right panel (strictly clipped inside right inner SafeRect)
    ctx.save();
    ctx.beginPath();
    ctx.rect(right.x, right.y, right.w, right.h);
    ctx.clip();
    ctx.textAlign = "left";
    ctx.textBaseline = "alphabetic";

    const isCompactR = right.w < 260 || right.h < 180;
    const isShortR = right.h < 145;

    if (sim.view === "potts") {
      const topY = right.y + (isShortR ? 9 : 11);
      ctx.fillStyle = PALETTE.ink;
      ctx.font = isCompactR ? "9px sans-serif" : "10px sans-serif";
      ctx.fillText(`E: ${res.initialEnergy.toFixed(1)} -> ${res.finalEnergy.toFixed(1)}`, right.x + 8, topY);

      ctx.textAlign = "right";
      ctx.fillStyle = PALETTE.green;
      ctx.font = isCompactR ? "bold 9px sans-serif" : "bold 10px sans-serif";
      ctx.fillText(`Refined IoU: ${(res.refinedIou * 100).toFixed(1)}%`, right.x + right.w - 8, topY);
      ctx.textAlign = "left";

      const axisPadL = 28;
      const rx = right.x + axisPadL;
      const rw = Math.max(60, right.w - axisPadL - 10);
      const plotTop = right.y + (isShortR ? 15 : 20);
      const plotBot = right.y + right.h - 14;
      const traceH = Math.max(26, plotBot - plotTop);
      const maxE = Math.max(...res.energyTrace, 1);

      ctx.fillStyle = PALETTE.soft;
      ctx.fillRect(rx, plotTop, rw, traceH);

      // Crisp y-axis ticks (0 .. maxE)
      ctx.strokeStyle = PALETTE.line;
      ctx.lineWidth = 0.8;
      [0, 0.5, 1.0].forEach((frac) => {
        const py = plotBot - frac * (traceH - 6) - 3;
        ctx.beginPath();
        ctx.moveTo(rx, py);
        ctx.lineTo(rx + rw, py);
        ctx.stroke();

        ctx.fillStyle = PALETTE.sub;
        ctx.font = "8px sans-serif";
        ctx.textAlign = "right";
        ctx.fillText((frac * maxE).toFixed(frac === 0 ? 0 : 1), rx - 4, py + 3);
      });

      // Iteration x-ticks (0 .. 5)
      const nIters = Math.max(1, res.energyTrace.length - 1);
      res.energyTrace.forEach((_, i) => {
        const px = rx + (i / nIters) * rw;
        ctx.fillStyle = PALETTE.sub;
        ctx.font = "8px sans-serif";
        ctx.textAlign = i === 0 ? "left" : i === nIters ? "right" : "center";
        ctx.fillText(`${i}`, px, plotBot + 10);
      });
      ctx.textAlign = "left";

      // Energy descent polyline + vertex dots
      ctx.strokeStyle = PALETTE.purple;
      ctx.lineWidth = 2;
      ctx.beginPath();
      const pts: { x: number; y: number }[] = [];
      res.energyTrace.forEach((e, i) => {
        const px = rx + (i / nIters) * rw;
        const py = plotBot - (e / maxE) * (traceH - 6) - 3;
        pts.push({ x: px, y: py });
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      });
      ctx.stroke();

      ctx.fillStyle = PALETTE.purple;
      for (const pt of pts) {
        ctx.beginPath();
        ctx.arc(pt.x, pt.y, 2.5, 0, Math.PI * 2);
        ctx.fill();
      }

      if (sim.pottsLambda <= 0.01 && pts.length > 0) {
        const labelY = Math.max(plotTop + 10, pts[0].y - 6);
        ctx.fillStyle = PALETTE.sub;
        ctx.font = "8.5px sans-serif";
        ctx.textAlign = "center";
        ctx.fillText("Flat baseline (lambda = 0)", rx + rw * 0.5, labelY);
        ctx.textAlign = "left";
      }
    } else {
      const topY = right.y + (isShortR ? 9 : 11);
      ctx.fillStyle = PALETTE.orange;
      ctx.font = "9px sans-serif";
      ctx.fillText("No Mem (Drift)", right.x + 8, topY);
      ctx.fillStyle = PALETTE.blue;
      ctx.fillText(`Mem (${sim.memoryBankEnabled ? "ON" : "OFF"})`, right.x + 92, topY);
      if (right.w >= 260 && sim.occlusionFrames > 0) {
        ctx.textAlign = "right";
        ctx.fillStyle = PALETTE.red;
        ctx.fillText(`Occ: ${sim.occlusionFrames}f`, right.x + right.w - 8, topY);
        ctx.textAlign = "left";
      }

      const axisPadL = 28;
      const rx = right.x + axisPadL;
      const rw = Math.max(60, right.w - axisPadL - 10);
      const plotTop = right.y + (isShortR ? 15 : 20);
      const plotBot = right.y + right.h - 14;
      const tH = Math.max(26, plotBot - plotTop);

      ctx.fillStyle = PALETTE.soft;
      ctx.fillRect(rx, plotTop, rw, tH);

      // Y-axis IoU ticks (0%, 50%, 100%)
      ctx.strokeStyle = PALETTE.line;
      ctx.lineWidth = 0.8;
      [0, 0.5, 1.0].forEach((frac) => {
        const py = plotBot - frac * (tH - 6) - 3;
        ctx.beginPath();
        ctx.moveTo(rx, py);
        ctx.lineTo(rx + rw, py);
        ctx.stroke();

        ctx.fillStyle = PALETTE.sub;
        ctx.font = "8px sans-serif";
        ctx.textAlign = "right";
        ctx.fillText(`${Math.round(frac * 100)}%`, rx - 3, py + 3);
      });

      // X-axis frame ticks
      const xTicks = right.w >= 300 ? [0, 2, 4, 6, 8, 10, 11] : [0, 3, 6, 9, 11];
      xTicks.forEach((fIdx) => {
        const px = rx + (fIdx / 11) * rw;
        ctx.fillStyle = PALETTE.sub;
        ctx.font = "8px sans-serif";
        ctx.textAlign = fIdx === 0 ? "left" : fIdx === 11 ? "right" : "center";
        ctx.fillText(`f${fIdx}`, px, plotBot + 10);
      });
      ctx.textAlign = "left";

      // Shade occlusion gap
      if (sim.occlusionFrames > 0) {
        const occX0 = rx + (4 / 11) * rw;
        const occX1 = rx + (Math.min(11, 4 + sim.occlusionFrames - 1) / 11) * rw;
        ctx.fillStyle = "rgba(239, 68, 68, 0.14)";
        ctx.fillRect(occX0, plotTop, Math.max(6, occX1 - occX0), tH);
      }

      const drawTrace = (key: "noMemIou" | "memBankIou", color: string) => {
        ctx.strokeStyle = color;
        ctx.lineWidth = 2;
        ctx.beginPath();
        res.videoTrace.forEach((pt, i) => {
          const px = rx + (i / 11) * rw;
          const py = plotBot - clamp(pt[key], 0, 1) * (tH - 6) - 3;
          if (i === 0) ctx.moveTo(px, py);
          else ctx.lineTo(px, py);
        });
        ctx.stroke();
      };

      drawTrace("noMemIou", PALETTE.orange);
      drawTrace("memBankIou", PALETTE.blue);
    }
    ctx.restore();

    const handles = labV2PottsMaskSamTemporalMemory.getHandles
      ? labV2PottsMaskSamTemporalMemory.getHandles(safe, state)
      : [];
    for (const h of handles) {
      drawDragHandle(ctx, h, {
        hovered: isHandleFocused(state, h.id) || state.hoveredHandle === h.id,
        bounds: two.left
      });
    }

    ctx.restore();
  },

  Inspector: LabV2Inspector
};
