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
      id: "intro-0-overview",
      kicker: "Big Picture",
      title: "Overview: Potts, SAM & Memory",
      body: "Imagine a warehouse robot reaching into a cluttered bin to pick up a coffee mug whose segmentation mask breaks into scattered confetti holes. In this lab, you will explore how pairwise graphical models clean speckled masks without blurring crisp edges, how **SAM** handles ambiguous single clicks over nested parts, and how **SAM 2** streaming video memory survives multi-frame occlusions.",
      callout: "Explore bilateral Potts/CRF energy minimization, Segment Anything prompt ambiguity, and SAM 2 temporal memory banks across occlusions.",
      camera: { scale: 1.03 }
    },
    {
      id: "intro-1",
      kicker: "Graphical Models",
      title: "Why Pixelwise Masks Need Spatial Coherence",
      body: "Scoring each pixel label $y_i \\in \\{0, 1\\}$ on its own via a **unary data cost** $\\psi_u(y_i)$ leaves salt-and-pepper speckles whenever lighting flickers. Notice those speckles are a **pixel-classifier estimation artifact**, not real holes in the mug. To enforce smooth regions, pairwise graphical models ([Lab M.5](#lab=graphical-models-dsep-belief-prop)) add a neighbor disagreement fee $\\lambda \\ge 0$ whenever two touching pixels pick different labels: $E(y) = \\sum_i \\psi_u(y_i) + \\lambda \\sum_{(i,j)} \\mathbb{I}[y_i \\ne y_j]$. Quick gut check: when $\\lambda = 0$, neighbors ignore each other completely and every speckle survives. We call this total score the **Potts energy**.\n\nOn the left panel, two $10 \\times 10$ masks compare noisy blue **Unary** labels (`41%` IoU, where Intersection over Union divides overlapping foreground pixels by combined foreground pixels) against purple **ICM** refinement. With $\\lambda = 0$ right now, every speckle survives and the right energy curve stays flat at `0.1`. Next, we add contrast-aware weights so smoothing erases speckles without rounding off crisp mug borders.",
      callout: "Unary terms score pixels independently; the Potts penalty $\\lambda \\mathbb{I}[y_i \\ne y_j]$ penalizes isolated neighbor disagreements.",
      presetPatch: { view: "potts", pottsLambda: 0.0, bilateralSigma: 0.25 }
    },
    {
      id: "intro-2",
      kicker: "Edge Preservation",
      title: "Bilateral Weights Keep Boundaries Sharp",
      body: "Slide 1 added a uniform neighbor penalty to wipe out scattered speckles. Yet uniform smoothing has a classic flaw: it treats real object borders just like flat interiors, rounding off crisp corners and thin mug handles.\n\nTo protect real edges, we scale each neighbor link by a brightness similarity weight $w_{ij} = \\exp(-(I_i - I_j)^2 / (2\\sigma^2))$, where $I_i - I_j$ is the brightness jump between touching pixels and $\\sigma$ sets contrast sensitivity. Plugging that into the Potts objective gives $E(y) = \\sum_i \\psi_u(y_i) + \\lambda \\sum_{(i,j)} w_{ij} \\mathbb{I}[y_i \\ne y_j]$, known as **bilateral weighting**. Quick gut check: inside a uniform mug surface ($I_i \\approx I_j$), $w_{ij} \\approx 1$ erases isolated speckles; across a sharp high-contrast edge, $w_{ij} \\to 0$ turns smoothing off completely.\n\nTo lower $E(y)$ on the discrete grid, **Iterated Conditional Modes (ICM)** sweeps pixels one by one for five passes, flipping any label that strictly reduces total energy. At $\\lambda = 1.6$ and $\\sigma = 0.25$ on screen, the right purple energy curve drops from `87.0` to `7.9` and **Refined IoU** jumps from `41%` to `100%`. The tradeoff is speed versus optimality: ICM runs in linear passes but can stop at local minima, whereas $s$-$t$ graph cuts find global minima on binary submodular energies. Next, we move from static denoising to promptable segmentation.",
      callout: "Bilateral weights $w_{ij} = \\exp(-\\Delta I^2/(2\\sigma^2))$ denoise flat interiors while turning smoothing off across high-contrast borders.",
      presetPatch: { view: "potts", pottsLambda: 1.6, bilateralSigma: 0.25 }
    },
    {
      id: "intro-3",
      kicker: "Prompt Ambiguity",
      title: "One Click Fits Three Nested Masks in SAM",
      body: "Slides 1 and 2 cleaned noisy pixels for a fixed foreground class, yet robots often need to segment an arbitrary part on command. Building on Vision Transformer encoders from [Lab V.1](#lab=detr-set-prediction-dinov2-open-vocab), **Segment Anything (SAM)** turns a single pixel tap into object masks. Immediately it hits a geometric puzzle: tapping once on a shirt pocket lands inside three valid nested regions at once, namely **Sub-part** (pocket), **Whole Object** (shirt), and **Full Background** (torso).\n\nForcing a single-mask head to fit conflicting scales averages them into a blurry smudge. Instead, SAM emits three nested mask hypotheses with probabilities $P(m_k)$. We score its uncertainty with **Shannon entropy** $H(P) = -\\sum_{k=1}^3 P(m_k)\\log_2 P(m_k)$. Quick gut check: `0` bits means `100%` certainty on one mask, while a flat `1/3` tie across all three hits the ceiling $\\log_2 3 \\approx 1.585$ bits.\n\nOn the left panel for one positive click $p^+ = (0.48, 0.48)$, probability spreads across Sub-part (`34.9%`), Whole Object (`36.7%`), and Full Background (`28.4%`), holding entropy high at `1.58` bits. Meanwhile, the right panel previews 12-frame tracking (`f0` to `f11`) with memory OFF. Next, we see how a single exclusion click collapses that entropy.",
      callout: "A single positive click sits inside three valid nested scales at once, keeping mask entropy near $\\log_2 3 \\approx 1.58$ bits.",
      presetPatch: { view: "sam_mem", samHasNegClick: false, memoryBankEnabled: false }
    },
    {
      id: "intro-4",
      kicker: "Disambiguation",
      title: "Negative Clicks Collapse Mask Entropy",
      body: "Slide 3 left SAM split across three nested scales because one positive tap never tells the model where the outer border should stop. How do we rule out the larger enclosing regions? Place a single **negative click** $p^- = (0.62, 0.48)$ just outside the Sub-part boundary.\n\n**Bayesian prompt disambiguation** updates each candidate mask via $P(m \\mid p^+, p^-) \\propto P(m)\\,\\ell(p^+ \\in m)\\,\\ell(p^- \\notin m)$. Here $P(m)$ is the mask prior, $\\ell(p^+ \\in m)$ rewards masks covering the positive point, and $\\ell(p^- \\notin m)$ sharply penalizes any outer mask that swallows the excluded point $p^-$.\n\nOn the left panel, that single negative click crashes posterior Shannon entropy from `1.58` bits down to `0.13` bits. Green **Sub-part** locks in at `98.5%`, while Whole Object (`0.9%`) and Full Background (`0.7%`) vanish. Look at the right 12-frame video trace, though: with **Memory Bank** still OFF, a barrier starting at frame `f4` drags tracking IoU down to `15%` at `f6`, recovering only to `53%` by `f11`. Next, we see how streaming video memory survives multi-frame occlusions.",
      callout: "Bayesian updating with one negative click $p^-$ prunes enclosing outer masks and collapses posterior entropy onto the target part.",
      presetPatch: { view: "sam_mem", samHasNegClick: true, memoryBankEnabled: false }
    },
    {
      id: "intro-5",
      kicker: "Temporal Tracking",
      title: "SAM 2 Streaming Memory Recovers After Occlusion",
      body: "Slide 4 locked onto the exact sub-part in one static image, yet robots track moving targets across continuous video where arms or pillars pass in front of the lens. Try the naive tracking rule first: predict frame $t$ solely from frame $t - 1$. The moment a barrier blocks the view, that single-step chain overwrites the object template with barrier pixels, causing **template drift**, a **tracker memory artifact** rather than the real object disappearing.\n\n**SAM 2** breaks that fragile single-step chain with a bounded **streaming memory bank** $\\mathcal{M}_{0:t-1}$ holding clean earlier keyframes. Current frame features cross-attend directly to those saved snapshots via $f_t^{\\text{cond}} = \\text{CrossAttn}(Q = f_t,\\; K,V = \\mathcal{M}_{0:t-1})$. Once the barrier clears, the tracker matches the reappearing object straight against clean pre-occlusion memories.\n\nOn the right 12-frame IoU trace (`f0` to `f11`), red shading marks four blocked frames (`f4` to `f7`). The orange **No Mem** trace sinks to `10%` at `f7` and recovers only to `44%` by `f11`, while blue memory-bank cross-attention snaps back to `89%` IoU (`90%` across a 3-frame gap). The systems tradeoff is bounding the FIFO queue so GPU memory and cross-attention latency stay constant. Next, you will put all three mechanisms to the test directly.",
      callout: "Cross-attending frame $f_t$ against stored pre-occlusion keyframes $\\mathcal{M}_{0:t-1}$ restores tracking rapidly once a barrier clears.",
      presetPatch: { view: "sam_mem", samHasNegClick: true, memoryBankEnabled: true, occlusionFrames: 4 }
    }
  ],

  steps: [
    {
      id: "step-1",
      title: "Test Potts ICM Against Unary Speckles",
      body: "Slides 1 and 2 introduced the bilateral Potts energy $E(y) = \\sum_i \\psi_u(y_i) + \\lambda \\sum_{(i,j)} w_{ij} \\mathbb{I}[y_i \\ne y_j]$. On the left panel, the noisy blue **Unary** $10 \\times 10$ mask suffers `18%` random classifier speckles (an estimation artifact) that hold Initial IoU at `41%`. Right beside it sits the purple **ICM** output after five coordinate-descent sweeps; at $\\lambda = 0.0$ and $\\sigma = 0.25$, every speckle survives and the right energy curve stays flat at `0.1`.\n\nA student inspects this baseline and argues that because the contrast width $\\sigma = 0.25$ is already tuned to the object's sharp edge, tuning $\\sigma$ alone should clear the speckles during ICM sweeps without adding any pairwise Potts penalty. Test that claim on screen and find a regularization regime where ICM removes all isolated speckles and lifts Refined IoU to `100%` while preserving crisp edges.",
      tryPrompt: "Falsify the student's claim in the Potts ICM view by finding a regularization regime where coordinate descent clears all speckles and restores `100%` Refined IoU with sharp borders.",
      presetPatch: { view: "potts", pottsLambda: 0.0, bilateralSigma: 0.25 },
      visibleControls: ["view", "pottsLambda", "bilateralSigma"],
      focusHandles: ["sim-handle"],
      takeaway: "Nonzero bilateral Potts coupling $\\lambda$ clears isolated classifier speckles while contrast weights $w_{ij}$ protect sharp object boundaries.",
      whyExplanation: "You just refuted the $\\sigma$-only claim and watched ICM descend a bilateral Markov Random Field energy. When $\\lambda = 0$, the entire pairwise term $\\lambda w_{ij} \\mathbb{I}[y_i \\ne y_j]$ vanishes identically regardless of $\\sigma$, leaving every pixel independent and keeping speckles frozen. Once $\\lambda \\ge 1.2$, an isolated interior speckle disagrees with all four uniform-intensity neighbors ($w_{ij} \\approx 1$) and pays a steep mismatch penalty, so ICM flips it immediately and drives energy down monotonically to `100%` Refined IoU, while across the high-contrast border $w_{ij} = \\exp(-\\Delta I^2/(2\\sigma^2)) \\approx 0$ protects the edge. The tradeoff is choosing $\\sigma$: making $\\sigma$ much larger than the edge jump turns bilateral smoothing into uniform blurring.",
      goal: {
        prompt: "Falsify the $\\sigma$-only claim by recovering a speckle-free foreground mask (`100%` Refined IoU) with crisp edges in Potts ICM view.",
        hint: "In $E(y) = \\sum_i \\psi_u(y_i) + \\lambda \\sum_{(i,j)} w_{ij} \\mathbb{I}[y_i \\ne y_j]$, why does changing $\\sigma$ have zero effect on isolated speckles while $\\lambda = 0$?",
        check: (sim: LabV2Sim) => sim.view === "potts" && sim.pottsLambda >= 1.2,
        progressText: (sim: LabV2Sim) => `Potts Lambda = ${sim.pottsLambda.toFixed(1)}`
      },
      formalization: {
        label: "Bilateral Potts Energy",
        formula: "E(y) = \\sum_i \\psi_u(y_i) + \\lambda \\sum_{(i,j)} \\exp\\!\\left(-\\frac{(I_i - I_j)^2}{2\\sigma^2}\\right) \\mathbb{I}[y_i \\ne y_j]",
        citations: ["boykov2001graphcuts"]
      },
      microCheck: {
        question: "An object interior has brightness `0.85` and the background has brightness `0.20` (edge jump $\\Delta I = 0.65$). Suppose you raise bilateral contrast width from $\\sigma = 0.25$ to $\\sigma = 3.0$ while keeping $\\lambda$ large. What happens to the edge weight $w_{ij}$ and the refined mask?",
        options: [
          "The edge weight $w_{ij}$ drops closer to `0`, making boundaries even sharper while leaving interior speckles untouched.",
          "Because $\\Delta I^2/(2\\sigma^2) \\approx 0.023 \\approx 0$, $w_{ij}$ rises from `0.034` to `0.98` across the true border, turning bilateral smoothing into uniform smoothing that erodes crisp corners.",
          "ICM stops descending monotonically and oscillates because $w_{ij}$ becomes negative when $\\sigma > 1$.",
          "The unary term $\\psi_u(y_i)$ scales up by $\\sigma^2$ and cancels the pairwise Potts penalty."
        ],
        correctIndex: 1,
        hint: "How does $\\exp(-0.65^2 / (2 \\cdot 0.25^2))$ compare against $\\exp(-0.65^2 / (2 \\cdot 3.0^2))$ across the object boundary?",
        explanation: "At $\\sigma = 0.25$, $w_{ij} \\approx 0.034$ decouples foreground from background across the edge. At $\\sigma = 3.0$, $w_{ij} \\approx 0.98$ treats the sharp border almost like a flat interior, causing Potts smoothing to bleed across edges and round off corners."
      }
    },
    {
      id: "step-2",
      title: "Resolve Nested SAM Prompt Ambiguity",
      body: "Step 1 cleaned noisy pixels when foreground and background were already defined. Now in the **SAM & Memory** view, the left panel shows SAM's posterior over three nested regions for a single positive click $p^+ = (0.48, 0.48)$: green **Sub-part** (`34.9%`), blue **Whole Object** (`36.7%`), and orange **Full Background** (`28.4%`), holding Shannon entropy near its `1.585`-bit ceiling at `1.58` bits.\n\nAn annotator argues that placing a clean positive point squarely in the center of the Sub-part already provides enough geometric evidence for Sub-part to claim `> 90%` probability. Inspect the live near-uniform posterior, then find a prompt configuration that collapses posterior entropy below `0.20` bits so Sub-part locks in cleanly.",
      tryPrompt: "In the SAM & Memory view, collapse the nested three-mask posterior entropy below `0.20` bits so Sub-part dominates.",
      presetPatch: { view: "sam_mem", samHasNegClick: false, memoryBankEnabled: false, occlusionFrames: 3 },
      bridgePages: [
        {
          id: "bridge-2",
          kicker: "Interactive Prompting",
          title: "Turning Clicks into Log-Likelihood Updates",
          body: "Step 1 used local brightness contrast to clean a static binary mask. Real scenes stack nested parts inside enclosing objects: clicking once on a car door hits the door, the whole car, and the entire scene simultaneously, so forcing a single-mask predictor would average incompatible boundaries into a blur.\n\n**SAM** preserves all valid scales by scoring candidate masks $m$ via **Bayesian likelihood updates**, $P(m \\mid p^+, p^-) \\propto P(m)\\,\\ell(p^+ \\in m)\\,\\ell(p^- \\notin m)$. Positive inclusion points boost every mask containing $p^+$, whereas exclusion points penalize any outer mask covering $p^-$. Next, you will test whether one positive click suffices to isolate a sub-part and what constraint collapses the remaining entropy.",
          callout: "Positive clicks reward containing hypotheses; negative exclusion clicks prune enclosing outer scales."
        }
      ],
      visibleControls: ["view", "samHasNegClick"],
      focusHandles: ["sim-handle"],
      takeaway: "A single negative exclusion click placed between nested boundaries sharply collapses SAM mask entropy onto the inner sub-part.",
      whyExplanation: "You just demonstrated Bayesian prompt disambiguation on a nested part hierarchy. Because $p^+ = (0.48, 0.48)$ lies inside all three nested regions simultaneously, its inclusion likelihood $\\ell(p^+ \\in m)$ boosts all three equally and leaves entropy at `1.58` bits. Supplying a negative click at $p^- = (0.62, 0.48)$ inside Whole Object and Full Background but outside Sub-part applies a steep exclusion penalty to both enclosing masks, collapsing entropy to `0.13` bits and concentrating `98.5%` posterior mass on Sub-part. The practical cost is one extra user or planner cue to specify scale.",
      goal: {
        prompt: "Collapse SAM posterior entropy below `0.20` bits so Sub-part locks in as the dominant mask hypothesis.",
        hint: "Since $p^+ = (0.48, 0.48)$ falls inside all three nested masks, what kind of point constraint $\\ell(p^- \\notin m)$ penalizes Whole Object and Full Background while sparing Sub-part?",
        check: (sim: LabV2Sim) => sim.view === "sam_mem" && sim.samHasNegClick === true,
        progressText: (sim: LabV2Sim) => `Neg Click = ${sim.samHasNegClick ? "ON" : "OFF"}`
      },
      formalization: {
        label: "Mask Posterior Under Prompts",
        formula: "P(m \\mid p^+, p^-) \\propto P(m) \\, \\ell(p^+ \\in m) \\, \\ell(p^- \\notin m)",
        citations: ["kirillov2023sam"]
      },
      microCheck: {
        question: "A student proposes simplifying SAM by outputting only ONE mask per single click and training with standard pixelwise cross-entropy, arguing the network will learn whichever scale is most frequent. Why does this design degrade mask sharpness?",
        options: [
          "Pixelwise cross-entropy cannot backpropagate gradients through Vision Transformer patch embeddings.",
          "When identical single clicks are labeled as sub-parts on some images and whole objects on others, the Bayes-optimal single prediction averages both scales into blurry uncertain boundaries.",
          "A single-mask head always sets posterior entropy to `0.00` bits by outputting an empty all-zero mask.",
          "Single-mask decoders cannot accept negative exclusion clicks during interactive refinement."
        ],
        correctIndex: 1,
        hint: "What is the minimum-cross-entropy single prediction when a conditional target distribution $P(m \\mid p^+)$ is split across two valid boundaries?",
        explanation: "Under genuine part-whole ambiguity, the Bayes-optimal unimodal predictor outputs the marginal mean probability across conflicting scales, blurring edges. Predicting three nested masks and applying winner-takes-all loss keeps each hypothesis sharp."
      }
    },
    {
      id: "step-3",
      title: "Test Post-Occlusion Recovery Under Video Memory",
      body: "Step 2 pinned down the exact sub-part on a single frame. Now inspect the right 12-frame video tracking plot (`f0` to `f11`, IoU from `0%` to `100%`), where red shading marks a `3`-frame barrier passing in front of the target starting at frame `f4`. Notice that losing the target afterward is a **tracker memory artifact**, not the object disappearing.\n\nA robotics engineer looking at the current baseline (`15%` IoU at `f6`, recovering only to `53%` by `f11`) argues that once the barrier clears at frame `f7`, frame-to-frame propagation ($t - 1 \\to t$) alone should recover `~90%` IoU without keeping any older frames. Keep a multi-frame occlusion (`3+` blocked frames) active and test what architectural mechanism restores rapid post-occlusion recovery toward `90%` IoU.",
      tryPrompt: "Keeping a multi-frame occlusion (`3+` blocked frames) active in the SAM & Memory view, restore rapid post-occlusion tracking recovery toward `90%` IoU.",
      presetPatch: { view: "sam_mem", samHasNegClick: true, memoryBankEnabled: false, occlusionFrames: 3 },
      bridgePages: [
        {
          id: "bridge-3",
          kicker: "Video Tracking",
          title: "Why Single-Frame Propagation Drifts",
          body: "Step 2 isolated an object cleanly in one static image, yet robots must track moving objects across video where arms, people, or shelves block the lens. A Markov tracker chaining each mask strictly from frame $t - 1$ overwrites its sole object representation with barrier pixels the moment occlusion begins, compounding template drift tick after tick.\n\n**SAM 2** breaks that fragile single-step chain using a bounded **streaming memory bank** $\\mathcal{M}_{0:t-1}$, computing $f_t^{\\text{cond}} = \\text{CrossAttn}(Q = f_t,\\; K,V = \\mathcal{M}_{0:t-1})$ over clean historical keyframes. Next, you will test whether single-frame propagation can bounce back after a multi-frame occlusion or what restores clean re-identification.",
          callout: "Streaming keyframe memory preserves uncorrupted object appearances across multi-frame occlusions."
        }
      ],
      visibleControls: ["view", "memoryBankEnabled", "occlusionFrames"],
      focusHandles: ["sim-handle"],
      takeaway: "Cross-attending against stored pre-occlusion keyframes lets SAM 2 re-identify the target and snap IoU back once an occluder clears.",
      whyExplanation: "You just falsified the single-frame recovery claim and contrasted Markov propagation against streaming keyframe memory. Without a memory bank, three occluded frames (`f4` to `f6`) decay template similarity multiplicatively to `15%`, so frame `f7` compares the reappearing object against a corrupted barrier template and crawls back only to `53%` by `f11`. Enabling the memory bank lets $Q = f_t$ cross-attend directly to clean pre-occlusion keys stored before `f4`, re-identifying the object and restoring `90%` IoU within two frames. The systems tradeoff is bounding the FIFO memory queue so cross-attention stays constant-time on long streams.",
      goal: {
        prompt: "Keep at least `3` occluded frames active while restoring rapid post-occlusion tracking recovery toward `90%` IoU.",
        hint: "If frame `f7` attends only to corrupted frame `f6`, why does IoU stall near `53%`, and what stored reference lets the tracker re-identify the target without shortening the occlusion?",
        check: (sim: LabV2Sim) => sim.view === "sam_mem" && sim.memoryBankEnabled === true && sim.occlusionFrames >= 3,
        progressText: (sim: LabV2Sim) => `Memory = ${sim.memoryBankEnabled ? "ON" : "OFF"}, Span = ${sim.occlusionFrames}f`
      },
      formalization: {
        label: "Memory Attention Conditioning",
        formula: "f_t^{\\text{cond}} = \\text{CrossAttn}\\!\\left(Q = f_t, \\; K,V = \\mathcal{M}_{0:t-1}\\right)",
        citations: ["ravi2024sam2"]
      },
      microCheck: {
        question: "A team proposes replacing SAM 2's bounded FIFO memory queue (`N = 7` recent frames plus prompted keyframes) with an unbounded bank storing every past frame of a 10-minute `30`-FPS robot video. What systems bottleneck breaks real-time control?",
        options: [
          "Storing older frames mathematically violates submodularity and prevents cross-attention from normalizing weights.",
          "With `18,000` stored frames, cross-attention compute and KV memory grow linearly $O(T)$ with video duration $T$, blowing past real-time latency and GPU VRAM budgets.",
          "Unbounded memory forces SAM 2 to re-run the ViT image encoder on every historical frame at each tick.",
          "Older keyframes automatically overwrite the initial prompted keyframe after `12` frames."
        ],
        correctIndex: 1,
        hint: "How do the key-value tensor size $|\\mathcal{M}_{0:t-1}|$ and per-frame cross-attention cost scale as frame count $T$ reaches `18,000`?",
        explanation: "Cross-attending every spatial token of frame $t$ against $T$ stored memory frames scales as $O(T)$ in both VRAM and FLOPs per tick. Bounding the queue to a fixed FIFO window plus prompted keyframes locks per-frame latency to $O(1)$."
      }
    }
  ],

  masteryQuiz: [
    {
      id: "q1",
      title: "Energy Drop of Flipping an Isolated Speckle",
      question: "Inside a uniform background region ($w_{ij} = 1$ on all four 4-connected edges), a single pixel is mislabeled foreground (`1`) with unary penalty $\\psi_u(1) = 0.05$ vs $\\psi_u(0) = 0.35$. What is the minimum Potts weight $\\lambda$ needed for ICM to flip that speckle to background (`0`)?",
      options: [
        "$\\lambda > 0.30$, because one disagreeing edge must exceed the `0.30` unary difference.",
        "$\\lambda > 0.075$, because flipping removes four disagreeing edges ($4\\lambda > 0.35 - 0.05 = 0.30$).",
        "$\\lambda > 1.20$, because four disagreeing edges divide the unary gap by `4`.",
        "No positive $\\lambda$ can flip it because $\\psi_u(1) < \\psi_u(0)$."
      ],
      correctIndex: 1,
      hint: "For an isolated speckle surrounded by four `0` neighbors, when does the total energy change $\\Delta E = (\\psi_u(0) - \\psi_u(1)) - 4\\lambda$ become strictly negative?",
      explanation: "Keeping the speckle costs $0.05 + 4\\lambda$; flipping it to `0` agrees with all four neighbors and costs $0.35$. Flipping strictly lowers energy whenever $0.35 < 0.05 + 4\\lambda$, i.e., $\\lambda > 0.30 / 4 = 0.075$."
    },
    {
      id: "q2",
      title: "Bilateral Edge-Stopping Pathology",
      question: "A segmentation pipeline sets bilateral contrast width $\\sigma$ smaller than the camera's random sensor noise on flat surfaces ($\\sigma \\ll \\sigma_{\\text{noise}}$). What failure mode appears even when Potts $\\lambda$ is large?",
      options: [
        "Object boundaries blur completely because $w_{ij} \\approx 1$ everywhere.",
        "ICM immediately converges to the global minimum in a single pass.",
        "Tiny random brightness fluctuations inside flat interiors drive $w_{ij} = \\exp(-\\Delta I^2/(2\\sigma^2)) \\approx 0$, turning off smoothing everywhere and leaving speckles uncorrected.",
        "Negative bilateral weights appear and invert foreground and background labels."
      ],
      correctIndex: 2,
      hint: "What happens to $\\exp(-\\Delta I^2/(2\\sigma^2))$ on flat interiors when noise $\\Delta I$ is several times larger than $\\sigma$?",
      explanation: "Bilateral $\\sigma$ must sit between interior noise scale and true edge contrast. If $\\sigma$ is smaller than pixel noise, $\\Delta I / \\sigma \\gg 1$ everywhere, collapsing $w_{ij} \\to 0$ and disabling denoising even on flat interiors."
    },
    {
      id: "q3",
      title: "Information Gain of Negative Click Placement",
      question: "Three nested SAM masks (`Sub-part` $\\subset$ `Whole Object` $\\subset$ `Full Background`) share roughly equal posterior probability after one positive click inside `Sub-part`. Where should you place a single negative click $p^-$ to isolate `Whole Object` (excluding `Sub-part` is NOT wanted; you want `Whole Object` over `Full Background`)?",
      options: [
        "Outside `Whole Object` but inside `Full Background`, ruling out `Full Background` while keeping `Whole Object` and `Sub-part` valid (further disambiguated by a positive click in `Whole Object \\ Sub-part`).",
        "Inside `Sub-part`, because excluding the innermost region automatically selects `Whole Object`.",
        "Outside `Full Background`, because points outside all three masks maximize entropy drop.",
        "Directly on top of the existing positive click $p^+$ to double its weight."
      ],
      correctIndex: 0,
      hint: "Which candidate masks contain a pixel placed in the ring between `Whole Object` and `Full Background`?",
      explanation: "A negative click penalizes every mask containing it. Placing $p^-$ inside `Full Background \\ Whole Object` eliminates `Full Background` without penalizing `Whole Object`, whereas clicking inside `Sub-part` would penalize all three enclosing masks."
    },
    {
      id: "q4",
      title: "Why Occlusion Scoring Protects SAM 2 Memory",
      question: "Suppose SAM 2's streaming memory bank writes every single frame unconditionally into $\\mathcal{M}_{0:t-1}$, without an occlusion head suppressing writes during a `6`-frame barrier crossing. What failure can occur once the barrier leaves?",
      options: [
        "The ViT backbone loses positional encodings across all `6` frames.",
        "Cross-attention keys become non-differentiable when the target disappears.",
        "The FIFO queue remains empty because occluded frames have zero pixel intensity.",
        "Barrier frames flush out clean recent target appearances in the bounded FIFO queue, diluting keyframe matches and slowing or misdirecting re-identification."
      ],
      correctIndex: 3,
      hint: "If a bounded FIFO memory holds only `N` recent frames and `6` consecutive barrier frames overwrite it, what remains in the queue at frame `f10`?",
      explanation: "Unconditional writes fill the bounded FIFO memory with occluder features, pushing out clean pre-occlusion appearances. SAM 2's occlusion score token suppresses corrupting memory writes when the object is absent, preserving clean keys for rapid recovery."
    },
    {
      id: "q5",
      title: "Binary Graph Cuts vs Multi-Label ICM",
      question: "An engineer notes that ICM coordinate descent got stuck in a suboptimal local minimum on a binary (`K = 2`) bilateral Potts grid and asks whether any exact polynomial-time alternative exists, and whether it generalizes identically to `K = 10` semantic classes.",
      options: [
        "No exact polynomial solver exists even for `K = 2`; both binary and multi-label Potts energies are NP-hard.",
        "For binary `K = 2` with nonnegative weights $w_{ij} \\ge 0$, the energy is submodular and globally solvable in polynomial time via $s$-$t$ min-cut/max-flow; for `K >= 3`, exact minimization is NP-hard and uses approximations like $\\alpha$-expansion or ICM.",
        "Exact $s$-$t$ graph cuts solve any `K`-class Potts energy globally in $O(|\\mathcal{V}|)$ time regardless of $K$.",
        "ICM is guaranteed to find the global minimum for `K = 2` after five passes, so graph cuts are only needed for `K = 10`."
      ],
      correctIndex: 1,
      hint: "Why does Boykov-Veksler-Zabih's submodularity theorem give an exact polynomial solver for $K = 2$ while $K \\ge 3$ becomes NP-hard?",
      explanation: "Nonnegative binary Potts potentials satisfy submodularity ($\\psi_p(0,0) + \\psi_p(1,1) \\le \\psi_p(0,1) + \\psi_p(1,0)$), admitting exact polynomial global minimization via $s$-$t$ min-cut. For $K \\ge 3$, exact minimization is NP-hard (multiway cut), requiring $\\alpha$-expansion or local ICM."
    }
  ],

  diveDeeper: [
    {
      id: "dd-intro-1",
      slideIds: ["intro-0-overview", "intro-1"],
      title: "Pairwise Markov Random Fields, Gibbs Equivalence, and MAP Energy",
      category: "theory",
      markdown: "By the Hammersley-Clifford theorem, any strictly positive Markov Random Field over a 4-connected pixel graph $(\\mathcal{V}, \\mathcal{E})$ factors as a Gibbs distribution $P(y \\mid I) = Z(I)^{-1} \\exp(-E(y))$. Maximizing the posterior $P(y \\mid I)$ avoids computing the intractable partition function $Z(I)$ and reduces directly to minimizing $E(y) = \\sum_i \\psi_u(y_i) + \\sum_{(i,j)} \\psi_p(y_i, y_j)$. Setting $\\lambda = 0$ assumes conditional independence across pixels; an isolated speckle surrounded by four matching neighbors incurs $4\\lambda$ penalty once $\\lambda > 0$, flipping whenever $4\\lambda > \\psi_u(0) - \\psi_u(1)$.",
      formula: "P(y \\mid I) = \\frac{1}{Z(I)}\\exp\\!\\left(-\\sum_{i \\in \\mathcal{V}} \\psi_u(y_i) - \\sum_{(i,j) \\in \\mathcal{E}} \\psi_p(y_i, y_j)\\right)",
      citations: ["boykov2001graphcuts", "bishop2006prml"]
    },
    {
      id: "dd-intro-2",
      slideId: "intro-2",
      title: "Submodular Graph Cuts, NP-Hard Multi-Label Extensions, and ICM",
      category: "theory",
      markdown: "Boykov, Veksler, and Zabih (2001) proved that binary Potts energies with nonnegative contrast weights $w_{ij} \\ge 0$ satisfy the submodularity inequality $\\psi_p(0,0) + \\psi_p(1,1) \\le \\psi_p(0,1) + \\psi_p(1,0)$ and map exactly to an $s$-$t$ min-cut / max-flow problem solvable globally in polynomial time. For $K \\ge 3$ labels, exact MAP inference reduces to the NP-hard multiway cut problem, motivating move-making algorithms ($\\alpha$-expansion) or deterministic coordinate descent (ICM), which runs in $O(|\\mathcal{V}|)$ per sweep with monotonic descent but can stall on contiguous multi-pixel noise blocks.",
      formula: "w_{ij} = \\exp\\!\\left(-\\frac{\\|I_i - I_j\\|_2^2}{2\\sigma^2}\\right), \\qquad \\psi_p(0,0) + \\psi_p(1,1) \\le \\psi_p(0,1) + \\psi_p(1,0)",
      citations: ["boykov2001graphcuts"]
    },
    {
      id: "dd-intro-3",
      slideId: "intro-3",
      title: "SAM Winner-Takes-All Multi-Mask Decoding and IoU Calibration",
      category: "architecture",
      markdown: "Kirillov et al. (2023) amortize heavy ViT image encoding once per image so a lightweight two-way prompt-image decoder runs in milliseconds per click. To avoid blurry conditional-mean collapse when a single click matches multiple valid scales (sub-part, part, whole), SAM emits three mask logits and backpropagates focal + Dice loss strictly through the single hypothesis closest to ground truth (minimum-over-hypotheses / winner-takes-all). A dedicated IoU regression head ranks the three candidates so downstream callers can pick the most confident scale automatically.",
      formula: "\\mathcal{L}_{\\text{ambig}} = \\min_{k \\in \\{1,2,3\\}} \\left(\\mathcal{L}_{\\text{focal}}(\\hat{m}_k, m^*) + \\mathcal{L}_{\\text{dice}}(\\hat{m}_k, m^*)\\right)",
      citations: ["kirillov2023sam", "dosovitskiy2021vit"]
    },
    {
      id: "dd-intro-4",
      slideId: "intro-4",
      title: "Bayesian Likelihood Updates and Optimal Active Click Selection",
      category: "theory",
      markdown: "Modeling interactive clicks as noisy likelihoods over mask hypotheses gives $P(m \\mid p^+, p^-) \\propto P(m)\\,\\ell(p^+ \\in m)\\,\\ell(p^- \\notin m)$. The expected entropy drop from querying pixel $p$ equals conditional mutual information $I(m; y_p \\mid p^+) = H(m \\mid p^+) - \\mathbb{E}[H(m \\mid p^+, y_p)]$, which is maximized inside the symmetric difference $m_{\\text{outer}} \\setminus m_{\\text{inner}}$ where hypotheses disagree maximally. Active annotation tools exploit this information-gain map to guide human labelers directly to the highest-leverage corrective pixel.",
      formula: "\\Delta H = H(m \\mid p^+) - H(m \\mid p^+, p^-) = I(m;\\, p^- \\mid p^+)",
      citations: ["kirillov2023sam", "bishop2006prml"]
    },
    {
      id: "dd-intro-5",
      slideId: "intro-5",
      title: "SAM 2 Streaming Memory Architecture, Occlusion Gating, and Latency",
      category: "systems",
      markdown: "Ravi et al. (2024) extend promptable segmentation to video by placing a memory-attention stack between a hierarchical Hiera encoder and the mask decoder. A bounded FIFO bank holds the $N$ most recent frames alongside prompted keyframes and an explicit occlusion score token. Crucially, gating memory updates with the occlusion head stops barrier frames from flushing clean target appearances out of the FIFO window, keeping per-frame cross-attention constant-time $O(1)$ in video length while achieving rapid post-occlusion re-identification above `40` FPS.",
      formula: "\\mathcal{M}_t = \\text{FIFO}_N\\!\\left(\\{m_{t-1}, \\dots, m_{t-N}\\}\\right) \\cup \\mathcal{M}_{\\text{prompt}}",
      citations: ["ravi2024sam2", "vaswani2017attention"]
    },
    {
      id: "dd-step-1",
      slideId: "step-1",
      title: "Coupled Scale Selection of Lambda and Sigma in Bilateral CRFs",
      category: "systems",
      markdown: "In bilateral CRF refinement (including dense Gaussian CRFs atop early CNN backbones), $\\lambda$ and $\\sigma$ govern orthogonal regimes: $\\lambda$ scales global smoothness relative to unary evidence, whereas $\\sigma$ sets the contrast cutoff between interior noise and object boundaries. Computing the local flip criterion $\\Delta E_i = (\\psi_u(1) - \\psi_u(0)) + \\lambda \\sum_{j \\in \\mathcal{N}(i)} w_{ij}(1 - 2y_j)$ shows both failure edges: $\\sigma < \\sigma_{\\text{noise}}$ collapses $w_{ij} \\to 0$ everywhere (leaving speckles), while $\\sigma > \\Delta I_{\\text{edge}}$ pushes $w_{ij} \\to 1$ across borders (bleeding masks across corners).",
      formula: "\\Delta E_i = \\left(\\psi_u(1) - \\psi_u(0)\\right) + \\lambda \\sum_{j \\in \\mathcal{N}(i)} w_{ij}\\,(1 - 2 y_j)",
      citations: ["boykov2001graphcuts"]
    },
    {
      id: "dd-bridge-2",
      slideId: "bridge-2",
      title: "Prompt Encoders: Fourier Coordinates and Two-Way Cross-Attention",
      category: "architecture",
      markdown: "SAM converts sparse user cues into transformer tokens by adding random Fourier positional encodings of normalized $(x, y)$ coordinates to learned type embeddings distinguishing positive foreground clicks, negative background clicks, and bounding-box corners, while dense mask prompts pass through strided convolutions directly onto the image grid. Two-way cross-attention updates both prompt tokens and image embeddings jointly before inner-product mask decoding, allowing negative prompts to suppress conflicting outer scales globally across the image in a single forward pass.",
      formula: "e_{\\text{prompt}}(p, c) = \\text{PE}(x_p, y_p) + e_{\\text{type}}(c), \\qquad c \\in \\{\\text{pos}, \\text{neg}, \\text{box}_1, \\text{box}_2\\}",
      citations: ["kirillov2023sam"]
    },
    {
      id: "dd-step-2",
      slideId: "step-2",
      title: "Benchmarking Interactive Efficiency via NoC@85 and NoC@90",
      category: "systems",
      markdown: "Interactive segmentation pipelines are evaluated by Number of Clicks (NoC@85 and NoC@90), measuring the mean corrective clicks required to push mask IoU past `85%` or `90%`. Because a single positive click leaves entropy near $\\log_2 3 \\approx 1.585$ bits over nested hierarchies, SAM's multi-mask head proposes all three plausible scales immediately; one exclusion click placed inside the largest error region collapses $H(P)$ near zero, slashing NoC@90 compared to unimodal click-refinement networks that must trace borders pixel by pixel.",
      formula: "H(P) = -\\sum_{k=1}^{3} P(m_k \\mid p^+, p^-) \\log_2 P(m_k \\mid p^+, p^-)",
      citations: ["kirillov2023sam"]
    },
    {
      id: "dd-bridge-3",
      slideId: "bridge-3",
      title: "Compounding Error and Irreversible Drift in Markov Mask Propagation",
      category: "theory",
      markdown: "Conditioning frame $t$ solely on frame $t - 1$ reduces video tracking to a first-order Markov chain $P(M_t \\mid I_t, M_{t-1})$. Whenever an occluder blocks the target for $L$ consecutive frames, template overlap decays multiplicatively ($\\sim \\gamma^L$) as barrier pixels overwrite the object prototype. Once similarity falls below the re-acquisition basin, the tracker locks onto the occluder or background permanently; breaking the Markov bottleneck requires long-horizon memory keys unaffected by transient occlusions.",
      formula: "P(M_t \\mid I_{0:t}) \\approx P(M_t \\mid I_t, M_{t-1}) \\quad \\text{(drifts when } I_{t-1} \\text{ is occluded)}",
      citations: ["ravi2024sam2"]
    },
    {
      id: "dd-step-3",
      slideId: "step-3",
      title: "Cross-Attention Memory Scaling and Object Pointers in SAM 2",
      category: "systems",
      markdown: "Full cross-attention between $HW$ spatial query tokens of frame $t$ and $K$ stored memory frames costs $O(K \\cdot (HW)^2 d)$ unless spatial maps are downsampled. SAM 2 resolves this systems tradeoff by combining stride-16 spatial memory grids with compact 1D object pointer tokens extracted from each frame's decoder output, preserving both fine spatial correspondence and global semantic identity across occlusions while capping KV cache size for streaming deployment above `40` FPS.",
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
