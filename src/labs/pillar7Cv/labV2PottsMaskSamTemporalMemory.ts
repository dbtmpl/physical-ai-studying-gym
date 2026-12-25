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
      body: "A warehouse robot needs crisp pixel masks to grasp parts without clipping nearby bins. Independent pixelwise classification assigns unary data cost $\\psi_u(y_i)$ per pixel, leaving 18% salt-and-pepper speckles (a classifier artifact) and 41% initial IoU on this $10 \\times 10$ grid. Pairwise Potts penalties $\\lambda \\cdot \\mathbb{I}[y_i \\ne y_j]$ from Markov Random Fields ([Lab M.5](#lab=graphical-models-dsep-belief-prop)) penalize disagreeing neighbors ($\\mathbb{I} = 1$ on mismatch). Left (or top) compares Unary vs ICM grids above the lambda handle; right (or bottom) plots the flat trace ($E = 0.1$) at $\\lambda = 0$.",
      callout: "Unary evidence scores each pixel alone; pairwise Potts terms reward coherent neighbors.",
      presetPatch: { view: "potts", pottsLambda: 0.0, bilateralSigma: 0.25 }
    },
    {
      id: "intro-2",
      kicker: "Edge Preservation",
      title: "Bilateral Weights Keep Boundaries Sharp",
      body: "Uniform neighbor smoothing erases isolated speckles but blurs sharp object edges. Contrast-sensitive bilateral weights $w_{ij} = \\exp(-(I_i - I_j)^2 / (2\\sigma^2))$ scale the Potts penalty using neighboring pixel intensity difference $\\Delta I = I_i - I_j$ and Bilateral Sigma $\\sigma$. Smoothing acts strongly across flat interiors where $\\Delta I$ is tiny, yet shuts off across sharp edges. Iterated Conditional Modes (ICM) runs 5 deterministic coordinate-descent sweeps, flipping each pixel whenever total energy drops. At $\\lambda = 1.6$, energy falls from 87.0 to 7.9 and Refined IoU jumps from 41% to 100%.",
      callout: "Bilateral weighting clears interior noise while turning smoothing off across high-contrast edges.",
      presetPatch: { view: "potts", pottsLambda: 1.6, bilateralSigma: 0.25 }
    },
    {
      id: "intro-3",
      kicker: "Prompt Ambiguity",
      title: "One Click Fits Three Nested Masks in SAM",
      body: "Building on vision encoders in [Lab V.1](#lab=detr-set-prediction-dinov2-open-vocab), Segment Anything (SAM) lets a robot or user prompt a mask with clicks. On the left (or top) panel, one positive inclusion click $p^+ = (0.48, 0.48)$ falls inside three valid nested scales at once: Sub-part (34.9%), Whole Object (36.7%), and Full Background (28.4%). Rather than averaging incompatible boundaries, SAM outputs all three with high posterior Shannon entropy of 1.58 bits (near $\\log_2 3$). The right (or bottom) panel previews 12 video frames (f0 to f11) with Memory Bank OFF.",
      callout: "A single click spans nested object scales, keeping posterior mask entropy near its maximum.",
      presetPatch: { view: "sam_mem", samHasNegClick: false, memoryBankEnabled: false }
    },
    {
      id: "intro-4",
      kicker: "Disambiguation",
      title: "Negative Clicks Collapse Mask Entropy",
      body: "Bayesian prompt disambiguation resolves nested scale uncertainty with one extra cue. Adding a single negative exclusion click $p^- = (0.62, 0.48)$ inside Whole Object and Full Background, but outside Sub-part, applies an exclusion penalty to both larger masks. On the left (or top) panel, posterior entropy collapses from 1.58 bits down to 0.13 bits as Sub-part locks at 98.5% probability (Whole Object 0.9%, Full Background 0.7%). On the right (or bottom), Memory Bank remains OFF, so tracking still drops to 15% at frame 6 and recovers only to 53% by frame 11.",
      callout: "One negative click penalizes conflicting outer scales and isolates the intended sub-part instantly.",
      presetPatch: { view: "sam_mem", samHasNegClick: true, memoryBankEnabled: false }
    },
    {
      id: "intro-5",
      kicker: "Temporal Tracking",
      title: "SAM 2 Streaming Memory Recovers After Occlusion",
      body: "Single-frame mask propagation chains frame $t - 1$ directly into frame $t$, which overwrites the object template with occluder noise whenever a barrier crosses the view. On the right (or bottom) plot, red shading marks 4 blocked frames (f4 to f7): the orange No Mem curve sinks to 10% at f7 and ends at 44% on f11. SAM 2 adds a streaming temporal memory bank, cross-attending current query $Q = f_t$ against clean pre-occlusion keyframes $K, V = \\mathcal{M}_{0:t-1}$ so the blue curve snaps back toward 89% IoU (90% over 3 frames). Tradeoff: storing keyframes costs bounded memory.",
      callout: "Cross-attending to clean stored keyframes bridges multi-frame occlusions without identity loss.",
      presetPatch: { view: "sam_mem", samHasNegClick: true, memoryBankEnabled: true, occlusionFrames: 4 }
    }
  ],

  steps: [
    {
      id: "step-1",
      title: "Denoise Unary Speckles with Potts ICM",
      body: "The left (or top) panel compares a noisy $10 \\times 10$ Unary grid against 5 Iterated Conditional Modes (ICM) coordinate-descent sweeps. IoU (intersection over union) divides overlapping foreground pixels by combined foreground pixels; sensor/classifier noise leaves 18% random speckles (41% Init IoU). With Potts Lambda at 0.0, pairwise cost vanishes and the right (or bottom) energy trace sits flat at 0.1. Raise Potts Lambda to 1.2 or higher to watch energy descend (65.3 to 7.7 at 1.2) and Refined IoU hit 100%. Tradeoff: ICM finds local minima fast, unlike global graph cuts.",
      tryPrompt: "Raise Potts Lambda to 1.2 or higher in Potts ICM view.",
      presetPatch: { view: "potts", pottsLambda: 0.0, bilateralSigma: 0.25 },
      visibleControls: ["view", "pottsLambda", "bilateralSigma"],
      focusHandles: ["sim-handle"],
      takeaway: "Bilateral Potts regularization removes isolated speckles while preserving sharp object edges.",
      whyExplanation: "ICM tests foreground versus background at each cell while holding neighbors fixed. An isolated noisy flip pays a heavy penalty against surrounding uniform pixels and reverses immediately, whereas sharp borders stay decoupled because $\\exp(-\\Delta I^2 / 2\\sigma^2)$ shrinks near zero across high contrast.",
      goal: {
        prompt: "Raise Potts Lambda to 1.2 or higher in Potts ICM view.",
        check: (sim: LabV2Sim) => sim.view === "potts" && sim.pottsLambda >= 1.2,
        progressText: (sim: LabV2Sim) => `Potts Lambda = ${sim.pottsLambda.toFixed(1)} (target >= 1.2)`
      },
      formalization: {
        label: "Bilateral Potts Energy",
        formula: "E(y) = \\sum_i \\psi_u(y_i) + \\lambda \\sum_{(i,j)} \\exp\\!\\left(-\\frac{(I_i - I_j)^2}{2\\sigma^2}\\right) \\mathbb{I}[y_i \\ne y_j]",
        citations: ["boykov2001graphcuts"]
      },
      microCheck: {
        question: "Why does bilateral CRF smoothing preserve object boundaries better than uniform smoothing?",
        options: [
          "It disables unary data costs on every pixel across the image",
          "It weakens the pairwise penalty whenever neighboring pixel intensities differ strongly",
          "It replaces discrete labels with continuous Gaussian blurs",
          "It ignores all horizontal and vertical image neighbors"
        ],
        correctIndex: 1,
        explanation: "The Gaussian intensity weight drops toward zero across high-contrast edges, so pixels on opposite sides of a boundary are free to take different labels."
      }
    },
    {
      id: "step-2",
      title: "Resolve SAM Hierarchy with a Negative Click",
      body: "Step 1 cleaned noisy speckles using fixed intensity edges. Now switch View Mode to SAM & Memory to examine prompt ambiguity. On the left (or top) panel, posterior bars span three nested masks matching positive inclusion click $p^+ = (0.48, 0.48)$: Sub-part (34.9%), Whole Object (36.7%), and Full Background (28.4%), leaving Shannon entropy at 1.58 bits. Toggle SAM Neg Click ON to place exclusion click $p^- = (0.62, 0.48)$ outside Sub-part but inside both larger masks, collapsing entropy to 0.13 bits and locking Sub-part at 98.5%.",
      tryPrompt: "Switch to SAM & Memory view and toggle SAM Neg Click ON.",
      presetPatch: { view: "sam_mem", samHasNegClick: false, memoryBankEnabled: false, occlusionFrames: 3 },
      bridgePages: [
        {
          id: "bridge-2",
          kicker: "Interactive Prompting",
          title: "Turning Clicks into Log-Likelihood Updates",
          body: "In Step 1, intensity edges separated foreground from background on a static grid. Real scenes stack nested parts: clicking a car door hits the door, the whole car, and the street at once. SAM handles ambiguity via Bayes' rule over candidate masks $m$ rather than blurring scales together. An inclusion click $p^+$ boosts masks containing it, while a negative exclusion click $p^-$ applies likelihood $\\ell(p^- \\notin m)$ that heavily penalizes every outer mask covering that unwanted point.",
          callout: "Positive clicks include candidates; negative clicks prune conflicting outer masks."
        }
      ],
      visibleControls: ["view", "samHasNegClick"],
      focusHandles: ["sim-handle"],
      takeaway: "Adding a negative prompt sharply reduces SAM posterior entropy by excluding nested outer masks.",
      whyExplanation: "Posterior updates multiply each mask prior by point-constraint likelihoods before normalizing. Because coordinates $(0.62, 0.48)$ lie inside Whole Object and Full Background yet outside Sub-part, the negative log-likelihood slashes scores for both larger hypotheses and concentrates mass cleanly.",
      goal: {
        prompt: "Switch to SAM & Memory view and turn SAM Neg Click ON.",
        check: (sim: LabV2Sim) => sim.view === "sam_mem" && sim.samHasNegClick === true,
        progressText: (sim: LabV2Sim) => `Neg Click = ${sim.samHasNegClick ? "ON" : "OFF"}`
      },
      formalization: {
        label: "Mask Posterior Under Prompts",
        formula: "P(m \\mid p^+, p^-) \\propto P(m) \\, \\ell(p^+ \\in m) \\, \\ell(p^- \\notin m)",
        citations: ["kirillov2023sam"]
      },
      microCheck: {
        question: "Why does a single positive click inside an object leave high mask posterior entropy in SAM?",
        options: [
          "A single point falls inside multiple valid nested scales such as sub-part, whole object, and background",
          "SAM cannot compute dot-product similarity on positive point prompts",
          "Positive clicks force all pairwise Potts weights to become negative",
          "The mask decoder deletes every candidate smaller than the full image"
        ],
        correctIndex: 0,
        explanation: "Because one foreground point lies inside nested hierarchies simultaneously, SAM spreads probability mass across all matching scales until a negative click or box disambiguates them."
      }
    },
    {
      id: "step-3",
      title: "Recover Object Identity with a Memory Bank",
      body: "With the single-frame mask pinned to Sub-part in Step 2, inspect the right (or bottom) 12-frame tracking trace (f0 to f11, IoU 0% to 100%). Red shading marks an occluder blocking the target starting at f4 for Occlusion Span = 3 frames (f4 to f6). Memoryless drift is a tracker artifact, not the real object disappearing. Right now Memory Bank is OFF, so orange and blue lines overlap, dropping to 15% at f6 and recovering only to 53% at f11. Turn Memory Bank ON with Occlusion Span >= 3 to watch the blue trace jump back to 90% IoU by f11.",
      tryPrompt: "Enable Memory Bank with Occlusion Span >= 3 in SAM & Memory view.",
      presetPatch: { view: "sam_mem", samHasNegClick: true, memoryBankEnabled: false, occlusionFrames: 3 },
      bridgePages: [
        {
          id: "bridge-3",
          kicker: "Video Tracking",
          title: "Why Single-Frame Propagation Drifts",
          body: "Step 2 resolved one static image with interactive clicks, yet robot grasping runs continuously over video where obstacles block the camera. Chaining predictions only from frame $t - 1$ to frame $t$ introduces compounding template drift: each blocked frame overwrites the tracker with occluder pixels. SAM 2 replaces fragile chaining with a bounded streaming memory bank $\\mathcal{M}_{0:t-1}$, conditioning each new query $Q = f_t$ on clean pre-occlusion keyframes via cross-attention so identity recovers swiftly.",
          callout: "Streaming memory keeps uncorrupted keyframe references ready when occlusion ends."
        }
      ],
      visibleControls: ["view", "memoryBankEnabled", "occlusionFrames"],
      focusHandles: ["sim-handle"],
      takeaway: "Cross-frame memory banks restore tracking IoU rapidly once a temporary occlusion clears.",
      whyExplanation: "Once the barrier leaves view, a memoryless tracker must re-match against its corrupted last prediction and crawls back gradually. Cross-attention queries uncorrupted historical keys and values saved before frame 4, re-identifying the true appearance and snapping segmentation accuracy back within a couple of frames.",
      goal: {
        prompt: "Enable Memory Bank with Occlusion Span >= 3 in SAM & Memory view.",
        check: (sim: LabV2Sim) => sim.view === "sam_mem" && sim.memoryBankEnabled === true && sim.occlusionFrames >= 3,
        progressText: (sim: LabV2Sim) => `Memory=${sim.memoryBankEnabled ? "ON" : "OFF"}, Span=${sim.occlusionFrames}`
      },
      formalization: {
        label: "Memory Attention Conditioning",
        formula: "f_t^{\\text{cond}} = \\text{CrossAttn}\\!\\left(Q = f_t, \\; K,V = \\mathcal{M}_{0:t-1}\\right)",
        citations: ["ravi2024sam2"]
      },
      microCheck: {
        question: "What causes frame-to-frame mask propagation without a memory bank to fail across multi-frame occlusions?",
        options: [
          "It stores too many uncorrupted historical keyframes in cross-attention",
          "It increases bilateral intensity sigma to infinity on occluded frames",
          "It turns off all unary pixel probabilities before frame zero",
          "Chaining from the immediately preceding noisy frame compounds template drift when the target disappears"
        ],
        correctIndex: 3,
        explanation: "Without stored keyframes from before the occluder arrived, each occluded step corrupts the single-frame template further, leaving the tracker drifted when the object returns."
      }
    }
  ],

  masteryQuiz: [
    {
      id: "q1",
      title: "Potts Smoothness Term",
      question: "What does the pairwise Potts term penalize in Markov Random Field image segmentation?",
      options: [
        "Total image pixel brightness across the foreground",
        "Adjacent pixels assigned to different semantic labels",
        "The number of positive clicks inside a prompt",
        "Memory bank size across long video clips"
      ],
      correctIndex: 1,
      hint: "Think about encouraging neighboring pixels inside an object to share one label.",
      explanation: "The Potts term adds a penalty whenever two neighboring pixels disagree on label assignment, suppressing isolated speckles while favoring coherent regions."
    },
    {
      id: "q2",
      title: "Bilateral Edge Weight",
      question: "Why does bilateral weighting multiply the Potts penalty by an exponential of intensity difference?",
      options: [
        "To blur object edges uniformly across high-contrast regions",
        "To double computation time per pixel during ICM",
        "To weaken smoothing across sharp intensity boundaries so crisp edges survive",
        "To remove all unary evidence terms from the objective"
      ],
      correctIndex: 2,
      hint: "Check what happens to $\\exp(-\\Delta I^2 / 2\\sigma^2)$ when intensity jumps sharply at an edge.",
      explanation: "When adjacent pixels differ strongly in intensity across an object border, the bilateral weight shrinks near zero, allowing labels to change cleanly without blurring."
    },
    {
      id: "q3",
      title: "SAM Negative Prompts",
      question: "When a positive click matches both a sub-part and a whole object, what does adding a negative click outside the sub-part accomplish?",
      options: [
        "It penalizes outer masks covering the negative point and lowers posterior entropy",
        "It forces the model to average all masks into uniform noise",
        "It deletes the positive prompt from the mask decoder",
        "It disables video keyframe memory across all frames"
      ],
      correctIndex: 0,
      hint: "Negative points act as exclusion constraints on candidate masks.",
      explanation: "A negative point inside the whole object and background penalizes those larger masks, concentrating posterior probability cleanly onto the intended sub-part."
    },
    {
      id: "q4",
      title: "SAM 2 Temporal Memory",
      question: "How does a streaming memory bank improve video segmentation across multi-frame occlusions?",
      options: [
        "It resets all segmentation masks to random noise each frame",
        "It removes the image encoder during occluded intervals",
        "It replaces camera optics with synthetic LiDAR rays",
        "It attends to clean historical keyframes to re-identify the target once occlusion ends"
      ],
      correctIndex: 3,
      hint: "Consider what happens when frame-to-frame propagation loses sight of an object.",
      explanation: "By retaining uncorrupted past frame features in memory, SAM 2 can re-associate and restore high IoU as soon as the occluded object reappears."
    },
    {
      id: "q5",
      title: "ICM Coordinate Descent",
      question: "How does Iterated Conditional Modes (ICM) optimize the discrete Potts energy on a pixel grid?",
      options: [
        "By computing global exact Hessians over continuous coordinates",
        "By updating one pixel at a time to the label that reduces local energy",
        "By randomly flipping half the grid without checking energy",
        "By ignoring all pairwise neighbor potentials"
      ],
      correctIndex: 1,
      hint: "ICM is a deterministic local coordinate-descent algorithm.",
      explanation: "ICM visits each pixel sequentially and picks the label with lower total energy given its current neighbors, guaranteeing monotonic energy descent."
    }
  ],

  diveDeeper: [
    {
      id: "dd-potts",
      title: "Graph Cuts & Energy Minimization in MRFs",
      category: "theory",
      markdown: "Boykov, Veksler, and Zabih (2001) formalized fast approximate minimization of Potts/CRF energies via graph cuts, pairing unary data fidelity with contrast-sensitive pairwise smoothness across pixel neighborhoods.",
      formula: "E(y) = \\sum_{p} D_p(y_p) + \\sum_{(p,q) \\in \\mathcal{N}} V_{pq}(y_p, y_q)",
      citations: ["boykov2001graphcuts"]
    },
    {
      id: "dd-sam",
      title: "Segment Anything (SAM) Ambiguity-Aware Decoding",
      category: "architecture",
      markdown: "Kirillov et al. (2023) train a promptable mask decoder predicting multiple nested mask hypotheses alongside IoU confidence scores so ambiguous single-point prompts do not average incompatible object scales.",
      citations: ["kirillov2023sam"]
    },
    {
      id: "dd-sam2",
      title: "SAM 2 Streaming Memory Bank for Video",
      category: "systems",
      markdown: "Ravi et al. (2024) extend promptable segmentation to video using a bounded streaming memory queue with cross-attention, preserving identity across extended occlusions at real-time frame rates.",
      citations: ["ravi2024sam2"]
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
