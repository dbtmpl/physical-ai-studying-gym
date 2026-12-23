import React from "react";
import {
  PALETTE,
  clamp,
  computeResponsiveTwoPanels,
  drawDragHandle,
  drawPanelFrame,
  isHandleFocused
} from "../../components/canvasPrimitives";
import { computeDetrDinoOpenVocab } from "../../sim/spatialCvCore";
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

export interface LabV1Sim {
  view: "detr" | "dino_clip";
  nmsIouThresh: number;
  crowdGap: number;
  dinoCentering: boolean;
  dinoTeacherTemp: number;
  clipQueryIdx: 0 | 1 | 2;
  lastParamsKey: string;
}

const DEFAULT_PARAMS: LabParams = {
  view: "detr",
  nmsIouThresh: 0.45,
  crowdGap: 0.35,
  dinoCentering: true,
  dinoTeacherTemp: 0.04,
  clipQueryIdx: "0"
};

function toSimParams(params: LabParams): LabV1Sim {
  const viewRaw = String(params.view ?? "detr");
  const view: "detr" | "dino_clip" = viewRaw === "dino_clip" ? "dino_clip" : "detr";
  const nmsIouThresh = clamp(Number(params.nmsIouThresh ?? 0.45), 0.1, 0.9);
  const crowdGap = clamp(Number(params.crowdGap ?? 0.35), 0.05, 1.0);
  const dinoCentering = Boolean(params.dinoCentering ?? true);
  const dinoTeacherTemp = clamp(Number(params.dinoTeacherTemp ?? 0.04), 0.01, 0.2);
  const qRaw = clamp(Math.round(Number(params.clipQueryIdx ?? 0)), 0, 2);
  const clipQueryIdx = qRaw as 0 | 1 | 2;
  const lastParamsKey = `${view}|${nmsIouThresh.toFixed(2)}|${crowdGap.toFixed(2)}|${dinoCentering ? 1 : 0}|${dinoTeacherTemp.toFixed(2)}|${clipQueryIdx}`;
  return { view, nmsIouThresh, crowdGap, dinoCentering, dinoTeacherTemp, clipQueryIdx, lastParamsKey };
}

function syncSimWithParams(sim: LabV1Sim, params: LabParams): void {
  const next = toSimParams(params);
  if (sim.lastParamsKey !== next.lastParamsKey) {
    Object.assign(sim, next);
  }
}

const LabV1Inspector: React.FC<LabInspectorProps<LabV1Sim>> = ({ params, setParam }) => {
  const p = toSimParams(params);
  return React.createElement(
    "div",
    { style: { display: "flex", flexDirection: "column", gap: "10px", fontSize: "12px" } },
    React.createElement(
      "div",
      { style: { display: "flex", gap: "6px" } },
      [
        { key: "detr", label: "DETR & NMS" },
        { key: "dino_clip", label: "DINO & CLIP" }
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
    p.view === "detr"
      ? React.createElement(
          "div",
          { style: { display: "flex", flexDirection: "column", gap: "8px" } },
          React.createElement(
            "div",
            null,
            React.createElement("label", { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } }, `NMS IoU Thresh: ${p.nmsIouThresh.toFixed(2)}`),
            React.createElement("input", {
              type: "range",
              min: 0.1,
              max: 0.9,
              step: 0.05,
              value: p.nmsIouThresh,
              onChange: (e: React.ChangeEvent<HTMLInputElement>) => setParam("nmsIouThresh", parseFloat(e.target.value)),
              style: { width: "100%" }
            })
          ),
          React.createElement(
            "div",
            null,
            React.createElement("label", { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } }, `Crowd Gap: ${p.crowdGap.toFixed(2)}`),
            React.createElement("input", {
              type: "range",
              min: 0.05,
              max: 1.0,
              step: 0.05,
              value: p.crowdGap,
              onChange: (e: React.ChangeEvent<HTMLInputElement>) => setParam("crowdGap", parseFloat(e.target.value)),
              style: { width: "100%" }
            })
          )
        )
      : React.createElement(
          "div",
          { style: { display: "flex", flexDirection: "column", gap: "8px" } },
          React.createElement(
            "div",
            { style: { display: "flex", gap: "4px" } },
            [
              { val: "0", label: "Road" },
              { val: "1", label: "Vehicle" },
              { val: "2", label: "Sign" }
            ].map((q) =>
              React.createElement(
                "button",
                {
                  key: q.val,
                  onClick: () => setParam("clipQueryIdx", q.val),
                  style: {
                    flex: 1,
                    padding: "4px 6px",
                    borderRadius: "4px",
                    fontSize: "10px",
                    fontWeight: 600,
                    cursor: "pointer",
                    background: String(p.clipQueryIdx) === q.val ? PALETTE.purple : PALETTE.soft,
                    color: String(p.clipQueryIdx) === q.val ? "#ffffff" : PALETTE.ink,
                    border: `1px solid ${PALETTE.line}`
                  }
                },
                q.label
              )
            )
          ),
          React.createElement(
            "label",
            { style: { display: "flex", alignItems: "center", gap: "8px", cursor: "pointer", color: PALETTE.ink } },
            React.createElement("input", {
              type: "checkbox",
              checked: p.dinoCentering,
              onChange: (e: React.ChangeEvent<HTMLInputElement>) => setParam("dinoCentering", e.target.checked)
            }),
            "DINO Centering"
          ),
          React.createElement(
            "div",
            null,
            React.createElement("label", { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } }, `Teacher Temp: ${p.dinoTeacherTemp.toFixed(2)}`),
            React.createElement("input", {
              type: "range",
              min: 0.01,
              max: 0.2,
              step: 0.01,
              value: p.dinoTeacherTemp,
              onChange: (e: React.ChangeEvent<HTMLInputElement>) => setParam("dinoTeacherTemp", parseFloat(e.target.value)),
              style: { width: "100%" }
            })
          )
        )
  );
};

export const labV1DetrDinov2OpenVocab: LabDefinition<LabV1Sim> = {
  slug: "detr-set-prediction-dinov2-open-vocab",
  code: "V.1",
  pillarId: "pillar7_cv",
  title: "ViT, DETR Set Prediction, DINOv2 & Open-Vocabulary Detection",
  shortTitle: "DETR, DINOv2 & CLIP",
  subtitle: "Explore Vision Transformers, Hungarian object set matching, DINOv2 self-distillation centering, and open-vocabulary CLIP patch grounding.",
  tags: ["Spatial CV", "ML Architecture", "Foundational"],
  previewKind: "detr-bev",
  controlsSummary: "Switch between DETR bipartite matching and DINO/CLIP views, tune NMS IoU threshold, crowd gap, DINO centering, temperature, and text queries.",
  landmarkPapers: ["dosovitskiy2021vit", "carion2020detr", "oquab2024dinov2", "radford2021clip"],

  defaultParams: DEFAULT_PARAMS,

  initSim: (params: LabParams): LabV1Sim => toSimParams(params),
  resetSim: (sim: LabV1Sim, params: LabParams) => {
    Object.assign(sim, toSimParams(params));
  },

  presets: [
    {
      id: "crowded-nms-failure",
      label: "Crowded NMS Failure",
      description: "Dense overlapping objects where an aggressive NMS threshold suppresses valid neighboring detections.",
      params: { view: "detr", nmsIouThresh: 0.25, crowdGap: 0.18, dinoCentering: true, dinoTeacherTemp: 0.04, clipQueryIdx: "0" }
    },
    {
      id: "detr-clean-match",
      label: "DETR Clean Match",
      description: "Bipartite Hungarian set prediction pairing queries 1-to-1 with crowded ground-truth targets.",
      params: { view: "detr", nmsIouThresh: 0.55, crowdGap: 0.35, dinoCentering: true, dinoTeacherTemp: 0.04, clipQueryIdx: "0" }
    },
    {
      id: "dino-collapse",
      label: "DINO Collapse",
      description: "Disabling teacher centering collapses self-distillation entropy onto one dominant prototype.",
      params: { view: "dino_clip", nmsIouThresh: 0.45, crowdGap: 0.35, dinoCentering: false, dinoTeacherTemp: 0.04, clipQueryIdx: "1" }
    },
    {
      id: "clip-vehicle",
      label: "CLIP Vehicle Grounding",
      description: "Open-vocabulary cosine similarity heatmap localizing vehicle patches from a text prompt.",
      params: { view: "dino_clip", nmsIouThresh: 0.45, crowdGap: 0.35, dinoCentering: true, dinoTeacherTemp: 0.04, clipQueryIdx: "1" }
    }
  ],

  controls: [
    {
      kind: "segment",
      key: "view",
      label: "View Mode",
      options: [
        { label: "DETR & NMS", value: "detr" },
        { label: "DINO & CLIP", value: "dino_clip" }
      ]
    },
    {
      kind: "slider",
      key: "nmsIouThresh",
      label: "NMS IoU Thresh",
      min: 0.1,
      max: 0.9,
      step: 0.05,
      visibleWhen: (p: LabParams) => String(p.view ?? "detr") === "detr"
    },
    {
      kind: "slider",
      key: "crowdGap",
      label: "Crowd Gap",
      min: 0.05,
      max: 1.0,
      step: 0.05,
      visibleWhen: (p: LabParams) => String(p.view ?? "detr") === "detr"
    },
    {
      kind: "toggle",
      key: "dinoCentering",
      label: "DINO Centering",
      visibleWhen: (p: LabParams) => String(p.view ?? "detr") === "dino_clip"
    },
    {
      kind: "slider",
      key: "dinoTeacherTemp",
      label: "Teacher Temp",
      min: 0.01,
      max: 0.2,
      step: 0.01,
      visibleWhen: (p: LabParams) => String(p.view ?? "detr") === "dino_clip"
    },
    {
      kind: "segment",
      key: "clipQueryIdx",
      label: "Text Query",
      options: [
        { label: "Road", value: "0" },
        { label: "Vehicle", value: "1" },
        { label: "Sign", value: "2" }
      ],
      visibleWhen: (p: LabParams) => String(p.view ?? "detr") === "dino_clip"
    }
  ],

  introPages: [
    {
      id: "intro-1",
      kicker: "Vision Transformers",
      title: "Patch Embeddings and Global Self-Attention",
      body: "Vision Transformers split an image into non-overlapping patches, flatten each patch into a token vector, and apply self-attention from the first layer onward. This builds on the decoder mechanics in [Lab L.1](#lab=transformer-attention-rope-gqa-modern-decoder) while giving every patch a global receptive field.",
      callout: "ViT turns image regions into tokens so self-attention connects distant scene parts directly.",
      presetPatch: { view: "dino_clip", dinoCentering: true, clipQueryIdx: "0" }
    },
    {
      id: "intro-2",
      kicker: "Set Prediction",
      title: "Why Crowded Scenes Break Greedy NMS",
      body: "Anchor-based detectors emit many overlapping box guesses around every object and prune duplicates with greedy Non-Maximum Suppression (NMS). When two people or cars stand close together, a strict IoU threshold deletes the real neighbor, while a loose threshold leaves duplicate ghost boxes.",
      callout: "One local IoU threshold cannot safely separate duplicates from true overlapping neighbors.",
      presetPatch: { view: "detr", nmsIouThresh: 0.25, crowdGap: 0.2 }
    },
    {
      id: "intro-3",
      kicker: "Bipartite Matching",
      title: "DETR Pairs Queries 1-to-1 via Hungarian Cost",
      body: "DETR predicts a fixed set of object queries in parallel and solves exact 1-to-1 bipartite matching against ground-truth objects using classification, IoU, and box L1 cost. Just like the permutation structure in [Lab D.6](#lab=sinkhorn-birkhoff-ot-permutations), every target receives exactly one query with zero NMS.",
      callout: "Global 1-to-1 matching removes duplicate boxes during training instead of post-processing.",
      presetPatch: { view: "detr", nmsIouThresh: 0.55, crowdGap: 0.35 }
    },
    {
      id: "intro-4",
      kicker: "Self-Distillation",
      title: "DINOv2 Centering Prevents Collapse",
      body: "Self-supervised teachers generate prototype distributions from global image views without human labels. Without running mean centering, one prototype wins every update and teacher entropy collapses toward zero. Centering subtracts the running mean logit so probability mass stays diverse across prototypes.",
      callout: "Centering counters sharpening so self-distillation keeps informative visual prototypes alive.",
      presetPatch: { view: "dino_clip", dinoCentering: false, clipQueryIdx: "1" }
    },
    {
      id: "intro-5",
      kicker: "Open Vocabulary",
      title: "CLIP Cosine Grounding Over Patch Grids",
      body: "Building on the contrastive InfoNCE loss in [Lab M.8](#lab=contrastive-infonce-adversarial-pgd), CLIP aligns image patch embeddings with text prompt embeddings inside a shared unit sphere. Any unseen category phrase can query the spatial grid via cosine similarity without box-level retraining.",
      callout: "Shared vision-language embeddings turn text prompts into spatial heatmaps on demand.",
      presetPatch: { view: "dino_clip", dinoCentering: true, clipQueryIdx: "2" }
    }
  ],

  steps: [
    {
      id: "step-1",
      title: "Trigger Greedy NMS Failure in Crowded Scenes",
      body: "On the left panel, two ground-truth objects (dashed boxes) sit surrounded by six anchor proposals. Right now the NMS threshold keeps overlapping detections loosely separated. Lower the NMS IoU threshold to 0.25 or below to watch greedy suppression wipe out valid boxes alongside duplicates.",
      tryPrompt: "Lower NMS IoU Thresh to 0.25 or below in DETR & NMS view.",
      presetPatch: { view: "detr", nmsIouThresh: 0.55, crowdGap: 0.25 },
      visibleControls: ["view", "nmsIouThresh", "crowdGap"],
      focusHandles: ["sim-handle"],
      takeaway: "Overly aggressive NMS thresholds delete valid neighbors whenever true objects overlap closely.",
      whyExplanation: "Because greedy NMS compares box pairs solely by IoU overlap without knowing how many real objects exist, a low threshold suppresses the second true object whenever its overlap with the first winner exceeds the cutoff.",
      goal: {
        prompt: "Lower NMS IoU Thresh to 0.25 or below in DETR & NMS view.",
        check: (sim: LabV1Sim) => sim.view === "detr" && sim.nmsIouThresh <= 0.25,
        progressText: (sim: LabV1Sim) => `NMS IoU = ${sim.nmsIouThresh.toFixed(2)} (target <= 0.25)`
      },
      formalization: {
        label: "Greedy NMS Suppression Rule",
        formula: "\\text{Suppress } b_j \\text{ if } \\text{IoU}(b_i, b_j) \\ge \\theta_{\\text{iou}}",
        citations: ["carion2020detr"]
      },
      microCheck: {
        question: "Why does greedy NMS struggle in dense crowds?",
        options: [
          "It computes exact global bipartite permutations across all boxes",
          "It suppresses valid neighboring objects whenever overlap exceeds the IoU threshold",
          "It averages pixel embeddings across every text prompt",
          "It disables positional encodings inside the ViT backbone"
        ],
        correctIndex: 1,
        explanation: "Greedy NMS removes lower-scoring boxes that overlap a higher-scoring box beyond the cutoff, even when the two boxes belong to distinct real objects."
      }
    },
    {
      id: "step-2",
      title: "Compare Exact 1-to-1 Hungarian Assignment",
      body: "Look at the right-panel 4x4 bipartite matching cost matrix comparing four DETR object queries against two ground-truth objects and two background slots. Highlighted cells trace the exact minimum-cost permutation over all 24 matchings. Widen the crowd gap above 0.70 to see how clean separation changes box costs and lowers NMS overlap conflicts.",
      tryPrompt: "Raise Crowd Gap to 0.70 or higher in DETR & NMS view.",
      presetPatch: { view: "detr", nmsIouThresh: 0.45, crowdGap: 0.25 },
      bridgePages: [
        {
          id: "bridge-2",
          kicker: "Optimal Assignment",
          title: "From Post-Processing to End-to-End Set Loss",
          body: "Instead of ranking thousands of redundant anchors and filtering duplicates afterwards, DETR solves a global linear assignment problem during training so one query owns each object.",
          callout: "Hungarian matching assigns each ground-truth object to at most one unique query."
        }
      ],
      visibleControls: ["view", "nmsIouThresh", "crowdGap"],
      focusHandles: ["sim-handle"],
      takeaway: "DETR bipartite matching guarantees one unique query per object without hand-tuned NMS rules.",
      whyExplanation: "By optimizing the total sum of classification, IoU, and L1 costs across all query-target permutations simultaneously, DETR naturally teaches distinct queries to claim distinct objects.",
      goal: {
        prompt: "Raise Crowd Gap to 0.70 or higher in DETR & NMS view.",
        check: (sim: LabV1Sim) => sim.view === "detr" && sim.crowdGap >= 0.70,
        progressText: (sim: LabV1Sim) => `Crowd Gap = ${sim.crowdGap.toFixed(2)} (target >= 0.70)`
      },
      formalization: {
        label: "DETR Hungarian Matching Cost",
        formula: "\\hat{\\sigma} = \\arg\\min_{\\sigma \\in S_N} \\sum_{i=1}^{N} \\mathcal{L}_{\\text{match}}(y_i, \\hat{y}_{\\sigma(i)})",
        citations: ["carion2020detr"]
      }
    },
    {
      id: "step-3",
      title: "Observe DINOv2 Collapse and CLIP Grounding",
      body: "Switch to the DINO & CLIP view. On the left, a 4x4 patch heatmap shows cosine similarity against your chosen text prompt. On the right, DINOv2 self-distillation tracks teacher entropy and max prototype probability. Disable DINO Centering to trigger real prototype collapse where entropy plunges and one prototype swallows the distribution.",
      tryPrompt: "Switch to DINO & CLIP view and turn DINO Centering OFF.",
      presetPatch: { view: "dino_clip", dinoCentering: true, dinoTeacherTemp: 0.04, clipQueryIdx: "1" },
      bridgePages: [
        {
          id: "bridge-3",
          kicker: "Self-Supervised Stability",
          title: "Preventing Collapse Without Negative Pairs",
          body: "Self-distillation methods like DINOv2 train without explicit negative pairs. Subtracting a running mean bias from teacher logits keeps every prototype active instead of letting one dominate.",
          callout: "Centering prevents constant-output collapse while sharpening keeps predictions decisive."
        }
      ],
      visibleControls: ["view", "dinoCentering", "dinoTeacherTemp", "clipQueryIdx"],
      focusHandles: ["sim-handle"],
      takeaway: "Teacher bias centering preserves prototype entropy and prevents trivial representation collapse.",
      whyExplanation: "Without centering, positive feedback amplifies the slightly higher logit of one prototype on every EMA teacher step, driving softmax output toward a degenerate one-hot constant.",
      goal: {
        prompt: "Switch to DINO & CLIP view and disable DINO Centering.",
        check: (sim: LabV1Sim) => sim.view === "dino_clip" && sim.dinoCentering === false,
        progressText: (sim: LabV1Sim) => `Centering = ${sim.dinoCentering ? "ON" : "OFF"}`
      },
      formalization: {
        label: "EMA Center Update",
        formula: "c \\leftarrow m c + (1 - m) \\frac{1}{B} \\sum_{i=1}^{B} g_t(x_i)",
        citations: ["oquab2024dinov2"]
      }
    }
  ],

  masteryQuiz: [
    {
      id: "q1",
      title: "ViT Global Context",
      question: "What key architectural change allows a Vision Transformer (ViT) to capture global image relationships in its very first layer?",
      options: [
        "Replacing positional encodings with recurrent hidden states",
        "Flattening non-overlapping image patches into tokens and applying self-attention across all patches",
        "Restricting convolutions strictly to 1x1 depthwise kernels",
        "Removing every nonlinear activation layer from the network"
      ],
      correctIndex: 1,
      hint: "Think about how ViT feeds image regions into standard transformer self-attention.",
      explanation: "ViT partitions the image into patches, projects them into token embeddings, and runs global multi-head self-attention so every patch attends to every other patch from layer one."
    },
    {
      id: "q2",
      title: "DETR Set Prediction",
      question: "How does DETR eliminate hand-crafted anchor boxes and Non-Maximum Suppression during object detection?",
      options: [
        "By clustering raw RGB colors using k-means before decoding",
        "By running greedy IoU pruning inside every attention head",
        "By formulating detection as direct set prediction with global 1-to-1 Hungarian bipartite matching",
        "By replacing bounding boxes with 1D audio spectrograms"
      ],
      correctIndex: 2,
      hint: "Recall the global assignment problem between object queries and ground truth.",
      explanation: "DETR matches a fixed set of learned queries directly to ground-truth targets via minimum-cost 1-to-1 Hungarian matching, preventing duplicate predictions by construction."
    },
    {
      id: "q3",
      title: "DINOv2 Collapse Prevention",
      question: "What happens in DINOv2 self-distillation when teacher logit centering is turned off?",
      options: [
        "Probability mass collapses onto a single dominant prototype and teacher entropy drops sharply",
        "The Hungarian cost matrix becomes strictly diagonal with zero loss",
        "CLIP text embeddings automatically expand to double dimensionality",
        "Spatial patch tokenization converts into exact 3D voxel grids"
      ],
      correctIndex: 0,
      hint: "Think about positive feedback on EMA teacher logits without subtracting the batch mean.",
      explanation: "Without running mean centering, one prototype reinforces itself on every EMA update, collapsing the output distribution toward a degenerate constant with low entropy."
    },
    {
      id: "q4",
      title: "CLIP Open-Vocabulary Grounding",
      question: "How does CLIP enable zero-shot open-vocabulary localization over an image patch grid?",
      options: [
        "By running exhaustive supervised box regression on every dictionary word",
        "By disabling normalization so raw pixel luminance equals class score",
        "By applying Kalman filtering across static text embeddings",
        "By aligning image patch embeddings and text prompt embeddings in a shared cosine similarity space"
      ],
      correctIndex: 3,
      hint: "Recall the shared unit-sphere geometry from contrastive vision-language pretraining.",
      explanation: "CLIP projects visual features and arbitrary text descriptions into one aligned embedding space, so dot-product cosine similarity highlights matching spatial patches zero-shot."
    },
    {
      id: "q5",
      title: "Greedy NMS Trade-Off",
      question: "What failure mode appears when an anchor detector sets its greedy NMS IoU threshold too low in a crowded scene?",
      options: [
        "Every proposal gets duplicated ten times around background sky",
        "Valid neighboring objects get suppressed as false duplicates, hurting recall",
        "The transformer switches from self-attention to linear interpolation",
        "Teacher centering temperature resets to infinity"
      ],
      correctIndex: 1,
      hint: "A tight overlap cutoff drops any second box that overlaps the winning box slightly.",
      explanation: "When real objects overlap beyond a low IoU threshold, greedy NMS mistakes the second object for a duplicate of the first and deletes it, causing missed detections."
    }
  ],

  diveDeeper: [
    {
      id: "dd-vit",
      title: "Vision Transformers (ViT) Patch Tokenization",
      category: "architecture",
      markdown: "Dosovitskiy et al. (2021) demonstrated that flattening $P \\times P$ image patches into linear token embeddings lets a pure transformer encoder match or surpass convolutional backbones at scale with global attention from the very first layer.",
      formula: "N = \\frac{H W}{P^2}, \\quad z_0 = [x_{\\text{cls}}; x_p^1 E; \\dots; x_p^N E] + E_{\\text{pos}}",
      citations: ["dosovitskiy2021vit"]
    },
    {
      id: "dd-detr",
      title: "DETR Direct Set Prediction via Hungarian Loss",
      category: "theory",
      markdown: "Carion et al. (2020) replaced dense anchor engineering and heuristic NMS with a fixed set of learned object queries trained using exact 1-to-1 minimum-cost bipartite matching combining class log-probability, GIoU, and L1 box error.",
      formula: "\\hat{\\sigma} = \\arg\\min_{\\sigma} \\sum_{i=1}^{N} \\mathcal{L}_{\\text{match}}(y_i, \\hat{y}_{\\sigma(i)})",
      citations: ["carion2020detr"]
    },
    {
      id: "dd-dino-clip",
      title: "DINOv2 Self-Distillation & CLIP Grounding",
      category: "systems",
      markdown: "Oquab et al. (2024) scale self-distillation with centering and sharpening to produce dense, label-free visual descriptors, while Radford et al. (2021) align visual encoders with natural language prompts via contrastive cosine similarity.",
      citations: ["oquab2024dinov2", "radford2021clip"]
    }
  ],

  getHandles: (safe: SafeRect, state: LabRenderState<LabV1Sim>): DragHandle[] => {
    syncSimWithParams(state.sim, state.params);
    const { left } = computeResponsiveTwoPanels(safe, true, true);
    return [
      {
        id: "sim-handle",
        x: left.x + left.w * 0.5,
        y: left.y + left.h - 14,
        radius: 9,
        label: state.sim.view === "detr" ? "drag nms" : "drag temp"
      }
    ];
  },

  onDrag: (handleId: string, pointer: PointerCtx, sim: LabV1Sim) => {
    if (handleId === "sim-handle") {
      if (sim.view === "detr") {
        sim.nmsIouThresh = clamp(sim.nmsIouThresh + pointer.dx * 0.004, 0.1, 0.9);
      } else {
        sim.dinoTeacherTemp = clamp(sim.dinoTeacherTemp + pointer.dx * 0.001, 0.01, 0.2);
      }
    }
  },

  getHud: (sim: LabV1Sim, params: LabParams): HudMetric[] => {
    syncSimWithParams(sim, params);
    const res = computeDetrDinoOpenVocab({
      nmsIouThresh: sim.nmsIouThresh,
      crowdGap: sim.crowdGap,
      dinoCentering: sim.dinoCentering,
      dinoTeacherTemp: sim.dinoTeacherTemp,
      clipQueryIdx: sim.clipQueryIdx
    });

    if (sim.view === "detr") {
      return [
        { label: "Kept Props", value: `${res.keptIndices.length}/6`, tone: "blue" },
        { label: "NMS Missed", value: `${res.nmsMissed}`, tone: res.nmsMissed > 0 ? "red" : "green" },
        { label: "NMS Dups", value: `${res.nmsDuplicates}`, tone: res.nmsDuplicates > 0 ? "orange" : "green" },
        { label: "Hung. Cost", value: res.hungarianCost.toFixed(2), tone: "purple" }
      ];
    }
    return [
      { label: "Centering", value: sim.dinoCentering ? "ON" : "OFF", tone: sim.dinoCentering ? "green" : "red" },
      { label: "Teacher Ent", value: res.dinoTeacherEntropy.toFixed(2), tone: "blue" },
      { label: "Max Prob", value: `${(res.dinoMaxProb * 100).toFixed(0)}%`, tone: sim.dinoCentering ? "green" : "orange" },
      { label: "CLIP Max", value: res.clipMaxSim.toFixed(2), tone: "purple" }
    ];
  },

  draw: (ctx: CanvasRenderingContext2D, safe: SafeRect, state: LabRenderState<LabV1Sim>) => {
    syncSimWithParams(state.sim, state.params);
    const sim = state.sim;
    const res = computeDetrDinoOpenVocab({
      nmsIouThresh: sim.nmsIouThresh,
      crowdGap: sim.crowdGap,
      dinoCentering: sim.dinoCentering,
      dinoTeacherTemp: sim.dinoTeacherTemp,
      clipQueryIdx: sim.clipQueryIdx
    });

    const { left, right } = computeResponsiveTwoPanels(safe, true, true);
    const isCompact = left.w < 260 || left.h < 220;

    drawPanelFrame(
      ctx,
      left.x,
      left.y,
      left.w,
      left.h,
      sim.view === "detr" ? "Crowded Boxes: NMS vs GT" : "CLIP 4x4 Patch Similarity",
      undefined,
      PALETTE.blue
    );
    drawPanelFrame(
      ctx,
      right.x,
      right.y,
      right.w,
      right.h,
      sim.view === "detr" ? "Hungarian 4x4 Cost Matrix" : "DINOv2 Prototype Entropy",
      undefined,
      PALETTE.purple
    );

    ctx.save();
    ctx.textAlign = "left";
    ctx.textBaseline = "alphabetic";

    if (sim.view === "detr") {
      const boxX = left.x + 14;
      const boxY = left.y + (isCompact ? 22 : 28);
      const boxW = Math.max(80, left.w - 28);
      const boxH = Math.max(56, left.h - (isCompact ? 76 : 86));

      ctx.fillStyle = PALETTE.soft;
      ctx.fillRect(boxX, boxY, boxW, boxH);
      ctx.strokeStyle = PALETTE.line;
      ctx.lineWidth = 1;
      ctx.strokeRect(boxX, boxY, boxW, boxH);

      res.gtBoxes.forEach((gt, idx) => {
        const gx = boxX + gt[0] * boxW;
        const gy = boxY + gt[1] * boxH;
        const gw = (gt[2] - gt[0]) * boxW;
        const gh = (gt[3] - gt[1]) * boxH;
        ctx.strokeStyle = idx === 0 ? PALETTE.blue : PALETTE.purple;
        ctx.lineWidth = 2;
        ctx.setLineDash([4, 3]);
        ctx.strokeRect(gx, gy, gw, gh);
        ctx.setLineDash([]);
        ctx.fillStyle = idx === 0 ? PALETTE.blue : PALETTE.purple;
        ctx.font = "9px sans-serif";
        ctx.fillText(`GT${idx + 1}`, gx + 3, gy + 11);
      });

      res.nmsProposals.forEach((p) => {
        const px = boxX + p.box[0] * boxW;
        const py = boxY + p.box[1] * boxH;
        const pw = (p.box[2] - p.box[0]) * boxW;
        const ph = (p.box[3] - p.box[1]) * boxH;
        ctx.strokeStyle = p.kept ? PALETTE.green : PALETTE.red;
        ctx.lineWidth = p.kept ? 2 : 1;
        ctx.strokeRect(px, py, pw, ph);
      });

      ctx.fillStyle = PALETTE.ink;
      ctx.font = isCompact ? "9px sans-serif" : "10px sans-serif";
      ctx.fillText(
        `Kept ${res.keptIndices.length}/6 | Miss ${res.nmsMissed} | Dup ${res.nmsDuplicates}`,
        boxX,
        left.y + left.h - 36
      );

      // Right: 4x4 Hungarian cost matrix
      const mPad = 14;
      const mX = right.x + mPad + 16;
      const mY = right.y + (isCompact ? 26 : 36);
      const mW = Math.max(80, right.w - mPad * 2 - 16);
      const mH = Math.max(52, right.h - (isCompact ? 62 : 76));
      const cW = mW / 4;
      const cH = mH / 4;
      const colLabels = ["G0", "G1", "bg", "bg"];

      ctx.font = "8.5px sans-serif";
      ctx.fillStyle = PALETTE.sub;
      for (let t = 0; t < 4; t++) {
        ctx.textAlign = "center";
        ctx.fillText(colLabels[t], mX + t * cW + cW * 0.5, mY - 4);
      }

      res.costMatrix.forEach((row, q) => {
        ctx.textAlign = "right";
        ctx.fillStyle = PALETTE.sub;
        ctx.fillText(`Q${q}`, mX - 4, mY + q * cH + cH * 0.5 + 3);
        row.forEach((cost, t) => {
          const cx = mX + t * cW;
          const cy = mY + q * cH;
          const matched = res.hungarianPairs.some((pair) => pair[0] === q && pair[1] === t);
          ctx.fillStyle = matched ? PALETTE.blue : PALETTE.soft;
          ctx.fillRect(cx + 1, cy + 1, cW - 2, cH - 2);
          ctx.strokeStyle = matched ? PALETTE.ink : PALETTE.line;
          ctx.lineWidth = matched ? 1.5 : 0.8;
          ctx.strokeRect(cx + 1, cy + 1, cW - 2, cH - 2);
          ctx.fillStyle = matched ? "#ffffff" : PALETTE.ink;
          ctx.font = isCompact ? "8.5px sans-serif" : "10px sans-serif";
          ctx.textAlign = "center";
          ctx.textBaseline = "middle";
          ctx.fillText(cost.toFixed(2), cx + cW * 0.5, cy + cH * 0.5);
          ctx.textBaseline = "alphabetic";
        });
      });

      ctx.textAlign = "left";
      ctx.fillStyle = PALETTE.ink;
      ctx.font = isCompact ? "9px sans-serif" : "10px sans-serif";
      ctx.fillText(`Optimal 1-to-1 Cost: ${res.hungarianCost.toFixed(2)}`, right.x + mPad, right.y + right.h - 14);
    } else {
      // Left: 4x4 CLIP similarity heatmap
      const gX = left.x + 16;
      const gY = left.y + (isCompact ? 22 : 30);
      const gW = Math.max(76, left.w - 32);
      const gH = Math.max(52, left.h - (isCompact ? 76 : 86));
      const cW = gW / 4;
      const cH = gH / 4;

      res.clipHeatmap.forEach((row, r) => {
        row.forEach((val, c) => {
          const cx = gX + c * cW;
          const cy = gY + r * cH;
          const intensity = clamp(val, 0, 1);
          ctx.fillStyle = `rgba(124, 58, 237, ${0.12 + intensity * 0.78})`;
          ctx.fillRect(cx + 1, cy + 1, cW - 2, cH - 2);
          ctx.strokeStyle = PALETTE.line;
          ctx.lineWidth = 0.8;
          ctx.strokeRect(cx + 1, cy + 1, cW - 2, cH - 2);
          ctx.fillStyle = intensity > 0.52 ? "#ffffff" : PALETTE.ink;
          ctx.font = isCompact ? "8.5px sans-serif" : "10px sans-serif";
          ctx.textAlign = "center";
          ctx.textBaseline = "middle";
          ctx.fillText(val.toFixed(2), cx + cW * 0.5, cy + cH * 0.5);
          ctx.textBaseline = "alphabetic";
        });
      });

      ctx.textAlign = "left";
      ctx.fillStyle = PALETTE.ink;
      ctx.font = isCompact ? "9px sans-serif" : "10px sans-serif";
      const qLabel = res.clipQueryLabels[sim.clipQueryIdx];
      ctx.fillText(`"${qLabel}" | Max ${res.clipMaxSim.toFixed(2)}`, gX, left.y + left.h - 36);

      // Right: DINOv2 entropy & max prob bars
      const rx = right.x + 16;
      const rw = Math.max(80, right.w - 32);
      let ry = right.y + (isCompact ? 26 : 36);

      ctx.fillStyle = res.dinoCenteringActive ? PALETTE.green : PALETTE.red;
      ctx.font = isCompact ? "bold 10px sans-serif" : "bold 11px sans-serif";
      ctx.fillText(res.dinoCenteringActive ? "Centering ON (Diverse)" : "Centering OFF (Collapse)", rx, ry);
      ry += isCompact ? 18 : 24;

      const maxEnt = Math.log2(8);
      ctx.fillStyle = PALETTE.ink;
      ctx.font = isCompact ? "9px sans-serif" : "10px sans-serif";
      ctx.fillText(`Entropy: ${res.dinoTeacherEntropy.toFixed(2)} / ${maxEnt.toFixed(1)} bits`, rx, ry);
      ry += 12;
      ctx.fillStyle = PALETTE.soft;
      ctx.fillRect(rx, ry, rw, 12);
      ctx.fillStyle = PALETTE.blue;
      ctx.fillRect(rx, ry, rw * clamp(res.dinoTeacherEntropy / maxEnt, 0, 1), 12);
      ry += 26;

      ctx.fillStyle = PALETTE.ink;
      ctx.fillText(`Max Prototype Prob: ${(res.dinoMaxProb * 100).toFixed(1)}%`, rx, ry);
      ry += 12;
      ctx.fillStyle = PALETTE.soft;
      ctx.fillRect(rx, ry, rw, 12);
      ctx.fillStyle = res.dinoCenteringActive ? PALETTE.green : PALETTE.orange;
      ctx.fillRect(rx, ry, rw * clamp(res.dinoMaxProb, 0, 1), 12);
      ry += 24;

      if (ry + 14 < right.y + right.h - 6) {
        ctx.fillStyle = PALETTE.sub;
        ctx.font = "9px sans-serif";
        ctx.fillText(`Teacher temp: ${sim.dinoTeacherTemp.toFixed(2)}`, rx, ry);
      }
    }

    const handles = labV1DetrDinov2OpenVocab.getHandles
      ? labV1DetrDinov2OpenVocab.getHandles(safe, state)
      : [];
    for (const h of handles) {
      drawDragHandle(ctx, h, { hovered: isHandleFocused(state, h.id) || state.hoveredHandle === h.id });
    }

    ctx.restore();
  },

  Inspector: LabV1Inspector
};
