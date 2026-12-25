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

function buildParamsKey(
  s: Pick<
    LabV1Sim,
    "view" | "nmsIouThresh" | "crowdGap" | "dinoCentering" | "dinoTeacherTemp" | "clipQueryIdx"
  >
): string {
  return `${s.view}|${s.nmsIouThresh.toFixed(2)}|${s.crowdGap.toFixed(2)}|${s.dinoCentering ? 1 : 0}|${s.dinoTeacherTemp.toFixed(2)}|${s.clipQueryIdx}`;
}

function toSimParams(params: LabParams): LabV1Sim {
  const viewRaw = String(params.view ?? "detr");
  const view: "detr" | "dino_clip" = viewRaw === "dino_clip" ? "dino_clip" : "detr";
  const nmsIouThresh = clamp(Number(params.nmsIouThresh ?? 0.45), 0.1, 0.9);
  const crowdGap = clamp(Number(params.crowdGap ?? 0.35), 0.05, 1.0);
  const dinoCentering = Boolean(params.dinoCentering ?? true);
  const dinoTeacherTemp = clamp(Number(params.dinoTeacherTemp ?? 0.04), 0.01, 0.2);
  const qRaw = clamp(Math.round(Number(params.clipQueryIdx ?? 0)), 0, 2);
  const clipQueryIdx = qRaw as 0 | 1 | 2;
  const lastParamsKey = buildParamsKey({
    view,
    nmsIouThresh,
    crowdGap,
    dinoCentering,
    dinoTeacherTemp,
    clipQueryIdx
  });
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
      body: "An autonomous robot must spot unseen street objects from text without collapsing self-supervised features. A Vision Transformer (ViT) splits an image into non-overlapping patches, adds positional encodings to form tokens, and runs global multi-head self-attention from layer one ([Lab L.1](#lab=transformer-attention-rope-gqa-modern-decoder)). Left (or top), a purple $4 \\times 4$ cosine grid matches \"Road\" (max 0.97) above the temperature handle. Right (or bottom), DINOv2 tracks Shannon entropy at 2.93 / 3.00 bits across 8 balanced prototypes (max prob 17.9%).",
      callout: "ViT turns image patches into tokens so global self-attention connects distant scene regions in layer one.",
      presetPatch: { view: "dino_clip", dinoCentering: true, dinoTeacherTemp: 0.04, clipQueryIdx: "0" }
    },
    {
      id: "intro-2",
      kicker: "Set Prediction",
      title: "Why Crowded Scenes Break Greedy NMS",
      body: "Anchor-based detectors scatter candidate anchor box proposals around each object (6 overlapping boxes around dashed targets GT1 and GT2; green kept, red dropped). Intersection over Union (IoU) measures overlap area divided by union area. Greedy Non-Maximum Suppression (NMS) keeps the highest-scoring box, then deletes any neighbor whose IoU meets or exceeds threshold $\\theta_{\\text{iou}}$. Right now at NMS IoU Thresh 0.25 and Crowd Gap 0.20, greedy NMS keeps 1/6 boxes and triggers NMS Missed = 1 (exact 1-to-1 unmatched GT count). At Crowd Gap 0.25, setting 0.55 keeps 2/6 cleanly, while 0.75 keeps 4/6 (NMS Dups = 2).",
      callout: "One local IoU cutoff trades missed real neighbors against duplicate ghost boxes in crowded scenes.",
      presetPatch: { view: "detr", nmsIouThresh: 0.25, crowdGap: 0.2 }
    },
    {
      id: "intro-3",
      kicker: "Bipartite Matching",
      title: "DETR Pairs Queries 1-to-1 via Hungarian Cost",
      body: "DETR (DEtection TRansformer) removes anchor boxes and post-processing NMS by predicting $N = 4$ learned object queries in parallel. It solves exact 1-to-1 Hungarian bipartite matching across all $4! = 24$ permutations against 2 targets (G0, G1) and 2 empty \"no-object\" background slots (bg), echoing permutation structure from [Lab D.6](#lab=sinkhorn-birkhoff-ot-permutations). On the right (or bottom) $4 \\times 4$ matrix, highlighted cells minimize total cost built from class probability, $1 - \\text{IoU}$, and box-corner $L_1$ error (optimal cost -0.99). Tradeoff: set loss removes NMS heuristics but trains slower than local anchor rules.",
      callout: "Global 1-to-1 Hungarian matching eliminates duplicate boxes inside training instead of post-processing.",
      presetPatch: { view: "detr", nmsIouThresh: 0.55, crowdGap: 0.35 }
    },
    {
      id: "intro-4",
      kicker: "Self-Distillation",
      title: "DINOv2 Centering Prevents Collapse",
      body: "DINOv2 learns visual features without human labels by distilling an exponential moving average (EMA) teacher into a student across augmented crops. The teacher sharpens logits over $K = 8$ visual prototypes at low temperature $\\tau_t$ (controlled by Teacher Temp). Without running-mean centering (subtracting EMA vector $c$), positive feedback amplifies one prototype every step until entropy collapses to 0.00 bits and max probability hits 100.0%, a degenerate one-hot constant. On screen, DINO Centering is OFF beside the \"Vehicle\" grid (max 0.87); turning it ON restores 2.93 bits across bars P1 through P8.",
      callout: "Subtracting the EMA mean logit counters sharpening feedback so all 8 prototypes stay diverse.",
      presetPatch: { view: "dino_clip", dinoCentering: false, clipQueryIdx: "1" }
    },
    {
      id: "intro-5",
      kicker: "Open Vocabulary",
      title: "CLIP Cosine Grounding Over Patch Grids",
      body: "Building on contrastive InfoNCE loss ([Lab M.8](#lab=contrastive-infonce-adversarial-pgd)), CLIP aligns image patch embeddings and natural-language text prompt embeddings on one shared unit sphere. Because every vector has unit length, its dot-product cosine similarity measures directional alignment directly without box-level retraining. Selecting Text Query \"Sign\" (full label \"Traffic Sign\") lights up the matching patch on the left (or top) $4 \\times 4$ grid with CLIP Max 0.85 zero-shot. Meanwhile, DINO Centering ON keeps the right (or bottom) prototype entropy healthy at 2.93 bits and max probability at 17.9%.",
      callout: "Unit-sphere vision-language alignment turns any text phrase into a zero-shot spatial patch heatmap.",
      presetPatch: { view: "dino_clip", dinoCentering: true, clipQueryIdx: "2" }
    }
  ],

  steps: [
    {
      id: "step-1",
      title: "Trigger Greedy NMS Failure in Crowded Scenes",
      body: "On the left (or top) panel, dashed boxes GT1 and GT2 sit surrounded by 6 overlapping anchor proposals (green kept, red dropped). Right now at Crowd Gap 0.25 and NMS IoU Thresh 0.55, greedy NMS keeps 2/6 cleanly (NMS Missed = 0, NMS Dups = 0). That delicate balance reflects a post-processing algorithm artifact rather than missing objects. Lower NMS IoU Thresh to 0.25 or below to see kept boxes drop to 1/6 and exact 1-to-1 NMS Missed jump to 1 as GT2 gets erased. Try raising it to 0.75 afterward to see 4/6 kept (NMS Dups = 2).",
      tryPrompt: "Lower NMS IoU Thresh to 0.25 or below in DETR & NMS view.",
      presetPatch: { view: "detr", nmsIouThresh: 0.55, crowdGap: 0.25 },
      visibleControls: ["view", "nmsIouThresh", "crowdGap"],
      focusHandles: ["sim-handle"],
      takeaway: "Overly aggressive NMS thresholds delete valid neighbors whenever true objects overlap closely.",
      whyExplanation: "Confidence sorting plus pairwise IoU pruning carries zero knowledge of true target count. Whenever a second person or car shares overlap at or above $\\theta_{\\text{iou}}$ with a higher-scoring winner, the suppression loop treats the real neighbor as a redundant copy and hurts recall.",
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
      body: "In Step 1, one local IoU cutoff could not satisfy crowded overlap. Now look at the right (or bottom) $4 \\times 4$ bipartite cost matrix pairing DETR queries Q0 through Q3 with ground-truth objects G0, G1 and two empty bg slots. Highlighted blue cells trace the exact minimum-cost permutation over all 24 pairings (optimal cost -0.99). Right now at Crowd Gap 0.25 and NMS IoU Thresh 0.45, NMS still drops GT2 (1/6 kept, NMS Missed = 1). Raise Crowd Gap to 0.70 or higher to push cross-pair costs (Q0, G1 and Q1, G0) from 1.47 to 2.74 while NMS recovers 2/6 kept.",
      tryPrompt: "Raise Crowd Gap to 0.70 or higher in DETR & NMS view.",
      presetPatch: { view: "detr", nmsIouThresh: 0.45, crowdGap: 0.25 },
      bridgePages: [
        {
          id: "bridge-2",
          kicker: "Optimal Assignment",
          title: "From Post-Processing to End-to-End Set Loss",
          body: "Step 1 showed why greedy post-processing breaks when nearby targets share heavy overlap. DETR reframes detection as direct set prediction using bipartite matching: pairing items from two disjoint sets, namely queries (rows Q0 to Q3) and targets plus empty \"no-object\" background slots (columns G0, G1, bg, bg). The Hungarian algorithm finds the exact minimum-cost 1-to-1 permutation during training. Tradeoff: padding with empty slots removes hand-tuned NMS rules, but global set optimization needs more training epochs than local anchors.",
          callout: "Hungarian matching assigns each ground-truth object to at most one unique query."
        }
      ],
      visibleControls: ["view", "nmsIouThresh", "crowdGap"],
      focusHandles: ["sim-handle"],
      takeaway: "DETR bipartite matching guarantees one unique query per object without hand-tuned NMS rules.",
      whyExplanation: "Jointly minimizing summed classification, $1 - \\text{IoU}$, and corner $L_1$ costs across all valid permutations forces each target to claim one distinct slot. Any leftover query must match an empty bg column, penalizing duplicate boxes directly through training gradients instead of post-hoc pruning.",
      goal: {
        prompt: "Raise Crowd Gap to 0.70 or higher in DETR & NMS view.",
        check: (sim: LabV1Sim) => sim.view === "detr" && sim.crowdGap >= 0.7,
        progressText: (sim: LabV1Sim) => `Crowd Gap = ${sim.crowdGap.toFixed(2)} (target >= 0.70)`
      },
      formalization: {
        label: "DETR Hungarian Matching Cost",
        formula: "\\hat{\\sigma} = \\arg\\min_{\\sigma \\in S_N} \\sum_{i=1}^{N} \\mathcal{L}_{\\text{match}}(y_i, \\hat{y}_{\\sigma(i)})",
        citations: ["carion2020detr"]
      },
      microCheck: {
        question: "What guarantees that DETR assigns at most one object query to each ground-truth box?",
        options: [
          "Sorting proposals greedily by confidence before training",
          "Averaging every query vector into one pooled global feature",
          "Solving 1-to-1 minimum-cost Hungarian bipartite matching between queries and targets",
          "Applying a hard 0.25 IoU threshold after the final decoder block"
        ],
        correctIndex: 2,
        explanation: "Hungarian bipartite matching finds a 1-to-1 permutation between queries and targets (plus background slots), penalizing duplicate predictions directly in the training loss."
      }
    },
    {
      id: "step-3",
      title: "Observe DINOv2 Collapse and CLIP Grounding",
      body: "Switch View Mode to DINO & CLIP. On the left (or top), a purple $4 \\times 4$ patch heatmap plots unit-sphere cosine similarity for Text Query \"Vehicle\" (max 0.87). On the right (or bottom), DINOv2 self-distillation reports Teacher Temp 0.04, Shannon entropy 2.93 out of 3.00 bits, max probability 17.9%, and prototype bars P1 through P8. Prototype collapse is a training-objective artifact, not a camera defect. Toggle DINO Centering OFF to plunge entropy to 0.00 bits as P1 captures 100.0% of probability mass; also try switching Text Query or dragging Teacher Temp.",
      tryPrompt: "Switch to DINO & CLIP view and turn DINO Centering OFF.",
      presetPatch: { view: "dino_clip", dinoCentering: true, dinoTeacherTemp: 0.04, clipQueryIdx: "1" },
      bridgePages: [
        {
          id: "bridge-3",
          kicker: "Self-Supervised Stability",
          title: "Preventing Collapse Without Negative Pairs",
          body: "Steps 1 and 2 relied on labeled ground-truth boxes. Self-distillation methods like DINOv2 drop human labels and contrastive negative pairs altogether, training a student to match an exponential moving average (EMA) teacher on augmented views. Positive-only agreement risks a trivial constant shortcut where every crop maps to one output. Balancing low-temperature sharpening (keeping targets decisive) against EMA running-mean logit centering (keeping all 8 prototypes active) prevents collapse cleanly.",
          callout: "Centering prevents constant-output collapse while sharpening keeps predictions decisive."
        }
      ],
      visibleControls: ["view", "dinoCentering", "dinoTeacherTemp", "clipQueryIdx"],
      focusHandles: ["sim-handle"],
      takeaway: "Teacher bias centering preserves prototype entropy and prevents trivial representation collapse.",
      whyExplanation: "Dividing raw teacher logits by a small temperature $\\tau_t$ exaggerates tiny gaps between prototypes before softmax. Without subtracting the batch-averaged EMA center vector $c$, positive feedback compounds whichever logit leads initially, turning the entire distribution into a useless constant peak.",
      goal: {
        prompt: "Switch to DINO & CLIP view and disable DINO Centering.",
        check: (sim: LabV1Sim) => sim.view === "dino_clip" && sim.dinoCentering === false,
        progressText: (sim: LabV1Sim) => `Centering = ${sim.dinoCentering ? "ON" : "OFF"}`
      },
      formalization: {
        label: "EMA Center Update",
        formula: "c \\leftarrow m c + (1 - m) \\frac{1}{B} \\sum_{i=1}^{B} g_t(x_i)",
        citations: ["oquab2024dinov2"]
      },
      microCheck: {
        question: "How does DINOv2 prevent teacher collapse onto a single dominant prototype without contrastive negative pairs?",
        options: [
          "By subtracting an exponential moving average center vector from teacher logits before softmax",
          "By setting the teacher temperature to zero so all logits freeze permanently",
          "By replacing every image patch embedding with uniform random noise",
          "By running greedy NMS across prototype probabilities after each batch"
        ],
        correctIndex: 0,
        explanation: "Exponential moving average centering shifts all teacher logits by their running mean, countering sharpening positive feedback and preserving high entropy across prototypes."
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
      markdown: "Carion et al. (2020) replaced dense anchor engineering and heuristic NMS with a fixed set of learned object queries trained using exact 1-to-1 minimum-cost bipartite matching combining class log-probability, GIoU, and $L_1$ box error.",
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
    const two = computeResponsiveTwoPanels(safe, true, true);
    const isUltraCompact = two.left.h < 135;
    const isDinoUltraCompact = isUltraCompact && state.sim.view !== "detr";
    const trackX0 = isDinoUltraCompact ? two.left.x + two.left.w - 86 : two.left.x + 28;
    const trackX1 = isDinoUltraCompact
      ? Math.max(trackX0 + 24, two.left.x + two.left.w - 16)
      : Math.max(trackX0 + 24, two.left.x + two.left.w - 28);
    const handleY = isDinoUltraCompact
      ? two.left.y + two.left.h - 14
      : isUltraCompact
      ? two.left.y + two.left.h - 10
      : two.left.y + two.left.h - 14;
    const t =
      state.sim.view === "detr"
        ? clamp((state.sim.nmsIouThresh - 0.1) / 0.8, 0, 1)
        : clamp((state.sim.dinoTeacherTemp - 0.01) / 0.19, 0, 1);
    return [
      {
        id: "sim-handle",
        x: trackX0 + t * (trackX1 - trackX0),
        y: handleY,
        radius: isUltraCompact ? 7 : 9,
        label:
          state.sim.view === "detr"
            ? `NMS IoU: ${state.sim.nmsIouThresh.toFixed(2)}`
            : `Temp: ${state.sim.dinoTeacherTemp.toFixed(2)}`
      }
    ];
  },

  onDrag: (handleId: string, pointer: PointerCtx, sim: LabV1Sim) => {
    if (handleId === "sim-handle") {
      const two = computeResponsiveTwoPanels(pointer.safe, true, true);
      const isDinoUltraCompact = two.left.h < 135 && sim.view !== "detr";
      const trackX0 = isDinoUltraCompact ? two.left.x + two.left.w - 86 : two.left.x + 28;
      const trackX1 = isDinoUltraCompact
        ? Math.max(trackX0 + 24, two.left.x + two.left.w - 16)
        : Math.max(trackX0 + 24, two.left.x + two.left.w - 28);
      const inTrack = pointer.x >= trackX0 - 12 && pointer.x <= trackX1 + 12;

      if (sim.view === "detr") {
        const raw = inTrack
          ? 0.1 + clamp((pointer.x - trackX0) / (trackX1 - trackX0), 0, 1) * 0.8
          : sim.nmsIouThresh + pointer.dx * 0.004;
        const nextNms = Number((Math.round(clamp(raw, 0.1, 0.9) / 0.05) * 0.05).toFixed(2));
        sim.nmsIouThresh = nextNms;
        sim.lastParamsKey = buildParamsKey(sim);
        pointer.setParam?.("nmsIouThresh", nextNms);
      } else {
        const raw = inTrack
          ? 0.01 + clamp((pointer.x - trackX0) / (trackX1 - trackX0), 0, 1) * 0.19
          : sim.dinoTeacherTemp + pointer.dx * 0.001;
        const nextTemp = Number(clamp(raw, 0.01, 0.2).toFixed(2));
        sim.dinoTeacherTemp = nextTemp;
        sim.lastParamsKey = buildParamsKey(sim);
        pointer.setParam?.("dinoTeacherTemp", nextTemp);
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

    const two = computeResponsiveTwoPanels(safe, true, true);
    const left = drawPanelFrame(
      ctx,
      two.left.x,
      two.left.y,
      two.left.w,
      two.left.h,
      sim.view === "detr" ? "Crowded Boxes: NMS vs GT" : "CLIP 4x4 Patch Similarity",
      undefined,
      PALETTE.blue
    );
    const right = drawPanelFrame(
      ctx,
      two.right.x,
      two.right.y,
      two.right.w,
      two.right.h,
      sim.view === "detr" ? "Hungarian 4x4 Cost Matrix" : "DINOv2 Prototype Entropy",
      undefined,
      PALETTE.purple
    );

    const isCompact = left.w < 260 || left.h < 180;
    const isUltraCompact = two.left.h < 135;
    const isDinoUltraCompact = isUltraCompact && sim.view !== "detr";
    const trackY = isDinoUltraCompact
      ? two.left.y + two.left.h - 14
      : isUltraCompact
      ? two.left.y + two.left.h - 10
      : two.left.y + two.left.h - 14;
    const trackX0 = isDinoUltraCompact ? two.left.x + two.left.w - 86 : two.left.x + 28;
    const trackX1 = isDinoUltraCompact
      ? Math.max(trackX0 + 24, two.left.x + two.left.w - 16)
      : Math.max(trackX0 + 24, two.left.x + two.left.w - 28);
    const contentBottom = Math.min(left.y + left.h - 2, trackY - (isUltraCompact ? 36 : 40));

    ctx.save();

    // Left panel (clipped strictly inside left inner SafeRect)
    ctx.save();
    ctx.beginPath();
    ctx.rect(left.x, left.y, left.w, left.h);
    ctx.clip();
    ctx.textAlign = "left";
    ctx.textBaseline = "alphabetic";

    if (sim.view === "detr") {
      ctx.fillStyle = PALETTE.ink;
      ctx.font = isCompact ? "9px sans-serif" : "10px sans-serif";
      ctx.fillText(
        `Kept ${res.keptIndices.length}/6 | Miss ${res.nmsMissed} | Dup ${res.nmsDuplicates}`,
        left.x + 8,
        left.y + (isUltraCompact ? 9 : 11)
      );
      if (left.w >= 310) {
        ctx.textAlign = "right";
        ctx.font = "8.5px sans-serif";
        ctx.fillStyle = PALETTE.sub;
        ctx.fillText("Dashed: GT | Green: Kept | Red: Dropped", left.x + left.w - 8, left.y + (isUltraCompact ? 9 : 11));
        ctx.textAlign = "left";
      }

      const boxX = left.x + 8;
      const boxY = left.y + (isUltraCompact ? 14 : 18);
      const boxW = Math.max(80, left.w - 16);
      const boxH = Math.max(32, contentBottom - boxY);

      ctx.fillStyle = PALETTE.soft;
      ctx.fillRect(boxX, boxY, boxW, boxH);
      ctx.strokeStyle = PALETTE.line;
      ctx.lineWidth = 1;
      ctx.strokeRect(boxX, boxY, boxW, boxH);

      res.nmsProposals.forEach((p) => {
        const px = boxX + p.box[0] * boxW;
        const py = boxY + p.box[1] * boxH;
        const pw = (p.box[2] - p.box[0]) * boxW;
        const ph = (p.box[3] - p.box[1]) * boxH;
        ctx.strokeStyle = p.kept ? PALETTE.green : PALETTE.red;
        ctx.lineWidth = p.kept ? 2 : 1;
        ctx.strokeRect(px, py, pw, ph);
      });

      const minPropXNorm = Math.min(...res.nmsProposals.map((p) => p.box[0]), ...res.gtBoxes.map((g) => g[0]));
      const maxPropXNorm = Math.max(...res.nmsProposals.map((p) => p.box[2]), ...res.gtBoxes.map((g) => g[2]));

      res.gtBoxes.forEach((gt, idx) => {
        const gx = boxX + gt[0] * boxW;
        const gy = boxY + gt[1] * boxH;
        const gw = (gt[2] - gt[0]) * boxW;
        const gh = (gt[3] - gt[1]) * boxH;
        const gtColor = idx === 0 ? PALETTE.blue : PALETTE.purple;
        ctx.strokeStyle = gtColor;
        ctx.lineWidth = 2;
        ctx.setLineDash([4, 3]);
        ctx.strokeRect(gx, gy, gw, gh);
        ctx.setLineDash([]);

        // Offset GT1/GT2 tags outside box & proposal strokes with a short leader tick
        ctx.fillStyle = gtColor;
        ctx.font = "bold 9px sans-serif";
        if (idx === 0) {
          const anchorX = Math.max(boxX + 22, boxX + minPropXNorm * boxW - 5);
          const anchorY = Math.min(boxY + boxH - 4, gy + 10);
          ctx.strokeStyle = gtColor;
          ctx.lineWidth = 1;
          ctx.beginPath();
          ctx.moveTo(anchorX + 2, anchorY - 3);
          ctx.lineTo(gx, anchorY - 3);
          ctx.stroke();
          ctx.textAlign = "right";
          ctx.fillText("GT1", anchorX, anchorY);
        } else {
          const anchorX = Math.min(boxX + boxW - 22, boxX + maxPropXNorm * boxW + 5);
          const anchorY = Math.min(boxY + boxH - 4, gy + gh - 2);
          ctx.strokeStyle = gtColor;
          ctx.lineWidth = 1;
          ctx.beginPath();
          ctx.moveTo(gx + gw, anchorY - 3);
          ctx.lineTo(anchorX - 2, anchorY - 3);
          ctx.stroke();
          ctx.textAlign = "left";
          ctx.fillText("GT2", anchorX, anchorY);
        }
      });
      ctx.textAlign = "left";
    } else {
      const qLabel = res.clipQueryLabels[sim.clipQueryIdx];
      ctx.fillStyle = PALETTE.ink;
      ctx.font = isCompact ? "9px sans-serif" : "10px sans-serif";
      ctx.fillText(`Query: "${qLabel}" | Max ${res.clipMaxSim.toFixed(2)}`, left.x + 8, left.y + (isUltraCompact ? 9 : 11));

      const gX = left.x + 8;
      const gY = left.y + (isUltraCompact ? 14 : 18);
      const gW = isDinoUltraCompact ? Math.max(76, left.w - 130) : Math.max(76, left.w - 16);
      const gH = isDinoUltraCompact
        ? Math.max(34, left.y + left.h - 4 - gY)
        : Math.max(34, contentBottom - gY);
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
          ctx.font = cH < 14 ? "8px sans-serif" : isCompact ? "8.5px sans-serif" : "10px sans-serif";
          ctx.textAlign = "center";
          ctx.textBaseline = "middle";
          ctx.fillText(val.toFixed(2), cx + cW * 0.5, cy + cH * 0.5);
          ctx.textBaseline = "alphabetic";
        });
      });
      ctx.textAlign = "left";
    }

    // Subtle track line for bottom drag handle
    ctx.strokeStyle = PALETTE.line;
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(trackX0, trackY);
    ctx.lineTo(trackX1, trackY);
    ctx.stroke();
    ctx.restore();

    // Right panel (clipped strictly inside right inner SafeRect)
    ctx.save();
    ctx.beginPath();
    ctx.rect(right.x, right.y, right.w, right.h);
    ctx.clip();
    ctx.textAlign = "left";
    ctx.textBaseline = "alphabetic";

    const isCompactR = right.w < 260 || right.h < 180;
    const isShortR = right.h < 145;

    if (sim.view === "detr") {
      const mPad = 8;
      const mX = right.x + mPad + 18;
      const mY = right.y + (isShortR ? 13 : 18);
      const footerH = isShortR ? 14 : 18;
      const mW = Math.max(80, right.w - mPad * 2 - 18);
      const mH = Math.max(40, right.y + right.h - footerH - mY);
      const cW = mW / 4;
      const cH = mH / 4;
      const colLabels = ["G0", "G1", "bg", "bg"];

      ctx.font = "8.5px sans-serif";
      ctx.fillStyle = PALETTE.sub;
      for (let t = 0; t < 4; t++) {
        ctx.textAlign = "center";
        ctx.fillText(colLabels[t], mX + t * cW + cW * 0.5, mY - 3);
      }

      res.costMatrix.forEach((row, q) => {
        ctx.textAlign = "right";
        ctx.fillStyle = PALETTE.sub;
        ctx.font = "8.5px sans-serif";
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
          ctx.font = cH < 15 ? "8px sans-serif" : isCompactR ? "8.5px sans-serif" : "10px sans-serif";
          ctx.textAlign = "center";
          ctx.textBaseline = "middle";
          ctx.fillText(cost.toFixed(2), cx + cW * 0.5, cy + cH * 0.5);
          ctx.textBaseline = "alphabetic";
        });
      });

      ctx.textAlign = "left";
      ctx.fillStyle = PALETTE.ink;
      ctx.font = isCompactR ? "9px sans-serif" : "10px sans-serif";
      ctx.fillText(`Optimal 1-to-1 Cost: ${res.hungarianCost.toFixed(2)}`, right.x + mPad, right.y + right.h - 3);
    } else {
      const rx = right.x + 8;
      const rw = Math.max(80, right.w - 16);
      const maxEnt = Math.log2(8);

      const drawProtoBars = (bx: number, by: number, bw: number, bh: number, compactLabels: boolean) => {
        ctx.fillStyle = PALETTE.sub;
        ctx.font = compactLabels ? "8.5px sans-serif" : "9.5px sans-serif";
        ctx.textAlign = "left";
        ctx.fillText("8-Prototype Distribution (p_k)", bx, by + 8);

        const padL = compactLabels ? 18 : 24;
        const gx = bx + padL;
        const gw = Math.max(40, bw - padL - 2);
        const gy = by + 13;
        const gh = Math.max(24, bh - 25);
        const baseLineY = gy + gh;

        ctx.fillStyle = PALETTE.soft;
        ctx.fillRect(gx, gy, gw, gh);

        ctx.strokeStyle = PALETTE.line;
        ctx.lineWidth = 0.8;
        [0, 0.5, 1.0].forEach((frac) => {
          const py = baseLineY - frac * gh;
          ctx.beginPath();
          ctx.moveTo(gx, py);
          ctx.lineTo(gx + gw, py);
          ctx.stroke();
          if (!compactLabels || frac !== 0.5) {
            ctx.fillStyle = PALETTE.sub;
            ctx.font = "8px sans-serif";
            ctx.textAlign = "right";
            ctx.fillText(frac.toFixed(1), gx - 3, py + 3);
          }
        });

        const nProto = res.dinoProbs.length;
        const slotW = gw / Math.max(1, nProto);
        const barW = Math.max(4, slotW * 0.66);

        res.dinoProbs.forEach((prob, k) => {
          const px = gx + k * slotW + (slotW - barW) * 0.5;
          const pH = clamp(prob, 0, 1) * gh;
          ctx.fillStyle = res.dinoCenteringActive
            ? PALETTE.purple
            : k === 0
            ? PALETTE.red
            : PALETTE.mute;
          ctx.fillRect(px, baseLineY - pH, barW, Math.max(1, pH));

          ctx.fillStyle = PALETTE.sub;
          ctx.font = "8px sans-serif";
          ctx.textAlign = "center";
          ctx.fillText(`P${k + 1}`, px + barW * 0.5, baseLineY + 10);

          if (!compactLabels && prob >= 0.14 && pH > 12 && gy + gh - pH - 3 > gy) {
            ctx.fillStyle = PALETTE.ink;
            ctx.font = "8px sans-serif";
            ctx.fillText(`${(prob * 100).toFixed(0)}%`, px + barW * 0.5, baseLineY - pH - 2);
          }
        });
        ctx.textAlign = "left";
      };

      if (isShortR) {
        // Two-column compact layout for 375x667 and 844x390 so gauges + 8 bars never collide
        const leftColW = Math.floor(rw * 0.45);
        const colGap = 10;
        const rightColX = rx + leftColW + colGap;
        const rightColW = Math.max(60, rw - leftColW - colGap);

        let ly = right.y + 9;
        ctx.fillStyle = res.dinoCenteringActive ? PALETTE.green : PALETTE.red;
        ctx.font = "bold 9px sans-serif";
        ctx.fillText(res.dinoCenteringActive ? "Centering ON" : "Centering OFF", rx, ly);
        ctx.textAlign = "right";
        ctx.fillStyle = PALETTE.sub;
        ctx.font = "8.5px sans-serif";
        ctx.fillText(`T=${sim.dinoTeacherTemp.toFixed(2)}`, rx + leftColW, ly);
        ctx.textAlign = "left";
        ly += 14;

        ctx.fillStyle = PALETTE.ink;
        ctx.font = "8.5px sans-serif";
        ctx.fillText(`Entropy: ${res.dinoTeacherEntropy.toFixed(2)} / ${maxEnt.toFixed(1)}b`, rx, ly);
        ly += 4;
        ctx.fillStyle = PALETTE.soft;
        ctx.fillRect(rx, ly, leftColW, 8);
        ctx.fillStyle = PALETTE.blue;
        ctx.fillRect(rx, ly, leftColW * clamp(res.dinoTeacherEntropy / maxEnt, 0, 1), 8);
        ly += 19;

        ctx.fillStyle = PALETTE.ink;
        ctx.fillText(`Max Prob: ${(res.dinoMaxProb * 100).toFixed(1)}%`, rx, ly);
        ly += 4;
        ctx.fillStyle = PALETTE.soft;
        ctx.fillRect(rx, ly, leftColW, 8);
        ctx.fillStyle = res.dinoCenteringActive ? PALETTE.green : PALETTE.orange;
        ctx.fillRect(rx, ly, leftColW * clamp(res.dinoMaxProb, 0, 1), 8);

        drawProtoBars(rightColX, right.y + 1, rightColW, right.h - 2, true);
      } else {
        let ry = right.y + 11;
        ctx.fillStyle = res.dinoCenteringActive ? PALETTE.green : PALETTE.red;
        ctx.font = isCompactR ? "bold 10px sans-serif" : "bold 11px sans-serif";
        ctx.fillText(res.dinoCenteringActive ? "Centering ON (Diverse)" : "Centering OFF (Collapse)", rx, ry);

        ctx.textAlign = "right";
        ctx.fillStyle = PALETTE.sub;
        ctx.font = isCompactR ? "9px sans-serif" : "9.5px sans-serif";
        ctx.fillText(`Temp: ${sim.dinoTeacherTemp.toFixed(2)}`, rx + rw, ry);
        ctx.textAlign = "left";
        ry += isCompactR ? 15 : 18;

        ctx.fillStyle = PALETTE.ink;
        ctx.font = isCompactR ? "9px sans-serif" : "10px sans-serif";
        ctx.fillText(`Entropy: ${res.dinoTeacherEntropy.toFixed(2)} / ${maxEnt.toFixed(1)} bits`, rx, ry);
        ry += 5;
        ctx.fillStyle = PALETTE.soft;
        ctx.fillRect(rx, ry, rw, 9);
        ctx.fillStyle = PALETTE.blue;
        ctx.fillRect(rx, ry, rw * clamp(res.dinoTeacherEntropy / maxEnt, 0, 1), 9);
        ry += 20;

        ctx.fillStyle = PALETTE.ink;
        ctx.fillText(`Max Prototype Prob: ${(res.dinoMaxProb * 100).toFixed(1)}%`, rx, ry);
        ry += 5;
        ctx.fillStyle = PALETTE.soft;
        ctx.fillRect(rx, ry, rw, 9);
        ctx.fillStyle = res.dinoCenteringActive ? PALETTE.green : PALETTE.orange;
        ctx.fillRect(rx, ry, rw * clamp(res.dinoMaxProb, 0, 1), 9);
        ry += 16;

        const remH = right.y + right.h - ry;
        if (remH >= 42) {
          drawProtoBars(rx, ry, rw, remH, isCompactR);
        }
      }
    }
    ctx.restore();

    const handles = labV1DetrDinov2OpenVocab.getHandles
      ? labV1DetrDinov2OpenVocab.getHandles(safe, state)
      : [];
    for (const h of handles) {
      drawDragHandle(ctx, h, {
        hovered: isHandleFocused(state, h.id) || state.hoveredHandle === h.id,
        bounds: two.left
      });
    }

    ctx.restore();
  },

  Inspector: LabV1Inspector
};
