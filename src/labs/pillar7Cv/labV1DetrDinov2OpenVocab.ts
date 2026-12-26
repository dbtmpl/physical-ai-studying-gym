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
      body: "Imagine a delivery robot rolling down an unfamiliar street and needing to spot a bright orange detour cone it was never specifically trained to label. Classical convolutional networks inspect tiny local pixel patches first, so they must stack many layers before connecting a cone on the left curb with a road sign on the far right. A **Vision Transformer (ViT)** takes a different path by cutting the image into a neat grid of square patches and turning each patch into a numerical token, much like words in a sentence. Adding positional encodings preserves where each patch sits, and **global multi-head self-attention** lets every patch compare notes with every other patch from layer one ([Lab L.1](#lab=transformer-attention-rope-gqa-modern-decoder)).\n\nLook at what is drawn on this screen right now. On the left (or top), a purple $4 \\times 4$ patch grid shows how strongly each spatial patch matches the text query \"Road\", peaking at `0.97` along the bottom lane right above the draggable temperature handle. On the right (or bottom), eight purple prototype bars (`P1` through `P8`) track self-supervised **DINOv2** features with healthy Shannon entropy at `2.93` out of `3.00` bits (`17.9%` peak probability). Next, we switch views to see how modern detectors turn visual features into crisp object boxes without deleting real neighbors in a crowd.",
      callout: "ViT turns image patches into tokens so global self-attention connects distant scene regions from the very first layer.",
      presetPatch: { view: "dino_clip", dinoCentering: true, dinoTeacherTemp: 0.04, clipQueryIdx: "0" }
    },
    {
      id: "intro-2",
      kicker: "Set Prediction",
      title: "Why Crowded Scenes Break Greedy NMS",
      body: "Slide 1 showed how Vision Transformers build global scene features, but a driving robot still needs exact bounding boxes around each nearby pedestrian or car. Traditional anchor-based detectors scatter many overlapping candidate boxes around every object, then rely on a cleanup rule to delete duplicates. To measure how much two boxes overlap, detectors compute **Intersection over Union (IoU)**, which divides their shared overlap area by their combined union area on a scale from `0` (disjoint) to `1` (identical). **Greedy Non-Maximum Suppression (NMS)** keeps the highest-scoring box, then deletes every lower-scoring neighbor whose IoU meets or exceeds a fixed cutoff $\\theta_{\\text{iou}}$.\n\nOn the left (or top) canvas, dashed blue `GT1` and dashed purple `GT2` mark two closely spaced ground-truth objects surrounded by six candidate proposals (green kept, red dropped). Because the cutoff is currently aggressive while the crowd gap is tight, greedy NMS keeps only `1/6` proposals and erases `GT2` (`NMS Missed = 1`). Notice that this missed object is a **post-processing algorithm artifact**, not a blind camera: raising the cutoff rescues `GT2` at first, yet raising it further admits duplicate ghost boxes (`NMS Dups = 2`). Next, we see how DETR removes this brittle cutoff altogether.",
      callout: "One local IoU cutoff forces an unavoidable tradeoff between missing real crowded neighbors and keeping duplicate ghost boxes.",
      presetPatch: { view: "detr", nmsIouThresh: 0.25, crowdGap: 0.2 }
    },
    {
      id: "intro-3",
      kicker: "Bipartite Matching",
      title: "DETR Pairs Queries 1-to-1 via Hungarian Cost",
      body: "Slide 2 revealed why local greedy filtering breaks whenever two real objects overlap heavily: a pairwise overlap threshold never knows how many distinct targets truly occupy the scene. **DETR (DEtection TRansformer)** removes both anchor boxes and post-processing NMS by reframing detection as direct **set prediction**. Instead of firing thousands of local guesses, the decoder maintains a fixed set of $N = 4$ learned **object queries** that negotiate globally through self-attention and output four candidate boxes in parallel.\n\nDuring training, DETR solves exact one-to-one **bipartite matching** between its four queries and the ground-truth targets padded with empty \"no-object\" background (`bg`) slots. The **Hungarian algorithm** inspects all $4! = 24$ permutations and chooses the unique pairing with the lowest summed cost built from class probability, $1 - \\text{IoU}$ overlap penalty, and box-corner $L_1$ distance, echoing permutation structure in [Lab D.6](#lab=sinkhorn-birkhoff-ot-permutations). On the right (or bottom) $4 \\times 4$ matrix, rows `Q0` through `Q3` face columns `G0`, `G1`, `bg`, `bg`, and highlighted blue cells trace the optimal pairing (cost `-0.99`). The real tradeoff is training speed: set loss removes hand-tuned NMS rules, but global assignment takes more epochs to converge than local anchor matching. Next, we ask how vision backbones learn strong features even without human box labels.",
      callout: "Global 1-to-1 Hungarian matching suppresses duplicate detections inside the training loss instead of post-processing.",
      presetPatch: { view: "detr", nmsIouThresh: 0.55, crowdGap: 0.35 }
    },
    {
      id: "intro-4",
      kicker: "Self-Distillation",
      title: "DINOv2 Centering Prevents Collapse",
      body: "Slides 2 and 3 relied on human-drawn ground-truth boxes, which are slow and costly to label across every street environment. **DINOv2** learns rich visual features from raw unlabeled images using **self-distillation**. Two networks view different random crops of the same photo: a student network trains to match the prototype probabilities produced by an **exponential moving average (EMA) teacher** whose weights slowly blend past student snapshots. To make the teacher's targets decisive across $K = 8$ visual prototypes, the teacher divides its raw logits by a small **temperature** $\\tau_t$ before softmax, a step called **sharpening**.\n\nWhy is this setup surprisingly delicate? Without contrastive negative pairs, sharpening creates positive feedback: whichever prototype starts slightly ahead receives stronger reinforcement on every update until the teacher outputs one constant one-hot vector for every image. That **prototype collapse** is a **training-objective artifact**, not a sensor defect. On the right (or bottom) panel right now, **DINO Centering** is OFF beside the \"Vehicle\" patch grid (`0.87` max), so red bar `P1` absorbs `100.0%` of probability mass and teacher Shannon entropy crashes to `0.00` bits. Subtracting the EMA running-mean logit vector $c$ before softmax cancels that bias and restores `2.93` bits across balanced prototypes `P1` through `P8`. Next, we connect visual patches to open-ended natural language.",
      callout: "Subtracting the running EMA mean logit neutralizes sharpening feedback so all eight visual prototypes stay active.",
      presetPatch: { view: "dino_clip", dinoCentering: false, clipQueryIdx: "1" }
    },
    {
      id: "intro-5",
      kicker: "Open Vocabulary",
      title: "CLIP Cosine Grounding Over Patch Grids",
      body: "Slide 4 showed how DINOv2 builds diverse, label-free visual representations, yet pure self-supervised prototypes still carry no human names like \"traffic sign\" or \"construction barrier\". **CLIP** bridges vision and language using contrastive InfoNCE training ([Lab M.8](#lab=contrastive-infonce-adversarial-pgd)) over millions of paired images and captions. It projects both image patch embeddings and natural-language text prompts onto one shared **unit sphere**, meaning every vector is normalized to length `1`.\n\nWhy is the unit sphere so useful for robotics? Because every vector has length `1`, a single dot product computes **cosine similarity**, directly measuring how closely an image patch and an arbitrary text phrase align in direction (`+1` for exact alignment, `0` for unrelated concepts) without retraining a detector head. On the left (or top) $4 \\times 4$ grid right now, selecting the text query \"Sign\" (full label \"Traffic Sign\") lights up the matching spatial cell with `0.85` peak cosine similarity zero-shot. Meanwhile, active DINO centering on the right (or bottom) keeps prototype entropy healthy at `2.93` bits (`17.9%` max probability). Next, you will take the controls to trigger greedy NMS failure, explore Hungarian matching, and reproduce DINOv2 collapse firsthand.",
      callout: "Aligning image patches and text prompts on a shared unit sphere turns any phrase into a zero-shot spatial heatmap.",
      presetPatch: { view: "dino_clip", dinoCentering: true, clipQueryIdx: "2" }
    }
  ],

  steps: [
    {
      id: "step-1",
      title: "Trigger Greedy NMS Failure in Crowded Scenes",
      body: "Let us test the crowded-scene failure from Slide 2 directly on the live detector canvas. On the left (or top) panel, dashed targets `GT1` and `GT2` sit closely packed beneath six overlapping candidate anchor boxes (green kept, red dropped). At the current balanced setting, greedy Non-Maximum Suppression keeps `2/6` boxes cleanly with zero missed ground-truth targets (`NMS Missed = 0`) and zero duplicate detections (`NMS Dups = 0`).\n\nThat balance is fragile because greedy NMS judges each pair of boxes using only one local overlap threshold $\\theta_{\\text{iou}}$, carrying no global count of real objects. Remember that losing a true neighbor here is a post-processing algorithm artifact rather than a missing object in the scene. Tighten the overlap filter using the bottom canvas handle or slider until greedy NMS mistakenly suppresses one of the two real targets (`NMS Missed = 1`). Afterward, try loosening the filter toward the high end to see the opposite failure where extra duplicate boxes survive.",
      tryPrompt: "Tighten the greedy NMS overlap filter in the DETR & NMS view until it mistakenly erases a real neighboring target and drops kept boxes to 1/6.",
      presetPatch: { view: "detr", nmsIouThresh: 0.55, crowdGap: 0.25 },
      visibleControls: ["view", "nmsIouThresh", "crowdGap"],
      focusHandles: ["sim-handle"],
      takeaway: "An aggressive local NMS overlap cutoff deletes valid crowded neighbors whenever two real objects overlap strongly.",
      whyExplanation: "You just triggered recall loss in greedy Non-Maximum Suppression. Sorting candidates by confidence and discarding any box whose Intersection over Union reaches $\\theta_{\\text{iou}}$ assumes high overlap always indicates a duplicate of the same object. When `GT1` and `GT2` stand close together, the best proposal on `GT2` shares enough area with the winning proposal on `GT1` that a tight cutoff deletes it outright, proving why local heuristics break in dense crowds.",
      goal: {
        prompt: "Trigger greedy NMS recall failure (`NMS Missed = 1`) on the crowded pair by making the overlap suppression cutoff too aggressive.",
        hint: "A lower NMS IoU threshold suppresses neighbors even when they overlap moderately. Drag the handle leftward until kept proposals drop from 2/6 to 1/6.",
        check: (sim: LabV1Sim) => sim.view === "detr" && sim.nmsIouThresh <= 0.25,
        progressText: (sim: LabV1Sim) => `NMS IoU = ${sim.nmsIouThresh.toFixed(2)}`
      },
      formalization: {
        label: "Greedy NMS Suppression Rule",
        formula: "\\text{Suppress } b_j \\text{ if } \\text{IoU}(b_i, b_j) \\ge \\theta_{\\text{iou}}",
        citations: ["carion2020detr"]
      },
      microCheck: {
        question: "Two pedestrians walk side by side so their true bounding boxes share `0.42` IoU, and an anchor detector uses greedy NMS with cutoff $\\theta_{\\text{iou}} = 0.35$. What failure occurs?",
        options: [
          "The Hungarian solver splits both pedestrians into four empty background slots.",
          "The higher-scoring pedestrian box suppresses the neighboring pedestrian box as a false duplicate, hurting recall.",
          "Both boxes expand until their IoU equals `1.0` so neither is deleted.",
          "Global self-attention masks out the lower-scoring pedestrian before feature extraction."
        ],
        correctIndex: 1,
        hint: "Compare the true neighbor overlap (`0.42`) against the greedy suppression cutoff (`0.35`).",
        explanation: "Because `0.42 >= 0.35`, greedy NMS treats the second pedestrian's box as a redundant copy of the first and deletes it, causing a missed detection purely from post-processing."
      }
    },
    {
      id: "step-2",
      title: "Compare Exact 1-to-1 Hungarian Assignment",
      body: "In Step 1, a tight local overlap cutoff erased `GT2` while the crowd stayed closely packed. Now shift your attention to the right (or bottom) $4 \\times 4$ bipartite cost matrix pairing DETR queries `Q0` through `Q3` against real targets `G0`, `G1` and two empty background slots (`bg`). Highlighted blue cells trace the exact minimum-cost permutation across all 24 one-to-one assignments, keeping optimal total cost at `-0.99` even when greedy NMS still drops `GT2` on the left (`1/6` kept, `NMS Missed = 1`).\n\nWatch how spatial separation reshapes both panels at once. Increase the physical spacing between the two objects until they sit well apart in the scene. Notice how greedy NMS finally recovers both targets (`2/6` kept) only after the overlap disappears, while the off-diagonal Hungarian cross-pair costs (`Q0` paired with `G1`, and `Q1` paired with `G0`) jump sharply above `2.0`, widening the geometric margin separating the winning assignment from every rival permutation.",
      tryPrompt: "Separate the two ground-truth objects into a well-spaced regime in the DETR & NMS view until greedy NMS recovers both targets and cross-pair Hungarian costs rise sharply.",
      presetPatch: { view: "detr", nmsIouThresh: 0.45, crowdGap: 0.25 },
      bridgePages: [
        {
          id: "bridge-2",
          kicker: "Optimal Assignment",
          title: "From Post-Processing to End-to-End Set Loss",
          body: "Step 1 showed why greedy post-processing cannot solve crowded detection with a single local IoU cutoff: comparing two boxes at a time ignores the global set of objects. **DETR** moves duplicate suppression out of post-processing and directly into training through **bipartite matching**. Think of bipartite matching as assigning each runner in one group to at most one unique lane in another group.\n\nHere the rows are four learned object queries (`Q0` to `Q3`) and the columns are real objects (`G0`, `G1`) plus empty \"no-object\" background slots (`bg`). The **Hungarian algorithm** selects the exact minimum-cost one-to-one permutation combining classification confidence, overlap error ($1 - \\text{IoU}$), and box-corner $L_1$ error. Any extra query forced into a `bg` column learns to predict \"no object\" instead of duplicating a neighbor. The engineering tradeoff is slower training convergence compared to local anchors, though later deformable variants narrow that gap.",
          callout: "Hungarian matching assigns each ground-truth object to at most one unique query directly inside the training loss."
        }
      ],
      visibleControls: ["view", "nmsIouThresh", "crowdGap"],
      focusHandles: ["sim-handle"],
      takeaway: "DETR bipartite matching locks one unique query onto each object across crowded and sparse scenes without hand-tuned NMS rules.",
      whyExplanation: "You just compared local overlap pruning against global bipartite set matching as object spacing changed. Widening the physical gap increases the $L_1$ corner distance and reduces overlap between `Q0` and `G1` (and between `Q1` and `G0`), driving those off-diagonal mismatch costs sharply higher while allowing greedy NMS to recover `GT2`. Crucially, DETR's Hungarian solver already maintained the exact 1-to-1 assignment even back in the tight crowd where NMS failed, because extra queries were forced onto empty `bg` columns.",
      goal: {
        prompt: "Move the scene from a crowded regime to a well-separated regime where off-diagonal cross-pair costs exceed `2.5` and both objects are cleanly detected.",
        hint: "Use the Crowd Gap control to pull dashed targets GT1 and GT2 far apart while watching the off-diagonal (Q0, G1) and (Q1, G0) cells climb.",
        check: (sim: LabV1Sim) => sim.view === "detr" && sim.crowdGap >= 0.7,
        progressText: (sim: LabV1Sim) => `Crowd Gap = ${sim.crowdGap.toFixed(2)}`
      },
      formalization: {
        label: "DETR Hungarian Matching Cost",
        formula: "\\hat{\\sigma} = \\arg\\min_{\\sigma \\in S_N} \\sum_{i=1}^{N} \\mathcal{L}_{\\text{match}}(y_i, \\hat{y}_{\\sigma(i)})",
        citations: ["carion2020detr"]
      },
      microCheck: {
        question: "In DETR with $N = 100$ queries and only $2$ real objects in an image, what stops two high-confidence queries from both predicting the same car?",
        options: [
          "A post-processing NMS filter deletes the second query after the decoder finishes.",
          "One-to-one Hungarian matching pairs each car with exactly one query and matches the remaining 98 queries to empty no-object slots during training.",
          "Self-attention averages all 100 queries into a single pooled bounding box.",
          "The backbone freezes 98 queries whenever fewer than three objects appear."
        ],
        correctIndex: 1,
        hint: "Think about what happens to any extra query once each ground-truth object has been matched one-to-one.",
        explanation: "Because Hungarian matching enforces a strict bijection, only one query can claim each real object; any second query sitting on the same car gets matched to an empty background slot and penalized by the training loss."
      }
    },
    {
      id: "step-3",
      title: "Observe DINOv2 Collapse and CLIP Grounding",
      body: "Steps 1 and 2 supervised object boxes with ground-truth labels. Now switch into the **DINO & CLIP** view to explore label-free vision representations and open-vocabulary text grounding. On the left (or top), the purple $4 \\times 4$ heatmap scores cosine similarity between each image patch and the \"Vehicle\" text query (peak `0.87`). On the right (or bottom), **DINOv2** self-distillation starts in a healthy regime with Shannon entropy at `2.93` out of `3.00` bits and balanced prototype bars `P1` through `P8` (`17.9%` max probability).\n\nRemember that prototype collapse is a training-objective artifact driven by unchecked positive feedback when low-temperature sharpening acts alone. Induce degenerate one-hot teacher collapse in this view so entropy plunges to `0.00` bits and a single prototype absorbs `100.0%` of the probability mass. While exploring, also switch the text query between Road, Vehicle, and Sign, or slide the teacher temperature handle to watch sharpening reshape the bars.",
      tryPrompt: "In the DINO & CLIP view, trigger self-distillation prototype collapse so teacher entropy drops to 0.00 bits and one prototype swallows 100% of the probability mass.",
      presetPatch: { view: "dino_clip", dinoCentering: true, dinoTeacherTemp: 0.04, clipQueryIdx: "1" },
      bridgePages: [
        {
          id: "bridge-3",
          kicker: "Self-Supervised Stability",
          title: "Preventing Collapse Without Negative Pairs",
          body: "Steps 1 and 2 depended on labeled ground-truth boxes to teach a detector what objects look like. Self-distillation methods like **DINOv2** remove both human labels and contrastive negative pairs, training a student network to predict the same prototype distribution as an exponential moving average (EMA) teacher viewing another crop of the same image.\n\nPositive-only agreement hides a dangerous shortcut: both networks can achieve zero loss by mapping every image in the world to one identical constant vector. DINOv2 defeats this trap by balancing two opposing forces. **Sharpening** divides teacher logits by a small temperature $\\tau_t$ to keep predictions crisp instead of flat uniform noise, while **centering** subtracts a running batch-mean vector $c$ so no single prototype can dominate every image. Next, you will turn off that safeguard and watch collapse unfold.",
          callout: "Centering prevents constant-output collapse while low-temperature sharpening prevents flat uniform collapse."
        }
      ],
      visibleControls: ["view", "dinoCentering", "dinoTeacherTemp", "clipQueryIdx"],
      focusHandles: ["sim-handle"],
      takeaway: "Subtracting the running EMA mean logit preserves prototype entropy and prevents trivial one-hot collapse in self-distillation.",
      whyExplanation: "You just triggered positive-feedback collapse in teacher-student self-distillation. Dividing raw teacher logits by a small temperature $\\tau_t$ amplifies tiny numerical leads before softmax. Without subtracting the batch-averaged EMA center vector $c$, whichever prototype starts slightly higher receives stronger gradients every iteration, snowballing until bar `P1` captures `100.0%` mass and teacher entropy collapses to `0.00` bits.",
      goal: {
        prompt: "Trigger degenerate prototype collapse (`0.00` bits entropy, `100%` max probability) in the DINO & CLIP view.",
        hint: "Look at the toggle that subtracts the EMA running mean from teacher logits before softmax, and disable that anti-collapse safeguard.",
        check: (sim: LabV1Sim) => sim.view === "dino_clip" && sim.dinoCentering === false,
        progressText: (sim: LabV1Sim) => `Centering = ${sim.dinoCentering ? "ON" : "OFF"}`
      },
      formalization: {
        label: "EMA Center Update",
        formula: "c \\leftarrow m c + (1 - m) \\frac{1}{B} \\sum_{i=1}^{B} g_t(x_i)",
        citations: ["oquab2024dinov2"]
      },
      microCheck: {
        question: "In DINOv2 self-distillation, what happens if you keep centering ON but raise the teacher temperature $\\tau_t$ very high instead of sharpening?",
        options: [
          "The teacher collapses onto a single one-hot prototype with `0.00` bits of entropy.",
          "Teacher probabilities flatten toward a uniform distribution across all prototypes, giving weak, uninformative learning targets.",
          "CLIP text embeddings lose unit normalization and diverge to infinity.",
          "The student automatically switches to Hungarian bipartite matching."
        ],
        correctIndex: 1,
        hint: "Think about what $\\text{softmax}((z - c)/\\tau_t)$ approaches as $\\tau_t$ grows large.",
        explanation: "Centering prevents one-hot collapse, whereas low-temperature sharpening prevents uniform collapse. Raising $\\tau_t$ too high flattens $(z - c)/\\tau_t$ near zero so every prototype gets nearly equal probability, removing decisive semantic signal."
      }
    }
  ],

  masteryQuiz: [
    {
      id: "q1",
      title: "ViT Global Context",
      question: "A perception engineer replaces a shallow 3-layer convolutional stem with a Vision Transformer (ViT) on a street camera. Why can ViT relate a traffic light at the top of the frame to a crosswalk at the bottom in layer one?",
      options: [
        "ViT replaces positional encodings with recurrent memory cells that scan from bottom to top.",
        "ViT splits the image into patch tokens and runs global self-attention across all token pairs from the first block.",
        "ViT applies 1x1 convolutions that automatically double the camera field of view.",
        "ViT removes nonlinear activations so distant pixels average linearly across the image."
      ],
      correctIndex: 1,
      hint: "Consider the receptive field of standard multi-head self-attention over patch tokens.",
      explanation: "Because ViT flattens non-overlapping patches into a sequence of tokens and computes pairwise self-attention among all tokens immediately, every spatial region has a full-image receptive field starting in layer one."
    },
    {
      id: "q2",
      title: "DETR Set Prediction",
      question: "Why does DETR require padding the ground-truth object list with empty no-object (`bg`) slots before solving Hungarian bipartite matching?",
      options: [
        "To lower the image resolution so self-attention runs in linear time.",
        "To let greedy NMS run on background slots after decoding finishes.",
        "To make the assignment square so leftover queries beyond the true object count match background and learn to suppress duplicate boxes.",
        "To guarantee every bounding box has an aspect ratio of `1.0`."
      ],
      correctIndex: 2,
      hint: "DETR predicts a fixed number $N$ of queries, whereas images contain fewer than $N$ real objects.",
      explanation: "Padding the targets up to size $N$ with empty `bg` slots enables a strict 1-to-1 bijection between all $N$ queries and targets, forcing surplus queries to predict no-object rather than duplicating a detected target."
    },
    {
      id: "q3",
      title: "DINOv2 Centering vs Sharpening",
      question: "During self-distillation without negative pairs, a DINOv2 run suddenly hits `0.00` bits of teacher entropy with `100%` mass on prototype `P1`. Which failure mechanism explains this symptom?",
      options: [
        "Missing or broken EMA logit centering allowed sharpening feedback to amplify one dominant prototype on every image.",
        "The teacher temperature was set too high, flattening all prototypes into a uniform distribution.",
        "The Hungarian cost matrix failed to match query `Q0` to ground truth `G0`.",
        "The camera lens introduced radial distortion across the $4 \\times 4$ patch grid."
      ],
      correctIndex: 0,
      hint: "Distinguish one-hot constant collapse (zero entropy) from uniform collapse (maximum entropy).",
      explanation: "Without subtracting the running EMA batch mean $c$, low-temperature sharpening compounds any tiny initial advantage on one prototype until every image maps to the same one-hot vector (`0.00` bits entropy)."
    },
    {
      id: "q4",
      title: "CLIP Open-Vocabulary Grounding",
      question: "A warehouse robot needs to localize a brand-new tool described only by a text prompt, without collecting bounding-box labels first. Why can CLIP generate a spatial heatmap over image patches zero-shot?",
      options: [
        "CLIP runs exhaustive greedy NMS across every word in a fixed dictionary.",
        "CLIP converts text strings into pixel intensities and subtracts them from the image.",
        "CLIP trains a separate bounding-box regression head for every possible English noun.",
        "CLIP embeds image patches and arbitrary text prompts onto a shared unit sphere where dot-product cosine similarity scores alignment directly."
      ],
      correctIndex: 3,
      hint: "Recall how contrastive vision-language pretraining aligns visual and textual representations geometrically.",
      explanation: "Because CLIP normalizes both visual patch features and text prompt features onto one shared unit sphere, taking their dot product yields cosine similarity for any novel phrase zero-shot."
    },
    {
      id: "q5",
      title: "Greedy NMS Tradeoff in Crowds",
      question: "An engineer lowers a detector's greedy NMS IoU cutoff from `0.55` to `0.25` to eliminate duplicate ghost boxes around solo cars, but pedestrian recall in dense crowds immediately drops. Why?",
      options: [
        "Lowering the IoU cutoff causes the ViT backbone to drop positional encodings.",
        "Real overlapping pedestrians now exceed the strict `0.25` cutoff against higher-scoring neighbors, so NMS deletes valid people as duplicates.",
        "A lower IoU cutoff increases the number of kept proposals until every box duplicates itself.",
        "Lowering the IoU cutoff forces the model to disable teacher centering during inference."
      ],
      correctIndex: 1,
      hint: "Think about what `IoU >= 0.25` does when two distinct people stand partially in front of one another.",
      explanation: "Greedy NMS cannot distinguish a duplicate guess on one person from a real second person standing nearby. Setting the cutoff to `0.25` deletes any neighbor sharing at least `25%` overlap with a higher-scoring detection."
    }
  ],

  diveDeeper: [
    {
      id: "dd-intro-1",
      slideId: "intro-1",
      title: "Vision Transformer Patch Tokenization and Quadratic Scaling",
      category: "architecture",
      markdown: "Dosovitskiy et al. (2021) replace convolutional inductive bias with linear patch projections of size $P \\times P$, converting an $H \\times W \\times C$ image into $N = HW/P^2$ tokens plus a learnable class token and positional embeddings $E_{\\text{pos}}$. Every transformer block runs global multi-head self-attention at $O(N^2 d)$ compute, giving a full-image receptive field in layer one. In robotics systems, patch size $P$ directly trades spatial localization accuracy against token latency: halving $P$ quadruples $N$ and increases attention FLOPs by $16\\times$.",
      formula: "N = \\frac{H W}{P^2}, \\qquad z_0 = [x_{\\text{cls}};\\, x_p^1 E;\\, \\dots;\\, x_p^N E] + E_{\\text{pos}}",
      citations: ["dosovitskiy2021vit", "vaswani2017attention"]
    },
    {
      id: "dd-intro-2",
      slideId: "intro-2",
      title: "Greedy NMS Complexity and Crowded-Scene Recall Collapse",
      category: "systems",
      markdown: "Classical anchor detectors output $M$ redundant candidate boxes per frame, sort them by confidence in $O(M \\log M)$ time, and greedily discard every lower-scoring box $b_j$ with $\\text{IoU}(b_i, b_j) \\ge \\theta_{\\text{iou}}$. Because IoU measures purely geometric overlap without knowing scene cardinality, two distinct objects whose ground-truth overlap exceeds $\\theta_{\\text{iou}}$ cannot both survive hard NMS. Soft-NMS decays scores smoothly instead of zeroing them, yet still requires hand-tuned thresholds per domain.",
      formula: "\\text{IoU}(b_i, b_j) = \\frac{\\text{Area}(b_i \\cap b_j)}{\\text{Area}(b_i \\cup b_j)}, \\qquad s_j \\leftarrow 0 \\text{ if } \\text{IoU}(b_i, b_j) \\ge \\theta_{\\text{iou}}",
      citations: ["carion2020detr"]
    },
    {
      id: "dd-intro-3",
      slideId: "intro-3",
      title: "Hungarian Bipartite Matching and GIoU + L1 Set Loss",
      category: "theory",
      markdown: "Carion et al. (2020) formulate object detection as finding the optimal permutation $\\hat{\\sigma} \\in S_N$ minimizing the total pairwise matching cost between $N$ predicted queries and ground-truth targets padded with $\\varnothing$ (no-object) slots. Each non-empty pair sums negative class probability, scale-invariant Generalized IoU ($1 - \\text{GIoU}$), and normalized box-corner $L_1$ error. Solving the linear assignment problem via the Hungarian algorithm takes $O(N^3)$ time per image on CPU during training, while adding zero runtime overhead at inference.",
      formula: "\\mathcal{L}_{\\text{match}}(y_i, \\hat{y}_{\\sigma(i)}) = -\\hat{p}_{\\sigma(i)}(c_i) + \\lambda_{\\text{iou}}(1 - \\text{GIoU}(b_i, \\hat{b}_{\\sigma(i)})) + \\lambda_{L_1}\\|b_i - \\hat{b}_{\\sigma(i)}\\|_1",
      citations: ["carion2020detr", "mena2018sinkhorn"]
    },
    {
      id: "dd-intro-4",
      slideId: "intro-4",
      title: "DINOv2 Self-Distillation: Balancing Centering and Sharpening",
      category: "theory",
      markdown: "In DINO and DINOv2 (Oquab et al., 2024), a student encoder matches the $K$-prototype distribution of an EMA teacher across global and local augmented crops by minimizing cross-entropy $H(P_t(x), P_s(x'))$. Centering shifts teacher logits by an EMA batch mean $c$, pushing the marginal distribution toward uniform to stop one-hot collapse, while sharpening divides by low temperature $\\tau_t \\ll \\tau_s$, pushing each sample toward low entropy to stop uniform collapse. DINOv2 further pairs Sinkhorn-Knopp normalization with KoLeo regularization to spread features evenly on the hypersphere.",
      formula: "P_t(x)^{(k)} = \\frac{\\exp\\!\\left((g_t(x)^{(k)} - c^{(k)})/\\tau_t\\right)}{\\sum_{j=1}^{K} \\exp\\!\\left((g_t(x)^{(j)} - c^{(j)})/\\tau_t\\right)}",
      citations: ["oquab2024dinov2", "bardes2022vicreg"]
    },
    {
      id: "dd-intro-5",
      slideId: "intro-5",
      title: "CLIP Symmetric InfoNCE Alignment and Dense Patch Grounding",
      category: "architecture",
      markdown: "Radford et al. (2021) train dual image and text encoders by maximizing cosine similarity for matched pairs while contrasting against all $B - 1$ mismatched pairs in a batch using symmetric InfoNCE loss with a learned logit scale $\\exp(\\tau)$. Because both projections are $L_2$-normalized onto the unit sphere $S^{d-1}$, computing the inner product between every spatial ViT patch token and any novel text prompt embedding yields zero-shot open-vocabulary localization heatmaps without box-level supervision.",
      formula: "s(v_p, t_q) = \\frac{v_p^{\\top} t_q}{\\|v_p\\|_2 \\, \\|t_q\\|_2} \\in [-1, 1]",
      citations: ["radford2021clip"]
    },
    {
      id: "dd-step-1",
      slideId: "step-1",
      title: "Precision-Recall Sensitivity to the NMS Overlap Threshold",
      category: "systems",
      markdown: "Evaluating an anchor detector across crowded scenes reveals an irreducible precision-recall pinch driven by $\\theta_{\\text{iou}}$. Tight thresholds ($\\theta_{\\text{iou}} \\le 0.30$) suppress false duplicates around isolated objects at the cost of deleting true occluded neighbors whenever pairwise ground-truth overlap reaches $\\theta_{\\text{iou}}$. Loose thresholds ($\\theta_{\\text{iou}} \\ge 0.70$) preserve crowded recall but allow misaligned anchors around a single object to survive, inflating false positives and degrading downstream multi-object tracker association.",
      formula: "\\text{Recall}(\\theta_{\\text{iou}}) = \\frac{\\text{TP}(\\theta_{\\text{iou}})}{\\text{TP}(\\theta_{\\text{iou}}) + \\text{FN}(\\theta_{\\text{iou}})}",
      citations: ["carion2020detr"]
    },
    {
      id: "dd-bridge-2",
      slideId: "bridge-2",
      title: "Why DETR Decoder Self-Attention Acts as Learned Duplicate Removal",
      category: "architecture",
      markdown: "Inside each DETR decoder layer, object queries first attend to one another via multi-head self-attention before cross-attending to visual image tokens. Because the Hungarian loss backpropagates a severe penalty whenever two queries converge onto the same object, query-to-query self-attention learns to inhibit overlapping predictions dynamically based on both spatial geometry and semantic appearance. Replacing hard-coded IoU rules with learned query competition enables truly end-to-end differentiable detection.",
      formula: "\\hat{y} = \\text{FFN}\\!\\left(\\text{CrossAttn}\\!\\left(\\text{SelfAttn}(Q),\\, K_{\\text{img}},\\, V_{\\text{img}}\\right)\\right)",
      citations: ["carion2020detr", "vaswani2017attention"]
    },
    {
      id: "dd-step-2",
      slideId: "step-2",
      title: "Assignment Margin and Slow Convergence in Set Prediction",
      category: "theory",
      markdown: "When two ground-truth objects stand far apart, cross-pair matching entries $\\mathcal{L}_{\\text{match}}(y_0, \\hat{y}_1)$ grow large because $L_1$ center error rises and IoU drops to zero, creating a wide margin between the optimal permutation $\\hat{\\sigma}$ and runner-up pairings. Early in DETR training, however, unspecialized queries overlap closely and flip assignments across epochs, causing noisy gradients and slow convergence. Modern successors such as Deformable DETR and DN-DETR stabilize matching using reference points and denoising queries.",
      formula: "\\Delta_{\\text{margin}} = \\min_{\\sigma \\neq \\hat{\\sigma}} \\sum_{i=1}^{N} \\mathcal{L}_{\\text{match}}(y_i, \\hat{y}_{\\sigma(i)}) - \\sum_{i=1}^{N} \\mathcal{L}_{\\text{match}}(y_i, \\hat{y}_{\\hat{\\sigma}(i)})",
      citations: ["carion2020detr"]
    },
    {
      id: "dd-bridge-3",
      slideId: "bridge-3",
      title: "Stop-Gradient, EMA Momentum, and Collapse Dynamics",
      category: "theory",
      markdown: "Self-distillation forbids gradient flow through the teacher branch (`stopgrad`) and updates teacher weights via exponential moving average $\\theta_t \\leftarrow \\lambda \\theta_t + (1 - \\lambda)\\theta_s$ with momentum $\\lambda$ annealing from `0.996` toward `1.0`. This slow Polyak averaging acts like model ensembling across training history, giving the student a slightly better target at every step. Still, stop-gradient alone cannot prevent a constant bias in the teacher head from snow-balling without explicit centering or Sinkhorn balancing.",
      formula: "\\theta_t \\leftarrow \\lambda \\theta_t + (1 - \\lambda)\\theta_s, \\qquad \\mathcal{L}_{\\text{DINO}} = -\\sum_{k=1}^{K} P_t(x)^{(k)} \\log P_s(x')^{(k)}",
      citations: ["oquab2024dinov2"]
    },
    {
      id: "dd-step-3",
      slideId: "step-3",
      title: "Temperature Sharpening, Entropy Monitoring, and Open-Vocab Pipelines",
      category: "systems",
      markdown: "In production self-supervised pretraining, engineers monitor teacher Shannon entropy $H(P_t) = -\\sum_k P_t^{(k)} \\log_2 P_t^{(k)}$ continuously as an early warning signal: a sudden drop toward `0` signals mode collapse onto a single prototype, while saturation near $\\log_2 K$ signals uniform collapse. Combining frozen dense DINOv2 spatial descriptors with CLIP vision-language alignment powers modern open-vocabulary robotics pipelines that segment and localize arbitrary objects specified by natural-language commands.",
      formula: "H(P_t) = -\\sum_{k=1}^{K} P_t^{(k)} \\log_2 P_t^{(k)} \\in [0, \\log_2 K]",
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
