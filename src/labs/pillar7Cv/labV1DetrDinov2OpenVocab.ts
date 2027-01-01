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
      id: "intro-0-overview",
      kicker: "Big Picture",
      title: "Overview: DETR, DINOv2 & CLIP",
      body: "Imagine a delivery robot rolling down an unfamiliar street and spotting a bright orange detour cone it was never trained to label. In this lab, you will explore how Vision Transformers link distant scene cues in one hop, why crowded objects break greedy box pruning, how **DETR** solves detection via 1-to-1 matching, and how **DINOv2** and **CLIP** learn open-world vision without manual boxes.",
      callout: "Explore Vision Transformers, Hungarian object set matching, DINOv2 self-distillation centering, and open-vocabulary CLIP patch grounding.",
      camera: { scale: 1.03 }
    },
    {
      id: "intro-1",
      kicker: "Vision Transformers",
      title: "Patch Embeddings and Global Self-Attention",
      body: "Convolutional networks inspect tiny local windows first and must stack many layers to connect opposite sides of a street. A **Vision Transformer (ViT)** takes a direct route: it slices an $H \\times W \\times C$ image into $N = HW/P^2$ non-overlapping $P \\times P$ tiles called patches. Each patch $x_p^i$ is projected into a token vector by matrix $E$, paired with a summary class token $x_{\\text{cls}}$ and location tags $E_{\\text{pos}}$: $z_0 = [x_{\\text{cls}};\\, x_p^1 E;\\, \\dots;\\, x_p^N E] + E_{\\text{pos}}$. Global self-attention ([Lab L.1](#lab=transformer-attention-rope-gqa-modern-decoder)) then compares every patch to every other patch in layer one at $O(N^2 d)$ cost. Quick gut check: halving patch size $P$ quadruples token count $N$ and multiplies attention cost by `16x`.\n\nOn the left panel, the purple $4 \\times 4$ patch grid shows cosine similarity against \"Road\", peaking at `0.97` along the top rows. On the right panel, eight purple prototype bars (`P1` to `P8`) track self-supervised **DINOv2** teacher probabilities at `2.93` out of `3.00` bits (`17.9%` peak). Next, we see how detectors draw crisp boxes without erasing neighbors in a crowd.",
      callout: "ViT converts $P \\times P$ image patches into $N = HW/P^2$ tokens so global self-attention links distant scene cues in layer one.",
      presetPatch: { view: "dino_clip", dinoCentering: true, dinoTeacherTemp: 0.04, clipQueryIdx: "0" }
    },
    {
      id: "intro-2",
      kicker: "Set Prediction",
      title: "Why Crowded Scenes Break Greedy NMS",
      body: "Slide 1 showed how Vision Transformers build global scene features, yet a street robot still needs exact bounding boxes around each nearby pedestrian or car. Classical anchor-based detectors propose dozens of overlapping candidate boxes $b_i$ with confidence scores $s_i$, then try to clean up duplicates afterward.\n\nHow do you measure whether two boxes overlap? Divide their shared area by their combined area: $\\text{IoU}(b_i, b_j) = |b_i \\cap b_j| / |b_i \\cup b_j| \\in [0, 1]$, called **Intersection over Union**. Quick gut check: `0` means two boxes do not touch at all, while `1` means they match pixel for pixel. The naive cleanup rule, **Greedy Non-Maximum Suppression (NMS)**, keeps the highest-scoring box $b_i$ and deletes every lower-scoring box $b_j$ whenever $\\text{IoU}(b_i, b_j) \\ge \\theta_{\\text{iou}}$ for a fixed cutoff $\\theta_{\\text{iou}}$.\n\nLook at the left panel: dashed blue `GT1` and dashed purple `GT2` mark two closely spaced targets under six proposals (green kept, red dropped). With a strict cutoff on this tight crowd, greedy NMS keeps only `1/6` proposals and erases `GT2` (`NMS Missed = 1`). That missing target is a **post-processing algorithm artifact**, not a blind camera: raising $\\theta_{\\text{iou}}$ rescues `GT2` at first, yet raising it further lets duplicate ghost boxes slip through (`NMS Dups = 2`). Next, we see how DETR removes this brittle cutoff altogether.",
      callout: "A single pairwise cutoff $\\text{IoU}(b_i, b_j) \\ge \\theta_{\\text{iou}}$ forces an irreducible tradeoff between missing crowded neighbors and keeping duplicate boxes.",
      presetPatch: { view: "detr", nmsIouThresh: 0.25, crowdGap: 0.2 }
    },
    {
      id: "intro-3",
      kicker: "Bipartite Matching",
      title: "DETR Pairs Queries 1-to-1 via Hungarian Cost",
      body: "Slide 2 showed why local greedy pruning breaks in dense crowds: comparing two boxes at a time never tells you how many real objects exist in the scene. **DETR (DEtection TRansformer)** removes both hand-crafted anchors and NMS by reframing detection as **set prediction**.\n\nThink of assigning $N = 4$ searchlight slots (called learned **object queries**) directly to $N = 4$ targets (the real objects plus empty `bg` background slots) so every slot claims at most one target. During training, the **Hungarian algorithm** searches all $N!$ one-to-one pairings $\\sigma \\in S_N$ to find the minimum-cost bijection: $\\hat{\\sigma} = \\arg\\min_{\\sigma \\in S_N} \\sum_{i=1}^{N} \\mathcal{L}_{\\text{match}}(y_i, \\hat{y}_{\\sigma(i)})$. Each pair cost $\\mathcal{L}_{\\text{match}}$ sums negative class probability, $1 - \\text{IoU}$ overlap error, and box-corner $L_1$ distance ([Lab D.6](#lab=sinkhorn-birkhoff-ot-permutations)).\n\nOn the right $4 \\times 4$ matrix (`Q0` to `Q3` vs `G0`, `G1`, `bg`, `bg`), highlighted blue cells mark the optimal 1-to-1 pairing (`-0.99` total cost). Surplus queries get pushed onto `bg` columns directly inside the loss, at the tradeoff of slower training convergence than local anchors. Next, we learn visual features without human box labels.",
      callout: "Exact 1-to-1 Hungarian matching over $S_N$ forces surplus queries onto empty background slots inside the training loss.",
      presetPatch: { view: "detr", nmsIouThresh: 0.55, crowdGap: 0.35 }
    },
    {
      id: "intro-4",
      kicker: "Self-Distillation",
      title: "DINOv2 Centering Prevents Collapse",
      body: "Slides 2 and 3 relied on human-drawn bounding boxes, which are expensive to collect at scale. **DINOv2** learns rich visual features from raw unlabeled photos via **self-distillation**. A student network looks at one crop of a photo and tries to match the $K = 8$ prototype probabilities of a slow-moving **exponential moving average (EMA) teacher** viewing another crop.\n\nThe teacher converts raw scores $g_t(x)$ into sharp probabilities via $P_t(x)^{(k)} = \\text{softmax}((g_t(x) - c)/\\tau_t)^{(k)}$. Here small **temperature** $\\tau_t$ sharpens peaks, while a running batch average $c \\leftarrow m c + (1 - m)\\frac{1}{B}\\sum_{i=1}^B g_t(x_i)$ keeps every prototype centered around zero. Quick gut check: without subtracting $c$, small $\\tau_t$ magnifies any tiny initial logit bias until one prototype swallows `100%` of every image!\n\nThat degenerate shortcut is a **training-objective artifact** called **prototype collapse**. On the right panel with centering OFF beside the \"Vehicle\" grid (`0.87` max), red bar `P1` takes `100.0%` mass and entropy crashes to `0.00` bits. Subtracting $c$ restores balanced `2.93`-bit targets across `P1` to `P8`. Next, we connect visual patches to open-ended text.",
      callout: "Centering teacher logits by the EMA mean $c$ stops one-hot collapse while low temperature $\\tau_t$ prevents flat uniform targets.",
      presetPatch: { view: "dino_clip", dinoCentering: false, clipQueryIdx: "1" }
    },
    {
      id: "intro-5",
      kicker: "Open Vocabulary",
      title: "CLIP Cosine Grounding Over Patch Grids",
      body: "Slide 4 showed how DINOv2 learns label-free visual prototypes, yet self-supervised clusters still have no human names like \"traffic sign\" or \"detour cone\". **CLIP** bridges vision and language using symmetric contrastive InfoNCE training ([Lab M.8](#lab=contrastive-infonce-adversarial-pgd)) over millions of paired images and captions.\n\nBoth image patch vectors $v_p$ and text prompt vectors $t_q$ are normalized onto one shared **unit sphere**. Comparing any image patch against any phrase reduces to a single angle score called **cosine similarity**: $s(v_p, t_q) = (v_p^{\\top} t_q) / (\\|v_p\\|_2\\,\\|t_q\\|_2) \\in [-1, 1]$. Quick gut check: `+1` means both vectors point in the exact same direction, `0` means unrelated perpendicular concepts, and `-1` means opposite directions.\n\nWhy does this matter for open-world robotics? Any novel phrase embeds onto that same sphere without retraining a fixed classifier head, producing a zero-shot spatial heatmap across all patches. On the left $4 \\times 4$ grid, querying \"Sign\" (\"Traffic Sign\") lights up the matching patch at `0.85` peak cosine similarity, while active centering on the right holds DINOv2 entropy at `2.93` bits (`17.9%` peak). Next, you will put greedy NMS, Hungarian matching, and self-distillation collapse to the test directly.",
      callout: "Normalizing patch vectors $v_p$ and text prompts $t_q$ onto one unit sphere turns cosine dot products into zero-shot heatmaps.",
      presetPatch: { view: "dino_clip", dinoCentering: true, clipQueryIdx: "2" }
    }
  ],

  steps: [
    {
      id: "step-1",
      title: "Falsify Safe Greedy NMS Pruning in a Crowd",
      body: "Slide 2 showed that greedy Non-Maximum Suppression filters boxes using one local overlap threshold $\\theta_{\\text{iou}}$, carrying no global count of true targets. On the left panel right now, dashed ground-truth targets `GT1` and `GT2` sit closely packed beneath six candidate proposals (green kept, red dropped). At the baseline cutoff (`0.55`), greedy NMS keeps `2/6` boxes cleanly with `NMS Missed = 0` and `NMS Dups = 0`.\n\nAn engineer sees that clean baseline and claims that because both `GT1` (`0.94`) and `GT2` (`0.91`) have high confidence scores, making duplicate pruning stricter will only eliminate ghost boxes and can never erase a real target. Put that claim to the test on this crowded pair and see whether greedy NMS drops a true object purely as a post-processing artifact.",
      tryPrompt: "Falsify the engineer's claim on the crowded pair in the DETR & NMS view by finding a suppression regime where greedy NMS erases a real target (`NMS Missed = 1`).",
      presetPatch: { view: "detr", nmsIouThresh: 0.55, crowdGap: 0.25 },
      visibleControls: ["view", "nmsIouThresh", "crowdGap"],
      focusHandles: ["sim-handle"],
      takeaway: "An aggressive local NMS overlap cutoff deletes valid crowded neighbors whenever two distinct objects share overlap above $\\theta_{\\text{iou}}$.",
      whyExplanation: "You just refuted the safe-pruning claim and triggered recall collapse in greedy NMS. Because NMS sorts proposals by score and discards every lower-scoring box $b_j$ with $\\text{IoU}(b_i, b_j) \\ge \\theta_{\\text{iou}}$, it cannot tell a duplicate guess on `GT1` from a distinct box on `GT2`. Once $\\theta_{\\text{iou}} \\le 0.25$, the `0.94` winning proposal on `GT1` overlaps the `0.91` proposal on `GT2` above the cutoff and deletes it outright (`1/6` kept, `NMS Missed = 1`). The tradeoff runs both ways: loosening $\\theta_{\\text{iou}}$ far upward rescues crowded recall but admits duplicate ghosts (`NMS Dups > 0`).",
      goal: {
        prompt: "Falsify the safe-pruning claim on the crowded pair by triggering greedy NMS recall loss (`NMS Missed = 1`).",
        hint: "When `GT1` (`0.94`) and `GT2` (`0.91`) sit closely packed, what happens to the `0.91` box once the pairwise suppression cutoff $\\theta_{\\text{iou}}$ drops below their shared IoU?",
        check: (sim: LabV1Sim) => sim.view === "detr" && sim.nmsIouThresh <= 0.25,
        progressText: (sim: LabV1Sim) => `NMS IoU = ${sim.nmsIouThresh.toFixed(2)}`
      },
      formalization: {
        label: "Greedy NMS Suppression Rule",
        formula: "\\text{Suppress } b_j \\text{ if } \\text{IoU}(b_i, b_j) \\ge \\theta_{\\text{iou}}",
        citations: ["carion2020detr"]
      },
      microCheck: {
        question: "Two pedestrians stand partially overlapping so their best predicted boxes have scores `0.93` and `0.89` with pairwise $\\text{IoU} = 0.42$. A teammate insists lowering greedy NMS $\\theta_{\\text{iou}}$ from `0.50` to `0.35` is harmless because both scores exceed `0.85`. What is the flaw in their reasoning?",
        options: [
          "Lowering $\\theta_{\\text{iou}}$ only removes boxes whose confidence score falls below `0.35`, so both pedestrians survive.",
          "Greedy NMS checks only pairwise $\\text{IoU}(b_i, b_j) \\ge \\theta_{\\text{iou}}$ once a box ranks second; since `0.42 >= 0.35`, the `0.93` box deletes the `0.89` pedestrian regardless of its high confidence.",
          "Lowering $\\theta_{\\text{iou}}$ forces NMS to merge the two overlapping boxes into one averaged box covering both people.",
          "At $\\theta_{\\text{iou}} = 0.35$, greedy NMS suppresses both boxes whenever their scores differ by less than `0.10`."
        ],
        correctIndex: 1,
        hint: "In hard greedy NMS, does the lower-scoring box's confidence (`0.89`) protect it once its IoU with a higher-scoring kept box exceeds $\\theta_{\\text{iou}}$?",
        explanation: "Confidence only sets the processing order in hard greedy NMS. Once the `0.93` box is kept, any lower-scoring box with $\\text{IoU} \\ge 0.35$ is unconditionally discarded, so the `0.89` pedestrian vanishes purely due to post-processing."
      }
    },
    {
      id: "step-2",
      title: "Test Hungarian Assignment Margin Across Spacing",
      body: "In Step 1, greedy NMS broke down whenever two real targets overlapped heavily. Now focus on the right $4 \\times 4$ bipartite cost matrix pairing DETR queries `Q0` through `Q3` against real targets `G0`, `G1` and two empty background slots (`bg`). Highlighted blue cells trace the exact minimum-cost 1-to-1 permutation (`-0.99` total cost), even at this tight starting spacing where greedy NMS still erases `GT2` (`NMS Missed = 1`).\n\nA colleague inspects the moderate off-diagonal cross-pair costs (`Q0` paired with `G1`, and `Q1` paired with `G0`) and argues that DETR's bipartite assignment margin stays tight and nearly unchanged even when the two objects stand far apart. Test how scene geometry changes both greedy NMS recall and the off-diagonal Hungarian mismatch costs.",
      tryPrompt: "Test the colleague's claim in the DETR & NMS view by finding a well-separated scene regime where both targets survive greedy NMS and off-diagonal cross-pair Hungarian costs exceed `2.5`.",
      presetPatch: { view: "detr", nmsIouThresh: 0.45, crowdGap: 0.25 },
      bridgePages: [
        {
          id: "bridge-2",
          kicker: "Optimal Assignment",
          title: "From Post-Processing to End-to-End Set Loss",
          body: "Step 1 exposed why a local pairwise cutoff cannot separate crowded neighbors from duplicate predictions: comparing two boxes at a time ignores the global object set. **DETR** moves duplicate suppression out of post-processing and into training through **bipartite matching**, pairing $N$ learned object queries (`Q0` through `Q3`) 1-to-1 against real targets (`G0`, `G1`) padded with empty no-object (`bg`) slots.\n\nThe **Hungarian algorithm** selects the minimum-cost permutation $\\hat{\\sigma} = \\arg\\min_{\\sigma \\in S_N} \\sum_i \\mathcal{L}_{\\text{match}}(y_i, \\hat{y}_{\\sigma(i)})$, combining negative class probability, $1 - \\text{IoU}$ overlap penalty, and box-corner $L_1$ error. Any surplus query forced onto a `bg` column learns to output no-object rather than duplicating a neighbor, at the cost of slower training convergence than local anchor heads. Next, you will test how target spacing reshapes both greedy NMS recall and the Hungarian assignment margin.",
          callout: "Hungarian matching assigns each ground-truth object to at most one unique query directly inside the training loss."
        }
      ],
      visibleControls: ["view", "nmsIouThresh", "crowdGap"],
      focusHandles: ["sim-handle"],
      takeaway: "DETR bipartite matching preserves exact 1-to-1 assignments in tight crowds while wider spacing inflates off-diagonal mismatch costs and assignment margin.",
      whyExplanation: "You just refuted the constant-margin claim and contrasted local NMS against global bipartite matching. Separating `GT1` and `GT2` drives cross-object IoU to zero and grows the normalized corner $L_1$ distance $\|b_i - \hat{b}_j\|_1$, pushing off-diagonal `(Q0, G1)` and `(Q1, G0)` costs past `2.5` and widening the margin over runner-up permutations while finally allowing greedy NMS to keep both boxes (`2/6`). Crucially, DETR's Hungarian solver already locked the exact 1-to-1 pairing even back in the tight crowd where NMS missed `GT2`, because surplus queries were forced onto `bg` columns. The tradeoff is that in very early training, overlapping unspecialized queries have tiny margins and can flip assignments across epochs, slowing convergence.",
      goal: {
        prompt: "Reach a well-separated scene regime where both targets survive greedy NMS and off-diagonal cross-pair Hungarian costs exceed `2.5`.",
        hint: "In $\\mathcal{L}_{\\text{match}} = -\\hat{p}(c) + 2(1 - \\text{IoU}) + 1.5\\|b - \\hat{b}\\|_1$, what change in target geometry drives cross-pair overlap to zero and inflates the $L_1$ corner distance between `Q0` and `G1`?",
        check: (sim: LabV1Sim) => sim.view === "detr" && sim.crowdGap >= 0.7,
        progressText: (sim: LabV1Sim) => `Crowd Gap = ${sim.crowdGap.toFixed(2)}`
      },
      formalization: {
        label: "DETR Hungarian Matching Cost",
        formula: "\\hat{\\sigma} = \\arg\\min_{\\sigma \\in S_N} \\sum_{i=1}^{N} \\mathcal{L}_{\\text{match}}(y_i, \\hat{y}_{\\sigma(i)})",
        citations: ["carion2020detr"]
      },
      microCheck: {
        question: "Suppose DETR uses $N = 100$ queries on an image containing `2` nearby cars, and both Query `Q4` and Query `Q19` predict tight high-confidence boxes on Car 1 while no other query sits on Car 2. What does Hungarian matching do during that training step?",
        options: [
          "It assigns both `Q4` and `Q19` to Car 1 so both receive positive localization gradients simultaneously.",
          "It runs greedy NMS at $\\theta_{\\text{iou}} = 0.50$ to delete `Q19` before computing the loss.",
          "It enforces a strict bijection: at most one query matches Car 1, another matches Car 2, and the remaining `98` queries match empty `bg` slots and get penalized for predicting an object.",
          "It drops Car 2 from the loss because its overlap with `Q4` and `Q19` is zero."
        ],
        correctIndex: 2,
        hint: "Can a valid permutation $\\sigma \\in S_{100}$ map two different query indices to the same ground-truth column?",
        explanation: "A permutation $\\sigma \\in S_N$ is strictly one-to-one. Only one query can claim Car 1; the duplicate query on Car 1 is forced either onto Car 2 or onto an empty `bg` column, penalizing duplicate predictions directly in the training objective."
      }
    },
    {
      id: "step-3",
      title: "Test Sharpening-Only Stability in DINOv2",
      body: "Steps 1 and 2 supervised bounding boxes using labeled targets. Now in the **DINO & CLIP** view, the left $4 \\times 4$ grid scores zero-shot cosine similarity for the \"Vehicle\" query (`0.87` peak), while the right panel tracks **DINOv2** self-distillation across `8` prototypes (`P1` through `P8`). At this starting state, teacher Shannon entropy sits healthy at `2.93` out of `3.00` bits with `17.9%` peak probability.\n\nAn engineer sees that sharp low temperature ($\\tau_t = 0.04$) and conjectures that sharpening alone is sufficient to keep the teacher producing diverse visual prototypes without any extra running-mean normalization. Test that conjecture in this view by checking whether you can induce degenerate one-hot teacher collapse (`0.00` bits entropy, `100%` mass on one prototype).",
      tryPrompt: "Falsify the sharpening-only conjecture in the DINO & CLIP view by triggering one-hot teacher collapse (`0.00` bits entropy, `100%` probability on one prototype).",
      presetPatch: { view: "dino_clip", dinoCentering: true, dinoTeacherTemp: 0.04, clipQueryIdx: "1" },
      bridgePages: [
        {
          id: "bridge-3",
          kicker: "Self-Supervised Stability",
          title: "Preventing Collapse Without Negative Pairs",
          body: "Steps 1 and 2 relied on labeled ground-truth boxes to teach a detector what objects look like. Self-distillation frameworks like **DINOv2** eliminate both box labels and contrastive negative pairs by training a student to match the prototype distribution $P_t(x) = \\text{softmax}((g_t(x) - c)/\\tau_t)$ of an EMA teacher viewing a different crop of the same image.\n\nPositive-only agreement hides a severe shortcut: both networks achieve zero cross-entropy loss if they map every image to one constant vector (one-hot collapse) or a flat distribution (uniform collapse). DINOv2 balances **sharpening** (small $\\tau_t$) against **centering** (subtracting the EMA batch mean $c$). Next, you will test whether sharpening alone can keep a self-distillation teacher from collapsing.",
          callout: "Centering counteracts constant one-hot collapse while low-temperature sharpening counteracts flat uniform collapse."
        }
      ],
      visibleControls: ["view", "dinoCentering", "dinoTeacherTemp", "clipQueryIdx"],
      focusHandles: ["sim-handle"],
      takeaway: "Subtracting the running EMA mean logit $c$ preserves prototype entropy and prevents low-temperature sharpening from triggering one-hot collapse.",
      whyExplanation: "You just refuted the sharpening-only conjecture and reproduced positive-feedback prototype collapse. Dividing teacher logits by a tiny temperature $\\tau_t = 0.04$ magnifies any small initial bias by $25\\times$ before softmax. Once EMA centering $c$ is disabled, prototype `P1`'s raw bias is no longer subtracted, so $\\exp(g_t^{(1)}/\\tau_t)$ overwhelms all seven other prototypes, collapsing Shannon entropy from `2.93` bits to `0.00` bits (`100%` mass on `P1`). Conversely, keeping centering active while raising $\\tau_t$ too high flattens the distribution toward uniform `3.00` bits, leaving weak training targets.",
      goal: {
        prompt: "Falsify the sharpening-only conjecture by driving teacher Shannon entropy to `0.00` bits (`100%` mass on one prototype).",
        hint: "In $P_t(x)^{(k)} \\propto \\exp((g_t(x)^{(k)} - c^{(k)})/\\tau_t)$, what prevents a slightly biased prototype from winning `100%` mass when $\\tau_t$ is very small?",
        check: (sim: LabV1Sim) => sim.view === "dino_clip" && sim.dinoCentering === false,
        progressText: (sim: LabV1Sim) => `Centering = ${sim.dinoCentering ? "ON" : "OFF"}`
      },
      formalization: {
        label: "EMA Center Update",
        formula: "c \\leftarrow m c + (1 - m) \\frac{1}{B} \\sum_{i=1}^{B} g_t(x_i)",
        citations: ["oquab2024dinov2"]
      },
      microCheck: {
        question: "During DINOv2 training over $K = 8$ prototypes, an engineer keeps EMA centering ON and raises teacher temperature $\\tau_t$ from `0.04` to `5.0`, expecting sharper object boundaries. What actually happens to teacher entropy $H(P_t)$ and student learning?",
        options: [
          "Teacher entropy collapses to `0.00` bits because higher temperature magnifies logit gaps exponentially.",
          "Dividing centered logits $(z - c)$ by a large $\\tau_t = 5.0$ shrinks every exponent toward `0`, flattening $P_t$ toward a near-uniform `3.00`-bit target with weak semantic signal.",
          "Teacher entropy stays unchanged at `2.93` bits because centering makes softmax invariant to temperature scaling.",
          "The teacher drops all prototypes with negative centered logits and keeps only `P1`."
        ],
        correctIndex: 1,
        hint: "What does $\\text{softmax}((z - c)/\\tau_t)$ converge to as $\\tau_t \\to \\infty$?",
        explanation: "Centering blocks one-hot collapse (`0` bits), while small $\\tau_t$ blocks uniform collapse (`log_2 K` bits). Raising $\\tau_t$ to `5.0` compresses $(z - c)/\\tau_t \\to 0$, pushing $P_t$ toward $1/K$ uniform noise that gives the student almost no discriminative target."
      }
    }
  ],

  masteryQuiz: [
    {
      id: "q1",
      title: "ViT Token and Attention Scaling",
      question: "A perception team halves a Vision Transformer's patch size from $P = 16$ to $P = 8$ on a fixed $256 \\times 256$ camera frame to detect smaller cones. How do the patch token count $N = HW/P^2$ and global self-attention $O(N^2)$ compute scale?",
      options: [
        "Token count doubles ($2\\times$) and self-attention compute quadruples ($4\\times$).",
        "Token count quadruples ($4\\times$, from `256` to `1024`) and self-attention compute grows $16\\times$.",
        "Token count stays fixed at `256` while each token's embedding dimension halves.",
        "Token count quadruples ($4\\times$), while global self-attention compute stays constant because image area $HW$ is unchanged."
      ],
      correctIndex: 1,
      hint: "If $P$ is replaced by $P/2$ in $N = HW/P^2$, by what factor does $N$ multiply, and what happens when pairwise attention squares $N$?",
      explanation: "Because patches are 2D squares of area $P^2$, halving $P$ increases token count $N$ by $2^2 = 4\\times$. Since standard global self-attention computes all $N \\times N$ token pairs, attention FLOPs scale as $(4)^2 = 16\\times$."
    },
    {
      id: "q2",
      title: "DETR Background Padding Invariant",
      question: "A student claims DETR can drop its empty `bg` padding columns and simply match its $N = 100$ queries to the $M = 2$ ground-truth cars using minimum-cost matching to speed up training. Why does removing `bg` padding break duplicate suppression?",
      options: [
        "Without `bg` slots, the Hungarian solver crashes because $M < N$ has no valid box IoU.",
        "Without `bg` slots, queries cannot compute positional encodings inside the ViT backbone.",
        "Without `bg` padding to square the $N \\times N$ assignment, the `98` unmatched queries receive no explicit no-object supervision, leaving duplicate high-confidence boxes unpenalized.",
        "Removing `bg` slots forces DETR to switch its box loss from $L_1$ to cosine similarity."
      ],
      correctIndex: 2,
      hint: "In DETR's set loss, what gradient teaches the `98` surplus queries not to fire high confidence on an already-matched car?",
      explanation: "Padding the ground-truth set with $N - M$ empty `bg` targets forms a square 1-to-1 bijection. Every surplus query matches a `bg` slot and is explicitly trained to predict no-object, suppressing duplicates inside the loss."
    },
    {
      id: "q3",
      title: "Diagnosing DINOv2 Entropy Pathologies",
      question: "Two DINOv2 pretraining runs over $K = 8$ prototypes fail in opposite ways: Run A hits teacher entropy $H(P_t) = 0.00\\text{ bits}$ (`100%` on `P1`), while Run B saturates at $H(P_t) = 3.00\\text{ bits}$ (`12.5%` on every prototype). Which diagnosis matches both runs?",
      options: [
        "Run A suffered one-hot collapse from broken/missing EMA centering under sharpening; Run B suffered uniform collapse from excessive teacher temperature $\\tau_t$ (insufficient sharpening).",
        "Run A set teacher temperature $\\tau_t$ too high; Run B disabled EMA centering.",
        "Both runs suffered identical mode collapse caused by too many contrastive negative pairs.",
        "Run A failed due to greedy NMS recall loss; Run B failed due to CLIP vector normalization."
      ],
      correctIndex: 0,
      hint: "Which entropy extreme (`0` bits vs $\\log_2 8 = 3$ bits) corresponds to constant one-hot collapse versus flat uniform collapse?",
      explanation: "Shannon entropy $H(P_t) = 0$ bits indicates every input collapsed onto one dominant prototype (centering missing or too slow), whereas $H(P_t) = \\log_2 8 = 3.00$ bits indicates a flat uniform distribution (temperature $\\tau_t$ too high)."
    },
    {
      id: "q4",
      title: "CLIP Cosine Normalization and Scale",
      question: "A robotics engineer notices that a patch vector $v_p$ has Euclidean norm `4.0` while a second patch vector $v_q$ pointing in the exact same direction has norm `0.5`. After CLIP $L_2$-normalizes both onto the unit sphere, how do their cosine similarities against text prompt $t$ compare?",
      options: [
        "Patch $v_p$ scores $8\\times$ higher because raw dot products scale linearly with vector norm.",
        "Patch $v_q$ scores higher because smaller-norm patches have lower Shannon entropy.",
        "Their similarities differ by a factor of $\\sqrt{8}$ after softmax temperature scaling.",
        "They produce the exact same cosine similarity, because dividing by $\\|v\\|_2$ projects both vectors to the identical unit direction."
      ],
      correctIndex: 3,
      hint: "When you substitute $\\alpha v$ (for $\\alpha > 0$) into $((\\alpha v)^{\\top} t)/(\\|\\alpha v\\|_2\\,\\|t\\|_2)$, what happens to the scale factor $\\alpha$?",
      explanation: "For any $\\alpha > 0$, the positive scale cancels identically between numerator and denominator of $((\\alpha v)^\\top t)/(\\|\\alpha v\\|_2\\|t\\|_2)$, so CLIP cosine grounding depends strictly on semantic direction on the unit sphere."
    },
    {
      id: "q5",
      title: "Connecting Greedy NMS vs DETR in Crowds",
      question: "On a benchmark with solo highway cars, an anchor detector with greedy NMS ($\\theta_{\\text{iou}} = 0.25$) matches DETR's precision and recall. When deployed on a crowded sidewalk where neighboring pedestrians routinely overlap at `0.38` IoU, why does the anchor detector's recall plunge while DETR stays robust?",
      options: [
        "Lowering $\\theta_{\\text{iou}}$ disables ViT self-attention across sidewalk patches.",
        "Because `0.38 >= 0.25`, greedy NMS deletes every lower-scoring neighboring pedestrian as a false duplicate, whereas DETR's 1-to-1 Hungarian training allows distinct queries to attend to both overlapping people.",
        "Greedy NMS produces more duplicate ghost boxes as $\\theta_{\\text{iou}}$ decreases, drowning out precision.",
        "DETR raises the overlap threshold automatically to `1.0` whenever pedestrian density rises."
      ],
      correctIndex: 1,
      hint: "How does a fixed pairwise cutoff $\\text{IoU} \\ge 0.25$ treat two real pedestrians overlapping at `0.38` compared to DETR's 1-to-1 learned query competition?",
      explanation: "On solo cars, distinct objects never overlap at `0.38`, so $\\theta_{\\text{iou}} = 0.25$ looks safe. In crowds, true neighbors exceed `0.25` IoU and get suppressed by hard NMS, whereas DETR learned global set assignment during training without a local IoU cutoff."
    }
  ],

  diveDeeper: [
    {
      id: "dd-intro-1",
      slideIds: ["intro-0-overview", "intro-1"],
      title: "Vision Transformer Patch Tokenization, Inductive Bias, and Quadratic Scaling",
      category: "architecture",
      markdown: "Dosovitskiy et al. (2021) replace convolutional locality and translation equivariance with a linear projection of $P \\times P$ patches, mapping an $H \\times W \\times C$ image to $N = HW/P^2$ tokens plus a class token and positional embeddings $E_{\\text{pos}}$. Because pairwise attention costs $O(N^2 d)$ compute and memory, halving $P$ quadruples $N$ and raises attention FLOPs by $16\\times$. Without convolutional weight sharing across local neighborhoods, ViTs underperform CNNs on tiny datasets until pretraining scale or self-distillation (DINOv2) supplies geometric structure; at high resolution, systems adopt windowed attention or FlashAttention to keep latency real-time.",
      formula: "N = \\frac{H W}{P^2}, \\qquad z_0 = [x_{\\text{cls}};\\, x_p^1 E;\\, \\dots;\\, x_p^N E] + E_{\\text{pos}}",
      citations: ["dosovitskiy2021vit", "vaswani2017attention"]
    },
    {
      id: "dd-intro-2",
      slideId: "intro-2",
      title: "Greedy NMS Complexity, Crowded-Scene Recall Collapse, and Soft-NMS Limits",
      category: "systems",
      markdown: "Classical anchor detectors emit $M$ candidate boxes per frame, sort them by score in $O(M \\log M)$ time, and evaluate $O(M^2)$ pairwise overlaps in the worst case, zeroing any lower-scoring $b_j$ with $\\text{IoU}(b_i, b_j) \\ge \\theta_{\\text{iou}}$. Formally, if two distinct ground-truth objects satisfy $\\text{IoU}(g_1, g_2) \\ge \\theta_{\\text{iou}}$, no perfect box predictor can achieve `100%` recall after hard NMS. Soft-NMS replaces hard zeroing with a Gaussian score decay $s_j \\leftarrow s_j \\exp(-\\text{IoU}^2 / \\sigma)$, mitigating abrupt cliffs yet still requiring domain-specific hyperparameters and failing to use semantic appearance cues.",
      formula: "\\text{IoU}(b_i, b_j) = \\frac{\\text{Area}(b_i \\cap b_j)}{\\text{Area}(b_i \\cup b_j)}, \\qquad s_j \\leftarrow 0 \\text{ if } \\text{IoU}(b_i, b_j) \\ge \\theta_{\\text{iou}}",
      citations: ["carion2020detr"]
    },
    {
      id: "dd-intro-3",
      slideId: "intro-3",
      title: "Hungarian Bipartite Matching, GIoU Gradient Flow, and Set Loss",
      category: "theory",
      markdown: "Carion et al. (2020) find the optimal bijection $\\hat{\\sigma} \\in S_N$ minimizing total matching cost between $N$ queries and ground-truth objects padded with $\\varnothing$ slots. Using Generalized IoU ($\\text{GIoU} = \\text{IoU} - |C \\setminus (A \\cup B)|/|C|$, where $C$ is the smallest enclosing box) rather than raw IoU prevents vanishing gradients whenever two boxes are disjoint, while the $L_1$ term provides smooth coordinate pull. Solving the linear assignment via the Kuhn-Munkres (Hungarian) algorithm costs $O(N^3)$ per image on CPU during training (negligible for $N \\approx 100$ to $300$) and incurs zero overhead at inference.",
      formula: "\\mathcal{L}_{\\text{match}}(y_i, \\hat{y}_{\\sigma(i)}) = -\\hat{p}_{\\sigma(i)}(c_i) + \\lambda_{\\text{iou}}(1 - \\text{GIoU}(b_i, \\hat{b}_{\\sigma(i)})) + \\lambda_{L_1}\\|b_i - \\hat{b}_{\\sigma(i)}\\|_1",
      citations: ["carion2020detr", "mena2018sinkhorn"]
    },
    {
      id: "dd-intro-4",
      slideId: "intro-4",
      title: "DINOv2 Self-Distillation: Centering, Sinkhorn-Knopp, and KoLeo Spread",
      category: "theory",
      markdown: "In DINO and DINOv2 (Oquab et al., 2024), minimizing cross-entropy $H(P_t(x), P_s(x'))$ across multi-crop views without negative pairs has two degenerate fixed points: constant output (all mass on one prototype, $H = 0$) and uniform output ($P_t = 1/K$, $H = \\log_2 K$). Subtracting the EMA batch mean $c$ enforces zero-mean marginal logits to prevent one-hot collapse, while low teacher temperature $\\tau_t \\ll \\tau_s$ enforces sharp per-sample assignments to prevent uniform collapse. DINOv2 replaces raw centering with iterative Sinkhorn-Knopp optimal transport normalization and adds KoLeo nearest-neighbor regularization to spread patch embeddings uniformly on the hypersphere.",
      formula: "P_t(x)^{(k)} = \\frac{\\exp\\!\\left((g_t(x)^{(k)} - c^{(k)})/\\tau_t\\right)}{\\sum_{j=1}^{K} \\exp\\!\\left((g_t(x)^{(j)} - c^{(j)})/\\tau_t\\right)}",
      citations: ["oquab2024dinov2", "bardes2022vicreg"]
    },
    {
      id: "dd-intro-5",
      slideId: "intro-5",
      title: "CLIP Symmetric InfoNCE Alignment and Dense Patch Localization Limits",
      category: "architecture",
      markdown: "Radford et al. (2021) optimize symmetric cross-entropy over an $N \\times N$ cosine similarity matrix scaled by learned inverse temperature $\\exp(\\tau)$, pushing matched image-text pairs together and $N - 1$ negatives apart on the unit sphere $S^{d-1}$. Because CLIP supervises global `[CLS]` alignment rather than dense pixel boxes, raw final-layer ViT patch tokens can suffer background bleeding or noisy spatial attention; open-vocabulary detectors (OWL-ViT, MaskCLIP, Grounding DINO) therefore modify the final value-projection pooling or pair CLIP text embeddings with box-supervised region proposals.",
      formula: "s(v_p, t_q) = \\frac{v_p^{\\top} t_q}{\\|v_p\\|_2 \\, \\|t_q\\|_2} \\in [-1, 1]",
      citations: ["radford2021clip"]
    },
    {
      id: "dd-step-1",
      slideId: "step-1",
      title: "Precision-Recall Sensitivity and Downstream Tracker Impact of NMS",
      category: "systems",
      markdown: "Sweeping $\\theta_{\\text{iou}}$ in crowded scenes exposes an irreducible precision-recall pinch. Tight cutoffs ($\\theta_{\\text{iou}} \\le 0.30$) suppress ghost duplicates on isolated targets but systematically delete occluded neighbors whenever true pairwise overlap exceeds $\\theta_{\\text{iou}}$, causing identity switches and sudden obstacle disappearances in multi-object trackers. Loose cutoffs ($\\theta_{\\text{iou}} \\ge 0.70$) preserve recall yet pass double detections into Kalman/Hungarian trackers, spawning phantom obstacle tracks that trigger false emergency braking.",
      formula: "\\text{Recall}(\\theta_{\\text{iou}}) = \\frac{\\text{TP}(\\theta_{\\text{iou}})}{\\text{TP}(\\theta_{\\text{iou}}) + \\text{FN}(\\theta_{\\text{iou}})}",
      citations: ["carion2020detr"]
    },
    {
      id: "dd-bridge-2",
      slideId: "bridge-2",
      title: "Why DETR Decoder Self-Attention Acts as Learned Duplicate Removal",
      category: "architecture",
      markdown: "Inside each DETR decoder layer, object queries exchange messages via multi-head self-attention before cross-attending to visual tokens. Because 1-to-1 Hungarian matching penalizes every second query landing on an already-claimed target via the `bg` class loss, self-attention learns to inhibit overlapping predictions dynamically using both geometry and semantic appearance. Ablations in Carion et al. (2020) confirm that removing decoder self-attention causes duplicate detections to spike dramatically, proving that query-to-query interaction is the learned successor to NMS.",
      formula: "\\hat{y} = \\text{FFN}\\!\\left(\\text{CrossAttn}\\!\\left(\\text{SelfAttn}(Q),\\, K_{\\text{img}},\\, V_{\\text{img}}\\right)\\right)",
      citations: ["carion2020detr", "vaswani2017attention"]
    },
    {
      id: "dd-step-2",
      slideId: "step-2",
      title: "Assignment Margin Instability and Convergence Acceleration in DETR",
      category: "theory",
      markdown: "Define the assignment margin $\\Delta_{\\text{margin}}$ as the cost gap between the optimal permutation $\\hat{\\sigma}$ and the best rival permutation $\\sigma \\neq \\hat{\\sigma}$. For well-separated objects, cross-pair overlap vanishes and $L_1$ corner distance grows, giving a wide stable margin. Early in vanilla DETR training, however, unspecialized queries overlap closely so $\\Delta_{\\text{margin}} \\approx 0$; tiny weight updates flip $\\hat{\\sigma}$ across epochs, injecting high gradient variance and requiring `500` epochs to converge. Deformable DETR, DN-DETR, and DINO-DETR stabilize matching via explicit spatial reference points and noisy ground-truth denoising queries.",
      formula: "\\Delta_{\\text{margin}} = \\min_{\\sigma \\neq \\hat{\\sigma}} \\sum_{i=1}^{N} \\mathcal{L}_{\\text{match}}(y_i, \\hat{y}_{\\sigma(i)}) - \\sum_{i=1}^{N} \\mathcal{L}_{\\text{match}}(y_i, \\hat{y}_{\\hat{\\sigma}(i)})",
      citations: ["carion2020detr"]
    },
    {
      id: "dd-bridge-3",
      slideId: "bridge-3",
      title: "Stop-Gradient, EMA Momentum Dynamics, and Collapse Fixed Points",
      category: "theory",
      markdown: "Self-distillation blocks gradient flow through the teacher (`stopgrad`) and updates teacher weights via Polyak EMA $\\theta_t \\leftarrow \\lambda \\theta_t + (1 - \\lambda)\\theta_s$ with momentum $\\lambda$ cosine-annealed from `0.996` to `1.0`. This asymmetry creates a moving ensemble target that consistently outpaces the student across epochs. Analytically, however, stop-gradient alone preserves any constant bias mode in the final linear head: small $\\tau_t$ amplifies the largest bias coordinate geometrically across iterations until all mass concentrates on one prototype unless centering or Sinkhorn balancing enforces marginal uniformity.",
      formula: "\\theta_t \\leftarrow \\lambda \\theta_t + (1 - \\lambda)\\theta_s, \\qquad \\mathcal{L}_{\\text{DINO}} = -\\sum_{k=1}^{K} P_t(x)^{(k)} \\log P_s(x')^{(k)}",
      citations: ["oquab2024dinov2"]
    },
    {
      id: "dd-step-3",
      slideId: "step-3",
      title: "Entropy Telemetry, Register Tokens, and Hybrid DINOv2+CLIP Robotics Stacks",
      category: "systems",
      markdown: "In large-scale self-supervised training, engineers log teacher Shannon entropy $H(P_t) \\in [0, \\log_2 K]$ and batch-marginal entropy continuously: a plunge toward `0` signals prototype collapse, while saturation near $\\log_2 K$ signals over-smoothing from excessive $\\tau_t$. In addition, large ViTs trained with DINOv2 can develop high-norm artifact background tokens used as scratchpads unless extra **register tokens** are appended. Production embodied perception stacks routinely fuse DINOv2's crisp spatial geometry with CLIP's open-vocabulary semantics so robots can localize and grasp novel natural-language objects.",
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
