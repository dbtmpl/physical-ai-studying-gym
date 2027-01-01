import React from "react";
import {
  PALETTE,
  clamp,
  computeResponsiveTwoPanels,
  drawDragHandle,
  drawPanelFrame,
  isHandleFocused
} from "../../components/canvasPrimitives";
import {
  computeMultimodalRagAgentsAndSae,
  type SaeCurvePoint
} from "../../sim/llmAlignmentReasoningCore";
import type {
  ControlDef,
  DragHandle,
  HudMetric,
  LabDefinition,
  LabInspectorProps,
  LabParams,
  LabRenderState,
  PointerCtx,
  SafeRect
} from "../../types/lab";

export type L11ViewMode = "superposition" | "sae_tune" | "pareto";

export interface LabL11Sim {
  view: L11ViewMode;
  featureCountM: number;
  dictExpansion: "1" | "2.5" | "4";
  saeL1Lambda: number;
  steerFeatureIdx: number;
  lastParamsKey: string;
}

const DEFAULT_PARAMS: LabParams = {
  view: "superposition",
  featureCountM: 5,
  dictExpansion: "2.5",
  saeL1Lambda: 0.18,
  steerFeatureIdx: "0"
};

function parseView(raw: unknown): L11ViewMode {
  const s = String(raw ?? "superposition");
  if (s === "sae_tune" || s === "pareto") return s;
  return "superposition";
}

function parseDictExpansion(raw: unknown): "1" | "2.5" | "4" {
  const s = String(raw ?? "2.5");
  if (s === "1" || s === "4") return s;
  return "2.5";
}

function makeParamsKey(sim: Omit<LabL11Sim, "lastParamsKey">): string {
  return [
    sim.view,
    sim.featureCountM,
    sim.dictExpansion,
    sim.saeL1Lambda.toFixed(3),
    sim.steerFeatureIdx
  ].join("|");
}

function toSimParams(params: LabParams): LabL11Sim {
  const view = parseView(params.view);
  const featureCountM = clamp(Math.round(Number(params.featureCountM ?? 5)), 2, 8);
  const dictExpansion = parseDictExpansion(params.dictExpansion);
  const saeL1Lambda = clamp(Number(params.saeL1Lambda ?? 0.18), 0.0, 0.8);
  const steerFeatureIdx = clamp(Math.round(Number(params.steerFeatureIdx ?? 0)), 0, 4);

  const core = {
    view,
    featureCountM,
    dictExpansion,
    saeL1Lambda,
    steerFeatureIdx
  };
  return { ...core, lastParamsKey: makeParamsKey(core) };
}

function syncSimWithParams(sim: LabL11Sim, params: LabParams): void {
  const next = toSimParams(params);
  if (sim.lastParamsKey !== next.lastParamsKey) {
    Object.assign(sim, next);
  }
}

function computePolygonInterference(m: number): {
  vectors: { x: number; y: number; label: string }[];
  maxPosCos: number;
  angleDeg: number;
} {
  const count = clamp(Math.round(m), 2, 8);
  const vectors: { x: number; y: number; label: string }[] = [];
  for (let i = 0; i < count; i++) {
    const theta = (2 * Math.PI * i) / count;
    vectors.push({ x: Math.cos(theta), y: Math.sin(theta), label: `F${i}` });
  }
  let maxPosCos = 0;
  for (let i = 0; i < count; i++) {
    for (let j = i + 1; j < count; j++) {
      const dot = vectors[i].x * vectors[j].x + vectors[i].y * vectors[j].y;
      if (dot > maxPosCos) maxPosCos = dot;
    }
  }
  return { vectors, maxPosCos, angleDeg: 360 / count };
}

const LAB_CONTROLS: ControlDef[] = [
  {
    kind: "segment",
    key: "view",
    label: "Workspace View",
    options: [
      { value: "superposition", label: "Superposition" },
      { value: "sae_tune", label: "SAE Sparsity" },
      { value: "pareto", label: "L0-MSE Pareto" }
    ]
  },
  {
    kind: "slider",
    key: "featureCountM",
    label: "Packed Features M",
    min: 2,
    max: 8,
    step: 1,
    visibleWhen: (p) => String(p.view ?? "superposition") === "superposition"
  },
  {
    kind: "segment",
    key: "dictExpansion",
    label: "Dictionary Width",
    options: [
      { value: "1", label: "1x (2 slots)" },
      { value: "2.5", label: "2.5x (5 slots)" },
      { value: "4", label: "4x (8 slots)" }
    ],
    visibleWhen: (p) => String(p.view ?? "superposition") !== "pareto"
  },
  {
    kind: "slider",
    key: "saeL1Lambda",
    label: "L1 Penalty Lambda",
    min: 0.0,
    max: 0.8,
    step: 0.02,
    visibleWhen: (p) => String(p.view ?? "superposition") !== "superposition"
  },
  {
    kind: "segment",
    key: "steerFeatureIdx",
    label: "Target Feature",
    options: [
      { value: "0", label: "F0" },
      { value: "1", label: "F1" },
      { value: "2", label: "F2" },
      { value: "3", label: "F3" },
      { value: "4", label: "F4" }
    ],
    visibleWhen: (p) => String(p.view ?? "superposition") === "pareto"
  }
];

const LabL11Inspector: React.FC<LabInspectorProps<LabL11Sim>> = ({ params, setParam }) => {
  const p = toSimParams(params);
  return React.createElement(
    "div",
    { style: { display: "flex", flexDirection: "column", gap: "10px", fontSize: "12px" } },
    React.createElement(
      "div",
      { style: { display: "flex", gap: "6px" } },
      [
        { key: "superposition", label: "Superposition" },
        { key: "sae_tune", label: "SAE Sparsity" },
        { key: "pareto", label: "L0-MSE Pareto" }
      ].map((v) =>
        React.createElement(
          "button",
          {
            key: v.key,
            onClick: () => setParam("view", v.key),
            style: {
              flex: 1,
              padding: "6px 8px",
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
    p.view === "superposition"
      ? React.createElement(
          "div",
          null,
          React.createElement("label", { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } }, `Packed Features M: ${p.featureCountM} (in D=2)`),
          React.createElement("input", {
            type: "range",
            min: 2,
            max: 8,
            step: 1,
            value: p.featureCountM,
            onChange: (e: React.ChangeEvent<HTMLInputElement>) => setParam("featureCountM", parseInt(e.target.value, 10)),
            style: { width: "100%", accentColor: PALETTE.blue }
          })
        )
      : null,
    p.view !== "pareto"
      ? React.createElement(
          "div",
          null,
          React.createElement("label", { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } }, "Dictionary Width"),
          React.createElement(
            "div",
            { style: { display: "flex", gap: "6px" } },
            [
              { value: "1", label: "1x (2)" },
              { value: "2.5", label: "2.5x (5)" },
              { value: "4", label: "4x (8)" }
            ].map((opt) =>
              React.createElement(
                "button",
                {
                  key: opt.value,
                  onClick: () => setParam("dictExpansion", opt.value),
                  style: {
                    flex: 1,
                    padding: "5px 6px",
                    borderRadius: "6px",
                    fontSize: "11px",
                    fontWeight: 600,
                    cursor: "pointer",
                    background: p.dictExpansion === opt.value ? PALETTE.purple : PALETTE.soft,
                    color: p.dictExpansion === opt.value ? "#ffffff" : PALETTE.ink,
                    border: `1px solid ${PALETTE.line}`
                  }
                },
                opt.label
              )
            )
          )
        )
      : null,
    p.view !== "superposition"
      ? React.createElement(
          "div",
          null,
          React.createElement("label", { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } }, `L1 Penalty Lambda: ${p.saeL1Lambda.toFixed(2)}`),
          React.createElement("input", {
            type: "range",
            min: 0.0,
            max: 0.8,
            step: 0.02,
            value: p.saeL1Lambda,
            onChange: (e: React.ChangeEvent<HTMLInputElement>) => setParam("saeL1Lambda", parseFloat(e.target.value)),
            style: { width: "100%", accentColor: PALETTE.orange }
          })
        )
      : null,
    p.view === "pareto"
      ? React.createElement(
          "div",
          null,
          React.createElement("label", { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } }, "Target Feature"),
          React.createElement(
            "div",
            { style: { display: "flex", gap: "4px" } },
            ["0", "1", "2", "3", "4"].map((idx) =>
              React.createElement(
                "button",
                {
                  key: idx,
                  onClick: () => setParam("steerFeatureIdx", idx),
                  style: {
                    flex: 1,
                    padding: "5px 4px",
                    borderRadius: "6px",
                    fontSize: "11px",
                    fontWeight: 600,
                    cursor: "pointer",
                    background: String(p.steerFeatureIdx) === idx ? PALETTE.green : PALETTE.soft,
                    color: String(p.steerFeatureIdx) === idx ? "#ffffff" : PALETTE.ink,
                    border: `1px solid ${PALETTE.line}`
                  }
                },
                `F${idx}`
              )
            )
          )
        )
      : null
  );
};

function getPanelInnerRect(panel: { x: number; y: number; w: number; h: number }): SafeRect {
  const isCompactH = panel.h < 148;
  const isUltraCompact = panel.h < 120;
  const pad = isCompactH ? (isUltraCompact ? 6 : 8) : panel.w < 460 ? 10 : 12;
  const headerH = isCompactH ? (isUltraCompact ? 19 : 22) : 34;
  return {
    x: panel.x + pad,
    y: panel.y + headerH,
    w: Math.max(20, panel.w - pad * 2),
    h: Math.max(20, panel.h - headerH - pad),
    cx: panel.x + panel.w * 0.5,
    cy: panel.y + panel.h * 0.5,
    fullW: panel.w,
    fullH: panel.h
  };
}

function getSaePlotRect(right: SafeRect): { gx: number; gy: number; gw: number; gh: number } {
  const compact = right.w < 260 || right.h < 180;
  const gx = right.x + (compact ? 28 : 36);
  const gy = right.y + (compact ? 20 : 28);
  const gw = Math.max(60, right.w - (compact ? 40 : 52));
  const gh = Math.max(36, right.h - (compact ? 44 : 62));
  return { gx, gy, gw, gh };
}

function getCircleGeometry(left: SafeRect): { cx: number; cy: number; radius: number } {
  const compact = left.w < 260 || left.h < 180;
  const cx = left.x + left.w * 0.5;
  if (left.h < 90) {
    const availH = Math.max(24, left.h - 18);
    const cy = left.y + 2 + availH * 0.5;
    const radius = Math.max(11, Math.min(left.w * 0.28, (availH - 22) * 0.5));
    return { cx, cy, radius };
  }
  const usableH = Math.max(32, left.h - (compact ? 30 : 38));
  const cy = left.y + usableH * 0.5;
  const radius = Math.max(14, Math.min(left.w * 0.28, usableH * 0.34));
  return { cx, cy, radius };
}

export const labL11SuperpositionSaeInterp: LabDefinition<LabL11Sim> = {
  slug: "superposition-sparse-autoencoders-mechanistic-interp",
  code: "L.11",
  pillarId: "pillar6_llm",
  title: "Superposition, Sparse Autoencoders & Mechanistic Interpretability",
  shortTitle: "Superposition & SAEs",
  subtitle: "Polysemantic feature packing in low dimensions, overcomplete SAE sparse dictionary recovery, and L0-reconstruction Pareto frontiers.",
  tags: ["LLMs & FMs", "ML Theory", "2026 Frontier"],
  previewKind: "sae-interp",
  controlsSummary: "Explore polysemantic feature packing, overcomplete SAE dictionary expansion, L1 sparsity tuning, and L0-vs-MSE Pareto steering tradeoffs.",
  landmarkPapers: ["elhage2022superposition", "olsson2022induction"],

  defaultParams: DEFAULT_PARAMS,

  initSim: (params: LabParams): LabL11Sim => toSimParams(params),
  resetSim: (sim: LabL11Sim, params: LabParams) => {
    Object.assign(sim, toSimParams(params));
  },

  presets: [
    {
      id: "pentagon-superposition",
      label: "Pentagon Superposition (M=5)",
      description: "Five sparse features packed around a 2D circle form a regular pentagon with positive cosine interference cos(72 deg) = 0.309.",
      params: { view: "superposition", featureCountM: 5, dictExpansion: "2.5", saeL1Lambda: 0.18 }
    },
    {
      id: "ghost-low-lambda",
      label: "Low-Lambda Ghost Interference",
      description: "Too little L1 penalty leaves cross-feature interference active, raising mean L0 to 1.88 with false-positive ghost activations.",
      params: { view: "sae_tune", featureCountM: 5, dictExpansion: "2.5", saeL1Lambda: 0.04 }
    },
    {
      id: "monosemantic-sweet-spot",
      label: "Monosemantic Sweet Spot",
      description: "Balanced L1 penalty (lambda = 0.32) lifts feature precision/recall F1 to its peak while keeping reconstruction error compact.",
      params: { view: "sae_tune", featureCountM: 5, dictExpansion: "2.5", saeL1Lambda: 0.32 }
    },
    {
      id: "overshrunk-pareto",
      label: "High-Lambda Dead Shrinkage",
      description: "Excessive L1 penalty (lambda = 0.68) starves features, driving mean L0 below 0.45 and spiking reconstruction MSE.",
      params: { view: "pareto", featureCountM: 5, dictExpansion: "2.5", saeL1Lambda: 0.68, steerFeatureIdx: "0" }
    }
  ],

  controls: LAB_CONTROLS,

  introPages: [
    {
      id: "intro-0-overview",
      kicker: "Big Picture",
      title: "Overview: Superposition & SAEs",
      body: "Large language models know millions of concepts, yet their hidden layers have only a few thousand neurons. Opening up a single neuron rarely reveals one neat idea; instead, it fires for unrelated topics like Python loops and French verbs. In this lab, you will explore *why* neural networks pack concepts on top of each other (**superposition**), how **Sparse Autoencoders (SAEs)** untangle them into clean monosemantic dials, and how to evaluate SAEs fairly on a Pareto frontier for safe causal steering.",
      callout: "Polysemantic feature packing in low dimensions, overcomplete SAE sparse dictionary recovery, and L0-reconstruction Pareto frontiers.",
      camera: { scale: 1.03 }
    },
    {
      id: "intro-l11-puzzle",
      kicker: "Polysemantic Neurons",
      title: "How Do Two Neurons Store Five Concepts at Once?",
      body: "Picture trying to give five friends private corners inside a 2D room that only has two perpendicular walls. Because a transformer's residual stream has far fewer hidden dimensions $D$ than concepts $M$, individual neurons become **polysemantic** (mixed) rather than **monosemantic** (one concept per direction). Networks solve this squeeze by packing $M > D$ sparse concepts along overlapping unit directions $W_i \\in \\mathbb{R}^D$ whose pairwise overlap is $\\langle W_i, W_j \\rangle = \\cos(2\\pi |i - j| / M)$.\n\nOn the left panel, five blue unit vectors $F_0$ through $F_4$ form a regular pentagon in $D = 2$ dimensions spaced $360^\\circ / 5 = 72^\\circ$ apart (with green SAE recall dots inside). On the right, orange bars show positive cosine overlap between $F_0$ and each neighbor, reading $\\cos 72^\\circ = 0.309$ for $F_1$ and $F_4$. Next, we drop back to $M = 2$ to find the exact threshold where positive overlap turns on.",
      callout: "Sparsity lets networks pack more features than hidden dimensions by trading tiny angular overlap for massive concept capacity.",
      presetPatch: { view: "superposition", featureCountM: 5, dictExpansion: "2.5", saeL1Lambda: 0.18 }
    },
    {
      id: "intro-l11-orthogonal",
      kicker: "Orthogonal vs Overcomplete",
      title: "When Features Exceed Dimension Capacity",
      body: "Slide 1 showed five concepts squeezed onto a 2D circle with `0.309` positive cross-talk. Compare that with $M = 2$ features in $D = 2$ dimensions: on the left circle, $F_0$ and $F_1$ point straight opposite (`180` degrees), and on the right bar chart every neighbor's positive overlap reads `0.000`. Quick gut check: because ReLU clips negative projections to zero, even $2D = 4$ signed axes ($+e_1, -e_1, +e_2, -e_2$) stay at least `90` degrees apart with zero positive leakage.\n\nThe moment you pack a fifth concept ($M = 5$) into 2D space, adjacent vectors squeeze tighter than `90` degrees and force positive overlap $\\cos(2\\pi/M) > 0$. This overlap is not an optimization bug; it is a deliberate geometric trade-off unlocked by **sparsity**.\n\nBecause real-world concepts rarely fire on the exact same token, a small nonlinear ReLU threshold cleanly wipes out a `0.309` cross-talk bump while keeping active signals intact. That lets $D$ dimensions represent far more than $D$ ideas. Next, we learn how to untangle those overlapping directions back into clean monosemantic slots.",
      callout: "As soon as packed concepts outnumber orthogonal signed axes, geometry forces positive overlap that sparsity and ReLU can filter out.",
      manimVideo: {
        src: "manim/labL11_superposition_polytope_3d.mp4",
        caption: "Packing M > 2D sparse features into 3D neuron space morphs orthogonal axes into a symmetric square antiprism whose small positive overlaps are sliced off by a ReLU threshold cap."
      },
      presetPatch: { view: "superposition", featureCountM: 2, dictExpansion: "2.5", saeL1Lambda: 0.18 }
    },
    {
      id: "intro-l11-sae",
      kicker: "Sparse Dictionary Recovery",
      title: "Untangling Superposition With Sparse Autoencoders",
      body: "Slides 1 and 2 showed why raw transformer neurons mix concepts together. To inspect or safely steer one idea, we reverse the squeeze: an **overcomplete Sparse Autoencoder (SAE)** projects the compact state $z \\in \\mathbb{R}^D$ *upward* into a wider dictionary of $M_{\\text{dict}} > D$ slots (`2.5x` gives `5` slots, `4x` gives `8` slots). It encodes $f = \\operatorname{ReLU}(W_e z + b_e)$ and reconstructs $\\hat{z} = W_d f + b_d$, trained to minimize $\\mathcal{L} = \\|z - \\hat{z}\\|_2^2 + \\lambda \\sum_i |f_i|$.\n\nHere the **L1 penalty** $\\lambda$ acts like a soft threshold $f_i = \\max(0, W_i^\\top z - \\lambda)$, subtracting $\\lambda$ from every slot. On the left, green bars show recovery clarity for $F_0..F_4$. On the right, three curves sweep across $\\lambda$: purple mean $L_0$ counts active slots per token, orange **MSE** tracks reconstruction error, and green $F_1$ balances precision and recall.\n\nGut-check both extremes of $\\lambda$. Near $\\lambda = 0.04$, cross-talk leaks through as **ghost activations** ($L_0 = 1.88$, $F_1 = 62.3\\%$); at extreme $\\lambda = 0.68$, real signals shrink into dead slots ($L_0 = 0.44$, MSE `0.260`). In the middle at $\\lambda = 0.32$, ghosts vanish and $F_1$ peaks at `74.1%` ($L_0 = 0.85$, MSE `0.064`). Next, we map this trade-off onto a Pareto frontier.",
      callout: "Projecting upward into an overcomplete sparse dictionary isolates entangled superposition into monosemantic feature slots.",
      presetPatch: { view: "sae_tune", featureCountM: 5, dictExpansion: "2.5", saeL1Lambda: 0.32 }
    },
    {
      id: "intro-l11-pareto",
      kicker: "Mechanistic Steering",
      title: "Tracing the L0-Reconstruction Pareto Knee",
      body: "Slide 3 exposed an unavoidable tension: low $\\lambda$ gets tiny reconstruction MSE by leaving noisy ghost slots on, whereas harsh $\\lambda$ enforces ultra-sparse codes that shrink real features. To compare SAEs fairly without gaming one metric, researchers plot the full $L_0$-versus-MSE **Pareto frontier** (the purple curve on the right panel), pairing horizontal active count ($L_0$) against vertical reconstruction error (MSE).\n\nThe green dots mark the **Pareto knee** near $\\lambda = 0.32$, where active slot count and reconstruction error stay jointly low. Operating at this knee matters directly for AI safety: each isolated decoder column $W_{d,i}$ becomes a surgical dial for **causal activation steering**.\n\nAdding $\\alpha W_{d,i}$ to the residual stream amplifies one concept (highlighted by the bright green target vector and blue recall dot on the left circle) without scrambling unrelated behaviors. This builds on [Lab L.9](#lab=multimodal-vlm-rag-agents-sae-interpretability) and [Lab L.1](#lab=transformer-attention-rope-gqa-modern-decoder); next, you take the controls.",
      callout: "Operating near the L0-versus-MSE Pareto knee produces clean, isolated decoder directions for reliable causal steering.",
      presetPatch: { view: "pareto", featureCountM: 5, dictExpansion: "2.5", saeL1Lambda: 0.32, steerFeatureIdx: "0" }
    }
  ],

  steps: [
    {
      id: "step-l11-pack",
      title: "Polysemantic Superposition Geometry",
      body: "Let us test the exact geometric capacity of a 2D residual stream right on the live unit circle. Starting at $M = 2$, $F_0$ and $F_1$ sit `180` degrees apart, so every neighbor bar on the right reads `0.000` positive cosine overlap.\n\nA student knows that $\\mathbb{R}^2$ has only $D = 2$ mutually perpendicular axes and claims that adding a third or fourth non-negative feature under ReLU must already create unavoidable positive cross-talk. Test that claim across increasing packed feature counts to locate the exact threshold where symmetric unit vectors first break the ReLU zero-interference boundary and trigger positive orange overlap bars.",
      tryPrompt: "Test the student's claim on the 2D unit circle by finding the crowding regime where positive cosine interference first turns nonzero under ReLU.",
      presetPatch: { view: "superposition", featureCountM: 2, dictExpansion: "2.5", saeL1Lambda: 0.18 },
      visibleControls: ["view", "featureCountM"],
      visibleLayers: ["superposition"],
      focusHandles: ["pack-handle"],
      takeaway: "Once packed concepts exceed a space's orthogonal signed capacity, feature vectors arrange into symmetric polytopes with positive cosine cross-talk.",
      whyExplanation: "You just refuted the $M = D$ linear assumption and found the exact onset of superposition in $\\mathbb{R}^2$. Because ReLU zeroes negative projections, up to $2D = 4$ signed coordinate axes ($+e_1, -e_1, +e_2, -e_2$) remain at least $90^\\circ$ apart with `0.000` positive overlap. Adding a fifth unit vector violates that pigeonhole bound, squeezing nearest-neighbor spacing to $360^\\circ / 5 = 72^\\circ$ and turning neighbor overlap strictly positive at $\\cos(72^\\circ) \\approx 0.309$. The honest tradeoff is density sensitivity: packing $M > 2D$ expands concept capacity only while features stay sparse enough that simultaneous co-activations remain rare.",
      goal: {
        prompt: "Cross the 2D ReLU zero-interference threshold so positive cosine overlap appears between neighboring features.",
        hint: "Under ReLU, negative dot products clip to zero, so vectors at $180^\\circ$ or $90^\\circ$ cause zero positive leakage; at what feature count $M$ does $360^\\circ / M$ first drop strictly below $90^\\circ$?",
        check: (sim: LabL11Sim) => sim.view === "superposition" && sim.featureCountM >= 5,
        progressText: (sim: LabL11Sim) => {
          const poly = computePolygonInterference(sim.featureCountM);
          return `M=${sim.featureCountM} | Spacing: ${poly.angleDeg.toFixed(0)} deg | Max +cos: ${poly.maxPosCos.toFixed(3)}`;
        }
      },
      bridgePages: [
        {
          id: "bridge-l11-1",
          kicker: "Polytope Symmetry",
          title: "Polytope Packing in Toy Superposition",
          body: "Before testing feature crowding on the circle, consider how gradient descent arranges overlapping unit vectors automatically. When features are sparse and rarely fire together on the same token, minimizing reconstruction loss pushes feature directions as far apart as geometry allows, forming symmetric **polytopes** such as equilateral triangles (`120` degrees) or regular pentagons (`72` degrees).\n\nEvery extra concept shrinks the angular margin to its nearest neighbors, raising worst-case positive overlap $\\cos(2\\pi/M)$. That overlap is not a numerical solver artifact: it is a fundamental geometric tradeoff that lets a $D$-dimensional layer store far more than $D$ sparse features whenever nonlinear ReLU thresholds filter away weak off-diagonal bumps. Next, you will locate the exact onset of positive overlap in 2D.",
          callout: "Symmetric regular polygons maximize angular separation when packing more sparse features than hidden dimensions."
        }
      ],
      formalization: {
        label: "Symmetric Feature Interference",
        formula: "\\langle W_i, W_j \\rangle = \\cos\\!\\left(\\frac{2\\pi |i - j|}{M}\\right), \\qquad \\cos(72^\\circ) \\approx 0.309",
        citations: ["elhage2022superposition"]
      },
      microCheck: {
        question: "If a 2D ReLU layer increases its symmetric feature packing from $M = 5$ (regular pentagon) to $M = 6$ (regular hexagon), how does the nearest-neighbor positive cosine interference change?",
        options: [
          "It rises from $\\cos(72^\\circ) \\approx 0.309$ to $\\cos(60^\\circ) = 0.500$, tightening cross-talk by more than `60%`.",
          "It drops from `0.309` to `0.000` because even feature counts form antipodal orthogonal pairs.",
          "It stays fixed at `0.309` because unit vectors in $\\mathbb{R}^2$ share a constant overlap bound.",
          "It turns negative (`-0.500`) so ReLU eliminates all neighbor interference."
        ],
        correctIndex: 0,
        hint: "What is the angle $360^\\circ / 6$ between adjacent vertices of a regular hexagon, and what is its cosine?",
        explanation: "Packing `6` evenly spaced unit vectors on a 2D circle places adjacent directions $360^\\circ / 6 = 60^\\circ$ apart, lifting positive neighbor overlap from $\\cos(72^\\circ) \\approx 0.309$ to $\\cos(60^\\circ) = 0.500$."
      }
    },
    {
      id: "step-l11-expand",
      title: "Overcomplete SAE Expansion",
      body: "Step 1 packed five sparse concepts into just two dimensions, creating polysemantic overlap. Now enter **SAE Sparsity**, where the left panel starts with a `1x` dictionary (`2` latent slots for a `2D` residual stream) and flags all five ground-truth concepts $F_0..F_4$ in orange mixed bottleneck bars.\n\nA data scientist trained in classical linear algebra argues that a square `1x` basis (`2` coordinates in $\\mathbb{R}^2$) is already lossless and therefore must be enough to isolate each of the five concepts onto its own clean coordinate. Test and falsify that square-basis claim by finding a dictionary capacity where all five superposed concepts separate cleanly into green monosemantic bars.",
      tryPrompt: "Falsify the square-basis claim by finding an SAE dictionary regime where all five superposed features isolate cleanly into dedicated slots.",
      presetPatch: { view: "sae_tune", featureCountM: 5, dictExpansion: "1", saeL1Lambda: 0.18 },
      visibleControls: ["view", "dictExpansion", "saeL1Lambda"],
      visibleLayers: ["sae"],
      focusHandles: ["lambda-handle"],
      takeaway: "Untangling M superposed features out of D dimensions requires an overcomplete dictionary with at least M latent slots.",
      whyExplanation: "You just overcame the pigeonhole limit of linear dimensionality reduction. While a `1x` square basis in $\\mathbb{R}^2$ can reconstruct any 2D vector losslessly, two axes cannot assign a unique one-hot coordinate to five non-orthogonal concepts, locking the representation into polysemantic mixtures. Projecting upward into an **overcomplete** dictionary ($M_{\\text{dict}} \\ge 5$, such as `2.5x` or `4x`) gives every pentagon feature an isolated basis atom so sparsity regularization can fire only the active concept. The honest engineering tradeoff is higher encoder-decoder matrix FLOPs and potential **feature splitting** when $M_{\\text{dict}}$ greatly exceeds $M$.",
      goal: {
        prompt: "Escape the entangled bottleneck so every one of the five packed features receives its own monosemantic dictionary slot.",
        hint: "If a `1x` basis in $\\mathbb{R}^2$ supplies only $2$ latent coordinates while $5$ independent sparse concepts live in superposition, how must dictionary slot count $M_{\\text{dict}}$ compare to $M = 5$?",
        check: (sim: LabL11Sim) => sim.view === "sae_tune" && Number(sim.dictExpansion) >= 2.5,
        progressText: (sim: LabL11Sim) => {
          const slots = sim.dictExpansion === "1" ? 2 : sim.dictExpansion === "4" ? 8 : 5;
          return `Width: ${sim.dictExpansion}x (${slots} slots for 5 features)`;
        }
      },
      bridgePages: [
        {
          id: "bridge-l11-2",
          kicker: "Upward Projection",
          title: "Why Overcomplete Dictionaries Untangle Superposition",
          body: "Step 1 showed how neural networks compress $M > D$ concepts downward into a narrow $D$-dimensional residual stream. Classic representation tools such as **PCA** (principal component analysis) or bottleneck autoencoders compress data even further, which worsens polysemantic mixing because independent ideas collide inside fewer axes.\n\nAn **overcomplete Sparse Autoencoder** runs in the opposite direction: it projects the residual state $z \\in \\mathbb{R}^D$ upward into a wider latent layer with $M_{\\text{dict}} > D$ units. By itself, an overcomplete layer could cheat by firing dense mixtures everywhere, so we pair upward expansion with a sparsity penalty that forces only a handful of dictionary slots to activate on each token. Next, you will test why a square `1x` basis fails to separate five packed concepts.",
          callout: "Upward expansion creates room for every hidden concept, while sparsity forces each slot to stay monosemantic."
        }
      ],
      formalization: {
        label: "Overcomplete SAE Encoder-Decoder",
        formula: "f = \\operatorname{ReLU}(W_e z + b_e), \\qquad \\hat{z} = W_d f + b_d, \\qquad M_{\\text{dict}} > D",
        citations: ["elhage2022superposition"]
      },
      microCheck: {
        question: "An engineer applies orthogonal rotation and whitening (PCA) to a $D = 2$ residual stream storing $M = 5$ superposed features, expecting the principal components to isolate the five concepts. Why must any invertible $D \\times D$ linear transform fail?",
        options: [
          "Any invertible $D \\times D$ map produces at most $D = 2$ coordinates, so by pigeonhole principle at least five concepts must still share overlapping axes.",
          "PCA requires the input features to be negative before computing covariance eigenvalues.",
          "Whitening scales all feature vectors to zero length whenever $M > D$.",
          "Orthogonal rotations destroy the norm of $z$, making exact reconstruction impossible."
        ],
        correctIndex: 0,
        hint: "How many coordinates does an invertible $D \\times D$ basis transform output compared to the $M = 5$ distinct concepts packed inside $z$?",
        explanation: "An invertible square transform preserves dimensionality $D = 2$, so it can yield at most two basis coordinates regardless of rotation or whitening. Assigning each of $M > D$ superposed concepts an isolated axis requires lifting into an overcomplete dictionary ($M_{\\text{dict}} \\ge M$) paired with sparsity."
      }
    },
    {
      id: "step-l11-lambda",
      title: "Tuning L1 Against Ghosts & Shrinkage",
      body: "Step 2 opened enough dictionary slots for all five concepts, yet room alone does not stop cross-talk from leaking across neighbors. On the right sweep chart in **SAE Sparsity** view, the baseline starts near $\\lambda = 0.04$: orange reconstruction MSE looks deceptively low (`0.014`), yet purple mean $L_0$ sits inflated at `1.88` and green feature recovery $F_1$ stalls at `62.3%`.\n\nTwo colleagues disagree on how to fix this: one argues that keeping $\\lambda$ near zero is optimal because MSE is tiny, while the other argues that maximizing $\\lambda$ as high as possible guarantees the cleanest monosemantic features. Test both extremes on the sweep and locate the balanced operating regime where feature recovery $F_1$ exceeds `68%` without starving real detections.",
      tryPrompt: "Falsify both extreme claims by locating the balanced regularization regime where feature recovery $F_1$ clears `68%` without flooding ghosts or starving true features.",
      presetPatch: { view: "sae_tune", featureCountM: 5, dictExpansion: "2.5", saeL1Lambda: 0.04 },
      visibleControls: ["view", "saeL1Lambda", "dictExpansion"],
      visibleLayers: ["sae"],
      focusHandles: ["lambda-handle"],
      takeaway: "An intermediate L1 threshold strips away cosine-interference ghost hits while preserving true feature recall before shrinkage sets in.",
      whyExplanation: "You just balanced precision against recall inside the SAE's proximal soft-threshold $f_i = \\max(0, W_i^\\top z - \\lambda)$. Because each active pentagon feature projects a positive `0.309` cross-talk bump onto adjacent units, tiny $\\lambda$ lets false-positive **ghost activations** fire (`L0 = 1.88`), while extreme $\\lambda$ subtracts too much from true unit-scale signals, creating **dead latents** and spiking MSE. Setting $\\lambda$ just above the `0.309` cross-talk floor clears ghosts and peaks $F_1$ near `74.1%`. The honest tradeoff is residual **amplitude shrinkage**: classic $L_1$ still shortens surviving vectors by $\\lambda$, motivating decoupled JumpReLU or Gated SAEs.",
      goal: {
        prompt: "Reach the balanced monosemantic regime where feature recovery $F_1$ exceeds `68%` without ghost floods or dead shrinkage.",
        hint: "Since an active pentagon feature projects a positive overlap of $\\cos(72^\\circ) \\approx 0.309$ onto its neighbors while its true amplitude is `1.0`, where should the soft-threshold $\\lambda$ sit between `0.0` and `0.8`?",
        check: (sim: LabL11Sim) => {
          const res = computeMultimodalRagAgentsAndSae({ saeL1Lambda: sim.saeL1Lambda, dictExpansion: Number(sim.dictExpansion) });
          return sim.view === "sae_tune" && sim.saeL1Lambda >= 0.26 && sim.saeL1Lambda <= 0.42 && res.saeF1 >= 0.68;
        },
        progressText: (sim: LabL11Sim) => {
          const res = computeMultimodalRagAgentsAndSae({ saeL1Lambda: sim.saeL1Lambda, dictExpansion: Number(sim.dictExpansion) });
          return `L1=${sim.saeL1Lambda.toFixed(2)} | F1=${(res.saeF1 * 100).toFixed(1)}% | L0=${res.saeMeanL0.toFixed(2)}`;
        }
      },
      bridgePages: [
        {
          id: "bridge-l11-3",
          kicker: "Threshold vs Bias",
          title: "Soft-Thresholding Ghost Activations vs Shrinkage",
          body: "Why can we not simply push the $L_1$ sparsity penalty as high as possible to get cleaner features? Unlike an ideal binary gate that silences only noise, the $L_1$ penalty $\\lambda \\sum_i |f_i|$ acts as a **soft-threshold** inside the encoder: $f_i = \\max(0, W_i^\\top z - \\lambda)$, subtracting the exact same offset $\\lambda$ from every slot.\n\nThat single knob creates a classic double-edged effect. Subtracting $\\lambda$ cleanly wipes out weak `0.309` cross-talk bumps from neighboring features, raising **precision** by eliminating ghost alarms. Yet the exact same subtraction taxes true active features (**amplitude shrinkage**), systematically shortening reconstructed vectors $\\hat{z}$ and eventually starving weaker detections into dead inactivity when $\\lambda$ grows too harsh. Next, you will test both extremes on the live sweep.",
          callout: "L1 regularization removes cross-talk noise but taxes true feature amplitudes by the exact same offset."
        }
      ],
      formalization: {
        label: "L1 Proximal Soft-Thresholding",
        formula: "f_i(z) = \\max\\!\\left(0,\\; W_i^T z - \\lambda\\right), \\qquad \\mathcal{L} = \\|z - \\hat{z}\\|_2^2 + \\lambda \\sum_i |f_i|",
        citations: ["elhage2022superposition"]
      },
      microCheck: {
        question: "Suppose an SAE trained on unit-amplitude pentagon features ($\\cos 72^\\circ = 0.309$) uses an $L_1$ soft-threshold $\\lambda = 0.35$. When a single ground-truth feature fires with amplitude `1.0`, what happens to its neighboring ghost pre-activations versus its own reconstructed amplitude?",
        options: [
          "Neighbors are zeroed (`0.309 - 0.35 < 0`), while the true feature is also shrunk from `1.0` down to `0.65`, creating systematic shrinkage bias in $\\hat{z}$.",
          "Neighbors are zeroed while the true feature stays exactly `1.0` with zero reconstruction MSE.",
          "Neighbors remain active at `0.309` because $L_1$ only penalizes the single largest activation.",
          "Both the true feature and its neighbors drop to `0.00` because `0.35` exceeds the pentagon's unit norm."
        ],
        correctIndex: 0,
        hint: "What does $f_i = \\max(0, u_i - 0.35)$ output for a neighbor pre-activation $u_{\\text{nbr}} = 0.309$ versus the active feature $u_{\\text{true}} = 1.0$?",
        explanation: "Soft-thresholding at $\\lambda = 0.35$ zeroes the neighbor cross-talk ($\\max(0, 0.309 - 0.35) = 0$), restoring precision, but simultaneously subtracts `0.35` from the true active slot ($\\max(0, 1.0 - 0.35) = 0.65$), leaving systematic amplitude shrinkage."
      }
    },
    {
      id: "step-l11-pareto",
      title: "L0-MSE Pareto Frontier & Steering",
      body: "Step 3 exposed both failure edges of $L_1$ regularization on separate curves; now switch to the **L0-MSE Pareto** view to see the full sparsity-versus-fidelity frontier on one plot. On the right, purple traces mean active count $L_0$ horizontally against reconstruction MSE vertically, with green dots marking the balanced **Pareto knee**. Starting at $\\lambda = 0.68$, the orange dot sits stranded high in the upper-left corner ($L_0 = 0.44$, MSE `0.260`), and on the left unit circle the blue recall dot for green Target Feature $F_0$ shrinks inward toward the center.\n\nA reviewer sees $L_0 = 0.44$ and argues that ultra-low active count makes this corner ideal for causal activation steering. Inspect the shrunken recall dot and elevated MSE to test that claim, then bring the orange operating point onto the green Pareto knee.",
      tryPrompt: "Falsify the ultra-low-$L_0$ claim by moving the active operating point out of the dead-latent corner onto the green Pareto knee to restore steering fidelity.",
      presetPatch: { view: "pareto", featureCountM: 5, dictExpansion: "2.5", saeL1Lambda: 0.68, steerFeatureIdx: "0" },
      visibleControls: ["view", "saeL1Lambda", "steerFeatureIdx"],
      visibleLayers: ["pareto"],
      focusHandles: ["pareto-lambda-handle"],
      takeaway: "The L0-versus-MSE Pareto knee delivers clean, monosemantic decoder directions without corrupting residual reconstruction during steering.",
      whyExplanation: "You just refuted single-metric SAE evaluation by navigating the $L_0$-versus-MSE frontier. Judging an SAE by low $L_0$ alone rewards dead latents and severe amplitude shrinkage (MSE `0.260`), which collapses the steering vector's recall dot inward and distorts residual geometry when adding $\\alpha W_{d,i}$. Conversely, judging by low MSE alone rewards dense ghost codes near $\\lambda = 0$. Operating on the green Pareto knee keeps codes sparse while preserving accurate residual geometry for causal interventions. The honest caveat is **feature absorption**: even at the knee, narrow sub-features can occasionally absorb a parent concept's firing to save $L_1$ cost.",
      goal: {
        prompt: "Position the orange operating point on the green Pareto knee where sparsity and reconstruction fidelity stay jointly balanced.",
        hint: "In the upper-left corner ($L_0 = 0.44$, MSE `0.260`), is the SAE suffering from ghost interference or over-shrinkage, and which direction along the purple curve trades a modest increase in $L_0$ for a sharp drop in MSE?",
        check: (sim: LabL11Sim) => sim.view === "pareto" && sim.saeL1Lambda >= 0.20 && sim.saeL1Lambda <= 0.40,
        progressText: (sim: LabL11Sim) => {
          const res = computeMultimodalRagAgentsAndSae({ saeL1Lambda: sim.saeL1Lambda, dictExpansion: Number(sim.dictExpansion) });
          return `L0=${res.saeMeanL0.toFixed(2)} | MSE=${res.saeReconMse.toFixed(3)} | F1=${(res.saeF1 * 100).toFixed(1)}%`;
        }
      },
      bridgePages: [
        {
          id: "bridge-l11-4",
          kicker: "Fair Benchmarking",
          title: "Evaluating Sparse Autoencoders on the Pareto Knee",
          body: "Step 3 showed why low MSE alone can hide dense ghost activations while low $L_0$ alone can hide dead latents. Comparing two SAE architectures at one fixed penalty is therefore confounded: one model might look cleaner purely because it spends twice as many active slots per token.\n\nTo eliminate that confounding trap, interpretability benchmarks sweep $\\lambda$ across its full range to trace the $L_0$-versus-MSE **Pareto frontier**. A genuinely superior SAE architecture (such as JumpReLU or TopK SAEs) shifts the entire curve downward and leftward, achieving lower reconstruction error at every sparsity budget and providing sharper isolated decoder vectors $W_{d,i}$ for causal steering. Next, you will test why the ultra-sparse corner fails steering.",
          callout: "A better SAE shifts the entire L0-versus-MSE Pareto frontier downward and leftward rather than winning on one metric alone."
        }
      ],
      formalization: {
        label: "Sparsity-Fidelity Pareto Frontier",
        formula: "\\min_{W_e, W_d} \\mathbb{E}\\|z - \\hat{z}\\|_2^2 \\quad \\text{s.t.} \\quad \\mathbb{E}\\|f(z)\\|_0 \\le L_0^{\\max}",
        citations: ["elhage2022superposition"]
      },
      microCheck: {
        question: "A colleague claims their new Sparse Autoencoder dominates yours because its reconstruction MSE is `0.014` compared to your `0.064`, without reporting mean active count $L_0$. What critical confound makes that single-number comparison invalid?",
        options: [
          "An autoencoder can trivially achieve near-zero MSE by weakening sparsity ($\\lambda \\to 0$), reconstructing accurately only by leaving dense polysemantic ghost activations switched on.",
          "Reconstruction MSE is mathematically independent of $\\lambda$ once dictionary width exceeds $2D$.",
          "Lower MSE always implies fewer active slots $L_0$ because dead latents reduce reconstruction error.",
          "MSE can only be compared across models that share the exact same number of transformer layers."
        ],
        correctIndex: 0,
        hint: "What happens to MSE and $L_0$ if you turn off the sparsity penalty completely ($\\lambda = 0$) in an overcomplete autoencoder?",
        explanation: "Because MSE and $L_0$ trade off directly along the Pareto frontier, an SAE can beat another on MSE purely by spending a much higher $L_0$ (activating dense ghost codes). Only plotting the full $L_0$-versus-MSE curve proves true Pareto dominance."
      }
    }
  ],

  masteryQuiz: [
    {
      id: "quiz-l11-capacity",
      title: "Superposition Capacity & Co-Activation",
      question: "A transformer residual stream of width $D = 1024$ stores tens of thousands of concepts in superposition. Suppose a new domain causes `50%` of those concepts to fire simultaneously on every token instead of `0.1%`. What happens to superposition's loss optimum?",
      options: [
        "Superposition packs even more features per dimension because frequent co-activations average out interference noise.",
        "Frequent co-activations make cross-talk error $O(\\langle W_i, W_j \\rangle^2)$ prohibitively costly, pushing gradient descent to abandon superposition and allocate orthogonal axes only to the top $D$ features.",
        "Increasing co-activation density automatically widens the residual stream dimension $D$ during backpropagation.",
        "ReLU nonlinearities cancel positive dot products more strongly whenever many features fire at once."
      ],
      correctIndex: 1,
      hint: "In the toy superposition phase diagram, how does co-activation probability $(1 - S)^2$ scale as feature density increases?",
      explanation: "Sparsity is the engine of superposition: when features rarely co-occur ($S \\to 1$), pairwise interference probability $(1-S)^2$ vanishes and packing $M \\gg D$ nearly orthogonal directions pays off. When features fire densely, simultaneous interference dominates the loss, collapsing the optimum back toward $D$ dedicated orthogonal axes."
    },
    {
      id: "quiz-l11-pentagon",
      title: "Linear vs ReLU Zero-Interference Capacity",
      question: "In $\\mathbb{R}^2$, why can a ReLU layer with non-negative feature amplitudes store up to $M = 4$ features with zero positive cross-talk before interference turns on at $M = 5$, whereas a purely linear readout hits interference already at $M = 3$?",
      options: [
        "Because ReLU adds two extra orthogonal basis dimensions outside the 2D plane.",
        "Because linear readouts cannot represent unit vectors of Euclidean length `1.0`.",
        "Because ReLU clips negative dot products ($\\langle +e_k, -e_k \\rangle = -1$) to zero, doubling zero-leakage capacity from $D = 2$ orthogonal axes to $2D = 4$ signed axes before $M = 5$ squeezes spacing to $72^\\circ$.",
        "Because ReLU sets $\\cos(72^\\circ) = 0$ while keeping $\\cos(90^\\circ) = 0.309$."
      ],
      correctIndex: 2,
      hint: "What happens to the dot product of opposite unit vectors $+e_1$ and $-e_1$ under a linear readout versus after applying $\\operatorname{ReLU}(\\cdot) = \\max(0, \\cdot)$?",
      explanation: "A linear readout requires $\\langle W_i, W_j \\rangle = 0$, capping zero-interference capacity at $M = D = 2$. With non-negative activations and ReLU, antipodal vectors ($180^\\circ$ apart) yield dot product $-1$, which ReLU zeroes cleanly, doubling zero-leakage capacity to $2D = 4$ until $M = 5$ forces $72^\\circ$ spacing ($\\cos 72^\\circ \\approx 0.309$)."
    },
    {
      id: "quiz-l11-ghosts",
      title: "Why Decoder Norm Constraints Matter in SAEs",
      question: "An engineer trains an overcomplete $L_1$ Sparse Autoencoder $\\mathcal{L} = \\|z - W_d f\\|_2^2 + \\lambda \\|f\\|_1$ but forgets to constrain decoder column norms $\\|W_{d,i}\\|_2 = 1$. How can gradient descent cheat the $L_1$ penalty without actually making codes sparse?",
      options: [
        "By scaling encoder activations $f_i$ down by a huge factor $c \\gg 1$ (shrinking $\\lambda \\|f\\|_1 \\to 0$) while scaling decoder columns $W_{d,i}$ up by $c$ so the product $W_d f$ stays identical.",
        "By setting all decoder columns $W_{d,i} = 0$ so reconstruction MSE vanishes identically.",
        "By converting the overcomplete dictionary back into a square `1x` PCA basis.",
        "By flipping the sign of $\\lambda$ so the loss rewards larger active counts $L_0$."
      ],
      correctIndex: 0,
      hint: "What happens to both $\\|z - (c W_d)(f / c)\\|_2^2$ and $\\lambda \\|f / c\\|_1$ as the rescaling factor $c \\to \\infty$?",
      explanation: "Without unit-norm decoder constraints, rescaling $W_d \\leftarrow c W_d$ and $f \\leftarrow f / c$ leaves reconstruction $W_d f$ completely unchanged while driving the sparsity penalty $\\lambda \\|f\\|_1 / c \\to 0$. Constraining $\\|W_{d,i}\\|_2 = 1$ closes that degeneracy."
    },
    {
      id: "quiz-l11-shrinkage",
      title: "JumpReLU vs Classic L1 Soft-Thresholding",
      question: "Why do frontier JumpReLU SAEs ($f_i = u_i \\cdot \\mathbb{I}[u_i > \\theta_i]$) shift the $L_0$-versus-MSE Pareto frontier downward and leftward compared to classic $L_1$ SAEs ($f_i = \\max(0, u_i - \\lambda)$)?",
      options: [
        "Because JumpReLU uses an undercomplete bottleneck ($M_{\\text{dict}} < D$) that eliminates dead latents automatically.",
        "Because JumpReLU removes all ReLU nonlinearities so the encoder becomes purely linear.",
        "Because JumpReLU increases active feature count $L_0$ on every token to force lower MSE.",
        "Because JumpReLU decouples support detection (gating out cross-talk below $\\theta_i$) from amplitude estimation, eliminating the systematic $-\\lambda$ shrinkage bias on active features."
      ],
      correctIndex: 3,
      hint: "What output amplitude does a true feature with pre-activation $u_i = 1.0 > \\theta_i = 0.35$ keep under JumpReLU versus soft-thresholding?",
      explanation: "Classic $L_1$ soft-thresholding subtracts $\\lambda$ from every surviving activation, biasing amplitudes low and inflating MSE. JumpReLU zeroes sub-threshold ghost cross-talk below $\\theta_i$ while passing active amplitudes above $\\theta_i$ through unshrunk, strictly improving MSE at the same $L_0$."
    },
    {
      id: "quiz-l11-steering",
      title: "Causal Activation Steering vs Raw Neurons",
      question: "You want to steer a language model to write safer code without changing its tone or programming language. Why does adding a monosemantic SAE decoder vector $\\alpha W_{d,i}$ selected at the Pareto knee outperform boosting a raw hidden neuron?",
      options: [
        "Raw hidden neurons are frozen after pretraining and cannot be perturbed during a forward pass.",
        "SAE decoder vectors always lie orthogonal to every other concept in $\\mathbb{R}^D$, guaranteeing zero interference in any dimension.",
        "Raw neurons are often polysemantic (mixing unrelated concepts on one coordinate), whereas a knee-point SAE decoder column isolates a single coherent concept direction for targeted intervention.",
        "Adding $\\alpha W_{d,i}$ skips all remaining transformer layers and edits output token probabilities directly."
      ],
      correctIndex: 2,
      hint: "What collateral side effects appear if one raw hidden neuron fires for both code safety and an unrelated stylistic feature?",
      explanation: "Because superposition packs multiple unrelated concepts onto individual raw neurons, boosting a polysemantic neuron shifts all of them at once. Clamping or adding an isolated monosemantic SAE decoder column $W_{d,i}$ from the Pareto knee steers the intended concept with far less collateral drift."
    }
  ],

  diveDeeper: [
    {
      id: "dd-intro-l11-puzzle",
      slideIds: ["intro-0-overview", "intro-l11-puzzle"],
      title: "Johnson-Lindenstrauss Geometry and Exponential Feature Packing",
      category: "theory",
      markdown: "Elhage et al. [@elhage2022superposition] showed why superposition scales explosively in high-dimensional residual streams. By the Johnson-Lindenstrauss lemma (and spherical code packing bounds), an $\\mathbb{R}^D$ space holds not just $D$ orthogonal vectors, but exponentially many ($\\exp(c \\epsilon^2 D)$) unit vectors whose pairwise dot products all satisfy $|\\langle W_i, W_j \\rangle| \\le \\epsilon$. For $D = 4096$ and $\\epsilon = 0.1$, that exponential budget easily accommodates millions of nearly orthogonal concepts, while our 2D pentagon ($72^\\circ$, $\\cos 72^\\circ \\approx 0.309$) exposes the exact same geometry in human-readable form.",
      formula: "M_{\\text{pack}}(\\epsilon, D) = \\Omega\\!\\left(\\exp(c \\epsilon^2 D)\\right), \\qquad |\\langle W_i, W_j \\rangle| \\le \\epsilon",
      citations: ["elhage2022superposition"]
    },
    {
      id: "dd-intro-l11-orthogonal",
      slideId: "intro-l11-orthogonal",
      title: "Phase Diagram of Superposition vs Feature Sparsity",
      category: "theory",
      markdown: "Superposition is governed by a sharp phase transition in feature density $1 - S$ (where $S$ is the probability a feature is zero) and feature importance [@elhage2022superposition]. When features are dense ($S \\approx 0$), frequent co-activations make cross-talk error $O(\\langle W_i, W_j \\rangle^2)$ prohibitively costly, so gradient descent allocates dedicated orthogonal axes to the most important $D$ features and ignores the rest. As sparsity rises ($S \\to 1$), co-activation probability $(1-S)^2$ vanishes quadratically, flipping the loss optimum into symmetric polytope packing.",
      formula: "\\mathcal{L}(W) = \\mathbb{E}_{a}\\!\\left\\| a - \\operatorname{ReLU}(W^\\top W a + b) \\right\\|_2^2, \\qquad P(a_i > 0 \\land a_j > 0) = (1 - S)^2",
      citations: ["elhage2022superposition"]
    },
    {
      id: "dd-intro-l11-sae",
      slideId: "intro-l11-sae",
      title: "Sparse Dictionary Learning and Linear Representation Hypothesis",
      category: "architecture",
      markdown: "Sparse Autoencoders operationalize classical sparse coding (Olshausen and Field) inside modern transformer residual streams [@elhage2022superposition; @vaswani2017attention]. Under the linear representation hypothesis, each residual activation decomposes as a sparse linear combination $z \\approx \\sum_i f_i W_{d,i}$ of monosemantic directions. Training an overcomplete encoder-decoder with unit-norm decoder columns $\\|W_{d,i}\\|_2 = 1$ prevents the network from cheating the $L_1$ penalty by shrinking encoder outputs $f_i$ while scaling decoder norms up.",
      formula: "\\mathcal{L}_{\\text{SAE}}(z) = \\|z - (W_d f + b_d)\\|_2^2 + \\lambda \\|f\\|_1, \\qquad \\text{s.t. } \\|W_{d,i}\\|_2 = 1",
      citations: ["elhage2022superposition", "vaswani2017attention"]
    },
    {
      id: "dd-intro-l11-pareto",
      slideId: "intro-l11-pareto",
      title: "Causal Activation Steering and Downstream Circuit Attribution",
      category: "systems",
      markdown: "Once an SAE near the $L_0$-MSE Pareto knee extracts clean monosemantic directions, mechanistic interpretability pipelines can move from passive correlation to **causal intervention** [@elhage2022superposition; @olsson2022induction]. Replacing or clamping a single latent slot $f_i \\leftarrow c$ injects $\\Delta z = (c - f_i) W_{d,i}$ into the residual stream during a live forward pass. Measuring downstream logit shifts verifies whether slot $i$ causally drives a behavior (such as code refusal or sycophancy) rather than merely correlating with it.",
      formula: "z_{\\text{steered}} = z + \\alpha \\, \\hat{r}_i \\, W_{d,i}, \\qquad \\Delta \\text{logit} = W_U \\left(\\text{Layer}_{\\ell:L}(z_{\\text{steered}}) - \\text{Layer}_{\\ell:L}(z)\\right)",
      citations: ["elhage2022superposition", "olsson2022induction"]
    },
    {
      id: "dd-bridge-l11-1",
      slideId: "bridge-l11-1",
      title: "Tammes Problem, Welch Bounds, and Equiangular Tight Frames",
      category: "theory",
      markdown: "Packing $M$ unit vectors into $\\mathbb{R}^D$ to minimize worst-case pairwise interference $\\max_{i \\neq j} |\\langle W_i, W_j \\rangle|$ is a classical geometry problem governed by the **Welch bound**. Whenever equality is achieved, the vectors form an **equiangular tight frame** (ETF) such as an equilateral triangle in 2D, a tetrahedron in 3D, or a regular pentagon for non-negative ReLU activations in 2D [@elhage2022superposition]. Even in noisy SGD training, toy superposition networks spontaneously converge to these exact geometric equilibria.",
      formula: "\\max_{i \\neq j} |\\langle W_i, W_j \\rangle| \\ge \\sqrt{\\frac{M - D}{D(M - 1)}}",
      citations: ["elhage2022superposition"]
    },
    {
      id: "dd-step-l11-pack",
      slideId: "step-l11-pack",
      title: "Signed ReLU Capacity (2D) vs Unsigned Positive Cross-Talk",
      category: "theory",
      markdown: "A subtle distinction separates linear interference from ReLU interference [@elhage2022superposition]. Linear readouts require pairwise inner products to vanish identically ($\\langle W_i, W_j \\rangle = 0$), capping zero-interference capacity in $\\mathbb{R}^D$ at $M = D$. With non-negative amplitudes $a_i \\ge 0$ and ReLU activation $\\max(0, \\cdot)$, antipodal pairs ($+e_k, -e_k$) have dot product $-1$, which ReLU zeroes cleanly, doubling zero-leakage capacity to $M = 2D$ (`4` features in 2D). The fifth feature ($M = 5$) is therefore the exact threshold where positive cross-talk turns nonzero.",
      formula: "\\max_{i \\neq j} \\operatorname{ReLU}(\\langle W_i, W_j \\rangle) = 0 \\iff M \\le 2D \\quad (M \\le 4 \\text{ in } \\mathbb{R}^2)",
      citations: ["elhage2022superposition"]
    },
    {
      id: "dd-bridge-l11-2",
      slideId: "bridge-l11-2",
      title: "Why Overcomplete Expansion Beats Orthogonal Basis Rotation",
      category: "architecture",
      markdown: "Any invertible linear change of basis (such as PCA, ICA on square matrices, or orthogonal rotations of the residual stream) preserves the exact number of coordinates $D$. Because real language models store $M \\gg D$ features in superposition [@elhage2022superposition], no square rotation can align one axis with every concept. Overcomplete dictionary learning lifts activations to $M_{\\text{dict}} = k D$ (often $k \\in [4, 64]$ in frontier LLMs), trading wider matrix multiplications for a non-orthogonal dictionary where every true feature can own a dedicated atom.",
      formula: "W_e \\in \\mathbb{R}^{M_{\\text{dict}} \\times D}, \\quad W_d \\in \\mathbb{R}^{D \\times M_{\\text{dict}}}, \\quad M_{\\text{dict}} \\ge M_{\\text{true}} > D",
      citations: ["elhage2022superposition"]
    },
    {
      id: "dd-step-l11-expand",
      slideId: "step-l11-expand",
      title: "Feature Splitting and Dictionary Width Scaling",
      category: "systems",
      markdown: "Expanding SAE dictionary width $M_{\\text{dict}}$ from undercomplete (`1x`) to matching capacity (`2.5x`, `5` slots) unlocks monosemantic recovery in our toy pentagon. In real LLMs, expanding further (such as `4x`, `16x`, or `64x`) reveals **feature splitting**: a single coarse feature (like \"mathematical notation\") splits into finer sub-features (like \"integral signs\" and \"matrix brackets\") while overall reconstruction loss drops smoothly as a scaling law [@kaplan2020scaling; @elhage2022superposition]. Excess slots beyond true ground-truth concepts either stay unused or split high-frequency concepts.",
      formula: "\\text{Loss}(M_{\\text{dict}}, L_0) \\approx \\mathcal{L}_\\infty + A \\, M_{\\text{dict}}^{-\\alpha} + B \\, L_0^{-\\beta}",
      citations: ["elhage2022superposition", "kaplan2020scaling"]
    },
    {
      id: "dd-bridge-l11-3",
      slideId: "bridge-l11-3",
      title: "L1 Shrinkage Bias vs JumpReLU Straight-Through Estimators",
      category: "architecture",
      markdown: "The core weakness of classic $L_1$ SAEs is that one scalar $\\lambda$ couples support detection (which features fired) with amplitude estimation (how strongly they fired), biasing active amplitudes downward by $\\lambda$. Frontier architectures break this coupling using **Gated SAEs**, **TopK SAEs**, or **JumpReLU SAEs** ($f_i = u_i \\cdot \\mathbb{I}[u_i > \\theta_i]$) [@elhage2022superposition]. Because the step function $\\mathbb{I}[u > \\theta]$ has zero derivative almost everywhere, training per-feature thresholds $\\theta_i$ uses a smooth straight-through estimator (a kernel density pulse of bandwidth $\\varepsilon$) to optimize direct $L_0$ sparsity without shrinking active magnitudes.",
      formula: "\\operatorname{JumpReLU}_\\theta(u) = u \\cdot \\mathbb{I}[u > \\theta], \\qquad \\frac{\\partial \\mathbb{I}[u > \\theta]}{\\partial \\theta} \\approx -\\frac{1}{\\varepsilon} K\\!\\left(\\frac{u - \\theta}{\\varepsilon}\\right)",
      citations: ["elhage2022superposition"]
    },
    {
      id: "dd-step-l11-lambda",
      slideId: "step-l11-lambda",
      title: "Dead Latent Resampling and Support Recovery F1",
      category: "systems",
      markdown: "Evaluating feature recovery on synthetic ground-truth superposition uses precision (fraction of firing SAE slots that correspond to truly active concepts) and recall (fraction of active concepts caught by the SAE), summarized by their harmonic mean $F_1$ [@elhage2022superposition]. When $\\lambda$ pushes encoder bias too negative, units receive zero gradient across entire epochs and become **dead latents**. Production SAE training combats dead latents via auxiliary ghost-gradient losses or periodic resampling of dead encoder directions toward high-reconstruction-error residual vectors.",
      formula: "\\text{F1}(\\lambda) = \\frac{2 \\cdot \\text{Prec}(\\lambda) \\cdot \\text{Rec}(\\lambda)}{\\text{Prec}(\\lambda) + \\text{Rec}(\\lambda)}, \\qquad \\nabla_{W_{e,i}} \\mathcal{L} = 0 \\text{ whenever } W_{e,i}^\\top z + b_{e,i} \\le 0",
      citations: ["elhage2022superposition"]
    },
    {
      id: "dd-bridge-l11-4",
      slideId: "bridge-l11-4",
      title: "Cross-Entropy Loss Recovered vs L0 Benchmarking Protocol",
      category: "systems",
      markdown: "In full-scale transformers, raw vector MSE is supplemented by **cross-entropy loss recovered**: splicing $\\hat{z}$ back into the live transformer forward pass and measuring how close next-token cross-entropy remains to the unmodified model compared to zero-ablation [@vaswani2017attention; @elhage2022superposition]. Plotting CE-loss-recovered (or MSE) against mean $L_0$ prevents cherry-picking dense, non-sparse models and reveals strict Pareto dominance between competing dictionary architectures.",
      formula: "\\text{CE Recovered} = \\frac{\\mathcal{L}_{\\text{zero}} - \\mathcal{L}_{\\text{SAE}}}{\\mathcal{L}_{\\text{zero}} - \\mathcal{L}_{\\text{clean}}} \\in [0, 1]",
      citations: ["elhage2022superposition", "vaswani2017attention"]
    },
    {
      id: "dd-step-l11-pareto",
      slideId: "step-l11-pareto",
      title: "Feature Absorption, Transcoders, and Sparse Circuit Graphs",
      category: "architecture",
      markdown: "Even along the $L_0$-MSE Pareto knee, SAEs exhibit subtle failure modes such as **feature absorption**, where a specific sub-feature (e.g., \"starts with letter S\" plus \"snake\") absorbs a parent concept's firing to save $L_1$ cost, causing recall holes during steering. Pairing knee-point SAEs and MLP **transcoders** (which map layer inputs directly to sparse MLP outputs) with circuit attribution (such as induction circuits in [@olsson2022induction] and Lab L.13) decomposes opaque dense transformers into sparse, human-auditable graphs of interacting monosemantic features.",
      formula: "z^{(\\ell+1)} = z^{(\\ell)} + \\sum_{h} \\text{Attn}_h(W_d f^{(\\ell)}) + \\text{MLP}(W_d f^{(\\ell)})",
      citations: ["elhage2022superposition", "olsson2022induction"]
    }
  ],

  getHandles: (safe: SafeRect, state: LabRenderState<LabL11Sim>): DragHandle[] => {
    syncSimWithParams(state.sim, state.params);
    const sim = state.sim;
    const panels = computeResponsiveTwoPanels(safe, true, true);

    if (sim.view === "superposition") {
      const innerLeft = getPanelInnerRect(panels.left);
      const { cx, cy, radius } = getCircleGeometry(innerLeft);
      const angle = (2 * Math.PI) / sim.featureCountM;
      return [
        {
          id: "pack-handle",
          x: cx + Math.cos(angle) * radius,
          y: cy + Math.sin(angle) * radius,
          radius: 10,
          label: panels.left.h < 120 ? undefined : `M=${sim.featureCountM}`
        }
      ];
    }

    const innerRight = getPanelInnerRect(panels.right);
    const { gx, gy, gw, gh } = getSaePlotRect(innerRight);

    if (sim.view === "sae_tune") {
      return [
        {
          id: "lambda-handle",
          x: clamp(gx + (sim.saeL1Lambda / 0.8) * gw, gx + 6, gx + gw - 6),
          y: clamp(gy + gh * 0.72, gy + 16, gy + gh - 6),
          radius: 10,
          label: `lam=${sim.saeL1Lambda.toFixed(2)}`
        }
      ];
    }

    const res = computeMultimodalRagAgentsAndSae({ saeL1Lambda: sim.saeL1Lambda, dictExpansion: Number(sim.dictExpansion) });
    const px = clamp(gx + (res.saeMeanL0 / 2.2) * gw, gx + 8, gx + gw - 8);
    const py = clamp(gy + gh - clamp(res.saeReconMse / 0.36, 0, 1) * gh, gy + 14, gy + gh - 8);
    return [
      {
        id: "pareto-lambda-handle",
        x: px,
        y: py,
        radius: 10,
        label: `lam=${sim.saeL1Lambda.toFixed(2)}`
      }
    ];
  },

  onDrag: (handleId: string, pointer: PointerCtx, sim: LabL11Sim) => {
    const panels = computeResponsiveTwoPanels(pointer.safe, true, true);
    if (handleId === "pack-handle") {
      const innerLeft = getPanelInnerRect(panels.left);
      const { cx, cy } = getCircleGeometry(innerLeft);
      let angle = Math.atan2(pointer.y - cy, pointer.x - cx);
      if (angle <= 0) angle += 2 * Math.PI;
      const rawM = Math.round((2 * Math.PI) / Math.max(0.5, angle));
      const nextM = clamp(rawM, 2, 8);
      sim.featureCountM = nextM;
      sim.lastParamsKey = makeParamsKey(sim);
      pointer.setParam?.("featureCountM", nextM);
      return;
    }

    const innerRight = getPanelInnerRect(panels.right);
    const { gx, gw } = getSaePlotRect(innerRight);

    if (handleId === "lambda-handle") {
      const t = clamp((pointer.x - gx) / Math.max(20, gw), 0, 1);
      const nextLam = clamp(Math.round((t * 0.8) / 0.02) * 0.02, 0.0, 0.8);
      sim.saeL1Lambda = Number(nextLam.toFixed(2));
      sim.lastParamsKey = makeParamsKey(sim);
      pointer.setParam?.("saeL1Lambda", sim.saeL1Lambda);
      return;
    }

    if (handleId === "pareto-lambda-handle") {
      // Moving right increases L0 (decreases lambda); moving left decreases L0 (increases lambda)
      const t = clamp((pointer.x - gx) / Math.max(20, gw), 0, 1);
      const nextLam = clamp(Math.round(((1 - t) * 0.8) / 0.02) * 0.02, 0.0, 0.8);
      sim.saeL1Lambda = Number(nextLam.toFixed(2));
      sim.lastParamsKey = makeParamsKey(sim);
      pointer.setParam?.("saeL1Lambda", sim.saeL1Lambda);
    }
  },

  draw: (ctx: CanvasRenderingContext2D, safe: SafeRect, state: LabRenderState<LabL11Sim>) => {
    syncSimWithParams(state.sim, state.params);
    const sim = state.sim;
    const res = computeMultimodalRagAgentsAndSae({ saeL1Lambda: sim.saeL1Lambda, dictExpansion: Number(sim.dictExpansion) });
    const poly = computePolygonInterference(sim.featureCountM);

    const panels = computeResponsiveTwoPanels(safe, true, true);
    const leftTitle =
      sim.view === "superposition"
        ? `Feature Packing (M=${sim.featureCountM} in D=2)`
        : sim.view === "sae_tune"
        ? `SAE Dictionary (${sim.dictExpansion}x Width)`
        : `Steering Clarity (Feature F${sim.steerFeatureIdx})`;
    const rightTitle =
      sim.view === "superposition"
        ? "Cosine Interference Across Features"
        : sim.view === "sae_tune"
        ? "L1 Sweep: F1, Sparsity L0 & MSE"
        : "L0-vs-MSE Pareto Frontier";

    const left = drawPanelFrame(ctx, panels.left.x, panels.left.y, panels.left.w, panels.left.h, leftTitle, undefined, PALETTE.blue);
    const right = drawPanelFrame(ctx, panels.right.x, panels.right.y, panels.right.w, panels.right.h, rightTitle, undefined, PALETTE.purple);

    const compactL = left.w < 260 || left.h < 180;
    const compactR = right.w < 260 || right.h < 180;

    if (sim.view === "superposition") {
      // Left: Unit circle polygon packing + recovered SAE recall overlay
      ctx.save();
      ctx.beginPath();
      ctx.rect(left.x, left.y, left.w, left.h);
      ctx.clip();

      const { cx, cy, radius } = getCircleGeometry(left);
      ctx.strokeStyle = PALETTE.line;
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.arc(cx, cy, radius, 0, Math.PI * 2);
      ctx.stroke();

      poly.vectors.forEach((v) => {
        const vx = cx + v.x * radius;
        const vy = cy + v.y * radius;
        ctx.strokeStyle = PALETTE.blue;
        ctx.lineWidth = 1.8;
        ctx.beginPath();
        ctx.moveTo(cx, cy);
        ctx.lineTo(vx, vy);
        ctx.stroke();

        ctx.fillStyle = PALETTE.blue;
        ctx.beginPath();
        ctx.arc(vx, vy, 4.2, 0, Math.PI * 2);
        ctx.fill();

        const lblPad = left.h < 90 ? 8 : compactL ? 10 : 14;
        const lx = cx + v.x * (radius + lblPad);
        const ly = cy + v.y * (radius + lblPad);
        ctx.fillStyle = PALETTE.ink;
        ctx.font = compactL ? "8.5px sans-serif" : "10px sans-serif";
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillText(v.label, lx, ly);
      });

      if (sim.featureCountM === 5) {
        res.recoveredVectors.forEach((v) => {
          const rx = cx + v.x * radius * 0.85;
          const ry = cy + v.y * radius * 0.85;
          ctx.fillStyle = PALETTE.green;
          ctx.beginPath();
          ctx.arc(rx, ry, 3.4, 0, Math.PI * 2);
          ctx.fill();
        });
      }

      ctx.fillStyle = PALETTE.sub;
      ctx.font = compactL ? "9px sans-serif" : "10px sans-serif";
      ctx.textAlign = "center";
      ctx.textBaseline = "alphabetic";
      ctx.fillText(
        compactL
          ? `${poly.angleDeg.toFixed(0)} deg | +cos ${poly.maxPosCos.toFixed(3)}`
          : `Spacing: ${poly.angleDeg.toFixed(1)} deg | Max +cos: ${poly.maxPosCos.toFixed(3)}`,
        cx,
        left.y + left.h - 6
      );
      ctx.restore();

      // Right: Pairwise interference bars from F0 to Fi
      ctx.save();
      ctx.beginPath();
      ctx.rect(right.x, right.y, right.w, right.h);
      ctx.clip();

      const bx = right.x + 8;
      const bw = Math.max(60, right.w - 16);
      const count = poly.vectors.length;
      const twoCol = right.h < 85 && count > 3;
      const cols = twoCol ? 2 : 1;
      const colGap = 12;
      const colW = twoCol ? Math.max(40, (bw - colGap) / 2) : bw;
      const rowsPerCol = Math.ceil(count / cols);
      const rowStep = twoCol
        ? Math.max(9.5, (right.h - 20) / rowsPerCol)
        : Math.max(12, Math.min(24, (right.h - 28) / count));
      const labelW = twoCol ? 26 : 28;
      const valW = twoCol ? 32 : 42;
      const trackW = Math.max(18, colW - labelW - valW - 8);

      poly.vectors.forEach((v, i) => {
        const colIdx = twoCol ? Math.floor(i / rowsPerCol) : 0;
        const rowIdx = twoCol ? i % rowsPerCol : i;
        const cx0 = bx + colIdx * (colW + colGap);
        const ry = right.y + (twoCol ? 4 : 6) + rowIdx * rowStep;
        const barH = Math.max(5, rowStep - (twoCol ? 4 : 5));
        const dot = Math.max(0, poly.vectors[0].x * v.x + poly.vectors[0].y * v.y);

        ctx.fillStyle = PALETTE.ink;
        ctx.font = twoCol ? "8px monospace" : "9px monospace";
        ctx.textAlign = "left";
        ctx.textBaseline = "middle";
        ctx.fillText(`F0.${v.label}`, cx0, ry + barH * 0.5);

        ctx.fillStyle = PALETTE.soft;
        ctx.fillRect(cx0 + labelW, ry, trackW, barH);
        ctx.fillStyle = i === 0 ? PALETTE.blue : dot > 0.01 ? PALETTE.orange : PALETTE.green;
        ctx.fillRect(cx0 + labelW, ry, clamp(dot, 0, 1) * trackW, barH);

        ctx.fillStyle = PALETTE.sub;
        ctx.textAlign = "right";
        ctx.fillText(dot.toFixed(3), cx0 + colW, ry + barH * 0.5);
      });

      ctx.fillStyle = PALETTE.sub;
      ctx.font = compactR ? "9px sans-serif" : "9.5px sans-serif";
      ctx.textAlign = "left";
      ctx.textBaseline = "alphabetic";
      ctx.fillText(
        poly.maxPosCos > 0.01
          ? `Superposition active: positive overlap ${poly.maxPosCos.toFixed(3)}`
          : "Orthogonal regime: zero positive interference",
        bx,
        right.y + right.h - 6
      );
      ctx.restore();
    } else if (sim.view === "sae_tune") {
      // Left: Overcomplete Dictionary Slots (2 vs 5 vs 8 slots) + per-feature recall bars
      ctx.save();
      ctx.beginPath();
      ctx.rect(left.x, left.y, left.w, left.h);
      ctx.clip();

      const slotCount = sim.dictExpansion === "1" ? 2 : sim.dictExpansion === "4" ? 8 : 5;
      const bx = left.x + 8;
      const bw = Math.max(60, left.w - 16);
      const numRows = 5;
      const twoCol = left.h < 95;
      const colGap = 12;
      const colW = twoCol ? Math.max(40, (bw - colGap) / 2) : bw;
      const rowsPerCol = twoCol ? 3 : numRows;
      const rowStep = twoCol
        ? Math.max(11, (left.h - 22) / rowsPerCol)
        : Math.max(14, Math.min(24, (left.h - 38) / numRows));
      const labelW = twoCol ? 22 : 32;
      const valW = twoCol ? 32 : 42;
      const trackW = Math.max(20, colW - labelW - valW - 8);

      for (let i = 0; i < numRows; i++) {
        const colIdx = twoCol ? Math.floor(i / rowsPerCol) : 0;
        const rowIdx = twoCol ? i % rowsPerCol : i;
        const cx0 = bx + colIdx * (colW + colGap);
        const ry = left.y + (twoCol ? 4 : 6) + rowIdx * rowStep;
        const barH = Math.max(6, rowStep - (twoCol ? 4 : 5));
        const recVec = res.recoveredVectors[i];
        const effectiveRecall = Math.hypot(recVec.x, recVec.y);
        const dead = effectiveRecall < 0.35;

        ctx.fillStyle = PALETTE.ink;
        ctx.font = twoCol ? "8.5px monospace" : "9.5px monospace";
        ctx.textAlign = "left";
        ctx.textBaseline = "middle";
        ctx.fillText(`F${i}`, cx0, ry + barH * 0.5);

        ctx.fillStyle = PALETTE.soft;
        ctx.fillRect(cx0 + labelW, ry, trackW, barH);
        ctx.fillStyle = slotCount === 2 ? PALETTE.orange : dead ? PALETTE.red : PALETTE.green;
        ctx.fillRect(cx0 + labelW, ry, clamp(effectiveRecall, 0, 1) * trackW, barH);

        ctx.fillStyle = PALETTE.sub;
        ctx.textAlign = "right";
        ctx.fillText(`${(effectiveRecall * 100).toFixed(0)}%`, cx0 + colW, ry + barH * 0.5);
      }

      ctx.fillStyle = slotCount === 2 ? PALETTE.orange : PALETTE.ink;
      ctx.font = compactL ? "9px sans-serif" : "10px sans-serif";
      ctx.textAlign = "left";
      ctx.textBaseline = "alphabetic";
      ctx.fillText(
        slotCount === 2
          ? "1x bottleneck (2 slots < 5 features): mixed!"
          : `${slotCount} SAE slots active | F1: ${(res.saeF1 * 100).toFixed(1)}%`,
        bx,
        left.y + left.h - 6
      );
      ctx.restore();

      // Right: L1 Lambda Sweep (F1, MSE*2.5, L0/5)
      ctx.save();
      ctx.beginPath();
      ctx.rect(right.x, right.y, right.w, right.h);
      ctx.clip();

      const { gx, gy, gw, gh } = getSaePlotRect(right);
      ctx.fillStyle = "#f8fafc";
      ctx.strokeStyle = PALETTE.line;
      ctx.lineWidth = 1;
      ctx.fillRect(gx, gy, gw, gh);
      ctx.strokeRect(gx, gy, gw, gh);

      const drawCurve = (getter: (pt: SaeCurvePoint) => number, color: string) => {
        ctx.strokeStyle = color;
        ctx.lineWidth = 2.1;
        ctx.beginPath();
        res.saeCurve.forEach((pt, idx) => {
          const px = gx + (pt.lambda / 0.8) * gw;
          const py = gy + gh - clamp(getter(pt), 0, 1) * gh;
          if (idx === 0) ctx.moveTo(px, py);
          else ctx.lineTo(px, py);
        });
        ctx.stroke();
      };
      drawCurve((pt) => pt.f1, PALETTE.green);
      drawCurve((pt) => pt.mse * 2.5, PALETTE.orange);
      drawCurve((pt) => pt.l0 / 2.2, PALETTE.purple);

      const mx = gx + (sim.saeL1Lambda / 0.8) * gw;
      ctx.strokeStyle = PALETTE.blue;
      ctx.lineWidth = 1.8;
      ctx.beginPath();
      ctx.moveTo(mx, gy);
      ctx.lineTo(mx, gy + gh);
      ctx.stroke();

      ctx.font = "9px sans-serif";
      ctx.textBaseline = "alphabetic";
      ctx.textAlign = "left";
      ctx.fillStyle = PALETTE.green;
      ctx.fillText("F1", gx, right.y + 11);
      ctx.fillStyle = PALETTE.orange;
      ctx.fillText("MSE", gx + 24, right.y + 11);
      ctx.fillStyle = PALETTE.purple;
      ctx.fillText("L0", gx + 54, right.y + 11);

      ctx.fillStyle = PALETTE.sub;
      ctx.fillText("lam=0", gx, gy + gh + 12);
      ctx.textAlign = "right";
      ctx.fillText("lam=0.8", gx + gw, gy + gh + 12);
      if (!compactR) {
        ctx.textAlign = "left";
        ctx.fillStyle = PALETTE.ink;
        ctx.fillText(`L0: ${res.saeMeanL0.toFixed(2)} | MSE: ${res.saeReconMse.toFixed(4)}`, gx, gy + gh + 24);
      }
      ctx.restore();
    } else {
      // View 3: L0-MSE Pareto & Steering Clarity
      ctx.save();
      ctx.beginPath();
      ctx.rect(left.x, left.y, left.w, left.h);
      ctx.clip();

      const { cx, cy, radius } = getCircleGeometry(left);
      ctx.strokeStyle = PALETTE.line;
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.arc(cx, cy, radius, 0, Math.PI * 2);
      ctx.stroke();

      const targetIdx = sim.steerFeatureIdx;
      const targetVec = res.superpositionVectors[targetIdx];
      const recVec = res.recoveredVectors[targetIdx];
      const recMag = Math.hypot(recVec.x, recVec.y);

      res.superpositionVectors.forEach((v, idx) => {
        const vx = cx + v.x * radius;
        const vy = cy + v.y * radius;
        const isTarget = idx === targetIdx;
        ctx.strokeStyle = isTarget ? PALETTE.green : PALETTE.line;
        ctx.lineWidth = isTarget ? 2.8 : 1.3;
        ctx.beginPath();
        ctx.moveTo(cx, cy);
        ctx.lineTo(vx, vy);
        ctx.stroke();

        ctx.fillStyle = isTarget ? PALETTE.green : PALETTE.mute;
        ctx.beginPath();
        ctx.arc(vx, vy, isTarget ? 5 : 3.2, 0, Math.PI * 2);
        ctx.fill();

        const lblPad = left.h < 90 ? 8 : compactL ? 10 : 14;
        const lx = cx + v.x * (radius + lblPad);
        const ly = cy + v.y * (radius + lblPad);
        ctx.fillStyle = isTarget ? PALETTE.green : PALETTE.sub;
        ctx.font = isTarget ? "bold 10px sans-serif" : left.h < 90 ? "8.5px sans-serif" : "9px sans-serif";
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillText(v.label, lx, ly);
      });

      // Draw recovered steering vector strength inside target direction
      const sx = cx + targetVec.x * radius * recMag;
      const sy = cy + targetVec.y * radius * recMag;
      ctx.fillStyle = PALETTE.blue;
      ctx.beginPath();
      ctx.arc(sx, sy, 4.2, 0, Math.PI * 2);
      ctx.fill();

      ctx.fillStyle = PALETTE.ink;
      ctx.font = compactL ? "9px sans-serif" : "10px sans-serif";
      ctx.textAlign = "center";
      ctx.textBaseline = "alphabetic";
      ctx.fillText(
        compactL
          ? `F${targetIdx} Recall ${(recMag * 100).toFixed(0)}%`
          : `Steer Recall F${targetIdx}: ${(recMag * 100).toFixed(0)}% | F1: ${(res.saeF1 * 100).toFixed(0)}%`,
        cx,
        left.y + left.h - 6
      );
      ctx.restore();

      // Right: L0 vs Recon MSE Pareto Curve
      ctx.save();
      ctx.beginPath();
      ctx.rect(right.x, right.y, right.w, right.h);
      ctx.clip();

      const { gx, gy, gw, gh } = getSaePlotRect(right);
      ctx.fillStyle = "#f8fafc";
      ctx.strokeStyle = PALETTE.line;
      ctx.lineWidth = 1;
      ctx.fillRect(gx, gy, gw, gh);
      ctx.strokeRect(gx, gy, gw, gh);

      ctx.strokeStyle = PALETTE.purple;
      ctx.lineWidth = 2.3;
      ctx.beginPath();
      res.saeCurve.forEach((pt, idx) => {
        const px = gx + clamp(pt.l0 / 2.2, 0, 1) * gw;
        const py = gy + gh - clamp(pt.mse / 0.36, 0, 1) * gh;
        if (idx === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      });
      ctx.stroke();

      // Highlight Pareto knee region (0.20 <= lambda <= 0.40)
      const kneePts = res.saeCurve.filter((pt) => pt.lambda >= 0.2 && pt.lambda <= 0.4);
      kneePts.forEach((pt) => {
        const px = gx + clamp(pt.l0 / 2.2, 0, 1) * gw;
        const py = gy + gh - clamp(pt.mse / 0.36, 0, 1) * gh;
        ctx.fillStyle = PALETTE.green;
        ctx.beginPath();
        ctx.arc(px, py, 3.2, 0, Math.PI * 2);
        ctx.fill();
      });

      const curPx = gx + clamp(res.saeMeanL0 / 2.2, 0, 1) * gw;
      const curPy = gy + gh - clamp(res.saeReconMse / 0.36, 0, 1) * gh;
      ctx.fillStyle = PALETTE.orange;
      ctx.beginPath();
      ctx.arc(curPx, curPy, 5.2, 0, Math.PI * 2);
      ctx.fill();

      ctx.font = "9px sans-serif";
      ctx.textBaseline = "alphabetic";
      ctx.textAlign = "left";
      ctx.fillStyle = PALETTE.green;
      ctx.fillText("Knee", gx + 2, right.y + 10);
      ctx.fillStyle = PALETTE.orange;
      ctx.fillText("Active", gx + 34, right.y + 10);

      ctx.fillStyle = PALETTE.sub;
      ctx.fillText("L0=0", gx, gy + gh + 12);
      ctx.textAlign = "right";
      ctx.fillText("L0=2.2", gx + gw, gy + gh + 12);
      if (!compactR) {
        ctx.textAlign = "left";
        ctx.fillStyle = PALETTE.ink;
        ctx.fillText(`MSE: ${res.saeReconMse.toFixed(4)} | Mean L0: ${res.saeMeanL0.toFixed(2)}`, gx, gy + gh + 24);
      }
      ctx.restore();
    }

    const handles = labL11SuperpositionSaeInterp.getHandles?.(safe, state) ?? [];
    for (const h of handles) {
      let labelOffsetY: number | undefined;
      if (h.id === "pareto-lambda-handle") {
        const plot = getSaePlotRect(right);
        labelOffsetY = h.y < plot.gy + plot.gh * 0.55 ? 22 : -24;
      }
      drawDragHandle(ctx, h, {
        hovered: isHandleFocused(state, h.id) || state.hoveredHandle === h.id,
        labelOffsetY,
        bounds: h.id === "pack-handle" ? panels.left : panels.right
      });
    }
  },

  getHud: (sim: LabL11Sim, params: LabParams): HudMetric[] => {
    syncSimWithParams(sim, params);
    const res = computeMultimodalRagAgentsAndSae({ saeL1Lambda: sim.saeL1Lambda, dictExpansion: Number(sim.dictExpansion) });
    const poly = computePolygonInterference(sim.featureCountM);

    if (sim.view === "superposition") {
      return [
        { label: "Features M", value: `${sim.featureCountM}`, tone: "blue" },
        { label: "Max +Cosine", value: poly.maxPosCos.toFixed(3), tone: poly.maxPosCos > 0.01 ? "orange" : "green" },
        { label: "Spacing", value: `${poly.angleDeg.toFixed(1)} deg`, tone: "purple" },
        { label: "SAE F1", value: `${(res.saeF1 * 100).toFixed(1)}%`, tone: "green" }
      ];
    }

    return [
      { label: "L1 Penalty", value: sim.saeL1Lambda.toFixed(2), tone: "blue" },
      { label: "Mean L0", value: res.saeMeanL0.toFixed(2), tone: "purple" },
      { label: "Recon MSE", value: res.saeReconMse.toFixed(4), tone: res.saeReconMse < 0.12 ? "green" : "orange" },
      { label: "Feature F1", value: `${(res.saeF1 * 100).toFixed(1)}%`, tone: res.saeF1 >= 0.68 ? "green" : "orange" }
    ];
  },

  Inspector: LabL11Inspector
};
