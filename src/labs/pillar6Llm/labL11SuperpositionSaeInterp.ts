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
      id: "intro-l11-puzzle",
      kicker: "Polysemantic Neurons",
      title: "How Do Two Neurons Store Five Concepts at Once?",
      body: "Imagine trying to give five friends completely private corners inside a small two-dimensional room that only has two perpendicular walls. Neural networks face this exact puzzle every day. A transformer's residual stream has far fewer hidden dimensions $D$ than the millions of human concepts it tracks, so individual neurons become **polysemantic**, meaning one neuron fires for unrelated topics like Python loops and French verbs, instead of **monosemantic**, where one direction means one clear concept.\n\nHow do networks pull this off? By packing $M > D$ sparse concepts into overlapping directions, a geometry called **superposition**. On the left panel right now, five blue unit vectors $F_0$ through $F_4$ sit inside $D = 2$ dimensions around a unit circle, forming a regular pentagon spaced $360^\\circ / 5 = 72^\\circ$ apart (with green Sparse Autoencoder recall dots inside and a draggable perimeter handle). On the right, orange bars measure the positive cosine overlap between $F_0$ and each neighbor, reading $\\cos 72^\\circ = 0.309$ for $F_1$ and $F_4$. Next, we drop back to $M = 2$ to see the exact threshold where overlap first turns on.",
      callout: "Sparsity lets networks pack more features than hidden dimensions by trading tiny angular overlap for massive concept capacity.",
      presetPatch: { view: "superposition", featureCountM: 5, dictExpansion: "2.5", saeL1Lambda: 0.18 }
    },
    {
      id: "intro-l11-orthogonal",
      kicker: "Orthogonal vs Overcomplete",
      title: "When Features Exceed Dimension Capacity",
      body: "Slide 1 showed five concepts squeezed onto a 2D circle with `0.309` positive cross-talk. Now compare that against a roomy orthogonal setup with only $M = 2$ features in $D = 2$ dimensions. On the left circle, $F_0$ and $F_1$ point straight opposite each other ($180^\\circ$ apart), and on the right bar chart every neighbor's positive dot product reads exactly `0.000`. Because ReLU clips negative numbers to zero, even four signed coordinate axes ($+e_1, -e_1, +e_2, -e_2$) stay at least $90^\\circ$ apart with zero positive leakage.\n\nOnce you pack a fifth concept into 2D space, simple geometry guarantees that adjacent vectors squeeze closer than $90^\\circ$, creating unavoidable positive overlap whenever one concept activates. Why does the network tolerate that leakage? Because real-world concepts are **sparse**: on any single token, almost all concepts are off. A small nonlinear threshold easily wipes away a `0.309` leak from one active feature while keeping true signals intact, letting a small layer store far more ideas than it has neurons. Next, we learn how to untangle those overlapping directions back into clean concepts.",
      callout: "As soon as packed concepts outnumber orthogonal axes, geometry forces positive overlap that sparsity and ReLU can filter out.",
      presetPatch: { view: "superposition", featureCountM: 2, dictExpansion: "2.5", saeL1Lambda: 0.18 }
    },
    {
      id: "intro-l11-sae",
      kicker: "Sparse Dictionary Recovery",
      title: "Untangling Superposition With Sparse Autoencoders",
      body: "Slides 1 and 2 explained why raw transformer neurons mix concepts together. If you want to inspect or safely edit one idea inside a model, looking at entangled 2D neurons fails because every coordinate belongs to multiple features. An **overcomplete Sparse Autoencoder (SAE)** solves this by projecting the compact state $z \\in \\mathbb{R}^D$ *upward* into a wider dictionary of $M_{\\text{dict}} > D$ latent slots (`2.5x` gives `5` slots, `4x` gives `8` slots), written $f = \\operatorname{ReLU}(W_e z + b_e)$ and reconstructed as $\\hat{z} = W_d f + b_d$.\n\nOn the left panel, green bars show how cleanly each of the five concepts $F_0..F_4$ is recovered. On the right, three curves sweep across **L1 Penalty Lambda** ($\\lambda$), which taxes the sum of active magnitudes $\\lambda \\sum |f_i|$ and acts as a soft threshold $\\max(0, W_i^T z - \\lambda)$. Purple $L_0$ counts how many slots fire per token, orange **MSE** measures reconstruction error, and green $F_1$ balances precision and recall. Too little penalty ($\\lambda = 0.04$) lets cross-talk leak as **ghost activations** ($L_0 = 1.88$, $F_1 = 62.3\\%$); balanced $\\lambda = 0.32$ peaks $F_1 = 74.1\\%$ ($L_0 = 0.85$, MSE `0.064`); extreme $\\lambda = 0.68$ shrinks signals into dead slots ($L_0 = 0.44$, MSE `0.260`). Next, we map this tradeoff onto a Pareto frontier.",
      callout: "Projecting upward into an overcomplete sparse dictionary isolates entangled superposition into monosemantic feature slots.",
      presetPatch: { view: "sae_tune", featureCountM: 5, dictExpansion: "2.5", saeL1Lambda: 0.32 }
    },
    {
      id: "intro-l11-pareto",
      kicker: "Mechanistic Steering",
      title: "Tracing the L0-Reconstruction Pareto Knee",
      body: "Slide 3 revealed an unavoidable tension: shrinking the $L_1$ penalty improves reconstruction MSE by letting messy ghost slots stay active, whereas cranking it up yields ultra-sparse codes that lose real signal energy. How do interpretability researchers compare two Sparse Autoencoders fairly? By plotting the full $L_0$-versus-MSE **Pareto frontier**, shown as the purple curve on the right panel. Every point pairs sparsity (horizontal active count $L_0$) against fidelity (vertical reconstruction MSE).\n\nThe green dots highlight the **Pareto knee** near $\\lambda = 0.32$, where both active count and reconstruction distortion stay simultaneously low. Why does hitting this knee matter so much for AI safety? Because each clean decoder column $W_{d,i}$ acts as a surgical dial for **causal activation steering**: adding $\\alpha W_{d,i}$ to the residual stream boosts one concept (shown by the bright green target vector and blue recall dot on the left circle) without scrambling unrelated abilities. This builds directly on interpretability in [Lab L.9](#lab=multimodal-vlm-rag-agents-sae-interpretability) and transformer streams in [Lab L.1](#lab=transformer-attention-rope-gqa-modern-decoder); next, you take the controls.",
      callout: "Operating near the L0-versus-MSE Pareto knee produces clean, isolated decoder directions for reliable causal steering.",
      presetPatch: { view: "pareto", featureCountM: 5, dictExpansion: "2.5", saeL1Lambda: 0.32, steerFeatureIdx: "0" }
    }
  ],

  steps: [
    {
      id: "step-l11-pack",
      title: "Polysemantic Superposition Geometry",
      body: "Let us test the geometric crowding threshold from Slide 2 right on the live 2D unit circle. Right now, only two unit vectors sit on the left circle, separated by `180` degrees so every neighbor bar on the right shows `0.000` positive cosine overlap. In two dimensions, ReLU zeros negative projections, meaning even four signed coordinate axes can still sit `90` degrees apart with zero positive cross-talk.\n\nUse the perimeter drag handle or the packed feature slider to keep adding sparse concepts until geometry breaks that right-angle barrier and forces adjacent directions closer than `90` degrees. Watch the polygon tighten on the left circle while orange positive overlap bars suddenly appear on the right chart, quantifying how strongly one active concept leaks onto its neighbors inside a narrow residual stream.",
      tryPrompt: "Add sparse concepts to the 2D unit circle until adjacent directions squeeze inside 90 degrees and trigger positive cosine cross-talk.",
      presetPatch: { view: "superposition", featureCountM: 2, dictExpansion: "2.5", saeL1Lambda: 0.18 },
      visibleControls: ["view", "featureCountM"],
      visibleLayers: ["superposition"],
      focusHandles: ["pack-handle"],
      takeaway: "Once packed concepts exceed a space's orthogonal signed capacity, feature vectors arrange into symmetric polytopes with positive cosine cross-talk.",
      whyExplanation: "You just crossed the exact geometric onset of superposition in $\\mathbb{R}^2$. Because ReLU suppresses negative dot products, up to $2D = 4$ signed coordinate axes remain separated by at least $90^\\circ$ with zero positive interference. Adding a fifth unit vector violates that pigeonhole limit, forcing nearest-neighbor spacing down to $360^\\circ / M$ ($72^\\circ$ for the regular pentagon) and producing positive cosine leakage $\\cos(2\\pi/M) \\approx 0.309$.",
      goal: {
        prompt: "Break the orthogonal right-angle barrier in 2D so positive cosine interference appears between neighboring features.",
        hint: "Four signed directions still sit 90 degrees apart with zero positive dot product; keep adding features past four until orange overlap bars turn positive.",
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
          body: "Before crowding concepts onto the circle, consider how gradient descent arranges overlapping unit vectors automatically. When features are sparse and rarely fire together on the same token, minimizing reconstruction loss pushes feature directions as far apart as geometry allows, forming symmetric **polytopes** such as equilateral triangles (`120` degrees) or regular pentagons (`72` degrees).\n\nEvery extra concept shrinks the angular margin to its nearest neighbors, raising worst-case positive overlap $\\cos(2\\pi/M)$. That overlap is not a bug in optimization: it is a real mathematical tradeoff that lets a $D$-dimensional layer store far more than $D$ sparse features as long as nonlinear ReLU thresholds filter away small off-diagonal bumps.",
          callout: "Symmetric regular polygons maximize angular separation when packing more sparse features than hidden dimensions."
        }
      ],
      formalization: {
        label: "Symmetric Feature Interference",
        formula: "\\langle W_i, W_j \\rangle = \\cos\\!\\left(\\frac{2\\pi |i - j|}{M}\\right), \\qquad \\cos(72^\\circ) \\approx 0.309",
        citations: ["elhage2022superposition"]
      },
      microCheck: {
        question: "A 2D hidden layer stores five non-negative sparse concepts arranged evenly around the unit circle. Why does firing concept F0 create a 0.309 bump on its immediate neighbors?",
        options: [
          "Five evenly spaced unit vectors around 360 degrees sit 72 degrees apart, so adjacent directions share positive dot product cos(72 deg) = 0.309.",
          "All five feature vectors collapse onto the exact same horizontal line.",
          "ReLU flips negative dot products into +0.309 positive activations.",
          "Two-dimensional vectors cannot have unit Euclidean length once M exceeds four."
        ],
        correctIndex: 0,
        hint: "Find the angle between adjacent vertices of a regular pentagon and take its cosine.",
        explanation: "Dividing a full `360`-degree circle into `5` equal arcs places neighbors `72` degrees apart. Their inner product $\\cos(72^\\circ) \\approx 0.309$ is strictly positive, causing mild cross-talk whenever one neighbor activates."
      }
    },
    {
      id: "step-l11-expand",
      title: "Overcomplete SAE Expansion",
      body: "Step 1 packed five sparse concepts into just two dimensions, creating polysemantic overlap. Now we move to **SAE Sparsity** to untangle them. Look at the left panel: all five ground-truth concepts $F_0..F_4$ are trapped inside a `1x` dictionary with only `2` latent slots, turning the recovery bars orange and mixed because two slots cannot possibly assign one clean coordinate to each of five concepts.\n\nThis mirrors why classic compression tools like PCA fail to uncover monosemantic features: squeezing representations narrower only forces more concepts to collide. Your goal is to eliminate that bottleneck by making the Sparse Autoencoder **overcomplete**, supplying at least as many dictionary slots as true superposed features. Watch the orange bottleneck warning flip to green isolated feature recovery bars on the left panel.",
      tryPrompt: "Eliminate the undercomplete bottleneck in SAE Sparsity view so every one of the five packed features receives its own dedicated dictionary slot.",
      presetPatch: { view: "sae_tune", featureCountM: 5, dictExpansion: "1", saeL1Lambda: 0.18 },
      visibleControls: ["view", "dictExpansion", "saeL1Lambda"],
      visibleLayers: ["sae"],
      focusHandles: ["lambda-handle"],
      takeaway: "Untangling M superposed features out of D dimensions requires an overcomplete dictionary with at least M latent slots.",
      whyExplanation: "You just overcame the pigeonhole limit of linear dimensionality reduction. An undercomplete or `1x` bottleneck ($M_{\\text{dict}} \\le D$) forces unrelated directions onto shared axes, cementing polysemantic entanglement. Lifting the 2D residual vector upward into an overcomplete space ($M_{\\text{dict}} \\ge 5$) gives each pentagon concept an isolated basis slot so sparsity regularization can switch on only the concepts truly present.",
      goal: {
        prompt: "Make the SAE dictionary overcomplete so all five superposed features can occupy separate monosemantic slots.",
        hint: "Two slots cannot represent five features one-to-one; widen Dictionary Width so the slot count matches or exceeds five.",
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
          body: "Step 1 showed how neural networks compress $M > D$ concepts downward into a narrow $D$-dimensional residual stream. Classic representation tools such as **PCA** (principal component analysis) or bottleneck autoencoders compress data *even further*, which makes polysemantic mixing worse because independent ideas collide inside fewer axes.\n\nAn **overcomplete Sparse Autoencoder** runs in the opposite direction: it projects the residual state $z \\in \\mathbb{R}^D$ *upward* into a wider latent layer with $M_{\\text{dict}} > D$ units. By itself, an overcomplete layer could cheat by copying dense mixtures everywhere, so we pair upward expansion with a sparsity penalty that forces only a tiny handful of dictionary slots to fire on each token.",
          callout: "Upward expansion creates room for every hidden concept, while sparsity forces each slot to stay monosemantic."
        }
      ],
      formalization: {
        label: "Overcomplete SAE Encoder-Decoder",
        formula: "f = \\operatorname{ReLU}(W_e z + b_e), \\qquad \\hat{z} = W_d f + b_d, \\qquad M_{\\text{dict}} > D",
        citations: ["elhage2022superposition"]
      },
      microCheck: {
        question: "Why does PCA (or an undercomplete bottleneck autoencoder) fail to isolate the five superposed features packed inside a 2D residual stream?",
        options: [
          "PCA produces at most D orthogonal axes, so two axes cannot assign a separate monosemantic coordinate to each of five concepts.",
          "PCA can only operate on integer token indices rather than continuous vectors.",
          "Undercomplete bottlenecks force all feature activations to become negative.",
          "PCA automatically deletes the transformer's residual connection weights."
        ],
        correctIndex: 0,
        hint: "Count how many orthogonal axes exist in 2D space compared to the five packed concepts.",
        explanation: "Because superposition packs $M > D$ concepts into $D$ dimensions, any orthogonal or undercomplete basis of width $\\le D$ is pigeonholed into mixing multiple concepts per axis. Only an overcomplete dictionary ($M_{\\text{dict}} \\ge M$) with sparsity can separate them."
      }
    },
    {
      id: "step-l11-lambda",
      title: "Tuning L1 Against Ghosts & Shrinkage",
      body: "Step 2 opened enough dictionary slots for all five concepts, yet room alone is not enough when cross-talk still leaks across neighbors. Look at the right sweep chart in **SAE Sparsity** view, where regularization starts near zero (`0.04`). Because the soft threshold sits far below the `0.309` pentagon overlap, inactive neighbors fire as false-positive **ghost activations**, inflating purple mean $L_0$ to `1.88` and dragging green feature recovery $F_1$ down to `62.3%` even though orange reconstruction MSE looks deceptively low (`0.014`).\n\nDrag the blue vertical line handle or raise the L1 penalty carefully until ghost activations vanish and green recovery $F_1$ rises into its monosemantic sweet spot above `68%`, without pushing so high that real features shrink and die. Notice how precision improves rapidly before amplitude shrinkage starts inflating orange MSE.",
      tryPrompt: "Tune sparsity regularization to eliminate ghost activations without starving real features, lifting feature recovery F1 into its monosemantic peak above 68%.",
      presetPatch: { view: "sae_tune", featureCountM: 5, dictExpansion: "2.5", saeL1Lambda: 0.04 },
      visibleControls: ["view", "saeL1Lambda", "dictExpansion"],
      visibleLayers: ["sae"],
      focusHandles: ["lambda-handle"],
      takeaway: "An intermediate L1 threshold strips away cosine-interference ghost hits while preserving true feature recall before shrinkage sets in.",
      whyExplanation: "You just balanced precision against recall inside the SAE's proximal soft-threshold $f_i = \\max(0, W_i^T z - \\lambda)$. Because an active pentagon feature projects a `0.309` positive bump onto its neighbors, raising $\\lambda$ just above that interference floor zeroes spurious false positives and drives $F_1$ up toward `74.1%`. Pushing $\\lambda$ much higher subtracts the same bias from true detections, starving real amplitudes and creating dead latents.",
      goal: {
        prompt: "Eliminate ghost cross-talk without triggering severe shrinkage so feature recovery $F_1$ climbs above `68%` in the sweet spot.",
        hint: "Increase L1 Penalty gradually while watching the green F1 curve peak near the middle of the sweep, stopping before purple L0 plunges and orange MSE shoots upward.",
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
          body: "Why can we not simply crank the $L_1$ sparsity penalty as high as possible to get cleaner features? Unlike an ideal binary gate that only turns off noise, the $L_1$ penalty $\\lambda \\sum_i |f_i|$ acts as a **soft-threshold** inside the encoder: $f_i = \\max(0, W_i^T z - \\lambda)$. It subtracts the exact same constant $\\lambda$ from every slot.\n\nThat creates a classic double-edged effect. Subtracting $\\lambda$ cleanly wipes out weak `0.309` cross-talk bumps from neighboring features, raising **precision** by eliminating ghost alarms. Yet the exact same subtraction taxes true active features (**amplitude shrinkage**), systematically shortening reconstructed vectors $\\hat{z}$ and eventually starving weaker detections into dead inactivity when $\\lambda$ grows too harsh.",
          callout: "L1 regularization removes cross-talk noise but taxes true feature amplitudes by the exact same offset."
        }
      ],
      formalization: {
        label: "L1 Proximal Soft-Thresholding",
        formula: "f_i(z) = \\max\\!\\left(0,\\; W_i^T z - \\lambda\\right), \\qquad \\mathcal{L} = \\|z - \\hat{z}\\|_2^2 + \\lambda \\sum_i |f_i|",
        citations: ["elhage2022superposition"]
      },
      microCheck: {
        question: "While training a Sparse Autoencoder, you notice reconstruction MSE soaring and half of the dictionary slots never firing on any token. What caused this failure mode?",
        options: [
          "The L1 penalty lambda is set far too high, shrinking true feature amplitudes toward zero and pushing latent slots into dead inactivity.",
          "The dictionary width is overcomplete, which automatically prevents any latent unit from activating.",
          "The residual stream became completely orthogonal, causing MSE to diverge.",
          "Too little L1 regularization allowed ghost activations to drive L0 down to zero."
        ],
        correctIndex: 0,
        hint: "Check what happens to $f_i = \\max(0, W_i^T z - \\lambda)$ when $\\lambda$ approaches or exceeds typical active feature amplitudes.",
        explanation: "Excessive $L_1$ regularization subtracts too much magnitude from active pre-activations, shrinking reconstructions (spiking MSE) and driving weaker or rarer dictionary units permanently to zero (dead latents)."
      }
    },
    {
      id: "step-l11-pareto",
      title: "L0-MSE Pareto Frontier & Steering",
      body: "Step 3 showed both failure edges of $L_1$ regularization on separate curves. Now switch to the **L0-MSE Pareto** view to see the complete sparsity-versus-fidelity frontier in one plot. On the right panel, the purple curve traces mean active features $L_0$ horizontally against reconstruction MSE vertically, with green dots marking the optimal **Pareto knee**.\n\nRight now, the orange operating dot starts stranded high up in the left dead-latent corner: $L_0 = 0.44$ looks impressively sparse, yet MSE spikes to `0.260` and on the left unit circle the blue recall dot for the highlighted green Target Feature shrinks inward toward the center, ruining causal steering. Relax the excessive penalty until the orange dot settles smoothly onto the green Pareto knee, restoring both faithful steering recall and clean sparsity.",
      tryPrompt: "Move the orange operating point out of the dead-latent corner and onto the green Pareto knee to balance sparsity and causal steering fidelity.",
      presetPatch: { view: "pareto", featureCountM: 5, dictExpansion: "2.5", saeL1Lambda: 0.68, steerFeatureIdx: "0" },
      visibleControls: ["view", "saeL1Lambda", "steerFeatureIdx"],
      visibleLayers: ["pareto"],
      focusHandles: ["pareto-lambda-handle"],
      takeaway: "The L0-versus-MSE Pareto knee delivers clean, monosemantic decoder directions without corrupting residual reconstruction during steering.",
      whyExplanation: "You just navigated the central evaluation benchmark of mechanistic interpretability. Judging an SAE by MSE alone rewards a degenerate cheat: setting $\\lambda = 0$ reconstructs $z$ almost perfectly using dense, entangled ghost codes. Conversely, pushing $L_0$ too low shrinks amplitudes so adding $\\alpha W_{d,i}$ injects a distorted steering vector. Operating on the green Pareto knee simultaneously keeps active counts sparse and preserves accurate residual geometry for reliable causal interventions.",
      goal: {
        prompt: "Bring the orange operating dot onto the green Pareto knee so both sparsity and reconstruction fidelity stay balanced.",
        hint: "Lower the overly harsh L1 penalty from the dead-latent corner until the orange marker sits directly on the green knee dots along the purple frontier.",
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
          body: "Step 3 showed why low MSE alone can hide dense ghost activations while low $L_0$ alone can hide dead latents. Comparing two SAE architectures at one fixed penalty is therefore unfair: one model might look cleaner purely because it spends twice as many active slots per token.\n\nTo avoid that confounding trap, interpretability benchmarks sweep $\\lambda$ across its full range to trace the $L_0$-versus-MSE **Pareto frontier**. A genuinely superior SAE architecture (such as JumpReLU or TopK SAEs) shifts the entire curve downward and leftward, achieving lower reconstruction error at every sparsity budget and providing sharper isolated decoder vectors $W_{d,i}$ for causal steering.",
          callout: "A better SAE shifts the entire L0-versus-MSE Pareto frontier downward and leftward rather than winning on one metric alone."
        }
      ],
      formalization: {
        label: "Sparsity-Fidelity Pareto Frontier",
        formula: "\\min_{W_e, W_d} \\mathbb{E}\\|z - \\hat{z}\\|_2^2 \\quad \\text{s.t.} \\quad \\mathbb{E}\\|f(z)\\|_0 \\le L_0^{\\max}",
        citations: ["elhage2022superposition"]
      },
      microCheck: {
        question: "A colleague claims their new Sparse Autoencoder is far better because its reconstruction MSE is 0.01, compared to your model's 0.06. What critical check could expose a misleading comparison?",
        options: [
          "Check mean active count L0: their SAE may have near-zero sparsity regularization, reconstructing accurately only by leaving dense polysemantic ghost activations switched on.",
          "Check GPU clock frequency, because faster clocks lower reconstruction MSE.",
          "Check whether their decoder matrix was removed during training.",
          "Check whether MSE stays constant across every value of L1 penalty."
        ],
        correctIndex: 0,
        hint: "Ask how easily an autoencoder can achieve near-zero MSE if it drops the sparsity constraint.",
        explanation: "An autoencoder can minimize MSE trivially by turning off sparsity ($\\lambda \\to 0$) and keeping entangled dense activations. Only comparing the full $L_0$-versus-MSE Pareto frontier proves a real gain in sparse monosemantic fidelity."
      }
    }
  ],

  masteryQuiz: [
    {
      id: "quiz-l11-capacity",
      title: "Superposition Capacity",
      question: "A transformer residual stream has only D = 1024 dimensions yet accurately tracks tens of thousands of distinct concepts. What statistical property of real-world concepts makes this superposition possible?",
      options: [
        "Every concept fires on every token simultaneously so orthogonal axes can average them out.",
        "Real concepts are sparse (rarely co-occurring on the same token), so packing M > D nearly orthogonal unit directions lets nonlinear thresholds suppress minor cross-talk.",
        "Increasing floating-point storage from BF16 to FP64 doubles the vector-space dimension D.",
        "Transformers discard all features that appear in fewer than half of all prompts."
      ],
      correctIndex: 1,
      hint: "Ask why small non-zero dot products between two directions rarely collide if both concepts almost never appear together.",
      explanation: "Sparsity is the engine of superposition: because only a tiny subset of concepts are active on any token, networks can pack $M \\gg D$ nearly orthogonal directions and rely on nonlinear activations to filter out weak interference."
    },
    {
      id: "quiz-l11-pentagon",
      title: "Pentagon Interference Floor",
      question: "In 2D space with ReLU activations, four signed coordinate axes have zero positive cross-talk. What happens geometrically the moment a fifth sparse non-negative feature is added symmetrically?",
      options: [
        "Positive cosine overlap remains 0.000 because five vectors can still be mutually perpendicular in 2D.",
        "All five vectors collapse into collinear copies with cosine overlap 1.000.",
        "Adjacent vectors squeeze to 72 degrees apart on a regular pentagon, creating a positive cosine interference floor of cos(72 deg) = 0.309.",
        "The fifth vector automatically moves into a third orthogonal axis outside 2D space."
      ],
      correctIndex: 2,
      hint: "Divide 360 degrees evenly among five vectors and evaluate the cosine of the angle between neighbors.",
      explanation: "Five evenly spaced unit vectors in 2D sit `72` degrees apart, breaking the `90`-degree right-angle barrier and creating unavoidable positive neighbor overlap $\\cos(72^\\circ) \\approx 0.309$."
    },
    {
      id: "quiz-l11-ghosts",
      title: "Ghost Activations at Low L1",
      question: "When you evaluate an overcomplete SAE with a near-zero L1 penalty on pentagon-packed features, reconstruction MSE looks great (0.014) yet feature precision drops sharply. What is firing falsely?",
      options: [
        "Positive cosine cross-talk from active features leaks onto neighboring encoder weights above zero, creating false-positive ghost activations that inflate L0.",
        "All encoder weights collapse to zero and stop reconstructing the input.",
        "The overcomplete dictionary shrinks back to 1x bottleneck width automatically.",
        "L1 amplitude shrinkage erases true positive detections until MSE explodes."
      ],
      correctIndex: 0,
      hint: "Remember that $W_i^T W_j = 0.309 > 0$ for adjacent pentagon directions when $\\lambda \\approx 0$.",
      explanation: "Without a sufficient threshold $\\lambda$, an active feature $F_i$ creates a positive pre-activation $0.309 a_i$ on adjacent encoder units, triggering false-positive ghost hits that inflate $L_0$ and hurt precision."
    },
    {
      id: "quiz-l11-shrinkage",
      title: "L1 Amplitude Shrinkage",
      question: "Why does classic L1-penalized SAE training degrade reconstruction MSE even at moderate sparsity penalties before features go completely dead?",
      options: [
        "Because L1 regularization expands the tokenizer vocabulary during decoding.",
        "Because L1 forces every decoder vector to point in the exact same direction.",
        "Because L1 doubles the number of active slots L0 on every input token.",
        "Because the L1 proximal update soft-thresholds every active slot by subtracting lambda, systematically shrinking true positive feature magnitudes toward zero."
      ],
      correctIndex: 3,
      hint: "Inspect the magnitude of an active detection inside $f_i = \\max(0, W_i^T z - \\lambda)$.",
      explanation: "Because $L_1$ penalizes the size of active latents as well as noise, soft-thresholding subtracts $\\lambda$ from every true detection, biasing reconstructed vectors too short and raising MSE."
    },
    {
      id: "quiz-l11-steering",
      title: "Causal Activation Steering",
      question: "You want to steer a language model to write safer code without changing its tone or language. Why does adding a monosemantic SAE decoder vector work far better than boosting a raw hidden neuron?",
      options: [
        "Raw hidden neurons carry zero gradient during backpropagation and cannot affect outputs.",
        "Raw hidden neurons store weights in 4-bit integers that cannot be added.",
        "Raw neurons are often polysemantic (mixing unrelated concepts together), whereas an isolated SAE decoder column targets one coherent concept direction cleanly.",
        "SAE decoder vectors bypass every attention layer straight to the output tokenizer."
      ],
      correctIndex: 2,
      hint: "Think about what side effects occur when one raw neuron responds to both code safety and unrelated syntax.",
      explanation: "Perturbing a polysemantic neuron shifts every unrelated concept packed onto that coordinate at once. Clamping a monosemantic SAE decoder column $W_{d,i}$ selected near the Pareto knee steers the single intended concept with minimal collateral drift."
    }
  ],

  diveDeeper: [
    {
      id: "dd-intro-l11-puzzle",
      slideId: "intro-l11-puzzle",
      title: "Johnson-Lindenstrauss Geometry and Exponential Feature Packing",
      category: "theory",
      markdown: "Elhage et al. [@elhage2022superposition] showed why superposition scales explosively in high-dimensional residual streams. By the Johnson-Lindenstrauss lemma, an $\\mathbb{R}^D$ space can hold not just $D$ orthogonal vectors, but exponentially many ($\\exp(c \\epsilon^2 D)$) unit vectors whose pairwise dot products all satisfy $|\\langle W_i, W_j \\rangle| \\le \\epsilon$. In our 2D toy model, packing $M = 5$ non-negative features already demonstrates the exact mechanism at human-readable scale: a regular pentagon with $72^\\circ$ spacing and $\\cos 72^\\circ \\approx 0.309$ cross-talk.",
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
      title: "L1 Shrinkage Bias vs JumpReLU and Gated SAEs",
      category: "architecture",
      markdown: "The fundamental weakness of classic $L_1$ SAEs is that one scalar parameter $\\lambda$ couples two distinct jobs: deciding *which* features fired (support detection) and estimating *how strongly* they fired (amplitude estimation). Because proximal $L_1$ subtracts $\\lambda$ from every active feature, reconstruction MSE suffers systematic shrinkage bias. Modern frontier architectures break this coupling using **Gated SAEs**, **TopK SAEs**, or **JumpReLU SAEs** ($f_i = z_i \\cdot \\mathbb{I}[z_i > \\theta_i]$), which threshold out cross-talk ghosts without shrinking active amplitudes [@elhage2022superposition].",
      formula: "\\operatorname{JumpReLU}_\\theta(u) = u \\cdot \\mathbb{I}[u > \\theta], \\qquad \\text{vs} \\qquad \\operatorname{SoftThresh}_\\lambda(u) = \\max(0, u - \\lambda)",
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
      title: "Absorption, Feature Steering Fidelity, and Circuit Composition",
      category: "architecture",
      markdown: "Even along the $L_0$-MSE Pareto knee, SAEs face subtle failure modes such as **feature absorption**, where a specific sub-feature absorbs a parent concept's firing to save $L_1$ cost, causing recall drops during steering. Pairing clean knee-point SAEs with circuit analysis (such as tracing induction circuits in [@olsson2022induction] and Lab L.13) lets researchers decompose multi-layer transformer computations into sparse, human-auditable graphs of interacting monosemantic features rather than opaque dense matrices.",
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
