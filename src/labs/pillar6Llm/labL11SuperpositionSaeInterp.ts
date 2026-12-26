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
      body: "A transformer residual stream has fewer dimensions $D$ than concepts, yet **polysemantic neurons** fire for unrelated topics, unlike **monosemantic features** (one direction per concept). Packing $M > D$ sparse concepts ($M = 5$ unit vectors $F_0..F_4$) into $D = 2$ (**superposition**) forms a regular pentagon ($360^\\circ / 5 = 72^\\circ$ apart) with cosine cross-talk $\\cos 72^\\circ = 0.309$. Left (or top) shows the 2D unit circle, green SAE recall dots, and perimeter handle; right (or bottom) plots pairwise overlap bars.",
      callout: "Sparsity lets networks pack more features than dimensions by tolerating small non-orthogonal overlaps.",
      presetPatch: { view: "superposition", featureCountM: 5, dictExpansion: "2.5", saeL1Lambda: 0.18 }
    },
    {
      id: "intro-l11-orthogonal",
      kicker: "Orthogonal vs Overcomplete",
      title: "When Features Exceed Dimension Capacity",
      body: "With only $M = 2$ non-negative features in $D = 2$, unit directions sit $90^\\circ$ apart (orthogonal), so their positive dot-product overlap is exactly $0.000$. Even signed axes ($+e_1, -e_1, +e_2, -e_2$, or $2D = 4$ semi-axes) remain at least $90^\\circ$ apart with zero positive overlap. Once Packed Features M reaches $5$ or more, geometry squeezes adjacent directions below $90^\\circ$, forcing positive cross-talk whenever one concept fires. Because real concepts are sparse (rarely co-occurring on the same token), nonlinear ReLU thresholds can suppress a small $0.309$ interference bump while preserving active signals.",
      callout: "Superposition trades tiny angular interference for superlinear feature capacity when activations are sparse.",
      presetPatch: { view: "superposition", featureCountM: 2, dictExpansion: "2.5", saeL1Lambda: 0.18 }
    },
    {
      id: "intro-l11-sae",
      kicker: "Sparse Dictionary Recovery",
      title: "Untangling Superposition With Sparse Autoencoders",
      body: "An **overcomplete Sparse Autoencoder (SAE)** lifts $z \\in \\mathbb{R}^D$ to Dictionary Width $M_{\\text{dict}} > D$ (2.5x = 5 slots, 4x = 8) via $f = \\operatorname{ReLU}(W_e z + b_e)$ and $\\hat{z} = W_d f + b_d$. Exact count $L_0$ tracks active slots per token; L1 Penalty Lambda $\\lambda \\sum |f_i|$ acts as soft-threshold $\\max(0, W_i^T z - \\lambda)$. At $\\lambda = 0.04$, ghosts give $L_0 = 1.88$, MSE = $0.014$, $F_1 = 62.3\\%$; $\\lambda = 0.32$ peaks $F_1 = 74.1\\%$ ($L_0 = 0.85$, MSE = $0.064$); $\\lambda = 0.68$ shrinks to $L_0 = 0.44$, MSE = $0.260$, $F_1 = 54.3\\%$.",
      callout: "Overcomplete sparse coding isolates polysemantic superposition into monosemantic feature slots.",
      presetPatch: { view: "sae_tune", featureCountM: 5, dictExpansion: "2.5", saeL1Lambda: 0.32 }
    },
    {
      id: "intro-l11-pareto",
      kicker: "Mechanistic Steering",
      title: "Tracing the L0-Reconstruction Pareto Knee",
      body: "Sweeping L1 Penalty Lambda traces the **L0-vs-MSE Pareto frontier**, trading sparsity (low $L_0$ active slots per token) against reconstruction fidelity (low mean squared error, MSE). The **Pareto knee** near $\\lambda = 0.32$ keeps monosemantic selectivity high without starving latents into inactivity. That knee yields clean decoder vectors $W_{d,i}$ for **causal activation steering**, adding $\\alpha W_{d,i}$ to steer one concept cleanly. See [Lab L.9](#lab=multimodal-vlm-rag-agents-sae-interpretability) and [Lab L.1](#lab=transformer-attention-rope-gqa-modern-decoder).",
      callout: "Clean steering interventions require monosemantic decoder vectors along the L0-MSE Pareto knee.",
      presetPatch: { view: "pareto", featureCountM: 5, dictExpansion: "2.5", saeL1Lambda: 0.32, steerFeatureIdx: "0" }
    }
  ],

  steps: [
    {
      id: "step-l11-pack",
      title: "Polysemantic Superposition Geometry",
      body: "Begin at $M = 2$ perpendicular directions on the left (or top) unit circle, where positive cosine overlap reads $0.000$ on the right (or bottom) bars. Drag the perimeter handle or raise Packed Features M to $5$ or higher. As vectors crowd around the circle, neighbor spacing shrinks from $180^\\circ$ down to $72^\\circ$ at the regular pentagon, pushing positive cosine cross-talk from zero to $\\cos 72^\\circ = 0.309$. That orange bar quantifies how strongly an active concept leaks onto adjacent detectors inside $D = 2$ dimensions.",
      tryPrompt: "Increase Packed Features M to 5 or more in Superposition view to trigger pentagon interference.",
      presetPatch: { view: "superposition", featureCountM: 2, dictExpansion: "2.5", saeL1Lambda: 0.18 },
      visibleControls: ["view", "featureCountM"],
      visibleLayers: ["superposition"],
      focusHandles: ["pack-handle"],
      takeaway: "Once packed features exceed orthogonal capacity in D dimensions, vectors form symmetric polytopes with positive cosine interference.",
      whyExplanation: "In two dimensions, ReLU zeros negative projections, so the four signed coordinate axes ($+e_1, -e_1, +e_2, -e_2$) remain separated by at least $90^\\circ$ with zero positive leakage. Adding a fifth direction breaks that right-angle barrier by pigeonhole geometry, forcing maximum angular spacing to $2\\pi/M$ radians and producing unavoidable positive dot products $\\cos(2\\pi/M)$.",
      goal: {
        prompt: "Raise Packed Features M to 5 or more to observe positive cosine superposition interference.",
        check: (sim: LabL11Sim) => sim.view === "superposition" && sim.featureCountM >= 5,
        progressText: (sim: LabL11Sim) => {
          const poly = computePolygonInterference(sim.featureCountM);
          return `M=${sim.featureCountM} | Max +cos: ${poly.maxPosCos.toFixed(3)} (target M >= 5)`;
        }
      },
      bridgePages: [
        {
          id: "bridge-l11-1",
          kicker: "Polytope Symmetry",
          title: "Polytope Packing in Toy Superposition",
          body: "When concepts are sparse and rarely appear on the same token, minimizing reconstruction loss naturally pushes unit feature vectors into symmetric **polytopes** such as equilateral triangles ($120^\\circ$), regular pentagons ($72^\\circ$), or antipodal pairs. Every added direction narrows the gap to its nearest neighbors, raising worst-case positive overlap $\\cos(2\\pi/M)$ in exchange for storing far more concepts than raw neuron count $D$. Small ReLU thresholds clean up that minor cross-talk whenever co-activation stays rare.",
          callout: "Regular polygons maximize minimum angular separation when packing $M > D$ directions."
        }
      ],
      formalization: {
        label: "Symmetric Feature Interference",
        formula: "\\langle W_i, W_j \\rangle = \\cos\\!\\left(\\frac{2\\pi |i - j|}{M}\\right), \\qquad \\cos(72^\\circ) \\approx 0.309",
        citations: ["elhage2022superposition"]
      },
      microCheck: {
        question: "Why does packing 5 non-negative features in 2D produce cos(72 deg) = 0.309 interference?",
        options: [
          "Because 5 vectors evenly spaced around a 2D circle sit 72 degrees apart, giving positive dot product cos(72 deg)",
          "Because 5 vectors must all point along the same horizontal axis",
          "Because ReLU flips negative dot products to +1.0",
          "Because 2D space cannot represent unit-norm vectors"
        ],
        correctIndex: 0,
        hint: "Divide 360 degrees by 5 features.",
        explanation: "Spacing 5 vectors evenly around 360 degrees puts neighbors 72 degrees apart, and cos(72 deg) = 0.309 creates positive interference between adjacent features."
      }
    },
    {
      id: "step-l11-expand",
      title: "Overcomplete SAE Expansion",
      body: "Switch to the SAE Sparsity view, where Dictionary Width starts trapped at `1x (2 slots)` for all 5 ground-truth features on the left (or top) panel. Because two dictionary slots cannot assign one dedicated latent to each concept, recall bars collapse into orange mixed estimates. Expand Dictionary Width to `2.5x (5 slots)` or `4x (8 slots)` so the overcomplete SAE supplies at least as many latent slots as true features, letting every pentagon direction claim its own monosemantic coordinate.",
      tryPrompt: "In SAE Sparsity view, expand Dictionary Width to 2.5x (5 slots) or 4x (8 slots) to untangle the 5 features.",
      presetPatch: { view: "sae_tune", featureCountM: 5, dictExpansion: "1", saeL1Lambda: 0.18 },
      visibleControls: ["view", "dictExpansion", "saeL1Lambda"],
      visibleLayers: ["sae"],
      focusHandles: ["lambda-handle"],
      takeaway: "An autoencoder must be overcomplete (dictionary slots >= true features) to assign one monosemantic slot per superposed direction.",
      whyExplanation: "Linear compression methods like undercomplete bottlenecks squeeze variance onto at most $D$ orthogonal axes, forcing unrelated concepts to share weights and amplifying polysemantic entanglement. Projecting upward to $M_{\\text{dict}} \\ge M$ breaks that pigeonhole constraint so sparse penalties can route each real concept into an isolated basis vector rather than averaging signals together.",
      goal: {
        prompt: "Expand Dictionary Width to at least 2.5x (5 slots) in SAE Sparsity view.",
        check: (sim: LabL11Sim) => sim.view === "sae_tune" && Number(sim.dictExpansion) >= 2.5,
        progressText: (sim: LabL11Sim) => `Width: ${sim.dictExpansion}x | View: ${sim.view}`
      },
      bridgePages: [
        {
          id: "bridge-l11-2",
          kicker: "Upward Projection",
          title: "Why Overcomplete Dictionaries Untangle Superposition",
          body: "Standard **PCA** (principal component analysis) or undercomplete autoencoders compress activations into fewer than $D$ axes, which worsens polysemantic mixing because independent concepts collide in a narrow bottleneck. An **overcomplete Sparse Autoencoder** flips that design by projecting residual state $z \\in \\mathbb{R}^D$ upward into a wider dictionary of width $M_{\\text{dict}} > D$, while pairing expansion with an L1 penalty so only a tiny subset of slots fire on any single token.",
          callout: "Upward projection plus sparsity turns entangled 2D mixtures into isolated 5-slot codes."
        }
      ],
      formalization: {
        label: "Overcomplete SAE Encoder-Decoder",
        formula: "f = \\operatorname{ReLU}(W_e z + b_e), \\qquad \\hat{z} = W_d f + b_d, \\qquad M_{\\text{dict}} > D",
        citations: ["elhage2022superposition"]
      },
      microCheck: {
        question: "Why must a Sparse Autoencoder dictionary have more latent units than the model hidden dimension D?",
        options: [
          "To compress the residual stream down to a single scalar",
          "To provide at least one dedicated latent slot for each superposed feature when M > D",
          "To replace matrix multiplication with sorting",
          "To force all activations to be negative"
        ],
        correctIndex: 1,
        hint: "Can 2 latent units represent 5 features monosemantically at the same time?",
        explanation: "Because superposition packs M > D features into D neurons, untangling them into one-feature-per-unit slots requires at least M dictionary units."
      }
    },
    {
      id: "step-l11-lambda",
      title: "Tuning L1 Against Ghosts & Shrinkage",
      body: "On the right (or bottom) sweep chart in SAE Sparsity view, notice L1 Penalty Lambda starts at $\\lambda = 0.04$, where tiny regularization fails to block pentagon cross-talk. Neighboring inactive features leak upward as false-positive **ghost activations**, pushing mean $L_0$ to $1.88$ (purple), keeping MSE low at $0.014$ (orange), and dragging precision-recall $F_1$ down to $62.3\\%$ (green). Drag the handle or raise L1 Penalty Lambda into $[0.26, 0.42]$ to peak $F_1$ near $74.1\\%$ at $\\lambda = 0.32$ ($L_0 = 0.85$, $\\text{MSE} = 0.064$) before dead latents appear.",
      tryPrompt: "Tune L1 Penalty Lambda into [0.26, 0.42] to peak feature recovery F1 above 70%.",
      presetPatch: { view: "sae_tune", featureCountM: 5, dictExpansion: "2.5", saeL1Lambda: 0.04 },
      visibleControls: ["view", "saeL1Lambda", "dictExpansion"],
      visibleLayers: ["sae"],
      focusHandles: ["lambda-handle"],
      takeaway: "Intermediate L1 penalties threshold away cosine-interference ghost activations while preserving true positive feature recall.",
      whyExplanation: "Adding $\\lambda \\sum_i |f_i|$ behaves like a proximal ReLU soft-threshold $f_i = \\max(0, W_i^T z - \\lambda)$ that subtracts $\\lambda$ from every pre-activation. Raising $\\lambda$ just past the geometric interference floor ($0.309$ times active amplitude) zeroes spurious neighbor responses to lift precision and $F_1$, whereas pushing further steals magnitude from real detections and triggers amplitude shrinkage.",
      goal: {
        prompt: "Raise L1 Penalty Lambda into the monosemantic sweet spot [0.26, 0.42].",
        check: (sim: LabL11Sim) => {
          const res = computeMultimodalRagAgentsAndSae({ saeL1Lambda: sim.saeL1Lambda });
          return sim.view === "sae_tune" && sim.saeL1Lambda >= 0.26 && sim.saeL1Lambda <= 0.42 && res.saeF1 >= 0.68;
        },
        progressText: (sim: LabL11Sim) => {
          const res = computeMultimodalRagAgentsAndSae({ saeL1Lambda: sim.saeL1Lambda });
          return `lambda=${sim.saeL1Lambda.toFixed(2)} | F1=${(res.saeF1 * 100).toFixed(1)}% | L0=${res.saeMeanL0.toFixed(2)}`;
        }
      },
      bridgePages: [
        {
          id: "bridge-l11-3",
          kicker: "Threshold vs Bias",
          title: "Soft-Thresholding Ghost Activations vs Shrinkage",
          body: "Unlike hard gating, an $L_1$ penalty works simultaneously as a noise gate and a magnitude tax inside the encoder ReLU. Weak cross-talk projections from neighboring pentagon vertices fall below $\\lambda$ and snap cleanly to zero, boosting **precision** (fewer false alarms). Yet true active features lose the exact same $\\lambda$ offset (**amplitude shrinkage**), systematically biasing $\\hat{z}$ too short and lowering **recall** (driving slots into dead inactivity) once $\\lambda$ climbs toward $0.68$.",
          callout: "The optimal $\\lambda$ sits just above geometric interference and well below typical feature amplitudes."
        }
      ],
      formalization: {
        label: "L1 Proximal Soft-Thresholding",
        formula: "f_i(z) = \\max\\!\\left(0,\\; W_i^T z - \\lambda\\right), \\qquad \\mathcal{L} = \\|z - \\hat{z}\\|_2^2 + \\lambda \\sum_i |f_i|",
        citations: ["elhage2022superposition"]
      },
      microCheck: {
        question: "What happens in a Sparse Autoencoder when the L1 penalty lambda is set far too high?",
        options: [
          "Every feature fires on every input token simultaneously",
          "Reconstruction MSE drops to exact zero",
          "True feature amplitudes shrink heavily and latent slots become dead or under-recalled",
          "The hidden dimension D doubles automatically"
        ],
        correctIndex: 2,
        hint: "Look at the right-hand side of the lambda sweep where L0 drops below 0.5 and MSE rises.",
        explanation: "Excessive L1 regularization subtracts too much magnitude from active encodings, shrinking amplitudes, suppressing recall, and driving latent units into dead inactivity."
      }
    },
    {
      id: "step-l11-pareto",
      title: "L0-MSE Pareto Frontier & Steering",
      body: "In the L0-MSE Pareto view, L1 Penalty Lambda begins at $\\lambda = 0.68$ in the over-shrunk dead-latent corner on the left of the purple frontier curve, where $L_0 = 0.44$ looks sparse but MSE spikes to $0.260$ and $F_1$ falls to $54.3\\%$. On the left (or top) circle, the blue recall dot for Target Feature shrinks toward the origin, degrading steering fidelity. Lower L1 Penalty Lambda into $[0.20, 0.40]$ to reach the green **Pareto knee**, keeping both active count $L_0$ and reconstruction error MSE low simultaneously.",
      tryPrompt: "Move L1 Penalty Lambda down from 0.68 onto the Pareto knee [0.20, 0.40] to balance sparsity and steering recall.",
      presetPatch: { view: "pareto", featureCountM: 5, dictExpansion: "2.5", saeL1Lambda: 0.68, steerFeatureIdx: "0" },
      visibleControls: ["view", "saeL1Lambda", "steerFeatureIdx"],
      visibleLayers: ["pareto"],
      focusHandles: ["pareto-lambda-handle"],
      takeaway: "The L0-vs-MSE Pareto knee balances sparse monosemantic selectivity with faithful signal reconstruction for causal steering.",
      whyExplanation: "Reporting MSE alone invites a degenerate cheat: setting $\\lambda = 0$ turns off sparsity so dense entangled activations reconstruct $z$ effortlessly without isolating concepts. Conversely, extreme pruning corrupts decoder reconstructions, so injecting $z + \\alpha W_{d,i}$ steers a distorted vector. Tracing the full Pareto curve guarantees you evaluate interpretability only where sparse codes still explain residual energy accurately.",
      goal: {
        prompt: "Lower L1 Penalty Lambda onto the Pareto knee [0.20, 0.40] in the L0-MSE Pareto view.",
        check: (sim: LabL11Sim) => sim.view === "pareto" && sim.saeL1Lambda >= 0.20 && sim.saeL1Lambda <= 0.40,
        progressText: (sim: LabL11Sim) => {
          const res = computeMultimodalRagAgentsAndSae({ saeL1Lambda: sim.saeL1Lambda });
          return `lambda=${sim.saeL1Lambda.toFixed(2)} | L0=${res.saeMeanL0.toFixed(2)} | MSE=${res.saeReconMse.toFixed(3)}`;
        }
      },
      bridgePages: [
        {
          id: "bridge-l11-4",
          kicker: "Fair Benchmarking",
          title: "Evaluating Sparse Autoencoders on the Pareto Knee",
          body: "Comparing two SAE architectures at one arbitrary penalty value is misleading because one model might appear cleaner solely by spending more active slots $L_0$ per token. Mechanistic interpretability benchmarks therefore sweep $\\lambda$ to plot the full $L_0$-versus-MSE **Pareto frontier** and inspect points near the knee. A better architecture shifts the entire curve downward and leftward, yielding cleaner isolated decoder directions $W_{d,i}$ for causal steering without corrupting unrelated model behavior.",
          callout: "Knee points on the $L_0$-MSE frontier deliver clean, isolated interventions without corrupting residual state."
        }
      ],
      formalization: {
        label: "Sparsity-Fidelity Pareto Frontier",
        formula: "\\min_{W_e, W_d} \\mathbb{E}\\|z - \\hat{z}\\|_2^2 \\quad \\text{s.t.} \\quad \\mathbb{E}\\|f(z)\\|_0 \\le L_0^{\\max}",
        citations: ["elhage2022superposition"]
      },
      microCheck: {
        question: "Why do interpretability benchmarks compare Sparse Autoencoders using an L0-vs-MSE Pareto curve instead of MSE alone?",
        options: [
          "Because MSE alone can be minimized trivially by turning off sparsity and keeping polysemantic interference",
          "Because L0 measures GPU clock frequency",
          "Because Pareto curves eliminate the need for a decoder matrix",
          "Because MSE is always constant across all values of lambda"
        ],
        correctIndex: 0,
        hint: "What happens to MSE if L0 is unrestricted and every feature fires at once?",
        explanation: "Without constraining L0 sparsity, an autoencoder can reconstruct inputs accurately using dense, entangled activations; the L0-MSE curve exposes how cleanly sparsity and fidelity coexist."
      }
    }
  ],

  masteryQuiz: [
    {
      id: "quiz-l11-capacity",
      title: "Superposition Capacity",
      question: "How does neural superposition enable a hidden layer of dimension D to represent M > D distinct features?",
      options: [
        "By allocating one dedicated orthogonal basis axis per feature",
        "By packing sparse features into nearly orthogonal unit directions and using nonlinear activations to suppress minor cross-talk",
        "By increasing floating-point precision from BF16 to FP64",
        "By discarding all features whose frequency is below 50%"
      ],
      correctIndex: 1,
      hint: "Think about why sparsity and near-orthogonality work together in low dimensions.",
      explanation: "When features activate sparsely, packing M > D directions at wide angles keeps pairwise dot products small enough that nonlinear thresholds filter out interference."
    },
    {
      id: "quiz-l11-pentagon",
      title: "Pentagon Interference Floor",
      question: "When 5 non-negative sparse features arrange symmetrically in 2D space, what is the positive cosine similarity between adjacent directions?",
      options: [
        "0.000 (completely orthogonal)",
        "1.000 (collinear)",
        "0.309 (cosine of 72 degrees)",
        "0.866 (cosine of 30 degrees)"
      ],
      correctIndex: 2,
      hint: "Five evenly spaced vectors around 360 degrees sit 72 degrees apart.",
      explanation: "Adjacent vertices of a regular pentagon are separated by 72 degrees, producing positive interference cos(72 deg) = 0.309."
    },
    {
      id: "quiz-l11-ghosts",
      title: "Ghost Activations at Low L1",
      question: "What causes elevated mean L0 and false-positive feature hits when the SAE L1 penalty is close to zero?",
      options: [
        "Superposition cross-talk projects onto neighboring encoder weights above zero, triggering ghost activations",
        "All encoder weights become permanently zero",
        "The decoder matrix becomes strictly diagonal",
        "Reconstruction error explodes to infinity"
      ],
      correctIndex: 0,
      hint: "Remember that W_i^T W_j = 0.309 for neighboring pentagon directions.",
      explanation: "Because superposed feature vectors have positive dot products, an active feature produces small positive pre-activations on neighboring slots unless thresholded by L1."
    },
    {
      id: "quiz-l11-shrinkage",
      title: "L1 Amplitude Shrinkage",
      question: "Why does increasing the L1 sparsity penalty degrade reconstruction MSE even before features disappear completely?",
      options: [
        "Because L1 increases the vocabulary size of the tokenizer",
        "Because L1 enforces soft-thresholding that systematically shrinks true positive feature magnitudes toward zero",
        "Because L1 forces all decoder vectors to point in the same direction",
        "Because L1 doubles the number of active features per sample"
      ],
      correctIndex: 1,
      hint: "Inspect f_i = max(0, W_i^T z - lambda): what happens to active amplitudes as lambda grows?",
      explanation: "L1 regularization penalizes activation magnitude itself, pulling true feature amplitudes downward and under-estimating reconstructed hidden states."
    },
    {
      id: "quiz-l11-steering",
      title: "Causal Activation Steering",
      question: "Why do monosemantic SAE decoder vectors provide cleaner causal steering than perturbing raw polysemantic neurons?",
      options: [
        "Because raw neurons carry zero gradient during backpropagation",
        "Because raw neurons compress activations into 4-bit integers",
        "Because raw neurons mix multiple unrelated concepts, whereas an SAE decoder slot isolates a single coherent direction",
        "Because SAE decoder vectors bypass transformer residual connections"
      ],
      correctIndex: 2,
      hint: "Think about what happens when one neuron responds to both Python syntax and French nouns.",
      explanation: "Perturbing a polysemantic neuron shifts several unrelated concepts at once; clamping a monosemantic SAE decoder vector steers the targeted concept cleanly."
    }
  ],

  diveDeeper: [
    {
      id: "dive-l11-superposition",
      title: "Geometric Theory of Superposition & Polytopes",
      category: "theory",
      markdown: "Elhage et al. [@elhage2022superposition] demonstrated that when input features are sparse, linear projections followed by a ReLU nonlinearity pack $M > D$ features into uniform polytopes inside $\\mathbb{R}^D$. Five features in $\\mathbb{R}^2$ form a pentagon with $72^\\circ$ spacing and $\\cos 72^\\circ \\approx 0.309$ interference, allowing a network to store far more concepts than it has neurons (while structures like induction heads [@olsson2022induction] compose across circuits).",
      formula: "z = \\sum_{i=1}^{M} a_i W_i, \\qquad \\max_{i \\neq j} \\langle W_i, W_j \\rangle > 0 \\;\\text{ for } M > 2D",
      citations: ["elhage2022superposition", "olsson2022induction"]
    },
    {
      id: "dive-l11-sae",
      title: "Overcomplete Sparse Autoencoders & Feature Recovery",
      category: "architecture",
      markdown: "As demonstrated by Bricken et al. (2023) and grounded in the dictionary learning framework of [@elhage2022superposition], training an overcomplete autoencoder with an $L_1$ sparsity penalty recovers interpretable, monosemantic directions from polysemantic transformer activations. Tuning $\\lambda$ balances eliminating cosine-interference ghost activations against $L_1$ shrinkage and dead latents.",
      formula: "\\mathcal{L}_{\\text{SAE}}(z) = \\|z - W_d \\operatorname{ReLU}(W_e z + b_e)\\|_2^2 + \\lambda \\|\\operatorname{ReLU}(W_e z + b_e)\\|_1",
      citations: ["elhage2022superposition"]
    },
    {
      id: "dive-l11-pareto",
      title: "L0-vs-MSE Pareto Frontiers & Activation Steering",
      category: "systems",
      markdown: "Mechanistic interpretability pipelines evaluate SAEs along the Pareto frontier of mean active features $L_0$ versus reconstruction MSE [@elhage2022superposition]. Models operating near the Pareto knee achieve high precision and recall while keeping reconstruction distortion low enough that clamping a single decoder slot $W_i$ produces clean behavioral steering.",
      formula: "z_{\\text{steered}} = z + \\alpha \\, \\hat{r}_i \\, W_i, \\qquad \\text{F1}(\\lambda) = \\frac{2 \\cdot \\text{Prec} \\cdot \\text{Rec}}{\\text{Prec} + \\text{Rec}}",
      citations: ["elhage2022superposition"]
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
