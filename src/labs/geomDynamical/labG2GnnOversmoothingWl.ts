import React from "react";
import {
  PALETTE,
  clamp,
  computeResponsiveTwoPanels,
  drawDragHandle,
  drawPanelFrame,
  isHandleFocused,
  type PanelBox
} from "../../components/canvasPrimitives";
import { computeGnnOversmoothingAndWl } from "../../sim/geomDynamicalCore";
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

export interface LabG2Sim {
  view: "smooth" | "wl";
  aggregation: "gcn" | "mean" | "gat" | "sum";
  depthL: number;
  residualAlpha: number;
  attnSharpness: number;
  lastParamsKey: string;
}

const DEFAULT_PARAMS: LabParams = {
  view: "smooth",
  aggregation: "gcn",
  depthL: 12,
  residualAlpha: 0.0,
  attnSharpness: 1.5
};

function buildParamsKey(sim: Omit<LabG2Sim, "lastParamsKey">): string {
  return `${sim.view}|${sim.aggregation}|${sim.depthL}|${sim.residualAlpha.toFixed(2)}|${sim.attnSharpness.toFixed(2)}`;
}

function toSimParams(params: LabParams): LabG2Sim {
  const viewRaw = String(params.view ?? "smooth");
  const view: "smooth" | "wl" = viewRaw === "wl" ? "wl" : "smooth";
  const aggRaw = String(params.aggregation ?? "gcn");
  const aggregation: "gcn" | "mean" | "gat" | "sum" =
    aggRaw === "mean" || aggRaw === "gat" || aggRaw === "sum" ? aggRaw : "gcn";
  const depthL = clamp(Math.round(Number(params.depthL ?? 12)), 1, 16);
  const residualAlpha = clamp(Number(params.residualAlpha ?? 0.0), 0, 0.85);
  const attnSharpness = clamp(Number(params.attnSharpness ?? 1.5), 0.2, 4.0);
  const lastParamsKey = buildParamsKey({ view, aggregation, depthL, residualAlpha, attnSharpness });
  return { view, aggregation, depthL, residualAlpha, attnSharpness, lastParamsKey };
}

function syncSimWithParams(sim: LabG2Sim, params: LabParams): void {
  const next = toSimParams(params);
  if (sim.lastParamsKey !== next.lastParamsKey) {
    Object.assign(sim, next);
  }
}

function estimatePanelInnerRect(box: PanelBox): SafeRect {
  const isCompactH = box.h < 148;
  const isNarrowW = box.w < 460;
  const pad = isCompactH ? (box.h < 120 ? 6 : 8) : isNarrowW ? 10 : 12;
  const headerH = isCompactH ? (box.h < 120 ? 19 : 22) : isNarrowW ? 30 : 34;
  const innerX = box.x + pad;
  const innerY = box.y + headerH;
  const innerW = Math.max(20, box.w - pad * 2);
  const innerH = Math.max(20, box.h - headerH - pad);
  return {
    x: innerX,
    y: innerY,
    w: innerW,
    h: innerH,
    cx: innerX + innerW * 0.5,
    cy: innerY + innerH * 0.5,
    fullW: box.w,
    fullH: box.h
  };
}

function getDepthTrackGeom(left: SafeRect): { trackX: number; trackW: number; trackY: number } {
  const trackPad = Math.min(34, Math.max(16, left.w * 0.12));
  const trackX = left.x + trackPad;
  const trackW = Math.max(60, left.w - trackPad * 2);
  const trackY = left.y + left.h - 15;
  return { trackX, trackW, trackY };
}

const LabG2Inspector: React.FC<LabInspectorProps<LabG2Sim>> = ({ params, setParam }) => {
  const p = toSimParams(params);
  return React.createElement(
    "div",
    { style: { display: "flex", flexDirection: "column", gap: "10px", fontSize: "12px" } },
    React.createElement(
      "div",
      { style: { display: "flex", gap: "6px" } },
      [
        { key: "smooth", label: "Oversmoothing" },
        { key: "wl", label: "1-WL Test" }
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
    React.createElement(
      "div",
      { style: { display: "grid", gridTemplateColumns: "repeat(4, 1fr)", gap: "4px" } },
      [
        { key: "gcn", label: "GCN" },
        { key: "mean", label: "Mean" },
        { key: "gat", label: "GAT" },
        { key: "sum", label: "Sum" }
      ].map((ag) =>
        React.createElement(
          "button",
          {
            key: ag.key,
            onClick: () => setParam("aggregation", ag.key),
            style: {
              padding: "5px 4px",
              borderRadius: "5px",
              fontSize: "10px",
              fontWeight: 600,
              cursor: "pointer",
              background: p.aggregation === ag.key ? PALETTE.purple : PALETTE.soft,
              color: p.aggregation === ag.key ? "#ffffff" : PALETTE.ink,
              border: `1px solid ${PALETTE.line}`
            }
          },
          ag.label
        )
      )
    ),
    React.createElement(
      "div",
      null,
      React.createElement("label", { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } }, `Depth L: ${p.depthL}`),
      React.createElement("input", {
        type: "range",
        min: 1,
        max: 16,
        step: 1,
        value: p.depthL,
        onChange: (e: React.ChangeEvent<HTMLInputElement>) => setParam("depthL", parseInt(e.target.value, 10)),
        style: { width: "100%" }
      })
    ),
    React.createElement(
      "div",
      null,
      React.createElement("label", { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } }, `Residual Skip α: ${p.residualAlpha.toFixed(2)}`),
      React.createElement("input", {
        type: "range",
        min: 0.0,
        max: 0.85,
        step: 0.05,
        value: p.residualAlpha,
        onChange: (e: React.ChangeEvent<HTMLInputElement>) => setParam("residualAlpha", parseFloat(e.target.value)),
        style: { width: "100%" }
      })
    ),
    React.createElement(
      "div",
      null,
      React.createElement("label", { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } }, `GAT Sharpness: ${p.attnSharpness.toFixed(1)}`),
      React.createElement("input", {
        type: "range",
        min: 0.2,
        max: 4.0,
        step: 0.2,
        value: p.attnSharpness,
        onChange: (e: React.ChangeEvent<HTMLInputElement>) => setParam("attnSharpness", parseFloat(e.target.value)),
        style: { width: "100%" }
      })
    )
  );
};

export const labG2GnnOversmoothingWl: LabDefinition<LabG2Sim> = {
  slug: "message-passing-gnn-spectral-oversmoothing",
  code: "G.2",
  pillarId: "geom_dynamical",
  title: "Message Passing GNNs, WL Expressivity & Spectral Oversmoothing",
  shortTitle: "GNNs, 1-WL & Oversmoothing",
  subtitle: "Laplacian smoothing and Dirichlet energy decay on graphs, residual mitigation, GAT attention, and the 1-WL limit.",
  tags: ["ML Theory", "ML Architecture", "Foundational"],
  previewKind: "factor-graph",
  controlsSummary: "Switch between oversmoothing and 1-WL expressivity views, select aggregation rule, layer depth L, and residual skip weight.",
  landmarkPapers: ["kipf2017gcn", "xu2019gin", "lippe2025uvadlc"],

  defaultParams: DEFAULT_PARAMS,

  initSim: (params: LabParams): LabG2Sim => toSimParams(params),
  resetSim: (sim: LabG2Sim, params: LabParams) => {
    Object.assign(sim, toSimParams(params));
  },

  presets: [
    {
      id: "gcn-collapse",
      label: "GCN Collapse",
      description: "Deep GCN stack without residuals collapses node representations into indistinguishable points.",
      params: { view: "smooth", aggregation: "gcn", depthL: 16, residualAlpha: 0.0, attnSharpness: 1.5 }
    },
    {
      id: "residual-preserved",
      label: "Residual Preserved",
      description: "Adding skip connections preserves local cluster separation across 16 message-passing layers.",
      params: { view: "smooth", aggregation: "gcn", depthL: 16, residualAlpha: 0.65, attnSharpness: 1.5 }
    },
    {
      id: "gat-selective",
      label: "GAT Selective",
      description: "Attention-weighted aggregation focuses on close intra-community neighbors and suppresses oversmoothing.",
      params: { view: "smooth", aggregation: "gat", depthL: 12, residualAlpha: 0.1, attnSharpness: 3.0 }
    },
    {
      id: "wl-collision",
      label: "1-WL Collision",
      description: "The 1-Weisfeiler-Lehman test fails to distinguish a 6-cycle from two disjoint 3-cycles.",
      params: { view: "wl", aggregation: "gcn", depthL: 4, residualAlpha: 0.0, attnSharpness: 1.5 }
    }
  ],

  controls: [
    {
      kind: "segment",
      key: "view",
      label: "View Mode",
      options: [
        { label: "Oversmoothing", value: "smooth" },
        { label: "1-WL Test", value: "wl" }
      ]
    },
    {
      kind: "segment",
      key: "aggregation",
      label: "Aggregation",
      options: [
        { label: "GCN", value: "gcn" },
        { label: "Mean", value: "mean" },
        { label: "GAT", value: "gat" },
        { label: "Sum", value: "sum" }
      ],
      visibleWhen: (p: LabParams) => String(p.view ?? "smooth") === "smooth"
    },
    {
      kind: "slider",
      key: "depthL",
      label: "Layer Depth L",
      min: 1,
      max: 16,
      step: 1,
      visibleWhen: (p: LabParams) => String(p.view ?? "smooth") === "smooth"
    },
    {
      kind: "slider",
      key: "residualAlpha",
      label: "Residual Skip α",
      min: 0.0,
      max: 0.85,
      step: 0.05,
      visibleWhen: (p: LabParams) => String(p.view ?? "smooth") === "smooth"
    },
    {
      kind: "slider",
      key: "attnSharpness",
      label: "GAT Sharpness",
      min: 0.2,
      max: 4.0,
      step: 0.2,
      visibleWhen: (p: LabParams) => String(p.view ?? "smooth") === "smooth" && String(p.aggregation ?? "gcn") === "gat"
    }
  ],

  introPages: [
    {
      id: "intro-1",
      kicker: "Neighborhood Aggregation",
      title: "Message Passing on Graphs",
      body: "Think of two warm copper blocks joined by one thin wire: each block keeps its own temperature at first, yet heat diffuses back and forth until both blocks cool into one lukewarm slab. Message passing in a **Graph Neural Network (GNN)** behaves similarly, averaging each node's feature vector with its neighbors at every layer. On the canvas, the left panel draws an 8-node **barbell graph**: a blue cluster (`v0` to `v3`) and an orange cluster (`v4` to `v7`) linked by one bridge edge. The right panel plots the purple **Dirichlet energy** curve, with a red dot at layer depth $L = 2$.",
      callout: "Repeated neighborhood averaging diffuses node signals across edges like heat conduction.",
      presetPatch: { view: "smooth", aggregation: "gcn", depthL: 2, residualAlpha: 0.0, attnSharpness: 1.5 }
    },
    {
      id: "intro-2",
      kicker: "Spectral Filtering",
      title: "Graph Laplacian Smoothing",
      body: "In a **Graph Convolutional Network (GCN)**, each node averages features from itself and its neighbors while scaling edges by $1 / \\sqrt{d_u d_v}$, where $d_u$ and $d_v$ are node **degrees** (edge counts including self-loops). Plain `Mean` divides evenly by neighbor count, while `Sum` adds neighbors scaled by max degree `4`. Repeated symmetric averaging acts as a low-pass **Graph Laplacian** smoothing filter, damping sharp edge-to-edge jumps while preserving broad averages. This mirrors the Laplacian precision structure derived in [Lab M.2](#lab=gaussian-precision-exponential-family).",
      callout: "GCN and Mean aggregation dampen high-frequency edge variations like a diffusion operator.",
      presetPatch: { view: "smooth", aggregation: "gcn", depthL: 6, residualAlpha: 0.0, attnSharpness: 1.5 }
    },
    {
      id: "intro-3",
      kicker: "Dirichlet Energy Decay",
      title: "The Spectral Oversmoothing Collapse",
      body: "To measure how distinct neighbors remain, we track **Dirichlet energy**, $E(X^{(l)}) = \\frac{1}{2} \\sum_{(u,v)} \\|x_u^{(l)} - x_v^{(l)}\\|^2$, summing squared feature differences across all edges. Every graph admits natural wave modes called Laplacian **eigenvectors**, each paired with a decay rate (**eigenvalue**). Across deep unregularized stacks ($L \\ge 10$), repeated averaging damps every non-constant mode exponentially. Energy plunges from `10.37` at $L = 0$ down to `0.58` at $L = 16$: a collapse called **spectral oversmoothing**.",
      callout: "Deep message passing erases cluster separation as Dirichlet energy plunges toward zero.",
      presetPatch: { view: "smooth", aggregation: "gcn", depthL: 16, residualAlpha: 0.0, attnSharpness: 1.5 }
    },
    {
      id: "intro-4",
      kicker: "Mitigation Strategies",
      title: "Residual Skips and Attention",
      body: "Because deep smoothing merges opposite clusters together, practical GNNs add two structural defenses that resist collapse. First, a **residual skip connection** controlled by weight $\\alpha \\in [0, 1]$ blends $(1 - \\alpha)$ times the neighbor average with $\\alpha$ times the node's own previous vector, acting as a local anchor. Second, **Graph Attention Networks (GAT)** replace fixed degree weights with dynamic feature-similarity scores tuned by `GAT Sharpness`. Higher sharpness focuses messages inside each same-color cluster and chokes off cross-bridge diffusion.",
      callout: "Residual skips keep a local anchor while GAT sharpens similarity-based neighbor focus.",
      presetPatch: { view: "smooth", aggregation: "gat", depthL: 12, residualAlpha: 0.6, attnSharpness: 3.0 }
    },
    {
      id: "intro-5",
      kicker: "Expressivity Limit",
      title: "The 1-Weisfeiler-Lehman Isomorphism Test",
      body: "Even without oversmoothing, standard message passing hits a discrete expressivity ceiling called the **1-Weisfeiler-Lehman (1-WL) color refinement** test for **graph isomorphism** (same wiring up to relabeling). It starts every node with color label `c1`. Each round then hashes a node's own color with the **multiset** (unordered bag keeping duplicates) of its neighbor colors. In `1-WL Test` view, the 6-ring $C_6$ and two disjoint triangles $2 \\times C_3$ stay identically colored forever, paralleling [Lab 1.12](#lab=diffusion-graph-nets-bifurcation-w2).",
      callout: "Message passing cannot distinguish regular graphs with matching local subtree neighborhoods.",
      presetPatch: { view: "wl", aggregation: "gcn", depthL: 4, residualAlpha: 0.0, attnSharpness: 1.5 }
    }
  ],

  steps: [
    {
      id: "step-1",
      title: "Preventing Oversmoothing with Residual Skips",
      body: "The 8-node barbell graph starts collapsed at deep layer $L = 16$ with **Residual Skip** $\\alpha = 0.00$, squeezing the blue cluster (`v0` to `v3`) and orange cluster (`v4` to `v7`) together. Faint ghost rings mark their wide starting spots where **Dirichlet energy** began at `10.37` before plunging to `0.58`. Raise **Residual Skip** $\\alpha$ to $0.50$ or higher (try $0.65$ to push energy above `2.5`, reaching `2.97`). Watch both colored clusters spring back apart while the purple energy curve lifts sharply away from zero.",
      tryPrompt: "Raise Residual Skip to 0.50 or higher (try 0.65 to push Dirichlet energy past 2.5).",
      presetPatch: { view: "smooth", aggregation: "gcn", depthL: 16, residualAlpha: 0.0, attnSharpness: 1.5 },
      visibleControls: ["residualAlpha", "depthL"],
      visibleLayers: ["smooth"],
      focusHandles: ["sim-handle"],
      whyExplanation: "Keeping a fraction $\\alpha$ of each node's previous state injects a persistent self-anchor at every message-passing step. That anchor prevents repeated neighborhood averaging from damping cluster differences all the way down to a single constant equilibrium.",
      takeaway: "Residual connections anchor node representations against spectral oversmoothing.",
      goal: {
        prompt: "Raise Residual Skip to 0.50 or higher in Oversmoothing view.",
        check: (sim: LabG2Sim) => sim.view === "smooth" && sim.residualAlpha >= 0.5,
        progressText: (sim: LabG2Sim) => `Skip α = ${sim.residualAlpha.toFixed(2)} (target >= 0.50)`
      },
      formalization: {
        label: "Residual GNN Layer",
        formula: "X^{(l+1)} = (1 - \\alpha) \\tilde{D}^{-1/2} \\tilde{A} \\tilde{D}^{-1/2} X^{(l)} + \\alpha X^{(l)}",
        citations: ["kipf2017gcn", "lippe2025uvadlc"]
      },
      microCheck: {
        question: "What physical or mathematical phenomenon does deep GNN message passing mimic without residual skips?",
        options: [
          "Heat diffusion on a manifold leading to uniform temperature equilibrium",
          "Hamiltonian energy conservation in phase space",
          "Exponentially expanding chaotic divergence",
          "Exact topological graph coloring"
        ],
        correctIndex: 0,
        explanation: "Repeated local averaging acts as graph Laplacian smoothing, diffusing all node features toward a constant vector just like heat diffusion."
      }
    },
    {
      id: "step-2",
      title: "GAT Attention and Selective Aggregation",
      body: "With `Mean` aggregation at depth $L = 12$ and zero skip weight, uniform averaging pulls the blue and orange clusters inward until **Dirichlet energy** falls to `0.81`. Switch **Aggregation** from `Mean` to `GAT`, then raise **GAT Sharpness** from `1.5` up to `2.2` or higher. Notice how the purple curve holds high near `9.81` instead of plunging toward zero, keeping both cliques widely separated near their ghost rings. Feature-similarity attention gates out the dissimilar cross-bridge edge automatically.",
      tryPrompt: "Switch Aggregation to GAT and set GAT Sharpness to 2.2 or higher.",
      presetPatch: { view: "smooth", aggregation: "mean", depthL: 12, residualAlpha: 0.0, attnSharpness: 1.5 },
      bridgePages: [
        {
          id: "bridge-2",
          kicker: "Attention Weights",
          title: "Dynamic Neighborhood Filtering",
          body: "Fixed topology rules like `GCN` and `Mean` weight incoming edges using node degree alone, ignoring whether a neighbor looks similar or completely different. Consequently, the single bridge edge linking `v3` and `v4` steadily leaks blue signals into orange nodes and vice versa. **Graph Attention Networks (GAT)** fix this blind spot by computing dynamic weights from feature similarity on every edge. Raising `GAT Sharpness` focuses softmax weight inside each cluster and chokes off diffusion across the bridge.",
          callout: "Notice how higher GAT Sharpness isolates the two communities across the bridge."
        }
      ],
      visibleControls: ["aggregation", "attnSharpness"],
      visibleLayers: ["smooth"],
      focusHandles: ["sim-handle"],
      whyExplanation: "Making edge weights depend exponentially on squared feature distance turns the smoothing matrix state-dependent and strongly nonlinear. When two communities sit far apart, the bridge weight collapses near zero, preserving intra-cluster sharpness across many layers.",
      takeaway: "GAT attention sharpens neighborhood boundaries and preserves cluster distinctness.",
      goal: {
        prompt: "Switch Aggregation to GAT and set GAT Sharpness to 2.2 or higher.",
        check: (sim: LabG2Sim) => sim.view === "smooth" && sim.aggregation === "gat" && sim.attnSharpness >= 2.2,
        progressText: (sim: LabG2Sim) => `Agg: ${sim.aggregation.toUpperCase()}, Sharpness = ${sim.attnSharpness.toFixed(1)} (target >= 2.2)`
      },
      formalization: {
        label: "Graph Attention Coefficient",
        formula: "\\alpha_{ij} = \\frac{\\exp(\\text{LeakyReLU}(a^T [Wh_i \\parallel Wh_j]))}{\\sum_{k \\in \\mathcal{N}_i} \\exp(\\text{LeakyReLU}(a^T [Wh_i \\parallel Wh_k]))}",
        citations: ["kipf2017gcn", "lippe2025uvadlc"]
      },
      microCheck: {
        question: "Why does GAT help mitigate oversmoothing compared to standard GCN?",
        options: [
          "It assigns data-dependent attention weights that can downweight inter-cluster edges",
          "It adds infinite residual skip connections automatically",
          "It removes all graph edges during preprocessing",
          "It increases the graph diameter to infinity"
        ],
        correctIndex: 0,
        explanation: "GAT weights neighbor contributions based on feature similarity, preventing indiscriminate uniform averaging across cluster bridges."
      }
    },
    {
      id: "step-3",
      title: "Observing Community Collapse Across Depth L",
      body: "Reset to a shallow `GCN` stack at depth $L = 2$ with zero residual skip, where the blue and orange clusters remain well separated and **Dirichlet energy** reads `5.07` (down from `10.37` at $L = 0$). Raise **Layer Depth** $L$ to $10$ or higher using the slider or bottom canvas handle. Track the red marker sliding down the purple curve past `1.47` at $L = 10$ toward `0.58` at $L = 16$. As energy falls, both colored cliques converge into one blended neighborhood near the center.",
      tryPrompt: "Raise Layer Depth L to 10 or higher in Oversmoothing view.",
      presetPatch: { view: "smooth", aggregation: "gcn", depthL: 2, residualAlpha: 0.0, attnSharpness: 1.5 },
      bridgePages: [
        {
          id: "bridge-3",
          kicker: "Dirichlet Decay",
          title: "Exponential Energy Vanishing",
          body: "Why does unregularized stacking destroy cluster separation so predictably? Every pass of the normalized **Graph Laplacian** filter multiplies each non-constant **eigenvector** mode by a decay factor strictly smaller than `1`. Repeating that multiplication $L$ times shrinks cross-cluster contrast exponentially, just like repeated rounds of heat conduction between two copper blocks. Because **Dirichlet energy** sums squared neighbor differences across every edge, its purple curve drops geometrically toward zero as depth climbs.",
          callout: "Track the red marker sliding down the Dirichlet energy curve as depth L grows."
        }
      ],
      visibleControls: ["depthL", "aggregation"],
      visibleLayers: ["smooth"],
      focusHandles: ["sim-handle"],
      whyExplanation: "Degree-normalized averaging acts as a contractive diffusion step whose largest non-trivial eigenvalue sits strictly below unity. Stacking layers compounds that contraction geometrically, erasing high-frequency community distinctions in favor of a flat mean.",
      takeaway: "Deep GCN stacks suffer inevitable spectral collapse unless regularized.",
      goal: {
        prompt: "Raise Layer Depth L to 10 or higher in Oversmoothing view.",
        check: (sim: LabG2Sim) => sim.view === "smooth" && sim.depthL >= 10,
        progressText: (sim: LabG2Sim) => `Depth L = ${sim.depthL} (target >= 10)`
      },
      formalization: {
        label: "Dirichlet Energy Decay",
        formula: "E(X^{(l)}) = \\frac{1}{2} \\sum_{(u,v)} \\|x_u^{(l)} - x_v^{(l)}\\|^2 \\to 0 \\text{ as } l \\to \\infty",
        citations: ["kipf2017gcn", "xu2019gin"]
      },
      microCheck: {
        question: "What happens to the Dirichlet energy $E(X^{(l)})$ of a graph as layer depth $L$ goes to infinity under standard GCN?",
        options: [
          "It diverges to infinity",
          "It decays monotonically toward zero",
          "It oscillates indefinitely with constant amplitude",
          "It remains exactly equal to its initial value"
        ],
        correctIndex: 1,
        explanation: "Graph Laplacian smoothing contracts all node embeddings toward the stationary equilibrium, driving Dirichlet energy monotonically toward zero."
      }
    },
    {
      id: "step-4",
      title: "The 1-WL Isomorphism Collision Test",
      body: "Switch **View Mode** to `1-WL Test` to expose the discrete expressivity ceiling side by side. The left panel draws a single connected 6-ring ($C_6$), while the right panel draws two disjoint triangles ($2 \\times C_3$). Below each graph sits its **Fiedler connectivity** $\\lambda_2$, the second-smallest Laplacian eigenvalue: `1.00 > 0` proves $C_6$ is connected, whereas `0.00` proves $2 \\times C_3$ splits into two islands. Yet every node stays colored `c1` in both panels, proving 1-WL cannot tell them apart.",
      tryPrompt: "Switch View Mode to 1-WL Test to inspect structural isomorphism collisions.",
      presetPatch: { view: "smooth", aggregation: "sum", depthL: 6, residualAlpha: 0.2, attnSharpness: 1.5 },
      bridgePages: [
        {
          id: "bridge-4",
          kicker: "Concept Bridge",
          title: "From Spectral Oversmoothing to the 1-WL Limit",
          body: "Oversmoothing is a continuous failure where deep averaging blends node embeddings together. Even with strong skip connections or shallow depth, message-passing GNNs hit a separate discrete ceiling: the **1-Weisfeiler-Lehman (1-WL) color refinement** test. Each round updates a node's label by hashing its own color with the **multiset** (unordered bag with duplicates) of neighbor colors, equivalent to unrolling its **rooted subtree expansion**. Because both $C_6$ and $2 \\times C_3$ are **2-regular** (degree `2` everywhere), they yield identical color histograms forever.",
          callout: "Even without oversmoothing, local neighborhood trees blind 1-WL GNNs to global cycles."
        }
      ],
      visibleControls: ["view"],
      visibleLayers: ["wl"],
      focusHandles: [],
      whyExplanation: "Because a message-passing layer sees only the multiset of immediate neighbor vectors, it cannot count global loop lengths beyond local degree counts. Every vertex in both 2-regular graphs has an identical infinite tree of degree-2 neighbors, forcing identical 1-WL signatures and GNN outputs.",
      takeaway: "Standard GNNs cannot distinguish non-isomorphic regular graphs with matching local neighborhoods.",
      goal: {
        prompt: "Switch View Mode to 1-WL Test.",
        check: (sim: LabG2Sim) => sim.view === "wl",
        progressText: (sim: LabG2Sim) => `View: ${sim.view === "wl" ? "1-WL Test" : "Oversmoothing"}`
      },
      formalization: {
        label: "Weisfeiler-Lehman Refinement",
        formula: "\\text{Color}_v^{(t+1)} = \\text{Hash}\\left( \\text{Color}_v^{(t)}, \\{\\!\\{ \\text{Color}_u^{(t)} \\mid u \\in \\mathcal{N}_v \\}\\!\\} \\right)",
        citations: ["xu2019gin", "lippe2025uvadlc"]
      },
      microCheck: {
        question: "Why does the 1-Weisfeiler-Lehman test fail to distinguish a 6-cycle from two disjoint 3-cycles?",
        options: [
          "Because both graphs are 2-regular and every node has identical rooted neighborhood trees",
          "Because 1-WL only operates on directed acyclic graphs",
          "Because the number of nodes differs between the two graphs",
          "Because Fiedler values are identical for all graphs"
        ],
        correctIndex: 0,
        explanation: "In both $C_6$ and $2 \\times C_3$, every node has degree 2 and identical symmetric neighborhoods at every depth, yielding identical 1-WL color signatures."
      }
    }
  ],

  masteryQuiz: [
    {
      id: "quiz-1",
      title: "Spectral Oversmoothing",
      kicker: "Graph Theory",
      question: "What is the primary cause of spectral oversmoothing in deep Graph Neural Networks?",
      options: [
        "Vanishing gradients in the backward pass",
        "Repeated low-pass graph Laplacian filtering that contracts node representations",
        "Excessive parameter count in linear projection layers",
        "Non-linear activation functions destroying feature norms"
      ],
      correctIndex: 1,
      hint: "Think about how repeated neighborhood averaging affects high-frequency differences across edges.",
      explanation: "Message passing acts as graph Laplacian smoothing, which dampens high frequencies and collapses all node features into a uniform subspace."
    },
    {
      id: "quiz-2",
      title: "Dirichlet Energy",
      kicker: "Metrics",
      question: "How does the Dirichlet energy $E(X^{(l)}) = \\frac{1}{2} \\sum_{(u,v)} \\|x_u^{(l)} - x_v^{(l)}\\|^2$ behave as layer depth $L$ increases without skip connections?",
      options: [
        "It increases exponentially",
        "It fluctuates randomly around its initial value",
        "It decays monotonically toward zero",
        "It remains constant across all layers"
      ],
      correctIndex: 2,
      hint: "As representations become identical across nodes, consider what happens to pairwise differences.",
      explanation: "As node embeddings converge toward a common value, pairwise differences across edges vanish, driving Dirichlet energy toward zero."
    },
    {
      id: "quiz-3",
      title: "Residual Mitigation",
      kicker: "Architecture",
      question: "How do residual skip connections help mitigate oversmoothing in deep GNNs?",
      options: [
        "By allowing each layer to retain a fraction of its input features from previous layers",
        "By doubling the number of attention heads",
        "By removing all edges between different communities",
        "By enforcing orthogonal weight initializations"
      ],
      correctIndex: 0,
      hint: "Residuals add a direct weighted path from input $X^{(l)}$ to $X^{(l+1)}$.",
      explanation: "Blending aggregated neighbor features with original node features preserves local cluster separation and prevents energy collapse."
    },
    {
      id: "quiz-4",
      title: "1-WL Expressivity Limit",
      kicker: "Isomorphism",
      question: "What theoretical limit governs the distinguishing power of standard message passing GNNs?",
      options: [
        "The Universal Approximation Theorem for MLPs",
        "The 1-Weisfeiler-Lehman (1-WL) graph isomorphism test",
        "The Nyquist-Shannon sampling theorem",
        "The Courant-Fischer minimax theorem"
      ],
      correctIndex: 1,
      hint: "Think of the iterative color-refinement algorithm on neighborhood multisets.",
      explanation: "Standard neighborhood aggregation is at most as powerful as the 1-WL color refinement algorithm in distinguishing non-isomorphic graphs."
    },
    {
      id: "quiz-5",
      title: "Graph Attention Networks",
      kicker: "GAT",
      question: "What key mechanism distinguishes GAT from standard GCN aggregation?",
      options: [
        "Fixed uniform edge weights based on inverse square root degrees",
        "Data-dependent attention coefficients computed from feature similarities",
        "Global pooling across all nodes in the graph simultaneously",
        "Random dropout applied to adjacency matrix entries"
      ],
      correctIndex: 1,
      hint: "GAT computes dynamic edge weights using feature similarity rather than fixed degrees.",
      explanation: "GAT evaluates feature-based attention weights for each neighbor, enabling selective filtering and suppressing cross-bridge oversmoothing."
    }
  ],

  diveDeeper: [
    {
      id: "dd-1",
      title: "Semi-Supervised Classification with Graph Convolutional Networks",
      category: "architecture",
      markdown: "Kipf and Welling (2017) introduced Graph Convolutional Networks (GCNs), approximating spectral graph convolutions with first-order local neighborhood averaging.",
      formula: "H^{(l+1)} = \\sigma\\left(\\tilde{D}^{-\\frac{1}{2}} \\tilde{A} \\tilde{D}^{-\\frac{1}{2}} H^{(l)} W^{(l)}\\right)",
      citations: ["kipf2017gcn"]
    },
    {
      id: "dd-2",
      title: "Powerful Graph Neural Networks (GIN)",
      category: "theory",
      markdown: "Xu et al. (2019) proved that message-passing GNNs are at most as powerful as the 1-WL test and formulated Graph Isomorphism Networks (GIN) to achieve maximum expressivity.",
      formula: "h_v^{(k)} = \\Phi\\left( h_v^{(k-1)} + \\sum_{u \\in \\mathcal{N}_v} \\psi(h_u^{(k-1)}) \\right)",
      citations: ["xu2019gin"]
    },
    {
      id: "dd-3",
      title: "Graph Neural Networks & Spectral Oversmoothing",
      category: "systems",
      markdown: "UvA Deep Learning II covers spectral graph theory, Laplacian smoothing, Dirichlet energy decay, and mitigation techniques including residual connections and generalized dropedge.",
      formula: "E(X) = \\frac{1}{2} \\text{Tr}(X^T L X)",
      citations: ["lippe2025uvadlc"]
    }
  ],

  getHandles: (safe: SafeRect, state: LabRenderState<LabG2Sim>): DragHandle[] => {
    syncSimWithParams(state.sim, state.params);
    if (state.sim.view === "wl") return [];
    const panels = computeResponsiveTwoPanels(safe, true, true);
    const left = estimatePanelInnerRect(panels.left);
    const { trackX, trackW, trackY } = getDepthTrackGeom(left);
    const frac = (state.sim.depthL - 1) / 15;
    return [
      {
        id: "sim-handle",
        x: trackX + frac * trackW,
        y: trackY,
        radius: 9,
        label: `Depth L=${state.sim.depthL}`
      }
    ];
  },

  onDrag: (handleId: string, pointer: PointerCtx, sim: LabG2Sim) => {
    if (handleId !== "sim-handle" || sim.view !== "smooth") return;
    const panels = computeResponsiveTwoPanels(pointer.safe, true, true);
    const left = estimatePanelInnerRect(panels.left);
    const { trackX, trackW } = getDepthTrackGeom(left);
    const frac = clamp((pointer.x - trackX) / Math.max(1, trackW), 0, 1);
    const nextDepthL = clamp(Math.round(1 + frac * 15), 1, 16);
    sim.depthL = nextDepthL;
    sim.lastParamsKey = buildParamsKey(sim);
    pointer.setParam?.("depthL", nextDepthL);
  },

  getHud: (sim: LabG2Sim, params: LabParams): HudMetric[] => {
    syncSimWithParams(sim, params);
    const res = computeGnnOversmoothingAndWl({
      aggregation: sim.aggregation,
      depthL: sim.depthL,
      residualAlpha: sim.residualAlpha,
      attnSharpness: sim.attnSharpness
    });
    const curDir = res.dirichletHistory[sim.depthL] ?? res.dirichletHistory[res.dirichletHistory.length - 1];
    const aggLabel =
      sim.aggregation === "gcn"
        ? "GCN"
        : sim.aggregation === "mean"
        ? "Mean"
        : sim.aggregation === "gat"
        ? "GAT"
        : "Sum";
    return [
      { label: "View Mode", value: sim.view === "smooth" ? "Oversmoothing" : "1-WL Test", tone: "blue" },
      { label: "Aggregation", value: aggLabel, tone: "purple" },
      { label: "Layer Depth", value: `L=${sim.depthL}`, tone: "ink" },
      { label: "Dirichlet Energy", value: curDir.toFixed(2), tone: curDir > 2.0 ? "green" : "red" }
    ];
  },

  draw: (ctx: CanvasRenderingContext2D, safe: SafeRect, state: LabRenderState<LabG2Sim>) => {
    syncSimWithParams(state.sim, state.params);
    const sim = state.sim;
    const panels = computeResponsiveTwoPanels(safe, true, true);

    const res = computeGnnOversmoothingAndWl({
      aggregation: sim.aggregation,
      depthL: sim.depthL,
      residualAlpha: sim.residualAlpha,
      attnSharpness: sim.attnSharpness
    });

    if (sim.view === "smooth") {
      const left = drawPanelFrame(
        ctx,
        panels.left.x,
        panels.left.y,
        panels.left.w,
        panels.left.h,
        "Barbell Embedding Space",
        undefined,
        PALETTE.blue
      );
      const right = drawPanelFrame(
        ctx,
        panels.right.x,
        panels.right.y,
        panels.right.w,
        panels.right.h,
        "Dirichlet Energy Decay",
        undefined,
        PALETTE.purple
      );
      const isCompact = left.w < 260 || left.h < 175;
      const { trackX, trackW, trackY } = getDepthTrackGeom(left);

      // Left panel (clipped inside left inner rect)
      ctx.save();
      ctx.beginPath();
      ctx.rect(left.x, left.y, left.w, left.h);
      ctx.clip();

      const plotTop = left.y + 18;
      const plotBot = trackY - 22;
      const plotH = Math.max(36, plotBot - plotTop);
      const cx = left.cx;
      const cy = plotTop + plotH * 0.5;
      const scaleX = (left.w - 32) / 3.8;
      const scaleY = (plotH - 16) / 1.7;
      const scale = Math.max(12, Math.min(scaleX, scaleY));

      const emb = res.embeddings;
      const initEmb = res.initialFeatures;

      // Subtle ghost rings for initial cluster positions
      for (let i = 0; i < 8; i++) {
        const ix = cx + initEmb[i][0] * scale;
        const iy = cy + initEmb[i][1] * scale;
        ctx.strokeStyle = i < 4 ? "rgba(42, 120, 214, 0.22)" : "rgba(235, 104, 52, 0.22)";
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.arc(ix, iy, isCompact ? 4 : 5, 0, Math.PI * 2);
        ctx.stroke();
      }

      // Compute raw screen positions and separate overlapping collapsed nodes so all 8 stay countable
      const nodeR = isCompact ? 5.2 : 6.6;
      const minSep = nodeR * 2 + 2.5;
      const dispX = emb.map((p) => cx + p[0] * scale);
      const dispY = emb.map((p) => cy + p[1] * scale);
      const anchorX = [...dispX];
      const anchorY = [...dispY];

      for (let iter = 0; iter < 8; iter++) {
        for (let i = 0; i < 8; i++) {
          for (let j = i + 1; j < 8; j++) {
            const dx = dispX[j] - dispX[i];
            const dy = dispY[j] - dispY[i];
            const dist = Math.hypot(dx, dy);
            if (dist < minSep) {
              // Deterministic separation direction when collapsed to identical coordinates
              const fallbackAngle = ((i * 3 + j) * Math.PI) / 4;
              const ux = dist > 0.25 ? dx / dist : Math.cos(fallbackAngle);
              const uy = dist > 0.25 ? dy / dist : Math.sin(fallbackAngle);
              const push = (minSep - dist) * 0.5;
              dispX[i] -= ux * push;
              dispY[i] -= uy * push;
              dispX[j] += ux * push;
              dispY[j] += uy * push;
            }
          }
        }
        // Keep separated nodes tightly anchored near their true collapsed centroid
        for (let i = 0; i < 8; i++) {
          const ox = dispX[i] - anchorX[i];
          const oy = dispY[i] - anchorY[i];
          const od = Math.hypot(ox, oy);
          const maxDrift = minSep * 1.15;
          if (od > maxDrift) {
            dispX[i] = anchorX[i] + (ox / od) * maxDrift;
            dispY[i] = anchorY[i] + (oy / od) * maxDrift;
          }
          dispX[i] = clamp(dispX[i], left.x + nodeR + 4, left.x + left.w - nodeR - 4);
          dispY[i] = clamp(dispY[i], plotTop + nodeR + 2, plotBot - nodeR - 2);
        }
      }

      // Draw edges between separated display positions
      ctx.strokeStyle = PALETTE.line;
      ctx.lineWidth = 1.4;
      const seenEdge = new Set<string>();
      for (const [u, v] of res.edges) {
        const key = u < v ? `${u}-${v}` : `${v}-${u}`;
        if (seenEdge.has(key)) continue;
        seenEdge.add(key);
        ctx.beginPath();
        ctx.moveTo(dispX[u], dispY[u]);
        ctx.lineTo(dispX[v], dispY[v]);
        ctx.stroke();
      }

      // Draw nodes with crisp white rings and collision-free labels
      const placedLabels: { x: number; y: number }[] = [];
      for (let i = 0; i < 8; i++) {
        const px = dispX[i];
        const py = dispY[i];
        const isComm0 = i < 4;

        ctx.fillStyle = isComm0 ? PALETTE.blue : PALETTE.orange;
        ctx.beginPath();
        ctx.arc(px, py, nodeR, 0, Math.PI * 2);
        ctx.fill();
        ctx.strokeStyle = "#ffffff";
        ctx.lineWidth = 1.8;
        ctx.stroke();

        const lx = px;
        const ly = py - nodeR - 3;
        if (
          ly > plotTop + 6 &&
          !placedLabels.some((pl) => Math.abs(pl.x - lx) < 16 && Math.abs(pl.y - ly) < 11)
        ) {
          ctx.fillStyle = PALETTE.ink;
          ctx.font = "9px sans-serif";
          ctx.textAlign = "center";
          ctx.textBaseline = "alphabetic";
          ctx.fillText(`v${i}`, lx, ly);
          placedLabels.push({ x: lx, y: ly });
        }
      }

      ctx.fillStyle = PALETTE.sub;
      ctx.font = isCompact ? "9px sans-serif" : "10px sans-serif";
      ctx.textAlign = "left";
      ctx.textBaseline = "alphabetic";
      ctx.fillText(`L=${sim.depthL} | α=${sim.residualAlpha.toFixed(2)}`, left.x + 8, left.y + 13);

      // Depth track docked cleanly below plot area
      ctx.strokeStyle = PALETTE.line;
      ctx.lineWidth = 3;
      ctx.lineCap = "round";
      ctx.beginPath();
      ctx.moveTo(trackX, trackY);
      ctx.lineTo(trackX + trackW, trackY);
      ctx.stroke();
      ctx.restore();

      // Right panel: Dirichlet energy curve for l = 0..16 (clipped inside right)
      ctx.save();
      ctx.beginPath();
      ctx.rect(right.x, right.y, right.w, right.h);
      ctx.clip();

      const rx = right.x + (isCompact ? 28 : 36);
      const ry = right.y + (isCompact ? 20 : 26);
      const rw = Math.max(80, right.w - (isCompact ? 40 : 52));
      const rh = Math.max(46, right.h - (isCompact ? 38 : 50));

      const maxEnergy = Math.max(10.0, ...res.dirichletHistory);
      ctx.strokeStyle = PALETTE.line;
      ctx.lineWidth = 1;
      ctx.strokeRect(rx, ry, rw, rh);

      ctx.fillStyle = PALETTE.mute;
      ctx.font = "8.5px ui-monospace, monospace";
      ctx.textAlign = "right";
      ctx.textBaseline = "middle";
      ctx.fillText(maxEnergy.toFixed(1), rx - 4, ry + 4);
      if (rh >= 38) {
        ctx.fillText((maxEnergy * 0.5).toFixed(1), rx - 4, ry + rh * 0.5);
      }
      ctx.fillText("0", rx - 4, ry + rh - 3);

      ctx.strokeStyle = PALETTE.purple;
      ctx.lineWidth = 2.5;
      ctx.beginPath();
      for (let l = 0; l <= 16; l++) {
        const eVal = res.dirichletHistory[l] ?? 0;
        const xCoord = rx + (l / 16) * rw;
        const yCoord = ry + rh - (eVal / maxEnergy) * rh;
        if (l === 0) ctx.moveTo(xCoord, yCoord);
        else ctx.lineTo(xCoord, yCoord);
      }
      ctx.stroke();

      const activeL = clamp(sim.depthL, 0, 16);
      const activeE = res.dirichletHistory[activeL] ?? 0;
      const markerX = rx + (activeL / 16) * rw;
      const markerY = ry + rh - (activeE / maxEnergy) * rh;

      ctx.fillStyle = PALETTE.red;
      ctx.beginPath();
      ctx.arc(markerX, markerY, 4.8, 0, Math.PI * 2);
      ctx.fill();

      ctx.fillStyle = PALETTE.ink;
      ctx.font = isCompact ? "bold 9.5px sans-serif" : "bold 11px sans-serif";
      ctx.textAlign = "left";
      ctx.textBaseline = "alphabetic";
      ctx.fillText(`Dirichlet E(X^${activeL}) = ${activeE.toFixed(2)}`, rx, ry - 6);

      ctx.fillStyle = PALETTE.sub;
      ctx.font = "9px sans-serif";
      ctx.textAlign = "center";
      ctx.fillText("Layer Depth l (0 to 16)", rx + rw * 0.5, ry + rh + 13);
      ctx.restore();

      const handles = labG2GnnOversmoothingWl.getHandles
        ? labG2GnnOversmoothingWl.getHandles(safe, state)
        : [];
      for (const h of handles) {
        drawDragHandle(ctx, h, {
          hovered: isHandleFocused(state, h.id) || state.hoveredHandle === h.id,
          bounds: left
        });
      }
    } else {
      const left = drawPanelFrame(
        ctx,
        panels.left.x,
        panels.left.y,
        panels.left.w,
        panels.left.h,
        "C6 Ring Graph",
        undefined,
        PALETTE.blue
      );
      const right = drawPanelFrame(
        ctx,
        panels.right.x,
        panels.right.y,
        panels.right.w,
        panels.right.h,
        "2 x C3 Disjoint Triangles",
        undefined,
        PALETTE.orange
      );
      const isCompact = left.w < 260 || left.h < 180;

      const drawRingGraph = (
        panel: SafeRect,
        edges: [number, number][],
        colors: number[],
        fiedler: number,
        titleBadge: string,
        isTwoTriangles: boolean
      ) => {
        ctx.save();
        ctx.beginPath();
        ctx.rect(panel.x, panel.y, panel.w, panel.h);
        ctx.clip();

        const sideBadge = panel.h < 105 && panel.w >= 210;
        const cx = sideBadge ? panel.x + panel.w * 0.27 : panel.x + panel.w * 0.5;
        const badgeReserve = sideBadge ? 4 : isCompact ? 28 : 34;
        const graphAreaH = Math.max(30, panel.h - badgeReserve);
        const cy = sideBadge ? panel.cy : panel.y + 4 + graphAreaH * 0.5;
        const maxRByH = Math.max(10, (graphAreaH - 18) * 0.44);
        const maxRByW = sideBadge ? panel.w * 0.19 : panel.w * 0.3;
        const r = Math.min(maxRByW, maxRByH);
        const nodeR = isTwoTriangles
          ? Math.max(5.5, Math.min(9.5, r * 0.34))
          : Math.max(6, Math.min(10.5, r * 0.3));
        const n = colors.length;

        const coords: [number, number][] = [];
        if (isTwoTriangles) {
          const c1x = cx - r * 0.72;
          const c2x = cx + r * 0.72;
          const rTri = r * 0.48;
          for (let i = 0; i < 3; i++) {
            const ang = (i * 2 * Math.PI) / 3 - Math.PI * 0.5;
            coords.push([c1x + rTri * Math.cos(ang), cy + rTri * Math.sin(ang)]);
          }
          for (let i = 0; i < 3; i++) {
            const ang = (i * 2 * Math.PI) / 3 - Math.PI * 0.5;
            coords.push([c2x + rTri * Math.cos(ang), cy + rTri * Math.sin(ang)]);
          }
        } else {
          for (let i = 0; i < 6; i++) {
            const ang = (i * 2 * Math.PI) / 6 - Math.PI * 0.5;
            coords.push([cx + r * Math.cos(ang), cy + r * Math.sin(ang)]);
          }
        }

        ctx.strokeStyle = PALETTE.line;
        ctx.lineWidth = 2;
        const seen = new Set<string>();
        for (const [u, v] of edges) {
          const key = u < v ? `${u}-${v}` : `${v}-${u}`;
          if (seen.has(key)) continue;
          seen.add(key);
          ctx.beginPath();
          ctx.moveTo(coords[u][0], coords[u][1]);
          ctx.lineTo(coords[v][0], coords[v][1]);
          ctx.stroke();
        }

        const paletteColors = [PALETTE.blue, PALETTE.purple, PALETTE.green, PALETTE.orange, PALETTE.red, PALETTE.amber];
        for (let i = 0; i < n; i++) {
          const [px, py] = coords[i];
          const colId = colors[i] % paletteColors.length;

          ctx.fillStyle = paletteColors[colId];
          ctx.beginPath();
          ctx.arc(px, py, nodeR, 0, Math.PI * 2);
          ctx.fill();
          ctx.strokeStyle = "#ffffff";
          ctx.lineWidth = 1.8;
          ctx.stroke();

          ctx.fillStyle = "#ffffff";
          ctx.font = isCompact ? "bold 7.5px sans-serif" : "bold 9.5px sans-serif";
          ctx.textAlign = "center";
          ctx.textBaseline = "middle";
          ctx.fillText(`c${colors[i]}`, px, py + 0.5);
        }

        ctx.textBaseline = "alphabetic";
        ctx.fillStyle = PALETTE.ink;
        ctx.font = isCompact ? "bold 9px sans-serif" : "bold 11px sans-serif";
        ctx.textAlign = "center";
        if (sideBadge) {
          const bx = panel.x + panel.w * 0.72;
          ctx.fillText(titleBadge, bx, panel.cy - 4);
          ctx.fillStyle = PALETTE.sub;
          ctx.font = "8.5px sans-serif";
          ctx.fillText(`Fiedler λ₂ = ${fiedler.toFixed(2)}`, bx, panel.cy + 11);
        } else {
          ctx.fillText(titleBadge, cx, panel.y + panel.h - (isCompact ? 15 : 19));

          ctx.fillStyle = PALETTE.sub;
          ctx.font = isCompact ? "8.5px sans-serif" : "10px sans-serif";
          ctx.fillText(`Fiedler λ₂ = ${fiedler.toFixed(2)}`, cx, panel.y + panel.h - 4);
        }

        ctx.restore();
      };

      drawRingGraph(left, res.edgesC6, res.wlColorsC6, res.fiedlerC6, "C6: 6-Cycle (1-WL Collision)", false);
      drawRingGraph(right, res.edges2C3, res.wlColors2C3, res.fiedler2C3, "2 x C3: Disjoint Triangles", true);
    }
  },

  Inspector: LabG2Inspector
};
