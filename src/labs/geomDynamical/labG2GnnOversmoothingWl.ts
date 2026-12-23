import React from "react";
import {
  PALETTE,
  clamp,
  computeResponsiveTwoPanels,
  drawDragHandle,
  drawPanelFrame,
  isHandleFocused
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

function toSimParams(params: LabParams): LabG2Sim {
  const viewRaw = String(params.view ?? "smooth");
  const view: "smooth" | "wl" = viewRaw === "wl" ? "wl" : "smooth";
  const aggRaw = String(params.aggregation ?? "gcn");
  const aggregation: "gcn" | "mean" | "gat" | "sum" =
    aggRaw === "mean" || aggRaw === "gat" || aggRaw === "sum" ? aggRaw : "gcn";
  const depthL = clamp(Math.round(Number(params.depthL ?? 12)), 1, 16);
  const residualAlpha = clamp(Number(params.residualAlpha ?? 0.0), 0, 0.85);
  const attnSharpness = clamp(Number(params.attnSharpness ?? 1.5), 0.2, 4.0);
  const lastParamsKey = `${view}|${aggregation}|${depthL}|${residualAlpha.toFixed(2)}|${attnSharpness.toFixed(2)}`;
  return { view, aggregation, depthL, residualAlpha, attnSharpness, lastParamsKey };
}

function syncSimWithParams(sim: LabG2Sim, params: LabParams): void {
  const next = toSimParams(params);
  if (sim.lastParamsKey !== next.lastParamsKey) {
    Object.assign(sim, next);
  }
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
      React.createElement("label", { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } }, `Residual Skip alpha: ${p.residualAlpha.toFixed(2)}`),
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
  controlsSummary: "Switch between oversmoothing and 1-WL expressivity views, select aggregation rule, depth L, and residual skip weight.",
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
      label: "Residual Skip alpha",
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
      body: "Graph Neural Networks compute node representations by iteratively aggregating features from local graph neighborhoods. While powerful, repeated local averaging acts as a low-pass graph filter.",
      callout: "Message passing iteratively mixes features across graph edges.",
      presetPatch: { view: "smooth", aggregation: "gcn", depthL: 2, residualAlpha: 0.0, attnSharpness: 1.5 }
    },
    {
      id: "intro-2",
      kicker: "Spectral Filtering",
      title: "Graph Laplacian Smoothing",
      body: "As shown in [Lab M.2](#lab=gaussian-precision-exponential-family), symmetric normalization divides signals by square root degrees. Repeated multiplication by the normalized adjacency matrix contracts high-frequency graph variations.",
      callout: "GCN aggregation dampens high-frequency graph signals like a diffusion operator.",
      presetPatch: { view: "smooth", aggregation: "gcn", depthL: 6, residualAlpha: 0.0, attnSharpness: 1.5 }
    },
    {
      id: "intro-3",
      kicker: "Dirichlet Energy Decay",
      title: "The Spectral Oversmoothing Collapse",
      body: "As layer depth $L$ grows, Dirichlet energy $E(X^{(l)}) = \\frac{1}{2} \\sum_{(u,v)} \\|x_u^{(l)} - x_v^{(l)}\\|^2$ decays exponentially toward zero, causing all node embeddings to collapse into a single indistinguishable vector.",
      callout: "Deep message passing wipes out all cluster separation as Dirichlet energy vanishes.",
      presetPatch: { view: "smooth", aggregation: "gcn", depthL: 16, residualAlpha: 0.0, attnSharpness: 1.5 }
    },
    {
      id: "intro-4",
      kicker: "Mitigation Strategies",
      title: "Residual Skips and Attention",
      body: "To prevent oversmoothing, architectures employ residual skip connections $x^{(l+1)} = (1-\\alpha) \\text{Agg}(x^{(l)}) + \\alpha x^{(l)}$ or Graph Attention Networks (GAT) that assign dynamic similarity weights to neighbors.",
      callout: "Residual skips retain local anchor features while GAT sharpens neighbor focus.",
      presetPatch: { view: "smooth", aggregation: "gat", depthL: 12, residualAlpha: 0.6, attnSharpness: 3.0 }
    },
    {
      id: "intro-5",
      kicker: "Expressivity Limit",
      title: "The 1-Weisfeiler-Lehman Isomorphism Test",
      body: "Beyond spectral smoothing, standard message passing is bounded in graph isomorphism expressivity by the 1-WL color refinement test, failing on regular graphs with identical degree profiles just like physical diffusion operators in [Lab 1.12](#lab=diffusion-graph-nets-bifurcation-w2).",
      callout: "Message passing cannot distinguish regular graphs that share local subtree neighborhoods.",
      presetPatch: { view: "wl", aggregation: "gcn", depthL: 4, residualAlpha: 0.0, attnSharpness: 1.5 }
    }
  ],

  steps: [
    {
      id: "step-1",
      title: "Preventing Oversmoothing with Residual Skips",
      body: "In the left panel, an 8-node barbell graph embeds two clusters (blue vs orange). At deep layer $L = 16$ with zero residual skip, representations collapse. Raise the residual skip weight alpha to $0.50$ or higher in the inspector to keep Dirichlet energy above $2.5$ and preserve community separation.",
      tryPrompt: "Raise residualAlpha to 0.50 or higher to maintain Dirichlet energy above 2.5.",
      presetPatch: { view: "smooth", aggregation: "gcn", depthL: 16, residualAlpha: 0.0, attnSharpness: 1.5 },
      visibleControls: ["residualAlpha", "depthL"],
      visibleLayers: ["smooth"],
      focusHandles: ["sim-handle"],
      whyExplanation: "Skipping local aggregation preserves the identity of previous layer features, preventing Dirichlet energy from decaying to zero.",
      takeaway: "Residual connections anchor node representations against spectral oversmoothing.",
      goal: {
        prompt: "Raise residualAlpha to 0.50 or higher in Oversmoothing view.",
        check: (sim: LabG2Sim) => sim.view === "smooth" && sim.residualAlpha >= 0.5,
        progressText: (sim: LabG2Sim) => `alpha = ${sim.residualAlpha.toFixed(2)} (target >= 0.50)`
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
      body: "Switch the aggregation rule from GCN to GAT, and raise GAT Sharpness to $2.2$ or higher. Observe how attention weights selectively isolate intra-community neighbors while downweighting cross-bridge connections.",
      tryPrompt: "Switch aggregation to GAT and set attnSharpness to 2.2 or higher.",
      presetPatch: { view: "smooth", aggregation: "mean", depthL: 12, residualAlpha: 0.0, attnSharpness: 1.5 },
      bridgePages: [
        {
          id: "bridge-2",
          kicker: "Attention Weights",
          title: "Dynamic Neighborhood Filtering",
          body: "Graph attention calculates feature similarity coefficients, allowing nodes to ignore irrelevant neighbors and mitigate oversmoothing.",
          callout: "Notice how GAT sharpness focuses message passing on cluster members."
        }
      ],
      visibleControls: ["aggregation", "attnSharpness"],
      visibleLayers: ["smooth"],
      focusHandles: ["sim-handle"],
      whyExplanation: "Attention mechanisms make message passing non-linear and feature-dependent, preventing uniform low-pass collapse.",
      takeaway: "GAT attention sharpens neighborhood boundaries and preserves cluster distinctness.",
      goal: {
        prompt: "Switch aggregation to GAT and set attnSharpness to 2.2 or higher.",
        check: (sim: LabG2Sim) => sim.view === "smooth" && sim.aggregation === "gat" && sim.attnSharpness >= 2.2,
        progressText: (sim: LabG2Sim) => `Agg: GAT, Sharpness = ${sim.attnSharpness.toFixed(1)} (target >= 2.2)`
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
        explanation: "GAT weights neighbor contributions based on feature similarity, preventing indiscriminate uniform averaging."
      }
    },
    {
      id: "step-3",
      title: "Observing Community Collapse Across Depth L",
      body: "Start with a shallow GCN stack at depth $L = 2$. Now increase Layer Depth $L$ to $10$ or higher and watch the right-panel Dirichlet energy curve plunge toward zero as the two clusters merge into a single point.",
      tryPrompt: "Raise Layer Depth L to 10 or higher in Oversmoothing view.",
      presetPatch: { view: "smooth", aggregation: "gcn", depthL: 2, residualAlpha: 0.0, attnSharpness: 1.5 },
      bridgePages: [
        {
          id: "bridge-3",
          kicker: "Dirichlet Decay",
          title: "Exponential Energy Vanishing",
          body: "Each successive layer contracts the span of node representations, causing Dirichlet energy to decay exponentially with depth $L$.",
          callout: "Track the active depth marker along the Dirichlet energy decay curve."
        }
      ],
      visibleControls: ["depthL", "aggregation"],
      visibleLayers: ["smooth"],
      focusHandles: ["sim-handle"],
      whyExplanation: "Repeated stochastic matrix multiplication contracts all vectors toward the stationary distribution of the random walk.",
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
        explanation: "Graph Laplacian smoothing contracts all node embeddings toward the local mean, driving Dirichlet energy to zero."
      }
    },
    {
      id: "step-4",
      title: "The 1-WL Isomorphism Collision Test",
      body: "Switch the view mode to 1-WL Test. The left panel renders a 6-cycle ($C_6$) and the right panel renders two disjoint 3-cycles ($2 \\times C_3$). Observe how both graphs produce identical 1-WL color histograms and Fiedler value badges, demonstrating the expressivity limit of standard message passing.",
      tryPrompt: "Switch view mode to 1-WL Test to inspect structural isomorphism collisions.",
      presetPatch: { view: "smooth", aggregation: "sum", depthL: 6, residualAlpha: 0.2, attnSharpness: 1.5 },
      bridgePages: [
        {
          id: "bridge-4",
          kicker: "Expressivity Limit",
          title: "Beyond 1-WL via Subgraph Counts",
          body: "While 1-WL fails to distinguish $C_6$ from $2 \\times C_3$, augmenting message passing with cycle counts or higher-order relational structures overcomes the limit.",
          callout: "Compare the Fiedler eigenvalue and triangle counts between panels."
        }
      ],
      visibleControls: ["view"],
      visibleLayers: ["wl"],
      focusHandles: ["sim-handle"],
      whyExplanation: "Standard neighborhood aggregation is bounded by the Weisfeiler-Lehman subtree refinement hierarchy.",
      takeaway: "Standard GNNs cannot distinguish non-isomorphic regular graphs with matching local neighborhoods.",
      goal: {
        prompt: "Switch view mode to 1-WL Test.",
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
          "Because both graphs are 2-regular and every node has identical 2-hop neighborhood trees",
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
      hint: "Think about how neighborhood averaging affects high-frequency graph signals.",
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
      hint: "As representations become identical across nodes, what happens to pairwise differences?",
      explanation: "As node embeddings converge to a common value, pairwise differences vanish, driving Dirichlet energy to zero."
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
      hint: "Residuals add a direct path from input $X^{(l)}$ to $X^{(l+1)}$",
      explanation: "Blending aggregated neighbor features with original features preserves local cluster separation and prevents energy collapse."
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
      hint: "Named after two Soviet mathematicians and a German mathematician.",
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
      hint: "GAT computes dynamic weights using a shared attention mechanism.",
      explanation: "GAT evaluates feature-based attention weights for each neighbor, enabling selective filtering and suppressing oversmoothing."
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
    return [
      {
        id: "sim-handle",
        x: panels.left.x + panels.left.w * 0.5,
        y: panels.left.y + panels.left.h - 20,
        radius: 10,
        label: `depth: L=${state.sim.depthL}`
      }
    ];
  },

  onDrag: (handleId: string, pointer: PointerCtx, sim: LabG2Sim) => {
    if (handleId === "sim-handle") {
      sim.depthL = clamp(Math.round(sim.depthL + pointer.dx * 0.05), 1, 16);
      sim.residualAlpha = clamp(sim.residualAlpha - pointer.dy * 0.005, 0, 0.85);
    }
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
      const left = drawPanelFrame(ctx, panels.left.x, panels.left.y, panels.left.w, panels.left.h, "Barbell Embedding Space", undefined, PALETTE.blue);
      const right = drawPanelFrame(ctx, panels.right.x, panels.right.y, panels.right.w, panels.right.h, "Dirichlet Energy Decay", undefined, PALETTE.purple);
      const isCompact = left.w < 260 || left.h < 220;

      // Left panel: 8-node barbell embedding scatter
      const cx = left.x + left.w * 0.5;
      const cy = left.y + left.h * 0.5;
      const scale = Math.min(left.w, left.h) * 0.22;

      ctx.save();
      // Draw edges
      ctx.strokeStyle = PALETTE.line;
      ctx.lineWidth = 1.5;
      const emb = res.embeddings;
      const initEmb = res.initialFeatures;

      for (const [u, v] of res.edges) {
        const p1 = emb[u];
        const p2 = emb[v];
        ctx.beginPath();
        ctx.moveTo(cx + p1[0] * scale, cy + p1[1] * scale);
        ctx.lineTo(cx + p2[0] * scale, cy + p2[1] * scale);
        ctx.stroke();
      }

      // Draw nodes with collision-aware labels
      const placedLabels: { x: number; y: number }[] = [];
      for (let i = 0; i < 8; i++) {
        const p = emb[i];
        const px = cx + p[0] * scale;
        const py = cy + p[1] * scale;
        const isComm0 = i < 4;

        ctx.fillStyle = isComm0 ? PALETTE.blue : PALETTE.orange;
        ctx.beginPath();
        ctx.arc(px, py, 7, 0, Math.PI * 2);
        ctx.fill();
        ctx.strokeStyle = "#ffffff";
        ctx.lineWidth = 2;
        ctx.stroke();

        const lx = px;
        const ly = py - 10;
        if (!placedLabels.some((pl) => Math.abs(pl.x - lx) < 16 && Math.abs(pl.y - ly) < 11)) {
          ctx.fillStyle = PALETTE.ink;
          ctx.font = "9px sans-serif";
          ctx.textAlign = "center";
          ctx.fillText(`v${i}`, lx, ly);
          placedLabels.push({ x: lx, y: ly });
        }
      }

      ctx.fillStyle = PALETTE.sub;
      ctx.font = isCompact ? "9px sans-serif" : "10px sans-serif";
      ctx.textAlign = "left";
      ctx.fillText(`L=${sim.depthL} | alpha=${sim.residualAlpha.toFixed(2)}`, left.x + 12, left.y + 22);

      // Right panel: Dirichlet energy curve for l = 0..16
      const rx = right.x + 24;
      const ry = right.y + 30;
      const rw = Math.max(100, right.w - 48);
      const rh = Math.max(80, right.h - 60);

      const maxEnergy = Math.max(10.0, ...res.dirichletHistory);
      ctx.strokeStyle = PALETTE.line;
      ctx.lineWidth = 1;
      ctx.strokeRect(rx, ry, rw, rh);

      // Draw curve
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

      // Active depth marker
      const activeL = clamp(sim.depthL, 0, 16);
      const activeE = res.dirichletHistory[activeL] ?? 0;
      const markerX = rx + (activeL / 16) * rw;
      const markerY = ry + rh - (activeE / maxEnergy) * rh;

      ctx.fillStyle = PALETTE.red;
      ctx.beginPath();
      ctx.arc(markerX, markerY, 5, 0, Math.PI * 2);
      ctx.fill();

      ctx.fillStyle = PALETTE.ink;
      ctx.font = isCompact ? "bold 10px sans-serif" : "bold 11px sans-serif";
      ctx.textAlign = "left";
      ctx.fillText(`Dirichlet E(X^${activeL}) = ${activeE.toFixed(2)}`, rx, ry - 10);

      ctx.fillStyle = PALETTE.sub;
      ctx.font = "9px sans-serif";
      ctx.fillText("Layer Depth l (0 -> 16)", rx + rw * 0.3, ry + rh + 18);
      ctx.restore();
    } else {
      const left = drawPanelFrame(ctx, panels.left.x, panels.left.y, panels.left.w, panels.left.h, "C6 Ring Graph", undefined, PALETTE.blue);
      const right = drawPanelFrame(ctx, panels.right.x, panels.right.y, panels.right.w, panels.right.h, "2 x C3 Disjoint Triangles", undefined, PALETTE.orange);
      const isCompact = left.w < 260 || left.h < 220;

      // Draw C6 on left panel and 2xC3 on right panel
      function drawRingGraph(
        panel: SafeRect,
        edges: [number, number][],
        colors: number[],
        fiedler: number,
        titleBadge: string,
        isTwoTriangles: boolean
      ) {
        ctx.save();
        const cx = panel.x + panel.w * 0.5;
        const graphAreaH = Math.max(40, panel.h - 48);
        const cy = panel.y + 8 + graphAreaH * 0.5;
        const r = Math.max(18, Math.min(panel.w * 0.32, graphAreaH * 0.38));
        const nodeR = isTwoTriangles ? Math.min(9, r * 0.32) : Math.min(10, r * 0.28);
        const n = colors.length;

        const coords: [number, number][] = [];
        if (isTwoTriangles) {
          const c1x = cx - r * 0.68;
          const c2x = cx + r * 0.68;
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

        // Draw edges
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

        // Draw nodes with color badges
        const paletteColors = [PALETTE.blue, PALETTE.purple, PALETTE.green, PALETTE.orange, PALETTE.red, PALETTE.amber];
        for (let i = 0; i < n; i++) {
          const [px, py] = coords[i];
          const colId = colors[i] % paletteColors.length;

          ctx.fillStyle = paletteColors[colId];
          ctx.beginPath();
          ctx.arc(px, py, nodeR, 0, Math.PI * 2);
          ctx.fill();
          ctx.strokeStyle = "#ffffff";
          ctx.lineWidth = 2;
          ctx.stroke();

          ctx.fillStyle = "#ffffff";
          ctx.font = isCompact ? "bold 8px sans-serif" : "bold 10px sans-serif";
          ctx.textAlign = "center";
          ctx.fillText(`c${colors[i]}`, px, py + 3);
        }

        // Badges at bottom of panel
        ctx.fillStyle = PALETTE.ink;
        ctx.font = isCompact ? "bold 9px sans-serif" : "bold 11px sans-serif";
        ctx.textAlign = "center";
        ctx.fillText(titleBadge, cx, panel.y + panel.h - 22);

        ctx.fillStyle = PALETTE.sub;
        ctx.font = isCompact ? "9px sans-serif" : "10px sans-serif";
        ctx.fillText(`Fiedler lambda_2 = ${fiedler.toFixed(2)}`, cx, panel.y + panel.h - 8);

        ctx.restore();
      }

      drawRingGraph(left, res.edgesC6, res.wlColorsC6, res.fiedlerC6, "C6: 6-Cycle (1-WL Collision)", false);
      drawRingGraph(right, res.edges2C3, res.wlColors2C3, res.fiedler2C3, "2 x C3: Disjoint Triangles", true);
    }

    const handles = labG2GnnOversmoothingWl.getHandles
      ? labG2GnnOversmoothingWl.getHandles(safe, state)
      : [];
    for (const h of handles) {
      drawDragHandle(ctx, h, { hovered: isHandleFocused(state, h.id) || state.hoveredHandle === h.id });
    }
  },

  Inspector: LabG2Inspector
};
