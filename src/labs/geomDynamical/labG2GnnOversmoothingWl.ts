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
      body: "Imagine two copper blocks held at different temperatures and joined by one thin metal wire. At first each block keeps its own distinct temperature, yet heat steadily flows across the wire until both blocks cool into one lukewarm average. A **Graph Neural Network (GNN)** learns on meshes, molecules, and social networks using **message passing**, where every node repeatedly updates its own feature vector by blending it with messages from its connected neighbors.\n\nWhy do we need message passing? Because irregular graphs lack a fixed pixel grid, so a layer must aggregate information along edges no matter how nodes are ordered. On the left panel right now, you see an 8-node **barbell graph** drawn in `2D` feature space: a blue community (`v0` to `v3`) and an orange community (`v4` to `v7`) linked by a single bridge edge (`v3` to `v4`), with faint rings marking their starting locations. On the right, the purple curve plots **Dirichlet energy** (total squared difference across edges) across layers $l = 0$ to $16$, with a red dot at layer depth $L = 2$; next we see why repeating this averaging acts like heat diffusion.",
      callout: "Repeated neighborhood averaging spreads signals across graph edges just like heat diffusing between two connected blocks.",
      presetPatch: { view: "smooth", aggregation: "gcn", depthL: 2, residualAlpha: 0.0, attnSharpness: 1.5 }
    },
    {
      id: "intro-2",
      kicker: "Spectral Filtering",
      title: "Graph Laplacian Smoothing",
      body: "Slide 1 showed two distinct communities starting to pull together after just two message-passing rounds. To see why, look at how a **Graph Convolutional Network (GCN)** combines neighbor vectors. Every node counts its **degree** $d_u$ (how many edges touch it, including a self-loop back to itself) and weights each edge $(u, v)$ by $1 / \\sqrt{d_u d_v}$ so high-degree hubs do not shout louder than quiet nodes. Plain `Mean` divides evenly by neighbor count, while `Sum` adds neighbor vectors scaled by max degree `4`.\n\nMathematically, this degree-normalized averaging applies a low-pass **Graph Laplacian** filter. A low-pass filter damps sharp jumps from one node to its neighbor while preserving slow, smooth trends across the whole graph. That helps denoise messy local features in shallow 2-layer networks, yet watch what happens here at depth $L = 6$: both clusters have already drifted far inward from their ghost rings. This same graph-precision geometry connects back to [Lab M.2](#lab=gaussian-precision-exponential-family), and next we see what breaks if we keep stacking layers.",
      callout: "GCN and Mean aggregation act as low-pass graph filters that smooth away sharp differences across connected edges.",
      presetPatch: { view: "smooth", aggregation: "gcn", depthL: 6, residualAlpha: 0.0, attnSharpness: 1.5 }
    },
    {
      id: "intro-3",
      kicker: "Dirichlet Energy Decay",
      title: "The Spectral Oversmoothing Collapse",
      body: "Slide 2 showed that every message-passing layer smooths out differences between adjacent nodes. To track how much contrast remains across the graph, we measure **Dirichlet energy**, written $E(X^{(l)}) = \\frac{1}{2} \\sum_{(u,v)} \\|x_u^{(l)} - x_v^{(l)}\\|^2$, which simply sums the squared distance between every pair of connected nodes at layer $l$. When two communities sit far apart, Dirichlet energy is large; when every node collapses onto the same point, Dirichlet energy falls to zero.\n\nWhy does deep stacking destroy useful features? Every graph supports natural vibration patterns called Laplacian **eigenvectors**, each paired with a decay rate called its **eigenvalue**. Repeating plain averaging $L$ times multiplies every non-constant pattern by a factor smaller than `1` on each layer, shrinking community contrast exponentially. On screen at depth $L = 16$, Dirichlet energy plunges from `10.37` down to `0.58` and the blue and orange clusters crowd into one blended blob: an architectural failure called **spectral oversmoothing**. Next, we introduce two structural defenses that stop this collapse.",
      callout: "Without safeguards, deep message passing drains Dirichlet energy exponentially until distinct communities merge into one point.",
      presetPatch: { view: "smooth", aggregation: "gcn", depthL: 16, residualAlpha: 0.0, attnSharpness: 1.5 }
    },
    {
      id: "intro-4",
      kicker: "Mitigation Strategies",
      title: "Residual Skips and Attention",
      body: "Slide 3 revealed an engineering paradox: deep GNNs need many hops to reach across large meshes or molecules, yet plain stacking erases local node identity via oversmoothing. Modern GNNs resolve this tension with two complementary mechanisms. First, a **residual skip connection** controlled by weight $\\alpha \\in [0, 1]$ mixes $(1 - \\alpha)$ of the incoming neighbor average with $\\alpha$ of the node's own previous vector, anchoring every node to its local signal.\n\nSecond, **Graph Attention Networks (GAT)** replace fixed degree weights with data-dependent edge weights based on feature similarity, tuned by `GAT Sharpness`. Look at the canvas now with GAT and skip anchor active at depth $L = 12$: nodes inside each community happily share messages with matching neighbors, while dissimilar endpoints across the single bridge (`v3` to `v4`) receive near-zero attention weight. Both communities stay crisp near their ghost rings, and next we uncover a separate structural ceiling that persists even when oversmoothing is completely solved.",
      callout: "Residual skips anchor local identity while GAT uses feature similarity to gate off cross-community leakage.",
      presetPatch: { view: "smooth", aggregation: "gat", depthL: 12, residualAlpha: 0.6, attnSharpness: 3.0 }
    },
    {
      id: "intro-5",
      kicker: "Expressivity Limit",
      title: "The 1-Weisfeiler-Lehman Isomorphism Test",
      body: "Slides 1 through 4 cured oversmoothing, a continuous failure of deep averaging. Surprisingly, even a shallow, skip-anchored GNN hits a completely separate discrete ceiling: there exist pairs of graphs with different global shapes that standard message passing can never tell apart. Checking whether two graphs have the exact same wiring up to relabeling is called **graph isomorphism**, and standard message passing is bounded by a classic algorithm called the **1-Weisfeiler-Lehman (1-WL) color refinement** test.\n\nHow does 1-WL work? Every node starts with the same color label `c1`. Each round updates a node's color by hashing its own color together with the **multiset** (an unordered bag that counts duplicates) of its neighbor colors. Look at the canvas now: on the left is one connected 6-node ring ($C_6$), and on the right are two disconnected triangles ($2 \\times C_3$). Because every node in both graphs has degree `2`, every node sees the exact same bag `{c1, c1}` forever, leaving all labels stuck at `c1` even though their global connectivity differs, a limit also seen in [Lab 1.12](#lab=diffusion-graph-nets-bifurcation-w2). Next, you will take the controls across both regimes.",
      callout: "Even without oversmoothing, local neighbor-bag aggregation cannot separate non-isomorphic regular graphs like C6 and 2 x C3.",
      presetPatch: { view: "wl", aggregation: "gcn", depthL: 4, residualAlpha: 0.0, attnSharpness: 1.5 }
    }
  ],

  steps: [
    {
      id: "step-1",
      title: "Preventing Oversmoothing with Residual Skips",
      body: "Let us rescue a collapsed deep GNN directly on the 8-node barbell graph. Right now the network runs a 16-layer `GCN` with zero residual skip, so repeated averaging has pulled the blue cluster (`v0` to `v3`) and orange cluster (`v4` to `v7`) tightly together near the center. Faint ghost rings mark where each cluster began when **Dirichlet energy** stood at `10.37`, before plunging down to `0.58` on the right curve.\n\nUse the **Residual Skip** control to anchor each node strongly to its own prior feature vector, giving the self-anchor at least as much weight as the incoming neighbor average. Watch both communities spring back toward their original territories as the purple Dirichlet energy curve lifts decisively away from zero.",
      tryPrompt: "Strengthen each node's self-retention anchor until it carries at least as much weight as the neighbor average, restoring cluster separation across 16 layers.",
      presetPatch: { view: "smooth", aggregation: "gcn", depthL: 16, residualAlpha: 0.0, attnSharpness: 1.5 },
      visibleControls: ["residualAlpha", "depthL"],
      visibleLayers: ["smooth"],
      focusHandles: ["sim-handle"],
      whyExplanation: "You just stabilized deep message passing using a residual skip connection. Blending a fraction $\\alpha$ of each node's prior state with $(1 - \\alpha)$ of the normalized neighbor average shifts every contraction eigenvalue closer to `1`. That persistent self-anchor prevents repeated Laplacian averaging from erasing inter-cluster contrast even after 16 hops.",
      takeaway: "Residual skip connections preserve node identity by anchoring every layer against exponential Laplacian smoothing.",
      goal: {
        prompt: "Rescue the 16-layer GCN from collapse by weighting each node's own prior state at least as heavily as the incoming neighbor average.",
        hint: "Raise the Residual Skip slider until the skip fraction reaches at least half of each layer's update, watching the purple energy curve lift.",
        check: (sim: LabG2Sim) => sim.view === "smooth" && sim.residualAlpha >= 0.5,
        progressText: (sim: LabG2Sim) => {
          const r = computeGnnOversmoothingAndWl({
            aggregation: sim.aggregation,
            depthL: sim.depthL,
            residualAlpha: sim.residualAlpha,
            attnSharpness: sim.attnSharpness
          });
          return `Skip α = ${sim.residualAlpha.toFixed(2)}, Dirichlet E = ${(r.dirichletHistory[sim.depthL] ?? 0).toFixed(2)}`;
        }
      },
      formalization: {
        label: "Residual GNN Layer",
        formula: "X^{(l+1)} = (1 - \\alpha) \\tilde{D}^{-1/2} \\tilde{A} \\tilde{D}^{-1/2} X^{(l)} + \\alpha X^{(l)}",
        citations: ["kipf2017gcn", "lippe2025uvadlc"]
      },
      microCheck: {
        question: "A 16-layer physics GNN predicts heat and stress on two linked machine parts, yet without skip connections every node outputs the exact same average vector. Which physical process does that unregularized averaging mimic?",
        options: [
          "Heat diffusion on a connected body relaxing toward a single uniform equilibrium temperature.",
          "Energy-conserving Hamiltonian orbit motion in phase space.",
          "Chaotic exponential divergence that pushes neighboring nodes infinitely far apart.",
          "Exact shortest-path routing that preserves sharp boundaries forever."
        ],
        correctIndex: 0,
        hint: "Think of the two warm copper blocks joined by a thin wire from Slide 1.",
        explanation: "Repeated normalized neighborhood averaging applies a discrete Graph Laplacian diffusion operator, damping all high-frequency differences across edges until every node converges to one equilibrium state."
      }
    },
    {
      id: "step-2",
      title: "GAT Attention and Selective Aggregation",
      body: "In Step 1, you resisted oversmoothing by adding a fixed self-anchor at every node. Now remove the skip anchor completely (`α = 0.00`) and inspect a 12-layer `Mean` network, where uniform neighbor averaging pulls both communities inward until **Dirichlet energy** drops to `0.81`. Because fixed averaging treats the cross-cluster bridge edge (`v3` to `v4`) just like an internal clique edge, signals keep leaking across the bridge.\n\nSwitch the **Aggregation** rule to feature-similarity graph attention and increase its selectivity until cross-bridge leakage is shut down and both clusters hold near their starting ghost rings. Compare the flattened high-energy purple curve against the decaying curve of uniform averaging.",
      tryPrompt: "Switch to feature-similarity graph attention and sharpen its selectivity until cross-bridge leakage stalls and both clusters remain cleanly separated.",
      presetPatch: { view: "smooth", aggregation: "mean", depthL: 12, residualAlpha: 0.0, attnSharpness: 1.5 },
      bridgePages: [
        {
          id: "bridge-2",
          kicker: "Attention Weights",
          title: "Dynamic Neighborhood Filtering",
          body: "Step 1 slowed diffusion globally using a fixed skip weight, yet fixed topology rules like `GCN` and `Mean` remain blind to node content. They assign edge weights from node degree alone, so the single bridge edge linking blue `v3` and orange `v4` steadily leaks features between dissimilar communities at every layer.\n\n**Graph Attention Networks (GAT)** fix that blind spot by scoring every edge from how similar its two endpoint feature vectors are, then normalizing those scores with softmax. Raising `GAT Sharpness` acts like lowering softmax temperature: each node concentrates nearly all its weight on matching intra-community neighbors and starves the mismatched bridge edge of weight.",
          callout: "Higher attention sharpness concentrates weights on similar neighbors and shuts down diffusion across dissimilar bridges."
        }
      ],
      visibleControls: ["aggregation", "attnSharpness"],
      visibleLayers: ["smooth"],
      focusHandles: ["sim-handle"],
      whyExplanation: "You just demonstrated anisotropic, state-dependent filtering on a graph. In GAT, edge weights decay exponentially with squared feature distance between connected nodes, scaled by sharpness. Once sharpness is strong enough, the attention coefficient on the cross-community bridge collapses near zero, isolating both cliques cleanly even without residual skip connections.",
      takeaway: "Feature-similarity attention gates out dissimilar bridge edges, preventing uniform cross-community smoothing.",
      goal: {
        prompt: "Enable selective graph attention and sharpen similarity weighting enough to choke off cross-bridge oversmoothing.",
        hint: "Switch Aggregation from Mean to GAT, then raise GAT Sharpness until the purple Dirichlet energy curve stays flat near the top of the chart.",
        check: (sim: LabG2Sim) => sim.view === "smooth" && sim.aggregation === "gat" && sim.attnSharpness >= 2.2,
        progressText: (sim: LabG2Sim) => {
          const r = computeGnnOversmoothingAndWl({
            aggregation: sim.aggregation,
            depthL: sim.depthL,
            residualAlpha: sim.residualAlpha,
            attnSharpness: sim.attnSharpness
          });
          return `Agg: ${sim.aggregation.toUpperCase()}, Sharpness = ${sim.attnSharpness.toFixed(1)}, Dirichlet E = ${(r.dirichletHistory[sim.depthL] ?? 0).toFixed(2)}`;
        }
      },
      formalization: {
        label: "Graph Attention Coefficient",
        formula: "\\alpha_{ij} = \\frac{\\exp(\\text{LeakyReLU}(a^T [Wh_i \\parallel Wh_j]))}{\\sum_{k \\in \\mathcal{N}_i} \\exp(\\text{LeakyReLU}(a^T [Wh_i \\parallel Wh_k]))}",
        citations: ["kipf2017gcn", "lippe2025uvadlc"]
      },
      microCheck: {
        question: "Two distinct material regions on a finite-element mesh share a narrow interface of edges. Why can a sharp GAT layer preserve the boundary far better than a plain GCN layer?",
        options: [
          "GAT assigns data-dependent softmax weights that downweight edges connecting dissimilar features across the interface.",
          "GAT automatically deletes all mesh edges before training starts.",
          "GAT enforces exact symmetry between every pair of nodes regardless of distance.",
          "GAT doubles the graph diameter at every layer so messages never travel."
        ],
        correctIndex: 0,
        hint: "Contrast fixed degree-based weights in GCN with similarity-scored weights in GAT.",
        explanation: "GCN weights depend only on node degrees and average blindly across material boundaries, whereas GAT uses feature similarity to reduce attention weight on edges joining mismatched regions."
      }
    },
    {
      id: "step-3",
      title: "Observing Community Collapse Across Depth L",
      body: "Steps 1 and 2 showed how skip anchors and attention preserve community contrast. Now reset to an unregularized `GCN` starting shallow at depth $L = 2$, where the blue and orange cliques remain well separated and **Dirichlet energy** still sits near `5.07` (down from `10.37` at $L = 0$). Many beginners assume that deeper graph networks always learn richer representations just like deep image transformers.\n\nDeepen the unregularized stack using the **Layer Depth** control or the bottom track handle until you enter the deep oversmoothing regime, draining more than four-fifths of the initial energy (below `1.5`). Follow the red dot sliding smoothly down the purple decay curve while both communities crowd inward toward one shared centroid.",
      tryPrompt: "Deepen the unregularized GCN into the oversmoothing regime where Dirichlet energy drops below 1.5 and the two communities crowd together.",
      presetPatch: { view: "smooth", aggregation: "gcn", depthL: 2, residualAlpha: 0.0, attnSharpness: 1.5 },
      bridgePages: [
        {
          id: "bridge-3",
          kicker: "Dirichlet Decay",
          title: "Exponential Energy Vanishing",
          body: "Why does stacking unregularized `GCN` layers erase cluster differences so predictably? Every pass multiplies node features by the normalized adjacency operator, whose largest non-constant **eigenvalue** sits strictly below `1` on any connected non-bipartite graph.\n\nRepeating that matrix multiplication $L$ times shrinks every non-constant community pattern geometrically by $\\lambda^L$. Because **Dirichlet energy** sums squared neighbor differences across every edge, its purple curve drops exponentially toward zero as depth climbs, leaving deep plain GNNs unable to tell nodes apart unless regularized.",
          callout: "Watch the red depth marker slide exponentially down the purple Dirichlet energy curve as layers accumulate."
        }
      ],
      visibleControls: ["depthL", "aggregation"],
      visibleLayers: ["smooth"],
      focusHandles: ["sim-handle"],
      whyExplanation: "You just traced geometric spectral contraction across network depth. Because every non-trivial eigenmode of the normalized adjacency matrix has magnitude strictly less than one, multiplying by it repeatedly damps cross-community modes exponentially. Past roughly ten layers, Dirichlet energy collapses beneath `1.5`, proving why deep GNNs require skip connections, attention, or norm regularization.",
      takeaway: "Without structural safeguards, stacking GCN layers shrinks Dirichlet energy geometrically and erases community separation.",
      goal: {
        prompt: "Deepen the unregularized GCN until oversmoothing drains Dirichlet energy below 1.5 and merges the two clusters inward.",
        hint: "Drag the bottom depth handle rightward or increase Layer Depth well into the second half of the 16-layer curve.",
        check: (sim: LabG2Sim) => sim.view === "smooth" && sim.depthL >= 10,
        progressText: (sim: LabG2Sim) => {
          const r = computeGnnOversmoothingAndWl({
            aggregation: sim.aggregation,
            depthL: sim.depthL,
            residualAlpha: sim.residualAlpha,
            attnSharpness: sim.attnSharpness
          });
          return `Depth L = ${sim.depthL}, Dirichlet E = ${(r.dirichletHistory[sim.depthL] ?? 0).toFixed(2)}`;
        }
      },
      formalization: {
        label: "Dirichlet Energy Decay",
        formula: "E(X^{(l)}) = \\frac{1}{2} \\sum_{(u,v)} \\|x_u^{(l)} - x_v^{(l)}\\|^2 \\to 0 \\text{ as } l \\to \\infty",
        citations: ["kipf2017gcn", "xu2019gin"]
      },
      microCheck: {
        question: "On a connected barbell graph with zero skip connections, you keep increasing the depth L of a plain GCN without changing its normalization. How does the Dirichlet energy $E(X^{(L)})$ evolve?",
        options: [
          "It grows exponentially as neighbors sum larger and larger features.",
          "It decays monotonically toward zero as all node embeddings contract onto a smooth equilibrium.",
          "It oscillates forever between its initial energy and zero with fixed amplitude.",
          "It stays frozen at its initial value because normalization preserves all edge differences."
        ],
        correctIndex: 1,
        hint: "Check what happens to the squared edge differences when every node moves closer to the average of its neighbors.",
        explanation: "Each normalized GCN pass is a contraction on non-constant modes of the Graph Laplacian, driving pairwise edge differences and Dirichlet energy monotonically toward zero."
      }
    },
    {
      id: "step-4",
      title: "The 1-WL Isomorphism Collision Test",
      body: "Steps 1 through 3 explored continuous feature collapse across deep layers. Now confront the discrete expressivity limit from Slide 5: can a message-passing GNN always distinguish two graphs with different global connectivity, even with zero oversmoothing? Switch **View Mode** to the structural isomorphism comparison to place a connected 6-ring ($C_6$) beside two disconnected triangles ($2 \\times C_3$).\n\nLook below each graph at its **Fiedler connectivity** $\\lambda_2$, the second-smallest eigenvalue of the Graph Laplacian: `1.00 > 0` proves $C_6$ is one connected ring, whereas `0.00` proves $2 \\times C_3$ splits into two separate islands. Yet every node in both panels stays colored `c1` forever under 1-WL color refinement, revealing why local neighbor-bag aggregation is blind to global cycles.",
      tryPrompt: "Switch to the 1-WL isomorphism view to compare the color signatures and Fiedler connectivity of the 6-cycle versus two disjoint triangles.",
      presetPatch: { view: "smooth", aggregation: "sum", depthL: 6, residualAlpha: 0.2, attnSharpness: 1.5 },
      bridgePages: [
        {
          id: "bridge-4",
          kicker: "Concept Bridge",
          title: "From Spectral Oversmoothing to the 1-WL Limit",
          body: "Steps 1 through 3 studied oversmoothing, a continuous optimization problem where deep averaging blends features together. Even with strong skip anchors or shallow depth, standard message-passing GNNs face a separate discrete ceiling set by the **1-Weisfeiler-Lehman (1-WL) color refinement** test.\n\nEach 1-WL step updates a node's color by hashing its own label with the **multiset** (unordered bag with duplicates) of its neighbor labels, which is equivalent to unrolling the node's local **rooted subtree**. Because every vertex in both $C_6$ and $2 \\times C_3$ has degree `2`, unrolling two neighbors at every step produces identical infinite trees and identical `c1` color histograms forever.",
          callout: "Local neighborhood subtrees look identical in C6 and 2 x C3, blinding 1-WL message passing to global cycle length."
        }
      ],
      visibleControls: ["view"],
      visibleLayers: ["wl"],
      focusHandles: [],
      whyExplanation: "You just exposed the fundamental expressivity bound proved by Xu et al. (2019). Because a standard message-passing layer aggregates only the multiset of immediate neighbor vectors, it cannot tell whether a closed walk returns after three hops (a triangle) or six hops (a hexagon). Spectral features like the Fiedler eigenvalue $\\lambda_2$ or explicit cycle counts break that deadlock immediately.",
      takeaway: "Standard message-passing GNNs are bounded by 1-WL and cannot separate regular graphs with identical local subtrees.",
      goal: {
        prompt: "Open the 1-WL Test view to inspect why 1-WL assigns identical colors to a connected 6-cycle and two disconnected triangles.",
        hint: "Use the View Mode segmented control to switch from Oversmoothing to 1-WL Test.",
        check: (sim: LabG2Sim) => sim.view === "wl",
        progressText: (sim: LabG2Sim) => `View: ${sim.view === "wl" ? "1-WL Test" : "Oversmoothing"}`
      },
      formalization: {
        label: "Weisfeiler-Lehman Refinement",
        formula: "\\text{Color}_v^{(t+1)} = \\text{Hash}\\left( \\text{Color}_v^{(t)}, \\{\\!\\{ \\text{Color}_u^{(t)} \\mid u \\in \\mathcal{N}_v \\}\\!\\} \\right)",
        citations: ["xu2019gin", "lippe2025uvadlc"]
      },
      microCheck: {
        question: "A molecular GNN must tell a 6-atom benzene-like ring apart from two disconnected 3-atom triangular rings, starting with identical atom features. Why does standard 1-WL message passing fail?",
        options: [
          "Every atom in both molecules has degree 2, so every node unrolls the exact same local neighborhood tree at every depth.",
          "The 1-WL test only runs on directed graphs without cycles.",
          "The two molecules contain different numbers of atoms and edges.",
          "Both graphs have the exact same Fiedler eigenvalue lambda_2 = 0."
        ],
        correctIndex: 0,
        hint: "Count the neighbors of any single node in C6 and in 2 x C3, then count the neighbors of those neighbors.",
        explanation: "Both $C_6$ and $2 \\times C_3$ are 2-regular 6-node graphs, so every node receives identical neighbor multisets at every round, freezing all 1-WL colors at `c1` even though their Fiedler values (`1.00` vs `0.00`) differ."
      }
    }
  ],

  masteryQuiz: [
    {
      id: "quiz-1",
      title: "Root Cause of Spectral Oversmoothing",
      kicker: "Spectral Theory",
      question: "A team trains a 16-layer GCN on a large 3D structural mesh and discovers every node converges to almost the exact same feature vector. What mathematical mechanism drives this collapse?",
      options: [
        "Gradient clipping forces all layer weights to equal zero after epoch one.",
        "Repeated normalized neighborhood averaging acts as a low-pass Graph Laplacian filter that damps non-constant eigenmodes exponentially.",
        "GCN layers use too many attention heads per edge.",
        "Node degrees grow infinitely large whenever layer depth increases."
      ],
      correctIndex: 1,
      hint: "Recall how repeated diffusion across the barbell bridge affected high-frequency differences across edges.",
      explanation: "Each normalized GCN step contracts non-constant Laplacian eigenvectors toward zero; compounding that contraction over many layers drives all node embeddings toward one uniform subspace."
    },
    {
      id: "quiz-2",
      title: "Interpreting Dirichlet Energy",
      kicker: "Metrics",
      question: "On the barbell graph, you track Dirichlet energy $E(X^{(l)}) = \\frac{1}{2} \\sum_{(u,v)} \\|x_u^{(l)} - x_v^{(l)}\\|^2$ across an unregularized GCN stack. What does a plunge toward zero signify?",
      options: [
        "The model has achieved zero classification loss on both communities.",
        "The graph has split into disconnected components with zero bridge edges.",
        "Connected nodes have nearly identical embeddings, erasing the feature contrast needed to distinguish communities.",
        "The Fiedler eigenvalue of the graph has increased to infinity."
      ],
      correctIndex: 2,
      hint: "Inspect the squared difference term inside the Dirichlet energy sum.",
      explanation: "Because Dirichlet energy sums squared feature differences across all edges, it approaches zero only when adjacent node vectors converge together, signaling severe oversmoothing."
    },
    {
      id: "quiz-3",
      title: "Residual Skips vs Graph Attention",
      kicker: "Mitigation",
      question: "How do residual skip connections and GAT attention mitigate oversmoothing through two distinct mechanisms?",
      options: [
        "Residual skips anchor each node to a fraction of its own prior vector, whereas GAT dynamically downweights edges connecting dissimilar neighbors.",
        "Residual skips delete inter-cluster edges permanently, whereas GAT uses fixed inverse-degree weights.",
        "Both mechanisms convert the graph into a dense fully connected grid.",
        "Residual skips eliminate the 1-WL limit completely, whereas GAT only works on 1-layer graphs."
      ],
      correctIndex: 0,
      hint: "Compare what changed in Step 1 (self-retention anchor) versus Step 2 (data-dependent bridge gating).",
      explanation: "Skip connections inject an identity path that preserves each node's prior features across layers, while GAT computes similarity-based softmax coefficients that suppress leakage across dissimilar bridges."
    },
    {
      id: "quiz-4",
      title: "Graph Isomorphism and 1-WL",
      kicker: "Expressivity",
      question: "Which structural feature immediately distinguishes a connected 6-cycle ($C_6$) from two disjoint triangles ($2 \\times C_3$) even though 1-WL color refinement assigns identical labels to both?",
      options: [
        "The number of vertices in each graph.",
        "The degree of every vertex in each graph.",
        "The 1-WL neighbor multiset hash after 100 rounds.",
        "Global invariants such as triangle counts or the Laplacian Fiedler eigenvalue $\\lambda_2$ (`1.00` vs `0.00`)."
      ],
      correctIndex: 3,
      hint: "Compare the two local properties that match (node count, degree) against the global spectral readout beneath each panel.",
      explanation: "Both graphs have 6 vertices and uniform degree 2, fooling 1-WL forever. However, $C_6$ is connected ($\\lambda_2 = 1.00$, zero triangles) while $2 \\times C_3$ has two components ($\\lambda_2 = 0.00$, two triangles)."
    },
    {
      id: "quiz-5",
      title: "Why Sum Beats Mean for Multiset Expressivity",
      kicker: "GIN Theory",
      question: "According to Graph Isomorphism Network (GIN) theory, why is injective Sum aggregation strictly more expressive than Mean aggregation for distinguishing local graph neighborhoods?",
      options: [
        "Mean aggregation always crashes on graphs with self-loops.",
        "Mean loses exact neighborhood size (e.g., two identical neighbors average to the same vector as four identical neighbors), whereas Sum preserves multiset cardinality.",
        "Sum aggregation eliminates oversmoothing completely at infinite depth.",
        "Mean aggregation requires computing full matrix inverses at every node."
      ],
      correctIndex: 1,
      hint: "Compare the mean versus the sum of the multiset {a, a} against {a, a, a, a}.",
      explanation: "Mean pooling captures only the proportion of neighbor features and collapses multisets of different sizes with identical ratios; injective Sum aggregation preserves exact counts and reaches full 1-WL discriminative power."
    }
  ],

  diveDeeper: [
    {
      id: "dd-intro-1",
      slideId: "intro-1",
      title: "Permutation Equivariance in Message Passing Neural Networks",
      category: "theory",
      markdown: "A graph has no canonical node ordering, so re-indexing nodes by any permutation matrix $P$ must permute the layer's output identically: $f(P A P^\\top, P X) = P f(A, X)$. Message Passing Neural Networks (MPNNs) satisfy permutation equivariance automatically by aggregating neighbor messages with a **permutation-invariant** set function (sum, mean, or attention-weighted sum) before applying a shared node update MLP. This architecture underpins physical mesh simulators such as MeshGraphNets.",
      formula: "h_v^{(l+1)} = \\phi\\!\\left(h_v^{(l)},\\; \\bigoplus_{u \\in \\mathcal{N}(v)} \\psi\\!\\left(h_v^{(l)}, h_u^{(l)}, e_{uv}\\right)\\right)",
      citations: ["kipf2017gcn", "pfaff2021"]
    },
    {
      id: "dd-intro-2",
      slideId: "intro-2",
      title: "First-Order Spectral Approximation in GCNs",
      category: "architecture",
      markdown: "Kipf and Welling (2017) derived the GCN propagation rule by truncating a Chebyshev polynomial spectral filter on the normalized Graph Laplacian $L_{\\text{sym}} = I - D^{-1/2} A D^{-1/2}$ to first order, then applying the **renormalization trick** $\\tilde{A} = A + I$ and $\\tilde{D}_{ii} = \\sum_j \\tilde{A}_{ij}$ to keep eigenvalues inside $[0, 2]$ and prevent numerical blowup. Symmetric degree normalization $1/\\sqrt{\\tilde{d}_u \\tilde{d}_v}$ balances messages between hubs and leaves while keeping the propagation matrix symmetric.",
      formula: "H^{(l+1)} = \\sigma\\!\\left(\\tilde{D}^{-1/2} \\tilde{A} \\tilde{D}^{-1/2} H^{(l)} W^{(l)}\\right)",
      citations: ["kipf2017gcn"]
    },
    {
      id: "dd-intro-3",
      slideId: "intro-3",
      title: "Dirichlet Energy as Quadratic Form of the Graph Laplacian",
      category: "theory",
      markdown: "Writing node embeddings as rows of $X \\in \\mathbb{R}^{n \\times d}$, the **Dirichlet energy** equals $\\operatorname{Tr}(X^\\top L X) = \\frac{1}{2} \\sum_{(u,v) \\in \\mathcal{E}} \\|x_u - x_v\\|_2^2$, where $L = D - A$ is the unnormalized Graph Laplacian. Expanding $X$ in the orthonormal eigenbasis $L u_k = \\lambda_k u_k$ yields $E(X) = \\sum_{k=1}^n \\lambda_k \\|u_k^\\top X\\|_2^2$. Because repeated averaging scales every non-zero mode $k \\ge 2$ by a factor $|\\mu_k| < 1$, all energy in non-constant modes decays geometrically as $\\mu_k^{2l}$.",
      formula: "E(X) = \\operatorname{Tr}(X^\\top L X) = \\sum_{k=2}^n \\lambda_k \\|u_k^\\top X\\|_2^2",
      citations: ["kipf2017gcn", "lippe2025uvadlc"]
    },
    {
      id: "dd-intro-4",
      slideId: "intro-4",
      title: "Anisotropic Diffusion via GAT and Initial Residuals",
      category: "architecture",
      markdown: "Oversmoothing stems from isotropic (topology-only) diffusion across heterophilous or inter-community edges. **Residual skips** (including GCNII's initial residual $(1-\\alpha)\\tilde{P}H^{(l)} + \\alpha H^{(0)}$) inject a constant source term so the stationary state preserves node-specific input features. **Graph Attention Networks (GAT)** make the transition matrix state-dependent, acting as nonlinear anisotropic diffusion (analogous to Perona-Malik edge-preserving image smoothing) that preserves sharp boundaries between clusters.",
      formula: "X^{(l+1)} = (1 - \\alpha) P(X^{(l)}) X^{(l)} + \\alpha X^{(l)}, \\qquad P_{ij}(X) = \\operatorname{softmax}_j\\!\\left(-\\beta \\|x_i - x_j\\|_2^2\\right)",
      citations: ["kipf2017gcn", "lippe2025uvadlc"]
    },
    {
      id: "dd-intro-5",
      slideId: "intro-5",
      title: "The 1-WL Hierarchy, GIN, and Higher-Order k-WL",
      category: "theory",
      markdown: "Xu et al. (2019) proved that any message-passing GNN is at most as discriminative as the **1-Weisfeiler-Lehman (1-WL)** color refinement test, and achieves that exact bound only when both neighborhood aggregation and readout are injective over multisets (realized by **GIN** using sum pooling plus an MLP). Surpassing 1-WL to distinguish $C_6$ from $2 \\times C_3$ requires higher-order $k$-WL tensor updates, subgraph GNNs, or positional encodings such as Laplacian eigenvectors and cycle counts.",
      formula: "h_v^{(k)} = \\operatorname{MLP}^{(k)}\\!\\left((1 + \\epsilon^{(k)}) h_v^{(k-1)} + \\sum_{u \\in \\mathcal{N}(v)} h_u^{(k-1)}\\right)",
      citations: ["xu2019gin", "lino2025dgn"]
    },
    {
      id: "dd-step-1",
      slideId: "step-1",
      title: "Spectral Shift Induced by Residual Anchoring",
      category: "theory",
      markdown: "Replacing propagation matrix $P$ with the lazy residual operator $P_\\alpha = (1 - \\alpha) P + \\alpha I$ maps every eigenvalue $\\mu_k \\in (-1, 1]$ to $(1 - \\alpha)\\mu_k + \\alpha$. For $\\alpha \\ge 0.5$, every eigenvalue becomes strictly positive and clustered near `1`, eliminating oscillatory sign flips on bipartite edges and dramatically slowing the decay rate of the barbell's Fiedler mode across 16 layers. In practice, pairing residuals with LayerNorm or PairNorm further stabilizes deep GNN training.",
      formula: "\\mu_k(P_\\alpha) = (1 - \\alpha)\\mu_k(P) + \\alpha \\in [2\\alpha - 1,\\; 1]",
      citations: ["kipf2017gcn", "lippe2025uvadlc"]
    },
    {
      id: "dd-bridge-2",
      slideId: "bridge-2",
      title: "Why Degree-Only Weights Leak Across Bottleneck Bridges",
      category: "systems",
      markdown: "On the 8-node barbell graph, nodes `v3` and `v4` each have degree `4` (three clique neighbors plus the bridge, plus self-loop gives `5`). Under plain GCN or Mean, roughly `20%` of `v3`'s incoming message at every layer comes straight from the opposite orange clique across the single bridge edge. Over `12` layers, that persistent `20%` cross-bridge flux equilibrates both cliques completely unless edge weights adapt to feature dissimilarity.",
      formula: "w_{\\text{bridge}}^{\\text{GCN}} = \\frac{1}{\\sqrt{5 \\cdot 5}} = 0.20 \\gg w_{\\text{bridge}}^{\\text{GAT}} \\propto \\exp\\!\\left(-\\beta \\|x_3 - x_4\\|_2^2\\right)",
      citations: ["kipf2017gcn"]
    },
    {
      id: "dd-step-2",
      slideId: "step-2",
      title: "Temperature Scaling and Attention Collapse Tradeoffs",
      category: "systems",
      markdown: "In `step-2`, raising `GAT Sharpness` acts as an inverse softmax temperature $\\beta$ on negative squared feature distance. Sharp attention blocks heterophilous bridge leakage cleanly, yet setting $\\beta$ excessively high in real multi-hop tasks introduces an honest engineering tradeoff: if every edge outside a node's immediate cluster receives zero weight, legitimate long-range signals can no longer travel across the graph, causing **over-squashing** or isolated subgraphs. Multi-head attention balances this by mixing sharp local heads with softer long-range heads.",
      formula: "\\alpha_{ij} = \\frac{\\exp\\!\\left(-\\beta \\|x_i - x_j\\|_2^2\\right)}{\\sum_{k \\in \\mathcal{N}(i) \\cup \\{i\\}} \\exp\\!\\left(-\\beta \\|x_i - x_k\\|_2^2\\right)}",
      citations: ["lippe2025uvadlc", "pfaff2021"]
    },
    {
      id: "dd-bridge-3",
      slideId: "bridge-3",
      title: "Oversmoothing vs Over-Squashing in Deep GNNs",
      category: "theory",
      markdown: "Deep GNNs actually battle two distinct geometric bottlenecks. **Oversmoothing** (shown here) happens when repeated low-pass averaging collapses node features toward a low-dimensional subspace. **Over-squashing** happens when exponentially many distant nodes must funnel information through a narrow structural bottleneck (like our single bridge edge `v3-v4`), causing Jacobians $\\|\\partial h_v^{(L)} / \\partial x_u^{(0)}\\|$ to vanish with distance. Graph rewiring and transformer-style global attention mitigate both.",
      formula: "\\left\\| \\frac{\\partial h_v^{(L)}}{\\partial x_u^{(0)}} \\right\\| \\le C\\, \\left(A_{\\text{norm}}^L\\right)_{vu}",
      citations: ["xu2019gin", "lippe2025uvadlc"]
    },
    {
      id: "dd-step-3",
      slideId: "step-3",
      title: "Asymptotic Stationary Subspace of Normalized GCN",
      category: "theory",
      markdown: "For a connected, non-bipartite graph, the Perron-Frobenius theorem guarantees that the symmetric normalized adjacency $\\hat{A} = \\tilde{D}^{-1/2} \\tilde{A} \\tilde{D}^{-1/2}$ has a unique top eigenvalue $\\mu_1 = 1$ with eigenvector $v_1 \\propto \\tilde{D}^{1/2} \\mathbf{1}$, while all remaining eigenvalues satisfy $|\\mu_k| < 1$. Therefore, as $L \\to \\infty$, $\\hat{A}^L X$ converges to a rank-1 projection onto $\\tilde{D}^{1/2} \\mathbf{1}$ whose scaled node features become completely indistinguishable up to node degree.",
      formula: "\\lim_{L \\to \\infty} \\hat{A}^L X = \\frac{\\tilde{D}^{1/2}\\mathbf{1} \\mathbf{1}^\\top \\tilde{D}^{1/2}}{\\sum_i \\tilde{d}_i} X",
      citations: ["kipf2017gcn", "lippe2025uvadlc"]
    },
    {
      id: "dd-bridge-4",
      slideId: "bridge-4",
      title: "Unfolding Graphs into Rooted Computation Trees",
      category: "theory",
      markdown: "A $t$-layer message-passing GNN computes each node's embedding strictly from its depth-$t$ **unfolded computation tree**, built by branching outward to all immediate neighbors (allowing revisits along edges). Because a tree cannot record whether two distinct branches actually meet back at the same vertex in the underlying graph, any two $d$-regular graphs produce identical infinite $d$-ary unfolding trees at every node, explaining why 1-WL and every standard MPNN collide on $C_6$ versus $2 \\times C_3$.",
      formula: "T_v^{(0)} = \\{x_v\\}, \\qquad T_v^{(t)} = \\left(x_v,\\; \\{\\!\\{ T_u^{(t-1)} \\mid u \\in \\mathcal{N}(v) \\}\\!\\}\\right)",
      citations: ["xu2019gin"]
    },
    {
      id: "dd-step-4",
      slideId: "step-4",
      title: "Algebraic Connectivity (Fiedler Eigenvalue) and Breaking 1-WL",
      category: "systems",
      markdown: "For any undirected graph, the multiplicity of eigenvalue $\\lambda = 0$ of the Graph Laplacian $L = D - A$ equals the exact number of connected components. Thus the second-smallest eigenvalue $\\lambda_2(L)$, called the **Fiedler value** or **algebraic connectivity**, is strictly positive if and only if the graph is connected. For $C_6$, $\\lambda_2 = 2 - 2\\cos(2\\pi/6) = 1.00$, whereas for $2 \\times C_3$ (two components), $\\lambda_2 = 0.00$. Appending Laplacian positional encodings or local triangle counts to node features lets GNNs separate both graphs cleanly.",
      formula: "\\lambda_2(L_{C_6}) = 2 - 2\\cos\\!\\left(\\frac{2\\pi}{6}\\right) = 1 > 0, \\qquad \\lambda_2(L_{2\\times C_3}) = 0",
      citations: ["xu2019gin", "lippe2025uvadlc"]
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
