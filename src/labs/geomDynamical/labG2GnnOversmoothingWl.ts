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
      id: "intro-0-overview",
      kicker: "Big Picture",
      title: "Overview: GNNs, 1-WL & Oversmoothing",
      body: "Molecules, finite-element meshes, and robot kinematic trees do not live on neat pixel grids. In this lab, you will see how **Graph Neural Networks (GNNs)** propagate information across irregular graphs, why deep message-passing stacks collapse node features through oversmoothing, how skip connections and attention fight back, and why even healthy GNNs hit the 1-Weisfeiler-Lehman isomorphism wall. We care because these exact limits govern modern molecular, fluid, and multi-body simulators.",
      callout: "Laplacian smoothing and Dirichlet energy decay on graphs, residual mitigation, GAT attention, and the 1-WL limit.",
      camera: { scale: 1.03 }
    },
    {
      id: "intro-1",
      kicker: "Neighborhood Aggregation",
      title: "Message Passing on Graphs",
      body: "Picture heat flowing through a thin metal wire joining two copper blocks: steady averaging pulls both temperatures toward one lukewarm middle. A GNN updates each node $v$'s feature vector $h_v^{(l)}$ at layer $l$ by collecting messages from neighbors $\\mathcal{N}(v)$: $h_v^{(l+1)} = \\phi(h_v^{(l)}, \\bigoplus_{u \\in \\mathcal{N}(v)} \\psi(h_v^{(l)}, h_u^{(l)}))$, where $\\bigoplus$ is an order-free aggregator (sum, mean, or attention) so re-numbering nodes never scrambles outputs.\n\nLook at both panels right now. On the left, an 8-node **barbell graph** sits in `2D` feature space: a blue clique (`v0` to `v3`) and an orange clique (`v4` to `v7`) linked by one bridge (`v3` to `v4`), with faint ghost rings showing $l = 0$. On the right, the purple curve plots **Dirichlet energy** (total squared difference across edges) for layers $l = 0..16$, with a red dot at $L = 2$. Next, we inspect the spectral filter behind this averaging.",
      callout: "Permutation-invariant message passing propagates features along arbitrary graph edges, acting like discrete diffusion across bridges.",
      presetPatch: { view: "smooth", aggregation: "gcn", depthL: 2, residualAlpha: 0.0, attnSharpness: 1.5 }
    },
    {
      id: "intro-2",
      kicker: "Spectral Filtering",
      title: "Graph Laplacian Smoothing",
      body: "Slide 1 showed two distinct cliques pulling inward after just two message-passing hops. A **Graph Convolutional Network (GCN)** adds self-loops ($\\tilde{A} = A + I$, where $A$ is the adjacency matrix and $\\tilde{D}$ holds diagonal degrees $\\tilde{d}_u = d_u + 1$) and updates features via $X^{(l+1)} = \\tilde{D}^{-1/2} \\tilde{A} \\tilde{D}^{-1/2} X^{(l)}$.\n\nWhy divide each edge $(u, v)$ by $\\sqrt{\\tilde{d}_u \\tilde{d}_v}$? That symmetric weight stops high-degree hubs from drowning out quiet leaves. By comparison, plain `Mean` divides evenly by $\\tilde{d}_u$, and `Sum` adds neighbor vectors scaled by max degree `4`.\n\nBecause $\\tilde{D}^{-1/2} \\tilde{A} \\tilde{D}^{-1/2} = I - \\tilde{L}_{\\text{sym}}$, every GCN layer applies a low-pass **Graph Laplacian** filter that damps sharp jumps across edges while keeping slow global trends. That denoises inputs in shallow 2-layer models, yet look at depth $L = 6$ on screen: Dirichlet energy has already dropped from `10.37` to `2.73` as both clusters drift inward from their ghost rings. This graph-precision geometry connects to [Lab M.2](#lab=gaussian-precision-exponential-family). Next, we measure what collapses at greater depth.",
      callout: "GCN propagation $X^{(l+1)} = \\tilde{D}^{-1/2}\\tilde{A}\\tilde{D}^{-1/2} X^{(l)}$ acts as a low-pass Graph Laplacian filter across edges.",
      presetPatch: { view: "smooth", aggregation: "gcn", depthL: 6, residualAlpha: 0.0, attnSharpness: 1.5 }
    },
    {
      id: "intro-3",
      kicker: "Dirichlet Energy Decay",
      title: "The Spectral Oversmoothing Collapse",
      body: "Slide 2 showed each GCN layer applying a low-pass Laplacian filter across edges. To score how much feature contrast survives at layer $l$, we sum squared distances across all edges $(u, v)$: $E(X^{(l)}) = \\frac{1}{2} \\sum_{(u,v)} \\|x_u^{(l)} - x_v^{(l)}\\|_2^2 = \\operatorname{Tr}((X^{(l)})^\\top L X^{(l)})$. This contrast gauge is **Dirichlet energy** (where $L = D - A$). Quick gut check: large energy means separated communities; zero energy means every connected node collapsed onto the exact same point.\n\nWhy does stacking many layers erase node identity? Every non-constant graph mode $k \\ge 2$ has an **eigenvalue** $|\\mu_k| < 1$. Each layer multiplies that mode by $\\mu_k$, shrinking its Dirichlet energy geometrically as $\\mu_k^{2l}$.\n\nLook at depth $L = 16$ right now. Dirichlet energy plunges from `10.37` down to `0.58`, blending the blue and orange clusters into one blob. That collapse is an architectural low-pass artifact called **spectral oversmoothing**, not a flaw in the data. Next, we test two structural defenses.",
      callout: "Unregularized deep GCNs contract non-constant modes as $\\mu_k^{2l}$, draining Dirichlet energy exponentially toward zero.",
      presetPatch: { view: "smooth", aggregation: "gcn", depthL: 16, residualAlpha: 0.0, attnSharpness: 1.5 }
    },
    {
      id: "intro-4",
      kicker: "Mitigation Strategies",
      title: "Residual Skips and Attention",
      body: "Slide 3 exposed a deep-GNN dilemma: large meshes need many hops to communicate, yet unregularized stacking blurs every node into one blob. Two clean mechanisms arrest that decay.\n\nFirst, a **residual skip connection** with self-retention weight $\\alpha \\in [0, 1]$ mixes each node's own state back in: $X^{(l+1)} = (1 - \\alpha) P X^{(l)} + \\alpha X^{(l)}$. Gut-check the eigenvalues: every $\\mu_k$ shifts to $(1 - \\alpha)\\mu_k + \\alpha$, staying closer to `1` so features survive across depth.\n\nSecond, **Graph Attention Networks (GAT)** replace fixed degree weights with similarity-based softmax weights $\\alpha_{ij} \\propto \\exp(-\\beta \\|x_i - x_j\\|_2^2)$, where $\\beta$ is sharpness. On screen at depth $L = 12$ with GAT and skip anchoring active, matching neighbors talk freely while the mismatched bridge (`v3` to `v4`) gets near-zero weight, keeping both clusters crisp near their ghost rings. Next, we meet a discrete ceiling that survives even with zero oversmoothing.",
      callout: "Residual skips shift eigenvalues toward `1`, while GAT gates off cross-community bridges via similarity-weighted softmax.",
      presetPatch: { view: "smooth", aggregation: "gat", depthL: 12, residualAlpha: 0.6, attnSharpness: 3.0 }
    },
    {
      id: "intro-5",
      kicker: "Expressivity Limit",
      title: "The 1-Weisfeiler-Lehman Isomorphism Test",
      body: "Slides 1 through 4 cured oversmoothing, a continuous failure across depth. Yet even a shallow, skip-anchored GNN hits a separate discrete wall: standard message passing cannot tell apart certain **non-isomorphic** graphs (graphs with genuinely different global wiring). Its ceiling is set by the **1-Weisfeiler-Lehman (1-WL)** color refinement test.\n\nEach 1-WL round updates every node's color from its own color plus the **multiset** (unordered bag with counts) of neighbor colors: $\\text{Color}_v^{(t+1)} = \\operatorname{Hash}(\\text{Color}_v^{(t)},\\, \\{\\!\\{\\text{Color}_u^{(t)} \\mid u \\in \\mathcal{N}(v)\\}\\!\\})$.\n\nLook at both graphs on screen right now: one connected 6-cycle ($C_6$, left, Fiedler connectivity $\\lambda_2 = 1.00$) beside two disjoint triangles ($2 \\times C_3$, right, $\\lambda_2 = 0.00$). Because every vertex in both graphs has degree `2`, every node sees `{c1, c1}` forever and stays stuck at `c1` (a limit also met in [Lab 1.12](#lab=diffusion-graph-nets-bifurcation-w2)). Next, you take the controls.",
      callout: "Standard MPNNs are bounded by 1-WL color refinement and cannot separate 2-regular graphs like $C_6$ and $2 \\times C_3$.",
      presetPatch: { view: "wl", aggregation: "gcn", depthL: 4, residualAlpha: 0.0, attnSharpness: 1.5 }
    }
  ],

  steps: [
    {
      id: "step-1",
      title: "Preventing Oversmoothing with Residual Skips",
      body: "Slide 3 showed how repeated unregularized GCN averaging collapses node features across the 8-node barbell graph. Right now the network sits at depth $L = 16$ with `GCN` aggregation and zero residual skip ($\\alpha = 0.00$). The blue (`v0` to `v3`) and orange (`v4` to `v7`) cliques have pulled tightly inward as **Dirichlet energy** plunged from `10.37` down to `0.58`.\n\nA teammate inspects this collapsed 16-layer graph and claims that no 16-layer GCN can keep community separation on a barbell graph unless you slash depth all the way back to $L = 2$.\n\nFalsify their claim at full depth by finding a self-retention configuration that weights each node's own prior state at least as heavily as its incoming neighbor average and lifts Dirichlet energy decisively above `2.0`.",
      tryPrompt: "Falsify the shallow-only claim at depth $L = 16$ by weighting self-retention at least as strongly as neighbor averaging to restore cluster separation.",
      presetPatch: { view: "smooth", aggregation: "gcn", depthL: 16, residualAlpha: 0.0, attnSharpness: 1.5 },
      visibleControls: ["residualAlpha", "depthL"],
      visibleLayers: ["smooth"],
      focusHandles: ["sim-handle"],
      whyExplanation: "You just falsified the claim that 16-layer GCNs must collapse. Replacing $P$ with the residual operator $P_\\alpha = (1 - \\alpha)P + \\alpha I$ shifts every eigenvalue $\\mu_k$ to $(1 - \\alpha)\\mu_k + \\alpha$.\n\nOnce $\\alpha \\ge 0.50$, the slow Fiedler mode stays much closer to `1`, lifting 16-layer Dirichlet energy above `2.05` and keeping both cliques separate. The engineering tradeoff is that pushing $\\alpha$ too close to `1` starves multi-hop receptive fields of distant information.",
      takeaway: "Residual skip connections arrest exponential Laplacian decay by shifting propagation eigenvalues toward 1, at the cost of slower multi-hop mixing.",
      goal: {
        prompt: "Rescue the 16-layer GCN without discarding depth by weighting self-retention at least as strongly as neighbor averaging.",
        hint: "In $X^{(l+1)} = (1 - \\alpha) P X^{(l)} + \\alpha X^{(l)}$, what happens to the contraction factor $(1 - \\alpha)\\mu_k + \\alpha$ when $\\alpha$ reaches at least half of each update?",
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
        question: "Suppose the slowest decaying non-constant mode of a graph propagation matrix $P$ has eigenvalue $\\mu_2 = 0.80$. Adding a residual skip with $\\alpha = 0.50$ gives $P_\\alpha = 0.5 P + 0.5 I$. How does that mode's amplitude after $L = 16$ layers compare before versus after adding the skip?",
        options: [
          "It increases by more than `6.5x` (from $0.80^{16} \\approx 0.028$ up to $0.90^{16} \\approx 0.185$) because the eigenvalue shifts from `0.80` to `0.90`.",
          "It stays unchanged at `0.028` because adding $\\alpha I$ does not alter eigenvectors or eigenvalues.",
          "It drops in half to `0.014` because the neighbor matrix $P$ is multiplied by `0.50`.",
          "It freezes at `1.000` forever because residual skips completely cancel all graph diffusion."
        ],
        correctIndex: 0,
        hint: "Compute the shifted eigenvalue $\\mu_2(P_\\alpha) = (1 - \\alpha)\\mu_2 + \\alpha$ at $\\alpha = 0.50$, and raise both eigenvalues to the 16th power?",
        explanation: "Since $P$ and $I$ share every eigenvector, $\\mu_2(P_\\alpha) = 0.5(0.80) + 0.5(1.0) = 0.90$. Raising `0.90` versus `0.80` to the 16th power yields `0.185` versus `0.028`, over `6.5x` stronger feature retention after 16 layers."
      }
    },
    {
      id: "step-2",
      title: "GAT Attention and Selective Aggregation",
      body: "Step 1 rescued a deep GCN by injecting a fixed self-retention anchor $\\alpha$ at every node. Now residual skips are switched completely off ($\\alpha = 0.00$) on a 12-layer `Mean` network. Uniform neighborhood averaging leaks features across the `v3` to `v4` bridge until **Dirichlet energy** sinks from `10.37` down to `0.81`.\n\nA colleague concludes that without residual skip connections ($\\alpha = 0$), *every* 12-layer message-passing rule must inevitably blend the blue and orange communities across the bridge.\n\nFalsify their claim while keeping $\\alpha = 0.00$ by finding a feature-selective aggregation regime that suppresses cross-bridge leakage and preserves high Dirichlet energy.",
      tryPrompt: "Falsify the skip-only claim at $\\alpha = 0.00$ by finding a similarity-selective aggregation regime that shuts down cross-bridge smoothing.",
      presetPatch: { view: "smooth", aggregation: "mean", depthL: 12, residualAlpha: 0.0, attnSharpness: 1.5 },
      bridgePages: [
        {
          id: "bridge-2",
          kicker: "Attention Weights",
          title: "Dynamic Neighborhood Filtering",
          body: "Step 1 slowed diffusion globally with a fixed skip weight $\\alpha$, yet topology-only rules (`GCN` and `Mean`) stay blind to node features. They set edge weights strictly from degree, so the single bridge linking blue `v3` and orange `v4` sends roughly `20%` cross-cluster flux at every hop until both cliques equilibrate.\n\n**Graph Attention Networks (GAT)** replace fixed degree weights with state-dependent softmax coefficients $\\alpha_{ij} = \\operatorname{softmax}_j(-\\beta \\|x_i - x_j\\|_2^2)$, where $\\beta$ is sharpness. High sharpness focuses attention on matching intra-community neighbors and drives the weight on dissimilar bridge edges toward zero.",
          callout: "Feature-similarity softmax weights $\\alpha_{ij} \\propto \\exp(-\\beta \\|x_i - x_j\\|^2)$ selectively gate out dissimilar cross-community bridges."
        }
      ],
      visibleControls: ["aggregation", "attnSharpness"],
      visibleLayers: ["smooth"],
      focusHandles: ["sim-handle"],
      whyExplanation: "You just falsified the skip-only claim using anisotropic, content-dependent filtering. In GAT, edge weights decay as $\\exp(-\\beta \\|x_i - x_j\\|_2^2)$.\n\nBecause intra-clique distance squared is tiny (`~0.02`) while cross-bridge distance squared is huge (`~9.8`), strong sharpness drives the bridge attention weight near zero and holds 12-layer Dirichlet energy near `9.81` even at $\\alpha = 0$. The honest tradeoff is that overly sharp attention can cut off useful long-range signals on heterophilous graphs unless paired with softer heads.",
      takeaway: "Similarity-weighted attention suppresses cross-community smoothing without skip anchors, trading away cross-boundary mixing when overly sharp.",
      goal: {
        prompt: "With zero residual skip, reach a selective graph-attention regime that chokes off cross-bridge oversmoothing.",
        hint: "Which aggregation rule weights each edge by $\\exp(-\\beta \\|x_i - x_j\\|_2^2)$, and how does larger $\\beta$ separate intra-clique distance (`0.02`) from bridge distance (`9.8`)?",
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
        question: "At bridge node `v3`, each intra-clique neighbor sits at squared feature distance `0.02`, while opposite-clique node `v4` sits at squared distance `9.8`. Under $\\alpha_{ij} \\propto \\exp(-\\beta \\|x_i - x_j\\|_2^2)$, roughly how does the unnormalized bridge score change when sharpness $\\beta$ rises from `0.2` to `2.2`?",
        options: [
          "It drops from $e^{-1.96} \\approx 0.14$ down to $e^{-21.56} \\approx 4 \\times 10^{-10}$, shutting off cross-bridge leakage almost completely.",
          "It decreases linearly by a factor of `11x` because $\\beta$ multiplies the distance linearly.",
          "It stays fixed at `0.20` because softmax normalization cancels out $\\beta$.",
          "It increases toward `1.0` because larger squared distances receive larger positive logits."
        ],
        correctIndex: 0,
        hint: "Evaluate $\\exp(-\\beta \\cdot 9.8)$ at $\\beta = 0.2$ versus $\\beta = 2.2$ and compare both against the intra-clique score $\\exp(-\\beta \\cdot 0.02) \\approx 1$?",
        explanation: "Because the negative squared distance sits inside an exponential, raising $\\beta$ from `0.2` to `2.2` plunges the bridge factor from $e^{-1.96} \\approx 0.14$ to $e^{-21.56} \\approx 4 \\times 10^{-10}$, while intra-clique factors remain near $e^{-0.044} \\approx 0.96$."
      }
    },
    {
      id: "step-3",
      title: "Observing Community Collapse Across Depth L",
      body: "Steps 1 and 2 showed how residual skips and GAT protect contrast across deep stacks. Now we reset to an unregularized shallow `GCN` at depth $L = 2$ ($\\alpha = 0.00$). The blue and orange cliques stay cleanly separated, and **Dirichlet energy** sits at `5.07` (half of its initial `10.37`).\n\nA newcomer compares GNNs to deep Transformers and argues that stacking many unregularized `GCN` layers will keep extracting richer multi-hop features while holding Dirichlet energy safely above `2.0`.\n\nFalsify their claim by testing the deeper unregularized regime where more than `85%` of initial Dirichlet energy drains away (`E < 1.5`).",
      tryPrompt: "Falsify the deeper-is-always-better claim on an unregularized GCN by reaching the deep regime where Dirichlet energy falls below `1.5`.",
      presetPatch: { view: "smooth", aggregation: "gcn", depthL: 2, residualAlpha: 0.0, attnSharpness: 1.5 },
      bridgePages: [
        {
          id: "bridge-3",
          kicker: "Dirichlet Decay",
          title: "Exponential Energy Vanishing",
          body: "Why does stacking unregularized `GCN` layers erase cluster separation so predictably? On any connected non-bipartite graph, the symmetric normalized adjacency $\\hat{A} = \\tilde{D}^{-1/2}\\tilde{A}\\tilde{D}^{-1/2}$ has a single top eigenvalue $\\mu_1 = 1$, while every non-constant community mode satisfies $|\\mu_k| < 1$.\n\nApplying $\\hat{A}$ across $L$ layers scales each non-constant mode by $\\mu_k^L$ and shrinks its Dirichlet energy as $E(X^{(L)}) \\sim \\mu_2^{2L}$. Without skips, attention, or norm regularization, deep plain GNNs pull every node toward a single degree-scaled subspace.",
          callout: "Every unregularized GCN layer shrinks non-constant Dirichlet energy geometrically by $\\mu_k^2 < 1$, driving deep embeddings toward rank-1 collapse."
        }
      ],
      visibleControls: ["depthL", "aggregation"],
      visibleLayers: ["smooth"],
      focusHandles: ["sim-handle"],
      whyExplanation: "You just falsified the naive depth assumption and traced Perron-Frobenius spectral contraction. Because every non-trivial eigenvalue of $\\hat{A}$ satisfies $|\\mu_k| < 1$, stacking $L \\ge 10$ unregularized GCN layers drives Dirichlet energy below `1.5` (`1.47` at $L=10$, `0.58` at $L=16$) as all nodes collapse onto the unique stationary eigenvector $\\tilde{D}^{1/2}\\mathbf{1}$.\n\nThe honest tradeoff is clear: staying shallow ($L = 2$) avoids oversmoothing yet caps each node's receptive field to just 2 hops.",
      takeaway: "Unregularized GCN depth contracts Dirichlet energy geometrically toward zero, forcing a tradeoff between receptive-field radius and feature collapse.",
      goal: {
        prompt: "Falsify the deeper-is-better claim on the unregularized GCN by reaching the deep oversmoothing regime with Dirichlet energy below `1.5`.",
        hint: "If non-constant modes decay geometrically as $\\mu_2^{2L}$ with every layer, what happens to the purple Dirichlet energy curve once the layer stack enters double digits?",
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
        question: "A deep GNN trained on a molecular graph with a narrow single-bond bridge fails to pass information from one end to the other. How does **oversmoothing** differ mathematically from **over-squashing**?",
        options: [
          "Oversmoothing collapses node embeddings toward a low-rank constant subspace ($E(X^{(L)}) \\to 0$), whereas over-squashing compresses exponentially many distant nodes through a narrow bottleneck so long-range Jacobians $\\|\\partial h_v^{(L)}/\\partial x_u^{(0)}\\|$ vanish.",
          "Oversmoothing occurs only in 1-layer networks, whereas over-squashing occurs only in disconnected graphs.",
          "Oversmoothing is caused by `Sum` aggregation exploding to infinity, whereas over-squashing is caused by `Mean` averaging.",
          "They are two names for the exact same failure mode, and adding residual skips cures both completely."
        ],
        correctIndex: 0,
        hint: "Contrast losing feature contrast across adjacent edges (Dirichlet energy) against funneling an exponentially growing $k$-hop neighborhood through one narrow bridge?",
        explanation: "Oversmoothing is low-pass feature homogenization ($E(X^{(L)}) \\to 0$), whereas over-squashing is a structural bottleneck where exponentially many $L$-hop neighbors must squeeze through a narrow cut, driving distant sensitivity Jacobians toward zero."
      }
    },
    {
      id: "step-4",
      title: "The 1-WL Isomorphism Collision Test",
      body: "Steps 1 through 3 analyzed continuous feature collapse across deep layers, showing that skip connections and injective `Sum` aggregation keep features distinct. Right now the simulator sits in Oversmoothing view with `Sum` aggregation and skip weight $\\alpha = 0.20$.\n\nA researcher notices that injective `Sum` aggregation avoids both mean-pooling ambiguity and oversmoothing. They conjecture that an injective message-passing GNN can therefore tell apart *any* pair of graphs with different global connectivity (such as a connected 6-cycle $C_6$ versus two disconnected triangles $2 \\times C_3$).\n\nTest their conjecture by switching to the structural isomorphism comparison and contrasting 1-WL color refinement against the Laplacian Fiedler eigenvalue $\\lambda_2$.",
      tryPrompt: "Switch to the 1-WL Test view to falsify the claim that injective local message passing can separate a connected 6-cycle from two disjoint triangles.",
      presetPatch: { view: "smooth", aggregation: "sum", depthL: 6, residualAlpha: 0.2, attnSharpness: 1.5 },
      bridgePages: [
        {
          id: "bridge-4",
          kicker: "Concept Bridge",
          title: "From Spectral Oversmoothing to the 1-WL Limit",
          body: "Steps 1 through 3 studied oversmoothing, a continuous optimization failure across deep stacks. Even with zero oversmoothing and injective `Sum` aggregation (GIN), standard message-passing GNNs hit a separate discrete ceiling set by the **1-Weisfeiler-Lehman (1-WL)** color refinement test.\n\nEach round updates $\\text{Color}_v^{(t+1)} = \\operatorname{Hash}(\\text{Color}_v^{(t)}, \\{\\!\\{\\text{Color}_u^{(t)} \\mid u \\in \\mathcal{N}(v)\\}\\!\\})$, which encodes node $v$'s depth-$t$ **unfolded computation tree**. Because every node in both $C_6$ and $2 \\times C_3$ has degree `2`, both graphs unfold into identical infinite binary trees and lock every node at color `c1` forever.",
          callout: "Identical local unfolding trees blind 1-WL message passing to global cycles, even with zero oversmoothing."
        }
      ],
      visibleControls: ["view"],
      visibleLayers: ["wl"],
      focusHandles: [],
      whyExplanation: "You just falsified the universal-expressivity conjecture and verified the upper bound proved by Xu et al. (2019). Even with injective `Sum` aggregation, a local message-passing layer sees only the multiset of immediate neighbor labels.\n\nBecause every vertex in both $C_6$ and $2 \\times C_3$ has degree `2`, 1-WL assigns identical color `c1` to all 12 nodes forever, whereas global invariants like the Laplacian Fiedler value ($\\lambda_2 = 1.00$ vs `0.00`) or triangle counts (`0` vs `2`) separate them immediately. Since higher-order $k$-WL tensors cost $\\mathcal{O}(n^k)$ memory, modern GNNs instead append spectral positional encodings or cycle counts.",
      takeaway: "Every standard MPNN (including injective GIN) is bounded by 1-WL and requires spectral encodings, cycle counts, or higher-order tensors to separate regular graphs.",
      goal: {
        prompt: "Switch to the 1-WL Test view to expose the identical 1-WL color collision between $C_6$ and $2 \\times C_3$ alongside their distinct Fiedler values.",
        hint: "In the structural isomorphism view, why do two graphs with different global connectivity ($\\lambda_2 = 1.00$ vs `0.00`) still produce identical `c1` neighbor multisets?",
        check: (sim: LabG2Sim) => sim.view === "wl",
        progressText: (sim: LabG2Sim) => `View: ${sim.view === "wl" ? "1-WL Test" : "Oversmoothing"}`
      },
      formalization: {
        label: "Weisfeiler-Lehman Refinement",
        formula: "\\text{Color}_v^{(t+1)} = \\text{Hash}\\left( \\text{Color}_v^{(t)}, \\{\\!\\{ \\text{Color}_u^{(t)} \\mid u \\in \\mathcal{N}_v \\}\\!\\} \\right)",
        citations: ["xu2019gin", "lippe2025uvadlc"]
      },
      microCheck: {
        question: "A team replaces `Mean` pooling with injective `Sum` pooling (a Graph Isomorphism Network, GIN) hoping to distinguish a 6-atom benzene ring ($C_6$) from two disconnected 3-atom rings ($2 \\times C_3$) starting from identical atom labels. What happens?",
        options: [
          "GIN still fails to distinguish them, because GIN's expressivity is bounded above by 1-WL and every node in both 2-regular graphs has the exact same neighbor multiset `{c1, c1}`.",
          "GIN distinguishes them in 3 layers because `Sum` counts triangles automatically.",
          "GIN distinguishes them only if depth $L$ exceeds `16` layers.",
          "GIN fails because `Sum` aggregation is strictly weaker than `Mean` aggregation on 2-regular graphs."
        ],
        correctIndex: 0,
        hint: "What is the exact theoretical expressivity ceiling proved by Xu et al. (2019) for injective `Sum` message-passing GNNs (GIN)?",
        explanation: "GIN achieves the maximum discriminative power of 1-WL (strictly beating Mean and Max on multisets of different cardinalities), yet cannot surpass 1-WL. Because $C_6$ and $2 \\times C_3$ are both 6-node 2-regular graphs, GIN outputs identical embeddings for both unless augmented with cycle counts or spectral features."
      }
    }
  ],

  masteryQuiz: [
    {
      id: "quiz-1",
      title: "Asymptotic Limit of Unregularized GCNs",
      kicker: "Spectral Theory",
      question: "A student runs an unregularized GCN on a connected non-bipartite graph for $L = 100$ layers and claims every node converges to the exact same feature vector (all rows identical). What subtle detail of symmetric normalization $\\hat{A} = \\tilde{D}^{-1/2}\\tilde{A}\\tilde{D}^{-1/2}$ makes that claim slightly imprecise?",
      options: [
        "Every node converges to zero regardless of the initial features $X^{(0)}$.",
        "Nodes converge to a rank-1 subspace proportional to $\\tilde{D}^{1/2}\\mathbf{1}$, so each node's limiting vector scales with the square root of its degree $\\sqrt{d_i + 1}$ rather than being strictly identical across unequal degrees.",
        "GCN layers converge only on graphs where every node has degree `2`.",
        "Symmetric normalization preserves full rank across 100 layers so oversmoothing never occurs."
      ],
      correctIndex: 1,
      hint: "Check which vector $v_1$ satisfies $\\tilde{D}^{-1/2}\\tilde{A}\\tilde{D}^{-1/2} v_1 = v_1$ (the top eigenvector of $\\hat{A}$ with eigenvalue $\\mu_1 = 1$)?",
      explanation: "Because $\\hat{A}(\\tilde{D}^{1/2}\\mathbf{1}) = \\tilde{D}^{-1/2}\\tilde{A}\\mathbf{1} = \\tilde{D}^{-1/2}\\tilde{D}\\mathbf{1} = \\tilde{D}^{1/2}\\mathbf{1}$, the unique top eigenvector of $\\hat{A}$ scales with $\\sqrt{\\tilde{d}_i}$. All nodes still lose community identity (collapsing into a 1D subspace), differing only by degree scale."
    },
    {
      id: "quiz-2",
      title: "Diagnosing Oversmoothing via Dirichlet Energy",
      kicker: "Metrics",
      question: "You double the feature scale of every node embedding ($X \\mapsto 2X$) at layer $l$ while holding the graph fixed. How does Dirichlet energy $E(X) = \\frac{1}{2}\\sum_{(u,v)} \\|x_u - x_v\\|_2^2$ change, and why does that matter when comparing deep layers?",
      options: [
        "It stays unchanged because Dirichlet energy is scale-invariant.",
        "It doubles (`2x`), because feature differences enter linearly.",
        "It quadruples (`4x`), because edge differences are squared, so a deep GNN can artificially inflate raw $E(X)$ by scaling weights up even while all node directions collapse onto one line.",
        "It shrinks by `4x` because the Graph Laplacian divides by feature norms."
      ],
      correctIndex: 2,
      hint: "When you substitute $2x_u$ and $2x_v$ into $\\|x_u - x_v\\|_2^2$, what factor pulls outside the squared norm?",
      explanation: "Because $E(cX) = c^2 E(X)$, doubling embedding norms quadruples raw Dirichlet energy. Practitioners therefore normalize Dirichlet energy by $\\|X\\|_F^2$ (the Rayleigh quotient) or track separation ratios when diagnosing oversmoothing in networks with learnable weight matrices."
    },
    {
      id: "quiz-3",
      title: "Choosing Between Residual Skips and Sharp GAT",
      kicker: "Mitigation Tradeoffs",
      question: "On a heterophilous mesh where adjacent nodes across a thin boundary belong to two different materials that must still exchange long-range stress information, what is the key difference between a fixed residual skip ($\\alpha = 0.6$) and ultra-sharp GAT ($\\beta \\to \\infty$)?",
      options: [
        "A fixed residual skip slows diffusion uniformly across every edge (retaining cross-boundary coupling at reduced rate), whereas ultra-sharp GAT drives cross-boundary attention weights to zero and completely disconnects dissimilar regions.",
        "Fixed residual skips delete cross-boundary edges permanently, whereas ultra-sharp GAT averages uniformly across all edges.",
        "Ultra-sharp GAT automatically solves the 1-WL graph isomorphism problem on regular graphs.",
        "Fixed residual skips require computing full Laplacian eigenvectors at every forward pass."
      ],
      correctIndex: 0,
      hint: "Compare how $(1 - \\alpha)P + \\alpha I$ versus $\\operatorname{softmax}(-\\beta \\|x_i - x_j\\|^2)$ weights an edge between two dissimilar nodes when $\\beta$ becomes very large?",
      explanation: "Residual skips retain $(1 - \\alpha) > 0$ weight on every edge (slowing decay without cutting links), whereas extreme GAT sharpness collapses $\\alpha_{ij} \\to 0$ on dissimilar edges, preserving sharp boundaries at the risk of cutting off long-range cross-region signals."
    },
    {
      id: "quiz-4",
      title: "Spectral Connectivity Beyond 1-WL",
      kicker: "Expressivity",
      question: "An engineer computes the unnormalized Graph Laplacian $L = D - A$ of an unknown 6-node 2-regular graph and finds that eigenvalue $\\lambda = 0$ has multiplicity `2` (so $\\lambda_1 = 0$ and $\\lambda_2 = 0$). Which graph is it, and why could 1-WL not tell?",
      options: [
        "It is the connected 6-cycle $C_6$, because every connected cycle has two zero eigenvalues.",
        "It cannot be determined from $L$ because $C_6$ and $2 \\times C_3$ have identical Laplacian spectra.",
        "It is a complete graph $K_6$, because zero eigenvalues measure node degree.",
        "It is the two disjoint triangles $2 \\times C_3$ (multiplicity of $\\lambda = 0$ equals the number of connected components), whereas 1-WL sees only identical degree-2 local unfolding trees."
      ],
      correctIndex: 3,
      hint: "What topological property of an undirected graph equals the multiplicity of eigenvalue $\\lambda = 0$ of $L = D - A$?",
      explanation: "The nullspace dimension of $L = D - A$ equals the exact count of connected components. Thus $\\lambda_2 = 0$ uniquely identifies the two disconnected components of $2 \\times C_3$ (versus $\\lambda_2 = 2 - 2\\cos(2\\pi/6) = 1.00$ for connected $C_6$), breaking the 1-WL deadlock."
    },
    {
      id: "quiz-5",
      title: "Multiset Cardinality: Sum vs Mean vs Max",
      kicker: "GIN Theory",
      question: "A node $u$ has two identical neighbors with feature `a` (`{a, a}`), while node $v$ has four identical neighbors with feature `a` (`{a, a, a, a}`). Which aggregation rule(s) distinguish $u$'s neighborhood from $v$'s?",
      options: [
        "Both `Mean` and `Max` distinguish them, while `Sum` maps both to the same vector.",
        "Only `Sum` distinguishes them (`2a` vs `4a`), whereas both `Mean` and `Max` collapse both multisets identically to `a`.",
        "All three (`Sum`, `Mean`, `Max`) output distinct vectors as long as an MLP follows.",
        "None of them distinguish `u` from `v`, because 1-WL ignores node degrees."
      ],
      correctIndex: 1,
      hint: "Evaluate $\\operatorname{Sum}$, $\\operatorname{Mean}$, and $\\operatorname{Max}$ directly on the two multisets `{a, a}` and `{a, a, a, a}`?",
      explanation: "`Mean` returns $(2a)/2 = a$ and $(4a)/4 = a$, and `Max` returns $a$ for both, erasing neighborhood cardinality. Only injective `Sum` maps them to `2a` vs `4a`, which is why GIN requires sum aggregation to match 1-WL expressivity."
    }
  ],

  diveDeeper: [
    {
      id: "dd-intro-1",
      slideIds: ["intro-0-overview", "intro-1"],
      title: "Permutation Equivariance in Message Passing Neural Networks",
      category: "theory",
      markdown: "Because an irregular graph has no canonical node ordering, re-indexing nodes by any permutation matrix $P$ must permute node outputs identically: $f(P A P^\\top, P X) = P f(A, X)$. Message Passing Neural Networks (MPNNs) enforce permutation equivariance by construction using a **permutation-invariant** multiset aggregator $\\bigoplus$ (sum, mean, or softmax-weighted attention) followed by a shared node-update MLP $\\phi$. By DeepSets universality, continuous functions on finite multisets decompose as $\\phi(\\sum_u \\psi(h_u))$ when $\\psi$ maps into a sufficiently high-dimensional latent space; this blueprint drives mesh physics simulators such as MeshGraphNets.",
      formula: "h_v^{(l+1)} = \\phi\\!\\left(h_v^{(l)},\\; \\bigoplus_{u \\in \\mathcal{N}(v)} \\psi\\!\\left(h_v^{(l)}, h_u^{(l)}, e_{uv}\\right)\\right)",
      citations: ["kipf2017gcn", "pfaff2021"]
    },
    {
      id: "dd-intro-2",
      slideId: "intro-2",
      title: "First-Order Spectral Approximation and Renormalization in GCNs",
      category: "architecture",
      markdown: "Kipf and Welling (2017) derived the GCN update by truncating a Chebyshev polynomial spectral filter $g_\\theta(L_{\\text{sym}}) \\approx \\theta_0 I + \\theta_1 (L_{\\text{sym}} - I)$ to first order and tying $\\theta = \\theta_0 = -\\theta_1$, yielding $I + D^{-1/2} A D^{-1/2}$ whose eigenvalues span $[0, 2]$ (causing exploding activations in deep stacks). Applying the **renormalization trick** $\\tilde{A} = A + I$, $\\tilde{D}_{ii} = \\sum_j \\tilde{A}_{ij}$ replaces it with $\\tilde{D}^{-1/2}\\tilde{A}\\tilde{D}^{-1/2}$, shrinking the spectrum strictly inside $(-1, 1]$ while keeping the operator symmetric and sparse ($\\mathcal{O}(|\\mathcal{E}|)$ SpMM cost).",
      formula: "H^{(l+1)} = \\sigma\\!\\left(\\tilde{D}^{-1/2} \\tilde{A} \\tilde{D}^{-1/2} H^{(l)} W^{(l)}\\right)",
      citations: ["kipf2017gcn"]
    },
    {
      id: "dd-intro-3",
      slideId: "intro-3",
      title: "Dirichlet Energy as Quadratic Form of the Graph Laplacian",
      category: "theory",
      markdown: "Stacking node embeddings as rows of $X \\in \\mathbb{R}^{n \\times d}$, **Dirichlet energy** equals $\\operatorname{Tr}(X^\\top L X) = \\frac{1}{2} \\sum_{(u,v) \\in \\mathcal{E}} \\|x_u - x_v\\|_2^2$, where $L = D - A$ is symmetric positive semidefinite. Expanding $X$ in the orthonormal eigenbasis $L u_k = \\lambda_k u_k$ ($0 = \\lambda_1 \\le \\lambda_2 \\le \\dots \\le \\lambda_n$) gives $E(X) = \\sum_{k=2}^n \\lambda_k \\|u_k^\\top X\\|_2^2$. Repeated low-pass propagation contracts each mode $k \\ge 2$ by $|\\mu_k| < 1$, shrinking energy as $\\mu_k^{2l}$. Note the scale subtlety: because $E(cX) = c^2 E(X)$, learned weight matrices with spectral norm $s > 1$ can mask collapse in unnormalized $E(X)$ unless checked via the scale-invariant Rayleigh quotient $E(X)/\\|X\\|_F^2$.",
      formula: "E(X) = \\operatorname{Tr}(X^\\top L X) = \\sum_{k=2}^n \\lambda_k \\|u_k^\\top X\\|_2^2",
      citations: ["kipf2017gcn", "lippe2025uvadlc"]
    },
    {
      id: "dd-intro-4",
      slideId: "intro-4",
      title: "Anisotropic Diffusion via GAT and Initial Residuals",
      category: "architecture",
      markdown: "Oversmoothing stems from isotropic (topology-only) diffusion across heterophilous or inter-community edges. **Initial residual skips** (as in GCNII: $(1-\\alpha)\\tilde{P}H^{(l)} + \\alpha H^{(0)}$) inject a constant forcing term from the input features so the fixed point $H^{(\\infty)} = \\alpha(I - (1-\\alpha)\\tilde{P})^{-1} H^{(0)}$ equals Personalized PageRank and never collapses to rank `1`. **Graph Attention Networks (GAT)** make edge conductances state-dependent, acting as nonlinear anisotropic diffusion (discrete Perona-Malik filtering) that preserves sharp boundaries across mismatched regions.",
      formula: "X^{(l+1)} = (1 - \\alpha) P(X^{(l)}) X^{(l)} + \\alpha X^{(l)}, \\qquad P_{ij}(X) = \\operatorname{softmax}_j\\!\\left(-\\beta \\|x_i - x_j\\|_2^2\\right)",
      citations: ["kipf2017gcn", "lippe2025uvadlc"]
    },
    {
      id: "dd-intro-5",
      slideId: "intro-5",
      title: "The 1-WL Hierarchy, GIN, and Higher-Order k-WL",
      category: "theory",
      markdown: "Xu et al. (2019) proved that any message-passing GNN is at most as discriminative as **1-WL** color refinement, and attains that ceiling if and only if both neighborhood aggregation and graph readout are injective over multisets (realized by **GIN** using sum pooling plus an MLP via universal multiset approximation). Surpassing 1-WL to separate $C_6$ from $2 \\times C_3$ requires $k$-WL ($k \\ge 3$) tensor updates, subgraph GNNs, or spectral/structural encodings. Because $k$-WL memory scales as $\\mathcal{O}(n^k)$, practical large-graph models favor Laplacian eigenvectors or local substructure counts.",
      formula: "h_v^{(k)} = \\operatorname{MLP}^{(k)}\\!\\left((1 + \\epsilon^{(k)}) h_v^{(k-1)} + \\sum_{u \\in \\mathcal{N}(v)} h_u^{(k-1)}\\right)",
      citations: ["xu2019gin", "lino2025dgn"]
    },
    {
      id: "dd-step-1",
      slideId: "step-1",
      title: "Spectral Shift Induced by Residual Anchoring",
      category: "theory",
      markdown: "Replacing propagation matrix $P$ with the lazy residual operator $P_\\alpha = (1 - \\alpha) P + \\alpha I$ preserves all eigenvectors while mapping every eigenvalue $\\mu_k \\in (-1, 1]$ linearly to $(1 - \\alpha)\\mu_k + \\alpha$. For $\\alpha \\ge 0.5$, every eigenvalue becomes strictly nonnegative ($\\mu_k(P_\\alpha) \\ge 2\\alpha - 1 \\ge 0$), eliminating bipartite parity oscillations and slowing the decay of the barbell's Fiedler mode exponentially across 16 layers. Note the honest engineering tradeoff: as $\\alpha \\to 1$, the effective step size $(1 - \\alpha)$ shrinks, requiring proportionally more layers to propagate information across large graph diameters.",
      formula: "\\mu_k(P_\\alpha) = (1 - \\alpha)\\mu_k(P) + \\alpha \\in [2\\alpha - 1,\\; 1]",
      citations: ["kipf2017gcn", "lippe2025uvadlc"]
    },
    {
      id: "dd-bridge-2",
      slideId: "bridge-2",
      title: "Why Degree-Only Weights Leak Across Bottleneck Bridges",
      category: "systems",
      markdown: "On the 8-node barbell graph, bridge endpoints `v3` and `v4` each have `4` incident edges plus a self-loop (`5` total). Under fixed degree-normalized GCN or Mean aggregation, roughly `20%` of `v3`'s incoming update at every layer originates from the opposite orange clique across the single bridge edge, regardless of how far apart their features sit. Over `12` layers, that fixed `20%` cross-bridge flux equilibrates both cliques unless edge weights adapt to feature dissimilarity; on heterophilous graphs where neighbors frequently carry opposite labels, isotropic GCN can even underperform a graph-free MLP.",
      formula: "w_{\\text{bridge}}^{\\text{GCN}} = \\frac{1}{\\sqrt{5 \\cdot 5}} = 0.20 \\gg w_{\\text{bridge}}^{\\text{GAT}} \\propto \\exp\\!\\left(-\\beta \\|x_3 - x_4\\|_2^2\\right)",
      citations: ["kipf2017gcn"]
    },
    {
      id: "dd-step-2",
      slideId: "step-2",
      title: "Temperature Scaling, Sharpness, and Attention Collapse Tradeoffs",
      category: "systems",
      markdown: "In similarity-gated graph attention, sharpness acts as an inverse softmax temperature $\\beta$ on negative squared feature distance. Sharp attention cleanly suppresses heterophilous bridge leakage (turning the barbell bridge weight down to $\\sim 10^{-10}$), yet introduces two real systems pitfalls at extreme $\\beta$: softmax gradients vanish wherever $\\alpha_{ij} \\in \\{0, 1\\}$, and zeroing out every cross-region edge disconnects the graph so genuine long-range cues can never cross interfaces. Production GATs counter this with multi-head attention (mixing sharp local heads with softer global heads) and attention dropout.",
      formula: "\\alpha_{ij} = \\frac{\\exp\\!\\left(-\\beta \\|x_i - x_j\\|_2^2\\right)}{\\sum_{k \\in \\mathcal{N}(i) \\cup \\{i\\}} \\exp\\!\\left(-\\beta \\|x_i - x_k\\|_2^2\\right)}",
      citations: ["lippe2025uvadlc", "pfaff2021"]
    },
    {
      id: "dd-bridge-3",
      slideId: "bridge-3",
      title: "Oversmoothing vs Over-Squashing in Deep GNNs",
      category: "theory",
      markdown: "Deep message-passing GNNs confront two distinct geometric bottlenecks. **Oversmoothing** occurs when repeated low-pass averaging collapses node embeddings into a low-dimensional stationary subspace ($E(X^{(L)}) \\to 0$). **Over-squashing** occurs when the number of $L$-hop neighbors grows exponentially while paths funnel through a low-Cheeger-constant bottleneck (like bridge `v3-v4`), forcing Jacobians $\\|\\partial h_v^{(L)} / \\partial x_u^{(0)}\\|$ to vanish with distance even when features remain distinct. Graph rewiring (adding virtual nodes or expander edges) and Graph Transformers address over-squashing where residual skips alone cannot.",
      formula: "\\left\\| \\frac{\\partial h_v^{(L)}}{\\partial x_u^{(0)}} \\right\\| \\le C\\, \\left(A_{\\text{norm}}^L\\right)_{vu}",
      citations: ["xu2019gin", "lippe2025uvadlc"]
    },
    {
      id: "dd-step-3",
      slideId: "step-3",
      title: "Asymptotic Stationary Subspace of Normalized GCN",
      category: "theory",
      markdown: "For any connected graph with self-loops, $\\hat{A} = \\tilde{D}^{-1/2} \\tilde{A} \\tilde{D}^{-1/2}$ is primitive and symmetric; by the **Perron-Frobenius theorem**, it possesses a unique simple eigenvalue $\\mu_1 = 1$ with strictly positive eigenvector $v_1 = \\tilde{D}^{1/2}\\mathbf{1} / \\sqrt{\\sum_i \\tilde{d}_i}$, while all other eigenvalues satisfy $|\\mu_k| < 1$. Therefore, as $L \\to \\infty$, $\\hat{A}^L X$ converges at rate $|\\mu_2|^L$ to a rank-1 projection onto $\\tilde{D}^{1/2}\\mathbf{1}$: every node loses community identity and differs from other nodes only by $\\sqrt{d_i + 1}$.",
      formula: "\\lim_{L \\to \\infty} \\hat{A}^L X = \\frac{\\tilde{D}^{1/2}\\mathbf{1} \\mathbf{1}^\\top \\tilde{D}^{1/2}}{\\sum_i \\tilde{d}_i} X",
      citations: ["kipf2017gcn", "lippe2025uvadlc"]
    },
    {
      id: "dd-bridge-4",
      slideId: "bridge-4",
      title: "Unfolding Graphs into Rooted Computation Trees",
      category: "theory",
      markdown: "A $t$-layer message-passing GNN computes each node $v$'s representation strictly as a function of its depth-$t$ **unfolded computation tree** $T_v^{(t)}$, formed by recursively branching to all immediate neighbors (with backtracking allowed). Because trees are acyclic, an unfolding tree cannot detect when two separate paths close back onto the same vertex after 3 versus 6 hops. Consequently, every pair of $d$-regular graphs with uniform node features generates identical infinite $d$-ary unfolding trees at every vertex, proving why 1-WL and all standard MPNNs collide on $C_6$ versus $2 \\times C_3$.",
      formula: "T_v^{(0)} = \\{x_v\\}, \\qquad T_v^{(t)} = \\left(x_v,\\; \\{\\!\\{ T_u^{(t-1)} \\mid u \\in \\mathcal{N}(v) \\}\\!\\}\\right)",
      citations: ["xu2019gin"]
    },
    {
      id: "dd-step-4",
      slideId: "step-4",
      title: "Algebraic Connectivity (Fiedler Eigenvalue) and Breaking 1-WL",
      category: "systems",
      markdown: "For any undirected graph, the quadratic form $x^\\top L x = \\sum_{(u,v)} (x_u - x_v)^2$ vanishes if and only if $x$ is constant on every connected component, so the multiplicity of eigenvalue $\\lambda = 0$ equals the exact number of connected components. Thus the second-smallest eigenvalue $\\lambda_2(L)$ (**Fiedler value** / algebraic connectivity) is strictly positive iff the graph is connected: $\\lambda_2(L_{C_6}) = 2 - 2\\cos(2\\pi/6) = 1.00$ versus $\\lambda_2(L_{2\\times C_3}) = 0.00$. Appending sign-invariant Laplacian positional encodings or random-walk return probabilities ($A^3_{ii}$, counting triangles) breaks 1-WL collisions in $\\mathcal{O}(|\\mathcal{E}|)$ time.",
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
