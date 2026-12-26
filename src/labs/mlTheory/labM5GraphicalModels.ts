import React from "react";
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
import {
  PALETTE,
  clamp,
  computeResponsiveTwoPanels,
  drawArrow,
  drawDragHandle,
  drawPanelFrame
} from "../../components/canvasPrimitives";
import {
  computeDSeparation,
  computeTreeBeliefPropagation
} from "../../sim/mlTheoryPartB";

export interface LabM5Sim {
  view: "dsep" | "bp";
  motif: "chain" | "fork" | "collider";
  observeMid: boolean;
  pRoot: number;
  strength: number;
  couplingJ: number;
  clampNode3: -1 | 0 | 1;
  showMaxProduct: boolean;
  activeLayer: "all" | "messages" | "beliefs" | "map";
}

const DEFAULT_PARAMS: LabParams = {
  view: "dsep",
  motif: "chain",
  observeMid: false,
  pRoot: 0.5,
  strength: 0.85,
  couplingJ: 0.5,
  clampNode3: -1,
  showMaxProduct: false,
  activeLayer: "all"
};

function toSimParams(params: LabParams) {
  const viewRaw = String(params.view ?? "dsep");
  const view: "dsep" | "bp" = viewRaw === "bp" ? "bp" : "dsep";
  const motifRaw = String(params.motif ?? "chain");
  const motif: "chain" | "fork" | "collider" =
    motifRaw === "fork" || motifRaw === "collider" ? motifRaw : "chain";
  const observeMid = params.observeMid === true || params.observeMid === "true";
  const pRoot = clamp(Number(params.pRoot ?? 0.5), 0.1, 0.9);
  const strength = clamp(Number(params.strength ?? 0.85), 0.55, 0.95);
  const couplingJ = clamp(Number(params.couplingJ ?? 0.5), -1.2, 1.5);
  const clampRaw = Number(params.clampNode3 ?? -1);
  const clampNode3: -1 | 0 | 1 = clampRaw === 0 ? 0 : clampRaw === 1 ? 1 : -1;
  const showMaxProduct = params.showMaxProduct === true || params.showMaxProduct === "true";
  const layerRaw = String(params.activeLayer ?? "all");
  const activeLayer: "all" | "messages" | "beliefs" | "map" =
    layerRaw === "messages" || layerRaw === "beliefs" || layerRaw === "map" ? layerRaw : "all";

  return {
    view,
    motif,
    observeMid,
    pRoot,
    strength,
    couplingJ,
    clampNode3,
    showMaxProduct,
    activeLayer
  };
}

function getPanelPad(box: { w: number; h: number }): number {
  if (box.h < 148) return box.h < 120 ? 6 : 8;
  if (box.w < 460) return 10;
  return 12;
}

interface M5HandleLayout {
  handle: DragHandle;
  trackX0: number;
  trackX1: number;
  trackY: number;
  trackSpan: number;
  isSideTrack: boolean;
}

function getM5HandleLayout(
  panelBox: { x: number; y: number; w: number; h: number },
  sim: LabM5Sim
): M5HandleLayout {
  const pad = getPanelPad(panelBox);
  const isCompact = panelBox.h < 165;
  const isSideTrack = isCompact && panelBox.w >= 260;
  const r = isCompact ? 7 : 10;
  const innerBottom = panelBox.y + panelBox.h - pad;
  const handleY = isSideTrack ? innerBottom - r - 6 : innerBottom - r - 2;
  const cx = panelBox.x + panelBox.w * 0.5;
  const trackHalfW = Math.min(82, Math.max(36, (panelBox.w - pad * 2) * 0.3));
  const trackX0 = isSideTrack ? panelBox.x + panelBox.w * 0.68 : cx - trackHalfW;
  const trackX1 = isSideTrack ? panelBox.x + panelBox.w - pad - 12 : cx + trackHalfW;
  const trackSpan = Math.max(20, trackX1 - trackX0);

  if (sim.view === "dsep") {
    const t = clamp((sim.strength - 0.55) / (0.95 - 0.55), 0, 1);
    return {
      handle: {
        id: "strength-handle",
        x: trackX0 + t * trackSpan,
        y: handleY,
        radius: r,
        label: `Strength ${sim.strength.toFixed(2)}`
      },
      trackX0,
      trackX1,
      trackY: handleY,
      trackSpan,
      isSideTrack
    };
  }

  const t = clamp((sim.couplingJ - -1.2) / (1.5 - -1.2), 0, 1);
  return {
    handle: {
      id: "coupling-handle",
      x: trackX0 + t * trackSpan,
      y: handleY,
      radius: r,
      label: `Coupling J ${sim.couplingJ.toFixed(2)}`
    },
    trackX0,
    trackX1,
    trackY: handleY,
    trackSpan,
    isSideTrack
  };
}

function drawDirectedEdge(
  ctx: CanvasRenderingContext2D,
  fromPos: { x: number; y: number },
  toPos: { x: number; y: number },
  nodeRadius: number,
  active: boolean,
  targetHasOuterRing: boolean,
  headLen: number
): void {
  const dx = toPos.x - fromPos.x;
  const dy = toPos.y - fromPos.y;
  const dist = Math.hypot(dx, dy);
  if (dist <= nodeRadius * 2 + 4) return;
  const ux = dx / dist;
  const uy = dy / dist;
  const startOffset = nodeRadius + 1.5;
  const endOffset = nodeRadius + (targetHasOuterRing ? 5.5 : 2);
  const x1 = fromPos.x + ux * startOffset;
  const y1 = fromPos.y + uy * startOffset;
  const x2 = toPos.x - ux * endOffset;
  const y2 = toPos.y - uy * endOffset;

  drawArrow(ctx, x1, y1, x2, y2, {
    color: active ? PALETTE.blue : PALETTE.mute,
    lineWidth: active ? 2.6 : 1.8,
    headLen
  });
}

const LabM5Inspector: React.FC<LabInspectorProps<LabM5Sim>> = ({ params, setParam }) => {
  const p = toSimParams(params);

  return React.createElement(
    "div",
    { style: { display: "flex", flexDirection: "column", gap: "12px", fontSize: "12px" } },
    React.createElement(
      "div",
      { style: { padding: "10px", background: "#f8fafc", borderRadius: "8px", border: `1px solid ${PALETTE.line}` } },
      React.createElement("div", { style: { fontWeight: 600, marginBottom: "6px", color: PALETTE.ink } }, "Simulation View Mode"),
      React.createElement(
        "div",
        { style: { display: "flex", gap: "6px" } },
        [
          { id: "dsep", label: "d-Separation" },
          { id: "bp", label: "Belief Propagation" }
        ].map((v) =>
          React.createElement(
            "button",
            {
              key: v.id,
              onClick: () => setParam("view", v.id),
              style: {
                padding: "6px 12px",
                borderRadius: "6px",
                fontSize: "11px",
                fontWeight: 600,
                cursor: "pointer",
                background: p.view === v.id ? PALETTE.blue : PALETTE.soft,
                color: p.view === v.id ? "#ffffff" : PALETTE.ink,
                border: `1px solid ${PALETTE.line}`
              }
            },
            v.label
          )
        )
      )
    ),
    p.view === "dsep" &&
      React.createElement(
        "div",
        { style: { padding: "10px", background: "#f8fafc", borderRadius: "8px", border: `1px solid ${PALETTE.line}`, display: "flex", flexDirection: "column", gap: "8px" } },
        React.createElement("div", { style: { fontWeight: 600, color: PALETTE.ink } }, "DAG Motif Controls"),
        React.createElement(
          "div",
          { style: { display: "flex", gap: "6px" } },
          ["chain", "fork", "collider"].map((m) =>
            React.createElement(
              "button",
              {
                key: m,
                onClick: () => setParam("motif", m),
                style: {
                  padding: "4px 10px",
                  borderRadius: "4px",
                  fontSize: "11px",
                  cursor: "pointer",
                  background: p.motif === m ? PALETTE.orange : PALETTE.soft,
                  color: p.motif === m ? "#ffffff" : PALETTE.ink,
                  border: `1px solid ${PALETTE.line}`
                }
              },
              m.toUpperCase()
            )
          )
        ),
        React.createElement(
          "div",
          { style: { display: "flex", alignItems: "center", justifyContent: "space-between", marginTop: "4px" } },
          React.createElement("span", { style: { color: PALETTE.sub } }, "Observe Middle Node"),
          React.createElement(
            "button",
            {
              onClick: () => setParam("observeMid", !p.observeMid),
              style: {
                padding: "4px 12px",
                borderRadius: "4px",
                fontSize: "11px",
                cursor: "pointer",
                background: p.observeMid ? PALETTE.green : PALETTE.soft,
                color: p.observeMid ? "#ffffff" : PALETTE.ink,
                border: `1px solid ${PALETTE.line}`
              }
            },
            p.observeMid ? "Observed" : "Unobserved"
          )
        ),
        React.createElement(
          "div",
          null,
          React.createElement(
            "div",
            { style: { display: "flex", justifyContent: "space-between", color: PALETTE.sub, marginBottom: "2px" } },
            React.createElement("span", null, "Edge Strength"),
            React.createElement("span", null, p.strength.toFixed(2))
          ),
          React.createElement("input", {
            type: "range",
            min: "0.55",
            max: "0.95",
            step: "0.01",
            value: p.strength,
            onChange: (e: React.ChangeEvent<HTMLInputElement>) => setParam("strength", parseFloat(e.target.value)),
            style: { width: "100%" }
          })
        )
      ),
    p.view === "bp" &&
      React.createElement(
        "div",
        { style: { padding: "10px", background: "#f8fafc", borderRadius: "8px", border: `1px solid ${PALETTE.line}`, display: "flex", flexDirection: "column", gap: "8px" } },
        React.createElement("div", { style: { fontWeight: 600, color: PALETTE.ink } }, "Tree BP Controls"),
        React.createElement(
          "div",
          null,
          React.createElement(
            "div",
            { style: { display: "flex", justifyContent: "space-between", color: PALETTE.sub, marginBottom: "2px" } },
            React.createElement("span", null, "Coupling J"),
            React.createElement("span", null, p.couplingJ.toFixed(2))
          ),
          React.createElement("input", {
            type: "range",
            min: "-1.2",
            max: "1.5",
            step: "0.05",
            value: p.couplingJ,
            onChange: (e: React.ChangeEvent<HTMLInputElement>) => setParam("couplingJ", parseFloat(e.target.value)),
            style: { width: "100%" }
          })
        ),
        React.createElement(
          "div",
          null,
          React.createElement(
            "label",
            { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } },
            `Clamp Node 3: ${p.clampNode3 === -1 ? "Free" : p.clampNode3 === 0 ? "Minus" : "Plus"}`
          ),
          React.createElement(
            "div",
            { style: { display: "flex", gap: "6px" } },
            [
              { id: -1, label: "Free" },
              { id: 0, label: "Minus" },
              { id: 1, label: "Plus" }
            ].map((c) =>
              React.createElement(
                "button",
                {
                  key: c.id,
                  onClick: () => setParam("clampNode3", c.id),
                  style: {
                    padding: "4px 10px",
                    borderRadius: "4px",
                    fontSize: "11px",
                    cursor: "pointer",
                    background: p.clampNode3 === c.id ? PALETTE.orange : PALETTE.soft,
                    color: p.clampNode3 === c.id ? "#ffffff" : PALETTE.ink,
                    border: `1px solid ${PALETTE.line}`
                  }
                },
                c.label
              )
            )
          )
        ),
        React.createElement(
          "div",
          { style: { display: "flex", alignItems: "center", justifyContent: "space-between", marginTop: "4px" } },
          React.createElement("span", { style: { color: PALETTE.sub } }, "Max-Product MAP"),
          React.createElement(
            "button",
            {
              onClick: () => setParam("showMaxProduct", !p.showMaxProduct),
              style: {
                padding: "4px 12px",
                borderRadius: "4px",
                fontSize: "11px",
                cursor: "pointer",
                background: p.showMaxProduct ? PALETTE.green : PALETTE.soft,
                color: p.showMaxProduct ? "#ffffff" : PALETTE.ink,
                border: `1px solid ${PALETTE.line}`
              }
            },
            p.showMaxProduct ? "Max-Product" : "Sum-Product"
          )
        )
      )
  );
};

export const labM5GraphicalModels: LabDefinition<LabM5Sim> = {
  slug: "graphical-models-dsep-belief-prop",
  code: "M.5",
  pillarId: "ml_theory",
  title: "Graphical Models, d-Separation and Belief Propagation",
  shortTitle: "Graphical Models",
  subtitle: "d-Separation, Explaining Away and Factor Graph Message Passing",
  tags: ["ML Theory", "Foundational"],
  previewKind: "factor-graph",
  controlsSummary: "Motif, observe toggle, strength, coupling J, clamp, max-product",
  landmarkPapers: ["bishop2006prml"],
  defaultParams: DEFAULT_PARAMS,
  controls: [
    { kind: "segment", key: "view", label: "View Mode", options: [{ value: "dsep", label: "d-Separation" }, { value: "bp", label: "Belief Prop" }] },
    { kind: "segment", key: "motif", label: "DAG Motif", options: [{ value: "chain", label: "Chain" }, { value: "fork", label: "Fork" }, { value: "collider", label: "Collider" }], visibleWhen: (p) => p.view === "dsep" },
    { kind: "segment", key: "observeMid", label: "Observe Mid", options: [{ value: "false", label: "Free" }, { value: "true", label: "Observed" }], visibleWhen: (p) => p.view === "dsep" },
    { kind: "slider", key: "strength", label: "Edge Strength", min: 0.55, max: 0.95, step: 0.01, visibleWhen: (p) => p.view === "dsep" },
    { kind: "slider", key: "couplingJ", label: "Coupling J", min: -1.2, max: 1.5, step: 0.05, visibleWhen: (p) => p.view === "bp" },
    { kind: "segment", key: "clampNode3", label: "Clamp Node 3", options: [{ value: "-1", label: "Free" }, { value: "0", label: "Minus" }, { value: "1", label: "Plus" }], visibleWhen: (p) => p.view === "bp" },
    { kind: "segment", key: "showMaxProduct", label: "Algorithm", options: [{ value: "false", label: "Sum-Product" }, { value: "true", label: "Max-Product" }], visibleWhen: (p) => p.view === "bp" }
  ],
  presets: [
    {
      id: "dsep-preset",
      label: "Collider & Explaining Away",
      description: "Explore collider conditioning and explaining away.",
      params: { view: "dsep", motif: "collider", observeMid: true }
    },
    {
      id: "chain-preset",
      label: "Markov Chain Blocking",
      description: "Observe conditional independence across Markov chains.",
      params: { view: "dsep", motif: "chain", observeMid: true }
    },
    {
      id: "bp-preset",
      label: "Tree Sum-Product Marginals",
      description: "Exact belief propagation across tree-structured factor graphs.",
      params: { view: "bp", couplingJ: 0.5, clampNode3: -1 }
    }
  ],

  initSim(params: LabParams): LabM5Sim {
    const p = toSimParams(params);
    return {
      view: p.view,
      motif: p.motif,
      observeMid: p.observeMid,
      pRoot: p.pRoot,
      strength: p.strength,
      couplingJ: p.couplingJ,
      clampNode3: p.clampNode3,
      showMaxProduct: p.showMaxProduct,
      activeLayer: p.activeLayer
    };
  },

  stepSim(sim: LabM5Sim, _dt: number, params: LabParams): void {
    const p = toSimParams(params);
    sim.view = p.view;
    sim.motif = p.motif;
    sim.observeMid = p.observeMid;
    sim.pRoot = p.pRoot;
    sim.strength = p.strength;
    sim.couplingJ = p.couplingJ;
    sim.clampNode3 = p.clampNode3;
    sim.showMaxProduct = p.showMaxProduct;
    sim.activeLayer = p.activeLayer;
  },

  getHandles(safe: SafeRect, state: LabRenderState<LabM5Sim>): DragHandle[] {
    const panels = computeResponsiveTwoPanels(safe, true, true, { pad: 14, gap: 12, leftFrac: 0.52 });
    return [getM5HandleLayout(panels.left, state.sim).handle];
  },

  onDrag(handleId: string, ctx: PointerCtx, sim: LabM5Sim): void {
    const panels = computeResponsiveTwoPanels(ctx.safe, true, true, { pad: 14, gap: 12, leftFrac: 0.52 });
    const layout = getM5HandleLayout(panels.left, sim);
    if (handleId === "strength-handle") {
      sim.strength = clamp(sim.strength + (ctx.dx / layout.trackSpan) * (0.95 - 0.55), 0.55, 0.95);
      ctx.setParam?.("strength", Number(sim.strength.toFixed(2)));
    } else if (handleId === "coupling-handle") {
      sim.couplingJ = clamp(sim.couplingJ + (ctx.dx / layout.trackSpan) * (1.5 - -1.2), -1.2, 1.5);
      ctx.setParam?.("couplingJ", Number(sim.couplingJ.toFixed(2)));
    }
  },

  getHud(sim: LabM5Sim): HudMetric[] {
    if (sim.view === "dsep") {
      const dsep = computeDSeparation({ motif: sim.motif, observeMid: sim.observeMid, strength: sim.strength });
      return [
        { label: "Motif", value: sim.motif.toUpperCase() },
        { label: "Active MI", value: dsep.activeMi.toFixed(3) },
        { label: "p(X)", value: dsep.pA.toFixed(2) },
        { label: "Mid State", value: sim.observeMid ? "Obs" : "Free" }
      ];
    }
    const bp = computeTreeBeliefPropagation({ couplingJ: sim.couplingJ, clampNode3: sim.clampNode3 });
    return [
      { label: "Log Z", value: bp.logZ.toFixed(2) },
      { label: "Max Err", value: bp.maxBeliefError.toExponential(1) },
      { label: "MAP Score", value: bp.mapLogScore.toFixed(2) },
      { label: "Clamp 3", value: sim.clampNode3 === -1 ? "Free" : sim.clampNode3 === 1 ? "+1" : "-1" }
    ];
  },

  draw(ctx: CanvasRenderingContext2D, safe: SafeRect, state: LabRenderState<LabM5Sim>): void {
    const panels = computeResponsiveTwoPanels(safe, true, true, { pad: 14, gap: 12, leftFrac: 0.52 });
    const sim = state.sim;

    const left = drawPanelFrame(
      ctx,
      panels.left.x,
      panels.left.y,
      panels.left.w,
      panels.left.h,
      sim.view === "dsep" ? "3-Node DAG & d-Separation" : "5-Node Ising Tree & Messages",
      undefined,
      PALETTE.blue
    );

    const right = drawPanelFrame(
      ctx,
      panels.right.x,
      panels.right.y,
      panels.right.w,
      panels.right.h,
      sim.view === "dsep" ? "Mutual Information & Explaining Away" : "Sum-Product Beliefs vs Exact",
      undefined,
      PALETTE.orange
    );

    const handleLayout = getM5HandleLayout(panels.left, sim);
    const handle = handleLayout.handle;
    const hRad = handle.radius ?? 8;
    const handleLabelOffsetY = -(hRad + 12);
    const handleTop = handle.y + handleLabelOffsetY - 12;

    if (sim.view === "dsep") {
      const dsep = computeDSeparation({ motif: sim.motif, observeMid: sim.observeMid, strength: sim.strength });
      const isShort = panels.left.h < 165;
      const sideTrack = handleLayout.isSideTrack;
      const graphW = sideTrack ? left.w * 0.62 : left.w;
      const dagCx = left.x + graphW * 0.5;

      ctx.save();
      ctx.beginPath();
      ctx.rect(left.x, left.y, left.w, left.h);
      ctx.clip();

      // Status caption cleanly at top of left inner SafeRect, strictly above DAG and handle
      const statusY = left.y + (isShort ? 7 : 11);
      ctx.fillStyle = PALETTE.sub;
      ctx.font = isShort ? "600 9.5px sans-serif" : "600 11px sans-serif";
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText(
        `Motif: ${sim.motif.toUpperCase()}  |  Obs: ${sim.observeMid ? "YES" : "NO"}`,
        dagCx,
        statusY
      );

      const dagTop = statusY + (isShort ? 9 : 14);
      const dagBot = sideTrack ? left.y + left.h - 2 : Math.max(dagTop + 26, handleTop - (isShort ? 5 : 10));
      const dagCy = (dagTop + dagBot) * 0.5;
      const dagH = dagBot - dagTop;

      const r = sim.motif === "chain"
        ? clamp(Math.floor(Math.min(dagH * 0.36, graphW * 0.085)), 13, 25)
        : clamp(Math.floor(Math.min(dagH * 0.27, graphW * 0.085)), 12, 24);
      const dx = clamp((graphW - r * 2 - 16) * 0.38, 46, isShort ? 72 : 96);
      const dy = sim.motif === "chain" ? 0 : Math.max(r * 0.72, Math.min(dagH * 0.5 - r - 2, 38));

      let posX = { x: dagCx - dx, y: dagCy };
      let posZ = { x: dagCx, y: dagCy };
      let posY = { x: dagCx + dx, y: dagCy };

      if (sim.motif === "fork") {
        posZ = { x: dagCx, y: dagCy - dy };
        posX = { x: dagCx - dx, y: dagCy + dy };
        posY = { x: dagCx + dx, y: dagCy + dy };
      } else if (sim.motif === "collider") {
        posX = { x: dagCx - dx, y: dagCy - dy };
        posY = { x: dagCx + dx, y: dagCy - dy };
        posZ = { x: dagCx, y: dagCy + dy };
      }

      const headLen = isShort ? 6.5 : 8.5;
      if (sim.motif === "chain") {
        drawDirectedEdge(ctx, posX, posZ, r, !sim.observeMid, sim.observeMid, headLen);
        drawDirectedEdge(ctx, posZ, posY, r, !sim.observeMid, false, headLen);
      } else if (sim.motif === "fork") {
        drawDirectedEdge(ctx, posZ, posX, r, !sim.observeMid, false, headLen);
        drawDirectedEdge(ctx, posZ, posY, r, !sim.observeMid, false, headLen);
      } else {
        drawDirectedEdge(ctx, posX, posZ, r, sim.observeMid, sim.observeMid, headLen);
        drawDirectedEdge(ctx, posY, posZ, r, sim.observeMid, sim.observeMid, headLen);
      }

      const drawNode = (pos: { x: number; y: number }, label: string, pVal: number, isMid: boolean) => {
        ctx.fillStyle = "#ffffff";
        ctx.strokeStyle = isMid && sim.observeMid ? PALETTE.green : PALETTE.ink;
        ctx.lineWidth = isMid && sim.observeMid ? 3.2 : 2;
        ctx.beginPath();
        ctx.arc(pos.x, pos.y, r, 0, 2 * Math.PI);
        ctx.fill();
        ctx.stroke();

        if (isMid && sim.observeMid) {
          ctx.strokeStyle = PALETTE.orange;
          ctx.lineWidth = 1.8;
          ctx.beginPath();
          ctx.arc(pos.x, pos.y, r + 3.5, 0, 2 * Math.PI);
          ctx.stroke();
        }

        ctx.fillStyle = PALETTE.ink;
        ctx.font = r < 16 ? "bold 10px sans-serif" : "bold 12px sans-serif";
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillText(label, pos.x, pos.y - (r < 16 ? 4 : 6));

        ctx.font = r < 16 ? "8px sans-serif" : "9.5px sans-serif";
        ctx.fillStyle = PALETTE.sub;
        ctx.fillText(`p=${pVal.toFixed(2)}`, pos.x, pos.y + (r < 16 ? 5.5 : 8.5));
      };

      drawNode(posX, "X", dsep.pA, false);
      drawNode(posZ, "Z", sim.motif === "collider" ? dsep.pC : dsep.pB, true);
      drawNode(posY, "Y", sim.motif === "collider" ? dsep.pB : dsep.pC, false);

      // Slider rail + drag handle cleanly below status and DAG
      ctx.strokeStyle = PALETTE.line;
      ctx.lineWidth = 3;
      ctx.lineCap = "round";
      ctx.beginPath();
      ctx.moveTo(handleLayout.trackX0, handleLayout.trackY);
      ctx.lineTo(handleLayout.trackX1, handleLayout.trackY);
      ctx.stroke();

      drawDragHandle(ctx, handle, {
        hovered: state.hoveredHandle === handle.id,
        active: state.activeHandle === handle.id,
        accent: PALETTE.blue,
        labelOffsetY: handleLabelOffsetY,
        bounds: handleLayout.isSideTrack
          ? { x: handleLayout.trackX0 - 12, y: left.y, w: left.x + left.w - (handleLayout.trackX0 - 12), h: left.h }
          : left
      });
      ctx.restore();

      // Right panel: Mutual Information Bar Gauge
      ctx.save();
      ctx.beginPath();
      ctx.rect(right.x, right.y, right.w, right.h);
      ctx.clip();

      const padR = right.h < 130 ? 4 : 10;
      const chartX = right.x + padR;
      const chartY = right.y + (right.h < 130 ? 2 : 8);
      const chartW = Math.max(80, right.w - padR * 2);
      const chartH = Math.max(52, right.h - (right.h < 130 ? 6 : 16));

      ctx.fillStyle = "#f8fafc";
      ctx.fillRect(chartX, chartY, chartW, chartH);
      ctx.strokeStyle = PALETTE.line;
      ctx.strokeRect(chartX, chartY, chartW, chartH);

      ctx.fillStyle = PALETTE.ink;
      ctx.font = "bold 10px sans-serif";
      ctx.textAlign = "left";
      ctx.textBaseline = "top";
      ctx.fillText("Mutual Info I(X; Y)", chartX + 8, chartY + 5);

      const barGap = 16;
      const barW = clamp(Math.floor((chartW - 32 - barGap) / 2), 28, 72);
      const maxMi = 0.5;
      const labelY = chartY + chartH - 10;
      const barBaseY = labelY - 13;
      const valTopMinY = chartY + 20;
      const maxBarH = Math.max(8, barBaseY - valTopMinY - 12);

      // Baseline rule
      ctx.strokeStyle = PALETTE.mute;
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(chartX + 10, barBaseY);
      ctx.lineTo(chartX + chartW - 10, barBaseY);
      ctx.stroke();

      const drawBar = (x: number, val: number, label: string, color: string) => {
        const h = clamp((val / maxMi) * maxBarH, 0, maxBarH);
        ctx.fillStyle = color;
        if (h > 0.5) {
          ctx.fillRect(x, barBaseY - h, barW, h);
          ctx.strokeStyle = PALETTE.ink;
          ctx.lineWidth = 1;
          ctx.strokeRect(x, barBaseY - h, barW, h);
        }

        ctx.fillStyle = PALETTE.ink;
        ctx.font = "10px sans-serif";
        ctx.textAlign = "center";
        ctx.textBaseline = "bottom";
        const valY = Math.max(valTopMinY + 10, barBaseY - h - 2);
        ctx.fillText(val.toFixed(3), x + barW * 0.5, valY);
        ctx.textBaseline = "middle";
        ctx.fillText(label, x + barW * 0.5, labelY);
      };

      const startX = chartX + Math.max(8, (chartW - (barW * 2 + barGap)) * 0.5);
      drawBar(startX, dsep.miUncond, "Uncond", PALETTE.blue);
      drawBar(startX + barW + barGap, dsep.miCondMid, sim.observeMid ? "Cond Z" : "Unobs", PALETTE.orange);

      ctx.restore();
    } else {
      const bp = computeTreeBeliefPropagation({ couplingJ: sim.couplingJ, clampNode3: sim.clampNode3 });
      const isShortTree = panels.left.h < 175;
      const sideTrack = handleLayout.isSideTrack;
      const graphW = sideTrack ? left.w * 0.62 : left.w;
      const treeCx = left.x + graphW * 0.5;

      ctx.save();
      ctx.beginPath();
      ctx.rect(left.x, left.y, left.w, left.h);
      ctx.clip();

      const statusY = left.y + (isShortTree ? 7 : 11);
      ctx.fillStyle = PALETTE.sub;
      ctx.font = isShortTree ? "600 9.5px sans-serif" : "600 11px sans-serif";
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText(
        `J: ${sim.couplingJ.toFixed(2)}  |  Clamp N3: ${sim.clampNode3 === -1 ? "Free" : sim.clampNode3 === 1 ? "+1" : "-1"}`,
        treeCx,
        statusY
      );

      const treeTop = statusY + (isShortTree ? 9 : 14);
      const treeBot = sideTrack ? left.y + left.h - 2 : Math.max(treeTop + 32, handleTop - (isShortTree ? 5 : 10));
      const treeH = treeBot - treeTop;
      const rTree = clamp(Math.floor(Math.min(treeH * 0.19, graphW * 0.08)), 10.5, 23);
      const topY = treeTop + rTree + 1;
      const botY = treeBot - rTree - 1;
      const midY = (topY + botY) * 0.5;
      const xSpan = clamp((graphW - rTree * 2 - 16) * 0.42, 44, isShortTree ? 68 : 96);

      // On very compact mobile panels, horizontally stagger N0/N2 and N3 so circles stay cleanly separated
      const n0X = treeH < 84 ? treeCx + xSpan * 0.34 : treeCx;
      const n2X = treeH < 84 ? treeCx - xSpan * 0.46 : treeCx - xSpan;

      const nodePositions = [
        { x: n0X, y: topY },
        { x: treeCx, y: midY },
        { x: n2X, y: topY },
        { x: treeCx - xSpan * 0.9, y: botY },
        { x: treeCx + xSpan * 0.9, y: botY }
      ];

      const treeEdges = [
        [0, 1],
        [0, 2],
        [1, 3],
        [1, 4]
      ];

      for (const [u, v] of treeEdges) {
        const p1 = nodePositions[u];
        const p2 = nodePositions[v];
        ctx.strokeStyle = Math.abs(sim.couplingJ) > 0.6 ? PALETTE.blue : PALETTE.line;
        ctx.lineWidth = 2.5;
        ctx.beginPath();
        ctx.moveTo(p1.x, p1.y);
        ctx.lineTo(p2.x, p2.y);
        ctx.stroke();
      }

      for (let i = 0; i < 5; i++) {
        const pos = nodePositions[i];
        const isClamped = i === 3 && sim.clampNode3 !== -1;
        const pPosVal = bp.pPos[i];
        const mapS = bp.mapStates[i];

        ctx.fillStyle = "#ffffff";
        ctx.strokeStyle = isClamped ? PALETTE.green : PALETTE.blue;
        ctx.lineWidth = isClamped ? 3 : 2;
        ctx.beginPath();
        ctx.arc(pos.x, pos.y, rTree, 0, 2 * Math.PI);
        ctx.fill();
        ctx.stroke();

        ctx.fillStyle = PALETTE.ink;
        ctx.font = rTree < 14 ? "bold 8.5px sans-serif" : "bold 11px sans-serif";
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillText(`N${i}`, pos.x, pos.y - (rTree < 14 ? 3.5 : 5.5));

        ctx.font = rTree < 14 ? "7.5px sans-serif" : "9.5px sans-serif";
        ctx.fillStyle = PALETTE.sub;
        const valText = sim.showMaxProduct
          ? `${rTree < 14 ? "" : "MAP:"}${mapS > 0 ? "+" : ""}${mapS}`
          : `${rTree < 14 ? "" : "p+:"}${pPosVal.toFixed(2)}`;
        ctx.fillText(valText, pos.x, pos.y + (rTree < 14 ? 4.5 : 7.5));
      }

      ctx.strokeStyle = PALETTE.line;
      ctx.lineWidth = 3;
      ctx.lineCap = "round";
      ctx.beginPath();
      ctx.moveTo(handleLayout.trackX0, handleLayout.trackY);
      ctx.lineTo(handleLayout.trackX1, handleLayout.trackY);
      ctx.stroke();

      drawDragHandle(ctx, handle, {
        hovered: state.hoveredHandle === handle.id,
        active: state.activeHandle === handle.id,
        accent: PALETTE.blue,
        labelOffsetY: handleLabelOffsetY,
        bounds: handleLayout.isSideTrack
          ? { x: handleLayout.trackX0 - 12, y: left.y, w: left.x + left.w - (handleLayout.trackX0 - 12), h: left.h }
          : left
      });
      ctx.restore();

      // Right panel: BP Beliefs vs Exact Brute Force
      ctx.save();
      ctx.beginPath();
      ctx.rect(right.x, right.y, right.w, right.h);
      ctx.clip();

      const padR = right.h < 130 ? 4 : 10;
      const chartX = right.x + padR;
      const chartY = right.y + (right.h < 130 ? 2 : 8);
      const chartW = Math.max(80, right.w - padR * 2);
      const chartH = Math.max(52, right.h - (right.h < 130 ? 6 : 16));

      ctx.fillStyle = "#f8fafc";
      ctx.fillRect(chartX, chartY, chartW, chartH);
      ctx.strokeStyle = PALETTE.line;
      ctx.strokeRect(chartX, chartY, chartW, chartH);

      ctx.fillStyle = PALETTE.ink;
      ctx.font = "bold 9.5px sans-serif";
      ctx.textAlign = "left";
      ctx.textBaseline = "top";
      ctx.fillText("p(+1) Marginals", chartX + 8, chartY + 5);

      ctx.textAlign = "right";
      ctx.fillStyle = PALETTE.blue;
      ctx.fillText("BP", chartX + chartW - 44, chartY + 5);
      ctx.fillStyle = PALETTE.orange;
      ctx.fillText("Exact", chartX + chartW - 8, chartY + 5);

      const nCols = 5;
      const colW = (chartW - 16) / nCols;
      const labelY = chartY + chartH - 10;
      const barBaseY = labelY - 13;
      const maxBarH = Math.max(8, barBaseY - (chartY + 20));

      for (let i = 0; i < 5; i++) {
        const cxCol = chartX + 8 + (i + 0.5) * colW;
        const bpVal = bp.pPos[i];
        const bfVal = bp.bruteForceBeliefs[i];

        const hBp = clamp(bpVal * maxBarH, 0, maxBarH);
        const hBf = clamp(bfVal * maxBarH, 0, maxBarH);

        ctx.fillStyle = PALETTE.blue;
        ctx.fillRect(cxCol - 9, barBaseY - hBp, 8, hBp);

        ctx.fillStyle = PALETTE.orange;
        ctx.fillRect(cxCol + 1, barBaseY - hBf, 8, hBf);

        ctx.fillStyle = PALETTE.ink;
        ctx.font = "9px sans-serif";
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillText(`N${i}`, cxCol, labelY);
      }
      ctx.restore();
    }
  },

  introPages: [
    {
      id: "intro-1",
      kicker: "Sprinkler and Rain Puzzle",
      title: "1. The Wet Pavement Puzzle and Directed Acyclic Graphs",
      body: "Imagine an outdoor delivery rover rolling onto wet pavement ($Z$) and trying to figure out whether an automatic lawn sprinkler ($X$) or a passing rain shower ($Y$) caused the puddle. When many uncertain events interact, writing out a giant table of every possible combination quickly becomes unreadable. A **Directed Acyclic Graph (DAG)** fixes this by drawing each variable as a circle connected by one-way cause-to-effect arrows with zero closed feedback loops (**acyclic** means no arrow path ever circles back to its start).\n\nOn the left panel right now, you see the three binary nodes `X`, `Z`, and `Y` along with each node's probability `p=...`, and observing wet pavement `Z` wraps it in a green-and-orange double ring. On the right panel, two bars display **Mutual Information** $I(X; Y)$, introduced in [Lab M.1](#lab=bayes-decision-kl-divergence) as the amount of uncertainty about `Y` that disappears once you learn `X`. Blue `Uncond` shows shared information before checking `Z`, while orange `Cond Z` (labeled `Unobs` when `Z` is unobserved) shows shared information after observing `Z`. Notice how observing wet pavement suddenly lifts the orange bar above zero even though rain and sprinklers start out unrelated. Next, we classify all three basic 3-node graph shapes.",
      callout: "On the left, observing middle node `Z` adds a green-and-orange double ring; on the right, orange `Cond Z` tracks conditional mutual information $I(X; Y \\mid Z)$.",
      presetPatch: { view: "dsep", motif: "collider", observeMid: true }
    },
    {
      id: "intro-2",
      kicker: "Directed Acyclic Graphs",
      title: "2. Chains, Forks, Colliders, and d-Separation",
      body: "Slide 1 showed that a DAG turns messy joint probability tables into a clean product of local pieces, $\\prod_i p(x_i \\mid \\mathrm{pa}(x_i))$, where the **parents** $\\mathrm{pa}(x_i)$ are simply the nodes whose arrows point directly into $x_i$. Remarkably, you can tell whether learning `X` changes your belief about `Y` just by reading the arrow pattern, using a graphical rule called **d-separation** (short for directional separation).\n\nEvery complex DAG breaks down into three 3-node motifs. In a **Chain** ($X \\to Z \\to Y$, shown on screen now) or a **Fork** ($X \\leftarrow Z \\to Y$, a common cause driving two effects), influence flows freely while `Z` is unknown, so blue `Uncond` is positive; once you observe `Z`, the path snaps shut and $I(X; Y \\mid Z) = 0$. A **Collider** ($X \\to Z \\leftarrow Y$, two independent causes converging on one effect) behaves in the exact opposite way: an unobserved `Z` keeps `X` and `Y` independent, whereas observing `Z` unlocks the path through **explaining away** ([Lab G.5](#lab=causal-scm-interventions-citris)), because confirming the sprinkler ran makes rain less needed to explain wet pavement. Next, we move from 3-node structure to exact inference on larger loop-free networks.",
      callout: "Observing `Z` blocks Chains and Forks ($I(X; Y \\mid Z) = 0$) yet opens Colliders by coupling competing causes through explaining away.",
      presetPatch: { view: "dsep", motif: "chain", observeMid: false }
    },
    {
      id: "intro-3",
      kicker: "Exact Inference in Trees",
      title: "3. Tree Factor Graphs and Sum-Product Message Passing",
      body: "Slides 1 and 2 checked whether influence flows between two variables. Now imagine asking a larger question: given local sensor cues and pairwise preferences across a network of variables, what is the exact probability of each node? Checking every global state for `5` binary variables takes $2^5 = 32$ terms, yet scaling to `100` robot states explodes to $2^{100} \\approx 10^{30}$ worlds, far beyond any computer on Earth.\n\nWe escape that exponential wall by modeling the network as an undirected **tree factor graph**, meaning a network with zero closed loops. On the left, five binary spins $s_i \\in \\{-1, +1\\}$ (`N0` through `N4`) combine local **node potentials** $\\phi_i(s_i)$ with pairwise **edge potentials** $\\psi_{ij}(s_i, s_j) = \\exp(J s_i s_j)$. Positive **coupling strength** $J$ rewards neighboring nodes for agreeing, negative $J$ rewards opposite signs, and the **partition function** $Z$ (reported as `Log Z` in the HUD) is the normalizing sum over all worlds. Because a tree has no cycles, two local sweeps of **sum-product message passing** (leaves up to root, then root back down to leaves) make every blue `BP` bar match its paired orange `Exact` brute-force bar on the right with near-zero `Max Err`. Next, we contrast per-node marginals against finding one single best global state.",
      callout: "Because a tree contains zero closed loops, two sweeps of local sum-product messages reproduce exact brute-force marginals (`Max Err` near zero).",
      presetPatch: { view: "bp", couplingJ: 0.5, clampNode3: -1 }
    },
    {
      id: "intro-4",
      kicker: "Sum-Product vs Max-Product",
      title: "4. Sum-Product Marginals vs. Max-Product MAP",
      body: "Slide 3 computed each node's probability `p(+1)` by summing over every possible combination of its neighbors. That **Sum-Product** marginal answers one vital question: how risky is node `N2` on its own when we average over all plausible worlds? Yet sometimes a robot needs a different answer: not five separate averages, but one single, mutually consistent global assignment across the entire network.\n\nWhy does that difference matter? Combining each node's individually most likely state can occasionally produce a globally impossible or low-scoring configuration when strong couplings link neighbors. **Max-Product** message passing solves this cleanly by replacing every sum over neighbor states with a maximization in log-potential space. That simple swap recovers the single highest-scoring global state, called the **Maximum A Posteriori (MAP)** assignment. On the left tree right now, node labels have flipped from `p+:...` probabilities to `MAP:+1` or `MAP:-1`, showing the winning global configuration directly. Next, we see how hard sensor readings clamp individual nodes inside a factor graph.",
      callout: "Sum-Product sums over neighbors to report per-node marginals `p(+1)`; Max-Product maximizes to recover one coherent global MAP state (`MAP:+1` or `MAP:-1`).",
      presetPatch: { view: "bp", couplingJ: 0.8, showMaxProduct: true }
    },
    {
      id: "intro-5",
      kicker: "Physical AI Applications",
      title: "5. Clamping Hard Evidence in Robotics and SLAM",
      body: "Slides 3 and 4 solved tree inference when every variable was free to fluctuate. Real robots constantly receive direct sensor readings, such as a bump switch tripping or a camera locking onto a known landmark, that pin specific nodes to exact observed values. **Clamping** evidence at node `N3` attaches a hard delta potential that assigns weight zero to every incompatible state, highlighting `N3` with a green border and filtering every message that passes through it.\n\nWhy is this message-passing framework one of the most influential algorithms in robotics and AI? In a 1D time chain, sum-product becomes the forward-backward smoother and max-product becomes the Viterbi decoder in [Lab R.1](#lab=hmm-forward-backward-kalman-rts). In continuous 2D and 3D mapping, Gaussian factor graphs turn sparse precision blocks from [Lab M.2](#lab=gaussian-precision-exponential-family) into full **Simultaneous Localization and Mapping (SLAM)** pose graphs in [Lab 4.5](#lab=ekf-factor-graph-slam). In the four steps ahead, you will trigger explaining away, block a Markov chain, run exact tree belief propagation, and clamp evidence under Max-Product MAP.",
      callout: "Clamping `N3` applies a hard delta potential (green border) that eliminates incompatible worlds and propagates observed evidence across the entire tree.",
      presetPatch: { view: "bp", couplingJ: 0.2, clampNode3: 0 }
    }
  ],

  steps: [
    {
      id: "step-1",
      title: "Explore 3-Node d-Separation Motifs",
      body: "Start in the **d-Separation** view on an unobserved Chain ($X \\to Z \\to Y$), where active blue arrows link `X` to `Y` through `Z` and the blue `Uncond` mutual information bar sits clearly above zero. Now recreate the wet-pavement puzzle from Slide 1: two independent causes (`X` for sprinkler, `Y` for rain) both pointing into one shared effect (`Z` for wet pavement).\n\nConfigure the 3-node graph into the explaining-away regime where `X` and `Y` are marginally independent before seeing `Z` (`Uncond` drops to `0.000`), yet become strongly coupled once the shared effect `Z` is observed. Watch `Z` gain its green-and-orange double ring, the arrows flip to active blue, and the orange `Cond Z` bar climb strictly above zero, echoing causal collider conditioning in [Lab G.5](#lab=causal-scm-interventions-citris).",
      tryPrompt: "Configure the 3-node graph into the explaining-away regime where two independent causes start with zero unconditional mutual information yet become coupled once their shared effect is observed.",
      takeaway: "Observing a collider opens active paths between independent causes, inducing strong correlations.",
      whyExplanation: "You just triggered **explaining away** inside a collider DAG. When shared effect `Z` is unobserved, `X` and `Y` factor cleanly as independent priors inside $p(X, Z, Y) = p(X)p(Y)p(Z \\mid X, Y)$, forcing unconditional $I(X; Y) = 0$. Conditioning on wet pavement `Z` couples the two competing causes via Bayes' rule: learning the sprinkler ran lowers the probability that rain caused the puddle, raising the orange `Cond Z` bar strictly above zero.",
      presetPatch: { view: "dsep", motif: "chain", observeMid: false },
      visibleControls: ["view", "motif", "observeMid"],
      visibleLayers: ["dag", "mi-chart"],
      focusHandles: ["strength-handle"],
      formalization: {
        label: "Collider factorization",
        formula: "p(X, Z, Y) = p(X)p(Y)p(Z \\mid X, Y)",
        note: "Conditioning on Z couples independent parents X and Y.",
        citations: ["bishop2006prml"]
      },
      microCheck: {
        question: "A home robot knows that battery failure (`X`) and a tripped wall breaker (`Y`) occur independently, and either one can shut off the charging dock (`Z`). When the robot notices the dock is dead (`Z` observed), what happens to the statistical relationship between `X` and `Y`?",
        options: [
          "The path between `X` and `Y` stays blocked because `Z` sits between them.",
          "Observing the common effect `Z` opens the collider path, making `X` and `Y` conditionally dependent via explaining away.",
          "Observing `Z` turns the DAG into an undirected cyclic loop.",
          "Both `X` and `Y` drop to probability zero simultaneously."
        ],
        correctIndex: 1,
        hint: "Ask how learning the wall breaker tripped changes your suspicion that the battery also failed, given that the dock is dead.",
        explanation:
          "Because both causes point into the shared effect ($X \\to Z \\leftarrow Y$), observing `Z` activates the collider path. Confirming one cause explains away the dead dock and lowers the posterior probability of the other cause."
      },
      goal: {
        prompt: "Build the explaining-away collider state where two independent causes become conditionally coupled (`Cond Z` > `0`) once their shared effect is observed.",
        hint: "Choose the converging-arrows DAG Motif (Collider) where both X and Y point into Z, then switch Observe Mid to Observed.",
        check: (sim: LabM5Sim) => sim.view === "dsep" && sim.motif === "collider" && sim.observeMid
      }
    },
    {
      id: "step-2",
      title: "Compare Unconditional vs Conditional Independence",
      body: "Step 1 showed how observing a middle node can *open* a path in a collider. Now test the opposite behavior, where observing the middle node acts like a wall that *blocks* all information flow. Right now the canvas starts on an unobserved **Fork** ($X \\leftarrow Z \\to Y$), where common cause `Z` drives both `X` and `Y` and keeps blue `Uncond` positive.\n\nReconfigure the graph into a sequential past-present-future topology and condition on the intermediate state `Z` so endpoints `X` and `Y` become completely screened off. Watch both arrows fade to muted gray and the orange `Cond Z` bar collapse cleanly to `0.000`. Try dragging the **Edge Strength** handle left and right afterward to verify that stronger links lift `Uncond` while `Cond Z` stays locked at zero, connecting directly back to KL mutual information in [Lab M.1](#lab=bayes-decision-kl-divergence).",
      tryPrompt: "Configure a sequential past-present-future motif and screen off its two endpoints by observing the intermediate node so conditional mutual information drops identically to zero.",
      takeaway: "Conditioning on an intermediate node in a Markov chain blocks all information transmission between endpoints.",
      whyExplanation: "You just verified the Markov property visually via d-separation. In a sequential chain $X \\to Z \\to Y$, every bit of causal influence from past state `X` must travel through present state `Z` to reach future state `Y`. Once `Z` is known, the joint density factorizes as $p(X, Y \\mid Z) = p(X \\mid Z)p(Y \\mid Z)$, forcing $I(X; Y \\mid Z) = 0$ regardless of how strong the edge links are.",
      presetPatch: { view: "dsep", motif: "fork", observeMid: false },
      visibleControls: ["view", "motif", "observeMid", "strength"],
      visibleLayers: ["dag", "mi-chart"],
      focusHandles: ["strength-handle"],
      formalization: {
        label: "Markov chain conditional independence",
        formula: "I(X; Y \\mid Z) = 0",
        note: "Z d-separates X and Y in both chains and forks.",
        citations: ["bishop2006prml"]
      },
      microCheck: {
        question: "In a robot tracking problem modeled as a Markov chain ($X_{\\text{past}} \\to Z_{\\text{now}} \\to Y_{\\text{future}}$), why does conditioning on the exact current state $Z_{\\text{now}}$ drive conditional mutual information $I(X_{\\text{past}}; Y_{\\text{future}} \\mid Z_{\\text{now}})$ to zero?",
        options: [
          "Because observing $Z_{\\text{now}}$ deletes the physical transition arrow from $Z_{\\text{now}}$ to $Y_{\\text{future}}$.",
          "Because all causal influence from the past must flow through the present state, so knowing $Z_{\\text{now}}$ makes the future conditionally independent of the past.",
          "Because conditional mutual information is always zero whenever edge strength exceeds `0.5`.",
          "Because conditioning turns the prior probability of $X_{\\text{past}}$ into a uniform distribution."
        ],
        correctIndex: 1,
        hint: "Check how $p(X, Y \\mid Z)$ factorizes when `Y` depends only on its direct parent `Z`.",
        explanation:
          "Under the Markov property, the future depends on the past solely through the present state $Z_{\\text{now}}$. Conditioning on $Z_{\\text{now}}$ screens off `X` from `Y`, yielding $p(X, Y \\mid Z) = p(X \\mid Z)p(Y \\mid Z)$ and $I(X; Y \\mid Z) = 0$."
      },
      goal: {
        prompt: "Create a sequential Markov chain and block all information between endpoints by conditioning on the middle node so `Cond Z` collapses to zero.",
        hint: "Switch DAG Motif to Chain (X -> Z -> Y), then change Observe Mid to Observed.",
        check: (sim: LabM5Sim) => sim.view === "dsep" && sim.motif === "chain" && sim.observeMid
      }
    },
    {
      id: "step-3",
      title: "Run Tree Belief Propagation (Sum-Product)",
      body: "Now put tree message passing to work on the **5-Node Ising Tree** (`N0` through `N4`) on the left panel alongside the `p(+1) Marginals` comparison chart on the right. Right now coupling is weak, so neighboring spins barely pull on each other and `Log Z` stays modest while every blue `BP` bar matches its paired orange `Exact` brute-force bar.\n\nDrive the network into a strongly aligned ferromagnetic regime where neighboring spins strongly prefer matching signs. Drag the Coupling J handle rightward (or increase the Coupling J slider) and watch the tree edges highlight in blue, `Log Z` climb substantially in the HUD, and every blue `BP` marginal stay locked identically onto its orange `Exact` brute-force benchmark with `Max Err` near zero, mirroring the exact chain recursions in [Lab R.1](#lab=hmm-forward-backward-kalman-rts).",
      tryPrompt: "In the Belief Prop view, strengthen positive neighbor coupling into a strongly aligned ferromagnetic regime and verify that blue `BP` marginals stay locked onto orange `Exact` bars as `Log Z` climbs.",
      takeaway: "Exact marginal beliefs on trees are computed efficiently via recursive sum-product message passing.",
      whyExplanation: "You just verified exact two-pass belief propagation under strong pairwise coupling. Increasing positive coupling $J$ amplifies the Boltzmann agreement factor $\\exp(J s_i s_j)$ on every edge, concentrating probability mass onto aligned spin configurations and raising the log partition function `Log Z`. Because a tree has zero closed cycles, messages arriving from disjoint branches never double-count evidence, guaranteeing exact agreement with $2^5$-state brute-force enumeration.",
      presetPatch: { view: "bp", couplingJ: 0.2, clampNode3: -1, showMaxProduct: false },
      bridgePages: [
        {
          id: "bridge-factor-graphs",
          kicker: "From DAGs to Factor Graphs",
          title: "From 3-Node DAGs to Undirected Ising Factor Graphs",
          body: "In Steps 1 and 2, d-separation answered a structural yes-or-no question about whether observing `Z` opens or blocks influence between `X` and `Y`. Now we tackle quantitative inference across larger networks: given local preferences and pairwise couplings, how do we compute exact posterior probabilities without checking every global world?\n\nWe represent the system as an undirected **Ising tree** factor graph borrowed from statistical physics. Each of the five nodes holds a binary spin $s_i \\in \\{-1, +1\\}$ with local **node potential** $\\phi_i(s_i)$, while each edge carries a pairwise **edge potential** $\\psi_{ij}(s_i, s_j) = \\exp(J s_i s_j)$. Starting here at zero coupling ($J = 0.00$), all five nodes act independently before we turn interactions on.",
          callout: "Factor graphs express complex joint distributions as products of simple local node and edge potentials.",
          presetPatch: { view: "bp", couplingJ: 0.0, clampNode3: -1, showMaxProduct: false }
        },
        {
          id: "bridge-tree-messages",
          kicker: "Local Message Passing",
          title: "Replacing Exponential Enumeration with Two-Pass Messages",
          body: "With coupling turned up to $J = 0.50$, neighbors now pull one another toward matching signs whenever $J > 0$. Checking all $2^5 = 32$ worlds by brute force is still easy for five nodes, yet adding just `95` more binary states creates $2^{100}$ worlds, making exhaustive summation physically impossible.\n\n**Sum-product message passing** eliminates that exponential explosion by exploiting the tree's loop-free geometry. In pass one, leaves compress their subtrees into tiny two-number messages sent upward to the root; in pass two, the root sends summaries back downward to every leaf. This exact two-pass schedule directly generalizes the forward-backward chain smoother in [Lab R.1](#lab=hmm-forward-backward-kalman-rts).",
          callout: "Two sweeps of local edge messages compute exact marginals on any tree in linear time.",
          presetPatch: { view: "bp", couplingJ: 0.5, clampNode3: -1, showMaxProduct: false }
        }
      ],
      visibleControls: ["view", "couplingJ"],
      visibleLayers: ["tree", "beliefs-chart"],
      focusHandles: ["coupling-handle"],
      formalization: {
        label: "Sum-product message update",
        formula: "m_{j \\to i}(s_i) = \\sum_{s_j} \\psi(s_i, s_j) \\phi(s_j) \\prod_{k \\in \\mathcal{N}(j)\\setminus i} m_{k \\to j}(s_j)",
        note: "Exact marginals on trees.",
        citations: ["bishop2006prml"]
      },
      goal: {
        prompt: "Drive the Ising tree into a strongly aligned positive-coupling regime in Belief Prop view so edges highlight blue and `Log Z` rises while `BP` stays exact.",
        hint: "Stay in the Belief Prop view and drag the Coupling J handle well to the right into strong positive alignment.",
        check: (sim: LabM5Sim) => sim.view === "bp" && sim.couplingJ >= 0.65
      }
    },
    {
      id: "step-4",
      title: "Evaluate Max-Product MAP and Clamping",
      body: "Step 3 computed exact per-node marginal averages (`p+:...`) at strong positive coupling across all `32` free worlds. Now suppose a robot needs the single highest-scoring global state consistent with a hard sensor reading at node `N3`.\n\nSwitch the inference algorithm from marginal averaging to global maximum-score decoding, and pin node `N3` to a hard positive reading. Watch `N3`'s ring turn green as incompatible negative worlds vanish, while every node switches from `p+:...` probabilities to coherent `MAP:+1` or `MAP:-1` states pulled into consensus with the clamped sensor reading.",
      tryPrompt: "Switch the tree algorithm to global MAP decoding and pin Node 3 to a positive hard sensor reading so consensus propagates across the tree.",
      takeaway: "Max-product message passing identifies the global MAP configuration by replacing summations with maximizations.",
      whyExplanation: "You just combined Max-Product dynamic programming with hard evidence clamping. Swapping summations for maximizations in log-potential space changes the solver's objective from averaging all worlds to finding the single joint configuration that maximizes total log-score (`MAP Score`). Clamping `N3` to `+1` attaches a hard delta potential that eliminates every world with $s_3 = -1$, forcing strong positive coupling to propagate `+1` consensus outward through the tree.",
      presetPatch: { view: "bp", couplingJ: 0.8, clampNode3: -1, showMaxProduct: false },
      visibleControls: ["view", "couplingJ", "clampNode3", "showMaxProduct"],
      visibleLayers: ["tree", "map-states"],
      focusHandles: ["coupling-handle"],
      formalization: {
        label: "Max-product recurrence",
        formula: "m_{j \\to i}^{\\max}(s_i) = \\max_{s_j} \\left[ \\ln \\psi(s_i, s_j) + \\ln \\phi(s_j) + \\sum_{k \\neq i} m_{k \\to j}^{\\max}(s_j) \\right]",
        note: "Global MAP configuration.",
        citations: ["bishop2006prml"]
      },
      goal: {
        prompt: "Decode the global MAP configuration under a hard positive sensor observation pinned at Node 3.",
        hint: "Switch Algorithm to Max-Product and set Clamp Node 3 to Plus so N3 turns green and node labels switch to MAP states.",
        check: (sim: LabM5Sim) => sim.view === "bp" && sim.showMaxProduct && sim.clampNode3 === 1
      }
    }
  ],

  masteryQuiz: [
    {
      id: "q1",
      title: "What d-Separation Guarantees",
      question: "In a Directed Acyclic Graph (DAG) representing a robot's sensors and physical states, what does the graphical rule of d-separation tell you without running numerical integrals?",
      options: [
        "Whether two subsets of variables are guaranteed to be conditionally independent given a set of observed evidence nodes.",
        "The exact floating-point determinant of the Hessian matrix.",
        "How many gradient descent epochs are needed to train a neural network.",
        "The number of principal components required to compress sensor frames."
      ],
      correctIndex: 0,
      hint: "Think about how checking chains, forks, and colliders along paths predicts conditional independence.",
      explanation:
        "d-Separation inspects every path between two node sets across chain, fork, and collider motifs. If every path is blocked given the observed evidence nodes, the variables are guaranteed to be conditionally independent."
    },
    {
      id: "q2",
      title: "Explaining Away in a Collider",
      question: "Two independent causes (sprinkler `X` and rain `Y`) both point into wet pavement (`Z`), forming the collider $X \\to Z \\leftarrow Y$. Why does observing `Z` lift conditional mutual information $I(X; Y \\mid Z)$ above zero?",
      options: [
        "Because observing `Z` physically connects the sprinkler valve to the weather.",
        "Because observing `Z` deletes the prior probabilities $p(X)$ and $p(Y)$.",
        "Because conditioning on the shared effect couples competing causes via explaining away: confirming one cause reduces the posterior probability of the other.",
        "Because colliders always turn directed graphs into undirected trees."
      ],
      correctIndex: 2,
      hint: "Ask how learning the sprinkler ran changes your belief about rain once you already know the pavement is wet.",
      explanation:
        "Unobserved, `X` and `Y` are independent ($I(X; Y) = 0$). Once wet pavement `Z` is observed, Bayes' rule forces the two causes to compete to explain `Z`, creating negative conditional dependence and positive $I(X; Y \\mid Z)$."
    },
    {
      id: "q3",
      title: "Why Tree Belief Propagation Is Exact",
      question: "In the 5-node Ising tree, blue `BP` marginals match orange `Exact` brute-force marginals with near-zero error in only two message passes. Why does this guarantee break if we add an extra edge creating a closed cycle?",
      options: [
        "Because adding a cycle forces all node potentials $\\phi_i$ to equal zero.",
        "Because trees have zero loops so messages from disjoint subtrees never double-count evidence, whereas cycles recirculate beliefs around loops.",
        "Because the partition function $Z$ always equals `1` on trees and infinity on cycles.",
        "Because Max-Product only works on directed graphs."
      ],
      correctIndex: 1,
      hint: "Trace what happens to a message sent from node `A` if another path loops back around into `A`.",
      explanation:
        "In a loop-free tree, deleting any edge splits the graph into two completely disjoint subtrees, so incoming messages summarize strictly independent evidence. Cycles let a node's own belief loop back as false corroboration (loopy BP)."
    },
    {
      id: "q4",
      title: "Sum-Product Marginals vs. Max-Product MAP",
      question: "A robotic perception pipeline needs the single most probable joint configuration of all five coupled binary states rather than separate per-node averages. Which message-passing algorithm should it run and why?",
      options: [
        "Sum-Product, because summing over neighbors always finds the exact global maximum.",
        "Brute-force enumeration, because Max-Product cannot handle binary variables.",
        "Either algorithm, because Sum-Product and Max-Product always return identical answers on Ising trees.",
        "Max-Product, because replacing summations with maximizations in log-potential space decodes the exact global MAP assignment."
      ],
      correctIndex: 3,
      hint: "Contrast averaging over hidden neighbor states against maximizing total joint log-score.",
      explanation:
        "Sum-Product sums out neighboring states to compute per-node marginal probabilities `p(+1)`, whereas Max-Product replaces sums with max operations in log space to recover the highest-scoring global MAP state."
    },
    {
      id: "q5",
      title: "Clamping Hard Sensor Evidence",
      question: "In an Ising factor graph with strong positive coupling ($J > 0$), what happens mathematically when a sensor clamps node `N3` to state `+1`?",
      options: [
        "A hard delta potential assigns weight zero to $s_3 = -1$, filtering outgoing messages from `N3` so aligned `+1` states gain support across neighboring nodes.",
        "Node `N3` is deleted along with all incident edges so neighbors ignore the reading.",
        "The partition function $Z$ collapses strictly to zero for every coupling $J$.",
        "All pairwise edge potentials flip sign from $+J$ to $-J$."
      ],
      correctIndex: 0,
      hint: "Consider how multiplying `N3`'s local potential by an indicator $\\mathbb{I}[s_3 = +1]$ restricts sums and maximizations over $s_3$.",
      explanation:
        "Clamping attaches a hard delta indicator $\\delta(s_3, +1)$ that zeroes out every global world with $s_3 = -1$. Every message leaving `N3` now evaluates only at $s_3 = +1$, propagating the positive sensor reading across the tree."
    }
  ],

  diveDeeper: [
    {
      id: "dd-intro-1",
      slideId: "intro-1",
      title: "DAG Factorization and Local Conditional Probability Tables",
      category: "theory",
      markdown:
        "A general joint distribution over $K$ binary variables requires $2^K - 1$ independent parameters. A Directed Acyclic Graph compresses that exponential table into $\\prod_{i=1}^K p(x_i \\mid \\mathrm{pa}(x_i))$, where each node needs only $2^{|\\mathrm{pa}(x_i)|}$ entries. Acyclicity guarantees a valid topological ordering so normalizing constants multiply cleanly to `1` without needing a global partition function $Z$.",
      formula: "p(x_1, \\dots, x_K) = \\prod_{i=1}^K p\\!\\left(x_i \\mid \\mathrm{pa}(x_i)\\right)",
      citations: ["bishop2006prml"]
    },
    {
      id: "dd-intro-2",
      slideId: "intro-2",
      title: "Complete d-Separation Criterion and Descendants of Colliders",
      category: "theory",
      markdown:
        "A path between $X$ and $Y$ is blocked by observed evidence set $\\mathcal{E}$ if it contains either (a) a chain or fork node $Z \\in \\mathcal{E}$, or (b) a collider node $Z$ such that neither $Z$ nor any of its descendants lies in $\\mathcal{E}$. Observing a *child* of a collider (such as muddy footprints caused by wet pavement) still provides partial evidence about the collider and therefore still opens the explaining-away path between its parents.",
      formula: "X \\perp\\!\\!\\!\\perp Y \\mid \\mathcal{E} \\iff \\text{every path from } X \\text{ to } Y \\text{ is blocked by } \\mathcal{E}",
      citations: ["bishop2006prml", "lippe2022citris"]
    },
    {
      id: "dd-intro-3",
      slideId: "intro-3",
      title: "Hammersley-Clifford Theorem and Pairwise Ising Gibbs Distributions",
      category: "theory",
      markdown:
        "The Hammersley-Clifford theorem proves that any strictly positive distribution obeying the Markov properties of an undirected graph factorizes over its maximal cliques as $p(s) = Z^{-1}\\prod_c \\psi_c(s_c)$. On a tree, the maximal cliques are just individual nodes and edges, yielding the pairwise Ising Boltzmann form $p(s) = Z^{-1}\\prod_i \\phi_i(s_i)\\prod_{(i,j)\\in E} \\exp(J s_i s_j)$ whose normalizing constant $Z$ can be computed exactly in linear time.",
      formula: "p(s) = \\frac{1}{Z}\\prod_{i} \\phi_i(s_i)\\prod_{(i,j)\\in E} \\exp\\!\\left(J s_i s_j\\right), \\quad Z = \\sum_{s \\in \\{-1,+1\\}^N} \\tilde{p}(s)",
      citations: ["bishop2006prml", "boykov2001graphcuts"]
    },
    {
      id: "dd-intro-4",
      slideId: "intro-4",
      title: "Why Marginal Modes Can Disagree With the Joint MAP Configuration",
      category: "theory",
      markdown:
        "Selecting the individually most probable state $\\hat{s}_i = \\arg\\max_{s_i} p(s_i)$ from Sum-Product marginals minimizes expected Hamming error (wrong nodes), whereas Max-Product finds $\\arg\\max_s p(s)$, minimizing 0-1 whole-configuration error. When strong couplings or asymmetric local biases create skewed joint mass, the stitched marginal modes can occasionally land on a lower-probability (or even zero-probability) joint state, making Max-Product essential for coherent global decoding.",
      formula: "\\hat{s}_{\\text{MAP}} = \\arg\\max_{s} \\left[\\sum_i \\ln \\phi_i(s_i) + \\sum_{(i,j)\\in E} J s_i s_j\\right]",
      citations: ["bishop2006prml"]
    },
    {
      id: "dd-intro-5",
      slideId: "intro-5",
      title: "Gaussian Factor Graphs, Sparse Cholesky, and Robot SLAM",
      category: "systems",
      markdown:
        "In continuous robotics estimation, factor graphs replace discrete binary spins with continuous pose and landmark vectors linked by Gaussian nonlinear least-squares factors $\\exp(-\\frac{1}{2}\\|h_k(x) - z_k\\|_{\\Sigma_k}^2)$. Linearizing around the current trajectory produces a sparse precision matrix $\\Lambda = J^\\top \\Sigma^{-1} J$ ([Lab M.2](#lab=gaussian-precision-exponential-family)), where variable elimination along a Bayes tree performs exact Gaussian belief propagation in real-time SLAM ([Lab 4.5](#lab=ekf-factor-graph-slam)).",
      formula: "x^* = \\arg\\min_x \\sum_k \\left\\|h_k(x) - z_k\\right\\|_{\\Sigma_k}^2",
      citations: ["dellaert2017fg", "barfoot2017"]
    },
    {
      id: "dd-step-1",
      slideId: "step-1",
      title: "Collider Selection Bias (Berkson's Paradox) in ML Datasets",
      category: "architecture",
      markdown:
        "Explaining away is not merely a toy probability puzzle: it is the root cause of **collider selection bias** (Berkson's paradox) in real datasets. Whenever you filter training logs by a common downstream outcome $Z$ (for instance, keeping only episodes where a robot triggered a safety stop caused by either slick floors $X$ or sensor glare $Y$), you condition on a collider and create a spurious negative correlation between $X$ and $Y$ that does not exist in deployment.",
      formula: "p(X, Y \\mid Z = 1) = \\frac{p(X)p(Y)p(Z=1 \\mid X, Y)}{\\sum_{x,y} p(x)p(y)p(Z=1 \\mid x, y)} \\neq p(X)p(Y)",
      citations: ["bishop2006prml", "lippe2022citris"]
    },
    {
      id: "dd-step-2",
      slideId: "step-2",
      title: "Markov Blankets and Minimal Screening Sets in Arbitrary DAGs",
      category: "theory",
      markdown:
        "In a chain or fork, observing the single middle node $Z$ screens off $X$ from $Y$. In a general DAG with many layers, the minimal set of nodes that d-separates a target node $X$ from the rest of the entire graph is its **Markov blanket**: its parents, its children, and the other parents of its children (**co-parents**). Including co-parents is strictly necessary because observing a child opens collider paths to those co-parents via explaining away.",
      formula: "X \\perp\\!\\!\\!\\perp \\mathcal{V} \\setminus (\\{X\\} \\cup \\mathrm{MB}(X)) \\mid \\mathrm{MB}(X)",
      citations: ["bishop2006prml"]
    },
    {
      id: "dd-bridge-factor-graphs",
      slideId: "bridge-factor-graphs",
      title: "Bipartite Factor Graphs Unify Directed DAGs and Undirected MRFs",
      category: "architecture",
      markdown:
        "Directed graphs (DAGs) represent causal factorizations cleanly, whereas undirected Markov Random Fields (MRFs) represent symmetric physical couplings cleanly, yet neither representation alone shows every local factor explicitly. A **bipartite factor graph** places variable nodes on one side and explicit factor nodes $f_a(x_a)$ on the other, allowing one single sum-product or max-product message-passing engine to run unchanged on Bayesian networks, Ising grids, HMMs, and SLAM pose graphs.",
      formula: "p(x) = \\frac{1}{Z}\\prod_{a} f_a(x_a), \\quad \\mu_{x \\to f}(x) = \\prod_{h \\in \\mathcal{N}(x)\\setminus f} \\mu_{h \\to x}(x)",
      citations: ["bishop2006prml", "dellaert2017fg"]
    },
    {
      id: "dd-bridge-tree-messages",
      slideId: "bridge-tree-messages",
      title: "Distributive Law: Turning Exponential Sums Into Linear Tree Sweeps",
      category: "theory",
      markdown:
        "The mathematical engine behind tree belief propagation is the elementary distributive law $ab + ac = a(b + c)$. Instead of summing $\\sum_{s_1, \\dots, s_N}$ across all $K^N$ states, tree message passing pushes each local sum inside as far as possible along the leaves-to-root order, reducing complexity from $\\mathcal{O}(K^N)$ to $\\mathcal{O}(N K^2)$ for $N$ nodes with $K$ states each. Storing both upward and downward messages computes all $N$ node marginals simultaneously in just two linear sweeps.",
      formula: "b_i(s_i) \\propto \\phi_i(s_i) \\prod_{j \\in \\mathcal{N}(i)} m_{j \\to i}(s_i), \\quad \\text{cost} = \\mathcal{O}(N K^2)",
      citations: ["bishop2006prml"]
    },
    {
      id: "dd-step-3",
      slideId: "step-3",
      title: "Loopy Belief Propagation, Bethe Free Energy, and Junction Trees",
      category: "systems",
      markdown:
        "On graphs with closed loops (such as 2D image segmentation grids in [Lab V.2](#lab=potts-mask-sam-temporal-memory)), exact inference requires clustering cycles into cliques via the **Junction Tree** algorithm, whose cost grows exponentially in graph treewidth. Alternatively, running local sum-product updates anyway (**loopy belief propagation**) often converges accurately in practice and corresponds to finding stationary points of the variational **Bethe free energy** approximation.",
      formula: "F_{\\text{Bethe}} = \\sum_a \\mathbb{E}_{b_a}[-\\ln f_a] - \\sum_a H[b_a] + \\sum_i (d_i - 1) H[b_i]",
      citations: ["bishop2006prml", "boykov2001graphcuts"]
    },
    {
      id: "dd-step-4",
      slideId: "step-4",
      title: "Log-Domain Stability, Backtracking, and Viterbi Equivalence",
      category: "systems",
      markdown:
        "Multiplying hundreds of probabilities along long trees or chains quickly underflows IEEE-754 floating-point numbers to zero. Implementing Max-Product in **log-potential space** converts products into additions and turns message updates into max-sum dynamic programming, completely preventing underflow while directly tracking `MAP Score`. Recording the maximizing argmax pointer at every edge during the root sweep enables exact backtracking of the global MAP state, specializing to the Viterbi algorithm on HMM chains ([Lab R.1](#lab=hmm-forward-backward-kalman-rts)).",
      formula: "\\mu_{j \\to i}^{\\max}(s_i) = \\max_{s_j}\\!\\left[J s_i s_j + \\ln\\phi_j(s_j) + \\sum_{k \\in \\mathcal{N}(j)\\setminus i} \\mu_{k \\to j}^{\\max}(s_j)\\right]",
      citations: ["bishop2006prml"]
    }
  ],

  Inspector: LabM5Inspector
};
