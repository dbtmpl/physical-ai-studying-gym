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
      title: "Probabilistic Reasoning under Uncertainty",
      body: "Imagine a rover spotting wet pavement ($Z$) and wondering whether a sprinkler ($X$) or rain ($Y$) caused it. A **Directed Acyclic Graph (DAG)** draws uncertain variables as circles connected by direct cause-to-effect arrows with zero closed loops (acyclic). On the left panel, each node displays `X`, `Z`, or `Y` with its probability `p=...`; observing `Z` adds a green-and-orange double ring. On the right, **Mutual Information** $I(X; Y)$ measures how strongly learning `X` reduces uncertainty about `Y`, comparing the blue `Uncond` bar against orange `Cond Z` (shown as `Unobs` while `Z` is free).",
      callout: "On the left, observing middle node `Z` adds a green-and-orange double ring; on the right, orange `Cond Z` tracks $I(X; Y \\mid Z)$.",
      presetPatch: { view: "dsep", motif: "collider", observeMid: true }
    },
    {
      id: "intro-2",
      kicker: "Directed Acyclic Graphs",
      title: "Chains, Forks, and Colliders",
      body: "A DAG compresses a full joint probability into local terms, $\\prod_i p(x_i \\mid \\mathrm{pa}(x_i))$, where **parents** $\\mathrm{pa}(x_i)$ are nodes with arrows pointing directly into $x_i$. The graphical rule **d-separation** (directional separation) predicts when influence flows between `X` and `Y` across three motifs. In a **Chain** ($X \\to Z \\to Y$) or **Fork** ($X \\leftarrow Z \\to Y$), observing `Z` blocks the path so $I(X; Y \\mid Z) = 0$. In a **Collider** ($X \\to Z \\leftarrow Y$), the opposite happens: unobserved `Z` keeps causes independent, while observing `Z` opens the path via **explaining away** ([Lab G.5](#lab=causal-scm-interventions-citris)).",
      callout: "Observing `Z` blocks Chains and Forks ($I(X; Y \\mid Z) = 0$) but opens Colliders by coupling competing causes (**explaining away**).",
      presetPatch: { view: "dsep", motif: "chain", observeMid: false }
    },
    {
      id: "intro-3",
      kicker: "Exact Inference in Trees",
      title: "Factor Graphs and Message Passing",
      body: "Listing all states for 5 binary variables takes $2^5 = 32$ terms, while 100 robot poses explode to $2^{100} \\approx 10^{30}$ worlds. An undirected **tree factor graph** (zero closed loops) assigns binary spins $s_i \\in \\{-1, +1\\}$ local **node potentials** $\\phi_i(s_i)$ and pairwise **edge potentials** $\\psi_{ij}(s_i, s_j) = \\exp(J s_i s_j)$. Positive **coupling strength** $J$ rewards agreement, negative $J$ rewards opposite signs, and the **partition function** $Z$ (`Log Z` in HUD) normalizes the sum. Two **sum-product message passing** passes (leaves-to-root, root-to-leaves) make blue `BP` bars match orange `Exact` brute-force bars.",
      callout: "Trees have no loops, so two passes of local sum-product messages reproduce exact brute-force marginals (`Max Err` near zero).",
      presetPatch: { view: "bp", couplingJ: 0.5, clampNode3: -1 }
    },
    {
      id: "intro-4",
      kicker: "Sum-Product vs Max-Product",
      title: "Marginals and Maximum A Posteriori",
      body: "Graphical inference answers two distinct questions about uncertain states. **Sum-Product** message passing averages over all possible neighbor configurations to report each node's **marginal probability** `p(+1)`, which is ideal for gauging per-node risk. By contrast, **Max-Product** replaces sums with maximizations in log-potential space, recovering the single best joint configuration across the entire network, known as the **Maximum A Posteriori (MAP)** assignment. On the left tree, node labels flip from `p+:...` probabilities to `MAP:+1` or `MAP:-1` states showing the highest-scoring global world.",
      callout: "Sum-Product averages over neighbors to give per-node marginals `p(+1)`; Max-Product maximizes to find one global MAP assignment (`MAP:+1` / `MAP:-1`).",
      presetPatch: { view: "bp", couplingJ: 0.8, showMaxProduct: true }
    },
    {
      id: "intro-5",
      kicker: "Physical AI Applications",
      title: "Factor Graphs in Robotics and SLAM",
      body: "Real robots constantly receive hard sensor readings that pin down specific variables. **Clamping** evidence at node `N3` attaches a hard delta potential that assigns weight zero to incompatible states, turning `N3`'s ring green and filtering every message flowing past it. This exact local-update principle scales from chain filtering and smoothing in [Lab R.1](#lab=hmm-forward-backward-kalman-rts) to full **Simultaneous Localization and Mapping (SLAM)** pose graphs in [Lab 4.5](#lab=ekf-factor-graph-slam). Information-theoretic scores like KL divergence and mutual information in [Lab M.1](#lab=bayes-decision-kl-divergence) complete the toolkit.",
      callout: "Clamping `N3` applies a hard delta potential (green border) that zeroes incompatible states and propagates sensor evidence across the tree.",
      presetPatch: { view: "bp", couplingJ: 0.2, clampNode3: 0 }
    }
  ],

  steps: [
    {
      id: "step-1",
      title: "Explore 3-Node d-Separation Motifs",
      body: "Start with the unobserved chain ($X \\to Z \\to Y$) on the left and notice that active links are drawn in blue while `Uncond` shows positive mutual information on the right. Switch the DAG Motif selector to **Collider** ($X \\to Z \\leftarrow Y$) to model sprinkler (`X`) and rain (`Y`) feeding wet pavement (`Z`), then set Observe Mid to **Observed**. Watch `Z` gain a green-and-orange double ring while the edges turn active blue and the orange `Cond Z` bar rises above zero. Two independent causes suddenly become coupled once their shared effect is observed, echoing causal conditioning in [Lab G.5](#lab=causal-scm-interventions-citris).",
      tryPrompt: "Select the collider motif and observe the middle node.",
      takeaway: "Observing a collider opens active paths between independent causes, inducing strong correlations.",
      whyExplanation: "Unobserved, `X` and `Y` multiply as independent priors inside $p(X, Z, Y) = p(X)p(Y)p(Z \\mid X, Y)$, so $I(X; Y) = 0$. Conditioning on wet pavement `Z` applies Bayes' rule across competing explanations: learning the sprinkler ran lowers the probability of rain, producing a strictly positive conditional mutual information bar (`Cond Z`).",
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
        question: "What happens to the path between two independent parents in a collider when the common child is observed?",
        options: [
          "The path remains blocked",
          "The path becomes active, inducing dependence (explaining away)",
          "The graph becomes cyclic",
          "All nodes become independent"
        ],
        correctIndex: 1,
        hint: "Observe the common child node Z in the collider motif.",
        explanation: "Observing a collider opens the path between its parents, creating explaining away."
      },
      goal: {
        prompt: "Select the collider motif and observe the middle node.",
        check: (sim: LabM5Sim) => sim.view === "dsep" && sim.motif === "collider" && sim.observeMid
      }
    },
    {
      id: "step-2",
      title: "Compare Unconditional vs Conditional Independence",
      body: "You now start on an unobserved **Fork** ($X \\leftarrow Z \\to Y$), where common cause `Z` drives both `X` and `Y` so `Uncond` is positive. Switch DAG Motif to **Chain** ($X \\to Z \\to Y$), then flip Observe Mid to **Observed** to fix the middle variable `Z`. Watch both directed arrows fade to muted gray while the orange `Cond Z` bar collapses to `0.000`, proving that endpoints are screened off. Drag the Edge Strength handle left and right to verify that stronger links raise `Uncond` while `Cond Z` stays locked at zero, connecting to KL mutual information in [Lab M.1](#lab=bayes-decision-kl-divergence).",
      tryPrompt: "Switch to the chain motif and observe the middle node.",
      takeaway: "Conditioning on an intermediate node in a Markov chain blocks all information transmission between endpoints.",
      whyExplanation: "In a Markov chain, every influence from past state `X` must flow through present state `Z` before reaching future state `Y`. Factorizing $p(X, Y \\mid Z) = p(X \\mid Z)p(Y \\mid Z)$ forces exact conditional independence, canceling the log-ratio inside $I(X; Y \\mid Z)$ so the conditional metric remains identically zero for any edge strength.",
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
        question: "Why does observing the middle node in a Markov chain block mutual information between endpoints?",
        options: [
          "Because the graph disconnects physically",
          "Because all information from the past must pass through the present state to reach the future",
          "Because variance becomes infinite",
          "Because priors cancel out exactly"
        ],
        correctIndex: 1,
        hint: "Present state intercepts past and future.",
        explanation: "In a Markov chain, the present state fully intercepts causal influence between past and future."
      },
      goal: {
        prompt: "Select the chain motif and observe the middle node.",
        check: (sim: LabM5Sim) => sim.view === "dsep" && sim.motif === "chain" && sim.observeMid
      }
    },
    {
      id: "step-3",
      title: "Run Tree Belief Propagation (Sum-Product)",
      body: "Look at the left **5-Node Ising Tree** panel (`N0` to `N4`, currently starting at weak coupling $J = 0.20$) and the right `p(+1) Marginals` chart comparing blue `BP` bars against orange `Exact` brute-force bars. Each node shows its marginal probability `p+:...` of taking spin $+1$ under local biases plus neighbor coupling. Drag the Coupling J handle (or move the slider) upward near $0.80$ to reward agreement strongly across all four tree edges. Watch `Log Z` rise in the HUD and notice that every blue `BP` bar tracks its paired orange `Exact` bar with `Max Err` near zero, just like the chain recursions in [Lab R.1](#lab=hmm-forward-backward-kalman-rts).",
      tryPrompt: "Switch to Belief Prop view and set coupling J near 0.80.",
      takeaway: "Exact marginal beliefs on trees are computed efficiently via recursive sum-product message passing.",
      whyExplanation: "Raising $J$ amplifies the Boltzmann agreement factor $\\exp(J s_i s_j)$ on every edge, concentrating probability mass onto aligned global assignments and pushing normalizing `Log Z` upward. Because a tree contains zero closed cycles, incoming messages from disjoint subtrees never double-count evidence, guaranteeing exact equality between two-pass recursions and $2^5$-state enumeration.",
      presetPatch: { view: "bp", couplingJ: 0.2, clampNode3: -1, showMaxProduct: false },
      bridgePages: [
        {
          id: "bridge-factor-graphs",
          kicker: "From DAGs to Factor Graphs",
          title: "Unifying Directed and Undirected Interactions",
          body: "In the first two steps, d-separation answered a structural yes-or-no question: does observing `Z` allow influence to flow between `X` and `Y` in a 3-node DAG? Now we move to quantitative inference: given a larger network with local biases and pairwise preferences, how do we compute exact posterior probabilities without checking every world? We represent the model as an undirected **Ising tree** factor graph (a loop-free pairwise spin model from statistical physics) with binary spins $s_i \\in \\{-1, +1\\}$, node potentials $\\phi_i(s_i)$, and edge potentials $\\psi_{ij}(s_i, s_j) = \\exp(J s_i s_j)$. Here we start at coupling $J = 0.00$, so all five nodes act independently.",
          callout: "Factor graphs express joint probabilities as products of local node and edge potentials.",
          presetPatch: { view: "bp", couplingJ: 0.0, clampNode3: -1, showMaxProduct: false }
        },
        {
          id: "bridge-tree-messages",
          kicker: "Local Message Passing",
          title: "Replacing Exponential Search with Tree Recursions",
          body: "With coupling raised to $J = 0.50$, neighbors now pull one another toward matching signs whenever `J > 0`. Checking all $2^5 = 32$ states by brute force is still feasible for five nodes, yet adding just 95 more variables makes exhaustive enumeration physically impossible ($2^{100}$ states). Instead, **sum-product message passing** exploits the tree's lack of loops: leaves send compact two-number summaries upward to the root, then the root sends summaries back downward to every leaf. This two-pass schedule directly generalizes the forward-backward chain smoother in [Lab R.1](#lab=hmm-forward-backward-kalman-rts).",
          callout: "Two passes of local edge messages recover exact marginals on any tree.",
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
        prompt: "Switch to Belief Prop view and set coupling J near 0.80.",
        check: (sim: LabM5Sim) => sim.view === "bp" && Math.abs(sim.couplingJ - 0.8) < 0.15
      }
    },
    {
      id: "step-4",
      title: "Evaluate Max-Product MAP and Clamping",
      body: "You now have exact sum-product marginals at strong coupling ($J = 0.80$), where nodes display `p+:...` averages over all 32 worlds. Now switch **Algorithm** from Sum-Product to **Max-Product** to search for the single highest-scoring global state, and set **Clamp Node 3** to **Plus** (`+1`). Notice `N3` turn green on the left tree as the hard sensor reading pins its state, while every node label switches from probabilities to **MAP** spins (`MAP:+1` or `MAP:-1`). Compare how clamping `N3` pulls neighboring nodes in the joint MAP assignment into consensus with the observed evidence.",
      tryPrompt: "Enable Max-Product mode and clamp Node 3 to Plus (+1).",
      takeaway: "Max-product message passing identifies the global MAP configuration by replacing summations with maximizations.",
      whyExplanation: "Replacing summations with maximizations in log-potential space transforms marginalization into dynamic programming over total log-score (`MAP Score`). Clamping `N3` imposes a hard delta potential that eliminates all worlds with $s_3 = -1$, so Max-Product discards incompatible branches and propagates the highest-scoring aligned assignment across the remaining tree.",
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
        prompt: "Enable Max-Product mode and clamp Node 3 to Plus (+1).",
        check: (sim: LabM5Sim) => sim.view === "bp" && sim.showMaxProduct && sim.clampNode3 === 1
      }
    }
  ],

  masteryQuiz: [
    {
      id: "q1",
      title: "d-Separation",
      question: "In a directed acyclic graph, what does d-separation determine?",
      options: [
        "Whether two variables are conditionally independent given observed evidence",
        "The exact runtime complexity of matrix inversion",
        "The number of latent dimensions required in PCA",
        "The gradient descent learning rate"
      ],
      correctIndex: 0,
      hint: "Think about conditional independence paths across graph topologies.",
      explanation: "d-Separation provides a graphical criterion to determine conditional independence in DAGs."
    },
    {
      id: "q2",
      title: "Explaining Away",
      question: "What is explaining away in a collider structure ($X \\to Z \\leftarrow Y$)?",
      options: [
        "Dropping features that have zero variance",
        "Eliminating redundant nodes via message pruning",
        "Observing a common effect Z makes alternative unobserved causes X and Y conditionally dependent",
        "Converting a directed graph into an undirected tree"
      ],
      correctIndex: 2,
      hint: "Observe the common child node to couple parents.",
      explanation: "Observing a common effect activates the path between competing causes."
    },
    {
      id: "q3",
      title: "Tree Efficiency",
      question: "Why is exact belief propagation efficient on tree-structured graphs?",
      options: [
        "Because cycles allow infinite message recirculation",
        "Because trees lack loops, preventing loopy propagation artifacts and enabling exact two-pass updates",
        "Because unary potentials become zero",
        "Because partition functions are always equal to 1"
      ],
      correctIndex: 1,
      hint: "Absence of loops in tree topologies.",
      explanation: "Trees have no loops, so local message passing computes exact marginals without global search."
    },
    {
      id: "q4",
      title: "Sum-Product vs Max-Product",
      question: "What is the primary difference between sum-product and max-product message passing?",
      options: [
        "Sum-product only works on continuous Gaussian variables",
        "Max-product requires brute force search over all exponential states",
        "There is no mathematical difference",
        "Sum-product computes marginal probabilities, whereas max-product computes the global MAP configuration"
      ],
      correctIndex: 3,
      hint: "Compare summing out hidden states versus maximizing over them.",
      explanation: "Sum-product evaluates marginals by summing out variables, while max-product maximizes to find MAP."
    },
    {
      id: "q5",
      title: "Clamping Evidence",
      question: "How does clamping an evidence node affect belief propagation?",
      options: [
        "It fixes the node's state via a delta potential, filtering incoming and outgoing messages",
        "It deletes all incoming edges from the graph",
        "It resets the partition function Z to zero",
        "It converts the factor graph into a directed neural network"
      ],
      correctIndex: 0,
      hint: "Hard state constraint fixing potential.",
      explanation: "Clamping fixes a node's state, acting as a hard delta potential that filters incoming messages."
    }
  ],

  diveDeeper: [
    {
      id: "dive-1",
      title: "Bishop PRML Chapter 8: Graphical Models",
      category: "theory",
      markdown: "Bishop's Chapter 8 establishes the equivalence between probabilistic factorization and conditional independence graphs. The factor graph formulation unifies directed and undirected models under a common message-passing framework, connecting information flow to KL divergence in [Lab M.1](#lab=bayes-decision-kl-divergence) and causal interventions in [Lab G.5](#lab=causal-scm-interventions-citris).",
      citations: ["bishop2006prml"]
    },
    {
      id: "dive-2",
      title: "Loopy Belief Propagation and Junction Trees",
      category: "theory",
      markdown: "When graphs contain loops, direct sum-product passing is no longer exact but often yields accurate empirical approximations (loopy belief propagation). For guaranteed exactness on arbitrary graphs, the junction tree algorithm clusters cycles into cliques before running tree message passing."
    },
    {
      id: "dive-3",
      title: "Factor Graphs in Robotics SLAM",
      category: "systems",
      markdown: "Robotics mapping and state estimation frame trajectory optimization as nonlinear least squares over factor graphs, extending the sequential filtering and smoothing recursions of [Lab R.1](#lab=hmm-forward-backward-kalman-rts) to full pose-graph SLAM solved via sparse Cholesky factorization."
    }
  ],

  Inspector: LabM5Inspector
};
