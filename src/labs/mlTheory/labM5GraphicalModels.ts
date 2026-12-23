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
  const motif: "chain" | "fork" | "collider" = motifRaw === "fork" || motifRaw === "collider" ? motifRaw : "chain";
  const observeMid = params.observeMid === true || params.observeMid === "true";
  const pRoot = clamp(Number(params.pRoot ?? 0.5), 0.1, 0.9);
  const strength = clamp(Number(params.strength ?? 0.85), 0.55, 0.95);
  const couplingJ = clamp(Number(params.couplingJ ?? 0.5), -1.2, 1.5);
  const clampRaw = Number(params.clampNode3 ?? -1);
  const clampNode3: -1 | 0 | 1 = clampRaw === 0 ? 0 : clampRaw === 1 ? 1 : -1;
  const showMaxProduct = Boolean(params.showMaxProduct ?? false);
  const layerRaw = String(params.activeLayer ?? "all");
  const activeLayer: "all" | "messages" | "beliefs" | "map" = layerRaw === "messages" || layerRaw === "beliefs" || layerRaw === "map" ? layerRaw : "all";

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

const LabM5Inspector: React.FC<LabInspectorProps<LabM5Sim>> = ({ sim, params, setParam }) => {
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
          React.createElement("span", { style: { color: PALETTE.sub } }, "Observe Mid Node"),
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
          React.createElement("div", { style: { display: "flex", justifyContent: "space-between", color: PALETTE.sub, marginBottom: "2px" } },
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
          React.createElement("div", { style: { display: "flex", justifyContent: "space-between", color: PALETTE.sub, marginBottom: "2px" } },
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
          React.createElement("label", { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } }, `Clamp Node 3: ${p.clampNode3 === -1 ? "Free" : p.clampNode3 === 0 ? "Minus" : "Plus"}`),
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

  stepSim(sim: LabM5Sim, dt: number, params: LabParams, time: number): void {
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
    if (state.sim.view === "dsep") {
      const cx = panels.left.x + panels.left.w * 0.5;
      const cy = panels.left.y + panels.left.h * 0.5;
      return [
        {
          id: "strength-handle",
          x: cx + (state.sim.strength - 0.75) * 200,
          y: cy + 40,
          radius: 12,
          label: `Strength ${state.sim.strength.toFixed(2)}`
        }
      ];
    } else {
      const cx = panels.left.x + panels.left.w * 0.5;
      const cy = panels.left.y + panels.left.h * 0.5;
      return [
        {
          id: "coupling-handle",
          x: cx + state.sim.couplingJ * 80,
          y: cy + 60,
          radius: 12,
          label: `Coupling J ${state.sim.couplingJ.toFixed(2)}`
        }
      ];
    }
  },

  onDrag(handleId: string, ctx: PointerCtx, sim: LabM5Sim): void {
    if (handleId === "strength-handle") {
      sim.strength = clamp(sim.strength + ctx.dx * 0.002, 0.55, 0.95);
    } else if (handleId === "coupling-handle") {
      sim.couplingJ = clamp(sim.couplingJ + ctx.dx * 0.005, -1.2, 1.5);
    }
  },

  getHud(sim: LabM5Sim, params: LabParams, stepIndex: number, time: number): HudMetric[] {
    const p = toSimParams(params);
    if (p.view === "dsep") {
      const dsep = computeDSeparation({ motif: p.motif, observeMid: p.observeMid, strength: p.strength });
      return [
        { label: "Motif", value: p.motif.toUpperCase() },
        { label: "Active MI", value: dsep.activeMi.toFixed(3) },
        { label: "p(A)", value: dsep.pA.toFixed(2) },
        { label: "Mid State", value: p.observeMid ? "Obs" : "Free" }
      ];
    } else {
      const bp = computeTreeBeliefPropagation({ couplingJ: p.couplingJ, clampNode3: p.clampNode3 });
      return [
        { label: "Log Z", value: bp.logZ.toFixed(2) },
        { label: "Max Err", value: bp.maxBeliefError.toExponential(1) },
        { label: "MAP Score", value: bp.mapLogScore.toFixed(2) },
        { label: "Clamp 3", value: p.clampNode3 === -1 ? "Free" : String(p.clampNode3) }
      ];
    }
  },

  draw(ctx: CanvasRenderingContext2D, safe: SafeRect, state: LabRenderState<LabM5Sim>): void {
    ctx.clearRect(safe.x, safe.y, safe.w, safe.h);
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
      sim.view === "dsep" ? "Mutual Information & Explaining Away" : "Sum-Product Beliefs vs Brute Force",
      undefined,
      PALETTE.orange
    );

    if (sim.view === "dsep") {
      const dsep = computeDSeparation({ motif: sim.motif, observeMid: sim.observeMid, strength: sim.strength });

      const dagCx = left.x + left.w * 0.5;
      const isShort = left.h < 165;
      const dagCy = left.y + (isShort ? (left.h - 24) * 0.5 : left.h * 0.43);
      const r = isShort ? 19 : 26;
      const dx = Math.min(isShort ? 70 : 88, Math.max(48, (left.w - r * 2 - 20) * 0.42));
      const dy = isShort ? 21 : 38;

      let posA = { x: dagCx - dx, y: dagCy + dy };
      let posB = { x: dagCx, y: dagCy - dy };
      let posC = { x: dagCx + dx, y: dagCy + dy };

      if (sim.motif === "chain") {
        posA = { x: dagCx - dx, y: dagCy };
        posB = { x: dagCx, y: dagCy };
        posC = { x: dagCx + dx, y: dagCy };
      } else if (sim.motif === "fork") {
        posA = { x: dagCx - dx, y: dagCy + dy };
        posB = { x: dagCx, y: dagCy - dy };
        posC = { x: dagCx + dx, y: dagCy + dy };
      } else {
        posA = { x: dagCx - dx, y: dagCy - dy };
        posB = { x: dagCx + dx, y: dagCy - dy };
        posC = { x: dagCx, y: dagCy + dy };
      }

      const drawArrow = (x1: number, y1: number, x2: number, y2: number, active: boolean) => {
        ctx.strokeStyle = active ? PALETTE.blue : PALETTE.line;
        ctx.lineWidth = active ? 3 : 2;
        ctx.beginPath();
        ctx.moveTo(x1, y1);
        ctx.lineTo(x2, y2);
        ctx.stroke();
      };

      if (sim.motif === "chain") {
        drawArrow(posA.x + r, posA.y, posB.x - r, posB.y, !sim.observeMid);
        drawArrow(posB.x + r, posB.y, posC.x - r, posC.y, !sim.observeMid);
      } else if (sim.motif === "fork") {
        drawArrow(posB.x, posB.y + r, posA.x, posA.y - r, !sim.observeMid);
        drawArrow(posB.x, posB.y + r, posC.x, posC.y - r, !sim.observeMid);
      } else {
        drawArrow(posA.x, posA.y + r, posC.x, posC.y - r, sim.observeMid);
        drawArrow(posB.x, posB.y + r, posC.x, posC.y - r, sim.observeMid);
      }

      const drawNode = (pos: { x: number; y: number }, label: string, pVal: number, isMid: boolean) => {
        ctx.fillStyle = "#ffffff";
        ctx.strokeStyle = isMid && sim.observeMid ? PALETTE.green : PALETTE.ink;
        ctx.lineWidth = isMid && sim.observeMid ? 4 : 2;
        ctx.beginPath();
        ctx.arc(pos.x, pos.y, r, 0, 2 * Math.PI);
        ctx.fill();
        ctx.stroke();

        if (isMid && sim.observeMid) {
          ctx.strokeStyle = PALETTE.orange;
          ctx.lineWidth = 2;
          ctx.beginPath();
          ctx.arc(pos.x, pos.y, r + 4, 0, 2 * Math.PI);
          ctx.stroke();
        }

        ctx.fillStyle = PALETTE.ink;
        ctx.font = isShort ? "bold 11px sans-serif" : "bold 13px sans-serif";
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillText(label, pos.x, pos.y - (isShort ? 5 : 6));

        ctx.font = isShort ? "9px sans-serif" : "10px sans-serif";
        ctx.fillStyle = PALETTE.sub;
        ctx.fillText(`p=${pVal.toFixed(2)}`, pos.x, pos.y + (isShort ? 7 : 10));
      };

      drawNode(posA, "E1", dsep.pA, false);
      drawNode(posB, sim.motif === "collider" ? "E2" : "Mid", dsep.pB, sim.motif !== "collider");
      drawNode(posC, sim.motif === "collider" ? "C" : "E2", dsep.pC, sim.motif === "collider");

      ctx.fillStyle = PALETTE.ink;
      ctx.font = isShort ? "10px sans-serif" : "11px sans-serif";
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      if (isShort) {
        ctx.fillText(`Motif: ${sim.motif.toUpperCase()}  |  Obs: ${sim.observeMid ? "YES" : "NO"}`, left.x + left.w * 0.5, left.y + left.h - 8);
      } else {
        ctx.fillText(`Motif: ${sim.motif.toUpperCase()}`, left.x + left.w * 0.5, left.y + left.h - 26);
        ctx.fillText(`Obs: ${sim.observeMid ? "YES" : "NO"}`, left.x + left.w * 0.5, left.y + left.h - 12);
      }

      const padR = right.h < 130 ? 6 : 12;
      const chartX = right.x + padR;
      const chartY = right.y + (right.h < 130 ? 4 : 14);
      const chartW = Math.max(80, right.w - padR * 2);
      const chartH = Math.max(52, right.h - (right.h < 130 ? 10 : 28));

      ctx.fillStyle = "#f8fafc";
      ctx.fillRect(chartX, chartY, chartW, chartH);
      ctx.strokeStyle = PALETTE.line;
      ctx.strokeRect(chartX, chartY, chartW, chartH);

      ctx.fillStyle = PALETTE.ink;
      ctx.font = "bold 10px sans-serif";
      ctx.textAlign = "left";
      ctx.textBaseline = "top";
      ctx.fillText("Mutual Info", chartX + 8, chartY + 5);

      const barGap = 12;
      const barW = Math.max(28, Math.floor((chartW - 24 - barGap) / 2));
      const maxMi = 0.5;
      const labelY = chartY + chartH - 10;
      const barBaseY = labelY - 14;
      const valTopMinY = chartY + 22;
      const maxBarH = Math.max(8, barBaseY - valTopMinY - 10);

      const drawBar = (x: number, val: number, label: string, color: string) => {
        const h = clamp((val / maxMi) * maxBarH, 0, maxBarH);
        ctx.fillStyle = color;
        if (h > 0.5) {
          ctx.fillRect(x, barBaseY - h, barW, h);
          ctx.strokeStyle = PALETTE.ink;
          ctx.strokeRect(x, barBaseY - h, barW, h);
        }

        ctx.fillStyle = PALETTE.ink;
        ctx.font = "10px sans-serif";
        ctx.textAlign = "center";
        ctx.textBaseline = "bottom";
        const valY = Math.max(valTopMinY + 6, barBaseY - h - 2);
        ctx.fillText(val.toFixed(3), x + barW * 0.5, valY);
        ctx.textBaseline = "middle";
        ctx.fillText(label, x + barW * 0.5, labelY);
      };

      const startX = chartX + Math.max(8, (chartW - (barW * 2 + barGap)) * 0.5);
      drawBar(startX, dsep.miUncond, "Uncond", PALETTE.blue);
      drawBar(startX + barW + barGap, dsep.miCondMid, sim.observeMid ? "Cond" : "Unobs", PALETTE.orange);

    } else {
      const bp = computeTreeBeliefPropagation({ couplingJ: sim.couplingJ, clampNode3: sim.clampNode3 });

      const treeCx = left.x + left.w * 0.5;
      const isShortTree = left.h < 175;
      const rTree = isShortTree ? 16 : 24;
      const topY = left.y + rTree + (isShortTree ? 4 : 12);
      const botY = left.y + left.h - rTree - (isShortTree ? 18 : 30);
      const midY = (topY + botY) * 0.5;
      const xSpan = Math.min(isShortTree ? 72 : 96, Math.max(46, (left.w - rTree * 2 - 16) * 0.44));

      const nodePositions = [
        { x: treeCx, y: topY },
        { x: treeCx, y: midY },
        { x: treeCx - xSpan, y: topY },
        { x: treeCx - xSpan * 0.85, y: botY },
        { x: treeCx + xSpan * 0.85, y: botY }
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
        ctx.strokeStyle = PALETTE.line;
        ctx.lineWidth = 3;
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
        ctx.lineWidth = isClamped ? 3.5 : 2;
        ctx.beginPath();
        ctx.arc(pos.x, pos.y, rTree, 0, 2 * Math.PI);
        ctx.fill();
        ctx.stroke();

        ctx.fillStyle = PALETTE.ink;
        ctx.font = isShortTree ? "bold 10px sans-serif" : "bold 12px sans-serif";
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillText(`N${i}`, pos.x, pos.y - (isShortTree ? 4 : 6));

        ctx.font = isShortTree ? "8.5px sans-serif" : "10px sans-serif";
        ctx.fillStyle = PALETTE.sub;
        const valText = sim.showMaxProduct ? `MAP:${mapS > 0 ? "+" : ""}${mapS}` : `${isShortTree ? "" : "p+:"}${pPosVal.toFixed(2)}`;
        ctx.fillText(valText, pos.x, pos.y + (isShortTree ? 6 : 8));
      }

      ctx.fillStyle = PALETTE.ink;
      ctx.font = isShortTree ? "10px sans-serif" : "11px sans-serif";
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText(`J: ${sim.couplingJ.toFixed(2)} | Clamp: ${sim.clampNode3 === -1 ? "Free" : sim.clampNode3}`, left.x + left.w * 0.5, left.y + left.h - (isShortTree ? 8 : 16));

      const padR = right.h < 130 ? 6 : 12;
      const chartX = right.x + padR;
      const chartY = right.y + (right.h < 130 ? 4 : 14);
      const chartW = Math.max(80, right.w - padR * 2);
      const chartH = Math.max(52, right.h - (right.h < 130 ? 10 : 28));

      ctx.fillStyle = "#f8fafc";
      ctx.fillRect(chartX, chartY, chartW, chartH);
      ctx.strokeStyle = PALETTE.line;
      ctx.strokeRect(chartX, chartY, chartW, chartH);

      ctx.fillStyle = PALETTE.ink;
      ctx.font = "bold 10px sans-serif";
      ctx.textAlign = "left";
      ctx.textBaseline = "top";
      ctx.fillText("BP Beliefs vs Brute Force", chartX + 8, chartY + 5);

      const nCols = 5;
      const colW = (chartW - 16) / nCols;
      const labelY = chartY + chartH - 10;
      const barBaseY = labelY - 14;
      const maxBarH = Math.max(8, barBaseY - (chartY + 22));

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
    }
  },

  introPages: [
    {
      id: "intro-1",
      kicker: "Sprinkler and Rain Puzzle",
      title: "Probabilistic Reasoning under Uncertainty",
      body: "In physical AI systems, sensors are noisy and causal mechanisms intertwine. Graphical models provide a principled mathematical language to represent conditional independence and factorize joint distributions.\n\nConsider the classic sprinkler and rain puzzle: does seeing the grass wet make us suspect rain, or did the sprinkler turn on? When a common effect is observed, discovering one cause reduces the probability of alternative competing causes.",
      callout: "Explaining away couples competing causes when their common effect is observed.",
      presetPatch: { view: "dsep", motif: "collider", observeMid: true }
    },
    {
      id: "intro-2",
      kicker: "Directed Acyclic Graphs",
      title: "Chains, Forks, and Colliders",
      body: "DAGs factorize joint distributions into products of conditional distributions over parents. The flow of probabilistic influence between nodes depends entirely on graph topology and whether intermediate nodes are observed.\n\nIn a chain or fork, observing the middle node blocks the path, rendering endpoints conditionally independent. In a collider, unobserved colliders block paths, but observing the collider opens the path.",
      callout: "Graph topology dictates conditional independence and information flow.",
      presetPatch: { view: "dsep", motif: "chain", observeMid: false }
    },
    {
      id: "intro-3",
      kicker: "Exact Inference in Trees",
      title: "Factor Graphs and Message Passing",
      body: "Exact probabilistic inference in high-dimensional joint spaces quickly becomes intractable. However, for tree-structured graphs (such as kinematic chains or sparse sensor networks), local message-passing algorithms compute exact marginals and partition functions efficiently.\n\nThe sum-product algorithm accumulates incoming messages from neighboring subtrees to calculate exact posterior beliefs at every node.",
      callout: "Message passing computes exact marginals in trees without exponential search.",
      presetPatch: { view: "bp", couplingJ: 0.5, clampNode3: -1 }
    },
    {
      id: "intro-4",
      kicker: "Sum-Product vs Max-Product",
      title: "Marginals and Maximum A Posteriori",
      body: "While sum-product message passing computes exact marginal probabilities for every node, max-product message passing solves the global Maximum A Posteriori (MAP) configuration problem by replacing sums with maximization operations.\n\nBy clamping specific nodes or tuning coupling strengths, you can observe how local interactions propagate global consensus across the factor graph.",
      callout: "Max-product message passing solves global MAP configurations on trees.",
      presetPatch: { view: "bp", couplingJ: 0.8, showMaxProduct: true }
    },
    {
      id: "intro-5",
      kicker: "Physical AI Applications",
      title: "Factor Graphs in Robotics and SLAM",
      body: "Modern robotics state estimation and Simultaneous Localization and Mapping rely heavily on factor graphs, where measurement constraints and motion priors form sparse graphical models solved via sparse Cholesky factorization and belief propagation.\n\nMastering these foundational probabilistic structures allows you to design robust perception and sensor-fusion pipelines.",
      callout: "Factor graphs power modern robotics SLAM and state estimation.",
      presetPatch: { view: "bp", couplingJ: 0.2, clampNode3: 0 }
    }
  ],

  steps: [
    {
      id: "step-1",
      title: "Explore 3-Node d-Separation Motifs",
      body: "Select the collider motif and observe the middle node to activate explaining away. In physical AI systems, sensors are noisy and causal mechanisms intertwine. Graphical models provide a principled mathematical language to represent conditional independence and factorize joint distributions under uncertainty.",
      tryPrompt: "Select collider and observe mid node.",
      takeaway: "Observing a collider opens active paths between independent causes, inducing strong correlations.",
      whyExplanation: "When exploring directed acyclic graph motifs, the chain and fork structures exhibit conditional independence when the middle node is observed. In stark contrast, the collider motif (A -> C <- B) represents explaining away: unobserved colliders block information flow, but conditioning on the common effect C couples previously independent parents A and B.",
      visibleControls: ["view", "motif", "observeMid"],
      visibleLayers: ["dag", "mi-chart"],
      focusHandles: ["strength-handle"],
      formalization: {
        label: "Collider factorization",
        formula: "p(A,B,C) = p(A)p(B)p(C|A,B)",
        note: "Conditioning on C couples A and B.",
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
        hint: "Observe the common child node in the graph.",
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
      body: "Toggle the observe-mid switch on the chain motif to block information flow. In Markov chains and tree-structured DAGs, conditional independence properties dictate how information flows between nodes across the network graph topology without loss or ambiguity.",
      tryPrompt: "Switch to chain and observe middle node.",
      takeaway: "Conditioning on an intermediate node in a Markov chain blocks all information transmission between endpoints.",
      whyExplanation: "In Markov chains and tree-structured DAGs, the conditional independence property states that given the middle variable B, the future C is independent of the past A. Observing B intercepts all causal influence, dropping the conditional mutual information I(A; C | B) to zero while the unconditional mutual information remains positive.",
      visibleControls: ["view", "motif", "observeMid", "strength"],
      visibleLayers: ["dag", "mi-chart"],
      focusHandles: ["strength-handle"],
      formalization: {
        label: "Markov chain conditional independence",
        formula: "I(A; C | B) = 0",
        note: "B d-separates A and C.",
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
      body: "Switch to the Belief Propagation view and adjust the coupling J parameter. Tree-structured factor graphs permit exact inference without looping artifacts. By passing messages inward to roots and outward to leaves, the sum-product algorithm computes exact marginal probabilities.",
      tryPrompt: "Switch to BP view and set coupling J to 0.8.",
      takeaway: "Exact marginal beliefs on trees are computed efficiently via recursive sum-product message passing.",
      whyExplanation: "Tree-structured factor graphs permit exact inference without looping artifacts. By passing messages inward to roots and outward to leaves, the sum-product algorithm computes exact marginal probabilities matching brute-force enumeration across exponential joint states to within machine precision.",
      visibleControls: ["view", "couplingJ"],
      visibleLayers: ["tree", "beliefs-chart"],
      focusHandles: ["coupling-handle"],
      formalization: {
        label: "Sum-product message update",
        formula: "m_{j \\to i}(s_i) = \\sum_{s_j} \\psi(s_i, s_j) \\phi(s_j) \\prod m",
        note: "Exact marginals on trees.",
        citations: ["bishop2006prml"]
      },
      goal: {
        prompt: "Switch to BP view and set coupling J near 0.8.",
        check: (sim: LabM5Sim) => sim.view === "bp" && Math.abs(sim.couplingJ - 0.8) < 0.15
      }
    },
    {
      id: "step-4",
      title: "Evaluate Max-Product MAP and Clamping",
      body: "Enable max-product mode and clamp node 3 to positive (+1). When seeking the most probable joint configuration rather than marginal probabilities, max-product message passing propagates maximum log-scores through the tree. Clamping evidence nodes constrains local potentials and forces global consensus.",
      tryPrompt: "Enable max-product mode and clamp node 3 to plus.",
      takeaway: "Max-product message passing identifies the global MAP configuration by replacing summations with maximizations.",
      whyExplanation: "When seeking the most probable joint configuration rather than marginal probabilities, max-product message passing propagates maximum log-scores through the tree. Clamping evidence nodes constrains local potentials and forces global consensus across connected factors.",
      visibleControls: ["view", "couplingJ", "clampNode3", "showMaxProduct"],
      visibleLayers: ["tree", "map-states"],
      focusHandles: ["coupling-handle"],
      formalization: {
        label: "Max-product recurrence",
        formula: "\\max_{s_j} [ \\ln \\psi + \\ln \\phi + \\sum m ]",
        note: "Global MAP configuration.",
        citations: ["bishop2006prml"]
      },
      goal: {
        prompt: "Enable max-product mode and clamp node 3 to plus (+1).",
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
      question: "What is 'explaining away' in a collider structure (A -> C <- B)?",
      options: [
        "Dropping features that have zero variance",
        "Eliminating redundant nodes via message pruning",
        "Observing a common effect C makes alternative unobserved causes (A and B) conditionally dependent",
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
        "Because trees lack loops, preventing loopy propagation artifacts and enabling exact parallel updates",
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
        "Sum-product computes marginal probabilities, whereas max-product computes the global MAP configuration",
        "Sum-product only works on continuous Gaussian variables",
        "Max-product requires brute force search over all exponential states",
        "There is no mathematical difference"
      ],
      correctIndex: 0,
      hint: "Sums versus maximum operations.",
      explanation: "Sum-product evaluates marginals by summing out variables, while max-product maximizes to find MAP."
    },
    {
      id: "q5",
      title: "Clamping Evidence",
      question: "How does clamping an evidence node affect belief propagation?",
      options: [
        "It sets its potential to a delta function (hard constraint), constraining incoming messages",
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
      markdown: "Bishop's Chapter 8 establishes the equivalence between probabilistic factorization and conditional independence graphs. The factor graph formulation unifies directed and undirected models under a common message-passing framework."
    },
    {
      id: "dive-2",
      title: "Loopy Belief Propagation and Junction Trees",
      category: "theory",
      markdown: "When graphs contain loops, direct sum-product passing is no longer exact but often yields excellent empirical approximations (loopy BP). For guaranteed exactness on arbitrary graphs, the junction tree algorithm clusters nodes into cliques."
    },
    {
      id: "dive-3",
      title: "Factor Graphs in Robotics SLAM",
      category: "systems",
      markdown: "Robotics mapping and state estimation frame trajectory optimization as nonlinear least squares over factor graphs. Sparse Cholesky factorization solves large pose graphs in milliseconds."
    }
  ],

  Inspector: LabM5Inspector
};
