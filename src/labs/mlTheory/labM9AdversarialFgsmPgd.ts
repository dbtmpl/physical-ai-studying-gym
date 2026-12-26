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
  drawPanelFrame,
  drawPillLabel,
  isHandleFocused
} from "../../components/canvasPrimitives";
import { computeFgsmVsPgd, type AdversarialResult } from "../../sim/mlTheoryPartB";

export interface LabM9Sim {
  view: "attack" | "defense";
  epsilon: number;
  pgdSteps: number;
  startX: number;
  startY: number;
  robustWeight: number;
  lastParamsKey: string;
}

const DEFAULT_PARAMS: LabParams = {
  view: "attack",
  epsilon: 0.28,
  pgdSteps: 6,
  startX: 0.55,
  startY: 0.80,
  robustWeight: 0.0
};

function parseParams(params: LabParams): Omit<LabM9Sim, "lastParamsKey"> {
  const viewRaw = String(params.view ?? "attack");
  const view: "attack" | "defense" = viewRaw === "defense" ? "defense" : "attack";
  const epsilon = clamp(Number(params.epsilon ?? 0.28), 0.05, 0.55);
  const pgdSteps = clamp(Math.round(Number(params.pgdSteps ?? 6)), 1, 15);
  const startX = clamp(Number(params.startX ?? 0.55), -1.0, 1.0);
  const startY = clamp(Number(params.startY ?? 0.80), -1.0, 1.0);
  const robustWeight = clamp(Number(params.robustWeight ?? 0.0), 0.0, 1.0);
  return { view, epsilon, pgdSteps, startX, startY, robustWeight };
}

function buildParamsKey(p: Omit<LabM9Sim, "lastParamsKey">): string {
  return `${p.view}|${p.epsilon.toFixed(3)}|${p.pgdSteps}|${p.startX.toFixed(3)}|${p.startY.toFixed(3)}|${p.robustWeight.toFixed(3)}`;
}

function syncSimWithParams(sim: LabM9Sim, params: LabParams): void {
  const next = parseParams(params);
  const nextKey = buildParamsKey(next);
  if (sim.lastParamsKey !== nextKey) {
    sim.view = next.view;
    sim.epsilon = next.epsilon;
    sim.pgdSteps = next.pgdSteps;
    sim.startX = next.startX;
    sim.startY = next.startY;
    sim.robustWeight = next.robustWeight;
    sim.lastParamsKey = nextKey;
  }
}

function getPanelInnerRect(
  x: number,
  y: number,
  w: number,
  h: number
): SafeRect {
  const isCompactH = h < 148;
  const isNarrowW = w < 460;
  let pad = isCompactH || isNarrowW ? 10 : 12;
  let headerH = 34;
  if (isCompactH) {
    const isUltraCompact = h < 120;
    pad = isUltraCompact ? 6 : 8;
    headerH = isUltraCompact ? 19 : 22;
  } else if (isNarrowW) {
    headerH = 30;
  }
  const innerX = x + pad;
  const innerY = y + headerH;
  const innerW = Math.max(20, w - pad * 2);
  const innerH = Math.max(20, h - headerH - pad);
  return {
    x: innerX,
    y: innerY,
    w: innerW,
    h: innerH,
    cx: innerX + innerW * 0.5,
    cy: innerY + innerH * 0.5,
    fullW: w,
    fullH: h
  };
}

function getLeftGridGeometry(left: SafeRect) {
  const isCompact = left.w < 260 || left.h < 180;
  const bottomPad = isCompact ? 16 : 22;
  const topPad = isCompact ? 4 : 8;
  const usableW = Math.max(40, left.w - 20);
  const usableH = Math.max(40, left.h - bottomPad - topPad);
  const gridRadius = Math.max(28, Math.min(usableW, usableH) * 0.46);
  const cx = left.x + left.w * 0.5;
  const cy = left.y + topPad + usableH * 0.5;
  const scale = gridRadius / 1.5;
  return { cx, cy, gridRadius, scale, isCompact };
}

function fitText(
  ctx: CanvasRenderingContext2D,
  text: string,
  maxWidth: number
): string {
  if (maxWidth <= 8) return "";
  if (ctx.measureText(text).width <= maxWidth) return text;
  let out = text;
  while (out.length > 1 && ctx.measureText(`${out}…`).width > maxWidth) {
    out = out.slice(0, -1);
  }
  return `${out.trimEnd()}…`;
}

interface RobustEval {
  grid25Prob: number[][];
  fgsmPoint: [number, number];
  pgdPath: [number, number][];
  cleanLoss: number;
  fgsmLoss: number;
  pgdLoss: number;
  boundaryX: (y: number) => number;
}

function evaluateSmoothedClassifier(params: {
  epsilon: number;
  pgdSteps: number;
  startX: number;
  startY: number;
  robustWeight: number;
}): RobustEval {
  const lam = clamp(params.robustWeight, 0, 1);
  const slopeX = 2.2 / (1 + 1.4 * lam);
  const ampY = 0.35 * (1 - 0.85 * lam);
  const slopeY = 0.4 / (1 + 0.8 * lam);

  const fLogit = (x: number, y: number) => slopeX * (x - ampY * Math.sin(2.4 * y)) - slopeY * y;
  const sigmoid = (z: number) => 1 / (1 + Math.exp(-clamp(z, -40, 40)));
  const softplus = (z: number) => (z > 30 ? z : Math.log1p(Math.exp(z)));
  const lossFn = (x: number, y: number) => softplus(-fLogit(x, y));
  const gradLoss = (x: number, y: number): [number, number] => {
    const f = fLogit(x, y);
    const sigNeg = sigmoid(-f);
    const dfDx = slopeX;
    const dfDy = slopeX * (-ampY * 2.4 * Math.cos(2.4 * y)) - slopeY;
    return [-sigNeg * dfDx, -sigNeg * dfDy];
  };

  const grid25Prob: number[][] = Array.from({ length: 25 }, () => Array(25).fill(0));
  for (let i = 0; i < 25; i++) {
    const x = -1.5 + (i / 24) * 3.0;
    for (let j = 0; j < 25; j++) {
      const y = -1.5 + (j / 24) * 3.0;
      grid25Prob[i][j] = sigmoid(fLogit(x, y));
    }
  }

  const x0: [number, number] = [params.startX, params.startY];
  const cleanLoss = lossFn(x0[0], x0[1]);
  const g0 = gradLoss(x0[0], x0[1]);
  const fgsmPoint: [number, number] = [
    x0[0] + params.epsilon * Math.sign(g0[0]),
    x0[1] + params.epsilon * Math.sign(g0[1])
  ];
  const fgsmLoss = lossFn(fgsmPoint[0], fgsmPoint[1]);

  const pgdPath: [number, number][] = [[x0[0], x0[1]]];
  let currX: [number, number] = [x0[0], x0[1]];
  const alpha = (1.5 * params.epsilon) / Math.max(1, params.pgdSteps);

  for (let step = 0; step < params.pgdSteps; step++) {
    const g = gradLoss(currX[0], currX[1]);
    const nextX: [number, number] = [
      currX[0] + alpha * Math.sign(g[0]),
      currX[1] + alpha * Math.sign(g[1])
    ];
    currX = [
      clamp(nextX[0], x0[0] - params.epsilon, x0[0] + params.epsilon),
      clamp(nextX[1], x0[1] - params.epsilon, x0[1] + params.epsilon)
    ];
    pgdPath.push([currX[0], currX[1]]);
  }

  const pgdLoss = lossFn(currX[0], currX[1]);
  const boundaryX = (y: number) => ampY * Math.sin(2.4 * y) + (slopeY / slopeX) * y;

  return {
    grid25Prob,
    fgsmPoint,
    pgdPath,
    cleanLoss,
    fgsmLoss,
    pgdLoss,
    boundaryX
  };
}

const LabM9Inspector: React.FC<LabInspectorProps<LabM9Sim>> = ({ params, setParam }) => {
  const p = parseParams(params);
  const adv = computeFgsmVsPgd({
    epsilon: p.epsilon,
    pgdSteps: p.pgdSteps,
    startX: p.startX,
    startY: p.startY
  });
  const rob = evaluateSmoothedClassifier(p);

  return React.createElement(
    "div",
    { style: { display: "flex", flexDirection: "column", gap: "12px", fontSize: "12px" } },
    React.createElement(
      "div",
      {
        style: {
          padding: "10px",
          background: "#f8fafc",
          borderRadius: "8px",
          border: `1px solid ${PALETTE.line}`
        }
      },
      React.createElement(
        "div",
        { style: { fontWeight: 600, marginBottom: "6px", color: PALETTE.ink } },
        "Adversarial Mode"
      ),
      React.createElement(
        "div",
        { style: { display: "flex", gap: "6px" } },
        [
          { key: "attack", label: "FGSM vs PGD" },
          { key: "defense", label: "Margin Defense" }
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
      )
    ),
    React.createElement(
      "div",
      {
        style: {
          padding: "10px",
          background: "#f8fafc",
          borderRadius: "8px",
          border: `1px solid ${PALETTE.line}`,
          display: "flex",
          flexDirection: "column",
          gap: "8px"
        }
      },
      React.createElement(
        "div",
        { style: { fontWeight: 600, color: PALETTE.ink } },
        "Threat Budget & Optimization"
      ),
      React.createElement(
        "div",
        null,
        React.createElement(
          "label",
          { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } },
          `Epsilon Budget: ${p.epsilon.toFixed(2)}`
        ),
        React.createElement("input", {
          type: "range",
          min: 0.05,
          max: 0.55,
          step: 0.02,
          value: p.epsilon,
          onChange: (e: React.ChangeEvent<HTMLInputElement>) =>
            setParam("epsilon", parseFloat(e.target.value)),
          style: { width: "100%" }
        })
      ),
      React.createElement(
        "div",
        null,
        React.createElement(
          "label",
          { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } },
          `PGD Steps: ${p.pgdSteps}`
        ),
        React.createElement("input", {
          type: "range",
          min: 1,
          max: 15,
          step: 1,
          value: p.pgdSteps,
          onChange: (e: React.ChangeEvent<HTMLInputElement>) =>
            setParam("pgdSteps", parseInt(e.target.value, 10)),
          style: { width: "100%" }
        })
      ),
      p.view === "defense" &&
        React.createElement(
          "div",
          null,
          React.createElement(
            "label",
            { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } },
            `Robust Regularization: ${p.robustWeight.toFixed(2)}`
          ),
          React.createElement("input", {
            type: "range",
            min: 0.0,
            max: 1.0,
            step: 0.05,
            value: p.robustWeight,
            onChange: (e: React.ChangeEvent<HTMLInputElement>) =>
              setParam("robustWeight", parseFloat(e.target.value)),
            style: { width: "100%" }
          })
        )
    ),
    React.createElement(
      "div",
      {
        style: {
          padding: "10px",
          background: "#f8fafc",
          borderRadius: "8px",
          border: `1px solid ${PALETTE.line}`,
          display: "grid",
          gridTemplateColumns: "1fr 1fr",
          gap: "6px"
        }
      },
      React.createElement(
        "div",
        { style: { color: PALETTE.sub } },
        `Clean: ${(p.view === "defense" ? rob.cleanLoss : adv.cleanLoss).toFixed(3)}`
      ),
      React.createElement("div", { style: { color: PALETTE.sub } }, `FGSM: ${adv.fgsmLoss.toFixed(3)}`),
      React.createElement("div", { style: { color: PALETTE.sub } }, `Std PGD: ${adv.pgdLoss.toFixed(3)}`),
      React.createElement(
        "div",
        { style: { color: PALETTE.sub } },
        p.view === "defense"
          ? `Rob PGD: ${rob.pgdLoss.toFixed(3)}`
          : `Max Dist: ${adv.maxLInfDist.toFixed(3)}`
      )
    )
  );
};

export const labM9AdversarialFgsmPgd: LabDefinition<LabM9Sim> = {
  slug: "adversarial-geometry-fgsm-pgd-robustness",
  code: "M.9",
  pillarId: "ml_theory",
  title: "Adversarial Geometry: FGSM, PGD & Robust Margin Defense",
  shortTitle: "Adversarial FGSM & PGD",
  subtitle:
    "Visualize curved 2D decision boundaries, L-infinity threat boxes, single-step FGSM overshoot, and multi-step PGD trajectories.",
  tags: ["ML Theory", "Foundational"],
  previewKind: "pgd-robust",
  controlsSummary:
    "Switch between attack geometry and margin defense, adjust epsilon budget and PGD steps, or drag the clean anchor x0.",
  landmarkPapers: ["goodfellow2015fgsm", "madry2018pgd", "lippe2025uvadlc"],
  defaultParams: DEFAULT_PARAMS,
  controls: [
    {
      kind: "segment",
      key: "view",
      label: "Analysis Mode",
      options: [
        { value: "attack", label: "FGSM vs PGD" },
        { value: "defense", label: "Margin Defense" }
      ]
    },
    {
      kind: "slider",
      key: "epsilon",
      label: "Epsilon Budget",
      min: 0.05,
      max: 0.55,
      step: 0.02
    },
    {
      kind: "slider",
      key: "pgdSteps",
      label: "PGD Steps",
      min: 1,
      max: 15,
      step: 1
    },
    {
      kind: "slider",
      key: "robustWeight",
      label: "Robust Regularization",
      min: 0.0,
      max: 1.0,
      step: 0.05,
      visibleWhen: (p) => String(p.view ?? "attack") === "defense"
    }
  ],
  presets: [
    {
      id: "preset-fgsm-overshoot",
      label: "FGSM Curvature Overshoot",
      description: "Curved boundary pocket where single-step FGSM misses the worst-case PGD ridge.",
      params: { view: "attack", epsilon: 0.35, pgdSteps: 10, startX: 0.55, startY: 0.80, robustWeight: 0 }
    },
    {
      id: "preset-margin-flip",
      label: "Boundary Margin Flip",
      description: "Clean anchor well inside the blue class pushed past p=0.5 under L-inf attack.",
      params: { view: "attack", epsilon: 0.34, pgdSteps: 8, startX: 0.60, startY: 0.20, robustWeight: 0 }
    },
    {
      id: "preset-minmax-defense",
      label: "Min-Max Smooth Defense",
      description: "Adversarial regularization flattens high-curvature ripples to suppress PGD loss.",
      params: { view: "defense", epsilon: 0.35, pgdSteps: 10, startX: 0.45, startY: 0.25, robustWeight: 0.75 }
    }
  ],
  Inspector: LabM9Inspector,

  initSim: (params: LabParams): LabM9Sim => {
    const p = parseParams(params);
    return {
      ...p,
      lastParamsKey: buildParamsKey(p)
    };
  },

  stepSim: (sim: LabM9Sim, _dt: number, params: LabParams) => {
    syncSimWithParams(sim, params);
  },

  resetSim: (sim: LabM9Sim, params: LabParams) => {
    const p = parseParams(params);
    sim.view = p.view;
    sim.epsilon = p.epsilon;
    sim.pgdSteps = p.pgdSteps;
    sim.startX = p.startX;
    sim.startY = p.startY;
    sim.robustWeight = p.robustWeight;
    sim.lastParamsKey = buildParamsKey(p);
  },

  getHud: (sim: LabM9Sim, params: LabParams): HudMetric[] => {
    syncSimWithParams(sim, params);
    const adv = computeFgsmVsPgd({
      epsilon: sim.epsilon,
      pgdSteps: sim.pgdSteps,
      startX: sim.startX,
      startY: sim.startY
    });
    if (sim.view === "defense") {
      const rob = evaluateSmoothedClassifier(sim);
      return [
        { label: "Clean Loss", value: rob.cleanLoss.toFixed(3), tone: "blue" },
        { label: "Std PGD Loss", value: adv.pgdLoss.toFixed(3), tone: "orange" },
        { label: "Rob PGD Loss", value: rob.pgdLoss.toFixed(3), tone: "green" },
        { label: "Robust Weight", value: sim.robustWeight.toFixed(2), tone: "purple" }
      ];
    }
    return [
      { label: "Clean Loss", value: adv.cleanLoss.toFixed(3), tone: "blue" },
      { label: "FGSM Loss", value: adv.fgsmLoss.toFixed(3), tone: "orange" },
      { label: "PGD Loss", value: adv.pgdLoss.toFixed(3), tone: "red" },
      { label: "Eps Budget", value: sim.epsilon.toFixed(2), tone: "ink" }
    ];
  },

  getHandles: (safe: SafeRect, state: LabRenderState<LabM9Sim>): DragHandle[] => {
    syncSimWithParams(state.sim, state.params);
    const sim = state.sim;
    const panels = computeResponsiveTwoPanels(safe, true, true);
    const leftInner = getPanelInnerRect(
      panels.left.x,
      panels.left.y,
      panels.left.w,
      panels.left.h
    );
    const { cx, cy, scale } = getLeftGridGeometry(leftInner);
    return [
      {
        id: "anchor",
        x: cx + sim.startX * scale,
        y: cy - sim.startY * scale,
        radius: 10,
        label: "Clean x0"
      }
    ];
  },

  onDrag: (handleId: string, pointer: PointerCtx, sim: LabM9Sim) => {
    if (handleId !== "anchor") return;
    const panels = computeResponsiveTwoPanels(pointer.safe, true, true);
    const leftInner = getPanelInnerRect(
      panels.left.x,
      panels.left.y,
      panels.left.w,
      panels.left.h
    );
    const { cx, cy, scale } = getLeftGridGeometry(leftInner);
    const nextX = Number(clamp((pointer.x - cx) / scale, -1.0, 1.0).toFixed(3));
    const nextY = Number(clamp((cy - pointer.y) / scale, -1.0, 1.0).toFixed(3));
    sim.startX = nextX;
    sim.startY = nextY;
    sim.lastParamsKey = buildParamsKey({
      view: sim.view,
      epsilon: sim.epsilon,
      pgdSteps: sim.pgdSteps,
      startX: sim.startX,
      startY: sim.startY,
      robustWeight: sim.robustWeight
    });
    pointer.setParam?.("startX", nextX);
    pointer.setParam?.("startY", nextY);
  },

  draw: (
    ctx: CanvasRenderingContext2D,
    safe: SafeRect,
    state: LabRenderState<LabM9Sim>
  ): void => {
    syncSimWithParams(state.sim, state.params);
    const sim = state.sim;
    const panels = computeResponsiveTwoPanels(safe, true, true);
    const leftRect = panels.left;
    const rightRect = panels.right;

    const adv: AdversarialResult = computeFgsmVsPgd({
      epsilon: sim.epsilon,
      pgdSteps: sim.pgdSteps,
      startX: sim.startX,
      startY: sim.startY
    });
    const rob = evaluateSmoothedClassifier(sim);

    // Left Panel: 2D Curved Classifier Boundary + L-inf Box + FGSM & PGD Paths
    const left = drawPanelFrame(
      ctx,
      leftRect.x,
      leftRect.y,
      leftRect.w,
      leftRect.h,
      sim.view === "defense" ? "Smoothed Robust Boundary" : "Adversarial Input Space",
      `eps=${sim.epsilon.toFixed(2)}`,
      PALETTE.blue
    );

    ctx.save();
    ctx.beginPath();
    ctx.rect(left.x, left.y, left.w, left.h);
    ctx.clip();

    const { cx, cy, gridRadius, scale, isCompact } = getLeftGridGeometry(left);
    const cellSz = (gridRadius * 2) / 25;
    const probGrid = sim.view === "defense" ? rob.grid25Prob : adv.grid25.prob;

    // 25x25 probability contour cells
    for (let i = 0; i < 25; i++) {
      for (let j = 0; j < 25; j++) {
        const prob = probGrid[i][j];
        const gx = cx - gridRadius + i * cellSz;
        const gy = cy + gridRadius - (j + 1) * cellSz;
        ctx.fillStyle =
          prob > 0.5
            ? `rgba(42, 120, 214, ${0.12 + prob * 0.28})`
            : `rgba(227, 73, 72, ${0.12 + (1 - prob) * 0.28})`;
        ctx.fillRect(gx, gy, cellSz + 0.5, cellSz + 0.5);
      }
    }

    // Standard curved decision boundary p = 0.5 (dashed slate when defense active)
    ctx.save();
    ctx.beginPath();
    for (let k = 0; k <= 60; k++) {
      const yVal = -1.5 + (k / 60) * 3.0;
      const xVal = 0.35 * Math.sin(2.4 * yVal) + (0.4 / 2.2) * yVal;
      const px = cx + xVal * scale;
      const py = cy - yVal * scale;
      if (k === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    }
    ctx.strokeStyle = sim.view === "defense" ? "rgba(71, 85, 105, 0.7)" : PALETTE.ink;
    ctx.lineWidth = sim.view === "defense" ? 1.4 : 2.0;
    if (sim.view === "defense") ctx.setLineDash([4, 4]);
    ctx.stroke();
    ctx.restore();

    // Active smoothed decision boundary in defense mode
    if (sim.view === "defense") {
      ctx.beginPath();
      for (let k = 0; k <= 60; k++) {
        const yVal = -1.5 + (k / 60) * 3.0;
        const xVal = rob.boundaryX(yVal);
        const px = cx + xVal * scale;
        const py = cy - yVal * scale;
        if (k === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }
      ctx.strokeStyle = PALETTE.purple;
      ctx.lineWidth = 2.2;
      ctx.stroke();
    }

    // Input domain border
    ctx.strokeStyle = PALETTE.line;
    ctx.lineWidth = 1.25;
    ctx.strokeRect(cx - gridRadius, cy - gridRadius, gridRadius * 2, gridRadius * 2);

    // L_inf threat box around x0
    const x0Px = cx + sim.startX * scale;
    const y0Px = cy - sim.startY * scale;
    const epsPx = sim.epsilon * scale;
    ctx.save();
    ctx.fillStyle = "rgba(235, 104, 52, 0.08)";
    ctx.fillRect(x0Px - epsPx, y0Px - epsPx, epsPx * 2, epsPx * 2);
    ctx.strokeStyle = PALETTE.orange;
    ctx.lineWidth = 1.6;
    ctx.setLineDash([4, 3]);
    ctx.strokeRect(x0Px - epsPx, y0Px - epsPx, epsPx * 2, epsPx * 2);
    ctx.restore();

    // Single-step FGSM arrow and endpoint
    const activeFgsm = sim.view === "defense" ? rob.fgsmPoint : adv.fgsmPoint;
    const fgsmPx = cx + activeFgsm[0] * scale;
    const fgsmPy = cy - activeFgsm[1] * scale;
    drawArrow(ctx, x0Px, y0Px, fgsmPx, fgsmPy, {
      color: PALETTE.orange,
      lineWidth: 2.0,
      headLen: 7,
      dash: [4, 3]
    });

    // Multi-step PGD trajectory
    const activePgdPath = sim.view === "defense" ? rob.pgdPath : adv.pgdPath;
    if (activePgdPath.length > 0) {
      ctx.beginPath();
      activePgdPath.forEach((pt, idx) => {
        const px = cx + pt[0] * scale;
        const py = cy - pt[1] * scale;
        if (idx === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      });
      ctx.strokeStyle = sim.view === "defense" ? PALETTE.green : PALETTE.red;
      ctx.lineWidth = 2.4;
      ctx.stroke();

      for (let i = 1; i < activePgdPath.length - 1; i++) {
        const pt = activePgdPath[i];
        ctx.beginPath();
        ctx.arc(cx + pt[0] * scale, cy - pt[1] * scale, 2.3, 0, Math.PI * 2);
        ctx.fillStyle = sim.view === "defense" ? PALETTE.green : PALETTE.red;
        ctx.fill();
      }

      const finalPt = activePgdPath[activePgdPath.length - 1];
      const fpx = cx + finalPt[0] * scale;
      const fpy = cy - finalPt[1] * scale;
      ctx.beginPath();
      ctx.arc(fpx, fpy, 5.2, 0, Math.PI * 2);
      ctx.fillStyle = sim.view === "defense" ? PALETTE.green : PALETTE.red;
      ctx.fill();
      ctx.strokeStyle = PALETTE.white;
      ctx.lineWidth = 1.4;
      ctx.stroke();

      const anchorY = cy - sim.startY * scale;
      const anchorPillY = anchorY - 17 < left.y + 12 ? anchorY + 26 : anchorY - 17;
      let pgdLabelY = clamp(
        fpy < anchorY - 4 ? fpy - 22 : fpy + 16,
        left.y + 14,
        left.y + left.h - 12
      );
      let pgdAlign: CanvasTextAlign = fpx < cx ? "left" : "right";
      let pgdLabelX = fpx + (fpx < cx ? 8 : -8);
      if (Math.abs(pgdLabelY - anchorPillY) < 20 && Math.abs(fpx - x0Px) < 48) {
        if (fpx <= x0Px) {
          pgdAlign = "right";
          pgdLabelX = Math.min(fpx - 8, x0Px - 36);
        } else {
          pgdAlign = "left";
          pgdLabelX = Math.max(fpx + 8, x0Px + 36);
        }
      }
      drawPillLabel(
        ctx,
        sim.view === "defense" ? "Rob PGD" : "PGD",
        pgdLabelX,
        pgdLabelY,
        {
          align: pgdAlign,
          color: sim.view === "defense" ? PALETTE.green : PALETTE.red,
          border: sim.view === "defense" ? PALETTE.green : PALETTE.red,
          font: '600 9px ui-monospace, SFMono-Regular, Menlo, monospace',
          padX: 4,
          padY: 1,
          bounds: left
        }
      );
    }

    // FGSM endpoint dot & label
    ctx.beginPath();
    ctx.arc(fgsmPx, fgsmPy, 4.8, 0, Math.PI * 2);
    ctx.fillStyle = PALETTE.orange;
    ctx.fill();
    ctx.strokeStyle = PALETTE.white;
    ctx.lineWidth = 1.4;
    ctx.stroke();

    if (Math.hypot(fgsmPx - (cx + activePgdPath[activePgdPath.length - 1][0] * scale), fgsmPy - (cy - activePgdPath[activePgdPath.length - 1][1] * scale)) > 14) {
      drawPillLabel(ctx, "FGSM", fgsmPx - 8, fgsmPy + 14, {
        align: "right",
        color: PALETTE.orange,
        border: PALETTE.orange,
        font: '600 9px ui-monospace, SFMono-Regular, Menlo, monospace',
        padX: 4,
        padY: 1,
        bounds: left
      });
    }

    // Clean anchor drag handle
    const handles = labM9AdversarialFgsmPgd.getHandles!(safe, state);
    if (handles.length > 0) {
      const h = handles[0];
      drawDragHandle(ctx, h, {
        hovered: isHandleFocused(state, h.id) || state.hoveredHandle === h.id,
        active: state.activeHandle === h.id,
        accent: PALETTE.blue,
        labelOffsetY: -17,
        bounds: left
      });
    }

    // Footer legend
    ctx.fillStyle = PALETTE.sub;
    ctx.font = isCompact ? "9px sans-serif" : "10px sans-serif";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    const legend =
      sim.view === "defense"
        ? "Dashed: Std Boundary | Purple: Robust | Green: Rob PGD"
        : isCompact || left.w < 360
          ? "x0 (Blue) | FGSM (Amber) | PGD (Red)"
          : "x0 (Blue)  |  L-inf Box & FGSM (Amber)  |  PGD Path (Red)";
    ctx.fillText(
      fitText(ctx, legend, left.w - 12),
      left.x + left.w * 0.5,
      left.y + left.h - 8
    );

    ctx.restore();

    // Right Panel: Loss Bars (Attack Mode) OR Epsilon-Sweep Trade-off (Defense Mode)
    const right = drawPanelFrame(
      ctx,
      rightRect.x,
      rightRect.y,
      rightRect.w,
      rightRect.h,
      sim.view === "defense" ? "Epsilon Sweep & Defense Trade-off" : "Adversarial Loss Comparison",
      sim.view === "defense" ? `lam=${sim.robustWeight.toFixed(2)}` : `K=${sim.pgdSteps}`,
      PALETTE.orange
    );

    ctx.save();
    ctx.beginPath();
    ctx.rect(right.x, right.y, right.w, right.h);
    ctx.clip();

    const rCompact = right.h < 210 || right.w < 300;
    const chartH = Math.max(46, right.h - (rCompact ? 88 : 122));
    const chartY = right.y + (rCompact ? 14 : 22);

    if (sim.view === "attack") {
      const padL = rCompact ? 32 : 38;
      const padR = 14;
      const chartX = right.x + padL;
      const chartW = Math.max(80, right.w - padL - padR);
      const maxL = 4.5;

      // Numeric y-axis ticks (0, 2.0, 4.0)
      ctx.fillStyle = PALETTE.mute;
      ctx.font = "8px ui-monospace, monospace";
      ctx.textAlign = "right";
      ctx.textBaseline = "middle";
      const atkTicks = chartH < 40 ? [0, 4.0] : [0, 2.0, 4.0];
      for (const tv of atkTicks) {
        const ty = chartY + chartH - (tv / maxL) * chartH;
        ctx.fillText(tv === 0 ? "0" : tv.toFixed(1), chartX - 4, ty);
      }

      // Decision flip threshold ln(2)
      const flipY = chartY + chartH - (Math.LN2 / maxL) * chartH;
      ctx.save();
      ctx.beginPath();
      ctx.setLineDash([4, 3]);
      ctx.moveTo(chartX, flipY);
      ctx.lineTo(chartX + chartW, flipY);
      ctx.strokeStyle = "rgba(148, 163, 184, 0.85)";
      ctx.lineWidth = 1;
      ctx.stroke();
      ctx.restore();

      // Baseline axis
      ctx.strokeStyle = PALETTE.line;
      ctx.lineWidth = 1.25;
      ctx.beginPath();
      ctx.moveTo(chartX, chartY);
      ctx.lineTo(chartX, chartY + chartH);
      ctx.lineTo(chartX + chartW, chartY + chartH);
      ctx.stroke();

      const bars = [
        { label: "Clean", val: adv.cleanLoss, color: PALETTE.blue },
        { label: "FGSM", val: adv.fgsmLoss, color: PALETTE.orange },
        { label: "PGD", val: adv.pgdLoss, color: PALETTE.red }
      ];
      const slotW = chartW / bars.length;
      const barW = Math.min(48, Math.max(20, slotW * 0.52));

      const barLabelYs: number[] = [];
      bars.forEach((b, idx) => {
        const cxBar = chartX + slotW * (idx + 0.5);
        const bx = cxBar - barW * 0.5;
        const capped = b.val > maxL;
        const bh = b.val <= 1e-6 ? 0 : Math.min(chartH, Math.max(1.5, (b.val / maxL) * chartH));
        const by = chartY + chartH - bh;

        if (bh > 0) {
          ctx.fillStyle = b.color;
          ctx.fillRect(bx, by, barW, bh);
          ctx.strokeStyle = PALETTE.ink;
          ctx.lineWidth = 1;
          ctx.strokeRect(bx, by, barW, bh);

          if (capped) {
            ctx.strokeStyle = PALETTE.ink;
            ctx.lineWidth = 1.5;
            ctx.beginPath();
            ctx.moveTo(bx, by + 2);
            ctx.lineTo(cxBar, by - 2);
            ctx.lineTo(bx + barW, by + 2);
            ctx.stroke();
          }
        }

        ctx.fillStyle = PALETTE.ink;
        ctx.font = rCompact ? "9.5px sans-serif" : "10.5px sans-serif";
        ctx.textAlign = "center";
        ctx.textBaseline = "top";
        ctx.fillText(b.label, cxBar, chartY + chartH + 4);
        ctx.textBaseline = "bottom";
        const valY = Math.max(chartY + 10, by - 2);
        barLabelYs.push(valY);
        const valText = capped ? `${b.val.toFixed(1)}↑` : b.val.toFixed(2);
        ctx.fillText(valText, cxBar, valY);
      });

      // Place ln(2) label clear of y-axis "0" tick and bar value labels
      ctx.fillStyle = PALETTE.mute;
      ctx.font = "8px ui-monospace, monospace";
      ctx.textBaseline = "bottom";
      if (Math.abs(flipY - 4 - barLabelYs[0]) > 14) {
        ctx.textAlign = "left";
        ctx.fillText(rCompact ? "ln2" : "ln(2)", chartX + 4, flipY - 2);
      } else {
        ctx.textAlign = "right";
        ctx.fillText(rCompact ? "ln2" : "ln(2)", chartX + chartW - 4, flipY - 2);
      }
    } else {
      // Defense Mode: real epsilon sweep calling computeFgsmVsPgd vs robust model
      const padL = rCompact ? 34 : 42;
      const padR = 14;
      const chartX = right.x + padL;
      const chartW = Math.max(80, right.w - padL - padR);

      const epsGrid = [0.05, 0.11, 0.17, 0.23, 0.29, 0.35, 0.41, 0.48, 0.55];
      const stdLosses = epsGrid.map(
        (eps) =>
          computeFgsmVsPgd({
            epsilon: eps,
            pgdSteps: sim.pgdSteps,
            startX: sim.startX,
            startY: sim.startY
          }).pgdLoss
      );
      const robLosses = epsGrid.map(
        (eps) =>
          evaluateSmoothedClassifier({
            epsilon: eps,
            pgdSteps: sim.pgdSteps,
            startX: sim.startX,
            startY: sim.startY,
            robustWeight: sim.robustWeight
          }).pgdLoss
      );

      const maxL = Math.max(...stdLosses, ...robLosses, 1.5) * 1.1;

      ctx.strokeStyle = PALETTE.line;
      ctx.lineWidth = 1.25;
      ctx.beginPath();
      ctx.moveTo(chartX, chartY);
      ctx.lineTo(chartX, chartY + chartH);
      ctx.lineTo(chartX + chartW, chartY + chartH);
      ctx.stroke();

      // Standard PGD sweep curve (amber)
      ctx.beginPath();
      epsGrid.forEach((eps, idx) => {
        const px = chartX + ((eps - 0.05) / 0.50) * chartW;
        const py = chartY + chartH - (stdLosses[idx] / maxL) * chartH;
        if (idx === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      });
      ctx.strokeStyle = PALETTE.orange;
      ctx.lineWidth = 2;
      ctx.setLineDash([4, 3]);
      ctx.stroke();
      ctx.setLineDash([]);

      // Robust PGD sweep curve (green)
      ctx.beginPath();
      epsGrid.forEach((eps, idx) => {
        const px = chartX + ((eps - 0.05) / 0.50) * chartW;
        const py = chartY + chartH - (robLosses[idx] / maxL) * chartH;
        if (idx === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      });
      ctx.strokeStyle = PALETTE.green;
      ctx.lineWidth = 2.4;
      ctx.stroke();

      // Current epsilon marker on robust curve
      const curX = clamp(chartX + ((sim.epsilon - 0.05) / 0.50) * chartW, chartX, chartX + chartW);
      const curY = clamp(chartY + chartH - (rob.pgdLoss / maxL) * chartH, chartY, chartY + chartH);
      ctx.beginPath();
      ctx.arc(curX, curY, rCompact ? 4.2 : 5.2, 0, Math.PI * 2);
      ctx.fillStyle = PALETTE.purple;
      ctx.fill();
      ctx.strokeStyle = PALETTE.ink;
      ctx.lineWidth = 1.2;
      ctx.stroke();

      ctx.fillStyle = PALETTE.mute;
      ctx.font = "8px ui-monospace, monospace";
      ctx.textAlign = "right";
      ctx.textBaseline = "middle";
      const defYTicks = chartH < 40 ? [0, maxL] : [0, maxL * 0.5, maxL];
      for (const tv of defYTicks) {
        const ty = chartY + chartH - (tv / maxL) * chartH;
        ctx.fillText(tv === 0 ? "0" : tv.toFixed(1), chartX - 4, ty);
      }

      ctx.textAlign = "center";
      ctx.textBaseline = "top";
      ctx.fillText("0.05", chartX + 8, chartY + chartH + 2);
      ctx.fillText("0.30", chartX + chartW * 0.5, chartY + chartH + 2);
      ctx.fillText("0.55", chartX + chartW - 8, chartY + chartH + 2);

      if (!rCompact) {
        ctx.fillStyle = PALETTE.sub;
        ctx.font = "9.5px sans-serif";
        ctx.fillText("Epsilon Budget", chartX + chartW * 0.5, chartY + chartH + 13);
      }
    }

    // Responsive readout box strictly inside remaining right panel height
    const statY = chartY + chartH + (rCompact ? 20 : 28);
    const statH = Math.max(38, right.y + right.h - statY - 4);
    const statX = right.x + 8;
    const statW = Math.max(80, right.w - 16);

    ctx.fillStyle = PALETTE.soft;
    ctx.fillRect(statX, statY, statW, statH);
    ctx.strokeStyle = PALETTE.line;
    ctx.lineWidth = 1;
    ctx.strokeRect(statX, statY, statW, statH);

    const colPad = rCompact ? 8 : 12;
    const col1X = statX + colPad;
    const col2X = statX + Math.floor(statW * 0.51);
    const colMaxW = Math.max(40, Math.floor(statW * 0.45));
    const showHeader = statH >= 58;
    const row1Y = showHeader ? statY + Math.floor(statH * 0.52) : statY + Math.floor(statH * 0.34);
    const row2Y = showHeader ? statY + Math.floor(statH * 0.80) : statY + Math.floor(statH * 0.72);

    ctx.textAlign = "left";
    ctx.textBaseline = "middle";

    if (showHeader) {
      ctx.fillStyle = PALETTE.ink;
      ctx.font = rCompact ? "bold 10.5px sans-serif" : "bold 11.5px sans-serif";
      ctx.fillText(
        fitText(
          ctx,
          sim.view === "defense" ? "Defense Trade-off Summary" : "Robustness Summary",
          statW - colPad * 2
        ),
        col1X,
        statY + 13
      );
    }

    ctx.font = rCompact ? "10px sans-serif" : "11px sans-serif";
    if (sim.view === "defense") {
      ctx.fillStyle = PALETTE.blue;
      ctx.fillText(fitText(ctx, `Clean: ${rob.cleanLoss.toFixed(3)}`, colMaxW), col1X, row1Y);
      ctx.fillStyle = PALETTE.orange;
      ctx.fillText(fitText(ctx, `Std PGD: ${adv.pgdLoss.toFixed(3)}`, colMaxW), col1X, row2Y);
      ctx.fillStyle = PALETTE.green;
      ctx.fillText(fitText(ctx, `Rob PGD: ${rob.pgdLoss.toFixed(3)}`, colMaxW), col2X, row1Y);
      ctx.fillStyle = PALETTE.purple;
      ctx.fillText(fitText(ctx, `Weight: ${sim.robustWeight.toFixed(2)}`, colMaxW), col2X, row2Y);
    } else {
      const flipped = adv.pgdLoss > Math.LN2 ? "Flipped" : "Safe";
      ctx.fillStyle = PALETTE.ink;
      ctx.fillText(fitText(ctx, `Epsilon: ${sim.epsilon.toFixed(2)}`, colMaxW), col1X, row1Y);
      ctx.fillStyle = PALETTE.orange;
      ctx.fillText(fitText(ctx, `FGSM: ${adv.fgsmLoss.toFixed(3)}`, colMaxW), col1X, row2Y);
      ctx.fillStyle = PALETTE.red;
      ctx.fillText(fitText(ctx, `PGD: ${adv.pgdLoss.toFixed(3)}`, colMaxW), col2X, row1Y);
      ctx.fillStyle = adv.pgdLoss > Math.LN2 ? PALETTE.red : PALETTE.green;
      ctx.fillText(fitText(ctx, `Status: ${flipped}`, colMaxW), col2X, row2Y);
    }

    ctx.restore();
  },

  introPages: [
    {
      id: "intro-1",
      kicker: "Safety-Critical Perception",
      title: "Imperceptible Stickers Can Flip Predictions",
      body: "An autonomous vehicle camera classifies a stop sign confidently, yet tiny pixel shifts can flip it to a speed limit sign. Instead of random snow or blur, an **adversarial perturbation** $\\delta$ nudges every input uphill along the loss slope. The left 2D plot splits along the solid **decision boundary** $p = 0.5$ into blue safe ($p > 0.5$) and red misclassified ($p < 0.5$) zones, with blue `Clean x0`, dashed orange box and `FGSM` arrow, and crimson `PGD` path. The right panel compares `Clean`, `FGSM`, and `PGD` bars against the dashed flip line at $\\ln(2) \\approx 0.693$.",
      callout: "Compare the single-step FGSM arrow and multi-step PGD trajectory inside the orange L-inf box.",
      presetPatch: { view: "attack", epsilon: 0.35, pgdSteps: 10, startX: 0.55, startY: 0.80, robustWeight: 0 },
      visibleLayers: ["grid", "box", "fgsm", "pgd"],
      canvasStage: "overview"
    },
    {
      id: "intro-2",
      kicker: "Threat Geometry",
      title: "The L-Infinity Perturbation Box",
      body: "Two ideas define the attack testbed on screen. First, the $L_\\infty$ **threat budget** $\\|\\delta\\|_\\infty = \\max_i |\\delta_i| \\le \\epsilon$ caps each coordinate shift independently within $\\pm \\epsilon$. In 2D, this forms an **axis-aligned square** centered at $x_0$, unlike a circular Euclidean ($L_2$) disk that couples both axes. Second, binary cross-entropy loss equals $-\\ln p$ for the true class (see [Lab M.1](#lab=bayes-decision-kl-divergence)), which explains the dashed $\\ln(2)$ threshold on the right panel. Whenever true-class probability $p$ drops below `0.50`, loss climbs past $-\\ln(0.5) = \\ln(2) \\approx 0.693$ and `Status` turns `Flipped`.",
      callout: "Observe the shaded orange square around clean anchor x0 bounding all allowed perturbations.",
      presetPatch: { view: "attack", epsilon: 0.32, pgdSteps: 1, startX: 0.65, startY: 0.25, robustWeight: 0 },
      visibleLayers: ["grid", "box"],
      canvasStage: "threat"
    },
    {
      id: "intro-3",
      kicker: "Linear Approximation",
      title: "Single-Step FGSM Sign Ascent",
      body: "The **Fast Gradient Sign Method (FGSM)** builds the simplest attack inside the square: $x_{\\mathrm{FGSM}} = x_0 + \\epsilon \\operatorname{sign}(\\nabla_x L(x_0))$. It evaluates the loss gradient $\\nabla_x L(x_0)$ just once at clean anchor $x_0$, takes $+1$ or $-1$ along each axis to push uphill as fast as possible, and leaps directly to one corner. That single linearization works well when the decision boundary is nearly flat. Near a curved pocket such as `(0.55, 0.80)`, however, the local slope freezes too early, causing the straight orange jump to overshoot past the deepest red loss ridge and underestimate true vulnerability.",
      callout: "Follow the dashed orange FGSM vector jumping straight to one corner of the threat square.",
      presetPatch: { view: "attack", epsilon: 0.35, pgdSteps: 1, startX: 0.55, startY: 0.80, robustWeight: 0 },
      visibleLayers: ["grid", "box", "fgsm"],
      canvasStage: "fgsm"
    },
    {
      id: "intro-4",
      kicker: "Iterative Adversary",
      title: "Multi-Step PGD Projected Ascent",
      body: "**Projected Gradient Descent (PGD)** replaces FGSM's blind leap with $T$ small uphill steps of size $\\alpha$. At every dot $x^t$, it re-evaluates $\\operatorname{sign}(\\nabla_x L(x^t))$ so its heading tracks curved boundaries. After each step, the **projection operator** $\\Pi_{x_0 + \\mathcal{S}_\\epsilon}$ clips each coordinate back into $[x_{0,i} - \\epsilon, x_{0,i} + \\epsilon]$, keeping every iterate inside the feasible $L_\\infty$ square $\\mathcal{S}_\\epsilon$. The crimson path therefore bends into the deeper red pocket and lifts the `PGD` loss bar cleanly above `FGSM`.",
      callout: "Notice how the crimson PGD path curves away from the FGSM corner to reach higher loss.",
      presetPatch: { view: "attack", epsilon: 0.35, pgdSteps: 12, startX: 0.55, startY: 0.80, robustWeight: 0 },
      visibleLayers: ["grid", "box", "fgsm", "pgd"],
      canvasStage: "pgd"
    },
    {
      id: "intro-5",
      kicker: "Saddle-Point Defense",
      title: "Adversarial Training & Margin Smoothness",
      body: "Finding stronger attacks enables stronger defenses through **min-max adversarial training** (a saddle-point objective). An inner PGD loop maximizes loss inside each sample's $\\epsilon$-box, while the outer training loop updates model weights to minimize that worst-case loss. Geometrically, this tames **Lipschitz sensitivity** $\\|\\nabla_x f\\|$, which measures how steeply the classifier logit $f(x)$ swings per unit input shift. In `Margin Defense` view, smoothing sharp sinusoidal wiggles into the purple boundary trades a small rise in nominal clean loss for major drops in the green robust PGD curve across the right $\\epsilon$-sweep.",
      callout: "Inspect the green robust loss curve falling below the dashed standard PGD curve.",
      presetPatch: { view: "defense", epsilon: 0.35, pgdSteps: 10, startX: 0.45, startY: 0.25, robustWeight: 0.75 },
      visibleLayers: ["grid", "box", "pgd", "sweep"],
      canvasStage: "defense"
    }
  ],

  steps: [
    {
      id: "step-1",
      title: "Single-Step FGSM Budget Stress",
      body: "Begin with a tight perturbation budget (`0.12`) around clean anchor $x_0$ at `(0.55, 0.80)`, where the entire dashed orange square sits mostly inside the blue safe class and both attack bars stay below the $\\ln(2)$ flip line. Raising the budget widens the axis-aligned box along both axes at once. Slide Epsilon Budget to at least `0.32` so the one-shot orange FGSM arrow leaps across the solid $p = 0.5$ boundary into the red region. Watch the `FGSM` bar on the right rise against `Clean` and the dashed $\\ln(2)$ threshold.",
      tryPrompt: "Increase epsilon budget to 0.32 or higher to push FGSM across the boundary.",
      whyExplanation:
        "Larger $\\epsilon$ scales the corner offset $\\epsilon \\operatorname{sign}(\\nabla_x L(x_0))$, allowing the frozen first-order gradient step to travel farther along each coordinate axis. Once the box crosses the $p = 0.5$ contour, true-class probability drops below `0.50`, pushing cross-entropy loss past $-\\ln(0.5) = \\ln(2) \\approx 0.693$.",
      takeaway:
        "FGSM takes a one-shot linear step to a corner of the L-infinity perturbation square.",
      presetPatch: { view: "attack", epsilon: 0.12, pgdSteps: 1, startX: 0.55, startY: 0.80, robustWeight: 0 },
      visibleControls: ["epsilon"],
      visibleLayers: ["grid", "box", "fgsm"],
      focusHandles: ["anchor"],
      goal: {
        prompt: "Raise epsilon budget to at least 0.32.",
        check: (sim: LabM9Sim) => sim.epsilon >= 0.32
      },
      microCheck: {
        question:
          "Why can single-step FGSM fail to find the worst-case adversarial example inside an $L_\\infty$ box?",
        options: [
          "It forbids perturbations along diagonal corners of the box",
          "It linearizes the loss at $x_0$ and can overshoot curved loss ridges",
          "It requires second-order Hessian inversion at every pixel",
          "It shrinks the perturbation radius to zero on non-linear models"
        ],
        correctIndex: 1,
        explanation:
          "FGSM evaluates the gradient only once at the clean point, so non-linear curvature inside the box can cause its full step to miss higher-loss regions."
      },
      formalization: {
        label: "Fast Gradient Sign Method",
        formula: "x_{\\text{FGSM}} = x_0 + \\epsilon \\operatorname{sign}(\\nabla_{x_0} L(f_\\theta(x_0), y))",
        citations: ["goodfellow2015fgsm", "lippe2025uvadlc"]
      }
    },
    {
      id: "step-2",
      title: "Multi-Step PGD Projected Ascent",
      bridgePages: [
        {
          id: "bridge-m9-2",
          kicker: "First-Order Universal Adversary",
          title: "Following Curvature Inside the Threat Set",
          body: "Curved boundaries cause the steepest loss direction at $x_0$ to differ from the best direction deeper inside the square. A single FGSM leap locks onto the first corner it sees. Often that leaves a much deeper pocket of misclassification untouched nearby. Splitting the ascent into many small projected steps lets PGD check its gradient compass repeatedly and follow the curve.",
          callout: "Increase PGD steps next to watch the crimson path turn away from the FGSM corner."
        }
      ],
      body: "Here the budget stays fixed at `0.35`. PGD begins at just `1` step, so it collapses onto the orange FGSM arrow that overshoots below the curved red pocket. Raise PGD Steps to at least `10` so the iterative solver takes smaller strides across the shaded square. Watch the crimson path bend away from the orange corner as the right `PGD` bar climbs above `FGSM`.",
      tryPrompt: "Increase PGD steps to 10 or more to trace the curved ascent path.",
      whyExplanation:
        "Breaking the ascent into small increments $\\alpha$ lets PGD recompute $\\operatorname{sign}(\\nabla_x L(x^t))$ at every visited state, while coordinate-wise clipping $\\Pi_{x_0 + \\mathcal{S}_\\epsilon}$ pins each update inside $[x_{0,i} - \\epsilon, x_{0,i} + \\epsilon]$. That repeated feedback steers around non-linear curvature to discover a stronger local maximum than a frozen corner jump.",
      takeaway:
        "Multi-step PGD adapts to curved loss landscapes and finds stronger adversaries than single-step FGSM.",
      presetPatch: { view: "attack", epsilon: 0.35, pgdSteps: 1, startX: 0.55, startY: 0.80, robustWeight: 0 },
      visibleControls: ["pgdSteps"],
      visibleLayers: ["grid", "box", "fgsm", "pgd"],
      focusHandles: ["anchor"],
      goal: {
        prompt: "Set PGD steps to at least 10.",
        check: (sim: LabM9Sim) => sim.pgdSteps >= 10
      },
      formalization: {
        label: "Projected Gradient Descent",
        formula: "x^{t+1} = \\Pi_{x_0 + \\mathcal{S}_\\epsilon}\\!\\left(x^t + \\alpha \\operatorname{sign}(\\nabla_{x^t} L(f_\\theta(x^t), y))\\right)",
        citations: ["madry2018pgd", "lippe2025uvadlc"]
      }
    },
    {
      id: "step-3",
      title: "Margin Distance vs. Class Flip",
      bridgePages: [
        {
          id: "bridge-m9-3",
          kicker: "Physical AI Margins",
          title: "Distance to Boundary Determines Robustness",
          body: "In real perception pipelines, safety hinges on geometric distance, or **margin**, from a clean sample to the nearest decision boundary. When the entire $L_\\infty$ box around $x_0$ clears the boundary, no allowed attack can invert the prediction. Smooth, normalized features from [Lab M.8](#lab=contrastive-infonce-adversarial-pgd) help keep logits steady under noise. Wide margins therefore defend against both sensor jitter and bounded patches.",
          callout: "Drag clean anchor x0 closer to the decision boundary or expand epsilon to trigger a flip."
        }
      ],
      body: "Clean anchor $x_0$ now sits deep inside the blue zone at `(0.75, 0.20)` with a modest budget (`0.20`). Because the whole orange square clears the $p = 0.5$ boundary, `Status` reads `Safe` and the `PGD` bar sits below $\\ln(2) \\approx 0.693$. Drag `Clean x0` leftward or widen Epsilon Budget until `PGD Loss` reaches at least `0.75`. Watch the readout switch from `Safe` to `Flipped` once the square touches red.",
      tryPrompt: "Drag Clean x0 toward the boundary or raise epsilon until PGD flips the class.",
      whyExplanation:
        "Safety under an $L_\\infty$ threat holds if and only if the margin condition $\\min_{\\|\\delta\\|_\\infty \\le \\epsilon} y \\cdot f_\\theta(x_0 + \\delta) > 0$ is satisfied everywhere inside the hypercube. Once the square intersects the $p = 0.5$ contour, the logit $f(x)$ changes sign and cross-entropy loss $-\\ln p$ crosses above $\\ln(2)$, proving a misclassifying perturbation exists.",
      takeaway:
        "Robustness holds only when the L-infinity threat box lies entirely within the clean margin.",
      presetPatch: { view: "attack", epsilon: 0.20, pgdSteps: 8, startX: 0.75, startY: 0.20, robustWeight: 0 },
      visibleControls: ["epsilon", "pgdSteps"],
      visibleLayers: ["grid", "box", "fgsm", "pgd"],
      focusHandles: ["anchor"],
      goal: {
        prompt: "Trigger a class flip with PGD loss at least 0.75.",
        check: (sim: LabM9Sim) => {
          const adv = computeFgsmVsPgd({
            epsilon: sim.epsilon,
            pgdSteps: sim.pgdSteps,
            startX: sim.startX,
            startY: sim.startY
          });
          return adv.pgdLoss >= 0.75;
        }
      },
      microCheck: {
        question:
          "Geometrically, when is a clean point $x_0$ completely safe against every possible $L_\\infty$ attack of budget $\\epsilon$?",
        options: [
          "Whenever single-step FGSM fails to flip the label",
          "When the clean loss at $x_0$ is below 1.0",
          "When the entire $L_\\infty$ hypercube around $x_0$ stays on the correct side of the boundary",
          "Only when the classifier uses zero hidden layers"
        ],
        correctIndex: 2,
        explanation:
          "True worst-case robustness requires that no point inside the $L_\\infty$ box crosses the decision boundary."
      },
      formalization: {
        label: "Adversarial Margin Condition",
        formula: "\\min_{\\|\\delta\\|_\\infty \\le \\epsilon} y \\cdot f_\\theta(x_0 + \\delta) > 0",
        citations: ["goodfellow2015fgsm", "madry2018pgd"]
      }
    },
    {
      id: "step-4",
      title: "Min-Max Adversarial Training Trade-off",
      bridgePages: [
        {
          id: "bridge-m9-4",
          kicker: "Saddle-Point Optimization",
          title: "Defending via Inner Maximization",
          body: "Standard training optimizes loss only on clean frames, leaving sharp boundary ripples that attackers exploit effortlessly. **Adversarial training** recasts learning as a **min-max** (saddle-point) game between attacker and defender. Inside the loop, PGD maximizes loss within the $L_\\infty$ box; outside, parameter updates $\\theta$ minimize that worst-case score. Over time, the classifier drops brittle local folds and flattens its loss surface.",
          callout: "Switch to Margin Defense and increase robust regularization to smooth the boundary."
        }
      ],
      body: "Now test how smoothing the classifier changes risk across every budget size. Switch Analysis Mode from `FGSM vs PGD` to `Margin Defense` to reveal the purple smoothed curve beside the dashed standard boundary. Slide Robust Regularization up to at least `0.65` to damp the sharp sinusoidal folds in the boundary. On the right $\\epsilon$-sweep, compare the solid green `Rob PGD` curve against the dashed orange standard curve alongside `Clean` loss.",
      tryPrompt: "Switch to Margin Defense and set robust regularization to 0.65 or higher.",
      whyExplanation:
        "Optimizing the min-max objective penalizes steep logit slopes and lowers the local **Lipschitz constant** $\\|\\nabla_x f\\|$, preventing tiny coordinate shifts from swinging predictions across $p = 0.5$. Damping high-frequency boundary folds pulls the worst-case PGD loss down across the entire $\\epsilon$-sweep, trading slight accuracy on tight nominal bends for stronger reliability under attack.",
      takeaway:
        "Adversarial training trades minor clean margin curvature for major reductions in worst-case PGD loss.",
      presetPatch: { view: "attack", epsilon: 0.35, pgdSteps: 10, startX: 0.45, startY: 0.25, robustWeight: 0.0 },
      visibleControls: ["view", "robustWeight", "epsilon"],
      visibleLayers: ["grid", "box", "pgd", "sweep"],
      focusHandles: ["anchor"],
      goal: {
        prompt: "Enable Margin Defense view and raise robust regularization to at least 0.65.",
        check: (sim: LabM9Sim) => sim.view === "defense" && sim.robustWeight >= 0.65
      },
      microCheck: {
        question:
          "What does the saddle-point objective $\\min_\\theta \\mathbb{E}[\\max_{\\|\\delta\\|_\\infty \\le \\epsilon} L(f_\\theta(x + \\delta), y)]$ accomplish?",
        options: [
          "It maximizes the perturbation radius until clean accuracy drops to zero",
          "It replaces gradient descent with exact second-order Newton steps",
          "It removes all non-linear activations from the neural network",
          "It trains parameters against worst-case inner perturbations to reduce adversarial vulnerability"
        ],
        correctIndex: 3,
        explanation:
          "Min-max adversarial training optimizes model weights against worst-case perturbations generated inside the threat ball."
      },
      formalization: {
        label: "Madry Min-Max Objective",
        formula: "\\min_\\theta \\mathbb{E}_{(x, y)} \\left[ \\max_{\\|\\delta\\|_\\infty \\le \\epsilon} L(f_\\theta(x + \\delta), y) \\right]",
        citations: ["madry2018pgd", "lippe2025uvadlc"]
      }
    }
  ],

  masteryQuiz: [
    {
      id: "quiz-1",
      title: "L-Infinity Threat Geometry",
      question:
        "What shape does an $L_\\infty$ perturbation budget $\\|x' - x_0\\|_\\infty \\le \\epsilon$ define in 2D input space?",
      options: [
        "An axis-aligned square of half-width $\\epsilon$ centered at $x_0$",
        "A circle of radius $\\epsilon$ centered at the origin",
        "An unbounded half-plane perpendicular to the gradient",
        "A single discrete point on the decision boundary"
      ],
      correctIndex: 0,
      hint: "Each coordinate is bounded independently by plus or minus epsilon.",
      explanation:
        "The $L_\\infty$ norm bounds the maximum absolute shift on every individual coordinate, forming an axis-aligned box."
    },
    {
      id: "quiz-2",
      title: "FGSM Curvature Limitation",
      question:
        "Why does multi-step PGD typically achieve higher adversarial loss than single-step FGSM on non-linear classifiers?",
      options: [
        "FGSM is restricted to modifying only one coordinate per sample",
        "FGSM relies on a single linear gradient evaluation at $x_0$ and can overshoot curved pockets",
        "PGD ignores the epsilon constraint box completely",
        "FGSM requires ground-truth test labels to compute any gradient"
      ],
      correctIndex: 1,
      hint: "Compare evaluating the gradient once versus re-evaluating at every small step.",
      explanation:
        "FGSM freezes the gradient direction at $x_0$, whereas PGD re-evaluates local gradients along the path and follows boundary curvature."
    },
    {
      id: "quiz-3",
      title: "Projection Step in PGD",
      question:
        "What is the exact role of the projection operator $\\Pi_{x_0 + \\mathcal{S}_\\epsilon}$ after each PGD update?",
      options: [
        "To normalize the classifier weights to unit Frobenius norm",
        "To convert the perturbation from $L_\\infty$ to $L_1$ sparsity",
        "To clip each coordinate back into $[x_{0,i} - \\epsilon, x_{0,i} + \\epsilon]$ so the budget is never violated",
        "To reset the iterate back to $x_0$ whenever loss increases"
      ],
      correctIndex: 2,
      hint: "Without projection, repeated steps of size alpha would leave the feasible threat set.",
      explanation:
        "Element-wise clipping projects any out-of-bounds iterate back onto the $L_\\infty$ box around $x_0$."
    },
    {
      id: "quiz-4",
      title: "Clean vs. Robust Trade-off",
      question:
        "Why can adversarial training slightly raise clean loss on nominal samples while dramatically reducing PGD attack loss?",
      options: [
        "Because adversarial training increases the perturbation budget $\\epsilon$ during evaluation",
        "Because PGD removes all decision boundaries from the feature space",
        "Because clean samples are excluded from the outer minimization objective",
        "Because smoothing high-curvature boundary pockets lowers gradient sensitivity at the cost of fitting sharp nominal wiggles"
      ],
      correctIndex: 3,
      hint: "Think about fitting sharp local boundary twists versus maintaining a smooth margin.",
      explanation:
        "Smoothing boundary curvature reduces input Lipschitz sensitivity and shrinks worst-case loss, trading away tight nominal boundary twists."
    },
    {
      id: "quiz-5",
      title: "Contrastive Features & Robustness",
      question:
        "How do the normalized representations studied in [Lab M.8](#lab=contrastive-infonce-adversarial-pgd) help resist adversarial attacks?",
      options: [
        "They remove the $L_\\infty$ constraint box from input space",
        "They encourage smoother Lipschitz-bounded feature geometry and wider class margins",
        "They force every input embedding to collapse to a single vector",
        "They guarantee zero classification error for arbitrarily large $\\epsilon$"
      ],
      correctIndex: 1,
      hint: "Recall how feature smoothness limits how fast logits change under small input shifts.",
      explanation:
        "Contrastive pre-training encourages uniform, Lipschitz-smooth representations with wider margins that resist small gradient-driven perturbations."
    }
  ],

  diveDeeper: [
    {
      id: "dd-1",
      title: "Linearity Hypothesis & Fast Gradient Sign Method",
      category: "theory",
      markdown:
        "Goodfellow et al. (2015) demonstrated that neural networks are vulnerable to adversarial examples not primarily from extreme non-linearity, but because high-dimensional dot products $w^\\top \\delta$ accumulate many tiny coordinate shifts $\\epsilon \\operatorname{sign}(w)$ constructively across dimensions. Even imperceptible per-pixel perturbations produce large logit swings when aligned with the gradient sign.",
      formula: "\\Delta (w^\\top x) = \\epsilon \\|w\\|_1",
      citations: ["goodfellow2015fgsm"]
    },
    {
      id: "dd-2",
      title: "Min-Max Saddle-Point Optimization & PGD",
      category: "theory",
      markdown:
        "Madry et al. (2018) unified adversarial attack and defense as a saddle-point problem: minimizing outer empirical risk over the worst-case inner perturbation in the threat ball. Multi-step PGD with random starts serves as a reliable first-order solver for the inner maximization, revealing when single-step FGSM underestimates true vulnerability.",
      formula: "\\min_\\theta \\mathbb{E}_{(x,y)}\\!\\left[\\max_{\\delta \\in \\mathcal{S}_\\epsilon} L(f_\\theta(x + \\delta), y)\\right]",
      citations: ["madry2018pgd"]
    },
    {
      id: "dd-3",
      title: "Connecting Contrastive Pre-Training and Robust Margins",
      category: "systems",
      markdown:
        "In perception pipelines for physical systems, Lipschitz regularization and self-supervised pre-training ([Lab M.8](#lab=contrastive-infonce-adversarial-pgd)) flatten brittle decision boundaries while preserving semantic margins. Auditing classifiers across an $\\epsilon$-sweep with multi-step PGD ensures safety margins hold under sensor noise and physical patch perturbations.",
      formula: "|f(x + \\delta) - f(x)| \\le L \\|\\delta\\|_\\infty",
      citations: ["lippe2025uvadlc", "madry2018pgd"]
    }
  ]
};
