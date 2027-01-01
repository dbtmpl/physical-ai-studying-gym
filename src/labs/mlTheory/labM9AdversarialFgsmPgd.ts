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
      id: "intro-0-overview",
      kicker: "Big Picture",
      title: "Overview: Adversarial FGSM & PGD",
      body: "Why can a tiny pattern of pixel tweaks invisible to the human eye make a confident neural network misread a stop sign? In this lab, you will explore the geometry of adversarial attacks and defenses: how square threat budgets frame allowed perturbations, why single-step FGSM leaps overshoot curved boundaries while multi-step PGD steers into deeper loss pockets, and how adversarial training smooths brittle ripples to widen safety margins.",
      callout: "Visualize curved 2D decision boundaries, L-infinity threat boxes, single-step FGSM overshoot, and multi-step PGD trajectories.",
      camera: { scale: 1.03 }
    },
    {
      id: "intro-1",
      kicker: "Safety-Critical Perception",
      title: "1. Imperceptible Perturbations Can Flip Predictions",
      body: "Start with a concrete scene: an autonomous car reads a clear red stop sign with 99 percent confidence. Unlike random camera static or rain, an **adversarial perturbation** $\\delta$ deliberately nudges every input coordinate uphill along the classifier's loss gradient. Notice the distinction: the physical sign did not change, so this flip is purely a neural decision-boundary artifact.\n\nLook at the left 2D input map right now. The solid black curve is the **decision boundary** where class probability equals $p = 0.5$, separating blue safe inputs ($p > 0.5$) from red misclassified inputs ($p < 0.5$). Blue `Clean x0` marks the clean sample inside a dashed orange square, beside a dashed orange `FGSM` arrow and a curved crimson `PGD` path. On the right, three bars compare `Clean`, `FGSM`, and `PGD` loss against the dashed flip line at $\\ln(2) \\approx 0.693$. Next, we unpack why the threat set is a square.",
      callout: "Deliberate gradient-aligned tweaks tiny enough to miss by eye can push inputs across curved neural decision boundaries.",
      presetPatch: { view: "attack", epsilon: 0.35, pgdSteps: 10, startX: 0.55, startY: 0.80, robustWeight: 0 },
      visibleLayers: ["grid", "box", "fgsm", "pgd"],
      canvasStage: "overview"
    },
    {
      id: "intro-2",
      kicker: "Threat Geometry",
      title: "2. The L-Infinity Box and the ln(2) Flip Threshold",
      body: "Slide 1 showed a dashed orange square framing every point an attacker can reach from clean anchor $x_0$. Why a square instead of a circle? To keep pixel changes visually invisible across an entire image, security audits cap every single coordinate independently between $-\\epsilon$ and $+\\epsilon$. We write that **threat budget** as the $L_\\infty$ norm $\\|\\delta\\|_\\infty = \\max_i |\\delta_i| \\le \\epsilon$. In 2D, capping $x$ and $y$ separately carves an **axis-aligned square**, while an $L_2$ Euclidean cap would carve a round disk.\n\nNow check the right-hand bar chart: why does the dashed flip line sit right at $\\ln(2) \\approx 0.693$? Recall from [Lab M.1](#lab=bayes-decision-kl-divergence) that binary cross-entropy loss equals $-\\ln p$ for the true class probability $p$.\n\nLet's gut-check two values: a confident correct prediction ($p = 1$) gives $-\\ln(1) = 0$ loss, while sitting right on the boundary ($p = 0.5$) gives $-\\ln(0.5) = \\ln(2) \\approx 0.693$. Whenever an attack pushes loss above that dashed line, true probability has dropped below `50%` and `Status` flips from `Safe` to `Flipped`. Next, we build the fastest one-shot attack inside this square.",
      callout: "Capping every coordinate independently by epsilon creates a square threat box, and crossing p = 0.5 pushes loss past ln(2).",
      presetPatch: { view: "attack", epsilon: 0.32, pgdSteps: 1, startX: 0.65, startY: 0.25, robustWeight: 0 },
      visibleLayers: ["grid", "box"],
      canvasStage: "threat"
    },
    {
      id: "intro-3",
      kicker: "Linear Approximation",
      title: "3. Single-Step FGSM Sign Ascent",
      body: "Slide 2 defined the orange square budget around $x_0$ and the $\\ln(2)$ flip line. How can an attacker search inside that square in a single cheap step? Evaluate the loss slope $\\nabla_x L(x_0)$ once at the clean point, keep only the sign (`+1` or `-1`) along each axis so every coordinate moves uphill, and jump the full distance $\\epsilon$ straight to one corner: $x_{\\mathrm{FGSM}} = x_0 + \\epsilon \\operatorname{sign}(\\nabla_x L(x_0))$. This one-shot leap is called the **Fast Gradient Sign Method (FGSM)**.\n\nWhy does FGSM work well on flat boundaries yet fool naive security audits? If the boundary is nearly straight, jumping to the gradient-sign corner maximizes linear loss increase in one backward pass. Now look closely at the curved sinusoidal pocket near `(0.55, 0.80)` on screen.\n\nBecause FGSM freezes its compass direction at $x_0$, its straight orange leap overshoots right past the deepest red pocket. Relying on FGSM alone can therefore create a false sense of security. Next, we let the attacker re-check its compass along the way.",
      callout: "FGSM linearizes the loss once at x0 and jumps to a corner, which can overshoot curved decision-boundary pockets.",
      presetPatch: { view: "attack", epsilon: 0.35, pgdSteps: 1, startX: 0.55, startY: 0.80, robustWeight: 0 },
      visibleLayers: ["grid", "box", "fgsm"],
      canvasStage: "fgsm"
    },
    {
      id: "intro-4",
      kicker: "Iterative Adversary",
      title: "4. Multi-Step PGD Projected Ascent",
      body: "Slide 3 showed how FGSM's blind one-shot leap overshoots curved pockets inside the orange square. How do we follow a curving hillside instead? Take $T$ small uphill strides of size $\\alpha$, re-checking the fresh local gradient sign at every dot $x^t$ so the path steers smoothly around bends in the loss surface.\n\nWhat keeps those repeated strides from wandering outside the allowed $\\epsilon$-budget? After every stride, a **projection operator** $\\Pi_{x_0 + \\mathcal{S}_\\epsilon}$ clips each coordinate back into $[x_{0,i} - \\epsilon, x_{0,i} + \\epsilon]$, pinning every dot inside the orange $L_\\infty$ square $\\mathcal{S}_\\epsilon$. Packing both steps together gives **Projected Gradient Descent (PGD)**: $x^{t+1} = \\Pi_{x_0 + \\mathcal{S}_\\epsilon}\\!(x^t + \\alpha \\operatorname{sign}(\\nabla_{x^t} L(x^t)))$.\n\nGut-check the $T = 1$ limit: one full-size step reduces right back to FGSM. Look at the left canvas at `12` steps: the crimson PGD path bends away from the overshot orange corner into the deeper red pocket, lifting the right-hand `PGD` bar clearly above `FGSM`. Next, we turn this strong attack into a strong defense.",
      callout: "Re-evaluating local gradients and clipping back into the $L_\\infty$ square lets PGD curve into deeper red loss pockets.",
      presetPatch: { view: "attack", epsilon: 0.35, pgdSteps: 12, startX: 0.55, startY: 0.80, robustWeight: 0 },
      visibleLayers: ["grid", "box", "fgsm", "pgd"],
      canvasStage: "pgd"
    },
    {
      id: "intro-5",
      kicker: "Saddle-Point Defense",
      title: "5. Adversarial Training and Smooth Margin Defense",
      body: "Slides 3 and 4 built an iterative adversary that hunts down curved pockets inside the threat box. How do engineers harden a perception model against worst-case perturbations? Turn learning into a two-player game called **min-max adversarial training**: $\\min_\\theta \\mathbb{E}[\\max_{\\|\\delta\\|_\\infty \\le \\epsilon} L(f_\\theta(x + \\delta), y)]$. An inner PGD loop finds the worst perturbation inside each sample's $\\epsilon$-box, while the outer loop updates weights $\\theta$ to minimize that worst-case loss.\n\nGeometrically, this saddle-point game tames the classifier's **Lipschitz sensitivity** $\\|\\nabla_x f\\|$, which bounds how fast the class logit $f(x)$ swings per unit input shift. Look at `Margin Defense` view on screen: smoothing the sharp sinusoidal ripples of the dashed standard boundary into the calmer purple robust boundary makes inputs much harder to flip.\n\nNotice the honest tradeoff on the right $\\epsilon$-sweep: nominal clean loss rises slightly where tight bends were smoothed, while green robust PGD loss drops far below the dashed standard curve across every budget. Next, test attacks and defenses yourself.",
      callout: "Adversarial training trades slight nominal boundary curvature for dramatically lower worst-case PGD loss across all budgets.",
      presetPatch: { view: "defense", epsilon: 0.35, pgdSteps: 10, startX: 0.45, startY: 0.25, robustWeight: 0.75 },
      visibleLayers: ["grid", "box", "pgd", "sweep"],
      canvasStage: "defense"
    }
  ],

  steps: [
    {
      id: "step-1",
      title: "Single-Step FGSM Budget Stress",
      body: "Start with a tight perturbation budget ($\\epsilon = 0.12$) around blue `Clean x0` at `(0.55, 0.80)`. The dashed orange $L_\\infty$ square stays cleanly inside the blue class, and both attack bars sit far below the dashed $\\ln(2) \\approx 0.693$ flip line. Because PGD is set to one step here, FGSM and PGD land on the exact same corner.\n\nAn auditor inspects this safe baseline and claims that because `Clean x0` sits comfortably inside the blue region, single-step sign ascent cannot push it deeply across the curved $p = 0.5$ contour at moderate budgets. Stress-test that claim by finding a threat budget where the one-shot FGSM jump breaches clearly into the misclassified red region.",
      tryPrompt: "Stress-test the auditor's margin claim by finding an $L_\\infty$ threat budget where single-step FGSM breaches deep across the curved boundary past the $\\ln(2)$ flip line.",
      whyExplanation:
        "You just stressed a classifier's local margin with single-step sign ascent. Growing $\\epsilon$ lengthens the frozen corner displacement $\\epsilon \\operatorname{sign}(\\nabla_x L(x_0))$ equally along both axes.\n\nOnce that corner crosses the $p = 0.5$ contour, true-class probability drops below `0.50` and cross-entropy loss $-\\ln p$ crosses above $\\ln(2) \\approx 0.693$. FGSM costs just one backward pass, yet its frozen tangent remains blind to curved pockets inside the box.",
      takeaway:
        "FGSM takes one frozen gradient-sign leap to a corner of the $L_\\infty$ box, flipping predictions once that corner crosses the $p = 0.5$ boundary.",
      presetPatch: { view: "attack", epsilon: 0.12, pgdSteps: 1, startX: 0.55, startY: 0.80, robustWeight: 0 },
      visibleControls: ["epsilon"],
      visibleLayers: ["grid", "box", "fgsm"],
      focusHandles: ["anchor"],
      goal: {
        prompt: "Find an $L_\\infty$ threat budget where a single-step FGSM jump breaches clearly across the curved boundary deep into the red region.",
        hint: "For a fixed anchor $x_0$, the $L_\\infty$ square has half-width $\\epsilon$: how large must that half-width grow before the gradient-sign corner $x_0 + \\epsilon\\operatorname{sign}(\\nabla_x L(x_0))$ crosses the black $p = 0.5$ contour?",
        check: (sim: LabM9Sim) => sim.epsilon >= 0.32
      },
      microCheck: {
        question:
          "A perception team audits a curved neural classifier using only single-step FGSM and sees moderate loss. Why can that audit dangerously underestimate real adversarial vulnerability inside the exact same $L_\\infty$ box?",
        options: [
          "FGSM is constrained to move along only one coordinate axis at a time instead of diagonally",
          "FGSM freezes its gradient direction once at $x_0$, so its straight corner leap can overshoot curved pockets where an iterative attack reaches much higher loss",
          "FGSM uses an $L_2$ spherical projection that leaves the corners of the $L_\\infty$ square unreachable",
          "FGSM clips its step size to half of $\\epsilon$ whenever the boundary has nonzero curvature"
        ],
        correctIndex: 1,
        hint: "What happens when a single compass reading frozen at $x_0$ is followed straight across a hillside whose slope bends sharply inside the $\\epsilon$-box?",
        explanation:
          "Because FGSM trusts the first-order tangent $\\operatorname{sign}(\\nabla_x L(x_0))$ all the way to a corner, strong boundary curvature inside the square causes it to overshoot deeper loss ridges that multi-step PGD discovers."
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
          body: "In Step 1, expanding the $L_\\infty$ square pushed single-step FGSM across the boundary, yet its straight arrow still overshot below the deepest red pocket. On curved nonlinear boundaries, the steepest uphill direction at $x_0$ rarely points straight toward the worst spot deeper inside the box.\n\n**Projected Gradient Descent (PGD)** solves this by taking many small uphill strides of size $\\alpha$, re-checking the local gradient sign at every dot, and clipping each coordinate back inside $[x_{0,i} - \\epsilon, x_{0,i} + \\epsilon]$. That repeated feedback lets PGD trace curved ridges reliably, making multi-step PGD the standard first-order stress test. Next, test iterative refinement yourself.",
          callout: "Re-checking the gradient across many small projected steps lets PGD steer around curvature that tricks FGSM."
        }
      ],
      body: "Here the orange $L_\\infty$ square stays fixed at $\\epsilon = 0.35$ around `(0.55, 0.80)`, where the decision boundary bends sharply. Starting with a single coarse step, `PGD` lands right on top of the orange `FGSM` corner and both right-hand loss bars tie.\n\nA teammate sees those matching bars and claims that because the allowed square $\\mathcal{S}_\\epsilon$ is already fixed, taking extra gradient steps inside the same box cannot find any higher loss than jumping straight to the gradient-sign corner. Falsify their claim without changing the threat budget.",
      tryPrompt: "Without changing the threat budget $\\epsilon$, falsify the corner-optimality claim by discovering a strictly higher-loss adversary inside the same $L_\\infty$ square.",
      whyExplanation:
        "You just refuted corner optimality on curved loss surfaces. Splitting the climb into small steps $\\alpha$ lets PGD re-evaluate $\\operatorname{sign}(\\nabla_x L(x^t))$ at every intermediate dot while coordinate-wise clipping $\\Pi_{x_0 + \\mathcal{S}_\\epsilon}$ enforces the exact same $L_\\infty$ box, steering into the deeper red pocket that FGSM overshot.\n\nThe honest systems cost is compute: $T$ inner PGD steps require $T$-times as many backward passes as single-step FGSM.",
      takeaway:
        "Multi-step PGD adapts to boundary curvature inside the exact same threat box, uncovering stronger worst-case adversaries than single-step FGSM.",
      presetPatch: { view: "attack", epsilon: 0.35, pgdSteps: 1, startX: 0.55, startY: 0.80, robustWeight: 0 },
      visibleControls: ["pgdSteps"],
      visibleLayers: ["grid", "box", "fgsm", "pgd"],
      focusHandles: ["anchor"],
      goal: {
        prompt: "Discover a stronger worst-case adversary inside the fixed $\\epsilon = 0.35$ square using a fine multi-step projected ascent.",
        hint: "Why does the gradient sign evaluated once at $x_0$ stop pointing uphill once the path enters a curved sinusoidal bend, and how does taking many smaller projected steps overcome that?",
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
          body: "Steps 1 and 2 showed how FGSM and PGD hunt for high loss inside a fixed box. Now switch from attacker to safety engineer: what geometric property makes a clean prediction genuinely safe? The answer is its **margin**, the distance from $x_0$ to the nearest point on the decision boundary.\n\nIf the entire $L_\\infty$ square around $x_0$ stays strictly inside the blue region without touching the $p = 0.5$ curve, then no perturbation inside the budget can flip the class. Smooth, evenly spread representations like those from contrastive InfoNCE in [Lab M.8](#lab=contrastive-infonce-adversarial-pgd) help widen these margins. Next, test the exact moment a margin breaks.",
          callout: "A clean prediction is certified safe under budget $\\epsilon$ if and only if its entire $L_\\infty$ square clears the decision boundary."
        }
      ],
      body: "Clean anchor `Clean x0` starts deep inside the blue zone at `(0.75, 0.20)` with a modest budget ($\\epsilon = 0.20$). The entire dashed orange square sits clear of the black $p = 0.5$ boundary, so `Status` reads `Safe` and `PGD` loss stays well below $\\ln(2) \\approx 0.693$.\n\nWorst-case safety depends jointly on the clean sample's margin distance to the boundary and the attacker's perturbation radius $\\epsilon$. Probe that margin threshold until the threat box intersects the misclassified red region and PGD flips `Status` from `Safe` to `Flipped` with loss at least `0.75`.",
      tryPrompt: "Probe the interplay between boundary margin and threat radius to reach a regime where PGD breaches $p = 0.5$ and flips the predicted class cleanly past $\\ln(2)$.",
      whyExplanation:
        "You just demonstrated the exact geometric threshold of worst-case robustness: safety holds if and only if $\\min_{\\|\\delta\\|_\\infty \\le \\epsilon} y \\cdot f_\\theta(x_0 + \\delta) > 0$ across the entire hypercube. The instant the $L_\\infty$ box crosses the $p = 0.5$ boundary, the logit changes sign and cross-entropy loss $-\\ln p$ climbs past $\\ln(2)$.\n\nKeep in mind an important asymmetry: a successful PGD flip proves unsafety by counterexample, whereas failing to flip is never a formal mathematical certificate.",
      takeaway:
        "Worst-case robustness holds only when the entire $L_\\infty$ threat box stays strictly inside the clean decision margin.",
      presetPatch: { view: "attack", epsilon: 0.20, pgdSteps: 8, startX: 0.75, startY: 0.20, robustWeight: 0 },
      visibleControls: ["epsilon", "pgdSteps"],
      visibleLayers: ["grid", "box", "fgsm", "pgd"],
      focusHandles: ["anchor"],
      goal: {
        prompt: "Breach the clean safety margin so the threat box intersects the red region and PGD flips the predicted label past loss `0.75`.",
        hint: "What geometric relationship between the distance from `Clean x0` to the black $p = 0.5$ boundary and the box half-width $\\epsilon$ allows a point inside the square to enter the red region?",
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
          "A robot vision classifier achieves tiny clean loss (`0.05`) on a stop-sign frame $x_0$, and single-step FGSM fails to flip the label. Under what geometric condition is $x_0$ truly guaranteed safe against every possible $L_\\infty$ attack of budget $\\epsilon$?",
        options: [
          "Whenever both clean loss stays below `0.10` and single-step FGSM leaves the predicted label unchanged",
          "Whenever the input gradient norm $\\|\\nabla_x L(x_0)\\|_\\infty$ is smaller than `1.0` at $x_0$",
          "Only when the entire $L_\\infty$ hypercube $\\{x_0 + \\delta : \\|\\delta\\|_\\infty \\le \\epsilon\\}$ lies strictly on the correct side of the decision boundary",
          "Whenever 10-step PGD from $x_0$ without random restarts stays below $\\ln(2)$"
        ],
        correctIndex: 2,
        hint: "What must be true of *every* point $x_0 + \\delta$ with $\\|\\delta\\|_\\infty \\le \\epsilon$, not just the single corner checked by FGSM or one empirical restart?",
        explanation:
          "Low clean loss and passing FGSM (or even one PGD restart) cannot rule out an unseen curved pocket inside the box. True worst-case robustness requires $\\min_{\\|\\delta\\|_\\infty \\le \\epsilon} y \\cdot f_\\theta(x_0 + \\delta) > 0$ across the entire hypercube."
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
          body: "In Step 3, a crisp rippled boundary let even a modest $L_\\infty$ box flip nearby points. Standard training only minimizes clean loss, leaving steep boundary pockets that attackers exploit with ease.\n\n**Adversarial training** turns learning into a **min-max** (saddle-point) game between attacker and defender. Inside every step, PGD maximizes loss inside the $L_\\infty$ square; outside, model weights $\\theta$ update to minimize that worst-case loss. Over time, the classifier sheds brittle folds and lowers its input Lipschitz slope. Next, test Margin Defense and inspect the clean-versus-robust tradeoff.",
          callout: "Minimizing worst-case inner PGD loss flattens brittle boundary ripples into a smoother, more resilient margin."
        }
      ],
      body: "Now test how smoothing the classifier reshapes adversarial risk across an entire sweep of perturbation budgets. At the current unregularized baseline, sharp sinusoidal ripples let 10-step PGD inflict heavy worst-case loss at $\\epsilon = 0.35$.\n\nAn engineer claims that robust regularization can slash worst-case PGD loss across the full $\\epsilon$-sweep completely for free without nudging nominal clean loss upward at all. Switch into `Margin Defense` and probe a strongly regularized boundary to test both halves of their claim: how much `Rob PGD` drops across the sweep and what happens to `Clean` loss.",
      tryPrompt: "Switch to Margin Defense and probe a strongly regularized smooth boundary to inspect both worst-case PGD reduction and the clean-loss tradeoff.",
      whyExplanation:
        "You just uncovered the clean-versus-robust Pareto frontier of min-max adversarial training. Regularizing against worst-case inner perturbations suppresses steep logit gradients and lowers the local **Lipschitz constant** $\\|\\nabla_x f\\|$, so bounded coordinate shifts can no longer swing predictions across $p = 0.5$.\n\nFlattening the sinusoidal ripples slashes green `Rob PGD` loss across every $\\epsilon$ while trading away a modest rise in nominal clean loss where tight bends were smoothed.",
      takeaway:
        "Adversarial training flattens high-curvature boundary ripples, trading slight nominal clean loss for large reductions in worst-case PGD risk.",
      presetPatch: { view: "attack", epsilon: 0.35, pgdSteps: 10, startX: 0.45, startY: 0.25, robustWeight: 0.0 },
      visibleControls: ["view", "robustWeight", "epsilon"],
      visibleLayers: ["grid", "box", "pgd", "sweep"],
      focusHandles: ["anchor"],
      goal: {
        prompt: "Enable Margin Defense and reach a strongly smoothed robust boundary whose green PGD sweep drops decisively below the standard attack curve.",
        hint: "How does lowering the classifier's input Lipschitz slope $\\|\\nabla_x f\\|$ and flattening boundary ripples reduce worst-case loss inside an $\\epsilon$-box, and which view exposes the smoothing tradeoff?",
        check: (sim: LabM9Sim) => sim.view === "defense" && sim.robustWeight >= 0.65
      },
      microCheck: {
        question:
          "To cut the `10x` training overhead of 10-step PGD adversarial training, a team trains with naive single-step FGSM instead. Halfway through training, FGSM accuracy suddenly jumps to `99%` while multi-step PGD accuracy collapses to `0%`. What happened?",
        options: [
          "The optimizer reached the exact global saddle point of Madry's min-max objective",
          "The decision boundary flattened to zero Lipschitz slope, making all attacks impossible",
          "The learning rate decayed to zero before the projection operator could clip the box",
          "The network suffered catastrophic overfitting, forming sharp local boundary kinks around clean points so single-step FGSM overshoots into safe zones while multi-step PGD easily flips them"
        ],
        correctIndex: 3,
        hint: "How can a network cheat a one-shot frozen-gradient FGSM attacker without actually widening its true safety margin against multi-step PGD?",
        explanation:
          "Naive FGSM adversarial training can cheat by creating sharp local kinks that distort $\\nabla_x L(x_0)$ so FGSM's single jump overshoots back into the safe class, while multi-step PGD follows the curved surface into an immediate misclassification."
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
      title: "Dual Norms: L-Infinity vs L2 Logit Swing",
      question:
        "For a linear classifier with 2D weight vector $w = (3, 4)$ and budget $\\epsilon = 0.1$, what is the maximum logit increase $w^\\top \\delta$ achievable under an $L_\\infty$ box ($\\|\\delta\\|_\\infty \\le 0.1$) compared to an $L_2$ disk ($\\|\\delta\\|_2 \\le 0.1$)?",
      options: [
        "`0.70` under $L_\\infty$ ($\\epsilon \\|w\\|_1$) versus `0.50` under $L_2$ ($\\epsilon \\|w\\|_2$), because every coordinate can move $\\pm 0.1$ simultaneously in the $L_\\infty$ square",
        "`0.50` under both norms because the maximum perturbation along any axis is `0.1`",
        "`0.40` under $L_\\infty$ versus `0.70` under $L_2$, because circles enclose squares of equal radius",
        "`0.30` under $L_\\infty$ because only the smallest weight coordinate can be perturbed"
      ],
      correctIndex: 0,
      hint: "When you compare $\\epsilon \\|w\\|_1 = 0.1(|3| + |4|)$ for the $L_\\infty$ dual norm against $\\epsilon \\|w\\|_2 = 0.1\\sqrt{3^2 + 4^2}$ for the $L_2$ dual norm, which is larger?",
      explanation:
        "By dual norms, $\\max_{\\|\\delta\\|_\\infty \\le \\epsilon} w^\\top \\delta = \\epsilon \\|w\\|_1 = 0.1(3 + 4) = 0.70$ at corner $(+0.1, +0.1)$, whereas $\\max_{\\|\\delta\\|_2 \\le \\epsilon} w^\\top \\delta = \\epsilon \\|w\\|_2 = 0.1(5) = 0.50$. In $d$ dimensions, $L_\\infty$ scales as $\\sqrt{d}$ times larger than $L_2$."
    },
    {
      id: "quiz-2",
      title: "Why PGD Beats FGSM Without Leaving the Box",
      question:
        "A student notices that 10-step PGD uses step size $\\alpha = 0.06$ at budget $\\epsilon = 0.35$, sees $10 \\times 0.06 = 0.60 > 0.35$, and concludes PGD beats FGSM only because it walks outside the $\\epsilon$-square. What flaw is in their reasoning?",
      options: [
        "PGD actually uses step size $\\alpha = \\epsilon / 100$ so it never even reaches the box boundary",
        "After every step, $\\Pi_{x_0 + \\mathcal{S}_\\epsilon}$ clamps every coordinate back inside $[x_{0,i} - \\epsilon, x_{0,i} + \\epsilon]$, so PGD stays strictly inside the same square and wins by re-evaluating local gradients around curves",
        "FGSM modifies only one coordinate while PGD modifies both coordinates simultaneously",
        "PGD updates the classifier weights $\\theta$ during the attack while keeping $x$ fixed"
      ],
      correctIndex: 1,
      hint: "What does the projection operator $\\Pi_{x_0 + \\mathcal{S}_\\epsilon}$ enforce after every single PGD step $x^t + \\alpha \\operatorname{sign}(\\nabla_{x^t} L)$?",
      explanation:
        "Setting $T\\alpha \\approx 1.5\\epsilon$ lets PGD traverse across the box width $2\\epsilon$ while the coordinate-wise clamp $\\Pi_{x_0 + \\mathcal{S}_\\epsilon}$ guarantees every iterate obeys $\\|x^t - x_0\\|_\\infty \\le \\epsilon$. PGD outperforms FGSM strictly because it adapts to local curvature."
    },
    {
      id: "quiz-3",
      title: "High Confidence vs True Margin Distance",
      question:
        "A binary logistic classifier outputs a confident logit $f(x_0) = 3.5$ (tiny clean loss `0.03`) at a clean camera input $x_0$, yet its input gradient has large norm $\\|\\nabla_x f(x_0)\\|_1 = 25$. Using the first-order $L_\\infty$ distance estimate $d_\\infty \\approx |f(x_0)| / \\|\\nabla_x f(x_0)\\|_1$, what should a safety auditor conclude?",
      options: [
        "The point is guaranteed safe up to $\\epsilon = 3.5$ because logit magnitude equals input margin",
        "The point cannot flip under any $L_\\infty$ attack because clean loss `0.03` is far below $\\ln(2)$",
        "Despite tiny clean loss, the steep slope places the boundary roughly $3.5 / 25 = 0.14$ away in $L_\\infty$, so a modest perturbation $\\epsilon \\approx 0.15$ can already flip the label",
        "The projection operator $\\Pi_{x_0 + \\mathcal{S}_\\epsilon}$ will shrink the gradient norm to `1.0`"
      ],
      correctIndex: 2,
      hint: "Divide the logit $|f(x_0)| = 3.5$ by the steepest-ascent rate $\\|\\nabla_x f(x_0)\\|_1 = 25$: how small is the resulting $L_\\infty$ distance to $f = 0$?",
      explanation:
        "Raw softmax confidence or clean loss ignores how fast the logit changes with $x$. Dividing $|f(x_0)| = 3.5$ by $\\|\\nabla_x f(x_0)\\|_1 = 25$ reveals an $L_\\infty$ margin of only `0.14`, illustrating why steep Lipschitz slopes create brittle high-confidence predictions."
    },
    {
      id: "quiz-4",
      title: "Clean vs Robust Accuracy Trade-off",
      question:
        "When adversarial training smooths a classifier's decision boundary, why can nominal clean loss rise slightly on tight bends even as worst-case PGD loss plunges across all $\\epsilon$?",
      options: [
        "Because adversarial training doubles the test-time budget $\\epsilon$ automatically during evaluation",
        "Because min-max training discards true class labels $y$ from the outer minimization loop",
        "Because Danskin's theorem forbids updating weights whenever clean loss is already below $\\ln(2)$",
        "Because lowering input Lipschitz sensitivity removes brittle high-curvature pockets that PGD exploits, at the cost of hugging tight nominal bends less aggressively"
      ],
      correctIndex: 3,
      hint: "Compare how a steep, rippled boundary versus a smoother, lower-Lipschitz boundary treats tight clean bends versus worst-case shifts inside an $\\epsilon$-box?",
      explanation:
        "Suppressing steep input slopes $\\|\\nabla_x f\\|$ eliminates fragile high-curvature pockets that multi-step PGD exploits, slashing worst-case risk across the $\\epsilon$-sweep while modestly relaxing aggressive nominal fits."
    },
    {
      id: "quiz-5",
      title: "Cross-Entropy Loss at the Decision Flip Line",
      question:
        "Under an $L_\\infty$ attack, a binary classifier's predicted probability for the true class drops from `0.90` down to `0.40`. How does its binary cross-entropy loss $L = -\\ln p$ compare against the dashed $\\ln(2) \\approx 0.693$ flip threshold?",
      options: [
        "Loss rises to `0.60`, staying safely below `0.693` so the predicted class has not flipped",
        "Loss climbs to $-\\ln(0.40) \\approx 0.916 > 0.693$, confirming that $p < 0.50$ and the predicted class has flipped",
        "Loss equals `0.40`, matching the remaining true-class probability directly",
        "Loss caps at $\\ln(2) \\approx 0.693$ because binary cross-entropy cannot exceed one flip unit"
      ],
      correctIndex: 1,
      hint: "Since $-\\ln(0.50) = \\ln(2) \\approx 0.693$ marks the exact $p = 0.50$ boundary, is $-\\ln(0.40)$ larger or smaller than `0.693`?",
      explanation:
        "Binary cross-entropy $-\\ln p$ is strictly decreasing in $p$. At $p = 0.50$, $-\\ln(0.50) = \\ln(2) \\approx 0.693$; dropping further to $p = 0.40$ pushes loss up to $-\\ln(0.40) \\approx 0.916 > 0.693$, confirming a class flip."
    }
  ],

  diveDeeper: [
    {
      id: "dd-intro-1",
      slideIds: ["intro-0-overview", "intro-1"],
      title: "High-Dimensional Linearity and Cumulative Dot-Product Amplification",
      category: "theory",
      markdown: "Goodfellow et al. (2015) showed that adversarial vulnerability is not primarily a quirk of extreme overfitting or exotic nonlinearity; it arises even in simple linear models in high dimensions. For a weight vector $w \\in \\mathbb{R}^d$, choosing $\\delta = \\epsilon \\operatorname{sign}(w)$ satisfies $\\|\\delta\\|_\\infty = \\epsilon$ yet shifts the activation by $w^\\top \\delta = \\epsilon \\|w\\|_1 \\approx \\epsilon d \\bar{w}$. Across thousands of image pixels, tiny imperceptible per-pixel tweaks add up constructively into a massive logit swing.",
      formula: "w^\\top (x + \\epsilon \\operatorname{sign}(w)) = w^\\top x + \\epsilon \\|w\\|_1",
      citations: ["goodfellow2015fgsm"]
    },
    {
      id: "dd-intro-2",
      slideId: "intro-2",
      title: "Dual Norms, L-p Threat Balls, and Cross-Entropy Flip Thresholds",
      category: "theory",
      markdown: "Maximizing a linear approximation $g^\\top \\delta$ subject to $\\|\\delta\\|_p \\le \\epsilon$ is solved by the dual norm $\\|g\\|_q$ where $1/p + 1/q = 1$. For $L_\\infty$ ($p = \\infty$), the dual norm is $L_1$ and the maximizer is $\\delta^* = \\epsilon \\operatorname{sign}(g)$; for $L_2$ ($p = 2$), the maximizer is $\\delta^* = \\epsilon g / \\|g\\|_2$. In binary logistic loss $L(x) = \\ln(1 + e^{-y f(x)})$, the flip condition $y f(x) < 0$ is identically equivalent to $L(x) > \\ln(2) \\approx 0.6931$.",
      formula: "\\max_{\\|\\delta\\|_\\infty \\le \\epsilon} g^\\top \\delta = \\epsilon \\|g\\|_1, \\qquad y f(x) < 0 \\iff \\ln(1 + e^{-y f(x)}) > \\ln 2",
      citations: ["goodfellow2015fgsm", "lippe2025uvadlc"]
    },
    {
      id: "dd-intro-3",
      slideId: "intro-3",
      title: "First-Order Taylor Approximation Error and Gradient Masking",
      category: "theory",
      markdown: "FGSM assumes the second-order Hessian curvature term $\\frac{1}{2} \\delta^\\top H(x_0) \\delta$ is negligible across the box $[-\\epsilon, \\epsilon]^d$. When a decision boundary bends sharply inside the box (or when a naive defense induces **obfuscated gradients** with locally shattered slopes), the first-order tangent at $x_0$ points toward a low-loss corner while nearby points yield severe misclassification. Evaluating models solely with FGSM therefore creates a well-known false sense of robustness.",
      formula: "L(x_0 + \\delta) = L(x_0) + \\nabla L(x_0)^\\top \\delta + \\frac{1}{2}\\delta^\\top H(x_0) \\delta + \\mathcal{O}(\\|\\delta\\|^3)",
      citations: ["goodfellow2015fgsm", "madry2018pgd"]
    },
    {
      id: "dd-intro-4",
      slideId: "intro-4",
      title: "PGD With Random Restarts as a Universal First-Order Adversary",
      category: "architecture",
      markdown: "Madry et al. (2018) framed multi-step PGD (also known as $L_\\infty$ steepest ascent with box projection) with random initialization inside $x_0 + \\mathcal{S}_\\epsilon$ as a universal first-order adversary: any network robust against multi-start PGD tends to resist other first-order attacks within the same budget. Choosing step size $\\alpha \\approx 1.5\\epsilon / T$ to $2.5\\epsilon / T$ allows iterates to traverse the entire width $2\\epsilon$ of the square while still resolving fine local curvature.",
      formula: "x^0 \\sim \\mathcal{U}(x_0 + \\mathcal{S}_\\epsilon), \\quad x^{t+1} = \\operatorname{clip}_{[x_0 - \\epsilon, x_0 + \\epsilon]}\\!\\left(x^t + \\alpha \\operatorname{sign}(\\nabla_{x^t} L)\\right)",
      citations: ["madry2018pgd"]
    },
    {
      id: "dd-intro-5",
      slideId: "intro-5",
      title: "Danskin's Theorem and Why Inner PGD Justifies Outer Weight Updates",
      category: "theory",
      markdown: "Adversarial training minimizes the nonsmooth worst-case risk $\\rho(\\theta) = \\mathbb{E}[\\max_{\\delta \\in \\mathcal{S}_\\epsilon} L(f_\\theta(x+\\delta), y)]$. By **Danskin's theorem**, whenever the inner maximizer $\\delta^*(\\theta)$ is unique, the gradient of the outer worst-case objective equals the ordinary parameter gradient evaluated at that maximizer: $\\nabla_\\theta \\max_\\delta L(\\theta, x+\\delta) = \\nabla_\\theta L(\\theta, x+\\delta^*)$. Running inner PGD to approximate $\\delta^*$ and backpropagating through $\\theta$ at $x + \\delta^*$ therefore performs principled saddle-point descent.",
      formula: "\\nabla_\\theta \\left(\\max_{\\delta \\in \\mathcal{S}_\\epsilon} L(f_\\theta(x + \\delta), y)\\right) = \\nabla_\\theta L(f_\\theta(x + \\delta^*), y)",
      citations: ["madry2018pgd", "lippe2025uvadlc"]
    },
    {
      id: "dd-step-1",
      slideId: "step-1",
      title: "Catastrophic Overfitting in Naive Single-Step FGSM Training",
      category: "systems",
      markdown: "Because running $T = 10$ inner PGD steps multiplies training cost by roughly $10\\times$, engineers often try training with single-step FGSM instead. Without random initialization or small step damping, FGSM training suffers **catastrophic overfitting**: the model learns sharp local boundary kinks right around clean samples so FGSM overshoots into safe zones, driving FGSM accuracy to `99%` while multi-step PGD accuracy suddenly collapses to `0%`.",
      formula: "L_{\\mathrm{FGSM}}(x_0) \\ll \\max_{\\|\\delta\\|_\\infty \\le \\epsilon} L(x_0 + \\delta)",
      citations: ["goodfellow2015fgsm", "madry2018pgd"]
    },
    {
      id: "dd-bridge-m9-2",
      slideId: "bridge-m9-2",
      title: "Step-Size Schedules and Iteration Budgets in PGD Audits",
      category: "systems",
      markdown: "In safety audits, PGD strength depends heavily on both iteration count $T$ and step size $\\alpha$. If $\\alpha$ is too large relative to $\\epsilon$, iterates bounce back and forth between opposing walls of the hypercube without settling into narrow curved pockets; if $\\alpha T < \\epsilon$, the attack cannot even reach the box boundary. Modern evaluation suites such as AutoAttack combine step-size-free APGD with diverse losses (cross-entropy and difference-of-logits-ratio) to avoid weak audit configurations.",
      formula: "\\alpha = \\frac{c\\,\\epsilon}{T}, \\quad c \\in [1.5, 2.5]",
      citations: ["madry2018pgd", "lippe2025uvadlc"]
    },
    {
      id: "dd-step-2",
      slideId: "step-2",
      title: "Coordinate-Wise Box Projection and Steepest Ascent Under L-Infinity",
      category: "theory",
      markdown: "Why does PGD use $\\operatorname{sign}(\\nabla L)$ rather than the raw gradient $\\nabla L$? Under the $L_\\infty$ norm, the steepest-ascent direction solving $\\arg\\max_{\\|v\\|_\\infty \\le 1} \\nabla L^\\top v$ is literally $\\operatorname{sign}(\\nabla L)$. Furthermore, the Euclidean projection onto the hypercube $[x_0 - \\epsilon, x_0 + \\epsilon]$ separates coordinate-by-coordinate into an exact $\\mathcal{O}(d)$ clamp, making $L_\\infty$ PGD computationally lightweight per step.",
      formula: "\\Pi_{x_0 + \\mathcal{S}_\\epsilon}(u)_i = \\min\\!\\big(x_{0,i} + \\epsilon,\\; \\max(x_{0,i} - \\epsilon,\\; u_i)\\big)",
      citations: ["madry2018pgd"]
    },
    {
      id: "dd-bridge-m9-3",
      slideId: "bridge-m9-3",
      title: "Certified Margins, Lipschitz Bounds, and Randomized Smoothing",
      category: "architecture",
      markdown: "Empirical PGD audits can prove a point is unsafe by finding a counterexample, yet failing to find an attack never mathematically proves safety. Certified defenses close that gap: if a classifier has global Lipschitz constant $L_{\\mathrm{Lip}}$ under $L_\\infty$, then $|f(x_0 + \\delta) - f(x_0)| \\le L_{\\mathrm{Lip}} \\|\\delta\\|_\\infty$, certifying zero class flips whenever $|f(x_0)| / L_{\\mathrm{Lip}} > \\epsilon$. For large vision models, randomized smoothing and interval bound propagation supply tractable certificates.",
      formula: "\\frac{y \\cdot f_\\theta(x_0)}{L_{\\mathrm{Lip}}} > \\epsilon \\implies \\forall\\, \\|\\delta\\|_\\infty \\le \\epsilon,\\; y \\cdot f_\\theta(x_0 + \\delta) > 0",
      citations: ["madry2018pgd", "lippe2025uvadlc"]
    },
    {
      id: "dd-step-3",
      slideId: "step-3",
      title: "Input-Space Margin vs Representation-Space Margin",
      category: "systems",
      markdown: "A classifier can display a confident logit $f(x_0) \\gg 0$ (tiny clean loss) while still sitting dangerously close to the decision boundary if the slope $\\|\\nabla_x f(x_0)\\|_1$ is steep. The first-order $L_\\infty$ distance to the boundary is approximately $|f(x_0)| / \\|\\nabla_x f(x_0)\\|_1$, showing why raw softmax confidence is a terrible proxy for safety. Pairing contrastive representation smoothness ([Lab M.8](#lab=contrastive-infonce-adversarial-pgd)) with explicit margin audits catches overconfident brittle inputs.",
      formula: "d_\\infty(x_0, \\partial\\mathcal{C}) \\approx \\frac{|f_\\theta(x_0)|}{\\|\\nabla_x f_\\theta(x_0)\\|_1}",
      citations: ["goodfellow2015fgsm", "madry2018pgd"]
    },
    {
      id: "dd-bridge-m9-4",
      slideId: "bridge-m9-4",
      title: "TRADES and Explicit Clean-vs-Robust Regularization",
      category: "architecture",
      markdown: "Zhang et al. (TRADES) decomposed robust risk cleanly into clean classification error plus a boundary-smoothness KL divergence penalty between $f_\\theta(x)$ and $f_\\theta(x + \\delta)$ weighted by $\\beta$. Varying that regularization weight $\\beta$ traces out the Pareto frontier between clean accuracy and robust accuracy directly, governing how strongly optimization suppresses high-frequency boundary oscillations against nominal clean margin.",
      formula: "\\mathcal{L}_{\\mathrm{TRADES}} = L(f_\\theta(x), y) + \\beta \\max_{\\|\\delta\\|_\\infty \\le \\epsilon} D_{\\mathrm{KL}}\\big(f_\\theta(x) \\parallel f_\\theta(x + \\delta)\\big)",
      citations: ["madry2018pgd", "lippe2025uvadlc"]
    },
    {
      id: "dd-step-4",
      slideId: "step-4",
      title: "Auditing Epsilon-Sweep Curves for Safety-Critical Physical AI",
      category: "systems",
      markdown: "Evaluating a defense at only a single training budget $\\epsilon_{\\mathrm{train}}$ can hide sharp cliff failures just slightly beyond $\\epsilon_{\\mathrm{train}}$. Plotting an entire $\\epsilon$-sweep of worst-case PGD loss (like the right panel in `Margin Defense`) checks whether robustness degrades gracefully as sensor noise, lighting shifts, or physical stickers intensify, verifying that Lipschitz smoothing holds across operating regimes rather than overfitting one fixed radius.",
      formula: "\\mathcal{R}(\\epsilon) = \\mathbb{E}_{(x,y)}\\!\\left[\\max_{\\|\\delta\\|_\\infty \\le \\epsilon} L(f_\\theta(x + \\delta), y)\\right]",
      citations: ["madry2018pgd", "lippe2025uvadlc"]
    }
  ]
};
