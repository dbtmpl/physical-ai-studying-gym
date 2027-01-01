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
  drawDragHandle,
  drawPanelFrame,
  drawPillLabel,
  isHandleFocused
} from "../../components/canvasPrimitives";
import { computeInfoNceRing, type InfoNceResult } from "../../sim/mlTheoryPartB";

export interface LabM8Sim {
  tau: number;
  numNegatives: number;
  spread: number;
  showCollapsed: boolean;
  lastParamsKey: string;
}

const DEFAULT_PARAMS: LabParams = {
  tau: 0.25,
  numNegatives: 8,
  spread: 0.55,
  showCollapsed: false
};

function parseParams(params: LabParams): Omit<LabM8Sim, "lastParamsKey"> {
  const tau = clamp(Number(params.tau ?? 0.25), 0.05, 1.5);
  const numNegatives = clamp(Math.round(Number(params.numNegatives ?? 8)), 2, 16);
  const spread = clamp(Number(params.spread ?? 0.55), 0.05, 1.2);
  const showCollapsed = params.showCollapsed === true || params.showCollapsed === "true";
  return { tau, numNegatives, spread, showCollapsed };
}

function buildParamsKey(p: Omit<LabM8Sim, "lastParamsKey">): string {
  return `${p.tau.toFixed(3)}|${p.numNegatives}|${p.spread.toFixed(3)}|${p.showCollapsed ? 1 : 0}`;
}

function syncSimWithParams(sim: LabM8Sim, params: LabParams): void {
  const next = parseParams(params);
  const nextKey = buildParamsKey(next);
  if (sim.lastParamsKey !== nextKey) {
    sim.tau = next.tau;
    sim.numNegatives = next.numNegatives;
    sim.spread = next.spread;
    sim.showCollapsed = next.showCollapsed;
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

function getRingGeometry(left: SafeRect) {
  const isCompact = left.w < 260 || left.h < 180;
  const bottomMargin = isCompact ? 18 : 26;
  const cx = left.x + left.w * 0.44;
  const cy = left.y + (left.h - bottomMargin) * (isCompact ? 0.48 : 0.52);
  const radius = Math.max(
    26,
    Math.min(left.w * 0.30, (left.h - bottomMargin - 16) * 0.42)
  );
  return { cx, cy, radius, isCompact };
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

const LabM8Inspector: React.FC<LabInspectorProps<LabM8Sim>> = ({ params, setParam }) => {
  const p = parseParams(params);
  const info = computeInfoNceRing({
    tau: p.tau,
    numNegatives: p.numNegatives,
    spread: p.spread
  });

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
          border: `1px solid ${PALETTE.line}`,
          display: "flex",
          flexDirection: "column",
          gap: "8px"
        }
      },
      React.createElement(
        "div",
        { style: { fontWeight: 600, color: PALETTE.ink } },
        "Contrastive Hypersphere Controls"
      ),
      React.createElement(
        "div",
        null,
        React.createElement(
          "label",
          { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } },
          `Positive Spread Angle: ${p.spread.toFixed(2)} rad`
        ),
        React.createElement("input", {
          type: "range",
          min: 0.05,
          max: 1.2,
          step: 0.02,
          value: p.spread,
          onChange: (e: React.ChangeEvent<HTMLInputElement>) =>
            setParam("spread", parseFloat(e.target.value)),
          style: { width: "100%" }
        })
      ),
      React.createElement(
        "div",
        null,
        React.createElement(
          "label",
          { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } },
          `Temperature Tau: ${p.tau.toFixed(2)}`
        ),
        React.createElement("input", {
          type: "range",
          min: 0.05,
          max: 1.5,
          step: 0.05,
          value: p.tau,
          onChange: (e: React.ChangeEvent<HTMLInputElement>) =>
            setParam("tau", parseFloat(e.target.value)),
          style: { width: "100%" }
        })
      ),
      React.createElement(
        "div",
        null,
        React.createElement(
          "label",
          { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } },
          `Negative Keys K: ${p.numNegatives}`
        ),
        React.createElement("input", {
          type: "range",
          min: 2,
          max: 16,
          step: 1,
          value: p.numNegatives,
          onChange: (e: React.ChangeEvent<HTMLInputElement>) =>
            setParam("numNegatives", parseInt(e.target.value, 10)),
          style: { width: "100%" }
        })
      ),
      React.createElement(
        "button",
        {
          onClick: () => setParam("showCollapsed", !p.showCollapsed),
          style: {
            padding: "6px 10px",
            borderRadius: "6px",
            fontSize: "11px",
            fontWeight: 600,
            cursor: "pointer",
            background: p.showCollapsed ? PALETTE.red : PALETTE.soft,
            color: p.showCollapsed ? "#ffffff" : PALETTE.ink,
            border: `1px solid ${PALETTE.line}`
          }
        },
        p.showCollapsed ? "Hide Collapse Baseline" : "Show Collapse Baseline"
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
      React.createElement("div", { style: { color: PALETTE.sub } }, `Loss: ${info.infoNceLoss.toFixed(3)}`),
      React.createElement("div", { style: { color: PALETTE.sub } }, `Align: ${info.alignment.toFixed(3)}`),
      React.createElement("div", { style: { color: PALETTE.sub } }, `Unif: ${info.uniformity.toFixed(3)}`),
      React.createElement(
        "div",
        { style: { color: PALETTE.sub } },
        `Collapse Loss: ${Math.log(p.numNegatives + 1).toFixed(3)}`
      )
    )
  );
};

export const labM8ContrastivePgd: LabDefinition<LabM8Sim> = {
  slug: "contrastive-infonce-adversarial-pgd",
  code: "M.8",
  pillarId: "ml_theory",
  title: "Contrastive InfoNCE, Alignment & Uniformity",
  shortTitle: "Contrastive InfoNCE",
  subtitle:
    "Explore InfoNCE positive alignment, hard-negative temperature sharpening, and hypersphere uniformity versus dimensional collapse.",
  tags: ["ML Theory", "Foundational"],
  previewKind: "contrastive-pgd",
  controlsSummary:
    "Adjust positive spread angle, temperature tau, negative key count K, and the dimensional collapse overlay.",
  landmarkPapers: ["lippe2025uvadlc"],
  defaultParams: DEFAULT_PARAMS,
  controls: [
    {
      kind: "slider",
      key: "spread",
      label: "Spread Angle",
      min: 0.05,
      max: 1.2,
      step: 0.02
    },
    {
      kind: "slider",
      key: "tau",
      label: "Temperature Tau",
      min: 0.05,
      max: 1.5,
      step: 0.05
    },
    {
      kind: "slider",
      key: "numNegatives",
      label: "Negative Keys K",
      min: 2,
      max: 16,
      step: 1
    },
    {
      kind: "toggle",
      key: "showCollapsed",
      label: "Collapse Overlay",
      onLabel: "Collapse Shown",
      offLabel: "Uniform Circle"
    }
  ],
  presets: [
    {
      id: "preset-infonce-balanced",
      label: "Balanced InfoNCE Ring",
      description: "Moderate temperature and spread showing clear positive alignment and negative separation.",
      params: { tau: 0.25, numNegatives: 8, spread: 0.45, showCollapsed: false }
    },
    {
      id: "preset-infonce-sharp",
      label: "Sharp Hard-Negative Tau",
      description: "Low temperature concentrates softmax mass onto the closest negative distractors.",
      params: { tau: 0.08, numNegatives: 12, spread: 0.22, showCollapsed: false }
    },
    {
      id: "preset-collapse-contrast",
      label: "Collapse vs Uniformity",
      description: "Overlays a collapsed constant-vector encoder onto the uniform unit circle.",
      params: { tau: 0.2, numNegatives: 12, spread: 0.35, showCollapsed: true }
    }
  ],
  Inspector: LabM8Inspector,

  initSim: (params: LabParams): LabM8Sim => {
    const p = parseParams(params);
    return {
      ...p,
      lastParamsKey: buildParamsKey(p)
    };
  },

  stepSim: (sim: LabM8Sim, _dt: number, params: LabParams) => {
    syncSimWithParams(sim, params);
  },

  resetSim: (sim: LabM8Sim, params: LabParams) => {
    const p = parseParams(params);
    sim.tau = p.tau;
    sim.numNegatives = p.numNegatives;
    sim.spread = p.spread;
    sim.showCollapsed = p.showCollapsed;
    sim.lastParamsKey = buildParamsKey(p);
  },

  getHud: (sim: LabM8Sim, params: LabParams): HudMetric[] => {
    syncSimWithParams(sim, params);
    const info = computeInfoNceRing({
      tau: sim.tau,
      numNegatives: sim.numNegatives,
      spread: sim.spread
    });
    return [
      { label: "InfoNCE Loss", value: info.infoNceLoss.toFixed(3), tone: "blue" },
      { label: "Alignment", value: info.alignment.toFixed(3), tone: "green" },
      { label: "Uniformity", value: info.uniformity.toFixed(3), tone: "orange" },
      { label: "Temp Tau", value: sim.tau.toFixed(2), tone: "ink" }
    ];
  },

  getHandles: (safe: SafeRect, state: LabRenderState<LabM8Sim>): DragHandle[] => {
    syncSimWithParams(state.sim, state.params);
    const sim = state.sim;
    const panels = computeResponsiveTwoPanels(safe, true, true);
    const leftInner = getPanelInnerRect(
      panels.left.x,
      panels.left.y,
      panels.left.w,
      panels.left.h
    );
    const { cx, cy, radius } = getRingGeometry(leftInner);
    const hx = cx + radius * Math.cos(sim.spread);
    const hy = cy + radius * Math.sin(sim.spread);
    return [
      {
        id: "spread",
        x: hx,
        y: hy,
        radius: 10,
        label: "Positive z_p"
      }
    ];
  },

  onDrag: (handleId: string, pointer: PointerCtx, sim: LabM8Sim) => {
    if (handleId !== "spread") return;
    const panels = computeResponsiveTwoPanels(pointer.safe, true, true);
    const leftInner = getPanelInnerRect(
      panels.left.x,
      panels.left.y,
      panels.left.w,
      panels.left.h
    );
    const { cx, cy } = getRingGeometry(leftInner);
    const angle = Math.atan2(pointer.y - cy, pointer.x - cx);
    const nextSpread = Number(clamp(angle, 0.05, 1.2).toFixed(3));
    sim.spread = nextSpread;
    sim.lastParamsKey = buildParamsKey({
      tau: sim.tau,
      numNegatives: sim.numNegatives,
      spread: sim.spread,
      showCollapsed: sim.showCollapsed
    });
    pointer.setParam?.("spread", nextSpread);
  },

  draw: (
    ctx: CanvasRenderingContext2D,
    safe: SafeRect,
    state: LabRenderState<LabM8Sim>
  ): void => {
    syncSimWithParams(state.sim, state.params);
    const sim = state.sim;
    const panels = computeResponsiveTwoPanels(safe, true, true);
    const leftRect = panels.left;
    const rightRect = panels.right;

    const info: InfoNceResult = computeInfoNceRing({
      tau: sim.tau,
      numNegatives: sim.numNegatives,
      spread: sim.spread
    });

    // Left Panel: Unit Circle Ring
    const left = drawPanelFrame(
      ctx,
      leftRect.x,
      leftRect.y,
      leftRect.w,
      leftRect.h,
      "InfoNCE Unit Circle",
      `K=${sim.numNegatives}`,
      PALETTE.blue
    );

    ctx.save();
    ctx.beginPath();
    ctx.rect(left.x, left.y, left.w, left.h);
    ctx.clip();

    const { cx, cy, radius, isCompact } = getRingGeometry(left);

    // Subtle coordinate crosshair inside S^1
    ctx.strokeStyle = "rgba(148, 163, 184, 0.25)";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(cx - radius - 8, cy);
    ctx.lineTo(cx + radius + 8, cy);
    ctx.moveTo(cx, cy - radius - 8);
    ctx.lineTo(cx, cy + radius + 8);
    ctx.stroke();

    // Unit circle S^1
    ctx.beginPath();
    ctx.arc(cx, cy, radius, 0, 2 * Math.PI);
    ctx.strokeStyle = PALETTE.line;
    ctx.lineWidth = 1.75;
    ctx.stroke();

    // Optional collapse overlay: all representations collapsed near (1, 0)
    if (sim.showCollapsed) {
      const collapseRingR = Math.max(10, radius * 0.22);
      const ax = cx + radius;
      const ay = cy;
      ctx.save();
      ctx.beginPath();
      ctx.arc(ax, ay, collapseRingR, 0, Math.PI * 2);
      ctx.fillStyle = "rgba(227, 73, 72, 0.14)";
      ctx.fill();
      ctx.setLineDash([3, 3]);
      ctx.strokeStyle = PALETTE.red;
      ctx.lineWidth = 1.4;
      ctx.stroke();
      ctx.setLineDash([]);
      for (let j = 0; j < Math.min(sim.numNegatives, 8); j++) {
        const jAng = ((j + 1) / 9) * Math.PI * 2;
        const kx = ax + Math.cos(jAng) * (collapseRingR * 0.45);
        const ky = ay + Math.sin(jAng) * (collapseRingR * 0.45);
        ctx.beginPath();
        ctx.arc(kx, ky, 3, 0, Math.PI * 2);
        ctx.fillStyle = PALETTE.red;
        ctx.fill();
      }
      drawPillLabel(
        ctx,
        isCompact ? "Collapse (Unif=0)" : "Collapsed Cluster (Unif=0)",
        isCompact ? left.x + 4 : cx - radius * 0.15,
        isCompact ? left.y + 11 : cy - radius - 6,
        {
          align: isCompact ? "left" : "center",
          color: PALETTE.red,
          border: PALETTE.red,
          font: isCompact
            ? '600 9px ui-monospace, SFMono-Regular, Menlo, monospace'
            : '600 9.5px ui-monospace, SFMono-Regular, Menlo, monospace',
          padX: isCompact ? 5 : 7,
          padY: isCompact ? 2 : 3,
          bounds: left
        }
      );
      ctx.restore();
    }

    // Anchor z_a at (1, 0)
    const ax = cx + radius;
    const ay = cy;
    ctx.beginPath();
    ctx.arc(ax, ay, 6.5, 0, 2 * Math.PI);
    ctx.fillStyle = PALETTE.blue;
    ctx.fill();
    ctx.strokeStyle = PALETTE.white;
    ctx.lineWidth = 1.5;
    ctx.stroke();

    // Place "Anchor z_a" cleanly ABOVE-RIGHT of (ax, ay) so it never collides with "Positive z_p" below-right
    drawPillLabel(
      ctx,
      "Anchor z_a",
      ax + 8,
      ay - (isCompact ? 16 : 20),
      {
        align: "left",
        color: PALETTE.blue,
        border: PALETTE.blue + "66",
        font: isCompact
          ? '600 9px ui-monospace, SFMono-Regular, Menlo, monospace'
          : '600 10px ui-monospace, SFMono-Regular, Menlo, monospace',
        padX: isCompact ? 5 : 6,
        padY: 2,
        bounds: left
      }
    );

    // Positive z_p chord and marker
    const px = cx + radius * Math.cos(sim.spread);
    const py = cy + radius * Math.sin(sim.spread);
    ctx.beginPath();
    ctx.moveTo(ax, ay);
    ctx.lineTo(px, py);
    ctx.strokeStyle = PALETTE.green;
    ctx.lineWidth = 2.2;
    ctx.setLineDash([4, 4]);
    ctx.stroke();
    ctx.setLineDash([]);

    // Highlight positive spread arc
    ctx.beginPath();
    ctx.arc(cx, cy, Math.max(14, radius * 0.45), 0, sim.spread);
    ctx.strokeStyle = PALETTE.green;
    ctx.lineWidth = 1.5;
    ctx.stroke();

    // Negative keys around circle sized by softmax weight
    const logits = [
      info.sPos / sim.tau,
      ...info.sNeg.map((sn: number) => sn / sim.tau)
    ];
    const maxLogit = Math.max(...logits);
    const expLogits = logits.map((l: number) => Math.exp(l - maxLogit));
    const Z = expLogits.reduce((a: number, b: number) => a + b, 0);
    const weights = expLogits.map((e: number) => e / Z);

    for (let j = 0; j < sim.numNegatives; j++) {
      const angle = ((j + 1) * 2 * Math.PI) / sim.numNegatives + 0.5;
      const nx = cx + radius * Math.cos(angle);
      const ny = cy + radius * Math.sin(angle);
      const w = weights[j + 1] ?? 1 / sim.numNegatives;
      const nodeRadius = clamp(3 + w * 14, 3, 12);

      ctx.beginPath();
      ctx.arc(nx, ny, nodeRadius, 0, 2 * Math.PI);
      ctx.fillStyle = PALETTE.orange;
      ctx.fill();
      ctx.strokeStyle = PALETTE.ink;
      ctx.lineWidth = 1;
      ctx.stroke();
    }

    // Draw Positive z_p drag handle (label positioned below-right to stay clear of Anchor z_a and compact footer)
    const handles = labM8ContrastivePgd.getHandles!(safe, state);
    if (handles.length > 0) {
      const h = handles[0];
      const isFocused = isHandleFocused(state, h.id);
      const isActive = state.activeHandle === h.id;
      const minBelowAnchorY = ay + (isCompact ? 12 : 20);
      const maxAboveFooterY = left.y + left.h - (isCompact ? 25 : 22);
      const desiredLabelY = isCompact
        ? clamp(Math.max(h.y + 13, minBelowAnchorY), minBelowAnchorY, Math.max(minBelowAnchorY, maxAboveFooterY))
        : Math.max(h.y + 19, minBelowAnchorY);
      drawDragHandle(ctx, h, {
        hovered: isFocused || state.hoveredHandle === h.id,
        active: isActive,
        accent: PALETTE.green,
        labelOffsetY: desiredLabelY - h.y,
        bounds: left
      });
    }

    // Footer legend inside clipped left panel
    ctx.fillStyle = PALETTE.sub;
    ctx.font = isCompact ? "9px sans-serif" : "10.5px sans-serif";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    const footerText = fitText(
      ctx,
      isCompact
        ? `K=${sim.numNegatives} negs sized by softmax`
        : `Negatives (K = ${sim.numNegatives}) sized by softmax penalty weight`,
      left.w - 12
    );
    ctx.fillText(footerText, left.x + left.w * 0.5, left.y + left.h - (isCompact ? 7 : 9));

    ctx.restore();

    // Right Panel: Temperature Sweep & Quality Metrics
    const right = drawPanelFrame(
      ctx,
      rightRect.x,
      rightRect.y,
      rightRect.w,
      rightRect.h,
      "Temperature Sweep & Quality",
      `tau=${sim.tau.toFixed(2)}`,
      PALETTE.orange
    );

    ctx.save();
    ctx.beginPath();
    ctx.rect(right.x, right.y, right.w, right.h);
    ctx.clip();

    const rCompact = right.h < 210 || right.w < 300;
    const padL = rCompact ? 34 : 42;
    const padR = 14;
    const rx = right.x + padL;
    const ry = right.y + (rCompact ? 10 : 16);
    const rw = Math.max(60, right.w - padL - padR);
    const rh = Math.max(48, right.h - (rCompact ? 86 : 120));

    // Chart axes
    ctx.strokeStyle = PALETTE.line;
    ctx.lineWidth = 1.25;
    ctx.beginPath();
    ctx.moveTo(rx, ry + rh);
    ctx.lineTo(rx + rw, ry + rh);
    ctx.moveTo(rx, ry);
    ctx.lineTo(rx, ry + rh);
    ctx.stroke();

    // Plot tau sweep curve from real computeInfoNceRing solver on fixed y-scale
    const collapseLoss = Math.log(sim.numNegatives + 1);
    const maxLoss = 12.0;

    // Numeric y-axis ticks (0, 6, 12)
    ctx.fillStyle = PALETTE.mute;
    ctx.font = "8px ui-monospace, monospace";
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    const m8Ticks = rh < 40 ? [0, 12] : [0, 6, 12];
    for (const tv of m8Ticks) {
      const ty = ry + rh - (tv / maxLoss) * rh;
      ctx.fillText(String(tv), rx - 4, ty);
    }

    // Reference collapse baseline ln(K + 1)
    const collapseY = ry + rh - (collapseLoss / maxLoss) * rh;
    ctx.save();
    ctx.beginPath();
    ctx.setLineDash([4, 3]);
    ctx.moveTo(rx, collapseY);
    ctx.lineTo(rx + rw, collapseY);
    ctx.strokeStyle = sim.showCollapsed ? PALETTE.red : "rgba(148, 163, 184, 0.7)";
    ctx.lineWidth = sim.showCollapsed ? 1.6 : 1;
    ctx.stroke();
    ctx.restore();

    ctx.fillStyle = sim.showCollapsed ? PALETTE.red : PALETTE.mute;
    ctx.font = rCompact ? "8.5px sans-serif" : "9.5px sans-serif";
    ctx.textAlign = "right";
    ctx.textBaseline = "bottom";
    ctx.fillText(`ln(K+1)=${collapseLoss.toFixed(2)}`, rx + rw - 2, Math.max(ry + 11, collapseY - 2));

    if (info.tauSweep && info.tauSweep.length > 0) {
      ctx.save();
      ctx.beginPath();
      ctx.rect(rx, ry, rw, rh);
      ctx.clip();

      ctx.beginPath();
      info.tauSweep.forEach((pt, i) => {
        const xPlot = rx + ((pt.tau - 0.05) / 1.45) * rw;
        const yPlot = ry + rh - (pt.loss / maxLoss) * rh;
        if (i === 0) ctx.moveTo(xPlot, yPlot);
        else ctx.lineTo(xPlot, yPlot);
      });
      ctx.strokeStyle = PALETTE.blue;
      ctx.lineWidth = 2.2;
      ctx.stroke();

      // Current tau marker
      const curX = clamp(rx + ((sim.tau - 0.05) / 1.45) * rw, rx, rx + rw);
      const curY = clamp(ry + rh - (info.infoNceLoss / maxLoss) * rh, ry, ry + rh);
      ctx.beginPath();
      ctx.arc(curX, curY, rCompact ? 4.5 : 5.5, 0, 2 * Math.PI);
      ctx.fillStyle = PALETTE.orange;
      ctx.fill();
      ctx.strokeStyle = PALETTE.ink;
      ctx.lineWidth = 1.25;
      ctx.stroke();

      ctx.restore();
    }

    // X-axis label
    ctx.fillStyle = PALETTE.sub;
    ctx.font = rCompact ? "9px sans-serif" : "10px sans-serif";
    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    ctx.fillText("Temperature tau", rx + rw * 0.5, ry + rh + 4);

    // Responsive readout box strictly inside remaining right panel height
    const boxY = ry + rh + (rCompact ? 20 : 28);
    const boxH = Math.max(38, right.y + right.h - boxY - 4);
    const boxX = right.x + 8;
    const boxW = Math.max(80, right.w - 16);

    ctx.fillStyle = PALETTE.soft;
    ctx.fillRect(boxX, boxY, boxW, boxH);
    ctx.strokeStyle = PALETTE.line;
    ctx.lineWidth = 1;
    ctx.strokeRect(boxX, boxY, boxW, boxH);

    // Two non-overlapping columns scaled dynamically to boxW
    const colPad = rCompact ? 8 : 12;
    const col1X = boxX + colPad;
    const col2X = boxX + Math.floor(boxW * 0.51);
    const colMaxW = Math.max(40, Math.floor(boxW * 0.45));

    const showHeader = boxH >= 58;
    const row1Y = showHeader ? boxY + Math.floor(boxH * 0.52) : boxY + Math.floor(boxH * 0.34);
    const row2Y = showHeader ? boxY + Math.floor(boxH * 0.80) : boxY + Math.floor(boxH * 0.72);

    ctx.textAlign = "left";
    ctx.textBaseline = "middle";

    if (showHeader) {
      ctx.fillStyle = PALETTE.ink;
      ctx.font = rCompact ? "bold 10.5px sans-serif" : "bold 11.5px sans-serif";
      ctx.fillText(
        fitText(ctx, "Representation Metrics", boxW - colPad * 2),
        col1X,
        boxY + 13
      );
    }

    const narrowCols = boxW < 280;
    const lossStr = narrowCols
      ? `Loss: ${info.infoNceLoss.toFixed(3)}`
      : `InfoNCE Loss: ${info.infoNceLoss.toFixed(3)}`;
    const alignStr = narrowCols
      ? `Align: ${info.alignment.toFixed(3)}`
      : `Alignment: ${info.alignment.toFixed(3)}`;
    const unifStr = narrowCols
      ? `Unif: ${info.uniformity.toFixed(3)}`
      : `Uniformity: ${info.uniformity.toFixed(3)}`;
    const tempStr = narrowCols
      ? `Temp tau: ${sim.tau.toFixed(2)}`
      : `Temperature: ${sim.tau.toFixed(2)}`;

    ctx.font = rCompact ? "10px sans-serif" : "11px sans-serif";
    ctx.fillStyle = PALETTE.blue;
    ctx.fillText(fitText(ctx, lossStr, colMaxW), col1X, row1Y);
    ctx.fillStyle = PALETTE.green;
    ctx.fillText(fitText(ctx, alignStr, colMaxW), col1X, row2Y);

    ctx.fillStyle = PALETTE.orange;
    ctx.fillText(fitText(ctx, unifStr, colMaxW), col2X, row1Y);
    ctx.fillStyle = PALETTE.ink;
    ctx.fillText(fitText(ctx, tempStr, colMaxW), col2X, row2Y);

    ctx.restore();
  },

  introPages: [
    {
      id: "intro-0-overview",
      kicker: "Big Picture",
      title: "Overview: Contrastive InfoNCE",
      body: "How can a vision system learn rich, meaningful features from millions of raw camera frames without a human labeling a single image? In this lab, you will explore **contrastive learning** on the unit circle: how matching altered views of the same scene builds invariance, how temperature focuses gradients onto look-alike distractors, and why negative keys stop the encoder from collapsing to a constant point.",
      callout: "Explore InfoNCE positive alignment, hard-negative temperature sharpening, and hypersphere uniformity versus dimensional collapse.",
      camera: { scale: 1.03 }
    },
    {
      id: "intro-1",
      kicker: "Self-Supervised Perception",
      title: "1. Learning Representations Without Human Labels",
      body: "Picture an autonomous vehicle fleet logging millions of video frames every week. We turn that raw video into a matching game by creating two altered views (say, a random crop and a color shift) of one scene. The first view is our blue **anchor** $z_a$. The second view of the same scene is the green **positive view** $z_p$, while $K$ embeddings from unrelated frames act as orange **negative keys** $z_{n,j}$.\n\nLook at the left panel right now. Every embedding sits on a circle of radius `1`, with anchor $z_a$ pinned at $(1, 0)$, a draggable green handle for $z_p$ linked by a dashed green chord, and $K$ orange negative dots whose radii reflect how strongly the loss pushes each distractor away. On the right, the blue curve plots **InfoNCE loss** versus **temperature** $\\tau$, sitting beneath the dashed random-guess ceiling $\\ln(K+1)$. Next, we see why forcing vectors onto this circle matters.",
      callout: "Contrastive learning trains vision encoders without labels by matching two views of the same scene against K unrelated distractors.",
      presetPatch: { tau: 0.25, numNegatives: 8, spread: 0.55, showCollapsed: false },
      visibleLayers: ["ring"],
      canvasStage: "ring"
    },
    {
      id: "intro-2",
      kicker: "Positive Alignment",
      title: "2. Unit-Circle Geometry and Positive Alignment",
      body: "Slide 1 placed anchor $z_a$ and its matching positive view $z_p$ on a circle of radius `1`. Why not let embeddings roam freely anywhere in 2D space? Here is how that naive attempt breaks: without a length cap, a neural encoder cheats the game by stretching every vector toward infinity so dot products explode regardless of direction.\n\nDividing each vector by its own length ($z \\leftarrow z / \\|z\\|_2$), called **L2 normalization**, pins every embedding onto the **unit circle** $S^1$. Now the dot product between two vectors equals **cosine similarity**, $z_a^\\top z_p = \\cos\\theta$, depending purely on the angle $\\theta$ between them. Gut-check both extremes: identical views ($\\theta = 0$) score $\\cos(0) = +1$, while opposite sides ($\\theta = \\pi$) score `-1`.\n\nShrinking angle $\\theta$ pulls the squared **chord distance** $\\|z_a - z_p\\|^2 = 2 - 2\\cos\\theta$ (called **alignment error**) toward zero. Pulling augmented views together teaches the encoder to ignore superficial crop and lighting shifts while keeping true scene identity intact. Next, we see how negative distractors shape the rest of the circle.",
      callout: "Normalizing embeddings onto the unit circle turns similarity into pure angle, preventing length-scaling shortcuts.",
      presetPatch: { tau: 0.25, numNegatives: 8, spread: 0.18, showCollapsed: false },
      visibleLayers: ["ring", "alignment"],
      canvasStage: "alignment"
    },
    {
      id: "intro-3",
      kicker: "Hard-Negative Contrast",
      title: "3. Why Softmax Weights Concentrate on Nearby Neighbors",
      body: "Slide 2 showed how pulling $z_a$ and $z_p$ together builds invariance to camera tweaks. Now imagine a multiple-choice quiz with $K + 1$ options: given anchor $z_a$, the encoder must pick its matching positive $z_p$ out of $K$ unrelated negative keys $z_{n,j}$. Turning temperature-scaled cosine similarities into softmax probabilities gives **InfoNCE** (Noise-Contrastive Estimation): $L_{\\mathrm{InfoNCE}} = -\\ln \\frac{\\exp(z_a^\\top z_p / \\tau)}{\\exp(z_a^\\top z_p / \\tau) + \\sum_{j=1}^K \\exp(z_a^\\top z_{n,j} / \\tau)}$.\n\nLook at the orange negative dots around the left circle: why are they drawn at completely different sizes? Faraway negatives on the opposite side (**easy negatives**) have low cosine similarity and already sit safely away from $z_a$.\n\nNearby orange dots (**hard negatives**), representing look-alike scenes close to $z_a$, earn much higher softmax probability $p_j$. Because the anchor gradient pushes each negative away in proportion to $p_j$, those close look-alikes draw larger circles and absorb the strongest repulsive force. Next, we see how one dial sharpens or widens that spotlight.",
      callout: "Softmax probability weights focus repulsive gradients automatically onto nearby look-alike distractors rather than distant easy negatives.",
      presetPatch: { tau: 0.18, numNegatives: 12, spread: 0.45, showCollapsed: false },
      visibleLayers: ["ring", "negatives"],
      canvasStage: "negatives"
    },
    {
      id: "intro-4",
      kicker: "Temperature Sharpening",
      title: "4. Tuning Temperature Tau on the Loss Landscape",
      body: "Slide 3 showed that nearby hard negatives absorb more gradient than distant easy negatives. **Temperature** $\\tau > 0$ is the zoom dial controlling how sharply the softmax focuses on those closest neighbors. Before exponentiating, InfoNCE divides every cosine similarity by $\\tau$, scaling all similarity gaps by $1/\\tau$.\n\nLet's gut-check both ends of $\\tau$. When $\\tau$ is large, dividing by a big number flattens similarity gaps so every orange negative gets roughly equal weight near $1/K$. Lowering $\\tau$ turns the softmax into a tight spotlight: similarity gaps magnify rapidly, swelling the orange dots closest to $z_a$ while shrinking faraway ones.\n\nWhenever the positive beats every distractor ($s_{\\text{pos}} > s_{\\text{neg}}$), lowering $\\tau$ pulls the orange marker steeply down the right-hand loss curve. There is an honest tradeoff, however: setting $\\tau$ too tiny over-repels nearby **false negatives** (different frames from the same semantic class), fracturing clean clusters. Next, we see what happens if negative repulsion disappears.",
      callout: "Lowering temperature tau sharpens softmax focus onto nearby hard negatives, trading stronger separation against false-negative repulsion.",
      presetPatch: { tau: 0.09, numNegatives: 10, spread: 0.30, showCollapsed: false },
      visibleLayers: ["ring", "sweep"],
      canvasStage: "sweep"
    },
    {
      id: "intro-5",
      kicker: "Uniformity vs Collapse",
      title: "5. Avoiding Constant-Vector Dimensional Collapse",
      body: "Slides 2 through 4 aligned matching views while pushing unrelated scenes apart. What happens if you drop negatives altogether and reward only positive alignment? The encoder immediately exploits an objective shortcut called **dimensional collapse**: map every single image to the constant point $(1, 0)$ (red dashed cluster on the left), scoring zero alignment error while throwing away all visual information.\n\nThe right chart catches collapse at once. When every vector piles onto $(1, 0)$, all $K + 1$ quiz choices tie at $1/(K+1)$, pinning loss at the dashed red ceiling $\\ln(K+1)$ and driving **uniformity** $L_{\\mathrm{unif}} = \\ln \\mathbb{E}[e^{-2\\|z_i - z_j\\|^2}]$ to `0` (gut-check: zero distance gives $\\ln(e^0) = 0$).\n\nNegative repulsion defeats collapse by spreading features evenly around $S^1$. That makes $L_{\\mathrm{unif}}$ strongly negative and lifts the mutual-information bound $I(z_a; z_p) \\ge \\ln(K+1) - L_{\\mathrm{InfoNCE}}$ ([Lab M.1](#lab=bayes-decision-kl-divergence)), also building wider adversarial margins ([Lab M.9](#lab=adversarial-geometry-fgsm-pgd-robustness)) and better world models ([Lab 4.3](#lab=world-models-jepa-mpc)). Next, take the controls yourself.",
      callout: "Without negative repulsion, alignment alone collapses every input to one constant vector at loss ceiling $\\ln(K + 1)$.",
      presetPatch: { tau: 0.22, numNegatives: 12, spread: 0.35, showCollapsed: true },
      visibleLayers: ["ring", "collapse", "sweep"],
      canvasStage: "collapse"
    }
  ],

  steps: [
    {
      id: "step-1",
      title: "Positive Pair Alignment",
      body: "Put the unit-circle geometry from Slide 2 to the test on the live ring. Right now, green **positive view** $z_p$ sits at a wide angular gap (`0.55 rad`) from blue **anchor** $z_a$ at $(1, 0)$. That stretches a long dashed green chord across $S^1$ with substantial alignment error $\\|z_a - z_p\\|^2$ and elevated InfoNCE loss.\n\nA student sees that $z_p$ already lies in the same quadrant as $z_a$ ($\\cos(0.55) \\approx 0.85$) and claims that narrowing the angle further barely moves alignment error or InfoNCE loss because $\\cos\\theta$ flattens out near zero. Test that conjecture on the unit circle by reaching a tightly aligned positive-pair configuration.",
      tryPrompt: "Test the flat-cosine conjecture on $S^1$ by reaching a tightly aligned positive-pair configuration where the alignment chord nearly vanishes.",
      whyExplanation:
        "You just tested positive-pair alignment on $S^1$ and refuted the flat-cosine claim. Squared chord distance $\\|z_a - z_p\\|^2 = 2 - 2\\cos\\theta \\approx \\theta^2$ falls quadratically as $\\theta \\to 0$, lifting positive similarity $s_{\\text{pos}} = \\cos\\theta$ toward `+1` and raising the numerator $\\exp(s_{\\text{pos}}/\\tau)$ cleanly above the distractors.\n\nIn practice, systems like SimCLR and CLIP apply this tight alignment after a discardable MLP projection head so backbone features still keep useful geometric cues.",
      takeaway:
        "Tight positive alignment shrinks squared chord error quadratically on $S^1$, mapping augmented views of the same scene to nearly identical unit directions.",
      presetPatch: { tau: 0.30, numNegatives: 8, spread: 0.55, showCollapsed: false },
      visibleControls: ["spread"],
      visibleLayers: ["ring", "alignment"],
      focusHandles: ["spread"],
      goal: {
        prompt: "Achieve tight positive-pair alignment on $S^1$ so alignment error approaches zero and InfoNCE loss falls.",
        hint: "Because squared chord distance equals $\\|z_a - z_p\\|^2 = 2 - 2\\cos\\theta$, what must happen to the angular separation $\\theta$ between $z_a$ and $z_p$ for chord error to approach zero?",
        check: (sim: LabM8Sim) => sim.spread < 0.2
      },
      microCheck: {
        question:
          "During contrastive training on $S^1$, an encoder cuts the positive angular spread $\\theta$ between $z_a$ and $z_p$ in half, from `0.60 rad` down to `0.30 rad`. Using $\\cos\\theta \\approx 1 - \\theta^2/2$, roughly how does alignment error $\\|z_a - z_p\\|^2 = 2 - 2\\cos\\theta$ change?",
        options: [
          "It drops by roughly `4x` (from `0.35` down to `0.09`), because squared chord distance scales quadratically as $\\theta^2$ for small angles",
          "It drops by exactly `2x`, because Euclidean chord length on a circle is proportional to $\\theta^2$",
          "It stays nearly unchanged because $\\cos\\theta$ is flat near $\\theta = 0$",
          "It increases slightly because $L_2$ normalization rescales the chord back to unit length"
        ],
        correctIndex: 0,
        hint: "If $\\cos\\theta \\approx 1 - \\theta^2 / 2$ makes $2 - 2\\cos\\theta \\approx \\theta^2$, by what factor does $\\theta^2$ shrink when $\\theta$ is halved?",
        explanation:
          "Substituting $\\cos\\theta \\approx 1 - \\theta^2 / 2$ yields $\\|z_a - z_p\\|^2 \\approx \\theta^2$. Halving $\\theta$ therefore divides squared chord error by roughly four (`0.349` down to `0.089`), strongly rewarding tight alignment."
      },
      formalization: {
        label: "InfoNCE Loss",
        formula:
          "L_{\\text{InfoNCE}} = -\\ln \\frac{\\exp(z_a^\\top z_p / \\tau)}{\\exp(z_a^\\top z_p / \\tau) + \\sum_{j=1}^K \\exp(z_a^\\top z_{n,j} / \\tau)}",
        citations: ["lippe2025uvadlc"]
      }
    },
    {
      id: "step-2",
      title: "Hard-Negative Temperature Sharpening",
      bridgePages: [
        {
          id: "bridge-m8-2",
          kicker: "Softmax Hardness Filter",
          title: "How Temperature Controls Gradient Focus",
          body: "In Step 1, moving the positive view $z_p$ closer to anchor $z_a$ lowered InfoNCE loss. In real perception stacks and latent world models such as [Lab 4.3](#lab=world-models-jepa-mpc), the tougher job is separating visually similar states from different moments in time. Unlike faraway negatives on the opposite side of $S^1$, these nearby **hard negatives** sit right beside $z_a$ and easily confuse downstream planners.\n\nDividing every cosine similarity by **temperature** $\\tau$ turns the softmax denominator into an automatic hardness filter. High $\\tau$ spreads repulsive gradient thinly across all $K$ keys. Small $\\tau$ magnifies tiny similarity gaps so the closest distractors absorb almost all of the repulsive push. Next, test that sensitivity live.",
          callout: "Temperature $\\tau$ acts as a zoom lens on similarity gaps, shifting softmax weight onto the hardest nearby distractors."
        }
      ],
      body: "Right now, the positive pair starts moderately aligned (`0.32 rad`) against $K = 10$ distractors, while **temperature** $\\tau$ sits high (`0.45`). All ten orange negative circles around $S^1$ appear nearly equal in size, spreading repulsive gradient almost evenly across distant and nearby keys.\n\nA colleague inspects the InfoNCE formula and claims that $\\tau$ merely multiplies the loss by a constant scale factor without changing which negative keys absorb the strongest repulsive gradient. Refute their claim by entering a sharp hard-negative regime where softmax weight concentrates overwhelmingly onto the closest distractors.",
      tryPrompt: "Refute the constant-scale claim by entering a sharp hard-negative regime where softmax penalty concentrates onto the closest orange distractors.",
      whyExplanation:
        "You just refuted the constant-scale claim and activated InfoNCE's implicit hard-negative mining. Because logits enter the softmax as $s_j / \\tau$, shrinking $\\tau$ magnifies similarity gaps exponentially so faraway keys lose weight while the nearest hard negatives absorb almost all repulsive gradient $\\frac{1}{\\tau}\\sum_j p_j (z_{n,j} - z_p)$.\n\nThe honest tradeoff is stability: excessively tiny $\\tau$ inflates gradient norms by $1/\\tau$ and over-repels same-class false negatives.",
      takeaway:
        "Low temperature $\\tau$ concentrates softmax probability and repulsive gradient onto the closest hard-negative neighbors rather than scaling all keys equally.",
      presetPatch: { tau: 0.45, numNegatives: 10, spread: 0.32, showCollapsed: false },
      visibleControls: ["tau", "numNegatives"],
      visibleLayers: ["ring", "negatives", "sweep"],
      focusHandles: [],
      goal: {
        prompt: "Enter the sharp hard-negative mining regime where softmax probability focuses onto the closest orange distractors and InfoNCE loss drops steeply.",
        hint: "Because cosine similarities are divided by $\\tau$ inside $\\exp(s_j / \\tau)$, how does changing $\\tau$ affect the weight ratio $\\exp((s_{\\text{hard}} - s_{\\text{easy}})/\\tau)$ between nearby and distant negatives?",
        check: (sim: LabM8Sim) => sim.tau < 0.15
      },
      microCheck: {
        question:
          "Suppose a single hard negative accidentally sits *closer* to anchor $z_a$ than the positive view ($s_{n,1} = 0.90 > s_p = 0.80$). An engineer shrinks temperature $\\tau \\to 0^+$ expecting InfoNCE loss $L(\\tau)$ to drop toward zero. What actually happens?",
        options: [
          "Loss drops exponentially to zero because the positive logit $s_p / \\tau$ grows toward $+\\infty$",
          "Loss stabilizes at the collapse ceiling $\\ln(K+1)$ regardless of $\\tau$",
          "Loss explodes toward $+\\infty$ as $(s_{n,1} - s_p)/\\tau$, because the misranked hard negative dominates the log-sum-exp denominator",
          "All $K$ negative softmax weights equalize toward $1/K$ as $\\tau \\to 0^+$"
        ],
        correctIndex: 2,
        hint: "What happens to the dominant term $\\exp((s_{n,1} - s_p)/\\tau)$ inside $L(\\tau) = \\ln\\big(1 + \\sum_j \\exp((s_{n,j} - s_p)/\\tau)\\big)$ when $s_{n,1} - s_p = +0.10 > 0$ and $\\tau \\to 0^+$?",
        explanation:
          "Lowering $\\tau \\to 0^+$ sends InfoNCE to zero only when $s_p > \\max_j s_{n,j}$. Whenever any negative outranks the positive ($s_{n,1} > s_p$), its positive exponent $(s_{n,1} - s_p)/\\tau$ diverges linearly to $+\\infty$."
      },
      formalization: {
        label: "Temperature Gradient",
        formula:
          "\\nabla_{z_a} L_{\\text{InfoNCE}} = \\frac{1}{\\tau} \\sum_{j=1}^K p_j (z_{n,j} - z_p)",
        citations: ["lippe2025uvadlc"]
      }
    },
    {
      id: "step-3",
      title: "Uniformity vs. Dimensional Collapse",
      bridgePages: [
        {
          id: "bridge-m8-3",
          kicker: "Information Capacity",
          title: "Why Alignment Alone Fails Without Uniformity",
          body: "In Steps 1 and 2, you aligned positive views and sharpened focus onto hard negatives. Now ask why negative keys are essential in the first place. If an encoder is rewarded solely for shrinking positive chord distance $\\|z_a - z_p\\|^2$, its easiest zero-loss shortcut is **dimensional collapse**: map every image to one constant vector $(1, 0)$.\n\nA collapsed encoder scores zero alignment error, yet every distance between distinct scenes also drops to zero. That pushes uniformity to $L_{\\mathrm{unif}} = \\ln(e^0) = 0$ and erases all useful features. Contrastive repulsion breaks that shortcut by spreading embeddings evenly around $S^1$ so $I(z_a; z_p) \\ge \\ln(K+1) - L_{\\mathrm{InfoNCE}}$ stays large, preparing for wide adversarial margins in [Lab M.9](#lab=adversarial-geometry-fgsm-pgd-robustness).",
          callout: "Alignment without uniformity collapses all features to a single constant point; negative repulsion preserves information capacity."
        }
      ],
      body: "On screen right now, the red dashed overlay shows **dimensional collapse**: every representation piles onto anchor $z_a$ at $(1, 0)$, pinning the dashed red ceiling at $\\ln(K+1) = \\ln 5 \\approx 1.61$ nats. Meanwhile, only $K = 4$ negative keys sit on $S^1$, capping the mutual-information bound $I(z_a; z_p) \\ge \\ln(K+1) - L_{\\mathrm{InfoNCE}}$ below `1.61` nats.\n\nA teammate claims that `4` evenly spaced negatives already provide all the contrastive signal an encoder needs to certify high mutual information. Dismiss the collapsed baseline and construct a dense uniform ring of negatives that lifts the $\\ln(K+1)$ ceiling well above `2.5` nats.",
      tryPrompt: "Dismiss the collapsed baseline and establish a dense uniform ring of negative keys that lifts the $\\ln(K+1)$ mutual-information ceiling above `2.5` nats.",
      whyExplanation:
        "You just verified why large negative batches matter in self-supervised learning. Populating $S^1$ with many evenly spaced distractors raises the ceiling $\\ln(K+1)$ in $I(z_a; z_p) \\ge \\ln(K+1) - L_{\\mathrm{InfoNCE}}$ while keeping Gaussian uniformity $L_{\\mathrm{unif}}$ strongly negative instead of collapsing to `0`.\n\nBecause $\\ln(K+1)$ grows only logarithmically, real systems like SimCLR, CLIP, and MoCo trade extra cross-GPU memory or momentum queues to scale $K$ into the thousands.",
      takeaway:
        "Useful contrastive embeddings balance tight positive alignment against dense, uniform hypersphere spread to certify high mutual information.",
      presetPatch: { tau: 0.20, numNegatives: 4, spread: 0.30, showCollapsed: true },
      visibleControls: ["numNegatives", "showCollapsed"],
      visibleLayers: ["ring", "collapse", "sweep"],
      focusHandles: [],
      goal: {
        prompt: "Replace the collapsed baseline with a densely populated uniform ring of negative keys that raises the $\\ln(K+1)$ ceiling well above the active InfoNCE curve.",
        hint: "Since $L_{\\mathrm{InfoNCE}} \\ge 0$, what is the maximum mutual information $\\ln(K+1) - L_{\\mathrm{InfoNCE}}$ can certify at $K = 4$ versus a much larger negative pool, and which overlay shows the collapsed baseline?",
        check: (sim: LabM8Sim) => sim.numNegatives >= 12 && !sim.showCollapsed
      },
      formalization: {
        label: "Hypersphere Uniformity",
        formula:
          "L_{\\text{unif}} = \\ln \\mathbb{E}_{x, y \\sim p_{\\text{data}}} \\left[ e^{-2 \\|f(x) - f(y)\\|^2} \\right]",
        citations: ["lippe2025uvadlc"]
      }
    }
  ],

  masteryQuiz: [
    {
      id: "quiz-1",
      title: "Why Normalization Alone Cannot Stop Collapse",
      question:
        "An engineer removes all negative keys from a contrastive loss so it minimizes only $\\|z_a - z_p\\|^2$, arguing that $L_2$ normalization ($\\|z\\|_2 = 1$) already prevents collapse because outputs cannot shrink to the zero vector. What flaw breaks their argument?",
      options: [
        "The encoder can still output the exact same unit vector $(1, 0)$ for every input, satisfying $\\|z\\|_2 = 1$ and zero alignment error while destroying all scene information",
        "Without negative keys, $L_2$ normalization causes cosine similarities to diverge above `+1`",
        "Minimizing positive chord distance on $S^1$ automatically maximizes hypersphere uniformity $L_{\\text{unif}}$",
        "Removing negative keys forces positive pairs to sit on opposite sides of $S^1$"
      ],
      correctIndex: 0,
      hint: "Does the constant function $f(x) = (1, 0)$ satisfy both $\\|f(x)\\|_2 = 1$ and $\\|f(x_a) - f(x_p)\\|^2 = 0$?",
      explanation:
        "$L_2$ normalization prevents zero-norm collapse and norm inflation, not constant-vector collapse. Mapping every frame to one unit vector achieves zero alignment loss on $S^1$ unless negative repulsion (or explicit variance/covariance terms like VICReg) pushes distinct scenes apart."
    },
    {
      id: "quiz-2",
      title: "Temperature Scaling With a Misranked Negative",
      question:
        "In an InfoNCE batch, positive similarity is $s_p = 0.80$ while one hard look-alike negative sits closer at $s_{n,1} = 0.90$. What happens to $L_{\\mathrm{InfoNCE}}$ when you slash temperature $\\tau$ from `0.50` down to `0.05`?",
      options: [
        "Loss drops steadily toward `0` because low $\\tau$ always improves hard-negative separation",
        "Loss jumps sharply upward because the misranked negative's positive gap $(0.90 - 0.80)/\\tau$ magnifies `10x` inside the exponential",
        "Loss stays fixed at $\\ln(K+1)$ because $s_p$ and $s_{n,1}$ are both positive",
        "Gradient on $z_a$ drops to zero because all softmax probabilities equalize to $1/K$"
      ],
      correctIndex: 1,
      hint: "How does $(s_{n,1} - s_p)/\\tau = (0.90 - 0.80)/\\tau$ behave at $\\tau = 0.50$ versus $\\tau = 0.05$ inside $L(\\tau) = \\ln(1 + \\sum_j e^{(s_{n,j} - s_p)/\\tau})$?",
      explanation:
        "At $\\tau = 0.50$, the exponent $(0.10)/0.50 = 0.20$ is mild; at $\\tau = 0.05$, it jumps `10x` to `2.0`, driving $L_{\\mathrm{InfoNCE}}$ sharply above `2.0` nats and concentrating massive corrective gradient on the misranked hard negative."
    },
    {
      id: "quiz-3",
      title: "Diagnosing Collapse From Metrics",
      question:
        "After training a contrastive model with $K$ negatives, you observe alignment error $\\|z_a - z_p\\|^2 = 0$, uniformity potential $L_{\\text{unif}} = 0$, and InfoNCE loss equal to $\\ln(K+1)$. What do these three numbers prove?",
      options: [
        "The encoder achieved the theoretical maximum mutual information possible for batch size $K$",
        "Every negative key sits diametrically opposite the anchor on the unit circle",
        "All representations have collapsed to a single constant vector, giving random-chance probability $1/(K+1)$ and zero separability",
        "Temperature $\\tau$ was set too small, causing floating-point underflow in the softmax"
      ],
      correctIndex: 2,
      hint: "What does $L_{\\text{unif}} = \\ln \\mathbb{E}[e^{-2\\|z_i - z_j\\|^2}] = 0$ tell you about every pairwise distance $\\|z_i - z_j\\|$?",
      explanation:
        "For $e^{-2\\|z_i - z_j\\|^2}$ to average to `1` ($\\ln 1 = 0$), every pairwise distance must be `0`. All vectors sit at one point, tying all $K + 1$ softmax logits and pinning InfoNCE at the random-guess ceiling $\\ln(K+1)$."
    },
    {
      id: "quiz-4",
      title: "Logarithmic Scaling of the Mutual Information Bound",
      question:
        "Using the InfoNCE bound $I(z_a; z_p) \\ge \\ln(K+1) - L_{\\text{InfoNCE}}$, a team wants to raise their certifiable mutual-information ceiling by $+2.30$ nats (approximately $\\ln 10$). Roughly how must they change the number of negative keys $K$?",
      options: [
        "Multiply $K$ by roughly `10x`, because the ceiling grows only logarithmically as $\\ln(K+1)$",
        "Add `2` or `3` extra negative keys per batch, because $\\ln(K+1)$ grows linearly with $K$",
        "Halve temperature $\\tau$ instead, which raises the $\\ln(K+1)$ ceiling without changing $K$",
        "Double the embedding dimension $d$, which multiplies $\\ln(K+1)$ by $d$"
      ],
      correctIndex: 0,
      hint: "How much larger must $K + 1$ become so that $\\ln(K_{\\text{new}} + 1) - \\ln(K_{\\text{old}} + 1) \\approx \\ln 10 \\approx 2.30$?",
      explanation:
        "Because $\\ln(10(K+1)) = \\ln(K+1) + \\ln 10 \\approx \\ln(K+1) + 2.30$, each additive $+2.30$ nat increase in the certifiable mutual-information ceiling requires an order-of-magnitude (`10x`) increase in negatives $K$, motivating large cross-GPU batches (SimCLR/CLIP) and momentum queues (MoCo)."
    },
    {
      id: "quiz-5",
      title: "Uniformity-Tolerance Tradeoff at Tiny Tau",
      question:
        "Why can setting an excessively tiny temperature $\\tau$ hurt downstream linear-probe classification accuracy even when it drives the contrastive training loss very low?",
      options: [
        "It pushes positive augmented views toward opposite sides of the unit circle",
        "It flattens softmax weights toward $1/K$, weakening repulsion on hard distractors",
        "It disables $L_2$ normalization so embedding norms diverge during backpropagation",
        "It concentrates almost all repulsion onto the nearest neighbors, pushing apart semantically identical instances that appear as chance false negatives in unlabeled batches"
      ],
      correctIndex: 3,
      hint: "In an unlabeled mini-batch, what happens when two different photos of stop signs appear as an anchor and a batch negative?",
      explanation:
        "In unlabeled batches, the closest negative keys often belong to the same semantic class (false negatives). Excessively tiny $\\tau$ focuses extreme repulsive gradient onto those nearest neighbors, fracturing tight semantic clusters needed downstream."
    }
  ],

  diveDeeper: [
    {
      id: "dd-intro-1",
      slideIds: ["intro-0-overview", "intro-1"],
      title: "InfoNCE as Multi-Class Cross-Entropy Over Unlabeled Views",
      category: "theory",
      markdown: "Given an anchor view $x_a$, a positive view $x_p$ from the same scene, and $K$ independently sampled negatives $\\{x_{n,j}\\}_{j=1}^K$, InfoNCE treats representation learning as $(K+1)$-way classification with similarity logits $s_i = z_a^\\top z_i / \\tau$. The Bayes-optimal scoring function satisfies $\\exp(z_a^\\top z / \\tau) \\propto p(z \\mid z_a) / p(z)$, proving that InfoNCE implicitly learns the exact log density ratio between paired views and independent marginals without ever needing to normalize a generative decoder.",
      formula: "\\exp\\!\\left(\\frac{z_a^\\top z}{\\tau}\\right) \\propto \\frac{p(z \\mid z_a)}{p(z)}",
      citations: ["lippe2025uvadlc", "radford2021clip"]
    },
    {
      id: "dd-intro-2",
      slideId: "intro-2",
      title: "Hypersphere Geometry: Cosine Similarity vs Squared Chord Distance",
      category: "theory",
      markdown: "When embeddings are $L_2$-normalized so $\\|z_a\\|_2 = \\|z_p\\|_2 = 1$, Euclidean distance and cosine similarity become exact affine functions of one another: $\\|z_a - z_p\\|_2^2 = \\|z_a\\|_2^2 + \\|z_p\\|_2^2 - 2 z_a^\\top z_p = 2 - 2\\cos\\theta$. Projecting onto the compact hypersphere $S^{d-1}$ prevents trivial norm inflation where scaling all logits by a constant $c \\to \\infty$ drives loss artificially to zero without improving angular separation, and makes the uniform distribution well defined.",
      formula: "\\|z_a - z_p\\|_2^2 = 2 - 2\\, z_a^\\top z_p = 2(1 - \\cos\\theta), \\quad z_a, z_p \\in S^{d-1}",
      citations: ["lippe2025uvadlc"]
    },
    {
      id: "dd-intro-3",
      slideId: "intro-3",
      title: "Implicit Hard-Negative Mining in the InfoNCE Gradient",
      category: "theory",
      markdown: "Differentiating $L_{\\mathrm{InfoNCE}} = -s_p/\\tau + \\ln(e^{s_p/\\tau} + \\sum_j e^{s_{n,j}/\\tau})$ with respect to anchor $z_a$ yields $\\nabla_{z_a} L = \\frac{1}{\\tau} \\sum_{j=1}^K p_j (z_{n,j} - z_p)$, where $p_j = e^{s_{n,j}/\\tau} / Z$ is the softmax weight of negative $j$. Notice that the gradient vanishes on easy negatives ($p_j \\approx 0$) and automatically allocates almost all repulsive push to hard negatives with high cosine similarity $s_{n,j}$ near the anchor.",
      formula: "\\nabla_{z_a} L_{\\mathrm{InfoNCE}} = \\frac{1}{\\tau} \\sum_{j=1}^K p_j (z_{n,j} - z_p), \\quad p_j = \\frac{\\exp(z_a^\\top z_{n,j}/\\tau)}{\\exp(z_a^\\top z_p/\\tau) + \\sum_m \\exp(z_a^\\top z_{n,m}/\\tau)}",
      citations: ["lippe2025uvadlc"]
    },
    {
      id: "dd-intro-4",
      slideId: "intro-4",
      title: "The Uniformity-Tolerance Dilemma of Temperature Scaling",
      category: "architecture",
      markdown: "Wang and Liu showed that temperature $\\tau$ controls the exact hardness-awareness of contrastive loss. As $\\tau \\to 0^+$, the log-sum-exp denominator approaches $\\max_j (z_a^\\top z_{n,j}) / \\tau$, turning InfoNCE into a pure hardest-negative margin loss. While sharp $\\tau$ promotes local separation and high uniformity, real unlabeled batches inevitably include same-class false negatives; moderate values (typically $\\tau \\in [0.07, 0.2]$ in SimCLR and CLIP) balance uniformity against semantic tolerance.",
      formula: "\\lim_{\\tau \\to 0^+} \\tau \\ln \\sum_{j=1}^K \\exp\\!\\left(\\frac{s_{n,j}}{\\tau}\\right) = \\max_{1 \\le j \\le K} s_{n,j}",
      citations: ["lippe2025uvadlc", "radford2021clip"]
    },
    {
      id: "dd-intro-5",
      slideId: "intro-5",
      title: "Alignment-Uniformity Decomposition and Non-Contrastive Alternatives",
      category: "architecture",
      markdown: "Wang and Isola proved that in the infinite-negative limit $K \\to \\infty$, InfoNCE decomposes cleanly into two competing terms on $S^{d-1}$: positive **alignment** $\\mathbb{E}[\\|z_a - z_p\\|^2]$ and hypersphere **uniformity** $\\ln \\mathbb{E}[e^{-2\\|z_i - z_j\\|^2}]$, whose unique minimizer is the uniform distribution on $S^{d-1}$. Non-contrastive frameworks like VICReg and JEPA ([Lab 4.3](#lab=world-models-jepa-mpc)) avoid explicit negative queues by directly penalizing feature variance collapse and off-diagonal covariance.",
      formula: "L_{\\mathrm{InfoNCE}} \\xrightarrow{K \\to \\infty} \\frac{1}{\\tau}\\mathbb{E}[-z_a^\\top z_p] + \\mathbb{E}_{z_a}\\!\\left[\\ln \\mathbb{E}_{z_n}[e^{z_a^\\top z_n / \\tau}]\\right]",
      citations: ["lippe2025uvadlc", "bardes2022vicreg"]
    },
    {
      id: "dd-step-1",
      slideId: "step-1",
      title: "Projection Heads and Augmentation Invariance Design",
      category: "architecture",
      markdown: "In SimCLR and CLIP, InfoNCE is applied after a lightweight nonlinear MLP **projection head** $z = g(h(x))$ rather than directly on the backbone feature $h(x)$, and $g$ is discarded after pre-training. Why? Pulling augmented views too tightly together can erase useful nuisance attributes (like exact color or orientation) inside $z$; the projection head absorbs strict augmentation invariance while letting backbone features $h(x)$ retain richer geometric cues for downstream robotic perception.",
      formula: "h = f_{\\text{backbone}}(x), \\quad z = \\frac{g_{\\text{proj}}(h)}{\\|g_{\\text{proj}}(h)\\|_2}",
      citations: ["lippe2025uvadlc", "radford2021clip"]
    },
    {
      id: "dd-bridge-m8-2",
      slideId: "bridge-m8-2",
      title: "Learnable Temperature Logits and Gradient Magnitude Stability",
      category: "systems",
      markdown: "Because the InfoNCE gradient scales inversely with $\\tau$, very small temperatures multiply gradient norms by $1/\\tau$ and can destabilize mixed-precision (`fp16`/`bf16`) training unless logits are clamped. Vision-language models such as CLIP parameterize a learnable log-inverse temperature $\\ln(1/\\tau)$ capped at $\\ln(100)$ ($\\tau \\ge 0.01$), letting optimization smoothly sharpen hard-negative contrast as positive alignment improves early in training.",
      formula: "\\left\\|\\nabla_{z_a} L_{\\mathrm{InfoNCE}}\\right\\|_2 \\le \\frac{2}{\\tau} \\sum_{j=1}^K p_j = \\frac{2(1 - p_{\\text{pos}})}{\\tau}",
      citations: ["radford2021clip", "lippe2025uvadlc"]
    },
    {
      id: "dd-step-2",
      slideId: "step-2",
      title: "Asymptotic Behavior of InfoNCE Loss Across Temperature Sweeps",
      category: "theory",
      markdown: "Consider the exact loss curve $L(\\tau) = \\ln\\left(1 + \\sum_{j=1}^K \\exp((s_{n,j} - s_p)/\\tau)\\right)$ plotted on the right panel. When $s_p > \\max_j s_{n,j}$, every exponent $(s_{n,j} - s_p)/\\tau$ is strictly negative, so $L(\\tau) \\to 0$ exponentially as $\\tau \\to 0^+$. Conversely, if even one negative sits closer to the anchor than $z_p$ ($s_{n,j} > s_p$), shrinking $\\tau \\to 0^+$ drives $L(\\tau) \\sim (s_{n,j} - s_p)/\\tau \\to +\\infty$, exploding the loss against the misranked hard negative.",
      formula: "L(\\tau) = \\ln\\!\\left(1 + \\sum_{j=1}^K \\exp\\!\\left(\\frac{s_{n,j} - s_p}{\\tau}\\right)\\right)",
      citations: ["lippe2025uvadlc"]
    },
    {
      id: "dd-bridge-m8-3",
      slideId: "bridge-m8-3",
      title: "Complete vs Dimensional Collapse in Representation Spaces",
      category: "theory",
      markdown: "Beyond complete collapse to one single vector, deep encoders can also suffer **dimensional collapse**, where embeddings occupy only a low-rank subspace inside $\\mathbb{R}^d$ while remaining dimensions decay to zero singular value. Tracking the effective rank (entropy of normalized covariance singular values) alongside $L_{\\mathrm{unif}}$ diagnoses dimensional collapse early; strong negative diversity or explicit covariance decorrelation ([Lab 4.3](#lab=world-models-jepa-mpc)) keeps the full representation spectrum active.",
      formula: "\\mathrm{erank}(\\Sigma_z) = \\exp\\!\\left(-\\sum_{i=1}^d \\tilde{\\sigma}_i \\ln \\tilde{\\sigma}_i\\right), \\quad \\tilde{\\sigma}_i = \\frac{\\sigma_i}{\\sum_m \\sigma_m}",
      citations: ["bardes2022vicreg", "lippe2025uvadlc"]
    },
    {
      id: "dd-step-3",
      slideId: "step-3",
      title: "Deriving the InfoNCE Mutual Information Lower Bound and Batch Scaling",
      category: "systems",
      markdown: "Applying Jensen's inequality to the optimal density-ratio form of InfoNCE yields $I(z_a; z_p) \\ge \\ln(K+1) - L_{\\mathrm{InfoNCE}}$, directly connecting contrastive learning to KL divergence and mutual information in [Lab M.1](#lab=bayes-decision-kl-divergence). Because the bound saturates at $\\ln(K+1)$, estimating high mutual information requires exponentially large $K$; distributed systems achieve large effective $K$ via cross-GPU `all_gather` batches (SimCLR/CLIP) or momentum memory queues (MoCo), while smooth hypersphere spacing feeds into adversarial margin robustness in [Lab M.9](#lab=adversarial-geometry-fgsm-pgd-robustness).",
      formula: "I(z_a; z_p) = D_{\\mathrm{KL}}\\big(p(z_a, z_p) \\parallel p(z_a)p(z_p)\\big) \\ge \\ln(K + 1) - L_{\\mathrm{InfoNCE}}",
      citations: ["bishop2006prml", "lippe2025uvadlc", "radford2021clip"]
    }
  ]
};
