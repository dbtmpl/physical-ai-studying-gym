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
      id: "intro-1",
      kicker: "Self-Supervised Perception",
      title: "1. Learning Representations Without Human Labels",
      body: "Imagine an autonomous vehicle fleet recording millions of camera frames every week, far too many for humans to label by hand. **Contrastive learning** turns raw unlabeled video into a self-supervised matching game by creating two altered views (such as a random crop and a color shift) of the same scene. We call the first view the blue **anchor** $z_a$ and the second altered view of the same scene the green **positive view** $z_p$, while $K$ embeddings from unrelated frames serve as orange **negative keys** $z_{n,j}$.\n\nLook at the left panel right now: all embeddings sit on a circle of radius `1`, with anchor $z_a$ fixed at $(1, 0)$, a draggable green handle for positive $z_p$ connected by a dashed green chord, and $K$ orange negative dots whose sizes show how strongly the loss penalizes each distractor. On the right panel, the blue curve plots the **InfoNCE loss** as a function of **temperature** $\\tau$, sitting beneath the dashed random-guess ceiling $\\ln(K+1)$. Next, we see why forcing every embedding onto this unit circle matters so much.",
      callout: "Contrastive learning trains vision encoders without labels by matching two views of the same scene against K unrelated distractors.",
      presetPatch: { tau: 0.25, numNegatives: 8, spread: 0.55, showCollapsed: false },
      visibleLayers: ["ring"],
      canvasStage: "ring"
    },
    {
      id: "intro-2",
      kicker: "Positive Alignment",
      title: "2. Unit-Circle Geometry and Positive Alignment",
      body: "Slide 1 introduced the anchor $z_a$ and its matching positive view $z_p$. Why do we constrain every embedding to sit on a circle of length `1` instead of letting vectors roam anywhere in 2D space? Without a length cap, a neural encoder could cheat the matching game simply by stretching vector lengths toward infinity so dot products blow up regardless of direction. **L2 normalization** ($z \\leftarrow z / \\|z\\|_2$) divides every vector by its own length, placing all features on the **unit circle** $S^1$.\n\nOn $S^1$, the dot product between two vectors equals **cosine similarity**, $z_a^\\top z_p = \\cos\\theta$, which depends purely on the angle $\\theta$ between them (`+1` when perfectly aligned, `-1` when sitting on opposite sides). Shrinking that spread angle $\\theta$ pulls the squared **chord distance** $\\|z_a - z_p\\|^2 = 2 - 2\\cos\\theta$ (called **alignment error**) toward zero. Pulling augmented views together teaches the encoder to ignore superficial crop and lighting shifts while preserving true scene identity. Next, we see how negative distractors shape the rest of the circle.",
      callout: "Normalizing embeddings onto the unit circle turns similarity into pure angle, preventing length-scaling shortcuts.",
      presetPatch: { tau: 0.25, numNegatives: 8, spread: 0.18, showCollapsed: false },
      visibleLayers: ["ring", "alignment"],
      canvasStage: "alignment"
    },
    {
      id: "intro-3",
      kicker: "Hard-Negative Contrast",
      title: "3. Why Softmax Weights Concentrate on Nearby Neighbors",
      body: "Slide 2 showed how pulling $z_a$ and $z_p$ together builds invariance to camera augmentations. Now imagine a multiple-choice quiz with $K + 1$ answers: given anchor $z_a$, the encoder must pick its matching positive $z_p$ out of $K$ unrelated negative keys $z_{n,j}$. **InfoNCE** (short for Noise-Contrastive Estimation) converts those cosine similarities into choice probabilities using a softmax layer, then charges negative log-likelihood $-\\ln p_{\\text{pos}}$ for the true match.\n\nWhy are the orange negative dots around the left circle drawn at completely different sizes? Not all distractors confuse the model equally. Faraway negatives on the opposite side of the circle (**easy negatives**) have low cosine similarity and already sit safely away from $z_a$. Nearby orange dots (**hard negatives**), representing look-alike scenes that sit close to $z_a$, earn much higher softmax probability $p_j$. Because the gradient pushes each negative away in proportion to $p_j$, those close look-alikes draw larger circle radii and receive the strongest repulsive force. Next, we see how one dial sharpens or softens that spotlight.",
      callout: "Softmax probability weights focus repulsive gradients automatically onto nearby look-alike distractors rather than distant easy negatives.",
      presetPatch: { tau: 0.18, numNegatives: 12, spread: 0.45, showCollapsed: false },
      visibleLayers: ["ring", "negatives"],
      canvasStage: "negatives"
    },
    {
      id: "intro-4",
      kicker: "Temperature Sharpening",
      title: "4. Tuning Temperature Tau on the Loss Landscape",
      body: "Slide 3 revealed that nearby hard negatives absorb more gradient than distant easy negatives. **Temperature** $\\tau > 0$ is the sensitivity dial that controls how sharply the softmax focuses on those closest neighbors. Before exponentiating, InfoNCE divides every cosine similarity by $\\tau$, effectively scaling all similarity gaps by $1/\\tau$.\n\nWhen $\\tau$ is large, dividing by a big number flattens similarity differences so every orange negative around the circle receives roughly equal weight near $1/K$. Lowering $\\tau$ turns the softmax into a tight spotlight: similarity gaps magnify rapidly, enlarging the orange dots closest to $z_a$ while shrinking faraway ones. Whenever the positive match beats every distractor ($s_{\\text{pos}} > s_{\\text{neg}}$), lowering $\\tau$ pulls the orange marker steeply down the right-hand loss curve. There is an honest engineering tradeoff, however: setting $\\tau$ too tiny over-repels nearby **false negatives** (distinct frames that still belong to the same semantic class), fracturing clean clusters. Next, we examine what happens when negative repulsion vanishes altogether.",
      callout: "Lowering temperature tau sharpens softmax focus onto nearby hard negatives, trading stronger separation against false-negative repulsion.",
      presetPatch: { tau: 0.09, numNegatives: 10, spread: 0.30, showCollapsed: false },
      visibleLayers: ["ring", "sweep"],
      canvasStage: "sweep"
    },
    {
      id: "intro-5",
      kicker: "Uniformity vs Collapse",
      title: "5. Avoiding Constant-Vector Dimensional Collapse",
      body: "Slides 2 through 4 showed how alignment pulls matching views together while negative keys push unrelated scenes apart. What happens if you try to learn without negatives, rewarding only tight alignment? The neural network immediately discovers a trivial shortcut called **dimensional collapse**: map every single input frame to the exact same constant point $(1, 0)$, shown by the red dashed cluster on the left panel. That collapsed encoder achieves zero alignment error while throwing away 100 percent of visual information.\n\nNotice how the right panel catches collapse immediately: when every vector piles onto $(1, 0)$, all $K + 1$ quiz options tie at probability $1/(K+1)$, pinning InfoNCE loss at the dashed red ceiling $\\ln(K+1)$ and driving **uniformity** to `0`. Negative repulsion defeats collapse by spreading features evenly around $S^1$, making the Gaussian **uniformity potential** $L_{\\mathrm{unif}} = \\ln \\mathbb{E}[e^{-2\\|z_i - z_j\\|^2}]$ strongly negative and lifting the mutual-information lower bound $I(z_a; z_p) \\ge \\ln(K+1) - L_{\\mathrm{InfoNCE}}$ (connecting directly back to [Lab M.1](#lab=bayes-decision-kl-divergence)). Smooth, well-spread representations also support adversarial margin safety in [Lab M.9](#lab=adversarial-geometry-fgsm-pgd-robustness) and latent world models in [Lab 4.3](#lab=world-models-jepa-mpc). Next, take the controls yourself.",
      callout: "Without negative repulsion, alignment alone collapses every input to one constant vector at loss ceiling ln(K + 1).",
      presetPatch: { tau: 0.22, numNegatives: 12, spread: 0.35, showCollapsed: true },
      visibleLayers: ["ring", "collapse", "sweep"],
      canvasStage: "collapse"
    }
  ],

  steps: [
    {
      id: "step-1",
      title: "Positive Pair Alignment",
      body: "Start by putting the unit-circle geometry from Slide 2 directly under your fingers. Right now, the green **positive view** $z_p$ sits far away from the blue **anchor** $z_a$ at $(1, 0)$, stretching a long dashed green chord across $S^1$. Because the angle $\\theta$ between the two crops of the same scene is wide, alignment error $\\|z_a - z_p\\|^2$ is high and the positive logit barely stands out from nearby orange distractors.\n\nDrag the green `Positive z_p` handle around the circle toward the blue anchor (or use the Spread Angle slider) until the two augmented views align tightly and the dashed chord nearly vanishes. Watch both the `Alignment` readout and the orange dot on the right-hand InfoNCE curve respond as cosine similarity approaches `+1`.",
      tryPrompt: "Pull the green positive view tightly onto the blue anchor on the unit circle until the alignment chord nearly vanishes and InfoNCE loss falls.",
      whyExplanation:
        "You just minimized contrastive alignment error on the unit circle $S^1$. Closing the angular gap $\\theta$ raises the positive cosine similarity $s_{\\text{pos}} = \\cos\\theta$ toward `+1` and shrinks squared chord distance $\\|z_a - z_p\\|^2 = 2 - 2\\cos\\theta$ toward zero. Boosting the numerator $\\exp(s_{\\text{pos}}/\\tau)$ lifts the positive softmax probability and builds invariance across camera crops and lighting shifts.",
      takeaway:
        "Tight positive alignment maps augmented views of the same scene to nearly identical unit vectors on the hypersphere.",
      presetPatch: { tau: 0.30, numNegatives: 8, spread: 0.55, showCollapsed: false },
      visibleControls: ["spread"],
      visibleLayers: ["ring", "alignment"],
      focusHandles: ["spread"],
      goal: {
        prompt: "Align the augmented positive view closely with the anchor on the unit circle so alignment error approaches zero and InfoNCE loss drops.",
        hint: "Drag the green Positive handle upward toward the blue anchor or reduce the Spread Angle slider until the dashed green chord becomes very short.",
        check: (sim: LabM8Sim) => sim.spread < 0.2
      },
      microCheck: {
        question:
          "During contrastive training on autonomous driving video, an encoder receives two different camera crops of the same intersection as $(z_a, z_p)$. What geometric property does pulling $z_a$ and $z_p$ together on $S^1$ create?",
        options: [
          "Augmentation invariance, because both views map to nearly the same unit direction with near-zero chord distance",
          "Maximum gradient variance across mini-batches by pushing all embeddings toward infinite length",
          "Dimensional collapse, because aligning two views of one scene forces every unrelated scene onto the same point",
          "Elimination of the softmax denominator so negative keys no longer affect training"
        ],
        correctIndex: 0,
        hint: "Think about what happens to two views of the same scene when their angle $\\theta$ on the unit circle shrinks to zero.",
        explanation:
          "Minimizing $\\|z_a - z_p\\|^2$ on the unit sphere encourages **alignment**: different crops or lighting shifts of the same scene land at the same direction, making downstream perception invariant to nuisance changes."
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
          body: "In Step 1, you improved InfoNCE by moving the positive view $z_p$ closer to the anchor $z_a$. In real perception stacks and latent world models such as [Lab 4.3](#lab=world-models-jepa-mpc), the harder challenge is separating visually similar states that happen to be different moments in time. Unlike faraway antipodal negatives on the opposite side of $S^1$, these nearby **hard negatives** sit right beside $z_a$ and easily fool downstream planners.\n\nDividing every cosine similarity by **temperature** $\\tau$ turns the softmax denominator into an automatic hardness filter. When $\\tau$ is high, repulsive gradient spreads thinly across all $K$ keys. When $\\tau$ is small, the exponential magnifies tiny similarity gaps so the closest distractors absorb almost all of the repulsive push. Next, tune temperature directly and watch the orange circles resize.",
          callout: "Temperature tau acts as a zoom lens on similarity gaps, shifting softmax weight onto the hardest nearby distractors."
        }
      ],
      body: "Right now, the positive pair starts moderately aligned while **temperature** $\\tau$ sits fairly high, flattening the logit gaps. Because a large $\\tau$ dilutes similarity differences, all ten orange negative circles around $S^1$ look nearly the same size, meaning distant easy distractors steal gradient attention away from close look-alikes.\n\nMove the Temperature Tau control into the sharp hard-negative mining regime (and optionally vary Negative Keys K to see denser distractors). Watch the closest orange neighbors swell in radius while faraway antipodal dots shrink, and track the orange marker sliding steeply downward along the blue loss curve on the right panel.",
      tryPrompt: "Sharpen temperature tau into the hard-negative regime so softmax penalty concentrates onto the closest orange distractors and InfoNCE loss drops steeply.",
      whyExplanation:
        "You just activated InfoNCE's built-in hard-negative mining mechanism. Scaling cosine similarities by $1/\\tau$ amplifies gaps between neighboring and distant keys before exponentiation, causing softmax weights $p_j$ to decay exponentially for faraway vectors and concentrate onto the closest neighbors. Because $s_{\\text{pos}}$ beats every $s_{\\text{neg}}$, sharpening drives InfoNCE steeply downward, though pushing $\\tau$ too low in real datasets risks over-repelling same-class false negatives.",
      takeaway:
        "Low temperature tau concentrates softmax probability and repulsive gradient onto the closest hard-negative neighbors.",
      presetPatch: { tau: 0.45, numNegatives: 10, spread: 0.32, showCollapsed: false },
      visibleControls: ["tau", "numNegatives"],
      visibleLayers: ["ring", "negatives", "sweep"],
      focusHandles: [],
      goal: {
        prompt: "Enter the sharp hard-negative regime where softmax weight concentrates onto the closest orange distractors and InfoNCE loss drops steeply.",
        hint: "Lower Temperature Tau toward the left end of the curve until the nearest orange dots grow noticeably larger than distant ones.",
        check: (sim: LabM8Sim) => sim.tau < 0.15
      },
      microCheck: {
        question:
          "While $s_{\\text{pos}} > s_{\\text{neg}}$ on the unit circle, an engineer sharply decreases temperature $\\tau$ toward `0.05`. How do the repulsive softmax weights $p_j$ across the $K$ negative keys change?",
        options: [
          "Every negative key approaches an identical uniform weight $1/K$ around the circle",
          "Distant antipodal negatives on the far side of the circle absorb the strongest gradient push",
          "Softmax weight concentrates sharply onto the closest hard negatives while distant keys shrink near zero",
          "The positive chord distance $\\|z_a - z_p\\|^2$ automatically doubles on the unit circle"
        ],
        correctIndex: 2,
        hint: "Check how dividing cosine logits by a tiny $\\tau$ affects $\\exp(s_j / \\tau)$ for large versus small similarities $s_j$.",
        explanation:
          "Small $\\tau$ multiplies logit gaps by $1/\\tau$, so the exponential gives exponentially more weight to the largest negative similarities (the closest hard negatives) while suppressing distant distractors."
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
          body: "In Steps 1 and 2, you aligned positive views and sharpened focus onto hard negatives. Now consider why negative keys are indispensable in the first place. If an encoder is rewarded solely for shrinking positive chord distance $\\|z_a - z_p\\|^2$, its easiest zero-loss solution is **dimensional collapse**: map every camera image to one constant vector $(1, 0)$.\n\nA collapsed encoder scores perfect zero alignment error, yet every pairwise distance between distinct scenes also drops to zero, degrading the uniformity metric to $L_{\\mathrm{unif}} = \\ln(e^0) = 0$ and erasing all useful features. Contrastive repulsion breaks that shortcut by pushing embeddings evenly around the hypersphere so the mutual-information bound $I(z_a; z_p) \\ge \\ln(K+1) - L_{\\mathrm{InfoNCE}}$ stays large, paving the way for wide adversarial margins in [Lab M.9](#lab=adversarial-geometry-fgsm-pgd-robustness).",
          callout: "Alignment without uniformity collapses all features to a single constant point; negative repulsion preserves information capacity."
        }
      ],
      body: "On screen right now, the red dashed cluster overlay illustrates **dimensional collapse**: every representation piles onto anchor $z_a$ at $(1, 0)$, pinning the right panel's dashed red line at the random-guess ceiling $\\ln(K+1)$. In addition, only a handful of negative keys are active, leaving wide empty arcs around the circle and a low mutual-information ceiling.\n\nTurn off the collapse overlay to inspect the uniform hypersphere distribution cleanly, and substantially expand the pool of Negative Keys K so distractors populate the ring densely. Watch the dashed $\\ln(K+1)$ ceiling climb on the right chart while the active InfoNCE loss stays well below it, widening the mutual-information gap.",
      tryPrompt: "Dismiss the collapse overlay and build a densely populated uniform ring of negative keys that lifts the ln(K+1) ceiling well above the active loss.",
      whyExplanation:
        "You just saw why large negative batches strengthen self-supervised representation learning. Populating $S^1$ with many evenly spaced distractors raises the ceiling $\\ln(K+1)$ in the mutual-information lower bound $I(z_a; z_p) \\ge \\ln(K+1) - L_{\\mathrm{InfoNCE}}$, while wide pairwise separation keeps the Gaussian uniformity potential $L_{\\mathrm{unif}}$ strongly negative instead of collapsing to `0`.",
      takeaway:
        "Useful contrastive embeddings balance tight positive alignment against dense, uniform hypersphere spread.",
      presetPatch: { tau: 0.20, numNegatives: 4, spread: 0.30, showCollapsed: true },
      visibleControls: ["numNegatives", "showCollapsed"],
      visibleLayers: ["ring", "collapse", "sweep"],
      focusHandles: [],
      goal: {
        prompt: "Replace the collapsed baseline with a densely populated uniform ring of negative keys that pushes the ln(K+1) ceiling well above the active InfoNCE curve.",
        hint: "Toggle Collapse Overlay off and raise Negative Keys K toward the upper end of its slider so many evenly spaced orange keys encircle the ring.",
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
      title: "Why Negatives Prevent Collapse",
      question:
        "An engineer removes all negative keys from a contrastive encoder and trains it purely to minimize $\\|z_a - z_p\\|^2$ on augmented camera views. What failure mode occurs immediately?",
      options: [
        "Dimensional collapse, where the encoder maps every input frame to the same constant vector with zero discriminative value",
        "Gradient explosion, because unit-circle cosine similarity becomes unbounded without negative keys",
        "Perfect uniformity, because minimizing chord distance automatically spreads unrelated scenes evenly around $S^1$",
        "Super-Gaussian rotation, because positive pairs force embeddings onto orthogonal axes"
      ],
      correctIndex: 0,
      hint: "Check what loss a constant function $f(x) = (1, 0)$ gets when only positive alignment is minimized.",
      explanation:
        "Without negative repulsion (or explicit variance/covariance regularizers such as VICReg), outputting one constant vector achieves exact zero alignment error while destroying all semantic information."
    },
    {
      id: "quiz-2",
      title: "Temperature Tau and Hard Negatives",
      question:
        "In an InfoNCE batch containing both visually similar hard negatives and unrelated easy negatives, what happens to the per-sample gradients when you decrease temperature $\\tau$ from `0.50` to `0.10`?",
      options: [
        "Gradient weight spreads evenly across all $K$ negatives regardless of their angle to the anchor",
        "Repulsive gradient concentrates sharply onto the closest hard negatives near the anchor",
        "Positive pairs stop receiving any gradient because $1/\\tau$ cancels out of the numerator",
        "The collapse ceiling $\\ln(K+1)$ drops to zero regardless of how many negatives are present"
      ],
      correctIndex: 1,
      hint: "Remember that cosine logits are divided by $\\tau$ before entering the softmax exponential.",
      explanation:
        "Lowering $\\tau$ amplifies similarity differences by $1/\\tau$, causing softmax weights $p_j$ to concentrate onto the highest-similarity nearby negatives and focus repulsive gradient directly on hard look-alikes."
    },
    {
      id: "quiz-3",
      title: "Diagnosing Collapse From Metrics",
      question:
        "After training a contrastive model with $K$ negatives, you observe alignment error $\\|z_a - z_p\\|^2 = 0$, uniformity potential $L_{\\text{unif}} = 0$, and InfoNCE loss equal to $\\ln(K+1)$. What do these three numbers prove?",
      options: [
        "The encoder achieved the theoretical maximum mutual information possible for batch size $K$",
        "Every negative key sits directly opposite the anchor on the unit circle",
        "All representations have collapsed to a single constant vector, giving random-chance probability $1/(K+1)$ and zero separability",
        "Temperature $\\tau$ was set too small, causing numerical underflow in the softmax"
      ],
      correctIndex: 2,
      hint: "Evaluate $L_{\\text{unif}} = \\ln \\mathbb{E}[e^{-2\\|z_i - z_j\\|^2}]$ when every pair $(z_i, z_j)$ has distance `0`.",
      explanation:
        "When every input maps to the same point, all pairwise distances vanish ($L_{\\text{unif}} = \\ln 1 = 0$) and every softmax logit ties, pinning InfoNCE right at the random-guess ceiling $\\ln(K+1)$."
    },
    {
      id: "quiz-4",
      title: "Mutual Information Bound and Negative Count K",
      question:
        "Using the InfoNCE mutual-information bound $I(z_a; z_p) \\ge \\ln(K+1) - L_{\\text{InfoNCE}}$, why do practical contrastive methods like SimCLR and CLIP train with very large numbers of negatives $K$?",
      options: [
        "Because larger $K$ lifts the upper ceiling $\\ln(K+1)$, allowing InfoNCE to bound and capture far more shared information between views",
        "Because larger $K$ forces L2 normalization to map embeddings onto a 1D line instead of a hypersphere",
        "Because increasing $K$ eliminates the need for data augmentations when forming positive pairs",
        "Because larger $K$ makes temperature $\\tau$ mathematically irrelevant to the softmax weights"
      ],
      correctIndex: 0,
      hint: "Because $L_{\\text{InfoNCE}} \\ge 0$, what is the largest mutual information the bound $\\ln(K+1) - L_{\\text{InfoNCE}}$ can ever certify?",
      explanation:
        "Since $L_{\\text{InfoNCE}} \\ge 0$, the bound can never certify more than $\\ln(K+1)$ nats of mutual information (connecting back to KL divergence in [Lab M.1](#lab=bayes-decision-kl-divergence)). Larger $K$ raises that ceiling and provides harder distractors."
    },
    {
      id: "quiz-5",
      title: "Uniformity-Tolerance Tradeoff at Tiny Tau",
      question:
        "Why can setting an excessively tiny temperature $\\tau$ hurt downstream classification accuracy even when it drives the contrastive training loss very low?",
      options: [
        "It pushes positive augmented views toward opposite sides of the unit circle",
        "It forces every negative key to receive identical uniform softmax weight $1/K$",
        "It removes L2 normalization so embedding norms diverge to infinity",
        "It concentrates almost all repulsion onto the nearest neighbors, pushing apart semantically identical instances that appear as chance false negatives in the batch"
      ],
      correctIndex: 3,
      hint: "In an unlabeled mini-batch, what happens when two different photos of stop signs appear as an anchor and a batch negative?",
      explanation:
        "With unlabeled batches, nearby negatives often belong to the same semantic class (false negatives). Excessively tiny $\\tau$ places extreme repulsive gradient on those closest neighbors, fracturing semantic clusters needed by downstream linear probes."
    }
  ],

  diveDeeper: [
    {
      id: "dd-intro-1",
      slideId: "intro-1",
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
