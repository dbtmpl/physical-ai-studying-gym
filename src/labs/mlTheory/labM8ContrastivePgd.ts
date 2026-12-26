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
      title: "Learning Representations Without Labels",
      body: "Autonomous fleets record millions of unlabeled camera frames weekly, so encoders must learn without human labels. **Contrastive learning** pairs two crops or color-jitters of the same scene as a blue **anchor** $z_a$ and green **positive view** $z_p$, against $K$ unrelated orange **negative keys** $z_{n,j}$. The left unit circle anchors $z_a$ at $(1, 0)$ with a draggable $z_p$, a dashed green chord, and orange negatives sized by softmax weight. The right panel plots InfoNCE loss across **temperature** $\\tau$ beneath the dashed collapse ceiling $\\ln(K+1)$.",
      callout: "Drag the green positive handle or compare the left unit circle with the right loss curve.",
      presetPatch: { tau: 0.25, numNegatives: 8, spread: 0.55, showCollapsed: false },
      visibleLayers: ["ring"],
      canvasStage: "ring"
    },
    {
      id: "intro-2",
      kicker: "Positive Alignment",
      title: "Pulling Augmented Views Together",
      body: "Without a length cap, an encoder could cheat by blowing vector norms toward infinity. $L_2$ **normalization** ($z \\leftarrow z / \\|z\\|_2$) places every embedding on the **unit circle** $S^1$ with norm $1$. On $S^1$, the dot product equals **cosine similarity** $z_a^\\top z_p = \\cos\\theta$, depending purely on angle $\\theta$ ($+1$ aligned, $-1$ antipodal on the opposite side). Shrinking $\\theta$ drives the squared **chord distance** (alignment error) $\\|z_a - z_p\\|^2 = 2 - 2\\cos\\theta$ toward zero, building invariance to crop and lighting changes.",
      callout: "Notice how shrinking the spread angle shortens the dashed green alignment chord.",
      presetPatch: { tau: 0.25, numNegatives: 8, spread: 0.18, showCollapsed: false },
      visibleLayers: ["ring", "alignment"],
      canvasStage: "alignment"
    },
    {
      id: "intro-3",
      kicker: "Hard-Negative Contrast",
      title: "Why Softmax Weights Concentrate on Neighbors",
      body: "**InfoNCE** (Noise-Contrastive Estimation) frames representation learning as a $(K+1)$-choice quiz. Anchor $z_a$ must pick its positive $z_p$ from $K$ distractors via softmax: $p_{\\text{pos}} = \\exp(z_a^\\top z_p/\\tau) / [\\exp(z_a^\\top z_p/\\tau) + \\sum_{j=1}^K \\exp(z_a^\\top z_{n,j}/\\tau)]$, with loss $-\\ln p_{\\text{pos}}$. Nearby orange **hard negatives** (look-alike scenes) earn high similarity $s_{\\text{neg}}$ and larger softmax weights $p_j$ than faraway easy negatives. Those close look-alikes therefore draw bigger circle radii and stronger repulsive pushes.",
      callout: "Observe the varying orange node radii around the circle indicating softmax penalty weights.",
      presetPatch: { tau: 0.18, numNegatives: 12, spread: 0.45, showCollapsed: false },
      visibleLayers: ["ring", "negatives"],
      canvasStage: "negatives"
    },
    {
      id: "intro-4",
      kicker: "Temperature Sharpening",
      title: "Tuning Temperature Tau on the Loss Landscape",
      body: "**Temperature** $\\tau$ scales every cosine similarity by $1/\\tau$ before exponentiating. High $\\tau$ flattens all orange negative weights nearly equal to $1/K$ across the circle. Lowering $\\tau$ acts like a spotlight on the closest distractors, amplifying logit gaps so neighbors dominate the gradient. Whenever $s_{\\text{pos}}$ beats every $s_{\\text{neg}}$, smaller $\\tau$ pulls the orange marker steeply down the right curve. Excessively tiny $\\tau$ carries a tradeoff: it over-repels semantically similar scenes that show up as chance false negatives.",
      callout: "Follow the orange marker sliding down the temperature sweep curve as tau decreases.",
      presetPatch: { tau: 0.09, numNegatives: 10, spread: 0.30, showCollapsed: false },
      visibleLayers: ["ring", "sweep"],
      canvasStage: "sweep"
    },
    {
      id: "intro-5",
      kicker: "Uniformity vs Collapse",
      title: "Avoiding Constant-Vector Collapse",
      body: "Minimizing alignment alone triggers **dimensional collapse**: the red cluster maps every frame to $(1, 0)$. All $(K+1)$ choices then tie at probability $1/(K+1)$, hitting the dashed ceiling $\\ln(K+1)$ with zero **uniformity** (`Unif = 0`). Negative repulsion drives Gaussian **uniformity potential** $L_{\\mathrm{unif}} = \\ln \\mathbb{E}[e^{-2\\|z_i-z_j\\|^2}]$ negative and raises $I(z_a; z_p) \\ge \\ln(K+1) - L_{\\mathrm{InfoNCE}}$ (linking KL divergence in [Lab M.1](#lab=bayes-decision-kl-divergence)). Next see [Lab M.9](#lab=adversarial-geometry-fgsm-pgd-robustness) or [Lab 4.3](#lab=world-models-jepa-mpc).",
      callout: "Inspect the red collapse cluster overlay against the uniform negative distribution on the circle.",
      presetPatch: { tau: 0.22, numNegatives: 12, spread: 0.35, showCollapsed: true },
      visibleLayers: ["ring", "collapse", "sweep"],
      canvasStage: "collapse"
    }
  ],

  steps: [
    {
      id: "step-1",
      title: "Positive Pair Alignment",
      body: "Start by aligning two augmented crops of the same scene on the unit circle $S^1$. Right now the green **positive view** $z_p$ sits at a wide spread angle of `0.55 rad` from the blue **anchor** $z_a$ at $(1, 0)$, stretching the dashed green chord across the circle. Drag the green `Positive z_p` handle upward or move the Spread Angle slider below `0.20 rad` so the two views nearly overlap. Watch the `Alignment` readout and the orange dot on the right InfoNCE loss curve as the angle closes.",
      tryPrompt: "Drag Positive z_p or lower the spread angle below 0.20 rad.",
      whyExplanation:
        "Tightening the angle $\\theta$ increases the dot product $s_{\\text{pos}} = \\cos\\theta$, which shrinks the squared Euclidean chord error $\\|z_a - z_p\\|^2 = 2 - 2\\cos\\theta$ on the unit circle. A larger positive logit lifts the numerator $\\exp(s_{\\text{pos}}/\\tau)$ inside InfoNCE, producing invariance across lighting and crop augmentations.",
      takeaway:
        "Tight alignment maps augmented views of the same scene to nearly identical unit vectors.",
      presetPatch: { tau: 0.30, numNegatives: 8, spread: 0.55, showCollapsed: false },
      visibleControls: ["spread"],
      visibleLayers: ["ring", "alignment"],
      focusHandles: ["spread"],
      goal: {
        prompt: "Lower spread angle below 0.20 rad to align positive views.",
        check: (sim: LabM8Sim) => sim.spread < 0.2
      },
      microCheck: {
        question:
          "What is the primary role of positive pairs in InfoNCE contrastive learning?",
        options: [
          "To pull augmented semantic views together on the unit hypersphere",
          "To maximize gradient variance during encoder backpropagation",
          "To force every distinct object class onto a single constant point",
          "To eliminate the normalization denominator from softmax logits"
        ],
        correctIndex: 0,
        explanation:
          "Positive pairs encourage invariance across augmentations by pulling matching embeddings closer together on the hypersphere."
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
          body: "Self-supervised perception pipelines and world models such as [Lab 4.3](#lab=world-models-jepa-mpc) regularly encounter look-alike frames from distinct states. Unlike antipodal distractors on the opposite side of $S^1$, these nearby **hard negatives** sit close to $z_a$ and easily confuse encoders. Scaling every cosine logit by $1/\\tau$ turns the softmax denominator into a hardness filter. High $\\tau$ spreads gradients across all $K$ keys, whereas small $\\tau$ spotlights the closest neighbors.",
          callout: "Lower temperature tau in the next step to watch softmax weights shift onto nearby keys."
        }
      ],
      body: "Here the positive pair starts moderately aligned (`0.32 rad`), while **temperature** $\\tau$ is high at `0.45`. That large denominator dampens logit gaps, so orange negative circles look nearly equal in radius across $S^1$. Lower the Temperature Tau slider below `0.15` to sharpen the softmax weights, and adjust Negative Keys K if you want to inspect denser distractors. Compare the resizing orange dots on the left against the orange marker sliding down the right curve.",
      tryPrompt: "Adjust temperature tau below 0.15 to sharpen hard-negative contrast.",
      whyExplanation:
        "Dividing cosine similarities by a tiny $\\tau$ multiplies logit gaps by $1/\\tau$ before exponentiation, making softmax probabilities $p_j$ drop exponentially for distant vectors. Almost all repulsive gradient weight concentrates onto the closest keys near $z_a$, driving down InfoNCE whenever $s_{\\text{pos}} > s_{\\text{neg}}$ at the risk of pushing away false negatives.",
      takeaway:
        "Low temperature tau acts as an automatic hard-negative mining filter in softmax space.",
      presetPatch: { tau: 0.45, numNegatives: 10, spread: 0.32, showCollapsed: false },
      visibleControls: ["tau", "numNegatives"],
      visibleLayers: ["ring", "negatives", "sweep"],
      focusHandles: [],
      goal: {
        prompt: "Set temperature tau below 0.15 to sharpen negative weights.",
        check: (sim: LabM8Sim) => sim.tau < 0.15
      },
      microCheck: {
        question:
          "As temperature $\\tau$ decreases toward 0.05 while $s_{\\text{pos}} > s_{\\text{neg}}$, what happens to the negative softmax weights?",
        options: [
          "Every negative key receives an identical uniform weight $1/K$",
          "Distant antipodal negatives receive the largest gradient penalty",
          "Probability mass concentrates sharply onto the closest hard negatives",
          "Positive alignment distance automatically doubles on the unit circle"
        ],
        correctIndex: 2,
        explanation:
          "Small temperature amplifies logit gaps, concentrating softmax probability mass and gradient repulsion onto the closest hard negatives."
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
          body: "An encoder rewarded solely for minimizing chord distance $\\|z_a - z_p\\|^2$ discovers an effortless shortcut: map every frame to one constant point on $S^1$. That **collapsed** output achieves zero alignment error while destroying all semantic information. Because every pairwise distance vanishes, uniformity degrades to $L_{\\mathrm{unif}} = \\ln(e^0) = 0$. Contrastive repulsion breaks that shortcut by spreading embeddings evenly, supporting smoother margins in [Lab M.9](#lab=adversarial-geometry-fgsm-pgd-robustness).",
          callout: "Toggle off the collapse baseline and increase negative keys to verify uniform circle coverage."
        }
      ],
      body: "The red cluster overlay illustrates **dimensional collapse**: every representation piles onto $z_a$ at $(1, 0)$. That pins the right panel's dashed red line at the random-guess ceiling $\\ln(K+1)$, where every quiz option ties. Right now only `K = 4` negative keys are active, leaving wide empty arcs around the circle. Raise Negative Keys K to at least `12` and toggle Collapse Overlay off to inspect a densely uniform ring below the higher $\\ln(K+1)$ ceiling.",
      tryPrompt: "Set negative keys K to at least 12 and turn off the collapse overlay.",
      whyExplanation:
        "Larger $K$ adds more evenly spaced distractors around $S^1$, lifting the mutual-information bound $I(z_a; z_p) \\ge \\ln(K+1) - L_{\\mathrm{InfoNCE}}$ as the gap between the active curve and ceiling widens. Meanwhile, wide pairwise separation keeps the Gaussian uniformity potential $L_{\\mathrm{unif}}$ strongly negative instead of collapsing to $0$.",
      takeaway:
        "Contrastive learning succeeds by balancing tight positive alignment against uniform hypersphere spread.",
      presetPatch: { tau: 0.20, numNegatives: 4, spread: 0.30, showCollapsed: true },
      visibleControls: ["numNegatives", "showCollapsed"],
      visibleLayers: ["ring", "collapse", "sweep"],
      focusHandles: [],
      goal: {
        prompt: "Raise negative keys K to 12 or more and disable the collapse overlay.",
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
      title: "Negative Samples Purpose",
      question:
        "What is the primary purpose of negative samples in InfoNCE contrastive learning?",
      options: [
        "To prevent representation collapse by pushing non-matching embeddings apart",
        "To increase the learning rate during backpropagation",
        "To align all classes into a single point on the hypersphere",
        "To replace the cross-entropy loss in supervised classifiers"
      ],
      correctIndex: 0,
      hint: "Think about what happens to a constant-output encoder without negatives.",
      explanation:
        "Negative samples prevent trivial collapse by spreading unrelated embeddings uniformly around the hypersphere."
    },
    {
      id: "quiz-2",
      title: "Temperature Tau Effect",
      question:
        "How does lowering temperature $\\tau$ affect the InfoNCE loss landscape?",
      options: [
        "It flattens the softmax distribution across all samples",
        "It concentrates penalty weight on hard negative keys close to the anchor",
        "It removes the need for positive pairs",
        "It guarantees zero alignment error"
      ],
      correctIndex: 1,
      hint: "Lower temperature scales cosine logits up before the exponential.",
      explanation:
        "Low temperature scales logits up, amplifying the softmax penalty on the closest hard negative keys."
    },
    {
      id: "quiz-3",
      title: "Dimensional Collapse",
      question:
        "What happens if a contrastive encoder achieves zero alignment loss $\\|z_a - z_p\\|^2 = 0$ while uniformity degrades to $L_{\\text{unif}} = 0$?",
      options: [
        "The encoder achieves maximum mutual information across classes",
        "All negative keys sit antipodal to the anchor on the unit circle",
        "All inputs have collapsed to a single constant vector with zero separability",
        "InfoNCE loss drops strictly below zero for every batch size"
      ],
      correctIndex: 2,
      hint: "Both alignment and pairwise distance become zero when every point coincides.",
      explanation:
        "Zero alignment combined with zero uniformity means every input maps to the same point, yielding InfoNCE loss equal to $\\ln(K+1)$ and zero class separability."
    },
    {
      id: "quiz-4",
      title: "KL Divergence Link",
      question:
        "In [Lab M.1](#lab=bayes-decision-kl-divergence), how does KL divergence relate to InfoNCE?",
      options: [
        "KL divergence measures distribution separation, foundational to mutual information bounds",
        "KL divergence is only used in support vector machines",
        "KL divergence replaces gradient descent entirely",
        "They are completely unrelated mathematical concepts"
      ],
      correctIndex: 0,
      hint: "Mutual information maximization connects directly to divergence bounds.",
      explanation:
        "InfoNCE optimizes a lower bound on mutual information, which is the KL divergence between joint and product marginal distributions."
    },
    {
      id: "quiz-5",
      title: "Alignment vs. Uniformity Balance",
      question:
        "Why can setting an excessively tiny temperature $\\tau$ hurt downstream transfer even when it lowers training loss?",
      options: [
        "It forces every positive pair apart toward antipodal corners of the circle",
        "It makes the InfoNCE objective independent of the number of negatives $K$",
        "It turns cosine similarity into an unbounded unnormalized Euclidean norm",
        "It over-penalizes nearby false negatives and fractures smooth semantic clusters"
      ],
      correctIndex: 3,
      hint: "Consider what happens when semantically related instances happen to appear as batch negatives.",
      explanation:
        "When $\\tau$ is too small, InfoNCE puts nearly all gradient weight on the closest neighbors, pushing away semantically similar batch negatives and harming uniformity tolerance."
    }
  ],

  diveDeeper: [
    {
      id: "dd-1",
      title: "Alignment and Uniformity on Hyperspheres",
      category: "theory",
      markdown:
        "Contrastive learning can be decomposed into two geometric properties on the $L_2$-normalized hypersphere: alignment (mapping augmented positive pairs close together) and uniformity (distributing embeddings evenly to preserve maximal entropy and prevent dimensional collapse). Balancing both terms explains why InfoNCE transfers cleanly to linear probes without reconstruction decoders.",
      formula: "L_{\\text{align}} = \\mathbb{E}[\\|z_a - z_p\\|^2], \\quad L_{\\text{unif}} = \\ln \\mathbb{E}[e^{-2\\|z_i - z_j\\|^2}]",
      citations: ["lippe2025uvadlc"]
    },
    {
      id: "dd-2",
      title: "Mutual Information Lower Bound",
      category: "theory",
      markdown:
        "Minimizing InfoNCE over $K$ negative keys maximizes a tractable variational lower bound on the mutual information $I(z_a; z_p) \\ge \\ln(K+1) - L_{\\text{InfoNCE}}$. Increasing batch negatives $K$ tightens the bound, while temperature $\\tau$ calibrates the density ratio estimator between positive joint pairs and negative marginals.",
      formula: "I(z_a; z_p) \\ge \\ln(K + 1) - L_{\\text{InfoNCE}}",
      citations: ["lippe2025uvadlc"]
    },
    {
      id: "dd-3",
      title: "Contrastive Pre-Training and Adversarial Smoothness",
      category: "systems",
      markdown:
        "Normalized hypersphere representations trained with well-calibrated temperature $\\tau$ encourage smoother input-to-feature Lipschitz constants and larger class margins. Continue to [Lab M.9](#lab=adversarial-geometry-fgsm-pgd-robustness) to see how boundary curvature and margin geometry govern vulnerability to FGSM and PGD perturbations, or visit [Lab 4.3](#lab=world-models-jepa-mpc) for latent predictive world models.",
      formula: "\\|f(x_1) - f(x_2)\\|_2 \\le L \\|x_1 - x_2\\|_2",
      citations: ["lippe2025uvadlc"]
    }
  ]
};
