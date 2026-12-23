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
  drawPillRow,
  isHandleFocused
} from "../../components/canvasPrimitives";
import {
  computeInfoNceRing,
  computeFgsmVsPgd,
  type InfoNceResult,
  type AdversarialResult
} from "../../sim/mlTheoryPartB";

export interface LabM8Sim {
  view: "infonce" | "pgd";
  tau: number;
  numNegatives: number;
  spread: number;
  epsilon: number;
  pgdSteps: number;
  startX: number;
  startY: number;
  activeLayer: "all" | "attention" | "trajectory";
  animTime: number;
}

const DEFAULT_PARAMS: LabParams = {
  view: "infonce",
  tau: 0.2,
  numNegatives: 8,
  spread: 0.3,
  epsilon: 0.25,
  pgdSteps: 5,
  startX: 0.55,
  startY: 0.25,
  activeLayer: "all"
};

function toSimParams(params: LabParams) {
  const viewRaw = String(params.view ?? "infonce");
  const view = viewRaw === "pgd" ? "pgd" : "infonce";
  const tau = clamp(Number(params.tau ?? 0.2), 0.05, 1.5);
  const numNegatives = clamp(Math.round(Number(params.numNegatives ?? 8)), 2, 16);
  const spread = clamp(Number(params.spread ?? 0.3), 0.05, 1.0);
  const epsilon = clamp(Number(params.epsilon ?? 0.25), 0.05, 0.55);
  const pgdSteps = clamp(Math.round(Number(params.pgdSteps ?? 5)), 1, 15);
  const startX = clamp(Number(params.startX ?? 0.55), -1.1, 1.1);
  const startY = clamp(Number(params.startY ?? 0.25), -1.1, 1.1);
  const activeLayerRaw = String(params.activeLayer ?? "all");
  const activeLayer = activeLayerRaw === "attention" || activeLayerRaw === "trajectory" ? activeLayerRaw : "all";

  return { view, tau, numNegatives, spread, epsilon, pgdSteps, startX, startY, activeLayer };
}

const LabM8Inspector: React.FC<LabInspectorProps<LabM8Sim>> = ({ sim, params, setParam }) => {
  const p = toSimParams(params);

  return React.createElement(
    "div",
    { style: { display: "flex", flexDirection: "column", gap: "12px", fontSize: "12px" } },
    React.createElement(
      "div",
      { style: { padding: "10px", background: "#f8fafc", borderRadius: "8px", border: `1px solid ${PALETTE.line}` } },
      React.createElement("div", { style: { fontWeight: 600, marginBottom: "6px", color: PALETTE.ink } }, "Exploration View"),
      React.createElement(
        "div",
        { style: { display: "flex", gap: "6px" } },
        [
          { key: "infonce", label: "InfoNCE Ring" },
          { key: "pgd", label: "Adversarial PGD" }
        ].map((v) =>
          React.createElement(
            "button",
            {
              key: v.key,
              onClick: () => setParam("view", v.key),
              style: {
                padding: "6px 12px",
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
    p.view === "infonce" &&
      React.createElement(
        "div",
        { style: { padding: "10px", background: "#f8fafc", borderRadius: "8px", border: `1px solid ${PALETTE.line}`, display: "flex", flexDirection: "column", gap: "8px" } },
        React.createElement("div", { style: { fontWeight: 600, color: PALETTE.ink } }, "Contrastive Parameters"),
        React.createElement(
          "div",
          null,
          React.createElement("label", { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } }, `Temperature tau: ${p.tau.toFixed(2)}`),
          React.createElement("input", {
            type: "range",
            min: 0.05,
            max: 1.5,
            step: 0.05,
            value: p.tau,
            onChange: (e: React.ChangeEvent<HTMLInputElement>) => setParam("tau", parseFloat(e.target.value)),
            style: { width: "100%" }
          })
        ),
        React.createElement(
          "div",
          null,
          React.createElement("label", { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } }, `Negatives K: ${p.numNegatives}`),
          React.createElement("input", {
            type: "range",
            min: 2,
            max: 16,
            step: 1,
            value: p.numNegatives,
            onChange: (e: React.ChangeEvent<HTMLInputElement>) => setParam("numNegatives", parseInt(e.target.value, 10)),
            style: { width: "100%" }
          })
        ),
        React.createElement(
          "div",
          null,
          React.createElement("label", { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } }, `Spread Angle: ${p.spread.toFixed(2)} rad`),
          React.createElement("input", {
            type: "range",
            min: 0.05,
            max: 1.0,
            step: 0.02,
            value: p.spread,
            onChange: (e: React.ChangeEvent<HTMLInputElement>) => setParam("spread", parseFloat(e.target.value)),
            style: { width: "100%" }
          })
        )
      ),
    p.view === "pgd" &&
      React.createElement(
        "div",
        { style: { padding: "10px", background: "#f8fafc", borderRadius: "8px", border: `1px solid ${PALETTE.line}`, display: "flex", flexDirection: "column", gap: "8px" } },
        React.createElement("div", { style: { fontWeight: 600, color: PALETTE.ink } }, "Adversarial Robustness"),
        React.createElement(
          "div",
          null,
          React.createElement("label", { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } }, `Epsilon Budget: ${p.epsilon.toFixed(2)}`),
          React.createElement("input", {
            type: "range",
            min: 0.05,
            max: 0.55,
            step: 0.02,
            value: p.epsilon,
            onChange: (e: React.ChangeEvent<HTMLInputElement>) => setParam("epsilon", parseFloat(e.target.value)),
            style: { width: "100%" }
          })
        ),
        React.createElement(
          "div",
          null,
          React.createElement("label", { style: { color: PALETTE.sub, display: "block", marginBottom: "4px" } }, `PGD Steps: ${p.pgdSteps}`),
          React.createElement("input", {
            type: "range",
            min: 1,
            max: 15,
            step: 1,
            value: p.pgdSteps,
            onChange: (e: React.ChangeEvent<HTMLInputElement>) => setParam("pgdSteps", parseInt(e.target.value, 10)),
            style: { width: "100%" }
          })
        )
      )
  );
};

export const labM8ContrastivePgd: LabDefinition<LabM8Sim> = {
  slug: "contrastive-infonce-adversarial-pgd",
  code: "M.8",
  pillarId: "ml_theory",
  title: "Contrastive InfoNCE & Adversarial PGD",
  shortTitle: "Contrastive & PGD",
  subtitle: "Explore self-supervised InfoNCE representation rings and multi-step PGD adversarial robustness.",
  tags: ["ML Theory", "Foundational"],
  previewKind: "contrastive-pgd",
  controlsSummary: "Adjust temperature tau, positive spread angle, L-inf epsilon budgets, and PGD iteration steps.",
  landmarkPapers: ["lippe2025uvadlc"],
  defaultParams: DEFAULT_PARAMS,
  controls: [
    {
      kind: "segment",
      key: "view",
      label: "Simulation View",
      options: [
        { value: "infonce", label: "InfoNCE Ring" },
        { value: "pgd", label: "Adversarial PGD" }
      ]
    },
    {
      kind: "slider",
      key: "tau",
      label: "Temperature tau",
      min: 0.05,
      max: 1.5,
      step: 0.05,
      visibleWhen: (p) => String(p.view ?? "infonce") === "infonce"
    },
    {
      kind: "slider",
      key: "numNegatives",
      label: "Negatives K",
      min: 2,
      max: 16,
      step: 1,
      visibleWhen: (p) => String(p.view ?? "infonce") === "infonce"
    },
    {
      kind: "slider",
      key: "spread",
      label: "Spread Angle",
      min: 0.05,
      max: 1.0,
      step: 0.02,
      visibleWhen: (p) => String(p.view ?? "infonce") === "infonce"
    },
    {
      kind: "slider",
      key: "epsilon",
      label: "Epsilon Budget",
      min: 0.05,
      max: 0.55,
      step: 0.02,
      visibleWhen: (p) => String(p.view ?? "infonce") === "pgd"
    },
    {
      kind: "slider",
      key: "pgdSteps",
      label: "PGD Steps",
      min: 1,
      max: 15,
      step: 1,
      visibleWhen: (p) => String(p.view ?? "infonce") === "pgd"
    }
  ],
  presets: [
    {
      id: "preset-infonce",
      label: "InfoNCE Ring",
      description: "Standard contrastive ring with balanced temperature and positive spread.",
      params: { view: "infonce", tau: 0.2, numNegatives: 8, spread: 0.3 }
    },
    {
      id: "preset-pgd",
      label: "Adversarial PGD",
      description: "Multi-step projected gradient descent over classifier contours.",
      params: { view: "pgd", epsilon: 0.25, pgdSteps: 5 }
    },
    {
      id: "preset-infonce-sharp",
      label: "Sharp InfoNCE Tau",
      description: "Low temperature contrastive learning for sharp negative rejection.",
      params: { view: "infonce", tau: 0.1, numNegatives: 12, spread: 0.15 }
    }
  ],
  Inspector: LabM8Inspector,

  initSim: (params: LabParams): LabM8Sim => {
    const p = toSimParams(params);
    return {
      view: p.view as any,
      tau: p.tau,
      numNegatives: p.numNegatives,
      spread: p.spread,
      epsilon: p.epsilon,
      pgdSteps: p.pgdSteps,
      startX: p.startX,
      startY: p.startY,
      activeLayer: p.activeLayer as any,
      animTime: 0
    };
  },

  stepSim: (sim: LabM8Sim, dt: number, params: LabParams) => {
    const p = toSimParams(params);
    sim.view = p.view as any;
    sim.tau = p.tau;
    sim.numNegatives = p.numNegatives;
    sim.spread = p.spread;
    sim.epsilon = p.epsilon;
    sim.pgdSteps = p.pgdSteps;
    sim.activeLayer = p.activeLayer as any;
    sim.animTime += dt;
  },

  getHud: (sim: LabM8Sim, params: LabParams, stepIndex: number, time: number): HudMetric[] => {
    if (sim.view === "infonce") {
      const info = computeInfoNceRing({ tau: sim.tau, numNegatives: sim.numNegatives, spread: sim.spread });
      return [
        { label: "InfoNCE Loss", value: info.infoNceLoss.toFixed(3), tone: "blue" },
        { label: "Alignment", value: info.alignment.toFixed(3), tone: "green" },
        { label: "Uniformity", value: info.uniformity.toFixed(3), tone: "orange" },
        { label: "Tau", value: sim.tau.toFixed(2), tone: "ink" }
      ];
    } else {
      const adv = computeFgsmVsPgd({ epsilon: sim.epsilon, pgdSteps: sim.pgdSteps, startX: sim.startX, startY: sim.startY });
      return [
        { label: "Clean Loss", value: adv.cleanLoss.toFixed(3), tone: "blue" },
        { label: "FGSM Loss", value: adv.fgsmLoss.toFixed(3), tone: "orange" },
        { label: "PGD Loss", value: adv.pgdLoss.toFixed(3), tone: "red" },
        { label: "Epsilon", value: sim.epsilon.toFixed(2), tone: "ink" }
      ];
    }
  },

  getHandles: (safe: SafeRect, state: LabRenderState<LabM8Sim>): DragHandle[] => {
    const sim = state.sim;
    const panels = computeResponsiveTwoPanels(safe, true, true);
    const left = panels.left;
    if (sim.view === "infonce") {
      const cx = left.x + left.w / 2;
      const cy = left.y + left.h / 2 + 10;
      const radius = Math.min(left.w, left.h) * 0.32;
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
    } else {
      const cx = left.x + left.w / 2;
      const cy = left.y + left.h / 2 + 10;
      const scale = Math.min(left.w, left.h) * 0.32 / 1.5;
      const px = cx + sim.startX * scale;
      const py = cy - sim.startY * scale;
      return [
        {
          id: "anchor",
          x: px,
          y: py,
          radius: 10,
          label: "Clean x0"
        }
      ];
    }
  },

  onDrag: (handleId: string, ctx: PointerCtx, sim: LabM8Sim) => {
    const panels = computeResponsiveTwoPanels(ctx.safe, true, true);
    const left = panels.left;
    if (sim.view === "infonce" && handleId === "spread") {
      const cx = left.x + left.w / 2;
      const cy = left.y + left.h / 2 + 10;
      const absX = ctx.x;
      const absY = ctx.y;
      const angle = Math.atan2(absY - cy, absX - cx);
      sim.spread = clamp(angle, 0.05, 1.2);
    } else if (sim.view === "pgd" && handleId === "anchor") {
      const cx = left.x + left.w / 2;
      const cy = left.y + left.h / 2 + 10;
      const scale = Math.min(left.w, left.h) * 0.32 / 1.5;
      const newX = (ctx.x - cx) / scale;
      const newY = (cy - ctx.y) / scale;
      sim.startX = clamp(newX, -1.1, 1.1);
      sim.startY = clamp(newY, -1.1, 1.1);
    }
  },

  draw: (ctx: CanvasRenderingContext2D, safe: SafeRect, state: LabRenderState<LabM8Sim>): void => {
    const sim = state.sim;
    const width = safe.w;
    const height = safe.h;
    ctx.clearRect(safe.x, safe.y, width, height);
    const panels = computeResponsiveTwoPanels(safe, true, true);
    const leftRect = panels.left;
    const rightRect = panels.right;

    if (sim.view === "infonce") {
      const info: InfoNceResult = computeInfoNceRing({
        tau: sim.tau,
        numNegatives: sim.numNegatives,
        spread: sim.spread
      });

      // Left Panel: Unit Circle Ring
      const left = drawPanelFrame(ctx, safe.x + leftRect.x, safe.y + leftRect.y, leftRect.w, leftRect.h, "InfoNCE Hypersphere Ring", undefined, PALETTE.blue);
      const cx = left.x + left.w / 2;
      const cy = left.y + left.h / 2 + 15;
      const radius = Math.min(left.w, left.h - 30) * 0.38;

      // Draw unit circle
      ctx.beginPath();
      ctx.arc(cx, cy, radius, 0, 2 * Math.PI);
      ctx.strokeStyle = PALETTE.line;
      ctx.lineWidth = 1.5;
      ctx.stroke();

      // Anchor z_a at (1,0)
      const ax = cx + radius;
      const ay = cy;
      ctx.beginPath();
      ctx.arc(ax, ay, 6, 0, 2 * Math.PI);
      ctx.fillStyle = PALETTE.blue;
      ctx.fill();
      ctx.fillStyle = PALETTE.ink;
      ctx.font = "11px sans-serif";
      ctx.fillText("Anchor z_a", ax + 10, ay + 4);

      // Positive z_p
      const px = cx + radius * Math.cos(sim.spread);
      const py = cy + radius * Math.sin(sim.spread);
      ctx.beginPath();
      ctx.moveTo(ax, ay);
      ctx.lineTo(px, py);
      ctx.strokeStyle = PALETTE.green;
      ctx.lineWidth = 2;
      ctx.setLineDash([4, 4]);
      ctx.stroke();
      ctx.setLineDash([]);

      ctx.beginPath();
      ctx.arc(px, py, 6, 0, 2 * Math.PI);
      ctx.fillStyle = PALETTE.green;
      ctx.fill();
      ctx.fillStyle = PALETTE.ink;
      ctx.fillText("Positive z_p", px + 10, py + 4);

      // Negatives around circle
      const logits = [info.sPos / sim.tau, ...info.sNeg.map((sn: number) => sn / sim.tau)];
      const maxLogit = Math.max(...logits);
      const expLogits = logits.map((l: number) => Math.exp(l - maxLogit));
      const Z = expLogits.reduce((a: number, b: number) => a + b, 0);
      const weights = expLogits.map((e: number) => e / Z);

      for (let j = 0; j < sim.numNegatives; j++) {
        const angle = ((j + 1) * 2 * Math.PI) / sim.numNegatives + 0.5;
        const nx = cx + radius * Math.cos(angle);
        const ny = cy + radius * Math.sin(angle);
        const w = weights[j + 1] || (1 / sim.numNegatives);
        const nodeRadius = 3 + w * 12;

        ctx.beginPath();
        ctx.arc(nx, ny, nodeRadius, 0, 2 * Math.PI);
        ctx.fillStyle = PALETTE.orange;
        ctx.fill();
        ctx.strokeStyle = PALETTE.ink;
        ctx.lineWidth = 1;
        ctx.stroke();
      }
      ctx.fillStyle = PALETTE.sub;
      ctx.font = "10px sans-serif";
      ctx.fillText(`Negatives (K = ${sim.numNegatives}) sized by softmax weight`, left.x + 12, left.y + left.h - 12);

      // Right Panel: Tau Sweep & Metrics
      const right = drawPanelFrame(ctx, safe.x + rightRect.x, safe.y + rightRect.y, rightRect.w, rightRect.h, "Temperature Sweep & Quality", undefined, PALETTE.orange);
      const rx = right.x + 20;
      const ry = right.y + 40;
      const rw = right.w - 40;
      const rh = 130;

      // Axis
      ctx.strokeStyle = PALETTE.line;
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(rx, ry + rh);
      ctx.lineTo(rx + rw, ry + rh);
      ctx.moveTo(rx, ry);
      ctx.lineTo(rx, ry + rh);
      ctx.stroke();

      ctx.fillStyle = PALETTE.sub;
      ctx.font = "10px sans-serif";
      ctx.fillText("Temperature tau", rx + rw / 2 - 30, ry + rh + 24);
      ctx.fillText("Loss", rx - 28, ry + 10);

      // Plot tau sweep
      if (info.tauSweep && info.tauSweep.length > 0) {
        const maxLoss = Math.max(...info.tauSweep.map((s: { tau: number; loss: number }) => s.loss), 2.5);
        ctx.beginPath();
        info.tauSweep.forEach((pt: { tau: number; loss: number }, i: number) => {
          const xPlot = rx + ((pt.tau - 0.01) / 1.49) * rw;
          const yPlot = ry + rh - (pt.loss / maxLoss) * rh;
          if (i === 0) ctx.moveTo(xPlot, yPlot);
          else ctx.lineTo(xPlot, yPlot);
        });
        ctx.strokeStyle = PALETTE.blue;
        ctx.lineWidth = 2;
        ctx.stroke();

        // Highlight current tau
        const curX = rx + ((sim.tau - 0.01) / 1.49) * rw;
        const curY = ry + rh - (info.infoNceLoss / maxLoss) * rh;
        ctx.beginPath();
        ctx.arc(curX, curY, 6, 0, 2 * Math.PI);
        ctx.fillStyle = PALETTE.orange;
        ctx.fill();
        ctx.strokeStyle = PALETTE.ink;
        ctx.stroke();
      }

      // Readouts box below chart
      const boxY = ry + rh + 40;
      ctx.fillStyle = PALETTE.soft;
      ctx.fillRect(right.x + 15, boxY, right.w - 30, 80);
      ctx.strokeStyle = PALETTE.line;
      ctx.strokeRect(right.x + 15, boxY, right.w - 30, 80);

      ctx.fillStyle = PALETTE.ink;
      ctx.font = "bold 12px sans-serif";
      ctx.fillText("Representation Metrics", right.x + 25, boxY + 22);
      ctx.font = "11px sans-serif";
      ctx.fillText(`InfoNCE Loss: ${info.infoNceLoss.toFixed(3)}`, right.x + 25, boxY + 44);
      ctx.fillText(`Alignment (d_pos^2): ${info.alignment.toFixed(3)}`, right.x + 25, boxY + 62);
      ctx.fillText(`Uniformity: ${info.uniformity.toFixed(3)}`, right.x + 160, boxY + 44);
      ctx.fillText(`Temperature tau: ${sim.tau.toFixed(2)}`, right.x + 160, boxY + 62);

      const handles = labM8ContrastivePgd.getHandles!(safe, state);
      const isFocused = handles.some((h) => isHandleFocused(state, h.id));
      if (handles.length > 0) {
        drawDragHandle(ctx, handles[0], { hovered: isFocused });
      }
    } else {
      const adv: AdversarialResult = computeFgsmVsPgd({
        epsilon: sim.epsilon,
        pgdSteps: sim.pgdSteps,
        startX: sim.startX,
        startY: sim.startY
      });

      // Left Panel: 25x25 Classifier Probability Contour & Adversarial Paths
      const left = drawPanelFrame(ctx, safe.x + leftRect.x, safe.y + leftRect.y, leftRect.w, leftRect.h, "Adversarial Geometry: FGSM vs PGD", undefined, PALETTE.blue);
      const cx = left.x + left.w / 2;
      const cy = left.y + left.h / 2 + 15;
      const gridRadius = Math.min(left.w, left.h - 30) * 0.36;
      const cellSz = (gridRadius * 2) / 25;

      // Draw 25x25 grid
      for (let i = 0; i < 25; i++) {
        for (let j = 0; j < 25; j++) {
          const prob = adv.grid25.prob[i][j];
          const gx = cx - gridRadius + i * cellSz;
          const gy = cy + gridRadius - (j + 1) * cellSz;
          ctx.fillStyle = prob > 0.5 ? `rgba(59, 130, 246, ${0.15 + prob * 0.25})` : `rgba(239, 68, 68, ${0.15 + (1 - prob) * 0.25})`;
          ctx.fillRect(gx, gy, cellSz + 0.5, cellSz + 0.5);
        }
      }

      // Draw axes and bounding box
      ctx.strokeStyle = PALETTE.line;
      ctx.lineWidth = 1;
      ctx.strokeRect(cx - gridRadius, cy - gridRadius, gridRadius * 2, gridRadius * 2);

      const scale = gridRadius / 1.5;

      // L_inf box around clean point x0
      const x0Px = cx + sim.startX * scale;
      const y0Px = cy - sim.startY * scale;
      const epsPx = sim.epsilon * scale;

      ctx.strokeStyle = PALETTE.orange;
      ctx.lineWidth = 1.5;
      ctx.setLineDash([3, 3]);
      ctx.strokeRect(x0Px - epsPx, y0Px - epsPx, epsPx * 2, epsPx * 2);
      ctx.setLineDash([]);

      // PGD trajectory
      if (adv.pgdPath && adv.pgdPath.length > 0) {
        ctx.beginPath();
        adv.pgdPath.forEach((pt: any, idx: number) => {
          const px = cx + pt[0] * scale;
          const py = cy - pt[1] * scale;
          if (idx === 0) ctx.moveTo(px, py);
          else ctx.lineTo(px, py);
        });
        ctx.strokeStyle = "#dc2626";
        ctx.lineWidth = 2.5;
        ctx.stroke();

        // PGD final point
        const finalPt = adv.pgdPath[adv.pgdPath.length - 1];
        const fpx = cx + finalPt[0] * scale;
        const fpy = cy - finalPt[1] * scale;
        ctx.beginPath();
        ctx.arc(fpx, fpy, 5, 0, 2 * Math.PI);
        ctx.fillStyle = "#dc2626";
        ctx.fill();
        ctx.strokeStyle = PALETTE.ink;
        ctx.stroke();
      }

      // FGSM point
      const fgsmPx = cx + adv.fgsmPoint[0] * scale;
      const fgsmPy = cy - adv.fgsmPoint[1] * scale;
      ctx.beginPath();
      ctx.arc(fgsmPx, fgsmPy, 5, 0, 2 * Math.PI);
      ctx.fillStyle = PALETTE.orange;
      ctx.fill();
      ctx.strokeStyle = PALETTE.ink;
      ctx.stroke();

      // Clean point x0 marker
      ctx.beginPath();
      ctx.arc(x0Px, y0Px, 6, 0, 2 * Math.PI);
      ctx.fillStyle = PALETTE.blue;
      ctx.fill();
      ctx.strokeStyle = PALETTE.ink;
      ctx.stroke();

      ctx.fillStyle = PALETTE.ink;
      ctx.font = "10px sans-serif";
      ctx.fillText("Clean x0 (Blue)", x0Px + 10, y0Px - 4);
      ctx.fillText("FGSM (Amber)", fgsmPx + 10, fgsmPy - 4);
      ctx.fillText("PGD Trajectory (Crimson)", left.x + 12, left.y + left.h - 12);

      // Right Panel: Loss Bar Chart & Readouts
      const right = drawPanelFrame(ctx, safe.x + rightRect.x, safe.y + rightRect.y, rightRect.w, rightRect.h, "Adversarial Loss Comparison", undefined, PALETTE.orange);
      const barY = right.y + 60;
      const barH = 120;
      const barW = 45;
      const maxL = Math.max(adv.cleanLoss, adv.fgsmLoss, adv.pgdLoss, 2.0);

      const losses = [
        { label: "Clean", val: adv.cleanLoss, color: PALETTE.blue },
        { label: "FGSM", val: adv.fgsmLoss, color: PALETTE.orange },
        { label: "PGD", val: adv.pgdLoss, color: "#dc2626" }
      ];

      losses.forEach((b, idx) => {
        const bx = right.x + 35 + idx * 75;
        const bHComputed = (b.val / maxL) * barH;
        const by = barY + barH - bHComputed;

        ctx.fillStyle = b.color;
        ctx.fillRect(bx, by, barW, bHComputed);
        ctx.strokeStyle = PALETTE.ink;
        ctx.lineWidth = 1;
        ctx.strokeRect(bx, by, barW, bHComputed);

        ctx.fillStyle = PALETTE.ink;
        ctx.font = "11px sans-serif";
        ctx.fillText(b.label, bx + 6, barY + barH + 16);
        ctx.fillText(b.val.toFixed(2), bx + 6, by - 6);
      });

      // Stats box
      const statY = barY + barH + 35;
      ctx.fillStyle = PALETTE.soft;
      ctx.fillRect(right.x + 15, statY, right.w - 30, 85);
      ctx.strokeStyle = PALETTE.line;
      ctx.strokeRect(right.x + 15, statY, right.w - 30, 85);

      ctx.fillStyle = PALETTE.ink;
      ctx.font = "bold 12px sans-serif";
      ctx.fillText("Robustness Summary", right.x + 25, statY + 20);
      ctx.font = "11px sans-serif";
      ctx.fillText(`Epsilon Budget: ${sim.epsilon.toFixed(2)}`, right.x + 25, statY + 40);
      ctx.fillText(`PGD Steps: ${sim.pgdSteps}`, right.x + 25, statY + 58);
      ctx.fillText(`Max L-inf Dist: ${adv.maxLInfDist.toFixed(3)}`, right.x + 160, statY + 40);
      ctx.fillText(`PGD Loss: ${adv.pgdLoss.toFixed(3)}`, right.x + 160, statY + 58);

      const handles = labM8ContrastivePgd.getHandles!(safe, state);
      const isFocused = handles.some((h) => isHandleFocused(state, h.id));
      if (handles.length > 0) {
        drawDragHandle(ctx, handles[0], { hovered: isFocused });
      }
    }
  },

  introPages: [
    {
      id: "intro-1",
      title: "Self-Supervised Contrastive Learning",
      body: "In self-supervised representation learning, how do we train encoder networks without human labels? Contrastive learning pulls different augmented views of the same anchor sample together while pushing away random negative samples on the unit hypersphere.",
      callout: "Explore the matching camera views and self-supervised representation puzzle on screen right now.",
      presetPatch: { view: "infonce", tau: 0.2, numNegatives: 8, spread: 0.3 },
      visibleLayers: ["ring"],
      canvasStage: "infonce"
    },
    {
      id: "intro-2",
      title: "The Hypersphere Embedding Ring",
      body: "On screen right now, the unit circle displays an anchor vector in blue, a positive view at angle spread in green connected by an alignment arc, and K negative keys around the circle sized by softmax attention weight.",
      callout: "Observe how anchor and positive views are positioned on the unit circle.",
      presetPatch: { view: "infonce", tau: 0.2, numNegatives: 8, spread: 0.3 },
      visibleLayers: ["ring", "negatives"],
      canvasStage: "infonce"
    },
    {
      id: "intro-3",
      title: "InfoNCE Loss & Temperature Scaling",
      body: "The InfoNCE loss normalizes similarity scores using a temperature parameter tau. Lower temperatures sharpen the softmax distribution, heavily penalizing hard negative keys that fall too close to the anchor.",
      callout: "Notice how the temperature sweep curve highlights the loss against temperature tau.",
      presetPatch: { view: "infonce", tau: 0.15, numNegatives: 8, spread: 0.3 },
      visibleLayers: ["ring", "sweep"],
      canvasStage: "infonce"
    },
    {
      id: "intro-4",
      title: "Adversarial Robustness & Vulnerability",
      body: "While contrastive models learn powerful features, neural classifiers remain vulnerable to worst-case adversarial perturbations bounded within an L-inf ball epsilon.",
      callout: "Inspect the probability contour grid and the dashed L-inf bounding box.",
      presetPatch: { view: "pgd", epsilon: 0.25, pgdSteps: 5, startX: 0.55, startY: 0.25 },
      visibleLayers: ["grid", "box"],
      canvasStage: "pgd"
    },
    {
      id: "intro-5",
      title: "Single-Step FGSM vs Multi-Step PGD",
      body: "Single-step FGSM often overshoots the local adversarial loss landscape. Projected Gradient Descent takes multi-step gradient ascents projected back into the L-inf box, finding the true worst-case adversary.",
      callout: "Observe the crimson PGD trajectory tracing step-by-step toward the loss peak.",
      presetPatch: { view: "pgd", epsilon: 0.25, pgdSteps: 8, startX: 0.55, startY: 0.25 },
      visibleLayers: ["grid", "trajectory"],
      canvasStage: "pgd"
    }
  ],

  steps: [
    {
      id: "step-1",
      title: "InfoNCE Ring Alignment",
      body: "Let us examine how alignment between positive pairs governs representation quality on the unit circle. Adjust the spread angle below 0.2 rad to maximize positive alignment.",
      tryPrompt: "Adjust spread angle below 0.2 rad to maximize positive alignment.",
      whyExplanation: "Contrastive representation learning relies on pulling augmented views together. If positive views drift apart, downstream linear classifiers suffer from poor representation quality and low separability across semantic categories.",
      takeaway: "Smaller spread angles bring positive pairs into tight alignment on the hypersphere.",
      visibleControls: ["spread"],
      visibleLayers: ["ring"],
      focusHandles: ["spread"],
      goal: {
        prompt: "Set spread angle below 0.2 rad to maximize positive alignment.",
        check: (sim: LabM8Sim) => sim.view === "infonce" && sim.spread < 0.2
      },
      microCheck: {
        question: "What is the primary role of positive pairs in InfoNCE contrastive learning?",
        options: [
          "To pull semantic representations together on the hypersphere",
          "To maximize gradient noise during backpropagation",
          "To enforce zero variance across feature dimensions",
          "To eliminate the need for negative samples entirely"
        ],
        correctIndex: 0,
        explanation: "Positive pairs pull matching semantic views together in latent space."
      },
      formalization: {
        label: "InfoNCE Loss",
        formula: "L = -\\ln \\frac{\\exp(z_a^\\top z_p / \\tau)}{\\exp(z_a^\\top z_p / \\tau) + \\sum \\exp(z_a^\\top z_{n} / \\tau)}",
        citations: ["lippe2025uvadlc"]
      }
    },
    {
      id: "step-2",
      title: "Temperature Scaling tau",
      body: "Now let us tune temperature tau to observe how softmax entropy penalizes hard negative keys across representation spheres. Adjust temperature tau below 0.15 to sharpen negative contrast and isolate semantic boundaries.",
      tryPrompt: "Adjust temperature tau below 0.15 to sharpen negative contrast.",
      whyExplanation: "Temperature scaling acts as an inverse hardness filter. A high temperature treats all negatives equally, whereas a low temperature forces the encoder to discriminate against the most confusing negative samples.",
      takeaway: "Lower temperature tau concentrates probability mass on the hardest negative keys.",
      visibleControls: ["tau"],
      visibleLayers: ["sweep"],
      focusHandles: [],
      goal: {
        prompt: "Adjust temperature tau below 0.15 to sharpen negative contrast.",
        check: (sim: LabM8Sim) => sim.view === "infonce" && sim.tau < 0.15
      },
      formalization: {
        label: "Temperature Gradient",
        formula: "\\nabla_{z_a} L = \\frac{1}{\\tau} \\sum p_j (z_{n,j} - z_p)",
        citations: ["lippe2025uvadlc"]
      }
    },
    {
      id: "step-3",
      title: "Single-Step FGSM Perturbations",
      body: "Switching to adversarial geometry, let us examine single-step Fast Gradient Sign Method attacks. Switch to adversarial view and set epsilon budget to 0.30 to inspect immediate boundary stress under linear gradient sign approximation.",
      tryPrompt: "Switch to adversarial view and set epsilon budget to 0.30.",
      whyExplanation: "The Fast Gradient Sign Method linearizes the loss landscape around the clean input, taking a single step of size epsilon along the sign of the gradient. While fast, it often overshoots in highly curved decision boundaries.",
      takeaway: "FGSM takes a single gradient sign step toward the worst-case boundary.",
      visibleControls: ["epsilon"],
      visibleLayers: ["box"],
      focusHandles: ["anchor"],
      goal: {
        prompt: "Switch to adversarial view and set epsilon budget to 0.30.",
        check: (sim: LabM8Sim) => sim.view === "pgd" && sim.epsilon >= 0.28
      },
      microCheck: {
        question: "Why can single-step FGSM fail in highly non-linear loss landscapes?",
        options: [
          "It linearizes the loss and can overshoot optimal adversarial points",
          "It requires infinite computational memory",
          "It only works on unsupervised contrastive models",
          "It restricts perturbations to spherical L-2 balls only"
        ],
        correctIndex: 0,
        explanation: "FGSM relies on a linear approximation of the local loss surface."
      },
      formalization: {
        label: "FGSM Attack",
        formula: "x_{\\text{FGSM}} = x_0 + \\epsilon \\operatorname{sign}(\\nabla_{x_0} L)",
        citations: ["lippe2025uvadlc"]
      }
    },
    {
      id: "step-4",
      title: "Multi-Step PGD Trajectory",
      body: "Finally, let us increase PGD steps to trace the complete iterative ascent trajectory across non-linear decision boundaries. Set PGD steps to at least 8 to trace the complete iterative worst-case adversary trajectory.",
      tryPrompt: "Set PGD steps to at least 8 to trace the complete iterative trajectory.",
      whyExplanation: "Projected Gradient Descent performs iterative gradient ascent with clipping projections onto the L-inf ball. It serves as the universal first-order adversary for evaluating robust neural network training.",
      takeaway: "Multi-step PGD reliably finds the worst-case adversary within the L-inf constraint set.",
      visibleControls: ["pgdSteps"],
      visibleLayers: ["trajectory"],
      focusHandles: ["anchor"],
      goal: {
        prompt: "Set PGD steps to at least 8 to trace the complete iterative trajectory.",
        check: (sim: LabM8Sim) => sim.view === "pgd" && sim.pgdSteps >= 8
      },
      formalization: {
        label: "Projected Gradient Descent",
        formula: "x^{t+1} = \\Pi_{x_0 + \\mathcal{S}}(x^t + \\alpha \\operatorname{sign}(\\nabla_{x^t} L))",
        citations: ["lippe2025uvadlc"]
      }
    }
  ],

  masteryQuiz: [
    {
      id: "quiz-1",
      title: "Negative Samples Purpose",
      question: "What is the primary purpose of negative samples in InfoNCE contrastive learning?",
      options: [
        "To prevent representation collapse by pushing non-matching embeddings apart",
        "To increase the learning rate during backpropagation",
        "To align all classes into a single point on the hypersphere",
        "To replace the cross-entropy loss in supervised classifiers"
      ],
      correctIndex: 3,
      hint: "Think about representation collapse.",
      explanation: "Negative samples ensure embeddings are uniformly spread out rather than collapsing to a constant vector."
    },
    {
      id: "quiz-2",
      title: "Temperature tau Effect",
      question: "How does lowering temperature tau affect the InfoNCE loss landscape?",
      options: [
        "It flattens the softmax distribution across all samples",
        "It concentrates penalty weight on hard negative keys close to the anchor",
        "It removes the need for positive pairs",
        "It guarantees zero alignment error"
      ],
      correctIndex: 1,
      hint: "Lower tau sharpens softmax logits.",
      explanation: "Low temperature scales logits up, amplifying the penalty on the closest negative keys."
    },
    {
      id: "quiz-3",
      title: "PGD vs FGSM",
      question: "What distinguishes multi-step PGD from single-step FGSM?",
      options: [
        "PGD performs iterative gradient steps with projection back into the L-inf ball",
        "PGD only operates on linear regression models",
        "FGSM uses second-order Hessian matrices while PGD uses random walk",
        "PGD requires human supervision labels for every iteration"
      ],
      correctIndex: 0,
      hint: "Think about iterations and projection.",
      explanation: "PGD iterates gradient updates and projects back into the perturbation ball at each step."
    },
    {
      id: "quiz-4",
      title: "KL Divergence Link",
      question: "In [Lab M.1](#lab=bayes-decision-kl-divergence), how does KL divergence relate to InfoNCE?",
      options: [
        "KL divergence measures distribution separation, foundational to mutual information bounds",
        "KL divergence is only used in support vector machines",
        "KL divergence replaces gradient descent entirely",
        "They are completely unrelated mathematical concepts"
      ],
      correctIndex: 2,
      hint: "Mutual information maximization connects directly to divergence bounds.",
      explanation: "InfoNCE optimizes a lower bound on mutual information, closely tied to KL divergence."
    },
    {
      id: "quiz-5",
      title: "JEPA World Models",
      question: "How do joint representations in [Lab 4.3](#lab=world-models-jepa-mpc) utilize contrastive objectives?",
      options: [
        "JEPA architectures leverage predictive latent embeddings trained via self-supervised alignment",
        "World models rely exclusively on raw pixel reconstruction without latent spaces",
        "Contrastive losses are forbidden in model predictive control",
        "JEPA requires 100% human annotation for latent transitions"
      ],
      correctIndex: 0,
      hint: "JEPA predicts in latent space.",
      explanation: "JEPA trains joint embedding predictive architectures using self-supervised alignment."
    }
  ],

  diveDeeper: [
    {
      id: "dd-1",
      title: "Alignment and Uniformity on Hyperspheres",
      category: "theory",
      markdown: "As demonstrated by Wang & Isola (2020), contrastive learning can be rigorously understood through two key properties: alignment (positive pairs mapped close together) and uniformity (features uniformly distributed on the unit hypersphere to preserve maximal information capacity). This dual perspective explains why InfoNCE outperforms traditional reconstruction losses.",
      formula: "L_{\\text{align}} = \\mathbb{E}[||z_a - z_p||^2]",
      citations: ["lippe2025uvadlc"]
    },
    {
      id: "dd-2",
      title: "Adversarial Robustness via Min-Max Optimization",
      category: "theory",
      markdown: "Madry et al. (2018) framed adversarial robustness as a saddle-point problem: minimizing empirical risk where the inner maximization finds the worst-case perturbation within an L-inf ball. Projected Gradient Descent (PGD) emerges as the canonical first-order solver for this inner maximization problem.",
      formula: "\\min_\\theta \\mathbb{E}_{(x,y)} [ \\max_{\\delta \\in \\mathcal{S}} L(f_\\theta(x+\\delta), y) ]",
      citations: ["lippe2025uvadlc"]
    },
    {
      id: "dd-3",
      title: "Connecting Contrastive Representation and Robustness",
      category: "systems",
      markdown: "Recent theoretical and empirical studies (e.g., Lippe et al., 2025) reveal that self-supervised contrastive pre-training shapes smoother Lipschitz-bounded feature spaces, naturally mitigating gradient explosion and improving resistance against PGD adversarial attacks compared to random initialization.",
      formula: "||f(x_1) - f(x_2)|| \\le L ||x_1 - x_2||",
      citations: ["lippe2025uvadlc"]
    }
  ]
};
