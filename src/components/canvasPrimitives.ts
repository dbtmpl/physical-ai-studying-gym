import type { DragHandle, HudMetric, SafeRect, WorkspaceMode } from "../types/lab";

export const PALETTE = {
  ink: "#0f172a",
  sub: "#475569",
  mute: "#94a3b8",
  line: "#e2e8f0",
  soft: "#f1f5f9",
  blue: "#2a78d6",
  orange: "#eb6834",
  green: "#1baf7a",
  purple: "#6250d6",
  red: "#e34948",
  amber: "#eda100",
  slate: "#334155",
  white: "#ffffff"
} as const;

export function toneColor(tone?: HudMetric["tone"]): string {
  switch (tone) {
    case "blue":
      return PALETTE.blue;
    case "orange":
      return PALETTE.orange;
    case "green":
      return PALETTE.green;
    case "purple":
      return PALETTE.purple;
    case "red":
      return PALETTE.red;
    case "amber":
      return PALETTE.amber;
    case "ink":
    default:
      return PALETTE.ink;
  }
}

export function hudTextToneColor(tone?: HudMetric["tone"]): string {
  switch (tone) {
    case "blue":
      return "#1c5cab";
    case "orange":
      return "#b84a1c";
    case "green":
      return "#0e704c";
    case "purple":
      return "#5240c4";
    case "red":
      return "#b91c1c";
    case "amber":
      return "#9a6700";
    case "ink":
    default:
      return PALETTE.ink;
  }
}

let activeIsTouchModality = false;
let activeCameraScale = 1;

export function setCanvasPointerModality(
  isTouch: boolean,
  cameraScale = 1
): void {
  activeIsTouchModality = isTouch;
  activeCameraScale = Math.max(0.25, cameraScale);
}

export interface PanelBox {
  x: number;
  y: number;
  w: number;
  h: number;
}

export interface ResponsiveTwoPanels {
  left: PanelBox;
  right: PanelBox;
  stacked: boolean;
}

export function computeResponsiveTwoPanels(
  safe: SafeRect,
  showLeft: boolean,
  showRight: boolean,
  opts: {
    pad?: number;
    gap?: number;
    leftFrac?: number;
    topFrac?: number;
    minSideBySideW?: number;
  } = {}
): ResponsiveTwoPanels {
  const pad = opts.pad ?? 16;
  const gap = opts.gap ?? 12;
  const leftFrac = opts.leftFrac ?? 0.52;
  const topFrac = opts.topFrac ?? 0.52;
  const minSideBySideW = opts.minSideBySideW ?? 580;

  const x = safe.x + pad;
  const y = safe.y + pad;
  const w = Math.max(120, safe.w - pad * 2);
  const h = Math.max(120, safe.h - pad * 2);

  if (showLeft && !showRight) {
    return {
      left: { x, y, w, h },
      right: { x, y, w: 0, h: 0 },
      stacked: false
    };
  }
  if (!showLeft && showRight) {
    return {
      left: { x, y, w: 0, h: 0 },
      right: { x, y, w, h },
      stacked: false
    };
  }

  const stacked = safe.w < minSideBySideW || safe.w < safe.h * 0.95;
  if (stacked) {
    const topH = Math.max(110, Math.floor((h - gap) * topFrac));
    const botH = Math.max(110, h - gap - topH);
    return {
      left: { x, y, w, h: topH },
      right: { x, y: y + topH + gap, w, h: botH },
      stacked: true
    };
  }

  const leftW = Math.floor((w - gap) * leftFrac);
  const rightW = w - gap - leftW;
  return {
    left: { x, y, w: leftW, h },
    right: { x: x + leftW + gap, y, w: rightW, h },
    stacked: false
  };
}

function ellipsizeText(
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

export function clamp(v: number, lo: number, hi: number): number {
  return Math.max(lo, Math.min(hi, v));
}

export function lerp(a: number, b: number, t: number): number {
  return a + (b - a) * t;
}

export function drawPaperGrid(
  ctx: CanvasRenderingContext2D,
  w: number,
  h: number,
  step = 32,
  originX = 0,
  originY = 0
): void {
  const x0 = originX;
  const y0 = originY;
  const x1 = originX + w;
  const y1 = originY + h;

  ctx.save();
  ctx.fillStyle = PALETTE.white;
  ctx.fillRect(x0, y0, w, h);

  ctx.lineWidth = 1;

  // Minor grid lines
  const startX = Math.floor(x0 / step) * step;
  const startY = Math.floor(y0 / step) * step;
  ctx.strokeStyle = "rgba(15, 23, 42, 0.032)";
  ctx.beginPath();
  for (let x = startX; x <= x1; x += step) {
    const px = Math.floor(x) + 0.5;
    ctx.moveTo(px, y0);
    ctx.lineTo(px, y1);
  }
  for (let y = startY; y <= y1; y += step) {
    const py = Math.floor(y) + 0.5;
    ctx.moveTo(x0, py);
    ctx.lineTo(x1, py);
  }
  ctx.stroke();

  // Major grid lines every 4 steps
  const major = step * 4;
  const mStartX = Math.floor(x0 / major) * major;
  const mStartY = Math.floor(y0 / major) * major;
  ctx.strokeStyle = "rgba(15, 23, 42, 0.065)";
  ctx.beginPath();
  for (let x = mStartX; x <= x1; x += major) {
    const px = Math.floor(x) + 0.5;
    ctx.moveTo(px, y0);
    ctx.lineTo(px, y1);
  }
  for (let y = mStartY; y <= y1; y += major) {
    const py = Math.floor(y) + 0.5;
    ctx.moveTo(x0, py);
    ctx.lineTo(x1, py);
  }
  ctx.stroke();
  ctx.restore();
}

export interface RoundedBoxOpts {
  fill?: string;
  stroke?: string;
  lineWidth?: number;
  dash?: number[];
  shadow?: boolean;
}

export function roundedRectPath(
  ctx: CanvasRenderingContext2D,
  x: number,
  y: number,
  w: number,
  h: number,
  r = 10
): void {
  const rad = Math.min(r, Math.abs(w) * 0.5, Math.abs(h) * 0.5);
  ctx.beginPath();
  ctx.moveTo(x + rad, y);
  ctx.arcTo(x + w, y, x + w, y + h, rad);
  ctx.arcTo(x + w, y + h, x, y + h, rad);
  ctx.arcTo(x, y + h, x, y, rad);
  ctx.arcTo(x, y, x + w, y, rad);
  ctx.closePath();
}

export function drawRoundedBox(
  ctx: CanvasRenderingContext2D,
  x: number,
  y: number,
  w: number,
  h: number,
  r = 12,
  opts: RoundedBoxOpts = {}
): void {
  ctx.save();
  if (opts.shadow) {
    ctx.shadowColor = "rgba(15, 23, 42, 0.06)";
    ctx.shadowBlur = 16;
    ctx.shadowOffsetY = 4;
  }
  roundedRectPath(ctx, x, y, w, h, r);
  if (opts.fill) {
    ctx.fillStyle = opts.fill;
    ctx.fill();
  }
  ctx.shadowColor = "transparent";
  ctx.shadowBlur = 0;
  ctx.shadowOffsetY = 0;
  if (opts.stroke) {
    ctx.strokeStyle = opts.stroke;
    ctx.lineWidth = opts.lineWidth ?? 1.25;
    if (opts.dash) ctx.setLineDash(opts.dash);
    ctx.stroke();
  }
  ctx.restore();
}

export function drawPanelFrame(
  ctx: CanvasRenderingContext2D,
  x: number,
  y: number,
  w: number,
  h: number,
  title: string,
  subtitle?: string,
  accent: string = PALETTE.blue
): SafeRect {
  const dpr = typeof window !== "undefined" ? window.devicePixelRatio || 1 : 1;
  const logicalCanvasW = ctx.canvas?.width ? ctx.canvas.width / Math.max(1, dpr) : 1440;
  const logicalCanvasH = ctx.canvas?.height ? ctx.canvas.height / Math.max(1, dpr) : 900;
  const isPrimaryStage =
    (w >= logicalCanvasW * 0.62 && h >= logicalCanvasH * 0.48) ||
    (w >= 760 && h >= 380);

  if (title.trim().length > 0 && !isPrimaryStage) {
    ctx.save();
    // Multi-subplot comparison view: clean floating header + subtle dashed baseline directly over paper grid
    ctx.beginPath();
    ctx.setLineDash([3, 3]);
    ctx.moveTo(x + 12, y + 28);
    ctx.lineTo(x + w - 12, y + 28);
    ctx.strokeStyle = "rgba(15, 23, 42, 0.08)";
    ctx.lineWidth = 1;
    ctx.stroke();
    ctx.setLineDash([]);

    ctx.fillStyle = accent;
    ctx.beginPath();
    ctx.arc(x + 14, y + 16, 3.5, 0, Math.PI * 2);
    ctx.fill();

    ctx.font = '600 11.5px Inter, ui-sans-serif, system-ui, -apple-system, sans-serif';
    ctx.fillStyle = PALETTE.ink;
    ctx.textAlign = "left";
    ctx.textBaseline = "middle";
    const maxTitleW = Math.max(40, w - 34);
    const drawnTitle = ellipsizeText(ctx, title, maxTitleW);
    const titleWidth = ctx.measureText(drawnTitle).width;
    ctx.fillText(drawnTitle, x + 23, y + 16);

    if (subtitle) {
      ctx.font = '500 10.5px ui-monospace, SFMono-Regular, Menlo, monospace';
      const maxSubWidth = w - 35 - titleWidth - 14;
      if (maxSubWidth >= 45) {
        const sub = ellipsizeText(ctx, subtitle, maxSubWidth);
        if (sub && ctx.measureText(sub).width <= maxSubWidth) {
          ctx.fillStyle = PALETTE.mute;
          ctx.textAlign = "right";
          ctx.fillText(sub, x + w - 12, y + 16);
        }
      }
    }
    ctx.restore();
  }

  const pad = 12;
  const innerX = x + pad;
  const innerY = y + 36;
  const innerW = Math.max(20, w - pad * 2);
  const innerH = Math.max(20, h - 36 - pad);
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

export function drawPillLabel(
  ctx: CanvasRenderingContext2D,
  text: string,
  x: number,
  y: number,
  opts: {
    color?: string;
    bg?: string;
    border?: string;
    align?: CanvasTextAlign;
    font?: string;
    padX?: number;
    padY?: number;
    maxWidth?: number;
    bounds?: { x: number; w: number };
  } = {}
): void {
  ctx.save();
  ctx.font =
    opts.font ??
    '600 10.5px ui-monospace, SFMono-Regular, Menlo, monospace';
  const padX = opts.padX ?? 7;
  const padY = opts.padY ?? 3;
  const effectiveMaxW =
    opts.maxWidth ?? (opts.bounds ? Math.max(40, opts.bounds.w - 4) : undefined);
  const labelText =
    effectiveMaxW !== undefined
      ? ellipsizeText(ctx, text, Math.max(20, effectiveMaxW - padX * 2))
      : text;
  const metrics = ctx.measureText(labelText);
  const bw = metrics.width + padX * 2;
  const bh = 18 + (padY - 3) * 2;

  let bx = x - bw * 0.5;
  if (opts.align === "left") bx = x;
  else if (opts.align === "right") bx = x - bw;

  if (opts.bounds) {
    const lo = opts.bounds.x + 2;
    const hi = opts.bounds.x + opts.bounds.w - bw - 2;
    bx = lo <= hi ? clamp(bx, lo, hi) : opts.bounds.x + (opts.bounds.w - bw) * 0.5;
  }

  const by = y - bh * 0.5;

  roundedRectPath(ctx, bx, by, bw, bh, bh * 0.5);
  ctx.fillStyle = opts.bg ?? "rgba(255, 255, 255, 0.94)";
  ctx.fill();
  if (opts.border ?? PALETTE.line) {
    ctx.strokeStyle = opts.border ?? PALETTE.line;
    ctx.lineWidth = 1;
    ctx.stroke();
  }

  ctx.fillStyle = opts.color ?? PALETTE.ink;
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.fillText(labelText, bx + bw * 0.5, y + 0.5);
  ctx.restore();
}

export function drawBadge(
  ctx: CanvasRenderingContext2D,
  text: string,
  x: number,
  y: number,
  toneColorHex: string = PALETTE.blue,
  opts: { maxWidth?: number; bounds?: { x: number; w: number } } = {}
): void {
  drawPillLabel(ctx, text, x, y, {
    color: toneColorHex,
    bg: "#ffffff",
    border: toneColorHex + "55",
    font: '600 10px ui-monospace, SFMono-Regular, Menlo, monospace',
    padX: 7,
    padY: 3,
    maxWidth: opts.maxWidth,
    bounds: opts.bounds
  });
}

export function drawArrow(
  ctx: CanvasRenderingContext2D,
  x1: number,
  y1: number,
  x2: number,
  y2: number,
  opts: {
    color?: string;
    lineWidth?: number;
    headLen?: number;
    dash?: number[];
    alpha?: number;
  } = {}
): void {
  const dx = x2 - x1;
  const dy = y2 - y1;
  const len = Math.hypot(dx, dy);
  if (len < 1e-3) return;

  const color = opts.color ?? PALETTE.ink;
  const lw = opts.lineWidth ?? 1.75;
  const head = Math.min(opts.headLen ?? 8, len * 0.45);
  const ang = Math.atan2(dy, dx);

  ctx.save();
  if (opts.alpha !== undefined) ctx.globalAlpha = opts.alpha;
  ctx.strokeStyle = color;
  ctx.fillStyle = color;
  ctx.lineWidth = lw;
  ctx.lineCap = "round";
  ctx.lineJoin = "round";
  if (opts.dash) ctx.setLineDash(opts.dash);

  ctx.beginPath();
  ctx.moveTo(x1, y1);
  ctx.lineTo(x2 - Math.cos(ang) * head * 0.65, y2 - Math.sin(ang) * head * 0.65);
  ctx.stroke();

  ctx.setLineDash([]);
  ctx.beginPath();
  ctx.moveTo(x2, y2);
  ctx.lineTo(
    x2 - head * Math.cos(ang - Math.PI / 6),
    y2 - head * Math.sin(ang - Math.PI / 6)
  );
  ctx.lineTo(
    x2 - head * Math.cos(ang + Math.PI / 6),
    y2 - head * Math.sin(ang + Math.PI / 6)
  );
  ctx.closePath();
  ctx.fill();
  ctx.restore();
}

export function drawDashedLeader(
  ctx: CanvasRenderingContext2D,
  x1: number,
  y1: number,
  x2: number,
  y2: number,
  color: string = PALETTE.sub
): void {
  ctx.save();
  ctx.strokeStyle = color;
  ctx.lineWidth = 1.25;
  ctx.setLineDash([4, 3]);
  ctx.globalAlpha = 0.65;
  ctx.beginPath();
  ctx.moveTo(x1, y1);
  ctx.lineTo(x2, y2);
  ctx.stroke();
  ctx.restore();
}

export function drawDragHandle(
  ctx: CanvasRenderingContext2D,
  handle: DragHandle,
  opts: {
    hovered?: boolean;
    active?: boolean;
    accent?: string;
    labelOffsetY?: number;
  } = {}
): void {
  const zoomComp = clamp(1 / activeCameraScale, 0.65, 1.3);
  const coarseMul = activeIsTouchModality ? 1.2 : 1.0;
  const r = (handle.radius ?? 8) * coarseMul * zoomComp;
  const accent = opts.accent ?? PALETTE.blue;
  const active = Boolean(opts.active);
  const hovered = Boolean(opts.hovered);

  ctx.save();
  // Halo on hover/active or subtle invite pulse ring
  if (active || hovered) {
    ctx.beginPath();
    ctx.arc(handle.x, handle.y, r + (active ? 8 : 6), 0, Math.PI * 2);
    ctx.fillStyle = active ? `${accent}33` : `${accent}22`;
    ctx.fill();
    if (active && activeIsTouchModality) {
      // Extra outer ring so touch feedback peeks outside a fingertip pad
      ctx.beginPath();
      ctx.arc(handle.x, handle.y, r + 18 * zoomComp, 0, Math.PI * 2);
      ctx.strokeStyle = `${accent}99`;
      ctx.lineWidth = 1.6;
      ctx.stroke();
    }
  } else {
    ctx.beginPath();
    ctx.arc(handle.x, handle.y, r + 4, 0, Math.PI * 2);
    ctx.strokeStyle = `${accent}40`;
    ctx.lineWidth = 1.2;
    ctx.stroke();
  }

  // White body + accent border
  ctx.shadowColor = "rgba(15, 23, 42, 0.14)";
  ctx.shadowBlur = 6;
  ctx.shadowOffsetY = 2;
  ctx.beginPath();
  ctx.arc(handle.x, handle.y, active ? r + 1 : r, 0, Math.PI * 2);
  ctx.fillStyle = active ? accent : PALETTE.white;
  ctx.fill();
  ctx.shadowColor = "transparent";
  ctx.lineWidth = 2.2;
  ctx.strokeStyle = accent;
  ctx.stroke();

  // Inner pip
  ctx.beginPath();
  ctx.arc(handle.x, handle.y, Math.max(2.5, r * 0.3), 0, Math.PI * 2);
  ctx.fillStyle = active ? PALETTE.white : accent;
  ctx.fill();

  if (handle.label) {
    const defaultOffset =
      active && activeIsTouchModality ? -(r + 28 * zoomComp) : -(r + 16);
    const chosenOffset = opts.labelOffsetY ?? defaultOffset;
    const flippedOffset =
      handle.y + chosenOffset < 44 && chosenOffset < 0 ? r + 24 : chosenOffset;
    drawPillLabel(ctx, handle.label, handle.x, handle.y + flippedOffset, {
      color: active ? accent : PALETTE.ink,
      border: active || hovered ? accent : PALETTE.line,
      font: '600 10px ui-monospace, SFMono-Regular, Menlo, monospace'
    });
  }
  ctx.restore();
}

export function hitHandle(
  handles: DragHandle[],
  px: number,
  py: number,
  extraHitRadius = 8
): DragHandle | null {
  let best: DragHandle | null = null;
  let bestDist = Infinity;
  for (const h of handles) {
    const r = (h.radius ?? 8) + extraHitRadius;
    const d = Math.hypot(px - h.x, py - h.y);
    if (d <= r && d < bestDist) {
      best = h;
      bestDist = d;
    }
  }
  return best;
}

export function hitHandleForPointer(
  handles: DragHandle[],
  px: number,
  py: number,
  cameraScale: number,
  pointerType: string,
  spotlightId?: string | null
): DragHandle | null {
  const safeScale = Math.max(0.25, cameraScale);
  const minScreenRadius =
    pointerType === "touch" ? 24 : pointerType === "pen" ? 18 : 16;
  const tieSlack = 2 / safeScale;

  let best: DragHandle | null = null;
  let bestDist = Infinity;
  for (const h of handles) {
    const baseR = h.radius ?? 8;
    const hitR = Math.max(
      baseR + 8 / Math.max(0.5, cameraScale),
      minScreenRadius / safeScale
    );
    const d = Math.hypot(px - h.x, py - h.y);
    if (d > hitR) continue;
    const effectiveDist =
      spotlightId && h.id === spotlightId ? Math.max(0, d - tieSlack) : d;
    if (effectiveDist < bestDist) {
      best = h;
      bestDist = effectiveDist;
    }
  }
  return best;
}

export function hasLayer(
  state: { mode?: WorkspaceMode; visibleLayers?: string[] },
  layer: string
): boolean {
  if (state.mode === "sandbox") return true;
  if (!state.visibleLayers) return true;
  return state.visibleLayers.includes(layer);
}

export function isHandleFocused(
  state: { mode?: WorkspaceMode; focusHandles?: string[] },
  id: string
): boolean {
  if (state.mode === "sandbox") return true;
  if (!state.focusHandles) return true;
  return state.focusHandles.includes(id);
}

export function drawSpotlightRing(
  ctx: CanvasRenderingContext2D,
  x: number,
  y: number,
  time: number,
  color: string = PALETTE.blue,
  baseRadius = 8
): void {
  const pulse = 1 + 0.14 * Math.sin(time * 4);
  const zoomComp = clamp(1 / activeCameraScale, 0.65, 1.3);
  const rBase = Math.max(baseRadius, activeIsTouchModality ? 10 : 8) * zoomComp;
  const rInner = (rBase + 7) * pulse;
  const rOuter = (rBase + 13) * pulse;

  ctx.save();
  // Subtle translucent outer halo ring
  ctx.beginPath();
  ctx.arc(x, y, rOuter, 0, Math.PI * 2);
  ctx.strokeStyle = color;
  ctx.globalAlpha = 0.24;
  ctx.lineWidth = 1.25;
  ctx.stroke();

  // Crisp dashed drafting focus ring
  ctx.beginPath();
  ctx.arc(x, y, rInner, 0, Math.PI * 2);
  ctx.setLineDash([4, 3]);
  ctx.strokeStyle = color;
  ctx.globalAlpha = 0.78;
  ctx.lineWidth = 1.6;
  ctx.stroke();
  ctx.restore();
}

function rgbCss(r: number, g: number, b: number, alpha = 1): string {
  const ri = clamp(Math.round(r), 0, 255);
  const gi = clamp(Math.round(g), 0, 255);
  const bi = clamp(Math.round(b), 0, 255);
  return alpha >= 1
    ? `rgb(${ri}, ${gi}, ${bi})`
    : `rgba(${ri}, ${gi}, ${bi}, ${alpha})`;
}

// Smooth perceptual-ish Viridis ramp (5-stop piecewise linear)
const VIRIDIS_STOPS: [number, number, number][] = [
  [68, 1, 84],
  [59, 82, 139],
  [33, 145, 140],
  [94, 201, 98],
  [253, 231, 37]
];

export function viridis(tRaw: number, alpha = 1): string {
  const t = clamp(tRaw, 0, 1);
  const scaled = t * (VIRIDIS_STOPS.length - 1);
  const i = Math.min(VIRIDIS_STOPS.length - 2, Math.floor(scaled));
  const f = scaled - i;
  const a = VIRIDIS_STOPS[i];
  const b = VIRIDIS_STOPS[i + 1];
  return rgbCss(
    lerp(a[0], b[0], f),
    lerp(a[1], b[1], f),
    lerp(a[2], b[2], f),
    alpha
  );
}

// Diverging Blue -> White -> Orange-Red ramp for signed fields (vorticity, residuals, Cp)
export function divergingColor(tSigned: number, alpha = 1): string {
  const t = clamp(tSigned, -1, 1);
  if (t < 0) {
    const u = -t;
    // white (248, 250, 252) -> blue (42, 120, 214)
    return rgbCss(
      lerp(248, 42, u),
      lerp(250, 120, u),
      lerp(252, 214, u),
      alpha
    );
  }
  const u = t;
  // white (248, 250, 252) -> orange/red (235, 104, 52)
  return rgbCss(
    lerp(248, 235, u),
    lerp(250, 104, u),
    lerp(252, 52, u),
    alpha
  );
}
