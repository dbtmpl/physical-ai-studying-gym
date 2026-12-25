import type { DragHandle, HudMetric, SafeRect, WorkspaceMode } from "../types/lab";

export interface PaletteColors {
  ink: string;
  sub: string;
  mute: string;
  line: string;
  soft: string;
  blue: string;
  orange: string;
  green: string;
  purple: string;
  red: string;
  amber: string;
  slate: string;
  white: string;
}

export const LIGHT_PALETTE: Readonly<PaletteColors> = {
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
};

// Keep DARK_PALETTE hexes disjoint from light-surface hexes so dark-mode adaptation stays idempotent.
export const DARK_PALETTE: Readonly<PaletteColors> = {
  ink: "#f5f7fa",
  sub: "#c8d3e1",
  mute: "#8fa0b8",
  line: "#263042",
  soft: "#141b26",
  blue: "#60a5fa",
  orange: "#fb923c",
  green: "#34d399",
  purple: "#a78bfa",
  red: "#f87171",
  amber: "#fbbf24",
  slate: "#b8c5d6",
  white: "#000000"
};

export const PALETTE: PaletteColors = { ...LIGHT_PALETTE };

let activeCanvasTheme: "light" | "dark" = "light";

export function setCanvasTheme(theme: "light" | "dark"): void {
  activeCanvasTheme = theme;
  Object.assign(PALETTE, theme === "dark" ? DARK_PALETTE : LIGHT_PALETTE);
}

export function getCanvasTheme(): "light" | "dark" {
  return activeCanvasTheme;
}

export function isDarkCanvasTheme(): boolean {
  return activeCanvasTheme === "dark";
}

const DARK_EXACT_COLOR_MAP: Record<string, string> = {
  "#ffffff": "#0c111b",
  "#fff": "#0c111b",
  white: "#0c111b",
  "#fcfdff": "#111724",
  "#fafbfc": "#111724",
  "#f8fafc": "#121926",
  "#f1f5f9": "#161e2e",
  "#e2e8f0": "#263042",
  "#cbd5e1": "#475569",
  "#0f172a": "#f5f7fa",
  "#1e293b": "#e2e8f0",
  "#334155": "#b8c5d6",
  "#475569": "#a3b3c9",
  "#64748b": "#94a3b8",
  "#2a78d6": "#60a5fa",
  "#1d4ed8": "#60a5fa",
  "#eb6834": "#fb923c",
  "#c2410c": "#fb923c",
  "#1baf7a": "#34d399",
  "#6250d6": "#a78bfa",
  "#e34948": "#f87171",
  "#eda100": "#fbbf24",
  "#9a6700": "#fbbf24",
  "#fef2f2": "rgba(248, 113, 113, 0.14)",
  "#fee2e2": "rgba(248, 113, 113, 0.18)",
  "#fecaca": "rgba(248, 113, 113, 0.34)",
  "#fca5a5": "rgba(248, 113, 113, 0.45)",
  "#eff6ff": "rgba(96, 165, 250, 0.14)",
  "#eef2ff": "rgba(129, 140, 248, 0.15)",
  "#dbeafe": "rgba(96, 165, 250, 0.2)",
  "#bfdbfe": "rgba(96, 165, 250, 0.32)",
  "#93c5fd": "rgba(96, 165, 250, 0.45)",
  "#f0fdf4": "rgba(52, 211, 153, 0.14)",
  "#ecfdf5": "rgba(52, 211, 153, 0.14)",
  "#bbf7d0": "rgba(52, 211, 153, 0.32)",
  "#fff7ed": "rgba(251, 146, 60, 0.14)",
  "#ffedd5": "rgba(251, 146, 60, 0.2)",
  "#fed7aa": "rgba(251, 146, 60, 0.32)",
  "#fde68a": "rgba(251, 191, 36, 0.32)",
  "#f5f3ff": "rgba(167, 139, 250, 0.14)",
  "#f3e8ff": "rgba(167, 139, 250, 0.16)",
  "#ddd6fe": "rgba(167, 139, 250, 0.32)",
  "#c4b5fd": "rgba(167, 139, 250, 0.45)"
};

const darkColorCache = new Map<string, string>();
const RGBA_RE =
  /^rgba?\(\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)(?:\s*,\s*([0-9.]+))?\s*\)$/;

export function adaptSurfaceOrStrokeForDark(color: string): string {
  if (!color || typeof color !== "string") return color;
  const cached = darkColorCache.get(color);
  if (cached !== undefined) return cached;

  const key = color.trim().toLowerCase();
  let out = DARK_EXACT_COLOR_MAP[key];
  if (out === undefined) {
    const m = RGBA_RE.exec(key);
    if (m) {
      const r = Number(m[1]);
      const g = Number(m[2]);
      const b = Number(m[3]);
      const a = m[4] !== undefined ? Number(m[4]) : 1;
      if (r === 255 && g === 255 && b === 255) {
        out = a === 0 ? "rgba(0, 0, 0, 0)" : `rgba(18, 25, 38, ${a})`;
      } else if (r === 248 && g === 250 && b === 252) {
        out = `rgba(18, 25, 38, ${a})`;
      } else if (
        (r === 254 && g === 242 && b === 242) ||
        (r === 254 && g === 226 && b === 226)
      ) {
        out = `rgba(56, 20, 26, ${a})`;
      } else if (r === 226 && g === 232 && b === 240) {
        out = `rgba(38, 48, 66, ${a})`;
      } else if (r === 15 && g === 23 && b === 42) {
        out = `rgba(245, 247, 250, ${Math.min(1, Number((a * 1.35).toFixed(3)))})`;
      } else if (
        (r === 51 && g === 65 && b === 85) ||
        (r === 71 && g === 85 && b === 105)
      ) {
        out = `rgba(184, 197, 214, ${Math.min(1, Number((a * 1.25).toFixed(3)))})`;
      } else {
        out = color;
      }
    } else {
      out = color;
    }
  }

  darkColorCache.set(color, out);
  return out;
}

export function adaptTextFillForDark(rawColor: string): string {
  if (!rawColor || typeof rawColor !== "string") return rawColor;
  const key = rawColor.trim().toLowerCase();
  if (key === "#ffffff" || key === "#fff" || key === "white") {
    return "#ffffff";
  }
  return adaptSurfaceOrStrokeForDark(rawColor);
}

const themeProxyCache = new WeakMap<
  CanvasRenderingContext2D,
  CanvasRenderingContext2D
>();

export function wrapCanvasContextForTheme(
  ctx: CanvasRenderingContext2D
): CanvasRenderingContext2D {
  if (!isDarkCanvasTheme()) return ctx;
  const existing = themeProxyCache.get(ctx);
  if (existing) return existing;

  let rawFill = "";
  const rawFillStack: string[] = [];
  const methodCache = new Map<PropertyKey, unknown>();

  const proxy = new Proxy(ctx, {
    get(target, prop) {
      if (prop === "save") {
        let fn = methodCache.get(prop);
        if (!fn) {
          fn = () => {
            rawFillStack.push(rawFill);
            return target.save();
          };
          methodCache.set(prop, fn);
        }
        return fn;
      }
      if (prop === "restore") {
        let fn = methodCache.get(prop);
        if (!fn) {
          fn = () => {
            rawFill = rawFillStack.pop() ?? "";
            return target.restore();
          };
          methodCache.set(prop, fn);
        }
        return fn;
      }
      if (prop === "fillText") {
        let fn = methodCache.get(prop);
        if (!fn) {
          fn = (text: string, x: number, y: number, maxWidth?: number) => {
            if (rawFill) {
              const textColor = adaptTextFillForDark(rawFill);
              const surfaceColor = adaptSurfaceOrStrokeForDark(rawFill);
              if (textColor !== surfaceColor) {
                target.fillStyle = textColor;
                if (maxWidth !== undefined) {
                  target.fillText(text, x, y, maxWidth);
                } else {
                  target.fillText(text, x, y);
                }
                target.fillStyle = surfaceColor;
                return;
              }
            }
            if (maxWidth !== undefined) {
              target.fillText(text, x, y, maxWidth);
            } else {
              target.fillText(text, x, y);
            }
          };
          methodCache.set(prop, fn);
        }
        return fn;
      }
      if (prop === "createLinearGradient" || prop === "createRadialGradient") {
        let fn = methodCache.get(prop);
        if (!fn) {
          fn = (...args: unknown[]) => {
            const orig = target[prop] as (...a: unknown[]) => CanvasGradient;
            const grad = orig.apply(target, args);
            if (grad && typeof grad.addColorStop === "function") {
              const origAdd = grad.addColorStop.bind(grad);
              grad.addColorStop = (offset: number, color: string) =>
                origAdd(offset, adaptSurfaceOrStrokeForDark(color));
            }
            return grad;
          };
          methodCache.set(prop, fn);
        }
        return fn;
      }
      const value = Reflect.get(target, prop, target);
      if (typeof value === "function") {
        let bound = methodCache.get(prop);
        if (!bound) {
          bound = value.bind(target);
          methodCache.set(prop, bound);
        }
        return bound;
      }
      return value;
    },
    set(target, prop, value) {
      if (prop === "fillStyle") {
        if (typeof value === "string") {
          rawFill = value;
          target.fillStyle = adaptSurfaceOrStrokeForDark(value);
        } else {
          rawFill = "";
          target.fillStyle = value;
        }
        return true;
      }
      if (prop === "strokeStyle") {
        target.strokeStyle =
          typeof value === "string"
            ? adaptSurfaceOrStrokeForDark(value)
            : value;
        return true;
      }
      return Reflect.set(target, prop, value, target);
    }
  });

  themeProxyCache.set(ctx, proxy);
  return proxy;
}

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
  if (isDarkCanvasTheme()) {
    switch (tone) {
      case "blue":
        return "#60a5fa";
      case "orange":
        return "#fb923c";
      case "green":
        return "#34d399";
      case "purple":
        return "#a78bfa";
      case "red":
        return "#f87171";
      case "amber":
        return "#fbbf24";
      case "ink":
      default:
        return PALETTE.ink;
    }
  }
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

const CANVAS_ENUM_LABELS: Record<string, string> = {
  teacher_forced: "Teacher-Forced (M=1)",
  unrolled_ut: "Unrolled (ut)",
  training_noise: "Training Noise",
  koopman_rom: "Koopman ROM",
  acdm_diffusion: "ACDM Diffusion",
  vanilla_mse_gnn: "MSE GNN",
  node_indep_gmm: "Indep. GMM",
  vgae_latent: "VGAE Latent",
  ddpm_dgn: "DDPM DGN",
  flow_ldgn: "Flow LDGN",
  fvm_fdm: "FVM vs. FDM",
  vram_trap: "3D VRAM Wall",
  muscl_tvd: "MUSCL-TVD",
  nut_sgd: "SA Eddy Viscosity",
  erwin_abupt: "Erwin & AB-UPT",
  cad_jitter: "CAD Jitter",
  tie_break: "Equidistant Ties",
  fm_raw: "Flow Matching",
  hig_clamp: "HIG Clamp",
  hig_trunc: "HIG Truncate",
  sip_bayes: "Bayes SIP",
  naive_inv: "Naive Inverse",
  open_loop_replay: "Open-Loop Replay",
  narrow_dr: "Narrow DR",
  wide_dr: "Wide DR",
  rls_sysid: "RLS Online SysID",
  stopgrad_ema: "Stop-Grad + EMA",
  naive_mse: "Naive MSE",
  async_vla: "AsyncVLA",
  euclidean_knn: "Euclidean k-NN",
  elem_plus_tangent: "Mesh-Adjacency BFS",
  FixedMesh_POD: "Fixed-Mesh POD",
  spatial_gan: "Spatial GAN",
  tempo_gan: "tempoGAN",
  bl_grid: "Boundary-Layer Grid",
  nut_hist: "νₜ Histogram",
  eth_is: "η_is",
  ekf_state_covariance: "EKF Covariance",
  vio_drift_ekf: "VIO Drift EKF"
};

export function humanizeCanvasLabel(raw: string): string {
  if (!raw) return raw;
  const trimmed = raw.trim();
  if (trimmed in CANVAS_ENUM_LABELS) return CANVAS_ENUM_LABELS[trimmed];
  if (/^[a-z0-9]+(?:_[a-z0-9]+)+$/.test(trimmed)) {
    return trimmed
      .split("_")
      .map((part) => {
        if (/^(fdm|fvm|lbm|cfd|cad|gan|gnn|dgn|ldgn|vgae|gmm|ddpm|acdm|ppo|mpc|mppi|lqr|pid|ekf|slam|vio|nerf|tsdf|sdf|simp|smdp|pinn|sol|hig|sip|rom|sde|ode|mse|mae|rmse|psd|lsim|rff|fft|dst|cfl|tvd|muscl|bgk|dns|les|rans|sgs|vram|oom|gpu|sram|hbm|aoti|vla|vlm|wam|rtc|act|dit|jepa|ema|ssl|knn|bfs|pbd|xpbd|ipc|kkt|dls|ik|svd|pod|dr|rls|int8|fp16|fp4|kv|kl|ot|bc|rl|bptt|sbptt|dp|op|cfe|sg|ut|tn|nn|nfe)$/i.test(part)) {
          return part.toUpperCase();
        }
        return part.charAt(0).toUpperCase() + part.slice(1);
      })
      .join(" ");
  }
  return raw.replace(/\b([a-z0-9]+(?:_[a-z0-9]+)+)\b/g, (tok) =>
    tok in CANVAS_ENUM_LABELS ? CANVAS_ENUM_LABELS[tok] : tok
  );
}

export interface ResponsiveThreePanels {
  a: PanelBox;
  b: PanelBox;
  c: PanelBox;
  layout: "single" | "two-col" | "two-row" | "three-col" | "two-top-one-bot" | "three-row";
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
  const pad =
    safe.w < 460
      ? Math.min(opts.pad ?? 14, 6)
      : safe.h < 340
      ? Math.min(opts.pad ?? 14, 8)
      : opts.pad ?? 16;
  const gap =
    safe.w < 460 || safe.h < 340
      ? Math.min(opts.gap ?? 10, 8)
      : opts.gap ?? 12;
  const leftFrac = opts.leftFrac ?? 0.52;
  const topFrac = opts.topFrac ?? 0.52;
  const minSideBySideW = opts.minSideBySideW ?? 580;

  const x = safe.x + pad;
  const y = safe.y + pad;
  const w = Math.max(80, safe.w - pad * 2);
  const h = Math.max(80, safe.h - pad * 2);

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
    const availH = Math.max(40, h - gap);
    const topH = Math.floor(availH * topFrac);
    const botH = Math.max(20, availH - topH);
    return {
      left: { x, y, w, h: topH },
      right: { x, y: y + topH + gap, w, h: botH },
      stacked: true
    };
  }

  const availW = Math.max(40, w - gap);
  const leftW = Math.floor(availW * leftFrac);
  const rightW = Math.max(20, availW - leftW);
  return {
    left: { x, y, w: leftW, h },
    right: { x: x + leftW + gap, y, w: rightW, h },
    stacked: false
  };
}

export function computeResponsiveThreePanels(
  safe: SafeRect,
  showA: boolean,
  showB: boolean,
  showC: boolean,
  opts: { pad?: number; gap?: number; topFrac?: number } = {}
): ResponsiveThreePanels {
  const pad =
    safe.w < 460
      ? Math.min(opts.pad ?? 14, 6)
      : safe.h < 340
      ? Math.min(opts.pad ?? 14, 8)
      : opts.pad ?? 16;
  const gap =
    safe.w < 460 || safe.h < 340
      ? Math.min(opts.gap ?? 10, 8)
      : opts.gap ?? 10;
  const topFrac = opts.topFrac ?? 0.5;
  const x = safe.x + pad;
  const y = safe.y + pad;
  const w = Math.max(80, safe.w - pad * 2);
  const h = Math.max(80, safe.h - pad * 2);
  const full: PanelBox = { x, y, w, h };
  const empty: PanelBox = { x, y, w: 0, h: 0 };

  const count = (showA ? 1 : 0) + (showB ? 1 : 0) + (showC ? 1 : 0);
  if (count <= 1) {
    return {
      a: showA ? full : empty,
      b: showB ? full : empty,
      c: showC ? full : empty,
      layout: "single"
    };
  }

  if (count === 2) {
    const two = computeResponsiveTwoPanels(safe, true, true, {
      pad,
      gap,
      leftFrac: 0.5,
      topFrac
    });
    const first = two.left;
    const second = two.right;
    return {
      a: showA ? first : empty,
      b: showB ? (showA ? second : first) : empty,
      c: showC ? second : empty,
      layout: two.stacked ? "two-row" : "two-col"
    };
  }

  // On compact viewports (tablet portrait OR short mobile view like quiz open), use 2-top + 1-bottom so no panel crushes below readability
  if (safe.w < 780 && (safe.w >= 520 || safe.h < 380)) {
    const availH = Math.max(40, h - gap);
    const topH = Math.floor(availH * topFrac);
    const botH = Math.max(20, availH - topH);
    const availW = Math.max(40, w - gap);
    const colW = Math.floor(availW * 0.5);
    return {
      a: { x, y, w: colW, h: topH },
      b: { x: x + colW + gap, y, w: availW - colW, h: topH },
      c: { x, y: y + topH + gap, w, h: botH },
      layout: "two-top-one-bot"
    };
  }

  if (safe.w < 520) {
    const availH = Math.max(60, h - gap * 2);
    const rowH = Math.floor(availH / 3);
    const lastH = Math.max(20, availH - rowH * 2);
    return {
      a: { x, y, w, h: rowH },
      b: { x, y: y + rowH + gap, w, h: rowH },
      c: { x, y: y + rowH * 2 + gap * 2, w, h: lastH },
      layout: "three-row"
    };
  }

  const availW = Math.max(60, w - gap * 2);
  const colW = Math.floor(availW / 3);
  const lastW = Math.max(20, availW - colW * 2);
  return {
    a: { x, y, w: colW, h },
    b: { x: x + colW + gap, y, w: colW, h },
    c: { x: x + colW * 2 + gap * 2, y, w: lastW, h },
    layout: "three-col"
  };
}

function wrapTextTwoLines(
  ctx: CanvasRenderingContext2D,
  text: string,
  maxWidth: number
): string[] {
  if (ctx.measureText(text).width <= maxWidth) return [text];
  const words = text.split(/\s+/).filter(Boolean);
  if (words.length <= 1) return [ellipsizeText(ctx, text, maxWidth)];
  let line1 = "";
  let idx = 0;
  while (idx < words.length) {
    const cand = line1 ? `${line1} ${words[idx]}` : words[idx];
    if (line1 && ctx.measureText(cand).width > maxWidth) break;
    line1 = cand;
    idx += 1;
  }
  const rest = words.slice(idx).join(" ");
  if (!rest) return [ellipsizeText(ctx, line1, maxWidth)];
  return [
    ellipsizeText(ctx, line1, maxWidth),
    ellipsizeText(ctx, rest, maxWidth)
  ];
}

function ellipsizeText(
  ctx: CanvasRenderingContext2D,
  text: string,
  maxWidth: number
): string {
  if (maxWidth <= 8) return "";
  if (ctx.measureText(text).width <= maxWidth + 0.75) return text;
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
  const isDark = isDarkCanvasTheme();
  const startX = Math.floor(x0 / step) * step;
  const startY = Math.floor(y0 / step) * step;
  ctx.strokeStyle = isDark
    ? "rgba(255, 255, 255, 0.045)"
    : "rgba(15, 23, 42, 0.032)";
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
  ctx.strokeStyle = isDark
    ? "rgba(255, 255, 255, 0.09)"
    : "rgba(15, 23, 42, 0.065)";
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
  const isDark = isDarkCanvasTheme();
  ctx.save();
  if (opts.shadow) {
    ctx.shadowColor = isDark
      ? "rgba(0, 0, 0, 0.52)"
      : "rgba(15, 23, 42, 0.06)";
    ctx.shadowBlur = 16;
    ctx.shadowOffsetY = 4;
  }
  roundedRectPath(ctx, x, y, w, h, r);
  if (opts.fill) {
    ctx.fillStyle = isDark ? adaptSurfaceOrStrokeForDark(opts.fill) : opts.fill;
    ctx.fill();
  }
  ctx.shadowColor = "transparent";
  ctx.shadowBlur = 0;
  ctx.shadowOffsetY = 0;
  if (opts.stroke) {
    ctx.strokeStyle = isDark
      ? adaptSurfaceOrStrokeForDark(opts.stroke)
      : opts.stroke;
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
  const cleanTitle = humanizeCanvasLabel(title).trim();
  const cleanSub = subtitle ? humanizeCanvasLabel(subtitle).trim() : "";

  if (cleanTitle.length === 0) {
    const pad = w < 460 || h < 148 ? 8 : 12;
    return {
      x: x + pad,
      y: y + pad,
      w: Math.max(20, w - pad * 2),
      h: Math.max(20, h - pad * 2),
      cx: x + w * 0.5,
      cy: y + h * 0.5,
      fullW: w,
      fullH: h
    };
  }

  const isCompactH = h < 148;
  const isNarrowW = w < 460;
  let pad = isCompactH || isNarrowW ? 10 : 12;
  let headerH = 34;

  ctx.save();
  ctx.textBaseline = "middle";

  if (isCompactH) {
    const isUltraCompact = h < 120;
    pad = isUltraCompact ? 6 : 8;
    headerH = isUltraCompact ? 19 : 22;
    const maxTitleW = Math.max(40, w - 28);
    let chosenFs = isUltraCompact ? 8.2 : 8.8;
    for (const fs of isUltraCompact ? [9.8, 9.0, 8.2] : [10.5, 9.5, 8.8]) {
      ctx.font = `600 ${fs}px Inter, ui-sans-serif, system-ui, -apple-system, sans-serif`;
      if (ctx.measureText(cleanTitle).width <= maxTitleW) {
        chosenFs = fs;
        break;
      }
    }
    ctx.font = `600 ${chosenFs}px Inter, ui-sans-serif, system-ui, -apple-system, sans-serif`;
    const drawnTitle = ellipsizeText(ctx, cleanTitle, maxTitleW);
    const titleW = ctx.measureText(drawnTitle).width;
    const titleY = isUltraCompact ? 9 : 10.5;
    const ruleY = isUltraCompact ? 16.5 : 19;

    ctx.fillStyle = accent;
    ctx.beginPath();
    ctx.arc(x + 11, y + titleY, isUltraCompact ? 2.6 : 3, 0, Math.PI * 2);
    ctx.fill();

    ctx.fillStyle = PALETTE.ink;
    ctx.textAlign = "left";
    ctx.fillText(drawnTitle, x + 18, y + titleY);

    if (cleanSub) {
      ctx.font = '500 8.5px ui-monospace, SFMono-Regular, Menlo, monospace';
      const subW = ctx.measureText(cleanSub).width;
      if (titleW + subW + 14 <= w - 24) {
        ctx.fillStyle = PALETTE.mute;
        ctx.textAlign = "right";
        ctx.fillText(cleanSub, x + w - 8, y + titleY);
      }
    }

    ctx.beginPath();
    ctx.setLineDash([3, 3]);
    ctx.moveTo(x + pad, y + ruleY);
    ctx.lineTo(x + w - pad, y + ruleY);
    ctx.strokeStyle = isDarkCanvasTheme()
      ? "rgba(255, 255, 255, 0.12)"
      : "rgba(15, 23, 42, 0.08)";
    ctx.lineWidth = 1;
    ctx.stroke();
    ctx.setLineDash([]);
  } else if (isNarrowW) {
    const maxTitleW = Math.max(40, w - 30);
    let singleFs = 0;
    for (const fs of [11, 10, 9.2]) {
      ctx.font = `600 ${fs}px Inter, ui-sans-serif, system-ui, -apple-system, sans-serif`;
      const tw = ctx.measureText(cleanTitle).width;
      if (tw <= maxTitleW) {
        if (!cleanSub) {
          singleFs = fs;
          break;
        }
        ctx.font = '500 9.2px ui-monospace, SFMono-Regular, Menlo, monospace';
        const sw = ctx.measureText(cleanSub).width;
        if (tw + sw + 14 <= w - 26) {
          singleFs = fs;
          break;
        }
      }
    }

    if (singleFs > 0) {
      headerH = 30;
      ctx.fillStyle = accent;
      ctx.beginPath();
      ctx.arc(x + 12, y + 13.5, 3.2, 0, Math.PI * 2);
      ctx.fill();

      ctx.font = `600 ${singleFs}px Inter, ui-sans-serif, system-ui, -apple-system, sans-serif`;
      ctx.fillStyle = PALETTE.ink;
      ctx.textAlign = "left";
      ctx.fillText(cleanTitle, x + 20, y + 13.5);

      if (cleanSub) {
        ctx.font = '500 9.2px ui-monospace, SFMono-Regular, Menlo, monospace';
        ctx.fillStyle = PALETTE.mute;
        ctx.textAlign = "right";
        ctx.fillText(cleanSub, x + w - 10, y + 13.5);
      }

      ctx.beginPath();
      ctx.setLineDash([3, 3]);
      ctx.moveTo(x + 10, y + 25.5);
      ctx.lineTo(x + w - 10, y + 25.5);
      ctx.strokeStyle = isDarkCanvasTheme()
      ? "rgba(255, 255, 255, 0.12)"
      : "rgba(15, 23, 42, 0.08)";
      ctx.lineWidth = 1;
      ctx.stroke();
      ctx.setLineDash([]);
    } else {
      // Two-line non-truncated mobile header
      headerH = 38;
      ctx.font = '600 10px Inter, ui-sans-serif, system-ui, -apple-system, sans-serif';
      const titleFitsOne = ctx.measureText(cleanTitle).width <= maxTitleW;

      ctx.fillStyle = accent;
      ctx.beginPath();
      ctx.arc(x + 12, y + 11.5, 3.2, 0, Math.PI * 2);
      ctx.fill();

      if (titleFitsOne && cleanSub) {
        ctx.fillStyle = PALETTE.ink;
        ctx.textAlign = "left";
        ctx.fillText(cleanTitle, x + 20, y + 11.5);

        ctx.font = '500 9px ui-monospace, SFMono-Regular, Menlo, monospace';
        ctx.fillStyle = PALETTE.mute;
        ctx.fillText(ellipsizeText(ctx, cleanSub, maxTitleW), x + 20, y + 24.5);
      } else {
        let wrapFs = 9.8;
        let lines = wrapTextTwoLines(ctx, cleanTitle, maxTitleW);
        if (lines.length === 2 && lines[1].endsWith("…")) {
          wrapFs = 9;
          ctx.font = `600 ${wrapFs}px Inter, ui-sans-serif, system-ui, -apple-system, sans-serif`;
          lines = wrapTextTwoLines(ctx, cleanTitle, maxTitleW);
        }
        ctx.fillStyle = PALETTE.ink;
        ctx.textAlign = "left";
        ctx.fillText(lines[0], x + 20, y + 11);
        if (lines[1]) {
          ctx.fillText(lines[1], x + 20, y + 23.5);
        }
      }

      ctx.beginPath();
      ctx.setLineDash([3, 3]);
      ctx.moveTo(x + 10, y + 33.5);
      ctx.lineTo(x + w - 10, y + 33.5);
      ctx.strokeStyle = isDarkCanvasTheme()
      ? "rgba(255, 255, 255, 0.12)"
      : "rgba(15, 23, 42, 0.08)";
      ctx.lineWidth = 1;
      ctx.stroke();
      ctx.setLineDash([]);
    }
  } else {
    headerH = 34;
    const maxAvail = Math.max(40, w - 34);
    let chosenFs = 11.5;
    let chosenSubFs = 10.2;
    for (const [tf, sf] of [
      [11.5, 10.2],
      [10.5, 9.5],
      [10, 9]
    ]) {
      ctx.font = `600 ${tf}px Inter, ui-sans-serif, system-ui, -apple-system, sans-serif`;
      const tw = ctx.measureText(cleanTitle).width;
      if (!cleanSub) {
        if (tw <= maxAvail) {
          chosenFs = tf;
          break;
        }
      } else {
        ctx.font = `500 ${sf}px ui-monospace, SFMono-Regular, Menlo, monospace`;
        const sw = ctx.measureText(cleanSub).width;
        if (tw + sw + 16 <= maxAvail) {
          chosenFs = tf;
          chosenSubFs = sf;
          break;
        }
      }
      chosenFs = tf;
      chosenSubFs = sf;
    }

    ctx.fillStyle = accent;
    ctx.beginPath();
    ctx.arc(x + 14, y + 15.5, 3.5, 0, Math.PI * 2);
    ctx.fill();

    ctx.font = `600 ${chosenFs}px Inter, ui-sans-serif, system-ui, -apple-system, sans-serif`;
    ctx.fillStyle = PALETTE.ink;
    ctx.textAlign = "left";
    const drawnTitle = ellipsizeText(ctx, cleanTitle, maxAvail);
    const titleWidth = ctx.measureText(drawnTitle).width;
    ctx.fillText(drawnTitle, x + 23, y + 15.5);

    if (cleanSub) {
      ctx.font = `500 ${chosenSubFs}px ui-monospace, SFMono-Regular, Menlo, monospace`;
      const maxSubWidth = w - 35 - titleWidth - 14;
      if (maxSubWidth >= 45) {
        const sub = ellipsizeText(ctx, cleanSub, maxSubWidth);
        if (sub && ctx.measureText(sub).width <= maxSubWidth) {
          ctx.fillStyle = PALETTE.mute;
          ctx.textAlign = "right";
          ctx.fillText(sub, x + w - 12, y + 15.5);
        }
      }
    }

    ctx.beginPath();
    ctx.setLineDash([3, 3]);
    ctx.moveTo(x + 12, y + 28.5);
    ctx.lineTo(x + w - 12, y + 28.5);
    ctx.strokeStyle = isDarkCanvasTheme()
      ? "rgba(255, 255, 255, 0.12)"
      : "rgba(15, 23, 42, 0.08)";
    ctx.lineWidth = 1;
    ctx.stroke();
    ctx.setLineDash([]);
  }

  ctx.restore();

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
    bounds?: { x: number; y?: number; w: number; h?: number };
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
  const cleanText = humanizeCanvasLabel(text);
  const labelText =
    effectiveMaxW !== undefined
      ? ellipsizeText(ctx, cleanText, Math.max(20, effectiveMaxW - padX * 2))
      : cleanText;
  const metrics = ctx.measureText(labelText);
  const bw = metrics.width + padX * 2;
  const bh = 18 + (padY - 3) * 2;

  let bx = x - bw * 0.5;
  if (opts.align === "left") bx = x;
  else if (opts.align === "right") bx = x - bw;

  let by = y - bh * 0.5;

  if (opts.bounds) {
    const lo = opts.bounds.x + 2;
    const hi = opts.bounds.x + opts.bounds.w - bw - 2;
    bx = lo <= hi ? clamp(bx, lo, hi) : opts.bounds.x + (opts.bounds.w - bw) * 0.5;
    if (opts.bounds.y !== undefined && opts.bounds.h !== undefined) {
      const yLo = opts.bounds.y + 2;
      const yHi = opts.bounds.y + opts.bounds.h - bh - 2;
      by = yLo <= yHi ? clamp(by, yLo, yHi) : opts.bounds.y + (opts.bounds.h - bh) * 0.5;
    }
  }

  const cy = by + bh * 0.5;

  const isDark = isDarkCanvasTheme();
  roundedRectPath(ctx, bx, by, bw, bh, bh * 0.5);
  ctx.fillStyle = opts.bg
    ? isDark
      ? adaptSurfaceOrStrokeForDark(opts.bg)
      : opts.bg
    : isDark
    ? "rgba(18, 25, 38, 0.94)"
    : "rgba(255, 255, 255, 0.94)";
  ctx.fill();
  if (opts.border ?? PALETTE.line) {
    const rawBorder = opts.border ?? PALETTE.line;
    ctx.strokeStyle = isDark ? adaptSurfaceOrStrokeForDark(rawBorder) : rawBorder;
    ctx.lineWidth = 1;
    ctx.stroke();
  }

  const rawTextColor = opts.color ?? PALETTE.ink;
  ctx.fillStyle = isDark ? adaptTextFillForDark(rawTextColor) : rawTextColor;
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.fillText(labelText, bx + bw * 0.5, cy + 0.5);
  ctx.restore();
}

export function drawPillRow(
  ctx: CanvasRenderingContext2D,
  pills: { text: string; color?: string; border?: string; bg?: string }[],
  x: number,
  y: number,
  maxW: number,
  opts: {
    align?: "left" | "center" | "right";
    font?: string;
    gapX?: number;
    rowH?: number;
    padX?: number;
    padY?: number;
  } = {}
): number {
  if (pills.length === 0) return 0;
  const font = opts.font ?? '600 9.5px ui-monospace, SFMono-Regular, Menlo, monospace';
  const gapX = opts.gapX ?? 5;
  const rowH = opts.rowH ?? 19;
  const padX = opts.padX ?? 6;
  const padY = opts.padY ?? 2;
  const align = opts.align ?? "right";

  ctx.save();
  ctx.font = font;
  const measured = pills.map((p) => {
    const clean = humanizeCanvasLabel(p.text);
    const rawW = ctx.measureText(clean).width + padX * 2;
    const w = Math.min(maxW, rawW);
    return { ...p, clean, rawW, w };
  });
  ctx.restore();

  const rows: typeof measured[] = [];
  let current: typeof measured = [];
  let curW = 0;
  for (const item of measured) {
    const nextW = current.length === 0 ? item.w : curW + gapX + item.w;
    if (current.length > 0 && nextW > maxW) {
      rows.push(current);
      current = [item];
      curW = item.w;
    } else {
      current.push(item);
      curW = nextW;
    }
  }
  if (current.length > 0) rows.push(current);

  rows.forEach((row, rIdx) => {
    const totalW =
      row.reduce((s, item) => s + item.w, 0) + gapX * Math.max(0, row.length - 1);
    let cursorX = x;
    if (align === "right") cursorX = x + maxW - totalW;
    else if (align === "center") cursorX = x + (maxW - totalW) * 0.5;
    const ry = y + rIdx * rowH;
    for (const item of row) {
      drawPillLabel(ctx, item.clean, cursorX, ry, {
        align: "left",
        color: item.color,
        border: item.border,
        bg: item.bg,
        font,
        padX,
        padY,
        maxWidth: item.rawW > maxW ? maxW : undefined
      });
      cursorX += item.w + gapX;
    }
  });

  return rows.length * rowH;
}

export function drawBadge(
  ctx: CanvasRenderingContext2D,
  text: string,
  x: number,
  y: number,
  toneColorHex: string = PALETTE.blue,
  opts: { maxWidth?: number; bounds?: { x: number; y?: number; w: number; h?: number } } = {}
): void {
  const isDark = isDarkCanvasTheme();
  drawPillLabel(ctx, text, x, y, {
    color: toneColorHex,
    bg: isDark ? "#121926" : "#ffffff",
    border: toneColorHex + (isDark ? "77" : "55"),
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
    bounds?: { x: number; y: number; w: number; h: number };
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

  // Surface body + accent border
  const isDark = isDarkCanvasTheme();
  ctx.shadowColor = isDark
    ? "rgba(0, 0, 0, 0.55)"
    : "rgba(15, 23, 42, 0.14)";
  ctx.shadowBlur = 6;
  ctx.shadowOffsetY = 2;
  ctx.beginPath();
  ctx.arc(handle.x, handle.y, active ? r + 1 : r, 0, Math.PI * 2);
  ctx.fillStyle = active ? accent : isDark ? "#121926" : PALETTE.white;
  ctx.fill();
  ctx.shadowColor = "transparent";
  ctx.lineWidth = 2.2;
  ctx.strokeStyle = accent;
  ctx.stroke();

  // Inner pip
  ctx.beginPath();
  ctx.arc(handle.x, handle.y, Math.max(2.5, r * 0.3), 0, Math.PI * 2);
  ctx.fillStyle = active ? (isDark ? "#090d16" : PALETTE.white) : accent;
  ctx.fill();

  if (handle.label) {
    const defaultOffset =
      active && activeIsTouchModality ? -(r + 28 * zoomComp) : -(r + 16);
    const chosenOffset = opts.labelOffsetY ?? defaultOffset;
    const minTopY = opts.bounds ? opts.bounds.y + 12 : 46;
    const flippedOffset =
      handle.y + chosenOffset < minTopY && chosenOffset < 0
        ? r + 16
        : chosenOffset;
    drawPillLabel(ctx, handle.label, handle.x, handle.y + flippedOffset, {
      color: active ? accent : PALETTE.ink,
      border: active || hovered ? accent : PALETTE.line,
      font: '600 10px ui-monospace, SFMono-Regular, Menlo, monospace',
      bounds: opts.bounds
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

// Diverging Blue -> Neutral -> Orange-Red ramp for signed fields (vorticity, residuals, Cp)
export function divergingColor(tSigned: number, alpha = 1): string {
  const t = clamp(tSigned, -1, 1);
  if (isDarkCanvasTheme()) {
    if (t < 0) {
      const u = -t;
      // dark slate (20, 27, 41) -> luminous blue (96, 165, 250)
      return rgbCss(
        lerp(20, 96, u),
        lerp(27, 165, u),
        lerp(41, 250, u),
        alpha
      );
    }
    const u = t;
    // dark slate (20, 27, 41) -> luminous orange (251, 146, 60)
    return rgbCss(
      lerp(20, 251, u),
      lerp(27, 146, u),
      lerp(41, 60, u),
      alpha
    );
  }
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
