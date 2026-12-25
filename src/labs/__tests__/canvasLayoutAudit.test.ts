import { describe, expect, it } from "vitest";
import { computeSafeRect } from "../../components/DraftingCanvas";
import {
  drawPaperGrid,
  setCanvasTheme,
  wrapCanvasContextForTheme
} from "../../components/canvasPrimitives";
import { ALL_LABS } from "../registry";
import type { LabRenderState, SafeRect } from "../../types/lab";
import { buildLessonPages } from "../../utils/lessonPages";

interface TextBoxRecord {
  text: string;
  x0: number;
  y0: number;
  x1: number;
  y1: number;
  fontSize: number;
  rotated: boolean;
}

interface CtxTransform {
  a: number;
  b: number;
  c: number;
  d: number;
  e: number;
  f: number;
}

const RAW_ENUM_RE = /^[a-z]{3,}_[a-z]{3,}(?:_[a-z0-9]+)*$/;

function parseFontSizePx(font: string): number {
  const m = font.match(/(\d+(?:\.\d+)?)px/);
  return m ? parseFloat(m[1]) : 11;
}

function estimateTextWidth(text: string, font: string): number {
  const fs = parseFontSizePx(font);
  const isMono = /mono|menlo|courier|consolas/i.test(font);
  const charFactor = isMono ? 0.61 : 0.54;
  return text.length * fs * charFactor;
}

function multiplyTransform(m1: CtxTransform, m2: CtxTransform): CtxTransform {
  return {
    a: m1.a * m2.a + m1.c * m2.b,
    b: m1.b * m2.a + m1.d * m2.b,
    c: m1.a * m2.c + m1.c * m2.d,
    d: m1.b * m2.c + m1.d * m2.d,
    e: m1.a * m2.e + m1.c * m2.f + m1.e,
    f: m1.b * m2.e + m1.d * m2.f + m1.f
  };
}

function createRecordingCtx(canvasW: number, canvasH: number) {
  const texts: (TextBoxRecord & { clipped: boolean })[] = [];
  const badCoords: string[] = [];
  const rawEnums: string[] = [];
  const strokeRects: { x: number; y: number; w: number; h: number }[] = [];
  let pathOutTop = 0;
  let pathOutBot = 0;
  let curClip: { x0: number; y0: number; x1: number; y1: number } | null = null;
  let pendingRect: { x0: number; y0: number; x1: number; y1: number } | null = null;
  const stack: {
    t: CtxTransform;
    font: string;
    textAlign: CanvasTextAlign;
    textBaseline: CanvasTextBaseline;
    curClip: { x0: number; y0: number; x1: number; y1: number } | null;
  }[] = [];

  let t: CtxTransform = { a: 1, b: 0, c: 0, d: 1, e: 0, f: 0 };
  let font = "11px Inter, sans-serif";
  let textAlign: CanvasTextAlign = "left";
  let textBaseline: CanvasTextBaseline = "alphabetic";

  const checkFinite = (label: string, vals: number[]) => {
    for (const v of vals) {
      if (!Number.isFinite(v)) {
        badCoords.push(`${label}:${v}`);
        return;
      }
    }
  };

  const applyPt = (x: number, y: number) => ({
    x: t.a * x + t.c * y + t.e,
    y: t.b * x + t.d * y + t.f
  });

  const recordText = (text: string, x: number, y: number) => {
    checkFinite("fillText", [x, y]);
    const str = String(text ?? "");
    const trimmed = str.trim();
    if (!trimmed) return;
    if (RAW_ENUM_RE.test(trimmed)) {
      rawEnums.push(trimmed);
    }
    const fs = parseFontSizePx(font);
    const w = estimateTextWidth(str, font);
    let lx = x;
    if (textAlign === "center") lx = x - w * 0.5;
    else if (textAlign === "right" || textAlign === "end") lx = x - w;
    let ly = y - fs * 0.8;
    if (textBaseline === "middle") ly = y - fs * 0.5;
    else if (textBaseline === "top" || textBaseline === "hanging") ly = y;
    else if (textBaseline === "bottom") ly = y - fs;

    const p0 = applyPt(lx, ly);
    const p1 = applyPt(lx + w, ly + fs);
    const rotated = Math.abs(t.b) > 1e-3 || Math.abs(t.c) > 1e-3;
    const x0 = Math.min(p0.x, p1.x);
    const y0 = Math.min(p0.y, p1.y);
    const x1 = Math.max(p0.x, p1.x);
    const y1 = Math.max(p0.y, p1.y);
    const clipped = Boolean(
      !rotated &&
        curClip &&
        (x0 < curClip.x0 - 3 || x1 > curClip.x1 + 3 || y0 < curClip.y0 - 3 || y1 > curClip.y1 + 3)
    );
    texts.push({
      text: trimmed,
      x0,
      y0,
      x1,
      y1,
      fontSize: fs,
      rotated,
      clipped
    });
  };

  const gradient = { addColorStop: () => {} };

  const ctx: Record<string, any> = {
    canvas: { width: canvasW, height: canvasH },
    get font() {
      return font;
    },
    set font(v: string) {
      font = v;
    },
    get textAlign() {
      return textAlign;
    },
    set textAlign(v: CanvasTextAlign) {
      textAlign = v;
    },
    get textBaseline() {
      return textBaseline;
    },
    set textBaseline(v: CanvasTextBaseline) {
      textBaseline = v;
    },
    fillStyle: "#000",
    strokeStyle: "#000",
    lineWidth: 1,
    lineCap: "butt",
    lineJoin: "miter",
    globalAlpha: 1,
    shadowColor: "transparent",
    shadowBlur: 0,
    shadowOffsetX: 0,
    shadowOffsetY: 0,
    save() {
      stack.push({
        t: { ...t },
        font,
        textAlign,
        textBaseline,
        curClip: curClip ? { ...curClip } : null
      });
    },
    restore() {
      const prev = stack.pop();
      if (prev) {
        t = prev.t;
        font = prev.font;
        textAlign = prev.textAlign;
        textBaseline = prev.textBaseline;
        curClip = prev.curClip;
      }
    },
    translate(dx: number, dy: number) {
      checkFinite("translate", [dx, dy]);
      t = multiplyTransform(t, { a: 1, b: 0, c: 0, d: 1, e: dx, f: dy });
    },
    rotate(rad: number) {
      checkFinite("rotate", [rad]);
      const c = Math.cos(rad);
      const s = Math.sin(rad);
      t = multiplyTransform(t, { a: c, b: s, c: -s, d: c, e: 0, f: 0 });
    },
    scale(sx: number, sy: number) {
      checkFinite("scale", [sx, sy]);
      t = multiplyTransform(t, { a: sx, b: 0, c: 0, d: sy, e: 0, f: 0 });
    },
    setTransform(a: number, b: number, c: number, d: number, e: number, f: number) {
      t = { a, b, c, d, e, f };
    },
    resetTransform() {
      t = { a: 1, b: 0, c: 0, d: 1, e: 0, f: 0 };
    },
    beginPath() {
      pendingRect = null;
    },
    closePath() {},
    moveTo(x: number, y: number) {
      checkFinite("moveTo", [x, y]);
      const p = applyPt(x, y);
      if (curClip && curClip.y1 - curClip.y0 > 25) {
        if (p.y < curClip.y0 - 4) pathOutTop = Math.max(pathOutTop, curClip.y0 - p.y);
        if (p.y > curClip.y1 + 4) pathOutBot = Math.max(pathOutBot, p.y - curClip.y1);
      }
    },
    lineTo(x: number, y: number) {
      checkFinite("lineTo", [x, y]);
      const p = applyPt(x, y);
      if (curClip && curClip.y1 - curClip.y0 > 25) {
        if (p.y < curClip.y0 - 4) pathOutTop = Math.max(pathOutTop, curClip.y0 - p.y);
        if (p.y > curClip.y1 + 4) pathOutBot = Math.max(pathOutBot, p.y - curClip.y1);
      }
    },
    bezierCurveTo(a: number, b: number, c: number, d: number, e: number, f: number) {
      checkFinite("bezier", [a, b, c, d, e, f]);
    },
    quadraticCurveTo(a: number, b: number, c: number, d: number) {
      checkFinite("quad", [a, b, c, d]);
    },
    arc(x: number, y: number, r: number) {
      checkFinite("arc", [x, y, r]);
    },
    arcTo(x1: number, y1: number, x2: number, y2: number, r: number) {
      checkFinite("arcTo", [x1, y1, x2, y2, r]);
    },
    ellipse(x: number, y: number, rx: number, ry: number) {
      checkFinite("ellipse", [x, y, rx, ry]);
    },
    rect(x: number, y: number, w: number, h: number) {
      checkFinite("rect", [x, y, w, h]);
      const p0 = applyPt(x, y);
      const p1 = applyPt(x + w, y + h);
      pendingRect = {
        x0: Math.min(p0.x, p1.x),
        y0: Math.min(p0.y, p1.y),
        x1: Math.max(p0.x, p1.x),
        y1: Math.max(p0.y, p1.y)
      };
    },
    roundRect(x: number, y: number, w: number, h: number) {
      checkFinite("roundRect", [x, y, w, h]);
      const p0 = applyPt(x, y);
      const p1 = applyPt(x + w, y + h);
      pendingRect = {
        x0: Math.min(p0.x, p1.x),
        y0: Math.min(p0.y, p1.y),
        x1: Math.max(p0.x, p1.x),
        y1: Math.max(p0.y, p1.y)
      };
    },
    fill() {},
    stroke() {},
    clip() {
      if (pendingRect) {
        curClip = curClip
          ? {
              x0: Math.max(curClip.x0, pendingRect.x0),
              y0: Math.max(curClip.y0, pendingRect.y0),
              x1: Math.min(curClip.x1, pendingRect.x1),
              y1: Math.min(curClip.y1, pendingRect.y1)
            }
          : { ...pendingRect };
      }
    },
    fillRect(x: number, y: number, w: number, h: number) {
      checkFinite("fillRect", [x, y, w, h]);
    },
    strokeRect(x: number, y: number, w: number, h: number) {
      checkFinite("strokeRect", [x, y, w, h]);
      strokeRects.push({ x, y, w, h });
    },
    clearRect() {},
    setLineDash() {},
    getLineDash() {
      return [];
    },
    fillText(text: string, x: number, y: number) {
      recordText(text, x, y);
    },
    strokeText() {},
    measureText(text: string) {
      return { width: estimateTextWidth(String(text ?? ""), font) };
    },
    createLinearGradient() {
      return gradient;
    },
    createRadialGradient() {
      return gradient;
    },
    createPattern() {
      return null;
    },
    drawImage() {},
    getImageData() {
      return { data: new Uint8ClampedArray(4), width: 1, height: 1 };
    },
    putImageData() {}
  };

  return {
    ctx: ctx as unknown as CanvasRenderingContext2D,
    texts,
    badCoords,
    rawEnums,
    strokeRects,
    get pathOutTop() {
      return pathOutTop;
    },
    get pathOutBot() {
      return pathOutBot;
    }
  };
}

function findSevereOverlaps(texts: TextBoxRecord[]): string[] {
  const hits: string[] = [];
  const items = texts.filter((t) => !t.rotated && t.text.length >= 2 && t.y1 - t.y0 >= 6 && t.x1 - t.x0 >= 8);
  for (let i = 0; i < items.length; i++) {
    const a = items[i];
    for (let j = i + 1; j < items.length; j++) {
      const b = items[j];
      if (a.text === b.text) continue;
      const ix0 = Math.max(a.x0, b.x0);
      const iy0 = Math.max(a.y0, b.y0);
      const ix1 = Math.min(a.x1, b.x1);
      const iy1 = Math.min(a.y1, b.y1);
      const iw = ix1 - ix0;
      const ih = iy1 - iy0;
      if (iw > 3 && ih > 3) {
        const minArea = Math.min((a.x1 - a.x0) * (a.y1 - a.y0), (b.x1 - b.x0) * (b.y1 - b.y0));
        if ((iw * ih) / Math.max(1, minArea) > 0.25) {
          hits.push(`"${a.text}" <-> "${b.text}"`);
        }
      }
    }
  }
  return hits;
}

describe("Canvas layout & anti-overlap programmatic audit (all 51 labs)", () => {
  const viewports: { name: string; w: number; h: number; safe: SafeRect }[] = [
    {
      name: "desktop-1440",
      w: 1440,
      h: 900,
      safe: computeSafeRect(1440, 900, false, "guided", 164)
    },
    {
      name: "mobile-390-guided",
      w: 390,
      h: 625,
      safe: computeSafeRect(390, 625, false, "guided", 8, {
        top: 0,
        right: 0,
        bottom: 0,
        left: 0
      })
    },
    {
      name: "phone-375-compact",
      w: 375,
      h: 580,
      safe: computeSafeRect(375, 580, false, "guided", 8, {
        top: 0,
        right: 0,
        bottom: 0,
        left: 0
      })
    }
  ];

  it("produces zero NaN/Infinity coordinates and zero raw snake_case enum strings across all 51 labs and viewports", () => {
    const coordErrors: string[] = [];
    const enumErrors: string[] = [];

    for (const lab of ALL_LABS) {
      const pages = buildLessonPages(lab);
      const simCache = new Map<string, any>();
      for (const vp of viewports) {
        for (const page of pages) {
          const patch =
            page.kind === "intro" ? page.intro.presetPatch ?? {} : page.step.presetPatch ?? {};
          const params = { ...lab.defaultParams, ...patch };
          const cacheKey = JSON.stringify(params);
          let sim = simCache.get(cacheKey);
          if (!sim) {
            sim = lab.initSim(params);
            simCache.set(cacheKey, sim);
          }
          const state: LabRenderState = {
            sim,
            params,
            stepIndex: page.stepIndex,
            time: 0.4,
            dt: 0.016,
            playing: false,
            hoveredHandle: null,
            activeHandle: null,
            mode: "guided",
            visibleLayers:
              page.kind === "intro" ? page.intro.visibleLayers : page.step.visibleLayers,
            canvasStage:
              page.kind === "intro" ? page.intro.canvasStage : page.step.canvasStage,
            focusHandles:
              page.kind === "intro"
                ? page.intro.focusHandles ?? []
                : page.kind === "manipulate"
                ? page.step.focusHandles
                : []
          };

          const rec = createRecordingCtx(vp.w, vp.h);
          lab.draw(rec.ctx, vp.safe, state);
          if (rec.badCoords.length > 0) {
            coordErrors.push(`${lab.code}/${page.id}/${vp.name}: ${rec.badCoords.slice(0, 3).join(",")}`);
          }
          if (rec.rawEnums.length > 0) {
            enumErrors.push(`${lab.code}/${page.id}/${vp.name}: ${rec.rawEnums.slice(0, 3).join(",")}`);
          }
          if (lab.getHandles) {
            for (const h of lab.getHandles(vp.safe, state)) {
              if (!Number.isFinite(h.x) || !Number.isFinite(h.y)) {
                coordErrors.push(`${lab.code}/${page.id}/${vp.name}: handle ${h.id} NaN`);
              }
            }
          }
        }
      }
    }

    expect(coordErrors, `Non-finite canvas coords:\n${coordErrors.join("\n")}`).toEqual([]);
    expect(enumErrors, `Raw snake_case enum strings drawn on canvas:\n${enumErrors.join("\n")}`).toEqual([]);
  }, 25_000);

  it("checks mobile regression invariants on Labs 0.4, 4.4, and 4.6", () => {
    const mobileSafe = computeSafeRect(390, 844, false, "guided", 164, {
      top: 240,
      right: 0,
      bottom: 170,
      left: 0
    });

    // Lab 0.4 with 2D Poisson Slice enabled on 390x844 mobile must actually render "2D Poisson Slice"
    const lab04 = ALL_LABS.find((l) => l.code === "0.4")!;
    const p04 = { ...lab04.defaultParams, archetype: "elliptic", show2DSlice: true };
    const s04 = lab04.initSim(p04);
    const r04 = createRecordingCtx(390, 844);
    lab04.draw(r04.ctx, mobileSafe, {
      sim: s04,
      params: p04,
      stepIndex: 0,
      time: 0,
      dt: 0.016,
      playing: false,
      hoveredHandle: null,
      activeHandle: null,
      mode: "guided",
      visibleLayers: ["pde"],
      focusHandles: []
    });
    expect(
      r04.texts.some((t) => /2D Poisson Slice/i.test(t.text)),
      "Lab 0.4 must render 2D Poisson Slice label on 390x844 mobile"
    ).toBe(true);
    expect(findSevereOverlaps(r04.texts), "Lab 0.4 mobile text overlaps").toEqual([]);

    // Lab 4.4 full synthesis on 390x844 mobile must have zero severe text overlap
    const lab44 = ALL_LABS.find((l) => l.code === "4.4")!;
    const p44 = { ...lab44.defaultParams, pitchDeg: 35, shortestArc: true, slerpT: 0.5, alignIter: 5 };
    const s44 = lab44.initSim(p44);
    const r44 = createRecordingCtx(390, 844);
    lab44.draw(r44.ctx, mobileSafe, {
      sim: s44,
      params: p44,
      stepIndex: 3,
      time: 0,
      dt: 0.016,
      playing: false,
      hoveredHandle: null,
      activeHandle: null,
      mode: "guided",
      visibleLayers: ["gimbal", "slerp", "align"],
      focusHandles: []
    });
    expect(findSevereOverlaps(r44.texts), "Lab 4.4 mobile synthesis text overlaps").toEqual([]);

    // Lab 4.6 3-panel synthesis on 390x844 mobile quiz view must render all 3 panels inside safe bounds with zero severe text overlap
    const mobileQuizSafe = computeSafeRect(390, 844, false, "guided", 244, {
      top: 230,
      right: 0,
      bottom: 310,
      left: 0
    });
    const lab46 = ALL_LABS.find((l) => l.code === "4.6")!;
    const p46 = { ...lab46.defaultParams };
    const s46 = lab46.initSim(p46);
    const r46 = createRecordingCtx(390, 844);
    lab46.draw(r46.ctx, mobileQuizSafe, {
      sim: s46,
      params: p46,
      stepIndex: 3,
      time: 0,
      dt: 0.016,
      playing: false,
      hoveredHandle: null,
      activeHandle: null,
      mode: "guided",
      visibleLayers: ["tsdf", "nerf", "4dgs"],
      focusHandles: []
    });
    expect(r46.texts.some((t) => /TSDF/i.test(t.text)), "Lab 4.6 (a) TSDF rendered on mobile").toBe(true);
    expect(r46.texts.some((t) => /NeRF/i.test(t.text)), "Lab 4.6 (b) NeRF rendered on mobile").toBe(true);
    expect(r46.texts.some((t) => /4DGS/i.test(t.text)), "Lab 4.6 (c) 4DGS rendered on mobile").toBe(true);
    expect(findSevereOverlaps(r46.texts), "Lab 4.6 mobile 3-panel text overlaps").toEqual([]);
  });

  it("audits all 45 expansion labs across 4 viewports, all view options, and handle-pill overlaps", () => {
    const viewports = [
      {
        name: "desktop-1440",
        w: 1440,
        h: 900,
        isMobile: false,
        safe: computeSafeRect(1440, 900, false, "guided", 0, { top: 72, right: 0, bottom: 0, left: 0 })
      },
      {
        name: "mobile-390-guided",
        w: 390,
        h: 625,
        isMobile: true,
        safe: computeSafeRect(390, 625, false, "guided", 8, { top: 0, right: 0, bottom: 0, left: 0 })
      },
      {
        name: "mobile-375-se",
        w: 375,
        h: 580,
        isMobile: true,
        safe: computeSafeRect(375, 580, false, "guided", 8, { top: 0, right: 0, bottom: 0, left: 0 })
      },
      {
        name: "landscape-844x390",
        w: 844,
        h: 390,
        isMobile: false,
        safe: computeSafeRect(844, 390, false, "guided", 96, { top: 44, right: 0, bottom: 96, left: 318 })
      }
    ];

    const LEGACY_PILLARS = new Set(["foundations", "pillar1", "pillar2", "pillar3", "pillar4", "pillar5"]);
    const expansionLabs = ALL_LABS.filter((l) => !LEGACY_PILLARS.has(l.pillarId));
    expect(expansionLabs.length).toBe(45);

    const issues: string[] = [];

    for (const lab of expansionLabs) {
      const pages = buildLessonPages(lab);
      const viewCtrl = lab.controls.find((c) => c.key === "view" && c.kind === "segment");
      const viewOptions = viewCtrl && viewCtrl.kind === "segment" ? viewCtrl.options.map((o) => o.value) : [];

      const renderConfigs: { label: string; params: Record<string, any>; stepIndex: number; visibleLayers: string[]; canvasStage?: string | number; focusHandles: string[] }[] = [];
      for (let pageIdx = 0; pageIdx < pages.length; pageIdx++) {
        const page = pages[pageIdx];
        const patch = page.kind === "intro" ? page.intro.presetPatch ?? {} : page.kind === "manipulate" ? page.step.presetPatch ?? {} : {};
        renderConfigs.push({
          label: `page ${pageIdx}`,
          params: { ...lab.defaultParams, ...patch },
          stepIndex: Math.min(pageIdx, lab.steps.length - 1),
          visibleLayers: page.kind === "intro" ? page.intro.visibleLayers ?? [] : page.kind === "manipulate" ? page.step.visibleLayers ?? [] : [],
          canvasStage: page.kind === "intro" ? page.intro.canvasStage || undefined : undefined,
          focusHandles: page.kind === "manipulate" ? page.step.focusHandles ?? [] : []
        });
      }
      for (const vOpt of viewOptions) {
        renderConfigs.push({
          label: `view=${String(vOpt)}`,
          params: { ...lab.defaultParams, view: vOpt },
          stepIndex: 0,
          visibleLayers: [],
          focusHandles: []
        });
      }

      for (const vp of viewports) {
        for (const cfg of renderConfigs) {
          const pageSim = lab.initSim(cfg.params);
          const renderState: LabRenderState = {
            sim: pageSim,
            params: cfg.params,
            stepIndex: cfg.stepIndex,
            time: 0,
            dt: 0.016,
            playing: false,
            hoveredHandle: null,
            activeHandle: null,
            mode: "guided",
            visibleLayers: cfg.visibleLayers,
            canvasStage: cfg.canvasStage,
            focusHandles: cfg.focusHandles
          };

          const rec = createRecordingCtx(vp.w, vp.h);
          lab.draw(rec.ctx, vp.safe, renderState);

          if (rec.badCoords.length > 0) {
            issues.push(`${lab.code} (${vp.name}) ${cfg.label} non-finite coords: ${rec.badCoords.slice(0, 3).join(", ")}`);
          }
          if (rec.rawEnums.length > 0) {
            issues.push(`${lab.code} (${vp.name}) ${cfg.label} raw snake_case enums: ${rec.rawEnums.slice(0, 3).join(", ")}`);
          }
          for (const t of rec.texts) {
            if (t.rotated) continue;
            if (!(t.x0 >= -4 && t.x1 <= vp.w + 4 && t.y0 >= -4 && t.y1 <= vp.h + 4)) {
              issues.push(`${lab.code} (${vp.name}) ${cfg.label} text OOB: "${t.text}" at (${t.x0.toFixed(0)}, ${t.y0.toFixed(0)})`);
            }
          }
          for (const ov of findSevereOverlaps(rec.texts)) {
            issues.push(`${lab.code} (${vp.name}) ${cfg.label} overlap: ${ov}`);
          }

          // Synthesize bounding boxes for handle pills not already captured identically in rec.texts
          const handles = lab.getHandles?.(vp.safe, renderState) ?? [];
          for (const h of handles) {
            if (!Number.isFinite(h.x) || !Number.isFinite(h.y)) {
              issues.push(`${lab.code} (${vp.name}) ${cfg.label} handle ${h.id} non-finite`);
              continue;
            }
            const lbl = h.label?.trim();
            if (!lbl) continue;
            if (rec.texts.some((t) => t.text === lbl)) continue;
            const r = h.radius ?? 8;
            const pillW = estimateTextWidth(lbl, "600 10px ui-monospace, Menlo, monospace") + 10;
            const pillH = 14;
            const pillX0 = h.x - pillW * 0.5;
            const pillX1 = h.x + pillW * 0.5;
            const pyCenter = h.y - (r + 16);
            const pillY0 = pyCenter - pillH * 0.5;
            const pillY1 = pyCenter + pillH * 0.5;
            for (const t of rec.texts) {
              if (t.rotated || t.text.length < 2) continue;
              const ix0 = Math.max(pillX0, t.x0);
              const iy0 = Math.max(pillY0, t.y0);
              const ix1 = Math.min(pillX1, t.x1);
              const iy1 = Math.min(pillY1, t.y1);
              const iw = ix1 - ix0;
              const ih = iy1 - iy0;
              if (iw > 3 && ih > 3) {
                const minArea = Math.min(pillW * pillH, (t.x1 - t.x0) * (t.y1 - t.y0));
                if ((iw * ih) / Math.max(1, minArea) > 0.25) {
                  issues.push(`${lab.code} (${vp.name}) ${cfg.label} handle("${lbl}") <-> "${t.text}"`);
                }
              }
            }
          }
        }
      }
    }

    expect(
      issues,
      `Hardened 4-viewport canvas audit failures (${issues.length}):\n${issues.slice(0, 60).join("\n")}`
    ).toEqual([]);
  }, 45_000);

  it("audits all 96 labs on tall mobile stages (375x580 & 390x625) and verifies M.1 curve headroom & plot height", () => {
    const mobileVps = [
      {
        name: "375x580",
        w: 375,
        h: 580,
        safe: computeSafeRect(375, 580, false, "guided", 8, { top: 0, right: 0, bottom: 0, left: 0 })
      },
      {
        name: "390x625",
        w: 390,
        h: 625,
        safe: computeSafeRect(390, 625, false, "guided", 8, { top: 0, right: 0, bottom: 0, left: 0 })
      }
    ];

    const issues: string[] = [];

    for (const lab of ALL_LABS) {
      const pages = buildLessonPages(lab);
      const configs: { tag: string; params: Record<string, any>; stepIndex: number; visibleLayers?: string[]; canvasStage?: string | number }[] = [];
      pages.forEach((p, idx) => {
        const patch = p.kind === "intro" ? p.intro.presetPatch ?? {} : p.step.presetPatch ?? {};
        configs.push({
          tag: `p${idx}`,
          params: { ...lab.defaultParams, ...patch },
          stepIndex: p.stepIndex,
          visibleLayers: p.kind === "intro" ? p.intro.visibleLayers : p.step.visibleLayers,
          canvasStage: p.kind === "intro" ? p.intro.canvasStage : p.step.canvasStage
        });
      });
      for (const pr of lab.presets) {
        configs.push({
          tag: `preset:${pr.id}`,
          params: { ...lab.defaultParams, ...pr.params },
          stepIndex: 0
        });
      }

      for (const vp of mobileVps) {
        for (const cfg of configs) {
          const sim = lab.initSim(cfg.params);
          const rec = createRecordingCtx(vp.w, vp.h);
          lab.draw(rec.ctx, vp.safe, {
            sim,
            params: cfg.params,
            stepIndex: cfg.stepIndex,
            time: 0.4,
            dt: 0.016,
            playing: false,
            hoveredHandle: null,
            activeHandle: null,
            mode: "guided",
            visibleLayers: cfg.visibleLayers,
            canvasStage: cfg.canvasStage,
            focusHandles: []
          });

          for (const t of rec.texts) {
            if (t.rotated) continue;
            if (t.x0 < -2 || t.x1 > vp.w + 2 || t.y0 < -2 || t.y1 > vp.h + 2) {
              issues.push(`${lab.code}(${vp.name}/${cfg.tag}) OOB: "${t.text}"`);
            }
            if (t.clipped) {
              issues.push(`${lab.code}(${vp.name}/${cfg.tag}) clipped: "${t.text}"`);
            }
          }
          for (const ov of findSevereOverlaps(rec.texts)) {
            issues.push(`${lab.code}(${vp.name}/${cfg.tag}) overlap: ${ov}`);
          }
        }
      }
    }

    expect(
      issues,
      `All-96 mobile stage audit failures (${issues.length}):\n${issues.slice(0, 60).join("\n")}`
    ).toEqual([]);

    // Explicit M.1 Intro 3 & Step 1 regression checks on both tall mobile stages
    const labM1 = ALL_LABS.find((l) => l.code === "M.1")!;
    for (const vp of mobileVps) {
      for (const [label, params] of [
        ["intro-3", { ...labM1.defaultParams, view: "kl", muQ: 1.45, sigmaQ: 0.45 }],
        ["step-1", { ...labM1.defaultParams, view: "kl", muQ: 0.0, sigmaQ: 1.25 }]
      ] as const) {
        const sim = labM1.initSim(params);
        const rec = createRecordingCtx(vp.w, vp.h);
        labM1.draw(rec.ctx, vp.safe, {
          sim,
          params,
          stepIndex: 0,
          time: 0,
          dt: 0.016,
          playing: false,
          hoveredHandle: null,
          activeHandle: null,
          mode: "guided",
          visibleLayers: ["kl-target", "gaussian-approx"],
          focusHandles: []
        });
        expect(rec.pathOutTop, `M.1 ${label} (${vp.name}) curve top clip`).toBe(0);
        const bigRects = rec.strokeRects.filter((r) => r.w > 180);
        expect(bigRects.length, `M.1 ${label} (${vp.name}) plot boxes`).toBeGreaterThanOrEqual(2);
        expect(bigRects[0].h, `M.1 ${label} (${vp.name}) top plot height >= 190px`).toBeGreaterThanOrEqual(190);
        expect(bigRects[1].h, `M.1 ${label} (${vp.name}) bottom bar-chart height >= 160px`).toBeGreaterThanOrEqual(160);
        expect(
          rec.texts.some((t) => t.text.includes("…")),
          `M.1 ${label} (${vp.name}) zero ellipsized pills`
        ).toBe(false);
      }
    }
  }, 45_000);

  it("renders all 96 labs cleanly in dark mode with #000000 grid and zero leaked light fills or dark text", () => {
    const leakedSurfaceFills = new Set([
      "#ffffff",
      "#fff",
      "white",
      "#f8fafc",
      "#f1f5f9",
      "#fafbfc",
      "#fcfdff",
      "#fef2f2",
      "#eff6ff",
      "#f0fdf4",
      "#fff7ed"
    ]);
    const leakedDarkTextFills = new Set(["#0f172a", "#1e293b", "#334155"]);

    const createDarkAuditCtx = () => {
      let curFill = "";
      let curStroke = "";
      const fillStack: string[] = [];
      const surfaceFills: string[] = [];
      const textFills: string[] = [];
      const grad = { addColorStop() {} };
      const raw = {
        get fillStyle() {
          return curFill;
        },
        set fillStyle(v: unknown) {
          curFill = typeof v === "string" ? v : "";
        },
        get strokeStyle() {
          return curStroke;
        },
        set strokeStyle(v: unknown) {
          curStroke = typeof v === "string" ? v : "";
        },
        lineWidth: 1,
        lineCap: "butt",
        lineJoin: "miter",
        miterLimit: 10,
        globalAlpha: 1,
        globalCompositeOperation: "source-over",
        font: "11px Inter, sans-serif",
        textAlign: "left",
        textBaseline: "alphabetic",
        shadowColor: "transparent",
        shadowBlur: 0,
        shadowOffsetX: 0,
        shadowOffsetY: 0,
        save() {
          fillStack.push(curFill);
        },
        restore() {
          curFill = fillStack.pop() ?? "";
        },
        translate() {},
        scale() {},
        rotate() {},
        transform() {},
        setTransform() {},
        beginPath() {},
        closePath() {},
        moveTo() {},
        lineTo() {},
        quadraticCurveTo() {},
        bezierCurveTo() {},
        arc() {},
        arcTo() {},
        ellipse() {},
        rect() {},
        roundRect() {},
        fill() {
          if (curFill) surfaceFills.push(curFill.trim().toLowerCase());
        },
        stroke() {},
        clip() {},
        fillRect() {
          if (curFill) surfaceFills.push(curFill.trim().toLowerCase());
        },
        strokeRect() {},
        clearRect() {},
        setLineDash() {},
        getLineDash() {
          return [];
        },
        fillText() {
          if (curFill) textFills.push(curFill.trim().toLowerCase());
        },
        strokeText() {},
        measureText(text: string) {
          return { width: estimateTextWidth(String(text ?? ""), raw.font) };
        },
        createLinearGradient() {
          return grad;
        },
        createRadialGradient() {
          return grad;
        },
        createPattern() {
          return null;
        },
        drawImage() {},
        getImageData() {
          return { data: new Uint8ClampedArray(4), width: 1, height: 1 };
        },
        putImageData() {}
      };
      return {
        raw: raw as unknown as CanvasRenderingContext2D,
        surfaceFills,
        textFills
      };
    };

    const issues: string[] = [];
    setCanvasTheme("dark");
    try {
      const gridRec = createDarkAuditCtx();
      drawPaperGrid(wrapCanvasContextForTheme(gridRec.raw), 1440, 900, 32);
      expect(gridRec.surfaceFills[0], "dark-mode paper grid base fill").toBe("#000000");

      const safe = computeSafeRect(1440, 900, false, "guided", 116);
      for (const lab of ALL_LABS) {
        const params = { ...lab.defaultParams };
        const sim = lab.initSim(params);
        const rec = createDarkAuditCtx();
        const drawCtx = wrapCanvasContextForTheme(rec.raw);
        drawPaperGrid(drawCtx, 1440, 900, 32);
        lab.draw(drawCtx, safe, {
          sim,
          params,
          stepIndex: 0,
          time: 0.4,
          dt: 0.016,
          playing: false,
          hoveredHandle: null,
          activeHandle: null,
          mode: "sandbox",
          focusHandles: []
        });
        for (const sf of rec.surfaceFills) {
          if (leakedSurfaceFills.has(sf)) {
            issues.push(`${lab.code}: leaked light surface fill "${sf}"`);
            break;
          }
        }
        for (const tf of rec.textFills) {
          if (leakedDarkTextFills.has(tf)) {
            issues.push(`${lab.code}: leaked dark text fill "${tf}"`);
            break;
          }
        }
      }
    } finally {
      setCanvasTheme("light");
    }

    expect(
      issues,
      `Dark-mode 96-lab canvas audit failures (${issues.length}):\n${issues.join("\n")}`
    ).toEqual([]);
  }, 30_000);
});
