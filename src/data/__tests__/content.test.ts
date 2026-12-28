import fs from "node:fs";
import path from "node:path";
import katex from "katex";
import { describe, expect, it } from "vitest";
import {
  extractCiteKeys,
  extractMathBlocks,
  INLINE_TOKEN_RE_SOURCE
} from "../../components/Rich";
import { CITATIONS } from "../citations";
import { CURRICULUM_BY_SLUG, CURRICULUM_LIST } from "../curriculum";
import { SECTIONS } from "../pillars";
import { ALL_LABS, getLabBySlug, getLabsByPillar } from "../../labs/registry";
import { buildLessonPages } from "../../utils/lessonPages";
import type { PillarId, SafeRect } from "../../types/lab";

const PILLAR_IDS: PillarId[] = [
  "foundations",
  "ml_theory",
  "gen_diffusion",
  "geom_dynamical",
  "rl_sequential",
  "pillar1",
  "pillar2",
  "pillar3",
  "pillar4",
  "pillar5",
  "pillar6_llm",
  "pillar7_cv"
];

const EXPECTED_PILLAR_COUNTS: Record<PillarId, number> = {
  foundations: 12,
  ml_theory: 10,
  gen_diffusion: 7,
  geom_dynamical: 5,
  rl_sequential: 4,
  pillar1: 12,
  pillar2: 6,
  pillar3: 6,
  pillar4: 8,
  pillar5: 7,
  pillar6_llm: 13,
  pillar7_cv: 6
};

const expectedTotalLabs = Object.values(EXPECTED_PILLAR_COUNTS).reduce((a, b) => a + b, 0);

const SAFE_RECT: SafeRect = {
  x: 320,
  y: 72,
  w: 760,
  h: 640,
  cx: 700,
  cy: 392,
  fullW: 1440,
  fullH: 900
};

function assertStrictKatex(tex: string, displayMode: boolean, context: string) {
  expect(() =>
    katex.renderToString(tex, {
      displayMode,
      throwOnError: true,
      strict: "ignore"
    })
  ).not.toThrow();

  // Double-check rendered HTML has no katex-error class
  const html = katex.renderToString(tex, {
    displayMode,
    throwOnError: true,
    strict: "ignore"
  });
  expect(html, `KaTeX error in ${context}: ${tex}`).not.toContain("katex-error");
}

function findNestedMathInEmphasis(text: string): string[] {
  const hits: string[] = [];
  if (!text) return hits;

  // Strip display math $$...$$ first (just like Rich.tsx) and bullet list markers
  const withoutDisplay = text
    .replace(/\$\$[\s\S]+?\$\$/g, " ")
    .replace(/^\s*[-*]\s+/gm, "");

  const tokenRe = new RegExp(INLINE_TOKEN_RE_SOURCE, "g");

  let m: RegExpExecArray | null;
  while ((m = tokenRe.exec(withoutDisplay)) !== null) {
    const inner = m[5] ?? m[6];
    if (inner !== undefined && /(?<!\\)\$/.test(inner)) {
      hits.push(m[0]);
    }
  }
  return hits;
}

function findBrokenInlineMarkdown(text: string): string[] {
  const hits: string[] = [];
  if (!text) return hits;

  const scan = (src: string) => {
    const re = new RegExp(INLINE_TOKEN_RE_SOURCE, "g");
    let last = 0;
    let m: RegExpExecArray | null;
    while ((m = re.exec(src)) !== null) {
      const gap = src.slice(last, m.index);
      if (gap.includes("`") || gap.includes("**")) {
        hits.push(`unmatched in gap: ${gap}`);
      }
      if (m[5] !== undefined) {
        if ((m[5].match(/`/g) ?? []).length % 2 !== 0) {
          hits.push(`odd backticks in bold: ${m[0]}`);
        }
        scan(m[5]);
      } else if (m[6] !== undefined) {
        if ((m[6].match(/`/g) ?? []).length % 2 !== 0) {
          hits.push(`odd backticks in italic: ${m[0]}`);
        }
        scan(m[6]);
      }
      last = re.lastIndex;
    }
    const tail = src.slice(last);
    if (tail.includes("`") || tail.includes("**")) {
      hits.push(`unmatched in tail: ${tail}`);
    }
  };

  const withoutDisplay = text
    .replace(/\$\$[\s\S]+?\$\$/g, " ")
    .replace(/^\s*[-*]\s+/gm, "");
  scan(withoutDisplay);
  return hits;
}

function findItalicMatches(text: string): string[] {
  const matches: string[] = [];
  const scan = (src: string) => {
    const re = new RegExp(INLINE_TOKEN_RE_SOURCE, "g");
    let m: RegExpExecArray | null;
    while ((m = re.exec(src)) !== null) {
      if (m[3] !== undefined) scan(m[3]);
      else if (m[4] !== undefined) {
        matches.push(m[4]);
        scan(m[4]);
      }
    }
  };
  scan(text);
  return matches;
}

function stableStringify(val: unknown): string {
  if (val === null || typeof val !== "object") {
    return JSON.stringify(val);
  }
  if (Array.isArray(val)) {
    return `[${val.map(stableStringify).join(",")}]`;
  }
  const obj = val as Record<string, unknown>;
  const keys = Object.keys(obj).sort();
  return `{${keys.map((k) => `${JSON.stringify(k)}:${stableStringify(obj[k])}`).join(",")}}`;
}

function collectLabTexts(lab: (typeof ALL_LABS)[number]): { label: string; text: string }[] {
  const texts: { label: string; text: string }[] = [
    { label: `${lab.code} title`, text: lab.title },
    { label: `${lab.code} subtitle`, text: lab.subtitle }
  ];

  (lab.introPages ?? []).forEach((intro, iIdx) => {
    const prefix = `${lab.code} intro[${iIdx}] (${intro.id})`;
    texts.push({ label: `${prefix}.title`, text: intro.title });
    texts.push({ label: `${prefix}.body`, text: intro.body });
    texts.push({ label: `${prefix}.callout`, text: intro.callout });
  });

  lab.steps.forEach((step, sIdx) => {
    const prefix = `${lab.code} step[${sIdx}] (${step.id})`;
    (step.bridgePages ?? []).forEach((bridge, bIdx) => {
      const bPrefix = `${prefix}.bridgePages[${bIdx}] (${bridge.id})`;
      texts.push({ label: `${bPrefix}.title`, text: bridge.title });
      texts.push({ label: `${bPrefix}.body`, text: bridge.body });
      texts.push({ label: `${bPrefix}.callout`, text: bridge.callout });
    });
    texts.push({ label: `${prefix}.body`, text: step.body });
    texts.push({ label: `${prefix}.tryPrompt`, text: step.tryPrompt });
    if (step.takeaway) {
      texts.push({ label: `${prefix}.takeaway`, text: step.takeaway });
    }
    if (step.whyExplanation) {
      texts.push({ label: `${prefix}.whyExplanation`, text: step.whyExplanation });
    }
    if (step.goal) {
      texts.push({ label: `${prefix}.goal.prompt`, text: step.goal.prompt });
      if (step.goal.insight) {
        texts.push({ label: `${prefix}.goal.insight`, text: step.goal.insight });
      }
    }
    if (step.formalization?.note) {
      texts.push({ label: `${prefix}.formalization.note`, text: step.formalization.note });
    }
    if (step.microCheck) {
      texts.push({
        label: `${prefix}.microCheck.question`,
        text: step.microCheck.question
      });
      step.microCheck.options.forEach((opt, oIdx) => {
        texts.push({
          label: `${prefix}.microCheck.options[${oIdx}]`,
          text: opt
        });
      });
      if (step.microCheck.hint) {
        texts.push({
          label: `${prefix}.microCheck.hint`,
          text: step.microCheck.hint
        });
      }
      texts.push({
        label: `${prefix}.microCheck.explanation`,
        text: step.microCheck.explanation
      });
    }
    if (step.simChallenge) {
      texts.push({
        label: `${prefix}.simChallenge.prompt`,
        text: step.simChallenge.prompt
      });
      texts.push({
        label: `${prefix}.simChallenge.hint`,
        text: step.simChallenge.hint
      });
      texts.push({
        label: `${prefix}.simChallenge.explanation`,
        text: step.simChallenge.explanation
      });
    }
  });

  (lab.masteryQuiz ?? []).forEach((q, qIdx) => {
    const qPrefix = `${lab.code} masteryQuiz[${qIdx}] (${q.id})`;
    texts.push({ label: `${qPrefix}.title`, text: q.title });
    texts.push({ label: `${qPrefix}.question`, text: q.question });
    q.options.forEach((opt, oIdx) => {
      texts.push({ label: `${qPrefix}.options[${oIdx}]`, text: opt });
    });
    texts.push({ label: `${qPrefix}.hint`, text: q.hint });
    texts.push({ label: `${qPrefix}.explanation`, text: q.explanation });
  });

  lab.diveDeeper.forEach((dd, dIdx) => {
    texts.push({ label: `${lab.code} diveDeeper[${dIdx}].markdown`, text: dd.markdown });
  });

  return texts;
}

describe("Physical AI Studying Gym content integrity", () => {
  it("registers all labs in order with unique slugs and codes and exact per-pillar counts", () => {
    expect(ALL_LABS).toHaveLength(expectedTotalLabs);
    expect(expectedTotalLabs).toBe(96);

    const slugs = ALL_LABS.map((l) => l.slug);
    const codes = ALL_LABS.map((l) => l.code);
    expect(new Set(slugs).size).toBe(expectedTotalLabs);
    expect(new Set(codes).size).toBe(expectedTotalLabs);

    expect(codes).toEqual([
      "0.1", "0.2", "0.3", "0.4", "0.5", "0.6", "0.7", "0.8", "0.9", "0.10", "0.11", "0.12",
      "M.1", "M.2", "M.3", "M.4", "M.5", "M.6", "M.7", "M.8", "M.9", "M.10",
      "D.1", "D.2", "D.3", "D.4", "D.5", "D.6", "D.7",
      "G.1", "G.2", "G.3", "G.4", "G.5",
      "R.1", "R.2", "R.3", "R.4",
      "1.1", "1.2", "1.3", "1.4", "1.5", "1.6", "1.7", "1.8", "1.9", "1.10", "1.11", "1.12",
      "2.1", "2.2", "2.3", "2.4", "2.5", "2.6",
      "3.1", "3.2", "3.3", "3.4", "3.5", "3.6",
      "4.1", "4.2", "4.3", "4.4", "4.5", "4.6", "4.7", "4.8",
      "5.1", "5.2", "5.3", "5.4", "5.5", "5.6", "5.7",
      "L.1", "L.2", "L.3", "L.4", "L.5", "L.6", "L.7", "L.8", "L.9", "L.10", "L.11", "L.12", "L.13",
      "V.1", "V.2", "V.3", "V.4", "V.5", "V.6"
    ]);

    for (const pid of PILLAR_IDS) {
      const pillarLabs = getLabsByPillar(pid);
      expect(pillarLabs, `Expected ${EXPECTED_PILLAR_COUNTS[pid]} labs in ${pid}`).toHaveLength(
        EXPECTED_PILLAR_COUNTS[pid]
      );
    }

    for (const lab of ALL_LABS) {
      expect(getLabBySlug(lab.slug)).toBe(lab);
    }
  });

  it("validates every inline [Lab X.Y](#lab=slug) link resolves to an existing lab slug in ALL_LABS", () => {
    const allSlugsSet = new Set(ALL_LABS.map((l) => l.slug));
    for (const lab of ALL_LABS) {
      for (const { label, text } of collectLabTexts(lab)) {
        const linkRe = /\[([^\]\n]+?)\]\((#lab=([a-zA-Z0-9_-]+))\)/g;
        let m: RegExpExecArray | null;
        while ((m = linkRe.exec(text)) !== null) {
          const slug = m[3];
          expect(
            allSlugsSet.has(slug),
            `Broken inline lab link #lab=${slug} in ${label}`
          ).toBe(true);
        }
      }
    }
  });

  it("provides complete 3-track curriculum metadata for all labs across populated pillars", () => {
    expect(CURRICULUM_LIST).toHaveLength(expectedTotalLabs);

    const ordersByPillar = new Map<PillarId, Set<number>>();
    const startHereCounts = new Map<PillarId, number>();
    for (const pid of PILLAR_IDS) {
      ordersByPillar.set(pid, new Set());
      startHereCounts.set(pid, 0);
    }

    for (const lab of ALL_LABS) {
      const meta = CURRICULUM_BY_SLUG[lab.slug];
      expect(meta, `Missing CURRICULUM_BY_SLUG entry for ${lab.code} (${lab.slug})`).toBeDefined();
      expect(meta.pillarId, `${lab.code} curriculum pillarId`).toBe(lab.pillarId);
      expect(meta.coreInsight.trim().length, `${lab.code} coreInsight length`).toBeGreaterThanOrEqual(25);
      expect([1, 2, 3], `${lab.code} trackIndex`).toContain(meta.trackIndex);
      expect(meta.trackTitle.trim().length, `${lab.code} trackTitle`).toBeGreaterThan(0);
      expect(Number.isInteger(meta.orderInPillar), `${lab.code} orderInPillar integer`).toBe(true);

      const orders = ordersByPillar.get(lab.pillarId)!;
      expect(
        orders.has(meta.orderInPillar),
        `Duplicate orderInPillar ${meta.orderInPillar} in ${lab.pillarId} (${lab.code})`
      ).toBe(false);
      orders.add(meta.orderInPillar);

      if (meta.isStartHere) {
        startHereCounts.set(lab.pillarId, (startHereCounts.get(lab.pillarId) ?? 0) + 1);
      }
    }

    for (const pid of PILLAR_IDS) {
      if (EXPECTED_PILLAR_COUNTS[pid] > 0) {
        expect(startHereCounts.get(pid), `Expected exactly 1 isStartHere in ${pid}`).toBe(1);
      }
    }
  });

  it("compiles every math expression across all 44 labs with strict KaTeX and forbids $...$ inside **...**/*...*", () => {
    const ridgeSample = "left of **ridge point `I*`** (`I* ≈ 403`) and `I* ≈ 295`";
    expect(findBrokenInlineMarkdown(ridgeSample)).toEqual([]);
    expect(findItalicMatches(ridgeSample)).toEqual([]);

    const mulSample = "0.5 * M * v_0^2";
    expect(findBrokenInlineMarkdown(mulSample)).toEqual([]);
    expect(findItalicMatches(mulSample)).toEqual([]);

    let totalBlocks = 0;
    for (const lab of ALL_LABS) {
      for (const { label, text } of collectLabTexts(lab)) {
        const broken = findBrokenInlineMarkdown(text);
        expect(
          broken,
          `Broken inline markdown in ${label}: ${broken.join(" | ")}`
        ).toEqual([]);

        const nested = findNestedMathInEmphasis(text);
        expect(
          nested,
          `Nested $...$ math inside **...** or *...* in ${label}: ${nested.join(" | ")}`
        ).toEqual([]);

        const blocks = extractMathBlocks(text);
        for (const block of blocks) {
          totalBlocks += 1;
          assertStrictKatex(block.tex, block.display, label);
        }
      }

      lab.steps.forEach((step, sIdx) => {
        if (step.formalization?.formula) {
          totalBlocks += 1;
          assertStrictKatex(
            step.formalization.formula,
            true,
            `${lab.code} step[${sIdx}] (${step.id}).formalization.formula`
          );
        }
      });

      lab.diveDeeper.forEach((dd, dIdx) => {
        if (dd.formula) {
          totalBlocks += 1;
          assertStrictKatex(
            dd.formula,
            true,
            `${lab.code} diveDeeper[${dIdx}].formula`
          );
        }
      });
    }
    expect(totalBlocks).toBeGreaterThan(150);
  });

  it("resolves every [@citeKey], formalization.citations, diveDeeper.citations, and landmarkPapers entry in CITATIONS", () => {
    for (const lab of ALL_LABS) {
      for (const key of lab.landmarkPapers) {
        expect(
          CITATIONS[key],
          `Missing landmarkPaper citation "${key}" in ${lab.code}`
        ).toBeDefined();
      }

      for (const { label, text } of collectLabTexts(lab)) {
        for (const key of extractCiteKeys(text)) {
          expect(
            CITATIONS[key],
            `Missing inline citation [@${key}] in ${label}`
          ).toBeDefined();
        }
      }

      lab.steps.forEach((step, sIdx) => {
        for (const key of step.formalization?.citations ?? []) {
          expect(
            CITATIONS[key],
            `Missing formalization citation "${key}" in ${lab.code} step[${sIdx}] (${step.id})`
          ).toBeDefined();
        }
      });

      lab.diveDeeper.forEach((dd, dIdx) => {
        for (const key of dd.citations ?? []) {
          expect(
            CITATIONS[key],
            `Missing diveDeeper citation "${key}" in ${lab.code} diveDeeper[${dIdx}]`
          ).toBeDefined();
        }
      });
    }
  });

  it("enforces required pedagogical structure, controls, Inspector, and drag handles on every lab", () => {
    for (const lab of ALL_LABS) {
      expect(lab.presets.length, `${lab.code} presets`).toBeGreaterThanOrEqual(3);
      expect(lab.controls.length, `${lab.code} controls`).toBeGreaterThanOrEqual(1);
      for (const ctrl of lab.controls) {
        expect(ctrl.key.trim().length, `${lab.code} control key`).toBeGreaterThan(0);
        expect(ctrl.label.trim().length, `${lab.code} control label`).toBeGreaterThan(0);
      }

      expect(lab.steps.length, `${lab.code} steps`).toBeGreaterThanOrEqual(3);
      expect(lab.diveDeeper.length, `${lab.code} diveDeeper`).toBeGreaterThanOrEqual(2);

      const microCheckCount = lab.steps.filter((s) => Boolean(s.microCheck)).length;
      expect(microCheckCount, `${lab.code} microCheck count`).toBeGreaterThanOrEqual(1);

      if (lab.Inspector !== undefined) {
        expect(typeof lab.Inspector, `${lab.code} Inspector`).toBe("function");
      }
      expect(typeof lab.getHandles, `${lab.code} getHandles`).toBe("function");
      expect(typeof lab.onDrag, `${lab.code} onDrag`).toBe("function");

      const params = { ...lab.defaultParams };
      const sim = lab.initSim(params);
      const handles = lab.getHandles!(SAFE_RECT, {
        sim,
        params,
        stepIndex: 0,
        time: 0,
        dt: 0.016,
        playing: false,
        hoveredHandle: null,
        activeHandle: null
      });
      expect(Array.isArray(handles), `${lab.code} dragHandles array`).toBe(true);
      expect(handles.length, `${lab.code} dragHandles count`).toBeGreaterThanOrEqual(1);
      for (const h of handles) {
        expect(h.id.trim().length, `${lab.code} handle id`).toBeGreaterThan(0);
        expect(Number.isFinite(h.x), `${lab.code} handle ${h.id} x`).toBe(true);
        expect(Number.isFinite(h.y), `${lab.code} handle ${h.id} y`).toBe(true);
      }
    }
  });

  it("returns 3–6 non-empty HUD metrics for every lab's default state", () => {
    for (const lab of ALL_LABS) {
      const params = { ...lab.defaultParams };
      const sim = lab.initSim(params);
      const hud = lab.getHud(sim, params, 0, 0);

      expect(hud.length, `${lab.code} HUD metric count`).toBeGreaterThanOrEqual(3);
      expect(hud.length, `${lab.code} HUD metric count`).toBeLessThanOrEqual(6);

      for (const metric of hud) {
        expect(metric.label.trim().length, `${lab.code} metric label`).toBeGreaterThan(0);
        expect(metric.value.trim().length, `${lab.code} metric value`).toBeGreaterThan(0);
      }
    }
  });

  it("enforces Brilliant.org guided-learning pedagogical lints on 100% of steps across all 44 labs", () => {
    const goalAlreadyMetFailures: string[] = [];

    for (const lab of ALL_LABS) {
      const controlKeys = new Set(lab.controls.map((c) => c.key));

      lab.steps.forEach((step, sIdx) => {
        const label = `${lab.code} step[${sIdx}] (${step.id})`;

        // 1. visibleControls defined with 1..4 keys, every key existing in lab.controls
        expect(Array.isArray(step.visibleControls), `${label}: visibleControls must be defined`).toBe(true);
        expect(
          step.visibleControls!.length,
          `${label}: visibleControls count must be 1..4`
        ).toBeGreaterThanOrEqual(1);
        expect(
          step.visibleControls!.length,
          `${label}: visibleControls count must be 1..4`
        ).toBeLessThanOrEqual(4);
        for (const k of step.visibleControls!) {
          expect(
            controlKeys.has(k),
            `${label}: visibleControls key "${k}" missing from lab.controls`
          ).toBe(true);
        }

        // 2. takeaway defined with length >= 20
        expect(typeof step.takeaway, `${label}: takeaway must be defined`).toBe("string");
        expect(
          step.takeaway!.trim().length,
          `${label}: takeaway length >= 20`
        ).toBeGreaterThanOrEqual(20);

        // 3. At least one active check/goal
        expect(
          Boolean(step.goal || step.microCheck || step.simChallenge),
          `${label}: must have at least one of goal, microCheck, or simChallenge`
        ).toBe(true);

        // 4. Consecutive steps must differ in presetPatch or visual staging/controls
        if (sIdx > 0) {
          const prev = lab.steps[sIdx - 1];
          const samePatch =
            stableStringify(prev.presetPatch ?? {}) ===
            stableStringify(step.presetPatch ?? {});
          if (samePatch) {
            const diffLayers =
              stableStringify(prev.visibleLayers ?? null) !==
              stableStringify(step.visibleLayers ?? null);
            const diffStage = (prev.canvasStage ?? null) !== (step.canvasStage ?? null);
            const diffControls =
              stableStringify(prev.visibleControls ?? []) !==
              stableStringify(step.visibleControls ?? []);
            expect(
              diffLayers || diffStage || diffControls,
              `${label}: shares identical presetPatch with prev step (${prev.id}) without differing visibleLayers, canvasStage, or visibleControls`
            ).toBe(true);
          }
        }

        // 5. Verify step.goal.check(initSim(p0), p0) starts false
        if (step.goal) {
          const p0 = { ...lab.defaultParams, ...(step.presetPatch ?? {}) };
          const sim0 = lab.initSim(p0);
          if (step.goal.check(sim0, p0)) {
            goalAlreadyMetFailures.push(label);
          }
        }
      });
    }

    expect(
      goalAlreadyMetFailures,
      `Steps where goal.check(initSim(p0), p0) starts true: ${goalAlreadyMetFailures.join(", ")}`
    ).toEqual([]);
  });

  it("enforces visual intro framing pages (4..7) and whyExplanation on all 51 labs", () => {
    for (const lab of ALL_LABS) {
      const intros = lab.introPages ?? [];
      expect(
        intros.length,
        `${lab.code}: expected 4..7 introPages, got ${intros.length}`
      ).toBeGreaterThanOrEqual(4);
      expect(
        intros.length,
        `${lab.code}: expected 4..7 introPages, got ${intros.length}`
      ).toBeLessThanOrEqual(7);

      const seenIds = new Set<string>();
      for (const s of lab.steps) seenIds.add(s.id);

      intros.forEach((intro, idx) => {
        const label = `${lab.code} intro[${idx}] (${intro.id})`;
        expect(intro.id.trim().length, `${label}: id non-empty`).toBeGreaterThan(0);
        expect(seenIds.has(intro.id), `${label}: duplicate id`).toBe(false);
        seenIds.add(intro.id);

        expect(intro.title.trim().length, `${label}: title non-empty`).toBeGreaterThan(0);
        expect(intro.body.trim().length, `${label}: body length >= 40`).toBeGreaterThanOrEqual(40);
        expect(intro.callout.trim().length, `${label}: callout length >= 15`).toBeGreaterThanOrEqual(15);

        if (idx > 0) {
          const prev = intros[idx - 1];
          const diffPatch =
            stableStringify(prev.presetPatch ?? {}) !==
            stableStringify(intro.presetPatch ?? {});
          const diffLayers =
            stableStringify(prev.visibleLayers ?? null) !==
            stableStringify(intro.visibleLayers ?? null);
          const diffStage = (prev.canvasStage ?? null) !== (intro.canvasStage ?? null);
          const diffCam =
            stableStringify(prev.camera ?? null) !==
            stableStringify(intro.camera ?? null);
          expect(
            diffPatch || diffLayers || diffStage || diffCam,
            `${label}: must differ visually from previous intro page (${prev.id})`
          ).toBe(true);
        }
      });

      lab.steps.forEach((step, sIdx) => {
        const label = `${lab.code} step[${sIdx}] (${step.id})`;
        (step.bridgePages ?? []).forEach((bridge, bIdx) => {
          const bLabel = `${label}.bridgePages[${bIdx}] (${bridge.id})`;
          expect(bridge.id.trim().length, `${bLabel}: id non-empty`).toBeGreaterThan(0);
          expect(seenIds.has(bridge.id), `${bLabel}: duplicate id`).toBe(false);
          seenIds.add(bridge.id);
          expect(bridge.title.trim().length, `${bLabel}: title non-empty`).toBeGreaterThan(0);
          expect(bridge.body.trim().length, `${bLabel}: body length >= 60`).toBeGreaterThanOrEqual(60);
          expect(bridge.callout.trim().length, `${bLabel}: callout length >= 15`).toBeGreaterThanOrEqual(15);
        });
        expect(
          step.body.trim().length,
          `${label}: step.body length >= 160`
        ).toBeGreaterThanOrEqual(160);
        expect(
          typeof step.whyExplanation,
          `${label}: whyExplanation must be defined`
        ).toBe("string");
        expect(
          step.whyExplanation!.trim().length,
          `${label}: whyExplanation length >= 40`
        ).toBeGreaterThanOrEqual(40);
      });

      (lab.masteryQuiz ?? []).forEach((q, qIdx) => {
        const qLabel = `${lab.code} masteryQuiz[${qIdx}] (${q.id})`;
        expect(q.id.trim().length, `${qLabel}: id non-empty`).toBeGreaterThan(0);
        expect(seenIds.has(q.id), `${qLabel}: duplicate id`).toBe(false);
        seenIds.add(q.id);
        expect(q.title.trim().length, `${qLabel}: title non-empty`).toBeGreaterThan(0);
        expect(q.question.trim().length, `${qLabel}: question length >= 30`).toBeGreaterThanOrEqual(30);
        expect(q.options.length, `${qLabel}: must have 4 options`).toBe(4);
        expect(q.correctIndex, `${qLabel}: valid correctIndex`).toBeGreaterThanOrEqual(0);
        expect(q.correctIndex, `${qLabel}: valid correctIndex`).toBeLessThan(q.options.length);
        expect(q.hint.trim().length, `${qLabel}: hint length >= 20`).toBeGreaterThanOrEqual(20);
        expect(q.explanation.trim().length, `${qLabel}: explanation length >= 40`).toBeGreaterThanOrEqual(40);
      });
    }

    const PURE_PHYSICS_CODES = [
      "0.1", "0.4", "0.5", "0.7",
      "1.1", "1.4", "1.5", "1.6", "1.7",
      "2.1", "2.4",
      "3.1", "3.4", "3.5", "3.6",
      "4.1", "4.4", "4.5",
      "5.4"
    ];
    for (const code of PURE_PHYSICS_CODES) {
      const lab = ALL_LABS.find((l) => l.code === code);
      expect(lab, `Missing pure physics lab ${code}`).toBeDefined();
      const firstIntro = lab!.introPages?.[0];
      expect(firstIntro, `${code} missing introPages[0]`).toBeDefined();
      expect(
        firstIntro!.kicker,
        `${code}: pure physics lab must not use 'Why Physical AI Cares' kicker`
      ).not.toBe("Why Physical AI Cares");
      expect(
        firstIntro!.title.startsWith("Why AI"),
        `${code}: pure physics lab intro title must not start with 'Why AI'`
      ).toBe(false);
    }
  });

  it("forbids em-dashes (U+2014) across all website explanatory text, UI components, and curriculum metadata", () => {
    const repoRoot = path.resolve(process.cwd());
    const walkFiles = (dir: string): string[] => {
      const out: string[] = [];
      for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
        const full = path.join(dir, entry.name);
        if (entry.isDirectory()) {
          if (entry.name === "__tests__") continue;
          out.push(...walkFiles(full));
        } else if (/\.(ts|tsx|css|html|json)$/.test(entry.name)) {
          out.push(full);
        }
      }
      return out;
    };

    const targets = [
      path.join(repoRoot, "index.html"),
      ...(fs.existsSync(path.join(repoRoot, "README.md"))
        ? [path.join(repoRoot, "README.md")]
        : []),
      ...(fs.existsSync(path.join(repoRoot, "GEMINI.md"))
        ? [path.join(repoRoot, "GEMINI.md")]
        : []),
      ...walkFiles(path.join(repoRoot, "src/components")),
      ...walkFiles(path.join(repoRoot, "src/data")),
      ...walkFiles(path.join(repoRoot, "src/labs"))
    ];

    const emDashHits: string[] = [];
    for (const file of targets) {
      const rel = path.relative(repoRoot, file);
      const lines = fs.readFileSync(file, "utf8").split(/\r?\n/);
      lines.forEach((line, idx) => {
        if (
          line.includes("\u2014") ||
          /&mdash;/i.test(line) ||
          /\\u2014/i.test(line)
        ) {
          emDashHits.push(`${rel}:${idx + 1}`);
        }
      });
    }
    expect(emDashHits, `Found forbidden em-dash in: ${emDashHits.join(", ")}`).toEqual([]);

    const disguisedDashHits: string[] = [];
    for (const docName of ["README.md", "GEMINI.md"]) {
      const docPath = path.join(repoRoot, docName);
      if (!fs.existsSync(docPath)) continue;
      const docLines = fs.readFileSync(docPath, "utf8").split(/\r?\n/);
      docLines.forEach((line, idx) => {
        if (line.includes(" -- ") || line.includes(" \u2013 ")) {
          disguisedDashHits.push(`${docName}:${idx + 1}`);
        }
      });
    }
    for (const lab of ALL_LABS) {
      for (const { label, text } of collectLabTexts(lab)) {
        if (text.includes(" -- ") || text.includes(" \u2013 ")) {
          disguisedDashHits.push(label);
        }
      }
    }
    for (const item of CURRICULUM_LIST) {
      const fields = [
        item.trackTitle,
        item.coreInsight,
        item.motivatedBy?.bridge ?? ""
      ];
      if (fields.some((f) => f.includes(" -- ") || f.includes(" \u2013 "))) {
        disguisedDashHits.push(`curriculum:${item.slug}`);
      }
    }
    for (const sec of SECTIONS) {
      const fields = [
        sec.title,
        sec.shortTitle,
        sec.tagline,
        ...sec.solved2026,
        ...sec.openFrontier2027
      ];
      if (fields.some((f) => f.includes(" -- ") || f.includes(" \u2013 "))) {
        disguisedDashHits.push(`section:${sec.id}`);
      }
    }
    expect(
      disguisedDashHits,
      `Found disguised spaced dash in: ${disguisedDashHits.join(", ")}`
    ).toEqual([]);
  });

  it("enforces textbook intro depth (4..7 intros), 4-option checks, and >= 5 varied mastery quizzes across all labs", () => {
    expect(ALL_LABS).toHaveLength(expectedTotalLabs);

    for (const lab of ALL_LABS) {
      const intros = lab.introPages ?? [];
      expect(
        intros.length,
        `${lab.code}: expected 4..7 introPages, got ${intros.length}`
      ).toBeGreaterThanOrEqual(4);
      expect(
        intros.length,
        `${lab.code}: expected 4..7 introPages, got ${intros.length}`
      ).toBeLessThanOrEqual(7);

      const quizPages = buildLessonPages(lab).filter((p) => p.kind === "quiz");
      expect(
        quizPages.length,
        `${lab.code}: expected >= 5 quiz pages, got ${quizPages.length}`
      ).toBeGreaterThanOrEqual(5);

      for (const qp of quizPages) {
        expect(
          qp.step.microCheck?.options.length,
          `${lab.code} ${qp.id}: expected 4 quiz options`
        ).toBe(4);
      }

      const correctIndices = new Set(
        quizPages.map((p) => p.step.microCheck?.correctIndex ?? -1)
      );
      expect(
        correctIndices.size,
        `${lab.code}: expected >= 3 distinct correctIndex values across quizzes`
      ).toBeGreaterThanOrEqual(3);
    }
  });

  it("forbids leaked internal identifiers, raw $...$ in unparsed labels, long HUD labels, and misleading phrasing", () => {
    const hits: string[] = [];
    const badPatterns: { name: string; re: RegExp }[] = [
      { name: "experiment ID", re: /\bE00[0-9]\b/i },
      { name: "PR identifier", re: /\bPR\s*1[A-Z]\b/ },
      { name: "misleading 'real mass leak'", re: /\breal mass leak\b/i },
      { name: "internal Module A/B/C label", re: /\bModule\s+[ABC]\b/ },
      { name: "internal Mode A/B/C label", re: /\bMode\s+[ABC]\b/ },
      { name: "raw pbdl-book repo slug", re: /\bpbdl-book\b/i }
    ];

    for (const lab of ALL_LABS) {
      for (const { label, text } of collectLabTexts(lab)) {
        for (const { name, re } of badPatterns) {
          if (re.test(text)) {
            hits.push(`${label} (${name})`);
          }
        }
      }
      const plainFields: { label: string; text: string }[] = [
        { label: `${lab.code} title`, text: lab.title },
        { label: `${lab.code} shortTitle`, text: lab.shortTitle },
        { label: `${lab.code} subtitle`, text: lab.subtitle },
        ...lab.controls.map((c) => ({ label: `${lab.code} control(${c.key}).label`, text: c.label })),
        ...lab.presets.flatMap((p) => [
          { label: `${lab.code} preset(${p.id}).label`, text: p.label },
          { label: `${lab.code} preset(${p.id}).description`, text: p.description }
        ]),
        ...(lab.introPages ?? []).flatMap((i) => [
          { label: `${lab.code} intro(${i.id}).title`, text: i.title },
          { label: `${lab.code} intro(${i.id}).kicker`, text: i.kicker ?? "" }
        ]),
        ...lab.steps.flatMap((s) => [
          { label: `${lab.code} step(${s.id}).title`, text: s.title },
          ...(s.bridgePages ?? []).flatMap((b) => [
            { label: `${lab.code} bridge(${b.id}).title`, text: b.title },
            { label: `${lab.code} bridge(${b.id}).kicker`, text: b.kicker ?? "" }
          ])
        ]),
        ...(lab.masteryQuiz ?? []).flatMap((q) => [
          { label: `${lab.code} quiz(${q.id}).title`, text: q.title },
          { label: `${lab.code} quiz(${q.id}).kicker`, text: q.kicker ?? "" }
        ])
      ];
      for (const f of plainFields) {
        if (/(?<!\\)\$[^$]+\$/.test(f.text)) {
          hits.push(`${f.label} (raw $...$ in plain unparsed field)`);
        }
      }
      const params = { ...lab.defaultParams };
      const sim = lab.initSim(params);
      for (const m of lab.getHud(sim, params, 0, 0)) {
        if (m.label.length > 18) {
          hits.push(`${lab.code} hud("${m.label}") (${m.label.length} chars > 18)`);
        }
      }
      const firstIntroBody = lab.introPages?.[0]?.body ?? "";
      if (/^This lab (switches|spans|rotates) across/i.test(firstIntroBody.trim())) {
        hits.push(`${lab.code} intro[0].body (Slide-1 multi-view TOC dump)`);
      }
    }

    expect(
      hits,
      `Found forbidden internal IDs, raw labels, or long HUD labels:\n${hits.join("\n")}`
    ).toEqual([]);
  });

  it("enforces hardened adversarial remediation lints across all 96 labs (delimiters, cites, visibleControls, whyExplanation, camelCase leaks)", () => {
    const PROPER_NOUN_ALLOWLIST = new Set([
      "RoPE", "LoRA", "QLoRA", "DoRA", "GaLore", "MuP", "muP", "InfoNCE", "ProtoNet", "RealNVP",
      "DeltaNet", "PointNet", "CenterPoint", "BoxInst", "DeepSeek", "StreamingLLM", "SimCLR",
      "DINOv2", "Marigold", "MiDaS", "DUSt3R", "PageRank", "NeRF", "PhysTwin", "SwiGLU",
      "RMSNorm", "PagedAttention", "FlashAttention", "Sinkhorn", "LeNet", "ResNet", "ConvNeXt",
      "GraphSAGE", "ReLU", "GeLU", "SiLU", "SoftMax", "PyTorch", "TensorFlow", "DeepMind",
      "OpenAI", "MiniMax", "AdaGrad", "RMSProp", "AdaLN", "CrossAttn", "SelfAttn", "MultiHead",
      "DeBERTa", "PaLM", "LLaMA", "Mixtral", "DeepSets", "BayesOpt", "GridWorld", "ValueIter",
      "PolicyIter", "ReAct", "Toolformer", "AlphaZero", "MuZero", "DreamerV3", "SoftPlus",
      "LayerNorm", "BatchNorm", "GroupNorm", "WeightDecay", "AdaFactor", "LogSumExp",
      "Softmax", "Sigmoid", "Tanh", "LeakyReLU", "ELU", "GLoRA", "LoRA+", "FastICA",
      "LightGBM", "XGBoost", "AdaBoost", "WordPiece", "UnigramLM", "SentencePiece"
    ]);
    const stopWords = new Set([
      "the", "and", "for", "that", "this", "with", "from", "into", "when", "then", "than",
      "your", "you", "our", "are", "was", "were", "has", "have", "had", "not", "but", "all",
      "can", "will", "its", "their", "they", "them", "each", "both", "more", "most", "only",
      "also", "over", "very", "just", "such", "does", "why", "how", "what", "which", "where"
    ]);
    const tokenize = (s: string): Set<string> =>
      new Set(
        s
          .toLowerCase()
          .replace(/\$[^$]*\$/g, " ")
          .replace(/\[[^\]]*\]\([^)]*\)/g, " ")
          .replace(/[^a-z0-9]+/g, " ")
          .split(/\s+/)
          .filter((w) => w.length >= 3 && !stopWords.has(w))
      );

    const errors: string[] = [];

    for (const lab of ALL_LABS) {
      // 1. Zero raw \(, \), \[, \] delimiters across all 96 labs (Rich.tsx only parses $/$$)
      for (const { label, text } of collectLabTexts(lab)) {
        if (/\\\(|\\\)|\\\[|\\\]/.test(text)) {
          errors.push(`${label}: forbidden raw \\(...\\) or \\[...\\] delimiter`);
        }
      }

      const controlKeys = new Set(lab.controls.map((c) => c.key));
      const leakedControlKeys = lab.controls
        .map((c) => c.key)
        .filter((k) => /[a-z][A-Z]/.test(k) && !PROPER_NOUN_ALLOWLIST.has(k));

      // 2. Zero inline [@cite] markers in introPages or steps (allowed only in diveDeeper)
      for (const intro of lab.introPages ?? []) {
        if (/\[@[a-zA-Z0-9_-]+/.test(intro.body) || /\[@[a-zA-Z0-9_-]+/.test(intro.callout ?? "")) {
          errors.push(`${lab.code} intro(${intro.id}): inline [@cite] outside diveDeeper`);
        }
      }

      for (const step of lab.steps) {
        if (/\[@[a-zA-Z0-9_-]+/.test(step.body) || /\[@[a-zA-Z0-9_-]+/.test(step.whyExplanation ?? "")) {
          errors.push(`${lab.code} step(${step.id}): inline [@cite] outside diveDeeper`);
        }
        for (const bp of step.bridgePages ?? []) {
          if (/\[@[a-zA-Z0-9_-]+/.test(bp.body)) {
            errors.push(`${lab.code} bridge(${bp.id}): inline [@cite] outside diveDeeper`);
          }
        }

        // 3. Step visibleControls completeness (<= 4 keys, all exist in lab.controls, view included if prompt asks to switch view)
        const vc = step.visibleControls ?? [];
        if (vc.length > 4) {
          errors.push(`${lab.code} step(${step.id}): visibleControls has ${vc.length} keys (> 4)`);
        }
        for (const k of vc) {
          if (!controlKeys.has(k)) {
            errors.push(`${lab.code} step(${step.id}): visibleControls key "${k}" missing from lab.controls`);
          }
        }
        const promptText = `${step.goal?.prompt ?? ""} ${step.tryPrompt ?? ""}`;
        const viewCtrl = lab.controls.find((c) => c.key === "view" && c.kind === "segment");
        if (viewCtrl && /\bswitch (to |the )?(view|tab)\b/i.test(promptText) && !vc.includes("view")) {
          errors.push(`${lab.code} step(${step.id}): goal asks to switch view but "view" missing from visibleControls`);
        }

        // 4. Distinct whyExplanation (>= 140 chars, word-level Jaccard < 0.72 vs step.body)
        const why = (step.whyExplanation ?? "").trim();
        if (why.length < 140) {
          errors.push(`${lab.code} step(${step.id}): whyExplanation too short (${why.length} < 140 chars)`);
        } else {
          const a = tokenize(step.body);
          const b = tokenize(why);
          let inter = 0;
          for (const w of a) if (b.has(w)) inter++;
          const union = a.size + b.size - inter;
          const jaccard = union === 0 ? 0 : inter / union;
          if (jaccard >= 0.72) {
            errors.push(`${lab.code} step(${step.id}): whyExplanation too similar to body (Jaccard=${jaccard.toFixed(2)})`);
          }
        }
      }

      // 5. Zero leaked camelCase control keys in user prose (strip #lab= URLs)
      if (leakedControlKeys.length > 0) {
        const userFields: { label: string; text: string }[] = [
          ...lab.controls.map((c) => ({ label: `${lab.code} control(${c.key}).label`, text: c.label })),
          ...(lab.introPages ?? []).flatMap((i) => [
            { label: `${lab.code} intro(${i.id}).body`, text: i.body },
            { label: `${lab.code} intro(${i.id}).callout`, text: i.callout ?? "" }
          ]),
          ...lab.steps.flatMap((s) => [
            { label: `${lab.code} step(${s.id}).body`, text: s.body },
            { label: `${lab.code} step(${s.id}).goal.prompt`, text: s.goal?.prompt ?? "" },
            { label: `${lab.code} step(${s.id}).tryPrompt`, text: s.tryPrompt ?? "" },
            { label: `${lab.code} step(${s.id}).whyExplanation`, text: s.whyExplanation ?? "" }
          ]),
          ...(lab.masteryQuiz ?? []).flatMap((q) => [
            { label: `${lab.code} quiz(${q.id}).question`, text: q.question },
            { label: `${lab.code} quiz(${q.id}).explanation`, text: q.explanation },
            ...q.options.map((o, idx) => ({ label: `${lab.code} quiz(${q.id}).options[${idx}]`, text: o }))
          ])
        ];
        for (const f of userFields) {
          const stripped = f.text.replace(/\(#lab=[a-zA-Z0-9_-]+\)/g, "");
          for (const key of leakedControlKeys) {
            const re = new RegExp(`\\b${key}\\b`);
            if (re.test(stripped)) {
              errors.push(`${f.label}: leaked control key "${key}"`);
            }
          }
        }
      }
    }

    expect(
      errors,
      `Hardened adversarial remediation lint failures (${errors.length}):\n${errors.join("\n")}`
    ).toEqual([]);
  });

  it("enforces Wave 5 prose-depth floors and zero '$' inside backtick spans across all 96 labs", () => {
    const errors: string[] = [];

    for (const lab of ALL_LABS) {
      for (const intro of lab.introPages ?? []) {
        const len = intro.body.trim().length;
        if (len < 345) {
          errors.push(`${lab.code} intro(${intro.id}).body too short (${len} < 345 chars)`);
        }
      }

      for (const step of lab.steps) {
        const stepLen = step.body.trim().length;
        if (stepLen < 345) {
          errors.push(`${lab.code} step(${step.id}).body too short (${stepLen} < 345 chars)`);
        }
        const whyLen = (step.whyExplanation ?? "").trim().length;
        if (whyLen < 160) {
          errors.push(`${lab.code} step(${step.id}).whyExplanation too short (${whyLen} < 160 chars)`);
        }
        for (const bp of step.bridgePages ?? []) {
          const bpLen = bp.body.trim().length;
          if (bpLen < 340) {
            errors.push(`${lab.code} bridge(${bp.id}).body too short (${bpLen} < 340 chars)`);
          }
          if ((bp.kicker ?? "").trim().length === 0) {
            errors.push(`${lab.code} bridge(${bp.id}).kicker is empty`);
          }
        }
      }

      for (const { label, text } of collectLabTexts(lab)) {
        const codeSpans = text.match(/`[^`]+`/g) ?? [];
        for (const span of codeSpans) {
          if (span.includes("$")) {
            errors.push(`${label}: forbidden '$' inside inline backtick span ${span}`);
          }
        }
      }
    }

    expect(
      errors,
      `Wave 5 prose-depth / backtick-$ lint failures (${errors.length}):\n${errors.join("\n")}`
    ).toEqual([]);
  });

  it("enforces 100% per-slide diveDeeper coverage and strict KaTeX across all 96 labs", () => {
    const errors: string[] = [];

    for (const lab of ALL_LABS) {
      const coveredSlideIds = new Set<string>();

      for (const dd of lab.diveDeeper) {
        if (dd.slideId) coveredSlideIds.add(dd.slideId);
        for (const sid of dd.slideIds ?? []) coveredSlideIds.add(sid);

        const md = dd.markdown.trim();
        if (md.length < 180) {
          errors.push(`${lab.code} diveDeeper(${dd.id}).markdown too short (${md.length} < 180 chars)`);
        }
        if (dd.formula) {
          try {
            const html = katex.renderToString(dd.formula, {
              displayMode: true,
              throwOnError: true,
              strict: "ignore"
            });
            if (html.includes("katex-error")) {
              errors.push(`${lab.code} diveDeeper(${dd.id}).formula produced katex-error`);
            }
          } catch (err) {
            errors.push(`${lab.code} diveDeeper(${dd.id}).formula failed KaTeX: ${String(err)}`);
          }
        }
      }

      const requiredSlideIds: { kind: string; id: string }[] = [
        ...(lab.introPages ?? []).map((p) => ({ kind: "intro", id: p.id })),
        ...lab.steps.flatMap((s) => [
          ...(s.bridgePages ?? []).map((bp) => ({ kind: "bridge", id: bp.id })),
          { kind: "step", id: s.id }
        ])
      ];

      for (const s of requiredSlideIds) {
        if (!coveredSlideIds.has(s.id)) {
          errors.push(`${lab.code} missing diveDeeper entry mapped via slideId/slideIds for ${s.kind}(${s.id})`);
        }
      }
    }

    expect(
      errors,
      `Per-slide diveDeeper coverage failures (${errors.length}):\n${errors.join("\n")}`
    ).toEqual([]);
  });

  it("forbids spoiler slider-threshold recipes in tryPrompt and goal.prompt across all 96 labs", () => {
    const SPOILER_RE =
      /\b(set|adjust|slide|drag|move|raise|lower|increase|decrease|push|pull|turn|dial|reduce)\b[^.!?\n]{0,55}(>=|<=|\\ge\b|\\le\b|\\geq\b|\\leq\b|[<>]\s*-?\d|\bto at least\s+-?\d|\bto at most\s+-?\d|\bbelow\s+-?\d|\babove\s+-?\d|=\s*-?\d+\.\d+)/i;
    const errors: string[] = [];

    for (const lab of ALL_LABS) {
      for (const step of lab.steps) {
        for (const [field, text] of [
          ["tryPrompt", step.tryPrompt ?? ""],
          ["goal.prompt", step.goal?.prompt ?? ""]
        ] as const) {
          const match = text.match(SPOILER_RE);
          if (match) {
            errors.push(`${lab.code} step(${step.id}).${field} spoils answer: "${match[0]}"`);
          }
        }
      }
    }

    expect(
      errors,
      `Non-spoiling exercise prompt failures (${errors.length}):\n${errors.join("\n")}`
    ).toEqual([]);
  });

  it("enforces Socratic goal.hint questions, non-spoiling quiz hints, and zero UI-rescaling meta-leakage across all 96 labs", () => {
    const SPOILER_RE =
      /\b(set|adjust|slide|drag|move|raise|lower|increase|decrease|push|pull|turn|dial|reduce)\b[^.!?\n]{0,55}(>=|<=|\\ge\b|\\le\b|\\geq\b|\\leq\b|[<>]\s*-?\d|\bto at least\s+-?\d|\bto at most\s+-?\d|\bbelow\s+-?\d|\babove\s+-?\d|=\s*-?\d+\.\d+)/i;
    const ANSWER_GIVEAWAY_RE =
      /\b(correct (answer|option|choice) is|choose option [a-d1-4]|pick the (first|second|third|fourth) option)\b/i;
    const UI_LEAK_RE =
      /\by-axis[^.!?\n]{0,45}\b(rescal|zoom|ticks respond)|\bpixel height[^.!?\n]{0,35}\bon (your )?screen/i;
    const errors: string[] = [];

    for (const lab of ALL_LABS) {
      for (const step of lab.steps) {
        if (step.goal) {
          const hint = (step.goal.hint ?? "").trim();
          if (hint.length < 20) {
            errors.push(`${lab.code} step(${step.id}).goal.hint missing or < 20 chars`);
          } else if (!hint.includes("?")) {
            errors.push(`${lab.code} step(${step.id}).goal.hint must be a Socratic question containing "?": "${hint}"`);
          }
          const spoiler = hint.match(SPOILER_RE);
          if (spoiler) {
            errors.push(`${lab.code} step(${step.id}).goal.hint spoils slider threshold: "${spoiler[0]}"`);
          }
        }
        if (step.microCheck) {
          const qHint = (step.microCheck.hint ?? "").trim();
          if (qHint.length < 20) {
            errors.push(`${lab.code} step(${step.id}).microCheck.hint missing or < 20 chars`);
          } else if (ANSWER_GIVEAWAY_RE.test(qHint)) {
            errors.push(`${lab.code} step(${step.id}).microCheck.hint gives away option: "${qHint}"`);
          }
        }
      }

      for (const q of lab.masteryQuiz ?? []) {
        const qHint = (q.hint ?? "").trim();
        if (qHint.length < 20) {
          errors.push(`${lab.code} masteryQuiz(${q.id}).hint missing or < 20 chars`);
        } else if (ANSWER_GIVEAWAY_RE.test(qHint)) {
          errors.push(`${lab.code} masteryQuiz(${q.id}).hint gives away option: "${qHint}"`);
        }
      }

      for (const { label, text } of collectLabTexts(lab)) {
        const leak = text.match(UI_LEAK_RE);
        if (leak) {
          errors.push(`${label} leaks UI axis/pixel meta-commentary: "${leak[0]}"`);
        }
      }
      for (const dd of lab.diveDeeper) {
        const leak = dd.markdown.match(UI_LEAK_RE);
        if (leak) {
          errors.push(`${lab.code} diveDeeper(${dd.id}) leaks UI axis/pixel meta-commentary: "${leak[0]}"`);
        }
      }
    }

    expect(
      errors,
      `Socratic hint / zero-UI-leakage failures (${errors.length}):\n${errors.join("\n")}`
    ).toEqual([]);
  });
});
