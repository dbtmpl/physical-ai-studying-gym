import type { DiveDeeperItem, LabDefinition, LabIntroPage, LabStep } from "../types/lab";

export type LessonPage<S = any> =
  | {
      kind: "intro";
      id: string;
      intro: LabIntroPage;
      stepIndex: number;
    }
  | {
      kind: "manipulate";
      id: string;
      step: LabStep<S>;
      stepIndex: number;
    }
  | {
      kind: "quiz";
      id: string;
      step: LabStep<S>;
      stepIndex: number;
      preserveSimFromPrev: boolean;
    };

export function buildLessonPages<S = any>(lab: LabDefinition<S>): LessonPage<S>[] {
  const pages: LessonPage<S>[] = [];

  for (const intro of lab.introPages ?? []) {
    pages.push({
      kind: "intro",
      id: intro.id,
      intro,
      stepIndex: 0
    });
  }

  lab.steps.forEach((step, sIdx) => {
    for (const bridge of step.bridgePages ?? []) {
      pages.push({
        kind: "intro",
        id: bridge.id,
        intro: {
          ...bridge,
          kicker: bridge.kicker ?? "Concept Bridge",
          presetPatch: bridge.presetPatch ?? step.presetPatch,
          visibleLayers: bridge.visibleLayers ?? step.visibleLayers,
          canvasStage: bridge.canvasStage ?? step.canvasStage,
          hudIndices: bridge.hudIndices ?? step.hudIndices,
          camera: bridge.camera ?? step.camera,
          autoPlay: bridge.autoPlay ?? false
        },
        stepIndex: sIdx
      });
    }

    const hasManipulate = Boolean(step.goal || step.simChallenge);
    const hasQuiz = Boolean(step.microCheck);

    if (hasManipulate) {
      pages.push({
        kind: "manipulate",
        id: step.id,
        step,
        stepIndex: sIdx
      });
    }

    if (hasQuiz) {
      pages.push({
        kind: "quiz",
        id: hasManipulate ? `${step.id}__quiz` : step.id,
        step,
        stepIndex: sIdx,
        preserveSimFromPrev: hasManipulate
      });
    }

    if (!hasManipulate && !hasQuiz) {
      pages.push({
        kind: "intro",
        id: step.id,
        intro: {
          id: step.id,
          kicker: "Concept Overview",
          title: step.title,
          body: step.body,
          callout: step.takeaway ?? step.tryPrompt,
          presetPatch: step.presetPatch,
          visibleLayers: step.visibleLayers,
          canvasStage: step.canvasStage,
          focusHandles: step.focusHandles,
          hudIndices: step.hudIndices,
          autoPlay: step.autoPlay,
          camera: step.camera
        },
        stepIndex: sIdx
      });
    }
  });

  const lastStepIndex = Math.max(0, lab.steps.length - 1);
  for (const q of lab.masteryQuiz ?? []) {
    const synthesizedStep: LabStep<S> = {
      id: q.id,
      title: q.title,
      body: q.question,
      tryPrompt: q.question,
      presetPatch: q.presetPatch,
      visibleLayers: q.visibleLayers,
      canvasStage: q.canvasStage,
      focusHandles: q.focusHandles ?? [],
      hudIndices: q.hudIndices,
      autoPlay: q.autoPlay,
      camera: q.camera,
      whyExplanation: q.explanation,
      takeaway: q.explanation,
      microCheck: {
        question: q.question,
        options: q.options,
        correctIndex: q.correctIndex,
        hint: q.hint,
        explanation: q.explanation
      }
    };
    pages.push({
      kind: "quiz",
      id: q.id,
      step: synthesizedStep,
      stepIndex: lastStepIndex,
      preserveSimFromPrev: !q.presetPatch
    });
  }

  return pages;
}

export function getLessonPageIds<S = any>(lab: LabDefinition<S>): string[] {
  return buildLessonPages(lab).map((p) => p.id);
}

export interface ResolvedSlideDeepDives {
  activeDives: DiveDeeperItem[];
  otherDives: DiveDeeperItem[];
  activeSlideLabel: string;
  slideBadgeByDiveId: Record<string, string>;
}

function getDiveTargetIds(item: DiveDeeperItem): string[] {
  const ids: string[] = [];
  if (item.slideId) ids.push(item.slideId);
  if (item.slideIds) {
    for (const id of item.slideIds) {
      if (!ids.includes(id)) ids.push(id);
    }
  }
  return ids;
}

function getCandidatePageIds<S = any>(page: LessonPage<S>): string[] {
  if (page.kind === "intro") return [page.id];
  if (page.kind === "manipulate") {
    return page.id === page.step.id ? [page.id] : [page.id, page.step.id];
  }
  const base = page.id.replace(/__quiz$/, "");
  const out = [page.id];
  if (!out.includes(base)) out.push(base);
  if (!out.includes(page.step.id)) out.push(page.step.id);
  return out;
}

export function resolveSlideDeepDives<S = any>(
  lab: LabDefinition<S>,
  activePage: LessonPage<S> | null,
  pageIndex?: number
): ResolvedSlideDeepDives {
  const pages = buildLessonPages(lab);
  const slideNumberByTargetId = new Map<string, number>();

  pages.forEach((p, idx) => {
    const slideNum = idx + 1;
    if (!slideNumberByTargetId.has(p.id)) {
      slideNumberByTargetId.set(p.id, slideNum);
    }
    if (p.kind === "manipulate" && !slideNumberByTargetId.has(p.step.id)) {
      slideNumberByTargetId.set(p.step.id, slideNum);
    }
  });

  const slideBadgeByDiveId: Record<string, string> = {};
  for (const item of lab.diveDeeper) {
    const nums: number[] = [];
    for (const tid of getDiveTargetIds(item)) {
      const n = slideNumberByTargetId.get(tid);
      if (n !== undefined && !nums.includes(n)) nums.push(n);
    }
    nums.sort((a, b) => a - b);
    if (nums.length === 1) {
      slideBadgeByDiveId[item.id] = `Slide ${nums[0]}`;
    } else if (nums.length > 1) {
      slideBadgeByDiveId[item.id] = `Slides ${nums.join(", ")}`;
    }
  }

  let activeSlideLabel = "";
  if (activePage) {
    const resolvedIdx =
      pageIndex !== undefined && pageIndex >= 0 && pageIndex < pages.length
        ? pageIndex
        : pages.findIndex((p) => p.id === activePage.id);
    const numPrefix = resolvedIdx >= 0 ? `Slide ${resolvedIdx + 1}` : "Current Slide";
    const title =
      activePage.kind === "intro" ? activePage.intro.title : activePage.step.title;
    activeSlideLabel = `${numPrefix}: ${title}`;
  }

  if (!activePage) {
    return {
      activeDives: [],
      otherDives: lab.diveDeeper,
      activeSlideLabel,
      slideBadgeByDiveId
    };
  }

  const candidateIds = new Set(getCandidatePageIds(activePage));
  const activeDives: DiveDeeperItem[] = [];
  const otherDives: DiveDeeperItem[] = [];

  for (const item of lab.diveDeeper) {
    const targetIds = getDiveTargetIds(item);
    if (targetIds.some((tid) => candidateIds.has(tid))) {
      activeDives.push(item);
    } else {
      otherDives.push(item);
    }
  }

  return {
    activeDives,
    otherDives,
    activeSlideLabel,
    slideBadgeByDiveId
  };
}
