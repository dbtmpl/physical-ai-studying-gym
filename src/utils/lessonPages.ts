import type { LabDefinition, LabIntroPage, LabStep } from "../types/lab";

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
