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

  return pages;
}

export function getLessonPageIds<S = any>(lab: LabDefinition<S>): string[] {
  return buildLessonPages(lab).map((p) => p.id);
}
