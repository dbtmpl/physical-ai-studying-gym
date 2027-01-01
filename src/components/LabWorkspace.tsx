import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { CITATIONS } from "../data/citations";
import { getOrderedAllLabs } from "../data/curriculum";
import { SECTION_BY_ID } from "../data/pillars";
import type {
  ControlDef,
  HudInsets,
  HudMetric,
  LabDefinition,
  LabParams,
  LabProgress,
  WorkspaceMode
} from "../types/lab";
import {
  buildLessonPages,
  resolveSlideDeepDives,
  type LessonPage
} from "../utils/lessonPages";
import { DraftingCanvas, type ZoomControlApi } from "./DraftingCanvas";
import { FormulaBlock, Rich } from "./Rich";
import { ThemeToggle, getPillarAccent, type ThemeMode } from "./ThemeToggle";
import {
  adaptSurfaceOrStrokeForDark,
  adaptTextFillForDark,
  hudTextToneColor,
  toneColor
} from "./canvasPrimitives";

export interface LabWorkspaceProps {
  lab: LabDefinition;
  allLabs: LabDefinition[];
  onSelectLab: (slug: string) => void;
  onBackToMap: () => void;
  initialProgress?: LabProgress;
  onProgressChange?: (slug: string, progress: LabProgress) => void;
  requestedSlideId?: string | null;
  onSlideChange?: (slug: string, slideId: string, replace?: boolean) => void;
  theme: ThemeMode;
  onToggleTheme: () => void;
}

const INSPECTOR_COLOR_TOKEN_RE = /#[0-9a-fA-F]{3,8}\b|rgba?\([^)]+\)/g;
const INSPECTOR_BORDER_KEYS = new Set([
  "border",
  "borderTop",
  "borderBottom",
  "borderLeft",
  "borderRight",
  "borderColor",
  "borderTopColor",
  "borderBottomColor",
  "borderLeftColor",
  "borderRightColor"
]);

function adaptBorderShorthandForDark(val: string): string {
  return val.replace(INSPECTOR_COLOR_TOKEN_RE, (tok) =>
    adaptSurfaceOrStrokeForDark(tok)
  );
}

function adaptInspectorNodeForDark(node: React.ReactNode): React.ReactNode {
  if (Array.isArray(node)) {
    return node.map((child, idx) => {
      const adapted = adaptInspectorNodeForDark(child);
      if (React.isValidElement(adapted) && adapted.key === null) {
        return React.cloneElement(adapted, { key: idx });
      }
      return adapted;
    });
  }
  if (!React.isValidElement(node)) return node;

  const props = node.props as Record<string, unknown>;
  const isTextTag = node.type === "text" || node.type === "tspan";
  const nextProps: Record<string, unknown> = {};
  let propsChanged = false;

  if (props.style && typeof props.style === "object") {
    const style = props.style as Record<string, unknown>;
    const nextStyle: Record<string, unknown> = { ...style };
    let styleChanged = false;
    for (const [k, v] of Object.entries(style)) {
      if (typeof v !== "string") continue;
      let mapped = v;
      if (k === "background" || k === "backgroundColor") {
        mapped = adaptBorderShorthandForDark(v);
      } else if (k === "color") {
        mapped = adaptTextFillForDark(v);
      } else if (INSPECTOR_BORDER_KEYS.has(k)) {
        mapped = adaptBorderShorthandForDark(v);
      }
      if (mapped !== v) {
        nextStyle[k] = mapped;
        styleChanged = true;
      }
    }
    if (styleChanged) {
      nextProps.style = nextStyle;
      propsChanged = true;
    }
  }

  if (typeof props.fill === "string") {
    const mappedFill = isTextTag
      ? adaptTextFillForDark(props.fill)
      : adaptSurfaceOrStrokeForDark(props.fill);
    if (mappedFill !== props.fill) {
      nextProps.fill = mappedFill;
      propsChanged = true;
    }
  }

  if (typeof props.stroke === "string") {
    const mappedStroke = adaptSurfaceOrStrokeForDark(props.stroke);
    if (mappedStroke !== props.stroke) {
      nextProps.stroke = mappedStroke;
      propsChanged = true;
    }
  }

  const rawChildren = props.children as React.ReactNode;
  if (rawChildren !== undefined) {
    const nextChildren = React.Children.map(rawChildren, adaptInspectorNodeForDark);
    return React.cloneElement(node, propsChanged ? nextProps : undefined, nextChildren);
  }

  return propsChanged ? React.cloneElement(node, nextProps) : node;
}

const CATEGORY_LABEL: Record<string, string> = {
  theory: "Theory",
  architecture: "Architecture",
  systems: "Systems & Citations"
};

function clampIdx(idx: number | undefined, total: number): number {
  if (total <= 0) return 0;
  return Math.max(0, Math.min(total - 1, idx ?? 0));
}

function getPagePatch(page: LessonPage | undefined): Record<string, number | string | boolean> {
  if (!page) return {};
  return page.kind === "intro" ? page.intro.presetPatch ?? {} : page.step.presetPatch ?? {};
}

function getPageAutoPlayWanted(
  page: LessonPage | undefined,
  mode: WorkspaceMode,
  hasAnimatedSim: boolean
): boolean {
  if (!hasAnimatedSim) return false;
  if (mode === "sandbox") return true;
  if (!page) return false;
  if (page.kind === "intro") return page.intro.autoPlay !== false;
  return page.step.usesClock !== false;
}

const ResetArrowIcon: React.FC = () => (
  <svg
    width="15"
    height="15"
    viewBox="0 0 24 24"
    fill="none"
    stroke="currentColor"
    strokeWidth="2.2"
    strokeLinecap="round"
    strokeLinejoin="round"
    aria-hidden="true"
  >
    <path d="M3 12a9 9 0 1 0 3-6.7L3 8" />
    <path d="M3 3v5h5" />
  </svg>
);

export const LabWorkspace: React.FC<LabWorkspaceProps> = ({
  lab,
  allLabs,
  onSelectLab,
  onBackToMap,
  initialProgress,
  onProgressChange,
  requestedSlideId,
  onSlideChange,
  theme,
  onToggleTheme
}) => {
  const initialProgressRef = useRef(initialProgress);
  initialProgressRef.current = initialProgress;

  const onProgressChangeRef = useRef(onProgressChange);
  onProgressChangeRef.current = onProgressChange;

  const onSlideChangeRef = useRef(onSlideChange);
  onSlideChangeRef.current = onSlideChange;

  const lessonPages = useMemo(() => buildLessonPages(lab), [lab]);
  const quizPages = useMemo(
    () => lessonPages.filter((p) => p.kind === "quiz"),
    [lessonPages]
  );
  const hasAnimatedSim = lab.hasTransport !== false && Boolean(lab.stepSim);

  const requestedIdx = requestedSlideId
    ? lessonPages.findIndex((p) => p.id === requestedSlideId)
    : -1;
  const initPageIdx =
    requestedIdx >= 0
      ? requestedIdx
      : clampIdx(initialProgress?.currentStepIndex, lessonPages.length);
  const initMode: WorkspaceMode = initialProgress?.mode ?? "guided";
  const initPage = lessonPages[initPageIdx];

  const [mode, setMode] = useState<WorkspaceMode>(initMode);
  const [pageIndex, setPageIndex] = useState(initPageIdx);
  const [params, setParams] = useState<LabParams>(() => ({
    ...lab.defaultParams,
    ...getPagePatch(initPage)
  }));
  const [manualPause, setManualPause] = useState(false);
  const [playing, setPlaying] = useState(() =>
    getPageAutoPlayWanted(initPage, initMode, hasAnimatedSim)
  );
  const [rightOpen, setRightOpen] = useState(initMode === "sandbox");
  const [rightTab, setRightTab] = useState<"params" | "inspector">("params");
  const [deepDiveOpen, setDeepDiveOpen] = useState(false);
  const [whyOpen, setWhyOpen] = useState(false);
  const [promptCollapsed, setPromptCollapsed] = useState(false);
  const [sandboxSheetSnap, setSandboxSheetSnap] = useState<
    "collapsed" | "peek" | "full"
  >("peek");
  const [viewport, setViewport] = useState(() => ({
    w: typeof window !== "undefined" ? window.innerWidth : 1440,
    h: typeof window !== "undefined" ? window.innerHeight : 900
  }));
  const [zoomPct, setZoomPct] = useState(100);
  const [zoomOverridden, setZoomOverridden] = useState(false);
  const zoomControlRef = useRef<ZoomControlApi | null>(null);
  const workspaceRef = useRef<HTMLDivElement | null>(null);
  const topbarRef = useRef<HTMLElement | null>(null);
  const topStackRef = useRef<HTMLDivElement | null>(null);
  const promptCardRef = useRef<HTMLElement | null>(null);
  const hudRef = useRef<HTMLDivElement | null>(null);
  const dockMeasureRef = useRef<HTMLDivElement | null>(null);
  const rightAsideRef = useRef<HTMLElement | null>(null);
  const deepDiveContentRef = useRef<HTMLDivElement | null>(null);
  const [hudInsets, setHudInsets] = useState<HudInsets | undefined>(undefined);

  const [visitedStepIds, setVisitedStepIds] = useState<string[]>(() => {
    const base = initialProgress?.visitedStepIds ?? [];
    if (initPage && !base.includes(initPage.id)) return [...base, initPage.id];
    return base;
  });
  const [completedStepIds, setCompletedStepIds] = useState<string[]>(
    () => initialProgress?.completedStepIds ?? []
  );

  // Per-page interaction & Check state
  const [interactedOnPage, setInteractedOnPage] = useState(false);
  const [checkedPassed, setCheckedPassed] = useState<Record<string, boolean>>({});
  const [checkRetryMsg, setCheckRetryMsg] = useState<Record<string, string>>({});
  const [showChallengeHint, setShowChallengeHint] = useState(false);
  const [draftChoices, setDraftChoices] = useState<Record<string, number>>({});
  const [wrongChoices, setWrongChoices] = useState<Record<string, number[]>>({});
  const [mcAttempts, setMcAttempts] = useState<Record<string, number>>({});
  const [mcResolved, setMcResolved] = useState<
    Record<string, "correct" | "revealed">
  >({});
  const [showMcHint, setShowMcHint] = useState<Record<string, boolean>>({});
  const [, setRenderTick] = useState(0);

  const simRef = useRef<any>(null);
  const timeRef = useRef<number>(0);

  // Synchronous initial simulation setup on first render or slug change
  const activeSlugRef = useRef<string>("");
  if (activeSlugRef.current !== lab.slug) {
    activeSlugRef.current = lab.slug;
    const prog = initialProgressRef.current;
    const pIdx = clampIdx(prog?.currentStepIndex, lessonPages.length);
    const p = lessonPages[pIdx];
    const initP = {
      ...lab.defaultParams,
      ...getPagePatch(p)
    };
    simRef.current = lab.initSim(initP);
    timeRef.current = 0;
  }

  // Re-initialize whenever the active lab changes without remounting
  const mountedSlugRef = useRef<string>(lab.slug);
  useEffect(() => {
    if (mountedSlugRef.current === lab.slug) return;
    mountedSlugRef.current = lab.slug;

    const prog = initialProgressRef.current;
    const nextMode: WorkspaceMode = prog?.mode ?? "guided";
    const nextPages = buildLessonPages(lab);
    const nextIdx = clampIdx(prog?.currentStepIndex, nextPages.length);
    const nextPage = nextPages[nextIdx];
    const initP: LabParams = {
      ...lab.defaultParams,
      ...getPagePatch(nextPage)
    };

    setMode(nextMode);
    setPageIndex(nextIdx);
    setParams(initP);
    setRightOpen(nextMode === "sandbox");
    setRightTab("params");
    setDeepDiveOpen(false);
    setWhyOpen(false);
    setPromptCollapsed(false);
    setSandboxSheetSnap("peek");
    setManualPause(false);
    setPlaying(
      getPageAutoPlayWanted(
        nextPage,
        nextMode,
        lab.hasTransport !== false && Boolean(lab.stepSim)
      )
    );

    const vBase = prog?.visitedStepIds ?? [];
    setVisitedStepIds(
      nextPage && !vBase.includes(nextPage.id) ? [...vBase, nextPage.id] : vBase
    );
    setCompletedStepIds(prog?.completedStepIds ?? []);

    setInteractedOnPage(false);
    setCheckedPassed({});
    setCheckRetryMsg({});
    setShowChallengeHint(false);
    setDraftChoices({});
    setWrongChoices({});
    setMcAttempts({});
    setMcResolved({});
    setShowMcHint({});

    simRef.current = lab.initSim(initP);
    timeRef.current = 0;
    setRenderTick((t) => t + 1);
  }, [lab]);

  const bump = useCallback(() => {
    setRenderTick((t) => t + 1);
  }, []);

  const markPageCompleted = useCallback((pageId: string) => {
    setCompletedStepIds((prev) =>
      prev.includes(pageId) ? prev : [...prev, pageId]
    );
  }, []);

  const activePage = lessonPages[pageIndex] ?? lessonPages[0];
  const activeStep =
    activePage && activePage.kind !== "intro"
      ? activePage.step
      : lab.steps[0];
  const activeStepIndex = activePage?.stepIndex ?? 0;

  useEffect(() => {
    if (deepDiveOpen) {
      deepDiveContentRef.current?.scrollTo({ top: 0 });
    }
  }, [deepDiveOpen, activePage?.id]);

  // Smart auto-pause when reading Why? popover or Deep Dive drawer
  const autoPlayWanted = useMemo(
    () => getPageAutoPlayWanted(activePage, mode, hasAnimatedSim),
    [activePage, mode, hasAnimatedSim]
  );

  useEffect(() => {
    if (!hasAnimatedSim) {
      setPlaying(false);
      return;
    }
    if (whyOpen || deepDiveOpen) {
      setPlaying(false);
      return;
    }
    setPlaying(autoPlayWanted && !manualPause);
  }, [hasAnimatedSim, whyOpen, deepDiveOpen, autoPlayWanted, manualPause]);

  // Throttled ~15fps UI sync during active animation playback
  useEffect(() => {
    if (!playing || !hasAnimatedSim) return;
    const id = window.setInterval(() => {
      setRenderTick((t) => t + 1);
    }, 66);
    return () => window.clearInterval(id);
  }, [playing, hasAnimatedSim]);

  // Persist progress upstream
  const lessonCompleted = useMemo(
    () =>
      lessonPages.length > 0 &&
      lessonPages.every((p) => completedStepIds.includes(p.id)),
    [lessonPages, completedStepIds]
  );

  const lastProgressJsonRef = useRef<string>("");
  useEffect(() => {
    const payload: LabProgress = {
      mode,
      currentStepIndex: pageIndex,
      visitedStepIds,
      completedStepIds,
      lessonCompleted
    };
    const json = JSON.stringify(payload);
    if (json !== lastProgressJsonRef.current) {
      lastProgressJsonRef.current = json;
      onProgressChangeRef.current?.(lab.slug, payload);
    }
  }, [
    lab.slug,
    mode,
    pageIndex,
    visitedStepIds,
    completedStepIds,
    lessonCompleted
  ]);

  const handlePointerAction = useCallback(() => {
    setInteractedOnPage(true);
    if (activePage) {
      setCheckRetryMsg((prev) => {
        if (!(activePage.id in prev)) return prev;
        const copy = { ...prev };
        delete copy[activePage.id];
        return copy;
      });
    }
    setRenderTick((t) => t + 1);
  }, [activePage]);

  const setParam = useCallback(
    (key: string, value: number | string | boolean) => {
      setInteractedOnPage(true);
      setParams((prev) => ({ ...prev, [key]: value }));
      if (activePage) {
        setCheckRetryMsg((prev) => {
          if (!(activePage.id in prev)) return prev;
          const copy = { ...prev };
          delete copy[activePage.id];
          return copy;
        });
      }
      setRenderTick((t) => t + 1);
    },
    [activePage]
  );

  const applyPreset = useCallback(
    (presetParams: Record<string, number | string | boolean>) => {
      const next = { ...lab.defaultParams, ...presetParams };
      setInteractedOnPage(true);
      setParams(next);
      if (lab.resetSim) {
        lab.resetSim(simRef.current, next);
      } else {
        simRef.current = lab.initSim(next);
      }
      timeRef.current = 0;
      setRenderTick((t) => t + 1);
    },
    [lab]
  );

  const goToPage = useCallback(
    (idx: number, opts?: { skipUrlSync?: boolean; replaceUrl?: boolean }) => {
      const clamped = clampIdx(idx, lessonPages.length);
      const targetPage = lessonPages[clamped];
      if (!targetPage) return;

      const preserveSim =
        targetPage.kind === "quiz" && targetPage.preserveSimFromPrev;

      setPageIndex(clamped);
      if (!opts?.skipUrlSync) {
        onSlideChangeRef.current?.(
          lab.slug,
          targetPage.id,
          Boolean(opts?.replaceUrl)
        );
      }
      setDeepDiveOpen(false);
      setWhyOpen(false);
      setPromptCollapsed(false);
      setShowChallengeHint(false);
      setManualPause(false);
      setInteractedOnPage(false);

      if (!preserveSim) {
        const nextParams: LabParams = {
          ...lab.defaultParams,
          ...getPagePatch(targetPage)
        };
        setParams(nextParams);

        const shouldReset =
          targetPage.kind === "intro" ||
          targetPage.step.resetSimOnEnter !== false;
        if (shouldReset) {
          if (lab.resetSim) {
            lab.resetSim(simRef.current, nextParams);
          } else {
            simRef.current = lab.initSim(nextParams);
          }
          timeRef.current = 0;
        }
      }

      setCheckRetryMsg((prev) => {
        const copy = { ...prev };
        delete copy[targetPage.id];
        return copy;
      });
      setVisitedStepIds((prev) =>
        prev.includes(targetPage.id) ? prev : [...prev, targetPage.id]
      );
      workspaceRef.current?.scrollTo?.({ top: 0, behavior: "auto" });

      bump();
    },
    [lab, lessonPages, bump]
  );

  // Sync the active slide into the URL on initial mount (replaceState)
  useEffect(() => {
    const initial = lessonPages[initPageIdx];
    if (initial) {
      onSlideChangeRef.current?.(lab.slug, initial.id, true);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [lab.slug]);

  // Respond to browser Back/Forward or direct URL slide changes
  useEffect(() => {
    if (!requestedSlideId) return;
    const idx = lessonPages.findIndex((p) => p.id === requestedSlideId);
    if (idx >= 0 && idx !== pageIndex) {
      goToPage(idx, { skipUrlSync: true });
    }
  }, [requestedSlideId, lessonPages, pageIndex, goToPage]);

  const handleContinue = useCallback(() => {
    if (activePage?.kind === "intro") {
      markPageCompleted(activePage.id);
    }
    if (pageIndex < lessonPages.length - 1) {
      goToPage(pageIndex + 1);
    }
  }, [activePage, markPageCompleted, pageIndex, lessonPages.length, goToPage]);

  const switchMode = useCallback(
    (nextMode: WorkspaceMode) => {
      setMode(nextMode);
      setManualPause(false);
      setWhyOpen(false);
      if (nextMode === "guided") {
        setRightOpen(false);
      } else {
        setDeepDiveOpen(false);
        setRightOpen(true);
        setSandboxSheetSnap("peek");
        setRightTab("params");
      }
    },
    []
  );

  const handleReset = useCallback(() => {
    timeRef.current = 0;
    if (lab.resetSim) {
      lab.resetSim(simRef.current, params);
    } else {
      simRef.current = lab.initSim(params);
    }
    zoomControlRef.current?.resetZoom();
    bump();
  }, [lab, params, bump]);

  const handleZoomChange = useCallback((pct: number, overridden: boolean) => {
    setZoomPct(pct);
    setZoomOverridden(overridden);
  }, []);

  const handleTogglePlay = useCallback(() => {
    if (!hasAnimatedSim) return;
    setPlaying((prev) => {
      const next = !prev;
      setManualPause(!next);
      return next;
    });
  }, [hasAnimatedSim]);

  const orderedAllLabs = useMemo(() => getOrderedAllLabs(allLabs), [allLabs]);
  const currentLabIdx = useMemo(
    () => orderedAllLabs.findIndex((l) => l.slug === lab.slug),
    [orderedAllLabs, lab.slug]
  );
  const nextLab =
    currentLabIdx >= 0 && currentLabIdx < orderedAllLabs.length - 1
      ? orderedAllLabs[currentLabIdx + 1]
      : null;

  const section = SECTION_BY_ID[lab.pillarId];
  const hudMetrics = lab.getHud(
    simRef.current,
    params,
    activeStepIndex,
    timeRef.current
  );
  const Inspector = lab.Inspector;

  const activeHudIndices =
    activePage?.kind === "intro"
      ? activePage.intro.hudIndices
      : activePage?.step.hudIndices;

  const displayedHud = useMemo(() => {
    if (mode === "sandbox") {
      return hudMetrics.slice(0, 6);
    }
    if (activePage?.kind === "intro") {
      if (!activeHudIndices || activeHudIndices.length === 0) return [];
      return activeHudIndices
        .map((idx) => hudMetrics[idx])
        .filter((m): m is HudMetric => Boolean(m))
        .slice(0, 3);
    }
    if (activeHudIndices && activeHudIndices.length > 0) {
      return activeHudIndices
        .map((idx) => hudMetrics[idx])
        .filter((m): m is HudMetric => Boolean(m))
        .slice(0, 3);
    }
    return hudMetrics.slice(0, 3);
  }, [mode, activePage, hudMetrics, activeHudIndices]);

  const activePresetId = useMemo(() => {
    for (const p of lab.presets) {
      const keys = Object.keys(p.params);
      if (keys.every((k) => params[k] === p.params[k])) return p.id;
    }
    return null;
  }, [lab.presets, params]);

  const guidedControls = useMemo(() => {
    if (mode !== "guided" || !activePage || activePage.kind !== "manipulate") {
      return [];
    }
    const step = activePage.step;
    const keys =
      step.visibleControls !== undefined
        ? step.visibleControls
        : Object.keys(step.presetPatch ?? {}).slice(0, 3);
    const byKey = new Map(lab.controls.map((c) => [c.key, c]));
    return keys
      .map((k) => byKey.get(k))
      .filter((c): c is ControlDef => Boolean(c))
      .filter((c) => c.visibleWhen?.(params) !== false);
  }, [mode, activePage, lab.controls, params]);

  const sandboxControls = useMemo(
    () => lab.controls.filter((c) => c.visibleWhen?.(params) !== false),
    [lab.controls, params]
  );

  const renderControl = (ctrl: ControlDef) => {
    if (ctrl.kind === "slider") {
      const raw = Number(
        params[ctrl.key] ?? lab.defaultParams[ctrl.key] ?? ctrl.min
      );
      const display = ctrl.format
        ? ctrl.format(raw)
        : Number.isInteger(ctrl.step)
        ? String(Math.round(raw))
        : raw.toFixed(2);
      return (
        <label key={ctrl.key} className="pe-slider">
          <span className="pe-slider-row">
            <span>{ctrl.label}</span>
            <b>
              {display}
              {ctrl.unit ? ` ${ctrl.unit}` : ""}
            </b>
          </span>
          <input
            type="range"
            min={ctrl.min}
            max={ctrl.max}
            step={ctrl.step}
            value={raw}
            onChange={(e) => setParam(ctrl.key, Number(e.target.value))}
          />
        </label>
      );
    }

    if (ctrl.kind === "toggle") {
      const val = Boolean(params[ctrl.key] ?? lab.defaultParams[ctrl.key]);
      return (
        <div key={ctrl.key} className="pe-toggle-row">
          <span>{ctrl.label}</span>
          <button
            type="button"
            role="switch"
            aria-checked={val}
            className={`pe-toggle-btn ${val ? "on" : ""}`}
            onClick={() => setParam(ctrl.key, !val)}
          >
            {val ? ctrl.onLabel ?? "On" : ctrl.offLabel ?? "Off"}
          </button>
        </div>
      );
    }

    const currentVal = String(
      params[ctrl.key] ?? lab.defaultParams[ctrl.key] ?? ""
    );
    return (
      <div key={ctrl.key} className="pe-choice">
        <span className="pe-choice-label">{ctrl.label}</span>
        <div className="pe-seg">
          {ctrl.options.map((opt) => (
            <button
              key={opt.value}
              type="button"
              aria-pressed={currentVal === opt.value}
              className={currentVal === opt.value ? "on" : ""}
              onClick={() => setParam(ctrl.key, opt.value)}
            >
              {opt.label}
            </button>
          ))}
        </div>
      </div>
    );
  };

  // Current page staging props for DraftingCanvas
  const pageVisibleLayers =
    activePage?.kind === "intro"
      ? activePage.intro.visibleLayers
      : activePage?.step.visibleLayers;
  const pageCanvasStage =
    activePage?.kind === "intro"
      ? activePage.intro.canvasStage
      : activePage?.step.canvasStage;
  const pageFocusHandles =
    activePage?.kind === "intro"
      ? activePage.intro.focusHandles ?? []
      : activePage?.kind === "manipulate"
      ? activePage.step.focusHandles
      : [];
  const pageCamera =
    activePage?.kind === "intro"
      ? activePage.intro.camera
      : activePage?.step.camera;

  const isManipulatePage = activePage?.kind === "manipulate";
  const isQuizPage = activePage?.kind === "quiz";
  const isIntroPage = activePage?.kind === "intro";

  const activeGoal = isManipulatePage ? activePage.step.goal : undefined;
  const activeChallenge = isManipulatePage
    ? activePage.step.simChallenge
    : undefined;
  const activeManipulateHint = activeChallenge?.hint ?? activeGoal?.hint;
  const activeMc = isQuizPage ? activePage.step.microCheck : undefined;
  const resolvedDives = useMemo(
    () =>
      resolveSlideDeepDives(
        lab,
        mode === "guided" ? activePage : null,
        pageIndex
      ),
    [lab, mode, activePage, pageIndex]
  );

  const rawTargetMet = Boolean(
    activeGoal?.check(simRef.current, params) ||
      activeChallenge?.check(simRef.current, params)
  );

  const isManipulateSolved = Boolean(
    isManipulatePage && checkedPassed[activePage.id]
  );
  const mcState = isQuizPage ? mcResolved[activePage.id] : undefined;
  const isQuizSolved = mcState !== undefined;
  const isCurrentPageSolved = isManipulateSolved || isQuizSolved;

  const spotlightHandle =
    mode === "guided" &&
    isManipulatePage &&
    !isManipulateSolved &&
    pageFocusHandles?.length
      ? pageFocusHandles[0]
      : null;

  // Dynamic bottom clearance & measured HudInsets so overlays never occlude Stage handles
  const isCompactWidth = viewport.w < 900;
  const isLandscapeShort = viewport.h <= 500 && viewport.w >= 600;
  const isMobileScrollLayout = mode === "guided" && isCompactWidth && !isLandscapeShort;
  const isTallMobileStage =
    (pageVisibleLayers?.length ?? 0) >= 3 ||
    ["0.4", "1.5", "1.6", "1.7", "4.4", "4.6", "D.3", "D.4"].includes(lab.code);
  const isGuidedCornerHud = viewport.w >= 1360 && !isLandscapeShort;

  const sandboxSheetHeightPx = useMemo(() => {
    if (mode !== "sandbox" || !isCompactWidth) return 0;
    if (!rightOpen || sandboxSheetSnap === "collapsed") return 50;
    if (sandboxSheetSnap === "full") return Math.round(viewport.h * 0.68);
    return Math.min(220, Math.round(viewport.h * 0.27));
  }, [mode, isCompactWidth, rightOpen, sandboxSheetSnap, viewport.h]);

  const sandboxSheetClearancePx = useMemo(() => {
    if (mode !== "sandbox" || !isCompactWidth) return 0;
    if (!rightOpen || sandboxSheetSnap === "collapsed") return 50;
    // Hold camera framing steady at peek height when temporarily expanding to full
    return Math.min(220, Math.round(viewport.h * 0.27));
  }, [mode, isCompactWidth, rightOpen, sandboxSheetSnap, viewport.h]);

  const bottomClearance = useMemo(() => {
    if (mode === "sandbox") {
      return isCompactWidth ? sandboxSheetClearancePx + 12 : 68;
    }
    if (isMobileScrollLayout) return 8;
    if (isQuizPage) return 244;
    if (isManipulatePage && guidedControls.length > 0) return 164;
    return 108;
  }, [
    mode,
    isCompactWidth,
    isMobileScrollLayout,
    sandboxSheetClearancePx,
    isQuizPage,
    isManipulatePage,
    guidedControls.length
  ]);

  // Track viewport size for responsive breakpoints
  useEffect(() => {
    const onResize = () => {
      setViewport({ w: window.innerWidth, h: window.innerHeight });
    };
    window.addEventListener("resize", onResize);
    return () => window.removeEventListener("resize", onResize);
  }, []);

  // Escape dismisses open popovers/drawers or returns mobile full sheet to peek
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key !== "Escape") return;
      if (whyOpen) setWhyOpen(false);
      else if (deepDiveOpen) setDeepDiveOpen(false);
      else if (mode === "sandbox" && isCompactWidth && sandboxSheetSnap === "full") {
        setSandboxSheetSnap("peek");
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [whyOpen, deepDiveOpen, mode, isCompactWidth, sandboxSheetSnap]);

  // Measure real floating HUD overlay bounds into HudInsets for DraftingCanvas
  useEffect(() => {
    const wsEl = workspaceRef.current;
    if (!wsEl) return;

    const measure = () => {
      if (isMobileScrollLayout) {
        const zero: HudInsets = { top: 0, right: 0, bottom: 0, left: 0 };
        setHudInsets((prev) =>
          prev && prev.top === 0 && prev.right === 0 && prev.bottom === 0 && prev.left === 0
            ? prev
            : zero
        );
        return;
      }
      const wsRect = wsEl.getBoundingClientRect();
      const topbarRect = topbarRef.current?.getBoundingClientRect();
      const stackRect = topStackRef.current?.getBoundingClientRect();
      const promptRect = promptCardRef.current?.getBoundingClientRect();
      const hudRect = hudRef.current?.getBoundingClientRect();
      const dockRect = dockMeasureRef.current?.getBoundingClientRect();
      const rightRect = rightAsideRef.current?.getBoundingClientRect();

      const vw = wsRect.width || window.innerWidth;
      const vh = wsRect.height || window.innerHeight;
      const landscapeRail = vh <= 500 && vw >= 600 && mode === "guided";

      let top = topbarRect ? topbarRect.bottom - wsRect.top : 48;
      let bottom = 52;
      let left = 0;
      let right = 0;

      if (mode === "guided") {
        if (landscapeRail) {
          left = stackRect ? stackRect.right - wsRect.left : 0;
          bottom =
            dockRect && dockRect.height > 0
              ? Math.max(44, wsRect.bottom - dockRect.top)
              : 44;
        } else {
          if (stackRect && stackRect.height > 0) {
            top = Math.max(top, stackRect.bottom - wsRect.top);
          }
          if (promptRect && promptRect.height > 0) {
            top = Math.max(top, promptRect.bottom - wsRect.top);
          }
          if (dockRect && dockRect.height > 0) {
            bottom = Math.max(bottom, wsRect.bottom - dockRect.top);
          }
        }
      } else {
        if (hudRect && hudRect.height > 0) {
          top = Math.max(top, hudRect.bottom - wsRect.top);
        }
        if (vw < 900) {
          bottom = Math.max(48, sandboxSheetClearancePx + 8);
        } else if (rightOpen && rightRect && rightRect.width > 0) {
          right = Math.max(0, wsRect.right - rightRect.left);
        }
      }

      const next: HudInsets = {
        top: Math.round(Math.max(0, top)),
        right: Math.round(Math.max(0, right)),
        bottom: Math.round(Math.max(0, bottom)),
        left: Math.round(Math.max(0, left))
      };

      setHudInsets((prev) =>
        prev &&
        prev.top === next.top &&
        prev.right === next.right &&
        prev.bottom === next.bottom &&
        prev.left === next.left
          ? prev
          : next
      );
    };

    const rafId = requestAnimationFrame(measure);
    const ro = new ResizeObserver(measure);
    ro.observe(wsEl);
    if (topbarRef.current) ro.observe(topbarRef.current);
    if (topStackRef.current) ro.observe(topStackRef.current);
    if (promptCardRef.current) ro.observe(promptCardRef.current);
    if (hudRef.current) ro.observe(hudRef.current);
    if (dockMeasureRef.current) ro.observe(dockMeasureRef.current);
    if (rightAsideRef.current) ro.observe(rightAsideRef.current);
    window.addEventListener("resize", measure);
    return () => {
      cancelAnimationFrame(rafId);
      ro.disconnect();
      window.removeEventListener("resize", measure);
    };
  }, [
    mode,
    pageIndex,
    rightOpen,
    sandboxSheetClearancePx,
    promptCollapsed,
    whyOpen,
    deepDiveOpen,
    guidedControls.length,
    displayedHud.length,
    isManipulateSolved,
    isQuizSolved,
    isMobileScrollLayout,
    viewport.w,
    viewport.h
  ]);

  const handleCheckManipulate = () => {
    if (!activePage || activePage.kind !== "manipulate") return;
    const goalOk = activeGoal ? Boolean(activeGoal.check(simRef.current, params)) : true;
    const chalOk = activeChallenge
      ? Boolean(activeChallenge.check(simRef.current, params))
      : true;

    if (goalOk && chalOk) {
      setCheckedPassed((prev) => ({ ...prev, [activePage.id]: true }));
      setCheckRetryMsg((prev) => {
        const copy = { ...prev };
        delete copy[activePage.id];
        return copy;
      });
      markPageCompleted(activePage.id);
      return;
    }

    const measure =
      activeGoal?.progressText?.(simRef.current, params) ??
      activeChallenge?.measureText?.(simRef.current, params);
    setCheckRetryMsg((prev) => ({
      ...prev,
      [activePage.id]: measure
        ? `Not quite yet (${measure}). Adjust on the canvas or controls and try again.`
        : "Not quite yet. Adjust the canvas handles or controls and check again."
    }));
  };

  const handleCheckQuiz = () => {
    if (!activePage || activePage.kind !== "quiz" || !activeMc) return;
    const chosen = draftChoices[activePage.id];
    if (chosen === undefined) return;

    if (chosen === activeMc.correctIndex) {
      setMcResolved((prev) => ({ ...prev, [activePage.id]: "correct" }));
      setShowMcHint((prev) => ({ ...prev, [activePage.id]: false }));
      markPageCompleted(activePage.id);
      return;
    }

    const nextAttempts = (mcAttempts[activePage.id] ?? 0) + 1;
    setMcAttempts((prev) => ({ ...prev, [activePage.id]: nextAttempts }));
    setWrongChoices((prev) => {
      const existing = prev[activePage.id] ?? [];
      return existing.includes(chosen)
        ? prev
        : { ...prev, [activePage.id]: [...existing, chosen] };
    });

    if (nextAttempts >= 2) {
      setMcResolved((prev) => ({ ...prev, [activePage.id]: "revealed" }));
      setWhyOpen(true);
      markPageCompleted(activePage.id);
    } else {
      setShowMcHint((prev) => ({ ...prev, [activePage.id]: true }));
    }
  };

  const whyExplanationText = useMemo(() => {
    if (!activePage || activePage.kind === "intro") return "";
    if (activePage.kind === "quiz" && activePage.step.microCheck) {
      return [
        activePage.step.microCheck.explanation,
        activePage.step.whyExplanation
      ]
        .filter(Boolean)
        .join("\n\n");
    }
    if (activePage.step.whyExplanation) return activePage.step.whyExplanation;
    return [
      activePage.step.goal?.insight,
      activePage.step.simChallenge?.explanation,
      activePage.step.takeaway
    ]
      .filter(Boolean)
      .join(" ");
  }, [activePage]);

  const progressPct =
    lessonPages.length > 0 ? ((pageIndex + 1) / lessonPages.length) * 100 : 0;
  const isFinalPage = pageIndex >= lessonPages.length - 1;
  const liveProgressBadge =
    isManipulatePage
      ? activeGoal?.progressText?.(simRef.current, params) ??
        activeChallenge?.measureText?.(simRef.current, params)
      : undefined;

  const canGoNextPage =
    !isFinalPage &&
    (isIntroPage ||
      isCurrentPageSolved ||
      visitedStepIds.includes(lessonPages[pageIndex + 1]?.id ?? ""));

  const hideBehindWhyOnMobile = isCompactWidth && !isMobileScrollLayout && whyOpen;

  return (
    <div
      ref={workspaceRef}
      className={`pe-workspace pe-mode-${mode} ${
        isMobileScrollLayout ? "pe-mobile-scroll" : ""
      } ${
        mode === "guided" && isCurrentPageSolved ? "is-page-solved" : ""
      } ${mode === "sandbox" && isCompactWidth ? `has-sheet sheet-${!rightOpen ? "collapsed" : sandboxSheetSnap}` : ""}`}
      style={
        mode === "sandbox" && isCompactWidth
          ? ({ "--sandbox-sheet-h": `${sandboxSheetHeightPx}px` } as React.CSSProperties)
          : undefined
      }
      data-lab-slug={lab.slug}
      data-mode={mode}
      data-page-kind={activePage?.kind ?? "intro"}
      data-page-index={pageIndex}
    >
      <div className={`pe-canvas-stage ${isTallMobileStage ? "is-tall-stage" : ""}`}>
        <DraftingCanvas
          lab={lab}
          simRef={simRef}
          params={params}
          stepIndex={activeStepIndex}
          playing={playing}
          speed={1}
          timeRef={timeRef}
          rightOpen={mode === "sandbox" && rightOpen && !isCompactWidth}
          mode={mode}
          bottomClearance={bottomClearance}
          hudInsets={hudInsets}
          camera={pageCamera}
          pageKey={`${lab.slug}:${activePage?.id ?? pageIndex}`}
          zoomControlRef={zoomControlRef}
          onZoomChange={handleZoomChange}
          visibleLayers={pageVisibleLayers}
          canvasStage={pageCanvasStage}
          focusHandles={pageFocusHandles}
          spotlightHandle={spotlightHandle}
          goalMet={isManipulateSolved}
          mobileScroll={isMobileScrollLayout}
          theme={theme}
          onInteraction={bump}
          onPointerAction={handlePointerAction}
          onSetParam={setParam}
        />
      </div>

      {/* Minimal Top Bar: Exit · Green Progress Bar · Auto-Play/Reset + Mode */}
      <header ref={topbarRef} className="pe-topbar">
        <div className="pe-topbar-left">
          <button
            type="button"
            className="pe-exit-btn"
            onClick={onBackToMap}
            aria-label="Back to Grand Map"
            title="Back to Grand Map"
          >
            ×
          </button>
          <span
            className="pe-topbar-lab"
            style={
              {
                "--pillar-accent": getPillarAccent(section?.color, theme)
              } as React.CSSProperties
            }
          >
            <i />
            <span className="pe-topbar-lab-code">{lab.code}</span>
            <span className="pe-topbar-lab-title"> · {lab.shortTitle}</span>
          </span>
        </div>

        <div className="pe-topbar-center">
          {mode === "guided" ? (
            <>
              <button
                type="button"
                className="pe-page-prev-btn"
                disabled={pageIndex === 0}
                onClick={() => goToPage(pageIndex - 1)}
                aria-label="Previous page"
                title="Previous page"
              >
                ‹
              </button>
              <div
                className="pe-top-progress"
                role="progressbar"
                aria-label="Lesson progress"
                aria-valuemin={1}
                aria-valuemax={lessonPages.length}
                aria-valuenow={pageIndex + 1}
              >
                <div
                  className="pe-top-progress-fill"
                  style={{ width: `${progressPct}%` }}
                />
              </div>
              <span className="pe-page-counter" aria-hidden="true">
                {pageIndex + 1}/{lessonPages.length}
              </span>
              <button
                type="button"
                className="pe-page-next-btn"
                disabled={isFinalPage}
                onClick={() => goToPage(pageIndex + 1)}
                aria-label="Next page"
                title="Next page"
              >
                ›
              </button>
              <div className="pe-top-dots" aria-label="Lesson pages">
                {lessonPages.map((p, idx) => {
                  const isDone = completedStepIds.includes(p.id);
                  const isActive = idx === pageIndex;
                  return (
                    <button
                      key={p.id}
                      type="button"
                      className={`pe-top-dot ${isActive ? "on" : ""} ${
                        isDone ? "done" : ""
                      } ${p.kind === "intro" ? "intro" : ""} ${
                        p.kind === "quiz" ? "quiz" : ""
                      }`}
                      aria-label={`Go to page ${idx + 1}: ${
                        p.kind === "intro" ? p.intro.title : p.step.title
                      }`}
                      title={p.kind === "intro" ? p.intro.title : p.step.title}
                      onClick={() => goToPage(idx)}
                    />
                  );
                })}
              </div>
            </>
          ) : (
            <span className="pe-sandbox-banner">Sandbox Exploration</span>
          )}
        </div>

        <div className="pe-topbar-right">
          {hasAnimatedSim && (
            <div className="pe-mini-transport" role="group" aria-label="Simulation playback">
              <button
                type="button"
                className="pe-play-toggle"
                onClick={handleTogglePlay}
                aria-label={playing ? "Pause simulation" : "Play simulation"}
                title={playing ? "Pause" : "Play"}
              >
                {playing ? "❚❚" : "▶"}
              </button>
              <button
                type="button"
                className="pe-reset-btn"
                onClick={handleReset}
                aria-label="Reset simulation"
                title="Reset"
              >
                <ResetArrowIcon />
              </button>
            </div>
          )}

          <div
            className="pe-seg pe-mode-switch"
            role="group"
            aria-label="Workspace mode"
          >
            <button
              type="button"
              aria-pressed={mode === "guided"}
              className={mode === "guided" ? "on" : ""}
              onClick={() => switchMode("guided")}
            >
              Guided
            </button>
            <button
              type="button"
              aria-pressed={mode === "sandbox"}
              className={mode === "sandbox" ? "on" : ""}
              onClick={() => switchMode("sandbox")}
            >
              Sandbox
            </button>
          </div>

          <ThemeToggle theme={theme} onToggle={onToggleTheme} />
        </div>
      </header>

      {/* Sandbox HUD Bar (top-center / left-aligned when right panel open) */}
      {mode === "sandbox" && displayedHud.length > 0 && (
        <div
          ref={hudRef}
          className={`pe-hud pe-hud-sandbox ${!rightOpen ? "wide-right" : ""}`}
          role="status"
          aria-label="Live simulation telemetry"
        >
          {displayedHud.map((m, idx) => (
            <div key={idx} className="pe-hud-cell">
              <span className="pe-hud-label">
                <i
                  className="pe-hud-dot"
                  style={{ background: toneColor(m.tone) }}
                />
                {m.label}
              </span>
              <b className="pe-hud-value" style={{ color: hudTextToneColor(m.tone) }}>
                {m.value}
                {m.unit ? <small className="pe-hud-unit">{m.unit}</small> : null}
              </b>
            </div>
          ))}
        </div>
      )}

      {/* Guided Top Overlay Stack: Story-First Prompt Card + Non-Overlapping Live HUD */}
      {mode === "guided" && activePage && (
        <div
          ref={topStackRef}
          className={`pe-top-overlay-stack ${
            isGuidedCornerHud ? "corner-hud-mode" : "stacked-hud-mode"
          }`}
        >
          <section
            ref={promptCardRef}
            className={`pe-prompt-card ${promptCollapsed ? "is-collapsed" : ""} ${
              isIntroPage && activePage.intro.manimVideo ? "has-manim-video" : ""
            }`}
            aria-live="polite"
          >
            {isIntroPage && (
              <>
                <div className="pe-prompt-meta">
                  <span className="pe-prompt-kicker intro">
                    {activePage.intro.kicker ?? "Physical Intuition"}
                  </span>
                  <div className="pe-prompt-meta-right">
                    <button
                      type="button"
                      className="pe-slide-deep-dive-btn"
                      aria-expanded={deepDiveOpen}
                      aria-label="Open Deep Dive for this slide"
                      onClick={() => setDeepDiveOpen((v) => !v)}
                    >
                      Deep Dive
                    </button>
                    <button
                      type="button"
                      className="pe-prompt-collapse-btn"
                      aria-expanded={!promptCollapsed}
                      aria-label={promptCollapsed ? "Expand explanation" : "Collapse explanation"}
                      onClick={() => setPromptCollapsed((c) => !c)}
                    >
                      {promptCollapsed ? "▾" : "▴"}
                    </button>
                  </div>
                </div>
                <h1 className="pe-prompt-title">{activePage.intro.title}</h1>
                {!promptCollapsed && (
                  <>
                    <Rich text={activePage.intro.body} className="pe-prompt-story" />
                    {activePage.intro.manimVideo && (
                      <figure className="pe-manim-card">
                        <div className="pe-manim-video-wrap">
                          <video
                            key={activePage.intro.manimVideo.src}
                            className="pe-manim-video"
                            src={`${((import.meta as unknown as { env?: { BASE_URL?: string } }).env?.BASE_URL ?? "/")}${activePage.intro.manimVideo.src.replace(/^\/+/, "")}`}
                            autoPlay
                            loop
                            muted
                            playsInline
                            controls
                          />
                        </div>
                        {activePage.intro.manimVideo.caption && (
                          <figcaption className="pe-manim-caption">
                            {activePage.intro.manimVideo.caption}
                          </figcaption>
                        )}
                      </figure>
                    )}
                  </>
                )}
              </>
            )}

            {isManipulatePage && (
              <>
                <div className="pe-prompt-meta">
                  <span
                    className={`pe-prompt-kicker ${
                      isManipulateSolved ? "solved" : "task"
                    }`}
                  >
                    {isManipulateSolved ? "✓ Solved" : activePage.step.title}
                  </span>
                  <div className="pe-prompt-meta-right">
                    {liveProgressBadge && (
                      <span
                        className={`pe-prompt-badge ${
                          isManipulateSolved || rawTargetMet ? "ready" : ""
                        }`}
                      >
                        {liveProgressBadge}
                      </span>
                    )}
                    <button
                      type="button"
                      className="pe-slide-deep-dive-btn"
                      aria-expanded={deepDiveOpen}
                      aria-label="Open Deep Dive for this slide"
                      onClick={() => setDeepDiveOpen((v) => !v)}
                    >
                      Deep Dive
                    </button>
                    <button
                      type="button"
                      className="pe-prompt-collapse-btn"
                      aria-expanded={!promptCollapsed}
                      aria-label={promptCollapsed ? "Expand explanation" : "Collapse explanation"}
                      onClick={() => setPromptCollapsed((c) => !c)}
                    >
                      {promptCollapsed ? "▾" : "▴"}
                    </button>
                  </div>
                </div>
                {!promptCollapsed && (
                  <Rich text={activePage.step.body} className="pe-prompt-story" />
                )}
                <div className="pe-prompt-task">
                  <span className="pe-task-arrow" aria-hidden="true">→</span>
                  <Rich
                    text={
                      activeGoal?.prompt ??
                      activeChallenge?.prompt ??
                      activePage.step.tryPrompt
                    }
                    className="pe-prompt-action"
                  />
                </div>
              </>
            )}

            {isQuizPage && activeMc && (() => {
              const activeQuizNumber =
                quizPages.findIndex((p) => p.id === activePage.id) + 1;
              return (
              <>
                <div className="pe-prompt-meta">
                  <span
                    className={`pe-prompt-kicker ${
                      isQuizSolved ? "solved" : "quiz"
                    }`}
                  >
                    {isQuizSolved
                      ? `✓ Concept Check ${activeQuizNumber}/${quizPages.length}`
                      : `Concept Check ${activeQuizNumber} of ${quizPages.length}`}
                  </span>
                  <div className="pe-prompt-meta-right">
                    <span className="pe-prompt-badge subtle">{activePage.step.title}</span>
                    {(mcAttempts[activePage.id] ?? 0) > 0 && !isQuizSolved && (
                      <span className="pe-prompt-badge">
                        Attempt {mcAttempts[activePage.id]} of 2
                      </span>
                    )}
                    <button
                      type="button"
                      className="pe-slide-deep-dive-btn"
                      aria-expanded={deepDiveOpen}
                      aria-label="Open Deep Dive for this slide"
                      onClick={() => setDeepDiveOpen((v) => !v)}
                    >
                      Deep Dive
                    </button>
                    <button
                      type="button"
                      className="pe-prompt-collapse-btn"
                      aria-expanded={!promptCollapsed}
                      aria-label={promptCollapsed ? "Expand question" : "Collapse question"}
                      onClick={() => setPromptCollapsed((c) => !c)}
                    >
                      {promptCollapsed ? "▾" : "▴"}
                    </button>
                  </div>
                </div>
                {!promptCollapsed && (
                  <Rich text={activeMc.question} className="pe-prompt-action" />
                )}
              </>
              );
            })()}
          </section>

          {displayedHud.length > 0 && (
            <div
              ref={hudRef}
              className={`pe-hud pe-hud-corner ${
                isGuidedCornerHud ? "is-corner" : "is-inline"
              }`}
              role="status"
              aria-label="Live simulation telemetry"
            >
              {displayedHud.map((m, idx) => (
                <div key={idx} className="pe-hud-cell">
                  <span className="pe-hud-label">
                    <i
                      className="pe-hud-dot"
                      style={{ background: toneColor(m.tone) }}
                    />
                    {m.label}
                  </span>
                  <b className="pe-hud-value" style={{ color: hudTextToneColor(m.tone) }}>
                    {m.value}
                    {m.unit ? <small className="pe-hud-unit">{m.unit}</small> : null}
                  </b>
                </div>
              ))}
            </div>
          )}
        </div>
      )}

      {/* Bottom-Center Brilliant Action Dock (Guided Mode) */}
      {mode === "guided" && activePage && (
        <div className="pe-action-dock">
          {/* Popover: Why? Explanation */}
          {whyOpen && !isIntroPage && whyExplanationText && (
            <div className="pe-why-popover" role="region" aria-label="Why explanation">
              <div className="pe-why-head">
                <strong>Why this works &amp; why it matters</strong>
                <button
                  type="button"
                  className="pe-icon-close"
                  aria-label="Close explanation"
                  onClick={() => setWhyOpen(false)}
                >
                  ×
                </button>
              </div>
              <Rich text={whyExplanationText} className="pe-why-body" />
            </div>
          )}

          <div ref={dockMeasureRef} className="pe-dock-measure">
            {/* Intro Page Callout */}
            {isIntroPage && (
              <div className="pe-intro-callout">
                <Rich text={activePage.intro.callout} />
              </div>
            )}

            {/* Compact Horizontal Step Controls (Manipulate Pages) */}
            {isManipulatePage && guidedControls.length > 0 && !hideBehindWhyOnMobile && (
              <div className="pe-step-controls-bar" aria-label="Step controls">
                {guidedControls.map(renderControl)}
              </div>
            )}

            {/* Retry / Hint Feedback (Manipulate Pages) */}
            {isManipulatePage && !isManipulateSolved && !hideBehindWhyOnMobile && checkRetryMsg[activePage.id] && (
              <div className="pe-dock-feedback warn">
                <span>{checkRetryMsg[activePage.id]}</span>
                {activeManipulateHint && (
                  <button
                    type="button"
                    className="pe-peek-link"
                    onClick={() => setShowChallengeHint((h) => !h)}
                  >
                    {showChallengeHint ? "Hide hint" : "Show hint"}
                  </button>
                )}
              </div>
            )}
            {isManipulatePage && !isManipulateSolved && !hideBehindWhyOnMobile && showChallengeHint && activeManipulateHint && (
              <div className="pe-dock-feedback hint">
                <Rich text={activeManipulateHint} />
              </div>
            )}

            {/* Compact Quiz Options (Quiz Pages) */}
            {isQuizPage && activeMc && !hideBehindWhyOnMobile && (
              <div className="pe-quiz-card">
                <div className="pe-mc-options">
                  {activeMc.options.map((opt, oIdx) => {
                    const draft = draftChoices[activePage.id];
                    const wrongs = wrongChoices[activePage.id] ?? [];
                    const isDraft = draft === oIdx;
                    const isCorrect = oIdx === activeMc.correctIndex;
                    const wasWrong = wrongs.includes(oIdx);

                    let stateCls = "";
                    if (isQuizSolved) {
                      if (isDraft && isCorrect) stateCls = "correct";
                      else if (wasWrong || (isDraft && !isCorrect)) stateCls = "wrong";
                      else if (isCorrect) stateCls = "reveal-correct";
                    } else {
                      if (isDraft) stateCls = "selected";
                      else if (wasWrong) stateCls = "wrong";
                    }

                    return (
                      <button
                        key={oIdx}
                        type="button"
                        aria-pressed={isDraft}
                        disabled={isQuizSolved}
                        className={`pe-mc-opt ${stateCls}`}
                        onClick={() =>
                          setDraftChoices((prev) => ({
                            ...prev,
                            [activePage.id]: oIdx
                          }))
                        }
                      >
                        <span className="pe-mc-letter">
                          {String.fromCharCode(65 + oIdx)}
                        </span>
                        <Rich text={opt} className="pe-mc-opt-text" />
                      </button>
                    );
                  })}
                </div>
                {!isQuizSolved && showMcHint[activePage.id] && (
                  <div className="pe-dock-feedback warn">
                    <strong>Not quite. Try again.</strong>
                    {activeMc.hint && <Rich text={activeMc.hint} />}
                  </div>
                )}
              </div>
            )}

            {/* Primary Action Button Row: Continue / Check -> Why? + Green Continue */}
            <div className="pe-dock-buttons">
              {isIntroPage && (
                <button
                  type="button"
                  className="pe-continue-btn"
                  onClick={handleContinue}
                >
                  Continue
                </button>
              )}

              {isManipulatePage && !isManipulateSolved && (
                <button
                  type="button"
                  className={`pe-primary-check-btn ${
                    interactedOnPage || rawTargetMet ? "ready" : ""
                  }`}
                  onClick={handleCheckManipulate}
                >
                  Check
                </button>
              )}

              {isQuizPage && !isQuizSolved && (
                <button
                  type="button"
                  className="pe-primary-check-btn ready"
                  disabled={draftChoices[activePage.id] === undefined}
                  onClick={handleCheckQuiz}
                >
                  Check
                </button>
              )}

              {(isManipulateSolved || isQuizSolved) && (
                <>
                  <span className="pe-micro-praise" aria-live="polite">
                    {mcState === "revealed" ? "Got it." : "Nicely done!"}
                  </span>
                  <button
                    type="button"
                    className={`pe-why-btn ${whyOpen ? "on" : ""}`}
                    aria-expanded={whyOpen}
                    onClick={() => setWhyOpen((o) => !o)}
                  >
                    Why?
                  </button>
                  {!isFinalPage ? (
                    <button
                      type="button"
                      className="pe-continue-btn is-solved"
                      onClick={handleContinue}
                    >
                      Continue
                    </button>
                  ) : (
                    <div className="pe-final-dock-actions">
                      <button
                        type="button"
                        className="pe-why-btn"
                        onClick={() => switchMode("sandbox")}
                      >
                        Explore Sandbox
                      </button>
                      {nextLab && (
                        <button
                          type="button"
                          className="pe-continue-btn is-solved"
                          onClick={() => onSelectLab(nextLab.slug)}
                        >
                          Next Lab: {nextLab.code} →
                        </button>
                      )}
                    </div>
                  )}
                </>
              )}
            </div>
          </div>
        </div>
      )}

      <div className="pe-workspace-foot">
        {/* Collapsed-by-Default Bottom Deep Dive Drawer */}
        <button
          type="button"
          className={`pe-deep-dive-trigger ${deepDiveOpen ? "on" : ""}`}
          aria-expanded={deepDiveOpen}
          onClick={() => setDeepDiveOpen((o) => !o)}
        >
          {deepDiveOpen ? "▾ Close Deep Dive" : "▴ Deep Dive"}
        </button>

        {/* Bottom-Right Floating Zoom Controls */}
        <div
          className={`pe-zoom-controls ${
            mode === "sandbox" && rightOpen ? "shift-left" : ""
          }`}
          role="group"
          aria-label="Canvas zoom controls"
        >
          <button
            type="button"
            className="pe-zoom-btn"
            aria-label="Zoom out"
            title="Zoom out"
            onClick={() => zoomControlRef.current?.zoomBy(1 / 1.25)}
          >
            −
          </button>
          <button
            type="button"
            className={`pe-zoom-pct ${zoomOverridden ? "overridden" : ""}`}
            aria-label="Reset zoom"
            title="Reset view to 100%"
            onClick={() => zoomControlRef.current?.resetZoom()}
          >
            {zoomPct}%
          </button>
          <button
            type="button"
            className="pe-zoom-btn"
            aria-label="Zoom in"
            title="Zoom in"
            onClick={() => zoomControlRef.current?.zoomBy(1.25)}
          >
            +
          </button>
        </div>
      </div>

      {deepDiveOpen && (
        <aside className="pe-deep-dive-drawer" aria-label="Deep dive and references">
          <div className="pe-deep-dive-head">
            <div>
              <h2>Deep Dive &amp; References</h2>
              <p>
                {lab.code} · {lab.title}
              </p>
            </div>
            <button
              type="button"
              className="pe-icon-close"
              aria-label="Close deep dive drawer"
              onClick={() => setDeepDiveOpen(false)}
            >
              ×
            </button>
          </div>

          <div ref={deepDiveContentRef} className="pe-deep-dive-content">
            {mode === "guided" && resolvedDives.activeDives.length > 0 && (
              <section className="pe-dd-section pe-dd-active-slide">
                <span className="pe-dd-kicker">
                  Deep Dive · {resolvedDives.activeSlideLabel}
                </span>
                <div className="pe-dive-list">
                  {resolvedDives.activeDives.map((item) => (
                    <details
                      key={`${activePage?.id ?? "slide"}-${item.id}`}
                      className="pe-dive is-active-slide"
                      open
                    >
                      <summary>
                        <span className="pe-dive-title">{item.title}</span>
                        <span className={`pe-cat-chip pe-cat-${item.category}`}>
                          {CATEGORY_LABEL[item.category] ?? item.category}
                        </span>
                      </summary>
                      <div className="pe-dive-body">
                        <Rich text={item.markdown} />
                        {item.formula && <FormulaBlock tex={item.formula} />}
                        {item.citations && item.citations.length > 0 && (
                          <div className="pe-bib">
                            <span className="pe-bib-label">References</span>
                            <ul>
                              {item.citations.map((ckey) => {
                                const c = CITATIONS[ckey];
                                if (!c) return <li key={ckey}>@{ckey}</li>;
                                const isExternal = c.url.startsWith("http");
                                return (
                                  <li key={ckey}>
                                    <a
                                      href={c.url}
                                      target={isExternal ? "_blank" : undefined}
                                      rel={isExternal ? "noopener noreferrer" : undefined}
                                    >
                                      <strong>{c.title}</strong>
                                    </a>. {c.authors} ({c.year}), <em>{c.venue}</em>
                                    {c.idLabel ? ` [${c.idLabel}]` : ""}
                                  </li>
                                );
                              })}
                            </ul>
                          </div>
                        )}
                      </div>
                    </details>
                  ))}
                </div>
              </section>
            )}

            {activeStep?.formalization && (
              <section className="pe-dd-section">
                <span className="pe-dd-kicker">Current Step Formalization</span>
                <h3>{activeStep.formalization.label ?? "Formalize the Math"}</h3>
                {activeStep.formalization.formula && (
                  <FormulaBlock tex={activeStep.formalization.formula} />
                )}
                {activeStep.formalization.note && (
                  <Rich text={activeStep.formalization.note} />
                )}
                {activeStep.formalization.citations &&
                  activeStep.formalization.citations.length > 0 && (
                    <div className="pe-bib">
                      <span className="pe-bib-label">References</span>
                      <ul>
                        {activeStep.formalization.citations.map((ckey) => {
                          const c = CITATIONS[ckey];
                          if (!c) return <li key={ckey}>@{ckey}</li>;
                          const isExternal = c.url.startsWith("http");
                          return (
                            <li key={ckey}>
                              <a
                                href={c.url}
                                target={isExternal ? "_blank" : undefined}
                                rel={isExternal ? "noopener noreferrer" : undefined}
                              >
                                <strong>{c.title}</strong>
                              </a>. {c.authors} ({c.year}), <em>{c.venue}</em>
                            </li>
                          );
                        })}
                      </ul>
                    </div>
                  )}
              </section>
            )}

            {(mode === "guided" && resolvedDives.activeDives.length > 0
              ? resolvedDives.otherDives
              : lab.diveDeeper
            ).length > 0 && (
              <section className="pe-dd-section">
                <span className="pe-dd-kicker">
                  {mode === "guided" && resolvedDives.activeDives.length > 0
                    ? `Other Slide & Lab Deep Dives (${resolvedDives.otherDives.length})`
                    : `Technical Deep Dives (${lab.diveDeeper.length})`}
                </span>
                <div className="pe-dive-list">
                  {(mode === "guided" && resolvedDives.activeDives.length > 0
                    ? resolvedDives.otherDives
                    : lab.diveDeeper
                  ).map((item) => {
                    const slideBadge = resolvedDives.slideBadgeByDiveId[item.id];
                    return (
                      <details key={item.id} className="pe-dive">
                        <summary>
                          <span className="pe-dive-title">{item.title}</span>
                          {slideBadge && (
                            <span className="pe-dive-slide-tag">{slideBadge}</span>
                          )}
                          <span className={`pe-cat-chip pe-cat-${item.category}`}>
                            {CATEGORY_LABEL[item.category] ?? item.category}
                          </span>
                        </summary>
                        <div className="pe-dive-body">
                          <Rich text={item.markdown} />
                          {item.formula && <FormulaBlock tex={item.formula} />}
                          {item.citations && item.citations.length > 0 && (
                            <div className="pe-bib">
                              <span className="pe-bib-label">References</span>
                              <ul>
                                {item.citations.map((ckey) => {
                                  const c = CITATIONS[ckey];
                                  if (!c) return <li key={ckey}>@{ckey}</li>;
                                  const isExternal = c.url.startsWith("http");
                                  return (
                                    <li key={ckey}>
                                      <a
                                        href={c.url}
                                        target={isExternal ? "_blank" : undefined}
                                        rel={isExternal ? "noopener noreferrer" : undefined}
                                      >
                                        <strong>{c.title}</strong>
                                      </a>. {c.authors} ({c.year}), <em>{c.venue}</em>
                                      {c.idLabel ? ` [${c.idLabel}]` : ""}
                                    </li>
                                  );
                                })}
                              </ul>
                            </div>
                          )}
                        </div>
                      </details>
                    );
                  })}
                </div>
              </section>
            )}

            {lab.landmarkPapers.length > 0 && (
              <section className="pe-dd-section">
                <span className="pe-dd-kicker">Landmark Papers &amp; Textbooks</span>
                <div className="pe-bib" style={{ borderTop: 0, paddingTop: 0, marginTop: 4 }}>
                  <ul>
                    {lab.landmarkPapers.map((ckey) => {
                      const c = CITATIONS[ckey];
                      if (!c) return <li key={ckey}>@{ckey}</li>;
                      const isExternal = c.url.startsWith("http");
                      return (
                        <li key={ckey}>
                          <a
                            href={c.url}
                            target={isExternal ? "_blank" : undefined}
                            rel={isExternal ? "noopener noreferrer" : undefined}
                          >
                            <strong>{c.title}</strong>
                          </a>. {c.authors} ({c.year}), <em>{c.venue}</em>
                        </li>
                      );
                    })}
                  </ul>
                </div>
              </section>
            )}
          </div>
        </aside>
      )}

      {/* Sandbox Right Floating Glass Panel / Mobile 3-Snap Bottom Sheet */}
      {mode === "sandbox" && !rightOpen && !isCompactWidth && (
        <div className="pe-right-collapsed-pills">
          <button
            type="button"
            className="pe-panel-pill pe-panel-pill-right"
            onClick={() => setRightOpen(true)}
          >
            ⚙ Controls &amp; Inspector
          </button>
        </div>
      )}

      <aside
        ref={rightAsideRef}
        className="pe-col pe-right"
        hidden={mode !== "sandbox" || (!rightOpen && !isCompactWidth)}
      >
        <section className="pe-panel pe-right-main-panel">
          {isCompactWidth && mode === "sandbox" && (
            <button
              type="button"
              className="pe-sheet-grabber"
              aria-label="Toggle controls sheet height"
              onClick={() => {
                if (!rightOpen || sandboxSheetSnap === "collapsed") {
                  setRightOpen(true);
                  setSandboxSheetSnap("peek");
                } else if (sandboxSheetSnap === "peek") {
                  setSandboxSheetSnap("full");
                } else {
                  setSandboxSheetSnap("peek");
                }
              }}
            >
              <span />
            </button>
          )}
          <header className="pe-panel-head">
            {Inspector ? (
              <div
                className="pe-seg pe-right-tabs"
                role="tablist"
                aria-label="Sandbox sidebar tabs"
              >
                <button
                  type="button"
                  role="tab"
                  aria-selected={rightTab === "params"}
                  className={rightTab === "params" ? "on" : ""}
                  onClick={() => {
                    setRightTab("params");
                    if (isCompactWidth && (!rightOpen || sandboxSheetSnap === "collapsed")) {
                      setRightOpen(true);
                      setSandboxSheetSnap("peek");
                    }
                  }}
                >
                  Parameters
                </button>
                <button
                  type="button"
                  role="tab"
                  aria-selected={rightTab === "inspector"}
                  className={rightTab === "inspector" ? "on" : ""}
                  onClick={() => {
                    setRightTab("inspector");
                    if (isCompactWidth && (!rightOpen || sandboxSheetSnap === "collapsed")) {
                      setRightOpen(true);
                      setSandboxSheetSnap("peek");
                    }
                  }}
                >
                  Live Inspector
                </button>
              </div>
            ) : (
              <h2>Parameters</h2>
            )}
            {isCompactWidth && mode === "sandbox" ? (
              <button
                type="button"
                className="pe-icon-close"
                aria-label={
                  !rightOpen || sandboxSheetSnap === "collapsed"
                    ? "Expand controls sheet"
                    : sandboxSheetSnap === "peek"
                    ? "Maximize controls sheet"
                    : "Collapse controls sheet"
                }
                onClick={() => {
                  if (!rightOpen || sandboxSheetSnap === "collapsed") {
                    setRightOpen(true);
                    setSandboxSheetSnap("peek");
                  } else if (sandboxSheetSnap === "peek") {
                    setSandboxSheetSnap("full");
                  } else {
                    setSandboxSheetSnap("collapsed");
                  }
                }}
              >
                {!rightOpen || sandboxSheetSnap === "collapsed"
                  ? "▴"
                  : sandboxSheetSnap === "peek"
                  ? "⤢"
                  : "▾"}
              </button>
            ) : (
              <button
                type="button"
                className="pe-icon-close"
                aria-label="Collapse controls panel"
                onClick={() => setRightOpen(false)}
              >
                ×
              </button>
            )}
          </header>

          {(!Inspector || rightTab === "params") && (
            <>
              {lab.presets.length > 0 && (
                <details className="pe-presets-drawer">
                  <summary>1-Click Presets ({lab.presets.length})</summary>
                  <div className="pe-preset-list">
                    {lab.presets.map((preset) => {
                      const isOn = activePresetId === preset.id;
                      return (
                        <button
                          key={preset.id}
                          type="button"
                          className={`pe-preset-btn ${isOn ? "on" : ""}`}
                          onClick={() => applyPreset(preset.params)}
                        >
                          <div className="pe-preset-name">{preset.label}</div>
                          <div className="pe-preset-desc">
                            {preset.description}
                          </div>
                        </button>
                      );
                    })}
                  </div>
                </details>
              )}

              <div className="pe-controls-list">
                {sandboxControls.map(renderControl)}
              </div>
            </>
          )}

          {Inspector && rightTab === "inspector" && (
            <div className="pe-inspector-wrap">
              <div className="pe-inspector-subhead">
                <span className="pe-live-pill">Live</span>
              </div>
              {theme === "dark" &&
              typeof Inspector === "function" &&
              !(Inspector.prototype && Inspector.prototype.isReactComponent)
                ? adaptInspectorNodeForDark(
                    (Inspector as (p: {
                      sim: unknown;
                      params: LabParams;
                      stepIndex: number;
                      time: number;
                      setParam: (key: string, value: number | string | boolean) => void;
                      bump: () => void;
                    }) => React.ReactNode)({
                      sim: simRef.current,
                      params,
                      stepIndex: activeStepIndex,
                      time: timeRef.current,
                      setParam,
                      bump
                    })
                  )
                : (
                  <Inspector
                    sim={simRef.current}
                    params={params}
                    stepIndex={activeStepIndex}
                    time={timeRef.current}
                    setParam={setParam}
                    bump={bump}
                  />
                )}
            </div>
          )}
        </section>
      </aside>
    </div>
  );
};
