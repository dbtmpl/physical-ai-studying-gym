import type React from "react";

export type PillarId =
  | "foundations"
  | "ml_theory"
  | "gen_diffusion"
  | "geom_dynamical"
  | "rl_sequential"
  | "pillar1"
  | "pillar2"
  | "pillar3"
  | "pillar4"
  | "pillar5"
  | "pillar6_llm"
  | "pillar7_cv";

export type WorkspaceMode = "guided" | "sandbox";

export type LabTag =
  | "Physics Theory"
  | "ML Architecture"
  | "Robotics"
  | "Foundational"
  | "2026 Frontier"
  | "ML Theory"
  | "LLMs & FMs"
  | "Spatial CV";

export interface Citation {
  key: string;
  title: string;
  authors: string;
  year: number;
  venue: string;
  idLabel?: string;
  url: string;
  kind: "textbook" | "foundational" | "frontier";
}

export interface DiveDeeperItem {
  id: string;
  title: string;
  category: "theory" | "architecture" | "systems";
  markdown: string;
  formula?: string;
  citations?: string[];
  slideId?: string;
  slideIds?: string[];
}

export interface MicroCheck {
  question: string;
  options: string[];
  correctIndex: number;
  explanation: string;
  hint?: string;
}

export interface InteractiveGoal<S = any> {
  prompt: string;
  check: (sim: S, params: LabParams) => boolean;
  progressText?: (sim: S, params: LabParams) => string;
  insight?: string;
  hint?: string;
}

export interface SimChallenge<S = any> {
  prompt: string;
  check: (sim: S, params: LabParams) => boolean;
  measureText?: (sim: S, params: LabParams) => string;
  hint: string;
  explanation: string;
}

export interface StepFormalization {
  label?: string;
  formula?: string;
  note?: string;
  citations?: string[];
}

export interface LabProgress {
  mode: WorkspaceMode;
  currentStepIndex: number;
  visitedStepIds: string[];
  completedStepIds: string[];
  lessonCompleted: boolean;
}

export interface LabCameraFocus {
  /** Zoom factor >= 1.0 (1.0 = full unoccluded stage). */
  scale: number;
  /** Normalized focal point inside SafeRect ([0..1], defaults to 0.5, 0.5). */
  nx?: number;
  ny?: number;
  /** True only for infinite unbounded canvases (like 0.1) that intentionally bleed past viewport edges. */
  allowBleed?: boolean;
}

export interface LabManimVideo {
  /** Path relative to public/, e.g. "manim/labD6_entropic_ot_3d.mp4". */
  src: string;
  /** Short caption explaining what the 2D/3D animation shows. */
  caption?: string;
}

export interface LabIntroPage {
  id: string;
  kicker?: string;
  title: string;
  body: string;
  callout: string;
  manimVideo?: LabManimVideo;
  presetPatch?: Record<string, number | string | boolean>;
  visibleLayers?: string[];
  canvasStage?: string | number;
  focusHandles?: string[];
  hudIndices?: number[];
  autoPlay?: boolean;
  camera?: LabCameraFocus;
}

export interface LabQuizPage {
  id: string;
  title: string;
  kicker?: string;
  question: string;
  options: string[];
  correctIndex: number;
  hint: string;
  explanation: string;
  presetPatch?: Record<string, number | string | boolean>;
  visibleLayers?: string[];
  canvasStage?: string | number;
  focusHandles?: string[];
  hudIndices?: number[];
  autoPlay?: boolean;
  camera?: LabCameraFocus;
}

export interface LabStep<S = any> {
  id: string;
  title: string;
  body: string;
  tryPrompt: string;
  presetPatch?: Record<string, number | string | boolean>;
  bridgePages?: LabIntroPage[];
  microCheck?: MicroCheck;
  visibleControls?: string[];
  visibleLayers?: string[];
  canvasStage?: string | number;
  focusHandles?: string[];
  hudIndices?: number[];
  usesClock?: boolean;
  autoPlay?: boolean;
  resetSimOnEnter?: boolean;
  showInspectorInGuided?: boolean;
  goal?: InteractiveGoal<S>;
  simChallenge?: SimChallenge<S>;
  takeaway?: string;
  whyExplanation?: string;
  camera?: LabCameraFocus;
  formalization?: StepFormalization;
}

export interface HudMetric {
  label: string;
  value: string;
  unit?: string;
  tone?: "ink" | "blue" | "orange" | "green" | "purple" | "red" | "amber";
}

export type LabParams = Record<string, number | string | boolean>;

export interface SliderControlDef {
  kind: "slider";
  key: string;
  label: string;
  min: number;
  max: number;
  step: number;
  unit?: string;
  format?: (v: number) => string;
  visibleWhen?: (params: LabParams) => boolean;
  group?: string;
}

export interface ToggleControlDef {
  kind: "toggle";
  key: string;
  label: string;
  onLabel?: string;
  offLabel?: string;
  visibleWhen?: (params: LabParams) => boolean;
  group?: string;
}

export interface SegmentControlDef {
  kind: "segment";
  key: string;
  label: string;
  options: { value: string; label: string }[];
  visibleWhen?: (params: LabParams) => boolean;
  group?: string;
}

export type ControlDef = SliderControlDef | ToggleControlDef | SegmentControlDef;

export interface LabPreset {
  id: string;
  label: string;
  description: string;
  params: Record<string, number | string | boolean>;
}

export interface HudInsets {
  top: number;
  right: number;
  bottom: number;
  left: number;
}

export interface SafeRect {
  x: number;
  y: number;
  w: number;
  h: number;
  cx: number;
  cy: number;
  fullW: number;
  fullH: number;
}

export interface DragHandle {
  id: string;
  x: number;
  y: number;
  radius?: number;
  label?: string;
}

export interface PointerCtx {
  x: number;
  y: number;
  dx: number;
  dy: number;
  safe: SafeRect;
  params: LabParams;
  time: number;
  pointerType?: string;
  setParam?: (key: string, value: number | string | boolean) => void;
}

export interface LabRenderState<S = any> {
  sim: S;
  params: LabParams;
  stepIndex: number;
  time: number;
  dt: number;
  playing: boolean;
  hoveredHandle: string | null;
  activeHandle: string | null;
  mode?: WorkspaceMode;
  visibleLayers?: string[];
  canvasStage?: string | number;
  focusHandles?: string[];
  spotlightHandle?: string | null;
  goalMet?: boolean;
  isCoarsePointer?: boolean;
  cameraScale?: number;
}

export interface LabInspectorProps<S = any> {
  sim: S;
  params: LabParams;
  stepIndex: number;
  time: number;
  setParam: (k: string, v: number | string | boolean) => void;
  bump?: () => void;
}

export interface LabDefinition<S = any> {
  slug: string;
  code: string;
  pillarId: PillarId;
  title: string;
  shortTitle: string;
  subtitle: string;
  tags: LabTag[];
  previewKind: string;
  controlsSummary: string;
  landmarkPapers: string[];
  defaultParams: LabParams;
  controls: ControlDef[];
  presets: LabPreset[];
  steps: LabStep[];
  introPages?: LabIntroPage[];
  masteryQuiz?: LabQuizPage[];
  diveDeeper: DiveDeeperItem[];
  hasTransport?: boolean;
  initSim: (params: LabParams) => S;
  stepSim?: (sim: S, dt: number, params: LabParams, time: number) => void;
  resetSim?: (sim: S, params: LabParams) => void;
  getHud: (sim: S, params: LabParams, stepIndex: number, time: number) => HudMetric[];
  draw: (ctx: CanvasRenderingContext2D, safe: SafeRect, state: LabRenderState<S>) => void;
  getHandles?: (safe: SafeRect, state: LabRenderState<S>) => DragHandle[];
  onDrag?: (handleId: string, ctx: PointerCtx, sim: S) => void;
  onClick?: (ctx: PointerCtx, sim: S) => boolean | void;
  Inspector?: React.ComponentType<LabInspectorProps<S>>;
}
