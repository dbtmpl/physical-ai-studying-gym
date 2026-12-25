import React, { useEffect, useRef, useState } from "react";
import type {
  DragHandle,
  HudInsets,
  LabCameraFocus,
  LabDefinition,
  LabParams,
  LabRenderState,
  SafeRect,
  WorkspaceMode
} from "../types/lab";
import {
  clamp,
  drawPaperGrid,
  drawSpotlightRing,
  hitHandleForPointer,
  setCanvasPointerModality,
  wrapCanvasContextForTheme
} from "./canvasPrimitives";
import type { ThemeMode } from "./ThemeToggle";

export interface ZoomControlApi {
  zoomBy: (factor: number) => void;
  resetZoom: () => void;
}

export interface DraftingCanvasProps<S = any> {
  lab: LabDefinition<S>;
  simRef: React.MutableRefObject<S>;
  params: LabParams;
  stepIndex: number;
  playing: boolean;
  speed: number;
  timeRef: React.MutableRefObject<number>;
  rightOpen: boolean;
  mode: WorkspaceMode;
  bottomClearance?: number;
  hudInsets?: HudInsets;
  camera?: LabCameraFocus;
  pageKey?: string;
  zoomControlRef?: React.MutableRefObject<ZoomControlApi | null>;
  onZoomChange?: (relativePct: number, isOverridden: boolean) => void;
  visibleLayers?: string[];
  canvasStage?: string | number;
  focusHandles?: string[];
  spotlightHandle?: string | null;
  goalMet?: boolean;
  mobileScroll?: boolean;
  theme?: ThemeMode;
  onInteraction: () => void;
  onPointerAction?: () => void;
  onSetParam?: (key: string, value: number | string | boolean) => void;
}

export function computeSafeRect(
  fullW: number,
  fullH: number,
  rightOpen: boolean,
  mode: WorkspaceMode,
  bottomClearance = 116,
  insets?: HudInsets,
  allowBleed = false
): SafeRect {
  const isDesktopGuided = fullW >= 1280 && fullH >= 800;
  const guidedSide =
    fullW >= 1280
      ? 84
      : clamp(Math.round(16 + ((fullW - 375) / (1280 - 375)) * 68), 16, 84);
  const sandboxSide = clamp(
    Math.round(16 + ((fullW - 375) / (1280 - 375)) * 20),
    16,
    36
  );
  const baseSide = mode === "guided" ? guidedSide : sandboxSide;

  const fallbackRight = fullW >= 900 && rightOpen ? 340 : baseSide;
  const fallbackTop = mode === "guided" ? (isDesktopGuided ? 214 : 186) : 96;
  const fallbackBottom = mode === "guided" ? bottomClearance + 10 : 68;

  const leftPad = insets
    ? Math.max(baseSide, Math.ceil(insets.left) + (insets.left > 0 ? 12 : 0))
    : baseSide;
  const rightPad = insets
    ? Math.max(baseSide, Math.ceil(insets.right) + (insets.right > 0 ? 12 : 0))
    : fallbackRight;
  const topPad = insets
    ? mode === "guided" && isDesktopGuided
      ? allowBleed
        ? 214
        : Math.max(214, Math.ceil(insets.top) + 12)
      : insets.top <= 16
      ? Math.max(6, Math.ceil(insets.top) + (insets.top > 0 ? 4 : 0))
      : Math.max(48, Math.ceil(insets.top) + 6)
    : fallbackTop;
  const bottomPad = insets
    ? mode === "guided" && isDesktopGuided
      ? Math.max(bottomClearance + 10, Math.ceil(insets.bottom) + 10)
      : insets.bottom <= 16
      ? Math.max(6, Math.ceil(insets.bottom) + (insets.bottom > 0 ? 4 : 0))
      : Math.max(16, Math.ceil(insets.bottom) + 6)
    : fallbackBottom;

  const minW = Math.min(180, Math.max(120, fullW - 32));
  const minH = insets ? Math.min(110, Math.max(84, fullH - topPad - bottomPad)) : 160;
  const rawW = fullW - leftPad - rightPad;
  const rawH = fullH - topPad - bottomPad;
  const w = Math.max(minW, rawW);
  const h = Math.max(minH, rawH);

  const x =
    rawW >= minW
      ? leftPad
      : clamp(leftPad, 16, Math.max(16, fullW - w - 16));
  const y = insets
    ? topPad
    : rawH >= minH
    ? topPad
    : clamp(topPad, 12, Math.max(12, fullH - h - 12));

  return {
    x,
    y,
    w,
    h,
    cx: x + w * 0.5,
    cy: y + h * 0.5,
    fullW,
    fullH
  };
}

interface CameraState {
  scale: number;
  tx: number;
  ty: number;
}

function computeTargetCamera(
  safe: SafeRect,
  mode: WorkspaceMode,
  camera?: LabCameraFocus,
  bottomClearance = 116
): CameraState {
  if (mode !== "guided" || !camera || camera.scale <= 1.001) {
    return { scale: 1, tx: 0, ty: 0 };
  }
  const pivotX = safe.x + clamp(camera.nx ?? 0.5, 0.1, 0.9) * safe.w;
  const pivotY = safe.y + clamp(camera.ny ?? 0.5, 0.1, 0.9) * safe.h;
  const isDesktopGuided = safe.fullW >= 1280 && safe.fullH >= 800;

  if (camera.allowBleed) {
    const s = clamp(camera.scale, 1.0, isDesktopGuided ? 1.85 : 1.3);
    return {
      scale: s,
      tx: safe.cx - pivotX * s,
      ty: safe.cy - pivotY * s
    };
  }

  // Keep desktop 1440x900 guided framing strictly below the prompt card and above the bottom dock
  if (isDesktopGuided) {
    const desktopTop = Math.max(204, safe.y - 2);
    const desktopBottom = Math.min(
      safe.fullH - bottomClearance + 4,
      safe.y + safe.h + 2
    );
    const maxScaleX = Math.max(1.0, (safe.fullW - 40) / Math.max(1, safe.w));
    const maxScaleY = Math.max(
      1.0,
      (desktopBottom - desktopTop) / Math.max(1, safe.h)
    );
    const s = clamp(camera.scale, 1.0, Math.min(1.85, maxScaleX, maxScaleY));
    let tx = safe.cx - pivotX * s;
    let ty = safe.cy - pivotY * s;
    const minTx = 20 - safe.x * s;
    const maxTx = safe.fullW - 20 - (safe.x + safe.w) * s;
    tx = minTx <= maxTx ? clamp(tx, minTx, maxTx) : (minTx + maxTx) * 0.5;
    const minTy = desktopTop - safe.y * s;
    const maxTy = desktopBottom - (safe.y + safe.h) * s;
    ty = minTy <= maxTy ? clamp(ty, minTy, maxTy) : (minTy + maxTy) * 0.5;
    return { scale: s, tx, ty };
  }

  const availLeft = Math.min(safe.x, 8);
  const availRight = Math.max(safe.x + safe.w, safe.fullW - 8);
  const availTop = Math.max(safe.y < 32 ? 6 : 44, safe.y - 2);
  const availBottom = Math.min(safe.fullH - 8, safe.y + safe.h + 2);
  const maxScaleX = Math.max(1.0, (availRight - availLeft) / Math.max(1, safe.w));
  const maxScaleY = Math.max(1.0, (availBottom - availTop) / Math.max(1, safe.h));
  const s = clamp(camera.scale, 1.0, Math.min(1.85, maxScaleX, maxScaleY));
  let tx = safe.cx - pivotX * s;
  let ty = safe.cy - pivotY * s;

  const minTx = availLeft - safe.x * s;
  const maxTx = availRight - (safe.x + safe.w) * s;
  tx = minTx <= maxTx ? clamp(tx, minTx, maxTx) : (minTx + maxTx) * 0.5;

  const minTy = availTop - safe.y * s;
  const maxTy = availBottom - (safe.y + safe.h) * s;
  ty = minTy <= maxTy ? clamp(ty, minTy, maxTy) : (minTy + maxTy) * 0.5;

  return { scale: s, tx, ty };
}

interface TrackedPointer {
  sx: number;
  sy: number;
  pointerType: string;
}

type GestureState =
  | { kind: "idle" }
  | {
      kind: "handle";
      pointerId: number;
      handleId: string;
      downSx: number;
      downSy: number;
      dragged: boolean;
      lastWorld: { x: number; y: number };
    }
  | {
      kind: "pan";
      pointerId: number;
      pointerType: string;
      downSx: number;
      downSy: number;
      downTs: number;
      anchorSx: number;
      anchorSy: number;
      startTx: number;
      startTy: number;
      movedMaxPx: number;
      panned: boolean;
      tapEligible: boolean;
    }
  | {
      kind: "pinch";
      idA: number;
      idB: number;
      startDist: number;
      startScale: number;
      anchorWorldX: number;
      anchorWorldY: number;
    };

function getSlopPx(pointerType: string): number {
  if (pointerType === "touch") return 11;
  if (pointerType === "pen") return 7;
  return 5;
}

export function DraftingCanvas<S = any>({
  lab,
  simRef,
  params,
  stepIndex,
  playing,
  speed,
  timeRef,
  rightOpen,
  mode,
  bottomClearance = 116,
  hudInsets,
  camera,
  pageKey,
  zoomControlRef,
  onZoomChange,
  visibleLayers,
  canvasStage,
  focusHandles,
  spotlightHandle = null,
  goalMet = false,
  mobileScroll = false,
  onInteraction,
  onPointerAction,
  onSetParam
}: DraftingCanvasProps<S>) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const mobileScrollRef = useRef(mobileScroll);
  mobileScrollRef.current = mobileScroll;
  const sizeRef = useRef({ w: 1440, h: 900, dpr: 1 });
  const paramsRef = useRef(params);
  paramsRef.current = params;

  const stepIndexRef = useRef(stepIndex);
  stepIndexRef.current = stepIndex;

  const playingRef = useRef(playing);
  playingRef.current = playing;

  const speedRef = useRef(speed);
  speedRef.current = speed;

  const labRef = useRef(lab);
  labRef.current = lab;

  const layoutRef = useRef({
    rightOpen,
    mode,
    bottomClearance,
    hudInsets,
    camera
  });
  layoutRef.current = {
    rightOpen,
    mode,
    bottomClearance,
    hudInsets,
    camera
  };

  const stageRef = useRef({
    mode,
    visibleLayers,
    canvasStage,
    focusHandles,
    spotlightHandle,
    goalMet
  });
  stageRef.current = {
    mode,
    visibleLayers,
    canvasStage,
    focusHandles,
    spotlightHandle,
    goalMet
  };

  const camRef = useRef<CameraState>({ scale: 1, tx: 0, ty: 0 });
  const camTargetRef = useRef<CameraState>({ scale: 1, tx: 0, ty: 0 });
  const camInitSlugRef = useRef<string>("");
  const userOverrideRef = useRef(false);
  const lastReportedZoomRef = useRef({ pct: 100, overridden: false });

  const onZoomChangeRef = useRef(onZoomChange);
  onZoomChangeRef.current = onZoomChange;

  const onInteractionRef = useRef(onInteraction);
  onInteractionRef.current = onInteraction;

  const onPointerActionRef = useRef(onPointerAction);
  onPointerActionRef.current = onPointerAction;

  const onSetParamRef = useRef(onSetParam);
  onSetParamRef.current = onSetParam;

  const hoveredHandleRef = useRef<string | null>(null);
  const activeHandleRef = useRef<string | null>(null);
  const pointersRef = useRef<Map<number, TrackedPointer>>(new Map());
  const gestureRef = useRef<GestureState>({ kind: "idle" });
  const isTouchModalityRef = useRef<boolean>(
    typeof window !== "undefined" &&
      Boolean(window.matchMedia?.("(pointer: coarse)")?.matches)
  );
  const [cursorMode, setCursorMode] = useState<"default" | "grab" | "grabbing">(
    "default"
  );

  // Reset user zoom/pan override when navigating pages, labs, or modes
  useEffect(() => {
    userOverrideRef.current = false;
  }, [pageKey, lab.slug, mode]);

  const getCurrentSafe = (): SafeRect => {
    const { w, h } = sizeRef.current;
    const {
      rightOpen: ro,
      mode: m,
      bottomClearance: bc,
      hudInsets: hi
    } = layoutRef.current;
    return computeSafeRect(
      w,
      h,
      ro,
      m,
      bc,
      hi,
      Boolean(layoutRef.current.camera?.allowBleed)
    );
  };

  // Expose zoomBy / resetZoom controls to parent workspace
  useEffect(() => {
    if (!zoomControlRef) return;
    zoomControlRef.current = {
      zoomBy: (factor: number) => {
        const safe = getCurrentSafe();
        const cur = camTargetRef.current;
        const nextScale = clamp(cur.scale * factor, 0.55, 4.0);
        const wx = (safe.cx - cur.tx) / cur.scale;
        const wy = (safe.cy - cur.ty) / cur.scale;
        userOverrideRef.current = true;
        camTargetRef.current = {
          scale: nextScale,
          tx: safe.cx - wx * nextScale,
          ty: safe.cy - wy * nextScale
        };
        const base = computeTargetCamera(
          safe,
          layoutRef.current.mode,
          layoutRef.current.camera,
          layoutRef.current.bottomClearance
        );
        const targetPct = Math.round((nextScale / Math.max(0.1, base.scale)) * 100);
        lastReportedZoomRef.current = { pct: targetPct, overridden: true };
        onZoomChangeRef.current?.(targetPct, true);
      },
      resetZoom: () => {
        userOverrideRef.current = false;
        const safe = getCurrentSafe();
        camTargetRef.current = computeTargetCamera(
          safe,
          layoutRef.current.mode,
          layoutRef.current.camera,
          layoutRef.current.bottomClearance
        );
        lastReportedZoomRef.current = { pct: 100, overridden: false };
        onZoomChangeRef.current?.(100, false);
      }
    };
    return () => {
      if (zoomControlRef) zoomControlRef.current = null;
    };
  }, [zoomControlRef]);

  // Native wheel / Mac trackpad pinch zoom (centered on cursor)
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const handleWheel = (e: WheelEvent) => {
      if (mobileScrollRef.current && !e.ctrlKey && !e.metaKey) return;
      e.preventDefault();
      const rect = canvas.getBoundingClientRect();
      const sx = e.clientX - rect.left;
      const sy = e.clientY - rect.top;
      const normDelta =
        e.deltaMode === 1
          ? e.deltaY * 18
          : e.deltaMode === 2
          ? e.deltaY * 320
          : e.deltaY;
      const sensitivity = e.ctrlKey ? 0.0085 : 0.0018;
      const factor = Math.exp(-normDelta * sensitivity);

      const cur = camTargetRef.current;
      const nextScale = clamp(cur.scale * factor, 0.55, 4.0);
      const wx = (sx - cur.tx) / cur.scale;
      const wy = (sy - cur.ty) / cur.scale;
      userOverrideRef.current = true;
      camTargetRef.current = {
        scale: nextScale,
        tx: sx - wx * nextScale,
        ty: sy - wy * nextScale
      };
    };
    canvas.addEventListener("wheel", handleWheel, { passive: false });
    return () => canvas.removeEventListener("wheel", handleWheel);
  }, []);

  // ResizeObserver for crisp HiDPI rendering
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;

    const updateSize = () => {
      const rect = canvas.getBoundingClientRect();
      const w = Math.max(1, Math.round(rect.width));
      const h = Math.max(1, Math.round(rect.height));
      const dpr = Math.min(window.devicePixelRatio || 1, 2.5);
      sizeRef.current = { w, h, dpr };
      canvas.width = Math.round(w * dpr);
      canvas.height = Math.round(h * dpr);
    };

    updateSize();
    const ro = new ResizeObserver(updateSize);
    ro.observe(canvas);
    window.addEventListener("resize", updateSize);
    return () => {
      ro.disconnect();
      window.removeEventListener("resize", updateSize);
    };
  }, []);

  // 60fps requestAnimationFrame loop with smooth damped camera zoom/pan
  useEffect(() => {
    let rafId = 0;
    let lastTs = performance.now();

    const frame = (now: number) => {
      const rawDt = Math.min(0.05, Math.max(0.001, (now - lastTs) / 1000));
      lastTs = now;

      const currentLab = labRef.current;
      const dt = playingRef.current ? rawDt * speedRef.current : 0;

      if (playingRef.current && currentLab.stepSim) {
        timeRef.current += dt;
        currentLab.stepSim(
          simRef.current,
          dt,
          paramsRef.current,
          timeRef.current
        );
      }

      const canvas = canvasRef.current;
      if (canvas) {
        const ctx = canvas.getContext("2d");
        if (ctx) {
          const { w, h, dpr } = sizeRef.current;
          const {
            rightOpen: ro,
            mode: m,
            bottomClearance: bc,
            hudInsets: hi,
            camera: camCfg
          } = layoutRef.current;
          const safe = computeSafeRect(
            w,
            h,
            ro,
            m,
            bc,
            hi,
            Boolean(camCfg?.allowBleed)
          );
          const baseTarget = computeTargetCamera(safe, m, camCfg, bc);

          // Update camera target only when not overridden by user and not dragging a handle
          if (!userOverrideRef.current && activeHandleRef.current === null) {
            camTargetRef.current = baseTarget;
          }

          if (camInitSlugRef.current !== currentLab.slug) {
            camInitSlugRef.current = currentLab.slug;
            camRef.current = { ...camTargetRef.current };
          } else {
            const damping = userOverrideRef.current ? 18 : 9;
            const alpha = 1 - Math.exp(-rawDt * damping);
            const cur = camRef.current;
            const tgt = camTargetRef.current;
            cur.scale += (tgt.scale - cur.scale) * alpha;
            cur.tx += (tgt.tx - cur.tx) * alpha;
            cur.ty += (tgt.ty - cur.ty) * alpha;
            if (Math.abs(tgt.scale - cur.scale) < 0.0005) cur.scale = tgt.scale;
            if (Math.abs(tgt.tx - cur.tx) < 0.05) cur.tx = tgt.tx;
            if (Math.abs(tgt.ty - cur.ty) < 0.05) cur.ty = tgt.ty;
          }

          const cam = camRef.current;
          const desiredTouchAction =
            !mobileScrollRef.current || userOverrideRef.current || cam.scale > 1.02
              ? "none"
              : "pan-y";
          if (canvas.style.touchAction !== desiredTouchAction) {
            canvas.style.touchAction = desiredTouchAction;
          }
          const relPct = Math.round((cam.scale / Math.max(0.1, baseTarget.scale)) * 100);
          const overridden = userOverrideRef.current;
          if (
            Math.abs(relPct - lastReportedZoomRef.current.pct) >= 1 ||
            overridden !== lastReportedZoomRef.current.overridden
          ) {
            lastReportedZoomRef.current = { pct: relPct, overridden };
            onZoomChangeRef.current?.(relPct, overridden);
          }

          const worldX0 = -cam.tx / cam.scale - 64;
          const worldY0 = -cam.ty / cam.scale - 64;
          const worldW = w / cam.scale + 128;
          const worldH = h / cam.scale + 128;

          ctx.save();
          ctx.setTransform(
            dpr * cam.scale,
            0,
            0,
            dpr * cam.scale,
            dpr * cam.tx,
            dpr * cam.ty
          );

          setCanvasPointerModality(isTouchModalityRef.current, cam.scale);
          const drawCtx = wrapCanvasContextForTheme(ctx);
          drawPaperGrid(drawCtx, worldW, worldH, 32, worldX0, worldY0);

          const stage = stageRef.current;
          const state: LabRenderState<S> = {
            sim: simRef.current,
            params: paramsRef.current,
            stepIndex: stepIndexRef.current,
            time: timeRef.current,
            dt,
            playing: playingRef.current,
            hoveredHandle: hoveredHandleRef.current,
            activeHandle: activeHandleRef.current,
            mode: stage.mode,
            visibleLayers: stage.visibleLayers,
            canvasStage: stage.canvasStage,
            focusHandles: stage.focusHandles,
            spotlightHandle: stage.spotlightHandle,
            goalMet: stage.goalMet,
            isCoarsePointer: isTouchModalityRef.current,
            cameraScale: cam.scale
          };

          currentLab.draw(drawCtx, safe, state);

          if (
            stage.mode === "guided" &&
            !stage.goalMet &&
            stage.spotlightHandle &&
            currentLab.getHandles
          ) {
            const handles = currentLab.getHandles(safe, state);
            const target = handles.find((item) => item.id === stage.spotlightHandle);
            if (target) {
              const pulseTime =
                playingRef.current && currentLab.stepSim
                  ? timeRef.current
                  : now * 0.001;
              drawSpotlightRing(
                drawCtx,
                target.x,
                target.y,
                pulseTime,
                undefined,
                target.radius ?? 8
              );
            }
          }

          ctx.restore();
        }
      }

      rafId = requestAnimationFrame(frame);
    };

    rafId = requestAnimationFrame(frame);
    return () => cancelAnimationFrame(rafId);
  }, [simRef, timeRef]);

  const getCurrentHandles = (safe: SafeRect): DragHandle[] => {
    const currentLab = labRef.current;
    if (!currentLab.getHandles) return [];
    const stage = stageRef.current;
    const state: LabRenderState<S> = {
      sim: simRef.current,
      params: paramsRef.current,
      stepIndex: stepIndexRef.current,
      time: timeRef.current,
      dt: 0,
      playing: playingRef.current,
      hoveredHandle: hoveredHandleRef.current,
      activeHandle: activeHandleRef.current,
      mode: stage.mode,
      visibleLayers: stage.visibleLayers,
      canvasStage: stage.canvasStage,
      focusHandles: stage.focusHandles,
      spotlightHandle: stage.spotlightHandle,
      goalMet: stage.goalMet
    };
    return currentLab.getHandles(safe, state);
  };

  const getScreenCoords = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    return {
      sx: e.clientX - rect.left,
      sy: e.clientY - rect.top
    };
  };

  const screenToWorld = (sx: number, sy: number) => {
    const cam = camRef.current;
    return {
      x: (sx - cam.tx) / cam.scale,
      y: (sy - cam.ty) / cam.scale
    };
  };

  // Coordinate vertical page scrolling against handle drags and pinch zoom on mobile scroll stages
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;

    const handleTouchStart = (ev: TouchEvent) => {
      if (!mobileScrollRef.current) return;
      if (ev.touches.length >= 2 || userOverrideRef.current || camRef.current.scale > 1.02) {
        ev.preventDefault();
        return;
      }
      if (ev.touches.length === 1) {
        const touch = ev.touches[0];
        const rect = canvas.getBoundingClientRect();
        const sx = touch.clientX - rect.left;
        const sy = touch.clientY - rect.top;
        const { x, y } = screenToWorld(sx, sy);
        const safe = getCurrentSafe();
        const handles = getCurrentHandles(safe);
        const stage = stageRef.current;
        const hit = hitHandleForPointer(
          handles,
          x,
          y,
          camRef.current.scale,
          "touch",
          stage.mode === "guided" && !stage.goalMet ? stage.spotlightHandle : null
        );
        if (hit) ev.preventDefault();
      }
    };

    const handleTouchMove = (ev: TouchEvent) => {
      if (!mobileScrollRef.current) return;
      if (
        ev.touches.length >= 2 ||
        gestureRef.current.kind === "handle" ||
        gestureRef.current.kind === "pinch" ||
        userOverrideRef.current ||
        camRef.current.scale > 1.02
      ) {
        ev.preventDefault();
      }
    };

    canvas.addEventListener("touchstart", handleTouchStart, { passive: false });
    canvas.addEventListener("touchmove", handleTouchMove, { passive: false });
    return () => {
      canvas.removeEventListener("touchstart", handleTouchStart);
      canvas.removeEventListener("touchmove", handleTouchMove);
    };
  }, []);

  const reportZoomNow = (scale: number) => {
    const safe = getCurrentSafe();
    const base = computeTargetCamera(
      safe,
      layoutRef.current.mode,
      layoutRef.current.camera,
      layoutRef.current.bottomClearance
    );
    const pct = Math.round((scale / Math.max(0.1, base.scale)) * 100);
    lastReportedZoomRef.current = { pct, overridden: true };
    onZoomChangeRef.current?.(pct, true);
  };

  const enterPinchGesture = () => {
    const entries = Array.from(pointersRef.current.entries());
    if (entries.length < 2) return;
    const [[idA, pA], [idB, pB]] = entries;
    const midX = (pA.sx + pB.sx) * 0.5;
    const midY = (pA.sy + pB.sy) * 0.5;
    const startDist = Math.max(12, Math.hypot(pB.sx - pA.sx, pB.sy - pA.sy));
    const cam = camRef.current;
    activeHandleRef.current = null;
    hoveredHandleRef.current = null;
    setCursorMode("grabbing");
    gestureRef.current = {
      kind: "pinch",
      idA,
      idB,
      startDist,
      startScale: cam.scale,
      anchorWorldX: (midX - cam.tx) / cam.scale,
      anchorWorldY: (midY - cam.ty) / cam.scale
    };
  };

  const handlePointerDown = (e: React.PointerEvent<HTMLCanvasElement>) => {
    if (e.pointerType === "mouse" && e.button !== 0) return;
    isTouchModalityRef.current = e.pointerType === "touch";

    const { sx, sy } = getScreenCoords(e);
    const pointers = pointersRef.current;
    const gesture = gestureRef.current;

    // Ignore stray second finger while an active handle drag has already moved
    if (pointers.size >= 1 && gesture.kind === "handle" && gesture.dragged) {
      return;
    }

    pointers.set(e.pointerId, { sx, sy, pointerType: e.pointerType });

    if (pointers.size >= 2) {
      try {
        e.currentTarget.setPointerCapture(e.pointerId);
      } catch {
        // Ignore synthetic events without active pointer id
      }
      enterPinchGesture();
      return;
    }

    const { x, y } = screenToWorld(sx, sy);
    const safe = getCurrentSafe();
    const handles = getCurrentHandles(safe);
    const stage = stageRef.current;
    const hit = hitHandleForPointer(
      handles,
      x,
      y,
      camRef.current.scale,
      e.pointerType,
      stage.mode === "guided" && !stage.goalMet ? stage.spotlightHandle : null
    );

    const allowScrollPassThrough =
      mobileScrollRef.current &&
      e.pointerType === "touch" &&
      !hit &&
      pointers.size < 2 &&
      !userOverrideRef.current &&
      camRef.current.scale <= 1.02;

    if (!allowScrollPassThrough) {
      try {
        e.currentTarget.setPointerCapture(e.pointerId);
      } catch {
        // Ignore synthetic events without active pointer id
      }
    }

    if (hit) {
      activeHandleRef.current = hit.id;
      hoveredHandleRef.current = e.pointerType === "touch" ? null : hit.id;
      gestureRef.current = {
        kind: "handle",
        pointerId: e.pointerId,
        handleId: hit.id,
        downSx: sx,
        downSy: sy,
        dragged: false,
        lastWorld: { x, y }
      };
      setCursorMode("grabbing");
      onPointerActionRef.current?.();
      onInteractionRef.current();
    } else {
      camTargetRef.current = { ...camRef.current };
      gestureRef.current = {
        kind: "pan",
        pointerId: e.pointerId,
        pointerType: e.pointerType,
        downSx: sx,
        downSy: sy,
        downTs: performance.now(),
        anchorSx: sx,
        anchorSy: sy,
        startTx: camRef.current.tx,
        startTy: camRef.current.ty,
        movedMaxPx: 0,
        panned: false,
        tapEligible: true
      };
    }
  };

  const handlePointerMove = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const { sx, sy } = getScreenCoords(e);
    const pointers = pointersRef.current;
    if (pointers.has(e.pointerId)) {
      pointers.set(e.pointerId, { sx, sy, pointerType: e.pointerType });
    }

    const gesture = gestureRef.current;

    if (gesture.kind === "pinch") {
      if (!pointers.has(gesture.idA) || !pointers.has(gesture.idB)) {
        if (pointers.size >= 2) enterPinchGesture();
        return;
      }
      const pA = pointers.get(gesture.idA)!;
      const pB = pointers.get(gesture.idB)!;
      const midX = (pA.sx + pB.sx) * 0.5;
      const midY = (pA.sy + pB.sy) * 0.5;
      const dist = Math.max(12, Math.hypot(pB.sx - pA.sx, pB.sy - pA.sy));
      const nextScale = clamp(
        gesture.startScale * (dist / gesture.startDist),
        0.55,
        4.0
      );
      const nextTx = midX - gesture.anchorWorldX * nextScale;
      const nextTy = midY - gesture.anchorWorldY * nextScale;
      userOverrideRef.current = true;
      camRef.current = { scale: nextScale, tx: nextTx, ty: nextTy };
      camTargetRef.current = { scale: nextScale, tx: nextTx, ty: nextTy };
      reportZoomNow(nextScale);
      return;
    }

    if (gesture.kind === "handle") {
      if (e.pointerId !== gesture.pointerId) return;
      if (Math.hypot(sx - gesture.downSx, sy - gesture.downSy) >= 4) {
        gesture.dragged = true;
      }
      const clampedSx = clamp(sx, 12, Math.max(12, sizeRef.current.w - 12));
      const clampedSy = clamp(sy, 12, Math.max(12, sizeRef.current.h - 12));
      const { x, y } = screenToWorld(clampedSx, clampedSy);
      const dx = x - gesture.lastWorld.x;
      const dy = y - gesture.lastWorld.y;
      gesture.lastWorld = { x, y };
      const safe = getCurrentSafe();
      labRef.current.onDrag?.(
        gesture.handleId,
        {
          x,
          y,
          dx,
          dy,
          safe,
          params: paramsRef.current,
          time: timeRef.current,
          pointerType: e.pointerType,
          setParam: (k, v) => {
            paramsRef.current = { ...paramsRef.current, [k]: v };
            onSetParamRef.current?.(k, v);
          }
        },
        simRef.current
      );
      onPointerActionRef.current?.();
      onInteractionRef.current();
      return;
    }

    if (gesture.kind === "pan") {
      if (e.pointerId !== gesture.pointerId) return;
      const slop = getSlopPx(gesture.pointerType);
      const dist = Math.hypot(sx - gesture.downSx, sy - gesture.downSy);
      gesture.movedMaxPx = Math.max(gesture.movedMaxPx, dist);
      if (
        mobileScrollRef.current &&
        gesture.pointerType === "touch" &&
        !userOverrideRef.current &&
        camRef.current.scale <= 1.02
      ) {
        if (gesture.movedMaxPx >= slop) {
          gesture.tapEligible = false;
        }
        return;
      }
      if (!gesture.panned && gesture.movedMaxPx >= slop) {
        gesture.panned = true;
        gesture.tapEligible = false;
        gesture.anchorSx = sx;
        gesture.anchorSy = sy;
        gesture.startTx = camRef.current.tx;
        gesture.startTy = camRef.current.ty;
        setCursorMode("grabbing");
      }
      if (gesture.panned) {
        userOverrideRef.current = true;
        const nextTx = gesture.startTx + (sx - gesture.anchorSx);
        const nextTy = gesture.startTy + (sy - gesture.anchorSy);
        camRef.current.tx = nextTx;
        camRef.current.ty = nextTy;
        camTargetRef.current.tx = nextTx;
        camTargetRef.current.ty = nextTy;
      }
      return;
    }

    // Idle hover (mouse/pen only)
    if (e.pointerType === "touch") return;
    isTouchModalityRef.current = false;
    const { x, y } = screenToWorld(sx, sy);
    const safe = getCurrentSafe();
    const handles = getCurrentHandles(safe);
    const hit = hitHandleForPointer(
      handles,
      x,
      y,
      camRef.current.scale,
      e.pointerType
    );
    const nextHover = hit ? hit.id : null;
    if (nextHover !== hoveredHandleRef.current) {
      hoveredHandleRef.current = nextHover;
      setCursorMode(nextHover ? "grab" : "default");
    }
  };

  const finishPointer = (
    e: React.PointerEvent<HTMLCanvasElement>,
    isCancel: boolean
  ) => {
    const { sx, sy } = getScreenCoords(e);
    const pointers = pointersRef.current;
    const gesture = gestureRef.current;

    pointers.delete(e.pointerId);
    try {
      if (e.currentTarget.hasPointerCapture(e.pointerId)) {
        e.currentTarget.releasePointerCapture(e.pointerId);
      }
    } catch {
      // Ignore synthetic events without active pointer capture
    }

    // 2+ remaining fingers -> continue pinch cleanly
    if (pointers.size >= 2) {
      enterPinchGesture();
      return;
    }

    // 2 -> 1 finger lift -> demote seamlessly to non-tappable pan
    if (pointers.size === 1) {
      if (gesture.kind === "handle" && e.pointerId === gesture.pointerId) {
        activeHandleRef.current = null;
        onPointerActionRef.current?.();
        onInteractionRef.current();
      }
      if (gesture.kind !== "handle" || e.pointerId === gesture.pointerId) {
        const [[remId, rem]] = Array.from(pointers.entries());
        gestureRef.current = {
          kind: "pan",
          pointerId: remId,
          pointerType: rem.pointerType,
          downSx: rem.sx,
          downSy: rem.sy,
          downTs: 0,
          anchorSx: rem.sx,
          anchorSy: rem.sy,
          startTx: camRef.current.tx,
          startTy: camRef.current.ty,
          movedMaxPx: Infinity,
          panned: true,
          tapEligible: false
        };
      }
      return;
    }

    // Last finger lifted
    if (gesture.kind === "handle" && e.pointerId === gesture.pointerId) {
      activeHandleRef.current = null;
      onPointerActionRef.current?.();
      onInteractionRef.current();
    }

    const canTap =
      !isCancel &&
      gesture.kind === "pan" &&
      e.pointerId === gesture.pointerId &&
      gesture.tapEligible &&
      !gesture.panned &&
      gesture.movedMaxPx < getSlopPx(gesture.pointerType) &&
      performance.now() - gesture.downTs < 550;

    gestureRef.current = { kind: "idle" };

    if (e.pointerType === "touch") {
      hoveredHandleRef.current = null;
      setCursorMode("default");
    } else {
      const { x, y } = screenToWorld(sx, sy);
      const safe = getCurrentSafe();
      const handles = getCurrentHandles(safe);
      const hit = hitHandleForPointer(
        handles,
        x,
        y,
        camRef.current.scale,
        e.pointerType
      );
      hoveredHandleRef.current = hit ? hit.id : null;
      setCursorMode(hit ? "grab" : "default");
    }

    if (canTap && labRef.current.onClick) {
      const { x, y } = screenToWorld(sx, sy);
      const safe = getCurrentSafe();
      const res = labRef.current.onClick(
        {
          x,
          y,
          dx: 0,
          dy: 0,
          safe,
          params: paramsRef.current,
          time: timeRef.current,
          pointerType: e.pointerType
        },
        simRef.current
      );
      if (res !== false) {
        onPointerActionRef.current?.();
        onInteractionRef.current();
      }
    }
  };

  const handlePointerUp = (e: React.PointerEvent<HTMLCanvasElement>) => {
    finishPointer(e, false);
  };

  const handlePointerCancel = (e: React.PointerEvent<HTMLCanvasElement>) => {
    finishPointer(e, true);
  };

  const handlePointerLeave = (e: React.PointerEvent<HTMLCanvasElement>) => {
    if (
      e.pointerType !== "touch" &&
      gestureRef.current.kind === "idle" &&
      pointersRef.current.size === 0
    ) {
      hoveredHandleRef.current = null;
      setCursorMode("default");
    }
  };

  return (
    <canvas
      ref={canvasRef}
      className="pe-canvas"
      role="application"
      aria-label={`${lab.title} interactive simulation canvas`}
      style={{ cursor: cursorMode, touchAction: mobileScroll ? "pan-y" : "none" }}
      onPointerDown={handlePointerDown}
      onPointerMove={handlePointerMove}
      onPointerUp={handlePointerUp}
      onPointerCancel={handlePointerCancel}
      onLostPointerCapture={handlePointerCancel}
      onPointerLeave={handlePointerLeave}
    />
  );
}
