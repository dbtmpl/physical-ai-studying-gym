import React, { useCallback, useEffect, useState } from "react";
import { LabWorkspace } from "./components/LabWorkspace";
import { OverviewMap } from "./components/OverviewMap";
import {
  applyThemeToDomAndCanvas,
  readInitialTheme,
  type ThemeMode
} from "./components/ThemeToggle";
import { ALL_LABS, getLabBySlug } from "./labs/registry";
import type { LabProgress } from "./types/lab";

const PROGRESS_STORAGE_KEY = "physical-ai-studying-gym:progress:v1";
const LEGACY_PROGRESS_STORAGE_KEY = "physical-ai-explorer:progress:v3";

function readRouteFromLocation(): { slug: string | null; slideId: string | null } {
  if (typeof window === "undefined") return { slug: null, slideId: null };

  const h = window.location.hash;
  if (h) {
    const hashMatch =
      /^#(?:\/?lab\/([a-zA-Z0-9_-]+)(?:\/([a-zA-Z0-9_-]+))?|lab=([a-zA-Z0-9_-]+)(?:&slide=([a-zA-Z0-9_-]+))?)$/.exec(
        h
      );
    if (hashMatch) {
      return {
        slug: hashMatch[1] ?? hashMatch[3] ?? null,
        slideId: hashMatch[2] ?? hashMatch[4] ?? null
      };
    }
    if (h === "#/" || h === "#") {
      return { slug: null, slideId: null };
    }
  }

  const sp = new URLSearchParams(window.location.search);
  const slug = sp.get("lab");
  const slideId = sp.get("slide");
  return {
    slug: slug && /^[a-zA-Z0-9_-]+$/.test(slug) ? slug : null,
    slideId: slideId && /^[a-zA-Z0-9_-]+$/.test(slideId) ? slideId : null
  };
}

function buildLabUrl(slug: string, slideId?: string | null): string {
  const sp = new URLSearchParams();
  sp.set("lab", slug);
  if (slideId) sp.set("slide", slideId);
  return `${window.location.pathname}?${sp.toString()}`;
}

function loadProgressMap(): Record<string, LabProgress> {
  try {
    const raw =
      window.localStorage.getItem(PROGRESS_STORAGE_KEY) ??
      window.localStorage.getItem(LEGACY_PROGRESS_STORAGE_KEY);
    if (!raw) return {};
    const parsed = JSON.parse(raw);
    if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) {
      return {};
    }
    const clean: Record<string, LabProgress> = {};
    for (const [slug, val] of Object.entries(parsed)) {
      if (!val || typeof val !== "object") continue;
      const v = val as Partial<LabProgress>;
      clean[slug] = {
        mode: v.mode === "sandbox" ? "sandbox" : "guided",
        currentStepIndex:
          typeof v.currentStepIndex === "number" && Number.isFinite(v.currentStepIndex)
            ? Math.max(0, Math.floor(v.currentStepIndex))
            : 0,
        visitedStepIds: Array.isArray(v.visitedStepIds)
          ? v.visitedStepIds.filter((s): s is string => typeof s === "string")
          : [],
        completedStepIds: Array.isArray(v.completedStepIds)
          ? v.completedStepIds.filter((s): s is string => typeof s === "string")
          : [],
        lessonCompleted: Boolean(v.lessonCompleted)
      };
    }
    return clean;
  } catch {
    return {};
  }
}

export const App: React.FC = () => {
  const [theme, setTheme] = useState<ThemeMode>(() => {
    const initial = readInitialTheme();
    applyThemeToDomAndCanvas(initial);
    return initial;
  });

  useEffect(() => {
    applyThemeToDomAndCanvas(theme);
  }, [theme]);

  const toggleTheme = useCallback(() => {
    const next: ThemeMode = theme === "light" ? "dark" : "light";
    applyThemeToDomAndCanvas(next);
    setTheme(next);
  }, [theme]);

  const [route, setRoute] = useState<{ slug: string | null; slideId: string | null }>(
    () => {
      const initial = readRouteFromLocation();
      return initial.slug && getLabBySlug(initial.slug)
        ? initial
        : { slug: null, slideId: null };
    }
  );
  const activeSlug = route.slug;

  const [progressBySlug, setProgressBySlug] = useState<
    Record<string, LabProgress>
  >(() => loadProgressMap());

  const handleProgressChange = useCallback(
    (slug: string, progress: LabProgress) => {
      setProgressBySlug((prev) => {
        const existing = prev[slug];
        if (
          existing &&
          existing.mode === progress.mode &&
          existing.currentStepIndex === progress.currentStepIndex &&
          existing.lessonCompleted === progress.lessonCompleted &&
          existing.visitedStepIds.length === progress.visitedStepIds.length &&
          existing.completedStepIds.length === progress.completedStepIds.length
        ) {
          return prev;
        }
        const next = { ...prev, [slug]: progress };
        try {
          window.localStorage.setItem(
            PROGRESS_STORAGE_KEY,
            JSON.stringify(next)
          );
        } catch {
          // Ignore storage quota errors
        }
        return next;
      });
    },
    []
  );

  const openLab = useCallback((slug: string) => {
    const target = getLabBySlug(slug);
    if (!target) return;
    setRoute({ slug, slideId: null });
    const nextUrl = buildLabUrl(slug);
    const currentUrl =
      window.location.pathname + window.location.search + window.location.hash;
    if (currentUrl !== nextUrl) {
      window.history.pushState(null, "", nextUrl);
    }
  }, []);

  const handleSlideChange = useCallback(
    (slug: string, slideId: string, replace = false) => {
      setRoute((prev) =>
        prev.slug === slug && prev.slideId === slideId
          ? prev
          : { slug, slideId }
      );
      const nextUrl = buildLabUrl(slug, slideId);
      const currentUrl =
        window.location.pathname + window.location.search + window.location.hash;
      if (currentUrl !== nextUrl) {
        if (replace) {
          window.history.replaceState(null, "", nextUrl);
        } else {
          window.history.pushState(null, "", nextUrl);
        }
      }
    },
    []
  );

  const backToMap = useCallback(() => {
    setRoute({ slug: null, slideId: null });
    const nextUrl = window.location.pathname;
    const currentUrl =
      window.location.pathname + window.location.search + window.location.hash;
    if (currentUrl !== nextUrl) {
      window.history.pushState(null, "", nextUrl);
    }
  }, []);

  useEffect(() => {
    const syncFromLocation = () => {
      const next = readRouteFromLocation();
      if (next.slug && getLabBySlug(next.slug)) {
        setRoute(next);
      } else {
        setRoute({ slug: null, slideId: null });
      }
    };
    window.addEventListener("hashchange", syncFromLocation);
    window.addEventListener("popstate", syncFromLocation);
    return () => {
      window.removeEventListener("hashchange", syncFromLocation);
      window.removeEventListener("popstate", syncFromLocation);
    };
  }, []);

  const activeLab = activeSlug ? getLabBySlug(activeSlug) : undefined;

  if (activeLab) {
    return (
      <LabWorkspace
        key={activeLab.slug}
        lab={activeLab}
        allLabs={ALL_LABS}
        onSelectLab={openLab}
        onBackToMap={backToMap}
        initialProgress={progressBySlug[activeLab.slug]}
        onProgressChange={handleProgressChange}
        requestedSlideId={route.slideId}
        onSlideChange={handleSlideChange}
        theme={theme}
        onToggleTheme={toggleTheme}
      />
    );
  }

  return (
    <OverviewMap
      labs={ALL_LABS}
      progressBySlug={progressBySlug}
      onOpenLab={openLab}
      theme={theme}
      onToggleTheme={toggleTheme}
    />
  );
};
