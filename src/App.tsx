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

function readSlugFromHash(): string | null {
  if (typeof window === "undefined") return null;
  const h = window.location.hash;
  const m = /^#(?:\/?lab\/|lab=)([a-zA-Z0-9_-]+)$/.exec(h);
  return m ? m[1] : null;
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

  const [activeSlug, setActiveSlug] = useState<string | null>(() => {
    const slug = readSlugFromHash();
    return slug && getLabBySlug(slug) ? slug : null;
  });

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
    setActiveSlug(slug);
    if (
      window.location.hash !== `#lab=${slug}` &&
      window.location.hash !== `#/lab/${slug}`
    ) {
      window.location.hash = `#lab=${slug}`;
    }
  }, []);

  const backToMap = useCallback(() => {
    setActiveSlug(null);
    if (window.location.hash) {
      window.location.hash = "#/";
    }
  }, []);

  useEffect(() => {
    const onHashChange = () => {
      const slug = readSlugFromHash();
      if (slug && getLabBySlug(slug)) {
        setActiveSlug(slug);
      } else {
        setActiveSlug(null);
      }
    };
    window.addEventListener("hashchange", onHashChange);
    return () => window.removeEventListener("hashchange", onHashChange);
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
