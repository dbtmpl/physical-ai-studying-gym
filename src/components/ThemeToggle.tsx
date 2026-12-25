import React from "react";
import { setCanvasTheme } from "./canvasPrimitives";

export type ThemeMode = "light" | "dark";

export const THEME_STORAGE_KEY = "physical-ai-studying-gym:theme:v1";

export function readInitialTheme(): ThemeMode {
  if (typeof window === "undefined") return "light";
  try {
    return window.localStorage.getItem(THEME_STORAGE_KEY) === "dark"
      ? "dark"
      : "light";
  } catch {
    return "light";
  }
}

export function applyThemeToDomAndCanvas(theme: ThemeMode): void {
  setCanvasTheme(theme);
  if (typeof document !== "undefined") {
    document.documentElement.dataset.theme = theme;
    document.documentElement.style.colorScheme = theme;
  }
  if (typeof window !== "undefined") {
    try {
      window.localStorage.setItem(THEME_STORAGE_KEY, theme);
    } catch {
      // Ignore storage quota or privacy-mode errors
    }
  }
}

export function getPillarAccent(
  color: string | undefined,
  theme: ThemeMode
): string {
  if (theme !== "dark") return color ?? "#0f172a";
  const key = (color ?? "#0f172a").toLowerCase();
  switch (key) {
    case "#0f172a":
      return "#cbd5e1";
    case "#2a78d6":
      return "#60a5fa";
    case "#6250d6":
      return "#a78bfa";
    case "#6366f1":
      return "#818cf8";
    case "#eb6834":
      return "#fb923c";
    default:
      return color ?? "#cbd5e1";
  }
}

export function getPillarSolidBg(
  color: string | undefined,
  theme: ThemeMode
): string {
  if (theme !== "dark") return color ?? "#0f172a";
  return (color ?? "#0f172a").toLowerCase() === "#0f172a"
    ? "#334155"
    : color ?? "#334155";
}

export interface ThemeToggleProps {
  theme: ThemeMode;
  onToggle: () => void;
}

export const ThemeToggle: React.FC<ThemeToggleProps> = ({
  theme,
  onToggle
}) => {
  const isDark = theme === "dark";
  const label = isDark ? "Switch to light mode" : "Switch to dark mode";
  return (
    <button
      type="button"
      className="pe-theme-toggle"
      onClick={onToggle}
      aria-label={label}
      title={label}
      data-theme-current={theme}
    >
      {isDark ? (
        <svg
          width="16"
          height="16"
          viewBox="0 0 24 24"
          fill="none"
          stroke="currentColor"
          strokeWidth="2"
          strokeLinecap="round"
          strokeLinejoin="round"
          aria-hidden="true"
        >
          <circle cx="12" cy="12" r="4.5" />
          <path d="M12 2v2.2M12 19.8V22M4.93 4.93l1.56 1.56M17.51 17.51l1.56 1.56M2 12h2.2M19.8 12H22M4.93 19.07l1.56-1.56M17.51 6.49l1.56-1.56" />
        </svg>
      ) : (
        <svg
          width="16"
          height="16"
          viewBox="0 0 24 24"
          fill="none"
          stroke="currentColor"
          strokeWidth="2"
          strokeLinecap="round"
          strokeLinejoin="round"
          aria-hidden="true"
        >
          <path d="M21 12.79A9 9 0 1 1 11.21 3 7 7 0 0 0 21 12.79z" />
        </svg>
      )}
    </button>
  );
};
