import React, { useEffect, useMemo, useRef, useState } from "react";
import { CITATIONS } from "../data/citations";
import { CURRICULUM_BY_SLUG, getPillarTracks } from "../data/curriculum";
import { PILLAR_EDGES, SECTION_BY_ID, SECTIONS } from "../data/pillars";
import type { LabDefinition, LabProgress, LabTag, PillarId } from "../types/lab";
import { LabPreviewSvg } from "./LabPreviewSvg";
import { drawPaperGrid } from "./canvasPrimitives";
import { getLessonPageIds } from "../utils/lessonPages";

export interface OverviewMapProps {
  labs: LabDefinition[];
  progressBySlug: Record<string, LabProgress>;
  onOpenLab: (slug: string) => void;
}

const FILTER_TAGS: LabTag[] = [
  "Physics Theory",
  "ML Architecture",
  "Robotics",
  "Foundational",
  "2026 Frontier"
];

interface NodeBox {
  id: PillarId;
  x: number;
  y: number;
  w: number;
  h: number;
}

const STAGE_W = 1140;
const STAGE_H = 616;

const NODE_LAYOUT: Record<PillarId, NodeBox> = {
  foundations: { id: "foundations", x: 370, y: 14, w: 400, h: 108 },
  pillar1: { id: "pillar1", x: 56, y: 162, w: 368, h: 108 },
  pillar2: { id: "pillar2", x: 56, y: 318, w: 368, h: 108 },
  pillar3: { id: "pillar3", x: 56, y: 474, w: 368, h: 108 },
  pillar4: { id: "pillar4", x: 716, y: 212, w: 368, h: 108 },
  pillar5: { id: "pillar5", x: 716, y: 396, w: 368, h: 108 }
};

function getLabMastery(lab: LabDefinition, progress?: LabProgress) {
  const totalSteps = getLessonPageIds(lab).length;
  const completedCount = progress?.completedStepIds.length ?? 0;
  const visitedCount = progress?.visitedStepIds.length ?? 0;
  const mastered = Boolean(
    progress?.lessonCompleted || (totalSteps > 0 && completedCount >= totalSteps)
  );
  const inProgress = !mastered && (visitedCount > 0 || completedCount > 0);
  return {
    mastered,
    inProgress,
    completedCount,
    totalSteps
  };
}

export const OverviewMap: React.FC<OverviewMapProps> = ({
  labs,
  progressBySlug,
  onOpenLab
}) => {
  const [selectedTag, setSelectedTag] = useState<LabTag | "all">("all");
  const [search, setSearch] = useState("");
  const [viewMode, setViewMode] = useState<"map" | "grid">("map");
  const [expandedPillar, setExpandedPillar] = useState<PillarId | null>(null);
  const [showFrontierBox, setShowFrontierBox] = useState(false);
  const [openRefsSlug, setOpenRefsSlug] = useState<string | null>(null);
  const [headerH, setHeaderH] = useState(124);

  const bgCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const headerRef = useRef<HTMLElement | null>(null);
  const trayRef = useRef<HTMLElement | null>(null);

  // Track actual sticky header height for accurate scroll-margin-top
  useEffect(() => {
    const hdr = headerRef.current;
    if (!hdr) return;
    const sync = () => {
      setHeaderH(Math.ceil(hdr.getBoundingClientRect().height) + 12);
    };
    sync();
    const ro = new ResizeObserver(sync);
    ro.observe(hdr);
    window.addEventListener("resize", sync);
    return () => {
      ro.disconnect();
      window.removeEventListener("resize", sync);
    };
  }, []);

  // Escape key closes expanded pillar drawer or open refs list
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key !== "Escape") return;
      if (openRefsSlug) {
        setOpenRefsSlug(null);
      } else if (expandedPillar) {
        setExpandedPillar(null);
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [expandedPillar, openRefsSlug]);

  // Scroll expanded pillar tray into view cleanly after React commit
  useEffect(() => {
    if (!expandedPillar) return;
    const id = requestAnimationFrame(() => {
      trayRef.current?.scrollIntoView({ behavior: "smooth", block: "start" });
    });
    return () => cancelAnimationFrame(id);
  }, [expandedPillar]);

  // Full-window subtle white drafting-paper background canvas
  useEffect(() => {
    const canvas = bgCanvasRef.current;
    if (!canvas) return;
    const draw = () => {
      const w = window.innerWidth;
      const h = window.innerHeight;
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      canvas.width = Math.round(w * dpr);
      canvas.height = Math.round(h * dpr);
      const ctx = canvas.getContext("2d");
      if (!ctx) return;
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      drawPaperGrid(ctx, w, h, 32);
    };
    draw();
    window.addEventListener("resize", draw);
    return () => window.removeEventListener("resize", draw);
  }, []);

  const filteredLabs = useMemo(() => {
    const q = search.trim().toLowerCase();
    return labs.filter((lab) => {
      if (selectedTag !== "all" && !lab.tags.includes(selectedTag)) {
        return false;
      }
      if (!q) return true;
      const meta = CURRICULUM_BY_SLUG[lab.slug];
      const hay = [
        lab.code,
        lab.title,
        lab.shortTitle,
        lab.subtitle,
        lab.controlsSummary,
        meta?.coreInsight ?? "",
        meta?.trackTitle ?? "",
        meta?.motivatedBy?.bridge ?? "",
        ...lab.tags,
        ...lab.landmarkPapers
      ]
        .join(" ")
        .toLowerCase();
      return hay.includes(q);
    });
  }, [labs, selectedTag, search]);

  const labsByPillar = useMemo(() => {
    const map: Record<PillarId, LabDefinition[]> = {
      foundations: [],
      pillar1: [],
      pillar2: [],
      pillar3: [],
      pillar4: [],
      pillar5: []
    };
    for (const lab of labs) {
      map[lab.pillarId].push(lab);
    }
    return map;
  }, [labs]);

  const filteredByPillar = useMemo(() => {
    const map: Record<PillarId, LabDefinition[]> = {
      foundations: [],
      pillar1: [],
      pillar2: [],
      pillar3: [],
      pillar4: [],
      pillar5: []
    };
    for (const lab of filteredLabs) {
      map[lab.pillarId].push(lab);
    }
    return map;
  }, [filteredLabs]);

  const totalCount = labs.length;
  const { masteredCount, inProgressCount } = useMemo(() => {
    let mastered = 0;
    let inProgress = 0;
    for (const lab of labs) {
      const m = getLabMastery(lab, progressBySlug[lab.slug]);
      if (m.mastered) mastered += 1;
      else if (m.inProgress) inProgress += 1;
    }
    return { masteredCount: mastered, inProgressCount: inProgress };
  }, [labs, progressBySlug]);

  const handleSelectPillar = (pid: PillarId) => {
    setExpandedPillar((prev) => (prev === pid ? null : pid));
    setShowFrontierBox(false);
  };

  const handleViewModeChange = (mode: "map" | "grid") => {
    setViewMode(mode);
    window.scrollTo({ top: 0, behavior: "instant" as ScrollBehavior });
  };

  const tagCounts = useMemo(() => {
    const counts: Record<LabTag, number> = {
      "Physics Theory": 0,
      "ML Architecture": 0,
      Robotics: 0,
      Foundational: 0,
      "2026 Frontier": 0
    };
    for (const lab of labs) {
      for (const t of lab.tags) {
        if (t in counts) counts[t] += 1;
      }
    }
    return counts;
  }, [labs]);

  const isFiltering = selectedTag !== "all" || search.trim().length > 0;
  const activeSection =
    expandedPillar &&
    (!isFiltering || filteredByPillar[expandedPillar].length > 0)
      ? SECTION_BY_ID[expandedPillar]
      : null;
  const activeSectionLabs = activeSection
    ? filteredByPillar[activeSection.id]
    : [];

  useEffect(() => {
    if (
      isFiltering &&
      expandedPillar &&
      filteredByPillar[expandedPillar].length === 0
    ) {
      setExpandedPillar(null);
    }
  }, [isFiltering, expandedPillar, filteredByPillar]);

  const visibleSections = useMemo(
    () =>
      isFiltering
        ? SECTIONS.filter((sec) => filteredByPillar[sec.id].length > 0)
        : SECTIONS,
    [isFiltering, filteredByPillar]
  );

  const showGroupA =
    !isFiltering ||
    filteredByPillar.pillar1.length > 0 ||
    filteredByPillar.pillar2.length > 0 ||
    filteredByPillar.pillar3.length > 0;
  const showGroupB =
    !isFiltering ||
    filteredByPillar.pillar4.length > 0 ||
    filteredByPillar.pillar5.length > 0;

  const activeNodeLayout = useMemo<Record<PillarId, NodeBox>>(() => {
    if (!isFiltering) return NODE_LAYOUT;
    const layout: Record<PillarId, NodeBox> = { ...NODE_LAYOUT };
    const leftVisible = (["pillar1", "pillar2", "pillar3"] as PillarId[]).filter(
      (id) => filteredByPillar[id].length > 0
    );
    if (leftVisible.length === 1) {
      layout[leftVisible[0]] = { ...NODE_LAYOUT[leftVisible[0]], y: 212 };
    } else {
      leftVisible.forEach((id, idx) => {
        layout[id] = { ...NODE_LAYOUT[id], y: 176 + idx * 156 };
      });
    }
    const rightVisible = (["pillar4", "pillar5"] as PillarId[]).filter(
      (id) => filteredByPillar[id].length > 0
    );
    rightVisible.forEach((id, idx) => {
      layout[id] = { ...NODE_LAYOUT[id], y: 212 + idx * 184 };
    });
    return layout;
  }, [isFiltering, filteredByPillar]);

  const groupATopPx = useMemo(() => {
    const leftVisible = (["pillar1", "pillar2", "pillar3"] as PillarId[]).filter(
      (id) => !isFiltering || filteredByPillar[id].length > 0
    );
    const firstY = leftVisible.length > 0 ? activeNodeLayout[leftVisible[0]].y : 162;
    return firstY - 26;
  }, [isFiltering, filteredByPillar, activeNodeLayout]);

  const groupBTopPx = useMemo(() => {
    const rightVisible = (["pillar4", "pillar5"] as PillarId[]).filter(
      (id) => !isFiltering || filteredByPillar[id].length > 0
    );
    const firstY = rightVisible.length > 0 ? activeNodeLayout[rightVisible[0]].y : 212;
    return firstY - 26;
  }, [isFiltering, filteredByPillar, activeNodeLayout]);

  const renderLabCard = (lab: LabDefinition) => {
    const sec = SECTION_BY_ID[lab.pillarId];
    const meta = CURRICULUM_BY_SLUG[lab.slug];
    const mastery = getLabMastery(lab, progressBySlug[lab.slug]);

    const refOpen = openRefsSlug === lab.slug;

    return (
      <article
        key={lab.slug}
        className="pe-lab-card"
        style={{ "--pillar-accent": sec?.color ?? "#2a78d6" } as React.CSSProperties}
      >
        <div className="pe-card-top">
          <LabPreviewSvg
            previewKind={lab.previewKind}
            accent={sec?.color ?? "#2a78d6"}
          />
          <div className="pe-card-badges">
            <div className="pe-card-badges-left">
              <span
                className="pe-code-chip"
                style={{
                  color: sec?.color,
                  background: `${sec?.color}12`,
                  borderColor: `${sec?.color}35`
                }}
              >
                {lab.code}
              </span>
              {meta?.isStartHere && (
                <span className="pe-start-here-chip">Start Here</span>
              )}
              {meta && (
                <span className="pe-time-chip">~{meta.estimatedMinutes} min</span>
              )}
            </div>

            {mastery.mastered ? (
              <span className="pe-explored-chip">Mastered ✓</span>
            ) : mastery.inProgress ? (
              <span className="pe-inprogress-chip">
                In Progress · {mastery.completedCount}/{mastery.totalSteps} steps
              </span>
            ) : null}
          </div>
        </div>

        {meta?.motivatedBy && (
          <div className="pe-bridge-line">
            <span>From {meta.motivatedBy.fromCode}</span> → {meta.motivatedBy.bridge}
          </div>
        )}

        <h3 className="pe-card-title">{lab.title}</h3>

        {meta?.coreInsight ? (
          <p className="pe-card-insight">{meta.coreInsight}</p>
        ) : (
          <p className="pe-card-sub">{lab.subtitle}</p>
        )}

        <div className="pe-card-meta-row">
          <div className="pe-card-tags">
            {lab.tags.map((t) => (
              <span key={t} className="pe-tag">
                {t}
              </span>
            ))}
          </div>
          {lab.landmarkPapers.length > 0 && (
            <button
              type="button"
              className={`pe-refs-pill ${refOpen ? "on" : ""}`}
              aria-expanded={refOpen}
              onClick={() =>
                setOpenRefsSlug((prev) => (prev === lab.slug ? null : lab.slug))
              }
            >
              {lab.landmarkPapers.length} refs {refOpen ? "▴" : "▾"}
            </button>
          )}
        </div>

        {refOpen && lab.landmarkPapers.length > 0 && (
          <ul className="pe-card-refs-list" aria-label="Landmark references">
            {lab.landmarkPapers.map((p) => {
              const cite = CITATIONS[p];
              if (!cite) return <li key={p}>@{p}</li>;
              const isExternal = cite.url.startsWith("http");
              return (
                <li key={p}>
                  <a
                    href={cite.url}
                    target={isExternal ? "_blank" : undefined}
                    rel={isExternal ? "noopener noreferrer" : undefined}
                  >
                    {cite.title}
                  </a>{" "}
                  <span>({cite.year})</span>
                </li>
              );
            })}
          </ul>
        )}

        <div className="pe-card-foot">
          <span className="pe-controls-summary">{lab.controlsSummary}</span>
          <button
            type="button"
            className="pe-open-lab-btn"
            style={{ background: sec?.color ?? "#0f172a" }}
            onClick={() => onOpenLab(lab.slug)}
          >
            {mastery.inProgress ? "Resume →" : "Open Lab →"}
          </button>
        </div>
      </article>
    );
  };

  const renderTracks = (pillarId: PillarId, pillarLabs: LabDefinition[]) => {
    const tracks = getPillarTracks(pillarId, pillarLabs);
    return tracks.map((track) => (
      <div key={track.trackIndex} className="pe-track-group">
        <div className="pe-track-head">
          <span className="pe-track-badge">Track {track.trackIndex}</span>
          <h3 className="pe-track-title">{track.trackTitle}</h3>
        </div>
        <div className="pe-tray-cards">
          {track.labs.map(renderLabCard)}
        </div>
      </div>
    ));
  };

  return (
    <div
      className="pe-overview"
      style={{ "--header-h": `${headerH}px` } as React.CSSProperties}
    >
      <canvas ref={bgCanvasRef} className="pe-overview-bg" aria-hidden="true" />

      {/* Sticky Glass Header */}
      <header ref={headerRef} className="pe-header">
        <div className="pe-header-inner">
          <div className="pe-brand-row">
            <div className="pe-brand">
              <span className="pe-brand-mark" aria-hidden="true">
                ∇·Φ
              </span>
              <div>
                <h1 className="pe-brand-title">Physical AI Studying Gym</h1>
                <p className="pe-brand-sub">
                  Interactive Physics, Neural Operators, Differentiable Sim &amp; Embodied Models
                </p>
              </div>
            </div>

            <div className="pe-header-actions">
              <span
                className="pe-progress-pill"
                title={`${masteredCount} mastered · ${inProgressCount} in progress`}
              >
                <b>{masteredCount}</b>/{totalCount}
                <span className="pe-progress-word"> mastered</span>
                {inProgressCount > 0 ? (
                  <span className="pe-progress-active"> · {inProgressCount} active</span>
                ) : null}
              </span>

              <div className="pe-seg pe-view-toggle" role="group" aria-label="View mode">
                <button
                  type="button"
                  aria-pressed={viewMode === "map"}
                  className={viewMode === "map" ? "on" : ""}
                  onClick={() => handleViewModeChange("map")}
                >
                  Map
                </button>
                <button
                  type="button"
                  aria-pressed={viewMode === "grid"}
                  className={viewMode === "grid" ? "on" : ""}
                  onClick={() => handleViewModeChange("grid")}
                >
                  Grid
                </button>
              </div>
            </div>
          </div>

          <div className="pe-filter-row">
            <div className="pe-filter-pills" role="group" aria-label="Filter by topic tag">
              <button
                type="button"
                aria-pressed={selectedTag === "all"}
                className={`pe-filter-pill ${selectedTag === "all" ? "on" : ""}`}
                onClick={() => setSelectedTag("all")}
              >
                All {totalCount} Labs
              </button>
              {FILTER_TAGS.map((tag) => (
                <button
                  key={tag}
                  type="button"
                  aria-pressed={selectedTag === tag}
                  className={`pe-filter-pill ${selectedTag === tag ? "on" : ""}`}
                  onClick={() =>
                    setSelectedTag((prev) => (prev === tag ? "all" : tag))
                  }
                >
                  {tag} ({tagCounts[tag]})
                </button>
              ))}
            </div>

            <input
              type="search"
              className="pe-search-input"
              placeholder="Search labs, papers, equations..."
              value={search}
              onChange={(e) => setSearch(e.target.value)}
              aria-label="Search labs"
            />
          </div>
        </div>
      </header>

      <main className="pe-overview-main">
        {viewMode === "map" ? (
          <>
            {/* Quick-jump strip + subtle prompt */}
            <div className="pe-map-toolbar">
              <span className="pe-invite-pill">
                {isFiltering
                  ? `${filteredLabs.length} matching lab${filteredLabs.length === 1 ? "" : "s"} across ${visibleSections.length} pillar${visibleSections.length === 1 ? "" : "s"}`
                  : "Select any pillar to expand its interactive labs"}
              </span>
              <div className="pe-quick-jump" aria-label="Quick jump to pillar">
                {visibleSections.map((sec) => (
                  <button
                    key={sec.id}
                    type="button"
                    className={`pe-jump-chip ${
                      expandedPillar === sec.id ? "on" : ""
                    }`}
                    style={{
                      "--pillar-accent": sec.color
                    } as React.CSSProperties}
                    onClick={() => handleSelectPillar(sec.id)}
                  >
                    <i style={{ background: sec.color }} />
                    <span>
                      {sec.code} · {sec.shortTitle}
                    </span>
                  </button>
                ))}
              </div>
            </div>

            {/* Spatial Constellation Map */}
            {visibleSections.length > 0 && (
              <section className="pe-constellation" aria-label="Physical AI Studying Gym Grand Map">
                <div className="pe-stage">
                  {/* Group backdrop annotations */}
                  {showGroupA && (
                    <div
                      className="pe-group-label pe-group-a"
                      style={{ top: `${(groupATopPx / STAGE_H) * 100}%` }}
                    >
                      A. Continuum &amp; Engineering Physics
                    </div>
                  )}
                  {showGroupB && (
                    <div
                      className="pe-group-label pe-group-b"
                      style={{ top: `${(groupBTopPx / STAGE_H) * 100}%` }}
                    >
                      B. Embodied &amp; Spatial Physical AI
                    </div>
                  )}

                  {/* SVG Edges Layer */}
                  <svg
                    className="pe-edges-svg"
                    viewBox={`0 0 ${STAGE_W} ${STAGE_H}`}
                    preserveAspectRatio="none"
                    aria-hidden="true"
                  >
                    <defs>
                      <marker
                        id="pe-arrow-bridge"
                        viewBox="0 0 10 10"
                        refX="8"
                        refY="5"
                        markerWidth="6"
                        markerHeight="6"
                        orient="auto-start-reverse"
                      >
                        <path d="M 0 1.5 L 9 5 L 0 8.5 z" fill="#475569" />
                      </marker>
                      <marker
                        id="pe-arrow-core"
                        viewBox="0 0 10 10"
                        refX="8"
                        refY="5"
                        markerWidth="5"
                        markerHeight="5"
                        orient="auto-start-reverse"
                      >
                        <path d="M 0 2 L 8 5 L 0 8 z" fill="#94a3b8" />
                      </marker>
                    </defs>

                    {PILLAR_EDGES.map((edge) => {
                      if (
                        isFiltering &&
                        (filteredByPillar[edge.from].length === 0 ||
                          filteredByPillar[edge.to].length === 0)
                      ) {
                        return null;
                      }
                      const a = activeNodeLayout[edge.from];
                      const b = activeNodeLayout[edge.to];

                      if (edge.kind === "core") {
                        const sx = a.x + a.w * 0.5;
                        const sy = a.y + a.h;
                        const tx =
                          b.x < 400
                            ? b.x + b.w * 0.72
                            : b.x + b.w * 0.28;
                        const ty = b.y;
                        const cy1 = sy + 28;
                        const cy2 = ty - 28;
                        return (
                          <path
                            key={edge.id}
                            d={`M ${sx} ${sy} C ${sx} ${cy1}, ${tx} ${cy2}, ${tx} ${ty}`}
                            fill="none"
                            stroke="#cbd5e1"
                            strokeWidth="1.4"
                            strokeDasharray="4 4"
                            markerEnd="url(#pe-arrow-core)"
                          />
                        );
                      }

                      // Cross-pillar bridges with exact paths and crisp centered labels
                      let d = "";
                      let lx = 0;
                      let ly = 0;
                      if (edge.id === "bridge-p1-p2") {
                        const x = a.x + a.w * 0.5;
                        d = `M ${x} ${a.y + a.h} L ${x} ${b.y}`;
                        lx = x;
                        ly = (a.y + a.h + b.y) * 0.5;
                      } else if (edge.id === "bridge-p2-p3") {
                        const x = a.x + a.w * 0.5;
                        d = `M ${x} ${a.y + a.h} L ${x} ${b.y}`;
                        lx = x;
                        ly = (a.y + a.h + b.y) * 0.5;
                      } else if (edge.id === "bridge-p3-p4") {
                        const sx = a.x + a.w;
                        const sy = a.y + a.h * 0.45;
                        const tx = b.x;
                        const ty = b.y + b.h * 0.5;
                        d = `M ${sx} ${sy} C ${sx + 135} ${sy}, ${tx - 135} ${ty}, ${tx} ${ty}`;
                        lx = (sx + tx) * 0.5;
                        ly = (sy + ty) * 0.5;
                      } else if (edge.id === "bridge-p4-p5") {
                        const sx = a.x + a.w * 0.28;
                        const sy = a.y + a.h;
                        const tx = b.x + b.w * 0.28;
                        const ty = b.y;
                        d = `M ${sx} ${sy} C ${sx - 56} ${sy + 18}, ${tx - 56} ${ty - 18}, ${tx} ${ty}`;
                        lx = sx - 58;
                        ly = (sy + ty) * 0.5;
                      } else {
                        // bridge-p5-p4
                        const sx = a.x + a.w * 0.72;
                        const sy = a.y;
                        const tx = b.x + b.w * 0.72;
                        const ty = b.y + b.h;
                        d = `M ${sx} ${sy} C ${sx + 56} ${sy - 18}, ${tx + 56} ${ty + 18}, ${tx} ${ty}`;
                        lx = sx + 58;
                        ly = (sy + ty) * 0.5;
                      }

                      return (
                        <g key={edge.id}>
                          <path
                            d={d}
                            fill="none"
                            stroke="#475569"
                            strokeWidth="1.75"
                            markerEnd="url(#pe-arrow-bridge)"
                          />
                          <foreignObject
                            x={lx - 96}
                            y={ly - 12}
                            width="192"
                            height="24"
                          >
                            <div className="pe-edge-label">{edge.label}</div>
                          </foreignObject>
                        </g>
                      );
                    })}
                  </svg>

                  {/* Pillar Nodes */}
                  {visibleSections.map((sec) => {
                    const box = activeNodeLayout[sec.id];
                    const pillarLabs = labsByPillar[sec.id];
                    const matchLabs = filteredByPillar[sec.id];
                    const isSelected = expandedPillar === sec.id;
                    const doneCount = pillarLabs.filter(
                      (l) => getLabMastery(l, progressBySlug[l.slug]).mastered
                    ).length;

                    return (
                      <button
                        key={sec.id}
                        type="button"
                        className={`pe-pillar-node pe-node-${sec.id} ${isSelected ? "selected" : ""}`}
                        style={
                          {
                            left: `${(box.x / STAGE_W) * 100}%`,
                            top: `${(box.y / STAGE_H) * 100}%`,
                            width: `${(box.w / STAGE_W) * 100}%`,
                            minHeight: `${(box.h / STAGE_H) * 100}%`,
                            "--pillar-accent": sec.color
                          } as React.CSSProperties
                        }
                        onClick={() => handleSelectPillar(sec.id)}
                        aria-expanded={isSelected}
                      >
                        <div className="pe-node-head">
                          <span
                            className="pe-node-code"
                            style={{ background: sec.color }}
                          >
                            {sec.code}
                          </span>
                          <span className="pe-node-title">{sec.title}</span>
                          <span className="pe-node-count">
                            {isFiltering
                              ? `${matchLabs.length}/${pillarLabs.length}`
                              : `${doneCount}/${pillarLabs.length}`}
                          </span>
                        </div>
                        <p className="pe-node-tagline">{sec.tagline}</p>
                      </button>
                    );
                  })}
                </div>
              </section>
            )}

            {/* Expanded Pillar Tray */}
            {activeSection && (
              <section
                ref={trayRef}
                className="pe-pillar-tray"
                style={
                  {
                    "--pillar-accent": activeSection.color
                  } as React.CSSProperties
                }
              >
                <div className="pe-tray-head">
                  <div>
                    <div className="pe-tray-kicker">
                      <span
                        className="pe-node-code"
                        style={{ background: activeSection.color }}
                      >
                        {activeSection.code}
                      </span>
                      <span>{activeSection.group}</span>
                    </div>
                    <h2 className="pe-tray-title">{activeSection.title}</h2>
                    <p className="pe-tray-sub">{activeSection.tagline}</p>
                  </div>

                  <div className="pe-tray-actions">
                    <button
                      type="button"
                      aria-expanded={showFrontierBox}
                      className={`pe-frontier-toggle ${showFrontierBox ? "on" : ""}`}
                      onClick={() => setShowFrontierBox((v) => !v)}
                    >
                      {showFrontierBox
                        ? "Hide 2026 vs. 2027 Frontier"
                        : "Solved in 2026 vs. Open 2027 Frontier"}
                    </button>
                    <button
                      type="button"
                      className="pe-icon-close"
                      aria-label="Close pillar drawer"
                      onClick={() => setExpandedPillar(null)}
                    >
                      ×
                    </button>
                  </div>
                </div>

                {showFrontierBox && (
                  <div className="pe-frontier-grid">
                    <div className="pe-frontier-col solved">
                      <h4>Solved / Established in 2026</h4>
                      <ul>
                        {activeSection.solved2026.map((item, i) => (
                          <li key={i}>{item}</li>
                        ))}
                      </ul>
                    </div>
                    <div className="pe-frontier-col open">
                      <h4>Open 2027 Frontier</h4>
                      <ul>
                        {activeSection.openFrontier2027.map((item, i) => (
                          <li key={i}>{item}</li>
                        ))}
                      </ul>
                    </div>
                  </div>
                )}

                {activeSectionLabs.length > 0 ? (
                  <div className="pe-tray-tracks">
                    {renderTracks(activeSection.id, activeSectionLabs)}
                  </div>
                ) : (
                  <div className="pe-empty-state">
                    {labsByPillar[activeSection.id].length === 0
                      ? "Labs for this pillar are being registered."
                      : "No labs in this pillar match the current filter."}
                  </div>
                )}
              </section>
            )}

            {/* Immediately show matching labs below map whenever filtering with no pillar expanded */}
            {isFiltering && !activeSection && (
              <section className="pe-filtered-results" aria-label="Filtered labs">
                <div className="pe-filtered-bar">
                  <span className="pe-filtered-summary">
                    Showing <b>{filteredLabs.length}</b> matching lab
                    {filteredLabs.length === 1 ? "" : "s"}
                    {selectedTag !== "all" ? ` in “${selectedTag}”` : ""}
                    {search.trim() ? ` matching “${search.trim()}”` : ""}
                  </span>
                  <button
                    type="button"
                    className="pe-clear-filter-btn"
                    onClick={() => {
                      setSelectedTag("all");
                      setSearch("");
                    }}
                  >
                    Clear filter ×
                  </button>
                </div>

                {filteredLabs.length > 0 ? (
                  visibleSections.map((sec) => {
                    const secLabs = filteredByPillar[sec.id];
                    return (
                      <div
                        key={sec.id}
                        className="pe-grid-section"
                        style={{ "--pillar-accent": sec.color } as React.CSSProperties}
                      >
                        <div className="pe-grid-sec-head">
                          <span
                            className="pe-node-code"
                            style={{ background: sec.color }}
                          >
                            {sec.code}
                          </span>
                          <h2>{sec.title}</h2>
                          <span className="pe-grid-sec-group">
                            {secLabs.length} matching
                          </span>
                        </div>
                        <div className="pe-grid-tracks">
                          {renderTracks(sec.id, secLabs)}
                        </div>
                      </div>
                    );
                  })
                ) : (
                  <div className="pe-empty-state">
                    No labs match your search or tag filter.
                  </div>
                )}
              </section>
            )}
          </>
        ) : (
          /* Grid View */
          <section className="pe-grid-view" aria-label="All labs grid">
            {filteredLabs.length > 0 ? (
              SECTIONS.map((sec) => {
                const secLabs = filteredByPillar[sec.id];
                if (secLabs.length === 0) return null;
                return (
                  <div
                    key={sec.id}
                    className="pe-grid-section"
                    style={{ "--pillar-accent": sec.color } as React.CSSProperties}
                  >
                    <div className="pe-grid-sec-head">
                      <span
                        className="pe-node-code"
                        style={{ background: sec.color }}
                      >
                        {sec.code}
                      </span>
                      <h2>{sec.title}</h2>
                      <span className="pe-grid-sec-group">{sec.group}</span>
                    </div>
                    <div className="pe-grid-tracks">
                      {renderTracks(sec.id, secLabs)}
                    </div>
                  </div>
                );
              })
            ) : (
              <div className="pe-empty-state">
                {labs.length === 0
                  ? "No labs registered yet."
                  : "No labs match your search or tag filter."}
              </div>
            )}
          </section>
        )}
      </main>
    </div>
  );
};
