import React, { useEffect, useMemo, useRef, useState } from "react";
import { CITATIONS } from "../data/citations";
import { CURRICULUM_BY_SLUG, getPillarTracks, getInformsLabCodes } from "../data/curriculum";
import { PILLAR_EDGES, SECTION_BY_ID, SECTIONS, type PillarSection, type PillarGroup } from "../data/pillars";
import type { LabDefinition, LabProgress, LabTag, PillarId } from "../types/lab";
import { LabPreviewSvg } from "./LabPreviewSvg";
import { ThemeToggle, getPillarAccent, getPillarSolidBg, type ThemeMode } from "./ThemeToggle";
import { drawPaperGrid } from "./canvasPrimitives";
import { getLessonPageIds } from "../utils/lessonPages";

export interface OverviewMapProps {
  labs: LabDefinition[];
  progressBySlug: Record<string, LabProgress>;
  onOpenLab: (slug: string) => void;
  theme: ThemeMode;
  onToggleTheme: () => void;
}

const FILTER_TAGS: LabTag[] = [
  "Physics Theory",
  "ML Architecture",
  "Robotics",
  "Foundational",
  "2026 Frontier",
  "ML Theory",
  "LLMs & FMs",
  "Spatial CV"
];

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
  onOpenLab,
  theme,
  onToggleTheme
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

  // Full-window subtle drafting-paper background canvas (re-renders when theme switches)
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
  }, [theme]);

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
    const map: Record<string, LabDefinition[]> = {};
    for (const sec of SECTIONS) {
      map[sec.id] = [];
    }
    for (const lab of labs) {
      if (!map[lab.pillarId]) map[lab.pillarId] = [];
      map[lab.pillarId].push(lab);
    }
    return map;
  }, [labs]);

  const filteredByPillar = useMemo(() => {
    const map: Record<string, LabDefinition[]> = {};
    for (const sec of SECTIONS) {
      map[sec.id] = [];
    }
    for (const lab of filteredLabs) {
      if (!map[lab.pillarId]) map[lab.pillarId] = [];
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
      "2026 Frontier": 0,
      "ML Theory": 0,
      "LLMs & FMs": 0,
      "Spatial CV": 0
    };
    for (const lab of labs) {
      for (const t of lab.tags) {
        if (t in counts) counts[t] += 1;
      }
    }
    return counts;
  }, [labs]);

  const isFiltering = selectedTag !== "all" || search.trim().length > 0;

  const populatedSections = useMemo(
    () => SECTIONS.filter((s) => (labsByPillar[s.id]?.length ?? 0) > 0),
    [labsByPillar]
  );

  const visibleSections = useMemo(
    () =>
      isFiltering
        ? SECTIONS.filter((sec) => filteredByPillar[sec.id].length > 0)
        : populatedSections,
    [isFiltering, filteredByPillar, populatedSections]
  );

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

  // Two-tier constellation groups
  const coreSections = useMemo(
    () => visibleSections.filter((s) => s.tier === "core"),
    [visibleSections]
  );

  const domainGroups = useMemo(() => {
    const domainSecs = visibleSections.filter((s) => s.tier === "domain");
    const groupMap = new Map<PillarGroup, PillarSection[]>();
    for (const s of domainSecs) {
      let list = groupMap.get(s.group);
      if (!list) {
        list = [];
        groupMap.set(s.group, list);
      }
      list.push(s);
    }
    const result: { groupName: PillarGroup; sections: PillarSection[] }[] = [];
    for (const [groupName, sections] of groupMap.entries()) {
      if (sections.length > 0) {
        result.push({ groupName, sections });
      }
    }
    return result;
  }, [visibleSections]);

  const getPopulatedDownstream = (sec: PillarSection) => {
    const informs = sec.informsPillarIds ?? [];
    return informs.filter((pid) => (labsByPillar[pid]?.length ?? 0) > 0);
  };

  const renderLabCard = (lab: LabDefinition) => {
    const sec = SECTION_BY_ID[lab.pillarId];
    const meta = CURRICULUM_BY_SLUG[lab.slug];
    const mastery = getLabMastery(lab, progressBySlug[lab.slug]);
    const informsCodes = getInformsLabCodes(lab.code);

    const refOpen = openRefsSlug === lab.slug;
    const accentColor = getPillarAccent(sec?.color, theme);
    const solidBg = getPillarSolidBg(sec?.color, theme);

    return (
      <article
        key={lab.slug}
        className="pe-lab-card"
        style={{ "--pillar-accent": accentColor } as React.CSSProperties}
      >
        <div className="pe-card-top">
          <LabPreviewSvg
            previewKind={lab.previewKind}
            accent={accentColor}
          />
          <div className="pe-card-badges">
            <div className="pe-card-badges-left">
              <span
                className="pe-code-chip"
                style={{
                  color: accentColor,
                  background: `${accentColor}18`,
                  borderColor: `${accentColor}42`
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

        {informsCodes.length > 0 && (
          <div className="pe-lab-chips-row">
            <span style={{ fontSize: "10.5px", color: "var(--mute)", fontWeight: 600 }}>Informs:</span>
            {informsCodes.map((inf) => (
              <button
                key={inf.code}
                type="button"
                className="pe-lab-chip"
                onClick={(e) => {
                  e.stopPropagation();
                  onOpenLab(inf.slug);
                }}
                title={`Open Lab ${inf.code}`}
              >
                {inf.code}
              </button>
            ))}
          </div>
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
            style={{ background: solidBg }}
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
                  Interactive First-Principles Labs Across ML Theory, Foundation Models, LLMs, Spatial Vision &amp; Physical AI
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

              <ThemeToggle theme={theme} onToggle={onToggleTheme} />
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
                {visibleSections.map((sec) => {
                  const accentColor = getPillarAccent(sec.color, theme);
                  return (
                    <button
                      key={sec.id}
                      type="button"
                      className={`pe-jump-chip ${
                        expandedPillar === sec.id ? "on" : ""
                      }`}
                      style={{
                        "--pillar-accent": accentColor
                      } as React.CSSProperties}
                      onClick={() => handleSelectPillar(sec.id)}
                    >
                      <i style={{ background: accentColor }} />
                      <span>
                        {sec.code} · {sec.shortTitle}
                      </span>
                    </button>
                  );
                })}
              </div>
            </div>

            {/* Two-Tier Constellation Layout */}
            {visibleSections.length > 0 && (
              <section className="pe-constellation" aria-label="Physical AI Studying Gym Grand Map">
                {/* Tier I: Fundamental Theory Core */}
                {coreSections.length > 0 && (
                  <div className="pe-tier-band">
                    <h3 className="pe-tier-title">Tier I: Fundamental Theory Core</h3>
                    <div className="pe-tier-grid">
                      {coreSections.map((sec) => {
                        const pillarLabs = labsByPillar[sec.id] ?? [];
                        const matchLabs = filteredByPillar[sec.id] ?? [];
                        const isSelected = expandedPillar === sec.id;
                        const doneCount = pillarLabs.filter(
                          (l) => getLabMastery(l, progressBySlug[l.slug]).mastered
                        ).length;
                        const downstream = getPopulatedDownstream(sec);

                        const accentColor = getPillarAccent(sec.color, theme);
                        const solidBg = getPillarSolidBg(sec.color, theme);

                        return (
                          <button
                            key={sec.id}
                            type="button"
                            className={`pe-pillar-node pe-node-${sec.id} ${isSelected ? "selected" : ""}`}
                            style={
                              {
                                "--pillar-accent": accentColor
                              } as React.CSSProperties
                            }
                            onClick={() => handleSelectPillar(sec.id)}
                            aria-expanded={isSelected}
                          >
                            <div className="pe-node-head">
                              <span
                                className="pe-node-code"
                                style={{ background: solidBg }}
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
                            {downstream.length > 0 && (
                              <div className="pe-node-footer-chips">
                                <span>Informs →</span>
                                {downstream.map((did) => {
                                  const dsec = SECTION_BY_ID[did];
                                  return dsec ? (
                                    <span key={did} className="pe-node-footer-chip">
                                      {dsec.code}
                                    </span>
                                  ) : null;
                                })}
                              </div>
                            )}
                          </button>
                        );
                      })}
                    </div>
                  </div>
                )}

                {/* Connector Ribbon */}
                <div className="pe-connector-ribbon">
                  <span>Informs &amp; Unlocks Domain &amp; Frontier Pillars ↓</span>
                </div>

                {/* Tier II: Domain & Frontier Pillars */}
                {domainGroups.map((group) => (
                  <div key={group.groupName} className="pe-tier-band pe-domain-group">
                    <h3 className="pe-tier-title pe-domain-group-title">{group.groupName}</h3>
                    <div className="pe-tier-grid">
                      {group.sections.map((sec) => {
                        const pillarLabs = labsByPillar[sec.id] ?? [];
                        const matchLabs = filteredByPillar[sec.id] ?? [];
                        const isSelected = expandedPillar === sec.id;
                        const doneCount = pillarLabs.filter(
                          (l) => getLabMastery(l, progressBySlug[l.slug]).mastered
                        ).length;

                        const accentColor = getPillarAccent(sec.color, theme);
                        const solidBg = getPillarSolidBg(sec.color, theme);

                        return (
                          <button
                            key={sec.id}
                            type="button"
                            className={`pe-pillar-node pe-node-${sec.id} ${isSelected ? "selected" : ""}`}
                            style={
                              {
                                "--pillar-accent": accentColor
                              } as React.CSSProperties
                            }
                            onClick={() => handleSelectPillar(sec.id)}
                            aria-expanded={isSelected}
                          >
                            <div className="pe-node-head">
                              <span
                                className="pe-node-code"
                                style={{ background: solidBg }}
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
                  </div>
                ))}
              </section>
            )}

            {/* Expanded Pillar Tray */}
            {activeSection && (
              <section
                ref={trayRef}
                className="pe-pillar-tray"
                style={
                  {
                    "--pillar-accent": getPillarAccent(activeSection.color, theme)
                  } as React.CSSProperties
                }
              >
                <div className="pe-tray-head">
                  <div>
                    <div className="pe-tray-kicker">
                      <span
                        className="pe-node-code"
                        style={{ background: getPillarSolidBg(activeSection.color, theme) }}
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
                      {showFrontierBox ? "Hide Frontiers" : "2026/2027 Frontiers"}
                    </button>
                    <button
                      type="button"
                      className="pe-icon-close"
                      aria-label="Close pillar tray"
                      onClick={() => setExpandedPillar(null)}
                    >
                      ✕
                    </button>
                  </div>
                </div>

                {showFrontierBox && (
                  <div className="pe-frontier-grid">
                    <div className="pe-frontier-col solved">
                      <h4>Solved in 2026</h4>
                      <ul>
                        {activeSection.solved2026.map((item, idx) => (
                          <li key={idx}>{item}</li>
                        ))}
                      </ul>
                    </div>
                    <div className="pe-frontier-col open">
                      <h4>Open Frontier 2027</h4>
                      <ul>
                        {activeSection.openFrontier2027.map((item, idx) => (
                          <li key={idx}>{item}</li>
                        ))}
                      </ul>
                    </div>
                  </div>
                )}

                <div className="pe-tray-tracks">
                  {renderTracks(activeSection.id, activeSectionLabs)}
                </div>
              </section>
            )}

            {/* Filtered Labs Results Grid */}
            {isFiltering && (
              <div className="pe-filtered-results">
                <div className="pe-track-group">
                  <div className="pe-track-head">
                    <span className="pe-track-badge">Matching Search / Tags</span>
                    <h3 className="pe-track-title">
                      {filteredLabs.length} Lab{filteredLabs.length === 1 ? "" : "s"} Found
                    </h3>
                  </div>
                  <div className="pe-tray-cards">
                    {filteredLabs.map(renderLabCard)}
                  </div>
                </div>
              </div>
            )}
          </>
        ) : (
          /* Grid View */
          <div className="pe-grid-view">
            <div className="pe-grid-tracks">
              <div className="pe-track-group">
                <div className="pe-track-head">
                  <span className="pe-track-badge">All Curriculum</span>
                  <h3 className="pe-track-title">
                    Showing {filteredLabs.length} of {totalCount} Labs
                  </h3>
                </div>
                <div className="pe-tray-cards">
                  {filteredLabs.map(renderLabCard)}
                </div>
              </div>
            </div>
          </div>
        )}
      </main>
    </div>
  );
};
