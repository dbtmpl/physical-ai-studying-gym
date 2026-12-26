import React from "react";
import {
  PALETTE,
  drawArrow,
  drawDragHandle,
  drawPanelFrame,
  drawPillLabel,
  drawPillRow,
  drawRoundedBox,
  hasLayer,
  isHandleFocused
} from "../../components/canvasPrimitives";
import {
  BRACKET_CANDIDATES,
  evaluateBracketGroup,
  initGrpoSim,
  stepGrpoPolicy,
  type BracketEvalResult,
  type GrpoSimState,
  type Vec2
} from "../../sim/cadInverse";
import type {
  DragHandle,
  LabDefinition,
  LabInspectorProps,
  LabParams,
  SafeRect
} from "../../types/lab";

const CARD_COLORS = [
  PALETTE.red,
  PALETTE.orange,
  PALETTE.green,
  PALETTE.blue,
  PALETTE.purple
];

interface ArenaLayout {
  heroPanel: SafeRect;
  heroInner: SafeRect;
  envBox: { x: number; y: number; w: number; h: number };
  cardsRow: { x: number; y: number; w: number; h: number };
  cardWidth: number;
  cardHeight: number;
  cardGap: number;
  cols: number;
  rows: number;
  compactMobile: boolean;
}

const lastShowGrpoMap = new WeakMap<GrpoSimState, boolean>();

function computeLayout(safe: SafeRect, showGrpo = true): ArenaLayout {
  const compactMobile = safe.w < 420 || safe.h < 380;
  const pad = safe.w < 460 || safe.h < 340 ? 8 : 14;
  const ix = safe.x + pad;
  const iy = safe.y + pad;
  const iw = Math.max(180, safe.w - pad * 2);
  const ih = Math.max(180, safe.h - pad * 2);

  const gap = compactMobile ? 8 : 12;
  const cols = iw < 680 ? 3 : 5;
  const rows = Math.ceil(5 / cols);
  const heroFrac = rows > 1 ? (compactMobile ? 0.36 : 0.34) : 0.40;
  const heroH = Math.max(106, Math.round(ih * heroFrac));
  const cardsH = Math.max(110, ih - heroH - gap);

  const heroPanel: SafeRect = {
    x: ix,
    y: iy,
    w: iw,
    h: heroH,
    cx: ix + iw * 0.5,
    cy: iy + heroH * 0.5,
    fullW: safe.fullW,
    fullH: safe.fullH
  };

  const fPad = iw < 460 || heroH < 148 ? 8 : 12;
  const hH = heroH < 148 ? 22 : iw < 460 ? 32 : 34;
  const heroInner: SafeRect = {
    x: ix + fPad,
    y: iy + hH,
    w: Math.max(60, iw - fPad * 2),
    h: Math.max(44, heroH - hH - fPad),
    cx: ix + iw * 0.5,
    cy: iy + hH + Math.max(44, heroH - hH - fPad) * 0.5,
    fullW: safe.fullW,
    fullH: safe.fullH
  };

  // Reserve space for bottom legend strip (and stacked GRPO pills on narrow mobile)
  const reserveBot = showGrpo && safe.w < 420 ? 34 : 16;
  const showSideSummary = showGrpo && heroInner.w >= 380 && safe.w >= 420;
  const envAvailH = Math.max(36, heroInner.h - reserveBot);
  const envW = Math.min(heroInner.w * (showSideSummary ? 0.56 : 0.68), envAvailH * 1.55);
  const envH = envW * (70 / 105);
  const envBox = {
    x: showSideSummary ? heroInner.x + 12 : heroInner.cx - envW * 0.5,
    y: heroInner.y + Math.max(2, (envAvailH - envH) * 0.5),
    w: envW,
    h: envH
  };

  const cardGap = compactMobile ? 6 : 8;
  const cardWidth = (iw - cardGap * (cols - 1)) / cols;
  const cardHeight = (cardsH - cardGap * (rows - 1)) / rows;
  const cardsRow = {
    x: ix,
    y: iy + heroH + gap,
    w: iw,
    h: cardsH
  };

  return {
    heroPanel,
    heroInner,
    envBox,
    cardsRow,
    cardWidth,
    cardHeight,
    cardGap,
    cols,
    rows,
    compactMobile
  };
}

function mmToEnv(mm: Vec2, env: { x: number; y: number; w: number; h: number }): Vec2 {
  // Local bracket mm coords: x in [0, 105] left->right, y in [0, 70] bottom->top
  return {
    x: env.x + (mm.x / 105) * env.w,
    y: env.y + (1 - mm.y / 70) * env.h
  };
}

function envToMm(sx: number, sy: number, env: { x: number; y: number; w: number; h: number }): Vec2 {
  return {
    x: Math.max(8, Math.min(95, ((sx - env.x) / env.w) * 105)),
    y: Math.max(6, Math.min(62, (1 - (sy - env.y) / env.h) * 70))
  };
}

function getEffectiveInputs(
  sim: GrpoSimState,
  params: LabParams
): {
  loadMagN: number;
  loadAngleDeg: number;
  pinMm: Vec2;
  yieldStrengthMpa: number;
  rewardMode: "geometry" | "physics";
} {
  // loadTipNorm.x in [0..1] around tip anchor (0.82, 0.78)
  const dx = sim.loadTipNorm.x - 0.80;
  const dy = sim.loadTipNorm.y - 0.18; // screen downward vector
  const rawAngle = (Math.atan2(Math.max(0.1, dy), dx) * 180) / Math.PI;
  const loadAngleDeg = Math.max(15, Math.min(135, rawAngle));
  const dragLen = Math.hypot(dx, dy);
  const scale = Math.max(0.65, Math.min(1.45, dragLen / 0.60));
  const baseLoad = Number(params.loadMagN ?? 1100);

  return {
    loadMagN: Math.round(baseLoad * scale),
    loadAngleDeg,
    pinMm: {
      x: sim.pinNorm.x * 100,
      y: sim.pinNorm.y * 70
    },
    yieldStrengthMpa: Number(params.yieldStrengthMpa ?? 250),
    rewardMode: (String(params.rewardMode ?? "geometry") === "physics"
      ? "physics"
      : "geometry") as "geometry" | "physics"
  };
}

function getEvals(sim: GrpoSimState, params: LabParams): BracketEvalResult[] {
  const inp = getEffectiveInputs(sim, params);
  return evaluateBracketGroup({
    loadMagN: inp.loadMagN,
    loadAngleDeg: inp.loadAngleDeg,
    pinMm: inp.pinMm,
    yieldStrengthMpa: inp.yieldStrengthMpa,
    rewardMode: inp.rewardMode,
    policyProbs: sim.policyProbs
  });
}

const AgenticCadGrpoInspector: React.FC<LabInspectorProps<GrpoSimState>> = ({
  sim,
  params,
  bump
}) => {
  const evals = getEvals(sim, params);
  const W = 272;
  const H = 112;
  const barMinX = 78;
  const barMaxX = 214;
  const zeroX = 146;
  const halfBar = zeroX - barMinX;

  // Policy evolution SVG
  const PW = 272;
  const PH = 82;
  const padL = 22;
  const padR = 8;
  const padT = 8;
  const padB = 14;
  const plotW = PW - padL - padR;
  const plotH = PH - padT - padB;
  const hist = sim.policyHistory;
  const denom = Math.max(1, hist.length - 1);
  const e = React.createElement;

  return e(
    "div",
    { style: { display: "flex", flexDirection: "column", gap: 8 } },
    e(
      "div",
      { style: { display: "flex", justifyContent: "space-between", alignItems: "center" } },
      e("span", { style: { fontSize: 11, fontWeight: 600, color: PALETTE.sub } }, "GRPO Group Advantage Aᵢ (G = 5)"),
      e(
        "button",
        {
          type: "button",
          onClick: () => {
            const cur = getEvals(sim, params);
            stepGrpoPolicy(sim, cur, {
              klBeta: Number(params.klBeta ?? 0.08),
              clipEps: Number(params.clipEps ?? 0.2)
            });
            bump?.();
          },
          style: {
            padding: "3px 8px",
            borderRadius: 6,
            border: `1px solid ${PALETTE.blue}`,
            background: "#eff6ff",
            color: PALETTE.blue,
            fontSize: 10.5,
            fontWeight: 700,
            cursor: "pointer"
          }
        },
        "+1 GRPO Epoch"
      )
    ),
    e(
      "svg",
      {
        viewBox: `0 0 ${W} ${H}`,
        style: {
          width: "100%",
          height: "auto",
          background: "#f8fafc",
          borderRadius: 8,
          border: "1px solid #e2e8f0"
        }
      },
      e("line", { x1: zeroX, y1: 6, x2: zeroX, y2: H - 6, stroke: "#94a3b8", strokeDasharray: "3 2" }),
      ...evals.map((ev, i) => {
        const y = 10 + i * 20;
        const clampedA = Math.max(-2, Math.min(2, ev.advantage));
        const rawBw = clampedA === 0 ? 0 : Math.max(2, (Math.abs(clampedA) / 2) * halfBar);
        const bx = clampedA >= 0 ? zeroX : Math.max(barMinX, zeroX - rawBw);
        const bw = clampedA >= 0 ? Math.min(rawBw, barMaxX - zeroX) : zeroX - bx;
        const col = clampedA >= 0 ? PALETTE.green : PALETTE.red;
        return e(
          "g",
          { key: ev.spec.id },
          e(
            "text",
            { x: 4, y: y + 11, fontSize: "9.5", fontFamily: "monospace", fontWeight: "700", fill: PALETTE.ink },
            ev.spec.shortName
          ),
          e("rect", {
            x: bx,
            y: y + 2,
            width: clampedA === 0 ? 0 : Math.max(2, bw),
            height: 12,
            rx: 3,
            fill: col,
            opacity: 0.85
          }),
          e(
            "text",
            {
              x: 264,
              y: y + 11,
              fontSize: "9",
              fontFamily: "monospace",
              fontWeight: "700",
              textAnchor: "end",
              fill: col
            },
            `${ev.advantage >= 0 ? "+" : ""}${ev.advantage.toFixed(2)}`
          )
        );
      })
    ),
    e(
      "div",
      { style: { display: "flex", justifyContent: "space-between", fontSize: 10.5, color: PALETTE.sub } },
      e("span", null, "Policy π", e("sub", null, "θ"), "(oᵢ) Evolution"),
      e("span", { style: { fontFamily: "monospace" } }, `Epoch ${sim.epoch}`)
    ),
    e(
      "svg",
      {
        viewBox: `0 0 ${PW} ${PH}`,
        style: {
          width: "100%",
          height: "auto",
          background: "#f8fafc",
          borderRadius: 8,
          border: "1px solid #e2e8f0"
        }
      },
      e("line", { x1: padL, y1: padT + plotH, x2: padL + plotW, y2: padT + plotH, stroke: "#cbd5e1" }),
      e("line", { x1: padL, y1: padT, x2: padL, y2: padT + plotH, stroke: "#cbd5e1" }),
      e("text", { x: 3, y: padT + 7, fontSize: "8", fill: "#64748b", fontFamily: "monospace" }, "1.0"),
      e("text", { x: 3, y: padT + plotH, fontSize: "8", fill: "#64748b", fontFamily: "monospace" }, "0.0"),
      ...BRACKET_CANDIDATES.map((cand, ci) => {
        const d = hist
          .map((probs, ei) => {
            const x = padL + (ei / denom) * plotW;
            const y = padT + (1 - (probs[ci] ?? 0.2)) * plotH;
            return `${ei === 0 ? "M" : "L"}${x.toFixed(1)},${y.toFixed(1)}`;
          })
          .join(" ");
        return e("path", {
          key: cand.id,
          d,
          fill: "none",
          stroke: CARD_COLORS[ci],
          strokeWidth: ci === 2 || ci === 0 ? 2.1 : 1.4,
          opacity: 0.9
        });
      })
    ),
    e(
      "div",
      { style: { display: "flex", gap: 6, flexWrap: "wrap", fontSize: 9.5, fontFamily: "monospace" } },
      ...evals.map((ev, i) => {
        const ratio = sim.lastRatios[i] ?? 1;
        const clipped = sim.lastClippedFlags[i] ?? false;
        return e(
          "span",
          { key: ev.spec.id, style: { color: CARD_COLORS[i], fontWeight: 700 } },
          `● ${ev.spec.shortName}: ${(ev.policyProb * 100).toFixed(0)}% (r=${ratio.toFixed(2)}${clipped ? " CLIP" : ""})`
        );
      })
    )
  );
};

export const lab23AgenticCadGrpo: LabDefinition<GrpoSimState> = {
  slug: "agentic-cad-grpo",
  code: "2.3",
  pillarId: "pillar2",
  title: "Agentic B-Rep CAD & Physics-Verified GRPO",
  shortTitle: "Agentic CAD GRPO",
  subtitle:
    "Group-relative reinforcement learning (G = 5) from visual-IoU traps to two-tier OCCT + FEA verified bracket design.",
  tags: ["ML Architecture", "2026 Frontier"],
  previewKind: "bracket",
  controlsSummary: "Drag Load F & Keep-Out Pin · Reward Mode · Play / Step GRPO",
  landmarkPapers: ["shao2024", "cadrille2026", "son2026cad", "giles2000"],
  hasTransport: true,
  defaultParams: {
    rewardMode: "geometry",
    loadMagN: 1100,
    yieldStrengthMpa: 250,
    klBeta: 0.08,
    clipEps: 0.2
  },
  controls: [
    {
      kind: "segment",
      key: "rewardMode",
      label: "GRPO Verifier Reward",
      options: [
        { value: "geometry", label: "Geometry IoU Only" },
        { value: "physics", label: "Two-Tier OCCT + FEA" }
      ]
    },
    {
      kind: "slider",
      key: "loadMagN",
      label: "External Load F",
      min: 400,
      max: 2400,
      step: 50,
      unit: "N"
    },
    {
      kind: "slider",
      key: "yieldStrengthMpa",
      label: "Yield Strength σ_y",
      min: 180,
      max: 360,
      step: 10,
      unit: "MPa",
      visibleWhen: (p) => String(p.rewardMode ?? "geometry") === "physics"
    },
    {
      kind: "slider",
      key: "klBeta",
      label: "KL Penalty β",
      min: 0.01,
      max: 0.3,
      step: 0.01,
      visibleWhen: (p) => String(p.rewardMode ?? "geometry") === "physics"
    },
    {
      kind: "slider",
      key: "clipEps",
      label: "PPO Clip ε",
      min: 0.05,
      max: 0.4,
      step: 0.05,
      visibleWhen: (p) => String(p.rewardMode ?? "geometry") === "physics"
    }
  ],
  presets: [
    {
      id: "geom-trap",
      label: "cadrille IoU Trap",
      description:
        "Geometry-only IoU reward pushes policy mass onto Thin-Neck despite structural yield failure.",
      params: {
        rewardMode: "geometry",
        loadMagN: 1100,
        yieldStrengthMpa: 250,
        klBeta: 0.08,
        clipEps: 0.2
      }
    },
    {
      id: "physics-grpo",
      label: "Physics-Verified GRPO",
      description:
        "Two-tier OCCT + FEA rewards reject fractured and colliding CAD scripts, converging to Chamfered-Rib.",
      params: {
        rewardMode: "physics",
        loadMagN: 1100,
        yieldStrengthMpa: 250,
        klBeta: 0.08,
        clipEps: 0.2
      }
    },
    {
      id: "extreme-overload",
      label: "Extreme Overload",
      description:
        "High load and lower yield strength force GRPO away from lightweight slots toward stiffened ribs.",
      params: {
        rewardMode: "physics",
        loadMagN: 1500,
        yieldStrengthMpa: 220,
        klBeta: 0.06,
        clipEps: 0.25
      }
    }
  ],
  introPages: [
    {
      id: "intro-1-hook",
      kicker: "Physical AI Context",
      title: "Why AI CAD Agents Need Real Stress Tests",
      body: "Hang weight from a bolted shelf bracket and it acts like a tiny diving board whose bending pull peaks right at the inner L-corner. On screen, that L-bracket load arena sits above five candidate brackets (`o₁..o₅`) generated by an AI CAD agent. Grading parts only by their **3D shape-overlap score** against a target silhouette rewards sleek designs (`o₁`) whose sharp inner notch quietly cracks under real weight.",
      callout: "Shape matching alone ignores internal forces: a part that looks right in 3D can still snap under its real load.",
      presetPatch: {
        rewardMode: "geometry",
        loadMagN: 1400,
        yieldStrengthMpa: 250,
        klBeta: 0.08,
        clipEps: 0.2
      },
      visibleLayers: [],
      focusHandles: [],
      hudIndices: [1],
      autoPlay: false,
      camera: { scale: 1.06, nx: 0.50, ny: 0.42 }
    },
    {
      id: "intro-2-cad-programs",
      kicker: "Parametric CAD Code",
      title: "Editable CAD Programs vs Static Mesh Trees",
      body: "Instead of predicting raw triangle soups or rigid CSG Boolean trees (fixed `union/subtract` blocks), modern CAD agents write **editable parametric CAD programs** (Python scripts in `CadQuery` or `build123d`: sketch profile → extrude thickness → round inner corner **fillet** → cut bolt hole). Each candidate card shows one generated script's geometry: `o₁` Thin-Neck, `o₂` Min-Mass, `o₃` Chamfered-Rib, `o₄` Heavy-Block, and `o₅` Hole-Clash.",
      callout: "Parametric CAD scripts let engineers edit hole sizes, ribs, and fillets cleanly, yet a tiny parameter tweak can break strength or collide with neighbors.",
      presetPatch: {
        rewardMode: "geometry",
        loadMagN: 1100,
        yieldStrengthMpa: 250,
        klBeta: 0.08,
        clipEps: 0.2
      },
      visibleLayers: [],
      focusHandles: [],
      hudIndices: [1, 3],
      autoPlay: false,
      camera: { scale: 1.0, nx: 0.50, ny: 0.50 }
    },
    {
      id: "intro-3-stress",
      kicker: "Mechanics Primer",
      title: "Bending Stress, Yield Strength, and Safety Factor",
      body: "Pulling down at the arm tip creates bending torque `M` peaking at the inner corner. Engineers combine tension and shear into **von Mises stress `σ_vm`** measured in megapascals (`MPa`; `250 MPa` is ~`2,500×` atmospheric pressure, like hanging `2.5 tonnes` from a `1 cm²` rod) and compare it to alloy **yield strength `σ_y`**. Their ratio is **safety factor `SF = σ_y / σ_vm`** (`< 1.0` fails; `≥ 1.25` is healthy). Adding a **fillet** (rounded inner corner), **chamfer** (angled bevel), or **gusset/rib** (the green triangular brace) lowers corner stress.",
      callout: "Red corner glows and jagged crack lines mark spots where local von Mises stress exceeds yield strength (SF < 1.0).",
      presetPatch: {
        rewardMode: "geometry",
        loadMagN: 1650,
        yieldStrengthMpa: 250,
        klBeta: 0.08,
        clipEps: 0.2
      },
      visibleLayers: ["grpo"],
      focusHandles: [],
      hudIndices: [2, 3],
      autoPlay: false,
      camera: { scale: 1.14, nx: 0.42, ny: 0.68 }
    },
    {
      id: "intro-4-visual-trap",
      kicker: "The Visual Trap",
      title: "Why High Volumetric IoU Hides Sharp Corner Cracks",
      body: "Geometry benchmarks often grade parts using **Volumetric Intersection over Union (`IoU = |A ∩ B| / |A ∪ B|`)**, the shared overlap volume divided by the combined union volume (`1.0` = exact shape match). Because rounding a sharp inner corner with a small fillet barely changes total volume, a razor-sharp notch scores nearly the same `IoU` as a strong rounded corner. Yet **stress concentration factor `K_t`** (force-line crowding around the notch) spikes as corner radius shrinks, cracking `o₁` Thin-Neck.",
      callout: "A 1.4 mm corner notch barely shifts bulk IoU, yet it can triple local bending stress compared to a wide fillet.",
      presetPatch: {
        rewardMode: "geometry",
        loadMagN: 1800,
        yieldStrengthMpa: 250,
        klBeta: 0.08,
        clipEps: 0.2
      },
      visibleLayers: [],
      focusHandles: [],
      hudIndices: [1, 2],
      autoPlay: false,
      camera: { scale: 1.08, nx: 0.34, ny: 0.72 }
    },
    {
      id: "intro-5-grpo-loop",
      kicker: "Physics-Verified RL",
      title: "Two-Tier Verification and Group-Relative Policy Updates",
      body: "To keep AI-written brackets physically viable, we cascade a two-tier verifier. Tier 1 runs fast OpenCASCADE (`OCCT`) checks to catch invalid CAD syntax and clashes against the red **keep-out pin** (an adjacent bolt or housing, eliminating `o₅` Hole-Clash). Tier 2 runs finite-element stress analysis (`FEA`) to score `SF`. **Group Relative Policy Optimization (`GRPO`)** compares all `G = 5` brackets against their group mean to compute advantage `A_i`, lifting colored probability bars `π` onto strong clash-free parts like `o₃` Chamfered-Rib.",
      callout: "Green A > 0 pills lift a candidate's sampling probability π across epochs; red A < 0 pills push fragile or clashing designs down.",
      presetPatch: {
        rewardMode: "physics",
        loadMagN: 1100,
        yieldStrengthMpa: 250,
        klBeta: 0.08,
        clipEps: 0.2
      },
      visibleLayers: ["pin", "grpo", "policy"],
      focusHandles: [],
      hudIndices: [0, 1],
      autoPlay: true,
      camera: { scale: 1.0, nx: 0.50, ny: 0.50 }
    }
  ],
  steps: [
    {
      id: "geom-fracture",
      title: "Visual IoU Trap: Thin-Neck Fractures",
      body: "We start by measuring why geometry-only scoring misleads a CAD agent under real weight. Volumetric `IoU` checks only how closely a candidate overlaps a target solid (as in geometry-rewarded CAD fine-tuning), ignoring sharp inner corners where bending torque peaks. On the bottom cards, `o₁` Thin-Neck wins the overlap score even as its inner corner glows red. Raise **External Load `F`** (or drag the orange Load Tip handle, which tilts both force magnitude `F` and pull angle) to watch `SF = σ_y / σ_vm` fall below `1.0` and crack.",
      tryPrompt:
        "Raise External Load F to ≥ 1400 N (or drag the orange Load Tip handle) and watch SF collapse across Thin-Neck and Min-Mass.",
      presetPatch: {
        rewardMode: "geometry",
        loadMagN: 900,
        yieldStrengthMpa: 250,
        klBeta: 0.08,
        clipEps: 0.2
      },
      visibleControls: ["loadMagN", "rewardMode"],
      visibleLayers: [],
      focusHandles: ["loadTip"],
      hudIndices: [3, 1, 2],
      usesClock: false,
      resetSimOnEnter: true,
      camera: { scale: 1.0, nx: 0.50, ny: 0.50 },
      goal: {
        prompt: "Raise External Load F to ≥ 1400 N to expose safety-factor collapse under Geometry IoU Only",
        check: (sim, params) => getEffectiveInputs(sim, params).loadMagN >= 1400,
        progressText: (sim, params) => {
          const inp = getEffectiveInputs(sim, params);
          const thin = evaluateBracketGroup({ ...inp, policyProbs: sim.policyProbs })[0];
          return `Load F = ${inp.loadMagN} / 1400 N · Thin-Neck SF = ${thin.safetyFactor.toFixed(2)}`;
        },
        insight:
          "Volumetric IoU ignores sharp fillet stress concentrations K_t, rewarding fragile thin-neck brackets that fracture under load."
      },
      whyExplanation:
        "Raising the external load pushes the sharp inner corner of Thin-Neck past the alloy's yield limit (250 MPa), yet its volumetric IoU overlap score stays unchanged. Because a sharp notch removes almost no material, a geometry-only reward cannot separate a brittle crack starter from a reinforced corner. Physics-grounded RL agents must pair shape rewards with real stress evaluators so optimization never rewards fragile failure modes.",
      takeaway:
        "Geometry-only IoU rewards visual similarity while remaining blind to fillet stress concentrations and structural yield.",
      formalization: {
        label: "Fillet Stress Concentration & IoU Blindness",
        formula:
          "\\sigma_{\\text{vm}} \\propto K_t\\,\\frac{M}{S}, \\qquad K_t = 1 + 1.35\\sqrt{\\frac{t}{r_{\\text{fillet}}}}",
        note: "Here $M$ is bending moment at the corner, $S$ is arm section modulus, $t$ is arm thickness, and $r_{\\text{fillet}}$ is inner corner radius: a tiny $1.4\\text{ mm}$ fillet barely alters bulk IoU yet triples local stress.",
        citations: ["cadrille2026"]
      }
    },
    {
      id: "two-tier-physics",
      title: "Two-Tier OCCT + FEA Physics Reward",
      bridgePages: [
        {
          id: "bridge-iou-to-twotier",
          kicker: "Concept Bridge",
          title: "Filtering Invalid Shapes Before Running Expensive Stress Checks",
          body: "Now that you saw visual `IoU` pick a cracking bracket, how do we fix the reward without blowing compute on broken shapes? Running finite-element stress (`FEA`) takes far longer than solid intersection checks. Production pipelines cascade two verifier tiers: Tier 1 uses `OCCT` to reject invalid scripts and clashes against the red keep-out pin (`o₅` Hole-Clash). Tier 2 runs `FEA` on survivors to score `SF = σ_y / σ_vm` and compute group advantages `A_i` (green/red pills below) favoring `o₃` Chamfered-Rib.",
          callout: "Tier 1 rejects CAD syntax errors and pin clashes cheaply; Tier 2 FEA scores real load survival across the survivors.",
          presetPatch: {
            rewardMode: "physics",
            loadMagN: 1100,
            yieldStrengthMpa: 250,
            klBeta: 0.08,
            clipEps: 0.2
          },
          visibleLayers: ["pin", "grpo"],
          focusHandles: [],
          hudIndices: [2, 3],
          autoPlay: false,
          camera: { scale: 1.05, nx: 0.48, ny: 0.46 }
        }
      ],
      body: "With the fragile `o₁` failure clear, we switch to a two-tier physics verifier for structural CAD agents. Tier 1 checks CAD validity and keep-out pin clearance in OCCT, immediately rejecting colliding brackets like `o₅` Hole-Clash. Tier 2 evaluates structural safety factor `SF = σ_y / σ_vm` and balances mass across surviving designs (`o₁` Thin-Neck, `o₂` Min-Mass, `o₃` Chamfered-Rib, `o₄` Heavy-Block). Watch green `A > 0` advantage pills move onto `o₃` Chamfered-Rib.",
      tryPrompt:
        "Watch Physics-Verified GRPO shift onto o₃ Chamfered-Rib, and drag the red Keep-Out Pin into the gusset zone (or adjust σ_y) to test collision gating.",
      presetPatch: {
        rewardMode: "physics",
        loadMagN: 1100,
        yieldStrengthMpa: 250,
        klBeta: 0.08,
        clipEps: 0.2
      },
      visibleControls: ["rewardMode", "yieldStrengthMpa"],
      visibleLayers: ["pin", "grpo"],
      focusHandles: ["pin", "loadTip"],
      hudIndices: [0, 1, 2],
      usesClock: true,
      autoPlay: true,
      resetSimOnEnter: true,
      camera: { scale: 1.0, nx: 0.50, ny: 0.50 },
      goal: {
        prompt: "Let Physics-Verified GRPO run until Chamfered-Rib (o₃) reaches ≥ 45% policy probability (or test pin clash)",
        check: (sim, params) => {
          const evals = getEvals(sim, params);
          return (sim.policyProbs[2] ?? 0) >= 0.45 || evals.some((e) => e.spec.id === "o3" && e.pinCollision);
        },
        progressText: (sim) =>
          `Epoch ${sim.epoch} · Chamfered-Rib π = ${((sim.policyProbs[2] ?? 0.2) * 100).toFixed(0)}% / 45%`,
        insight:
          "Tier 1 B-Rep collision checks plus Tier 2 FEA safety factors invert advantages away from fractured or clashing parts."
      },
      whyExplanation:
        "Turning on two-tier physics verification gates out any bracket intersecting the keep-out pin before rewarding high safety factor and low mass. Fragile thin-neck designs flip immediately to negative advantage A < 0, shifting sampling probability onto the stiffened Chamfered-Rib bracket. Standardizing scores inside the group transforms sparse pass-or-fail CAD checks and stress metrics into clean policy updates.",
      takeaway:
        "Two-tier OCCT collision gating and FEA safety-factor scoring steer GRPO directly toward mechanically viable ribbed brackets.",
      formalization: {
        label: "Group-Relative Advantage Normalization",
        formula:
          "A_i = \\frac{R_i - \\operatorname{mean}(\\{R_j\\}_{j=1}^G)}{\\operatorname{std}(\\{R_j\\}_{j=1}^G) + \\epsilon_0}",
        note: "GRPO compares candidates within each sampled group of size $G=5$ (with tiny stabilizer $\\epsilon_0$ preventing division by zero when rewards tie), turning compiler and FEA checks into critic-free advantages.",
        citations: ["shao2024", "son2026cad", "giles2000"]
      }
    },
    {
      id: "kl-clip-evolution",
      title: "GRPO Clipped Ratio & KL Regularization",
      bridgePages: [
        {
          id: "bridge-reward-to-grpo",
          kicker: "Concept Bridge",
          title: "How GRPO Updates the Policy Without a Critic Network",
          body: "Standard **Proximal Policy Optimization (`PPO`)** trains a second large neural network called a critic just to predict average rewards, which is costly in GPU memory for CAD code models. `GRPO` skips the critic: it samples `G = 5` brackets per prompt and standardizes rewards as `A_i` (with tiny `ε₀` preventing division by zero if all 5 tie). Two guardrails stabilize updates: `PPO` clipping (`ε`) caps ratio `r_i = π_θ / π_old`, while asymmetric **KL divergence** `D_KL(π_θ || π_ref) = Σ π_θ log(π_θ / π_ref)` scaled by `β` tethers `π_θ` near reference `π_ref`.",
          callout: "Relative group normalization replaces the critic; ratio clipping ε and KL tether β stop premature collapse onto a single template.",
          presetPatch: {
            rewardMode: "physics",
            loadMagN: 1100,
            yieldStrengthMpa: 250,
            klBeta: 0.08,
            clipEps: 0.2
          },
          visibleLayers: ["pin", "grpo", "policy"],
          focusHandles: [],
          hudIndices: [0, 1],
          autoPlay: false,
          camera: { scale: 1.02, nx: 0.50, ny: 0.56 }
        }
      ],
      body: "Now that physics rewards rank the five candidates, we control how fast the policy updates its colored probability bars `π`. GRPO (Shao et al., 2024) computes each candidate's probability ratio `r_i = π_θ / π_old`, clips jumps outside `[1 − ε, 1 + ε]`, and adds **KL divergence penalty `β · D_KL`** (a tether measuring how far updated probabilities `π_θ` drift from starting reference `π_ref`). Adjust `KL Penalty β` and `PPO Clip ε`, step epochs, and complete the Concept Check.",
      tryPrompt:
        "Adjust KL Penalty β and PPO Clip ε, step GRPO epochs, and answer the Concept Check.",
      presetPatch: {
        rewardMode: "physics",
        loadMagN: 1100,
        yieldStrengthMpa: 250,
        klBeta: 0.04,
        clipEps: 0.25
      },
      visibleControls: ["klBeta", "clipEps"],
      visibleLayers: ["pin", "grpo", "policy"],
      focusHandles: ["loadTip", "pin"],
      hudIndices: [0, 1, 2, 3],
      usesClock: true,
      autoPlay: false,
      resetSimOnEnter: true,
      camera: { scale: 1.0, nx: 0.50, ny: 0.50 },
      microCheck: {
        question:
          "Why does GRPO combine PPO ratio clipping ε with a KL penalty β·D_KL(π_θ || π_ref)?",
        options: [
          "KL penalty disables Tier 1 OCCT collision checks after the first epoch.",
          "Clipping forces all 5 candidate scripts to remain fixed at 20% probability forever.",
          "Clipping bounds single-step probability ratio jumps while KL prevents premature collapse onto one template before load cases vary.",
          "Both terms replace FEA stress evaluations with volumetric IoU to speed up rollouts."
        ],
        correctIndex: 2,
        hint: "Think about what happens if one candidate dominates early: how do bounded ratio steps and pulling gently toward π_ref preserve exploration?",
        explanation:
          "Clipping r_i = π_θ / π_old within [1 − ε, 1 + ε] stabilizes updates, while β·D_KL keeps policy diversity alive."
      },
      whyExplanation:
        "Probability ratio clipping stops a single lucky bracket from hijacking the entire policy inside one gradient step, while the KL penalty tethers drift back toward the reference model. Together they preserve topological diversity long enough to discover better designs when loads or keep-out pins move. Without both guardrails, critic-free policy search collapses prematurely onto one rigid bracket template.",
      takeaway:
        "Ratio clipping and KL regularization stabilize critic-free GRPO updates without collapsing exploration prematurely.",
      formalization: {
        label: "DeepSeekMath Clipped GRPO Objective",
        formula:
          "\\mathcal{J}_{\\text{GRPO}} = \\frac{1}{G}\\sum_{i=1}^G \\min\\!\\big(r_i A_i,\\; \\operatorname{clip}(r_i, 1\\pm\\varepsilon) A_i\\big) - \\beta\\,D_{\\text{KL}}(\\pi_\\theta \\| \\pi_{\\text{ref}})",
        note: "Clipping acts strictly on the probability ratio $r_i$, never the advantage $A_i$, preserving gradient direction inside trust bounds.",
        citations: ["shao2024"]
      }
    },
    {
      id: "extreme-overload",
      title: "Extreme Overload & Material Adaptation",
      bridgePages: [
        {
          id: "bridge-kl-to-overload",
          kicker: "Concept Bridge",
          title: "What Happens When Operating Specs Shift Mid-Design?",
          body: "In real engineering projects, loads climb and cheaper alloys replace aerospace-grade metals. A supervised AI trained on static labels keeps outputting yesterday's favorite lightweight rib even after it cracks under the new spec. Because our two-tier GRPO loop queries live FEA stress on every candidate, changing F or alloy yield strength σ_y immediately turns o3 Chamfered-Rib's advantage negative and shifts probability mass onto stiffer o4 Heavy-Block.",
          callout: "Live physics verifiers re-rank candidate topologies whenever load magnitude F or alloy yield strength σ_y changes.",
          presetPatch: {
            rewardMode: "physics",
            loadMagN: 2200,
            yieldStrengthMpa: 180,
            klBeta: 0.06,
            clipEps: 0.25
          },
          visibleLayers: ["pin", "grpo"],
          focusHandles: [],
          hudIndices: [1, 2, 3],
          autoPlay: false,
          camera: { scale: 1.04, nx: 0.50, ny: 0.48 }
        }
      ],
      body: "Finally, we stress-test the regularized GRPO policy under an extreme spec: a heavy `2200 N` load combined with a softer `180 MPa` alloy. Even `o₃` Chamfered-Rib drops below yield (`SF < 1.0`) and cracks, shifting probability onto stiffer `o₄` Heavy-Block. Strengthen the alloy (`σ_y`) or reduce `F` to rescue `o₃` past the marginal `SF ≥ 1.15` rescue threshold (below the full `1.25` design target).",
      tryPrompt:
        "Raise Yield Strength σ_y ≥ 260 MPa (or lower External Load F ≤ 1300 N) to rescue o₃ Chamfered-Rib past SF ≥ 1.15.",
      presetPatch: {
        rewardMode: "physics",
        loadMagN: 2200,
        yieldStrengthMpa: 180,
        klBeta: 0.06,
        clipEps: 0.25
      },
      visibleControls: ["loadMagN", "yieldStrengthMpa", "rewardMode"],
      visibleLayers: ["pin", "grpo", "policy"],
      focusHandles: ["loadTip", "pin"],
      hudIndices: [0, 1, 2, 3],
      usesClock: true,
      autoPlay: true,
      resetSimOnEnter: true,
      camera: { scale: 1.0, nx: 0.50, ny: 0.50 },
      goal: {
        prompt: "Raise σ_y ≥ 260 MPa or reduce Load F ≤ 1300 N so Chamfered-Rib (o₃) clears SF ≥ 1.15",
        check: (sim, params) => {
          const inp = getEffectiveInputs(sim, params);
          const evs = evaluateBracketGroup({ ...inp, policyProbs: sim.policyProbs });
          const o3 = evs.find((e) => e.spec.id === "o3");
          return Boolean(o3 && o3.safetyFactor >= 1.15);
        },
        progressText: (sim, params) => {
          const inp = getEffectiveInputs(sim, params);
          const evs = evaluateBracketGroup({ ...inp, policyProbs: sim.policyProbs });
          const o3 = evs.find((e) => e.spec.id === "o3")!;
          return `o₃ SF = ${o3.safetyFactor.toFixed(2)} / 1.15 rescue (1.25 ideal) · F=${inp.loadMagN}N · σ_y=${inp.yieldStrengthMpa}MPa`;
        },
        insight:
          "Because the FEA verifier evaluates physical stress live, changing load or material specs immediately re-ranks the policy toward safe geometries."
      },
      whyExplanation:
        "Raising alloy yield strength σ_y or easing the external load restores the safety margin on the lighter ribbed bracket, immediately swinging its group advantage back into positive territory. Because the verifier queries live mechanical stress at every step rather than memorized labels, the policy adapts automatically to new materials and operating envelopes. This closed-loop coupling lets agentic CAD systems generalize beyond their initial training specs.",
      takeaway:
        "Physics-verified GRPO dynamically shifts probability mass toward stiffer topologies whenever loads exceed lightweight safety margins.",
      formalization: {
        label: "Live Stress Safety Envelope",
        formula:
          "\\text{SF}(o_i) = \\frac{\\sigma_y}{\\sigma_{\\text{vm}}(F, \\theta_{\\text{load}}, o_i)} \\ge 1.25",
        note: "Clearing $\\text{SF} \\ge 1.15$ rescues a part out of immediate yield failure, while $\\text{SF} \\ge 1.25$ provides the full design safety envelope.",
        citations: ["son2026cad", "giles2000"]
      }
    }
  ],
  masteryQuiz: [
    {
      id: "lab23-q1",
      kicker: "Concept Check",
      title: "Why Volumetric IoU Misses Structural Cracks",
      question:
        "Why can a thin-neck L-bracket score very high Volumetric IoU against a target shape while still snapping under bending load?",
      options: [
        "Volumetric IoU always assigns zero penalty to brackets made of soft alloys.",
        "Rounding a sharp inner corner barely changes bulk volume, so IoU ignores the sharp fillet stress concentration factor K_t.",
        "Volumetric IoU measures surface roughness rather than total solid overlap.",
        "Sharp corners carry less bending torque than wide, curved fillets."
      ],
      correctIndex: 1,
      hint: "Compare how much total volume a 1.4 mm corner fillet adds versus how strongly it cuts peak inner-corner stress.",
      explanation:
        "Bulk overlap metrics like IoU are nearly blind to tiny corner radii, yet sharp notches amplify local von Mises stress through K_t = 1 + 1.35 * sqrt(t / r_fillet).",
      presetPatch: {
        rewardMode: "geometry",
        loadMagN: 1650,
        yieldStrengthMpa: 250,
        klBeta: 0.08,
        clipEps: 0.2
      },
      visibleLayers: [],
      camera: { scale: 1.05, nx: 0.36, ny: 0.72 }
    },
    {
      id: "lab23-q2",
      kicker: "Concept Check",
      title: "Reading von Mises Stress and Safety Factor",
      question:
        "Suppose a bracket experiences a peak inner-corner von Mises stress of σ_vm = 275 MPa and is built from an alloy with yield strength σ_y = 250 MPa. What is its safety factor SF and status?",
      options: [
        "SF = 1.10, meaning it has a healthy 10% structural margin.",
        "SF = 2.00, because yield strength is doubled inside a fillet.",
        "SF = 0.91, meaning local stress exceeds yield and the bracket yields or cracks.",
        "SF = 0.00, because bending stress is unrelated to material yield strength."
      ],
      correctIndex: 2,
      hint: "Recall the definition SF = σ_y / σ_vm and compare σ_vm against σ_y.",
      explanation:
        "SF = 250 / 275 ≈ 0.91 < 1.0, so the peak combined stress exceeds the material yield limit, triggering permanent yielding or fracture.",
      presetPatch: {
        rewardMode: "geometry",
        loadMagN: 1500,
        yieldStrengthMpa: 250,
        klBeta: 0.08,
        clipEps: 0.2
      },
      visibleLayers: ["grpo"],
      camera: { scale: 1.02, nx: 0.45, ny: 0.65 }
    },
    {
      id: "lab23-q3",
      kicker: "Concept Check",
      title: "Two-Tier Verification Pipeline",
      question:
        "In a two-tier physics verifier for agentic CAD, why do systems run OpenCASCADE (OCCT) checks before finite-element stress (FEA) solves?",
      options: [
        "OCCT checks directly predict alloy yield strength without needing material constants.",
        "Running FEA first would automatically delete the keep-out mounting pin.",
        "Tier 2 FEA can only measure volumetric IoU on unmeshed Python scripts.",
        "Fast Tier 1 OCCT checks cheaply reject broken geometry and keep-out pin clashes before spending compute on expensive Tier 2 FEA stress solves."
      ],
      correctIndex: 3,
      hint: "Think about the relative compute cost and dependency between valid clash-free geometry and meshing for FEA.",
      explanation:
        "Cascading fast geometric validity and collision gating (Tier 1 OCCT) ahead of structural FEA (Tier 2) saves compute and stops colliding brackets like o5 from scoring high.",
      presetPatch: {
        rewardMode: "physics",
        loadMagN: 1100,
        yieldStrengthMpa: 250,
        klBeta: 0.08,
        clipEps: 0.2
      },
      visibleLayers: ["pin", "grpo"],
      camera: { scale: 1.0, nx: 0.50, ny: 0.50 }
    },
    {
      id: "lab23-q4",
      kicker: "Concept Check",
      title: "Critic-Free GRPO Advantages",
      question:
        "How does Group Relative Policy Optimization (GRPO) avoid training a separate memory-heavy critic network?",
      options: [
        "It samples a group of G candidates for the same prompt and standardizes each reward against the group's own mean and standard deviation.",
        "It replaces all reward signals with a constant +1 bonus for valid Python syntax.",
        "It freezes the policy weights so probabilities never change between epochs.",
        "It trains a second CAD model to predict ground-truth volumetric IoU."
      ],
      correctIndex: 0,
      hint: "Look at the numerator and denominator of A_i = (R_i - mean) / (std + ε_0).",
      explanation:
        "By scoring each sampled bracket relative to its G = 5 siblings in the same group, GRPO builds an unbiased, low-variance baseline without a learned value critic.",
      presetPatch: {
        rewardMode: "physics",
        loadMagN: 1100,
        yieldStrengthMpa: 250,
        klBeta: 0.08,
        clipEps: 0.2
      },
      visibleLayers: ["pin", "grpo", "policy"],
      camera: { scale: 1.0, nx: 0.50, ny: 0.52 }
    },
    {
      id: "lab23-q5",
      kicker: "Concept Check",
      title: "Adapting When Load and Material Specs Change",
      question:
        "When load F jumps to 2200 N and alloy yield strength drops to 180 MPa, what makes a physics-verified GRPO loop pivot from o3 Chamfered-Rib to o4 Heavy-Block?",
      options: [
        "The KL penalty β hard-codes o4 Heavy-Block as the permanent winner after epoch 10.",
        "Live Tier 2 FEA immediately drops o3's safety factor below yield, flipping its relative advantage A_i negative while o4 stays positive.",
        "The keep-out pin moves inside o3's mounting hole whenever yield strength falls.",
        "Ratio clipping ε ignores all rewards above 2000 N and selects the heaviest candidate randomly."
      ],
      correctIndex: 1,
      hint: "Compare memorized static labels against querying physical stress live at each operating spec.",
      explanation:
        "Because stress is recomputed live from F and σ_y, any spec shift that breaks a lighter rib immediately inverts its group advantage toward a stiffer surviving topology.",
      presetPatch: {
        rewardMode: "physics",
        loadMagN: 2200,
        yieldStrengthMpa: 180,
        klBeta: 0.06,
        clipEps: 0.25
      },
      visibleLayers: ["pin", "grpo", "policy"],
      camera: { scale: 1.0, nx: 0.50, ny: 0.50 }
    }
  ],
  diveDeeper: [
    {
      id: "grpo-objective",
      title: "Exact DeepSeekMath GRPO Objective",
      category: "theory",
      formula: "A_i = \\frac{R_i - \\operatorname{mean}(\\{R_j\\}_{j=1}^G)}{\\operatorname{std}(\\{R_j\\}_{j=1}^G) + \\epsilon_0}, \\qquad \\mathcal{J}_{\\text{GRPO}} = \\frac{1}{G}\\sum_{i=1}^G \\min\\!\\big(r_i A_i,\\; \\operatorname{clip}(r_i, 1\\pm\\varepsilon) A_i\\big) - \\beta\\,D_{\\text{KL}}(\\pi_\\theta \\| \\pi_{\\text{ref}})",
      markdown:
        "Group Relative Policy Optimization [@shao2024] eliminates the memory-heavy learned critic of PPO by standardizing rewards across $G$ sampled completions for the same prompt. In programmatic CAD generation, this makes sparse compiler/FEA signals stable and critic-free.",
      citations: ["shao2024"]
    },
    {
      id: "cadrille-rl",
      title: "cadrille: Multi-Modal CAD & Syntax/IoU RL",
      category: "architecture",
      markdown:
        "[@cadrille2026] demonstrated that fine-tuning vision-language models with GRPO on `CadQuery` / `build123d` Python scripts dramatically boosts geometric reconstruction IoU from point clouds and images. However, purely geometric rewards still leave mechanical viability unverified, motivating physics-in-the-loop verifiers.",
      citations: ["cadrille2026"]
    },
    {
      id: "fea-agents",
      title: "FEA-in-the-Loop Agents & Continuous B-Rep Tuning",
      category: "systems",
      markdown:
        "Discrete topological RL chooses feature structure (ribs, fillets, holes), while continuous adjoint sensitivities [@giles2000] and tool-augmented structural agents [@son2026cad] refine dimensions under `warp.fem` / OpenCASCADE solvers. Combining discrete B-Rep GRPO with Tier 1 geometric + Tier 2 conformal FEA gating closes the sim-to-build loop.",
      citations: ["son2026cad", "giles2000"]
    }
  ],
  initSim(): GrpoSimState {
    return initGrpoSim();
  },
  resetSim(sim) {
    const fresh = initGrpoSim();
    Object.assign(sim, fresh);
  },
  stepSim(sim, dt, params) {
    sim.stepAccum += dt;
    if (sim.stepAccum < 0.24) return;
    sim.stepAccum = 0;

    const evals = getEvals(sim, params);
    stepGrpoPolicy(sim, evals, {
      klBeta: Number(params.klBeta ?? 0.08),
      clipEps: Number(params.clipEps ?? 0.2)
    });
  },
  getHud(sim, params) {
    const inp = getEffectiveInputs(sim, params);
    const evals = getEvals(sim, params);
    const topProbIdx = sim.policyProbs.reduce(
      (best, p, i, arr) => (p > arr[best] ? i : best),
      0
    );
    const leader = evals[topProbIdx];

    return [
      {
        label: "GRPO Epoch",
        value: String(sim.epoch),
        tone: "blue"
      },
      {
        label: "Policy Leader",
        value: leader.spec.shortName,
        unit: `${(leader.policyProb * 100).toFixed(0)}%`,
        tone: leader.safetyFactor >= 1.25 && leader.occtValid ? "green" : "red"
      },
      {
        label: "Leader SF",
        value: leader.safetyFactor.toFixed(2),
        unit: leader.occtValid ? "" : "CLASH",
        tone: leader.safetyFactor >= 1.25 && leader.occtValid ? "green" : "red"
      },
      {
        label: "Load F",
        value: String(inp.loadMagN),
        unit: `N @ ${Math.round(inp.loadAngleDeg)}°`,
        tone: "orange"
      }
    ];
  },
  draw(ctx, safe, state) {
    const { sim, params, hoveredHandle, activeHandle } = state;
    const showPin = hasLayer(state, "pin");
    const showGrpo = hasLayer(state, "grpo");
    const showPolicy = hasLayer(state, "policy");
    lastShowGrpoMap.set(sim, showGrpo);
    const L = computeLayout(safe, showGrpo);
    const inp = getEffectiveInputs(sim, params);
    const evals = getEvals(sim, params);

    // 1. Top Hero Strip: Load Envelope Arena
    drawPanelFrame(
      ctx,
      L.heroPanel.x,
      L.heroPanel.y,
      L.heroPanel.w,
      L.heroPanel.h,
      L.heroPanel.w < 420
        ? "Load Arena"
        : showPin
          ? "Load Envelope Arena (Drag Load Tip F & Keep-Out Pin)"
          : "Load Envelope Arena (Drag Load Tip F)",
      inp.rewardMode === "physics" ? "OCCT + FEA" : "IoU ONLY",
      inp.rewardMode === "physics" ? PALETTE.green : PALETTE.orange
    );

    ctx.save();
    ctx.beginPath();
    ctx.rect(L.heroInner.x, L.heroInner.y, L.heroInner.w, L.heroInner.h);
    ctx.clip();

    const env = L.envBox;
    // Left mounting wall hatching
    const wallX = env.x;
    ctx.strokeStyle = "#94a3b8";
    ctx.lineWidth = 1.4;
    ctx.beginPath();
    ctx.moveTo(wallX, env.y - 6);
    ctx.lineTo(wallX, env.y + env.h + 6);
    ctx.stroke();
    for (let hy = env.y; hy <= env.y + env.h; hy += 8) {
      ctx.beginPath();
      ctx.moveTo(wallX - 8, hy + 6);
      ctx.lineTo(wallX, hy);
      ctx.stroke();
    }

    // Reference L-bracket envelope in arena (105x70 mm)
    const p00 = mmToEnv({ x: 0, y: 0 }, env);
    const p10 = mmToEnv({ x: 96, y: 0 }, env);
    const p11 = mmToEnv({ x: 96, y: 20 }, env);
    const p21 = mmToEnv({ x: 20, y: 20 }, env);
    const p22 = mmToEnv({ x: 20, y: 66 }, env);
    const p02 = mmToEnv({ x: 0, y: 66 }, env);

    ctx.beginPath();
    ctx.moveTo(p00.x, p00.y);
    ctx.lineTo(p10.x, p10.y);
    ctx.lineTo(p11.x, p11.y);
    ctx.lineTo(p21.x, p21.y);
    ctx.lineTo(p22.x, p22.y);
    ctx.lineTo(p02.x, p02.y);
    ctx.closePath();
    ctx.fillStyle = "rgba(42, 120, 214, 0.08)";
    ctx.fill();
    ctx.strokeStyle = PALETTE.blue;
    ctx.lineWidth = 1.6;
    ctx.stroke();

    // Gusset rib zone dashed hint
    const gA = mmToEnv({ x: 20, y: 42 }, env);
    const gB = mmToEnv({ x: 42, y: 20 }, env);
    ctx.beginPath();
    ctx.moveTo(p21.x, p21.y);
    ctx.lineTo(gA.x, gA.y);
    ctx.lineTo(gB.x, gB.y);
    ctx.closePath();
    ctx.strokeStyle = "rgba(27, 175, 122, 0.65)";
    ctx.setLineDash([4, 3]);
    ctx.stroke();
    ctx.setLineDash([]);

    // Load vector arrow from arm tip (88, 12) to draggable load tip
    const tipScr = mmToEnv({ x: 88, y: 12 }, env);
    const loadHandleScr = {
      x: env.x + sim.loadTipNorm.x * env.w,
      y: env.y + sim.loadTipNorm.y * env.h
    };
    drawArrow(ctx, tipScr.x, tipScr.y, loadHandleScr.x, loadHandleScr.y, {
      color: PALETTE.orange,
      lineWidth: 2.6,
      headLen: 9
    });
    if (isHandleFocused(state, "loadTip")) {
      drawDragHandle(
        ctx,
        {
          id: "loadTip",
          x: loadHandleScr.x,
          y: loadHandleScr.y,
          radius: 8,
          label: `F=${inp.loadMagN}N`
        },
        {
          hovered: hoveredHandle === "loadTip",
          active: activeHandle === "loadTip",
          accent: PALETTE.orange,
          labelOffsetY: 16,
          bounds: L.heroInner
        }
      );
    }

    // Draggable Keep-Out Mounting Pin (revealed when pin layer is active)
    if (showPin) {
      const pinScr = mmToEnv(inp.pinMm, env);
      ctx.save();
      ctx.beginPath();
      ctx.arc(pinScr.x, pinScr.y, 13, 0, Math.PI * 2);
      ctx.fillStyle = "rgba(227, 73, 72, 0.14)";
      ctx.fill();
      ctx.strokeStyle = PALETTE.red;
      ctx.lineWidth = 1.2;
      ctx.setLineDash([3, 2]);
      ctx.stroke();
      ctx.restore();

      if (isHandleFocused(state, "pin")) {
        drawDragHandle(
          ctx,
          {
            id: "pin",
            x: pinScr.x,
            y: pinScr.y,
            radius: 7.5,
            label: L.compactMobile ? "Pin" : "Keep-Out Pin"
          },
          {
            hovered: hoveredHandle === "pin",
            active: activeHandle === "pin",
            accent: PALETTE.red,
            labelOffsetY: -18,
            bounds: L.heroInner
          }
        );
      }
    }

    // Right side summary panel inside HeroStrip (desktop/tablet) or stacked pills on narrow mobile
    const sumX = env.x + env.w + 18;
    const sumW = Math.max(0, L.heroInner.x + L.heroInner.w - sumX - 4);
    const bestAdv = [...evals].sort((a, b) => b.advantage - a.advantage)[0];
    const topPolicy = [...evals].sort((a, b) => b.policyProb - a.policyProb)[0];
    const showSideBox = showGrpo && L.heroInner.w >= 380 && safe.w >= 420 && sumW >= 120;

    if (showSideBox) {
      drawRoundedBox(ctx, sumX, L.heroInner.y + 2, sumW, L.heroInner.h - 18, 10, {
        fill: "#f8fafc",
        stroke: PALETTE.line
      });
      ctx.font = '700 10.5px Inter, ui-sans-serif, system-ui, sans-serif';
      ctx.fillStyle = PALETTE.ink;
      ctx.textAlign = "left";
      ctx.textBaseline = "middle";
      ctx.fillText("GRPO Group Summary", sumX + 10, L.heroInner.y + 16, sumW - 20);

      ctx.font = '500 9.5px ui-monospace, SFMono-Regular, Menlo, monospace';
      ctx.fillStyle = PALETTE.sub;
      ctx.fillText(
        `Angle: ${Math.round(inp.loadAngleDeg)}° · σ_y=${inp.yieldStrengthMpa}MPa`,
        sumX + 10,
        L.heroInner.y + 33,
        sumW - 20
      );
      ctx.fillStyle = bestAdv.safetyFactor >= 1.25 ? PALETTE.green : PALETTE.red;
      ctx.fillText(
        `Top R: ${bestAdv.spec.shortName} (A=${bestAdv.advantage >= 0 ? "+" : ""}${bestAdv.advantage.toFixed(2)})`,
        sumX + 10,
        L.heroInner.y + 50,
        sumW - 20
      );
      ctx.fillStyle = PALETTE.blue;
      ctx.fillText(
        `Policy: ${topPolicy.spec.shortName} (${(topPolicy.policyProb * 100).toFixed(0)}%)`,
        sumX + 10,
        L.heroInner.y + 67,
        sumW - 20
      );
    }

    // Stress colorbar + gusset legend (and compact stacked GRPO pills on < 420px) at bottom of heroInner
    const legendY = L.heroInner.y + L.heroInner.h - 8;
    const stressBarW = Math.min(84, L.heroInner.w * 0.24);
    const barStartX = L.heroInner.x + 2;
    const barGrad = ctx.createLinearGradient(barStartX, 0, barStartX + stressBarW, 0);
    barGrad.addColorStop(0, PALETTE.blue);
    barGrad.addColorStop(0.65, PALETTE.amber);
    barGrad.addColorStop(1, PALETTE.red);
    ctx.fillStyle = barGrad;
    ctx.fillRect(barStartX, legendY - 3, stressBarW, 5);
    ctx.font = '600 8px ui-monospace, SFMono-Regular, Menlo, monospace';
    ctx.fillStyle = PALETTE.sub;
    ctx.textAlign = "left";
    ctx.textBaseline = "middle";
    ctx.fillText(
      `σ_vm/σ_y  ·  Green dash = Gusset rib`,
      barStartX + stressBarW + 6,
      legendY,
      Math.max(40, L.heroInner.w - stressBarW - 10)
    );

    if (showGrpo && !showSideBox) {
      drawPillRow(
        ctx,
        [
          {
            text: `Top: ${bestAdv.spec.shortName} A=${bestAdv.advantage >= 0 ? "+" : ""}${bestAdv.advantage.toFixed(1)}`,
            color: bestAdv.safetyFactor >= 1.25 ? PALETTE.green : PALETTE.red,
            bg: "#f8fafc",
            border: PALETTE.line
          },
          {
            text: `π: ${topPolicy.spec.shortName} ${(topPolicy.policyProb * 100).toFixed(0)}%`,
            color: PALETTE.blue,
            bg: "#eff6ff",
            border: "#bfdbfe"
          }
        ],
        L.heroInner.x,
        legendY - 20,
        L.heroInner.w,
        {
          align: "left",
          font: '600 8.5px ui-monospace, SFMono-Regular, Menlo, monospace',
          rowH: 17,
          padX: 5,
          padY: 1.5
        }
      );
    }

    ctx.restore();

    // 2. Bottom G = 5 Candidate Blueprint Cards
    evals.forEach((ev, idx) => {
      const col = idx % L.cols;
      const row = Math.floor(idx / L.cols);
      const cx = L.cardsRow.x + col * (L.cardWidth + L.cardGap);
      const cy = L.cardsRow.y + row * (L.cardHeight + L.cardGap);
      const cw = L.cardWidth;
      const ch = L.cardHeight;
      const compactCard = ch < 145 || cw < 138;
      const narrowCard = cw < 126;

      const fractured = ev.safetyFactor < 1.0;
      const marginal = ev.safetyFactor >= 1.0 && ev.safetyFactor < 1.25;
      const isWinner = ev.advantage > 0.5;
      const cardBorder = !ev.occtValid || fractured
        ? "#fca5a5"
        : isWinner
          ? PALETTE.green
          : PALETTE.line;

      drawRoundedBox(ctx, cx, cy, cw, ch, 12, {
        fill: "rgba(255, 255, 255, 0.94)",
        stroke: cardBorder,
        lineWidth: isWinner ? 1.8 : 1.2,
        shadow: true
      });

      ctx.save();
      ctx.beginPath();
      ctx.rect(cx + 4, cy + 4, cw - 8, ch - 8);
      ctx.clip();

      // Card Header
      ctx.font = '700 11px ui-monospace, SFMono-Regular, Menlo, monospace';
      ctx.fillStyle = PALETTE.ink;
      ctx.textAlign = "left";
      ctx.textBaseline = "middle";
      ctx.fillText(`${ev.spec.id}: ${ev.spec.shortName}`, cx + 10, cy + 16, cw - 20);

      // Status dot
      ctx.beginPath();
      ctx.arc(cx + cw - 12, cy + 16, 4, 0, Math.PI * 2);
      ctx.fillStyle = !ev.occtValid || fractured
        ? PALETTE.red
        : marginal
          ? PALETTE.amber
          : PALETTE.green;
      ctx.fill();

      // Vector L-bracket cross section inside middle box
      const bx = cx + 10;
      const by = cy + (compactCard ? 22 : 25);
      const bw = Math.max(36, cw - 20);
      const bh = Math.max(
        22,
        ch -
          (compactCard
            ? showPolicy
              ? 78
              : showGrpo
                ? 62
                : 48
            : showPolicy
              ? 118
              : showGrpo
                ? 98
                : 80)
      );
      const bBox = { x: bx, y: by, w: bw, h: bh };

      const t = ev.spec.thicknessMm;
      const legTop = mmToEnv({ x: 0, y: 60 }, bBox);
      const legInnerTop = mmToEnv({ x: t, y: 60 }, bBox);
      const innerCorner = mmToEnv({ x: t, y: t }, bBox);
      const armInnerEnd = mmToEnv({ x: 92, y: t }, bBox);
      const armOuterEnd = mmToEnv({ x: 92, y: 0 }, bBox);
      const outerCorner = mmToEnv({ x: 0, y: 0 }, bBox);

      // Draw L-bracket body
      ctx.beginPath();
      ctx.moveTo(outerCorner.x, outerCorner.y);
      ctx.lineTo(armOuterEnd.x, armOuterEnd.y);
      ctx.lineTo(armInnerEnd.x, armInnerEnd.y);
      ctx.lineTo(innerCorner.x, innerCorner.y);
      ctx.lineTo(legInnerTop.x, legInnerTop.y);
      ctx.lineTo(legTop.x, legTop.y);
      ctx.closePath();

      ctx.fillStyle = !ev.occtValid
        ? "rgba(227, 73, 72, 0.14)"
        : fractured
          ? "rgba(227, 73, 72, 0.12)"
          : "rgba(42, 120, 214, 0.12)";
      ctx.fill();
      ctx.strokeStyle = !ev.occtValid || fractured ? PALETTE.red : PALETTE.ink;
      ctx.lineWidth = 1.6;
      ctx.stroke();

      // Gusset rib if present
      if (ev.spec.hasRib) {
        const rA = mmToEnv({ x: t, y: 40 }, bBox);
        const rB = mmToEnv({ x: 40, y: t }, bBox);
        ctx.beginPath();
        ctx.moveTo(innerCorner.x, innerCorner.y);
        ctx.lineTo(rA.x, rA.y);
        ctx.lineTo(rB.x, rB.y);
        ctx.closePath();
        ctx.fillStyle = "rgba(27, 175, 122, 0.25)";
        ctx.fill();
        ctx.strokeStyle = PALETTE.green;
        ctx.lineWidth = 1.3;
        ctx.stroke();
      }

      // Weight-saving slot cutout
      if (ev.spec.hasCutout) {
        const c1 = mmToEnv({ x: 34, y: t * 0.25 }, bBox);
        const c2 = mmToEnv({ x: 56, y: t * 0.75 }, bBox);
        drawRoundedBox(
          ctx,
          Math.min(c1.x, c2.x),
          Math.min(c1.y, c2.y),
          Math.abs(c2.x - c1.x),
          Math.max(3, Math.abs(c2.y - c1.y)),
          2,
          { fill: "#ffffff", stroke: PALETTE.mute, lineWidth: 1 }
        );
      }

      // Mounting hole
      const hScr = mmToEnv(ev.spec.holeCenterMm, bBox);
      ctx.beginPath();
      ctx.arc(hScr.x, hScr.y, Math.max(2.5, (ev.spec.holeRadiusMm / 105) * bw), 0, Math.PI * 2);
      ctx.fillStyle = "#ffffff";
      ctx.fill();
      ctx.strokeStyle = ev.spec.id === "o5" ? PALETTE.red : PALETTE.sub;
      ctx.lineWidth = 1.2;
      ctx.stroke();

      // Pin overlay dot inside card (only when pin layer active)
      if (showPin) {
        const pCard = mmToEnv(inp.pinMm, bBox);
        ctx.beginPath();
        ctx.arc(pCard.x, pCard.y, 3.5, 0, Math.PI * 2);
        ctx.fillStyle = ev.pinCollision ? PALETTE.red : "rgba(227, 73, 72, 0.35)";
        ctx.fill();
      }

      // Von Mises Stress Hotspot Glow at inner corner
      const stressRatio = Math.min(1.5, ev.sigmaVmMpa / Math.max(1, inp.yieldStrengthMpa));
      const hotCol =
        stressRatio >= 1.0
          ? "rgba(227, 73, 72, 0.65)"
          : stressRatio >= 0.75
            ? "rgba(237, 161, 0, 0.55)"
            : "rgba(42, 120, 214, 0.45)";
      const grad = ctx.createRadialGradient(
        innerCorner.x,
        innerCorner.y,
        1,
        innerCorner.x,
        innerCorner.y,
        16
      );
      grad.addColorStop(0, hotCol);
      grad.addColorStop(1, "rgba(255,255,255,0)");
      ctx.fillStyle = grad;
      ctx.beginPath();
      ctx.arc(innerCorner.x, innerCorner.y, 16, 0, Math.PI * 2);
      ctx.fill();

      // Fracture crack glyph if SF < 1.0
      if (fractured) {
        ctx.beginPath();
        ctx.moveTo(innerCorner.x, innerCorner.y);
        ctx.lineTo(innerCorner.x - 4, innerCorner.y + 4);
        ctx.lineTo(innerCorner.x - 1, innerCorner.y + 8);
        ctx.lineTo(innerCorner.x - 6, innerCorner.y + 12);
        ctx.strokeStyle = PALETTE.red;
        ctx.lineWidth = 1.6;
        ctx.stroke();
      }

      // Metrics block below vector drawing
      const mY =
        cy +
        ch -
        (compactCard
          ? showPolicy
            ? 50
            : showGrpo
              ? 36
              : 22
          : showPolicy
            ? 76
            : showGrpo
              ? 58
              : 40);
      ctx.font = narrowCard
        ? '600 7.8px ui-monospace, SFMono-Regular, Menlo, monospace'
        : compactCard
        ? '600 8.5px ui-monospace, SFMono-Regular, Menlo, monospace'
        : '600 10px ui-monospace, SFMono-Regular, Menlo, monospace';
      ctx.textAlign = narrowCard ? "center" : "left";
      const metricX = narrowCard ? cx + cw * 0.5 : cx + 10;
      const metricMaxW = narrowCard ? cw - 12 : cw - 20;
      ctx.fillStyle = fractured || !ev.occtValid ? PALETTE.red : PALETTE.ink;
      const sfStr = !ev.occtValid
        ? "PIN CLASH!"
        : narrowCard
        ? `SF=${ev.safetyFactor.toFixed(2)}`
        : `SF=${ev.safetyFactor.toFixed(2)} (${Math.round(ev.sigmaVmMpa)}MPa)`;
      ctx.fillText(sfStr, metricX, mY, metricMaxW);

      ctx.fillStyle = PALETTE.sub;
      ctx.fillText(
        narrowCard
          ? `IoU ${ev.spec.iou.toFixed(2)}`
          : `IoU ${ev.spec.iou.toFixed(2)} · ${ev.spec.massKg.toFixed(2)}kg`,
        metricX,
        mY + (compactCard ? 12 : 15),
        metricMaxW
      );

      // Advantage Pill
      if (showGrpo) {
        const advSign = ev.advantage >= 0 ? "+" : "";
        drawPillLabel(
          ctx,
          `A=${advSign}${ev.advantage.toFixed(2)}`,
          cx + cw * 0.5,
          mY + (compactCard ? 26 : 34),
          {
            color: ev.advantage >= 0 ? PALETTE.green : PALETTE.red,
            bg: ev.advantage >= 0 ? "#f0fdf4" : "#fef2f2",
            border: ev.advantage >= 0 ? "#bbf7d0" : "#fecaca",
            font: compactCard ? '600 8.5px ui-monospace, SFMono-Regular, Menlo, monospace' : undefined,
            bounds: { x: cx + 4, w: Math.max(40, cw - 8) }
          }
        );
      }

      // Policy Probability Bar pi_theta(o_i)
      if (showPolicy) {
        const barY = cy + ch - (compactCard ? 11 : 20);
        const barW = cw - 20;
        const fillW = ev.policyProb <= 0 ? 0 : Math.max(4, barW * ev.policyProb);
        drawRoundedBox(ctx, cx + 10, barY, barW, 8, 4, { fill: "#f1f5f9" });
        if (fillW > 0) {
          drawRoundedBox(
            ctx,
            cx + 10,
            barY,
            fillW,
            8,
            4,
            { fill: CARD_COLORS[idx] }
          );
        }
        ctx.font = '600 9px ui-monospace, SFMono-Regular, Menlo, monospace';
        ctx.fillStyle = PALETTE.sub;
        ctx.textAlign = "right";
        ctx.fillText(`π=${(ev.policyProb * 100).toFixed(0)}%`, cx + cw - 10, barY - 6);
      }

      ctx.restore();
    });
  },
  getHandles(safe, state) {
    const showPin = hasLayer(state, "pin");
    const showGrpo = hasLayer(state, "grpo");
    const L = computeLayout(safe, showGrpo);
    const { sim, params } = state;
    const inp = getEffectiveInputs(sim, params);
    const handles: DragHandle[] = [];
    if (isHandleFocused(state, "loadTip")) {
      const loadHandleScr = {
        x: L.envBox.x + sim.loadTipNorm.x * L.envBox.w,
        y: L.envBox.y + sim.loadTipNorm.y * L.envBox.h
      };
      handles.push({ id: "loadTip", x: loadHandleScr.x, y: loadHandleScr.y, radius: 8.5 });
    }
    if (showPin && isHandleFocused(state, "pin")) {
      const pinScr = mmToEnv(inp.pinMm, L.envBox);
      handles.push({ id: "pin", x: pinScr.x, y: pinScr.y, radius: 8.5 });
    }
    return handles;
  },
  onDrag(handleId, ctx, sim) {
    const showGrpo = lastShowGrpoMap.get(sim) ?? true;
    const L = computeLayout(ctx.safe, showGrpo);
    if (handleId === "loadTip") {
      sim.loadTipNorm = {
        x: Math.max(0.55, Math.min(1.15, (ctx.x - L.envBox.x) / L.envBox.w)),
        y: Math.max(0.35, Math.min(1.05, (ctx.y - L.envBox.y) / L.envBox.h))
      };
      return;
    }
    if (handleId === "pin") {
      const mm = envToMm(ctx.x, ctx.y, L.envBox);
      sim.pinNorm = {
        x: mm.x / 100,
        y: mm.y / 70
      };
    }
  },
  Inspector: AgenticCadGrpoInspector
};
