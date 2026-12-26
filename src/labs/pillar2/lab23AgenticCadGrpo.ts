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
      body: "Hang a heavy backpack from a bolted metal shelf bracket and the arm behaves like a stiff diving board: downward pull at the tip bends the arm and concentrates internal pulling force right at the sharp inner L-corner. Look at the canvas right now. The top arena shows that wall-mounted L-bracket carrying an orange tip force vector $F$, and the five blueprint cards below ($o_1$ through $o_5$) show five competing bracket shapes proposed by an AI CAD agent.\n\nWhy is this problem subtle for AI? If we grade those five proposals purely by how closely their 3D silhouette overlaps a reference shape, the agent happily celebrates sleek bracket $o_1$ (Thin-Neck) because it looks right from the outside. Under real weight, however, that sharp inner corner quietly cracks and fails! Next, we look at how modern agents write editable CAD scripts rather than raw triangle clouds.",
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
      body: "Slide 1 introduced five candidate brackets competing to hold a wall load. Rather than predicting uneditable triangle soups or rigid fixed-block Boolean trees, modern agentic CAD systems generate **editable parametric CAD programs**, short Python scripts (in libraries like `CadQuery` or `build123d`) that sketch a 2D outline, extrude its thickness, round the inner corner with a **fillet**, add a triangular stiffening brace, and drill a mounting hole.\n\nWhy do engineers care so much about parametric scripts? Because changing one number in code cleanly updates the entire watertight OpenCASCADE B-Rep solid from Lab 2.1. Look across the five cards on screen: $o_1$ (Thin-Neck) has a narrow unrounded corner, $o_2$ (Min-Mass) cuts a weight-saving slot, $o_3$ (Chamfered-Rib) adds a green triangular gusset brace, $o_4$ (Heavy-Block) thickens the entire arm, and $o_5$ (Hole-Clash) places its mounting hole in the wrong spot. Next, we translate the bending force inside these parts into exact physical stress numbers.",
      callout: "Parametric CAD scripts let engineers edit ribs, holes, and fillets cleanly, yet a tiny edit can break strength or cause a clash.",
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
      body: "Slide 2 showed five distinct bracket geometries. How do structural engineers tell which ones survive a real load? Pulling down on the bracket tip creates a **bending moment** $M$ (leverage force times arm length) whose internal pulling and shearing stress peaks at the inner corner. Engineers combine those directional stresses into one scalar number called **von Mises stress** $\\sigma_{\\text{vm}}$, measured in **megapascals (MPa)**, where `250 MPa` equals roughly `2,500` times sea-level air pressure (like hanging `2.5` metric tonnes from a rod `1 cm` wide).\n\nEvery metal alloy has a **yield strength** $\\sigma_y$, the stress limit where it permanently bends or starts to crack. Dividing material limit by peak stress gives the **safety factor** $\\text{SF} = \\sigma_y / \\sigma_{\\text{vm}}$: below `1.0` the real metal yields and cracks (drawn as the glowing red corner and jagged fracture line on $o_1$), while `1.25` or higher provides a healthy structural margin. Adding a rounded **fillet**, an angled **chamfer**, or a green triangular **gusset rib** spreads force lines smoothly and raises $\\text{SF}$. Next, we see why standard geometric overlap scores completely miss this failure.",
      callout: "Red corner glows and jagged crack lines mark real structural yielding wherever von Mises stress exceeds alloy yield strength ($\\text{SF} < 1.0$).",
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
      body: "Slide 3 explained why sharp inner corners concentrate real bending stress. Yet many visual CAD benchmarks score generated parts using **Volumetric Intersection over Union (IoU)**, defined as the overlapping solid volume divided by the combined union volume (`1.0` means identical shapes). Why does that single number create a dangerous **reward-hacking artifact**?\n\nThink about the tiny sliver of metal needed to round a sharp right-angle corner into a smooth fillet: it changes the total bracket volume by less than `1%`, so a razor-sharp notch scores nearly the same IoU as a safe rounded corner. Physically, however, the **stress concentration factor** $K_t$ measures how tightly force lines crowd around that notch, and $K_t$ spikes steeply as fillet radius shrinks! Look at card $o_1$ (Thin-Neck) on screen: it carries the highest IoU score (`0.93`) even while cracking right through its glowing red corner. Next, we replace pure visual overlap with a two-tier physics verifier inside reinforcement learning.",
      callout: "A tiny corner notch barely shifts bulk volumetric IoU, yet it can triple local bending stress compared to a wide fillet.",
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
      body: "Slide 4 showed that visual IoU rewards fragile parts. To train a CAD agent that produces genuinely safe brackets, we wire a **two-tier physics verifier** into reinforcement learning. **Tier 1** runs fast OpenCASCADE (`OCCT`) geometry checks to throw out broken CAD scripts and any part colliding with the red **keep-out pin** (an adjacent bolt or housing in the arena, which immediately disqualifies $o_5$ Hole-Clash). **Tier 2** runs **Finite Element Analysis (FEA)** only on valid clash-free survivors to measure real von Mises stress and reward strong, lightweight safety factors.\n\nTo turn those scores into policy updates without spending extra GPU memory on a separate value network, **Group Relative Policy Optimization (GRPO)** samples all $G = 5$ brackets for the same prompt and compares each reward $R_i$ against the group average to form a **group advantage** $A_i$. On screen now, green $A > 0$ pills lift the colored probability bars $\\pi$ onto clash-free $o_3$ (Chamfered-Rib), while red $A < 0$ pills suppress fragile and colliding designs. Next, you will take the controls to test the visual trap, two-tier gating, KL stability, and material overload.",
      callout: "Green $A > 0$ pills lift a bracket's sampling probability $\\pi$ across epochs; red $A < 0$ pills suppress fragile or clashing designs.",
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
      body: "Let us test the visual-overlap trap from Slide 4 directly on the live load arena. Right now, the verifier is set to **Geometry IoU Only**, so it rewards whichever CAD script matches the reference silhouette most closely regardless of internal stress. At this mild starting load, every bracket still survives.\n\nNotice how the orange Load Tip handle on the top bracket tilts both the pull magnitude $F$ (in newtons) and the pull angle, while the slider scales the external load directly. Increase the applied load until real bending stress pushes sharp-cornered $o_1$ (Thin-Neck) past alloy yield strength and triggers a fracture crack while the geometry-only verifier still ranks it on top.",
      tryPrompt:
        "Increase the external tip load (via the slider or orange Load Tip handle) until Thin-Neck fractures under yield while still winning the visual IoU score.",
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
        prompt: "Push the bracket into the overload regime where Thin-Neck fractures despite keeping the highest visual IoU",
        hint: "Raise the External Load slider or pull the orange Load Tip handle downward until Thin-Neck's safety factor drops below 1.0 and a red crack appears at its inner corner.",
        check: (sim, params) => getEffectiveInputs(sim, params).loadMagN >= 1400,
        progressText: (sim, params) => {
          const inp = getEffectiveInputs(sim, params);
          const thin = evaluateBracketGroup({ ...inp, policyProbs: sim.policyProbs })[0];
          return `Load F = ${inp.loadMagN} N · Thin-Neck SF = ${thin.safetyFactor.toFixed(2)} (${thin.safetyFactor < 1.0 ? "fractured" : "still intact"})`;
        },
        insight:
          "Volumetric IoU ignores sharp fillet stress concentrations $K_t$, rewarding fragile thin-neck brackets that fracture under load."
      },
      whyExplanation:
        "You just demonstrated reward hacking under geometry-only supervision. Raising the tip load drives bending stress at Thin-Neck's sharp inner corner past the alloy's `250 MPa` yield limit (`SF < 1.0`), cracking the part in physical reality while its bulk volumetric IoU stays completely unchanged. Without a real stress evaluator in the reward loop, an AI CAD agent optimizes visual overlap right into structural failure.",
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
          body: "Step 1 proved that volumetric IoU fails to reject cracking parts. Yet running a full finite-element stress solve (`FEA`) on every raw script an agent writes would waste huge compute on broken CAD syntax or parts colliding with neighboring hardware.\n\nProduction physics-verified CAD pipelines solve this compute bottleneck by cascading two tiers. **Tier 1** runs fast OpenCASCADE (`OCCT`) kernel checks to reject invalid solids and collisions against the red **keep-out pin** now visible in the arena, instantly disqualifying $o_5$ (Hole-Clash). **Tier 2** then runs `FEA` only on surviving parts to score safety factor $\\text{SF} = \\sigma_y / \\sigma_{\\text{vm}}$ and mass, producing the green and red group advantage pills $A_i$ below. Next, watch this two-tier reward steer the GRPO policy onto a safe ribbed design.",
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
      body: "With the two-tier `OCCT + FEA` verifier now active, watch how the group advantage pills $A_i$ re-rank all five candidates in real time. Card $o_5$ (Hole-Clash) fails Tier 1 immediately because its geometry intersects the red keep-out pin, while fragile $o_1$ (Thin-Neck) gets penalized by Tier 2 for low structural margin. That leaves $o_3$ (Chamfered-Rib) with the strongest positive advantage because its green triangular gusset cuts corner stress without adding heavy excess mass.\n\nLet the policy iterate so probability concentrates onto the winning ribbed design, or drag the red **Keep-Out Pin** directly into the green dashed gusset triangle to watch Tier 1 collision gating disqualify $o_3$ on the spot.",
      tryPrompt:
        "Observe Physics-Verified GRPO concentrate policy probability onto Chamfered-Rib, or drag the red Keep-Out Pin into its gusset zone to trigger Tier 1 collision gating.",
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
        prompt: "Watch Physics-Verified GRPO converge strongly onto Chamfered-Rib, or trigger a live Tier 1 keep-out pin clash on it",
        hint: "Let the auto-playing GRPO epochs run until Chamfered-Rib dominates the policy probabilities, or drag the red Keep-Out Pin directly onto the dashed green gusset zone.",
        check: (sim, params) => {
          const evals = getEvals(sim, params);
          return (sim.policyProbs[2] ?? 0) >= 0.45 || evals.some((e) => e.spec.id === "o3" && e.pinCollision);
        },
        progressText: (sim) =>
          `Epoch ${sim.epoch} · Chamfered-Rib policy share π = ${((sim.policyProbs[2] ?? 0.2) * 100).toFixed(0)}%`,
        insight:
          "Tier 1 B-Rep collision checks plus Tier 2 FEA safety factors invert advantages away from fractured or clashing parts."
      },
      whyExplanation:
        "You just observed how two-tier physics verification reshapes group advantages. Tier 1 eliminates keep-out collisions before any FEA compute is wasted, and Tier 2 penalizes low safety factors while balancing mass, flipping fragile thin-neck designs negative ($A < 0$) and lifting sampling probability onto the stiffened Chamfered-Rib topology.",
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
          body: "Step 2 turned two-tier physics rewards into group advantages $A_i$. Why does GRPO use a group of $G = 5$ candidates instead of standard **Proximal Policy Optimization (PPO)**? Standard PPO trains a second giant neural network called a **critic** to predict average rewards, nearly doubling GPU memory during CAD code generation. GRPO deletes the critic completely: it standardizes each candidate's reward against its own siblings in the sampled group.\n\nWithout a critic, however, one lucky high-reward bracket could make the policy jump too aggressively and forget every other valid design. GRPO therefore keeps two essential stability guardrails: **ratio clipping** $\\varepsilon$ caps how far each probability ratio $r_i = \\pi_\\theta / \\pi_{\\text{old}}$ can move in one epoch, while the **KL divergence penalty** $\\beta \\cdot D_{\\text{KL}}(\\pi_\\theta \\parallel \\pi_{\\text{ref}})$ gently tethers the updated policy back toward the reference model $\\pi_{\\text{ref}}$. Next, test both stability knobs on the live probability bars.",
          callout: "Relative group normalization removes the critic; ratio clipping $\\varepsilon$ and KL tether $\\beta$ prevent premature collapse onto one template.",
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
      body: "Now examine the colored policy probability bars $\\pi$ across the bottom of the five cards, along with the policy evolution chart inside the Inspector. At every GRPO epoch, the policy computes each bracket's probability ratio $r_i = \\pi_\\theta(o_i) / \\pi_{\\text{old}}(o_i)$ and clips single-step jumps outside $[1 - \\varepsilon, 1 + \\varepsilon]$ so one update never overshoots.\n\nMeanwhile, the **KL penalty** $\\beta$ controls how tightly $\\pi_\\theta$ stays tethered to the diverse starting reference $\\pi_{\\text{ref}}$: a very small $\\beta$ lets the policy collapse sharply onto one winner, whereas a larger $\\beta$ preserves probability mass on alternative topologies in case operating specs shift. Experiment with the KL Penalty and PPO Clip sliders while stepping epochs forward, then answer the Concept Check.",
      tryPrompt:
        "Experiment with the KL Penalty and PPO Clip sliders while advancing GRPO epochs to see how they govern convergence speed and diversity, then answer the Concept Check.",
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
          "Why does GRPO pair PPO probability-ratio clipping $\\varepsilon$ with a reference KL penalty $\\beta \\cdot D_{\\text{KL}}(\\pi_\\theta \\parallel \\pi_{\\text{ref}})$ during agentic CAD training?",
        options: [
          "The KL penalty turns off Tier 1 OpenCASCADE collision checks once the first epoch finishes.",
          "Ratio clipping locks all five candidate brackets permanently at an equal 20% probability.",
          "Clipping bounds single-step probability jumps so updates stay stable, while the KL tether prevents premature collapse onto a single template when load cases may vary.",
          "Both terms replace Tier 2 finite-element stress evaluations with faster volumetric IoU scoring."
        ],
        correctIndex: 2,
        hint: "Separate single-step update safety (ratio $r_i$) from long-horizon diversity relative to the initial reference policy $\\pi_{\\text{ref}}$.",
        explanation:
          "Clipping $r_i = \\pi_\\theta / \\pi_{\\text{old}}$ inside $[1 - \\varepsilon, 1 + \\varepsilon]$ stops an individual update from over-reacting to one batch, while $\\beta \\cdot D_{\\text{KL}}(\\pi_\\theta \\parallel \\pi_{\\text{ref}})$ keeps the policy close enough to the pretrained reference to preserve syntactic validity and design diversity."
      },
      whyExplanation:
        "You just analyzed the twin trust-region guardrails behind critic-free GRPO. Ratio clipping prevents a single batch advantage from swinging probabilities wildly inside one gradient step, while the KL tether pulls gently back toward the reference model so the CAD generator retains valid syntax and explores alternative topologies instead of collapsing prematurely.",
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
          body: "Steps 2 and 3 saw the regularized GRPO policy converge cleanly onto lightweight $o_3$ (Chamfered-Rib) under standard load and alloy strength. In real mechanical engineering, however, requirements frequently shift mid-project: a heavier payload gets bolted on, or cost pressures force switching to a softer, cheaper aluminum alloy.\n\nA static supervised model trained on fixed labels would keep outputting yesterday's lightweight rib even after it snaps under the new spec. Because our two-tier GRPO loop queries live FEA stress on every candidate, raising load $F$ or lowering yield strength $\\sigma_y$ immediately turns $o_3$'s advantage negative and shifts policy probability onto stiffer $o_4$ (Heavy-Block). Next, you will adjust the operating envelope to rescue $o_3$ back into safe territory.",
          callout: "Live physics verifiers re-rank candidate topologies immediately whenever external load $F$ or alloy yield strength $\\sigma_y$ shifts.",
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
      body: "Look at the extreme operating envelope now loaded on screen: a heavy tip force paired with a softer alloy has pushed even $o_3$ (Chamfered-Rib) below yield (`SF < 1.0`), cracking its corner and forcing GRPO to pivot toward bulky $o_4$ (Heavy-Block). This demonstrates why live physics feedback beats memorized static datasets.\n\nNow explore the material-versus-load tradeoff yourself. Strengthen the alloy's yield strength $\\sigma_y$ or reduce the external load $F$ until $o_3$ (Chamfered-Rib) recovers a safe structural margin past yield (`SF` clearly above `1.15`) and wins back positive group advantage. In Lab 2.4 next, we step deeper into the underlying geometric fields and finite-element meshes that power these verifiers.",
      tryPrompt:
        "Adjust the alloy yield strength or external load until Chamfered-Rib recovers out of yield failure with a healthy safety margin and regains positive GRPO advantage.",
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
        prompt: "Modify the load or material spec so Chamfered-Rib exits yield failure and achieves a safe structural margin",
        hint: "Either upgrade to a stronger alloy with the Yield Strength slider or ease the External Load slider until Chamfered-Rib's red crack disappears and its safety factor exceeds 1.15.",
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
          return `Chamfered-Rib SF = ${o3.safetyFactor.toFixed(2)} (${o3.safetyFactor >= 1.15 ? "rescued" : "overloaded"}) · F = ${inp.loadMagN} N · σ_y = ${inp.yieldStrengthMpa} MPa`;
        },
        insight:
          "Because the FEA verifier evaluates physical stress live, changing load or material specs immediately re-ranks the policy toward safe geometries."
      },
      whyExplanation:
        "You just closed the adaptive physics-to-policy loop under changing engineering requirements. Raising alloy yield strength $\\sigma_y$ or easing the external load lifts Chamfered-Rib's safety factor $\\sigma_y / \\sigma_{\\text{vm}}$ back past yield, swinging its group advantage $A_i$ positive again so the policy recovers the lighter ribbed design instead of staying stuck on the heavy block.",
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
        "An AI CAD generator produces a thin-neck L-bracket that achieves a very high Volumetric IoU (`0.93`) against a reference shape, yet snaps immediately during physical load testing. Why did IoU miss this defect?",
      options: [
        "Volumetric IoU multiplies every candidate's score by the alloy yield strength $\\sigma_y$.",
        "Rounding a sharp inner corner barely alters bulk solid volume, so IoU stays blind to the sharp fillet stress concentration factor $K_t$.",
        "Volumetric IoU checks only OpenCASCADE keep-out pin clearances rather than 3D overlap.",
        "Sharp right-angle corners reduce peak bending stress compared to wide rounded fillets."
      ],
      correctIndex: 1,
      hint: "Compare the tiny volume of material inside a small corner fillet against its large impact on local force-line crowding $K_t$.",
      explanation:
        "Bulk overlap metrics like IoU weight every cubic millimeter equally, so removing a tiny inner corner fillet barely changes total volume. Mechanically, however, shrinking fillet radius $r_{\\text{fillet}}$ spikes the stress concentration factor $K_t = 1 + 1.35\\sqrt{t / r_{\\text{fillet}}}$, triggering fracture.",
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
        "A Finite Element Analysis check reports a peak inner-corner von Mises stress of $\\sigma_{\\text{vm}} = 275\\text{ MPa}$ on a bracket milled from an alloy with yield strength $\\sigma_y = 250\\text{ MPa}$. What is its safety factor $\\text{SF}$ and mechanical status?",
      options: [
        "$\\text{SF} = 1.10$, indicating a comfortable $10\\%$ margin above yield.",
        "$\\text{SF} = 2.00$, because bending tension and shear cancel inside an L-corner.",
        "$\\text{SF} = 0.91$, meaning peak local stress exceeds the alloy's yield strength and the bracket yields or cracks.",
        "$\\text{SF} = 0.00$, because von Mises stress only applies to cylindrical pins, not L-brackets."
      ],
      correctIndex: 2,
      hint: "Divide material yield strength $\\sigma_y$ by peak von Mises stress $\\sigma_{\\text{vm}}$ and check whether the ratio sits above or below $1.0$.",
      explanation:
        "Since $\\text{SF} = \\sigma_y / \\sigma_{\\text{vm}} = 250 / 275 \\approx 0.91 < 1.0$, local stress exceeds the alloy's elastic limit, causing permanent yielding or fracture at the corner.",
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
        "Why do production physics-verified CAD agents run Tier 1 OpenCASCADE (OCCT) checks before launching Tier 2 Finite Element Analysis (FEA) stress solves?",
      options: [
        "OCCT checks directly compute von Mises stress fields without needing any mesh or elasticity constants.",
        "Running FEA first would automatically shift the red keep-out pin out of the bracket's path.",
        "Tier 2 FEA can only score volumetric IoU and cannot evaluate bending safety factors.",
        "Fast Tier 1 OCCT checks cheaply reject broken CAD syntax and keep-out collisions before spending heavy compute meshing and solving Tier 2 FEA."
      ],
      correctIndex: 3,
      hint: "Compare the compute cost of checking solid validity and pin interference against solving a finite-element PDE mesh.",
      explanation:
        "Cascading cheap geometric validity and collision gating (Tier 1 OCCT) ahead of structural FEA (Tier 2) saves compute on unbuildable scripts and ensures colliding parts like $o_5$ (Hole-Clash) are disqualified immediately.",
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
        "How does Group Relative Policy Optimization (GRPO) eliminate the memory-heavy learned value critic required by standard PPO?",
      options: [
        "It samples a group of $G$ candidate programs for the same prompt and standardizes each reward against the group's own mean and standard deviation.",
        "It assigns every syntactically valid Python CAD script the exact same constant reward of $+1$.",
        "It freezes all policy weights after epoch 1 so probabilities never drift from $\\pi_{\\text{ref}}$.",
        "It trains a second neural network to predict volumetric IoU instead of running OCCT."
      ],
      correctIndex: 0,
      hint: "Look closely at the baseline subtracted in the numerator of $A_i = (R_i - \\operatorname{mean}(R)) / (\\operatorname{std}(R) + \\epsilon_0)$.",
      explanation:
        "By comparing all $G$ sibling completions generated for the same design prompt, GRPO constructs a low-variance relative advantage baseline directly from the group's rewards without storing or updating a separate critic network.",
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
        "When external load surges to $2200\\text{ N}$ and alloy yield strength drops to $180\\text{ MPa}$, why does the physics-verified GRPO loop pivot from $o_3$ (Chamfered-Rib) to $o_4$ (Heavy-Block)?",
      options: [
        "The KL penalty $\\beta$ hard-codes Heavy-Block as the default template whenever load exceeds $1500\\text{ N}$.",
        "Live Tier 2 FEA drops Chamfered-Rib's safety factor below yield, flipping its group advantage $A_i$ negative while stiffer Heavy-Block stays positive.",
        "Lowering yield strength automatically moves the keep-out pin into Chamfered-Rib's mounting hole.",
        "PPO clipping $\\varepsilon$ ignores rewards above $2000\\text{ N}$ and selects the heaviest bracket at random."
      ],
      correctIndex: 1,
      hint: "Trace how changing $F$ and $\\sigma_y$ alters $\\text{SF} = \\sigma_y / \\sigma_{\\text{vm}}$ and therefore each candidate's live group advantage $A_i$.",
      explanation:
        "Because Tier 2 FEA recomputes stress live from the current load and material properties, any spec shift that breaks a lighter rib immediately turns its advantage negative and redirects probability mass onto stiffer surviving topologies.",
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
      id: "dd-23-intro-1",
      slideId: "intro-1-hook",
      title: "Reward Hacking in Visual vs Physics-Verified CAD Agents",
      category: "systems",
      formula: "R_{\\text{geom}}(o) = \\operatorname{IoU}(o, o_{\\text{ref}}) \\not\\implies \\text{SF}(o) \\ge 1.25",
      markdown:
        "Vision-language CAD models trained purely on geometric reconstruction rewards [@cadrille2026] optimize bulk visual overlap without checking equilibrium, stress concentration, or assembly clearance. In structural engineering, this causes classic specification gaming: candidates score high geometric reward while harboring localized stress risers that fail immediately in physical load testing [@son2026cad].",
      citations: ["cadrille2026", "son2026cad"]
    },
    {
      id: "dd-23-intro-2",
      slideId: "intro-2-cad-programs",
      title: "Programmatic CAD Synthesis (CadQuery / build123d) & B-Rep Execution",
      category: "architecture",
      formula: "\\pi_\\theta(o \\mid x_{\\text{spec}}) \\xrightarrow{\\text{OCCT}} \\mathcal{B}(o) \\xrightarrow{\\text{FEA}} \\sigma_{\\text{vm}}(o)",
      markdown:
        "Generating Python CAD scripts (`CadQuery` or `build123d`) lets language models leverage strong code priors while delegating exact NURBS trimming and Boolean intersections to OpenCASCADE [@occt]. Unlike static meshes, programmatic CAD exposes human-readable parameters (rib width, fillet radius, hole offset) that engineers and downstream adjoint optimizers [@giles2000] can refine cleanly [@cadrille2026].",
      citations: ["occt", "cadrille2026", "giles2000"]
    },
    {
      id: "dd-23-intro-3",
      slideId: "intro-3-stress",
      title: "Von Mises Yield Criterion & Cantilever Bending Mechanics",
      category: "theory",
      formula: "\\sigma_{\\text{vm}} = \\sqrt{\\sigma_{xx}^2 - \\sigma_{xx}\\sigma_{yy} + \\sigma_{yy}^2 + 3\\tau_{xy}^2}, \\qquad \\text{SF} = \\frac{\\sigma_y}{\\sigma_{\\text{vm}}}",
      markdown:
        "For ductile metals under plane stress, yielding begins when distortion energy reaches the uniaxial yield limit, measured by the von Mises equivalent stress $\\sigma_{\\text{vm}}$. On a cantilevered L-bracket loaded at the arm tip, the bending moment $M = F L \\sin\\theta$ maximizes tensile fiber stress at the inner corner; adding a diagonal gusset rib increases the effective section modulus $S$ and transfers load into axial compression/tension [@son2026cad].",
      citations: ["son2026cad"]
    },
    {
      id: "dd-23-intro-4",
      slideId: "intro-4-visual-trap",
      title: "Why Volumetric IoU Is Insensitive to Notch Stress Concentration",
      category: "theory",
      formula: "\\operatorname{IoU}(A, B) = \\frac{|A \\cap B|}{|A \\cup B|}, \\qquad K_t \\approx 1 + 1.35\\sqrt{\\frac{t}{r_{\\text{fillet}}}}",
      markdown:
        "Rounding a sharp right-angle corner with radius $r_{\\text{fillet}}$ alters total solid volume by $O(r_{\\text{fillet}}^2)$, changing volumetric IoU by less than `1%` on typical brackets. Yet elasticity theory shows the stress concentration factor $K_t$ diverges as $r_{\\text{fillet}}^{-1/2}$ for sharp re-entrant notches. Purely geometric RL rewards [@cadrille2026] therefore cannot distinguish safe fillets from crack-initiating notches.",
      citations: ["cadrille2026"]
    },
    {
      id: "dd-23-intro-5",
      slideId: "intro-5-grpo-loop",
      title: "Cascaded OCCT + FEA Verifiers With Group-Relative RL",
      category: "systems",
      formula: "R(o_i) = \\mathbf{1}_{\\text{OCCT}(o_i)}\\Big(R_{\\text{SF}}(\\text{SF}_i) - \\alpha_m m_i\\Big) - P_{\\text{clash}}(1 - \\mathbf{1}_{\\text{OCCT}(o_i)})",
      markdown:
        "Coupling symbolic geometry kernels [@occt] with PDE stress solvers in an RL loop [@son2026cad] requires tiered gating so malformed or colliding scripts never enter expensive tetrahedral meshing. Group Relative Policy Optimization [@shao2024; @deepseekr1_2025] turns these heterogeneous pass/fail and continuous physical scores into scale-free standardized advantages across each sampled rollout group.",
      citations: ["occt", "son2026cad", "shao2024", "deepseekr1_2025"]
    },
    {
      id: "dd-23-step-1",
      slideId: "geom-fracture",
      title: "Load Angle Coupling & Bending Moment Amplification",
      category: "theory",
      formula: "M_{\\text{corner}} = F \\big(L_x \\sin\\theta_{\\text{load}} + L_y |\\cos\\theta_{\\text{load}}|\\big)",
      markdown:
        "Dragging the tip load handle alters both force magnitude $F$ and direction angle $\\theta_{\\text{load}}$, changing the lever arm about the inner L-corner. Even when bulk IoU remains fixed at `0.93` [@cadrille2026], tilting the load toward perpendicular cantilever bending maximizes $M_{\\text{corner}}$ and drives $K_t M / S$ rapidly past $\\sigma_y$, proving geometric similarity does not certify structural survival.",
      citations: ["cadrille2026"]
    },
    {
      id: "dd-23-bridge-2",
      slideId: "bridge-iou-to-twotier",
      title: "Compute-Optimal Tiered Verification & Collision Gating",
      category: "systems",
      formula: "C_{\\text{total}} = G\\,C_{\\text{OCCT}} + G_{\\text{valid}}\\,C_{\\text{FEA}}, \\qquad C_{\\text{OCCT}} \\ll C_{\\text{FEA}}",
      markdown:
        "Executing an OpenCASCADE B-Rep script and running a Boolean intersection test against keep-out volumes takes milliseconds [@occt], whereas adaptive meshing and finite-element assembly can take seconds to minutes. Running Tier 1 gating first cuts total rollout cost whenever early exploration produces invalid or colliding scripts, focusing FEA compute strictly on physically plausible candidates [@son2026cad].",
      citations: ["occt", "son2026cad"]
    },
    {
      id: "dd-23-step-2",
      slideId: "two-tier-physics",
      title: "Zero-Mean Unit-Variance Group Standardization in GRPO",
      category: "theory",
      formula: "A_i = \\frac{R_i - \\bar{R}_G}{\\sigma_G + \\epsilon_0}, \\qquad \\sum_{i=1}^G A_i = 0",
      markdown:
        "Standardizing rewards within each group of $G$ completions [@shao2024] ensures that positive advantages strictly reward above-average survivors while below-average or colliding brackets receive negative gradient weight. Because $\\sum_i A_i = 0$, the update automatically balances promotion and suppression without tuning an arbitrary reward offset, making mixed discrete-continuous engineering scores numerically stable [@son2026cad].",
      citations: ["shao2024", "son2026cad"]
    },
    {
      id: "dd-23-bridge-3",
      slideId: "bridge-reward-to-grpo",
      title: "Why GRPO Removes the PPO Critic for Code-Generating Policies",
      category: "architecture",
      formula: "\\mathcal{L}_{\\text{PPO}} = \\mathcal{L}_{\\text{policy}}(\\theta) + c_1 \\mathcal{L}_{\\text{critic}}(\\phi) \\quad \\longrightarrow \\quad \\text{GRPO drops } V_\\phi",
      markdown:
        "In standard PPO [@schulman2017ppo], estimating token-level advantages requires a separate value critic $V_\\phi$ of comparable size to the policy LLM, nearly doubling parameter and optimizer VRAM. Because programmatic CAD verification yields a clean outcome reward only after the entire script compiles and runs FEA, GRPO [@shao2024; @deepseekr1_2025] replaces $V_\\phi$ with empirical group baselines across $G$ parallel rollouts.",
      citations: ["schulman2017ppo", "shao2024", "deepseekr1_2025"]
    },
    {
      id: "dd-23-step-3",
      slideId: "kl-clip-evolution",
      title: "Exact DeepSeekMath Clipped Ratio & Unbiased KL Estimator",
      category: "theory",
      formula: "\\mathcal{J}_{\\text{GRPO}} = \\frac{1}{G}\\sum_{i=1}^G \\min\\!\\big(r_i A_i,\\; \\operatorname{clip}(r_i, 1\\pm\\varepsilon) A_i\\big) - \\beta\\,D_{\\text{KL}}(\\pi_\\theta \\| \\pi_{\\text{ref}})",
      markdown:
        "DeepSeekMath [@shao2024] combines PPO's pessimistic ratio clipping [@schulman2017ppo] with a direct non-negative KL penalty estimator $\\frac{\\pi_{\\text{ref}}}{\\pi_\\theta} - \\log\\frac{\\pi_{\\text{ref}}}{\\pi_\\theta} - 1$. Clipping caps single-step importance ratio swings when $A_i > 0$ or $A_i < 0$, while $\\beta$ anchors syntax fluency and prevents entropy collapse onto a single overfit bracket template.",
      citations: ["shao2024", "schulman2017ppo"]
    },
    {
      id: "dd-23-bridge-4",
      slideId: "bridge-kl-to-overload",
      title: "Online Test-Time Adaptation Under Shifting Engineering Specs",
      category: "systems",
      formula: "\\pi^*_{\\text{spec}}(o) \\propto \\pi_{\\text{ref}}(o)\\exp\\!\\left(\\frac{1}{\\beta} R_{\\text{FEA}}(o; F, \\sigma_y)\\right)",
      markdown:
        "With KL-regularized RL, the theoretical optimal policy tilts the pretrained reference $\\pi_{\\text{ref}}$ exponentially by the live verifier score $R_{\\text{FEA}}(o; F, \\sigma_y)$. When payload $F$ increases or alloy yield $\\sigma_y$ decreases, live FEA feedback immediately re-weights the Boltzmann tilt toward stiffer topologies rather than remaining frozen at offline training labels [@son2026cad; @deepseekr1_2025].",
      citations: ["son2026cad", "deepseekr1_2025"]
    },
    {
      id: "dd-23-step-4",
      slideId: "extreme-overload",
      title: "Hybrid Discrete GRPO + Continuous Adjoint B-Rep Refinement",
      category: "architecture",
      formula: "\\Delta p_{\\text{CAD}} = -\\eta\\left(\\frac{\\partial \\sigma_{\\text{vm}}}{\\partial p_{\\text{CAD}}}\\right)_{\\text{adjoint}}",
      markdown:
        "Discrete GRPO excels at switching topological features (adding a gusset rib, moving a bolt hole, or switching to a heavy block) where gradients do not exist [@son2026cad]. Once GRPO selects the right discrete topology for the active load envelope, continuous adjoint shape optimization [@giles2000] can fine-tune exact rib thickness and fillet radius smoothly to hit $\\text{SF} \\ge 1.25$ at minimal mass.",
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
