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
      id: "intro-0-overview",
      kicker: "Big Picture",
      title: "Overview: Agentic CAD GRPO",
      body: "Hang a heavy load from a bolted L-bracket, and the horizontal arm bends like a diving board, funneling pulling stress straight into its sharp inner corner. In this lab, you will explore how an AI coding agent designs load-bearing CAD parts, why grading designs by visual overlap alone lets fragile brackets snap, and how a two-tier physics verifier fixes the reward loop.",
      callout: "Group-relative reinforcement learning (G = 5) from visual-IoU traps to two-tier OCCT + FEA verified bracket design.",
      camera: { scale: 1.01 }
    },
    {
      id: "intro-1-hook",
      kicker: "Physical AI Context",
      title: "Why AI CAD Agents Need Real Stress Tests",
      body: "In **agentic CAD synthesis**, a code-generating policy $\\pi_\\theta(o \\mid x_{\\text{spec}})$ reads an engineering spec $x_{\\text{spec}}$ and proposes candidate CAD scripts $o_i$, then improves using external verifiers.\n\nLook at the canvas right now. The top arena shows a wall-mounted L-bracket carrying an orange tip force vector $F$ (in newtons). Below it, five blueprint cards ($o_1$ through $o_5$) display competing designs proposed by the agent. Grading them purely by 3D silhouette overlap creates a **reward-hacking artifact**: sleek $o_1$ (Thin-Neck) wins first place visually even while real bending stress snaps its razor-sharp corner. Next, we look at why modern agents write parametric CAD code instead of triangle meshes.",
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
      body: "Slide 1 introduced five competing bracket candidates holding a wall load. Why don't we ask the AI to output a raw cloud of triangles? A triangle soup cannot be cleanly edited: widening a rib or shifting a bolt hole means rebuilding the mesh from scratch.\n\nInstead, modern CAD agents write **editable parametric CAD programs**, short Python scripts (in libraries like `CadQuery` or `build123d`) that sketch a 2D outline, extrude its depth, round inner corners with a **fillet**, add a stiffening brace, and drill a mounting hole. Running each script compiles a watertight OpenCASCADE (`OCCT`) **B-Rep solid** (smooth NURBS faces glued by twin Coedges, as in Lab 2.1), so changing one number updates every seam cleanly.\n\nScan the five blueprint cards on screen: $o_1$ (Thin-Neck) leaves a narrow sharp corner, $o_2$ (Min-Mass) cuts a weight-saving slot, $o_3$ (Chamfered-Rib) adds a green triangular gusset brace, $o_4$ (Heavy-Block) thickens the whole arm, and $o_5$ (Hole-Clash) misplaces its mounting hole. Next, we turn tip load $F$ into exact stress and safety-factor numbers.",
      callout: "Parametric CAD scripts compile into watertight B-Rep solids where one number edits ribs, fillets, or holes cleanly.",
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
      body: "Slide 2 mapped out five distinct bracket shapes. Now trace the forces inside the metal. Pulling down on the arm tip with force $F$ at angle $\\theta_{\\text{load}}$ across lever arm $L$ creates a twisting **bending moment** $M = F L \\sin\\theta_{\\text{load}}$ right at the inner L-corner. Structural solvers combine stretching and shear stresses there into one scalar **von Mises stress** $\\sigma_{\\text{vm}} = \\sqrt{\\sigma_{xx}^2 - \\sigma_{xx}\\sigma_{yy} + \\sigma_{yy}^2 + 3\\tau_{xy}^2}$, measured in **megapascals (MPa)** (`250 MPa` equals `250` newtons per square millimeter).\n\nEvery alloy has a **yield strength** $\\sigma_y$ where real metal starts bending permanently or cracking. Dividing capacity by load gives the **safety factor**:\n\n$\\text{SF} = \\frac{\\sigma_y}{\\sigma_{\\text{vm}}}$\n\nGut-check the landmarks: when $\\text{SF} < 1.0$, stress beats strength and real metal fractures (the glowing red corner and jagged crack on $o_1$); $\\text{SF} \\ge 1.25$ gives a healthy design margin. Rounding the corner with a **fillet** or adding a green triangular **gusset rib** spreads the load path and lifts $\\text{SF}$. Next, we see why visual overlap scores completely miss corner fracture.",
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
      body: "Slide 3 measured real survival with $\\text{SF} = \\sigma_y / \\sigma_{\\text{vm}}$. Many visual CAD benchmarks instead grade generated solid $A$ against reference solid $B$ using **Volumetric Intersection over Union**: $\\operatorname{IoU}(A, B) = |A \\cap B| / |A \\cup B| \\in [0, 1]$. That shortcut creates a classic **specification-gaming artifact**.\n\nWhy does IoU stay blind to corner cracks? Rounding a sharp inner corner with fillet radius $r_{\\text{fillet}}$ changes the part's total volume by only $O(r_{\\text{fillet}}^2)$, nudging bulk IoU by less than `1%`. Mechanically, however, force lines crowd tightly around a sharp notch according to the **stress concentration factor** $K_t = 1 + 1.35\\sqrt{t / r_{\\text{fillet}}}$ (for arm thickness $t$).\n\nDo a quick gut check: shrink $r_{\\text{fillet}}$ by `4x`, and $\\sqrt{t / r_{\\text{fillet}}}$ doubles, driving peak stress $\\sigma_{\\text{vm}} \\propto K_t M / S$ straight through yield! Look at card $o_1$ (Thin-Neck) on screen: it wins top IoU (`0.93`) even while cracking through its red corner. Next, we replace visual overlap with a two-tier physics verifier inside RL.",
      callout: "Shrinking a tiny inner fillet barely changes bulk IoU ($O(r^2)$) yet spikes stress concentration $K_t \\propto r^{-1/2}$ into fracture.",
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
      body: "Slide 4 showed that visual IoU rewards fragile notches. To train a CAD agent for real survival, we wire a **two-tier physics verifier** into reinforcement learning. **Tier 1** runs millisecond OpenCASCADE (`OCCT`) checks to reject broken syntax and clashes against the red **keep-out pin** (an assembly obstacle disqualifying $o_5$ Hole-Clash). **Tier 2** runs **Finite Element Analysis (FEA)** only on clash-free survivors to score safety factor $\\text{SF}$ and mass.\n\nHow do we turn those scores into policy updates without training a huge second critic network? **Group Relative Policy Optimization (GRPO)** samples $G = 5$ sibling brackets for the same prompt and compares each reward $R_i$ against the group mean $\\bar{R}_G$ and spread $\\sigma_G$:\n\n$A_i = \\frac{R_i - \\bar{R}_G}{\\sigma_G + \\epsilon_0}$ (with small stabilizer $\\epsilon_0 > 0$).\n\nGut-check the sign: above-average brackets get green $A_i > 0$ pills that lift their sampling probability $\\pi$ (pushing mass onto clash-free $o_3$ Chamfered-Rib), while below-average brackets get red $A_i < 0$ pills that suppress them. Next, you will put the visual trap, two-tier gating, KL stability, and material overload to the test.",
      callout: "Green $A_i > 0$ pills lift a bracket's sampling probability $\\pi$ across epochs; red $A_i < 0$ pills suppress fragile or clashing designs.",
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
      body: "On screen right now, the verifier runs in **Geometry IoU Only** mode at a mild baseline load (`900 N`). All five candidate brackets stay intact, and sleek $o_1$ (Thin-Neck) leads the rankings with volumetric `IoU = 0.93`.\n\nA vision engineer inspects this baseline and argues that matching the reference solid within `7%` volume guarantees $o_1$ will stay structurally safe as operating loads climb.\n\nTest that claim on the live load arena by finding a loading regime where $o_1$ fractures past yield in physical reality even while remaining the top-ranked candidate under geometry-only IoU.",
      tryPrompt:
        "Falsify the visual-IoU safety claim by reaching an operating load regime where Thin-Neck fractures under yield while still holding top volumetric IoU.",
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
        prompt: "Falsify the visual-overlap safety claim by driving Thin-Neck into structural yield failure while it retains top IoU rank",
        hint: "In $\\sigma_{\\text{vm}} \\propto K_t\\,M/S$ and $\\text{SF} = \\sigma_y / \\sigma_{\\text{vm}}$, how does scaling the external tip pull $F$ affect Thin-Neck's safety margin compared to its unchanging volumetric IoU?",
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
        "You just refuted the claim that high bulk IoU implies structural safety. Raising tip load $F$ scales bending moment $M$ linearly, driving peak corner stress $K_t M / S$ at Thin-Neck's sharp inner fillet past the alloy's `250 MPa` yield limit (`SF < 1.0`).\n\nMeanwhile, volumetric IoU stays completely frozen at `0.93` because bulk volume ignores sharp local notches. Volumetric overlap is cheap for coarse shape initialization, yet deploying it alone invites catastrophic reward hacking on stress risers.",
      takeaway:
        "Geometry-only IoU is cheap for coarse shape matching but stays blind to fillet stress concentration $K_t$ and structural yield.",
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
          body: "Step 1 proved that volumetric IoU fails to catch corner fracture. Running full finite-element meshing and stress solves (`FEA`) on every raw script an agent emits, however, wastes huge compute on broken CAD syntax or parts colliding with adjacent hardware.\n\nProduction pipelines cascade two tiers instead. **Tier 1** runs millisecond OpenCASCADE (`OCCT`) checks to reject uncompilable solids and clashes against the red **keep-out pin** now visible in the arena. **Tier 2** then runs `FEA` strictly on valid survivors, turning safety factor $\\text{SF} = \\sigma_y / \\sigma_{\\text{vm}}$ and mass into group advantages $A_i$. Next, test how both verification tiers govern policy convergence.",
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
      body: "Right now, **Two-Tier OCCT + FEA** verification is live across all five candidates starting from uniform `20%` policy share. The red **Keep-Out Pin** marks a forbidden hardware volume in the arena.\n\nA teammate wonders how strictly Tier 1 geometric gating overrides Tier 2 structural efficiency: does a strong, lightweight ribbed design like $o_3$ (Chamfered-Rib) still keep positive reward if neighboring hardware intrudes into its brace zone, or does Tier 1 disqualify it immediately?\n\nTest the live two-tier loop by letting policy share concentrate on the winning clash-free design or by probing $o_3$'s dashed gusset zone with the red keep-out pin.",
      tryPrompt:
        "Test two-tier OCCT + FEA gating by verifying which clash-free topology captures policy share, or by probing Chamfered-Rib's gusset zone with the red keep-out pin.",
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
        prompt: "Confirm two-tier verifier dominance on Chamfered-Rib when clash-free, or trigger a live Tier 1 keep-out collision on it",
        hint: "Which verification tier acts first when the red Keep-Out Pin enters the dashed green gusset triangle, and which candidate holds the highest positive group advantage $A_i$ when the gusset stays clear?",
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
        "You just observed strict hierarchical gating in action. Tier 1 `OCCT` checks run first and assign a hard collision penalty to any candidate hitting the keep-out pin (both $o_5$ and $o_3$ if the pin enters its gusset), skipping wasted `FEA` meshing completely.\n\nAmong clash-free survivors, Tier 2 `FEA` penalizes $o_1$'s low safety margin and rewards $o_3$'s stiffened rib per unit mass, lifting its group advantage $A_i > 0$ so policy share concentrates onto viable brackets. The tradeoff is verifier latency: even after Tier 1 filtering, Tier 2 `FEA` remains the rollout throughput bottleneck.",
      takeaway:
        "Cascading fast OCCT collision gating ahead of FEA stress scoring directs GRPO onto viable ribbed brackets while avoiding wasted solves on clashing CAD.",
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
          body: "Step 2 turned two-tier physics rewards into group advantages $A_i$. Standard **Proximal Policy Optimization (PPO)** trains a second giant neural network (a **critic**) to predict baseline rewards, nearly doubling GPU memory during CAD code generation. GRPO deletes the critic entirely by standardizing each candidate against its own $G = 5$ siblings.\n\nTo keep critic-free updates stable, GRPO uses two guardrails. **Ratio clipping** $\\varepsilon$ caps the single-step probability ratio $r_i = \\pi_\\theta(o_i) / \\pi_{\\text{old}}(o_i)$ inside $[1 - \\varepsilon, 1 + \\varepsilon]$. Meanwhile, a **KL divergence penalty** $\\beta \\cdot D_{\\text{KL}}(\\pi_\\theta \\parallel \\pi_{\\text{ref}})$ tethers the policy to reference model $\\pi_{\\text{ref}}$. Next, test whether those two guardrails are redundant or play different roles.",
          callout: "Relative group normalization removes the critic; ratio clipping $\\varepsilon$ and KL tether $\\beta$ govern update stability.",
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
      body: "On screen right now, colored probability bars $\\pi_\\theta(o_i)$ appear along the bottom of all five cards alongside multi-epoch policy curves, starting with low KL weight ($\\beta = 0.04$) and moderate clipping ($\\varepsilon = 0.25$).\n\nAn RL engineer notes that PPO ratio clipping $\\varepsilon$ already caps single-step probability moves and argues that the reference KL penalty $\\beta \\cdot D_{\\text{KL}}(\\pi_\\theta \\parallel \\pi_{\\text{ref}})$ is redundant overhead that can safely be turned down near zero.\n\nStep GRPO epochs under contrasting $\\beta$ and $\\varepsilon$ settings to test how single-step speed differs from long-horizon template diversity, then answer the Concept Check.",
      tryPrompt:
        "Contrast small versus large KL weight β and clip ε across GRPO epochs to test whether ratio clipping alone prevents long-horizon policy collapse, then answer the Concept Check.",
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
          "An engineer sets the GRPO reference KL penalty $\\beta = 0$, arguing that keeping PPO ratio clipping $\\varepsilon = 0.20$ already guarantees the CAD policy will never collapse onto a single overfit bracket template. What is the flaw in their argument?",
        options: [
          "Ratio clipping caps single-epoch probability jumps relative to $\\pi_{\\text{old}}$, yet chaining many small clipped steps still drifts arbitrarily far from $\\pi_{\\text{ref}}$ and collapses entropy unless $\\beta\\,D_{\\text{KL}}(\\pi_\\theta \\parallel \\pi_{\\text{ref}})$ anchors long-horizon diversity.",
          "Setting $\\beta = 0$ disables Tier 1 OpenCASCADE collision gating after the first epoch.",
          "PPO ratio clipping applies only when $\\beta > 0.1$, so $\\beta = 0$ turns off clipping as well.",
          "With $\\beta = 0$, group advantages $A_i$ no longer sum to zero across the $G = 5$ candidates."
        ],
        correctIndex: 0,
        hint: "Does clipping $r_i = \\pi_\\theta / \\pi_{\\text{old}}$ constrain total drift from the initial reference $\\pi_{\\text{ref}}$ across 50 consecutive epochs, or only one epoch at a time?",
        explanation:
          "Ratio clipping bounds only the per-update jump from $\\pi_{\\text{old}}$ to $\\pi_\\theta$; compounding `20%` steps over many epochs still collapses `~100%` probability onto one narrow script template and degrades syntax fluency. The reference KL penalty anchors $\\pi_\\theta$ globally to $\\pi_{\\text{ref}}$, preserving valid CAD code priors and alternative topologies."
      },
      whyExplanation:
        "You just separated local step-size control from global policy anchoring in critic-free GRPO. Clipping $r_i = \\pi_\\theta / \\pi_{\\text{old}}$ inside $[1 - \\varepsilon, 1 + \\varepsilon]$ stops a single noisy batch from overshooting in one update, yet compounding many small steps still drifts away from $\\pi_{\\text{ref}}$.\n\nAdding $\\beta\\,D_{\\text{KL}}(\\pi_\\theta \\parallel \\pi_{\\text{ref}})$ bounds cumulative drift across epochs so the agent retains valid CAD syntax and alternative topologies. The tradeoff is exploration versus peak reward: too large a $\\beta$ under-optimizes strong ribs, while too small a $\\beta$ collapses diversity.",
      takeaway:
        "PPO ratio clipping bounds single-epoch jumps relative to $\\pi_{\\text{old}}$, while KL regularization anchors long-horizon diversity and CAD syntax against $\\pi_{\\text{ref}}$.",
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
          body: "Steps 2 and 3 saw physics-verified GRPO favor lightweight $o_3$ (Chamfered-Rib) under standard load and alloy strength. In real aerospace and automotive programs, however, payloads grow mid-project or cost cuts force switching to softer aluminum alloys.\n\nA static supervised model trained on fixed labels keeps emitting yesterday's lightweight rib even after it cracks under the new envelope. Because our two-tier verifier queries live `FEA` stress on every candidate, changing external load $F$ or alloy yield strength $\\sigma_y$ updates $\\text{SF} = \\sigma_y / \\sigma_{\\text{vm}}(F)$ and flips group advantages $A_i$ immediately. Next, test that live envelope tradeoff on an overloaded bracket.",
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
      body: "On screen right now, a severe tip load (`2200 N`) paired with a soft alloy (`180 MPa` yield) pushes even $o_3$ (Chamfered-Rib) past yield (`SF < 1.0`). Its corner cracks, forcing GRPO toward bulky $o_4$ (Heavy-Block).\n\nA structural lead reviews this overloaded baseline and claims that $o_3$'s ribbed geometry is inherently too weak to recover a safe structural margin (`SF >= 1.15`) unless the team abandons it for Heavy-Block.\n\nTest the two physical levers inside $\\text{SF} = \\sigma_y / \\sigma_{\\text{vm}}(F)$ to falsify that claim and restore Chamfered-Rib cleanly past yield (`SF >= 1.15`) so its group advantage turns positive again.",
      tryPrompt:
        "Falsify the claim that Chamfered-Rib cannot recover a safe margin by finding an operating load or alloy-strength envelope where it clears yield cleanly (SF >= 1.15).",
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
        prompt: "Find a load or material operating envelope that rescues Chamfered-Rib out of yield failure into a safe structural margin",
        hint: "In $\\text{SF} = \\sigma_y / \\sigma_{\\text{vm}}(F)$, which numerator material property and denominator load quantity can bring Chamfered-Rib's safety factor back past `1.15` without changing its shape?",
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
        "You just demonstrated closed-loop physics adaptation under shifting engineering specs. Because linear-elastic bending stress scales directly with applied load $F$ while safety factor scales linearly with material yield $\\sigma_y$, either upgrading the alloy or reducing tip load lifts $o_3$'s safety factor back past `1.15` and swings its GRPO advantage $A_i$ positive again.\n\nThe real engineering tradeoff spans cost, weight, and strength: higher-yield aerospace alloys keep lightweight ribs viable at higher material cost, whereas softer alloys force heavier topologies like $o_4$.",
      takeaway:
        "Live FEA rewards re-rank discrete CAD topologies immediately as load $F$ or yield strength $\\sigma_y$ shifts, exposing the true mass-cost-strength tradeoff.",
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
      title: "Scaling of Fillet Stress Concentration vs IoU",
      question:
        "An AI CAD agent shrinks an L-bracket's inner corner fillet radius $r_{\\text{fillet}}$ by a factor of `4x` while keeping arm thickness $t$ fixed. Using $K_t = 1 + 1.35\\sqrt{t / r_{\\text{fillet}}}$, how do the notch stress excess $(K_t - 1)$ and bulk volumetric IoU each respond?",
      options: [
        "Both stress excess $(K_t - 1)$ and bulk volumetric IoU drop by a factor of `4x`.",
        "Stress excess $(K_t - 1)$ doubles (`2x`) because it scales as $r_{\\text{fillet}}^{-1/2}$, whereas bulk volumetric IoU barely shifts because fillet volume scales as $O(r_{\\text{fillet}}^2)$.",
        "Stress excess $(K_t - 1)$ stays constant while bulk IoU falls below `0.50`.",
        "Stress excess $(K_t - 1)$ decreases by `2x` because a tighter corner shortens the bending lever arm."
      ],
      correctIndex: 1,
      hint: "What happens to $\\sqrt{t / r_{\\text{fillet}}}$ when $r_{\\text{fillet}}$ is replaced by $r_{\\text{fillet}} / 4$, compared to the tiny corner area proportional to $r_{\\text{fillet}}^2$?",
      explanation:
        "Replacing $r_{\\text{fillet}}$ with $r_{\\text{fillet}} / 4$ multiplies $\\sqrt{t / r_{\\text{fillet}}}$ by $\\sqrt{4} = 2$, doubling the stress concentration excess $(K_t - 1)$ while changing total bracket volume by less than `1%`. That $r^{-1/2}$ vs $O(r^2)$ mismatch explains why volumetric IoU hides fatal notch fractures.",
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
      title: "Quantitative Safety Factor Under Load Scaling",
      question:
        "At load $F = 1000\\text{ N}$, linear-elastic FEA reports peak von Mises stress $\\sigma_{\\text{vm}} = 200\\text{ MPa}$ on an alloy with yield strength $\\sigma_y = 250\\text{ MPa}$ ($\\text{SF} = 1.25$). If the payload increases `40%` to $1400\\text{ N}$ on the same bracket, what are the new $\\sigma_{\\text{vm}}$ and $\\text{SF}$?",
      options: [
        "$\\sigma_{\\text{vm}} = 240\\text{ MPa}$ and $\\text{SF} = 1.04$, staying just above yield.",
        "$\\sigma_{\\text{vm}} = 200\\text{ MPa}$ and $\\text{SF} = 1.25$, because safety factor depends only on alloy choice.",
        "$\\sigma_{\\text{vm}} = 280\\text{ MPa}$ and $\\text{SF} = 250 / 280 \\approx 0.89 < 1.0$, meaning the bracket exceeds yield and fractures.",
        "$\\sigma_{\\text{vm}} = 350\\text{ MPa}$ and $\\text{SF} = 1.40$, because higher load stiffens the gusset rib."
      ],
      correctIndex: 2,
      hint: "In linear elasticity, how does $\\sigma_{\\text{vm}}$ scale when load $F$ increases by a factor of $1.4$, and what is $\\sigma_y / \\sigma_{\\text{vm}}$?",
      explanation:
        "Under linear elasticity, peak stress scales proportionally with tip force: $\\sigma_{\\text{vm}} = 1.4 \\times 200 = 280\\text{ MPa}$. Dividing $\\sigma_y = 250\\text{ MPa}$ by $280\\text{ MPa}$ gives $\\text{SF} \\approx 0.89 < 1.0$, pushing the inner corner past elastic yield into permanent deformation or fracture.",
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
      title: "Compute-Optimal Two-Tier Verifier Gating",
      question:
        "During early RL exploration, `70%` of generated CAD scripts either fail OpenCASCADE compilation or clash with a keep-out pin. If an `OCCT` check costs `5 ms` and an `FEA` solve costs `1000 ms`, why does cascading Tier 1 ahead of Tier 2 dramatically cut rollout wall-clock time?",
      options: [
        "Because `OCCT` automatically solves the elasticity PDE in `5 ms` without building a mesh.",
        "Because Tier 1 shifts colliding keep-out pins out of the bracket's workspace before Tier 2 runs.",
        "Because Tier 2 `FEA` runs `10x` faster once `70%` of candidates are sent in the same batch.",
        "Because Tier 1 filters out the `70%` invalid or clashing scripts at `5 ms` each, slashing average per-candidate verification time from `1005 ms` down to `305 ms`."
      ],
      correctIndex: 3,
      hint: "Compute the expected cost per candidate $C_{\\text{OCCT}} + p_{\\text{valid}} C_{\\text{FEA}}$ with $p_{\\text{valid}} = 0.30$ versus running both checks on all candidates?",
      explanation:
        "Running `OCCT` first costs `5 ms` for all candidates and triggers `1000 ms` `FEA` on only the `30%` valid clash-free survivors, yielding `5 + 0.30 * 1000 = 305 ms` per candidate (more than a `3.3x` speedup) while guaranteeing colliding scripts receive immediate hard disqualification.",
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
      title: "Edge Case: Zero-Variance Collapse in GRPO Groups",
      question:
        "Suppose all $G = 5$ CAD scripts sampled by GRPO for an extremely hard prompt fail Tier 1 compilation and receive identical penalty reward $R_1 = \\dots = R_5 = -1.0$. What happens to their group-relative advantages $A_i = (R_i - \\bar{R}_G) / (\\sigma_G + \\epsilon_0)$?",
      options: [
        "Every numerator $R_i - \\bar{R}_G$ equals `0`, giving $A_i = 0$ for all five rollouts and zero policy-gradient signal until at least one candidate separates from the group.",
        "Every candidate receives $A_i = -1.0$, pushing the policy smoothly toward compilable syntax.",
        "Dividing by $\\sigma_G = 0$ produces infinite advantages that immediately crash training even with $\\epsilon_0 > 0$.",
        "GRPO falls back to its learned value critic $V_\\phi$ to supply non-zero token advantages."
      ],
      correctIndex: 0,
      hint: "When all five rewards equal $-1.0$, what is the group mean $\\bar{R}_G$, and what is $R_i - \\bar{R}_G$?",
      explanation:
        "When every rollout ties at $-1.0$, $\\bar{R}_G = -1.0$ and $\\sigma_G = 0$; stabilizer $\\epsilon_0 > 0$ prevents division by zero, yet $R_i - \\bar{R}_G = 0$ yields zero policy-gradient signal. Practical GRPO systems counter this **zero-variance group collapse** with larger $G$, shaped partial-credit syntax rewards, or curriculum prompts.",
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
      title: "Boltzmann Policy Tilt Under Shifting Specs",
      question:
        "Under KL-regularized GRPO, the optimal policy satisfies $\\pi^*(o) \\propto \\pi_{\\text{ref}}(o)\\exp(R_{\\text{FEA}}(o; F, \\sigma_y) / \\beta)$. When load surges to $2200\\text{ N}$ and yield drops to $180\\text{ MPa}$, why does policy share shift from $o_3$ (Chamfered-Rib) to $o_4$ (Heavy-Block), and how does a larger $\\beta$ change that shift?",
      options: [
        "Increasing $\\beta$ forces an instant `100%` jump onto Heavy-Block regardless of $\\pi_{\\text{ref}}$.",
        "Live Tier 2 FEA drops $o_3$'s safety factor below yield, making $R_{\\text{FEA}}(o_4) > R_{\\text{FEA}}(o_3)$ and tilting probability onto $o_4$; a larger $\\beta$ damps the exponential tilt, keeping more share near $\\pi_{\\text{ref}}$.",
        "Lowering $\\sigma_y$ changes only Tier 1 keep-out pin collision geometry, leaving $R_{\\text{FEA}}$ unchanged.",
        "A larger $\\beta$ reverses the sign of $R_{\\text{FEA}}$, making fractured brackets strictly preferred."
      ],
      correctIndex: 1,
      hint: "Look at how $R_{\\text{FEA}} / \\beta$ enters $\\exp(R_{\\text{FEA}} / \\beta)$ when $o_3$ falls below yield and when denominator $\\beta$ increases?",
      explanation:
        "Under extreme overload, live FEA drops $o_3$ below yield while stiffer $o_4$ survives, reversing their reward ordering and shifting the Boltzmann tilt onto $o_4$. Because $\\beta$ sits in the denominator of $R_{\\text{FEA}} / \\beta$, a larger KL penalty softens that tilt and holds $\\pi^*$ closer to $\\pi_{\\text{ref}}$.",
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
      slideIds: ["intro-0-overview", "intro-1-hook"],
      title: "Goodhart's Law & Specification Gaming in Visual vs Physics CAD RL",
      category: "systems",
      formula: "R_{\\text{geom}}(o) = \\operatorname{IoU}(o, o_{\\text{ref}}) \\not\\implies \\text{SF}(o) = \\frac{\\sigma_y}{\\sigma_{\\text{vm}}(o)} \\ge 1.25",
      markdown:
        "Vision-language CAD models fine-tuned purely on volumetric IoU or Chamfer distance [@cadrille2026] exhibit classic Goodhart's Law specification gaming: because integral volume metrics belong to $L^1$/$L^2$ while structural failure is governed by the $L^\\infty$ peak stress $\\max_{x \\in \\Omega} \\sigma_{\\text{vm}}(x)$, policies maximize bulk overlap while introducing razor-sharp corners or hair-thin necks. Coupling RL directly to verifiable structural solvers [@son2026cad] aligns the reward functional with the actual $L^\\infty$ yield constraint.",
      citations: ["cadrille2026", "son2026cad"]
    },
    {
      id: "dd-23-intro-2",
      slideId: "intro-2-cad-programs",
      title: "Programmatic CAD Synthesis (CadQuery / build123d) & Topological Naming",
      category: "architecture",
      formula: "\\pi_\\theta(o \\mid x_{\\text{spec}}) \\xrightarrow{\\text{OCCT}} \\mathcal{B}(o) \\xrightarrow{\\text{FEA}} \\sigma_{\\text{vm}}(o)",
      markdown:
        "Generating Python CAD scripts (`CadQuery` or `build123d`) lets autoregressive policies exploit strong code priors while delegating exact NURBS trimming and Boolean intersection tolerances to OpenCASCADE [@occt]. A subtle systems failure mode is the **topological naming problem**: editing an upstream sketch can reorder face IDs so a downstream `.fillet()` call selects the wrong edge or throws a kernel exception. Robust CAD agents [@cadrille2026; @son2026cad] therefore use geometric selectors (e.g., filtering edges by spatial normal/position) and feed OCCT compiler tracebacks back into iterative refinement, followed by adjoint continuous tuning [@giles2000].",
      citations: ["occt", "cadrille2026", "son2026cad", "giles2000"]
    },
    {
      id: "dd-23-intro-3",
      slideId: "intro-3-stress",
      title: "Derivation of the von Mises Distortion-Energy Yield Criterion",
      category: "theory",
      formula: "\\sigma_{\\text{vm}} = \\sqrt{\\frac{3}{2}\\,\\mathbf{s}:\\mathbf{s}} = \\sqrt{\\sigma_{xx}^2 - \\sigma_{xx}\\sigma_{yy} + \\sigma_{yy}^2 + 3\\tau_{xy}^2}, \\qquad \\text{SF} = \\frac{\\sigma_y}{\\sigma_{\\text{vm}}}",
      markdown:
        "Decomposing the Cauchy stress tensor $\\boldsymbol{\\sigma} = p\\mathbf{I} + \\mathbf{s}$ into hydrostatic pressure $p = \\tfrac{1}{3}\\operatorname{tr}(\\boldsymbol{\\sigma})$ and deviatoric stress $\\mathbf{s}$ isolates shape-changing shear energy $J_2 = \\tfrac{1}{2}\\mathbf{s}:\\mathbf{s}$, because ductile metals do not yield under pure hydrostatic compression. Equating distortion energy to a uniaxial tensile test ($\\sigma_{11} = \\sigma_y$) gives $\\sigma_{\\text{vm}} = \\sqrt{3 J_2}$, reducing under 2D plane stress to the formula above. Adding a diagonal gusset rib transforms cantilever bending into a triangulated axial truss, lowering deviatoric corner stress sharply [@son2026cad].",
      citations: ["son2026cad"]
    },
    {
      id: "dd-23-intro-4",
      slideId: "intro-4-visual-trap",
      title: "Asymptotic Singularity at Re-Entrant Corners vs Volumetric IoU",
      category: "theory",
      formula: "\\operatorname{IoU}(A, B) = \\frac{|A \\cap B|}{|A \\cup B|}, \\qquad \\sigma(r) \\sim r^{\\lambda - 1} \\; (\\lambda \\approx 0.544 \\text{ at } 90^\\circ)",
      markdown:
        "In 2D linear elasticity, the Williams eigenfunction expansion around an unfilleted $90^\\circ$ re-entrant corner gives a singular stress field $\\sigma(r) \\sim r^{\\lambda - 1}$ with $\\lambda \\approx 0.544$, so peak stress diverges mathematically as $r_{\\text{fillet}} \\to 0$ (approximated in engineering handbooks by $K_t \\approx 1 + 1.35\\sqrt{t / r_{\\text{fillet}}}$). Meanwhile, removing a fillet of radius $r_{\\text{fillet}}$ removes area $(1 - \\pi/4) r_{\\text{fillet}}^2 = O(r_{\\text{fillet}}^2)$, which changes volumetric IoU by under `1%`. Thus purely geometric RL rewards [@cadrille2026] are structurally blind to crack-initiating notches.",
      citations: ["cadrille2026"]
    },
    {
      id: "dd-23-intro-5",
      slideId: "intro-5-grpo-loop",
      title: "Cascaded OCCT + FEA Verifiers With Group-Relative Policy Optimization",
      category: "systems",
      formula: "R(o_i) = \\mathbf{1}_{\\text{OCCT}(o_i)}\\Big(R_{\\text{SF}}(\\text{SF}_i) - \\alpha_m m_i\\Big) - P_{\\text{clash}}(1 - \\mathbf{1}_{\\text{OCCT}(o_i)})",
      markdown:
        "Coupling symbolic B-Rep kernels [@occt] with PDE stress solvers in an RL loop [@son2026cad] combines discrete hard constraints (syntax validity, watertightness, keep-out clearance) with continuous multi-objective scores (safety factor minus mass penalty $\\alpha_m m_i$). Standardizing these heterogeneous rewards within each prompt group in GRPO [@shao2024; @deepseekr1_2025] makes updates invariant to affine reward rescaling, though tuning the clash penalty $P_{\\text{clash}}$ still governs how aggressively colliding designs push surviving candidates upward.",
      citations: ["occt", "son2026cad", "shao2024", "deepseekr1_2025"]
    },
    {
      id: "dd-23-step-1",
      slideId: "geom-fracture",
      title: "Combined Axial-Bending Moment Coupling Under Tilted Tip Loads",
      category: "theory",
      formula: "M_{\\text{corner}} = F \\big(L_x \\sin\\theta_{\\text{load}} + L_y |\\cos\\theta_{\\text{load}}|\\big), \\qquad \\sigma_{\\max} = K_t\\frac{M_{\\text{corner}}}{S} + \\frac{F|\\cos\\theta_{\\text{load}}|}{A}",
      markdown:
        "Changing load angle $\\theta_{\\text{load}}$ rotates force $F$ between vertical bending ($L_x \\sin\\theta_{\\text{load}}$) and horizontal axial-plus-offset leverage ($L_y |\\cos\\theta_{\\text{load}}|$), shifting both the bending moment $M_{\\text{corner}}$ and direct axial stress $F|\\cos\\theta_{\\text{load}}| / A$. Because volumetric IoU [@cadrille2026] is completely invariant to load vector $(F, \\theta_{\\text{load}})$, a thin-neck design can appear optimal at `IoU = 0.93` across every operating angle even as perpendicular bending drives $K_t M_{\\text{corner}}/S$ far past yield.",
      citations: ["cadrille2026"]
    },
    {
      id: "dd-23-bridge-2",
      slideId: "bridge-iou-to-twotier",
      title: "Expected Rollout Latency & Async Verification Queues in Agentic CAD",
      category: "systems",
      formula: "\\mathbb{E}[C_{\\text{group}}] = G\\,C_{\\text{OCCT}} + G\\,p_{\\text{valid}}\\,C_{\\text{FEA}}, \\qquad C_{\\text{OCCT}} \\ll C_{\\text{FEA}}",
      markdown:
        "Compiling a Python `CadQuery` script and executing an OpenCASCADE Boolean clash check takes milliseconds [@occt], whereas adaptive tetrahedral meshing and linear-elastic FEA assembly take seconds to minutes. Running Tier 1 gating first cuts expected group verification cost by factor $1 / p_{\\text{valid}}$ during early exploration when most rollouts fail syntax or clearance [@son2026cad]. Production RL trainers further sandbox OCCT/FEA workers in isolated container pools with strict per-script timeouts so pathological self-intersecting Booleans cannot stall synchronous GRPO batches.",
      citations: ["occt", "son2026cad"]
    },
    {
      id: "dd-23-step-2",
      slideId: "two-tier-physics",
      title: "Statistical Properties & Zero-Variance Pathology of GRPO Advantages",
      category: "theory",
      formula: "A_i = \\frac{R_i - \\bar{R}_G}{\\sigma_G + \\epsilon_0}, \\qquad \\sum_{i=1}^G A_i = 0, \\qquad \\operatorname{Var}(\\bar{R}_G) = \\frac{\\sigma^2}{G}",
      markdown:
        "Group standardization [@shao2024] acts as a control variate that centers advantages ($\\sum_i A_i = 0$) and normalizes step scale automatically across prompts with different stress magnitudes. Two subtle failure modes arise in practice: (1) if all $G$ rollouts pass identically or all fail Tier 1, $\\sigma_G = 0$ and $A_i = 0$, wasting the batch on zero gradient; and (2) dividing by $\\sigma_G$ magnifies tiny numerical noise when $G$ is small and rewards nearly tie. Systems like [@son2026cad] mitigate both via larger $G$, difficulty-aware prompt filtering, and partial-credit shaping.",
      citations: ["shao2024", "son2026cad"]
    },
    {
      id: "dd-23-bridge-3",
      slideId: "bridge-reward-to-grpo",
      title: "Memory Footprint & Credit Assignment: PPO Critic vs Critic-Free GRPO",
      category: "architecture",
      formula: "\\text{VRAM}_{\\text{PPO}} \\approx 2\\times\\text{VRAM}_{\\text{model}} + \\text{opt states} \\quad \\longrightarrow \\quad \\text{GRPO drops } V_\\phi",
      markdown:
        "In token-level PPO [@schulman2017ppo], maintaining a separate value critic $V_\\phi$ matched to a multi-billion-parameter code LLM doubles weight, gradient, and Adam optimizer-state memory while struggling to assign dense intermediate credit across brittle CAD syntax where a single missing parenthesis invalidates the whole solid. Because OCCT + FEA yields a clean terminal outcome reward per script, GRPO [@shao2024; @deepseekr1_2025] replaces $V_\\phi$ with empirical Monte Carlo baselines across $G$ parallel rollouts, freeing GPU memory for larger batch groups.",
      citations: ["schulman2017ppo", "shao2024", "deepseekr1_2025"]
    },
    {
      id: "dd-23-step-3",
      slideId: "kl-clip-evolution",
      title: "Pessimistic Ratio Clipping & Schulman's Non-Negative k3 KL Estimator",
      category: "theory",
      formula: "\\hat{D}_{\\text{KL}}^{(k_3)}(\\pi_\\theta \\| \\pi_{\\text{ref}}) = \\frac{\\pi_{\\text{ref}}(o)}{\\pi_\\theta(o)} - \\log\\frac{\\pi_{\\text{ref}}(o)}{\\pi_\\theta(o)} - 1 \\ge 0",
      markdown:
        "DeepSeekMath [@shao2024] pairs PPO's pessimistic surrogate clipping [@schulman2017ppo] (which zeroes gradients whenever $r_i > 1 + \\varepsilon$ for $A_i > 0$ or $r_i < 1 - \\varepsilon$ for $A_i < 0$) with Schulman's $k_3$ KL estimator. Because $u - \\log u - 1 \\ge 0$ for all $u > 0$ (equality iff $u = 1$), the estimator is both unbiased in expectation under $\\pi_\\theta$ and guaranteed non-negative per sample, achieving far lower variance than naive $\\log(\\pi_\\theta/\\pi_{\\text{ref}})$ while preventing multi-epoch entropy collapse onto one narrow CAD script.",
      citations: ["shao2024", "schulman2017ppo"]
    },
    {
      id: "dd-23-bridge-4",
      slideId: "bridge-kl-to-overload",
      title: "Closed-Form KL-Regularized Optimum & Test-Time Physics Adaptation",
      category: "systems",
      formula: "\\pi^*_{\\text{spec}}(o) = \\frac{1}{Z(\\beta)}\\,\\pi_{\\text{ref}}(o)\\exp\\!\\left(\\frac{1}{\\beta} R_{\\text{FEA}}(o; F, \\sigma_y)\\right)",
      markdown:
        "Maximizing $\\mathbb{E}_{\\pi}[R_{\\text{FEA}}(o)] - \\beta D_{\\text{KL}}(\\pi \\parallel \\pi_{\\text{ref}})$ via Lagrange multipliers yields the exact closed-form Boltzmann-tilted distribution $\\pi^*_{\\text{spec}}(o)$ above, where $\\beta$ acts as an inverse temperature controlling how sharply probability concentrates on peak-reward scripts. When operating load $F$ jumps or yield strength $\\sigma_y$ drops, recomputing $R_{\\text{FEA}}$ live shifts the optimal distribution directly onto stiffer surviving topologies rather than staying frozen at offline training labels [@son2026cad; @deepseekr1_2025].",
      citations: ["son2026cad", "deepseekr1_2025"]
    },
    {
      id: "dd-23-step-4",
      slideId: "extreme-overload",
      title: "Bi-Level Design: Discrete GRPO Topology Search + Continuous Adjoint Tuning",
      category: "architecture",
      formula: "\\max_{o_{\\text{topo}} \\sim \\pi_\\theta} \\; \\max_{p_{\\text{CAD}} \\in \\mathcal{P}} \\; R_{\\text{FEA}}(o_{\\text{topo}}, p_{\\text{CAD}}), \\qquad \\Delta p_{\\text{CAD}} = \\eta\\,\\nabla_{p} R_{\\text{FEA}}",
      markdown:
        "Adding a gusset rib, cutting a lightening slot, or relocating a mounting hole changes B-Rep topology discontinuously where gradients do not exist, making discrete RL agents like GRPO [@son2026cad] ideal for the outer topological search. Once GRPO selects a viable topology family for the active $(F, \\sigma_y)$ envelope, an inner continuous adjoint optimizer [@giles2000] can differentiate smooth CAD parameters (rib thickness, fillet radius) in $O(1)$ PDE solves to hit exact $\\text{SF} = 1.25$ at minimum structural mass.",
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
