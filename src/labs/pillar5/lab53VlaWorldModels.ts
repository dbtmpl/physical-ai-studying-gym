import React from "react";
import type {
  DragHandle,
  HudMetric,
  LabDefinition,
  LabInspectorProps,
  LabParams,
  PointerCtx,
  SafeRect
} from "../../types/lab";
import {
  PALETTE,
  clamp,
  drawArrow,
  drawBadge,
  drawDragHandle,
  drawPanelFrame,
  drawPillLabel,
  drawRoundedBox,
  hasLayer,
  isHandleFocused
} from "../../components/canvasPrimitives";
import {
  simulatePuckParadigms,
  type WamPattern
} from "../../sim/embodiedVla";

export interface ArenaSimState {
  animT: number; // 0..1 puck rollout clock
  holdTimer: number;
  goalX: number; // [0.42, 0.92]
  stripStart: number; // [0.22, 0.48]
}

function evalArena(sim: ArenaSimState, params: LabParams, overridePattern?: WamPattern) {
  return simulatePuckParadigms({
    pattern: overridePattern ?? (String(params.pattern ?? "hierarchical") as WamPattern),
    frictionMu: Number(params.frictionMu ?? 0.10),
    deltaMu: Number(params.deltaMu ?? 0),
    goalX: sim.goalX,
    stripStart: sim.stripStart,
    stripWidth: 0.30,
    tau: Number(params.tau ?? 1.0),
    actionOnlySkip: Boolean(params.actionOnlySkip),
    rlEpoch: Number(params.rlEpoch ?? 12)
  });
}

const ArenaInspector: React.FC<LabInspectorProps<ArenaSimState>> = ({ sim, params }) => {
  const activePattern = String(params.pattern ?? "hierarchical") as WamPattern;
  const rows: { id: WamPattern; label: string; color: string }[] = [
    { id: "reactive", label: "Reactive VLA", color: PALETTE.red },
    { id: "hierarchical", label: "P1: VLM+JEPA MPC", color: PALETTE.green },
    { id: "unified", label: "P2: Unified WAM", color: PALETTE.blue },
    { id: "arena", label: "P3: Arena RECAP RL", color: PALETTE.purple }
  ];

  const evals = rows.map((r) => ({ ...r, res: evalArena(sim, params, r.id) }));
  const rlEpoch = Number(params.rlEpoch ?? 12);

  // Build empirical RECAP RL epoch success curve (0..20) from actual arena rollouts
  const W = 276;
  const H = 84;
  const padL = 28;
  const padR = 10;
  const padT = 12;
  const padB = 20;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;
  const epochPts: string[] = [];
  for (let e = 0; e <= 20; e += 2) {
    const rate = simulatePuckParadigms({
      pattern: "arena",
      frictionMu: Number(params.frictionMu ?? 0.10),
      deltaMu: Number(params.deltaMu ?? 0),
      goalX: sim.goalX,
      stripStart: sim.stripStart,
      stripWidth: 0.30,
      rlEpoch: e
    }).successRatePct;
    const px = padL + (e / 20) * plotW;
    const py = padT + plotH - (rate / 100) * plotH;
    epochPts.push(`${e === 0 ? "M" : "L"} ${px.toFixed(1)} ${py.toFixed(1)}`);
  }
  const curRate = simulatePuckParadigms({
    pattern: "arena",
    frictionMu: Number(params.frictionMu ?? 0.10),
    deltaMu: Number(params.deltaMu ?? 0),
    goalX: sim.goalX,
    stripStart: sim.stripStart,
    stripWidth: 0.30,
    rlEpoch
  }).successRatePct;
  const curPx = padL + (rlEpoch / 20) * plotW;
  const curPy = padT + plotH - (curRate / 100) * plotH;

  return React.createElement(
    "div",
    { style: { display: "flex", flexDirection: "column", gap: "10px" } },
    React.createElement(
      "div",
      { style: { fontSize: "11px", fontWeight: 600, color: PALETTE.sub } },
      "Stopping Error (cm) & Control Rate (Hz)"
    ),
    React.createElement(
      "div",
      { style: { display: "flex", flexDirection: "column", gap: "6px" } },
      ...evals.map((item) => {
        const isSel = item.id === activePattern;
        const errNorm = item.res.errorCm <= 1e-4 ? 0 : clamp((item.res.errorCm / 60) * 100, 0, 100);
        return React.createElement(
          "div",
          {
            key: item.id,
            style: {
              padding: "5px 7px",
              borderRadius: "8px",
              background: isSel ? "#f8fafc" : "transparent",
              border: isSel ? `1px solid ${item.color}` : "1px solid transparent"
            }
          },
          React.createElement(
            "div",
            {
              style: {
                display: "flex",
                justifyContent: "space-between",
                fontSize: "10.5px",
                marginBottom: "3px"
              }
            },
            React.createElement(
              "span",
              { style: { fontWeight: isSel ? 700 : 600, color: PALETTE.ink } },
              item.label
            ),
            React.createElement(
              "span",
              { style: { fontFamily: "monospace", fontWeight: 600, color: item.color } },
              `${item.res.errorCm.toFixed(1)} cm · ${item.res.controlHz} Hz`
            )
          ),
          React.createElement(
            "div",
            { style: { height: "6px", background: PALETTE.soft, borderRadius: "3px", overflow: "hidden" } },
            React.createElement("div", {
              style: { width: `${errNorm}%`, height: "100%", background: item.color, borderRadius: "3px" }
            })
          )
        );
      })
    ),
    React.createElement(
      "div",
      { style: { fontSize: "11px", fontWeight: 600, color: PALETTE.sub } },
      "Pattern 3: Arena Success % vs RECAP RL Epoch"
    ),
    React.createElement(
      "svg",
      {
        viewBox: `0 0 ${W} ${H}`,
        style: {
          width: "100%",
          height: "auto",
          background: "#f8fafc",
          borderRadius: "10px",
          border: `1px solid ${PALETTE.line}`
        }
      },
      React.createElement("line", {
        x1: padL,
        y1: padT,
        x2: padL,
        y2: padT + plotH,
        stroke: PALETTE.mute,
        strokeWidth: 1
      }),
      React.createElement("line", {
        x1: padL,
        y1: padT + plotH,
        x2: W - padR,
        y2: padT + plotH,
        stroke: PALETTE.mute,
        strokeWidth: 1
      }),
      React.createElement(
        "text",
        { x: padL - 4, y: padT + 6, textAnchor: "end", fontSize: 8.5, fill: PALETTE.sub },
        "100%"
      ),
      React.createElement(
        "text",
        { x: padL - 4, y: padT + plotH, textAnchor: "end", fontSize: 8.5, fill: PALETTE.sub },
        "0%"
      ),
      React.createElement(
        "text",
        { x: padL, y: H - 5, textAnchor: "start", fontSize: 8.5, fill: PALETTE.sub },
        "Ep 0"
      ),
      React.createElement(
        "text",
        { x: W - padR, y: H - 5, textAnchor: "end", fontSize: 8.5, fill: PALETTE.sub },
        "Ep 20"
      ),
      React.createElement("path", {
        d: epochPts.join(" "),
        fill: "none",
        stroke: PALETTE.purple,
        strokeWidth: 2.2
      }),
      React.createElement("circle", {
        cx: curPx,
        cy: curPy,
        r: 4,
        fill: "#ffffff",
        stroke: PALETTE.purple,
        strokeWidth: 2.2
      })
    )
  );
};

export const lab53VlaWorldModels: LabDefinition<ArenaSimState> = {
  slug: "vla-world-model-synthesis",
  code: "5.3",
  pillarId: "pillar5",
  title: "Combining VLMs, VLAs & World Models",
  shortTitle: "VLA + World Models",
  subtitle:
    "Four embodied paradigms on a variable-friction tabletop: reactive VLA, latent V-JEPA MPC, unified UVA/Cosmos WAM, and RL arenas.",
  tags: ["ML Architecture", "Robotics", "2026 Frontier"],
  previewKind: "puck",
  controlsSummary: "Drag Goal Coaster & Friction Strip · Switch Paradigm · Scrub τ & RL Epoch",
  landmarkPapers: ["pi05_2025", "dinowm2024", "vjepa21_2026", "uva2025", "cosmos3_2026", "robot3dgs2026", "recap2025"],
  hasTransport: true,
  defaultParams: {
    pattern: "reactive",
    frictionMu: 0.28,
    deltaMu: 0.0,
    tau: 1.0,
    actionOnlySkip: false,
    rlEpoch: 12
  },
  controls: [
    {
      kind: "segment",
      key: "pattern",
      label: "Embodied Paradigm",
      options: [
        { value: "reactive", label: "Reactive" },
        { value: "hierarchical", label: "P1: MPC" },
        { value: "unified", label: "P2: WAM" },
        { value: "arena", label: "P3: RL Arena" }
      ]
    },
    {
      kind: "slider",
      key: "frictionMu",
      label: "True Strip Friction μ",
      min: 0.05,
      max: 0.70,
      step: 0.01
    },
    {
      kind: "slider",
      key: "deltaMu",
      label: "World-Model Mismatch Δμ",
      min: -0.12,
      max: 0.12,
      step: 0.02,
      visibleWhen: (p) => p.pattern !== "reactive"
    },
    {
      kind: "slider",
      key: "tau",
      label: "Joint Denoise τ (WAM)",
      min: 0,
      max: 1,
      step: 0.02,
      visibleWhen: (p) => p.pattern === "unified"
    },
    {
      kind: "toggle",
      key: "actionOnlySkip",
      label: "Action-Only Skip",
      onLabel: "Skip Video (4× Hz)",
      offLabel: "Full Video + Action",
      visibleWhen: (p) => p.pattern === "unified"
    },
    {
      kind: "slider",
      key: "rlEpoch",
      label: "RECAP RL Epoch (P3)",
      min: 0,
      max: 20,
      step: 1,
      visibleWhen: (p) => p.pattern === "arena"
    }
  ],
  presets: [
    {
      id: "reactive-ice-fail",
      label: "Reactive VLA on Ice",
      description: "Reactive policy assumes nominal μ=0.28 and shoots the puck off the table edge.",
      params: { pattern: "reactive", frictionMu: 0.08, deltaMu: 0.0, tau: 1.0, actionOnlySkip: false, rlEpoch: 12 }
    },
    {
      id: "p1-jepa-mpc",
      label: "Pattern 1: V-JEPA 2.1 MPC",
      description: "Evaluates 7 imagined velocities in learned friction model μ̂ and lands on the coaster.",
      params: { pattern: "hierarchical", frictionMu: 0.08, deltaMu: 0.0, tau: 1.0, actionOnlySkip: false, rlEpoch: 12 }
    },
    {
      id: "p2-unified-wam",
      label: "Pattern 2: Unified UVA / Cosmos",
      description: "Integrates coupled state+action flow across τ ∈ [0,1]; toggle Action-Only Skip for 48 Hz.",
      params: { pattern: "unified", frictionMu: 0.14, deltaMu: 0.0, tau: 0.65, actionOnlySkip: false, rlEpoch: 12 }
    },
    {
      id: "p3-arena-recap",
      label: "Pattern 3: 3DGS Arena + RECAP",
      description: "Episodic advantage-weighted Gaussian RL updates distilled into a 50 Hz policy.",
      params: { pattern: "arena", frictionMu: 0.56, deltaMu: 0.0, tau: 1.0, actionOnlySkip: false, rlEpoch: 18 }
    }
  ],
  introPages: [
    {
      id: "intro-1-tabletop-physics",
      kicker: "Tabletop Sliding Physics",
      title: "Why Stopping Distance Explodes on Hidden Ice",
      body: "Slide a drink coaster across a bar table and your hand learns how surface grip **μ** (friction coefficient) controls stopping distance: `0.56` is grippy felt, `0.28` is dry wood, and `0.08` is slick ice. On screen right now is a top-down shuffleboard test where a **reactive** pusher launches an orange puck at speed `v₀` across a colored strip toward the blue target coaster. By work-energy balance (kinetic energy `½ m v₀²` drained by friction work `μ m g Δx`, with `g = 9.81 m/s²`), stopping distance scales as `Δx = v₀² / (2μg)`.",
      callout: "Work-energy balance Δx = v₀² / (2μg) means cutting friction μ to one-third triples stopping distance.",
      presetPatch: {
        pattern: "reactive",
        frictionMu: 0.28,
        deltaMu: 0.0,
        tau: 1.0,
        actionOnlySkip: false,
        rlEpoch: 12
      },
      visibleLayers: ["arena"],
      focusHandles: [],
      hudIndices: [0, 1],
      autoPlay: true,
      camera: { scale: 1.12, nx: 0.54, ny: 0.54 }
    },
    {
      id: "intro-2-reactive-blindness",
      kicker: "Limits of Reactive VLAs",
      title: "Why Memorized One-Shot Policies Overshoot Ice",
      body: "A **reactive policy** maps a single camera frame straight to one memorized push impulse (`v_nom`) without simulating what happens after contact. Trained on dry wood (`μ_nom = 0.28` kinetic friction), it offers no forward rollout to notice that the blue strip has turned to slick ice (`μ_true = 0.08`). With less than one-third the braking resistance, the exact same impulse carries excess kinetic energy across the table. Watch the white puck shoot past the blue coaster and fall off the red edge.",
      callout: "Without forward mental rollouts, a reactive policy is blind to unseen changes in surface friction.",
      presetPatch: {
        pattern: "reactive",
        frictionMu: 0.08,
        deltaMu: 0.0,
        tau: 1.0,
        actionOnlySkip: false,
        rlEpoch: 12
      },
      visibleLayers: ["arena"],
      focusHandles: [],
      hudIndices: [0, 2],
      autoPlay: true,
      camera: { scale: 1.12, nx: 0.54, ny: 0.54 }
    },
    {
      id: "intro-3-p1-mpc",
      kicker: "Pattern 1: Hierarchical MPC",
      title: "Simulating 7 Futures With a System-2 VLM and Shooting MPC",
      body: "Now look at the top wiring diagram for **Pattern 1** (`V-JEPA 2.1` / `DINO-WM`). A **System-2 VLM** (slower deliberate goal parser, paired with fast System-1 motor execution) reads the scene and passes the goal to **Shooting MPC** (Model Predictive Control). Before moving the real arm, the learned world model rolls out 7 candidate push speeds (dashed **ghost rings** mark imagined stops) and executes the winner.",
      callout: "Shooting MPC tests candidate actions in imagination first so the puck lands cleanly on ice.",
      presetPatch: {
        pattern: "hierarchical",
        frictionMu: 0.08,
        deltaMu: 0.0,
        tau: 1.0,
        actionOnlySkip: false,
        rlEpoch: 12
      },
      visibleLayers: ["arena", "diagram"],
      focusHandles: [],
      hudIndices: [0, 1],
      autoPlay: true,
      camera: { scale: 1.04, nx: 0.50, ny: 0.52 }
    },
    {
      id: "intro-4-p1-bias",
      kicker: "Model Bias Limit",
      title: "How World-Model Mismatch Δμ Leaks Into Real Error",
      body: "Even an optimal shooting **MPC** planner can only trust what its internal physics model predicts. When the world model's friction estimate **`μ_hat`** differs from true icy table friction **`μ_true`** by mismatch bias **`Δμ = μ_hat − μ_true`** (`+0.12` here, imagining grippier wood than ice), every dashed ghost-ring imagined stop sits too short. As a result, the green winning candidate that lands right on target in imagination still carries too much speed and misses the real blue coaster.",
      callout: "Online MPC accuracy is strictly bounded by how closely the learned world model matches real physics.",
      presetPatch: {
        pattern: "hierarchical",
        frictionMu: 0.08,
        deltaMu: 0.12,
        tau: 1.0,
        actionOnlySkip: false,
        rlEpoch: 12
      },
      visibleLayers: ["arena", "diagram"],
      focusHandles: [],
      hudIndices: [0, 3],
      autoPlay: true,
      camera: { scale: 1.04, nx: 0.50, ny: 0.52 }
    },
    {
      id: "intro-5-p2-wam",
      kicker: "Pattern 2: Unified WAM",
      title: "Co-Training Video and Actions in One Diffusion Transformer",
      body: "Running a separate world model and planner online adds latency. **Pattern 2: Unified World-Action Models (`WAM`)** (`UVA`, `Cosmos 3`) use one shared **Diffusion Transformer (`DiT`)** to denoise *both* future video latents `ẑ` and action chunks `â` over flow time `τ ∈ [0, 1]`. Because predicting video bakes Newtonian momentum into shared weights, **Action-Only Skip** bypasses video decoding at test time to jump from `12 Hz` to `48 Hz`.",
      callout: "Joint video-action co-training embeds physics intuition inside weights even when video heads are skipped.",
      presetPatch: {
        pattern: "unified",
        frictionMu: 0.14,
        deltaMu: 0.0,
        tau: 0.75,
        actionOnlySkip: false,
        rlEpoch: 12
      },
      visibleLayers: ["arena", "diagram"],
      focusHandles: [],
      hudIndices: [3, 4],
      autoPlay: true,
      camera: { scale: 1.04, nx: 0.50, ny: 0.52 }
    },
    {
      id: "intro-6-p3-arena",
      kicker: "Pattern 3: Arena Distillation",
      title: "Offline 3DGS Arena RL Distilled Into a 50 Hz Student",
      body: "**Pattern 3** moves all physics rollouts offline into a **`3DGS`** (3D Gaussian Splatting) imagination arena. Thousands of practice pushes are scored by **advantage `A(s, a)`** (how much better a push performed than average) and weighted exponentially via **`exp(β A)`** (`β` sets sharpness toward winners). **Policy distillation** bakes those winning pushes into a fast **feed-forward** `50 Hz` student with zero online rollout delay.",
      callout: "Offline RL distillation pays simulation cost once during training to run purely feed-forward at 50 Hz.",
      presetPatch: {
        pattern: "arena",
        frictionMu: 0.56,
        deltaMu: 0.0,
        tau: 1.0,
        actionOnlySkip: false,
        rlEpoch: 12
      },
      visibleLayers: ["arena", "diagram"],
      focusHandles: [],
      hudIndices: [0, 4],
      autoPlay: true,
      camera: { scale: 1.02, nx: 0.50, ny: 0.50 }
    }
  ],
  steps: [
    {
      id: "reactive-limits",
      title: "Why Reactive VLAs Slide Off Ice",
      body: "We begin our tabletop benchmark with a reactive open-loop policy that maps one camera frame directly to a fixed push impulse (`v_nom`), assuming dry kinetic friction (`μ_nom = 0.28`) everywhere without forward physics rollouts. By work-energy balance (`Δx = v₀² / (2μg)`), dropping surface grip triples stopping distance. Lower the strip's true friction `μ_true <= 0.12` to turn it icy blue and watch that memorized impulse send the puck past the blue coaster and off the red table edge.",
      tryPrompt:
        "Lower True Strip Friction μ to 0.12 or below to turn the strip icy and watch the reactive VLA overshoot past the coaster.",
      presetPatch: {
        pattern: "reactive",
        frictionMu: 0.28,
        deltaMu: 0.0,
        tau: 1.0,
        actionOnlySkip: false,
        rlEpoch: 12
      },
      visibleControls: ["frictionMu"],
      visibleLayers: ["arena"],
      focusHandles: ["strip", "goal"],
      hudIndices: [0, 1, 2],
      usesClock: true,
      autoPlay: true,
      resetSimOnEnter: true,
      camera: { scale: 1.12, nx: 0.56, ny: 0.56 },
      goal: {
        prompt: "Lower True Strip Friction μ ≤ 0.12 to expose reactive VLA overshoot",
        check: (sim, params) => {
          const mu = Number(params.frictionMu ?? 0.28);
          const res = evalArena(sim, params);
          return mu <= 0.12 && res.fellOff;
        },
        progressText: (sim, params) => {
          const mu = Number(params.frictionMu ?? 0.28);
          const res = evalArena(sim, params);
          return `Strip μ = ${mu.toFixed(2)} (target ≤ 0.12) · ${res.fellOff ? "OVERSHOT EDGE ✓" : `Error ${res.errorCm.toFixed(1)} cm`}`;
        },
        insight:
          "Without forward physics simulation, a reactive policy assumes nominal friction everywhere and overshoots icy patches."
      },
      whyExplanation:
        "Lowering strip friction robbed the tabletop of braking resistance, so the fixed nominal push carried far too much kinetic energy and sent the puck off the edge. Reactive VLAs lack an internal forward rollout, making them brittle whenever unseen material properties change.",
      takeaway:
        "Reactive policies cannot anticipate unseen friction shifts because they never simulate forward stopping dynamics.",
      formalization: {
        label: "Work-Energy Stopping Distance",
        formula: "\\Delta x = \\frac{v_0^2}{2\\mu g}, \\qquad v_{\\text{reactive}} = \\sqrt{2\\mu_{\\text{nom}} g\\,(x_{\\text{goal}} - x_0)}",
        note: "When true strip friction drops below $\\mu_{\\text{nom}} = 0.28$, kinetic energy $\\frac{1}{2}v_{\\text{reactive}}^2$ outlasts the strip and carries the puck past $x = 1.0\\,\\text{m}$ [@pi05_2025].",
        citations: ["pi05_2025"]
      }
    },
    {
      id: "pattern1-mpc",
      title: "Pattern 1: V-JEPA Shooting MPC & Δμ Mismatch",
      bridgePages: [
        {
          id: "bridge-reactive-to-mpc",
          kicker: "Concept Bridge",
          title: "Adding Mental Physics Rollouts Before Executing a Push",
          body: "Step 1 showed why blind one-shot commands fail when μ drops. Pattern 1 adds a separate latent world model (such as V-JEPA 2.1 or DINO-WM) that simulates 7 candidate push speeds before moving (ghost rings). Shooting MPC picks the push closest to the blue goal coaster! However, if the world model assumes the wrong friction (μ_hat = μ_true + Δμ), even optimal planning inherits that systematic bias.",
          callout: "Test mismatch |Δμ| >= 0.12 next to see how world-model error leaks directly into landing drift.",
          presetPatch: { pattern: "hierarchical", frictionMu: 0.08, deltaMu: 0.0, tau: 1.0, actionOnlySkip: false, rlEpoch: 12 },
          visibleLayers: ["arena", "diagram"],
          focusHandles: [],
          hudIndices: [0, 1],
          autoPlay: false,
          camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
        }
      ],
      body: "Because reactive guessing fails on ice, Pattern 1 adds a latent world model before pushing. **Shooting `MPC`** evaluates seven candidate impulses in imagination, plotting dashed **ghost rings** at each predicted stopping spot (solid green marks the winner). Yet the model uses its own friction estimate **`μ_hat = μ_true + Δμ`** rather than true grip **`μ_true`**. Push **World-Model Mismatch |Δμ| >= 0.12** to shift the ghost rings and watch bias **`Δμ = μ_hat − μ_true`** leak straight into landing drift.",
      tryPrompt:
        "Push World-Model Mismatch Δμ to ±0.12 to measure sim-to-real landing drift, then answer the Concept Check.",
      presetPatch: {
        pattern: "hierarchical",
        frictionMu: 0.08,
        deltaMu: 0.0,
        tau: 1.0,
        actionOnlySkip: false,
        rlEpoch: 12
      },
      visibleControls: ["deltaMu", "frictionMu"],
      visibleLayers: ["arena", "diagram"],
      focusHandles: ["goal", "strip"],
      hudIndices: [0, 1, 3],
      usesClock: true,
      autoPlay: true,
      resetSimOnEnter: true,
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 },
      goal: {
        prompt: "Push World-Model Mismatch |Δμ| ≥ 0.12 to expose sim-to-real MPC error",
        check: (sim, params) => {
          const dMu = Math.abs(Number(params.deltaMu ?? 0));
          const res = evalArena(sim, params);
          return dMu >= 0.115 && res.errorCm > 4.0;
        },
        progressText: (sim, params) => {
          const dMu = Number(params.deltaMu ?? 0);
          const res = evalArena(sim, params);
          return `|Δμ| = ${Math.abs(dMu).toFixed(2)} / 0.12 · Stop Err = ${res.errorCm.toFixed(1)} cm`;
        },
        insight:
          "Model-predictive control inherits any bias in its learned world model, so accurate friction estimation is essential."
      },
      whyExplanation:
        "Introducing a mismatch between the world model's imagined friction and the real table caused even the best-ranked candidate push to miss the coaster. Planning in latent space is only as reliable as the underlying physics predictor, which is why modern MPC systems continuously recalibrate against live observations.",
      microCheck: {
        question:
          "If a puck doubles its initial push speed v₀ across a uniform friction surface, how does its stopping distance Δx = v₀² / (2μg) change?",
        options: [
          "It quadruples (4×) because kinetic energy scales with v₀²",
          "It doubles (2×) linearly with velocity",
          "It stays constant as long as the friction strip μ > 0.1",
          "It drops by half because higher speed creates more drag"
        ],
        correctIndex: 0,
        hint: "Recall kinetic energy scales with v₀² while friction work equals μ m g Δx.",
        explanation:
          "Work-energy balance ½ m v₀² = μ m g Δx gives Δx = v₀² / (2μg), so doubling push speed quadruples stopping distance."
      },
      takeaway:
        "Latent shooting MPC finds accurate impulses on ice via rollouts, but its accuracy remains bounded by world-model mismatch Δμ.",
      formalization: {
        label: "Latent World-Model Shooting MPC",
        formula: "a^*_{t:t+H-1} = \\arg\\min_{a} \\left\\| f_{\\text{JEPA}}(z_t, a; \\hat{\\mu}) - z_{\\text{goal}} \\right\\|_2^2, \\qquad \\hat{\\mu} = \\mu_{\\text{true}} + \\Delta\\mu",
        note: "DINO-WM [@dinowm2024] and V-JEPA 2.1 [@vjepa21_2026] optimize candidate trajectories in latent space; nonzero $\\Delta\\mu$ introduces systematic execution error.",
        citations: ["dinowm2024", "vjepa21_2026"]
      }
    },
    {
      id: "pattern2-unified-wam",
      title: "Pattern 2: Unified UVA / Cosmos World-Action Model",
      bridgePages: [
        {
          id: "bridge-mpc-to-wam",
          kicker: "Concept Bridge",
          title: "Merging World Model and Policy Into One Unified DiT Backbone",
          body: "Running a separate planner and world model online adds latency. Pattern 2 (Unified World-Action Models like UVA and Cosmos 3) trains one Diffusion Transformer (DiT) over flow time τ ∈ [0, 1] using joint loss L_WAM = ||ẑ - z||² + λ||â - a||², where λ balances video-latent prediction against action accuracy. At deployment, Action-Only Skip drops the video decoder branch to jump from 12 Hz to 48 Hz while keeping physical intuition.",
          callout: "Toggle Action-Only Skip ON next to see 4× faster control without losing stopping accuracy.",
          presetPatch: { pattern: "unified", frictionMu: 0.14, deltaMu: 0.0, tau: 0.75, actionOnlySkip: false, rlEpoch: 12 },
          visibleLayers: ["arena", "diagram"],
          focusHandles: [],
          hudIndices: [3, 4],
          autoPlay: false,
          camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
        }
      ],
      body: "Step 1 showed how separate world-model and planner modules add latency and inherit friction bias. Pattern 2 merges world prediction and action generation inside one shared Diffusion Transformer (`WAM`, World-Action Model). Co-training future video latents `ẑ` and motor chunks `â` over flow time `τ` embeds Newtonian momentum directly in shared weights, letting purple ghost stops settle on the coaster. Toggle **Action-Only Skip** ON to drop video decoding and jump from `12 Hz` to `48 Hz`.",
      tryPrompt:
        "Scrub Joint Denoise τ from 0.65 toward 1.0, then toggle Action-Only Skip ON to jump from 12 Hz to 48 Hz control.",
      presetPatch: {
        pattern: "unified",
        frictionMu: 0.14,
        deltaMu: 0.0,
        tau: 0.65,
        actionOnlySkip: false,
        rlEpoch: 12
      },
      visibleControls: ["actionOnlySkip", "tau"],
      visibleLayers: ["arena", "diagram"],
      focusHandles: ["goal"],
      hudIndices: [0, 3, 4],
      usesClock: true,
      autoPlay: true,
      resetSimOnEnter: true,
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 },
      goal: {
        prompt: "Toggle Action-Only Skip ON to switch from 12 Hz joint rollout to 48 Hz action inference",
        check: (sim, params) => {
          const skip = Boolean(params.actionOnlySkip);
          const res = evalArena(sim, params);
          return skip && res.controlHz >= 48;
        },
        progressText: (sim, params) => {
          const skip = Boolean(params.actionOnlySkip);
          const res = evalArena(sim, params);
          return `Skip Video: ${skip ? "ON ✓" : "OFF"} · Rate = ${res.controlHz} Hz · τ = ${Number(params.tau ?? 0.65).toFixed(2)}`;
        },
        insight:
          "Joint video-action training aligns internal features with Newtonian physics so the action head stays accurate even when video decoding is skipped."
      },
      whyExplanation:
        "Bypassing the heavy video generation branch quadrupled control frequency from 12 Hz to 48 Hz without losing stopping accuracy. Because the shared transformer already learned physical momentum during joint video-action training, its action head retains physical intuition even when video rendering is turned off at deployment.",
      takeaway:
        "Co-training video and action flow inside one transformer enables 48 Hz control when the video decoder is bypassed at test time.",
      formalization: {
        label: "Unified World-Action Co-Training Loss",
        formula: "\\mathcal{L}_{\\text{WAM}} = \\|\\hat{z}_{t+1:t+H} - z_{t+1:t+H}\\|^2 + \\lambda \\|\\hat{a}_{t:t+H-1} - a_{t:t+H-1}\\|^2",
        note: "UVA [@uva2025] and Cosmos 3 [@cosmos3_2026] share a single backbone over visual latents and action chunks, allowing test-time video bypass for $4\\times$ higher frequency.",
        citations: ["uva2025", "cosmos3_2026"]
      }
    },
    {
      id: "pattern3-arena",
      title: "Pattern 3: 3DGS Arena & RECAP RL Distillation",
      bridgePages: [
        {
          id: "bridge-wam-to-arena",
          kicker: "Concept Bridge",
          title: "Moving World-Model Imagination From Runtime to Offline Training",
          body: "Pattern 2 still runs flow denoising online. Pattern 3 shifts imagination completely offline: simulate thousands of pushes in a 3D Gaussian Splatting (3DGS) physics arena, score each push by advantage A(s, a), and weight training samples by exp(β A) (for example, A = +1 receives weight e^β while A = -1 receives e^(-β), nearly ignored, with sharpness β). Distilling winners into a feed-forward student (one fast forward pass, zero online search) conquers sticky high-friction felt (μ = 0.56) at 50 Hz.",
          callout: "Raise RECAP RL Epoch >= 12 next to tighten offline-distilled pushes onto the coaster on sticky felt.",
          presetPatch: { pattern: "arena", frictionMu: 0.56, deltaMu: 0.0, tau: 1.0, actionOnlySkip: false, rlEpoch: 2 },
          visibleLayers: ["arena", "diagram"],
          focusHandles: [],
          hudIndices: [0, 3, 4],
          autoPlay: false,
          camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
        }
      ],
      body: "Running a world model online still costs compute, so Pattern 3 shifts rollouts offline into a physics-coupled `3DGS` arena. Advantage-weighted `RECAP` scores practice pushes (`exp(β A)`) and distills winners straight into a fast feed-forward `50 Hz` student policy. On the orange high-friction strip, raise **RECAP RL Epoch >= 12** to tighten landing accuracy onto the coaster.",
      tryPrompt:
        "Raise RECAP RL Epoch from 2 to 12 or higher to watch the imagined policy tighten onto the coaster on high-friction felt (μ = 0.56).",
      presetPatch: {
        pattern: "arena",
        frictionMu: 0.56,
        deltaMu: 0.0,
        tau: 1.0,
        actionOnlySkip: false,
        rlEpoch: 2
      },
      visibleControls: ["rlEpoch", "frictionMu"],
      visibleLayers: ["arena", "diagram"],
      focusHandles: ["goal", "strip"],
      hudIndices: [0, 3, 4],
      usesClock: true,
      autoPlay: true,
      resetSimOnEnter: true,
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 },
      goal: {
        prompt: "Raise RECAP RL Epoch ≥ 12 to distill a reliable 50 Hz arena policy",
        check: (sim, params) => {
          const ep = Number(params.rlEpoch ?? 2);
          const res = evalArena(sim, params);
          return ep >= 12 && res.successRatePct >= 85;
        },
        progressText: (sim, params) => {
          const ep = Number(params.rlEpoch ?? 2);
          const res = evalArena(sim, params);
          return `RECAP Epoch = ${ep} / 12 · Success = ${res.successRatePct.toFixed(0)}% · Err = ${res.errorCm.toFixed(1)} cm`;
        },
        insight:
          "Offline RL in 3DGS arenas pays the simulation cost once during training so deployment runs purely feed-forward at 50 Hz."
      },
      whyExplanation:
        "Increasing the offline training epochs let advantage-weighted updates concentrate probability on successful pushes across the high-friction felt strip. Distilling those simulated victories into a feed-forward student gives real robots world-model smarts at full 50 Hz speed with zero online planning delay.",
      takeaway:
        "Training with RECAP inside 3DGS imagination arenas distills dynamics awareness into a zero-rollout 50 Hz policy.",
      formalization: {
        label: "Advantage-Weighted RECAP Policy Update",
        formula: "\\pi_{k+1} = \\arg\\max_{\\pi} \\mathbb{E}_{\\tau \\sim \\text{3DGS}}\\!\\left[\\exp\\!\\left(\\beta\\, A^{\\pi_k}(s, a)\\right) \\log \\pi(a \\mid s)\\right]",
        note: "Robot3DGS [@robot3dgs2026] supplies fast physics rollouts while RECAP [@recap2025] weights successful trajectories exponentially to converge cleanly without online world-model overhead.",
        citations: ["robot3dgs2026", "recap2025"]
      }
    }
  ],
  masteryQuiz: [
    {
      id: "lab53-q1",
      kicker: "Concept Check",
      title: "Why Reactive Policies Overshoot on Ice",
      question:
        "Why does a purely reactive single-frame VLA trained on dry tables (μ = 0.28) send the puck flying off the table when the blue strip turns icy (μ = 0.08)?",
      options: [
        "Icy surfaces double the gravitational constant g.",
        "Without forward stopping-dynamics prediction, it commands the nominal push velocity v_nom whose kinetic energy greatly exceeds icy braking work.",
        "Camera frames become unreadable whenever μ drops below 0.2.",
        "Reactive policies always push backward toward the origin."
      ],
      correctIndex: 1,
      hint: "Plug μ = 0.08 instead of μ = 0.28 into Δx = v₀² / (2μg).",
      explanation:
        "Lowering μ by 3.5x extends stopping distance by 3.5x for the exact same nominal impulse, sending the puck off the table edge.",
      presetPatch: { pattern: "reactive", frictionMu: 0.08, deltaMu: 0.0, tau: 1.0, actionOnlySkip: false, rlEpoch: 12 },
      visibleLayers: ["arena"],
      camera: { scale: 1.12, nx: 0.56, ny: 0.56 }
    },
    {
      id: "lab53-q2",
      kicker: "Concept Check",
      title: "Sensitivity of Latent MPC to Model Bias",
      question:
        "In Pattern 1 (V-JEPA shooting MPC), what happens even if the planner finds the exact mathematical minimum inside its learned world model when Δμ = +0.12?",
      options: [
        "Real-world accuracy stays exactly zero centimeters error.",
        "MPC switches automatically into Pattern 3 arena distillation.",
        "The robot picks an action optimal for the biased friction μ_hat, causing systematic real-world landing drift.",
        "Kinetic energy becomes negative during sliding."
      ],
      correctIndex: 2,
      hint: "Distinguish optimization error inside the model from physics error Δμ between model and reality.",
      explanation:
        "Model-predictive control can only plan as accurately as its dynamics predictor; bias Δμ translates straight into overshoot or undershoot.",
      presetPatch: { pattern: "hierarchical", frictionMu: 0.08, deltaMu: 0.12, tau: 1.0, actionOnlySkip: false, rlEpoch: 12 },
      visibleLayers: ["arena", "diagram"],
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
    },
    {
      id: "lab53-q3",
      kicker: "Concept Check",
      title: "Unified World-Action Model Test-Time Video Bypass",
      question:
        "How does toggling Action-Only Skip ON inside Pattern 2 (UVA / Cosmos 3) boost control frequency from 12 Hz to 48 Hz without losing physical awareness?",
      options: [
        "It replaces the transformer with a lookup table of dry pushes.",
        "It runs 4 separate GPU servers in parallel.",
        "It drops the action head and runs only the video decoder.",
        "Joint video-action training aligns internal weights with Newtonian momentum, so bypassing heavy video decoding at test time runs 4× faster while keeping accurate actions."
      ],
      correctIndex: 3,
      hint: "Compare training-time supervision (video + actions) versus deployment-time inference (actions only).",
      explanation:
        "Video prediction acts as a physics-grounding training signal; skipping pixel/video decoding at test time keeps control fast at 48 Hz.",
      presetPatch: { pattern: "unified", frictionMu: 0.14, deltaMu: 0.0, tau: 1.0, actionOnlySkip: true, rlEpoch: 12 },
      visibleLayers: ["arena", "diagram"],
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
    },
    {
      id: "lab53-q4",
      kicker: "Concept Check",
      title: "Benefit of Offline 3DGS Arena Distillation",
      question:
        "What primary runtime advantage does Pattern 3 (3DGS Arena + RECAP RL distillation) achieve over online shooting MPC?",
      options: [
        "Simulation rollouts are paid offline during training, so deployment runs purely feed-forward at 50 Hz with zero online rollout delay.",
        "It requires zero training compute before deployment.",
        "It guarantees zero error even on surfaces never seen in the arena.",
        "It removes the need for any neural network weights on the robot."
      ],
      correctIndex: 0,
      hint: "Ask when the physics rollouts happen: during live robot motion or offline before deployment?",
      explanation:
        "Distilling winning simulated pushes weighted by exp(β A) bakes dynamics awareness directly into a fast reactive student policy.",
      presetPatch: { pattern: "arena", frictionMu: 0.56, deltaMu: 0.0, tau: 1.0, actionOnlySkip: false, rlEpoch: 12 },
      visibleLayers: ["arena", "diagram"],
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
    },
    {
      id: "lab53-q5",
      kicker: "Concept Check",
      title: "Role of Exponential Weighting exp(β A) in RECAP",
      question:
        "Inside the RECAP update argmax_π E[exp(β * A(s, a)) * log π(a | s)], why do successful arena trajectories receive exponentially larger weight?",
      options: [
        "To maximize worst-case puck overshoot past the red edge.",
        "To concentrate policy probability sharply onto high-advantage pushes while discarding failed trajectories without unstable RL gradients.",
        "To slow the control loop down from 50 Hz to 1 Hz.",
        "To double the friction mismatch Δμ every epoch."
      ],
      correctIndex: 1,
      hint: "Compare exp(β A) when advantage A is strongly positive versus strongly negative.",
      explanation:
        "Exponential advantage weighting acts like soft behavior cloning tilted strictly toward the best imagined rollouts, stabilizing offline distillation.",
      presetPatch: { pattern: "arena", frictionMu: 0.56, deltaMu: 0.0, tau: 1.0, actionOnlySkip: false, rlEpoch: 12 },
      visibleLayers: ["arena", "diagram"],
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
    }
  ],
  diveDeeper: [
    {
      id: "dd-reactive-vs-mpc",
      title: "Reactive Limits vs Predictive World Models",
      category: "theory",
      markdown:
        "Direct visuomotor policies (**π₀.₅** [@pi05_2025]) excel at reactive dexterity when training friction matches test conditions, but struggle on quadratic kinetic dynamics $\\Delta x = v_0^2/(2\\mu g)$ under unseen surface shifts. **DINO-WM** [@dinowm2024] and **V-JEPA 2.1** [@vjepa21_2026] resolve this by planning over compact future latent rollouts $z_{t+1:t+H}$ via Model Predictive Control.",
      formula:
        "a^*_{t:t+H-1} = \\arg\\min_{a_{t:t+H-1}} \\left\\| f_{\\text{JEPA}}(z_t, a_{t:t+H-1}) - z_{\\text{goal}} \\right\\|_2^2",
      citations: ["pi05_2025", "dinowm2024", "vjepa21_2026"]
    },
    {
      id: "dd-unified-wam",
      title: "Unified Joint WAM Loss & Architectures",
      category: "architecture",
      markdown:
        "**Unified Video-Action Models (UVA)** [@uva2025] and **Cosmos 3** [@cosmos3_2026] unify world dynamics and policy learning in one shared transformer backbone. Training jointly on video prediction and action flow aligns internal representations with Newtonian momentum; at test time, bypassing the video head keeps action-only inference fast ($48\\,\\text{Hz}$).",
      formula:
        "\\mathcal{L}_{\\text{WAM}} = \\|\\hat{z}_{t+1:t+H} - z_{t+1:t+H}\\|^2 + \\lambda \\|\\hat{a}_{t:t+H-1} - a_{t:t+H-1}\\|^2",
      citations: ["uva2025", "cosmos3_2026"]
    },
    {
      id: "dd-imagination-arena",
      title: "Imagination Arena RL (3DGS + Newton & RECAP)",
      category: "systems",
      markdown:
        "Combining differentiable/GPU physics engines with **3D Gaussian Splatting** (**Robot3DGS** [@robot3dgs2026]) turns real-to-sim captures into scalable RL training arenas. Policies updated via advantage-weighted **RECAP** RL post-training [@compvla2026] achieve $>90\\%$ zero-shot success while running purely feed-forward at $50\\,\\text{Hz}$.",
      citations: ["robot3dgs2026", "compvla2026"]
    }
  ],
  initSim(): ArenaSimState {
    return {
      animT: 0.55,
      holdTimer: 0,
      goalX: 0.78,
      stripStart: 0.28
    };
  },
  resetSim(sim: ArenaSimState) {
    sim.animT = 0.02;
    sim.holdTimer = 0;
    sim.goalX = 0.78;
    sim.stripStart = 0.28;
  },
  stepSim(sim: ArenaSimState, dt: number) {
    if (dt <= 0) return;
    if (sim.animT < 1) {
      sim.animT = Math.min(1, sim.animT + dt * 0.45);
    } else {
      sim.holdTimer += dt;
      if (sim.holdTimer > 0.9) {
        sim.animT = 0.02;
        sim.holdTimer = 0;
      }
    }
  },
  getHud(sim: ArenaSimState, params: LabParams): HudMetric[] {
    const res = evalArena(sim, params);
    const errTone = res.fellOff || res.errorCm > 10 ? "red" : res.errorCm > 3 ? "amber" : "green";
    return [
      {
        label: "Stop Error",
        value: res.fellOff ? "FELL OFF" : res.errorCm.toFixed(1),
        unit: res.fellOff ? undefined : "cm",
        tone: errTone
      },
      { label: "Push v₀", value: res.vChosen.toFixed(2), unit: "m/s", tone: "blue" },
      { label: "Strip μ", value: res.muStrip.toFixed(2), tone: res.muStrip < 0.16 ? "blue" : "orange" },
      { label: "Success", value: `${res.successRatePct.toFixed(0)}%`, tone: res.successRatePct > 80 ? "green" : "amber" },
      { label: "Rate", value: `${res.controlHz}`, unit: "Hz", tone: "purple" }
    ];
  },
  getHandles(safe: SafeRect, state): DragHandle[] {
    const pad = safe.w < 460 || safe.h < 340 ? 8 : 16;
    const headerH = safe.h < 180 ? 22 : 34;
    const innerPad = safe.h < 180 || safe.w < 460 ? 10 : 12;
    const innerX = safe.x + pad + innerPad;
    const innerY = safe.y + pad + headerH;
    const innerW = Math.max(100, safe.w - pad * 2 - innerPad * 2);
    const innerH = Math.max(100, safe.h - pad * 2 - headerH - innerPad);

    const showDiagram = hasLayer(state, "diagram");
    const diagH = showDiagram ? innerH * 0.43 : 0;
    const arenaTop = showDiagram ? innerY + diagH + 10 : innerY;
    const arenaH = showDiagram ? innerH - diagH - 10 : innerH;
    const sidePad = innerW < 360 ? 14 : 26;
    const tableX = innerX + sidePad;
    const tableW = Math.max(80, innerW - sidePad * 2 - 12);
    const tableY = arenaTop + arenaH * 0.58;

    const toPxX = (xm: number) => tableX + xm * tableW;

    const allHandles: DragHandle[] = [
      {
        id: "strip",
        x: clamp(toPxX(state.sim.stripStart + 0.15), tableX + 32, tableX + tableW - 32),
        y: clamp(tableY + 30, arenaTop + 20, arenaTop + arenaH - 18),
        radius: 8,
        label: `Strip μ=${Number(state.params.frictionMu ?? 0.1).toFixed(2)}`
      },
      {
        id: "goal",
        x: clamp(toPxX(state.sim.goalX), tableX + 40, tableX + tableW - 14),
        y: clamp(tableY - 26, arenaTop + 22, arenaTop + arenaH - 24),
        radius: 8,
        label: "Goal Coaster"
      }
    ];
    return allHandles.filter((h) => isHandleFocused(state, h.id));
  },
  onDrag(handleId: string, ctx: PointerCtx, sim: ArenaSimState) {
    const pad = ctx.safe.w < 460 || ctx.safe.h < 340 ? 8 : 16;
    const innerPad = ctx.safe.h < 180 || ctx.safe.w < 460 ? 10 : 12;
    const innerW = Math.max(100, ctx.safe.w - pad * 2 - innerPad * 2);
    const sidePad = innerW < 360 ? 14 : 26;
    const tableW = Math.max(80, innerW - sidePad * 2 - 12);
    const dxNorm = ctx.dx / Math.max(80, tableW);

    if (handleId === "goal") {
      sim.goalX = clamp(sim.goalX + dxNorm, 0.42, 0.92);
    } else if (handleId === "strip") {
      sim.stripStart = clamp(sim.stripStart + dxNorm, 0.20, 0.48);
    }
  },
  draw(ctx: CanvasRenderingContext2D, safe: SafeRect, state) {
    const pad = safe.w < 460 || safe.h < 340 ? 8 : 16;
    const pattern = String(state.params.pattern ?? "hierarchical") as WamPattern;
    const tau = Number(state.params.tau ?? 1.0);
    const actionOnlySkip = Boolean(state.params.actionOnlySkip);
    const rlEpoch = Number(state.params.rlEpoch ?? 12);
    const res = evalArena(state.sim, state.params);
    const showDiagram = hasLayer(state, "diagram");

    const inner = drawPanelFrame(
      ctx,
      safe.x + pad,
      safe.y + pad,
      safe.w - pad * 2,
      safe.h - pad * 2,
      showDiagram
        ? "Embodied Paradigm Synthesis & Variable-Friction Puck Arena"
        : "Variable-Friction Tabletop Puck Arena (Reactive VLA)",
      showDiagram
        ? "Reactive VLA vs V-JEPA MPC vs Unified WAM vs RL Arena"
        : "Nominal Table μ = 0.28 · Variable Strip μ",
      PALETTE.blue
    );

    const innerBounds = { x: inner.x + 2, y: inner.y + 2, w: Math.max(60, inner.w - 4), h: Math.max(60, inner.h - 4) };

    // =========================================================================
    // TOP 43%: Dynamic Architecture Wiring Diagram (revealed in Step 2+)
    // =========================================================================
    const diagH = showDiagram ? inner.h * 0.43 : 0;
    if (showDiagram) {
      drawRoundedBox(ctx, inner.x, inner.y, inner.w, diagH, 12, {
        fill: "#f8fafc",
        stroke: PALETTE.line,
        lineWidth: 1.2
      });

      const twoByTwo = inner.w < 480;
      const cy = inner.y + diagH * 0.56;
      const boxW = twoByTwo
        ? Math.max(78, (inner.w - 36) / 2)
        : Math.min(138, (inner.w - 90) / 4);
      const boxH = twoByTwo
        ? Math.min(40, Math.max(26, (diagH - 38) / 2.2))
        : Math.min(54, diagH * 0.52);

      const drawNode = (
        cx: number,
        ny: number,
        title: string,
        sub: string,
        color: string,
        dashed = false,
        alpha = 1,
        customW = boxW
      ) => {
        ctx.save();
        ctx.globalAlpha = alpha;
        drawRoundedBox(ctx, cx - customW * 0.5, ny - boxH * 0.5, customW, boxH, 9, {
          fill: PALETTE.white,
          stroke: color,
          lineWidth: 1.8,
          dash: dashed ? [4, 3] : undefined,
          shadow: true
        });
        const maxTw = Math.max(46, customW - 10);
        ctx.font = twoByTwo ? '700 9px Inter, ui-sans-serif, sans-serif' : '700 10.5px Inter, ui-sans-serif, sans-serif';
        ctx.fillStyle = color;
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillText(title, cx, ny - (twoByTwo ? 6 : 8), maxTw);
        ctx.font = twoByTwo ? '500 8px ui-monospace, monospace' : '500 9.5px ui-monospace, monospace';
        ctx.fillStyle = PALETTE.sub;
        ctx.fillText(sub, cx, ny + (twoByTwo ? 7 : 9), maxTw);
        ctx.restore();
      };

      const fourGrid = () => {
        const yTop = inner.y + 26 + boxH * 0.5;
        const yBot = Math.min(inner.y + diagH - boxH * 0.5 - 6, yTop + boxH + 10);
        const xL = inner.x + 12 + boxW * 0.5;
        const xR = inner.x + inner.w - 12 - boxW * 0.5;
        return [
          { x: xL, y: yTop },
          { x: xR, y: yTop },
          { x: xL, y: yBot },
          { x: xR, y: yBot }
        ];
      };
      const connect4 = (pts: { x: number; y: number }[], colors: [string, string, string]) => {
        if (twoByTwo) {
          drawArrow(ctx, pts[0].x + boxW * 0.5 + 2, pts[0].y, pts[1].x - boxW * 0.5 - 2, pts[1].y, { color: colors[0] });
          drawArrow(ctx, pts[1].x, pts[1].y + boxH * 0.5 + 2, pts[2].x, pts[2].y - boxH * 0.5 - 2, { color: colors[1] });
          drawArrow(ctx, pts[2].x + boxW * 0.5 + 2, pts[2].y, pts[3].x - boxW * 0.5 - 2, pts[3].y, { color: colors[2] });
        } else {
          drawArrow(ctx, pts[0].x + boxW * 0.5 + 2, pts[0].y, pts[1].x - boxW * 0.5 - 2, pts[1].y, { color: colors[0] });
          drawArrow(ctx, pts[1].x + boxW * 0.5 + 2, pts[1].y, pts[2].x - boxW * 0.5 - 2, pts[2].y, { color: colors[1] });
          drawArrow(ctx, pts[2].x + boxW * 0.5 + 2, pts[2].y, pts[3].x - boxW * 0.5 - 2, pts[3].y, { color: colors[2] });
        }
      };

      if (pattern === "reactive") {
        const rBoxW = twoByTwo ? Math.max(66, (inner.w - 40) / 3) : boxW;
        const x1 = inner.x + inner.w * 0.19;
        const x2 = inner.x + inner.w * 0.50;
        const x3 = inner.x + inner.w * 0.81;
        drawNode(x1, cy, "Obs (Iₜ, T)", "RGB + task", PALETTE.slate, false, 1, rBoxW);
        drawNode(x2, cy, "Reactive VLA", "Blind to μ", PALETTE.red, false, 1, rBoxW);
        drawNode(x3, cy, "Motor Push", `v₀=${res.vChosen.toFixed(2)}`, PALETTE.orange, false, 1, rBoxW);
        drawArrow(ctx, x1 + rBoxW * 0.5 + 2, cy, x2 - rBoxW * 0.5 - 2, cy, { color: PALETTE.ink });
        drawArrow(ctx, x2 + rBoxW * 0.5 + 2, cy, x3 - rBoxW * 0.5 - 2, cy, { color: PALETTE.red });
        drawBadge(ctx, "No Physics Rollout!", twoByTwo ? inner.cx : x2, inner.y + 14, PALETTE.red, {
          bounds: innerBounds
        });
      } else if (pattern === "hierarchical") {
        const pts = twoByTwo
          ? fourGrid()
          : [0.15, 0.40, 0.65, 0.87].map((f) => ({ x: inner.x + inner.w * f, y: cy }));
        drawNode(pts[0].x, pts[0].y, "System-2 VLM", "Parses goal (Iₜ, T)", PALETTE.purple);
        drawNode(pts[1].x, pts[1].y, "V-JEPA 2.1 MPC", `7 rollouts (μ̂=${res.muStripHat.toFixed(2)})`, PALETTE.green);
        drawNode(pts[2].x, pts[2].y, "Flow Policy π₀", "Impedance / push chunk", PALETTE.blue);
        drawNode(pts[3].x, pts[3].y, "MPC v*", `${res.vChosen.toFixed(2)} m/s`, PALETTE.ink);
        connect4(pts, [PALETTE.purple, PALETTE.green, PALETTE.blue]);
        if (!twoByTwo) {
          drawPillLabel(ctx, `zₜ₊₁:ₕ MPC Pruning`, (pts[1].x + pts[2].x) * 0.5, cy - boxH * 0.5 - 12, {
            color: PALETTE.green,
            bounds: innerBounds
          });
        }
        drawBadge(
          ctx,
          twoByTwo
            ? `P1 · Shooting MPC (Δμ=${(res.muStripHat - res.muStrip).toFixed(2)})`
            : `Pattern 1 · Hierarchical Shooting MPC (Δμ=${(res.muStripHat - res.muStrip).toFixed(2)})`,
          inner.cx,
          inner.y + 14,
          PALETTE.green,
          { bounds: innerBounds }
        );
      } else if (pattern === "unified") {
        if (twoByTwo) {
          const pts = fourGrid();
          drawNode(pts[0].x, pts[0].y, "Joint Inputs", "I_t, T, q_t, τ", PALETTE.slate);
          drawNode(pts[1].x, pts[1].y, "Future Video ẑ", actionOnlySkip ? "BYPASSED (48Hz)" : `L_z (τ=${tau.toFixed(2)})`, PALETTE.purple, actionOnlySkip, actionOnlySkip ? 0.35 : 1);
          drawNode(pts[2].x, pts[2].y, "Unified WAM DiT", "UVA / Cosmos 3", PALETTE.blue);
          drawNode(pts[3].x, pts[3].y, "Action Chunk â", `v₀=${res.vChosen.toFixed(2)} m/s`, PALETTE.orange);
          drawArrow(ctx, pts[0].x, pts[0].y + boxH * 0.5 + 2, pts[2].x, pts[2].y - boxH * 0.5 - 2, { color: PALETTE.ink });
          drawArrow(ctx, pts[2].x + boxW * 0.5 + 2, pts[2].y - 6, pts[1].x - boxW * 0.5 - 2, pts[1].y + 6, {
            color: PALETTE.purple,
            alpha: actionOnlySkip ? 0.25 : 1,
            dash: actionOnlySkip ? [4, 3] : undefined
          });
          drawArrow(ctx, pts[2].x + boxW * 0.5 + 2, pts[2].y, pts[3].x - boxW * 0.5 - 2, pts[3].y, { color: PALETTE.orange });
        } else {
          const x1 = inner.x + inner.w * 0.19;
          const x2 = inner.x + inner.w * 0.50;
          const x3 = inner.x + inner.w * 0.81;
          drawNode(x1, cy, "Joint Inputs", "I_t, T, q_t, noise τ", PALETTE.slate);
          drawNode(x2, cy, "Unified WAM DiT", "UVA / Cosmos 3", PALETTE.blue);
          drawNode(
            x3,
            cy - boxH * 0.45,
            "Future Video ẑ",
            actionOnlySkip ? "BYPASSED (48 Hz)" : `L_z (τ=${tau.toFixed(2)})`,
            PALETTE.purple,
            actionOnlySkip,
            actionOnlySkip ? 0.35 : 1
          );
          drawNode(x3, cy + boxH * 0.45, "Action Chunk â", `v₀ = ${res.vChosen.toFixed(2)} m/s`, PALETTE.orange);
          drawArrow(ctx, x1 + boxW * 0.5 + 4, cy, x2 - boxW * 0.5 - 4, cy, { color: PALETTE.ink });
          drawArrow(ctx, x2 + boxW * 0.5 + 4, cy - 8, x3 - boxW * 0.5 - 4, cy - boxH * 0.45, {
            color: PALETTE.purple,
            alpha: actionOnlySkip ? 0.25 : 1,
            dash: actionOnlySkip ? [4, 3] : undefined
          });
          drawArrow(ctx, x2 + boxW * 0.5 + 4, cy + 8, x3 - boxW * 0.5 - 4, cy + boxH * 0.45, {
            color: PALETTE.orange
          });
        }
        drawBadge(
          ctx,
          twoByTwo
            ? `P2 · Unified WAM (${res.controlHz} Hz)`
            : `Pattern 2 · L_WAM = ||ẑ-z||² + λ||â-a||² (${res.controlHz} Hz)`,
          inner.cx,
          inner.y + 14,
          PALETTE.blue,
          { bounds: innerBounds }
        );
      } else {
        const pts = twoByTwo
          ? fourGrid()
          : [0.16, 0.42, 0.67, 0.88].map((f) => ({ x: inner.x + inner.w * f, y: cy }));
        drawNode(pts[0].x, pts[0].y, "3DGS + Newton", "Sim Arena Rollouts", PALETTE.green);
        drawNode(pts[1].x, pts[1].y, "RECAP Advantage", `Epoch ${rlEpoch}/20 · A(s,a)`, PALETTE.purple);
        drawNode(pts[2].x, pts[2].y, "Distilled VLA", "50 Hz Student Policy", PALETTE.blue);
        drawNode(pts[3].x, pts[3].y, "Success Rate", `${res.successRatePct.toFixed(0)}%`, PALETTE.ink);
        connect4(pts, [PALETTE.green, PALETTE.purple, PALETTE.blue]);
        drawBadge(ctx, twoByTwo ? "P3 · Offline RL Arena" : "Pattern 3 · World Models as Offline RL Arenas", inner.cx, inner.y + 14, PALETTE.purple, {
          bounds: innerBounds
        });
      }
    }

    // =========================================================================
    // BOTTOM 57% (or 100% in Step 1): Variable-Friction Tabletop Puck Arena
    // =========================================================================
    const arenaTop = showDiagram ? inner.y + diagH + 10 : inner.y;
    const arenaH = showDiagram ? inner.h - diagH - 10 : inner.h;
    drawRoundedBox(ctx, inner.x, arenaTop, inner.w, arenaH, 12, {
      fill: "#ffffff",
      stroke: PALETTE.line,
      lineWidth: 1.2
    });

    const sidePad = inner.w < 360 ? 14 : 26;
    const tableX = inner.x + sidePad;
    const tableW = Math.max(80, inner.w - sidePad * 2 - 12);
    const tableY = arenaTop + arenaH * 0.58;
    const toPxX = (xm: number) => tableX + xm * tableW;

    // Tabletop surface [0 .. 1.0 m]
    drawRoundedBox(ctx, tableX, tableY, tableW, 18, 4, {
      fill: "#f1f5f9",
      stroke: PALETTE.ink,
      lineWidth: 1.8
    });

    // Variable-friction strip [stripStart .. stripEnd]
    const sX = toPxX(res.stripStart);
    const sW = toPxX(res.stripEnd) - sX;
    const stripColor =
      res.muStrip < 0.16
        ? "rgba(42, 120, 214, 0.28)"
        : res.muStrip > 0.42
        ? "rgba(235, 104, 52, 0.28)"
        : "rgba(148, 163, 184, 0.25)";
    const stripStroke =
      res.muStrip < 0.16 ? PALETTE.blue : res.muStrip > 0.42 ? PALETTE.orange : PALETTE.sub;
    drawRoundedBox(ctx, sX, tableY + 1, sW, 16, 3, {
      fill: stripColor,
      stroke: stripStroke,
      lineWidth: 1.4
    });

    // Table edge falloff marker at x = 1.0
    const edgeX = toPxX(1.0);
    ctx.save();
    ctx.beginPath();
    ctx.moveTo(edgeX, tableY - 22);
    ctx.lineTo(edgeX, tableY + 38);
    ctx.strokeStyle = PALETTE.red;
    ctx.setLineDash([4, 3]);
    ctx.lineWidth = 1.4;
    ctx.stroke();
    ctx.font = '600 9px ui-monospace, monospace';
    ctx.fillStyle = PALETTE.red;
    ctx.textAlign = "right";
    ctx.fillText("Edge (x=1.0m)", edgeX - 4, tableY - 28);
    ctx.restore();

    // Goal "Blue Coaster" zone
    const goalPx = toPxX(res.goalX);
    drawRoundedBox(ctx, goalPx - 18, tableY - 6, 36, 7, 3, {
      fill: "rgba(42, 120, 214, 0.22)",
      stroke: PALETTE.blue,
      lineWidth: 1.8
    });

    // Candidate ghost pucks (Pattern 1) or Joint Denoising ghosts (Pattern 2), strictly clamped inside panel bounds
    const maxRolloutPx = Math.min(tableX + tableW + 8, inner.x + inner.w - 10);
    if (pattern === "hierarchical") {
      res.candidates.forEach((cand) => {
        const cx = clamp(toPxX(cand.xStop), tableX + 8, maxRolloutPx);
        ctx.save();
        ctx.beginPath();
        ctx.arc(cx, tableY - 9, 6.5, 0, Math.PI * 2);
        ctx.fillStyle = cand.selected
          ? "rgba(27, 175, 122, 0.25)"
          : cand.fellOff
          ? "rgba(227, 73, 72, 0.16)"
          : "rgba(148, 163, 184, 0.18)";
        ctx.fill();
        ctx.strokeStyle = cand.selected ? PALETTE.green : cand.fellOff ? PALETTE.red : PALETTE.mute;
        ctx.setLineDash(cand.selected ? [] : [2, 2]);
        ctx.lineWidth = 1.5;
        ctx.stroke();
        ctx.restore();
      });
    } else if (res.ghostFutureX.length > 0) {
      res.ghostFutureX.forEach((gx, idx) => {
        if (idx % 2 !== 0) return;
        const cx = clamp(toPxX(gx), tableX + 8, maxRolloutPx);
        ctx.save();
        ctx.beginPath();
        ctx.arc(cx, tableY - 9, 5.5, 0, Math.PI * 2);
        ctx.fillStyle = "rgba(98, 80, 214, 0.14)";
        ctx.fill();
        ctx.strokeStyle = PALETTE.purple;
        ctx.setLineDash([2, 2]);
        ctx.lineWidth = 1.2;
        ctx.stroke();
        ctx.restore();
      });
    }

    // Animated active sliding puck (clamped inside inner bounds)
    const prog = state.sim.animT;
    const traj = res.trajectoryX;
    const tIdx = Math.min(traj.length - 1, Math.floor(prog * (traj.length - 1)));
    const tFrac = prog * (traj.length - 1) - tIdx;
    const curXm =
      tIdx < traj.length - 1
        ? traj[tIdx] + (traj[tIdx + 1] - traj[tIdx]) * tFrac
        : traj[traj.length - 1];
    const fellNow = curXm > 1.0;
    const puckX = clamp(toPxX(curXm), tableX + 10, maxRolloutPx);
    const puckY = clamp(fellNow ? tableY - 10 + (curXm - 1.0) * Math.min(120, arenaH * 0.45) : tableY - 10, arenaTop + 28, arenaTop + arenaH - 12);

    // Launch impulse arrow at x0 (projection length constrained inside safe.w * 0.45)
    const impulseLen = Math.min(clamp(res.vChosen * 22, 14, 56), safe.w * 0.45, tableW * 0.25);
    drawArrow(
      ctx,
      toPxX(res.x0) - 12,
      tableY - 10,
      toPxX(res.x0) + impulseLen,
      tableY - 10,
      { color: PALETTE.orange, lineWidth: 2.2, headLen: 7 }
    );

    // Puck disk
    ctx.save();
    drawRoundedBox(ctx, puckX - 12, puckY - 7, 24, 14, 5, {
      fill: res.fellOff && prog > 0.7 ? "#fee2e2" : "#ffffff",
      stroke: res.fellOff ? PALETTE.red : res.errorCm < 3 ? PALETTE.green : PALETTE.ink,
      lineWidth: 2.2,
      shadow: true
    });
    ctx.restore();

    // Summary badge at top-left of Arena (bounded inside inner)
    drawPillLabel(
      ctx,
      res.fellOff
        ? `OVERSHOT! (x=${res.xStop.toFixed(2)}m)`
        : `x_stop=${res.xStop.toFixed(2)}m · Err=${res.errorCm.toFixed(1)}cm`,
      inner.x + 10,
      arenaTop + 16,
      {
        align: "left",
        color: res.fellOff || res.errorCm > 10 ? PALETTE.red : PALETTE.green,
        border: res.fellOff || res.errorCm > 10 ? PALETTE.red : `${PALETTE.green}66`,
        bg: res.fellOff ? "#fef2f2" : "#ffffff",
        font: '600 9.5px ui-monospace, SFMono-Regular, Menlo, monospace',
        bounds: innerBounds
      }
    );

    // Drag Handles
    const handles = this.getHandles!(safe, state);
    for (const h of handles) {
      drawDragHandle(ctx, h, {
        hovered: state.hoveredHandle === h.id,
        active: state.activeHandle === h.id,
        accent: h.id === "goal" ? PALETTE.blue : stripStroke,
        labelOffsetY: h.id === "strip" ? 20 : -18,
        bounds: innerBounds
      });
    }
  }
};
