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
      id: "intro-0-overview",
      kicker: "Big Picture",
      title: "Overview: VLA + World Models",
      body: "Slide a drink coaster across a smooth wooden bar and your hand quickly learns how surface grip sets where it stops. In this lab, you will explore why a reactive robot policy overshoots hidden ice, and compare three world-model paradigms that let robots predict, imagine, and adapt to changing tabletop friction. You will see how planning in latent space beats pure reaction when unseen physics shift.",
      callout: "Four embodied paradigms on a variable-friction tabletop: reactive VLA, latent V-JEPA MPC, unified UVA/Cosmos WAM, and RL arenas.",
      camera: { scale: 1.01 }
    },
    {
      id: "intro-1-tabletop-physics",
      kicker: "Tabletop Sliding Physics",
      title: "Why Stopping Distance Explodes on Hidden Ice",
      body: "On screen right now is a top-down shuffleboard table where a robot pusher launches an orange puck at speed $v_0$ across a colored friction strip toward a blue target coaster. We measure surface grip with the dimensionless **kinetic friction coefficient** $\\mu$: rough felt sits near `0.56`, dry wood near `0.28`, and slick ice near `0.08`.\n\nSimple energy accounting predicts exactly where the puck stops. Its starting kinetic energy $\\frac{1}{2} m v_0^2$ is drained away by friction braking work $\\mu m g \\Delta x$, where $g = 9.81\\,\\text{m/s}^2$ is gravity. Setting those equal gives stopping distance $\\Delta x = v_0^2 / (2\\mu g)$. Quick gut check: cutting friction $\\mu$ to one-third triples stopping distance, and doubling launch speed $v_0$ quadruples it. Next, we see why a purely reactive policy fails when surface grip changes unexpectedly.",
      callout:
        "Work-energy balance gives stopping distance Δx = v₀² / (2μg), so cutting friction to one-third triples slide distance.",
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
      body: "Slide 1 showed the puck stopping cleanly on dry wood ($\\mu = 0.28$). Now watch the exact same **reactive policy** after the middle strip turns into slick blue ice ($\\mu_{\\text{true}} = 0.08$). A reactive policy maps one camera frame directly to a memorized push speed $v_{\\text{nom}}$, without ever simulating what happens after the puck leaves the gripper.\n\nBecause this policy was trained on dry wood ($\\mu_{\\text{nom}} = 0.28$), it commands the exact same dry-wood impulse on ice. With less than one-third the braking resistance, kinetic energy outlasts the entire strip, shooting the puck past the blue coaster and straight off the red table edge. That overshoot is a **policy artifact** of blind single-step mapping rather than faulty motors. To handle shifting physics, a robot needs an internal **world model** that predicts future outcomes before acting, starting with Pattern 1 next.",
      callout:
        "Without forward physics simulation, a reactive policy repeats its nominal push and shoots straight off icy surfaces.",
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
      body: "Slide 2 showed why a blind reactive push fails on ice. **Pattern 1** (`V-JEPA 2.1` and `DINO-WM`, drawn in the top architecture diagram) splits the job into two clear roles. A slower, deliberate **System-2 VLM** reads the camera scene and target location, then hands the goal to a forward-looking planner called **Model Predictive Control (MPC)**.\n\nBefore touching the real puck, **Shooting MPC** tries out seven candidate push speeds inside a learned latent world model. Look at the dashed **ghost rings** plotted along the table: each ring marks where the world model expects a candidate speed to stop. The solid green ring highlights the winning push closest to the blue coaster. By rehearsing in imagination first, the robot softens its push on ice and lands dead center. Next, we see what happens when the world model's physics estimate is slightly off.",
      callout:
        "Shooting MPC evaluates multiple candidate pushes inside a learned world model first so the puck lands cleanly on ice.",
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
      title: "How World-Model Mismatch Leaks Into Real Error",
      body: "Slide 3 landed on target because the world model knew the exact friction of the icy strip. In real deployments, learned world models are never perfect. Their internal friction estimate $\\hat{\\mu}$ can drift from true table friction $\\mu_{\\text{true}}$ by a systematic **model bias** $\\Delta\\mu = \\hat{\\mu} - \\mu_{\\text{true}}$.\n\nLook at the tabletop now with bias $\\Delta\\mu = +0.12$: the world model imagines a grippier surface than the real ice underneath. Quick gut check: when $\\Delta\\mu = 0$, imagined ghost rings match real stops; when $\\Delta\\mu > 0$, every dashed ghost ring sits artificially short of where that push will truly travel. Even though Shooting MPC picks the exact green winner inside its imagination, that push carries too much speed in reality and slides past the blue coaster. This **sim-to-real model bias** is an estimator artifact showing that online planning is only as accurate as its physics predictor. Next, we merge world modeling and action generation into one shared backbone.",
      callout:
        "Online MPC accuracy is strictly bounded by how closely the learned world model's physics matches reality.",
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
      body: "Slide 4 ran a separate world model and shooting planner online, which adds rollout latency on every control tick. **Pattern 2: Unified World-Action Models (WAM)** (`UVA` and `Cosmos 3`, shown in the top diagram) merges both jobs inside one shared **Diffusion Transformer (DiT)**. During training, the backbone learns to denoise future video latents $\\hat{z}$ and motor chunks $\\hat{a}$ together along flow time $\\tau \\in [0, 1]$ using the combined loss $\\mathcal{L}_{\\text{WAM}} = \\|\\hat{z} - z\\|^2 + \\lambda\\|\\hat{a} - a\\|^2$, where $\\lambda$ balances action accuracy against video prediction.\n\nWhy is joint co-training so effective? Predicting future video forces the shared transformer weights to internalize Newtonian momentum and friction braking. Once that physical intuition is baked into the shared layers, deployment can enable **Action-Only Skip**, turning off the heavy video decoder branch. Control speed jumps from `12 Hz` to `48 Hz` while keeping accurate puck landings intact. Next, we see Pattern 3 move all imagination completely offline.",
      callout:
        "Joint video-action training embeds physics intuition inside shared transformer weights even when video decoding is bypassed at test time.",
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
      body: "Slide 5 sped up online WAM inference to `48 Hz`, yet it still runs iterative denoising during live control. **Pattern 3** moves all physics imagination completely offline before the robot ever starts moving. Engineers reconstruct the real tabletop inside a fast **3D Gaussian Splatting (3DGS)** physics arena and simulate thousands of practice pushes across icy, wooden, and sticky felt strips.\n\nEach simulated push is scored by its **advantage** $A(s, a)$, measuring how much closer it landed than an average try. Training then weights each push by $\\exp(\\beta A)$, where sharpness $\\beta$ focuses updates tightly on winning pushes. Quick gut check: when $A = 0$, the weight is `1`; strong positive advantage gets amplified exponentially while bad misses fade out. **Policy distillation** copies those winning habits into a fast **feed-forward** `50 Hz` student policy that runs in one pass with zero online search delay. Next, you will benchmark all four paradigms yourself.",
      callout:
        "Offline RL distillation pays simulation cost once during training so deployment runs purely feed-forward at 50 Hz.",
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
      body: "Let us begin our four-paradigm benchmark with the simplest baseline: a purely **reactive VLA** mapping a single camera image straight to a nominal dry-wood push speed $v_{\\text{nom}}$ without forward rollouts. On screen right now, the middle strip is dry wood ($\\mu = 0.28$), so the orange puck glides cleanly onto the blue coaster with near-zero stopping error.\n\nA teammate sees that exact landing and conjectures that because the camera clearly observes the blue coaster's position, the reactive policy will stay safely on the table even under large shifts in surface grip. Test that conjecture using the strip friction control to see if you can find a surface regime where the reactive push overshoots completely off the table edge.",
      tryPrompt:
        "Falsify the teammate's safety claim by finding a surface-friction regime where the reactive VLA's memorized push carries the puck completely off the table edge.",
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
        prompt: "Falsify the reactive policy's robustness by finding a surface-friction regime where the memorized push overshoots past the table edge.",
        hint: "In work-energy stopping distance $\\Delta x = v_0^2 / (2\\mu g)$, when launch speed $v_0$ stays fixed at the dry-wood value, how does changing strip friction $\\mu$ affect stopping distance?",
        check: (sim, params) => {
          const mu = Number(params.frictionMu ?? 0.28);
          const res = evalArena(sim, params);
          return mu <= 0.12 && res.fellOff;
        },
        progressText: (sim, params) => {
          const mu = Number(params.frictionMu ?? 0.28);
          const res = evalArena(sim, params);
          return `Strip μ = ${mu.toFixed(2)} · ${res.fellOff ? "OVERSHOT EDGE ✓" : `Error ${res.errorCm.toFixed(1)} cm`}`;
        },
        insight:
          "Without forward physics simulation, a reactive policy assumes nominal friction everywhere and overshoots icy patches."
      },
      whyExplanation:
        "You just refuted single-frame reactive robustness under physical parameter shift. Dropping strip friction $\\mu$ slashed braking work $\\mu m g \\Delta x$, yet the reactive network repeated its memorized dry-wood speed $v_{\\text{nom}}$ and overshot the edge by factor $\\mu_{\\text{nom}}/\\mu_{\\text{true}}$. The tradeoff is clear: single-frame mapping is fast (`50 Hz`) but blind to unobserved dynamics shifts without a predictive world model.",
      takeaway:
        "Reactive policies cannot anticipate unseen friction shifts because they never simulate forward stopping dynamics.",
      formalization: {
        label: "Work-Energy Stopping Distance",
        formula: "\\Delta x = \\frac{v_0^2}{2\\mu g}, \\qquad v_{\\text{reactive}} = \\sqrt{2\\mu_{\\text{nom}} g\\,(x_{\\text{goal}} - x_0)}",
        note: "When true strip friction drops below $\\mu_{\\text{nom}} = 0.28$, kinetic energy $\\frac{1}{2}v_{\\text{reactive}}^2$ outlasts the strip and carries the puck past $x = 1.0\\,\\text{m}$.",
        citations: ["pi05_2025"]
      }
    },
    {
      id: "pattern1-mpc",
      title: "Pattern 1: V-JEPA Shooting MPC & Mismatch",
      bridgePages: [
        {
          id: "bridge-reactive-to-mpc",
          kicker: "Concept Bridge",
          title: "Adding Mental Physics Rollouts Before Executing a Push",
          body: "Step 1 showed why blind one-shot commands fail when surface grip drops. **Pattern 1** couples a **System-2 VLM** with a latent world model (`V-JEPA 2.1` or `DINO-WM`). Before touching the puck, **Shooting MPC** simulates seven candidate push speeds and plots dashed **ghost rings** at each predicted stopping spot, choosing the green winner closest to the blue coaster.\n\nNotice the estimator assumption underneath: the planner trusts its internal friction estimate $\\hat{\\mu} = \\mu_{\\text{true}} + \\Delta\\mu$. Next, test whether exact optimization inside a learned world model protects against dynamics bias.",
          callout:
            "Shooting MPC conquers ice when its world model matches reality, yet any bias Δμ tests the boundary of model-based planning.",
          presetPatch: { pattern: "hierarchical", frictionMu: 0.08, deltaMu: 0.0, tau: 1.0, actionOnlySkip: false, rlEpoch: 12 },
          visibleLayers: ["arena", "diagram"],
          focusHandles: [],
          hudIndices: [0, 1],
          autoPlay: false,
          camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
        }
      ],
      body: "On screen right now, Pattern 1's latent world model knows the exact icy friction ($\\Delta\\mu = 0$), so the green winning ghost ring lands the puck dead center on the blue coaster. The seven dashed ghost rings show where the planner predicts each candidate speed will stop under its internal estimate $\\hat{\\mu} = \\mu_{\\text{true}} + \\Delta\\mu$.\n\nA student watches that exact icy landing and claims that because Shooting MPC solves an exact optimization over candidate velocities, real-world stopping error stays negligible even when the world model's friction estimate drifts from true table physics. Test that claim on ice by finding a mismatch regime where real stopping error exceeds `4 cm`, then complete the Concept Check.",
      tryPrompt:
        "Falsify the student's model-independence claim by exposing a world-model mismatch regime on ice where real stopping error climbs past `4 cm`, then answer the Concept Check.",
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
        prompt: "Falsify model-error immunity by reaching a friction-bias regime on ice where real stopping error exceeds `4 cm`.",
        hint: "Because relative stopping error scales as $\\Delta\\mu / \\mu_{\\text{true}}$, how far must the model's friction estimate $\\hat{\\mu}$ depart from real ice for imagined ghost rings and real stops to diverge sharply?",
        check: (sim, params) => {
          const dMu = Math.abs(Number(params.deltaMu ?? 0));
          const res = evalArena(sim, params);
          return dMu >= 0.115 && res.errorCm > 4.0;
        },
        progressText: (sim, params) => {
          const dMu = Number(params.deltaMu ?? 0);
          const res = evalArena(sim, params);
          return `Bias Δμ = ${dMu >= 0 ? "+" : ""}${dMu.toFixed(2)} · Stop Err = ${res.errorCm.toFixed(1)} cm`;
        },
        insight:
          "Model-predictive control inherits any bias in its learned world model, so accurate friction estimation is essential."
      },
      whyExplanation:
        "You just refuted model-error immunity in online planning: exact optimization inside a biased predictor produces exact misses in reality. Because relative landing error equals $\\Delta\\mu / \\mu_{\\text{true}}$, even a small `0.12` error on slick `0.08` ice warps the winning impulse severely. On multi-step tasks, closed-loop online system identification can update $\\hat{\\mu}$, whereas one-shot ballistic pushes require accurate prior calibration.",
      microCheck: {
        question:
          "During a tabletop shuffleboard rollout across uniform friction $\\mu$, a planner doubles the puck's initial push speed $v_0$. According to work-energy balance $\\Delta x = v_0^2 / (2\\mu g)$, how does the stopping distance change?",
        options: [
          "It quadruples ($4\\times$), because initial kinetic energy scales quadratically with $v_0^2$ while braking force stays constant.",
          "It doubles ($2\\times$), because momentum and stopping distance always scale linearly with speed.",
          "It stays unchanged whenever the strip friction stays above `0.10`.",
          "It drops by half, because higher speed multiplies kinetic friction force fourfold."
        ],
        correctIndex: 0,
        hint: "When you replace $v_0$ with $2 v_0$ in $\\frac{1}{2} m v_0^2 = \\mu m g \\Delta x$, by what factor does kinetic energy multiply while braking force $\\mu m g$ stays constant?",
        explanation:
          "Because dry kinetic friction $\\mu m g$ is independent of speed, doubling $v_0$ multiplies kinetic energy $\\frac{1}{2} m v_0^2$ by $4\\times$, requiring $4\\times$ more sliding distance $\\Delta x$ to drain all motion to zero."
      },
      takeaway:
        "Latent shooting MPC finds accurate impulses on ice via rollouts, but its accuracy remains bounded by world-model mismatch Δμ.",
      formalization: {
        label: "Latent World-Model Shooting MPC",
        formula: "a^*_{t:t+H-1} = \\arg\\min_{a} \\left\\| f_{\\text{JEPA}}(z_t, a; \\hat{\\mu}) - z_{\\text{goal}} \\right\\|_2^2, \\qquad \\hat{\\mu} = \\mu_{\\text{true}} + \\Delta\\mu",
        note: "DINO-WM and V-JEPA 2.1 optimize candidate trajectories in latent space; nonzero friction mismatch $\\Delta\\mu$ introduces systematic real-world execution error.",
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
          body: "Step 2 ran a separate latent world model and shooting optimizer online, adding rollout latency on every cycle. **Pattern 2** (`UVA` and `Cosmos 3`) fuses world prediction and action generation inside one shared **Diffusion Transformer (DiT)** trained over flow time $\\tau \\in [0, 1]$ via $\\mathcal{L}_{\\text{WAM}} = \\|\\hat{z} - z\\|^2 + \\lambda\\|\\hat{a} - a\\|^2$.\n\nSupervising both future video latents $\\hat{z}$ and action chunks $\\hat{a}$ through shared internal weights embeds Newtonian momentum directly inside the backbone. Next, test whether a unified WAM is permanently stuck at slow video-generation frame rates during live control.",
          callout:
            "Co-training video and action heads aligns shared transformer weights with physics, opening a fast deployment option.",
          presetPatch: { pattern: "unified", frictionMu: 0.14, deltaMu: 0.0, tau: 0.75, actionOnlySkip: false, rlEpoch: 12 },
          visibleLayers: ["arena", "diagram"],
          focusHandles: [],
          hudIndices: [3, 4],
          autoPlay: false,
          camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
        }
      ],
      body: "On screen right now, the unified WAM jointly denoises future video latents and puck actions, holding loop speed down at `12 Hz` while flow time starts partway through ($\\tau = 0.65$) with visible spread across predicted stops.\n\nA systems engineer argues that because future video tokens taught this transformer how friction brakes the puck, any deployment mode that runs faster than `20 Hz` must drop video decoding and immediately lose its physical stopping accuracy. Test that claim on screen by reaching high-frequency real-time deployment (`>= 48 Hz`) while checking how flow refinement $\\tau$ affects landing precision.",
      tryPrompt:
        "Falsify the engineer's speed-versus-physics tradeoff by putting the unified WAM into high-frequency deployment (`>= 48 Hz`) while verifying accurate coaster stops.",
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
        prompt: "Reach high-frequency WAM deployment (`>= 48 Hz`) while preserving dynamics-aware puck landings.",
        hint: "Since video supervision already shaped the shared transformer weights during training, which deployment option skips the expensive video decoder branch at test time?",
        check: (sim, params) => {
          const skip = Boolean(params.actionOnlySkip);
          const res = evalArena(sim, params);
          return skip && res.controlHz >= 48;
        },
        progressText: (sim, params) => {
          const skip = Boolean(params.actionOnlySkip);
          const res = evalArena(sim, params);
          return `Video Bypass: ${skip ? "ON ✓" : "OFF"} · Rate = ${res.controlHz} Hz · τ = ${Number(params.tau ?? 0.65).toFixed(2)}`;
        },
        insight:
          "Joint video-action training aligns internal features with Newtonian physics so the action head stays accurate even when video decoding is skipped."
      },
      whyExplanation:
        "You just refuted the speed-versus-physics bottleneck via Action-Only Skip. Because dense video supervision already aligned the shared DiT layers with momentum and friction during training, dropping the token-heavy video decoder at deployment quadrupled control frequency from `12 Hz` to `48 Hz` without reverting to blind reactive error. The tradeoff is losing visual rollout interpretability during live execution.",
      takeaway:
        "Co-training video and action flow inside one transformer enables 48 Hz control when the video decoder is bypassed at test time.",
      formalization: {
        label: "Unified World-Action Co-Training Loss",
        formula: "\\mathcal{L}_{\\text{WAM}} = \\|\\hat{z}_{t+1:t+H} - z_{t+1:t+H}\\|^2 + \\lambda \\|\\hat{a}_{t:t+H-1} - a_{t:t+H-1}\\|^2",
        note: "UVA and Cosmos 3 share a single transformer backbone over visual latents and action chunks, allowing test-time video bypass for $4\\times$ higher control frequency.",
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
          body: "Step 3 sped up a unified WAM to `48 Hz`, yet it still runs iterative denoising during live control. **Pattern 3** removes online world-model search completely by shifting physics rollouts offline into a **3D Gaussian Splatting (3DGS)** imagination arena.\n\nOffline rollouts are scored by **advantage** $A(s, a)$ and weighted exponentially by $\\exp(\\beta A)$ before distilling into a single-pass `50 Hz` **feed-forward** student. Next, test whether an offline-distilled student can conquer sticky high-friction felt ($\\mu = 0.56$) with zero runtime planning.",
          callout:
            "Advantage-weighted offline RL inside a 3DGS physics arena distills world-model awareness into a zero-rollout 50 Hz student.",
          presetPatch: { pattern: "arena", frictionMu: 0.56, deltaMu: 0.0, tau: 1.0, actionOnlySkip: false, rlEpoch: 2 },
          visibleLayers: ["arena", "diagram"],
          focusHandles: [],
          hudIndices: [0, 3, 4],
          autoPlay: false,
          camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
        }
      ],
      body: "On screen right now, the orange sticky-felt strip ($\\mu = 0.56$) stalls the early-epoch `50 Hz` student well short of the blue coaster, leaving the **Success** HUD low. Unlike online MPC, this student runs purely feed-forward with zero runtime world-model rollouts.\n\nA skeptical robotics researcher watches those early misses and claims that without online simulation at test time, a feed-forward `50 Hz` student cannot exceed `85%` reliability on high-friction felt. Test whether offline advantage-weighted arena distillation falsifies their claim.",
      tryPrompt:
        "Falsify the online-planning requirement on sticky felt by training the offline `3DGS` arena student until zero-rollout `50 Hz` success reaches at least `85%`.",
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
        prompt: "Reach a high-reliability (`>= 85%` success) feed-forward `50 Hz` student on sticky felt through offline arena distillation.",
        hint: "In $\\arg\\max_\\pi \\mathbb{E}[\\exp(\\beta A)\\log\\pi(a\\mid s)]$, how does running more offline RECAP arena epochs concentrate the student's push distribution onto winning landings?",
        check: (sim, params) => {
          const ep = Number(params.rlEpoch ?? 2);
          const res = evalArena(sim, params);
          return ep >= 12 && res.successRatePct >= 85;
        },
        progressText: (sim, params) => {
          const ep = Number(params.rlEpoch ?? 2);
          const res = evalArena(sim, params);
          return `Epoch = ${ep} · Success = ${res.successRatePct.toFixed(0)}% · Err = ${res.errorCm.toFixed(1)} cm`;
        },
        insight:
          "Offline RL in 3DGS arenas pays the simulation cost once during training so deployment runs purely feed-forward at 50 Hz."
      },
      whyExplanation:
        "You just refuted the need for online rollouts on sticky felt using offline 3DGS arena distillation. Across epochs, exponential advantage weights $\\exp(\\beta A)$ amplified accurate high-impulse pushes and suppressed undershoots, baking friction awareness into a zero-search `50 Hz` student. The tradeoff is upfront simulation compute and reduced adaptability if real-world friction falls far outside the arena's training randomization.",
      takeaway:
        "Training with RECAP inside 3DGS imagination arenas distills dynamics awareness into a zero-rollout 50 Hz policy.",
      formalization: {
        label: "Advantage-Weighted RECAP Policy Update",
        formula: "\\pi_{k+1} = \\arg\\max_{\\pi} \\mathbb{E}_{\\tau \\sim \\text{3DGS}}\\!\\left[\\exp\\!\\left(\\beta\\, A^{\\pi_k}(s, a)\\right) \\log \\pi(a \\mid s)\\right]",
        note: "Robot3DGS supplies fast real-to-sim physics rollouts while RECAP weights successful trajectories exponentially to converge cleanly without online world-model overhead.",
        citations: ["robot3dgs2026", "recap2025"]
      }
    }
  ],
  masteryQuiz: [
    {
      id: "lab53-q1",
      kicker: "Concept Check",
      title: "Quantitative Overshoot of a Reactive VLA on Ice",
      question:
        "A reactive VLA trained on dry wood ($\\mu_{\\text{nom}} = 0.28$) learns the exact push velocity $v_{\\text{nom}}$ to stop a puck at distance $L_{\\text{goal}} = 0.50\\,\\text{m}$. If the table secretly turns into slick ice with $\\mu_{\\text{true}} = 0.07$ (one-fourth as rough), how far does the puck slide according to $\\Delta x = v_0^2 / (2\\mu g)$?",
      options: [
        "It stops at $0.125\\,\\text{m}$ because lower friction weakens the forward launch impulse.",
        "It slides `4x` farther ($2.00\\,\\text{m}$), shooting far past the coaster and off the table because kinetic energy stays fixed while braking drag drops by `4x`.",
        "It slides `2x` farther ($1.00\\,\\text{m}$), because stopping distance scales with $1/\\sqrt{\\mu}$.",
        "It still stops at $0.50\\,\\text{m}$ because mass $m$ cancels out of work-energy balance."
      ],
      correctIndex: 1,
      hint: "When launch speed $v_{\\text{nom}}$ stays fixed while friction drops from `0.28` to `0.07`, what is the stopping-distance ratio $\\mu_{\\text{nom}} / \\mu_{\\text{true}}$?",
      explanation:
        "Because the reactive policy repeats $v_{\\text{nom}}$ without simulating braking, cutting $\\mu$ from `0.28` to `0.07` divides braking force by `4x` and multiplies stopping distance by `4x` (from `0.50 m` to `2.00 m`).",
      presetPatch: { pattern: "reactive", frictionMu: 0.08, deltaMu: 0.0, tau: 1.0, actionOnlySkip: false, rlEpoch: 12 },
      visibleLayers: ["arena"],
      camera: { scale: 1.12, nx: 0.56, ny: 0.56 }
    },
    {
      id: "lab53-q2",
      kicker: "Concept Check",
      title: "Amplification of Model Bias on Low-Friction Ice",
      question:
        "In Pattern 1 (V-JEPA shooting MPC), true ice friction is $\\mu_{\\text{true}} = 0.08$, but the learned world model overestimates friction by $\\Delta\\mu = +0.08$ (imagining $\\hat{\\mu} = 0.16$). What is the relative stopping-distance error $(x_{\\text{actual}} - L_{\\text{goal}}) / L_{\\text{goal}}$ when the robot executes the planner's winning push?",
      options: [
        "`0%` error, because shooting MPC searches over seven velocities and cancels additive bias.",
        "`+8%` overshoot, equal directly to the raw bias $\\Delta\\mu = +0.08$.",
        "`+100%` overshoot ($2\\times$ the target distance), because the planner launches with $v^* = \\sqrt{2\\hat{\\mu}g L_{\\text{goal}}}$, giving relative error $\\Delta\\mu / \\mu_{\\text{true}} = 0.08 / 0.08 = 1.0$.",
        "`-50%` undershoot, because overestimating friction makes the planner push too gently."
      ],
      correctIndex: 2,
      hint: "Substitute $v^* = \\sqrt{2\\hat{\\mu}g L_{\\text{goal}}}$ into actual stopping distance $x_{\\text{actual}} = (v^*)^2 / (2\\mu_{\\text{true}} g)$: what ratio of $\\hat{\\mu}$ and $\\mu_{\\text{true}}$ appears?",
      explanation:
        "The planner chooses $v^*$ so its biased model stops at $L_{\\text{goal}}$, yielding $x_{\\text{actual}} = (\\hat{\\mu}/\\mu_{\\text{true}})L_{\\text{goal}}$. At $\\mu_{\\text{true}} = 0.08$ and $\\hat{\\mu} = 0.16$, the puck travels twice as far (`+100%` overshoot), showing why low-friction regimes magnify small absolute model biases.",
      presetPatch: { pattern: "hierarchical", frictionMu: 0.08, deltaMu: 0.12, tau: 1.0, actionOnlySkip: false, rlEpoch: 12 },
      visibleLayers: ["arena", "diagram"],
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
    },
    {
      id: "lab53-q3",
      kicker: "Concept Check",
      title: "Why Video Co-Training Survives Action-Only Skip",
      question:
        "A skeptical engineer argues that turning on Action-Only Skip in a Unified WAM (`UVA` / `Cosmos 3`) destroys every benefit of video pretraining because no future video frames are generated during live execution. What is the flaw in their argument?",
      options: [
        "Action-Only Skip still decodes full RGB frames on a hidden cloud server every `20 ms`.",
        "Action-Only Skip switches the transformer into offline Pattern 3 3DGS distillation.",
        "Video loss only affects the final pixel output head and never updates shared transformer layers.",
        "Joint video-action co-training sculpted the shared DiT weights via $\\nabla_\\theta(\\mathcal{L}_{\\text{video}} + \\lambda\\mathcal{L}_{\\text{action}})$ to encode momentum and friction, so skipping the token-heavy video decoder at test time keeps physics-aligned features at `4x` speed."
      ],
      correctIndex: 3,
      hint: "Which parameters do $\\mathcal{L}_{\\text{video}}$ and $\\mathcal{L}_{\\text{action}}$ share during training, and do those shared weights disappear when only the video decoder head is skipped?",
      explanation:
        "Because video prediction backpropagates dense spatiotemporal physics gradients through the shared DiT trunk during training, bypassing the heavy video head at deployment drops ~`75%` of compute while preserving the trunk's dynamics-aware representation.",
      presetPatch: { pattern: "unified", frictionMu: 0.14, deltaMu: 0.0, tau: 1.0, actionOnlySkip: true, rlEpoch: 12 },
      visibleLayers: ["arena", "diagram"],
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
    },
    {
      id: "lab53-q4",
      kicker: "Concept Check",
      title: "Runtime Speed vs Zero-Shot Re-Targeting Across Paradigms",
      question:
        "Compare Pattern 3 (offline 3DGS Arena + RECAP distillation) against Pattern 1 (online V-JEPA Shooting MPC). Which tradeoff accurately distinguishes the two paradigms in real deployment?",
      options: [
        "Pattern 3 pays rollout compute once offline to run purely feed-forward at `50 Hz`, whereas Pattern 1 pays online rollout latency each tick but can zero-shot re-target new goals or updated $\\hat{\\mu}$ without retraining.",
        "Pattern 3 requires zero offline simulation compute and automatically adapts to friction values never seen in the arena.",
        "Pattern 1 runs faster than Pattern 3 because simulating seven latent rollouts costs fewer FLOPs than one feed-forward pass.",
        "Pattern 3 eliminates all neural network weights from the onboard robot computer."
      ],
      correctIndex: 0,
      hint: "When is simulation compute paid in Pattern 1 versus Pattern 3, and which paradigm can re-optimize on the fly if a brand-new goal or friction estimate arrives?",
      explanation:
        "Pattern 3 amortizes physics search offline into a fast `50 Hz` student at the cost of retraining if the environment leaves its training distribution, whereas Pattern 1 pays runtime search latency to optimize flexibly against novel goals or updated dynamics estimates.",
      presetPatch: { pattern: "arena", frictionMu: 0.56, deltaMu: 0.0, tau: 1.0, actionOnlySkip: false, rlEpoch: 12 },
      visibleLayers: ["arena", "diagram"],
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
    },
    {
      id: "lab53-q5",
      kicker: "Concept Check",
      title: "Effect of Inverse Temperature β in Advantage-Weighted Distillation",
      question:
        "In Pattern 3's KL-regularized update $\\pi_{k+1} = \\arg\\max_\\pi \\mathbb{E}[\\exp(\\beta A(s,a))\\log\\pi(a\\mid s)]$, how does the distilled student behave at the two extremes $\\beta \\to 0$ versus excessively large $\\beta \\gg 1$?",
      options: [
        "At $\\beta \\to 0$ the policy selects only the single highest-advantage rollout, while large $\\beta$ averages every failure equally.",
        "At $\\beta \\to 0$, $\\exp(\\beta A) \\to 1$ reduces to unweighted imitation of both wins and misses; moderate $\\beta$ focuses sharply on winners, while extreme $\\beta$ overfits to a handful of lucky noisy rollouts.",
        "Increasing $\\beta$ slows the feed-forward student from `50 Hz` down to `12 Hz`.",
        "Negative advantages ($A < 0$) flip sign to negative log-likelihood weights that push probabilities below zero."
      ],
      correctIndex: 1,
      hint: "What values does $\\exp(\\beta A)$ take across a batch of mixed rollouts when $\\beta = 0$ versus when $\\beta$ becomes huge?",
      explanation:
        "When $\\beta = 0$, every weight equals `1`, reproducing plain behavioral cloning over mixed-quality rollouts. Moderate $\\beta$ suppresses failures ($A < 0$) and amplifies winners ($A > 0$), whereas extreme $\\beta$ collapses effective sample size onto a few outlier rollouts.",
      presetPatch: { pattern: "arena", frictionMu: 0.56, deltaMu: 0.0, tau: 1.0, actionOnlySkip: false, rlEpoch: 12 },
      visibleLayers: ["arena", "diagram"],
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
    }
  ],
  diveDeeper: [
    {
      id: "dd-53-intro-1",
      slideIds: ["intro-0-overview", "intro-1-tabletop-physics"],
      title: "Work-Energy Balance Across Spatially Varying Friction Strips",
      category: "theory",
      markdown:
        "For a sliding puck of mass $m$ crossing a table with piecewise-constant kinetic friction $\\mu(x)$, integrating Newton's second law $m v\\,dv/dx = -\\mu(x) m g$ cancels mass $m$ identically and yields $\\frac{1}{2}v_0^2 = g\\int_{x_0}^{x_{\\text{stop}}} \\mu(x)\\,dx$. Over a uniform strip of friction $\\mu$, stopping distance scales as $\\Delta x = v_0^2 / (2\\mu g)$, so inverse-square sensitivity to $v_0$ and inverse sensitivity to $\\mu$ make push planning unforgiving on slick surfaces.",
      formula: "\\frac{1}{2}v_0^2 = g\\int_{x_0}^{x_{\\text{stop}}} \\mu(x)\\,dx \\implies \\Delta x = \\frac{v_0^2}{2\\mu g}",
      citations: ["pi05_2025"]
    },
    {
      id: "dd-53-intro-2",
      slideId: "intro-2-reactive-blindness",
      title: "Why Direct Visuomotor Policies Fail Under Unobserved Dynamics Shifts",
      category: "architecture",
      markdown:
        "A purely reactive visuomotor VLA ($\\pi_{0.5}$ [@pi05_2025]) learns a direct mapping $a_t \\sim \\pi_\\theta(\\cdot \\mid o_t)$ from training demonstrations collected under nominal surface friction $\\mu_{\\text{nom}}$. Without an explicit forward dynamics transition $p(s_{t+1} \\mid s_t, a_t)$ or physical parameter identification from prior interaction, a single static image of a translucent icy strip cannot reliably specify the exact quadratic impulse needed to land on target.",
      formula: "v_{\\text{nom}} = \\sqrt{2\\mu_{\\text{nom}} g\\,L_{\\text{goal}}}, \\qquad x_{\\text{actual}} - x_{\\text{goal}} = L_{\\text{goal}}\\left(\\frac{\\mu_{\\text{nom}}}{\\mu_{\\text{true}}} - 1\\right)",
      citations: ["pi05_2025", "ha2018"]
    },
    {
      id: "dd-53-intro-3",
      slideId: "intro-3-p1-mpc",
      title: "Latent World Models (JEPA / DINO-WM) vs Pixel Video Rollouts",
      category: "architecture",
      markdown:
        "Predicting raw RGB pixels over long horizons wastes model capacity on irrelevant lighting flicker and background texture. Following **JEPA** [@lecun2022jepa], **DINO-WM** [@dinowm2024], and **V-JEPA 2.1** [@vjepa21_2026] roll out candidate action sequences strictly inside a compact pretrained visual latent space $z_t$. Shooting MPC (**MPPI** [@williams2017mppi] or CEM) scores candidate trajectories directly by latent distance to $z_{\\text{goal}}$ at a fraction of pixel-generation cost.",
      formula: "z_{t+k+1} = f_\\phi(z_{t+k}, a_{t+k}), \\qquad a^*_{t:t+H-1} = \\arg\\min_{a} \\left\\|z_{t+H}(a) - z_{\\text{goal}}\\right\\|_2^2",
      citations: ["lecun2022jepa", "dinowm2024", "vjepa21_2026", "williams2017mppi"]
    },
    {
      id: "dd-53-intro-4",
      slideId: "intro-4-p1-bias",
      title: "Model Bias Propagation in Receding-Horizon Shooting MPC",
      category: "theory",
      markdown:
        "When an online MPC planner optimizes inside a biased model $\\hat{\\mu} = \\mu_{\\text{true}} + \\Delta\\mu$, it selects $v^* = \\sqrt{2\\hat{\\mu} g L_{\\text{goal}}}$. Executing $v^*$ on the true table produces actual stopping distance $L_{\\text{actual}} = (\\hat{\\mu}/\\mu_{\\text{true}}) L_{\\text{goal}}$, yielding a relative landing error of exactly $\\Delta\\mu / \\mu_{\\text{true}}$. Notice that on low-friction ice ($\\mu_{\\text{true}} = 0.08$), even a modest bias $\\Delta\\mu = +0.08$ causes a `100%` distance overshoot.",
      formula: "\\frac{x_{\\text{actual}} - x_{\\text{goal}}}{L_{\\text{goal}}} = \\frac{\\hat{\\mu} - \\mu_{\\text{true}}}{\\mu_{\\text{true}}} = \\frac{\\Delta\\mu}{\\mu_{\\text{true}}}",
      citations: ["dinowm2024", "vjepa21_2026"]
    },
    {
      id: "dd-53-intro-5",
      slideId: "intro-5-p2-wam",
      title: "Unified World-Action Models (UVA & Cosmos 3) Joint Denoising",
      category: "architecture",
      markdown:
        "**Unified Video-Action Models (UVA)** [@uva2025] and **Cosmos 3** [@cosmos3_2026] concatenate tokenized visual latents $z_{t+1:t+H}$ and continuous action chunks $a_{t:t+H-1}$ inside a single Diffusion Transformer backbone. Co-training with joint flow-matching loss aligns internal attention features with conservation of momentum and contact dynamics, while separate lightweight output heads let deployment disable video generation to quadruple control frequency.",
      formula: "\\mathcal{L}_{\\text{WAM}}(\\theta) = \\mathbb{E}_{\\tau}\\!\\left[\\left\\|v_\\theta^z(z^\\tau, a^\\tau, \\tau) - \\dot{z}\\right\\|^2 + \\lambda\\left\\|v_\\theta^a(z^\\tau, a^\\tau, \\tau) - \\dot{a}\\right\\|^2\\right]",
      citations: ["uva2025", "cosmos3_2026"]
    },
    {
      id: "dd-53-intro-6",
      slideId: "intro-6-p3-arena",
      title: "Real-to-Sim 3D Gaussian Splatting Arenas, Policy Distillation, and OOD Bounds",
      category: "systems",
      markdown:
        "Combining photorealistic **3D Gaussian Splatting** [@kerbl2023] with GPU rigid-body physics (**Robot3DGS** [@robot3dgs2026]) turns a short phone scan of a real table into a closed-loop visual RL arena. By randomizing friction $\\mu$ across thousands of parallel offline rollouts and distilling advantage-weighted winners into a fast student via **RECAP** [@recap2025], deployment achieves `50 Hz` feed-forward speed with zero runtime search overhead. The core systems caveat is coverage: unlike online MPC, a distilled feed-forward student cannot zero-shot re-plan if real-world friction or geometry falls outside the arena's randomized training envelope.",
      formula: "\\pi_{\\text{student}} = \\arg\\min_\\pi \\mathbb{E}_{(s,a) \\sim \\mathcal{D}_{\\text{3DGS}}}\\!\\left[-w(s,a)\\log\\pi(a\\mid s)\\right], \\quad w = \\exp(\\beta A)",
      citations: ["kerbl2023", "robot3dgs2026", "recap2025"]
    },
    {
      id: "dd-53-step-1",
      slideId: "reactive-limits",
      title: "Covariate Shift vs Physical Parameter Shift in Imitation Learning",
      category: "theory",
      markdown:
        "In behavioral cloning, **covariate shift** occurs when small motor errors carry a robot into unfamiliar camera viewpoints. Here we isolate a distinct failure: **physical parameter shift** ($\\mu_{\\text{true}} \\neq \\mu_{\\text{nom}}$). Even from the exact starting pose seen in training, a reactive one-shot policy fails whenever hidden dynamics parameters change without leaving an obvious cue in single-frame training data [@pi05_2025].",
      formula: "p_{\\text{test}}(s' \\mid s, a) \\neq p_{\\text{train}}(s' \\mid s, a) \\implies \\mathbb{E}_{\\text{test}}[\\|x_{\\text{stop}} - x_{\\text{goal}}\\|] \\gg 0",
      citations: ["pi05_2025", "ha2018"]
    },
    {
      id: "dd-53-bridge-2",
      slideId: "bridge-reactive-to-mpc",
      title: "System-1 vs System-2 Split in Embodied Planning Architectures",
      category: "architecture",
      markdown:
        "Hierarchical world-model stacks borrow cognitive science's dual-process split: a slow **System-2** VLM runs at `1` to `5 Hz` to parse instructions and specify latent subgoals $z_{\\text{goal}}$, while a faster **System-1** planner (**V-JEPA 2.1** [@vjepa21_2026] or **DINO-WM** [@dinowm2024]) executes shooting MPC over short horizons. This modular split makes goals interpretable and zero-shot re-targetable at the cost of online rollout compute.",
      formula: "z_{\\text{goal}} = \\text{VLM}_{\\text{Sys2}}(o_t, L), \\qquad a^*_t = \\text{MPC}_{\\text{Sys1}}(z_t, z_{\\text{goal}}; f_{\\text{WM}})",
      citations: ["vjepa21_2026", "dinowm2024", "vjepa2_2025"]
    },
    {
      id: "dd-53-step-2",
      slideId: "pattern1-mpc",
      title: "Online System Identification and Closed-Loop Replanning",
      category: "systems",
      markdown:
        "When a world model suffers friction bias $\\Delta\\mu$, closed-loop MPC can shrink error on multi-step tasks by re-measuring puck deceleration after the first `100 ms` and updating $\\hat{\\mu}$ online via recursive least squares or latent state filtering. For ballistic one-shot pushes where contact ends immediately after launch, however, online replanning is impossible, making prior physical probing or accurate world-model calibration essential [@dinowm2024; @williams2017mppi].",
      formula: "\\hat{\\mu}_{k+1} = \\hat{\\mu}_k - \\eta\\,\\frac{\\partial}{\\partial\\hat{\\mu}}\\left\\|z_{t+1}^{\\text{obs}} - f_\\phi(z_t, a_t; \\hat{\\mu})\\right\\|_2^2",
      citations: ["dinowm2024", "williams2017mppi"]
    },
    {
      id: "dd-53-bridge-3",
      slideId: "bridge-mpc-to-wam",
      title: "Why Auxiliary Video Prediction Regularizes Motor Representations",
      category: "theory",
      markdown:
        "Action chunks alone provide a sparse, low-dimensional training signal (`7` to `14` numbers per step), making pure action policies prone to memorizing superficial visual shortcuts. Co-training with dense future video latent prediction in **UVA** [@uva2025] and **Cosmos 3** [@cosmos3_2026] imposes thousands of spatiotemporal constraints per frame, forcing shared attention layers to represent object mass, sliding momentum, and contact geometry explicitly.",
      formula: "\\nabla_\\theta \\mathcal{L}_{\\text{WAM}} = \\nabla_\\theta \\mathcal{L}_{\\text{video}}(\\theta_{\\text{shared}}, \\theta_z) + \\lambda\\,\\nabla_\\theta \\mathcal{L}_{\\text{action}}(\\theta_{\\text{shared}}, \\theta_a)",
      citations: ["uva2025", "cosmos3_2026"]
    },
    {
      id: "dd-53-step-3",
      slideId: "pattern2-unified-wam",
      title: "Compute Asymmetry Between Video Latents and Action Tokens at Test Time",
      category: "systems",
      markdown:
        "In a unified World-Action Transformer, video tokens vastly outnumber action tokens (`256` to `1024` spatiotemporal patches per frame versus `16` to `50` low-dimensional action tokens). Because self-attention cost scales quadratically with token count and video decoding requires a heavy VAE decoder pass, dropping the video output branch during live control (**Action-Only Skip** in **UVA** [@uva2025]) cuts per-tick FLOPs by `4x` without touching the physics-aligned encoder weights.",
      formula: "\\text{Speedup} = \\frac{T_{\\text{enc}} + T_{\\text{vid-head}} + T_{\\text{act-head}}}{T_{\\text{enc}} + T_{\\text{act-head}}} \\approx 4\\times",
      citations: ["uva2025", "cosmos3_2026"]
    },
    {
      id: "dd-53-bridge-4",
      slideId: "bridge-wam-to-arena",
      title: "Imagination-Based RL Lineage: From DreamerV3 to 3DGS Arenas",
      category: "architecture",
      markdown:
        "Training policies inside learned imagination began with **World Models** [@ha2018] and scaled dramatically in **DreamerV3** [@hafner2023dreamerv3], where an actor-critic trains entirely on latent rollouts. **Robot3DGS** [@robot3dgs2026] brings that principle to real-world robotics by pairing photorealistic 3D Gaussian rendering with exact rigid-body physics engines, eliminating neural hallucination drift over long training horizons.",
      formula: "J(\\pi) = \\mathbb{E}_{\\tau \\sim p_{\\text{3DGS}}(\\cdot \\mid \\pi)}\\!\\left[\\sum_{t=0}^{H} \\gamma^t r(s_t, a_t)\\right]",
      citations: ["ha2018", "hafner2023dreamerv3", "robot3dgs2026"]
    },
    {
      id: "dd-53-step-4",
      slideId: "pattern3-arena",
      title: "KL-Regularized Policy Extraction and Exponential Advantage Weighting",
      category: "theory",
      markdown:
        "Maximizing expected advantage subject to a KL trust-region penalty $D_{\\text{KL}}(\\pi \\parallel \\pi_k) \\le \\epsilon$ has the exact closed-form optimal solution $\\pi^*(a\\mid s) \\propto \\pi_k(a\\mid s)\\exp(\\beta A^{\\pi_k}(s,a))$, where inverse temperature $\\beta$ is the Lagrange multiplier. Projecting $\\pi^*$ back onto a neural policy via forward KL yields **RECAP**'s [@recap2025] stable advantage-weighted maximum-likelihood update.",
      formula: "\\pi^*(a\\mid s) = \\frac{1}{Z(s)}\\,\\pi_k(a\\mid s)\\exp\\!\\left(\\beta\\,A^{\\pi_k}(s,a)\\right)",
      citations: ["recap2025", "robot3dgs2026"]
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
