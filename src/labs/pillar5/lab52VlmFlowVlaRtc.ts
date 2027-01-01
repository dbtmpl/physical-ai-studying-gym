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
  computeResponsiveTwoPanels,
  drawArrow,
  drawBadge,
  drawDragHandle,
  drawPanelFrame,
  drawPillLabel,
  drawPillRow,
  drawRoundedBox,
  hasLayer,
  isHandleFocused
} from "../../components/canvasPrimitives";
import {
  buildVlaAttentionMask,
  evaluateActionQuantization,
  evaluateVlaFail,
  simulateRtcTracking,
  type RtcChunkMode,
  type VlaArchId
} from "../../sim/embodiedVla";

export interface VlaSimState {
  selectedBlock: number; // 0=Image, 1=Text, 2=Proprio, 3=Action
  waveFreq: number; // 0.8..3.0 Hz on Continuity Wave handle
  waveAmp: number; // 0.4..1.2
  targetPeakY: number; // [-0.8, 0.8]
  intruderXNorm: number; // [0..1] across workspace lane
  intruderYNorm: number; // [0..1] across workspace lane (0.5 = right on trajectory!)
  matrixBoxes: { x: number; y: number; w: number; h: number; row: number }[];
  pillBoxes: { x: number; y: number; w: number; h: number; idx: number }[];
  cachedShowBottom: boolean;
}

function computeLab52Inner(safe: SafeRect): SafeRect {
  const pad = safe.w < 460 || safe.h < 340 ? 8 : 16;
  const headerH = safe.h < 180 ? 22 : safe.w < 460 ? 34 : 34;
  const innerPad = safe.h < 180 || safe.w < 460 ? 10 : 12;
  const fx = safe.x + pad;
  const fy = safe.y + pad;
  const fw = Math.max(80, safe.w - pad * 2);
  const fh = Math.max(80, safe.h - pad * 2);
  const ix = fx + innerPad;
  const iy = fy + headerH;
  const iw = Math.max(60, fw - innerPad * 2);
  const ih = Math.max(60, fh - headerH - innerPad);
  return { x: ix, y: iy, w: iw, h: ih, cx: ix + iw * 0.5, cy: iy + ih * 0.5, fullW: fw, fullH: fh };
}

function computeIntruderNormDist(sim: VlaSimState): number {
  // Trajectory zone sits around (0.64, 0.52) in normalized workspace inset
  return Math.hypot((sim.intruderXNorm - 0.64) * 1.15, (sim.intruderYNorm - 0.52) * 1.35);
}

const VlaInspector: React.FC<LabInspectorProps<VlaSimState>> = ({ sim, params }) => {
  const delayMs = Number(params.delayMs ?? 160);
  const chunkMode = String(params.chunkMode ?? "rtc") as RtcChunkMode;
  const tau = Number(params.tau ?? 1);
  const rtc = simulateRtcTracking({
    delayMs,
    chunkMode,
    targetPeakY: sim.targetPeakY,
    tau
  });
  const fail = evaluateVlaFail(computeIntruderNormDist(sim), chunkMode, delayMs);

  const row3Name =
    chunkMode === "rtc"
      ? "RTC + AsyncVLA Split"
      : chunkMode === "ensemble"
      ? "Ensemble + AsyncVLA"
      : "Naive + AsyncVLA";

  const latencyRows = [
    { name: "RT-2 Autoregressive", hz: 5, jerkNorm: 88, color: PALETTE.mute },
    { name: "π0 Flow Expert", hz: 50, jerkNorm: 42, color: PALETTE.blue },
    {
      name: row3Name,
      hz: 100,
      jerkNorm: Math.round(clamp((rtc.boundaryJerk / Math.max(1, rtc.naiveBoundaryJerk)) * 85, 8, 95)),
      color: chunkMode === "rtc" ? PALETTE.green : PALETTE.orange
    }
  ];

  const llmdPct = clamp((fail.llmd / 6.0) * 100, 0, 100);
  const accPct = clamp(fail.acc * 100, 0, 100);
  const failColor = fail.stopAlert ? PALETTE.red : fail.llmd > 2.0 ? PALETTE.amber : PALETTE.green;

  return React.createElement(
    "div",
    { style: { display: "flex", flexDirection: "column", gap: "10px" } },
    React.createElement(
      "div",
      { style: { fontSize: "11px", fontWeight: 600, color: PALETTE.sub } },
      "Control Frequency (Hz) & Boundary Jerk"
    ),
    React.createElement(
      "svg",
      {
        viewBox: "0 0 276 112",
        style: {
          width: "100%",
          height: "auto",
          background: "#f8fafc",
          borderRadius: "10px",
          border: `1px solid ${PALETTE.line}`
        }
      },
      ...latencyRows.flatMap((row, idx) => {
        const y = 16 + idx * 32;
        const barW = (row.hz / 100) * 140;
        return [
          React.createElement(
            "text",
            { key: `lbl-${idx}`, x: 10, y: y + 8, fontSize: 9.5, fontWeight: 600, fill: PALETTE.ink },
            row.name
          ),
          React.createElement("rect", {
            key: `bg-${idx}`,
            x: 10,
            y: y + 13,
            width: 140,
            height: 8,
            rx: 4,
            fill: "#e2e8f0"
          }),
          React.createElement("rect", {
            key: `fg-${idx}`,
            x: 10,
            y: y + 13,
            width: Math.max(8, barW),
            height: 8,
            rx: 4,
            fill: row.color
          }),
          React.createElement(
            "text",
            {
              key: `hz-${idx}`,
              x: 266,
              y: y + 20,
              textAnchor: "end",
              fontSize: 9.5,
              fontFamily: "monospace",
              fontWeight: 700,
              fill: row.color
            },
            `${row.hz} Hz · Jerk ${row.jerkNorm}%`
          )
        ];
      })
    ),
    // VLA-FAIL LLMD & ACC Gauge
    React.createElement(
      "div",
      { style: { display: "flex", flexDirection: "column", gap: "5px" } },
      React.createElement(
        "div",
        { style: { display: "flex", justifyContent: "space-between", fontSize: "11px", fontWeight: 600 } },
        React.createElement("span", { style: { color: PALETTE.sub } }, "VLA-FAIL Guardrail"),
        React.createElement("span", { style: { color: failColor, fontFamily: "monospace" } }, fail.status)
      ),
      React.createElement(
        "div",
        { style: { display: "flex", alignItems: "center", gap: "8px", fontSize: "10.5px" } },
        React.createElement("span", { style: { width: "68px", color: PALETTE.ink } }, "LLMD (OOD)"),
        React.createElement(
          "div",
          { style: { position: "relative", flex: 1, height: "8px", background: PALETTE.soft, borderRadius: "4px", overflow: "hidden" } },
          React.createElement("div", {
            style: { width: `${llmdPct}%`, height: "100%", background: failColor, borderRadius: "4px" }
          }),
          React.createElement("div", {
            title: "OOD Threshold 3.0",
            style: {
              position: "absolute",
              left: "50%",
              top: 0,
              bottom: 0,
              width: "1.5px",
              background: PALETTE.ink
            }
          })
        ),
        React.createElement(
          "span",
          { style: { width: "56px", textAlign: "right", fontFamily: "monospace", fontWeight: 600 } },
          `${fail.llmd.toFixed(2)} / 6.0`
        )
      ),
      React.createElement(
        "div",
        { style: { display: "flex", justifyContent: "space-between", fontSize: "8.5px", fontFamily: "ui-monospace, monospace", color: PALETTE.sub, paddingLeft: "76px", paddingRight: "64px" } },
        React.createElement("span", null, "0"),
        React.createElement("span", null, "3.0"),
        React.createElement("span", null, "6.0")
      ),
      React.createElement(
        "div",
        { style: { display: "flex", alignItems: "center", gap: "8px", fontSize: "10.5px" } },
        React.createElement("span", { style: { width: "68px", color: PALETTE.ink } }, "ACC Consist."),
        React.createElement(
          "div",
          { style: { flex: 1, height: "8px", background: PALETTE.soft, borderRadius: "4px", overflow: "hidden" } },
          React.createElement("div", {
            style: { width: `${accPct}%`, height: "100%", background: PALETTE.blue, borderRadius: "4px" }
          })
        ),
        React.createElement(
          "span",
          { style: { width: "56px", textAlign: "right", fontFamily: "monospace", fontWeight: 600 } },
          `${(fail.acc * 100).toFixed(0)}%`
        )
      )
    )
  );
};

export const lab52VlmFlowVlaRtc: LabDefinition<VlaSimState> = {
  slug: "vlm-to-flow-vla-rtc",
  code: "5.2",
  pillarId: "pillar5",
  title: "VLMs, Flow VLAs (π0/SmolVLA) & RTC",
  shortTitle: "VLM → Flow VLA",
  subtitle:
    "Blockwise attention masks, 256-bin vs FAST DCT tokenization, continuous flow matching, and Real-Time Action Chunking (RTC).",
  tags: ["ML Architecture", "Robotics", "Foundational", "2026 Frontier"],
  previewKind: "attention",
  controlsSummary: "Switch Architecture / RTC View · Click Mask Blocks · Drag Peak & Intruder",
  landmarkPapers: ["paligemma2024", "rt2_2023", "fast2025", "pi0_2024", "rtc2025", "vlafail2026", "recap2025"],
  hasTransport: false,
  defaultParams: {
    view: "architecture",
    arch: "pi0",
    delayMs: 160,
    chunkMode: "rtc",
    tau: 1.0,
    advantageGate: false
  },
  controls: [
    {
      kind: "segment",
      key: "view",
      label: "Canvas View",
      options: [
        { value: "architecture", label: "Block Mask & Tokens" },
        { value: "rtc", label: "RTC & VLA-FAIL" }
      ]
    },
    {
      kind: "segment",
      key: "arch",
      label: "VLA Backbone",
      options: [
        { value: "vlm", label: "PaliGemma" },
        { value: "llava", label: "LLaVA" },
        { value: "rt2", label: "RT-2 / OpenVLA" },
        { value: "pi0", label: "π0 / SmolVLA" }
      ],
      visibleWhen: (p) => p.view === "architecture"
    },
    {
      kind: "segment",
      key: "chunkMode",
      label: "Chunk Stitcher",
      options: [
        { value: "naive", label: "Naive" },
        { value: "ensemble", label: "Ensemble" },
        { value: "rtc", label: "RTC Inpaint" }
      ],
      visibleWhen: (p) => p.view === "rtc"
    },
    {
      kind: "slider",
      key: "delayMs",
      label: "Inference Delay d",
      min: 20,
      max: 260,
      step: 10,
      unit: "ms",
      visibleWhen: (p) => p.view === "rtc"
    },
    {
      kind: "slider",
      key: "tau",
      label: "Flow Denoise τ",
      min: 0,
      max: 1,
      step: 0.02,
      visibleWhen: (p) => p.view === "rtc" || p.arch === "pi0"
    },
    {
      kind: "toggle",
      key: "advantageGate",
      label: "RECAP Advantage Gate",
      onLabel: "Guided Recovery (I_t = 1)",
      offLabel: "Baseline Flow (I_t = 0)",
      visibleWhen: (p) => p.view === "rtc"
    }
  ],
  presets: [
    {
      id: "pi0-mask",
      label: "π0 Flow Action Expert",
      description: "Inspect blockwise KV isolation + continuous ODE action flow vs 256-bin staircase.",
      params: { view: "architecture", arch: "pi0", chunkMode: "rtc", delayMs: 160, tau: 1.0, advantageGate: false }
    },
    {
      id: "rt2-discrete",
      label: "RT-2 / OpenVLA Discrete",
      description: "Autoregressive causal decoding with 256-bin uniform quantization error.",
      params: { view: "architecture", arch: "rt2", chunkMode: "naive", delayMs: 200, tau: 1.0, advantageGate: false }
    },
    {
      id: "rtc-inpaint",
      label: "RTC 160 ms Prefix Inpaint",
      description: "Freeze committed 0..160 ms prefix and flow-inpaint smooth C¹ tail.",
      params: { view: "rtc", arch: "pi0", chunkMode: "rtc", delayMs: 160, tau: 1.0, advantageGate: false }
    }
  ],
  introPages: [
    {
      id: "intro-0-overview",
      kicker: "Big Picture",
      title: "Overview: VLM → Flow VLA",
      body: "Imagine asking a kitchen robot to pick up the red mug and pour water without spilling a drop. In this lab, you will trace how a modern robot brain turns camera pixels and spoken instructions into smooth `50 Hz` motion, why `160 ms` GPU delays create painful trajectory snaps, and how real-time inpainting and safety guardrails keep execution clean.",
      callout: "Blockwise attention masks, 256-bin vs FAST DCT tokenization, continuous flow matching, and Real-Time Action Chunking (RTC).",
      camera: { scale: 1.01 }
    },
    {
      id: "intro-1-what-is-vla",
      kicker: "Vision-Language-Action",
      title: "How a VLA Brain Turns Pixels and Prompts Into Action Chunks",
      body: "A **Vision-Language-Action (VLA)** model adapts a web-trained multimodal language model into a physical controller. It reads three live streams: camera **Image** patches $I_t$, spoken **Text** words $L$, and **Proprioception** $q_t$ (joint-angle sensors telling the robot where its arm currently sits).\n\nRather than predicting one tiny motor step at a time, modern VLAs output an **action chunk** $A_t = (a_t, a_{t+1}, \\dots, a_{t+H-1}) \\in \\mathbb{R}^{H \\times d_a}$. Think of it as planning the next full second of motion at once: $H = 50$ consecutive $d_a$-dimensional joint targets at `50 Hz`. Chunking keeps motion coherent across pauses and curbs compounding single-step drift. On screen right now are the four token groups across the top and the `4x4` **attention mask** grid below showing which groups may read each other. Next, we learn how to read that wiring grid.",
      callout:
        "A VLA maps camera patches, language instructions, and joint sensors to a multi-step future action chunk A_t.",
      presetPatch: { view: "architecture", arch: "vlm", chunkMode: "naive", delayMs: 160, tau: 1.0, advantageGate: false },
      visibleLayers: ["mask"],
      focusHandles: [],
      hudIndices: [0, 1],
      autoPlay: false,
      camera: { scale: 1.06, nx: 0.48, ny: 0.48 }
    },
    {
      id: "intro-2-attention-mask",
      kicker: "Attention Wiring",
      title: "Reading the 4x4 Attention Mask: Row Reads Column",
      body: "Slide 1 introduced the four token groups inside a VLA brain. Inside a transformer, tokens share context by looking up saved notes called the **KV-cache**. A binary grid $M$ acts as the permission table: whenever cell $M_{ij} = 1$, query row $i$ reads column $j$; whenever a cell is blank (`MASKED`, $M_{ij} = 0$), access is blocked. Read the `4x4` grid on screen as **Row reads Column**.\n\nWhy does that wiring choice matter? Look at **LLaVA**, shown on screen right now. It enforces a strict one-way rule called a **causal mask**, $M_{ij} = \\mathbf{1}\\{i \\ge j\\}$ (each token only reads itself and earlier tokens). Quick gut check: since Image tokens sit before Text words ($i < j$), `Image -> Text` is `0`, so camera patches cannot peek at what the user asked for. By contrast, **PaliGemma** uses a **Prefix-LM** mask with two-way (`BIDIR`, $M_{ij} = 1$) attention across Image and Text, fusing visual patches with the task instruction before action decoding even starts. Next, we see why Action columns must be sealed off from Image and Text rows.",
      callout:
        "Bidirectional Prefix-LM lets camera patches attend to task words directly, whereas causal LLaVA blocks Image tokens from reading Text.",
      presetPatch: { view: "architecture", arch: "llava", chunkMode: "naive", delayMs: 160, tau: 1.0, advantageGate: false },
      visibleLayers: ["mask"],
      focusHandles: [],
      hudIndices: [0, 1],
      autoPlay: false,
      camera: { scale: 1.08, nx: 0.48, ny: 0.48 }
    },
    {
      id: "intro-3-kv-isolation",
      kicker: "KV-Cache Isolation",
      title: "Protecting the Cached VLM Prefix From Noisy Action Samples",
      body: "Slide 2 compared how Image and Text tokens share information. Now look at the $\\pi_0$ and **SmolVLA** blockwise mask on screen, and trace the curved attention arcs beneath the top token pills. These modern designs attach a lightweight **Action Expert** that sculpts random Gaussian noise into a clean motion chunk across $N_{\\text{ODE}}$ denoising steps per camera frame.\n\nHere is a subtle systems trap. Suppose the giant Vision-Language Model's Image or Text rows were allowed to read the noisy Action columns. Every time the Action Expert updated its noisy guess, the giant VLM's saved `KV-cache` would go stale, forcing a slow full recomputation costing $N_{\\text{ODE}} T_{\\text{VLM}}$.\n\nSealing off `Image -> Action` and `Text -> Action` as `MASKED` solves that bottleneck cleanly. The heavy VLM runs just **once** per frame, and the fast Action Expert reuses its cached scene notes across every denoising step: $T_{\\text{total}} = T_{\\text{VLM}} + N_{\\text{ODE}} T_{\\text{expert}}$. Quick gut check: for $N_{\\text{ODE}} = 10$ steps, caching avoids nine redundant VLM passes. Next, we compare discrete action bins against continuous flow curves.",
      callout:
        "Masking VLM rows away from noisy Action columns lets the heavy vision-language backbone run once per frame while the Action Expert iterates fast.",
      presetPatch: { view: "architecture", arch: "pi0", chunkMode: "rtc", delayMs: 160, tau: 1.0, advantageGate: false },
      visibleLayers: ["mask"],
      focusHandles: [],
      hudIndices: [0, 1],
      autoPlay: false,
      camera: { scale: 1.08, nx: 0.48, ny: 0.48 }
    },
    {
      id: "intro-4-tokens-vs-flow",
      kicker: "Action Representation",
      title: "From 256-Bin Staircases and FAST DCT to Continuous Flow",
      body: "Slide 3 explained how blockwise masking protects the VLM cache. Now look at the right-hand continuity curve to compare how three VLA generations represent physical motion. The simplest way to make a language model output motor angles is to round every continuous number into **256 discrete vocabulary bins** and emit them one token at a time, as in **RT-2** and **OpenVLA**. That naive rounding creates the jagged orange staircase **representation artifact** on screen and caps control speed around `5 Hz`.\n\n**FAST** trims that discrete bottleneck by packing smooth chunks into cosine waves (**DCT**, like JPEG compression) plus **Byte-Pair Encoding (BPE)**. Modern flow VLAs ($\\pi_0$ and **SmolVLA**) skip discrete bins altogether. Instead, they learn a continuous velocity field $v_\\theta$ that pushes a noisy trajectory smoothly toward a clean one along flow time $\\tau \\in [0, 1]$: $dA_t^\\tau / d\\tau = v_\\theta(A_t^\\tau, o_t, \\tau)$. Quick gut check: at $\\tau = 0$ the chunk is pure noise, and by $\\tau = 1$ it settles into a smooth real-valued `50 Hz` curve. We call this continuous method **Conditional Flow Matching**. Next, we confront what happens when GPU latency interrupts a live robot.",
      callout:
        "Continuous flow matching eliminates 256-bin quantization staircases and delivers smooth real-valued motor curves at 50 Hz.",
      presetPatch: { view: "architecture", arch: "rt2", chunkMode: "rtc", delayMs: 160, tau: 1.0, advantageGate: false },
      visibleLayers: ["mask", "continuity"],
      focusHandles: [],
      hudIndices: [0, 1],
      autoPlay: false,
      camera: { scale: 1.06, nx: 0.50, ny: 0.54 }
    },
    {
      id: "intro-5-rtc-seam",
      kicker: "Real-Time Latency",
      title: "The 160 ms GPU Latency Seam and Boundary Jerk",
      body: "Slide 4 produced one smooth action chunk in isolation. On a physical robot, however, running a large VLA on a GPU takes real hardware time: about $d \\approx 160\\,\\text{ms}$. While the GPU is still thinking, the robot arm cannot freeze in midair, so it keeps executing $k_d = \\lceil d / \\Delta t \\rceil = 8$ already-queued commands at `50 Hz` ($\\Delta t = 20\\,\\text{ms}$). Look at the trajectory plot on screen: time runs left to right, and the bold black **frozen prefix** marks those already-dispatched commands.\n\nNow picture the naive fix (`Naive` mode): the instant the new orange chunk finishes computing, swap straight to it. Because the world moved during those `160 ms`, the brand-new orange curve starts at a different height and slope right at the delay seam. That abrupt kink injects a huge **boundary jerk** spike (measured in `u/s³`, the rate of change of acceleration), breaking smooth $C^1$ position-and-slope continuity and rattling real gearboxes. Next, we see how prefix inpainting removes that snap.",
      callout:
        "Swapping naively to a new chunk after a 160 ms GPU delay creates a sharp boundary jerk spike right at the latency seam.",
      presetPatch: { view: "rtc", arch: "pi0", chunkMode: "naive", delayMs: 160, tau: 1.0, advantageGate: false },
      visibleLayers: ["rtc"],
      focusHandles: [],
      hudIndices: [1, 2],
      autoPlay: false,
      camera: { scale: 1.08, nx: 0.50, ny: 0.45 }
    },
    {
      id: "intro-6-rtc-inpaint",
      kicker: "Prefix Inpainting",
      title: "Real-Time Action Chunking (RTC) Soft-Masked Flow",
      body: "Slide 5 exposed the painful snap caused by naive chunk swaps across a `160 ms` GPU delay. Think of how photo editors repair a torn corner of a picture: they lock the intact border pixels in place and paint smoothly outward from the edge. **Real-Time Action Chunking (RTC)** applies that exact **image inpainting** idea along time. The black prefix commands $A_{\\text{committed}}$ already sent to the motors cannot be undone, so RTC locks them as fixed anchors.\n\nDuring ODE denoising, RTC blends the learned velocity field $v_\\theta$ with a pull toward the committed prefix using a decaying soft mask $W$: $v_{\\text{RTC}} = (1 - W)v_\\theta + W(A_{\\text{committed}} - A_t^\\tau)/(1 - \\tau)$. Quick gut check: over the committed black prefix where $W = 1$, the first term vanishes and the trajectory stays pinned to $A_{\\text{committed}}$; further ahead where $W = 0$, the learned policy takes full control. That smooth taper bends the dark blue future tail cleanly onto the green target without halting the arm. Next, we add runtime safety checks for unexpected objects.",
      callout:
        "RTC freezes already-dispatched delay commands and softly guides the remaining flow tail to preserve smooth motion across chunk seams.",
      presetPatch: { view: "rtc", arch: "pi0", chunkMode: "rtc", delayMs: 160, tau: 1.0, advantageGate: false },
      visibleLayers: ["rtc"],
      focusHandles: [],
      hudIndices: [1, 2],
      autoPlay: false,
      camera: { scale: 1.08, nx: 0.50, ny: 0.45 }
    },
    {
      id: "intro-7-vlafail-recap",
      kicker: "Safety & Recovery",
      title: "Workspace OOD Guardrails (VLA-FAIL) and RECAP Recovery",
      body: "Slide 6 made chunk transitions silky smooth, yet smooth motion can hide a dangerous **neural hallucination artifact**. When an unfamiliar **out-of-distribution (OOD)** object enters the green **physical workspace zone** at the bottom, the policy may smoothly steer straight into a crash. Running ten duplicate rollouts to check confidence would wreck `50 Hz` speed.\n\n**VLA-FAIL** catches danger in a single forward pass using two fast signals. First, it checks how many standard deviations the VLM's final hidden feature $z$ sits away from familiar training scenes via **Last-Layer Mahalanobis Distance**, $\\text{LLMD}(z) = \\sqrt{(z - \\mu)^\\top \\Sigma^{-1}(z - \\mu)}$. Quick gut check: at the training mean $z = \\mu$, distance is `0`, while an unseen workspace intruder pushes it past `3.0`. Second, it checks **Action Chunk Consistency (ACC)** across overlapping consecutive chunks.\n\nStopping safely avoids a crash, and steering out of small drift is even better. **RECAP** ($\\pi^*_{0.6}$) scores offline human corrections and autonomous rollouts with a learned value critic $V(o_t)$, tagging helpful moves with binary advantage gate $I_t = 1$. Engaging that gate uses **classifier-free guidance** to bend drifting red curves cleanly back onto green recovery tracks. Next, you will put every layer to the test.",
      callout:
        "VLA-FAIL catches unfamiliar workspace scenes in one pass via LLMD and ACC, while RECAP guides drifting trajectories back into recovery.",
      presetPatch: { view: "rtc", arch: "pi0", chunkMode: "rtc", delayMs: 160, tau: 1.0, advantageGate: true },
      visibleLayers: ["rtc", "vlafail", "recap"],
      focusHandles: [],
      hudIndices: [3, 4],
      autoPlay: false,
      camera: { scale: 1.06, nx: 0.50, ny: 0.55 }
    }
  ],
  steps: [
    {
      id: "prefix-lm-vs-causal",
      title: "PaliGemma Prefix-LM vs LLaVA Causal Mask",
      body: "Let us test the VLA stack from the bottom up, starting with how vision and language tokens exchange information inside the backbone. On screen right now, **PaliGemma** is active in the `4x4` attention grid (read **Row reads Column**): both the Image row and the Text row attend to each other bidirectionally (`BIDIR`), fusing visual patches with spoken task words right from the start.\n\nA teammate inspects that symmetric `BIDIR` block and conjectures that *every* vision-language backbone allows early Image tokens to peek forward at later Text prompt words. Test that conjecture across the available VLM backbones to find the architecture that falsifies it.",
      tryPrompt:
        "Falsify the teammate's bidirectional-fusion claim by finding the VLM backbone whose `4x4` attention mask blocks Image tokens from reading later Text words.",
      presetPatch: { view: "architecture", arch: "vlm", chunkMode: "naive", delayMs: 160, tau: 1.0, advantageGate: false },
      visibleControls: ["arch"],
      visibleLayers: ["mask"],
      focusHandles: [],
      hudIndices: [0, 1],
      usesClock: false,
      autoPlay: false,
      resetSimOnEnter: true,
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 },
      goal: {
        prompt: "Falsify universal bidirectional Image-Text fusion by identifying the strictly causal VLM backbone.",
        hint: "In a decoder-only causal mask ($M_{ij} = \\mathbf{1}\\{i \\ge j\\}$), which VLM backbone prevents the earlier Image row from reading the later Text column?",
        check: (_sim, params) => String(params.arch) === "llava",
        progressText: (_sim, params) =>
          String(params.arch) === "llava"
            ? "Causal VLM active ✓ (Image -> Text is MASKED)"
            : `Active backbone: ${String(params.arch).toUpperCase()} (Image -> Text is open)`,
        insight:
          "Prefix-LM lets vision patches fuse with the prompt before decoding, whereas LLaVA keeps vision tokens causally isolated from future prompt tokens."
      },
      whyExplanation:
        "You just refuted the universal bidirectional-fusion claim by exposing LLaVA's decoder-only causal mask ($M_{ij} = \\mathbf{1}\\{i \\ge j\\}$). Because visual tokens sit before the text prompt, masking `Image -> Text` forces image patches to encode the scene blind to the instruction, leaving language grounding to later text layers. PaliGemma's Prefix-LM trades causal simplicity for full early cross-modal grounding.",
      takeaway:
        "PaliGemma attends bidirectionally across image and prompt tokens, whereas LLaVA enforces strict causal masking from image to text.",
      formalization: {
        label: "Prefix-LM vs Causal Attention Mask",
        formula: "M_{ij}^{\\text{Prefix}} = 1 \\;(\\forall\\, i,j \\in \\text{Img} \\cup \\text{Txt}), \\qquad M_{ij}^{\\text{Causal}} = \\mathbf{1}\\{i \\ge j\\}",
        note: "PaliGemma fuses image and prompt bidirectionally before causal suffix generation, unlike LLaVA's purely causal language-model mask.",
        citations: ["paligemma2024", "llava2023"]
      }
    },
    {
      id: "quantization-vs-flow",
      title: "Discrete 256-Bin Staircase vs FAST DCT vs Flow Matching",
      bridgePages: [
        {
          id: "bridge-mask-to-flow",
          kicker: "Concept Bridge",
          title: "Attaching a Continuous Flow Action Expert to a Frozen VLM Prefix",
          body: "Step 1 contrasted bidirectional Prefix-LM and causal VLM wiring. Now we add the right-hand trajectory card to test how VLAs represent continuous joint motion. Early designs like **RT-2** and **OpenVLA** round motor angles into `256` discrete vocabulary tokens, creating coarse staircase jitter and slow `5 Hz` sequential decoding.\n\n**FAST** compresses smooth chunks into cosine coefficients (**DCT**) plus **BPE**, while flow-matching VLAs integrate a continuous velocity field $v_\\theta$ along flow time $\\tau \\in [0, 1]$ while keeping the VLM prefix masked away from noisy action samples so the giant `KV-cache` computes only once per frame. Next, test whether discrete staircases are an unavoidable limit of transformer VLAs.",
          callout:
            "Compare discrete 256-bin staircase quantization against continuous 50 Hz flow matching with blockwise KV-cache isolation.",
          presetPatch: { view: "architecture", arch: "rt2", chunkMode: "naive", delayMs: 160, tau: 1.0, advantageGate: false },
          visibleLayers: ["mask", "continuity"],
          focusHandles: [],
          hudIndices: [0, 1],
          autoPlay: false,
          camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
        }
      ],
      body: "On the right-hand continuity panel right now, the orange curve steps in flat ledges because the active discrete VLA rounds every joint command into `256` coarse bins and emits tokens sequentially near `5 Hz`. On delicate tasks like Lab 5.1's peg insertion, that discretization artifact shakes the wrist.\n\nAn engineer inspecting the orange staircase argues that because transformer VLAs are built on language backbones, they are inherently stuck with discrete vocabulary rounding and slow sequential token rates. Falsify that claim by finding the VLA architecture that produces smooth real-valued `50 Hz` chunks (inspecting how flow time $\\tau$ transforms noise into motion), then complete the Concept Check.",
      tryPrompt:
        "Falsify the discrete-bottleneck claim by locating the continuous `50 Hz` VLA architecture, observe how $\\tau$ refines the trajectory, and complete the Concept Check.",
      presetPatch: { view: "architecture", arch: "rt2", chunkMode: "naive", delayMs: 160, tau: 1.0, advantageGate: false },
      visibleControls: ["arch", "tau"],
      visibleLayers: ["mask", "continuity"],
      focusHandles: ["wave"],
      hudIndices: [0, 1],
      usesClock: false,
      autoPlay: false,
      resetSimOnEnter: true,
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 },
      goal: {
        prompt: "Falsify the discrete-quantization bottleneck by reaching a continuous `50 Hz` real-valued VLA architecture.",
        hint: "Which backbone pairs a frozen VLM prefix with a continuous ODE velocity field $v_\\theta(A_t^\\tau, o_t, \\tau)$ instead of 256-bin autoregressive tokens?",
        check: (_sim, params) => String(params.arch) === "pi0",
        progressText: (_sim, params) =>
          String(params.arch) === "pi0"
            ? "Continuous Flow Expert active ✓ (50 Hz ODE)"
            : `Active backbone: ${String(params.arch).toUpperCase()} (discrete / non-flow)`,
        insight:
          "Flow matching eliminates discrete quantization staircases while isolating noisy ODE states from the frozen VLM prefix."
      },
      whyExplanation:
        "You just refuted the discrete-token bottleneck by switching to a continuous flow-matching Action Expert. Integrating $v_\\theta$ over $\\tau \\in [0, 1]$ outputs real-valued joint commands with zero 256-bin staircase error, while keeping `Image -> Action` and `Text -> Action` masked isolates noisy ODE steps from the VLM `KV-cache`. The tradeoff is tuning ODE step count $N_{\\text{ODE}}$ against per-tick compute latency.",
      microCheck: {
        question:
          "Suppose an engineer unlocks the `Image -> Action` and `Text -> Action` cells in $\\pi_0$'s blockwise attention mask so camera patches can attend to the noisy action chunk $A_t^\\tau$ at every denoising step. Why does closed-loop control speed collapse?",
        options: [
          "Because changing $A_t^\\tau$ at every ODE step alters the VLM keys and values, forcing the heavy 3B VLM backbone to recompute from scratch on every denoising step instead of reusing one cached prefix.",
          "Because Vision Transformer image patches cannot share attention dimensions with continuous motor actions.",
          "Because unlocking those cells forces the Action Expert back into 256-bin sequential discrete tokens.",
          "Because blocking `Action -> Image` prevents the ODE from ever reading camera observations."
        ],
        correctIndex: 0,
        hint: "If Image and Text rows read $A_t^\\tau$, which changes at every ODE iteration $\\tau_k$, can the VLM KV-cache computed at $\\tau_0$ still be reused at $\\tau_1, \\dots, \\tau_K$?",
        explanation:
          "Keeping Image and Text masked from Action columns makes $(K_{\\text{VLM}}, V_{\\text{VLM}})$ invariant to noisy action samples $A_t^\\tau$. Unlocking those cells breaks KV invariance and multiplies the heavy VLM prefill cost by every ODE step."
      },
      takeaway:
        "Continuous flow matching eliminates 256-bin quantization jitter while blockwise masking keeps the VLM KV-cache reusable.",
      formalization: {
        label: "Conditional Flow Matching Action Expert",
        formula: "\\mathcal{L}_{\\text{CFM}}(\\theta) = \\mathbb{E}_{\\tau, A_t^0, A_t^1}\\!\\left[\\left\\| v_\\theta(A_t^\\tau, o_t, \\tau) - (A_t^1 - A_t^0) \\right\\|^2\\right], \\qquad A_t^\\tau = \\tau A_t^1 + (1-\\tau) A_t^0",
        note: "FAST cuts discrete token count via DCT compression, while $\\pi_0$ and SmolVLA integrate a continuous velocity field $v_\\theta$ over a 50-step chunk.",
        citations: ["rt2_2023", "fast2025", "pi0_2024", "smolvla2025"]
      }
    },
    {
      id: "rtc-prefix-inpainting",
      title: "160 ms Inference Delay & RTC Prefix Inpainting",
      bridgePages: [
        {
          id: "bridge-flow-to-rtc",
          kicker: "Concept Bridge",
          title: "Stitching Action Chunks Smoothly Across 160 ms GPU Latency",
          body: "Step 2 generated a smooth individual action chunk. Now we switch views to the **RTC & VLA-FAIL** trajectory timeline to solve a real hardware systems hurdle: running a big VLA on a GPU still takes roughly `160 ms`, during which the robot arm has already executed eight commands from the previous chunk.\n\nLook at the bold black **frozen prefix** on screen. Swapping naively to the new orange chunk at $t = 160\\,\\text{ms}$ jumps both position and slope, spiking **boundary jerk** (`u/s³`) and breaking $C^1$ continuity. Next, test whether asynchronous stitching can smooth that seam without pausing the robot.",
          callout:
            "Compare naive chunk swapping against asynchronous trajectory stitching across the 160 ms inference delay seam.",
          presetPatch: { view: "rtc", arch: "pi0", chunkMode: "naive", delayMs: 160, tau: 1.0, advantageGate: false },
          visibleLayers: ["rtc"],
          focusHandles: [],
          hudIndices: [1, 2],
          autoPlay: false,
          camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
        }
      ],
      body: "On screen right now, the robot suffers a `160 ms` GPU inference delay under naive chunk swapping. Notice the jagged kink where the black committed prefix hands off to the orange chunk, sending **Boundary Jerk** soaring in the HUD and rattling real harmonic drives.\n\nA controls engineer looks at that `160 ms` delay and claims that because the first eight commands have already been sent to the motors, no asynchronous stitching strategy can cut boundary jerk by more than half at $d = 160\\,\\text{ms}$ without halting the arm. Falsify their claim across the available stitching strategies (and stress-test sharper reversals with **Target Peak**).",
      tryPrompt:
        "Falsify the engineer's claim across the `160 ms` delay seam by finding a stitching strategy that cuts boundary jerk by more than half while tracking smoothly.",
      presetPatch: { view: "rtc", arch: "pi0", chunkMode: "naive", delayMs: 160, tau: 1.0, advantageGate: false },
      visibleControls: ["chunkMode", "delayMs", "tau"],
      visibleLayers: ["rtc"],
      focusHandles: ["targetPeak"],
      hudIndices: [1, 2],
      usesClock: false,
      autoPlay: false,
      resetSimOnEnter: true,
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 },
      goal: {
        prompt: "Cut boundary jerk by more than half across the `160 ms` latency seam without halting execution.",
        hint: "Rather than jumping abruptly or linearly averaging mismatched old and new chunks, which stitcher pins the committed `0..160 ms` prefix with soft mask $W$ during flow denoising?",
        check: (sim, params) => {
          const mode = String(params.chunkMode ?? "naive") as RtcChunkMode;
          const rtc = simulateRtcTracking({
            delayMs: Number(params.delayMs ?? 160),
            chunkMode: mode,
            targetPeakY: sim.targetPeakY,
            tau: Number(params.tau ?? 1)
          });
          return mode === "rtc" && rtc.boundaryJerk < rtc.naiveBoundaryJerk * 0.5;
        },
        progressText: (sim, params) => {
          const mode = String(params.chunkMode ?? "naive") as RtcChunkMode;
          const rtc = simulateRtcTracking({
            delayMs: Number(params.delayMs ?? 160),
            chunkMode: mode,
            targetPeakY: sim.targetPeakY,
            tau: Number(params.tau ?? 1)
          });
          return `Stitcher: ${mode.toUpperCase()} · Jerk = ${rtc.boundaryJerk.toFixed(0)} vs Naive ${rtc.naiveBoundaryJerk.toFixed(0)} u/s³`;
        },
        insight:
          "Soft-masked prefix guidance freezes already-dispatched commands and smoothly bends the future flow tail."
      },
      whyExplanation:
        "You just refuted the unfixable-seam claim via RTC soft-masked prefix inpainting. By setting $W = 1$ across the already-dispatched delay prefix and tapering $W \\to 0$ over the switch horizon, RTC constrains the new ODE trajectory to extend the committed motion with continuous position and velocity ($C^1$) before bending onto the fresh target. The tradeoff is slightly slower initial turn response when delay $d$ consumes a large share of the chunk.",
      takeaway:
        "RTC freezes the in-flight delay prefix and flow-inpaints the remaining horizon for smooth C¹ transitions.",
      formalization: {
        label: "Soft-Masked Prefix-Guidance Flow (RTC)",
        formula: "v_{\\text{RTC}}(A_t^\\tau, o_t, \\tau) = (1 - W)\\, v_\\theta(A_t^\\tau, o_t, \\tau) + W\\, \\frac{A_{\\text{committed}} - A_t^\\tau}{1 - \\tau}",
        note: "Freezing actions dispatched during inference delay $d$ and decaying mask $W$ smoothly across the switch horizon removes chunk-boundary discontinuities.",
        citations: ["rtc2025", "asyncvla2026"]
      }
    },
    {
      id: "vlafail-guardrail",
      title: "VLA-FAIL: Catching Silent Hallucinations",
      bridgePages: [
        {
          id: "bridge-rtc-to-safety",
          kicker: "Concept Bridge",
          title: "Detecting Out-of-Distribution Hallucinations Without Extra Sampling",
          body: "Step 3 kept chunk handoffs silky smooth across GPU delays. Smoothness alone, however, can hide a dangerous **neural hallucination artifact**: if an unseen **out-of-distribution (OOD)** object enters the green **physical workspace zone** at the bottom of the canvas, the policy may smoothly steer straight into a collision.\n\nRunning ten duplicate rollouts to estimate uncertainty would ruin `50 Hz` speed. **VLA-FAIL** instead inspects two zero-sampling signals in one forward pass: **Last-Layer Mahalanobis Distance (LLMD)** of hidden feature $z$ and **Action Chunk Consistency (ACC)** across consecutive overlapping chunks. Next, test whether single-pass latent monitoring catches an unexpected workspace intrusion.",
          callout:
            "VLA-FAIL flags unfamiliar workspace scenes in one forward pass by combining hidden-feature distance (LLMD) with chunk overlap consistency (ACC).",
          presetPatch: { view: "rtc", arch: "pi0", chunkMode: "rtc", delayMs: 160, tau: 1.0, advantageGate: false },
          visibleLayers: ["rtc", "vlafail"],
          focusHandles: [],
          hudIndices: [2, 3, 4],
          autoPlay: false,
          camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
        }
      ],
      body: "On screen right now, the red **OOD Intruder** sits outside the green workspace lane, so the scene matches training statistics: **LLMD** stays low and the **Guardrail** HUD reads `SAFE`. Meanwhile, RTC keeps the plotted trajectory completely smooth.\n\nA skeptical colleague argues that without drawing multiple Monte Carlo action rollouts, a single forward pass cannot distinguish a familiar background clutter object outside the workspace from a dangerous OOD intrusion inside it. Test their claim with the red **OOD Intruder** handle to find the spatial regime where single-pass **VLA-FAIL** triggers a deterministic `STOP`.",
      tryPrompt:
        "Falsify the multi-rollout claim by testing where the red **OOD Intruder** causes single-pass latent monitoring to switch the **Guardrail** from `SAFE` to `STOP`.",
      presetPatch: { view: "rtc", arch: "pi0", chunkMode: "rtc", delayMs: 160, tau: 1.0, advantageGate: false },
      visibleControls: ["delayMs", "chunkMode"],
      visibleLayers: ["rtc", "vlafail"],
      focusHandles: ["intruder"],
      hudIndices: [2, 3, 4],
      usesClock: false,
      autoPlay: false,
      resetSimOnEnter: true,
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 },
      goal: {
        prompt: "Locate the workspace intrusion regime that pushes single-pass VLA-FAIL past its safety boundary into `STOP`.",
        hint: "Where must an unfamiliar object enter relative to the active green workspace zone for the VLM's covariance-whitened feature distance $\\text{LLMD}(z)$ to cross `3.0`?",
        check: (sim, params) => {
          const fail = evaluateVlaFail(
            computeIntruderNormDist(sim),
            String(params.chunkMode ?? "rtc") as RtcChunkMode,
            Number(params.delayMs ?? 160)
          );
          return fail.llmd > 3.0 && fail.stopAlert;
        },
        progressText: (sim, params) => {
          const fail = evaluateVlaFail(
            computeIntruderNormDist(sim),
            String(params.chunkMode ?? "rtc") as RtcChunkMode,
            Number(params.delayMs ?? 160)
          );
          return `LLMD = ${fail.llmd.toFixed(2)} · ACC = ${(fail.acc * 100).toFixed(0)}% · ${fail.stopAlert ? "STOP ✓" : "SAFE"}`;
        },
        insight:
          "Measuring latent distance and consecutive-chunk consistency detects OOD failures in a single forward pass with zero extra sampling."
      },
      whyExplanation:
        "You just refuted the multi-rollout requirement via single-pass Mahalanobis monitoring. Bringing an unfamiliar obstacle inside the active workspace pushed the VLM's final hidden embedding $z$ beyond `3.0` covariance-scaled standard deviations while simultaneously eroding consecutive-chunk overlap consistency (ACC). The tradeoff is calibrating the `LLMD` threshold carefully so harmless background shifts do not trigger false alarms.",
      takeaway:
        "VLA-FAIL pairs Last-Layer Mahalanobis Distance with chunk consistency to halt OOD hallucinations before execution.",
      formalization: {
        label: "Zero-Sampling OOD Guardrail (VLA-FAIL)",
        formula: "\\text{LLMD}(z) = \\sqrt{(z - \\mu)^\\top \\Sigma^{-1} (z - \\mu)}, \\qquad \\text{STOP if } \\text{LLMD} > 3.0 \\;\\lor\\; \\text{ACC} < 0.45",
        note: "Evaluating Mahalanobis distance in the VLM's final hidden state alongside $L_2$ overlap consistency across consecutive chunks triggers deterministic safety halts.",
        citations: ["vlafail2026"]
      }
    },
    {
      id: "recap-advantage-recovery",
      title: "RECAP (π*0.6): Turning Corrections Into Recovery",
      bridgePages: [
        {
          id: "bridge-safety-to-recap",
          kicker: "Concept Bridge",
          title: "From Stopping Safely to Steering Out of Trouble",
          body: "Step 4 showed how VLA-FAIL halts cleanly when a scene looks unfamiliar. Stopping avoids a crash, yet a production robot also needs to recover smoothly whenever small errors cause its motion to drift off course, without risking unstable online reinforcement learning on physical hardware.\n\n**RECAP** ($\\pi^*_{0.6}$) scores logged autonomous rollouts and human corrections offline with a learned value critic $V(o_t)$, tagging above-average recovery moves with binary advantage indicator $I_t = 1$. At deployment, **classifier-free guidance (CFG)** blends unconditioned and advantage-conditioned velocity fields. Next, test whether offline advantage conditioning can bend a drifting trajectory back onto target.",
          callout:
            "Advantage-conditioned classifier-free guidance steers flow trajectories out of drift without unstable online RL updates.",
          presetPatch: { view: "rtc", arch: "pi0", chunkMode: "rtc", delayMs: 160, tau: 1.0, advantageGate: false },
          visibleLayers: ["rtc", "vlafail", "recap"],
          focusHandles: [],
          hudIndices: [2, 3, 4],
          autoPlay: false,
          camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
        }
      ],
      body: "On screen right now, the unconditioned baseline flow trajectory (red) drifts away from the green target curve because standard imitation averages both clean demonstrations and minor errors. Without extra guidance, small deviations compound into task failure.\n\nAn ML engineer looking at that drifting red curve argues that fixing compounding drift requires running risky online policy-gradient RL directly on the physical robot, because a static offline-trained flow model cannot change its steering direction at test time. Test whether offline advantage conditioning can falsify that claim and pull the drifting trajectory back onto the green recovery path.",
      tryPrompt:
        "Falsify the online-RL-only claim by engaging offline advantage conditioning so the drifting red trajectory bends back onto the green recovery path, and inspect how flow time $\\tau$ evolves.",
      presetPatch: { view: "rtc", arch: "pi0", chunkMode: "rtc", delayMs: 160, tau: 1.0, advantageGate: false },
      visibleControls: ["advantageGate", "tau"],
      visibleLayers: ["rtc", "vlafail", "recap"],
      focusHandles: ["targetPeak", "intruder"],
      hudIndices: [2, 3, 4],
      usesClock: false,
      autoPlay: false,
      resetSimOnEnter: true,
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 },
      goal: {
        prompt: "Steer the drifting red trajectory back onto the green recovery path using offline advantage-conditioned flow guidance.",
        hint: "In classifier-free guidance $\\tilde{v}_\\theta = v_\\theta(\\cdot, \\varnothing) + w[v_\\theta(\\cdot, I_t=1) - v_\\theta(\\cdot, \\varnothing)]$, what binary condition turns on the positive-advantage recovery field?",
        check: (_sim, params) => Boolean(params.advantageGate),
        progressText: (_sim, params) =>
          Boolean(params.advantageGate)
            ? "Guided Recovery ON ✓ (CFG steering active)"
            : "Baseline Flow (unconditioned failure drift)",
        insight:
          "Classifier-free advantage guidance steers the continuous velocity field toward high-value recovery corrections without unstable RL updates."
      },
      whyExplanation:
        "You just refuted the online-RL requirement using offline classifier-free advantage guidance. Conditioning the same flow velocity field on positive-advantage labels ($I_t = 1$) and extrapolating by guidance scale $w > 0$ bent the drifting red tail cleanly onto the green recovery track. The engineering tradeoff is choosing moderate $w$: too little leaves drift uncorrected, while excessive $w$ amplifies high-frequency noise and causes oscillatory over-corrections.",
      takeaway:
        "RECAP conditions flow-matching velocity fields on binary advantage indicators to steer failing trajectories smoothly into recovery.",
      formalization: {
        label: "RECAP Classifier-Free Advantage Guidance (π*0.6)",
        formula: "\\tilde{v}_\\theta(A_t^\\tau, o_t, I_t=1) = v_\\theta(A_t^\\tau, o_t, \\varnothing) + w\\!\\left[v_\\theta(A_t^\\tau, o_t, I_t=1) - v_\\theta(A_t^\\tau, o_t, \\varnothing)\\right]",
        note: "A learned value critic $V(o_t)$ labels autonomous rollouts and human interventions with $I_t = \\mathbf{1}\\{A^\\pi(o_t, a_t) > \\epsilon\\}$, guiding the ODE cleanly toward recovery.",
        citations: ["recap2025", "pi05_2025"]
      }
    }
  ],
  masteryQuiz: [
    {
      id: "lab52-q1",
      kicker: "Concept Check",
      title: "Why Prefix-LM Sharpens Multi-Object Visual Grounding",
      question:
        "A tabletop scene contains both a green bowl and a red bowl, and the spoken prompt asks for the green bowl. A teammate argues that LLaVA's causal mask and PaliGemma's Prefix-LM mask produce identical early visual patch representations because both process the same camera image first. What is wrong with their argument?",
      options: [
        "LLaVA allows Image patches to attend forward to future Action tokens while masking Text.",
        "Under PaliGemma's Prefix-LM mask ($M_{ij} = 1$), Image patches attend bidirectionally to Text prompt words in every layer, whereas LLaVA's causal mask ($M_{ij} = \\mathbf{1}\\{i \\ge j\\}$) keeps Image tokens blind to the later prompt.",
        "Prefix-LM discards all visual patch tokens before self-attention so only text reaches the Action Expert.",
        "Causal masks always compute faster only because they skip proprioceptive joint angles."
      ],
      correctIndex: 1,
      hint: "In the `4x4` attention mask (Row reads Column), what is the value of the `(Image, Text)` cell in PaliGemma versus LLaVA?",
      explanation:
        "In a Prefix-LM, Image and Text tokens share full bidirectional attention across all transformer layers, letting visual features specialize directly to 'green bowl' immediately. In causal LLaVA, earlier Image tokens never see the prompt that follows them.",
      presetPatch: { view: "architecture", arch: "vlm", chunkMode: "naive", delayMs: 160, tau: 1.0, advantageGate: false },
      visibleLayers: ["mask"],
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
    },
    {
      id: "lab52-q2",
      kicker: "Concept Check",
      title: "Quantifying the Latency Payoff of VLM KV-Cache Isolation",
      question:
        "In a flow-matching VLA, one 3B VLM prefix pass takes $T_{\\text{VLM}} = 15\\,\\text{ms}$, one 300M Action Expert ODE step takes $T_{\\text{expert}} = 1.5\\,\\text{ms}$, and denoising uses $N_{\\text{ODE}} = 10$ steps. How does total chunk latency compare with blockwise KV-cache isolation versus without it?",
      options: [
        "Both designs take `16.5 ms` because ODE steps run in parallel across time.",
        "Blockwise isolation saves only `1.5 ms` because the Action Expert dominates FLOPs.",
        "With KV isolation, total latency is $15 + 10(1.5) = 30\\,\\text{ms}$ (`33 Hz`), whereas without isolation the VLM must re-run all `10` times, exploding latency to $10(15 + 1.5) = 165\\,\\text{ms}$ (`6 Hz`).",
        "Without KV isolation, latency drops to `15 ms` because the Action Expert is bypassed."
      ],
      correctIndex: 2,
      hint: "What do you get from $T_{\\text{VLM}} + N_{\\text{ODE}} T_{\\text{expert}}$ when the VLM runs once versus $N_{\\text{ODE}}(T_{\\text{VLM}} + T_{\\text{expert}})$ when noisy actions contaminate the cache?",
      explanation:
        "Masking `Image -> Action` and `Text -> Action` keeps VLM keys and values invariant across all `10` ODE steps, amortizing the `15 ms` VLM pass once (`30 ms` total) instead of paying it `10` times (`165 ms`).",
      presetPatch: { view: "architecture", arch: "pi0", chunkMode: "naive", delayMs: 160, tau: 1.0, advantageGate: false },
      visibleLayers: ["mask", "continuity"],
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
    },
    {
      id: "lab52-q3",
      kicker: "Concept Check",
      title: "Committed Prefix Length and RTC Masking at 50 Hz",
      question:
        "A robot streams actions at `50 Hz` ($\\Delta t = 20\\,\\text{ms}$) while GPU chunk generation takes $d = 160\\,\\text{ms}$. How many steps from the previous chunk have already been sent to the motors when the new chunk arrives, and how does RTC prevent a jerk spike at step $k_d$?",
      options: [
        "Only `1` step has been sent; RTC zeroes out motor velocities for `160 ms` before starting the new chunk.",
        "All `50` steps have already finished, so RTC linearly averages the expired chunk with the new chunk.",
        "Exactly `16` steps have been sent; RTC switches back to `5 Hz` discrete 256-bin tokens to hide the seam.",
        "Exactly $k_d = 160/20 = 8$ steps are already committed; RTC pins those `8` steps with mask $W = 1$ and tapers $W \\to 0$ over the transition band so the new flow tail extends them with $C^1$ continuity."
      ],
      correctIndex: 3,
      hint: "How many `20 ms` motor steps fit inside a `160 ms` compute delay, and what weight $W$ does RTC assign on $[0, k_d)$ versus $[k_d, k_s)$?",
      explanation:
        "At `20 ms` per step, `160 ms` of compute delay commits $k_d = 8$ irrecoverable motor commands. RTC freezes indices `[0, 8)` with $W = 1$ and smoothly decays $W \\to 0$ ahead, preventing position and slope discontinuities at the handoff seam.",
      presetPatch: { view: "rtc", arch: "pi0", chunkMode: "rtc", delayMs: 160, tau: 1.0, advantageGate: false },
      visibleLayers: ["rtc"],
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
    },
    {
      id: "lab52-q4",
      kicker: "Concept Check",
      title: "Why VLA-FAIL Needs Both LLMD and ACC",
      question:
        "During a visually familiar tabletop grasp, invisible oil on the handle causes no visual anomaly (`LLMD = 1.2 < 3.0`), yet consecutive action chunks begin disagreeing wildly (`ACC = 0.28 < 0.45`). What does VLA-FAIL output, and why is combining both signals critical?",
      options: [
        "It triggers `STOP` via the logical OR rule ($\\text{LLMD} > 3.0 \\lor \\text{ACC} < 0.45$), catching erratic in-distribution policy flip-flopping that pure visual feature distance misses.",
        "It stays `SAFE` because `LLMD` alone must exceed `3.0` before any halt can fire.",
        "It raises inference delay from `160 ms` to `500 ms` to draw ten Monte Carlo rollouts.",
        "It disables `ACC` whenever visual features match training statistics."
      ],
      correctIndex: 0,
      hint: "Inspect the logical connective (`OR` vs `AND`) inside VLA-FAIL's stopping rule $\\text{LLMD} > 3.0 \\lor \\text{ACC} < 0.45$: which failure mode does each term catch?",
      explanation:
        "LLMD catches visual OOD intrusions in the VLM embedding, while ACC catches erratic control hesitation or mode flip-flopping across consecutive chunks even in visually normal scenes. Pairing them with logical OR halts both failure families in one pass.",
      presetPatch: { view: "rtc", arch: "pi0", chunkMode: "rtc", delayMs: 160, tau: 1.0, advantageGate: false },
      visibleLayers: ["rtc", "vlafail"],
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
    },
    {
      id: "lab52-q5",
      kicker: "Concept Check",
      title: "Classifier-Free Guidance Scale Tradeoffs in RECAP",
      question:
        "In RECAP's guided velocity $\\tilde{v}_\\theta = v_\\theta(\\cdot, \\varnothing) + w[v_\\theta(\\cdot, I_t=1) - v_\\theta(\\cdot, \\varnothing)]$, an engineer argues that setting guidance scale $w$ as large as possible (say $w = 15$) always produces cleaner recovery from drift. What is the flaw in their claim?",
      options: [
        "Setting $w > 1$ turns off the positive-advantage recovery branch completely.",
        "While moderate $w > 0$ amplifies the recovery vector toward positive-advantage corrections, extreme $w$ over-extrapolates off the learned data manifold, amplifying velocity noise and causing stiff oscillatory overshoot.",
        "Guidance scale $w$ only multiplies the VLM KV-cache size and has no effect on the ODE trajectory.",
        "Setting $w = 0$ already uses `100%` of the advantage-conditioned field $v_\\theta(\\cdot, I_t=1)$."
      ],
      correctIndex: 1,
      hint: "Look at how $w$ scales the difference vector $v_\\theta(\\cdot, I_t=1) - v_\\theta(\\cdot, \\varnothing)$: what happens to estimation noise in that difference when $w$ becomes huge?",
      explanation:
        "Classifier-free guidance extrapolates linearly along the difference between positive-advantage and unconditioned velocity fields. Moderate $w$ bends drifting trajectories smoothly back onto task completion, whereas extreme $w$ magnifies approximation noise into jerky, off-manifold oscillations.",
      presetPatch: { view: "rtc", arch: "pi0", chunkMode: "rtc", delayMs: 160, tau: 1.0, advantageGate: true },
      visibleLayers: ["rtc", "vlafail", "recap"],
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
    }
  ],
  diveDeeper: [
    {
      id: "dd-52-intro-1",
      slideIds: ["intro-0-overview", "intro-1-what-is-vla"],
      title: "Action Chunking Horizon, Covariate Shift Scaling, and Staleness Tradeoffs",
      category: "architecture",
      markdown:
        "In behavioral cloning with single-step prediction ($H = 1$) and per-step error $\\epsilon$, small state errors compound over episode length $T$ into quadratic $O(\\epsilon T^2)$ covariate shift while also breaking on human pauses where zero velocity looks ambiguous. Predicting an **action chunk** $A_t = (a_t, \\dots, a_{t+H-1})$ of $H = 50$ steps at `50 Hz` reduces the number of open-loop replanning transitions by $H\\times$ and preserves smooth temporal structure across multimodal manipulation primitives [@act2023; @pi0_2024]. The engineering subtlety is choosing $H$: overly long chunks executed open-loop lag behind moving targets or unexpected contact slips, motivating receding-horizon truncation or RTC inpainting.",
      formula: "A_t = \\left(a_t, a_{t+1}, \\dots, a_{t+H-1}\\right) \\in \\mathbb{R}^{H \\times d_a}, \\qquad \\pi_\\theta(A_t \\mid I_t, L, q_t)",
      citations: ["act2023", "pi0_2024"]
    },
    {
      id: "dd-52-intro-2",
      slideId: "intro-2-attention-mask",
      title: "Prefix-LM Bidirectional Fusion vs Decoder-Only Causal Masking",
      category: "architecture",
      markdown:
        "In **PaliGemma** [@paligemma2024], image patch embeddings from SigLIP and language instruction tokens share an all-ones prefix mask $M_{ij} = 1$, allowing self-attention heads [@vaswani2017attention] to condition visual features on task words in every layer. By contrast, **LLaVA** [@llava2023] feeds projected visual tokens into a purely causal LLM where $M_{ij} = \\mathbf{1}\\{i \\ge j\\}$, so image tokens never attend to the prompt that follows them.",
      formula: "\\text{Attn}(Q, K, V) = \\operatorname{softmax}\\!\\left(\\frac{QK^\\top}{\\sqrt{d_k}} + \\log M\\right) V",
      citations: ["paligemma2024", "llava2023", "vaswani2017attention"]
    },
    {
      id: "dd-52-intro-3",
      slideId: "intro-3-kv-isolation",
      title: "Blockwise Attention Isolation for O(1) VLM Prefix Reuse",
      category: "systems",
      markdown:
        "A 3B Vision-Language backbone accounts for over `85%` of total FLOPs in a VLA forward pass, whereas a 300M Flow Action Expert runs an order of magnitude faster. Setting the upper-right attention blocks (`Image -> Action` and `Text -> Action`) to zero guarantees that VLM keys and values $(K_{\\text{VLM}}, V_{\\text{VLM}})$ are invariant across ODE integration steps $\\tau_0, \\dots, \\tau_K$, amortizing VLM prefill cost once per observation [@pi0_2024; @smolvla2025].",
      formula: "K_{\\text{VLM}}(\\tau_k) = K_{\\text{VLM}}(o_t) \\;\\forall\\, k \\implies T_{\\text{total}} = T_{\\text{VLM}} + N_{\\text{ODE}}\\,T_{\\text{expert}}",
      citations: ["pi0_2024", "smolvla2025"]
    },
    {
      id: "dd-52-intro-4",
      slideId: "intro-4-tokens-vs-flow",
      title: "256-Bin Uniform Quantization vs FAST DCT Compression",
      category: "theory",
      markdown:
        "**RT-2** [@rt2_2023] and **OpenVLA** [@openvla2024] quantize each normalized degree of freedom uniformly into `256` vocabulary tokens, yielding per-step quantization noise variance $\\Delta^2 / 12$ and forcing $7 \\times H$ slow sequential autoregressive steps per chunk. **FAST** [@fast2025] applies a Type-II Discrete Cosine Transform (DCT) across time and encodes sparse spectral coefficients with BPE, compressing high-rate `50 Hz` chunks by roughly $8\\times$ while retaining autoregressive compatibility.",
      formula: "a_{\\text{bin}} = \\operatorname{round}\\!\\left(\\frac{\\operatorname{clip}(a,-1,1)+1}{2}\\cdot 255\\right), \\qquad c_k = \\sum_{n=0}^{H-1} a_n \\cos\\!\\left(\\frac{\\pi k(n+0.5)}{H}\\right)",
      citations: ["rt2_2023", "openvla2024", "fast2025"]
    },
    {
      id: "dd-52-intro-5",
      slideId: "intro-5-rtc-seam",
      title: "Inference Delay Discontinuities and Boundary Jerk Scaling",
      category: "systems",
      markdown:
        "When a robot executes actions at period $\\Delta t = 20\\,\\text{ms}$ (`50 Hz`) while policy inference requires delay $d = 160\\,\\text{ms}$, $k_d = \\lceil d / \\Delta t \\rceil = 8$ actions from chunk $A^{(n-1)}$ have already been dispatched before chunk $A^{(n)}$ arrives. Switching naively at step $k_d$ produces a step jump $\\Delta a$ whose discrete third derivative (jerk) scales as $\\Delta a / \\Delta t^3$, exciting structural resonances in harmonic-drive arms [@rtc2025].",
      formula: "j_{\\text{seam}} \\approx \\frac{\\left|a_{k_d}^{(n)} - 3a_{k_d-1}^{(n-1)} + 3a_{k_d-2}^{(n-1)} - a_{k_d-3}^{(n-1)}\\right|}{\\Delta t^3}",
      citations: ["rtc2025", "asyncvla2026"]
    },
    {
      id: "dd-52-intro-6",
      slideId: "intro-6-rtc-inpaint",
      title: "Soft-Masked Prefix Guidance as Continuous-Time Inpainting",
      category: "theory",
      markdown:
        "**Real-Time Action Chunking (RTC)** [@rtc2025] formulates asynchronous chunk stitching as conditional flow inpainting. Over the already-committed prefix indices $[0, k_d)$, mask weight $W_i = 1$ enforces exact agreement with dispatched actions; across the transition band $[k_d, k_s)$, $W_i$ decays smoothly to `0` so the vector field transitions cleanly into the freshly conditioned policy $v_\\theta(A_t^\\tau, o_t, \\tau)$ without gradient blowup as $\\tau \\to 1$.",
      formula: "v_{\\text{RTC}} = (1 - W)\\,v_\\theta(A_t^\\tau, o_t, \\tau) + W\\,\\frac{A_{\\text{committed}} - A_t^\\tau}{\\max(1 - \\tau,\\, \\epsilon)}",
      citations: ["rtc2025"]
    },
    {
      id: "dd-52-intro-7",
      slideId: "intro-7-vlafail-recap",
      title: "Zero-Sampling OOD Detection and Advantage-Guided Recovery",
      category: "systems",
      markdown:
        "Combining **VLA-FAIL** [@vlafail2026] with **RECAP** [@recap2025] forms a two-layer operational safety stack. When hidden states stay within training support yet drift begins, RECAP's classifier-free advantage guidance steers the continuous ODE smoothly toward high-value recovery paths. When an unseen workspace intrusion drives Mahalanobis distance $\\text{LLMD}(z) > 3.0$ or collapses chunk consistency $\\text{ACC} < 0.45$, VLA-FAIL halts execution immediately in a single pass.",
      formula: "\\text{LLMD}(z) = \\sqrt{(z - \\mu)^\\top \\Sigma^{-1}(z - \\mu)}, \\qquad I_t = \\mathbf{1}\\{A^\\pi(o_t, a_t) > \\epsilon\\}",
      citations: ["vlafail2026", "recap2025", "pi05_2025"]
    },
    {
      id: "dd-52-step-1",
      slideId: "prefix-lm-vs-causal",
      title: "Why Bidirectional Prefix Attention Sharpens Visual Grounding",
      category: "architecture",
      markdown:
        "In robotic manipulation, the same camera image supports dozens of valid grasps depending on the spoken prompt. Under a causal mask (**LLaVA** [@llava2023]), early visual tokens cannot query prompt words, forcing language tokens to pull all spatial localization through narrow late-layer cross-attention. **PaliGemma**'s [@paligemma2024] bidirectional Prefix-LM lets every image patch attend to every instruction word across all transformer layers, improving fine object disambiguation.",
      formula: "\\forall\\, i \\in \\mathcal{I}_{\\text{img}},\\; j \\in \\mathcal{I}_{\\text{txt}}: \\quad M_{ij}^{\\text{Prefix}} = 1, \\quad M_{ij}^{\\text{Causal}} = 0",
      citations: ["paligemma2024", "llava2023"]
    },
    {
      id: "dd-52-bridge-2",
      slideId: "bridge-mask-to-flow",
      title: "From Diffusion SDEs to Straight-Path Conditional Flow Matching",
      category: "theory",
      markdown:
        "While **Diffusion Policy** [@chi2023diffusion] denoises curved stochastic reverse SDE trajectories, **Conditional Flow Matching** [@lipman2023] trains a velocity network $v_\\theta$ along straight optimal-transport interpolants $A_t^\\tau = \\tau A_t^1 + (1 - \\tau)A_t^0$. Straighter vector fields incur far lower Euler ODE integration error, letting $\\pi_0$ [@pi0_2024], **SmolVLA** [@smolvla2025], and **GR00T N1** [@groot2025] generate smooth `50 Hz` chunks in `5` to `10` steps.",
      formula: "\\frac{d A_t^\\tau}{d\\tau} = v_\\theta(A_t^\\tau, o_t, \\tau), \\qquad A_t^0 \\sim \\mathcal{N}(0, I), \\quad \\tau \\in [0, 1]",
      citations: ["chi2023diffusion", "lipman2023", "pi0_2024", "smolvla2025", "groot2025"]
    },
    {
      id: "dd-52-step-2",
      slideId: "quantization-vs-flow",
      title: "Mixture-of-Experts Split Between VLM Backbone and Action Expert",
      category: "architecture",
      markdown:
        "In $\\pi_0$ [@pi0_2024] and **SmolVLA** [@smolvla2025], proprioception and noisy action tokens pass through dedicated **Action Expert** MLP and projection weights while still sharing self-attention over the cached VLM keys and values. Separating weights prevents continuous motor-control gradients from degrading web-pretrained vision-language semantics, preserving open-world instruction following while learning high-frequency dexterity.",
      formula: "\\mathcal{L}_{\\text{CFM}}(\\theta) = \\mathbb{E}_{\\tau, A_t^0, A_t^1}\\!\\left[\\left\\| v_{\\theta_{\\text{exp}}}\\!\\left(A_t^\\tau, K_{\\text{VLM}}, V_{\\text{VLM}}, \\tau\\right) - (A_t^1 - A_t^0) \\right\\|^2\\right]",
      citations: ["pi0_2024", "smolvla2025", "pi05_2025"]
    },
    {
      id: "dd-52-bridge-3",
      slideId: "bridge-flow-to-rtc",
      title: "Why Temporal Ensembling Fails Under Fast Target Changes",
      category: "systems",
      markdown:
        "A common alternative to naive switching is **temporal ensembling** [@act2023], which averages overlapping predictions from old and new chunks. When the target moves suddenly or demonstrations split into two modes, averaging an outdated chunk with a newly updated chunk adds lag and can steer straight between two valid paths. **RTC** [@rtc2025] avoids linear averaging across modes by guiding one coherent denoised sample directly from the frozen prefix.",
      formula: "W_i = \\begin{cases} 1, & 0 \\le i < k_d \\\\ \\exp\\!\\left(-\\frac{i - k_d}{\\sigma_s}\\right), & k_d \\le i < k_s \\\\ 0, & i \\ge k_s \\end{cases}",
      citations: ["act2023", "rtc2025"]
    },
    {
      id: "dd-52-step-3",
      slideId: "rtc-prefix-inpainting",
      title: "Asynchronous Dual-Rate Deployment With RTC and AsyncVLA",
      category: "systems",
      markdown:
        "Pairing **RTC** [@rtc2025] with **AsyncVLA** [@asyncvla2026] decouples slow cloud or onboard GPU chunk generation (`100` to `200 ms`) from a deterministic `100 Hz` low-level tracking loop. While the low-level controller streams steps $0 \\dots k_d-1$ from the active buffer, the asynchronous inference worker inpaints the next chunk anchored to those exact committed steps so handoffs remain $C^1$-smooth even under variable network jitter.",
      formula: "A_{\\text{exec}}(t) = A^{(n-1)}_{t} \\;\\text{for } t < t_n + d, \\qquad A_{\\text{exec}}(t) = A^{(n)}_{t} \\;\\text{for } t \\ge t_n + d",
      citations: ["rtc2025", "asyncvla2026"]
    },
    {
      id: "dd-52-bridge-4",
      slideId: "bridge-rtc-to-safety",
      title: "Covariance Whitening Inside Last-Layer Mahalanobis Distance",
      category: "theory",
      markdown:
        "Plain Euclidean distance $\\|z - \\mu\\|_2$ misjudges visual anomalies because high-variance background directions dominate low-variance task-critical directions. **VLA-FAIL** [@vlafail2026] whitens the VLM's final hidden embedding using the regularized empirical training covariance $\\Sigma + \\epsilon I$, computing the Mahalanobis distance $\\text{LLMD}(z)$ in dimensionless standard-deviation units so subtle workspace intrusions stand out cleanly.",
      formula: "\\text{LLMD}(z) = \\sqrt{(z - \\mu)^\\top (\\Sigma + \\epsilon I)^{-1} (z - \\mu)}",
      citations: ["vlafail2026"]
    },
    {
      id: "dd-52-step-4",
      slideId: "vlafail-guardrail",
      title: "Complementarity of Latent Feature Drift (LLMD) and Chunk Agreement (ACC)",
      category: "systems",
      markdown:
        "Visual OOD detectors catch novel objects via $\\text{LLMD}(z)$, yet a robot can also fail in visually familiar scenes due to unseen friction, jammed grasps, or policy mode flip-flopping. **Action Chunk Consistency (ACC)** measures normalized $L_2$ agreement across the temporal overlap of successive chunks $A^{(n-1)}$ and $A^{(n)}$ [@vlafail2026]. Combining $\\text{LLMD} > 3.0 \\lor \\text{ACC} < 0.45$ flags both perceptual surprises and erratic control hesitation in a single pass.",
      formula: "\\text{ACC} = \\exp\\!\\left(-\\frac{1}{\\sigma_a^2} \\left\\| A^{(n)}_{0:L} - A^{(n-1)}_{s:s+L} \\right\\|_2^2\\right)",
      citations: ["vlafail2026"]
    },
    {
      id: "dd-52-bridge-5",
      slideId: "bridge-safety-to-recap",
      title: "Advantage Estimation From Offline Value Critics Without Online Instability",
      category: "theory",
      markdown:
        "Running policy-gradient RL directly on a multi-billion-parameter VLA destabilizes pretrained representations and risks hardware collisions. **RECAP** [@recap2025] instead trains a separate value function $V_\\psi(o_t)$ on logged rollouts and human interventions, computing empirical advantages $A^\\pi(o_t, a_t) = R_t - V_\\psi(o_t)$. Thresholding positive advantages into a binary condition $I_t \\in \\{0, 1\\}$ turns RL improvement into stable supervised conditional flow matching.",
      formula: "I_t = \\mathbf{1}\\!\\left\\{R_t - V_\\psi(o_t) > \\epsilon\\right\\}, \\qquad \\mathcal{L}_{\\text{RECAP}} = \\mathbb{E}\\!\\left[\\left\\|v_\\theta(A_t^\\tau, o_t, I_t, \\tau) - (A_t^1 - A_t^0)\\right\\|^2\\right]",
      citations: ["recap2025", "pi05_2025"]
    },
    {
      id: "dd-52-step-5",
      slideId: "recap-advantage-recovery",
      title: "Classifier-Free Guidance Scale Tradeoffs in Continuous Control",
      category: "architecture",
      markdown:
        "During training, **RECAP** [@recap2025] randomly drops the advantage indicator $I_t \\to \\varnothing$ so one velocity network represents both unconditional baseline behavior and positive-advantage recovery. At deployment, setting guidance scale $w > 0$ extrapolates along $v_\\theta(\\cdot, I_t=1) - v_\\theta(\\cdot, \\varnothing)$. Moderate $w$ bends drifting trajectories briskly back to task completion, whereas excessive $w$ can over-amplify noise and induce stiff oscillatory corrections.",
      formula: "\\tilde{v}_\\theta = (1 - w)\\,v_\\theta(A_t^\\tau, o_t, \\varnothing, \\tau) + w\\,v_\\theta(A_t^\\tau, o_t, I_t=1, \\tau)",
      citations: ["recap2025", "pi05_2025"]
    }
  ],
  initSim(): VlaSimState {
    return {
      selectedBlock: 3, // Highlight Action Expert row initially
      waveFreq: 1.6,
      waveAmp: 0.85,
      targetPeakY: 0.65,
      intruderXNorm: 0.15,
      intruderYNorm: 0.32,
      matrixBoxes: [],
      pillBoxes: [],
      cachedShowBottom: false
    };
  },
  resetSim(sim: VlaSimState) {
    sim.selectedBlock = 3;
    sim.waveFreq = 1.6;
    sim.waveAmp = 0.85;
    sim.targetPeakY = 0.65;
    sim.intruderXNorm = 0.15;
    sim.intruderYNorm = 0.32;
    sim.cachedShowBottom = false;
  },
  getHud(sim: VlaSimState, params: LabParams): HudMetric[] {
    const arch = String(params.arch ?? "pi0") as VlaArchId;
    const delayMs = Number(params.delayMs ?? 160);
    const chunkMode = String(params.chunkMode ?? "rtc") as RtcChunkMode;
    const tau = Number(params.tau ?? 1);

    const maskSpec = buildVlaAttentionMask(arch);
    const rtc = simulateRtcTracking({ delayMs, chunkMode, targetPeakY: sim.targetPeakY, tau });
    const fail = evaluateVlaFail(computeIntruderNormDist(sim), chunkMode, delayMs);

    return [
      { label: "Backbone", value: arch.toUpperCase(), tone: "purple" },
      { label: "Control Rate", value: `${maskSpec.controlHz}`, unit: "Hz", tone: "blue" },
      {
        label: "Boundary Jerk",
        value: rtc.boundaryJerk.toFixed(0),
        unit: "u/s³",
        tone: chunkMode === "rtc" ? "green" : "orange"
      },
      {
        label: "LLMD (OOD)",
        value: fail.llmd.toFixed(2),
        tone: fail.stopAlert ? "red" : "green"
      },
      {
        label: "Guardrail",
        value: fail.stopAlert ? "STOP" : "SAFE",
        tone: fail.stopAlert ? "red" : "green"
      }
    ];
  },
  getHandles(safe: SafeRect, state): DragHandle[] {
    const inner = computeLab52Inner(safe);

    const view = String(state.params.view ?? "architecture");
    if (view === "architecture") {
      if (!hasLayer(state, "continuity")) return [];
      const panels = computeResponsiveTwoPanels(inner, true, true, {
        pad: 0,
        gap: 10,
        leftFrac: 0.55,
        topFrac: 0.55,
        minSideBySideW: 560
      });
      const rBox = panels.right;
      const waveTop = rBox.y + (rBox.h < 150 ? 22 : 30);
      const waveH = Math.max(32, rBox.h - (rBox.h < 150 ? 58 : 82));
      const hx = rBox.x + clamp((state.sim.waveFreq - 0.8) / 2.2, 0.1, 0.9) * rBox.w;
      const hy = waveTop + clamp(1 - (state.sim.waveAmp - 0.4) / 0.8, 0.15, 0.85) * waveH;
      const handles: DragHandle[] = [
        {
          id: "wave",
          x: hx,
          y: hy,
          radius: 8,
          label: `Wave ${state.sim.waveFreq.toFixed(1)}Hz`
        }
      ];
      return handles.filter((h) => isHandleFocused(state, h.id));
    }

    // RTC view: Target Peak handle + OOD Intruder handle
    const showVlafail = hasLayer(state, "vlafail");
    const showRecap = hasLayer(state, "recap");
    const showBottom = showVlafail || showRecap;
    state.sim.cachedShowBottom = showBottom;
    const rtcPanels = computeResponsiveTwoPanels(inner, true, showBottom, {
      pad: 0,
      gap: 10,
      topFrac: 0.58,
      minSideBySideW: 99999
    });
    const topBox = rtcPanels.left;
    const laneBox = rtcPanels.right;

    const plotX = topBox.x + (topBox.w < 360 ? 20 : 34);
    const plotW = Math.max(80, topBox.w - (topBox.w < 360 ? 32 : 52));
    const topPlotY = topBox.y + (topBox.h < 160 ? 20 : 28);
    const topPlotH = Math.max(48, topBox.h - (topBox.h < 160 ? 40 : 52));
    const peakX = plotX + (0.68 / 1.2) * plotW;
    const peakY = topPlotY + topPlotH * 0.5 - state.sim.targetPeakY * (topPlotH * 0.36);

    const allHandles: DragHandle[] = [
      {
        id: "targetPeak",
        x: clamp(peakX, plotX + 18, plotX + plotW - 18),
        y: clamp(peakY, topPlotY + 14, topPlotY + topPlotH - 14),
        radius: 8,
        label: "Target Peak"
      }
    ];
    if (showVlafail) {
      allHandles.push({
        id: "intruder",
        x: laneBox.x + clamp(state.sim.intruderXNorm, 0.08, 0.92) * laneBox.w,
        y: laneBox.y + clamp(state.sim.intruderYNorm, 0.22, 0.84) * laneBox.h,
        radius: 9,
        label: "OOD Intruder"
      });
    }
    return allHandles.filter((h) => isHandleFocused(state, h.id));
  },
  onDrag(handleId: string, ctx: PointerCtx, sim: VlaSimState) {
    const inner = computeLab52Inner(ctx.safe);

    if (handleId === "wave") {
      const panels = computeResponsiveTwoPanels(inner, true, true, {
        pad: 0,
        gap: 10,
        leftFrac: 0.55,
        topFrac: 0.55,
        minSideBySideW: 560
      });
      const rBox = panels.right;
      const waveH = Math.max(32, rBox.h - (rBox.h < 150 ? 58 : 82));
      sim.waveFreq = clamp(sim.waveFreq + (ctx.dx / Math.max(40, rBox.w)) * 2.2, 0.8, 3.0);
      sim.waveAmp = clamp(sim.waveAmp - (ctx.dy / waveH) * 0.8, 0.4, 1.2);
    } else if (handleId === "targetPeak") {
      const rtcPanels = computeResponsiveTwoPanels(inner, true, sim.cachedShowBottom, {
        pad: 0,
        gap: 10,
        topFrac: 0.58,
        minSideBySideW: 99999
      });
      const topPlotH = Math.max(48, rtcPanels.left.h - (rtcPanels.left.h < 160 ? 40 : 52));
      sim.targetPeakY = clamp(sim.targetPeakY - ctx.dy / (topPlotH * 0.36), -0.82, 0.82);
    } else if (handleId === "intruder") {
      const rtcPanels = computeResponsiveTwoPanels(inner, true, sim.cachedShowBottom, {
        pad: 0,
        gap: 10,
        topFrac: 0.58,
        minSideBySideW: 99999
      });
      const laneBox = rtcPanels.right;
      sim.intruderXNorm = clamp(sim.intruderXNorm + ctx.dx / Math.max(40, laneBox.w), 0.08, 0.92);
      sim.intruderYNorm = clamp(sim.intruderYNorm + ctx.dy / Math.max(30, laneBox.h), 0.22, 0.84);
    }
  },
  onClick(ctx: PointerCtx, sim: VlaSimState) {
    const view = String(ctx.params.view ?? "architecture");
    if (view !== "architecture") return false;
    for (const b of sim.matrixBoxes) {
      if (ctx.x >= b.x && ctx.x <= b.x + b.w && ctx.y >= b.y && ctx.y <= b.y + b.h) {
        sim.selectedBlock = b.row;
        return true;
      }
    }
    for (const p of sim.pillBoxes) {
      if (ctx.x >= p.x && ctx.x <= p.x + p.w && ctx.y >= p.y && ctx.y <= p.y + p.h) {
        sim.selectedBlock = p.idx;
        return true;
      }
    }
    return false;
  },
  draw(ctx: CanvasRenderingContext2D, safe: SafeRect, state) {
    const pad = safe.w < 460 || safe.h < 340 ? 8 : 16;
    const view = String(state.params.view ?? "architecture");
    const arch = String(state.params.arch ?? "pi0") as VlaArchId;
    const delayMs = Number(state.params.delayMs ?? 160);
    const chunkMode = String(state.params.chunkMode ?? "rtc") as RtcChunkMode;
    const tau = Number(state.params.tau ?? 1);
    const advantageGate = Boolean(state.params.advantageGate);

    const showContinuity = hasLayer(state, "continuity");
    const showVlafail = hasLayer(state, "vlafail");
    const showRecap = hasLayer(state, "recap");

    const inner = drawPanelFrame(
      ctx,
      safe.x + pad,
      safe.y + pad,
      safe.w - pad * 2,
      safe.h - pad * 2,
      view === "architecture"
        ? showContinuity
          ? "VLM → Tokenized VLA → Flow-Matching Blockwise Attention"
          : "VLM Blockwise Attention Mask (Prefix-LM vs Causal)"
        : showRecap
          ? "Real-Time Chunking, VLA-FAIL & RECAP Advantage Recovery"
          : showVlafail
            ? "Real-Time Action Chunking (RTC) & VLA-FAIL OOD Guardrail"
            : "Real-Time Action Chunking (RTC) Prefix Inpainting",
      view === "architecture"
        ? `${arch.toUpperCase()} · Click any token or matrix row`
        : `d = ${delayMs} ms · Mode: ${chunkMode.toUpperCase()}`,
      PALETTE.purple
    );

    const innerBounds = { x: inner.x + 2, y: inner.y + 2, w: Math.max(60, inner.w - 4), h: Math.max(60, inner.h - 4) };

    if (view === "architecture") {
      const maskSpec = buildVlaAttentionMask(arch);
      const blocks = maskSpec.blocks;
      const sel = clamp(state.sim.selectedBlock, 0, 3);

      const panels = computeResponsiveTwoPanels(inner, true, showContinuity, {
        pad: 0,
        gap: 10,
        leftFrac: 0.55,
        topFrac: 0.55,
        minSideBySideW: 560
      });
      const leftBox = panels.left;
      const rightBox = panels.right;
      const compactLeft = leftBox.h < 220 || leftBox.w < 340;

      // 1. Token Pipeline Flow Pills at Top-Left
      const pillH = compactLeft ? 26 : 34;
      const pillY = leftBox.y + (compactLeft ? 14 : 18);
      const pillW = Math.min(showContinuity && !panels.stacked ? 92 : 120, Math.max(40, (leftBox.w - 20) / 4));
      const gap = Math.max(4, (leftBox.w - pillW * 4) / 3);
      state.sim.pillBoxes = [];

      blocks.forEach((b, i) => {
        const px = leftBox.x + i * (pillW + gap);
        const activeRow = sel === i;
        const canAttendFromSel = maskSpec.matrix[sel][i] > 0;
        drawRoundedBox(ctx, px, pillY - pillH * 0.42, pillW, pillH, 7, {
          fill: activeRow ? `${b.color}22` : canAttendFromSel ? "#f8fafc" : "#ffffff",
          stroke: activeRow ? b.color : canAttendFromSel ? PALETTE.ink : PALETTE.line,
          lineWidth: activeRow ? 2.2 : 1.2
        });
        ctx.font = compactLeft
          ? '700 9.5px Inter, ui-sans-serif, sans-serif'
          : '700 10.5px Inter, ui-sans-serif, sans-serif';
        ctx.fillStyle = b.color;
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillText(b.shortLabel, px + pillW * 0.5, compactLeft ? pillY - 3 : pillY - 4);
        ctx.font = compactLeft ? '500 8.5px ui-monospace, monospace' : '500 9.5px ui-monospace, monospace';
        ctx.fillStyle = PALETTE.sub;
        ctx.fillText(`${b.tokens} tok`, px + pillW * 0.5, compactLeft ? pillY + 7 : pillY + 10);
        state.sim.pillBoxes.push({ x: px, y: pillY - pillH * 0.42, w: pillW, h: pillH, idx: i });

        if (i < 3) {
          drawArrow(ctx, px + pillW + 2, pillY + 2, px + pillW + gap - 2, pillY + 2, {
            color: PALETTE.mute,
            lineWidth: 1.4,
            headLen: 5
          });
        }
      });

      // Attention arrows from selected block -> allowed key blocks
      const arcStartY = pillY + pillH * 0.58 + 2;
      const arcDipY = arcStartY + (compactLeft ? 13 : 22);
      blocks.forEach((b, col) => {
        const weight = maskSpec.matrix[sel][col];
        if (weight > 0 && col !== sel) {
          const sx = leftBox.x + sel * (pillW + gap) + pillW * 0.5;
          const tx = leftBox.x + col * (pillW + gap) + pillW * 0.5;
          ctx.save();
          ctx.beginPath();
          ctx.moveTo(sx, arcStartY);
          ctx.quadraticCurveTo((sx + tx) * 0.5, arcDipY, tx, arcStartY);
          ctx.strokeStyle = blocks[sel].color;
          ctx.lineWidth = weight === 1 ? 2 : 1.4;
          if (weight < 1) ctx.setLineDash([4, 3]);
          ctx.stroke();
          ctx.restore();
        }
      });

      // 2. Interactive 4x4 Blockwise Attention Mask Matrix
      const topReserve = compactLeft ? 62 : 84;
      const botReserve = compactLeft ? 22 : 30;
      const matSize = Math.max(52, Math.min(leftBox.w - 68, leftBox.h - topReserve - botReserve));
      const cell = matSize / 4;
      const matX = leftBox.x + Math.max(54, (leftBox.w - matSize) * 0.5 + 22);
      const matY = leftBox.y + topReserve;
      state.sim.matrixBoxes = [];

      ctx.font = compactLeft ? '600 8.5px ui-monospace, monospace' : '600 10px ui-monospace, monospace';
      ctx.fillStyle = PALETTE.sub;
      ctx.textAlign = "center";
      ctx.fillText("ROW READS COLUMN (KV-CACHE) →", matX + matSize * 0.5, matY - (compactLeft ? 16 : 22));

      for (let r = 0; r < 4; r++) {
        // Row header (clickable)
        const ry = matY + r * cell;
        const isSel = r === sel;
        drawPillLabel(ctx, blocks[r].shortLabel, matX - 6, ry + cell * 0.5, {
          align: "right",
          color: isSel ? blocks[r].color : PALETTE.ink,
          bg: isSel ? `${blocks[r].color}18` : PALETTE.white,
          border: isSel ? blocks[r].color : PALETTE.line,
          font: compactLeft ? '600 8.8px ui-monospace, monospace' : '600 10px ui-monospace, monospace',
          padX: compactLeft ? 5 : 7,
          padY: compactLeft ? 2 : 3,
          bounds: leftBox
        });
        state.sim.matrixBoxes.push({ x: leftBox.x, y: ry, w: matX - leftBox.x + matSize, h: cell, row: r });

        // Column header
        ctx.font = compactLeft ? '600 8.5px ui-monospace, monospace' : '600 10px ui-monospace, monospace';
        ctx.fillStyle = blocks[r].color;
        ctx.textAlign = "center";
        ctx.fillText(blocks[r].shortLabel, matX + r * cell + cell * 0.5, matY - (compactLeft ? 6 : 8));

        for (let c = 0; c < 4; c++) {
          const cx = matX + c * cell;
          const val = maskSpec.matrix[r][c];
          const rowActive = r === sel;

          drawRoundedBox(ctx, cx + 1.5, ry + 1.5, cell - 3, cell - 3, 5, {
            fill:
              val === 1
                ? `${blocks[r].color}${rowActive ? "38" : "20"}`
                : val > 0
                ? `${blocks[r].color}15`
                : "#f8fafc",
            stroke: rowActive ? blocks[r].color : PALETTE.line,
            lineWidth: rowActive ? 1.8 : 1
          });

          // Causal lower-triangle hatch visual when val === 0.7
          if (val > 0 && val < 1) {
            ctx.save();
            ctx.beginPath();
            ctx.moveTo(cx + 4, ry + 4);
            ctx.lineTo(cx + cell - 4, ry + cell - 4);
            ctx.lineTo(cx + 4, ry + cell - 4);
            ctx.closePath();
            ctx.fillStyle = `${blocks[r].color}30`;
            ctx.fill();
            ctx.restore();
          }

          ctx.font = cell < 36 ? '700 8px ui-monospace, monospace' : '700 9.5px ui-monospace, monospace';
          ctx.fillStyle = val === 0 ? PALETTE.mute : PALETTE.ink;
          ctx.textAlign = "center";
          ctx.textBaseline = "middle";
          ctx.fillText(
            cell < 44
              ? val === 1
                ? "BI"
                : val > 0
                ? "CAUS"
                : "×"
              : val === 1
              ? "BIDIR"
              : val > 0
              ? "CAUSAL"
              : "MASKED",
            cx + cell * 0.5,
            ry + cell * 0.5
          );
        }
      }

      // Rule summary caption under matrix (bounded strictly inside leftBox)
      const capY = Math.min(leftBox.y + leftBox.h - 11, matY + matSize + 14);
      const shortTitle =
        arch === "pi0"
          ? "π0 / SmolVLA"
          : arch === "rt2"
          ? "RT-2 / OpenVLA"
          : arch === "llava"
          ? "LLaVA Causal VLM"
          : "PaliGemma Prefix-LM";
      drawPillLabel(
        ctx,
        `${shortTitle} · ${maskSpec.quantizationMode}`,
        leftBox.x + leftBox.w * 0.5,
        capY,
        {
          color: PALETTE.ink,
          border: PALETTE.line,
          font: '600 9px ui-monospace, SFMono-Regular, Menlo, monospace',
          bounds: leftBox
        }
      );

      // 3. Right/Bottom Panel: Continuity Wave Quantization Comparison (Flow vs 256-bin vs FAST DCT)
      if (showContinuity) {
        drawRoundedBox(ctx, rightBox.x, rightBox.y, rightBox.w, rightBox.h, 12, {
          fill: "#f8fafc",
          stroke: PALETTE.line,
          lineWidth: 1.2
        });

        const compactRight = rightBox.h < 150 || rightBox.w < 300;
        ctx.font = compactRight
          ? '700 10px Inter, ui-sans-serif, sans-serif'
          : '700 11px Inter, ui-sans-serif, sans-serif';
        ctx.fillStyle = PALETTE.ink;
        ctx.textAlign = "left";
        ctx.fillText(
          rightBox.w < 310 ? "Action Chunk Continuity" : "Action Chunk Continuity Comparison",
          rightBox.x + 12,
          rightBox.y + (compactRight ? 14 : 18),
          Math.max(80, rightBox.w - 24)
        );

        const quant = evaluateActionQuantization(state.sim.waveAmp, state.sim.waveFreq, 48);
        const qPadX = 12;
        const qX = rightBox.x + qPadX;
        const qW = Math.max(40, rightBox.w - qPadX * 2);
        const qTop = rightBox.y + (compactRight ? 24 : 32);
        const legendReserve = compactRight ? 38 : 50;
        const qH = Math.max(30, rightBox.h - (compactRight ? 24 : 32) - legendReserve);
        const qMidY = qTop + qH * 0.5;

        // Zero baseline
        ctx.beginPath();
        ctx.moveTo(qX, qMidY);
        ctx.lineTo(qX + qW, qMidY);
        ctx.strokeStyle = PALETTE.line;
        ctx.lineWidth = 1;
        ctx.stroke();

        const scaleY = qH * 0.42;
        const plotSeries = (arr: number[], color: string, lw: number, stepStair = false) => {
          ctx.save();
          ctx.beginPath();
          for (let i = 0; i < arr.length; i++) {
            const px = qX + (i / (arr.length - 1)) * qW;
            const py = qMidY - arr[i] * scaleY;
            if (i === 0) ctx.moveTo(px, py);
            else if (stepStair) {
              const prevPy = qMidY - arr[i - 1] * scaleY;
              ctx.lineTo(px, prevPy);
              ctx.lineTo(px, py);
            } else {
              ctx.lineTo(px, py);
            }
          }
          ctx.strokeStyle = color;
          ctx.lineWidth = lw;
          ctx.stroke();
          ctx.restore();
        };

        // Draw 256-bin staircase (orange), FAST DCT (purple), Continuous Flow (blue)
        plotSeries(quant.bin256, PALETTE.orange, 1.8, true);
        plotSeries(quant.fastDct, PALETTE.purple, 1.6, false);
        plotSeries(quant.continuous, PALETTE.blue, 2.3, false);

        // Wrapped pill row legend cleanly bounded inside rightBox
        drawPillRow(
          ctx,
          [
            {
              text: rightBox.w < 300 ? "Flow ODE" : "Flow ODE (Cont.)",
              color: PALETTE.blue,
              border: `${PALETTE.blue}55`,
              bg: "#ffffff"
            },
            {
              text: rightBox.w < 300 ? `256b ${quant.bin256Rmse.toFixed(3)}` : `256-Bin RMSE ${quant.bin256Rmse.toFixed(4)}`,
              color: PALETTE.orange,
              border: `${PALETTE.orange}55`,
              bg: "#ffffff"
            },
            {
              text: `FAST DCT (${quant.fastCompressionRatio}×)`,
              color: PALETTE.purple,
              border: `${PALETTE.purple}55`,
              bg: "#ffffff"
            }
          ],
          rightBox.x + 8,
          qTop + qH + 13,
          Math.max(80, rightBox.w - 16),
          { align: "center", font: '600 9px ui-monospace, SFMono-Regular, Menlo, monospace', rowH: 18 }
        );
      }
    } else {
      // VIEW 2: Real-Time Action Chunking (RTC) + VLA-FAIL Intruder Lane + RECAP Recovery
      const rtc = simulateRtcTracking({
        delayMs,
        chunkMode,
        targetPeakY: state.sim.targetPeakY,
        tau
      });
      const fail = evaluateVlaFail(computeIntruderNormDist(state.sim), chunkMode, delayMs);

      const showBottom = showVlafail || showRecap;
      state.sim.cachedShowBottom = showBottom;
      const rtcPanels = computeResponsiveTwoPanels(inner, true, showBottom, {
        pad: 0,
        gap: 10,
        topFrac: 0.58,
        minSideBySideW: 99999
      });
      const topBox = rtcPanels.left;
      const laneBox = rtcPanels.right;

      const plotX = topBox.x + (topBox.w < 360 ? 20 : 34);
      const plotW = Math.max(80, topBox.w - (topBox.w < 360 ? 32 : 52));
      const topPlotY = topBox.y + (topBox.h < 160 ? 20 : 28);
      const topPlotH = Math.max(48, topBox.h - (topBox.h < 160 ? 40 : 52));
      const midY = topPlotY + topPlotH * 0.5;
      const yScale = topPlotH * 0.36;
      const maxT = 1.2;
      const toPxX = (t: number) => plotX + (t / maxT) * plotW;
      const toPxY = (v: number) => midY - v * yScale;

      // Highlight committed frozen prefix [0 .. commitEndSec]
      const commitX = toPxX(rtc.commitEndSec);
      const switchX = toPxX(rtc.switchTimeSec);
      drawRoundedBox(ctx, plotX, topPlotY, commitX - plotX, topPlotH, 6, {
        fill: "rgba(15, 23, 42, 0.04)",
        stroke: "none"
      });

      // Delay window shading [switchTimeSec .. commitEndSec]
      drawRoundedBox(ctx, switchX, topPlotY, Math.max(4, commitX - switchX), topPlotH, 4, {
        fill: "rgba(235, 104, 52, 0.12)",
        stroke: PALETTE.orange,
        lineWidth: 1,
        dash: [3, 3]
      });

      // Zero axis
      ctx.beginPath();
      ctx.moveTo(plotX, midY);
      ctx.lineTo(plotX + plotW, midY);
      ctx.strokeStyle = PALETTE.line;
      ctx.lineWidth = 1;
      ctx.stroke();

      // Target trajectory (green dashed)
      ctx.save();
      ctx.beginPath();
      rtc.timesSec.forEach((t, i) => {
        const px = toPxX(t);
        const py = toPxY(rtc.targetY[i]);
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      });
      ctx.strokeStyle = PALETTE.green;
      ctx.lineWidth = 2;
      ctx.setLineDash([6, 4]);
      ctx.stroke();
      ctx.restore();

      // Stale Chunk #1 continuation (muted gray dotted)
      ctx.save();
      ctx.beginPath();
      rtc.timesSec.forEach((t, i) => {
        const px = toPxX(t);
        const py = toPxY(rtc.staleChunkY[i]);
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      });
      ctx.strokeStyle = PALETTE.mute;
      ctx.lineWidth = 1.4;
      ctx.setLineDash([3, 3]);
      ctx.stroke();
      ctx.restore();

      // Executed trajectory: dark ink for committed prefix, blue/orange for future tail
      const commitIdx = Math.min(
        rtc.timesSec.length - 1,
        Math.round(rtc.commitEndSec / 0.02)
      );

      // Compute RECAP guided recovery trajectory when showRecap is active
      const recapFailY = rtc.executedY.map((val, i) => {
        if (i <= commitIdx) return val;
        const u = (i - commitIdx) / Math.max(1, rtc.timesSec.length - 1 - commitIdx);
        return val - 0.62 * Math.sin(Math.PI * 0.6 * u);
      });
      const recapExecutedY = rtc.executedY.map((val, i) => {
        if (!showRecap || i <= commitIdx) return val;
        if (!advantageGate) return recapFailY[i];
        const u = (i - commitIdx) / Math.max(1, rtc.timesSec.length - 1 - commitIdx);
        const guidance = clamp(tau, 0, 1) * Math.min(1, u * 1.45);
        return recapFailY[i] + guidance * (val - recapFailY[i]);
      });

      if (showRecap) {
        // Draw unconditioned I_t = 0 failure drift baseline
        ctx.save();
        ctx.beginPath();
        for (let i = commitIdx; i < rtc.timesSec.length; i++) {
          const px = toPxX(rtc.timesSec[i]);
          const py = toPxY(recapFailY[i]);
          if (i === commitIdx) ctx.moveTo(px, py);
          else ctx.lineTo(px, py);
        }
        ctx.strokeStyle = advantageGate ? "rgba(227, 73, 72, 0.42)" : PALETTE.red;
        ctx.lineWidth = advantageGate ? 1.6 : 2.6;
        ctx.setLineDash([5, 3]);
        ctx.stroke();
        ctx.restore();

        // Guidance bending arrows when advantageGate is ON
        if (advantageGate && tau > 0.1) {
          for (const frac of [0.35, 0.62, 0.85]) {
            const idx = Math.min(
              rtc.timesSec.length - 1,
              commitIdx + Math.round(frac * (rtc.timesSec.length - 1 - commitIdx))
            );
            const ax = toPxX(rtc.timesSec[idx]);
            const y0 = toPxY(recapFailY[idx]);
            const y1 = toPxY(recapExecutedY[idx]);
            if (Math.abs(y0 - y1) > 10) {
              drawArrow(ctx, ax, y0, ax, y1, {
                color: PALETTE.green,
                lineWidth: 1.6,
                headLen: 6,
                alpha: 0.85
              });
            }
          }
        }
      }

      ctx.save();
      ctx.beginPath();
      for (let i = 0; i <= commitIdx; i++) {
        const px = toPxX(rtc.timesSec[i]);
        const py = toPxY(recapExecutedY[i]);
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }
      ctx.strokeStyle = PALETTE.ink;
      ctx.lineWidth = 3;
      ctx.stroke();

      ctx.beginPath();
      for (let i = commitIdx; i < rtc.timesSec.length; i++) {
        const px = toPxX(rtc.timesSec[i]);
        const py = toPxY(recapExecutedY[i]);
        if (i === commitIdx) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }
      ctx.strokeStyle = showRecap
        ? advantageGate
          ? PALETTE.green
          : PALETTE.red
        : chunkMode === "rtc"
          ? PALETTE.blue
          : PALETTE.orange;
      ctx.lineWidth = 2.8;
      ctx.stroke();
      ctx.restore();

      // Bounded top header pills (non-colliding on narrow screens)
      drawPillLabel(
        ctx,
        topBox.w < 420 ? `Prefix (${Math.round(rtc.commitEndSec * 1000)}ms)` : `Frozen Prefix (0..${Math.round(rtc.commitEndSec * 1000)}ms)`,
        topBox.x + 4,
        topBox.y + 10,
        {
          align: "left",
          color: PALETTE.ink,
          font: '600 9px ui-monospace, SFMono-Regular, Menlo, monospace',
          bounds: topBox
        }
      );
      drawPillLabel(
        ctx,
        showRecap
          ? advantageGate
            ? "RECAP (I_t=1)"
            : "Drift (I_t=0)"
          : chunkMode === "rtc"
            ? "Flow Tail (C¹)"
            : `${chunkMode.toUpperCase()} Tail`,
        topBox.x + topBox.w - 4,
        topBox.y + 10,
        {
          align: "right",
          color: showRecap
            ? advantageGate
              ? PALETTE.green
              : PALETTE.red
            : chunkMode === "rtc"
              ? PALETTE.blue
              : PALETTE.orange,
          font: '600 9px ui-monospace, SFMono-Regular, Menlo, monospace',
          bounds: topBox
        }
      );
      drawBadge(
        ctx,
        showRecap
          ? advantageGate
            ? `RECAP CFG · τ=${tau.toFixed(2)} · RECOVERY`
            : `I_t=0 · DRIFTING TO FAILURE`
          : `Delay d=${delayMs}ms · Jerk=${rtc.boundaryJerk.toFixed(0)}`,
        commitX,
        topBox.y + topBox.h - 11,
        showRecap
          ? advantageGate
            ? PALETTE.green
            : PALETTE.red
          : chunkMode === "rtc"
            ? PALETTE.blue
            : PALETTE.red,
        { bounds: topBox }
      );

      // Bottom Zone: Physical Workspace OOD Intruder Lane + VLA-FAIL Monitor (revealed in Step 4+)
      if (showBottom) {
        drawRoundedBox(ctx, laneBox.x, laneBox.y, laneBox.w, laneBox.h, 12, {
          fill: fail.stopAlert ? "#fef2f2" : "#f8fafc",
          stroke: fail.stopAlert ? PALETTE.red : PALETTE.line,
          lineWidth: fail.stopAlert ? 2 : 1.2
        });

        // Physical robot workspace zone (foreign objects inside make camera features OOD)
        const zoneCx = laneBox.x + laneBox.w * 0.64;
        const zoneCy = laneBox.y + laneBox.h * 0.56;
        ctx.save();
        ctx.beginPath();
        ctx.ellipse(zoneCx, zoneCy, laneBox.w * 0.22, laneBox.h * 0.34, 0, 0, Math.PI * 2);
        ctx.fillStyle = "rgba(27, 175, 122, 0.10)";
        ctx.fill();
        ctx.strokeStyle = PALETTE.green;
        ctx.setLineDash([4, 3]);
        ctx.lineWidth = 1.4;
        ctx.stroke();
        ctx.restore();

        ctx.font = laneBox.w < 360
          ? '700 9.5px Inter, ui-sans-serif, sans-serif'
          : '700 10.5px Inter, ui-sans-serif, sans-serif';
        ctx.fillStyle = PALETTE.ink;
        ctx.textAlign = "left";
        ctx.fillText(
          laneBox.w < 360
            ? "Physical Workspace Zone"
            : showRecap
              ? "Physical Workspace + RECAP Gate"
              : "Physical Workspace Zone (OOD Trigger)",
          laneBox.x + 10,
          laneBox.y + 16,
          Math.max(60, laneBox.w - 135)
        );

        drawPillLabel(
          ctx,
          showRecap
            ? `${fail.status} · I_t=${advantageGate ? "1" : "0"}`
            : fail.status,
          laneBox.x + laneBox.w - 10,
          laneBox.y + 16,
          {
            align: "right",
            color: fail.stopAlert ? PALETTE.red : PALETTE.green,
            border: fail.stopAlert ? PALETTE.red : `${PALETTE.green}55`,
            bg: fail.stopAlert ? "#fee2e2" : "#ffffff",
            font: '600 9.5px ui-monospace, SFMono-Regular, Menlo, monospace',
            bounds: laneBox
          }
        );
      }
    }

    // Draw interactive handles
    const handles = this.getHandles!(safe, state);
    for (const h of handles) {
      drawDragHandle(ctx, h, {
        hovered: state.hoveredHandle === h.id,
        active: state.activeHandle === h.id,
        accent:
          h.id === "intruder"
            ? PALETTE.red
            : h.id === "targetPeak"
            ? PALETTE.green
            : PALETTE.purple,
        bounds: innerBounds
      });
    }
  }
};
