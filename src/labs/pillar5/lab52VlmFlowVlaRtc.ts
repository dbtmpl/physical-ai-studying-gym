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
      id: "intro-1-what-is-vla",
      kicker: "Vision-Language-Action",
      title: "How a VLA Brain Turns Pixels and Prompts Into Action Chunks",
      body: "Imagine telling a kitchen robot to pick up the red mug and pour water smoothly. A **Vision-Language-Action (VLA)** model turns a web-trained multimodal language model into a physical robot controller. It reads three streams of input tokens: camera **Image** patches, spoken **Text** words, and **Proprioception** (live joint-angle sensors telling the robot where its own arm currently sits).\n\nInstead of predicting just one tiny motor command at a time, modern VLAs output an **action chunk**, a short bundle of future joint targets such as `50` consecutive steps spanning one full second at `50 Hz`. Predicting a chunk keeps motion coherent across pauses and hesitation. On screen right now, you see the four token groups along the top and a `4x4` **attention mask** grid below showing which groups are allowed to share information. Next, we learn how to read every cell of that grid.",
      callout:
        "A VLA fuses camera patches, language instructions, and joint sensors to predict a multi-step future motor chunk.",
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
      body: "Slide 1 introduced the four token groups inside a VLA pipeline. Inside a transformer, tokens exchange context using **attention**: each token queries helpful information stored by other tokens in a key-value memory buffer called the **KV-cache**. Read the `4x4` grid on screen as **Row reads Column**. A colored cell lets that row look at that column, whereas a blank `MASKED` cell blocks access.\n\nWhy does that wiring choice matter? Look at **LLaVA**, shown right now: it uses a strict **causal** mask where earlier Image tokens cannot peek forward at later Text prompt words. By contrast, **PaliGemma** uses a **Prefix-LM** mask with two-way (`BIDIR`) attention across Image and Text, letting visual patches fuse directly with the instruction before action decoding even begins. Next, we see why the Action columns must be sealed off from Image and Text rows.",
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
      body: "Slide 2 compared how Image and Text tokens share information. Now switch to the $\\pi_0$ and **SmolVLA** blockwise mask shown on screen, and trace the curved attention arcs under the top token pills. These modern architectures attach a lightweight **Action Expert** that iteratively refines random Gaussian noise into a clean motion chunk across several denoising steps per camera frame.\n\nNotice a crucial engineering constraint: if the giant Vision-Language Model's Image or Text rows were allowed to read the noisy Action columns, every single denoising step would contaminate the VLM's saved `KV-cache` and force a slow full recomputation. Keeping `Image -> Action` and `Text -> Action` strictly `MASKED` lets the robot run the heavy VLM **once** per frame and reuse its clean cached scene notes across fast `50 Hz` Action Expert steps. Next, we compare discrete action bins against continuous flow curves.",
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
      body: "Slide 3 explained how blockwise masking protects the VLM cache. Now look at the right-hand continuity curve to compare how three VLA generations represent physical motion. Early models like **RT-2** and **OpenVLA** round each continuous joint command into **256 discrete vocabulary bins** and emit them one token at a time. That discretization creates the jagged orange staircase error shown on screen and caps control speed around `5 Hz`.\n\n**FAST** improves discrete tokenization by compressing smooth chunks into cosine waves (**DCT**, like JPEG audio/image compression) packed with **Byte-Pair Encoding (BPE)**. Modern flow VLAs ($\\pi_0$ and **SmolVLA**) skip discrete bins altogether: **Conditional Flow Matching** marches an ordinary differential equation (**ODE**) along a learned velocity field $v_\\theta$ from pure noise ($\\tau = 0$) to a smooth real-valued trajectory ($\\tau = 1$). Next, we confront what happens when GPU inference latency interrupts a live `50 Hz` robot.",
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
      body: "Slide 4 produced one smooth action chunk in isolation. On a real physical robot, however, computing a brand-new chunk on a GPU still takes roughly `160 ms`, while the robot's motors must keep moving continuously during that delay window. Look at the live trajectory plot now on screen: time runs left to right, and the bold black **frozen prefix** shows commands already sent to the motors while the GPU was busy thinking.\n\nWhat happens if you simply swap to the brand-new orange chunk as soon as it finishes (`Naive` mode)? Because the world moved during those `160 ms`, the new curve starts at a mismatched height and slope right at the delay seam. That sudden snap produces a massive spike in **boundary jerk** (measured in `u/s³`, the rate of change of acceleration), breaking smooth position and slope matching ($C^1$ continuity) and rattling real gearboxes. Next, we see how prefix inpainting removes that snap.",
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
      body: "Slide 5 exposed the painful snap caused by naive chunk swaps across a `160 ms` GPU delay. **Real-Time Action Chunking (RTC)** solves this problem by treating trajectory stitching exactly like **image inpainting**, except along time instead of pixels. The black prefix commands dispatched during the delay window cannot be undone, so RTC freezes them as fixed boundary anchors.\n\nDuring flow denoising, RTC applies a smooth guidance weight $W$ that equals `1` across the committed black prefix and tapers gently down to `0` over the upcoming horizon. That soft mask pulls the start of the new chunk seamlessly onto the motion already in progress while letting the dark blue future tail bend cleanly toward the green target curve. Boundary jerk drops dramatically without halting the robot for a single millisecond. Next, we add runtime safety checks for unexpected objects.",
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
      body: "Slide 6 made chunk transitions silky smooth, yet smooth motion is still dangerous if an unfamiliar **out-of-distribution (OOD)** object enters the camera view inside the green **physical workspace zone** at the bottom. A policy can smoothly hallucinate straight into a collision. **VLA-FAIL** catches this in one forward pass with zero extra rollouts by tracking two numbers: **Last-Layer Mahalanobis Distance (LLMD)**, which measures how many covariance-scaled standard deviations the VLM's final hidden feature $z$ sits from training scenes, and **Action Chunk Consistency (ACC)**, measuring overlap agreement across consecutive chunks.\n\nStopping safely is vital, and recovering cleanly from drift is even better. **RECAP** ($\\pi^*_{0.6}$) scores offline human corrections and autonomous rollouts with a learned value critic, tagging helpful moves with binary advantage gate $I_t = 1$. Turning that gate on uses **classifier-free guidance** to pull drifting red trajectories smoothly back onto green recovery paths. Now let us explore every layer interactively.",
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
      body: "Let us trace the VLA stack from the bottom up, starting with how vision and language tokens exchange information inside the backbone. Remember from Slide 2 that you read the `4x4` attention matrix on screen as **Row reads Column**. Right now, **PaliGemma** is active: both the Image row and the Text row attend to each other bidirectionally (`BIDIR`), allowing visual patch features to adapt directly to the spoken task before action decoding begins.\n\nNot every vision-language model uses bidirectional prefix fusion. Standard decoder-only language models enforce a strict **causal mask** where earlier tokens can never inspect tokens that arrive later in the prompt. Use the backbone selector to inspect the causal vision-language architecture and verify which cells flip to `MASKED`.",
      tryPrompt:
        "Inspect the strictly causal vision-language backbone in the `4x4` attention grid (and click matrix rows) to see which cross-modal link becomes blocked.",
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
        prompt: "Select the strictly causal VLM backbone whose attention mask prevents Image tokens from reading later Text tokens.",
        hint: "Compare the two VLM backbones in the selector and watch the cell where the Image row intersects the Text column.",
        check: (_sim, params) => String(params.arch) === "llava",
        progressText: (_sim, params) =>
          String(params.arch) === "llava"
            ? "Causal VLM active ✓ (Image -> Text is MASKED)"
            : `Active backbone: ${String(params.arch).toUpperCase()} (Image -> Text is open)`,
        insight:
          "Prefix-LM lets vision patches fuse with the prompt before decoding, whereas LLaVA keeps vision tokens causally isolated from future prompt tokens."
      },
      whyExplanation:
        "You just uncovered the structural contrast between Prefix-LM and decoder-only causal VLMs. Masking the Image row away from the Text column forces visual patches to encode the scene blind to the instruction, leaving language-guided grounding entirely to later text layers. Bidirectional prefix attention in PaliGemma lets vision patches fuse directly with the task prompt right at the start of the forward pass.",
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
          body: "Step 1 showed how the VLM prefix fuses camera images with language instructions. Now we add the right-hand trajectory card to answer the next architectural question: how should a VLA emit smooth joint velocities? Early designs like **RT-2** and **OpenVLA** round continuous motor angles into `256` discrete vocabulary tokens, creating coarse staircase jitter and slow sequential decoding.\n\n**FAST** compresses smooth chunks into cosine frequency coefficients (**DCT**) plus Byte-Pair Encoding (**BPE**), while flow-matching models ($\\pi_0$ and **SmolVLA**) integrate a continuous velocity field $v_\\theta$ along flow time $\\tau \\in [0, 1]$ from noise to smooth actions. Crucially, they keep the VLM prefix masked away from noisy action samples so the giant vision-language `KV-cache` computes only once per frame.",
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
      body: "Look at the right-hand continuity panel right now: the orange curve steps awkwardly in flat ledges because the active discrete backbone rounds every joint command into `256` coarse bins. On delicate contact tasks like Lab 5.1's peg insertion, that discretization jitter shakes the wrist and caps control rate around `5 Hz`.\n\nSwitch to the continuous **flow-matching** VLA architecture to eliminate staircase rounding error and unlock `50 Hz` action chunks while isolating noisy denoising iterations from the cached VLM prefix. Then scrub **Flow Denoise** $\\tau$ to watch the curve morph from static noise into a smooth wave, and answer the Concept Check.",
      tryPrompt:
        "Replace the jagged 256-bin staircase with the continuous flow-matching VLA backbone, scrub **Flow Denoise** $\\tau$ to watch denoising unfold, and complete the Concept Check.",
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
        prompt: "Eliminate the discrete 256-bin staircase by selecting the continuous flow-matching VLA backbone.",
        hint: "Choose the backbone option that runs a continuous ODE Action Expert at 50 Hz rather than autoregressive discrete tokens.",
        check: (_sim, params) => String(params.arch) === "pi0",
        progressText: (_sim, params) =>
          String(params.arch) === "pi0"
            ? "Continuous Flow Expert active ✓ (50 Hz ODE)"
            : `Active backbone: ${String(params.arch).toUpperCase()} (discrete / non-flow)`,
        insight:
          "Flow matching eliminates discrete quantization staircases while isolating noisy ODE states from the frozen VLM prefix."
      },
      whyExplanation:
        "You just replaced coarse discrete bin rounding with a continuous flow-matching velocity field. Integrating real-valued trajectories over flow time $\\tau \\in [0, 1]$ removes quantization steps completely, while keeping `Image -> Action` and `Text -> Action` masked locks noisy ODE intermediates out of the VLM `KV-cache`. That cache reuse is what lets $\\pi_0$ and SmolVLA deliver `50 Hz` control without re-encoding camera frames on every denoising iteration.",
      microCheck: {
        question:
          "In the blockwise attention mask of a flow-matching VLA like $\\pi_0$ or SmolVLA, why are the Image and Text rows strictly masked from attending to the Action Chunk columns $A_t^\\tau$?",
        options: [
          "So noisy intermediate ODE action samples never corrupt the VLM KV-cache, allowing the expensive VLM prefix to run once per frame.",
          "Because Vision Transformer image patches cannot share matrix dimensions with continuous action vectors.",
          "To force the Action Expert to output discrete joint tokens sequentially at `5 Hz`.",
          "To prevent the Action Expert from reading camera observations during flow denoising."
        ],
        correctIndex: 0,
        hint: "Check which direction is open (`Action -> Image/Text`) versus which direction is `MASKED` (`Image/Text -> Action`) when the flow backbone runs multiple ODE steps.",
        explanation:
          "Action tokens attend to the frozen Image and Text keys/values, while Image and Text remain masked from Actions. Because the VLM prefix never depends on noisy sample $A_t^\\tau$, its heavy KV-cache is computed once per camera frame and reused across every fast ODE denoising step."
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
          body: "Step 2 generated a smooth individual action chunk. Now we switch views to the **RTC & VLA-FAIL** trajectory timeline to solve a real hardware systems hurdle: running a big VLA on a GPU still takes roughly `160 ms`, during which the robot arm has already executed eight commands from the previous chunk.\n\nLook at the bold black **frozen prefix** on screen. If the robot swaps naively to the freshly computed orange chunk at $t = 160\\,\\text{ms}$, position and slope jump abruptly, creating a sharp **boundary jerk** spike (`u/s³`) that violates smooth $C^1$ continuity. **Real-Time Action Chunking (RTC)** avoids that snap by pinning the committed black prefix and applying a decaying guidance mask $W$ (`1` on the prefix, tapering smoothly to `0` ahead) to bend the new flow tail seamlessly onward.",
          callout:
            "Compare naive chunk swapping against prefix-guided flow inpainting across the 160 ms inference delay seam.",
          presetPatch: { view: "rtc", arch: "pi0", chunkMode: "naive", delayMs: 160, tau: 1.0, advantageGate: false },
          visibleLayers: ["rtc"],
          focusHandles: [],
          hudIndices: [1, 2],
          autoPlay: false,
          camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
        }
      ],
      body: "On screen right now, the robot runs with a realistic `160 ms` GPU inference delay under naive chunk swapping. Notice the jagged kink right where the black committed prefix hands off to the new orange chunk, sending **Boundary Jerk** soaring in the HUD. On physical manipulators, repeated boundary snaps shake loose grippers and trigger joint fault limits.\n\nUse the **Chunk Stitcher** control to select a stitching strategy that freezes the committed delay prefix and cuts boundary jerk by more than half while tracking smoothly toward the green target. You can also drag **Target Peak** to stress-test sharper direction reversals.",
      tryPrompt:
        "Eliminate the sharp boundary jerk spike across the `160 ms` delay seam using the **Chunk Stitcher** control, and optionally drag **Target Peak** to test fast turns.",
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
        prompt: "Cut the chunk-seam boundary jerk by more than half across the `160 ms` inference delay using prefix-guided stitching.",
        hint: "Compare Naive, Ensemble, and RTC Inpaint in the Chunk Stitcher control while watching the Boundary Jerk metric and the seam at t = 160 ms.",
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
        "You just removed the latency seam discontinuity using soft-masked flow inpainting. Rather than discarding the commands already sent during the `160 ms` compute window, RTC pins the new ODE trajectory onto that committed prefix with weight $W = 1$ and gradually hands control back to the learned velocity field $v_\\theta$ as $W \\to 0$. That guarantees smooth position and velocity continuity across chunk handoffs without pausing the robot.",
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
          body: "Step 3 kept chunk handoffs silky smooth across GPU delays. Smoothness alone, however, can actually hide a dangerous failure: if an unseen **out-of-distribution (OOD)** object enters the robot's green **physical workspace zone** at the bottom of the canvas, the policy may smoothly hallucinate a confident collision.\n\nTo catch silent hallucinations fast enough for real-time control, **VLA-FAIL** monitors two zero-sampling signals in a single forward pass. **Last-Layer Mahalanobis Distance (LLMD)** measures how far the VLM's final hidden state $z$ strays from training scenes in covariance-scaled standard deviations, while **Action Chunk Consistency (ACC)** checks whether overlapping consecutive chunks still agree. When either signal trips its safety threshold, the guardrail issues a deterministic `STOP`.",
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
      body: "Look at the bottom workspace lane now visible on screen. The red **OOD Intruder** handle sits safely off to the side, so the camera sees a familiar training scene: **LLMD** stays low and the **Guardrail** HUD reads `SAFE`. Running ten duplicate policy rollouts to check uncertainty would ruin `50 Hz` speed, so **VLA-FAIL** inspects the single forward pass already being computed.\n\nTest how this zero-sampling monitor reacts when an unexpected object invades the robot's operating region. Move the red intruder handle inside the green physical workspace zone until unfamiliar latent features trigger the deterministic `STOP` alert.",
      tryPrompt:
        "Bring the red **OOD Intruder** handle into the green physical workspace zone until the runtime guardrail detects latent feature drift and switches from `SAFE` to `STOP`.",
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
        prompt: "Move the unfamiliar intruder into the active green workspace zone so VLA-FAIL detects latent OOD drift and trips `STOP`.",
        hint: "Drag the red OOD Intruder handle rightward into the center of the green workspace band while watching the LLMD gauge climb past its threshold.",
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
        "You just triggered a single-pass out-of-distribution safety halt. Placing an unseen obstacle inside the active workspace pushed the VLM's final hidden embedding $z$ several covariance-scaled standard deviations away from its training cluster while simultaneously eroding overlap agreement between consecutive action chunks. Checking these two quantities costs almost zero latency and halts silent hallucinations before hardware damage occurs.",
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
          body: "Step 4 showed how VLA-FAIL halts cleanly when a scene looks unfamiliar. Stopping avoids a crash, yet a production robot also needs to recover smoothly whenever small errors cause its motion to drift off course. Online reinforcement learning directly on real hardware is risky and unstable.\n\n**RECAP** ($\\pi^*_{0.6}$) learns recovery safely offline. A learned value critic $V(o_t)$ scores every past autonomous rollout and human correction by its **advantage** $A^\\pi$ (how much better that action performed than the average baseline). Winning moves receive binary indicator $I_t = 1$. At test time, **classifier-free guidance (CFG)** blends the unconditioned and advantage-conditioned velocity fields to steer drifting trajectories back onto the green recovery track.",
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
      body: "Look at the red drifting trajectory branching away from the green target curve on screen. Without advantage conditioning, the baseline flow model repeats average demonstration behavior and lets small errors compound into task failure. When **RECAP** labels helpful human interventions with binary gate $I_t = 1$, it can compute a corrective guidance direction $v_\\theta(\\cdot, I_t=1) - v_\\theta(\\cdot, \\varnothing)$ at every flow step.\n\nActivate advantage-guided recovery to watch the green classifier-free guidance arrows pull the drifting tail back onto the target path, and scrub **Flow Denoise** $\\tau$ to see how recovery unfolds smoothly from noise to final action.",
      tryPrompt:
        "Activate advantage-conditioned flow guidance to bend the red drifting trajectory back onto the green recovery curve, then scrub **Flow Denoise** $\\tau$ to inspect the steering field.",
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
        prompt: "Enable advantage-conditioned recovery guidance so classifier-free steering pulls the drifting trajectory back onto the safe path.",
        hint: "Toggle the RECAP Advantage Gate control to switch from unconditioned baseline flow to guided recovery.",
        check: (_sim, params) => Boolean(params.advantageGate),
        progressText: (_sim, params) =>
          Boolean(params.advantageGate)
            ? "Guided Recovery ON ✓ (CFG steering active)"
            : "Baseline Flow (unconditioned failure drift)",
        insight:
          "Classifier-free advantage guidance steers the continuous velocity field toward high-value recovery corrections without unstable RL updates."
      },
      whyExplanation:
        "You just applied offline classifier-free advantage guidance to a live flow policy. Conditioning the ODE velocity field on positive-advantage trajectories and extrapolating with guidance scale $w > 0$ bent the drifting action tail cleanly back toward the green target. That lets teams improve real-world robots using logged failures and human teleoperation fixes without destabilizing the underlying imitation model.",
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
      title: "Prefix-LM vs Causal Vision-Language Attention",
      question:
        "A robot must pick up the specific green bowl mentioned in a spoken instruction inside a cluttered kitchen. How does PaliGemma's Prefix-LM mask differ from LLaVA's strictly causal mask on Image and Text tokens?",
      options: [
        "LLaVA allows Image patches to attend bidirectionally to future Action tokens while hiding the prompt.",
        "PaliGemma allows bidirectional attention across Image and Text tokens before suffix decoding, whereas LLaVA masks Image tokens from reading later Text words.",
        "Prefix-LM removes all image tokens before decoding so only text enters the Action Expert.",
        "Causal masks always compute faster than Prefix-LM because they skip proprioception completely."
      ],
      correctIndex: 1,
      hint: "Look at the cell where the Image row reads the Text column inside the `4x4` attention grid for both backbones.",
      explanation:
        "In a Prefix-LM like PaliGemma, vision patches and prompt words attend to each other bidirectionally, letting visual representations specialize to the task words immediately rather than waiting for later causal text layers.",
      presetPatch: { view: "architecture", arch: "vlm", chunkMode: "naive", delayMs: 160, tau: 1.0, advantageGate: false },
      visibleLayers: ["mask"],
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
    },
    {
      id: "lab52-q2",
      kicker: "Concept Check",
      title: "Why Flow Matching Replaces 256-Bin Tokens",
      question:
        "Why do modern flow-matching VLAs like $\\pi_0$ and SmolVLA track smooth contact trajectories more accurately than early 256-bin discrete token VLAs like RT-2 and OpenVLA?",
      options: [
        "Flow matching reduces GPU inference delay instantaneously to `0 ms`.",
        "Flow matching removes the need for camera calibration or proprioception.",
        "Integrating a continuous velocity field outputs real-valued action chunks without discrete bin quantization staircases or slow token-by-token decoding.",
        "Flow matching eliminates the need for any attention mask between vision and actions."
      ],
      correctIndex: 2,
      hint: "Compare the smooth dark blue continuous wave against the stepped orange curve on the continuity card.",
      explanation:
        "Rounding continuous joint trajectories into `256` discrete vocabulary tokens introduces staircase quantization error and slow sequential decoding, whereas conditional flow matching denoises smooth continuous trajectories in parallel.",
      presetPatch: { view: "architecture", arch: "pi0", chunkMode: "naive", delayMs: 160, tau: 1.0, advantageGate: false },
      visibleLayers: ["mask", "continuity"],
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
    },
    {
      id: "lab52-q3",
      kicker: "Concept Check",
      title: "How RTC Prefix Inpainting Removes Boundary Jerk",
      question:
        "A robot arm runs at `50 Hz` while its GPU takes `160 ms` to compute each new flow action chunk. How does Real-Time Action Chunking (RTC) eliminate violent acceleration snaps at the `160 ms` handoff seam?",
      options: [
        "It brakes all motors to zero velocity for `160 ms` while waiting for every new chunk.",
        "It discards the previous chunk instantly at $t = 160\\,\\text{ms}$ and jumps straight to the newest prediction.",
        "It converts the `50 Hz` continuous flow head back into a `5 Hz` discrete token decoder.",
        "It freezes the already-dispatched delay prefix and applies a decaying soft mask $W$ during flow denoising so the new tail bends smoothly from the committed motion."
      ],
      correctIndex: 3,
      hint: "Inspect how mask $W$ blends the learned velocity $v_\\theta$ with the committed prefix inside $v_{\\text{RTC}}$.",
      explanation:
        "Pinning the unchangeable commands already sent during the `160 ms` delay window ($W = 1$) and decaying $W \\to 0$ over the future tail preserves continuous position and slope ($C^1$ continuity) across chunk switches.",
      presetPatch: { view: "rtc", arch: "pi0", chunkMode: "rtc", delayMs: 160, tau: 1.0, advantageGate: false },
      visibleLayers: ["rtc"],
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
    },
    {
      id: "lab52-q4",
      kicker: "Concept Check",
      title: "VLA-FAIL Zero-Sampling Safety Guardrail",
      question:
        "An unexpected tool drops into the robot's workspace during live execution. What two zero-sampling signals does VLA-FAIL inspect in a single forward pass to halt a silent hallucination?",
      options: [
        "Last-Layer Mahalanobis Distance (LLMD) of the VLM's final hidden state plus Action Chunk Consistency (ACC) across overlapping chunks.",
        "GPU memory clock speed and total number of training epochs.",
        "Number of discrete BPE tokens and raw image file compression size.",
        "Joint motor temperature and Euclidean pixel brightness of the top corner."
      ],
      correctIndex: 0,
      hint: "Look at the two gauges inside the VLA-FAIL guardrail panel that trigger `STOP`.",
      explanation:
        "LLMD measures covariance-scaled distance of final hidden features from training statistics, while ACC measures overlap agreement between consecutive chunks, catching OOD drift in one forward pass without extra rollouts.",
      presetPatch: { view: "rtc", arch: "pi0", chunkMode: "rtc", delayMs: 160, tau: 1.0, advantageGate: false },
      visibleLayers: ["rtc", "vlafail"],
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
    },
    {
      id: "lab52-q5",
      kicker: "Concept Check",
      title: "RECAP Classifier-Free Advantage Guidance",
      question:
        "In RECAP ($\\pi^*_{0.6}$), why does turning on binary advantage gate $I_t = 1$ with classifier-free guidance scale $w > 0$ steer a drifting robot back onto the task?",
      options: [
        "It ignores camera observations so the arm replays a fixed open-loop recording.",
        "It extrapolates the flow velocity field away from unconditioned average drift toward positive-advantage recovery actions labeled by an offline value critic.",
        "It locks the guardrail in permanent `STOP` mode until a human resets the robot.",
        "It forces the VLM prefix to attend backward into noisy action tokens."
      ],
      correctIndex: 1,
      hint: "Examine the direction vector $v_\\theta(\\cdot, I_t=1) - v_\\theta(\\cdot, \\varnothing)$ multiplied by $w$.",
      explanation:
        "Classifier-free advantage guidance amplifies the velocity difference between positive-advantage recovery behavior ($I_t = 1$) and unconditioned baseline behavior, bending the ODE smoothly out of failure without unstable online RL.",
      presetPatch: { view: "rtc", arch: "pi0", chunkMode: "rtc", delayMs: 160, tau: 1.0, advantageGate: true },
      visibleLayers: ["rtc", "vlafail", "recap"],
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
    }
  ],
  diveDeeper: [
    {
      id: "dd-52-intro-1",
      slideId: "intro-1-what-is-vla",
      title: "Action Chunking Horizon and Compounding Error Reduction",
      category: "architecture",
      markdown:
        "Predicting a single motor step $a_t$ per forward pass amplifies small imitation errors exponentially over long episodes (covariate shift) and struggles with human demonstration pauses. Predicting an **action chunk** $A_t = (a_t, \\dots, a_{t+H-1})$ of $H = 50$ steps at `50 Hz` reduces the effective decision horizon by $H\\times$ and preserves temporal coherence across multimodal manipulation primitives [@act2023; @pi0_2024].",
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
