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
      body: "A **Vision-Language-Action (`VLA`)** model is a robot policy built on top of a multimodal language model: it reads camera **Image** tokens, spoken **Text** tokens, and **Proprioception** (joint-angle sensors) to emit a short sequence of future motor targets called an **action chunk** (for example, 50 steps at 50 Hz = 1 second). On screen is the internal token pipeline and a `4×4` **attention mask** showing which token groups are allowed to look up information from one another.",
      callout: "A VLA maps images, task words, and joint sensors into multi-step future motor chunks.",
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
      title: "Reading the 4×4 Attention Mask: Row Reads Column",
      body: "Transformers exchange context through **attention** (each token looks up relevant keys saved in a **`KV-cache`**, a key-value memory buffer). Read the `4×4` grid by **Row reads Column**: a filled cell lets that row inspect that column. **PaliGemma (`Prefix-LM`)** uses bidirectional (`BIDIR`) Image and Text fusion so patches see the instruction directly, whereas **LLaVA** uses a **causal** mask (`MASKED` Image->Text) so image tokens cannot peek ahead at prompt words.",
      callout: "Bidirectional Prefix-LM lets vision patches fuse with the prompt before action decoding begins.",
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
      body: "Look at the curved attention arcs under the top token pills in **`π₀ / SmolVLA`**. Because a flow action generator iterates from random noise over multiple steps, allowing Image or Text rows to read Action columns would corrupt the huge VLM `KV-cache` on every step. Setting Image -> Action and Text -> Action to `MASKED` lets the robot run the giant VLM **once** per camera frame and reuse its cached notes across fast Action Expert steps.",
      callout: "Masking VLM -> Action keeps the cached scene understanding clean and reusable at 50 Hz.",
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
      body: "Now compare how three VLA families encode motion in the continuity panel. **`RT-2 / OpenVLA`** round joint angles into **256 discrete bins**, producing jagged orange staircase jitter. **`FAST DCT`** compresses smooth trajectories into cosine frequency waves (like JPEG/MP3) packed with Byte-Pair Encoding (**`BPE`**). Modern **`π₀ / SmolVLA`** use **Conditional Flow Matching**, marching an ordinary differential equation (**`ODE`**) along velocity `v_θ` from noise (`τ = 0`) to a smooth curve (`τ = 1`).",
      callout: "Continuous flow matching eliminates 256-bin quantization jitter on delicate contact tasks.",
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
      body: "Even a fast 50 Hz flow expert needs roughly `160 ms` on a GPU to compute a new action chunk while motors keep executing old commands. On the trajectory view, the black **frozen prefix** marks commands already sent to the robot during that delay window. Swapping naively to a new chunk (`Naive`) causes a violent snap measured by **boundary jerk** (`u/s³`, rate of acceleration change), breaking **`C¹` continuity** (matching position and slope).",
      callout: "Naive chunk swaps create harsh jerk spikes right at the end of the 160 ms delay window.",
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
      body: "**Real-Time Action Chunking (`RTC`)** treats chunk switching like image inpainting across time. During flow denoising, a guidance weight **`W`** (equal to `1` over the committed black prefix and decaying smoothly to `0` further ahead) pulls the trajectory toward the commands already dispatched, while the blue future tail bends smoothly to reach the green target.",
      callout: "RTC pins already-dispatched commands and smoothly bends the future tail for C¹ transitions.",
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
      body: "Smooth motions still fail if an unseen object (**`OOD`**, out-of-distribution) enters the camera view inside the green **physical workspace zone** at the bottom. **VLA-FAIL** checks **`LLMD`** (Mahalanobis distance of hidden features `z` from training statistics, in covariance-scaled standard deviations) plus chunk overlap consistency (**`ACC`**) in a single pass to trigger `STOP`. When failure drift starts, **RECAP (`π*₀.₆`)** uses advantage gate `I_t = 1` to bend the flow back onto recovery.",
      callout: "VLA-FAIL catches unfamiliar workspace scenes in one pass, while RECAP guides drifting tails home.",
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
      body: "To trace how a Vision-Language-Action brain turns camera pixels into smooth motion, we start at its attention wiring. An attention mask decides which token groups can read each other across transformer layers. In the `4×4` matrix on the canvas, switch from **PaliGemma** (bidirectional Image/Text fusion) to **LLaVA** (strict causal mask keeping image patches isolated from future prompt words).",
      tryPrompt:
        "Switch VLA Backbone between PaliGemma and LLaVA (and click rows in the 4×4 matrix) to compare bidirectional prefix masking against causal decoding.",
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
        prompt: "Switch VLA Backbone from PaliGemma to LLaVA to expose the causal attention mask",
        check: (_sim, params) => String(params.arch) === "llava",
        progressText: (_sim, params) =>
          String(params.arch) === "llava"
            ? "LLaVA Causal Mask active ✓ (Image masked from Text)"
            : `Backbone: ${String(params.arch).toUpperCase()} (switch to LLaVA)`,
        insight:
          "Prefix-LM lets vision patches fuse with the prompt before decoding, whereas LLaVA keeps vision tokens causally isolated from future prompt tokens."
      },
      whyExplanation:
        "Switching to LLaVA masked the image row away from text tokens, proving that purely causal models process vision before seeing the instruction. Prefix-LM backbones like PaliGemma allow full two-way attention between image patches and task words, giving VLAs richer visual grounding for manipulation.",
      takeaway:
        "PaliGemma attends bidirectionally across image and prompt tokens, whereas LLaVA enforces strict causal masking from image to text.",
      formalization: {
        label: "Prefix-LM vs Causal Attention Mask",
        formula: "M_{ij}^{\\text{Prefix}} = 1 \\;(\\forall\\, i,j \\in \\text{Img} \\cup \\text{Txt}), \\qquad M_{ij}^{\\text{Causal}} = \\mathbf{1}\\{i \\ge j\\}",
        note: "PaliGemma [@paligemma2024] fuses image and prompt bidirectionally before causal suffix generation, unlike LLaVA's [@llava2023] purely causal LLM mask.",
        citations: ["paligemma2024", "llava2023"]
      }
    },
    {
      id: "quantization-vs-flow",
      title: "Discrete 256-Bin Staircase vs FAST DCT vs π₀ Flow",
      bridgePages: [
        {
          id: "bridge-mask-to-flow",
          kicker: "Concept Bridge",
          title: "Attaching a Continuous Flow Action Expert to a Frozen VLM Prefix",
          body: "Step 1 fused vision and language cleanly inside the VLM prefix. Now how should the robot emit smooth joint velocities? Quantizing continuous values into 256 discrete tokens (RT-2 / OpenVLA) adds staircase jitter, while FAST applies Discrete Cosine Transform (DCT) plus Byte-Pair Encoding (BPE) compression. π₀ and SmolVLA instead march an ordinary differential equation (ODE) along a learned velocity field v_θ from noise (τ = 0) to smooth actions (τ = 1), keeping VLM rows masked from noisy actions so the KV-cache runs only once.",
          callout: "Switch to π₀ / SmolVLA to replace the orange 256-bin staircase with a smooth blue 50 Hz continuous flow curve.",
          presetPatch: { view: "architecture", arch: "rt2", chunkMode: "naive", delayMs: 160, tau: 1.0, advantageGate: false },
          visibleLayers: ["mask", "continuity"],
          focusHandles: [],
          hudIndices: [0, 1],
          autoPlay: false,
          camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
        }
      ],
      body: "Once vision and text tokens fuse, the policy must emit continuous motor commands without rounding jitter. Flow matching learns a velocity field `v_θ` that denoises Gaussian samples (`τ = 0 -> 1`) into an action chunk while masking noisy actions out of the VLM key-value cache. Switch from **RT-2 / OpenVLA** to **π0 / SmolVLA** to compare blue continuous flow against the orange staircase.",
      tryPrompt:
        "Switch VLA Backbone from RT-2 / OpenVLA to π0 / SmolVLA to replace the 256-bin staircase with continuous flow, then answer the Concept Check.",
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
        prompt: "Switch VLA Backbone to π0 / SmolVLA for continuous flow action chunks",
        check: (_sim, params) => String(params.arch) === "pi0",
        progressText: (_sim, params) =>
          String(params.arch) === "pi0"
            ? "π0 / SmolVLA active ✓ (50 Hz Continuous ODE Flow)"
            : `Backbone: ${String(params.arch).toUpperCase()} (switch to π0 / SmolVLA)`,
        insight:
          "Flow matching eliminates discrete quantization staircases while isolating noisy ODE states from the frozen VLM prefix."
      },
      whyExplanation:
        "Selecting the flow-matching backbone replaced discrete bin rounding with a smooth continuous trajectory while locking noisy action states out of the VLM key-value cache. That blockwise split is what lets lightweight 2026 policies like SmolVLA and Pi-0 run fast 50 Hz control loops without recomputing the whole vision encoder.",
      microCheck: {
        question:
          "In π₀ / SmolVLA's blockwise attention mask, why are Image and Language tokens strictly masked from attending to Action Chunk tokens A_t^τ?",
        options: [
          "So noisy ODE action samples never corrupt the VLM KV-cache, allowing the VLM prefix to be cached once per observation",
          "Because ViT image patches have different positional embeddings than proprioception",
          "To force the Action Expert to decode one joint angle per second autoregressively",
          "To convert continuous velocities back into 256 discrete text tokens"
        ],
        correctIndex: 0,
        hint: "Look at the top two rows (Image, Text) in the 4×4 matrix when π₀ is selected: their Action column stays MASKED so the prefix KV-cache stays clean.",
        explanation:
          "Masking VLM → Action means the expensive VLM keys/values depend only on observation tokens and are computed once while the Action Expert runs multiple ODE steps."
      },
      takeaway:
        "Continuous flow matching eliminates 256-bin quantization jitter while blockwise masking keeps the VLM KV-cache reusable.",
      formalization: {
        label: "Conditional Flow Matching Action Expert",
        formula: "\\mathcal{L}_{\\text{CFM}}(\\theta) = \\mathbb{E}_{\\tau, A_t^0, A_t^1}\\!\\left[\\left\\| v_\\theta(A_t^\\tau, o_t, \\tau) - (A_t^1 - A_t^0) \\right\\|^2\\right], \\qquad A_t^\\tau = \\tau A_t^1 + (1-\\tau) A_t^0",
        note: "FAST [@fast2025] cuts discrete token count via DCT compression, while $\\pi_0$ [@pi0_2024] and SmolVLA [@smolvla2025] integrate a continuous velocity field $v_\\theta$ over a 50-step chunk.",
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
          body: "Step 2 generated a smooth single chunk. On real hardware, computing the next chunk takes ~160 ms while motors keep running old commands! Swapping naively at the seam causes a sharp boundary jerk spike (u/s³, sudden snap in acceleration), breaking C¹ continuity (matched position and slope). Real-Time Action Chunking (RTC) freezes the committed black prefix already dispatched and applies a decaying mask W (1 on the prefix, tapering to 0 ahead) to bend the future tail smoothly onward.",
          callout: "Switch Naive -> RTC Inpaint next to slash boundary jerk while keeping the committed delay prefix untouched.",
          presetPatch: { view: "rtc", arch: "pi0", chunkMode: "naive", delayMs: 160, tau: 1.0, advantageGate: false },
          visibleLayers: ["rtc"],
          focusHandles: [],
          hudIndices: [1, 2],
          autoPlay: false,
          camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
        }
      ],
      body: "Step 2 generated one smooth chunk in isolation, yet a fast `50 Hz` flow expert still spends roughly `160 ms` computing each fresh chunk while motors keep executing eight committed commands. Swapping chunks naively creates a sharp orange discontinuity measured by boundary jerk (`u/s³`), breaking **`C¹` continuity** (matching position and slope). **Real-Time Action Chunking (`RTC`)** freezes that in-flight black prefix and flow-inpaints the blue future tail using decaying mask `W`. Switch **Chunk Stitcher** to **RTC Inpaint** to remove the kink.",
      tryPrompt:
        "Switch Chunk Stitcher from Naive to RTC Inpaint under the 160 ms delay to slash boundary jerk, or drag Target Peak to test fast turns.",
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
        prompt: "Switch Chunk Stitcher to RTC Inpaint to eliminate the boundary jerk spike",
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
          return `Mode: ${mode.toUpperCase()} · Jerk = ${rtc.boundaryJerk.toFixed(0)} vs Naive ${rtc.naiveBoundaryJerk.toFixed(0)} u/s³`;
        },
        insight:
          "Soft-masked prefix guidance freezes already-dispatched commands and smoothly bends the future flow tail."
      },
      whyExplanation:
        "Enabling RTC inpainting pinned the upcoming trajectory to the actions already dispatched during the 160 ms inference delay and smoothly blended the future tail. Without prefix guidance, real-world robots suffer harsh motor snaps every time a slow cloud or onboard VLA swaps action chunks.",
      takeaway:
        "RTC freezes the in-flight delay prefix and flow-inpaints the remaining horizon for smooth C¹ transitions.",
      formalization: {
        label: "Soft-Masked Prefix-Guidance Flow (RTC)",
        formula: "v_{\\text{RTC}}(A_t^\\tau, o_t, \\tau) = (1 - W)\\, v_\\theta(A_t^\\tau, o_t, \\tau) + W\\, \\frac{A_{\\text{committed}} - A_t^\\tau}{1 - \\tau}",
        note: "Freezing actions dispatched during inference delay $d$ and decaying mask $W$ smoothly across the switch horizon removes chunk-boundary discontinuities [@rtc2025; @asyncvla2026].",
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
          body: "RTC keeps commands smooth, yet smooth confidence is dangerous if an unseen object enters the green physical workspace zone! Dragging a foreign OOD object into the robot's physical workspace makes the camera view unfamiliar, driving the hidden feature z far away from training statistics. VLA-FAIL checks two zero-sampling signals in one pass: Last-Layer Mahalanobis Distance (LLMD, measuring feature distance in covariance-scaled standard deviations) and Action Chunk Consistency (ACC, consecutive L₂ chunk agreement).",
          callout: "Drag the red OOD intruder into the green physical workspace zone next to spike LLMD > 3.0 and trip STOP.",
          presetPatch: { view: "rtc", arch: "pi0", chunkMode: "rtc", delayMs: 160, tau: 1.0, advantageGate: false },
          visibleLayers: ["rtc", "vlafail"],
          focusHandles: [],
          hudIndices: [2, 3, 4],
          autoPlay: false,
          camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
        }
      ],
      body: "Smooth stitching keeps motion fluid, yet a policy can still hallucinate confident actions when an unexpected obstacle enters the camera scene. Last-layer Mahalanobis distance (`LLMD`) measures how many covariance-scaled standard deviations the model's hidden features stray from its training distribution in one forward pass. Drag the red intruder into the **green physical workspace zone** until unfamiliar visual features push `LLMD > 3.0` (`STOP`).",
      tryPrompt:
        "Drag the red OOD Intruder handle into the green physical workspace zone until LLMD exceeds 3.0 and trips the VLA-FAIL STOP alert.",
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
        prompt: "Drag the OOD Intruder into the workspace zone until LLMD > 3.0 trips STOP",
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
          return `LLMD = ${fail.llmd.toFixed(2)} / 3.0 · ACC = ${(fail.acc * 100).toFixed(0)}% · ${fail.stopAlert ? "STOP ✓" : "SAFE"}`;
        },
        insight:
          "Measuring latent distance and consecutive-chunk consistency detects OOD failures in a single forward pass with zero extra sampling."
      },
      whyExplanation:
        "Moving the unexpected object into the nominal workspace pushed the model's final hidden state far outside its training distribution and broke agreement between consecutive chunks. Lightweight monitors like VLA-FAIL catch these silent hallucinations in a single pass so robots can halt before colliding.",
      takeaway:
        "VLA-FAIL pairs Last-Layer Mahalanobis Distance with chunk consistency to halt OOD hallucinations before execution.",
      formalization: {
        label: "Zero-Sampling OOD Guardrail (VLA-FAIL)",
        formula: "\\text{LLMD}(z) = \\sqrt{(z - \\mu)^\\top \\Sigma^{-1} (z - \\mu)}, \\qquad \\text{STOP if } \\text{LLMD} > 3.0 \\;\\lor\\; \\text{ACC} < 0.45",
        note: "Evaluating Mahalanobis distance in the VLM's final hidden state alongside $L_2$ overlap consistency across consecutive chunks triggers deterministic safety halts [@vlafail2026].",
        citations: ["vlafail2026"]
      }
    },
    {
      id: "recap-advantage-recovery",
      title: "RECAP (π*₀.₆): Turning Corrections Into Recovery",
      bridgePages: [
        {
          id: "bridge-safety-to-recap",
          kicker: "Concept Bridge",
          title: "From Stopping Safely to Steering Out of Trouble",
          body: "VLA-FAIL catches unfamiliar workspace states and halts cleanly, yet production robots also need to recover from drift. RECAP trains an offline value critic V(o_t) (estimating eventual task success probability) to score the advantage A^π of each autonomous step or human intervention: did this move beat the average baseline? High-advantage moves receive binary gate I_t = 1, and classifier-free guidance (CFG) computes v_uncond + w (v_cond - v_uncond) to exaggerate that corrective direction.",
          callout: "Flip I_t = 1 ON next to watch CFG arrows steer the red drifting tail back onto the green recovery path.",
          presetPatch: { view: "rtc", arch: "pi0", chunkMode: "rtc", delayMs: 160, tau: 1.0, advantageGate: false },
          visibleLayers: ["rtc", "vlafail", "recap"],
          focusHandles: [],
          hudIndices: [2, 3, 4],
          autoPlay: false,
          camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
        }
      ],
      body: "Halting on an anomaly prevents crashes, but production robots also need to steer drifting motions back onto a safe path. **RECAP** labels helpful human corrections (`A^π > ε`) with binary advantage gate **`I_t = 1`** and uses **classifier-free guidance (`CFG`)** to pull the flow velocity field toward recovery. Flip the gate ON to watch green arrows bend the drifting tail onto the green target curve.",
      tryPrompt:
        "Flip the RECAP Advantage Gate ON (I_t = 1) and scrub Flow Denoise τ to watch classifier-free guidance bend the drifting tail back onto recovery.",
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
        prompt: "Flip RECAP Advantage Gate ON (I_t = 1) to bend guided recovery flow away from failure",
        check: (_sim, params) => Boolean(params.advantageGate),
        progressText: (_sim, params) =>
          Boolean(params.advantageGate)
            ? "Advantage Gate I_t = 1 ON ✓ (Guided Recovery active)"
            : "Advantage Gate I_t = 0 (Unconditioned failure drift)",
        insight:
          "Classifier-free advantage guidance steers the continuous velocity field toward high-value recovery corrections without unstable RL updates."
      },
      whyExplanation:
        "Turning on the advantage gate applied classifier-free guidance to the flow velocity field, pulling the drifting trajectory smoothly back toward the green target path. This lets VLAs learn robust error recovery from human interventions offline without destabilizing the base imitation policy.",
      takeaway:
        "RECAP conditions flow-matching velocity fields on binary advantage indicators to steer failing trajectories smoothly into recovery.",
      formalization: {
        label: "RECAP Classifier-Free Advantage Guidance (π*₀.₆)",
        formula: "\\tilde{v}_\\theta(A_t^\\tau, o_t, I_t=1) = v_\\theta(A_t^\\tau, o_t, \\varnothing) + w\\!\\left[v_\\theta(A_t^\\tau, o_t, I_t=1) - v_\\theta(A_t^\\tau, o_t, \\varnothing)\\right]",
        note: "A learned value critic $V(o_t)$ labels autonomous rollouts and human interventions with $I_t = \\mathbf{1}\\{A^\\pi(o_t, a_t) > \\epsilon\\}$, guiding the ODE cleanly toward recovery [@recap2025; @pi05_2025].",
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
        "How does PaliGemma's Prefix-LM attention mask differ from LLaVA's purely causal LLM mask?",
      options: [
        "LLaVA attends bidirectionally across future actions while hiding images.",
        "PaliGemma allows full two-way attention across Image and Prompt tokens before suffix decoding, whereas LLaVA masks Image tokens away from later Text words.",
        "Prefix-LM removes all image tokens before action generation.",
        "Causal masks always run slower than full bidirectional masks."
      ],
      correctIndex: 1,
      hint: "Inspect the top-right cell (Image row, Text column) in the 4×4 matrix for both backbones.",
      explanation:
        "Bidirectional prefix attention lets image patch representations directly attend to the task instruction words, sharpening spatial grounding.",
      presetPatch: { view: "architecture", arch: "vlm", chunkMode: "naive", delayMs: 160, tau: 1.0, advantageGate: false },
      visibleLayers: ["mask"],
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
    },
    {
      id: "lab52-q2",
      kicker: "Concept Check",
      title: "Why Flow Matching Replaces 256-Bin Tokens",
      question:
        "What motor-control problem does continuous conditional flow matching (π₀ / SmolVLA) eliminate compared with RT-2 / OpenVLA's 256-bin discrete tokenization?",
      options: [
        "Inference latency drops instantaneously to zero milliseconds.",
        "Camera lenses no longer require calibration.",
        "Quantization staircases and rounding jitter caused by binning continuous joint commands into coarse discrete symbols.",
        "Blockwise masking becomes unnecessary."
      ],
      correctIndex: 2,
      hint: "Compare the orange staircase curve against the dark blue continuous wave on the right card.",
      explanation:
        "Integrating a continuous velocity field outputs smooth real-valued action chunks at 50 Hz with no discrete bin quantization steps.",
      presetPatch: { view: "architecture", arch: "pi0", chunkMode: "naive", delayMs: 160, tau: 1.0, advantageGate: false },
      visibleLayers: ["mask", "continuity"],
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
    },
    {
      id: "lab52-q3",
      kicker: "Concept Check",
      title: "How RTC Prefix Inpainting Removes Boundary Jerk",
      question:
        "During a 160 ms GPU inference delay, how does Real-Time Action Chunking (RTC) prevent violent snaps when switching to a newly generated chunk?",
      options: [
        "It stops all robot motors completely for 160 ms before every chunk.",
        "It deletes the old chunk and jumps straight to the newest target instantly.",
        "It converts the 50 Hz flow expert into a 2 Hz discrete text model.",
        "It freezes the in-flight prefix already dispatched during delay d and softly guides the remaining flow tail smoothly away from it."
      ],
      correctIndex: 3,
      hint: "Check the weighting mask W in v_RTC = (1 - W) v_θ + W (A_committed - A_t^τ) / (1 - τ).",
      explanation:
        "Keeping already-dispatched actions locked while smoothly decaying guidance mask W guarantees continuous C¹ transitions across chunk boundaries.",
      presetPatch: { view: "rtc", arch: "pi0", chunkMode: "rtc", delayMs: 160, tau: 1.0, advantageGate: false },
      visibleLayers: ["rtc"],
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
    },
    {
      id: "lab52-q4",
      kicker: "Concept Check",
      title: "VLA-FAIL Zero-Sampling Safety Guardrail",
      question:
        "What two lightweight runtime signals does VLA-FAIL monitor in a single forward pass to halt silent out-of-distribution hallucinations?",
      options: [
        "Last-Layer Mahalanobis Distance (LLMD) of hidden features plus Action Chunk Consistency (ACC) between consecutive chunks.",
        "GPU fan RPM and total training dataset size.",
        "Ray-marching depth variance and VQ codebook entropy.",
        "256-bin histogram counts and pixel JPEG compression ratio."
      ],
      correctIndex: 0,
      hint: "Look at the STOP condition: LLMD > 3.0 OR ACC < 0.45.",
      explanation:
        "LLMD flags hidden representations straying far from training statistics, while ACC catches erratic chunk-to-chunk disagreements without extra rollouts.",
      presetPatch: { view: "rtc", arch: "pi0", chunkMode: "rtc", delayMs: 160, tau: 1.0, advantageGate: false },
      visibleLayers: ["rtc", "vlafail"],
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
    },
    {
      id: "lab52-q5",
      kicker: "Concept Check",
      title: "RECAP Classifier-Free Advantage Guidance",
      question:
        "In RECAP (π*₀.₆), what is the effect of turning on binary advantage gate I_t = 1 with guidance scale w > 0 inside the flow velocity field?",
      options: [
        "It disables vision inputs so the arm executes open-loop replay.",
        "It extrapolates the velocity field away from unconditioned drift toward high-advantage human correction and recovery paths.",
        "It freezes the robot in STOP mode permanently.",
        "It resets neural weights to random Gaussian noise."
      ],
      correctIndex: 1,
      hint: "Inspect v_uncond + w * (v_cond(I_t=1) - v_uncond).",
      explanation:
        "Classifier-free advantage guidance steers the continuous ODE smoothly toward positive-advantage recovery actions without unstable online RL gradients.",
      presetPatch: { view: "rtc", arch: "pi0", chunkMode: "rtc", delayMs: 160, tau: 1.0, advantageGate: true },
      visibleLayers: ["rtc", "vlafail", "recap"],
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
    }
  ],
  diveDeeper: [
    {
      id: "dd-vlm-tokenized",
      title: "PaliGemma Prefix-LM vs LLaVA Causal & Tokenized VLAs",
      category: "architecture",
      markdown:
        "**PaliGemma** [@paligemma2024] adopts a Prefix-LM mask where ViT image patches and prompt text attend **bidirectionally**, whereas **LLaVA** [@llava2023] keeps image patches masked from future text tokens and decodes text causally. **RT-2** [@rt2_2023] and **OpenVLA** [@openvla2024] repurpose 256 vocabulary tokens as quantized action bins, while **FAST** [@fast2025] applies DCT + Byte-Pair Encoding to compress 50 Hz continuous chunks by $\\approx 8\\times$.",
      formula:
        "\\begin{aligned} a_{\\text{bin}} &= \\operatorname{round}\\!\\left(\\frac{\\operatorname{clip}(a, -1, 1) + 1}{2}\\cdot 255\\right), \\\\[6pt] c_k &= \\sum_{n=0}^{H-1} a_n \\cos\\!\\left(\\frac{\\pi k (n + 0.5)}{H}\\right) \\end{aligned}",
      citations: ["paligemma2024", "llava2023", "rt2_2023", "openvla2024", "fast2025"]
    },
    {
      id: "dd-flow-vlas",
      title: "Diffusion Policy & Flow Matching VLAs",
      category: "theory",
      markdown:
        "Building on **ACT** [@act2023] and **Diffusion Policy** [@chi2023diffusion], **π₀** [@pi0_2024], **π₀.₅** [@pi05_2025], **SmolVLA** [@smolvla2025], and **GR00T N1** [@groot2025] replace discrete tokens with Conditional Flow Matching from Gaussian noise $A_t^0 \\sim \\mathcal{N}(0, I)$ to action chunk $A_t^1$ along straight linear interpolants $A_t^\\tau = \\tau A_t^1 + (1-\\tau) A_t^0$.",
      formula:
        "\\mathcal{L}_{\\text{CFM}}(\\theta) = \\mathbb{E}_{\\tau, A_t^0, A_t^1}\\!\\left[\\left\\| v_\\theta(A_t^\\tau, o_t, \\tau) - (A_t^1 - A_t^0) \\right\\|^2\\right]",
      citations: ["act2023", "chi2023diffusion", "pi0_2024", "pi05_2025", "smolvla2025", "groot2025"]
    },
    {
      id: "dd-rtc-vlafail",
      title: "RTC Prefix Guidance, RECAP (π*₀.₆) & VLA-FAIL",
      category: "systems",
      markdown:
        "**Real-Time Action Chunking (RTC)** [@rtc2025] integrates a soft-masked flow-guidance ODE over the unexecuted tail $[d, H]$ given frozen committed actions $[0, d]$. **RECAP** ($\\pi^*_{0.6}$) [@pi05_2025] fine-tunes flow VLAs offline by conditioning velocity predictions on binary advantage indicators $I_t = \\mathbf{1}\\{A^\\pi(o_t, a_t) > \\epsilon\\}$. At runtime, **AsyncVLA** [@asyncvla2026] runs dual-rate inference while **VLA-FAIL** [@vlafail2026] flags OOD failures via $2\\times 2$ Mahalanobis $\\text{LLMD}(z)$ and chunk $L_2$ consistency.",
      formula:
        "\\text{LLMD}(z) = \\sqrt{(z - \\mu_c)^\\top \\Sigma^{-1} (z - \\mu_c)}, \\qquad \\text{STOP if } \\text{LLMD} > 3.0 \\;\\lor\\; \\text{ACC} < 0.45",
      citations: ["rtc2025", "pi05_2025", "asyncvla2026", "vlafail2026"]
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
