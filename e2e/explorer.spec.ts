import fs from "node:fs";
import path from "node:path";
import { expect, test, type Page } from "@playwright/test";

const SCREENSHOT_DIR =
  process.env.SCREENSHOT_DIR ?? path.resolve(process.cwd(), "test-results/screenshots");

const ALL_SLUGS: string[] = [
  // Foundations (0.1 - 0.12)
  "conservation-projection",
  "flow-matching-vs-mse",
  "adjoints-and-conformal",
  "pde-archetypes-greens-solvers",
  "lagrangian-symplectic-equivariance",
  "spectral-bias-fourier-features",
  "pid-lqr-mpc-mppi",
  "bc-dagger-recap-grpo",
  "gpu-roofline-kernels-aoti",
  "pinns-vs-diffphys-solver-in-loop",
  "scale-invariant-half-inverse-gradients",
  "diffphys-control-vs-ppo-rl",
  // ML Theory (M.1 - M.10)
  "bayes-decision-kl-divergence",
  "gaussian-precision-exponential-family",
  "bias-variance-evidence-laplace",
  "kernels-svm-duality-ard-gp",
  "graphical-models-dsep-belief-prop",
  "em-variational-inference-ppca",
  "mdn-bnn-bayes-by-backprop-ensembles",
  "contrastive-infonce-adversarial-pgd",
  "adversarial-geometry-fgsm-pgd-robustness",
  "variational-inference-ep-sparse-gp",
  // Generative & Diffusion (D.1 - D.7)
  "mcmc-gibbs-hmc-ebm-langevin",
  "vae-hierarchical-iwae-flow-priors",
  "score-sdes-probability-flow-cfg-dit",
  "autoregressive-masked-discrete-diffusion",
  "gumbel-softmax-subset-graph-sampling",
  "sinkhorn-birkhoff-ot-permutations",
  "discrete-graph-sampling-nri-interaction-discovery",
  // Geometric & Dynamical (G.1 - G.5)
  "group-convolutions-steerable-irreps",
  "message-passing-gnn-spectral-oversmoothing",
  "hyperbolic-poincare-lorentz-hierarchies",
  "neural-odes-adjoint-sindy-discovery",
  "causal-scm-interventions-citris",
  // RL & Sequential (R.1 - R.4)
  "hmm-forward-backward-kalman-rts",
  "mdp-bellman-td-gae-actor-critic",
  "meta-learning-protonet-maml-bilevel",
  "particle-filters-smc-multimodal-localization",
  // Pillar 1 (1.1 - 1.12)
  "compressible-mach-yplus",
  "neural-operators-mesh",
  "generative-turbulence-pbfm",
  "airfoil-cp-cf-separation",
  "turbomachinery-thermo-kpis",
  "fvm-fdm-lbm-discretization",
  "upwinding-shocks-flux-limiters",
  "turbulence-hierarchy-nut-loss",
  "frontier-3d-operators-erwin-abupt",
  "lagrangian-particles-cconv-dfsph",
  "autoregressive-stability-acdm-metrics",
  "diffusion-graph-nets-bifurcation-w2",
  // Pillar 2 (2.1 - 2.6)
  "brep-nurbs-winding",
  "adversarial-jacobians-trmm",
  "agentic-cad-grpo",
  "sdf-eikonal-levelset-simp",
  "pareto-bayesian-opt-operators",
  "probabilistic-inverse-flows-smdp",
  // Pillar 3 (3.1 - 3.6)
  "elastoplasticity-contact",
  "contact-gradient-wall",
  "deformer-crashtral",
  "stress-mohr-poisson-locking",
  "shell-buckling-plastic-hinges",
  "time-integrators-contact-solvers",
  // Pillar 4 (4.1 - 4.8)
  "se3-vio-drift",
  "gaussian-splatting-sim2",
  "world-models-jepa-mpc",
  "so3-quaternions-lie-algebra",
  "ekf-factor-graph-slam",
  "scene-reps-tsdf-nerf-4dgs",
  "genie-lam-cosmos-jepa-internals",
  "sensor-physics-sim-to-real",
  // Pillar 5 (5.1 - 5.7)
  "impedance-peg-in-hole",
  "vlm-to-flow-vla-rtc",
  "vla-world-model-synthesis",
  "manipulator-dynamics-dls-ik",
  "tactile-visuotactile-slip",
  "act-diffusion-policy-lineage",
  "edge-split-compute-determinism",
  // Pillar 6: LLMs & Foundation Models (L.1 - L.13)
  "transformer-attention-rope-gqa-modern-decoder",
  "chinchilla-scaling-laws-mup-emergence",
  "distributed-5d-parallelism-zero-fsdp",
  "subquadratic-ssm-mamba-deltanet-ttt",
  "sparse-moe-routing-hybrids",
  "llm-serving-paged-kv-speculative-peft-ptq",
  "rlhf-ppo-boltzmann-dpo-alignment",
  "reasoning-rlvr-test-time-compute-adaptive-depth",
  "multimodal-vlm-rag-agents-sae-interpretability",
  "peft-lora-qlora-quantization-model-merging",
  "superposition-sparse-autoencoders-mechanistic-interp",
  "tokenization-bpe-long-context-yarn-data-collapse",
  "in-context-learning-induction-heads-fim-code",
  // Pillar 7: Spatial CV & Perception (V.1 - V.6)
  "detr-set-prediction-dinov2-open-vocab",
  "potts-mask-sam-temporal-memory",
  "lidar-sparse-conv-bev-occupancy-fusion",
  "generative-perception-active-eig-world-eval",
  "epipolar-geometry-optical-flow-monocular-depth-pointmaps",
  "pointnet-deep-sets-weakly-supervised-3d-masks"
];

test.use({ viewport: { width: 1440, height: 900 } });

function attachErrorCollector(page: Page): string[] {
  const errors: string[] = [];
  page.on("console", (msg) => {
    if (msg.type() === "error") {
      errors.push(`console.error: ${msg.text()}`);
    }
  });
  page.on("pageerror", (err) => {
    errors.push(`pageerror: ${err.message}`);
  });
  return errors;
}

async function assertCanvasRendered(
  page: Page,
  slug: string,
  expectedW = 1440,
  expectedH = 900,
  opts?: { minHeight?: number }
) {
  const canvas = page.locator("canvas.pe-canvas");
  await expect(canvas, `${slug}: canvas.pe-canvas should exist`).toHaveCount(1);
  await expect(canvas).toBeVisible();

  const box = await canvas.boundingBox();
  expect(box, `${slug}: canvas bounding box`).not.toBeNull();
  if (opts?.minHeight !== undefined) {
    expect(Math.round(box!.width), `${slug}: canvas width >= ${expectedW - 18}`).toBeGreaterThanOrEqual(expectedW - 18);
    expect(Math.round(box!.width), `${slug}: canvas width <= ${expectedW}`).toBeLessThanOrEqual(expectedW);
    expect(Math.round(box!.height), `${slug}: canvas height >= ${opts.minHeight}`).toBeGreaterThanOrEqual(opts.minHeight);
  } else {
    expect(Math.round(box!.width), `${slug}: canvas width`).toBe(expectedW);
    expect(Math.round(box!.height), `${slug}: canvas height`).toBe(expectedH);
  }

  const nonWhiteCount = await page.evaluate(() => {
    const el = document.querySelector("canvas.pe-canvas") as HTMLCanvasElement | null;
    if (!el) return -1;
    const rect = el.getBoundingClientRect();
    const scaleX = el.width / Math.max(1, rect.width);
    const scaleY = el.height / Math.max(1, rect.height);
    const ctx = el.getContext("2d");
    if (!ctx) return -1;

    // Sample full unoccluded central canvas band proportionally to viewport size
    const sx = Math.floor(rect.width * 0.08 * scaleX);
    const sy = Math.floor(rect.height * 0.22 * scaleY);
    const sw = Math.max(1, Math.floor(rect.width * 0.84 * scaleX));
    const sh = Math.max(1, Math.floor(rect.height * 0.56 * scaleY));
    const data = ctx.getImageData(sx, sy, sw, sh).data;

    let nonWhite = 0;
    for (let i = 0; i < data.length; i += 16) {
      const r = data[i];
      const g = data[i + 1];
      const b = data[i + 2];
      const a = data[i + 3];
      if (a > 0 && (r < 245 || g < 245 || b < 245)) {
        nonWhite += 1;
      }
    }
    return nonWhite;
  });

  expect(
    nonWhiteCount,
    `${slug}: expected rendered non-white pixels inside full-bleed stage`
  ).toBeGreaterThan(25);
}

async function advancePastIntros(page: Page, maxClicks = 10) {
  for (let i = 0; i < maxClicks; i++) {
    const kind = await page.locator(".pe-workspace").getAttribute("data-page-kind");
    if (kind !== "intro") break;
    await page.locator(".pe-action-dock .pe-continue-btn").click();
    await page.waitForTimeout(260);
  }
}

test.describe("Physical AI Studying Gym E2E", () => {
  test.beforeAll(() => {
    fs.mkdirSync(SCREENSHOT_DIR, { recursive: true });
    for (const entry of fs.readdirSync(SCREENSHOT_DIR)) {
      if (entry.endsWith(".png")) {
        fs.unlinkSync(path.join(SCREENSHOT_DIR, entry));
      }
    }
  });

  test("Overview Map & Disappearing Tag Filters: all 8 tags hide unmatched pillars/labs immediately", async ({
    page
  }) => {
    test.setTimeout(60_000);
    const errors = attachErrorCollector(page);

    await page.goto("/");
    await page.evaluate(() => document.fonts.ready);
    await page.waitForTimeout(400);

    await expect(page.getByRole("button", { name: "All 96 Labs" })).toBeVisible();
    await expect(page.locator(".pe-progress-pill")).toContainText("0/96 mastered");
    await expect(page.locator(".pe-pillar-node")).toHaveCount(12);
    await expect(page.locator(".pe-pillar-node.dimmed")).toHaveCount(0);

    await page.screenshot({
      path: path.join(SCREENSHOT_DIR, "00_overview_map.png")
    });

    const filteredSection = page.locator(".pe-filtered-results");

    // Click Robotics -> unmatched pillars disappear completely, filtered cards render directly
    const roboticsBtn = page.getByRole("group", { name: "Filter by topic tag" }).getByRole("button", { name: /Robotics/i });
    await roboticsBtn.click();
    await page.waitForTimeout(180);
    await expect(page.locator(".pe-pillar-node.dimmed")).toHaveCount(0);
    expect(await page.locator(".pe-pillar-node").count()).toBeLessThan(12);
    await expect(page.locator(".pe-pillar-node.pe-node-pillar1")).toHaveCount(0);
    await expect(page.locator(".pe-pillar-node.pe-node-pillar2")).toHaveCount(0);
    await expect(filteredSection).toBeVisible();
    const roboticsCount = await filteredSection.locator(".pe-lab-card").count();
    expect(roboticsCount).toBeGreaterThan(0);
    expect(roboticsCount).toBeLessThan(96);

    await page.screenshot({
      path: path.join(SCREENSHOT_DIR, "00_overview_filter_robotics.png")
    });

    // Click ML Architecture -> immediate filtered lab cards below map, zero dimmed nodes
    const mlBtn = page.getByRole("group", { name: "Filter by topic tag" }).getByRole("button", { name: /ML Architecture/i });
    await mlBtn.click();
    await page.waitForTimeout(180);
    await expect(page.locator(".pe-pillar-node.dimmed")).toHaveCount(0);
    const mlCount = await filteredSection.locator(".pe-lab-card").count();
    expect(mlCount).toBeGreaterThan(0);
    expect(mlCount).toBeLessThan(96);

    await page.screenshot({
      path: path.join(SCREENSHOT_DIR, "00_overview_filter_ml.png")
    });

    // Verify remaining 6 tags all immediately narrow results
    for (const tagLabel of [
      /Physics Theory/i,
      /Foundational/i,
      /2026 Frontier/i,
      /ML Theory/i,
      /LLMs & FMs/i,
      /Spatial CV/i
    ]) {
      await page.getByRole("group", { name: "Filter by topic tag" }).getByRole("button", { name: tagLabel }).click();
      await page.waitForTimeout(140);
      await expect(page.locator(".pe-pillar-node.dimmed")).toHaveCount(0);
      const cnt = await filteredSection.locator(".pe-lab-card").count();
      expect(cnt, `Tag ${tagLabel} count`).toBeGreaterThan(0);
      expect(cnt, `Tag ${tagLabel} count < 96`).toBeLessThan(96);
    }

    // Restore All 96 Labs
    await page.getByRole("button", { name: "All 96 Labs" }).click();
    await expect(page.locator(".pe-pillar-node")).toHaveCount(12);
    await expect(filteredSection).toHaveCount(0);

    // Expand Pillar 1 (CFD) and verify 3 tracks & pedagogical order
    const p1Node = page.locator(".pe-pillar-node.pe-node-pillar1").first();
    await p1Node.click();
    const tray = page.locator(".pe-pillar-tray");
    await expect(tray).toBeVisible();
    await expect(tray.locator(".pe-track-group")).toHaveCount(3);
    const p1Codes = await tray.locator(".pe-lab-card .pe-code-chip").allInnerTexts();
    expect(p1Codes.map((s) => s.trim())).toEqual([
      "1.1",
      "1.4",
      "1.5",
      "1.6",
      "1.7",
      "1.8",
      "1.10",
      "1.2",
      "1.9",
      "1.3",
      "1.12",
      "1.11"
    ]);
    await expect(tray.locator(".pe-lab-card").first().locator(".pe-start-here-chip")).toContainText("Start Here");

    await page.screenshot({
      path: path.join(SCREENSHOT_DIR, "00_overview_pillar1_tracks.png")
    });

    // Expand Pillar 6 (LLMs & FMs) and verify 13 labs, 3 tracks, L.1 Start Here
    await page.locator(".pe-pillar-node.pe-node-pillar6_llm").first().click();
    await expect(tray).toBeVisible();
    await expect(tray.locator(".pe-track-group")).toHaveCount(3);
    await expect(tray.locator(".pe-lab-card")).toHaveCount(13);
    await expect(tray.locator(".pe-lab-card").first().locator(".pe-code-chip")).toContainText("L.1");
    await expect(tray.locator(".pe-lab-card").first().locator(".pe-start-here-chip")).toContainText("Start Here");

    // Expand Pillar 7 (Spatial CV) and verify 6 labs, 3 tracks, V.1 Start Here
    await page.locator(".pe-pillar-node.pe-node-pillar7_cv").first().click();
    await expect(tray).toBeVisible();
    await expect(tray.locator(".pe-track-group")).toHaveCount(3);
    await expect(tray.locator(".pe-lab-card")).toHaveCount(6);
    await expect(tray.locator(".pe-lab-card").first().locator(".pe-code-chip")).toContainText("V.1");
    await expect(tray.locator(".pe-lab-card").first().locator(".pe-start-here-chip")).toContainText("Start Here");

    // Switch to Grid view: assert 96 cards & search filtering
    await page.getByRole("group", { name: "View mode" }).getByRole("button", { name: "Grid" }).click();
    const gridCards = page.locator(".pe-grid-view .pe-lab-card");
    await expect(gridCards).toHaveCount(96);

    const searchInput = page.getByRole("searchbox", { name: "Search labs" });
    await searchInput.fill("Turbulence");
    const turbCount = await gridCards.count();
    expect(turbCount).toBeGreaterThan(0);
    expect(turbCount).toBeLessThan(96);
    await searchInput.fill("");
    await expect(gridCards).toHaveCount(96);

    expect(errors, `Overview errors: ${errors.join(" | ")}`).toEqual([]);
  });

  test("Brilliant Human-Centered Lesson Flow: Lab 0.1 intros/drag/Check/Why/DeepDive, Lab 1.1, Lab 1.4 & Lab 4.6", async ({
    page
  }) => {
    test.setTimeout(90_000);
    const errors = attachErrorCollector(page);

    // 1. Flagship Lab 0.1 (Conservation Laws & Leray Projection)
    await page.goto("/#lab=conservation-projection");
    const ws01 = page.locator('.pe-workspace[data-lab-slug="conservation-projection"]');
    await expect(ws01).toBeVisible();
    await expect(ws01).toHaveAttribute("data-mode", "guided");
    await page.evaluate(() => document.fonts.ready);
    await page.waitForTimeout(420);

    // Removed legacy elements
    await expect(page.locator(".pe-lab-select")).toHaveCount(0);
    await expect(page.locator(".pe-transport")).toHaveCount(0);

    // New Brilliant elements
    await expect(page.locator(".pe-top-progress")).toBeVisible();
    await expect(page.locator(".pe-prompt-card")).toBeVisible();
    await expect(page.locator(".pe-play-toggle")).toBeVisible();
    await expect(page.locator(".pe-reset-btn")).toBeVisible();
    await expect(page.locator('.pe-deep-dive-trigger[aria-expanded="false"]')).toBeVisible();
    await assertCanvasRendered(page, "conservation-projection-intro1");

    // Intro 0 (Overview) -> Intro 1 -> Intro 2 -> Intro 3 -> Intro 4 -> Step 1
    await page.screenshot({ path: path.join(SCREENSHOT_DIR, "lab01_intro1_hook.png") });
    await page.locator(".pe-action-dock .pe-continue-btn").click();
    await page.waitForTimeout(650);
    await page.locator(".pe-action-dock .pe-continue-btn").click();
    await page.waitForTimeout(650);
    await page.screenshot({ path: path.join(SCREENSHOT_DIR, "lab01_intro2_source_zoom.png") });
    await page.locator(".pe-action-dock .pe-continue-btn").click();
    await page.waitForTimeout(650);
    await page.screenshot({ path: path.join(SCREENSHOT_DIR, "lab01_intro3_loop.png") });
    await page.locator(".pe-action-dock .pe-continue-btn").click();
    await page.waitForTimeout(650);
    await page.screenshot({ path: path.join(SCREENSHOT_DIR, "lab01_intro4_vortex.png") });
    await page.locator(".pe-action-dock .pe-continue-btn").click();
    await page.waitForTimeout(650);

    await expect(ws01).toHaveAttribute("data-page-kind", "manipulate");
    await page.screenshot({ path: path.join(SCREENSHOT_DIR, "lab01_step1_before_check.png") });

    // Verify Interactive User Zoom Controls (+ / - / wheel / Reset zoom)
    const zoomGroup = page.getByRole("group", { name: "Canvas zoom controls" });
    await expect(zoomGroup).toBeVisible();
    const zoomResetBtn = zoomGroup.getByRole("button", { name: "Reset zoom" });
    await expect(zoomResetBtn).toContainText("100%");

    await zoomGroup.getByRole("button", { name: "Zoom in" }).click();
    await zoomGroup.getByRole("button", { name: "Zoom in" }).click();
    await page.waitForTimeout(450);
    const zoomedText = (await zoomResetBtn.innerText()).trim();
    const zoomedPct = parseInt(zoomedText, 10);
    expect(zoomedPct, `Expected zoom > 125% after 2 clicks, got ${zoomedText}`).toBeGreaterThan(125);
    await page.screenshot({ path: path.join(SCREENSHOT_DIR, "lab01_zoomed_in.png") });

    // Wheel zoom out, then click Reset zoom -> returns smoothly to 100%
    await page.mouse.move(720, 460);
    await page.mouse.wheel(0, 260);
    await page.waitForTimeout(260);
    await zoomResetBtn.click();
    await page.waitForTimeout(550);
    await expect(zoomResetBtn).toContainText("100%");

    // Compute exact screen coords for probe -> source on Step 1 (camera scale=1.15, nx=0.39, ny=0.50, allowBleed=true)
    const safeX = 84;
    const safeY = 214;
    const safeW = 1440 - 168; // 1272
    const safeH = 900 - 214 - (164 + 10); // 512 (with step controls bar visible)
    const domScale = Math.min(safeW / 1.0, safeH / 0.75) * 0.96;
    const mapX0 = safeX + (safeW - 1.0 * domScale) * 0.5;
    const mapY0 = safeY + (safeH - 0.75 * domScale) * 0.5;
    const camS = 1.15;
    const pivotX = safeX + 0.39 * safeW;
    const pivotY = safeY + 0.50 * safeH;
    const tx = (safeX + safeW * 0.5) - pivotX * camS;
    const ty = (safeY + safeH * 0.5) - pivotY * camS;
    const toScreen = (dx: number, dy: number) => ({
      x: (mapX0 + dx * domScale) * camS + tx,
      y: (mapY0 + (0.75 - dy) * domScale) * camS + ty
    });

    const probePt = toScreen(0.47, 0.36);
    const srcPt = toScreen(0.28, 0.52);

    await page.mouse.move(probePt.x, probePt.y);
    await page.mouse.down();
    await page.mouse.move(srcPt.x, srcPt.y, { steps: 12 });
    await page.mouse.up();
    await page.waitForTimeout(260);

    // Click Check -> transforms into Why? + green Continue
    await page.locator(".pe-primary-check-btn").click();
    await expect(ws01).toHaveClass(/is-page-solved/);
    await expect(page.locator(".pe-why-btn")).toBeVisible();
    await expect(page.locator(".pe-continue-btn.is-solved")).toBeVisible();
    await page.screenshot({ path: path.join(SCREENSHOT_DIR, "lab01_step1_checked.png") });

    // Open Why? explanation popover
    await page.locator(".pe-why-btn").click();
    await expect(page.locator(".pe-why-popover")).toBeVisible();
    await page.screenshot({ path: path.join(SCREENSHOT_DIR, "lab01_step1_why_open.png") });
    await page.locator(".pe-why-popover .pe-icon-close").click();

    // Open & close collapsed Deep Dive drawer
    await page.locator(".pe-deep-dive-trigger").click();
    await expect(page.locator(".pe-deep-dive-drawer")).toBeVisible();
    await page.screenshot({ path: path.join(SCREENSHOT_DIR, "lab01_deep_dive_open.png") });
    await page.locator(".pe-deep-dive-drawer .pe-icon-close").click();
    await expect(page.locator(".pe-deep-dive-drawer")).toHaveCount(0);

    // Verify Lab 0.1 end-of-lab mastery quizzes (>= 5 purple dots, 4 options)
    expect(await page.locator(".pe-top-dots .pe-top-dot.quiz").count()).toBeGreaterThanOrEqual(5);
    await page.locator(".pe-top-dots .pe-top-dot.quiz").first().click();
    await page.waitForTimeout(260);
    await expect(ws01).toHaveAttribute("data-page-kind", "quiz");
    await expect(page.locator(".pe-prompt-kicker.quiz")).toContainText("Concept Check 1 of");
    await expect(page.locator(".pe-quiz-card .pe-mc-opt")).toHaveCount(4);
    await page.screenshot({ path: path.join(SCREENSHOT_DIR, "lab01_mastery_quiz.png") });

    // Capture Lab 0.4 textbook intro hook
    await page.goto("/#lab=pde-archetypes-greens-solvers");
    await page.evaluate(() => document.fonts.ready);
    await page.waitForTimeout(350);
    await expect(page.locator(".katex-error")).toHaveCount(0);
    await assertCanvasRendered(page, "pde-archetypes-intro1");
    await page.screenshot({ path: path.join(SCREENSHOT_DIR, "lab04_intro1_hook.png") });

    // 2. Lab 1.1: Intro -> Slider + Check -> Quiz 2-attempt -> Sandbox
    await page.goto("/#lab=compressible-mach-yplus");
    const ws11 = page.locator('.pe-workspace[data-lab-slug="compressible-mach-yplus"]');
    await expect(ws11).toBeVisible();
    await page.evaluate(() => document.fonts.ready);
    await page.waitForTimeout(420);
    await page.screenshot({ path: path.join(SCREENSHOT_DIR, "cfd_lab11_intro1.png") });

    await advancePastIntros(page);
    await expect(ws11).toHaveAttribute("data-page-kind", "manipulate");
    const machSlider = page.locator('.pe-step-controls-bar input[type="range"]').first();
    await machSlider.fill("1.6");
    await page.waitForTimeout(260);
    await page.locator(".pe-primary-check-btn").click();
    await expect(page.locator(".pe-why-btn")).toBeVisible();
    await expect(page.locator(".pe-continue-btn.is-solved")).toBeVisible();
    await page.screenshot({ path: path.join(SCREENSHOT_DIR, "cfd_lab11_step1_checked.png") });

    // Jump across the top progress dots to locate Lab 1.1's dedicated Concept Check quiz page
    expect(await page.locator(".pe-top-dots .pe-top-dot.quiz").count()).toBeGreaterThanOrEqual(5);
    let foundQuiz = false;
    const totalDots = await page.locator(".pe-top-dots .pe-top-dot").count();
    for (let k = 0; k < totalDots; k++) {
      await page.locator(".pe-top-dots .pe-top-dot").nth(k).click();
      await page.waitForTimeout(200);
      const kind = await ws11.getAttribute("data-page-kind");
      if (kind === "quiz") {
        foundQuiz = true;
        break;
      }
    }
    expect(foundQuiz, "Lab 1.1 should reach a dedicated quiz page").toBe(true);
    await expect(page.locator(".pe-quiz-card .pe-mc-opt")).toHaveCount(4);

    // Attempt 1: wrong option (index 1) -> zero spoiler (.reveal-correct === 0), hint shown
    await page.locator(".pe-quiz-card .pe-mc-opt").nth(1).click();
    await page.locator(".pe-primary-check-btn").click();
    await expect(page.locator(".pe-quiz-card .pe-mc-opt.reveal-correct")).toHaveCount(0);
    await expect(page.locator(".pe-quiz-card .pe-dock-feedback.warn")).toContainText("Not quite");

    // Attempt 2: correct option (index 0) -> .correct shown + Why? + Continue
    await page.locator(".pe-quiz-card .pe-mc-opt").nth(0).click();
    await page.locator(".pe-primary-check-btn").click();
    await expect(page.locator(".pe-quiz-card .pe-mc-opt.correct")).toHaveCount(1);
    await expect(page.locator(".pe-why-btn")).toBeVisible();
    await expect(page.locator(".pe-continue-btn.is-solved")).toBeVisible();

    // Switch to Sandbox Mode -> right sidebar opens with [Parameters | Live Inspector] tabs
    await page.locator(".pe-mode-switch").getByRole("button", { name: "Sandbox" }).click();
    await expect(ws11).toHaveAttribute("data-mode", "sandbox");
    await expect(page.locator("aside.pe-right")).toBeVisible();
    const rightTabs = page.locator(".pe-right-tabs [role='tab']");
    await expect(rightTabs).toHaveCount(2);
    await rightTabs.nth(1).click();
    await expect(page.locator(".pe-inspector-wrap")).toBeVisible();
    await page.waitForTimeout(260);
    await page.screenshot({ path: path.join(SCREENSHOT_DIR, "cfd_lab11_sandbox.png") });

    // 3. Labs 1.4 & 4.6
    await page.goto("/#lab=airfoil-cp-cf-separation");
    await page.evaluate(() => document.fonts.ready);
    await page.waitForTimeout(350);
    await advancePastIntros(page);
    await assertCanvasRendered(page, "airfoil-cp-cf-separation-guided");
    await page.screenshot({ path: path.join(SCREENSHOT_DIR, "cfd_lab14_guided.png") });

    await page.goto("/#lab=scene-reps-tsdf-nerf-4dgs");
    await page.evaluate(() => document.fonts.ready);
    await page.waitForTimeout(350);
    await advancePastIntros(page);
    await assertCanvasRendered(page, "scene-reps-tsdf-nerf-4dgs-step1");
    await page.screenshot({ path: path.join(SCREENSHOT_DIR, "lab46_step1_single_focus.png") });

    // Jump to Step 4 3-up synthesis quiz page (before end-of-lab mastery quizzes)
    await page.locator('.pe-top-dots .pe-top-dot[title*="Pick Your Representation"]').first().click({ force: true });
    await page.waitForTimeout(350);
    await expect(page.locator('.pe-workspace[data-lab-slug="scene-reps-tsdf-nerf-4dgs"]')).toHaveAttribute("data-page-kind", "quiz");
    await page.screenshot({ path: path.join(SCREENSHOT_DIR, "lab46_step4_synthesis.png") });

    expect(errors, `Brilliant Flow E2E errors: ${errors.join(" | ")}`).toEqual([]);
  });

  test("All 96 Labs Regression Sweep: full-bleed canvas, intros, no dropdown/transport, zero errors", async ({
    page
  }) => {
    test.setTimeout(600_000);
    const errors = attachErrorCollector(page);
    expect(ALL_SLUGS).toHaveLength(96);

    for (let i = 0; i < ALL_SLUGS.length; i++) {
      const slug = ALL_SLUGS[i];
      const idxStr = String(i + 1).padStart(2, "0");

      await page.goto(`/#lab=${slug}`);
      const ws = page.locator(`.pe-workspace[data-lab-slug="${slug}"]`);
      await expect(ws).toBeVisible();
      await expect(ws).toHaveAttribute("data-mode", "guided");
      await page.evaluate(() => document.fonts.ready);
      await page.waitForTimeout(120);

      await expect(page.locator(".pe-lab-select"), `${slug}: no lab select`).toHaveCount(0);
      await expect(page.locator(".pe-transport"), `${slug}: no legacy transport`).toHaveCount(0);
      await expect(page.locator('.pe-deep-dive-trigger[aria-expanded="false"]'), `${slug}: deep dive collapsed`).toBeVisible();
      await expect(page.locator(".pe-top-progress"), `${slug}: top progress bar`).toBeVisible();
      expect(
        await page.locator(".pe-top-dots .pe-top-dot.quiz").count(),
        `${slug}: >= 5 quiz pages`
      ).toBeGreaterThanOrEqual(5);
      await expect(page.locator(".katex-error"), `${slug}: zero katex error on intro`).toHaveCount(0);

      await assertCanvasRendered(page, `${slug} (intro)`);

      // Advance past intro pages onto first interactive task
      await advancePastIntros(page);
      const kind = await ws.getAttribute("data-page-kind");
      expect(kind === "manipulate" || kind === "quiz", `${slug}: reaches task page (got ${kind})`).toBe(true);
      await expect(page.locator(".katex-error"), `${slug}: zero katex error on task`).toHaveCount(0);

      await assertCanvasRendered(page, `${slug} (task)`);

      // Zero horizontal overflow on topbar, prompt card, or controls bar
      const overflows = await page.evaluate(() => {
        const topbar = document.querySelector(".pe-topbar");
        const prompt = document.querySelector(".pe-prompt-card");
        const bar = document.querySelector(".pe-step-controls-bar");
        return {
          topbarX: topbar ? topbar.scrollWidth - topbar.clientWidth : 0,
          promptX: prompt ? prompt.scrollWidth - prompt.clientWidth : 0,
          barX: bar ? bar.scrollWidth - bar.clientWidth : 0
        };
      });
      expect(overflows.topbarX, `${slug}: topbar horiz overflow`).toBeLessThanOrEqual(2);
      expect(overflows.promptX, `${slug}: prompt horiz overflow`).toBeLessThanOrEqual(2);
      expect(overflows.barX, `${slug}: controls bar horiz overflow`).toBeLessThanOrEqual(2);

      await page.screenshot({
        path: path.join(SCREENSHOT_DIR, `${idxStr}_${slug}.png`)
      });

      // Quick interaction smoke
      const slider = page.locator('.pe-step-controls-bar input[type="range"]').first();
      if ((await slider.count()) > 0) {
        await slider.focus();
        await slider.press("ArrowRight");
      } else {
        const segBtn = page.locator(".pe-step-controls-bar .pe-seg button").nth(1);
        if ((await segBtn.count()) > 0) {
          await segBtn.click();
        }
      }
      await page.waitForTimeout(80);
      await expect(page.locator(".katex-error")).toHaveCount(0);
    }

    expect(errors, `All 96 Labs E2E errors: ${errors.join(" | ")}`).toEqual([]);
  });

  test("Adversarial Remediation Regressions: Canvas drag-to-slider sync (D.2), iPhone SE 375x667 uncrush (L.3), and Landscape 844x390 multi-control (L.3)", async ({
    page
  }) => {
    test.setTimeout(90_000);
    const errors = attachErrorCollector(page);

    // 1. Canvas drag-to-slider & HUD sync on D.2 (1440x900)
    await page.setViewportSize({ width: 1440, height: 900 });
    await page.goto("/#lab=vae-hierarchical-iwae-flow-priors");
    await page.evaluate(() => document.fonts.ready);
    await page.waitForTimeout(350);
    await advancePastIntros(page);
    await page.waitForTimeout(300);

    const shearSlider = page.locator('.pe-step-controls-bar input[type="range"]').nth(1);
    const sliderBefore = await shearSlider.inputValue();
    const hudBefore = await page.locator(".pe-hud-corner").innerText();

    const canvas = page.locator("canvas.pe-canvas");
    let handlePt: { x: number; y: number } | null = null;
    for (let y = 735; y >= 590 && !handlePt; y -= 12) {
      for (let x = 110; x <= 680 && !handlePt; x += 16) {
        await page.mouse.move(x, y);
        const cur = await canvas.evaluate((el) => getComputedStyle(el).cursor);
        if (cur === "grab") {
          handlePt = { x, y };
        }
      }
    }
    expect(handlePt, "D.2 should expose a draggable grab handle in left panel").not.toBeNull();
    await page.mouse.move(handlePt!.x, handlePt!.y);
    await page.mouse.down();
    await page.mouse.move(handlePt!.x + 120, handlePt!.y, { steps: 10 });
    await page.mouse.up();
    await page.waitForTimeout(260);

    const sliderAfter = await shearSlider.inputValue();
    const hudAfter = await page.locator(".pe-hud-corner").innerText();
    expect(
      sliderAfter !== sliderBefore,
      `D.2 canvas drag should sync slider (before=${sliderBefore}, after=${sliderAfter})`
    ).toBe(true);
    expect(
      hudAfter !== hudBefore,
      `D.2 canvas drag should update HUD (before=${hudBefore}, after=${hudAfter})`
    ).toBe(true);

    // 2. iPhone SE (375x667) Guided Mode dual-panel uncrush on L.3
    await page.setViewportSize({ width: 375, height: 667 });
    await page.goto("/#lab=distributed-5d-parallelism-zero-fsdp");
    await page.evaluate(() => document.fonts.ready);
    await page.waitForTimeout(350);
    await advancePastIntros(page);
    await page.waitForTimeout(300);

    const seMetrics = await page.evaluate(() => {
      const r = (sel: string) => {
        const el = document.querySelector(sel);
        if (!el) return null;
        const b = el.getBoundingClientRect();
        return { top: b.top, bottom: b.bottom };
      };
      const prompt = r(".pe-prompt-card");
      const hud = r(".pe-hud-corner");
      const controls = r(".pe-step-controls-bar");
      const dock = r(".pe-action-dock");
      const topBottom = Math.max(prompt?.bottom ?? 0, hud?.bottom ?? 0);
      const bottomTop = Math.min(controls?.top ?? 9999, dock?.top ?? 9999);
      return {
        overflowX: document.documentElement.scrollWidth - document.documentElement.clientWidth,
        topBottom,
        bottomTop,
        gap: bottomTop - topBottom
      };
    });
    expect(seMetrics.overflowX, "375x667 L.3 horizontal overflow").toBeLessThanOrEqual(2);
    expect(
      seMetrics.gap,
      `375x667 L.3 middle canvas gap should be >= 500px (got ${Math.round(seMetrics.gap)}px)`
    ).toBeGreaterThanOrEqual(500);
    await page.screenshot({ path: path.join(SCREENSHOT_DIR, "mobile_375_labL3_guided.png") });

    // 2b. M.1 Intro 3 & Step 1 tall mobile stages at 390x844 and 375x667
    for (const [vpW, vpH, saveShots] of [
      [390, 844, true],
      [375, 667, false]
    ] as const) {
      await page.setViewportSize({ width: vpW, height: vpH });
      await page.evaluate(() => localStorage.clear());
      await page.goto("/#lab=bayes-decision-kl-divergence");
      await page.reload();
      await page.evaluate(() => document.fonts.ready);
      await page.waitForTimeout(320);

      for (let i = 0; i < 3; i++) {
        await page.locator(".pe-action-dock .pe-continue-btn").click();
        await page.waitForTimeout(200);
      }
      await assertCanvasRendered(page, `m1-intro3-${vpW}x${vpH}`, vpW, vpH, { minHeight: 560 });
      const m1IntroMetrics = await page.evaluate(() => {
        const story = document.querySelector(".pe-prompt-story");
        return {
          title: document.querySelector(".pe-prompt-title")?.textContent ?? "",
          overflowX: document.documentElement.scrollWidth - document.documentElement.clientWidth,
          storyClipped: story ? story.scrollHeight - story.clientHeight : 0
        };
      });
      expect(m1IntroMetrics.title).toContain("Forward Mass-Covering");
      expect(m1IntroMetrics.overflowX, `M.1 intro3 ${vpW}x${vpH} overflowX`).toBeLessThanOrEqual(2);
      expect(m1IntroMetrics.storyClipped, `M.1 intro3 ${vpW}x${vpH} story unclipped`).toBeLessThanOrEqual(2);
      if (saveShots) {
        await page.screenshot({ path: path.join(SCREENSHOT_DIR, "mobile_390_labM1_intro3.png"), fullPage: true });
      }

      await advancePastIntros(page);
      await page.waitForTimeout(260);
      await assertCanvasRendered(page, `m1-step1-${vpW}x${vpH}`, vpW, vpH, { minHeight: 560 });
      const m1StepMetrics = await page.evaluate(() => {
        const story = document.querySelector(".pe-prompt-story");
        return {
          kicker: document.querySelector(".pe-prompt-kicker")?.textContent ?? "",
          overflowX: document.documentElement.scrollWidth - document.documentElement.clientWidth,
          storyClipped: story ? story.scrollHeight - story.clientHeight : 0
        };
      });
      expect(m1StepMetrics.kicker).toContain("Explore Forward vs Reverse KL Fit");
      expect(m1StepMetrics.overflowX, `M.1 step1 ${vpW}x${vpH} overflowX`).toBeLessThanOrEqual(2);
      expect(m1StepMetrics.storyClipped, `M.1 step1 ${vpW}x${vpH} story unclipped`).toBeLessThanOrEqual(2);
      if (saveShots) {
        await page.locator(".pe-prompt-card .pe-slide-deep-dive-btn").click();
        await expect(page.locator(".pe-deep-dive-drawer")).toBeVisible();
        await expect(page.locator(".pe-deep-dive-drawer .pe-dive.is-active-slide[open]").first()).toBeVisible();
        await expect(page.locator(".pe-deep-dive-drawer .katex-error")).toHaveCount(0);
        await page.locator(".pe-deep-dive-drawer .pe-icon-close").click();
        await expect(page.locator(".pe-deep-dive-drawer")).toBeHidden();
        await page.screenshot({ path: path.join(SCREENSHOT_DIR, "mobile_390_labM1_step1.png"), fullPage: true });
      }
    }

    // 3. Short Landscape Phone (844x390) multi-control Guided Mode on L.3
    await page.setViewportSize({ width: 844, height: 390 });
    await page.goto("/#lab=distributed-5d-parallelism-zero-fsdp");
    await page.evaluate(() => document.fonts.ready);
    await page.waitForTimeout(350);
    await advancePastIntros(page);
    await page.waitForTimeout(300);

    const lsL3 = await page.evaluate(() => {
      const p = document.querySelector(".pe-prompt-card")?.getBoundingClientRect();
      const c = document.querySelector(".pe-step-controls-bar")?.getBoundingClientRect();
      const d = document.querySelector(".pe-action-dock")?.getBoundingClientRect();
      const overlapPD =
        p && d ? p.right > d.left + 2 && p.left < d.right - 2 && p.bottom > d.top + 2 && p.top < d.bottom - 2 : false;
      const overlapPC =
        p && c ? p.right > c.left + 2 && p.left < c.right - 2 && p.bottom > c.top + 2 && p.top < c.bottom - 2 : false;
      return {
        overflowX: document.documentElement.scrollWidth - document.documentElement.clientWidth,
        promptW: p ? p.width : 999,
        controlsTop: c ? c.top : 999,
        overlapPD,
        overlapPC
      };
    });
    expect(lsL3.overflowX, "844x390 L.3 horizontal overflow").toBeLessThanOrEqual(2);
    expect(lsL3.promptW, "844x390 L.3 prompt rail <= 380px").toBeLessThanOrEqual(380);
    expect(lsL3.controlsTop, "844x390 L.3 controls bar should stay in bottom band (>= 250px)").toBeGreaterThanOrEqual(250);
    expect(lsL3.overlapPD, "844x390 L.3 prompt must not overlap action dock").toBe(false);
    expect(lsL3.overlapPC, "844x390 L.3 prompt must not overlap controls bar").toBe(false);
    await page.screenshot({ path: path.join(SCREENSHOT_DIR, "mobile_844x390_labL3_landscape.png") });

    expect(errors, `Adversarial Regression E2E errors: ${errors.join(" | ")}`).toEqual([]);
  });

  test("Responsive Mobile & Tablet Viewports: Overview, Guided HUD, Touch Pinch-Zoom, Sandbox 3-Snap Sheet & Short Landscape", async ({
    page
  }) => {
    test.setTimeout(180_000);
    const errors = attachErrorCollector(page);

    // 1. iPhone SE (375x667) Overview
    await page.setViewportSize({ width: 375, height: 667 });
    await page.goto("/");
    await page.evaluate(() => document.fonts.ready);
    await page.waitForTimeout(350);

    const ovOverflow = await page.evaluate(
      () => document.documentElement.scrollWidth - document.documentElement.clientWidth
    );
    expect(ovOverflow, "375x667 Overview horizontal overflow").toBeLessThanOrEqual(2);

    const headerBox = await page.locator(".pe-header").boundingBox();
    expect(headerBox, "375x667 sticky header box").not.toBeNull();
    expect(headerBox!.height, "375x667 sticky header height <= 155px").toBeLessThanOrEqual(155);

    // Switch to Grid view and verify citation pill expansion
    await page.getByRole("group", { name: "View mode" }).getByRole("button", { name: "Grid" }).click();
    await page.waitForTimeout(200);
    const firstRefPill = page.locator(".pe-grid-view .pe-lab-card .pe-refs-pill").first();
    await expect(firstRefPill).toBeVisible();
    await firstRefPill.click();
    await expect(page.locator(".pe-grid-view .pe-lab-card .pe-card-refs-list").first()).toBeVisible();

    // Switch back to Concept Map and open Pillar 1 tray
    await page.getByRole("group", { name: "View mode" }).getByRole("button", { name: "Map" }).click();
    await page.waitForTimeout(200);
    await page.locator(".pe-pillar-node.pe-node-pillar1").first().click();
    await expect(page.locator(".pe-pillar-tray")).toBeVisible();
    await page.waitForTimeout(250);
    const trayOverflow = await page.evaluate(() => {
      const head = document.querySelector(".pe-tray-head");
      return head ? head.scrollWidth - head.clientWidth : 0;
    });
    expect(trayOverflow, "375x667 Pillar 1 tray head overflow").toBeLessThanOrEqual(2);
    await page.screenshot({ path: path.join(SCREENSHOT_DIR, "mobile_375_overview.png") });

    // 2. iPhone 14 (390x844) Guided Lab 0.1 + Prompt Collapse + Touch Pinch-Zoom
    await page.setViewportSize({ width: 390, height: 844 });
    await page.goto("/#lab=conservation-projection");
    await page.evaluate(() => document.fonts.ready);
    await page.waitForTimeout(350);

    await expect(page.locator(".pe-topbar-lab-code")).toBeVisible();
    await expect(page.locator(".pe-page-counter")).toBeVisible();
    await expect(page.locator(".pe-page-next-btn")).toBeVisible();

    await advancePastIntros(page);
    await expect(page.locator(".pe-hud-corner")).toBeVisible();
    await page.waitForTimeout(300);

    const guidedBoxes = await page.evaluate(() => {
      const r = (sel: string) => {
        const el = document.querySelector(sel);
        if (!el) return null;
        const b = el.getBoundingClientRect();
        return { left: b.left, right: b.right, top: b.top, bottom: b.bottom, width: b.width, height: b.height };
      };
      return {
        prompt: r(".pe-prompt-card"),
        task: r(".pe-prompt-task"),
        hud: r(".pe-hud-corner"),
        controls: r(".pe-step-controls-bar"),
        dock: r(".pe-action-dock"),
        topbarLab: r(".pe-topbar-lab"),
        prevBtn: r(".pe-page-prev-btn"),
        nextBtn: r(".pe-page-next-btn"),
        topbarRight: r(".pe-topbar-right"),
        overflowX: document.documentElement.scrollWidth - document.documentElement.clientWidth
      };
    });
    expect(guidedBoxes.overflowX, "390x844 Guided horizontal overflow").toBeLessThanOrEqual(2);
    expect(guidedBoxes.topbarLab).not.toBeNull();
    expect(guidedBoxes.prevBtn).not.toBeNull();
    expect(guidedBoxes.nextBtn).not.toBeNull();
    expect(guidedBoxes.topbarRight).not.toBeNull();
    expect(
      guidedBoxes.topbarLab!.right,
      "390x844 topbar lab chip must not collide with previous button"
    ).toBeLessThanOrEqual(guidedBoxes.prevBtn!.left + 1);
    expect(
      guidedBoxes.nextBtn!.right,
      "390x844 topbar next button must not collide with right controls"
    ).toBeLessThanOrEqual(guidedBoxes.topbarRight!.left + 1);
    expect(guidedBoxes.prompt).not.toBeNull();
    expect(guidedBoxes.task).not.toBeNull();
    expect(guidedBoxes.hud).not.toBeNull();
    expect(guidedBoxes.dock).not.toBeNull();
    expect(
      guidedBoxes.task!.bottom,
      "390x844 prompt task instruction must stay visible inside prompt card"
    ).toBeLessThanOrEqual(guidedBoxes.prompt!.bottom + 2);
    expect(
      guidedBoxes.prompt!.bottom,
      "390x844 prompt card should sit above HUD stack"
    ).toBeLessThanOrEqual(guidedBoxes.hud!.top + 3);
    expect(
      guidedBoxes.hud!.bottom,
      "390x844 HUD stack should sit above action dock"
    ).toBeLessThanOrEqual(guidedBoxes.dock!.top + 2);
    await page.screenshot({ path: path.join(SCREENSHOT_DIR, "mobile_390_lab01_guided.png") });

    // Collapse & re-expand prompt card
    const collapseBtn = page.locator(".pe-prompt-collapse-btn").first();
    await expect(collapseBtn).toBeVisible();
    await collapseBtn.click();
    await expect(page.locator(".pe-prompt-card")).toHaveClass(/is-collapsed/);
    await collapseBtn.click();
    await expect(page.locator(".pe-prompt-card")).not.toHaveClass(/is-collapsed/);

    // Synthetic 2-finger touch pinch-out gesture
    const zoomResetBtn = page.getByRole("group", { name: "Canvas zoom controls" }).getByRole("button", { name: "Reset zoom" });
    await page.evaluate(() => {
      const canvas = document.querySelector("canvas.pe-canvas") as HTMLCanvasElement;
      const rect = canvas.getBoundingClientRect();
      const cx = rect.left + rect.width * 0.5;
      const cy = rect.top + rect.height * 0.58;
      const send = (type: string, id: number, x: number, y: number) => {
        canvas.dispatchEvent(
          new PointerEvent(type, {
            pointerId: id,
            pointerType: "touch",
            clientX: x,
            clientY: y,
            bubbles: true,
            cancelable: true
          })
        );
      };
      send("pointerdown", 11, cx - 40, cy);
      send("pointerdown", 12, cx + 40, cy);
      for (const half of [55, 70, 85]) {
        send("pointermove", 11, cx - half, cy);
        send("pointermove", 12, cx + half, cy);
      }
      send("pointerup", 11, cx - 85, cy);
      send("pointerup", 12, cx + 85, cy);
    });
    await page.waitForTimeout(350);
    const pinchedPct = parseInt((await zoomResetBtn.innerText()).trim(), 10);
    expect(pinchedPct, `390x844 pinch-out zoom should exceed 115%, got ${pinchedPct}%`).toBeGreaterThan(115);
    await zoomResetBtn.click();
    await page.waitForTimeout(350);

    // 3. iPhone 14 (390x844) Lab 4.6 3-panel synthesis stack via mobile next button
    await page.goto("/#lab=scene-reps-tsdf-nerf-4dgs");
    await page.evaluate(() => document.fonts.ready);
    await page.waitForTimeout(350);
    const mobileNextBtn = page.locator(".pe-page-next-btn");
    for (let step = 0; step < 16; step++) {
      const promptText = await page.locator(".pe-prompt-card").innerText();
      if (/Pick Your Representation/i.test(promptText)) break;
      if (await mobileNextBtn.isDisabled()) break;
      await mobileNextBtn.click();
      await page.waitForTimeout(120);
    }
    await page.waitForTimeout(350);

    const bandActivity = await page.evaluate(() => {
      const el = document.querySelector("canvas.pe-canvas") as HTMLCanvasElement;
      const rect = el.getBoundingClientRect();
      const sx = el.width / Math.max(1, rect.width);
      const sy = el.height / Math.max(1, rect.height);
      const ctx = el.getContext("2d")!;
      const countBand = (f0: number, f1: number) => {
        const y0 = rect.height * f0;
        const y1 = rect.height * f1;
        const d = ctx.getImageData(
          Math.floor(24 * sx),
          Math.floor(y0 * sy),
          Math.floor((rect.width - 48) * sx),
          Math.floor((y1 - y0) * sy)
        ).data;
        let n = 0;
        for (let i = 0; i < d.length; i += 16) {
          if (d[i + 3] > 0 && (d[i] < 245 || d[i + 1] < 245 || d[i + 2] < 245)) n++;
        }
        return n;
      };
      return [countBand(0.06, 0.32), countBand(0.38, 0.64), countBand(0.70, 0.95)];
    });
    expect(bandActivity[0], "390x844 Lab 4.6 top band rendered").toBeGreaterThan(10);
    expect(bandActivity[1], "390x844 Lab 4.6 middle band rendered").toBeGreaterThan(10);
    expect(bandActivity[2], "390x844 Lab 4.6 bottom band rendered").toBeGreaterThan(10);
    await page.screenshot({ path: path.join(SCREENSHOT_DIR, "mobile_390_lab46_3stack.png") });

    // 4. iPhone 14 (390x844) Lab 1.1 Sandbox 3-snap bottom sheet
    await page.goto("/#lab=compressible-mach-yplus");
    await page.evaluate(() => document.fonts.ready);
    await page.waitForTimeout(350);
    await page.locator(".pe-mode-switch").getByRole("button", { name: "Sandbox" }).click();
    await page.waitForTimeout(350);

    const ws11 = page.locator('.pe-workspace[data-lab-slug="compressible-mach-yplus"]');
    await expect(ws11).toHaveClass(/sheet-peek/);
    const zoomBox = await page.getByRole("group", { name: "Canvas zoom controls" }).boundingBox();
    expect(zoomBox, "390x844 Sandbox zoom controls visible").not.toBeNull();
    expect(zoomBox!.x, "390x844 zoom x >= 0").toBeGreaterThanOrEqual(0);
    expect(zoomBox!.x + zoomBox!.width, "390x844 zoom right <= 390").toBeLessThanOrEqual(391);
    await page.screenshot({ path: path.join(SCREENSHOT_DIR, "mobile_390_lab11_sandbox_sheet.png") });

    const sheetCycleBtn = page.locator(".pe-right .pe-panel-head .pe-icon-close");
    await sheetCycleBtn.click();
    await page.waitForTimeout(200);
    await expect(ws11).toHaveClass(/sheet-full/);
    await sheetCycleBtn.click();
    await page.waitForTimeout(220);
    await expect(ws11).toHaveClass(/sheet-collapsed/);
    const collapsedBox = await page.locator("aside.pe-right").boundingBox();
    expect(collapsedBox!.height, "390x844 collapsed sheet <= 64px").toBeLessThanOrEqual(64);
    await sheetCycleBtn.click();
    await page.waitForTimeout(200);
    await expect(ws11).toHaveClass(/sheet-peek/);

    // 5. Short Landscape Phone (844x390) Guided Lab 0.1
    await page.setViewportSize({ width: 844, height: 390 });
    await page.goto("/#lab=conservation-projection");
    await page.evaluate(() => document.fonts.ready);
    await page.waitForTimeout(350);
    await advancePastIntros(page);
    await page.waitForTimeout(300);

    const lsMetrics = await page.evaluate(() => {
      const p = document.querySelector(".pe-prompt-card")?.getBoundingClientRect();
      const d = document.querySelector(".pe-action-dock")?.getBoundingClientRect();
      const overlap =
        p && d
          ? p.right > d.left + 2 &&
            p.left < d.right - 2 &&
            p.bottom > d.top + 2 &&
            p.top < d.bottom - 2
          : true;
      return {
        promptW: p ? p.width : 999,
        promptDockOverlap: overlap,
        overflowX: document.documentElement.scrollWidth - document.documentElement.clientWidth
      };
    });
    expect(lsMetrics.overflowX, "844x390 landscape horizontal overflow").toBeLessThanOrEqual(2);
    expect(lsMetrics.promptW, "844x390 landscape left rail <= 380px").toBeLessThanOrEqual(380);
    expect(
      lsMetrics.promptDockOverlap,
      "844x390 landscape prompt card and action dock must not overlap"
    ).toBe(false);
    await page.screenshot({ path: path.join(SCREENSHOT_DIR, "mobile_844x390_landscape.png") });

    // 6. iPad Portrait (768x1024) Overview Grid (2 columns)
    await page.setViewportSize({ width: 768, height: 1024 });
    await page.goto("/");
    await page.evaluate(() => document.fonts.ready);
    await page.waitForTimeout(300);
    await page.getByRole("group", { name: "View mode" }).getByRole("button", { name: "Grid" }).click();
    await page.waitForTimeout(250);
    const colXs = await page.evaluate(() => {
      const cards = Array.from(document.querySelectorAll(".pe-grid-view .pe-lab-card")).slice(0, 4);
      const firstTop = cards[0]?.getBoundingClientRect().top ?? 0;
      return cards
        .filter((c) => Math.abs(c.getBoundingClientRect().top - firstTop) < 10)
        .map((c) => Math.round(c.getBoundingClientRect().left));
    });
    expect(colXs.length, "768x1024 tablet Grid row 1 should have 2 columns").toBe(2);
    await page.screenshot({ path: path.join(SCREENSHOT_DIR, "tablet_768_overview.png") });

    // 7. iPad Landscape (1024x768) Guided Lab 0.1 (no prompt/HUD intersection)
    await page.setViewportSize({ width: 1024, height: 768 });
    await page.goto("/#lab=conservation-projection");
    await page.evaluate(() => document.fonts.ready);
    await page.waitForTimeout(350);
    await advancePastIntros(page);
    await page.waitForTimeout(300);

    const overlap = await page.evaluate(() => {
      const a = document.querySelector(".pe-prompt-card")?.getBoundingClientRect();
      const b = document.querySelector(".pe-hud-corner")?.getBoundingClientRect();
      if (!a || !b) return true;
      return a.right > b.left + 2 && a.left < b.right - 2 && a.bottom > b.top + 2 && a.top < b.bottom - 2;
    });
    expect(overlap, "1024x768 tablet prompt card and HUD must not overlap").toBe(false);
    await page.screenshot({ path: path.join(SCREENSHOT_DIR, "tablet_1024_lab01_guided.png") });

    // 8. iPhone 14 (390x844) New PBDL Labs (0.10 & 1.12) and Expansion Labs (L.7 & V.3) zero overflow & non-overlapping HUD
    await page.setViewportSize({ width: 390, height: 844 });
    for (const [slug, shotName] of [
      ["pinns-vs-diffphys-solver-in-loop", "mobile_390_lab010_guided.png"],
      ["diffusion-graph-nets-bifurcation-w2", "mobile_390_lab112_guided.png"],
      ["rlhf-ppo-boltzmann-dpo-alignment", "mobile_390_labL7_guided.png"],
      ["lidar-sparse-conv-bev-occupancy-fusion", "mobile_390_labV3_guided.png"]
    ] as const) {
      await page.goto(`/#lab=${slug}`);
      await page.evaluate(() => document.fonts.ready);
      await page.waitForTimeout(320);
      await advancePastIntros(page);
      await page.waitForTimeout(280);
      const mob = await page.evaluate(() => {
        const r = (sel: string) => {
          const el = document.querySelector(sel);
          if (!el) return null;
          const b = el.getBoundingClientRect();
          return { top: b.top, bottom: b.bottom };
        };
        return {
          overflowX: document.documentElement.scrollWidth - document.documentElement.clientWidth,
          prompt: r(".pe-prompt-card"),
          hud: r(".pe-hud-corner"),
          dock: r(".pe-action-dock")
        };
      });
      expect(mob.overflowX, `390x844 ${slug} horizontal overflow`).toBeLessThanOrEqual(2);
      expect(mob.prompt, `390x844 ${slug} prompt visible`).not.toBeNull();
      expect(mob.hud, `390x844 ${slug} hud visible`).not.toBeNull();
      expect(mob.dock, `390x844 ${slug} dock visible`).not.toBeNull();
      expect(mob.prompt!.bottom, `390x844 ${slug} prompt above hud`).toBeLessThanOrEqual(mob.hud!.top + 3);
      expect(mob.hud!.bottom, `390x844 ${slug} hud above dock`).toBeLessThanOrEqual(mob.dock!.top + 2);
      await expect(page.locator(".katex-error"), `390x844 ${slug} zero katex error`).toHaveCount(0);
      await page.screenshot({ path: path.join(SCREENSHOT_DIR, shotName) });
    }

    // 9. iPhone 14 (390x844) Lab 0.4 Multi-Stage (Intro 3 2D Slice, Step 1 2D Slice ON, Step 2 Multigrid)
    await page.setViewportSize({ width: 390, height: 844 });
    await page.goto("/#lab=pde-archetypes-greens-solvers");
    await page.evaluate(() => document.fonts.ready);
    await page.waitForTimeout(320);
    const mobNext04 = page.locator(".pe-page-next-btn");
    for (let s = 0; s < 6; s++) {
      const promptText = await page.locator(".pe-prompt-card").innerText();
      if (/What Green's Function/i.test(promptText)) break;
      if (await mobNext04.isDisabled()) break;
      await mobNext04.click();
      await page.waitForTimeout(180);
    }
    await page.waitForTimeout(300);
    await expect(page.locator(".katex-error"), "390x844 Lab 0.4 intro3 zero katex error").toHaveCount(0);
    await assertCanvasRendered(page, "mobile_390_lab04_intro3_2dslice", 390, 844, { minHeight: 560 });
    await page.screenshot({ path: path.join(SCREENSHOT_DIR, "mobile_390_lab04_intro3_2dslice.png") });

    await advancePastIntros(page);
    await page.waitForTimeout(260);
    await expect(
      page.locator('.pe-workspace[data-lab-slug="pde-archetypes-greens-solvers"]')
    ).toHaveAttribute("data-page-kind", "manipulate");
    const sliceToggle = page
      .locator(".pe-step-controls-bar .pe-toggle-row", { hasText: /2D Poisson Slice/i })
      .locator('button[role="switch"]');
    await expect(sliceToggle).toBeVisible();
    if ((await sliceToggle.getAttribute("aria-checked")) !== "true") {
      await sliceToggle.click();
      await page.waitForTimeout(320);
    }
    await expect(sliceToggle).toHaveAttribute("aria-checked", "true");
    await expect(page.locator(".katex-error"), "390x844 Lab 0.4 step1 zero katex error").toHaveCount(0);
    const mob04Overflow = await page.evaluate(
      () => document.documentElement.scrollWidth - document.documentElement.clientWidth
    );
    expect(mob04Overflow, "390x844 Lab 0.4 step1 horizontal overflow").toBeLessThanOrEqual(2);
    await assertCanvasRendered(page, "mobile_390_lab04_step1_2dslice", 390, 844, { minHeight: 560 });
    await page.screenshot({ path: path.join(SCREENSHOT_DIR, "mobile_390_lab04_step1_2dslice.png") });

    for (let s = 0; s < 10; s++) {
      const promptText = await page.locator(".pe-prompt-card").innerText();
      if (/Why Local Smoothers Stall/i.test(promptText)) break;
      if (await mobNext04.isDisabled()) break;
      await mobNext04.click();
      await page.waitForTimeout(160);
    }
    await page.waitForTimeout(300);
    await expect(page.locator(".katex-error"), "390x844 Lab 0.4 step2 zero katex error").toHaveCount(0);
    await assertCanvasRendered(page, "mobile_390_lab04_step2_multigrid", 390, 844, { minHeight: 560 });
    await page.screenshot({ path: path.join(SCREENSHOT_DIR, "mobile_390_lab04_step2_multigrid.png") });

    // 10. iPhone 14 (390x844) Lab 4.4 Multi-Stage + Desktop (1440x900) Step 4 Synthesis
    await page.goto("/#lab=so3-quaternions-lie-algebra");
    await page.evaluate(() => document.fonts.ready);
    await page.waitForTimeout(320);
    const mobNext44 = page.locator(".pe-page-next-btn");
    const lab44Stages: Array<[RegExp, string]> = [
      [/ZYX Euler Gimbal Lock/i, "mobile_390_lab44_step1_gimbal.png"],
      [/Quaternion Double-Cover & Shortest-Arc SLERP/i, "mobile_390_lab44_step2_slerp.png"],
      [/6-Pt Alignment: Euclidean Shear/i, "mobile_390_lab44_step3_align.png"],
      [/Full Lie-Group Kinematics Synthesis/i, "mobile_390_lab44_step4_synthesis.png"]
    ];
    for (const [titleRe, shotName] of lab44Stages) {
      for (let s = 0; s < 16; s++) {
        const promptText = await page.locator(".pe-prompt-card").innerText();
        const kind = await page
          .locator('.pe-workspace[data-lab-slug="so3-quaternions-lie-algebra"]')
          .getAttribute("data-page-kind");
        if (kind === "manipulate" && titleRe.test(promptText)) break;
        if (await mobNext44.isDisabled()) break;
        await mobNext44.click();
        await page.waitForTimeout(160);
      }
      await page.waitForTimeout(300);
      const ov = await page.evaluate(
        () => document.documentElement.scrollWidth - document.documentElement.clientWidth
      );
      expect(ov, `${shotName} horizontal overflow`).toBeLessThanOrEqual(2);
      await expect(page.locator(".katex-error"), `${shotName} zero katex error`).toHaveCount(0);
      await assertCanvasRendered(page, shotName, 390, 844, { minHeight: 560 });
      await page.screenshot({ path: path.join(SCREENSHOT_DIR, shotName) });
    }

    await page.setViewportSize({ width: 1440, height: 900 });
    await page.waitForTimeout(350);
    await expect(page.locator(".katex-error"), "desktop_1440_lab44_step4 zero katex error").toHaveCount(0);
    await assertCanvasRendered(page, "desktop_1440_lab44_step4_synthesis");
    await page.screenshot({ path: path.join(SCREENSHOT_DIR, "desktop_1440_lab44_step4_synthesis.png") });

    expect(errors, `Responsive E2E errors: ${errors.join(" | ")}`).toEqual([]);
  });

  test("Dark Mode Toggle (Half-Moon <-> Sun): Overview, Persistence, Lab Canvas & Mobile Topbar", async ({
    page
  }) => {
    test.setTimeout(90_000);
    const errors = attachErrorCollector(page);

    await page.setViewportSize({ width: 1440, height: 900 });
    await page.goto("/");
    await page.evaluate(() => localStorage.clear());
    await page.reload();
    await page.evaluate(() => document.fonts.ready);
    await page.waitForTimeout(300);

    // Light mode starts with Half-Moon button
    const moonBtn = page.getByRole("button", { name: "Switch to dark mode" });
    await expect(moonBtn).toBeVisible();
    await expect(moonBtn).toHaveAttribute("data-theme-current", "light");
    await moonBtn.click();
    await page.waitForTimeout(250);

    // Dark mode turns body pure black, background canvas black, and shows Sun button
    const sunBtn = page.getByRole("button", { name: "Switch to light mode" });
    await expect(sunBtn).toBeVisible();
    await expect(sunBtn).toHaveAttribute("data-theme-current", "dark");
    const ovTheme = await page.evaluate(() => {
      const c = document.querySelector("canvas.pe-overview-bg") as HTMLCanvasElement | null;
      let px: number[] = [];
      if (c) {
        const ctx = c.getContext("2d");
        if (ctx) {
          px = Array.from(ctx.getImageData(Math.floor(c.width / 2), Math.floor(c.height / 2), 1, 1).data);
        }
      }
      return {
        dataTheme: document.documentElement.dataset.theme,
        bodyBg: getComputedStyle(document.body).backgroundColor,
        px
      };
    });
    expect(ovTheme.dataTheme).toBe("dark");
    expect(ovTheme.bodyBg).toBe("rgb(0, 0, 0)");
    expect(ovTheme.px.slice(0, 3), "Overview dark grid pixel should be near pure black").toEqual(
      expect.arrayContaining([expect.any(Number)])
    );
    expect(ovTheme.px[0]).toBeLessThan(30);
    expect(ovTheme.px[1]).toBeLessThan(30);
    expect(ovTheme.px[2]).toBeLessThan(30);

    // Expand F0 Foundations to verify dark pillar accent and SVG thumbnails
    await page.locator(".pe-pillar-node.pe-node-foundations").first().click();
    await expect(page.locator(".pe-pillar-tray")).toBeVisible();
    await page.waitForTimeout(300);
    await page.screenshot({ path: path.join(SCREENSHOT_DIR, "dark_overview_1440.png") });

    // Reload persistence check
    await page.reload();
    await page.evaluate(() => document.fonts.ready);
    await page.waitForTimeout(250);
    expect(await page.evaluate(() => document.documentElement.dataset.theme)).toBe("dark");
    await expect(page.getByRole("button", { name: "Switch to light mode" })).toBeVisible();

    // Lab M.1 Guided dark canvas check
    await page.goto("/#lab=bayes-decision-kl-divergence");
    await page.evaluate(() => document.fonts.ready);
    await page.waitForTimeout(350);
    await advancePastIntros(page);
    await page.waitForTimeout(320);
    const m1Pixels = await page.evaluate(() => {
      const c = document.querySelector("canvas.pe-canvas") as HTMLCanvasElement | null;
      if (!c) return { dark: 0, bright: 0 };
      const ctx = c.getContext("2d");
      if (!ctx) return { dark: 0, bright: 0 };
      const data = ctx.getImageData(0, 0, c.width, c.height).data;
      let dark = 0;
      let bright = 0;
      for (let i = 0; i < data.length; i += 64) {
        const lum = 0.2126 * data[i] + 0.7152 * data[i + 1] + 0.0722 * data[i + 2];
        if (lum < 25) dark += 1;
        if (lum > 100) bright += 1;
      }
      return { dark, bright };
    });
    expect(m1Pixels.dark, "Dark M.1 canvas should contain black background pixels").toBeGreaterThan(200);
    expect(m1Pixels.bright, "Dark M.1 canvas should contain bright curve/text pixels").toBeGreaterThan(40);
    await page.screenshot({ path: path.join(SCREENSHOT_DIR, "dark_labM1_1440.png") });

    // Lab 1.3 Sandbox + Live Inspector + Deep Dive drawer in dark mode
    await page.goto("/#lab=generative-turbulence-pbfm");
    await page.evaluate(() => document.fonts.ready);
    await page.waitForTimeout(350);
    await page.locator(".pe-mode-switch").getByRole("button", { name: "Sandbox" }).click();
    await page.waitForTimeout(280);
    const inspTab = page.getByRole("tab", { name: "Live Inspector" });
    if (await inspTab.isVisible()) {
      await inspTab.click();
      await page.waitForTimeout(240);
    }
    const deepDiveTrigger = page.locator(".pe-deep-dive-trigger");
    await deepDiveTrigger.click();
    await expect(page.locator(".pe-deep-dive-drawer")).toBeVisible();
    await page.waitForTimeout(260);
    await page.screenshot({ path: path.join(SCREENSHOT_DIR, "dark_lab13_sandbox_1440.png") });

    // Mobile 360x667 (15px Linux scrollbar budget), 375x667 & 390x844 topbar collision checks on Lab 0.1
    await page.goto("/#lab=conservation-projection");
    for (const [w, h, save] of [
      [360, 667, false],
      [375, 667, false],
      [390, 844, true]
    ] as const) {
      await page.setViewportSize({ width: w, height: h });
      await page.evaluate(() => document.fonts.ready);
      await page.waitForTimeout(320);
      const metrics = await page.evaluate(() => {
        const r = (sel: string) => {
          const el = document.querySelector(sel);
          if (!el) return null;
          const b = el.getBoundingClientRect();
          return { left: b.left, right: b.right };
        };
        return {
          overflowX: document.documentElement.scrollWidth - document.documentElement.clientWidth,
          topbarLab: r(".pe-topbar-lab"),
          prevBtn: r(".pe-page-prev-btn"),
          nextBtn: r(".pe-page-next-btn"),
          topbarRight: r(".pe-topbar-right")
        };
      });
      expect(metrics.overflowX, `${w}x${h} dark Lab 0.1 overflowX`).toBeLessThanOrEqual(2);
      expect(metrics.topbarLab!.right, `${w}x${h} lab chip vs prev btn`).toBeLessThanOrEqual(
        metrics.prevBtn!.left + 1
      );
      expect(metrics.nextBtn!.right, `${w}x${h} next btn vs right controls`).toBeLessThanOrEqual(
        metrics.topbarRight!.left + 1
      );
      if (save) {
        await page.screenshot({ path: path.join(SCREENSHOT_DIR, "dark_lab01_mobile_390.png") });
      }
    }

    // Toggle back to light mode via Sun button
    await page.getByRole("button", { name: "Switch to light mode" }).click();
    await page.waitForTimeout(250);
    const backToLight = await page.evaluate(() => ({
      dataTheme: document.documentElement.dataset.theme,
      bodyBg: getComputedStyle(document.body).backgroundColor
    }));
    expect(backToLight.dataTheme).toBe("light");
    expect(backToLight.bodyBg).toBe("rgb(255, 255, 255)");
    await expect(page.getByRole("button", { name: "Switch to dark mode" })).toBeVisible();

    expect(errors, `Dark mode E2E errors: ${errors.join(" | ")}`).toEqual([]);
  });
});
