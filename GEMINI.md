---
description: First-principles explanation rubric, real-vs-artifact clarity rules, per-slide Deep Dive rules, non-spoiling exercise design, and style guardrails for Physical AI Studying Gym labs.
---

# Physical AI Studying Gym: Explanation & Pedagogy Guide

This file defines how every lab, intro slide, Concept Bridge, step prompt, `whyExplanation`, per-slide `diveDeeper` entry, exercise goal, and mastery quiz in **Physical AI Studying Gym** must build intuition and genuine understanding.

- **Gold-standard exemplars:**
  - [labM1DecisionKl.ts](src/labs/mlTheory/labM1DecisionKl.ts) (**Lab `M.1`: Bayesian Decision Theory, Entropy & KL Divergence**)
  - [lab01Conservation.ts](src/labs/foundations/lab01Conservation.ts) (**Lab `0.1`: Conservation Laws & Leray Projection**)
  - [lab04PdeArchetypes.ts](src/labs/foundations/lab04PdeArchetypes.ts) (**Lab `0.4`: PDE Archetypes, Green's Functions & Multigrid**)

Whenever you author or revise explanatory prose in `src/labs/**`, `src/data/**`, or UI copy, apply every principle below.

---

## Eight First Principles for Building Explanations

### 1. Pair a Relatable Physical Hook With Explicit Visual Grounding
Every opening slide (`introPages[0]`) and every newly switched canvas view must do **both** jobs together:
1. Anchor the puzzle in tangible everyday physical intuition (squeezing a sealed plastic water bottle, checking a weather forecast for a rare storm alert, plucking a pinned 1-meter guitar string, holding a gallon of milk at arm's length, walking a dark hallway counting paces, sliding a coaster across hidden ice).
2. Tell the reader plainly what is drawn **on this screen right now**: the domain, axes, units, arrows, colors, dashed vs. solid curves, and draggable handles.

> **Forbidden Slide-1 anti-pattern:** Never open Slide 1 with a dry UI table of contents listing hidden future panels full of undefined jargon (for example, `"This lab switches across three views: a 4x4 mask, 256-bin steps, and an OOD intruder"`). Equally, never open with an abstract metaphor that leaves the live plot on screen unexplained.

### 2. Zero Orphan Concepts & Simple One-Idea Sentences
Assume the reader is curious and intelligent but does **not** carry specialist CFD, FEM, Lie-algebra, control, probability, information-theory, or RL jargon in memory.
- **One Simple Sentence First:** Introduce every new concept, term, unit, or symbol in **one simple, jargon-free sentence** before elaborating. Avoid dense, multi-clause, formula-packed sentences.
- **Explain Meaning, Need, and Interest:** Right after introducing a concept, explain in simple sentences:
  1. What it means in plain physical or intuitive language.
  2. **Why we need it** (what real decision, prediction, communication task, or solver fails without it).
  3. **Why it is interesting** or surprising.
  4. **How it connects backward** to the previous slide's insight and **forward** to upcoming slides or labs.
- **Never Assume Background Terms:** Do not drop phrases like `"minimum average code length in nats"` without first explaining what a message code length is (short codes for common events, long codes for rare events) and what a `nat` measures (one natural-logarithm unit of surprise, equal to about `1.44` binary yes/no `bits`).
- **Every Variable and Subscript Defined on First Use:** Never write a symbol like `$L_{12}$`, `$\lambda$`, `$\alpha$`, `$\beta$`, `$\gamma_{nk}$`, `$\Psi$`, `$C_1$`, or `$C_2$` without immediately stating in plain words what the base letter and every subscript stand for (for example, which class is true versus predicted in `$L_{12}$`, or that precision is inverse variance `$1/\sigma^2$`). Make control labels equally self-explanatory (`"False-Neg Cost L12"` rather than cryptic shorthand).
- **Explicit Concept-Relationship Bridges:** Whenever two or more related quantities appear together (such as Shannon entropy `$H[p]$`, cross-entropy `$H(p,q)$`, and KL divergence `$KL(p \parallel q) = H(p,q) - H[p]$`; variance and precision; marginal log-likelihood and ELBO; or plug-in MAP logits and probit-moderated probabilities), walk through *how* one builds from the other in plain cause-and-effect prose before stating the formula.
- **No Rushed Equation Dumps:** Never end a slide abruptly on an unmotivated line like `"Class risks are ..."` without explaining why we compute those risks and how the insight feeds into the next step of the lecture.
- **Unhurried, Longer Slide Text Allowed:** Write **5 to 10 simple, single-idea sentences (roughly `400` to `1,250` characters, optionally split into 2 short paragraphs separated by `\n\n`)** whenever needed for full clarity, motivation, and lecture continuity. Do not compress concepts into cryptic 2-sentence encyclopedia stubs.
- Do not assume linear completion of earlier labs. If a later lab mentions `Mach 1`, `CFL`, `SDF`, `SE(3)`, `NFE`, or `Sobolev`, re-ground it in one brief intuitive clause on first use in that lab.

### 3. Separate Real-World Nature/Hardware Phenomena From Simulation, CAD, Estimator, and Neural Artifacts
Whenever a failure, leak, spike, drift, or oscillation appears, explicitly tell the reader which bucket it belongs to:

- **Real physical nature or hardware phenomena:**
  - Incompressible whirlpool circulation (`Γ`, zero volume leak)
  - Sonic throat choking and Rankine-Hugoniot shock entropy loss
  - Adverse-pressure boundary-layer stall
  - Thin-shell accordion folding and grazing-bounce trajectory cliffs
  - CMOS rolling-shutter scanline skew and stereo `z²/(fB)` depth noise
  - Cattaneo-Mindlin rim micro-slip and harmonic-drive Stribeck stiction

- **Computer discretization, file-translation, estimator, or neural-model artifacts:**
  - Unprojected simulation volume leaks `u*` and collocated `±p` pressure checkerboards
  - Forward/Backward Euler energy drift and explicit CFL blowup
  - Gibbs shock ringing and Q4 FEM shear/volumetric locking
  - Unfiltered SIMP corner-hinge checkerboards
  - Dirty-CAD open gaps, flipped normals, and `euclidean_knn` cross-gap jumps
  - Euler `±90°` gimbal-lock coordinate singularities (real aircraft never jam in 3D space)
  - VIO/SLAM internal *pose belief* drift (the drone never teleports; its belief drifts)
  - IK `1/σ_min` division-by-zero spikes
  - MSE multimodal averaging, RFF jitter ringing, and neural negative eddy viscosity `ν_t < 0`

### 4. Follow What -> Why -> How, With Dedicated Per-Slide Deep Dives
Frame **What** is on screen and **Why** the puzzle is physically or practically interesting *before* introducing **How** the equation or algorithm resolves it.
- Keep `intro.body`, `bridge.body`, and `step.body` focused on clear intuition, motivation, and visual cause-and-effect in simple sentences. Move dense multi-term LaTeX formulas, proofs, edge cases, and systems details into `formalization` and the slide's dedicated `diveDeeper` entry.
- **Per-Slide Deep Dive Requirement:** Every single slide (`introPages`, `step.bridgePages`, and `steps`) MUST have a dedicated `DiveDeeperItem` in `lab.diveDeeper` linked via `slideId: "<exact-page-id>"` (or `slideIds: [...]`). When the learner clicks `"Deep Dive"` directly on a slide card, the drawer auto-expands that slide's technical deep dive (with mathematical derivation, systems/numerical nuances, display `formula`, and valid `citations`).

### 5. Build One Focal Idea Per Slide With Cohesive Lecture Continuity
Treat each lab as one cohesive lecture chapter rather than disconnected flashcards:
- **4 to 7 `introPages`:** Each consecutive intro page must change the visual state (`presetPatch`, `visibleLayers`, `canvasStage`, or `camera`) and introduce **one** focal building block. Never dump diagnostic charts in `introPages` before introducing the solver they diagnose, and never show two or three unrelated panels on Slide 1.
- **Purpose and baseline first:** Slide 1 states *what real physical, engineering, or ML problem we are solving*, *what breaks naively*, and *what is drawn right now* (including axis units and why any dynamic scale moves). Every error metric or spectrum must say *error against what*.
- **Backward & forward links:** Open every subsequent intro, bridge, and step by linking what the learner just saw on the previous slide to the next puzzle. Close each slide by clarifying why this insight matters for upcoming steps or labs.
- **Concept Bridges (`step.bridgePages`):** Insert 1 to 2 visual Concept Bridge slides whenever switching representations, grid layouts, discretizations, diagnostic plots, or problem regimes (such as moving from an exact 1D Green's tent to iterative grid residual/FFT diagnostics, or from Euler gimbals to unit quaternions).

### 6. Pure-Physics Motivation First on Pure-Physics Labs
Pure-physics labs (`0.1, 0.4, 0.5, 0.7, 1.1, 1.4, 1.5, 1.6, 1.7, 2.1, 2.4, 3.1, 3.4, 3.5, 3.6, 4.1, 4.4, 4.5, 5.4`) motivate every puzzle from nature, physics, and engineering first (why physicists and engineers care even without AI). Never open them with a `"Why Physical AI Cares"` kicker or a `"Why AI..."` title.

### 7. Non-Spoiling Exercises, Tradeoff Honesty & Rigorous Mastery Checks
- **Never give away the answer in `goal.prompt` or `tryPrompt`:** Forbid slider-recipe spoilers such as `"Adjust Mean μq >= 1.0 to trigger reverse mode-seeking behavior"` or `"Set False-Neg Cost L12 >= 2.5 and Reject Cost λ <= 0.30"`. Instead, state the **target phenomenon, physical regime, or quantitative outcome** the learner must produce using the visible handles and controls so the exercise genuinely tests understanding. Put optional conceptual nudges in `goal.hint` (shown only after an unsuccessful `Check`) and live readouts in `goal.progressText`.
- **Honest engineering tradeoffs:** When comparing two methods, explain the real tradeoff honestly (for example, why collocated grids stay popular on curved unstructured meshes despite needing Rhie-Chow stabilization, whereas staggered MAC avoids checkerboards automatically at the cost of separate face arrays).
- **Rich feedback:** Give every step a clear `whyExplanation` (first naming what problem or equation was just solved, then explaining *why* the learner's action produced the observed shift) and a 1-sentence `takeaway`.
- **5+ Conceptual `masteryQuiz` checks:** Finish every lab with at least **5 four-option `masteryQuiz` items** (`>= 3` distinct `correctIndex` values, non-spoiling first-attempt `hint`, plausible misconception distractors, and full `explanation`). Every mode, symbol, or term tested in a quiz must be prepared in the guided prose beforehand.

### 8. Pacing, Responsive Layout & Strict Typography Guardrails
- Write clear, unhurried slide prose (**5 to 10 simple sentences, roughly `400` to `1,250` characters**, optionally split into 2 short paragraphs with `\n\n`). Desktop `.pe-prompt-story` scrolls smoothly inside its card, and mobile scroll layout expands unclipped without horizontal overflow across desktop (`1440x900`), tablet (`1024x768`, `768x1024`), short landscape (`844x390`), and phones (`390x844`, `375x667`, `360x667`).
- **Zero em-dashes (`U+2014`) or disguised spaced dashes** (two hyphens surrounded by spaces, or an en-dash surrounded by spaces) anywhere in source files, lab prose, docs, or commit messages.
- **Zero leaked internal experiment/PR IDs** (`E003..E007`, `PR 1B`) or raw camelCase control keys (like `muQ` or `lambdaReject`) in user-facing prose.
- **Clean KaTeX boundaries:** Never nest `$...$` inside `**bold**` or `*italic*`, never put `$` inside backticks, never put raw `$...$` in unparsed plain-text fields (`title`, `kicker`, `shortTitle`, `subtitle`, `control.label`, `preset.label/description`), and keep dense multi-term equations inside `formalization.formula` and `diveDeeper`.

---

## Concrete Before / After Rewrite Examples

### Example A: Explaining Concepts Simply With Zero Assumed Jargon
- **Before (compressed jargon dump):**
  > Averaging that surprise over all outcomes produces Shannon entropy $H[p] = -\int p(x)\ln p(x)\,dx$, which is nature's unavoidable average surprise (and minimum average code length in nats) for draws from $p$.
- **After (simple one-idea sentences, plain definitions, unit clarity):**
  > When you send messages about outcomes drawn from nature, smart codes give short labels to common events and long labels to rare ones. The average length of those best possible labels is **Shannon entropy** $H[p]$. It measures nature's unavoidable average surprise for draws from $p(x)$. Here we measure surprise in **nats**, the natural-logarithm unit where one nat equals about `1.44` binary yes/no **bits**.

### Example B: Non-Spoiling Exercise Prompt
- **Before (gives away the exact slider recipe):**
  > Adjust Mean $\mu_q \ge 1.0$ to trigger reverse mode-seeking behavior.
- **After (tests conceptual understanding with optional `goal.hint`):**
  > Reposition the single bell curve $q(x)$ so it acts like a **mode-seeking** fit locked onto the right peak of $p(x)$ rather than averaging across the empty valley.

### Example C: Real Physics vs. Simulation Artifact
- **Before (blurs nature and solver error):**
  > Real water or air can develop mass leaks when tiny errors push fluid out of a spot, blowing up simulations.
- **After (explicit nature-vs-solver separation):**
  > In bulk real water or slow air (below Mach 0.3), mass and volume leaks never happen because internal pressure pushes back instantaneously so inflow equals outflow (`∇·u = 0`). The orange Fluid Source is an artificial numerical volume leak from an unprojected solver step `u*` before pressure correction runs.

### Example D: Embedded Lecture Continuity & Subscript Grounding (Classes `C1`, `C2`, Loss `L12`)
- **Before (rushes past definitions and ends on a bare equation):**
  > Given biomarker score $x$, blue $p(C_1 \mid x)$ is Healthy and red $p(C_2 \mid x)$ is Disease. Missing Disease incurs $L_{12}$, while a false alarm costs $L_{21} = 1$. Class risks are $R_1(x) = L_{12} p(C_2 \mid x)$ and $R_2(x) = L_{21} p(C_1 \mid x)$.
- **After (connects backward, defines every term gently, motivates why we care, connects forward):**
  > Earlier slides measured how closely a model curve matches reality, but accurate probabilities alone do not tell a doctor or robot what action to take. Consider a screening test with score $x$ and two possible true states: **Class** $C_1$ (blue curve) means a **Healthy** patient, and **Class** $C_2$ (red curve) means a patient with **Disease**. Mistakes carry unequal harm, so we assign a penalty to each wrong decision. Predicting Healthy ($C_1$) when the patient actually has Disease ($C_2$) is a **false negative** with cost $L_{12}$. Predicting Disease ($C_2$) when the patient is Healthy ($C_1$) is a **false alarm** with cost $L_{21} = 1$, such as ordering an extra follow-up test.\n\nWe compute the **expected risk** of each choice by multiplying the cost of being wrong by the probability of being wrong. Saying Healthy risks $R_1(x) = L_{12}\,p(C_2 \mid x)$, while saying Disease risks $R_2(x) = L_{21}\,p(C_1 \mid x)$. When we also let the system say "ask a specialist" at fixed **deferral cost** $\lambda$, it abstains wherever waiting is cheaper than either guess. That principle lets real medical AI and safety-critical robots avoid reckless mistakes on uncertain borderline cases, and next we extend the same entropy tools to pairs of coupled sensors.

---

## Automated Verification Gate

After editing any lab prose or rule file, run:

```bash
pnpm typecheck && pnpm test && pnpm build && pnpm test:e2e
```

[content.test.ts](src/data/__tests__/content.test.ts) enforces intro counts (`4..7`), step/bridge/whyExplanation minimum lengths, per-slide `diveDeeper` coverage across every intro, bridge, and step, non-spoiling exercise prompts, `>= 5` four-option mastery quizzes with `>= 3` distinct `correctIndex` values, KaTeX compilation (and no `$...$` inside bold/italic or plain unparsed labels), pure-physics kicker/title rules, zero em-dashes or disguised spaced dashes (including `GEMINI.md` and `README.md`), zero Slide-1 multi-view TOC dumps, zero leaked `Module A/B/C`, `Mode A/B/C`, or internal experiment/PR IDs, zero raw `pbdl-book` repo slug mentions, and `<= 18`-char HUD labels.
