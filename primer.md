# Physical AI Studying Gym: Pedagogical Authoring Primer

Read this entire primer before writing or rewriting any lab in `src/labs/`. Every agent editing slide prose, concept bridges, step prompts, or explanations must follow this guide alongside `GEMINI.md`.

---

## 1. Why We Need This Primer (Cognitive Load Theory)

Human **working memory** can actively juggle only **4 to 7 new chunks** at a time before comprehension stalls. **Long-term memory**, by contrast, stores vast networks of connected mental models (**schemas**). Once a learner builds a schema, recalling it counts as just *one* chunk.

When we explain a topic by opening with formal definitions, chained symbols, and edge cases all at once, we trigger **the Expert Blind Spot**: we forget what it feels like to see the symbols for the first time and overload working memory.

Every slide must actively manage the three types of cognitive load (Sweller):

1. **Manage Intrinsic Load (inherent complexity):**
   - Introduce **at most 1–2 new formal ideas or symbols per slide**.
   - Use **Segmenting** (one logical beat per paragraph) and **Pre-training** (explain a simpler building block before combining it into a system).
   - Start with a small, concrete case (2 items, 1D, or simple numbers) before generalizing to $N$ dimensions.
2. **Eliminate Extraneous Load (avoidable design friction):**
   - Never mention a visual element, gauge, or curve before explaining what it represents and why it is on screen (**Spatial Contiguity**).
   - Never pile multiple unfamiliar terms into one dense sentence.
   - Never force the reader to decode a new vocabulary word and a new mathematical idea at the exact same moment.
3. **Maximize Germane Load (productive schema building):**
   - Use concrete worked examples, limiting-case gut checks, and Socratic "predict what happens if..." prompts so learners actively connect new equations to intuition.

---

## 2. The 5-Step Intuitive Iterative Framework

Structure every lab arc and every new concept in this exact order:

### Step 1: Anchor in the Familiar (The "Why" and the Analogy)
- **Start with the problem it solves:** Before explaining *how* a method works, show the real friction or failure that forced people to invent it.
- **Set the big picture on Slide 1:** Open every lab's Slide 1 with a clear, inviting scene-setting paragraph explaining **what this lab is about**, **what you will see and explore**, and **why anyone should care** (on pure-physics labs, motivate from nature, physics, and engineering first).
- **Use a concrete analogy** grounded in everyday physical experience (e.g., a marble rolling on a tilted flat tray vs. a curved bowl; unlocked padlocks for public keys), and briefly note where the analogy ends if it could mislead later.

### Step 2: Introduce the "Happy Path" (The Core Mechanism)
- Give the simplest possible version of how the mechanism works under ideal conditions.
- Strip away edge cases, numerical tricks, and secondary optimizations until the core loop clicks.
- Use **plain everyday verbs** ("sends", "nudges", "blocks", "splits", "balances") and walk through **one concrete example** with actual numbers or objects.

### Step 3: Layer Complexity Iteratively (The "What Ifs")
- Once the basic rule makes sense, introduce real-world friction one layer at a time so each new slide answers a natural follow-up question:
  - *Layer 1 (Basic rule):* Here is the simple idea.
  - *Layer 2 (The complication):* What happens if two options tie, or if $N$ gets big, or if the step size is too large?
  - *Layer 3 (The fix):* To solve that specific failure, we add mechanism $Y$.

### Step 4: Name the Concepts Last (Concept-Before-Vocabulary)
- Build the mental image **first**, then attach the official name **last**.
- **Wrong order (vocabulary-first):** *"Idempotency means an operation can be applied multiple times without changing the result beyond the initial application."*
- **Intuitive order (concept-first):** *"Imagine pressing an elevator call button. Whether you press it once or ten times, the elevator still only comes once. In computing, we call that behavior **idempotency**."*
- **Wrong order:** *"Setting the Lagrangian gradient to zero yields the Gibbs kernel $K_{ij} = \exp(-C_{ij}/\tau)$."*
- **Intuitive order:** *"To minimize cost while honoring every row and column rule, we attach one adjustable penalty weight to each rule and find where the combined slope hits zero. That turns every distance into a similarity score $\exp(-C_{ij}/\tau)$, giving close pairs high weight and far pairs tiny weight. Borrowed from statistical physics, this similarity table is called the **Gibbs kernel**."*

### Step 5: Check and Prompt for Active Recall
- On interactive `step` slides, never spoil the discovery. Pose a concrete puzzle or plausible-but-flawed classmate claim and let the learner test it on the live simulation before revealing `whyExplanation`.

---

## 3. The 3Blue1Brown Craft Playbook

Distilled directly from Grant Sanderson's *Differential Equations*, *Neural Networks*, *Gradient Descent*, and *Attention* scripts, adopt these seven signature habits:

1. **Zoom out first, then zoom in on one concrete example.**
   - Tell the reader the big-picture goal before touching any symbol (*"Before we dive into the matrix multiplications, let's look at two concrete examples of the behavior we actually want..."*).
2. **Toy down the problem before scaling up.**
   - Never ask a learner to visualize 13,000 dimensions or an $N \times N$ tensor cold. Show the 1-input or 2-item version first (*"Rather than struggling to imagine a function with 13,000 inputs, picture a simple curve with one input and one output..."*), then say *"The exact same idea carries over to $N$ dimensions."*
3. **Try the naive fix first, show why it breaks, then reveal the real fix.**
   - *"The simplest thing you might think to do is set those entries to zero. But if you did that, the columns wouldn't add up to 1 anymore. So instead, we set them to $-\infty$ before softmax."* This turns every mathematical trick into an "aha!" moment instead of an arbitrary decree.
4. **Present compact math notation LAST, as a relief.**
   - Walk through the operation in plain words first, then introduce the equation as a clean shorthand (*"Writing all of those sums out one by one gets cumbersome, so let's pack them into a single compact expression..."*). Never ambush the reader with a bare formula before unpacking what its pieces mean.
5. **Gut-check every equation at simple limiting cases.**
   - Plug in `0`, `1`, `90°`, or a `50/50` tie right after introducing a formula (*"Let's do a quick gut check: when $\theta = 0$, $\sin(0) = 0$, so there is no pull; when $\theta = 90^\circ$, $\sin(90^\circ) = 1$, matching freefall."*).
6. **Explicitly defer complexity and pause to recap.**
   - When a mechanism has multiple layers, reassure the reader and keep their focus narrow (*"For now, treat the middle step as a black box — we'll unpack it on the next slide."*). Before adding a third layer, zoom out in one sentence to recap how layers 1 and 2 fit together.
7. **Write short, rhythmic, conversational sentences.**
   - Prefer 12–22 word sentences with one clear idea each. Use warm, direct phrasing (*"Now unpack what that is really saying."*, *"Picture what happens if..."*, *"Notice why this matters:"*). Avoid stiff academic nominalizations ("utilizes", "facilitates", "incurs computational overhead") when plain verbs work better.

---

## 4. Before & After: Dense Textbook vs. 3B1B + CLT

### Bad (Dense, Vocabulary-First, Chained Math)
> Minimizing pure linear cost $\langle P, C \rangle$ over the Birkhoff polytope $\mathcal{B}_N$ slides into sharp corners and causes discontinuous jumps at ties. Entropic Optimal Transport solves $\min_{P \in \mathcal{B}_N} \langle P, C \rangle - \tau H(P)$. Because $-H(P)$ is strictly convex, subtracting $\tau H(P)$ makes the optimal plan unique and infinitely differentiable with respect to costs $C$.

**Why this fails:** Three abstract terms (*polytope*, *entropic optimal transport*, *strictly convex*) hit working memory in three sentences. It asserts *that* subtracting entropy makes the answer unique and smooth without ever showing *why*.

### Good (Anchored, Concept-Before-Vocabulary, Concrete Intuition)
> Slide 2 gave us a smooth region of valid fractional matchings, bounded by flat walls and sharp corners (a shape mathematicians call a **polytope**). Still, minimizing straight-line travel cost inside a flat-walled shape acts like a marble rolling across a tilted flat tray: it always rolls all the way into the lowest sharp corner. If you nudge pad `B0` across a distance tie where two pairings cost the same, the winning corner snaps instantaneously from one pairing to the other.
>
> How do we stop that sudden snap? Give the solver a small reward for spreading weight slightly across nearby pads instead of putting `100%` on one choice. In information theory, that spread is measured by **Shannon entropy** $H(P) = -\sum_{i,j} P_{ij} \ln P_{ij}$, which is `0` for a rigid one-to-one lock and largest when weight is shared evenly. Subtracting a temperature-weighted bonus $\tau H(P)$ from the travel cost $\langle P, C \rangle$ bends our tilted flat tray into a smooth, bowl-shaped valley. A smooth bowl has one unique bottom point, and tilting it slightly moves that bottom smoothly: at an exact distance tie, the bowl settles at a `0.50 / 0.50` split instead of jumping.

---

## 5. Checklist Before Finishing Any Lab Rewrite

1. **Slide 1 opens with the big picture:** What the lab is about, what the learner will see/do, and why it matters (pure-physics first on pure-physics labs).
2. **Every term is earned before it is named:** No orphan jargon, no unexplained symbols, subscripts, or units.
3. **Every equation gets a plain-English unpacking and (where helpful) a quick gut check** at a simple limit (`0`, `1`, tie, small/large).
4. **No dense multi-concept pileups:** Break stacked clauses into short, single-idea sentences and clear paragraphs separated by `\n\n`.
5. **1:1 visual grounding:** Every curve, bar, color, and gauge mentioned in the text is actually visible on that slide and explained clearly.
6. **All `GEMINI.md` technical guardrails still hold:**
   - Zero em-dashes (`—`, `U+2014`) or spaced `--` / `–` separators (use commas, colons, parentheses, or split into two sentences!).
   - Zero `\(` `\)` or `\[` `\]` delimiters; use `$...$` only.
   - Zero `$...$` inside `**bold**`, `*italic*`, `` `code` ``, or unparsed fields (`title`, `kicker`, `shortTitle`, `subtitle`, `control.label`, `preset.label/description`).
   - Zero inline `[@cite]` outside `diveDeeper`.
   - Zero leaked camelCase control keys or internal IDs in prose.
   - Strict Socratic separation on `step` slides (`step.body`, `tryPrompt`, `goal.prompt` never spoil the answer or give slider recipes; `whyExplanation` >= 160 chars and word-Jaccard < 0.72 vs `step.body`).
   - Preserve `4..7` `introPages`, `1:1` `diveDeeper` `slideId` mappings, and `>= 5` `masteryQuiz` items.
   - Run `pnpm typecheck && pnpm test && pnpm build` after editing.
