import React from "react";
import {
  PALETTE,
  clamp,
  computeResponsiveTwoPanels,
  drawDragHandle,
  drawPanelFrame,
  drawPillRow
} from "../../components/canvasPrimitives";
import {
  computeDecisionKl,
  type DecisionKlResult
} from "../../sim/mlTheoryCore";
import type {
  DragHandle,
  LabDefinition,
  LabInspectorProps,
  LabParams,
  LabRenderState,
  PointerCtx,
  SafeRect
} from "../../types/lab";

export interface LabM1Sim {
  view: "kl" | "bayes" | "mi";
  muQ: number;
  sigmaQ: number;
  lambdaReject: number;
  l12: number;
  l21: number;
  pi1: number;
  rho: number;
  animTime: number;
}

export const labM1DecisionKl: LabDefinition<LabM1Sim> = {
  slug: "bayes-decision-kl-divergence",
  code: "M.1",
  pillarId: "ml_theory",
  title: "Bayesian Decision Theory, Entropy & KL Divergence",
  shortTitle: "Bayes Risk & KL",
  subtitle: "Why asymmetric costs create abstention zones, why entropy counts surprise, and why forward vs reverse KL split on bimodal data.",
  tags: ["ML Theory", "Foundational"],
  previewKind: "kl-bayes",
  controlsSummary: "Explore forward vs reverse KL fitting on bimodal targets, Bayesian asymmetric decision risks with reject options, and 2D Gaussian mutual information.",
  landmarkPapers: ["bishop2006prml"],

  defaultParams: {
    view: "kl",
    muQ: 0.0,
    sigmaQ: 1.25,
    lambdaReject: 0.02,
    l12: 1.0,
    l21: 1.0,
    pi1: 0.5,
    rho: 0.1
  },

  initSim: (params: LabParams): LabM1Sim => ({
    view: (params.view as any) || "kl",
    muQ: Number(params.muQ ?? 0.0),
    sigmaQ: Number(params.sigmaQ ?? 0.65),
    lambdaReject: Number(params.lambdaReject ?? 0.15),
    l12: Number(params.l12 ?? 1.0),
    l21: Number(params.l21 ?? 1.0),
    pi1: Number(params.pi1 ?? 0.5),
    rho: Number(params.rho ?? 0.65),
    animTime: 0
  }),

  stepSim: (sim: LabM1Sim, dt: number, params: LabParams) => {
    sim.view = (params.view as any) || sim.view;
    sim.muQ = Number(params.muQ ?? sim.muQ);
    sim.sigmaQ = Number(params.sigmaQ ?? sim.sigmaQ);
    sim.lambdaReject = Number(params.lambdaReject ?? sim.lambdaReject);
    sim.l12 = Number(params.l12 ?? sim.l12);
    sim.l21 = Number(params.l21 ?? sim.l21);
    sim.pi1 = Number(params.pi1 ?? sim.pi1);
    sim.rho = Number(params.rho ?? sim.rho);
    sim.animTime += dt;
  },

  presets: [
    {
      id: "kl-moment",
      label: "Forward KL (Moment Match)",
      description: "Fit single Gaussian q to bimodal target p by matching variance and mean.",
      params: { view: "kl", muQ: 0.0, sigmaQ: 1.15 }
    },
    {
      id: "kl-reverse",
      label: "Reverse KL (Mode Seeking)",
      description: "Lock onto one dominant mode of bimodal target p, minimizing zero-avoidance penalty.",
      params: { view: "kl", muQ: 1.45, sigmaQ: 0.45 }
    },
    {
      id: "bayes-symmetric",
      label: "Symmetric Bayes Risk",
      description: "Equal misclassification costs yielding a clean central decision boundary.",
      params: { view: "bayes", l12: 1.0, l21: 1.0, lambdaReject: 0.05, pi1: 0.5 }
    },
    {
      id: "bayes-reject",
      label: "Asymmetric Cost & Abstention",
      description: "High false-negative cost plus an explicit abstention reject cost creating a safe margin.",
      params: { view: "bayes", l12: 3.5, l21: 1.0, lambdaReject: 0.28, pi1: 0.5 }
    },
    {
      id: "mi-correlated",
      label: "2D Mutual Information",
      description: "Explore how high correlation reduces conditional entropy and maximizes mutual information.",
      params: { view: "mi", rho: 0.85 }
    }
  ],

  controls: [
    {
      kind: "segment",
      key: "view",
      label: "Simulation View",
      options: [
        { label: "KL Fit", value: "kl" },
        { label: "Bayes & Reject", value: "bayes" },
        { label: "Mutual Info", value: "mi" }
      ]
    },
    {
      kind: "slider",
      key: "muQ",
      label: "Approximation Mean mu_q",
      min: -3.0,
      max: 3.0,
      step: 0.05,
      visibleWhen: (p: LabParams) => p.view === "kl"
    },
    {
      kind: "slider",
      key: "sigmaQ",
      label: "Approximation Scale sigma_q",
      min: 0.2,
      max: 2.5,
      step: 0.05,
      visibleWhen: (p: LabParams) => p.view === "kl"
    },
    {
      kind: "slider",
      key: "lambdaReject",
      label: "Reject Cost lambda",
      min: 0.01,
      max: 0.8,
      step: 0.01,
      visibleWhen: (p: LabParams) => p.view === "bayes"
    },
    {
      kind: "slider",
      key: "l12",
      label: "Cost L(C1|C2)",
      min: 0.5,
      max: 5.0,
      step: 0.25,
      visibleWhen: (p: LabParams) => p.view === "bayes"
    },
    {
      kind: "slider",
      key: "rho",
      label: "Correlation rho",
      min: -0.95,
      max: 0.95,
      step: 0.05,
      visibleWhen: (p: LabParams) => p.view === "mi"
    }
  ],

  introPages: [
    {
      id: "intro-1",
      kicker: "Medical Diagnostic Dilemma",
      title: "1. The Medical Decision Dilemma",
      body: "Consider a clinical diagnostic test for a critical condition. Making a false negative error allows disease to progress unchecked, whereas a false positive triggers expensive secondary workups. Bayesian decision theory proves that optimal choices depend not only on posterior probabilities but directly on asymmetric loss matrices and decision thresholds.",
      callout: "Right now on screen, you see posterior probability curves and decision zones balancing risk against baseline prevalence.",
      presetPatch: { view: "bayes", l12: 2.5, l21: 1.0, lambdaReject: 0.12 }
    },
    {
      id: "intro-2",
      kicker: "Information Surprise",
      title: "2. Information Surprise & Shannon Entropy",
      body: "Entropy measures the average information content or surprise of a probability distribution p(x). Defined as H[p] = -sum p(x) ln p(x), entropy sets the fundamental lower bound on code lengths and model uncertainty. High entropy reflects uniform ignorance; low entropy indicates sharp certainty.",
      callout: "Explore how uncertainty concentrates or spreads across continuous outcomes as parameters shift.",
      presetPatch: { view: "kl", muQ: 0.0, sigmaQ: 1.15 }
    },
    {
      id: "intro-3",
      kicker: "Divergence Asymmetry",
      title: "3. Forward vs Reverse KL Divergence",
      body: "When approximating a complex bimodal target distribution p(x) with a unimodal Gaussian q(x), the choice of divergence direction is critical. Forward KL KL(p||q) penalizes places where p is large but q is small, forcing mass-covering behavior. Reverse KL KL(q||p) penalizes places where q is large but p is zero, forcing mode-seeking behavior.",
      callout: "The canvas displays the bimodal target distribution p alongside the adjustable approximating curve q.",
      presetPatch: { view: "kl", muQ: 1.45, sigmaQ: 0.45 }
    },
    {
      id: "intro-4",
      kicker: "Abstention Options",
      title: "4. Asymmetric Loss & The Reject Option",
      body: "In high-stakes robotics and medical diagnostics, forcing a binary classification when confidence is low can be catastrophic. Introducing an abstention reject cost lambda creates a neutral dead zone where the system refuses to classify, deferring to human operators.",
      callout: "Observe the amber abstention band where expected risk exceeds the reject threshold.",
      presetPatch: { view: "bayes", l12: 3.5, l21: 1.0, lambdaReject: 0.25 }
    },
    {
      id: "intro-5",
      kicker: "Mutual Information",
      title: "5. Joint Entropy & Mutual Information",
      body: "Mutual information I(X;Y) measures how much uncertainty about variable X is reduced by observing variable Y. For bivariate Gaussians, mutual information depends purely on correlation coefficient rho, linking entropy reduction directly to linear regression efficiency.",
      callout: "Switching to the mutual information view reveals the 2D Gaussian correlation ellipse and entropy bounds.",
      presetPatch: { view: "mi", rho: 0.8 }
    }
  ],

  steps: [
    {
      id: "step-1",
      title: "Explore Forward vs Reverse KL Fit",
      body: "Adjust the approximation mean mu_q and scale sigma_q or drag the curve handles on screen. Notice how forward KL KL(p||q) blows up if q misses either mode of bimodal target p, whereas reverse KL KL(q||p) happily locks onto a single peak while ignoring the other mode.",
      tryPrompt: "Adjust mu_q and sigma_q controls or drag the curve handle to explore forward mass-covering vs reverse mode-seeking.",
      whyExplanation: "Forward KL penalizes missing probability mass, whereas reverse KL penalizes placing mass where target density vanishes.",
      takeaway: "Approximation direction determines whether models cover all modes or collapse onto a single local optimum.",
      visibleControls: ["view", "muQ", "sigmaQ"],
      visibleLayers: ["kl-target", "gaussian-approx"],
      focusHandles: ["muQHandle"],
      goal: {
        prompt: "Adjust mu_q to a value >= 1.0 to observe reverse mode-seeking.",
        check: (sim) => sim.muQ >= 1.0
      },
      microCheck: {
        question: "What does forward KL divergence KL(p||q) penalize heavily when q is unimodal and p is bimodal?",
        options: [
          "Regions where q has non-zero density but p is zero.",
          "Regions where p has high probability density but q is near zero.",
          "The mean difference between p and q without regard to variance.",
          "The integral of q over the entire real line."
        ],
        correctIndex: 1,
        hint: "Forward KL weights errors by target density p(x).",
        explanation: "Forward KL expects under p, so it penalizes failing to cover regions where target density p(x) is high."
      },
      formalization: {
        label: "KL Divergence Asymmetry",
        formula: "KL(p||q) = \\int p(x) \\ln \\frac{p(x)}{q(x)} dx \\neq KL(q||p)",
        citations: ["bishop2006prml"]
      }
    },
    {
      id: "step-2",
      title: "Cross-Entropy and Density Matching",
      bridgePages: [
        {
          id: "bridge-2",
          kicker: "Bridge to Cross-Entropy",
          title: "From KL Divergence to Cross-Entropy Loss",
          body: "Because KL(p||q) = H(p,q) - H[p], minimizing KL divergence with respect to q is equivalent to minimizing cross-entropy H(p,q). This forms the theoretical foundation for maximum likelihood classification losses.",
          callout: "Explore [Lab 0.2](#lab=flow-matching-vs-mse) to see density matching in continuous generative flows."
        }
      ],
      body: "Examine how cross-entropy combines the target entropy H[p] with the divergence penalty. When training neural classifiers, minimizing cross-entropy forces q to match the empirical target distribution p.",
      tryPrompt: "Examine cross-entropy changes as the approximating Gaussian deviates from target modes.",
      whyExplanation: "Cross-entropy measures expected surprise under model q when true data is sampled from p.",
      takeaway: "Cross-entropy loss minimization is mathematically identical to minimizing forward KL divergence.",
      visibleControls: ["view", "muQ"],
      visibleLayers: ["entropy-bars"],
      focusHandles: ["muQHandle"],
      goal: {
        prompt: "Adjust sigmaQ to a value < 0.6 to observe cross-entropy concentration.",
        check: (sim) => sim.sigmaQ < 0.6
      },
      formalization: {
        label: "Cross-Entropy Identity",
        formula: "H(p,q) = H[p] + KL(p||q)",
        citations: ["bishop2006prml"]
      }
    },
    {
      id: "step-3",
      title: "Asymmetric Bayes Risk & Abstention",
      bridgePages: [
        {
          id: "bridge-3",
          kicker: "Bridge to Decision Bounds",
          title: "Asymmetric Costs and Conformal Refusals",
          body: "While density estimation matches distributions, Bayesian decision theory maps posteriors to actions under asymmetric costs. In safety-critical autonomy, refusing uncertain actions mirrors conformal abstention bounds.",
          callout: "Explore [Lab 0.3](#lab=adjoints-and-conformal) for conformal prediction sets and robust adjoint bounds."
        }
      ],
      body: "Adjust cost L12 and reject cost lambda in the Bayes view. When false negative costs exceed false positives, the decision threshold shifts, and an amber abstention zone emerges where neither class achieves sufficient confidence.",
      tryPrompt: "Increase L12 and reject cost lambda to create a wide abstention band preventing classification errors.",
      whyExplanation: "Asymmetric cost matrices scale posterior risks, forcing the optimal decision boundary away from the 0.5 probability midpoint.",
      takeaway: "Reject options prevent costly classification errors by abstaining when posterior uncertainty is high.",
      visibleControls: ["view", "lambdaReject"],
      visibleLayers: ["bayes-posteriors", "abstention-zones"],
      focusHandles: [],
      goal: {
        prompt: "Configure asymmetric costs and reject threshold to trigger abstention zones.",
        check: (sim) => sim.lambdaReject > 0.1
      },
      microCheck: {
        question: "When does an abstention reject zone activate in Bayesian decision theory?",
        options: [
          "When both posterior class probabilities exceed 0.9.",
          "When the maximum posterior probability falls below 1 - lambda.",
          "When the loss matrix is completely symmetric.",
          "When prior probabilities are uniform."
        ],
        correctIndex: 1,
        hint: "Compare max posterior against 1 minus reject cost lambda.",
        explanation: "The reject option abstains whenever the highest posterior probability fails to exceed the confidence threshold 1 - lambda."
      },
      formalization: {
        label: "Bayes Decision Rule with Reject",
        formula: "R(alpha_i | x) = \\sum_j L_{ij} p(C_j | x), \\quad \\max_k p(C_k | x) < 1 - \\lambda",
        citations: ["bishop2006prml"]
      }
    },
    {
      id: "step-4",
      title: "Mutual Information in Correlated Spaces",
      bridgePages: [
        {
          id: "bridge-4",
          kicker: "Bridge to Multivariate Information",
          title: "Differential Entropy and Correlation",
          body: "Information theory extends naturally to joint distributions. Mutual information quantifies shared dependency, connecting entropy bounds directly to correlation coefficients in multivariate distributions.",
          callout: "Review multivariate differential entropy limits and correlation invariants."
        }
      ],
      body: "Switch to the mutual information view and sweep correlation rho from zero to 0.95. As correlation increases, joint uncertainty collapses, and mutual information rises logarithmically.",
      tryPrompt: "Increase correlation rho to 0.9 and observe the drop in conditional entropy and surge in mutual information.",
      whyExplanation: "Strong correlation constrains joint variation, reducing conditional entropy H(X|Y) and concentrating probability mass.",
      takeaway: "Mutual information measures exact nonlinear and linear dependency through differential entropy reductions.",
      visibleControls: ["view", "rho"],
      visibleLayers: ["correlation-ellipse"],
      focusHandles: [],
      goal: {
        prompt: "Set correlation rho above 0.7 to observe high mutual information.",
        check: (sim) => Math.abs(sim.rho) > 0.5
      },
      formalization: {
        label: "Gaussian Mutual Information",
        formula: "I(X;Y) = -\\frac{1}{2} \\ln(1 - \\rho^2)",
        citations: ["bishop2006prml"]
      }
    }
  ],

  masteryQuiz: [
    {
      id: "q1",
      title: "KL Divergence Asymmetry",
      question: "Why is Kullback-Leibler divergence asymmetric (KL(p||q) != KL(q||p))?",
      options: [
        "Because entropy is always non-negative.",
        "Because forward KL weights errors by target density p(x), whereas reverse KL weights errors by approximating density q(x).",
        "Because cross-entropy is symmetric under coordinate reflection.",
        "Because probabilities must sum to one."
      ],
      correctIndex: 1,
      hint: "Examine where the expectation weight is placed in the integral.",
      explanation: "Forward KL KL(p||q) expects under p, penalizing regions where p is high but q is low (mass-covering). Reverse KL expects under q, penalizing regions where q is high but p is low (mode-seeking)."
    },
    {
      id: "q2",
      title: "Abstention Reject Option",
      question: "What is the primary operational purpose of introducing a reject cost lambda in Bayesian decision theory?",
      options: [
        "To speed up matrix inversion during training.",
        "To normalize posterior probabilities to sum to 1.0.",
        "To establish an explicit abstention zone where low-confidence classifications are deferred.",
        "To eliminate prior probability biases."
      ],
      correctIndex: 2,
      hint: "Think about high-stakes classification when posteriors are near 0.5.",
      explanation: "The reject option establishes a threshold where expected risk exceeds the cost of abstention, preventing confident misclassifications in ambiguous regions."
    },
    {
      id: "q3",
      title: "Cross-Entropy Identity",
      question: "How does cross-entropy H(p,q) relate to Shannon entropy H[p] and KL divergence?",
      options: [
        "H(p,q) = H[p] + KL(p||q)",
        "H(p,q) = KL(p||q) - H[p]",
        "H(p,q) = H[p] * KL(p||q)",
        "H(p,q) = 0.5 * (H[p] + KL(p||q))"
      ],
      correctIndex: 0,
      hint: "Cross-entropy equals true entropy plus divergence penalty.",
      explanation: "Cross-entropy expands into the intrinsic entropy of p plus the divergence penalty incurred by approximating p with q."
    },
    {
      id: "q4",
      title: "Mutual Information Limit",
      question: "For a bivariate Gaussian distribution with correlation coefficient rho, what happens to mutual information I(X;Y) as |rho| approaches 1?",
      options: [
        "It approaches zero.",
        "It approaches negative infinity.",
        "It approaches positive infinity.",
        "It remains constant at 1.0."
      ],
      correctIndex: 2,
      hint: "Look at the formula -0.5 ln(1 - rho^2).",
      explanation: "As |rho| -> 1, 1 - rho^2 -> 0, causing -0.5 ln(1 - rho^2) to diverge toward positive infinity as uncertainty collapses."
    },
    {
      id: "q5",
      title: "Landmark Textbook",
      question: "Which landmark textbook formalized these foundational principles of Bayesian decision theory and entropy?",
      options: [
        "Bishop, Pattern Recognition and Machine Learning (2006)",
        "Sutton and Barto, Reinforcement Learning (2018)",
        "Goodfellow et al., Deep Learning (2016)",
        "Boyd and Vandenberghe, Convex Optimization (2004)"
      ],
      correctIndex: 0,
      hint: "Look at the landmark papers array for this lab.",
      explanation: "Christopher Bishop's PRML (2006) provides the definitive treatment of Bayesian decision theory, loss matrices, entropy, and KL divergence."
    }
  ],

  diveDeeper: [
    {
      id: "gibbs-inequality",
      title: "Gibbs Inequality & Non-Negativity Proof",
      category: "theory",
      markdown: "Using Jensen's inequality on the convex function f(x) = -ln x, we prove that KL divergence is strictly non-negative. This fundamental property guarantees that cross-entropy is always bounded below by differential entropy.",
      formula: "KL(p||q) \\geq 0",
      citations: ["bishop2006prml"]
    },
    {
      id: "bayes-risk-derivation",
      title: "Asymmetric Bayes Risk Derivation",
      category: "theory",
      markdown: "Minimizing expected risk requires weighting posterior probabilities by the consequence matrix L_ij. When costs differ significantly between classes, the optimal decision boundary shifts away from the symmetric 0.5 threshold.",
      formula: "R(alpha_i | x) = \\sum_j L_{ij} P(C_j | x)",
      citations: ["bishop2006prml"]
    },
    {
      id: "differential-entropy",
      title: "Differential Entropy vs Discrete Entropy",
      category: "theory",
      markdown: "Unlike discrete entropy, differential entropy for continuous distributions can be negative and is sensitive to scaling transformations. However, relative entropy (KL divergence) remains invariant under smooth coordinate changes.",
      formula: "h[p] = -\\int p(x) \\ln p(x) dx",
      citations: ["bishop2006prml"]
    }
  ],

  Inspector: ({ sim }: LabInspectorProps<LabM1Sim>) => {
    const h = React.createElement;
    const res = computeDecisionKl({ muQ: sim.muQ, sigmaQ: sim.sigmaQ, lambda: sim.lambdaReject, L12: sim.l12, L21: sim.l21, pi1: sim.pi1, rho: sim.rho });
    const isKl = sim.view === "kl";
    const isBayes = sim.view === "bayes";

    return h(
      "div",
      { style: { display: "flex", flexDirection: "column", gap: 8, fontSize: 11, color: PALETTE.ink } },
      h(
        "div",
        { style: { display: "flex", justifyContent: "space-between", fontWeight: 600, color: PALETTE.sub } },
        h("span", null, isKl ? "KL Divergence Metric" : isBayes ? "Bayes Risk & Reject" : "Mutual Information"),
        h("span", { style: { fontFamily: "ui-monospace, monospace", color: PALETTE.blue } }, `View: ${sim.view.toUpperCase()}`)
      ),
      h(
        "div",
        {
          style: {
            background: "#f8fafc",
            border: `1px solid ${PALETTE.line}`,
            borderRadius: 6,
            padding: 8,
            display: "grid",
            gridTemplateColumns: "1fr 1fr",
            gap: 6
          }
        },
        isKl
          ? [
              h("div", { key: "m1", style: { color: PALETTE.mute } }, "mu_q Mean"),
              h("div", { key: "m2", style: { fontFamily: "ui-monospace, monospace", fontWeight: 600, textAlign: "right" } }, sim.muQ.toFixed(2)),
              h("div", { key: "s1", style: { color: PALETTE.mute } }, "sigma_q Scale"),
              h("div", { key: "s2", style: { fontFamily: "ui-monospace, monospace", fontWeight: 600, textAlign: "right" } }, sim.sigmaQ.toFixed(2)),
              h("div", { key: "kl1", style: { color: PALETTE.mute } }, "KL(p||q)"),
              h("div", { key: "kl2", style: { fontFamily: "ui-monospace, monospace", fontWeight: 600, textAlign: "right" } }, res.klPQ.toFixed(3)),
              h("div", { key: "klq1", style: { color: PALETTE.mute } }, "KL(q||p)"),
              h("div", { key: "klq2", style: { fontFamily: "ui-monospace, monospace", fontWeight: 600, textAlign: "right" } }, res.klQP.toFixed(3))
            ]
          : isBayes
          ? [
              h("div", { key: "b1", style: { color: PALETTE.mute } }, "Bayes Risk"),
              h("div", { key: "b2", style: { fontFamily: "ui-monospace, monospace", fontWeight: 600, textAlign: "right" } }, res.bayes.bayesRisk.toFixed(3)),
              h("div", { key: "r1", style: { color: PALETTE.mute } }, "Abstain Frac"),
              h("div", { key: "r2", style: { fontFamily: "ui-monospace, monospace", fontWeight: 600, textAlign: "right" } }, (res.bayes.abstentionFraction * 100).toFixed(1) + "%"),
              h("div", { key: "p1", style: { color: PALETTE.mute } }, "Reject lambda"),
              h("div", { key: "p2", style: { fontFamily: "ui-monospace, monospace", fontWeight: 600, textAlign: "right" } }, sim.lambdaReject.toFixed(2))
            ]
          : [
              h("div", { key: "i1", style: { color: PALETTE.mute } }, "Correlation rho"),
              h("div", { key: "i2", style: { fontFamily: "ui-monospace, monospace", fontWeight: 600, textAlign: "right" } }, sim.rho.toFixed(2)),
              h("div", { key: "mi1", style: { color: PALETTE.mute } }, "Mutual Info I"),
              h("div", { key: "mi2", style: { fontFamily: "ui-monospace, monospace", fontWeight: 600, textAlign: "right" } }, res.mutualInfo.toFixed(3))
            ]
      )
    );
  },

  getHud: (sim: LabM1Sim) => {
    const res = computeDecisionKl({ muQ: sim.muQ, sigmaQ: sim.sigmaQ, lambda: sim.lambdaReject, L12: sim.l12, L21: sim.l21, pi1: sim.pi1, rho: sim.rho });
    if (sim.view === "kl") {
      return [
        { label: "View", value: "KL Fit" },
        { label: "mu_q", value: sim.muQ.toFixed(2) },
        { label: "sigma_q", value: sim.sigmaQ.toFixed(2) },
        { label: "KL(p||q)", value: res.klPQ.toFixed(2) }
      ];
    } else if (sim.view === "bayes") {
      return [
        { label: "View", value: "Bayes" },
        { label: "Risk", value: res.bayes.bayesRisk.toFixed(2) },
        { label: "Abstain", value: (res.bayes.abstentionFraction * 100).toFixed(0) + "%" }
      ];
    } else {
      return [
        { label: "View", value: "Mutual Info" },
        { label: "rho", value: sim.rho.toFixed(2) },
        { label: "I(X;Y)", value: res.mutualInfo.toFixed(2) }
      ];
    }
  },

  getHandles: (safe: SafeRect, state: LabRenderState<LabM1Sim>): DragHandle[] => {
    const sim = state.sim;
    const px = safe.x + 8;
    const pw = safe.w - 16;
    const xMin = -6.0;
    const xMax = 6.0;
    const toScreenX = (x: number) => px + ((x - xMin) / (xMax - xMin)) * pw;
    const hx = toScreenX(sim.muQ);
    const hy = safe.y + safe.h * 0.5;
    return [
      {
        id: "muQHandle",
        x: hx,
        y: hy,
        radius: 12,
        label: "mu_q"
      }
    ];
  },

  onDrag: (handleId: string, ctx: PointerCtx, sim: LabM1Sim) => {
    if (handleId === "muQHandle") {
      const split = computeResponsiveTwoPanels(ctx.safe, sim.view === "kl", sim.view === "kl", {
        leftFrac: 0.55,
        topFrac: 0.55
      });
      const leftFrame = split.left;
      const px = leftFrame.x + 8;
      const pw = leftFrame.w - 16;
      const xMin = -6.0;
      const xMax = 6.0;
      const newMu = xMin + ((ctx.x - px) / Math.max(1, pw)) * (xMax - xMin);
      sim.muQ = clamp(newMu, -3.0, 3.0);
    }
  },

  draw: (ctx: CanvasRenderingContext2D, safe: SafeRect, state: LabRenderState<LabM1Sim>) => {
    const sim = state.sim;
    const width = safe.fullW;
    const height = safe.fullH;
    ctx.clearRect(0, 0, width, height);

    const hasTwoPanels = sim.view === "kl";
    const split = computeResponsiveTwoPanels(safe, hasTwoPanels, hasTwoPanels, {
      pad: 6,
      gap: 10,
      leftFrac: 0.55,
      topFrac: 0.55,
      minSideBySideW: 460
    });

    const leftFrame = split.left;
    const rightFrame = split.right;

    const res = computeDecisionKl({
      muQ: sim.muQ,
      sigmaQ: sim.sigmaQ,
      lambda: sim.lambdaReject,
      L12: sim.l12,
      L21: sim.l21,
      pi1: sim.pi1,
      rho: sim.rho
    });

    const leftInner = drawPanelFrame(
      ctx,
      leftFrame.x,
      leftFrame.y,
      leftFrame.w,
      leftFrame.h,
      sim.view === "kl"
        ? "Bimodal Target vs Gaussian Approximation"
        : sim.view === "bayes"
        ? "Posterior Risks & Abstention Zone"
        : "2D Gaussian Mutual Info & Ellipse"
    );

    let rightInner = null;
    if (hasTwoPanels && rightFrame) {
      rightInner = drawPanelFrame(
        ctx,
        rightFrame.x,
        rightFrame.y,
        rightFrame.w,
        rightFrame.h,
        "Entropy & Divergence Comparison"
      );
    }

    if (sim.view === "kl") {
      renderKlView(ctx, leftInner, rightInner, res, sim);
    } else if (sim.view === "bayes") {
      renderBayesView(ctx, leftInner, res, sim);
    } else {
      renderMiView(ctx, leftInner, res, sim);
    }
  }
};

function renderKlView(
  ctx: CanvasRenderingContext2D,
  frame: SafeRect,
  rightFrame: SafeRect | null,
  res: DecisionKlResult,
  sim: LabM1Sim
) {
  const px = frame.x + 8;
  const py = frame.y + 8;
  const pw = frame.w - 16;
  const ph = frame.h - 16;

  ctx.strokeStyle = PALETTE.line;
  ctx.lineWidth = 1;
  ctx.strokeRect(px, py, pw, ph);

  const xMin = -6.0;
  const xMax = 6.0;
  const yMin = 0.0;
  const yMax = 0.55;

  const toScreenX = (x: number) => px + ((x - xMin) / (xMax - xMin)) * pw;
  const toScreenY = (y: number) => py + ph - ((y - yMin) / (yMax - yMin)) * ph;

  // Plot p(x) solid blue
  ctx.strokeStyle = PALETTE.blue;
  ctx.lineWidth = 2.5;
  ctx.beginPath();
  for (let i = 0; i < res.grid.length; i++) {
    const x = res.grid[i];
    const p = res.p[i];
    const sx = toScreenX(x);
    const sy = toScreenY(p);
    if (i === 0) ctx.moveTo(sx, sy);
    else ctx.lineTo(sx, sy);
  }
  ctx.stroke();

  // Plot q(x) solid orange
  ctx.strokeStyle = PALETTE.amber;
  ctx.lineWidth = 2.5;
  ctx.beginPath();
  for (let i = 0; i < res.grid.length; i++) {
    const x = res.grid[i];
    const q = res.q[i];
    const sx = toScreenX(x);
    const sy = toScreenY(q);
    if (i === 0) ctx.moveTo(sx, sy);
    else ctx.lineTo(sx, sy);
  }
  ctx.stroke();

  // Optional dashed moment-matched reference curve (muStar, sigmaStar)
  ctx.strokeStyle = PALETTE.purple;
  ctx.lineWidth = 1.5;
  ctx.setLineDash([4, 4]);
  ctx.beginPath();
  for (let i = 0; i < res.grid.length; i++) {
    const x = res.grid[i];
    const sig = Math.max(0.1, res.sigmaStar);
    const qStar = Math.exp(-Math.pow(x - res.muStar, 2) / (2 * sig * sig)) / (sig * Math.sqrt(2 * Math.PI));
    const sx = toScreenX(x);
    const sy = toScreenY(qStar);
    if (i === 0) ctx.moveTo(sx, sy);
    else ctx.lineTo(sx, sy);
  }
  ctx.stroke();
  ctx.setLineDash([]);

  // Draggable handle for muQ
  const hx = toScreenX(sim.muQ);
  const hy = toScreenY(0.35);
  drawDragHandle(
    ctx,
    { id: "muQHandle", x: hx, y: hy, radius: 12, label: "mu_q" },
    { hovered: false, active: false, accent: PALETTE.amber }
  );

  if (rightFrame) {
    const rx = rightFrame.x + 8;
    const ry = rightFrame.y + 8;
    const rw = rightFrame.w - 16;
    const rh = rightFrame.h - 16;

    ctx.strokeStyle = PALETTE.line;
    ctx.strokeRect(rx, ry, rw, rh);

    const bars = [
      { label: "Entropy H[p]", val: res.entropyP, color: PALETTE.blue },
      { label: "Cross H(p,q)", val: res.crossEntropy, color: PALETTE.purple },
      { label: "KL(p||q)", val: res.klPQ, color: PALETTE.amber },
      { label: "KL(q||p)", val: res.klQP, color: PALETTE.green }
    ];

    const barW = Math.max(16, (rw - 40) / bars.length - 12);
    bars.forEach((b, idx) => {
      const bx = rx + 20 + idx * (barW + 12);
      const maxVal = Math.max(3.0, b.val * 1.2);
      const bH = clamp((b.val / maxVal) * (rh - 50), 10, rh - 50);
      const by = ry + rh - 30 - bH;

      ctx.fillStyle = b.color;
      ctx.fillRect(bx, by, barW, bH);

      ctx.fillStyle = PALETTE.ink;
      ctx.font = "9px sans-serif";
      ctx.textAlign = "center";
      ctx.fillText(b.label, bx + barW * 0.5, ry + rh - 15);
      ctx.fillText(b.val.toFixed(2), bx + barW * 0.5, by - 4);
    });
  }
}

function renderBayesView(
  ctx: CanvasRenderingContext2D,
  frame: SafeRect,
  res: DecisionKlResult,
  sim: LabM1Sim
) {
  const px = frame.x + 8;
  const py = frame.y + 8;
  const pw = frame.w - 16;
  const ph = frame.h - 16;

  ctx.strokeStyle = PALETTE.line;
  ctx.lineWidth = 1;
  ctx.strokeRect(px, py, pw, ph);

  const xMin = -6.0;
  const xMax = 6.0;
  const toScreenX = (x: number) => px + ((x - xMin) / (xMax - xMin)) * pw;
  const toScreenY = (y: number) => py + ph - y * ph;

  // Shaded decision zones
  for (let i = 0; i < res.grid.length - 1; i++) {
    const x1 = res.grid[i];
    const x2 = res.grid[i + 1];
    const dec = res.bayes.decision[i];
    const sx1 = toScreenX(x1);
    const sx2 = toScreenX(x2);

    ctx.fillStyle = dec === 0 ? "rgba(37, 99, 235, 0.1)" : dec === 1 ? "rgba(239, 68, 68, 0.1)" : "rgba(245, 158, 11, 0.15)";
    ctx.fillRect(sx1, py, Math.max(1, sx2 - sx1), ph);
  }

  // Plot pC1 and pC2
  ctx.strokeStyle = PALETTE.blue;
  ctx.lineWidth = 2;
  ctx.beginPath();
  for (let i = 0; i < res.grid.length; i++) {
    const sx = toScreenX(res.grid[i]);
    const sy = toScreenY(res.bayes.pC1[i]);
    if (i === 0) ctx.moveTo(sx, sy);
    else ctx.lineTo(sx, sy);
  }
  ctx.stroke();

  ctx.strokeStyle = PALETTE.red;
  ctx.lineWidth = 2;
  ctx.beginPath();
  for (let i = 0; i < res.grid.length; i++) {
    const sx = toScreenX(res.grid[i]);
    const sy = toScreenY(res.bayes.pC2[i]);
    if (i === 0) ctx.moveTo(sx, sy);
    else ctx.lineTo(sx, sy);
  }
  ctx.stroke();

  // Reject cost horizontal line at 1 - lambda
  const rejectLevel = 1.0 - sim.lambdaReject;
  ctx.strokeStyle = PALETTE.amber;
  ctx.lineWidth = 1.5;
  ctx.setLineDash([4, 4]);
  ctx.beginPath();
  ctx.moveTo(px, toScreenY(rejectLevel));
  ctx.lineTo(px + pw, toScreenY(rejectLevel));
  ctx.stroke();
  ctx.setLineDash([]);

  ctx.fillStyle = PALETTE.ink;
  ctx.font = "10px sans-serif";
  ctx.textAlign = "left";
  ctx.fillText(`Bayes Risk: ${res.bayes.bayesRisk.toFixed(3)} | Abstention: ${(res.bayes.abstentionFraction * 100).toFixed(1)}%`, px + 10, py + 18);
}

function renderMiView(
  ctx: CanvasRenderingContext2D,
  frame: SafeRect,
  res: DecisionKlResult,
  sim: LabM1Sim
) {
  const px = frame.x + 8;
  const py = frame.y + 8;
  const pw = frame.w - 16;
  const ph = frame.h - 16;

  ctx.strokeStyle = PALETTE.line;
  ctx.lineWidth = 1;
  ctx.strokeRect(px, py, pw, ph);

  const cx = px + pw * 0.5;
  const cy = py + ph * 0.5;
  const scaleR = Math.min(pw, ph) * 0.35;

  ctx.save();
  ctx.translate(cx, cy);
  const angle = sim.rho * 0.785;
  ctx.rotate(angle);

  const ellW = scaleR * (1.2 - Math.abs(sim.rho) * 0.6);
  const ellH = scaleR * (1.2 + Math.abs(sim.rho) * 0.6);

  ctx.strokeStyle = PALETTE.purple;
  ctx.lineWidth = 2.5;
  ctx.beginPath();
  ctx.ellipse(0, 0, ellW, ellH, 0, 0, Math.PI * 2);
  ctx.stroke();

  ctx.fillStyle = "rgba(124, 58, 237, 0.1)";
  ctx.fill();

  ctx.restore();

  ctx.fillStyle = PALETTE.ink;
  ctx.font = "11px sans-serif";
  ctx.textAlign = "center";
  ctx.fillText(`Correlation rho = ${sim.rho.toFixed(2)} | Mutual Info = ${res.mutualInfo.toFixed(3)}`, cx, py + 22);
}
