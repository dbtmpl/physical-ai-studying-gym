import { describe, it, expect } from "vitest";
import {
  computeMdpBellmanAndGae,
  computeProtoNetAndMaml,
  computeTransformerAttentionRopeGqa,
  computeChinchillaScalingAndMup,
  computeTabularActorCritic,
  computeNormAndSwiGluDiagnostics
} from "../rlMetaLlmCore";

describe("Wave 6 Simulation Kernels", () => {
  it("1. MDP Bellman Optimality & GAE", () => {
    const resUnblocked = computeMdpBellmanAndGae({ wallBlocked: false });
    const resBlocked = computeMdpBellmanAndGae({ wallBlocked: true });

    // Bellman contraction residuals decrease strictly toward 0
    expect(resBlocked.contractionResiduals.length).toBe(20);
    for (let i = 1; i < resBlocked.contractionResiduals.length; i++) {
      expect(resBlocked.contractionResiduals[i]).toBeLessThanOrEqual(resBlocked.contractionResiduals[i - 1]);
    }
    // Final residual should be very small
    expect(resBlocked.contractionResiduals[resBlocked.contractionResiduals.length - 1]).toBeLessThan(1e-4);

    // Toggling the wall at (2, 1) changes the stochastic slip shielding & start value
    expect(resBlocked.isWall[2][1]).toBe(true);
    expect(resUnblocked.isWall[2][1]).toBe(false);
    expect(Math.abs(resBlocked.optimalStartValue - resUnblocked.optimalStartValue)).toBeGreaterThan(1e-3);
    expect(resBlocked.optimalStartValue).toBeGreaterThan(0);
    expect(resBlocked.optimalStartValue).toBeLessThan(1.0);

    // GAE Bias-variance U-curve check
    expect(resBlocked.lambdaCurve.length).toBe(11);
    const lam0 = resBlocked.lambdaCurve.find(p => Math.abs(p.lambda - 0.0) < 1e-5)!;
    const lam1 = resBlocked.lambdaCurve.find(p => Math.abs(p.lambda - 1.0) < 1e-5)!;
    const lamMid = resBlocked.lambdaCurve.find(p => Math.abs(p.lambda - 0.5) < 1e-5)!;

    // Bias^2 decreases from lambda=0 to lambda=1
    expect(lam1.biasSq).toBeLessThan(lam0.biasSq);
    // Variance increases from lambda=0 to lambda=1
    expect(lam1.variance).toBeGreaterThan(lam0.variance);
    // Interior MSE strictly lower than at least one extreme
    expect(lamMid.mse).toBeLessThan(Math.max(lam0.mse, lam1.mse));
  });

  it("2. Prototypical Networks & MAML", () => {
    const res = computeProtoNetAndMaml();

    // Probabilities sum to 1
    const probSum = res.queryProbs.reduce((a, b) => a + b, 0);
    expect(probSum).toBeCloseTo(1.0, 5);

    // Voronoi grid is 14x14 with values in {0, 1, 2}
    expect(res.voronoiGrid.length).toBe(14);
    for (const row of res.voronoiGrid) {
      expect(row.length).toBe(14);
      for (const val of row) {
        expect([0, 1, 2]).toContain(val);
      }
    }

    // MAML adapted loss < joint adapted loss
    expect(res.mamlAdaptedLoss).toBeLessThan(res.jointAdaptedLoss);
  });

  it("3. Transformer Attention, RoPE & GQA", () => {
    const res = computeTransformerAttentionRopeGqa();

    // Attention rows sum to 1
    for (const row of res.attnWeights) {
      const sum = row.reduce((a, b) => a + b, 0);
      expect(sum).toBeCloseTo(1.0, 5);
    }

    // Causal mask zeroes upper triangle (j > i)
    for (let i = 0; i < 5; i++) {
      for (let j = i + 1; j < 5; j++) {
        expect(res.attnWeights[i][j]).toBeCloseTo(0, 5);
      }
    }

    // Scaling by 1/sqrt(d_k) preserves entropy at large headDim
    const scaled128 = computeTransformerAttentionRopeGqa({ headDim: 128, useSqrtScale: true });
    const unscaled128 = computeTransformerAttentionRopeGqa({ headDim: 128, useSqrtScale: false });
    expect(unscaled128.attentionEntropy).toBeLessThan(scaled128.attentionEntropy * 0.5);

    // RoPE invariance error < 1e-12
    expect(res.ropeInvarianceError).toBeLessThan(1e-12);

    // GQA 32/8 gives exact kvCompressionRatio === 4
    expect(res.kvCompressionRatio).toBeCloseTo(4.0, 5);
  });

  it("4. Chinchilla Scaling, Kaplan, muP & Emergence", () => {
    const resSp = computeChinchillaScalingAndMup({ useMuP: false, baseLr: 0.05 });
    const resMup = computeChinchillaScalingAndMup({ useMuP: true, baseLr: 0.01 });

    // Optimal loss <= user loss for shifted ratios
    expect(resMup.optimalLoss).toBeLessThanOrEqual(resMup.userLoss + 1e-6);

    // Optimal loss < kaplan loss at log10Flops = 21 (or 22)
    expect(resMup.optimalLoss).toBeLessThan(resMup.kaplanLoss);

    // SP and muP curves are computed independently regardless of useMuP toggle
    expect(resMup.widthCurve[resMup.widthCurve.length - 1].spLoss).toBeGreaterThan(
      resMup.widthCurve[resMup.widthCurve.length - 1].mupLoss
    );
    expect(resMup.divergedAtLargeWidth).toBe(false);

    // muP keeps 4096-width loss bounded while SP grows large at default baseLr
    const lastWidthSp = resSp.widthCurve[resSp.widthCurve.length - 1];
    const lastWidthMup = resMup.widthCurve[resMup.widthCurve.length - 1];
    expect(lastWidthSp.activeLoss).toBeGreaterThan(10.0);
    expect(lastWidthMup.activeLoss).toBeLessThan(3.0);
    expect(resSp.divergedAtLargeWidth).toBe(true);

    // Emergence curve: exact match accuracy grows steeper than smooth token accuracy at low-mid compute
    expect(resMup.emergenceCurve.length).toBe(25);
    const lowC = resMup.emergenceCurve[0];
    const highC = resMup.emergenceCurve[resMup.emergenceCurve.length - 1];
    expect(highC.tokenAcc).toBeGreaterThan(lowC.tokenAcc);
    expect(highC.exactMatchAcc).toBeGreaterThan(lowC.exactMatchAcc);
  });

  it("5. Tabular Softmax Actor-Critic (with vs without Critic Baseline)", () => {
    const withBase = computeTabularActorCritic({ actorLr: 0.08, criticLr: 0.15, useBaseline: true, episodes: 120 });
    const noBase = computeTabularActorCritic({ actorLr: 0.08, criticLr: 0.15, useBaseline: false, episodes: 120 });

    expect(withBase.episodeTrace.length).toBe(120);
    expect(noBase.episodeTrace.length).toBe(120);

    // Return improves from early episodes to final episodes and entropy decreases as policy sharpens
    expect(withBase.finalReturn).toBeGreaterThan(withBase.episodeTrace[0].avgReturn);
    expect(withBase.finalEntropy).toBeLessThan(withBase.episodeTrace[0].policyEntropy);

    // Learned value baseline cuts TD error and policy gradient variance proxy substantially
    expect(withBase.finalTdError).toBeLessThan(noBase.finalTdError);
    const tailGradVarWithBase =
      withBase.episodeTrace.slice(-20).reduce((a, p) => a + p.gradVarianceProxy, 0) / 20;
    const tailGradVarNoBase =
      noBase.episodeTrace.slice(-20).reduce((a, p) => a + p.gradVarianceProxy, 0) / 20;
    expect(tailGradVarWithBase).toBeLessThan(tailGradVarNoBase);
  });

  it("6. Pre-LN/RMSNorm vs Post-LN Residual Jacobian & Parameter-Matched SwiGLU", () => {
    const pre = computeNormAndSwiGluDiagnostics({ depthL: 24, normMode: "pre_rms", useSwiGlu: true });
    const post = computeNormAndSwiGluDiagnostics({ depthL: 24, normMode: "post_ln", useSwiGlu: false });

    expect(pre.layerTrace.length).toBe(24);
    expect(post.layerTrace.length).toBe(24);

    // Post-LN suffers exponential vanishing gradient distortion at early layers; Pre-RMSNorm preserves unit-scale flow
    expect(pre.preRmsDistortionRatio).toBeLessThan(post.postLnDistortionRatio);
    expect(pre.layerTrace[0].preRmsGradNorm).toBeGreaterThan(pre.layerTrace[0].postLnGradNorm);
    expect(pre.activeDistortionRatio).toBe(pre.preRmsDistortionRatio);
    expect(post.activeDistortionRatio).toBe(post.postLnDistortionRatio);

    // Parameter-matched SwiGLU (8d/3) vs ReLU (4d): exact parameter match, zero dead units vs substantial ReLU dead fraction
    expect(pre.swigluHiddenDim).toBe(Math.round((8 * pre.dModel) / 3));
    expect(pre.swigluParamCount).toBe(pre.reluParamCount);
    expect(pre.swigluDeadFrac).toBe(0);
    expect(pre.reluDeadFrac).toBeGreaterThan(0.3);
    expect(pre.activeDeadFrac).toBe(pre.swigluDeadFrac);
    expect(post.activeDeadFrac).toBe(post.reluDeadFrac);
  });
});
