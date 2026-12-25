import { describe, it, expect } from "vitest";
import {
  boxIoU,
  computeDetrDinoOpenVocab,
  computePottsMaskSamMemory,
  computeSparseVoxelBevOccupancy,
  computeGenerativePerceptionEigWorldEval,
  computeEpipolarFlowDepthPointmap,
  computePointNetCenterPointMil
} from "../spatialCvCore";

describe("spatialCvCore simulation kernels", () => {
  it("verifies boxIoU and DETR Hungarian matching vs greedy NMS", () => {
    const boxA: [number, number, number, number] = [0, 0, 1, 1];
    const boxB: [number, number, number, number] = [0.5, 0.5, 1.5, 1.5];
    expect(boxIoU(boxA, boxB)).toBeCloseTo(0.25 / 1.75, 8);

    const res = computeDetrDinoOpenVocab({ nmsIouThresh: 0.45, crowdGap: 0.35 });
    expect(res.gtBoxes.length).toBe(2);
    expect(res.nmsProposals.length).toBe(6);
    expect(res.hungarianPairs.length).toBe(4);
    expect(Number.isFinite(res.hungarianCost)).toBe(true);
    expect(res.costMatrix.length).toBe(4);
    expect(res.costMatrix[0].length).toBe(4);

    // 1-to-1 unmatched GT count: tight NMS suppresses GT2; loose NMS leaves duplicates
    const tightNms = computeDetrDinoOpenVocab({ nmsIouThresh: 0.25, crowdGap: 0.25 });
    expect(tightNms.nmsMissed).toBe(1);
    const balancedNms = computeDetrDinoOpenVocab({ nmsIouThresh: 0.55, crowdGap: 0.25 });
    expect(balancedNms.nmsMissed).toBe(0);
    expect(balancedNms.nmsDuplicates).toBe(0);
    const looseNms = computeDetrDinoOpenVocab({ nmsIouThresh: 0.75, crowdGap: 0.25 });
    expect(looseNms.nmsDuplicates).toBe(2);
  });

  it("verifies DINOv2 self-distillation entropy collapse with centering OFF vs ON", () => {
    const resOff = computeDetrDinoOpenVocab({ dinoCentering: false });
    const resOn = computeDetrDinoOpenVocab({ dinoCentering: true });
    expect(resOff.dinoCenteringActive).toBe(false);
    expect(resOn.dinoCenteringActive).toBe(true);
    expect(resOn.dinoProbs.length).toBe(8);
    expect(resOff.dinoProbs.length).toBe(8);
    expect(resOn.dinoTeacherEntropy).toBeGreaterThan(2.2);
    expect(resOff.dinoTeacherEntropy).toBeLessThan(0.6);
    expect(resOn.dinoMaxProb).toBeLessThan(0.35);
    expect(resOff.dinoMaxProb).toBeGreaterThan(0.85);
    expect(resOn.dinoTeacherEntropy).toBeGreaterThan(resOff.dinoTeacherEntropy);
    expect(resOff.dinoMaxProb).toBeGreaterThan(resOn.dinoMaxProb);
  });

  it("verifies CLIP heatmap shape 4x4 and peak at queried region", () => {
    const res0 = computeDetrDinoOpenVocab({ clipQueryIdx: 0 });
    expect(res0.clipHeatmap.length).toBe(4);
    expect(res0.clipHeatmap[0].length).toBe(4);
    expect(res0.clipMaxSim).toBeGreaterThan(res0.clipMeanSim);
  });

  it("verifies Potts/CRF energy minimization and SAM negative click shifting", () => {
    const resNoNeg = computePottsMaskSamMemory({ pottsLambda: 1.6, samHasNegClick: false });
    const res = computePottsMaskSamMemory({ pottsLambda: 1.6, samHasNegClick: true });
    expect(res.finalEnergy).toBeLessThanOrEqual(res.initialEnergy);
    expect(res.refinedIou).toBeGreaterThan(res.initialIou);
    // Negative click sharply lowers posterior entropy and boosts Sub-part over Whole Object
    expect(res.samMasks[0].score).toBeGreaterThan(res.samMasks[1].score);
    expect(res.samMasks[0].entropy).toBeLessThan(resNoNeg.samMasks[0].entropy);
  });

  it("verifies video memory bank beats decay post occlusion", () => {
    const res = computePottsMaskSamMemory({ memoryBankEnabled: true, occlusionFrames: 3 });
    const occFrame = res.videoTrace.find(v => v.occluded);
    expect(occFrame).toBeDefined();
    expect(occFrame!.memBankIou).toBeGreaterThan(occFrame!.noMemIou);
    expect(res.videoTrace[8].memBankIou).toBeGreaterThan(res.videoTrace[8].noMemIou);
  });

  it("verifies deterministic sparse conv speedup and LSS LiDAR fusion IoU", () => {
    const res = computeSparseVoxelBevOccupancy({
      surfaceOccupancyPct: 4.0,
      depthSigma: 1.2,
      lidarFusionWeight: 0.8
    });
    const resRepeat = computeSparseVoxelBevOccupancy({
      surfaceOccupancyPct: 4.0,
      depthSigma: 1.2,
      lidarFusionWeight: 0.8
    });
    expect(res.camOnlyIou).toBeCloseTo(resRepeat.camOnlyIou, 10);
    expect(res.speedupRatio).toBeGreaterThan(5);
    expect(res.fusedIou).toBeGreaterThan(res.camOnlyIou);

    const resLargeSigma = computeSparseVoxelBevOccupancy({ depthSigma: 3.5 });
    const resTightSigma = computeSparseVoxelBevOccupancy({ depthSigma: 0.5 });
    expect(resLargeSigma.camOnlyIou).toBeLessThanOrEqual(resTightSigma.camOnlyIou + 0.05);
  });

  it("verifies EIG curve peak, latent diffusion depth uncertainty, and world model policy rank reversal", () => {
    const res = computeGenerativePerceptionEigWorldEval({
      rolloutHorizon: 16,
      numEvalSeeds: 12
    });
    // Best next-best-view camera orbits behind the occluder wall (left half: 90..270 deg)
    expect(res.bestAngleDeg).toBeGreaterThanOrEqual(90);
    expect(res.bestAngleDeg).toBeLessThanOrEqual(270);
    expect(res.eigCurve.length).toBe(36);
    const frontEig = res.eigCurve.find(e => e.angleDeg === 0)!.eigBits;
    const bestEig = res.eigCurve.find(e => e.angleDeg === res.bestAngleDeg)!.eigBits;
    expect(bestEig).toBeGreaterThan(frontEig);

    const edgeStd = (res.depthStd[9] + res.depthStd[10] + res.depthStd[11]) / 3;
    const flatStd = (res.depthStd[2] + res.depthStd[17]) / 2;
    expect(edgeStd).toBeGreaterThan(flatStd);

    expect(res.rankReversed).toBe(true);
    expect(res.ciLow).toBeLessThanOrEqual(res.policyBClosed - res.policyAClosed);
    expect(res.ciHigh).toBeGreaterThanOrEqual(res.policyBClosed - res.policyAClosed);

    const resSmallSeeds = computeGenerativePerceptionEigWorldEval({
      numEvalSeeds: 6,
      rolloutHorizon: 16
    });
    const resLargeSeeds = computeGenerativePerceptionEigWorldEval({
      numEvalSeeds: 36,
      rolloutHorizon: 16
    });
    expect(resLargeSeeds.ciHigh - resLargeSeeds.ciLow).toBeLessThan(
      resSmallSeeds.ciHigh - resSmallSeeds.ciLow
    );
  });

  it("verifies epipolar triangulation scaling, optical flow aperture, MiDaS SSI and Sim(3) pointmap", () => {
    const resB1 = computeEpipolarFlowDepthPointmap({ baselineM: 0.5, camYawDeg: 0, matchNoisePx: 0.8 });
    const resB2 = computeEpipolarFlowDepthPointmap({ baselineM: 1.0, camYawDeg: 0, matchNoisePx: 0.8 });

    // Doubling baseline halves both theoretical and empirical triangulation depth error
    expect(resB2.theoreticalSigmaZ / resB1.theoreticalSigmaZ).toBeCloseTo(0.5, 6);
    expect(resB2.triangulationDepthErrorM / resB1.triangulationDepthErrorM).toBeCloseTo(0.5, 1);
    expect(resB1.epipolarSamples.length).toBe(30);
    expect(resB1.ransacInlierRate).toBeGreaterThan(0.85);

    const resEdge = computeEpipolarFlowDepthPointmap({ flowTexture: "edge" });
    const resCorner = computeEpipolarFlowDepthPointmap({ flowTexture: "corner" });
    expect(resEdge.apertureAmbiguous).toBe(true);
    expect(resCorner.apertureAmbiguous).toBe(false);
    expect(resCorner.condRatio).toBeLessThan(resEdge.condRatio * 0.001);
    expect(resCorner.lambda2).toBeGreaterThan(0.05);
    expect(resEdge.lambda2).toBeLessThan(1e-6);
    expect(resCorner.flowField.length).toBe(25);
    expect(resCorner.flowSolved[0]).toBeCloseTo(resCorner.flowTrue[0], 4);
    expect(resCorner.flowSolved[1]).toBeCloseTo(resCorner.flowTrue[1], 4);

    // SSI aligned error stays near zero regardless of arbitrary scale and shift
    const resSsiA = computeEpipolarFlowDepthPointmap({ monocularScale: 0.45, monocularShift: -3.2 });
    const resSsiB = computeEpipolarFlowDepthPointmap({ monocularScale: 2.7, monocularShift: 6.5 });
    expect(resSsiA.naiveL1Error).toBeGreaterThan(1.0);
    expect(resSsiB.naiveL1Error).toBeGreaterThan(5.0);
    expect(resSsiA.ssiAlignedError).toBeLessThan(0.03);
    expect(resSsiB.ssiAlignedError).toBeLessThan(0.03);
    expect(resSsiB.pointmapResidualM).toBeLessThan(0.03);
    expect(resSsiB.pointmapScaleRecovered).toBeCloseTo(2.7, 1);
  });

  it("verifies PointNet permutation invariance, CenterPoint vs anchor IoU cliff, and MIL crossing-projection", () => {
    const resCanon = computePointNetCenterPointMil({ permuteOrder: 0, boxYawDeg: 0 });
    expect(resCanon.mlpOutputDrift).toBeCloseTo(0, 12);
    expect(resCanon.pointNetDrift).toBeCloseTo(0, 12);
    expect(resCanon.criticalPointIndices.length).toBeGreaterThan(0);
    expect(resCanon.anchorIoU).toBeCloseTo(1.0, 6);
    expect(resCanon.centerPointScore).toBeCloseTo(1.0, 6);

    // Exact Sutherland-Hodgman rotated rectangle IoU monotonically decreases in (0, 1]
    for (let i = 0; i < resCanon.iouCurve.length; i++) {
      const pt = resCanon.iouCurve[i];
      expect(pt.anchorIoU).toBeGreaterThan(0);
      expect(pt.anchorIoU).toBeLessThanOrEqual(1.0);
      if (i > 0) {
        expect(pt.anchorIoU).toBeLessThan(resCanon.iouCurve[i - 1].anchorIoU);
      }
    }
    const iou45 = resCanon.iouCurve.find((p) => p.yawDeg === 45)!.anchorIoU;
    const iou90 = resCanon.iouCurve.find((p) => p.yawDeg === 90)!.anchorIoU;
    expect(iou45).toBeCloseTo(0.4070, 3);
    expect(iou90).toBeCloseTo(3.24 / 12.6, 6);

    for (let order = 1; order <= 5; order++) {
      const resPerm = computePointNetCenterPointMil({ permuteOrder: order, boxYawDeg: 45 });
      expect(resPerm.pointNetDrift).toBeLessThan(1e-10);
      expect(resPerm.mlpOutputDrift).toBeGreaterThan(0.05);
      expect(resPerm.criticalPointIndices.length).toBeGreaterThan(0);
      expect(resPerm.anchorIoU).toBeLessThan(0.45);
      expect(resPerm.centerPointScore).toBeCloseTo(1.0, 6);
    }

    expect(resCanon.gtMask.length).toBe(8);
    expect(resCanon.predMask.length).toBe(8);
    expect(resCanon.rowProj.length).toBe(8);
    expect(resCanon.colProj.length).toBe(8);
    expect(resCanon.milIoU).toBeGreaterThan(resCanon.boxFillIoU);
  });
});
