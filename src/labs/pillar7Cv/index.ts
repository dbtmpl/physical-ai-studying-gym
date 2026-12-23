import type { LabDefinition } from "../../types/lab";
import { labV1DetrDinov2OpenVocab } from "./labV1DetrDinov2OpenVocab.js";
import { labV2PottsMaskSamTemporalMemory } from "./labV2PottsMaskSamTemporalMemory.js";
import { labV3LidarSparseConvBevOccupancy } from "./labV3LidarSparseConvBevOccupancy.js";
import { labV4GenerativePerceptionActiveEigWorldEval } from "./labV4GenerativePerceptionActiveEigWorldEval.js";

export const PILLAR7_CV_LABS: LabDefinition[] = [
  labV1DetrDinov2OpenVocab,
  labV2PottsMaskSamTemporalMemory,
  labV3LidarSparseConvBevOccupancy,
  labV4GenerativePerceptionActiveEigWorldEval
];
