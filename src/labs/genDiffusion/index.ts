import type { LabDefinition } from "../../types/lab";
import { labD1McmcHmcEbm } from "./labD1McmcHmcEbm.js";
import { labD2VaeNormalizingFlows } from "./labD2VaeNormalizingFlows.js";
import { labD3ScoreSdeCfgRectified } from "./labD3ScoreSdeCfgRectified.js";
import { labD4AutoregressiveMaskedDiffusion } from "./labD4AutoregressiveMaskedDiffusion.js";
import { labD5GumbelSubsetSampling } from "./labD5GumbelSubsetSampling.js";
import { labD6SinkhornBirkhoffOt } from "./labD6SinkhornBirkhoffOt.js";
import { labD7DiscreteGraphSamplingNri } from "./labD7DiscreteGraphSamplingNri.js";

export const GEN_DIFFUSION_LABS: LabDefinition[] = [
  labD1McmcHmcEbm,
  labD2VaeNormalizingFlows,
  labD3ScoreSdeCfgRectified,
  labD4AutoregressiveMaskedDiffusion,
  labD5GumbelSubsetSampling,
  labD6SinkhornBirkhoffOt,
  labD7DiscreteGraphSamplingNri,
];
