import type { LabDefinition } from "../../types/lab";
import { labD1McmcHmcEbm } from "./labD1McmcHmcEbm.js";
import { labD2VaeNormalizingFlows } from "./labD2VaeNormalizingFlows.js";
import { labD3ScoreSdeCfgRectified } from "./labD3ScoreSdeCfgRectified.js";

export const GEN_DIFFUSION_LABS: LabDefinition[] = [
  labD1McmcHmcEbm,
  labD2VaeNormalizingFlows,
  labD3ScoreSdeCfgRectified,
];
