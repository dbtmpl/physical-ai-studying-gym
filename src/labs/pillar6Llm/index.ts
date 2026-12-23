import type { LabDefinition } from "../../types/lab";
import { labL1TransformerRopeGqa } from "./labL1TransformerRopeGqa.js";
import { labL2ChinchillaScalingMup } from "./labL2ChinchillaScalingMup.js";
import { labL3Distributed5dZeroFsdp } from "./labL3Distributed5dZeroFsdp.js";
import { labL4SubquadraticSsmMambaDeltanet } from "./labL4SubquadraticSsmMambaDeltanet.js";
import { labL5SparseMoeRoutingHybrids } from "./labL5SparseMoeRoutingHybrids.js";
import { labL6LlmServingPagedSpecPtq } from "./labL6LlmServingPagedSpecPtq.js";

export const PILLAR6_LLM_LABS: LabDefinition[] = [
  labL1TransformerRopeGqa,
  labL2ChinchillaScalingMup,
  labL3Distributed5dZeroFsdp,
  labL4SubquadraticSsmMambaDeltanet,
  labL5SparseMoeRoutingHybrids,
  labL6LlmServingPagedSpecPtq
];
