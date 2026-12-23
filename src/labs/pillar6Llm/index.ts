import type { LabDefinition } from "../../types/lab";
import { labL1TransformerRopeGqa } from "./labL1TransformerRopeGqa.js";
import { labL2ChinchillaScalingMup } from "./labL2ChinchillaScalingMup.js";
import { labL3Distributed5dZeroFsdp } from "./labL3Distributed5dZeroFsdp.js";
import { labL4SubquadraticSsmMambaDeltanet } from "./labL4SubquadraticSsmMambaDeltanet.js";
import { labL5SparseMoeRoutingHybrids } from "./labL5SparseMoeRoutingHybrids.js";
import { labL6LlmServingPagedSpecPtq } from "./labL6LlmServingPagedSpecPtq.js";
import { labL7RlhfBoltzmannDpo } from "./labL7RlhfBoltzmannDpo.js";
import { labL8ReasoningRlvrTtcDepth } from "./labL8ReasoningRlvrTtcDepth.js";
import { labL9MultimodalRagAgentsSae } from "./labL9MultimodalRagAgentsSae.js";
import { labL10PeftLoraQloraMerging } from "./labL10PeftLoraQloraMerging.js";
import { labL11SuperpositionSaeInterp } from "./labL11SuperpositionSaeInterp.js";
import { labL12TokenizationLongContextData } from "./labL12TokenizationLongContextData.js";
import { labL13InContextInductionFimCode } from "./labL13InContextInductionFimCode.js";

export const PILLAR6_LLM_LABS: LabDefinition[] = [
  labL1TransformerRopeGqa,
  labL2ChinchillaScalingMup,
  labL3Distributed5dZeroFsdp,
  labL4SubquadraticSsmMambaDeltanet,
  labL5SparseMoeRoutingHybrids,
  labL6LlmServingPagedSpecPtq,
  labL7RlhfBoltzmannDpo,
  labL8ReasoningRlvrTtcDepth,
  labL9MultimodalRagAgentsSae,
  labL10PeftLoraQloraMerging,
  labL11SuperpositionSaeInterp,
  labL12TokenizationLongContextData,
  labL13InContextInductionFimCode
];
