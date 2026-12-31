package edge

import "fmt"

// SuitabilityForOperation maps each allowed OperationType to its local suitability class.
func SuitabilityForOperation(op OperationType) SuitabilityClass {
	switch op {
	case OpPromptClassification,
		OpJSONGeneration,
		OpStructuredExtraction,
		OpSummarization,
		OpEmbeddings,
		OpDataTransformation:
		return SuitabilityExcellent
	case OpCodeReview,
		OpCodeGeneration,
		OpAgentPlanning:
		return SuitabilityGood
	case OpLargeContextReasoning:
		return SuitabilityConditional
	case OpFrontierReasoning:
		return SuitabilityCloudOnly
	default:
		return SuitabilityForbidden
	}
}

// DefaultSupportedOperations returns all operations that may be admitted locally.
func DefaultSupportedOperations() []OperationType {
	return []OperationType{
		OpPromptClassification,
		OpJSONGeneration,
		OpStructuredExtraction,
		OpSummarization,
		OpEmbeddings,
		OpDataTransformation,
		OpCodeReview,
		OpCodeGeneration,
		OpAgentPlanning,
		OpLargeContextReasoning,
	}
}

// EvaluatePlacement deterministically decides whether a workload should run LOCAL or escalate to CLOUD.
func EvaluatePlacement(in PlacementInput) PlacementDecision {
	suit := SuitabilityForOperation(in.Operation)
	if suit == SuitabilityForbidden {
		return PlacementDecision{
			Target:      PlacementCloud,
			Suitability: suit,
			ReasonCode:  "operation_not_allowed",
			Reason:      fmt.Sprintf("operation %q is not an allowed EVR-EDGE operation", in.Operation),
		}
	}

	if suit == SuitabilityCloudOnly {
		return PlacementDecision{
			Target:      PlacementCloud,
			Suitability: suit,
			ReasonCode:  "frontier_reasoning_cloud_only",
			Reason:      "frontier reasoning always escalates to cloud",
		}
	}

	caps := in.Capabilities
	if !caps.AdmissionEnabled {
		return PlacementDecision{
			Target:      PlacementCloud,
			Suitability: suit,
			ReasonCode:  "admission_disabled",
			Reason:      "local owner has paused or shut down EVR-EDGE compute admission",
		}
	}

	if len(caps.InstalledModels) == 0 {
		return PlacementDecision{
			Target:      PlacementCloud,
			Suitability: suit,
			ReasonCode:  "no_installed_models",
			Reason:      "no local models are pre-installed and automatic downloads are disabled",
		}
	}

	selectedModel := caps.InstalledModels[0]
	if in.RequestedModel != "" {
		found := false
		for _, m := range caps.InstalledModels {
			if m == in.RequestedModel {
				found = true
				selectedModel = m
				break
			}
		}
		if !found {
			return PlacementDecision{
				Target:      PlacementCloud,
				Suitability: suit,
				ReasonCode:  "model_not_installed",
				Reason:      fmt.Sprintf("requested model %q is not pre-installed locally", in.RequestedModel),
			}
		}
	}

	if caps.MaxConcurrentTasks > 0 && caps.ActiveTasks >= caps.MaxConcurrentTasks &&
		caps.MaxQueueDepth >= 0 && caps.QueueDepth >= caps.MaxQueueDepth {
		return PlacementDecision{
			Target:      PlacementCloud,
			Suitability: suit,
			ReasonCode:  "local_queue_saturated",
			Reason:      "local worker concurrency and queue depth limits are reached",
		}
	}

	reqMem := in.RequiredMemoryMB
	if reqMem <= 0 {
		reqMem = estimateMemoryNeedMB(in.Operation, in.EstimatedInputTokens)
	}
	if caps.AvailableMemoryMB > 0 && reqMem > caps.AvailableMemoryMB {
		return PlacementDecision{
			Target:      PlacementCloud,
			Suitability: suit,
			ReasonCode:  "insufficient_local_memory",
			Reason:      fmt.Sprintf("estimated memory need %d MB exceeds available %d MB", reqMem, caps.AvailableMemoryMB),
		}
	}

	// Conditional workload gate: large_context_reasoning only runs locally when
	// context fits comfortably and memory headroom is sufficient.
	if suit == SuitabilityConditional {
		if in.EstimatedInputTokens > 32768 {
			return PlacementDecision{
				Target:      PlacementCloud,
				Suitability: suit,
				ReasonCode:  "context_exceeds_local_ceiling",
				Reason:      "large_context_reasoning input exceeds 32k local token ceiling",
			}
		}
		if in.LatencyBudgetMS > 0 && in.LatencyBudgetMS < 4000 && !in.PrivacySensitive {
			return PlacementDecision{
				Target:      PlacementCloud,
				Suitability: suit,
				ReasonCode:  "latency_budget_too_tight",
				Reason:      "large_context_reasoning latency budget is tighter than local threshold",
			}
		}
	}

	// Tight latency budget check for heavy code/planning tasks when not privacy-sensitive.
	if suit == SuitabilityGood && in.LatencyBudgetMS > 0 && in.LatencyBudgetMS < 1500 && !in.PrivacySensitive {
		return PlacementDecision{
			Target:      PlacementCloud,
			Suitability: suit,
			ReasonCode:  "latency_budget_too_tight",
			Reason:      "latency budget favors cloud execution over local queue",
		}
	}

	reason := "workload is well-suited for local EVR-EDGE offload"
	if in.PrivacySensitive {
		reason = "privacy-sensitive workload prioritized for local EVR-EDGE execution"
	}

	return PlacementDecision{
		Target:      PlacementLocal,
		Suitability: suit,
		ReasonCode:  "local_offload_approved",
		Reason:      reason,
		Recommended: selectedModel,
	}
}

func estimateMemoryNeedMB(op OperationType, inputTokens int) int {
	base := 2048
	switch op {
	case OpEmbeddings, OpPromptClassification:
		base = 1024
	case OpLargeContextReasoning:
		base = 8192
	case OpCodeGeneration, OpCodeReview, OpAgentPlanning:
		base = 4096
	}
	// Rough KV-cache headroom estimate: ~256 MB per 8k tokens.
	if inputTokens > 0 {
		base += (inputTokens / 8192) * 256
	}
	return base
}
