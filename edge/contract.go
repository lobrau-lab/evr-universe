package edge

import (
	"encoding/json"
	"errors"
	"time"
)

// OperationType enumerates the strictly allowed EVR-EDGE compute operations.
// Arbitrary shell commands, filesystem traversal, model downloads, and private
// memory access are never representable as valid operations.
type OperationType string

const (
	OpPromptClassification  OperationType = "prompt_classification"
	OpJSONGeneration        OperationType = "json_generation"
	OpStructuredExtraction  OperationType = "structured_extraction"
	OpSummarization         OperationType = "summarization"
	OpEmbeddings            OperationType = "embeddings"
	OpDataTransformation    OperationType = "data_transformation"
	OpCodeReview            OperationType = "code_review"
	OpCodeGeneration        OperationType = "code_generation"
	OpAgentPlanning         OperationType = "agent_planning"
	OpLargeContextReasoning OperationType = "large_context_reasoning"
	OpFrontierReasoning     OperationType = "frontier_reasoning"
)

// SuitabilityClass categorizes how well an operation fits local M5 Apple Silicon execution.
type SuitabilityClass string

const (
	SuitabilityExcellent   SuitabilityClass = "excellent"
	SuitabilityGood        SuitabilityClass = "good"
	SuitabilityConditional SuitabilityClass = "conditional"
	SuitabilityCloudOnly   SuitabilityClass = "cloud_only"
	SuitabilityForbidden   SuitabilityClass = "forbidden"
)

// PlacementTarget is the routing decision returned by EvaluatePlacement.
type PlacementTarget string

const (
	PlacementLocal PlacementTarget = "LOCAL"
	PlacementCloud PlacementTarget = "CLOUD"
)

// TaskStatus tracks the lifecycle of a delegated compute task.
type TaskStatus string

const (
	TaskStatusQueued    TaskStatus = "queued"
	TaskStatusRunning   TaskStatus = "running"
	TaskStatusCompleted TaskStatus = "completed"
	TaskStatusCancelled TaskStatus = "cancelled"
	TaskStatusRejected  TaskStatus = "rejected"
	TaskStatusFailed    TaskStatus = "failed"
)

// ComputeTaskRequest is the strict, schema-validated delegation payload for POST /v1/compute/tasks.
type ComputeTaskRequest struct {
	TaskID               string          `json:"task_id,omitempty"`
	ProviderID           string          `json:"provider_id,omitempty"`
	Operation            OperationType   `json:"operation"`
	Model                string          `json:"model,omitempty"`
	Input                string          `json:"input"`
	OutputSchema         json.RawMessage `json:"output_schema,omitempty"`
	MaxTokens            int             `json:"max_tokens,omitempty"`
	TimeoutMS            int             `json:"timeout_ms,omitempty"`
	MaxMemoryMB          int             `json:"max_memory_mb,omitempty"`
	LatencyBudgetMS      int             `json:"latency_budget_ms,omitempty"`
	EstimatedInputTokens int             `json:"estimated_input_tokens,omitempty"`
	PrivacySensitive     bool            `json:"privacy_sensitive,omitempty"`
	CloudCostPer1KInUSD  *float64        `json:"cloud_cost_per_1k_in_usd,omitempty"`
	CloudCostPer1KOutUSD *float64        `json:"cloud_cost_per_1k_out_usd,omitempty"`
}

// ComputeTelemetry uses pointer fields so unmeasured metrics serialize as JSON null, never 0.
type ComputeTelemetry struct {
	InputTokens          *int     `json:"input_tokens"`
	OutputTokens         *int     `json:"output_tokens"`
	LatencyMS            *int64   `json:"latency_ms"`
	PeakMemoryMB         *int     `json:"peak_memory_mb"`
	EstimatedAvoidedUSD  *float64 `json:"estimated_avoided_usd"`
	MeasurementSource    string   `json:"measurement_source"`
}

// ComputeTaskResponse is returned by POST /v1/compute/tasks and GET /v1/compute/tasks/{task_id}.
type ComputeTaskResponse struct {
	TaskID          string           `json:"task_id"`
	ProviderID      string           `json:"provider_id"`
	Operation       OperationType    `json:"operation"`
	Status          TaskStatus       `json:"status"`
	Placement       PlacementTarget  `json:"placement"`
	PlacementReason string           `json:"placement_reason"`
	Model           string           `json:"model,omitempty"`
	Output          string           `json:"output,omitempty"`
	Verified        bool             `json:"verified"`
	Error           string           `json:"error,omitempty"`
	Telemetry       ComputeTelemetry `json:"telemetry"`
	CreatedAtUTC    string           `json:"created_at_utc"`
	CompletedAtUTC  string           `json:"completed_at_utc,omitempty"`
}

// WorkerCapabilities describes what the local EVR-EDGE node can safely execute right now.
type WorkerCapabilities struct {
	NodeID                 string          `json:"node_id"`
	AdmissionEnabled       bool            `json:"admission_enabled"`
	AvailableMemoryMB      int             `json:"available_memory_mb"`
	ActiveTasks            int             `json:"active_tasks"`
	MaxConcurrentTasks     int             `json:"max_concurrent_tasks"`
	QueueDepth             int             `json:"queue_depth"`
	MaxQueueDepth          int             `json:"max_queue_depth"`
	InstalledModels        []string        `json:"installed_models"`
	SupportedOperations    []OperationType `json:"supported_operations"`
	MaxTokensLimit         int             `json:"max_tokens_limit"`
	MaxTimeoutMSLimit      int             `json:"max_timeout_ms_limit"`
	MaxInputBytesLimit     int             `json:"max_input_bytes_limit"`
	AllowsShellExecution   bool            `json:"allows_shell_execution"`
	AllowsFilesystemAccess bool            `json:"allows_filesystem_access"`
	AllowsAutoModelPull    bool            `json:"allows_auto_model_pull"`
	AllowsPrivateMemory    bool            `json:"allows_private_memory"`
}

// PlacementInput supplies runtime state for deterministic local-vs-cloud routing.
type PlacementInput struct {
	Operation            OperationType
	RequestedModel       string
	EstimatedInputTokens int
	LatencyBudgetMS      int
	PrivacySensitive     bool
	RequiredMemoryMB     int
	Capabilities         WorkerCapabilities
}

// PlacementDecision is the deterministic output of EvaluatePlacement.
type PlacementDecision struct {
	Target      PlacementTarget  `json:"target"`
	Suitability SuitabilityClass `json:"suitability"`
	ReasonCode  string           `json:"reason_code"`
	Reason      string           `json:"reason"`
	Recommended string           `json:"recommended_model,omitempty"`
}

// UsageAuditRecord captures auditable, honest per-task accounting.
type UsageAuditRecord struct {
	TaskID       string           `json:"task_id"`
	ProviderID   string           `json:"provider_id"`
	Operation    OperationType    `json:"operation"`
	Status       TaskStatus       `json:"status"`
	Placement    PlacementTarget  `json:"placement"`
	Model        string           `json:"model,omitempty"`
	Telemetry    ComputeTelemetry `json:"telemetry"`
	RecordedAtNS int64            `json:"recorded_at_ns"`
}

var (
	ErrUnauthorized       = errors.New("edge: unauthorized provider credentials")
	ErrForbiddenOperation = errors.New("edge: provider is not authorized for this operation")
	ErrAdmissionPaused    = errors.New("edge: local owner has paused compute admission")
	ErrInvalidSchema      = errors.New("edge: invalid compute task schema")
	ErrSecurityViolation  = errors.New("edge: request violated EVR-EDGE security invariant")
	ErrModelNotInstalled  = errors.New("edge: requested model is not pre-installed (auto-download disabled)")
	ErrResourceLimit      = errors.New("edge: request exceeds explicit resource limits")
	ErrTaskNotFound       = errors.New("edge: compute task not found")
	ErrCapacityExceeded   = errors.New("edge: local worker capacity exceeded")
)

func nowUTCString(t time.Time) string {
	return t.UTC().Format(time.RFC3339Nano)
}
