package edge

import (
	"crypto/subtle"
	"encoding/json"
	"fmt"
	"strings"
)

// ProviderPolicy defines per-provider authentication and scoped authorization.
type ProviderPolicy struct {
	ProviderID        string
	BearerToken       string
	AllowedOperations map[OperationType]bool
	MaxTokens         int
	MaxTimeoutMS      int
	MaxInputBytes     int
	MaxMemoryMB       int
}

// SecurityConfig enforces all 12 EVR-EDGE security invariants.
type SecurityConfig struct {
	Providers       map[string]ProviderPolicy // keyed by ProviderID
	InstalledModels map[string]bool
	MaxTokensLimit  int
	MaxTimeoutMS    int
	MaxInputBytes   int
	MaxMemoryMB     int
}

// forbiddenSubstrings blocks any attempt to request shell execution, unrestricted
// filesystem traversal, model downloads, or local agent private memory access.
var forbiddenMarkers = []string{
	"private_memory",
	"obsidian/mac.vault",
	"~/.evr/auth_token",
	"/etc/passwd",
	"exec_shell",
	"download_model",
}

// AuthenticateBearer performs constant-time lookup of a Bearer token and returns the matching ProviderPolicy.
func (sc *SecurityConfig) AuthenticateBearer(authHeader string) (ProviderPolicy, error) {
	if !strings.HasPrefix(authHeader, "Bearer ") {
		return ProviderPolicy{}, ErrUnauthorized
	}
	token := strings.TrimSpace(strings.TrimPrefix(authHeader, "Bearer "))
	if token == "" {
		return ProviderPolicy{}, ErrUnauthorized
	}
	tokenBytes := []byte(token)

	var matched ProviderPolicy
	found := false
	for _, p := range sc.Providers {
		if p.BearerToken == "" {
			continue
		}
		if subtle.ConstantTimeCompare(tokenBytes, []byte(p.BearerToken)) == 1 {
			matched = p
			found = true
		}
	}
	if !found {
		return ProviderPolicy{}, ErrUnauthorized
	}
	return matched, nil
}

// ValidateRequest enforces invariants 2 through 9 on an authenticated ComputeTaskRequest.
func (sc *SecurityConfig) ValidateRequest(policy ProviderPolicy, req *ComputeTaskRequest) error {
	if req == nil {
		return fmt.Errorf("%w: nil request", ErrInvalidSchema)
	}

	// Invariant 2: per-provider scoped authorization
	if req.ProviderID != "" && req.ProviderID != policy.ProviderID {
		return fmt.Errorf("%w: provider_id mismatch", ErrUnauthorized)
	}
	if SuitabilityForOperation(req.Operation) == SuitabilityForbidden {
		return fmt.Errorf("%w: unsupported operation %q", ErrSecurityViolation, req.Operation)
	}
	if len(policy.AllowedOperations) > 0 && !policy.AllowedOperations[req.Operation] {
		return fmt.Errorf("%w: %s cannot invoke %s", ErrForbiddenOperation, policy.ProviderID, req.Operation)
	}

	// Invariant 3: strict task schema
	if strings.TrimSpace(req.Input) == "" {
		return fmt.Errorf("%w: input is required", ErrInvalidSchema)
	}
	if len(req.OutputSchema) > 0 && !json.Valid(req.OutputSchema) {
		return fmt.Errorf("%w: output_schema must be valid JSON", ErrInvalidSchema)
	}

	// Invariants 4, 5, 6, 9: block shell, unrestricted filesystem, auto model download, and private memory access
	lowerInput := strings.ToLower(req.Input)
	for _, marker := range forbiddenMarkers {
		if strings.Contains(lowerInput, marker) {
			return fmt.Errorf("%w: forbidden capability or private resource reference (%s)", ErrSecurityViolation, marker)
		}
	}
	if strings.Contains(req.Model, "://") || strings.Contains(req.Model, "..") {
		return fmt.Errorf("%w: model identifier cannot contain URLs or path traversal", ErrSecurityViolation)
	}

	// Invariant 6: no automatic model downloads
	if req.Model != "" && !sc.InstalledModels[req.Model] {
		return fmt.Errorf("%w: %s", ErrModelNotInstalled, req.Model)
	}

	// Invariant 7: explicit resource limits (provider caps + global caps)
	maxInput := minPositive(policy.MaxInputBytes, sc.MaxInputBytes)
	if maxInput > 0 && len(req.Input) > maxInput {
		return fmt.Errorf("%w: input size %d exceeds limit %d bytes", ErrResourceLimit, len(req.Input), maxInput)
	}

	maxTokens := minPositive(policy.MaxTokens, sc.MaxTokensLimit)
	if req.MaxTokens < 0 || (maxTokens > 0 && req.MaxTokens > maxTokens) {
		return fmt.Errorf("%w: max_tokens %d exceeds limit %d", ErrResourceLimit, req.MaxTokens, maxTokens)
	}

	maxTimeout := minPositive(policy.MaxTimeoutMS, sc.MaxTimeoutMS)
	if req.TimeoutMS < 0 || (maxTimeout > 0 && req.TimeoutMS > maxTimeout) {
		return fmt.Errorf("%w: timeout_ms %d exceeds limit %d", ErrResourceLimit, req.TimeoutMS, maxTimeout)
	}

	maxMem := minPositive(policy.MaxMemoryMB, sc.MaxMemoryMB)
	if req.MaxMemoryMB < 0 || (maxMem > 0 && req.MaxMemoryMB > maxMem) {
		return fmt.Errorf("%w: max_memory_mb %d exceeds limit %d", ErrResourceLimit, req.MaxMemoryMB, maxMem)
	}

	return nil
}

func minPositive(a, b int) int {
	if a <= 0 {
		return b
	}
	if b <= 0 {
		return a
	}
	if a < b {
		return a
	}
	return b
}
