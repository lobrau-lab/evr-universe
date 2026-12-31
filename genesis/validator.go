package genesis

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"regexp"
	"sort"
	"strings"
)

var (
	sha256PrefixPattern = regexp.MustCompile(`^sha256:[0-9a-f]{64}$`)
	seedIDPattern       = regexp.MustCompile(`^[a-z0-9][a-z0-9._-]{2,63}$`)
	nodeIDPattern       = regexp.MustCompile(`^[a-z0-9][a-z0-9_-]{1,63}$`)
	eventTypePattern    = regexp.MustCompile(`^(system|agent|task|execution|model|tool|authority|observation|cognition|knowledge|experiment|telemetry|security|evolution|communication)\.[a-z0-9_.-]+$`)
)

// Seed represents the universal GENESIS-000 seed contract.
type Seed struct {
	GenesisVersion     string         `json:"genesis_version"`
	SeedID             string         `json:"seed_id"`
	Level              string         `json:"level"`
	ParentSeedID       *string        `json:"parent_seed_id"`
	ParentHash         *string        `json:"parent_hash"`
	Domain             string         `json:"domain"`
	Revision           int            `json:"revision"`
	Status             string         `json:"status"`
	Objective          string         `json:"objective"`
	Scope              SeedScope      `json:"scope"`
	Requirements       []string       `json:"requirements"`
	Invariants         []string       `json:"invariants"`
	Dependencies       []string       `json:"dependencies"`
	Interfaces         []string       `json:"interfaces"`
	Permissions        []string       `json:"permissions"`
	FailureModes       []string       `json:"failure_modes"`
	RecoveryRules      []string       `json:"recovery_rules"`
	AcceptanceCriteria []string       `json:"acceptance_criteria"`
	VerificationPlan   []string       `json:"verification_plan"`
	Deliverables       []string       `json:"deliverables"`
	Expansion          SeedExpansion  `json:"expansion"`
	Provenance         SeedProvenance `json:"provenance"`
}

type SeedScope struct {
	Includes []string `json:"includes"`
	Excludes []string `json:"excludes"`
}

type SeedExpansion struct {
	MaxChildSeeds int `json:"max_child_seeds"`
	MaxDepth      int `json:"max_depth"`
	MaxRevisions  int `json:"max_revisions"`
}

type SeedProvenance struct {
	Generator  string  `json:"generator"`
	Validator  string  `json:"validator"`
	ApprovedBy *string `json:"approved_by"`
}

// ComputeCanonicalHash returns sha256:<hex> over compact canonical JSON bytes without HTML escaping.
func ComputeCanonicalHash(v any) (string, error) {
	var buf strings.Builder
	enc := json.NewEncoder(&buf)
	enc.SetEscapeHTML(false)
	if err := enc.Encode(v); err != nil {
		return "", err
	}
	raw := strings.TrimSuffix(buf.String(), "\n")
	sum := sha256.Sum256([]byte(raw))
	return "sha256:" + hex.EncodeToString(sum[:]), nil
}

func levelDepth(level string) (int, bool) {
	switch level {
	case "L0":
		return 0, true
	case "L1":
		return 1, true
	case "L2":
		return 2, true
	case "L3":
		return 3, true
	case "L4":
		return 4, true
	case "L5":
		return 5, true
	case "L6":
		return 6, true
	default:
		return -1, false
	}
}

func validSeedStatus(s string) bool {
	switch s {
	case "proposed", "validated", "authorized", "superseded", "rejected":
		return true
	default:
		return false
	}
}

func isSelfOrAgentApprover(generator, approver string) bool {
	a := strings.ToLower(strings.TrimSpace(approver))
	g := strings.ToLower(strings.TrimSpace(generator))
	if a == "" || a == g {
		return true
	}
	for _, forbidden := range []string{"agent:", "model:", "llm:", "heartbeat_dreamer"} {
		if strings.HasPrefix(a, forbidden) || a == forbidden {
			return true
		}
	}
	return false
}

// ValidateSeed deterministically enforces GENESIS-000 seed invariants and authority rules.
func ValidateSeed(s Seed, parent *Seed, parentHash string) error {
	if s.GenesisVersion != "1.0" {
		return fmt.Errorf("unsupported genesis_version %q", s.GenesisVersion)
	}
	if !seedIDPattern.MatchString(s.SeedID) {
		return fmt.Errorf("invalid seed_id %q", s.SeedID)
	}
	depth, ok := levelDepth(s.Level)
	if !ok {
		return fmt.Errorf("invalid level %q", s.Level)
	}
	if !validSeedStatus(s.Status) {
		return fmt.Errorf("invalid status %q", s.Status)
	}
	if s.Revision < 1 {
		return errors.New("revision must be >= 1")
	}
	if len(strings.TrimSpace(s.Objective)) < 8 {
		return errors.New("objective must be at least 8 characters")
	}
	if len(s.Scope.Includes) == 0 {
		return errors.New("scope.includes must be non-empty")
	}
	if len(s.Requirements) == 0 || len(s.Invariants) == 0 || len(s.Permissions) == 0 {
		return errors.New("requirements, invariants, and permissions must be non-empty")
	}
	if len(s.FailureModes) == 0 || len(s.RecoveryRules) == 0 {
		return errors.New("failure_modes and recovery_rules must be non-empty")
	}
	if len(s.AcceptanceCriteria) == 0 || len(s.VerificationPlan) == 0 || len(s.Deliverables) == 0 {
		return errors.New("acceptance_criteria, verification_plan, and deliverables must be non-empty")
	}
	if s.Expansion.MaxChildSeeds < 0 || s.Expansion.MaxChildSeeds > 32 {
		return errors.New("expansion.max_child_seeds out of range [0,32]")
	}
	if s.Expansion.MaxDepth < 0 || s.Expansion.MaxDepth > 6 {
		return errors.New("expansion.max_depth out of range [0,6]")
	}
	if s.Expansion.MaxRevisions < 1 || s.Expansion.MaxRevisions > 10 {
		return errors.New("expansion.max_revisions out of range [1,10]")
	}
	if strings.TrimSpace(s.Provenance.Generator) == "" || strings.TrimSpace(s.Provenance.Validator) == "" {
		return errors.New("provenance.generator and provenance.validator are required")
	}

	// Authority separation: no seed may authorize itself or be approved by an LLM/agent/dreamer.
	if s.Status == "authorized" {
		if s.Provenance.ApprovedBy == nil || isSelfOrAgentApprover(s.Provenance.Generator, *s.Provenance.ApprovedBy) {
			return errors.New("authorized seed requires independent non-agent provenance.approved_by")
		}
	}

	// Lineage and expansion budget verification.
	if depth == 0 {
		if s.ParentSeedID != nil || s.ParentHash != nil {
			return errors.New("L0 root seed must have null parent_seed_id and parent_hash")
		}
	} else {
		if s.ParentSeedID == nil || s.ParentHash == nil {
			return fmt.Errorf("non-root seed %q requires parent_seed_id and parent_hash", s.SeedID)
		}
		if !sha256PrefixPattern.MatchString(*s.ParentHash) {
			return fmt.Errorf("invalid parent_hash format %q", *s.ParentHash)
		}
		if parent != nil {
			if *s.ParentSeedID != parent.SeedID {
				return fmt.Errorf("parent_seed_id %q does not match parent %q", *s.ParentSeedID, parent.SeedID)
			}
			if parentHash != "" && *s.ParentHash != parentHash {
				return fmt.Errorf("parent_hash mismatch: got %q, want %q", *s.ParentHash, parentHash)
			}
			pDepth, _ := levelDepth(parent.Level)
			if depth <= pDepth {
				return fmt.Errorf("child level %s must be deeper than parent level %s", s.Level, parent.Level)
			}
			if depth > parent.Expansion.MaxDepth {
				return fmt.Errorf("child depth %d exceeds parent max_depth %d", depth, parent.Expansion.MaxDepth)
			}
			if s.Expansion.MaxChildSeeds > parent.Expansion.MaxChildSeeds {
				return fmt.Errorf("child max_child_seeds %d exceeds parent budget %d", s.Expansion.MaxChildSeeds, parent.Expansion.MaxChildSeeds)
			}
			if s.Expansion.MaxDepth > parent.Expansion.MaxDepth {
				return fmt.Errorf("child max_depth %d exceeds parent budget %d", s.Expansion.MaxDepth, parent.Expansion.MaxDepth)
			}
		}
	}
	return nil
}

// EventEnvelope represents the PEP/1.0 canonical event envelope.
type EventEnvelope struct {
	Protocol       string             `json:"protocol"`
	EventID        string             `json:"event_id"`
	EventType      string             `json:"event_type"`
	EventVersion   string             `json:"event_version"`
	Sequence       int64              `json:"sequence"`
	Timestamp      EventTimestamp     `json:"timestamp"`
	Identity       EventIdentity      `json:"identity"`
	Routing        EventRouting       `json:"routing"`
	Causality      EventCausality     `json:"causality"`
	Authorization  EventAuthorization `json:"authorization"`
	EpistemicState string             `json:"epistemic_state"`
	Payload        map[string]any     `json:"payload"`
	ArtifactRefs   []string           `json:"artifact_refs"`
	Integrity      EventIntegrity     `json:"integrity"`
}

type EventTimestamp struct {
	OccurredAt  string `json:"occurred_at"`
	RecordedAt  string `json:"recorded_at"`
	MonotonicNS *int64 `json:"monotonic_ns"`
}

type EventIdentity struct {
	ProducerID   string `json:"producer_id"`
	ProducerType string `json:"producer_type"`
	RuntimeID    string `json:"runtime_id"`
}

type EventRouting struct {
	Source      string `json:"source"`
	Destination string `json:"destination"`
	Channel     string `json:"channel"`
}

type EventCausality struct {
	TraceID          string  `json:"trace_id"`
	SpanID           string  `json:"span_id"`
	ParentSpanID     *string `json:"parent_span_id"`
	CausationEventID *string `json:"causation_event_id"`
	CorrelationID    string  `json:"correlation_id"`
}

type EventAuthorization struct {
	PolicyID   string `json:"policy_id"`
	DecisionID string `json:"decision_id"`
	Capability string `json:"capability"`
}

type EventIntegrity struct {
	HashAlgorithm string  `json:"hash_algorithm"`
	PreviousHash  *string `json:"previous_hash"`
	EventHash     string  `json:"event_hash"`
}

// ComputeEventHash calculates SHA256(previous_hash || canonical_event_without_event_hash).
func ComputeEventHash(ev EventEnvelope) (string, error) {
	clone := ev
	clone.Integrity.EventHash = ""
	var buf strings.Builder
	enc := json.NewEncoder(&buf)
	enc.SetEscapeHTML(false)
	if err := enc.Encode(clone); err != nil {
		return "", err
	}
	canonical := []byte(strings.TrimSuffix(buf.String(), "\n"))
	prev := ""
	if ev.Integrity.PreviousHash != nil {
		prev = *ev.Integrity.PreviousHash
	}
	sum := sha256.Sum256(append([]byte(prev+"|"), canonical...))
	return "sha256:" + hex.EncodeToString(sum[:]), nil
}

func validEpistemicState(s string) bool {
	switch s {
	case "HYPOTHESIZED", "OBSERVED", "VERIFIED", "REJECTED", "SUPERSEDED":
		return true
	default:
		return false
	}
}

func validProducerType(p string) bool {
	switch p {
	case "owner", "supervisor", "verifier", "agent", "heartbeat_dreamer", "tool", "model", "watchdog":
		return true
	default:
		return false
	}
}

// ValidateEventEnvelope validates PEP/1.0 structure, epistemic rules, and hash-chain integrity.
func ValidateEventEnvelope(ev EventEnvelope, expectedPrevHash *string) error {
	if ev.Protocol != "PEP/1.0" {
		return fmt.Errorf("unsupported protocol %q", ev.Protocol)
	}
	if len(ev.EventID) < 8 {
		return errors.New("event_id must be at least 8 characters")
	}
	if !eventTypePattern.MatchString(ev.EventType) {
		return fmt.Errorf("invalid event_type %q", ev.EventType)
	}
	if ev.Sequence < 1 {
		return errors.New("sequence must be >= 1")
	}
	if len(ev.Timestamp.OccurredAt) < 20 || len(ev.Timestamp.RecordedAt) < 20 {
		return errors.New("occurred_at and recorded_at timestamps are required")
	}
	if !validProducerType(ev.Identity.ProducerType) {
		return fmt.Errorf("invalid producer_type %q", ev.Identity.ProducerType)
	}
	if ev.Identity.ProducerID == "" || ev.Identity.RuntimeID == "" {
		return errors.New("producer_id and runtime_id are required")
	}
	if ev.Causality.TraceID == "" || ev.Causality.SpanID == "" || ev.Causality.CorrelationID == "" {
		return errors.New("trace_id, span_id, and correlation_id are required")
	}
	if ev.Authorization.PolicyID == "" || ev.Authorization.DecisionID == "" || ev.Authorization.Capability == "" {
		return errors.New("authorization policy_id, decision_id, and capability are required")
	}
	if !validEpistemicState(ev.EpistemicState) {
		return fmt.Errorf("invalid epistemic_state %q", ev.EpistemicState)
	}

	// Knowledge vs. Cognition boundary: Heartbeat Dreamer cannot self-verify or dispatch execution.
	if ev.Identity.ProducerType == "heartbeat_dreamer" {
		if ev.EpistemicState == "VERIFIED" {
			return errors.New("heartbeat_dreamer cannot emit VERIFIED epistemic_state")
		}
		if strings.HasPrefix(ev.EventType, "execution.") || ev.EventType == "knowledge.verified" {
			return fmt.Errorf("heartbeat_dreamer cannot emit %q", ev.EventType)
		}
	}
	if ev.EpistemicState == "VERIFIED" {
		switch ev.Identity.ProducerType {
		case "verifier", "owner", "supervisor", "watchdog":
		default:
			return fmt.Errorf("producer_type %q cannot emit VERIFIED epistemic_state", ev.Identity.ProducerType)
		}
	}

	for _, ref := range ev.ArtifactRefs {
		if !sha256PrefixPattern.MatchString(ref) {
			return fmt.Errorf("invalid CAS artifact_ref %q", ref)
		}
	}

	if ev.Integrity.HashAlgorithm != "sha256" {
		return fmt.Errorf("unsupported hash_algorithm %q", ev.Integrity.HashAlgorithm)
	}
	if expectedPrevHash == nil {
		if ev.Integrity.PreviousHash != nil {
			return errors.New("genesis event must have null previous_hash")
		}
	} else {
		if ev.Integrity.PreviousHash == nil || *ev.Integrity.PreviousHash != *expectedPrevHash {
			return errors.New("previous_hash does not match expected chain tip")
		}
	}

	expectedHash, err := ComputeEventHash(ev)
	if err != nil {
		return err
	}
	if ev.Integrity.EventHash != expectedHash {
		return fmt.Errorf("event_hash mismatch: got %q, want %q", ev.Integrity.EventHash, expectedHash)
	}
	return nil
}

// Graph represents a GEX/1.0 declarative executable task graph.
type Graph struct {
	GraphVersion string       `json:"graph_version"`
	GraphID      string       `json:"graph_id"`
	Revision     int          `json:"revision"`
	SeedID       string       `json:"seed_id"`
	Mission      GraphMission `json:"mission"`
	Policy       GraphPolicy  `json:"policy"`
	Nodes        []GraphNode  `json:"nodes"`
	Outputs      []string     `json:"outputs"`
}

type GraphMission struct {
	Name      string `json:"name"`
	Objective string `json:"objective"`
}

type GraphPolicy struct {
	ExecutionMode       string `json:"execution_mode"`
	MaxParallelTasks    int    `json:"max_parallel_tasks"`
	MaxGraphRuntimeMS   int64  `json:"max_graph_runtime_ms"`
	MaxTotalAttempts    int    `json:"max_total_attempts"`
	FailClosed          bool   `json:"fail_closed"`
	ExternalSideEffects string `json:"external_side_effects"`
	RequireEvidence     bool   `json:"require_evidence"`
	RequireAcceptance   bool   `json:"require_acceptance"`
}

type GraphNode struct {
	ID                 string            `json:"id"`
	Type               string            `json:"type"`
	Agent              string            `json:"agent"`
	DependsOn          []string          `json:"depends_on"`
	ExclusiveResources []string          `json:"exclusive_resources,omitempty"`
	Acceptance         []GraphAcceptance `json:"acceptance"`
	Retry              GraphRetry        `json:"retry"`
	TimeoutMS          int64             `json:"timeout_ms"`
}

type GraphAcceptance struct {
	ID        string `json:"id"`
	Assertion string `json:"assertion"`
}

type GraphRetry struct {
	MaxAttempts int `json:"max_attempts"`
}

// ValidateGraph validates a GEX/1.0 DAG and returns deterministic topological order.
func ValidateGraph(g Graph) ([]string, error) {
	if g.GraphVersion != "GEX/1.0" {
		return nil, fmt.Errorf("unsupported graph_version %q", g.GraphVersion)
	}
	if !seedIDPattern.MatchString(g.GraphID) {
		return nil, fmt.Errorf("invalid graph_id %q", g.GraphID)
	}
	if g.Revision < 1 || len(strings.TrimSpace(g.SeedID)) < 3 {
		return nil, errors.New("revision >= 1 and seed_id (minLength 3) are required")
	}
	if len(strings.TrimSpace(g.Mission.Name)) < 3 || len(strings.TrimSpace(g.Mission.Objective)) < 8 {
		return nil, errors.New("mission.name (minLength 3) and mission.objective (minLength 8) are required")
	}
	switch g.Policy.ExecutionMode {
	case "local_only", "hybrid_authorized":
	default:
		return nil, fmt.Errorf("invalid policy.execution_mode %q", g.Policy.ExecutionMode)
	}
	switch g.Policy.ExternalSideEffects {
	case "deny", "require_approval":
	default:
		return nil, fmt.Errorf("invalid policy.external_side_effects %q", g.Policy.ExternalSideEffects)
	}
	if !g.Policy.FailClosed || !g.Policy.RequireEvidence || !g.Policy.RequireAcceptance {
		return nil, errors.New("GEX/1.0 policy must enforce fail_closed, require_evidence, and require_acceptance")
	}
	if g.Policy.MaxParallelTasks < 1 || g.Policy.MaxParallelTasks > 77 {
		return nil, errors.New("max_parallel_tasks must be in [1,77]")
	}
	if g.Policy.MaxGraphRuntimeMS < 1000 || g.Policy.MaxTotalAttempts < 1 {
		return nil, errors.New("invalid graph runtime or attempt budget")
	}
	if len(g.Nodes) == 0 || len(g.Outputs) == 0 {
		return nil, errors.New("graph must contain at least one node and one output")
	}
	for _, out := range g.Outputs {
		if len(strings.TrimSpace(out)) < 2 {
			return nil, fmt.Errorf("invalid output identifier %q", out)
		}
	}

	nodesByID := make(map[string]GraphNode, len(g.Nodes))
	for _, n := range g.Nodes {
		if !nodeIDPattern.MatchString(n.ID) {
			return nil, fmt.Errorf("invalid node id %q", n.ID)
		}
		if _, exists := nodesByID[n.ID]; exists {
			return nil, fmt.Errorf("duplicate node id %q", n.ID)
		}
		switch n.Type {
		case "task", "test", "gate", "verify":
		default:
			return nil, fmt.Errorf("invalid node type %q on node %q", n.Type, n.ID)
		}
		if len(strings.TrimSpace(n.Agent)) < 2 {
			return nil, fmt.Errorf("node %q missing valid agent (minLength 2)", n.ID)
		}
		for _, res := range n.ExclusiveResources {
			if len(strings.TrimSpace(res)) < 2 {
				return nil, fmt.Errorf("node %q has invalid exclusive_resource %q", n.ID, res)
			}
		}
		if len(n.Acceptance) == 0 {
			return nil, fmt.Errorf("node %q missing acceptance criteria", n.ID)
		}
		for _, acc := range n.Acceptance {
			if len(strings.TrimSpace(acc.ID)) < 2 || len(strings.TrimSpace(acc.Assertion)) < 3 {
				return nil, fmt.Errorf("node %q has invalid acceptance entry %+v", n.ID, acc)
			}
		}
		if n.Retry.MaxAttempts < 1 || n.Retry.MaxAttempts > 5 {
			return nil, fmt.Errorf("node %q retry.max_attempts out of range [1,5]", n.ID)
		}
		if n.TimeoutMS < 100 {
			return nil, fmt.Errorf("node %q timeout_ms must be >= 100", n.ID)
		}
		nodesByID[n.ID] = n
	}

	// Build adjacency list and in-degree map for Kahn's cycle detection.
	inDegree := make(map[string]int, len(g.Nodes))
	dependents := make(map[string][]string, len(g.Nodes))
	for _, n := range g.Nodes {
		inDegree[n.ID] = 0
	}
	for _, n := range g.Nodes {
		seenDep := make(map[string]bool, len(n.DependsOn))
		for _, dep := range n.DependsOn {
			if dep == n.ID {
				return nil, fmt.Errorf("node %q cannot depend on itself", n.ID)
			}
			if _, ok := nodesByID[dep]; !ok {
				return nil, fmt.Errorf("node %q depends on missing node %q", n.ID, dep)
			}
			if seenDep[dep] {
				continue
			}
			seenDep[dep] = true
			dependents[dep] = append(dependents[dep], n.ID)
			inDegree[n.ID]++
		}
	}

	var queue []string
	for _, n := range g.Nodes {
		if inDegree[n.ID] == 0 {
			queue = append(queue, n.ID)
		}
	}
	sort.Strings(queue)

	order := make([]string, 0, len(g.Nodes))
	for len(queue) > 0 {
		curr := queue[0]
		queue = queue[1:]
		order = append(order, curr)
		added := false
		for _, next := range dependents[curr] {
			inDegree[next]--
			if inDegree[next] == 0 {
				queue = append(queue, next)
				added = true
			}
		}
		if added {
			sort.Strings(queue)
		}
	}

	if len(order) != len(g.Nodes) {
		return nil, errors.New("cycle detected in GEX/1.0 task graph")
	}
	return order, nil
}
