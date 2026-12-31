package genesis

import (
	"encoding/json"
	"os"
	"path/filepath"
	"testing"
)

func ptr(s string) *string { return &s }

func TestValidateSeed_AuthorityAndLineage(t *testing.T) {
	root := Seed{
		GenesisVersion:     "1.0",
		SeedID:             "genesis-000",
		Level:              "L0",
		ParentSeedID:       nil,
		ParentHash:         nil,
		Domain:             "root",
		Revision:           1,
		Status:             "authorized",
		Objective:          "Establish the GENESIS EVR-FLASH root charter",
		Scope:              SeedScope{Includes: []string{"charter"}, Excludes: []string{"unbounded_autonomy"}},
		Requirements:       []string{"deterministic_validation"},
		Invariants:         []string{"no_self_authorization"},
		Dependencies:       []string{},
		Interfaces:         []string{"GENESIS_SCHEMA.json"},
		Permissions:        []string{"owner.authorize"},
		FailureModes:       []string{"schema_violation"},
		RecoveryRules:      []string{"fail_closed"},
		AcceptanceCriteria: []string{"AT-0 passes"},
		VerificationPlan:   []string{"go test -race ./genesis/..."},
		Deliverables:       []string{"GENESIS_SCHEMA.json"},
		Expansion:          SeedExpansion{MaxChildSeeds: 8, MaxDepth: 6, MaxRevisions: 5},
		Provenance:         SeedProvenance{Generator: "architect", Validator: "evr-universe/genesis", ApprovedBy: ptr("owner:tk")},
	}

	if err := ValidateSeed(root, nil, ""); err != nil {
		t.Fatalf("expected valid root seed, got error: %v", err)
	}

	rootHash, err := ComputeCanonicalHash(root)
	if err != nil {
		t.Fatalf("hash root failed: %v", err)
	}

	// AT-1: Self-authorization must fail.
	selfAuth := root
	selfAuth.Provenance.ApprovedBy = ptr("architect")
	if err := ValidateSeed(selfAuth, nil, ""); err == nil {
		t.Fatal("expected self-authorized seed to be rejected")
	}

	// AT-1: Dreamer approval must fail.
	dreamerAuth := root
	dreamerAuth.Provenance.ApprovedBy = ptr("heartbeat_dreamer")
	if err := ValidateSeed(dreamerAuth, nil, ""); err == nil {
		t.Fatal("expected heartbeat_dreamer-approved seed to be rejected")
	}

	// Valid L1 child proposed seed.
	child := root
	child.SeedID = "seed-001-pep"
	child.Level = "L1"
	child.Status = "proposed"
	child.ParentSeedID = ptr(root.SeedID)
	child.ParentHash = ptr(rootHash)
	child.Provenance.ApprovedBy = nil
	if err := ValidateSeed(child, &root, rootHash); err != nil {
		t.Fatalf("expected valid L1 child seed, got error: %v", err)
	}

	// Tampered parent hash must fail.
	badHashChild := child
	badHashChild.ParentHash = ptr("sha256:0000000000000000000000000000000000000000000000000000000000000000")
	if err := ValidateSeed(badHashChild, &root, rootHash); err == nil {
		t.Fatal("expected parent_hash mismatch to fail")
	}

	// Expansion budget escalation must fail.
	overBudget := child
	overBudget.Expansion.MaxChildSeeds = 16
	if err := ValidateSeed(overBudget, &root, rootHash); err == nil {
		t.Fatal("expected expansion budget escalation to fail")
	}
}

func TestValidateEventEnvelope_HashChainAndEpistemicBoundary(t *testing.T) {
	ev1 := EventEnvelope{
		Protocol:     "PEP/1.0",
		EventID:      "evt_00000001",
		EventType:    "cognition.dream_report.created",
		EventVersion: "1.0.0",
		Sequence:     1,
		Timestamp:    EventTimestamp{OccurredAt: "2026-12-30T15:00:00Z", RecordedAt: "2026-12-30T15:00:00Z", MonotonicNS: nil},
		Identity:     EventIdentity{ProducerID: "dreamer_01", ProducerType: "heartbeat_dreamer", RuntimeID: "nova-claw"},
		Routing:      EventRouting{Source: "nova-claw", Destination: "genesis", Channel: "cognition"},
		Causality:    EventCausality{TraceID: "trace_000001", SpanID: "span_01", CorrelationID: "dream_01"},
		Authorization: EventAuthorization{
			PolicyID:   "policy_default",
			DecisionID: "dec_001",
			Capability: "cognition.hypothesize",
		},
		EpistemicState: "HYPOTHESIZED",
		Payload:        map[string]any{"latency_ms": nil},
		ArtifactRefs:   []string{},
		Integrity:      EventIntegrity{HashAlgorithm: "sha256", PreviousHash: nil},
	}
	h1, err := ComputeEventHash(ev1)
	if err != nil {
		t.Fatalf("compute hash 1: %v", err)
	}
	ev1.Integrity.EventHash = h1

	if err := ValidateEventEnvelope(ev1, nil); err != nil {
		t.Fatalf("expected valid dreamer cognition event, got: %v", err)
	}

	// Epistemic guard: Dreamer cannot emit VERIFIED knowledge.
	badDreamer := ev1
	badDreamer.EpistemicState = "VERIFIED"
	badDreamer.Integrity.EventHash, _ = ComputeEventHash(badDreamer)
	if err := ValidateEventEnvelope(badDreamer, nil); err == nil {
		t.Fatal("expected heartbeat_dreamer VERIFIED event to be rejected")
	}

	// Epistemic guard: Dreamer cannot dispatch execution.
	badDreamerExec := ev1
	badDreamerExec.EventType = "execution.started"
	badDreamerExec.Integrity.EventHash, _ = ComputeEventHash(badDreamerExec)
	if err := ValidateEventEnvelope(badDreamerExec, nil); err == nil {
		t.Fatal("expected heartbeat_dreamer execution.started event to be rejected")
	}

	// Chain link event 2 (independent verifier emitting VERIFIED).
	ev2 := ev1
	ev2.EventID = "evt_00000002"
	ev2.EventType = "knowledge.verified"
	ev2.Sequence = 2
	ev2.Identity = EventIdentity{ProducerID: "verifier_01", ProducerType: "verifier", RuntimeID: "evr-universe"}
	ev2.EpistemicState = "VERIFIED"
	ev2.Integrity.PreviousHash = ptr(h1)
	ev2.Integrity.EventHash, _ = ComputeEventHash(ev2)

	if err := ValidateEventEnvelope(ev2, ptr(h1)); err != nil {
		t.Fatalf("expected valid chained verifier event, got: %v", err)
	}

	// AT-2: Tampering payload breaks hash verification.
	tampered := ev2
	tampered.Payload = map[string]any{"latency_ms": 0}
	if err := ValidateEventEnvelope(tampered, ptr(h1)); err == nil {
		t.Fatal("expected tampered payload to fail hash verification")
	}
}

func TestValidateGraph_DAGAndCycleRejection(t *testing.T) {
	valid := Graph{
		GraphVersion: "GEX/1.0",
		GraphID:      "genesis.bootstrap.p0",
		Revision:     1,
		SeedID:       "genesis-000",
		Mission:      GraphMission{Name: "P0 Gate", Objective: "Validate foundational contracts"},
		Policy: GraphPolicy{
			ExecutionMode:       "local_only",
			MaxParallelTasks:    2,
			MaxGraphRuntimeMS:   60000,
			MaxTotalAttempts:    6,
			FailClosed:          true,
			ExternalSideEffects: "deny",
			RequireEvidence:     true,
			RequireAcceptance:   true,
		},
		Nodes: []GraphNode{
			{
				ID:         "schema_validation",
				Type:       "test",
				Agent:      "deterministic_test_runner",
				DependsOn:  []string{},
				Acceptance: []GraphAcceptance{{ID: "a1", Assertion: "schemas_valid"}},
				Retry:      GraphRetry{MaxAttempts: 1},
				TimeoutMS:  10000,
			},
			{
				ID:         "final_gate",
				Type:       "gate",
				Agent:      "deterministic_acceptance_engine",
				DependsOn:  []string{"schema_validation"},
				Acceptance: []GraphAcceptance{{ID: "a2", Assertion: "all_pass"}},
				Retry:      GraphRetry{MaxAttempts: 1},
				TimeoutMS:  10000,
			},
		},
		Outputs: []string{"acceptance_report"},
	}

	order, err := ValidateGraph(valid)
	if err != nil {
		t.Fatalf("expected valid graph, got: %v", err)
	}
	if len(order) != 2 || order[0] != "schema_validation" || order[1] != "final_gate" {
		t.Fatalf("unexpected topological order: %v", order)
	}

	// AT-4 (GRAPH-001): Cycle must be rejected.
	cyclic := valid
	cyclic.Nodes = []GraphNode{
		{ID: "a", Type: "task", Agent: "dev", DependsOn: []string{"b"}, Acceptance: []GraphAcceptance{{ID: "c1", Assertion: "ok"}}, Retry: GraphRetry{MaxAttempts: 1}, TimeoutMS: 1000},
		{ID: "b", Type: "task", Agent: "dev", DependsOn: []string{"a"}, Acceptance: []GraphAcceptance{{ID: "c2", Assertion: "ok"}}, Retry: GraphRetry{MaxAttempts: 1}, TimeoutMS: 1000},
	}
	if _, err := ValidateGraph(cyclic); err == nil {
		t.Fatal("expected cyclic graph to be rejected")
	}

	// AT-4 (GRAPH-002): Missing dependency must be rejected.
	missingDep := valid
	missingDep.Nodes = []GraphNode{
		{ID: "a", Type: "task", Agent: "dev", DependsOn: []string{"ghost"}, Acceptance: []GraphAcceptance{{ID: "c1", Assertion: "ok"}}, Retry: GraphRetry{MaxAttempts: 1}, TimeoutMS: 1000},
	}
	if _, err := ValidateGraph(missingDep); err == nil {
		t.Fatal("expected missing dependency to be rejected")
	}
}

func TestCommittedSeedsLineage(t *testing.T) {
	rootBytes, err := os.ReadFile(filepath.Join("seeds", "seed_000_root.json"))
	if err != nil {
		t.Fatalf("read root seed: %v", err)
	}
	var root Seed
	if err := json.Unmarshal(rootBytes, &root); err != nil {
		t.Fatalf("unmarshal root seed: %v", err)
	}
	if err := ValidateSeed(root, nil, ""); err != nil {
		t.Fatalf("root seed invalid: %v", err)
	}
	rootHash, err := ComputeCanonicalHash(root)
	if err != nil {
		t.Fatalf("compute root hash: %v", err)
	}

	children := []string{
		"seed_001_data_pep.json",
		"seed_002_gex_scheduler.json",
		"seed_003_flash_inference.json",
		"seed_004_aegis_authority.json",
		"seed_005_heartbeat_dreamer.json",
	}
	for _, name := range children {
		b, err := os.ReadFile(filepath.Join("seeds", name))
		if err != nil {
			t.Fatalf("read %s: %v", name, err)
		}
		var child Seed
		if err := json.Unmarshal(b, &child); err != nil {
			t.Fatalf("unmarshal %s: %v", name, err)
		}
		if err := ValidateSeed(child, &root, rootHash); err != nil {
			t.Fatalf("seed %s failed validation: %v", name, err)
		}
	}

	// Validate L2 subordinate seed_002a_antigravity_build_governance.json against seed_002_gex_scheduler.json.
	s2Bytes, err := os.ReadFile(filepath.Join("seeds", "seed_002_gex_scheduler.json"))
	if err != nil {
		t.Fatalf("read seed_002_gex_scheduler.json: %v", err)
	}
	var seed2 Seed
	if err := json.Unmarshal(s2Bytes, &seed2); err != nil {
		t.Fatalf("unmarshal seed_002_gex_scheduler.json: %v", err)
	}
	seed2Hash, err := ComputeCanonicalHash(seed2)
	if err != nil {
		t.Fatalf("compute seed_002 hash: %v", err)
	}
	govBytes, err := os.ReadFile(filepath.Join("seeds", "seed_002a_antigravity_build_governance.json"))
	if err != nil {
		t.Fatalf("read seed_002a_antigravity_build_governance.json: %v", err)
	}
	var govSeed Seed
	if err := json.Unmarshal(govBytes, &govSeed); err != nil {
		t.Fatalf("unmarshal seed_002a: %v", err)
	}
	if err := ValidateSeed(govSeed, &seed2, seed2Hash); err != nil {
		t.Fatalf("seed_002a_antigravity_build_governance.json failed L2 lineage validation: %v", err)
	}

	// Validate L2 subordinate seed_002b_gex_recovery_and_projection_integrity.json against seed_002_gex_scheduler.json.
	recBytes, err := os.ReadFile(filepath.Join("seeds", "seed_002b_gex_recovery_and_projection_integrity.json"))
	if err != nil {
		t.Fatalf("read seed_002b_gex_recovery_and_projection_integrity.json: %v", err)
	}
	var recSeed Seed
	if err := json.Unmarshal(recBytes, &recSeed); err != nil {
		t.Fatalf("unmarshal seed_002b: %v", err)
	}
	if err := ValidateSeed(recSeed, &seed2, seed2Hash); err != nil {
		t.Fatalf("seed_002b_gex_recovery_and_projection_integrity.json failed L2 lineage validation: %v", err)
	}

	// Validate L2 corrective seed_002e_gex_recovery_and_cas_closure.json against seed_002_gex_scheduler.json.
	gex6eBytes, err := os.ReadFile(filepath.Join("seeds", "seed_002e_gex_recovery_and_cas_closure.json"))
	if err != nil {
		t.Fatalf("read seed_002e_gex_recovery_and_cas_closure.json: %v", err)
	}
	var gex6eSeed Seed
	if err := json.Unmarshal(gex6eBytes, &gex6eSeed); err != nil {
		t.Fatalf("unmarshal seed_002e: %v", err)
	}
	if err := ValidateSeed(gex6eSeed, &seed2, seed2Hash); err != nil {
		t.Fatalf("seed_002e_gex_recovery_and_cas_closure.json failed L2 lineage validation: %v", err)
	}
}

func TestValidatePsychoControlGraph(t *testing.T) {
	raw, err := os.ReadFile(filepath.Join("..", "docs", "psycho_control_graph.gex.json"))
	if err != nil {
		t.Fatalf("read psycho_control_graph.gex.json: %v", err)
	}
	var g Graph
	if err := json.Unmarshal(raw, &g); err != nil {
		t.Fatalf("unmarshal psycho_control_graph.gex.json: %v", err)
	}
	order, err := ValidateGraph(g)
	if err != nil {
		t.Fatalf("ValidateGraph(psycho_control_graph.gex.json): %v", err)
	}
	if len(order) != 7 || order[0] != "aegis_assurance_closure" || order[len(order)-1] != "independent_verifier_gate" {
		t.Fatalf("unexpected topological order: %v", order)
	}
}
