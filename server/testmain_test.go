package main

import (
	"os"
	"path/filepath"
	"testing"
)

// TestMain isolates every EVR telemetry, cache, auth, and state file path into
// a per-run temporary directory so `go test ./server/...` can never pollute the
// live ~/.evr/ ledger on disk.
func TestMain(m *testing.M) {
	tmp, err := os.MkdirTemp("", "evr-server-test-*")
	if err != nil {
		panic(err)
	}
	defer os.RemoveAll(tmp)

	envFiles := map[string]string{
		"EVR_AGENT_EVENTS_FILE":   filepath.Join(tmp, "agent_events.jsonl"),
		"EVR_TELEMETRY_FILE":      filepath.Join(tmp, "interactions.jsonl"),
		"EVR_OUTCOMES_FILE":       filepath.Join(tmp, "outcomes.jsonl"),
		"EVR_SCORES_FILE":         filepath.Join(tmp, "scores.jsonl"),
		"EVR_PROMOTED_RULES_FILE": filepath.Join(tmp, "promoted_rules.json"),
		"EVR_CACHE_FILE":          filepath.Join(tmp, "responses.json"),
		"EVR_UMECP_STATE_FILE":    filepath.Join(tmp, "umecp_state.json"),
	}
	for k, v := range envFiles {
		_ = os.Setenv(k, v)
	}

	os.Exit(m.Run())
}
