package main

import "testing"

func TestFallbackCandidatesExcludesNonChatEmbedAndRouterProviders(t *testing.T) {
	reg := NewProviderRegistry("llamacpp/EvrQwenHeretic", promoterStubBackend{reply: "primary"})
	reg.Register("evr/ane-embed", "command", &CommandBackend{command: "/bin/true", memoryMB: 120, specID: "evr/ane-embed"})
	reg.Register("evr/ane-router", "command", &CommandBackend{command: "/bin/true", memoryMB: 16, specID: "evr/ane-router"})
	reg.Register("EVR-LUNI", "command", &CommandBackend{command: "/bin/true", memoryMB: 9081, specID: "EVR-LUNI"})

	cands := reg.FallbackCandidates("llamacpp/EvrQwenHeretic", false)
	for _, id := range cands {
		if id == "evr/ane-embed" || id == "evr/ane-router" {
			t.Fatalf("non-chat provider %q must never appear in chat fallback candidates: %v", id, cands)
		}
	}
	if len(cands) != 1 || cands[0] != "EVR-LUNI" {
		t.Fatalf("expected only [EVR-LUNI] as chat fallback candidate, got %v", cands)
	}
}
