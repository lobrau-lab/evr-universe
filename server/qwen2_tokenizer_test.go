package main

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

const (
	evrQwenModelDir      = "/Users/tk/projects/models/evr-qwen"
	qwen2GoldenVecRelLoc = "testdata/qwen2_tokenizer_golden_v1.json"
)

func loadRealEvrQwenOrSkip(t *testing.T) *Qwen2Tokenizer {
	t.Helper()
	if _, err := os.Stat(filepath.Join(evrQwenModelDir, "tokenizer.json")); err != nil {
		t.Skipf("evr-qwen model not present at %s: %v", evrQwenModelDir, err)
	}
	// Guarantee zero Python/external subprocess reliance during native tokenizer load/run.
	t.Setenv("PATH", "")
	tok, err := LoadQwen2Tokenizer(evrQwenModelDir)
	if err != nil {
		t.Fatalf("LoadQwen2Tokenizer(%s): %v", evrQwenModelDir, err)
	}
	return tok
}

func TestQwen2TokenizerGoldenVectorParity(t *testing.T) {
	tok := loadRealEvrQwenOrSkip(t)
	ref, err := LoadQwen2GoldenVectors(qwen2GoldenVecRelLoc)
	if err != nil {
		t.Fatalf("LoadQwen2GoldenVectors: %v", err)
	}

	// Verify every single text vector individually so any first mismatch is pinpointed.
	for _, vec := range ref.TextVectors {
		gotIDs := tok.Encode(vec.Input)
		if !intSlicesEqual(gotIDs, vec.TokenIDs) {
			t.Fatalf("FIRST ENCODE MISMATCH on %q (%s):\n  input: %q\n  got  (%d): %v\n  want (%d): %v",
				vec.ID, vec.Category, vec.Input, len(gotIDs), gotIDs, len(vec.TokenIDs), vec.TokenIDs)
		}
		gotKeep := tok.Decode(gotIDs, false)
		if gotKeep != vec.DecodedKeepSpecial {
			t.Fatalf("FIRST DECODE(keep_special) MISMATCH on %q:\n  got : %q\n  want: %q", vec.ID, gotKeep, vec.DecodedKeepSpecial)
		}
		gotSkip := tok.Decode(gotIDs, true)
		if gotSkip != vec.DecodedSkipSpecial {
			t.Fatalf("FIRST DECODE(skip_special) MISMATCH on %q:\n  got : %q\n  want: %q", vec.ID, gotSkip, vec.DecodedSkipSpecial)
		}
		// Encode -> decode round-trip matches NFC normalized input.
		if gotKeep != vec.NormalizedNFC {
			t.Fatalf("ROUND-TRIP MISMATCH on %q: decoded %q != NFC %q", vec.ID, gotKeep, vec.NormalizedNFC)
		}
	}

	// Verify every chat-template vector (rendered prompt + exact token IDs).
	for _, cvec := range ref.ChatVectors {
		rendered, err := tok.ApplyChatTemplate(cvec.Messages, cvec.Tools, cvec.AddGenerationPrompt)
		if err != nil {
			t.Fatalf("ApplyChatTemplate(%q): %v", cvec.ID, err)
		}
		if rendered != cvec.Rendered {
			t.Fatalf("CHAT TEMPLATE TEXT MISMATCH on %q:\n--- GOT ---\n%s\n--- WANT ---\n%s", cvec.ID, rendered, cvec.Rendered)
		}
		gotIDs := tok.Encode(rendered)
		if !intSlicesEqual(gotIDs, cvec.TokenIDs) {
			t.Fatalf("CHAT TEMPLATE TOKEN MISMATCH on %q: got %d tokens, want %d tokens", cvec.ID, len(gotIDs), len(cvec.TokenIDs))
		}
	}

	// Verify compatibility summary and hard generation gate.
	compat := VerifyQwen2Tokenizer(tok, qwen2GoldenVecRelLoc)
	if compat.Status != TokenizerStatusVerified || !compat.EncodeParity || !compat.DecodeParity || !compat.ChatTemplateParity {
		t.Fatalf("expected verified compatibility result, got %+v", compat)
	}
	if err := CheckMLXNativeGenerationGate(tok, compat, DefaultEvrQwenTokenizerContract()); err != nil {
		t.Fatalf("expected generation gate prerequisites to pass for verified evr-qwen, got: %v", err)
	}

	t.Logf("PASS pure-go Qwen2 tokenizer: %d text vectors + %d chat vectors = %d total (100%% parity, hash=%s, backend=%s)",
		len(ref.TextVectors), len(ref.ChatVectors), len(ref.TextVectors)+len(ref.ChatVectors), compat.TokenizerHash, compat.TokenizerBackend)
}

func TestQwen2TokenizerErrorAndGateRejections(t *testing.T) {
	// 1. Missing tokenizer files.
	emptyDir := t.TempDir()
	if _, err := LoadQwen2Tokenizer(emptyDir); err == nil {
		t.Fatal("expected error for missing tokenizer files")
	}

	// 2. Invalid tokenizer JSON.
	badJSONDir := t.TempDir()
	_ = os.WriteFile(filepath.Join(badJSONDir, "tokenizer.json"), []byte(`{not valid`), 0o600)
	_ = os.WriteFile(filepath.Join(badJSONDir, "tokenizer_config.json"), []byte(`{}`), 0o600)
	_ = os.WriteFile(filepath.Join(badJSONDir, "config.json"), []byte(`{"vocab_size":152064}`), 0o600)
	if _, err := LoadQwen2Tokenizer(badJSONDir); err == nil {
		t.Fatal("expected error for invalid tokenizer.json")
	}

	// Use real tokenizer if present (or build a minimal valid one) for gate rejection tests.
	tok := loadRealEvrQwenOrSkip(t)
	verified := VerifyQwen2Tokenizer(tok, qwen2GoldenVecRelLoc)
	if verified.Status != TokenizerStatusVerified {
		t.Fatalf("precondition failed: %+v", verified)
	}

	// 3. Missing reference vectors file -> status == missing_reference and gate refuses.
	missingRef := VerifyQwen2Tokenizer(tok, filepath.Join(t.TempDir(), "nonexistent_vectors.json"))
	if missingRef.Status != TokenizerStatusMissingReference {
		t.Fatalf("expected missing_reference status, got %+v", missingRef)
	}
	if err := CheckMLXNativeGenerationGate(tok, missingRef, DefaultEvrQwenTokenizerContract()); err == nil || !IsNonFallbackError(err) {
		t.Fatalf("expected gate refusal on missing_reference, got %v", err)
	}

	// 4. Tokenizer hash mismatch -> gate refuses.
	badHashContract := DefaultEvrQwenTokenizerContract()
	badHashContract.ExpectedTokenizerHash = "sha256:0000000000000000000000000000000000000000000000000000000000000000"
	if err := CheckMLXNativeGenerationGate(tok, verified, badHashContract); err == nil || !strings.Contains(err.Error(), "hash") {
		t.Fatalf("expected gate refusal on tokenizer hash mismatch, got %v", err)
	}

	// 5. Vocabulary size mismatch -> gate refuses.
	badVocabContract := DefaultEvrQwenTokenizerContract()
	badVocabContract.ExpectedVocabSize = 32000
	if err := CheckMLXNativeGenerationGate(tok, verified, badVocabContract); err == nil || !strings.Contains(err.Error(), "vocab_size") {
		t.Fatalf("expected gate refusal on vocab_size mismatch, got %v", err)
	}

	// 6. Special-token mismatch -> gate refuses.
	badSpecialContract := DefaultEvrQwenTokenizerContract()
	badSpecialContract.ExpectedImEndID = 999999
	if err := CheckMLXNativeGenerationGate(tok, verified, badSpecialContract); err == nil || !strings.Contains(err.Error(), "special token") {
		t.Fatalf("expected gate refusal on special-token mismatch, got %v", err)
	}

	// 7. Chat-template parity mismatch -> gate refuses.
	badChatCompat := verified
	badChatCompat.ChatTemplateParity = false
	badChatCompat.Status = TokenizerStatusMismatch
	badChatCompat.FailureReason = "chat template mismatch"
	if err := CheckMLXNativeGenerationGate(tok, badChatCompat, DefaultEvrQwenTokenizerContract()); err == nil || !strings.Contains(err.Error(), "mismatch") {
		t.Fatalf("expected gate refusal on chat-template mismatch, got %v", err)
	}
}
