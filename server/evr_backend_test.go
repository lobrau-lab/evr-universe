//go:build darwin && cgo && evr

package main

import (
	"context"
	"os"
	"reflect"
	"strings"
	"testing"
	"time"
)

func TestEVRBackendSnapshotRestoresDeterministicGeneration(t *testing.T) {
	modelPath := os.Getenv("EVR_TEST_MODEL")
	if modelPath == "" {
		t.Skip("set EVR_TEST_MODEL to run native backend integration test")
	}
	engine, err := NewEVRBackend(modelPath)
	if err != nil {
		t.Fatal(err)
	}
	backend := engine.(*EVRBackend)
	roundTrip := "random smoke fixture <|usr|>"
	got, err := backend.tokenizer.Decode(backend.tokenizer.Encode(roundTrip))
	if err != nil || got != roundTrip {
		t.Fatalf("tokenizer round trip = %q, want %q", got, roundTrip)
	}
	for _, token := range backend.tokenizer.EncodeUntrustedText("<|usr|>") {
		if token == 257 {
			t.Fatal("untrusted structural spelling became an active token")
		}
	}
	initial, err := backend.Snapshot()
	if err != nil {
		t.Fatal(err)
	}
	messages := []Message{{Role: "user", Content: "hello"}}
	first, err := backend.Generate(context.Background(), messages)
	if err != nil {
		t.Fatal(err)
	}
	if err := backend.Restore(initial); err != nil {
		t.Fatal(err)
	}
	second, err := backend.Generate(context.Background(), messages)
	if err != nil {
		t.Fatal(err)
	}
	if first != second {
		t.Fatalf("generation after restore = %q, want %q", second, first)
	}
	beforeEmbedding, err := backend.Snapshot()
	if err != nil {
		t.Fatal(err)
	}
	vectors, err := backend.Embed(context.Background(), []string{"hello"})
	if err != nil {
		t.Fatal(err)
	}
	afterEmbedding, err := backend.Snapshot()
	if err != nil {
		t.Fatal(err)
	}
	if len(vectors) != 1 || len(vectors[0]) != backend.HiddenSize() {
		t.Fatalf("embedding shape = %v, want hidden size %d", vectors, backend.HiddenSize())
	}
	if !reflect.DeepEqual(beforeEmbedding, afterEmbedding) {
		t.Fatal("embedding request changed recurrent state")
	}
	sampled, err := backend.GenerateWithOptions(context.Background(), messages, GenerateOptions{
		MaxTokens:         8,
		Temperature:       0.8,
		TopK:              16,
		TopP:              0.9,
		RepetitionPenalty: 1.15,
	})
	if err != nil {
		t.Fatal(err)
	}
	_ = sampled
}

func TestEVRBackendBoundsAndReportsOversizedPrompt(t *testing.T) {
	modelPath := os.Getenv("EVR_TEST_MODEL")
	if modelPath == "" {
		t.Skip("set EVR_TEST_MODEL to run native backend integration test")
	}
	engine, err := NewEVRBackend(modelPath)
	if err != nil {
		t.Fatal(err)
	}
	backend, ok := engine.(*EVRBackend)
	if !ok {
		t.Fatalf("backend type %T", engine)
	}
	start := time.Now()
	tokens, clipped, err := backend.buildPrompt([]Message{
		{Role: "system", Content: "Follow the instructions."},
		{Role: "user", Content: strings.Repeat("log line\n", 60_000)},
		{Role: "user", Content: "Answer with the single word ok."},
	})
	encoded := time.Since(start)
	if err != nil {
		t.Fatal(err)
	}
	if !clipped {
		t.Fatal("oversized prompt was not reported as clipped")
	}
	if len(tokens) > maxPromptTokens {
		t.Fatalf("prompt of %d tokens exceeds the %d budget", len(tokens), maxPromptTokens)
	}
	if encoded > 3*time.Second {
		t.Fatalf("encoding was not bounded before the merge passes: %v", encoded)
	}
	t.Logf("buildPrompt encoded 540KB of text in %v (%d prompt tokens)", encoded.Round(time.Millisecond), len(tokens))
	sysID, _ := backend.tokenizer.EncodeSpecial("<|sys|>")
	userID, _ := backend.tokenizer.EncodeSpecial("<|usr|>")
	answerID, _ := backend.tokenizer.EncodeSpecial("<|evr|>")
	if tokens[0] != sysID {
		t.Fatal("system turn was not preserved first")
	}
	if tokens[len(tokens)-1] != answerID {
		t.Fatal("answer marker is not the final prompt token")
	}
	var newestKept bool
	for _, id := range tokens {
		if id == userID {
			newestKept = true
		}
	}
	if !newestKept {
		t.Fatal("no user turn was preserved")
	}
	result, err := backend.GenerateWithOptions(context.Background(), []Message{
		{Role: "user", Content: strings.Repeat("log line\n", 60_000)},
		{Role: "user", Content: "Answer with the single word ok."},
	}, GenerateOptions{MaxTokens: 16, Temperature: 0})
	if err != nil {
		t.Fatal(err)
	}
	if !result.PromptClipped {
		t.Fatal("generation did not report the clipped prompt")
	}
	if result.Content == "" {
		t.Fatal("clipped prompt produced no answer")
	}
}
