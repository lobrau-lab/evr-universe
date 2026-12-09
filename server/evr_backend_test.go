//go:build darwin && cgo && evr

package main

import (
	"context"
	"os"
	"reflect"
	"testing"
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
