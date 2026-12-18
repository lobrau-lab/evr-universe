package main

import (
	"context"
	"crypto/sha256"
	"encoding/json"
)

type Message struct {
	Role       string          `json:"role"`
	Content    string          `json:"content"`
	Name       string          `json:"name,omitempty"`
	ToolCallID string          `json:"tool_call_id,omitempty"`
	ToolCalls  json.RawMessage `json:"tool_calls,omitempty"`
}

type GenerateOptions struct {
	MaxTokens         int
	Temperature       float64
	TopK              int
	TopP              float64
	RepetitionPenalty float64
}

type ChatResult struct {
	Content          string          `json:"content,omitempty"`
	ToolCalls        json.RawMessage `json:"tool_calls,omitempty"`
	PromptTokens     int             `json:"prompt_tokens,omitempty"`
	CompletionTokens int             `json:"completion_tokens,omitempty"`
	CachedTokens     int             `json:"cached_tokens,omitempty"`
	TTFTMS           float64         `json:"ttft_ms,omitempty"`
	ITLMS            float64         `json:"itl_ms,omitempty"`
	// Truncated reports that generation stopped because it hit the output
	// token limit rather than finishing, so the API can say "length".
	Truncated bool `json:"-"`
	// PromptClipped reports that the context window could not hold the whole
	// conversation, so older content was dropped before inference.
	PromptClipped bool `json:"-"`
}

type StreamChunk struct {
	DeltaContent string
	ToolCalls    json.RawMessage
	FinishReason string
}

type StreamingBackend interface {
	GenerateChatStream(ctx context.Context, messages []Message, opts GenerateOptions, tools json.RawMessage, onChunk func(StreamChunk) error) (ChatResult, error)
}

type BackendEngine interface {
	Generate(context.Context, []Message) (string, error)
	Embed(context.Context, []string) ([][]float32, error)
	Snapshot() ([]byte, error)
	Restore([]byte) error
}

type SamplingBackend interface {
	GenerateWithOptions(context.Context, []Message, GenerateOptions) (ChatResult, error)
}

type ToolBackend interface {
	GenerateChat(context.Context, []Message, GenerateOptions, json.RawMessage) (ChatResult, error)
}

// EchoEngine is a deterministic placeholder; it does not execute actions.
type EchoEngine struct{}

func (EchoEngine) Generate(_ context.Context, messages []Message) (string, error) {
	for i := len(messages) - 1; i >= 0; i-- {
		if messages[i].Role == "user" {
			return messages[i].Content, nil
		}
	}
	return "", nil
}

func (EchoEngine) Embed(_ context.Context, inputs []string) ([][]float32, error) {
	vectors := make([][]float32, len(inputs))
	for i, input := range inputs {
		sum := sha256.Sum256([]byte(input))
		vector := make([]float32, 16)
		for j := range vector {
			vector[j] = float32(sum[j])/127.5 - 1
		}
		vectors[i] = vector
	}
	return vectors, nil
}

func (EchoEngine) Snapshot() ([]byte, error) { return []byte(`{}`), nil }

func (EchoEngine) Restore(state []byte) error {
	var value map[string]json.RawMessage
	return json.Unmarshal(state, &value)
}
