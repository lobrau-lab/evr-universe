package main

// Provider adapters deliberately use only the Go standard library. Any local
// or remote runtime that speaks the OpenAI request/response shape can be
// registered without importing its SDK or embedding its model code here.

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"sync"
	"time"
)

const maxProviderResponseBytes = 8 << 20

type ModelInfo struct {
	ID       string `json:"id"`
	Provider string `json:"owned_by"`
	Object   string `json:"object"`
}

type ProviderSpec struct {
	ID             string            `json:"id"`
	Kind           string            `json:"kind"`
	Model          string            `json:"model"`
	BaseURL        string            `json:"base_url"`
	ChatPath       string            `json:"chat_path"`
	EmbeddingsPath string            `json:"embeddings_path"`
	APIKey         string            `json:"api_key"`
	APIKeyEnv      string            `json:"api_key_env"`
	Headers        map[string]string `json:"headers"`
	Command        string            `json:"command"`
	Args           []string          `json:"args"`
	TimeoutSeconds int               `json:"timeout_seconds"`
}

type providerConfig struct {
	Providers []ProviderSpec `json:"providers"`
}

type ProviderRegistry struct {
	mu        sync.RWMutex
	models    map[string]BackendEngine
	owners    map[string]string
	defaultID string
}

func NewProviderRegistry(defaultID string, defaultBackend BackendEngine) *ProviderRegistry {
	r := &ProviderRegistry{models: make(map[string]BackendEngine), owners: make(map[string]string), defaultID: defaultID}
	if defaultBackend != nil {
		r.Register(defaultID, "builtin", defaultBackend)
	}
	return r
}

func (r *ProviderRegistry) Register(id, provider string, backend BackendEngine) error {
	id = strings.TrimSpace(id)
	if id == "" || backend == nil {
		return errors.New("provider ID and backend are required")
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	if _, exists := r.models[id]; exists {
		return fmt.Errorf("model %q is already registered", id)
	}
	r.models[id] = backend
	r.owners[id] = provider
	return nil
}

func (r *ProviderRegistry) Get(id string) (BackendEngine, bool) {
	r.mu.RLock()
	defer r.mu.RUnlock()
	if id == "" {
		id = r.defaultID
	}
	backend, ok := r.models[id]
	return backend, ok
}

func (r *ProviderRegistry) DefaultID() string {
	r.mu.RLock()
	defer r.mu.RUnlock()
	return r.defaultID
}

func (r *ProviderRegistry) SetDefault(id string) error {
	r.mu.Lock()
	defer r.mu.Unlock()
	if _, ok := r.models[id]; !ok {
		return fmt.Errorf("default model %q is not registered", id)
	}
	r.defaultID = id
	return nil
}

func (r *ProviderRegistry) Models() []ModelInfo {
	r.mu.RLock()
	defer r.mu.RUnlock()
	models := make([]ModelInfo, 0, len(r.models))
	for id, provider := range r.owners {
		models = append(models, ModelInfo{ID: id, Provider: provider, Object: "model"})
	}
	return models
}

func LoadProviderConfig(path string, registry *ProviderRegistry) error {
	if path == "" {
		return nil
	}
	data, err := os.ReadFile(filepath.Clean(path))
	if err != nil {
		return fmt.Errorf("read provider config: %w", err)
	}
	var config providerConfig
	if err := json.Unmarshal(data, &config); err != nil {
		return fmt.Errorf("parse provider config: %w", err)
	}
	for _, spec := range config.Providers {
		backend, err := NewProviderBackend(spec)
		if err != nil {
			return fmt.Errorf("provider %q: %w", spec.ID, err)
		}
		if err := registry.Register(spec.ID, spec.ID, backend); err != nil {
			return err
		}
	}
	return nil
}

func NewProviderBackend(spec ProviderSpec) (BackendEngine, error) {
	if spec.APIKey == "" && spec.APIKeyEnv != "" {
		spec.APIKey = os.Getenv(spec.APIKeyEnv)
	}
	kind := strings.ToLower(strings.TrimSpace(spec.Kind))
	switch kind {
	case "openai", "openai-compatible", "http":
		return NewOpenAIHTTPBackend(spec)
	case "command", "process":
		return NewCommandBackend(spec)
	default:
		return nil, fmt.Errorf("unsupported provider kind %q", spec.Kind)
	}
}

type OpenAIHTTPBackend struct {
	client         *http.Client
	baseURL        string
	chatPath       string
	embeddingsPath string
	model          string
	apiKey         string
	headers        map[string]string
}

func NewOpenAIHTTPBackend(spec ProviderSpec) (*OpenAIHTTPBackend, error) {
	if strings.TrimSpace(spec.ID) == "" || strings.TrimSpace(spec.BaseURL) == "" || strings.TrimSpace(spec.Model) == "" {
		return nil, errors.New("HTTP provider requires id, base_url, and model")
	}
	timeout := 120 * time.Second
	if spec.TimeoutSeconds > 0 {
		timeout = time.Duration(spec.TimeoutSeconds) * time.Second
	}
	base := strings.TrimRight(spec.BaseURL, "/")
	chatPath := spec.ChatPath
	if chatPath == "" {
		chatPath = "/v1/chat/completions"
	}
	embeddingsPath := spec.EmbeddingsPath
	if embeddingsPath == "" {
		embeddingsPath = "/v1/embeddings"
	}
	return &OpenAIHTTPBackend{client: &http.Client{Timeout: timeout}, baseURL: base, chatPath: chatPath, embeddingsPath: embeddingsPath, model: spec.Model, apiKey: spec.APIKey, headers: spec.Headers}, nil
}

func (b *OpenAIHTTPBackend) Generate(ctx context.Context, messages []Message) (string, error) {
	res, err := b.GenerateChat(ctx, messages, GenerateOptions{Temperature: -1}, nil)
	return res.Content, err
}

func (b *OpenAIHTTPBackend) GenerateChat(ctx context.Context, messages []Message, opts GenerateOptions, tools json.RawMessage) (ChatResult, error) {
	request := map[string]any{"model": b.model, "messages": messages, "stream": false}
	if opts.MaxTokens > 0 {
		request["max_tokens"] = opts.MaxTokens
	}
	if opts.Temperature >= 0 {
		request["temperature"] = opts.Temperature
	}
	if len(tools) > 0 && string(tools) != "null" {
		request["tools"] = tools
	}
	var response struct {
		Choices []struct {
			Message struct {
				Content   string          `json:"content"`
				ToolCalls json.RawMessage `json:"tool_calls,omitempty"`
			} `json:"message"`
			Text string `json:"text"`
		} `json:"choices"`
	}
	if err := b.postJSON(ctx, b.chatPath, request, &response); err != nil {
		return ChatResult{}, err
	}
	if len(response.Choices) == 0 {
		return ChatResult{}, errors.New("provider returned no choices")
	}
	content := response.Choices[0].Message.Content
	if content == "" {
		content = response.Choices[0].Text
	}
	return ChatResult{Content: content, ToolCalls: response.Choices[0].Message.ToolCalls}, nil
}

func (b *OpenAIHTTPBackend) Embed(ctx context.Context, inputs []string) ([][]float32, error) {
	request := map[string]any{"model": b.model, "input": inputs}
	var response struct {
		Data []struct {
			Embedding []float32 `json:"embedding"`
			Index     int       `json:"index"`
		} `json:"data"`
	}
	if err := b.postJSON(ctx, b.embeddingsPath, request, &response); err != nil {
		return nil, err
	}
	if len(response.Data) == 0 {
		return nil, errors.New("provider returned no embeddings")
	}
	result := make([][]float32, len(response.Data))
	for _, item := range response.Data {
		if item.Index < 0 || item.Index >= len(result) {
			return nil, errors.New("provider returned an invalid embedding index")
		}
		result[item.Index] = item.Embedding
	}
	return result, nil
}

func (b *OpenAIHTTPBackend) postJSON(ctx context.Context, path string, request, response any) error {
	body, err := json.Marshal(request)
	if err != nil {
		return err
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, b.baseURL+path, bytes.NewReader(body))
	if err != nil {
		return err
	}
	req.Header.Set("Content-Type", "application/json")
	if b.apiKey != "" {
		req.Header.Set("Authorization", "Bearer "+b.apiKey)
	}
	for key, value := range b.headers {
		req.Header.Set(key, value)
	}
	resp, err := b.client.Do(req)
	if err != nil {
		return fmt.Errorf("provider request: %w", err)
	}
	defer resp.Body.Close()
	limited := io.LimitReader(resp.Body, maxProviderResponseBytes+1)
	data, err := io.ReadAll(limited)
	if err != nil {
		return err
	}
	if len(data) > maxProviderResponseBytes {
		return errors.New("provider response exceeded size limit")
	}
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		return fmt.Errorf("provider returned HTTP %d", resp.StatusCode)
	}
	if err := json.Unmarshal(data, response); err != nil {
		return fmt.Errorf("decode provider response: %w", err)
	}
	return nil
}

func (b *OpenAIHTTPBackend) Snapshot() ([]byte, error) {
	return nil, errors.New("HTTP providers do not expose snapshots")
}
func (b *OpenAIHTTPBackend) Restore([]byte) error {
	return errors.New("HTTP providers do not expose snapshots")
}

type CommandBackend struct {
	command string
	args    []string
	timeout time.Duration
}

func NewCommandBackend(spec ProviderSpec) (*CommandBackend, error) {
	if strings.TrimSpace(spec.ID) == "" || strings.TrimSpace(spec.Command) == "" {
		return nil, errors.New("command provider requires id and command")
	}
	timeout := 120 * time.Second
	if spec.TimeoutSeconds > 0 {
		timeout = time.Duration(spec.TimeoutSeconds) * time.Second
	}
	return &CommandBackend{command: spec.Command, args: append([]string(nil), spec.Args...), timeout: timeout}, nil
}

type commandRequest struct {
	Operation   string          `json:"operation"`
	Model       string          `json:"model,omitempty"`
	Messages    []Message       `json:"messages,omitempty"`
	Inputs      []string        `json:"inputs,omitempty"`
	Tools       json.RawMessage `json:"tools,omitempty"`
	MaxTokens   int             `json:"max_tokens,omitempty"`
	Temperature *float64        `json:"temperature,omitempty"`
}

type commandResponse struct {
	Content   string          `json:"content,omitempty"`
	ToolCalls json.RawMessage `json:"tool_calls,omitempty"`
	Embedding []float32       `json:"embedding,omitempty"`
	Data      [][]float32     `json:"data,omitempty"`
}

func (b *CommandBackend) call(ctx context.Context, request commandRequest) (commandResponse, error) {
	ctx, cancel := context.WithTimeout(ctx, b.timeout)
	defer cancel()
	body, err := json.Marshal(request)
	if err != nil {
		return commandResponse{}, err
	}
	cmd := exec.CommandContext(ctx, b.command, b.args...)
	cmd.Stdin = bytes.NewReader(body)
	output, err := cmd.Output()
	if err != nil {
		if ctx.Err() != nil {
			return commandResponse{}, ctx.Err()
		}
		return commandResponse{}, fmt.Errorf("provider command failed: %w", err)
	}
	if len(output) > maxProviderResponseBytes {
		return commandResponse{}, errors.New("provider command response exceeded size limit")
	}
	var response commandResponse
	if err := json.Unmarshal(output, &response); err != nil {
		return commandResponse{}, fmt.Errorf("decode provider command response: %w", err)
	}
	return response, nil
}

func (b *CommandBackend) Generate(ctx context.Context, messages []Message) (string, error) {
	response, err := b.call(ctx, commandRequest{Operation: "chat", Messages: messages})
	return response.Content, err
}

func (b *CommandBackend) GenerateChat(ctx context.Context, messages []Message, opts GenerateOptions, tools json.RawMessage) (ChatResult, error) {
	req := commandRequest{Operation: "chat", Messages: messages, Tools: tools, MaxTokens: opts.MaxTokens}
	if opts.Temperature >= 0 {
		temp := opts.Temperature
		req.Temperature = &temp
	}
	response, err := b.call(ctx, req)
	return ChatResult{Content: response.Content, ToolCalls: response.ToolCalls}, err
}

func (b *CommandBackend) Embed(ctx context.Context, inputs []string) ([][]float32, error) {
	response, err := b.call(ctx, commandRequest{Operation: "embeddings", Inputs: inputs})
	if err != nil {
		return nil, err
	}
	if len(response.Data) > 0 {
		return response.Data, nil
	}
	if len(inputs) == 1 && response.Embedding != nil {
		return [][]float32{response.Embedding}, nil
	}
	return nil, errors.New("provider command returned no embeddings")
}

func (b *CommandBackend) Snapshot() ([]byte, error) {
	return nil, errors.New("command providers do not expose snapshots")
}
func (b *CommandBackend) Restore([]byte) error {
	return errors.New("command providers do not expose snapshots")
}
