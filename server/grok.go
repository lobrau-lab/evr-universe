package main

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"strings"
	"sync"
	"time"
)

const (
	grokDefaultTimeout         = 3600 * time.Second
	grokDefaultMaxOutput       = 128000
	grokMaxAllowedTokens       = 128000
	grokMaxTextBytes           = 4 << 20
	grokMaxResponseBytes       = 16 << 20
	grokSessionCacheMax        = 256
	grokDefaultReasoningEffort = "xhigh"
)

func isGrokProvider(spec ProviderSpec) bool {
	return isGrokModelID(spec.ID) || isGrokModelID(spec.Model)
}

func isGrokModelID(id string) bool {
	low := strings.ToLower(strings.TrimSpace(id))
	return strings.HasPrefix(low, "spacexsi/") || strings.Contains(low, "grok")
}

func grokTokenLimit(modelID string) int {
	if isGrokModelID(modelID) {
		return grokMaxAllowedTokens
	}
	return maxAllowedTokens
}

func grokTextLimit(modelID string) int {
	if isGrokModelID(modelID) {
		return grokMaxTextBytes
	}
	return maxTextBytes
}

func grokReasoningEffort() string {
	return grokDefaultReasoningEffort
}

type grokSessionState struct {
	prevResponseID  string
	requestMessages []Message
	assistant       Message
	tools           json.RawMessage
	updatedAt       time.Time
}

// GrokSessionCache keeps Responses API continuation state so Chat Completions
// clients can reuse previous_response_id, encrypted reasoning, and prompt cache.
type GrokSessionCache struct {
	mu       sync.Mutex
	sessions map[string]*grokSessionState
}

func NewGrokSessionCache() *GrokSessionCache {
	return &GrokSessionCache{sessions: make(map[string]*grokSessionState)}
}

func grokCacheKey(ctx context.Context, model string) string {
	session := sessionIDFromContext(ctx)
	if session == "" {
		session = "default"
	}
	return session + ":" + strings.TrimSpace(model)
}

func (c *GrokSessionCache) lookup(key string) (grokSessionState, bool) {
	if c == nil {
		return grokSessionState{}, false
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	state, ok := c.sessions[key]
	if !ok || state == nil {
		return grokSessionState{}, false
	}
	return *state, true
}

func (c *GrokSessionCache) store(key string, state grokSessionState) {
	if c == nil || key == "" || state.prevResponseID == "" {
		return
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.sessions == nil {
		c.sessions = make(map[string]*grokSessionState)
	}
	if _, exists := c.sessions[key]; !exists {
		for len(c.sessions) >= grokSessionCacheMax {
			var oldestKey string
			var oldest time.Time
			for k, v := range c.sessions {
				if oldestKey == "" || v.updatedAt.Before(oldest) {
					oldestKey = k
					oldest = v.updatedAt
				}
			}
			if oldestKey == "" {
				break
			}
			delete(c.sessions, oldestKey)
		}
	}
	copied := state
	copied.requestMessages = append([]Message(nil), state.requestMessages...)
	copied.updatedAt = time.Now()
	c.sessions[key] = &copied
}

func grokContinuationSuffix(prev grokSessionState, messages []Message, tools json.RawMessage) ([]Message, bool) {
	if prev.prevResponseID == "" || len(prev.requestMessages) == 0 {
		return nil, false
	}
	if !bytes.Equal(bytes.TrimSpace(prev.tools), bytes.TrimSpace(tools)) {
		return nil, false
	}
	prefixLen := len(prev.requestMessages) + 1
	if len(messages) <= prefixLen {
		return nil, false
	}
	if !grokMessagesEqual(messages[:len(prev.requestMessages)], prev.requestMessages) {
		return nil, false
	}
	if !grokMessageEqual(messages[len(prev.requestMessages)], prev.assistant) {
		return nil, false
	}
	return messages[prefixLen:], true
}

func grokMessagesEqual(a, b []Message) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if !grokMessageEqual(a[i], b[i]) {
			return false
		}
	}
	return true
}

func grokMessageEqual(a, b Message) bool {
	return a.Role == b.Role && a.Content == b.Content && a.Name == b.Name && a.ToolCallID == b.ToolCallID && bytes.Equal(bytes.TrimSpace(a.ToolCalls), bytes.TrimSpace(b.ToolCalls))
}

type GrokResponsesBackend struct {
	client  *http.Client
	baseURL string
	model   string
	apiKey  string
	headers map[string]string
	cache   *GrokSessionCache
}

func NewGrokResponsesBackend(spec ProviderSpec) (*GrokResponsesBackend, error) {
	if strings.TrimSpace(spec.ID) == "" || strings.TrimSpace(spec.BaseURL) == "" || strings.TrimSpace(spec.Model) == "" {
		return nil, errors.New("Grok provider requires id, base_url, and model")
	}
	timeout := grokDefaultTimeout
	if spec.TimeoutSeconds > 0 {
		timeout = time.Duration(spec.TimeoutSeconds) * time.Second
	}
	base := normalizeOpenAIBaseURL(spec.BaseURL, "/v1/responses")
	return &GrokResponsesBackend{
		client:  &http.Client{Timeout: timeout},
		baseURL: base,
		model:   spec.Model,
		apiKey:  spec.APIKey,
		headers: spec.Headers,
		cache:   NewGrokSessionCache(),
	}, nil
}

func (b *GrokResponsesBackend) Generate(ctx context.Context, messages []Message) (string, error) {
	res, err := b.GenerateChat(ctx, messages, GenerateOptions{Temperature: -1}, nil)
	return res.Content, err
}

func (b *GrokResponsesBackend) GenerateWithOptions(ctx context.Context, messages []Message, opts GenerateOptions) (ChatResult, error) {
	return b.GenerateChat(ctx, messages, opts, nil)
}

func (b *GrokResponsesBackend) GenerateChat(ctx context.Context, messages []Message, opts GenerateOptions, tools json.RawMessage) (ChatResult, error) {
	return b.complete(ctx, messages, opts, tools, false, nil)
}

func (b *GrokResponsesBackend) GenerateChatStream(ctx context.Context, messages []Message, opts GenerateOptions, tools json.RawMessage, onChunk func(StreamChunk) error) (ChatResult, error) {
	return b.complete(ctx, messages, opts, tools, true, onChunk)
}

func (b *GrokResponsesBackend) complete(ctx context.Context, messages []Message, opts GenerateOptions, tools json.RawMessage, stream bool, onChunk func(StreamChunk) error) (ChatResult, error) {
	cacheKey := grokCacheKey(ctx, b.model)
	prev, hasPrev := b.cache.lookup(cacheKey)
	inputMessages := messages
	prevID := ""
	if hasPrev {
		if suffix, ok := grokContinuationSuffix(prev, messages, tools); ok {
			inputMessages = suffix
			prevID = prev.prevResponseID
		}
	}
	result, responseID, err := b.doRequest(ctx, inputMessages, opts, tools, stream, onChunk, prevID, cacheKey)
	if err != nil && prevID != "" && result.Content == "" && !hasToolCalls(result.ToolCalls) {
		result, responseID, err = b.doRequest(ctx, messages, opts, tools, stream, onChunk, "", cacheKey)
	}
	if err != nil {
		return result, err
	}
	if responseID != "" {
		b.cache.store(cacheKey, grokSessionState{
			prevResponseID:  responseID,
			requestMessages: messages,
			assistant: Message{
				Role:      "assistant",
				Content:   result.Content,
				ToolCalls: result.ToolCalls,
			},
			tools: tools,
		})
	}
	return result, nil
}

func (b *GrokResponsesBackend) doRequest(ctx context.Context, messages []Message, opts GenerateOptions, tools json.RawMessage, stream bool, onChunk func(StreamChunk) error, prevID, cacheKey string) (ChatResult, string, error) {
	payload, err := b.buildRequest(messages, opts, tools, stream, prevID, cacheKey)
	if err != nil {
		return ChatResult{}, "", err
	}
	body, err := json.Marshal(payload)
	if err != nil {
		return ChatResult{}, "", err
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, b.baseURL+"/v1/responses", bytes.NewReader(body))
	if err != nil {
		return ChatResult{}, "", err
	}
	req.Header.Set("Content-Type", "application/json")
	if stream {
		req.Header.Set("Accept", "text/event-stream")
	}
	if b.apiKey != "" {
		req.Header.Set("Authorization", "Bearer "+b.apiKey)
	}
	req.Header.Set("x-grok-conv-id", cacheKey)
	for k, v := range b.headers {
		req.Header.Set(k, v)
	}
	started := time.Now()
	resp, err := b.client.Do(req)
	if err != nil {
		return ChatResult{}, "", err
	}
	defer resp.Body.Close()
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		raw, _ := io.ReadAll(io.LimitReader(resp.Body, 4096))
		return ChatResult{}, "", fmt.Errorf("upstream HTTP %d: %s", resp.StatusCode, strings.TrimSpace(string(raw)))
	}
	if stream {
		return b.readStream(resp.Body, started, onChunk)
	}
	limited := io.LimitReader(resp.Body, grokMaxResponseBytes+1)
	data, err := io.ReadAll(limited)
	if err != nil {
		return ChatResult{}, "", err
	}
	if len(data) > grokMaxResponseBytes {
		return ChatResult{}, "", errors.New("provider response exceeded size limit")
	}
	return parseGrokResponse(data)
}

func (b *GrokResponsesBackend) buildRequest(messages []Message, opts GenerateOptions, tools json.RawMessage, stream bool, prevID, cacheKey string) (map[string]any, error) {
	input, err := grokInputFromMessages(messages)
	if err != nil {
		return nil, err
	}
	maxOut := grokDefaultMaxOutput
	if opts.MaxTokens > 0 {
		maxOut = opts.MaxTokens
	}
	req := map[string]any{
		"model":             b.model,
		"input":             input,
		"stream":            stream,
		"store":             true,
		"include":           []string{"reasoning.encrypted_content"},
		"reasoning":         map[string]any{"effort": grokReasoningEffort()},
		"prompt_cache_key":  cacheKey,
		"max_output_tokens": maxOut,
	}
	if prevID != "" {
		req["previous_response_id"] = prevID
	}
	if opts.Temperature >= 0 {
		req["temperature"] = opts.Temperature
	}
	if opts.TopP > 0 {
		req["top_p"] = opts.TopP
	}
	if converted, err := grokToolsFromOpenAI(tools); err != nil {
		return nil, err
	} else if len(converted) > 0 {
		req["tools"] = converted
	}
	return req, nil
}

func grokInputFromMessages(messages []Message) ([]map[string]any, error) {
	out := make([]map[string]any, 0, len(messages))
	for _, msg := range messages {
		switch msg.Role {
		case "tool":
			if strings.TrimSpace(msg.ToolCallID) == "" {
				return nil, errors.New("tool message missing tool_call_id")
			}
			out = append(out, map[string]any{
				"type":    "function_call_output",
				"call_id": msg.ToolCallID,
				"output":  msg.Content,
			})
		case "assistant":
			if hasToolCalls(msg.ToolCalls) {
				calls, err := grokFunctionCallsFromOpenAI(msg.ToolCalls)
				if err != nil {
					return nil, err
				}
				out = append(out, calls...)
			}
			if strings.TrimSpace(msg.Content) != "" {
				out = append(out, map[string]any{"role": "assistant", "content": msg.Content})
			}
		default:
			role := msg.Role
			if role == "developer" {
				role = "system"
			}
			out = append(out, map[string]any{"role": role, "content": msg.Content})
		}
	}
	return out, nil
}

func grokFunctionCallsFromOpenAI(raw json.RawMessage) ([]map[string]any, error) {
	var calls []struct {
		ID        string `json:"id"`
		CallID    string `json:"call_id"`
		Type      string `json:"type"`
		Name      string `json:"name"`
		Arguments string `json:"arguments"`
		Function  struct {
			Name      string `json:"name"`
			Arguments string `json:"arguments"`
		} `json:"function"`
	}
	if err := json.Unmarshal(raw, &calls); err != nil {
		return nil, fmt.Errorf("decode tool_calls: %w", err)
	}
	out := make([]map[string]any, 0, len(calls))
	for _, call := range calls {
		id := call.ID
		if id == "" {
			id = call.CallID
		}
		name := call.Function.Name
		if name == "" {
			name = call.Name
		}
		args := call.Function.Arguments
		if args == "" {
			args = call.Arguments
		}
		out = append(out, map[string]any{
			"type":      "function_call",
			"call_id":   id,
			"name":      name,
			"arguments": args,
		})
	}
	return out, nil
}

func grokToolsFromOpenAI(raw json.RawMessage) ([]map[string]any, error) {
	if len(raw) == 0 || string(raw) == "null" {
		return nil, nil
	}
	var tools []map[string]any
	if err := json.Unmarshal(raw, &tools); err != nil {
		return nil, fmt.Errorf("decode tools: %w", err)
	}
	out := make([]map[string]any, 0, len(tools))
	for _, tool := range tools {
		if fn, ok := tool["function"].(map[string]any); ok {
			converted := map[string]any{"type": "function"}
			if name, ok := fn["name"]; ok {
				converted["name"] = name
			}
			if desc, ok := fn["description"]; ok {
				converted["description"] = desc
			}
			if params, ok := fn["parameters"]; ok {
				converted["parameters"] = params
			}
			out = append(out, converted)
			continue
		}
		out = append(out, tool)
	}
	return out, nil
}

type grokResponse struct {
	ID     string `json:"id"`
	Status string `json:"status"`
	Output []struct {
		Type      string `json:"type"`
		CallID    string `json:"call_id"`
		Name      string `json:"name"`
		Arguments string `json:"arguments"`
		Content   []struct {
			Type string `json:"type"`
			Text string `json:"text"`
		} `json:"content"`
	} `json:"output"`
	OutputText string `json:"output_text"`
	Usage      struct {
		InputTokens        int `json:"input_tokens"`
		OutputTokens       int `json:"output_tokens"`
		PromptTokens       int `json:"prompt_tokens"`
		CompletionTokens   int `json:"completion_tokens"`
		InputTokensDetails struct {
			CachedTokens int `json:"cached_tokens"`
		} `json:"input_tokens_details"`
		PromptTokensDetails struct {
			CachedTokens int `json:"cached_tokens"`
		} `json:"prompt_tokens_details"`
	} `json:"usage"`
	Error *struct {
		Message string `json:"message"`
	} `json:"error"`
}

func parseGrokResponse(data []byte) (ChatResult, string, error) {
	var resp grokResponse
	if err := json.Unmarshal(data, &resp); err != nil {
		return ChatResult{}, "", fmt.Errorf("decode provider response: %w", err)
	}
	if resp.Error != nil && strings.TrimSpace(resp.Error.Message) != "" {
		return ChatResult{}, "", errors.New(resp.Error.Message)
	}
	result := grokResultFromResponse(resp)
	if result.Content == "" && !hasToolCalls(result.ToolCalls) {
		return result, resp.ID, errors.New("provider returned no output")
	}
	return result, resp.ID, nil
}

func grokResultFromResponse(resp grokResponse) ChatResult {
	var content strings.Builder
	if resp.OutputText != "" {
		content.WriteString(resp.OutputText)
	}
	type assembledCall struct {
		ID       string `json:"id"`
		Type     string `json:"type"`
		Function struct {
			Name      string `json:"name"`
			Arguments string `json:"arguments"`
		} `json:"function"`
	}
	var calls []assembledCall
	for _, item := range resp.Output {
		switch item.Type {
		case "message":
			if content.Len() == 0 {
				for _, part := range item.Content {
					if part.Type == "output_text" || part.Type == "text" {
						content.WriteString(part.Text)
					}
				}
			}
		case "function_call":
			call := assembledCall{ID: item.CallID, Type: "function"}
			call.Function.Name = item.Name
			call.Function.Arguments = item.Arguments
			calls = append(calls, call)
		}
	}
	result := ChatResult{
		Content:          content.String(),
		PromptTokens:     firstPositive(resp.Usage.InputTokens, resp.Usage.PromptTokens),
		CompletionTokens: firstPositive(resp.Usage.OutputTokens, resp.Usage.CompletionTokens),
		CachedTokens:     firstPositive(resp.Usage.InputTokensDetails.CachedTokens, resp.Usage.PromptTokensDetails.CachedTokens),
		Truncated:        resp.Status == "incomplete",
	}
	if len(calls) > 0 {
		encoded, _ := json.Marshal(calls)
		result.ToolCalls = encoded
	}
	return result
}

func firstPositive(values ...int) int {
	for _, v := range values {
		if v > 0 {
			return v
		}
	}
	return 0
}

func (b *GrokResponsesBackend) readStream(body io.Reader, started time.Time, onChunk func(StreamChunk) error) (ChatResult, string, error) {
	var out ChatResult
	var fullContent strings.Builder
	var responseID string
	var completed *grokResponse
	var firstTokenAt, lastTokenAt time.Time
	var tokenChunks int

	sc := bufio.NewScanner(body)
	sc.Buffer(make([]byte, 64<<10), 2<<20)
	for sc.Scan() {
		line := strings.TrimSpace(sc.Text())
		if !strings.HasPrefix(line, "data:") {
			continue
		}
		payload := strings.TrimSpace(strings.TrimPrefix(line, "data:"))
		if payload == "" || payload == "[DONE]" {
			continue
		}
		var event struct {
			Type     string          `json:"type"`
			Delta    string          `json:"delta"`
			Response json.RawMessage `json:"response"`
		}
		if err := json.Unmarshal([]byte(payload), &event); err != nil {
			continue
		}
		switch event.Type {
		case "response.output_text.delta":
			if event.Delta == "" {
				continue
			}
			now := time.Now()
			if out.TTFTMS == 0 {
				firstTokenAt = now
				out.TTFTMS = float64(now.Sub(started).Microseconds()) / 1000.0
			}
			lastTokenAt = now
			tokenChunks++
			fullContent.WriteString(event.Delta)
			if onChunk != nil {
				if err := onChunk(StreamChunk{DeltaContent: event.Delta}); err != nil {
					return out, responseID, err
				}
			}
		case "response.completed", "response.incomplete":
			if len(event.Response) > 0 {
				var resp grokResponse
				if err := json.Unmarshal(event.Response, &resp); err == nil {
					completed = &resp
					responseID = resp.ID
				}
			}
		case "response.failed":
			return out, responseID, errors.New("provider stream failed")
		}
	}
	if err := sc.Err(); err != nil {
		return out, responseID, err
	}
	if completed != nil {
		parsed := grokResultFromResponse(*completed)
		if parsed.Content == "" {
			parsed.Content = fullContent.String()
		}
		parsed.TTFTMS = out.TTFTMS
		out = parsed
		if hasToolCalls(out.ToolCalls) && onChunk != nil {
			if err := onChunk(StreamChunk{ToolCalls: out.ToolCalls, FinishReason: "tool_calls"}); err != nil {
				return out, responseID, err
			}
		}
	} else {
		out.Content = fullContent.String()
	}
	if out.Content == "" && !hasToolCalls(out.ToolCalls) {
		return out, responseID, errors.New("provider stream ended without output")
	}
	if !firstTokenAt.IsZero() && lastTokenAt.After(firstTokenAt) {
		decodeMS := float64(lastTokenAt.Sub(firstTokenAt).Microseconds()) / 1000.0
		if out.CompletionTokens > 1 {
			out.ITLMS = decodeMS / float64(out.CompletionTokens-1)
		} else if tokenChunks > 1 {
			out.ITLMS = decodeMS / float64(tokenChunks-1)
		}
	}
	return out, responseID, nil
}

func (b *GrokResponsesBackend) Embed(context.Context, []string) ([][]float32, error) {
	return nil, errors.New("Grok chat provider does not expose embeddings")
}

func (b *GrokResponsesBackend) Snapshot() ([]byte, error) {
	return nil, errors.New("HTTP providers do not expose snapshots")
}

func (b *GrokResponsesBackend) Restore([]byte) error {
	return errors.New("HTTP providers do not expose snapshots")
}

func (b *GrokResponsesBackend) Capabilities() BackendCapabilities {
	return BackendCapabilities{
		TextStreaming:            true,
		ToolCallStreaming:        true,
		ToolCallMode:             "native",
		CancellationBeforeDecode: true,
		CancellationDuringDecode: true,
		NativeBackend:            "spacexsi-responses",
	}
}
