package main

import (
	"context"
	"crypto/sha256"
	"crypto/subtle"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"net"
	"net/http"
	"os"
	"strconv"
	"strings"
	"time"
)

type ollamaMessage struct {
	Role      string           `json:"role"`
	Content   string           `json:"content"`
	ToolCalls []ollamaToolCall `json:"tool_calls,omitempty"`
	ToolName  string           `json:"tool_name,omitempty"`
}

type ollamaToolCall struct {
	Function ollamaToolFunction `json:"function"`
}

type ollamaToolFunction struct {
	Name      string         `json:"name"`
	Arguments map[string]any `json:"arguments"`
}

type ollamaOptions struct {
	NumCtx        *int     `json:"num_ctx,omitempty"`
	NumPredict    *int     `json:"num_predict,omitempty"`
	Temperature   *float64 `json:"temperature,omitempty"`
	TopK          *int     `json:"top_k,omitempty"`
	TopP          *float64 `json:"top_p,omitempty"`
	RepeatPenalty *float64 `json:"repeat_penalty,omitempty"`
}

type ollamaChatRequest struct {
	Model    string          `json:"model"`
	Messages []ollamaMessage `json:"messages"`
	Tools    json.RawMessage `json:"tools,omitempty"`
	Stream   *bool           `json:"stream,omitempty"`
	Options  *ollamaOptions  `json:"options,omitempty"`
}

// authenticateOllama enforces the local trust boundary using the actual TCP
// peer address (never the mutable Host header, per CVE-2026-82533) or a valid
// Bearer token. Set EVR_ALLOW_LOOPBACK_OLLAMA=0 to require Bearer auth even on
// loopback.
func (r *Router) authenticateOllama(next http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, req *http.Request) {
		const prefix = "Bearer "
		value := req.Header.Get("Authorization")
		if r.token != "" && strings.HasPrefix(value, prefix) &&
			subtle.ConstantTimeCompare([]byte(strings.TrimPrefix(value, prefix)), []byte(r.token)) == 1 {
			next.ServeHTTP(w, req)
			return
		}
		if os.Getenv("EVR_ALLOW_LOOPBACK_OLLAMA") != "0" && isLoopbackRemote(req.RemoteAddr) {
			next.ServeHTTP(w, req)
			return
		}
		writeJSON(w, http.StatusUnauthorized, map[string]string{"error": "unauthorized"})
	})
}

func isLoopbackRemote(remoteAddr string) bool {
	host, _, err := net.SplitHostPort(strings.TrimSpace(remoteAddr))
	if err != nil {
		host = strings.TrimSpace(remoteAddr)
	}
	ip := net.ParseIP(strings.Trim(host, "[]"))
	return ip != nil && ip.IsLoopback()
}

func (r *Router) ollamaVersion(w http.ResponseWriter, _ *http.Request) {
	writeJSON(w, http.StatusOK, map[string]string{"version": "0.6.0-evrd"})
}

func (r *Router) ollamaTags(w http.ResponseWriter, _ *http.Request) {
	now := time.Now().UTC().Format(time.RFC3339)
	models := r.registry.Models()
	out := make([]map[string]any, 0, len(models))
	for _, m := range models {
		sizeBytes := int64(r.registry.ModelMemoryMB(m.ID)) * 1024 * 1024
		sum := sha256.Sum256([]byte(m.ID))
		family, paramSize, quant := ollamaModelMeta(m.ID)
		out = append(out, map[string]any{
			"name":        m.ID,
			"model":       m.ID,
			"modified_at": now,
			"size":        sizeBytes,
			"digest":      hex.EncodeToString(sum[:]),
			"details": map[string]any{
				"parent_model":       "",
				"format":             "mlx",
				"family":             family,
				"families":           []string{family},
				"parameter_size":     paramSize,
				"quantization_level": quant,
			},
		})
	}
	writeJSON(w, http.StatusOK, map[string]any{"models": out})
}

func (r *Router) ollamaShow(w http.ResponseWriter, req *http.Request) {
	var input struct {
		Name  string `json:"name"`
		Model string `json:"model"`
	}
	if err := decodeBody(w, req, &input); err != nil {
		writeJSON(w, http.StatusBadRequest, map[string]string{"error": "invalid JSON request"})
		return
	}
	modelID := strings.TrimSpace(input.Model)
	if modelID == "" {
		modelID = strings.TrimSpace(input.Name)
	}
	if modelID == "" {
		modelID = r.registry.DefaultID()
	}
	backend, ok := r.registry.Get(modelID)
	if !ok {
		writeJSON(w, http.StatusNotFound, map[string]string{"error": fmt.Sprintf("model %q not found", modelID)})
		return
	}
	family, paramSize, quant := ollamaModelMeta(modelID)
	ctxLen := r.effectiveOllamaContextLength(modelID)
	caps := []string{"completion"}
	if _, supportsTools := backend.(ToolBackend); supportsTools {
		caps = append(caps, "tools")
	}
	writeJSON(w, http.StatusOK, map[string]any{
		"modelfile":    fmt.Sprintf("FROM %s\n", modelID),
		"parameters":   fmt.Sprintf("num_ctx %d", ctxLen),
		"template":     "{{ .Prompt }}",
		"capabilities": caps,
		"details": map[string]any{
			"parent_model":       "",
			"format":             "mlx",
			"family":             family,
			"families":           []string{family},
			"parameter_size":     paramSize,
			"quantization_level": quant,
		},
		"model_info": map[string]any{
			"general.architecture":           family,
			family + ".context_length":       ctxLen,
			"general.parameter_count_approx": paramSize,
		},
	})
}

func (r *Router) ollamaPS(w http.ResponseWriter, _ *http.Request) {
	snap := r.registry.ResidencyStats()
	unloadOnIdle, idleTimeout, pinned := r.control.IdlePolicy()
	models := make([]map[string]any, 0, len(snap.ActiveWorkers))
	for _, id := range snap.ActiveWorkers {
		sizeBytes := int64(r.registry.ModelMemoryMB(id)) * 1024 * 1024
		sum := sha256.Sum256([]byte(id))
		family, paramSize, quant := ollamaModelMeta(id)
		expires := "0001-01-01T00:00:00Z"
		if exp, ok := r.registry.ResidentExpiresAt(id, idleTimeout, unloadOnIdle, pinned); ok && !exp.IsZero() {
			expires = exp.UTC().Format(time.RFC3339)
		}
		models = append(models, map[string]any{
			"name":           id,
			"model":          id,
			"size":           sizeBytes,
			"size_vram":      sizeBytes,
			"context_length": r.effectiveOllamaContextLength(id),
			"digest":         hex.EncodeToString(sum[:]),
			"expires_at":     expires,
			"details": map[string]any{
				"format":             "mlx",
				"family":             family,
				"parameter_size":     paramSize,
				"quantization_level": quant,
			},
		})
	}
	writeJSON(w, http.StatusOK, map[string]any{"models": models})
}

func (r *Router) ollamaChat(w http.ResponseWriter, req *http.Request) {
	var input ollamaChatRequest
	if err := decodeBody(w, req, &input); err != nil {
		writeJSON(w, http.StatusBadRequest, map[string]string{"error": "invalid JSON request"})
		return
	}
	modelID := strings.TrimSpace(input.Model)
	if modelID == "" {
		modelID = r.registry.DefaultID()
	}
	backend, ok := r.registry.Get(modelID)
	if !ok {
		writeJSON(w, http.StatusNotFound, map[string]string{"error": fmt.Sprintf("model %q not found", modelID)})
		return
	}
	if len(input.Messages) == 0 || len(input.Messages) > maxMessages {
		writeJSON(w, http.StatusBadRequest, map[string]string{"error": "invalid messages"})
		return
	}

	messages := make([]Message, 0, len(input.Messages))
	totalChars := 0
	for _, m := range input.Messages {
		if !validRole(m.Role) || len(m.Content) > grokTextLimit(modelID) {
			writeJSON(w, http.StatusBadRequest, map[string]string{"error": "invalid message"})
			return
		}
		totalChars += len(m.Content)
		msg := Message{Role: m.Role, Content: m.Content}
		if len(m.ToolCalls) > 0 {
			msg.ToolCalls = ollamaToOpenAIToolCalls(m.ToolCalls)
			totalChars += len(msg.ToolCalls)
		}
		messages = append(messages, msg)
	}

	ctxLimit := r.effectiveOllamaContextLength(modelID)
	if input.Options != nil && input.Options.NumCtx != nil && *input.Options.NumCtx > 0 && *input.Options.NumCtx < ctxLimit {
		ctxLimit = *input.Options.NumCtx
	}
	estPromptTokens := (totalChars + 3) / 4
	if estPromptTokens > ctxLimit {
		writeJSON(w, http.StatusBadRequest, map[string]string{
			"error": fmt.Sprintf("exceed_context_size: request (%d tokens) exceeds the available context size (%d tokens)", estPromptTokens, ctxLimit),
		})
		return
	}

	stream := true
	if input.Stream != nil {
		stream = *input.Stream
	}
	opts := GenerateOptions{
		ContextLength:     ctxLimit,
		Temperature:       -1,
		TopK:              40,
		TopP:              0.95,
		RepetitionPenalty: 1.1,
	}
	canonicalReq := chatRequest{
		Model:    modelID,
		Messages: messages,
		Tools:    input.Tools,
		Stream:   stream,
	}
	if input.Options != nil {
		if input.Options.NumPredict != nil && *input.Options.NumPredict > 0 {
			n := *input.Options.NumPredict
			if n > grokTokenLimit(modelID) {
				n = grokTokenLimit(modelID)
			}
			opts.MaxTokens = n
			canonicalReq.MaxTokens = &n
		}
		if input.Options.Temperature != nil {
			opts.Temperature = *input.Options.Temperature
			canonicalReq.Temperature = input.Options.Temperature
		}
		if input.Options.TopK != nil && *input.Options.TopK >= 0 {
			opts.TopK = *input.Options.TopK
			canonicalReq.TopK = input.Options.TopK
		}
		if input.Options.TopP != nil && *input.Options.TopP > 0 && *input.Options.TopP <= 1.0 {
			opts.TopP = *input.Options.TopP
			canonicalReq.TopP = input.Options.TopP
		}
		if input.Options.RepeatPenalty != nil && *input.Options.RepeatPenalty >= 1.0 && *input.Options.RepeatPenalty <= 3.0 {
			opts.RepetitionPenalty = *input.Options.RepeatPenalty
			canonicalReq.RepetitionPenalty = input.Options.RepeatPenalty
		}
	}

	if len(input.Tools) > 0 {
		if _, ok := backend.(ToolBackend); !ok {
			writeJSON(w, http.StatusBadRequest, map[string]string{"error": "the selected model does not support tool calls"})
			return
		}
	}

	agentScope := requestSessionScope(req)
	effectiveTools := input.Tools
	if len(input.Tools) > 0 && !strings.EqualFold(req.Header.Get("X-EVR-Tool-Pruning"), "bypass") && r.toolPruner != nil {
		pruned, kept, total := r.toolPruner.Prune(messages, input.Tools)
		if total > 0 {
			effectiveTools = pruned
			w.Header().Set("X-EVR-Tools-Pruned", fmt.Sprintf("%d/%d", kept, total))
		}
	}

	bypassCache := strings.EqualFold(req.Header.Get("X-EVR-Cache"), "bypass") ||
		strings.Contains(strings.ToLower(req.Header.Get("Cache-Control")), "no-cache")
	cacheEligible := !bypassCache && r.cache != nil && r.cache.Eligible(canonicalReq)
	var cacheKey string
	if cacheEligible {
		cacheKey = r.cache.Key(agentScope, modelID, canonicalReq)
		if cached, ok := r.cache.Get(cacheKey); ok {
			w.Header().Set("X-EVR-Cache", "HIT")
			r.control.RecordUsage(req, modelID, cached, 0, "success", "", true)
			r.writeOllamaChatResponse(w, modelID, cached, stream, 0)
			return
		}
	}

	baseCtx := withSessionID(req.Context(), agentScope)
	isBG := isBackgroundHTTPRequest(req)
	if isBG {
		baseCtx = withBackgroundPriority(baseCtx)
	} else if preempted := r.inflight.CancelAllBackground(); preempted > 0 {
		logActivity("[BG] preempted %d in-flight background request(s) for foreground ollama model=%s", preempted, modelID)
	}
	callCtx, cancelCall := context.WithCancel(baseCtx)
	defer cancelCall()
	var cleanupInflight func()
	if isBG {
		cleanupInflight = r.inflight.RegisterBackground(cancelCall, strings.TrimSpace(req.Header.Get("X-EVR-Trace")))
	} else {
		cleanupInflight = r.inflight.Register(cancelCall, strings.TrimSpace(req.Header.Get("X-EVR-Trace")))
	}
	defer cleanupInflight()

	startedAt := time.Now()

	// True incremental NDJSON streaming when stream=true and backend implements StreamingBackend.
	if stream {
		if sb, ok := backend.(StreamingBackend); ok {
			releaseStream, streamLimitErr := r.acquireStreamSlot(callCtx)
			if streamLimitErr != nil {
				if streamLimitErr == ErrQueueFull {
					w.Header().Set("Retry-After", "1")
					writeJSON(w, http.StatusTooManyRequests, map[string]string{"error": streamLimitErr.Error()})
				} else {
					writeJSON(w, http.StatusServiceUnavailable, map[string]string{"error": streamLimitErr.Error()})
				}
				return
			}
			defer releaseStream()
			releaseGlobal, globalErr := r.acquireGlobalSlot(callCtx)
			if globalErr != nil {
				if globalErr == ErrQueueFull {
					w.Header().Set("Retry-After", "1")
					writeJSON(w, http.StatusTooManyRequests, map[string]string{"error": globalErr.Error()})
				} else {
					writeJSON(w, http.StatusServiceUnavailable, map[string]string{"error": globalErr.Error()})
				}
				return
			}
			defer releaseGlobal()
			releaseGuard, guardErr := r.registry.AcquireMemoryGuard(callCtx, modelID)
			if guardErr != nil {
				writeJSON(w, http.StatusServiceUnavailable, map[string]string{"error": guardErr.Error()})
				return
			}
			defer releaseGuard()
			unlockModel, slotErr := r.acquireModelSlot(callCtx, modelID)
			if slotErr != nil {
				writeJSON(w, http.StatusServiceUnavailable, map[string]string{"error": slotErr.Error()})
				return
			}
			defer unlockModel()

			headersSent := false
			flush, _ := w.(http.Flusher)
			enc := json.NewEncoder(w)
			enc.SetEscapeHTML(false)
			ensureHeaders := func() {
				if !headersSent {
					w.Header().Set("Content-Type", "application/x-ndjson")
					w.Header().Set("Cache-Control", "no-cache")
					w.WriteHeader(http.StatusOK)
					headersSent = true
				}
			}

			streamRes, streamErr := sb.GenerateChatStream(callCtx, applyInputPolicy(messages), opts, effectiveTools, func(ch StreamChunk) error {
				if ch.Done && ch.DeltaContent == "" && !hasToolCalls(ch.ToolCalls) {
					return nil
				}
				ensureHeaders()
				msg := ollamaMessage{
					Role:    "assistant",
					Content: ch.DeltaContent,
				}
				if hasToolCalls(ch.ToolCalls) {
					msg.ToolCalls = openAIToOllamaToolCalls(ch.ToolCalls)
				}
				if err := enc.Encode(map[string]any{
					"model":      modelID,
					"created_at": time.Now().UTC().Format(time.RFC3339Nano),
					"message":    msg,
					"done":       false,
				}); err != nil {
					return err
				}
				if flush != nil {
					flush.Flush()
				}
				return nil
			})
			elapsed := time.Since(startedAt)
			if streamErr != nil {
				r.registry.RecordFailure(modelID)
				r.control.RecordUsage(req, modelID, streamRes, elapsed, "error", streamErr.Error(), false)
				if !headersSent {
					if IsUMAPressureError(streamErr) {
						writeJSON(w, http.StatusServiceUnavailable, map[string]string{"error": streamErr.Error()})
					} else {
						writeJSON(w, http.StatusInternalServerError, map[string]string{"error": streamErr.Error()})
					}
				} else {
					_ = enc.Encode(map[string]any{
						"model":      modelID,
						"created_at": time.Now().UTC().Format(time.RFC3339Nano),
						"error":      streamErr.Error(),
						"done":       true,
					})
					if flush != nil {
						flush.Flush()
					}
				}
				return
			}
			r.registry.RecordSuccess(modelID)
			ensureHeaders()
			doneReason := "stop"
			finishReason := "stop"
			if hasToolCalls(streamRes.ToolCalls) {
				finishReason = "tool_calls"
			} else if streamRes.Truncated {
				doneReason = "length"
				finishReason = "length"
			}
			promptTokens := streamRes.PromptTokens
			if promptTokens <= 0 {
				promptTokens = 1
			}
			evalTokens := streamRes.CompletionTokens
			if evalTokens <= 0 && (len(streamRes.Content) > 0 || hasToolCalls(streamRes.ToolCalls)) {
				evalTokens = max(1, (len(streamRes.Content)+len(streamRes.ToolCalls)+3)/4)
			}
			_ = enc.Encode(map[string]any{
				"model":             modelID,
				"created_at":        time.Now().UTC().Format(time.RFC3339Nano),
				"message":           ollamaMessage{Role: "assistant", Content: ""},
				"done":              true,
				"done_reason":       doneReason,
				"total_duration":    elapsed.Nanoseconds(),
				"prompt_eval_count": promptTokens,
				"eval_count":        evalTokens,
			})
			if flush != nil {
				flush.Flush()
			}
			if cacheEligible {
				r.cache.Set(cacheKey, modelID, streamRes)
			}
			r.telemetry.RecordWithRequest(req, modelID, messages, streamRes, finishReason, elapsed)
			r.control.RecordUsage(req, modelID, streamRes, elapsed, "success", "", false)
			return
		}
	}

	result, err := r.invokeBackend(callCtx, modelID, backend, messages, opts, effectiveTools, samplingRequested(canonicalReq))
	elapsed := time.Since(startedAt)
	if err != nil {
		r.registry.RecordFailure(modelID)
		r.control.RecordUsage(req, modelID, result, elapsed, "error", err.Error(), false)
		if err == ErrQueueFull {
			w.Header().Set("Retry-After", "1")
			writeJSON(w, http.StatusTooManyRequests, map[string]string{"error": err.Error()})
		} else if IsUMAPressureError(err) {
			writeJSON(w, http.StatusServiceUnavailable, map[string]string{"error": err.Error()})
		} else {
			writeJSON(w, http.StatusInternalServerError, map[string]string{"error": err.Error()})
		}
		return
	}
	if result.Content == "" && len(result.ToolCalls) == 0 {
		writeJSON(w, http.StatusBadGateway, map[string]string{"error": "provider returned an empty assistant message"})
		return
	}
	r.registry.RecordSuccess(modelID)
	if result.CachedTokens > 0 {
		w.Header().Set("X-EVR-Cached-Tokens", strconv.Itoa(result.CachedTokens))
	}
	if cacheEligible {
		r.cache.Set(cacheKey, modelID, result)
		w.Header().Set("X-EVR-Cache", "MISS")
	}
	finishReason := "stop"
	if hasToolCalls(result.ToolCalls) {
		finishReason = "tool_calls"
	} else if result.Truncated {
		finishReason = "length"
	}
	r.telemetry.RecordWithRequest(req, modelID, messages, result, finishReason, elapsed)
	r.control.RecordUsage(req, modelID, result, elapsed, "success", "", false)
	r.writeOllamaChatResponse(w, modelID, result, stream, elapsed)
}

func (r *Router) writeOllamaChatResponse(w http.ResponseWriter, modelID string, result ChatResult, stream bool, elapsed time.Duration) {
	now := time.Now().UTC().Format(time.RFC3339Nano)
	msg := ollamaMessage{
		Role:    "assistant",
		Content: result.Content,
	}
	if hasToolCalls(result.ToolCalls) {
		msg.ToolCalls = openAIToOllamaToolCalls(result.ToolCalls)
	}
	doneReason := "stop"
	if result.Truncated && len(msg.ToolCalls) == 0 {
		doneReason = "length"
	}
	promptTokens := result.PromptTokens
	if promptTokens <= 0 {
		promptTokens = 1
	}
	evalTokens := result.CompletionTokens
	if evalTokens <= 0 && (len(result.Content) > 0 || len(msg.ToolCalls) > 0) {
		evalTokens = max(1, (len(result.Content)+len(result.ToolCalls)+3)/4)
	}

	if !stream {
		writeJSON(w, http.StatusOK, map[string]any{
			"model":             modelID,
			"created_at":        now,
			"message":           msg,
			"done":              true,
			"done_reason":       doneReason,
			"total_duration":    elapsed.Nanoseconds(),
			"prompt_eval_count": promptTokens,
			"eval_count":        evalTokens,
		})
		return
	}

	w.Header().Set("Content-Type", "application/x-ndjson")
	w.Header().Set("Cache-Control", "no-cache")
	w.WriteHeader(http.StatusOK)
	flush, _ := w.(http.Flusher)
	enc := json.NewEncoder(w)
	enc.SetEscapeHTML(false)
	_ = enc.Encode(map[string]any{
		"model":      modelID,
		"created_at": now,
		"message":    msg,
		"done":       false,
	})
	if flush != nil {
		flush.Flush()
	}
	_ = enc.Encode(map[string]any{
		"model":             modelID,
		"created_at":        time.Now().UTC().Format(time.RFC3339Nano),
		"message":           ollamaMessage{Role: "assistant", Content: ""},
		"done":              true,
		"done_reason":       doneReason,
		"total_duration":    elapsed.Nanoseconds(),
		"prompt_eval_count": promptTokens,
		"eval_count":        evalTokens,
	})
	if flush != nil {
		flush.Flush()
	}
}

func openAIToOllamaToolCalls(raw json.RawMessage) []ollamaToolCall {
	var parsed []struct {
		Function struct {
			Name      string          `json:"name"`
			Arguments json.RawMessage `json:"arguments"`
		} `json:"function"`
	}
	if err := json.Unmarshal(raw, &parsed); err != nil {
		return nil
	}
	out := make([]ollamaToolCall, 0, len(parsed))
	for _, tc := range parsed {
		args := map[string]any{}
		if len(tc.Function.Arguments) > 0 {
			if tc.Function.Arguments[0] == '"' {
				var asStr string
				if json.Unmarshal(tc.Function.Arguments, &asStr) == nil {
					_ = json.Unmarshal([]byte(asStr), &args)
				}
			} else {
				_ = json.Unmarshal(tc.Function.Arguments, &args)
			}
		}
		out = append(out, ollamaToolCall{
			Function: ollamaToolFunction{Name: tc.Function.Name, Arguments: args},
		})
	}
	return out
}

func ollamaToOpenAIToolCalls(calls []ollamaToolCall) json.RawMessage {
	type fn struct {
		Name      string `json:"name"`
		Arguments string `json:"arguments"`
	}
	type item struct {
		ID       string `json:"id"`
		Type     string `json:"type"`
		Function fn     `json:"function"`
	}
	out := make([]item, 0, len(calls))
	for i, tc := range calls {
		argBytes, _ := json.Marshal(tc.Function.Arguments)
		out = append(out, item{
			ID:       fmt.Sprintf("call_%d", i+1),
			Type:     "function",
			Function: fn{Name: tc.Function.Name, Arguments: string(argBytes)},
		})
	}
	raw, _ := json.Marshal(out)
	return raw
}

func ollamaModelMeta(modelID string) (family, paramSize, quant string) {
	low := strings.ToLower(modelID)
	switch {
	case strings.Contains(low, "evr-luni") || strings.Contains(low, "evrluni"):
		return "qwen3", "9B", "Q4_K_M"
	case strings.Contains(low, "evrqwenheretic") || strings.Contains(low, "evrqwenheritic"):
		return "qwen3", "27B", "Q4_K_M"
	case strings.Contains(low, "evr-qwen:3.5") || strings.Contains(low, "qwen3.5"):
		return "qwen3", "9B", "Q8_0"
	case strings.Contains(low, "evr-qwen:3-coder") || strings.Contains(low, "qwen3-coder"):
		return "qwen3", "30B", "Q4_K_M"
	case strings.Contains(low, "qwen"):
		family, paramSize = "qwen2", "7B"
	case strings.Contains(low, "gemma"):
		family, paramSize = "gemma", "12B"
	case strings.Contains(low, "evr"):
		family, paramSize = "evr", "200M"
	default:
		family, paramSize = "evr", "7B"
	}
	switch {
	case strings.Contains(low, "8bit"):
		quant = "Q8_0"
	case strings.Contains(low, "4bit") || strings.Contains(low, "q4_"):
		quant = "Q4_K_M"
	case strings.Contains(low, "2bit"):
		quant = "Q2_K"
	default:
		quant = "Q4_0"
	}
	return family, paramSize, quant
}

func (r *Router) effectiveOllamaContextLength(modelID string) int {
	if envCtx, set, err := parseContextLengthEnv(); set && err == nil && envCtx > 0 {
		return envCtx
	}
	if r != nil && r.control != nil {
		r.control.mu.RLock()
		ov, hasOv := r.control.config.ModelOverrides[modelID]
		r.control.mu.RUnlock()
		if hasOv && ov.ContextWindow != nil && *ov.ContextWindow > 0 {
			return *ov.ContextWindow
		}
	}
	return ollamaContextLength(modelID)
}

func ollamaContextLength(modelID string) int {
	low := strings.ToLower(modelID)
	switch {
	case strings.Contains(low, "evr-luni") || strings.Contains(low, "evrluni") || strings.Contains(low, "evrqwenheretic") || strings.Contains(low, "evrqwenheritic") || strings.Contains(low, "evr-qwen:3.5") || strings.Contains(low, "evr-qwen:3-coder") || strings.Contains(low, "qwen3.5") || strings.Contains(low, "qwen3-coder"):
		return 262144
	case strings.Contains(low, "evr-v3-200m"):
		return 4096
	default:
		return 32768
	}
}
