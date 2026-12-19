package main

import (
	"bufio"
	"container/list"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"log"
	"net/http"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"time"
)

const (
	defaultCacheMaxEntries  = 256
	defaultCacheTTL         = 15 * time.Minute
	defaultCachePromoteHits = 3
	maxTelemetryLineBytes   = 2 << 20
)

type CacheStats struct {
	Enabled     bool  `json:"enabled"`
	MaxEntries  int   `json:"max_entries"`
	Entries     int   `json:"entries"`
	Hits        int64 `json:"hits"`
	Misses      int64 `json:"misses"`
	Evictions   int64 `json:"evictions"`
	PromoteHits int   `json:"promote_hits"`
	TTLSeconds  int   `json:"ttl_seconds"`
}

const cacheSchemaVersion = "v2"

type cachedCompletion struct {
	key       string
	result    ChatResult
	modelID   string
	expiresAt time.Time
	hitCount  int
	promoted  bool
}

type persistedCacheEntry struct {
	Key       string     `json:"key"`
	ModelID   string     `json:"model_id"`
	Result    ChatResult `json:"result"`
	ExpiresAt time.Time  `json:"expires_at"`
}

// ResponseCache is a bounded, thread-safe LRU+TTL cache for deterministic
// stateless chat completion responses, with optional atomic disk persistence.
type ResponseCache struct {
	mu          sync.Mutex
	enabled     bool
	cacheAll    bool
	maxEntries  int
	ttl         time.Duration
	promoteHits int
	persistPath string
	items       map[string]*list.Element
	order       *list.List
	hits        int64
	misses      int64
	evictions   int64
}

func NewResponseCache(enabled bool, maxEntries int, ttl time.Duration, cacheAll bool) *ResponseCache {
	if maxEntries <= 0 {
		maxEntries = defaultCacheMaxEntries
	}
	if ttl <= 0 {
		ttl = defaultCacheTTL
	}
	return &ResponseCache{
		enabled:     enabled,
		cacheAll:    cacheAll,
		maxEntries:  maxEntries,
		ttl:         ttl,
		promoteHits: defaultCachePromoteHits,
		items:       make(map[string]*list.Element),
		order:       list.New(),
	}
}

func NewResponseCacheFromEnv(defaultEnabled bool) *ResponseCache {
	enabled := defaultEnabled
	switch strings.TrimSpace(os.Getenv("EVR_CACHE_ENABLED")) {
	case "1", "true":
		enabled = true
	case "0", "false":
		enabled = false
	}
	maxEntries := defaultCacheMaxEntries
	if raw := strings.TrimSpace(os.Getenv("EVR_CACHE_MAX_ENTRIES")); raw != "" {
		if n, err := strconv.Atoi(raw); err == nil && n > 0 {
			maxEntries = n
		}
	}
	ttl := defaultCacheTTL
	if raw := strings.TrimSpace(os.Getenv("EVR_CACHE_TTL")); raw != "" {
		if d, err := time.ParseDuration(raw); err == nil && d > 0 {
			ttl = d
		}
	}
	cacheAll := os.Getenv("EVR_CACHE_ALL") == "1"
	c := NewResponseCache(enabled, maxEntries, ttl, cacheAll)
	if raw := strings.TrimSpace(os.Getenv("EVR_CACHE_PROMOTE_HITS")); raw != "" {
		if n, err := strconv.Atoi(raw); err == nil && n >= 2 {
			c.promoteHits = n
		}
	}
	if enabled && strings.TrimSpace(os.Getenv("EVR_CACHE_PERSIST")) == "1" {
		path := strings.TrimSpace(os.Getenv("EVR_CACHE_FILE"))
		if path == "" {
			if home, err := os.UserHomeDir(); err == nil && home != "" {
				path = filepath.Join(home, ".evr", "cache", "responses.json")
			}
		}
		c.SetPersistPath(path)
	}
	return c
}

func (c *ResponseCache) SetPersistPath(path string) {
	if c == nil {
		return
	}
	c.mu.Lock()
	c.persistPath = strings.TrimSpace(path)
	c.loadLocked()
	c.mu.Unlock()
}

func (c *ResponseCache) Eligible(req chatRequest) bool {
	if c == nil || !c.enabled {
		return false
	}
	// Never cache stateful tool-loop turns so stale tool results are never replayed.
	for _, m := range req.Messages {
		if m.Role == "tool" || hasToolCalls(m.ToolCalls) {
			return false
		}
	}
	if c.cacheAll {
		return true
	}
	// By default, cache deterministic requests (explicit low temperature <= 0.2).
	return req.Temperature != nil && *req.Temperature <= 0.2
}

func (c *ResponseCache) Key(scope, modelID string, req chatRequest) string {
	if strings.TrimSpace(scope) == "" {
		scope = "default"
	}
	payload := struct {
		Version           string          `json:"v"`
		Scope             string          `json:"scope"`
		Model             string          `json:"model"`
		Messages          []Message       `json:"messages"`
		Tools             json.RawMessage `json:"tools,omitempty"`
		MaxTokens         *int            `json:"max_tokens,omitempty"`
		Temperature       *float64        `json:"temperature,omitempty"`
		TopK              *int            `json:"top_k,omitempty"`
		TopP              *float64        `json:"top_p,omitempty"`
		RepetitionPenalty *float64        `json:"repetition_penalty,omitempty"`
	}{
		Version:           cacheSchemaVersion,
		Scope:             scope,
		Model:             modelID,
		Messages:          req.Messages,
		Tools:             req.Tools,
		MaxTokens:         req.MaxTokens,
		Temperature:       req.Temperature,
		TopK:              req.TopK,
		TopP:              req.TopP,
		RepetitionPenalty: req.RepetitionPenalty,
	}
	encoded, _ := json.Marshal(payload)
	sum := sha256.Sum256(encoded)
	return hex.EncodeToString(sum[:])
}

func (c *ResponseCache) Get(key string) (ChatResult, bool) {
	res, _, _, ok := c.GetWithMeta(key)
	return res, ok
}

func (c *ResponseCache) GetWithMeta(key string) (ChatResult, int, bool, bool) {
	if c == nil {
		return ChatResult{}, 0, false, false
	}
	now := time.Now()
	c.mu.Lock()
	defer c.mu.Unlock()
	if !c.enabled {
		return ChatResult{}, 0, false, false
	}
	elem, ok := c.items[key]
	if !ok {
		c.misses++
		return ChatResult{}, 0, false, false
	}
	entry := elem.Value.(*cachedCompletion)
	if now.After(entry.expiresAt) {
		c.order.Remove(elem)
		delete(c.items, key)
		c.misses++
		return ChatResult{}, 0, false, false
	}
	c.order.MoveToFront(elem)
	c.hits++
	entry.hitCount++
	return entry.result, entry.hitCount, entry.promoted, true
}

func (c *ResponseCache) MarkPromoted(key string) {
	if c == nil {
		return
	}
	c.mu.Lock()
	if elem, ok := c.items[key]; ok {
		elem.Value.(*cachedCompletion).promoted = true
	}
	c.mu.Unlock()
}

func (c *ResponseCache) Enabled() bool {
	if c == nil {
		return false
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.enabled
}

func (c *ResponseCache) SetEnabled(enabled bool) {
	if c == nil {
		return
	}
	c.mu.Lock()
	c.enabled = enabled
	c.mu.Unlock()
}

func (c *ResponseCache) TTLSeconds() int {
	if c == nil {
		return 0
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	return int(c.ttl.Seconds())
}

func (c *ResponseCache) SetTTLSeconds(seconds int) {
	if c == nil || seconds < 10 {
		return
	}
	c.mu.Lock()
	c.ttl = time.Duration(seconds) * time.Second
	c.mu.Unlock()
}

func (c *ResponseCache) PromoteHits() int {
	if c == nil {
		return defaultCachePromoteHits
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.promoteHits
}

func (c *ResponseCache) SetPromoteHits(n int) {
	if c == nil || n < 2 {
		return
	}
	c.mu.Lock()
	c.promoteHits = n
	c.mu.Unlock()
}

func (c *ResponseCache) Set(key, modelID string, result ChatResult) {
	if c == nil || !c.enabled {
		return
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	if elem, ok := c.items[key]; ok {
		entry := elem.Value.(*cachedCompletion)
		entry.result = result
		entry.modelID = modelID
		entry.expiresAt = time.Now().Add(c.ttl)
		c.order.MoveToFront(elem)
		c.persistLocked()
		return
	}
	for c.order.Len() >= c.maxEntries {
		oldest := c.order.Back()
		if oldest == nil {
			break
		}
		c.order.Remove(oldest)
		delete(c.items, oldest.Value.(*cachedCompletion).key)
		c.evictions++
	}
	entry := &cachedCompletion{
		key:       key,
		result:    result,
		modelID:   modelID,
		expiresAt: time.Now().Add(c.ttl),
	}
	c.items[key] = c.order.PushFront(entry)
	c.persistLocked()
}

func (c *ResponseCache) loadLocked() {
	if c.persistPath == "" {
		return
	}
	data, err := os.ReadFile(filepath.Clean(c.persistPath))
	if err != nil {
		return
	}
	var saved []persistedCacheEntry
	if err := json.Unmarshal(data, &saved); err != nil {
		return
	}
	now := time.Now()
	for i := len(saved) - 1; i >= 0; i-- {
		item := saved[i]
		if item.Key == "" || now.After(item.ExpiresAt) || c.order.Len() >= c.maxEntries {
			continue
		}
		entry := &cachedCompletion{
			key:       item.Key,
			result:    item.Result,
			modelID:   item.ModelID,
			expiresAt: item.ExpiresAt,
		}
		c.items[item.Key] = c.order.PushFront(entry)
	}
}

func (c *ResponseCache) persistLocked() {
	if c.persistPath == "" {
		return
	}
	now := time.Now()
	saved := make([]persistedCacheEntry, 0, c.order.Len())
	for elem := c.order.Front(); elem != nil; elem = elem.Next() {
		entry := elem.Value.(*cachedCompletion)
		if now.After(entry.expiresAt) {
			continue
		}
		saved = append(saved, persistedCacheEntry{
			Key:       entry.key,
			ModelID:   entry.modelID,
			Result:    entry.result,
			ExpiresAt: entry.expiresAt,
		})
	}
	data, err := json.Marshal(saved)
	if err != nil {
		return
	}
	dir := filepath.Dir(c.persistPath)
	if err := os.MkdirAll(dir, 0o700); err != nil {
		return
	}
	tmp := c.persistPath + ".tmp"
	if err := os.WriteFile(tmp, data, 0o600); err != nil {
		return
	}
	_ = os.Rename(tmp, c.persistPath)
}

func (c *ResponseCache) Stats() CacheStats {
	if c == nil {
		return CacheStats{}
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	return CacheStats{
		Enabled:     c.enabled,
		MaxEntries:  c.maxEntries,
		Entries:     c.order.Len(),
		Hits:        c.hits,
		Misses:      c.misses,
		Evictions:   c.evictions,
		PromoteHits: c.promoteHits,
		TTLSeconds:  int(c.ttl.Seconds()),
	}
}

type TelemetryStats struct {
	Enabled        bool   `json:"enabled"`
	File           string `json:"file,omitempty"`
	Recorded       int64  `json:"recorded"`
	SkippedSecret  int64  `json:"skipped_secret"`
	SkippedQuality int64  `json:"skipped_quality"`
	WriteErrors    int64  `json:"write_errors"`
}

type TelemetryRecord struct {
	Timestamp     string          `json:"ts"`
	Agent         string          `json:"agent,omitempty"`
	SessionID     string          `json:"session_id,omitempty"`
	TaskID        string          `json:"task_id,omitempty"`
	RunID         string          `json:"run_id,omitempty"`
	TraceID       string          `json:"trace_id,omitempty"`
	Model         string          `json:"model"`
	Route         string          `json:"route"`
	DurationMS    int64           `json:"duration_ms"`
	TTFTMS        float64         `json:"ttft_ms,omitempty"`
	ITLMS         float64         `json:"itl_ms,omitempty"`
	InputTokens   int             `json:"input_tokens,omitempty"`
	OutputTokens  int             `json:"output_tokens,omitempty"`
	CachedTokens  int             `json:"cached_tokens,omitempty"`
	FinishReason  string          `json:"finish_reason"`
	PromptClipped bool            `json:"prompt_clipped,omitempty"`
	Messages      []Message       `json:"messages"`
	Response      Message         `json:"response"`
	Text          string          `json:"text,omitempty"`
	ToolCalls     json.RawMessage `json:"tool_calls,omitempty"`
}

// TelemetryCollector appends clean, secret-filtered chat interactions to a
// local JSONL file so future EVR training and router tuning can learn from
// real server traffic.
type TelemetryCollector struct {
	mu             sync.Mutex
	enabled        bool
	filePath       string
	recorded       int64
	skippedSecret  int64
	skippedQuality int64
	writeErrors    int64
}

func NewTelemetryCollector(enabled bool, filePath string) *TelemetryCollector {
	return &TelemetryCollector{
		enabled:  enabled && strings.TrimSpace(filePath) != "",
		filePath: strings.TrimSpace(filePath),
	}
}

func NewTelemetryCollectorFromEnv(defaultEnabled bool) *TelemetryCollector {
	enabled := defaultEnabled
	switch strings.TrimSpace(os.Getenv("EVR_TELEMETRY_ENABLED")) {
	case "1", "true":
		enabled = true
	case "0", "false":
		enabled = false
	}
	filePath := strings.TrimSpace(os.Getenv("EVR_TELEMETRY_FILE"))
	if filePath == "" && enabled {
		if home, err := os.UserHomeDir(); err == nil && home != "" {
			filePath = filepath.Join(home, ".evr", "telemetry", "interactions.jsonl")
		}
	}
	return NewTelemetryCollector(enabled, filePath)
}

func (t *TelemetryCollector) Record(modelID string, messages []Message, result ChatResult, finishReason string, duration time.Duration) {
	t.RecordWithRequest(nil, modelID, messages, result, finishReason, duration)
}

func (t *TelemetryCollector) RecordWithRequest(req *http.Request, modelID string, messages []Message, result ChatResult, finishReason string, duration time.Duration) {
	if t == nil || !t.enabled {
		return
	}
	if result.Content == "" && !hasToolCalls(result.ToolCalls) {
		t.mu.Lock()
		t.skippedQuality++
		t.mu.Unlock()
		return
	}
	if !hasToolCalls(result.ToolCalls) && degradedResponseIssue(result.Content) != "" {
		t.mu.Lock()
		t.skippedQuality++
		t.mu.Unlock()
		return
	}
	if containsSensitivePattern(messages, result.Content) {
		t.mu.Lock()
		t.skippedSecret++
		t.mu.Unlock()
		return
	}
	route := classifyInteractionRoute(messages, result)
	rec := TelemetryRecord{
		Timestamp:     time.Now().UTC().Format(time.RFC3339),
		Model:         modelID,
		Route:         route,
		DurationMS:    duration.Milliseconds(),
		TTFTMS:        result.TTFTMS,
		ITLMS:         result.ITLMS,
		InputTokens:   result.PromptTokens,
		OutputTokens:  result.CompletionTokens,
		CachedTokens:  result.CachedTokens,
		FinishReason:  finishReason,
		PromptClipped: result.PromptClipped,
		Messages:      messages,
		Response: Message{
			Role:      "assistant",
			Content:   result.Content,
			ToolCalls: result.ToolCalls,
		},
	}
	if req != nil {
		rec.Agent = resolveClientAgent(req)
		rec.SessionID = strings.TrimSpace(req.Header.Get("X-EVR-Session"))
		rec.TaskID = strings.TrimSpace(req.Header.Get("X-EVR-Task"))
		rec.RunID = strings.TrimSpace(req.Header.Get("X-EVR-Run"))
		rec.TraceID = strings.TrimSpace(req.Header.Get("X-EVR-Trace"))
	}
	if !hasToolCalls(result.ToolCalls) {
		rec.Text = formatEVRInteraction(messages, result.Content)
	}
	line, err := json.Marshal(rec)
	if err != nil || len(line) > maxTelemetryLineBytes {
		t.mu.Lock()
		t.writeErrors++
		t.mu.Unlock()
		return
	}
	line = append(line, '\n')

	t.mu.Lock()
	defer t.mu.Unlock()
	if err := os.MkdirAll(filepath.Dir(t.filePath), 0o700); err != nil {
		t.writeErrors++
		return
	}
	fh, err := os.OpenFile(t.filePath, os.O_CREATE|os.O_WRONLY|os.O_APPEND, 0o600)
	if err != nil {
		t.writeErrors++
		return
	}
	_, writeErr := fh.Write(line)
	closeErr := fh.Close()
	if writeErr != nil || closeErr != nil {
		t.writeErrors++
		return
	}
	t.recorded++
}

// LoadTraceInteractions returns interaction records matching traceID from interactions.jsonl.
func (t *TelemetryCollector) LoadTraceInteractions(traceID string) []TelemetryRecord {
	if t == nil || t.filePath == "" || traceID == "" {
		return nil
	}
	t.mu.Lock()
	fp := t.filePath
	t.mu.Unlock()
	f, err := os.Open(filepath.Clean(fp))
	if err != nil {
		return nil
	}
	defer f.Close()
	out := make([]TelemetryRecord, 0, 8)
	sc := bufio.NewScanner(f)
	sc.Buffer(make([]byte, 64<<10), maxTelemetryLineBytes+64<<10)
	for sc.Scan() {
		line := strings.TrimSpace(sc.Text())
		if line == "" {
			continue
		}
		var rec TelemetryRecord
		if err := json.Unmarshal([]byte(line), &rec); err != nil {
			continue
		}
		if rec.TraceID == traceID {
			out = append(out, rec)
		}
	}
	if err := sc.Err(); err != nil {
		log.Printf("telemetry collector: error scanning %s: %v", fp, err)
	}
	return out
}

func (t *TelemetryCollector) Stats() TelemetryStats {
	if t == nil {
		return TelemetryStats{}
	}
	t.mu.Lock()
	defer t.mu.Unlock()
	return TelemetryStats{
		Enabled:        t.enabled,
		File:           t.filePath,
		Recorded:       t.recorded,
		SkippedSecret:  t.skippedSecret,
		SkippedQuality: t.skippedQuality,
		WriteErrors:    t.writeErrors,
	}
}

func containsSensitivePattern(messages []Message, reply string) bool {
	markers := []string{
		"-----BEGIN ",
		"hf_",
		"sk-",
		"ghp_",
		"gho_",
		"AKIA",
		"xoxb-",
		"xoxp-",
		"Bearer ",
		"password=",
		"api_key=",
	}
	check := func(s string) bool {
		for _, m := range markers {
			if strings.Contains(s, m) {
				return true
			}
		}
		return false
	}
	if check(reply) {
		return true
	}
	for _, msg := range messages {
		if check(msg.Content) {
			return true
		}
	}
	return false
}

func classifyInteractionRoute(messages []Message, result ChatResult) string {
	if hasToolCalls(result.ToolCalls) {
		return "code"
	}
	codeHints := []string{"```", "def ", "func ", "import ", "SELECT ", "class ", "#include", "package "}
	for _, hint := range codeHints {
		if strings.Contains(result.Content, hint) {
			return "code"
		}
	}
	userText := strings.ToLower(lastUserContent(messages))
	for _, kw := range []string{"python", "golang", "swift", "metal", "xcode", "bash", "zsh", "sql", "debug", "refactor", "compile"} {
		if strings.Contains(userText, kw) {
			return "code"
		}
	}
	return "chat"
}

func formatEVRInteraction(messages []Message, reply string) string {
	var sysContent string
	var usrContent string
	for _, msg := range messages {
		switch msg.Role {
		case "system":
			if sysContent == "" && strings.TrimSpace(msg.Content) != "" {
				sysContent = strings.TrimSpace(msg.Content)
			}
		case "user":
			if strings.TrimSpace(msg.Content) != "" {
				usrContent = strings.TrimSpace(msg.Content)
			}
		}
	}
	if usrContent == "" || strings.TrimSpace(reply) == "" {
		return ""
	}
	if sysContent == "" {
		sysContent = "Answer clearly and concisely."
	}
	return "<|sys|>" + sysContent + "<|eom|><|usr|>" + usrContent + "<|eom|><|evr|>" + strings.TrimSpace(reply) + "<|eom|>"
}
