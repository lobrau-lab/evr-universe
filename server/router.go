package main

import (
	"bytes"
	"context"
	"crypto/rand"
	"crypto/subtle"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log"
	"net/http"
	"os"
	"os/exec"
	"runtime/debug"
	"strconv"
	"strings"
	"sync"
	"time"
)

const maxRequestBytes = 16 << 20
const maxMessages = 1024
const maxTextBytes = 512 << 10
const snapshotLimit = 32
const maxAllowedTokens = 16384

const defaultMaxModelQueue = 8

var ErrQueueFull = errors.New("request queue is full (EVR_MAX_QUEUE limit reached)")

type concurrencyLimiter struct {
	mu      sync.Mutex
	active  int
	waiters []chan struct{}
}

func (l *concurrencyLimiter) Acquire(ctx context.Context, limit int) (func(), error) {
	return l.AcquireWithQueue(ctx, limit, -1)
}

// AcquireWithQueue enforces a concurrency cap (limit) and an optional bounded
// waiter queue (maxQueue >= 0; negative means unbounded). When maxQueue is
// reached, AcquireWithQueue returns ErrQueueFull immediately.
func (l *concurrencyLimiter) AcquireWithQueue(ctx context.Context, limit, maxQueue int) (func(), error) {
	if limit <= 0 {
		return func() {}, nil
	}
	l.mu.Lock()
	if l.active < limit {
		l.active++
		l.mu.Unlock()
		var once sync.Once
		return func() { once.Do(l.release) }, nil
	}
	if maxQueue >= 0 && len(l.waiters) >= maxQueue {
		l.mu.Unlock()
		return nil, ErrQueueFull
	}
	ch := make(chan struct{})
	l.waiters = append(l.waiters, ch)
	l.mu.Unlock()

	select {
	case <-ch:
		var once sync.Once
		return func() { once.Do(l.release) }, nil
	case <-ctx.Done():
		l.mu.Lock()
		removed := false
		for i, w := range l.waiters {
			if w == ch {
				l.waiters = append(l.waiters[:i], l.waiters[i+1:]...)
				removed = true
				break
			}
		}
		l.mu.Unlock()
		if !removed {
			l.release()
		}
		return nil, ctx.Err()
	}
}

func (l *concurrencyLimiter) Stats() (active, queued int) {
	l.mu.Lock()
	defer l.mu.Unlock()
	return l.active, len(l.waiters)
}

func (l *concurrencyLimiter) release() {
	l.mu.Lock()
	if len(l.waiters) > 0 {
		next := l.waiters[0]
		l.waiters = l.waiters[1:]
		close(next)
		l.mu.Unlock()
		return
	}
	if l.active > 0 {
		l.active--
	}
	l.mu.Unlock()
}

type Router struct {
	registry      *ProviderRegistry
	token         string
	origins       map[string]bool
	mu            sync.Mutex // guards snapshots/order only; never held during generation
	modelLocksMu  sync.Mutex
	modelSlots    map[string]*concurrencyLimiter
	maxModelQueue int // 0 => use control.MaxQueue() or defaultMaxModelQueue; >0 => explicit bound; -1 => zero queue (immediate 429 when busy)
	globalLimiter concurrencyLimiter
	streamLimiter concurrencyLimiter
	snapshots     map[string][]byte
	order         []string
	executor      *ActionExecutor
	cache         *ResponseCache
	telemetry     *TelemetryCollector
	events        *EventCollector
	outcomes      *OutcomeStore
	scores        *ScoreStore
	umecp         *UMECPControlPlane
	fastPath      *FastPathRouter
	toolPruner    *ToolPruner
	inflight      *InflightTracker
	control       *ControlPlane
}

type chatRequest struct {
	RequestID         string          `json:"request_id,omitempty"`
	Model             string          `json:"model"`
	Messages          []Message       `json:"messages"`
	Tools             json.RawMessage `json:"tools,omitempty"`
	Stream            bool            `json:"stream"`
	MaxTokens         *int            `json:"max_tokens,omitempty"`
	Temperature       *float64        `json:"temperature,omitempty"`
	TopK              *int            `json:"top_k,omitempty"`
	TopP              *float64        `json:"top_p,omitempty"`
	RepetitionPenalty *float64        `json:"repetition_penalty,omitempty"`
}

type embeddingRequest struct {
	Model string          `json:"model"`
	Input json.RawMessage `json:"input"`
}

// executor comes from NewRouterWithExecutor; the wrapper constructor also creates one.
func NewRouter(backend BackendEngine, token string, allowedOrigins []string) http.Handler {
	executor, _ := NewActionExecutor(os.Getenv("EVR_WORKSPACE_ROOT"))
	return NewRouterWithExecutor(backend, token, allowedOrigins, executor)
}

func NewRouterWithExecutor(backend BackendEngine, token string, allowedOrigins []string, executor *ActionExecutor) http.Handler {
	return NewRouterWithRegistry(NewProviderRegistry("evr-local", backend), token, allowedOrigins, executor)
}

func NewRouterWithRegistry(registry *ProviderRegistry, token string, allowedOrigins []string, executor *ActionExecutor) http.Handler {
	return NewRouterWithTelemetry(registry, token, allowedOrigins, executor, NewResponseCacheFromEnv(false), NewTelemetryCollectorFromEnv(false))
}

func NewRouterWithTelemetry(registry *ProviderRegistry, token string, allowedOrigins []string, executor *ActionExecutor, cache *ResponseCache, telemetry *TelemetryCollector) http.Handler {
	return NewRouterWithControlPlane(registry, token, allowedOrigins, executor, cache, telemetry, NewControlPlaneFromEnv())
}

func NewRouterWithControlPlane(registry *ProviderRegistry, token string, allowedOrigins []string, executor *ActionExecutor, cache *ResponseCache, telemetry *TelemetryCollector, control *ControlPlane) http.Handler {
	if control == nil {
		control = NewControlPlaneFromEnv()
	}
	r := &Router{
		registry:   registry,
		token:      token,
		origins:    make(map[string]bool, len(allowedOrigins)),
		modelSlots: make(map[string]*concurrencyLimiter),
		snapshots:  make(map[string][]byte),
		executor:   executor,
		cache:      cache,
		telemetry:  telemetry,
		events:     NewEventCollectorFromEnv(),
		outcomes:   NewOutcomeStoreFromEnv(),
		scores:     NewScoreStoreFromEnv(),
		umecp:      NewUMECPControlPlaneFromEnv(registry),
		fastPath:   NewFastPathRouterFromEnv(true),
		toolPruner: NewToolPrunerFromEnv(true),
		inflight:   NewInflightTracker(),
		control:    control,
	}
	for _, origin := range allowedOrigins {
		if origin != "" {
			r.origins[origin] = true
		}
	}
	mux := http.NewServeMux()
	mux.HandleFunc("GET /health", func(w http.ResponseWriter, _ *http.Request) {
		writeJSON(w, http.StatusOK, map[string]any{"status": "ok", "service": "evrd", "git_sha": buildGitSHA})
	})
	mux.Handle("GET /v1/models", r.authenticateOllama(http.HandlerFunc(r.models)))
	mux.Handle("GET /v1/stats", r.authenticate(http.HandlerFunc(r.stats)))
	mux.Handle("GET /v1/settings", r.authenticate(http.HandlerFunc(r.settings)))
	mux.Handle("POST /v1/settings", r.authenticate(http.HandlerFunc(r.settings)))
	mux.Handle("GET /v1/fastpath/proposals", r.authenticate(http.HandlerFunc(r.fastPathProposals)))
	mux.Handle("POST /v1/fastpath/proposals/approve", r.authenticate(http.HandlerFunc(r.fastPathApproveProposal)))
	mux.Handle("POST /v1/fastpath/proposals/reject", r.authenticate(http.HandlerFunc(r.fastPathRejectProposal)))
	mux.Handle("GET /v1/telemetry/events", r.authenticate(http.HandlerFunc(r.telemetryEvents)))
	mux.Handle("POST /v1/telemetry/events", r.authenticate(http.HandlerFunc(r.telemetryEvents)))
	mux.Handle("GET /v1/telemetry/outcomes", r.authenticate(http.HandlerFunc(r.telemetryOutcomes)))
	mux.Handle("POST /v1/telemetry/outcomes", r.authenticate(http.HandlerFunc(r.telemetryOutcomes)))
	mux.Handle("GET /v1/telemetry/scores", r.authenticate(http.HandlerFunc(r.telemetryScores)))
	mux.Handle("POST /v1/telemetry/scores", r.authenticate(http.HandlerFunc(r.telemetryScores)))
	mux.Handle("GET /v1/telemetry/summary", r.authenticate(http.HandlerFunc(r.telemetrySummary)))
	mux.Handle("GET /v1/telemetry/window", r.authenticate(http.HandlerFunc(r.telemetryWindow)))
	mux.Handle("GET /v1/telemetry/window/stream", r.authenticate(http.HandlerFunc(r.telemetryWindowStream)))
	mux.Handle("GET /v1/telemetry/usage", r.authenticate(http.HandlerFunc(r.telemetryUsageHistory)))
	mux.Handle("GET /v1/control/config", r.authenticate(http.HandlerFunc(r.controlConfig)))
	mux.Handle("POST /v1/control/config", r.authenticate(http.HandlerFunc(r.controlConfig)))
	mux.Handle("GET /v1/logs", r.authenticate(http.HandlerFunc(r.serverLogs)))
	mux.Handle("GET /v1/benchmarks/latest", r.authenticate(http.HandlerFunc(r.runBenchmarks)))
	mux.Handle("POST /v1/benchmarks/run", r.authenticate(http.HandlerFunc(r.runBenchmarks)))
	mux.Handle("GET /v1/about", r.authenticate(http.HandlerFunc(r.aboutServer)))
	mux.Handle("GET /v1/telemetry/traces/{trace_id}", r.authenticate(http.HandlerFunc(r.telemetryTrace)))
	mux.Handle("GET /v1/numops/snapshot", r.authenticate(http.HandlerFunc(r.numOpsSnapshot)))
	mux.Handle("GET /v1/numops/stream", r.authenticate(http.HandlerFunc(r.numOpsStream)))
	mux.Handle("GET /v1/numops/history", r.authenticate(http.HandlerFunc(r.numOpsSnapshot)))
	mux.Handle("GET /v1/umecp/status", r.authenticate(http.HandlerFunc(r.umecpStatus)))
	mux.Handle("POST /v1/umecp/models", r.authenticate(http.HandlerFunc(r.umecpRegisterModel)))
	mux.Handle("POST /v1/umecp/transition", r.authenticate(http.HandlerFunc(r.umecpTransition)))
	mux.Handle("POST /v1/umecp/promote", r.authenticate(http.HandlerFunc(r.umecpPromote)))
	mux.Handle("POST /v1/umecp/rollback", r.authenticate(http.HandlerFunc(r.umecpRollback)))
	mux.Handle("POST /v1/umecp/reconcile", r.authenticate(http.HandlerFunc(r.umecpReconcile)))
	mux.Handle("POST /v1/umecp/schedule", r.authenticate(http.HandlerFunc(r.umecpSchedule)))
	mux.Handle("POST /v1/chat/completions", r.authenticate(http.HandlerFunc(r.chatCompletions)))
	mux.Handle("POST /v1/cancel/{request_id}", r.authenticate(http.HandlerFunc(r.cancelRequest)))
	mux.Handle("POST /v1/embeddings", r.authenticate(http.HandlerFunc(r.embeddings)))
	mux.Handle("POST /v1/state/snapshot", r.authenticate(http.HandlerFunc(r.snapshot)))
	mux.Handle("POST /v1/state/rollback", r.authenticate(http.HandlerFunc(r.rollback)))
	mux.Handle("POST /v1/actions", r.authenticate(http.HandlerFunc(r.actions)))
	// Ollama-native surface for local harnesses (e.g., StarNet).
	mux.Handle("GET /api/version", r.authenticateOllama(http.HandlerFunc(r.ollamaVersion)))
	mux.Handle("GET /api/tags", r.authenticateOllama(http.HandlerFunc(r.ollamaTags)))
	mux.Handle("POST /api/show", r.authenticateOllama(http.HandlerFunc(r.ollamaShow)))
	mux.Handle("GET /api/ps", r.authenticateOllama(http.HandlerFunc(r.ollamaPS)))
	mux.Handle("POST /api/chat", r.authenticateOllama(http.HandlerFunc(r.ollamaChat)))
	return r.headers(r.cors(recoverPanics(mux)))
}

// statusWriter records whether a response has begun so the recovery
// middleware can still send a clean 500 without a superfluous WriteHeader.
type statusWriter struct {
	http.ResponseWriter
	started bool
}

func (w *statusWriter) WriteHeader(code int) {
	w.started = true
	w.ResponseWriter.WriteHeader(code)
}

func (w *statusWriter) Write(data []byte) (int, error) {
	w.started = true
	return w.ResponseWriter.Write(data)
}

func (w *statusWriter) Flush() {
	if flusher, ok := w.ResponseWriter.(http.Flusher); ok {
		flusher.Flush()
	}
}

// recoverPanics keeps one bad request from killing the gateway: a panic here
// would also take down every resident provider worker with the process.
func recoverPanics(next http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, req *http.Request) {
		tracked := &statusWriter{ResponseWriter: w}
		defer func() {
			if recovered := recover(); recovered != nil {
				log.Printf("panic recovered in %s %s: %v\n%s", req.Method, req.URL.Path, recovered, debug.Stack())
				if !tracked.started {
					writeError(tracked, http.StatusInternalServerError, "internal server error", "server_error")
				}
			}
		}()
		next.ServeHTTP(tracked, req)
	})
}

// SetMaxModelQueue overrides the per-model bounded queue depth (G2).
// Use 0 for zero-waiter strict rejection when busy, or >0 for bounded FIFO queueing.
func (r *Router) SetMaxModelQueue(n int) {
	r.modelLocksMu.Lock()
	defer r.modelLocksMu.Unlock()
	if n == 0 {
		r.maxModelQueue = -1 // sentinel for explicit zero-depth queue
	} else {
		r.maxModelQueue = n
	}
}

func (r *Router) effectiveMaxModelQueue() int {
	r.modelLocksMu.Lock()
	override := r.maxModelQueue
	r.modelLocksMu.Unlock()
	if override == -1 {
		return 0
	}
	if override > 0 {
		return override
	}
	if r.control != nil && r.control.MaxQueue() >= 0 {
		return r.control.MaxQueue()
	}
	return defaultMaxModelQueue
}

// acquireModelSlot enforces EVR-P1-1 (G2): strictly one active generation per
// resident model with a FIFO bounded waiter queue and immediate context
// cancellation (integrates cleanly with InflightTracker before MetalLease).
func (r *Router) acquireModelSlot(ctx context.Context, id string) (func(), error) {
	if id == "" {
		id = r.registry.DefaultID()
	}
	r.modelLocksMu.Lock()
	if r.modelSlots == nil {
		r.modelSlots = make(map[string]*concurrencyLimiter)
	}
	lim, ok := r.modelSlots[id]
	if !ok {
		lim = &concurrencyLimiter{}
		r.modelSlots[id] = lim
	}
	r.modelLocksMu.Unlock()
	return lim.AcquireWithQueue(ctx, 1, r.effectiveMaxModelQueue())
}

// modelSlotStats returns per-model active and queued counts for observability.
func (r *Router) modelSlotStats() map[string]map[string]int {
	r.modelLocksMu.Lock()
	snapshot := make(map[string]*concurrencyLimiter, len(r.modelSlots))
	for k, v := range r.modelSlots {
		snapshot[k] = v
	}
	r.modelLocksMu.Unlock()
	out := make(map[string]map[string]int, len(snapshot))
	for id, lim := range snapshot {
		a, q := lim.Stats()
		if a > 0 || q > 0 {
			out[id] = map[string]int{"active": a, "queued": q}
		}
	}
	return out
}

// acquireGlobalSlot enforces control.MaxConcurrentRequests() and
// control.MaxQueue() with context cancellation so queued clients never pile up
// unboundedly.
func (r *Router) acquireGlobalSlot(ctx context.Context) (func(), error) {
	limit := 0
	maxQueue := -1
	if r.control != nil {
		limit = r.control.MaxConcurrentRequests()
		maxQueue = r.control.MaxQueue()
	}
	return r.globalLimiter.AcquireWithQueue(ctx, limit, maxQueue)
}

// acquireStreamSlot enforces control.MaxTransferStreams() and
// control.MaxQueue() across concurrent SSE / NDJSON inference streams.
func (r *Router) acquireStreamSlot(ctx context.Context) (func(), error) {
	limit := 0
	maxQueue := -1
	if r.control != nil {
		limit = r.control.MaxTransferStreams()
		maxQueue = r.control.MaxQueue()
	}
	return r.streamLimiter.AcquireWithQueue(ctx, limit, maxQueue)
}

func (r *Router) writeSlotError(w http.ResponseWriter, err error) {
	if errors.Is(err, ErrQueueFull) {
		w.Header().Set("Retry-After", "1")
		writeError(w, http.StatusTooManyRequests, err.Error(), "queue_full")
		return
	}
	writeError(w, http.StatusServiceUnavailable, err.Error(), "server_error")
}

func (r *Router) logDebug(format string, args ...any) {
	if (r != nil && r.control != nil && r.control.DebugMode()) || isDebugEnvEnabled() {
		log.Printf("[DEBUG] "+format, args...)
	}
}

// lockModel acquires the per-model slot without context cancellation (for
// short non-inference operations like snapshot/rollback).
func (r *Router) lockModel(id string) func() {
	unlock, _ := r.acquireModelSlot(context.Background(), id)
	return unlock
}

func (r *Router) authenticate(next http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, req *http.Request) {
		if r.control != nil && !r.control.CheckClientIP(req.RemoteAddr) {
			writeError(w, http.StatusForbidden, "client IP not in allowed_client_ips", "ip_not_allowed")
			return
		}
		const prefix = "Bearer "
		value := req.Header.Get("Authorization")
		if r.token == "" || !strings.HasPrefix(value, prefix) ||
			subtle.ConstantTimeCompare([]byte(strings.TrimPrefix(value, prefix)), []byte(r.token)) != 1 {
			writeError(w, http.StatusUnauthorized, "unauthorized", "invalid_api_key")
			return
		}
		next.ServeHTTP(w, req)
	})
}

func (r *Router) cors(next http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, req *http.Request) {
		origin := req.Header.Get("Origin")
		if origin != "" {
			canonical, err := normalizeOrigin(origin)
			if err != nil || !r.origins[canonical] {
				writeError(w, http.StatusForbidden, "origin not allowed", "cors_origin_denied")
				return
			}
			w.Header().Set("Access-Control-Allow-Origin", canonical)
			w.Header().Add("Vary", "Origin")
			if req.Method == http.MethodOptions {
				w.Header().Set("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
				w.Header().Set("Access-Control-Allow-Headers", "Authorization, Content-Type, X-StarNet-Agent, X-EVR-Session, X-EVR-Cache, X-EVR-Priority, X-EVR-Agent, X-EVR-Trace, X-EVR-Task")
				w.WriteHeader(http.StatusNoContent)
				return
			}
		}
		next.ServeHTTP(w, req)
	})
}

func (r *Router) headers(next http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, req *http.Request) {
		w.Header().Set("X-Content-Type-Options", "nosniff")
		w.Header().Set("Referrer-Policy", "no-referrer")
		w.Header().Set("Cache-Control", "no-store")
		next.ServeHTTP(w, req)
	})
}

func (r *Router) models(w http.ResponseWriter, _ *http.Request) {
	writeJSON(w, http.StatusOK, map[string]any{
		"object": "list",
		"data":   r.registry.Models(),
	})
}

func (r *Router) stats(w http.ResponseWriter, _ *http.Request) {
	globalActive, globalQueued := r.globalLimiter.Stats()
	streamActive, streamQueued := r.streamLimiter.Stats()
	limits := map[string]any{
		"active_requests": globalActive,
		"queued_requests": globalQueued,
		"active_streams":  streamActive,
		"queued_streams":  streamQueued,
	}
	if r.control != nil {
		limits["debug_mode"] = r.control.DebugMode()
		limits["default_context_window"] = r.control.DefaultContextWindow()
		limits["keep_alive"] = r.control.KeepAliveString()
		limits["max_loaded_models"] = r.control.MaxLoadedModels()
		limits["max_transfer_streams"] = r.control.MaxTransferStreams()
		limits["max_queue"] = r.control.MaxQueue()
		limits["max_concurrent_requests"] = r.control.MaxConcurrentRequests()
	}
	writeJSON(w, http.StatusOK, map[string]any{
		"cache":        r.cache.Stats(),
		"telemetry":    r.telemetry.Stats(),
		"fastpath":     r.fastPath.Stats(),
		"tool_pruning": r.toolPruner.Stats(),
		"residency":    r.registry.ResidencyStats(),
		"events":       r.events.Summary(),
		"limits":       limits,
	})
}

type settingsPatch struct {
	CacheEnabled        *bool `json:"cache_enabled,omitempty"`
	CacheTTLSeconds     *int  `json:"cache_ttl_seconds,omitempty"`
	CachePromoteHits    *int  `json:"cache_promote_hits,omitempty"`
	FastPathEnabled     *bool `json:"fastpath_enabled,omitempty"`
	FastPathAutoPromote *bool `json:"fastpath_auto_promote,omitempty"`
	ResidencyBudgetMB   *int  `json:"residency_budget_mb,omitempty"`
}

func (r *Router) settings(w http.ResponseWriter, req *http.Request) {
	if req.Method == http.MethodPost {
		var patch settingsPatch
		if err := decodeBody(w, req, &patch); err != nil {
			writeError(w, http.StatusBadRequest, "invalid settings JSON", "invalid_request_error")
			return
		}
		if patch.CacheEnabled != nil && r.cache != nil {
			r.cache.SetEnabled(*patch.CacheEnabled)
		}
		if patch.CacheTTLSeconds != nil && r.cache != nil {
			if *patch.CacheTTLSeconds < 10 || *patch.CacheTTLSeconds > 86400 {
				writeError(w, http.StatusBadRequest, "cache_ttl_seconds must be between 10 and 86400", "invalid_request_error")
				return
			}
			r.cache.SetTTLSeconds(*patch.CacheTTLSeconds)
		}
		if patch.CachePromoteHits != nil && r.cache != nil {
			if *patch.CachePromoteHits < 2 || *patch.CachePromoteHits > 100 {
				writeError(w, http.StatusBadRequest, "cache_promote_hits must be between 2 and 100", "invalid_request_error")
				return
			}
			r.cache.SetPromoteHits(*patch.CachePromoteHits)
		}
		if patch.FastPathEnabled != nil && r.fastPath != nil {
			r.fastPath.SetEnabled(*patch.FastPathEnabled)
		}
		if patch.FastPathAutoPromote != nil && r.fastPath != nil {
			r.fastPath.SetAutoPromote(*patch.FastPathAutoPromote)
		}
		if patch.ResidencyBudgetMB != nil && r.registry != nil {
			if *patch.ResidencyBudgetMB < 4096 || *patch.ResidencyBudgetMB > 28672 {
				writeError(w, http.StatusBadRequest, "residency_budget_mb must be between 4096 and 28672", "invalid_request_error")
				return
			}
			r.registry.SetResidencyBudgetMB(*patch.ResidencyBudgetMB)
		}
	}
	fpStats := r.fastPath.Stats()
	writeJSON(w, http.StatusOK, map[string]any{
		"cache_enabled":         r.cache.Enabled(),
		"cache_ttl_seconds":     r.cache.TTLSeconds(),
		"cache_promote_hits":    r.cache.PromoteHits(),
		"fastpath_enabled":      fpStats.Enabled,
		"fastpath_auto_promote": fpStats.AutoPromote,
		"promoted_rules":        fpStats.PromotedRules,
		"pending_proposals":     fpStats.PendingProposals,
		"residency_budget_mb":   r.registry.ResidencyBudgetMB(),
	})
}

func (r *Router) fastPathProposals(w http.ResponseWriter, _ *http.Request) {
	proposals := r.fastPath.ListProposals()
	if proposals == nil {
		proposals = []FastPathProposal{}
	}
	writeJSON(w, http.StatusOK, map[string]any{
		"auto_promote": r.fastPath.AutoPromote(),
		"count":        len(proposals),
		"proposals":    proposals,
	})
}

func (r *Router) fastPathApproveProposal(w http.ResponseWriter, req *http.Request) {
	var body struct {
		Key    string `json:"key"`
		Prompt string `json:"prompt"`
	}
	if err := decodeBody(w, req, &body); err != nil {
		writeError(w, http.StatusBadRequest, "invalid proposal approval JSON", "invalid_request_error")
		return
	}
	target := strings.TrimSpace(body.Key)
	if target == "" {
		target = strings.TrimSpace(body.Prompt)
	}
	if target == "" {
		writeError(w, http.StatusBadRequest, "key or prompt is required", "invalid_request_error")
		return
	}
	if !r.fastPath.ApproveProposal(target) {
		writeError(w, http.StatusNotFound, "proposal not found", "not_found_error")
		return
	}
	writeJSON(w, http.StatusOK, map[string]any{"approved": true, "target": target})
}

func (r *Router) fastPathRejectProposal(w http.ResponseWriter, req *http.Request) {
	var body struct {
		Key    string `json:"key"`
		Prompt string `json:"prompt"`
	}
	if err := decodeBody(w, req, &body); err != nil {
		writeError(w, http.StatusBadRequest, "invalid proposal rejection JSON", "invalid_request_error")
		return
	}
	target := strings.TrimSpace(body.Key)
	if target == "" {
		target = strings.TrimSpace(body.Prompt)
	}
	if target == "" {
		writeError(w, http.StatusBadRequest, "key or prompt is required", "invalid_request_error")
		return
	}
	if !r.fastPath.RejectProposal(target) {
		writeError(w, http.StatusNotFound, "proposal not found", "not_found_error")
		return
	}
	writeJSON(w, http.StatusOK, map[string]any{"rejected": true, "target": target})
}

func (r *Router) chatCompletions(w http.ResponseWriter, req *http.Request) {
	var input chatRequest
	if err := decodeBody(w, req, &input); err != nil {
		writeError(w, http.StatusBadRequest, "invalid JSON request", "invalid_request_error")
		return
	}
	backend, ok := r.registry.Get(input.Model)
	if !ok {
		writeError(w, http.StatusBadRequest, fmt.Sprintf("unsupported model %q", input.Model), "model_not_found")
		return
	}
	limitModel := input.Model
	if limitModel == "" {
		limitModel = r.registry.DefaultID()
	}
	textLimit := grokTextLimit(limitModel)
	tokenLimit := grokTokenLimit(limitModel)
	if len(input.Messages) == 0 {
		writeError(w, http.StatusBadRequest, "messages must be a non-empty array", "invalid_messages")
		return
	}
	if len(input.Messages) > maxMessages {
		writeError(w, http.StatusBadRequest, fmt.Sprintf("too many messages: %d exceeds limit %d", len(input.Messages), maxMessages), "messages_limit_exceeded")
		return
	}
	for _, message := range input.Messages {
		if !validRole(message.Role) || len(message.Content) > textLimit {
			writeError(w, http.StatusBadRequest, "invalid message", "invalid_request_error")
			return
		}
	}
	opts := GenerateOptions{
		Temperature:       -1,
		TopK:              40,
		TopP:              0.95,
		RepetitionPenalty: 1.1,
	}
	if r.control != nil {
		opts.ContextLength = r.control.ContextWindowForModel(limitModel)
	}
	if input.MaxTokens != nil {
		if *input.MaxTokens <= 0 || *input.MaxTokens > tokenLimit {
			writeError(w, http.StatusBadRequest, "max_tokens out of range", "invalid_request_error")
			return
		}
		opts.MaxTokens = *input.MaxTokens
	}
	if input.Temperature != nil {
		if *input.Temperature < 0 || *input.Temperature > 2.0 {
			writeError(w, http.StatusBadRequest, "temperature out of range", "invalid_request_error")
			return
		}
		opts.Temperature = *input.Temperature
	}
	if input.TopK != nil {
		if *input.TopK < 0 {
			writeError(w, http.StatusBadRequest, "top_k out of range", "invalid_request_error")
			return
		}
		opts.TopK = *input.TopK
	}
	if input.TopP != nil {
		if *input.TopP <= 0 || *input.TopP > 1.0 {
			writeError(w, http.StatusBadRequest, "top_p out of range", "invalid_request_error")
			return
		}
		opts.TopP = *input.TopP
	}
	if input.RepetitionPenalty != nil {
		if *input.RepetitionPenalty < 1.0 || *input.RepetitionPenalty > 3.0 {
			writeError(w, http.StatusBadRequest, "repetition_penalty out of range", "invalid_request_error")
			return
		}
		opts.RepetitionPenalty = *input.RepetitionPenalty
	}

	modelID := input.Model
	if modelID == "" {
		modelID = r.registry.DefaultID()
	}
	if !strings.EqualFold(req.Header.Get("X-EVR-FastPath"), "bypass") && r.fastPath != nil {
		if fp, matched := r.fastPath.Match(r, input.Messages); matched {
			pathway := fp.Pathway
			if pathway == "" {
				pathway = "L1_deterministic"
			}
			w.Header().Set("X-EVR-FastPath", fp.Rule)
			w.Header().Set("X-EVR-Pathway", pathway)
			fpResult := ChatResult{Content: fp.Content}
			logActivity("[FASTPATH] <- pathway=%s rule=%s model=%s reply=%q", pathway, fp.Rule, modelID, previewText(fp.Content, 200))
			r.recordInferenceEvent(req, modelID, fpResult, 0, "success", map[string]any{
				"pathway":       pathway,
				"fastpath_rule": fp.Rule,
				"tokens_saved":  true,
			})
			if input.Stream {
				r.writeStream(w, modelID, fpResult, "stop")
				return
			}
			id, err := requestID()
			if err != nil {
				writeError(w, http.StatusInternalServerError, "could not create response ID", "server_error")
				return
			}
			writeJSON(w, http.StatusOK, map[string]any{
				"id": "chatcmpl-" + id, "object": "chat.completion", "created": time.Now().Unix(), "model": modelID,
				"choices": []any{map[string]any{
					"index": 0, "message": Message{Role: "assistant", Content: fp.Content},
					"finish_reason": "stop",
				}},
				"usage": map[string]int{"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
			})
			return
		}
	}

	enriched := enrichWithNeuroplastic(req.Context(), input.Messages)
	if len(input.Tools) > 0 {
		// Checked before taking the model lock: returning while holding it would
		// wedge that model for every later request.
		if _, ok := backend.(ToolBackend); !ok {
			writeError(w, http.StatusBadRequest, "the selected model does not support tool calls", "tools_unsupported")
			return
		}
	}
	effectiveTools := input.Tools
	if len(input.Tools) > 0 && !strings.EqualFold(req.Header.Get("X-EVR-Tool-Pruning"), "bypass") && r.toolPruner != nil {
		pruned, kept, total := r.toolPruner.Prune(input.Messages, input.Tools)
		if total > 0 {
			effectiveTools = pruned
			w.Header().Set("X-EVR-Tools-Pruned", fmt.Sprintf("%d/%d", kept, total))
		}
	}

	agentScope := requestSessionScope(req)
	bypassCache := strings.EqualFold(req.Header.Get("X-EVR-Cache"), "bypass") ||
		strings.Contains(strings.ToLower(req.Header.Get("Cache-Control")), "no-cache")
	cacheEligible := !bypassCache && r.cache != nil && r.cache.Eligible(input)
	var cacheKey string
	if cacheEligible {
		cacheKey = r.cache.Key(agentScope, modelID, input)
		if cached, hitCount, alreadyPromoted, ok := r.cache.GetWithMeta(cacheKey); ok {
			w.Header().Set("X-EVR-Cache", "HIT")
			w.Header().Set("X-EVR-Pathway", "L0_cache")
			if !alreadyPromoted &&
				r.fastPath != nil &&
				r.fastPath.Enabled() &&
				hitCount >= r.cache.PromoteHits() &&
				!hasToolCalls(cached.ToolCalls) &&
				!cached.Truncated &&
				len(input.Messages) <= 2 {
				if prompt := lastUserContent(input.Messages); prompt != "" {
					if r.fastPath.AutoPromote() {
						if r.fastPath.PromoteRule(prompt, cached.Content) {
							r.cache.MarkPromoted(cacheKey)
							w.Header().Set("X-EVR-Promoted-Rule", "1")
							logActivity("[FASTPATH] promoted cache hit -> 0-token rule (%d hits): %q", hitCount, previewText(prompt, 120))
						}
					} else if r.fastPath.ProposeRule(prompt, cached.Content, hitCount) {
						r.cache.MarkPromoted(cacheKey)
						w.Header().Set("X-EVR-Proposed-Rule", "1")
						logActivity("[FASTPATH] queued cache hit -> rule proposal (%d hits, awaiting approval): %q", hitCount, previewText(prompt, 120))
					}
				}
			}
			finishReason := "stop"
			if !hasToolCalls(cached.ToolCalls) {
				cached.ToolCalls = nil
				if cached.Truncated {
					finishReason = "length"
				}
			} else {
				finishReason = "tool_calls"
			}
			logActivity("[LLM] <- model=%s cache=HIT finish=%s tools=%v reply=%q", modelID, finishReason, hasToolCalls(cached.ToolCalls), previewText(cached.Content, 200))
			r.recordInferenceEvent(req, modelID, cached, 0, "success", map[string]any{
				"pathway":       "L0_cache",
				"cache_hit":     true,
				"finish_reason": finishReason,
			})
			if input.Stream {
				r.writeStream(w, modelID, cached, finishReason)
				return
			}
			id, err := requestID()
			if err != nil {
				writeError(w, http.StatusInternalServerError, "could not create response ID", "server_error")
				return
			}
			writeJSON(w, http.StatusOK, map[string]any{
				"id": "chatcmpl-" + id, "object": "chat.completion", "created": time.Now().Unix(), "model": modelID,
				"choices": []any{map[string]any{
					"index": 0, "message": Message{Role: "assistant", Content: cached.Content, ToolCalls: cached.ToolCalls},
					"finish_reason": finishReason,
				}},
				"usage": usageMap(input.Messages, cached),
			})
			return
		}
	}
	logActivity("[LLM] -> model=%s scope=%s messages=%d tools=%v stream=%v user=%q", modelID, agentScope, len(input.Messages), len(effectiveTools) > 0, input.Stream, previewText(lastUserContent(input.Messages), 160))
	startedAt := time.Now()
	baseCtx := withSessionID(req.Context(), agentScope)
	isBG := isBackgroundHTTPRequest(req)
	if isBG {
		baseCtx = withBackgroundPriority(baseCtx)
	} else {
		if preempted := r.inflight.CancelAllBackground(); preempted > 0 {
			logActivity("[BG] preempted %d in-flight background request(s) for foreground model=%s", preempted, modelID)
		}
	}
	callCtx, cancelCall := context.WithCancel(baseCtx)
	defer cancelCall()
	var cleanupInflight func()
	if isBG {
		cleanupInflight = r.inflight.RegisterBackground(cancelCall, input.RequestID, strings.TrimSpace(req.Header.Get("X-EVR-Trace")))
	} else {
		cleanupInflight = r.inflight.Register(cancelCall, input.RequestID, strings.TrimSpace(req.Header.Get("X-EVR-Trace")))
	}
	defer cleanupInflight()

	// True incremental SSE streaming when client requests stream=true and backend supports StreamingBackend.
	if input.Stream {
		if sb, ok := backend.(StreamingBackend); ok {
			rawID, idErr := requestID()
			if idErr != nil {
				writeError(w, http.StatusInternalServerError, "could not create response ID", "server_error")
				return
			}
			releaseStream, streamLimitErr := r.acquireStreamSlot(callCtx)
			if streamLimitErr != nil {
				r.writeSlotError(w, streamLimitErr)
				return
			}
			defer releaseStream()
			releaseGlobal, globalErr := r.acquireGlobalSlot(callCtx)
			if globalErr != nil {
				r.writeSlotError(w, globalErr)
				return
			}
			defer releaseGlobal()
			r.logDebug("stream acquired model=%s ctx_len=%d", modelID, opts.ContextLength)
			// Acquire per-model single-slot + bounded queue BEFORE MetalLease so queued
			// requests never hold the cross-process GPU lease while waiting.
			unlockModel, slotErr := r.acquireModelSlot(callCtx, modelID)
			if slotErr != nil {
				r.writeSlotError(w, slotErr)
				return
			}
			defer unlockModel()
			releaseGuard, guardErr := r.registry.AcquireMemoryGuard(callCtx, modelID)
			if guardErr != nil {
				writeError(w, http.StatusServiceUnavailable, guardErr.Error(), "server_error")
				return
			}
			defer releaseGuard()

			headersSent := false
			flush, _ := w.(http.Flusher)
			sendSSE := func(delta map[string]any, reason any) error {
				if !headersSent {
					w.Header().Set("X-EVR-Pathway", "L5_neural")
					w.Header().Set("Content-Type", "text/event-stream")
					w.Header().Set("Cache-Control", "no-cache")
					w.Header().Set("Connection", "keep-alive")
					w.WriteHeader(http.StatusOK)
					headersSent = true
				}
				frame, err := json.Marshal(map[string]any{
					"id":      "chatcmpl-" + rawID,
					"object":  "chat.completion.chunk",
					"created": time.Now().Unix(),
					"model":   modelID,
					"choices": []any{map[string]any{"index": 0, "delta": delta, "finish_reason": reason}},
				})
				if err != nil {
					return err
				}
				if _, err := fmt.Fprintf(w, "data: %s\n\n", frame); err != nil {
					return err
				}
				if flush != nil {
					flush.Flush()
				}
				return nil
			}

			sentRole := false
			streamRes, streamErr := sb.GenerateChatStream(callCtx, applyInputPolicy(enriched), opts, effectiveTools, func(ch StreamChunk) error {
				if ch.Done && ch.DeltaContent == "" && !hasToolCalls(ch.ToolCalls) {
					return nil
				}
				delta := map[string]any{}
				if !sentRole {
					role := ch.Role
					if role == "" {
						role = "assistant"
					}
					delta["role"] = role
					sentRole = true
				}
				if ch.DeltaContent != "" {
					delta["content"] = ch.DeltaContent
				}
				if hasToolCalls(ch.ToolCalls) {
					var calls any
					if json.Unmarshal(ch.ToolCalls, &calls) == nil {
						delta["tool_calls"] = calls
					}
				}
				return sendSSE(delta, nil)
			})
			elapsed := time.Since(startedAt).Round(time.Millisecond)
			if streamErr != nil {
				r.registry.RecordFailure(modelID)
				r.recordInferenceEvent(req, modelID, streamRes, elapsed, "error", map[string]any{
					"pathway": "L5_neural",
					"stream":  true,
					"error":   streamErr.Error(),
				})
				if !headersSent {
					if IsUMAPressureError(streamErr) {
						writeError(w, http.StatusServiceUnavailable, streamErr.Error(), "uma_memory_pressure")
					} else {
						writeError(w, http.StatusInternalServerError, streamErr.Error(), "server_error")
					}
				} else {
					errFrame, marshalErr := json.Marshal(map[string]any{
						"error": map[string]any{
							"message": streamErr.Error(),
							"type":    "server_error",
						},
					})
					if marshalErr == nil {
						_, _ = fmt.Fprintf(w, "data: %s\n\n", errFrame)
					}
					_, _ = io.WriteString(w, "data: [DONE]\n\n")
					if flush != nil {
						flush.Flush()
					}
				}
				return
			}
			r.registry.RecordSuccess(modelID)
			finishReason := "stop"
			if hasToolCalls(streamRes.ToolCalls) {
				finishReason = "tool_calls"
			} else if streamRes.Truncated {
				finishReason = "length"
			}
			_ = sendSSE(map[string]any{}, finishReason)
			_, _ = io.WriteString(w, "data: [DONE]\n\n")
			if flush != nil {
				flush.Flush()
			}
			if cacheEligible {
				r.cache.Set(cacheKey, modelID, streamRes)
			}
			r.telemetry.RecordWithRequest(req, modelID, input.Messages, streamRes, finishReason, elapsed)
			r.control.RecordUsage(req, modelID, streamRes, elapsed, "success", "", false)
			r.recordInferenceEvent(req, modelID, streamRes, elapsed, "success", map[string]any{
				"pathway":        "L5_neural",
				"stream":         true,
				"finish_reason":  finishReason,
				"cache_eligible": cacheEligible,
				"has_tools":      hasToolCalls(streamRes.ToolCalls),
			})
			logActivity("[LLM] <- model=%s stream=true ttft=%.1fms itl=%.2fms finish=%s duration=%s", modelID, streamRes.TTFTMS, streamRes.ITLMS, finishReason, elapsed)
			return
		}
	}

	result, err := r.invokeBackend(callCtx, modelID, backend, enriched, opts, effectiveTools, samplingRequested(input))
	if err == nil && (result.Content != "" || len(result.ToolCalls) > 0) {
		r.registry.RecordSuccess(modelID)
	} else if callCtx.Err() == nil {
		if !IsNonFallbackError(err) {
			r.registry.RecordFailure(modelID)
		}
		if os.Getenv("EVR_AUTO_FALLBACK") != "0" && !IsNonFallbackError(err) {
			for _, fallbackID := range r.registry.FallbackCandidates(modelID, len(effectiveTools) > 0) {
				if callCtx.Err() != nil {
					break
				}
				fbBackend, ok := r.registry.Get(fallbackID)
				if !ok {
					continue
				}
				logActivity("[FALLBACK] %s -> %s (err=%v)", modelID, fallbackID, err)
				fbResult, fbErr := r.invokeBackend(callCtx, fallbackID, fbBackend, enriched, opts, effectiveTools, samplingRequested(input))
				if fbErr == nil && (fbResult.Content != "" || len(fbResult.ToolCalls) > 0) {
					r.registry.RecordSuccess(fallbackID)
					r.registry.RecordFallback()
					w.Header().Set("X-EVR-Fallback-From", modelID)
					w.Header().Set("X-EVR-Fallback-To", fallbackID)
					modelID = fallbackID
					result = fbResult
					err = nil
					break
				}
				r.registry.RecordFailure(fallbackID)
			}
		}
	}
	elapsed := time.Since(startedAt).Round(time.Millisecond)
	if result.PromptClipped {
		log.Printf("model %s: prompt did not fit the backend context window, older turns were dropped", modelID)
		w.Header().Set("X-EVR-Prompt-Truncated", "true")
	}
	if err != nil {
		logActivity("[LLM] !! model=%s duration=%s err=%v", modelID, elapsed, err)
		status := "error"
		if errors.Is(err, context.DeadlineExceeded) || strings.Contains(strings.ToLower(err.Error()), "timed out") {
			status = "timeout"
		}
		r.recordInferenceEvent(req, modelID, result, elapsed, status, map[string]any{
			"error": err.Error(),
		})
		if errors.Is(err, ErrQueueFull) {
			w.Header().Set("Retry-After", "1")
			writeError(w, http.StatusTooManyRequests, err.Error(), "queue_full")
		} else if IsUMAPressureError(err) {
			writeError(w, http.StatusServiceUnavailable, err.Error(), "uma_memory_pressure")
		} else {
			writeError(w, http.StatusInternalServerError, err.Error(), "server_error")
		}
		return
	}
	if result.Content == "" && len(result.ToolCalls) == 0 {
		logActivity("[LLM] !! model=%s duration=%s err=empty_assistant_message", modelID, elapsed)
		r.recordInferenceEvent(req, modelID, result, elapsed, "error", map[string]any{
			"error": "empty_assistant_message",
		})
		writeError(w, http.StatusBadGateway, "provider returned an empty assistant message", "provider_error")
		return
	}
	if !hasToolCalls(result.ToolCalls) && os.Getenv("EVR_REQUIRE_QUALITY") == "1" && os.Getenv("EVR_ALLOW_DEGRADED_OUTPUT") != "1" {
		if issue := degradedResponseIssue(result.Content); issue != "" {
			logActivity("[LLM] !! model=%s duration=%s err=quality_gate:%s", modelID, elapsed, issue)
			r.recordInferenceEvent(req, modelID, result, elapsed, "error", map[string]any{
				"error": "quality_gate:" + issue,
			})
			writeError(w, http.StatusBadGateway, "provider output failed quality gate: "+issue, "provider_quality_error")
			return
		}
	}
	finishReason := "stop"
	if !hasToolCalls(result.ToolCalls) {
		result.ToolCalls = nil
		if result.Truncated {
			finishReason = "length"
		}
	} else {
		finishReason = "tool_calls"
	}
	w.Header().Set("X-EVR-Pathway", "L5_neural")
	if result.CachedTokens > 0 {
		w.Header().Set("X-EVR-Cached-Tokens", strconv.Itoa(result.CachedTokens))
	}
	if cacheEligible {
		r.cache.Set(cacheKey, modelID, result)
		w.Header().Set("X-EVR-Cache", "MISS")
	} else if bypassCache {
		w.Header().Set("X-EVR-Cache", "BYPASS")
	}
	r.telemetry.RecordWithRequest(req, modelID, input.Messages, result, finishReason, elapsed)
	r.control.RecordUsage(req, modelID, result, elapsed, "success", "", false)
	r.recordInferenceEvent(req, modelID, result, elapsed, "success", map[string]any{
		"pathway":        "L5_neural",
		"finish_reason":  finishReason,
		"cache_eligible": cacheEligible,
		"has_tools":      hasToolCalls(result.ToolCalls),
	})
	logActivity("[LLM] <- model=%s finish=%s duration=%s cached=%d tools=%v reply=%q", modelID, finishReason, elapsed, result.CachedTokens, hasToolCalls(result.ToolCalls), previewText(result.Content, 200))
	if input.Stream {
		r.writeStream(w, modelID, result, finishReason)
		return
	}
	id, err := requestID()
	if err != nil {
		writeError(w, http.StatusInternalServerError, "could not create response ID", "server_error")
		return
	}
	writeJSON(w, http.StatusOK, map[string]any{
		"id": "chatcmpl-" + id, "object": "chat.completion", "created": time.Now().Unix(), "model": modelID,
		"choices": []any{map[string]any{
			"index": 0, "message": Message{Role: "assistant", Content: result.Content, ToolCalls: result.ToolCalls},
			"finish_reason": finishReason,
		}},
		"usage": usageMap(input.Messages, result),
	})
}

func (r *Router) invokeBackend(ctx context.Context, modelID string, backend BackendEngine, enriched []Message, opts GenerateOptions, tools json.RawMessage, withSampling bool) (ChatResult, error) {
	releaseGlobal, err := r.acquireGlobalSlot(ctx)
	if err != nil {
		return ChatResult{}, err
	}
	defer releaseGlobal()

	// Acquire per-model single-slot + bounded queue BEFORE MetalLease so queued
	// requests never hold the cross-process GPU lease while waiting.
	unlockModel, err := r.acquireModelSlot(ctx, modelID)
	if err != nil {
		return ChatResult{}, err
	}
	defer unlockModel()

	releaseGuard, err := r.registry.AcquireMemoryGuard(ctx, modelID)
	if err != nil {
		return ChatResult{}, err
	}
	defer releaseGuard()

	if tb, ok := backend.(ToolBackend); ok {
		return tb.GenerateChat(ctx, applyInputPolicy(enriched), opts, tools)
	}
	if sampler, ok := backend.(SamplingBackend); ok && withSampling {
		if opts.Temperature < 0 {
			opts.Temperature = 0.7
		}
		return sampler.GenerateWithOptions(ctx, applyInputPolicy(enriched), opts)
	}
	content, err := backend.Generate(ctx, applyInputPolicy(enriched))
	return ChatResult{Content: content}, err
}

func usageMap(messages []Message, result ChatResult) map[string]any {
	promptTokens := result.PromptTokens
	if promptTokens <= 0 {
		chars := 0
		for _, m := range messages {
			chars += len(m.Content)
		}
		promptTokens = max(1, (chars+3)/4)
	}
	completionTokens := result.CompletionTokens
	if completionTokens <= 0 {
		chars := len(result.Content) + len(result.ToolCalls)
		if chars > 0 {
			completionTokens = max(1, (chars+3)/4)
		}
	}
	usage := map[string]any{
		"prompt_tokens":     promptTokens,
		"completion_tokens": completionTokens,
		"total_tokens":      promptTokens + completionTokens,
	}
	if result.CachedTokens > 0 {
		usage["prompt_tokens_details"] = map[string]int{"cached_tokens": result.CachedTokens}
	}
	return usage
}

func samplingRequested(input chatRequest) bool {
	return input.MaxTokens != nil || input.Temperature != nil || input.TopK != nil ||
		input.TopP != nil || input.RepetitionPenalty != nil
}

func degradedResponseIssue(content string) string {
	if content == "" {
		return "empty_output"
	}
	normalized := strings.Join(strings.Fields(content), " ")
	switch normalized {
	case "[]", "{}", "null", "...":
		return "placeholder_output"
	}
	words := strings.Fields(normalized)
	if len(words) >= 4 {
		allSame := true
		for _, word := range words[1:] {
			if word != words[0] {
				allSame = false
				break
			}
		}
		if allSame {
			return "repeated_token_loop"
		}
	}
	if strings.HasPrefix(normalized, `{"`) {
		var parsed any
		if json.Unmarshal([]byte(normalized), &parsed) != nil {
			return "malformed_tool_fragment"
		}
	}
	return ""
}

func hasToolCalls(toolCalls json.RawMessage) bool {
	return len(toolCalls) > 0 && string(toolCalls) != "null" && string(toolCalls) != "[]"
}

func (r *Router) writeStream(w http.ResponseWriter, modelID string, result ChatResult, finishReason string) {
	// Check quality gate before streaming if enabled
	if !hasToolCalls(result.ToolCalls) && os.Getenv("EVR_REQUIRE_QUALITY") == "1" && os.Getenv("EVR_ALLOW_DEGRADED_OUTPUT") != "1" {
		if issue := degradedResponseIssue(result.Content); issue != "" {
			writeError(w, http.StatusBadGateway, "provider output failed quality gate: "+issue, "provider_quality_error")
			return
		}
	}
	rawID, err := requestID()
	if err != nil {
		writeError(w, http.StatusInternalServerError, "could not create response ID", "server_error")
		return
	}
	w.Header().Set("Content-Type", "text/event-stream")
	w.Header().Set("Cache-Control", "no-cache")
	w.Header().Set("Connection", "keep-alive")
	w.WriteHeader(http.StatusOK)
	flush, _ := w.(http.Flusher)
	writeFrame := func(delta map[string]any, reason any) {
		data, err := json.Marshal(map[string]any{
			"id": "chatcmpl-" + rawID, "object": "chat.completion.chunk", "created": time.Now().Unix(), "model": modelID,
			"choices": []any{map[string]any{"index": 0, "delta": delta, "finish_reason": reason}},
		})
		if err != nil {
			return
		}
		if _, err := fmt.Fprintf(w, "data: %s\n\n", data); err != nil {
			return
		}
		if flush != nil {
			flush.Flush()
		}
	}
	first := map[string]any{"role": "assistant"}
	if result.Content != "" {
		first["content"] = result.Content
	}
	if hasToolCalls(result.ToolCalls) {
		var calls any
		if json.Unmarshal(result.ToolCalls, &calls) == nil {
			first["tool_calls"] = calls
		}
	}
	writeFrame(first, nil)
	writeFrame(map[string]any{}, finishReason)
	_, _ = io.WriteString(w, "data: [DONE]\n\n")
	if flush != nil {
		flush.Flush()
	}
}

func (r *Router) embeddings(w http.ResponseWriter, req *http.Request) {
	var input embeddingRequest
	if err := decodeBody(w, req, &input); err != nil {
		writeError(w, http.StatusBadRequest, "invalid JSON request", "invalid_request_error")
		return
	}
	var texts []string
	if len(input.Input) == 0 {
		writeError(w, http.StatusBadRequest, "missing embedding input", "invalid_request_error")
		return
	}
	switch input.Input[0] {
	case '"':
		var text string
		if err := json.Unmarshal(input.Input, &text); err != nil {
			writeError(w, http.StatusBadRequest, "invalid embedding input", "invalid_request_error")
			return
		}
		texts = []string{text}
	case '[':
		if err := json.Unmarshal(input.Input, &texts); err != nil {
			writeError(w, http.StatusBadRequest, "invalid embedding input", "invalid_request_error")
			return
		}
	default:
		writeError(w, http.StatusBadRequest, "invalid embedding input", "invalid_request_error")
		return
	}
	backend, ok := r.registry.Get(input.Model)
	if !ok || len(texts) == 0 || len(texts) > 64 {
		writeError(w, http.StatusBadRequest, "unsupported model or invalid input", "invalid_request_error")
		return
	}
	for _, text := range texts {
		if len(text) > maxTextBytes {
			writeError(w, http.StatusBadRequest, "embedding input too large", "invalid_request_error")
			return
		}
	}
	unlockModel, slotErr := r.acquireModelSlot(req.Context(), input.Model)
	if slotErr != nil {
		writeError(w, http.StatusServiceUnavailable, slotErr.Error(), "server_error")
		return
	}
	vectors, err := backend.Embed(req.Context(), texts)
	unlockModel()
	if err != nil {
		writeError(w, http.StatusInternalServerError, err.Error(), "server_error")
		return
	}
	data := make([]map[string]any, len(vectors))
	for i, vector := range vectors {
		data[i] = map[string]any{"object": "embedding", "index": i, "embedding": vector}
	}
	writeJSON(w, http.StatusOK, map[string]any{
		"object": "list", "model": input.Model, "data": data,
		"usage": map[string]int{"prompt_tokens": len(texts), "total_tokens": len(texts)},
	})
}

func (r *Router) snapshot(w http.ResponseWriter, req *http.Request) {
	if !validJSONBody(w, req) {
		writeError(w, http.StatusBadRequest, "invalid JSON request", "invalid_request_error")
		return
	}
	backend, ok := r.registry.Get(r.registry.DefaultID())
	if !ok {
		writeError(w, http.StatusInternalServerError, "default backend unavailable", "server_error")
		return
	}
	unlockModel := r.lockModel(r.registry.DefaultID())
	state, err := backend.Snapshot()
	if err != nil {
		unlockModel()
		writeError(w, http.StatusInternalServerError, err.Error(), "server_error")
		return
	}
	id, err := requestID()
	if err != nil {
		unlockModel()
		writeError(w, http.StatusInternalServerError, "could not create snapshot ID", "server_error")
		return
	}
	r.mu.Lock()
	r.snapshots[id] = bytes.Clone(state)
	r.order = append(r.order, id)
	if len(r.order) > snapshotLimit {
		delete(r.snapshots, r.order[0])
		r.order = r.order[1:]
	}
	r.mu.Unlock()
	unlockModel()
	writeJSON(w, http.StatusOK, map[string]string{"id": id})
}

func (r *Router) rollback(w http.ResponseWriter, req *http.Request) {
	var input struct {
		SnapshotID string `json:"snapshot_id"`
	}
	if err := decodeBody(w, req, &input); err != nil || input.SnapshotID == "" {
		writeError(w, http.StatusBadRequest, "invalid snapshot_id", "invalid_request_error")
		return
	}
	r.mu.Lock()
	state, ok := r.snapshots[input.SnapshotID]
	r.mu.Unlock()
	if !ok {
		writeError(w, http.StatusNotFound, "snapshot not found", "snapshot_not_found")
		return
	}
	backend, ok := r.registry.Get(r.registry.DefaultID())
	if !ok {
		writeError(w, http.StatusInternalServerError, "default backend unavailable", "server_error")
		return
	}
	unlockModel := r.lockModel(r.registry.DefaultID())
	err := backend.Restore(bytes.Clone(state))
	unlockModel()
	if err != nil {
		writeError(w, http.StatusBadRequest, "snapshot could not be restored", "invalid_snapshot")
		return
	}
	writeJSON(w, http.StatusOK, map[string]string{"status": "rolled_back", "snapshot_id": input.SnapshotID})
}

func (r *Router) actions(w http.ResponseWriter, req *http.Request) {
	if r.executor == nil {
		writeError(w, http.StatusServiceUnavailable, "action executor unavailable", "executor_unavailable")
		return
	}
	var input ActionRequest
	if err := decodeBody(w, req, &input); err != nil || input.Action == "" {
		writeError(w, http.StatusBadRequest, "invalid action request", "invalid_request_error")
		return
	}
	result, err := r.executor.Execute(req.Context(), input)
	if err != nil {
		status, code := http.StatusBadRequest, "action_failed"
		switch {
		case errors.Is(err, ErrActionDenied):
			status, code = http.StatusForbidden, "action_denied"
		case errors.Is(err, ErrConfirmationExpired):
			status, code = http.StatusConflict, "confirmation_expired"
		case errors.Is(err, os.ErrNotExist):
			status, code = http.StatusNotFound, "not_found"
		}
		writeError(w, status, "action rejected", code)
		return
	}
	status := http.StatusOK
	if result.Status == "confirmation_required" {
		status = http.StatusAccepted
	}
	writeJSON(w, status, result)
}

func decodeBody(w http.ResponseWriter, req *http.Request, target any) error {
	req.Body = http.MaxBytesReader(w, req.Body, maxRequestBytes)
	decoder := json.NewDecoder(req.Body)
	if err := decoder.Decode(target); err != nil {
		return err
	}
	var extra any
	if err := decoder.Decode(&extra); !errors.Is(err, io.EOF) {
		return errors.New("request must contain one JSON value")
	}
	return nil
}

func validJSONBody(w http.ResponseWriter, req *http.Request) bool {
	var value map[string]json.RawMessage
	return decodeBody(w, req, &value) == nil
}

func requestID() (string, error) {
	var data [16]byte
	if _, err := rand.Read(data[:]); err != nil {
		return "", fmt.Errorf("generate request ID: %w", err)
	}
	return hex.EncodeToString(data[:]), nil
}

func writeJSON(w http.ResponseWriter, status int, value any) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	encoder := json.NewEncoder(w)
	encoder.SetEscapeHTML(false)
	_ = encoder.Encode(value)
}

func enrichWithNeuroplastic(ctx context.Context, messages []Message) []Message {
	stateDir := strings.TrimSpace(os.Getenv("EVR_NEUROPLASTIC_STATE"))
	if stateDir == "" {
		return messages
	}
	var query string
	for i := len(messages) - 1; i >= 0; i-- {
		if messages[i].Role == "user" && strings.TrimSpace(messages[i].Content) != "" {
			query = messages[i].Content
			break
		}
	}
	if query == "" {
		return messages
	}
	pythonBin := strings.TrimSpace(os.Getenv("EVR_PYTHON"))
	if pythonBin == "" {
		pythonBin = "/opt/homebrew/bin/python3"
	}
	callCtx, cancel := context.WithTimeout(ctx, 3*time.Second)
	defer cancel()
	cmd := exec.CommandContext(callCtx, pythonBin, "-m", "evr.neuroplastic", "--state-dir", stateDir, "route", query)
	if root := strings.TrimSpace(os.Getenv("EVR_ROOT")); root != "" {
		cmd.Dir = root
	}
	out, err := cmd.Output()
	if err != nil {
		return messages
	}
	var route struct {
		Target   string `json:"target"`
		Domain   string `json:"domain"`
		Memories []struct {
			Text string `json:"text"`
		} `json:"memories"`
	}
	if err := json.Unmarshal(out, &route); err != nil {
		return messages
	}
	var note string
	switch route.Target {
	case "memory":
		if len(route.Memories) > 0 {
			var lines []string
			for _, m := range route.Memories {
				if m.Text != "" {
					lines = append(lines, "- "+m.Text)
				}
			}
			if len(lines) > 0 {
				note = "[Verified Memory Context]\n" + strings.Join(lines, "\n")
			}
		}
	case "adapter":
		if route.Domain != "" {
			note = "[Domain Adapter: " + route.Domain + "]"
		}
	}
	if note == "" {
		return messages
	}
	outMessages := make([]Message, 0, len(messages)+1)
	outMessages = append(outMessages, Message{Role: "system", Content: note})
	outMessages = append(outMessages, messages...)
	return outMessages
}

func writeError(w http.ResponseWriter, status int, message, code string) {
	errorType := "invalid_request_error"
	if status == http.StatusUnauthorized {
		errorType = "authentication_error"
	} else if status >= http.StatusInternalServerError {
		errorType = "server_error"
	}
	writeJSON(w, status, map[string]any{
		"error": map[string]string{"message": message, "type": errorType, "code": code},
	})
}

func logActivity(format string, args ...any) {
	if os.Getenv("EVR_LOG_ACTIVITY") == "1" || isDebugEnvEnabled() {
		log.Printf(format, args...)
	}
}

func lastUserContent(messages []Message) string {
	for i := len(messages) - 1; i >= 0; i-- {
		if messages[i].Role == "user" && strings.TrimSpace(messages[i].Content) != "" {
			return messages[i].Content
		}
	}
	return ""
}

func previewText(s string, maxLen int) string {
	s = strings.Join(strings.Fields(s), " ")
	if len(s) <= maxLen {
		return s
	}
	return s[:maxLen] + "..."
}

func (r *Router) cancelRequest(w http.ResponseWriter, req *http.Request) {
	id := strings.TrimSpace(req.PathValue("request_id"))
	if id == "" {
		writeError(w, http.StatusBadRequest, "missing request_id", "invalid_request_error")
		return
	}
	cancelled := r.inflight.Cancel(id)
	writeJSON(w, http.StatusOK, map[string]any{"cancelled": cancelled, "request_id": id})
}
