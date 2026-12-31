package main

// Provider adapters deliberately use only the Go standard library. Any local
// or remote runtime that speaks the OpenAI request/response shape can be
// registered without importing its SDK or embedding its model code here.

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"sync"
	"syscall"
	"time"
)

const maxProviderResponseBytes = 8 << 20

type ModelInfo struct {
	ID            string               `json:"id"`
	Provider      string               `json:"owned_by"`
	Object        string               `json:"object"`
	Capabilities  *BackendCapabilities `json:"capabilities,omitempty"`
	Compatibility *ModelCompatibility  `json:"compatibility,omitempty"`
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
	// ModelPath points to a local weight file for native backends (e.g. kind="gguf-native").
	ModelPath string `json:"model_path,omitempty"`
	// Persistent keeps one adapter worker process alive per model (model
	// loaded once, JSON-lines protocol) instead of cold-starting per request.
	Persistent bool `json:"persistent,omitempty"`
	// MemoryMB is the residency-manager estimate of the worker's resident
	// memory, used for LRU eviction under the registry budget.
	MemoryMB int `json:"memory_mb,omitempty"`
}

type providerConfig struct {
	Providers []ProviderSpec `json:"providers"`
}

const (
	defaultResidencyBudgetMB = 24576
	defaultHeavyModelMB      = 10240
	defaultFailureThreshold  = 2
	defaultDegradedCooldown  = 30 * time.Second
)

type residentWorker struct {
	memoryMB int
	lastUsed time.Time
	stop     func() bool
}

type providerHealth struct {
	failures      int
	degradedUntil time.Time
}

// UMAPressureError signals that UMA active+cache memory could not be reclaimed
// within the configured residency budget and must return HTTP 503 without fallback.
type UMAPressureError struct {
	Message string
}

func (e *UMAPressureError) Error() string {
	if e == nil {
		return "UMA memory budget exceeded"
	}
	return e.Message
}

func IsUMAPressureError(err error) bool {
	if err == nil {
		return false
	}
	var target *UMAPressureError
	if errors.As(err, &target) {
		return true
	}
	low := strings.ToLower(err.Error())
	return strings.Contains(low, "uma admission denied") || strings.Contains(low, "uma_memory_pressure") || strings.Contains(low, "uma memory budget exceeded")
}

func parseIOGPUWiredLimitMB(raw string) (*int, bool) {
	s := strings.TrimSpace(raw)
	if s == "" {
		return nil, false
	}
	val, err := strconv.Atoi(s)
	if err != nil {
		return nil, false
	}
	return &val, val > 0
}

// ReadIOGPUWiredLimitMB reads iogpu.wired_limit_mb via sysctl.
// Returns (nil, false) when unavailable; returns (&0, false) when reset to 0 across reboots.
func ReadIOGPUWiredLimitMB() (*int, bool) {
	ctx, cancel := context.WithTimeout(context.Background(), 1*time.Second)
	defer cancel()
	out, err := exec.CommandContext(ctx, "sysctl", "-n", "iogpu.wired_limit_mb").Output()
	if err != nil {
		return nil, false
	}
	return parseIOGPUWiredLimitMB(string(out))
}

type ResidencySnapshot struct {
	BudgetMB                int      `json:"budget_mb"`
	UsedMB                  int      `json:"used_mb"`
	HeavyThresholdMB        int      `json:"heavy_threshold_mb"`
	MaxLoadedModels         int      `json:"max_loaded_models"`
	ActiveWorkers           []string `json:"active_workers"`
	Evictions               int64    `json:"evictions"`
	Fallbacks               int64    `json:"fallbacks"`
	DegradedModels          []string `json:"degraded_models,omitempty"`
	IOGPUWiredLimitMB       *int     `json:"iogpu_wired_limit_mb"`
	IOGPUWiredLimitReliable bool     `json:"iogpu_wired_limit_reliable"`
}

type ProviderRegistry struct {
	mu        sync.RWMutex
	models    map[string]BackendEngine
	owners    map[string]string
	defaultID string

	residencyMu       sync.Mutex
	residencyBudgetMB int
	heavyThresholdMB  int
	maxLoadedModels   int
	heavySlot         chan struct{}
	residents         map[string]*residentWorker
	evictions         int64
	fallbacks         int64

	healthMu sync.Mutex
	health   map[string]*providerHealth

	leaseConfig MetalLeaseConfig
}

func NewProviderRegistry(defaultID string, defaultBackend BackendEngine) *ProviderRegistry {
	r := &ProviderRegistry{
		models:            make(map[string]BackendEngine),
		owners:            make(map[string]string),
		defaultID:         defaultID,
		residencyBudgetMB: defaultResidencyBudgetMB,
		heavyThresholdMB:  defaultHeavyModelMB,
		heavySlot:         make(chan struct{}, 1),
		residents:         make(map[string]*residentWorker),
		health:            make(map[string]*providerHealth),
		leaseConfig:       DefaultMetalLeaseConfigFromEnv(),
	}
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

func (r *ProviderRegistry) resolveIDLocked(id string) (string, bool) {
	if _, ok := r.models[id]; ok {
		return id, true
	}
	if alt := strings.ReplaceAll(id, ":", "-"); alt != id {
		if _, ok := r.models[alt]; ok {
			return alt, true
		}
	}
	if strings.HasPrefix(id, "evr-qwen-") {
		alt := "evr-qwen:" + strings.TrimPrefix(id, "evr-qwen-")
		if _, ok := r.models[alt]; ok {
			return alt, true
		}
	}
	return id, false
}

func (r *ProviderRegistry) Get(id string) (BackendEngine, bool) {
	r.mu.RLock()
	defer r.mu.RUnlock()
	if id == "" {
		id = r.defaultID
	}
	resolved, ok := r.resolveIDLocked(id)
	if !ok {
		return nil, false
	}
	return r.models[resolved], true
}

func (r *ProviderRegistry) DefaultID() string {
	r.mu.RLock()
	defer r.mu.RUnlock()
	return r.defaultID
}

func (r *ProviderRegistry) SetDefault(id string) error {
	r.mu.Lock()
	defer r.mu.Unlock()
	resolved, ok := r.resolveIDLocked(id)
	if !ok {
		return fmt.Errorf("default model %q is not registered", id)
	}
	r.defaultID = resolved
	return nil
}

func (r *ProviderRegistry) Models() []ModelInfo {
	r.mu.RLock()
	defer r.mu.RUnlock()
	models := make([]ModelInfo, 0, len(r.models))
	for id, provider := range r.owners {
		info := ModelInfo{ID: id, Provider: provider, Object: "model"}
		if b := r.models[id]; b != nil {
			if cp, ok := b.(CapabilityProvider); ok {
				caps := cp.Capabilities()
				info.Capabilities = &caps
			}
			if cmp, ok := b.(CompatibilityProvider); ok {
				compat := cmp.Compatibility()
				info.Compatibility = &compat
			}
		}
		models = append(models, info)
	}
	sort.Slice(models, func(i, j int) bool {
		return strings.ToLower(models[i].ID) < strings.ToLower(models[j].ID)
	})
	return models
}

// SetResidencyBudgetMB caps total estimated resident worker memory.
// A single worker larger than the budget is allowed to run alone.
func (r *ProviderRegistry) SetResidencyBudgetMB(mb int) {
	r.residencyMu.Lock()
	defer r.residencyMu.Unlock()
	r.residencyBudgetMB = mb
}

// SetHeavyThresholdMB sets the memory threshold (MB) above which models are
// serialized so two heavy models never load concurrently on unified memory.
func (r *ProviderRegistry) SetHeavyThresholdMB(mb int) {
	r.residencyMu.Lock()
	defer r.residencyMu.Unlock()
	r.heavyThresholdMB = mb
}

// SetMaxLoadedModels caps the number of simultaneously resident models (0 = unlimited).
func (r *ProviderRegistry) SetMaxLoadedModels(n int) {
	if n < 0 {
		n = 0
	}
	r.residencyMu.Lock()
	defer r.residencyMu.Unlock()
	r.maxLoadedModels = n
}

// MaxLoadedModels returns the configured resident model cap (0 = unlimited).
func (r *ProviderRegistry) MaxLoadedModels() int {
	if r == nil {
		return 0
	}
	r.residencyMu.Lock()
	defer r.residencyMu.Unlock()
	return r.maxLoadedModels
}

// ModelMemoryMB returns the configured resident memory estimate for a model.
func (r *ProviderRegistry) ModelMemoryMB(id string) int {
	backend, ok := r.Get(id)
	if !ok {
		return 0
	}
	if cb, ok := backend.(*CommandBackend); ok {
		return cb.memoryMB
	}
	if mb, ok := backend.(interface{ MemoryMB() int }); ok {
		return mb.MemoryMB()
	}
	return 0
}

// SetMetalLeaseConfig overrides the cross-process Metal lease configuration.
func (r *ProviderRegistry) SetMetalLeaseConfig(cfg MetalLeaseConfig) {
	r.residencyMu.Lock()
	defer r.residencyMu.Unlock()
	r.leaseConfig = cfg
}

// AcquireMemoryGuard enforces the 32 GB Unified Memory guardrail:
//  1. Local heavy-execution slot (prevents two heavy models loading concurrently inside evrd).
//  2. Cross-process Metal lease (supervisor UDS if present, then metal_compute.lock flock).
//
// Releases strictly in reverse order on success, error, panic, or cancellation.
func (r *ProviderRegistry) AcquireMemoryGuard(ctx context.Context, id string) (func(), error) {
	r.residencyMu.Lock()
	threshold := r.heavyThresholdMB
	leaseCfg := r.leaseConfig
	if r.heavySlot == nil {
		r.heavySlot = make(chan struct{}, 1)
	}
	slot := r.heavySlot
	r.residencyMu.Unlock()

	if threshold <= 0 || r.ModelMemoryMB(id) < threshold {
		return func() {}, nil
	}
	select {
	case slot <- struct{}{}:
	case <-ctx.Done():
		return nil, ctx.Err()
	}
	lease, err := AcquireMetalLease(ctx, leaseCfg, "evrd", id)
	if err != nil {
		<-slot
		return nil, err
	}
	var once sync.Once
	return func() {
		once.Do(func() {
			lease.Release()
			<-slot
		})
	}, nil
}

func (r *ProviderRegistry) RecordSuccess(id string) {
	r.healthMu.Lock()
	defer r.healthMu.Unlock()
	if r.health == nil {
		return
	}
	if h, ok := r.health[id]; ok {
		h.failures = 0
		h.degradedUntil = time.Time{}
	}
}

func (r *ProviderRegistry) RecordFailure(id string) {
	r.healthMu.Lock()
	defer r.healthMu.Unlock()
	if r.health == nil {
		r.health = make(map[string]*providerHealth)
	}
	h, ok := r.health[id]
	if !ok {
		h = &providerHealth{}
		r.health[id] = h
	}
	h.failures++
	if h.failures >= defaultFailureThreshold {
		h.degradedUntil = time.Now().Add(defaultDegradedCooldown)
	}
}

func (r *ProviderRegistry) IsHealthy(id string) bool {
	r.healthMu.Lock()
	defer r.healthMu.Unlock()
	if r.health == nil {
		return true
	}
	h, ok := r.health[id]
	if !ok || h.degradedUntil.IsZero() {
		return true
	}
	return !time.Now().Before(h.degradedUntil)
}

func (r *ProviderRegistry) RecordFallback() {
	r.residencyMu.Lock()
	r.fallbacks++
	r.residencyMu.Unlock()
}

// FallbackCandidates returns healthy alternative models when a provider fails,
// preferring already-resident workers first, then lighter models that fit
// comfortably in unified memory.
func isNonChatProviderID(id string) bool {
	low := strings.ToLower(strings.TrimSpace(id))
	return strings.Contains(low, "embed") || strings.Contains(low, "ane-router") || strings.Contains(low, "rerank")
}

func (r *ProviderRegistry) FallbackCandidates(excludeID string, needsTools bool) []string {
	r.mu.RLock()
	type cand struct {
		id       string
		resident bool
		memoryMB int
	}
	models := make(map[string]BackendEngine, len(r.models))
	for id, b := range r.models {
		models[id] = b
	}
	r.mu.RUnlock()

	r.residencyMu.Lock()
	residentSet := make(map[string]bool, len(r.residents))
	for id := range r.residents {
		residentSet[id] = true
	}
	budget := r.residencyBudgetMB
	r.residencyMu.Unlock()

	var cands []cand
	for id, b := range models {
		if id == excludeID || isNonChatProviderID(id) || !r.IsHealthy(id) {
			continue
		}
		if needsTools {
			if _, ok := b.(ToolBackend); !ok {
				continue
			}
		}
		mem := 0
		if cb, ok := b.(*CommandBackend); ok {
			mem = cb.memoryMB
			if budget > 0 && mem > budget {
				continue
			}
		}
		cands = append(cands, cand{id: id, resident: residentSet[id], memoryMB: mem})
	}
	sort.Slice(cands, func(i, j int) bool {
		if cands[i].resident != cands[j].resident {
			return cands[i].resident
		}
		// Prefer models with a known positive memory footprint over 0-MB meta/builtin entries,
		// and among those prefer lighter models for fast recovery.
		iPos := cands[i].memoryMB > 0
		jPos := cands[j].memoryMB > 0
		if iPos != jPos {
			return iPos
		}
		if cands[i].memoryMB != cands[j].memoryMB {
			return cands[i].memoryMB < cands[j].memoryMB
		}
		return strings.ToLower(cands[i].id) < strings.ToLower(cands[j].id)
	})
	out := make([]string, 0, len(cands))
	for _, c := range cands {
		out = append(out, c.id)
	}
	return out
}

func (r *ProviderRegistry) ResidencyBudgetMB() int {
	if r == nil {
		return defaultResidencyBudgetMB
	}
	r.residencyMu.Lock()
	defer r.residencyMu.Unlock()
	return r.residencyBudgetMB
}

func (r *ProviderRegistry) ResidencyStats() ResidencySnapshot {
	r.residencyMu.Lock()
	snap := ResidencySnapshot{
		BudgetMB:         r.residencyBudgetMB,
		HeavyThresholdMB: r.heavyThresholdMB,
		MaxLoadedModels:  r.maxLoadedModels,
		ActiveWorkers:    make([]string, 0, len(r.residents)),
		Evictions:        r.evictions,
		Fallbacks:        r.fallbacks,
	}
	for id, w := range r.residents {
		snap.UsedMB += w.memoryMB
		snap.ActiveWorkers = append(snap.ActiveWorkers, id)
	}
	r.residencyMu.Unlock()
	sort.Strings(snap.ActiveWorkers)

	now := time.Now()
	r.healthMu.Lock()
	for id, h := range r.health {
		if !h.degradedUntil.IsZero() && now.Before(h.degradedUntil) {
			snap.DegradedModels = append(snap.DegradedModels, id)
		}
	}
	r.healthMu.Unlock()
	sort.Strings(snap.DegradedModels)
	snap.IOGPUWiredLimitMB, snap.IOGPUWiredLimitReliable = ReadIOGPUWiredLimitMB()
	return snap
}

func (r *ProviderRegistry) touchResident(id string) {
	r.residencyMu.Lock()
	defer r.residencyMu.Unlock()
	if w, ok := r.residents[id]; ok {
		w.lastUsed = time.Now()
	}
}

func (r *ProviderRegistry) releaseResident(id string) {
	r.residencyMu.Lock()
	defer r.residencyMu.Unlock()
	delete(r.residents, id)
}

// ReapIdleResidents evicts resident workers that have been idle for at least
// idleTimeout and are not in the pinned set. Busy workers (whose stop hook
// returns false) are skipped and left resident.
func (r *ProviderRegistry) ReapIdleResidents(idleTimeout time.Duration, pinned map[string]bool) []string {
	if r == nil || idleTimeout < 0 {
		return nil
	}
	type candidate struct {
		id   string
		stop func() bool
	}
	now := time.Now()
	r.residencyMu.Lock()
	var candidates []candidate
	for id, w := range r.residents {
		if pinned[id] {
			continue
		}
		if idleTimeout == 0 || now.Sub(w.lastUsed) >= idleTimeout {
			candidates = append(candidates, candidate{id: id, stop: w.stop})
		}
	}
	r.residencyMu.Unlock()

	var reaped []string
	for _, c := range candidates {
		if c.stop != nil && c.stop() {
			r.residencyMu.Lock()
			if _, stillPresent := r.residents[c.id]; stillPresent {
				delete(r.residents, c.id)
				r.evictions++
			}
			r.residencyMu.Unlock()
			reaped = append(reaped, c.id)
		}
	}
	sort.Strings(reaped)
	return reaped
}

// ResidentExpiresAt returns the projected idle-unload timestamp for a resident
// model. Returns (zero, true) if resident and pinned/non-expiring, or (zero, false)
// if not currently resident.
func (r *ProviderRegistry) ResidentExpiresAt(id string, idleTimeout time.Duration, unloadOnIdle bool, pinned map[string]bool) (time.Time, bool) {
	if r == nil {
		return time.Time{}, false
	}
	r.residencyMu.Lock()
	defer r.residencyMu.Unlock()
	w, ok := r.residents[id]
	if !ok {
		return time.Time{}, false
	}
	if !unloadOnIdle || idleTimeout < 0 || pinned[id] {
		return time.Time{}, true
	}
	return w.lastUsed.Add(idleTimeout), true
}

// StartIdleReaper launches a background goroutine that periodically checks
// resident workers against the live idle policy and unloads expired ones.
func (r *ProviderRegistry) StartIdleReaper(ctx context.Context, interval time.Duration, policyFn func() (bool, time.Duration, map[string]bool), onReap func([]string)) {
	if r == nil || policyFn == nil {
		return
	}
	if interval <= 0 {
		interval = 15 * time.Second
	}
	go func() {
		ticker := time.NewTicker(interval)
		defer ticker.Stop()
		for {
			select {
			case <-ctx.Done():
				return
			case <-ticker.C:
				unload, timeout, pinned := policyFn()
				if !unload || timeout < 0 {
					continue
				}
				if reaped := r.ReapIdleResidents(timeout, pinned); len(reaped) > 0 && onReap != nil {
					onReap(reaped)
				}
			}
		}
	}()
}

// ShutdownAll cleanly stops all persistent worker processes and unloads native
// backends so evrd exits with zero orphan child processes.
func (r *ProviderRegistry) ShutdownAll() int {
	if r == nil {
		return 0
	}
	r.mu.RLock()
	backends := make(map[string]BackendEngine, len(r.models))
	for id, b := range r.models {
		backends[id] = b
	}
	r.mu.RUnlock()

	stopped := 0
	handled := make(map[string]bool)
	for id, b := range backends {
		if cb, ok := b.(*CommandBackend); ok {
			if cb.Shutdown() {
				stopped++
			}
			handled[id] = true
		} else if u, ok := b.(interface{ Unload() error }); ok {
			_ = u.Unload()
			handled[id] = true
		}
	}

	r.residencyMu.Lock()
	remaining := make(map[string]*residentWorker, len(r.residents))
	for id, w := range r.residents {
		remaining[id] = w
		delete(r.residents, id)
	}
	r.residencyMu.Unlock()

	for id, w := range remaining {
		if handled[id] {
			continue
		}
		if w != nil && w.stop != nil && w.stop() {
			stopped++
		}
	}
	return stopped
}

// reserveResident registers a worker about to start, evicting
// least-recently-used idle workers until the new worker fits the budget
// (when possible). Busy workers (stop reports false) are left resident.
func (r *ProviderRegistry) reserveResident(id string, memoryMB int, stop func() bool) {
	type candidate struct {
		id       string
		memoryMB int
		lastUsed time.Time
		stop     func() bool
	}
	r.residencyMu.Lock()
	if r.residents == nil {
		r.residents = make(map[string]*residentWorker)
	}
	if _, ok := r.residents[id]; ok {
		r.residents[id].lastUsed = time.Now()
		r.residencyMu.Unlock()
		return
	}
	r.residents[id] = &residentWorker{memoryMB: memoryMB, lastUsed: time.Now(), stop: stop}
	total := 0
	count := len(r.residents)
	var candidates []candidate
	for residentID, w := range r.residents {
		total += w.memoryMB
		if residentID != id {
			candidates = append(candidates, candidate{residentID, w.memoryMB, w.lastUsed, w.stop})
		}
	}
	budget := r.residencyBudgetMB
	maxModels := r.maxLoadedModels
	r.residencyMu.Unlock()

	needBudgetEvict := budget > 0 && total > budget
	needCountEvict := maxModels > 0 && count > maxModels
	if !needBudgetEvict && !needCountEvict {
		return
	}
	sort.Slice(candidates, func(i, j int) bool { return candidates[i].lastUsed.Before(candidates[j].lastUsed) })
	for _, c := range candidates {
		if (budget <= 0 || total <= budget) && (maxModels <= 0 || count <= maxModels) {
			break
		}
		if c.stop != nil && c.stop() {
			total -= c.memoryMB
			count--
			r.residencyMu.Lock()
			r.evictions++
			delete(r.residents, c.id)
			r.residencyMu.Unlock()
		}
	}
}

// AdmitResidentForContext enforces strict UMA budget and max-loaded-models
// admission before loading a resident model. When ctx carries background
// priority, it never evicts an existing foreground resident model and instead
// fails closed with 503.
func (r *ProviderRegistry) AdmitResidentForContext(ctx context.Context, id string, memoryMB int, stop func() bool) error {
	if isBackgroundPriority(ctx) {
		return r.admitResidentNoEvict(id, memoryMB, stop)
	}
	return r.AdmitResident(id, memoryMB, stop)
}

func (r *ProviderRegistry) admitResidentNoEvict(id string, memoryMB int, stop func() bool) error {
	r.residencyMu.Lock()
	defer r.residencyMu.Unlock()
	if r.residents == nil {
		r.residents = make(map[string]*residentWorker)
	}
	if existing, ok := r.residents[id]; ok {
		existing.lastUsed = time.Now()
		return nil
	}
	budget := r.residencyBudgetMB
	maxModels := r.maxLoadedModels
	if maxModels > 0 && len(r.residents) >= maxModels {
		return NewNonFallbackError(&UMAPressureError{Message: fmt.Sprintf("UMA admission denied for background worker %s: %d resident models already at EVR_MAX_LOADED_MODELS limit %d (background never evicts foreground)", id, len(r.residents), maxModels)})
	}
	currentUsed := 0
	for _, w := range r.residents {
		currentUsed += w.memoryMB
	}
	if budget > 0 && currentUsed+memoryMB > budget {
		return NewNonFallbackError(&UMAPressureError{Message: fmt.Sprintf("UMA admission denied for background worker %s: current %d MB + requested %d MB exceeds residency budget %d MB (background never evicts foreground)", id, currentUsed, memoryMB, budget)})
	}
	r.residents[id] = &residentWorker{memoryMB: memoryMB, lastUsed: time.Now(), stop: stop}
	return nil
}

// AdmitResident enforces strict UMA budget and max-loaded-models admission
// before loading a model: it checks currentUsedMB + memoryMB <= budgetMB and
// len(residents) < maxLoadedModels, evicting idle LRU residents first if
// needed, and rejects the load with a NonFallbackError when the model still
// cannot fit.
func (r *ProviderRegistry) AdmitResident(id string, memoryMB int, stop func() bool) error {
	type candidate struct {
		id       string
		memoryMB int
		lastUsed time.Time
		stop     func() bool
	}
	r.residencyMu.Lock()
	if r.residents == nil {
		r.residents = make(map[string]*residentWorker)
	}
	if existing, ok := r.residents[id]; ok {
		existing.lastUsed = time.Now()
		r.residencyMu.Unlock()
		return nil
	}
	budget := r.residencyBudgetMB
	maxModels := r.maxLoadedModels
	if budget > 0 && memoryMB > budget {
		r.residencyMu.Unlock()
		return NewNonFallbackError(&UMAPressureError{Message: fmt.Sprintf("UMA admission denied for %s: estimated %d MB exceeds residency budget %d MB", id, memoryMB, budget)})
	}
	used := 0
	count := len(r.residents)
	var candidates []candidate
	for residentID, w := range r.residents {
		used += w.memoryMB
		if residentID != id {
			candidates = append(candidates, candidate{residentID, w.memoryMB, w.lastUsed, w.stop})
		}
	}
	r.residencyMu.Unlock()

	if (budget > 0 && used+memoryMB > budget) || (maxModels > 0 && count >= maxModels) {
		sort.Slice(candidates, func(i, j int) bool { return candidates[i].lastUsed.Before(candidates[j].lastUsed) })
		for _, c := range candidates {
			if (budget <= 0 || used+memoryMB <= budget) && (maxModels <= 0 || count < maxModels) {
				break
			}
			if c.stop != nil && c.stop() {
				used -= c.memoryMB
				count--
				r.residencyMu.Lock()
				r.evictions++
				delete(r.residents, c.id)
				r.residencyMu.Unlock()
			}
		}
	}

	r.residencyMu.Lock()
	defer r.residencyMu.Unlock()
	if existing, ok := r.residents[id]; ok {
		existing.lastUsed = time.Now()
		return nil
	}
	if maxModels > 0 && len(r.residents) >= maxModels {
		return NewNonFallbackError(&UMAPressureError{Message: fmt.Sprintf("UMA admission denied for %s: %d active resident model(s) at EVR_MAX_LOADED_MODELS limit %d", id, len(r.residents), maxModels)})
	}
	currentUsed := 0
	for _, w := range r.residents {
		currentUsed += w.memoryMB
	}
	if budget > 0 && currentUsed+memoryMB > budget {
		return NewNonFallbackError(&UMAPressureError{Message: fmt.Sprintf("UMA admission denied for %s: current %d MB + requested %d MB exceeds residency budget %d MB", id, currentUsed, memoryMB, budget)})
	}
	r.residents[id] = &residentWorker{memoryMB: memoryMB, lastUsed: time.Now(), stop: stop}
	return nil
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
		if spec.MemoryMB < 0 {
			return fmt.Errorf("provider %q: memory_mb must be non-negative (got %d)", spec.ID, spec.MemoryMB)
		}
		if _, exists := registry.Get(spec.ID); exists {
			continue
		}
		kind := strings.ToLower(strings.TrimSpace(spec.Kind))
		if (kind == "command" || kind == "process") && strings.TrimSpace(spec.Command) != "" {
			if _, lookErr := exec.LookPath(strings.TrimSpace(spec.Command)); lookErr != nil {
				log.Printf("skipping provider %q: command %q not found: %v", spec.ID, spec.Command, lookErr)
				continue
			}
		}
		backend, err := NewProviderBackend(spec)
		if err != nil {
			if spec.APIKeyEnv != "" && strings.Contains(err.Error(), "to be set") {
				log.Printf("skipping provider %q: %v", spec.ID, err)
				continue
			}
			if kind == "gguf-native" && errors.Is(err, os.ErrNotExist) {
				log.Printf("skipping provider %q: model_path missing: %v", spec.ID, err)
				continue
			}
			return fmt.Errorf("provider %q: %w", spec.ID, err)
		}
		if cb, ok := backend.(*CommandBackend); ok {
			cb.registry = registry
		}
		if binder, ok := backend.(interface {
			BindRegistry(r *ProviderRegistry, id string, memoryMB int)
		}); ok {
			binder.BindRegistry(registry, spec.ID, spec.MemoryMB)
		}
		owner := spec.ID
		if strings.EqualFold(strings.TrimSpace(spec.Kind), "gguf-native") {
			owner = "gguf-native"
		}
		if err := registry.Register(spec.ID, owner, backend); err != nil {
			return err
		}
	}
	return nil
}

func NewProviderBackend(spec ProviderSpec) (BackendEngine, error) {
	kind := strings.ToLower(strings.TrimSpace(spec.Kind))
	if kind == "gemini" || kind == "google-gemini" {
		if strings.TrimSpace(spec.BaseURL) == "" {
			spec.BaseURL = "https://generativelanguage.googleapis.com/v1beta/openai"
		}
		if strings.TrimSpace(spec.ChatPath) == "" {
			spec.ChatPath = "/chat/completions"
		}
		if strings.TrimSpace(spec.EmbeddingsPath) == "" {
			spec.EmbeddingsPath = "/embeddings"
		}
		if strings.TrimSpace(spec.APIKey) == "" && strings.TrimSpace(spec.APIKeyEnv) == "" {
			spec.APIKeyEnv = "GEMINI_API_KEY"
		}
	}
	if spec.APIKey == "" && spec.APIKeyEnv != "" {
		spec.APIKey = strings.TrimSpace(os.Getenv(spec.APIKeyEnv))
		if spec.APIKey == "" && spec.APIKeyEnv == "GEMINI_API_KEY" {
			spec.APIKey = strings.TrimSpace(os.Getenv("GOOGLE_API_KEY"))
		}
		if spec.APIKey == "" {
			return nil, fmt.Errorf("provider requires %s to be set", spec.APIKeyEnv)
		}
	}
	switch kind {
	case "openai", "openai-compatible", "http":
		if isGrokProvider(spec) {
			return NewGrokResponsesBackend(spec)
		}
		return NewOpenAIHTTPBackend(spec)
	case "gemini", "google-gemini":
		return NewOpenAIHTTPBackend(spec)
	case "command", "process":
		return NewCommandBackend(spec)
	case "gguf-native":
		modelPath := strings.TrimSpace(spec.ModelPath)
		if modelPath == "" {
			return nil, errors.New("gguf-native provider requires model_path")
		}
		art, err := ValidateGGUF(modelPath)
		if err != nil {
			return nil, fmt.Errorf("validate gguf-native %s: %w", modelPath, err)
		}
		return NewGGUFBackend(modelPath, art)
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
	trimmedBase := strings.TrimRight(strings.TrimSpace(spec.BaseURL), "/")
	chatPath := spec.ChatPath
	if chatPath == "" {
		if strings.HasSuffix(trimmedBase, "/openai") {
			chatPath = "/chat/completions"
		} else {
			chatPath = "/v1/chat/completions"
		}
	}
	embeddingsPath := spec.EmbeddingsPath
	if embeddingsPath == "" {
		if strings.HasSuffix(trimmedBase, "/openai") {
			embeddingsPath = "/embeddings"
		} else {
			embeddingsPath = "/v1/embeddings"
		}
	}
	base := normalizeOpenAIBaseURL(spec.BaseURL, chatPath)
	return &OpenAIHTTPBackend{client: &http.Client{Timeout: timeout}, baseURL: base, chatPath: chatPath, embeddingsPath: embeddingsPath, model: spec.Model, apiKey: spec.APIKey, headers: spec.Headers}, nil
}

// normalizeOpenAIBaseURL accepts either a host root or a /v1-suffixed OpenAI
// base URL. Default chat/embeddings paths already include /v1, so a trailing
// /v1 on base_url would otherwise produce /v1/v1/....
func normalizeOpenAIBaseURL(baseURL, chatPath string) string {
	base := strings.TrimRight(strings.TrimSpace(baseURL), "/")
	if strings.HasSuffix(base, "/v1") && strings.HasPrefix(chatPath, "/v1/") {
		return strings.TrimSuffix(base, "/v1")
	}
	return base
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
			Text         string `json:"text"`
			FinishReason string `json:"finish_reason"`
		} `json:"choices"`
		Usage struct {
			PromptTokens        int `json:"prompt_tokens"`
			CompletionTokens    int `json:"completion_tokens"`
			PromptTokensDetails struct {
				CachedTokens int `json:"cached_tokens"`
			} `json:"prompt_tokens_details"`
		} `json:"usage"`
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
	return ChatResult{
		Content:          content,
		ToolCalls:        response.Choices[0].Message.ToolCalls,
		PromptTokens:     response.Usage.PromptTokens,
		CompletionTokens: response.Usage.CompletionTokens,
		CachedTokens:     response.Usage.PromptTokensDetails.CachedTokens,
		Truncated:        response.Choices[0].FinishReason == "length",
	}, nil
}

// GenerateChatStream performs true incremental SSE streaming from an upstream
// OpenAI-compatible provider, measuring real time-to-first-token (ttft_ms) and
// forwarding each token delta immediately via onChunk.
func (b *OpenAIHTTPBackend) GenerateChatStream(
	ctx context.Context,
	messages []Message,
	opts GenerateOptions,
	tools json.RawMessage,
	onChunk func(StreamChunk) error,
) (ChatResult, error) {
	request := map[string]any{
		"model":          b.model,
		"messages":       messages,
		"stream":         true,
		"stream_options": map[string]any{"include_usage": true},
	}
	if opts.MaxTokens > 0 {
		request["max_tokens"] = opts.MaxTokens
	}
	if opts.Temperature >= 0 {
		request["temperature"] = opts.Temperature
	}
	if len(tools) > 0 && string(tools) != "null" {
		request["tools"] = tools
	}
	body, err := json.Marshal(request)
	if err != nil {
		return ChatResult{}, err
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, b.baseURL+b.chatPath, bytes.NewReader(body))
	if err != nil {
		return ChatResult{}, err
	}
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("Accept", "text/event-stream")
	if b.apiKey != "" {
		req.Header.Set("Authorization", "Bearer "+b.apiKey)
	}
	for k, v := range b.headers {
		req.Header.Set(k, v)
	}

	started := time.Now()
	resp, err := b.client.Do(req)
	if err != nil {
		return ChatResult{}, err
	}
	defer resp.Body.Close()
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		raw, _ := io.ReadAll(io.LimitReader(resp.Body, 4096))
		return ChatResult{}, fmt.Errorf("upstream HTTP %d: %s", resp.StatusCode, strings.TrimSpace(string(raw)))
	}

	var out ChatResult
	var fullContent strings.Builder
	var lastToolCalls json.RawMessage
	toolSlots := make(map[int]*streamToolCallSlot)
	var finishReason string
	var firstTokenAt, lastTokenAt time.Time
	var tokenChunks int

	sc := bufio.NewScanner(resp.Body)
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
		var chunk struct {
			Choices []struct {
				Delta struct {
					Content   string          `json:"content"`
					ToolCalls json.RawMessage `json:"tool_calls,omitempty"`
				} `json:"delta"`
				FinishReason string `json:"finish_reason"`
			} `json:"choices"`
			Usage *struct {
				PromptTokens        int `json:"prompt_tokens"`
				CompletionTokens    int `json:"completion_tokens"`
				PromptTokensDetails struct {
					CachedTokens int `json:"cached_tokens"`
				} `json:"prompt_tokens_details"`
			} `json:"usage"`
		}
		if err := json.Unmarshal([]byte(payload), &chunk); err != nil {
			continue
		}
		if chunk.Usage != nil {
			out.PromptTokens = chunk.Usage.PromptTokens
			out.CompletionTokens = chunk.Usage.CompletionTokens
			out.CachedTokens = chunk.Usage.PromptTokensDetails.CachedTokens
		}
		if len(chunk.Choices) == 0 {
			continue
		}
		ch := chunk.Choices[0]
		if ch.FinishReason != "" {
			finishReason = ch.FinishReason
		}
		if ch.Delta.Content != "" || hasToolCalls(ch.Delta.ToolCalls) {
			now := time.Now()
			if out.TTFTMS == 0 {
				firstTokenAt = now
				out.TTFTMS = float64(now.Sub(started).Microseconds()) / 1000.0
			}
			lastTokenAt = now
			tokenChunks++
			fullContent.WriteString(ch.Delta.Content)
			if hasToolCalls(ch.Delta.ToolCalls) {
				if !mergeStreamToolCalls(toolSlots, ch.Delta.ToolCalls) {
					lastToolCalls = ch.Delta.ToolCalls
				}
			}
			if onChunk != nil {
				if err := onChunk(StreamChunk{
					DeltaContent: ch.Delta.Content,
					ToolCalls:    ch.Delta.ToolCalls,
					FinishReason: ch.FinishReason,
				}); err != nil {
					return out, err
				}
			}
		}
	}
	if err := sc.Err(); err != nil {
		return out, err
	}
	out.Content = fullContent.String()
	if assembled := assembleStreamToolCalls(toolSlots); len(assembled) > 0 {
		out.ToolCalls = assembled
	} else {
		out.ToolCalls = lastToolCalls
	}
	out.Truncated = finishReason == "length"
	if !firstTokenAt.IsZero() && lastTokenAt.After(firstTokenAt) {
		decodeMS := float64(lastTokenAt.Sub(firstTokenAt).Microseconds()) / 1000.0
		if out.CompletionTokens > 1 {
			out.ITLMS = decodeMS / float64(out.CompletionTokens-1)
		} else if tokenChunks > 1 {
			out.ITLMS = decodeMS / float64(tokenChunks-1)
		}
	}
	return out, nil
}

type streamToolCallSlot struct {
	ID   string
	Type string
	Name strings.Builder
	Args strings.Builder
}

func mergeStreamToolCalls(slots map[int]*streamToolCallSlot, raw json.RawMessage) bool {
	var deltas []struct {
		Index    int    `json:"index"`
		ID       string `json:"id"`
		Type     string `json:"type"`
		Function struct {
			Name      string `json:"name"`
			Arguments string `json:"arguments"`
		} `json:"function"`
	}
	if err := json.Unmarshal(raw, &deltas); err != nil || len(deltas) == 0 {
		return false
	}
	for i, d := range deltas {
		idx := d.Index
		if idx == 0 && i > 0 && d.ID != "" {
			idx = i
		}
		slot, ok := slots[idx]
		if !ok {
			slot = &streamToolCallSlot{Type: "function"}
			slots[idx] = slot
		}
		if d.ID != "" {
			slot.ID = d.ID
		}
		if d.Type != "" {
			slot.Type = d.Type
		}
		if d.Function.Name != "" {
			slot.Name.WriteString(d.Function.Name)
		}
		if d.Function.Arguments != "" {
			slot.Args.WriteString(d.Function.Arguments)
		}
	}
	return true
}

func assembleStreamToolCalls(slots map[int]*streamToolCallSlot) json.RawMessage {
	if len(slots) == 0 {
		return nil
	}
	indices := make([]int, 0, len(slots))
	for idx := range slots {
		indices = append(indices, idx)
	}
	sort.Ints(indices)
	type assembledFunc struct {
		Name      string `json:"name"`
		Arguments string `json:"arguments"`
	}
	type assembledCall struct {
		ID       string        `json:"id"`
		Type     string        `json:"type"`
		Function assembledFunc `json:"function"`
	}
	calls := make([]assembledCall, 0, len(indices))
	for _, idx := range indices {
		s := slots[idx]
		callType := s.Type
		if callType == "" {
			callType = "function"
		}
		calls = append(calls, assembledCall{
			ID:   s.ID,
			Type: callType,
			Function: assembledFunc{
				Name:      s.Name.String(),
				Arguments: s.Args.String(),
			},
		})
	}
	b, err := json.Marshal(calls)
	if err != nil {
		return nil
	}
	return json.RawMessage(b)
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

type commandWorker struct {
	cmd     *exec.Cmd
	stdin   io.WriteCloser
	scanner *bufio.Scanner
}

func (w *commandWorker) readLine(ctx context.Context) (string, error) {
	type result struct {
		line string
		err  error
	}
	ch := make(chan result, 1)
	go func() {
		if w.scanner.Scan() {
			ch <- result{line: w.scanner.Text()}
		} else {
			ch <- result{err: io.EOF}
		}
	}()
	select {
	case <-ctx.Done():
		return "", ctx.Err()
	case r := <-ch:
		return r.line, r.err
	}
}

// readLineCooperative waits for one JSON line from the persistent worker. When
// ctx is cancelled, it sends SIGUSR1 so cooperative workers (e.g., mlx_provider)
// abort mid-token within ~1 token and emit their final JSON frame, keeping the
// worker warm in RAM without killing/reloading multi-GB weights.
// Returns (line, keptAlive, err).
func (w *commandWorker) readLineCooperative(ctx context.Context, grace time.Duration) (string, bool, error) {
	type result struct {
		line string
		err  error
	}
	ch := make(chan result, 1)
	go func() {
		if w.scanner.Scan() {
			ch <- result{line: w.scanner.Text()}
		} else {
			ch <- result{err: io.EOF}
		}
	}()
	select {
	case r := <-ch:
		return r.line, true, r.err
	case <-ctx.Done():
		if w.cmd != nil && w.cmd.Process != nil {
			_ = w.cmd.Process.Signal(syscall.SIGUSR1)
		}
		if grace <= 0 {
			grace = 350 * time.Millisecond
		}
		timer := time.NewTimer(grace)
		defer timer.Stop()
		select {
		case r := <-ch:
			if r.err == nil {
				return r.line, true, ctx.Err()
			}
			return "", false, ctx.Err()
		case <-timer.C:
			return "", false, ctx.Err()
		}
	}
}

type CommandBackend struct {
	command    string
	args       []string
	timeout    time.Duration
	persistent bool
	memoryMB   int
	specID     string
	modelPath  string
	registry   *ProviderRegistry

	workerMu sync.Mutex // serializes worker lifecycle and requests
	worker   *commandWorker
}

func NewCommandBackend(spec ProviderSpec) (*CommandBackend, error) {
	if strings.TrimSpace(spec.ID) == "" || strings.TrimSpace(spec.Command) == "" {
		return nil, errors.New("command provider requires id and command")
	}
	timeout := 120 * time.Second
	if spec.TimeoutSeconds > 0 {
		timeout = time.Duration(spec.TimeoutSeconds) * time.Second
	}
	args := append([]string(nil), spec.Args...)
	if spec.Persistent {
		args = append(args, "--persistent")
	}
	return &CommandBackend{command: spec.Command, args: args, timeout: timeout,
		persistent: spec.Persistent, memoryMB: spec.MemoryMB, specID: spec.ID, modelPath: strings.TrimSpace(spec.Model)}, nil
}

type sessionCtxKey struct{}
type bgPriorityCtxKey struct{}

func withBackgroundPriority(ctx context.Context) context.Context {
	return context.WithValue(ctx, bgPriorityCtxKey{}, true)
}

func isBackgroundPriority(ctx context.Context) bool {
	if ctx == nil {
		return false
	}
	v, _ := ctx.Value(bgPriorityCtxKey{}).(bool)
	return v
}

func isBackgroundHTTPRequest(req *http.Request) bool {
	if req == nil {
		return false
	}
	if strings.EqualFold(strings.TrimSpace(req.Header.Get("X-EVR-Priority")), "background") {
		return true
	}
	return strings.EqualFold(strings.TrimSpace(req.Header.Get("X-EVR-Agent")), "evr-bg-worker")
}

func withSessionID(ctx context.Context, sessionID string) context.Context {
	if strings.TrimSpace(sessionID) == "" {
		return ctx
	}
	return context.WithValue(ctx, sessionCtxKey{}, strings.TrimSpace(sessionID))
}

func sessionIDFromContext(ctx context.Context) string {
	if ctx == nil {
		return ""
	}
	if v, ok := ctx.Value(sessionCtxKey{}).(string); ok {
		return v
	}
	return ""
}

func requestSessionScope(req *http.Request) string {
	for _, hdr := range []string{"X-EVR-Session", "X-StarNet-Agent"} {
		if v := strings.TrimSpace(req.Header.Get(hdr)); v != "" {
			return v
		}
	}
	return "default"
}

type commandRequest struct {
	Operation         string          `json:"operation"`
	Model             string          `json:"model,omitempty"`
	SessionID         string          `json:"session_id,omitempty"`
	Messages          []Message       `json:"messages,omitempty"`
	Inputs            []string        `json:"inputs,omitempty"`
	Tools             json.RawMessage `json:"tools,omitempty"`
	MaxTokens         int             `json:"max_tokens,omitempty"`
	ContextLength     int             `json:"context_length,omitempty"`
	Temperature       *float64        `json:"temperature,omitempty"`
	TopK              int             `json:"top_k,omitempty"`
	TopP              *float64        `json:"top_p,omitempty"`
	RepetitionPenalty *float64        `json:"repetition_penalty,omitempty"`
	Stream            bool            `json:"stream,omitempty"`
}

type commandResponse struct {
	Delta            string          `json:"delta,omitempty"`
	Done             bool            `json:"done,omitempty"`
	Content          string          `json:"content,omitempty"`
	ToolCalls        json.RawMessage `json:"tool_calls,omitempty"`
	Truncated        bool            `json:"truncated,omitempty"`
	PromptTokens     int             `json:"prompt_tokens,omitempty"`
	CompletionTokens int             `json:"completion_tokens,omitempty"`
	CachedTokens     int             `json:"cached_tokens,omitempty"`
	Embedding        []float32       `json:"embedding,omitempty"`
	Data             [][]float32     `json:"data,omitempty"`
	Error            string          `json:"error,omitempty"`
	Code             string          `json:"code,omitempty"`
	HTTPStatus       int             `json:"http_status,omitempty"`
}

func (b *CommandBackend) killWorkerLocked() {
	if b.worker == nil {
		return
	}
	if b.worker.stdin != nil {
		b.worker.stdin.Close()
	}
	if b.worker.cmd != nil && b.worker.cmd.Process != nil {
		b.worker.cmd.Process.Kill()
		b.worker.cmd.Wait()
	}
	b.worker = nil
	if b.registry != nil {
		b.registry.releaseResident(b.specID)
	}
}

// stopWorkerIfIdle is the residency manager's eviction hook: it only stops
// the worker when no request is in flight (workerMu is held per request).
func (b *CommandBackend) stopWorkerIfIdle() bool {
	if !b.workerMu.TryLock() {
		return false
	}
	defer b.workerMu.Unlock()
	b.killWorkerLocked()
	return true
}

// Shutdown cleanly stops the persistent worker process (if running) during
// graceful server shutdown.
func (b *CommandBackend) Shutdown() bool {
	b.workerMu.Lock()
	defer b.workerMu.Unlock()
	if b.worker == nil {
		return false
	}
	b.killWorkerLocked()
	return true
}

// drainStreamToFinalFrame reads any remaining buffered delta lines after a
// SIGUSR1 cooperative cancel until the worker emits its terminal frame
// (done=true, error, or non-delta line). Returns true if the stream resynced
// cleanly before the grace deadline so the warm worker can be reused.
func drainStreamToFinalFrame(worker *commandWorker, firstLine string, grace time.Duration) bool {
	isTerminal := func(line string) bool {
		var resp commandResponse
		if err := json.Unmarshal([]byte(line), &resp); err != nil {
			return false
		}
		return resp.Done || resp.Error != "" || resp.Delta == ""
	}
	if firstLine != "" && isTerminal(firstLine) {
		return true
	}
	if grace <= 0 {
		grace = 1000 * time.Millisecond
	}
	drainCtx, cancel := context.WithTimeout(context.Background(), grace)
	defer cancel()
	for {
		line, err := worker.readLine(drainCtx)
		if err != nil {
			return false
		}
		if isTerminal(line) {
			return true
		}
	}
}

const defaultModelGateScript = "/Users/tk/projects/umep/storage/model_gate.py"

func (b *CommandBackend) modelDirForGate() string {
	var raw string
	for i := 0; i < len(b.args); i++ {
		arg := strings.TrimSpace(b.args[i])
		if arg == "--model" && i+1 < len(b.args) {
			raw = strings.TrimSpace(b.args[i+1])
			break
		}
		if strings.HasPrefix(arg, "--model=") {
			raw = strings.TrimSpace(strings.TrimPrefix(arg, "--model="))
			break
		}
	}
	if raw == "" {
		raw = b.modelPath
	}
	if raw == "" {
		return ""
	}
	if info, err := os.Stat(raw); err == nil && !info.IsDir() {
		return filepath.Dir(raw)
	}
	return raw
}

func (b *CommandBackend) verifyModelGate(ctx context.Context) error {
	registryPath := strings.TrimSpace(os.Getenv("EVR_MODEL_REGISTRY"))
	if registryPath == "" {
		return nil
	}
	modelDir := b.modelDirForGate()
	if modelDir == "" {
		return nil
	}
	gateScript := strings.TrimSpace(os.Getenv("EVR_MODEL_GATE_SCRIPT"))
	if gateScript == "" {
		gateScript = defaultModelGateScript
	}
	pubPath := strings.TrimSpace(os.Getenv("EVR_MODEL_GATE_PUB"))
	if pubPath == "" {
		pubPath = filepath.Join(filepath.Dir(registryPath), "model_gate_pub.pem")
	}
	pyBin := strings.TrimSpace(os.Getenv("EVR_MODEL_GATE_PYTHON"))
	if pyBin == "" {
		if strings.Contains(strings.ToLower(filepath.Base(b.command)), "python") {
			pyBin = b.command
		} else {
			pyBin = "python3"
		}
	}
	cmd := exec.CommandContext(
		ctx,
		pyBin,
		gateScript,
		"verify",
		"--model-id", b.specID,
		"--dir", modelDir,
		"--pub", pubPath,
		"--registry", registryPath,
	)
	out, err := cmd.CombinedOutput()
	if err != nil {
		msg := strings.TrimSpace(string(out))
		var exitErr *exec.ExitError
		if errors.As(err, &exitErr) && exitErr.ExitCode() == 2 {
			if msg != "" {
				return fmt.Errorf("model gate refused %s (exit 2): %s", b.specID, msg)
			}
			return fmt.Errorf("model gate refused %s (exit 2)", b.specID)
		}
		if msg != "" {
			return fmt.Errorf("model gate verification failed for %s: %w: %s", b.specID, err, msg)
		}
		return fmt.Errorf("model gate verification failed for %s: %w", b.specID, err)
	}
	return nil
}

func (b *CommandBackend) startWorkerLocked(ctx context.Context) error {
	if b.worker != nil {
		return nil
	}
	if err := b.verifyModelGate(ctx); err != nil {
		return err
	}
	if b.registry != nil {
		if err := b.registry.AdmitResidentForContext(ctx, b.specID, b.memoryMB, b.stopWorkerIfIdle); err != nil {
			return err
		}
	}
	cmd := exec.Command(b.command, b.args...)
	stdin, err := cmd.StdinPipe()
	if err != nil {
		if b.registry != nil {
			b.registry.releaseResident(b.specID)
		}
		return err
	}
	stdout, err := cmd.StdoutPipe()
	if err != nil {
		_ = stdin.Close()
		if b.registry != nil {
			b.registry.releaseResident(b.specID)
		}
		return err
	}
	cmd.Stderr = os.Stderr
	if err := cmd.Start(); err != nil {
		if b.registry != nil {
			b.registry.releaseResident(b.specID)
		}
		return fmt.Errorf("start persistent worker: %w", err)
	}
	scanner := bufio.NewScanner(stdout)
	scanner.Buffer(make([]byte, 64<<10), maxProviderResponseBytes+1)
	b.worker = &commandWorker{cmd: cmd, stdin: stdin, scanner: scanner}
	line, err := b.worker.readLine(ctx)
	if err != nil {
		b.killWorkerLocked()
		return fmt.Errorf("persistent worker startup: %w", err)
	}
	if !strings.Contains(line, `"ready"`) {
		b.killWorkerLocked()
		var greetErr commandResponse
		if json.Unmarshal([]byte(line), &greetErr) == nil && (greetErr.Code == "uma_memory_pressure" || greetErr.HTTPStatus == http.StatusServiceUnavailable) {
			msg := greetErr.Error
			if msg == "" {
				msg = "UMA memory budget exceeded during worker startup"
			}
			return NewNonFallbackError(&UMAPressureError{Message: msg})
		}
		return fmt.Errorf("persistent worker startup: unexpected greeting %q", line)
	}
	return nil
}

func (b *CommandBackend) callPersistent(ctx context.Context, request commandRequest) (commandResponse, error) {
	ctx, cancel := context.WithTimeout(ctx, b.timeout)
	defer cancel()
	body, err := json.Marshal(request)
	if err != nil {
		return commandResponse{}, err
	}
	body = append(body, '\n')
	b.workerMu.Lock()
	defer b.workerMu.Unlock()
	var lastErr error
	for attempt := 0; attempt < 2; attempt++ {
		if b.worker == nil {
			if err := b.startWorkerLocked(ctx); err != nil {
				return commandResponse{}, err
			}
		}
		worker := b.worker
		if _, err := worker.stdin.Write(body); err != nil {
			lastErr = err
			b.killWorkerLocked()
			continue
		}
		line, keptAlive, err := worker.readLineCooperative(ctx, 1000*time.Millisecond)
		if err != nil {
			lastErr = err
			if !keptAlive {
				b.killWorkerLocked()
			}
			if ctx.Err() != nil {
				return commandResponse{}, ctx.Err()
			}
			continue
		}
		if len(line) > maxProviderResponseBytes {
			b.killWorkerLocked()
			return commandResponse{}, errors.New("provider worker response exceeded size limit")
		}
		var response commandResponse
		if err := json.Unmarshal([]byte(line), &response); err != nil {
			b.killWorkerLocked()
			return commandResponse{}, fmt.Errorf("decode provider worker response: %w", err)
		}
		if response.Error != "" {
			if response.Code == "uma_memory_pressure" || response.HTTPStatus == http.StatusServiceUnavailable {
				return commandResponse{}, NewNonFallbackError(&UMAPressureError{Message: response.Error})
			}
			return commandResponse{}, fmt.Errorf("provider worker: %s", response.Error)
		}
		if b.registry != nil {
			b.registry.touchResident(b.specID)
		}
		return response, nil
	}
	return commandResponse{}, fmt.Errorf("provider worker request: %w", lastErr)
}

func (b *CommandBackend) call(ctx context.Context, request commandRequest) (commandResponse, error) {
	if b.persistent {
		return b.callPersistent(ctx, request)
	}
	ctx, cancel := context.WithTimeout(ctx, b.timeout)
	defer cancel()
	if err := b.verifyModelGate(ctx); err != nil {
		return commandResponse{}, err
	}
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
	req := commandRequest{
		Operation:     "chat",
		SessionID:     sessionIDFromContext(ctx),
		Messages:      messages,
		Tools:         tools,
		MaxTokens:     opts.MaxTokens,
		ContextLength: opts.ContextLength,
	}
	if opts.Temperature >= 0 {
		temp := opts.Temperature
		req.Temperature = &temp
	}
	if opts.TopK > 0 {
		req.TopK = opts.TopK
	}
	if opts.TopP > 0 {
		topP := opts.TopP
		req.TopP = &topP
	}
	if opts.RepetitionPenalty > 0 {
		rp := opts.RepetitionPenalty
		req.RepetitionPenalty = &rp
	}
	response, err := b.call(ctx, req)
	return ChatResult{
		Content:          response.Content,
		ToolCalls:        response.ToolCalls,
		PromptTokens:     response.PromptTokens,
		CompletionTokens: response.CompletionTokens,
		CachedTokens:     response.CachedTokens,
		Truncated:        response.Truncated,
	}, err
}

func indexToolCallsForStream(raw json.RawMessage) json.RawMessage {
	var calls []map[string]any
	if err := json.Unmarshal(raw, &calls); err != nil || len(calls) == 0 {
		return raw
	}
	for i := range calls {
		if _, exists := calls[i]["index"]; !exists {
			calls[i]["index"] = i
		}
	}
	out, err := json.Marshal(calls)
	if err != nil {
		return raw
	}
	return out
}

func (b *CommandBackend) GenerateChatStream(ctx context.Context, messages []Message, opts GenerateOptions, tools json.RawMessage, onChunk func(StreamChunk) error) (ChatResult, error) {
	if !b.persistent {
		startedAt := time.Now()
		res, err := b.GenerateChat(ctx, messages, opts, tools)
		if err != nil {
			return res, err
		}
		res.TTFTMS = float64(time.Since(startedAt).Microseconds()) / 1000.0
		if onChunk != nil {
			if res.Content != "" {
				if err := onChunk(StreamChunk{DeltaContent: res.Content}); err != nil {
					return res, err
				}
			}
			if hasToolCalls(res.ToolCalls) {
				if err := onChunk(StreamChunk{ToolCalls: indexToolCallsForStream(res.ToolCalls)}); err != nil {
					return res, err
				}
			}
		}
		return res, nil
	}

	req := commandRequest{
		Operation:     "chat",
		SessionID:     sessionIDFromContext(ctx),
		Messages:      messages,
		Tools:         tools,
		MaxTokens:     opts.MaxTokens,
		ContextLength: opts.ContextLength,
		Stream:        true,
	}
	if opts.Temperature >= 0 {
		temp := opts.Temperature
		req.Temperature = &temp
	}
	if opts.TopK > 0 {
		req.TopK = opts.TopK
	}
	if opts.TopP > 0 {
		topP := opts.TopP
		req.TopP = &topP
	}
	if opts.RepetitionPenalty > 0 {
		rp := opts.RepetitionPenalty
		req.RepetitionPenalty = &rp
	}
	body, err := json.Marshal(req)
	if err != nil {
		return ChatResult{}, err
	}
	body = append(body, '\n')

	ctx, cancel := context.WithTimeout(ctx, b.timeout)
	defer cancel()

	b.workerMu.Lock()
	defer b.workerMu.Unlock()

	var lastErr error
	for attempt := 0; attempt < 2; attempt++ {
		if b.worker == nil {
			if err := b.startWorkerLocked(ctx); err != nil {
				return ChatResult{}, err
			}
		}
		worker := b.worker
		startedAt := time.Now()
		if _, err := worker.stdin.Write(body); err != nil {
			lastErr = err
			b.killWorkerLocked()
			continue
		}

		var (
			contentBuf     strings.Builder
			ttftMS         float64
			lastTokenAt    time.Time
			tokenChunks    int
			emittedContent bool
			retryAttempt   bool
		)
		for {
			line, keptAlive, err := worker.readLineCooperative(ctx, 1000*time.Millisecond)
			if err != nil {
				lastErr = err
				if ctx.Err() != nil {
					if !keptAlive || !drainStreamToFinalFrame(worker, line, 1000*time.Millisecond) {
						b.killWorkerLocked()
					} else if b.registry != nil {
						b.registry.touchResident(b.specID)
					}
					return ChatResult{}, ctx.Err()
				}
				b.killWorkerLocked()
				if !emittedContent && attempt == 0 {
					retryAttempt = true
					break
				}
				return ChatResult{}, fmt.Errorf("provider worker stream: %w", err)
			}
			if len(line) > maxProviderResponseBytes {
				b.killWorkerLocked()
				return ChatResult{}, errors.New("provider worker response exceeded size limit")
			}
			var response commandResponse
			if err := json.Unmarshal([]byte(line), &response); err != nil {
				b.killWorkerLocked()
				return ChatResult{}, fmt.Errorf("decode provider worker response: %w", err)
			}
			if response.Error != "" {
				if response.Code == "uma_memory_pressure" || response.HTTPStatus == http.StatusServiceUnavailable {
					return ChatResult{}, NewNonFallbackError(&UMAPressureError{Message: response.Error})
				}
				return ChatResult{}, fmt.Errorf("provider worker: %s", response.Error)
			}
			if response.Delta != "" && !response.Done {
				now := time.Now()
				if ttftMS == 0 {
					ttftMS = float64(now.Sub(startedAt).Microseconds()) / 1000.0
				}
				lastTokenAt = now
				tokenChunks++
				contentBuf.WriteString(response.Delta)
				emittedContent = true
				if onChunk != nil {
					if err := onChunk(StreamChunk{DeltaContent: response.Delta}); err != nil {
						if worker.cmd != nil && worker.cmd.Process != nil {
							_ = worker.cmd.Process.Signal(syscall.SIGUSR1)
						}
						if !drainStreamToFinalFrame(worker, "", 1000*time.Millisecond) {
							b.killWorkerLocked()
						}
						return ChatResult{}, err
					}
				}
				continue
			}

			// Final frame (response.Done == true) or legacy single-line worker response.
			if b.registry != nil {
				b.registry.touchResident(b.specID)
			}
			if !emittedContent && response.Content != "" {
				if ttftMS == 0 {
					ttftMS = float64(time.Since(startedAt).Microseconds()) / 1000.0
				}
				if onChunk != nil {
					if err := onChunk(StreamChunk{DeltaContent: response.Content}); err != nil {
						return ChatResult{}, err
					}
				}
			}
			if hasToolCalls(response.ToolCalls) {
				if ttftMS == 0 {
					ttftMS = float64(time.Since(startedAt).Microseconds()) / 1000.0
				}
				if onChunk != nil {
					if err := onChunk(StreamChunk{ToolCalls: indexToolCallsForStream(response.ToolCalls)}); err != nil {
						return ChatResult{}, err
					}
				}
			}
			var itlMS float64
			if tokenChunks > 1 && !lastTokenAt.IsZero() {
				genMS := float64(lastTokenAt.Sub(startedAt).Microseconds())/1000.0 - ttftMS
				if genMS > 0 {
					itlMS = genMS / float64(tokenChunks-1)
				}
			}
			finalContent := response.Content
			if finalContent == "" && !hasToolCalls(response.ToolCalls) && contentBuf.Len() > 0 {
				finalContent = contentBuf.String()
			}
			return ChatResult{
				Content:          finalContent,
				ToolCalls:        response.ToolCalls,
				PromptTokens:     response.PromptTokens,
				CompletionTokens: response.CompletionTokens,
				CachedTokens:     response.CachedTokens,
				Truncated:        response.Truncated,
				TTFTMS:           ttftMS,
				ITLMS:            itlMS,
			}, nil
		}
		if retryAttempt {
			continue
		}
	}
	return ChatResult{}, fmt.Errorf("provider worker stream request: %w", lastErr)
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
