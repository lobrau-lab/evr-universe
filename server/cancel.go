package main

import (
	"context"
	"sync"
)

// InflightTracker maps client-facing request IDs to cancellation funcs for
// active generations. All operations are race-safe and idempotent.
type InflightTracker struct {
	mu         sync.Mutex
	cancels    map[string]context.CancelFunc
	bgCancels  map[uint64]context.CancelFunc
	nextBGID   uint64
}

func NewInflightTracker() *InflightTracker {
	return &InflightTracker{
		cancels:   make(map[string]context.CancelFunc),
		bgCancels: make(map[uint64]context.CancelFunc),
	}
}

// RegisterBackground tracks an in-flight background job so any foreground
// inference request can immediately preempt it via CancelAllBackground.
func (t *InflightTracker) RegisterBackground(cancel context.CancelFunc, ids ...string) func() {
	if t == nil || cancel == nil {
		return func() {}
	}
	cleanupIDs := t.Register(cancel, ids...)
	t.mu.Lock()
	if t.bgCancels == nil {
		t.bgCancels = make(map[uint64]context.CancelFunc)
	}
	t.nextBGID++
	bgID := t.nextBGID
	t.bgCancels[bgID] = cancel
	t.mu.Unlock()

	var once sync.Once
	return func() {
		once.Do(func() {
			t.mu.Lock()
			delete(t.bgCancels, bgID)
			t.mu.Unlock()
			cleanupIDs()
		})
	}
}

// CancelAllBackground immediately cancels every in-flight background request
// and returns the number of background jobs cancelled.
func (t *InflightTracker) CancelAllBackground() int {
	if t == nil {
		return 0
	}
	t.mu.Lock()
	if len(t.bgCancels) == 0 {
		t.mu.Unlock()
		return 0
	}
	toCancel := make([]context.CancelFunc, 0, len(t.bgCancels))
	for id, fn := range t.bgCancels {
		if fn != nil {
			toCancel = append(toCancel, fn)
		}
		delete(t.bgCancels, id)
	}
	t.mu.Unlock()
	for _, fn := range toCancel {
		fn()
	}
	return len(toCancel)
}

// Register binds one or more request aliases (e.g., request_id, X-EVR-Trace)
// to the same cancel func and returns a cleanup func that removes them.
func (t *InflightTracker) Register(cancel context.CancelFunc, ids ...string) func() {
	if t == nil || cancel == nil {
		return func() {}
	}
	clean := make([]string, 0, len(ids))
	for _, id := range ids {
		if id != "" {
			clean = append(clean, id)
		}
	}
	if len(clean) == 0 {
		return func() {}
	}
	t.mu.Lock()
	if t.cancels == nil {
		t.cancels = make(map[string]context.CancelFunc)
	}
	for _, id := range clean {
		t.cancels[id] = cancel
	}
	t.mu.Unlock()

	var once sync.Once
	return func() {
		once.Do(func() {
			t.mu.Lock()
			for _, id := range clean {
				delete(t.cancels, id)
			}
			t.mu.Unlock()
		})
	}
}

// Cancel triggers cancellation for id if active. Calling Cancel repeatedly or
// after completion is safe and returns false once no longer in flight.
func (t *InflightTracker) Cancel(id string) bool {
	if t == nil || id == "" {
		return false
	}
	t.mu.Lock()
	cancel, ok := t.cancels[id]
	if ok {
		delete(t.cancels, id)
	}
	t.mu.Unlock()
	if ok && cancel != nil {
		cancel()
		return true
	}
	return false
}

func (t *InflightTracker) Count() int {
	if t == nil {
		return 0
	}
	t.mu.Lock()
	defer t.mu.Unlock()
	return len(t.cancels)
}
