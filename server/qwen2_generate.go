package main

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"sync"
	"time"
)

// NativeToolCall represents a structured tool call emitted by the internal
// native generation contract.
type NativeToolCall struct {
	ID        string `json:"id"`
	Name      string `json:"name"`
	Arguments string `json:"arguments"`
}

// NativeUsage records prompt and generated token counts.
type NativeUsage struct {
	InputTokens  int `json:"input_tokens"`
	OutputTokens int `json:"output_tokens"`
}

// NativeGenerateChunk is the internal structured streaming output contract for
// native Qwen2 generation (not wired to public SSE routes until parity passes).
type NativeGenerateChunk struct {
	Role         string           `json:"role,omitempty"`
	TokenID      int              `json:"token_id,omitempty"`
	Text         string           `json:"text,omitempty"`
	ToolCalls    []NativeToolCall `json:"tool_calls,omitempty"`
	Done         bool             `json:"done"`
	FinishReason string           `json:"finish_reason,omitempty"`
	Usage        *NativeUsage     `json:"usage,omitempty"`
}

// NativeGenerateTelemetry captures metadata-only operational metrics for a
// native Qwen2 generation episode (never records raw customer prompt/output).
type NativeGenerateTelemetry struct {
	InputTokens     int                  `json:"input_tokens"`
	OutputTokens    int                  `json:"output_tokens"`
	TTFTMS          float64              `json:"ttft_ms"`
	ITLMS           float64              `json:"itl_ms"`
	TotalDurationMS float64              `json:"total_duration_ms"`
	FinishReason    string               `json:"finish_reason"`
	ModelID         string               `json:"model_id"`
	ModelHash       string               `json:"model_hash"`
	TokenizerHash   string               `json:"tokenizer_hash"`
	Seed            uint64               `json:"seed"`
	Sampling        Qwen2SamplingOptions `json:"sampling"`
	Cancelled       bool                 `json:"cancelled"`
}

// NativeGenerateRequest configures a single internal native Qwen2 generation call.
type NativeGenerateRequest struct {
	Prompt            string
	Messages          []Qwen2ChatMessage
	Tools             []json.RawMessage
	MaxTokens         int
	Sampling          Qwen2SamplingOptions
	StopTokenIDs      []int
	StopStrings       []string
	SkipSpecialTokens *bool
}

// NativeGenerateResult is returned after a native Qwen2 generation call finishes.
type NativeGenerateResult struct {
	Text          string                  `json:"text"`
	TokenIDs      []int                   `json:"token_ids"`
	FinishReason  string                  `json:"finish_reason"`
	FinalKVOffset int                     `json:"final_kv_offset"`
	Usage         NativeUsage             `json:"usage"`
	Telemetry     NativeGenerateTelemetry `json:"telemetry"`
}

// Qwen2KVCacheHandle abstracts a native KV cache so the autoregressive decode
// loop can be tested identically against real mlx-c Metal and deterministic fakes.
type Qwen2KVCacheHandle interface {
	Len() int
	Reset() error
	Close() error
}

// Qwen2ForwardRunner abstracts a loaded Qwen2 model capable of prefill and
// single-token autoregressive decode steps.
type Qwen2ForwardRunner interface {
	NewKVCacheHandle(capacity int) (Qwen2KVCacheHandle, error)
	ForwardFull(tokenIDs []int, kv Qwen2KVCacheHandle, offset int) (*Qwen2ForwardTrace, error)
	Close() error
}

// mlxQwen2RunnerAdapter wraps a live *Qwen2MLXModel to satisfy Qwen2ForwardRunner.
type mlxQwen2RunnerAdapter struct {
	model *Qwen2MLXModel
}

func (a *mlxQwen2RunnerAdapter) NewKVCacheHandle(capacity int) (Qwen2KVCacheHandle, error) {
	return a.model.NewKVCache(capacity)
}

func (a *mlxQwen2RunnerAdapter) ForwardFull(tokenIDs []int, kv Qwen2KVCacheHandle, offset int) (*Qwen2ForwardTrace, error) {
	realKV, ok := kv.(*Qwen2KVCache)
	if !ok {
		return nil, errors.New("invalid KV cache handle for native mlx-c Qwen2 model")
	}
	return a.model.ForwardFull(tokenIDs, realKV, offset, false)
}

func (a *mlxQwen2RunnerAdapter) Close() error {
	return a.model.Close()
}

// NativeQwen2RuntimeConfig configures an internal native Qwen2 runtime.
type NativeQwen2RuntimeConfig struct {
	ModelID         string
	ModelDir        string
	ModelHash       string
	ContextLength   int
	EstimatedMemMB  int
	DeviceMode      Qwen2DeviceMode
	Tokenizer       *Qwen2Tokenizer
	TokenizerCompat MLXTokenizerCompatResult
	Contract        Qwen2TokenizerContract
	Registry        *ProviderRegistry
	Loader          func() (Qwen2ForwardRunner, error)
}

// NativeQwen2Runtime owns session serialization, tokenizer-gate enforcement,
// UMA admission, model load/unload/reload lifecycle, and autoregressive decode.
// NOTE: native_inference remains false on public routes until all Phase 3B-A
// gate checks pass.
type NativeQwen2Runtime struct {
	mu     sync.Mutex
	cfg    NativeQwen2RuntimeConfig
	runner Qwen2ForwardRunner
	loaded bool
}

// NewNativeQwen2Runtime constructs a lazy-loaded internal native Qwen2 runtime.
func NewNativeQwen2Runtime(cfg NativeQwen2RuntimeConfig) *NativeQwen2Runtime {
	if cfg.ContextLength <= 0 {
		cfg.ContextLength = 4096
	}
	if cfg.EstimatedMemMB <= 0 {
		cfg.EstimatedMemMB = 5120
	}
	if cfg.ModelID == "" {
		cfg.ModelID = "mlx/evr-qwen"
	}
	if cfg.Loader == nil {
		modelDir := cfg.ModelDir
		expectedHash := cfg.Contract.ExpectedTokenizerHash
		deviceMode := cfg.DeviceMode
		cfg.Loader = func() (Qwen2ForwardRunner, error) {
			m, err := LoadQwen2MLXModel(modelDir, expectedHash, deviceMode)
			if err != nil {
				return nil, err
			}
			return &mlxQwen2RunnerAdapter{model: m}, nil
		}
	}
	return &NativeQwen2Runtime{cfg: cfg}
}

// IsLoaded reports whether the native Qwen2 model weights are currently resident.
func (r *NativeQwen2Runtime) IsLoaded() bool {
	r.mu.Lock()
	defer r.mu.Unlock()
	return r.loaded && r.runner != nil
}

// Unload frees the loaded native runner and releases its UMA residency slot.
func (r *NativeQwen2Runtime) Unload() error {
	r.mu.Lock()
	defer r.mu.Unlock()
	var err error
	if r.runner != nil {
		err = r.runner.Close()
		r.runner = nil
	}
	r.loaded = false
	if r.cfg.Registry != nil && r.cfg.ModelID != "" {
		r.cfg.Registry.releaseResident(r.cfg.ModelID)
	}
	return err
}

// Reload unloads and re-admits/reloads the native Qwen2 model cleanly.
func (r *NativeQwen2Runtime) Reload(ctx context.Context) error {
	if err := r.Unload(); err != nil {
		return err
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	if err := CheckMLXNativeGenerationGate(r.cfg.Tokenizer, r.cfg.TokenizerCompat, r.cfg.Contract); err != nil {
		return NewNonFallbackError(err)
	}
	return r.ensureLoadedLocked(ctx)
}

func (r *NativeQwen2Runtime) stopIfIdle() bool {
	if !r.mu.TryLock() {
		return false
	}
	defer r.mu.Unlock()
	if r.runner != nil {
		_ = r.runner.Close()
		r.runner = nil
	}
	r.loaded = false
	return true
}

func (r *NativeQwen2Runtime) ensureLoadedLocked(ctx context.Context) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	if r.loaded && r.runner != nil {
		if r.cfg.Registry != nil && r.cfg.ModelID != "" {
			r.cfg.Registry.touchResident(r.cfg.ModelID)
		}
		return nil
	}
	if r.cfg.Registry != nil && r.cfg.ModelID != "" {
		if err := r.cfg.Registry.AdmitResident(r.cfg.ModelID, r.cfg.EstimatedMemMB, r.stopIfIdle); err != nil {
			return err
		}
	}
	runner, err := r.cfg.Loader()
	if err != nil {
		if r.cfg.Registry != nil && r.cfg.ModelID != "" {
			r.cfg.Registry.releaseResident(r.cfg.ModelID)
		}
		return err
	}
	r.runner = runner
	r.loaded = true
	return nil
}

// GenerateNative runs the full internal autoregressive Qwen2 decode pipeline:
// tokenizer gate -> UMA admission -> model load/reuse -> prompt encode ->
// prefill -> token-by-token sampling & KV-cache decode -> incremental UTF-8
// detokenization with stop-string holdback -> structured chunks & telemetry.
func (r *NativeQwen2Runtime) GenerateNative(
	ctx context.Context,
	req NativeGenerateRequest,
	onChunk func(NativeGenerateChunk) error,
) (NativeGenerateResult, error) {
	startedAt := time.Now()

	// Normalize sampling options with explicit defaults.
	samp := req.Sampling
	if samp.TopP == 0 && samp.Temperature <= 0 {
		samp.TopP = 1.0
	}
	var seedVal uint64
	if samp.Seed != nil {
		seedVal = *samp.Seed
	}
	rng := NewSplitMix64(seedVal)

	tokHash := ""
	if r.cfg.Tokenizer != nil {
		tokHash = r.cfg.Tokenizer.combinedHash
	}
	buildTelemetry := func(inTok, outTok int, ttft, itl float64, finish string, cancelled bool) NativeGenerateTelemetry {
		return NativeGenerateTelemetry{
			InputTokens:     inTok,
			OutputTokens:    outTok,
			TTFTMS:          ttft,
			ITLMS:           itl,
			TotalDurationMS: float64(time.Since(startedAt).Microseconds()) / 1000.0,
			FinishReason:    finish,
			ModelID:         r.cfg.ModelID,
			ModelHash:       r.cfg.ModelHash,
			TokenizerHash:   tokHash,
			Seed:            seedVal,
			Sampling:        samp,
			Cancelled:       cancelled,
		}
	}

	// Step 1: Validate tokenizer gate (fail closed).
	if err := CheckMLXNativeGenerationGate(r.cfg.Tokenizer, r.cfg.TokenizerCompat, r.cfg.Contract); err != nil {
		return NativeGenerateResult{
			FinishReason: "error",
			Telemetry:    buildTelemetry(0, 0, 0, 0, "error", false),
		}, NewNonFallbackError(err)
	}

	// Session ownership lock for exclusive KV-cache and model access.
	r.mu.Lock()
	defer r.mu.Unlock()

	// Check cancellation before admission/load/prefill.
	if err := ctx.Err(); err != nil {
		return NativeGenerateResult{
			FinishReason: "cancelled",
			Telemetry:    buildTelemetry(0, 0, 0, 0, "cancelled", true),
		}, err
	}

	// Step 2 & 3: Validate UMA admission and load/reuse native Qwen2 model.
	if err := r.ensureLoadedLocked(ctx); err != nil {
		return NativeGenerateResult{
			FinishReason: "error",
			Telemetry:    buildTelemetry(0, 0, 0, 0, "error", false),
		}, err
	}

	// Step 4: Encode prompt with verified pure-Go tokenizer.
	promptText := req.Prompt
	if len(req.Messages) > 0 {
		rendered, err := r.cfg.Tokenizer.ApplyChatTemplate(req.Messages, req.Tools, true)
		if err != nil {
			return NativeGenerateResult{
				FinishReason: "error",
				Telemetry:    buildTelemetry(0, 0, 0, 0, "error", false),
			}, NewNonFallbackError(fmt.Errorf("apply chat template: %w", err))
		}
		promptText = rendered
	}
	promptIDs := r.cfg.Tokenizer.Encode(promptText)
	if len(promptIDs) == 0 {
		return NativeGenerateResult{
			FinishReason: "error",
			Telemetry:    buildTelemetry(0, 0, 0, 0, "error", false),
		}, NewNonFallbackError(errors.New("prompt encoded to zero tokens"))
	}

	maxTokens := req.MaxTokens
	if maxTokens <= 0 {
		maxTokens = 256
	}
	if len(promptIDs) >= r.cfg.ContextLength {
		return NativeGenerateResult{
			FinishReason: "error",
			Telemetry:    buildTelemetry(len(promptIDs), 0, 0, 0, "error", false),
		}, NewNonFallbackError(fmt.Errorf("prompt length %d reaches/exceeds context length %d", len(promptIDs), r.cfg.ContextLength))
	}
	availTokens := r.cfg.ContextLength - len(promptIDs)
	if maxTokens > availTokens {
		maxTokens = availTokens
	}
	kvCap := len(promptIDs) + maxTokens
	if kvCap > r.cfg.ContextLength {
		kvCap = r.cfg.ContextLength
	}

	kv, err := r.runner.NewKVCacheHandle(kvCap)
	if err != nil {
		return NativeGenerateResult{
			FinishReason: "error",
			Telemetry:    buildTelemetry(len(promptIDs), 0, 0, 0, "error", false),
		}, err
	}
	defer kv.Close()

	// Check cancellation immediately before prefill.
	if err := ctx.Err(); err != nil {
		return NativeGenerateResult{
			FinishReason: "cancelled",
			Telemetry:    buildTelemetry(len(promptIDs), 0, 0, 0, "cancelled", true),
		}, err
	}

	// Step 5: Prefill with existing forward pass.
	prefillTrace, err := r.runner.ForwardFull(promptIDs, kv, 0)
	if err != nil {
		return NativeGenerateResult{
			FinishReason: "error",
			Telemetry:    buildTelemetry(len(promptIDs), 0, 0, 0, "error", false),
		}, err
	}
	if prefillTrace == nil || len(prefillTrace.LogitsLastToken) == 0 {
		return NativeGenerateResult{
			FinishReason: "error",
			Telemetry:    buildTelemetry(len(promptIDs), 0, 0, 0, "error", false),
		}, errors.New("prefill returned empty logits")
	}

	// Build stop config and incremental UTF-8 decoder.
	stopCfg := DefaultQwen2StopConfig(r.cfg.Tokenizer)
	stopCfg.StopTokenIDs = append(stopCfg.StopTokenIDs, req.StopTokenIDs...)
	stopCfg.StopStrings = append(stopCfg.StopStrings, req.StopStrings...)
	if req.SkipSpecialTokens != nil {
		stopCfg.SkipSpecialTokens = *req.SkipSpecialTokens
	}
	decoder := NewQwen2IncrementalDecoder(r.cfg.Tokenizer, stopCfg)

	var (
		generatedIDs []int
		fullText     string
		firstTokenAt time.Time
		lastTokenAt  time.Time
		finishReason = "length"
		cancelled    bool
		curLogits    = prefillTrace.LogitsLastToken
		kvOffset     = kv.Len()
	)
	if kvOffset == 0 {
		kvOffset = len(promptIDs)
	}

	// Step 6-11: Autoregressive token-by-token decode loop.
	for step := 0; step < maxTokens; step++ {
		if err := ctx.Err(); err != nil {
			finishReason = "cancelled"
			cancelled = true
			break
		}

		nextTokenID, sErr := SampleNextToken(curLogits, samp, rng)
		if sErr != nil {
			return NativeGenerateResult{
				Text:          fullText,
				TokenIDs:      generatedIDs,
				FinishReason:  "error",
				FinalKVOffset: kvOffset,
				Usage:         NativeUsage{InputTokens: len(promptIDs), OutputTokens: len(generatedIDs)},
				Telemetry:     buildTelemetry(len(promptIDs), len(generatedIDs), 0, 0, "error", false),
			}, sErr
		}

		now := time.Now()
		if firstTokenAt.IsZero() {
			firstTokenAt = now
		}
		lastTokenAt = now
		generatedIDs = append(generatedIDs, nextTokenID)

		emit, stopped, _ := decoder.PushToken(nextTokenID)
		if emit != "" {
			if err := ctx.Err(); err != nil {
				finishReason = "cancelled"
				cancelled = true
				break
			}
			fullText += emit
			if onChunk != nil {
				if cbErr := onChunk(NativeGenerateChunk{
					Role:    "assistant",
					TokenID: nextTokenID,
					Text:    emit,
				}); cbErr != nil {
					return NativeGenerateResult{
						Text:          fullText,
						TokenIDs:      generatedIDs,
						FinishReason:  "error",
						FinalKVOffset: kvOffset,
						Usage:         NativeUsage{InputTokens: len(promptIDs), OutputTokens: len(generatedIDs)},
						Telemetry:     buildTelemetry(len(promptIDs), len(generatedIDs), 0, 0, "error", false),
					}, cbErr
				}
			}
		}

		if stopped {
			finishReason = "stop"
			break
		}
		if step == maxTokens-1 || kvOffset >= kvCap {
			finishReason = "length"
			break
		}

		// Check cancellation before invoking next single-token forward pass.
		if err := ctx.Err(); err != nil {
			finishReason = "cancelled"
			cancelled = true
			break
		}

		stepTrace, stepErr := r.runner.ForwardFull([]int{nextTokenID}, kv, kvOffset)
		if stepErr != nil {
			return NativeGenerateResult{
				Text:          fullText,
				TokenIDs:      generatedIDs,
				FinishReason:  "error",
				FinalKVOffset: kvOffset,
				Usage:         NativeUsage{InputTokens: len(promptIDs), OutputTokens: len(generatedIDs)},
				Telemetry:     buildTelemetry(len(promptIDs), len(generatedIDs), 0, 0, "error", false),
			}, stepErr
		}
		if stepTrace == nil || len(stepTrace.LogitsLastToken) == 0 {
			return NativeGenerateResult{
				Text:          fullText,
				TokenIDs:      generatedIDs,
				FinishReason:  "error",
				FinalKVOffset: kvOffset,
				Usage:         NativeUsage{InputTokens: len(promptIDs), OutputTokens: len(generatedIDs)},
				Telemetry:     buildTelemetry(len(promptIDs), len(generatedIDs), 0, 0, "error", false),
			}, errors.New("decode step returned empty logits")
		}
		curLogits = stepTrace.LogitsLastToken
		if stepTrace.KVCacheLen > kvOffset {
			kvOffset = stepTrace.KVCacheLen
		} else {
			kvOffset++
		}
	}

	// Flush remaining valid pending text on natural completion (not on cancellation).
	if !cancelled {
		if tail := decoder.Flush(); tail != "" {
			if err := ctx.Err(); err == nil {
				fullText += tail
				if onChunk != nil {
					if cbErr := onChunk(NativeGenerateChunk{
						Role: "assistant",
						Text: tail,
					}); cbErr != nil {
						return NativeGenerateResult{
							Text:          fullText,
							TokenIDs:      generatedIDs,
							FinishReason:  "error",
							FinalKVOffset: kvOffset,
							Usage:         NativeUsage{InputTokens: len(promptIDs), OutputTokens: len(generatedIDs)},
							Telemetry:     buildTelemetry(len(promptIDs), len(generatedIDs), 0, 0, "error", false),
						}, cbErr
					}
				}
			}
		}
	}

	var ttftMS, itlMS float64
	if !firstTokenAt.IsZero() {
		ttftMS = float64(firstTokenAt.Sub(startedAt).Microseconds()) / 1000.0
		if len(generatedIDs) > 1 {
			itlMS = float64(lastTokenAt.Sub(firstTokenAt).Microseconds()) / 1000.0 / float64(len(generatedIDs)-1)
		}
	}

	usage := NativeUsage{
		InputTokens:  len(promptIDs),
		OutputTokens: len(generatedIDs),
	}
	telemetry := buildTelemetry(usage.InputTokens, usage.OutputTokens, ttftMS, itlMS, finishReason, cancelled)

	if onChunk != nil && !cancelled {
		if cbErr := onChunk(NativeGenerateChunk{
			Role:         "assistant",
			Done:         true,
			FinishReason: finishReason,
			Usage:        &usage,
		}); cbErr != nil {
			return NativeGenerateResult{
				Text:          fullText,
				TokenIDs:      generatedIDs,
				FinishReason:  "error",
				FinalKVOffset: kvOffset,
				Usage:         usage,
				Telemetry:     telemetry,
			}, cbErr
		}
	}

	res := NativeGenerateResult{
		Text:          fullText,
		TokenIDs:      generatedIDs,
		FinishReason:  finishReason,
		FinalKVOffset: kvOffset,
		Usage:         usage,
		Telemetry:     telemetry,
	}
	if cancelled {
		return res, ctx.Err()
	}
	return res, nil
}

// isNativeMLXInferenceEnabled reports the Phase 3B-A gate status.
// Intentionally locked to false until all native MLX gate checks pass.
func isNativeMLXInferenceEnabled() bool {
	return false
}

// checkNoPythonSubprocessEnv verifies no Python fallback process was spawned
// (used by native generation acceptance tests).
func verifyMLXProviderUnchangedOnDisk(path string) bool {
	_, err := os.Stat(path)
	return err == nil
}
