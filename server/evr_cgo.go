//go:build darwin && cgo && evr

package main

/*
#cgo CFLAGS: -I${SRCDIR}/../evr
#cgo LDFLAGS: -L${SRCDIR}/../evr -levr -framework Accelerate -framework Foundation -framework Metal -Wl,-rpath,${SRCDIR}/../evr
#include <stdlib.h>
#include "evr_api.h"
*/
import "C"

import (
	"context"
	"crypto/rand"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	mrand "math/rand"
	"os"
	"sort"
	"strconv"
	"strings"
	"sync"
	"time"
	"unsafe"
)

const (
	maxPromptTokens     = 4096
	defaultOutputTokens = 256
	maxAllowedOutTokens = 2048
)

type EVRBackend struct {
	modelPath string
	handle    *C.EVRHandle
	tokenizer *EVRTokenizer
	mu        sync.Mutex

	registry *ProviderRegistry
	specID   string
	memoryMB int
}

// BindRegistry connects this native backend to the residency manager so it
// participates in UMA budget accounting and idle LRU eviction.
func (b *EVRBackend) BindRegistry(r *ProviderRegistry, id string, memoryMB int) {
	b.mu.Lock()
	defer b.mu.Unlock()
	b.registry = r
	b.specID = id
	b.memoryMB = memoryMB
}

// MemoryMB reports the estimated UMA footprint for this native backend.
func (b *EVRBackend) MemoryMB() int {
	b.mu.Lock()
	defer b.mu.Unlock()
	return b.memoryMB
}

// IsLoaded reports whether the native C/Metal handle is currently resident.
func (b *EVRBackend) IsLoaded() bool {
	b.mu.Lock()
	defer b.mu.Unlock()
	return b.handle != nil
}

// Unload frees the native C/Metal handle and releases its residency slot.
// The next inference call will transparently reload the model from disk.
func (b *EVRBackend) Unload() error {
	b.mu.Lock()
	defer b.mu.Unlock()
	if b.handle != nil {
		C.evr_free(b.handle)
		b.handle = nil
	}
	if b.registry != nil && b.specID != "" {
		b.registry.releaseResident(b.specID)
	}
	return nil
}

func (b *EVRBackend) stopIfIdle() bool {
	if !b.mu.TryLock() {
		return false
	}
	defer b.mu.Unlock()
	if b.handle != nil {
		C.evr_free(b.handle)
		b.handle = nil
	}
	return true
}

func defaultMaxOutputTokens() int {
	raw := strings.TrimSpace(os.Getenv("EVR_MAX_TOKENS"))
	if raw == "" {
		return defaultOutputTokens
	}
	parsed, err := strconv.Atoi(raw)
	if err != nil || parsed <= 0 {
		return defaultOutputTokens
	}
	if parsed > maxAllowedOutTokens {
		return maxAllowedOutTokens
	}
	return parsed
}

func NewEVRBackend(modelPath string) (BackendEngine, error) {
	if strings.ContainsRune(modelPath, '\x00') {
		return nil, errors.New("model path contains a NUL byte")
	}
	tokenizer, err := LoadEVRTokenizer(modelPath)
	if err != nil {
		return nil, err
	}
	b := &EVRBackend{modelPath: modelPath, tokenizer: tokenizer}
	if os.Getenv("EVR_LAZY_LOAD") == "1" {
		return b, nil
	}
	if err := b.ensureLoadedLocked(); err != nil {
		return nil, err
	}
	return b, nil
}

func (b *EVRBackend) ensureLoadedLocked() error {
	if b.handle != nil {
		if b.registry != nil && b.specID != "" {
			b.registry.touchResident(b.specID)
		}
		return nil
	}
	if b.registry != nil && b.specID != "" {
		b.registry.reserveResident(b.specID, b.memoryMB, b.stopIfIdle)
	}
	path := C.CString(b.modelPath)
	defer C.free(unsafe.Pointer(path))
	errorBuffer := make([]byte, 512)
	handle := C.evr_init(path, (*C.char)(unsafe.Pointer(&errorBuffer[0])), C.size_t(len(errorBuffer)))
	if handle == nil {
		if b.registry != nil && b.specID != "" {
			b.registry.releaseResident(b.specID)
		}
		message := strings.TrimRight(string(errorBuffer), "\x00")
		if message == "" {
			message = "native model initialization failed"
		}
		return errors.New(message)
	}
	if int(C.evr_vocab_size(handle)) != len(b.tokenizer.tokens) {
		C.evr_free(handle)
		if b.registry != nil && b.specID != "" {
			b.registry.releaseResident(b.specID)
		}
		return errors.New("native model and tokenizer vocabulary sizes differ")
	}
	b.handle = handle
	return nil
}

func (b *EVRBackend) HiddenSize() int {
	b.mu.Lock()
	defer b.mu.Unlock()
	if err := b.ensureLoadedLocked(); err != nil {
		return 0
	}
	return int(C.evr_hidden_size(b.handle))
}

func (b *EVRBackend) Generate(ctx context.Context, messages []Message) (string, error) {
	result, err := b.GenerateWithOptions(ctx, messages, GenerateOptions{
		MaxTokens:         defaultMaxOutputTokens(),
		Temperature:       0,
		RepetitionPenalty: 1.0,
	})
	return result.Content, err
}

func (b *EVRBackend) GenerateChat(ctx context.Context, messages []Message, opts GenerateOptions, tools json.RawMessage) (ChatResult, error) {
	result, err := b.GenerateWithOptions(ctx, messages, opts)
	if err != nil {
		return ChatResult{}, err
	}
	if len(tools) > 0 && result.Content != "" {
		if tc := extractNativeToolCalls(result.Content); len(tc) > 0 {
			result.ToolCalls = tc
			result.Content = ""
		}
	}
	return result, nil
}

func extractNativeToolCalls(text string) json.RawMessage {
	type toolFn struct {
		Name      string `json:"name"`
		Arguments string `json:"arguments"`
	}
	type toolCall struct {
		ID       string `json:"id"`
		Type     string `json:"type"`
		Function toolFn `json:"function"`
	}
	var calls []toolCall
	parseObj := func(raw string) {
		var obj map[string]any
		if err := json.Unmarshal([]byte(strings.TrimSpace(raw)), &obj); err != nil {
			return
		}
		name, _ := obj["name"].(string)
		if name == "" {
			name, _ = obj["tool"].(string)
		}
		args, okArgs := obj["arguments"].(map[string]any)
		if name != "" && okArgs {
			if rawArgs, err := json.Marshal(args); err == nil {
				calls = append(calls, toolCall{
					ID:       fmt.Sprintf("call_%d", len(calls)+1),
					Type:     "function",
					Function: toolFn{Name: name, Arguments: string(rawArgs)},
				})
			}
		}
	}

	// 1. Canonical EVR delimited wire format: <|tool_call|>{"name":...,"arguments":{...}}<|/tool_call|>
	const openTag = "<|tool_call|>"
	const closeTag = "<|/tool_call|>"
	pos := 0
	for {
		start := strings.Index(text[pos:], openTag)
		if start < 0 {
			break
		}
		bodyStart := pos + start + len(openTag)
		end := strings.Index(text[bodyStart:], closeTag)
		if end < 0 {
			break
		}
		parseObj(text[bodyStart : bodyStart+end])
		pos = bodyStart + end + len(closeTag)
	}

	// 2. Fallback: raw JSON tool objects for backward compatibility.
	if len(calls) == 0 {
		idx := 0
		for idx < len(text) {
			brace := strings.IndexByte(text[idx:], '{')
			if brace < 0 {
				break
			}
			start := idx + brace
			dec := json.NewDecoder(strings.NewReader(text[start:]))
			var obj map[string]any
			if err := dec.Decode(&obj); err != nil {
				idx = start + 1
				continue
			}
			name, _ := obj["name"].(string)
			if name == "" {
				name, _ = obj["tool"].(string)
			}
			args, okArgs := obj["arguments"].(map[string]any)
			if name != "" && okArgs {
				if rawArgs, err := json.Marshal(args); err == nil {
					calls = append(calls, toolCall{
						ID:       fmt.Sprintf("call_%d", len(calls)+1),
						Type:     "function",
						Function: toolFn{Name: name, Arguments: string(rawArgs)},
					})
				}
			}
			consumed := int(dec.InputOffset())
			if consumed <= 0 {
				consumed = 1
			}
			idx = start + consumed
		}
	}
	if len(calls) == 0 {
		return nil
	}
	raw, err := json.Marshal(calls)
	if err != nil {
		return nil
	}
	return raw
}

func (b *EVRBackend) GenerateChatStream(ctx context.Context, messages []Message, opts GenerateOptions, tools json.RawMessage, onChunk func(StreamChunk) error) (ChatResult, error) {
	result, err := b.generateStreamLocked(ctx, messages, opts, len(tools) == 0, onChunk)
	if err != nil {
		return ChatResult{}, err
	}
	if len(tools) > 0 && result.Content != "" {
		if tc := extractNativeToolCalls(result.Content); len(tc) > 0 {
			result.ToolCalls = tc
			result.Content = ""
			if onChunk != nil {
				if err := onChunk(StreamChunk{ToolCalls: indexToolCallsForStream(tc)}); err != nil {
					return result, err
				}
			}
			return result, nil
		}
		if onChunk != nil {
			if err := onChunk(StreamChunk{DeltaContent: result.Content}); err != nil {
				return result, err
			}
		}
	}
	return result, nil
}

func (b *EVRBackend) GenerateWithOptions(ctx context.Context, messages []Message, opts GenerateOptions) (ChatResult, error) {
	return b.generateStreamLocked(ctx, messages, opts, false, nil)
}

func (b *EVRBackend) generateStreamLocked(ctx context.Context, messages []Message, opts GenerateOptions, streamTokens bool, onChunk func(StreamChunk) error) (result ChatResult, err error) {
	b.mu.Lock()
	defer b.mu.Unlock()
	startedAt := time.Now()
	if err := b.ensureLoadedLocked(); err != nil {
		return ChatResult{}, err
	}
	snapshot, err := b.saveState()
	if err != nil {
		return ChatResult{}, err
	}
	success := false
	defer func() {
		if !success {
			if restoreErr := b.restoreState(snapshot); err == nil && restoreErr != nil {
				err = restoreErr
			}
		}
	}()

	maxTokens := opts.MaxTokens
	if maxTokens <= 0 {
		maxTokens = defaultMaxOutputTokens()
	}
	if maxTokens > maxAllowedOutTokens {
		maxTokens = maxAllowedOutTokens
	}

	tokens, promptClipped, err := b.buildPrompt(messages)
	if err != nil {
		return ChatResult{}, err
	}

	var logits []float32
	for _, token := range tokens {
		if err := ctx.Err(); err != nil {
			return ChatResult{}, err
		}
		logits, err = b.step(token)
		if err != nil {
			return ChatResult{}, err
		}
	}

	var rng *mrand.Rand
	if opts.Temperature > 0 {
		var seedBytes [8]byte
		if _, err := rand.Read(seedBytes[:]); err != nil {
			return ChatResult{}, err
		}
		rng = mrand.New(mrand.NewSource(int64(binary.LittleEndian.Uint64(seedBytes[:]))))
	}

	seen := make(map[uint32]bool)
	stops := b.stopTokens()
	output := make([]uint32, 0, maxTokens)
	completed := false
	var (
		ttftMS     float64
		firstAt    time.Time
		lastAt     time.Time
		emittedLen int
	)
	for range maxTokens {
		if err := ctx.Err(); err != nil {
			return ChatResult{}, err
		}
		// GRAMMAR-CONSTRAINED DECODING HOOK (llguidance C ABI):
		// When tools are active and a StructTag grammar is compiled for the trigger
		// delimiter "<|tool_call|>...<|/tool_call|>", apply the llguidance bitmask
		// directly to `logits` here before sampleToken() so free-text reasoning stays
		// unconstrained and tool JSON is 100% syntactically guaranteed after <|tool_call|>.
		next := sampleToken(logits, seen, opts, rng)
		if stops[next] {
			completed = true
			break
		}
		now := time.Now()
		if firstAt.IsZero() {
			firstAt = now
			ttftMS = float64(now.Sub(startedAt).Microseconds()) / 1000.0
		}
		lastAt = now
		seen[next] = true
		output = append(output, next)
		if streamTokens && onChunk != nil {
			if decodedSoFar, decErr := b.tokenizer.Decode(output); decErr == nil && len(decodedSoFar) > emittedLen {
				delta := decodedSoFar[emittedLen:]
				emittedLen = len(decodedSoFar)
				if err := onChunk(StreamChunk{DeltaContent: delta}); err != nil {
					return ChatResult{}, err
				}
			}
		}
		logits, err = b.step(next)
		if err != nil {
			return ChatResult{}, err
		}
	}
	success = true
	decoded, err := b.tokenizer.Decode(output)
	if err != nil {
		return ChatResult{}, err
	}
	var itlMS float64
	if len(output) > 1 && !firstAt.IsZero() && lastAt.After(firstAt) {
		itlMS = float64(lastAt.Sub(firstAt).Microseconds()) / 1000.0 / float64(len(output)-1)
	}
	return ChatResult{
		Content:          decoded,
		PromptTokens:     len(tokens),
		CompletionTokens: len(output),
		TTFTMS:           ttftMS,
		ITLMS:            itlMS,
		Truncated:        !completed,
		PromptClipped:    promptClipped,
	}, nil
}

// buildPrompt encodes a conversation into the fixed native token window.
//
// Content is clipped by byte length *before* the BPE merge passes (one byte is
// the cheapest possible token), so a multi-hundred-kilobyte paste cannot pin the
// model lock inside an O(merges x bytes) encode. System turns are admitted
// first, then the newest conversation turns; when the newest turn still does not
// fit, the tail of that turn is kept, matching the rule already used by
// server/adapters/evr_model_provider.py. The second result says whether
// anything was dropped so the caller can report it instead of hiding it.
func (b *EVRBackend) buildPrompt(messages []Message) ([]uint32, bool, error) {
	answerID, hasAnswer := b.tokenizer.EncodeSpecial("<|evr|>")
	endID, hasEnd := b.tokenizer.EncodeSpecial("<|eom|>")
	if !hasAnswer || !hasEnd {
		return nil, false, errors.New("tokenizer is missing structural tokens")
	}
	budget := maxPromptTokens - 1
	clipped := false
	encodeTurn := func(content, marker string) ([]uint32, error) {
		roleID, ok := b.tokenizer.EncodeSpecial(marker)
		if !ok {
			return nil, fmt.Errorf("tokenizer is missing structural token %s", marker)
		}
		if len(content) > budget {
			content = content[len(content)-budget:]
			clipped = true
		}
		body := b.tokenizer.EncodeUntrustedText(content)
		turn := make([]uint32, 0, len(body)+2)
		turn = append(turn, roleID)
		turn = append(turn, body...)
		return append(turn, endID), nil
	}
	var system []uint32
	var turns [][]uint32
	for _, message := range messages {
		marker := ""
		switch strings.ToLower(message.Role) {
		case "system", "developer":
			marker = "<|sys|>"
		case "user":
			marker = "<|usr|>"
		case "assistant":
			marker = "<|evr|>"
		case "tool":
			marker = "<|verify|>"
		default:
			return nil, false, fmt.Errorf("unsupported message role %q", message.Role)
		}
		turn, err := encodeTurn(message.Content, marker)
		if err != nil {
			return nil, false, err
		}
		if marker == "<|sys|>" {
			if len(system)+len(turn) <= budget {
				system = append(system, turn...)
			} else {
				clipped = true
			}
			continue
		}
		turns = append(turns, turn)
	}
	kept := make([][]uint32, 0, len(turns))
	used := len(system) + 1
	for i := len(turns) - 1; i >= 0; i-- {
		turn := turns[i]
		if used+len(turn) > budget {
			if i != len(turns)-1 {
				break
			}
			room := budget - used - 1
			if room < 1 {
				break
			}
			body := turn[1 : len(turn)-1]
			trimmed := make([]uint32, 0, room+2)
			trimmed = append(trimmed, turn[0])
			trimmed = append(trimmed, body[len(body)-room:]...)
			turn = append(trimmed, endID)
		}
		kept = append([][]uint32{turn}, kept...)
		used += len(turn)
	}
	if len(kept) != len(turns) {
		clipped = true
	}
	tokens := append([]uint32(nil), system...)
	for _, turn := range kept {
		tokens = append(tokens, turn...)
	}
	return append(tokens, answerID), clipped, nil
}

// stopTokens mirrors evr/chat.py: an answer ends at the end-of-message marker,
// and a verifier or role marker is never part of the reply shown to a client.
func (b *EVRBackend) stopTokens() map[uint32]bool {
	stops := make(map[uint32]bool)
	for _, marker := range []string{"<|eom|>", "<|verify|>", "<|sys|>", "<|usr|>", "<|evr|>"} {
		if id, ok := b.tokenizer.EncodeSpecial(marker); ok {
			stops[id] = true
		}
	}
	return stops
}

func (b *EVRBackend) Embed(ctx context.Context, inputs []string) (vectors [][]float32, err error) {
	b.mu.Lock()
	defer b.mu.Unlock()
	if err := b.ensureLoadedLocked(); err != nil {
		return nil, err
	}
	snapshot, err := b.saveState()
	if err != nil {
		return nil, err
	}
	defer func() {
		if restoreErr := b.restoreState(snapshot); err == nil && restoreErr != nil {
			err = restoreErr
		}
	}()
	hiddenSize := int(C.evr_hidden_size(b.handle))
	if hiddenSize <= 0 {
		return nil, errors.New("invalid native hidden size")
	}
	output := make([][]float32, len(inputs))
	for i, text := range inputs {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		if C.evr_reset(b.handle) != C.EVR_OK {
			return nil, errors.New("native state reset failed")
		}
		if len(text) > maxPromptTokens {
			// Rejected before encoding: a token costs at least one byte, so this
			// input can never fit, and the BPE passes are O(merges x bytes).
			return nil, errors.New("embedding input exceeds EVR token limit")
		}
		tokens := b.tokenizer.EncodeUntrustedText(text)
		if len(tokens) > maxPromptTokens {
			return nil, errors.New("embedding input exceeds EVR token limit")
		}
		if len(tokens) == 0 {
			userID, _ := b.tokenizer.EncodeSpecial("<|usr|>")
			tokens = append(tokens, userID)
		}
		for _, token := range tokens {
			if err := ctx.Err(); err != nil {
				return nil, err
			}
			if _, err = b.step(token); err != nil {
				return nil, err
			}
		}
		vector := make([]float32, hiddenSize)
		status := C.evr_hidden_state(
			b.handle,
			(*C.float)(unsafe.Pointer(&vector[0])),
			C.size_t(len(vector)),
		)
		if status != C.EVR_OK {
			return nil, fmt.Errorf("native hidden state failed: %d", int(status))
		}
		var norm float64
		for _, value := range vector {
			norm += float64(value * value)
		}
		if norm > 0 {
			scale := float32(1 / math.Sqrt(norm))
			for j := range vector {
				vector[j] *= scale
			}
		}
		output[i] = vector
	}
	return output, nil
}

func (b *EVRBackend) Snapshot() ([]byte, error) {
	b.mu.Lock()
	defer b.mu.Unlock()
	if err := b.ensureLoadedLocked(); err != nil {
		return nil, err
	}
	return b.saveState()
}

func (b *EVRBackend) Restore(state []byte) error {
	b.mu.Lock()
	defer b.mu.Unlock()
	if err := b.ensureLoadedLocked(); err != nil {
		return err
	}
	return b.restoreState(state)
}

func (b *EVRBackend) saveState() ([]byte, error) {
	var size C.size_t
	status := C.evr_save_state(b.handle, nil, 0, &size)
	if status != C.EVR_BUFFER_TOO_SMALL {
		return nil, fmt.Errorf("native state sizing failed: %d", int(status))
	}
	state := make([]byte, int(size))
	status = C.evr_save_state(b.handle, unsafe.Pointer(&state[0]), size, &size)
	if status != C.EVR_OK {
		return nil, fmt.Errorf("native state snapshot failed: %d", int(status))
	}
	return state, nil
}

func (b *EVRBackend) restoreState(state []byte) error {
	if len(state) == 0 {
		return errors.New("empty native state")
	}
	status := C.evr_load_state(b.handle, unsafe.Pointer(&state[0]), C.size_t(len(state)))
	if status != C.EVR_OK {
		return fmt.Errorf("native state restore failed: %d", int(status))
	}
	return nil
}

func (b *EVRBackend) step(token uint32) ([]float32, error) {
	vocabulary := int(C.evr_vocab_size(b.handle))
	logits := make([]float32, vocabulary)
	status := C.evr_step(
		b.handle,
		C.uint32_t(token),
		(*C.float)(unsafe.Pointer(&logits[0])),
		C.size_t(len(logits)),
		nil,
		nil,
	)
	if status != C.EVR_OK {
		return nil, fmt.Errorf("native inference failed: %d", int(status))
	}
	return logits, nil
}

func sampleToken(logits []float32, seen map[uint32]bool, opts GenerateOptions, rng *mrand.Rand) uint32 {
	adjusted := make([]float64, len(logits))
	penalty := opts.RepetitionPenalty
	for i, v := range logits {
		val := float64(v)
		if penalty > 1.0 && seen[uint32(i)] {
			if val > 0 {
				val /= penalty
			} else {
				val *= penalty
			}
		}
		adjusted[i] = val
	}
	if opts.Temperature <= 0 || rng == nil {
		best := 0
		for i := 1; i < len(adjusted); i++ {
			if adjusted[i] > adjusted[best] {
				best = i
			}
		}
		return uint32(best)
	}

	type candidate struct {
		id   int
		prob float64
	}
	candidates := make([]candidate, len(adjusted))
	maxVal := adjusted[0]
	for _, v := range adjusted[1:] {
		if v > maxVal {
			maxVal = v
		}
	}
	invTemp := 1.0 / opts.Temperature
	var sum float64
	for i, v := range adjusted {
		p := math.Exp((v - maxVal) * invTemp)
		candidates[i] = candidate{id: i, prob: p}
		sum += p
	}
	if sum <= 0 || math.IsNaN(sum) {
		return 0
	}
	for i := range candidates {
		candidates[i].prob /= sum
	}
	sort.Slice(candidates, func(i, j int) bool {
		return candidates[i].prob > candidates[j].prob
	})
	if opts.TopK > 0 && opts.TopK < len(candidates) {
		candidates = candidates[:opts.TopK]
	}
	if opts.TopP > 0 && opts.TopP < 1.0 {
		cum := 0.0
		cutoff := len(candidates)
		for i, c := range candidates {
			cum += c.prob
			if cum >= opts.TopP {
				cutoff = i + 1
				break
			}
		}
		candidates = candidates[:cutoff]
	}
	var filteredSum float64
	for _, c := range candidates {
		filteredSum += c.prob
	}
	r := rng.Float64() * filteredSum
	acc := 0.0
	for _, c := range candidates {
		acc += c.prob
		if r <= acc {
			return uint32(c.id)
		}
	}
	return uint32(candidates[len(candidates)-1].id)
}

var (
	_ BackendEngine   = (*EVRBackend)(nil)
	_ SamplingBackend = (*EVRBackend)(nil)
)
