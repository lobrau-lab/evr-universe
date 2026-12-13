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
	"errors"
	"fmt"
	"math"
	mrand "math/rand"
	"os"
	"sort"
	"strconv"
	"strings"
	"sync"
	"unsafe"
)

const (
	maxPromptTokens     = 4096
	defaultOutputTokens = 256
	maxAllowedOutTokens = 2048
)

type EVRBackend struct {
	handle    *C.EVRHandle
	tokenizer *EVRTokenizer
	mu        sync.Mutex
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
	path := C.CString(modelPath)
	defer C.free(unsafe.Pointer(path))
	errorBuffer := make([]byte, 512)
	handle := C.evr_init(path, (*C.char)(unsafe.Pointer(&errorBuffer[0])), C.size_t(len(errorBuffer)))
	if handle == nil {
		message := strings.TrimRight(string(errorBuffer), "\x00")
		if message == "" {
			message = "native model initialization failed"
		}
		return nil, errors.New(message)
	}
	if int(C.evr_vocab_size(handle)) != len(tokenizer.tokens) {
		C.evr_free(handle)
		return nil, errors.New("native model and tokenizer vocabulary sizes differ")
	}
	return &EVRBackend{handle: handle, tokenizer: tokenizer}, nil
}

func (b *EVRBackend) HiddenSize() int {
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

func (b *EVRBackend) GenerateWithOptions(ctx context.Context, messages []Message, opts GenerateOptions) (result ChatResult, err error) {
	b.mu.Lock()
	defer b.mu.Unlock()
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

	tokens := make([]uint32, 0)
	for _, message := range messages {
		role := strings.ToLower(message.Role)
		marker := ""
		switch role {
		case "system", "developer":
			marker = "<|sys|>"
		case "user":
			marker = "<|usr|>"
		case "assistant":
			marker = "<|evr|>"
		case "tool":
			marker = "<|verify|>"
		default:
			return ChatResult{}, fmt.Errorf("unsupported message role %q", message.Role)
		}
		roleID, _ := b.tokenizer.EncodeSpecial(marker)
		tokens = append(tokens, roleID)
		tokens = append(tokens, b.tokenizer.EncodeUntrustedText(message.Content)...)
		endID, _ := b.tokenizer.EncodeSpecial("<|eom|>")
		tokens = append(tokens, endID)
		if len(tokens) > maxPromptTokens {
			return ChatResult{}, errors.New("prompt exceeds EVR token limit")
		}
	}
	answerID, _ := b.tokenizer.EncodeSpecial("<|evr|>")
	tokens = append(tokens, answerID)
	if len(tokens) > maxPromptTokens {
		return ChatResult{}, errors.New("prompt exceeds EVR token limit")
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
	for range maxTokens {
		if err := ctx.Err(); err != nil {
			return ChatResult{}, err
		}
		next := sampleToken(logits, seen, opts, rng)
		if stops[next] {
			completed = true
			break
		}
		seen[next] = true
		output = append(output, next)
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
	return ChatResult{Content: decoded, Truncated: !completed}, nil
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
	return b.saveState()
}

func (b *EVRBackend) Restore(state []byte) error {
	b.mu.Lock()
	defer b.mu.Unlock()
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
