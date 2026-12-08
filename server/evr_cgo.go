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
	"errors"
	"fmt"
	"math"
	"strings"
	"sync"
	"unsafe"
)

const (
	maxPromptTokens = 4096
	maxOutputTokens = 64
	embeddingSize   = 16
)

type EVRBackend struct {
	handle    *C.EVRHandle
	tokenizer *EVRTokenizer
	mu        sync.Mutex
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

func (b *EVRBackend) Generate(ctx context.Context, messages []Message) (response string, err error) {
	b.mu.Lock()
	defer b.mu.Unlock()
	snapshot, err := b.saveState()
	if err != nil {
		return "", err
	}
	success := false
	defer func() {
		if !success {
			if restoreErr := b.restoreState(snapshot); err == nil && restoreErr != nil {
				err = restoreErr
			}
		}
	}()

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
			return "", fmt.Errorf("unsupported message role %q", message.Role)
		}
		roleID, _ := b.tokenizer.EncodeSpecial(marker)
		tokens = append(tokens, roleID)
		tokens = append(tokens, b.tokenizer.EncodeUntrustedText(message.Content)...)
		endID, _ := b.tokenizer.EncodeSpecial("<|eom|>")
		tokens = append(tokens, endID)
		if len(tokens) > maxPromptTokens {
			return "", errors.New("prompt exceeds EVR token limit")
		}
	}
	answerID, _ := b.tokenizer.EncodeSpecial("<|evr|>")
	endID, _ := b.tokenizer.EncodeSpecial("<|eom|>")
	tokens = append(tokens, answerID)
	if len(tokens) > maxPromptTokens {
		return "", errors.New("prompt exceeds EVR token limit")
	}

	var logits []float32
	for _, token := range tokens {
		if err := ctx.Err(); err != nil {
			return "", err
		}
		logits, err = b.step(token)
		if err != nil {
			return "", err
		}
	}
	output := make([]uint32, 0, maxOutputTokens)
	for range maxOutputTokens {
		if err := ctx.Err(); err != nil {
			return "", err
		}
		next := argmax(logits)
		if next == endID {
			break
		}
		output = append(output, next)
		logits, err = b.step(next)
		if err != nil {
			return "", err
		}
	}
	success = true
	decoded, err := b.tokenizer.Decode(output)
	if err != nil {
		return "", err
	}
	return decoded, nil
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
		var logits []float32
		for _, token := range tokens {
			if err := ctx.Err(); err != nil {
				return nil, err
			}
			logits, err = b.step(token)
			if err != nil {
				return nil, err
			}
		}
		vector := append([]float32(nil), logits[:embeddingSize]...)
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

func argmax(values []float32) uint32 {
	best := 0
	for i := 1; i < len(values); i++ {
		if values[i] > values[best] {
			best = i
		}
	}
	return uint32(best)
}

var _ BackendEngine = (*EVRBackend)(nil)
