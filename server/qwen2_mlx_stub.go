//go:build !darwin || !cgo || !evr

package main

import "errors"

var errQwen2MLXUnavailable = errors.New("native Qwen2 mlx-c runtime requires macOS with CGO_ENABLED=1 -tags evr")

// Qwen2MLXModel is a stub when built without CGO/-tags evr.
type Qwen2MLXModel struct {
	Manifest   *Qwen2SafetensorsManifest
	DeviceUsed string
}

// Qwen2KVCache is a stub when built without CGO/-tags evr.
type Qwen2KVCache struct{}

func LoadQwen2MLXModel(modelDir string, expectedTokenizerHash string, deviceMode Qwen2DeviceMode) (*Qwen2MLXModel, error) {
	return nil, errQwen2MLXUnavailable
}

func (m *Qwen2MLXModel) Close() error { return nil }

func (m *Qwen2MLXModel) NewKVCache(capacity int) (*Qwen2KVCache, error) {
	return nil, errQwen2MLXUnavailable
}

func (c *Qwen2KVCache) Len() int     { return 0 }
func (c *Qwen2KVCache) Reset() error { return errQwen2MLXUnavailable }
func (c *Qwen2KVCache) Close() error { return nil }

func (m *Qwen2MLXModel) ForwardEmbedding(tokenIDs []int) ([]float32, error) {
	return nil, errQwen2MLXUnavailable
}

func (m *Qwen2MLXModel) ForwardOneLayer(tokenIDs []int, layerIdx int, kv *Qwen2KVCache, offset int) ([]float32, error) {
	return nil, errQwen2MLXUnavailable
}

func (m *Qwen2MLXModel) ForwardFull(tokenIDs []int, kv *Qwen2KVCache, offset int, captureIntermediates bool) (*Qwen2ForwardTrace, error) {
	return nil, errQwen2MLXUnavailable
}
