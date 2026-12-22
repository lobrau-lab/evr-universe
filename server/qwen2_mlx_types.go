package main

// Qwen2DeviceMode selects the execution device for native mlx-c Qwen2 forward passes.
type Qwen2DeviceMode int

const (
	// Qwen2DeviceAuto uses Metal GPU when available, falling back to CPU.
	Qwen2DeviceAuto Qwen2DeviceMode = iota
	// Qwen2DeviceGPU requires Metal GPU and fails if unavailable.
	Qwen2DeviceGPU
	// Qwen2DeviceCPU forces CPU execution (used in headless/sandboxed CI tests).
	Qwen2DeviceCPU
)

// Qwen2ForwardTrace captures intermediate and final activations from a native
// mlx-c Qwen2ForCausalLM forward pass for exact parity comparison against the
// Python reference forward pass.
type Qwen2ForwardTrace struct {
	TokenIDs             []int     `json:"token_ids"`
	Offset               int       `json:"offset"`
	DeviceUsed           string    `json:"device_used"`
	KVCacheLen           int       `json:"kv_cache_len"`
	EmbeddingLastToken   []float32 `json:"embedding_last_token,omitempty"`
	Layer0LastToken      []float32 `json:"layer0_last_token,omitempty"`
	FinalHiddenLastToken []float32 `json:"final_hidden_last_token,omitempty"`
	LogitsLastToken      []float32 `json:"logits_last_token,omitempty"`
	NextTokenID          int       `json:"next_token_id"`
	Top5TokenIDs         []int     `json:"top5_token_ids"`
	Top5Logits           []float32 `json:"top5_logits"`
}
