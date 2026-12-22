package main

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"log"
	"os"
	"path/filepath"
	"strings"
)

// NativeMLXQwen2Backend wraps NativeQwen2Runtime behind evrd's standard
// StreamingBackend, ToolBackend, SamplingBackend, and BackendEngine seams.
// Exposure is strictly opt-in via EVR_NATIVE_MLX=1 / --native-mlx and limited
// to verified Qwen2ForCausalLM models; unsupported MLX architectures remain on
// mlx_provider.py fallback.
type NativeMLXQwen2Backend struct {
	runtime *NativeQwen2Runtime
	cand    MLXCandidate
	compat  ModelCompatibility
}

// NativeMLXCapabilities reports accurate capabilities for verified Qwen2ForCausalLM
// native mlx-c backends.
func NativeMLXCapabilities() BackendCapabilities {
	return BackendCapabilities{
		TextStreaming:            true,
		ToolCallStreaming:        false,
		ToolCallMode:             "buffered_until_finish",
		SingleFileNative:         false,
		SplitGGUFNative:          false,
		MultimodalNative:         false,
		MMProjNative:             false,
		CancellationBeforeDecode: true,
		CancellationDuringDecode: true,
		UnloadReload:             true,
		NativeBackend:            "mlx-c",
		FallbackBackend:          "mlx_provider.py",
	}
}

// NewNativeMLXQwen2Backend constructs a verified, opt-in native mlx-c Qwen2
// backend. It fails closed if the architecture is not Qwen2ForCausalLM or if
// the tokenizer golden-vector gate does not pass.
func NewNativeMLXQwen2Backend(
	cand MLXCandidate,
	vectorsPath string,
	contract Qwen2TokenizerContract,
	registry *ProviderRegistry,
	deviceMode Qwen2DeviceMode,
) (*NativeMLXQwen2Backend, error) {
	if cand.Config.PrimaryArch != "Qwen2ForCausalLM" || cand.Config.HasMultimodal {
		return nil, NewNonFallbackError(fmt.Errorf(
			"native MLX backend only supports text-only Qwen2ForCausalLM (got arch=%q multimodal=%v); use mlx_provider.py",
			cand.Config.PrimaryArch, cand.Config.HasMultimodal,
		))
	}
	tok, err := LoadQwen2Tokenizer(cand.Dir)
	if err != nil {
		return nil, NewNonFallbackError(fmt.Errorf("load native Qwen2 tokenizer: %w", err))
	}
	tokCompat := VerifyQwen2Tokenizer(tok, vectorsPath)
	if err := CheckMLXNativeGenerationGate(tok, tokCompat, contract); err != nil {
		return nil, NewNonFallbackError(fmt.Errorf("native Qwen2 tokenizer gate failed: %w", err))
	}

	ctxLen := int(cand.Config.ContextLength)
	if ctxLen <= 0 || ctxLen > 4096 {
		ctxLen = 4096
	}
	rt := NewNativeQwen2Runtime(NativeQwen2RuntimeConfig{
		ModelID:         cand.ID,
		ModelDir:        cand.Dir,
		ModelHash:       cand.Tokenizer.TokenizerHash,
		ContextLength:   ctxLen,
		EstimatedMemMB:  cand.EstimatedMemoryMB,
		DeviceMode:      deviceMode,
		Tokenizer:       tok,
		TokenizerCompat: tokCompat,
		Contract:        contract,
		Registry:        registry,
	})
	return &NativeMLXQwen2Backend{
		runtime: rt,
		cand:    cand,
		compat: ModelCompatibility{
			Compatible:        true,
			Unsupported:       false,
			FallbackAvailable: true,
			Reason:            "verified native mlx-c Qwen2ForCausalLM (opt-in EVR_NATIVE_MLX=1)",
			TemplateState:     "verified",
		},
	}, nil
}

func (b *NativeMLXQwen2Backend) Capabilities() BackendCapabilities {
	return NativeMLXCapabilities()
}

func (b *NativeMLXQwen2Backend) Compatibility() ModelCompatibility {
	return b.compat
}

func (b *NativeMLXQwen2Backend) MemoryMB() int {
	return b.cand.EstimatedMemoryMB
}

func (b *NativeMLXQwen2Backend) IsLoaded() bool {
	return b.runtime.IsLoaded()
}

func (b *NativeMLXQwen2Backend) Unload() error {
	return b.runtime.Unload()
}

func (b *NativeMLXQwen2Backend) Reload(ctx context.Context) error {
	return b.runtime.Reload(ctx)
}

func convertToQwen2Messages(messages []Message) []Qwen2ChatMessage {
	out := make([]Qwen2ChatMessage, 0, len(messages))
	for _, m := range messages {
		role := strings.TrimSpace(m.Role)
		if role == "" {
			role = "user"
		}
		out = append(out, Qwen2ChatMessage{
			Role:    role,
			Content: m.Content,
		})
	}
	return out
}

func convertToolsRaw(tools json.RawMessage) []json.RawMessage {
	if len(tools) == 0 || string(tools) == "null" {
		return nil
	}
	var arr []json.RawMessage
	if err := json.Unmarshal(tools, &arr); err != nil {
		return nil
	}
	return arr
}

func toQwen2Sampling(opts GenerateOptions) Qwen2SamplingOptions {
	s := DefaultQwen2SamplingOptions()
	if opts.Temperature > 0 {
		s.Temperature = opts.Temperature
	}
	if opts.TopK > 0 {
		s.TopK = opts.TopK
	}
	if opts.TopP > 0 && opts.TopP <= 1.0 {
		s.TopP = opts.TopP
	}
	return s
}

func (b *NativeMLXQwen2Backend) Generate(ctx context.Context, messages []Message) (string, error) {
	res, err := b.GenerateWithOptions(ctx, messages, GenerateOptions{
		MaxTokens:   256,
		Temperature: 0,
	})
	return res.Content, err
}

func (b *NativeMLXQwen2Backend) GenerateWithOptions(ctx context.Context, messages []Message, opts GenerateOptions) (ChatResult, error) {
	return b.GenerateChat(ctx, messages, opts, nil)
}

func (b *NativeMLXQwen2Backend) GenerateChat(ctx context.Context, messages []Message, opts GenerateOptions, tools json.RawMessage) (ChatResult, error) {
	res, err := b.runtime.GenerateNative(ctx, NativeGenerateRequest{
		Messages:  convertToQwen2Messages(messages),
		Tools:     convertToolsRaw(tools),
		MaxTokens: opts.MaxTokens,
		Sampling:  toQwen2Sampling(opts),
	}, nil)
	if err != nil {
		return ChatResult{}, err
	}
	out := ChatResult{
		Content:          res.Text,
		PromptTokens:     res.Usage.InputTokens,
		CompletionTokens: res.Usage.OutputTokens,
		TTFTMS:           res.Telemetry.TTFTMS,
		ITLMS:            res.Telemetry.ITLMS,
		Truncated:        res.FinishReason == "length",
	}
	if len(tools) > 0 && out.Content != "" {
		if tc := extractMLXToolCalls(out.Content); len(tc) > 0 {
			out.ToolCalls = tc
			out.Content = ""
		}
	}
	return out, nil
}

func (b *NativeMLXQwen2Backend) GenerateChatStream(
	ctx context.Context,
	messages []Message,
	opts GenerateOptions,
	tools json.RawMessage,
	onChunk func(StreamChunk) error,
) (ChatResult, error) {
	if len(messages) == 0 {
		return ChatResult{}, NewNonFallbackError(errors.New("messages must not be empty"))
	}
	streamDirectly := len(tools) == 0 && onChunk != nil
	var cb func(NativeGenerateChunk) error
	if streamDirectly {
		cb = func(ch NativeGenerateChunk) error {
			return onChunk(StreamChunk{
				Role:         ch.Role,
				DeltaContent: ch.Text,
				Done:         ch.Done,
				FinishReason: ch.FinishReason,
			})
		}
	}
	res, err := b.runtime.GenerateNative(ctx, NativeGenerateRequest{
		Messages:  convertToQwen2Messages(messages),
		Tools:     convertToolsRaw(tools),
		MaxTokens: opts.MaxTokens,
		Sampling:  toQwen2Sampling(opts),
	}, cb)
	if err != nil {
		return ChatResult{}, err
	}
	out := ChatResult{
		Content:          res.Text,
		PromptTokens:     res.Usage.InputTokens,
		CompletionTokens: res.Usage.OutputTokens,
		TTFTMS:           res.Telemetry.TTFTMS,
		ITLMS:            res.Telemetry.ITLMS,
		Truncated:        res.FinishReason == "length",
	}
	if !streamDirectly && onChunk != nil {
		finish := res.FinishReason
		if len(tools) > 0 && out.Content != "" {
			if tc := extractMLXToolCalls(out.Content); len(tc) > 0 {
				out.ToolCalls = tc
				out.Content = ""
				if err := onChunk(StreamChunk{
					Role:         "assistant",
					ToolCalls:    indexToolCallsForStream(tc),
					Done:         true,
					FinishReason: "tool_calls",
				}); err != nil {
					return out, err
				}
				return out, nil
			}
		}
		if out.Content != "" {
			if err := onChunk(StreamChunk{
				Role:         "assistant",
				DeltaContent: out.Content,
				Done:         true,
				FinishReason: finish,
			}); err != nil {
				return out, err
			}
		}
	}
	return out, nil
}

func extractMLXToolCalls(text string) json.RawMessage {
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
	const openTag = "<tool_call>"
	const closeTag = "</tool_call>"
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
		var obj map[string]any
		if json.Unmarshal([]byte(strings.TrimSpace(text[bodyStart:bodyStart+end])), &obj) == nil {
			name, _ := obj["name"].(string)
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
		pos = bodyStart + end + len(closeTag)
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

func (b *NativeMLXQwen2Backend) Embed(_ context.Context, _ []string) ([][]float32, error) {
	return nil, NewNonFallbackError(errors.New("native MLX Qwen2 chat backend does not support embeddings"))
}

func (b *NativeMLXQwen2Backend) Snapshot() ([]byte, error) {
	return json.Marshal(map[string]any{
		"model_id":  b.cand.ID,
		"model_dir": b.cand.Dir,
		"loaded":    b.IsLoaded(),
		"memory_mb": b.cand.EstimatedMemoryMB,
	})
}

func (b *NativeMLXQwen2Backend) Restore(state []byte) error {
	var parsed map[string]any
	return json.Unmarshal(state, &parsed)
}

// RegisterNativeMLXModels scans root for verified Qwen2ForCausalLM MLX models
// ONLY when explicitly invoked (EVR_NATIVE_MLX=1 / --native-mlx). Unsupported
// MLX architectures are skipped with structured warnings pointing to mlx_provider.py.
func RegisterNativeMLXModels(root string, vectorsPath string, registry *ProviderRegistry) ([]MLXCandidate, []ScanWarning, error) {
	probe := ProbeMLXRuntime()
	if !probe.LibraryLoaded || !probe.MinimalOpPassed {
		return nil, []ScanWarning{{
			Path:   root,
			Reason: fmt.Sprintf("libmlxc probe unavailable (%s); all MLX models remain on mlx_provider.py", probe.Error),
		}}, nil
	}
	cands, warnings, err := ScanMLXModelRoot(root, &probe)
	if err != nil {
		return nil, warnings, err
	}
	if vectorsPath == "" {
		// Check bundled EVR.app/Contents/Resources/ first, then repo-relative paths.
		var searchPaths []string
		if exe, exeErr := os.Executable(); exeErr == nil {
			searchPaths = append(searchPaths, filepath.Clean(filepath.Join(filepath.Dir(exe), "..", "Resources", "qwen2_tokenizer_golden_v1.json")))
		}
		searchPaths = append(searchPaths,
			filepath.Join("testdata", "qwen2_tokenizer_golden_v1.json"),
			filepath.Join("server", "testdata", "qwen2_tokenizer_golden_v1.json"),
		)
		for _, p := range searchPaths {
			if _, stErr := os.Stat(p); stErr == nil {
				vectorsPath = p
				break
			}
		}
	}
	contract := DefaultEvrQwenTokenizerContract()

	var registered []MLXCandidate
	for _, cand := range cands {
		if cand.Config.PrimaryArch != "Qwen2ForCausalLM" || cand.Config.HasMultimodal {
			warnings = append(warnings, ScanWarning{
				Path:   cand.Dir,
				Reason: fmt.Sprintf("unsupported MLX architecture %q (multimodal=%v); remains on mlx_provider.py fallback", cand.Config.PrimaryArch, cand.Config.HasMultimodal),
			})
			continue
		}
		backend, bErr := NewNativeMLXQwen2Backend(cand, vectorsPath, contract, registry, Qwen2DeviceAuto)
		if bErr != nil {
			warnings = append(warnings, ScanWarning{
				Path:   cand.Dir,
				Reason: fmt.Sprintf("native MLX skipped (%v); remains on mlx_provider.py fallback", bErr),
			})
			continue
		}
		if err := registry.Register(cand.ID, "mlx-native", backend); err != nil {
			warnings = append(warnings, ScanWarning{
				Path:   cand.Dir,
				Reason: fmt.Sprintf("register skipped: %v", err),
			})
			continue
		}
		log.Printf("registered opt-in native MLX Qwen2 model %s (%d MB est., %s) from %s",
			cand.ID, cand.EstimatedMemoryMB, cand.Tokenizer.TokenizerHash[:19], cand.Dir)
		registered = append(registered, cand)
	}
	return registered, warnings, nil
}
