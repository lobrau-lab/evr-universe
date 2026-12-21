//go:build darwin && cgo && evr

package main

/*
#cgo CFLAGS: -I/opt/homebrew/include
#cgo LDFLAGS: -L/opt/homebrew/lib -lllama -lggml -lggml-base -Wl,-rpath,/opt/homebrew/lib
#include <stdlib.h>
#include <stdint.h>
#include <stdbool.h>
#include <string.h>
#include <stdio.h>
#include "llama.h"
#include "ggml-backend.h"

static void evr_llama_quiet_log(enum ggml_log_level level, const char * text, void * user_data) {
	(void)user_data;
	if (level == GGML_LOG_LEVEL_ERROR) {
		fputs(text, stderr);
	}
}

typedef struct {
	struct llama_model *     model;
	struct llama_context *   ctx;
	const struct llama_vocab * vocab;
	struct llama_batch_ext * batch;
	uint32_t                 n_ctx;
	uint32_t                 n_batch;
} evr_llama_handle;

static void evr_llama_global_init(const char * backend_dir) {
	llama_log_set(evr_llama_quiet_log, NULL);
	if (backend_dir != NULL && backend_dir[0] != '\0') {
		ggml_backend_load_all_from_path(backend_dir);
	}
	llama_backend_init();
}

static size_t evr_ggml_backend_count(void) {
	return ggml_backend_reg_count();
}

static const char * evr_ggml_backend_name(size_t idx) {
	ggml_backend_reg_t reg = ggml_backend_reg_get(idx);
	if (!reg) {
		return "";
	}
	const char * name = ggml_backend_reg_name(reg);
	return name ? name : "";
}

static evr_llama_handle * evr_llama_load(const char * path, uint32_t n_ctx, int32_t n_gpu_layers, char * errbuf, size_t errcap) {
	struct llama_model_params mparams = llama_model_default_params();
	mparams.n_gpu_layers = n_gpu_layers; // -1 offloads all layers to Metal on Apple Silicon
	mparams.check_tensors = false;

	struct llama_model * model = llama_model_load_from_file(path, mparams);
	if (!model) {
		snprintf(errbuf, errcap, "llama_model_load_from_file failed for %s", path);
		return NULL;
	}

	int32_t train_ctx = llama_model_n_ctx_train(model);
	if (n_ctx == 0) {
		n_ctx = 4096;
	}
	if (train_ctx > 0 && n_ctx > (uint32_t)train_ctx) {
		n_ctx = (uint32_t)train_ctx;
	}
	uint32_t n_batch = n_ctx < 512 ? n_ctx : 512;

	struct llama_context_params cparams = llama_context_default_params();
	cparams.n_ctx = n_ctx;
	cparams.n_batch = n_batch;
	cparams.n_ubatch = n_batch;
	cparams.n_seq_max = 1;
	cparams.offload_kqv = true;
	cparams.op_offload = true;
	cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_AUTO;
	cparams.no_perf = true;

	struct llama_context * ctx = llama_init_from_model(model, cparams);
	if (!ctx) {
		llama_model_free(model);
		snprintf(errbuf, errcap, "llama_init_from_model failed (n_ctx=%u)", n_ctx);
		return NULL;
	}

	struct llama_batch_ext * batch = llama_batch_ext_init(ctx);
	if (!batch) {
		llama_free(ctx);
		llama_model_free(model);
		snprintf(errbuf, errcap, "llama_batch_ext_init failed");
		return NULL;
	}

	evr_llama_handle * h = (evr_llama_handle *)calloc(1, sizeof(evr_llama_handle));
	if (!h) {
		llama_batch_ext_free(batch);
		llama_free(ctx);
		llama_model_free(model);
		snprintf(errbuf, errcap, "out of memory allocating evr_llama_handle");
		return NULL;
	}
	h->model = model;
	h->ctx = ctx;
	h->vocab = llama_model_get_vocab(model);
	h->batch = batch;
	h->n_ctx = llama_n_ctx(ctx);
	h->n_batch = n_batch;
	return h;
}

static void evr_llama_free(evr_llama_handle * h) {
	if (!h) {
		return;
	}
	if (h->batch) {
		llama_batch_ext_free(h->batch);
	}
	if (h->ctx) {
		llama_free(h->ctx);
	}
	if (h->model) {
		llama_model_free(h->model);
	}
	free(h);
}

static int32_t evr_llama_apply_chat_template(
	evr_llama_handle * h,
	const char ** roles,
	const char ** contents,
	size_t n_msg,
	char * out_buf,
	int32_t out_cap
) {
	if (!h || !h->model || n_msg == 0) {
		return -1;
	}
	const char * tmpl = llama_model_chat_template(h->model, NULL);
	if (!tmpl || tmpl[0] == '\0') {
		return -2; // missing chat template
	}
	struct llama_chat_message * msgs = (struct llama_chat_message *)calloc(n_msg, sizeof(struct llama_chat_message));
	if (!msgs) {
		return -1;
	}
	for (size_t i = 0; i < n_msg; i++) {
		msgs[i].role = roles[i];
		msgs[i].content = contents[i];
	}
	int32_t n = llama_chat_apply_template(tmpl, msgs, n_msg, true, out_buf, out_cap);
	free(msgs);
	if (n < 0) {
		return -1; // unsupported chat template
	}
	return n;
}

static struct llama_sampler * evr_llama_sampler_create(
	evr_llama_handle * h,
	float temperature,
	int32_t top_k,
	float top_p,
	float repeat_penalty,
	uint32_t seed
) {
	struct llama_sampler_chain_params sparams = llama_sampler_chain_default_params();
	struct llama_sampler * chain = llama_sampler_chain_init(sparams);
	if (!chain) {
		return NULL;
	}
	if (repeat_penalty > 1.0001f && h && h->vocab) {
		int32_t n_vocab = llama_vocab_n_tokens(h->vocab);
		llama_sampler_chain_add(chain, llama_sampler_init_penalties(n_vocab, 64, repeat_penalty, 0.0f, 0.0f));
	}
	if (temperature <= 0.0f) {
		llama_sampler_chain_add(chain, llama_sampler_init_greedy());
		return chain;
	}
	if (top_k > 0) {
		llama_sampler_chain_add(chain, llama_sampler_init_top_k(top_k));
	}
	if (top_p > 0.0f && top_p < 1.0f) {
		llama_sampler_chain_add(chain, llama_sampler_init_top_p(top_p, 1));
	}
	llama_sampler_chain_add(chain, llama_sampler_init_temp(temperature));
	llama_sampler_chain_add(chain, llama_sampler_init_dist(seed));
	return chain;
}

static int evr_llama_prefill(
	evr_llama_handle * h,
	const char * prompt,
	int32_t prompt_len,
	int32_t max_output_tokens,
	int32_t * out_prompt_tokens,
	bool * out_clipped,
	char * errbuf,
	size_t errcap
) {
	if (!h || !h->ctx || !h->vocab || !h->batch) {
		snprintf(errbuf, errcap, "native GGUF handle is not loaded");
		return -1;
	}
	llama_memory_clear(llama_get_memory(h->ctx), true);

	int32_t n_req = llama_tokenize(h->vocab, prompt, prompt_len, NULL, 0, true, true);
	if (n_req == INT32_MIN) {
		snprintf(errbuf, errcap, "prompt tokenization overflow");
		return -1;
	}
	int32_t n_tokens = n_req < 0 ? -n_req : n_req;
	if (n_tokens <= 0) {
		snprintf(errbuf, errcap, "prompt tokenized to zero tokens");
		return -1;
	}
	llama_token * tokens = (llama_token *)malloc((size_t)n_tokens * sizeof(llama_token));
	if (!tokens) {
		snprintf(errbuf, errcap, "out of memory allocating %d prompt tokens", n_tokens);
		return -1;
	}
	int32_t actual = llama_tokenize(h->vocab, prompt, prompt_len, tokens, n_tokens, true, true);
	if (actual <= 0) {
		free(tokens);
		snprintf(errbuf, errcap, "llama_tokenize failed (%d)", actual);
		return -1;
	}

	int32_t max_prompt = (int32_t)h->n_ctx - max_output_tokens - 1;
	if (max_prompt < 16) {
		max_prompt = (int32_t)h->n_ctx / 2;
		if (max_prompt < 1) {
			max_prompt = 1;
		}
	}
	int32_t start = 0;
	if (actual > max_prompt) {
		start = actual - max_prompt;
		*out_clipped = true;
	} else {
		*out_clipped = false;
	}
	int32_t feed_len = actual - start;

	int32_t chunk_cap = (int32_t)h->n_batch;
	if (chunk_cap < 1) {
		chunk_cap = 1;
	}
	for (int32_t offset = 0; offset < feed_len; offset += chunk_cap) {
		int32_t count = feed_len - offset;
		if (count > chunk_cap) {
			count = chunk_cap;
		}
		llama_batch_ext_clear(h->batch);
		for (int32_t i = 0; i < count; i++) {
			int32_t idx = llama_batch_ext_add_token(h->batch, 0, tokens[start + offset + i]);
			if (idx < 0) {
				free(tokens);
				snprintf(errbuf, errcap, "llama_batch_ext_add_token failed (%d)", idx);
				return -1;
			}
			llama_pos pos = (llama_pos)(offset + i);
			llama_batch_ext_set_pos(h->batch, idx, &pos);
			bool want_logits = (offset + i == feed_len - 1);
			llama_batch_ext_set_output_logits(h->batch, idx, want_logits);
		}
		int32_t rc = llama_process(h->ctx, LLAMA_PROCESS_TYPE_DECODE, h->batch);
		if (rc != 0) {
			free(tokens);
			snprintf(errbuf, errcap, "llama_process prefill failed (%d)", rc);
			return -1;
		}
	}

	free(tokens);
	*out_prompt_tokens = feed_len;
	return 0;
}

static int evr_llama_sample_and_step(
	evr_llama_handle * h,
	struct llama_sampler * smpl,
	int32_t pos,
	bool advance_decode,
	char * piece_buf,
	int32_t piece_cap,
	int32_t * out_piece_len,
	bool * out_is_eog,
	char * errbuf,
	size_t errcap
) {
	if (!h || !h->ctx || !h->vocab || !h->batch || !smpl) {
		snprintf(errbuf, errcap, "native GGUF handle or sampler is nil");
		return -1;
	}
	llama_token tok = llama_sampler_sample(smpl, h->ctx, -1);
	if (llama_vocab_is_eog(h->vocab, tok)) {
		*out_is_eog = true;
		*out_piece_len = 0;
		return 0;
	}
	*out_is_eog = false;

	int32_t n = llama_token_to_piece(h->vocab, tok, piece_buf, piece_cap, 0, false);
	if (n < 0) {
		*out_piece_len = 0;
	} else if (n > piece_cap) {
		*out_piece_len = piece_cap;
	} else {
		*out_piece_len = n;
	}

	if (advance_decode) {
		if ((uint32_t)pos >= h->n_ctx) {
			*out_is_eog = true;
			return 0;
		}
		llama_batch_ext_clear(h->batch);
		int32_t idx = llama_batch_ext_add_token(h->batch, 0, tok);
		if (idx < 0) {
			snprintf(errbuf, errcap, "llama_batch_ext_add_token step failed (%d)", idx);
			return -1;
		}
		llama_pos lpos = (llama_pos)pos;
		llama_batch_ext_set_pos(h->batch, idx, &lpos);
		llama_batch_ext_set_output_logits(h->batch, idx, true);
		int32_t rc = llama_process(h->ctx, LLAMA_PROCESS_TYPE_DECODE, h->batch);
		if (rc != 0) {
			snprintf(errbuf, errcap, "llama_process step failed (%d)", rc);
			return -1;
		}
	}
	return 0;
}
*/
import "C"

import (
	"context"
	"crypto/rand"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"time"
	"unsafe"
)

var (
	llamaGlobalInitOnce  sync.Once
	activeGGMLBackendDir string
	loadedGGMLBackends   []string
)

func dirHasGGMLPlugins(dir string) bool {
	matches, err := filepath.Glob(filepath.Join(dir, "libggml-*.so"))
	return err == nil && len(matches) > 0
}

// resolveGGMLBackendDir returns the directory containing bundled ggml backend
// plugins (.so) when running from EVR.app/Contents/MacOS/evrd or when
// EVR_GGML_BACKEND_DIR is explicitly set.
func resolveGGMLBackendDir() string {
	if envDir := strings.TrimSpace(os.Getenv("EVR_GGML_BACKEND_DIR")); envDir != "" {
		return filepath.Clean(envDir)
	}
	exe, err := os.Executable()
	if err != nil || strings.TrimSpace(exe) == "" {
		return ""
	}
	if resolved, err := filepath.EvalSymlinks(exe); err == nil && resolved != "" {
		exe = resolved
	}
	frameworksDir := filepath.Clean(filepath.Join(filepath.Dir(exe), "..", "Frameworks"))
	if dirHasGGMLPlugins(frameworksDir) {
		return frameworksDir
	}
	return ""
}

// InitNativeGGMLBackend initializes libggml/libllama once, loading dynamic
// ggml backend plugins from EVR.app/Contents/Frameworks/ when running bundled.
func InitNativeGGMLBackend() (string, []string) {
	llamaGlobalInitOnce.Do(func() {
		activeGGMLBackendDir = resolveGGMLBackendDir()
		var cDir *C.char
		if activeGGMLBackendDir != "" {
			cDir = C.CString(activeGGMLBackendDir)
			defer C.free(unsafe.Pointer(cDir))
		}
		C.evr_llama_global_init(cDir)
		n := int(C.evr_ggml_backend_count())
		names := make([]string, 0, n)
		for i := 0; i < n; i++ {
			name := C.GoString(C.evr_ggml_backend_name(C.size_t(i)))
			if name != "" {
				names = append(names, name)
			}
		}
		loadedGGMLBackends = names
	})
	out := make([]string, len(loadedGGMLBackends))
	copy(out, loadedGGMLBackends)
	return activeGGMLBackendDir, out
}

// GGUFBackend is a native in-process libllama Metal inference backend that
// implements StreamingBackend, ToolBackend, SamplingBackend, and BackendEngine.
// Routing, authentication, UMA admission, fallback, and telemetry remain owned by evrd.
type GGUFBackend struct {
	modelPath string
	artifact  GGUFArtifact
	nCtx      uint32
	handle    *C.evr_llama_handle
	mu        sync.Mutex

	registry *ProviderRegistry
	specID   string
	memoryMB int
}

func defaultGGUFContextSize(hdr GGUFHeader) uint32 {
	ctxSize := uint32(ggufDefaultCtxLen)
	if raw := strings.TrimSpace(os.Getenv("EVR_GGUF_CTX_SIZE")); raw != "" {
		if parsed, err := strconv.Atoi(raw); err == nil && parsed >= 256 && parsed <= 32768 {
			ctxSize = uint32(parsed)
		}
	}
	if hdr.ContextLength > 0 && uint64(ctxSize) > hdr.ContextLength {
		ctxSize = uint32(hdr.ContextLength)
	}
	return ctxSize
}

// NewGGUFBackend constructs a lazy-loaded native GGUF backend for a validated
// GGUFArtifact. The actual Metal weight load happens on first inference or an
// explicit Load(ctx) call after UMA admission succeeds.
func NewGGUFBackend(modelPath string, artifact GGUFArtifact) (BackendEngine, error) {
	if strings.ContainsRune(modelPath, '\x00') {
		return nil, NewNonFallbackError(errors.New("model path contains a NUL byte"))
	}
	if artifact.Path == "" {
		validated, err := ValidateGGUF(modelPath)
		if err != nil {
			return nil, NewNonFallbackError(fmt.Errorf("validate GGUF %s: %w", modelPath, err))
		}
		artifact = validated
	}
	nCtx := defaultGGUFContextSize(artifact.Header)
	mem := EstimateGGUFMemoryMB(artifact.FileBytes, artifact.Header, int(nCtx))
	artifact.Memory = mem
	artifact.EstimatedMemoryMB = mem.TotalMB
	return &GGUFBackend{
		modelPath: modelPath,
		artifact:  artifact,
		nCtx:      nCtx,
		memoryMB:  mem.TotalMB,
	}, nil
}

// BindRegistry connects this native GGUF backend to evrd's UMA residency manager.
func (b *GGUFBackend) BindRegistry(r *ProviderRegistry, id string, memoryMB int) {
	b.mu.Lock()
	defer b.mu.Unlock()
	b.registry = r
	b.specID = id
	if memoryMB > 0 {
		b.memoryMB = memoryMB
	}
}

// MemoryMB reports the estimated total UMA footprint (weights + KV + runtime + safety margin).
func (b *GGUFBackend) MemoryMB() int {
	b.mu.Lock()
	defer b.mu.Unlock()
	return b.memoryMB
}

// MemoryEstimate returns the detailed UMA memory breakdown for this GGUF model.
func (b *GGUFBackend) MemoryEstimate() GGUFMemoryEstimate {
	b.mu.Lock()
	defer b.mu.Unlock()
	return b.artifact.Memory
}

// Artifact returns the validated GGUF artifact metadata and SHA-256 hash.
func (b *GGUFBackend) Artifact() GGUFArtifact {
	b.mu.Lock()
	defer b.mu.Unlock()
	return b.artifact
}

// Capabilities reports explicit native GGUF capabilities for /v1/models and inspection.
func (b *GGUFBackend) Capabilities() BackendCapabilities {
	return NativeGGUFCapabilities()
}

// Compatibility reports the honest native compatibility status for this GGUF model.
func (b *GGUFBackend) Compatibility() ModelCompatibility {
	b.mu.Lock()
	defer b.mu.Unlock()
	return b.artifact.Compatibility
}

// IsLoaded reports whether the native libllama Metal model/context handle is resident.
func (b *GGUFBackend) IsLoaded() bool {
	b.mu.Lock()
	defer b.mu.Unlock()
	return b.handle != nil
}

// Load explicitly admits the model against the UMA residency budget and loads
// its weights onto Metal.
func (b *GGUFBackend) Load(ctx context.Context) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	b.mu.Lock()
	defer b.mu.Unlock()
	return b.ensureLoadedLocked(ctx)
}

// Unload frees the native libllama context and model weights and releases its UMA slot.
func (b *GGUFBackend) Unload() error {
	b.mu.Lock()
	defer b.mu.Unlock()
	if b.handle != nil {
		C.evr_llama_free(b.handle)
		b.handle = nil
	}
	if b.registry != nil && b.specID != "" {
		b.registry.releaseResident(b.specID)
	}
	return nil
}

// Reload unloads and re-admits/reloads the native GGUF model cleanly.
func (b *GGUFBackend) Reload(ctx context.Context) error {
	if err := b.Unload(); err != nil {
		return err
	}
	return b.Load(ctx)
}

func (b *GGUFBackend) stopIfIdle() bool {
	if !b.mu.TryLock() {
		return false
	}
	defer b.mu.Unlock()
	if b.handle != nil {
		C.evr_llama_free(b.handle)
		b.handle = nil
	}
	return true
}

func (b *GGUFBackend) ensureLoadedLocked(ctx context.Context) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	if b.handle != nil {
		if b.registry != nil && b.specID != "" {
			b.registry.touchResident(b.specID)
		}
		return nil
	}
	if b.registry != nil && b.specID != "" {
		if err := b.registry.AdmitResident(b.specID, b.memoryMB, b.stopIfIdle); err != nil {
			return err
		}
	}

	InitNativeGGMLBackend()

	cPath := C.CString(b.modelPath)
	defer C.free(unsafe.Pointer(cPath))
	errBuf := make([]byte, 512)
	handle := C.evr_llama_load(
		cPath,
		C.uint32_t(b.nCtx),
		C.int32_t(-1), // offload all layers to Metal
		(*C.char)(unsafe.Pointer(&errBuf[0])),
		C.size_t(len(errBuf)),
	)
	if handle == nil {
		if b.registry != nil && b.specID != "" {
			b.registry.releaseResident(b.specID)
		}
		msg := strings.TrimRight(string(errBuf), "\x00")
		if msg == "" {
			msg = "native GGUF model initialization failed"
		}
		return errors.New(msg)
	}
	b.handle = handle
	return nil
}

func (b *GGUFBackend) formatPromptLocked(messages []Message) (string, error) {
	modelID := b.specID
	if modelID == "" {
		modelID = b.artifact.ID
	}
	prompt, state, err := FormatGGUFChatPrompt(modelID, messages, func(msgs []Message) (string, string, error) {
		cRoles := make([]*C.char, len(msgs))
		cContents := make([]*C.char, len(msgs))
		totalChars := 0
		for i, m := range msgs {
			role := strings.TrimSpace(m.Role)
			if role == "" {
				role = "user"
			}
			cRoles[i] = C.CString(role)
			cContents[i] = C.CString(m.Content)
			totalChars += len(role) + len(m.Content) + 32
		}
		defer func() {
			for i := range cRoles {
				C.free(unsafe.Pointer(cRoles[i]))
				C.free(unsafe.Pointer(cContents[i]))
			}
		}()

		bufSize := totalChars*2 + 512
		if bufSize < 1024 {
			bufSize = 1024
		}
		buf := make([]byte, bufSize)
		n := C.evr_llama_apply_chat_template(
			b.handle,
			(**C.char)(unsafe.Pointer(&cRoles[0])),
			(**C.char)(unsafe.Pointer(&cContents[0])),
			C.size_t(len(msgs)),
			(*C.char)(unsafe.Pointer(&buf[0])),
			C.int32_t(len(buf)),
		)
		if n > C.int32_t(len(buf)) {
			buf = make([]byte, int(n)+16)
			n = C.evr_llama_apply_chat_template(
				b.handle,
				(**C.char)(unsafe.Pointer(&cRoles[0])),
				(**C.char)(unsafe.Pointer(&cContents[0])),
				C.size_t(len(msgs)),
				(*C.char)(unsafe.Pointer(&buf[0])),
				C.int32_t(len(buf)),
			)
		}
		if n == -2 {
			return "", "missing", errors.New("missing chat template")
		}
		if n < 0 {
			return "", "unsupported", errors.New("unsupported chat template")
		}
		if n == 0 || int(n) > len(buf) {
			return "", "unsupported", errors.New("empty chat template output")
		}
		return string(buf[:int(n)]), "supported", nil
	}, func(w ChatMLFallbackWarning) {
		b.artifact.Compatibility = ModelCompatibility{
			Compatible:        false,
			Unsupported:       true,
			FallbackAvailable: true,
			Reason:            w.Reason,
			TemplateState:     w.TemplateState,
			DevFallbackOnly:   true,
		}
	})
	if err != nil {
		if state == "missing" || state == "unsupported" {
			b.artifact.Compatibility = ModelCompatibility{
				Compatible:        false,
				Unsupported:       true,
				FallbackAvailable: true,
				Reason:            state + " chat template",
				TemplateState:     state,
			}
		}
		return "", err
	}
	return prompt, nil
}

var ggufStopDelimiters = []string{
	"<|im_end|>",
	"<|im_start|>",
	"<end_of_turn>",
	"<|eot_id|>",
}

func stripGGUFDelimiter(text string) (string, bool) {
	for _, d := range ggufStopDelimiters {
		if idx := strings.Index(text, d); idx >= 0 {
			return text[:idx], true
		}
	}
	return text, false
}

func randomGGUFSeed() uint32 {
	var b [4]byte
	if _, err := rand.Read(b[:]); err != nil {
		return uint32(time.Now().UnixNano())
	}
	return binary.LittleEndian.Uint32(b[:])
}

func (b *GGUFBackend) Generate(ctx context.Context, messages []Message) (string, error) {
	res, err := b.GenerateWithOptions(ctx, messages, GenerateOptions{
		MaxTokens:         defaultMaxOutputTokens(),
		Temperature:       0,
		RepetitionPenalty: 1.0,
	})
	return res.Content, err
}

func (b *GGUFBackend) GenerateWithOptions(ctx context.Context, messages []Message, opts GenerateOptions) (ChatResult, error) {
	return b.generateStream(ctx, messages, opts, false, nil)
}

func (b *GGUFBackend) GenerateChat(ctx context.Context, messages []Message, opts GenerateOptions, tools json.RawMessage) (ChatResult, error) {
	res, err := b.generateStream(ctx, messages, opts, false, nil)
	if err != nil {
		return ChatResult{}, err
	}
	if len(tools) > 0 && res.Content != "" {
		if tc := extractNativeToolCalls(res.Content); len(tc) > 0 {
			res.ToolCalls = tc
			res.Content = ""
		}
	}
	return res, nil
}

// GenerateChatStream performs synchronous, zero-goroutine-per-token Metal
// inference via libllama, emitting structured StreamChunks and recording real
// TTFT, ITL, token counts, and finish reason.
func (b *GGUFBackend) GenerateChatStream(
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
	res, err := b.generateStream(ctx, messages, opts, streamDirectly, onChunk)
	if err != nil {
		return ChatResult{}, err
	}
	finishReason := "stop"
	if res.Truncated {
		finishReason = "length"
	}
	if len(tools) > 0 && res.Content != "" {
		if tc := extractNativeToolCalls(res.Content); len(tc) > 0 {
			res.ToolCalls = tc
			res.Content = ""
			finishReason = "tool_calls"
			if onChunk != nil {
				if err := onChunk(StreamChunk{
					Role:         "assistant",
					ToolCalls:    indexToolCallsForStream(tc),
					Done:         true,
					FinishReason: finishReason,
				}); err != nil {
					return res, err
				}
			}
			return res, nil
		}
		if onChunk != nil {
			if err := onChunk(StreamChunk{
				Role:         "assistant",
				DeltaContent: res.Content,
				Done:         true,
				FinishReason: finishReason,
			}); err != nil {
				return res, err
			}
		}
		return res, nil
	}
	if streamDirectly && onChunk != nil {
		if err := onChunk(StreamChunk{
			Role:         "assistant",
			Done:         true,
			FinishReason: finishReason,
		}); err != nil {
			return res, err
		}
	}
	return res, nil
}

func (b *GGUFBackend) generateStream(
	ctx context.Context,
	messages []Message,
	opts GenerateOptions,
	streamTokens bool,
	onChunk func(StreamChunk) error,
) (ChatResult, error) {
	if len(messages) == 0 {
		return ChatResult{}, NewNonFallbackError(errors.New("messages must not be empty"))
	}
	if err := ctx.Err(); err != nil {
		return ChatResult{}, err
	}

	b.mu.Lock()
	defer b.mu.Unlock()

	startedAt := time.Now()
	if err := b.ensureLoadedLocked(ctx); err != nil {
		return ChatResult{}, err
	}

	maxTokens := opts.MaxTokens
	if maxTokens <= 0 {
		maxTokens = defaultMaxOutputTokens()
	}
	if maxTokens > maxAllowedOutTokens {
		maxTokens = maxAllowedOutTokens
	}

	prompt, err := b.formatPromptLocked(messages)
	if err != nil {
		return ChatResult{}, err
	}
	if strings.TrimSpace(prompt) == "" {
		return ChatResult{}, NewNonFallbackError(errors.New("formatted prompt is empty"))
	}

	cPrompt := C.CString(prompt)
	defer C.free(unsafe.Pointer(cPrompt))
	errBuf := make([]byte, 512)
	var cPromptTokens C.int32_t
	var cClipped C.bool
	rc := C.evr_llama_prefill(
		b.handle,
		cPrompt,
		C.int32_t(len(prompt)),
		C.int32_t(maxTokens),
		&cPromptTokens,
		&cClipped,
		(*C.char)(unsafe.Pointer(&errBuf[0])),
		C.size_t(len(errBuf)),
	)
	if rc != 0 {
		msg := strings.TrimRight(string(errBuf), "\x00")
		if msg == "" {
			msg = "native GGUF prefill failed"
		}
		return ChatResult{}, errors.New(msg)
	}

	temp := float32(opts.Temperature)
	if temp < 0 {
		temp = 0
	}
	topK := int32(opts.TopK)
	topP := float32(opts.TopP)
	repPen := float32(opts.RepetitionPenalty)
	if repPen <= 0 {
		repPen = 1.0
	}
	smpl := C.evr_llama_sampler_create(
		b.handle,
		C.float(temp),
		C.int32_t(topK),
		C.float(topP),
		C.float(repPen),
		C.uint32_t(randomGGUFSeed()),
	)
	if smpl == nil {
		return ChatResult{}, errors.New("failed to initialize native GGUF sampler chain")
	}
	defer C.llama_sampler_free(smpl)

	pieceBuf := make([]byte, 256)
	var out strings.Builder
	promptTokens := int(cPromptTokens)
	completionTokens := 0
	truncated := false
	var firstTokenAt time.Time
	var lastTokenAt time.Time

	for step := 0; step < maxTokens; step++ {
		if err := ctx.Err(); err != nil {
			return ChatResult{
				Content:          out.String(),
				PromptTokens:     promptTokens,
				CompletionTokens: completionTokens,
				PromptClipped:    bool(cClipped),
			}, err
		}
		advance := step+1 < maxTokens
		var pieceLen C.int32_t
		var isEOG C.bool
		stepRC := C.evr_llama_sample_and_step(
			b.handle,
			smpl,
			C.int32_t(promptTokens+step),
			C.bool(advance),
			(*C.char)(unsafe.Pointer(&pieceBuf[0])),
			C.int32_t(len(pieceBuf)),
			&pieceLen,
			&isEOG,
			(*C.char)(unsafe.Pointer(&errBuf[0])),
			C.size_t(len(errBuf)),
		)
		if stepRC != 0 {
			msg := strings.TrimRight(string(errBuf), "\x00")
			if msg == "" {
				msg = "native GGUF decode step failed"
			}
			return ChatResult{}, errors.New(msg)
		}
		if bool(isEOG) {
			break
		}

		now := time.Now()
		if firstTokenAt.IsZero() {
			firstTokenAt = now
		}
		lastTokenAt = now
		completionTokens++

		if pieceLen > 0 {
			piece := string(pieceBuf[:int(pieceLen)])
			cleaned, hitStop := stripGGUFDelimiter(piece)
			if cleaned != "" {
				out.WriteString(cleaned)
				if streamTokens && onChunk != nil {
					if err := onChunk(StreamChunk{
						Role:         "assistant",
						DeltaContent: cleaned,
					}); err != nil {
						return ChatResult{}, err
					}
				}
			}
			if hitStop {
				break
			}
		}

		if step == maxTokens-1 {
			truncated = true
		}
	}

	var ttftMS float64
	var itlMS float64
	if !firstTokenAt.IsZero() {
		ttftMS = float64(firstTokenAt.Sub(startedAt).Microseconds()) / 1000.0
		if completionTokens > 1 {
			itlMS = float64(lastTokenAt.Sub(firstTokenAt).Microseconds()) / 1000.0 / float64(completionTokens-1)
		}
	}

	return ChatResult{
		Content:          out.String(),
		PromptTokens:     promptTokens,
		CompletionTokens: completionTokens,
		TTFTMS:           ttftMS,
		ITLMS:            itlMS,
		Truncated:        truncated,
		PromptClipped:    bool(cClipped),
	}, nil
}

func (b *GGUFBackend) Embed(_ context.Context, _ []string) ([][]float32, error) {
	return nil, NewNonFallbackError(errors.New("native GGUF chat backend does not support embeddings"))
}

func (b *GGUFBackend) Snapshot() ([]byte, error) {
	b.mu.Lock()
	defer b.mu.Unlock()
	return json.Marshal(map[string]any{
		"model_id":   b.specID,
		"model_path": b.modelPath,
		"sha256":     b.artifact.SHA256,
		"loaded":     b.handle != nil,
		"memory_mb":  b.memoryMB,
		"n_ctx":      b.nCtx,
	})
}

func (b *GGUFBackend) Restore(state []byte) error {
	var parsed map[string]any
	return json.Unmarshal(state, &parsed)
}
