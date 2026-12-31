package main

import (
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"log"
	"net"
	"net/http"
	"net/url"
	"os"
	"os/signal"
	"path/filepath"
	"strconv"
	"strings"
	"syscall"
	"time"
)

var buildGitSHA = "unknown"

func main() {
	defaultAddr, _ := resolveListenAddrFromEnv()
	addr := flag.String("addr", defaultAddr, "loopback listen address (overrides EVR_HOST / EVR_ADDR)")
	modelRoot := flag.String("model-root", envOr("EVR_MODEL_ROOT", ""), "directory to scan for native binary models (.evrbin, .gguf with --native-gguf, verified Qwen2 MLX with --native-mlx)")
	nativeGGUF := flag.Bool("native-gguf", os.Getenv("EVR_NATIVE_GGUF") == "1", "enable native in-process libllama GGUF model discovery and inference")
	nativeMLX := flag.Bool("native-mlx", os.Getenv("EVR_NATIVE_MLX") == "1", "enable opt-in native mlx-c inference for verified Qwen2ForCausalLM models")
	selfCheck := flag.Bool("self-check", false, "verify bundled ggml plugins, safe MLX runtime probe, and optional native GGUF inference then exit")
	selfCheckInfer := flag.Bool("self-check-infer", false, "during --self-check, also run one short native GGUF prompt if a compatible GGUF model is discovered")
	flag.Parse()
	if *selfCheck {
		runSelfCheck(*modelRoot, *nativeGGUF, *nativeMLX, *selfCheckInfer)
		return
	}
	if err := validateRuntimeEnvVars(); err != nil {
		log.Fatal(err)
	}
	listenAddr := normalizeListenAddr(*addr)
	token, err := loadAuthToken()
	if err != nil {
		log.Fatal(err)
	}
	if err := validateListenAddr(listenAddr); err != nil {
		log.Fatal(err)
	}
	origins, err := parseOrigins(os.Getenv("EVR_CORS_ORIGINS"))
	if err != nil {
		log.Fatal(err)
	}
	modelPath := strings.TrimSpace(os.Getenv("EVR_MODEL_PATH"))
	var registry *ProviderRegistry
	if modelPath != "" {
		backend, err := NewEVRBackend(modelPath)
		if err != nil {
			log.Fatalf("load EVR model: %v", err)
		}
		log.Printf("loaded native EVR model from %s", modelPath)
		registry = NewProviderRegistry("evr-local", backend)
	} else {
		log.Printf("EVR_MODEL_PATH unset; starting universal gateway in provider-registry mode")
		registry = NewProviderRegistry("", nil)
	}
	if budgetMB := os.Getenv("EVR_RESIDENCY_BUDGET_MB"); budgetMB != "" {
		mb, err := strconv.Atoi(strings.TrimSpace(budgetMB))
		if err != nil || mb <= 0 {
			log.Fatalf("invalid EVR_RESIDENCY_BUDGET_MB %q: must be a positive integer", budgetMB)
		}
		registry.SetResidencyBudgetMB(mb)
	}
	if heavyMB := os.Getenv("EVR_HEAVY_MODEL_MB"); heavyMB != "" {
		if mb, err := strconv.Atoi(heavyMB); err == nil && mb > 0 {
			registry.SetHeavyThresholdMB(mb)
		}
	}
	if strings.TrimSpace(*modelRoot) != "" {
		registered, warnings, err := RegisterNativeEVRModels(*modelRoot, registry)
		if err != nil {
			log.Printf("native model scan warning (%s): %v", *modelRoot, err)
		}
		for _, w := range warnings {
			log.Printf("native model scan skipped %s: %s", w.Path, w.Reason)
		}
		log.Printf("native model scan complete (%s): %d registered, %d skipped", *modelRoot, len(registered), len(warnings))
		if *nativeGGUF {
			ggmlDir, ggmlBackends := InitNativeGGMLBackend()
			if ggmlDir != "" {
				log.Printf("native GGUF ggml plugins loaded from %s: %v", ggmlDir, ggmlBackends)
			}
			ggufRegistered, ggufWarnings, ggufErr := RegisterNativeGGUFModels(*modelRoot, registry)
			if ggufErr != nil {
				log.Printf("native GGUF scan warning (%s): %v", *modelRoot, ggufErr)
			}
			for _, w := range ggufWarnings {
				log.Printf("native GGUF scan skipped %s: %s", w.Path, w.Reason)
			}
			log.Printf("native GGUF scan complete (%s): %d registered, %d skipped", *modelRoot, len(ggufRegistered), len(ggufWarnings))
		}
		if *nativeMLX {
			mlxRegistered, mlxWarnings, mlxErr := RegisterNativeMLXModels(*modelRoot, "", registry)
			if mlxErr != nil {
				log.Printf("native MLX scan warning (%s): %v", *modelRoot, mlxErr)
			}
			for _, w := range mlxWarnings {
				log.Printf("native MLX scan skipped %s: %s", w.Path, w.Reason)
			}
			log.Printf("native MLX scan complete (%s): %d registered, %d skipped", *modelRoot, len(mlxRegistered), len(mlxWarnings))
		}
	}
	if providersPath := discoverProvidersFile(); providersPath != "" {
		if err := LoadProviderConfig(providersPath, registry); err != nil {
			log.Fatal(err)
		}
		log.Printf("loaded provider registry from %s", providersPath)
	}
	if defaultModel := os.Getenv("EVR_DEFAULT_MODEL"); defaultModel != "" {
		if err := registry.SetDefault(defaultModel); err != nil {
			log.Fatal(err)
		}
	}
	executor, executorErr := NewActionExecutor(os.Getenv("EVR_WORKSPACE_ROOT"))
	if executorErr != nil {
		log.Printf("action executor disabled: %v", executorErr)
	}
	cache := NewResponseCacheFromEnv(true)
	telemetry := NewTelemetryCollectorFromEnv(true)
	if tStats := telemetry.Stats(); tStats.Enabled {
		log.Printf("telemetry collector enabled -> %s", tStats.File)
	}
	control := NewControlPlaneFromEnv()
	control.SetListenAddr(listenAddr)
	registry.SetMaxLoadedModels(control.MaxLoadedModels())
	reaperCtx, cancelReaper := context.WithCancel(context.Background())
	defer cancelReaper()
	registry.StartIdleReaper(reaperCtx, 15*time.Second, control.IdlePolicy, func(reaped []string) {
		msg := "idle-reaped resident worker(s): " + strings.Join(reaped, ", ")
		log.Printf("%s", msg)
		control.AddLog("info", "residency", msg)
	})
	handler := NewRouterWithControlPlane(registry, token, origins, executor, cache, telemetry, control)
	handler = RateLimitMiddlewareForEnv(handler)
	server := &http.Server{
		Addr:              listenAddr,
		Handler:           handler,
		ReadHeaderTimeout: 5 * time.Second,
		ReadTimeout:       60 * time.Second,
		IdleTimeout:       60 * time.Second,
		MaxHeaderBytes:    1 << 20,
	}
	stopCh := make(chan os.Signal, 1)
	signal.Notify(stopCh, syscall.SIGINT, syscall.SIGTERM)
	go func() {
		sig := <-stopCh
		log.Printf("received %s; shutting down EVR server gracefully", sig)
		cancelReaper()
		ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
		defer cancel()
		_ = server.Shutdown(ctx)
	}()
	log.Printf("EVR server listening on %s (debug=%v ctx=%d keep_alive=%s max_loaded=%d max_streams=%d max_queue=%d max_conc=%d)",
		listenAddr,
		control.DebugMode(),
		control.DefaultContextWindow(),
		control.KeepAliveString(),
		registry.MaxLoadedModels(),
		control.MaxTransferStreams(),
		control.MaxQueue(),
		control.MaxConcurrentRequests(),
	)
	if err := server.ListenAndServe(); err != nil && err != http.ErrServerClosed {
		registry.ShutdownAll()
		log.Fatal(err)
	}
	if stopped := registry.ShutdownAll(); stopped > 0 {
		log.Printf("gracefully stopped %d resident worker(s)", stopped)
	}
}

// discoverProvidersFile returns EVR_PROVIDERS_FILE if set, or auto-discovers
// the first existing providers.json from ~/.evr/providers.json,
// <exeDir>/../providers.json, or ./providers.json.
func discoverProvidersFile() string {
	if raw, ok := os.LookupEnv("EVR_PROVIDERS_FILE"); ok {
		return strings.TrimSpace(raw)
	}
	var candidates []string
	if home, err := os.UserHomeDir(); err == nil && home != "" {
		candidates = append(candidates, filepath.Join(home, ".evr", "providers.json"))
	}
	if exe, err := os.Executable(); err == nil && exe != "" {
		candidates = append(candidates, filepath.Join(filepath.Dir(exe), "..", "providers.json"))
	}
	candidates = append(candidates, "providers.json")
	for _, p := range candidates {
		if info, err := os.Stat(p); err == nil && !info.IsDir() {
			return p
		}
	}
	return ""
}

func validateListenAddr(addr string) error {
	host, _, err := net.SplitHostPort(addr)
	if err != nil {
		return err
	}
	ip := net.ParseIP(host)
	if ip == nil {
		return &net.AddrError{Err: "must use an explicit IP address", Addr: addr}
	}
	if !ip.IsLoopback() && os.Getenv("EVR_ALLOW_NON_LOOPBACK") != "1" {
		return &net.AddrError{Err: "must use an explicit loopback IP address", Addr: addr}
	}
	return nil
}

func parseOrigins(value string) ([]string, error) {
	var origins []string
	for _, origin := range strings.Split(value, ",") {
		origin = strings.TrimSpace(origin)
		if origin == "" {
			continue
		}
		canonical, err := normalizeOrigin(origin)
		if err != nil {
			return nil, &url.Error{Op: "parse CORS origin", URL: origin, Err: err}
		}
		origins = append(origins, canonical)
	}
	return origins, nil
}

func normalizeOrigin(origin string) (string, error) {
	parsed, err := url.ParseRequestURI(origin)
	if err != nil || parsed == nil || (parsed.Scheme != "http" && parsed.Scheme != "https") ||
		parsed.Host == "" || parsed.User != nil || parsed.Opaque != "" ||
		parsed.Path != "" || parsed.RawQuery != "" || parsed.Fragment != "" {
		if err == nil {
			err = &url.Error{Op: "validate origin", URL: origin, Err: os.ErrInvalid}
		}
		return "", err
	}
	if parsed.Hostname() == "" {
		return "", &url.Error{Op: "validate origin", URL: origin, Err: os.ErrInvalid}
	}
	parsed.Scheme = strings.ToLower(parsed.Scheme)
	parsed.Host = strings.ToLower(parsed.Host)
	return parsed.Scheme + "://" + parsed.Host, nil
}

func envOr(key, fallback string) string {
	if value := os.Getenv(key); value != "" {
		return value
	}
	return fallback
}

func runSelfCheck(modelRoot string, nativeGGUF bool, nativeMLX bool, runInfer bool) {
	type selfCheckReport struct {
		GGMLBackendDir   string         `json:"ggml_backend_dir"`
		GGMLBackends     []string       `json:"ggml_backends"`
		MLXProbe         MLXProbeResult `json:"mlx_probe"`
		EVRModels        []string       `json:"evr_models,omitempty"`
		EVRInferModel    string         `json:"evr_infer_model,omitempty"`
		EVRInferOK       bool           `json:"evr_infer_ok"`
		EVRInferPreview  string         `json:"evr_infer_preview,omitempty"`
		EVRInferError    string         `json:"evr_infer_error,omitempty"`
		GGUFModels       []string       `json:"gguf_models,omitempty"`
		GGUFInferModel   string         `json:"gguf_infer_model,omitempty"`
		GGUFInferOK      bool           `json:"gguf_infer_ok"`
		GGUFInferPreview string         `json:"gguf_infer_preview,omitempty"`
		GGUFInferError   string         `json:"gguf_infer_error,omitempty"`
		MLXModels        []string       `json:"mlx_models,omitempty"`
		MLXInferModel    string         `json:"mlx_infer_model,omitempty"`
		MLXInferOK       bool           `json:"mlx_infer_ok"`
		MLXInferPreview  string         `json:"mlx_infer_preview,omitempty"`
		MLXInferError    string         `json:"mlx_infer_error,omitempty"`
	}

	ggmlDir, ggmlBackends := InitNativeGGMLBackend()
	mlxProbe := ProbeMLXRuntime()

	report := selfCheckReport{
		GGMLBackendDir: ggmlDir,
		GGMLBackends:   ggmlBackends,
		MLXProbe:       mlxProbe,
	}

	registry := NewProviderRegistry("", nil)
	if strings.TrimSpace(modelRoot) != "" {
		evrReg, _, _ := RegisterNativeEVRModels(modelRoot, registry)
		for _, a := range evrReg {
			report.EVRModels = append(report.EVRModels, a.ID)
		}
		if len(evrReg) > 0 {
			evrArt := evrReg[0]
			report.EVRInferModel = evrArt.ID
			backend, err := NewEVRBackend(evrArt.Path)
			if err != nil {
				report.EVRInferError = err.Error()
			} else {
				ctx, cancel := context.WithTimeout(context.Background(), 20*time.Second)
				var content string
				var inferErr error
				if sb, ok := backend.(SamplingBackend); ok {
					res, err := sb.GenerateWithOptions(ctx, []Message{
						{Role: "user", Content: "Write a Python add function."},
					}, GenerateOptions{MaxTokens: 8, Temperature: 0})
					content, inferErr = res.Content, err
				} else {
					content, inferErr = backend.Generate(ctx, []Message{
						{Role: "user", Content: "Write a Python add function."},
					})
				}
				cancel()
				if inferErr != nil {
					report.EVRInferError = inferErr.Error()
				} else {
					report.EVRInferOK = strings.TrimSpace(content) != ""
					report.EVRInferPreview = strings.TrimSpace(content)
				}
				if u, ok := backend.(interface{ Unload() error }); ok {
					_ = u.Unload()
				}
			}
		}
		if nativeGGUF {
			ggufReg, _, _ := RegisterNativeGGUFModels(modelRoot, registry)
			for _, a := range ggufReg {
				report.GGUFModels = append(report.GGUFModels, a.ID)
			}
			if runInfer && len(ggufReg) > 0 {
				var chosen *GGUFArtifact
				for i := range ggufReg {
					if !ggufReg[i].Compatibility.Compatible {
						continue
					}
					if chosen == nil || ggufReg[i].FileBytes < chosen.FileBytes {
						chosen = &ggufReg[i]
					}
				}
				if chosen != nil {
					report.GGUFInferModel = chosen.ID
					backend, err := NewGGUFBackend(chosen.Path, *chosen)
					if err != nil {
						report.GGUFInferError = err.Error()
					} else {
						ctx, cancel := context.WithTimeout(context.Background(), 45*time.Second)
						var content string
						var inferErr error
						if sb, ok := backend.(SamplingBackend); ok {
							res, err := sb.GenerateWithOptions(ctx, []Message{
								{Role: "user", Content: "Reply with the single word OK."},
							}, GenerateOptions{MaxTokens: 8, Temperature: 0})
							content, inferErr = res.Content, err
						} else {
							content, inferErr = backend.Generate(ctx, []Message{
								{Role: "user", Content: "Reply with the single word OK."},
							})
						}
						cancel()
						if inferErr != nil {
							report.GGUFInferError = inferErr.Error()
						} else {
							report.GGUFInferOK = strings.TrimSpace(content) != ""
							report.GGUFInferPreview = strings.TrimSpace(content)
						}
						if u, ok := backend.(interface{ Unload() error }); ok {
							_ = u.Unload()
						}
					}
				}
			}
		}
		if nativeMLX {
			mlxReg, mlxWarns, _ := RegisterNativeMLXModels(modelRoot, "", registry)
			for _, a := range mlxReg {
				report.MLXModels = append(report.MLXModels, a.ID)
			}
			if runInfer && len(mlxReg) > 0 {
				chosen := mlxReg[0]
				report.MLXInferModel = chosen.ID
				if backend, ok := registry.Get(chosen.ID); ok {
					ctx, cancel := context.WithTimeout(context.Background(), 45*time.Second)
					var content string
					var inferErr error
					if sb, ok := backend.(SamplingBackend); ok {
						res, err := sb.GenerateWithOptions(ctx, []Message{
							{Role: "user", Content: "Reply with one word: hello"},
						}, GenerateOptions{MaxTokens: 8, Temperature: 0})
						content, inferErr = res.Content, err
					} else {
						content, inferErr = backend.Generate(ctx, []Message{
							{Role: "user", Content: "Reply with one word: hello"},
						})
					}
					cancel()
					if inferErr != nil {
						report.MLXInferError = inferErr.Error()
					} else {
						report.MLXInferOK = strings.TrimSpace(content) != ""
						report.MLXInferPreview = strings.TrimSpace(content)
					}
					if u, ok := backend.(interface{ Unload() error }); ok {
						_ = u.Unload()
					}
				}
			} else if runInfer && len(mlxReg) == 0 && len(mlxWarns) > 0 {
				report.MLXInferError = mlxWarns[0].Reason
			}
		}
	}

	enc := json.NewEncoder(os.Stdout)
	enc.SetIndent("", "  ")
	if err := enc.Encode(report); err != nil {
		fmt.Fprintf(os.Stderr, "self-check encode error: %v\n", err)
		os.Exit(1)
	}
}
