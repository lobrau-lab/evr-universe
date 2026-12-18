package main

import (
	"context"
	"flag"
	"log"
	"net"
	"net/http"
	"net/url"
	"os"
	"os/signal"
	"strconv"
	"strings"
	"syscall"
	"time"
)

func main() {
	addr := flag.String("addr", envOr("EVR_ADDR", "127.0.0.1:8080"), "loopback listen address")
	flag.Parse()
	token, err := loadAuthToken()
	if err != nil {
		log.Fatal(err)
	}
	if err := validateListenAddr(*addr); err != nil {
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
		if mb, err := strconv.Atoi(budgetMB); err == nil && mb > 0 {
			registry.SetResidencyBudgetMB(mb)
		}
	}
	if heavyMB := os.Getenv("EVR_HEAVY_MODEL_MB"); heavyMB != "" {
		if mb, err := strconv.Atoi(heavyMB); err == nil && mb > 0 {
			registry.SetHeavyThresholdMB(mb)
		}
	}
	if providersPath := os.Getenv("EVR_PROVIDERS_FILE"); providersPath != "" {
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
	handler := NewRouterWithTelemetry(registry, token, origins, executor, cache, telemetry)
	handler = RateLimitMiddlewareForEnv(handler)
	server := &http.Server{
		Addr:              *addr,
		Handler:           handler,
		ReadHeaderTimeout: 5 * time.Second,
		ReadTimeout:       15 * time.Second,
		IdleTimeout:       60 * time.Second,
		MaxHeaderBytes:    1 << 20,
	}
	stopCh := make(chan os.Signal, 1)
	signal.Notify(stopCh, syscall.SIGINT, syscall.SIGTERM)
	go func() {
		sig := <-stopCh
		log.Printf("received %s; shutting down EVR server gracefully", sig)
		ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
		defer cancel()
		_ = server.Shutdown(ctx)
	}()
	log.Printf("EVR server listening on %s", *addr)
	if err := server.ListenAndServe(); err != nil && err != http.ErrServerClosed {
		log.Fatal(err)
	}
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
