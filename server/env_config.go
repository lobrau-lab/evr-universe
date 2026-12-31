package main

import (
	"fmt"
	"net"
	"os"
	"strconv"
	"strings"
	"time"
)

const (
	defaultListenAddr = "127.0.0.1:8080"
	defaultListenPort = "8080"
	defaultMaxQueue   = 512
)

// parseEnvBool parses common truthy/falsy env values.
// Returns (value, ok).
func parseEnvBool(raw string) (bool, bool) {
	switch strings.ToLower(strings.TrimSpace(raw)) {
	case "1", "true", "yes", "on", "debug", "trace":
		return true, true
	case "0", "false", "no", "off":
		return false, true
	default:
		return false, false
	}
}

// debugModeFromEnv inspects EVR_DEBUG.
// Returns (enabled, logLevelOverride, isSet).
func debugModeFromEnv() (bool, string, bool) {
	raw, ok := os.LookupEnv("EVR_DEBUG")
	if !ok || strings.TrimSpace(raw) == "" {
		return false, "", false
	}
	trimmed := strings.ToLower(strings.TrimSpace(raw))
	if trimmed == "trace" {
		return true, "trace", true
	}
	enabled, valid := parseEnvBool(trimmed)
	if !valid {
		return false, "", false
	}
	if enabled {
		return true, "debug", true
	}
	return false, "", true
}

func isDebugEnvEnabled() bool {
	enabled, _, set := debugModeFromEnv()
	return set && enabled
}

// normalizeListenAddr accepts Ollama-style EVR_HOST / EVR_ADDR values:
//   - "127.0.0.1:8080" -> "127.0.0.1:8080"
//   - optional http/https scheme prefix stripped
//   - "127.0.0.1" -> "127.0.0.1:8080"
//   - "localhost" / "localhost:9000" -> "127.0.0.1:8080" / "127.0.0.1:9000"
//   - ":9090" -> "127.0.0.1:9090"
//   - "::1" -> "[::1]:8080"
func normalizeListenAddr(raw string) string {
	s := strings.TrimSpace(raw)
	if s == "" {
		return defaultListenAddr
	}
	low := strings.ToLower(s)
	if strings.HasPrefix(low, "http://") {
		s = s[len("http://"):]
	} else if strings.HasPrefix(low, "https://") {
		s = s[len("https://"):]
	}
	s = strings.TrimRight(s, "/")
	if slash := strings.IndexByte(s, '/'); slash >= 0 {
		s = s[:slash]
	}
	s = strings.TrimSpace(s)
	if s == "" {
		return defaultListenAddr
	}
	if strings.HasPrefix(s, ":") && net.ParseIP(s) == nil {
		return "127.0.0.1" + s
	}
	if host, port, err := net.SplitHostPort(s); err == nil {
		if strings.EqualFold(host, "localhost") || host == "" {
			host = "127.0.0.1"
		}
		if port == "" {
			port = defaultListenPort
		}
		return net.JoinHostPort(host, port)
	}
	// Bare host or IP without port.
	host := strings.Trim(s, "[]")
	if strings.EqualFold(host, "localhost") {
		host = "127.0.0.1"
	}
	return net.JoinHostPort(host, defaultListenPort)
}

// resolveListenAddrFromEnv returns the configured listen address from EVR_HOST
// (preferred) or EVR_ADDR, plus whether either env var was explicitly set.
func resolveListenAddrFromEnv() (string, bool) {
	if raw := strings.TrimSpace(os.Getenv("EVR_HOST")); raw != "" {
		return normalizeListenAddr(raw), true
	}
	if raw := strings.TrimSpace(os.Getenv("EVR_ADDR")); raw != "" {
		return normalizeListenAddr(raw), true
	}
	return defaultListenAddr, false
}

// parseContextLengthEnv reads EVR_CONTEXT_LENGTH (or alias EVR_NUM_CTX).
func parseContextLengthEnv() (int, bool, error) {
	raw := strings.TrimSpace(os.Getenv("EVR_CONTEXT_LENGTH"))
	name := "EVR_CONTEXT_LENGTH"
	if raw == "" {
		raw = strings.TrimSpace(os.Getenv("EVR_NUM_CTX"))
		name = "EVR_NUM_CTX"
	}
	if raw == "" {
		return 0, false, nil
	}
	val, err := strconv.Atoi(raw)
	if err != nil || val <= 0 {
		return 0, true, fmt.Errorf("invalid %s %q: must be a positive integer", name, raw)
	}
	return val, true, nil
}

// parseKeepAlive parses Ollama-compatible keep-alive strings:
//   - "-1", "forever", "never", "inf", "infinite" -> unloadOnIdle=false, timeoutSec=0, canonical="-1"
//   - "0", "0s", "0m" -> unloadOnIdle=true, timeoutSec=0, canonical="0s" (immediate idle unload)
//   - "5m", "30m", "1h30m", "90s", or bare integer seconds "300" -> unloadOnIdle=true, timeoutSec=N
func parseKeepAlive(raw string) (unloadOnIdle bool, timeoutSec int, canonical string, err error) {
	s := strings.ToLower(strings.TrimSpace(raw))
	if s == "" {
		return true, 300, "5m", nil
	}
	switch s {
	case "-1", "forever", "never", "inf", "infinite":
		return false, 0, "-1", nil
	case "0", "0s", "0m", "0h":
		return true, 0, "0s", nil
	}
	if secs, convErr := strconv.Atoi(s); convErr == nil {
		if secs < 0 {
			return false, 0, "-1", nil
		}
		if secs == 0 {
			return true, 0, "0s", nil
		}
		return true, secs, (time.Duration(secs) * time.Second).String(), nil
	}
	d, parseErr := time.ParseDuration(s)
	if parseErr != nil {
		return false, 0, "", fmt.Errorf("invalid keep_alive %q: expected duration (e.g. 5m, 30m, 0, -1)", raw)
	}
	if d < 0 {
		return false, 0, "-1", nil
	}
	secs := int(d.Seconds())
	if secs == 0 {
		return true, 0, "0s", nil
	}
	return true, secs, d.String(), nil
}

func parseKeepAliveEnv() (unloadOnIdle bool, timeoutSec int, canonical string, isSet bool, err error) {
	raw, ok := os.LookupEnv("EVR_KEEP_ALIVE")
	if !ok || strings.TrimSpace(raw) == "" {
		return false, 0, "", false, nil
	}
	unload, secs, canon, parseErr := parseKeepAlive(raw)
	if parseErr != nil {
		return false, 0, "", true, fmt.Errorf("invalid EVR_KEEP_ALIVE %q: %w", raw, parseErr)
	}
	return unload, secs, canon, true, nil
}

func parseNonNegativeIntEnv(name string) (int, bool, error) {
	raw, ok := os.LookupEnv(name)
	if !ok || strings.TrimSpace(raw) == "" {
		return 0, false, nil
	}
	val, err := strconv.Atoi(strings.TrimSpace(raw))
	if err != nil || val < 0 {
		return 0, true, fmt.Errorf("invalid %s %q: must be a non-negative integer", name, raw)
	}
	return val, true, nil
}

func parseMaxLoadedModelsEnv() (int, bool, error) {
	return parseNonNegativeIntEnv("EVR_MAX_LOADED_MODELS")
}

func parseMaxTransferStreamsEnv() (int, bool, error) {
	return parseNonNegativeIntEnv("EVR_MAX_TRANSFER_STREAMS")
}

func parseMaxQueueEnv() (int, bool, error) {
	return parseNonNegativeIntEnv("EVR_MAX_QUEUE")
}

func parseMaxConcurrentRequestsEnv() (int, bool, error) {
	return parseNonNegativeIntEnv("EVR_MAX_CONCURRENT_REQUESTS")
}

// validateRuntimeEnvVars validates all EVR_* runtime adjustment environment
// variables at server startup so typos or invalid values fail fast.
func validateRuntimeEnvVars() error {
	if raw, ok := os.LookupEnv("EVR_DEBUG"); ok && strings.TrimSpace(raw) != "" {
		if _, _, set := debugModeFromEnv(); !set {
			return fmt.Errorf("invalid EVR_DEBUG %q: expected 1/0/true/false/debug/trace", raw)
		}
	}
	if _, _, err := parseContextLengthEnv(); err != nil {
		return err
	}
	if _, _, _, _, err := parseKeepAliveEnv(); err != nil {
		return err
	}
	if _, _, err := parseMaxLoadedModelsEnv(); err != nil {
		return err
	}
	if _, _, err := parseMaxTransferStreamsEnv(); err != nil {
		return err
	}
	if _, _, err := parseMaxQueueEnv(); err != nil {
		return err
	}
	if _, _, err := parseMaxConcurrentRequestsEnv(); err != nil {
		return err
	}
	return nil
}
