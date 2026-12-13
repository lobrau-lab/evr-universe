package main

import (
	"net"
	"net/http"
	"os"
	"strconv"
	"sync"
	"time"
)

// RateLimiter implements per-IP rate limiting for the HTTP server.
// It uses a simple token bucket algorithm with sliding window counters.
type RateLimiter struct {
	mu       sync.Mutex
	requests map[string][]time.Time
	limit    int
	window   time.Duration
}

// NewRateLimiter creates a rate limiter with:
// - limit: max requests per window
// - window: time window size (e.g., 1*time.Minute)
func NewRateLimiter(limit int, window time.Duration) *RateLimiter {
	return &RateLimiter{
		requests: make(map[string][]time.Time),
		limit:    limit,
		window:   window,
	}
}

// GetClientIP extracts the client IP from the request.
func (rl *RateLimiter) GetClientIP(r *http.Request) string {
	// Check X-Forwarded-For first (for reverse proxy setups)
	forwarded := r.Header.Get("X-Forwarded-For")
	if forwarded != "" {
		parts := splitAndTrim(forwarded, ",")
		if len(parts) > 0 {
			return parts[0]
		}
	}
	// Check X-Real-IP (common alternative)
	realIP := r.Header.Get("X-Real-IP")
	if realIP != "" {
		return realIP
	}
	// Fall back to RemoteAddr
	ip := r.RemoteAddr
	if colonIdx := lastChar(ip, ':'); colonIdx != -1 {
		ip = ip[:colonIdx]
	}
	return ip
}

// splitAndTrim splits a comma-separated string and trims whitespace.
func splitAndTrim(s string, sep string) []string {
	var parts []string
	current := ""
	for _, c := range s {
		if string(c) == sep {
			if current != "" {
				parts = append(parts, trimSpace(current))
				current = ""
			}
		} else {
			current += string(c)
		}
	}
	if current != "" {
		parts = append(parts, trimSpace(current))
	}
	return parts
}

// trimSpace trims ASCII spaces and tabs (no Unicode trimming).
func trimSpace(s string) string {
	start := 0
	for start < len(s) && (s[start] == ' ' || s[start] == '\t') {
		start++
	}
	end := len(s)
	for end > start && (s[end-1] == ' ' || s[end-1] == '\t') {
		end--
	}
	return s[start:end]
}

// lastChar returns the index of the last occurrence of c, or -1.
func lastChar(s string, c byte) int {
	for i := len(s) - 1; i >= 0; i-- {
		if s[i] == c {
			return i
		}
	}
	return -1
}

// Limit checks if the client has exceeded their rate limit.
func (rl *RateLimiter) Limit(w http.ResponseWriter, r *http.Request) error {
	ip := rl.GetClientIP(r)
	if ip == "" {
		return nil // Skip limiting for anonymous requests
	}
	// Use a fixed bucket for localhost to avoid false positives in local dev
	if net.ParseIP(ip) != nil && net.ParseIP(ip).IsLoopback() {
		return nil
	}

	rl.mu.Lock()
	defer rl.mu.Unlock()

	now := time.Now()
	windowStart := now.Add(-rl.window)

	// Filter out expired entries
	var recent []time.Time
	for _, t := range rl.requests[ip] {
		if t.After(windowStart) {
			recent = append(recent, t)
		}
	}

	if len(recent) >= rl.limit {
		return &RateLimitError{IP: ip, Limit: rl.limit, Window: rl.window}
	}

	// Add current request
	recent = append(recent, now)
	rl.requests[ip] = recent
	return nil
}

// RateLimitError indicates a rate limit violation.
type RateLimitError struct {
	IP     string
	Limit  int
	Window time.Duration
}

func (e *RateLimitError) Error() string {
	return "rate limit exceeded: " + strconv.Itoa(e.Limit) + " requests per " + e.Window.String()
}

// WithRateLimit wraps an http.Handler with rate limiting.
func WithRateLimit(limitPerMinute int) func(http.Handler) http.Handler {
	limiter := NewRateLimiter(limitPerMinute, time.Minute)
	return func(next http.Handler) http.Handler {
		return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			if err := limiter.Limit(w, r); err != nil {
				w.Header().Set("Retry-After", "60")
				writeError(w, http.StatusTooManyRequests, err.Error(), "rate_limit_exceeded")
				return
			}
			next.ServeHTTP(w, r)
		})
	}
}

// RateLimitMiddlewareForEnv creates a rate limiter configured from environment.
// EVR_RATE_LIMIT=<requests_per_minute> (default: 100)
func RateLimitMiddlewareForEnv(next http.Handler) http.Handler {
	limit := 100 // default
	if env := os.Getenv("EVR_RATE_LIMIT"); env != "" {
		if n, err := strconv.Atoi(env); err == nil && n > 0 {
			limit = n
		}
	}
	return WithRateLimit(limit)(next)
}
