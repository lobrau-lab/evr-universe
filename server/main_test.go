package main

import (
	"net/http"
	"net/http/httptest"
	"testing"
)

func TestValidateListenAddrRequiresLoopbackIP(t *testing.T) {
	for _, addr := range []string{"127.0.0.1:8080", "[::1]:8080"} {
		if err := validateListenAddr(addr); err != nil {
			t.Errorf("validateListenAddr(%q) = %v", addr, err)
		}
	}
	for _, addr := range []string{":8080", "0.0.0.0:8080", "example.com:8080", "bad"} {
		if err := validateListenAddr(addr); err == nil {
			t.Errorf("validateListenAddr(%q) unexpectedly succeeded", addr)
		}
	}
}

func TestParseOriginsRejectsMalformedAndPreservesExactOrigin(t *testing.T) {
	origins, err := parseOrigins(" http://localhost:3000,https://example.test ")
	if err != nil {
		t.Fatal(err)
	}
	if len(origins) != 2 || origins[0] != "http://localhost:3000" {
		t.Fatalf("unexpected origins: %#v", origins)
	}
	if _, err := parseOrigins("https://example.test/path"); err == nil {
		t.Fatal("path-bearing CORS value unexpectedly succeeded")
	}
}

func TestCORSOriginMatchingUsesCanonicalExactHost(t *testing.T) {
	origins, err := parseOrigins("http://localhost:3000")
	if err != nil {
		t.Fatal(err)
	}
	handler := NewRouter(&EchoEngine{}, "test-secret", origins)
	req := httptest.NewRequest(http.MethodGet, "/v1/models", nil)
	req.Header.Set("Origin", "http://localhost.evil.com:3000")
	req.Header.Set("Authorization", "Bearer test-secret")
	rec := httptest.NewRecorder()
	handler.ServeHTTP(rec, req)
	if rec.Code != http.StatusForbidden {
		t.Fatalf("status = %d, want %d", rec.Code, http.StatusForbidden)
	}
}

func TestHealthIncludesGitSHAAndAuthFailsClosed(t *testing.T) {
	prev := buildGitSHA
	buildGitSHA = "23c207c-test"
	defer func() { buildGitSHA = prev }()

	handler := NewRouter(&EchoEngine{}, "test-secret-token-value-1234567890", nil)

	// /health exposes build provenance without leaking auth secrets.
	healthReq := httptest.NewRequest(http.MethodGet, "/health", nil)
	healthRec := httptest.NewRecorder()
	handler.ServeHTTP(healthRec, healthReq)
	if healthRec.Code != http.StatusOK {
		t.Fatalf("health status = %d, want 200", healthRec.Code)
	}
	if body := healthRec.Body.String(); !containsAll(body, `"status":"ok"`, `"service":"evrd"`, `"git_sha":"23c207c-test"`) {
		t.Fatalf("unexpected /health payload: %s", body)
	}

	// Missing or invalid Bearer token is rejected with 401.
	for _, hdr := range []string{"", "Bearer wrong-token"} {
		req := httptest.NewRequest(http.MethodGet, "/v1/models", nil)
		if hdr != "" {
			req.Header.Set("Authorization", hdr)
		}
		rec := httptest.NewRecorder()
		handler.ServeHTTP(rec, req)
		if rec.Code != http.StatusUnauthorized {
			t.Fatalf("Authorization=%q status=%d, want 401", hdr, rec.Code)
		}
	}
}

func containsAll(s string, subs ...string) bool {
	for _, sub := range subs {
		found := false
		for i := 0; i+len(sub) <= len(s); i++ {
			if s[i:i+len(sub)] == sub {
				found = true
				break
			}
		}
		if !found {
			return false
		}
	}
	return true
}
