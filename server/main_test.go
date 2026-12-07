package main

import "testing"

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
