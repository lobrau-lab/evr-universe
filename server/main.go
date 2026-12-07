package main

import (
	"flag"
	"log"
	"net"
	"net/http"
	"net/url"
	"os"
	"strings"
	"time"
)

func main() {
	addr := flag.String("addr", envOr("EVR_ADDR", "127.0.0.1:8080"), "loopback listen address")
	flag.Parse()
	token := os.Getenv("EVR_AUTH_TOKEN")
	if token == "" {
		log.Fatal("EVR_AUTH_TOKEN must be set")
	}
	if err := validateListenAddr(*addr); err != nil {
		log.Fatal(err)
	}
	origins, err := parseOrigins(os.Getenv("EVR_CORS_ORIGINS"))
	if err != nil {
		log.Fatal(err)
	}
	backend := BackendEngine(EchoEngine{})
	if modelPath := os.Getenv("EVR_MODEL_PATH"); modelPath != "" {
		backend, err = NewEVRBackend(modelPath)
		if err != nil {
			log.Fatalf("load EVR model: %v", err)
		}
		log.Printf("loaded EVR model from %s", modelPath)
	} else {
		log.Printf("EVR_MODEL_PATH is unset; using deterministic placeholder backend")
	}
	executor, executorErr := NewActionExecutor(os.Getenv("EVR_WORKSPACE_ROOT"))
	if executorErr != nil {
		log.Printf("action executor disabled: %v", executorErr)
	}
	server := &http.Server{
		Addr:              *addr,
		Handler:           NewRouterWithExecutor(backend, token, origins, executor),
		ReadHeaderTimeout: 5 * time.Second,
		ReadTimeout:       15 * time.Second,
		IdleTimeout:       60 * time.Second,
		MaxHeaderBytes:    1 << 20,
	}
	log.Printf("EVR server listening on %s", *addr)
	log.Fatal(server.ListenAndServe())
}

func validateListenAddr(addr string) error {
	host, _, err := net.SplitHostPort(addr)
	if err != nil {
		return err
	}
	ip := net.ParseIP(host)
	if ip == nil || !ip.IsLoopback() {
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
		parsed, err := url.Parse(origin)
		if err != nil || (parsed.Scheme != "http" && parsed.Scheme != "https") ||
			parsed.Host == "" || parsed.Path != "" || parsed.RawQuery != "" || parsed.Fragment != "" {
			return nil, &url.Error{Op: "parse CORS origin", URL: origin, Err: err}
		}
		origins = append(origins, origin)
	}
	return origins, nil
}

func envOr(key, fallback string) string {
	if value := os.Getenv(key); value != "" {
		return value
	}
	return fallback
}
