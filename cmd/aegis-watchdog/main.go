package main

import (
	"context"
	"flag"
	"fmt"
	"os"
	"os/signal"
	"path/filepath"
	"syscall"
	"time"

	"evr-universe/aegis"
)

func main() {
	home, _ := os.UserHomeDir()
	defaultSock := filepath.Join(home, ".evr", "aegis.sock")
	defaultState := filepath.Join(home, ".evr", "aegis-watchdog")

	sockPath := flag.String("sock", defaultSock, "Unix domain socket path for aegis-watchdog")
	stateDir := flag.String("state-dir", defaultState, "Independent state directory for rollback snapshots")
	flag.Parse()

	srv, err := aegis.NewWatchdogServer(*sockPath, *stateDir)
	if err != nil {
		fmt.Fprintf(os.Stderr, "aegis-watchdog init error: %v\n", err)
		os.Exit(1)
	}
	if err := srv.Start(); err != nil {
		fmt.Fprintf(os.Stderr, "aegis-watchdog start error: %v\n", err)
		os.Exit(1)
	}
	fmt.Printf("aegis-watchdog listening on %s (state=%s)\n", *sockPath, *stateDir)

	sigCh := make(chan os.Signal, 1)
	signal.Notify(sigCh, syscall.SIGINT, syscall.SIGTERM)
	<-sigCh

	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	_ = srv.Close(ctx)
}
