package main

import (
	"os"
	"path/filepath"
	"testing"
)

const testAuthTokenA = "0123456789abcdef0123456789abcdef"
const testAuthTokenB = "fedcba9876543210fedcba9876543210"

func TestLoadAuthTokenPrefersValidatedEnvironment(t *testing.T) {
	t.Setenv("EVR_AUTH_TOKEN", testAuthTokenA)
	if got, err := loadAuthToken(); err != nil || got != testAuthTokenA {
		t.Fatalf("loadAuthToken() = %q, %v", got, err)
	}
}

func TestLoadAuthTokenFallsBackToOwnerOnlyFile(t *testing.T) {
	home := t.TempDir()
	t.Setenv("HOME", home)
	t.Setenv("EVR_AUTH_TOKEN", "")
	directory := filepath.Join(home, ".evr")
	if err := os.Mkdir(directory, 0700); err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(directory, "auth_token")
	if err := os.WriteFile(path, []byte(testAuthTokenB+"\n"), 0600); err != nil {
		t.Fatal(err)
	}
	if got, err := loadAuthToken(); err != nil || got != testAuthTokenB {
		t.Fatalf("loadAuthToken() = %q, %v", got, err)
	}
}

func TestLoadAuthTokenRejectsWeakFilePermissionsAndSymlinks(t *testing.T) {
	home := t.TempDir()
	t.Setenv("HOME", home)
	t.Setenv("EVR_AUTH_TOKEN", "")
	directory := filepath.Join(home, ".evr")
	if err := os.Mkdir(directory, 0700); err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(directory, "auth_token")
	if err := os.WriteFile(path, []byte(testAuthTokenB), 0644); err != nil {
		t.Fatal(err)
	}
	if _, err := loadAuthToken(); err == nil {
		t.Fatal("group-readable token unexpectedly accepted")
	}
	if err := os.Chmod(path, 0600); err != nil {
		t.Fatal(err)
	}
	target := filepath.Join(home, "token")
	if err := os.Rename(path, target); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink(target, path); err != nil {
		t.Fatal(err)
	}
	if _, err := loadAuthToken(); err == nil {
		t.Fatal("symlinked token unexpectedly accepted")
	}
}

func TestLoadAuthTokenRejectsInsecureDirectoryPermissions(t *testing.T) {
	home := t.TempDir()
	t.Setenv("HOME", home)
	t.Setenv("EVR_AUTH_TOKEN", "")
	directory := filepath.Join(home, ".evr")
	if err := os.Mkdir(directory, 0750); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(directory, "auth_token"), []byte(testAuthTokenB), 0600); err != nil {
		t.Fatal(err)
	}
	if _, err := loadAuthToken(); err == nil {
		t.Fatal("group-accessible .evr directory unexpectedly accepted")
	}
}
