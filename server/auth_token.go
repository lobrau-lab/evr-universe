package main

import (
	"errors"
	"io"
	"os"
	"path/filepath"
	"strings"
	"syscall"
)

const maxAuthTokenFileBytes = 1024

func loadAuthToken() (string, error) {
	if token := os.Getenv("EVR_AUTH_TOKEN"); token != "" {
		if !validAuthToken(token) {
			return "", errors.New("EVR_AUTH_TOKEN must be at least 32 safe ASCII characters")
		}
		return token, nil
	}
	home, err := os.UserHomeDir()
	if err != nil {
		return "", errors.New("cannot determine token home directory")
	}
	directory := filepath.Join(home, ".evr")
	directoryInfo, err := os.Lstat(directory)
	if err != nil || directoryInfo.Mode()&os.ModeSymlink != 0 ||
		!directoryInfo.IsDir() || directoryInfo.Mode().Perm() != 0700 || !ownedByCurrentUser(directoryInfo) {
		return "", errors.New("~/.evr must be an owner-only 0700 directory")
	}
	path := filepath.Join(directory, "auth_token")
	info, err := os.Lstat(path)
	if err != nil || info.Mode()&os.ModeSymlink != 0 ||
		!info.Mode().IsRegular() || info.Mode().Perm()&0777 != 0600 ||
		!ownedByCurrentUser(info) || info.Size() <= 0 || info.Size() > maxAuthTokenFileBytes {
		return "", errors.New("~/.evr/auth_token must be an owner-only 0600 regular file")
	}
	file, err := os.OpenFile(path, os.O_RDONLY|syscall.O_NOFOLLOW, 0)
	if err != nil {
		return "", errors.New("cannot open ~/.evr/auth_token")
	}
	defer file.Close()
	openedInfo, err := file.Stat()
	if err != nil || !openedInfo.Mode().IsRegular() ||
		openedInfo.Mode().Perm()&0777 != 0600 || !ownedByCurrentUser(openedInfo) {
		return "", errors.New("~/.evr/auth_token changed or has unsafe permissions")
	}
	content, err := io.ReadAll(io.LimitReader(file, maxAuthTokenFileBytes+1))
	if err != nil || len(content) > maxAuthTokenFileBytes {
		return "", errors.New("cannot read ~/.evr/auth_token")
	}
	token := strings.TrimSpace(string(content))
	if !validAuthToken(token) {
		return "", errors.New("~/.evr/auth_token contains an invalid token")
	}
	return token, nil
}

func validAuthToken(token string) bool {
	if len(token) < 32 {
		return false
	}
	for _, char := range token {
		if !((char >= 'a' && char <= 'z') || (char >= 'A' && char <= 'Z') ||
			(char >= '0' && char <= '9') || strings.ContainsRune("._~-", char)) {
			return false
		}
	}
	return true
}

func ownedByCurrentUser(info os.FileInfo) bool {
	stat, ok := info.Sys().(*syscall.Stat_t)
	return ok && stat.Uid == uint32(os.Getuid())
}
