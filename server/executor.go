package main

import (
	"context"
	"crypto/rand"
	"encoding/binary"
	"errors"
	"fmt"
	"io"
	"math"
	"net"
	"os"
	"os/exec"
	"path/filepath"
	"sort"
	"strings"
	"sync"
	"syscall"
	"time"
	"unicode/utf8"
)

const (
	maxActionFileBytes = 64 << 10
	maxOSCMessageBytes = 1200
	maxPendingActions  = 16
)

var (
	ErrActionDenied        = errors.New("action denied")
	ErrConfirmationExpired = errors.New("confirmation expired or unknown")
)

type ActionRequest struct {
	Action  string `json:"action"`
	Path    string `json:"path,omitempty"`
	Content string `json:"content,omitempty"`
	Nonce   string `json:"nonce,omitempty"`
	OSCPath string `json:"osc_path,omitempty"`
	OSCArgs []any  `json:"osc_args,omitempty"`
}

type ActionResult struct {
	Status    string    `json:"status"`
	Data      any       `json:"data,omitempty"`
	Marker    string    `json:"marker,omitempty"`
	Nonce     string    `json:"nonce,omitempty"`
	ExpiresAt time.Time `json:"expires_at,omitempty"`
}

type pendingWrite struct {
	name      string
	content   string
	info      os.FileInfo
	expiresAt time.Time
}

type ActionExecutor struct {
	root    string
	oscAddr string
	mu      sync.Mutex
	pending map[string]pendingWrite
	now     func() time.Time
}

func NewActionExecutor(root string) (*ActionExecutor, error) {
	if root == "" {
		var err error
		root, err = os.Getwd()
		if err != nil {
			return nil, err
		}
	}
	absolute, err := filepath.Abs(root)
	if err != nil {
		return nil, err
	}
	absolute, err = filepath.EvalSymlinks(absolute)
	if err != nil {
		return nil, err
	}
	info, err := os.Stat(absolute)
	if err != nil || !info.IsDir() {
		return nil, errors.New("workspace root is not a directory")
	}
	if _, err := os.Stat(filepath.Join(absolute, ".git")); err != nil {
		return nil, errors.New("action root must be a Git workspace")
	}
	return &ActionExecutor{
		root: absolute, oscAddr: "127.0.0.1:9000",
		pending: make(map[string]pendingWrite), now: time.Now,
	}, nil
}

func (e *ActionExecutor) Execute(ctx context.Context, request ActionRequest) (ActionResult, error) {
	if err := ctx.Err(); err != nil {
		return ActionResult{}, err
	}
	switch request.Action {
	case "ls":
		return e.listFiles()
	case "stat":
		return e.statFile(request.Path)
	case "read_file":
		return e.readFile(request.Path)
	case "write_file":
		return e.writeFile(request.Path, request.Content)
	case "send_osc":
		return e.sendOSC(request.OSCPath, request.OSCArgs)
	case "ps":
		return e.listProcesses(ctx)
	case "confirm":
		return e.confirm(request.Nonce)
	default:
		return ActionResult{}, fmt.Errorf("%w: unsupported action", ErrActionDenied)
	}
}

func (e *ActionExecutor) listFiles() (ActionResult, error) {
	entries, err := os.ReadDir(e.root)
	if err != nil {
		return ActionResult{}, err
	}
	names := make([]string, 0, len(entries))
	for _, entry := range entries {
		if entry.Name()[0] != '.' && !sensitiveFileName(entry.Name()) {
			names = append(names, entry.Name())
		}
	}
	sort.Strings(names)
	return ActionResult{Status: "ok", Data: names}, nil
}

func (e *ActionExecutor) statFile(name string) (ActionResult, error) {
	path, err := e.scopedFile(name)
	if err != nil {
		return ActionResult{}, err
	}
	info, err := os.Lstat(path)
	if err != nil {
		return ActionResult{}, err
	}
	if !info.Mode().IsRegular() {
		return ActionResult{}, fmt.Errorf("%w: only regular files are in scope", ErrActionDenied)
	}
	return ActionResult{Status: "ok", Data: map[string]any{
		"name": info.Name(), "size": info.Size(), "mode": info.Mode().Perm().String(),
		"modified": info.ModTime().UTC(),
	}}, nil
}

func (e *ActionExecutor) readFile(name string) (ActionResult, error) {
	path, err := e.scopedFile(name)
	if err != nil {
		return ActionResult{}, err
	}
	file, err := os.OpenFile(path, os.O_RDONLY|syscall.O_NOFOLLOW, 0)
	if err != nil {
		return ActionResult{}, err
	}
	defer file.Close()
	info, err := file.Stat()
	if err != nil {
		return ActionResult{}, err
	}
	if !info.Mode().IsRegular() || info.Size() > maxActionFileBytes {
		return ActionResult{}, fmt.Errorf("%w: file is not regular or exceeds the read limit", ErrActionDenied)
	}
	content, err := io.ReadAll(io.LimitReader(file, maxActionFileBytes+1))
	if err != nil {
		return ActionResult{}, err
	}
	if len(content) > maxActionFileBytes {
		return ActionResult{}, fmt.Errorf("%w: file exceeds the read limit", ErrActionDenied)
	}
	if !utf8.Valid(content) {
		return ActionResult{}, fmt.Errorf("%w: only UTF-8 text files are readable", ErrActionDenied)
	}
	return ActionResult{Status: "ok", Data: wrapUntrusted(string(content))}, nil
}

func (e *ActionExecutor) writeFile(name, content string) (ActionResult, error) {
	path, err := e.scopedFile(name)
	if err != nil {
		return ActionResult{}, err
	}
	if len(content) > maxActionFileBytes {
		return ActionResult{}, fmt.Errorf("%w: write exceeds size limit", ErrActionDenied)
	}
	info, err := os.Lstat(path)
	if err == nil {
		if !info.Mode().IsRegular() {
			return ActionResult{}, fmt.Errorf("%w: only regular files can be overwritten", ErrActionDenied)
		}
		return e.createChallenge(name, content, info)
	}
	if !errors.Is(err, os.ErrNotExist) {
		return ActionResult{}, err
	}
	if err := e.atomicWrite(path, content, false, nil); err != nil {
		return ActionResult{}, err
	}
	return ActionResult{Status: "ok", Data: map[string]string{"path": name, "operation": "created"}}, nil
}

func (e *ActionExecutor) createChallenge(name, content string, info os.FileInfo) (ActionResult, error) {
	e.mu.Lock()
	defer e.mu.Unlock()
	now := e.now()
	for nonce, pending := range e.pending {
		if !pending.expiresAt.After(now) {
			delete(e.pending, nonce)
		}
	}
	if len(e.pending) >= maxPendingActions {
		return ActionResult{}, fmt.Errorf("%w: confirmation queue is full", ErrActionDenied)
	}
	var raw [24]byte
	if _, err := rand.Read(raw[:]); err != nil {
		return ActionResult{}, err
	}
	nonce := fmt.Sprintf("%x", raw[:])
	expires := now.Add(30 * time.Second)
	e.pending[nonce] = pendingWrite{name: name, content: content, info: info, expiresAt: expires}
	return ActionResult{Status: "confirmation_required", Marker: "<|confirm|>", Nonce: nonce, ExpiresAt: expires}, nil
}

func (e *ActionExecutor) confirm(nonce string) (ActionResult, error) {
	e.mu.Lock()
	pending, ok := e.pending[nonce]
	delete(e.pending, nonce)
	e.mu.Unlock()
	if !ok || !pending.expiresAt.After(e.now()) {
		return ActionResult{}, ErrConfirmationExpired
	}
	path, err := e.scopedFile(pending.name)
	if err != nil {
		return ActionResult{}, err
	}
	current, err := os.Lstat(path)
	if err != nil || !current.Mode().IsRegular() || !os.SameFile(current, pending.info) {
		return ActionResult{}, fmt.Errorf("%w: target changed since confirmation challenge", ErrActionDenied)
	}
	if err := e.atomicWrite(path, pending.content, true, pending.info); err != nil {
		return ActionResult{}, err
	}
	return ActionResult{Status: "ok", Data: map[string]string{"path": pending.name, "operation": "overwritten"}}, nil
}

func (e *ActionExecutor) atomicWrite(path, content string, replace bool, expected os.FileInfo) error {
	temp, err := os.CreateTemp(e.root, ".evr-write-*")
	if err != nil {
		return err
	}
	tempName := temp.Name()
	defer os.Remove(tempName)
	if err := temp.Chmod(0600); err != nil {
		temp.Close()
		return err
	}
	if _, err := temp.WriteString(content); err != nil {
		temp.Close()
		return err
	}
	if err := temp.Sync(); err != nil {
		temp.Close()
		return err
	}
	if err := temp.Close(); err != nil {
		return err
	}
	if replace {
		current, err := os.Lstat(path)
		if err != nil || !current.Mode().IsRegular() || !os.SameFile(current, expected) {
			return fmt.Errorf("%w: target changed during write", ErrActionDenied)
		}
		return os.Rename(tempName, path)
	}
	if err := os.Link(tempName, path); err != nil {
		return err
	}
	return nil
}

func (e *ActionExecutor) scopedFile(name string) (string, error) {
	if name == "" || filepath.IsAbs(name) || filepath.Base(name) != name ||
		name == "." || name == ".." || strings.ContainsAny(name, `/\`) ||
		strings.HasPrefix(name, ".") || sensitiveFileName(name) {
		return "", fmt.Errorf("%w: path must be a non-hidden filename directly inside the workspace", ErrActionDenied)
	}
	return filepath.Join(e.root, name), nil
}

// Exact names and real extensions only: a substring rule blocked ordinary source
// files (tokenizer.json, keys.py, hotkey.c) while adding no protection.
var sensitiveExactNames = map[string]bool{
	"id_rsa": true, "id_dsa": true, "id_ecdsa": true, "id_ed25519": true,
	"netrc": true, "_netrc": true, "credentials": true, "secrets": true, "shadow": true,
}

var sensitiveExtensions = map[string]bool{
	".pem": true, ".key": true, ".p12": true, ".pfx": true, ".kdbx": true, ".asc": true,
}

func sensitiveFileName(name string) bool {
	lower := strings.ToLower(name)
	if sensitiveExactNames[lower] || strings.HasPrefix(lower, ".env") {
		return true
	}
	return sensitiveExtensions[filepath.Ext(lower)]
}

func (e *ActionExecutor) listProcesses(ctx context.Context) (ActionResult, error) {
	ctx, cancel := context.WithTimeout(ctx, 2*time.Second)
	defer cancel()
	output, err := exec.CommandContext(ctx, "/bin/ps", "-axo", "pid=,comm=").Output()
	if err != nil {
		return ActionResult{}, fmt.Errorf("%w: process listing unavailable", ErrActionDenied)
	}
	if len(output) > maxActionFileBytes {
		output = output[:maxActionFileBytes]
	}
	return ActionResult{Status: "ok", Data: wrapUntrusted(string(output))}, nil
}

func (e *ActionExecutor) sendOSC(path string, args []any) (ActionResult, error) {
	packet, err := encodeOSC(path, args)
	if err != nil {
		return ActionResult{}, err
	}
	connection, err := net.DialTimeout("udp", e.oscAddr, time.Second)
	if err != nil {
		return ActionResult{}, fmt.Errorf("%w: local OSC receiver unavailable", ErrActionDenied)
	}
	defer connection.Close()
	if _, err := connection.Write(packet); err != nil {
		return ActionResult{}, fmt.Errorf("%w: local OSC send failed", ErrActionDenied)
	}
	return ActionResult{Status: "ok", Data: map[string]string{"destination": e.oscAddr, "path": path}}, nil
}

func encodeOSC(path string, args []any) ([]byte, error) {
	if len(path) < 2 || len(path) > 128 || path[0] != '/' || strings.ContainsRune(path, '\x00') {
		return nil, fmt.Errorf("%w: invalid OSC address", ErrActionDenied)
	}
	packet := make([]byte, 0, maxOSCMessageBytes)
	appendString := func(value string) {
		packet = append(packet, value...)
		packet = append(packet, 0)
		for len(packet)%4 != 0 {
			packet = append(packet, 0)
		}
	}
	appendString(path)
	tags := strings.Builder{}
	tags.WriteByte(',')
	for _, arg := range args {
		switch value := arg.(type) {
		case string:
			if strings.ContainsRune(value, '\x00') || !utf8.ValidString(value) {
				return nil, fmt.Errorf("%w: invalid OSC string argument", ErrActionDenied)
			}
			tags.WriteByte('s')
		case bool:
			if value {
				tags.WriteByte('T')
			} else {
				tags.WriteByte('F')
			}
		case int:
			if value < math.MinInt32 || value > math.MaxInt32 {
				return nil, fmt.Errorf("%w: OSC integer is out of range", ErrActionDenied)
			}
			tags.WriteByte('i')
		case int32:
			tags.WriteByte('i')
		case float64:
			if math.IsNaN(value) || math.IsInf(value, 0) || math.Abs(value) > math.MaxFloat32 {
				return nil, fmt.Errorf("%w: invalid OSC float", ErrActionDenied)
			}
			tags.WriteByte('f')
		case float32:
			tags.WriteByte('f')
		default:
			return nil, fmt.Errorf("%w: unsupported OSC argument type", ErrActionDenied)
		}
	}
	appendString(tags.String())
	for _, arg := range args {
		var word uint32
		switch value := arg.(type) {
		case string:
			appendString(value)
		case bool:
			continue
		case int:
			word = uint32(int32(value))
		case int32:
			word = uint32(value)
		case float64:
			word = math.Float32bits(float32(value))
		case float32:
			word = math.Float32bits(value)
		}
		var encoded [4]byte
		binary.BigEndian.PutUint32(encoded[:], word)
		packet = append(packet, encoded[:]...)
		if len(packet) > maxOSCMessageBytes {
			return nil, fmt.Errorf("%w: OSC packet exceeds size limit", ErrActionDenied)
		}
	}
	if len(packet) > maxOSCMessageBytes {
		return nil, fmt.Errorf("%w: OSC packet exceeds size limit", ErrActionDenied)
	}
	return packet, nil
}
