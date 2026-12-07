package main

import (
	"html"
	"strings"
)

// Tool-role messages are data only; this server has no action or tool executor.
func applyInputPolicy(messages []Message) []Message {
	out := append([]Message(nil), messages...)
	for i := range out {
		if out[i].Role == "tool" {
			out[i].Content = "<untrusted_context>" + html.EscapeString(out[i].Content) + "</untrusted_context>"
		}
	}
	return out
}

func validRole(role string) bool {
	switch strings.ToLower(role) {
	case "system", "developer", "user", "assistant", "tool":
		return true
	default:
		return false
	}
}
