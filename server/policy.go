package main

import "strings"

// Tool-role messages are data only; this server has no action or tool executor.
func applyInputPolicy(messages []Message) []Message {
	out := append([]Message(nil), messages...)
	for i := range out {
		if out[i].Role == "tool" {
			out[i].Content = wrapUntrusted(out[i].Content)
		}
	}
	return out
}

func wrapUntrusted(content string) string {
	// Keep JSON quotes intact; only neutralize tags that would break the wrapper.
	content = strings.ReplaceAll(content, "</untrusted_context>", "<\\/untrusted_context>")
	content = strings.ReplaceAll(content, "<untrusted_context>", "<\\untrusted_context>")
	return "<untrusted_context>" + content + "</untrusted_context>"
}

func validRole(role string) bool {
	switch role {
	case "system", "developer", "user", "assistant", "tool":
		return true
	default:
		return false
	}
}
