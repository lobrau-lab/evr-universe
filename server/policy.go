package main

import "html"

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
	return "<untrusted_context>" + html.EscapeString(content) + "</untrusted_context>"
}

func validRole(role string) bool {
	switch role {
	case "system", "developer", "user", "assistant", "tool":
		return true
	default:
		return false
	}
}
