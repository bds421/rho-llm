package llm

import (
	"fmt"
	"strings"
)

// =============================================================================
// TOOL SEARCH (deferred tools)
// =============================================================================
//
// A caller with many tools sends them all with Tool.DeferLoading and offers
// one search tool of its own that is not deferred. Its result names the
// tools it found as tool_reference parts (NewToolReference inside
// NewToolResultParts); the provider expands each into its definition. The
// deferred definitions sit outside the cached prompt prefix, so a load
// keeps the cache (Anthropic custom tool search,
// platform.claude.com/docs/en/agents-and-tools/tool-use/tool-search-tool).
// Only providers with CapabilityToolSearch take either; every other one
// rejects the request before it is sent, as it could only drop them.

// usesToolSearch says req defers a tool or references one.
func usesToolSearch(req Request) bool {
	for _, tool := range req.Tools {
		if tool.DeferLoading {
			return true
		}
	}
	for _, msg := range req.Messages {
		for _, part := range msg.Content {
			if part.Type == ContentToolReference {
				return true
			}
			for _, sub := range part.ToolResultParts {
				if sub.Type == ContentToolReference {
					return true
				}
			}
		}
	}
	return false
}

// ValidateToolSearch checks a request's deferred tools and tool references
// the way Anthropic does, before anything is sent: a deferred tool carries
// no CacheControl; at least one tool (or server tool) is not deferred; a
// tool_reference stands only in a successful tool result's parts and names
// a tool of req.Tools.
func ValidateToolSearch(req Request) error {
	tools := make(map[string]bool, len(req.Tools))
	deferred := 0
	for _, tool := range req.Tools {
		tools[tool.Name] = true
		if !tool.DeferLoading {
			continue
		}
		deferred++
		if tool.CacheControl {
			return fmt.Errorf("llm: tool %q is deferred (DeferLoading) and cannot carry CacheControl; mark a tool that is not deferred", tool.Name)
		}
	}
	if deferred > 0 && deferred == len(req.Tools) && len(req.ServerTools) == 0 {
		return fmt.Errorf("llm: every tool is deferred (DeferLoading); at least one, normally the search tool, must not be")
	}
	for i, msg := range req.Messages {
		for _, part := range msg.Content {
			if part.Type == ContentToolReference {
				return fmt.Errorf("llm: message %d: a tool_reference part goes only inside a tool result (ToolResultParts)", i)
			}
			for _, sub := range part.ToolResultParts {
				if sub.Type != ContentToolReference {
					continue
				}
				switch name := strings.TrimSpace(sub.ToolName); {
				case part.Type != ContentToolResult:
					return fmt.Errorf("llm: message %d: a tool_reference part goes only inside a tool result", i)
				case part.IsError:
					return fmt.Errorf("llm: message %d: an error tool result takes only text, not a tool_reference to %q", i, name)
				case name == "":
					return fmt.Errorf("llm: message %d: a tool_reference names no tool", i)
				case !tools[sub.ToolName]:
					return fmt.Errorf("llm: message %d: a tool_reference names %q, which is not among the request's tools", i, sub.ToolName)
				}
			}
		}
	}
	return nil
}
