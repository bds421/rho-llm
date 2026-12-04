package anthropic

import (
	"encoding/json"
	"strings"
	"testing"

	llm "github.com/bds421/rho-llm"
)

// A deferred tool goes out with defer_loading and no cache_control, and a
// tool_reference inside a tool result as Anthropic's custom tool search
// documents it; the tools encode to the same bytes in every round.
func TestBuildRequestToolSearch(t *testing.T) {
	c := &Client{config: llm.Config{Model: "claude-sonnet-5-5"}, providerName: "anthropic"}
	tools := []llm.Tool{
		{Name: "find_tools", InputSchema: map[string]any{"type": "object"}, CacheControl: true},
		{Name: "jira_search", InputSchema: map[string]any{"type": "object"}, DeferLoading: true},
	}
	first := llm.Request{MaxTokens: 256, Tools: tools, Messages: []llm.Message{llm.NewTextMessage(llm.RoleUser, "bugs?")}}
	second := first
	second.Messages = append(second.Messages,
		llm.Message{Role: llm.RoleAssistant, Content: []llm.ContentPart{{Type: llm.ContentToolUse, ToolUseID: "s1", ToolName: "find_tools", ToolInput: map[string]any{"query": "jira"}}}},
		llm.NewToolResultParts("s1", false, llm.ContentPart{Type: llm.ContentText, Text: "found one"}, llm.NewToolReference("jira_search")),
	)
	a, err := c.buildRequest(first, false)
	if err != nil {
		t.Fatal(err)
	}
	b, err := c.buildRequest(second, false)
	if err != nil {
		t.Fatal(err)
	}
	ta, _ := json.Marshal(a.Tools)
	tb, _ := json.Marshal(b.Tools)
	if string(ta) != string(tb) {
		t.Fatalf("the tools changed:\n%s\n%s", ta, tb)
	}
	if !strings.Contains(string(ta), `{"name":"jira_search","description":"","input_schema":{"type":"object"},"defer_loading":true}`) ||
		!strings.Contains(string(ta), `"name":"find_tools","description":"","input_schema":{"type":"object"},"cache_control":{"type":"ephemeral"}}`) {
		t.Errorf("tools %s", ta)
	}
	tr := findToolResult(t, b.Messages[2].Content)
	got, _ := json.Marshal(tr["content"])
	if string(got) != `[{"text":"found one","type":"text"},{"tool_name":"jira_search","type":"tool_reference"}]` {
		t.Errorf("tool result %s", got)
	}
}
