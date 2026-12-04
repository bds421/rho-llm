package llm_test

import (
	"strings"
	"testing"

	llm "github.com/bds421/rho-llm"
)

// searchRequest is a custom tool search's second round: a search tool that
// is not deferred, two deferred tools, and a result that references one.
func searchRequest() llm.Request {
	return llm.Request{
		MaxTokens: 256,
		Tools: []llm.Tool{
			{Name: "find_tools", InputSchema: map[string]any{"type": "object"}, CacheControl: true},
			{Name: "jira_search", InputSchema: map[string]any{"type": "object"}, DeferLoading: true},
			{Name: "jira_create", InputSchema: map[string]any{"type": "object"}, DeferLoading: true},
		},
		Messages: []llm.Message{
			llm.NewTextMessage(llm.RoleUser, "find the open bugs"),
			{Role: llm.RoleAssistant, Content: []llm.ContentPart{{Type: llm.ContentToolUse, ToolUseID: "s1", ToolName: "find_tools", ToolInput: map[string]any{"query": "jira"}}}},
			llm.NewToolResultParts("s1", false, llm.NewToolReference("jira_search")),
		},
	}
}

func TestValidateToolSearchAcceptsACustomSearch(t *testing.T) {
	if err := llm.ValidateToolSearch(searchRequest()); err != nil {
		t.Fatal(err)
	}
	if err := llm.ValidateToolSearch(llm.Request{Tools: []llm.Tool{{Name: "plain"}}}); err != nil {
		t.Fatalf("a request without tool search: %v", err)
	}
	// A server tool is a tool that is not deferred.
	req := llm.Request{Tools: []llm.Tool{{Name: "a", DeferLoading: true}}, ServerTools: []llm.ServerTool{llm.NewWebSearchTool(llm.WebSearch20260209, 1)}}
	if err := llm.ValidateToolSearch(req); err != nil {
		t.Fatalf("deferred tools beside a server tool: %v", err)
	}
}

// Every shape Anthropic answers with a 400 is refused before it is sent.
func TestValidateToolSearchRejectsWhatAnthropicRejects(t *testing.T) {
	cases := map[string]struct {
		edit func(*llm.Request)
		want string
	}{
		"cache marker on a deferred tool": {func(r *llm.Request) { r.Tools[1].CacheControl = true }, "cannot carry CacheControl"},
		"every tool deferred":             {func(r *llm.Request) { r.Tools[0].DeferLoading, r.Tools[0].CacheControl = true, false }, "at least one"},
		"reference to an unknown tool": {func(r *llm.Request) {
			r.Messages[2] = llm.NewToolResultParts("s1", false, llm.NewToolReference("jira_delete"))
		}, "not among the request's tools"},
		"reference without a name": {func(r *llm.Request) {
			r.Messages[2] = llm.NewToolResultParts("s1", false, llm.NewToolReference(" "))
		}, "names no tool"},
		"reference in an error result": {func(r *llm.Request) {
			r.Messages[2] = llm.NewToolResultParts("s1", true, llm.NewToolReference("jira_search"))
		}, "error tool result"},
		"reference outside a tool result": {func(r *llm.Request) {
			r.Messages[0].Content = append(r.Messages[0].Content, llm.NewToolReference("jira_search"))
		}, "only inside a tool result"},
		"reference in a text part's parts": {func(r *llm.Request) {
			r.Messages[0].Content[0].ToolResultParts = []llm.ContentPart{llm.NewToolReference("jira_search")}
		}, "only inside a tool result"},
	}
	for name, tc := range cases {
		t.Run(name, func(t *testing.T) {
			req := searchRequest()
			tc.edit(&req)
			if err := llm.ValidateToolSearch(req); err == nil || !strings.Contains(err.Error(), tc.want) {
				t.Fatalf("error %v, want %q", err, tc.want)
			}
		})
	}
}

// Tool search is Anthropic's: a deferred tool or a reference requires
// CapabilityToolSearch, and every other provider refuses the request
// instead of dropping either.
func TestToolSearchNeedsTheCapability(t *testing.T) {
	if got := llm.Capabilities(llm.RequestCapabilities(searchRequest(), false)...); !got.Supports(llm.CapabilityToolSearch) {
		t.Fatal("a deferred tool did not require tool search")
	}
	onlyRef := searchRequest()
	for i := range onlyRef.Tools {
		onlyRef.Tools[i].DeferLoading = false
	}
	if got := llm.Capabilities(llm.RequestCapabilities(onlyRef, false)...); !got.Supports(llm.CapabilityToolSearch) {
		t.Fatal("a tool_reference did not require tool search")
	}
	if got := llm.Capabilities(llm.RequestCapabilities(llm.Request{Tools: []llm.Tool{{Name: "a"}}}, false)...); got.Supports(llm.CapabilityToolSearch) {
		t.Fatal("plain tools required tool search")
	}
	if llm.CapabilityToolSearch.String() != "tool_search" {
		t.Errorf("name %q", llm.CapabilityToolSearch)
	}
	for _, cfg := range []llm.Config{
		{Provider: "anthropic", Model: "claude-sonnet-5-5"},
		{Provider: "anthropic", Model: "claude-haiku-4-5"},
	} {
		profile, err := llm.ResolveCapabilityProfile(cfg)
		if err != nil || !profile.Capabilities.Supports(llm.CapabilityToolSearch) {
			t.Errorf("%s: tool search %v, %v", cfg.Model, profile.Capabilities.Supports(llm.CapabilityToolSearch), err)
		}
		if err := llm.ValidateRequestCapabilities(cfg, searchRequest(), true); err != nil {
			t.Errorf("%s: %v", cfg.Model, err)
		}
	}
	for _, cfg := range []llm.Config{
		{Provider: "openai", Model: "gpt-5.6-sol"},
		{Provider: "gemini", Model: "gemini-3.8-flash"},
		{Provider: "deepseek", Model: llm.GetDefaultModel("deepseek")},
	} {
		err := llm.ValidateRequestCapabilities(cfg, searchRequest(), true)
		if err == nil || !strings.Contains(err.Error(), "tool_search") {
			t.Errorf("%s/%s: error %v", cfg.Provider, cfg.Model, err)
		}
	}
	// A deployment-scoped model declares it like any other capability.
	custom := llm.Config{Provider: "anthropic", Model: "tenant/claude", ModelCapabilities: llm.Capabilities(llm.CapabilityChat, llm.CapabilityTools)}
	if err := llm.ValidateRequestCapabilities(custom, searchRequest(), false); err == nil {
		t.Error("a custom model without tool search took deferred tools")
	}
	custom.ModelCapabilities |= llm.Capabilities(llm.CapabilityToolSearch)
	if err := llm.ValidateRequestCapabilities(custom, searchRequest(), false); err != nil {
		t.Errorf("a custom model with tool search: %v", err)
	}
	// An invalid request fails on its shape too, before anything is sent.
	bad := searchRequest()
	bad.Tools[1].CacheControl = true
	if err := llm.ValidateRequestCapabilities(llm.Config{Provider: "anthropic", Model: "claude-sonnet-5-5"}, bad, false); err == nil {
		t.Error("a cache marker on a deferred tool passed")
	}
}
