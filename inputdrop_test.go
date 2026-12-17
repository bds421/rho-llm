package llm_test

import (
	"errors"
	"math"
	"strings"
	"testing"

	llm "github.com/bds421/rho-llm"
)

func TestCheckInputNotDropped(t *testing.T) {
	for _, tc := range []struct {
		name          string
		runes, tokens int
		dropped       bool
	}{
		{"observed drop (360k chars, 8 tokens)", 360_000, 8, true},
		{"observed drop (218k chars, 231 tokens)", 218_000, 231, true},
		{"just under the floor", 160_000, 9_999, true},
		{"at the floor", 160_000, 10_000, false},
		{"normal English", 300_000, 61_927, false},
		{"small prompt, few tokens", 99_999, 1, false},
		{"usage not reported (0)", 500_000, 0, false},
		{"usage not reported (sentinel)", 500_000, llm.TokensNotReported, false},
		{"negative garbage", 500_000, -42, false},
		{"zero text", 0, 5, false},
		// tokens*16 must not overflow: a huge count is plausible, never a drop.
		{"huge token count", math.MaxInt, math.MaxInt/8 + 1, false},
		{"max tokens and text", math.MaxInt, math.MaxInt, false},
		{"max text, one token short of the floor", math.MaxInt, math.MaxInt / 16, true},
		{"max text, exactly the floor", math.MaxInt, math.MaxInt/16 + 1, false},
		{"odd size, one short of ceil(runes/16)", 100_001, 6_250, true},
		{"odd size, exactly ceil(runes/16)", 100_001, 6_251, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			err := llm.CheckInputNotDropped("openai", tc.runes, tc.tokens)
			if (err != nil) != tc.dropped {
				t.Fatalf("err = %v, want dropped=%t", err, tc.dropped)
			}
			if err == nil {
				return
			}
			if !errors.Is(err, llm.ErrInputDropped) || !llm.IsContextLength(err) || llm.IsRetryable(err) {
				t.Errorf("err %v: Is=%t ContextLength=%t Retryable=%t; want true/true/false",
					err, errors.Is(err, llm.ErrInputDropped), llm.IsContextLength(err), llm.IsRetryable(err))
			}
			if !strings.HasPrefix(err.Error(), "openai: ") {
				t.Errorf("err %q does not name the provider", err)
			}
		})
	}
}

func TestRequestTextRunes(t *testing.T) {
	req := llm.Request{
		System: "äöü", // 3 runes, 6 bytes
		Messages: []llm.Message{
			{Role: llm.RoleUser, Content: []llm.ContentPart{
				{Type: llm.ContentText, Text: "hello"},
				{Type: llm.ContentImage, Source: &llm.ImageSource{Type: "base64", MediaType: "image/png", Data: strings.Repeat("A", 10_000)}},
			}},
			{Role: llm.RoleAssistant, Content: []llm.ContentPart{
				{Type: llm.ContentThinking, Thinking: strings.Repeat("t", 1000)}, // not replayed everywhere: not counted
				{Type: llm.ContentText, Text: "ok"},
			}},
			{Role: llm.RoleUser, Content: []llm.ContentPart{
				{Type: llm.ContentToolResult, ToolResultContent: "1234", ToolResultParts: []llm.ContentPart{{Type: llm.ContentText, Text: "日本"}}},
			}},
		},
	}
	if got, want := llm.RequestTextRunes(req), 3+5+2+4+2; got != want {
		t.Errorf("RequestTextRunes = %d, want %d", got, want)
	}
	if got := llm.RequestTextRunes(llm.Request{}); got != 0 {
		t.Errorf("empty request = %d", got)
	}
}
