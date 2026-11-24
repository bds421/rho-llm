package openairesponses_test

import (
	"context"
	"errors"
	"fmt"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	llm "github.com/bds421/rho-llm"
	_ "github.com/bds421/rho-llm/provider"
)

// dropServer answers every request as a completed turn that counted
// inputTokens input tokens, the way OpenAI answers a dropped input.
func dropServer(t *testing.T, inputTokens int) *httptest.Server {
	t.Helper()
	usage := fmt.Sprintf(`{"input_tokens":%d,"output_tokens":12,"input_tokens_details":{"cached_tokens":0},"output_tokens_details":{"reasoning_tokens":0}}`, inputTokens)
	completed := `{"id":"resp_1","model":"gpt-5.4-mini","status":"completed","output":[{"type":"message","id":"m1","role":"assistant","content":[{"type":"output_text","text":"Please paste the text."}]}],"usage":` + usage + `}`
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if strings.Contains(r.Header.Get("Accept"), "text/event-stream") || strings.Contains(readAll(r), `"stream":true`) {
			w.Header().Set("Content-Type", "text/event-stream")
			fmt.Fprintf(w, "event: response.output_text.delta\ndata: {\"type\":\"response.output_text.delta\",\"delta\":\"Please paste the text.\"}\n\n")
			fmt.Fprintf(w, "event: response.completed\ndata: {\"type\":\"response.completed\",\"response\":%s}\n\n", completed)
			return
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(completed))
	}))
	t.Cleanup(srv.Close)
	return srv
}

func readAll(r *http.Request) string {
	var b strings.Builder
	buf := make([]byte, 32<<10)
	for {
		n, err := r.Body.Read(buf)
		b.Write(buf[:n])
		if err != nil {
			return b.String()
		}
	}
}

func dropClient(t *testing.T, url string) llm.Client {
	t.Helper()
	c, err := llm.NewClient(llm.Config{Provider: "openai_responses", Model: "gpt-5.4-mini", APIKey: "sk-test", BaseURL: url, DisableRetries: true})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { c.Close() })
	return c
}

func bigRequest(chars int) llm.Request {
	return llm.Request{
		System:   strings.Repeat("You are careful. ", 500),
		Messages: []llm.Message{llm.NewTextMessage(llm.RoleUser, strings.Repeat("Line of neutral text. ", chars/22))},
	}
}

// A large request that comes back as a completed turn with a handful of
// input tokens is an ErrInputDropped error, on Complete and on Stream.
func TestDroppedInputIsAnError(t *testing.T) {
	c := dropClient(t, dropServer(t, 231).URL)

	resp, err := c.Complete(context.Background(), bigRequest(360_000))
	if !errors.Is(err, llm.ErrInputDropped) || resp != nil {
		t.Fatalf("Complete: resp %v, err %v; want ErrInputDropped", resp, err)
	}
	if !llm.IsContextLength(err) || llm.IsRetryable(err) {
		t.Errorf("Complete err %v: want context-length, not retryable", err)
	}

	var sawDone bool
	var streamErr error
	var last llm.StreamEvent
	for ev, err := range c.Stream(context.Background(), bigRequest(360_000)) {
		if ev.Type == llm.EventDone {
			sawDone = true
		}
		if err != nil {
			streamErr, last = err, ev
		}
	}
	if sawDone || !errors.Is(streamErr, llm.ErrInputDropped) {
		t.Fatalf("Stream: done=%t err=%v; want no Done and ErrInputDropped", sawDone, streamErr)
	}
	if last.Type != llm.EventError || last.InputTokens != 231 {
		t.Errorf("Stream error event = %+v; want EventError carrying the reported usage", last)
	}
}

// Plausible counts, small requests and unreported usage pass untouched.
func TestPlausibleInputPasses(t *testing.T) {
	for _, tc := range []struct {
		name          string
		tokens, chars int
	}{
		{"large and counted", 70_000, 360_000},
		{"small prompt, tiny count", 8, 2_000},
		{"usage not reported", 0, 360_000},
	} {
		t.Run(tc.name, func(t *testing.T) {
			c := dropClient(t, dropServer(t, tc.tokens).URL)
			if _, err := c.Complete(context.Background(), bigRequest(tc.chars)); err != nil {
				t.Fatalf("Complete: %v", err)
			}
			for ev, err := range c.Stream(context.Background(), bigRequest(tc.chars)) {
				if err != nil {
					t.Fatalf("Stream: %v (%+v)", err, ev)
				}
			}
		})
	}
}
