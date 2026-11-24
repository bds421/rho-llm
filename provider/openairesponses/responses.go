// Package openairesponses implements the OpenAI Responses API (/v1/responses) adapter.
// Used for GPT-5 family models that support reasoning effort control only via the
// Responses API, not the Chat Completions API.
package openairesponses

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"iter"
	"log/slog"
	"math"
	"net/http"
	"strconv"
	"strings"

	llm "github.com/bds421/rho-llm"
	"github.com/bds421/rho-llm/internal/toolinput"
	"github.com/bds421/rho-llm/internal/urlerr"
)

func init() {
	llm.RegisterProvider("openai_responses", func(cfg llm.Config) (llm.Client, error) {
		return New(cfg)
	})
}

// Client implements the OpenAI Responses API for GPT-5 family models.
type Client struct {
	config     llm.Config
	httpClient *http.Client
	// streamClient serves Stream: same transport, no whole-body Timeout
	// (H3). See llm.NewStreamingHTTPClient.
	streamClient *http.Client
	baseURL      string
	authHeader   string
	providerName string
	dialect      dialect
}

// New creates a new OpenAI Responses API client.
func New(cfg llm.Config) (*Client, error) {
	if cfg.APIKey == "" {
		return nil, fmt.Errorf("openai API key is required for Responses API")
	}

	baseURL := llm.ResolveBaseURL(cfg)
	if baseURL == "" {
		return nil, fmt.Errorf("no base URL configured for provider %s", cfg.Provider)
	}

	authHeader := cfg.AuthHeader
	if authHeader == "" {
		if preset, ok := llm.PresetFor(cfg.Provider); ok {
			authHeader = preset.AuthHeader
		}
	}

	d := dialectFor(cfg)
	baseURL = d.fixBaseURL(baseURL)
	providerName := cfg.ProviderName
	if providerName == "" {
		providerName = d.name
	}
	if providerName == "" {
		providerName = "openai_responses"
	}
	httpClient, err := llm.NewSafeHTTPClient(cfg)
	if err != nil {
		return nil, err
	}

	return &Client{
		config:       cfg,
		httpClient:   httpClient,
		streamClient: llm.NewStreamingHTTPClient(httpClient, cfg),
		baseURL:      baseURL,
		authHeader:   authHeader,
		providerName: providerName,
		dialect:      d,
	}, nil
}

// Provider returns the provider name.
func (c *Client) Provider() string {
	return c.providerName
}

// Model returns the model name.
func (c *Client) Model() string {
	return c.config.Model
}

// Close releases resources.
func (c *Client) Close() error {
	c.httpClient.CloseIdleConnections()
	return nil
}

// streamHTTPClient returns the streaming client, deriving it from httpClient
// for a Client value built without New (tests).
func (c *Client) streamHTTPClient() *http.Client {
	if c.streamClient != nil {
		return c.streamClient
	}
	return llm.NewStreamingHTTPClient(c.httpClient, c.config)
}

// Complete generates a non-streaming completion via the Responses API.
func (c *Client) Complete(ctx context.Context, req llm.Request) (*llm.Response, error) {
	apiReq, err := c.buildRequest(req, false)
	if err != nil {
		return nil, err
	}

	body, err := llm.MergeSamplingParams(apiReq, req.SamplingParams)
	if err != nil {
		return nil, fmt.Errorf("failed to marshal responses request: %w", err)
	}

	endpoint := c.baseURL + "/responses"
	httpReq, err := http.NewRequestWithContext(ctx, "POST", endpoint, bytes.NewReader(body))
	if err != nil {
		return nil, fmt.Errorf("failed to create request: %w", err)
	}

	httpReq.Header.Set("Content-Type", "application/json")
	if c.authHeader != "" && c.config.APIKey != "" {
		httpReq.Header.Set("Authorization", c.authHeader+" "+c.config.APIKey)
	}

	resp, err := c.httpClient.Do(httpReq)
	if err != nil {
		return nil, fmt.Errorf("request failed: %w", urlerr.Redact(err))
	}
	defer resp.Body.Close()

	if resp.StatusCode != http.StatusOK {
		return nil, llm.ErrorFromResponse(c.providerName, resp, c.config)
	}

	var apiResp responsesResponse
	if err := llm.DecodeJSONResponse(resp, c.config, &apiResp); err != nil {
		return nil, fmt.Errorf("failed to decode responses API response: %w", err)
	}
	if apiResp.Status == "failed" {
		return nil, c.apiError(apiResp.Error)
	}

	out := c.parseResponse(&apiResp)
	// OpenAI completes a turn whose input it silently discarded (above about
	// 65,536 text tokens on gpt-5.4-mini); refuse the answer to an empty prompt.
	if err := llm.CheckInputNotDropped(c.providerName, llm.RequestTextRunes(req),
		out.InputTokens+out.CacheReadTokens+out.CacheCreationTokens); err != nil {
		return nil, err
	}
	return out, nil
}

// Stream returns an iterator of streaming events via the Responses API SSE stream.
func (c *Client) Stream(ctx context.Context, req llm.Request) iter.Seq2[llm.StreamEvent, error] {
	return func(yield func(llm.StreamEvent, error) bool) {
		apiReq, err := c.buildRequest(req, true)
		if err != nil {
			yield(llm.StreamEvent{}, err)
			return
		}

		body, err := llm.MergeSamplingParams(apiReq, req.SamplingParams)
		if err != nil {
			yield(llm.StreamEvent{}, fmt.Errorf("failed to marshal request: %w", err))
			return
		}

		endpoint := c.baseURL + "/responses"
		httpReq, err := http.NewRequestWithContext(ctx, "POST", endpoint, bytes.NewReader(body))
		if err != nil {
			yield(llm.StreamEvent{}, fmt.Errorf("failed to create request: %w", err))
			return
		}

		httpReq.Header.Set("Content-Type", "application/json")
		if c.authHeader != "" && c.config.APIKey != "" {
			httpReq.Header.Set("Authorization", c.authHeader+" "+c.config.APIKey)
		}

		resp, err := c.streamHTTPClient().Do(httpReq)
		if err != nil {
			yield(llm.StreamEvent{}, fmt.Errorf("request failed: %w", urlerr.Redact(err)))
			return
		}
		defer resp.Body.Close()

		if resp.StatusCode != http.StatusOK {
			yield(llm.StreamEvent{}, llm.ErrorFromResponse(c.providerName, resp, c.config))
			return
		}

		// The terminal Done event carries the usage; a turn whose input was
		// silently dropped ends as an error instead (see Complete).
		textRunes := llm.RequestTextRunes(req)
		c.parseStream(resp.Body, func(ev llm.StreamEvent, err error) bool {
			if err == nil && ev.Type == llm.EventDone {
				if dropErr := llm.CheckInputNotDropped(c.providerName, textRunes, ev.InputTokens+ev.CacheReadTokens); dropErr != nil {
					ev.Type, ev.StopReason, ev.RawStopReason = llm.EventError, "", ""
					return yield(ev, dropErr)
				}
			}
			return yield(ev, err)
		})
	}
}

// parseStream reads SSE events from the Responses API stream and yields
// llm.StreamEvent values to the caller's iterator.
// sseLineCap bounds one stream line. response.completed repeats the whole
// response on a single line, so the default 256 KB SSE cap failed every answer
// past ~256 KB at its very end (B26). Without an explicit
// Config.MaxSSELineBytes, a line may be as large as a Complete response body
// (Config.MaxResponseBodyBytes); the scanner grows its buffer only as needed.
func (c *Client) sseLineCap() int {
	if c.config.MaxSSELineBytes > 0 {
		return c.config.MaxSSELineBytes
	}
	return int(min(c.config.EffectiveMaxResponseBodyBytes(), int64(math.MaxInt32)))
}

func (c *Client) parseStream(body io.Reader, yield func(llm.StreamEvent, error) bool) {
	maxToolInput := c.config.EffectiveMaxToolInputBytes()
	scanner := bufio.NewScanner(body)
	scanner.Buffer(nil, c.sseLineCap())

	// Per-tool-call accumulation: the Responses API sends argument deltas
	// followed by a single "done" event with the full arguments. Parallel
	// function calls may interleave their deltas, so buffers are keyed per
	// output item (item_id, else output_index) — one shared buffer would
	// splice two calls' JSON together (M7). name/call_id come from the done
	// event, else from the item's response.output_item.added event. We
	// accumulate deltas as a safety net but prefer the done event's values.
	type pendingCall struct {
		name, callID string
		args         strings.Builder
	}
	pending := map[string]*pendingCall{}
	// pendingBytes caps the arguments buffered across ALL in-flight calls at
	// maxToolInput, so interleaved calls cannot multiply the memory bound.
	pendingBytes := 0
	pendingFor := func(itemID string, outputIndex int) *pendingCall {
		key := itemID
		if key == "" {
			key = "#" + strconv.Itoa(outputIndex)
		}
		p := pending[key]
		if p == nil {
			p = &pendingCall{}
			pending[key] = p
		}
		return p
	}
	releaseCall := func(itemID string, outputIndex int, call *pendingCall) {
		pendingBytes -= call.args.Len()
		call.args.Reset()
		if itemID != "" {
			delete(pending, itemID)
		}
		delete(pending, "#"+strconv.Itoa(outputIndex))
	}
	var completed bool
	var emittedToolCall bool // the stream emitted at least one function call
	// Calls already yielded, by call_id and item id, so the fallbacks below
	// (output_item.done, the terminal response) never repeat one.
	emittedCalls := map[string]bool{}
	// emitCall yields one function call; false when the caller stopped.
	emitCall := func(itemID, callID, name, args string) bool {
		input, err := toolinput.Decode(args)
		if err != nil {
			slog.Debug("failed to parse tool input JSON", "provider", c.providerName, "tool", name, "error", err)
		}
		if itemID != "" {
			emittedCalls["item:"+itemID] = true
		}
		if callID != "" {
			emittedCalls["call:"+callID] = true
		}
		emittedToolCall = true
		return yield(llm.StreamEvent{
			Type:     llm.EventToolUse,
			ToolCall: &llm.ToolCall{ID: callID, Name: name, Input: input},
		}, nil)
	}
	alreadyEmitted := func(itemID, callID string) bool {
		return (itemID != "" && emittedCalls["item:"+itemID]) || (callID != "" && emittedCalls["call:"+callID])
	}
	var sawRefusal bool // the model declined (response.refusal.delta)

	for scanner.Scan() {
		data, ok := llm.SSEData(scanner.Text())
		if !ok {
			continue
		}
		if data == "[DONE]" {
			break
		}

		// Parse the event type first to decide how to handle it.
		var envelope struct {
			Type string `json:"type"`
		}
		if err := json.Unmarshal([]byte(data), &envelope); err != nil {
			if !yield(llm.StreamEvent{}, fmt.Errorf("malformed SSE event from %s: %w", c.providerName, err)) {
				return
			}
			continue
		}

		switch envelope.Type {
		case "response.output_text.delta":
			var ev struct {
				Delta string `json:"delta"`
			}
			if err := json.Unmarshal([]byte(data), &ev); err != nil {
				if !yield(llm.StreamEvent{}, fmt.Errorf("malformed text delta from %s: %w", c.providerName, err)) {
					return
				}
				continue
			}
			if ev.Delta != "" {
				if !yield(llm.StreamEvent{Type: llm.EventContent, Text: ev.Delta}, nil) {
					return
				}
			}

		case "response.refusal.delta":
			// The model declined: the refusal text streams like content, and
			// the turn ends as a refusal.
			var ev struct {
				Delta string `json:"delta"`
			}
			if err := json.Unmarshal([]byte(data), &ev); err != nil {
				if !yield(llm.StreamEvent{}, fmt.Errorf("malformed refusal delta from %s: %w", c.providerName, err)) {
					return
				}
				continue
			}
			sawRefusal = true
			if ev.Delta != "" {
				if !yield(llm.StreamEvent{Type: llm.EventContent, Text: ev.Delta}, nil) {
					return
				}
			}

		case "response.output_item.added":
			var ev struct {
				OutputIndex int `json:"output_index"`
				Item        struct {
					Type   string `json:"type"`
					ID     string `json:"id"`
					CallID string `json:"call_id"`
					Name   string `json:"name"`
				} `json:"item"`
			}
			if err := json.Unmarshal([]byte(data), &ev); err != nil || ev.Item.Type != "function_call" {
				continue // metadata only; the done event still carries the call
			}
			call := pendingFor(ev.Item.ID, ev.OutputIndex)
			call.name, call.callID = ev.Item.Name, ev.Item.CallID
			if ev.Item.ID != "" {
				// Also reachable by index for servers that omit item_id on deltas.
				pending["#"+strconv.Itoa(ev.OutputIndex)] = call
			}

		case "response.function_call_arguments.delta":
			var ev struct {
				ItemID      string `json:"item_id"`
				OutputIndex int    `json:"output_index"`
				Delta       string `json:"delta"`
			}
			if err := json.Unmarshal([]byte(data), &ev); err != nil {
				if !yield(llm.StreamEvent{}, fmt.Errorf("malformed function call delta from %s: %w", c.providerName, err)) {
					return
				}
				continue
			}
			call := pendingFor(ev.ItemID, ev.OutputIndex)
			if pendingBytes+len(ev.Delta) > maxToolInput {
				yield(llm.StreamEvent{}, fmt.Errorf("tool input exceeded %d bytes", maxToolInput))
				return
			}
			call.args.WriteString(ev.Delta)
			pendingBytes += len(ev.Delta)

		case "response.function_call_arguments.done":
			var ev struct {
				ItemID      string `json:"item_id"`
				OutputIndex int    `json:"output_index"`
				Name        string `json:"name"`
				CallID      string `json:"call_id"`
				Arguments   string `json:"arguments"`
			}
			if err := json.Unmarshal([]byte(data), &ev); err != nil {
				if !yield(llm.StreamEvent{}, fmt.Errorf("malformed function call done from %s: %w", c.providerName, err)) {
					return
				}
				continue
			}
			call := pendingFor(ev.ItemID, ev.OutputIndex)
			buffered := call.args.String()
			releaseCall(ev.ItemID, ev.OutputIndex, call)
			if ev.Name == "" {
				ev.Name = call.name
			}
			if ev.CallID == "" {
				ev.CallID = call.callID
			}
			args := ev.Arguments
			if args == "" {
				args = buffered
			}
			if !emitCall(ev.ItemID, ev.CallID, ev.Name, args) {
				return
			}

		case "response.output_item.done":
			// Hosts that complete a function call without the arguments
			// events (Perplexity's Agent API documents none) still deliver
			// it whole here; calls already emitted are skipped.
			var ev struct {
				Item responsesOutputItem `json:"item"`
			}
			if err := json.Unmarshal([]byte(data), &ev); err != nil || ev.Item.Type != "function_call" {
				continue
			}
			if alreadyEmitted(ev.Item.ID, ev.Item.CallID) {
				continue
			}
			if len(ev.Item.Arguments) > maxToolInput {
				yield(llm.StreamEvent{}, fmt.Errorf("tool input exceeded %d bytes", maxToolInput))
				return
			}
			if !emitCall(ev.Item.ID, ev.Item.CallID, ev.Item.Name, ev.Item.Arguments) {
				return
			}

		case "response.reasoning_summary_text.delta":
			var ev struct {
				Delta string `json:"delta"`
			}
			if err := json.Unmarshal([]byte(data), &ev); err != nil {
				if !yield(llm.StreamEvent{}, fmt.Errorf("malformed reasoning delta from %s: %w", c.providerName, err)) {
					return
				}
				continue
			}
			if ev.Delta != "" {
				if !yield(llm.StreamEvent{Type: llm.EventThinking, Thinking: ev.Delta}, nil) {
					return
				}
			}

		case "response.completed", "response.incomplete", "response.failed":
			var ev struct {
				Response responsesResponse `json:"response"`
				// Error is the top-level error of a response.failed event on
				// hosts that do not nest it in the response (Perplexity).
				Error *responsesError `json:"error"`
			}
			if err := json.Unmarshal([]byte(data), &ev); err != nil {
				if !yield(llm.StreamEvent{}, fmt.Errorf("malformed completed event from %s: %w", c.providerName, err)) {
					return
				}
				continue
			}
			inputTokens, cacheReadTokens := ev.Response.Usage.splitInput()
			outputTokens, thinkingTokens := ev.Response.Usage.splitOutput()
			if envelope.Type == "response.failed" && ev.Response.Status != "failed" {
				// A failed event is a failure whatever the status field
				// says: without this a response-less event ended as a
				// clean completion.
				ev.Response.Status = "failed"
				if ev.Response.Error == nil {
					ev.Response.Error = ev.Error
				}
			}
			if ev.Response.Status == "failed" {
				// A failed response is an error, not a completion. The
				// EventError carries the usage the provider reported.
				completed = true
				yield(llm.StreamEvent{
					Type:            llm.EventError,
					InputTokens:     inputTokens,
					OutputTokens:    outputTokens,
					ThinkingTokens:  thinkingTokens,
					CacheReadTokens: cacheReadTokens,
				}, c.apiError(ev.Response.Error))
				return
			}
			// Calls only the final response carries (no arguments events, no
			// item-done event) are delivered before the turn ends.
			for _, item := range ev.Response.Output {
				if item.Type != "function_call" || alreadyEmitted(item.ID, item.CallID) {
					continue
				}
				if len(item.Arguments) > maxToolInput {
					yield(llm.StreamEvent{}, fmt.Errorf("tool input exceeded %d bytes", maxToolInput))
					return
				}
				if !emitCall(item.ID, item.CallID, item.Name, item.Arguments) {
					return
				}
			}
			stopReason, rawStopReason := responseStopReasons(&ev.Response)
			if sawRefusal && stopReason == llm.StopEndTurn {
				stopReason = llm.StopRefusal
			}
			// A streamed function call wins over the status-based reason, exactly
			// like the non-streaming parseResponse path (which unconditionally sets
			// "tool_use" for any function_call output item, even on an
			// incomplete/failed status) — so an agent loop keying on StopReason
			// behaves identically whether it used Complete or Stream.
			if emittedToolCall {
				stopReason = llm.StopToolUse
			}
			// The terminal event: emit Done and stop. Returning here means any
			// trailing bytes after the turn is complete (including malformed
			// lines) can't surface as a spurious error masking the completed turn.
			completed = true
			yield(llm.StreamEvent{
				Type:            llm.EventDone,
				StopReason:      stopReason,
				RawStopReason:   rawStopReason,
				InputTokens:     inputTokens,
				OutputTokens:    outputTokens,
				ThinkingTokens:  thinkingTokens,
				CacheReadTokens: cacheReadTokens,
			}, nil)
			return

		case "error":
			var ev struct {
				Error responsesError `json:"error"`
			}
			if err := json.Unmarshal([]byte(data), &ev); err != nil {
				yield(llm.StreamEvent{}, fmt.Errorf("malformed error event from %s: %w", c.providerName, err))
				return
			}
			// Same classification and hygiene as an HTTP error: the provider
			// may echo the request key, and the message is bounded.
			yield(llm.StreamEvent{}, c.apiError(&ev.Error))
			return

		default:
			// Skip events we don't need to handle (response.created,
			// response.output_item.added, response.output_item.done, etc.)
		}
	}

	if err := scanner.Err(); err != nil && !completed {
		yield(llm.StreamEvent{}, fmt.Errorf("stream error: %w", err))
		return
	}

	// Clean EOF without a terminal response event: the server truncated the turn.
	// Yield an explicit error instead of ending silently (see the anthropic
	// adapter for the rationale; io.ErrUnexpectedEOF makes it pool-retryable).
	if !completed {
		yield(llm.StreamEvent{}, fmt.Errorf("%s: stream ended without completion: %w", c.providerName, io.ErrUnexpectedEOF))
	}
}

// =============================================================================
// WIRE FORMAT TYPES
// =============================================================================

type responsesRequest struct {
	Model           string              `json:"model"`
	Input           []any               `json:"input"` // mix of responsesInputMsg, responsesFunctionCall, responsesFunctionCallOutput
	Reasoning       *responsesReasoning `json:"reasoning,omitempty"`
	MaxOutputTokens int                 `json:"max_output_tokens,omitempty"`
	Temperature     *float64            `json:"temperature,omitempty"`
	Tools           []responsesTool     `json:"tools,omitempty"`
	Text            *responsesText      `json:"text,omitempty"`
	ToolChoice      any                 `json:"tool_choice,omitempty"`
	Store           bool                `json:"store"`
	Stream          bool                `json:"stream,omitempty"`
	// Instructions carries the system prompt on hosts whose dialect takes it
	// there rather than as a system input item (dialect.systemAsInstructions).
	Instructions string `json:"instructions,omitempty"`
}

type responsesReasoning struct {
	Effort  string `json:"effort,omitempty"`
	Summary string `json:"summary,omitempty"`
}

// responsesInputMsg represents a conversation message (user, assistant, system).
type responsesInputMsg struct {
	Role    string `json:"role"`
	Content any    `json:"content"` // string or array of content parts
}

// responsesFunctionCall represents an assistant-issued function call re-submitted as context.
type responsesFunctionCall struct {
	Type      string `json:"type"` // "function_call"
	CallID    string `json:"call_id"`
	Name      string `json:"name"`
	Arguments string `json:"arguments"`
}

// responsesFunctionCallOutput represents a tool result for the Responses API.
type responsesFunctionCallOutput struct {
	Type   string `json:"type"` // "function_call_output"
	CallID string `json:"call_id"`
	Output string `json:"output"`
}

type responsesTool struct {
	Type        string         `json:"type"`
	Name        string         `json:"name"`
	Description string         `json:"description,omitempty"`
	Parameters  map[string]any `json:"parameters,omitempty"`
}

type responsesText struct {
	Format map[string]any `json:"format"`
}

type responsesResponse struct {
	ID                string                `json:"id"`
	Model             string                `json:"model"`
	Status            string                `json:"status"` // completed, incomplete, failed
	Output            []responsesOutputItem `json:"output"`
	Usage             responsesUsage        `json:"usage"`
	IncompleteDetails *responsesIncomplete  `json:"incomplete_details"`
	Error             *responsesError       `json:"error"` // set when status is "failed"
}

// responsesError is the error of a failed response or a stream "error" event.
type responsesError struct {
	Code    string `json:"code"`
	Message string `json:"message"`
}

// responsesErrorStatus maps a Responses error code onto the HTTP status the
// same error carries as a response status, so retry and failover classify it
// alike. invalid_* codes (invalid_prompt, invalid_image, …) are 400.
var responsesErrorStatus = map[string]int{
	"rate_limit_exceeded": 429,
	"insufficient_quota":  429,
	"server_error":        500,
	"timeout":             504,
}

// apiError builds the *llm.APIError for a failed response or an error event,
// with the deployment's secrets scrubbed from the message.
func (c *Client) apiError(e *responsesError) error {
	if e == nil {
		e = &responsesError{}
	}
	status, ok := responsesErrorStatus[e.Code]
	if !ok {
		status = 500
		if strings.HasPrefix(e.Code, "invalid_") {
			status = 400
		}
	}
	msg := e.Message
	if msg == "" {
		msg = "unknown error"
	}
	if e.Code != "" {
		msg = e.Code + ": " + msg
	}
	msg = llm.RedactSecrets(msg, c.config)
	return llm.NewAPIErrorFromStatusWithLimit(c.providerName, status, msg, c.config.EffectiveMaxErrorMessageLen())
}

type responsesOutputItem struct {
	Type    string                  `json:"type"` // message, function_call, reasoning
	ID      string                  `json:"id"`
	Role    string                  `json:"role,omitempty"`
	Content []responsesContentBlock `json:"content,omitempty"`
	// function_call fields
	CallID    string `json:"call_id,omitempty"`
	Name      string `json:"name,omitempty"`
	Arguments string `json:"arguments,omitempty"`
	// reasoning fields
	Summary []responsesSummaryText `json:"summary,omitempty"`
}

type responsesSummaryText struct {
	Type string `json:"type"` // summary_text
	Text string `json:"text"`
}

type responsesContentBlock struct {
	Type    string `json:"type"` // output_text, refusal
	Text    string `json:"text"`
	Refusal string `json:"refusal,omitempty"`
}

type responsesUsage struct {
	InputTokens  int `json:"input_tokens"`
	OutputTokens int `json:"output_tokens"`
	// OutputTokensDetails.ReasoningTokens is a SUBSET of output_tokens (the
	// API nests it here; there is no top-level reasoning_tokens).
	OutputTokensDetails struct {
		ReasoningTokens int `json:"reasoning_tokens"`
	} `json:"output_tokens_details"`
	InputTokensDetails struct {
		// CachedTokens is a SUBSET of input_tokens (OpenAI's prompt-caching
		// guide computes ordinary input as input_tokens - cached_tokens - …).
		CachedTokens int `json:"cached_tokens"`
	} `json:"input_tokens_details"`
}

// splitInput maps a Responses API usage onto the library's cache-token
// contract (see llm.Response): input_tokens already includes
// input_tokens_details.cached_tokens, so the cached share is subtracted to get
// the uncached InputTokens. Negative wire values count as 0 and a cached count
// above the input total is clamped to it, so InputTokens is never negative and
// the two never sum past the reported input. A missing details object decodes
// as 0 cached tokens.
// splitOutput maps output_tokens onto the library's thinking contract (see
// llm.Response.ThinkingTokens, "separate from OutputTokens", as Gemini reports
// it): output_tokens already includes output_tokens_details.reasoning_tokens,
// so the reasoning share is moved to ThinkingTokens and subtracted from
// OutputTokens. EstimateCost bills OutputTokens + ThinkingTokens at the output
// rate, so the total equals output_tokens — reasoning is billed once.
// Negative wire values count as 0; reasoning above the total is clamped.
func (u *responsesUsage) splitOutput() (output, thinking int) {
	total, reasoning := max(u.OutputTokens, 0), max(u.OutputTokensDetails.ReasoningTokens, 0)
	reasoning = min(reasoning, total)
	return total - reasoning, reasoning
}

func (u *responsesUsage) splitInput() (input, cacheRead int) {
	total, cached := max(u.InputTokens, 0), max(u.InputTokensDetails.CachedTokens, 0)
	cached = min(cached, total)
	return total - cached, cached
}

type responsesIncomplete struct {
	Reason string `json:"reason"` // max_output_tokens, content_filter
}

// =============================================================================
// REQUEST BUILDING
// =============================================================================

func (c *Client) buildRequest(req llm.Request, stream bool) (responsesRequest, error) {
	if err := req.ToolChoice.Validate(); err != nil {
		return responsesRequest{}, err
	}
	if err := llm.UnsupportedServerTools(c.Provider(), req); err != nil {
		return responsesRequest{}, err
	}
	model := req.Model
	if model == "" {
		model = c.config.Model
	}

	maxTok := req.MaxTokens
	if maxTok == 0 {
		maxTok = c.config.MaxTokens
	}

	thinkingLevel := req.ThinkingLevel
	if thinkingLevel == llm.ThinkingNone {
		thinkingLevel = c.config.ThinkingLevel
	}

	apiReq := responsesRequest{
		Model:           model,
		MaxOutputTokens: maxTok,
		Store:           false,
		Stream:          stream,
	}

	// Temperature: all ResponsesAPI models are reasoning models that reject
	// custom temperature (they only accept the default). Omit it entirely,
	// matching the openaicompat adapter's behavior for reasoning models.
	if req.Temperature != nil {
		slog.Debug("ignoring Temperature for reasoning model (Responses API)",
			"provider", c.providerName, "model", model)
	}

	// Set reasoning effort and optional summary. ReasoningSummaryOmitted asks
	// for no summary, the same as leaving it unset.
	effort, err := reasoningEffort(thinkingLevel, req.Effort)
	if err != nil {
		return responsesRequest{}, err
	}
	summary := req.ReasoningSummary
	if summary == llm.ReasoningSummaryOmitted {
		summary = llm.ReasoningSummaryNone
	}
	if c.dialect.keepMaxEffort && (thinkingLevel == llm.ThinkingMax || req.Effort == llm.EffortMax) {
		effort = string(llm.ThinkingMax)
	}
	if effort != "" || summary != llm.ReasoningSummaryNone {
		apiReq.Reasoning = &responsesReasoning{Effort: effort, Summary: string(summary)}
	}

	// Add system message
	if req.System != "" && c.dialect.systemAsInstructions {
		apiReq.Instructions = req.System
	} else if req.System != "" {
		apiReq.Input = append(apiReq.Input, responsesInputMsg{
			Role:    "system",
			Content: req.System,
		})
	}

	// Convert messages
	for _, msg := range req.Messages {
		switch msg.Role {
		case llm.RoleUser:
			if err := c.buildUserMessage(&apiReq, msg); err != nil {
				return responsesRequest{}, err
			}

		case llm.RoleAssistant:
			c.buildAssistantMessage(&apiReq, msg)

		default:
			// System or other roles passed as plain messages
			var textParts []string
			for _, part := range msg.Content {
				if part.Type == llm.ContentText && part.Text != "" {
					textParts = append(textParts, part.Text)
				}
			}
			if len(textParts) > 0 {
				apiReq.Input = append(apiReq.Input, responsesInputMsg{
					Role:    string(msg.Role),
					Content: strings.Join(textParts, "\n"),
				})
			}
		}
	}

	// Convert tools. Responses function definitions are flat objects; the
	// nested {function:{...}} form belongs to Chat Completions and is rejected by
	// /v1/responses.
	info, hasInfo := llm.GetModelInfo(model)
	if len(req.Tools) > 0 && hasInfo && info.NoToolSupport {
		return responsesRequest{}, fmt.Errorf("%s model %q does not support tools", c.providerName, model)
	}
	if len(req.Tools) > 0 {
		for _, tool := range req.Tools {
			params := tool.InputSchema
			if params == nil {
				params = map[string]any{"type": "object"} // valid object, not null
			}
			apiReq.Tools = append(apiReq.Tools, responsesTool{
				Type: "function", Name: tool.Name,
				Description: tool.Description, Parameters: params,
			})
		}
		// The Responses API, like Chat Completions, rejects a tool_choice with no
		// tools. Its forced-tool shape is flatter: {"type":"function","name":…}.
		if len(apiReq.Tools) > 0 {
			apiReq.ToolChoice = toolChoiceWire(req.ToolChoice)
		}
	}

	// Responses structured output lives at text.format, not at the Chat
	// Completions response_format field.
	if rf := req.ResponseFormat; rf != nil {
		format := map[string]any{"type": rf.Type}
		switch rf.Type {
		case llm.ResponseFormatJSONObject:
		case llm.ResponseFormatJSONSchema:
			if len(rf.Schema) == 0 {
				return responsesRequest{}, fmt.Errorf("%s json_schema response format requires a schema", c.providerName)
			}
			name := rf.Name
			if name == "" {
				name = "response"
			}
			format["name"] = name
			format["schema"] = rf.Schema
			format["strict"] = true
		default:
			return responsesRequest{}, fmt.Errorf("%s unsupported response format %q", c.providerName, rf.Type)
		}
		apiReq.Text = &responsesText{Format: format}
	}

	return apiReq, nil
}

// toolChoiceWire maps the neutral ToolChoice onto the OpenAI Responses shape:
// the bare strings "auto"/"none"/"required", or {"type":"function","name":…} to
// force one tool — note the name is top-level here, unlike Chat Completions
// where it nests under "function". Auto is the default and is omitted.
func toolChoiceWire(tc *llm.ToolChoice) any {
	if tc == nil {
		return nil
	}
	switch tc.Mode {
	case llm.ToolChoiceNone:
		return "none"
	case llm.ToolChoiceRequired:
		return "required"
	case llm.ToolChoiceTool:
		return map[string]any{"type": "function", "name": tc.Name}
	default: // ToolChoiceAuto — omit, it is the default
		return nil
	}
}

// buildUserMessage handles user messages: text, images, and tool results.
// Tool results are emitted as function_call_output items (Responses API format).
func (c *Client) buildUserMessage(apiReq *responsesRequest, msg llm.Message) error {
	// Parts keep their order (a label before a document stays before it);
	// textParts is the plain-string form for a message with no media.
	var textParts []string
	var ordered []any
	hasMedia, docIndex := false, 0

	for _, part := range msg.Content {
		switch part.Type {
		case llm.ContentToolResult:
			// Responses API uses function_call_output items, not role="tool" messages
			apiReq.Input = append(apiReq.Input, responsesFunctionCallOutput{
				Type:   "function_call_output",
				CallID: part.ToolResultID,
				Output: part.ToolResultText(),
			})
		case llm.ContentText:
			if part.Text != "" {
				textParts = append(textParts, part.Text)
				ordered = append(ordered, map[string]any{"type": "input_text", "text": part.Text})
			}
		case llm.ContentImage:
			if err := llm.ValidateImageSource(part); err != nil {
				return err
			}
			hasMedia = true
			ordered = append(ordered, map[string]any{
				"type":      "input_image",
				"image_url": fmt.Sprintf("data:%s;base64,%s", part.Source.MediaType, part.Source.Data),
			})
		case llm.ContentDocument:
			// PDFs go as input_file items with the bytes as a data URL. The
			// adapter refused them, so a session that had read a PDF on
			// another provider failed every turn after a handoff (B20).
			if err := llm.ValidateDocumentSource(part); err != nil {
				return err
			}
			if llm.IsTextDocument(part) {
				return fmt.Errorf("%s: text documents are Anthropic-only; send the text as a text part", c.providerName)
			}
			hasMedia = true
			docIndex++
			filename := part.Title
			if filename == "" {
				filename = fmt.Sprintf("document-%d.pdf", docIndex)
			}
			ordered = append(ordered, map[string]any{
				"type":      "input_file",
				"filename":  filename,
				"file_data": fmt.Sprintf("data:%s;base64,%s", part.Document.MediaType, part.Document.Data),
			})
		}
	}

	// With an image or document, the content is a multipart array in the
	// original part order.
	if hasMedia {
		apiReq.Input = append(apiReq.Input, responsesInputMsg{
			Role:    "user",
			Content: ordered,
		})
		return nil
	}

	if len(textParts) > 0 {
		apiReq.Input = append(apiReq.Input, responsesInputMsg{
			Role:    "user",
			Content: strings.Join(textParts, "\n"),
		})
	}
	return nil
}

// buildAssistantMessage handles assistant messages: text content and tool-use
// parts. Tool-use parts are emitted as function_call items (Responses API format).
func (c *Client) buildAssistantMessage(apiReq *responsesRequest, msg llm.Message) {
	var textParts []string

	for _, part := range msg.Content {
		switch part.Type {
		case llm.ContentText:
			if part.Text != "" {
				textParts = append(textParts, part.Text)
			}
		case llm.ContentToolUse:
			// Emit text accumulated so far before the function call
			if len(textParts) > 0 {
				apiReq.Input = append(apiReq.Input, responsesInputMsg{
					Role:    "assistant",
					Content: strings.Join(textParts, "\n"),
				})
				textParts = nil
			}
			// Serialize tool input to JSON string
			inputJSON, err := json.Marshal(toolinput.Object(part.ToolInput))
			if err != nil {
				slog.Debug("failed to marshal tool input", "provider", c.providerName, "tool", part.ToolName, "error", err)
				inputJSON = []byte("{}")
			}
			apiReq.Input = append(apiReq.Input, responsesFunctionCall{
				Type:      "function_call",
				CallID:    part.ToolUseID,
				Name:      part.ToolName,
				Arguments: string(inputJSON),
			})
		}
	}

	// Emit any remaining text
	if len(textParts) > 0 {
		apiReq.Input = append(apiReq.Input, responsesInputMsg{
			Role:    "assistant",
			Content: strings.Join(textParts, "\n"),
		})
	}
}

// =============================================================================
// RESPONSE PARSING
// =============================================================================

// Responses has no finish_reason. Preserve the incomplete detail when present,
// otherwise the response status, before applying the neutral normalization.
func responseStopReasons(resp *responsesResponse) (normalized, raw string) {
	raw = resp.Status
	switch resp.Status {
	case "completed":
		return llm.StopEndTurn, raw
	case "incomplete":
		if resp.IncompleteDetails != nil && resp.IncompleteDetails.Reason != "" {
			raw = resp.IncompleteDetails.Reason
			if raw == "content_filter" {
				return llm.StopRefusal, raw
			}
			if raw != "max_output_tokens" {
				return raw, raw
			}
		}
		return llm.StopMaxTokens, raw
	case "failed":
		return "error", raw
	default:
		return raw, raw
	}
}

func (c *Client) parseResponse(apiResp *responsesResponse) *llm.Response {
	resp := &llm.Response{
		ID:    apiResp.ID,
		Model: apiResp.Model,
	}
	resp.InputTokens, resp.CacheReadTokens = apiResp.Usage.splitInput()
	// Reasoning moves from OutputTokens to ThinkingTokens (billed once).
	resp.OutputTokens, resp.ThinkingTokens = apiResp.Usage.splitOutput()

	resp.StopReason, resp.RawStopReason = responseStopReasons(apiResp)

	// Extract output items
	var contentParts []string
	refused := false
	var thinkingParts []string
	for _, item := range apiResp.Output {
		switch item.Type {
		case "reasoning":
			for _, s := range item.Summary {
				if s.Type == "summary_text" && s.Text != "" {
					thinkingParts = append(thinkingParts, s.Text)
				}
			}
		case "function_call":
			input, err := toolinput.Decode(item.Arguments)
			if err != nil {
				slog.Debug("failed to parse tool input JSON", "provider", c.providerName, "tool", item.Name, "error", err)
			}
			resp.ToolCalls = append(resp.ToolCalls, llm.ToolCall{
				ID:    item.CallID,
				Name:  item.Name,
				Input: input,
			})
			// When tool calls are present, the stop reason should indicate tool use
			resp.StopReason = "tool_use"
		case "message":
			for _, block := range item.Content {
				switch {
				case block.Type == "output_text" && block.Text != "":
					contentParts = append(contentParts, block.Text)
				case block.Type == "refusal" && block.Refusal != "":
					contentParts = append(contentParts, block.Refusal)
					refused = true
				}
			}
		}
	}
	if refused && resp.StopReason == llm.StopEndTurn {
		resp.StopReason = llm.StopRefusal
	}

	if len(thinkingParts) > 0 {
		resp.Thinking = strings.Join(thinkingParts, "\n")
	}
	// Concatenated, as Stream yields them: text blocks are pieces of one
	// answer, and a "\n" between them changed "Hello " + "world".
	resp.Content = strings.Join(contentParts, "")

	return resp
}

// reasoningEffort returns reasoning.effort from the ThinkingLevel or
// Request.Effort; both set must agree. The Responses API has no "max"
// effort, so max sends xhigh, its deepest.
func reasoningEffort(level llm.ThinkingLevel, effort llm.Effort) (string, error) {
	if !effort.Valid() {
		return "", fmt.Errorf("openairesponses: unknown Effort %q", effort)
	}
	fromLevel := ""
	if level != llm.ThinkingNone {
		fromLevel = string(level)
	}
	if effort != "" {
		if fromLevel != "" && fromLevel != string(effort) {
			return "", fmt.Errorf("openairesponses: ThinkingLevel %q conflicts with Effort %q; set one", level, effort)
		}
		fromLevel = string(effort)
	}
	if fromLevel == string(llm.ThinkingMax) {
		fromLevel = string(llm.ThinkingXHigh)
	}
	return fromLevel, nil
}
