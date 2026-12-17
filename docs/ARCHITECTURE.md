# rho/llm — Architecture

> **Status:** Reflects the current implementation as of December 2026 (v0.21.1).

---

## 1. Overview

`github.com/bds421/rho-llm` is a Go package providing a **unified, provider-agnostic LLM client interface** that covers twenty-three providers (37 preset names including aliases, regional endpoints and opt-in APIs) across five distinct wire protocols (`anthropic`, `gemini`, `gemini_interactions`, `openai_compat`, `openai_responses`).

**Key capabilities:**
- Single `Client` interface for all providers and protocols
- Streaming via Go 1.23 `iter.Seq2[StreamEvent, error]` iterators
- Tool use / function calling
- Image/vision support (base64 images in all four protocol adapters)
- Document/PDF support (`ContentDocument`: native on Gemini/Anthropic, the host's own part on OpenAI-compatible)
- Extended thinking (Anthropic extended thinking, Gemini `thought_signature`)
- Serializable conversations (`Conversation`) + a stateful `Session` driver with **cross-provider handoff** (`SwitchProvider`, `NormalizeForModel`); pluggable persistence (`Store`: `MemoryStore`/`FileStore`)
- Structured output (JSON mode / JSON schema) on OpenAI-compatible, OpenAI Responses, Gemini and Anthropic (`output_config.format`, json_schema only); typed `Request.Effort` (Anthropic `output_config.effort`, Responses `reasoning.effort`); tool-call validation; fine-grained streaming boundaries (`StreamWithBoundaries`)
- Registered `ModalityClient` adapters for embeddings, image generation, speech,
  and transcription; OpenAI-compatible and Gemini modality drivers
- Multi-vendor `BatchClient` (OpenAI Files+Batches, Anthropic Message Batches, Gemini Batch)
- OpenAI Realtime session surface (`OpenRealtimeSession`) with injectable dialer
- A `MockClient` test double and model/provider discovery (`Models`/`Providers`)
- Auth pool rotation with exponential backoff and per-profile cooldown
- Structured error types enabling reliable retry classification
- Cost estimation from per-model pricing data
- Privacy-safe request/response logging middleware

---

## 2. Package Structure

```
github.com/bds421/rho-llm/
├── types.go          # Core types: Message, Request, Response, StreamEvent, Client interface
├── config.go         # Config struct + DefaultConfig()
├── provider.go       # Provider presets, protocol resolution, URL/auth resolution
├── registry.go       # ModelRegistry, ModelAliases, cost estimation, ResolveModelAlias()
├── register.go       # RegisterProvider() + provider factory registry
├── modalityregister.go # RegisterModalityDriver() + modality registry
├── batch.go          # BatchClient interface + BatchItem/BatchResult/BatchHandle (async, serializable)
├── batchregister.go  # RegisterBatchProvider() + batch driver registry (parallels register.go)
├── factory.go        # NewClient() / NewModalityClient() / NewBatchClient()
├── conversation.go      # Conversation (serializable transcript) + Usage + versioned JSON
├── session.go           # Session (concurrency-safe driver) + provider handoff (SwitchProvider)
├── normalize.go         # NormalizeForProvider/NormalizeForModel() — transcript translation
├── servertools.go       # ServerTool (web search), Citation, server tool results, ServerToolUsage, UsageIteration
├── pauseturn.go         # ContinuePausedTurn() + ErrNotPaused (pause_turn continuation)
├── store.go             # Store interface + MemoryStore / FileStore (conversation persistence)
├── streamevents.go      # StreamWithBoundaries() — fine-grained block events
├── mock.go              # MockClient test double + faux builders
├── discovery.go         # Models() / ModelsByProvider() / Providers()
├── simple.go            # CompleteSimple / StreamSimple
├── validate.go          # ValidateToolCall() against a tool's InputSchema
├── capabilities.go      # Provider-neutral modality types/interfaces/validation
├── oauth.go             # OAuth 2.0 device-flow helpers (RFC 8628)
├── transport.go         # Shared HTTP plumbing: bounded reads + APIError construction
├── pool.go              # AuthPool + PooledClient (rotation + retry for Complete and Stream pre-data failures)
├── retrypolicy.go       # RetryPolicy (configurable exponential backoff with jitter) + RetryHook
├── retrybudget.go       # RetryBudget, Retry-After parsing (MaxRetryAfter), ctx-deadline backoff check, DefaultHTTPMaxAttempts
├── usage.go             # UsageEvent, UsageHook / ContextUsageHook — per-attempt modality usage + cost events
├── fallback_modality.go # NewFallbackModalityClient(WithPolicy) + FailoverPolicy (model/provider failover)
├── circuitbreaker.go    # CircuitBreaker (3-state: closed → open → half-open)
├── middleware.go        # LoggingClient decorator
├── errors.go            # APIError type + Is*() helpers
├── <concept>_test.go    # Tests by concept, named after the source they cover (package-internal ones <concept>_internal_test.go; fixtures_test.go holds shared fakes); live_*_test.go need API keys
│
└── provider/                        # Provider adapters (database/sql driver pattern)
    ├── all.go                       # Blank-imports all sub-packages
    ├── anthropic/anthropic.go       # Native Anthropic API adapter
    ├── anthropic/blocks.go          # Response blocks ⇄ parts (server tools, citations, raw replay)
    ├── anthropic/streamblocks.go    # Streamed blocks assembled into the same ordered parts
    ├── anthropic/servertools.go     # ServerTool wire encoding (sorted keys, cache-stable)
    ├── anthropicbatch/              # Anthropic Message Batches driver
    ├── gemini/gemini.go             # Native Google Gemini API adapter (+ modality)
    ├── geminibatch/                 # Gemini Batch driver (completion + embeddings)
    ├── openaicompat/                # OpenAI-compatible chat + modality adapter
    ├── openairesponses/responses.go # OpenAI Responses API adapter (GPT-5 reasoning); dialect.go = Perplexity Agent API
    └── openaibatch/openaibatch.go   # OpenAI Batch API driver (async; Files + Batches REST)
```

Provider implementations register themselves via `init()` using
`llm.RegisterProvider()`, `llm.RegisterModalityDriver()`, and/or
`llm.RegisterBatchProvider()`. Consumers that construct clients or invoke pure
adapter encodability validation must add a blank import:
`_ "github.com/bds421/rho-llm/provider"`.

---

## 3. Architecture Overview

```
                      ┌────────────────────────────────┐
                      │  Application / Service         │
                      └───────────────┬────────────────┘
                                      │ llm.NewClient(cfg)
                                      │ llm.NewClientWithKeys(cfg, keys)
                                      ▼
                      ┌────────────────────────────────┐
                      │         factory.go             │
                      │  → always newPooledClient()    │
                      └──────────────┬─────────────────┘
                                     │
                                     ▼
                      ┌──────────────────────────────┐
                      │       PooledClient            │
                      │  (retry + rotation + circuit  │
                      │   breaker + retry hooks)      │
                      └──────────────┬────────────────┘
                                 │ wraps N SingleClients (1 per key)
                                 ▼
         ┌─────────────────────────────────────────────────┐
         │               Protocol Adapters                 │
         │  ┌──────────────┐ ┌──────────┐ ┌─────────────┐  │
         │  │ anthropic.go │ │gemini.go │ │openai_compat│  │
         │  │  (native)    │ │(native)  │ │  .go        │  │
         │  └──────────────┘ └──────────┘ └─────────────┘  │
         │                                  ↑ used by:     │
         │                                  │ openai, xai  │
         │                                  │ grok, groq   │
         │                                  │ cerebras     │
         │                                  │ mistral      │
         │                                  │ openrouter   │
         │                                  │ ollama, vllm │
         │                                  │ lmstudio     │
         └─────────────────────────────────────────────────┘
                       │
            (optional) │ cfg.LogRequests = true
                       ▼
         ┌─────────────────────────────────────────────────┐
         │          LoggingClient (middleware.go)          │
         │  Wraps any Client — logs metadata only,         │
         │  no message content                             │
         └─────────────────────────────────────────────────┘

### The Layers

The architecture is structured like an onion, sharply isolating concerns:

1. **Outer Layer:** Unified Types & Interfaces (`types.go`).
2. **Middle Layer:** Logging Middleware (`middleware.go`) wrapping the...
3. **Core Resilience Layer:** `PooledClient` and `AuthPool` (`pool.go`) handling circuit-breaking, failover routing, and thread-safe lock synchronization, which finally wraps the...
4. **Raw Translators:** Vendor-specific adapters making the raw network calls over native `http.Client`s.

---

## 4. Core Types (`types.go`)

### Client Interface

```go
type Client interface {
    Complete(ctx context.Context, req Request) (*Response, error)
    Stream(ctx context.Context, req Request) iter.Seq2[StreamEvent, error]
    Provider() string
    Model() string
    Close() error
}
```

All concrete adapters (`anthropic.Client`, `gemini.Client`, `openaicompat.Client`) implement this interface. `PooledClient` and `LoggingClient` also implement it as decorators.

### Message Model

```
Message
  ├── Role: Role (RoleUser | RoleAssistant | RoleSystem)
  └── Content: []ContentPart
        ├── {Type: ContentText, Text: "..."}
        ├── {Type: ContentImage, Source: ImageSource{base64, media_type}}
        ├── {Type: ContentDocument, Document: DocumentSource{base64, media_type}}
        ├── {Type: ContentToolUse, ToolUseID, ToolName, ToolInput, ThoughtSignature}
        ├── {Type: ContentToolResult, ToolResultID, ToolResultContent, IsError}
        ├── {Type: ContentServerToolUse, ToolUseID, ToolName, ToolInput, ProviderBlock}
        ├── {Type: ContentServerToolResult, ToolResultID, BlockType, WebSearchResults | ServerToolError, ProviderBlock}
        └── {Type: ContentProviderBlock, BlockType, ProviderBlock}
```

**Server tools (v0.12.0, `servertools.go`).** `Request.ServerTools` declares
provider-run tools (Anthropic web search). The Anthropic adapter returns the
assistant content as `Response.Parts`, one part per wire block in order; each
server part keeps the block as received in `ProviderBlock` (compact JSON), and
each text citation its `Citation.Raw`, which the adapter replays verbatim, so a
turn goes back unchanged — the documented `pause_turn` continuation
(`ContinuePausedTurn`, `Session.Continue`). Server tool definitions encode as
sorted-key objects, so the `tools` prefix is byte-identical across requests
(prompt cache). Other adapters reject `ServerTools`; `NormalizeForProvider`
drops server parts and citations on a handoff. `Usage.Cost` prices
`ServerToolUse.WebSearchRequests` and, when present, `Response.Iterations` per
iteration at each iteration's model.
Thinking blocks are replayed as received (empty text included) to the same
provider; `Response.StopDetails` carries Anthropic `stop_details`; cache markers
take a `CacheTTL` (`1h`), and `CacheCreation1hTokens` is priced at the 1-hour
write rate.

`ContentImage` parts are fully implemented across all four protocol adapters.
Each adapter validates images via `ValidateImageSource()` and serializes to its
native wire format: Anthropic uses inline `image` blocks with a `source` object;
Gemini uses `inlineData` parts; OpenAI-compatible uses `image_url` data URIs; and
OpenAI Responses uses `input_image`. Supported media types: `image/jpeg`,
`image/png`, `image/gif`, `image/webp`.

`ContentDocument` parts carry inline PDFs (base64), validated via `ValidateDocumentSource()`. Gemini serializes them as `inlineData` and Anthropic as native `document` blocks (both parse the PDF text layer); OpenAI-compatible adapters pick the host's part from `provider/openaicompat/compat.go` (`documents`): a `file` part (`filename`, `file_data` data URL; OpenAI, OpenRouter and unknown hosts), `document_url` with the data URL on Mistral, and a refusal on xAI, whose Chat Completions takes no files. No host reads a PDF sent as an `image_url` data URI. The OpenAI Responses adapter sends them as `input_file` items (`file_data` data URL, `filename` from `ContentPart.Title`). Supported media types: `application/pdf`. Anthropic also takes plain-text documents (`DocumentSourceText`, `text/plain`, the text as `Data`) with optional `ContentPart.Title` / `Context`; the other adapters refuse them.

`ThoughtSignature` on `tool_use` parts is a Gemini 3 requirement — the model returns an opaque signature that must be echoed back in the corresponding `tool_result` message. The adapters handle this automatically.

### Stream Events

An Anthropic stream that breaks after `message_start` yields its error together with an `EventError` carrying the usage and content received so far; `Session.Stream` passes it on without recording the turn. `StreamAccumulator` is the one fold from events to a `Response` (used by `Session.Stream`, the mock and `CollectStream`).

```go
type StreamEvent struct {
    Type EventType // EventContent | EventToolUse | EventThinking | EventDone | EventError

    Text     string     // content
    ToolCall *ToolCall  // tool_use
    Thinking string     // thinking (Anthropic extended thinking)

    InputTokens    int    // usage / done: UNCACHED input only (-1 = not reported)
    OutputTokens   int    // usage / done (-1 = not reported)
    ThinkingTokens int    // Gemini + openai_responses (v0.9.5): reasoning tokens, separate from OutputTokens
    StopReason     string // done: "end_turn" | "tool_use" | "max_tokens"
    RawStopReason  string // provider's original reason, when available

    CacheCreationTokens int // Anthropic: tokens written to cache (EventDone); disjoint from InputTokens
    CacheReadTokens     int // Anthropic/Gemini/OpenAI-style: tokens read from cache (EventDone); disjoint from InputTokens

    ServerToolUse ServerToolUsage  // done: billed server tool calls (Anthropic)
    Iterations    []UsageIteration // done: usage.iterations (Anthropic), when sent
    Parts         []ContentPart    // done: the assembled turn, as Response.Parts
    ContainerID   string           // done: provider container (code execution)
    Part          *ContentPart     // EventServerTool: server tool call or result
    Citation      *Citation        // EventCitation: a citation on the current text block
    Model         string           // done: the answering model (Anthropic message_start); also on a partial EventError

    Error        string // error
}
```

**Token counts:** In streaming, token counts are `-1` (`TokensNotReported`) if the provider didn't report them (connection dropped, provider quirk). This distinguishes "not reported" from a legitimate "zero tokens" response. All four adapters honor this — including Gemini, whose `usageMetadata` is now decoded through a pointer so an absent block reports `-1` rather than a fake `0`.

**Completion is explicit (v0.4.0):** every stream terminates in exactly one of two ways — an `EventDone` (stop reason + final usage) or an error. If the connection closes mid-turn without the wire protocol's final event (`message_delta` / a `finishReason` / `[DONE]` / `response.completed`), the adapter yields an explicit error wrapping `io.ErrUnexpectedEOF` instead of ending silently, so a truncated turn is never mistaken for a complete one — and `PooledClient` can classify the pre-data case as retryable. An explicit `[DONE]` without a `finish_reason` (a known local-server quirk) still synthesizes a stop reason rather than erroring.

---

## 5. Provider & Protocol Resolution (`provider.go`, `factory.go`)

### Protocol Routing

Four wire protocols are supported:

| Protocol | Adapters | Notes |
|---|---|---|
| `anthropic` | `AnthropicClient` | Native SSE streaming, `x-api-key` header |
| `gemini` | `GeminiClient` | Native REST + SSE, `x-goog-api-key` header |
| `gemini_interactions` | `geminiinteractions.Client` | Opt-in (`gemini-interactions` preset): Gemini Interactions API, see section 11 |
| `openai_compat` | `OpenAICompatClient` | Standard `/chat/completions` with SSE streaming |
| `openai_responses` | `OpenAIResponsesClient` | OpenAI `/responses` for GPT-5 reasoning-effort control (auto-selected for `ResponsesAPI` models) |

Protocol selection happens in `factory.newSingleClient()` via `ResolveProtocol(cfg)`:

```
cfg.Provider ──→ Presets lookup ──→ preset.Protocol
                     │
                     ↓ (not found)
                cfg.BaseURL set? ──→ "openai_compat"
                     │ (not set)
                     ↓
                "openai_compat" (fallback)
```

### Provider Presets

Each known provider has a `ProviderPreset`:
```go
type ProviderPreset struct {
    BaseURL    string // Default API endpoint
    AuthHeader string // "Bearer" or "" (no auth)
    Protocol   string // Wire protocol
}
```

`Config.BaseURL` and `Config.AuthHeader` always take precedence, enabling proxy routing and custom deployments. Unknown providers (not in presets) **must** set `BaseURL` — without it, `NewClient` returns an error to prevent typos from silently defaulting to an incorrect endpoint.

---

## 6. Factory (`factory.go`)

```
NewClient(cfg)
    └── NewClientWithKeys(cfg, []string{cfg.APIKey})
            └── newPooledClient(cfg, keys)  // All clients get retry/backoff
                    ├── AuthPool (1 profile, even if APIKey is empty)
                    └── clientFunc:
                          ├── ResolveProtocol(cfg)
                          ├── getProviderFactory(protocol)
                          │     "anthropic"    → anthropic.New(cfg)
                          │     "gemini"       → gemini.New(cfg)
                          │     "openai_compat"→ openaicompat.New(cfg)
                          └── cfg.LogRequests? → WithLogging(client)
```

All chat clients — including keyless local providers (Ollama, vLLM, LM Studio)
— go through `PooledClient` to get exponential backoff on transient errors (429,
503, 502). `NewClient` always delegates to `NewClientWithKeys`, and
`NewClientWithKeys` with a nil/empty key slice falls back to `cfg.APIKey` rather
than bypassing the pool.

### Modality factory

```
NewModalityClient(cfg)
    ├── resolve exact model + protocol
    ├── CheckBaseURL(cfg)
    ├── getModalityDriver(protocol)
    ├── driver.New(cfg) → durable protocol client
    └── capabilityValidatedModalityClient
```

`ModalityClient` exposes embeddings, image generation, speech synthesis, and
transcription without placing any OpenAI endpoint or format vocabulary in the
root package. The OpenAI-compatible driver is registered next to its chat
driver and implements those operations on the same concrete `openaicompat.Client`.
The Gemini driver implements embeddings, image generation and transcription;
transcription sends the audio as `inlineData` to `generateContent` with a
verbatim-transcript instruction, because Gemini chat models are natively
audio-capable and Google has no separate transcription endpoint on this API.
`NewFallbackModalityClient` chains deployments (`fallback_modality.go`): it
fails over only on provider failures (APIError or transport error), forces
`DisableRetries` on every deployment but the last so failover is immediate, and
wraps the last attempt's error so classification reflects the final outcome.
**Usage reporting (v0.9.2, `usage.go`):** after validation passes,
`capabilityValidatedModalityClient` runs each provider call through
`observeModality`, which puts a per-call recorder in the context, measures
latency and, when `Config.UsageHook` and/or `Config.UsageHookCtx` (v0.9.5: same
event plus the caller's ctx, for per-request attribution) is set, delivers one
`UsageEvent` per attempt (failed ones included). Usage follows the chat
cache-token contract: `InputTokens` is uncached, `CacheReadTokens` (v0.9.5) the
disjoint cached share. Adapters push provider-reported counts with
`ReportModalityUsage(ctx, ModalityUsage)`; they parse usage fields leniently
(raw JSON, malformed → zero) so accounting can never fail a transcript, and the
recorder drops negatives and caps the audio share at the input total. Cost comes
from `EstimateCost`, extended with `AudioInputTokens`/`AudioSeconds` priced at
`ModelInfo.AudioInputPricePer1M`/`AudioPricePerMinute` (0 = unknown, never the
text rate). The fallback client tags each attempt's context with its chain
position (`Attempt`, `Fallback`) and gives fallbacks without a hook the
primary's. Hook panics are recovered and logged without the event payload.
Audio container sniffing (`AudioMediaTypeFromSignature`) lives in the root
package so every driver applies the same declared-vs-actual media-type check.
Dedicated Gemini transcription models (`gemini-transcribe-1`, `gemini-3.5-transcribe`) take audio only;
the driver detects them from registry capabilities (transcription without chat)
and moves language and `Vocabulary` into `audioTranscriptionConfig`. On the
OpenAI-compatible adapter, xAI is special-cased to its `/stt` endpoint with
`keyterm` fields.
Each constructed modality client retains one `SafeHTTPClient` until `Close`, so
workers reuse connections instead of constructing a transport per dispatch.

Before every network effect, the factory wrapper performs generic structure and
reviewed-capability validation, then delegates pure encodability validation to
the registered driver. Provider-specific URL paths, JSON/multipart bodies,
output format tokens, and response parsing remain in that driver. Network calls
use `DoHTTP`, giving remote and local deployments the same explicit proxy,
retry-hook, backoff, caller-cancellation, bounded-read, and classified-error
behavior. Credential rotation/circuit breaking remain chat-pool concerns; a
modality client represents one exact deployment credential owned by its worker.

**Retry model (v0.9.5, `transport.go` + `retrybudget.go`):** `DoHTTP` makes
`DefaultHTTPMaxAttempts` (3) attempts, lowered by a smaller `Config.MaxRetries` — the
same rule as a single-key chat client. Backoff is `RetryPolicy.Delay`,
stretched to a parsed `Retry-After`/`retry-after-ms` (clamped to
`MaxRetryAfter`); `Config.RetryBudget` stops before a sleep that would overrun
it, and so does a sleep that would reach the `ctx` deadline
(`sleepOutlastsDeadline`) — the last error/response is returned instead of
`context.DeadlineExceeded`. `DoHTTPWithOptions(…, HTTPCallOptions{NonIdempotent: true})` marks creates
(Anthropic/Gemini batch submit, image generation, speech synthesis): they are
resent only after 429/503 or a dial/DNS/proxy-connect failure — never after
408/500/502/504 or a post-send transport error, which may follow a committed
job. OpenAI batch creates keep `DisableRetries` (single attempt).

**Streaming transport (v0.9.5, `config.go`):** adapters stream through
`NewStreamingHTTPClient(httpClient, cfg)`: the same transport (pool, proxy, TLS
floor, redirect stripping) with no `http.Client.Timeout` — which covers the
whole body and used to kill streams longer than `Config.Timeout` — and an idle
watchdog that fails a body silent for more than `Timeout` with
`StreamIdleTimeoutError` (a `net.Error` timeout). `NewSafeHTTPClient`'s
transport carries dial/TLS-handshake/`ResponseHeaderTimeout` bounds (each
≤ `Timeout`; TLS handshake ≤ 10s) and a 90s `IdleConnTimeout`, so a stream
still fails fast when the server never answers. The watchdog counts bytes:
Anthropic's `ping` events keep a long thinking turn alive, but Gemini and the
Responses API can reason silently, so callers raise `Timeout` for silent long
reasoning.

**Fallback policy (v0.9.5):** `NewFallbackModalityClientWithPolicy` takes a
`FailoverPolicy func(ctx, err) bool`; nil = `FailoverAnyProviderError` (the
`NewFallbackModalityClient` behaviour). `FailoverTransientOnly` is the
recommended policy when a rejected payload must not reach a second vendor.
Caller cancellation always stops the chain regardless of policy.

Image geometry/count/format, voice, and language are request values authored by
the application. Rho does not choose preferred values or impose product-level
image limits; it only rejects structurally invalid or unencodable combinations.
Canonical base64 plus signature/MIME agreement is required for inline image/PDF
inputs, and supported transcription audio signatures are checked before upload.

---

## 7. Auth Pool & Rotation (`pool.go`)

### AuthPool

`AuthPool` maintains an ordered list of `*AuthProfile` entries (one per API key). It uses **round-robin selection** with health-based skipping.

**Key format:** Keys can include a custom BaseURL using `API_KEY|BASE_URL`:
```go
keys := []string{
    "sk-primary",                          // Uses config BaseURL
    "sk-backup|https://proxy.example.com", // Uses custom endpoint
}
```

`NewAuthPool` parses each key at the `|` separator and populates `AuthProfile.APIKey` and `AuthProfile.BaseURL` accordingly. The `clientFunc` receives the full `AuthProfile` so it can use both fields.

```
GetAvailable():
  1. Try current profile → if available, mark used & return
  2. Rotate forward until available profile found
  3. If all in cooldown → return error with "next available in Xm"
```

Cooldown durations are error-type-dependent (configurable via `Config`):

| Error | Default Cooldown | Config Field |
|---|---|---|
| Rate limit (429) | 60 s | `CooldownRateLimit` |
| Overloaded (503) | 30 s | `CooldownOverload` |
| Any other retryable | 10 s | `CooldownDefault` |

### PooledClient

`PooledClient` wraps N single-provider clients (one per API key), all sharing the same `AuthPool`. All clients — including keyless local providers — go through `PooledClient` for retry/backoff on transient errors. On failure:

```
Complete():
    loop (maxRetries = clamp(pool.HealthyCount(), 3, MaxRetries or 10)):  // Min 3
        0. Circuit breaker gate: if open → return ErrCircuitOpen immediately
        1. Call current client
        2. Success → MarkSuccess(), breaker.RecordSuccess(), return
        3. Non-retryable, non-auth error (400) → return immediately
        4. Auth error (401/403) OR retryable error (429/503/502):
             a second 403 for the same request → return it (request-scoped)
             breaker.RecordFailure() (exempt: auth errors, and 429 while
               another healthy key exists — both are about the key)
             MarkFailed(err):
               - 401: IsHealthy = false (permanent)
               - 403: five-minute cooldown
               - Others: cooldown (temporary, configurable)
             DisableRetries → return here (failure already recorded)
             rotateClient() → GetAvailable() → create new single client
             if rotation fails:
               - Auth error → return immediately (dead key is dead)
               - Final attempt → stop (no sleep after the last attempt)
               - Transient error → backoff → sleep, rotate to the key that
                 recovered (else the same client) and retry, where
                 backoff = soonest-key cooldown when >1 healthy key (all cooling),
                           else retryPolicy.Delay(attempt) (single key, v0.9.5),
                 stretched to APIError.RetryAfter (≤ MaxRetryAfter = 60s);
                 if Config.RetryBudget can't fit the backoff, or now+backoff
                 reaches the ctx deadline → return last error
             if rotation succeeds and the budget is already spent → return last error

Stream():
    loop (maxRetries = clamp(pool.HealthyCount(), 3, MaxRetries or 10)):
        0. Circuit breaker gate: if open → return ErrCircuitOpen immediately
        1. Start streaming from current client
        2. If error BEFORE any event yielded (firstEvent == true):
             a. Non-retryable, non-auth error → return immediately
             b. Auth or retryable error → breaker.RecordFailure(), MarkFailed(err), rotateClient():
                  - rotation fails + auth error → return immediately
                  - rotation fails + transient → same backoff/budget rule as Complete & retry
                  - rotation succeeds → retry with new client
        3. If error AFTER events yielded (firstEvent == false):
             → pass through to caller (no retry — would duplicate content)
        4. Stream completes → MarkSuccess(), breaker.RecordSuccess(), return
```

**Caller cancellation (v0.4.0):** before marking a key failed or recording a breaker failure, both `Complete` and `Stream` check `ctx.Err()`. A request aborted by the caller's context surfaces through net/http as a `*url.Error` that satisfies `net.Error` — without this check it looked like a transient provider failure, so a cancelled request would cool down a healthy key and trip the breaker. Caller cancellation now returns immediately, touching neither key nor breaker health. The HTTP client's own timeout (`context.DeadlineExceeded`) is *not* exempted — it remains a retryable transient failure. TLS certificate-verification failures are classified non-retryable (no retry can fix endpoint identity).

**Auth error handling:** When a 401 occurs, the key is marked permanently unhealthy (`IsHealthy = false`), not just put in cooldown. A 403 rests the key for five minutes instead: it is often request-scoped, and a second 403 for the same request is returned without rotating further. If rotation fails because no healthy keys remain, the error returns immediately — no point backing off with a dead key.

**Pre-data vs mid-stream retry:** A stream that fails on the initial HTTP connection (429/503 before any SSE events) is functionally identical to a failed `Complete` — no data has reached the caller, so retry with rotation is safe. Once any event has been yielded via `for-range`, retrying would replay content from scratch with no way for the caller to detect duplication, so mid-stream errors pass through immediately.

`rotateClient()` does NOT close the replaced client — doing so would race with in-flight requests still holding a reference. Orphaned clients are garbage collected; their `Close()` method (which drains idle HTTP connections via `CloseIdleConnections()`) is called by the `refCountedClient` mechanism when the last reference is released.

**`Close()` limitation:** The `Close()` methods on all four protocol adapters call `httpClient.CloseIdleConnections()`, which only drains idle connections. Active streaming connections are not forcefully terminated — they are cleaned up by context cancellation or HTTP timeout. This is the correct Go pattern: `http.Client` has no API for forceful connection termination. To cleanly abort an in-progress stream, cancel the context passed to `Stream()`.

**Thundering herd prevention:** When 50 goroutines hit a 429 simultaneously, naive single-checked locking would let all 50 create new clients. `PooledClient` uses double-checked locking with a dedicated `rotateMu` mutex:

```go
func (pc *PooledClient) rotateClient(failedName string) error {
    pc.rotateMu.Lock()         // Gate: only one goroutine enters at a time
    defer pc.rotateMu.Unlock()

    pc.mu.RLock()
    currentName := pc.activeName
    pc.mu.RUnlock()

    if currentName != failedName {
        return nil             // Another goroutine already rotated
    }
    // ... create new client ...
}
```

Goroutine 1 rotates; goroutines 2-50 block at `rotateMu.Lock()`, then short-circuit when they see `currentName != failedName`.

### Retry Policy (`retrypolicy.go`)

`RetryPolicy` provides configurable exponential backoff with jitter. The `DefaultRetryPolicy` matches the original hardcoded behavior (1s base, 30s cap, 2x factor, ±25% jitter).

```
attempt 0: base × 2⁰ = ~1s  (0.75–1.25s)
attempt 1: base × 2¹ = ~2s  (1.50–2.50s)
attempt 2: base × 2² = ~4s  (3.00–5.00s)
attempt 3: base × 2³ = ~8s  (6.00–10.0s)
...capped at maxDelay (default 30s)
```

All parameters are configurable through `Config.RetryPolicy`: `BaseDelay`,
`MaxDelay`, `Factor`, and `Jitter`. `RetryPolicy.Delay` is the single public
backoff calculation; no compatibility wrapper is retained.

### Circuit Breaker (`circuitbreaker.go`)

Port of kit's 3-state machine, zero external dependencies:

```
CircuitClosed ──(threshold consecutive failures)──→ CircuitOpen
CircuitOpen   ──(cooldown elapsed, 1 probe)───────→ CircuitHalfOpen
CircuitHalfOpen ──(probe success)─────────────────→ CircuitClosed
CircuitHalfOpen ──(probe failure)─────────────────→ CircuitOpen
```

- **Nil-safe:** all methods are no-ops on nil receiver (circuit always allows)
- **Thread-safe:** `sync.Mutex` protects all state transitions
- **Callback-safe:** `WithOnStateChange` callbacks are invoked outside the mutex, so they may safely call back into the circuit breaker
- **Auth-aware:** the optional `WithSuccessPredicate` lets `Execute` exclude an error class (e.g. auth errors) from failure counting. The `PooledClient` doesn't use it — it drives the breaker manually and applies the auth exemption inline (bad key ≠ broken endpoint) — so no dead predicate is wired on the pool's breaker.
- **Fail-fast on open:** when the circuit is open, `Complete` and `Stream` return `ErrCircuitOpen` immediately instead of burning retry iterations
- **No half-open wedge (v0.4.0):** a half-open probe admits one request and rejects the rest until it reports back. If that probe is abandoned (iterator dropped, goroutine died) without recording success or failure, a fresh probe is admitted after another cooldown elapses rather than wedging the circuit half-open forever.
- **Probe re-arm (Unreleased):** a probe whose outcome is non-diagnostic — the caller cancelled, or it drew a client-side error (400) that says nothing about endpoint health — is re-armed immediately (`ReleaseProbe`) instead of stranding other traffic for an extra cooldown. Re-arming is probe-identity-scoped (`allow()` hands back a probe token; `ReleaseProbe(token)` re-arms only that exact probe), so a stale cancel/error from a superseded or never-admitted request can't reset an unrelated goroutine's in-flight probe.
- Enabled by default via `DefaultConfig()` with threshold=5, cooldown=30s

### Retry Hook (`retrypolicy.go`)

`RetryHook` is a `func(RetryEvent)` callback fired during retry lifecycle events:

| Event Type | When |
|---|---|
| `RetryAttemptFailed` | An attempt returned a retryable error |
| `RetryRotating` | Pool is rotating to a different auth profile |
| `RetryBackingOff` | Client is sleeping before next attempt |
| `RetryCircuitOpen` | Circuit breaker rejected an attempt |
| `RetryExhausted` | All retry attempts exhausted |

---

## 8. Structured Errors (`errors.go`)

All adapters produce `*APIError` instead of opaque `fmt.Errorf` strings:

```go
type APIError struct {
    StatusCode int    // HTTP status
    Message    string // Response body
    Provider   string
    Retryable  bool
    RetryAfter time.Duration // v0.9.5: parsed Retry-After hint (≤ MaxRetryAfter), 0 if absent
}
```

Classification helpers use `errors.As()`:

| Helper | Condition |
|---|---|
| `IsRateLimited(err)` | StatusCode == 429 |
| `IsOverloaded(err)` | StatusCode == 503 or 529 (Anthropic `overloaded_error`) |
| `IsAuthError(err)` | StatusCode == 401 or 403 |
| `IsContextLength(err)` | `ErrInputDropped` (a completed turn with far fewer input tokens than the request's text, `inputdrop.go`; the Responses adapter checks it), StatusCode 413, or another 4xx (not 429) / status-less stream error whose text matches one of ~25 overflow phrases (OpenAI, Anthropic, Gemini, xAI, Groq, OpenRouter, Together, llama.cpp, LM Studio, MiniMax, Kimi, DashScope, Z.ai), unless it reads as rate limiting |
| `IsQuotaExhausted(err)` | a 429 naming an exhausted quota or budget (`insufficient_quota`, "quota exceeded", Z.ai code 1308, …), or any response whose `Retry-After` exceeds `MaxRetryAfter`; not retryable on that key |
| `IsRetryable(err)` | `APIError.Retryable == true` (429, 503, 529, 500, 502, 504, 408), overridden by the provider's `x-should-retry` header |

`ErrorFromResponse` applies the provider's retry advice on top of the status
rule: `x-should-retry: true|false` (OpenAI, Anthropic) decides retryability, and a
`Retry-After` beyond `MaxRetryAfter` (60s) makes the error non-retryable and
quota-exhausted, since a retry inside the cap would come too early. `DoHTTP`
honours the same two headers. A key pool treats a quota-exhausted error like a
403: the key rests for five minutes, the pool tries the next key, and it gives up
without backoff when no other key is healthy; such errors do not count against
the circuit breaker.

`NewAPIErrorFromStatus()` is the shared constructor used by all adapters to map HTTP responses to the appropriate `*APIError` subtype.

---

## 9. Model Registry (`registry.go`)

Three data structures:

```
ModelRegistry    map[string]ModelInfo     — full model metadata, keyed by model ID
ModelAliases     map[string]string        — short alias → full model ID
DefaultModels    map[string]string        — provider → default model ID
```

`ModelInfo` fields:
```go
type ModelInfo struct {
    ID, Provider         string
    MaxTokens            int     // Model output limit (0 = use config)
    ContextWindow        int     // Max input tokens
    InputPricePer1M      float64 // USD pricing
    OutputPricePer1M     float64
    CacheWritePricePer1M float64 // Anthropic: per 1M cache creation tokens (0 = no write surcharge)
    CacheReadPricePer1M  float64 // per 1M cache-read input tokens (0 = unknown: billed at InputPricePer1M)
    SupportsThinking     bool    // API-controlled thinking budgets (Anthropic)
    ThoughtSignature     bool    // Gemini 3: must echo thought_signature in tool results
    Thinking             bool    // Intrinsic reasoning models (DeepSeek, Grok)
    NoToolSupport        bool    // Model lacks function calling capabilities
    Label                string  // Short display name
}
```

### Thinking & Reasoning (Semantic Capabilities)

Different LLM providers implement chain-of-thought reasoning in fundamentally different ways. The registry abstracts these semantic capabilities:

1. **API-Controlled Reasoning (`SupportsThinking: true` or `ResponsesAPI: true`)**
   `ThinkingLevel` maps to a token budget or effort according to the model and
   protocol. Anthropic, Gemini, and OpenAI Responses support requesting reasoning
   for reviewed models. The OpenAI-compatible Chat Completions adapter sends
   `ThinkingLevel` in each host's own dialect, read from a per-host table
   (`provider/openaicompat/compat.go`, detected from the provider name, else the
   BaseURL): `reasoning_effort` (OpenAI, Groq, Fireworks, DeepInfra, Cerebras,
   NVIDIA, vLLM, Ollama, LM Studio), `thinking:{type:enabled}` plus
   `reasoning_effort` (DeepSeek), `reasoning_effort` (Kimi K3) or
   `thinking:{type:enabled}` (older Kimi, Z.ai), `enable_thinking` (DashScope),
   `reasoning:{effort}` (OpenRouter), `reasoning:{enabled}` (Together). The level
   name goes out as the effort and the host validates it; with no level nothing is
   sent. A host without a documented control (Mistral, Cohere, xAI, MiniMax,
   Perplexity, unknown hosts) refuses the level. Reasoning is read from
   `reasoning_content` or `reasoning`, and the field it came in is kept as
   `ReasoningField` so a host that takes reasoning back (DeepSeek, Kimi, Z.ai,
   DashScope, MiniMax, OpenRouter, Together, Fireworks) gets it on later
   assistant turns under the same name; DeepSeek also gets `reasoning_content: ""`
   on assistant turns without reasoning. All four adapters parse reasoning output
   where available.

   **Thinking block binding (Anthropic).** Newer Claude models bind each thinking
   block to the conversation that produced it (system prompt, tools, earlier
   messages). `buildRequest` records whether it replays a signed or redacted block;
   if so and thinking is adaptive, `applyThinkingBinding` sets
   `thinking.block_binding.prefix_mismatch_behavior` from
   `Config.EffectiveThinkingBinding()` (`drop_block` by default, `error`, or `off`)
   and `setBetaHeader` adds `thinking-binding-controls-2026-08-01` (the batch driver
   does the same per batch). Always-on models, which run adaptive with the
   parameter omitted, get an explicit `{"type":"adaptive"}` to carry the field;
   `between_tools` and budget thinking reject it and get none. The response's
   `input_transformations` (body, or `message_start` when streaming) is parsed
   leniently into `Response.InputTransformations` / `EventDone`, and each
   `thinking_dropped` entry is logged as a warning.

2. **Intrinsic Reasoning (`Thinking: true`)**
   Models like DeepSeek-R1 and Grok 4 Reasoning emit chain-of-thought intrinsically inside their standard output streams. They do not require specific API flags to enable this, but the registry flags them so your application knows they will consume output tokens for reasoning before answering.

**Registered providers:**

| Provider | Models |
|---|---|
| Anthropic | claude-fable-5-2, claude-fable-5-1, claude-opus-5-5, claude-sonnet-5-5, claude-haiku-5-5, claude-fable-5, claude-opus-5, claude-sonnet-5, claude-opus-4-{8,7,6,5}, claude-sonnet-4-6, claude-haiku-4-5 |
| OpenAI | gpt-6.2-{sol,astra}, gpt-6.1-{sol,terra}, gpt-6-{astra,sol,luna}, gpt-5.6-{sol,terra,luna}, gpt-5.5(-pro), gpt-5.4(-pro,-mini,-nano), gpt-5.3-codex, gpt-5.2(-pro), gpt-5.1, gpt-4.1(-mini) |
| xAI | grok-4.7, grok-4.6, grok-4.5, grok-4.3, grok-4.20-0309-{reasoning,non-reasoning}, grok-4.20-multi-agent-0309 (the grok-4.20-beta* slugs are aliases; grok-3(-mini)/grok-4-0709/grok-4(-1)-fast-*/grok-code-fast-1/grok-build-0.1 are retired) |
| Gemini | gemini-4-{carbon,hydrogen,neon}, gemini-3.8-flash, gemini-3.7-flash, gemini-3.6-flash, gemini-3.5-{flash,flash-lite}, gemini-3.1-flash-lite, gemini-3.1-pro-preview(-customtools), gemini-3-flash-preview, gemini-2.5-flash-lite (gemini-2.5-pro, gemini-2.5-flash and gemini-4-argon are routed by Google to another model at its rates, so they sit in `retiredModels`) |

The full list (19 providers with curated rows, including Groq, Mistral, DeepSeek,
Cohere, Z.ai, MiniMax, Moonshot, DashScope, Meta, Perplexity, Fireworks, Together,
DeepInfra, NVIDIA and Ollama) lives in `registry.go`; `Models()` /
`ModelsByProvider(provider)` enumerate it (a regional preset such as
`dashscope-cn` lists its family's catalog). IDs a provider has shut down move to
`retiredModels`, so a request naming one fails with the replacement instead of a
provider 404.

`EstimateCost(CostInput{...})` returns a USD float from registry pricing. Accepts all token types including `ThinkingTokens`, `CacheCreateTokens`, and `CacheReadTokens` for accurate cache-aware pricing. Returns `0` if the model is unknown. Negative token counts (e.g. `TokensNotReported = -1`) are clamped to 0. **Cache-token contract (v0.9.4):** `InputTokens`, `CacheReadTokens` and `CacheCreateTokens` are disjoint — `InputTokens` is the uncached input only and the full prompt is their sum — so each token is priced exactly once (uncached × `InputPricePer1M` + cache reads × `CacheReadPricePer1M` + cache writes × `CacheWritePricePer1M`). Every adapter reports `Response`/`EventDone` usage in that shape (see Context Caching below). A model with no registered cache-read price bills cache reads at `InputPricePer1M` (never free). The result is always finite, `>= 0` and monotonic in every input (v0.9.3): counts are converted to `float64` before any arithmetic (no int sum can wrap), a negative/NaN/±Inf registered price counts as 0, and an overflowing total saturates at `math.MaxFloat64`. `Usage` and `ReportModalityUsage` running totals saturate the same way (`math.MaxInt` tokens, `math.MaxFloat64` seconds/cost).

**Runtime extension (v0.4.0):** built-in metadata is curated for 19 providers, but `RegisterModel(ModelInfo)` and `RegisterModelAlias(alias, modelID)` add or override entries at runtime — so unlisted/newly released models get cost estimation, capability flags, and discovery (and stale built-in pricing can be corrected) without a library release. The registry maps were "immutable after init"; they are now guarded by an `RWMutex` taken by every reader (`GetModelInfo`, `EstimateCost`, `ResolveModelAlias`, `Models`, …), so runtime registration is safe for concurrent use.

---

## 10. Logging Middleware (`middleware.go`)

`LoggingClient` is a **decorator** over any `Client`. It logs metadata only — never message content — making it safe to enable in production:

**On Complete:**
```
INFO: component=llm msg="complete request" provider=anthropic model=claude-sonnet-4-6 messages=5 tools=2 max_tokens=8192
INFO: component=llm msg="complete done" ... elapsed=1.234s tokens_in=1200 tokens_out=350 stop=end_turn cost=0.00915
```

**On Complete (with caching):**
```
INFO: component=llm msg="complete done" ... tokens_in=1200 tokens_out=350 ... cache_write=5000 cache_read=3000
```

**On Stream:**
```
INFO: component=llm msg="stream request" provider=anthropic model=claude-sonnet-4-6 messages=5 ...
INFO: component=llm msg="stream done" ... elapsed=3.412s chunks=87 tokens_in=1200 tokens_out=450 stop=end_turn cost=0.0111
```

`cache_write` and `cache_read` are only included in log output when > 0.

Errors are logged at `Warn` level (`"complete failed"`, `"stream failed"`).

Enable via config:
```go
cfg.LogRequests = true  // applied automatically in factory
```

Or wrap any existing client:
```go
client = llm.WithLogging(client)
client = llm.WithLoggingPrefix(client, "[MyService]")
```

---

## 11. Protocol Adapter Details

### Anthropic (`provider/anthropic/`)

- Endpoint: `https://api.anthropic.com/v1/messages`
- Auth: `x-api-key: <key>` + `anthropic-version: 2026-10-21` (`Config.AnthropicVersion` pins another; on 2026-10-21 the adapter refuses temperature/top_p/top_k, documents in assistant messages and citations on user text before sending)
- Streaming: SSE with `event: content_block_delta` / `event: message_delta`
- Manual extended thinking uses `thinking: {type: enabled, budget_tokens: N}`,
  with a budget mapped from `ThinkingLevel` — only for Opus 4.6, Sonnet 4.6 and
  the 4.5 models. Claude 4.7 and later reject `budget_tokens` with a 400, so the
  adapter's `adaptiveThinkingModels` table sends them `{type: adaptive}` +
  `output_config.effort` and rejects an explicit `ThinkingBudget`. The effective
  `ThinkingNone` is encoded per model: `disabled` (Opus 4.7/4.8/5, Sonnet 5,
  Haiku 5.5), `between_tools` (Sonnet 5.5), or omitted (Fable 5/5.1/5.2, Opus 5.5 —
  thinking always on). Fable 5.1/5.2, Opus 5.5 and Sonnet 5.5 reject forced
  `tool_choice`, which the adapter refuses before dispatch. All of these models
  lack `CapabilityTemperature` (`anthropicWithoutSamplingControls`).
- Tool use: native anthropic format with `type: tool_use` content blocks
- Context caching: `cache_control: {type: "ephemeral"}` on content blocks, system blocks, and tool definitions. Cache tokens reported in `usage` for both Complete and Stream responses.
- Message threads (beta `MessageThreadsBeta`): `Request.Thread` becomes the `thread` parameter (`{"type":"create"}` or `{"type":"continue","previous_message_id":…}`) and the beta header. A continuation sends only the new `Messages`; the adapter keeps `system` and `tools` off the wire (a 400 even as null) while still building the fixed fields that derive from them (`tool_choice`, `thinking`, `output_config`), refuses a `RoleSystem` message in the delta, and sends `"messages": []` to resume a paused turn. `thinking` and the beta set are *fixed* fields of a thread, so every threaded request carries `thinking.block_binding` (where adaptive thinking takes it), not only the ones that replay a signed block. The response `id` (also on the stream's `EventDone`) names the next tip. Not available in batches. See "Message threads" under section 13.

### Gemini (`provider/gemini/`)

- Endpoint: `https://generativelanguage.googleapis.com/v1beta/models/{model}:streamGenerateContent`
- Auth: `x-goog-api-key` header (moved from URL query parameter in v0.1.9 to prevent key leakage)
- Streaming: SSE with JSON chunks
- `ThoughtSignature`: when a model has `ThoughtSignature: true` in the registry, function call responses include a `thought_signature` field that must be preserved and echoed in subsequent `tool_result` parts
- Thinking: parts with `thought: true` are routed to `resp.Thinking` / `EventThinking` (not mixed into `Content`). `thoughtsTokenCount` from usage metadata is exposed as `resp.ThinkingTokens` / `event.ThinkingTokens`, separate from `OutputTokens` (which maps to `candidatesTokenCount` only). The openai_responses adapter does the same since v0.9.5 (`output_tokens_details.reasoning_tokens` → `ThinkingTokens`, subtracted from `OutputTokens`), so bill `OutputTokens + ThinkingTokens`. Anthropic and OpenAI-compat bundle thinking tokens into `OutputTokens`; for those providers `ThinkingTokens` is 0.
- System prompt: mapped to `systemInstruction.parts[0].text`
- Context caching: `cachedContent` field in request references a pre-created cache by name. `cachedContentTokenCount` from response usage is mapped to `CacheReadTokens`, and — because `promptTokenCount` already includes it — subtracted from `promptTokenCount` to give `InputTokens` (v0.9.4; clamped so neither goes negative).
- Per-model request rules the registry does not carry live in `provider/gemini/traits.go` (`traitsFor`): no `minimal` thinking level (3.8 Flash, Gemini 4: sent as `low`), `xhigh` (Hydrogen, Neon), long decode and no explicit caching (Gemini 4, matched by the `gemini-4-` prefix so an unregistered Gemini 4 ID gets them too).
- Long decode (Gemini 4): a hop ending in `finishReason: CONTINUATION` with a `continuationToken` is followed by the same request plus the token at the top level (contents unchanged). `Complete` merges the hops' parts and sums their usage (`mergeHop`); `Stream` carries tool-call indexes and usage across hops in a `streamState` and yields a single `EventDone` after the last hop. At most 64 hops; a leftover `CONTINUATION` maps to `StopMaxTokens`. Thinking padding of `maxOutputTokens` never lowers a long-decode model's value to its per-request `MaxTokens`.
- Not done, by design: resuming a dropped stream from a mid-stream checkpoint token. The docs have the client hold chunks since the last checkpoint and discard them on a drop; that means delaying every event by up to 5,000 tokens past the first 32,768 (65,536 on Hydrogen) and the event contract has no way to take back an event already yielded. A drop in a later hop fails with `io.ErrUnexpectedEOF` (pool-retryable). `initialPromptTokenCount` is computed by the SDK on the client and is absent from REST responses, so it is not reported.
- Finish reasons: `ESCALATION` (an escalation rule filtered the request) and `PUP_LIMITED_DISABLED` (account restricted for a Prohibited Use Policy violation) are `StopRefusal`; `MISSING_THOUGHT_SIGNATURE` and `MALFORMED_RESPONSE` are `StopError`; `RawStopReason` keeps the original. `ValidateRequestCapabilities` refuses `temperature` / `top_p` / `top_k` in `SamplingParams` for every Gemini model: `SamplingParams` is merged at the top level, where Gemini has no such field (a 400 "Unknown name"); `Request.Temperature` is the way for models that take one.

### Gemini Interactions (`provider/geminiinteractions/`)

An opt-in fifth wire protocol, `gemini_interactions`, selected by the `gemini-interactions`
preset (the `gemini`/`google` presets stay on generateContent). Google calls generateContent
"legacy" and the Interactions API its replacement. Wire facts were read from
aistudio.google.com/docs/interactions and the API reference and confirmed live on 2026-11-18.

- Endpoint `POST {base}/interactions` (base `https://generativelanguage.googleapis.com/v1beta`),
  `x-goog-api-key` header, `stream: true` for SSE.
- Request: `model`, `input` (an array of steps: `user_input` / `model_output` with `content`
  blocks `text`/`image`/`document` `{data, mime_type}`; `thought {signature}`;
  `function_call {id, name, arguments}`; `function_result {call_id, name, result, is_error}`),
  `system_instruction` (string), `tools` (`{type: function, name, description, parameters}` with
  full JSON Schema), `generation_config` (`temperature`, `max_output_tokens`, `stop_sequences`,
  `thinking_level`, `thinking_summaries: auto`, `tool_choice`), `store`.
- Tool choice: `"any"` / `"none"`; one named tool is
  `{"allowed_tools":{"mode":"any","tools":[name]}}`.
- Response: `status` (`completed`, `requires_action` = a call is waiting, `incomplete` = hit
  `max_output_tokens`; `failed`/`cancelled` mapped to `StopError` without having been
  provoked), `steps` (`thought {signature, summary[]}`, `function_call`, `model_output`),
  `usage` (`total_input_tokens`, `total_cached_tokens`, `total_output_tokens`,
  `total_thought_tokens`; input + output + thought = total). Thought tokens are reported
  separately like generateContent, so `ThinkingTokens` is separate from `OutputTokens`.
- Stream events: `interaction.created`, `interaction.status_update`, `step.start {index, step}`,
  `step.delta {index, delta}` (`text`, `thought_summary`, `thought_signature`,
  `arguments_delta`), `step.stop`, `interaction.completed {interaction{status, usage}}`, `[DONE]`.
  A function call's arguments are accumulated per step index and decoded at `step.stop`. A stream
  without `interaction.completed` ends in `io.ErrUnexpectedEOF` (pool-retryable).
- Statelessness: `store:false` is always sent unless `SamplingParams["store"] = true` (the
  adapter takes that key out of the passthrough; a non-bool value is an error).
  `previous_interaction_id`, `background` and agents are not used. This is the F2 decision for
  this protocol; the `gemini` adapter is unchanged.
- Thinking replay: the signed thought is `Response.ThinkingSignature` and replays as a `thought`
  step. A tool-call turn without a signature (made by another provider) gets the documented
  placeholder `skip_thought_signature_validator` (live: accepted) because Gemini 3 answers 400
  to a `function_call` without a preceding thought. With several thought steps in one turn only
  the last signature is kept.
- `thinking_level`: `minimal` is sent as `low` on Gemini 3.8/3.7 Flash and Gemini 4, `xhigh`/`max`
  as `high` except on Gemini 4 Hydrogen and Neon (same per-model rules as `provider/gemini/traits.go`,
  duplicated, not shared). `max_output_tokens` is padded for thinking models because thought
  tokens count against it (live: a 60-token cap ended `incomplete` after 54 thought tokens).
- Not supported (refused before any request): `ResponseFormat`, `Effort`, `ThinkingBudget`,
  `CachedContent`. Batch and explicit caching do not exist for this API yet.
- Unverified: whether `total_input_tokens` includes `total_cached_tokens` (treated as
  generateContent does, clamped); the shape of an in-band stream error event; `failed` /
  `cancelled` status payloads.

### OpenAI-Compatible (`provider/openaicompat/`)

- Endpoint: configurable `BaseURL` + `/chat/completions`
- Auth: `Authorization: Bearer <key>` (or empty for no-auth providers)
- Streaming: OpenAI SSE format with `data: {delta: ...}` chunks
  - `stream_options: {include_usage: true}` is set automatically to receive token usage
  - OpenAI sends `finish_reason` and `usage` in **separate chunks**: the parser accumulates state across chunks and emits `EventDone` with complete data after `[DONE]`
  - Tool calls are flushed before `EventDone` even if `finish_reason` is missing (handles network drops and spec-violating servers like Ollama)
- Tool use: OpenAI function-calling format, translated to/from the shared `ToolCall` types. Multiple tool results in a single Anthropic-style message are expanded to separate `role: "tool"` messages as OpenAI requires.
- Thinking: `reasoning_content` field (used by Ollama Qwen3, DeepSeek-R1, etc.) is parsed into `resp.Thinking` / `EventThinking`. Requesting thinking via `ThinkingLevel` is still rejected — the adapter can *parse* thinking from models that think by default, but cannot *request* it.
- Works for: OpenAI, xAI/Grok, Groq, Cerebras, Mistral, OpenRouter, Ollama, vLLM, LM Studio, any custom proxy
- The `perplexity` preset (Sonar) is this adapter, unchanged: Sonar Chat Completions support ended 2026-09-27 but synchronous and streaming requests keep working, reformulated as Agent API requests (docs.perplexity.ai migrate-from-sonar/overview, 2026-11-18). Its registry prices are unverified for that path.

### OpenAI Responses and its dialects (`provider/openairesponses/`)

- Endpoint: `BaseURL` + `/responses`; used for GPT-5/6 reasoning models on `openai` and for the opt-in `perplexity-agent` preset.
- Per-host differences live as data in `dialect.go` (the zero dialect is OpenAI's and `openai_compat` never reaches it). The Perplexity dialect (`perplexity-agent`, or any Responses-protocol `BaseURL` on `api.perplexity.ai`) is the Agent API (`POST /v1/agent`, alias `POST /v1/responses`; docs.perplexity.ai/api-reference/agent-post): `Provider()` is `perplexity-agent`; a bare-host `BaseURL` gets `/v1` appended; `Request.System` goes to top-level `instructions`; `ThinkingMax` is sent as `reasoning.effort: "max"`. Perplexity-only request fields (`effort`, `max_steps`, `tools`, `language_preference`) ride `SamplingParams`.
- Stream hardening that applies to every host: a `response.failed` event is an error even when it has no nested response (Perplexity sends `error` at the top level); a function call that arrives only in `response.output_item.done` or only in the terminal response (no `function_call_arguments.*` events) is delivered once, bounded by `MaxToolInputBytes`; unknown events (`response.reasoning.*`) are skipped.
- Usage: `input_tokens_details.cached_tokens` (a subset of `input_tokens`, the OpenAI field the Agent API example also shows) is split into `CacheReadTokens` and priced at the row's cache-read rate. Not mapped: Agent API `search_results` output items and URL-citation annotations, `usage.cost`, background mode, `GET /v1/models`.
- Registry: the flat-priced Agent API models are registered under `Provider: "perplexity-agent"` with vendor-prefixed IDs, a catalog separate from the Sonar rows (an Agent ID never resolves on `perplexity`, nor Sonar on `perplexity-agent`); context-tiered models are left out.

---

## 12. Config Reference

```go
type Config struct {
    Provider         string         // Provider name (see presets)
    Model            string         // Model ID or alias
    APIKey           string         // API key (empty OK for no-auth providers)
    MaxTokens        int            // Max output tokens (default: 8192)
    Temperature      *float64       // Sampling temperature (nil = omit from wire, provider default)
    ThinkingLevel    ThinkingLevel  // ThinkingLow | ThinkingMedium | ThinkingHigh (zero = none)
    Timeout          time.Duration  // Non-stream request timeout; stream header wait + max silent gap (default: 120s)
    BaseURL          string         // Override provider endpoint
    AuthHeader       string         // Override auth header ("Bearer", "x-api-key", "")
    ProviderName     string         // Override Client.Provider() return value
    LogRequests      bool           // Enable metadata logging
    BlockPrivateBaseURL bool        // Opt-in SSRF guard: private/reserved BaseURL hosts and dial targets
    HTTPClient       *http.Client   // Caller-provided client; its transport filters egress

    // (Request carries ResponseFormat for structured output; per-Config safety
    //  limits — MaxErrorBodyBytes, MaxResponseBodyBytes, … — are read via the
    //  Effective*() accessors. See README "Config Reference" for the full set.)

    // Resilience
    RetryPolicy       *RetryPolicy  // Configurable backoff (nil = DefaultRetryPolicy)
    CircuitThreshold  int           // Consecutive failures to open circuit (DefaultConfig: 5; struct literal: 0 = no breaker)
    CircuitCooldown   time.Duration // Open→half-open cooldown (default: 30s)
    CooldownRateLimit time.Duration // Profile cooldown for 429 errors (default: 60s)
    CooldownOverload  time.Duration // Profile cooldown for 503 errors (default: 30s)
    CooldownDefault   time.Duration // Profile cooldown for other errors (default: 10s)
    RetryHook         RetryHook     // Observability hook for retry events (not serialized)
    MaxRetries        int           // Attempt cap (DefaultConfig: 10); a single key / DoHTTP make 3, lowered by 1 or 2
    RetryBudget       time.Duration // v0.9.5: total wall-clock across one call's retries (0 = none)
    UsageHook         UsageHook        // Per-attempt modality usage (not serialized)
    UsageHookCtx      ContextUsageHook // v0.9.5: same + caller ctx (not serialized)
}
```

**Defaults (`DefaultConfig()`):**
```
Provider:         "anthropic"
Model:            GetDefaultModel("anthropic")  // claude-sonnet-5-5
MaxTokens:        8192
Temperature:      nil (omitted from wire)
ThinkingLevel:    "" (ThinkingNone)
Timeout:          120s
AuthHeader:       "Bearer"
MaxRetries:       10 (DefaultMaxRetries)
CircuitThreshold: 5
CircuitCooldown:  30s
```

---

## 13. Conversations, Sessions & Provider Handoff

Added in the conversation/handoff work, this layer sits **above** the stateless `Client`
interface — it never changes how a single request is made, it just accumulates and
re-points history. The design follows a cross-library survey (pi, Vercel AI SDK,
LangGraph, OpenAI Agents SDK, and the Go ecosystem) and is tuned to Go idioms.

### Two types: a value and a driver

| Type | Role | Concurrency | Serialization |
|------|------|-------------|---------------|
| `Conversation` (`conversation.go`) | Plain, provider-neutral transcript: `SchemaVersion`, `System`, `Tools`, `Messages`, `Usage`. Owns **no** client. `Clone()` deep-copies it via the versioned JSON round-trip. | none (a value) | versioned JSON via explicit tags |
| `Session` (`session.go`) | Concurrency-safe driver: holds a `*Conversation` + current `Client` + a base `Request`; appends each turn; supports handoff. | two mutexes — one serializes turns, one briefly guards state (v0.4.0) | persist the underlying `Conversation` |

**Session locking (v0.4.0):** turns (`Send`/`Stream`) are serialized by `turnMu`, but snapshot reads (`Conversation`/`Usage`/`Provider`) and `SwitchProvider` take a separate, briefly-held `stateMu` — so they never block on a (possibly minutes-long) streaming turn. A turn is built from a state snapshot and **committed atomically** (input messages + assistant reply together) only after it succeeds; a failed, aborted, or abandoned turn records nothing, and an in-flight turn is invisible to snapshots until it completes. `Conversation()` returns a deep `Clone()`, so mutating the snapshot can never corrupt the live transcript.

This split is deliberate. The serializable data (`Conversation`) is decoupled from the
mutable runtime concerns (client, mutex) — so persistence is just `json.Marshal(conv)`, and
the stateful ergonomics live in `Session` without contaminating the stored form. Generation
stays **stateless**: `Client.Complete`/`Stream` remain `Request`-in / `Response`-out.

### Provenance drives handoff

Every assistant `Message` records `Provider`/`Model`/`StopReason` provenance (all `omitempty`,
so older blobs stay valid). This is what makes cross-provider handoff decidable from the data
alone: a thinking block is replayable verbatim **only** to the same provider that produced it.

### The handoff pass (`NormalizeForModel`)

`Session` applies `NormalizeForModel(messages, targetProvider, targetModel)` before every
request (so it also self-heals same-provider transcripts); direct `Client` users can call it or
`NormalizeForProvider` (the same pass without step 0) explicitly. It is the single choke point
for all handoff concerns and never mutates its input:

0. **Other models' thinking dropped** — a thinking block whose message records a `Model` other
   than the target is removed, not converted (since v0.11.0; pi-ai does the same). A model shown
   another model's reasoning tends to imitate it. IDs differing only by a snapshot suffix
   (`claude-haiku-4-5` / `claude-haiku-4-5-20251001`) count as the same model; messages without
   a recorded `Model` fall through to step 1.
1. **Thinking degradation** — a thinking block is kept verbatim only when `msg.Provider ==
   targetProvider` *and* it carries a provider-valid signature (or is redacted). Unsigned
   thinking from the target provider itself is dropped (as text the model would read its
   reasoning as something it said), except reasoning tagged with `ReasoningField`, which the
   openai_compat adapter sends back to hosts that take it. Thinking from another provider is
   converted to a plain text block. (A foreign/unsigned thinking block would be rejected, e.g.
   Anthropic requires the original `signature` on replay.)
2. **Orphan tool-call repair** — a `tool_use` with no matching `tool_result` anywhere gets a
   synthetic error result appended after its turn (every provider rejects an unanswered call).
3. **Errored-turn drop** — assistant turns with `StopReason` `error`/`aborted` are removed,
   along with the tool results that referenced their now-gone calls.
4. **Empty-message drop** — messages left contentless by the above are removed.

The Anthropic adapter replays signed thinking blocks (it captures the `signature` from both the
non-streaming response and the streaming `signature_delta`, surfaced on `EventDone` as
`StreamEvent.ThinkingSignature`). The openai_compat adapter replays reasoning tagged with
`ReasoningField` to hosts that take it back; normalization keeps such a part for the same
provider (and drops other unsigned same-provider thinking). Gemini and Responses skip thinking
parts by switch-omission; by the time history reaches them, normalization has already degraded any
cross-provider thinking to text. So **cross-provider handoff is intentionally lossy for
reasoning** (signatures don't transfer) but lossless for text, images, documents, and tools —
matching the reality that every surveyed library either drops reasoning on a switch or pins it
to one provider.

### Cost across a handoff

`Usage` sums **cost per response** using each response's own model (`EstimateCost`), so a
conversation that spans multiple providers/models still totals correctly — accumulating raw
tokens and pricing once at the end would be wrong when models differ.

### Message threads (`sessionthread.go`, `threaderrors.go`)

`WithMessageThreads()` lets a `Session` use Anthropic message threads (beta; the API holds the
conversation for 5 minutes after the last request). It is opt-in, applies to the native
`anthropic` provider only, and lives entirely in the `Session`: the `Conversation` stays the
source of truth and its serialized form gains no field. After each threaded turn the session
records a `threadState`: the response ID (the thread's tip), a fingerprint of every request
field a thread fixes at creation (system, tools, model, thinking, tool choice, output format,
max tokens, sampling params; the container is excluded), a hash of the normalized messages sent,
and a hash of the raw transcript through the reply. The next turn continues the thread only if
all of that is re-proved: fingerprint equal, raw prefix hash equal, normalized prefix hash
equal, the next normalized message is the assistant reply, no `RoleSystem` message in the delta,
and less than 4m30s since the last turn. Then it sends `Thread{PreviousMessageID}` with only the
delta; otherwise it creates a new thread with the full conversation.

Fallbacks (`turnPlan.fallback`, shared by `Send` and `Stream`; a stream replays only when the
error arrives before any event): a continuation that fails with a thread error or any 400/404
is replayed once as a full create (`thread_not_found` for expiry, eviction or an unstored
turn; `thread_already_continued` / `thread_continue_in_flight` for a retried or abandoned
turn; `thread_fingerprint_mismatch` as a safety net). A create that fails with a thread error
(`thread_unsupported_request`: HIPAA, inference hooks, a feature threads lack) turns threads
off for the session and the request goes out plain. Other errors (auth, rate limit, a real 400
on the create) are returned untouched. A refusal, a response written by a fallback model
(`usage.iterations` `fallback_message`) or a response without an ID end the thread; a provider
switch clears it. Replaying after expiry reuses the full-history request, so thinking blocks go
back under `thinking.block_binding`; a system or tools change starts a new thread rather than
trying the old one. Verified live 2026-11-18 against `claude-haiku-5-5`.

### Persistence (`store.go`)

Persistence is a pluggable `Store` (`Save`/`Load`/`Delete` by id) kept **out** of the message
model: `MemoryStore` (mutex-guarded, stores serialized bytes so loads are independent copies)
and `FileStore` (one JSON file per id; ids are restricted to a single path segment, so traversal
like `../evil` is rejected; **writes are atomic and durable** — temp file + fsync + rename, then
a best-effort directory fsync — so neither a concurrent reader nor a crash ever sees a
half-written conversation, v0.4.0) ship in the library, both stdlib-only. Under the hood it is still just
`json.Marshal(conv)` / `LoadConversation(blob)`. `LoadConversation` validates
`schema_version` (tolerating pre-versioned blobs as v1, rejecting versions newer than the
build) — the format is keyed by explicit JSON tags and is **not** tied to Go type/package
names, so stored conversations stay portable across versions.

---

## 14. Batch API (async)

The Batch layer is the **asynchronous, bulk counterpart** to `Client`. It sits beside the
synchronous stack (it does not wrap or modify it) for offline processing at ~50% cost: submit
many requests, poll, then fetch results — possibly across process restarts.

### Interface & registry

`BatchClient` (`batch.go`) is a separate interface — `Submit` / `Get` / `Results` / `Cancel` /
`Close` — that deliberately does **not** satisfy `Client`, since batch is submit→poll→fetch, not
one-in/one-out. Drivers register per protocol via `RegisterBatchProvider` (`batchregister.go`), a
parallel of the `Client` driver registry; `NewBatchClient(cfg)` (`factory.go`) gates on
`ProviderPreset.SupportsBatch` (OpenAI, Anthropic and Gemini presets — most `openai_compat`
resellers don't expose `/v1/batches`), then resolves the driver by protocol (`openaibatch`,
`anthropicbatch`, `geminibatch`). `WaitForBatch` polls `Get` to a terminal
status under caller-controlled `context`.

### Neutral types

- `BatchItem` — a neutral `ItemID` plus exactly one of a chat `Request` **xor** an `EmbeddingRequest`.
- `BatchResult` — correlated by `ItemID`; carries a `*Response`, an `*EmbeddingResponse`, or an
  `*APIError`.
- `BatchHandle` — serializable exact schema v2. It exposes only a neutral external `ID`, closed
  operation and lifecycle, request counts, recovery identity, and bounded opaque adapter state.
  Missing, older, and newer schemas fail closed. `Get`, `Results`, and `Cancel` consume the complete
  handle, so endpoint and remote-file vocabulary never leak into the root API.
- `BatchOptions.MaxTurnaround` — a required caller-authored duration. Root bounds it but never
  selects or defaults it; each adapter proves exact wire representability before I/O.

### OpenAI driver (`provider/openaibatch/`)

OpenAI batches go through the **Files API**: assemble a JSONL file (one `{custom_id, method, url,
body}` line per item), upload it (`purpose=batch`), create a batch referencing it, poll, then
**download** the result file. A batch targets a single endpoint, so `Submit` validates that all
items are homogeneous (all `/v1/chat/completions`, all `/v1/responses`, or all `/v1/embeddings`)
and rejects mixed/duplicate/empty sets **before any network effect**. The per-item chat-vs-responses
split reuses the live `ResolveProtocol` rule, so a GPT-5 item batches to `/v1/responses` exactly as
`Complete` would send it. The adapter maps exact `24h` turnaround to the OpenAI wire and owns the
endpoint plus input/output/error file IDs in strict adapter-state v1. It normalizes `validating` to
`queued`, `in_progress`/`finalizing` to `running`, and rejects unknown provider states. OpenAI's
50,000-request, 50,000-total-embedding-input, and 200 MB encoded-JSONL limits are
adapter-owned and enforced before the Files API.

### Single source of wire-format truth

Each batch line's `body` is built — and each result line parsed — by the **same** translation code
as a live call, exposed as thin same-package helpers (`openaicompat.BuildChatBatchLineBody` /
`ParseChatBatchResultBody`, the `openairesponses` equivalents, and root-package
`BuildEmbeddingsBatchLineBody` / `ParseEmbeddingsBatchResultBody`). A parity test asserts a batch
line body is **byte-identical** to what `Complete` POSTs, so the two paths can never drift.

### Cost & limits

`CostInput.Batch` applies the 50% discount in `EstimateCost`; `Usage.AddBatchResponse` folds batch
results at batch pricing (sharing the `TokensNotReported` clamp with `AddResponse`).
`Config.MaxBatchDownloadBytes` (default 256 MB) bounds result-file downloads — far above the 32 MB
sync-response cap, so a large completed batch is not silently truncated.

### Cross-provider shape

The interface is provider-agnostic by design: the Files-API transport is OpenAI-specific,
Anthropic Message Batches (inline submit + `results_url`) and Gemini batch jobs have sibling
drivers that reuse their adapter's translation the same way. Only the transport differs; results
normalize to the same `[]BatchResult`.

---

## 15. Design Decisions

### Why a unified interface over provider SDKs?

Provider SDKs have incompatible types, inconsistent error models, and evolve independently. A thin HTTP adapter per protocol gives full control over retry logic, streaming, and error classification without taking on SDK dependency churn. The four protocols (Anthropic native, Gemini native, OpenAI-compatible, and OpenAI Responses) cover the current provider landscape.

### Why `*APIError` instead of typed error vars?

`errors.As()` on a concrete `*APIError` allows callers to inspect the HTTP status code without parsing strings. The `Retryable bool` field moves the retry classification decision into the library, where context (provider, status code, body content) is available.

### Why `AuthPool` rotates rather than load-balances?

Round-robin rotation on failure (not on every request) minimizes unnecessary API calls. Using the same profile for consecutive requests maximizes cache hits and context locality on the provider side. Load balancing would require tracking concurrent request counts per profile, adding complexity with marginal benefit for most workloads.

### `ThoughtSignature` (Gemini 3)

Gemini 3 models return an opaque `thought_signature` field in function call responses. This signature encodes the model's internal reasoning state and must be echoed in the `tool_result` message, or the model will repeat the same tool call. The adapters preserve this field transparently through the `ContentPart.ThoughtSignature` field so calling code does not need to handle it explicitly.

### Context Caching

Anthropic and Gemini offer context caching with fundamentally different models:

| | Anthropic `cache_control` | Gemini `cachedContent` |
|---|---|---|
| **Pattern** | Inline per-block annotation in the request | Separate resource created via dedicated API, then referenced by name |
| **Statefulness** | Stateless — annotation goes in same request | Stateful — two-stage: create cache, then use it |
| **Granularity** | Per content block, system block, or tool definition | All-or-nothing on a context prefix |

**Anthropic (full support):**
- `ContentPart.CacheControl = true` adds `cache_control: {type: "ephemeral"}` to that content block, a tool result included (the breakpoint a tool loop sets on its newest message)
- `Request.SystemCacheControl = true` sends the system prompt as structured content blocks (array of `{type: "text", text: "...", cache_control: {type: "ephemeral"}}`) instead of a plain string. The `cache_control` is applied to the last block.
- `Tool.CacheControl = true` adds `cache_control` to the tool definition JSON
- `Response.CacheCreationTokens` / `CacheReadTokens` report cache usage from the `usage` object
- `StreamEvent.CacheCreationTokens` / `CacheReadTokens` are extracted from `message_start` events

**Gemini (reference only):**
- `Request.CachedContent` sets `cachedContent` in the wire request, referencing a pre-created cache by name; refused for Gemini 4 models (`gemini-4-*`), which only cache implicitly
- Cache lifecycle management (create/list/delete) is out of scope — callers manage it externally
- `Response.CacheReadTokens` is populated from `usageMetadata.cachedContentTokenCount` (implicit cache hits too)

**OpenAI-compatible / Responses:** request cache fields are silently ignored (caching is automatic). `prompt_tokens_details.cached_tokens` (Chat Completions) / `input_tokens_details.cached_tokens` (Responses) are mapped to `CacheReadTokens` (v0.9.4). `cache_write_tokens` is not split out (no OpenAI write price in the registry) and stays in `InputTokens`.

**Cache-token contract (all adapters, v0.9.4).** `InputTokens`, `CacheReadTokens` and `CacheCreationTokens` are disjoint; total prompt = their sum.

| Provider wire | Total prompt field | Cached field | `InputTokens` |
|---|---|---|---|
| Anthropic | `input_tokens + cache_read_input_tokens + cache_creation_input_tokens` | `cache_read_input_tokens` | `input_tokens` (already uncached) |
| Gemini | `promptTokenCount` (includes cached) | `cachedContentTokenCount` | `promptTokenCount − cached` |
| OpenAI Chat | `prompt_tokens` (includes cached) | `prompt_tokens_details.cached_tokens` | `prompt_tokens − cached` |
| OpenAI Responses | `input_tokens` (includes cached) | `input_tokens_details.cached_tokens` | `input_tokens − cached` |

For the inclusive-total providers a negative wire count reads as 0 and a cached count above the total is clamped to the total, so `InputTokens` is never negative and the buckets never sum past the reported prompt.
