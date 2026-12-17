package llm

import (
	"errors"
	"fmt"
	"unicode/utf8"
)

// ErrInputDropped reports a completed turn whose provider counted far fewer
// input tokens than the request carried: the input was discarded without an
// error, and the model answered a near-empty prompt. Observed on the OpenAI
// Responses API (gpt-5.4-mini, 2026-11-24): once the text of a request passes
// about 65,536 tokens the whole input, system prompt included, counts as 8 to
// 231 tokens, whether the text is one string, an input_text array or split
// across parts, and status is still "completed". A retry is dropped the same
// way, so the error is not retryable; IsContextLength reports it, so a caller
// that shrinks the input on a context-length error handles it too.
var ErrInputDropped = errors.New("llm: the provider counted far fewer input tokens than the request carries; the input was dropped")

const (
	// inputDropMinRunes is the request text below which the check never
	// fires: small prompts have no meaningful chars-per-token floor.
	inputDropMinRunes = 100_000
	// inputDropRunesPerToken is the floor: natural text, code and hashes all
	// tokenize at well under 16 characters per token (about 4 for English,
	// fewer for hash-heavy CSV and CJK).
	inputDropRunesPerToken = 16
)

// RequestTextRunes counts the characters of text a request sends: the system
// prompt, text parts and tool results. Media bytes, tool-call arguments and
// thinking (which several adapters do not replay) are not counted, so the
// count errs low and the check never fires on text that was not sent.
func RequestTextRunes(req Request) int {
	n := utf8.RuneCountInString(req.System)
	var count func(parts []ContentPart)
	count = func(parts []ContentPart) {
		for _, p := range parts {
			n += utf8.RuneCountInString(p.Text) + utf8.RuneCountInString(p.ToolResultContent)
			count(p.ToolResultParts)
		}
	}
	for _, m := range req.Messages {
		count(m.Content)
	}
	return n
}

// CheckInputNotDropped returns an error wrapping ErrInputDropped when a request
// with textRunes characters of text (RequestTextRunes) came back with
// reportedInputTokens input tokens (uncached + cache read + cache write) below
// one token per 16 characters. Usage that was not reported (zero or the
// TokensNotReported sentinel) never fires it.
func CheckInputNotDropped(provider string, textRunes, reportedInputTokens int) error {
	if textRunes < inputDropMinRunes || reportedInputTokens <= 0 {
		return nil
	}
	// floor = ceil(textRunes / 16), computed without tokens*16, which
	// overflows for a huge (corrupt) count and would report a drop.
	floor := textRunes / inputDropRunesPerToken
	if textRunes%inputDropRunesPerToken != 0 {
		floor++
	}
	if reportedInputTokens >= floor {
		return nil
	}
	return fmt.Errorf("%s: %w (%d input tokens counted for %d characters of text; expected at least %d)",
		provider, ErrInputDropped, reportedInputTokens, textRunes, floor)
}
