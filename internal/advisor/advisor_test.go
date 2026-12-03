package advisor

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
)

func TestAskAllProviders(t *testing.T) {
	t.Run("OpenAI compatible", func(t *testing.T) {
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			if r.URL.Path != "/chat/completions" {
				t.Fatalf("unexpected path: %s", r.URL.Path)
			}
			if r.Header.Get("Authorization") != "Bearer test-key" {
				t.Fatalf("missing bearer token")
			}
			_ = json.NewEncoder(w).Encode(map[string]any{
				"choices": []map[string]any{
					{"message": map[string]string{"content": "Set --ubatch-size 64 and pin 8 looped layers."}},
				},
			})
		}))
		defer srv.Close()

		out, err := Ask(context.Background(), Config{
			Provider:   ProviderOpenAI,
			BaseURL:    srv.URL,
			Model:      "local-model",
			APIKey:     "test-key",
			HTTPClient: srv.Client(),
		}, PromptInput{Question: "How do I fit 100K?"})
		if err != nil {
			t.Fatalf("Ask OpenAI failed: %v", err)
		}
		if !strings.Contains(out, "--ubatch-size 64") {
			t.Fatalf("unexpected reply: %q", out)
		}
	})

	t.Run("Anthropic compatible", func(t *testing.T) {
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			if r.URL.Path != "/v1/messages" {
				t.Fatalf("unexpected path: %s", r.URL.Path)
			}
			if r.Header.Get("x-api-key") != "ant-key" {
				t.Fatalf("missing x-api-key")
			}
			_ = json.NewEncoder(w).Encode(map[string]any{
				"content": []map[string]string{
					{"type": "text", "text": "Use --threads 8 on your 6 P-core Alder Lake CPU."},
				},
			})
		}))
		defer srv.Close()

		out, err := Ask(context.Background(), Config{
			Provider:   ProviderAnthropic,
			BaseURL:    srv.URL,
			APIKey:     "ant-key",
			HTTPClient: srv.Client(),
		}, PromptInput{Question: "Best thread count?"})
		if err != nil {
			t.Fatalf("Ask Anthropic failed: %v", err)
		}
		if !strings.Contains(out, "--threads 8") {
			t.Fatalf("unexpected reply: %q", out)
		}
	})

	t.Run("Gemini compatible", func(t *testing.T) {
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			if !strings.HasSuffix(r.URL.Path, "/v1beta/models/gemini-4-carbon:generateContent") {
				t.Fatalf("unexpected path: %s", r.URL.Path)
			}
			if r.Header.Get("x-goog-api-key") != "gem-key" {
				t.Fatalf("missing x-goog-api-key")
			}
			_ = json.NewEncoder(w).Encode(map[string]any{
				"candidates": []map[string]any{
					{"content": map[string]any{"parts": []map[string]string{{"text": "Switch KV to f16 at 32K for 2.9x faster prefill."}}}},
				},
			})
		}))
		defer srv.Close()

		out, err := Ask(context.Background(), Config{
			Provider:   ProviderGemini,
			BaseURL:    srv.URL,
			Model:      "gemini-4-carbon",
			APIKey:     "gem-key",
			HTTPClient: srv.Client(),
		}, PromptInput{Question: "Why is prefill slow?"})
		if err != nil {
			t.Fatalf("Ask Gemini failed: %v", err)
		}
		if !strings.Contains(out, "f16") {
			t.Fatalf("unexpected reply: %q", out)
		}
	})
}
