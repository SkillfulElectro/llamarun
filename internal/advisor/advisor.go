package advisor

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"strings"

	"github.com/llamarun/llamarun/internal/gguf"
	"github.com/llamarun/llamarun/internal/hardware"
	"github.com/llamarun/llamarun/internal/planner"
)

// Provider identifies an optional external LLM guidance server protocol.
type Provider string

const (
	ProviderOpenAI    Provider = "openai"
	ProviderAnthropic Provider = "anthropic"
	ProviderGemini    Provider = "gemini"
)

// Config configures an optional OpenAI-, Anthropic-, or Gemini-compatible server.
type Config struct {
	Provider   Provider
	BaseURL    string
	Model      string
	APIKey     string
	HTTPClient *http.Client
}

// PromptInput bundles hardware, model, active config, VRAM budget, and user question.
type PromptInput struct {
	Hardware hardware.Profile
	Model    gguf.ModelInfo
	Config   planner.Config
	Budget   planner.Budget
	Question string
}

const systemPrompt = "You are a concise llama.cpp optimization advisor. Given the user's GPU VRAM, CPU P-core count, GGUF MoE/loop structure, and current VRAM breakdown, suggest exact flag changes in plain English with expected MiB and tok/s impact."

// Ask sends the active hardware and configuration snapshot to the chosen LLM provider.
func Ask(ctx context.Context, cfg Config, input PromptInput) (string, error) {
	if strings.TrimSpace(input.Question) == "" {
		return "", errors.New("question cannot be empty")
	}
	client := cfg.HTTPClient
	if client == nil {
		client = http.DefaultClient
	}

	userMsg := formatPrompt(input)
	switch cfg.Provider {
	case ProviderOpenAI:
		return askOpenAI(ctx, client, cfg, userMsg)
	case ProviderAnthropic:
		return askAnthropic(ctx, client, cfg, userMsg)
	case ProviderGemini:
		return askGemini(ctx, client, cfg, userMsg)
	default:
		return "", fmt.Errorf("unsupported provider %q (expected openai, anthropic, or gemini)", cfg.Provider)
	}
}

func formatPrompt(in PromptInput) string {
	return fmt.Sprintf(
		"Hardware: OS=%s/%s GPU=%s (%d MiB VRAM) RAM=%d MiB CPU=%d threads (%d P-cores, hybrid=%v)\n"+
			"Model: %s (arch=%s, blocks=%d, MoE=%v, looped=%v, ~%d MiB/layer)\n"+
			"Current Config: ctx=%d kv=%s gpu_looped_layers=%d threads=%d/-tb %d batch=%d ubatch=%d ot=%s\n"+
			"VRAM Estimate: %d / %d MiB (headroom=%d MiB, oom=%v, est=%.1f tok/s)\n\n"+
			"User Request: %s",
		in.Hardware.OS, in.Hardware.Arch, in.Hardware.GPUName, in.Hardware.GPUVRAMMiB,
		in.Hardware.SystemRAMMiB, in.Hardware.CPUThreads, in.Hardware.PCoreCount, in.Hardware.IsHybridCPU,
		in.Model.FileName, in.Model.Architecture, in.Model.BlockCount, in.Model.IsMoE, in.Model.HasLoopedLayers, in.Model.EstimatedLayerMiB,
		in.Config.CtxSize, in.Config.KVCacheType, in.Config.GPULoopedLayers, in.Config.Threads, in.Config.ThreadsBatch,
		in.Config.BatchSize, in.Config.UBatchSize, in.Budget.OTRegex,
		in.Budget.TotalUsedMiB, in.Hardware.GPUVRAMMiB, in.Budget.HeadroomMiB, in.Budget.IsOOM, in.Budget.EstTokPerSec,
		in.Question,
	)
}

func askOpenAI(ctx context.Context, client *http.Client, cfg Config, userMsg string) (string, error) {
	base := strings.TrimRight(cfg.BaseURL, "/")
	if base == "" {
		base = "https://api.openai.com/v1"
	}
	model := cfg.Model
	if model == "" {
		model = "gpt-4o-mini"
	}

	payload := map[string]any{
		"model": model,
		"messages": []map[string]string{
			{"role": "system", "content": systemPrompt},
			{"role": "user", "content": userMsg},
		},
	}
	body, _ := json.Marshal(payload)
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, base+"/chat/completions", bytes.NewReader(body))
	if err != nil {
		return "", err
	}
	req.Header.Set("Content-Type", "application/json")
	if cfg.APIKey != "" {
		req.Header.Set("Authorization", "Bearer "+cfg.APIKey)
	}

	resp, err := client.Do(req)
	if err != nil {
		return "", err
	}
	defer resp.Body.Close()
	raw, err := io.ReadAll(resp.Body)
	if err != nil {
		return "", err
	}
	if resp.StatusCode >= 400 {
		return "", fmt.Errorf("openai-compatible server HTTP %d: %s", resp.StatusCode, strings.TrimSpace(string(raw)))
	}

	var parsed struct {
		Choices []struct {
			Message struct {
				Content string `json:"content"`
			} `json:"message"`
		} `json:"choices"`
	}
	if err := json.Unmarshal(raw, &parsed); err != nil {
		return "", fmt.Errorf("parse openai response: %w", err)
	}
	if len(parsed.Choices) == 0 {
		return "", errors.New("openai-compatible server returned no choices")
	}
	return strings.TrimSpace(parsed.Choices[0].Message.Content), nil
}

func askAnthropic(ctx context.Context, client *http.Client, cfg Config, userMsg string) (string, error) {
	base := strings.TrimRight(cfg.BaseURL, "/")
	if base == "" {
		base = "https://api.anthropic.com"
	}
	model := cfg.Model
	if model == "" {
		model = "claude-3-5-sonnet-latest"
	}

	payload := map[string]any{
		"model":      model,
		"max_tokens": 1024,
		"system":     systemPrompt,
		"messages": []map[string]string{
			{"role": "user", "content": userMsg},
		},
	}
	body, _ := json.Marshal(payload)
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, base+"/v1/messages", bytes.NewReader(body))
	if err != nil {
		return "", err
	}
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("anthropic-version", "2023-06-01")
	if cfg.APIKey != "" {
		req.Header.Set("x-api-key", cfg.APIKey)
	}

	resp, err := client.Do(req)
	if err != nil {
		return "", err
	}
	defer resp.Body.Close()
	raw, err := io.ReadAll(resp.Body)
	if err != nil {
		return "", err
	}
	if resp.StatusCode >= 400 {
		return "", fmt.Errorf("anthropic-compatible server HTTP %d: %s", resp.StatusCode, strings.TrimSpace(string(raw)))
	}

	var parsed struct {
		Content []struct {
			Type string `json:"type"`
			Text string `json:"text"`
		} `json:"content"`
	}
	if err := json.Unmarshal(raw, &parsed); err != nil {
		return "", fmt.Errorf("parse anthropic response: %w", err)
	}
	for _, block := range parsed.Content {
		if block.Text != "" {
			return strings.TrimSpace(block.Text), nil
		}
	}
	return "", errors.New("anthropic-compatible server returned empty content")
}

func askGemini(ctx context.Context, client *http.Client, cfg Config, userMsg string) (string, error) {
	base := strings.TrimRight(cfg.BaseURL, "/")
	if base == "" {
		base = "https://generativelanguage.googleapis.com"
	}
	model := cfg.Model
	if model == "" {
		model = "gemini-4-carbon"
	}

	genCfg := map[string]any{}
	if strings.Contains(model, "gemini-4") {
		genCfg["thinkingConfig"] = map[string]string{
			"thinkingLevel": "HIGH",
		}
	}

	payload := map[string]any{
		"systemInstruction": map[string]any{
			"parts": []map[string]string{{"text": systemPrompt}},
		},
		"contents": []map[string]any{
			{
				"role":  "user",
				"parts": []map[string]string{{"text": userMsg}},
			},
		},
	}
	if len(genCfg) > 0 {
		payload["generationConfig"] = genCfg
	}

	body, _ := json.Marshal(payload)
	endpoint := fmt.Sprintf("%s/v1beta/models/%s:generateContent", base, model)
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, endpoint, bytes.NewReader(body))
	if err != nil {
		return "", err
	}
	req.Header.Set("Content-Type", "application/json")
	if cfg.APIKey != "" {
		req.Header.Set("x-goog-api-key", cfg.APIKey)
	}

	resp, err := client.Do(req)
	if err != nil {
		return "", err
	}
	defer resp.Body.Close()
	raw, err := io.ReadAll(resp.Body)
	if err != nil {
		return "", err
	}
	if resp.StatusCode >= 400 {
		return "", fmt.Errorf("gemini-compatible server HTTP %d: %s", resp.StatusCode, strings.TrimSpace(string(raw)))
	}

	var parsed struct {
		Candidates []struct {
			Content struct {
				Parts []struct {
					Text string `json:"text"`
				} `json:"parts"`
			} `json:"content"`
		} `json:"candidates"`
	}
	if err := json.Unmarshal(raw, &parsed); err != nil {
		return "", fmt.Errorf("parse gemini response: %w", err)
	}
	if len(parsed.Candidates) == 0 || len(parsed.Candidates[0].Content.Parts) == 0 {
		return "", errors.New("gemini-compatible server returned no candidates")
	}
	return strings.TrimSpace(parsed.Candidates[0].Content.Parts[0].Text), nil
}
