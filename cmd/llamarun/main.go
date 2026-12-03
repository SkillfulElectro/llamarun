package main

import (
	"context"
	"flag"
	"fmt"
	"os"
	"time"

	"github.com/llamarun/llamarun/internal/advisor"
	"github.com/llamarun/llamarun/internal/executil"
	"github.com/llamarun/llamarun/internal/gguf"
	"github.com/llamarun/llamarun/internal/hardware"
	"github.com/llamarun/llamarun/internal/planner"
	"github.com/llamarun/llamarun/internal/probe"
	"github.com/llamarun/llamarun/internal/profile"
	"github.com/llamarun/llamarun/internal/tui"
)

var version = "dev"

func main() {
	var (
		serverPath   = flag.String("server", "llama-server", "Path to llama-server binary")
		modelPath    = flag.String("model", "", "Path to GGUF model file")
		draftPath    = flag.String("draft", "", "Optional path to speculative draft GGUF (e.g. DSpark)")
		profileName  = flag.String("profile", "", "Load a saved JSON profile by name or file path")
		exportScript = flag.String("export", "", "Write a standalone launch script (.sh or .ps1) and exit")
		nonInter     = flag.Bool("run", false, "Skip interactive TUI and exec llama-server immediately")
		showVersion  = flag.Bool("version", false, "Print llamarun version and exit")
		aiProvider   = flag.String("ai-provider", os.Getenv("LLAMARUN_AI_PROVIDER"), "Optional LLM advisor provider: openai, anthropic, gemini")
		aiBaseURL    = flag.String("ai-base-url", os.Getenv("LLAMARUN_AI_BASE_URL"), "Optional custom API base URL for OpenAI/Anthropic/Gemini compatible server")
		aiModel      = flag.String("ai-model", os.Getenv("LLAMARUN_AI_MODEL"), "Optional LLM advisor model name")
		aiAPIKey     = flag.String("ai-api-key", os.Getenv("LLAMARUN_AI_API_KEY"), "Optional LLM advisor API key")
		askQuestion  = flag.String("ask", "", "Ask the configured LLM advisor a question and exit")
	)
	flag.Parse()

	if *showVersion {
		fmt.Printf("llamarun %s\n", version)
		return
	}

	hw := hardware.Detect()

	var info gguf.ModelInfo
	if *modelPath != "" {
		parsed, err := gguf.Inspect(*modelPath)
		if err != nil {
			fmt.Fprintf(os.Stderr, "warning: could not parse GGUF header (%v); using fallback heuristics\n", err)
			info = gguf.FallbackInfo(*modelPath)
		} else {
			info = parsed
		}
	} else {
		info = gguf.FallbackInfo("model.gguf")
	}

	caps := probe.DetectCapabilities(*serverPath)
	cfg := planner.DefaultConfig(hw, info, caps)
	cfg.ServerPath = *serverPath
	if *modelPath != "" {
		cfg.ModelPath = *modelPath
	}
	if *draftPath != "" {
		cfg.DraftModelPath = *draftPath
	}

	if *profileName != "" {
		loaded, err := profile.Load(*profileName)
		if err != nil {
			fmt.Fprintf(os.Stderr, "error loading profile %q: %v\n", *profileName, err)
			os.Exit(1)
		}
		cfg = loaded
	}

	advCfg := advisor.Config{
		Provider: advisor.Provider(*aiProvider),
		BaseURL:  *aiBaseURL,
		Model:    *aiModel,
		APIKey:   *aiAPIKey,
	}

	if *askQuestion != "" {
		if advCfg.Provider == "" {
			fmt.Fprintln(os.Stderr, "error: set --ai-provider (openai, anthropic, or gemini) to use --ask")
			os.Exit(1)
		}
		budget := planner.CalculateBudget(cfg, hw, info, caps)
		ctx, cancel := context.WithTimeout(context.Background(), 60*time.Second)
		defer cancel()
		reply, err := advisor.Ask(ctx, advCfg, advisor.PromptInput{
			Hardware: hw,
			Model:    info,
			Config:   cfg,
			Budget:   budget,
			Question: *askQuestion,
		})
		if err != nil {
			fmt.Fprintf(os.Stderr, "advisor error: %v\n", err)
			os.Exit(1)
		}
		fmt.Println(reply)
		return
	}

	if *exportScript != "" {
		budget := planner.CalculateBudget(cfg, hw, info, caps)
		script := planner.RenderScript(cfg, budget, caps)
		if err := os.WriteFile(*exportScript, []byte(script), 0o755); err != nil {
			fmt.Fprintf(os.Stderr, "error writing script: %v\n", err)
			os.Exit(1)
		}
		fmt.Printf("Exported launch script to %s\n", *exportScript)
		return
	}

	if *nonInter {
		budget := planner.CalculateBudget(cfg, hw, info, caps)
		args := planner.BuildArgs(cfg, budget, caps)
		if err := executil.Handoff(cfg.ServerPath, args, cfg.ExtraEnv); err != nil {
			fmt.Fprintf(os.Stderr, "failed to launch llama-server: %v\n", err)
			os.Exit(1)
		}
		return
	}

	app := tui.New(hw, info, caps, cfg, advCfg)
	finalCfg, shouldLaunch, err := app.Run()
	if err != nil {
		fmt.Fprintf(os.Stderr, "tui error: %v\n", err)
		os.Exit(1)
	}
	if !shouldLaunch {
		return
	}

	budget := planner.CalculateBudget(finalCfg, hw, info, caps)
	args := planner.BuildArgs(finalCfg, budget, caps)
	fmt.Printf("\nHanding off to %s (releasing llamarun memory)...\n\n", finalCfg.ServerPath)
	if err := executil.Handoff(finalCfg.ServerPath, args, finalCfg.ExtraEnv); err != nil {
		fmt.Fprintf(os.Stderr, "failed to launch llama-server: %v\n", err)
		os.Exit(1)
	}
}
