package tui

import (
	"bufio"
	"bytes"
	"context"
	"fmt"
	"os"
	"os/exec"
	"strconv"
	"strings"
	"time"

	"github.com/llamarun/llamarun/internal/advisor"
	"github.com/llamarun/llamarun/internal/gguf"
	"github.com/llamarun/llamarun/internal/hardware"
	"github.com/llamarun/llamarun/internal/oom"
	"github.com/llamarun/llamarun/internal/planner"
	"github.com/llamarun/llamarun/internal/probe"
	"github.com/llamarun/llamarun/internal/profile"
)

// App drives the zero-VRAM-overhead interactive terminal configurator.
type App struct {
	hw     hardware.Profile
	info   gguf.ModelInfo
	caps   probe.Capabilities
	cfg    planner.Config
	advCfg advisor.Config
	reader *bufio.Reader
}

// New initializes the interactive launcher UI.
func New(hw hardware.Profile, info gguf.ModelInfo, caps probe.Capabilities, cfg planner.Config, advCfg advisor.Config) *App {
	return &App{
		hw:     hw,
		info:   info,
		caps:   caps,
		cfg:    cfg,
		advCfg: advCfg,
		reader: bufio.NewReader(os.Stdin),
	}
}

// Run displays the guided configuration screen until the user chooses Launch or Quit.
func (a *App) Run() (planner.Config, bool, error) {
	for {
		budget := planner.CalculateBudget(a.cfg, a.hw, a.info, a.caps)
		a.render(budget)

		fmt.Print("\nSelect [1-7, t=Test OOM, a=AI Advisor, s=Save, e=Export, l=Launch & Release Memory, q=Quit]: ")
		line, err := a.reader.ReadString('\n')
		if err != nil {
			return a.cfg, false, err
		}
		choice := strings.ToLower(strings.TrimSpace(line))

		switch choice {
		case "1":
			a.cfg.ModelPath = a.promptString("GGUF model path", a.cfg.ModelPath)
		case "2":
			a.cfg.CtxSize = a.promptInt("Context size (--ctx-size, e.g. 32768 or 100000)", a.cfg.CtxSize)
		case "3":
			kv := a.promptString("KV cache type (f16, q8_0, q4_0)", a.cfg.KVCacheType)
			if kv == "f16" || kv == "q8_0" || kv == "q4_0" {
				a.cfg.KVCacheType = kv
			}
		case "4":
			a.cfg.GPULoopedLayers = a.promptInt("Pinned GPU looped layers (0-12)", a.cfg.GPULoopedLayers)
		case "5":
			a.cfg.UBatchSize = a.promptInt("Micro-batch size (--ubatch-size, e.g. 32, 64, 128)", a.cfg.UBatchSize)
		case "6":
			a.cfg.Threads = a.promptInt("Generation CPU threads (--threads)", a.cfg.Threads)
		case "7":
			a.cfg.DraftModelPath = a.promptString("Optional DSpark draft GGUF path (blank to disable)", a.cfg.DraftModelPath)
		case "t":
			a.testAndAutoAdjust(budget)
		case "a":
			a.runAdvisor(budget)
		case "s":
			name := a.promptString("Profile name", a.cfg.Name)
			if path, err := profile.Save(name, a.cfg); err != nil {
				fmt.Printf("Save error: %v\n", err)
			} else {
				fmt.Printf("Saved profile to %s\n", path)
			}
			a.waitEnter()
		case "e":
			outPath := a.promptString("Export script path", "launch-llama.sh")
			script := planner.RenderScript(a.cfg, budget, a.caps)
			if err := os.WriteFile(outPath, []byte(script), 0o755); err != nil {
				fmt.Printf("Export error: %v\n", err)
			} else {
				fmt.Printf("Exported script to %s\n", outPath)
			}
			a.waitEnter()
		case "l", "launch":
			return a.cfg, true, nil
		case "q", "quit":
			return a.cfg, false, nil
		}
	}
}

func (a *App) testAndAutoAdjust(b planner.Budget) {
	fmt.Println("\nRunning short load probe (12s timeout) to detect VRAM OOM before handoff...")
	ctx, cancel := context.WithTimeout(context.Background(), 12*time.Second)
	defer cancel()
	args := planner.BuildArgs(a.cfg, b, a.caps)
	cmd := exec.CommandContext(ctx, a.cfg.ServerPath, args...)
	cmd.Env = append(os.Environ(), a.cfg.ExtraEnv...)
	var stderr bytes.Buffer
	cmd.Stderr = &stderr
	_ = cmd.Run()

	diag := oom.AnalyzeStderr(stderr.String(), a.info.EstimatedLayerMiB, a.cfg.UBatchSize)
	if !diag.Detected {
		fmt.Println("No OOM detected during probe window. Safe to press [l] to launch & release memory.")
		a.waitEnter()
		return
	}
	fmt.Printf("OOM detected: %s\n", diag.Suggestion)
	ans := strings.ToLower(a.promptString("Apply automatic adjustment now? (y/n)", "y"))
	if ans == "y" || ans == "yes" {
		if diag.HalveUBatch && a.cfg.UBatchSize > 32 {
			a.cfg.UBatchSize /= 2
		} else if a.cfg.GPULoopedLayers >= diag.DropLayers {
			a.cfg.GPULoopedLayers -= diag.DropLayers
		}
	}
	a.waitEnter()
}

func (a *App) render(b planner.Budget) {
	fmt.Print("\033[H\033[2J")
	fmt.Println("================================================================================")
	fmt.Println("  llamarun — Zero-Daemon Guided Launcher for llama.cpp")
	fmt.Println("================================================================================")
	fmt.Printf("  Hardware : %s (%d MiB VRAM) | %d MiB RAM | %d threads (%d P-cores)\n",
		a.hw.GPUName, a.hw.GPUVRAMMiB, a.hw.SystemRAMMiB, a.hw.CPUThreads, a.hw.PCoreCount)
	fmt.Printf("  Model    : %s (arch=%s, MoE=%v, looped=%v)\n",
		a.info.FileName, a.info.Architecture, a.info.IsMoE, a.info.HasLoopedLayers)
	fmt.Println("--------------------------------------------------------------------------------")

	// Visual VRAM bar
	barWidth := 44
	filled := 0
	if a.hw.GPUVRAMMiB > 0 {
		filled = (b.TotalUsedMiB * barWidth) / a.hw.GPUVRAMMiB
		if filled > barWidth {
			filled = barWidth
		}
	}
	bar := strings.Repeat("#", filled) + strings.Repeat("-", barWidth-filled)
	status := "OK"
	if b.IsOOM {
		status = "OVER VRAM BUDGET (OOM RISK)"
	}
	fmt.Printf("  VRAM [%s] %d / %d MiB  [%s]\n", bar, b.TotalUsedMiB, a.hw.GPUVRAMMiB, status)
	fmt.Printf("       Base: %d MiB | GPU Layers: %d MiB | KV: %d MiB | Compute: %d MiB | Est: %.1f tok/s\n",
		b.BaseAndAttnMiB, b.GPULayersMiB, b.KVCacheMiB, b.ComputeBufferMiB, b.EstTokPerSec)
	fmt.Println("--------------------------------------------------------------------------------")
	fmt.Printf("  [1] Model Path        : %s\n", a.cfg.ModelPath)
	fmt.Printf("  [2] Context Size      : %d  (32K fastest on 8 GB; 100K pairs best with q8_0 KV)\n", a.cfg.CtxSize)
	fmt.Printf("  [3] KV Cache Type     : %s  (f16=lossless/fast prefill, q8_0=half VRAM, q4_0=lossy)\n", a.cfg.KVCacheType)
	fmt.Printf("  [4] GPU Looped Layers : %d/12 (keeps 3x looped middle layers on GPU via -ot)\n", a.cfg.GPULoopedLayers)
	fmt.Printf("  [5] Micro-Batch (-ub) : %d  (halving cuts CUDA compute buffer ~2x)\n", a.cfg.UBatchSize)
	fmt.Printf("  [6] CPU Threads (-t)  : %d  (match P-cores to avoid E-core stalls)\n", a.cfg.Threads)
	fmt.Printf("  [7] DSpark Draft GGUF : %s\n", displayOrNone(a.cfg.DraftModelPath))
	fmt.Println("--------------------------------------------------------------------------------")
	fmt.Printf("  Generated Command:\n  %s %s\n", a.cfg.ServerPath, strings.Join(planner.BuildArgs(a.cfg, b, a.caps), " "))
}

func (a *App) runAdvisor(b planner.Budget) {
	if a.advCfg.Provider == "" {
		p := a.promptString("LLM Provider (openai, anthropic, gemini)", "openai")
		a.advCfg.Provider = advisor.Provider(p)
		a.advCfg.BaseURL = a.promptString("Base URL (blank for default)", a.advCfg.BaseURL)
		a.advCfg.Model = a.promptString("Model name (blank for default)", a.advCfg.Model)
		a.advCfg.APIKey = a.promptString("API Key (or set LLAMARUN_AI_API_KEY env var)", a.advCfg.APIKey)
	}
	q := a.promptString("Ask the advisor (e.g. How do I fit 100K context safely?)", "Review my current settings and suggest speed/VRAM optimizations.")
	fmt.Println("\nQuerying advisor...")
	ctx, cancel := context.WithTimeout(context.Background(), 60*time.Second)
	defer cancel()
	reply, err := advisor.Ask(ctx, a.advCfg, advisor.PromptInput{
		Hardware: a.hw,
		Model:    a.info,
		Config:   a.cfg,
		Budget:   b,
		Question: q,
	})
	if err != nil {
		fmt.Printf("\nAdvisor error: %v\n", err)
	} else {
		fmt.Printf("\n--- Advisor Guidance ---\n%s\n------------------------\n", reply)
	}
	a.waitEnter()
}

func (a *App) promptString(label, current string) string {
	fmt.Printf("%s [%s]: ", label, current)
	line, err := a.reader.ReadString('\n')
	if err != nil {
		return current
	}
	trimmed := strings.TrimSpace(line)
	if trimmed == "" {
		return current
	}
	return trimmed
}

func (a *App) promptInt(label string, current int) int {
	raw := a.promptString(label, strconv.Itoa(current))
	v, err := strconv.Atoi(raw)
	if err != nil || v < 0 {
		return current
	}
	return v
}

func (a *App) waitEnter() {
	fmt.Print("Press Enter to continue...")
	_, _ = a.reader.ReadString('\n')
}

func displayOrNone(s string) string {
	if strings.TrimSpace(s) == "" {
		return "(disabled)"
	}
	return s
}
