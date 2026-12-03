package planner

import (
	"fmt"
	"math"
	"runtime"
	"strconv"
	"strings"

	"github.com/llamarun/llamarun/internal/gguf"
	"github.com/llamarun/llamarun/internal/hardware"
	"github.com/llamarun/llamarun/internal/probe"
)

// Config stores every user-tunable llama-server launch parameter.
type Config struct {
	Name            string   `json:"name"`
	ServerPath      string   `json:"server_path"`
	ModelPath       string   `json:"model_path"`
	DraftModelPath  string   `json:"draft_model_path,omitempty"`
	CtxSize         int      `json:"ctx_size"`
	KVCacheType     string   `json:"kv_cache_type"` // f16, q8_0, q4_0
	GPULoopedLayers int      `json:"gpu_looped_layers"`
	Threads         int      `json:"threads"`
	ThreadsBatch    int      `json:"threads_batch"`
	BatchSize       int      `json:"batch_size"`
	UBatchSize      int      `json:"ubatch_size"`
	FlashAttn       bool     `json:"flash_attn"`
	NoOpOffload     bool     `json:"no_op_offload"`
	Port            int      `json:"port"`
	Temp            float64  `json:"temp"`
	TopP            float64  `json:"top_p"`
	TopK            int      `json:"top_k"`
	MinP            float64  `json:"min_p"`
	ExtraEnv        []string `json:"extra_env,omitempty"`
}

// Budget represents the live VRAM allocation breakdown and estimated speed.
type Budget struct {
	BaseAndAttnMiB   int
	GPULayersMiB     int
	KVCacheMiB       int
	ComputeBufferMiB int
	DraftModelMiB    int
	TotalUsedMiB     int
	HeadroomMiB      int
	IsOOM            bool
	OTRegex          string
	EstTokPerSec     float64
}

// OptionGuide provides plain-English guidance for each configurable knob in the TUI.
type OptionGuide struct {
	Key         string
	Label       string
	PlainHelp   string
	Performance string
}

// Guides returns human-friendly descriptions shown alongside every setting.
func Guides() []OptionGuide {
	return []OptionGuide{
		{
			Key:         "ctx_size",
			Label:       "Context Size (--ctx-size)",
			PlainHelp:   "Maximum conversation + file length the model remembers at once.",
			Performance: "Larger context grows KV cache and compute buffers; 32768 is fastest on 8 GB GPUs, 100000 needs Q8_0 KV.",
		},
		{
			Key:         "kv_cache_type",
			Label:       "KV Cache Precision (-ctk / -ctv)",
			PlainHelp:   "Memory format used to store conversation history in VRAM.",
			Performance: "f16 is lossless and fastest for prefill; q8_0 halves KV VRAM with minimal loss; avoid q4_0 for strict coding.",
		},
		{
			Key:         "gpu_looped_layers",
			Label:       "Pinned GPU Looped Layers (-ot)",
			PlainHelp:   "How many middle looped MoE layers (which execute 3x per token) stay permanently in VRAM.",
			Performance: "Pinning hot looped layers instead of single-pass outer layers gives up to 2x higher tok/s on 8 GB cards.",
		},
		{
			Key:         "ubatch_size",
			Label:       "Micro-Batch Size (--ubatch-size)",
			PlainHelp:   "Chunk size processed simultaneously during prompt reading.",
			Performance: "Halving from 512 -> 128 or 64 slashes CUDA compute buffer VRAM by 2-4x with zero output quality loss.",
		},
		{
			Key:         "threads",
			Label:       "Generation Threads (--threads)",
			PlainHelp:   "CPU threads used for offloaded MoE layers during token generation.",
			Performance: "On Intel hybrid CPUs, match your P-cores (+2 max) instead of all threads so slow E-cores never stall generation.",
		},
	}
}

// DefaultConfig picks sensible hardware-aware defaults for a model and machine.
func DefaultConfig(hw hardware.Profile, info gguf.ModelInfo, caps probe.Capabilities) Config {
	threads := hw.PCoreCount
	if hw.IsHybridCPU && threads+2 <= hw.CPUThreads {
		threads += 2
	}
	if threads < 4 {
		threads = maxInt(1, hw.CPUThreads)
	}
	batchThreads := minInt(hw.CPUThreads, maxInt(threads+4, hw.PCoreCount*2))

	cfg := Config{
		Name:            "default",
		ServerPath:      "llama-server",
		ModelPath:       info.FilePath,
		CtxSize:         32768,
		KVCacheType:     "f16",
		GPULoopedLayers: 12,
		Threads:         threads,
		ThreadsBatch:    batchThreads,
		BatchSize:       512,
		UBatchSize:      128,
		FlashAttn:       true,
		NoOpOffload:     caps.SupportsNoOpOffload,
		Port:            8080,
		Temp:            1.0,
		TopP:            1.0,
		TopK:            0,
		MinP:            0.0,
	}

	// Auto-fit GPU looped layers inside detected VRAM headroom.
	if hw.GPUVRAMMiB > 0 {
		for cfg.GPULoopedLayers > 0 {
			b := CalculateBudget(cfg, hw, info, caps)
			if !b.IsOOM {
				break
			}
			cfg.GPULoopedLayers--
		}
	} else {
		cfg.GPULoopedLayers = 0
	}

	return cfg
}

// BuildLoopedOTRegex generates an outer-layer-first CPU offload regex for 24-block looped MoE models.
func BuildLoopedOTRegex(gpuLoopedLayers int) string {
	if gpuLoopedLayers <= 0 {
		return "exps=CPU"
	}
	if gpuLoopedLayers >= 12 {
		return "blk\\.([0-5]|1[89]|2[0-3])\\.ffn_.*_exps\\.=CPU"
	}
	firstCPUMiddle := 6 + gpuLoopedLayers
	if firstCPUMiddle >= 10 {
		digit := firstCPUMiddle - 10
		return fmt.Sprintf("blk\\.([0-5]|1[%d-9]|2[0-3])\\.ffn_.*_exps\\.=CPU", digit)
	}
	return fmt.Sprintf("blk\\.([0-5]|[%d-9]|1[0-9]|2[0-3])\\.ffn_.*_exps\\.=CPU", firstCPUMiddle)
}

// CalculateBudget estimates VRAM allocation and decode speed for the active configuration.
func CalculateBudget(cfg Config, hw hardware.Profile, info gguf.ModelInfo, caps probe.Capabilities) Budget {
	layerMiB := info.EstimatedLayerMiB
	if layerMiB <= 0 {
		layerMiB = 455
	}
	baseMiB := 1200 // non-expert weights + CUDA runtime overhead
	if info.NonExpertBytes > 0 {
		parsedBase := int(info.NonExpertBytes/(1024*1024)) + 200
		if parsedBase > 600 {
			baseMiB = parsedBase
		}
	}

	gpuLayers := cfg.GPULoopedLayers
	if gpuLayers < 0 {
		gpuLayers = 0
	}
	if gpuLayers > 12 {
		gpuLayers = 12
	}

	gpuLayersMiB := gpuLayers * layerMiB

	kvPer1kF16 := 13.5
	if cfg.CtxSize > 32768 {
		kvPer1kF16 = 33.7
	}
	kvMult := 1.0
	switch cfg.KVCacheType {
	case "q8_0":
		kvMult = 0.5
	case "q4_0":
		kvMult = 0.28
	}
	kvMiB := int(math.Round((float64(cfg.CtxSize) / 1000.0) * kvPer1kF16 * kvMult))

	var computeMiB int
	if !caps.SupportsDSpark && cfg.KVCacheType != "f16" {
		// Legacy b12588 quantized-KV prefill allocates a large attention score matrix.
		computeMiB = int(math.Round(2462.0 * (float64(cfg.CtxSize) / 100000.0) * (float64(cfg.UBatchSize) / 128.0)))
		if computeMiB < 280 {
			computeMiB = 280
		}
	} else {
		computeMiB = int(math.Round(240.0 + 1.8*float64(cfg.UBatchSize)))
	}

	draftMiB := 0
	if cfg.DraftModelPath != "" && caps.SupportsDSpark {
		draftMiB = 504
	}

	totalMiB := baseMiB + gpuLayersMiB + kvMiB + computeMiB + draftMiB
	headroom := hw.GPUVRAMMiB - totalMiB

	cpuPasses := 48 - (gpuLayers * 3)
	msPerTok := 24.5 + float64(gpuLayers)*0.14 + float64(cpuPasses)*1.05
	boost := 1.0
	if draftMiB > 0 {
		boost = 1.38
	}
	estTok := math.Round((1000.0/msPerTok)*boost*10.0) / 10.0

	ot := ""
	if info.IsMoE {
		ot = BuildLoopedOTRegex(gpuLayers)
	}

	return Budget{
		BaseAndAttnMiB:   baseMiB,
		GPULayersMiB:     gpuLayersMiB,
		KVCacheMiB:       kvMiB,
		ComputeBufferMiB: computeMiB,
		DraftModelMiB:    draftMiB,
		TotalUsedMiB:     totalMiB,
		HeadroomMiB:      headroom,
		IsOOM:            hw.GPUVRAMMiB > 0 && headroom < 120,
		OTRegex:          ot,
		EstTokPerSec:     estTok,
	}
}

// BuildArgs constructs the exact llama-server argument slice respecting probed binary capabilities.
func BuildArgs(cfg Config, budget Budget, caps probe.Capabilities) []string {
	args := []string{
		"--model", cfg.ModelPath,
		"--ctx-size", strconv.Itoa(cfg.CtxSize),
		"--n-gpu-layers", "99",
	}

	if caps.SupportsFit {
		args = append(args, "-fit", "off")
	}
	if cfg.FlashAttn {
		args = append(args, "--flash-attn", "on")
	}
	if cfg.KVCacheType != "" && cfg.KVCacheType != "f16" {
		args = append(args, "--cache-type-k", cfg.KVCacheType, "--cache-type-v", cfg.KVCacheType)
	}
	if budget.OTRegex != "" {
		args = append(args, "-ot", budget.OTRegex)
	}
	if cfg.NoOpOffload && caps.SupportsNoOpOffload {
		args = append(args, "--no-op-offload")
	}
	if cfg.DraftModelPath != "" && caps.SupportsDSpark {
		args = append(args,
			"--model-draft", cfg.DraftModelPath,
			"--spec-type", "draft-dspark",
			"--spec-draft-n-max", "2",
			"--n-gpu-layers-draft", "99",
		)
	}

	args = append(args,
		"--threads", strconv.Itoa(cfg.Threads),
		"--threads-batch", strconv.Itoa(cfg.ThreadsBatch),
		"--batch-size", strconv.Itoa(cfg.BatchSize),
		"--ubatch-size", strconv.Itoa(cfg.UBatchSize),
		"--parallel", "1",
	)
	if caps.SupportsLoadMode {
		args = append(args, "--load-mode", "none")
	}

	args = append(args,
		"--jinja",
		"--temp", strconv.FormatFloat(cfg.Temp, 'f', 1, 64),
		"--top-p", strconv.FormatFloat(cfg.TopP, 'f', 1, 64),
		"--top-k", strconv.Itoa(cfg.TopK),
		"--min-p", strconv.FormatFloat(cfg.MinP, 'f', 1, 64),
		"--port", strconv.Itoa(cfg.Port),
	)
	return args
}

// RenderScript exports a portable launch script (.sh on Unix, .ps1 on Windows).
func RenderScript(cfg Config, budget Budget, caps probe.Capabilities) string {
	args := BuildArgs(cfg, budget, caps)
	if runtime.GOOS == "windows" {
		var b strings.Builder
		b.WriteString("# Generated by llamarun\n")
		b.WriteString(fmt.Sprintf("& %q `\n", cfg.ServerPath))
		for i := 0; i < len(args); i++ {
			sep := " `\n"
			if i == len(args)-1 {
				sep = "\n"
			}
			b.WriteString(fmt.Sprintf("  %q%s", args[i], sep))
		}
		return b.String()
	}

	var b strings.Builder
	b.WriteString("#!/usr/bin/env bash\n")
	b.WriteString("# Generated by llamarun (exec releases shell overhead)\n")
	b.WriteString("set -euo pipefail\n\n")
	for _, env := range cfg.ExtraEnv {
		b.WriteString(fmt.Sprintf("export %s\n", env))
	}
	b.WriteString(fmt.Sprintf("exec %q \\\n", cfg.ServerPath))
	for i := 0; i < len(args); i++ {
		sep := " \\\n"
		if i == len(args)-1 {
			sep = "\n"
		}
		b.WriteString(fmt.Sprintf("  %q%s", args[i], sep))
	}
	return b.String()
}

func minInt(a, b int) int {
	if a < b {
		return a
	}
	return b
}

func maxInt(a, b int) int {
	if a > b {
		return a
	}
	return b
}
