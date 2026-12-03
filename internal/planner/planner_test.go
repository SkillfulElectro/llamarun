package planner

import (
	"strings"
	"testing"

	"github.com/llamarun/llamarun/internal/gguf"
	"github.com/llamarun/llamarun/internal/hardware"
	"github.com/llamarun/llamarun/internal/probe"
)

func TestBuildLoopedOTRegex(t *testing.T) {
	cases := []struct {
		layers int
		want   string
	}{
		{0, "exps=CPU"},
		{12, "blk\\.([0-5]|1[89]|2[0-3])\\.ffn_.*_exps\\.=CPU"},
		{8, "blk\\.([0-5]|1[4-9]|2[0-3])\\.ffn_.*_exps\\.=CPU"},
		{4, "blk\\.([0-5]|1[0-9]|2[0-3])\\.ffn_.*_exps\\.=CPU"},
		{2, "blk\\.([0-5]|[8-9]|1[0-9]|2[0-3])\\.ffn_.*_exps\\.=CPU"},
	}
	for _, tc := range cases {
		got := BuildLoopedOTRegex(tc.layers)
		if got != tc.want {
			t.Errorf("BuildLoopedOTRegex(%d) = %q, want %q", tc.layers, got, tc.want)
		}
	}
}

func TestCalculateBudgetRTX4060Calibration(t *testing.T) {
	hw := hardware.Profile{
		OS:          "linux",
		CPUThreads:  20,
		PCoreCount:  6,
		IsHybridCPU: true,
		GPUVRAMMiB:  8188,
	}
	info := gguf.FallbackInfo("Inkling-2-Mini-UD-IQ3_XXS.gguf")
	info.EstimatedLayerMiB = 455
	caps := probe.Capabilities{SupportsFit: true, SupportsNoOpOffload: true, SupportsLoadMode: true}

	// 32K F16 with all 12 looped layers should fit comfortably (~7.7 GiB / 8.18 GiB)
	cfg32k := DefaultConfig(hw, info, caps)
	cfg32k.CtxSize = 32768
	cfg32k.KVCacheType = "f16"
	cfg32k.GPULoopedLayers = 12
	b32 := CalculateBudget(cfg32k, hw, info, caps)
	if b32.IsOOM {
		t.Fatalf("expected 32K F16 12-layer config to fit in 8188 MiB, got total=%d MiB", b32.TotalUsedMiB)
	}

	// 100K Q8_0 on legacy b12588 at ubatch=128 with 8 layers should flag OOM
	cfg100kOOM := cfg32k
	cfg100kOOM.CtxSize = 100000
	cfg100kOOM.KVCacheType = "q8_0"
	cfg100kOOM.UBatchSize = 128
	cfg100kOOM.GPULoopedLayers = 8
	bOOM := CalculateBudget(cfg100kOOM, hw, info, caps)
	if !bOOM.IsOOM {
		t.Fatalf("expected 100K Q8_0 ubatch=128 8-layer config to trigger OOM on 8188 MiB, got total=%d", bOOM.TotalUsedMiB)
	}
}

func TestBuildArgsOmitsDSparkWhenUnsupported(t *testing.T) {
	cfg := Config{
		ModelPath:      "/models/inkling.gguf",
		DraftModelPath: "/models/dspark.gguf",
		CtxSize:        32768,
		KVCacheType:    "q8_0",
		Threads:        8,
		ThreadsBatch:   14,
		BatchSize:      512,
		UBatchSize:     128,
		Port:           8080,
	}
	legacyCaps := probe.Capabilities{SupportsDSpark: false}
	args := BuildArgs(cfg, Budget{}, legacyCaps)
	joined := strings.Join(args, " ")
	if strings.Contains(joined, "draft-dspark") {
		t.Fatalf("should not include draft-dspark when binary does not support it: %s", joined)
	}

	mainlineCaps := probe.Capabilities{SupportsDSpark: true}
	argsMain := BuildArgs(cfg, Budget{}, mainlineCaps)
	joinedMain := strings.Join(argsMain, " ")
	if !strings.Contains(joinedMain, "draft-dspark") {
		t.Fatalf("expected draft-dspark when binary supports it: %s", joinedMain)
	}
}
