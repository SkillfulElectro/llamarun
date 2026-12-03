package oom

import (
	"fmt"
	"math"
	"regexp"
	"strconv"
	"strings"
)

// Diagnosis captures an out-of-memory failure parsed from llama-server stderr.
type Diagnosis struct {
	Detected         bool
	FailedAllocMiB   float64
	FailedBufferKind string
	Suggestion       string
	DropLayers       int
	HalveUBatch      bool
}

var allocMiBRegex = regexp.MustCompile("allocating\\s+([0-9]+(?:\\.[0-9]+)?)\\s+MiB.*out of memory")

// AnalyzeStderr checks llama-server stderr logs for CUDA/Vulkan/Metal OOM errors
// and computes concrete auto-recovery steps.
func AnalyzeStderr(stderr string, layerMiB int, currentUBatch int) Diagnosis {
	lower := strings.ToLower(stderr)
	if !strings.Contains(lower, "out of memory") && !strings.Contains(lower, "failed to allocate") {
		return Diagnosis{}
	}

	diag := Diagnosis{Detected: true}
	if m := allocMiBRegex.FindStringSubmatch(stderr); len(m) == 2 {
		if v, err := strconv.ParseFloat(m[1], 64); err == nil {
			diag.FailedAllocMiB = v
		}
	}
	if strings.Contains(lower, "compute pp buffers") || strings.Contains(lower, "compute buffers") {
		diag.FailedBufferKind = "compute_buffer"
	} else {
		diag.FailedBufferKind = "weights_or_kv"
	}

	if layerMiB <= 0 {
		layerMiB = 450
	}

	if diag.FailedBufferKind == "compute_buffer" && currentUBatch > 32 && diag.FailedAllocMiB >= 600 {
		diag.HalveUBatch = true
		diag.DropLayers = 1
		diag.Suggestion = fmt.Sprintf(
			"Compute buffer failed allocating %.0f MiB. Halve --ubatch-size to %d (cuts buffer ~50%%) or move 1 looped layer to CPU.",
			diag.FailedAllocMiB, currentUBatch/2,
		)
		return diag
	}

	layers := int(math.Ceil(diag.FailedAllocMiB / float64(layerMiB)))
	if layers < 1 {
		layers = 1
	}
	diag.DropLayers = layers
	diag.Suggestion = fmt.Sprintf(
		"VRAM allocation failed (%.0f MiB). Offload %d additional layer(s) to CPU or reduce --ctx-size.",
		diag.FailedAllocMiB, layers,
	)
	return diag
}
