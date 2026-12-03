package oom

import "testing"

func TestAnalyzeStderrComputeBufferOOM(t *testing.T) {
	sample := "0.07.718.713 E ggml_backend_cuda_buffer_type_alloc_buffer: allocating 1230.97 MiB on device 0: cudaMalloc failed: out of memory\nfailed to allocate compute pp buffers"
	diag := AnalyzeStderr(sample, 455, 64)
	if !diag.Detected {
		t.Fatal("expected OOM to be detected")
	}
	if diag.FailedAllocMiB < 1230 || diag.FailedAllocMiB > 1231 {
		t.Fatalf("unexpected FailedAllocMiB: %.2f", diag.FailedAllocMiB)
	}
	if !diag.HalveUBatch {
		t.Fatal("expected HalveUBatch recommendation for compute buffer OOM at ubatch=64")
	}
}

func TestAnalyzeStderrHealthyOutput(t *testing.T) {
	diag := AnalyzeStderr("server_on_li: listening on http://127.0.0.1:8080", 455, 128)
	if diag.Detected {
		t.Fatal("healthy startup log should not trigger OOM diagnosis")
	}
}
