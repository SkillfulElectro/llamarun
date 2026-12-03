package profile

import (
	"os"
	"path/filepath"
	"testing"

	"github.com/llamarun/llamarun/internal/planner"
)

func TestLoadExplicitJSONProfile(t *testing.T) {
	tmp := t.TempDir()
	file := filepath.Join(tmp, "sample.json")
	content := `{"name":"sample","server_path":"./llama-server","model_path":"/m.gguf","ctx_size":32768,"kv_cache_type":"f16","gpu_looped_layers":12,"threads":8,"threads_batch":14,"batch_size":512,"ubatch_size":128,"port":8080}`
	if err := os.WriteFile(file, []byte(content), 0o644); err != nil {
		t.Fatal(err)
	}
	cfg, err := Load(file)
	if err != nil {
		t.Fatalf("Load failed: %v", err)
	}
	if cfg.CtxSize != 32768 || cfg.GPULoopedLayers != 12 || cfg.Threads != 8 {
		t.Fatalf("unexpected loaded config: %+v", cfg)
	}
	_ = planner.Config{}
}
