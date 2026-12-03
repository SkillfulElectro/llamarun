package hardware

import "testing"

func TestParseLinuxCPUList(t *testing.T) {
	if got := ParseLinuxCPUList("0-11"); got != 12 {
		t.Fatalf("expected 12 logical P-core threads for 0-11, got %d", got)
	}
	if got := ParseLinuxCPUList("0-5,12-15"); got != 10 {
		t.Fatalf("expected 10 threads for 0-5,12-15, got %d", got)
	}
	if got := ParseLinuxCPUList(""); got != 0 {
		t.Fatalf("expected 0 for empty string, got %d", got)
	}
}

func TestParseNvidiaSMIOutput(t *testing.T) {
	name, vram := ParseNvidiaSMIOutput("NVIDIA GeForce RTX 4060 Laptop GPU, 8188\n")
	if name != "NVIDIA GeForce RTX 4060 Laptop GPU" {
		t.Fatalf("unexpected GPU name: %q", name)
	}
	if vram != 8188 {
		t.Fatalf("expected 8188 MiB, got %d", vram)
	}
}
