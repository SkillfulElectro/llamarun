package probe

import "testing"

func TestParseHelpOutputMainlineVsLegacy(t *testing.T) {
	mainlineHelp := "--spec-type draft-dspark --moe-cache-cpu-share --no-op-offload -fit --load-mode"
	caps := ParseHelpOutput(mainlineHelp)
	if !caps.SupportsDSpark || !caps.SupportsMoeCPUShare || !caps.SupportsNoOpOffload || !caps.SupportsFit {
		t.Fatalf("expected mainline capabilities enabled, got %+v", caps)
	}

	legacyHelp := "--no-op-offload -fit --load-mode --moe-cache-mib"
	legacyCaps := ParseHelpOutput(legacyHelp)
	if legacyCaps.SupportsDSpark {
		t.Fatal("legacy b12588 help should not advertise DSpark")
	}
	if !legacyCaps.SupportsMoeCache || !legacyCaps.SupportsNoOpOffload {
		t.Fatalf("expected legacy flags parsed, got %+v", legacyCaps)
	}
}
