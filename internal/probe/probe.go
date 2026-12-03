package probe

import (
	"os/exec"
	"strings"
)

// Capabilities tracks CLI flags supported by the user's installed llama-server binary.
type Capabilities struct {
	SupportsDSpark       bool
	SupportsFit          bool
	SupportsNoOpOffload  bool
	SupportsLoadMode     bool
	SupportsMoeCache     bool
	SupportsMoeCPUShare  bool
	SupportsReasoningPre bool
}

// ParseHelpOutput inspects "llama-server --help" text to detect supported features.
func ParseHelpOutput(helpText string) Capabilities {
	return Capabilities{
		SupportsDSpark:       strings.Contains(helpText, "draft-dspark") || strings.Contains(helpText, "--spec-type"),
		SupportsFit:          strings.Contains(helpText, "-fit") || strings.Contains(helpText, "--fit"),
		SupportsNoOpOffload:  strings.Contains(helpText, "--no-op-offload"),
		SupportsLoadMode:     strings.Contains(helpText, "--load-mode"),
		SupportsMoeCache:     strings.Contains(helpText, "--moe-cache-mib"),
		SupportsMoeCPUShare:  strings.Contains(helpText, "--moe-cache-cpu-share"),
		SupportsReasoningPre: strings.Contains(helpText, "--no-reasoning-preserve"),
	}
}

// DetectCapabilities executes "<serverPath> --help" once and parses supported flags.
func DetectCapabilities(serverPath string) Capabilities {
	cmd := exec.Command(serverPath, "--help")
	out, err := cmd.CombinedOutput()
	if err != nil && len(out) == 0 {
		// Conservative defaults compatible with modern and b12588 builds.
		return Capabilities{
			SupportsFit:         true,
			SupportsNoOpOffload: true,
			SupportsLoadMode:    true,
		}
	}
	return ParseHelpOutput(string(out))
}
