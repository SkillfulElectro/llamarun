//go:build unix

package executil

import (
	"fmt"
	"os"
	"os/exec"
	"syscall"
)

// Handoff replaces the current llamarun process directly with targetBin using
// POSIX execve, immediately releasing 100% of llamarun's RAM and VRAM.
func Handoff(targetBin string, args []string, extraEnv []string) error {
	resolved, err := exec.LookPath(targetBin)
	if err != nil {
		return fmt.Errorf("resolve binary %q: %w", targetBin, err)
	}
	argv := append([]string{resolved}, args...)
	env := append(os.Environ(), extraEnv...)
	return syscall.Exec(resolved, argv, env)
}
