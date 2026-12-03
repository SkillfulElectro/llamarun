//go:build windows

package executil

import (
	"fmt"
	"os"
	"os/exec"
)

// Handoff launches targetBin attached to the current console stdio on Windows.
// Windows does not provide POSIX execve process replacement, so llamarun waits
// only if needed or hands off stdio cleanly without spawning a background daemon.
func Handoff(targetBin string, args []string, extraEnv []string) error {
	resolved, err := exec.LookPath(targetBin)
	if err != nil {
		return fmt.Errorf("resolve binary %q: %w", targetBin, err)
	}
	cmd := exec.Command(resolved, args...)
	cmd.Stdin = os.Stdin
	cmd.Stdout = os.Stdout
	cmd.Stderr = os.Stderr
	cmd.Env = append(os.Environ(), extraEnv...)
	if err := cmd.Start(); err != nil {
		return fmt.Errorf("start %q: %w", resolved, err)
	}
	return cmd.Wait()
}
