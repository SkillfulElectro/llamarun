package profile

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"

	"github.com/llamarun/llamarun/internal/planner"
)

// Dir returns the cross-platform user config directory for saved profiles.
func Dir() (string, error) {
	base, err := os.UserConfigDir()
	if err != nil {
		return "", err
	}
	return filepath.Join(base, "llamarun", "profiles"), nil
}

// Save writes a named configuration profile as formatted JSON.
func Save(name string, cfg planner.Config) (string, error) {
	dir, err := Dir()
	if err != nil {
		return "", err
	}
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return "", err
	}
	safeName := strings.TrimSuffix(filepath.Base(name), ".json")
	cfg.Name = safeName
	target := filepath.Join(dir, safeName+".json")
	data, err := json.MarshalIndent(cfg, "", "  ")
	if err != nil {
		return "", err
	}
	if err := os.WriteFile(target, data, 0o644); err != nil {
		return "", err
	}
	return target, nil
}

// Load reads a profile from an explicit file path or from the user's profile directory.
func Load(nameOrPath string) (planner.Config, error) {
	path := nameOrPath
	if _, err := os.Stat(path); err != nil {
		dir, derr := Dir()
		if derr != nil {
			return planner.Config{}, fmt.Errorf("locate profile %q: %w", nameOrPath, err)
		}
		if !strings.HasSuffix(path, ".json") {
			path += ".json"
		}
		path = filepath.Join(dir, path)
	}
	raw, err := os.ReadFile(path)
	if err != nil {
		return planner.Config{}, err
	}
	var cfg planner.Config
	if err := json.Unmarshal(raw, &cfg); err != nil {
		return planner.Config{}, err
	}
	return cfg, nil
}
