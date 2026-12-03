package hardware

import (
	"os"
	"os/exec"
	"runtime"
	"strconv"
	"strings"
)

// Profile describes the host machine's compute and memory characteristics.
type Profile struct {
	OS            string
	Arch          string
	CPUThreads    int
	PCoreCount    int
	IsHybridCPU   bool
	SystemRAMMiB  int
	GPUName       string
	GPUVRAMMiB    int
	UnifiedMemory bool
}

// Detect probes the local OS for CPU topology, system RAM, and GPU VRAM.
func Detect() Profile {
	p := Profile{
		OS:         runtime.GOOS,
		Arch:       runtime.GOARCH,
		CPUThreads: runtime.NumCPU(),
		PCoreCount: runtime.NumCPU() / 2,
	}
	if p.PCoreCount < 2 {
		p.PCoreCount = runtime.NumCPU()
	}

	switch runtime.GOOS {
	case "linux":
		detectLinuxCPU(&p)
		detectLinuxRAM(&p)
		detectNvidiaGPU(&p)
	case "darwin":
		detectMacOS(&p)
	case "windows":
		detectNvidiaGPU(&p)
		if p.SystemRAMMiB == 0 {
			p.SystemRAMMiB = 16384
		}
	}

	if p.GPUVRAMMiB == 0 && !p.UnifiedMemory {
		p.GPUName = "CPU-only (no CUDA/Metal GPU detected)"
	}
	return p
}

// ParseLinuxCPUList parses Linux sysfs CPU range expressions such as "0-11" or "0-5,12-17".
func ParseLinuxCPUList(spec string) int {
	spec = strings.TrimSpace(spec)
	if spec == "" {
		return 0
	}
	total := 0
	for _, part := range strings.Split(spec, ",") {
		part = strings.TrimSpace(part)
		if part == "" {
			continue
		}
		if strings.Contains(part, "-") {
			bounds := strings.SplitN(part, "-", 2)
			start, err1 := strconv.Atoi(strings.TrimSpace(bounds[0]))
			end, err2 := strconv.Atoi(strings.TrimSpace(bounds[1]))
			if err1 == nil && err2 == nil && end >= start {
				total += (end - start) + 1
			}
		} else {
			if _, err := strconv.Atoi(part); err == nil {
				total++
			}
		}
	}
	return total
}

// ParseNvidiaSMIOutput parses the CSV output of "nvidia-smi --query-gpu=name,memory.total --format=csv,noheader,nounits".
func ParseNvidiaSMIOutput(output string) (string, int) {
	lines := strings.Split(strings.TrimSpace(output), "\n")
	if len(lines) == 0 || strings.TrimSpace(lines[0]) == "" {
		return "", 0
	}
	parts := strings.Split(lines[0], ",")
	if len(parts) < 2 {
		return "", 0
	}
	name := strings.TrimSpace(parts[0])
	vram, err := strconv.Atoi(strings.TrimSpace(parts[1]))
	if err != nil {
		return name, 0
	}
	return name, vram
}

func detectLinuxCPU(p *Profile) {
	raw, err := os.ReadFile("/sys/devices/cpu_core/cpus")
	if err == nil {
		logicalP := ParseLinuxCPUList(string(raw))
		if logicalP > 0 && logicalP < p.CPUThreads {
			p.IsHybridCPU = true
			// Intel hybrid P-cores have 2 SMT threads per physical core.
			if logicalP >= 4 && logicalP%2 == 0 {
				p.PCoreCount = logicalP / 2
			} else {
				p.PCoreCount = logicalP
			}
		}
	}
}

func detectLinuxRAM(p *Profile) {
	raw, err := os.ReadFile("/proc/meminfo")
	if err != nil {
		return
	}
	for _, line := range strings.Split(string(raw), "\n") {
		if strings.HasPrefix(line, "MemTotal:") {
			fields := strings.Fields(line)
			if len(fields) >= 2 {
				kb, err := strconv.Atoi(fields[1])
				if err == nil {
					p.SystemRAMMiB = kb / 1024
				}
			}
			return
		}
	}
}

func detectNvidiaGPU(p *Profile) {
	cmd := exec.Command("nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits")
	out, err := cmd.Output()
	if err != nil {
		return
	}
	name, vram := ParseNvidiaSMIOutput(string(out))
	if vram > 0 {
		p.GPUName = name
		p.GPUVRAMMiB = vram
	}
}

func detectMacOS(p *Profile) {
	if out, err := exec.Command("sysctl", "-n", "hw.memsize").Output(); err == nil {
		if bytes, err := strconv.ParseInt(strings.TrimSpace(string(out)), 10, 64); err == nil {
			totalMiB := int(bytes / (1024 * 1024))
			p.SystemRAMMiB = totalMiB
			if runtime.GOARCH == "arm64" {
				p.UnifiedMemory = true
				p.GPUName = "Apple Silicon Unified Metal GPU"
				// macOS reserves ~25% of unified memory for system stability by default.
				p.GPUVRAMMiB = (totalMiB * 3) / 4
			}
		}
	}
	if out, err := exec.Command("sysctl", "-n", "hw.perflevel0.physicalcpu").Output(); err == nil {
		if pCores, err := strconv.Atoi(strings.TrimSpace(string(out))); err == nil && pCores > 0 {
			p.PCoreCount = pCores
			p.IsHybridCPU = pCores < p.CPUThreads
		}
	}
}
