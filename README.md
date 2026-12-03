# llamarun

A zero-daemon, zero-dependency, cross-platform guided launcher for `llama-server` (`llama.cpp`).

Unlike Electron GUIs or background daemons that hold onto hundreds of megabytes of RAM and VRAM, `llamarun` inspects your GGUF model header and local hardware, guides you through every flag in plain English with a live VRAM budget bar, and hands off execution directly to `llama-server` via `execve` on Unix (releasing **100%** of its own memory immediately).

## Key Features

- **Zero-Overhead Memory Release**: Uses `syscall.Exec` on Linux/macOS to replace the launcher process directly with `llama-server`. On Windows, spawns `llama-server.exe` cleanly and exits.
- **Native GGUF Header Parser**: Reads GGUF v2/v3 headers and tensor tables in milliseconds to detect architecture, MoE expert counts, looped-layer layouts, and exact MiB per block without loading the model.
- **Hardware-Aware Auto-Tuning**:
  - Detects Intel hybrid Performance (P) cores on Linux (`/sys/devices/cpu_core/cpus`) and Apple Silicon P-cores on macOS (`sysctl`) so slow E-cores never stall CPU MoE passes.
  - Queries `nvidia-smi` / `rocm-smi` / unified memory to compute accurate VRAM budgets.
  - Generates outer-layer-first `-ot` regexes automatically for looped MoE models (keeping hot middle layers on GPU).
- **Binary Capability Probing**: Runs `llama-server --help` once so incompatible flags (e.g. `--spec-type draft-dspark` on older builds) are never passed.
- **Test & Auto-Adjust OOM Recovery**: Optionally runs a quick load check before permanent handoff; if `cudaMalloc failed` occurs, parses the exact MiB shortfall and suggests dropping a GPU layer or halving `--ubatch-size`.
- **Optional Multi-Provider LLM Guidance**: Connect any **OpenAI-compatible**, **Anthropic**, or **Google Gemini** server to get tailored configuration tuning advice based on your exact hardware and GGUF snapshot.
- **Zero Lock-In**: Save JSON profiles or export standalone `.sh` / `.ps1` launch scripts at any time.

## Quick Start

### Download Standalone Binary
Download the binary for your OS from the **Releases** page:
- Linux: `llamarun-linux-amd64` / `llamarun-linux-arm64`
- macOS: `llamarun-darwin-amd64` / `llamarun-darwin-arm64`
- Windows: `llamarun-windows-amd64.exe` / `llamarun-windows-arm64.exe`

```bash
chmod +x llamarun-linux-amd64
./llamarun-linux-amd64 --server ./llama-server --model /path/to/model.gguf
```

### Build From Source (Go 1.23+, Zero External Dependencies)

```bash
go test -race ./...
go build -ldflags="-s -w" -o llamarun ./cmd/llamarun
./llamarun --server ./llama-server --model /path/to/Inkling-2-Mini-UD-IQ3_XXS.gguf
```

### Optional LLM Guidance

Pass an OpenAI-compatible, Anthropic, or Gemini endpoint via CLI flags or environment variables:

```bash
# OpenAI or any OpenAI-compatible server (OpenRouter, local llama-server, vLLM)
export LLAMARUN_AI_PROVIDER=openai
export LLAMARUN_AI_BASE_URL=https://api.openai.com/v1
export LLAMARUN_AI_MODEL=gpt-4o-mini
export LLAMARUN_AI_API_KEY=sk-...

# Anthropic
export LLAMARUN_AI_PROVIDER=anthropic
export LLAMARUN_AI_MODEL=claude-3-5-sonnet-latest
export LLAMARUN_AI_API_KEY=sk-ant-...

# Google Gemini (supports thinkingLevel HIGH on gemini-4-carbon)
export LLAMARUN_AI_PROVIDER=gemini
export LLAMARUN_AI_MODEL=gemini-4-carbon
export LLAMARUN_AI_API_KEY=AIza...
```

Then press `a` inside the interactive launcher (or pass `--ask "How can I fit 100K context on 8GB VRAM?"`).

### Release Patches (`patches/`)
Drop numbered `.patch` files directly into `patches/` (e.g. `patches/0001-v0.1.1-fix.patch`, `patches/0002-v0.1.2-feature.patch`):
- **Build-time**: `ci.yml` and `release.yml` automatically apply every `*.patch` in `patches/` in lexicographical order via `bash ./scripts/apply_patches.sh --patches-dir patches` before running tests and building binaries.
- **Apply & update repo**: Trigger **Actions → Apply Patches** (`.github/workflows/apply_patches.yml`) via `workflow_dispatch` to apply pending patches, run `go vet` and `go test -race ./...`, optionally clean up the applied `.patch` files, and commit + push the updated source back to your branch.

### Release Automation
Run **Actions → Release** (`.github/workflows/release.yml`) via `workflow_dispatch` with a SemVer tag (e.g. `v0.1.0`) to apply `patches/`, run tests on Linux, Windows, and macOS, smoke-test native binaries with `--version`, generate `SHA256SUMS.txt`, and publish the GitHub Release.
