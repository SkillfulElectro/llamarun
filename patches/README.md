# Release Patches

Place unified diff `.patch` files in this directory to customize `llamarun` before binaries are built in CI and GitHub Releases, or to commit them directly into the repository via the **Apply Patches** workflow.

## How it works

1. Any file ending in `.patch` directly inside `patches/` is discovered automatically and applied in **lexicographical filename order** (for example: `0001-v0.1.1-fix-port.patch`, `0002-v0.1.2-tune-kv.patch`).
2. Non-`.patch` files (such as this `README.md`) are ignored.
3. During GitHub Actions builds (`ci.yml` and `release.yml`), patches are applied via:
   ```bash
   bash ./scripts/apply_patches.sh --patches-dir patches
   ```
   before running `go vet ./...`, `go test -race -v ./...`, and building standalone binaries.
4. To permanently apply the `.patch` files and push the updated source back to your branch, manually trigger **Actions → Apply Patches** (`.github/workflows/apply_patches.yml`).

## Naming convention

Use a zero-padded numeric prefix so patch order is explicit and deterministic:

- `patches/0001-v0.1.1-default-port.patch`
- `patches/0002-v0.1.2-moe-regex-update.patch`

## Creating and testing a patch locally

```bash
# Make changes locally, then export a standard git diff:
git diff > patches/0001-v0.1.1-my-change.patch

# Dry-run check without modifying working tree:
bash ./scripts/apply_patches.sh --patches-dir patches --check

# Apply patches locally (skipping any already applied):
bash ./scripts/apply_patches.sh --patches-dir patches --skip-applied
```
