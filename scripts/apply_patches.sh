#!/usr/bin/env bash
set -euo pipefail

# Apply all .patch files in patches/ in deterministic lexicographical order.
#
# Usage:
#   ./scripts/apply_patches.sh [--patches-dir patches] [--check] [--skip-applied]
#
# Options:
#   --patches-dir <dir>  Directory containing .patch files (default: patches)
#   --check              Dry-run check patches without modifying working tree
#   --skip-applied       Skip patches that are already applied (useful locally)

PATCHES_DIR="patches"
CHECK_ONLY=0
SKIP_APPLIED=0

while [ $# -gt 0 ]; do
  case "$1" in
    --patches-dir)
      if [ $# -lt 2 ]; then
        echo "ERROR: --patches-dir requires a directory path" >&2
        exit 1
      fi
      PATCHES_DIR="$2"
      shift 2
      ;;
    --check)
      CHECK_ONLY=1
      shift
      ;;
    --skip-applied)
      SKIP_APPLIED=1
      shift
      ;;
    -h|--help)
      sed -n '4,13p' "$0" | sed 's/^# \?//'
      exit 0
      ;;
    *)
      echo "ERROR: Unknown argument: $1" >&2
      exit 1
      ;;
  esac
done

if [ ! -d "$PATCHES_DIR" ]; then
  echo "No .patch files found in ${PATCHES_DIR}; continuing with clean source."
  exit 0
fi

CANON_DIR="$(cd "$PATCHES_DIR" && pwd -P)"
PATCH_FILES=()
while IFS= read -r f; do
  [ -n "$f" ] && PATCH_FILES+=("$f")
done < <(find "$PATCHES_DIR" -maxdepth 1 \( -type f -o -type l \) -name '*.patch' | LC_ALL=C sort)

if [ "${#PATCH_FILES[@]}" -eq 0 ]; then
  echo "No .patch files found in ${PATCHES_DIR}; continuing with clean source."
  exit 0
fi

IS_GIT_REPO=0
if command -v git >/dev/null 2>&1 && git rev-parse --is-inside-work-tree >/dev/null 2>&1; then
  IS_GIT_REPO=1
fi

MODE_LABEL="Applying"
if [ "$CHECK_ONLY" -eq 1 ]; then
  MODE_LABEL="Checking"
fi
echo "${MODE_LABEL} ${#PATCH_FILES[@]} patch(es) from ${PATCHES_DIR}:"

for patch_file in "${PATCH_FILES[@]}"; do
  base_name="$(basename "$patch_file")"

  # Refuse symlinks escaping patches_dir
  if [ -L "$patch_file" ]; then
    target_dir="$(cd "$(dirname "$patch_file")" && cd "$(dirname "$(readlink "$patch_file")")" 2>/dev/null && pwd -P || true)"
    case "$target_dir" in
      "$CANON_DIR"|"$CANON_DIR"/*) ;;
      *)
        echo "ERROR: Refusing patch symlink outside '${CANON_DIR}': ${patch_file}" >&2
        exit 1
        ;;
    esac
  fi

  if [ ! -s "$patch_file" ] || [ -z "$(tr -d '[:space:]' < "$patch_file")" ]; then
    echo "ERROR: Patch file is empty: ${base_name}" >&2
    exit 1
  fi

  if [ "$IS_GIT_REPO" -eq 1 ]; then
    # Try exact match first, then EOL-tolerant fallback (handles LF patches on Windows CRLF checkouts)
    matched=0
    for extra_flag in "" "--ignore-space-at-eol"; do
      check_cmd=(git apply --check --whitespace=nowarn)
      apply_cmd=(git apply --whitespace=nowarn)
      if [ -n "$extra_flag" ]; then
        check_cmd+=("$extra_flag")
        apply_cmd+=("$extra_flag")
      fi

      if "${check_cmd[@]}" "$patch_file" >/dev/null 2>&1; then
        matched=1
        if [ "$CHECK_ONLY" -eq 1 ]; then
          echo "  [checked] ${base_name}"
        else
          "${apply_cmd[@]}" "$patch_file"
          echo "  [applied] ${base_name}"
        fi
        break
      fi
    done

    if [ "$matched" -eq 0 ]; then
      if [ "$SKIP_APPLIED" -eq 1 ] && git apply --reverse --check --whitespace=nowarn "$patch_file" >/dev/null 2>&1; then
        echo "  [skipped] ${base_name}"
        continue
      fi
      echo "ERROR: Patch '${base_name}' failed clean check:" >&2
      git apply --check --whitespace=nowarn "$patch_file" >&2 || true
      exit 1
    fi
  else
    if patch -p1 --dry-run --silent --force < "$patch_file" >/dev/null 2>&1; then
      if [ "$CHECK_ONLY" -eq 1 ]; then
        echo "  [checked] ${base_name}"
      else
        patch -p1 < "$patch_file" >/dev/null
        echo "  [applied] ${base_name}"
      fi
    elif [ "$SKIP_APPLIED" -eq 1 ] && patch -p1 -R --dry-run --silent --force < "$patch_file" >/dev/null 2>&1; then
      echo "  [skipped] ${base_name}"
    else
      echo "ERROR: Patch '${base_name}' failed clean check:" >&2
      patch -p1 --dry-run < "$patch_file" >&2 || true
      exit 1
    fi
  fi
done
