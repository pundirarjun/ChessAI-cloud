#!/usr/bin/env bash
set -euo pipefail

# Persist the clean AlphaZero run state (manifest, checkpoints, replay,
# run_state) to a Kaggle Dataset so training progress survives session
# death. The next session restores the attached dataset from /kaggle/input.
#
# Upload layout: the run dir is packed into a single run_state.zip (the
# kaggle CLI's default dir-mode skips subdirectories, and per-directory
# archives have inconsistent layouts), uploaded next to the required
# dataset-metadata.json.  Restore reverses that exact layout.
#
# Usage: kaggle_persist.sh restore|save [project_root] [config]
#
# Enabled automatically inside Kaggle notebooks (detected via /kaggle/input
# or KAGGLE_KERNEL_RUN_TYPE); credentials come from KAGGLE_USERNAME/KAGGLE_KEY,
# ~/.kaggle/kaggle.json, or Kaggle notebook secrets (scripts/kaggle_creds.sh).
#   KAGGLE_DATASET_SLUG  override the default "$KAGGLE_USERNAME/chessai-clean-az-run"
#   KAGGLE_RUN_STATE_INPUT  exact mounted /kaggle/input/.../run_state.zip path
#   PERSIST=0            disable entirely
#   START_FRESH=1        explicitly allow a new run if no input snapshot exists

ACTION="${1:-}"
PROJECT_ROOT="${2:-/kaggle/working/ChessAI-cloud}"
CONFIG="${3:-$PROJECT_ROOT/configs/clean_az.json}"
case "$ACTION" in
  restore|save) ;;
  *) echo "usage: $0 restore|save [project_root]" >&2; exit 2 ;;
esac

if [ "${PERSIST:-1}" = "0" ]; then
  echo "[persist] disabled via PERSIST=0"
  exit 0
fi
if ! { [ -d /kaggle/input ] || [ -n "${KAGGLE_KERNEL_RUN_TYPE:-}" ]; }; then
  echo "[persist] not a Kaggle notebook; skipping $ACTION"
  exit 0
fi

cd "$PROJECT_ROOT"
# Credentials: env vars, ~/.kaggle/kaggle.json, or Kaggle notebook secrets.
source scripts/kaggle_creds.sh
if ! kaggle_resolve_credentials; then
  echo "[persist] Kaggle credentials are required to save and resume run state." >&2
  exit 1
fi

SLUG="${KAGGLE_DATASET_SLUG:-${KAGGLE_USERNAME:-arjunthakur9999}/chessai-clean-az-run}"
DATASET_NAME="${SLUG##*/}"
command -v kaggle >/dev/null 2>&1 || python -m pip install --quiet kaggle

RUN_DIR="$(python -c "import sys; from az.config import RunConfig; print(RunConfig.load_json(sys.argv[1]).root.as_posix())" "$CONFIG")"

CLEANUP_DIRS=()
cleanup() {
  local d
  for d in "${CLEANUP_DIRS[@]}"; do rm -rf "$d"; done
}
trap cleanup EXIT

# Translate a path for Windows Python when running under Git bash (local
# tests); a no-op on Kaggle/Linux where cygpath does not exist.
wpath() {
  if command -v cygpath >/dev/null 2>&1; then cygpath -w "$1"; else printf '%s' "$1"; fi
}

free_kb() { df -k "$PROJECT_ROOT" | awk 'NR==2{print $4}'; }

restore_run() {
  if [ -f "$RUN_DIR/run_state.json" ]; then
    echo "[persist] local run state already present; keeping it (dataset untouched)"
    return 0
  fi
  local tmp
  tmp="$(mktemp -d)"
  CLEANUP_DIRS+=("$tmp")
  local archive="${KAGGLE_RUN_STATE_INPUT:-}"
  if [ -z "$archive" ]; then
    for candidate in \
      "/kaggle/input/$DATASET_NAME/run_state.zip" \
      "/kaggle/input/datasets/${SLUG%/*}/$DATASET_NAME/run_state.zip"; do
      if [ -f "$candidate" ]; then archive="$candidate"; break; fi
    done
    if [ -z "$archive" ] && [ -d /kaggle/input ]; then
      archive="$(find /kaggle/input -type f -path "*/$DATASET_NAME/run_state.zip" -print -quit)"
    fi
  fi
  if [ -n "$archive" ] && [ ! -f "$archive" ]; then
    echo "[persist] KAGGLE_RUN_STATE_INPUT does not exist: $archive" >&2
    return 1
  fi
  if [ -n "$archive" ] && [ -f "$archive" ]; then
    echo "[persist] restoring from attached input dataset: $archive"
  else
    if [ "${START_FRESH:-0}" = "1" ]; then
      echo "[persist] no attached run-state archive found; START_FRESH=1 allows a new run"
      return 0
    fi
    echo "[persist] cannot find the saved run in /kaggle/input; attach '$SLUG' or set START_FRESH=1 only for an intentional first run." >&2
    return 1
  fi
  # Unpack guard: extracting run_state.zip needs its full unpacked size.
  local need_bytes unpack_kb
  need_bytes="$(python -c 'import sys, zipfile; print(sum(i.file_size for i in zipfile.ZipFile(sys.argv[1]).infolist()))' "$(wpath "$archive")")"
  # Keep room for both the temporary extraction and the final run-dir copy.
  unpack_kb=$((2 * need_bytes / 1024 + 524288))
  kb="$(free_kb)"
  if [ "$kb" -lt "$unpack_kb" ]; then
    echo "[persist] only $((kb / 1024 / 1024)) GB free, need ~$((unpack_kb / 1024 / 1024)) GB to restore; refusing to start over." >&2
    return 1
  fi
  mkdir -p "$tmp/run"
  unzip -q -o "$archive" -d "$tmp/run"
  if [ ! -f "$tmp/run/run_manifest.json" ] || [ ! -f "$tmp/run/run_state.json" ]; then
    echo "[persist] dataset '$SLUG' has no recognizable run state." >&2
    return 1
  fi
  # Compare the stored run's config hash with the current config so a
  # config change never resurrects an incompatible run state silently.
  local compatible
  compatible="$(python - "$tmp/run/run_manifest.json" "$CONFIG" <<'PY'
import json
import hashlib
import sys
from az.config import RunConfig

with open(sys.argv[1], encoding="utf-8") as handle:
    manifest = json.load(handle)
raw_configuration = manifest["configuration"]
raw_hash = hashlib.sha256(
    json.dumps(raw_configuration, sort_keys=True, separators=(",", ":")).encode("utf-8")
).hexdigest()
if raw_hash != manifest.get("config_sha256"):
    raise SystemExit("run manifest configuration hash is invalid")
saved = RunConfig.from_dict(raw_configuration)
current = RunConfig.load_json(sys.argv[2])
print(int(saved.canonical_json() == current.canonical_json()))
PY
)"
  if [ "$compatible" != "1" ]; then
    echo "[persist] dataset state was created with a different config; refusing to start a new run silently." >&2
    return 1
  fi
  mkdir -p "$RUN_DIR"
  cp -a "$tmp/run/." "$RUN_DIR/"
  local iter
  iter="$(python -c "import json; print(json.load(open('$RUN_DIR/run_state.json'))['iteration'])")"
  echo "[persist] restored run state (iteration $iter) from $SLUG"
}

save_run() {
  if [ ! -f "$RUN_DIR/run_state.json" ]; then
    echo "[persist] no run state to save yet"
    return 0
  fi
  local iter run_bytes need_kb kb upload_dir
  iter="$(python -c "import json; print(json.load(open('$RUN_DIR/run_state.json'))['iteration'])")"
  run_bytes="$(du -sb "$RUN_DIR" | awk '{print $1}')"
  # The run dir plus a same-size zip of it must both fit, plus 1 GB slack.
  need_kb=$((run_bytes / 512 + 1048576))
  kb="$(free_kb)"
  if [ "$kb" -lt "$need_kb" ]; then
    echo "[persist] WARN: $((kb / 1024 / 1024)) GB free, need ~$((need_kb / 1024 / 1024)) GB to package; skipping save"
    return 1
  fi
  echo "[persist] packaging run state: $((run_bytes / 1024 / 1024)) MB, $((kb / 1024 / 1024)) GB free"
  upload_dir="$(mktemp -d)"
  CLEANUP_DIRS+=("$upload_dir")
  rm -f "$RUN_DIR/dataset-metadata.json" # stale file from older save attempts
  python - "$RUN_DIR" "$(wpath "$upload_dir/run_state.zip")" <<'PY'
import os
import sys
import zipfile

root, out = sys.argv[1], sys.argv[2]
# Store artifacts without a CPU-heavy compression pass during snapshots.
with zipfile.ZipFile(out, "w", zipfile.ZIP_STORED) as zf:
    for dirpath, dirnames, filenames in os.walk(root):
        for name in filenames:
            path = os.path.join(dirpath, name)
            arc = os.path.relpath(path, root).replace(os.sep, "/")
            zf.write(path, arc)
PY
  printf '{"title":"ChessAI clean AZ run state","id":"%s","licenses":[{"name":"CC BY-SA 4.0"}]}\n' \
    "$SLUG" > "$upload_dir/dataset-metadata.json"
  if kaggle datasets metadata "$SLUG" >/dev/null 2>&1; then
    # -d keeps only the newest version so Kaggle-side storage stays ~1x
    # the run size (flag exists in both kaggle 2.0.2 and 2.2.2).
    kaggle datasets version -p "$upload_dir" -m "iteration $iter auto-save" -d
  else
    # NOTE: `datasets create` has no -m flag in any kaggle release; the
    # initial message lives in dataset-metadata.json only.
    kaggle datasets create -p "$upload_dir"
  fi
  echo "[persist] saved run state (iteration $iter) to https://www.kaggle.com/datasets/$SLUG"
}

case "$ACTION" in
  restore) restore_run ;;
  save) save_run ;;
esac
