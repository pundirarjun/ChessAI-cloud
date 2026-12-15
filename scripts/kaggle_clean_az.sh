#!/usr/bin/env bash
set -euo pipefail

# Run from the repository copied to /kaggle/working/ChessAI-cloud.
PROJECT_ROOT="${1:-/kaggle/working/ChessAI-cloud}"
CONFIG="${2:-$PROJECT_ROOT/configs/clean_az.json}"
ITERATIONS="${ITERATIONS:-1}"
PERSIST_EVERY_ITERATIONS="${PERSIST_EVERY_ITERATIONS:-5}"
if ! [[ "$ITERATIONS" =~ ^[1-9][0-9]*$ ]] || ! [[ "$PERSIST_EVERY_ITERATIONS" =~ ^[1-9][0-9]*$ ]]; then
  echo "ERROR: ITERATIONS and PERSIST_EVERY_ITERATIONS must be positive integers." >&2
  exit 2
fi
cd "$PROJECT_ROOT"

# ---------------------------------------------------------------
# 0. Session persistence.  Kaggle wipes /kaggle/working when a
#    session stops (only 19 GB is provided anyway), so run state
#    (checkpoints, replay, manifest) is restored from a Kaggle
#    Dataset before anything else and saved every configured batch.
#    No-op outside Kaggle notebooks or with PERSIST=0.
# ---------------------------------------------------------------
echo "[disk] working dir free: $(df -h "$PROJECT_ROOT" | awk 'NR==2{print $4}') / 19G"
bash "$PROJECT_ROOT/scripts/kaggle_persist.sh" restore "$PROJECT_ROOT" "$CONFIG"

python -m pip install --quiet -r requirements.txt pybind11

# ---------------------------------------------------------------
# 1. Build the C++ MCTS engine (az_cpp_mcts) before anything that
#    imports it.  Output lands in the repo root, which is on sys.path.
#    A stale build directory from another OS/architecture (the repo
#    previously tracked cpp/build with a Windows CMakeCache.txt)
#    breaks configure, so always start from a clean build tree and
#    never ship prebuilt module binaries.
# ---------------------------------------------------------------
python -m pip install --quiet cmake ninja
rm -rf cpp/build
rm -f az_cpp_mcts*.pyd az_cpp_mcts*.so az_cpp_mcts*.dylib
cmake -S cpp -B cpp/build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -Dpybind11_DIR="$(python -m pybind11 --cmakedir)"
cmake --build cpp/build --parallel
python -c "import az_cpp_mcts; print('az_cpp_mcts OK:', az_cpp_mcts.__file__)"

# ---------------------------------------------------------------
# 2. Unit/differential tests are opt-in so every resumed training session
#    does not spend time repeating the full test suite.
# ---------------------------------------------------------------
if [ "${RUN_TESTS:-0}" = "1" ]; then
  python -m pip install --quiet pytest
  python -m pytest -q tests_clean tests
fi

# ---------------------------------------------------------------
# 3. Preflight: artifacts, GPU count, and the compiled engine.
#    `init` creates exactly one run namespace and refuses to reuse
#    it; on re-runs we keep the existing manifest (provenance) and
#    let preflight verify the config hash still matches.
# ---------------------------------------------------------------
RUN_MANIFEST="$(python -c "import sys; from az.config import RunConfig; from az.provenance import MANIFEST_NAME; print((RunConfig.load_json(sys.argv[1]).root / MANIFEST_NAME).as_posix())" "$CONFIG")"
if [ -f "$RUN_MANIFEST" ]; then
  echo "Reusing existing clean run manifest: $RUN_MANIFEST"
else
  python clean_az.py init --config "$CONFIG"
  bash "$PROJECT_ROOT/scripts/kaggle_persist.sh" save "$PROJECT_ROOT" "$CONFIG"
fi

# ---------------------------------------------------------------
# 3b. Supervised pretraining (optional).  If PRETRAIN_PGN_GLOB is
#     set and no iteration has completed yet, pretrain the network
#     on human games before self-play.  The guard (iteration == 0)
#     ensures this runs only once across sessions.
# ---------------------------------------------------------------
RUN_DIR="$(python -c "import sys; from az.config import RunConfig; print(RunConfig.load_json(sys.argv[1]).root.as_posix())" "$CONFIG")"
if [ -n "${PRETRAIN_PGN_GLOB:-}" ]; then
  RUN_STATE="$RUN_DIR/run_state.json"
  if [ -f "$RUN_STATE" ]; then
    CUR_ITER="$(python -c "import json,sys; print(json.load(open(sys.argv[1]))['iteration'])" "$RUN_STATE")"
    PRETRAIN_DONE="$(python -c "import json,sys; print(int(json.load(open(sys.argv[1])).get('pretraining',{}).get('completed',False)))" "$RUN_STATE")"
  else
    CUR_ITER=0
    PRETRAIN_DONE=0
  fi
  if [ "$CUR_ITER" -gt 0 ] || [ "$PRETRAIN_DONE" -eq 1 ]; then
    echo "[pretrain] skipping: pretraining already completed or iteration $CUR_ITER exists"
  else
    echo "[pretrain] running supervised pretraining (glob: $PRETRAIN_PGN_GLOB)"
    python clean_az.py pretrain --config "$CONFIG" \
      --pgn-glob "$PRETRAIN_PGN_GLOB" \
      --epochs "${PRETRAIN_EPOCHS:-3}" \
      --lr "${PRETRAIN_LR:-0.001}" \
      --batch-size "${PRETRAIN_BATCH_SIZE:-256}" \
      --max-games "${PRETRAIN_MAX_GAMES:-100000}" \
      --max-positions "${PRETRAIN_MAX_POSITIONS:-2000000}"
    bash "$PROJECT_ROOT/scripts/kaggle_persist.sh" save "$PROJECT_ROOT" "$CONFIG"
  fi
else
  echo "[pretrain] skipped (PRETRAIN_PGN_GLOB not set)"
fi

python clean_az.py preflight --config "$CONFIG" --require-two-gpus --require-cpp-engine

# ---------------------------------------------------------------
# 4. CUDA smoke: full self-play through the C++ engine, with a
#    reference-engine trajectory parity check.
# ---------------------------------------------------------------
python tools/cpp_selfplay_smoke.py --games 2 --sims 50 --parity

# ---------------------------------------------------------------
# 5. Performance benchmark is opt-in. Run it after changing engine or
#    batch settings; repeated benchmark games slow every resume.
# ---------------------------------------------------------------
if [ "${RUN_BENCHMARK:-0}" = "1" ]; then
  python tools/benchmark_selfplay.py --engine cpp \
    --sims "${BENCHMARK_SIMS:-400}" \
    --batch-sizes "${BENCHMARK_BATCH_SIZES:-16,32,64}" \
    --selfplay --selfplay-sims 400 --selfplay-games 8 \
    --json-out "$PROJECT_ROOT/kaggle_cpp_benchmark.json"
fi

# ---------------------------------------------------------------
# 6. Iterations.  Each iteration is gated on >=5 GB free space so
#    the 19 GB working dir never fills mid-write.  Run multiple
#    iterations per session with:  ITERATIONS=5 bash scripts/...
# ---------------------------------------------------------------
FREE_KB="$(df -k "$PROJECT_ROOT" | awk 'NR==2{print $4}')"
if [ "$FREE_KB" -lt $((5 * 1024 * 1024)) ]; then
  echo "ERROR: only $((FREE_KB / 1024 / 1024)) GB free (<5 GB); free space before training." >&2
  exit 1
fi
echo "[disk] before iterations: $((FREE_KB / 1024 / 1024)) GB free"
for it in $(seq 1 "$ITERATIONS"); do
  echo "=== iteration step $it/$ITERATIONS ==="
  # Start training only after the compiled engine and preflight succeed.
  python clean_az.py iteration --config "$CONFIG"
  COMPLETED_ITERATION="$(python -c "import json; print(json.load(open('$RUN_DIR/run_state.json'))['iteration'])")"
  echo "[disk] after iteration $COMPLETED_ITERATION: $(df -h "$PROJECT_ROOT" | awk 'NR==2{print $4}') free | run state: $(du -sh "$RUN_DIR" 2>/dev/null | awk '{print $1}')"
  if (( COMPLETED_ITERATION % PERSIST_EVERY_ITERATIONS == 0 || it == ITERATIONS )); then
    echo "[persist] saving completed batch"
    bash "$PROJECT_ROOT/scripts/kaggle_persist.sh" save "$PROJECT_ROOT" "$CONFIG"
  fi
done

# ---------------------------------------------------------------
# 7. The run-state dataset already contains every retained checkpoint,
#    replay data and run metadata. Upload it at each configured interval
#    above; avoid a redundant second checkpoint upload here.
# ---------------------------------------------------------------
echo "[disk] after all iterations: $(df -h "$PROJECT_ROOT" | awk 'NR==2{print $4}') free | run state: $(du -sh "$RUN_DIR" 2>/dev/null | awk '{print $1}')"
