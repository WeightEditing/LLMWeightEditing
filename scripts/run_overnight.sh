#!/usr/bin/env bash
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$ROOT" || exit 1

mkdir -p logs

PY="$ROOT/.venv/bin/python"
if [ ! -x "$PY" ]; then
    echo "[$(date -u '+%Y-%m-%dT%H:%M:%SZ')] ERROR: Python venv not found at $PY" >&2
    exit 1
fi

FAILURES=0

log_msg() {
    printf '[%s] %s\n' "$(date -u '+%Y-%m-%dT%H:%M:%SZ')" "$*"
}

run_step() {
    local label="$1"
    shift
    log_msg "=== START: $label ==="
    log_msg "CMD: $*"
    "$@"
    local rc=$?
    if [ "$rc" -ne 0 ]; then
        log_msg "=== ERROR: $label exited with status $rc ==="
        FAILURES=$((FAILURES + 1))
    else
        log_msg "=== DONE: $label (status 0) ==="
    fi
    return 0
}

GEM_ARGS=(--editor gemini --editor-model gemini-4-neon --editor-thinking medium --max-workers 1)

log_msg "Overnight runner started in $ROOT (PID $$)"

# 1. Option C pilot (no tools, 15 rounds -> results/pilot_gemini-4-neon/)
run_step "Step 1/6: Option C pilot (mlp, no tools, k_init=3, k_post=2)" \
    "$PY" scripts/run_editing.py pilot --arch mlp --k-init 3 --k-post 2 "${GEM_ARGS[@]}"

# 2. Option C pilot (numpy with --max-tool-calls 8, 15 rounds -> results/ext_tools_numpy_gemini-4-neon/)
run_step "Step 2/6: Option C pilot (mlp, numpy max-tool-calls=8, k_init=3, k_post=2)" \
    "$PY" scripts/run_editing.py pilot --arch mlp --tools numpy --max-tool-calls 8 --k-init 3 --k-post 2 "${GEM_ARGS[@]}"

# 3. Option B Rung 1 (logreg, 25 rounds -> results/ext_scale_logreg_gemini-4-neon/)
run_step "Step 3/6: Option B Rung 1 (logreg, k_init=3, k_post=2)" \
    "$PY" scripts/run_editing.py main --arch logreg --k-init 3 --k-post 2 "${GEM_ARGS[@]}"

# 4. Option B Rung 3 (deepmlp, 25 rounds -> results/ext_scale_deepmlp_gemini-4-neon/)
run_step "Step 4/6: Option B Rung 3 (deepmlp, k_init=3, k_post=2)" \
    "$PY" scripts/run_editing.py main --arch deepmlp --k-init 3 --k-post 2 "${GEM_ARGS[@]}"

# 5. Option B Rung 4 (attn640, 25 rounds -> results/ext_scale_attn640_gemini-4-neon/)
run_step "Step 5/6: Option B Rung 4 (attn640, k_init=3, k_post=2)" \
    "$PY" scripts/run_editing.py main --arch attn640 --k-init 3 --k-post 2 "${GEM_ARGS[@]}"

# 6. Post-run Part A analysis ($0)
log_msg "=== START: Step 6/6: Post-run Part A analysis (analyze_trajectories.py --all) ==="
"$PY" scripts/analyze_trajectories.py --all > logs/overnight_post_partA.log 2>&1
rc_partA=$?
if [ "$rc_partA" -ne 0 ]; then
    log_msg "=== ERROR: Step 6/6 exited with status $rc_partA (see logs/overnight_post_partA.log) ==="
    FAILURES=$((FAILURES + 1))
else
    log_msg "=== DONE: Step 6/6 (status 0; output in logs/overnight_post_partA.log) ==="
fi

# Final Gemini spend summary
if [ -f scripts/gemini_spend.py ]; then
    run_step "Final Gemini spend summary" \
        "$PY" scripts/gemini_spend.py results/
fi

log_msg "Overnight runner finished (failures=$FAILURES)"
if [ "$FAILURES" -ne 0 ]; then
    exit 1
fi
