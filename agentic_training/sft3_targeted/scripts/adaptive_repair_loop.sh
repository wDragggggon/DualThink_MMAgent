#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
PIPELINE="$ROOT/agentic_training/sft3_targeted"
PYTHON="${PYTHON:-/home/wenlong/miniforge3-clean/envs/swift-vllm/bin/python}"
LUNA_MODEL="${LUNA_MODEL:-gpt-5.6-luna}"
TERRA_MODEL="${TERRA_MODEL:-gpt-5.6-terra}"
CONCURRENCY="${CONCURRENCY:-6}"
MAX_ROUNDS="${MAX_ROUNDS:-3}"
MAX_STALLED_ROUNDS="${MAX_STALLED_ROUNDS:-2}"
TARGET_ACCEPTED="${TARGET_ACCEPTED:-600}"
LOG="$PIPELINE/logs/adaptive_repair.log"
LOCK="$PIPELINE/logs/adaptive_repair.lock"
STATUS_JSON="$PIPELINE/reports/ADAPTIVE_REPAIR_STATUS.json"
LUNA_LIST="$PIPELINE/reports/repair_luna_tasks.txt"
TERRA_LIST="$PIPELINE/reports/repair_terra_tasks.txt"

mkdir -p "$PIPELINE/logs" "$PIPELINE/reports"
cd "$ROOT"
exec 9>"$LOCK"
if ! flock -n 9; then
  echo "another adaptive repair loop already holds $LOCK" >&2
  exit 3
fi

stamp() { date '+%Y-%m-%d %H:%M:%S'; }
log() { echo "[$(stamp)] $*" | tee -a "$LOG"; }
accepted_count() {
  "$PYTHON" -c 'import json,sys; print(json.load(open(sys.argv[1], encoding="utf-8"))["accepted"])' "$STATUS_JSON"
}

log "tiered repair started: luna=$LUNA_MODEL terra=$TERRA_MODEL concurrency=$CONCURRENCY max_rounds=$MAX_ROUNDS"
log "repairing deterministic omissions in public task data"
"$PYTHON" "$PIPELINE/scripts/repair_public_tasks.py" 2>&1 | tee -a "$LOG"

previous=-1
stalled=0
for ((round=1; round<=MAX_ROUNDS; round++)); do
  log "round $round: replaying all corrected trajectories with the current harness"
  "$PYTHON" "$PIPELINE/scripts/recheck_corrected.py" 2>&1 | tee -a "$LOG"
  "$PYTHON" "$PIPELINE/scripts/repair_status.py" 2>&1 | tee -a "$LOG"
  current="$(accepted_count)"
  if (( current >= TARGET_ACCEPTED )); then
    log "target reached before teacher calls: accepted=$current"
    break
  fi

  "$PYTHON" "$PIPELINE/scripts/plan_tiered_repair.py" 2>&1 | tee -a "$LOG"
  if [[ -s "$LUNA_LIST" ]]; then
    log "round $round: Luna retries tasks with no executable correction"
    "$PYTHON" "$PIPELINE/scripts/teacher_repair.py" \
      --backend codex --model "$LUNA_MODEL" --reasoning-effort medium \
      --concurrency "$CONCURRENCY" --task-list "$LUNA_LIST" \
      2>&1 | tee -a "$LOG"
    "$PYTHON" "$PIPELINE/scripts/recheck_corrected.py" 2>&1 | tee -a "$LOG"
  fi

  "$PYTHON" "$PIPELINE/scripts/plan_tiered_repair.py" 2>&1 | tee -a "$LOG"
  if [[ -s "$TERRA_LIST" ]]; then
    log "round $round: Terra repairs remaining algorithm, constraint and protocol failures"
    "$PYTHON" "$PIPELINE/scripts/teacher_repair.py" \
      --backend codex --model "$TERRA_MODEL" --reasoning-effort high \
      --concurrency "$CONCURRENCY" --task-list "$TERRA_LIST" \
      2>&1 | tee -a "$LOG"
    "$PYTHON" "$PIPELINE/scripts/recheck_corrected.py" 2>&1 | tee -a "$LOG"
  fi

  "$PYTHON" "$PIPELINE/scripts/repair_status.py" 2>&1 | tee -a "$LOG"
  current="$(accepted_count)"
  if (( current >= TARGET_ACCEPTED )); then
    log "target reached after round $round: accepted=$current"
    break
  fi
  if (( previous >= 0 && current <= previous )); then
    ((stalled += 1))
  else
    stalled=0
  fi
  previous="$current"
  if (( stalled >= MAX_STALLED_ROUNDS )); then
    log "early stop after round $round: accepted count did not improve for $stalled rounds"
    break
  fi
done

log "building the quota-controlled dataset from accepted trajectories only"
"$PYTHON" "$PIPELINE/scripts/build_dataset.py" 2>&1 | tee -a "$LOG"
"$PYTHON" "$PIPELINE/scripts/audit.py" --require-dataset 2>&1 | tee -a "$LOG"
"$PYTHON" "$PIPELINE/scripts/status.py" 2>&1 | tee -a "$LOG"
"$PYTHON" "$PIPELINE/scripts/repair_status.py" 2>&1 | tee -a "$LOG"
"$PYTHON" "$PIPELINE/scripts/plan_tiered_repair.py" 2>&1 | tee -a "$LOG"
log "tiered repair finished; unresolved tasks remain quarantined"
