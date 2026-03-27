#!/bin/bash
set -euo pipefail

usage() {
  echo "Usage: $0 [docker-compose-file ...]"
  echo "Examples:"
  echo "  $0"
  echo "  $0 docker-compose-x86.yaml"
  echo "  RUNS=10 BENCHMARK_ROUNDS=20 $0 docker-compose-x86.yaml"
  echo "  SESSION_DIR=/abs/path/to/Output/consistency/20260326_220000 $0 docker-compose-x86.yaml"
  exit 1
}

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
BASE_DIR="$(cd "$SCRIPT_DIR/../.." && pwd)"
RUNS="${RUNS:-10}"
BENCHMARK_ROUNDS="${BENCHMARK_ROUNDS:-20}"
ANALYSIS_DIR="$BASE_DIR/scripts/python/analysis"
ENV_FILE="$BASE_DIR/.env"
ENV_BACKUP_FILE="$BASE_DIR/.env.consistency.bak"

resolve_python_bin() {
  if [[ -n "${PYTHON_BIN:-}" ]]; then
    echo "$PYTHON_BIN"
    return
  fi
  if [[ -x "$BASE_DIR/rtplot/Scripts/python.exe" ]]; then
    echo "$BASE_DIR/rtplot/Scripts/python.exe"
    return
  fi
  if [[ -x "$BASE_DIR/rtplot/bin/python" ]]; then
    echo "$BASE_DIR/rtplot/bin/python"
    return
  fi
  echo "python"
}

PYTHON_BIN="$(resolve_python_bin)"

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  usage
fi

if ! [[ "$RUNS" =~ ^[0-9]+$ ]] || [[ "$RUNS" -lt 1 ]]; then
  echo "Error: RUNS must be a positive integer (current: '$RUNS')."
  exit 1
fi

if ! [[ "$BENCHMARK_ROUNDS" =~ ^[0-9]+$ ]] || [[ "$BENCHMARK_ROUNDS" -lt 1 ]]; then
  echo "Error: BENCHMARK_ROUNDS must be a positive integer (current: '$BENCHMARK_ROUNDS')."
  exit 1
fi

if [[ "$#" -gt 0 ]]; then
  COMPOSE_FILES=("$@")
else
  COMPOSE_FILES=("docker-compose-x86.yaml")
fi

for compose_file in "${COMPOSE_FILES[@]}"; do
  if [[ ! -f "$BASE_DIR/$compose_file" && ! -f "$compose_file" ]]; then
    echo "Error: docker compose file not found: $compose_file"
    exit 1
  fi
done

if [[ -n "${SESSION_DIR:-}" ]]; then
  if [[ ! -d "$SESSION_DIR" ]]; then
    echo "Error: SESSION_DIR does not exist: $SESSION_DIR"
    exit 1
  fi
else
  TIMESTAMP="$(date +%Y%m%d_%H%M%S)"
  SESSION_DIR="$BASE_DIR/Output/consistency/$TIMESTAMP"
fi

RUNS_DIR="$SESSION_DIR/runs"
LOG_FILE="$SESSION_DIR/run_consistency_benchmark.log"
CHECKPOINT_FILE="$SESSION_DIR/checkpoints.tsv"
STATE_FILE="$SESSION_DIR/session_state.env"
mkdir -p "$RUNS_DIR"

cleanup() {
  if [[ -f "$ENV_BACKUP_FILE" ]]; then
    cp "$ENV_BACKUP_FILE" "$ENV_FILE"
    rm -f "$ENV_BACKUP_FILE"
  fi
}

trap cleanup EXIT

set_rounds_in_env() {
  local rounds="$1"
  sed -i.bak -E "s/^FED_CONFIG_R=.*/FED_CONFIG_R=${rounds}     # Number of rounds/" "$ENV_FILE"
  rm -f "${ENV_FILE}.bak"
}

current_rounds() {
  awk -F= '/^FED_CONFIG_R=/{gsub(/ .*/, "", $2); gsub(/"/, "", $2); print $2; exit}' "$ENV_FILE"
}

resolve_compose_path() {
  local compose_file="$1"
  if [[ -f "$BASE_DIR/$compose_file" ]]; then
    echo "$BASE_DIR/$compose_file"
  else
    echo "$compose_file"
  fi
}

is_completed_run() {
  local dest_dir="$1"
  [[ -f "$dest_dir/_SUCCESS" && -d "$dest_dir/scenario" ]]
}

mark_run_completed() {
  local dest_dir="$1"
  local scenario="$2"
  local run_name="$3"
  local testbed_name="$4"

  date +"completed_at=%Y-%m-%d %H:%M:%S" > "$dest_dir/_SUCCESS"
  {
    printf "%s\t%s\t%s\t%s\t%s\n" \
      "$(date +%Y-%m-%dT%H:%M:%S)" \
      "$testbed_name" \
      "$scenario" \
      "$run_name" \
      "completed"
  } >> "$CHECKPOINT_FILE"
}

write_session_state() {
  cat > "$STATE_FILE" <<EOF
SESSION_DIR="$SESSION_DIR"
RUNS="$RUNS"
BENCHMARK_ROUNDS="$BENCHMARK_ROUNDS"
LAST_UPDATED="$(date +%Y-%m-%dT%H:%M:%S)"
EOF
}

compute_current_stats() {
  echo
  echo "Computing consistency statistics and plots..."
  "$PYTHON_BIN" "$ANALYSIS_DIR/compute_consistency_stats.py" \
    --input "$RUNS_DIR" \
    --output "$SESSION_DIR" \
    --runs "$RUNS"
}

exec > >(tee -a "$LOG_FILE") 2>&1

echo "============================================================"
echo "Consistency benchmark started at $(date)"
echo "Runs per algorithm: $RUNS"
echo "Rounds per run: $BENCHMARK_ROUNDS"
echo "Session directory: $SESSION_DIR"
echo "Log file: $LOG_FILE"
echo "============================================================"

if [[ ! -f "$ENV_FILE" ]]; then
  echo "Error: missing env file: $ENV_FILE"
  exit 1
fi

if [[ ! -f "$ENV_BACKUP_FILE" ]]; then
  cp "$ENV_FILE" "$ENV_BACKUP_FILE"
fi

if [[ ! -f "$CHECKPOINT_FILE" ]]; then
  printf "timestamp\ttestbed\tscenario\trun\tstatus\n" > "$CHECKPOINT_FILE"
fi

write_session_state

echo "Original FED_CONFIG_R: $(current_rounds)"
set_rounds_in_env "$BENCHMARK_ROUNDS"
echo "Benchmark FED_CONFIG_R forced to: $(current_rounds)"

SCENARIOS=("sync" "safa")

for compose_file_input in "${COMPOSE_FILES[@]}"; do
  compose_file="$(resolve_compose_path "$compose_file_input")"
  testbed_name="$(basename "$compose_file")"
  testbed_name="${testbed_name%.*}"
  testbed_name="${testbed_name//[^a-zA-Z0-9._-]/_}"

  echo
  echo "############################################################"
  echo "Testbed: $testbed_name ($compose_file)"
  echo "############################################################"

  for scenario in "${SCENARIOS[@]}"; do
    echo
    echo ">>> Scenario '$scenario' ($( [[ "$scenario" == "safa" ]] && echo "SAFE" || echo "FedAvg" ))"

    for run_idx in $(seq 1 "$RUNS"); do
      run_name="$(printf "run_%02d" "$run_idx")"
      dest_dir="$RUNS_DIR/$testbed_name/$scenario/$run_name"
      source_scenario_dir="$BASE_DIR/Output/scenarios/$scenario"

      if is_completed_run "$dest_dir"; then
        echo "[${testbed_name}] [$scenario] Skipping $run_name: already completed."
        continue
      fi

      echo
      echo "[${testbed_name}] [$scenario] Starting $run_name / $RUNS"
      {
        printf "%s\t%s\t%s\t%s\t%s\n" \
          "$(date +%Y-%m-%dT%H:%M:%S)" \
          "$testbed_name" \
          "$scenario" \
          "$run_name" \
          "started"
      } >> "$CHECKPOINT_FILE"

      "$BASE_DIR/scripts/sh/startAllPipeline.sh" "$compose_file" "$scenario"

      if [[ ! -d "$source_scenario_dir" ]]; then
        echo "Error: expected archived scenario folder not found: $source_scenario_dir"
        exit 1
      fi

      rm -rf "$dest_dir"
      mkdir -p "$dest_dir"
      cp -R "$source_scenario_dir" "$dest_dir/scenario"
      mark_run_completed "$dest_dir" "$scenario" "$run_name" "$testbed_name"
      write_session_state

      echo "[${testbed_name}] [$scenario] Saved outputs to: $dest_dir/scenario"
      compute_current_stats
    done
  done
done

echo
echo "Consistency benchmark completed."
echo "Results:"
echo "- Raw runs: $RUNS_DIR"
echo "- Raw metrics CSV: $SESSION_DIR/raw_metrics.csv"
echo "- Stats CSV: $SESSION_DIR/summary_stats.csv"
echo "- Summary TXT: $SESSION_DIR/summary_stats.txt"
echo "- Graphs: $SESSION_DIR/graphs"
echo "- Checkpoints: $CHECKPOINT_FILE"
echo "- Session state: $STATE_FILE"
