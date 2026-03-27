#!/bin/bash
set -euo pipefail

usage() {
  echo "Usage: $0 <docker-compose-file.yml> [sync|safa|both]"
  echo "Example: $0 docker-compose-x86.yaml both"
  exit 1
}

if [[ $# -lt 1 || $# -gt 2 ]]; then
  usage
fi

RUN_MODE="${2:-both}"
if [[ "$RUN_MODE" != "sync" && "$RUN_MODE" != "safa" && "$RUN_MODE" != "both" ]]; then
  echo "Error: invalid mode '$RUN_MODE'. Expected: sync, safa, or both."
  usage
fi

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
BASE_DIR="$(cd "$SCRIPT_DIR/../.." && pwd)"
COMPOSE_FILE_INPUT="$1"
if [[ -f "$BASE_DIR/$COMPOSE_FILE_INPUT" ]]; then
  COMPOSE_FILE="$BASE_DIR/$COMPOSE_FILE_INPUT"
elif [[ -f "$COMPOSE_FILE_INPUT" ]]; then
  COMPOSE_FILE="$COMPOSE_FILE_INPUT"
else
  echo "Error: File '$COMPOSE_FILE_INPUT' does not exist."
  exit 1
fi

ENV_FILE="$BASE_DIR/.env"
ENV_BACKUP_FILE="$BASE_DIR/.env.startall.bak"
STARTALL_LOG_FILE="$BASE_DIR/Output/comparison/startAllPipeline.log"
export FL_BATCH_MODE=1
CURRENT_STEP="initialization"
PLOTS_DIR="$BASE_DIR/scripts/python/plots"
ANALYSIS_DIR="$BASE_DIR/scripts/python/analysis"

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

DATASOURCE_CONTAINERS=(
  "datasource-d1-i1"
  "datasource-d1-i2"
  "datasource-d2-i1"
  "datasource-d2-i2"
  "datasource-d3-i1"
  "datasource-d3-i2"
)

format_duration() {
  local total_seconds="$1"
  local hours=$((total_seconds / 3600))
  local minutes=$(((total_seconds % 3600) / 60))
  local seconds=$((total_seconds % 60))
  printf "%02d:%02d:%02d" "$hours" "$minutes" "$seconds"
}

infer_phase_from_logs() {
  local container_name="$1"
  local logs
  logs="$(docker logs --tail 60 "$container_name" 2>&1 || true)"

  if grep -q "Sending ABNORMAL data" <<<"$logs"; then
    if grep -q "Starting round 3" <<<"$logs"; then
      echo "anomaly round 3"
      return
    fi
    if grep -q "Starting round 2" <<<"$logs"; then
      echo "anomaly round 2"
      return
    fi
    if grep -q "Starting round 1" <<<"$logs"; then
      echo "anomaly round 1"
      return
    fi
    echo "anomaly injection"
    return
  fi

  if grep -q "waiting for eNDBF to start" <<<"$logs"; then
    echo "normal training wait"
    return
  fi

  if grep -q "Sending Normal data for training" <<<"$logs"; then
    echo "normal training"
    return
  fi

  if grep -q "Stop Collecting and Publishing metrics" <<<"$logs"; then
    echo "completed publishing"
    return
  fi

  echo "starting"
}

print_datasource_progress() {
  local scenario_name="$1"
  local elapsed_seconds="$2"

  echo
  echo "[${scenario_name^^}] Elapsed: $(format_duration "$elapsed_seconds")"

  for container_name in "${DATASOURCE_CONTAINERS[@]}"; do
    local status
    status="$(docker inspect -f '{{.State.Status}}' "$container_name" 2>/dev/null || echo "missing")"

    if [[ "$status" == "running" ]]; then
      local phase
      phase="$(infer_phase_from_logs "$container_name")"
      echo "  - $container_name : $status ($phase)"
    else
      echo "  - $container_name : $status"
    fi
  done
}

cleanup() {
  if [[ -f "$ENV_BACKUP_FILE" ]]; then
    cp "$ENV_BACKUP_FILE" "$ENV_FILE"
    rm -f "$ENV_BACKUP_FILE"
  fi
  docker compose -f "$COMPOSE_FILE" down --remove-orphans >/dev/null 2>&1 || true
}

on_error() {
  local exit_code="$?"
  echo
  echo "ERROR: startAllPipeline.sh failed during step: $CURRENT_STEP"
  echo "Exit code: $exit_code"
  echo "See log file: $STARTALL_LOG_FILE"
  exit "$exit_code"
}

trap cleanup EXIT
trap on_error ERR

mkdir -p "$BASE_DIR/Output/comparison"
exec > >(tee -a "$STARTALL_LOG_FILE") 2>&1

echo "============================================================"
echo "startAllPipeline.sh started at $(date)"
echo "Log file: $STARTALL_LOG_FILE"
echo "============================================================"

cp "$ENV_FILE" "$ENV_BACKUP_FILE"

set_mode_in_env() {
  local mode="$1"
  sed -i.bak -E "s/^FED_CONFIG_M=.*/FED_CONFIG_M=\"${mode}\" # Mode of operation/" "$ENV_FILE"
  rm -f "${ENV_FILE}.bak"
}

wait_for_datasources() {
  local scenario_name="$1"
  local poll_interval=10
  local max_wait_seconds=5400
  local waited=0

  echo "Waiting for datasource containers to finish..."

  while (( waited < max_wait_seconds )); do
    local all_exited=1

    for container_name in "${DATASOURCE_CONTAINERS[@]}"; do
      local status
      status="$(docker inspect -f '{{.State.Status}}' "$container_name" 2>/dev/null || echo "missing")"

      if [[ "$status" == "running" || "$status" == "created" || "$status" == "restarting" ]]; then
        all_exited=0
      fi

      if [[ "$status" == "exited" ]]; then
        local exit_code
        exit_code="$(docker inspect -f '{{.State.ExitCode}}' "$container_name" 2>/dev/null || echo "1")"
        if [[ "$exit_code" != "0" ]]; then
          echo "Datasource container '$container_name' exited with code $exit_code"
          docker logs --tail 100 "$container_name" || true
          return 1
        fi
      fi
    done

    if [[ "$all_exited" == "1" ]]; then
      echo "All datasource containers have finished."
      sleep 20
      return 0
    fi

    print_datasource_progress "$scenario_name" "$waited"
    sleep "$poll_interval"
    waited=$((waited + poll_interval))
  done

  echo "Timeout while waiting for datasource containers."
  return 1
}

run_graphs() {
  CURRENT_STEP="generate graphs"
  echo "Generating graphs..."
  "$PYTHON_BIN" -c "import matplotlib"
  "$PYTHON_BIN" "$PLOTS_DIR/plot_flserver_output.py" --no-show
  "$PYTHON_BIN" "$PLOTS_DIR/plot_flclient1_output.py" --no-show
  "$PYTHON_BIN" "$PLOTS_DIR/plot_flclient2_output.py" --no-show
  "$PYTHON_BIN" "$PLOTS_DIR/plot_flclient3_output.py" --no-show
  echo "Graphs generated successfully."
}

archive_scenario() {
  local mode="$1"
  CURRENT_STEP="archive scenario ${mode}"
  echo "Archiving scenario '$mode'..."
  "$PYTHON_BIN" "$ANALYSIS_DIR/archive_output_scenario.py" "$mode"
  echo "Scenario '$mode' archived successfully."
}

run_scenario() {
  local mode="$1"

  echo
  echo "============================================================"
  echo "Starting scenario: $mode"
  echo "============================================================"

  CURRENT_STEP="set env mode ${mode}"
  set_mode_in_env "$mode"

  CURRENT_STEP="docker down ${mode}"
  docker compose -f "$COMPOSE_FILE" down --remove-orphans || true
  CURRENT_STEP="docker up ${mode}"
  docker compose -f "$COMPOSE_FILE" up --build -d

  # Ensure all FL clients are started (including flclient-3)
  echo "Ensuring all FL clients are started..."
  docker compose -f "$COMPOSE_FILE" up -d flclient-1 flclient-2 flclient-3 || true

  CURRENT_STEP="wait datasources ${mode}"
  if ! wait_for_datasources "$mode"; then
    echo "WARNING: wait_for_datasources failed for scenario '$mode'. Continuing with graphs/archive and next scenario."
  fi

  run_graphs
  archive_scenario "$mode"

  CURRENT_STEP="docker down after ${mode}"
  echo "Stopping stack for scenario: $mode"
  docker compose -f "$COMPOSE_FILE" down --remove-orphans
  CURRENT_STEP="cleanup active output ${mode}"
  "$PYTHON_BIN" "$ANALYSIS_DIR/archive_output_scenario.py" --clear-active
  echo "Scenario '$mode' completed."
}

if [[ "$RUN_MODE" == "sync" ]]; then
  echo "Running SYNC scenario only..."
  run_scenario "sync"
elif [[ "$RUN_MODE" == "safa" ]]; then
  echo "Running SAFA scenario only..."
  run_scenario "safa"
else
  echo "Running SYNC scenario first..."
  if ! run_scenario "sync"; then
    echo "WARNING: SYNC scenario failed; continuing to SAFA."
  fi

  echo "Running SAFA scenario second..."
  run_scenario "safa"
fi

echo "Generating final comparison..."
CURRENT_STEP="final comparison"
"$PYTHON_BIN" "$ANALYSIS_DIR/compute_fl_metrics.py" --no-show

echo
echo "All scenarios completed."
echo "Final comparison files:"
echo "- $BASE_DIR/Output/scenarios/sync/"
echo "- $BASE_DIR/Output/scenarios/safa/"
echo "- $BASE_DIR/Output/comparison/metrics_summary_card.png"
echo "- $BASE_DIR/Output/comparison/metrics_summary_report.txt"
echo "- $BASE_DIR/Output/comparison/metrics_summary_report.csv"
