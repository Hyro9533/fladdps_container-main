#!/bin/bash
set -euo pipefail

BASE_DIR="$(cd "$(dirname "$0")" && pwd)"
exec "$BASE_DIR/scripts/sh/run_consistency_benchmark.sh" "$@"
