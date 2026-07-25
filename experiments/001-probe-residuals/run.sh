#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
python experiments/001-probe-residuals/scripts/run.py "$@"
