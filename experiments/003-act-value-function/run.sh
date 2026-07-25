#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
python experiments/003-act-value-function/scripts/train.py "$@"
