#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
python experiments/002-matchup-oracle/scripts/train.py "$@"
