#!/usr/bin/env bash
# Old and new trees must each resolve their own configuration.
set -euo pipefail
cd "$(dirname "$0")/.."
exec python3 scripts/deploy.py "$@"
