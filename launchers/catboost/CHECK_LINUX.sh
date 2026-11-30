#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ ! -f "$root/launchers/bootstrap_catboost.sh" ]]; then root="$root/../.."; fi
exec bash "$root/launchers/bootstrap_catboost.sh" CHECK "$@"
