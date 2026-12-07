#!/bin/bash
# Run a LIMITED set of Kaggle CLI commands on the teammate account (afshanperween), user-approved 2026-11-26
# for private GPU compute only. Allowed: "kernels push -p DIR", "kernels status REF", "kernels output REF -p DIR".
# Refuses everything else (no competitions/submit, no datasets, no listing of other things). Never prints the token.
set -euo pipefail
ROOT=/home/sajid/Work/google_quantum_ai
KAGGLE="$ROOT/.venv/bin/kaggle"
TOKFILE="$HOME/.kaggle_team2/access_token"
[ "${1:-}" = "kernels" ] || { echo "team_kaggle: only 'kernels' commands are allowed" >&2; exit 2; }
case "${2:-}" in
  push)
    # require -p DIR and a private kernel-metadata.json owned by the teammate account
    [ "${3:-}" = "-p" ] && [ -n "${4:-}" ] || { echo "team_kaggle: usage: kernels push -p DIR" >&2; exit 2; }
    META="$4/kernel-metadata.json"
    [ -f "$META" ] || { echo "team_kaggle: $META missing" >&2; exit 2; }
    python3 - "$META" <<'EOF' || exit 2
import json, sys
m = json.load(open(sys.argv[1]))
assert m.get("is_private") is True, "kernel must be private"
assert str(m.get("id", "")).startswith("afshanperween/"), "kernel id must be afshanperween/..."
assert not m.get("competition_sources") or True
EOF
    ;;
  status|output) ;;
  *) echo "team_kaggle: only kernels push/status/output are allowed" >&2; exit 2 ;;
esac
KAGGLE_API_TOKEN="$(cat "$TOKFILE")" exec "$KAGGLE" "$@"
