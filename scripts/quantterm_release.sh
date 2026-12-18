#!/usr/bin/env bash
# QuantTerm release: one command to install and verify on the Mac, plus backup and rollback.
#
#   bash scripts/quantterm_release.sh install            back up state, install, start, verify
#   bash scripts/quantterm_release.sh verify [--telegram-test]
#   bash scripts/quantterm_release.sh backup
#   bash scripts/quantterm_release.sh rollback <backup_dir>   stop, restore that state and its commit, start, verify
#   bash scripts/quantterm_release.sh lifecycle           fixture proof that each strategy predicts, settles, learns
#   bash scripts/quantterm_release.sh start | stop | status
#
# Live broker execution stays locked: nothing here can place an order. Heavy backup I/O runs with the desk stopped.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
if [[ -z "${PYTHON:-}" && -x "$ROOT/.venv/bin/python" ]]; then PYTHON="$ROOT/.venv/bin/python"; fi
PY="${PYTHON:-python3}"
API="${QT_API_URL:-http://127.0.0.1:8765}"
export QT_PAPER_EXPLORATION_MAX_PER_DAY="${QT_PAPER_EXPLORATION_MAX_PER_DAY:-8}"

say() { printf '\n[release] %s\n' "$*"; }

wait_for_api() {
  for _ in $(seq 1 90); do
    if curl -fsS -m 3 "$API/api/health" >/dev/null 2>&1; then return 0; fi
    sleep 2
  done
  echo "[release] the API did not answer at $API within 3 minutes" >&2
  return 1
}

ensure_env_default() {
  # The exploration cap is a host setting; add it once if the owner has not chosen a value.
  local env_file="$ROOT/.env"
  if [[ -f "$env_file" ]] && ! grep -q '^QT_PAPER_EXPLORATION_MAX_PER_DAY=' "$env_file"; then
    printf '\nQT_PAPER_EXPLORATION_MAX_PER_DAY=8\n' >> "$env_file"
    say "set QT_PAPER_EXPLORATION_MAX_PER_DAY=8 in .env (a cap, not a quota)"
  fi
}

cmd="${1:-}"; shift || true
case "$cmd" in
  install)
    say "commit $(git rev-parse --short=12 HEAD) on $(git rev-parse --abbrev-ref HEAD)"
    [[ "$(uname -s)" == "Darwin" ]] && bash scripts/quantterm_storage_preflight.sh
    say "stopping the desk for a consistent backup"
    bash scripts/quantterm_stop.sh || true
    "$PY" scripts/release_state.py backup
    ensure_env_default
    say "installing"
    bash scripts/install_quantterm_host.sh "$@"
    wait_for_api
    say "verifying"
    "$PY" scripts/release_state.py verify --api "$API"
    "$PY" scripts/verify_quantterm_stack.py --api "$API" --soak 0 || say "stack contract check reported issues (see above)"
    say "done. Open the desk and use Connect Zerodha once for today."
    ;;
  verify)
    "$PY" scripts/release_state.py verify --api "$API" "$@"
    ;;
  backup)
    "$PY" scripts/release_state.py backup "$@"
    ;;
  rollback)
    dir="${1:?usage: quantterm_release.sh rollback <backup_dir>}"
    sha="$("$PY" -c "import json,sys;print(json.load(open(sys.argv[1]+'/manifest.json'))['git_sha'])" "$dir")"
    say "rolling back to state $dir at commit ${sha:0:12}"
    bash scripts/quantterm_stop.sh || true
    "$PY" scripts/release_state.py restore --from "$dir" --yes --api "$API"
    if [[ "$sha" != "unknown" ]]; then
      git diff --quiet && git diff --cached --quiet || { echo "[release] uncommitted changes: commit or stash them first" >&2; exit 1; }
      git checkout --detach "$sha"
    fi
    bash scripts/install_quantterm_host.sh
    wait_for_api
    "$PY" scripts/release_state.py verify --api "$API"
    ;;
  lifecycle)
    # Fixture tests proving each strategy family predicts, settles and learns as software (a few minutes).
    "$PY" scripts/verify_strategy_lifecycle.py
    ;;
  start)  bash scripts/quantterm_start.sh "$@" ;;
  stop)   bash scripts/quantterm_stop.sh "$@" ;;
  status) bash scripts/quantterm_status.sh "$@" ;;
  *)
    sed -n '2,11p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
    exit 64
    ;;
esac
