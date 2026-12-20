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
if [[ -z "${PYTHON:-}" && -x "$ROOT/venv/bin/python" ]]; then PYTHON="$ROOT/venv/bin/python"; fi
PY="${PYTHON:-python3}"
export PYTHON="$PY"
API="${QT_API_URL:-http://127.0.0.1:8765}"
say() { printf '\n[release] %s\n' "$*"; }

wait_for_api() {
  for _ in $(seq 1 90); do
    if curl -fsS -m 3 "$API/api/health" 2>/dev/null | "$PY" -c '
import sys,json
d=json.load(sys.stdin)
sys.exit(0 if d.get("operational_ready") is True and d.get("ok") is True else 1)
' 2>/dev/null; then return 0; fi
    sleep 2
  done
  echo "[release] the API did not become operational at $API" >&2
  return 1
}

install_host() {
  if [[ "$(uname -s)" == Darwin ]]; then
    bash deploy/setup_mac.sh "$@"
  else
    bash scripts/install_quantterm_host.sh "$@"
  fi
}

stopped_host() {
  if [[ "$(uname -s)" == Darwin ]]; then
    "$PY" -c 'from scripts.release_state import _load_host_env
_load_host_env()
from product.host_orphan_recovery import quiesce_live_previous_supervisor
quiesce_live_previous_supervisor()'
  fi
  "$PY" -c 'import sys
from scripts.release_state import _answers
if _answers(sys.argv[1]):
    raise SystemExit("Cannot confirm stopped API. State unchanged.")' "$API"
}

load_storage_env() {
  # The storage identity lives in the host .env (never printed); a plain shell lacks it and the
  # preflight would fall back to the OLD default image (fail closed when mounted, wrong attach when
  # absent). Export only the allow-listed storage keys, then refuse to guess.
  local env_file="${QT_HOST_ENV_FILE:-$ROOT/.env}" exports line
  exports="$("$PY" "$ROOT/scripts/host_storage_env.py" "$env_file")" || {
    echo "[release] cannot read the storage settings from $env_file" >&2; exit 1; }
  while IFS= read -r line; do
    if [[ -n "$line" ]]; then export "$line"; fi
  done <<<"$exports"
  if [[ -z "${QT_STORAGE_BUNDLE:-}" ]]; then
    echo "[release] QT_STORAGE_BUNDLE is not configured in $env_file; refusing to guess the storage image" >&2
    exit 1
  fi
}

cmd="${1:-}"; shift || true
case "$cmd" in
  start|install|backup|rollback|verify)
    if [[ "$(uname -s)" == Darwin ]]; then
      load_storage_env
      export QT_RUNTIME_ROOT_REQUIRE_EXISTING=1
      export QT_STORAGE_PREFLIGHT_REQUIRED=1 QT_STORAGE_PREFLIGHT_PYTHON="$PY"
      bash scripts/quantterm_storage_preflight.sh
      "$PY" -c 'from scripts.release_state import _load_host_env, os, Path
_load_host_env()
from core.runtime_paths import runtime_root
expected=Path(os.environ.get("QT_STORAGE_RUNTIME") or str(Path(os.environ.get("QT_STORAGE_MOUNT") or "/Volumes/QuantTermStorage") / "QuantTerm/runtime"))
if not runtime_root().samefile(expected):
    raise SystemExit("Runtime and verified external volume disagree")'
    fi
    if [[ "$cmd" != rollback ]]; then
      "$PY" -c 'from scripts.release_state import _load_host_env
_load_host_env()
from core.runtime_paths import logs_dir
if (logs_dir() / ".qt-restore-pending").exists():
    raise SystemExit("Interrupted restore. Resume rollback from the same backup before starting.")'
    fi
    ;;
esac

case "$cmd" in
  install)
    git diff --quiet && git diff --cached --quiet || { echo "Dirty checkout. Install refused." >&2; exit 1; }
    say "commit $(git rev-parse --short=12 HEAD) on $(git rev-parse --abbrev-ref HEAD)"
    say "stopping the desk for a consistent backup"
    bash scripts/quantterm_stop.sh
    stopped_host
    "$PY" scripts/release_state.py backup
    say "installing"
    install_host "$@"
    wait_for_api
    say "verifying"
    "$PY" scripts/release_state.py verify --api "$API" --startup
    "$PY" scripts/verify_quantterm_stack.py --api "$API" --soak 0
    say "Startup passed. Connect Zerodha, then run bash scripts/quantterm_release.sh verify for daily readiness."
    ;;
  verify)
    "$PY" scripts/release_state.py verify --api "$API" "$@"
    "$PY" scripts/verify_quantterm_stack.py --api "$API" --soak 0
    ;;
  backup)
    "$PY" scripts/release_state.py backup "$@"
    ;;
  rollback)
    dir="${1:?usage: quantterm_release.sh rollback <backup_dir>}"
    dir="$("$PY" -c 'from scripts.release_state import backup_dir,Path,sys; print(backup_dir(Path(sys.argv[1])))' "$dir")"
    sha="$("$PY" -c 'import json,sys;print(json.load(open(sys.argv[1]+"/manifest.json"))["git_sha"])' "$dir")"
    [[ "$sha" =~ ^[0-9a-f]{40}$ ]] && git cat-file -e "$sha^{commit}" || { echo "Backup commit unavailable" >&2; exit 1; }
    git diff --quiet && git diff --cached --quiet || { echo "Dirty checkout. Rollback refused." >&2; exit 1; }
    "$PY" scripts/release_state.py restore --from "$dir" --api "$API"
    say "rolling back to state $dir at commit ${sha:0:12}"
    bash scripts/quantterm_stop.sh
    stopped_host
    "$PY" scripts/release_state.py restore --from "$dir" --yes --api "$API"
    git checkout --detach "$sha"
    install_host
    wait_for_api
    "$PY" scripts/release_state.py verify --api "$API" --startup
    "$PY" scripts/verify_quantterm_stack.py --api "$API" --soak 0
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
