#!/usr/bin/env bash
# Local emulation of the CI canonical gate: 12 deterministic shards, a fresh interpreter per
# test file, run in parallel. Writes per-shard logs and a summary under $OUT.
#   bash scripts/run_ci_local.sh [OUT_DIR]
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
OUT="${1:-$ROOT/memory/ci_local}"
PY="${PYTHON:-python}"
mkdir -p "$OUT"
rm -f "$OUT"/shard_*.log "$OUT"/failed.txt "$OUT"/summary.txt
export KITE_ACCESS_TOKEN="" TELEGRAM_BOT_TOKEN="" DEEPSEEK_API_KEY="" PYTHONPATH="$ROOT"
run_shard() {
  local index="$1"
  "$PY" - "$index" <<'PY' > "$OUT/files_$index.txt"
import hashlib, sys
from pathlib import Path
index, count = int(sys.argv[1]), 12
files = sorted(p.as_posix() for p in Path("tests").rglob("test_*.py") if "integration" not in p.parts)
print("\n".join(f for f in files if int.from_bytes(hashlib.sha256(f.encode()).digest()[:8], "big") % count == index))
PY
  while read -r file; do
    [ -z "$file" ] && continue
    timeout --signal=TERM --kill-after=30s 20m "$PY" -m pytest "$file" -q --tb=short -p no:cacheprovider >> "$OUT/shard_$index.log" 2>&1
    rc=$?
    if [ "$rc" -ne 0 ]; then echo "$file exit=$rc" >> "$OUT/failed.txt"; fi
    echo "DONE $file rc=$rc" >> "$OUT/shard_$index.log"
  done < "$OUT/files_$index.txt"
}
start=$(date +%s)
for i in $(seq 0 11); do run_shard "$i" & done
wait
total=$(cat "$OUT"/files_*.txt | grep -c . || true)
failed=$( [ -f "$OUT/failed.txt" ] && grep -c . "$OUT/failed.txt" || echo 0)
echo "files=$total failed=$failed seconds=$(( $(date +%s) - start )) sha=$(git rev-parse --short=12 HEAD 2>/dev/null)+worktree" | tee "$OUT/summary.txt"
