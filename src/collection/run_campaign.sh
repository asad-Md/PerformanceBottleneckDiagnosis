#!/usr/bin/env bash
# Run a stress-test campaign and store every session as its own CSV plus a manifest.
#
#   sudo -v && ./run_campaign.sh --scenarios scenarios/balanced_v1.tsv [--repeat 2] [--only cpu_medium,idle]
#
# Output: data/raw/<host_id>/<UTC timestamp>_<campaign>/
#   manifest.json            host description, collector checksums, git commit, sessions
#   sessions/<label>_r<N>.csv  reader.c output for one session (one row per pid/cpu)
#
# The collector is src/collection/perf_monitor.bpf.o + pinner + reader (the same one that
# produced the legacy dataset). Build it first; see README.md.
set -euo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd "$HERE/../.." && pwd)
SCENARIOS=""
REPEAT=1
ONLY=""
WARMUP_S=10      # workload runs this long before the collector attaches
SKIP_START=5     # reader trims the first/last seconds of each session
SKIP_END=2
COOLDOWN_S=15
DRY_RUN=0

usage() { sed -n '2,12p' "$0"; exit "${1:-0}"; }
while [[ $# -gt 0 ]]; do
  case "$1" in
    --scenarios) SCENARIOS=$2; shift 2 ;;
    --repeat) REPEAT=$2; shift 2 ;;
    --only) ONLY=$2; shift 2 ;;
    --warmup) WARMUP_S=$2; shift 2 ;;
    --cooldown) COOLDOWN_S=$2; shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) usage 0 ;;
    *) echo "unknown argument: $1" >&2; usage 1 ;;
  esac
done
[[ -n "$SCENARIOS" ]] || usage 1
SCENARIOS=$(cd "$(dirname "$SCENARIOS")" && pwd)/$(basename "$SCENARIOS")

for bin in pinner reader perf_monitor.bpf.o; do
  [[ -f "$HERE/$bin" ]] || { echo "missing $HERE/$bin; build the collector first (README.md)" >&2; exit 1; }
done
command -v stress-ng >/dev/null || echo "[warn] stress-ng not found; stress-ng scenarios will fail" >&2

HOST_JSON=$("$HERE/host_info.sh")
HOST_ID=$(python3 -c 'import json,sys; print(json.loads(sys.argv[1])["host_id"])' "$HOST_JSON")
NPROC=$(nproc)
CAMPAIGN=$(basename "$SCENARIOS" .tsv)
RUN_ID="$(date -u +%Y%m%dT%H%M%SZ)_${CAMPAIGN}"
RUN_DIR="$REPO_ROOT/data/raw/$HOST_ID/$RUN_ID"
SESSIONS_JSONL=$(mktemp)
[[ $DRY_RUN -eq 1 ]] || mkdir -p "$RUN_DIR/sessions"
echo "[campaign] host=$HOST_ID nproc=$NPROC run=$RUN_DIR"

PINNER_PID=""; WORK_PID=""
cleanup() {
  [[ -n "$WORK_PID" ]] && kill -INT "$WORK_PID" 2>/dev/null || true
  [[ -n "$PINNER_PID" ]] && sudo kill -INT "$PINNER_PID" 2>/dev/null || true
  write_manifest "interrupted"
  exit 130
}

write_manifest() {
  local status=$1
  python3 - "$RUN_DIR/manifest.json" "$SESSIONS_JSONL" "$status" "$RUN_ID" "$SCENARIOS" "$HOST_JSON" "$HERE" "$REPO_ROOT" <<'PY'
import hashlib, json, subprocess, sys, pathlib
out, sessions_file, status, run_id, scenarios, host_json, here, root = sys.argv[1:]
def sha(p):
    p = pathlib.Path(here) / p
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else None
try:
    commit = subprocess.check_output(["git", "-C", root, "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
    dirty = bool(subprocess.check_output(["git", "-C", root, "status", "--porcelain", "--", "src/collection"], text=True, stderr=subprocess.DEVNULL).strip())
except Exception:
    commit, dirty = None, None
manifest = {
    "schema_version": 1,
    "run_id": run_id,
    "status": status,
    "collector": {
        "type": "session_snapshot",
        "description": "perf_monitor.bpf.o + pinner + reader.c: one cumulative row per (pid, cpu) per session",
        "sha256": {b: sha(b) for b in ("perf_monitor.bpf.o", "pinner", "reader")},
        "git_commit": commit,
        "collection_dir_dirty": dirty,
    },
    "scenario_file": str(pathlib.Path(scenarios).relative_to(root)) if scenarios.startswith(root) else scenarios,
    "host": json.loads(host_json),
    "sessions": [json.loads(l) for l in open(sessions_file) if l.strip()],
}
pathlib.Path(out).write_text(json.dumps(manifest, indent=2) + "\n")
PY
}
trap cleanup INT TERM

[[ $DRY_RUN -eq 1 ]] || sudo -v
while IFS=$'\t' read -r label causes intensity duration cmd; do
  [[ -z "${label// }" || "$label" == \#* ]] && continue
  if [[ -n "$ONLY" && ",$ONLY," != *",$label,"* ]]; then continue; fi
  cmd=${cmd//\{NPROC4\}/$((NPROC * 4))}
  cmd=${cmd//\{NPROC2\}/$((NPROC * 2))}
  cmd=${cmd//\{NPROC\}/$NPROC}
  for ((r = 1; r <= REPEAT; r++)); do
    csv="sessions/${label}_r${r}.csv"
    echo "[session] $label r$r ($causes, ${duration}s): $cmd"
    if [[ $DRY_RUN -eq 1 ]]; then continue; fi
    start_ns=$(date +%s%N)
    (cd "$HERE" && timeout --signal=INT "$((duration + WARMUP_S))s" bash -c "$cmd") >"$RUN_DIR/sessions/${label}_r${r}.workload.log" 2>&1 &
    WORK_PID=$!
    sleep "$WARMUP_S"
    (cd "$HERE" && sudo ./pinner --obj perf_monitor.bpf.o) >"$RUN_DIR/sessions/${label}_r${r}.pinner.log" 2>&1 &
    PINNER_PID=$!
    wait "$WORK_PID" || true; WORK_PID=""
    sudo kill -INT "$PINNER_PID" 2>/dev/null || true
    wait "$PINNER_PID" 2>/dev/null || true; PINNER_PID=""
    (cd "$HERE" && sudo ./reader --label "$label" --out "$RUN_DIR/$csv" --skip-start "$SKIP_START" --skip-end "$SKIP_END")
    sudo chown "$(id -u):$(id -g)" "$RUN_DIR/$csv"
    end_ns=$(date +%s%N)
    rows=$(( $(wc -l <"$RUN_DIR/$csv") - 1 ))
    python3 -c 'import json,sys; k=["label","causes","intensity","duration_s","command","repeat","csv","rows","start_ns","end_ns","warmup_s","skip_start_s","skip_end_s"]; v=sys.argv[1:]; d=dict(zip(k,v)); d["causes"]=[] if d["causes"]=="none" else d["causes"].split(","); [d.__setitem__(x,int(d[x])) for x in ("duration_s","repeat","rows","start_ns","end_ns","warmup_s","skip_start_s","skip_end_s")]; print(json.dumps(d))' \
      "$label" "$causes" "$intensity" "$duration" "$cmd" "$r" "$csv" "$rows" "$start_ns" "$end_ns" "$WARMUP_S" "$SKIP_START" "$SKIP_END" >>"$SESSIONS_JSONL"
    write_manifest "in_progress"
    sleep "$COOLDOWN_S"
  done
done <"$SCENARIOS"

[[ $DRY_RUN -eq 1 ]] && { echo "[campaign] dry run, nothing written"; exit 0; }
write_manifest "complete"
echo "[campaign] done: $RUN_DIR/manifest.json"
