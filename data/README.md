# Data

| Folder | What | Tracking |
|---|---|---|
| `legacy/laptop_omen16/` | Everything collected before this layout. Laptop only (HP Omen 16, Ryzen 7 7840HS, 16 GB). `perf_metrics1.csv` (527k rows, 50 labels) and `perf_metrics2.csv` (251k rows, 3 contention labels) train v7/v7.2. `perf_metrics_a.csv` is an extra July 2026 capture with **no header row** (same 44 columns), not used by the v7 notebooks | plain git |
| `labels/` | Hand-built session-label → cause mappings for the legacy data, used by the attribution notebook. `mapping_status` marks how certain each row is | plain git |
| `raw/<host_id>/<run_id>/` | New campaigns from `src/collection/run_campaign.sh` | CSVs in Git LFS |
| `derived/` | Regenerated tables, e.g. `attribution_dataset.csv` (gitignored) | ignored |

## Row format

One row per `(pid, cpu)` per session, written by `src/collection/reader.c`. The 44 columns run from `timestamp_ns, pid, cpu, comm` to `session_label`. Counts are cumulative over the session after trimming warm-up and tear-down, so they scale with session length (see `docs/AUDIT.md` §4).

## Run manifest (`data/raw/.../manifest.json`)

```json
{
  "schema_version": 1,
  "run_id": "20261208T090000Z_balanced_v1",
  "status": "complete",
  "collector": {"type": "session_snapshot", "sha256": {"perf_monitor.bpf.o": "...", "pinner": "...", "reader": "..."}, "git_commit": "..."},
  "scenario_file": "src/collection/scenarios/balanced_v1.tsv",
  "host": {"host_id": "a1b2c3d4e5f6", "cpu_model": "...", "nproc": 16, "mem_kb": 16000000, "kernel": "...", "distro": "..."},
  "sessions": [
    {"label": "cpu_saturated", "causes": ["CPU"], "intensity": "high", "duration_s": 600, "repeat": 1,
     "csv": "sessions/cpu_saturated_r1.csv", "rows": 812, "skip_start_s": 5, "skip_end_s": 2, "command": "stress-ng --cpu 32 --timeout 600s"}
  ]
}
```

`src/training/dataset.py` reads manifests directly: `causes` become attribution targets, `host_id` and the session become CV groups, and the trimmed duration gives `window_s` for rate features.
