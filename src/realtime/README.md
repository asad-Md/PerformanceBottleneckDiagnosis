# Realtime inference pipeline

The realtime pipeline uses a dedicated reduced eBPF collector, a severity classifier and a matching attribution MLP: the 33-feature pair (v7 + v7_full) on `fixed`/`fixed-33`, or the 20-feature SHAP-reduced pair (v7_shap) on `fixed-20`. It reconstructs per-`(pid, cpu)` rows from four pinned maps, engineers the notebook features in userspace, and runs both models on the exact saved feature order.

## Build the reduced collector and pinner

Install the host build prerequisites (`clang` with the BPF target, `gcc`, libbpf development headers/libraries, and bpftool), then build from this directory:

```bash
cd src/realtime
clang -O2 -g -target bpf -D__TARGET_ARCH_x86 \
  -I/usr/include/bpf \
  -c realtime_monitor.bpf.c -o realtime_monitor.bpf.o
gcc -O2 -Wall -Wextra -o realtime_pinner pinner.c -lbpf -lelf -lz
```

Use the matching `__TARGET_ARCH_*` define for a non-x86 host. Keep
`realtime_pinner` beside `realtime_monitor.bpf.o`; when no object override is
provided, the pinner resolves the object relative to its executable, not the
current working directory. Start a fresh collection session as root from any
directory:

```bash
sudo /path/to/PerformanceBottleneckDiagnosis/src/realtime/realtime_pinner
```

Stop any previous collector first. The pinner replaces stale pins under
`/sys/fs/bpf/pbd_test`, loads the specified object, attaches every required
probe, and exits with an error rather than leaving a partial collector
attached. It leaves the four maps pinned when stopped with Ctrl+C.

In a second terminal, run diagnosis from the repository root with the project environment:

```bash
cd /path/to/PerformanceBottleneckDiagnosis
source venv/bin/activate
sudo -E "$(which python)" -m src.realtime.predictor
```

Stop the predictor before starting a new pinner session. The normal predictor shutdown unpins maps; the benchmark intentionally retains them. The pinner does not launch workloads; run bounded workloads separately and size memory workloads conservatively for the host.

## Model artifacts

Artifacts are resolved through `models/registry.json`: for each task the realtime pipeline loads the version marked `live` from `models/<task>/<version>/`.

| Task | Live version | Files |
|---|---|---|
| `severity_classifier` | `v7` (33-feature line) / `v7_shap` (20-feature line) | `model.pkl`, `feature_cols.json`, `label_thresholds.json` |
| `attribution_mlp` | `v7_full` (33) / `v7_shap` (20) | `baseline_original_best.pt`, `feature_scaler.pkl`, `attribution_feature_cols.json`, `attribution_target_cols.json` |

The notebooks write straight into the registry folders. Realtime configuration fails explicitly when any required file is absent or incompatible.

Overrides, all optional:

- `REALTIME_SEVERITY_VERSION` / `REALTIME_ATTRIBUTION_VERSION` load another registered version (for example `v7_shap` / `v7_shap` for the 20-feature pair on the 33-feature line).
- `REALTIME_MODEL_PATH`, `REALTIME_FEATURE_COLS_PATH`, `REALTIME_LABEL_THRESHOLDS_PATH`, `REALTIME_ATTRIBUTION_MODEL_PATH`, `REALTIME_ATTRIBUTION_SCALER_PATH`, `REALTIME_ATTRIBUTION_FEATURE_COLS_PATH`, `REALTIME_ATTRIBUTION_TARGET_COLS_PATH` point at individual files.
- `REALTIME_MODEL_REGISTRY` uses a different registry file.

The realtime reader applies the saved binary decision threshold and rejects any feature-list/model-order mismatch. Each attribution network predicts the six existing cause labels from its own saved feature list.

## Map snapshot behavior

- The `/api/live` dashboard reader is read-only. The collector removes scheduler
  entries for each exiting TID and removes memory, syscall, and lock entries for
  a TGID only when its final thread exits. These maps represent active task
  lifetimes, not retained historical records; completed-process counters are
  intentionally retired to release hash-map capacity.
- Exit cleanup scans the relevant hash map only from `sched_process_exit`, not
  on scheduler events or dashboard refreshes. Cleanup errors are reported with
  `bpf_printk`; the collector does not silently treat a partial cleanup as
  complete. The maps have a fixed maximum size, so the exit scan is bounded by
  that map's entry count.
- The inference reader uses bpftool dumps only to enumerate candidate keys, validates every map's BTF/ABI, then consumes each current value with libbpf's atomic lookup-and-delete operation. Updates before a key's atomic consume are included; updates after it recreate the key for the next interval. Candidate keys absent because exit cleanup or another consumer already removed them are skipped.
- Atomic consumption is per key, not one transaction across all four maps. A process can exit between map reads, so an interval may omit its final counters if exit cleanup removes them before that key is consumed. A failure after some keys have been consumed retains those values in the reader process for its next successful interval; a reader-process crash cannot recover its in-memory partial interval.
- Map reading first dumps all four maps to obtain bounded candidate keys, then validates configured pinned-map IDs and BTF layouts before consumption. It opens each map and rechecks the descriptor ID, hash type, key size, and value size immediately before consuming entries. Missing pins, replaced/incompatible maps, malformed keys, and atomic-operation failures stop inference explicitly.
- The dashboard reader remains read-only. It can observe a mixed cross-map view while inference consumes keys; this is not an atomic four-map snapshot.
- The BPF object records only the raw values needed to compute the selected classifier and attribution inputs. Derived ratios and logarithms are computed in userspace to match training.
- The configured polling interval defaults to five seconds and targets cycle start-to-start cadence. If a cycle takes longer, the next starts immediately.
