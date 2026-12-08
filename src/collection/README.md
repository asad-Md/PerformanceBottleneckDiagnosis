# Training-data collection

This is the full eBPF collector that produced the training data, plus a campaign runner for new stress tests. It records scheduling stall (`stall_ns`, `avg_stall_ns`), which is the source of the severity label. The reduced collector in `src/realtime` does not, so training data must come from here.

```
perf_monitor.bpf.c / .o   BPF probes: sched, memory, syscalls, locks -> four pinned maps
pinner.c / pinner         loads the object, pins maps under /sys/fs/bpf, waits for Ctrl+C
reader.c / reader         reads the pinned maps once, trims warm-up/tear-down, writes CSV
vmlinux.h                 kernel BTF types for the BPF build
host_info.sh              JSON description of the machine (stored in every manifest)
run_campaign.sh           runs a scenario file and writes data/raw/<host_id>/<run_id>/
scenarios/balanced_v1.tsv balanced scenario set (similar session counts per cause)
workloads/ml_stress.py    CPU-only ML training workloads used as realistic stressors
legacy_scripts/           autoData*.sh / autoTest.sh that produced data/legacy (kept for reference)
```

## Build (once per machine)

```bash
sudo apt install clang gcc libbpf-dev libelf-dev zlib1g-dev bpftool stress-ng
cd src/collection
# vmlinux.h is from the original laptop; regenerate it for another kernel:
bpftool btf dump file /sys/kernel/btf/vmlinux format c > vmlinux.h
clang -O2 -g -target bpf -D__TARGET_ARCH_x86 -I/usr/include/bpf -c perf_monitor.bpf.c -o perf_monitor.bpf.o
gcc -O2 -o pinner pinner.c -lbpf -lelf -lz
gcc -O2 -o reader reader.c -lbpf -lelf -lz
```

The committed `pinner`, `reader` and `perf_monitor.bpf.o` were built on the original laptop. Rebuild them on other machines. The manifest records their checksums, so mixed builds stay traceable.

## Run a campaign

```bash
sudo -v                                   # the runner uses sudo for pinner/reader
./run_campaign.sh --scenarios scenarios/balanced_v1.tsv --dry-run    # print the plan
./run_campaign.sh --scenarios scenarios/balanced_v1.tsv --repeat 2
./run_campaign.sh --scenarios scenarios/balanced_v1.tsv --only idle,cpu_saturated
```

For every scenario the runner:
1. starts the workload
2. attaches the collector after `--warmup` seconds
3. stops the collector when the workload ends
4. runs `reader` into `sessions/<label>_r<N>.csv`
5. appends the session to `manifest.json`

Ctrl+C stops the current workload and writes the manifest with `status: interrupted`. Workload and pinner logs sit next to each CSV; they are gitignored.

## Scenario files

These are tab-separated files with the columns `label  causes  intensity  duration_s  command`.
- `causes` lists the intended bottleneck resources (`CPU,Memory,Cache,IO,Lock,ContextSwitch`, or `none`). They become the attribution targets.
- Use `{NPROC}`, `{NPROC2}` and `{NPROC4}` instead of fixed worker counts, so a scenario applies similar relative pressure on any machine. The legacy scripts used fixed counts like `--cpu 128`.
- Keep causes balanced. The legacy data is CPU-heavy (see `docs/AUDIT.md`).

## Known gaps

- `reader.c` writes one cumulative row per `(pid, cpu)` per session, while realtime inference uses 5-second windows. A periodic read-and-clear mode in `reader.c` would make training rows match inference. See `docs/PIPELINE_PLAN.md`, step 5.
- The memory scenarios use percentages of RAM. Check swap and OOM behaviour on small machines first with `--only` and a short duration.
