# Why archived: continuous time-series collection

- **Idea.** `collector.c` loads `perf_monitor.bpf.o`, then on every interval (as short as 100 ms) iterates the four maps, merges rows by `(pid, cpu)`, zeroes the entries and appends to `perf_metrics.csv`. The resulting time series was meant for trend and LSTM-style models (`perf_analysis.ipynb`).
- **What went wrong.** Writing to disk continuously created its own CPU and I/O load. The collector became the main source of stress, so every labelled session looked alike (the "observer effect"; see `docs/research-notes/researchSummary.txt`, phase 1).
- **What it led to.** Keep counters in pinned kernel maps and read them once per session (approach2, then approach3 / `src/collection`).
- **Still useful.** The read-and-zero loop is the pattern needed if training data should be collected in 5-second windows like the realtime predictor. At a 5 s interval the overhead is far smaller than at 100 ms. See `docs/AUDIT.md` §4.
