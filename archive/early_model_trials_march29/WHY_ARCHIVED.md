# Why archived: early model trials (March 29)

- **Idea.** First modelling attempts on approach2-style data. `march29_1` is an RF with label consolidation. `march29_2` uses artificial time windows built from row order. `march29_3` is a PyTorch classifier with GroupShuffleSplit. Saved models: `rf_model.pkl`, `best.pt`, `best_model.pt`, `label_encoder.pkl`.
- **What went wrong.** The targets were session labels (see approach2), and "time windows" were taken from row index rather than real timestamps. The notebooks also note inefficient CPU use in the NN training loop.
- **What it led to.** Per-process labels from measured stall, and grouped-by-session validation (`src/ml`, then approach 3).
