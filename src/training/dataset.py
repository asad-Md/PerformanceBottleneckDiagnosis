"""Load training data from data/raw run manifests and/or the legacy CSVs.

Every returned row carries ``host_id``, ``run_id`` and ``session_id`` so evaluation can be
grouped by session (rows of one session never straddle train and test) and reported per host.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from src.realtime.realtime_reader import engineer_features_v5

CAUSE_COLUMNS = ["CPU", "Memory", "Cache", "IO", "Lock", "ContextSwitch"]


@dataclass
class DataSpec:
    raw_runs: list[str]          # glob patterns relative to repo root, e.g. "data/raw/*/*"
    legacy_csvs: list[str]       # e.g. "data/legacy/laptop_omen16/perf_metrics1.csv"
    legacy_host_id: str = "laptop_omen16"


def _load_raw_run(run_dir: Path) -> pd.DataFrame:
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    host_id = manifest["host"]["host_id"]
    frames = []
    for session in manifest["sessions"]:
        df = pd.read_csv(run_dir / session["csv"])
        df["host_id"] = host_id
        df["run_id"] = manifest["run_id"]
        df["session_id"] = f"{host_id}/{manifest['run_id']}/{session['label']}_r{session['repeat']}"
        df["window_s"] = max(session["duration_s"] - session["skip_start_s"] - session["skip_end_s"], 1)
        for cause in CAUSE_COLUMNS:
            df[cause] = int(cause in session["causes"])
        frames.append(df)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def _load_legacy_csv(path: Path, host_id: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["host_id"] = host_id
    df["run_id"] = path.stem
    # Legacy files append several sessions with the same label; label is the finest grouping
    # available, so treat each (file, label) as one session.
    df["session_id"] = host_id + "/" + path.stem + "/" + df["session_label"].astype(str)
    df["window_s"] = np.nan  # unknown: sessions were not timed in the legacy files
    return df


def load(spec: DataSpec, repo_root: Path) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for pattern in spec.raw_runs:
        for run_dir in sorted(repo_root.glob(pattern)):
            if (run_dir / "manifest.json").is_file():
                frames.append(_load_raw_run(run_dir))
    for rel in spec.legacy_csvs:
        frames.append(_load_legacy_csv(repo_root / rel, spec.legacy_host_id))
    frames = [f for f in frames if not f.empty]
    if not frames:
        raise FileNotFoundError("No training data matched the data spec")
    return pd.concat(frames, ignore_index=True)


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Same row filter as the v7.2 training notebook."""
    return df[(df["pid"] > 0) & (df["ctx_switches"] > 0) & (df["latency_count"] > 0)].copy()


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Use the realtime feature code so training and inference cannot drift apart."""
    return engineer_features_v5(df)


def severity_labels(df: pd.DataFrame, high_threshold_ns: int) -> pd.Series:
    return (df["avg_stall_ns"] >= high_threshold_ns).astype("int8")
