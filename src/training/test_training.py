from __future__ import annotations

import json
import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.training import registry, train

REPO_ROOT = Path(__file__).resolve().parents[2]
RAW_COLUMNS = [
    "pid", "cpu", "ctx_switches", "voluntary_switches", "involuntary_switches", "cpu_migrations",
    "total_runtime_ns", "latency_count", "avg_stall_ns", "minor_faults", "major_faults",
    "kfree_count", "total_alloc_bytes", "syscall_count", "avg_syscall_latency_ns",
    "max_syscall_latency_ns", "read_bytes", "write_bytes", "mutex_contentions",
    "avg_mutex_wait_ns", "rwsem_read_contentions", "rwsem_write_contentions",
]


def _session_frame(rng: np.random.Generator, label: str, stressed: bool, rows: int = 60) -> pd.DataFrame:
    data = {c: rng.integers(1, 1000, rows) for c in RAW_COLUMNS}
    data["ctx_switches"] = rng.integers(50, 500, rows)
    data["avg_stall_ns"] = rng.integers(1_600_000, 3_000_000, rows) if stressed else rng.integers(1, 1_000_000, rows)
    data["involuntary_switches"] = data["ctx_switches"] // (2 if stressed else 10)
    df = pd.DataFrame(data)
    df["session_label"] = label
    return df


class TrainingPipelineTests(unittest.TestCase):
    def setUp(self) -> None:
        self.root = Path(tempfile.mkdtemp())
        (self.root / "models").mkdir()
        shutil.copy(REPO_ROOT / "models" / "registry.json", self.root / "models" / "registry.json")
        rng = np.random.default_rng(0)
        run = self.root / "data" / "raw" / "hostA" / "run1"
        (run / "sessions").mkdir(parents=True)
        sessions = []
        for i, (label, stressed, causes) in enumerate(
            [("idle", False, []), ("cpu", True, ["CPU"]), ("lock", True, ["Lock"]),
             ("idle2", False, []), ("mem", True, ["Memory"]), ("light", False, [])]
        ):
            _session_frame(rng, label, stressed).to_csv(run / "sessions" / f"{label}_r1.csv", index=False)
            sessions.append({"label": label, "causes": causes, "duration_s": 60, "repeat": 1,
                             "csv": f"sessions/{label}_r1.csv", "skip_start_s": 5, "skip_end_s": 2})
        (run / "manifest.json").write_text(json.dumps({
            "run_id": "run1", "host": {"host_id": "hostA"}, "sessions": sessions}))
        legacy = self.root / "data" / "legacy" / "old.csv"
        legacy.parent.mkdir(parents=True)
        pd.concat([_session_frame(rng, "old_cpu", True), _session_frame(rng, "old_idle", False)]).to_csv(legacy, index=False)
        self.config = json.loads((REPO_ROOT / "src/training/configs/severity_classifier.example.json").read_text())
        self.config["data"] = {"raw_runs": ["data/raw/*/*"], "legacy_csvs": ["data/legacy/old.csv"], "legacy_host_id": "laptop"}
        self.config["model"]["params"] = {"n_estimators": 10, "max_depth": 4, "random_state": 0}
        self.config["evaluation"] = {"n_splits": 3, "decision_threshold": "tune"}

    def tearDown(self) -> None:
        shutil.rmtree(self.root)

    def test_trains_new_version_without_touching_live(self) -> None:
        metrics = train.run(self.config, "v_test", self.root)
        model_dir = self.root / "models" / "severity_classifier" / "v_test"
        eval_dir = self.root / "evaluations" / "severity_classifier" / "v_test"
        for name in ("model.pkl", "feature_cols.json", "label_thresholds.json", "training_config.json", "model_card.md"):
            self.assertTrue((model_dir / name).is_file(), name)
        for name in ("metrics.json", "cv_folds.csv", "per_host.csv", "feature_importance.csv"):
            self.assertTrue((eval_dir / name).is_file(), name)
        self.assertEqual(sorted(metrics["data"]["hosts"]), ["hostA", "laptop"])
        reg = registry.load(self.root)["tasks"]["severity_classifier"]
        self.assertEqual(reg["versions"]["v_test"]["status"], "candidate")
        original_live = json.loads((REPO_ROOT / "models" / "registry.json").read_text())["tasks"]["severity_classifier"]["live"]
        self.assertEqual(reg["live"], original_live)

    def test_refuses_to_overwrite_existing_version(self) -> None:
        train.run(self.config, "v_test", self.root)
        with self.assertRaises(FileExistsError):
            train.run(self.config, "v_test", self.root)
        with self.assertRaises(FileExistsError):
            train.run(self.config, "v7", self.root)

    def test_promote_switches_live_and_archives_previous(self) -> None:
        train.run(self.config, "v_test", self.root)
        original_live = registry.load(self.root)["tasks"]["severity_classifier"]["live"]
        previous = registry.promote("severity_classifier", "v_test", self.root)
        reg = registry.load(self.root)["tasks"]["severity_classifier"]
        self.assertEqual(previous, original_live)
        self.assertEqual(reg["live"], "v_test")
        self.assertEqual(reg["versions"][original_live]["status"], "archived")


if __name__ == "__main__":
    unittest.main()
