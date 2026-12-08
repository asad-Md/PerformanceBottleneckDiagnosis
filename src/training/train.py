"""Train a new, versioned severity classifier.

    python -m src.training.train --config src/training/configs/severity_classifier.example.json --version v9

Writes models/<task>/<version>/ and evaluations/<task>/<version>/, then registers the version
in models/registry.json as a *candidate*. It never overwrites an existing version and never
changes the live version; use ``python -m src.training.promote`` for that.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import GroupKFold

from . import dataset, registry

MODEL_TYPES = {"random_forest": RandomForestClassifier}


def _metrics(y_true: np.ndarray, proba: np.ndarray, threshold: float) -> dict[str, float]:
    pred = (proba >= threshold).astype(int)
    out = {
        "n": int(len(y_true)),
        "positive_rate": float(np.mean(y_true)) if len(y_true) else float("nan"),
        "f1_high": f1_score(y_true, pred, zero_division=0),
        "precision_high": precision_score(y_true, pred, zero_division=0),
        "recall_high": recall_score(y_true, pred, zero_division=0),
    }
    if len(np.unique(y_true)) == 2:
        out["pr_auc_high"] = average_precision_score(y_true, proba)
        out["roc_auc_high"] = roc_auc_score(y_true, proba)
    return {k: float(v) if not isinstance(v, int) else v for k, v in out.items()}


def _tune_threshold(y: np.ndarray, proba: np.ndarray) -> float:
    candidates = np.linspace(0.05, 0.95, 91)
    scores = [f1_score(y, proba >= t, zero_division=0) for t in candidates]
    return float(candidates[int(np.argmax(scores))])


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def run(config: dict[str, Any], version: str, repo_root: Path = registry.REPO_ROOT) -> dict[str, Any]:
    task = config["task"]
    if registry.version_exists(task, version, repo_root):
        raise FileExistsError(f"models/{task}/{version} already exists; pick a new version name")

    spec = dataset.DataSpec(**config["data"])
    raw = dataset.load(spec, repo_root)
    df = dataset.build_features(dataset.clean(raw))
    features: list[str] = config["features"]
    missing = [c for c in features if c not in df.columns]
    if missing:
        raise KeyError(f"Configured features are missing from the engineered data: {missing}")

    X = df.loc[:, features].replace([np.inf, -np.inf], np.nan).fillna(0).astype("float32").to_numpy()
    y = dataset.severity_labels(df, config["label"]["high_threshold_ns"]).to_numpy()
    groups = df["session_id"].to_numpy()
    hosts = df["host_id"].to_numpy()
    if len(np.unique(y)) != 2:
        raise ValueError("Training data must contain both classes")

    model_cfg = config["model"]
    make_model = lambda: MODEL_TYPES[model_cfg["type"]](**model_cfg.get("params", {}))  # noqa: E731

    # Grouped CV: rows from one session never appear in both train and test.
    eval_cfg = config.get("evaluation", {})
    n_splits = min(int(eval_cfg.get("n_splits", 5)), len(np.unique(groups)))
    oof = np.full(len(y), np.nan)
    fold_rows = []
    for fold, (tr, te) in enumerate(GroupKFold(n_splits=n_splits).split(X, y, groups)):
        fold_model = make_model().fit(X[tr], y[tr])
        oof[te] = fold_model.predict_proba(X[te])[:, 1]
        fold_rows.append({"fold": fold, "n_test_sessions": int(len(np.unique(groups[te]))),
                          **_metrics(y[te], oof[te], 0.5)})

    threshold_cfg = eval_cfg.get("decision_threshold", 0.5)
    threshold = _tune_threshold(y, oof) if threshold_cfg == "tune" else float(threshold_cfg)

    per_host = [{"host_id": h, **_metrics(y[hosts == h], oof[hosts == h], threshold)} for h in np.unique(hosts)]

    started = time.time()
    final_model = make_model().fit(X, y)
    fit_seconds = time.time() - started

    model_dir = repo_root / "models" / task / version
    eval_dir = repo_root / "evaluations" / task / version
    model_dir.mkdir(parents=True)
    eval_dir.mkdir(parents=True, exist_ok=True)

    model_path = model_dir / "model.pkl"
    joblib.dump(final_model, model_path, compress=3)
    (model_dir / "feature_cols.json").write_text(json.dumps(features, indent=2) + "\n", encoding="utf-8")
    (model_dir / "label_thresholds.json").write_text(json.dumps({
        "high_threshold_ns": config["label"]["high_threshold_ns"],
        "decision_probability_threshold": round(threshold, 4),
    }, indent=2) + "\n", encoding="utf-8")
    (model_dir / "training_config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")

    data_summary = {
        "rows": int(len(df)),
        "sessions": int(len(np.unique(groups))),
        "hosts": sorted(np.unique(hosts).tolist()),
        "positive_rate": float(y.mean()),
        "rows_per_session_label": df["session_label"].value_counts().to_dict() if "session_label" in df else {},
    }
    metrics = {
        "version": version,
        "task": task,
        "evaluation": f"GroupKFold(n_splits={n_splits}) by session, out-of-fold",
        "decision_threshold": threshold,
        "oof": _metrics(y, oof, threshold),
        "model_size_bytes": model_path.stat().st_size,
        "model_sha256": _sha256(model_path),
        "final_fit_seconds": round(fit_seconds, 2),
        "data": data_summary,
    }
    (eval_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    pd.DataFrame(fold_rows).to_csv(eval_dir / "cv_folds.csv", index=False)
    pd.DataFrame(per_host).to_csv(eval_dir / "per_host.csv", index=False)
    if hasattr(final_model, "feature_importances_"):
        pd.DataFrame({"feature": features, "importance": final_model.feature_importances_}) \
            .sort_values("importance", ascending=False).to_csv(eval_dir / "feature_importance.csv", index=False)

    (model_dir / "model_card.md").write_text(
        f"# {task} {version}\n\n"
        f"- Model: {model_cfg['type']} {json.dumps(model_cfg.get('params', {}))}\n"
        f"- Features ({len(features)}): see feature_cols.json\n"
        f"- Label: avg_stall_ns >= {config['label']['high_threshold_ns']} ns; decision threshold {threshold:.4f}\n"
        f"- Data: {data_summary['rows']:,} rows, {data_summary['sessions']} sessions, hosts {data_summary['hosts']}\n"
        f"- Out-of-fold (grouped by session): {json.dumps({k: round(v, 4) for k, v in metrics['oof'].items() if isinstance(v, float)})}\n"
        f"- Model file: {metrics['model_size_bytes'] / 1e6:.1f} MB\n"
        f"- Evaluations: evaluations/{task}/{version}/\n\n"
        f"{config.get('notes', '')}\n",
        encoding="utf-8",
    )

    registry.register(task, version, {
        "summary": config.get("notes", "").strip().splitlines()[0] if config.get("notes") else "Trained by src/training",
        "n_features": len(features),
        "training_config": f"models/{task}/{version}/training_config.json",
        "evaluation": f"evaluations/{task}/{version}/metrics.json",
    }, repo_root)
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--version", required=True, help="new version name, e.g. v9 or v9_rates")
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    metrics = run(config, args.version)
    print(json.dumps(metrics["oof"], indent=2))
    print(f"Registered {config['task']}/{args.version} as a candidate. "
          f"Promote with: python -m src.training.promote {config['task']} {args.version}")


if __name__ == "__main__":
    main()
