from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_REGISTRY_PATH = REPO_ROOT / "models" / "registry.json"


def load_registry(path: str | Path | None = None) -> dict[str, Any]:
    """Load models/registry.json (or the file named by REALTIME_MODEL_REGISTRY)."""
    registry_path = Path(path or os.getenv("REALTIME_MODEL_REGISTRY") or DEFAULT_REGISTRY_PATH)
    try:
        return json.loads(registry_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"Could not read model registry {registry_path}: {exc}") from exc


def resolve_artifacts(
    task: str, version: str | None = None, registry: dict[str, Any] | None = None
) -> dict[str, str]:
    """Return absolute artifact paths for ``task`` at ``version`` (default: the live version).

    Paths are resolved as ``models/<task>/<version>/<file>``. A version entry may override
    the task-level file names through its own ``files`` mapping.
    """
    registry = registry if registry is not None else load_registry()
    try:
        task_entry = registry["tasks"][task]
    except KeyError as exc:
        raise RuntimeError(f"Model registry has no task {task!r}") from exc
    version = version or task_entry["live"]
    version_entry = task_entry.get("versions", {}).get(version)
    if version_entry is None:
        raise RuntimeError(f"Model registry has no version {version!r} for task {task!r}")
    files = {**task_entry.get("files", {}), **version_entry.get("files", {})}
    version_dir = REPO_ROOT / "models" / task / version
    return {name: str(version_dir / filename) for name, filename in files.items()}


@dataclass
class RealtimeConfig:
    polling_interval_s: float = 5.0
    pin_base: str = "/sys/fs/bpf"
    bpf_object_path: str = ""
    sched_map_path: str = "/sys/fs/bpf/sched_map"
    mem_map_path: str = "/sys/fs/bpf/mem_map"
    syscall_map_path: str = "/sys/fs/bpf/syscall_map"
    lock_map_path: str = "/sys/fs/bpf/lock_map"

    model_path: str = ""
    scaler_path: str = ""
    feature_cols_path: str = ""
    label_thresholds_path: str = ""
    attribution_model_path: str = ""
    attribution_scaler_path: str = ""
    attribution_feature_cols_path: str = ""
    attribution_target_cols_path: str = ""


def load_config() -> RealtimeConfig:
    cfg = RealtimeConfig()
    local_dir = Path(__file__).resolve().parent

    cfg.polling_interval_s = float(os.getenv("REALTIME_POLLING_INTERVAL_S", "5.0"))
    cfg.pin_base = os.getenv("REALTIME_PIN_BASE", "/sys/fs/bpf")
    cfg.bpf_object_path = os.getenv(
        "REALTIME_BPF_OBJECT_PATH",
        str(local_dir / "realtime_monitor.bpf.o"),
    )
    cfg.sched_map_path = os.getenv("REALTIME_SCHED_MAP", f"{cfg.pin_base}/sched_map")
    cfg.mem_map_path = os.getenv("REALTIME_MEM_MAP", f"{cfg.pin_base}/mem_map")
    cfg.syscall_map_path = os.getenv("REALTIME_SYSCALL_MAP", f"{cfg.pin_base}/syscall_map")
    cfg.lock_map_path = os.getenv("REALTIME_LOCK_MAP", f"{cfg.pin_base}/lock_map")

    severity = resolve_artifacts("severity_classifier", os.getenv("REALTIME_SEVERITY_VERSION"))
    cfg.model_path = os.getenv("REALTIME_MODEL_PATH", severity["model"])
    cfg.scaler_path = os.getenv("REALTIME_SCALER_PATH", severity.get("scaler", ""))
    cfg.feature_cols_path = os.getenv("REALTIME_FEATURE_COLS_PATH", severity["feature_cols"])
    cfg.label_thresholds_path = os.getenv(
        "REALTIME_LABEL_THRESHOLDS_PATH", severity["label_thresholds"]
    )

    attribution = resolve_artifacts("attribution_mlp", os.getenv("REALTIME_ATTRIBUTION_VERSION"))
    cfg.attribution_model_path = os.getenv("REALTIME_ATTRIBUTION_MODEL_PATH", attribution["model"])
    cfg.attribution_scaler_path = os.getenv(
        "REALTIME_ATTRIBUTION_SCALER_PATH", attribution["scaler"]
    )
    cfg.attribution_feature_cols_path = os.getenv(
        "REALTIME_ATTRIBUTION_FEATURE_COLS_PATH", attribution["feature_cols"]
    )
    cfg.attribution_target_cols_path = os.getenv(
        "REALTIME_ATTRIBUTION_TARGET_COLS_PATH", attribution["target_cols"]
    )

    return cfg