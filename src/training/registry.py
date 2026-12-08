"""Read and update models/registry.json."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]


def registry_path(repo_root: Path = REPO_ROOT) -> Path:
    return repo_root / "models" / "registry.json"


def load(repo_root: Path = REPO_ROOT) -> dict[str, Any]:
    return json.loads(registry_path(repo_root).read_text(encoding="utf-8"))


def save(registry: dict[str, Any], repo_root: Path = REPO_ROOT) -> None:
    registry_path(repo_root).write_text(json.dumps(registry, indent=2) + "\n", encoding="utf-8")


def version_exists(task: str, version: str, repo_root: Path = REPO_ROOT) -> bool:
    registered = version in load(repo_root)["tasks"].get(task, {}).get("versions", {})
    return registered or (repo_root / "models" / task / version).exists()


def register(task: str, version: str, entry: dict[str, Any], repo_root: Path = REPO_ROOT) -> None:
    """Add a new version as a candidate. Never replaces an existing entry."""
    registry = load(repo_root)
    task_entry = registry["tasks"].setdefault(task, {"live": None, "files": {}, "versions": {}})
    if version in task_entry["versions"]:
        raise FileExistsError(f"{task}/{version} is already registered")
    entry = {"status": "candidate", "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), **entry}
    task_entry["versions"][version] = entry
    save(registry, repo_root)


def promote(task: str, version: str, repo_root: Path = REPO_ROOT) -> str | None:
    """Make ``version`` the live version for ``task``. Returns the previous live version."""
    registry = load(repo_root)
    task_entry = registry["tasks"][task]
    if version not in task_entry["versions"]:
        raise KeyError(f"{task}/{version} is not registered")
    previous = task_entry.get("live")
    if previous and previous in task_entry["versions"]:
        task_entry["versions"][previous]["status"] = "archived"
    task_entry["versions"][version]["status"] = "live"
    task_entry["live"] = version
    save(registry, repo_root)
    return previous
