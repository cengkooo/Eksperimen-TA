"""
Shared Weights & Biases (W&B) helper for TA experiments.

Handles safe mode resolution (`auto` -> `online` only when a non-placeholder
`WANDB_API_KEY` is configured, otherwise `offline` with an explicit warning),
runtime metadata tagging, table/image logging, and Artifact uploads.
Never prints secret API keys.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Any

import pandas as pd

from .utils_cuda import get_runtime_metadata

DEFAULT_ENTITY = "andryanoshevchenkolimbong-itera"
DEFAULT_PROJECT = "TA-123140205-KNN-GAUR-DEAM"
PLACEHOLDER_KEY = "your_wandb_api_key_here"


def has_valid_wandb_api_key() -> bool:
    """Returns True when WANDB_API_KEY is set to a non-empty, non-placeholder value."""
    api_key = os.environ.get("WANDB_API_KEY", "").strip()
    return bool(api_key) and api_key != PLACEHOLDER_KEY


def resolve_wandb_mode(requested_mode: str = "auto") -> str:
    """
    Resolves effective W&B mode (`online`, `offline`, or `disabled`).

    - `auto`: uses `online` if a valid WANDB_API_KEY is present, else falls back
      to `offline` with an explicit warning.
    - `online`: raises RuntimeError if WANDB_API_KEY is missing/placeholder.
    """
    mode = (requested_mode or "auto").strip().lower()
    if mode not in {"auto", "online", "offline", "disabled"}:
        raise ValueError(
            f"Invalid W&B mode '{requested_mode}'. Expected one of: auto, online, offline, disabled."
        )

    if mode == "disabled":
        return "disabled"
    if mode == "offline":
        return "offline"
    if mode == "online":
        if not has_valid_wandb_api_key():
            raise RuntimeError(
                "WANDB_API_KEY is missing or still a placeholder. "
                "Set a valid key in local .env or Colab Secrets before using --wandb-mode online."
            )
        return "online"

    # mode == "auto"
    if has_valid_wandb_api_key():
        return "online"
    print("[WARN] WANDB_API_KEY tidak tersedia/placeholder; fallback ke W&B mode='offline'.")
    return "offline"


def compute_sha256(file_path: str | Path) -> str:
    """Computes SHA-256 hex digest of a file using streaming reads."""
    path = Path(file_path)
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def init_wandb_run(
    job_type: str,
    config: dict[str, Any] | None = None,
    *,
    mode: str = "auto",
    entity: str | None = None,
    project: str | None = None,
    group: str | None = None,
    run_name: str | None = None,
    tags: list[str] | None = None,
) -> tuple[Any | None, str]:
    """
    Initializes a W&B run enriched with runtime metadata.

    Returns `(run, effective_mode)`. When `effective_mode == "disabled"`, returns
    `(None, "disabled")` without importing `wandb`.
    """
    effective_mode = resolve_wandb_mode(mode)
    if effective_mode == "disabled":
        return None, "disabled"

    import wandb

    meta = get_runtime_metadata()
    merged_config = {**meta, **(config or {})}
    resolved_entity = entity or os.environ.get("WANDB_ENTITY", DEFAULT_ENTITY)
    resolved_project = project or os.environ.get("WANDB_PROJECT", DEFAULT_PROJECT)
    resolved_tags = list(dict.fromkeys([*(tags or []), job_type, meta["env_name"]]))

    run = wandb.init(
        entity=resolved_entity,
        project=resolved_project,
        mode=effective_mode,
        job_type=job_type,
        group=group,
        name=run_name,
        tags=resolved_tags,
        config=merged_config,
    )
    print(
        f"[+] W&B run active: mode={effective_mode} | entity={resolved_entity} "
        f"| project={resolved_project} | job_type={job_type} | id={run.id}"
    )
    return run, effective_mode


def log_dataframe_table(run: Any | None, key: str, df: pd.DataFrame, max_rows: int = 1000) -> None:
    """Logs a DataFrame preview as a `wandb.Table` when a run is active."""
    if run is None or df.empty:
        return
    import wandb

    # Flatten MultiIndex columns if present (e.g., groupby agg tables)
    export_df = df.copy()
    if isinstance(export_df.columns, pd.MultiIndex):
        export_df.columns = [
            "_".join(str(part) for part in col if str(part)).strip("_")
            for col in export_df.columns.to_flat_index()
        ]
    if len(export_df) > max_rows:
        export_df = export_df.head(max_rows)
    run.log({key: wandb.Table(dataframe=export_df)})


def log_image_file(run: Any | None, key: str, image_path: str | Path) -> None:
    """Logs a PNG/JPG figure as a `wandb.Image` when a run is active."""
    path = Path(image_path)
    if run is None or not path.exists():
        return
    import wandb

    run.log({key: wandb.Image(str(path))})


def log_file_artifact(
    run: Any | None,
    name: str,
    artifact_type: str,
    paths: list[str | Path],
    metadata: dict[str, Any] | None = None,
    description: str | None = None,
) -> Any | None:
    """Uploads one or more local files as a versioned W&B Artifact."""
    if run is None:
        return None
    existing = [Path(p) for p in paths if p is not None and Path(p).exists()]
    if not existing:
        print(f"[WARN] Artifact '{name}' dilewati karena tidak ada berkas yang ditemukan.")
        return None

    import wandb

    artifact = wandb.Artifact(
        name=name,
        type=artifact_type,
        description=description,
        metadata=metadata or {},
    )
    for path in existing:
        artifact.add_file(str(path), name=path.name)
    logged = run.log_artifact(artifact)
    print(f"[+] W&B artifact logged: {name} (type={artifact_type}, files={len(existing)})")
    return logged


def finish_wandb_run(run: Any | None) -> None:
    """Safely finishes an active W&B run."""
    if run is not None:
        run.finish()
