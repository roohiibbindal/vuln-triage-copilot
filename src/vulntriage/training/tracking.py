"""Thin MLflow wrapper. Tracking is local (./mlruns); failures never break training."""

from __future__ import annotations

from contextlib import contextmanager
from typing import Any, Iterator

from vulntriage.config import get_settings
from vulntriage.logging_utils import get_logger

log = get_logger(__name__)


def _flatten(d: dict[str, Any], prefix: str = "") -> dict[str, float]:
    out: dict[str, float] = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(_flatten(v, key + "."))
        elif isinstance(v, (int, float)) and not isinstance(v, bool):
            out[key] = float(v)
    return out


def tracking_uri() -> str:
    """SQLite backend (MLflow 3 deprecates the plain file store). Works on Windows paths too."""
    d = get_settings().paths.mlflow_dir
    d.mkdir(parents=True, exist_ok=True)
    return f"sqlite:///{(d / 'mlflow.db').as_posix()}"


@contextmanager
def mlflow_run(experiment: str, run_name: str, params: dict[str, Any]) -> Iterator[Any]:
    try:
        import mlflow

        mlflow.set_tracking_uri(tracking_uri())
        if mlflow.get_experiment_by_name(experiment) is None:
            artifacts = (get_settings().paths.mlflow_dir / "artifacts" / experiment).resolve().as_uri()
            mlflow.create_experiment(experiment, artifact_location=artifacts)
        mlflow.set_experiment(experiment)
        run = mlflow.start_run(run_name=run_name)
        mlflow.log_params({k: str(v)[:250] for k, v in params.items()})
    except Exception as exc:  # tracking is optional; never block training on it
        log.warning("MLflow unavailable (%s); continuing without tracking", exc)
        yield None
        return
    try:
        yield run
    finally:
        mlflow.end_run()


def log_metrics(metrics: dict[str, Any], prefix: str = "", step: int | None = None) -> None:
    try:
        import mlflow

        if mlflow.active_run() is None:
            return
        flat = {k.replace("/", "_"): v for k, v in _flatten(metrics, prefix).items()}
        mlflow.log_metrics(flat, step=step)
    except Exception as exc:  # tracking must never kill a training job
        log.warning("mlflow logging failed: %s", exc)


def log_artifact(path: str) -> None:
    try:
        import mlflow

        if mlflow.active_run() is not None:
            mlflow.log_artifact(path)
    except Exception as exc:
        log.warning("mlflow artifact logging failed: %s", exc)
