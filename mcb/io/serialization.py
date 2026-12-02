"""JSON serialization helpers for benchmark reports and 3-SAT suites."""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import jax
import numpy as np

from mcb.problems.base import BenchmarkSuite
from mcb.problems.sat3 import SAT3Instance
from mcb.types import BenchmarkReport


def to_jsonable(obj: Any) -> Any:
    """Recursively convert dataclasses, NumPy/JAX arrays, Paths, and sets to JSON types."""
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return {
            f.name: to_jsonable(getattr(obj, f.name)) for f in dataclasses.fields(obj)
        }
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, jax.Array):
        return np.asarray(obj).tolist()
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, Mapping):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, (set, frozenset)):
        return [to_jsonable(v) for v in sorted(obj, key=str)]
    return obj


def save_report(report: BenchmarkReport, path: str | Path) -> Path:
    """Serialize a ``BenchmarkReport`` to pretty-printed JSON and return its Path."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = to_jsonable(report)
    out_path.write_text(
        json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return out_path


def load_report_dict(path: str | Path) -> dict[str, Any]:
    """Load a serialized ``BenchmarkReport`` JSON file as a dictionary."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise TypeError(
            f"Expected JSON object in report file {path}, got {type(data).__name__}"
        )
    return data


def save_sat3_suite(suite: BenchmarkSuite[SAT3Instance], path: str | Path) -> Path:
    """Serialize a ``BenchmarkSuite[SAT3Instance]`` to JSON and return its Path."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "name": suite.name,
        "problem_name": suite.problem_name,
        "metadata": to_jsonable(suite.metadata),
        "instances": [
            {
                "instance_id": inst.instance_id,
                "n_vars": int(inst.n_vars),
                "clauses": inst.clauses.tolist(),
            }
            for inst in suite.instances
        ],
    }
    out_path.write_text(
        json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return out_path


def load_sat3_suite(path: str | Path) -> BenchmarkSuite[SAT3Instance]:
    """Load a ``BenchmarkSuite[SAT3Instance]`` from a JSON file."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise TypeError(
            f"Expected JSON object in suite file {path}, got {type(data).__name__}"
        )
    for required_key in ("name", "problem_name", "instances"):
        if required_key not in data:
            raise ValueError(
                f"Suite file {path} is missing required key {required_key!r}"
            )

    raw_instances = data["instances"]
    if not isinstance(raw_instances, list):
        raise TypeError(
            f"Suite file {path} 'instances' must be a list, got {type(raw_instances).__name__}"
        )

    instances: list[SAT3Instance] = []
    for idx, item in enumerate(raw_instances):
        if not isinstance(item, dict):
            raise TypeError(
                f"Suite file {path} instances[{idx}] must be an object, got {type(item).__name__}"
            )
        for item_key in ("instance_id", "n_vars", "clauses"):
            if item_key not in item:
                raise ValueError(
                    f"Suite file {path} instances[{idx}] is missing required key {item_key!r}"
                )
        raw_clauses = item["clauses"]
        if not isinstance(raw_clauses, list):
            raise TypeError(
                f"Suite file {path} instances[{idx}].clauses must be a list"
            )
        clauses = (
            np.asarray(raw_clauses)
            if len(raw_clauses) > 0
            else np.empty((0, 3), dtype=np.int32)
        )
        n_vars_val = item["n_vars"]
        if isinstance(n_vars_val, bool) or not isinstance(n_vars_val, int):
            raise TypeError(
                f"Suite file {path} instances[{idx}].n_vars must be an integer, got {n_vars_val!r}"
            )
        instances.append(
            SAT3Instance(
                instance_id=str(item["instance_id"]),
                n_vars=n_vars_val,
                clauses=clauses,
            )
        )

    metadata = data.get("metadata", {})
    if not isinstance(metadata, dict):
        raise TypeError(
            f"Suite file {path} metadata must be a JSON object, got {type(metadata).__name__}"
        )

    return BenchmarkSuite(
        name=str(data["name"]),
        problem_name=str(data["problem_name"]),
        instances=tuple(instances),
        metadata=dict(metadata),
    )


__all__ = [
    "load_report_dict",
    "load_sat3_suite",
    "save_report",
    "save_sat3_suite",
    "to_jsonable",
]
