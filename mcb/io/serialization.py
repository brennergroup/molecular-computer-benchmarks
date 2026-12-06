"""JSON serialization helpers for benchmark reports and problem suites."""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import jax
import numpy as np

from mcb.problems.base import BenchmarkSuite, ProblemInstance
from mcb.problems.graph_coloring import GraphColoringInstance
from mcb.problems.hamiltonian_path import HamiltonianPathInstance
from mcb.problems.maxcut import MaxCutInstance
from mcb.problems.sat3 import SAT3Instance
from mcb.problems.subgraph_iso import SubgraphIsoInstance
from mcb.problems.xorsat3 import XORSAT3Instance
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


def _require_keys(
    item: dict[str, Any], keys: tuple[str, ...], path: str | Path, idx: int
) -> None:
    for key in keys:
        if key not in item:
            raise ValueError(
                f"Suite file {path} instances[{idx}] is missing required key {key!r}"
            )


def _require_int_field(
    item: dict[str, Any], key: str, path: str | Path, idx: int
) -> int:
    val = item[key]
    if isinstance(val, bool) or not isinstance(val, int):
        raise TypeError(
            f"Suite file {path} instances[{idx}].{key} must be an integer, got {val!r}"
        )
    return val


def _require_str_field(
    item: dict[str, Any], key: str, path: str | Path, idx: int
) -> str:
    val = item[key]
    if not isinstance(val, str):
        raise TypeError(
            f"Suite file {path} instances[{idx}].{key} must be a string, got {val!r}"
        )
    if not val.strip():
        raise ValueError(
            f"Suite file {path} instances[{idx}].{key} must be a non-empty string"
        )
    return val


def _require_list_field(
    item: dict[str, Any], key: str, path: str | Path, idx: int
) -> list[Any]:
    val = item[key]
    if not isinstance(val, list):
        raise TypeError(f"Suite file {path} instances[{idx}].{key} must be a list")
    return val


def _require_bool_field(
    item: dict[str, Any], key: str, path: str | Path, idx: int
) -> bool:
    val = item[key]
    if not isinstance(val, bool):
        raise TypeError(
            f"Suite file {path} instances[{idx}].{key} must be a bool, got {val!r}"
        )
    return val


def _require_optional_int_field(
    item: dict[str, Any], key: str, path: str | Path, idx: int
) -> int | None:
    val = item[key]
    if val is None:
        return None
    if isinstance(val, bool) or not isinstance(val, int):
        raise TypeError(
            f"Suite file {path} instances[{idx}].{key} must be an integer or null, got {val!r}"
        )
    return val


def _require_edges_field(
    item: dict[str, Any], key: str, path: str | Path, idx: int
) -> np.ndarray:
    raw_edges = _require_list_field(item, key, path, idx)
    return (
        np.asarray(raw_edges)
        if len(raw_edges) > 0
        else np.empty((0, 2), dtype=np.int32)
    )


def _serialize_sat3_instance(inst: SAT3Instance) -> dict[str, Any]:
    return {
        "instance_id": inst.instance_id,
        "n_vars": int(inst.n_vars),
        "clauses": inst.clauses.tolist(),
    }


def _deserialize_sat3_instance(
    item: dict[str, Any], path: str | Path, idx: int
) -> SAT3Instance:
    _require_keys(item, ("instance_id", "n_vars", "clauses"), path, idx)
    instance_id = _require_str_field(item, "instance_id", path, idx)
    n_vars_val = _require_int_field(item, "n_vars", path, idx)
    raw_clauses = _require_list_field(item, "clauses", path, idx)
    clauses = (
        np.asarray(raw_clauses)
        if len(raw_clauses) > 0
        else np.empty((0, 3), dtype=np.int32)
    )
    return SAT3Instance(
        instance_id=instance_id,
        n_vars=n_vars_val,
        clauses=clauses,
    )


def _serialize_xorsat3_instance(inst: XORSAT3Instance) -> dict[str, Any]:
    return {
        "instance_id": inst.instance_id,
        "n_vars": int(inst.n_vars),
        "clauses": inst.clauses.tolist(),
        "rhs": inst.rhs.tolist(),
    }


def _deserialize_xorsat3_instance(
    item: dict[str, Any], path: str | Path, idx: int
) -> XORSAT3Instance:
    _require_keys(item, ("instance_id", "n_vars", "clauses", "rhs"), path, idx)
    instance_id = _require_str_field(item, "instance_id", path, idx)
    n_vars_val = _require_int_field(item, "n_vars", path, idx)
    raw_clauses = _require_list_field(item, "clauses", path, idx)
    raw_rhs = _require_list_field(item, "rhs", path, idx)
    clauses = (
        np.asarray(raw_clauses)
        if len(raw_clauses) > 0
        else np.empty((0, 3), dtype=np.int32)
    )
    rhs = np.asarray(raw_rhs) if len(raw_rhs) > 0 else np.empty((0,), dtype=np.int32)
    return XORSAT3Instance(
        instance_id=instance_id,
        n_vars=n_vars_val,
        clauses=clauses,
        rhs=rhs,
    )


def _serialize_maxcut_instance(inst: MaxCutInstance) -> dict[str, Any]:
    return {
        "instance_id": inst.instance_id,
        "n_vars": int(inst.n_vars),
        "edges": inst.edges.tolist(),
        "weights": inst.weights.tolist() if inst.weights is not None else None,
        "optimal_cut": inst.optimal_cut,
    }


def _deserialize_maxcut_instance(
    item: dict[str, Any], path: str | Path, idx: int
) -> MaxCutInstance:
    _require_keys(item, ("instance_id", "n_vars", "edges"), path, idx)
    instance_id = _require_str_field(item, "instance_id", path, idx)
    n_vars_val = _require_int_field(item, "n_vars", path, idx)
    raw_edges = _require_list_field(item, "edges", path, idx)
    edges = (
        np.asarray(raw_edges)
        if len(raw_edges) > 0
        else np.empty((0, 2), dtype=np.int32)
    )
    raw_weights = item.get("weights")
    if raw_weights is None:
        weights = None
    elif isinstance(raw_weights, list):
        weights = (
            np.asarray(raw_weights)
            if len(raw_weights) > 0
            else np.empty((0,), dtype=np.float32)
        )
    else:
        raise TypeError(
            f"Suite file {path} instances[{idx}].weights must be a list or null"
        )
    return MaxCutInstance(
        instance_id=instance_id,
        n_vars=n_vars_val,
        edges=edges,
        weights=weights,
        optimal_cut=item.get("optimal_cut"),
    )


def _serialize_graph_coloring_instance(
    inst: GraphColoringInstance,
) -> dict[str, Any]:
    return {
        "instance_id": inst.instance_id,
        "n_vars": int(inst.n_vars),
        "n_colors": int(inst.n_colors),
        "edges": inst.edges.tolist(),
    }


def _deserialize_graph_coloring_instance(
    item: dict[str, Any], path: str | Path, idx: int
) -> GraphColoringInstance:
    _require_keys(item, ("instance_id", "n_vars", "n_colors", "edges"), path, idx)
    instance_id = _require_str_field(item, "instance_id", path, idx)
    n_vars_val = _require_int_field(item, "n_vars", path, idx)
    n_colors_val = _require_int_field(item, "n_colors", path, idx)
    raw_edges = _require_list_field(item, "edges", path, idx)
    edges = (
        np.asarray(raw_edges)
        if len(raw_edges) > 0
        else np.empty((0, 2), dtype=np.int32)
    )
    return GraphColoringInstance(
        instance_id=instance_id,
        n_vars=n_vars_val,
        n_colors=n_colors_val,
        edges=edges,
    )


def _serialize_subgraph_iso_instance(inst: SubgraphIsoInstance) -> dict[str, Any]:
    return {
        "instance_id": inst.instance_id,
        "n_pattern": int(inst.n_pattern),
        "n_target": int(inst.n_target),
        "pattern_edges": inst.pattern_edges.tolist(),
        "target_edges": inst.target_edges.tolist(),
        "induced": bool(inst.induced),
    }


def _deserialize_subgraph_iso_instance(
    item: dict[str, Any], path: str | Path, idx: int
) -> SubgraphIsoInstance:
    _require_keys(
        item,
        (
            "instance_id",
            "n_pattern",
            "n_target",
            "pattern_edges",
            "target_edges",
            "induced",
        ),
        path,
        idx,
    )
    instance_id = _require_str_field(item, "instance_id", path, idx)
    n_pattern_val = _require_int_field(item, "n_pattern", path, idx)
    n_target_val = _require_int_field(item, "n_target", path, idx)
    pattern_edges = _require_edges_field(item, "pattern_edges", path, idx)
    target_edges = _require_edges_field(item, "target_edges", path, idx)
    induced_val = _require_bool_field(item, "induced", path, idx)
    return SubgraphIsoInstance(
        instance_id=instance_id,
        n_pattern=n_pattern_val,
        n_target=n_target_val,
        pattern_edges=pattern_edges,
        target_edges=target_edges,
        induced=induced_val,
    )


def _serialize_hamiltonian_path_instance(
    inst: HamiltonianPathInstance,
) -> dict[str, Any]:
    return {
        "instance_id": inst.instance_id,
        "n_vars": int(inst.n_vars),
        "edges": inst.edges.tolist(),
        "directed": bool(inst.directed),
        "cycle": bool(inst.cycle),
        "start": inst.start,
        "end": inst.end,
    }


def _deserialize_hamiltonian_path_instance(
    item: dict[str, Any], path: str | Path, idx: int
) -> HamiltonianPathInstance:
    _require_keys(
        item,
        ("instance_id", "n_vars", "edges", "directed", "cycle", "start", "end"),
        path,
        idx,
    )
    return HamiltonianPathInstance(
        instance_id=_require_str_field(item, "instance_id", path, idx),
        n_vars=_require_int_field(item, "n_vars", path, idx),
        edges=_require_edges_field(item, "edges", path, idx),
        directed=_require_bool_field(item, "directed", path, idx),
        cycle=_require_bool_field(item, "cycle", path, idx),
        start=_require_optional_int_field(item, "start", path, idx),
        end=_require_optional_int_field(item, "end", path, idx),
    )


_CodecEntry = tuple[
    type[ProblemInstance],
    Callable[[Any], dict[str, Any]],
    Callable[[dict[str, Any], str | Path, int], ProblemInstance],
]

_INSTANCE_CODECS: dict[str, _CodecEntry] = {
    "3sat": (SAT3Instance, _serialize_sat3_instance, _deserialize_sat3_instance),
    "3xorsat": (
        XORSAT3Instance,
        _serialize_xorsat3_instance,
        _deserialize_xorsat3_instance,
    ),
    "maxcut": (
        MaxCutInstance,
        _serialize_maxcut_instance,
        _deserialize_maxcut_instance,
    ),
    "graph_coloring": (
        GraphColoringInstance,
        _serialize_graph_coloring_instance,
        _deserialize_graph_coloring_instance,
    ),
    "subgraph_iso": (
        SubgraphIsoInstance,
        _serialize_subgraph_iso_instance,
        _deserialize_subgraph_iso_instance,
    ),
    "hamiltonian_path": (
        HamiltonianPathInstance,
        _serialize_hamiltonian_path_instance,
        _deserialize_hamiltonian_path_instance,
    ),
}


def save_suite(suite: BenchmarkSuite[Any], path: str | Path) -> Path:
    """Serialize a ``BenchmarkSuite`` for any built-in problem to JSON."""
    if not isinstance(suite, BenchmarkSuite):
        raise TypeError(f"Expected a BenchmarkSuite, got {type(suite).__name__}")
    codec = _INSTANCE_CODECS.get(suite.problem_name)
    if codec is None:
        raise ValueError(
            f"Unsupported suite problem_name {suite.problem_name!r}; "
            f"expected one of {sorted(_INSTANCE_CODECS)}"
        )
    expected_cls, serialize_fn, _ = codec
    serialized_instances: list[dict[str, Any]] = []
    for idx, inst in enumerate(suite.instances):
        if not isinstance(inst, expected_cls):
            raise TypeError(
                f"Expected instances[{idx}] to be {expected_cls.__name__}, "
                f"got {type(inst).__name__}"
            )
        serialized_instances.append(serialize_fn(inst))

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "name": suite.name,
        "problem_name": suite.problem_name,
        "metadata": to_jsonable(suite.metadata),
        "instances": serialized_instances,
    }
    out_path.write_text(
        json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return out_path


def load_suite(path: str | Path) -> BenchmarkSuite[Any]:
    """Load a ``BenchmarkSuite`` JSON file for any built-in problem."""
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

    raw_name = data["name"]
    if not isinstance(raw_name, str):
        raise TypeError(
            f"Suite file {path} 'name' must be a string, got {type(raw_name).__name__}"
        )
    raw_problem_name = data["problem_name"]
    if not isinstance(raw_problem_name, str):
        raise TypeError(
            f"Suite file {path} 'problem_name' must be a string, "
            f"got {type(raw_problem_name).__name__}"
        )
    problem_name = raw_problem_name
    codec = _INSTANCE_CODECS.get(problem_name)
    if codec is None:
        raise ValueError(
            f"Unsupported suite problem_name {problem_name!r} in {path}; "
            f"expected one of {sorted(_INSTANCE_CODECS)}"
        )
    _, _, deserialize_fn = codec

    raw_instances = data["instances"]
    if not isinstance(raw_instances, list):
        raise TypeError(
            f"Suite file {path} 'instances' must be a list, got {type(raw_instances).__name__}"
        )

    instances: list[ProblemInstance] = []
    for idx, item in enumerate(raw_instances):
        if not isinstance(item, dict):
            raise TypeError(
                f"Suite file {path} instances[{idx}] must be an object, got {type(item).__name__}"
            )
        instances.append(deserialize_fn(item, path, idx))

    metadata = data.get("metadata", {})
    if not isinstance(metadata, dict):
        raise TypeError(
            f"Suite file {path} metadata must be a JSON object, got {type(metadata).__name__}"
        )

    return BenchmarkSuite(
        name=raw_name,
        problem_name=problem_name,
        instances=tuple(instances),
        metadata=dict(metadata),
    )


def save_sat3_suite(suite: BenchmarkSuite[SAT3Instance], path: str | Path) -> Path:
    """Serialize a ``BenchmarkSuite[SAT3Instance]`` to JSON and return its Path."""
    if suite.problem_name != "3sat":
        raise ValueError(
            f"save_sat3_suite expects problem_name='3sat', got {suite.problem_name!r}"
        )
    return save_suite(suite, path)


def load_sat3_suite(path: str | Path) -> BenchmarkSuite[SAT3Instance]:
    """Load a ``BenchmarkSuite[SAT3Instance]`` from a JSON file."""
    suite = load_suite(path)
    if suite.problem_name != "3sat":
        raise ValueError(
            f"Expected problem_name='3sat' in {path}, got {suite.problem_name!r}"
        )
    return suite


__all__ = [
    "load_report_dict",
    "load_sat3_suite",
    "load_suite",
    "save_report",
    "save_sat3_suite",
    "save_suite",
    "to_jsonable",
]
