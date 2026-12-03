"""Submission abstract base class, network/function adapters, and symbol loader."""

from __future__ import annotations

import hashlib
import importlib
import importlib.util
import sys
from abc import ABC, abstractmethod
from collections.abc import Callable
from pathlib import Path
from typing import Any

import stochastix as stx

from mcb.problems.base import ReadoutSpec
from mcb.types import MolecularSystem


class Submission[InstanceT, ReadoutSpecT](ABC):
    """Abstract base class for a submission mapping a problem instance to a CRN.

    Submission contract notes for subclasses:
    - ``name`` must be a non-empty string identifying the submission in reports.
    - :meth:`build` must return a :class:`mcb.types.MolecularSystem` containing:
      - ``network``: a non-empty ``stochastix.ReactionNetwork`` with finite
        positive ``volume``.
      - ``x0``: initial species state (``dict[str, float]`` matching
        ``network.species`` or 1D array of length ``network.n_species``),
        finite and non-negative. Reactant-consuming reactions must evaluate to
        zero propensity when all counts are zero.
      - ``readout``: a :class:`mcb.problems.base.ReadoutSpec` subclass valid
        for the target :class:`mcb.problems.base.Problem` and ``network``.
      - ``metadata``: optional dict (defaults to empty).
    """

    name: str

    @abstractmethod
    def build(self, instance: InstanceT) -> MolecularSystem[ReadoutSpecT]:
        """Build a :class:`mcb.types.MolecularSystem` for a problem instance."""


class NetworkSubmission[InstanceT, ReadoutSpecT](Submission[InstanceT, ReadoutSpecT]):
    """Submission wrapping a fixed (e.g., trained) ReactionNetwork across instances."""

    def __init__(
        self,
        network: stx.ReactionNetwork,
        readout: ReadoutSpecT,
        x0: Callable[[InstanceT], Any] | Any,
        *,
        name: str,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        if not isinstance(name, str) or not name.strip():
            raise ValueError(
                f"NetworkSubmission name must be a non-empty string, got {name!r}"
            )
        if not isinstance(network, stx.ReactionNetwork):
            raise TypeError(
                "NetworkSubmission network must be a stochastix.ReactionNetwork, "
                f"got {type(network).__name__}"
            )
        if not isinstance(readout, ReadoutSpec):
            raise TypeError(
                "NetworkSubmission readout must subclass ReadoutSpec, "
                f"got {type(readout).__name__}"
            )
        if x0 is None:
            raise ValueError("NetworkSubmission x0 must not be None")
        if metadata is not None and not isinstance(metadata, dict):
            raise TypeError(
                "NetworkSubmission metadata must be a dict or None, "
                f"got {type(metadata).__name__}"
            )

        self.network = network
        self.readout = readout
        self.x0 = x0
        self.name: str = name
        self.metadata: dict[str, Any] = dict(metadata) if metadata is not None else {}

    def build(self, instance: InstanceT) -> MolecularSystem[ReadoutSpecT]:
        """Return a MolecularSystem pairing the fixed network with encoded x0."""
        resolved_x0 = self.x0(instance) if callable(self.x0) else self.x0
        if isinstance(resolved_x0, dict):
            resolved_x0 = dict(resolved_x0)
        return MolecularSystem(
            network=self.network,
            x0=resolved_x0,
            readout=self.readout,
            metadata=dict(self.metadata),
        )

    def __repr__(self) -> str:
        return (
            f"NetworkSubmission(name={self.name!r}, "
            f"n_species={self.network.n_species}, n_reactions={self.network.n_reactions})"
        )


class FunctionSubmission[InstanceT, ReadoutSpecT](Submission[InstanceT, ReadoutSpecT]):
    """Adapter wrapping a callable ``(instance) -> MolecularSystem`` as a Submission."""

    def __init__(
        self,
        fn: Callable[[InstanceT], MolecularSystem[ReadoutSpecT]],
        name: str | None = None,
    ) -> None:
        if not callable(fn):
            raise TypeError(
                f"Expected a callable submission function, got {type(fn).__name__}"
            )
        resolved_name = (
            name if name is not None else getattr(fn, "__name__", type(fn).__name__)
        )
        if not isinstance(resolved_name, str) or not resolved_name.strip():
            raise ValueError(
                f"FunctionSubmission name must be a non-empty string, got {resolved_name!r}"
            )
        self.fn = fn
        self.name: str = resolved_name

    def build(self, instance: InstanceT) -> MolecularSystem[ReadoutSpecT]:
        """Invoke the wrapped callable to build the MolecularSystem."""
        return self.fn(instance)

    def __repr__(self) -> str:
        return f"FunctionSubmission(name={self.name!r}, fn={self.fn!r})"


def load_symbol(spec: str) -> Any:
    """Load a Python symbol from ``'module:attr'`` or ``'path/to/file.py:attr'``."""
    if ":" not in spec:
        raise ValueError(
            f"Invalid symbol spec {spec!r}: expected 'module:attr' or 'path.py:attr'"
        )
    module_or_path, attr_name = spec.rsplit(":", 1)
    if not module_or_path or not attr_name:
        raise ValueError(
            f"Invalid symbol spec {spec!r}: both module/path and attribute must be non-empty"
        )

    path = Path(module_or_path)
    if module_or_path.endswith(".py") or path.is_file():
        if not path.is_file():
            raise FileNotFoundError(f"Module file not found: {path}")
        resolved = path.resolve()
        digest = hashlib.sha256(str(resolved).encode("utf-8")).hexdigest()[:16]
        mod_name = f"_mcb_dynamic_{path.stem}_{digest}"
        if mod_name in sys.modules:
            module = sys.modules[mod_name]
        else:
            mod_spec = importlib.util.spec_from_file_location(mod_name, resolved)
            if mod_spec is None or mod_spec.loader is None:
                raise ImportError(f"Could not create module spec for {resolved}")
            module = importlib.util.module_from_spec(mod_spec)
            # Register before exec_module for dataclasses / equinox.Module annotations.
            sys.modules[mod_name] = module
            try:
                mod_spec.loader.exec_module(module)
            except Exception:
                sys.modules.pop(mod_name, None)
                raise
    else:
        module = importlib.import_module(module_or_path)

    return getattr(module, attr_name)


def load_submission(spec: str) -> Submission[Any, Any]:
    """Load a Submission subclass, instance, or callable from a symbol spec."""
    obj = load_symbol(spec)
    if isinstance(obj, type):
        obj = obj()
    if isinstance(obj, Submission):
        submission_name = getattr(obj, "name", None)
        if not isinstance(submission_name, str) or not submission_name.strip():
            raise ValueError(
                f"Submission {spec!r} ({type(obj).__name__}) must define a "
                f"non-empty string 'name', got {submission_name!r}"
            )
        return obj
    if callable(obj):
        return FunctionSubmission(
            obj,
            name=getattr(obj, "__name__", type(obj).__name__),
        )
    raise TypeError(
        f"Loaded object {spec!r} ({type(obj).__name__}) must subclass "
        "Submission or be callable"
    )


__all__ = [
    "FunctionSubmission",
    "NetworkSubmission",
    "Submission",
    "load_submission",
    "load_symbol",
]
