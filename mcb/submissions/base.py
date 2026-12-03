"""Submission compiler abstract base class, function adapter, and symbol loader."""

from __future__ import annotations

import hashlib
import importlib
import importlib.util
import sys
from abc import ABC, abstractmethod
from collections.abc import Callable
from pathlib import Path
from typing import Any

from mcb.types import MolecularSystem


class CRNCompiler[InstanceT, ReadoutSpecT](ABC):
    """Abstract base class for a submission compiling a problem instance into a CRN.

    Submission contract notes for subclasses:
    - ``name`` must be a non-empty string identifying the submission in reports.
    - :meth:`compile` must return a :class:`mcb.types.MolecularSystem` containing:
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
    def compile(self, instance: InstanceT) -> MolecularSystem[ReadoutSpecT]:
        """Compile a problem instance into a :class:`mcb.types.MolecularSystem`."""


class FunctionCompiler[InstanceT, ReadoutSpecT](CRNCompiler[InstanceT, ReadoutSpecT]):
    """Adapter wrapping a callable ``(instance) -> MolecularSystem`` as a CRNCompiler."""

    def __init__(
        self,
        fn: Callable[[InstanceT], MolecularSystem[ReadoutSpecT]],
        name: str | None = None,
    ) -> None:
        if not callable(fn):
            raise TypeError(
                f"Expected a callable compiler function, got {type(fn).__name__}"
            )
        resolved_name = (
            str(name)
            if name is not None
            else getattr(fn, "__name__", type(fn).__name__)
        )
        if not resolved_name.strip():
            raise ValueError(
                f"FunctionCompiler name must be a non-empty string, got {resolved_name!r}"
            )
        self.fn = fn
        self.name: str = resolved_name

    def compile(self, instance: InstanceT) -> MolecularSystem[ReadoutSpecT]:
        """Invoke the wrapped callable to compile the instance."""
        return self.fn(instance)

    def __repr__(self) -> str:
        return f"FunctionCompiler(name={self.name!r}, fn={self.fn!r})"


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


def load_compiler(spec: str) -> CRNCompiler[Any, Any]:
    """Load a CRNCompiler subclass, instance, or callable from a symbol spec."""
    obj = load_symbol(spec)
    if isinstance(obj, type):
        obj = obj()
    if isinstance(obj, CRNCompiler):
        compiler_name = getattr(obj, "name", None)
        if not isinstance(compiler_name, str) or not compiler_name.strip():
            raise ValueError(
                f"CRNCompiler {spec!r} ({type(obj).__name__}) must define a "
                f"non-empty string 'name', got {compiler_name!r}"
            )
        return obj
    if callable(obj):
        return FunctionCompiler(
            obj,
            name=getattr(obj, "__name__", type(obj).__name__),
        )
    raise TypeError(
        f"Loaded object {spec!r} ({type(obj).__name__}) must subclass "
        "CRNCompiler or be callable"
    )


__all__ = [
    "CRNCompiler",
    "FunctionCompiler",
    "load_compiler",
    "load_symbol",
]
