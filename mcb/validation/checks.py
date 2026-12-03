"""Validation checks and state canonicalization for compiled CRN systems."""

from __future__ import annotations

import math
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import stochastix as stx

from mcb.problems.base import Problem, ProblemInstance, ReadoutSpec
from mcb.types import MolecularSystem, ValidationConfig


class ValidationError(ValueError):
    """Raised when a compiled MolecularSystem fails structural or sanity checks."""


def canonicalize_x0(x0: Any, species: tuple[str, ...]) -> jax.Array:
    """Convert an initial state specification into a 1D JAX array of shape ``(len(species),)``.

    Handles dict key validation (missing and extra unknown species) and converts
    ``numpy.ndarray`` inputs to ``jax.Array`` before delegating to
    ``stochastix.pytree_to_state`` (working around the stochastix 0.3.1 ndarray bug).
    """
    if isinstance(x0, dict):
        species_set = set(species)
        missing = [s for s in species if s not in x0]
        extra = sorted((k for k in x0 if k not in species_set), key=str)
        if missing or extra:
            parts: list[str] = []
            if missing:
                parts.append(f"missing species {missing!r}")
            if extra:
                parts.append(f"unknown species {extra!r}")
            raise ValidationError(
                f"Initial state dict keys do not match network species: {', '.join(parts)}"
            )
        for s in species:
            val = x0[s]
            if isinstance(val, (bool, complex, np.bool_, np.complexfloating)):
                raise ValidationError(
                    f"Initial state x0[{s!r}] must be real-valued, got {type(val).__name__}"
                )
    elif isinstance(x0, (np.ndarray, jax.Array)):
        raw_arr = np.asarray(x0)
        if np.issubdtype(raw_arr.dtype, np.bool_) or np.issubdtype(
            raw_arr.dtype, np.complexfloating
        ):
            raise ValidationError(
                f"Initial state x0 must be real-valued, got {raw_arr.dtype}"
            )
    else:
        try:
            raw_arr = np.asarray(x0)
        except (TypeError, ValueError):
            raw_arr = None
        if raw_arr is not None and (
            np.issubdtype(raw_arr.dtype, np.bool_)
            or np.issubdtype(raw_arr.dtype, np.complexfloating)
        ):
            raise ValidationError(
                f"Initial state x0 must be real-valued, got {raw_arr.dtype}"
            )

    try:
        x0_conv = jnp.asarray(x0) if isinstance(x0, np.ndarray) else x0
        x0_arr = stx.pytree_to_state(x0_conv, species)
        x0_arr = jnp.asarray(x0_arr)
    except (ValueError, TypeError) as exc:
        raise ValidationError(f"Invalid initial state x0: {exc}") from exc

    expected_shape = (len(species),)
    if x0_arr.shape != expected_shape:
        raise ValidationError(
            f"Initial state x0 must have shape {expected_shape}, got {x0_arr.shape}"
        )
    return x0_arr


_DEFAULT_VALIDATION_CONFIG = ValidationConfig()


def validate_system(
    system: MolecularSystem[Any],
    problem: Problem[Any, Any, Any],
    instance: ProblemInstance,
    config: ValidationConfig = _DEFAULT_VALIDATION_CONFIG,
) -> jax.Array:
    """Validate a compiled MolecularSystem against problem rules and resource budgets.

    Returns the canonicalized initial state array of shape ``(n_species,)``.
    Raises ``ValidationError`` if any check fails.
    """
    if not isinstance(problem, Problem):
        raise TypeError(f"Expected a Problem subclass, got {type(problem).__name__}")
    if not isinstance(instance, ProblemInstance):
        raise TypeError(
            f"Expected a ProblemInstance subclass, got {type(instance).__name__}"
        )
    if not isinstance(config, ValidationConfig):
        raise TypeError(
            f"Expected a ValidationConfig instance, got {type(config).__name__}"
        )
    if not isinstance(system, MolecularSystem):
        raise ValidationError(f"Expected MolecularSystem, got {type(system).__name__}")
    if not isinstance(system.readout, ReadoutSpec):
        raise ValidationError(
            f"Expected system.readout to subclass ReadoutSpec, got {type(system.readout).__name__}"
        )
    network = system.network
    if not isinstance(network, stx.ReactionNetwork):
        raise ValidationError(
            f"Expected system.network to be a stochastix.ReactionNetwork, got {type(network).__name__}"
        )
    if network.n_reactions <= 0:
        raise ValidationError(
            f"Network must have at least 1 reaction, got {network.n_reactions}"
        )
    if network.n_species <= 0:
        raise ValidationError(
            f"Network must have at least 1 species, got {network.n_species}"
        )
    try:
        volume = float(network.volume)
    except (TypeError, ValueError) as exc:
        raise ValidationError(
            f"Invalid network volume {network.volume!r}: {exc}"
        ) from exc
    if not (math.isfinite(volume) and volume > 0):
        raise ValidationError(
            f"Network volume must be finite and > 0, got {network.volume!r}"
        )

    x0_arr = canonicalize_x0(system.x0, network.species)
    if not bool(jnp.all(jnp.isfinite(x0_arr))):
        raise ValidationError("Initial state x0 contains non-finite values")
    if not bool(jnp.all(x0_arr >= 0)):
        raise ValidationError("Initial state x0 contains negative values")
    if config.require_integer_x0 and not bool(jnp.all(x0_arr == jnp.floor(x0_arr))):
        raise ValidationError(
            "Initial state x0 must contain integer molecule counts (require_integer_x0=True)"
        )

    try:
        problem.validate_readout(system.readout, network, instance)
    except ValidationError:
        raise
    except (ValueError, TypeError) as exc:
        raise ValidationError(f"Readout validation failed: {exc}") from exc

    if not config.allow_custom_kinetics:
        for idx, reaction in enumerate(network.reactions):
            if not isinstance(reaction.kinetics, stx.kinetics.MassAction):
                raise ValidationError(
                    f"Reaction {idx} uses non-MassAction kinetics "
                    f"{type(reaction.kinetics).__name__} (allow_custom_kinetics=False)"
                )

    reactant_orders = np.asarray(network.reactant_matrix).sum(axis=0)

    if config.check_propensity_sanity:
        try:
            props_x0 = np.asarray(network.propensity_fn(x0_arr, t=0.0))
            props_zero = np.asarray(
                network.propensity_fn(jnp.zeros_like(x0_arr), t=0.0)
            )
        except Exception as exc:
            raise ValidationError(
                f"Propensity evaluation failed during validation: {exc}"
            ) from exc

        expected_prop_shape = (network.n_reactions,)
        if props_x0.shape != expected_prop_shape:
            raise ValidationError(
                f"propensity_fn(x0) returned shape {props_x0.shape}, "
                f"expected {expected_prop_shape}"
            )
        if props_zero.shape != expected_prop_shape:
            raise ValidationError(
                f"propensity_fn(0) returned shape {props_zero.shape}, "
                f"expected {expected_prop_shape}"
            )
        if not np.all(np.isfinite(props_x0)) or not np.all(props_x0 >= 0):
            raise ValidationError(
                "propensity_fn(x0) returned non-finite or negative propensities"
            )
        if not np.all(np.isfinite(props_zero)) or not np.all(props_zero >= 0):
            raise ValidationError(
                "propensity_fn(0) returned non-finite or negative propensities"
            )

        for j in range(network.n_reactions):
            if reactant_orders[j] > 0 and float(props_zero[j]) != 0.0:
                raise ValidationError(
                    f"Reaction {j} has reactant order {reactant_orders[j]} > 0 "
                    f"but non-zero propensity {float(props_zero[j])} at x=0"
                )

    if config.max_species is not None and network.n_species > config.max_species:
        raise ValidationError(
            f"Network species count {network.n_species} exceeds max_species={config.max_species}"
        )
    if config.max_reactions is not None and network.n_reactions > config.max_reactions:
        raise ValidationError(
            f"Network reaction count {network.n_reactions} exceeds max_reactions={config.max_reactions}"
        )
    total_molecules = float(jnp.sum(x0_arr))
    if (
        config.max_total_molecules is not None
        and total_molecules > config.max_total_molecules
    ):
        raise ValidationError(
            f"Total initial molecules {total_molecules} exceeds "
            f"max_total_molecules={config.max_total_molecules}"
        )
    max_order = int(np.max(reactant_orders))
    if config.max_reaction_order is not None and max_order > config.max_reaction_order:
        raise ValidationError(
            f"Max reaction order {max_order} exceeds "
            f"max_reaction_order={config.max_reaction_order}"
        )

    return x0_arr


__all__ = [
    "ValidationError",
    "canonicalize_x0",
    "validate_system",
]
