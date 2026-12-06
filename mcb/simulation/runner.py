"""Exact stochastic simulation runner built on stochastix DirectMethod."""

from __future__ import annotations

import time
from typing import Any, overload

import equinox as eqx
import jax
import jax.numpy as jnp
import stochastix as stx

from mcb.types import MolecularSystem, SimConfig, SimStats
from mcb.validation.checks import canonicalize_x0

_DEFAULT_SIM_CONFIG = SimConfig()


def _concat_sim_results(chunks: list[stx.SimulationResults]) -> stx.SimulationResults:
    """Concatenate batched SimulationResults chunks along the replicate axis."""
    if not chunks:
        raise ValueError("chunks must not be empty")
    if len(chunks) == 1:
        return chunks[0]

    first = chunks[0]
    x = jnp.concatenate([chunk.x for chunk in chunks], axis=0)
    t = jnp.concatenate([chunk.t for chunk in chunks], axis=0)
    time_overflow = jnp.concatenate([chunk.time_overflow for chunk in chunks], axis=0)
    propensities = (
        jnp.concatenate([chunk.propensities for chunk in chunks], axis=0)
        if first.propensities is not None
        else None
    )
    reactions = (
        jnp.concatenate([chunk.reactions for chunk in chunks], axis=0)
        if first.reactions is not None
        else None
    )
    reaction_weights = (
        jnp.concatenate([chunk.reaction_weights for chunk in chunks], axis=0)
        if first.reaction_weights is not None
        else None
    )

    return stx.SimulationResults(
        x=x,
        t=t,
        propensities=propensities,
        reactions=reactions,
        time_overflow=time_overflow,
        species=first.species,
        reaction_weights=reaction_weights,
    )


@overload
def simulate_system(
    network: MolecularSystem[Any],
    config: SimConfig = ...,
    /,
    *,
    requires_trajectory: bool = False,
    key: jax.Array | None = None,
) -> tuple[stx.SimulationResults, SimStats]: ...


@overload
def simulate_system(
    network: MolecularSystem[Any],
    /,
    *,
    config: SimConfig = ...,
    requires_trajectory: bool = False,
    key: jax.Array | None = None,
) -> tuple[stx.SimulationResults, SimStats]: ...


@overload
def simulate_system(
    network: stx.ReactionNetwork,
    x0_arr: jax.Array,
    config: SimConfig = ...,
    *,
    requires_trajectory: bool = False,
    key: jax.Array | None = None,
) -> tuple[stx.SimulationResults, SimStats]: ...


def simulate_system(
    network: MolecularSystem[Any] | stx.ReactionNetwork,
    x0_arr: jax.Array | SimConfig | None = None,
    config: SimConfig | None = None,
    *,
    requires_trajectory: bool = False,
    key: jax.Array | None = None,
) -> tuple[stx.SimulationResults, SimStats]:
    """Simulate a validated MolecularSystem or ReactionNetwork via DirectMethod.

    Supports both ``simulate_system(system, config=...)`` (accepting a
    :class:`mcb.types.MolecularSystem` directly) and
    ``simulate_system(network, x0_arr, config)``.

    Args:
        network: Either a :class:`mcb.types.MolecularSystem` or a validated
            ``stochastix.ReactionNetwork``.
        x0_arr: When ``network`` is a ``ReactionNetwork``, canonical 1D initial
            state array of shape ``(n_species,)``. When ``network`` is a
            ``MolecularSystem``, an optional positional :class:`SimConfig`.
        config: Simulation configuration (defaults to ``SimConfig()``).
        requires_trajectory: Whether the downstream decoder needs full trajectories.
        key: Optional JAX PRNG key; defaults to ``jax.random.PRNGKey(config.sim_seed)``.

    Returns:
        Tuple of batched ``stx.SimulationResults`` and summary ``SimStats``.
    """
    if not isinstance(requires_trajectory, bool):
        raise TypeError(
            f"requires_trajectory must be a bool, got {type(requires_trajectory).__name__}"
        )
    if key is not None and not isinstance(key, jax.Array):
        raise TypeError(
            f"key must be a JAX PRNG key array or None, got {type(key).__name__}"
        )

    if isinstance(network, MolecularSystem):
        if x0_arr is not None and config is not None:
            raise TypeError(
                "Pass SimConfig either positionally or via 'config=', not both, "
                "when simulating a MolecularSystem"
            )
        resolved_config = (
            x0_arr
            if x0_arr is not None
            else (config if config is not None else _DEFAULT_SIM_CONFIG)
        )
        if not isinstance(resolved_config, SimConfig):
            raise TypeError(
                f"Expected a SimConfig, got {type(resolved_config).__name__}"
            )
        net = network.network
        if not isinstance(net, stx.ReactionNetwork):
            raise TypeError(
                f"Expected system.network to be a stochastix.ReactionNetwork, "
                f"got {type(net).__name__}"
            )
        resolved_x0 = canonicalize_x0(network.x0, net.species)
    else:
        if not isinstance(network, stx.ReactionNetwork):
            raise TypeError(
                "Expected a MolecularSystem or stochastix.ReactionNetwork, "
                f"got {type(network).__name__}"
            )
        if x0_arr is None:
            raise TypeError(
                "x0_arr is required when passing a ReactionNetwork directly"
            )
        if isinstance(x0_arr, SimConfig):
            raise TypeError(
                "x0_arr is required when passing a ReactionNetwork directly (got SimConfig)"
            )
        resolved_config = config if config is not None else _DEFAULT_SIM_CONFIG
        if not isinstance(resolved_config, SimConfig):
            raise TypeError(
                f"Expected a SimConfig, got {type(resolved_config).__name__}"
            )
        net = network
        resolved_x0 = canonicalize_x0(x0_arr, net.species)

    save_traj = resolved_config.save_trajectory or requires_trajectory
    solver = stx.DirectMethod()
    base_key = jax.random.PRNGKey(resolved_config.sim_seed) if key is None else key
    all_keys = jax.random.split(base_key, resolved_config.n_replicates)

    def _run_one(
        k: jax.Array, rxn_net: stx.ReactionNetwork, x0: jax.Array
    ) -> stx.SimulationResults:
        if not save_traj:
            return stx.faststochsimsolve(
                k,
                rxn_net,
                x0,
                T=resolved_config.T,
                max_steps=resolved_config.max_steps,
                solver=solver,
                save_propensities=resolved_config.save_propensities,
            )
        return stx.stochsimsolve(
            k,
            rxn_net,
            x0,
            T=resolved_config.T,
            max_steps=resolved_config.max_steps,
            solver=solver,
            save_trajectory=True,
            save_propensities=resolved_config.save_propensities,
        )

    _vmapped = eqx.filter_vmap(_run_one, in_axes=(0, None, None))

    # Define JIT runner locally so XLA caches do not accumulate across instances
    # whose static ReactionNetwork matrices differ.
    @eqx.filter_jit
    def _run_batch(
        keys: jax.Array, rxn_net: stx.ReactionNetwork, x0: jax.Array
    ) -> stx.SimulationResults:
        return _vmapped(keys, rxn_net, x0)

    batch_size = resolved_config.replicate_batch_size
    if batch_size is None or batch_size >= resolved_config.n_replicates:
        batch_size = resolved_config.n_replicates

    t_start = time.perf_counter()
    chunks = [
        _run_batch(
            all_keys[start : min(start + batch_size, resolved_config.n_replicates)],
            net,
            resolved_x0,
        )
        for start in range(0, resolved_config.n_replicates, batch_size)
    ]
    results = _concat_sim_results(chunks)
    jax.block_until_ready(
        (
            results.x,
            results.t,
            results.time_overflow,
            results.reactions,
            results.propensities,
            results.reaction_weights,
        )
    )
    wall_time_s = time.perf_counter() - t_start

    mean_steps = (
        float(jnp.mean(jnp.sum(results.reactions >= 0, axis=-1)))
        if results.reactions is not None
        else None
    )

    stats = SimStats(
        n_species=net.n_species,
        n_reactions=net.n_reactions,
        total_initial_molecules=float(jnp.sum(resolved_x0)),
        n_replicates=resolved_config.n_replicates,
        overflow_rate=float(jnp.mean(results.time_overflow)),
        mean_final_time=float(jnp.mean(results.t[:, -1])),
        mean_steps=mean_steps,
        wall_time_s=wall_time_s,
    )
    return results, stats


__all__ = [
    "_concat_sim_results",
    "simulate_system",
]
