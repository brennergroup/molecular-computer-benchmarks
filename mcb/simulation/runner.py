"""Exact stochastic simulation runner built on stochastix DirectMethod."""

from __future__ import annotations

import time

import equinox as eqx
import jax
import jax.numpy as jnp
import stochastix as stx

from mcb.types import SimConfig, SimStats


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

    return stx.SimulationResults(
        x=x,
        t=t,
        propensities=propensities,
        reactions=reactions,
        time_overflow=time_overflow,
        species=first.species,
    )


def simulate_system(
    network: stx.ReactionNetwork,
    x0_arr: jax.Array,
    config: SimConfig,
    *,
    requires_trajectory: bool = False,
    key: jax.Array | None = None,
) -> tuple[stx.SimulationResults, SimStats]:
    """Simulate a validated ReactionNetwork using stochastix DirectMethod.

    Args:
        network: Validated stochastix reaction network.
        x0_arr: Canonical 1D initial state array of shape ``(n_species,)``.
        config: Simulation configuration.
        requires_trajectory: Whether the downstream decoder needs full trajectories.
        key: Optional JAX PRNG key; defaults to ``jax.random.PRNGKey(config.sim_seed)``.

    Returns:
        Tuple of batched ``stx.SimulationResults`` and summary ``SimStats``.
    """
    save_traj = config.save_trajectory or requires_trajectory
    solver = stx.DirectMethod()
    base_key = jax.random.PRNGKey(config.sim_seed) if key is None else key
    all_keys = jax.random.split(base_key, config.n_replicates)

    def _run_one(
        k: jax.Array, net: stx.ReactionNetwork, x0: jax.Array
    ) -> stx.SimulationResults:
        if not save_traj:
            return stx.faststochsimsolve(
                k,
                net,
                x0,
                T=config.T,
                max_steps=config.max_steps,
                solver=solver,
                save_propensities=config.save_propensities,
            )
        return stx.stochsimsolve(
            k,
            net,
            x0,
            T=config.T,
            max_steps=config.max_steps,
            solver=solver,
            save_trajectory=True,
            save_propensities=config.save_propensities,
        )

    _vmapped = eqx.filter_vmap(_run_one, in_axes=(0, None, None))

    # Define JIT runner locally so XLA caches do not accumulate across instances
    # whose static ReactionNetwork matrices differ.
    @eqx.filter_jit
    def _run_batch(
        keys: jax.Array, net: stx.ReactionNetwork, x0: jax.Array
    ) -> stx.SimulationResults:
        return _vmapped(keys, net, x0)

    batch_size = config.replicate_batch_size
    if batch_size is None or batch_size >= config.n_replicates:
        batch_size = config.n_replicates

    t_start = time.perf_counter()
    chunks = [
        _run_batch(
            all_keys[start : min(start + batch_size, config.n_replicates)],
            network,
            x0_arr,
        )
        for start in range(0, config.n_replicates, batch_size)
    ]
    results = _concat_sim_results(chunks)
    jax.block_until_ready(
        (
            results.x,
            results.t,
            results.time_overflow,
            results.reactions,
            results.propensities,
        )
    )
    wall_time_s = time.perf_counter() - t_start

    mean_steps = (
        float(jnp.mean(jnp.sum(results.reactions >= 0, axis=-1)))
        if results.reactions is not None
        else None
    )

    stats = SimStats(
        n_species=network.n_species,
        n_reactions=network.n_reactions,
        total_initial_molecules=float(jnp.sum(x0_arr)),
        n_replicates=config.n_replicates,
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
