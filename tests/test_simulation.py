"""Tests for DirectMethod simulation runner, shapes, edge cases, and determinism."""

from __future__ import annotations

import equinox as eqx
import jax
import numpy as np
import stochastix as stx

from mcb.problems.sat3 import SAT3Instance, SAT3Problem
from mcb.simulation.runner import _concat_sim_results, simulate_system
from mcb.types import SimConfig
from mcb.validation.checks import validate_system
from tests.fixtures_submissions import (
    DeadNetworkSATCompiler,
    ToyCustomKineticsSATCompiler,
    ToyMassActionSATCompiler,
    make_simple_binary_network,
)


class TestSimulationDispatchAndShapes:
    """Tests for faststochsimsolve vs stochsimsolve dispatch and exact batched shapes."""

    def test_fast_vs_trajectory_dispatch_and_shapes(
        self,
        sat3_problem: SAT3Problem,
        small_sat3_instance: SAT3Instance,
        toy_mass_action_compiler: ToyMassActionSATCompiler,
    ) -> None:
        system = toy_mass_action_compiler.build(small_sat3_instance)
        x0_arr = validate_system(system, sat3_problem, small_sat3_instance)
        n_rep = 6
        n_sp = system.network.n_species
        max_steps = 40

        # Fast path (save_trajectory=False, requires_trajectory=False)
        fast_cfg = SimConfig(T=5.0, max_steps=max_steps, n_replicates=n_rep, sim_seed=1)
        res_fast, stats_fast = simulate_system(system.network, x0_arr, fast_cfg)
        # MolecularSystem dispatch matches ReactionNetwork + x0_arr bit-for-bit
        res_sys_pos, stats_sys_pos = simulate_system(system, fast_cfg)
        res_sys_kw, _ = simulate_system(system, config=fast_cfg)
        assert np.array_equal(np.asarray(res_sys_pos.x), np.asarray(res_fast.x))
        assert np.array_equal(np.asarray(res_sys_kw.x), np.asarray(res_fast.x))
        assert stats_sys_pos.n_species == stats_fast.n_species
        assert res_fast.x.shape == (n_rep, 2, n_sp)
        assert res_fast.t.shape == (n_rep, 2)
        assert res_fast.reactions is None
        assert res_fast.time_overflow.shape == (n_rep,)
        assert res_fast.species == system.network.species
        assert stats_fast.mean_steps is None
        assert stats_fast.n_replicates == n_rep

        # Trajectory path via requires_trajectory=True
        res_traj, stats_traj = simulate_system(
            system.network, x0_arr, fast_cfg, requires_trajectory=True
        )
        assert res_traj.x.shape == (n_rep, max_steps + 1, n_sp)
        assert res_traj.t.shape == (n_rep, max_steps + 1)
        assert res_traj.reactions is not None
        assert res_traj.reactions.shape == (n_rep, max_steps)
        assert res_traj.time_overflow.shape == (n_rep,)
        assert res_traj.species == system.network.species
        assert stats_traj.mean_steps is not None
        assert stats_traj.mean_steps >= 0.0


class TestSimulationEdgeCases:
    """Tests for absorbing states, time_overflow, and dead networks."""

    def test_absorbing_state_finishes_before_horizon_without_overflow(self) -> None:
        net, _ = make_simple_binary_network(n_vars=3, k_true=50.0, k_false=0.0)
        x0 = dict.fromkeys(net.species, 0.0)
        for i in range(1, 4):
            x0[f"x{i}_F"] = 5.0
        x0_arr = stx.pytree_to_state(x0, net.species)
        cfg = SimConfig(T=10.0, max_steps=500, n_replicates=8, sim_seed=3)

        results, stats = simulate_system(net, x0_arr, cfg, requires_trajectory=True)
        assert not np.any(np.asarray(results.time_overflow))
        assert stats.overflow_rate == 0.0
        t_arr = np.asarray(results.t)
        assert np.all(t_arr[:, -1] > 0.0)
        assert np.all(t_arr[:, -1] < cfg.T)
        # All 15 x{i}_F molecules convert to x{i}_T -> exactly 15 steps per replicate
        assert stats.mean_steps == 15.0

    def test_time_overflow_when_max_steps_small(
        self,
        sat3_problem: SAT3Problem,
        small_sat3_instance: SAT3Instance,
        toy_mass_action_compiler: ToyMassActionSATCompiler,
    ) -> None:
        system = toy_mass_action_compiler.build(small_sat3_instance)
        x0_arr = validate_system(system, sat3_problem, small_sat3_instance)
        cfg = SimConfig(T=100.0, max_steps=2, n_replicates=8, sim_seed=4)

        results, stats = simulate_system(system.network, x0_arr, cfg)
        assert np.all(np.asarray(results.time_overflow))
        assert stats.overflow_rate == 1.0

    def test_dead_network_zero_final_time(
        self,
        sat3_problem: SAT3Problem,
        small_sat3_instance: SAT3Instance,
        dead_network_compiler: DeadNetworkSATCompiler,
    ) -> None:
        system = dead_network_compiler.build(small_sat3_instance)
        x0_arr = validate_system(system, sat3_problem, small_sat3_instance)
        cfg = SimConfig(T=10.0, max_steps=50, n_replicates=5, sim_seed=0)

        res_fast, stats_fast = simulate_system(system.network, x0_arr, cfg)
        assert np.all(np.asarray(res_fast.t)[:, -1] == 0.0)
        assert not np.any(np.asarray(res_fast.time_overflow))
        assert stats_fast.mean_final_time == 0.0
        assert np.allclose(
            np.asarray(res_fast.x)[:, -1, :],
            np.broadcast_to(np.asarray(x0_arr), (5, system.network.n_species)),
        )

        res_traj, stats_traj = simulate_system(
            system.network, x0_arr, cfg, requires_trajectory=True
        )
        assert np.all(np.asarray(res_traj.t)[:, -1] == 0.0)
        assert stats_traj.mean_steps == 0.0


class TestSimulationDeterminismAndChunking:
    """Tests for seed determinism, bit-for-bit replicate chunking, and custom kinetics JIT."""

    def test_determinism_from_sim_seed(
        self,
        sat3_problem: SAT3Problem,
        small_sat3_instance: SAT3Instance,
        toy_mass_action_compiler: ToyMassActionSATCompiler,
    ) -> None:
        system = toy_mass_action_compiler.build(small_sat3_instance)
        x0_arr = validate_system(system, sat3_problem, small_sat3_instance)

        cfg_a = SimConfig(T=2.0, max_steps=200, n_replicates=6, sim_seed=17)
        cfg_b = SimConfig(T=2.0, max_steps=200, n_replicates=6, sim_seed=17)
        cfg_c = SimConfig(T=2.0, max_steps=200, n_replicates=6, sim_seed=18)

        res_a, _ = simulate_system(system.network, x0_arr, cfg_a)
        res_b, _ = simulate_system(system.network, x0_arr, cfg_b)
        res_c, _ = simulate_system(system.network, x0_arr, cfg_c)

        assert np.array_equal(np.asarray(res_a.x), np.asarray(res_b.x))
        assert np.array_equal(np.asarray(res_a.t), np.asarray(res_b.t))
        assert not np.array_equal(np.asarray(res_a.x), np.asarray(res_c.x))

    def test_chunked_replicate_batch_size_matches_unchunked_bit_for_bit(
        self,
        sat3_problem: SAT3Problem,
        small_sat3_instance: SAT3Instance,
        toy_mass_action_compiler: ToyMassActionSATCompiler,
    ) -> None:
        system = toy_mass_action_compiler.build(small_sat3_instance)
        x0_arr = validate_system(system, sat3_problem, small_sat3_instance)

        for save_traj in (False, True):
            cfg_full = SimConfig(
                T=2.0,
                max_steps=100,
                n_replicates=10,
                sim_seed=21,
                save_trajectory=save_traj,
                replicate_batch_size=None,
            )
            cfg_nondiv = SimConfig(
                T=2.0,
                max_steps=100,
                n_replicates=10,
                sim_seed=21,
                save_trajectory=save_traj,
                replicate_batch_size=4,
            )

            res_full, _ = simulate_system(system.network, x0_arr, cfg_full)
            res_nondiv, _ = simulate_system(system.network, x0_arr, cfg_nondiv)

            assert np.array_equal(np.asarray(res_full.x), np.asarray(res_nondiv.x))
            assert np.array_equal(np.asarray(res_full.t), np.asarray(res_nondiv.t))
            assert np.array_equal(
                np.asarray(res_full.time_overflow),
                np.asarray(res_nondiv.time_overflow),
            )
            if save_traj:
                assert res_full.reactions is not None
                assert res_nondiv.reactions is not None
                assert np.array_equal(
                    np.asarray(res_full.reactions),
                    np.asarray(res_nondiv.reactions),
                )

    def test_custom_kinetics_under_filter_jit_and_vmap(
        self,
        sat3_problem: SAT3Problem,
        small_sat3_instance: SAT3Instance,
        toy_custom_kinetics_compiler: ToyCustomKineticsSATCompiler,
    ) -> None:
        system = toy_custom_kinetics_compiler.build(small_sat3_instance)
        x0_arr = validate_system(system, sat3_problem, small_sat3_instance)

        @eqx.filter_jit
        def run_vmapped(keys: jax.Array, net: stx.ReactionNetwork, x0: jax.Array):
            return eqx.filter_vmap(
                lambda k: stx.faststochsimsolve(
                    k, net, x0, T=3.0, max_steps=100, solver=stx.DirectMethod()
                )
            )(keys)

        keys = jax.random.split(jax.random.PRNGKey(9), 4)
        res_direct = run_vmapped(keys, system.network, x0_arr)
        assert res_direct.x.shape == (4, 2, system.network.n_species)

        res_runner, stats = simulate_system(
            system.network,
            x0_arr,
            SimConfig(T=3.0, max_steps=100, n_replicates=4, sim_seed=9),
        )
        assert np.array_equal(np.asarray(res_direct.x), np.asarray(res_runner.x))
        assert stats.mean_final_time > 0.0

    def test_simulate_system_argument_validation(
        self,
        small_sat3_instance: SAT3Instance,
        toy_mass_action_compiler: ToyMassActionSATCompiler,
    ) -> None:
        import pytest

        system = toy_mass_action_compiler.build(small_sat3_instance)
        cfg = SimConfig(T=1.0, max_steps=10, n_replicates=2)

        with pytest.raises(TypeError, match="not both"):
            simulate_system(system, cfg, config=cfg)  # type: ignore[call-overload]
        with pytest.raises(TypeError, match="SimConfig"):
            simulate_system(system, "bad_cfg")  # type: ignore[arg-type]
        with pytest.raises(
            TypeError, match="MolecularSystem or stochastix.ReactionNetwork"
        ):
            simulate_system("bad_input", cfg)  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="x0_arr is required"):
            simulate_system(system.network)  # type: ignore[call-overload]
        with pytest.raises(TypeError, match="got SimConfig"):
            simulate_system(system.network, cfg)  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="requires_trajectory"):
            simulate_system(system, cfg, requires_trajectory=1)  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="JAX PRNG key"):
            simulate_system(system, cfg, key="bad_key")  # type: ignore[arg-type]

        # Direct ReactionNetwork path accepts dict x0 via canonicalize_x0
        res_dict_x0, _ = simulate_system(
            system.network, dict.fromkeys(system.network.species, 2.0), cfg
        )
        assert res_dict_x0.x.shape == (cfg.n_replicates, 2, system.network.n_species)

    def test_concat_sim_results_preserves_reaction_weights(self) -> None:
        chunk_a = stx.SimulationResults(
            x=jax.numpy.zeros((2, 3, 2)),
            t=jax.numpy.zeros((2, 3)),
            propensities=None,
            reactions=jax.numpy.zeros((2, 2), dtype=jax.numpy.int32),
            time_overflow=jax.numpy.zeros((2,), dtype=bool),
            species=("A", "B"),
            reaction_weights=jax.numpy.ones((2, 2, 3)),
        )
        chunk_b = stx.SimulationResults(
            x=jax.numpy.ones((3, 3, 2)),
            t=jax.numpy.ones((3, 3)),
            propensities=None,
            reactions=jax.numpy.ones((3, 2), dtype=jax.numpy.int32),
            time_overflow=jax.numpy.ones((3,), dtype=bool),
            species=("A", "B"),
            reaction_weights=jax.numpy.full((3, 2, 3), 2.0),
        )
        merged = _concat_sim_results([chunk_a, chunk_b])
        assert merged.reaction_weights is not None
        assert merged.reaction_weights.shape == (5, 2, 3)
        assert np.allclose(np.asarray(merged.reaction_weights[:2]), 1.0)
        assert np.allclose(np.asarray(merged.reaction_weights[2:]), 2.0)
