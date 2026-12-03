"""Tests for hard/soft decoders, discretizers, tie policies, and dynamic loading."""

from __future__ import annotations

from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
import stochastix as stx

from mcb.decoding.base import Decoder, SoftToHardDecoder
from mcb.decoding.binary import (
    FinalMajorityDecoder,
    FinalRatioSoftDecoder,
    TailMeanRatioSoftDecoder,
)
from mcb.decoding.categorical import (
    FinalArgmaxDecoder,
    FinalCategoricalRatioSoftDecoder,
    TailMeanCategoricalRatioSoftDecoder,
)
from mcb.decoding.discretizers import (
    ArgmaxDiscretizer,
    BernoulliSampler,
    CategoricalSampler,
    ThresholdDiscretizer,
)
from mcb.decoding.registry import resolve_decoder
from mcb.problems.base import DualRailReadout, OneHotReadout
from mcb.problems.sat3 import SAT3Instance, SAT3Problem, SAT3Readout
from mcb.simulation.runner import simulate_system
from mcb.types import SimConfig
from mcb.validation.checks import validate_system
from tests.fixtures_submissions import (
    DeadNetworkSATCompiler,
    ToyMassActionSATCompiler,
    make_simple_binary_network,
)


def _make_mock_results(
    x: np.ndarray,
    t: np.ndarray,
    species: tuple[str, ...],
) -> stx.SimulationResults:
    """Build a synthetic SimulationResults object for deterministic decoder unit tests."""
    n_rep = x.shape[0]
    return stx.SimulationResults(
        x=jnp.asarray(x),
        t=jnp.asarray(t),
        propensities=None,
        reactions=None,
        time_overflow=jnp.zeros(n_rep, dtype=bool),
        species=species,
    )


class TestFinalMajorityDecoder:
    """Tests for FinalMajorityDecoder across all tie_policy modes."""

    def test_all_four_tie_policies(self) -> None:
        species = ("x1_T", "x1_F", "x2_T", "x2_F")
        readout = SAT3Readout(var_species=(("x1_T", "x1_F"), ("x2_T", "x2_F")))
        # Replicate 0: x1 tied (5 vs 5), x2 True (8 vs 2)
        # Replicate 1: x1 False (1 vs 4), x2 True (6 vs 3) -> no ties
        x = np.array(
            [
                [[5.0, 5.0, 8.0, 2.0]],
                [[1.0, 4.0, 6.0, 3.0]],
            ]
        )
        t = np.array([[1.0], [1.0]])
        results = _make_mock_results(x, t, species)

        dec_false = FinalMajorityDecoder(tie_policy="false").decode(results, readout)
        assert dec_false.valid is None
        assert np.array_equal(dec_false.replicate_ids, np.array([0, 1]))
        assert np.array_equal(
            dec_false.assignments, np.array([[False, True], [False, True]])
        )

        dec_true = FinalMajorityDecoder(tie_policy="true").decode(results, readout)
        assert dec_true.valid is None
        assert np.array_equal(
            dec_true.assignments, np.array([[True, True], [False, True]])
        )

        dec_invalid = FinalMajorityDecoder(tie_policy="invalid").decode(
            results, readout
        )
        assert dec_invalid.valid is not None
        assert np.array_equal(dec_invalid.valid, np.array([False, True]))
        assert np.array_equal(
            dec_invalid.assignments, np.array([[False, True], [False, True]])
        )

        dec_rand_a = FinalMajorityDecoder(tie_policy="random").decode(
            results, readout, key=jax.random.PRNGKey(42)
        )
        dec_rand_b = FinalMajorityDecoder(tie_policy="random").decode(
            results, readout, key=jax.random.PRNGKey(42)
        )
        assert dec_rand_a.valid is None
        assert np.array_equal(dec_rand_a.assignments, dec_rand_b.assignments)
        # Non-tied positions remain deterministic
        assert bool(dec_rand_a.assignments[0, 1]) is True
        assert bool(dec_rand_a.assignments[1, 0]) is False
        assert bool(dec_rand_a.assignments[1, 1]) is True

    def test_random_tie_policy_requires_key(self) -> None:
        species = ("x1_T", "x1_F")
        readout = SAT3Readout(var_species=(("x1_T", "x1_F"),))
        results = _make_mock_results(
            np.array([[[2.0, 2.0]]]), np.array([[1.0]]), species
        )
        with pytest.raises(ValueError, match="key"):
            FinalMajorityDecoder(tie_policy="random").decode(results, readout, key=None)


class TestSoftDecodersAndDiscretizers:
    """Tests for FinalRatioSoftDecoder, TailMeanRatioSoftDecoder, and binary discretizers."""

    def test_final_ratio_zero_over_zero_and_threshold_and_sampler(self) -> None:
        species = ("x1_T", "x1_F", "x2_T", "x2_F")
        readout = SAT3Readout(var_species=(("x1_T", "x1_F"), ("x2_T", "x2_F")))
        # Rep 0: x1=(3, 1)->0.75, x2=(0, 0)->0.5
        # Rep 1: x1=(1, 3)->0.25, x2=(4, 0)->1.0
        x = np.array(
            [
                [[3.0, 1.0, 0.0, 0.0]],
                [[1.0, 3.0, 4.0, 0.0]],
            ]
        )
        t = np.array([[1.0], [1.0]])
        results = _make_mock_results(x, t, species)

        soft = FinalRatioSoftDecoder()
        probs = soft.decode_probs(results, readout)
        assert np.allclose(probs, np.array([[0.75, 0.5], [0.25, 1.0]]))

        # ThresholdDiscretizer composition preserves probs and tie_policy
        hard_thresh = SoftToHardDecoder(
            soft, ThresholdDiscretizer(threshold=0.5, tie_policy="invalid")
        )
        batch_t = hard_thresh.decode(results, readout)
        assert batch_t.probs is not None
        assert np.allclose(batch_t.probs, probs)
        assert np.array_equal(batch_t.replicate_ids, np.array([0, 1]))
        assert np.array_equal(batch_t.valid, np.array([False, True]))
        assert np.array_equal(
            batch_t.assignments, np.array([[True, False], [False, True]])
        )

        # BernoulliSampler preserves probs, shapes (R * S, n_vars), and replicate_ids
        n_samples = 4
        hard_samp = SoftToHardDecoder(soft, BernoulliSampler(n_samples=n_samples))
        batch_s = hard_samp.decode(results, readout, key=jax.random.PRNGKey(7))
        assert batch_s.assignments.shape == (2 * n_samples, 2)
        assert batch_s.assignments.dtype == jnp.bool_
        assert batch_s.probs is not None
        assert np.allclose(batch_s.probs, probs)
        assert np.array_equal(batch_s.replicate_ids, np.repeat(np.arange(2), n_samples))

    def test_bernoulli_sampler_requires_key_and_handles_1d_probs(self) -> None:
        sampler = BernoulliSampler(n_samples=3)
        with pytest.raises(ValueError, match="key"):
            sampler.discretize(np.array([0.2, 0.8]), key=None)

        assigns, rep_ids, valid = sampler.discretize(
            np.array([0.0, 1.0]), key=jax.random.PRNGKey(0)
        )
        assert rep_ids is None
        assert valid is None
        assert assigns.shape == (3, 2)
        assert np.array_equal(assigns[:, 0], np.zeros(3, dtype=bool))
        assert np.array_equal(assigns[:, 1], np.ones(3, dtype=bool))

    def test_tail_mean_ratio_active_absorbing_and_dead_without_propensities(
        self,
        sat3_problem: SAT3Problem,
        small_sat3_instance: SAT3Instance,
        toy_mass_action_compiler: ToyMassActionSATCompiler,
        dead_network_compiler: DeadNetworkSATCompiler,
    ) -> None:
        decoder = TailMeanRatioSoftDecoder(tail_fraction=0.25, n_grid=10)
        assert decoder.requires_trajectory is True

        # 1. Active trajectory with save_propensities=False (verifies time_kernel_bw=0)
        sys_active = toy_mass_action_compiler.build(small_sat3_instance)
        x0_active = validate_system(sys_active, sat3_problem, small_sat3_instance)
        cfg = SimConfig(
            T=5.0,
            max_steps=200,
            n_replicates=4,
            sim_seed=10,
            save_propensities=False,
        )
        res_active, _ = simulate_system(
            sys_active.network,
            x0_active,
            cfg,
            requires_trajectory=decoder.requires_trajectory,
        )
        probs_active = decoder.decode_probs(res_active, sys_active.readout, T=cfg.T)
        assert probs_active.shape == (4, 3)
        assert np.all((probs_active >= 0.0) & (probs_active <= 1.0))

        # 2. Absorbing trajectory: A -> B finishes early, forward-fills to T
        net_abs, ro_abs = make_simple_binary_network(n_vars=3, k_true=50.0, k_false=0.0)
        x0_abs_dict = dict.fromkeys(net_abs.species, 0.0)
        for i in range(1, 4):
            x0_abs_dict[f"x{i}_F"] = 5.0
        x0_abs = stx.pytree_to_state(x0_abs_dict, net_abs.species)
        res_abs, _ = simulate_system(
            net_abs,
            x0_abs,
            SimConfig(T=10.0, max_steps=200, n_replicates=3, sim_seed=2),
            requires_trajectory=True,
        )
        assert np.all(np.asarray(res_abs.t)[:, -1] < 10.0)
        probs_abs = decoder.decode_probs(res_abs, ro_abs, T=10.0)
        assert np.allclose(probs_abs, 1.0)

        # 3. Dead trajectory: t[:, -1] == 0.0, initial counts (5, 5) -> 0.5
        sys_dead = dead_network_compiler.build(small_sat3_instance)
        x0_dead = validate_system(sys_dead, sat3_problem, small_sat3_instance)
        res_dead, _ = simulate_system(
            sys_dead.network,
            x0_dead,
            SimConfig(T=10.0, max_steps=50, n_replicates=3, sim_seed=0),
            requires_trajectory=True,
        )
        probs_dead = decoder.decode_probs(res_dead, sys_dead.readout, T=10.0)
        assert np.allclose(probs_dead, 0.5)


class TestMultiClassDiscretizers:
    """Tests for ArgmaxDiscretizer and CategoricalSampler on 2D and 3D probs."""

    def test_argmax_discretizer_batched_and_unbatched(self) -> None:
        disc = ArgmaxDiscretizer()

        probs_2d = np.array([[0.1, 0.7, 0.2], [0.8, 0.1, 0.1]])
        assign_2d, rep_2d, valid_2d = disc.discretize(probs_2d)
        assert rep_2d is None
        assert valid_2d is None
        assert np.array_equal(assign_2d, np.array([[1, 0]]))

        probs_3d = np.array(
            [
                [[0.1, 0.7, 0.2], [0.8, 0.1, 0.1]],
                [[0.2, 0.3, 0.5], [0.1, 0.6, 0.3]],
            ]
        )
        assign_3d, rep_3d, valid_3d = disc.discretize(probs_3d)
        assert valid_3d is None
        assert np.array_equal(rep_3d, np.array([0, 1]))
        assert np.array_equal(assign_3d, np.array([[1, 0], [2, 1]]))

    def test_categorical_sampler_batched_and_unbatched(self) -> None:
        sampler = CategoricalSampler(n_samples=3)
        with pytest.raises(ValueError, match="key"):
            sampler.discretize(np.array([[1.0, 0.0, 0.0]]), key=None)

        # Unbatched (n_vars, k) with deterministic one-hot probs
        probs_2d = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0]])
        assign_2d, rep_2d, valid_2d = sampler.discretize(
            probs_2d, key=jax.random.PRNGKey(1)
        )
        assert rep_2d is None
        assert valid_2d is None
        assert assign_2d.shape == (3, 2)
        assert np.array_equal(assign_2d, np.array([[2, 0], [2, 0], [2, 0]]))

        # Batched (R, n_vars, k)
        probs_3d = np.array(
            [
                [[0.2, 0.5, 0.3], [0.4, 0.4, 0.2]],
                [[0.1, 0.2, 0.7], [0.9, 0.05, 0.05]],
            ]
        )
        a1, r1, v1 = sampler.discretize(probs_3d, key=jax.random.PRNGKey(5))
        a2, r2, v2 = sampler.discretize(probs_3d, key=jax.random.PRNGKey(5))
        assert v1 is None and v2 is None
        assert a1.shape == (2 * 3, 2)
        assert np.array_equal(r1, np.repeat(np.arange(2), 3))
        assert np.array_equal(a1, a2)
        assert np.array_equal(r1, r2)

    def test_nonfinite_and_out_of_range_probs_rejected_by_discretizers(self) -> None:
        with pytest.raises(ValueError, match="finite"):
            ThresholdDiscretizer().discretize(np.array([np.nan, 0.8]))
        with pytest.raises(ValueError, match=r"\[0\.0, 1\.0\]"):
            ThresholdDiscretizer().discretize(np.array([-0.1, 0.8]))
        with pytest.raises(ValueError, match="finite"):
            BernoulliSampler().discretize(
                np.array([np.inf, 0.2]), key=jax.random.PRNGKey(0)
            )
        with pytest.raises(ValueError, match=r"\[0\.0, 1\.0\]"):
            BernoulliSampler().discretize(
                np.array([1.2, 0.2]), key=jax.random.PRNGKey(0)
            )
        with pytest.raises(ValueError, match="finite"):
            ArgmaxDiscretizer().discretize(np.array([[np.nan, 0.9]]))

    def test_tail_mean_ratio_rejects_invalid_horizon(self) -> None:
        species = ("x1_T", "x1_F")
        readout = SAT3Readout(var_species=(("x1_T", "x1_F"),))
        results = _make_mock_results(
            np.array([[[1.0, 1.0], [2.0, 1.0]]]),
            np.array([[0.0, 1.0]]),
            species,
        )
        decoder = TailMeanRatioSoftDecoder()
        with pytest.raises(ValueError, match="T must be finite"):
            decoder.decode_probs(results, readout, T=-1.0)
        with pytest.raises(ValueError, match="T must be finite"):
            decoder.decode_probs(results, readout, T=float("nan"))

    def test_soft_decoders_are_jit_and_grad_compatible_including_zero_over_zero(
        self,
    ) -> None:
        species = ("x1_T", "x1_F", "x2_T", "x2_F")
        readout = SAT3Readout(var_species=(("x1_T", "x1_F"), ("x2_T", "x2_F")))
        t = jnp.array([[0.0, 1.0], [0.0, 1.0]], dtype=jnp.float32)

        final_soft = FinalRatioSoftDecoder()
        tail_soft = TailMeanRatioSoftDecoder(tail_fraction=0.5, n_grid=4)
        thresh = ThresholdDiscretizer()
        sampler = BernoulliSampler(n_samples=2)
        argmax = ArgmaxDiscretizer()
        cat = CategoricalSampler(n_samples=2)
        maj = FinalMajorityDecoder(tie_policy="random")

        def loss_final(x_arr: jax.Array) -> jax.Array:
            res = stx.SimulationResults(
                x=x_arr,
                t=t,
                propensities=None,
                reactions=None,
                time_overflow=jnp.zeros(2, dtype=bool),
                species=species,
            )
            return jnp.sum(final_soft.decode_probs(res, readout))

        def loss_tail(x_arr: jax.Array) -> jax.Array:
            res = stx.SimulationResults(
                x=x_arr,
                t=t,
                propensities=None,
                reactions=None,
                time_overflow=jnp.zeros(2, dtype=bool),
                species=species,
            )
            return jnp.sum(tail_soft.decode_probs(res, readout, T=1.0))

        # Include a 0/0 variable (rep 0, var 2) to verify double-where grad safety
        x_in = jnp.array(
            [
                [[3.0, 1.0, 0.0, 0.0], [3.0, 1.0, 0.0, 0.0]],
                [[1.0, 3.0, 4.0, 2.0], [2.0, 2.0, 5.0, 1.0]],
            ],
            dtype=jnp.float32,
        )
        grad_final = jax.jit(jax.grad(loss_final))(x_in)
        grad_tail = jax.jit(jax.grad(loss_tail))(x_in)
        assert bool(jnp.all(jnp.isfinite(grad_final)))
        assert bool(jnp.all(jnp.isfinite(grad_tail)))
        # Non-zero sensitivity on active variables
        assert float(jnp.abs(grad_final[0, -1, 0])) > 0.0
        assert float(jnp.abs(grad_tail[0, -1, 0])) > 0.0

        # Discretizers and hard decoder JIT cleanly
        probs_2d = jnp.array([[0.7, 0.3], [0.5, 0.8]], dtype=jnp.float32)
        probs_3d = jnp.array([[[0.2, 0.8], [0.6, 0.4]]], dtype=jnp.float32)
        key = jax.random.PRNGKey(0)
        assert jax.jit(thresh.discretize)(probs_2d)[0].shape == (2, 2)
        assert jax.jit(sampler.discretize)(probs_2d, key=key)[0].shape == (4, 2)
        assert jax.jit(argmax.discretize)(probs_3d)[0].shape == (1, 2)
        assert jax.jit(cat.discretize)(probs_3d, key=key)[0].shape == (2, 2)
        mock_res = stx.SimulationResults(
            x=x_in,
            t=t,
            propensities=None,
            reactions=None,
            time_overflow=jnp.zeros(2, dtype=bool),
            species=species,
        )
        assert eqx.filter_jit(lambda r, k: maj.decode(r, readout, key=k).assignments)(
            mock_res, key
        ).shape == (2, 2)


class TestDynamicDecoderResolution:
    """Tests for resolve_decoder with file.py:symbol and hard+discretizer errors."""

    def test_dynamic_file_decoder_class_and_instance_loading(
        self, tmp_path: Path
    ) -> None:
        decoder_file = tmp_path / "custom_decoders.py"
        decoder_file.write_text(
            """
from dataclasses import dataclass
import numpy as np
from mcb.decoding.base import Decoder, SoftDecoder
from mcb.types import DecodedBatch

@dataclass
class CustomHardDecoder(Decoder):
    name: str = "custom_hard"
    requires_trajectory: bool = False

    def decode(self, results, readout, *, key=None, T=None):
        del key, T
        x_t, _ = readout.extract(results)
        n_rep, _, n_vars = x_t.shape
        return DecodedBatch(
            assignments=np.ones((n_rep, n_vars), dtype=bool),
            replicate_ids=np.arange(n_rep),
        )

CUSTOM_HARD_INSTANCE = CustomHardDecoder(name="custom_hard_instance")

class CustomSoftDecoder(SoftDecoder):
    name: str = "custom_soft"
    requires_trajectory: bool = False

    def decode_probs(self, results, readout, *, T=None):
        del T
        x_t, _ = readout.extract(results)
        return np.full((x_t.shape[0], x_t.shape[2]), 0.8)
""",
            encoding="utf-8",
        )

        # Class resolution
        dec_cls = resolve_decoder(f"{decoder_file}:CustomHardDecoder")
        assert isinstance(dec_cls, Decoder)
        assert dec_cls.name == "custom_hard"

        # Instance resolution
        dec_inst = resolve_decoder(f"{decoder_file}:CUSTOM_HARD_INSTANCE")
        assert isinstance(dec_inst, Decoder)
        assert dec_inst.name == "custom_hard_instance"

        # Soft class + discretizer
        dec_soft = resolve_decoder(
            f"{decoder_file}:CustomSoftDecoder", discretizer="threshold", threshold=0.5
        )
        assert isinstance(dec_soft, SoftToHardDecoder)
        assert dec_soft.name == "custom_soft+threshold"

        # Combining hard decoder with discretizer must raise ValueError
        with pytest.raises(ValueError, match="Cannot combine a discretizer"):
            resolve_decoder(
                f"{decoder_file}:CustomHardDecoder", discretizer="threshold"
            )

    def test_builtin_hard_decoder_with_discretizer_raises(self) -> None:
        with pytest.raises(ValueError, match="Cannot combine a discretizer"):
            resolve_decoder("final_majority", discretizer="threshold")
        with pytest.raises(ValueError, match="Cannot combine a discretizer"):
            resolve_decoder("final_majority", discretizer="sample")
        with pytest.raises(ValueError, match="Cannot combine a discretizer"):
            resolve_decoder("final_argmax", discretizer="argmax")

    def test_resolve_categorical_registry_defaults(self) -> None:
        hard = resolve_decoder("final_argmax")
        assert isinstance(hard, FinalArgmaxDecoder)
        assert hard.name == "final_argmax"
        assert hard.tie_policy == "first"

        hard_rand = resolve_decoder("final_argmax", tie_policy="random")
        assert isinstance(hard_rand, FinalArgmaxDecoder)
        assert hard_rand.tie_policy == "random"

        hard_inv = resolve_decoder("final_argmax", tie_policy="invalid")
        assert isinstance(hard_inv, FinalArgmaxDecoder)
        assert hard_inv.tie_policy == "invalid"

        with pytest.raises(ValueError, match="Invalid tie_policy"):
            resolve_decoder("final_argmax", tie_policy="false")

        soft_final = resolve_decoder("final_categorical_ratio")
        assert isinstance(soft_final, SoftToHardDecoder)
        assert soft_final.name == "final_categorical_ratio+argmax"

        soft_tail = resolve_decoder(
            "tail_mean_categorical_ratio", discretizer="categorical", n_samples=3
        )
        assert isinstance(soft_tail, SoftToHardDecoder)
        assert soft_tail.name == "tail_mean_categorical_ratio+categorical"
        assert soft_tail.requires_trajectory is True

        with pytest.raises(ValueError, match="cannot be combined with categorical"):
            resolve_decoder("final_ratio", discretizer="argmax")
        with pytest.raises(ValueError, match="cannot be combined with binary"):
            resolve_decoder("final_categorical_ratio", discretizer="threshold")


class TestCategoricalReadoutAndDecoders:
    """Tests for OneHotReadout, FinalArgmaxDecoder, and categorical soft decoders."""

    def test_one_hot_readout_and_final_argmax_tie_policies(self) -> None:
        species = ("v0_c0", "v0_c1", "v0_c2", "v1_c0", "v1_c1", "v1_c2")
        readout = OneHotReadout(
            var_species=(
                ("v0_c0", "v0_c1", "v0_c2"),
                ("v1_c0", "v1_c1", "v1_c2"),
            )
        )
        assert readout.species_names() == species
        # Rep 0: v0 tied between c0 & c2 (5 vs 1 vs 5), v1 clear c1 (1 vs 7 vs 2)
        # Rep 1: v0 clear c2 (0 vs 2 vs 9), v1 clear c0 (4 vs 3 vs 1)
        x = np.array(
            [
                [[5.0, 1.0, 5.0, 1.0, 7.0, 2.0]],
                [[0.0, 2.0, 9.0, 4.0, 3.0, 1.0]],
            ]
        )
        results = _make_mock_results(x, np.array([[1.0], [1.0]]), species)

        dec_first = FinalArgmaxDecoder(tie_policy="first").decode(results, readout)
        assert dec_first.valid is None
        assert np.array_equal(dec_first.replicate_ids, np.array([0, 1]))
        assert np.array_equal(dec_first.assignments, np.array([[0, 1], [2, 0]]))

        dec_invalid = FinalArgmaxDecoder(tie_policy="invalid").decode(results, readout)
        assert dec_invalid.valid is not None
        assert np.array_equal(dec_invalid.valid, np.array([False, True]))
        assert np.array_equal(dec_invalid.assignments, np.array([[0, 1], [2, 0]]))

        dec_rand_a = FinalArgmaxDecoder(tie_policy="random").decode(
            results, readout, key=jax.random.PRNGKey(17)
        )
        dec_rand_b = FinalArgmaxDecoder(tie_policy="random").decode(
            results, readout, key=jax.random.PRNGKey(17)
        )
        assert dec_rand_a.valid is None
        assert np.array_equal(dec_rand_a.assignments, dec_rand_b.assignments)
        assert int(dec_rand_a.assignments[0, 0]) in (0, 2)
        assert int(dec_rand_a.assignments[0, 1]) == 1
        assert np.array_equal(dec_rand_a.assignments[1], np.array([2, 0]))

        with pytest.raises(ValueError, match="key"):
            FinalArgmaxDecoder(tie_policy="random").decode(results, readout, key=None)

    def test_categorical_soft_decoders_zero_over_zero_and_grad(self) -> None:
        species = ("v0_c0", "v0_c1", "v0_c2", "v1_c0", "v1_c1", "v1_c2")
        readout = OneHotReadout(
            var_species=(
                ("v0_c0", "v0_c1", "v0_c2"),
                ("v1_c0", "v1_c1", "v1_c2"),
            )
        )
        t = jnp.array([[0.0, 1.0], [0.0, 1.0]], dtype=jnp.float32)
        # Rep 0, var 1 has all zeros -> uniform 1/3 probabilities & finite grads
        x_in = jnp.array(
            [
                [[3.0, 1.0, 0.0, 0.0, 0.0, 0.0], [3.0, 1.0, 0.0, 0.0, 0.0, 0.0]],
                [[1.0, 2.0, 1.0, 6.0, 2.0, 2.0], [1.0, 2.0, 1.0, 6.0, 2.0, 2.0]],
            ],
            dtype=jnp.float32,
        )
        res = stx.SimulationResults(
            x=x_in,
            t=t,
            propensities=None,
            reactions=None,
            time_overflow=jnp.zeros(2, dtype=bool),
            species=species,
        )

        final_cat = FinalCategoricalRatioSoftDecoder()
        probs = final_cat.decode_probs(res, readout)
        assert probs.shape == (2, 2, 3)
        assert np.allclose(probs[0, 0], np.array([0.75, 0.25, 0.0]))
        assert np.allclose(probs[0, 1], np.full(3, 1.0 / 3.0))
        assert np.allclose(probs[1, 1], np.array([0.6, 0.2, 0.2]))

        tail_cat = TailMeanCategoricalRatioSoftDecoder(tail_fraction=0.5, n_grid=4)
        probs_tail = tail_cat.decode_probs(res, readout, T=1.0)
        assert np.allclose(probs_tail, probs)

        grad_final = jax.jit(
            jax.grad(
                lambda arr: jnp.sum(
                    final_cat.decode_probs(
                        stx.SimulationResults(
                            x=arr,
                            t=t,
                            propensities=None,
                            reactions=None,
                            time_overflow=jnp.zeros(2, dtype=bool),
                            species=species,
                        ),
                        readout,
                    )
                    ** 2
                )
            )
        )(x_in)
        grad_tail = jax.jit(
            jax.grad(
                lambda arr: jnp.sum(
                    tail_cat.decode_probs(
                        stx.SimulationResults(
                            x=arr,
                            t=t,
                            propensities=None,
                            reactions=None,
                            time_overflow=jnp.zeros(2, dtype=bool),
                            species=species,
                        ),
                        readout,
                        T=1.0,
                    )
                    ** 2
                )
            )
        )(x_in)
        assert bool(jnp.all(jnp.isfinite(grad_final)))
        assert bool(jnp.all(jnp.isfinite(grad_tail)))

    def test_tail_mean_categorical_with_stochastix_trajectory(self) -> None:
        # 2 variables x 3 colors -> forward conversion c0 -> c2 for v0, c1 -> c0 for v1
        reactions = [
            stx.Reaction("v0_c0 -> v0_c2", stx.kinetics.MassAction(k=20.0)),
            stx.Reaction("v1_c1 -> v1_c0", stx.kinetics.MassAction(k=20.0)),
            stx.Reaction("v0_c1 -> v0_c2", stx.kinetics.MassAction(k=20.0)),
            stx.Reaction("v1_c2 -> v1_c0", stx.kinetics.MassAction(k=20.0)),
        ]
        net = stx.ReactionNetwork(reactions)
        readout = OneHotReadout(
            var_species=(
                ("v0_c0", "v0_c1", "v0_c2"),
                ("v1_c0", "v1_c1", "v1_c2"),
            )
        )
        x0 = {
            "v0_c0": 4.0,
            "v0_c1": 1.0,
            "v0_c2": 0.0,
            "v1_c0": 0.0,
            "v1_c1": 4.0,
            "v1_c2": 1.0,
        }
        x0_arr = stx.pytree_to_state(x0, net.species)
        cfg = SimConfig(T=5.0, max_steps=100, n_replicates=3, sim_seed=0)
        results, _ = simulate_system(net, x0_arr, cfg, requires_trajectory=True)

        tail_soft = TailMeanCategoricalRatioSoftDecoder(tail_fraction=0.2, n_grid=10)
        probs = tail_soft.decode_probs(results, readout, T=cfg.T)
        assert probs.shape == (3, 2, 3)
        assert np.allclose(probs[:, 0, 2], 1.0)
        assert np.allclose(probs[:, 1, 0], 1.0)

        # DualRailReadout works identically to SAT3Readout
        dr = DualRailReadout(var_species=(("v0_c0", "v0_c1"), ("v1_c0", "v1_c1")))
        assert isinstance(SAT3Readout(dr.var_species), DualRailReadout)
