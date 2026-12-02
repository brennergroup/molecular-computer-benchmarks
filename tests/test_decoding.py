"""Tests for hard/soft decoders, discretizers, tie policies, and dynamic loading."""

from __future__ import annotations

from pathlib import Path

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
from mcb.decoding.discretizers import (
    ArgmaxDiscretizer,
    BernoulliSampler,
    CategoricalSampler,
    ThresholdDiscretizer,
)
from mcb.decoding.registry import resolve_decoder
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
            results, readout, rng=np.random.default_rng(42)
        )
        dec_rand_b = FinalMajorityDecoder(tie_policy="random").decode(
            results, readout, rng=np.random.default_rng(42)
        )
        assert dec_rand_a.valid is None
        assert np.array_equal(dec_rand_a.assignments, dec_rand_b.assignments)
        # Non-tied positions remain deterministic
        assert dec_rand_a.assignments[0, 1] is np.bool_(True)
        assert dec_rand_a.assignments[1, 0] is np.bool_(False)
        assert dec_rand_a.assignments[1, 1] is np.bool_(True)

    def test_random_tie_policy_requires_rng(self) -> None:
        species = ("x1_T", "x1_F")
        readout = SAT3Readout(var_species=(("x1_T", "x1_F"),))
        results = _make_mock_results(
            np.array([[[2.0, 2.0]]]), np.array([[1.0]]), species
        )
        with pytest.raises(ValueError, match="rng"):
            FinalMajorityDecoder(tie_policy="random").decode(results, readout, rng=None)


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
        batch_s = hard_samp.decode(results, readout, rng=np.random.default_rng(7))
        assert batch_s.assignments.shape == (2 * n_samples, 2)
        assert batch_s.assignments.dtype == bool
        assert batch_s.probs is not None
        assert np.allclose(batch_s.probs, probs)
        assert np.array_equal(batch_s.replicate_ids, np.repeat(np.arange(2), n_samples))

    def test_bernoulli_sampler_requires_rng_and_handles_1d_probs(self) -> None:
        sampler = BernoulliSampler(n_samples=3)
        with pytest.raises(ValueError, match="rng"):
            sampler.discretize(np.array([0.2, 0.8]), rng=None)

        assigns, rep_ids, valid = sampler.discretize(
            np.array([0.0, 1.0]), rng=np.random.default_rng(0)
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
        sys_active = toy_mass_action_compiler.compile(small_sat3_instance)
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
        sys_dead = dead_network_compiler.compile(small_sat3_instance)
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
        with pytest.raises(ValueError, match="rng"):
            sampler.discretize(np.array([[1.0, 0.0, 0.0]]), rng=None)

        # Unbatched (n_vars, k) with deterministic one-hot probs
        probs_2d = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0]])
        assign_2d, rep_2d, valid_2d = sampler.discretize(
            probs_2d, rng=np.random.default_rng(1)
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
        a1, r1, v1 = sampler.discretize(probs_3d, rng=np.random.default_rng(5))
        a2, r2, v2 = sampler.discretize(probs_3d, rng=np.random.default_rng(5))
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
                np.array([np.inf, 0.2]), rng=np.random.default_rng(0)
            )
        with pytest.raises(ValueError, match=r"\[0\.0, 1\.0\]"):
            BernoulliSampler().discretize(
                np.array([1.2, 0.2]), rng=np.random.default_rng(0)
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
from mcb.types import DecodedBatch

@dataclass
class CustomHardDecoder:
    name: str = "custom_hard"
    requires_trajectory: bool = False

    def decode(self, results, readout, *, rng=None, T=None):
        del rng, T
        x_t, _ = readout.extract(results)
        n_rep, _, n_vars = x_t.shape
        return DecodedBatch(
            assignments=np.ones((n_rep, n_vars), dtype=bool),
            replicate_ids=np.arange(n_rep),
        )

CUSTOM_HARD_INSTANCE = CustomHardDecoder(name="custom_hard_instance")

class CustomSoftDecoder:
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
