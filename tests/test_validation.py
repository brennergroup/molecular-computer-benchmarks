"""Tests for MolecularSystem validation and x0 canonicalization."""

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
import stochastix as stx

from mcb.problems.sat3 import SAT3Instance, SAT3Problem, SAT3Readout
from mcb.types import MolecularSystem, ValidationConfig
from mcb.validation.checks import ValidationError, canonicalize_x0, validate_system
from tests.fixtures_submissions import (
    ToyCustomKineticsSATCompiler,
    ToyMassActionSATCompiler,
    make_simple_binary_network,
)


class _ConstantPropensityKinetics(stx.kinetics.AbstractKinetics):
    """Buggy kinetics returning non-zero propensity even when reactants are 0."""

    rate: float
    _requires_species: tuple[str, ...] = eqx.field(static=True)

    def __init__(self, rate: float = 1.0) -> None:
        self.rate = float(rate)
        self._requires_species = ()

    def propensity_fn(self, x, reactants, t=None, volume=1.0):
        del x, reactants, t, volume
        return jnp.asarray(self.rate)

    def ode_rate_fn(self, x, reactants, t=None, volume=1.0):
        del x, reactants, t, volume
        return jnp.asarray(self.rate)


class TestValidationSuccess:
    """Tests for valid MassAction, custom kinetics, ndarray x0, and 0-order synthesis."""

    def test_valid_mass_action_and_custom_kinetics_pass(
        self,
        sat3_problem: SAT3Problem,
        small_sat3_instance: SAT3Instance,
        toy_mass_action_compiler: ToyMassActionSATCompiler,
        toy_custom_kinetics_compiler: ToyCustomKineticsSATCompiler,
    ) -> None:
        sys_ma = toy_mass_action_compiler.build(small_sat3_instance)
        x0_ma = validate_system(sys_ma, sat3_problem, small_sat3_instance)
        assert isinstance(x0_ma, jax.Array)
        assert x0_ma.shape == (sys_ma.network.n_species,)

        sys_custom = toy_custom_kinetics_compiler.build(small_sat3_instance)
        x0_custom = validate_system(sys_custom, sat3_problem, small_sat3_instance)
        assert isinstance(x0_custom, jax.Array)
        assert x0_custom.shape == (sys_custom.network.n_species,)

    def test_numpy_ndarray_x0_workaround_passes_and_wrong_shape_fails(
        self, sat3_problem: SAT3Problem, small_sat3_instance: SAT3Instance
    ) -> None:
        net, readout = make_simple_binary_network(n_vars=3)
        x0_np = np.full((net.n_species,), 7.0, dtype=np.float64)
        system = MolecularSystem(network=net, x0=x0_np, readout=readout)
        x0_arr = validate_system(system, sat3_problem, small_sat3_instance)
        assert np.allclose(np.asarray(x0_arr), x0_np)

        bad_np = np.full((net.n_species + 1,), 7.0)
        with pytest.raises(ValidationError, match="x0"):
            canonicalize_x0(bad_np, net.species)

    def test_zero_order_synthesis_reaction_allowed_with_nonzero_propensity_at_zero(
        self, sat3_problem: SAT3Problem, small_sat3_instance: SAT3Instance
    ) -> None:
        extra = [stx.Reaction("-> x1_T", stx.kinetics.MassAction(k=2.5))]
        net, readout = make_simple_binary_network(n_vars=3, reactions_extra=extra)
        x0 = dict.fromkeys(net.species, 0.0)
        system = MolecularSystem(network=net, x0=x0, readout=readout)
        x0_arr = validate_system(system, sat3_problem, small_sat3_instance)
        assert x0_arr.shape == (net.n_species,)


class TestValidationFailures:
    """Tests for ValidationError on invalid x0, networks, kinetics, propensities, and caps."""

    def test_dict_missing_and_extra_keys_rejected(self) -> None:
        net, _ = make_simple_binary_network(n_vars=3)
        base = dict.fromkeys(net.species, 1.0)

        missing = dict(base)
        missing.pop(net.species[0])
        with pytest.raises(ValidationError, match="missing species"):
            canonicalize_x0(missing, net.species)

        extra = dict(base)
        extra["bogus_species"] = 1.0
        with pytest.raises(ValidationError, match="unknown species"):
            canonicalize_x0(extra, net.species)

    @pytest.mark.parametrize("bad_val", [-1.0, float("nan"), float("inf")])
    def test_negative_nan_inf_x0_rejected(
        self,
        sat3_problem: SAT3Problem,
        small_sat3_instance: SAT3Instance,
        bad_val: float,
    ) -> None:
        net, readout = make_simple_binary_network(n_vars=3)
        x0 = dict.fromkeys(net.species, 5.0)
        x0[net.species[0]] = bad_val
        system = MolecularSystem(network=net, x0=x0, readout=readout)
        with pytest.raises(ValidationError, match="x0"):
            validate_system(system, sat3_problem, small_sat3_instance)

    def test_complex_and_bool_x0_and_config_guards(self) -> None:
        from mcb.submissions.base import load_submission
        from mcb.types import SimConfig

        net, readout = make_simple_binary_network(n_vars=3)
        complex_np = np.ones((net.n_species,), dtype=np.complex64)
        with pytest.raises(ValidationError, match="real"):
            canonicalize_x0(complex_np, net.species)
        with pytest.raises(ValidationError, match="real"):
            canonicalize_x0(jnp.asarray(complex_np), net.species)
        with pytest.raises(ValidationError, match="real"):
            canonicalize_x0(np.ones((net.n_species,), dtype=bool), net.species)
        with pytest.raises(ValidationError, match="real"):
            canonicalize_x0(dict.fromkeys(net.species, True), net.species)

        with pytest.raises(ValidationError, match="MolecularSystem"):
            validate_system(
                "not_a_system",  # type: ignore[arg-type]
                SAT3Problem(),
                SAT3Instance("s", 3, np.array([[1, 2, 3]], dtype=np.int32)),
            )

        with pytest.raises(ValueError, match="T must be finite"):
            SimConfig(T=True)  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="max_steps"):
            SimConfig(max_steps=10.5)  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="replicate_batch_size"):
            SimConfig(replicate_batch_size=True)  # type: ignore[arg-type]

        # load_submission accepts a callable class
        submission = load_submission(
            "tests.fixtures_submissions:ToyMassActionSATCompiler"
        )
        assert submission.name == "toy_mass_action"
        assert isinstance(
            submission.build(
                SAT3Instance("s", 3, np.array([[1, 2, 3]], dtype=np.int32))
            ),
            MolecularSystem,
        )
        assert readout.species_names() == (
            "x1_T",
            "x1_F",
            "x2_T",
            "x2_F",
            "x3_T",
            "x3_F",
        )

    def test_require_integer_x0(
        self, sat3_problem: SAT3Problem, small_sat3_instance: SAT3Instance
    ) -> None:
        net, readout = make_simple_binary_network(n_vars=3)
        cfg = ValidationConfig(require_integer_x0=True)

        x0_int_float = dict.fromkeys(net.species, 4.0)
        arr = validate_system(
            MolecularSystem(net, x0_int_float, readout),
            sat3_problem,
            small_sat3_instance,
            cfg,
        )
        assert np.allclose(np.asarray(arr), 4.0)

        x0_frac = dict(x0_int_float)
        x0_frac[net.species[1]] = 4.25
        with pytest.raises(ValidationError, match="integer molecule counts"):
            validate_system(
                MolecularSystem(net, x0_frac, readout),
                sat3_problem,
                small_sat3_instance,
                cfg,
            )

    @pytest.mark.parametrize("bad_volume", [0.0, -2.0, float("nan"), float("inf")])
    def test_invalid_volume_rejected(
        self,
        sat3_problem: SAT3Problem,
        small_sat3_instance: SAT3Instance,
        bad_volume: float,
    ) -> None:
        reactions = [
            stx.Reaction(f"x{i}_T -> x{i}_F", stx.kinetics.MassAction(1.0))
            for i in range(1, 4)
        ]
        net = stx.ReactionNetwork(reactions, volume=bad_volume)
        readout = SAT3Readout(tuple((f"x{i}_T", f"x{i}_F") for i in range(1, 4)))
        x0 = dict.fromkeys(net.species, 1.0)
        with pytest.raises(ValidationError, match="volume"):
            validate_system(
                MolecularSystem(net, x0, readout), sat3_problem, small_sat3_instance
            )

    def test_zero_reactions_and_non_network_rejected(
        self, sat3_problem: SAT3Problem, small_sat3_instance: SAT3Instance
    ) -> None:
        empty_net = stx.ReactionNetwork([])
        readout = SAT3Readout(tuple((f"x{i}_T", f"x{i}_F") for i in range(1, 4)))
        with pytest.raises(ValidationError, match="at least 1 reaction"):
            validate_system(
                MolecularSystem(empty_net, {}, readout),
                sat3_problem,
                small_sat3_instance,
            )
        with pytest.raises(ValidationError, match="ReactionNetwork"):
            validate_system(
                MolecularSystem("not_a_network", {}, readout),  # type: ignore[arg-type]
                sat3_problem,
                small_sat3_instance,
            )

    def test_disallow_custom_kinetics(
        self,
        sat3_problem: SAT3Problem,
        small_sat3_instance: SAT3Instance,
        toy_custom_kinetics_compiler: ToyCustomKineticsSATCompiler,
    ) -> None:
        system = toy_custom_kinetics_compiler.build(small_sat3_instance)
        with pytest.raises(ValidationError, match="non-MassAction"):
            validate_system(
                system,
                sat3_problem,
                small_sat3_instance,
                ValidationConfig(allow_custom_kinetics=False),
            )

    @pytest.mark.parametrize("bad_rate", [-1.0, float("nan")])
    def test_negative_or_nan_propensity_rejected(
        self,
        sat3_problem: SAT3Problem,
        small_sat3_instance: SAT3Instance,
        bad_rate: float,
    ) -> None:
        net, readout = make_simple_binary_network(n_vars=3, k_true=bad_rate)
        x0 = dict.fromkeys(net.species, 5.0)
        with pytest.raises(ValidationError, match="propensity_fn"):
            validate_system(
                MolecularSystem(net, x0, readout), sat3_problem, small_sat3_instance
            )

    def test_nonzero_propensity_at_zero_for_reactant_consuming_reaction_rejected(
        self, sat3_problem: SAT3Problem, small_sat3_instance: SAT3Instance
    ) -> None:
        extra = [stx.Reaction("x1_T -> x1_F", _ConstantPropensityKinetics(rate=1.5))]
        net, readout = make_simple_binary_network(n_vars=3, reactions_extra=extra)
        x0 = dict.fromkeys(net.species, 5.0)
        with pytest.raises(ValidationError, match="non-zero propensity"):
            validate_system(
                MolecularSystem(net, x0, readout), sat3_problem, small_sat3_instance
            )

    def test_resource_caps_all_four(
        self,
        sat3_problem: SAT3Problem,
        small_sat3_instance: SAT3Instance,
        toy_mass_action_compiler: ToyMassActionSATCompiler,
    ) -> None:
        # Build system with a 2nd-order reaction so max_reaction_order == 2
        extra = [
            stx.Reaction("x1_T + x2_T -> x1_F + x2_F", stx.kinetics.MassAction(1.0))
        ]
        net, readout = make_simple_binary_network(n_vars=3, reactions_extra=extra)
        x0 = dict.fromkeys(
            net.species, 5.0
        )  # 6 species, 7 reactions, 30 molecules, order 2
        system = MolecularSystem(net, x0, readout)

        # Exact limits pass
        at_limit = ValidationConfig(
            max_species=6,
            max_reactions=7,
            max_total_molecules=30.0,
            max_reaction_order=2,
        )
        validate_system(system, sat3_problem, small_sat3_instance, at_limit)

        # Violating each cap fails
        with pytest.raises(ValidationError, match="max_species"):
            validate_system(
                system,
                sat3_problem,
                small_sat3_instance,
                ValidationConfig(max_species=5),
            )
        with pytest.raises(ValidationError, match="max_reactions"):
            validate_system(
                system,
                sat3_problem,
                small_sat3_instance,
                ValidationConfig(max_reactions=6),
            )
        with pytest.raises(ValidationError, match="max_total_molecules"):
            validate_system(
                system,
                sat3_problem,
                small_sat3_instance,
                ValidationConfig(max_total_molecules=29.5),
            )
        with pytest.raises(ValidationError, match="max_reaction_order"):
            validate_system(
                system,
                sat3_problem,
                small_sat3_instance,
                ValidationConfig(max_reaction_order=1),
            )
