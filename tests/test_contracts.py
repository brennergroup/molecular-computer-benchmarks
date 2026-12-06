"""Tests for ABC blueprints, config/boundary validation, and mcb.testing contracts."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import stochastix as stx

import mcb
from examples.chemical_walksat import ChemicalWalkSATCompiler
from examples.custom_decoder import EnsembleMeanSoftDecoder, TailMajorityHardDecoder
from examples.custom_kinetics_sat import HillWalkSATCompiler
from examples.random_walk_sat import RandomWalkSATCompiler
from mcb.decoding import (
    ArgmaxDiscretizer,
    BernoulliSampler,
    BinaryPairReadout,
    CategoricalSampler,
    Decoder,
    Discretizer,
    FinalArgmaxDecoder,
    FinalCategoricalRatioSoftDecoder,
    FinalMajorityDecoder,
    FinalRatioSoftDecoder,
    SoftDecoder,
    SoftToHardDecoder,
    TailMeanCategoricalRatioSoftDecoder,
    TailMeanRatioSoftDecoder,
    ThresholdDiscretizer,
    resolve_decoder,
)
from mcb.evaluation import build_instance_report, evaluate_submission
from mcb.problems import (
    BenchmarkSuite,
    GraphColoringInstance,
    GraphColoringProblem,
    HamiltonianPathInstance,
    HamiltonianPathProblem,
    MaxCutInstance,
    MaxCutProblem,
    OneHotReadout,
    Problem,
    ProblemInstance,
    ReadoutSpec,
    SAT3Instance,
    SAT3Problem,
    SAT3Readout,
    SubgraphIsoInstance,
    SubgraphIsoProblem,
    XORSAT3Instance,
    XORSAT3Problem,
    generate_random_3sat_suite,
)
from mcb.simulation.runner import simulate_system
from mcb.submissions import (
    FunctionSubmission,
    NetworkSubmission,
    Submission,
    load_submission,
)
from mcb.testing import (
    ContractError,
    check_decoder_contract,
    check_discretizer_contract,
    check_problem_contract,
    check_soft_decoder_contract,
    check_submission_contract,
)
from mcb.types import (
    BatchEvaluation,
    DecodedBatch,
    MolecularSystem,
    SimConfig,
    SimStats,
    ValidationConfig,
)
from mcb.validation import ValidationError, validate_system
from tests.fixtures_submissions import (
    InvalidNegativeX0SATCompiler,
    ToyMassActionColoringCompiler,
    ToyMassActionDualRailCompiler,
    ToyMassActionHamiltonianPathCompiler,
    ToyMassActionSATCompiler,
    ToyMassActionSubgraphIsoCompiler,
)


class TestABCBlueprints:
    """Incomplete ABC subclasses cannot be instantiated directly."""

    def test_incomplete_abcs_raise_type_error(self) -> None:
        class BadSubmission(Submission[Any, Any]):
            name = "bad"

        class BadProblem(Problem[Any, Any, Any]):
            name = "bad"

        class BadInstance(ProblemInstance):
            instance_id = "bad"

        class BadReadout(ReadoutSpec):
            pass

        class BadBinaryReadout(BinaryPairReadout):
            def species_names(self) -> tuple[str, ...]:
                return ()

        class BadDecoder(Decoder[Any, Any]):
            name = "bad"

        class BadSoftDecoder(SoftDecoder[Any]):
            name = "bad"

        class BadDiscretizer(Discretizer[Any]):
            name = "bad"

        for cls in (
            BadSubmission,
            BadProblem,
            BadInstance,
            BadReadout,
            BadBinaryReadout,
            BadDecoder,
            BadSoftDecoder,
            BadDiscretizer,
        ):
            with pytest.raises(TypeError, match="abstract"):
                cls()  # type: ignore[abstract]

    def test_soft_decoder_with_discretizer_and_exports(self) -> None:
        composed = FinalRatioSoftDecoder().with_discretizer(ThresholdDiscretizer())
        assert isinstance(composed, SoftToHardDecoder)
        assert isinstance(composed, Decoder)
        assert composed.name == "final_ratio+threshold"
        assert mcb.check_decoder_contract is check_decoder_contract
        assert mcb.ContractError is ContractError


class TestConfigAndBoundaryValidation:
    """ValidationConfig, SimConfig, and pipeline boundary checks fail fast."""

    def test_validation_config_guards(self) -> None:
        with pytest.raises(TypeError, match="allow_custom_kinetics"):
            ValidationConfig(allow_custom_kinetics=1)  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="check_propensity_sanity"):
            ValidationConfig(check_propensity_sanity="yes")  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="require_integer_x0"):
            ValidationConfig(require_integer_x0=0)  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="max_species"):
            ValidationConfig(max_species=True)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="max_species"):
            ValidationConfig(max_species=0)
        with pytest.raises(ValueError, match="max_reactions"):
            ValidationConfig(max_reactions=-1)
        with pytest.raises(ValueError, match="max_reaction_order"):
            ValidationConfig(max_reaction_order=-1)
        with pytest.raises(TypeError, match="max_total_molecules"):
            ValidationConfig(max_total_molecules=True)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="max_total_molecules"):
            ValidationConfig(max_total_molecules=-0.1)
        with pytest.raises(ValueError, match="max_total_molecules"):
            ValidationConfig(max_total_molecules=float("nan"))

        # 0-order cap is valid (allows pure birth reactions)
        assert ValidationConfig(max_reaction_order=0).max_reaction_order == 0

    def test_sim_config_bool_guards(self) -> None:
        with pytest.raises(TypeError, match="save_trajectory"):
            SimConfig(save_trajectory=1)  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="save_propensities"):
            SimConfig(save_propensities=0)  # type: ignore[arg-type]

    def test_soft_to_hard_decoder_type_checks(self) -> None:
        with pytest.raises(TypeError, match="SoftDecoder"):
            SoftToHardDecoder("not_soft", ThresholdDiscretizer())  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="Discretizer"):
            SoftToHardDecoder(FinalRatioSoftDecoder(), "not_disc")  # type: ignore[arg-type]

        class BlankNameSoft(SoftDecoder[Any]):
            name = "  "

            def decode_probs(self, results, readout, *, T=None):
                del results, readout, T
                return jnp.zeros((1, 1))

        with pytest.raises(ValueError, match="non-empty string"):
            BlankNameSoft().with_discretizer(ThresholdDiscretizer())

    def test_evaluate_submission_boundary_checks(self) -> None:
        problem = SAT3Problem()
        suite = generate_random_3sat_suite(n_vars=3, alpha=2.0, n_instances=1, seed=0)
        compiler = ToyMassActionSATCompiler()
        decoder = FinalMajorityDecoder()

        # Duck-typed non-ABC objects must be rejected fail-fast
        class DuckSubmission:
            name = "duck"

            def build(self, instance):
                return compiler.build(instance)

        with pytest.raises(TypeError, match="Submission"):
            evaluate_submission(DuckSubmission(), problem, suite, decoder)  # type: ignore[arg-type]

        with pytest.raises(TypeError, match="FunctionSubmission"):
            evaluate_submission(
                lambda inst: compiler.build(inst), problem, suite, decoder
            )  # type: ignore[arg-type]

        # FunctionSubmission works as expected
        fn_submission = FunctionSubmission(compiler.build, name="fn_wrapped")
        assert isinstance(fn_submission, Submission)

        # Passing SoftDecoder directly hints with_discretizer / SoftToHardDecoder
        with pytest.raises(TypeError, match="with_discretizer"):
            evaluate_submission(compiler, problem, suite, FinalRatioSoftDecoder())  # type: ignore[arg-type]

        class BlankDecoder(Decoder[Any, Any]):
            name = ""

            def decode(self, results, readout, *, key=None, T=None):
                return decoder.decode(results, readout, key=key, T=T)

        with pytest.raises(ValueError, match="non-empty string"):
            evaluate_submission(compiler, problem, suite, BlankDecoder())

        with pytest.raises(TypeError, match="decode_seed"):
            evaluate_submission(
                compiler,
                problem,
                suite,
                decoder,
                decode_seed=True,  # type: ignore[arg-type]
            )

    def test_build_instance_report_and_validate_system_boundaries(self) -> None:
        inst = SAT3Instance("s1", 3, np.array([[1, 2, 3]], dtype=np.int32))
        sim_cfg = SimConfig(T=5.0, max_steps=10, n_replicates=3)
        sim_stats = SimStats(
            n_species=6,
            n_reactions=6,
            total_initial_molecules=6.0,
            n_replicates=3,
            overflow_rate=0.0,
            mean_final_time=5.0,
            mean_steps=None,
            wall_time_s=0.01,
        )
        assigns = jnp.ones((3, 3), dtype=jnp.bool_)
        ev = BatchEvaluation(
            is_solved=jnp.ones(3, dtype=jnp.bool_),
            score=jnp.ones(3, dtype=jnp.float32),
        )

        # Bool replicate_ids rejected
        with pytest.raises(TypeError, match="integer dtype"):
            build_instance_report(
                inst,
                sim_stats,
                sim_cfg,
                DecodedBatch(
                    assignments=assigns, replicate_ids=jnp.ones(3, dtype=jnp.bool_)
                ),
                ev,
            )

        # Out-of-range replicate_ids rejected
        with pytest.raises(ValueError, match="replicate_ids entries"):
            build_instance_report(
                inst,
                sim_stats,
                sim_cfg,
                DecodedBatch(assignments=assigns, replicate_ids=jnp.array([0, 1, 3])),
                ev,
            )

        # Non-finite valid score rejected
        with pytest.raises(ValueError, match="finite"):
            build_instance_report(
                inst,
                sim_stats,
                sim_cfg,
                DecodedBatch(assignments=assigns, replicate_ids=jnp.arange(3)),
                BatchEvaluation(
                    is_solved=jnp.ones(3, dtype=jnp.bool_),
                    score=jnp.array([1.0, float("nan"), 1.0], dtype=jnp.float32),
                ),
            )

        # validate_system rejects non-ReadoutSpec readout
        sys_ok = ToyMassActionSATCompiler().build(inst)
        bad_sys = MolecularSystem(network=sys_ok.network, x0=sys_ok.x0, readout="bad")
        with pytest.raises(ValidationError, match="ReadoutSpec"):
            validate_system(bad_sys, SAT3Problem(), inst)

    def test_dynamic_loader_rejects_duck_decoder_and_blank_compiler(
        self, tmp_path: Path
    ) -> None:
        mod_file = tmp_path / "bad_plugins.py"
        mod_file.write_text(
            """
from mcb.problems.sat3 import SAT3Readout
from mcb.submissions import Submission
from mcb.types import MolecularSystem
import stochastix as stx

class DuckDecoder:
    name = "duck"
    requires_trajectory = False
    def decode(self, results, readout, *, key=None, T=None):
        pass

class BlankNameSubmission(Submission):
    name = "   "
    def build(self, instance):
        net = stx.ReactionNetwork([stx.Reaction("x1_T -> x1_F", stx.kinetics.MassAction(1.0))])
        return MolecularSystem(net, {"x1_T": 1.0, "x1_F": 1.0}, SAT3Readout((("x1_T", "x1_F"),)))
""",
            encoding="utf-8",
        )
        with pytest.raises(TypeError, match="must subclass Decoder or SoftDecoder"):
            resolve_decoder(f"{mod_file}:DuckDecoder")
        with pytest.raises(ValueError, match="non-empty string"):
            load_submission(f"{mod_file}:BlankNameSubmission")


class TestBuiltinsAndExamplesPassContracts:
    """All built-in and example classes pass the mcb.testing contract suite."""

    def test_submissions_pass_contract(self) -> None:
        from tests.fixtures_submissions import make_simple_binary_network

        fixed_net, fixed_readout = make_simple_binary_network(n_vars=4)
        fixed_x0_static = dict.fromkeys(fixed_net.species, 2.0)
        net_sub_callable = NetworkSubmission(
            fixed_net,
            fixed_readout,
            lambda inst: {sp: float(inst.n_vars) for sp in fixed_net.species},
            name="fixed_callable",
        )
        net_sub_static = NetworkSubmission(
            fixed_net,
            fixed_readout,
            fixed_x0_static,
            name="fixed_static",
        )

        for submission, run_sim in (
            (ToyMassActionSATCompiler(), True),
            (ChemicalWalkSATCompiler(), True),
            (RandomWalkSATCompiler(), False),
            (HillWalkSATCompiler(), False),
            (
                FunctionSubmission(
                    ToyMassActionSATCompiler().build, name="wrapped_toy"
                ),
                False,
            ),
            (net_sub_callable, False),
            (net_sub_static, False),
        ):
            system = check_submission_contract(submission, run_simulation=run_sim)
            assert isinstance(system, MolecularSystem)

        # NetworkSubmission constructor validation guards & defensive dict copy
        built_static = net_sub_static.build(
            SAT3Instance("cp", 4, np.array([[1, 2, 3]], dtype=np.int32))
        )
        assert isinstance(built_static.x0, dict)
        built_static.x0[fixed_net.species[0]] = 999.0
        assert fixed_x0_static[fixed_net.species[0]] == 2.0

        with pytest.raises(ValueError, match="non-empty string"):
            NetworkSubmission(fixed_net, fixed_readout, fixed_x0_static, name=" ")
        with pytest.raises(ValueError, match="x0 must not be None"):
            NetworkSubmission(fixed_net, fixed_readout, None, name="x")
        with pytest.raises(TypeError, match="ReactionNetwork"):
            NetworkSubmission("bad_net", fixed_readout, fixed_x0_static, name="x")  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="ReadoutSpec"):
            NetworkSubmission(fixed_net, "bad_ro", fixed_x0_static, name="x")  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="metadata"):
            NetworkSubmission(
                fixed_net,
                fixed_readout,
                fixed_x0_static,
                name="x",
                metadata="bad",  # type: ignore[arg-type]
            )
        with pytest.raises(ValueError, match="non-empty string"):
            FunctionSubmission(ToyMassActionSATCompiler().build, name=123)  # type: ignore[arg-type]

    def test_decoders_pass_contract(self) -> None:
        for decoder in (
            FinalMajorityDecoder(),
            FinalMajorityDecoder(tie_policy="random"),
            FinalMajorityDecoder(tie_policy="invalid"),
            TailMajorityHardDecoder(),
        ):
            check_decoder_contract(decoder)

    def test_soft_decoders_pass_contract(self) -> None:
        for soft_decoder in (
            FinalRatioSoftDecoder(),
            TailMeanRatioSoftDecoder(),
            EnsembleMeanSoftDecoder(),
        ):
            check_soft_decoder_contract(soft_decoder)
        check_soft_decoder_contract(
            FinalRatioSoftDecoder(), discretizer=BernoulliSampler(n_samples=2)
        )

    def test_discretizers_pass_contract(self) -> None:
        check_discretizer_contract(ThresholdDiscretizer())
        check_discretizer_contract(ThresholdDiscretizer(tie_policy="random"))
        check_discretizer_contract(BernoulliSampler(n_samples=3))

        probs_2d_mc = jnp.array([[0.7, 0.2, 0.1], [0.1, 0.8, 0.1]], dtype=jnp.float32)
        probs_3d_mc = jnp.stack([probs_2d_mc, 1.0 - probs_2d_mc], axis=0)
        for mc_probs in (probs_2d_mc, probs_3d_mc):
            check_discretizer_contract(ArgmaxDiscretizer(), probs=mc_probs)
            check_discretizer_contract(CategoricalSampler(n_samples=2), probs=mc_probs)

    def test_sat3_problem_passes_contract(self) -> None:
        problem = SAT3Problem()
        inst = SAT3Instance(
            "contract_sat",
            3,
            np.array([[1, 2, 3], [-1, 2, -3]], dtype=np.int32),
        )
        system = ToyMassActionSATCompiler().build(inst)
        check_problem_contract(problem, inst, system)

    def test_new_problems_and_categorical_decoders_pass_contracts(self) -> None:
        dual_rail_compiler = ToyMassActionDualRailCompiler()

        xor_inst = XORSAT3Instance(
            "contract_xor",
            4,
            np.array([[0, 1, 2], [1, 2, 3]], dtype=np.int32),
            np.array([1, 0], dtype=np.int32),
        )
        check_problem_contract(
            XORSAT3Problem(), xor_inst, dual_rail_compiler.build(xor_inst)
        )

        mc_inst = MaxCutInstance(
            "contract_mc",
            3,
            np.array([[0, 1], [1, 2], [0, 2]], dtype=np.int32),
            optimal_cut=2.0,
        )
        check_problem_contract(
            MaxCutProblem(), mc_inst, dual_rail_compiler.build(mc_inst)
        )

        gc_problem = GraphColoringProblem()
        gc_inst = GraphColoringInstance(
            "contract_gc",
            3,
            3,
            np.array([[0, 1], [1, 2]], dtype=np.int32),
        )
        gc_system = ToyMassActionColoringCompiler().build(gc_inst)
        check_problem_contract(gc_problem, gc_inst, gc_system)
        assert isinstance(gc_system.readout, OneHotReadout)

        si_problem = SubgraphIsoProblem()
        si_inst = SubgraphIsoInstance(
            "contract_si",
            3,
            4,
            np.array([[0, 1], [1, 2]], dtype=np.int32),
            np.array([[0, 1], [1, 2], [2, 3]], dtype=np.int32),
            induced=True,
        )
        si_system = ToyMassActionSubgraphIsoCompiler().build(si_inst)
        check_problem_contract(si_problem, si_inst, si_system)
        assert isinstance(si_system.readout, OneHotReadout)

        hp_problem = HamiltonianPathProblem()
        hp_inst = HamiltonianPathInstance(
            "contract_hp",
            3,
            np.array([[0, 1], [1, 2]], dtype=np.int32),
            directed=True,
            cycle=False,
            start=0,
            end=2,
        )
        hp_system = ToyMassActionHamiltonianPathCompiler().build(hp_inst)
        check_problem_contract(hp_problem, hp_inst, hp_system)
        assert isinstance(hp_system.readout, OneHotReadout)

        x0_arr = validate_system(gc_system, gc_problem, gc_inst)
        res_traj, _ = simulate_system(
            gc_system.network,
            x0_arr,
            SimConfig(T=1.0, max_steps=50, n_replicates=4, sim_seed=0),
            requires_trajectory=True,
            key=jax.random.PRNGKey(0),
        )
        for cat_dec in (
            FinalArgmaxDecoder(),
            FinalArgmaxDecoder(tie_policy="random"),
            FinalArgmaxDecoder(tie_policy="invalid"),
        ):
            check_decoder_contract(
                cat_dec,
                readout=gc_system.readout,
                results=res_traj,
                T=1.0,
                problem=gc_problem,
                instance=gc_inst,
            )
        for cat_soft in (
            FinalCategoricalRatioSoftDecoder(),
            TailMeanCategoricalRatioSoftDecoder(n_grid=5),
        ):
            check_soft_decoder_contract(
                cat_soft,
                readout=gc_system.readout,
                results=res_traj,
                T=1.0,
                discretizer=ArgmaxDiscretizer(),
                problem=gc_problem,
                instance=gc_inst,
            )
        check_soft_decoder_contract(
            FinalCategoricalRatioSoftDecoder(),
            readout=gc_system.readout,
            results=res_traj,
            T=1.0,
            discretizer=CategoricalSampler(n_samples=2),
            problem=gc_problem,
            instance=gc_inst,
        )


class TestBrokenComponentsFailContracts:
    """Deliberately flawed components raise ContractError with clear diagnostics."""

    def test_broken_submission_raises_contract_error(self) -> None:
        with pytest.raises(ContractError):
            check_submission_contract(InvalidNegativeX0SATCompiler())

    def test_broken_decoder_cases_raise_contract_error(self) -> None:
        # 1. Wrong requires_trajectory=False for a decoder that needs >2 trajectory points
        class LiesAboutTrajectoryDecoder(Decoder[BinaryPairReadout, jax.Array]):
            name = "liar"
            requires_trajectory = False

            def decode(self, results, readout, *, key=None, T=None):
                del key, T
                x_t, _ = readout.extract(results)
                if x_t.shape[1] <= 2:
                    raise RuntimeError("Need trajectory!")
                return DecodedBatch(
                    assignments=jnp.ones((x_t.shape[0], x_t.shape[2]), dtype=bool)
                )

        with pytest.raises(RuntimeError, match="Need trajectory"):
            check_decoder_contract(LiesAboutTrajectoryDecoder())

        # 2. Out-of-range replicate_ids
        class BadRepIdsDecoder(Decoder[BinaryPairReadout, jax.Array]):
            name = "bad_rep_ids"
            requires_trajectory = False

            def decode(self, results, readout, *, key=None, T=None):
                del key, T
                x_t, _ = readout.extract(results)
                n_rep, _, n_vars = x_t.shape
                return DecodedBatch(
                    assignments=jnp.ones((n_rep, n_vars), dtype=jnp.bool_),
                    replicate_ids=jnp.full((n_rep,), n_rep + 5, dtype=jnp.int32),
                )

        with pytest.raises(ContractError, match="replicate_ids"):
            check_decoder_contract(BadRepIdsDecoder())

        # 3. Non-deterministic decoder (ignores passed key / uses global randomness)
        class NonDetDecoder(Decoder[BinaryPairReadout, jax.Array]):
            name = "non_det"
            requires_trajectory = False

            def __init__(self) -> None:
                self._toggle = False

            def decode(self, results, readout, *, key=None, T=None):
                del key, T
                self._toggle = not self._toggle
                x_t, _ = readout.extract(results)
                n_rep, _, n_vars = x_t.shape
                val = self._toggle
                return DecodedBatch(
                    assignments=jnp.full((n_rep, n_vars), val, dtype=jnp.bool_),
                    replicate_ids=jnp.arange(n_rep, dtype=jnp.int32),
                )

        with pytest.raises(ContractError, match="non-deterministic"):
            check_decoder_contract(NonDetDecoder())

    def test_broken_soft_decoder_and_discretizer_raise_contract_error(self) -> None:
        class OutOfRangeSoftDecoder(SoftDecoder[BinaryPairReadout]):
            name = "bad_probs"

            def decode_probs(self, results, readout, *, T=None):
                del T
                x_t, _ = readout.extract(results)
                return jnp.full((x_t.shape[0], x_t.shape[2]), 1.5, dtype=jnp.float32)

        with pytest.raises(ContractError, match=r"\[0\.0, 1\.0\]"):
            check_soft_decoder_contract(OutOfRangeSoftDecoder())

        class BadTupleDiscretizer(Discretizer[jax.Array]):
            name = "bad_tuple"

            def discretize(self, probs, *, key=None):
                del key
                return (jnp.ones(probs.shape, dtype=jnp.bool_), None)  # type: ignore[return-value]

        with pytest.raises(ContractError, match="3-tuple"):
            check_discretizer_contract(BadTupleDiscretizer())

    def test_broken_problem_raises_contract_error(self) -> None:
        class BadMetadataInstance(ProblemInstance):
            instance_id = "bad_meta"

            def to_metadata(self) -> dict[str, Any]:
                return {"nan_val": float("nan")}

        base_problem = SAT3Problem()
        inst_ok = SAT3Instance("ok", 3, np.array([[1, 2, 3]], dtype=np.int32))
        system = ToyMassActionSATCompiler().build(inst_ok)

        with pytest.raises(ContractError, match="JSON-serializable"):
            check_problem_contract(base_problem, BadMetadataInstance(), system)

        class BrokenEmptyEvalProblem(Problem[SAT3Instance, jax.Array, SAT3Readout]):
            name = "broken_empty"

            def validate_readout(self, readout, network, instance) -> None:
                base_problem.validate_readout(readout, network, instance)

            def evaluate_batch(self, instance, assignments) -> BatchEvaluation:
                del instance
                n = int(jnp.asarray(assignments).shape[0])
                return BatchEvaluation(
                    is_solved=jnp.ones(max(1, n), dtype=jnp.bool_),
                    score=jnp.ones(max(1, n), dtype=jnp.float32),
                )

        with pytest.raises(ContractError, match="Empty evaluate_batch"):
            check_problem_contract(
                BrokenEmptyEvalProblem(),
                inst_ok,
                system,
                valid_assignments=jnp.zeros((2, 3), dtype=jnp.bool_),
            )

    def test_review_regressions_metadata_arrays_readout_species_and_dtypes(
        self,
    ) -> None:
        # 1. DecodedBatch metadata containing JAX arrays must pass determinism check cleanly.
        class ArrayMetadataDecoder(Decoder[BinaryPairReadout, jax.Array]):
            name = "array_meta"
            requires_trajectory = False

            def decode(self, results, readout, *, key=None, T=None):
                del key, T
                x_t, _ = readout.extract(results)
                n_rep, _, n_vars = x_t.shape
                return DecodedBatch(
                    assignments=jnp.ones((n_rep, n_vars), dtype=jnp.bool_),
                    replicate_ids=jnp.arange(n_rep, dtype=jnp.int32),
                    metadata={"weights": jnp.array([1.0, 2.0])},
                )

        decoded = check_decoder_contract(ArrayMetadataDecoder())
        assert "weights" in decoded.metadata

        # 2. Non-tuple or unknown species in ReadoutSpec.species_names() fails check_submission_contract.
        class BadReadout(ReadoutSpec):
            def __init__(self, names: Any) -> None:
                self._names = names

            def species_names(self) -> Any:
                return self._names

        class BadReadoutSubmission(Submission[SAT3Instance, ReadoutSpec]):
            name = "bad_readout"

            def __init__(self, names: Any) -> None:
                self._names = names

            def build(self, instance: SAT3Instance) -> MolecularSystem[ReadoutSpec]:
                del instance
                net = stx.ReactionNetwork(
                    [stx.Reaction("x1_T -> x1_F", stx.kinetics.MassAction(1.0))]
                )
                return MolecularSystem(
                    network=net,
                    x0={"x1_T": 1.0, "x1_F": 1.0},
                    readout=BadReadout(self._names),
                )

        class PermissiveProblem(Problem[SAT3Instance, jax.Array, ReadoutSpec]):
            name = "permissive"

            def validate_readout(self, readout, network, instance) -> None:
                del readout, network, instance

            def evaluate_batch(self, instance, assignments) -> BatchEvaluation:
                del instance
                n = int(jnp.asarray(assignments).shape[0])
                return BatchEvaluation(
                    is_solved=jnp.ones(n, dtype=jnp.bool_),
                    score=jnp.ones(n, dtype=jnp.float32),
                )

        inst_ok = SAT3Instance("ok", 3, np.array([[1, 2, 3]], dtype=np.int32))
        permissive = PermissiveProblem()

        with pytest.raises(ContractError, match="tuple\\[str, \\.\\.\\.\\]"):
            check_submission_contract(
                BadReadoutSubmission(["x1_T"]),
                problem=permissive,
                instance=inst_ok,
                run_simulation=False,
            )

        with pytest.raises(ContractError, match="unknown network species"):
            check_submission_contract(
                BadReadoutSubmission(("x1_T", "missing_species")),
                problem=permissive,
                instance=inst_ok,
                run_simulation=False,
            )

        # 3. build_instance_report rejects non-bool is_solved, non-bool valid, and complex score.
        sim_cfg = SimConfig(T=5.0, max_steps=10, n_replicates=2)
        sim_stats = SimStats(
            n_species=2,
            n_reactions=1,
            total_initial_molecules=2.0,
            n_replicates=2,
            overflow_rate=0.0,
            mean_final_time=5.0,
            mean_steps=None,
            wall_time_s=0.01,
        )
        assigns = jnp.ones((2, 3), dtype=jnp.bool_)
        decoded_ok = DecodedBatch(
            assignments=assigns, replicate_ids=jnp.arange(2, dtype=jnp.int32)
        )

        with pytest.raises(TypeError, match="is_solved must have bool dtype"):
            build_instance_report(
                inst_ok,
                sim_stats,
                sim_cfg,
                decoded_ok,
                BatchEvaluation(
                    is_solved=jnp.array([1, 0], dtype=jnp.int32),
                    score=jnp.array([1.0, 0.5], dtype=jnp.float32),
                ),
            )

        with pytest.raises(TypeError, match="score must have real numeric dtype"):
            build_instance_report(
                inst_ok,
                sim_stats,
                sim_cfg,
                decoded_ok,
                BatchEvaluation(
                    is_solved=jnp.ones(2, dtype=jnp.bool_),
                    score=jnp.array([1.0 + 0.0j, 0.5 + 0.0j], dtype=jnp.complex64),
                ),
            )

        with pytest.raises(TypeError, match="decoded.valid must have bool dtype"):
            build_instance_report(
                inst_ok,
                sim_stats,
                sim_cfg,
                DecodedBatch(
                    assignments=assigns,
                    replicate_ids=jnp.arange(2, dtype=jnp.int32),
                    valid=jnp.array([1, 1], dtype=jnp.int32),
                ),
                BatchEvaluation(
                    is_solved=jnp.ones(2, dtype=jnp.bool_),
                    score=jnp.array([1.0, 0.5], dtype=jnp.float32),
                ),
            )

        # 4. Broken empty_batch.extra shape rejected by check_problem_contract.
        class BadEmptyExtraProblem(Problem[SAT3Instance, jax.Array, SAT3Readout]):
            name = "bad_empty_extra"

            def validate_readout(self, readout, network, instance) -> None:
                SAT3Problem().validate_readout(readout, network, instance)

            def evaluate_batch(self, instance, assignments) -> BatchEvaluation:
                del instance
                n = int(jnp.asarray(assignments).shape[0])
                extra_len = 1 if n == 0 else n
                return BatchEvaluation(
                    is_solved=jnp.ones(n, dtype=jnp.bool_),
                    score=jnp.ones(n, dtype=jnp.float32),
                    extra={"metric": jnp.ones(extra_len, dtype=jnp.int32)},
                )

        system = ToyMassActionSATCompiler().build(inst_ok)
        with pytest.raises(ContractError, match="Empty BatchEvaluation.extra"):
            check_problem_contract(BadEmptyExtraProblem(), inst_ok, system)

        assert isinstance(
            BenchmarkSuite(name="s", problem_name="3sat", instances=(inst_ok,)),
            BenchmarkSuite,
        )
