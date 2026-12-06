"""Shared toy CRN compilers and custom kinetics for tests and CLI integration tests."""

from __future__ import annotations

from collections.abc import Iterable

import equinox as eqx
import jax.numpy as jnp
import stochastix as stx

from mcb.problems.base import DualRailReadout, OneHotReadout
from mcb.problems.graph_coloring import GraphColoringInstance
from mcb.problems.hamiltonian_path import HamiltonianPathInstance
from mcb.problems.maxcut import MaxCutInstance
from mcb.problems.sat3 import SAT3Instance, SAT3Readout
from mcb.problems.subgraph_iso import SubgraphIsoInstance
from mcb.problems.xorsat3 import XORSAT3Instance
from mcb.submissions.base import Submission
from mcb.types import MolecularSystem


def _sat3_pair_names(n_vars: int) -> tuple[tuple[str, str], ...]:
    """Return canonical ``(x{i}_T, x{i}_F)`` species name pairs for variables ``1..n_vars``."""
    return tuple((f"x{i}_T", f"x{i}_F") for i in range(1, n_vars + 1))


class SaturatingHillKinetics(stx.kinetics.AbstractKinetics):
    """Custom saturating kinetics ``k * x_react / (km + x_react)`` for testing."""

    k: float
    km: float
    _requires_species: tuple[str, ...] = eqx.field(static=True)

    def __init__(self, k: float = 1.0, km: float = 5.0) -> None:
        self.k = float(k)
        self.km = float(km)
        self._requires_species = ()

    def propensity_fn(
        self,
        x: jnp.ndarray,
        reactants: jnp.ndarray,
        t: float | None = None,
        volume: float = 1.0,
    ) -> jnp.ndarray:
        """Compute saturating propensity; returns 0.0 when reactant counts are 0."""
        del t, volume
        reactant_count = jnp.sum(x * reactants)
        return self.k * reactant_count / (self.km + reactant_count)

    def ode_rate_fn(
        self,
        x: jnp.ndarray,
        reactants: jnp.ndarray,
        t: float | None = None,
        volume: float = 1.0,
    ) -> jnp.ndarray:
        """Compute deterministic rate matching the saturating form."""
        return self.propensity_fn(x, reactants, t=t, volume=volume)


class ToyMassActionSATCompiler(Submission[SAT3Instance, SAT3Readout]):
    """Reversible MassAction ``x{i}_T <-> x{i}_F`` compiler with configurable bias."""

    def __init__(
        self,
        k_true: float = 1.0,
        k_false: float = 1.0,
        init_true: float = 10.0,
        init_false: float = 10.0,
        name: str = "toy_mass_action",
    ) -> None:
        self.k_true = float(k_true)
        self.k_false = float(k_false)
        self.init_true = float(init_true)
        self.init_false = float(init_false)
        self.name = name

    def build(self, instance: SAT3Instance) -> MolecularSystem[SAT3Readout]:
        """Compile a 3-SAT instance into independent reversible variable pairs."""
        pairs = _sat3_pair_names(instance.n_vars)
        reactions: list[stx.Reaction] = []
        x0: dict[str, float] = {}
        for t_name, f_name in pairs:
            reactions.append(
                stx.Reaction(
                    f"{f_name} -> {t_name}",
                    stx.kinetics.MassAction(k=self.k_true),
                )
            )
            reactions.append(
                stx.Reaction(
                    f"{t_name} -> {f_name}",
                    stx.kinetics.MassAction(k=self.k_false),
                )
            )
            x0[t_name] = self.init_true
            x0[f_name] = self.init_false

        network = stx.ReactionNetwork(reactions)
        return MolecularSystem(
            network=network,
            x0=x0,
            readout=SAT3Readout(var_species=pairs),
        )


class ToyCustomKineticsSATCompiler(Submission[SAT3Instance, SAT3Readout]):
    """Toy 3-SAT compiler using custom ``SaturatingHillKinetics`` reactions."""

    def __init__(
        self,
        k: float = 2.0,
        km: float = 5.0,
        init_count: float = 10.0,
        name: str = "toy_custom_kinetics",
    ) -> None:
        self.k = float(k)
        self.km = float(km)
        self.init_count = float(init_count)
        self.name = name

    def build(self, instance: SAT3Instance) -> MolecularSystem[SAT3Readout]:
        """Compile a 3-SAT instance using saturating custom kinetics."""
        pairs = _sat3_pair_names(instance.n_vars)
        reactions: list[stx.Reaction] = []
        x0: dict[str, float] = {}
        for t_name, f_name in pairs:
            reactions.append(
                stx.Reaction(
                    f"{t_name} -> {f_name}",
                    SaturatingHillKinetics(k=self.k, km=self.km),
                )
            )
            reactions.append(
                stx.Reaction(
                    f"{f_name} -> {t_name}",
                    SaturatingHillKinetics(k=self.k, km=self.km),
                )
            )
            x0[t_name] = self.init_count
            x0[f_name] = self.init_count

        network = stx.ReactionNetwork(reactions)
        return MolecularSystem(
            network=network,
            x0=x0,
            readout=SAT3Readout(var_species=pairs),
        )


class DeadNetworkSATCompiler(Submission[SAT3Instance, SAT3Readout]):
    """Zero-propensity network compiler producing zero-step trajectories (``t[:, -1] == 0.0``)."""

    def __init__(
        self,
        init_true: float = 5.0,
        init_false: float = 5.0,
        name: str = "dead_network",
    ) -> None:
        self.init_true = float(init_true)
        self.init_false = float(init_false)
        self.name = name

    def build(self, instance: SAT3Instance) -> MolecularSystem[SAT3Readout]:
        """Compile a zero-rate network where no reactions ever fire."""
        pairs = _sat3_pair_names(instance.n_vars)
        reactions: list[stx.Reaction] = []
        x0: dict[str, float] = {}
        for t_name, f_name in pairs:
            reactions.append(
                stx.Reaction(
                    f"{t_name} -> {f_name}",
                    stx.kinetics.MassAction(k=0.0),
                )
            )
            reactions.append(
                stx.Reaction(
                    f"{f_name} -> {t_name}",
                    stx.kinetics.MassAction(k=0.0),
                )
            )
            x0[t_name] = self.init_true
            x0[f_name] = self.init_false

        network = stx.ReactionNetwork(reactions)
        return MolecularSystem(
            network=network,
            x0=x0,
            readout=SAT3Readout(var_species=pairs),
        )


class InvalidNegativeX0SATCompiler(Submission[SAT3Instance, SAT3Readout]):
    """Invalid submission producing negative initial counts for ``mcb eval --dry-run`` failure tests."""

    name: str = "invalid_negative_x0"

    def build(self, instance: SAT3Instance) -> MolecularSystem[SAT3Readout]:
        """Compile a system with an invalid negative species count."""
        pairs = _sat3_pair_names(instance.n_vars)
        reactions: list[stx.Reaction] = []
        x0: dict[str, float] = {}
        for idx, (t_name, f_name) in enumerate(pairs):
            reactions.append(
                stx.Reaction(f"{t_name} -> {f_name}", stx.kinetics.MassAction(k=1.0))
            )
            x0[t_name] = -1.0 if idx == 0 else 5.0
            x0[f_name] = 5.0
        return MolecularSystem(
            network=stx.ReactionNetwork(reactions),
            x0=x0,
            readout=SAT3Readout(var_species=pairs),
        )


def make_simple_binary_network(
    n_vars: int = 3,
    k_true: float = 1.0,
    k_false: float = 1.0,
    reactions_extra: Iterable[stx.Reaction] = (),
) -> tuple[stx.ReactionNetwork, SAT3Readout]:
    """Build a minimal reversible binary network and matching ``SAT3Readout``."""
    pairs = _sat3_pair_names(n_vars)
    reactions: list[stx.Reaction] = []
    for t_name, f_name in pairs:
        reactions.append(
            stx.Reaction(f"{f_name} -> {t_name}", stx.kinetics.MassAction(k=k_true))
        )
        reactions.append(
            stx.Reaction(f"{t_name} -> {f_name}", stx.kinetics.MassAction(k=k_false))
        )
    reactions.extend(reactions_extra)
    return stx.ReactionNetwork(reactions), SAT3Readout(var_species=pairs)


class ToyMassActionDualRailCompiler(
    Submission[XORSAT3Instance | MaxCutInstance, DualRailReadout]
):
    """Reversible dual-rail MassAction compiler compatible with 3-XORSAT and Max-Cut."""

    def __init__(self, name: str = "toy_dual_rail") -> None:
        self.name = name

    def build(
        self, instance: XORSAT3Instance | MaxCutInstance
    ) -> MolecularSystem[DualRailReadout]:
        """Compile a binary problem instance into reversible variable pairs."""
        net, sat_readout = make_simple_binary_network(n_vars=instance.n_vars)
        x0 = dict.fromkeys(net.species, 5.0)
        return MolecularSystem(
            network=net,
            x0=x0,
            readout=DualRailReadout(var_species=sat_readout.var_species),
        )


class ToyMassActionColoringCompiler(Submission[GraphColoringInstance, OneHotReadout]):
    """Reversible cyclic MassAction compiler for Graph k-Coloring instances."""

    def __init__(self, name: str = "toy_coloring") -> None:
        self.name = name

    def build(self, instance: GraphColoringInstance) -> MolecularSystem[OneHotReadout]:
        """Compile a Graph Coloring instance into cyclic k-state species per vertex."""
        groups = tuple(
            tuple(f"v{i}_c{c}" for c in range(instance.n_colors))
            for i in range(instance.n_vars)
        )
        reactions: list[stx.Reaction] = []
        x0: dict[str, float] = {}
        for group in groups:
            for c_idx in range(instance.n_colors):
                src = group[c_idx]
                dst = group[(c_idx + 1) % instance.n_colors]
                reactions.append(
                    stx.Reaction(f"{src} -> {dst}", stx.kinetics.MassAction(k=1.0))
                )
                x0[src] = 4.0
        return MolecularSystem(
            network=stx.ReactionNetwork(reactions),
            x0=x0,
            readout=OneHotReadout(var_species=groups),
        )


class ToyMassActionSubgraphIsoCompiler(Submission[SubgraphIsoInstance, OneHotReadout]):
    """Reversible cyclic MassAction compiler for Subgraph Isomorphism instances."""

    def __init__(self, name: str = "toy_subgraph_iso") -> None:
        self.name = name

    def build(self, instance: SubgraphIsoInstance) -> MolecularSystem[OneHotReadout]:
        """Compile a Subgraph Iso instance into cyclic target-state species per pattern vertex."""
        groups = tuple(
            tuple(f"p{u}_t{v}" for v in range(instance.n_target))
            for u in range(instance.n_pattern)
        )
        reactions: list[stx.Reaction] = []
        x0: dict[str, float] = {}
        for group in groups:
            for t_idx in range(instance.n_target):
                src = group[t_idx]
                dst = group[(t_idx + 1) % instance.n_target]
                reactions.append(
                    stx.Reaction(f"{src} -> {dst}", stx.kinetics.MassAction(k=1.0))
                )
                x0[src] = 4.0
        return MolecularSystem(
            network=stx.ReactionNetwork(reactions),
            x0=x0,
            readout=OneHotReadout(var_species=groups),
        )


class ToyMassActionHamiltonianPathCompiler(
    Submission[HamiltonianPathInstance, OneHotReadout]
):
    """Reversible cyclic MassAction compiler for Hamiltonian Path instances."""

    def __init__(self, name: str = "toy_hamiltonian_path") -> None:
        self.name = name

    def build(
        self, instance: HamiltonianPathInstance
    ) -> MolecularSystem[OneHotReadout]:
        """Compile a Hamiltonian Path instance into cyclic vertex species per step."""
        groups = tuple(
            tuple(f"s{t}_v{v}" for v in range(instance.n_vars))
            for t in range(instance.n_vars)
        )
        reactions: list[stx.Reaction] = []
        x0: dict[str, float] = {}
        for group in groups:
            for v_idx in range(instance.n_vars):
                src = group[v_idx]
                dst = group[(v_idx + 1) % instance.n_vars]
                reactions.append(
                    stx.Reaction(f"{src} -> {dst}", stx.kinetics.MassAction(k=1.0))
                )
                x0[src] = 4.0
        return MolecularSystem(
            network=stx.ReactionNetwork(reactions),
            x0=x0,
            readout=OneHotReadout(var_species=groups),
        )
