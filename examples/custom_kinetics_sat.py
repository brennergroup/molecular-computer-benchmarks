"""Custom AbstractKinetics example: cooperative Hill-kinetics 3-SAT solver.

Demonstrates how to define a JAX/Equinox-compatible ``AbstractKinetics``
subclass (setting ``self._requires_species = ()`` in ``__init__``) and use it
in a population-level multi-copy WalkSAT CRN.
"""

from __future__ import annotations

import equinox as eqx
import jax.numpy as jnp
import stochastix as stx

from mcb.problems.sat3 import SAT3Instance, SAT3Readout
from mcb.submissions.base import CRNCompiler
from mcb.types import MolecularSystem


class CooperativeHillKinetics(stx.kinetics.AbstractKinetics):
    """Cooperative Hill propensity over all required reactant species.

    Returns ``k * prod_{i: reactants[i] > 0} (x_i^hill / (half_sat^hill + x_i^hill))``,
    which evaluates strictly to ``0.0`` whenever any required reactant has count ``0``.
    """

    k: float
    half_sat: float
    hill: float
    _requires_species: tuple[str, ...] = eqx.field(static=True)

    def __init__(
        self,
        k: float = 1.0,
        half_sat: float = 3.0,
        hill: float = 2.0,
    ) -> None:
        self.k = float(k)
        self.half_sat = float(half_sat)
        self.hill = float(hill)
        self._requires_species = ()

    def propensity_fn(
        self,
        x: jnp.ndarray,
        reactants: jnp.ndarray,
        t: float | None = None,
        volume: float = 1.0,
    ) -> jnp.ndarray:
        """Compute cooperative Hill propensity across required reactants."""
        del t, volume
        x_pos = jnp.maximum(x, 0.0)
        x_h = jnp.power(x_pos, self.hill)
        k_h = jnp.power(self.half_sat, self.hill)
        hill_term = x_h / (k_h + x_h)
        factors = jnp.where(reactants > 0, hill_term, 1.0)
        return self.k * jnp.prod(factors)

    def ode_rate_fn(
        self,
        x: jnp.ndarray,
        reactants: jnp.ndarray,
        t: float | None = None,
        volume: float = 1.0,
    ) -> jnp.ndarray:
        """Compute deterministic rate matching the Hill propensity."""
        return self.propensity_fn(x, reactants, t=t, volume=volume)


class HillWalkSATCompiler(CRNCompiler[SAT3Instance, SAT3Readout]):
    """Multi-copy 3-SAT CRN compiler using custom ``CooperativeHillKinetics``."""

    def __init__(
        self,
        n_copies: int = 10,
        k_clause: float = 5.0,
        half_sat: float = 3.0,
        hill: float = 2.0,
        k_noise: float = 0.05,
        name: str = "hill_walksat",
    ) -> None:
        if n_copies < 2:
            raise ValueError(f"n_copies must be >= 2, got {n_copies!r}")
        if k_clause <= 0.0:
            raise ValueError(f"k_clause must be > 0, got {k_clause!r}")
        if half_sat <= 0.0:
            raise ValueError(f"half_sat must be > 0, got {half_sat!r}")
        if hill <= 0.0:
            raise ValueError(f"hill must be > 0, got {hill!r}")
        if k_noise < 0.0:
            raise ValueError(f"k_noise must be >= 0, got {k_noise!r}")
        self.n_copies = int(n_copies)
        self.k_clause = float(k_clause)
        self.half_sat = float(half_sat)
        self.hill = float(hill)
        self.k_noise = float(k_noise)
        self.name = name

    def compile(self, instance: SAT3Instance) -> MolecularSystem[SAT3Readout]:
        """Compile a 3-SAT instance into cooperative Hill clause-flip reactions."""
        pairs = tuple((f"x{i}_T", f"x{i}_F") for i in range(1, instance.n_vars + 1))
        reactions: list[stx.Reaction] = []
        used_species: set[str] = set()

        for a, b, c in instance.clauses:
            lits = (int(a), int(b), int(c))
            viol = [f"x{lit}_F" if lit > 0 else f"x{-lit}_T" for lit in lits]
            sat = [f"x{lit}_T" if lit > 0 else f"x{-lit}_F" for lit in lits]
            lhs = " + ".join(viol)
            for idx in range(3):
                prod = list(viol)
                prod[idx] = sat[idx]
                reactions.append(
                    stx.Reaction(
                        f"{lhs} -> {' + '.join(prod)}",
                        CooperativeHillKinetics(
                            k=self.k_clause,
                            half_sat=self.half_sat,
                            hill=self.hill,
                        ),
                    )
                )
            used_species.update(viol)
            used_species.update(sat)

        if self.k_noise > 0.0:
            for t_name, f_name in pairs:
                reactions.append(
                    stx.Reaction(
                        f"{f_name} -> {t_name}",
                        stx.kinetics.MassAction(k=self.k_noise),
                    )
                )
                reactions.append(
                    stx.Reaction(
                        f"{t_name} -> {f_name}",
                        stx.kinetics.MassAction(k=self.k_noise),
                    )
                )
                used_species.update((t_name, f_name))
        else:
            for t_name, f_name in pairs:
                if t_name not in used_species or f_name not in used_species:
                    reactions.append(
                        stx.Reaction(
                            f"{f_name} -> {t_name}",
                            stx.kinetics.MassAction(k=0.0),
                        )
                    )
                    used_species.update((t_name, f_name))

        init_true = float(self.n_copies // 2)
        init_false = float(self.n_copies - self.n_copies // 2)
        x0: dict[str, float] = {}
        for t_name, f_name in pairs:
            x0[t_name] = init_true
            x0[f_name] = init_false

        return MolecularSystem(
            network=stx.ReactionNetwork(reactions),
            x0=x0,
            readout=SAT3Readout(var_species=pairs),
        )
