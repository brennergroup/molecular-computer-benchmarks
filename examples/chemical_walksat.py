"""Clause-driven MassAction chemical WalkSAT compiler example.

Uses single-molecule dual-rail encoding (``x{i}_T + x{i}_F = 1``). For every
3-SAT clause ``(l1, l2, l3)``, the violated-literal species ``v1 + v2 + v3``
catalyze a random single-literal flip via three trimolecular MassAction
reactions. When ``k_noise == 0.0``, any satisfying assignment has zero
violated clauses and becomes a true absorbing state of the CRN.
"""

from __future__ import annotations

import stochastix as stx

from mcb.problems.sat3 import SAT3Instance, SAT3Readout
from mcb.submissions.base import CRNCompiler
from mcb.types import MolecularSystem


class ChemicalWalkSATCompiler(CRNCompiler[SAT3Instance, SAT3Readout]):
    """Pure MassAction trimolecular chemical WalkSAT CRN compiler."""

    def __init__(
        self,
        k_clause: float = 1.0,
        k_noise: float = 0.0,
        name: str = "chemical_walksat",
    ) -> None:
        if k_clause <= 0.0:
            raise ValueError(f"k_clause must be > 0, got {k_clause!r}")
        if k_noise < 0.0:
            raise ValueError(f"k_noise must be >= 0, got {k_noise!r}")
        self.k_clause = float(k_clause)
        self.k_noise = float(k_noise)
        self.name = name

    def compile(self, instance: SAT3Instance) -> MolecularSystem[SAT3Readout]:
        """Compile a 3-SAT instance into clause-violation flip reactions."""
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
                        stx.kinetics.MassAction(k=self.k_clause),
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
            # Ensure isolated variables in sparse instances remain in network.species.
            for t_name, f_name in pairs:
                if t_name not in used_species or f_name not in used_species:
                    reactions.append(
                        stx.Reaction(
                            f"{f_name} -> {t_name}",
                            stx.kinetics.MassAction(k=0.0),
                        )
                    )
                    used_species.update((t_name, f_name))

        x0: dict[str, float] = {}
        for t_name, f_name in pairs:
            x0[t_name] = 0.0
            x0[f_name] = 1.0

        return MolecularSystem(
            network=stx.ReactionNetwork(reactions),
            x0=x0,
            readout=SAT3Readout(var_species=pairs),
        )
