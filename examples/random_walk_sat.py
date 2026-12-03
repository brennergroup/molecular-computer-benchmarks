"""Baseline random-walk MassAction 3-SAT compiler example.

Each variable ``i`` is represented by a reversible pair ``x{i}_T <-> x{i}_F``
with equal forward and backward rates, serving as a minimal random-guessing
baseline for ``mcb``.
"""

from __future__ import annotations

import stochastix as stx

from mcb.problems.sat3 import SAT3Instance, SAT3Readout
from mcb.submissions.base import CRNCompiler
from mcb.types import MolecularSystem


class RandomWalkSATCompiler(CRNCompiler[SAT3Instance, SAT3Readout]):
    """Minimal reversible MassAction CRN performing unbiased random flips."""

    def __init__(
        self,
        k_flip: float = 1.0,
        n_copies: int = 1,
        init_true: int = 0,
        name: str = "random_walk_sat",
    ) -> None:
        if k_flip <= 0.0:
            raise ValueError(f"k_flip must be > 0, got {k_flip!r}")
        if n_copies < 1:
            raise ValueError(f"n_copies must be >= 1, got {n_copies!r}")
        if not (0 <= init_true <= n_copies):
            raise ValueError(f"init_true must be in [0, {n_copies}], got {init_true!r}")
        self.k_flip = float(k_flip)
        self.n_copies = int(n_copies)
        self.init_true = int(init_true)
        self.name = name

    def compile(self, instance: SAT3Instance) -> MolecularSystem[SAT3Readout]:
        """Compile a 3-SAT instance into independent reversible variable pairs."""
        pairs = tuple((f"x{i}_T", f"x{i}_F") for i in range(1, instance.n_vars + 1))
        reactions: list[stx.Reaction] = []
        x0: dict[str, float] = {}
        init_false = self.n_copies - self.init_true

        for t_name, f_name in pairs:
            reactions.append(
                stx.Reaction(
                    f"{f_name} -> {t_name}",
                    stx.kinetics.MassAction(k=self.k_flip),
                )
            )
            reactions.append(
                stx.Reaction(
                    f"{t_name} -> {f_name}",
                    stx.kinetics.MassAction(k=self.k_flip),
                )
            )
            x0[t_name] = float(self.init_true)
            x0[f_name] = float(init_false)

        return MolecularSystem(
            network=stx.ReactionNetwork(reactions),
            x0=x0,
            readout=SAT3Readout(var_species=pairs),
        )
