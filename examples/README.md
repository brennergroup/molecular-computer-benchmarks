# `mcb` Examples

Runnable examples illustrating how to write custom CRN submissions, custom
`stochastix.kinetics.AbstractKinetics`, custom decoders, and Python/CLI
evaluations with `mcb`.

## Files

- [`random_walk_sat.py`](random_walk_sat.py): Minimal reversible `MassAction`
  baseline (`x{i}_T <-> x{i}_F`).
- [`chemical_walksat.py`](chemical_walksat.py): Trimolecular `MassAction`
  chemical WalkSAT solver with absorbing states at satisfying assignments.
- [`custom_kinetics_sat.py`](custom_kinetics_sat.py): Multi-copy WalkSAT using
  custom `CooperativeHillKinetics` (`AbstractKinetics` subclass).
- [`custom_decoder.py`](custom_decoder.py): Custom `EnsembleMeanSoftDecoder`
  (ensemble-pooled soft decoder) and `TailMajorityHardDecoder` (trajectory
  decoder calling `results.interpolate(..., time_kernel_bw=0)`).
- [`run_quickstart.py`](run_quickstart.py): End-to-end Python comparison script.

## Quick Commands

Run the Python quickstart comparison:

```bash
JAX_PLATFORMS=cpu uv run python examples/run_quickstart.py
```

Validate and evaluate via the CLI (`mcb`):

```bash
JAX_PLATFORMS=cpu uv run mcb validate \
  --submission examples/chemical_walksat.py:ChemicalWalkSATCompiler \
  --n-vars 5 --alpha 3.0 --n-instances 3

JAX_PLATFORMS=cpu uv run mcb eval \
  --submission examples/chemical_walksat.py:ChemicalWalkSATCompiler \
  --n-vars 5 --alpha 3.0 --n-instances 5 \
  --n-replicates 16 --T 30.0 --max-steps 500 \
  --decoder final_majority

JAX_PLATFORMS=cpu uv run mcb eval \
  --submission examples/custom_kinetics_sat.py:HillWalkSATCompiler \
  --n-vars 5 --alpha 3.0 --n-instances 3 \
  --n-replicates 8 --T 10.0 --max-steps 300 \
  --decoder examples/custom_decoder.py:EnsembleMeanSoftDecoder \
  --discretizer threshold
```
