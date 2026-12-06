# `mcb` — Molecular Computer Benchmarks

A benchmark library and CLI for evaluating stochastic chemical reaction network (CRN) solvers on NP-hard problems, built on `jax` and `stochastix` (`DirectMethod`).

## Setup

```bash
uv sync --extra cuda12   # CUDA 12 GPU + CPU environment (recommended)
# or: uv sync            # CPU-only environment
```

## Documentation

High-level orientation guides (for humans and coding agents) live in [`docs/`](docs/README.md):

- [Overview & Package Layout](docs/README.md)
- [Architecture & Invariants](docs/architecture.md)
- [Core Abstractions & Extension Points](docs/abstractions.md)
- [Major Workflows](docs/workflows.md)

## Quickstart: Python API vs. Equivalent CLI

Both interfaces run the exact same pipeline (build → validate → simulate → decode → evaluate → JSON report) and produce identical results for the same seeds.

### Python API

```python
import mcb
from examples.chemical_walksat import ChemicalWalkSATCompiler

# 1. Generate (or load) a 3-SAT benchmark suite
suite = mcb.generate_random_3sat_suite(n_vars=5, alpha=3.0, n_instances=5, seed=0)

# 2. Pick a hard decoder, or compose a soft decoder + discretizer
decoder = mcb.FinalMajorityDecoder()
# Soft + discretizer alternative:
# decoder = mcb.SoftToHardDecoder(
#     mcb.TailMeanRatioSoftDecoder(),
#     mcb.BernoulliSampler(n_samples=4),
# )
# Or pass multiple decoders to evaluate on the same simulations:
# reports = mcb.evaluate_submission(..., decoder=[decoder, mcb.TailMeanRatioSoftDecoder().with_discretizer(mcb.ThresholdDiscretizer())])

# 3. Evaluate a Submission (compiler, trained NetworkSubmission, or FunctionSubmission(fn))
report = mcb.evaluate_submission(
    submission=ChemicalWalkSATCompiler(),
    problem=mcb.SAT3Problem(),
    suite=suite,
    decoder=decoder,
    sim_config=mcb.SimConfig(T=30.0, max_steps=500, n_replicates=16, sim_seed=0),
    validation_config=mcb.ValidationConfig(allow_custom_kinetics=True),
)

print(report.summary)
mcb.save_report(report, "report.json")
```

### Equivalent CLI Command

```bash
uv run mcb eval 3sat \
  --submission examples/chemical_walksat.py:ChemicalWalkSATCompiler \
  --n-vars 5 --alpha 3.0 --n-instances 5 --suite-seed 0 \
  --n-replicates 16 --T 30.0 --max-steps 500 --sim-seed 0 \
  --decoder final_majority \
  --output report.json
```

To use the soft + sampling decoder from the CLI instead:

```bash
uv run mcb eval 3sat \
  --submission examples/chemical_walksat.py:ChemicalWalkSATCompiler \
  --n-vars 5 --alpha 3.0 --n-instances 5 --suite-seed 0 \
  --n-replicates 16 --T 30.0 --max-steps 500 --sim-seed 0 \
  --decoder tail_mean_ratio --discretizer sample --n-decode-samples 4 \
  --output report.json
```

### Other CLI Commands & Examples

- `uv run mcb list-decoders` — list built-in hard and soft decoders.
- `uv run mcb generate-suite 3sat --n-vars 5 --alpha 3.0 --n-instances 5 --output suite.json` — save a frozen random suite JSON (use with `mcb eval suite --suite-file suite.json`).
- `uv run mcb eval 3sat --submission examples/chemical_walksat.py:ChemicalWalkSATCompiler --dry-run` — validate built CRNs without simulating.
- See [`examples/README.md`](examples/README.md) and [`examples/run_quickstart.py`](examples/run_quickstart.py) for `MassAction`, custom `AbstractKinetics`, and custom decoder examples.

## Trained Networks & Direct Trajectory Access

To evaluate a fixed/trained `stochastix.ReactionNetwork` across a suite where each instance sets the initial concentrations (or other inputs), wrap it with `mcb.NetworkSubmission`:

```python
submission = mcb.NetworkSubmission(
    network=trained_network,
    readout=readout,
    x0=encode_x0,  # callable (instance) -> dict/array, or a static initial state
    name="trained_crn",
)
reports = mcb.evaluate_submission(
    submission=submission,
    problem=mcb.SAT3Problem(),
    suite=suite,
    decoder={"final": dec_a, "tail": dec_b},  # simulate once, score both decoders
    sim_config=mcb.SimConfig(T=30.0, max_steps=500, n_replicates=16),
)
```

For full control over raw `stx.SimulationResults` (e.g., logging custom per-trajectory observables such as entropy production rate, or reusing one simulation run interactively), call `mcb.simulate_system` and `mcb.evaluate_results` directly:

```python
cfg = mcb.SimConfig(
    T=30.0, max_steps=500, n_replicates=16, save_trajectory=True, save_propensities=True
)
system = mcb.MolecularSystem(network=trained_network, x0=x0, readout=readout)
mcb.validate_system(system, problem, instance)

results, sim_stats = mcb.simulate_system(system, cfg)
# Compute custom observables directly from results (x, t, reactions, propensities):
# epr = eqx.filter_vmap(stx.analysis.thermo.entropy_production_rate, in_axes=(None, 0))(system.network, results)

rep_a = mcb.evaluate_results(
    results, system.readout, problem, instance, dec_a, cfg, sim_stats
)
rep_b = mcb.evaluate_results(
    results, system.readout, problem, instance, dec_b, cfg, sim_stats
)
```

## Implementing & Verifying Custom Components

Subclass the `mcb` abstract base classes and verify them with the built-in contract helpers before running full benchmarks:

- **Submissions:** subclass `mcb.Submission` (or use `mcb.NetworkSubmission` / `mcb.FunctionSubmission(fn)`) and check with `mcb.check_submission_contract(submission)`.
- **Decoders & Discretizers:** subclass `mcb.Decoder`, `mcb.SoftDecoder` (compose via `soft_dec.with_discretizer(disc)`), or `mcb.Discretizer` and check with `mcb.check_decoder_contract`, `mcb.check_soft_decoder_contract`, or `mcb.check_discretizer_contract`.
- **Problems & Readouts:** subclass `mcb.Problem`, `mcb.ProblemInstance`, and `mcb.ReadoutSpec` (or `mcb.BinaryPairReadout` / `mcb.CategoricalReadout`) and check with `mcb.check_problem_contract(problem, instance, system)`.

```python
import mcb
from examples.chemical_walksat import ChemicalWalkSATCompiler
from examples.custom_decoder import EnsembleMeanSoftDecoder, TailMajorityHardDecoder

mcb.check_submission_contract(ChemicalWalkSATCompiler())
mcb.check_soft_decoder_contract(EnsembleMeanSoftDecoder())
mcb.check_decoder_contract(TailMajorityHardDecoder())
```
