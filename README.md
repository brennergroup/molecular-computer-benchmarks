# `mcb` — Molecular Computer Benchmarks

A benchmark library and CLI for evaluating stochastic chemical reaction network (CRN) solvers on NP-hard problems, built on `jax` and `stochastix` (`DirectMethod`).

## Setup

```bash
uv sync --extra cuda12   # CUDA 12 GPU + CPU environment (recommended)
# or: uv sync            # CPU-only environment
```

## Quickstart: Python API vs. Equivalent CLI

Both interfaces run the exact same pipeline (compile → validate → simulate → decode → evaluate → JSON report) and produce identical results for the same seeds.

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
# Or resolve by name / file path:
# decoder = mcb.resolve_decoder("tail_mean_ratio", discretizer="sample", n_samples=4)

# 3. Evaluate a CRNCompiler class (or wrap any callable with mcb.FunctionCompiler(fn))
report = mcb.evaluate_submission(
    compiler=ChemicalWalkSATCompiler(),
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
uv run mcb eval \
  --submission examples/chemical_walksat.py:ChemicalWalkSATCompiler \
  --n-vars 5 --alpha 3.0 --n-instances 5 --suite-seed 0 \
  --n-replicates 16 --T 30.0 --max-steps 500 --sim-seed 0 \
  --decoder final_majority \
  --output report.json
```

To use the soft + sampling decoder from the CLI instead:

```bash
uv run mcb eval \
  --submission examples/chemical_walksat.py:ChemicalWalkSATCompiler \
  --n-vars 5 --alpha 3.0 --n-instances 5 --suite-seed 0 \
  --n-replicates 16 --T 30.0 --max-steps 500 --sim-seed 0 \
  --decoder tail_mean_ratio --discretizer sample --n-decode-samples 4 \
  --output report.json
```

### Other CLI Commands & Examples

- `uv run mcb list-decoders` — list built-in hard and soft decoders.
- `uv run mcb generate-suite --n-vars 5 --alpha 3.0 --n-instances 5 --output suite.json` — save a frozen random 3-SAT suite JSON (use with `--suite-file suite.json`).
- `uv run mcb validate --submission examples/chemical_walksat.py:ChemicalWalkSATCompiler` — validate compiled CRNs without simulating.
- See [`examples/README.md`](examples/README.md) and [`examples/run_quickstart.py`](examples/run_quickstart.py) for `MassAction`, custom `AbstractKinetics`, and custom decoder examples.

## Implementing & Verifying Custom Components

Subclass the `mcb` abstract base classes and verify them with the built-in contract helpers before running full benchmarks:

- **Submissions:** subclass `mcb.CRNCompiler` (or wrap a callable with `mcb.FunctionCompiler(fn)`) and check with `mcb.check_compiler_contract(compiler)`.
- **Decoders & Discretizers:** subclass `mcb.Decoder`, `mcb.SoftDecoder` (compose via `soft_dec.with_discretizer(disc)`), or `mcb.Discretizer` and check with `mcb.check_decoder_contract`, `mcb.check_soft_decoder_contract`, or `mcb.check_discretizer_contract`.
- **Problems & Readouts:** subclass `mcb.Problem`, `mcb.ProblemInstance`, and `mcb.ReadoutSpec` (or `mcb.BinaryPairReadout`) and check with `mcb.check_problem_contract(problem, instance, system)`.

```python
import mcb
from examples.chemical_walksat import ChemicalWalkSATCompiler
from examples.custom_decoder import EnsembleMeanSoftDecoder, TailMajorityHardDecoder

mcb.check_compiler_contract(ChemicalWalkSATCompiler())
mcb.check_soft_decoder_contract(EnsembleMeanSoftDecoder())
mcb.check_decoder_contract(TailMajorityHardDecoder())
```
