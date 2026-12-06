# Major Workflows

## 1. Standard Suite Evaluation (Python API & CLI)

Use `evaluate_submission` to run the full pipeline across a `BenchmarkSuite` in O(1) memory per instance. Passing a list or dict of hard decoders simulates each instance **once** and scores every decoder on the same trajectories:

```python
import mcb
from examples.chemical_walksat import ChemicalWalkSATCompiler

suite = mcb.generate_random_3sat_suite(n_vars=5, alpha=3.0, n_instances=5, seed=0)
dec_final = mcb.FinalMajorityDecoder()
dec_tail = mcb.TailMeanRatioSoftDecoder().with_discretizer(
    mcb.BernoulliSampler(n_samples=4)
)

reports = mcb.evaluate_submission(
    submission=ChemicalWalkSATCompiler(),
    problem=mcb.SAT3Problem(),
    suite=suite,
    decoder={"final": dec_final, "tail": dec_tail},  # or pass a single Decoder
    sim_config=mcb.SimConfig(T=30.0, max_steps=500, n_replicates=16, sim_seed=0),
)
```

Equivalent CLI subcommands:
- `uv run mcb eval <problem|suite> --submission path.py:Symbol ...` — run full benchmark (inline problem generation or `suite --suite-file ...`) and optionally save JSON (`--output`); pass `--dry-run` to build and validate without simulating.
- `uv run mcb generate-suite <problem> ...` — freeze a random suite to JSON (`eval suite --suite-file` to reuse).
- `uv run mcb list-decoders` — list registered built-in hard and soft decoders.

## 2. Evaluating Trained or Fixed Networks

Wrap a trained `stochastix.ReactionNetwork` whose topology is fixed across instances using `mcb.NetworkSubmission`:

```python
submission = mcb.NetworkSubmission(
    network=trained_net,
    readout=readout,
    x0=encode_x0,  # callable (instance) -> dict/array, or a static initial state
    name="trained_crn",
)
report = mcb.evaluate_submission(submission, mcb.SAT3Problem(), suite, dec_final)
```

For a single problem instance without a `Submission` or `BenchmarkSuite`, construct a `mcb.MolecularSystem` directly and use the decoupled simulation/evaluation primitives below.

## 3. Decoupled Simulation & Custom Observables

To inspect raw `stx.SimulationResults` (e.g., compute entropy production rate, plot trajectories, or iterate over decoders interactively), call `simulate_system` and `evaluate_results` directly:

```python
cfg = mcb.SimConfig(
    T=30.0, max_steps=500, n_replicates=16, save_trajectory=True, save_propensities=True
)
system = submission.build(instance)  # or MolecularSystem(trained_net, x0, readout)
mcb.validate_system(system, problem, instance)

results, sim_stats = mcb.simulate_system(system, cfg)
# Custom observables on raw stochastix arrays: results.x, results.t, results.reactions, results.propensities
# epr = eqx.filter_vmap(stx.analysis.thermo.entropy_production_rate, in_axes=(None, 0))(system.network, results)

rep = mcb.evaluate_results(
    results, system.readout, problem, instance, dec_final, cfg, sim_stats
)
# When looping manually across a suite, assemble a BenchmarkReport via:
# bench = mcb.build_benchmark_report(instance_reports, problem_name=..., suite_name=..., submission_name=..., decoder_name=..., sim_config=cfg)
```

`evaluate_results` also accepts raw `stx.stochsimsolve(...)` outputs directly (`sim_stats=None` infers summary stats automatically).

## 4. Implementing & Verifying Custom Extensions

1. Subclass the relevant ABC (`mcb.Submission`, `mcb.Decoder`, `mcb.SoftDecoder`, `mcb.Discretizer`, `mcb.Problem`, `mcb.ProblemInstance`, `mcb.ReadoutSpec`).
2. Run the corresponding contract helper (`mcb.check_*_contract`) before full benchmarking.
3. Pass instances directly in Python or reference them on the CLI as `path/to/file.py:ClassName`.
