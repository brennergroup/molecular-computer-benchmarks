# `mcb` Library Documentation

`mcb` (Molecular Computer Benchmarks) evaluates stochastic chemical reaction network (CRN) solvers on NP-hard problems. It is built on `jax`, `equinox`, and `stochastix` (`DirectMethod`).

## Orientation Guides

- [Architecture](architecture.md) — pipeline stages, 4-level execution hierarchy, RNG & simulation invariants, and scoring rules.
- [Abstractions](abstractions.md) — core data types, `abc.ABC` extension points, built-in implementations, and contract helpers.
- [Workflows](workflows.md) — suite evaluation, trained/fixed CRNs, decoupled simulation for custom observables, and adding extensions.

## Package Layout

| Path | Responsibility |
| :--- | :--- |
| `mcb/types.py` | Immutable configs, system container, batch results, and report dataclasses |
| `mcb/submissions/` | `Submission`, `NetworkSubmission`, `FunctionSubmission`, dynamic `load_submission` |
| `mcb/problems/` | `Problem`, `ProblemInstance`, `ReadoutSpec`, `BenchmarkSuite`, 3-SAT, 3-XORSAT, Max-Cut, Graph Coloring, Subgraph Isomorphism, Hamiltonian Path |
| `mcb/validation/` | Structural, propensity, readout, and resource-limit checks (`validate_system`) |
| `mcb/simulation/` | `DirectMethod` JAX runner (`simulate_system` with `vmap` + chunking) |
| `mcb/decoding/` | `Decoder`, `SoftDecoder`, `Discretizer`, binary & categorical decoders, and registry |
| `mcb/evaluation/` | `evaluate_submission`, `evaluate_results`, `build_instance_report`, `build_benchmark_report` |
| `mcb/io/` | JSON serialization for suites and reports (`allow_nan=False`) |
| `mcb/testing/` | Public contract checks (`check_*_contract`) and `ContractError` |
| `mcb/cli.py` | `mcb` CLI (`eval`, `generate-suite`, `list-decoders`) |
| `examples/` | Runnable CRN compilers, custom `AbstractKinetics`, custom decoders, quickstart script |
