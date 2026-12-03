# Architecture & Invariants

## End-to-End Pipeline

Every benchmark run follows the same staged flow, whether invoked via the Python API or CLI:

```
ProblemInstance
  │
  ▼  Submission.build(instance)
MolecularSystem (network, x0, readout)
  │
  ▼  validate_system(system, problem, instance, ValidationConfig)
canonical x0 array
  │
  ▼  simulate_system(system_or_net, ..., SimConfig)   [DirectMethod, vmapped]
stx.SimulationResults + SimStats
  │
  ├──▶ Decoder.decode(results, readout, key, T) ──▶ DecodedBatch
  │                                                    │
  │                                                    ▼  Problem.evaluate_batch
  │                                                BatchEvaluation
  │                                                    │
  │                                                    ▼  build_instance_report
  └──▶ custom observables (optional, direct API)   InstanceReport ──▶ BenchmarkReport
```

## 4-Level Execution Hierarchy

```
Problem                  Problem family & scoring rules (e.g. SAT3Problem)
 └── BenchmarkSuite      Homogeneous collection of instances (iterated in Python)
      └── ProblemInstance   1 concrete problem -> 1 MolecularSystem (JITted per network)
           └── n_replicates Independent SSA trajectories (vmapped via eqx.filter_vmap)
```

- **Across instances:** a Python loop, because compiled CRNs for distinct problem instances typically differ in species counts, reaction graphs, or stoichiometry. `@eqx.filter_jit` is defined locally inside `simulate_system` so XLA compilation caches do not grow without bound across topologies.
- **Within an instance:** all `n_replicates` trajectories run in parallel on CPU or GPU via `eqx.filter_vmap`, optionally chunked by `SimConfig.replicate_batch_size` to bound peak device memory.

## Key Design Invariants

- **Deterministic JAX RNGs:** No NumPy global RNG is used during simulation or decoding. `evaluate_submission` derives per-instance keys with `jax.random.fold_in(base_key, idx)`, and `simulate_system` splits keys across replicates with `jax.random.split`.
- **Trajectory vs. endpoint dispatch:**
  - When `SimConfig.save_trajectory=False` and `decoder.requires_trajectory=False`, `simulate_system` calls `stx.faststochsimsolve` (`results.x` has 2 timepoints `[0, T]`, `results.reactions is None`).
  - When either flag is `True`, it calls `stx.stochsimsolve(..., save_trajectory=True)` (`max_steps + 1` timepoints, `results.reactions` recorded).
- **Propensities & interpolation:** `SimConfig.save_propensities` defaults to `False`. In `stochastix`, `results.interpolate(t_grid)` defaults to kernel smoothing that requires propensities, so trajectory decoders must pass `time_kernel_bw=0` unless propensities are explicitly requested.
- **Custom `stochastix` kinetics:** Subclasses of `stochastix.kinetics.AbstractKinetics` must set `self._requires_species = ()` in `__init__` for compatibility with `stochastix` 0.3.x.
- **Scoring & TTS99:**
  - Invalid / abstained assignments (`DecodedBatch.valid == False`) count as `0` in `solve_rate` and `mean_score`, while `mean_score_valid` averages only over valid entries.
  - `TTS99` scales per-run time by `T` when `replicate_ids` maps assignments back to individual replicates, or by `n_replicates * T` for ensemble-pooled decoders (`replicate_ids=None`).
- **Strict JSON reports:** Suites and `BenchmarkReport`s serialize strictly via `json(..., allow_nan=False)` (finite numbers only; raw simulation tensors are never stored inside `BenchmarkReport`).
