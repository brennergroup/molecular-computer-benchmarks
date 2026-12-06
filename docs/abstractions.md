# Core Abstractions & Extension Points

All user-facing extension points are plain `abc.ABC` classes (avoiding JAX PyTree/`eqx.Module` constraints on user plugins), backed by fail-fast runtime checks at pipeline boundaries and contract verifiers in `mcb.testing`.

## Submissions (`mcb.submissions`)

- **`Submission[InstanceT, ReadoutSpecT]`** *(ABC)* — defines `name: str` and `build(instance) -> MolecularSystem[ReadoutSpecT]`.
- **`NetworkSubmission(network, readout, x0, *, name, metadata=None)`** — concrete `Submission` for a fixed (e.g., trained) `stochastix.ReactionNetwork` applied across instances; `x0` can be a static state or a callable `encode_x0(instance)`.
- **`FunctionSubmission(fn, name=None)`** — adapter wrapping a plain callable `(instance) -> MolecularSystem` as a `Submission`.
- **`load_submission(spec)`** — loads a `Submission` class, instance, or callable from `'module:symbol'` or `'path/to/file.py:symbol'`.

## Problems, Readouts & Suites (`mcb.problems`)

- **`ProblemInstance`** *(ABC)* — single problem instance with non-empty `instance_id: str` and JSON-serializable `to_metadata()`.
- **`ReadoutSpec`** *(ABC)* — declares `species_names() -> tuple[str, ...]` linking a CRN to problem variables.
- **`BinaryPairReadout(ReadoutSpec)`** *(ABC)* — adds `extract(results) -> (x_true, x_false)` so binary decoders are decoupled from problem details. Concrete implementation: **`DualRailReadout`**.
- **`CategoricalReadout(ReadoutSpec)`** *(ABC)* — adds `extract(results) -> jax.Array` of shape `(..., n_timepoints, n_vars, n_classes)` for multi-class problems. Concrete implementation: **`OneHotReadout`**.
- **`Problem[InstanceT, SolutionT, ReadoutSpecT]`** *(ABC)* — defines `name: str`, `validate_readout(readout, network, instance)`, and `evaluate_batch(instance, assignments) -> BatchEvaluation`.
- **`BenchmarkSuite[InstanceT]`** — frozen collection `(name, problem_name, instances, metadata)` of instances from one problem family (`save_suite` / `load_suite` in `mcb.io` handle all built-in problems).
- **Built-in problems (`mcb.problems`):**
  - **3-SAT (`sat3`):** `SAT3Problem`, `SAT3Instance` (with DIMACS I/O), `SAT3Readout`, `generate_random_3sat_instance`, `generate_random_3sat_suite`.
  - **3-XORSAT (`xorsat3`):** `XORSAT3Problem`, `XORSAT3Instance`, `generate_random_3xorsat_instance`, `generate_random_3xorsat_suite`.
  - **Max-Cut (`maxcut`):** `MaxCutProblem`, `MaxCutInstance`, `exact_max_cut_value`, `generate_random_maxcut_instance`, `generate_random_maxcut_suite`.
  - **Graph k-Coloring (`graph_coloring`):** `GraphColoringProblem`, `GraphColoringInstance`, `generate_random_graph_coloring_instance`, `generate_random_graph_coloring_suite`.
  - **Subgraph Isomorphism (`subgraph_iso`):** `SubgraphIsoProblem`, `SubgraphIsoInstance` (non-induced and `induced=True`), `generate_random_subgraph_iso_instance`, `generate_random_subgraph_iso_suite`.
  - **Hamiltonian Path / Cycle (`hamiltonian_path`):** `HamiltonianPathProblem`, `HamiltonianPathInstance` (Adleman defaults: `directed=True`, `cycle=False`, pinned `start`/`end`), `generate_random_hamiltonian_path_instance`, `generate_random_hamiltonian_path_suite`.

## Decoders & Discretizers (`mcb.decoding`)

- **`Decoder[ReadoutSpecT, SolutionT]`** *(ABC)* — hard decoder: `name: str`, `requires_trajectory: bool = False`, and `decode(results, readout, *, key=None, T=None) -> DecodedBatch`.
- **`SoftDecoder[ReadoutSpecT]`** *(ABC)* — continuous decoder: `decode_probs(results, readout, *, T=None) -> jax.Array` in `[0, 1]`. Composes with any `Discretizer` via `.with_discretizer(discretizer)` or `SoftToHardDecoder(soft_decoder, discretizer)`.
- **`Discretizer[SolutionT]`** *(ABC)* — maps probability arrays to `(assignments, replicate_ids, valid)`.
- **Built-ins:** binary (`FinalMajorityDecoder`, `FinalRatioSoftDecoder`, `TailMeanRatioSoftDecoder`), categorical (`FinalArgmaxDecoder`, `FinalCategoricalRatioSoftDecoder`, `TailMeanCategoricalRatioSoftDecoder`), discretizers (`ThresholdDiscretizer`, `BernoulliSampler`, `ArgmaxDiscretizer`, `CategoricalSampler`), and registry helpers (`resolve_decoder`, `list_decoders`, `register_decoder`).

## Core Data & Config Types (`mcb.types`)

| Type | Role |
| :--- | :--- |
| `MolecularSystem` | Pairs a `stx.ReactionNetwork`, initial state `x0`, and `ReadoutSpec` |
| `SimConfig` | Horizon `T`, `max_steps`, `n_replicates`, `sim_seed`, `save_trajectory`, `save_propensities`, `replicate_batch_size` |
| `ValidationConfig` | Controls `allow_custom_kinetics`, `check_propensity_sanity`, `require_integer_x0`, and size/order caps |
| `SimStats` | Structural counts, `overflow_rate`, `mean_final_time`, `mean_steps`, `wall_time_s` |
| `DecodedBatch` | `assignments`, optional `replicate_ids`, `valid` mask, `probs`, `metadata` |
| `BatchEvaluation` | `is_solved`, `score`, and optional per-assignment `extra` metrics |
| `InstanceReport` / `BenchmarkReport` | Per-instance and suite-aggregated JSON-serializable reports |

## Contract Helpers (`mcb.testing`)

Verify custom components against the full `mcb` contract before running large sweeps (raise `ContractError` on violation):
- `check_submission_contract`
- `check_decoder_contract`
- `check_soft_decoder_contract`
- `check_discretizer_contract`
- `check_problem_contract`
