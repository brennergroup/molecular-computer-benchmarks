# Implementation Plan: `mcb` (Molecular Computer Benchmarks)

## 1. Objective & Scope

Build `mcb`, a benchmark library and CLI for evaluating stochastic chemical reaction network (CRN) solutions to NP-hard problems, built on `jax` and `stochastix`.

### In Scope (v0.1)
- **Flat package layout**: `mcb/` directly at the repository root (installed in editable mode via `pyproject.toml`).
- **Problem**: Uniform random 3-SAT instances parameterized by `n_vars` and clause-to-variable ratio `alpha` (`n_clauses = max(1, round(alpha * n_vars))`), with no planted-solution or SAT filtering yet. Architecture stays generic so additional NP-hard problems (e.g., $k$-Coloring, Max-Cut, Independent Set) plug in without modifying simulation, decoding composition, metrics, or reporting.
- **Submissions**: A submission is a `CRNCompiler` (class or callable mapping a `ProblemInstance` → `MolecularSystem(network, x0, readout)`), supporting both `stochastix.kinetics.MassAction` and custom `stochastix.kinetics.AbstractKinetics`.
- **Simulation**: Exact stochastic simulation using `stochastix.DirectMethod()` only, vectorized across replicates via Equinox/JAX (`eqx.filter_vmap` + `eqx.filter_jit`).
- **Decoding**: Extensible decoding layer supporting **both hard decoders** (direct assignment) and **soft decoders** (per-variable probabilities composed with a `Discretizer`: threshold or stochastic sampling). Downstream evaluation depends **only** on hard assignments (`DecodedBatch.assignments`).
- **CLI-first interface**: `uv run mcb ...` with flags controlling suite generation/loading, replicates, simulation horizon, validation rules, decoding mode, and JSON report output.

### Out of Scope (for now)
- Planted or SAT-filtered 3-SAT generators.
- Alternative stochastic solvers (`TauLeaping`, `FirstReactionMethod`, differentiable solvers).
- Final research-specific SAT decoders (include minimal baseline binary decoders to prove and test every code path; user-specified decoders plug in cleanly later).

---

## 2. Environment, Tooling & Verified `stochastix` Gotchas

Verified directly against `/n/holylabs/LABS/brenner_lab/Users/fmottes/molecular-computer-benchmarks`:
- **Python**: `>=3.12` (current `.venv` is Python 3.14.10).
- **Installed core deps**: `jax==0.12.1` (with `jax[cuda12]` extra installed), `stochastix==0.3.1`, `equinox==0.13.8`, `numpy==2.5.5`.
- **CRITICAL `uv` rule**: `pyproject.toml` defines `[project.optional-dependencies] cuda12`, which is currently installed in `.venv`. **Always pass `--extra cuda12`** when syncing or adding dev packages (`uv add --dev --extra cuda12 pytest ruff` / `uv sync --extra cuda12`) so `uv` does not uninstall the CUDA JAX stack.
- **Linting / formatting**: `.pre-commit-config.yaml` enforces `ruff` and `ruff-format`, plus trailing-whitespace / EOF / YAML / TOML checks.
- **Git & Slurm rules** (`AGENTS.md`):
  - Commit after every meaningful unit of work on the assigned branch.
  - On CPU-only login nodes, run tests/CLI with `JAX_PLATFORMS=cpu uv run ...` to suppress CUDA plugin init warnings.
  - For optional GPU smoke tests on Slurm, use `-p gpu_test` (or `seas_gpu,gpu`) with `-c 1 --mem=8G`.

### Verified `stochastix` 0.3.1 & Equinox Gotchas (Must Follow)
1. **`x0` canonicalization & `np.ndarray` bug**:
   - Passing a `dict` `x0` to `stochsimsolve` / `faststochsimsolve` returns `results.x` as a `dict` instead of an array. Always convert `x0` into a 1D `jnp.ndarray` of shape `(n_species,)` before simulating.
   - `stx.pytree_to_state(np.array(...), species)` currently **raises `ValueError`** in `stochastix 0.3.1` (upstream bug on `np.ndarray`), and silently ignores extra unknown keys in a `dict`.
   - **Required fix**: Wrap canonicalization in a helper `canonicalize_x0(x0, species)` that:
     - If `isinstance(x0, dict)`: explicitly checks for both missing and unknown species keys before conversion.
     - If `isinstance(x0, np.ndarray)`: converts via `jnp.asarray(x0)` before passing to `stx.pytree_to_state`.
2. **`reactant_matrix` type & orientation**:
   - `network.reactant_matrix` and `network.stoichiometry_matrix` are **Python `list`s of lists** (NOT arrays), with shape **`(n_species, n_reactions)`** once converted via `np.asarray(...)`.
   - Per-reaction order is `np.asarray(network.reactant_matrix).sum(axis=0)` (axis `0`, NOT axis `1`).
3. **`interpolate()` requires `time_kernel_bw=0`**:
   - Calling `results.interpolate(t_grid)` with default `time_kernel_bw='adaptive'` **raises `ValueError`** whenever `save_propensities=False`.
   - Any forward decoder calling `results.interpolate(...)` **must pass `time_kernel_bw=0`**.
4. **Absorbing states & `results.t[:, -1]`**:
   - When a network reaches an absorbing state (all propensities = 0) before `T`, `results.t[:, -1]` equals the time of the *last reaction* (or `0.0` if zero reactions fired), **not `T`**, and `time_overflow` is `False`.
   - `results.interpolate(t_grid, time_kernel_bw=0)` clamps `t_grid` to `[t[0], t[-1]]` and forward-fills the final state, which is physically exact for absorbing states—provided `t_grid` is constructed from the protocol horizon `T` (passed into `decode(..., T=...)`).
5. **Exact batched shapes**:
   - `stx.faststochsimsolve(..., solver=stx.DirectMethod(), save_propensities=...)` vmapped over `R` keys:
     - `x`: `(R, 2, n_species)`, `t`: `(R, 2)`, `reactions`: `None`, `time_overflow`: `(R,)`, `species`: `tuple[str, ...]`.
   - `stx.stochsimsolve(..., solver=stx.DirectMethod(), save_trajectory=True, save_propensities=...)` vmapped over `R` keys:
     - `x`: `(R, max_steps + 1, n_species)`, `t`: `(R, max_steps + 1)`, `reactions`: `(R, max_steps)` (`-1` = padding), `time_overflow`: `(R,)`, `species`: `tuple[str, ...]`.
6. **Prevent XLA JIT cache leaks across instances**:
   - `ReactionNetwork.reactant_matrix` / `stoichiometry_matrix` are static Python lists in Equinox, so every distinct 3-SAT instance has a different static PyTree structure.
   - Define the `@eqx.filter_jit` batch runner **locally inside `simulate_system`** (reused across replicate chunks of that instance, then GC'd after the instance finishes) rather than as a module-level global JIT cache.
7. **Custom `AbstractKinetics` subclassing pattern (for tests & docs)**:
   - `AbstractKinetics` declares `_requires_species: tuple[str, ...] = eqx.field(static=True)` with no default. Subclasses with fields must define `__init__` setting `self._requires_species = ()` (matching `stx.kinetics.MassAction`) to avoid Python dataclass field-ordering errors.
8. **Dynamic plugin loading with `equinox.Module` / `dataclasses`**:
   - When loading a submission or decoder from a file path via `importlib.util.spec_from_file_location`, **register `sys.modules[mod_name] = module` BEFORE calling `spec.loader.exec_module(module)`** (required in Python 3.12+ for `dataclasses` and `equinox.Module` type-annotation resolution).

---

## 3. Repository Layout

```text
pyproject.toml                 # [build-system] hatchling, [project.scripts] mcb = "mcb.cli:main", pytest+ruff dev deps
mcb/
├── __init__.py                # Core exports (Stage 1), extended with high-level API (Stage 3)
├── types.py                   # Frozen dataclasses: MolecularSystem, configs, DecodedBatch, reports
├── problems/
│   ├── __init__.py
│   ├── base.py                # ProblemInstance, ReadoutSpec, Problem protocol, BenchmarkSuite
│   └── sat3.py                # SAT3Instance, SAT3Readout, SAT3Problem, random generator, DIMACS I/O
├── submissions/
│   ├── __init__.py
│   └── base.py                # CRNCompiler protocol, FunctionCompiler adapter, safe dynamic loader
├── validation/
│   ├── __init__.py
│   └── checks.py              # ValidationError, canonicalize_x0(), validate_system()
├── simulation/
│   ├── __init__.py
│   └── runner.py              # DirectMethod runner (fast vs trajectory, deterministic chunked vmap, SimStats)
├── decoding/
│   ├── __init__.py
│   ├── base.py                # BinaryPairReadout, Decoder, SoftDecoder, Discretizer, SoftToHardDecoder
│   ├── discretizers.py        # ThresholdDiscretizer, BernoulliSampler, ArgmaxDiscretizer, CategoricalSampler
│   ├── binary.py              # Reusable baseline binary-pair decoders (FinalMajority, FinalRatioSoft, TailMeanRatioSoft)
│   └── registry.py            # Built-in registry + dynamic path:symbol resolver
├── evaluation/
│   ├── __init__.py
│   ├── metrics.py             # Solve rate, unconditional/valid scores, overflow rate, fair TTS99
│   └── benchmark.py           # evaluate_submission() orchestrator (with per-instance seeded RNGs)
├── io/
│   ├── __init__.py
│   └── serialization.py       # JSON save/load for BenchmarkReport and SAT3 BenchmarkSuite
└── cli.py                     # CLI: `mcb eval`, `mcb validate`, `mcb list-decoders`, `mcb generate-suite`
tests/
├── conftest.py                # Shared fixtures & toy compilers (MassAction, custom AbstractKinetics, biased)
├── test_sat3.py
├── test_validation.py
├── test_simulation.py
├── test_decoding.py
├── test_evaluation.py
└── test_cli.py
```

---

## 4. Core Contracts & Interfaces (Stage 1 — Lock First)

All Stage 2 workstreams build strictly against these locked interfaces.

### 4.1 `mcb/types.py`
```python
@dataclass(frozen=True)
class MolecularSystem(Generic[ReadoutSpecT]):
    network: stx.ReactionNetwork
    x0: dict[str, float | int] | jax.Array | np.ndarray | Any
    readout: ReadoutSpecT
    metadata: dict[str, Any] = field(default_factory=dict)

@dataclass(frozen=True)
class SimConfig:
    T: float = 100.0
    max_steps: int = 100_000
    n_replicates: int = 64
    sim_seed: int = 0
    save_trajectory: bool = False          # auto-promoted to True if decoder.requires_trajectory
    save_propensities: bool = False
    replicate_batch_size: int | None = None

    def __post_init__(self) -> None:
        # Validate T > 0, max_steps >= 1, n_replicates >= 1,
        # and replicate_batch_size is None or >= 1.
        ...

@dataclass(frozen=True)
class ValidationConfig:
    allow_custom_kinetics: bool = True
    check_propensity_sanity: bool = True
    require_integer_x0: bool = False
    max_species: int | None = None
    max_reactions: int | None = None
    max_total_molecules: float | None = None
    max_reaction_order: int | None = None

@dataclass(frozen=True)
class SimStats:
    n_species: int
    n_reactions: int
    total_initial_molecules: float
    n_replicates: int
    overflow_rate: float
    mean_final_time: float
    mean_steps: float | None               # populated when trajectory/reactions are saved
    wall_time_s: float

@dataclass(frozen=True)
class DecodedBatch(Generic[SolutionT]):
    # Hard assignments ready for Problem.evaluate_batch().
    # Leading axis is always `n_assignments`. For 3-SAT: bool np.ndarray of shape (n_assignments, n_vars).
    assignments: SolutionT
    # Optional mapping from each assignment to source replicate index in [0, R);
    # None when the decoder pooled across replicates (ensemble decoding).
    replicate_ids: np.ndarray | None = None
    # Optional validity mask of shape (n_assignments,) bool; None means all True.
    valid: np.ndarray | None = None
    # Optional soft probabilities for diagnostics/logging (e.g., (R, n_vars) or (n_vars,)).
    probs: np.ndarray | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

@dataclass(frozen=True)
class BatchEvaluation:
    is_solved: np.ndarray                  # bool, shape (n_assignments,)
    score: np.ndarray                      # float in [0, 1], shape (n_assignments,)
    extra: dict[str, np.ndarray] = field(default_factory=dict)

@dataclass(frozen=True)
class InstanceReport:
    instance_id: str
    problem_metadata: dict[str, Any]
    sim_stats: SimStats
    n_assignments: int
    valid_rate: float
    solve_rate: float                      # unconditional: mean(valid & is_solved)
    mean_score: float                      # unconditional: mean(where(valid, score, 0.0))
    mean_score_valid: float | None         # conditional on valid==True (None if 0 valid)
    best_score: float                      # max score over valid assignments (0.0 if 0 valid)
    tts99: float | None                    # 99%-confidence time-to-solution; None if solve_rate == 0
    decoder_metadata: dict[str, Any] = field(default_factory=dict)
    extra: dict[str, Any] = field(default_factory=dict)

@dataclass(frozen=True)
class BenchmarkReport:
    problem_name: str
    suite_name: str
    submission_name: str
    decoder_name: str
    sim_config: SimConfig
    validation_config: ValidationConfig
    instance_reports: tuple[InstanceReport, ...]
    summary: dict[str, float | int | None]
```

### 4.2 `mcb/problems/base.py`
```python
@runtime_checkable
class ProblemInstance(Protocol):
    instance_id: str
    def to_metadata(self) -> dict[str, Any]: ...

@runtime_checkable
class ReadoutSpec(Protocol):
    def species_names(self) -> tuple[str, ...]: ...

@runtime_checkable
class Problem(Protocol[InstanceT, SolutionT, ReadoutSpecT]):
    name: str
    def validate_readout(
        self, readout: ReadoutSpecT, network: stx.ReactionNetwork, instance: InstanceT
    ) -> None: ...
    def evaluate_batch(
        self, instance: InstanceT, assignments: SolutionT
    ) -> BatchEvaluation: ...

@dataclass(frozen=True)
class BenchmarkSuite(Generic[InstanceT]):
    name: str
    problem_name: str
    instances: tuple[InstanceT, ...]
    metadata: dict[str, Any] = field(default_factory=dict)
```

### 4.3 `mcb/submissions/base.py`
```python
@runtime_checkable
class CRNCompiler(Protocol[InstanceT, ReadoutSpecT]):
    name: str
    def compile(self, instance: InstanceT) -> MolecularSystem[ReadoutSpecT]: ...
```
- `FunctionCompiler(fn, name=None)`: wraps any callable `(instance) -> MolecularSystem`.
- `load_symbol(spec: str) -> Any`:
  - Splits on the *last* `":"` (`module_or_path, attr_name = spec.rsplit(":", 1)`).
  - If `module_or_path` ends with `.py` or points to an existing file path: loads via `importlib.util.spec_from_file_location` with a unique hashed module name, **registers `sys.modules[mod_name] = module` before `exec_module`**, and returns `getattr(module, attr_name)`.
  - Otherwise imports via `importlib.import_module(module_or_path)` and returns `getattr(module, attr_name)`.
- `load_compiler(spec: str) -> CRNCompiler`:
  - Calls `obj = load_symbol(spec)`.
  - If `isinstance(obj, type)` (a class): instantiates `obj()`.
  - If `isinstance(obj, CRNCompiler)`: returns it directly.
  - If `callable(obj)`: wraps in `FunctionCompiler(obj, name=getattr(obj, "__name__", spec))`.
  - Otherwise raises `TypeError`.

### 4.4 `mcb/decoding/base.py`
Decoding operates in NumPy (`rng: np.random.Generator | None`) for zero JIT overhead and straightforward custom decoder authoring, while still passing the full `stx.SimulationResults` (so trajectory decoders can call `results.interpolate(..., time_kernel_bw=0)` directly).

```python
@runtime_checkable
class BinaryPairReadout(Protocol):
    def extract(
        self, results: stx.SimulationResults
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return (x_true, x_false), each of shape (..., n_timepoints, n_vars)."""
        ...

@runtime_checkable
class Decoder(Protocol[ReadoutSpecT, SolutionT]):
    name: str
    requires_trajectory: bool
    def decode(
        self,
        results: stx.SimulationResults,    # batched: (R, n_t, n_species)
        readout: ReadoutSpecT,
        *,
        rng: np.random.Generator | None = None,
        T: float | None = None,            # protocol horizon for trajectory decoders
    ) -> DecodedBatch[SolutionT]: ...

@runtime_checkable
class SoftDecoder(Protocol[ReadoutSpecT]):
    name: str
    requires_trajectory: bool
    def decode_probs(
        self,
        results: stx.SimulationResults,
        readout: ReadoutSpecT,
        *,
        T: float | None = None,
    ) -> np.ndarray: ...                   # float in [0, 1]; e.g. (R, n_vars) or (n_vars,)

@runtime_checkable
class Discretizer(Protocol[SolutionT]):
    name: str
    def discretize(
        self,
        probs: np.ndarray,
        *,
        rng: np.random.Generator | None = None,
    ) -> tuple[SolutionT, np.ndarray | None, np.ndarray | None]:
        """Returns (assignments, replicate_ids, valid_mask)."""
        ...
```
- `SoftToHardDecoder(soft_decoder, discretizer)` implements `Decoder`:
  - `name = f"{soft_decoder.name}+{discretizer.name}"`
  - `requires_trajectory = soft_decoder.requires_trajectory`
  - Calls `probs = soft_decoder.decode_probs(results, readout, T=T)` → `assignments, replicate_ids, valid = discretizer.discretize(probs, rng=rng)` → returns `DecodedBatch(assignments=assignments, replicate_ids=replicate_ids, valid=valid, probs=probs)`.

---

## 5. Detailed Workstream Specifications

### Workstream A — Packaging & Core Contracts (Stage 1)
**Owned files**: `pyproject.toml`, `mcb/__init__.py`, `mcb/types.py`, `mcb/problems/base.py`, `mcb/submissions/__init__.py`, `mcb/submissions/base.py`, `mcb/decoding/base.py`
- Update `pyproject.toml`:
  - Add `[build-system]` using `hatchling`:
    ```toml
    [build-system]
    requires = ["hatchling"]
    build-backend = "hatchling.build"

    [tool.hatch.build.targets.wheel]
    packages = ["mcb"]
    ```
  - Add `[project.scripts]`: `mcb = "mcb.cli:main"`.
  - Add `[tool.pytest.ini_options] testpaths = ["tests"]` and `[tool.ruff] target-version = "py312"`.
  - Install dev dependencies with `uv add --dev --extra cuda12 pytest ruff` (preserving `cuda12` extra!).
- Implement all locked dataclasses and protocols in Section 4.
- In Stage 1, `mcb/__init__.py` exports only the core contracts from `types.py`, `problems/base.py`, `submissions/base.py`, and `decoding/base.py` so `import mcb` succeeds immediately before Stages 2–3.

### Workstream B — Random 3-SAT Problem & Suite (Stage 2)
**Owned files**: `mcb/problems/__init__.py`, `mcb/problems/sat3.py`
- **`SAT3Instance`**:
  - Fields: `instance_id: str`, `n_vars: int`, `clauses: np.ndarray` (`int32`, shape `(n_clauses, 3)`, 1-based signed DIMACS literals `+k` / `-k`).
  - `__post_init__`: coerce `clauses` to a **read-only** `np.int32` array (`arr.flags.writeable = False`) so compilers cannot mutate benchmark instances; validate `n_vars >= 3`, `clauses.ndim == 2`, `clauses.shape[1] == 3`, all `1 <= |lit| <= n_vars`, and 3 distinct variable indices per clause.
  - Properties/methods: `n_clauses`, `alpha` (`n_clauses / n_vars`), `to_dimacs() -> str`, `from_dimacs(text, instance_id) -> SAT3Instance` (robust multi-line DIMACS parser skipping `c`/`%` lines), `to_metadata()`.
- **`SAT3Readout`** (implements both `ReadoutSpec` and `BinaryPairReadout`):
  - `var_species: tuple[tuple[str, str], ...]` (`(true_species, false_species)` for variable `0..n_vars-1`).
  - `species_names() -> tuple[str, ...]`.
  - `extract(results: stx.SimulationResults) -> tuple[np.ndarray, np.ndarray]`:
    - Requires `results.species is not None`.
    - Builds index arrays `true_idx`, `false_idx` from `results.species`, converts `x = np.asarray(results.x)`, and returns `(x[..., true_idx], x[..., false_idx])` — works identically for both unbatched `(n_t, S)` and batched `(R, n_t, S)`.
- **`SAT3Problem`**:
  - `name = "3sat"`.
  - `validate_readout(readout, network, instance)`: verifies `isinstance(readout, SAT3Readout)`, `len(readout.var_species) == instance.n_vars`, each entry is a pair of strings, every species is in `network.species`, and all `2 * n_vars` species are distinct (raises `ValueError` with clear reason on failure).
  - `evaluate_batch(instance, assignments)`:
    - Accepts array-like coercible to `bool` of shape `(n_assignments, n_vars)` (reject wrong ndim or `shape[1] != instance.n_vars`).
    - Handle `n_assignments == 0` and `n_clauses == 0` gracefully.
    - Vectorized NumPy check returning `BatchEvaluation(is_solved=..., score=clauses_satisfied / n_clauses, extra={"clauses_satisfied": clauses_satisfied})`.
- **Random 3-SAT Generators** (standard uniform random $F_3(n, m)$):
  - `generate_random_3sat_instance(n_vars: int, alpha: float, rng: np.random.Generator, instance_id: str) -> SAT3Instance`:
    - Validate `n_vars >= 3`, `alpha > 0`.
    - `n_clauses = max(1, round(alpha * n_vars))`.
    - Sample each clause independently (with replacement across clauses) by choosing 3 distinct variables from `1..n_vars` without replacement and multiplying each by an independent random sign in `{-1, +1}`.
  - `generate_random_3sat_suite(n_vars: int, alpha: float, n_instances: int, seed: int = 0, name: str | None = None) -> BenchmarkSuite[SAT3Instance]`:
    - Validate `n_instances >= 1`. Deterministic from `np.random.default_rng(seed)`.

### Workstream C — Validation Layer (Stage 2)
**Owned files**: `mcb/validation/__init__.py`, `mcb/validation/checks.py`
- `ValidationError(ValueError)`: raised for all validation failures (re-wrapping `ValueError` from `problem.validate_readout` or `pytree_to_state` as `ValidationError`).
- `canonicalize_x0(x0: Any, species: tuple[str, ...]) -> jax.Array`:
  - If `isinstance(x0, dict)`: check `missing = [s for s in species if s not in x0]` and `extra = sorted(set(x0.keys()) - set(species))`; raise `ValidationError` if either is non-empty.
  - If `isinstance(x0, np.ndarray)`: convert via `jnp.asarray(x0)` first (workaround for `stochastix 0.3.1` bug).
  - Call `stx.pytree_to_state(x0_conv, species)` and verify `x0_arr.shape == (len(species),)`.
- `validate_system(system: MolecularSystem, problem: Problem, instance: ProblemInstance, config: ValidationConfig = ValidationConfig()) -> jax.Array`:
  1. Verify `isinstance(system.network, stx.ReactionNetwork)`, `n_reactions > 0`, `n_species > 0`, and `math.isfinite(network.volume) and network.volume > 0`.
  2. Canonicalize `x0_arr = canonicalize_x0(system.x0, network.species)`; verify all finite and `>= 0`. If `config.require_integer_x0`, verify `jnp.all(x0_arr == jnp.floor(x0_arr))`.
  3. Call `problem.validate_readout(system.readout, network, instance)` (converting `ValueError`/`TypeError` to `ValidationError`).
  4. Kinetics allowlist: if `not config.allow_custom_kinetics`, check every reaction's kinetics is `isinstance(r.kinetics, stx.kinetics.MassAction)`.
  5. Propensity sanity check (if `config.check_propensity_sanity`):
     - Evaluate `props_x0 = network.propensity_fn(x0_arr, t=0.0)` and `props_zero = network.propensity_fn(jnp.zeros_like(x0_arr), t=0.0)`.
     - Verify both have shape `(network.n_reactions,)`, are finite, and `>= 0`.
     - Physicality check: for every reaction $j$ that requires reactants (`reactant_orders[j] > 0`, where `reactant_orders = np.asarray(network.reactant_matrix).sum(axis=0)`), verify `float(props_zero[j]) == 0.0` (catches buggy custom kinetics that fire with zero reactants and drive species counts negative, while still permitting 0-order synthesis reactions `-> X`).
  6. Resource budgets:
     - `max_species`: `network.n_species <= config.max_species`
     - `max_reactions`: `network.n_reactions <= config.max_reactions`
     - `max_total_molecules`: `float(jnp.sum(x0_arr)) <= config.max_total_molecules`
     - `max_reaction_order`: `int(np.max(reactant_orders)) <= config.max_reaction_order`
  - Returns `x0_arr`.

### Workstream D — Simulation Engine (Stage 2)
**Owned files**: `mcb/simulation/__init__.py`, `mcb/simulation/runner.py`
- `_concat_sim_results(chunks: list[stx.SimulationResults]) -> stx.SimulationResults`:
  - Explicitly concatenates `x`, `t`, `time_overflow` (and `propensities` / `reactions` when not `None`) along `axis=0`, preserving static `species = chunks[0].species`.
- `simulate_system(network: stx.ReactionNetwork, x0_arr: jax.Array, config: SimConfig, *, requires_trajectory: bool = False, key: jax.Array | None = None) -> tuple[stx.SimulationResults, SimStats]`:
  - Effective `save_traj = config.save_trajectory or requires_trajectory`.
  - Solver is fixed to `stx.DirectMethod()`.
  - `base_key = jax.random.PRNGKey(config.sim_seed) if key is None else key`.
  - `all_keys = jax.random.split(base_key, config.n_replicates)`.
  - Define `@eqx.filter_jit` batch runner **locally** (to avoid cross-instance XLA cache accumulation):
    - When `not save_traj`: calls `stx.faststochsimsolve(k, net, x0, T=config.T, max_steps=config.max_steps, solver=stx.DirectMethod(), save_propensities=config.save_propensities)` via `eqx.filter_vmap` over keys.
    - When `save_traj`: calls `stx.stochsimsolve(k, net, x0, T=config.T, max_steps=config.max_steps, solver=stx.DirectMethod(), save_trajectory=True, save_propensities=config.save_propensities)` via `eqx.filter_vmap` over keys.
  - Execute in chunks of size `config.replicate_batch_size` (or one batch if `None` or `>= n_replicates`), slicing `all_keys[start:end]` so chunked and unchunked runs produce **bit-for-bit identical** results.
  - Measure wall time around execution with `jax.block_until_ready(results.t)`.
  - Compute `SimStats`:
    - `overflow_rate = float(jnp.mean(results.time_overflow))`
    - `mean_final_time = float(jnp.mean(results.t[:, -1]))`
    - `mean_steps = float(jnp.mean(jnp.sum(results.reactions >= 0, axis=-1)))` if `results.reactions is not None` else `None`.

### Workstream E — Decoding Infrastructure & Baseline Decoders (Stage 2)
**Owned files**: `mcb/decoding/__init__.py`, `mcb/decoding/discretizers.py`, `mcb/decoding/binary.py`, `mcb/decoding/registry.py`
- **`discretizers.py`**:
  - `ThresholdDiscretizer(threshold: float = 0.5, tie_policy: Literal["false", "true", "random", "invalid"] = "false")`:
    - Validates `0.0 <= threshold <= 1.0`.
    - Accepts `probs` of shape `(R, n_vars)` (`replicate_ids = np.arange(R)`) or `(n_vars,)` (expanded to `(1, n_vars)`, `replicate_ids = None`).
    - Exact ties `probs == threshold`:
      - `"false"` → `False`, `valid = None`
      - `"true"` → `True`, `valid = None`
      - `"random"` → break ties with `rng.random(...) < 0.5` (raises `ValueError` if `rng is None`), `valid = None`
      - `"invalid"` → sets tied entries to `False` and marks any assignment with `>= 1` tie as `valid[i] = False`.
  - `BernoulliSampler(n_samples: int = 1)`:
    - Validates `n_samples >= 1`; requires `rng is not None`.
    - For `(R, n_vars)`: draws `(R, n_samples, n_vars)` boolean samples, reshapes to `(R * n_samples, n_vars)` with `replicate_ids = np.repeat(np.arange(R), n_samples)`, `valid = None`.
    - For `(n_vars,)`: draws `(n_samples, n_vars)` with `replicate_ids = None`, `valid = None`.
  - `ArgmaxDiscretizer()` and `CategoricalSampler(n_samples: int = 1)` for `(..., n_vars, k)` distributions (ready for future multi-class problems like $k$-Coloring).
- **`binary.py`** (works against `BinaryPairReadout`, zero dependency on `sat3.py`):
  - `FinalMajorityDecoder(tie_policy: Literal["false", "true", "random", "invalid"] = "false")`:
    - `name = "final_majority"`, `requires_trajectory = False`.
    - Extracts `(x_t, x_f) = readout.extract(results)`, compares `x_t[:, -1, :]` vs `x_f[:, -1, :]`, applies `tie_policy`, returns `DecodedBatch(assignments=..., replicate_ids=np.arange(R), valid=...)`.
  - `FinalRatioSoftDecoder()`:
    - `name = "final_ratio"`, `requires_trajectory = False`.
    - Extracts final counts `t_end = x_t[:, -1, :]`, `f_end = x_f[:, -1, :]`, computes `total = t_end + f_end`, returns `np.where(total > 0, t_end / np.where(total > 0, total, 1.0), 0.5)` (avoids `0/0` warning).
  - `TailMeanRatioSoftDecoder(tail_fraction: float = 0.2, n_grid: int = 20)`:
    - `name = "tail_mean_ratio"`, `requires_trajectory = True`.
    - Validates `0 < tail_fraction <= 1.0`, `n_grid >= 2`.
    - Computes `t_end = float(T) if T is not None else float(jnp.max(results.t[:, -1]))`.
    - Builds `t_grid = jnp.linspace((1.0 - tail_fraction) * t_end, t_end, n_grid)` (handles `t_end == 0.0` cleanly).
    - Calls `interp = results.interpolate(t_grid, time_kernel_bw=0)` (**explicit `time_kernel_bw=0`**!).
    - Extracts `(x_t, x_f) = readout.extract(interp)`, averages over the time axis (`axis=-2`), and returns `mean_t / (mean_t + mean_f)` (with `0.5` where sum is `0`).
- **`registry.py`**:
  - Built-in registry storing `(name, kind: "hard" | "soft", requires_trajectory: bool, description: str, factory)`.
  - `list_decoders() -> list[DecoderInfo]`.
  - `register_decoder(...)` for extensibility.
  - `resolve_decoder(spec: str, discretizer: str | None = None, *, threshold: float = 0.5, tie_policy: str = "false", n_samples: int = 1) -> Decoder`:
    - Resolves built-in name or dynamic `path/to/file.py:symbol` / `module:symbol` via `load_symbol`.
    - Instantiates classes if a class was loaded.
    - If resolved object is a `SoftDecoder` (and not already a `Decoder`): wraps in `SoftToHardDecoder(soft, make_discretizer(discretizer or "threshold", ...))`.
    - If resolved object is already a hard `Decoder`: raises a clear `ValueError` if `discretizer is not None` (preventing silent flag ignoring), otherwise returns it directly.

### Workstream F — Evaluation Orchestrator, Metrics, Serialization & CLI (Stage 3)
**Owned files**: `mcb/__init__.py` (extend public exports), `mcb/evaluation/__init__.py`, `mcb/evaluation/metrics.py`, `mcb/evaluation/benchmark.py`, `mcb/io/__init__.py`, `mcb/io/serialization.py`, `mcb/cli.py`
- **`metrics.py`**:
  - `compute_tts99(solve_rate: float, time_per_run: float) -> float | None`:
    - `<= 0.0` → `None`; `>= 1.0` → `float(time_per_run)`; else `float(time_per_run * math.ceil(math.log(0.01) / math.log(1.0 - solve_rate)))`.
  - `build_instance_report(instance, sim_stats, sim_config, decoded, eval_batch) -> InstanceReport`:
    - `valid = np.ones(n, dtype=bool) if decoded.valid is None else np.asarray(decoded.valid, dtype=bool)`.
    - `valid_rate = float(np.mean(valid))` (0.0 if `n == 0`).
    - `solve_rate = float(np.mean(valid & eval_batch.is_solved))` (unconditional: invalid assignments count as unsolved).
    - `mean_score = float(np.mean(np.where(valid, eval_batch.score, 0.0)))` (unconditional: abstaining cannot inflate score).
    - `mean_score_valid = float(np.mean(eval_batch.score[valid])) if np.any(valid) else None`.
    - `best_score = float(np.max(eval_batch.score[valid])) if np.any(valid) else 0.0`.
    - Fair `effective_time = sim_config.T if decoded.replicate_ids is not None else sim_config.T * sim_stats.n_replicates`.
    - `tts99 = compute_tts99(solve_rate, effective_time)`.
  - `summarize_benchmark(instance_reports) -> dict[str, float | int | None]`:
    - Computes `n_instances`, `mean_solve_rate`, `median_solve_rate`, `instances_solved_rate` (fraction with `solve_rate > 0`), `mean_score`, `mean_best_score`, `mean_valid_rate`, `mean_overflow_rate`, `mean_n_species`, `mean_n_reactions`, `mean_total_initial_molecules`, `total_wall_time_s`.
- **`benchmark.py`**:
  - `evaluate_submission(compiler, problem, suite, decoder, sim_config=SimConfig(), validation_config=ValidationConfig(), decode_seed=0) -> BenchmarkReport`:
    - Per-instance deterministic independent RNGs:
      - `base_sim_key = jax.random.PRNGKey(sim_config.sim_seed)` → `inst_sim_key = jax.random.fold_in(base_sim_key, idx)`.
      - `decode_rngs = [np.random.default_rng(s) for s in np.random.SeedSequence(decode_seed).spawn(len(suite.instances))]`.
    - For each `(idx, instance)`:
      1. `system = compiler.compile(instance)`
      2. `x0_arr = validate_system(system, problem, instance, validation_config)`
      3. `results, sim_stats = simulate_system(system.network, x0_arr, sim_config, requires_trajectory=decoder.requires_trajectory, key=inst_sim_key)`
      4. `decoded = decoder.decode(results, system.readout, rng=decode_rngs[idx], T=sim_config.T)`
      5. `eval_batch = problem.evaluate_batch(instance, decoded.assignments)`
      6. `InstanceReport` via `build_instance_report(...)`.
- **`serialization.py`**:
  - Recursive JSON encoder converting dataclasses, `np.ndarray`, `np.generic`, and `Path`.
  - `save_report(report, path)` / `load_report_dict(path)`.
  - `save_sat3_suite(suite, path)` / `load_sat3_suite(path)`.
- **`cli.py`** (`argparse`, zero extra runtime dependencies):
  - Subcommands:
    1. **`mcb eval`**:
       - `--submission` (required): `path/to/file.py:symbol` or `module:symbol`
       - `--problem` (default `"3sat"`, choices `["3sat"]`)
       - Suite source: either `--suite-file PATH` OR (`--n-vars` default `10`, `--alpha` default `4.26`, `--n-instances` default `10`, `--suite-seed` default `0`)
       - Simulation: `--n-replicates` (`64`), `--T` (`100.0`), `--max-steps` (`100000`), `--sim-seed` (`0`), `--save-trajectory`, `--save-propensities`, `--replicate-batch-size`
       - Decoding: `--decoder` (`"final_majority"`), `--discretizer` (`"threshold"` | `"sample"`, default `None`), `--threshold` (`0.5`), `--tie-policy` (`"false"` | `"true"` | `"random"` | `"invalid"`, default `"false"`), `--n-decode-samples` (`1`), `--decode-seed` (`0`)
       - Validation: `--disallow-custom-kinetics`, `--skip-propensity-check`, `--require-integer-x0`, `--max-species`, `--max-reactions`, `--max-molecules`, `--max-reaction-order`
       - Output: `--output PATH`, `--quiet`
    2. **`mcb validate`**: compiles & validates every instance in the suite without simulating; prints per-instance resource stats and exits non-zero on `ValidationError`.
    3. **`mcb list-decoders`**: prints table of built-in decoders (`name`, `kind`, `requires_trajectory`, `description`).
    4. **`mcb generate-suite`**: generates and saves a frozen random 3-SAT suite JSON (`--n-vars`, `--alpha`, `--n-instances`, `--suite-seed`, `--output`).

### Workstream G — Tests & Verification (Stage 4)
**Owned files**: `tests/conftest.py`, `tests/test_sat3.py`, `tests/test_validation.py`, `tests/test_simulation.py`, `tests/test_decoding.py`, `tests/test_evaluation.py`, `tests/test_cli.py`
- **Toy compilers in `tests/conftest.py`** (plus an importable `tests/fixtures_submissions.py` for CLI tests):
  1. `ToyMassActionSATCompiler`: reversible `MassAction` network (`x{i}_T <-> x{i}_F`) with configurable bias.
  2. `ToyCustomKineticsSATCompiler`: custom `stx.kinetics.AbstractKinetics` subclass (proper `__init__` setting `self._requires_species = ()`, saturating kinetics) verifying custom kinetics pass validation, JIT, vmap, and simulation.
  3. `DeadNetworkSATCompiler`: zero-propensity network (`t[:, -1] == 0.0`) to verify absorbing/zero-step edge cases.
- **Test coverage**:
  - `test_sat3.py`: determinism from seed, `n_clauses = max(1, round(alpha * n_vars))`, 3 distinct vars per clause, read-only `clauses`, DIMACS roundtrip (including comments & multi-line clauses), exact vectorized `evaluate_batch` (SAT, partial SAT, empty batch), readout validation failures (missing species, duplicate species, wrong variable count).
  - `test_validation.py`: valid `MassAction` & custom `AbstractKinetics` pass; `dict` missing/extra keys, `np.ndarray` `x0` workaround, negative/NaN `x0`, `require_integer_x0`, `volume <= 0`, disallowed custom kinetics, negative propensity, non-zero propensity at `x=0` for a reactant-consuming reaction (while allowing 0-order synthesis `-> X`), and all resource caps (`max_species`, `max_reactions`, `max_total_molecules`, `max_reaction_order`).
  - `test_simulation.py`: `faststochsimsolve` vs `stochsimsolve` dispatch & exact shapes, absorbing state + overflow + dead network behavior, determinism from `sim_seed`, chunked `replicate_batch_size` (both divisible and non-divisible) matches unchunked **bit-for-bit**, custom kinetics under `eqx.filter_jit`.
  - `test_decoding.py`: `FinalMajorityDecoder` (all 4 `tie_policy` modes), `FinalRatioSoftDecoder` + `ThresholdDiscretizer` & `BernoulliSampler` (check `replicate_ids`, `(R*S, n_vars)` shape, `probs` preserved, `0/0 -> 0.5`), `TailMeanRatioSoftDecoder` with `T` horizon on active, absorbing, and dead trajectories (`time_kernel_bw=0`), `ArgmaxDiscretizer` & `CategoricalSampler`, dynamic `file.py:symbol` decoder loading (both class and instance), and error when combining `--discretizer` with a hard decoder.
  - `test_evaluation.py`: end-to-end `evaluate_submission` with hard, soft+threshold, soft+sampler, and custom ensemble decoders; verify abstention cannot inflate `mean_score` or `solve_rate`; verify `tts99` (including ensemble scaling by `n_replicates * T`); verify per-instance RNG independence; JSON report & suite roundtrips.
  - `test_cli.py`: `subprocess` tests via `JAX_PLATFORMS=cpu uv run mcb ...` covering `list-decoders`, `generate-suite`, `validate` (pass & fail exit code), and `eval` (hard decoder, soft+sampler decoder, `--suite-file`, custom kinetics submission, `--output` JSON schema validation).

---

## 6. Swarm Execution Strategy & Ownership Matrix

### Stage Flow
```text
Stage 1 (1 worker):
  [A: Packaging & Locked Core Contracts]
          │
          ▼
Stage 2 (4 parallel workers — ZERO file overlap, ZERO cross-dependencies):
  ├── [B: 3-SAT Problem & Suite]
  ├── [C: Validation Layer]
  ├── [D: Simulation Engine]
  └── [E: Decoding Infrastructure & Baseline Binary Decoders]
          │
          ▼
Stage 3 (1 worker after Stage 2 merges):
  [F: Evaluation, Metrics, Serialization, CLI & Full mcb/__init__.py Exports]
          │
          ▼
Stage 4 (1 worker):
  [G: Full Test Suite, CLI Smoke Tests, Ruff/Pre-commit, Optional Slurm GPU Smoke Test]
```

### Worker Ownership Matrix
| Workstream | Files Owned | Depends On |
|---|---|---|
| **A (Contracts)** | `pyproject.toml`, `mcb/__init__.py` (core exports), `mcb/types.py`, `mcb/problems/base.py`, `mcb/submissions/__init__.py`, `mcb/submissions/base.py`, `mcb/decoding/base.py` | — |
| **B (3-SAT)** | `mcb/problems/__init__.py`, `mcb/problems/sat3.py` | A |
| **C (Validation)** | `mcb/validation/__init__.py`, `mcb/validation/checks.py` | A |
| **D (Simulation)** | `mcb/simulation/__init__.py`, `mcb/simulation/runner.py` | A |
| **E (Decoding)** | `mcb/decoding/__init__.py`, `mcb/decoding/discretizers.py`, `mcb/decoding/binary.py`, `mcb/decoding/registry.py` | A |
| **F (Eval & CLI)** | `mcb/__init__.py` (full exports), `mcb/evaluation/*`, `mcb/io/*`, `mcb/cli.py` | A, B, C, D, E |
| **G (Tests & QA)** | `tests/*` | F |

---

## 7. Verification & Acceptance Criteria

The swarm's work is complete when all of the following pass on the assigned branch:
1. `uv sync --extra cuda12` installs `mcb` in editable mode (keeping CUDA JAX intact) and exposes `uv run mcb --help`.
2. `JAX_PLATFORMS=cpu uv run pytest -v` passes 100% of unit and CLI integration tests.
3. `uv run ruff check .` and `uv run ruff format --check .` pass with zero warnings/errors.
4. `JAX_PLATFORMS=cpu uv run mcb list-decoders`, `generate-suite`, `validate`, and `eval` run end-to-end against both a `MassAction` submission and a custom `AbstractKinetics` submission, writing valid JSON reports.
5. (Optional, if a Slurm GPU node is available) `srun -p gpu_test -c 1 --mem=8G --gres=gpu:1 uv run pytest tests/test_simulation.py` passes on GPU.
6. Clean, atomic git commits per stage/workstream with no temporary artifacts left in the working tree.
