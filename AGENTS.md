# Agent Guidelines

- Read [`docs/README.md`](docs/README.md) first (and the linked [`architecture.md`](docs/architecture.md), [`abstractions.md`](docs/abstractions.md), [`workflows.md`](docs/workflows.md)) to get oriented with the codebase abstractions, invariants, and workflows.
- Use `uv` for managing dependencies and running Python commands (`uv add`, `uv sync`, `uv run`).
- For short GPU jobs on Slurm, use the `gpu_test` partition (A100 MIG) or `seas_gpu,gpu`.
- Use 1 CPU core and 8 GB RAM (`-c 1 --mem=8G`) as the base Slurm resource setting; increase only if actually needed.
- Commit after every meaningful unit of work.
- Work on the assigned branch unless explicitly asked otherwise.
