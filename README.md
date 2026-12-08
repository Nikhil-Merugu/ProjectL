# adquant

Deterministic hourly algorithmic bidding, observational policy replay, and auditable financial analytics engine.

## Quickstart (Local Synthetic Mode)

Prerequisites: `uv` and Docker with Compose.

```bash
uv sync
uv run adquant --help
```

Full documentation is maintained in [Md files/README.md](file:///c:/Users/mnikhil/Desktop/ProjectL/Md%20files/README.md) and [docs/decisions.md](file:///c:/Users/mnikhil/Desktop/ProjectL/docs/decisions.md).

## Quality Gates

```bash
uv run ruff check .
uv run mypy --strict src/
uv run pytest
```
