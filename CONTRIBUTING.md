# Contributing to pfdenoise

pfdenoise is a reproducible benchmark and toolbox for point-cloud and mesh
denoising. Contributions should preserve explicit noise assumptions, honest
negative results, and the distinction between engineering checks and scientific
confirmation.

## Before you start

Read [README.md](README.md), [docs/REPRODUCE_LOOP.md](docs/REPRODUCE_LOOP.md), and
[docs/confirm-object-ledger.md](docs/confirm-object-ledger.md). Open an issue
before adding a solver, changing metric definitions, or modifying confirmation
protocols.

Please preserve these boundaries:

- Report noise assumptions and resolution floors alongside results.
- Keep identity/no-op baselines and negative findings visible.
- Do not promote synthetic examples into real-data validation.
- Do not relax frozen regression expectations or confirmation records to make a
  change pass.
- Do not add data or third-party assets without provenance and compatible
  licensing.
- Keep the core package dependent only on NumPy; GPU and plotting integrations
  must remain optional.

## Development setup

Python 3.10+ is required. From the repository root:

```bash
python -m pip install -e '.[dev]'
python -m pytest -q -p no:cacheprovider
ruff check .
```

Numerical changes need deterministic fixtures, fixed seeds, and stated
tolerances. Include no-op and classic-filter baselines where relevant. Explain
platform-specific skips rather than weakening assertions.

## Pull requests

Use a focused branch and this description structure:

1. **Summary** — problem and proposed change.
2. **Scope** — affected solvers/metrics and explicit non-goals.
3. **Validation** — commands, seeds, environment, numerical results, and skips.
4. **Limitations** — proxy metrics, unconfirmed behavior, or untested platforms.
5. **AI assistance** — tools used and their role.

CI must pass. Changes to benchmark tables or scientific claims need reproducible
inputs and clear denominators. Report security issues privately via
[SECURITY.md](SECURITY.md).
