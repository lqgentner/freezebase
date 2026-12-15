# freezebase Development Setup

freezebase is a lightweight geospatial helpers package: reproducible MGRS grids, Rasterio/GDAL-backed COG and VRT I/O, S3 credential handling, and HTTP download tooling. It is the shared IO layer consumed by sibling packages (`s1bursts`, `glace-catalog`), so changes to its public API are a cross-repository concern, not just a local one.

Treat signatures, return types, exceptions, import paths, and documented behavior as public
API. Preserve compatibility unless a change is explicitly breaking.

## Environment

The project uses uv and supports Python 3.12–3.15. Dependencies are declared in
`pyproject.toml`, and the virtual environment is located at `.venv/`. `.python-version` pins the
interpreter of `.venv/`. CI jobs that test a specific version pass `--python`, which takes
precedence over it. `tests/test_supported_python_versions.py` fails if the CI matrix,
`requires-python`, the lowest-bound job, Pyrefly's `python-version` or `.python-version` drift
from the `Programming Language :: Python` classifiers, so change them together.

```bash
uv sync --all-extras
```

`--all-extras` matters: the `s3` extra is optional at runtime but the test suite imports `freezebase.s3`, so a bare `uv sync` leaves those tests skipped.

## Required checks

```bash
uv run pytest
uv run ruff format
uv run ruff check --fix
uv run ruff format
uv run pyrefly check
```

After every code change, run tests, Ruff formatting and linting, and Pyrefly. Rerun affected
checks after fixes. Add or update tests for behavior changes, and bug fixes should include a
regression test.

Unit tests are offline. Tests marked `integration` need a live S3-compatible service and are
skipped unless `FREEZEBASE_TEST_S3_*` is set. CI uses [RustFS](https://github.com/rustfs/rustfs):

```bash
docker run -d --name rustfs -p 9000:9000 \
  -e RUSTFS_ACCESS_KEY=testkey -e RUSTFS_SECRET_KEY=testsecret \
  rustfs/rustfs:1.0.0 /data

FREEZEBASE_TEST_S3_ENDPOINT=http://localhost:9000 \
FREEZEBASE_TEST_S3_KEY=testkey \
FREEZEBASE_TEST_S3_SECRET=testsecret \
  uv run pytest -q -m integration
```

Run integration tests after changing `s3.py` or S3 paths in `raster.py` or `vrt.py`.

### Code review

Get a code review of every change before opening a PR, and fix or answer each finding.

### Coverage

PR patch coverage must be at least 90%; the project-wide floor is 80%. Check before opening
a PR:

```bash
uv run pytest -q --cov=freezebase --cov-branch --cov-report=term-missing
```

### Prose

[Vale](https://vale.sh) checks the Markdown and Quarto files against `.vale.ini`: the Google
developer style, proselint and ai-tells, with the rules that conflict with these docs turned
off and the reason beside each. The `prose` job in CI runs the same check and fails on any
alert, warnings included. Vale is pinned in the `dev` group, so `uv sync` installs it:

```bash
uv run vale sync                      # downloads the packages into .vale/styles
uv run vale $(git ls-files '*.md' '*.qmd')
```

When the spelling check reports a correct term, add it to
`.vale/styles/config/vocabularies/freezebase/accept.txt`. An inline comment cannot turn off a
package rule, so reword a false positive or turn the rule off for that file in `.vale.ini`. A
frozen user-guide page shows a text change only after it is refreshed (see the contributing
page of the user guide).

### Dependency lower bounds

Every dependency's lower bound is the oldest release that installs and works on Python 3.12.
When using a newer dependency API, raise its lower bound with a justification and run:

```bash
uv sync --all-extras --resolution lowest-direct --python 3.12
uv run --no-sync pytest -q
```

Keep `--no-sync`. Without it, `uv run` re-resolves the environment at the latest versions.

## Documentation

Great Docs uses Quarto, which the `docs` group installs. Its sources live in `docs/`. See
[`docs/user_guide/06-contributing.qmd`](docs/user_guide/06-contributing.qmd) for preview and
freeze-cache details.

```bash
uv sync --all-extras --group docs
uv run great-docs build      # writes docs/_site/
uv run great-docs preview    # serves it; does not rebuild on change
```

## Releasing

Versions come from git tags via `hatch-vcs`, so there is no version string to edit. Record
changes in [`CHANGELOG.md`](CHANGELOG.md) under `## Unreleased` as you go, following
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

The project is pre-1.0, so minor releases may contain breaking changes — but they must be
labeled. Mark anything that changes existing behavior with **Breaking:** and show the
before/after, so the entry is enough on its own to fix a downstream call site.

A new backward-compatible feature (a new keyword, a new function) is a **minor** bump; a
pure bug fix with no new public API is a **patch**.

## Code Style Guidelines

### Docstrings

- NumPy-style docstrings for public functions, classes, and methods. Ruff's `D` rules enforce
  `Parameters`, `Returns`, and `Raises` sections.
- Avoid `Examples` and `Notes` sections. Keep descriptions concise and free of implementation
  detail the caller doesn't need.
- Private helpers, fixtures, and test doubles need only a one-line summary.

### Comments

- Keep comments brief and explain why, not what.
- Describe current behavior. Only regression-test comments may reference the former bug, for
  example `# Previously raised IndexError for a scalar geometry query.`

### Type checking

- Python 3.12+ annotations: `type X = ...` instead of `TypeVar`, `collections.abc` instead of
  `typing` for collection types, `X | None` instead of `Optional[X]`.
- Pyrefly runs under the `strict` preset. Keep casts and `# pyrefly: ignore[code]`
  suppressions to a minimum, and give each one a comment saying why.
- Only annotate what Pyrefly cannot infer on its own (function arguments, return values, empty
  collections).

### Imports

- Place imports at the top of the file in the standard import section.
- Each module starts with `from __future__ import annotations`.
