# Contributing

Thanks for your interest in idia. The design and the spec are still young, so contributions start with an issue.

## Issues first

- **Bugs:** open an issue with a minimal reproduction, the idia and Python versions, the provider, and what you expected.
- **Changes and features:** open a proposal issue before writing code. Say what problem it solves and which provider it bears on.
- **Pull requests** are welcome once an issue is agreed. Link it in the PR.

## Development

```sh
uv sync --all-extras
uv run ruff check
uv run ruff format --check
uv run pyright
uv run python scripts/check_spec.py
uv run python scripts/check_terms.py
uv run pytest --cov
```

All six must pass, the coverage floor included: the spec check for the links, headings and index of `docs/spec`, and the terms check that `src/`, `docs/`, `tests/`, `scripts/`, `skills/`, `.github/`, the top-level Markdown and `pyproject.toml` read in plain library terms, its patterns tested against planted terms on every run. The same patterns check that commit subjects describe library changes: `uv run python scripts/check_terms.py --subjects <base>..HEAD` reads a branch's subjects. Plain `uv sync` leaves the extras out, and the provider tests then skip; `--all-extras` installs torch with the `gliner` extra, and `--no-extra gliner` leaves it out. idia has no hosted CI, so the checks run by hand before a change merges, as [the checks for a provider](docs/how-to/add-a-provider-to-idia.md#the-checks) list them: once after `uv sync --all-extras --no-extra gliner` and once with every extra, since the tests that import the `gliner` module, a model run in process on torch, run only with it; then the built wheel installed alone in a fresh venv, where `scripts/check_bare_install.py` checks that idia imports with no extra and that each provider names its extra in the `pip install` hint. idia is pure Python and should work wherever Python 3.11 to 3.14 runs; its checks run on macOS and Linux, and Windows is not yet tested, so a change that bears on a platform is checked on macOS and Linux, and on Windows when one is to hand. Tests never make a live call: a leaf's wire tests replay recorded cassettes, and the core's tests answer from the scripted leaf. A test that must reach a wire API carries the `live` marker, as a module-level `pytestmark` in its own `*_live.py` module, and runs only with `IDIA_LIVE=1`, once per model, recording the cassette it leaves behind with secrets filtered out. Select the live tests with `-m live`, the marker, not `-k live`, which matches names and so picks up other tests too: `IDIA_LIVE=1 uv run pytest -m live -s`. A test that loads a model in this process carries the `local_model` marker instead and runs only with `IDIA_LOCAL_MODEL=1`, which also sets `HF_HUB_OFFLINE=1`, so it reads only cached weights and never downloads: `IDIA_LOCAL_MODEL=1 uv run pytest -m local_model -s`. Such a run compares the stored outputs with the model and writes them back only with `IDIA_RECORD=1` set by hand as well.

A script run outside pytest that imports `tests`, such as a one-off live recording, needs the repository root on the path: `PYTHONPATH=. uv run python …`.

System One's token estimator is fitted to the counts the wire reports. When a model changes, or a request is refused as too large though it was estimated under the limit, measure again: `IDIA_LIVE=1 uv run python scripts/calibrate_system_one.py --model <model>`, with `TYPESAFE_API_KEY` set. Its default run makes about a hundred calls, one at a time, on synthetic text; `--family` runs only the families it names instead, `image-sizes` making 25 calls, `image-max-side` 2, `body-size` 2 or 4, and the long-context families more. It writes each body's parameters and count to `tests/cassettes/system-one/<model>/calibration.json`, from which the tests rebuild every body and check that the estimate covers its count, and prints the fitted figures. It never edits the code: copy the figures into `SystemOneEstimator` by hand, after reading how far each family's counts fall under the estimate, and say what changed in the changelog.

The OpenRouter leaf's estimator is measured on raven-1: `IDIA_LIVE=1 uv run python scripts/calibrate_openrouter.py`, with `OPENROUTER_API_KEY` set, sends fourteen bodies on the free listing, `langchain/raven-1:free`, one at a time and at least 3.5 seconds apart, none retried, stopping at once on a refused key or a 429: six trajectories through the leaf, whose `input_tokens` count the trajectory alone, and eight questions past 500 tokens sent outside it, whose 422 names the tokens the wire counted for the question. It writes each body's parameters and count to `tests/cassettes/openrouter/raven-1-free/calibration.json`, skipping a body already measured, and prints each count over the estimate before its margin; copy changed figures into `OpenRouterEstimator` by hand, keeping every count at or under its estimate, which `tests/test_openrouter.py` checks. With the sixteen calls of `tests/test_openrouter_live.py`, which records the cassettes, a run fits in the listing's 50 calls a day.

## Ground rules for changes

- **The core has no provider and no engine dependency.** Each leaf with a dependency, a wire SDK or a local runtime such as torch, is an optional extra behind an import guard; the scripted and recorded leaves ship in the core with none. `core.py` imports nothing from `providers/`.
- **A leaf never retries.** It sends one wire request in one call, sets any SDK's retries to zero, raises `ProviderError` and nothing else, and leaves every retry, wait and attempt count to the core's dispatcher.
- **Probabilities are what the wire returned.** Nothing renormalizes, rounds or corrects one; a distribution that breaks a rule becomes a typed fault for that question, and its siblings stand.
- **The spec is normative.** A change that alters behavior the spec describes changes the spec in the same PR, with tests.
- **`docs/spec` is written one sentence per line**, so a diff shows only the sentences changed.
- **Every provider passes the conformance suite** before it is used, a leaf half for the leaf and a provider half once wrapped.
- **The public API is what `idia.__all__` lists, and what the `__all__` of each of these modules lists:** `idia.cloudflare`, `idia.conformance`, `idia.providers.http`, `idia.providers.system_one`, `idia.providers.openai_decisions`, `idia.providers.chat`, `idia.providers.cloudflare`, `idia.providers.openrouter`, `idia.providers.scripted` and `idia.providers.recorded`. The leaves live in their own modules rather than in `idia`, since each needs its extra and `import idia` needs none. Every other name is internal: modules and names starting with an underscore, a name a listed module leaves out of its `__all__`, and `idia.providers` itself. Removing or changing a public name needs a deprecation first: one minor release with a `DeprecationWarning`. A new `Capabilities` field is required, so adding one breaks a record written by hand; list each such field under **Changed**.
- **A new log format ships its upgrade.** When the recorded leaf's log format changes, `upgrade_log` brings the previous format to it offline wherever the new format can be computed from the old log alone; an entry it cannot recompute is refused or left out and counted, never guessed.
- **Record user-visible changes** in [CHANGELOG.md](CHANGELOG.md), under the release being prepared: the top section until it is tagged, then a new `Unreleased` section above it. A new kind, elicitation or validation rule is a minor release.

## Releasing

A release is cut from `main` once the checks above pass on it:

1. Set `version` in `pyproject.toml`, date the top section of [CHANGELOG.md](CHANGELOG.md) and point its link at the new tag, and move the `v<version>` links in the README, the tutorials and [skills/idia/SKILL.md](skills/idia/SKILL.md) to the new tag; `tests/test_docs.py` fails until they match the version.
2. Tag the commit `v<version>`, annotated, and push `main` and the tag.
3. Run the `publish` workflow by hand with the tag and `testpypi` for a dry run, then publish a GitHub release for the tag, or run it by hand with `pypi` for a tag made before the workflow: the workflow checks that the tag names the version, builds the sdist and wheel, checks them and installs the wheel alone, then uploads to PyPI by Trusted Publishing once the `pypi` environment approves it.
