# <Title>

**Status:** draft | approved | done · **Branch:** `<type>/<slug>`

## Goal
One or two sentences: the problem and why it matters to this system.

## Expected behaviour
What changes, observable from outside (API response, CLI output, metric, file).

## Acceptance criteria
Each one is a command whose result decides it. "Done" means all of them pass.

- [ ] `uv run pytest tests/test_<x>.py::test_<y>` passes (and fails on `HEAD` before the change)
- [ ] `uv run ruff check . && uv run ruff format --check . && uv run pytest`
- [ ] <task-specific check: curl against the container, script output, CSV row>

## Out of scope
What this change deliberately does not do, so nobody "finishes" it later by accident.

## Verification log
Filled in at the end: commands run and their relevant output.
