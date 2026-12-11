---
name: verify-change
description: Verify the current branch before calling a task done or committing. Runs the CI gate, then the checks the touched files require (real model artifacts, Docker image, retrieval eval). Use at the end of every spec, and whenever src/, scripts/, Dockerfile or pyproject.toml changed.
allowed-tools: Bash(uv run *) Bash(git diff *) Bash(git status *) Bash(docker build *) Bash(docker run *) Bash(docker stop *) Bash(docker rmi *) Bash(curl *)
---

Run only the steps the diff needs. Report each as command + one-line result; on failure, paste
the failing lines, not the whole log.

1. **Scope:** `git diff --name-only develop...HEAD` plus `git status --short`.
2. **Gate (always):** `uv run ruff check . && uv run ruff format --check . && uv run pytest -q`
3. **Real artifacts** — if `src/preprocessing.py`, `src/predictor.py`, `src/explainer.py` or
   `models/` changed: `uv run pytest -m real_artifacts -q`. The default suite mocks the model.
4. **Image** — if `Dockerfile`, `pyproject.toml`, `uv.lock`, `src/api/` or `.dockerignore` changed:
   `docker build -t cre:verify .`, run it on port 18001, wait for `/health` to return
   `"model_loaded":true`, then POST the `/predict` and `/regulation/search` payloads from
   `.github/workflows/cd.yml`. Stop and remove the container and image afterwards.
5. **Retrieval** — if `src/retriever.py`, `src/config.py` or `corpus/` changed:
   `uv run python -m scripts.evaluate_retrieval` and compare the TEST split numbers with the README.
6. **Spec** — if the branch has a `specs/NNN-*.md`, run each acceptance command and fill in its
   *Verification log*.

Never push, deploy or touch AWS from here; say what is ready and stop.
