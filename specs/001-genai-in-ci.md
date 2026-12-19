# Run the GenAI tests in CI

**Status:** approved · **Branch:** `ci/genai-tests`

## Goal
CI installs only the default groups, so every test behind the optional `genai` group (MCP server,
retriever on real embeddings, corpus ingest) is skipped on every push. The RAG layer is deployed
to production but never tested by CI: a regression there reaches `main` unnoticed.

While on the same line: CI installs with `uv sync --frozen`, which takes `uv.lock` as it is and
never compares it with `pyproject.toml`. A dependency added without `uv lock` passes CI; only the
local pre-commit hook would catch it, and that hook is optional.

## Expected behaviour
- The `test` job installs every dependency group: `uv sync --locked --all-groups`.
- The `lint` job keeps the default groups (ruff reads the code, it imports nothing), now with
  `--locked`.
- Both jobs fail when `uv.lock` is out of date with `pyproject.toml`.
- The fastembed model (`BAAI/bge-small-en-v1.5`, set in `src/config.py`) is downloaded once and
  then restored from `actions/cache`. The path comes from `FASTEMBED_CACHE_PATH`; the key hashes
  `src/config.py`, so changing the model invalidates it.
- The pytest summary in CI shows no skip whose reason is the missing `genai` group. Skips for
  other reasons (files under `data/`, which is never committed) stay.

## Acceptance criteria
- [x] Before, in a clean clone with `uv sync --frozen`: `uv run pytest -rs` gives 179 passed,
      5 skipped, 4 of them `genai` (one is the whole `test_mcp_server.py` module).
- [x] After, with `uv sync --locked --all-groups`: 196 passed, 1 skipped (not `genai`): +17 tests.
- [x] With a dependency added to `pyproject.toml` and no `uv lock`: `uv sync --frozen` exits 0,
      `uv sync --locked` exits 1 ("The lockfile at `uv.lock` needs to be updated").
- [x] `uv run ruff check . && uv run ruff format --check . && uv run pytest`
- [ ] First CI run on the branch: green, cache miss and save. Second run: cache hit, and the test
      job is not more than ~1 min slower than before the change.

## Out of scope
- The reproducible HyDE figures and the retrieval regression gate (tasks 2.2 and 2.3).
- Any call to an LLM API from CI.
- The `Dockerfile` keeps `--frozen`: CD builds only after CI passed on the same commit, and CI
  now rejects a stale lock.
- Upgrading the GitHub Actions versions (task 2.7).

## Verification log
Clean clone of `develop` at `5c8a1ee`, Python 3.11, uv 0.13.15.

```
# uv sync --frozen
SKIPPED tests/test_mcp_server.py:29: optional 'genai' dependency group not installed
SKIPPED tests/test_corpus_ingest.py:187: optional 'genai' dependency group not installed
SKIPPED tests/test_inference_real.py:230: run notebooks/feature_engineering.ipynb to generate the split
SKIPPED tests/test_retriever.py:423: optional 'genai' dependency group not installed
SKIPPED tests/test_retriever.py:434: optional 'genai' dependency group not installed
179 passed, 5 skipped in 17.15s

# uv sync --frozen --all-groups, FASTEMBED_CACHE_PATH empty (cold, as a first CI run)
SKIPPED tests/test_inference_real.py:230: run notebooks/feature_engineering.ipynb to generate the split
196 passed, 1 skipped in 29.82s
model cache after the run: models--qdrant--bge-small-en-v1.5-onnx-q, 65M

# stale lock
uv sync --frozen --all-groups   -> exit 0
uv sync --locked --all-groups   -> exit 1
```

Local gate on the branch (with `data/`): ruff clean, 197 passed.

CI timings: _pending the first two runs on the branch._
