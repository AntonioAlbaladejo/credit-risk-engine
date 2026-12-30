# Retrieval regression gate

**Status:** approved · **Branch:** `test/retrieval-regression-gate`

## Goal
Nothing fails today if retrieval gets worse. Raising a threshold in `src/config.py` can cut the
right answers served from 41 to 11 with the whole suite still green. A test should turn red instead.

## Expected behaviour
One parametrised test in `tests/test_retriever.py`, next to the cases that already load the real
model. It runs `evaluate` and `deployed_outcomes` on the `test` split, once per route, and compares
three counts with fixed limits:

| Count | What it protects | Passage: today → limit | Question: today → limit |
|---|---|---|---|
| hit-rate@5, as a count of 50 | it still **finds** the right article | 49 → at least 48 | 36 → at least 34 |
| `answered_right` | it still **serves** it | 41 → at least 38 | 18 → at least 15 |
| `answered_wrong` | it does not **mislead** more | 11 → at most 13 | 16 → at most 19 |

The owner chose these limits on 2026-12-27, over a strict set (today's exact counts) and a loose
one (45 / 30 / 16 on the passage route, which misses the modality veto being switched off).

- The limits are literals in the test, not read from `results/retrieval_eval.csv`. Rerunning the
  script rewrites that file, so a gate that reads it would lower its own bar.
- Changing a limit is a deliberate edit, with the reason in the commit.

## Why three counts and two routes
Measured on 2026-12-27 by breaking the search in memory. Bold is what the limits catch.

| Breakage | Passage: @5 / right / wrong | Question: @5 / right / wrong |
|---|---|---|
| none | 49 / 41 / 11 | 36 / 18 / 16 |
| `MIN_SCORE_WITH_PASSAGE` 0.595 → 0.70 | 49 / **11** / 0 | 36 / 18 / 16 |
| `MIN_SCORE_WITH_PASSAGE` 0.595 → 0.62 | 49 / **35** / 7 | 36 / 18 / 16 |
| `MIN_SCORE` 0.65 → 0.70 | 49 / 41 / 11 | 36 / **9** / 2 |
| `MIN_SCORE` 0.65 → 0.60 | 49 / 41 / 11 | 36 / 30 / **24** |
| modality veto off | 49 / 43 / **14** | 36 / 18 / 16 |
| modality veto at 0 | 49 / **33** / 4 | 36 / 18 / 16 |
| unit weights all 1 | **47** / 41 / **14** | **23** / **14** / **27** |
| query instruction lost | 49 / 44 / 12 | **33** / 27 / 19 |
| index rows shifted by one | **35** / **28** / **24** | **24** / **10** / **23** |

- Hit-rate@5 alone misses every threshold change: it is measured with `min_score=0.0`. The plan's
  own check for this task, raising `MIN_SCORE`, would have stayed green.
- The 48/67 total hides damage too. With the modality veto at 0 it only drops to 47, because lost
  answers are offset by extra silences, while right answers fall from 41 to 33.
- `MIN_SCORE` only acts on the question route, so the passage route cannot protect it.

## Why some slack
The embedding model is quantised, and CI runs on another CPU. With simulated noise on the query
embeddings (0.003 per component, cosine 0.998 to the clean one, 8 seeds) the counts moved by 1 on
the passage route and by up to 3 on the question route. All stayed inside the limits. CI itself has
not been measured; its first run will tell.

## Acceptance criteria
- [x] `uv run pytest tests/test_retriever.py -k regression` passes on the current configuration.
- [x] The same command fails for each breakage in the table, applied one at a time and reverted.
- [x] It adds less than 10 s to the suite.
- [ ] The CI log shows both cases as `PASSED`, not `SKIPPED`.
- [x] `uv run ruff check . && uv run ruff format --check . && uv run pytest`

## Known limitation
The gate reads the `test` split on every run. Rejecting a bad change with it is fine; adjusting a
threshold until the gate turns green is tuning on `test`. Thresholds are still fitted on `fit` only.

## Out of scope
- Changing any threshold, weight or model.
- Whether `outcomes` and the sweep should count like `search`.
- Judging the text an LLM writes from these passages (task 3A).

## Verification log
Run on 2026-12-27.

- Current configuration: 2 passed. Full suite: 209 passed, none skipped; ruff check and format clean.
- Each breakage was applied to the source in its own copy of the project. All nine turned the gate
  red, at the first limit crossed:

```
MIN_SCORE_WITH_PASSAGE 0.70    passage   11 < 38
MIN_SCORE_WITH_PASSAGE 0.62    passage   35 < 38
MIN_SCORE 0.70                 question   9 < 15
MIN_SCORE 0.60                 question  24 > 19
modality veto off              passage   14 > 13
modality veto at 0             passage   33 < 38
unit weights all 1             passage   47 < 48   question  23 < 34
query instruction lost         question  33 < 34
index rows shifted by one      passage   35 < 48   question  24 < 34
```

- Time: 4.5 s for both cases inside the full suite, 8.9 s when limited to 2 cores.
- `evaluate_retrieval` written to a scratch path gives the same bytes as `results/retrieval_eval.csv`.
- **Pending:** the CI criterion. The branch has not been pushed, so no CI run exists yet.
