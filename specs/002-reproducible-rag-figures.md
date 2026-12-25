# Reproducible RAG figures

**Status:** approved · **Branch:** `feat/reproducible-rag-figures`

## Goal
The README quotes held-out hit-rate@5 of 72% for the question and 98% with HyDE, and 48 against 39
correct outcomes out of 67. Only the first comes out of a command in this repo. The HyDE figures were
measured in August with scratch scripts over two batches of passages that no longer exist, so
nobody, including the author, can rerun them. A figure that cannot be rerun cannot be defended in an
interview or protected by a test (task 2.3).

## Expected behaviour
- `corpus/golden_passages.jsonl`, versioned: one hypothetical passage per golden question,
  `{"question", "hypothetical_passage"}`, joined on the question text.
  - Written by a fresh subagent that saw only the 161 question texts and the production
    instruction from the `search_regulation` docstring (English passages, EU legislative register,
    no article numbers). No corpus, no expected units, no retriever. Same method as the August
    batches, but under today's instruction.
  - Provenance (writer, date, instruction) recorded in the script docstring and in this spec.
- `uv run python -m scripts.evaluate_retrieval` reports both routes, for each split:
  - **question**: `search(question)` as today;
  - **passage**: ranking by `search(question, hypothetical_passage=...)`.
  - For each: hit-rate@1/3/5, and the outcome counts (answered right, answered wrong, abstained
    right, lost) decided by calling `search` with its **deployed defaults**, so the measured gate
    is the production one (`MIN_SCORE`, `MIN_SCORE_WITH_PASSAGE` and the modality arm).
  - The existing threshold sweep stays, for the question route.
- The script writes `results/retrieval_eval.csv`: one row per split × route with those columns.
  Whitelisted in `.gitignore`, like the other three versioned CSVs.
- The README quotes the numbers in that CSV. If they differ from 98% / 48 / 39, the README changes.

## Acceptance criteria
- [x] `uv run pytest tests/test_golden_passages.py`: every golden question has exactly one
      non-empty passage, and no passage belongs to a question that is not in the set.
- [x] `uv run python -m scripts.evaluate_retrieval` prints both routes and writes the CSV; running
      it twice gives a byte-identical CSV.
- [x] The question-route figures in the CSV match what the script printed before the change
      (72.0% test@5), so the refactor changed nothing it already measured.
- [ ] Every figure in the README's RAG section appears in the CSV (`grep` each one).
- [x] `uv run ruff check . && uv run ruff format --check . && uv run pytest`

## Known limitation
The passages were written by `claude-opus-5-6` on 2026-12-23. It never saw the corpus, but both acts
are public and some passages come close to their wording. The figures describe this system on these
two acts; they do not show that the gain would hold on a corpus the writer has never read.

## Out of scope
- The pytest regression gate on these figures (task 2.3).
- Generating passages from code with an LLM API (task 3A); that batch will be compared with this
  one to measure writer variance across models.
- Retuning `MIN_SCORE_WITH_PASSAGE` or anything else in `src/config.py`, whatever the new figures
  say. A worse figure gets reported, not tuned away on `test`.
- The faithfulness measurements (WORKLOG 7.11), also lost with the August scratchpad.

## Verification log
Run on 2026-12-26. Two runs (one to a scratch path, one to `results/`) gave byte-identical CSVs.

```
split,route,questions,answerable,hit_rate_at_1,hit_rate_at_3,hit_rate_at_5,answered_right,answered_wrong,abstained_right,lost
fit,question,94,66,0.3939,0.5909,0.6515,24,15,40,15
fit,passage,94,66,0.8939,0.9848,0.9848,57,12,17,8
test,question,67,50,0.4600,0.6200,0.7200,18,16,18,15
test,passage,67,50,0.9000,0.9600,0.9800,41,11,7,8
```

- **98% and 48/67 confirmed** on passages written from scratch.
- **39 was wrong, it is 36.** Hit-rates match the old script exactly; the outcome count does not.
  The old one judged the top score only, but `search` drops each passage below `MIN_SCORE`. In 3
  test questions (4 in `fit`) that removed the correct unit and served others.
- `outcomes` and the threshold sweep still judge the top score only, so the script prints 39/67
  there. `MIN_SCORE` was fitted that way; changing it is a separate decision.
- **Criterion 4 is only partly met.** The hit-rate and outcome figures are in the CSV. The figures
  in the README's table of dropped variants are not: they come from August scratch scripts.
