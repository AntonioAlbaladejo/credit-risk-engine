"""The passages and the questions they belong to must not drift apart.

They live in two files joined on the question text, so rewording a question
would otherwise orphan its passage and only show up as a KeyError mid-run.
"""

import json

from scripts.evaluate_retrieval import load_golden_set
from src.config import GOLDEN_PASSAGES_PATH


def test_every_golden_question_has_exactly_one_non_empty_passage():
    # Read raw: load_golden_passages builds a dict, which would hide duplicates.
    with GOLDEN_PASSAGES_PATH.open(encoding="utf-8") as handle:
        records = [json.loads(line) for line in handle]

    assert sorted(r["question"] for r in records) == sorted(
        r["question"] for r in load_golden_set()
    )
    assert all(r["hypothetical_passage"].strip() for r in records)
