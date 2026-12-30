"""The abstention accounting, which is where a flattering bug would hide.

`outcomes` decides what counts as the retriever behaving correctly, so an error
here does not break anything visible -- it just reports a better number than
the retriever earned. The case worth pinning down is the third one: a question
the corpus *can* answer but the ranking missed. Staying quiet there is correct,
and an accounting that called it a failure would push the threshold down until
the retriever answered everything.
"""

import csv

import numpy as np
import pytest

from scripts.evaluate_retrieval import (
    OUTCOMES,
    behaviour,
    deployed_outcomes,
    evaluate,
    main,
    outcomes,
)
from src.retriever import CorpusRetriever


def record(expected: list[str], rank: int | None, top_score: float) -> dict:
    return {"expected": expected, "rank": rank, "top_score": top_score}


def test_a_question_with_no_answer_in_the_corpus_should_be_met_with_silence():
    quiet = outcomes([record([], None, 0.50)], threshold=0.66)
    assert quiet["abstained_right"] == 1

    loud = outcomes([record([], None, 0.90)], threshold=0.66)
    assert loud["answered_wrong"] == 1


def test_a_retrieved_answer_above_the_threshold_is_the_only_win():
    counted = outcomes([record(["gdpr:art_22"], 1, 0.90)], threshold=0.66)
    assert counted["answered_right"] == 1


def test_answering_when_the_ranking_missed_counts_as_wrong_not_as_a_hit():
    """The answer exists, the retriever did not find it, and it answered anyway."""
    counted = outcomes([record(["gdpr:art_22"], None, 0.90)], threshold=0.66)
    assert counted["answered_wrong"] == 1
    assert counted["answered_right"] == 0


def test_staying_quiet_when_the_ranking_missed_counts_as_correct():
    counted = outcomes([record(["gdpr:art_22"], None, 0.50)], threshold=0.66)
    assert counted["abstained_right"] == 1


def test_throwing_away_an_answer_it_had_is_counted_separately():
    """Not a wrong citation, but not free either: it is the cost of the threshold."""
    counted = outcomes([record(["gdpr:art_22"], 1, 0.50)], threshold=0.66)
    assert counted["lost"] == 1
    assert counted["answered_right"] == 0


def test_the_report_names_the_baseline_the_threshold_has_to_beat():
    """Abstaining from everything already scores well; the report must say so.

    Without that line a threshold could be sold as an improvement while doing
    nothing but refusing more questions than before.
    """
    detail = [record([], None, 0.90), record(["gdpr:art_22"], 1, 0.90)]
    assert "always abstaining" in behaviour(detail, threshold=0.66)


class FakeRetriever:
    """Serves `served` under the deployed defaults, `ranking` when overridden."""

    def __init__(self, ranking: list[str], served: list[str]):
        self.ranking = ranking
        self.served = served
        self.passages_seen = []

    def search(self, query, k=5, min_score=None, hypothetical_passage=""):
        self.passages_seen.append(hypothetical_passage)
        units = self.served if min_score is None else self.ranking
        return [{"chunk_id": f"{unit}#1", "score": 0.9} for unit in units]


def test_the_passage_drives_the_ranking_when_the_record_carries_one():
    """The question points at the wrong article and the passage at the right one."""
    axes = np.eye(2, dtype=np.float32)
    chunks = [
        {
            "chunk_id": f"{unit}#1",
            "citation": unit,
            "text": "",
            "source_url": "",
            "retrieved_on": "",
        }
        for unit in ("gdpr:art_22", "gdpr:art_5")
    ]
    retriever = CorpusRetriever(
        chunks, axes, lambda text: axes[0 if "shall" in text else 1]
    )
    question = {"question": "Can we auto-reject?", "expected": ["gdpr:art_22"]}
    passage = {"hypothetical_passage": "The data subject shall have the right..."}

    assert evaluate(retriever, [question])["detail"][0]["rank"] == 2
    assert evaluate(retriever, [question | passage])["detail"][0]["rank"] == 1


@pytest.mark.parametrize(
    ("expected", "rank", "served", "outcome"),
    [
        (["gdpr:art_22"], 1, ["gdpr:art_22"], "answered_right"),
        (["gdpr:art_22"], 1, [], "lost"),
        (["gdpr:art_22"], None, [], "abstained_right"),
        ([], None, [], "abstained_right"),
        ([], None, ["gdpr:art_5"], "answered_wrong"),
        # The ranking had it, the per-passage cutoff dropped it, others got through.
        (["gdpr:art_22"], 2, ["gdpr:art_5"], "answered_wrong"),
    ],
)
def test_deployed_outcomes_judges_what_the_caller_receives(
    expected, rank, served, outcome
):
    detail = [{"question": "q", "expected": expected, "rank": rank}]
    retriever = FakeRetriever(ranking=["gdpr:art_22"], served=served)

    counted = deployed_outcomes(retriever, detail)

    assert counted == dict.fromkeys(OUTCOMES, 0) | {outcome: 1}


def test_deployed_outcomes_sends_the_passage_through_the_gate():
    """Without it the passage route would be judged with the question's threshold."""
    retriever = FakeRetriever(ranking=[], served=[])
    detail = [
        {"question": "q", "expected": [], "rank": None, "hypothetical_passage": "p"},
        {"question": "q", "expected": [], "rank": None},
    ]
    deployed_outcomes(retriever, detail)
    assert retriever.passages_seen == ["p", ""]


def test_the_script_writes_one_row_per_split_and_route(tmp_path, monkeypatch):
    fake = FakeRetriever(ranking=["gdpr:art_22"], served=["gdpr:art_22"])
    monkeypatch.setattr(CorpusRetriever, "from_files", lambda: fake)

    main(tmp_path / "eval.csv")

    with (tmp_path / "eval.csv").open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert [(r["split"], r["route"]) for r in rows] == [
        ("fit", "question"),
        ("fit", "passage"),
        ("test", "question"),
        ("test", "passage"),
    ]
    for row in rows:
        assert sum(int(row[name]) for name in OUTCOMES) == int(row["questions"])
