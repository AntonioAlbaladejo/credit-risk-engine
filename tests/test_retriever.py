"""Ranking and staleness guards for the corpus retriever.

The ranking itself is exercised against a hand-built index with a stub
embedder, so the maths is covered without the `genai` group or a model download.
The cases at the end need the real model: CI runs them, and an install without
that group skips them.

What matters here is not that search returns something plausible but that what
it returns still belongs to the passage it names. A retriever that serves the
right text under the wrong citation is worse than one that finds nothing.
"""

import json

import numpy as np
import pytest

from scripts.evaluate_retrieval import (
    deployed_outcomes,
    evaluate,
    load_golden_passages,
    load_golden_set,
)
from src.config import (
    CORPUS_PATH,
    DEONTIC_ANCHORS,
    GOLDEN_SET_PATH,
    MIN_ANCHOR_SCORE,
    MIN_SCORE,
    MIN_SCORE_WITH_PASSAGE,
    QUERY_INSTRUCTION,
)
from src.retriever import CorpusRetriever

# Three chunks placed on three orthogonal axes, so a query aimed at one axis
# has a known, exact ranking rather than an approximately right one.
CHUNKS = [
    {
        "chunk_id": "gdpr:art_22#1",
        "citation": "GDPR, Article 22(1-4)",
        "text": "automated individual decision-making",
        "source_url": "https://example.invalid/gdpr",
        "retrieved_on": "2026-08-17",
    },
    {
        "chunk_id": "ai_act:anx_III#2",
        "citation": "AI Act, ANNEX III",
        "text": "creditworthiness of natural persons",
        "source_url": "https://example.invalid/ai-act",
        "retrieved_on": "2026-08-17",
    },
    {
        "chunk_id": "gdpr:rct_71#1",
        "citation": "GDPR, Recital 71",
        "text": "right to obtain an explanation",
        "source_url": "https://example.invalid/gdpr",
        "retrieved_on": "2026-08-17",
    },
]
VECTORS = np.eye(3, dtype=np.float32)


def retriever(aim=0):
    """A retriever whose stub embedder always points at one known chunk."""
    return CorpusRetriever(CHUNKS, VECTORS, lambda query: VECTORS[aim])


def test_search_ranks_the_closest_passage_first():
    assert retriever(aim=1).search("anything", k=3)[0]["chunk_id"] == "ai_act:anx_III#2"


def test_search_returns_results_in_descending_order():
    scores = [
        hit["score"] for hit in retriever().search("anything", k=3, min_score=0.0)
    ]
    assert scores == sorted(scores, reverse=True)


def test_score_is_the_cosine_between_query_and_passage():
    """Both sides are L2-normalised, so an exact hit scores 1 and the rest 0."""
    hits = retriever(aim=2).search("anything", k=3, min_score=0.0)
    assert hits[0]["score"] == 1.0
    assert all(hit["score"] == 0.0 for hit in hits[1:])


def test_asking_for_more_than_the_corpus_holds_returns_the_corpus():
    assert len(retriever().search("anything", k=50, min_score=0.0)) == len(CHUNKS)


def test_every_hit_carries_what_makes_it_checkable(chunks=CHUNKS):
    """A passage without its citation and consultation date cannot be verified."""
    hit = retriever().search("anything", k=1)[0]
    assert hit["citation"] == "GDPR, Article 22(1-4)"
    assert hit["source_url"] and hit["retrieved_on"]


# Twelve chunks, not three: with three, every score outside the aimed-at one is
# a tie, so the order of the rest is arbitrary and a test cannot assert it.
WIDE_CHUNKS = [
    {
        "chunk_id": f"gdpr:art_{i}#1",
        "citation": f"GDPR, Article {i}",
        "text": f"provision {i}",
        "source_url": "https://example.invalid/gdpr",
        "retrieved_on": "2026-08-17",
    }
    for i in range(12)
]
WIDE_VECTORS = np.eye(12, dtype=np.float32)


def profile(start, peak):
    """Scores descending from `peak` over five consecutive chunks.

    With an identity index the score vector *is* the query vector, so a test
    states the ranking it wants instead of deriving it.
    """
    vector = np.zeros(12, dtype=np.float32)
    for offset in range(5):
        vector[start + offset] = peak - 0.05 * offset
    return vector


def two_signal_retriever(
    question_vector, passage_vector, chunks=None, vectors=None, deontic=1.0
):
    """A stub embedder answering differently per text.

    The two arguments are embedded separately, so a stub ignoring its input
    cannot exercise the split. The anchors are scaled so the question's
    modality score comes out at exactly `deontic`, which lets a test state the
    case it wants instead of hand-building six vectors.
    """
    lookup = {"question": question_vector, "passage": passage_vector}
    scale = deontic / float(question_vector @ question_vector)
    return CorpusRetriever(
        CHUNKS if chunks is None else chunks,
        VECTORS if vectors is None else vectors,
        lambda text: lookup[text],
        embed_anchor=lambda text: (
            question_vector * scale
            if text in DEONTIC_ANCHORS
            else np.zeros_like(question_vector)
        ),
    )


def wide(question_vector, passage_vector, deontic=1.0):
    return two_signal_retriever(
        question_vector, passage_vector, WIDE_CHUNKS, WIDE_VECTORS, deontic
    )


def test_a_hypothetical_passage_takes_over_the_ranking():
    """The question aims at one chunk, the passage at another. The passage wins."""
    hits = two_signal_retriever(VECTORS[0], VECTORS[1]).search(
        "question", k=3, hypothetical_passage="passage"
    )
    assert hits[0]["chunk_id"] == "ai_act:anx_III#2"


def test_a_passage_cannot_answer_a_question_the_corpus_scores_low():
    """An invention must not manufacture grounding.

    The question scores 0.50, under either threshold, so however well the
    passage matches the corpus nothing comes back. Corroboration by ranking
    agreement was measured as an alternative veto and lost: it cost 3.6
    correct answers and 4.4 extra wrong citations per cross-validated fold.
    """
    assert (
        wide(profile(0, 0.50), profile(7, 0.95)).search(
            "question", hypothetical_passage="passage"
        )
        == []
    )


def test_each_path_uses_the_threshold_fitted_for_it():
    """0.62 sits between the two thresholds, so it separates them exactly."""
    assert MIN_SCORE_WITH_PASSAGE < 0.62 < MIN_SCORE
    retriever = wide(profile(0, 0.62), profile(7, 0.95))
    assert retriever.search("question") == []
    assert retriever.search("question", hypothetical_passage="passage")


def test_a_question_about_what_we_did_is_refused_however_well_it_matches():
    """The failure the modality arm exists for.

    "Did the DPO sign off the impact assessment?" retrieves the article on
    impact assessments, which every relevance model agrees is a good match --
    and which cannot say whether the DPO signed anything. Similarity alone
    clears both thresholds here; the veto has to come from the question.
    """
    assert (
        wide(
            profile(0, 0.95), profile(7, 0.95), deontic=MIN_ANCHOR_SCORE - 0.01
        ).search("question", hypothetical_passage="passage")
        == []
    )


def test_the_modality_arm_stops_where_it_was_fitted():
    """It was measured on the passage path only, so the plain path keeps its own veto.

    Widening it to a path it was never fitted against would be a change nobody
    measured, which is how a threshold quietly stops meaning anything.
    """
    evidential = wide(profile(0, 0.95), profile(7, 0.95), deontic=-1.0)
    assert evidential.search("question")
    assert evidential.search("question", hypothetical_passage="passage") == []


def test_measuring_the_ranking_lifts_every_veto_arm():
    """`min_score=0.0` means "show me the ranking", and a veto would hide it."""
    hits = wide(profile(0, 0.95), profile(7, 0.95), deontic=-1.0).search(
        "question", min_score=0.0, hypothetical_passage="passage"
    )
    assert hits[0]["chunk_id"] == WIDE_CHUNKS[7]["chunk_id"]


def test_an_empty_passage_leaves_the_search_exactly_as_it_was():
    """The degraded path is not a fallback bolted on; it is the measured system."""
    plain = retriever(aim=1).search("anything", k=3, min_score=0.0)
    with_empty = retriever(aim=1).search(
        "anything", k=3, min_score=0.0, hypothetical_passage=""
    )
    assert plain == with_empty


def test_a_vector_count_that_does_not_match_the_corpus_is_rejected():
    """The index and the corpus are one artifact; half of it is not usable."""
    with pytest.raises(ValueError, match="stale"):
        CorpusRetriever(CHUNKS, VECTORS[:2], lambda query: VECTORS[0])


def test_an_index_built_from_a_different_corpus_is_rejected(tmp_path):
    """Equal counts are not enough: the ids have to be the same ids.

    A corpus re-chunked into the same number of pieces would pass a length
    check while every vector had drifted one passage along, and the retriever
    would then serve real text under someone else's citation.
    """
    corpus_path = tmp_path / "corpus.jsonl"
    corpus_path.write_text(
        "".join(json.dumps(chunk) + "\n" for chunk in CHUNKS), encoding="utf-8"
    )
    index_path = tmp_path / "index.npz"
    np.savez(
        index_path,
        vectors=VECTORS,
        chunk_ids=np.array(["gdpr:art_22#1", "gdpr:art_22#2", "gdpr:rct_71#1"]),
    )

    with pytest.raises(ValueError, match="different corpus"):
        CorpusRetriever.from_files(corpus_path, index_path)


def test_a_demoted_unit_loses_to_an_equally_similar_one():
    """The whole point: same similarity, different unit, different rank.

    The stub embedder points exactly between the article and the recital, so
    the cosine is identical and only the weight can break the tie.
    """
    chunks = [
        {**CHUNKS[0], "unit": "recital"},
        {**CHUNKS[1], "unit": "article"},
    ]
    vectors = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    midpoint = np.array([0.5**0.5, 0.5**0.5], dtype=np.float32)

    hits = CorpusRetriever(
        chunks, vectors, lambda query: midpoint, {"recital": 0.9, "article": 1.0}
    ).search("anything", k=2, min_score=0.0)

    assert hits[0]["chunk_id"] == CHUNKS[1]["chunk_id"]
    assert hits[0]["score"] > hits[1]["score"]


def test_a_unit_with_no_weight_is_left_alone():
    """An unlisted unit must not be silently demoted to zero."""
    chunks = [{**CHUNKS[0], "unit": "something_new"}]
    vectors = np.array([[1.0]], dtype=np.float32)

    hits = CorpusRetriever(
        chunks,
        vectors,
        lambda query: np.array([1.0], dtype=np.float32),
        {"recital": 0.0},
    ).search("anything", k=1, min_score=0.0)

    assert hits[0]["score"] == 1.0


def test_the_query_carries_the_instruction_the_model_expects(tmp_path, monkeypatch):
    """Asymmetric retrieval needs the instruction on the query, and only there.

    Nothing fails when it is missing -- the search just quietly becomes
    symmetric and the ranking degrades -- so the only way to catch it is to
    assert on what actually reaches the encoder.
    """
    corpus_path = tmp_path / "corpus.jsonl"
    corpus_path.write_text(
        "".join(json.dumps(chunk) + "\n" for chunk in CHUNKS), encoding="utf-8"
    )
    index_path = tmp_path / "index.npz"
    np.savez(
        index_path,
        vectors=VECTORS,
        chunk_ids=np.array([chunk["chunk_id"] for chunk in CHUNKS]),
    )

    encoded = []

    class StubModel:
        def embed(self, texts):
            texts = list(texts)
            encoded.extend(texts)
            return iter(VECTORS[: len(texts)])

    monkeypatch.setattr("src.retriever.load_model", lambda: StubModel())
    CorpusRetriever.from_files(corpus_path, index_path).search("anything", k=1)

    assert encoded == [QUERY_INSTRUCTION + "anything"]


# --- Abstention: saying nothing is an answer, and has to survive refactors ---


def two_chunks(first: float, second: float):
    """A retriever whose two passages score exactly what the test asks for."""
    chunks = [{**CHUNKS[0], "unit": "article"}, {**CHUNKS[1], "unit": "article"}]
    vectors = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    query = np.array([first, second], dtype=np.float32)
    return CorpusRetriever(chunks, vectors, lambda _: query, {"article": 1.0})


def test_a_ranking_that_clears_nothing_returns_nothing():
    """The empty list is the retriever saying it has no answer.

    Returning the best of a bad ranking instead is the failure this whole
    threshold exists to prevent: a citation that reads as grounding and is not.
    """
    assert two_chunks(0.5, 0.4).search("anything", min_score=0.66) == []


def test_the_threshold_drops_only_the_passages_below_it():
    hits = two_chunks(0.8, 0.5).search("anything", k=2, min_score=0.66)
    assert [hit["score"] for hit in hits] == [0.8]


def test_search_abstains_by_default():
    """The safe behaviour has to be the one a caller gets for free.

    A default of 0.0 would still pass every ranking test in this file while
    silently handing every caller its best guess.
    """
    assert two_chunks(0.5, 0.4).search("anything") == []
    assert MIN_SCORE > 0.0


# --- The golden set is data, and wrong data fails silently ---


def test_every_expected_unit_exists_in_the_corpus():
    """A label naming a unit that is not there can never be hit.

    That is the failure mode worth a test: hit-rate would drop, the retriever
    would look worse than it is, and the cause would be a typo in a label
    rather than anything the retriever did.
    """
    with CORPUS_PATH.open(encoding="utf-8") as handle:
        units = {json.loads(line)["chunk_id"].split("#")[0] for line in handle}
    with GOLDEN_SET_PATH.open(encoding="utf-8") as handle:
        questions = [json.loads(line) for line in handle]

    unknown = {
        unit for record in questions for unit in record["expected"] if unit not in units
    }
    assert not unknown, f"golden set points at units absent from the corpus: {unknown}"


def test_the_two_splits_are_disjoint_and_both_can_measure_abstention():
    """A split with no unanswerable questions cannot measure abstention at all.

    And a question in both splits would let the test set report on a threshold
    chosen from it, which is the whole thing the split exists to prevent.
    """
    with GOLDEN_SET_PATH.open(encoding="utf-8") as handle:
        questions = [json.loads(line) for line in handle]

    splits = {"fit": set(), "test": set()}
    for record in questions:
        splits[record["split"]].add(record["question"])

    assert not splits["fit"] & splits["test"]
    for name in splits:
        unanswerable = [
            r for r in questions if r["split"] == name and not r["expected"]
        ]
        assert unanswerable, f"the {name} split has no unanswerable questions"


def test_unanswerable_questions_say_why_they_are_unanswerable():
    """An empty label is a claim about the corpus, so it carries its reasoning."""
    with GOLDEN_SET_PATH.open(encoding="utf-8") as handle:
        questions = [json.loads(line) for line in handle]

    assert any(record["expected"] for record in questions)
    assert all(record.get("note") for record in questions if not record["expected"]), (
        "a question labelled unanswerable needs a note explaining that judgement"
    )


# --- Cases below need the real model and the built index ---


@pytest.fixture(scope="module")
def real():
    pytest.importorskip(
        "fastembed", reason="optional 'genai' dependency group not installed"
    )
    from src.config import CORPUS_INDEX_PATH

    if not CORPUS_INDEX_PATH.exists():
        pytest.skip("index not built; run `uv run python -m scripts.ingest_corpus`")
    return CorpusRetriever.from_files()


def test_a_question_about_explanation_finds_the_article_granting_it(real):
    """AI Act Article 86 is titled 'Right to explanation of individual decision-making'."""
    found = {
        hit["chunk_id"]
        for hit in real.search(
            "Does the applicant have a right to an explanation of the decision?", k=5
        )
    }
    assert "ai_act:art_86#1" in found


def test_a_question_about_automated_decisions_finds_article_22(real):
    found = {
        hit["chunk_id"]
        for hit in real.search(
            "What information must be given about automated decisions?", k=5
        )
    }
    assert "gdpr:art_22#1" in found


# Limits set by hand, a few questions looser than what was measured (49/41/11 and
# 36/18/16) because the model is quantised and CI runs on another CPU. Not read
# from results/: rerunning the evaluation would then lower its own bar.
@pytest.mark.parametrize(
    ("route", "min_found", "min_right", "max_wrong"),
    [("passage", 48, 38, 13), ("question", 34, 15, 19)],
)
def test_no_retrieval_regression(real, route, min_found, min_right, max_wrong):
    """The held-out figures cannot get worse without someone noticing."""
    records = load_golden_set(split="test")
    if route == "passage":
        passages = load_golden_passages()
        records = [
            {**r, "hypothetical_passage": passages[r["question"]]} for r in records
        ]

    outcome = evaluate(real, records)
    found = round(outcome["hit_rate"][5] * outcome["answerable"])
    served = deployed_outcomes(real, outcome["detail"])

    assert found >= min_found, f"{found} < {min_found}"
    assert served["answered_right"] >= min_right, (
        f"{served['answered_right']} < {min_right}"
    )
    assert served["answered_wrong"] <= max_wrong, (
        f"{served['answered_wrong']} > {max_wrong}"
    )
