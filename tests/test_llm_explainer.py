"""The LLM is replaced by scripted turns: what is tested is our side of the loop."""

import copy
import inspect
import json
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from src.api import main
from src.api.schemas import Explanation, LoanApplication
from src.config import CORPUS_PATH, EXPLAIN_MAX_SEARCHES, MODEL_PATH
from src.explainer import REASON_GROUPS
from src.llm_explainer import (
    SYSTEM_PROMPT,
    ExplanationError,
    build_client,
    invented_citations,
    provisions_in,
    write_explanation,
)

anthropic = pytest.importorskip(
    "anthropic", reason="optional 'genai' dependency group not installed"
)

ART_22 = "GDPR, Article 22(1-4) - Automated individual decision-making"
ART_7 = "AI Act, Article 7(2) - Amendments to Annex III"
RECITAL_71 = "GDPR, Recital 71"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Article 22 of the GDPR applies.", {"Article 22"}),
        ("See Article 22(1) and Recital 71.", {"Article 22", "Recital 71"}),
        ("Articles 13, 14 and 22", {"Article 13", "Article 14", "Article 22"}),
        ("AI Act, ANNEX III - High-risk AI systems", {"Annex III"}),
        ("The article is in force; annex it to the file.", set()),
    ],
)
def test_provisions_are_read_out_of_prose(text, expected):
    assert provisions_in(text) == expected


def test_every_citation_in_the_corpus_names_exactly_one_provision():
    """A format the parser cannot read would make a real citation look invented."""
    with CORPUS_PATH.open(encoding="utf-8") as handle:
        citations = {json.loads(line)["citation"] for line in handle}

    assert {c for c in citations if len(provisions_in(c.split(" - ")[0])) != 1} == set()


@pytest.mark.parametrize(
    ("summary", "citations", "invented"),
    [
        # Everything it cites was retrieved.
        ("Article 22 lets you contest this.", [ART_22], set()),
        # No law mentioned at all.
        ("The loan is large for the income.", [], set()),
        # The list names something the search did not return.
        ("You can contest this.", [ART_22, RECITAL_71], {RECITAL_71}),
        # The list is clean and the prose is not.
        ("Article 22 and Article 15 apply.", [ART_22], {"Article 15"}),
        # Both at once.
        ("Article 15 applies.", [RECITAL_71], {RECITAL_71, "Article 15"}),
        # Named in the title of a retrieved passage, never retrieved itself.
        ("Annex III lists this use.", [ART_7], {"Annex III"}),
    ],
    ids=["clean", "no-law", "in-the-list", "in-the-prose", "both", "in-a-title"],
)
def test_invented_citations_are_found(summary, citations, invented):
    explanation = Explanation(summary=summary, citations=citations)

    assert invented_citations(explanation, {ART_22, ART_7}) == invented


# --- The loop, against a scripted model ---

FACTS = {"decision": "reject", "application": {"loan_amnt": 12000}}


def wants_to_search(call_id="call_1", stop_reason="tool_use"):
    query = {"question": "What rights?", "hypothetical_passage": "The data subject"}
    block = SimpleNamespace(type="tool_use", id=call_id, input=query)
    return SimpleNamespace(stop_reason=stop_reason, content=[block])


def answers(summary="Article 22 applies.", citations=(ART_22,), stop_reason="end_turn"):
    text = json.dumps({"summary": summary, "citations": list(citations)})
    block = SimpleNamespace(type="text", text=text)
    return SimpleNamespace(stop_reason=stop_reason, content=[block])


class ScriptedClient:
    """Plays its turns in order and keeps a copy of every request it gets."""

    def __init__(self, *turns):
        self.turns = list(turns)
        self.requests = []
        self.messages = SimpleNamespace(create=self._create)

    def _create(self, **request):
        self.requests.append(copy.deepcopy(request))
        return self.turns.pop(0)


@pytest.fixture
def search():
    def run(question, hypothetical_passage):
        run.calls.append((question, hypothetical_passage))
        return {"passages": [{"citation": ART_22, "text": "..."}]}

    run.calls = []
    return run


def test_an_answer_without_searching_is_returned_as_is(search):
    client = ScriptedClient(answers("The loan is large for the income.", []))

    explanation = write_explanation(client, FACTS, search)

    assert explanation.summary == "The loan is large for the income."
    assert search.calls == []
    assert len(client.requests) == 1


def test_the_search_result_goes_back_to_the_model(search):
    asked = wants_to_search("call_7")
    client = ScriptedClient(asked, answers())

    explanation = write_explanation(client, FACTS, search)

    assert explanation.citations == [ART_22]
    assert search.calls == [("What rights?", "The data subject")]
    # The second request carries the whole conversation: what we asked, what the
    # model said, and the result tied to its request.
    first, said, result = client.requests[1]["messages"]
    assert json.loads(first["content"]) == FACTS
    assert said == {"role": "assistant", "content": asked.content}
    assert result["role"] == "user"
    assert result["content"][0]["type"] == "tool_result"
    assert result["content"][0]["tool_use_id"] == "call_7"
    assert ART_22 in result["content"][0]["content"]


def test_searches_are_capped_and_the_last_turn_must_answer(search):
    turns = [wants_to_search(f"call_{n}") for n in range(EXPLAIN_MAX_SEARCHES)]
    client = ScriptedClient(*turns, answers())

    write_explanation(client, FACTS, search)

    assert len(search.calls) == EXPLAIN_MAX_SEARCHES
    choices = [request["tool_choice"]["type"] for request in client.requests]
    assert choices == ["auto"] * EXPLAIN_MAX_SEARCHES + ["none"]


@pytest.mark.parametrize(
    "turn",
    [
        answers(stop_reason="refusal"),
        answers(stop_reason="max_tokens"),
        # Cut off while writing the request: it must not be run.
        wants_to_search(stop_reason="max_tokens"),
        answers("Recital 71 applies.", [RECITAL_71]),
        SimpleNamespace(
            stop_reason="end_turn", content=[SimpleNamespace(type="text", text="Hi")]
        ),
        SimpleNamespace(stop_reason="end_turn", content=[]),
    ],
    ids=["refusal", "cut-off", "cut-off-search", "invented", "not-json", "empty"],
)
def test_an_unusable_turn_is_never_served(search, turn):
    client = ScriptedClient(turn)

    with pytest.raises(ExplanationError):
        write_explanation(client, FACTS, search)
    assert search.calls == []


def test_a_failed_call_is_reported_as_no_explanation(search):
    def times_out(**request):
        raise anthropic.APITimeoutError(request=None)

    client = SimpleNamespace(messages=SimpleNamespace(create=times_out))

    with pytest.raises(ExplanationError, match="APITimeoutError"):
        write_explanation(client, FACTS, search)


def test_the_prompt_defines_every_reason_the_model_will_receive():
    assert [reason for reason in REASON_GROUPS if reason not in SYSTEM_PROMPT] == []


@pytest.fixture
def no_credentials(monkeypatch, tmp_path):
    """No key and no sign-in, whatever this machine has."""
    for name in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_PROFILE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))


def test_no_client_without_credentials(no_credentials, monkeypatch):
    assert build_client() is None

    monkeypatch.setenv("ANTHROPIC_API_KEY", "not-a-real-key")
    assert build_client() is not None


# --- The endpoint, against the real model and a scripted LLM ---

APPLICATION = LoanApplication.model_config["json_schema_extra"]["example"]


@pytest.mark.real_artifacts
@pytest.mark.skipif(not MODEL_PATH.exists(), reason="models/ artifacts not present")
class TestExplainEndpoint:
    @pytest.fixture
    def api(self, monkeypatch, search):
        # Rebuilt under this marker: another test may have cached a mocked model.
        monkeypatch.setattr(main, "_predictor", None)
        monkeypatch.setattr(main, "_rate_counts", {})
        monkeypatch.setattr(main, "_retriever", SimpleNamespace(search_payload=search))
        return TestClient(main.app)

    def test_without_credentials_the_decision_is_still_served(
        self, api, no_credentials
    ):
        response = api.post("/explain", json=APPLICATION)
        scored = api.post("/predict", json=APPLICATION).json()

        assert response.status_code == 200
        body = response.json()
        assert body["probability_default"] == pytest.approx(
            scored["probability_default"], abs=1e-4
        )
        assert body["threshold"] == scored["threshold_used"]
        assert body["explanation"] is None
        assert "no language model" in body["note"]

    def test_the_text_and_its_citations_are_served(self, api, monkeypatch):
        llm = ScriptedClient(wants_to_search(), answers())
        monkeypatch.setattr(main, "build_client", lambda: llm)

        body = api.post("/explain", json=APPLICATION).json()

        assert body["explanation"] == {
            "summary": "Article 22 applies.",
            "citations": [ART_22],
        }
        assert body["note"] is None

    def test_a_useless_answer_leaves_the_decision_standing(self, api, monkeypatch):
        llm = ScriptedClient(answers("Recital 71 applies.", [RECITAL_71]))
        monkeypatch.setattr(main, "build_client", lambda: llm)

        response = api.post("/explain", json=APPLICATION)

        assert response.status_code == 200
        body = response.json()
        assert body["decision"] in {"approve", "reject"}
        assert body["explanation"] is None
        # The reason is for the log; a caller is not told what was made up.
        assert "Recital" not in body["note"]

    def test_exactly_the_agreed_data_leaves_the_service(self, api, monkeypatch):
        llm = ScriptedClient(answers("The loan is small.", []))
        monkeypatch.setattr(main, "build_client", lambda: llm)

        api.post("/explain", json={**APPLICATION, "full_name": "Jane Doe"})

        (message,) = llm.requests[0]["messages"]
        sent = json.loads(message["content"])
        assert set(sent) == {
            "probability_default",
            "threshold",
            "decision",
            "average_applicant_probability",
            "reason_codes",
            "application",
        }
        assert sent["application"] == APPLICATION

    def test_the_endpoint_does_not_block_the_event_loop(self):
        assert not inspect.iscoroutinefunction(main.explain)
