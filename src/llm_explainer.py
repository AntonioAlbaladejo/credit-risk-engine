"""Written explanation of a decision, drafted by an LLM and checked by code.

The model writes; it never scores and never decides. Whatever it writes about
the law is only served if the search returned the provision it leans on, which
is what this module enforces.
"""

import json
import re
from collections.abc import Callable
from typing import TYPE_CHECKING

from pydantic import ValidationError

from src.api.schemas import Explanation
from src.config import (
    EXPLAIN_MAX_SEARCHES,
    EXPLAIN_MAX_TOKENS,
    EXPLAIN_MODEL,
    EXPLAIN_TIMEOUT_SECONDS,
)

if TYPE_CHECKING:
    from anthropic import Anthropic
    from anthropic.types import Message

SYSTEM_PROMPT = """\
You explain a credit decision to the person who applied. A statistical model has \
already made it: report it, never revise it or give an opinion on it.

You receive JSON with the decision, the probability of default, the threshold at \
or above which applications are rejected, the reason codes (strongest first) and \
the application itself. Amounts are in dollars, `loan_int_rate` is a yearly \
percentage, `loan_percent_income` is a fraction (0.4 means 40% of a year's income), \
`person_emp_length` is in years, and `cb_person_default_on_file` is 1 when there is \
a previous default.

What each reason groups: affordability is income, amount and the ratio between them; \
loan_grade is the grade the lender assigned; interest_rate is the rate; stability is \
age, years employed and housing; loan_purpose is what the loan is for; \
credit_history is a previous default.

Reasons: say which facts of the application weighed most and in which direction. \
Each reason has a `contribution` and, in `facts`, the contribution of every field in \
it: positive counted against the applicant, negative in their favour. A field can go \
against its own group, so take the direction of a fact from its own number, never \
from the group. Contributions are in log-odds: use their sign and their order, never \
quote them or turn them into a percentage, and leave out those close to zero.

Law: before you write, search for the rights the applicant has over this decision. \
When you mention a right, also give the exceptions and limits that the passage \
states, and only those. Do not assume that an exception applies to the applicant. \
Name only provisions the search returned, and copy the `citation` of each one you \
rely on into `citations`, character by character. A passage may mention other \
provisions; do not name those. If the search returns nothing, leave the law out.

Style: two short paragraphs of plain English, addressed to the applicant as "you".
"""

SEARCH_TOOL = {
    "name": "search_regulation",
    "description": (
        "Search the full text of the GDPR and the EU AI Act. Returns up to five "
        "passages, each with the `citation` that names it. An empty list means "
        "the corpus does not answer the question."
    ),
    "strict": True,
    "input_schema": {
        "type": "object",
        "properties": {
            "question": {
                "type": "string",
                "description": "What you need to know, as one question in English.",
            },
            "hypothetical_passage": {
                "type": "string",
                "description": (
                    "The provision you would expect to find: two or three sentences "
                    'in English, in the register of EU legislation ("shall", "the '
                    'controller"), with no article numbers. It is matched against '
                    "the corpus instead of the question."
                ),
            },
        },
        "required": ["question", "hypothetical_passage"],
        "additionalProperties": False,
    },
}


class ExplanationError(Exception):
    """The LLM produced nothing that can be served."""


# "Article 22", "Articles 13 and 14", "ANNEX III", "Recital 71".
_PROVISION = re.compile(
    r"\b((?i:article|annex|recital))(?:s|es)?\s+"
    r"((?:\d+|[IVXL]+)\b(?:(?:,\s*(?:and\s+|or\s+)?|\s+and\s+|\s+or\s+)(?:\d+|[IVXL]+)\b)*)"
)


def provisions_in(text: str) -> set[str]:
    """List the provisions a text names, without act or paragraph.

    The act is dropped because prose puts it anywhere ("Article 22 of the GDPR",
    "under the GDPR, Article 22"), so naming the right number of the wrong act
    goes unnoticed here. The exact check on `Explanation.citations` covers it.

    Args:
        text: Prose, or a citation as the corpus writes it.

    Returns:
        Labels such as ``{"Article 22", "Annex III"}``.
    """
    without_paragraphs = re.sub(r"\([^)]*\)", "", text)
    return {
        f"{kind.capitalize()} {number}"
        for kind, numbers in _PROVISION.findall(without_paragraphs)
        for number in re.findall(r"\d+|[IVXL]+", numbers)
    }


def invented_citations(explanation: Explanation, retrieved: set[str]) -> set[str]:
    """Find what the model cites that the search never returned.

    Args:
        explanation: What the model wrote.
        retrieved: The `citation` of every passage served to it.

    Returns:
        The offending citations, from the list and from the prose. Empty means
        everything it leans on was really retrieved.
    """
    # The title is left out: "Article 7(2) - Amendments to Annex III" brings
    # Article 7, not Annex III.
    retrieved_provisions = set()
    for citation in retrieved:
        retrieved_provisions |= provisions_in(citation.split(" - ")[0])

    invented_in_list = set(explanation.citations) - retrieved
    invented_in_text = provisions_in(explanation.summary) - retrieved_provisions
    return invented_in_list | invented_in_text


def build_client() -> "Anthropic | None":
    """Create the API client, or None when this deployment cannot use one.

    Without credentials the SDK builds a client all the same and only fails,
    with a bare TypeError, once a request is made. Asking first tells "not
    configured" from "broken".
    """
    try:
        from anthropic import Anthropic
    except ImportError:
        return None
    client = Anthropic(timeout=EXPLAIN_TIMEOUT_SECONDS, max_retries=1)
    if not (client.api_key or client.auth_token or client.credentials):
        return None
    return client


def _ask(client: "Anthropic", messages: list[dict], may_search: bool) -> "Message":
    """Send the whole conversation and return the model's next turn.

    Args:
        client: The Anthropic client.
        messages: Everything said so far. The API keeps no memory of its own.
        may_search: False forces an answer with what it already has.

    Raises:
        ExplanationError: The API could not be reached or refused the request.
    """
    from anthropic import AnthropicError

    try:
        return client.messages.create(
            model=EXPLAIN_MODEL,
            max_tokens=EXPLAIN_MAX_TOKENS,
            system=SYSTEM_PROMPT,
            messages=messages,
            tools=[SEARCH_TOOL],
            # One search per turn, so that counting turns counts searches.
            tool_choice=(
                {"type": "auto", "disable_parallel_tool_use": True}
                if may_search
                else {"type": "none"}
            ),
            output_config={
                "effort": "medium",
                "format": {
                    "type": "json_schema",
                    "schema": Explanation.model_json_schema(),
                },
            },
        )
    except AnthropicError as e:
        raise ExplanationError(f"the API call failed: {type(e).__name__}") from e


def _run_searches(
    response: "Message", search: Callable[..., dict], retrieved: set[str]
) -> list[dict]:
    """Run the searches the model asked for, noting what each one returned.

    Args:
        response: A turn that stopped to use the tool.
        search: `CorpusRetriever.search_payload`, or anything with its shape.
        retrieved: Citations served so far. Updated in place.

    Returns:
        One `tool_result` per request, tied to it by `tool_use_id`.
    """
    results = []
    for block in response.content:
        if block.type == "tool_use":
            found = search(**block.input)
            retrieved.update(passage["citation"] for passage in found["passages"])
            results.append(
                {
                    "type": "tool_result",
                    "tool_use_id": block.id,
                    "content": json.dumps(found),
                }
            )
    return results


def _read_answer(response: "Message", retrieved: set[str]) -> Explanation:
    """Turn the final turn into an explanation, or refuse to serve it.

    Raises:
        ExplanationError: It did not finish, is not the agreed JSON, or cites
            something the search never returned.
    """
    if response.stop_reason != "end_turn":
        raise ExplanationError(f"the model stopped early: {response.stop_reason}")
    text = next((b.text for b in reversed(response.content) if b.type == "text"), "")
    try:
        explanation = Explanation.model_validate_json(text)
    except ValidationError as e:
        raise ExplanationError("the model did not return the agreed JSON") from e
    if invented := invented_citations(explanation, retrieved):
        raise ExplanationError(f"cited but never retrieved: {sorted(invented)}")
    return explanation


def write_explanation(
    client: "Anthropic", facts: dict, search: Callable[..., dict]
) -> Explanation:
    """Have the model explain a decision, searching the law when it asks to.

    Args:
        client: The Anthropic client.
        facts: The decision, its reasons and the application, as plain data.
        search: Called with `question` and `hypothetical_passage`.

    Returns:
        An explanation whose every citation was retrieved during this call.

    Raises:
        ExplanationError: The model produced nothing that can be served.
    """
    messages = [{"role": "user", "content": json.dumps(facts)}]
    retrieved: set[str] = set()

    # The last turn may not search, so it always ends in an answer.
    for turn in range(EXPLAIN_MAX_SEARCHES + 1):
        response = _ask(client, messages, may_search=turn < EXPLAIN_MAX_SEARCHES)
        if response.stop_reason == "tool_use":
            messages.append({"role": "assistant", "content": response.content})
            messages.append(
                {"role": "user", "content": _run_searches(response, search, retrieved)}
            )
        else:
            break

    return _read_answer(response, retrieved)
