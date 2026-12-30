# `/explain`: a written, cited explanation of a decision

**Status:** approved · **Branch:** `feat/explain-endpoint`

## Goal
The repo can score an application, name the reasons and find the law that applies, but nothing joins
the three. An MCP client can, because it brings its own LLM; the API cannot, because no code here
calls one. `POST /explain` returns the decision with a short text a person can read, citing only
provisions the search returned.

## Expected behaviour
Request: the same `LoanApplication` body as `/predict`. The steps, and who takes each:

| Step | Done by |
|---|---|
| 1. Score the application and rank the reasons | code (`RiskExplainer`) |
| 2. Decide what to look up, and write the hypothetical passage | LLM, through one tool: `search_regulation` |
| 3. Run the search | code (`CorpusRetriever.search_payload`) |
| 4. Write the explanation in a fixed structure | LLM (structured output, validated by Pydantic) |
| 5. Check that every citation came out of step 3 | code |

Response: `probability_default`, `threshold`, `decision`, `average_applicant_probability` and
`reason_codes`, always from code and in the shape the MCP tool returns, plus `explanation` (`summary` and `citations`) or `null` with a `note` saying why.

## Decisions
Agreed with the owner on 2026-12-28.

1. **The LLM never produces the number.** It receives the decision already made. The alternative, an
   agent with every tool, can skip scoring or misquote the probability, and gains nothing: scoring
   always happens. The search is worth handing over because the HyDE route needs a written passage,
   which is what takes hit-rate@5 from 72% to 98%.
2. **If the LLM fails, answer 200 with `explanation: null`.** That covers a missing key, a timeout, a
   refusal, invalid output and an unknown citation. The decision and its reasons are still correct.
3. **An invented citation discards the whole explanation.** Dropping only the citation would leave
   the sentence that relied on it. The prose is checked as well as the list: every article, annex or
   recital it names must have been retrieved. Naming the right number of the wrong act in the prose
   is not caught.
4. **Send the application too, so the text can be concrete.** The provider receives the decision, the
   threshold, the probability, the reasons and the fields of `LoanApplication`. The first draft held
   the fields back; the owner chose a specific text over sending less. None of them identifies a
   person (there is no name, address or document number), but with real applicants this would be
   personal data sent to a processor, and would need a contract and a legal basis first.
5. **Off in the public deployment.** The rate limit allows 60 requests per minute and address, which
   protects the CPU and not a bill: at an estimated $0.002 per call, one address could spend about
   $170 a day. Without a key the endpoint degrades as in 2, so nothing else needs a switch.

## Changed after the first real call
Agreed with the owner on 2026-12-30. The text was right about the applicant, partly by luck, and
incomplete about the law:

- **Each reason now carries `facts`,** the contribution of every application field in it. The model
  only had the group's sign and assumed that every field shared it. In `credit_risk_fe_test.csv`
  some field pulls the other way in 47% (stability) and 49% (affordability) of the rejected
  applications. It is done in the function the MCP tool shares, which had the same gap.
- **The prompt asks for the limits of a right, not only the right.** The text said that the applicant
  may refuse an automated decision and left out Article 22(2), which was in the passage it cited.

## How the LLM is called
- Official `anthropic` SDK, in the `genai` group (`>=1,<2`; resolves next to the current pins).
- `claude-haiku-5-5`, following the earlier decision to default to a small model. Named in
  `src/config.py`, next to `max_tokens`, the timeout and the cap on searches (2).
- A hand-written loop rather than the SDK's tool runner: the cap on searches and the record of what
  each search returned are the parts that matter here, and the runner hides them.
- The estimate above assumes 10,000 input and 2,000 output tokens. The five passages of one search
  measure 9,200 characters at the median and 12,100 at most. The first real call replaces it.

## Plan
1. `src/api/schemas.py`: the response contract.
2. `src/llm_explainer.py`: the loop, the citation check, the failure cases.
3. `src/api/main.py`: the endpoint.
4. Tests with a fake client, then one real call.

## Acceptance criteria
- [x] `uv run pytest tests/test_llm_explainer.py`: with a fake client and no network, it covers a
      search followed by an answer, the cap on searches, an invented citation, a refusal, truncated
      output and a timeout.
- [x] A test pins what is sent: the decision, the reasons and the `LoanApplication` fields, nothing else.
- [x] `/explain` without a key returns 200, the same probability as `/predict`, and
      `explanation: null` with a note.
- [x] One real call, run by hand: response, tokens and cost pasted below.
- [x] A field that pulls against its group is visible in `facts`, and the fields add up to the group.
- [x] The image builds, and `/health`, `/predict` and `/explain` (without a key) answer in it.
- [x] `uv run ruff check . && uv run ruff format --check . && uv run pytest`

## Out of scope
- Judging whether the text is faithful to the passages (task 3A).
- Logging tokens, cost and latency per request (task 3C).
- A malicious passage planted in the corpus (task 3D).
- Languages other than English, streaming, and storing explanations.
- Enabling it in AWS: that needs a key in a secret store and a spending limit first.

## Verification log
Run on 2026-12-29.

- 238 tests pass, 29 of them new; ruff check and format clean.
- Real model, corpus and SDK, with only the server faked: one search, two requests of 4,095 and
  14,786 characters, and both citations accepted.
- Image: healthy in about 7 s. `/predict` and `/regulation/search` answer as before; `/explain`
  without a key returns 200, `explanation: null` and the note; an invalid body, 422. The first
  attempts to build failed while downloading from outside, at two different steps, and a retry
  succeeded with the same files, so the cause was the network and not this change.
- First real call, 2026-12-30, on a rejected application: one search, two requests, 6,524 input and
  1,057 output tokens, $0.00118, 9.5 s in total (4.0 s and 4.3 s waiting for the model). It cited
  GDPR Article 22 and Recital 71, both retrieved:

> Your application was rejected because the model's estimated probability of default, about 0.999, is
> far above the lender's cutoff of 0.39. The factors that weighed most against you were
> affordability: your income is $30,000 and you asked to borrow $12,000, which is 40% of a year's
> income. Your short employment history of 2 years and your rented home also counted against you, as
> did the loan grade of D the lender assigned and the 15.5% yearly interest rate. A previous default
> on your file was not a meaningful factor in this decision. The loan's stated purpose, a personal
> loan, worked slightly in your favour.
>
> The decision was made by an automated model, and you have rights over that kind of decision. Under
> GDPR Article 22, you have the right not to be subject to a decision based solely on automated
> processing that significantly affects you. You can ask for human intervention, express your point
> of view, and contest the decision. Recital 71 also states that you should be able to obtain an
> explanation of the decision reached. To exercise these rights, contact the lender directly and ask
> for a review by a person.

Run again on 2026-12-30, after the two changes above.

- 240 tests pass; ruff check and format clean. `evaluate_retrieval` is identical to
  `results/retrieval_eval.csv`.
- Image: `/predict` and `/regulation/search` answer; `/explain` without a key returns 200 with
  `facts`, `explanation: null` and the note; an invalid body, 422.
- Two real calls, one search each. The first application again: 7,181 input and 1,684 output tokens,
  $0.00156, 10.3 s. One whose employment counts against it inside a favourable group: 7,151 and
  1,578, $0.00150, 8.8 s.
- Facts: every direction in both texts matches its number. In the second, employment is reported
  against the applicant and the mortgage in their favour, which the group alone would have hidden.
- Law: both texts now give the exceptions in Article 22(2) and leave open whether they apply.
- **Known error, not fixed:** the second text says that the lender must offer human intervention
  under all three exceptions. Article 22(3) says so for contract and consent, not for a decision
  authorised by law; Recital 71 only says that it should. The first text got this right with the same
  prompt. Two calls cannot show how often it happens, so it goes to task 3A instead of another
  rewording.
