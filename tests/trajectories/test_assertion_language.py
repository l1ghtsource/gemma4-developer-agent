import json

import pytest
from jsonschema import Draft202012Validator

from gemma4_agent.trajectories.assertion_language import literal_navigation_hypothesis
from gemma4_agent.trajectories.assertion_review import (
    AssertionAssessment,
    AssertionReview,
    assertion_review_request,
    validate_assertion_review,
)
from gemma4_agent.trajectories.contracts import CollectionConfig
from gemma4_agent.trajectories.structured import stage_response_format


@pytest.mark.parametrize(
    "text", ["In strategies.py probably.", "In `pkg/strategies.py` perhaps.", "In module.py maybe."]
)
def test_path_only_uncertain_navigation_has_no_implementation_predicate(text: str) -> None:
    assert literal_navigation_hypothesis(text)
    messages = [
        {"role": "system", "content": "policy"},
        {"role": "user", "content": "Inspect source."},
        {"role": "assistant", "content": text},
    ]
    request = assertion_review_request(messages, 2)
    payload = json.loads(request[-1]["content"])
    assert payload["assertions"][0]["text"] == text
    assert payload["assertions"][0]["nonfactual_syntax"] == "path_only_navigation_hypothesis_v1"
    config = CollectionConfig.model_construct(structured_output="json_schema")
    schema = stage_response_format(config, request)["json_schema"]["schema"]
    review = AssertionReview(
        assessments=[
            AssertionAssessment(
                claim_source_id="a2-content-0",
                status="nonfactual",
                evidence=[],
                explanation="A path-only navigation hypothesis, not an observation.",
            )
        ]
    )
    Draft202012Validator(schema).validate(review.model_dump())
    validate_assertion_review(review, messages, 2)
    review.assessments[0].status = "unestablished"
    assert list(Draft202012Validator(schema).iter_errors(review.model_dump()))
    with pytest.raises(ValueError, match="outside factual assertion scope"):
        validate_assertion_review(review, messages, 2)


@pytest.mark.parametrize(
    "text",
    [
        "In strategies.py probably contains Parser.",
        "In strategies.py probably. It defines Parser.",
        "In strategies.py.",
        "Probably class Parser exists.",
        "In /usr/lib/module.py probably.",
        "In ../module.py probably.",
        "In `module.py probably.",
        "In module.py probably, with default zero.",
    ],
)
def test_uncertainty_word_never_exempts_an_added_factual_predicate(text: str) -> None:
    assert not literal_navigation_hypothesis(text)
