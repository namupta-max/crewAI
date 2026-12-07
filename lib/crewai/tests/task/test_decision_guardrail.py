"""Tests for DecisionGuardrail, the threshold-based predicate guardrail."""

from dataclasses import dataclass
import math
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, Mock, patch

import pytest

from crewai.agent import Agent
from crewai.events.event_bus import crewai_event_bus
from crewai.events.types.llm_guardrail_events import (
    LLMGuardrailCompletedEvent,
    LLMGuardrailStartedEvent,
)
from crewai.hooks import InterceptionPoint
from crewai.hooks.dispatch import HookAborted, register_scoped, scoped_hooks
from crewai.llm import LLM
from crewai.llms.base_llm import BaseLLM
from crewai.llms.providers.openai.completion import OpenAICompletion
from crewai.llms.providers.openai.decisions import PredicateAnswer
from crewai.task import Task
from crewai.tasks.decision_guardrail import DecisionGuardrail, OpenAIDecisionsDecider
from crewai.tasks.task_output import TaskOutput
from crewai.utilities.guardrail import process_guardrail


INSTRUCTIONS = "The output greets the reader"


class FakeDecider:
    """Answers predicate questions from a script, recording each call.

    Script items are probabilities (answered under the asked name), any other
    answer object (returned as-is), or exceptions (raised).
    """

    def __init__(self, *script: Any) -> None:
        self.script = list(script)
        self.calls: list[dict[str, str]] = []

    def predicate(
        self, input: str, *, name: str, instructions: str
    ) -> PredicateAnswer | None:
        self.calls.append({"input": input, "name": name, "instructions": instructions})
        item = self.script.pop(0) if len(self.script) > 1 else self.script[0]
        if isinstance(item, BaseException):
            raise item
        if isinstance(item, float):
            return PredicateAnswer(name=name, probability=item)
        return item


def make_guardrail(*script: Any, threshold: float = 0.5) -> DecisionGuardrail:
    return DecisionGuardrail(INSTRUCTIONS, FakeDecider(*script), threshold=threshold)


@pytest.fixture
def task_output() -> TaskOutput:
    return TaskOutput(
        description="Greet",
        raw="Hello there",
        agent="Greeter",
        expected_output="A greeting",
    )


def mock_agent(*results: str) -> Mock:
    agent = Mock()
    agent.role = "test_agent"
    agent.crew = None
    agent.last_messages = []
    agent.execute_task.side_effect = list(results)
    return agent


# --- DecisionGuardrail called directly ---------------------------------------


def test_passes_and_keeps_original_output_above_threshold(task_output):
    assert make_guardrail(0.9)(task_output) == (True, "Hello there")


def test_fails_below_threshold_with_probability_in_message(task_output):
    success, message = make_guardrail(0.3)(task_output)

    assert success is False
    assert "0.300" in message
    assert "0.500" in message


@pytest.mark.parametrize("threshold", [0.0, 0.5, 1.0])
def test_equality_boundary(task_output, threshold):
    assert make_guardrail(threshold, threshold=threshold)(task_output)[0] is True
    if threshold > 0.0:
        just_below = math.nextafter(threshold, 0.0)
        assert make_guardrail(just_below, threshold=threshold)(task_output)[0] is False


@pytest.mark.parametrize(
    "threshold", [-0.1, 1.1, math.nan, math.inf, 10**400, True, "0.5", None]
)
def test_rejects_invalid_threshold(threshold):
    with pytest.raises(ValueError, match="threshold"):
        DecisionGuardrail(INSTRUCTIONS, FakeDecider(0.9), threshold=threshold)


@pytest.mark.parametrize("instructions", ["", "   "])
def test_rejects_empty_instructions(instructions):
    with pytest.raises(ValueError, match="instructions"):
        DecisionGuardrail(instructions, FakeDecider(0.9), threshold=0.5)


def test_missing_answer_fails_closed(task_output):
    success, message = make_guardrail(None)(task_output)

    assert success is False
    assert "No decision" in message


def test_mismatched_answer_name_fails_closed(task_output):
    other = PredicateAnswer(name="some_other_question", probability=1.0)

    success, message = make_guardrail(other)(task_output)

    assert success is False
    assert "some_other_question" in message


@pytest.mark.parametrize(
    "answer",
    [
        SimpleNamespace(name="task_output_check", probability=math.nan),
        SimpleNamespace(name="task_output_check", probability=-0.01),
        SimpleNamespace(name="task_output_check", probability=1.01),
        SimpleNamespace(name="task_output_check", probability=math.inf),
        SimpleNamespace(name="task_output_check", probability=10**400),
        SimpleNamespace(name="task_output_check", probability="0.9"),
        SimpleNamespace(name="task_output_check", probability=None),
        SimpleNamespace(name="task_output_check", probability=True),
        SimpleNamespace(name="task_output_check"),
    ],
)
def test_malformed_probability_fails_closed(task_output, answer):
    guardrail = make_guardrail(answer, threshold=0.0)

    success, _ = guardrail(task_output)

    assert success is False
    assert guardrail.last_answer is None


def test_decider_error_fails_closed(task_output):
    success, message = make_guardrail(RuntimeError("service unavailable"))(task_output)

    assert success is False
    assert "service unavailable" in message


def test_hook_aborted_propagates(task_output):
    guardrail = make_guardrail(HookAborted(reason="denied by policy"))

    with pytest.raises(HookAborted, match="denied by policy"):
        guardrail(task_output)


def test_last_answer_tracks_latest_evaluation(task_output):
    guardrail = make_guardrail(0.9, 0.2, None, RuntimeError("boom"))

    guardrail(task_output)
    assert guardrail.last_answer == PredicateAnswer(
        name="task_output_check", probability=0.9
    )
    guardrail(task_output)
    assert guardrail.last_answer is not None
    assert guardrail.last_answer.probability == 0.2
    guardrail(task_output)
    assert guardrail.last_answer is None
    guardrail(task_output)
    assert guardrail.last_answer is None


@dataclass(frozen=True)
class AdapterAnswer:
    """An adapter's own answer type, unrelated to PredicateAnswer."""

    name: str
    probability: float


def test_accepts_answer_types_other_than_predicate_answer(task_output):
    answer = AdapterAnswer(name="task_output_check", probability=0.9)
    guardrail = make_guardrail(answer)

    assert guardrail(task_output) == (True, "Hello there")
    assert guardrail.last_answer is answer


def test_decider_receives_raw_output_name_and_instructions(task_output):
    decider = FakeDecider(0.9)
    guardrail = DecisionGuardrail(
        INSTRUCTIONS, decider, threshold=0.5, name="greets_reader"
    )

    guardrail(task_output)

    assert decider.calls == [
        {"input": "Hello there", "name": "greets_reader", "instructions": INSTRUCTIONS}
    ]


# --- Through Task and process_guardrail --------------------------------------


def test_task_accepts_decision_guardrail_and_keeps_output():
    decider = FakeDecider(0.9)
    task = Task(
        description="Greet",
        expected_output="A greeting",
        guardrail=DecisionGuardrail(INSTRUCTIONS, decider, threshold=0.5),
    )

    result = task.execute_sync(agent=mock_agent("Hello there"))

    assert result.raw == "Hello there"
    assert len(decider.calls) == 1


def test_task_retries_after_low_probability_then_passes():
    decider = FakeDecider(0.2, 0.9)
    agent = mock_agent("bad", "good")
    task = Task(
        description="Greet",
        expected_output="A greeting",
        guardrail=DecisionGuardrail(INSTRUCTIONS, decider, threshold=0.5),
    )

    result = task.execute_sync(agent=agent)

    assert result.raw == "good"
    assert task.retry_count == 1
    assert [call["input"] for call in decider.calls] == ["bad", "good"]
    retry_context = agent.execute_task.call_args_list[1].kwargs["context"]
    assert "probability 0.200 < required 0.500" in retry_context


def test_task_raises_when_retries_exhausted():
    decider = FakeDecider(0.1)
    task = Task(
        description="Greet",
        expected_output="A greeting",
        guardrail=DecisionGuardrail(INSTRUCTIONS, decider, threshold=0.5),
        guardrail_max_retries=1,
    )

    with pytest.raises(Exception, match="validation after 1 retries") as exc_info:
        task.execute_sync(agent=mock_agent("bad", "still bad"))

    assert "probability 0.100" in str(exc_info.value)
    assert len(decider.calls) == 2


def test_task_never_approves_when_decider_keeps_failing():
    decider = FakeDecider(RuntimeError("service unavailable"))
    task = Task(
        description="Greet",
        expected_output="A greeting",
        guardrail=DecisionGuardrail(INSTRUCTIONS, decider, threshold=0.5),
        guardrail_max_retries=2,
    )

    with pytest.raises(Exception, match="service unavailable"):
        task.execute_sync(agent=mock_agent("one", "two", "three"))

    assert len(decider.calls) == 3


def test_started_event_classifies_decision_guardrail(task_output):
    started: list[LLMGuardrailStartedEvent] = []
    completed: list[LLMGuardrailCompletedEvent] = []
    guardrail = DecisionGuardrail(
        INSTRUCTIONS, FakeDecider(0.9), threshold=0.5, name="greets_reader"
    )

    with crewai_event_bus.scoped_handlers():

        @crewai_event_bus.on(LLMGuardrailStartedEvent)
        def _on_started(_source: Any, event: LLMGuardrailStartedEvent) -> None:
            started.append(event)

        @crewai_event_bus.on(LLMGuardrailCompletedEvent)
        def _on_completed(_source: Any, event: LLMGuardrailCompletedEvent) -> None:
            completed.append(event)

        process_guardrail(output=task_output, guardrail=guardrail, retry_count=0)
        crewai_event_bus.flush(timeout=5)

    assert len(started) == 1
    assert started[0].guardrail_type == "decision"
    assert started[0].guardrail_name == "greets_reader"
    assert started[0].guardrail == f"Decision predicate: {INSTRUCTIONS}"
    assert len(completed) == 1
    assert completed[0].success is True


@pytest.mark.asyncio
@patch("crewai.Agent.aexecute_task", new_callable=AsyncMock)
async def test_async_task_with_decision_guardrail(mock_execute: AsyncMock) -> None:
    mock_execute.return_value = "Hello there"
    agent = Agent(role="Greeter", goal="Greet", backstory="Friendly", llm="gpt-4o-mini")
    decider = FakeDecider(0.9)
    task = Task(
        description="Greet",
        expected_output="A greeting",
        agent=agent,
        guardrail=DecisionGuardrail(INSTRUCTIONS, decider, threshold=0.5),
    )

    result = await task.aexecute_sync()

    assert result.raw == "Hello there"
    assert len(decider.calls) == 1


# --- A native OpenAI LLM as the decider (Decisions API) ---------------------


def predicate_payload(*answers: dict[str, Any]) -> dict[str, Any]:
    """A Decisions response holding these answers."""
    return {
        "model": "gpt-6-luna",
        "answers": list(answers),
        "usage": {"input_tokens": 172, "output_tokens": 0, "total_tokens": 172},
    }


def predicate(probability: float, name: str = "task_output_check") -> dict[str, Any]:
    return {"type": "predicate", "name": name, "probability": probability}


class FakeOpenAIClient:
    """Stands in for ``OpenAI``. It only has ``post``, so any other use fails.

    Payloads are returned in order; the last one repeats.
    """

    def __init__(self, *payloads: object) -> None:
        self.payloads = list(payloads)
        self.requests: list[tuple[str, dict[str, Any]]] = []

    def post(self, path: str, *, body: dict[str, Any], cast_to: object) -> object:
        self.requests.append((path, body))
        return self.payloads.pop(0) if len(self.payloads) > 1 else self.payloads[0]


@pytest.fixture
def openai_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")


def openai_llm(*payloads: object) -> tuple[OpenAICompletion, FakeOpenAIClient]:
    client = FakeOpenAIClient(*payloads)
    llm = OpenAICompletion(model="gpt-6-luna")
    llm._client = client
    return llm, client


def llm_guardrail(
    *payloads: object,
) -> tuple[DecisionGuardrail, OpenAICompletion, FakeOpenAIClient]:
    llm, client = openai_llm(*payloads)
    return DecisionGuardrail(INSTRUCTIONS, decider=llm, threshold=0.8), llm, client


@pytest.mark.usefixtures("openai_key")
class TestOpenAIDecider:
    def test_llm_factory_result_is_accepted_as_the_decider(self):
        llm = LLM(model="gpt-6-luna", provider="openai")

        guardrail = DecisionGuardrail(INSTRUCTIONS, decider=llm, threshold=0.8)

        assert isinstance(guardrail.decider, OpenAIDecisionsDecider)
        assert guardrail.decider.llm is llm

    def test_sends_one_predicate_question_about_the_output(self, task_output):
        guardrail, _, client = llm_guardrail(predicate_payload(predicate(0.92)))

        guardrail(task_output)

        assert client.requests == [
            (
                "/decisions",
                {
                    "model": "gpt-6-luna",
                    "input": "Hello there",
                    "questions": [
                        {
                            "type": "predicate",
                            "name": "task_output_check",
                            "instructions": INSTRUCTIONS,
                        }
                    ],
                },
            )
        ]

    def test_passes_at_or_above_threshold(self, task_output):
        guardrail, _, _ = llm_guardrail(predicate_payload(predicate(0.8)))

        assert guardrail(task_output) == (True, "Hello there")
        assert guardrail.last_answer == PredicateAnswer(
            name="task_output_check", probability=0.8
        )

    def test_fails_below_threshold(self, task_output):
        guardrail, _, _ = llm_guardrail(predicate_payload(predicate(0.31)))

        success, message = guardrail(task_output)

        assert success is False
        assert "probability 0.310 < required 0.800" in message

    def test_leaves_the_callers_llm_unchanged(self, task_output):
        guardrail, llm, _ = llm_guardrail(predicate_payload(predicate(0.9)))

        guardrail(task_output)

        assert llm.api == "completions"
        assert llm.questions is None
        assert llm.decision_input is None

    def test_token_usage_counts_toward_the_callers_llm(self, task_output):
        guardrail, llm, _ = llm_guardrail(predicate_payload(predicate(0.9)))

        guardrail(task_output)
        guardrail(task_output)

        usage = llm.get_token_usage_summary()
        assert usage.prompt_tokens == 344
        assert usage.successful_requests == 2

    def test_a_refusal_fails_closed(self, task_output):
        refusal = {"type": "refusal", "name": "task_output_check"}
        guardrail, _, _ = llm_guardrail(predicate_payload(refusal))

        success, message = guardrail(task_output)

        assert success is False
        assert "missing or refused" in message
        assert guardrail.last_answer is None

    def test_a_missing_answer_fails_closed(self, task_output):
        guardrail, _, _ = llm_guardrail(predicate_payload())

        success, message = guardrail(task_output)

        assert success is False
        assert "missing or refused" in message

    def test_a_non_predicate_answer_fails_closed(self, task_output):
        choice = {
            "type": "choice",
            "name": "task_output_check",
            "choice": "yes",
            "probabilities": [
                {"value": "yes", "probability": 0.99},
                {"value": "no", "probability": 0.01},
            ],
            "confidence": 0.99,
        }
        guardrail, _, _ = llm_guardrail(predicate_payload(choice))

        success, message = guardrail(task_output)

        assert success is False
        assert "Expected a predicate answer, got a 'choice' answer" in message

    def test_more_than_one_answer_fails_closed(self, task_output):
        guardrail, _, _ = llm_guardrail(
            predicate_payload(predicate(0.9), predicate(0.9, name="extra"))
        )

        success, message = guardrail(task_output)

        assert success is False
        assert "Expected 1 answer, got 2" in message

    @pytest.mark.parametrize(
        "payload",
        [
            predicate_payload(predicate(1.5)),
            predicate_payload({"type": "mystery", "name": "task_output_check"}),
            {"model": "gpt-6-luna"},
            "not json",
        ],
        ids=[
            "probability-out-of-range",
            "unknown-answer-type",
            "no-answers",
            "not-an-object",
        ],
    )
    def test_an_unparseable_response_fails_closed(self, task_output, payload):
        guardrail, _, _ = llm_guardrail(payload)

        success, message = guardrail(task_output)

        assert success is False
        assert message.startswith("Decision guardrail could not evaluate the output")

    @pytest.mark.parametrize("raw", ["", "   \n"])
    def test_a_blank_output_fails_closed_without_a_request(self, raw):
        guardrail, _, client = llm_guardrail(predicate_payload(predicate(1.0)))
        output = TaskOutput(description="Greet", raw=raw, agent="Greeter")

        success, message = guardrail(output)

        assert success is False
        assert "no output to evaluate" in message
        assert client.requests == []

    def test_a_hook_abort_on_the_decisions_call_propagates(self, task_output):
        guardrail, _, client = llm_guardrail(predicate_payload(predicate(1.0)))

        def deny(_ctx: Any) -> None:
            raise HookAborted(reason="decisions denied by policy")

        with scoped_hooks():
            register_scoped(InterceptionPoint.PRE_MODEL_CALL, deny)
            with pytest.raises(HookAborted, match="decisions denied by policy"):
                guardrail(task_output)

        assert client.requests == []

    def test_task_retries_until_the_decision_passes(self):
        llm, client = openai_llm(
            predicate_payload(predicate(0.2)), predicate_payload(predicate(0.95))
        )
        agent = mock_agent("bad", "good")
        task = Task(
            description="Greet",
            expected_output="A greeting",
            guardrail=DecisionGuardrail(INSTRUCTIONS, decider=llm, threshold=0.8),
        )

        result = task.execute_sync(agent=agent)

        assert result.raw == "good"
        assert task.retry_count == 1
        assert [body["input"] for _, body in client.requests] == ["bad", "good"]


def test_a_non_openai_llm_is_rejected_at_construction():
    with pytest.raises(TypeError, match="native OpenAI LLM"):
        DecisionGuardrail(INSTRUCTIONS, decider=Mock(spec=BaseLLM), threshold=0.5)


def test_a_decider_without_predicate_is_rejected_at_construction():
    with pytest.raises(TypeError, match="predicate"):
        DecisionGuardrail(INSTRUCTIONS, decider=object(), threshold=0.5)
