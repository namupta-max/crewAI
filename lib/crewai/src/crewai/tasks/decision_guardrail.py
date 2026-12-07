"""Guardrail that approves a task output from a typed predicate decision.

The guardrail asks one predicate question about the output through a
:class:`PredicateDecider` and passes only when the returned probability meets
a caller-configured threshold. A native OpenAI ``LLM`` can be passed as the
decider directly; it is wrapped in :class:`OpenAIDecisionsDecider`, which asks
the question through the OpenAI Decisions API.

This module deliberately avoids ``from __future__ import annotations``: the
Task guardrail validator inspects ``__call__``'s return annotation at runtime
and requires a real ``tuple[bool, Any]``, not a string.
"""

from typing import Any, Protocol

from crewai.lite_agent_output import LiteAgentOutput
from crewai.llms.base_llm import BaseLLM
from crewai.llms.providers.openai.decisions import (
    Decision,
    DecisionResponseError,
    PredicateAnswer,
    PredicateQuestion,
    Refusal,
)
from crewai.tasks.task_output import TaskOutput


class PredicateAnswerLike(Protocol):
    """What :class:`DecisionGuardrail` reads from a predicate answer.

    Adapters may return :class:`PredicateAnswer` or their own answer type, as
    long as it exposes these read-only attributes.
    """

    @property
    def name(self) -> str | None:
        """The question name echoed back by the decider."""
        ...

    @property
    def probability(self) -> float:
        """Estimated probability, from 0 to 1, that the predicate holds."""
        ...


class PredicateDecider(Protocol):
    """What :class:`DecisionGuardrail` needs from a decisions adapter."""

    def predicate(
        self, input: str, *, name: str, instructions: str
    ) -> PredicateAnswerLike | None:
        """Ask one predicate question about ``input``.

        Returns:
            The answer, or None when no answer was produced for the question
            (missing or refused).

        Raises:
            Exception: On API or transport errors.
        """
        ...


class OpenAIDecisionsDecider:
    """Answer predicate questions with the OpenAI Decisions API.

    Each question is sent through a copy of ``llm`` switched to
    ``api="decisions"``, so the caller's LLM is left unchanged. The copy shares
    the original's client and token counters, so usage still counts toward
    ``llm``.

    Args:
        llm: A native OpenAI LLM, for example
            ``LLM(model="gpt-6-luna", provider="openai")``.

    Raises:
        TypeError: ``llm`` is not a native OpenAI LLM.
    """

    def __init__(self, llm: BaseLLM) -> None:
        from crewai.llms.providers.openai.completion import OpenAICompletion

        if not isinstance(llm, OpenAICompletion):
            raise TypeError(
                "OpenAIDecisionsDecider needs a native OpenAI LLM, such as "
                'LLM(model=..., provider="openai"), '
                f"got {type(llm).__name__}"
            )
        self.llm = llm

    def predicate(
        self, input: str, *, name: str, instructions: str
    ) -> PredicateAnswer | None:
        """Ask one predicate question about ``input``.

        Returns:
            The predicate answer, or None when the model refused or returned
            no answer.

        Raises:
            ValueError: ``input`` is blank, so there is nothing to evaluate.
            DecisionResponseError: The response holds something other than one
                predicate answer, or could not be parsed.
        """
        if not input.strip():
            raise ValueError("there is no output to evaluate")
        decisions_llm = self.llm.model_copy(
            update={
                "api": "decisions",
                "questions": [PredicateQuestion(name=name, instructions=instructions)],
                "decision_input": input,
                "stream": False,
            }
        )
        decision = decisions_llm.call(input)
        if not isinstance(decision, Decision):
            raise DecisionResponseError(
                f"Expected a Decision, got {type(decision).__name__}."
            )
        if len(decision.answers) > 1:
            raise DecisionResponseError(
                f"Expected 1 answer, got {len(decision.answers)}."
            )
        answer = decision.answers[0] if decision.answers else None
        if answer is None or isinstance(answer, Refusal):
            return None
        if not isinstance(answer, PredicateAnswer):
            raise DecisionResponseError(
                f"Expected a predicate answer, got a {answer.type!r} answer."
            )
        return answer


def _as_decider(decider: PredicateDecider | BaseLLM) -> PredicateDecider:
    """Wrap an LLM in :class:`OpenAIDecisionsDecider`; pass a decider through."""
    if isinstance(decider, BaseLLM):
        return OpenAIDecisionsDecider(decider)
    if not callable(getattr(decider, "predicate", None)):
        raise TypeError(
            "decider must be a native OpenAI LLM or an object with a "
            f"predicate() method, got {type(decider).__name__}"
        )
    return decider


def _is_unit_probability(value: object) -> bool:
    """Whether value is a real, finite number in [0, 1] (bools excluded).

    Only the range is compared. That comparison is False for NaN and the
    infinities, and Python compares an int too large for a float exactly,
    where ``math.isfinite`` would raise ``OverflowError``.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    return 0.0 <= value <= 1.0


class DecisionGuardrail:
    """Pass a task output when a predicate's probability meets a threshold.

    The guardrail fails closed: a missing answer, an answer for another
    question, a malformed probability, or any decider error rejects the output
    rather than approving it. A ``HookAborted`` raised by the decider propagates.

    Args:
        instructions: The condition the output must satisfy.
        decider: The adapter that answers the predicate question, or a native
            OpenAI LLM, which is wrapped in :class:`OpenAIDecisionsDecider`.
        threshold: Minimum probability, from 0 to 1, required to pass. An answer
            exactly at the threshold passes.
        name: The question name sent to and expected back from the decider.

    Attributes:
        last_answer: The valid answer from the most recent evaluation, or None
            when the most recent evaluation produced no valid answer.

    Example:
        >>> guardrail = DecisionGuardrail(
        ...     "The summary cites at least one source",
        ...     decider=LLM(model="gpt-6-luna", provider="openai"),
        ...     threshold=0.8,
        ... )
        >>> task = Task(..., guardrail=guardrail)
    """

    def __init__(
        self,
        instructions: str,
        decider: PredicateDecider | BaseLLM,
        *,
        threshold: float,
        name: str = "task_output_check",
    ) -> None:
        if not isinstance(instructions, str) or not instructions.strip():
            raise ValueError("instructions must be a non-empty string")
        if not isinstance(name, str) or not name.strip():
            raise ValueError("name must be a non-empty string")
        if not _is_unit_probability(threshold):
            raise ValueError(
                f"threshold must be a finite number between 0 and 1, got {threshold!r}"
            )

        self.instructions = instructions
        self.decider = _as_decider(decider)
        self.threshold = float(threshold)
        self.name = name
        self.last_answer: PredicateAnswerLike | None = None

    @property
    def description(self) -> str:
        """Describe this guardrail for event logging."""
        return f"Decision predicate: {self.instructions}"

    def _invalid_answer_reason(self, answer: Any) -> str | None:
        """Explain why answer cannot be trusted, or return None if it is valid."""
        answer_name = getattr(answer, "name", None)
        if answer_name != self.name:
            return (
                f"Decision answered predicate {answer_name!r}, expected {self.name!r}."
            )
        if not _is_unit_probability(getattr(answer, "probability", None)):
            return f"Decision for predicate {self.name!r} has no valid probability."
        return None

    def __call__(self, task_output: TaskOutput | LiteAgentOutput) -> tuple[bool, Any]:
        """Validate the output against the predicate.

        Args:
            task_output: The output to validate.

        Returns:
            ``(True, task_output.raw)`` when the probability meets the
            threshold, otherwise ``(False, error_message)``.

        Raises:
            HookAborted: A hook denied the decider's model call.
        """
        from crewai.hooks.dispatch import HookAborted

        self.last_answer = None
        try:
            answer = self.decider.predicate(
                task_output.raw, name=self.name, instructions=self.instructions
            )
        except HookAborted:
            raise
        except Exception as e:
            return False, f"Decision guardrail could not evaluate the output: {e!s}"

        if answer is None:
            return False, (
                f"No decision was returned for predicate {self.name!r} "
                "(the answer was missing or refused)."
            )
        reason = self._invalid_answer_reason(answer)
        if reason is not None:
            return False, reason

        self.last_answer = answer
        if answer.probability >= self.threshold:
            return True, task_output.raw
        return False, (
            f"Output did not satisfy the check {self.instructions!r} "
            f"(probability {answer.probability:.3f} < required {self.threshold:.3f})."
        )
