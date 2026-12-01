import pytest

from ragops.llm import Completion, FailoverLLM, LLMError


class Flaky:
    def __init__(self, name, errors):
        self.name, self.model, self.errors, self.calls = name, f"{name}-model", list(errors), 0

    def complete(self, system, prompt):
        self.calls += 1
        if self.errors:
            raise self.errors.pop(0)
        return Completion(text="ok", provider=self.name, model=self.model)


def no_sleep(_):
    return None


def test_retries_transient_error_then_succeeds():
    p = Flaky("a", [LLMError("429", retryable=True)])
    result = FailoverLLM([p], max_retries=3, sleep=no_sleep).complete("s", "p")
    assert result.provider == "a" and p.calls == 2


def test_fails_over_on_non_retryable_error_without_retrying():
    primary = Flaky("primary", [LLMError("401 bad key", retryable=False)])
    backup = Flaky("backup", [])
    result = FailoverLLM([primary, backup], sleep=no_sleep).complete("s", "p")
    assert result.provider == "backup"
    assert primary.calls == 1


def test_fails_over_after_exhausting_retries():
    primary = Flaky("primary", [LLMError("503", retryable=True)] * 3)
    backup = Flaky("backup", [])
    result = FailoverLLM([primary, backup], max_retries=3, sleep=no_sleep).complete("s", "p")
    assert result.provider == "backup" and primary.calls == 3


def test_raises_when_all_providers_fail():
    a = Flaky("a", [LLMError("500", retryable=True)] * 2)
    with pytest.raises(LLMError, match="all providers failed"):
        FailoverLLM([a], max_retries=2, sleep=no_sleep).complete("s", "p")
