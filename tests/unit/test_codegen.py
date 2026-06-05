import pytest

from eda_agent.codegen import CodeGenerator, _extract_code_block, _extract_prose
from eda_agent.models import Hypothesis


class FakeLLM:
    def __init__(self, replies):
        self.replies = list(replies)
        self.last_system = None
        self.last_user = None

    def complete(self, system, user, **kw):
        self.last_system = system
        self.last_user = user
        return self.replies.pop(0)


@pytest.fixture
def hypothesis():
    return Hypothesis(
        id="h001",
        question="Is churn higher for short-tenure customers?",
        rationale="tenure correlates with churn in profile",
        analysis_type="groupby_compare",
        target_columns=["tenure", "churned"],
        priority=0.9,
    )


@pytest.fixture
def profile():
    import numpy as np
    import pandas as pd

    from eda_agent.profiler import profile_dataframe

    rng = np.random.default_rng(0)
    return profile_dataframe(
        pd.DataFrame({"tenure": rng.integers(0, 72, 50), "churned": rng.choice([0, 1], 50)})
    )


def test_extract_code_block_fenced():
    text = "Here is the code:\n```python\nresult = 1\n```\ntrailing"
    assert _extract_code_block(text) == "result = 1"


def test_extract_code_block_no_fence():
    assert _extract_code_block("result = 2") == "result = 2"


def test_extract_code_block_bare_fence():
    assert _extract_code_block("```\nresult = 3\n```") == "result = 3"


def test_extract_prose():
    assert _extract_prose("explain\n```python\nx=1\n```") == "explain"
    assert _extract_prose("no fence") == ""


def test_generate_includes_grounding(hypothesis, profile):
    llm = FakeLLM(["```python\nresult = df.groupby('churned')['tenure'].mean().to_dict()\n```"])
    gen = CodeGenerator(llm)
    code = gen.generate(hypothesis, profile)
    assert code.hypothesis_id == "h001"
    assert "groupby" in code.source
    # prompt grounding: question, columns, and profile all present
    assert hypothesis.question in llm.last_user
    assert "tenure" in llm.last_user
    assert "rows=50" in llm.last_user
    # contract present in system prompt
    assert "result" in llm.last_system
    assert "NO file I/O" in llm.last_system


def test_generate_retry_carries_error_context(hypothesis, profile):
    llm = FakeLLM(["```python\nresult = fixed\n```"])
    gen = CodeGenerator(llm)
    code = gen.generate(
        hypothesis, profile,
        previous_code="result = df['oops']",
        previous_error="KeyError: 'oops'",
        attempt=2,
    )
    assert code.attempt == 2
    assert "KeyError: 'oops'" in llm.last_user
    assert "result = df['oops']" in llm.last_user


def test_generate_includes_prior_findings(hypothesis, profile):
    from eda_agent.models import Finding

    llm = FakeLLM(["```python\nresult = 1\n```"])
    gen = CodeGenerator(llm)
    prior = [Finding(hypothesis_id="h000", headline="Churn is 24% overall",
                     detail="", confidence="high")]
    gen.generate(hypothesis, profile, prior_findings=prior)
    assert "Churn is 24% overall" in llm.last_user
