import pandas as pd
import pytest

from eda_agent.interpreter import (
    Interpreter,
    check_faithfulness,
    summarize_result,
)
from eda_agent.models import ExecutionResult, Finding, GeneratedCode, Hypothesis


class FakeLLM:
    def __init__(self, finding):
        self.finding = finding
        self.last_user = None

    def complete_structured(self, system, user, output_model, **kw):
        self.last_user = user
        return self.finding


@pytest.fixture
def hypothesis():
    return Hypothesis(
        id="h001", question="Is churn higher for short tenure?",
        rationale="r", analysis_type="groupby_compare",
        target_columns=["tenure", "churned"], priority=0.9,
    )


@pytest.fixture
def code():
    return GeneratedCode(hypothesis_id="h001", source="result = {'churn_rate': 0.2367}")


def make_finding(**kw):
    base = dict(
        hypothesis_id="h001",
        headline="Churn rate is 0.2367 overall",
        detail="The grouped mean shows 0.2367.",
        confidence="high",
        supporting_numbers=["0.2367"],
    )
    base.update(kw)
    return Finding(**base)


# ------------------------------------------------------- summarize_result

def test_summarize_dict():
    assert "churn_rate: 0.24" in summarize_result({"churn_rate": 0.24})


def test_summarize_dataframe():
    df = pd.DataFrame({"a": [1, 2, 3]})
    s = summarize_result(df)
    assert "DataFrame (3, 1)" in s
    assert "describe()" in s


def test_summarize_none():
    assert "no result" in summarize_result(None)


def test_summarize_scalar():
    assert summarize_result(42) == "42"


# ------------------------------------------------------- faithfulness

def test_faithful_numbers_keep_confidence():
    f = check_faithfulness(make_finding(), stdout="churn 0.2367", result_str="")
    assert f.confidence == "high"
    assert f.faithfulness_warnings == []


def test_hallucinated_number_downgrades():
    f = check_faithfulness(
        make_finding(supporting_numbers=["0.9999"]),
        stdout="churn 0.2367", result_str="",
    )
    assert f.confidence == "low"
    assert f.faithfulness_warnings


def test_rounded_claim_matches():
    # output has 0.2367; claim of 0.24 should verify via rounding
    f = check_faithfulness(
        make_finding(supporting_numbers=["0.24"]),
        stdout="rate=0.2367", result_str="",
    )
    assert f.confidence == "high"


def test_percentage_claim():
    f = check_faithfulness(
        make_finding(supporting_numbers=["23.67%"]),
        stdout="pct: 23.67", result_str="",
    )
    assert f.confidence == "high"


def test_non_numeric_claim_ignored():
    f = check_faithfulness(
        make_finding(supporting_numbers=["basic plan"]),
        stdout="x", result_str="",
    )
    assert f.confidence == "high"


def test_number_in_result_str_counts():
    f = check_faithfulness(make_finding(), stdout="", result_str="churn_rate: 0.2367")
    assert f.confidence == "high"


# ------------------------------------------------------- interpret()

def test_interpret_wires_metadata(hypothesis, code):
    canned = make_finding(hypothesis_id="WRONG")  # LLM echoes wrong id
    llm = FakeLLM(canned)
    interp = Interpreter(llm)
    exec_result = ExecutionResult(
        ok=True, stdout="churn_rate 0.2367", result={"churn_rate": 0.2367},
        chart_paths=["/tmp/c.png"],
    )
    f = interp.interpret(hypothesis, code, exec_result, goal="what drives churn")
    assert f.hypothesis_id == "h001"          # forced linkage
    assert f.chart_paths == ["/tmp/c.png"]
    assert f.code == code.source
    assert f.confidence == "high"
    # prompt grounding
    assert "what drives churn" in llm.last_user
    assert "0.2367" in llm.last_user


def test_interpret_downgrades_hallucination(hypothesis, code):
    canned = make_finding(supporting_numbers=["7.77"])
    interp = Interpreter(FakeLLM(canned))
    exec_result = ExecutionResult(ok=True, stdout="churn 0.2367", result=None)
    f = interp.interpret(hypothesis, code, exec_result)
    assert f.confidence == "low"
    assert f.faithfulness_warnings
