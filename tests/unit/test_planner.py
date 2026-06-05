"""Planner tests with a mocked LLM (no network)."""

import numpy as np
import pandas as pd
import pytest

from eda_agent.models import Finding, Hypothesis, Plan
from eda_agent.planner import Planner, _PlanDraft, _question_hash
from eda_agent.profiler import profile_dataframe


class FakeLLM:
    """Stands in for LLMClient; returns canned structured outputs."""

    def __init__(self, drafts):
        self.drafts = list(drafts)
        self.calls = 0

    def complete_structured(self, system, user, output_model, **kw):
        self.calls += 1
        return self.drafts.pop(0)


@pytest.fixture
def profile():
    rng = np.random.default_rng(0)
    n = 100
    df = pd.DataFrame(
        {
            "customer_id": [f"C{i}" for i in range(n)],
            "age": rng.integers(18, 80, n),
            "tenure": rng.integers(0, 72, n),
            "churned": rng.choice([0, 1], n),
        }
    )
    return profile_dataframe(df)


def h(question, cols, priority=0.8, atype="groupby_compare"):
    return Hypothesis(
        id="x", question=question, rationale="r",
        analysis_type=atype, target_columns=cols, priority=priority,
    )


def test_initial_plan_validates_columns(profile):
    draft = _PlanDraft(hypotheses=[
        h("Is churn higher for low tenure?", ["tenure", "churned"]),
        h("Does salary drive churn?", ["salary", "churned"]),  # bogus column
    ])
    planner = Planner(FakeLLM([draft]))
    plan = planner.initial_plan("what drives churn", profile)
    assert len(plan.hypotheses) == 1
    assert plan.hypotheses[0].target_columns == ["tenure", "churned"]
    assert plan.hypotheses[0].id == "h001"


def test_initial_plan_rejects_id_only_hypotheses(profile):
    draft = _PlanDraft(hypotheses=[h("Analyse customer ids", ["customer_id"])])
    planner = Planner(FakeLLM([draft]))
    plan = planner.initial_plan("what drives churn", profile)
    assert plan.hypotheses == []


def test_dedup_on_question_hash(profile):
    draft = _PlanDraft(hypotheses=[
        h("Is churn higher for low tenure?", ["tenure"]),
        h("is CHURN higher for low tenure??", ["tenure"]),  # same after normalize
    ])
    planner = Planner(FakeLLM([draft]))
    plan = planner.initial_plan("goal", profile)
    assert len(plan.hypotheses) == 1


def test_question_hash_normalizes():
    assert _question_hash("Is churn high?") == _question_hash("is  churn high")


def test_next_pending_orders_by_priority(profile):
    plan = Plan(goal="g", hypotheses=[
        h("a", ["age"], priority=0.3).model_copy(update={"id": "h1"}),
        h("b", ["age"], priority=0.9).model_copy(update={"id": "h2"}),
    ])
    assert plan.next_pending().id == "h2"


def test_next_pending_respects_threshold():
    plan = Plan(goal="g", hypotheses=[
        h("a", ["age"], priority=0.2).model_copy(update={"id": "h1"}),
    ])
    assert plan.next_pending(priority_threshold=0.5) is None


def test_update_marks_done_drops_and_enqueues_followups(profile):
    planner = Planner(FakeLLM([]))
    plan = Plan(goal="g", hypotheses=[
        h("first", ["age"]).model_copy(update={"id": "h001"}),
        h("weak idea", ["age"]).model_copy(update={"id": "h002"}),
    ])
    finding = Finding(
        hypothesis_id="h001",
        headline="x", detail="y", confidence="high",
        follow_ups=[h("does tenure interact with age?", ["tenure", "age"], 0.7)],
        drops=["h002"],
    )
    plan = planner.update(plan, finding, profile)
    assert plan.get("h001").status == "done"
    assert plan.get("h002").status == "dropped"
    followups = [x for x in plan.hypotheses if x.parent_id == "h001"]
    assert len(followups) == 1
    assert followups[0].status == "pending"


def test_update_followup_with_bogus_column_skipped(profile):
    planner = Planner(FakeLLM([]))
    plan = Plan(goal="g", hypotheses=[h("first", ["age"]).model_copy(update={"id": "h001"})])
    finding = Finding(
        hypothesis_id="h001", headline="x", detail="y", confidence="med",
        follow_ups=[h("bogus", ["no_such_col"], 0.9)],
    )
    plan = planner.update(plan, finding, profile)
    assert len(plan.hypotheses) == 1  # follow-up rejected


def test_empty_plan_when_goal_unrelated(profile):
    planner = Planner(FakeLLM([_PlanDraft(hypotheses=[])]))
    plan = planner.initial_plan("write me a poem", profile)
    assert plan.hypotheses == []
    assert plan.next_pending() is None
