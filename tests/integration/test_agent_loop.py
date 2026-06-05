"""Integration tests: full agent loop with a mocked LLM and the REAL
profiler, validator, sandbox executor, and reporter.

Fixture: a small Titanic-style CSV + the goal "what drives survival".
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from eda_agent.agent import Agent
from eda_agent.models import AgentConfig, Finding, Hypothesis
from eda_agent.planner import _PlanDraft


# ------------------------------------------------------------------ mock LLM

class ScriptedLLM:
    """Dispatches structured calls by output model; free-text calls by
    a simple cursor over scripted code replies."""

    def __init__(self, plan_draft, findings, code_replies, summary="Summary text."):
        self.plan_draft = plan_draft
        self.findings = list(findings)
        self.code_replies = list(code_replies)
        self.summary = summary
        self.total_input_tokens = 0
        self.total_output_tokens = 0

    @property
    def total_tokens(self):
        return self.total_input_tokens + self.total_output_tokens

    def complete_structured(self, system, user, output_model, **kw):
        self.total_output_tokens += 50
        if output_model is _PlanDraft:
            return self.plan_draft
        if output_model is Finding:
            return self.findings.pop(0)
        raise AssertionError(f"unexpected structured call for {output_model}")

    def complete(self, system, user, max_tokens=None):
        self.total_output_tokens += 50
        if "executive summary" in system.lower():
            return self.summary
        return self.code_replies.pop(0)


# ------------------------------------------------------------------ fixtures

@pytest.fixture
def titanic_csv(tmp_path):
    rng = np.random.default_rng(7)
    n = 300
    sex = rng.choice(["male", "female"], n)
    pclass = rng.choice([1, 2, 3], n, p=[0.25, 0.25, 0.5])
    # known signal: females and 1st class survive more
    p = 0.2 + 0.5 * (sex == "female") + 0.15 * (pclass == 1)
    df = pd.DataFrame(
        {
            "passenger_id": range(1, n + 1),
            "pclass": pclass,
            "sex": sex,
            "age": rng.normal(30, 12, n).clip(1, 80).round(1),
            "fare": rng.lognormal(3, 0.6, n).round(2),
            "survived": (rng.random(n) < p).astype(int),
        }
    )
    path = tmp_path / "titanic.csv"
    df.to_csv(path, index=False)
    return path


def hyp(hid, question, cols, priority=0.8):
    return Hypothesis(
        id=hid, question=question, rationale="r",
        analysis_type="groupby_compare", target_columns=cols, priority=priority,
    )


def make_config(tmp_path):
    cfg = AgentConfig()
    cfg.output_dir = str(tmp_path / "runs")
    cfg.budget.max_steps = 4
    cfg.sandbox.timeout_s = 60
    cfg.sandbox.memory_mb = 2048
    return cfg


GOOD_CODE = (
    "```python\n"
    "# survival rate by sex\n"
    "rates = df.groupby('sex')['survived'].mean().round(4)\n"
    "print(rates.to_string())\n"
    "result = rates.to_dict()\n"
    "import matplotlib.pyplot as plt\n"
    "fig, ax = plt.subplots()\n"
    "rates.plot.bar(ax=ax)\n"
    "```"
)


# ------------------------------------------------------------------ tests

def test_full_loop_terminates_and_produces_artifacts(titanic_csv, tmp_path):
    plan = _PlanDraft(hypotheses=[
        hyp("x", "Do women survive more often than men?", ["sex", "survived"], 0.9),
    ])
    finding = Finding(
        hypothesis_id="h001",
        headline="Women survive far more often than men",
        detail="Grouped survival rates differ strongly by sex.",
        confidence="high",
        supporting_numbers=[],
        done=True,  # stop after one step
    )
    llm = ScriptedLLM(plan, [finding], [GOOD_CODE])
    agent = Agent(make_config(tmp_path), llm)

    report = agent.run(titanic_csv, "what drives survival")

    # loop terminated, report produced
    assert report.steps_run == 1
    assert len(report.findings) == 1
    assert report.executive_summary == "Summary text."

    run_dir = Path(report.markdown_path).parent
    # per-run artifacts
    assert (run_dir / "profile.json").exists()
    assert (run_dir / "plan.json").exists()
    assert (run_dir / "trace.jsonl").exists()
    assert (run_dir / "report.md").exists()
    assert (run_dir / "report.html").exists()
    # per-step artifacts
    step_dirs = list((run_dir / "steps").iterdir())
    assert len(step_dirs) == 1
    step = step_dirs[0]
    assert (step / "code.py").exists()
    assert (step / "stdout.txt").exists()
    assert (step / "finding.json").exists()
    assert (step / "result.json").exists()
    # chart copied into charts/ and referenced in the markdown
    md = (run_dir / "report.md").read_text()
    assert "charts/" in md
    assert (run_dir / "charts").is_dir()
    assert list((run_dir / "charts").glob("*.png"))


def test_faithfulness_check_catches_hallucinated_number(titanic_csv, tmp_path):
    plan = _PlanDraft(hypotheses=[
        hyp("x", "Do women survive more often?", ["sex", "survived"], 0.9),
    ])
    # deliberately hallucinated number injected into the mock response
    finding = Finding(
        hypothesis_id="h001",
        headline="Survival rate is 0.99 for women",
        detail="A made-up figure.",
        confidence="high",
        supporting_numbers=["0.99999"],
        done=True,
    )
    llm = ScriptedLLM(plan, [finding], [GOOD_CODE])
    agent = Agent(make_config(tmp_path), llm)
    report = agent.run(titanic_csv, "what drives survival")

    f = report.findings[0]
    assert f.confidence == "low"           # downgraded
    assert f.faithfulness_warnings         # warning recorded
    md = Path(report.markdown_path).read_text()
    assert "could not be verified" in md   # surfaced in the report


def test_retry_after_bad_code_then_success(titanic_csv, tmp_path):
    plan = _PlanDraft(hypotheses=[
        hyp("x", "Do women survive more often?", ["sex", "survived"], 0.9),
    ])
    bad_code = "```python\nresult = df['no_such_column'].mean()\n```"
    finding = Finding(
        hypothesis_id="h001", headline="ok", detail="d", confidence="med", done=True,
    )
    llm = ScriptedLLM(plan, [finding], [bad_code, GOOD_CODE])
    agent = Agent(make_config(tmp_path), llm)
    report = agent.run(titanic_csv, "what drives survival")

    assert report.steps_run == 1
    assert len(report.findings) == 1
    run_dir = Path(report.markdown_path).parent
    step = next((run_dir / "steps").iterdir())
    # both attempts saved; static validation caught the bad column first
    assert (step / "code_attempt1.py").exists()
    assert (step / "code_attempt2.py").exists()
    trace = [json.loads(l) for l in (run_dir / "trace.jsonl").read_text().splitlines()]
    assert any(t["event"] == "validation_failed" for t in trace)


def test_step_budget_enforced(titanic_csv, tmp_path):
    # 3 hypotheses but max_steps=2
    plan = _PlanDraft(hypotheses=[
        hyp("a", "q one about sex and survival?", ["sex", "survived"], 0.9),
        hyp("b", "q two about pclass and survival?", ["pclass", "survived"], 0.8),
        hyp("c", "q three about fare and survival?", ["fare", "survived"], 0.7),
    ])
    findings = [
        Finding(hypothesis_id="h", headline=f"f{i}", detail="d", confidence="med")
        for i in range(2)
    ]
    llm = ScriptedLLM(plan, findings, [GOOD_CODE, GOOD_CODE])
    cfg = make_config(tmp_path)
    cfg.budget.max_steps = 2
    agent = Agent(cfg, llm)
    report = agent.run(titanic_csv, "what drives survival")
    assert report.steps_run == 2
    assert len(report.findings) == 2


def test_unrelated_goal_stops_cleanly(titanic_csv, tmp_path):
    llm = ScriptedLLM(_PlanDraft(hypotheses=[]), [], [])
    agent = Agent(make_config(tmp_path), llm)
    report = agent.run(titanic_csv, "write me a poem about clouds")
    assert report.steps_run == 0
    assert report.findings == []
    assert "No findings" in report.executive_summary
    assert Path(report.html_path).exists()


def test_failed_step_drops_hypothesis_and_continues(titanic_csv, tmp_path):
    plan = _PlanDraft(hypotheses=[
        hyp("a", "first will keep failing?", ["sex", "survived"], 0.9),
        hyp("b", "second one works fine?", ["pclass", "survived"], 0.8),
    ])
    always_bad = "```python\nresult = df['ghost'].mean()\n```"
    finding = Finding(
        hypothesis_id="h002", headline="second ok", detail="d",
        confidence="med", done=True,
    )
    # 3 bad attempts for h001 (initial + 2 retries), then good code for h002
    llm = ScriptedLLM(plan, [finding], [always_bad, always_bad, always_bad, GOOD_CODE])
    agent = Agent(make_config(tmp_path), llm)
    report = agent.run(titanic_csv, "what drives survival")

    assert len(report.findings) == 1
    assert report.findings[0].headline == "second ok"
    run_dir = Path(report.markdown_path).parent
    plan_json = json.loads((run_dir / "plan.json").read_text())
    statuses = {h["id"]: h["status"] for h in plan_json["hypotheses"]}
    assert statuses["h001"] == "dropped"
    assert statuses["h002"] == "done"
