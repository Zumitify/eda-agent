"""Planner: hypothesis generation + plan maintenance.

The planner never executes anything. It manages the hypothesis queue:
- initial_plan: goal + profile -> 3-5 ranked hypotheses (LLM call)
- update: merge a finding's follow_ups/drops into the plan (no LLM call;
  the interpreter already proposed them)
Every LLM-produced hypothesis is validated: target_columns must exist in
the profile, analysis_type is constrained by the enum, and duplicate
questions are deduped by normalized hash.
"""

from __future__ import annotations

import hashlib
import itertools
import re

import structlog
from pydantic import BaseModel, Field

from eda_agent.llm import LLMClient
from eda_agent.models import DatasetProfile, Finding, Hypothesis, Plan

log = structlog.get_logger()

INITIAL_PLAN_SYSTEM = """\
You are an expert data analyst planning an exploratory data analysis.

Given a goal and a dataset profile, propose 3-5 testable hypotheses, ranked
by priority (0-1). Rules:
- Every entry in target_columns MUST be a column name that appears in the
  profile, copied exactly.
- analysis_type must be one of: describe, groupby_compare, correlation,
  hypothesis_test, feature_importance, segment, timeseries, visualize.
- Prefer hypotheses that directly address the goal; use the profile's
  flags (likely_target, likely_id, high_null, constant) — never analyse
  likely_id or constant columns.
- Each question must be specific and answerable with pandas/scipy/sklearn
  on this single dataset.
- If the goal is unrelated to this dataset, return an empty hypothesis list.
"""


class _PlanDraft(BaseModel):
    """LLM output container for the initial plan."""
    hypotheses: list[Hypothesis] = Field(default_factory=list)


def _question_hash(question: str) -> str:
    normalized = re.sub(r"[^a-z0-9 ]", "", question.lower()).strip()
    normalized = re.sub(r"\s+", " ", normalized)
    return hashlib.sha1(normalized.encode()).hexdigest()[:12]


class Planner:
    def __init__(self, llm: LLMClient):
        self.llm = llm
        self._id_counter = itertools.count(1)

    def _next_id(self) -> str:
        return f"h{next(self._id_counter):03d}"

    def initial_plan(self, goal: str, profile: DatasetProfile) -> Plan:
        draft = self.llm.complete_structured(
            system=INITIAL_PLAN_SYSTEM,
            user=(
                f"GOAL: {goal}\n\nDATASET PROFILE:\n{profile.compact_view()}\n\n"
                "Propose the hypotheses now."
            ),
            output_model=_PlanDraft,
        )
        plan = Plan(goal=goal)
        self._merge(plan, draft.hypotheses, profile, parent_id=None)
        log.info("planner.initial_plan", count=len(plan.hypotheses))
        return plan

    def update(self, plan: Plan, finding: Finding, profile: DatasetProfile) -> Plan:
        """Apply a finding: mark the tested hypothesis done, enqueue
        validated follow-ups, drop disproved hypotheses."""
        tested = plan.get(finding.hypothesis_id)
        if tested and tested.status != "dropped":
            tested.status = "done"
        for hid in finding.drops:
            h = plan.get(hid)
            if h and h.status == "pending":
                h.status = "dropped"
        self._merge(plan, finding.follow_ups, profile, parent_id=finding.hypothesis_id)
        return plan

    # ------------------------------------------------------------------
    def _merge(
        self,
        plan: Plan,
        candidates: list[Hypothesis],
        profile: DatasetProfile,
        parent_id: str | None,
    ) -> None:
        known_cols = set(profile.column_names())
        bad_cols = {
            c.name for c in profile.columns
            if "likely_id" in c.flags or "constant" in c.flags
        }
        existing_hashes = {_question_hash(h.question) for h in plan.hypotheses}

        for cand in candidates:
            qh = _question_hash(cand.question)
            if qh in existing_hashes:
                log.info("planner.dedup_skipped", question=cand.question)
                continue
            invalid = [c for c in cand.target_columns if c not in known_cols]
            if invalid:
                log.warning(
                    "planner.invalid_columns_dropped",
                    question=cand.question, invalid=invalid,
                )
                continue
            useless = [c for c in cand.target_columns if c in bad_cols]
            if useless and set(cand.target_columns) <= bad_cols:
                log.warning("planner.only_useless_columns", question=cand.question)
                continue
            existing_hashes.add(qh)
            plan.hypotheses.append(
                Hypothesis(
                    id=self._next_id(),
                    question=cand.question,
                    rationale=cand.rationale,
                    analysis_type=cand.analysis_type,
                    target_columns=cand.target_columns,
                    priority=min(max(cand.priority, 0.0), 1.0),
                    status="pending",
                    parent_id=parent_id,
                )
            )
