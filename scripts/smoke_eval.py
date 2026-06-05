"""Smoke eval: run the agent on the three example datasets and record a
rubric scorecard per run.

This needs a real ANTHROPIC_API_KEY and spends tokens. Usage:

    python scripts/smoke_eval.py            # all 9 dataset x goal combos
    python scripts/smoke_eval.py --quick    # 3 combos, 1 per dataset

After each run, eyeball the report and fill in the rubric scores
(0-2 each) in the generated smoke_scores.json:
  - found_signal:    did it find the known planted signal?
  - no_spurious:     did it avoid confident spurious claims?
  - charts_readable: are the charts legible and relevant?
"""

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

CASES = [
    ("examples/titanic.csv", "figure out what drives passenger survival"),
    ("examples/titanic.csv", "is fare or class more important for survival?"),
    ("examples/titanic.csv", "describe who was on board and who survived"),
    ("examples/churn.csv", "figure out what drives customer churn"),
    ("examples/churn.csv", "do support calls predict churn?"),
    ("examples/churn.csv", "which customer segment is most at risk of churning?"),
    ("examples/sales.csv", "explain what drives revenue over time"),
    ("examples/sales.csv", "is the promo effective at lifting units sold?"),
    ("examples/sales.csv", "which region underperforms and why?"),
]

RUBRIC = {"found_signal": None, "no_spurious": None, "charts_readable": None}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="one goal per dataset")
    args = parser.parse_args()

    from eda_agent.llm import LLMClient
    from eda_agent.agent import Agent
    from eda_agent.models import AgentConfig

    cases = CASES[::3] if args.quick else CASES
    cfg_path = ROOT / "config.yaml"
    scores = []

    for dataset, goal in cases:
        print(f"\n=== {dataset} :: {goal}")
        cfg = AgentConfig.from_yaml(cfg_path)
        agent = Agent(cfg, LLMClient(cfg.llm))
        try:
            report = agent.run(ROOT / dataset, goal)
            scores.append(
                {
                    "dataset": dataset,
                    "goal": goal,
                    "report": report.markdown_path,
                    "steps": report.steps_run,
                    "tokens": report.total_tokens,
                    "rubric": dict(RUBRIC),
                }
            )
            print(f"    report: {report.markdown_path}")
        except Exception as e:  # keep going; smoke eval is best-effort
            print(f"    FAILED: {e}")
            scores.append({"dataset": dataset, "goal": goal, "error": str(e)})

    out = ROOT / f"smoke_scores_{datetime.now():%Y%m%d_%H%M}.json"
    out.write_text(json.dumps(scores, indent=2))
    print(f"\nScorecard written to {out} — fill in the rubric values (0-2 each).")


if __name__ == "__main__":
    main()
