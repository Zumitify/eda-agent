import numpy as np
import pandas as pd
import pytest

from eda_agent.profiler import (
    DatasetTooLargeError,
    load_dataset,
    profile_dataframe,
    profile_dataset,
)


@pytest.fixture
def df():
    rng = np.random.default_rng(0)
    n = 200
    return pd.DataFrame(
        {
            "customer_id": [f"C{i:05d}" for i in range(n)],
            "age": rng.integers(18, 80, n),
            "tenure_months": rng.integers(0, 72, n),
            "monthly_spend": rng.normal(60, 20, n).round(2),
            "plan": rng.choice(["basic", "pro", "enterprise"], n),
            "churned": rng.choice([0, 1], n, p=[0.8, 0.2]),
            "always_one": 1,
            "mostly_null": [None] * 150 + list(rng.normal(0, 1, 50)),
        }
    )


def test_basic_shape(df):
    prof = profile_dataframe(df)
    assert prof.row_count == 200
    assert prof.column_count == 8
    assert len(prof.columns) == 8
    assert prof.duplicate_rows == 0


def test_flags(df):
    prof = profile_dataframe(df)
    by_name = {c.name: c for c in prof.columns}
    assert "likely_id" in by_name["customer_id"].flags
    assert "constant" in by_name["always_one"].flags
    assert "high_null" in by_name["mostly_null"].flags
    assert "likely_target" in by_name["churned"].flags  # binary + keyword
    assert prof.suspected_targets == ["churned"]


def test_numeric_stats(df):
    prof = profile_dataframe(df)
    age = next(c for c in prof.columns if c.name == "age")
    assert age.stats["min"] >= 18
    assert age.stats["max"] <= 79
    assert age.stats["mean"] is not None


def test_categorical_stats(df):
    prof = profile_dataframe(df)
    plan = next(c for c in prof.columns if c.name == "plan")
    assert set(plan.stats["top_k"]) <= {"basic", "pro", "enterprise"}
    assert sum(plan.stats["top_k"].values()) == 200


def test_correlations_present(df):
    prof = profile_dataframe(df)
    assert prof.correlations is not None
    assert "age" in prof.correlations
    assert prof.correlations["age"]["age"] == 1.0


def test_correlations_skipped_when_too_many_numeric():
    wide = pd.DataFrame(np.random.default_rng(0).normal(size=(50, 35)))
    wide.columns = [f"x{i}" for i in range(35)]
    prof = profile_dataframe(wide)
    assert prof.correlations is None


def test_compact_view_is_string(df):
    prof = profile_dataframe(df)
    view = prof.compact_view()
    assert "churned" in view
    assert "likely_target" in view


def test_profile_is_json_serializable(df):
    prof = profile_dataframe(df)
    assert isinstance(prof.model_dump_json(), str)


def test_csv_roundtrip(tmp_path, df):
    p = tmp_path / "data.csv"
    df.to_csv(p, index=False)
    prof = profile_dataset(p)
    assert prof.row_count == 200


def test_sampling(tmp_path, df):
    p = tmp_path / "data.csv"
    df.to_csv(p, index=False)
    prof = profile_dataset(p, sample_rows=50)
    assert prof.row_count == 50


def test_unsupported_extension(tmp_path):
    p = tmp_path / "data.xlsx"
    p.write_bytes(b"junk")
    with pytest.raises(ValueError, match="unsupported file type"):
        load_dataset(p)


def test_too_large_refused(tmp_path, monkeypatch):
    import eda_agent.profiler as prof_mod

    monkeypatch.setattr(prof_mod, "MAX_FILE_MB", 0.000001)
    p = tmp_path / "data.csv"
    p.write_text("a,b\n1,2\n")
    with pytest.raises(DatasetTooLargeError, match="--sample"):
        load_dataset(p)
    # explicit sample flag bypasses the refusal
    df = load_dataset(p, sample_rows=10)
    assert len(df) == 1


def test_goal_keywords_extend_target_heuristic(df):
    df = df.rename(columns={"churned": "left_company"})
    prof = profile_dataframe(df, goal="why do customers leave_company early")
    by_name = {c.name: c for c in prof.columns}
    assert "likely_target" in by_name["left_company"].flags
