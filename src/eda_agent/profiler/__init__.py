"""Deterministic dataset profiling. No LLM here — pure pandas + numpy.

The profile is the primary grounding artifact: every subsequent LLM call
gets a compact view of it (see DatasetProfile.compact_view).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from eda_agent.models import ColumnProfile, DatasetProfile

# Refuse files larger than this without an explicit --sample flag; loading
# them whole would change memory behaviour silently.
MAX_FILE_MB = 500

# Keywords that suggest a column is the analysis target.
TARGET_KEYWORDS = (
    "churn", "converted", "conversion", "label", "target", "outcome",
    "survived", "default", "fraud", "clicked", "purchased", "response",
)

MAX_CORR_COLUMNS = 30


class DatasetTooLargeError(ValueError):
    pass


def load_dataset(path: str | Path, sample_rows: int | None = None) -> pd.DataFrame:
    """Load a CSV or Parquet file, optionally sampling to ``sample_rows`` rows."""
    path = Path(path)
    size_mb = path.stat().st_size / 1e6
    if size_mb > MAX_FILE_MB and not sample_rows:
        raise DatasetTooLargeError(
            f"{path.name} is {size_mb:.0f}MB (limit {MAX_FILE_MB}MB). "
            f"Re-run with --sample N to analyse a random sample; the agent "
            f"never subsamples silently because that would change the answers."
        )
    if path.suffix.lower() == ".parquet":
        df = pd.read_parquet(path)
    elif path.suffix.lower() == ".csv":
        df = pd.read_csv(path)
    else:
        raise ValueError(f"unsupported file type: {path.suffix} (need .csv or .parquet)")
    if sample_rows and len(df) > sample_rows:
        df = df.sample(n=sample_rows, random_state=0).reset_index(drop=True)
    return df


def _numeric_stats(s: pd.Series) -> dict:
    desc = s.describe()
    return {
        "min": _round(desc.get("min")),
        "max": _round(desc.get("max")),
        "mean": _round(desc.get("mean")),
        "std": _round(desc.get("std")),
        "median": _round(s.median()),
    }


def _categorical_stats(s: pd.Series, k: int = 5) -> dict:
    top = s.value_counts(dropna=True).head(k)
    return {"top_k": {str(idx): int(cnt) for idx, cnt in top.items()}}


def _datetime_stats(s: pd.Series) -> dict:
    s = s.dropna()
    if s.empty:
        return {}
    lo, hi = s.min(), s.max()
    return {"min": str(lo), "max": str(hi), "range_days": int((hi - lo).days)}


def _round(v):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return None
    return round(float(v), 4)


def _column_flags(s: pd.Series, name: str, n_rows: int, goal_keywords: tuple[str, ...]) -> list[str]:
    flags: list[str] = []
    non_null = s.dropna()
    nunique = non_null.nunique()
    if nunique <= 1:
        flags.append("constant")
    null_pct = s.isna().mean() * 100
    if null_pct > 50:
        flags.append("high_null")
    # likely ID: nearly all values unique on a non-float column
    if n_rows > 0 and nunique >= 0.95 * len(non_null) and len(non_null) > 10 \
            and not pd.api.types.is_float_dtype(s):
        flags.append("likely_id")
    # likely target: binary, or low-cardinality categorical, or keyword match
    lname = name.lower()
    keyword_hit = any(k in lname for k in goal_keywords)
    is_binary = nunique == 2
    is_low_card_cat = (
        not pd.api.types.is_numeric_dtype(s) and 2 <= nunique <= 10
    )
    if "likely_id" not in flags and "constant" not in flags and (
        keyword_hit or is_binary or is_low_card_cat
    ):
        if keyword_hit or is_binary:
            flags.append("likely_target")
    return flags


def profile_dataset(
    path: str | Path,
    sample_rows: int | None = None,
    goal: str = "",
) -> DatasetProfile:
    """Load and profile a dataset. ``goal`` adds its words to the
    target-column keyword heuristic."""
    df = load_dataset(path, sample_rows=sample_rows)
    return profile_dataframe(df, goal=goal)


def profile_dataframe(df: pd.DataFrame, goal: str = "") -> DatasetProfile:
    goal_keywords = TARGET_KEYWORDS + tuple(
        w for w in goal.lower().split() if len(w) >= 4
    )
    n_rows = len(df)
    columns: list[ColumnProfile] = []

    for name in df.columns:
        s = df[name]
        if pd.api.types.is_numeric_dtype(s):
            stats = _numeric_stats(s)
        elif pd.api.types.is_datetime64_any_dtype(s):
            stats = _datetime_stats(s)
        else:
            stats = _categorical_stats(s)
        samples = s.dropna().head(5).tolist()
        columns.append(
            ColumnProfile(
                name=str(name),
                dtype=str(s.dtype),
                null_pct=round(float(s.isna().mean() * 100), 2),
                unique_count=int(s.nunique(dropna=True)),
                sample_values=[_jsonable(v) for v in samples],
                stats={k: _jsonable(v) for k, v in stats.items()},
                flags=_column_flags(s, str(name), n_rows, goal_keywords),
            )
        )

    numeric = df.select_dtypes(include=[np.number])
    correlations = None
    if 2 <= numeric.shape[1] <= MAX_CORR_COLUMNS:
        corr = numeric.corr(numeric_only=True).round(4)
        correlations = {
            str(a): {str(b): float(v) for b, v in row.items() if not np.isnan(v)}
            for a, row in corr.iterrows()
        }

    suspected = [c.name for c in columns if "likely_target" in c.flags]

    return DatasetProfile(
        row_count=n_rows,
        column_count=df.shape[1],
        memory_mb=round(float(df.memory_usage(deep=True).sum()) / 1e6, 3),
        duplicate_rows=int(df.duplicated().sum()),
        columns=columns,
        correlations=correlations,
        suspected_targets=suspected,
    )


def _jsonable(v):
    """Convert numpy/pandas scalar types to plain Python for JSON serialization."""
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating,)):
        f = float(v)
        return None if np.isnan(f) else f
    if isinstance(v, (np.bool_,)):
        return bool(v)
    if isinstance(v, (pd.Timestamp,)):
        return str(v)
    if isinstance(v, dict):
        return {k: _jsonable(x) for k, x in v.items()}
    return v
