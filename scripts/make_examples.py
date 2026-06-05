"""Generate the three example datasets with known, recoverable signals.

Run: python scripts/make_examples.py
"""

from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent.parent / "examples"
OUT.mkdir(exist_ok=True)
rng = np.random.default_rng(42)


def titanic(n=891):
    """Known signals: female >> male survival; 1st class > 3rd class."""
    sex = rng.choice(["male", "female"], n, p=[0.65, 0.35])
    pclass = rng.choice([1, 2, 3], n, p=[0.24, 0.21, 0.55])
    age = rng.normal(30, 13, n).clip(0.5, 80).round(1)
    age[rng.random(n) < 0.2] = np.nan  # realistic missingness
    fare = (rng.lognormal(2.5, 0.9, n) * (4 - pclass)).round(2)
    embarked = rng.choice(["S", "C", "Q"], n, p=[0.72, 0.19, 0.09])
    p = 0.12 + 0.55 * (sex == "female") + 0.18 * (pclass == 1) + 0.07 * (pclass == 2)
    survived = (rng.random(n) < p).astype(int)
    df = pd.DataFrame(
        {
            "passenger_id": range(1, n + 1),
            "pclass": pclass,
            "sex": sex,
            "age": age,
            "fare": fare,
            "embarked": embarked,
            "survived": survived,
        }
    )
    df.to_csv(OUT / "titanic.csv", index=False)
    print(f"titanic.csv      {df.shape}  survival_rate={survived.mean():.3f}")


def churn(n=2000):
    """Known signals: short tenure and month-to-month contracts churn more;
    higher monthly charges add a smaller effect."""
    tenure = rng.integers(0, 72, n)
    contract = rng.choice(["month-to-month", "one-year", "two-year"], n, p=[0.55, 0.25, 0.2])
    monthly = rng.normal(65, 25, n).clip(18, 120).round(2)
    support_calls = rng.poisson(1.2, n)
    plan = rng.choice(["basic", "standard", "premium"], n, p=[0.4, 0.4, 0.2])
    logit = (
        -1.1
        - 0.045 * tenure
        + 1.3 * (contract == "month-to-month")
        + 0.012 * (monthly - 65)
        + 0.25 * support_calls
    )
    p = 1 / (1 + np.exp(-logit))
    churned = (rng.random(n) < p).astype(int)
    df = pd.DataFrame(
        {
            "customer_id": [f"CU{i:05d}" for i in range(n)],
            "tenure_months": tenure,
            "contract": contract,
            "monthly_charges": monthly,
            "support_calls": support_calls,
            "plan": plan,
            "churned": churned,
        }
    )
    df.to_csv(OUT / "churn.csv", index=False)
    print(f"churn.csv        {df.shape}  churn_rate={churned.mean():.3f}")


def sales(n=1500):
    """Known signals: Q4 seasonality bump; 'north' region underperforms;
    promo lifts units."""
    dates = pd.to_datetime("2024-01-01") + pd.to_timedelta(rng.integers(0, 730, n), unit="D")
    region = rng.choice(["north", "south", "east", "west"], n)
    product = rng.choice(["widget", "gadget", "gizmo"], n, p=[0.5, 0.3, 0.2])
    promo = rng.random(n) < 0.25
    base = {"widget": 40, "gadget": 70, "gizmo": 110}
    price = np.array([base[p] for p in product]) * rng.normal(1, 0.08, n)
    q4 = dates.month.isin([10, 11, 12])
    units = (
        rng.poisson(8, n)
        + 6 * q4.astype(int)
        + 4 * promo.astype(int)
        - 3 * (region == "north").astype(int)
    ).clip(0)
    df = pd.DataFrame(
        {
            "order_date": dates.strftime("%Y-%m-%d"),
            "region": region,
            "product": product,
            "unit_price": price.round(2),
            "promo": promo.astype(int),
            "units_sold": units,
            "revenue": (units * price).round(2),
        }
    ).sort_values("order_date").reset_index(drop=True)
    df.to_csv(OUT / "sales.csv", index=False)
    print(f"sales.csv        {df.shape}  q4_lift={units[q4].mean() - units[~q4].mean():.1f} units")


if __name__ == "__main__":
    titanic()
    churn()
    sales()
