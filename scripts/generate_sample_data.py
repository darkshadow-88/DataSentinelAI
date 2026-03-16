"""
Sample Data Generator for DataSentinel AI demos.
Generates realistic synthetic datasets with intentional quality issues.

Usage: python scripts/generate_sample_data.py
"""

import numpy as np
import pandas as pd
from pathlib import Path


def generate_customer_data(n: int = 5000, corruption_rate: float = 0.05) -> pd.DataFrame:
    """Generate synthetic customer dataset with controlled quality issues."""
    np.random.seed(42)

    data = pd.DataFrame({
        "customer_id": [f"CUST-{i:06d}" for i in range(n)],
        "age": np.random.normal(35, 12, n).astype(int).clip(18, 90),
        "income": np.random.lognormal(10.5, 0.8, n).round(2),
        "credit_score": np.random.normal(680, 80, n).astype(int).clip(300, 850),
        "account_balance": np.random.exponential(5000, n).round(2),
        "transaction_count": np.random.poisson(25, n),
        "tenure_months": np.random.gamma(3, 12, n).astype(int),
        "category": np.random.choice(
            ["Premium", "Standard", "Basic", "Enterprise"], n,
            p=[0.15, 0.45, 0.30, 0.10]
        ),
        "region": np.random.choice(
            ["North", "South", "East", "West", "Central"], n
        ),
        "description": [
            np.random.choice([
                "Long-term customer with excellent payment history and consistent "
                "account activity. Regular monthly transactions observed.",
                "New customer onboarded through digital channel. Initial deposit "
                "processed and verification completed successfully.",
                "High-value client with diversified portfolio. Quarterly review "
                "scheduled for next month with relationship manager.",
                "bad data entry no info",
                "",
                "Customer flagged for review due to unusual transaction patterns "
                "detected by our automated monitoring system.",
            ]) for _ in range(n)
        ],
        "is_active": np.random.choice([True, False], n, p=[0.85, 0.15]),
        "risk_score": np.random.beta(2, 5, n).round(4),
    })

    # Inject quality issues
    n_corrupt = int(n * corruption_rate)
    idx = np.random.choice(n, n_corrupt, replace=False)

    # Null injection
    null_idx = idx[:n_corrupt // 3]
    data.loc[null_idx, "income"] = np.nan
    data.loc[null_idx[:len(null_idx)//2], "credit_score"] = np.nan

    # Outlier injection
    outlier_idx = idx[n_corrupt // 3: 2 * n_corrupt // 3]
    data.loc[outlier_idx, "account_balance"] = np.random.uniform(500000, 2000000, len(outlier_idx))
    data.loc[outlier_idx[:5], "age"] = [150, -5, 200, 999, 0]

    # Duplicate injection
    dup_idx = idx[2 * n_corrupt // 3:]
    duplicates = data.iloc[dup_idx].copy()
    data = pd.concat([data, duplicates], ignore_index=True)

    return data


def generate_reference_data(n: int = 5000) -> pd.DataFrame:
    """Generate clean reference dataset (no corruption)."""
    np.random.seed(0)
    return pd.DataFrame({
        "customer_id": [f"CUST-{i:06d}" for i in range(n)],
        "age": np.random.normal(35, 12, n).astype(int).clip(18, 90),
        "income": np.random.lognormal(10.5, 0.8, n).round(2),
        "credit_score": np.random.normal(680, 80, n).astype(int).clip(300, 850),
        "account_balance": np.random.exponential(5000, n).round(2),
        "transaction_count": np.random.poisson(25, n),
        "tenure_months": np.random.gamma(3, 12, n).astype(int),
        "category": np.random.choice(
            ["Premium", "Standard", "Basic", "Enterprise"], n,
            p=[0.15, 0.45, 0.30, 0.10]
        ),
        "region": np.random.choice(
            ["North", "South", "East", "West", "Central"], n
        ),
        "is_active": np.random.choice([True, False], n, p=[0.85, 0.15]),
        "risk_score": np.random.beta(2, 5, n).round(4),
    })


if __name__ == "__main__":
    output_dir = Path("data/sample")
    output_dir.mkdir(parents=True, exist_ok=True)

    print("Generating sample customer data...")
    customers = generate_customer_data()
    customers.to_csv(output_dir / "customers.csv", index=False)
    print(f"  Saved: {output_dir / 'customers.csv'} ({len(customers)} rows)")

    print("Generating reference data...")
    reference = generate_reference_data()
    reference.to_csv(output_dir / "reference.csv", index=False)
    print(f"  Saved: {output_dir / 'reference.csv'} ({len(reference)} rows)")

    print("Done! ✅")
