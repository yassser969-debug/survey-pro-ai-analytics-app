"""Generate the synthetic sample datasets in ``sample_data/``.

All values are randomly generated with a fixed seed. They do not describe real
people, institutions or survey responses.

Usage:
    python scripts/generate_sample_data.py
"""

from pathlib import Path

import numpy as np
import pandas as pd

OUT_DIR = Path(__file__).resolve().parent.parent / "sample_data"

COMMENTS = [
    "Clear explanations and useful examples in class",
    "More practice tasks before the final assessment would help",
    "Feedback arrived quickly and was easy to act on",
    "The workload felt heavy during the middle weeks",
    "Group activities improved my confidence",
    "I would like more detailed rubrics",
    None,
]


def likert_block(rng, n, items, base_mean):
    """Correlated 1-5 Likert items driven by one latent score."""
    latent = rng.normal(base_mean, 0.8, size=n)
    data = {}
    for item in items:
        raw = latent + rng.normal(0, 0.6, size=n)
        data[item] = np.clip(np.rint(raw), 1, 5).astype(int)
    return data


def make_dataset(rng, n, role, base_mean):
    items = [f"Q{i} Satisfaction item {i}" for i in range(1, 6)]
    df = pd.DataFrame({
        "Respondent ID": [f"{role[:1].upper()}{i:03d}" for i in range(1, n + 1)],
        "Role": role,
        "Age group": rng.choice(["18-24", "25-34", "35-44", "45+"], size=n, p=[0.35, 0.35, 0.2, 0.1]),
        "Programme": rng.choice(["Finance", "FinTech", "Business Analytics"], size=n),
        **likert_block(rng, n, items, base_mean),
        "Open comment": rng.choice(np.array(COMMENTS, dtype=object), size=n),
    })
    # A few missing Likert answers to exercise the data-quality and listwise-deletion logic.
    missing_rows = rng.choice(n, size=max(1, n // 20), replace=False)
    df[items[2]] = df[items[2]].astype("Int64")
    df.loc[missing_rows, items[2]] = pd.NA
    return df


def main():
    rng = np.random.default_rng(2026)
    OUT_DIR.mkdir(exist_ok=True)
    make_dataset(rng, 120, "student", 3.6).to_csv(OUT_DIR / "synthetic_student_survey.csv", index=False)
    make_dataset(rng, 40, "lecturer", 3.9).to_csv(OUT_DIR / "synthetic_lecturer_survey.csv", index=False)
    print(f"Wrote synthetic datasets to {OUT_DIR}")


if __name__ == "__main__":
    main()
