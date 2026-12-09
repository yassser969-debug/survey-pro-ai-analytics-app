import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from analytics import (  # noqa: E402
    alpha_label,
    build_export_workbook,
    categorical_columns,
    clean_dataset_name,
    cronbach_alpha,
    make_unique_columns,
    make_unique_name,
    numeric_columns,
    read_tabular_file,
    safe_sheet_name,
    summary_table,
    text_keywords,
)

SAMPLE_DIR = Path(__file__).resolve().parent.parent / "sample_data"


# --- Cronbach's alpha -------------------------------------------------------

def test_cronbach_alpha_hand_calculated_example():
    # Item variances (ddof=1): 1.6667 and 1.5833; total-score variance: 6.25
    # alpha = 2 * (1 - 3.25 / 6.25) = 0.96
    df = pd.DataFrame({"a": [1, 2, 3, 4], "b": [2, 3, 3, 5]})
    alpha, n, k = cronbach_alpha(df)
    assert alpha == pytest.approx(0.96)
    assert (n, k) == (4, 2)


def test_cronbach_alpha_matches_covariance_formula():
    rng = np.random.default_rng(0)
    latent = rng.normal(size=200)
    df = pd.DataFrame({f"q{i}": latent + rng.normal(scale=0.7, size=200) for i in range(5)})
    cov = df.cov().to_numpy()
    k = cov.shape[0]
    expected = k / (k - 1) * (1 - np.trace(cov) / cov.sum())
    alpha, _, _ = cronbach_alpha(df)
    assert alpha == pytest.approx(expected)


def test_cronbach_alpha_identical_items_is_one():
    df = pd.DataFrame({"a": [1, 2, 3, 4, 5], "b": [1, 2, 3, 4, 5], "c": [1, 2, 3, 4, 5]})
    alpha, _, _ = cronbach_alpha(df)
    assert alpha == pytest.approx(1.0)


def test_cronbach_alpha_listwise_deletion_and_text_values():
    df = pd.DataFrame({"a": [1, 2, None, 4, "n/a"], "b": [2, 3, 3, 5, 4]})
    alpha, n, k = cronbach_alpha(df)
    assert n == 3  # rows with a missing / non-numeric value are dropped
    assert k == 2
    assert alpha is not None


@pytest.mark.parametrize(
    "df",
    [
        pd.DataFrame({"a": [1, 2, 3]}),                        # one item
        pd.DataFrame({"a": [1], "b": [2]}),                    # one row
        pd.DataFrame({"a": [3, 3, 3], "b": [3, 3, 3]}),        # zero variance
    ],
)
def test_cronbach_alpha_returns_none_when_undefined(df):
    alpha, _, _ = cronbach_alpha(df)
    assert alpha is None


@pytest.mark.parametrize(
    "alpha,label",
    [(None, "Not enough valid data"), (0.95, "Excellent reliability"), (0.85, "Good reliability"),
     (0.7, "Acceptable reliability"), (0.65, "Questionable reliability"), (0.2, "Poor reliability")],
)
def test_alpha_label_bands(alpha, label):
    assert alpha_label(alpha) == label


# --- Frequency tables -------------------------------------------------------

def test_summary_table_counts_missing_and_sums_to_100():
    df = pd.DataFrame({"q": ["Yes", "No", "Yes", None, " Yes "]})
    table = summary_table(df, "q").set_index("Response")
    assert table.loc["Yes", "Count"] == 3  # surrounding whitespace is stripped
    assert table.loc["Missing", "Count"] == 1
    assert table["Percentage"].sum() == pytest.approx(100.0)


# --- Cleaning and type detection -------------------------------------------

def test_make_unique_columns_handles_duplicates_blanks_and_nbsp():
    assert make_unique_columns(["Age", "Age", "\xa0Name ", ""]) == ["Age", "Age_2", "Name", "Unnamed"]


def test_dataset_naming():
    assert clean_dataset_name("student_survey-2026.xlsx") == "Student Survey 2026"
    assert make_unique_name("Survey", {"Survey": 1, "Survey (2)": 1}) == "Survey (3)"


def test_column_type_detection():
    df = pd.DataFrame({
        "score": ["1", "2", "x", "4"],
        "group": ["A", "B", "A", "B"],
        "constant": ["z", "z", "z", "z"],
    })
    assert "score" in numeric_columns(df)
    assert "group" not in numeric_columns(df)
    assert categorical_columns(df) == ["score", "group"]


def test_text_keywords_removes_stopwords():
    kw = text_keywords(pd.Series(["The workload was heavy", "Heavy workload and clear rubrics", None]))
    top = dict(zip(kw["Keyword"], kw["Count"]))
    assert top["workload"] == 2 and top["heavy"] == 2
    assert "the" not in top and "and" not in top


# --- File loading -----------------------------------------------------------

def test_read_csv_with_latin1_fallback():
    data = "Name,Score\nJosé,4\n".encode("latin-1")
    df = read_tabular_file("x.csv", data)
    assert df.loc[0, "Name"] == "José"


def test_read_xlsx_roundtrip():
    buffer = io.BytesIO()
    pd.DataFrame({"a": [1, 2]}).to_excel(buffer, index=False)
    df = read_tabular_file("x.xlsx", buffer.getvalue())
    assert df["a"].tolist() == [1, 2]


@pytest.mark.parametrize("name,data", [("x.pdf", b"abc"), ("x.csv", b"")])
def test_read_rejects_invalid_input(name, data):
    with pytest.raises(ValueError):
        read_tabular_file(name, data)


# --- Export -----------------------------------------------------------------

def test_safe_sheet_name_unique_and_valid():
    used = set()
    names = [safe_sheet_name(n, used) for n in ["Summary", "summary", "A" * 40, "A" * 40, "???"]]
    assert len({n.lower() for n in names}) == len(names)
    assert all(len(n) <= 31 for n in names)
    assert names[-1] == "Dataset"


def test_export_workbook_with_colliding_names():
    df = pd.DataFrame({"x": [1, 2]})
    datasets = {
        "Summary": {"df": df},
        "Survey (2)": {"df": df},
        "Survey 2": {"df": df},
    }
    content = build_export_workbook(pd.DataFrame({"Dataset": ["a"]}), datasets)
    sheets = pd.read_excel(io.BytesIO(content), sheet_name=None)
    assert len(sheets) == 4


# --- Synthetic sample data --------------------------------------------------

@pytest.mark.parametrize("file_name", ["synthetic_student_survey.csv", "synthetic_lecturer_survey.csv"])
def test_sample_data_loads_and_has_reliable_scale(file_name):
    path = SAMPLE_DIR / file_name
    df = read_tabular_file(path.name, path.read_bytes())
    likert = [c for c in df.columns if c.startswith("Q")]
    assert len(likert) == 5
    alpha, n, _ = cronbach_alpha(df[likert])
    assert alpha is not None and alpha > 0.7
    assert n < len(df)  # rows with missing answers are excluded
