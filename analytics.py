"""Pure data-processing and statistics helpers for Survey Analytics Studio.

This module has no Streamlit dependency so that every calculation shown in the
app can be unit-tested in isolation (see ``tests/``).
"""

from __future__ import annotations

import io
import re
from collections import Counter
from pathlib import Path

import pandas as pd

SUPPORTED_EXTENSIONS = (".csv", ".xlsx", ".xls")
EXCEL_SHEET_NAME_LIMIT = 31

STOPWORDS = set("""
the and to of in a an is are was were for with on at by from this that these those it as be or if yes no not i you we they he she them their our your about into can could should would there here very more most less also have has had do does did because than then so such using use used assessment speaking course feedback formative summative learning teaching survey response responses question questions dataset data file files
""".split())


# ---------------------------------------------------------------------------
# Loading and cleaning
# ---------------------------------------------------------------------------

def clean_dataset_name(filename: str) -> str:
    """Turn an uploaded file name into a readable dataset label."""
    name = Path(filename).stem
    name = re.sub(r"[_\-]+", " ", name)
    name = re.sub(r"\s+", " ", name).strip()
    return name.title() or "Dataset"


def make_unique_name(base_name: str, existing) -> str:
    """Return ``base_name`` or ``base_name (n)`` so it does not clash with ``existing``."""
    if base_name not in existing:
        return base_name
    counter = 2
    while f"{base_name} ({counter})" in existing:
        counter += 1
    return f"{base_name} ({counter})"


def make_unique_columns(columns) -> list[str]:
    """Strip whitespace / non-breaking spaces and de-duplicate column names."""
    cleaned = (
        pd.Series(columns)
        .astype(str)
        .str.replace("\xa0", "", regex=False)
        .str.strip()
        .replace("", "Unnamed")
        .tolist()
    )
    seen: dict[str, int] = {}
    result = []
    for col in cleaned:
        seen[col] = seen.get(col, 0) + 1
        result.append(col if seen[col] == 1 else f"{col}_{seen[col]}")
    return result


def clean_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = make_unique_columns(df.columns)
    return df


def read_tabular_file(file_name: str, file_bytes: bytes) -> pd.DataFrame:
    """Read CSV / XLSX / XLS bytes into a cleaned DataFrame.

    Raises ``ValueError`` for unsupported extensions or empty files.
    """
    lower_name = file_name.lower()
    if not lower_name.endswith(SUPPORTED_EXTENSIONS):
        raise ValueError(
            f"Unsupported file type. Supported formats: {', '.join(SUPPORTED_EXTENSIONS)}"
        )
    if not file_bytes:
        raise ValueError("The file is empty.")

    buffer = io.BytesIO(file_bytes)
    if lower_name.endswith(".csv"):
        try:
            df = pd.read_csv(buffer)
        except UnicodeDecodeError:
            buffer.seek(0)
            df = pd.read_csv(buffer, encoding="latin-1")
    else:
        df = pd.read_excel(buffer)
    return clean_dataframe(df)


# ---------------------------------------------------------------------------
# Column type detection
# ---------------------------------------------------------------------------

def coerce_numeric_series(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


def numeric_columns(df: pd.DataFrame) -> list[str]:
    """Columns with at least two values that can be read as numbers."""
    return [col for col in df.columns if coerce_numeric_series(df[col]).notna().sum() >= 2]


def categorical_columns(df: pd.DataFrame, max_unique: int = 40) -> list[str]:
    """Columns with between 2 and ``max_unique`` distinct non-missing values."""
    return [col for col in df.columns if 1 < df[col].nunique(dropna=True) <= max_unique]


def likely_text_columns(df: pd.DataFrame) -> list[str]:
    """Heuristic for open-text columns: long values or mostly unique values."""
    cols = []
    for col in df.columns:
        s = df[col].dropna().astype(str)
        if s.empty:
            continue
        avg_len = s.str.len().mean()
        unique_ratio = s.nunique() / max(len(s), 1)
        if avg_len > 25 or unique_ratio > 0.65:
            cols.append(col)
    return cols


# ---------------------------------------------------------------------------
# Descriptive statistics
# ---------------------------------------------------------------------------

def summary_table(df: pd.DataFrame, column: str) -> pd.DataFrame:
    """Frequency table for one column. Missing values are counted as ``"Missing"``.

    Percentages are calculated over all rows (including missing) so they sum to 100.
    """
    data = df[column].fillna("Missing").astype(str).str.strip()
    counts = data.value_counts(dropna=False)
    total = max(len(df), 1)
    return pd.DataFrame({
        "Response": counts.index,
        "Count": counts.values,
        "Percentage": (counts.values / total * 100).round(1),
    })


def cronbach_alpha(data: pd.DataFrame):
    """Cronbach's alpha using sample variances (ddof=1) and listwise deletion.

    alpha = k / (k - 1) * (1 - sum(item variances) / variance(total score))

    Returns ``(alpha or None, valid_rows, item_count)``. ``None`` is returned when
    there are fewer than two items, fewer than two complete rows, or zero total variance.
    """
    data = data.apply(pd.to_numeric, errors="coerce").dropna()
    k = data.shape[1]
    if k < 2 or len(data) < 2:
        return None, len(data), k
    item_var = data.var(axis=0, ddof=1)
    total_var = data.sum(axis=1).var(ddof=1)
    if total_var == 0 or pd.isna(total_var):
        return None, len(data), k
    alpha = (k / (k - 1)) * (1 - item_var.sum() / total_var)
    return float(alpha), len(data), k


def alpha_label(alpha) -> str:
    """Conventional (George & Mallery style) reliability bands."""
    if alpha is None:
        return "Not enough valid data"
    if alpha >= 0.90:
        return "Excellent reliability"
    if alpha >= 0.80:
        return "Good reliability"
    if alpha >= 0.70:
        return "Acceptable reliability"
    if alpha >= 0.60:
        return "Questionable reliability"
    return "Poor reliability"


def text_keywords(series: pd.Series, top_n: int = 20) -> pd.DataFrame:
    """Most frequent words (3+ Latin letters) after removing stop words."""
    text = " ".join(series.dropna().astype(str).tolist()).lower()
    words = re.findall(r"[a-zA-Z]{3,}", text)
    words = [word for word in words if word not in STOPWORDS]
    return pd.DataFrame(Counter(words).most_common(top_n), columns=["Keyword", "Count"])


def column_profile(df: pd.DataFrame, column: str) -> dict:
    numeric = coerce_numeric_series(df[column])
    return {
        "Rows": int(len(df)),
        "Valid values": int(df[column].notna().sum()),
        "Unique values": int(df[column].nunique(dropna=True)),
        "Numeric values": int(numeric.notna().sum()),
        "Detected as numeric": bool(numeric.notna().sum() >= 2),
    }


def distribution_for_comparison(series: pd.Series, label: str) -> pd.DataFrame:
    table = series.fillna("Missing").astype(str).str.strip().value_counts(dropna=False).reset_index()
    table.columns = ["Value", "Count"]
    table["Dataset column"] = label
    table["Percentage"] = (table["Count"] / max(len(series), 1) * 100).round(1)
    return table.head(25)


# ---------------------------------------------------------------------------
# Export
# ---------------------------------------------------------------------------

def safe_sheet_name(name: str, used: set) -> str:
    """Return an Excel-safe, unique (case-insensitive) sheet name and record it in ``used``."""
    base = re.sub(r"[^A-Za-z0-9 _-]", "", str(name)).strip()[:EXCEL_SHEET_NAME_LIMIT] or "Dataset"
    candidate = base
    counter = 2
    used_lower = {u.lower() for u in used}
    while candidate.lower() in used_lower:
        suffix = f"_{counter}"
        candidate = base[:EXCEL_SHEET_NAME_LIMIT - len(suffix)] + suffix
        counter += 1
    used.add(candidate)
    return candidate


def build_export_workbook(summary_df: pd.DataFrame, datasets: dict, max_rows: int = 5000) -> bytes:
    """Build the Excel export: a ``Summary`` sheet plus one sheet per dataset (first ``max_rows`` rows)."""
    buffer = io.BytesIO()
    used: set = set()
    with pd.ExcelWriter(buffer, engine="xlsxwriter") as writer:
        summary_df.to_excel(writer, sheet_name=safe_sheet_name("Summary", used), index=False)
        for name, item in datasets.items():
            item["df"].head(max_rows).to_excel(writer, sheet_name=safe_sheet_name(name, used), index=False)
    return buffer.getvalue()
