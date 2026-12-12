"""Dataset loading, validation, and transaction cleaning."""

from pathlib import Path
from typing import Any

import pandas as pd

REQUIRED_COLUMNS = [
    "InvoiceNo",
    "StockCode",
    "Description",
    "Quantity",
    "InvoiceDate",
    "UnitPrice",
    "CustomerID",
    "Country",
]


def load_transactions(path: str | Path) -> pd.DataFrame:
    """Read the supplied Online Retail CSV while keeping identifiers as text."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {path}. Run `python scripts/download_dataset.py` first."
        )

    frame = pd.read_csv(
        path,
        encoding="utf-8-sig",
        dtype={"InvoiceNo": "string", "StockCode": "string", "CustomerID": "string"},
        low_memory=False,
    )
    frame.columns = frame.columns.astype(str).str.strip()
    missing = sorted(set(REQUIRED_COLUMNS) - set(frame.columns))
    if missing:
        raise ValueError(
            "The CSV is missing required columns: " + ", ".join(missing)
        )
    return frame[REQUIRED_COLUMNS].copy()


def clean_transactions(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Apply the project brief's cancellation, ID, quantity, and price rules."""
    missing = sorted(set(REQUIRED_COLUMNS) - set(raw.columns))
    if missing:
        raise ValueError("Input is missing required columns: " + ", ".join(missing))

    frame = raw[REQUIRED_COLUMNS].copy()
    row_count = len(frame)
    duplicate_count = int(frame.duplicated().sum())

    for column in ("InvoiceNo", "StockCode", "Description", "CustomerID", "Country"):
        frame[column] = frame[column].astype("string").str.strip()
    frame["Quantity"] = pd.to_numeric(frame["Quantity"], errors="coerce")
    frame["UnitPrice"] = pd.to_numeric(frame["UnitPrice"], errors="coerce")
    frame["InvoiceDate"] = pd.to_datetime(frame["InvoiceDate"], errors="coerce")

    missing_customer = frame["CustomerID"].isna() | frame["CustomerID"].eq("")
    cancelled = frame["InvoiceNo"].str.upper().str.startswith("C", na=False)
    invalid_values = (
        frame["Quantity"].isna()
        | frame["UnitPrice"].isna()
        | frame["InvoiceDate"].isna()
        | frame["Quantity"].le(0)
        | frame["UnitPrice"].le(0)
    )
    missing_product = (
        frame["StockCode"].isna()
        | frame["StockCode"].eq("")
        | frame["Description"].isna()
        | frame["Description"].eq("")
    )

    clean = frame.loc[
        ~(missing_customer | cancelled | invalid_values | missing_product)
    ].drop_duplicates()
    clean["Revenue"] = clean["Quantity"] * clean["UnitPrice"]
    clean = clean.reset_index(drop=True)

    stats = {
        "rows_received": int(row_count),
        "duplicate_rows_detected": duplicate_count,
        "rows_removed": int(row_count - len(clean)),
        "rows_cleaned": int(len(clean)),
        "customers_removed": int(missing_customer.sum()),
        "cancellation_rows_removed": int(cancelled.sum()),
        "nonpositive_or_invalid_rows": int(invalid_values.sum()),
        "missing_product_rows": int(missing_product.sum()),
        "date_min": clean["InvoiceDate"].min(),
        "date_max": clean["InvoiceDate"].max(),
    }
    return clean, stats
