"""Lightweight prediction helpers used by the deployed Streamlit app."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

SEGMENT_DESCRIPTIONS = {
    "High-Value": "Recent customers who purchase often and contribute strong revenue.",
    "Regular": "Steady customers with repeat purchases and balanced spend.",
    "Occasional": "Customers with fewer purchases and lower overall spend.",
    "At-Risk": "Customers whose last purchase was long ago and who purchase less often.",
}


def recommend_products(
    bundle: dict[str, Any], stock_code: str, n: int = 5
) -> pd.DataFrame:
    """Read precomputed product neighbors from the slim deployment artifact."""
    columns = ["StockCode", "Description", "Similarity"]
    if n <= 0:
        return pd.DataFrame(columns=columns)
    rows = bundle.get("recommendations_by_code", {}).get(str(stock_code), [])[:n]
    return pd.DataFrame(rows, columns=columns)


def predict_segment(
    segmentation: dict[str, Any], recency: float, frequency: float, monetary: float
) -> tuple[str, int]:
    """Predict the nearest stored KMeans centroid without importing sklearn."""
    values = np.asarray([recency, frequency, monetary], dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("RFM inputs must be finite numbers.")
    values = np.clip(values, [0.0, 1.0, 0.0], None)
    transformed = np.log1p(values)
    scaled = (transformed - np.asarray(segmentation["scaler_mean"])) / np.asarray(
        segmentation["scaler_scale"]
    )
    centers = np.asarray(segmentation["cluster_centers_scaled"])
    cluster = int(np.square(centers - scaled).sum(axis=1).argmin())
    label = str(segmentation["centers"].loc[cluster, "Segment"])
    return label, cluster
