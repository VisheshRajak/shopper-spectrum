"""Train and persist the segmentation and recommendation assets."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from .data import clean_transactions, load_transactions
from .modeling import (
    build_item_recommender,
    build_recommendation_index,
    build_rfm,
    fit_rfm_clusters,
)


def make_insights(clean: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Create compact tables used by the app and notebook."""
    country = (
        clean.groupby("Country", observed=True)
        .agg(Revenue=("Revenue", "sum"), Invoices=("InvoiceNo", "nunique"))
        .sort_values("Revenue", ascending=False)
        .head(12)
        .reset_index()
    )
    products = (
        clean.groupby(["StockCode", "Description"], observed=True)
        .agg(Units=("Quantity", "sum"), Revenue=("Revenue", "sum"))
        .sort_values("Units", ascending=False)
        .head(12)
        .reset_index()
    )
    monthly = (
        clean.assign(Month=clean["InvoiceDate"].dt.to_period("M").dt.to_timestamp())
        .groupby("Month", observed=True)
        .agg(Revenue=("Revenue", "sum"), Invoices=("InvoiceNo", "nunique"))
        .reset_index()
    )
    return {"country": country, "products": products, "monthly": monthly}


def train_models_from_clean(
    clean: pd.DataFrame,
    cleaning: dict[str, Any] | None = None,
    source_rows: int | None = None,
) -> dict[str, Any]:
    """Train both models from an already-cleaned transaction table."""
    rfm = build_rfm(clean)
    segmentation = fit_rfm_clusters(rfm)
    item_model, matrix, catalog, product_to_index = build_item_recommender(clean)

    return {
        "schema_version": 1,
        "source_rows": int(source_rows if source_rows is not None else len(clean)),
        "cleaning": cleaning or {},
        "transactions": len(clean),
        "customers": int(rfm["CustomerID"].nunique()),
        "invoices": int(clean["InvoiceNo"].nunique()),
        "segmentation": segmentation,
        "item_model": item_model,
        "product_matrix": matrix,
        "product_catalog": catalog,
        "product_to_index": product_to_index,
        "insights": make_insights(clean),
        "rfm": segmentation["rfm"],
    }


def train_models(data_path: str | Path) -> dict[str, Any]:
    """Load, clean, analyze, and train all project models."""
    raw = load_transactions(data_path)
    clean, cleaning = clean_transactions(raw)
    return train_models_from_clean(clean, cleaning=cleaning, source_rows=len(raw))


def make_deployment_bundle(bundle: dict[str, Any]) -> dict[str, Any]:
    """Keep only anonymous inference and aggregate insight assets for deployment."""
    fitted = bundle["segmentation"]
    centers = fitted["centers"].copy()
    segmentation = {
        "scaler_mean": fitted["scaler"].mean_.astype(float),
        "scaler_scale": fitted["scaler"].scale_.astype(float),
        "cluster_centers_scaled": fitted["model"].cluster_centers_.astype(float),
        "centers": centers,
        "metrics": fitted["metrics"],
        "selected_k": fitted["selected_k"],
        "selected_silhouette": fitted["selected_silhouette"],
        "best_silhouette_k": fitted["best_silhouette_k"],
        "best_silhouette": fitted["best_silhouette"],
        "elbow_k": fitted["elbow_k"],
        "selection_method": fitted["selection_method"],
        "snapshot_date": fitted["snapshot_date"],
    }
    recommendations = build_recommendation_index(
        bundle["item_model"], bundle["product_matrix"], bundle["product_catalog"]
    )
    return {
        "schema_version": 3,
        "source_rows": bundle["source_rows"],
        "cleaning": bundle["cleaning"],
        "transactions": bundle["transactions"],
        "customers": bundle["customers"],
        "invoices": bundle["invoices"],
        "segmentation": segmentation,
        "product_catalog": bundle["product_catalog"],
        "recommendations_by_code": recommendations,
        "insights": bundle["insights"],
    }
