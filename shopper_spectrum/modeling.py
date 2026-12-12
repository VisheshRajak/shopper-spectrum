"""RFM segmentation and sparse item-based collaborative filtering."""

from __future__ import annotations

import os
from typing import Any

# KMeans can leak memory with Windows MKL when it starts more OpenMP threads
# than this relatively small customer table needs. Preserve any user override.
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

RFM_FEATURES = ["Recency", "Frequency", "Monetary"]
SEGMENT_DESCRIPTIONS = {
    "High-Value": "Recent customers who purchase often and contribute strong revenue.",
    "Regular": "Steady customers with repeat purchases and balanced spend.",
    "Occasional": "Customers with fewer purchases and lower overall spend.",
    "At-Risk": "Customers whose last purchase was long ago and who purchase less often.",
}


def build_rfm(clean: pd.DataFrame) -> pd.DataFrame:
    """Build one Recency, Frequency, Monetary row per identified customer."""
    if clean.empty:
        raise ValueError("No valid transactions remain after cleaning.")
    snapshot = clean["InvoiceDate"].max().normalize() + pd.Timedelta(days=1)
    rfm = (
        clean.groupby("CustomerID", observed=True)
        .agg(
            Recency=("InvoiceDate", lambda dates: (snapshot - dates.max()).days),
            Frequency=("InvoiceNo", "nunique"),
            Monetary=("Revenue", "sum"),
        )
        .reset_index()
    )
    rfm["Recency"] = rfm["Recency"].clip(lower=0)
    rfm["Frequency"] = rfm["Frequency"].clip(lower=1)
    rfm["Monetary"] = rfm["Monetary"].clip(lower=0)
    rfm.attrs["snapshot_date"] = snapshot
    return rfm


def _segment_names(centers: pd.DataFrame) -> dict[int, str]:
    """Give clusters readable labels using their original-scale RFM centroids."""
    ranks = centers[RFM_FEATURES].rank(pct=True)
    value_score = (
        0.25 * (1 - ranks["Recency"])
        + 0.375 * ranks["Frequency"]
        + 0.375 * ranks["Monetary"]
    )
    high_value = int(value_score.idxmax())
    risk_score = (
        ranks["Recency"]
        + (1 - ranks["Frequency"])
        + (1 - ranks["Monetary"])
    )
    remaining = [index for index in centers.index if index != high_value]
    at_risk = int(risk_score.loc[remaining].idxmax()) if remaining else high_value

    labels = {high_value: "High-Value"}
    if at_risk != high_value:
        labels[at_risk] = "At-Risk"
    middle = [index for index in centers.index if index not in labels]
    middle.sort(key=lambda index: value_score.loc[index], reverse=True)
    middle_names = ["Regular", "Occasional"]
    for index, name in zip(middle, middle_names):
        labels[int(index)] = name
    for index in centers.index:
        labels.setdefault(int(index), "Occasional")
    return labels


def _elbow_cluster_count(metrics: pd.DataFrame) -> int:
    """Find the inertia knee by the largest distance below the endpoint chord."""
    ordered = metrics.sort_values("clusters").reset_index(drop=True)
    if len(ordered) == 1:
        return int(ordered.loc[0, "clusters"])

    inertia = ordered["inertia"].to_numpy(dtype=float)
    span = inertia[0] - inertia[-1]
    if span <= 0:
        return int(ordered.loc[0, "clusters"])

    normalized = (inertia - inertia[-1]) / span
    straight_line = np.linspace(1.0, 0.0, len(inertia))
    elbow_distance = straight_line - normalized
    return int(ordered.loc[int(np.argmax(elbow_distance)), "clusters"])


def fit_rfm_clusters(
    rfm: pd.DataFrame,
    cluster_range: range = range(2, 7),
    silhouette_sample_size: int = 2000,
) -> dict[str, Any]:
    """Log-transform skewed RFM measures, scale them, then choose K by silhouette."""
    if len(rfm) < 3:
        raise ValueError("At least three customers are required for clustering.")

    features = np.log1p(rfm[RFM_FEATURES].clip(lower=0))
    scaler = StandardScaler()
    scaled = scaler.fit_transform(features)
    max_k = min(max(cluster_range), len(rfm) - 1)
    candidates = sorted({k for k in cluster_range if 2 <= k <= max_k})
    if not candidates:
        candidates = [2]

    records: list[dict[str, float | int]] = []
    fitted_models: dict[int, KMeans] = {}
    sample_size = min(silhouette_sample_size, len(rfm))
    for k in candidates:
        model = KMeans(n_clusters=k, random_state=42, n_init=20)
        clusters = model.fit_predict(scaled)
        distinct_clusters = np.unique(clusters).size
        score = (
            float(
                silhouette_score(
                    scaled,
                    clusters,
                    sample_size=sample_size if sample_size < len(rfm) else None,
                    random_state=42,
                )
            )
            if 2 <= distinct_clusters < len(rfm)
            else -1.0
        )
        records.append({"clusters": int(k), "inertia": float(model.inertia_), "silhouette": score})
        fitted_models[k] = model

    metrics = pd.DataFrame(records).sort_values("clusters").reset_index(drop=True)
    best_silhouette_row = metrics.sort_values(
        ["silhouette", "clusters"], ascending=[False, True]
    ).iloc[0]
    best_silhouette_k = int(best_silhouette_row["clusters"])
    elbow_k = _elbow_cluster_count(metrics)
    elbow_score = float(metrics.loc[metrics["clusters"].eq(elbow_k), "silhouette"].iloc[0])
    best_score = float(best_silhouette_row["silhouette"])

    # Prefer the inertia elbow for actionable segments when its silhouette is
    # within 25% of the best observed score; otherwise favor separation.
    if best_score > 0 and elbow_score >= 0.75 * best_score:
        selected_k = elbow_k
        selection_method = "elbow_within_75_percent_of_best_silhouette"
    else:
        selected_k = best_silhouette_k
        selection_method = "highest_silhouette"

    model = fitted_models[selected_k]
    cluster_ids = model.predict(scaled)
    centers = (
        rfm.assign(Cluster=cluster_ids)
        .groupby("Cluster", observed=True)[RFM_FEATURES]
        .mean()
        .reindex(range(model.n_clusters))
    )
    centers.index.name = "Cluster"
    centers["Customers"] = (
        pd.Series(cluster_ids).value_counts().reindex(centers.index, fill_value=0)
    )
    centers["Segment"] = pd.Series(_segment_names(centers))

    result = rfm.copy()
    result["Cluster"] = cluster_ids.astype(int)
    result["Segment"] = result["Cluster"].map(centers["Segment"])
    return {
        "scaler": scaler,
        "model": model,
        "metrics": metrics,
        "centers": centers,
        "rfm": result,
        "selected_k": selected_k,
        "selected_silhouette": float(
            metrics.loc[metrics["clusters"].eq(selected_k), "silhouette"].iloc[0]
        ),
        "best_silhouette_k": best_silhouette_k,
        "best_silhouette": best_score,
        "elbow_k": elbow_k,
        "selection_method": selection_method,
        "snapshot_date": rfm.attrs.get("snapshot_date"),
    }


def build_item_recommender(
    clean: pd.DataFrame,
) -> tuple[NearestNeighbors, csr_matrix, pd.DataFrame, dict[str, int]]:
    """Fit cosine neighbours over a sparse product-by-customer purchase matrix."""
    pairs = clean[["CustomerID", "StockCode", "Description"]].drop_duplicates()
    customer_codes, customers = pd.factorize(pairs["CustomerID"], sort=True)
    product_codes, products = pd.factorize(pairs["StockCode"], sort=True)
    matrix = csr_matrix(
        (np.ones(len(pairs), dtype=np.float32), (product_codes, customer_codes)),
        shape=(len(products), len(customers)),
        dtype=np.float32,
    )
    matrix.data[:] = 1.0

    description_by_code = (
        clean.groupby("StockCode", sort=True)["Description"]
        .agg(lambda values: values.mode().iat[0] if not values.mode().empty else values.iloc[0])
        .reindex(products)
    )
    catalog = pd.DataFrame(
        {"StockCode": products.astype(str), "Description": description_by_code.to_numpy()}
    )
    product_to_index = {str(code): int(index) for index, code in enumerate(products)}
    model = NearestNeighbors(metric="cosine", algorithm="brute", n_jobs=1)
    model.fit(matrix)
    return model, matrix, catalog, product_to_index


def recommend_products(
    model: NearestNeighbors,
    matrix: csr_matrix,
    catalog: pd.DataFrame,
    product_to_index: dict[str, int],
    stock_code: str,
    n: int = 5,
) -> pd.DataFrame:
    """Return up to five different products bought by similar customers."""
    code = str(stock_code)
    if code not in product_to_index:
        return pd.DataFrame(columns=["StockCode", "Description", "Similarity"])
    index = product_to_index[code]
    if len(catalog) <= 1 or n <= 0:
        return pd.DataFrame(columns=["StockCode", "Description", "Similarity"])

    count = min(n + 21, len(catalog))
    distances, indices = model.kneighbors(matrix[index], n_neighbors=count)
    rows: list[dict[str, Any]] = []
    seen_codes = {code}
    seen_descriptions: set[str] = set()
    for distance, candidate_index in zip(distances[0], indices[0]):
        candidate = catalog.iloc[int(candidate_index)]
        candidate_code = str(candidate["StockCode"])
        description = str(candidate["Description"])
        if candidate_code in seen_codes or description.casefold() in seen_descriptions:
            continue
        seen_codes.add(candidate_code)
        seen_descriptions.add(description.casefold())
        rows.append(
            {
                "StockCode": candidate_code,
                "Description": description,
                "Similarity": float(np.clip(1 - distance, 0, 1)),
            }
        )
        if len(rows) >= n:
            break
    return pd.DataFrame(rows, columns=["StockCode", "Description", "Similarity"])


def build_recommendation_index(
    model: NearestNeighbors,
    matrix: csr_matrix,
    catalog: pd.DataFrame,
    n: int = 5,
    candidate_count: int = 60,
) -> dict[str, list[dict[str, Any]]]:
    """Precompute the top item neighbors so the hosted app needs no SciPy or sklearn."""
    if catalog.empty:
        return {}
    neighbor_count = min(max(1, candidate_count), len(catalog))
    distances, indices = model.kneighbors(matrix, n_neighbors=neighbor_count)
    recommendations: dict[str, list[dict[str, Any]]] = {}

    for query_index, query_row in catalog.iterrows():
        query_code = str(query_row["StockCode"])
        rows: list[dict[str, Any]] = []
        seen_descriptions: set[str] = set()
        for distance, candidate_index in zip(distances[query_index], indices[query_index]):
            candidate = catalog.iloc[int(candidate_index)]
            candidate_code = str(candidate["StockCode"])
            description = str(candidate["Description"])
            if candidate_code == query_code or description.casefold() in seen_descriptions:
                continue
            seen_descriptions.add(description.casefold())
            rows.append(
                {
                    "StockCode": candidate_code,
                    "Description": description,
                    "Similarity": float(np.clip(1 - distance, 0, 1)),
                }
            )
            if len(rows) >= n:
                break
        recommendations[query_code] = rows
    return recommendations


def predict_segment(bundle: dict[str, Any], recency: float, frequency: float, monetary: float) -> tuple[str, int]:
    """Predict the saved KMeans segment for user-provided RFM values."""
    values = pd.DataFrame(
        [{"Recency": recency, "Frequency": frequency, "Monetary": monetary}],
        columns=RFM_FEATURES,
    ).clip(lower=0)
    scaled = bundle["scaler"].transform(np.log1p(values))
    cluster = int(bundle["model"].predict(scaled)[0])
    label = str(bundle["centers"].loc[cluster, "Segment"])
    return label, cluster
