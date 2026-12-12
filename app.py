"""Streamlit interface for Shopper Spectrum."""

from pathlib import Path
import os
import sys

# Keep the small RFM clustering job stable on Windows with MKL.
os.environ.setdefault("OMP_NUM_THREADS", "1")

import joblib
import pandas as pd
import plotly.express as px
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from shopper_spectrum.inference import (  # noqa: E402
    SEGMENT_DESCRIPTIONS,
    predict_segment,
    recommend_products,
)

ARTIFACT_PATH = PROJECT_ROOT / "artifacts" / "shopper_spectrum.joblib"

st.set_page_config(page_title="Shopper Spectrum", page_icon="🛒", layout="wide")
st.markdown(
    """
    <style>
      .block-container {padding-top: 2rem; padding-bottom: 3rem; max-width: 1280px;}
      .hero {padding: 1.35rem 1.6rem; border-radius: 18px; background: linear-gradient(115deg,#102a43,#1d4e89); color: #f5f9ff; margin-bottom: 1.25rem;}
      .hero h1 {margin: 0 0 .35rem 0; font-size: 2.15rem;}
      .hero p {margin: 0; color: #d8e8fb; font-size: 1.02rem;}
      [data-testid="stMetric"] {background: #f5f8fc; padding: 1rem; border-radius: 14px; border: 1px solid #e4ebf3;}
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Loading Shopper Spectrum models…")
def load_bundle() -> dict:
    if not ARTIFACT_PATH.exists():
        raise FileNotFoundError(
            "The trained model is missing. Run `python scripts/train_models.py` and include "
            "artifacts/shopper_spectrum.joblib in the deployment repository."
        )
    bundle = joblib.load(ARTIFACT_PATH)
    if bundle.get("schema_version") != 3:
        raise ValueError(
            "The model artifact is outdated. Rebuild it with `python scripts/train_models.py`."
        )
    return bundle


def render_overview(bundle: dict) -> None:
    st.markdown(
        '<section class="hero"><h1>Shopper Spectrum</h1>'
        '<p>Understand customer value and discover products shoppers buy together.</p></section>',
        unsafe_allow_html=True,
    )
    left, middle, right, final = st.columns(4)
    left.metric("Customers", f"{bundle['customers']:,}")
    middle.metric("Clean transactions", f"{bundle['transactions']:,}")
    right.metric("Products", f"{len(bundle['product_catalog']):,}")
    final.metric("Customer segments", f"{bundle['segmentation']['selected_k']}")

    st.subheader("What the data shows")
    countries = bundle["insights"]["country"]
    products = bundle["insights"]["products"]
    months = bundle["insights"]["monthly"]
    c1, c2 = st.columns(2)
    with c1:
        fig = px.bar(
            countries.sort_values("Revenue"), x="Revenue", y="Country", orientation="h",
            title="Revenue by country", labels={"Revenue": "Revenue (dataset units)", "Country": ""},
            color="Revenue", color_continuous_scale="Blues",
        )
        fig.update_layout(coloraxis_showscale=False, margin=dict(l=0, r=0, t=50, b=0))
        st.plotly_chart(fig, width="stretch")
    with c2:
        fig = px.line(
            months, x="Month", y="Revenue", markers=True, title="Monthly revenue",
            labels={"Revenue": "Revenue (dataset units)", "Month": ""},
        )
        fig.update_traces(line_color="#2563eb")
        fig.update_layout(margin=dict(l=0, r=0, t=50, b=0))
        st.plotly_chart(fig, width="stretch")

    c1, c2 = st.columns([1.15, 0.85])
    with c1:
        st.subheader("Top products by units sold")
        st.dataframe(
            products[["StockCode", "Description", "Units", "Revenue"]].style.format(
                {"Units": "{:,.0f}", "Revenue": "{:,.2f}"}
            ),
            hide_index=True,
            width="stretch",
        )
    with c2:
        st.subheader("Customer segment mix")
        profiles = bundle["segmentation"]["centers"].reset_index()
        profiles = profiles.sort_values("Customers")
        fig = px.bar(
            profiles,
            x="Customers",
            y="Segment",
            orientation="h",
            color="Segment",
            text="Customers",
            color_discrete_map={
                "High-Value": "#2563EB",
                "Regular": "#14B8A6",
                "Occasional": "#F59E0B",
                "At-Risk": "#EF4444",
            },
            labels={"Customers": "Customers", "Segment": ""},
        )
        fig.update_layout(showlegend=False, margin=dict(l=0, r=0, t=10, b=0))
        fig.update_traces(texttemplate="%{text:,.0f}", textposition="outside")
        st.plotly_chart(fig, width="stretch")
    st.caption(
        f"Selected k={bundle['segmentation']['selected_k']} by the inertia-elbow/silhouette rule "
        f"(silhouette {bundle['segmentation']['selected_silhouette']:.3f}); "
        f"highest separation was k={bundle['segmentation']['best_silhouette_k']} "
        f"({bundle['segmentation']['best_silhouette']:.3f}). "
        "Revenue uses the dataset's currency units."
    )


def render_recommendations(bundle: dict) -> None:
    st.title("Product recommendations")
    st.write("Enter an item name to find up to five products purchased by similar customers.")
    catalog = bundle["product_catalog"].copy()
    query = st.text_input("Product name", placeholder="For example, WHITE HANGING HEART T-LIGHT HOLDER")

    if not query.strip():
        st.info("Type a product name to see matches from the dataset.")
        return

    query_folded = query.strip().casefold()
    descriptions = catalog["Description"].astype(str)
    exact = catalog.loc[descriptions.str.casefold().eq(query_folded)]
    starts = catalog.loc[descriptions.str.casefold().str.startswith(query_folded)]
    matches = exact if not exact.empty else starts
    if matches.empty:
        matches = catalog.loc[descriptions.str.contains(query.strip(), case=False, regex=False, na=False)]
    if matches.empty:
        st.warning("No matching product found. Try a shorter part of the product name.")
        return

    matches = matches.drop_duplicates("StockCode").sort_values("Description")
    if len(matches) > 1:
        selected_label = st.selectbox("Choose the matching product", matches["Description"].tolist())
        selected = matches.loc[matches["Description"].eq(selected_label)].iloc[0]
    else:
        selected = matches.iloc[0]
        st.caption(f"Matched: {selected['Description']} ({selected['StockCode']})")

    if st.button("Get recommendations", type="primary"):
        results = recommend_products(bundle, str(selected["StockCode"]), n=5)
        if results.empty:
            st.info("There are not enough other products in this dataset to recommend alternatives.")
        else:
            st.subheader("Customers also bought")
            st.caption("Similarity summarizes overlap in purchase histories; it is not a guarantee of preference.")
            for rank, row in enumerate(results.itertuples(index=False), start=1):
                with st.container(border=True):
                    title, score = st.columns([0.8, 0.2])
                    title.markdown(f"**{rank}. {row.Description}**")
                    score.metric("Match", f"{row.Similarity:.0%}")
                    st.caption(f"Item code {row.StockCode}")


def render_segmentation(bundle: dict) -> None:
    st.title("Customer segmentation")
    st.write("Enter a customer's RFM values to predict which group they most resemble.")
    with st.form("segment_form"):
        c1, c2, c3 = st.columns(3)
        recency = c1.number_input("Recency (days)", min_value=0.0, value=30.0, step=1.0)
        frequency = c2.number_input("Frequency (invoices)", min_value=1.0, value=3.0, step=1.0)
        monetary = c3.number_input("Monetary (total spend)", min_value=0.0, value=250.0, step=10.0)
        submitted = st.form_submit_button("Predict cluster", type="primary")

    if submitted:
        label, cluster = predict_segment(bundle["segmentation"], recency, frequency, monetary)
        st.success(f"Predicted segment: **{label}**")
        st.write(SEGMENT_DESCRIPTIONS.get(label, "Customers with similar RFM behaviour."))
        center = bundle["segmentation"]["centers"].loc[cluster]
        st.caption(
            "This cluster's average values are "
            f"{center['Recency']:.0f} recency days, {center['Frequency']:.1f} invoices, "
            f"and {center['Monetary']:,.2f} dataset currency units in spend."
        )

    st.subheader("Segment profiles")
    profiles = bundle["segmentation"]["centers"].reset_index()
    profiles = profiles.rename(
        columns={"Recency": "Avg. recency (days)", "Frequency": "Avg. invoices", "Monetary": "Avg. spend (dataset units)"}
    )
    st.dataframe(
        profiles[["Segment", "Customers", "Avg. recency (days)", "Avg. invoices", "Avg. spend (dataset units)"]].style.format(
            {"Customers": "{:,.0f}", "Avg. recency (days)": "{:,.1f}", "Avg. invoices": "{:,.1f}", "Avg. spend (dataset units)": "{:,.2f}"}
        ),
        hide_index=True,
        width="stretch",
    )


def main() -> None:
    st.sidebar.title("Shopper Spectrum")
    page = st.sidebar.radio("Explore", ["Overview", "Product recommendations", "Customer segmentation"])
    try:
        bundle = load_bundle()
    except FileNotFoundError as error:
        st.title("Shopper Spectrum")
        st.info(str(error))
        st.markdown(
            "1. Install requirements with `pip install -r requirements.txt`.\n"
            "2. From this folder, run `python scripts/download_dataset.py`.\n"
            "3. Run `python scripts/train_models.py`, then `streamlit run app.py`."
        )
        st.link_button(
            "Open the dataset in Google Drive",
            "https://drive.google.com/file/d/1rzRwxm_CJxcRzfoo9Ix37A2JTlMummY-/view?usp=sharing",
        )
        return
    except Exception as error:
        st.error(f"Could not load the project data or model: {error}")
        st.caption("Review data/README.md and rerun scripts/train_models.py after fixing the dataset.")
        return

    if page == "Overview":
        render_overview(bundle)
    elif page == "Product recommendations":
        render_recommendations(bundle)
    else:
        render_segmentation(bundle)


if __name__ == "__main__":
    main()
