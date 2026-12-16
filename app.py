"""Streamlit interface for Shopper Spectrum."""

from pathlib import Path
from html import escape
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
      :root { color-scheme: light; }
      [data-testid="stAppViewContainer"] {background: #f3f6f7;}
      [data-testid="stHeader"] {background: transparent;}
      .block-container {padding: 1.8rem 2.1rem 3.5rem; max-width: 1440px;}
      h1, h2, h3 {letter-spacing: -.035em;}
      p {line-height: 1.55;}
      [data-testid="stSidebar"] {background: #102338; border-right: 1px solid #20384e;}
      [data-testid="stSidebar"] > div:first-child {padding-top: 1.35rem;}
      [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] {color: #c7d4df;}
      [data-testid="stSidebar"] [data-testid="stRadio"] > label {color: #8fa5b8; font-size: .72rem; font-weight: 700; letter-spacing: .14em; text-transform: uppercase;}
      [data-testid="stSidebar"] [role="radiogroup"] {gap: .35rem;}
      [data-testid="stSidebar"] [role="radiogroup"] label {padding: .55rem .7rem; border-radius: 11px; color: #c7d4df; transition: background .18s ease, color .18s ease;}
      [data-testid="stSidebar"] [role="radiogroup"] label:hover {background: #19334a; color: #fff;}
      [data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {background: #20445b; color: #fff;}
      .brand {display: flex; align-items: center; gap: .75rem; margin: .15rem 0 1.8rem;}
      .brand-mark {display: grid; place-items: center; width: 42px; height: 42px; border-radius: 13px; background: linear-gradient(145deg,#57c5b6,#21897f); color: #082b34; font-size: .9rem; font-weight: 900; letter-spacing: -.06em; box-shadow: 0 8px 20px #06182755;}
      .brand-name {color: #f3f7fa; font-size: 1.06rem; font-weight: 750; line-height: 1.1; letter-spacing: -.035em;}
      .brand-meta {margin-top: .3rem; color: #87a0b4; font-size: .58rem; font-weight: 750; letter-spacing: .16em;}
      .sidebar-note {display: flex; gap: .55rem; align-items: flex-start; margin-top: 2rem; padding: .85rem; border: 1px solid #2c465b; border-radius: 13px; background: #172f44; color: #d8e4ed; font-size: .74rem;}
      .sidebar-note strong {display: block; color: #eff7fb; font-size: .76rem;}
      .sidebar-dot {flex: none; width: 8px; height: 8px; margin-top: .3rem; border-radius: 50%; background: #55c1a8; box-shadow: 0 0 0 4px #55c1a822;}
      .hero {position: relative; display: flex; align-items: center; justify-content: space-between; gap: 2rem; overflow: hidden; margin: .15rem 0 1.4rem; padding: 2rem 2.1rem; border: 1px solid #244a61; border-radius: 23px; background: radial-gradient(circle at 80% 10%,#286b70 0,transparent 31%), linear-gradient(120deg,#102338 0%,#163951 60%,#1f5d64 100%); color: #f5f9fb; box-shadow: 0 18px 42px #152f4018;}
      .hero:after {position: absolute; right: 14%; bottom: -110px; width: 250px; height: 250px; border: 1px solid #ffffff1c; border-radius: 50%; content: ""; box-shadow: 0 0 0 28px #ffffff08, 0 0 0 58px #ffffff06; pointer-events: none;}
      .hero-copy, .hero-stamp {position: relative; z-index: 1;}
      .hero h1 {margin: .35rem 0 .55rem; color: #f7fbfc; font-size: clamp(2rem,4vw,3rem); font-weight: 780; line-height: 1.04;}
      .hero p {max-width: 640px; margin: 0; color: #c7dce2; font-size: 1rem;}
      .eyebrow {margin: 0; color: #438e87; font-size: .68rem; font-weight: 800; letter-spacing: .16em; text-transform: uppercase;}
      .hero .eyebrow {color: #77d5c2;}
      .hero-stamp {min-width: 175px; padding: .9rem 1rem; border: 1px solid #ffffff2c; border-radius: 15px; background: #ffffff0d; backdrop-filter: blur(8px);}
      .hero-stamp span, .hero-stamp small {display: block; color: #c1d5dc; font-size: .63rem; font-weight: 700; letter-spacing: .11em; text-transform: uppercase;}
      .hero-stamp strong {display: block; margin: .35rem 0; color: #fff; font-size: 1.05rem; letter-spacing: -.02em;}
      .page-heading {margin: .35rem 0 1.15rem;}
      .page-heading h1 {margin: .25rem 0 .42rem; color: #142b40; font-size: clamp(1.85rem,3.4vw,2.5rem); font-weight: 770; line-height: 1.08;}
      .page-heading p {max-width: 720px; margin: 0; color: #637588; font-size: .98rem;}
      .section-heading {display: flex; align-items: end; justify-content: space-between; gap: 1rem; margin: 1.7rem 0 .75rem;}
      .section-heading h2 {margin: .18rem 0 0; color: #183248; font-size: 1.28rem; font-weight: 740;}
      .section-heading p {margin: .2rem 0 0; color: #718296; font-size: .83rem;}
      [data-testid="stMetric"] {min-height: 112px; padding: 1rem 1.1rem; border: 1px solid #e2e9eb; border-radius: 16px; background: #fff; box-shadow: 0 5px 18px #19324108;}
      [data-testid="stMetricLabel"] {color: #718296; font-size: .75rem; font-weight: 700; letter-spacing: .02em;}
      [data-testid="stMetricValue"] {color: #183248; font-size: 1.8rem; font-weight: 760; letter-spacing: -.045em;}
      [data-testid="stVerticalBlockBorderWrapper"] {border-color: #e0e8e9; border-radius: 17px; background: #fff; box-shadow: 0 5px 20px #19324108;}
      .chart-kicker {margin: .1rem 0 .2rem; color: #4b9189; font-size: .64rem; font-weight: 800; letter-spacing: .15em; text-transform: uppercase;}
      .chart-title {margin: 0 0 .18rem; color: #19344a; font-size: 1.05rem; font-weight: 750; letter-spacing: -.02em;}
      .chart-note {margin: 0 0 .7rem; color: #7a8b9a; font-size: .77rem;}
      .recommendation-card {display: grid; grid-template-columns: 42px 1fr auto; gap: .7rem; align-items: center; margin: .45rem 0; padding: .95rem 1rem; border: 1px solid #e1e9e9; border-radius: 15px; background: #fff; box-shadow: 0 5px 18px #19324108;}
      .recommendation-rank {display: grid; place-items: center; width: 36px; height: 36px; border-radius: 11px; background: #e6f4f1; color: #28746d; font-size: .78rem; font-weight: 850;}
      .recommendation-title {color: #1a3449; font-size: .9rem; font-weight: 700; line-height: 1.35;}
      .recommendation-code {margin-top: .22rem; color: #81909e; font-size: .7rem;}
      .recommendation-score {padding: .42rem .65rem; border-radius: 999px; background: #eff7f5; color: #236d67; font-size: .78rem; font-weight: 800; white-space: nowrap;}
      .segment-result {margin: 1rem 0; padding: 1.1rem 1.2rem; border: 1px solid #cfe7df; border-radius: 16px; background: linear-gradient(110deg,#edf8f4,#f7fbf8);}
      .segment-result .result-label {color: #648378; font-size: .65rem; font-weight: 800; letter-spacing: .14em; text-transform: uppercase;}
      .segment-result h3 {margin: .25rem 0; color: #1c6158; font-size: 1.25rem;}
      .segment-result p {margin: 0; color: #4f6e67; font-size: .9rem;}
      .segment-result.high-value {border-color: #b9e0d7; background: linear-gradient(110deg,#e7f6f1,#f8fcfa);}
      .segment-result.regular {border-color: #c8dced; background: linear-gradient(110deg,#edf5fb,#fbfdff);}
      .segment-result.regular h3 {color: #315f89;}
      .segment-result.occasional {border-color: #edd9b8; background: linear-gradient(110deg,#fff7e9,#fffdfa);}
      .segment-result.occasional h3 {color: #9a6a2c;}
      .segment-result.at-risk {border-color: #ebcbc5; background: linear-gradient(110deg,#fff1ee,#fffafa);}
      .segment-result.at-risk h3 {color: #a75247;}
      [data-baseweb="input"] > div, [data-baseweb="select"] > div {border-color: #dbe4e7; border-radius: 10px;}
      .stButton button, .stFormSubmitButton button {border-radius: 10px; font-weight: 700; transition: transform .15s ease, box-shadow .15s ease;}
      .stButton button:hover, .stFormSubmitButton button:hover {transform: translateY(-1px); box-shadow: 0 7px 18px #2a6f6a24;}
      [data-testid="stDataFrame"] {border: 1px solid #e4ebed; border-radius: 13px; overflow: hidden;}
      [data-testid="stAlert"] {border-radius: 13px;}
      @media (max-width: 1050px) {
        .block-container {padding-left: 1.35rem; padding-right: 1.35rem;}
        div[data-testid="stHorizontalBlock"] {flex-wrap: wrap; gap: .8rem;}
        div[data-testid="stHorizontalBlock"] > div[data-testid="column"] {flex: 1 1 calc(50% - .8rem) !important; min-width: calc(50% - .8rem) !important;}
      }
      @media (max-width: 650px) {
        .block-container {padding: 1.1rem .9rem 2.4rem;}
        .hero {align-items: flex-start; flex-direction: column; padding: 1.4rem; border-radius: 18px;}
        .hero-stamp {min-width: 0; width: 100%;}
        div[data-testid="stHorizontalBlock"] > div[data-testid="column"] {flex: 1 1 100% !important; min-width: 100% !important;}
        .recommendation-card {grid-template-columns: 36px 1fr;}
        .recommendation-score {grid-column: 2; justify-self: start;}
      }
    </style>
    """,
    unsafe_allow_html=True,
)


def render_page_heading(eyebrow: str, title: str, description: str) -> None:
    st.markdown(
        f'<div class="page-heading"><div class="eyebrow">{escape(eyebrow)}</div>'
        f'<h1>{escape(title)}</h1><p>{escape(description)}</p></div>',
        unsafe_allow_html=True,
    )


def render_section_heading(eyebrow: str, title: str, description: str = "") -> None:
    st.markdown(
        f'<div class="section-heading"><div><div class="eyebrow">{escape(eyebrow)}</div>'
        f'<h2>{escape(title)}</h2><p>{escape(description)}</p></div></div>',
        unsafe_allow_html=True,
    )


def style_figure(fig, *, horizontal: bool = False) -> None:
    fig.update_layout(
        template="plotly_white",
        font=dict(family="Inter, ui-sans-serif, system-ui, sans-serif", color="#637588", size=12),
        paper_bgcolor="rgba(255,255,255,0)",
        plot_bgcolor="rgba(255,255,255,0)",
        margin=dict(l=8, r=12, t=12, b=8),
        hoverlabel=dict(bgcolor="#102338", font_color="#ffffff", bordercolor="#102338"),
    )
    fig.update_xaxes(showgrid=horizontal, gridcolor="#e8edef", zeroline=False, linecolor="#e8edef")
    fig.update_yaxes(showgrid=not horizontal, gridcolor="#e8edef", zeroline=False, linecolor="#e8edef")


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
        '<section class="hero"><div class="hero-copy">'
        '<div class="eyebrow">Customer intelligence · Online retail</div>'
        '<h1>Shopper Spectrum</h1>'
        '<p>Turn transaction history into clear customer segments and useful product connections.</p>'
        '</div><div class="hero-stamp"><span>Analytics toolkit</span>'
        '<strong>RFM + affinity</strong><small>Built from retail baskets</small></div></section>',
        unsafe_allow_html=True,
    )
    left, middle, right, final = st.columns(4)
    left.metric("Customers", f"{bundle['customers']:,}")
    middle.metric("Transaction lines", f"{bundle['transactions']:,}")
    right.metric("Products", f"{len(bundle['product_catalog']):,}")
    final.metric("Customer segments", f"{bundle['segmentation']['selected_k']}")

    render_section_heading(
        "Retail performance",
        "A view of the business",
        "Revenue patterns across markets and time.",
    )
    countries = bundle["insights"]["country"]
    products = bundle["insights"]["products"]
    months = bundle["insights"]["monthly"]
    monthly_view = months.sort_values("Month").copy()
    monthly_view["MonthLabel"] = pd.to_datetime(monthly_view["Month"]).dt.strftime("%b %Y")
    c1, c2 = st.columns(2)
    with c1:
        with st.container(border=True):
            st.markdown(
                '<div class="chart-kicker">Geography</div><div class="chart-title">Revenue by country</div>'
                '<div class="chart-note">Top markets by recorded sales</div>',
                unsafe_allow_html=True,
            )
            country_view = countries.sort_values("Revenue", ascending=False).head(8).sort_values("Revenue")
            fig = px.bar(
                country_view,
                x="Revenue",
                y="Country",
                orientation="h",
                labels={"Revenue": "Revenue (dataset units)", "Country": ""},
                color_discrete_sequence=["#338b83"],
            )
            fig.update_traces(marker_line_width=0, hovertemplate="%{y}<br>Revenue %{x:,.0f}<extra></extra>")
            style_figure(fig, horizontal=True)
            fig.update_layout(height=300, bargap=.35)
            st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
    with c2:
        with st.container(border=True):
            st.markdown(
                '<div class="chart-kicker">Time</div><div class="chart-title">Monthly revenue</div>'
                '<div class="chart-note">Sales trend through the analysis period</div>',
                unsafe_allow_html=True,
            )
            fig = px.line(
                monthly_view,
                x="MonthLabel",
                y="Revenue",
                markers=True,
                labels={"Revenue": "Revenue (dataset units)", "MonthLabel": ""},
                color_discrete_sequence=["#338b83"],
            )
            fig.update_traces(
                line=dict(width=3),
                marker=dict(size=7, color="#338b83", line=dict(width=2, color="#ffffff")),
                fill="tozeroy",
                fillcolor="rgba(51,139,131,.09)",
                hovertemplate="%{x}<br>Revenue %{y:,.0f}<extra></extra>",
            )
            style_figure(fig)
            fig.update_layout(height=300)
            fig.update_xaxes(type="category")
            st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})

    render_section_heading(
        "Product demand",
        "Top products by units sold",
        "The most frequently purchased items in the cleaned transactions.",
    )
    with st.container(border=True):
        st.dataframe(
            products[["StockCode", "Description", "Units", "Revenue"]].style.format(
                {"Units": "{:,.0f}", "Revenue": "{:,.2f}"}
            ),
            hide_index=True,
            width="stretch",
            height=360,
        )

    render_section_heading(
        "Customer mix",
        "Four ways customers shop",
        "Segment sizes from the selected RFM clustering model.",
    )
    with st.container(border=True):
        profiles = bundle["segmentation"]["centers"].reset_index().sort_values("Customers")
        fig = px.bar(
            profiles,
            x="Customers",
            y="Segment",
            orientation="h",
            color="Segment",
            text="Customers",
            color_discrete_map={
                "High-Value": "#31877d",
                "Regular": "#5c9f91",
                "Occasional": "#d29b54",
                "At-Risk": "#c67568",
            },
            labels={"Customers": "Customers", "Segment": ""},
        )
        style_figure(fig, horizontal=True)
        fig.update_layout(showlegend=False, height=270, bargap=.42)
        fig.update_traces(
            texttemplate="%{text:,.0f}",
            textposition="outside",
            cliponaxis=False,
            hovertemplate="%{y}<br>%{x:,.0f} customers<extra></extra>",
        )
        st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
    st.caption(
        f"Selected k={bundle['segmentation']['selected_k']} by the inertia-elbow/silhouette rule "
        f"(silhouette {bundle['segmentation']['selected_silhouette']:.3f}); "
        f"highest separation was k={bundle['segmentation']['best_silhouette_k']} "
        f"({bundle['segmentation']['best_silhouette']:.3f}). "
        "Revenue uses the dataset's currency units."
    )


def render_recommendations(bundle: dict) -> None:
    render_page_heading(
        "Product affinity",
        "Product recommendations",
        "Find items bought by customers who also purchased a product you choose.",
    )
    catalog = bundle["product_catalog"].copy()
    query = st.text_input(
        "Search the product catalog",
        placeholder="Try WHITE HANGING HEART T-LIGHT HOLDER",
    )

    if not query.strip():
        st.info("Start with a product name. We will match it to the catalog before generating recommendations.")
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
            render_section_heading(
                "Product affinity",
                "Customers also bought",
                "Ranked by overlap in purchase histories; similarity is not a guarantee of preference.",
            )
            for rank, row in enumerate(results.itertuples(index=False), start=1):
                description = escape(str(row.Description))
                stock_code = escape(str(row.StockCode))
                similarity = max(0, min(100, round(float(row.Similarity) * 100)))
                st.markdown(
                    '<div class="recommendation-card">'
                    f'<div class="recommendation-rank">{rank:02}</div>'
                    f'<div><div class="recommendation-title">{description}</div>'
                    f'<div class="recommendation-code">Item code {stock_code}</div></div>'
                    f'<div class="recommendation-score">{similarity}% match</div></div>',
                    unsafe_allow_html=True,
                )


def render_segmentation(bundle: dict) -> None:
    render_page_heading(
        "RFM segmentation",
        "Customer segmentation",
        "Estimate which customer group best fits a shopper's recency, purchase frequency, and spend.",
    )
    with st.container(border=True):
        with st.form("segment_form"):
            c1, c2, c3 = st.columns(3)
            recency = c1.number_input(
                "Recency (days)",
                min_value=0.0,
                value=30.0,
                step=1.0,
                help="Days since the customer's most recent purchase. Lower values mean more recent activity.",
            )
            frequency = c2.number_input(
                "Frequency (invoices)",
                min_value=1.0,
                value=3.0,
                step=1.0,
                help="Number of distinct invoices in the analysis period.",
            )
            monetary = c3.number_input(
                "Monetary (total spend)",
                min_value=0.0,
                value=250.0,
                step=10.0,
                help="Total historical spend in the source dataset's currency units.",
            )
            submitted = st.form_submit_button("Predict customer segment", type="primary")

    if submitted:
        label, cluster = predict_segment(bundle["segmentation"], recency, frequency, monetary)
        description = SEGMENT_DESCRIPTIONS.get(label, "Customers with similar RFM behaviour.")
        center = bundle["segmentation"]["centers"].loc[cluster]
        label_class = {
            "High-Value": "high-value",
            "Regular": "regular",
            "Occasional": "occasional",
            "At-Risk": "at-risk",
        }.get(label, "regular")
        st.markdown(
            f'<div class="segment-result {label_class}">'
            '<div class="result-label">Predicted customer group</div>'
            f'<h3>{escape(label)}</h3><p>{escape(description)}</p></div>',
            unsafe_allow_html=True,
        )
        st.caption(
            "This cluster's average values are "
            f"{center['Recency']:.0f} recency days, {center['Frequency']:.1f} invoices, "
            f"and {center['Monetary']:,.2f} dataset currency units in spend."
        )

    render_section_heading(
        "Model reference",
        "Segment profiles",
        "Average customer behaviour within each group.",
    )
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
    st.sidebar.markdown(
        '<div class="brand"><div class="brand-mark">SS</div><div>'
        '<div class="brand-name">Shopper Spectrum</div>'
        '<div class="brand-meta">RETAIL INTELLIGENCE</div></div></div>',
        unsafe_allow_html=True,
    )
    page = st.sidebar.radio("Explore", ["Overview", "Product recommendations", "Customer segmentation"])
    st.sidebar.markdown(
        '<div class="sidebar-note"><span class="sidebar-dot"></span><div>'
        '<strong>Online Retail dataset</strong>Customer behaviour · product affinity</div></div>',
        unsafe_allow_html=True,
    )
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
