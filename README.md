# Shopper Spectrum

**Live app:** [Open Shopper Spectrum](https://shopper-spectrum-kgujfa6b6ltvj84hprsobg.streamlit.app/)

Shopper Spectrum explores e-commerce transaction data, groups customers using Recency, Frequency, and Monetary (RFM) features, and recommends related products with item-based collaborative filtering.

## Included

- `notebooks/shopper_spectrum_analysis.ipynb`: data cleaning, exploratory analysis, RFM features, cluster evaluation, cluster profiles, and product recommendations.
- `app.py`: Streamlit dashboard with an overview, product recommendations, and customer segmentation.
- `shopper_spectrum/`: reusable data, modelling, and training code shared by the notebook and app.
- `scripts/download_dataset.py`: downloads and validates the CSV from the link in the supplied project brief.
- `scripts/train_models.py`: creates the model artifact used by the app.
- `PROJECT_CHECKLIST.md`: maps each brief requirement to its project implementation.
- `DEPLOYMENT.md`: steps for deploying the app from a clean GitHub repository.

## Dataset

The project uses the `online_retail.csv` file linked in the brief: [Open the shared dataset](https://drive.google.com/file/d/1rzRwxm_CJxcRzfoo9Ix37A2JTlMummY-/view?usp=sharing). The file should contain `InvoiceNo`, `StockCode`, `Description`, `Quantity`, `InvoiceDate`, `UnitPrice`, `CustomerID`, and `Country` columns.

Download the source file with:

```bash
python scripts/download_dataset.py
```

If your network or Google Drive access blocks the download helper, download the CSV from the linked page and save it as `data/online_retail.csv`.

## Run the project

From this folder, create and activate a virtual environment, then install dependencies:

```bash
python -m venv .venv
# Windows PowerShell
.venv\Scripts\Activate.ps1
# macOS or Linux
source .venv/bin/activate
pip install -r requirements-dev.txt
```

Install the project environment, download the data, train the models, and launch the app:

```bash
python scripts/download_dataset.py
python scripts/train_models.py
streamlit run app.py
```

The source CSV stays excluded from version control. Train the model locally before deployment; the small, customer-ID-free inference artifact is included so a hosted app can start without retraining or loading the original transactions. The deployment artifact stores precomputed product neighbors and the cluster values needed for inference, so the hosted app does not need SciPy or scikit-learn.

## Analysis and modelling choices

- Missing customer IDs and product identifiers, cancelled invoices, invalid dates, nonpositive quantities or prices, and exact duplicate rows are removed before modelling.
- Revenue is `Quantity × UnitPrice`. RFM frequency counts distinct invoices; monetary value sums revenue; recency uses the day after the latest transaction as the analysis date.
- The model log-transforms and standardizes RFM features. It evaluates KMeans values from 2 through 6 with inertia and a reproducible silhouette sample. It selects the inertia elbow when its silhouette is at least 75% of the best score; otherwise it selects the highest-silhouette model. This balances four interpretable segments against cluster separation.
- Segment names describe each cluster's relative RFM profile. They are summaries of this dataset, not externally validated customer classes.
- Product recommendations use cosine similarity over a sparse binary product-by-customer purchase matrix. The query item is excluded from results.

## Results on the supplied CSV

Cleaning retained 392,692 transaction lines from 541,909 input rows, covering 4,338 customers and 3,665 products. The selected four-cluster solution follows the inertia elbow; its silhouette is 0.332, while the best separation score is 0.427 at two clusters. The four groups are High-Value (699 customers), At-Risk (1,635), Occasional (826), and Regular (1,178). These are descriptive segments for this dataset, and revenue is shown in the source file's currency units.

## Deliverables

The notebook contains EDA charts, cleaning counts, RFM distributions, elbow and silhouette results, customer-cluster profiles, a PCA cluster view, and example recommendations. The app exposes the trained segmentation and product-similarity results for interactive use.

## Business use cases in the brief

- Targeted campaigns and at-risk retention are supported by the RFM segments and their customer profiles.
- Product personalization is supported by the item-based recommendations.
- Inventory planning is supported by country activity, product unit volumes, and monthly trends.
- The notebook includes descriptive product price and unit-volume exploration. It does not recommend price changes because the dataset lacks cost, promotion, and experiment data needed to estimate price elasticity.
