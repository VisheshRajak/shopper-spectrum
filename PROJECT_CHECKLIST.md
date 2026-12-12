# Project requirements checklist

This checklist maps the supplied brief to the project files. The supplied 541,909-row CSV has been inspected, cleaned, analyzed, and used to train the deployment artifact.

| Requirement | Implementation |
| --- | --- |
| Inspect the supplied dataset, columns, data types, missing values, duplicates, and unusual rows | Notebook data profile and cleaning summary; `shopper_spectrum/data.py` validates columns and counts dropped rows. |
| Remove missing customer IDs, cancelled invoices, and nonpositive quantity or price rows | `clean_transactions` in `shopper_spectrum/data.py`. It also removes invalid dates, incomplete product rows, and exact duplicates. |
| EDA by country, product, time, transaction value, customer value, and RFM | Notebook sections 2–3: invoice volume and revenue by country, top products, monthly trends, invoice revenue, customer RFM distributions, and descriptive product price/volume. |
| Select and evaluate customer clusters | `fit_rfm_clusters` in `shopper_spectrum/modeling.py` log-transforms and scales RFM, evaluates KMeans from 2 to 6 with inertia and silhouette, chooses the inertia elbow when its silhouette is at least 75% of the best score, and otherwise chooses the strongest silhouette. |
| Interpret clusters and visualize customer groups | Relative RFM segment labels and profiles in the notebook and app; notebook includes PCA and 3D RFM scatter plots. |
| Save the selected customer model for the app | Notebook save cell and `python scripts/train_models.py` write `artifacts/shopper_spectrum.joblib`, a customer-ID-free inference artifact. |
| Recommend five related items using item-based collaborative filtering | Sparse customer-by-product purchase history, cosine nearest neighbors, and self-item exclusion in `shopper_spectrum/modeling.py`. |
| Streamlit product module: text input, action button, five recommendations | Product recommendations page in `app.py`. |
| Streamlit customer module: three RFM inputs, action button, segment label | Customer segmentation page in `app.py`. |
| Deliver a documented Python notebook and interactive app | `notebooks/shopper_spectrum_analysis.ipynb` and `app.py`. |

## Business use cases

- Targeted marketing and at-risk retention use the RFM segments.
- Personalized product suggestions use item-based similarity.
- Inventory planning can use product unit volumes and monthly/country activity.
- Price and unit-volume associations are explored descriptively. The dataset has no cost, promotion, or experiment fields, so the project does not claim causal price elasticity or recommend specific price changes.

## Full-dataset run status

The supplied CSV is at `data/online_retail.csv` and is excluded from Git. All notebook cells and all three app sections were run against it; the executed notebook contains the real data tables and charts. Synthetic fixtures were used only for interface and edge-case smoke checks, and none of their counts or scores are reported as retail findings.
