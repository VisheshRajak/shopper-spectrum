# Deploy to Streamlit Community Cloud

The project is prepared to run as a repository-root Streamlit app. It includes a pinned runtime dependency list, theme configuration, and a pre-trained inference artifact. The source CSV is not required by the hosted app.

## Before deploying

1. Create a GitHub repository for the contents of this `Shopper_Spectrum` folder. Keep this folder as the repository root so `app.py`, `requirements.txt`, `.streamlit/config.toml`, `shopper_spectrum/`, and `artifacts/` are at the top level.
2. Include `artifacts/shopper_spectrum.joblib`. It contains precomputed product recommendations, scaler values, cluster centers, product descriptions, and aggregate charts. It contains no customer IDs, customer-level records, sparse purchase matrix, or raw CSV.
3. Leave `data/online_retail.csv` out of GitHub. `.gitignore` excludes it.
4. Push the project to GitHub.

## Create the app

1. Open [Streamlit Community Cloud](https://share.streamlit.io/) and connect the GitHub account that owns the repository.
2. Choose **Create app**, select the repository and branch, and set the app file to `app.py`.
3. In advanced settings, select Python 3.13 to match the environment used to train and verify the artifact.
4. Deploy. No API keys or other secrets are required.

## Local rebuild

If you change the dataset or model code, download the CSV, install the development requirements, and retrain the artifact before pushing:

```bash
pip install -r requirements-dev.txt
python scripts/download_dataset.py
python scripts/train_models.py
```

The app requires a compatible pre-trained artifact and shows setup guidance if it is missing or outdated. Training dependencies are listed in `requirements-dev.txt`; the hosted app installs only the lighter packages in `requirements.txt`.
