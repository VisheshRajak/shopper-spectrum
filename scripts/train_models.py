"""Train models from data/online_retail.csv and write the app artifact."""

from pathlib import Path
import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "1")

import joblib

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from shopper_spectrum.pipeline import make_deployment_bundle, train_models  # noqa: E402

DATA_PATH = PROJECT_ROOT / "data" / "online_retail.csv"
ARTIFACT_PATH = PROJECT_ROOT / "artifacts" / "shopper_spectrum.joblib"


def main() -> int:
    if not DATA_PATH.exists():
        print("Dataset not found. Run `python scripts/download_dataset.py` first.", file=sys.stderr)
        return 1
    ARTIFACT_PATH.parent.mkdir(parents=True, exist_ok=True)
    training_bundle = train_models(DATA_PATH)
    bundle = make_deployment_bundle(training_bundle)
    joblib.dump(bundle, ARTIFACT_PATH, compress=3)
    segmentation = training_bundle["segmentation"]
    print(f"Saved {ARTIFACT_PATH}")
    print(f"Rows: {bundle['transactions']:,}   Customers: {bundle['customers']:,}")
    print(
        f"Selected clusters: {segmentation['selected_k']}   "
        f"Silhouette: {segmentation['selected_silhouette']:.3f}   "
        f"Best silhouette: {segmentation['best_silhouette']:.3f} at k={segmentation['best_silhouette_k']}   "
        f"Inertia elbow: k={segmentation['elbow_k']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
