"""Download the project CSV from the Drive link in the supplied brief."""

from pathlib import Path
import sys

import gdown
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "online_retail.csv"
DRIVE_FILE_ID = "1rzRwxm_CJxcRzfoo9Ix37A2JTlMummY-"
EXPECTED_COLUMNS = {
    "InvoiceNo", "StockCode", "Description", "Quantity",
    "InvoiceDate", "UnitPrice", "CustomerID", "Country",
}


def main() -> int:
    DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    downloaded = gdown.download(id=DRIVE_FILE_ID, output=str(DATA_PATH), quiet=False)
    if not downloaded or not DATA_PATH.exists():
        print("Download failed. Check access to the public dataset link and retry.", file=sys.stderr)
        return 1

    try:
        header = pd.read_csv(DATA_PATH, nrows=0, encoding="utf-8-sig")
    except Exception as error:
        DATA_PATH.unlink(missing_ok=True)
        print(f"The downloaded file is not a readable CSV: {error}", file=sys.stderr)
        return 1

    missing = EXPECTED_COLUMNS - set(header.columns.astype(str).str.strip())
    if missing:
        DATA_PATH.unlink(missing_ok=True)
        print("The downloaded CSV has an unexpected schema: " + ", ".join(sorted(missing)), file=sys.stderr)
        return 1

    print(f"Saved {DATA_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
