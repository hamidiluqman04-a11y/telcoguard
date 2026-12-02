"""Build everything the public demo needs, in one go.

1. Export notebooks 02-04 to static HTML pages, code and outputs included,
   so visitors can read how the data was prepared and the models were built
   without re-running (and overwriting) anything on the server. Exporting
   runs each notebook in order, so this step also writes the split, trains
   the models and picks the final one (models/*.joblib, models/*.json).
2. Write the sample CSV files testers can upload into the insights app.

Run from the project root (~2 min on a 12-core laptop):

    python demo/build.py
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import ID_COLUMN, RAW_DATA_PATH, SPLIT_PATH, TARGET_COLUMN  # noqa: E402
from src.data_processing import load_raw_data, load_split  # noqa: E402

NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"
SITE_DIR = PROJECT_ROOT / "demo" / "site"
EXPORT_DIR = SITE_DIR / "notebooks"
SAMPLES_DIR = SITE_DIR / "samples"

# Order matters: 02 writes the split, 03 trains on it, 04 picks the final model.
STATIC_NOTEBOOKS = ["02_data_preprocessing", "03_model_training", "04_model_evaluation"]

SAMPLE_SEED = 7


def run(cmd: list[str]) -> None:
    print("  $", " ".join(str(c) for c in cmd), flush=True)
    subprocess.run(cmd, cwd=PROJECT_ROOT, check=True)


def export_static() -> None:
    EXPORT_DIR.mkdir(parents=True, exist_ok=True)
    for name in STATIC_NOTEBOOKS:
        start = time.perf_counter()
        print(f"[export] {name}", flush=True)
        run([
            sys.executable, "-m", "marimo", "export", "html",
            str(NOTEBOOKS_DIR / f"{name}.py"),
            "-o", str(EXPORT_DIR / f"{name}.html"),
            "--include-code", "--force",
        ])
        print(f"         done in {time.perf_counter() - start:.0f} s", flush=True)


def write_samples() -> None:
    """Sample uploads drawn from the held-out test customers only.

    Test customers were never seen during training, so their scores are an
    honest picture of how the model behaves on new customers.
    """
    print("[samples]", flush=True)
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    raw = load_raw_data(RAW_DATA_PATH)
    split = load_split(SPLIT_PATH)
    test_ids = set(split.loc[split["split"] == "test", ID_COLUMN])
    test = raw[raw[ID_COLUMN].isin(test_ids)].reset_index(drop=True)

    samples: dict[str, object] = {}

    # 1. A typical mix of customers, without the answer column.
    samples["01_mixed_50_customers.csv"] = (
        test.sample(50, random_state=SAMPLE_SEED).drop(columns=[TARGET_COLUMN])
    )

    # 2. Customers with the real outcome included, so testers can compare
    #    predictions against what actually happened.
    samples["02_with_real_outcomes_200_customers.csv"] = test.sample(200, random_state=SAMPLE_SEED + 1)

    # 3. A profile the exploration notebook shows churns a lot: new,
    #    month-to-month, fiber optic, paying by electronic check.
    risky = test[
        (test["Contract"] == "Month-to-month")
        & (test["InternetService"] == "Fiber optic")
        & (test["PaymentMethod"] == "Electronic check")
        & (test["tenure"] <= 12)
    ]
    samples["03_likely_high_risk_30_customers.csv"] = (
        risky.sample(min(30, len(risky)), random_state=SAMPLE_SEED).drop(columns=[TARGET_COLUMN])
    )

    # 4. Deliberately broken, to check that error messages make sense.
    broken = test.sample(10, random_state=SAMPLE_SEED + 2).drop(columns=[TARGET_COLUMN]).reset_index(drop=True)
    broken.loc[3, "Contract"] = "1 year"  # not an allowed value ("One year" is)
    samples["04_with_mistakes_10_customers.csv"] = broken

    for filename, frame in samples.items():
        path = SAMPLES_DIR / filename
        frame.to_csv(path, index=False, lineterminator="\n")
        print(f"  wrote {path.relative_to(PROJECT_ROOT)} ({len(frame)} rows)", flush=True)


def main() -> None:
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    export_static()
    write_samples()
    print("Build complete. Start the demo with:  python -m uvicorn demo.server:app --port 7860")


if __name__ == "__main__":
    main()
