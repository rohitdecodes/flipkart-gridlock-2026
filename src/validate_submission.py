# src/validate_submission.py
import pandas as pd
import numpy as np
import sys, os


def validate_submission(filepath, expected_rows=41778):
    print(f"\n=== VALIDATING: {filepath} ===")
    ok = True

    if not os.path.exists(filepath):
        print(f"  FAIL: file not found: {filepath}")
        return False

    df = pd.read_csv(filepath)

    # Shape
    if df.shape != (expected_rows, 2):
        print(f"  FAIL shape: {df.shape}, expected ({expected_rows}, 2)")
        ok = False
    else:
        print(f"  PASS shape: {df.shape}")

    # Columns
    if list(df.columns) != ["Index", "demand"]:
        print(f"  FAIL columns: {list(df.columns)}, expected ['Index', 'demand']")
        ok = False
    else:
        print(f"  PASS columns: {list(df.columns)}")

    # No nulls
    nulls = df["demand"].isnull().sum()
    if nulls > 0:
        print(f"  FAIL: {nulls} null predictions")
        ok = False
    else:
        print(f"  PASS: no null predictions")

    # Index range
    if df["Index"].min() != 0 or df["Index"].max() != expected_rows - 1:
        print(
            f"  FAIL Index range: {df['Index'].min()}–{df['Index'].max()}, expected 0–{expected_rows - 1}"
        )
        ok = False
    else:
        print(f"  PASS Index range: 0–{df['Index'].max()}")

    # Index uniqueness
    if df["Index"].nunique() != expected_rows:
        print(f"  FAIL: duplicate Index values")
        ok = False
    else:
        print(f"  PASS: all Index values unique")

    # Demand range (warn if outside [0,1] but don't fail — competition may accept)
    out_of_range = ((df["demand"] < 0) | (df["demand"] > 1)).sum()
    if out_of_range > 0:
        print(f"  WARN: {out_of_range} predictions outside [0,1]")
    else:
        print(f"  PASS: all predictions in [0,1]")

    # Stats
    print(
        f"  Demand stats: mean={df['demand'].mean():.4f}, std={df['demand'].std():.4f}, "
        f"min={df['demand'].min():.4f}, max={df['demand'].max():.4f}"
    )

    if ok:
        print(f"  RESULT: VALID")
    else:
        print(f"  RESULT: INVALID")
    return ok


if __name__ == "__main__":
    files = [
        "submissions/sub_v1_dummy.csv",
        "submissions/sub_v2_roadtype_mean.csv",
        "submissions/sub_v3_lgbm_basic.csv",
        "submissions/sub_v4_lgbm_cv.csv",
    ]
    all_ok = True
    for f in files:
        result = validate_submission(f)
        all_ok = all_ok and result

    print("\n" + "=" * 40)
    if all_ok:
        print("ALL SUBMISSIONS VALID")
        sys.exit(0)
    else:
        print("SOME SUBMISSIONS INVALID — fix before uploading")
        sys.exit(1)
