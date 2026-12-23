import pandas as pd
import numpy as np

def inspect_numerical_differences(
    baseline, current, rtol=1e-6, atol=1e-8):
    float_cols = baseline.select_dtypes(include="floating").columns

    abs_diff = (current[float_cols] - baseline[float_cols]).abs()
    rel_diff = abs_diff / baseline[float_cols].abs().replace(0, np.nan)

    within_tolerance = np.isclose(current[float_cols], baseline[float_cols], rtol=rtol, atol=atol, equal_nan=True)

    summary = pd.DataFrame({
        "n_different": (abs_diff > 0).sum(),
        "n_outside_tolerance": (~within_tolerance).sum(axis=0),
        "max_abs_diff": abs_diff.max(),
        "mean_abs_diff": abs_diff.mean(),
        "max_rel_diff_pct": rel_diff.max() * 100})

    summary = summary[summary["n_different"] > 0]

    print("\nNumerical differences:")
    print(summary.to_string())

    print("\nValues outside tolerance:")
    for i, col in enumerate(float_cols):
        failed = ~within_tolerance[:, i]

        if failed.any():
            details = baseline.loc[failed, [c for c in ["fruit_id", "tissue"] if c in baseline.columns]].copy()

            details["baseline"] = baseline.loc[failed, col]
            details["current"] = current.loc[failed, col]
            details["abs_diff"] = abs_diff.loc[failed, col]

            print(f"\n{col}:")
            print(details.to_string())
