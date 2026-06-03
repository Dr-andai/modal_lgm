import argparse
import os
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from .data_utils import load_and_preprocess_data

DEFAULT_RESULTS_DIR = Path("prediction_results")


def load_fold_importances(results_dir):
    fold_paths = sorted(results_dir.glob("fold_*_results.pkl"))
    if not fold_paths:
        raise FileNotFoundError(f"No fold result pickles found in {results_dir}")

    importances = []
    for path in fold_paths:
        with path.open("rb") as f:
            result = pickle.load(f)
        if "feature_importance" not in result:
            raise KeyError(f"{path} does not contain 'feature_importance'")
        importances.append(np.asarray(result["feature_importance"], dtype=float))

    return fold_paths, np.vstack(importances)


def build_importance_dataframe(results_dir, feature_names):
    fold_paths, importances = load_fold_importances(results_dir)

    if importances.shape[1] != len(feature_names):
        raise ValueError(
            f"Feature count mismatch: pickles have {importances.shape[1]} "
            f"features, data has {len(feature_names)} names."
        )

    df = pd.DataFrame(
        {
            "feature": feature_names,
            "mean_importance": importances.mean(axis=0),
            "std_importance": importances.std(axis=0),
            "min_importance": importances.min(axis=0),
            "max_importance": importances.max(axis=0),
        }
    ).sort_values("mean_importance", ascending=False)

    for fold_index, path in enumerate(fold_paths):
        fold_name = path.stem.replace("_results", "")
        df[fold_name] = importances[fold_index]

    return df, len(fold_paths)


def plot_importance(df, top_n):
    import matplotlib.pyplot as plt

    top_df = df.head(top_n).iloc[::-1]
    fig, ax = plt.subplots(figsize=(10, max(6, 0.28 * len(top_df))))
    ax.barh(top_df["feature"], top_df["mean_importance"], xerr=top_df["std_importance"])
    ax.set_xlabel("Mean LightGBM feature importance")
    fig.tight_layout()
    return fig


def main():
    parser = argparse.ArgumentParser(
        description="Create feature importance CSV and plot from Modal fold result pickles."
    )
    parser.add_argument("--results-dir", default=DEFAULT_RESULTS_DIR, type=Path)
    parser.add_argument("--data-path", default="modal_lgm/df.csv", type=Path)
    parser.add_argument("--top-n", default=30, type=int)
    parser.add_argument("--csv-name", default="feature_importance.csv")
    parser.add_argument("--plot-name", default="feature_importance_top30.png")
    args = parser.parse_args()

    if args.top_n < 1:
        raise ValueError("--top-n must be at least 1")

    cache_dir = args.results_dir / ".matplotlib-cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(cache_dir))
    os.environ.setdefault("XDG_CACHE_HOME", str(cache_dir))
    import matplotlib
    matplotlib.use("Agg")

    _, _, feature_names = load_and_preprocess_data(args.data_path)
    df, n_folds = build_importance_dataframe(args.results_dir, feature_names)
    fig = plot_importance(df, args.top_n)

    args.results_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.results_dir / args.csv_name
    plot_path = args.results_dir / args.plot_name

    df.to_csv(csv_path, index=False)
    fig.savefig(plot_path, dpi=200)

    import matplotlib.pyplot as plt
    plt.close(fig)

    print(f"Loaded {n_folds} fold result files.")
    print(f"Wrote {csv_path}")
    print(f"Wrote {plot_path}")


if __name__ == "__main__":
    main()
