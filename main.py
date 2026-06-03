# main.py
"""
To run this script, you need to have set up a modal account: https://modal.com/ (which is free)
Then set up your modal environemnt on the terminal
Set to go
"""

import modal
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parent
DATA_PATH = BASE_DIR / "df.csv"

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from modal_lgm.config import GPU_TYPE, MAX_CONTAINERS, MEMORY, TIMEOUT

## Create a VM for Modal to run on
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "pandas",
        "numpy",
        "lightgbm",
        "optuna",
        "scikit-learn",
        "scipy",
        "matplotlib",
        "tqdm",
    )
    .add_local_python_source("modal_lgm")
)

# This allows you to create your modal app
app = modal.App("prediction_lgbm")
volume = modal.Volume.from_name("prediction_results_a100", environment_name="lgm", create_if_missing=True)

# create the app function 
@app.function(
    image=image,
    gpu=GPU_TYPE,
    memory=MEMORY,
    timeout=TIMEOUT,
    max_containers=MAX_CONTAINERS,
    volumes={"/results": volume}
)
# This function executes the training remotely
def train_fold_remote(fold_num, train_idx, test_idx, X, y, feature_names, n_trials, n_inner_folds):
    import os
    import pickle
    import time
    from modal_lgm.train_fold import train_single_fold

    result_path = f"/results/fold_{fold_num}_results.pkl"
    volume.reload()
    if os.path.exists(result_path):
        print(f"[fold {fold_num}] Already complete, skipping.")
        with open(result_path, "rb") as f:
            return pickle.load(f)

    start = time.time()
    results = train_single_fold(
        X, y, train_idx, test_idx, fold_num, feature_names,
        n_trials=n_trials, n_inner_folds=n_inner_folds,
    )
    results['elapsed_seconds'] = time.time() - start

    with open(result_path, "wb") as f:
        pickle.dump(results, f)
    volume.commit()

    return results

@app.function(
    image=image,
    memory=8192,
    timeout=3600,
    volumes={"/results": volume}
)
# This allows us to capture the results and prepare for ploting
def aggregate_results(n_samples, n_folds=10):
    import pickle
    import numpy as np
    import matplotlib.pyplot as plt
    from modal_lgm.data_utils import load_clean_dataframe
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

    volume.reload()

    all_predictions = []
    all_feature_importances = []
    all_metrics = []

    for fold in range(n_folds):
        with open(f"/results/fold_{fold}_results.pkl", "rb") as f:
            results = pickle.load(f)

        all_predictions.append((results['test_indices'], results['predictions']))
        all_feature_importances.append(results['feature_importance'])
        all_metrics.append({
            'fold': fold,
            'mse': mean_squared_error(results['y_test'], results['predictions']),
            'mae': mean_absolute_error(results['y_test'], results['predictions']),
            'r2': r2_score(results['y_test'], results['predictions']),
        })

    predictions = np.zeros(n_samples)
    n_predictions = np.zeros(n_samples)

    for indices, preds in all_predictions:
        predictions[indices] = preds
        n_predictions[indices] += 1

    final_predictions = np.divide(
        predictions, n_predictions,
        out=np.zeros_like(predictions),
        where=n_predictions > 0,
    )

    df = load_clean_dataframe("/results/df.csv")
    df["Prediction"] = final_predictions
    df["BAG"] = df["Prediction"] - df["Age"]

    summary_metrics = {
        "rmse": float(np.sqrt(mean_squared_error(df["Age"], df["Prediction"]))),
        "mae": float(mean_absolute_error(df["Age"], df["Prediction"])),
        "r2": float(r2_score(df["Age"], df["Prediction"])),
    }

    plt.figure(figsize=(10, 6))
    plt.scatter(df["Age"], df["Prediction"], alpha=0.5)
    plt.plot(
        [df["Age"].min(), df["Age"].max()],
        [df["Age"].min(), df["Age"].max()],
        "r--", lw=2,
    )
    plt.xlabel("Actual Age")
    plt.ylabel("Predicted Age")
    plt.title(f"LightGBM Predictions (R2 = {summary_metrics['r2']:.3f})")
    plt.savefig("/results/predictions_plot.png")
    plt.close()

    df.to_csv("/results/predictions.csv", index=False)
    with open("/results/summary_metrics.pkl", "wb") as f:
        pickle.dump(summary_metrics, f)
    volume.commit()

    return final_predictions, all_feature_importances, all_metrics, summary_metrics

@app.local_entrypoint()
def main(
    n_trials: int = None,
    n_outer_folds: int = None,
    n_inner_folds: int = None,
):
    from modal_lgm.config import N_INNER_FOLDS, N_OUTER_FOLDS, N_TRIALS, RANDOM_STATE
    from modal_lgm.data_utils import load_and_preprocess_data
    from sklearn.model_selection import KFold

    n_trials = n_trials or N_TRIALS
    n_outer_folds = n_outer_folds or N_OUTER_FOLDS
    n_inner_folds = n_inner_folds or N_INNER_FOLDS

    # Upload CSV to volume on first run so remote functions can read it
    # I moved this from the modal.image, that way we don't have to push the data everytime we run the script
    if not any(e.path == "df.csv" for e in volume.listdir("/")):
        print("Uploading df.csv to volume...")
        with volume.batch_upload() as batch:
            batch.put_file(DATA_PATH, "/df.csv")
        print("Upload complete.")

    print("Loading data...")
    X, y, feature_names = load_and_preprocess_data(DATA_PATH)
    print(
        f"Running {n_outer_folds} outer folds, "
        f"{n_inner_folds} inner folds, {n_trials} Optuna trials per outer fold."
    )

    outer_cv = KFold(n_splits=n_outer_folds, shuffle=True, random_state=RANDOM_STATE)

    print("Launching parallel fold training on Modal...")
    fold_tasks = [
        train_fold_remote.spawn(
            fold_num, train_idx, test_idx, X, y, feature_names, n_trials, n_inner_folds,
        )
        for fold_num, (train_idx, test_idx) in enumerate(outer_cv.split(X))
    ]

    fold_results = [task.get() for task in fold_tasks]

    print("\nFold summary:")
    for r in sorted(fold_results, key=lambda x: x['fold']):
        elapsed = r.get('elapsed_seconds', 0)
        print(f"  Fold {r['fold']}: {elapsed/60:.1f} min | best_params: {r['best_params']}")

    print("\nAggregating results...")
    _, _, _, summary_metrics = aggregate_results.remote(len(X), n_folds=n_outer_folds)

    print(f"\n{'='*50}")
    print("FINAL RESULTS")
    print(f"{'='*50}")
    print(f"RMSE: {summary_metrics['rmse']:.3f}")
    print(f"MAE:  {summary_metrics['mae']:.3f}")
    print(f"R2:   {summary_metrics['r2']:.3f}")
    print("\nResults saved to Modal volume!")
