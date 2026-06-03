# modal_lgm

A LightGBM brain-age prediction pipeline that runs outer-fold training jobs in parallel on Modal. Each fold is dispatched as a separate remote task, tuned with Optuna, and saved as a result artifact. Aggregation and feature-importance analysis run afterward as separate steps.

The target variable is `Age`. The derived output is `BAG = Prediction - Age`.

## Requirements

A Modal account (free tier works). Install dependencies:

```
pip install -r requirements.txt
modal setup
```

## Usage

Run the full pipeline:

```
modal run modal_lgm/main.py
```

Override defaults at the command line:

```
modal run modal_lgm/main.py --n-trials 5 --n-outer-folds 10 --n-inner-folds 10
```

After training completes, generate the feature importance CSV and plot from the saved fold pickles:

```
python -m modal_lgm.feature_importance --results-dir prediction_results --top-n 30
```

## Configuration

All tunable settings are in `config.py`: GPU type, memory, timeout, cross-validation splits, Optuna trial count, and the hyperparameter search space.

## Outputs

Results are written to a Modal volume and to `prediction_results/` locally:

- `fold_*_results.pkl` - per-fold predictions, metrics, and feature importance
- `predictions.csv` - aggregate predictions with BAG column
- `summary_metrics.pkl` - RMSE, MAE, R2 across all folds
- `predictions_plot.png` - scatter of predicted vs actual age
- `feature_importance.csv` and `feature_importance_top30.png` - from the post-training step

