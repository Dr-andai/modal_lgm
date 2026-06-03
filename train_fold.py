# Train fold
"""
This script contains the logic of running the training
Set loggings from optuna (they'll appear on the terminal)
Three important steps
- Optuna hyperparamter tuning
- Training
- Testing
"""

import optuna
from .data_utils import split_fold_data
from .models_utils import create_objective, train_fold_model
from .config import N_INNER_FOLDS, N_TRIALS, RANDOM_STATE

optuna.logging.set_verbosity(optuna.logging.WARNING)


def train_single_fold(
    X,
    y,
    train_idx,
    test_idx,
    fold_num,
    _feature_names,
    n_trials=N_TRIALS,
    n_inner_folds=N_INNER_FOLDS,
):
    X_train, X_test, y_train, y_test, _scaler = split_fold_data(
        X, y, train_idx, test_idx
    )

    from sklearn.model_selection import KFold
    inner_cv = KFold(n_splits=n_inner_folds, shuffle=True, random_state=RANDOM_STATE)

    objective_func = create_objective(X_train, y_train, inner_cv)
    study = optuna.create_study(
        direction='minimize',
        sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE),
    )
    study.optimize(objective_func, n_trials=n_trials, show_progress_bar=False)
    
    # Train final model
    best_model = train_fold_model(X_train, y_train, study.best_params)
    
    # Make predictions
    predictions = best_model.predict(X_test)
    
    # Get feature importance
    importance = best_model.feature_importances_
    
    # Package results
    results = {
        'fold': fold_num,
        'best_params': study.best_params,
        'predictions': predictions,
        'test_indices': test_idx,
        'feature_importance': importance,
        'y_test': y_test.values
    }

    return results
