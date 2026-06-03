# model_utils.py
"""
This experiment will be using Light Gradient Boosting, same as the original paper
Optuna will be used for hyperparamter optimisation
We will borrow from the project's notebook and readjust paramteres on subsequent tutotrials
"""

import lightgbm as lgb
import numpy as np
from sklearn.metrics import mean_squared_error
from .config import HYPERPARAM_SPACE, RANDOM_STATE

def create_objective(X_train, y_train, inner_cv):
    """Create Optuna objective function for hyperparameter optimisation"""
    
    def objective(trial):
        # Sample hyperparameters
        params = {
            'max_depth': trial.suggest_int('max_depth', *HYPERPARAM_SPACE['max_depth']),
            'learning_rate': trial.suggest_float(
                'learning_rate',
                HYPERPARAM_SPACE['learning_rate'][0],
                HYPERPARAM_SPACE['learning_rate'][1],
                log=HYPERPARAM_SPACE['learning_rate'][2] == 'log',
            ),
            'n_estimators': trial.suggest_int('n_estimators', *HYPERPARAM_SPACE['n_estimators']),
            'num_leaves': trial.suggest_int('num_leaves', *HYPERPARAM_SPACE['num_leaves']),
            'reg_alpha': trial.suggest_float('reg_alpha', *HYPERPARAM_SPACE['reg_alpha']),
            'reg_lambda': trial.suggest_float('reg_lambda', *HYPERPARAM_SPACE['reg_lambda']),
            'boosting_type': trial.suggest_categorical('boosting_type', HYPERPARAM_SPACE['boosting_type']),
            'min_child_samples': trial.suggest_int('min_child_samples', *HYPERPARAM_SPACE['min_child_samples']),
            'min_split_gain': trial.suggest_float('min_split_gain', *HYPERPARAM_SPACE['min_split_gain']),
            'subsample': trial.suggest_float('subsample', *HYPERPARAM_SPACE['subsample']),
            'colsample_bytree': trial.suggest_float('colsample_bytree', *HYPERPARAM_SPACE['colsample_bytree']),
            'min_child_weight': trial.suggest_float('min_child_weight', *HYPERPARAM_SPACE['min_child_weight']),
            'force_col_wise': True,
            'random_state': RANDOM_STATE,
            'verbose': -1
        }
        
        cv_scores = []
        
        # Inner cross-validation
        for train_inner_idx, val_idx in inner_cv.split(X_train):
            X_train_inner = X_train.iloc[train_inner_idx]
            X_val = X_train.iloc[val_idx]
            y_train_inner = y_train.iloc[train_inner_idx]
            y_val = y_train.iloc[val_idx]
            
            model = lgb.LGBMRegressor(**params)
            
            # Handle callbacks based on boosting type
            callbacks = []
            if params['boosting_type'] != 'dart':
                callbacks.append(lgb.early_stopping(stopping_rounds=20, verbose=False))
            callbacks.append(lgb.log_evaluation(0))
            
            model.fit(
                X_train_inner, y_train_inner,
                eval_set=[(X_val, y_val)],
                eval_metric='mse',
                callbacks=callbacks
            )
            
            pred_val = model.predict(X_val)
            cv_scores.append(mean_squared_error(y_val, pred_val))
        
        return np.mean(cv_scores)
    
    return objective

"""
Important function to allow our model to train on best parameters
"""
def train_fold_model(X_train, y_train, best_params):
    """Train final model for a fold with best parameters"""
    best_params['force_col_wise'] = True
    best_params['random_state'] = RANDOM_STATE
    best_params['verbose'] = -1
    
    model = lgb.LGBMRegressor(**best_params)
    model.fit(X_train, y_train, callbacks=[lgb.log_evaluation(0)])
    
    return model
