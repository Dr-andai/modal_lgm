# config.py
import pandas as pd

# Feature columns to exclude (move here for cleaner code)
EXCLUDED_COLS = [
    'N_MEGA', 'ID', 'ID_original', 'imag_ID', 'otro_ID', 'Dataset', 'Year', 
    'rsEEG', 'rsMEG', 'ODQ_EEG', 'Age', 'Continent', 'subregion_name', 'Country',
    'State', 'City', 'Diagnosis', 'Sex', 'Edu', 'Cognitive_score', 'year_acq',
    'T1', 'ODQ_MRI', 'ID_original.y', 'ID_x', 'ID_original_x', 'imag_ID_x',
    'otro_ID_x', 'Dataset_x', 'rsfMRI_x', 'rsEEG_x', 'rsMEG_x', 'fuentes',
    'ODQ_EEG_x', 'ID_y', 'ID_original_y', 'imag_ID_y', 'otro_ID_y', 'Dataset_y',
    'Site', 'INCOME', 'eyes', 'ODQ_fMRI', 'rsfMRI'
]

# Model hyperparameter space
# You can easily adjust from here
HYPERPARAM_SPACE = {
    'max_depth': (3, 20),
    'learning_rate': (0.001, 0.5, 'log'),
    'n_estimators': (50, 1000),
    'num_leaves': (20, 200),
    'reg_alpha': (0.0, 10.0),
    'reg_lambda': (0.0, 10.0),
    'boosting_type': ['gbdt', 'dart', 'goss'],
    'min_child_samples': (5, 150),
    'min_split_gain': (0.0, 1.0),
    'subsample': (0.5, 1.0),
    'colsample_bytree': (0.5, 1.0),
    'min_child_weight': (0.001, 10.0)
}

# Cross-validation settings
# Try out different values, i.e. play around with the n_trials, say 5 (~44 minutes to run)

N_OUTER_FOLDS = 10
N_INNER_FOLDS = 10
N_TRIALS = 100
RANDOM_STATE = 42

# Modal settings
# Original experiment was set to T4
# Set a higher timeout so that training code is not interrupted
# Play around with max containers on Modal

GPU_TYPE = "A100"  # or "A10G", "T4"
MEMORY = 16384     # MB
TIMEOUT = 43200    # seconds (12 hours)
MAX_CONTAINERS = 5