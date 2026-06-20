"""
Configuration settings for Credit Scoring Model
"""

import os

# Project Paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, 'data')
MODELS_DIR = os.path.join(BASE_DIR, 'models')
RESULTS_DIR = os.path.join(BASE_DIR, 'results')
SRC_DIR = os.path.join(BASE_DIR, 'src')

# Create directories if they don't exist
for directory in [DATA_DIR, MODELS_DIR, RESULTS_DIR]:
    os.makedirs(directory, exist_ok=True)

# Model Parameters
MODEL_CONFIG = {
    'algorithm': 'RandomForest',
    'n_estimators': 100,
    'max_depth': 15,
    'min_samples_split': 10,
    'random_state': 42,
    'test_size': 0.2,
    'cv_folds': 5
}

# Feature Configuration
FEATURES = {
    'numerical': [
        'person_age',
        'person_income',
        'person_emp_length',
        'loan_amnt',
        'loan_int_rate',
        'loan_percent_income',
        'cb_person_cred_hist_length',
        'debt_to_income',
        'age_group',
        'income_level',
        'credit_risk'
    ],
    'categorical': [
        'person_home_ownership',
        'loan_intent',
        'loan_grade',
        'cb_person_default_on_file'
    ],
    'engineered': [
        'debt_to_income',
        'emp_stability',
        'has_default',
        'loan_grade_risk',
        'high_interest'
    ]
}

# Target Variable
TARGET = 'loan_status'
TARGET_LABELS = {
    0: 'No Default',
    1: 'Default'
}

# Evaluation Metrics
METRICS = {
    'accuracy': 'Proportion of correct predictions',
    'precision': 'Proportion of positive predictions that are correct',
    'recall': 'Proportion of actual positives correctly identified',
    'f1': 'Harmonic mean of precision and recall',
    'roc_auc': 'Area under ROC curve'
}

# Risk Thresholds
RISK_THRESHOLDS = {
    'low': 0.25,
    'medium': 0.50,
    'high': 0.75
}

# Paths for saving/loading
TRAINED_MODEL_PATH = os.path.join(MODELS_DIR, 'credit_model.pkl')
RESULTS_PATH = RESULTS_DIR

# Logging
LOG_LEVEL = 'INFO'
LOG_FORMAT = '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
