"""
Credit Scoring Prediction Module
Provides functions to make predictions on new loan applications
"""

import pandas as pd
import numpy as np
import pickle
import warnings

warnings.filterwarnings('ignore')

class CreditScorer:
    """Score individual loan applications for creditworthiness"""
    
    def __init__(self, model_path='models/credit_model.pkl'):
        """Load pre-trained model and preprocessor"""
        try:
            with open(model_path, 'rb') as f:
                model_data = pickle.load(f)
                self.model = model_data['model']
                self.feature_names = model_data['feature_names']
                self.preprocessor = model_data['preprocessor']
                self.metrics = model_data['metrics']
            print(f"✓ Model loaded successfully from {model_path}")
        except FileNotFoundError:
            print(f"❌ Model file not found at {model_path}")
            print("   Please train the model first using train_model.py")
            raise
    
    def preprocess_application(self, application_data):
        """Preprocess a single loan application"""
        df = application_data.copy()
        
        # Feature engineering
        if 'person_age' in df.columns:
            age = df['person_age'].values[0]
            if age <= 25:
                df['age_group'] = 0
            elif age <= 35:
                df['age_group'] = 1
            elif age <= 45:
                df['age_group'] = 2
            elif age <= 55:
                df['age_group'] = 3
            else:
                df['age_group'] = 4
        
        if 'person_income' in df.columns and 'loan_amnt' in df.columns:
            df['debt_to_income'] = df['loan_amnt'] / (df['person_income'] + 1)
        
        # Income level - use fixed thresholds for single predictions
        if 'person_income' in df.columns:
            income = df['person_income'].values[0]
            if income <= 35000:
                df['income_level'] = 0
            elif income <= 60000:
                df['income_level'] = 1
            elif income <= 90000:
                df['income_level'] = 2
            else:
                df['income_level'] = 3
        
        if 'person_emp_length' in df.columns:
            emp_len = df['person_emp_length'].values[0]
            # Handle NaN values
            if pd.isna(emp_len):
                df['emp_stability'] = 0
            else:
                df['emp_stability'] = 1 if emp_len >= 5 else 0
        
        if 'cb_person_cred_hist_length' in df.columns:
            df['credit_risk'] = df['cb_person_cred_hist_length']
        
        if 'cb_person_default_on_file' in df.columns:
            default_val = df['cb_person_default_on_file'].values[0]
            df['has_default'] = 1 if default_val == 'Y' else 0
        
        # Loan grade risk mapping
        grade_risk = {'A': 1, 'B': 2, 'C': 3, 'D': 4, 'E': 5, 'F': 6}
        if 'loan_grade' in df.columns:
            df['loan_grade_risk'] = df['loan_grade'].map(grade_risk)
        
        if 'loan_int_rate' in df.columns:
            int_rate = df['loan_int_rate'].values[0]
            # Handle NaN values
            if pd.isna(int_rate):
                df['high_interest'] = 0
            else:
                df['high_interest'] = 1 if int_rate >= 10 else 0
        
        # Encode categorical variables
        label_encoders = self.preprocessor['label_encoders']
        categorical_cols = df.select_dtypes(include=['object']).columns.tolist()
        
        for col in categorical_cols:
            if col in label_encoders:
                try:
                    df[col] = label_encoders[col].transform(df[col])
                except ValueError:
                    print(f"⚠️  Unknown value in {col}, using most common class")
                    df[col] = 0
        
        # Select only required features
        df = df[self.feature_names]
        
        # Convert to numeric (ensure all columns are numeric)
        for col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0)
        
        return df
    
    def predict(self, application_data):
        """Predict default probability for a loan application"""
        X = self.preprocess_application(application_data)
        
        # Get prediction
        default_probability = self.model.predict_proba(X)[0, 1]
        prediction = self.model.predict(X)[0]
        
        return {
            'default_probability': default_probability,
            'prediction': 'Default' if prediction == 1 else 'No Default',
            'risk_score': default_probability,
            'approval': 'REJECT' if default_probability > 0.5 else 'APPROVE'
        }
    
    def predict_batch(self, applications_df):
        """Score multiple applications at once"""
        results = []
        
        for idx, row in applications_df.iterrows():
            result = self.predict(pd.DataFrame([row]))
            result['application_id'] = idx
            results.append(result)
        
        return pd.DataFrame(results)
    
    def get_model_metrics(self):
        """Return model performance metrics"""
        return self.metrics


def score_application(application_dict, model_path='models/credit_model.pkl'):
    """
    Convenience function to score a single application
    
    Args:
        application_dict: Dictionary with application features
        model_path: Path to saved model
    
    Returns:
        Dictionary with prediction results
    """
    scorer = CreditScorer(model_path)
    app_df = pd.DataFrame([application_dict])
    return scorer.predict(app_df)


def main():
    """Example usage"""
    print("\n" + "="*60)
    print("CREDIT SCORING PREDICTION EXAMPLE")
    print("="*60 + "\n")
    
    # Example application
    example_application = {
        'person_age': 28,
        'person_income': 60000,
        'person_home_ownership': 'RENT',
        'person_emp_length': 3.0,
        'loan_intent': 'PERSONAL',
        'loan_grade': 'C',
        'loan_amnt': 25000,
        'loan_int_rate': 12.5,
        'loan_percent_income': 0.42,
        'cb_person_default_on_file': 'N',
        'cb_person_cred_hist_length': 4
    }
    
    print("Application Details:")
    for key, value in example_application.items():
        print(f"  {key}: {value}")
    
    result = score_application(example_application)
    
    print("\n" + "-"*60)
    print("PREDICTION RESULTS:")
    print("-"*60)
    print(f"Default Probability: {result['default_probability']:.2%}")
    print(f"Prediction: {result['prediction']}")
    print(f"Decision: {result['approval']}")
    print(f"Risk Score: {result['risk_score']:.4f}")
    print("-"*60 + "\n")


if __name__ == "__main__":
    main()