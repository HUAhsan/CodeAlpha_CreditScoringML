from src.predict import score_application

# Example: 35-year-old, good income, long employment
application = {
    'person_age': 35,
    'person_income': 85000,
    'person_home_ownership': 'MORTGAGE',
    'person_emp_length': 7.0,
    'loan_intent': 'EDUCATION',
    'loan_grade': 'B',
    'loan_amnt': 40000,
    'loan_int_rate': 9.5,
    'loan_percent_income': 0.47,
    'cb_person_default_on_file': 'N',
    'cb_person_cred_hist_length': 6
}

result = score_application(application)

print("\n" + "="*60)
print("LOAN APPLICATION SCORING RESULT")
print("="*60)
print(f"Default Probability: {result['default_probability']:.2%}")
print(f"Prediction: {result['prediction']}")
print(f"Decision: {result['approval']}")
print(f"Risk Score: {result['risk_score']:.4f}")
print("="*60)