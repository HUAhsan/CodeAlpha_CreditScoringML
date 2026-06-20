"""
Credit Scoring Model Training and Evaluation
Predicts creditworthiness using Random Forest Classifier
"""

import pandas as pd
import numpy as np
import warnings
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report,
    roc_curve, auc
)
import pickle
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime

warnings.filterwarnings('ignore')

class CreditScoringModel:
    """Credit Scoring Model using Random Forest Classifier"""
    
    def __init__(self, random_state=42):
        self.random_state = random_state
        self.model = None
        self.preprocessor = {}
        self.feature_names = None
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.metrics = {}
        
    def load_data(self, filepath):
        """Load dataset from CSV"""
        print(f"\n{'='*60}")
        print("STEP 1: LOADING DATA")
        print(f"{'='*60}")
        df = pd.read_csv(filepath)
        print(f"✓ Dataset loaded: {df.shape[0]} records, {df.shape[1]} features")
        return df
    
    def exploratory_analysis(self, df):
        """Perform exploratory data analysis"""
        print(f"\n{'='*60}")
        print("STEP 2: EXPLORATORY DATA ANALYSIS")
        print(f"{'='*60}")
        
        print("\n📊 Dataset Info:")
        print(df.info())
        
        print("\n📈 Statistical Summary:")
        print(df.describe())
        
        print("\n🎯 Target Variable Distribution:")
        print(df['loan_status'].value_counts())
        print(f"Default Rate: {df['loan_status'].mean():.2%}")
        
        print("\n❌ Missing Values:")
        missing = df.isnull().sum()
        if missing.sum() == 0:
            print("✓ No missing values found")
        else:
            print(missing[missing > 0])
        
        return df
    
    def feature_engineering(self, df):
        """Engineer features from raw data"""
        print(f"\n{'='*60}")
        print("STEP 3: FEATURE ENGINEERING")
        print(f"{'='*60}")
        
        df_processed = df.copy()
        
        # 1. Age-based features
        df_processed['age_group'] = pd.cut(df_processed['person_age'], 
                                           bins=[0, 25, 35, 45, 55, 100],
                                           labels=[0, 1, 2, 3, 4])
        print("✓ Age group feature created")
        
        # 2. Income-based features
        df_processed['income_level'] = pd.qcut(df_processed['person_income'], 
                                               q=4, labels=[0, 1, 2, 3], duplicates='drop')
        print("✓ Income level feature created")
        
        # 3. Debt-to-income ratio feature
        df_processed['debt_to_income'] = df_processed['loan_amnt'] / (df_processed['person_income'] + 1)
        print("✓ Debt-to-income ratio feature created")
        
        # 4. Employment stability score
        df_processed['emp_stability'] = np.where(df_processed['person_emp_length'] >= 5, 1, 0)
        print("✓ Employment stability feature created")
        
        # 5. Credit risk score based on history
        df_processed['credit_risk'] = df_processed['cb_person_cred_hist_length']
        print("✓ Credit history feature normalized")
        
        # 6. Default history flag
        df_processed['has_default'] = (df_processed['cb_person_default_on_file'] == 'Y').astype(int)
        print("✓ Default history feature created")
        
        # 7. Loan grade risk mapping
        grade_risk = {'A': 1, 'B': 2, 'C': 3, 'D': 4, 'E': 5, 'F': 6}
        df_processed['loan_grade_risk'] = df_processed['loan_grade'].map(grade_risk)
        print("✓ Loan grade risk feature created")
        
        # 8. Interest rate category
        df_processed['high_interest'] = (df_processed['loan_int_rate'] >= 
                                        df_processed['loan_int_rate'].median()).astype(int)
        print("✓ High interest rate feature created")
        
        return df_processed
    
    def preprocess_data(self, df):
        """Preprocess and prepare data for modeling"""
        print(f"\n{'='*60}")
        print("STEP 4: DATA PREPROCESSING")
        print(f"{'='*60}")
        
        df_processed = df.copy()
        
        # Separate target variable
        y = df_processed['loan_status']
        X = df_processed.drop('loan_status', axis=1)
        
        # Handle categorical variables
        categorical_cols = X.select_dtypes(include=['object']).columns.tolist()
        print(f"✓ Categorical columns identified: {categorical_cols}")
        
        # Encode categorical variables
        label_encoders = {}
        for col in categorical_cols:
            le = LabelEncoder()
            X[col] = le.fit_transform(X[col])
            label_encoders[col] = le
            print(f"  • {col} encoded: {len(le.classes_)} classes")
        
        self.preprocessor['label_encoders'] = label_encoders
        
        # Convert age_group and income_level to numeric
        numeric_cols = ['age_group', 'income_level']
        for col in numeric_cols:
            if col in X.columns:
                X[col] = X[col].astype(float)
        
        print(f"\n✓ Data preprocessed: {X.shape[0]} samples, {X.shape[1]} features")
        
        self.feature_names = X.columns.tolist()
        
        return X, y
    
    def split_data(self, X, y, test_size=0.2):
        """Split data into train and test sets"""
        print(f"\n{'='*60}")
        print("STEP 5: TRAIN-TEST SPLIT")
        print(f"{'='*60}")
        
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=test_size, random_state=self.random_state, stratify=y
        )
        
        print(f"✓ Training set: {self.X_train.shape[0]} samples ({(1-test_size):.0%})")
        print(f"✓ Test set: {self.X_test.shape[0]} samples ({test_size:.0%})")
        print(f"✓ Class distribution maintained with stratified split")
        
    def train_model(self, n_estimators=100, max_depth=15, min_samples_split=10):
        """Train Random Forest classifier"""
        print(f"\n{'='*60}")
        print("STEP 6: MODEL TRAINING")
        print(f"{'='*60}")
        
        print(f"\n🤖 Random Forest Configuration:")
        print(f"  • n_estimators: {n_estimators}")
        print(f"  • max_depth: {max_depth}")
        print(f"  • min_samples_split: {min_samples_split}")
        
        self.model = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            random_state=self.random_state,
            n_jobs=-1,
            class_weight='balanced'
        )
        
        self.model.fit(self.X_train, self.y_train)
        print("\n✓ Model training completed!")
        
        # Cross-validation
        cv_scores = cross_val_score(self.model, self.X_train, self.y_train, cv=5)
        print(f"\n📊 Cross-validation scores:")
        print(f"  • Mean CV Accuracy: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")
        
    def evaluate_model(self):
        """Evaluate model on test set"""
        print(f"\n{'='*60}")
        print("STEP 7: MODEL EVALUATION")
        print(f"{'='*60}")
        
        # Predictions
        y_pred = self.model.predict(self.X_test)
        y_pred_proba = self.model.predict_proba(self.X_test)[:, 1]
        
        # Calculate metrics
        self.metrics = {
            'accuracy': accuracy_score(self.y_test, y_pred),
            'precision': precision_score(self.y_test, y_pred),
            'recall': recall_score(self.y_test, y_pred),
            'f1': f1_score(self.y_test, y_pred),
            'roc_auc': roc_auc_score(self.y_test, y_pred_proba)
        }
        
        print(f"\n📈 PERFORMANCE METRICS:")
        print(f"  • Accuracy:  {self.metrics['accuracy']:.4f}")
        print(f"  • Precision: {self.metrics['precision']:.4f}")
        print(f"  • Recall:    {self.metrics['recall']:.4f}")
        print(f"  • F1-Score:  {self.metrics['f1']:.4f}")
        print(f"  • ROC-AUC:   {self.metrics['roc_auc']:.4f}")
        
        print(f"\n📊 CONFUSION MATRIX:")
        cm = confusion_matrix(self.y_test, y_pred)
        print(cm)
        print(f"\n  • True Negatives:  {cm[0,0]}")
        print(f"  • False Positives: {cm[0,1]}")
        print(f"  • False Negatives: {cm[1,0]}")
        print(f"  • True Positives:  {cm[1,1]}")
        
        print(f"\n📋 CLASSIFICATION REPORT:")
        print(classification_report(self.y_test, y_pred, 
                                   target_names=['No Default', 'Default']))
        
        return y_pred, y_pred_proba
    
    def feature_importance(self, top_n=15):
        """Display feature importance"""
        print(f"\n{'='*60}")
        print("STEP 8: FEATURE IMPORTANCE ANALYSIS")
        print(f"{'='*60}")
        
        importance_df = pd.DataFrame({
            'feature': self.feature_names,
            'importance': self.model.feature_importances_
        }).sort_values('importance', ascending=False)
        
        print(f"\n🎯 Top {top_n} Most Important Features:")
        for idx, row in importance_df.head(top_n).iterrows():
            bar = '█' * int(row['importance'] * 100)
            print(f"  {idx+1:2d}. {row['feature']:25s} {row['importance']:.4f} {bar}")
        
        return importance_df
    
    def save_model(self, model_path='models/credit_model.pkl'):
        """Save trained model to disk"""
        import os
        os.makedirs(os.path.dirname(model_path), exist_ok=True)
        with open(model_path, 'wb') as f:
            pickle.dump({
                'model': self.model,
                'feature_names': self.feature_names,
                'preprocessor': self.preprocessor,
                'metrics': self.metrics
            }, f)
        print(f"\n✓ Model saved to {model_path}")
    
    def generate_visualizations(self, y_pred_proba, output_dir='results'):
        """Generate evaluation visualizations"""
        import os
        os.makedirs(output_dir, exist_ok=True)
        
        print(f"\n{'='*60}")
        print("STEP 9: GENERATING VISUALIZATIONS")
        print(f"{'='*60}")
        
        # Set style
        sns.set_style("whitegrid")
        plt.rcParams['figure.figsize'] = (12, 5)
        
        # 1. Confusion Matrix
        fig, axes = plt.subplots(2, 2, figsize=(14, 12))
        
        # Confusion Matrix
        cm = confusion_matrix(self.y_test, self.model.predict(self.X_test))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[0, 0], cbar=False)
        axes[0, 0].set_title('Confusion Matrix', fontsize=12, fontweight='bold')
        axes[0, 0].set_ylabel('True Label')
        axes[0, 0].set_xlabel('Predicted Label')
        
        # ROC-AUC Curve
        fpr, tpr, _ = roc_curve(self.y_test, y_pred_proba)
        roc_auc = auc(fpr, tpr)
        axes[0, 1].plot(fpr, tpr, color='darkorange', lw=2, 
                       label=f'ROC curve (AUC = {roc_auc:.3f})')
        axes[0, 1].plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random')
        axes[0, 1].set_xlabel('False Positive Rate')
        axes[0, 1].set_ylabel('True Positive Rate')
        axes[0, 1].set_title('ROC-AUC Curve', fontsize=12, fontweight='bold')
        axes[0, 1].legend(loc="lower right")
        axes[0, 1].grid(True, alpha=0.3)
        
        # Metrics Comparison
        metrics_names = list(self.metrics.keys())
        metrics_values = list(self.metrics.values())
        colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']
        bars = axes[1, 0].bar(metrics_names, metrics_values, color=colors, alpha=0.7, edgecolor='black')
        axes[1, 0].set_ylim([0, 1.1])
        axes[1, 0].set_ylabel('Score')
        axes[1, 0].set_title('Performance Metrics Comparison', fontsize=12, fontweight='bold')
        axes[1, 0].grid(axis='y', alpha=0.3)
        
        # Add value labels on bars
        for bar in bars:
            height = bar.get_height()
            axes[1, 0].text(bar.get_x() + bar.get_width()/2., height,
                           f'{height:.3f}', ha='center', va='bottom', fontsize=9)
        
        # Prediction Distribution
        axes[1, 1].hist(y_pred_proba[self.y_test == 0], bins=50, alpha=0.6, label='No Default', color='green')
        axes[1, 1].hist(y_pred_proba[self.y_test == 1], bins=50, alpha=0.6, label='Default', color='red')
        axes[1, 1].set_xlabel('Predicted Probability')
        axes[1, 1].set_ylabel('Frequency')
        axes[1, 1].set_title('Prediction Probability Distribution', fontsize=12, fontweight='bold')
        axes[1, 1].legend()
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(f'{output_dir}/evaluation_metrics.png', dpi=300, bbox_inches='tight')
        print("✓ Saved: evaluation_metrics.png")
        
        # 2. Feature Importance Plot
        importance_df = self.feature_importance(top_n=15)
        
        fig, ax = plt.subplots(figsize=(10, 8))
        top_features = importance_df.head(15)
        bars = ax.barh(range(len(top_features)), top_features['importance'].values, color='steelblue')
        ax.set_yticks(range(len(top_features)))
        ax.set_yticklabels(top_features['feature'].values)
        ax.set_xlabel('Importance Score')
        ax.set_title('Top 15 Feature Importance in Credit Scoring', fontsize=12, fontweight='bold')
        ax.invert_yaxis()
        ax.grid(axis='x', alpha=0.3)
        
        # Add value labels
        for i, bar in enumerate(bars):
            width = bar.get_width()
            ax.text(width, bar.get_y() + bar.get_height()/2, f' {width:.4f}',
                   ha='left', va='center', fontsize=9)
        
        plt.tight_layout()
        plt.savefig(f'{output_dir}/feature_importance.png', dpi=300, bbox_inches='tight')
        print("✓ Saved: feature_importance.png")
        
        plt.close('all')
        print("✓ All visualizations generated successfully!")
    
    def run_pipeline(self, data_path):
        """Execute complete pipeline"""
        print("\n" + "="*60)
        print("CREDIT SCORING MODEL - COMPLETE PIPELINE")
        print(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print("="*60)
        
        # Load and explore data
        df = self.load_data(data_path)
        self.exploratory_analysis(df)
        
        # Feature engineering
        df = self.feature_engineering(df)
        
        # Preprocessing
        X, y = self.preprocess_data(df)
        
        # Train-test split
        self.split_data(X, y)
        
        # Train model
        self.train_model()
        
        # Evaluate
        y_pred, y_pred_proba = self.evaluate_model()
        
        # Feature importance
        self.feature_importance()
        
        # Save model
        self.save_model()
        
        # Visualizations
        self.generate_visualizations(y_pred_proba)
        
        print("\n" + "="*60)
        print("✅ PIPELINE COMPLETED SUCCESSFULLY!")
        print(f"Finished: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print("="*60)
if __name__ == "__main__":
    model = CreditScoringModel()
    model.run_pipeline(r'C:\Users\Abaid\Downloads\CreditScoringML\CodeAlpha_CreditScoringML\credit_scoring\data\credit_risk_dataset.csv')
