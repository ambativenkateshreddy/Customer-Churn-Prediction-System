import numpy as np
import pandas as pd
import os
import json
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score, confusion_matrix, roc_curve, auc

def load_data(filepath):
    print(f"Loading data from {filepath}...")
    return pd.read_csv(filepath)

def build_preprocessing_pipeline(num_cols, cat_cols):
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), num_cols),
            ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), cat_cols)
        ]
    )
    return preprocessor

def train_and_evaluate():
    # Load dataset
    data_path = "data/customer_churn.csv"
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Dataset not found at {data_path}. Please run generate_data.py first.")
    
    df = load_data(data_path)
    
    # Drop identifier columns
    X = df.drop(columns=["CustomerId", "Surname", "Churn"])
    y = df["Churn"]
    
    # Define column types
    num_cols = ["CreditScore", "Age", "Tenure", "Balance", "NumOfProducts", "EstimatedSalary", "MonthlyCharges", "TotalCharges"]
    cat_cols = ["Geography", "Gender", "Contract", "PaperlessBilling", "PaymentMethod", "TechSupport", "HasCrCard", "IsActiveMember"]
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    # Preprocessor
    preprocessor = build_preprocessing_pipeline(num_cols, cat_cols)
    
    # Models to evaluate
    models = {
        "LogisticRegression": Pipeline(steps=[
            ('preprocessor', preprocessor),
            ('classifier', LogisticRegression(max_iter=1000, random_state=42))
        ]),
        "RandomForest": Pipeline(steps=[
            ('preprocessor', preprocessor),
            ('classifier', RandomForestClassifier(random_state=42))
        ])
    }
    
    # Fit and evaluate base models
    print("\n--- Evaluating Base Models ---")
    results = {}
    for name, pipeline in models.items():
        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        print(f"{name} -> Accuracy: {acc:.4f}, F1-Score: {f1:.4f}")
        results[name] = {"accuracy": acc, "f1_score": f1}
        
    # Hyperparameter tuning for Random Forest to achieve optimal performance
    print("\n--- Hyperparameter Tuning for Random Forest ---")
    param_grid = {
        'classifier__n_estimators': [100, 200, 300],
        'classifier__max_depth': [10, 15, 20, None],
        'classifier__min_samples_split': [2, 5, 10],
        'classifier__min_samples_leaf': [1, 2, 4]
    }
    
    # Use GridSearch with cross-validation
    # We will search over a smaller grid if we want it to run fast, or use RandomizedSearchCV.
    # Let's write a targeted grid or use RandomizedSearchCV for speed and quality.
    # Actually, a smaller grid is fast enough and ensures reproducibility.
    rf_pipeline = models["RandomForest"]
    grid_search = GridSearchCV(
        rf_pipeline, 
        param_grid={
            'classifier__n_estimators': [100, 200],
            'classifier__max_depth': [12, None],
            'classifier__min_samples_split': [5],
            'classifier__min_samples_leaf': [2]
        }, 
        cv=3, 
        scoring='f1', 
        n_jobs=1
    )
    
    print("Fitting GridSearchCV...")
    grid_search.fit(X_train, y_train)
    best_pipeline = grid_search.best_estimator_
    print(f"Best parameters: {grid_search.best_params_}")
    
    # Evaluate optimized Random Forest
    y_pred_tuned = best_pipeline.predict(X_test)
    y_prob_tuned = best_pipeline.predict_proba(X_test)[:, 1]
    
    acc_tuned = accuracy_score(y_test, y_pred_tuned)
    f1_tuned = f1_score(y_test, y_pred_tuned)
    
    print("\n--- Tuned Random Forest Results ---")
    print(f"Accuracy: {acc_tuned:.4f}")
    print(f"F1-Score: {f1_tuned:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred_tuned))
    
    # Generate charts for the UI
    os.makedirs("models", exist_ok=True)
    os.makedirs("static", exist_ok=True)
    
    # Save Confusion Matrix
    cm = confusion_matrix(y_test, y_pred_tuned)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['Stay', 'Churn'], yticklabels=['Stay', 'Churn'])
    plt.title('Confusion Matrix - Random Forest')
    plt.ylabel('Actual')
    plt.xlabel('Predicted')
    plt.tight_layout()
    plt.savefig('static/confusion_matrix.png', dpi=300)
    plt.close()
    
    # Save ROC Curve
    fpr, tpr, _ = roc_curve(y_test, y_prob_tuned)
    roc_auc = auc(fpr, tpr)
    plt.figure(figsize=(6, 5))
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (area = {roc_auc:.2f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic (ROC) Curve')
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig('static/roc_curve.png', dpi=300)
    plt.close()
    
    # Feature Importance extraction
    rf_model = best_pipeline.named_steps['classifier']
    preprocessor_fitted = best_pipeline.named_steps['preprocessor']
    
    # Retrieve categorical column names from one-hot encoder
    ohe_cols = list(preprocessor_fitted.named_transformers_['cat'].get_feature_names_out(cat_cols))
    feature_names = num_cols + ohe_cols
    
    importances = rf_model.feature_importances_
    indices = np.argsort(importances)[::-1]
    
    # Feature importance df
    feat_imp_df = pd.DataFrame({
        'Feature': [feature_names[i] for i in indices],
        'Importance': [importances[i] for i in indices]
    })
    feat_imp_df.to_csv('static/feature_importance.csv', index=False)
    
    # Save Feature Importance Plot
    plt.figure(figsize=(10, 6))
    sns.barplot(x='Importance', y='Feature', data=feat_imp_df.head(15), palette='viridis')
    plt.title('Top 15 Feature Importances (Random Forest)')
    plt.xlabel('Relative Importance')
    plt.tight_layout()
    plt.savefig('static/feature_importance.png', dpi=300)
    plt.close()
    
    # Save preprocessor and model separately or as a full pipeline
    joblib.dump(best_pipeline, 'models/churn_model_pipeline.joblib')
    
    # Save metadata/metrics
    metrics = {
        "model_name": "Tuned Random Forest Classifier",
        "accuracy": acc_tuned,
        "f1_score": f1_tuned,
        "roc_auc": roc_auc,
        "base_rf_accuracy": results["RandomForest"]["accuracy"],
        "base_rf_f1": results["RandomForest"]["f1_score"],
        "logistic_regression_accuracy": results["LogisticRegression"]["accuracy"],
        "logistic_regression_f1": results["LogisticRegression"]["f1_score"]
    }
    
    with open('models/metrics.json', 'w') as f:
        json.dump(metrics, f, indent=4)
        
    print("Model pipeline and evaluation visualizations saved successfully!")

if __name__ == "__main__":
    train_and_evaluate()
