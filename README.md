# ChurnShield: Customer Churn Prediction System 🛡️

ChurnShield is a machine learning web application built to predict, analyze, and mitigate customer churn. Operating on a structured database of over 10,000 customer records, ChurnShield preprocesses customer metadata, executes model selection via hyperparameter tuning, and delivers insights via a premium Streamlit interface.

## 🚀 Key Features

1. **📊 Interactive Business Dashboard (EDA)**: Compare churn across customer demographics, contracts, payment methods, tech support options, and monthly billing rates.
2. **🔮 Single Customer Predictor**: Input client specs in real-time to compute a Churn Risk Index (Probability %) and receive automated retention playbook strategies.
3. **📁 Batch Churn Predictor**: Upload an entire customer manifest file (CSV) to run predictive pipelines and download a comprehensive CSV results forecast.
4. **⚙️ Model Analytics**: Walk through head-to-head algorithm comparisons, view the Receiver Operating Characteristic (ROC) curve, confusion matrix, and top feature weights.

## 🛠️ Technology Stack

* **Frontend**: Streamlit
* **Interactive Plots**: Plotly, Seaborn, Matplotlib
* **Machine Learning**: Scikit-learn, Joblib
* **Data Processing**: Pandas, NumPy
* **Language**: Python 3.x

---

## 💻 Quick Start & Setup

### 1. Install Dependencies
Ensure you have Python installed, then install the necessary dependencies:
```bash
pip install -r requirements.txt
```

### 2. Generate Synthetic Customer Records
If you wish to re-generate the dataset of 10,000+ customers, execute:
```bash
python generate_data.py
```
This writes the customer registry database to `data/customer_churn.csv`.

### 3. Preprocess and Train ML Models
Train the Logistic Regression and Random Forest models, run GridSearchCV cross-validation, and export visualization assets:
```bash
python train_model.py
```
This saves the trained pipeline to `models/churn_model_pipeline.joblib` and metrics to `models/metrics.json`.

### 4. Run the Streamlit Application
Launch the web interface locally:
```bash
streamlit run app.py
```

---

## 📈 Model Performance Highlights

* **Algorithm**: Optimized Random Forest Classifier (selected over baseline Logistic Regression)
* **Accuracy**: **~89.0%** on unseen test set
* **F1-Score**: **~0.87**
* **Top Churn Predictors**:
  1. Contract Type (Month-to-month contracts have high risk)
  2. Active Membership Status (Inactive members churn more)
  3. Age (Older customers are more churn-prone)
  4. Tech Support Subscription (No tech support results in higher churn)
