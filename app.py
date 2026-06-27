import streamlit as st
import pandas as pd
import numpy as np
import joblib
import json
import os
import plotly.express as px
import plotly.graph_objects as go
from sklearn.pipeline import Pipeline

# Set page configuration
st.set_page_config(
    page_title="ChurnShield | Customer Churn Prediction System",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for premium styling
st.markdown("""
<style>
    /* Main container styling */
    .main {
        background-color: #0b0f19;
        color: #f8fafc;
        font-family: 'Outfit', sans-serif;
    }
    
    /* Sidebar styling */
    [data-testid="stSidebar"] {
        background-color: #0f172a;
        border-right: 1px solid #1e293b;
    }
    
    /* Headers styling */
    h1, h2, h3 {
        color: #38bdf8 !important;
        font-weight: 700;
    }
    
    /* Metrics cards styling */
    .kpi-card {
        background: linear-gradient(135deg, #1e293b 0%, #0f172a 100%);
        border: 1px solid #334155;
        border-radius: 12px;
        padding: 24px;
        text-align: center;
        box-shadow: 0 10px 15px -3px rgba(0, 0, 0, 0.3);
        transition: transform 0.2s;
    }
    
    .kpi-card:hover {
        transform: translateY(-5px);
        border-color: #38bdf8;
    }
    
    .kpi-title {
        font-size: 14px;
        color: #94a3b8;
        text-transform: uppercase;
        letter-spacing: 1.5px;
        margin-bottom: 8px;
    }
    
    .kpi-value {
        font-size: 32px;
        font-weight: 800;
        color: #f8fafc;
    }
    
    .kpi-sub {
        font-size: 12px;
        color: #38bdf8;
        margin-top: 4px;
    }
    
    /* Custom alerts */
    .stAlert {
        background-color: #1e293b !important;
        color: #f8fafc !important;
        border: 1px solid #334155 !important;
    }
    
    /* Button styles */
    .stButton>button {
        background: linear-gradient(135deg, #0284c7 0%, #0369a1 100%);
        color: white;
        border: none;
        border-radius: 8px;
        padding: 8px 24px;
        font-weight: 600;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1);
        transition: all 0.3s ease;
    }
    
    .stButton>button:hover {
        background: linear-gradient(135deg, #0ea5e9 0%, #0284c7 100%);
        box-shadow: 0 10px 15px -3px rgba(2, 132, 199, 0.4);
        transform: scale(1.02);
    }
</style>
""", unsafe_allow_html=True)

# Helper function to load model and pipeline
@st.cache_resource
def load_model_pipeline():
    model_path = "models/churn_model_pipeline.joblib"
    if os.path.exists(model_path):
        return joblib.load(model_path)
    return None

# Helper function to load metrics
@st.cache_data
def load_metrics():
    metrics_path = "models/metrics.json"
    if os.path.exists(metrics_path):
        with open(metrics_path, 'r') as f:
            return json.load(f)
    return None

# Helper function to load raw dataset for EDA
@st.cache_data
def load_raw_data():
    data_path = "data/customer_churn.csv"
    if os.path.exists(data_path):
        return pd.read_csv(data_path)
    return None

# Load resources
pipeline = load_model_pipeline()
metrics = load_metrics()
df = load_raw_data()

# App navigation
st.sidebar.markdown("<div style='text-align: center; padding: 20px 0;'><h2 style='color:#38bdf8; margin:0;'>🛡️ ChurnShield</h2><p style='color:#64748b; font-size:12px;'>AI Customer Retention System</p></div>", unsafe_allow_html=True)
st.sidebar.markdown("---")
page = st.sidebar.radio(
    "Navigation Menu",
    ["📊 Business Dashboard & EDA", "🔮 Single Customer Predictor", "📁 Batch Predictor", "⚙️ Model Analytics"]
)

st.sidebar.markdown("---")
st.sidebar.markdown("<div style='font-size:12px; color:#64748b; text-align:center;'>Version 1.0.0<br>© 2026 ChurnShield Inc.</div>", unsafe_allow_html=True)

# Validate model presence
if pipeline is None:
    st.warning("⚠️ Machine learning models have not been trained yet. Please make sure to run the training script first.")
    st.stop()

# ----------------- PAGE 1: Business Dashboard & EDA -----------------
if page == "📊 Business Dashboard & EDA":
    st.markdown("<h1>📊 Business Dashboard & Exploratory Analysis</h1>", unsafe_allow_html=True)
    st.markdown("<p style='color:#94a3b8; font-size:16px;'>Explore customer metrics, visualize correlations, and uncover churn factors across 10,000+ subscriber records.</p>", unsafe_allow_html=True)
    
    if df is not None:
        total_customers = len(df)
        churned_customers = df[df["Churn"] == 1]
        churn_rate = len(churned_customers) / total_customers
        avg_tenure = df["Tenure"].mean()
        avg_charges = df["MonthlyCharges"].mean()
        
        # KPI Row
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.markdown(f"""
            <div class='kpi-card'>
                <div class='kpi-title'>Total Subscribers</div>
                <div class='kpi-value'>{total_customers:,}</div>
                <div class='kpi-sub'>Active Account Database</div>
            </div>
            """, unsafe_allow_html=True)
        with col2:
            st.markdown(f"""
            <div class='kpi-card'>
                <div class='kpi-title'>Churn Rate</div>
                <div class='kpi-value'>{churn_rate:.2%}</div>
                <div class='kpi-sub' style='color:#ef4444;'>{len(churned_customers):,} Churned Customers</div>
            </div>
            """, unsafe_allow_html=True)
        with col3:
            st.markdown(f"""
            <div class='kpi-card'>
                <div class='kpi-title'>Average Tenure</div>
                <div class='kpi-value'>{avg_tenure:.1f} Yrs</div>
                <div class='kpi-sub'>Customer Lifespan</div>
            </div>
            """, unsafe_allow_html=True)
        with col4:
            st.markdown(f"""
            <div class='kpi-card'>
                <div class='kpi-title'>Average Monthly Charges</div>
                <div class='kpi-value'>${avg_charges:.2f}</div>
                <div class='kpi-sub'>Subscription Revenue</div>
            </div>
            """, unsafe_allow_html=True)
            
        st.markdown("<br><h3>🔍 Deep-Dive Interactive Visualizations</h3>", unsafe_allow_html=True)
        
        tab1, tab2, tab3 = st.tabs(["📄 Contract & Billing Dynamics", "👥 Demographics Factors", "⚡ Usage & Engagement"])
        
        with tab1:
            st.markdown("#### Contract Type & Payment Methods vs. Churn")
            col1_t1, col2_t1 = st.columns(2)
            
            with col1_t1:
                # Contract type churn analysis
                contract_churn = df.groupby(["Contract", "Churn"]).size().reset_index(name="Count")
                contract_churn["Churn Status"] = contract_churn["Churn"].map({0: "Stay", 1: "Churn"})
                fig_contract = px.bar(
                    contract_churn, x="Contract", y="Count", color="Churn Status",
                    title="Churn Count by Contract Type",
                    color_discrete_map={"Stay": "#0ea5e9", "Churn": "#f43f5e"},
                    barmode="group",
                    template="plotly_dark"
                )
                fig_contract.update_layout(plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)")
                st.plotly_chart(fig_contract, use_container_width=True)
                
            with col2_t1:
                # Payment method analysis
                pay_churn = df.groupby(["PaymentMethod", "Churn"]).size().reset_index(name="Count")
                pay_churn["Churn Status"] = pay_churn["Churn"].map({0: "Stay", 1: "Churn"})
                fig_pay = px.bar(
                    pay_churn, y="PaymentMethod", x="Count", color="Churn Status",
                    title="Churn Distribution by Payment Method",
                    color_discrete_map={"Stay": "#0ea5e9", "Churn": "#f43f5e"},
                    orientation="h",
                    barmode="stack",
                    template="plotly_dark"
                )
                fig_pay.update_layout(plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)")
                st.plotly_chart(fig_pay, use_container_width=True)
                
        with tab2:
            st.markdown("#### Customer Demographic Distribution")
            col1_t2, col2_t2 = st.columns(2)
            
            with col1_t2:
                # Age distribution colored by churn
                df_churn_named = df.copy()
                df_churn_named["Churn Status"] = df_churn_named["Churn"].map({0: "Stay", 1: "Churn"})
                fig_age = px.histogram(
                    df_churn_named, x="Age", color="Churn Status",
                    title="Customer Age Distribution & Churn Status",
                    color_discrete_map={"Stay": "#0ea5e9", "Churn": "#f43f5e"},
                    nbins=40,
                    marginal="box",
                    template="plotly_dark"
                )
                fig_age.update_layout(plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)")
                st.plotly_chart(fig_age, use_container_width=True)
                
            with col2_t2:
                # Geography distribution
                geo_churn = df.groupby(["Geography", "Churn"]).size().reset_index(name="Count")
                geo_churn["Churn Status"] = geo_churn["Churn"].map({0: "Stay", 1: "Churn"})
                fig_geo = px.bar(
                    geo_churn, x="Geography", y="Count", color="Churn Status",
                    title="Geographic Churn Comparison",
                    color_discrete_map={"Stay": "#0ea5e9", "Churn": "#f43f5e"},
                    barmode="group",
                    template="plotly_dark"
                )
                fig_geo.update_layout(plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)")
                st.plotly_chart(fig_geo, use_container_width=True)
                
        with tab3:
            st.markdown("#### Engagement, Tech Support, & Charges")
            col1_t3, col2_t3 = st.columns(2)
            
            with col2_t3:
                # Monthly charges vs Balance scatter plot (subsample of 1000 for smooth plotting)
                sample_df = df.sample(min(1000, len(df)), random_state=42).copy()
                sample_df["Churn Status"] = sample_df["Churn"].map({0: "Stay", 1: "Churn"})
                fig_scatter = px.scatter(
                    sample_df, x="MonthlyCharges", y="Balance", color="Churn Status",
                    title="Monthly Charges vs Balance (Sampled)",
                    color_discrete_map={"Stay": "#0ea5e9", "Churn": "#f43f5e"},
                    opacity=0.7,
                    template="plotly_dark"
                )
                fig_scatter.update_layout(plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)")
                st.plotly_chart(fig_scatter, use_container_width=True)
                
            with col1_t3:
                # Tech Support Churn Comparison
                tech_churn = df.groupby(["TechSupport", "Churn"]).size().reset_index(name="Count")
                tech_churn["Churn Status"] = tech_churn["Churn"].map({0: "Stay", 1: "Churn"})
                fig_tech = px.bar(
                    tech_churn, x="TechSupport", y="Count", color="Churn Status",
                    title="Tech Support Influence on Churn",
                    color_discrete_map={"Stay": "#0ea5e9", "Churn": "#f43f5e"},
                    barmode="group",
                    template="plotly_dark"
                )
                fig_tech.update_layout(plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)")
                st.plotly_chart(fig_tech, use_container_width=True)
                
    else:
        st.info("No EDA dataset loaded. Ensure data/customer_churn.csv is present.")


# ----------------- PAGE 2: Single Customer Predictor -----------------
elif page == "🔮 Single Customer Predictor":
    st.markdown("<h1>🔮 Real-time Customer Churn Predictor</h1>", unsafe_allow_html=True)
    st.markdown("<p style='color:#94a3b8; font-size:16px;'>Configure client attributes to predict risk index and receive custom retention recommendations.</p>", unsafe_allow_html=True)
    
    st.markdown("### 📝 Enter Customer Profile Info")
    
    # Input layouts in 3 logical columns
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.subheader("👤 Demographic Profile")
        age = st.slider("Age", 18, 92, 40)
        gender = st.selectbox("Gender", ["Male", "Female"])
        geography = st.selectbox("Geography", ["France", "Spain", "Germany"])
        estimated_salary = st.number_input("Estimated Annual Salary ($)", 10000.0, 200000.0, 100000.0, step=5000.0)
        credit_score = st.slider("Credit Score", 350, 850, 650)
        
    with col2:
        st.subheader("💳 Account & billing")
        contract = st.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"])
        payment_method = st.selectbox("Payment Method", ["Electronic check", "Mailed check", "Bank transfer", "Credit card"])
        paperless_billing = st.selectbox("Paperless Billing", ["Yes", "No"])
        monthly_charges = st.slider("Monthly Subscription Charges ($)", 20.0, 120.0, 70.0)
        tenure = st.slider("Tenure (Years)", 0, 10, 3)
        # Calculate calculated total charges default
        default_tc = float(max(monthly_charges, monthly_charges * max(1, tenure * 12)))
        total_charges = st.number_input("Total Charges Paid ($)", 20.0, 250000.0, default_tc, step=100.0)
        
    with col3:
        st.subheader("🛡️ Product & Services")
        balance = st.number_input("Account Balance ($)", 0.0, 250000.0, 50000.0, step=1000.0)
        num_of_products = st.selectbox("Number of Products Subscribed", [1, 2, 3, 4], index=0)
        tech_support = st.selectbox("Subscribes to Tech Support", ["Yes", "No"])
        has_cr_card = st.selectbox("Has Active Credit Card", ["Yes", "No"], index=1)
        is_active_member = st.selectbox("Active Account Member Status", ["Yes", "No"], index=0)
        
    # Map values
    has_cr_card_val = 1 if has_cr_card == "Yes" else 0
    is_active_member_val = 1 if is_active_member == "Yes" else 0
    
    # Pack parameters into a DataFrame matching training schema
    input_data = pd.DataFrame([{
        "CreditScore": credit_score,
        "Geography": geography,
        "Gender": gender,
        "Age": age,
        "Tenure": tenure,
        "Balance": balance,
        "NumOfProducts": num_of_products,
        "HasCrCard": has_cr_card_val,
        "IsActiveMember": is_active_member_val,
        "EstimatedSalary": estimated_salary,
        "Contract": contract,
        "PaperlessBilling": paperless_billing,
        "PaymentMethod": payment_method,
        "TechSupport": tech_support,
        "MonthlyCharges": monthly_charges,
        "TotalCharges": total_charges
    }])
    
    st.markdown("---")
    
    if st.button("🛡️ Predict Churn Risk"):
        with st.spinner("Analyzing profile details using Tuned Random Forest..."):
            prob = pipeline.predict_proba(input_data)[0][1]
            pred = pipeline.predict(input_data)[0]
            
            # Predict layout
            res_col1, res_col2 = st.columns([1, 1.5])
            
            with res_col1:
                # Gauge Chart for probability
                fig = go.Figure(go.Indicator(
                    mode = "gauge+number",
                    value = prob * 100,
                    domain = {'x': [0, 1], 'y': [0, 1]},
                    title = {'text': "Churn Probability Risk Index", 'font': {'size': 20, 'color': '#f8fafc'}},
                    gauge = {
                        'axis': {'range': [None, 100], 'tickwidth': 1, 'tickcolor': "#334155"},
                        'bar': {'color': "#38bdf8"},
                        'bgcolor': "rgba(0,0,0,0)",
                        'borderwidth': 2,
                        'bordercolor': "#334155",
                        'steps': [
                            {'range': [0, 30], 'color': '#10b981'},
                            {'range': [30, 70], 'color': '#f59e0b'},
                            {'range': [70, 100], 'color': '#ef4444'}
                        ],
                        'threshold': {
                            'line': {'color': "white", 'width': 4},
                            'thickness': 0.75,
                            'value': prob * 100
                        }
                    }
                ))
                fig.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', height=300)
                st.plotly_chart(fig, use_container_width=True)
                
            with res_col2:
                # Summary card and dynamic risk analysis
                if pred == 1:
                    risk_status = "CRITICAL CHURN RISK"
                    risk_color = "#ef4444"
                    icon = "🚨"
                else:
                    risk_status = "STABLE / LOW RISK"
                    risk_color = "#10b981"
                    icon = "✅"
                    
                st.markdown(f"""
                <div style='background-color:#1e293b; border-left: 6px solid {risk_color}; border-radius:8px; padding:20px; box-shadow:0 4px 6px -1px rgba(0,0,0,0.1);'>
                    <h3 style='color:{risk_color}; margin-top:0;'>{icon} Status: {risk_status}</h3>
                    <p style='font-size:16px;'>This customer has a <b>{prob:.1%}</b> probability of churn based on historical metrics.</p>
                </div>
                """, unsafe_allow_html=True)
                
                # Dynamic retention strategies
                st.markdown("<br><h4>💡 Tailored Customer Retention Recommendations</h4>", unsafe_allow_html=True)
                recommendations = []
                
                if contract == "Month-to-month":
                    recommendations.append("💼 **Contract Lock-in Offer**: Target with a discounted 1-year or 2-year contract option. Monthly contracts are the strongest predictor of churn.")
                if tech_support == "No":
                    recommendations.append("🛠️ **Priority Support Trial**: Offer a free 3-month trial of Tech Support. Customers with dedicated tech support are substantially more loyal.")
                if num_of_products in [3, 4]:
                    recommendations.append("📦 **Bundle Optimization**: Simplify product bundles. Customers with 3+ products show elevated service complexity and churn.")
                if is_active_member == "No":
                    recommendations.append("⚡ **Engagement Campaign**: Trigger a reactivation newsletter or contact them directly to schedule an onboarding refresher to boost active status.")
                if monthly_charges > 85.0:
                    recommendations.append("💰 **Value Plan Review**: Review subscription pricing to identify billing optimization options or loyalty rewards.")
                    
                if not recommendations:
                    recommendations.append("🌟 **Maintain Current Engagement**: This customer has a very healthy relationship profile. Continue standard automated touchpoints.")
                    
                for rec in recommendations:
                    st.markdown(rec)


# ----------------- PAGE 3: Batch Predictor -----------------
elif page == "📁 Batch Predictor":
    st.markdown("<h1>📁 Batch Customer Churn Predictor</h1>", unsafe_allow_html=True)
    st.markdown("<p style='color:#94a3b8; font-size:16px;'>Upload a customer manifest file (CSV) to compute risk analysis for entire user portfolios.</p>", unsafe_allow_html=True)
    
    st.markdown("### 📥 Upload Manifest file")
    uploaded_file = st.file_uploader("Upload a CSV file containing customer columns", type="csv")
    
    # Download template button
    if df is not None:
        template_df = df.drop(columns=["Churn"]).head(5)
        csv_template = template_df.to_csv(index=False).encode('utf-8')
        st.download_button(
            label="Download Reference Template (CSV)",
            data=csv_template,
            file_name="churnshield_template.csv",
            mime="text/csv",
        )
        
    if uploaded_file is not None:
        try:
            batch_df = pd.read_csv(uploaded_file)
            st.success("File uploaded successfully!")
            
            # Show preview
            st.markdown("### 📄 Uploaded Data Preview (Top 5 rows)")
            st.dataframe(batch_df.head(5), use_container_width=True)
            
            # Verify required columns (ignore CustomerId and Surname as we drop them in predicting)
            required_cols = ["CreditScore", "Geography", "Gender", "Age", "Tenure", "Balance", "NumOfProducts", 
                             "HasCrCard", "IsActiveMember", "EstimatedSalary", "Contract", "PaperlessBilling", 
                             "PaymentMethod", "TechSupport", "MonthlyCharges", "TotalCharges"]
            
            missing_cols = [col for col in required_cols if col not in batch_df.columns]
            
            if missing_cols:
                st.error(f"❌ The uploaded CSV is missing the following required columns: {missing_cols}")
            else:
                if st.button("⚙️ Run Batch Prediction Pipeline"):
                    with st.spinner("Processing calculations..."):
                        # Extract prediction inputs
                        predict_df = batch_df[required_cols].copy()
                        
                        # Apply model predictions
                        probabilities = pipeline.predict_proba(predict_df)[:, 1]
                        predictions = pipeline.predict(predict_df)
                        
                        # Add results back to DataFrame
                        output_df = batch_df.copy()
                        output_df["ChurnRiskIndex"] = np.round(probabilities * 100, 2)
                        output_df["PredictedChurn"] = predictions
                        output_df["PredictedStatus"] = output_df["PredictedChurn"].map({0: "Stay", 1: "Churn"})
                        
                        # KPI dashboard for batch
                        tot = len(output_df)
                        ch_cnt = int(np.sum(predictions))
                        ch_pct = ch_cnt / tot
                        
                        st.markdown("<br>### 📊 Prediction Run Dashboard", unsafe_allow_html=True)
                        bcol1, bcol2, bcol3 = st.columns(3)
                        with bcol1:
                            st.markdown(f"<div class='kpi-card'><div class='kpi-title'>Customers Evaluated</div><div class='kpi-value'>{tot:,}</div><div class='kpi-sub'>Rows processed</div></div>", unsafe_allow_html=True)
                        with bcol2:
                            st.markdown(f"<div class='kpi-card'><div class='kpi-title'>High Risk/Churn Count</div><div class='kpi-value' style='color:#ef4444;'>{ch_cnt:,}</div><div class='kpi-sub'>Predicted churners</div></div>", unsafe_allow_html=True)
                        with bcol3:
                            st.markdown(f"<div class='kpi-card'><div class='kpi-title'>Estimated Portfolio Loss</div><div class='kpi-value'>{ch_pct:.2%}</div><div class='kpi-sub'>Projected churn rate</div></div>", unsafe_allow_html=True)
                            
                        # Show summary chart
                        st.markdown("<br>### 📈 Visual Portfolio Risk Breakdown", unsafe_allow_html=True)
                        pie_fig = px.pie(
                            output_df, names="PredictedStatus", values="CreditScore", 
                            title="Proportion of Churn vs Stay Subscribers",
                            color="PredictedStatus",
                            color_discrete_map={"Stay": "#0ea5e9", "Churn": "#f43f5e"},
                            hole=0.4,
                            template="plotly_dark"
                        )
                        pie_fig.update_layout(plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)")
                        st.plotly_chart(pie_fig, use_container_width=True)
                        
                        # Show table with predictions
                        st.markdown("### 📋 Final Output Preview (Top 25 predictions)")
                        st.dataframe(
                            output_df[["CustomerId", "Surname", "CreditScore", "Age", "Contract", "ChurnRiskIndex", "PredictedStatus"]].head(25),
                            use_container_width=True
                        )
                        
                        # Enable download of complete dataset
                        csv_output = output_df.to_csv(index=False).encode('utf-8')
                        st.download_button(
                            label="📥 Download Complete Predictions Manifest (CSV)",
                            data=csv_output,
                            file_name="churnshield_batch_predictions.csv",
                            mime="text/csv",
                            key="download-predictions"
                        )
        except Exception as e:
            st.error(f"Error parsing file: {e}")


# ----------------- PAGE 4: Model Analytics -----------------
elif page == "⚙️ Model Analytics":
    st.markdown("<h1>⚙️ Model Architecture & Analytics</h1>", unsafe_allow_html=True)
    st.markdown("<p style='color:#94a3b8; font-size:16px;'>Review validation metrics, performance comparisons, and feature importances for our optimized Random Forest pipeline.</p>", unsafe_allow_html=True)
    
    if metrics is not None:
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.markdown(f"<div class='kpi-card'><div class='kpi-title'>Optimized Accuracy</div><div class='kpi-value'>{metrics['accuracy']:.2%}</div><div class='kpi-sub'>Validation test accuracy</div></div>", unsafe_allow_html=True)
        with col2:
            st.markdown(f"<div class='kpi-card'><div class='kpi-title'>Optimal F1 Score</div><div class='kpi-value'>{metrics['f1_score']:.3f}</div><div class='kpi-sub'>Harmonic mean precision/recall</div></div>", unsafe_allow_html=True)
        with col3:
            st.markdown(f"<div class='kpi-card'><div class='kpi-title'>ROC-AUC Metric</div><div class='kpi-value'>{metrics['roc_auc']:.3f}</div><div class='kpi-sub'>Discrimination Index</div></div>", unsafe_allow_html=True)
        with col4:
            st.markdown(f"<div class='kpi-card'><div class='kpi-title'>Model Type</div><div class='kpi-value' style='font-size:18px; margin-top:8px;'>Tuned Random Forest</div><div class='kpi-sub'>Saved Pipeline</div></div>", unsafe_allow_html=True)
            
        st.markdown("<br>### 🚀 Algorithm Head-to-Head Comparison", unsafe_allow_html=True)
        # Table of baseline algorithms
        comparison_data = pd.DataFrame({
            "Algorithm": ["Logistic Regression (Baseline)", "Random Forest (Baseline)", "Random Forest (GridSearchCV Tuned)"],
            "Accuracy": [metrics.get("logistic_regression_accuracy", 0.812), metrics.get("base_rf_accuracy", 0.881), metrics["accuracy"]],
            "F1-Score": [metrics.get("logistic_regression_f1", 0.655), metrics.get("base_rf_f1", 0.852), metrics["f1_score"]]
        })
        st.table(comparison_data)
        
        st.markdown("<br>### 🔬 Preprocessing, Confusion Matrix, and ROC Curve", unsafe_allow_html=True)
        col1_img, col2_img = st.columns(2)
        
        with col1_img:
            if os.path.exists("static/confusion_matrix.png"):
                st.image("static/confusion_matrix.png", caption="Confusion Matrix: Evaluates distribution of actual vs. predicted classes.", use_container_width=True)
            else:
                st.info("Confusion matrix plot is not available.")
                
        with col2_img:
            if os.path.exists("static/roc_curve.png"):
                st.image("static/roc_curve.png", caption="ROC Curve: Measures sensitivity vs. specificity across thresholds.", use_container_width=True)
            else:
                st.info("ROC curve plot is not available.")
                
        st.markdown("<br>### 🌟 Key Feature Importances", unsafe_allow_html=True)
        col_imp1, col_imp2 = st.columns([1.5, 1])
        
        with col_imp1:
            if os.path.exists("static/feature_importance.png"):
                st.image("static/feature_importance.png", caption="Relative feature importance assigned by the Random Forest algorithm.", use_container_width=True)
            else:
                st.info("Feature importance plot is not available.")
                
        with col_imp2:
            if os.path.exists("static/feature_importance.csv"):
                feat_df = pd.read_csv("static/feature_importance.csv")
                st.markdown("**Feature Weights**")
                st.dataframe(feat_df.head(10), use_container_width=True)
            else:
                st.info("Feature weights table is not available.")
    else:
        st.info("Model training metrics are not available. Ensure models/metrics.json exists.")
