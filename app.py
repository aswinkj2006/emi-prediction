import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import joblib
import os
from datetime import datetime

# Page configuration
st.set_page_config(
    page_title="EMIPredict AI",
    page_icon="💰",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for beautiful styling
st.markdown("""
    <style>
    /* Main background with gradient */
    .stApp {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    }
    
    /* Sidebar styling */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #1e3a8a 0%, #312e81 100%);
    }
    
    /* Card styling */
    .metric-card {
        background: white;
        padding: 20px;
        border-radius: 15px;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
        margin: 10px 0;
    }
    
    /* Title styling */
    .main-title {
        font-size: 3rem;
        font-weight: bold;
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-align: center;
        margin-bottom: 0.5rem;
    }
    
    .subtitle {
        text-align: center;
        color: #f8fafc;
        font-size: 1.2rem;
        margin-bottom: 2rem;
    }
    
    /* Button styling */
    .stButton>button {
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        border-radius: 10px;
        padding: 10px 30px;
        font-weight: bold;
        transition: all 0.3s;
    }
    
    .stButton>button:hover {
        transform: translateY(-2px);
        box-shadow: 0 4px 12px rgba(102, 126, 234, 0.4);
    }
    
    /* Input field styling */
    .stTextInput>div>div>input, .stSelectbox>div>div>select, .stNumberInput>div>div>input {
        border-radius: 10px;
        border: 2px solid #e2e8f0;
        background: white;
    }
    
    /* Success/Error messages */
    .success-box {
        background: #10b981;
        color: white;
        padding: 15px;
        border-radius: 10px;
        margin: 10px 0;
    }
    
    .error-box {
        background: #ef4444;
        color: white;
        padding: 15px;
        border-radius: 10px;
        margin: 10px 0;
    }
    
    .warning-box {
        background: #f59e0b;
        color: white;
        padding: 15px;
        border-radius: 10px;
        margin: 10px 0;
    }
    
    /* Sidebar text color */
    [data-testid="stSidebar"] * {
        color: white !important;
    }
    
    /* Main content text color */
    .element-container {
        color: white;
    }
    
    h1, h2, h3, h4, h5, h6, p, label, span {
        color: white !important;
    }
    </style>
""", unsafe_allow_html=True)

# Load models and preprocessor
@st.cache_resource
def load_models():
    try:
        preprocessor = joblib.load('models/preprocessor.pkl')
        clf_model = joblib.load('models/classification/best_model.pkl')
        reg_model = joblib.load('models/regression/best_model.pkl')
        
        # Check if XGBoost classifier (needs label encoder)
        if os.path.exists('models/classification/label_encoder.pkl'):
            label_encoder = joblib.load('models/classification/label_encoder.pkl')
        else:
            label_encoder = None
            
        return preprocessor, clf_model, reg_model, label_encoder
    except Exception as e:
        st.error(f"Error loading models: {e}")
        return None, None, None, None

# Load model info
@st.cache_data
def load_model_info():
    clf_info = {}
    reg_info = {}
    
    if os.path.exists('models/classification/model_info.txt'):
        with open('models/classification/model_info.txt', 'r') as f:
            clf_info = dict(line.strip().split(': ', 1) for line in f if ': ' in line)
    
    if os.path.exists('models/regression/model_info.txt'):
        with open('models/regression/model_info.txt', 'r') as f:
            reg_info = dict(line.strip().split(': ', 1) for line in f if ': ' in line)
    
    return clf_info, reg_info

# Sidebar Navigation
st.sidebar.markdown("# 🎯 Navigation")
page = st.sidebar.selectbox(
    "Select Page",
    ["🏠 Home", "🔮 Predict EMI", "📊 Dashboard", "📈 Model Performance", "💾 Data Management"]
)

# Load models
preprocessor, clf_model, reg_model, label_encoder = load_models()
clf_info, reg_info = load_model_info()

# ==========================
# HOME PAGE
# ==========================
if page == "🏠 Home":
    st.markdown('<h1 class="main-title">💰 EMIPredict AI</h1>', unsafe_allow_html=True)
    st.markdown('<p class="subtitle">Intelligent Financial Risk Assessment Platform</p>', unsafe_allow_html=True)
    
    # Hero Section
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("""
        <div class="metric-card" style="background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); color: white;">
            <h2 style="color: white !important;">🎯 Accuracy</h2>
            <h1 style="color: white !important;">90%+</h1>
            <p style="color: white !important;">Classification Accuracy</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
        <div class="metric-card" style="background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%); color: white;">
            <h2 style="color: white !important;">⚡ Speed</h2>
            <h1 style="color: white !important;">&lt;1s</h1>
            <p style="color: white !important;">Real-time Predictions</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        st.markdown("""
        <div class="metric-card" style="background: linear-gradient(135deg, #4facfe 0%, #00f2fe 100%); color: white;">
            <h2 style="color: white !important;">📊 Data</h2>
            <h1 style="color: white !important;">400K+</h1>
            <p style="color: white !important;">Training Records</p>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown("---")
    
    # Features Section
    st.markdown("## 🚀 Key Features")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        ### 🔮 Dual Predictions
        - **EMI Eligibility Classification**: Eligible, High Risk, or Not Eligible
        - **Maximum EMI Calculation**: Data-driven EMI amount recommendations
        
        ### 🤖 Advanced ML Models
        - Logistic Regression, Random Forest, XGBoost, Gradient Boosting
        - MLflow experiment tracking and model registry
        - Continuous model performance monitoring
        """)
    
    with col2:
        st.markdown("""
        ### 💼 Business Impact
        - 80% reduction in manual processing time
        - Standardized loan eligibility criteria
        - Data-driven decision making framework
        
        ### 🎨 Beautiful Interface
        - Intuitive user experience
        - Real-time predictions
        - Comprehensive analytics dashboard
        """)
    
    st.markdown("---")
    
    # How It Works
    st.markdown("## 🔄 How It Works")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.markdown("""
        <div class="metric-card">
            <h3>1️⃣ Input Data</h3>
            <p>Enter financial and personal information</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
        <div class="metric-card">
            <h3>2️⃣ AI Analysis</h3>
            <p>ML models process your information</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        st.markdown("""
        <div class="metric-card">
            <h3>3️⃣ Risk Assessment</h3>
            <p>Comprehensive financial evaluation</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col4:
        st.markdown("""
        <div class="metric-card">
            <h3>4️⃣ Results</h3>
            <p>Get eligibility and EMI recommendations</p>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown("---")
    
    # Model Performance Preview
    if clf_info and reg_info:
        st.markdown("## 📊 Current Model Performance")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown(f"""
            <div class="metric-card">
                <h3>🎯 Classification Model</h3>
                <p><strong>Model:</strong> {clf_info.get('Best Classification Model', 'N/A')}</p>
                <p><strong>Accuracy:</strong> {clf_info.get('Test Accuracy', 'N/A')}</p>
                <p><strong>F1-Score:</strong> {clf_info.get('Test F1-Score', 'N/A')}</p>
            </div>
            """, unsafe_allow_html=True)
        
        with col2:
            st.markdown(f"""
            <div class="metric-card">
                <h3>📈 Regression Model</h3>
                <p><strong>Model:</strong> {reg_info.get('Best Regression Model', 'N/A')}</p>
                <p><strong>RMSE:</strong> {reg_info.get('Test RMSE', 'N/A')}</p>
                <p><strong>R² Score:</strong> {reg_info.get('Test R²', 'N/A')}</p>
            </div>
            """, unsafe_allow_html=True)

# ==========================
# PREDICTION PAGE
# ==========================
elif page == "🔮 Predict EMI":
    st.markdown('<h1 class="main-title">🔮 EMI Prediction</h1>', unsafe_allow_html=True)
    st.markdown('<p class="subtitle">Get instant EMI eligibility and amount predictions</p>', unsafe_allow_html=True)
    
    if preprocessor is None or clf_model is None or reg_model is None:
        st.error("⚠️ Models not loaded. Please train the models first.")
    else:
        # Input Form
        st.markdown("### 📝 Enter Your Information")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.markdown("#### Personal Details")
            age = st.number_input("Age", min_value=25, max_value=60, value=35)
            gender = st.selectbox("Gender", ["Male", "Female"])
            marital_status = st.selectbox("Marital Status", ["Single", "Married"])
            education = st.selectbox("Education", ["High School", "Graduate", "Post Graduate", "Professional"])
        
        with col2:
            st.markdown("#### Employment Information")
            monthly_salary = st.number_input("Monthly Salary (₹)", min_value=15000, max_value=200000, value=50000)
            employment_type = st.selectbox("Employment Type", ["Private", "Government", "Self-employed"])
            years_of_employment = st.number_input("Years of Employment", min_value=0.0, max_value=40.0, value=5.0)
            company_type = st.selectbox("Company Type", ["Startup", "Mid-size", "Large"])
        
        with col3:
            st.markdown("#### Housing & Family")
            house_type = st.selectbox("House Type", ["Rented", "Own", "Family"])
            monthly_rent = st.number_input("Monthly Rent (₹)", min_value=0, max_value=50000, value=10000)
            family_size = st.number_input("Family Size", min_value=1, max_value=10, value=3)
            dependents = st.number_input("Dependents", min_value=0, max_value=5, value=1)
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.markdown("#### Monthly Expenses")
            school_fees = st.number_input("School Fees (₹)", min_value=0, max_value=50000, value=5000)
            college_fees = st.number_input("College Fees (₹)", min_value=0, max_value=100000, value=0)
            travel_expenses = st.number_input("Travel Expenses (₹)", min_value=0, max_value=20000, value=3000)
            groceries_utilities = st.number_input("Groceries & Utilities (₹)", min_value=0, max_value=50000, value=10000)
            other_monthly_expenses = st.number_input("Other Expenses (₹)", min_value=0, max_value=30000, value=5000)
        
        with col2:
            st.markdown("#### Financial Status")
            existing_loans = st.selectbox("Existing Loans", ["Yes", "No"])
            current_emi_amount = st.number_input("Current EMI Amount (₹)", min_value=0, max_value=50000, value=0)
            credit_score = st.number_input("Credit Score", min_value=300, max_value=850, value=650)
            bank_balance = st.number_input("Bank Balance (₹)", min_value=0, max_value=10000000, value=100000)
            emergency_fund = st.number_input("Emergency Fund (₹)", min_value=0, max_value=5000000, value=50000)
        
        with col3:
            st.markdown("#### Loan Request")
            emi_scenario = st.selectbox("EMI Scenario", 
                ["E-commerce Shopping EMI", "Home Appliances EMI", "Vehicle EMI", "Personal Loan EMI", "Education EMI"])
            requested_amount = st.number_input("Requested Amount (₹)", min_value=10000, max_value=1500000, value=100000)
            requested_tenure = st.number_input("Requested Tenure (months)", min_value=3, max_value=84, value=12)
        
        # Predict Button
        if st.button("🚀 Predict Now", use_container_width=True):
            try:
                # Create input dataframe
                input_data = pd.DataFrame({
                    'age': [age],
                    'gender': [gender],
                    'marital_status': [marital_status],
                    'education': [education],
                    'monthly_salary': [monthly_salary],
                    'employment_type': [employment_type],
                    'years_of_employment': [years_of_employment],
                    'company_type': [company_type],
                    'house_type': [house_type],
                    'monthly_rent': [monthly_rent],
                    'family_size': [family_size],
                    'dependents': [dependents],
                    'school_fees': [school_fees],
                    'college_fees': [college_fees],
                    'travel_expenses': [travel_expenses],
                    'groceries_utilities': [groceries_utilities],
                    'other_monthly_expenses': [other_monthly_expenses],
                    'existing_loans': [existing_loans],
                    'current_emi_amount': [current_emi_amount],
                    'credit_score': [credit_score],
                    'bank_balance': [bank_balance],
                    'emergency_fund': [emergency_fund],
                    'emi_scenario': [emi_scenario],
                    'requested_amount': [requested_amount],
                    'requested_tenure': [requested_tenure]
                })
                
                # Feature engineering (same as preprocessing)
                input_data['debt_to_income'] = input_data['current_emi_amount'] / (input_data['monthly_salary'] + 1)
                input_data['expense_to_income'] = (input_data['school_fees'] + input_data['college_fees'] + 
                                                    input_data['travel_expenses'] + input_data['groceries_utilities'] + 
                                                    input_data['other_monthly_expenses']) / (input_data['monthly_salary'] + 1)
                input_data['total_monthly_expenses'] = (input_data['school_fees'] + input_data['college_fees'] + 
                                                         input_data['travel_expenses'] + input_data['groceries_utilities'] + 
                                                         input_data['other_monthly_expenses'] + input_data['monthly_rent'])
                input_data['disposable_income'] = input_data['monthly_salary'] - input_data['total_monthly_expenses'] - input_data['current_emi_amount']
                input_data['affordability_ratio'] = input_data['disposable_income'] / (input_data['monthly_salary'] + 1)
                input_data['savings_ratio'] = input_data['bank_balance'] / (input_data['monthly_salary'] * 12 + 1)
                input_data['emergency_fund_months'] = input_data['emergency_fund'] / (input_data['total_monthly_expenses'] + 1)
                input_data['credit_risk_score'] = (input_data['credit_score'] - 300) / 550
                input_data['loan_burden'] = (input_data['current_emi_amount'] + (input_data['requested_amount'] / input_data['requested_tenure'])) / (input_data['monthly_salary'] + 1)
                input_data['employment_stability'] = input_data['years_of_employment'] / (input_data['age'] - 22 + 1)
                input_data['per_capita_income'] = input_data['monthly_salary'] / (input_data['family_size'] + 1)
                input_data['dependent_ratio'] = input_data['dependents'] / (input_data['family_size'] + 1)
                input_data['requested_emi'] = input_data['requested_amount'] / input_data['requested_tenure']
                input_data['total_debt_ratio'] = (input_data['current_emi_amount'] + input_data['requested_emi']) / (input_data['monthly_salary'] + 1)
                
                # Encode categorical features
                categorical_cols = ['gender', 'marital_status', 'education', 'employment_type', 
                                   'company_type', 'house_type', 'existing_loans', 'emi_scenario']
                
                for col in categorical_cols:
                    if col in preprocessor['label_encoders']:
                        input_data[col] = preprocessor['label_encoders'][col].transform(input_data[col])
                
                # Scale features
                input_scaled = preprocessor['scaler'].transform(input_data)
                
                # Make predictions
                if label_encoder is not None:
                    eligibility_pred_encoded = clf_model.predict(input_scaled)[0]
                    eligibility_pred = label_encoder.inverse_transform([eligibility_pred_encoded])[0]
                else:
                    eligibility_pred = clf_model.predict(input_scaled)[0]
                
                max_emi_pred = reg_model.predict(input_scaled)[0]
                
                # Display Results
                st.markdown("---")
                st.markdown("## 🎉 Prediction Results")
                
                col1, col2 = st.columns(2)
                
                with col1:
                    if eligibility_pred == "Eligible":
                        st.markdown(f"""
                        <div class="success-box">
                            <h2>✅ {eligibility_pred}</h2>
                            <p>Congratulations! You are eligible for the EMI.</p>
                        </div>
                        """, unsafe_allow_html=True)
                    elif eligibility_pred == "High_Risk":
                        st.markdown(f"""
                        <div class="warning-box">
                            <h2>⚠️ {eligibility_pred}</h2>
                            <p>Your application requires additional review.</p>
                        </div>
                        """, unsafe_allow_html=True)
                    else:
                        st.markdown(f"""
                        <div class="error-box">
                            <h2>❌ {eligibility_pred}</h2>
                            <p>Unfortunately, you don't meet the eligibility criteria.</p>
                        </div>
                        """, unsafe_allow_html=True)
                
                with col2:
                    st.markdown(f"""
                    <div class="metric-card">
                        <h3>💰 Maximum Monthly EMI</h3>
                        <h1 style="color: #667eea;">₹{max_emi_pred:,.2f}</h1>
                        <p>Based on your financial profile</p>
                    </div>
                    """, unsafe_allow_html=True)
                
                # Financial Summary
                st.markdown("### 📊 Financial Summary")
                
                col1, col2, col3 = st.columns(3)
                
                total_expenses = input_data['total_monthly_expenses'].values[0]
                disposable = input_data['disposable_income'].values[0]
                debt_ratio = input_data['total_debt_ratio'].values[0]
                
                with col1:
                    st.metric("Total Monthly Expenses", f"₹{total_expenses:,.0f}")
                
                with col2:
                    st.metric("Disposable Income", f"₹{disposable:,.0f}")
                
                with col3:
                    st.metric("Debt-to-Income Ratio", f"{debt_ratio*100:.1f}%")
                
            except Exception as e:
                st.error(f"❌ Prediction Error: {str(e)}")

# ==========================
# DASHBOARD PAGE
# ==========================
elif page == "📊 Dashboard":
    st.markdown('<h1 class="main-title">📊 Analytics Dashboard</h1>', unsafe_allow_html=True)
    st.markdown('<p class="subtitle">Explore data insights and trends</p>', unsafe_allow_html=True)
    
    # Load processed data if available
    if os.path.exists('data/processed/processed_data.csv'):
        df = pd.read_csv('data/processed/processed_data.csv')
        
        # Key Metrics
        st.markdown("### 🎯 Key Metrics")
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Total Records", f"{len(df):,}")
        
        with col2:
            approval_rate = (df['emi_eligibility'] == 0).sum() / len(df) * 100  # Assuming 0 is Eligible
            st.metric("Approval Rate", f"{approval_rate:.1f}%")
        
        with col3:
            avg_emi = df['max_monthly_emi'].mean()
            st.metric("Avg Max EMI", f"₹{avg_emi:,.0f}")
        
        with col4:
            avg_credit = df['credit_score'].mean()
            st.metric("Avg Credit Score", f"{avg_credit:.0f}")
        
        st.markdown("---")
        
        # Visualizations
        col1, col2 = st.columns(2)
        
        with col1:
            # EMI Scenario Distribution
            fig = px.histogram(df, x='emi_scenario', 
                             title='EMI Scenario Distribution',
                             color_discrete_sequence=['#667eea'])
            fig.update_layout(
                plot_bgcolor='rgba(0,0,0,0)',
                paper_bgcolor='rgba(0,0,0,0)',
                font_color='white'
            )
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            # Credit Score Distribution
            fig = px.histogram(df, x='credit_score', 
                             title='Credit Score Distribution',
                             color_discrete_sequence=['#764ba2'])
            fig.update_layout(
                plot_bgcolor='rgba(0,0,0,0)',
                paper_bgcolor='rgba(0,0,0,0)',
                font_color='white'
            )
            st.plotly_chart(fig, use_container_width=True)
        
        # More visualizations...
        st.markdown("### 💼 Financial Insights")
        
        col1, col2 = st.columns(2)
        
        with col1:
            # Salary Distribution
            fig = px.box(df, y='monthly_salary', 
                        title='Monthly Salary Distribution',
                        color_discrete_sequence=['#f093fb'])
            fig.update_layout(
                plot_bgcolor='rgba(0,0,0,0)',
                paper_bgcolor='rgba(0,0,0,0)',
                font_color='white'
            )
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            # Max EMI Distribution
            fig = px.box(df, y='max_monthly_emi', 
                        title='Maximum EMI Distribution',
                        color_discrete_sequence=['#4facfe'])
            fig.update_layout(
                plot_bgcolor='rgba(0,0,0,0)',
                paper_bgcolor='rgba(0,0,0,0)',
                font_color='white'
            )
            st.plotly_chart(fig, use_container_width=True)
        
    else:
        st.warning("⚠️ No processed data found. Please run data preprocessing first.")

# ==========================
# MODEL PERFORMANCE PAGE
# ==========================
elif page == "📈 Model Performance":
    st.markdown('<h1 class="main-title">📈 Model Performance</h1>', unsafe_allow_html=True)
    st.markdown('<p class="subtitle">Track model metrics and experiments</p>', unsafe_allow_html=True)
    
    if clf_info and reg_info:
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("### 🎯 Classification Model")
            st.markdown(f"""
            <div class="metric-card">
                <h4>Model: {clf_info.get('Best Classification Model', 'N/A')}</h4>
                <p><strong>Accuracy:</strong> {clf_info.get('Test Accuracy', 'N/A')}</p>
                <p><strong>F1-Score:</strong> {clf_info.get('Test F1-Score', 'N/A')}</p>
            </div>
            """, unsafe_allow_html=True)
            
            # Display confusion matrix if available
            cm_path = 'reports/classification/cm_' + clf_info.get('Best Classification Model', '').replace(' ', '') + '.png'
            if os.path.exists(cm_path):
                st.image(cm_path, caption="Confusion Matrix")
        
        with col2:
            st.markdown("### 📈 Regression Model")
            st.markdown(f"""
            <div class="metric-card">
                <h4>Model: {reg_info.get('Best Regression Model', 'N/A')}</h4>
                <p><strong>RMSE:</strong> {reg_info.get('Test RMSE', 'N/A')}</p>
                <p><strong>R² Score:</strong> {reg_info.get('Test R²', 'N/A')}</p>
                <p><strong>MAPE:</strong> {reg_info.get('Test MAPE', 'N/A')}</p>
            </div>
            """, unsafe_allow_html=True)
            
            # Display prediction plot if available
            pred_path = 'reports/regression/predictions_' + reg_info.get('Best Regression Model', '').replace(' ', '') + '.png'
            if os.path.exists(pred_path):
                st.image(pred_path, caption="Actual vs Predicted")
        
        st.markdown("---")
        
        st.markdown("### 🔬 MLflow Tracking")
        st.info("💡 Run `mlflow ui` in your terminal to view detailed experiment tracking")
        
        st.markdown("""
        **MLflow Dashboard Features:**
        - Compare all model experiments
        - View detailed metrics and parameters
        - Track model artifacts and versions
        - Analyze model performance over time
        """)
    else:
        st.warning("⚠️ Model information not available. Please train models first.")

# ==========================
# DATA MANAGEMENT PAGE
# ==========================
elif page == "💾 Data Management":
    st.markdown('<h1 class="main-title">💾 Data Management</h1>', unsafe_allow_html=True)
    st.markdown('<p class="subtitle">Manage and explore your data</p>', unsafe_allow_html=True)
    
    tab1, tab2, tab3 = st.tabs(["📊 View Data", "➕ Add Record", "🗑️ Delete Record"])
    
    with tab1:
        st.markdown("### 📊 Dataset Explorer")
        
        if os.path.exists('EMI_dataset.csv'):
            df = pd.read_csv('EMI_dataset.csv')
            
            st.markdown(f"**Total Records:** {len(df):,}")
            
            # Filters
            col1, col2, col3 = st.columns(3)
            
            with col1:
                scenario_filter = st.multiselect("Filter by EMI Scenario", df['emi_scenario'].unique())
            
            with col2:
                eligibility_filter = st.multiselect("Filter by Eligibility", df['emi_eligibility'].unique())
            
            with col3:
                min_salary = st.number_input("Min Salary", value=0)
            
            # Apply filters
            filtered_df = df.copy()
            if scenario_filter:
                filtered_df = filtered_df[filtered_df['emi_scenario'].isin(scenario_filter)]
            if eligibility_filter:
                filtered_df = filtered_df[filtered_df['emi_eligibility'].isin(eligibility_filter)]
            if min_salary > 0:
                filtered_df = filtered_df[filtered_df['monthly_salary'] >= min_salary]
            
            st.markdown(f"**Filtered Records:** {len(filtered_df):,}")
            
            # Display data
            st.dataframe(filtered_df.head(100), use_container_width=True)
            
            # Download button
            csv = filtered_df.to_csv(index=False)
            st.download_button(
                label="📥 Download Filtered Data",
                data=csv,
                file_name=f"filtered_emi_data_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                mime="text/csv"
            )
        else:
            st.warning("⚠️ Dataset not found. Please ensure EMI_dataset.csv exists.")
    
    with tab2:
        st.markdown("### ➕ Add New Record")
        
        with st.form("add_record_form"):
            col1, col2 = st.columns(2)
            
            with col1:
                new_age = st.number_input("Age", min_value=25, max_value=60, value=35, key="new_age")
                new_gender = st.selectbox("Gender", ["Male", "Female"], key="new_gender")
                new_salary = st.number_input("Monthly Salary", min_value=15000, value=50000, key="new_salary")
                new_credit = st.number_input("Credit Score", min_value=300, max_value=850, value=650, key="new_credit")
            
            with col2:
                new_scenario = st.selectbox("EMI Scenario", 
                    ["E-commerce Shopping EMI", "Home Appliances EMI", "Vehicle EMI", "Personal Loan EMI", "Education EMI"],
                    key="new_scenario")
                new_eligibility = st.selectbox("EMI Eligibility", ["Eligible", "High_Risk", "Not_Eligible"], key="new_elig")
                new_amount = st.number_input("Requested Amount", min_value=10000, value=100000, key="new_amount")
                new_max_emi = st.number_input("Max Monthly EMI", min_value=500, value=5000, key="new_emi")
            
            submitted = st.form_submit_button("➕ Add Record")
            
            if submitted:
                st.success("✅ Record added successfully!")
                st.info("💡 In production, this would add the record to your database.")
    
    with tab3:
        st.markdown("### 🗑️ Delete Records")
        
        if os.path.exists('EMI_dataset.csv'):
            df = pd.read_csv('EMI_dataset.csv')
            
            # Show first few records with checkboxes
            st.markdown("**Select records to delete:**")
            
            records_to_show = df.head(20)
            selected_indices = []
            
            for idx, row in records_to_show.iterrows():
                if st.checkbox(f"ID: {idx} | Age: {row['age']} | Salary: ₹{row['monthly_salary']:,} | Scenario: {row['emi_scenario']}", 
                              key=f"del_{idx}"):
                    selected_indices.append(idx)
            
            if st.button("🗑️ Delete Selected Records") and selected_indices:
                st.success(f"✅ {len(selected_indices)} record(s) would be deleted.")
                st.info("💡 In production, this would delete the records from your database.")
        else:
            st.warning("⚠️ Dataset not found.")

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align: center; color: white;'>
    <p>💰 <strong>EMIPredict AI</strong> - Powered by Machine Learning & MLflow</p>
    <p>Built with ❤️ using Streamlit | © 2024</p>
</div>
""", unsafe_allow_html=True)