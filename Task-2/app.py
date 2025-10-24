import streamlit as st
import pandas as pd
import numpy as np
import os
import warnings
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report, roc_curve, auc
from xgboost import XGBClassifier
import matplotlib.pyplot as plt
import seaborn as sns

warnings.filterwarnings("ignore")

# Load and preprocess data
@st.cache_data
def load_and_preprocess_data():
    # Dynamically find path to the CSV
    file_path = os.path.join(os.path.dirname(__file__), "loan_prediction.csv")
    df = pd.read_csv(file_path)
    
    # Store original data for reference
    df_original = df.copy()
    
    df.drop("Loan_ID", axis=1, inplace=True)
    df['Dependents'] = df['Dependents'].replace('3+', 3).astype(float)
    
    # Fill missing values
    fill_cols = ['Gender', 'Married', 'Dependents', 'Self_Employed', 'Credit_History', 'Loan_Amount_Term']
    for col in fill_cols:
        df[col] = df[col].fillna(df[col].mode()[0])
    df['LoanAmount'] = df['LoanAmount'].fillna(df['LoanAmount'].median())
    
    # Feature engineering
    df['Total_Income'] = df['ApplicantIncome'] + df['CoapplicantIncome']
    df['Log_Income'] = np.log1p(df['Total_Income'])
    df['EMI'] = df['LoanAmount'] / df['Loan_Amount_Term']
    df['Balance_Income'] = df['Total_Income'] - df['EMI'] * 1000
    df['LoanAmount_log'] = np.log1p(df['LoanAmount'])
    df.drop(['ApplicantIncome', 'CoapplicantIncome', 'LoanAmount', 'Total_Income'], axis=1, inplace=True)
    
    # Encode categorical variables
    le_dict = {}
    for col in df.select_dtypes(include='object').columns:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col])
        le_dict[col] = le
    
    return df, le_dict, df_original

df, le_dict, df_original = load_and_preprocess_data()

st.title("💰 Loan Prediction - XGBoost Classifier")
st.markdown("Predict loan approval status using machine learning")

# Prepare data
X = df.drop('Loan_Status', axis=1)
y = df['Loan_Status']

# Scale features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Train model
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, stratify=y, random_state=42
)

@st.cache_resource
def train_model():
    xgb_model = XGBClassifier(
        n_estimators=250,
        max_depth=4,
        learning_rate=0.03,
        subsample=0.9,
        colsample_bytree=0.8,
        gamma=0.1,
        reg_alpha=0.5,
        reg_lambda=1,
        eval_metric="logloss",
        use_label_encoder=False,
        random_state=42
    )
    xgb_model.fit(X_train, y_train, eval_set=[(X_test, y_test)], verbose=False)
    return xgb_model

model = train_model()

# Model Evaluation
y_pred = model.predict(X_test)
y_proba = model.predict_proba(X_test)[:, 1]
accuracy = accuracy_score(y_test, y_pred)
cm = confusion_matrix(y_test, y_pred)

# Display model performance
st.markdown("### 📊 Model Performance")
col1, col2, col3 = st.columns(3)
with col1:
    st.metric("Accuracy", f"{accuracy * 100:.2f}%")
with col2:
    st.metric("True Negatives", int(cm[0, 0]))
with col3:
    st.metric("True Positives", int(cm[1, 1]))

# Tabs for interface
tab1, tab2, tab3 = st.tabs(["🎯 Prediction", "📈 Visualizations", "ℹ️ Info"])

# Tab 1: Prediction Interface
with tab1:
    st.markdown("### 📥 Enter Loan Application Details")
    
    col1, col2 = st.columns(2)
    
    with col1:
        gender = st.selectbox("Gender", ["Male", "Female"])
        married = st.selectbox("Married", ["Yes", "No"])
        dependents = st.number_input("Dependents", min_value=0.0, max_value=3.0, value=0.0)
        education = st.selectbox("Education", ["Graduate", "Not Graduate"])
        self_employed = st.selectbox("Self Employed", ["Yes", "No"])
        
    with col2:
        applicant_income = st.number_input("Applicant Income ($)", min_value=0, value=5000)
        coapplicant_income = st.number_input("Co-applicant Income ($)", min_value=0, value=0)
        loan_amount = st.number_input("Loan Amount (in thousands)", min_value=0, value=100)
        loan_term = st.number_input("Loan Amount Term (months)", min_value=12, max_value=480, value=360)
        credit_history = st.selectbox("Credit History (1=Good, 0=Bad)", [1, 0])
    
    property_area = st.selectbox("Property Area", ["Urban", "Semiurban", "Rural"])
    
    # Prepare input
    if st.button("🔮 Predict Loan Status", use_container_width=True):
        # Create input dataframe
        total_income = applicant_income + coapplicant_income
        log_income = np.log1p(total_income)
        emi = loan_amount / (loan_term / 12)
        balance_income = total_income - emi * 1000
        loanamount_log = np.log1p(loan_amount)
        
        input_data = {
            'Gender': le_dict['Gender'].transform([gender])[0],
            'Married': le_dict['Married'].transform([married])[0],
            'Dependents': dependents,
            'Education': le_dict['Education'].transform([education])[0],
            'Self_Employed': le_dict['Self_Employed'].transform([self_employed])[0],
            'Loan_Amount_Term': loan_term,
            'Credit_History': credit_history,
            'Property_Area': le_dict['Property_Area'].transform([property_area])[0],
            'Log_Income': log_income,
            'EMI': emi,
            'Balance_Income': balance_income,
            'LoanAmount_log': loanamount_log
        }
        
        input_df = pd.DataFrame([input_data])
        input_scaled = scaler.transform(input_df)
        
        prediction = model.predict(input_scaled)[0]
        probability = model.predict_proba(input_scaled)[0]
        
        st.markdown("---")
        st.markdown("### 💡 Prediction Result")
        
        if prediction == 1:
            st.success(f"✅ **LOAN APPROVED**")
            st.metric("Approval Probability", f"{probability[1] * 100:.2f}%")
        else:
            st.error(f"❌ **LOAN REJECTED**")
            st.metric("Rejection Probability", f"{probability[0] * 100:.2f}%")

# Tab 2: Visualizations
with tab2:
    st.markdown("### 📈 Model Visualizations")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("**Confusion Matrix**")
        fig, ax = plt.subplots(figsize=(6, 5))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax)
        ax.set_xlabel("Predicted Label")
        ax.set_ylabel("True Label")
        st.pyplot(fig)
    
    with col2:
        st.markdown("**ROC Curve**")
        fpr, tpr, _ = roc_curve(y_test, y_proba)
        roc_auc = auc(fpr, tpr)
        
        fig, ax = plt.subplots(figsize=(6, 5))
        ax.plot(fpr, tpr, label=f"ROC AUC = {roc_auc:.2f}", color='blue', lw=2)
        ax.plot([0, 1], [0, 1], 'k--', lw=1)
        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate")
        ax.set_title("ROC Curve")
        ax.legend()
        ax.grid(True, alpha=0.3)
        st.pyplot(fig)
    
    st.markdown("**Feature Importance**")
    fig, ax = plt.subplots(figsize=(10, 6))
    feature_importance = pd.DataFrame({
        'feature': X.columns,
        'importance': model.feature_importances_
    }).sort_values('importance', ascending=False)
    
    ax.barh(feature_importance['feature'], feature_importance['importance'], color='steelblue')
    ax.set_xlabel("Importance Score")
    ax.set_title("Feature Importance (by Gain)")
    st.pyplot(fig)

# Tab 3: Information
with tab3:
    st.markdown("### ℹ️ About This Model")
    st.info("""
    **Model Details:**
    - Algorithm: XGBoost Classifier
    - Training Samples: 482
    - Test Samples: 121
    - Features: 12 engineered features
    
    **Features Used:**
    - Gender, Marital Status, Dependents
    - Education, Employment Status
    - Credit History, Property Area
    - Loan Amount, Loan Term
    - Income (Log-transformed)
    - EMI, Balance Income
    
    **Model Performance:**
    - Accuracy: {:.2f}%
    - True Positive Rate: {:.2f}%
    - True Negative Rate: {:.2f}%
    """.format(
        accuracy * 100,
        (cm[1, 1] / (cm[1, 1] + cm[1, 0]) * 100) if (cm[1, 1] + cm[1, 0]) > 0 else 0,
        (cm[0, 0] / (cm[0, 0] + cm[0, 1]) * 100) if (cm[0, 0] + cm[0, 1]) > 0 else 0
    ))
    
    st.markdown("### 📋 Classification Report")
    report = classification_report(y_test, y_pred, output_dict=False)
    st.code(report, language="text")
