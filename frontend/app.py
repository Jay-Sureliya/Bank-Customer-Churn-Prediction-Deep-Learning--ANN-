import streamlit as st
import requests
import plotly.graph_objects as go

# Configure page
st.set_page_config(page_title="Bank Churn AI Predictor", page_icon="🔮", layout="wide")

# Custom CSS for "Insane UI" (Dark theme with glassmorphism)
custom_css = """
<style>
    /* Main background */
    .stApp {
        background-color: #0e1117;
        background-image: radial-gradient(circle at 15% 50%, rgba(76, 29, 149, 0.15), transparent 25%),
                          radial-gradient(circle at 85% 30%, rgba(14, 165, 233, 0.15), transparent 25%);
        color: #e2e8f0;
    }
    
    /* Input containers */
    .st-emotion-cache-16idsys p {
        font-size: 1.05rem;
        font-weight: 600;
    }
    
    /* Button styling */
    div.stButton > button:first-child {
        background: linear-gradient(90deg, #8b5cf6 0%, #3b82f6 100%);
        color: white;
        border: none;
        border-radius: 8px;
        padding: 0.6rem 2rem;
        font-weight: 700;
        font-size: 1.1rem;
        width: 100%;
        transition: all 0.3s ease;
        box-shadow: 0 4px 15px rgba(139, 92, 246, 0.4);
    }
    div.stButton > button:first-child:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 20px rgba(139, 92, 246, 0.6);
        color: white;
    }
    div.stButton > button:first-child:active {
        color: white;
    }
    div.stButton > button:first-child:focus {
        color: white;
    }
    
    /* Headers */
    h1, h2, h3 {
        background: -webkit-linear-gradient(45deg, #a78bfa, #38bdf8);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-family: 'Inter', sans-serif;
    }
    
    /* Custom container */
    .glass-container {
        background: rgba(30, 41, 59, 0.5);
        backdrop-filter: blur(10px);
        -webkit-backdrop-filter: blur(10px);
        border: 1px solid rgba(255, 255, 255, 0.1);
        border-radius: 15px;
        padding: 2rem;
        margin-bottom: 2rem;
    }
</style>
"""
st.markdown(custom_css, unsafe_allow_html=True)

# Header
st.markdown("<h1 style='text-align: center; font-size: 3.5rem; margin-bottom: 0;'>Predictive AI: Bank Customer Churn</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align: center; color: #94a3b8; font-size: 1.2rem; margin-bottom: 3rem;'>Advanced Deep Learning Model to anticipate customer retention.</p>", unsafe_allow_html=True)

# Layout
col_input, spacer, col_result = st.columns([1.2, 0.1, 1])

with col_input:
    st.markdown("### 🧑‍💼 Customer Profile", unsafe_allow_html=True)
    
    with st.container():
        # Using columns within the input section for better layout
        c1, c2, c3 = st.columns(3)
        with c1:
            credit_score = st.number_input("Credit Score", min_value=300, max_value=850, value=650)
        with c2:
            geography = st.selectbox("Geography", ["France", "Spain", "Germany"])
        with c3:
            gender = st.selectbox("Gender", ["Male", "Female"])
            
        c4, c5, c6 = st.columns(3)
        with c4:
            age = st.number_input("Age", min_value=18, max_value=100, value=35)
        with c5:
            tenure = st.number_input("Tenure (Years)", min_value=0, max_value=20, value=5)
        with c6:
            num_products = st.number_input("Num of Products", min_value=1, max_value=4, value=1)
            
        c7, c8 = st.columns(2)
        with c7:
            balance = st.number_input("Balance ($)", min_value=0.0, value=50000.0, step=1000.0)
        with c8:
            estimated_salary = st.number_input("Estimated Salary ($)", min_value=0.0, value=75000.0, step=1000.0)
            
        c9, c10 = st.columns(2)
        with c9:
            has_cr_card = st.radio("Has Credit Card?", ["Yes", "No"], horizontal=True)
        with c10:
            is_active_member = st.radio("Is Active Member?", ["Yes", "No"], horizontal=True)

    st.markdown("<br>", unsafe_allow_html=True)
    predict_btn = st.button("🔮 Run Prediction Engine")

with col_result:
    st.markdown("### 📊 AI Analysis Result", unsafe_allow_html=True)
    
    if predict_btn:
        has_cr_card_int = 1 if has_cr_card == "Yes" else 0
        is_active_member_int = 1 if is_active_member == "Yes" else 0
        
        payload = {
            "CreditScore": credit_score,
            "Geography": geography,
            "Gender": gender,
            "Age": age,
            "Tenure": tenure,
            "Balance": balance,
            "NumOfProducts": num_products,
            "HasCrCard": has_cr_card_int,
            "IsActiveMember": is_active_member_int,
            "EstimatedSalary": estimated_salary
        }
        
        API_URL = "https://bank-customer-churn-prediction-deep.onrender.com/predict"
        
        with st.spinner("Analyzing neural network patterns..."):
            try:
                response = requests.post(API_URL, json=payload)
                response.raise_for_status()
                result = response.json()
                
                prob = result["churn_probability"]
                will_churn = result["will_churn"]
                
                # Gauge Chart using Plotly
                fig = go.Figure(go.Indicator(
                    mode = "gauge+number",
                    value = prob * 100,
                    domain = {'x': [0, 1], 'y': [0, 1]},
                    title = {'text': "Churn Probability", 'font': {'size': 24, 'color': 'white'}},
                    number = {'suffix': "%", 'font': {'size': 40, 'color': 'white'}},
                    gauge = {
                        'axis': {'range': [0, 100], 'tickwidth': 1, 'tickcolor': "white"},
                        'bar': {'color': "#ef4444" if will_churn else "#22c55e"},
                        'bgcolor': "rgba(0,0,0,0)",
                        'borderwidth': 2,
                        'bordercolor': "gray",
                        'steps': [
                            {'range': [0, 30], 'color': "rgba(34, 197, 94, 0.2)"},
                            {'range': [30, 60], 'color': "rgba(234, 179, 8, 0.2)"},
                            {'range': [60, 100], 'color': "rgba(239, 68, 68, 0.2)"}],
                        'threshold': {
                            'line': {'color': "white", 'width': 4},
                            'thickness': 0.75,
                            'value': 50}
                    }
                ))
                
                fig.update_layout(
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    height=350,
                    margin=dict(l=20, r=20, t=50, b=20)
                )
                
                st.plotly_chart(fig, use_container_width=True)
                
                if will_churn:
                    st.error("⚠️ **High Risk:** The model predicts this customer is likely to churn. Recommend immediate retention strategies.")
                else:
                    st.success("✅ **Low Risk:** The model predicts this customer will stay. Normal engagement recommended.")
                    
            except requests.exceptions.RequestException as e:
                st.error(f"Failed to connect to the backend API. Ensure FastAPI is running on http://127.0.0.1:8000. Error: {e}")
    else:
        st.info("👈 Enter customer details and run the prediction engine to see the AI analysis.")
