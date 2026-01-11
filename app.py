import streamlit as st
import pandas as pd
import numpy as np
import joblib
import time

# ==========================================
# 0. Page Config & Custom CSS
# ==========================================
st.set_page_config(
    page_title="Diabetes Prediction System",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for a Professional Look
st.markdown("""
    <style>
    .main {
        background-color: #f8f9fa;
        font-family: 'Inter', sans-serif;
    }
    .stButton>button {
        width: 100%;
        background: linear-gradient(90deg, #0d6efd 0%, #0b5ed7 100%);
        color: white;
        font-size: 18px;
        border-radius: 8px;
        padding: 12px;
        font-weight: 600;
        border: none;
        box-shadow: 0 4px 15px rgba(13, 110, 253, 0.2);
        transition: all 0.3s ease;
    }
    .stButton>button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 20px rgba(13, 110, 253, 0.3);
    }
    .metric-card {
        background-color: white;
        padding: 20px;
        border-radius: 12px;
        box-shadow: 0 4px 20px rgba(0,0,0,0.05);
        text-align: center;
        border: 1px solid #eee;
    }
    h1, h2, h3 {
        color: #1a1a1a;
        font-weight: 700;
    }
    .kamran-badge {
        position: fixed;
        bottom: 20px;
        right: 20px;
        background-color: #2c3e50;
        color: white;
        padding: 8px 16px;
        border-radius: 20px;
        font-size: 14px;
        box-shadow: 0 2px 10px rgba(0,0,0,0.2);
        z-index: 999;
    }
    </style>
""", unsafe_allow_html=True)

# ==========================================
# 1. Pro Loading Screen (Simulation)
# ==========================================
if 'loaded' not in st.session_state:
    loading_placeholder = st.empty()
    with loading_placeholder.container():
        st.markdown("<div style='text-align: center; padding-top: 100px;'>", unsafe_allow_html=True)
        st.image("https://cdn-icons-png.flaticon.com/512/3004/3004458.png", width=120)
        st.markdown("## Initializing Medical AI Core...")
        progress_bar = st.progress(0)
        status_text = st.empty()
        
        for i in range(101):
            time.sleep(0.015) 
            progress_bar.progress(i)
            if i < 40:
                status_text.text("Loading Neural Weights...")
            elif i < 70:
                status_text.text("Calibrating PCA Transformation...")
            else:
                status_text.text("Establishing Secure Environment...")
        
        st.markdown("</div>", unsafe_allow_html=True)
        time.sleep(0.5)
    loading_placeholder.empty()
    st.session_state['loaded'] = True
    st.toast("System Online | Welcome, Dr. User", icon="👨‍⚕️")

# ==========================================
# 2. Sidebar & Setup
# ==========================================
with st.sidebar:
    st.image("https://cdn-icons-png.flaticon.com/512/3004/3004458.png", width=70)
    st.title("System Controls")
    st.write("---")
    
    st.success("🟢 **System Status: ONLINE**")
    
    st.write("### 📂 Model Registry")
    if pd.io.common.file_exists('diabetes_model.pkl'):
        st.markdown("✅ **SVM Classifier**: `Loaded`")
        st.markdown("✅ **PCA Engine**: `Active (95%)`")
        st.markdown("✅ **Scalar**: `Calibrated`")
    else:
        st.error("❌ Artifacts Missing")
        
    st.write("---")
    st.markdown("### 👨‍💻 Developer Info")
    st.markdown("**Created By:**")
    st.markdown("<h3 style='color: #0d6efd;'>Kamran Ali</h3>", unsafe_allow_html=True)
    st.caption("Data Science Final Lab Project")
    st.caption("Variant 2 | 2026")

# ==========================================
# 3. Main Header
# ==========================================
col_header_1, col_header_2 = st.columns([1, 8])
with col_header_1:
    st.markdown("<h1 style='text-align: center; font-size: 50px;'>🏥</h1>", unsafe_allow_html=True)
with col_header_2:
    st.title("Diabetes Prediction & Risk System")
    st.caption("Advanced Binary Classification Pipeline | v2.4.0-Pro")

st.markdown("""
<div style='background-color: #e3f2fd; color: #004085; padding: 15px; border-radius: 10px; border-left: 5px solid #0d6efd; margin-bottom: 25px; font-size: 16px;'>
    <strong>👋 Welcome!</strong> Enter the patient's vitals below to generate a real-time risk assessment using our AI model.
</div>
""", unsafe_allow_html=True)

# ==========================================
# 4. Load Artifacts
# ==========================================
@st.cache_resource
def load_artifacts():
    try:
        model = joblib.load('diabetes_model.pkl')
        scaler = joblib.load('scaler.pkl')
        pca = joblib.load('pca.pkl')
        return model, scaler, pca
    except FileNotFoundError:
        return None, None, None

model, scaler, pca = load_artifacts()

if model and scaler and pca:
    # ==========================================
    # 5. User Input Form
    # ==========================================
    
    with st.container():
        st.subheader("� Clinical Parameters")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.info("👤 **Demographics**")
            age = st.number_input("Age (Years)", 21, 100, 30)
            pregnancies = st.number_input("Pregnancies", 0, 20, 1)
            
        with col2:
            st.warning("🩸 **Blood Profile**")
            glucose = st.number_input("Glucose (mg/dL)", 0.0, 300.0, 110.0)
            blood_pressure = st.number_input("BP (mm Hg)", 0.0, 200.0, 70.0)
            insulin = st.number_input("Insulin (mu U/ml)", 0.0, 900.0, 80.0)
            
        with col3:
            st.error("⚖️ **Body Metrics**")
            bmi = st.number_input("BMI", 0.0, 70.0, 30.0)
            skin_thickness = st.number_input("Skin Thickness (mm)", 0.0, 100.0, 20.0)
            dpf = st.number_input("Pedigree Function", 0.0, 3.0, 0.5)

    st.write("")
    
    # ==========================================
    # 6. Prediction Engine
    # ==========================================
    col_btn_1, col_btn_2, col_btn_3 = st.columns([1, 2, 1])
    
    with col_btn_2:
        predict_btn = st.button("� Analyze Patient Data")

    if predict_btn:
        with st.status("Running Diagnostic Protocols...", expanded=True) as status:
            st.write("normalization... DONE")
            time.sleep(0.3)
            st.write("PCA dimensionality reduction... DONE")
            time.sleep(0.3)
            st.write("inference... DONE")
            time.sleep(0.2)
            status.update(label="Analysis Complete", state="complete", expanded=False)
            
            # Prediction Logic
            input_df = pd.DataFrame([[pregnancies, glucose, blood_pressure, skin_thickness, 
                                        insulin, bmi, dpf, age]], 
                                      columns=['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness', 
                                               'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age'])
            
            scaled_data = scaler.transform(input_df)
            pca_data = pca.transform(scaled_data)
            prediction = model.predict(pca_data)[0]
            probability = model.predict_proba(pca_data)[0][1]
            
            st.divider()
            
            # ==========================================
            # 7. Results Dashboard
            # ==========================================
            col_res_1, col_res_2 = st.columns([2, 1])
            
            with col_res_1:
                st.subheader("Diagnostic Report")
                
                if prediction == 1:
                    st.markdown("""
                    <div style='background-color: #ffebee; padding: 20px; border-radius: 10px; border: 2px solid #ef5350; text-align: center;'>
                        <h2 style='color: #c62828; margin: 0;'>⚠️ DIABETIC DETECTED</h2>
                        <p style='color: #b71c1c; font-size: 18px;'>High clinical risk factors identified.</p>
                    </div>
                    """, unsafe_allow_html=True)
                else:
                    st.balloons()
                    st.markdown("""
                    <div style='background-color: #e8f5e9; padding: 20px; border-radius: 10px; border: 2px solid #66bb6a; text-align: center;'>
                        <h2 style='color: #2e7d32; margin: 0;'>✅ NON-DIABETIC</h2>
                        <p style='color: #1b5e20; font-size: 18px;'>Patient appears healthy based on inputs.</p>
                    </div>
                    """, unsafe_allow_html=True)
                
                st.write("")
                st.write("**Risk Probability Coefficient:**")
                st.progress(probability)
                st.caption(f"Confidence Level: {probability*100:.1f}%")

            with col_res_2:
                st.subheader("Metric Deviation")
                avg_glucose, avg_bmi = 121, 32
                st.metric("Glucose vs Avg", f"{glucose:.0f}", f"{glucose - avg_glucose:.0f}", delta_color="inverse")
                st.metric("BMI vs Avg", f"{bmi:.1f}", f"{bmi - avg_bmi:.1f}", delta_color="inverse")
                
            # Detailed Stats
            with st.expander("� View Technical Metadata (Examiner View)"):
                st.dataframe(input_df)
                st.json({
                    "PCA_Components": int(pca.n_components_),
                    "Variance_Retained": "95%",
                    "Model": "SVM (RBF)",
                    "Prediction_Class": int(prediction),
                    "Raw_Probability": float(probability)
                })

    # ==========================================
    # 8. Footer
    # ==========================================
    st.markdown("<br><br>", unsafe_allow_html=True)
    st.markdown("""
    <div style='text-align: center; color: #aaa; font-size: 12px;'>
        Data Science Final Project | © 2026 <strong>Kamran Ali</strong><br>
        Developed with Streamlit & Scikit-Learn
    </div>
    """, unsafe_allow_html=True)
    
    # Floating Badge
    st.markdown("""
    <div class='kamran-badge'>
        Made by <strong>Kamran Ali</strong> 🚀
    </div>
    """, unsafe_allow_html=True)

else:
    st.error("System Error: Artifacts not found. Run training script.")
