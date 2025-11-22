import streamlit as st
import pandas as pd
import joblib
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import differential_evolution

# --- 1. PAGE CONFIGURATION ---
st.set_page_config(page_title="Skyroot AI Designer", page_icon="🚀", layout="wide")

# --- [NEW] ENHANCEMENT 2: SIDEBAR CONTEXT ---
# This goes right at the top so it appears on the left immediately
with st.sidebar:
    st.header("ℹ️ About This Project")
    st.markdown("""
    **The Problem:**
    Designing rocket engines requires solving complex thermochemical equations (NASA CEA), which can take **hours** for thousands of iterations.
    
    **The Solution:**
    I trained an **XGBoost Regressor** on 3,000+ NASA simulations to create a 'Surrogate Model'.
    
    **Performance:**
    * **Speed:** 10,000x faster than CFD
    * **Accuracy:** >99.5% vs Physics Ground Truth
    """)
    
    st.markdown("---")
    st.caption("Built by Karthikeya Siripuram | Aspiring Aerospace Engineer")

# --- 2. LOAD MODEL ---
@st.cache_resource
def load_model():
    try:
        # Make sure 'rocket_surrogate_model.pkl' is in the same folder
        model = joblib.load('rocket_surrogate_model.pkl')
        return model
    except FileNotFoundError:
        st.error("⚠️ Model file not found! Please make sure 'rocket_surrogate_model.pkl' is in this directory.")
        return None

model = load_model()

# --- 3. HEADER & DESCRIPTION ---
st.title("🚀 Rocket Engine AI Surrogate")
st.markdown("""
**Project Goal:** Rapidly predict and optimize rocket engine performance ($I_{sp}$) using Machine Learning, bypassing slow CFD simulations.
* **Model:** XGBoost Regressor (Trained on NASA CEA Physics Data)
* **Latency:** < 10ms per prediction (vs. hours for CFD)
""")

if model:
    tab1, tab2 = st.tabs(["🧪 Manual Design Lab", "🤖 AI Auto-Optimizer"])

    # ==============================================
    # TAB 1: MANUAL PREDICTION (The Surrogate)
    # ==============================================
    with tab1:
        st.subheader("Real-time Performance Prediction")
        
        col1, col2 = st.columns([1, 2])
        
        with col1:
            st.markdown("### 🎛️ Design Parameters")
            pc = st.slider("Chamber Pressure (PSI)", 100, 1000, 270)
            mr = st.slider("Mixture Ratio (O/F)", 1.5, 4.0, 3.74)
            eps = st.slider("Nozzle Expansion Ratio", 10, 60, 25)
            
            # Create input dataframe
            input_data = pd.DataFrame([[pc, mr, eps]], columns=['Pc', 'MR', 'Area_Ratio'])
            
            # Run Prediction automatically (or you can use a button)
            prediction = model.predict(input_data)[0]
            
        with col2:
            st.markdown("### 📊 Performance Output")
            
            # Display Main Metric
            st.metric(label="Predicted Specific Impulse ($I_{sp}$)", value=f"{prediction:.2f} s")
            
            # --- [NEW] ENHANCEMENT 1: ENGINEERING CHECKS ---
            st.markdown("#### 👷 Engineering Feasibility Analysis")
            
            # Define Limits (Simulated)
            MAX_PRESSURE_LIMIT = 900  # PSI
            CRITICAL_ISP = 350        # Above this, thermal loads are extreme

            check_c1, check_c2 = st.columns(2)

            # Pressure Check
            if pc > MAX_PRESSURE_LIMIT:
                check_c1.error(f"⚠️ Struct. Warning: {pc} PSI exceeds casing limits.")
            else:
                check_c1.success("✅ Structural Load: Safe")

            # Thermal Check
            if prediction > CRITICAL_ISP:
                check_c2.warning("🔥 Thermal Warning: High Isp implies extreme heat.")
            else:
                check_c2.info("✅ Thermal Loads: Nominal")

            # --- PLOTTING ---
            # Dynamic Plot: Show where this point sits on the MR curve
            mr_range = np.linspace(1.5, 4.0, 50)
            batch_input = pd.DataFrame({
                'Pc': [pc]*50,
                'MR': mr_range,
                'Area_Ratio': [eps]*50
            })
            curve_preds = model.predict(batch_input)
            
            fig, ax = plt.subplots(figsize=(8, 3))
            ax.plot(mr_range, curve_preds, color='gray', alpha=0.5, label='Performance Curve')
            ax.scatter([mr], [prediction], color='red', s=100, label='Your Design', zorder=5)
            ax.set_xlabel("Mixture Ratio")
            ax.set_ylabel("Isp (s)")
            ax.set_title(f"Efficiency Curve at {pc} PSI")
            ax.legend()
            ax.grid(True, alpha=0.3)
            st.pyplot(fig)

            # --- [NEW] ENHANCEMENT 3: DATA EXPORT ---
            # Create a dictionary of the current design
            design_dict = {
                'Chamber_Pressure_PSI': [pc],
                'Mixture_Ratio': [mr],
                'Expansion_Ratio': [eps],
                'Predicted_Isp_s': [prediction]
            }
            df_export = pd.DataFrame(design_dict)
            csv = df_export.to_csv(index=False).encode('utf-8')

            st.download_button(
                label="📥 Download Design Config (CSV)",
                data=csv,
                file_name=f"rocket_design_{pc}psi.csv",
                mime="text/csv",
            )

    # ==============================================
    # TAB 2: OPTIMIZATION (The Innovation)
    # ==============================================
    with tab2:
        st.subheader("🚀 Automated Design Optimization")
        st.markdown("Use the AI to find the **perfect** engine configuration for a specific structural constraint.")
        
        target_pc = st.number_input("Constraint: Maximum Chamber Pressure (PSI)", value=500)
        
        if st.button("✨ Optimize Engine Design"):
            with st.spinner("AI is iterating through design space..."):
                
                # Optimization Function
                def objective(params):
                    mr, area = params
                    # Predict Isp for this configuration
                    df = pd.DataFrame([[target_pc, mr, area]], columns=['Pc', 'MR', 'Area_Ratio'])
                    return -model.predict(df)[0] # Negative because we want to maximize

                # Bounds
                bounds = [(2.0, 4.0), (10, 60)]
                
                # Run Differential Evolution
                result = differential_evolution(objective, bounds, strategy='best1bin', tol=1e-2)
                
                best_mr = result.x[0]
                best_area = result.x[1]
                max_isp = -result.fun
                
                st.success("Optimization Complete!")
                
                res_col1, res_col2, res_col3 = st.columns(3)
                res_col1.metric("Optimal Mixture Ratio", f"{best_mr:.3f}")
                res_col2.metric("Optimal Nozzle Area", f"{best_area:.1f}")
                res_col3.metric("Max Achievable Isp", f"{max_isp:.2f} s", delta="PEAK PERFORMANCE")
                
                st.markdown(f"**Engineering Insight:** For a pressure of **{target_pc} PSI**, the AI recommends a mixture ratio of **{best_mr:.2f}**. Any other ratio would result in lower fuel efficiency.")