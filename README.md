# 🚀 AI Surrogate Model for Rocket Engine Optimization

### 🎯 Project Overview
This project addresses a critical bottleneck in aerospace propulsion design: the high computational cost of running High-Fidelity CFD simulations. 
live demo: https://rocket-specific-impulse-prediction-gomstkpm4rrdbmjb2jf37l.streamlit.app/
By training a **Machine Learning Surrogate Model** (XGBoost) on data generated from **NASA CEA** (Chemical Equilibrium with Applications), this tool allows propulsion engineers to:
1.  **Predict Specific Impulse ($I_{sp}$)** in milliseconds rather than hours.
2.  **Optimize Design Parameters** (Mixture Ratio, Nozzle Geometry) automatically using Differential Evolution algorithms.
3.  **Visualize Performance Trade-offs** in real-time through an interactive dashboard.

### 🛠️ Tech Stack & Engineering Concepts
* **Propulsion Physics:** Modeled using NASA CEA (LOX/RP-1 Propellant Combination).
* **Machine Learning:** XGBoost Regressor (Gradient Boosting) for non-linear function approximation.
* **Optimization:** Scipy (Differential Evolution) for constraint-based design search.
* **Deployment:** Streamlit (Python) for the interactive engineering UI.

### 📊 Key Results
| Metric | Traditional Method (CFD/CEA) | AI Surrogate Model | Improvement |
| :--- | :--- | :--- | :--- |
| **Latency per Run** | ~2-5 Seconds | < 0.005 Seconds | **1000x Faster** |
| **Optimization Loop** | Hours | Seconds | **Real-time** |
| **Accuracy (MAE)** | Reference | < 0.5 sec ($I_{sp}$) | **>99.5% Match** |

### 🖥️ How to Run Locally
1.  Clone the repository:
    ```bash
    git clone [https://github.com/YOUR_USERNAME/rocket-engine-ai.git](https://github.com/YOUR_USERNAME/rocket-engine-ai.git)
    ```
2.  Install dependencies:
    ```bash
    pip install -r requirements.txt
    ```
3.  Run the application:
    ```bash
    streamlit run app.py
    ```

### 📂 File Structure
* `app.py`: The main dashboard application code.
* `rocket_surrogate_model.pkl`: The pre-trained XGBoost model artifact.
* `training_pipeline.ipynb`: (Optional) The Jupyter Notebook used to generate NASA data and train the model.

---
*Built by Karthikeya Siripuram. Designed for rapid iteration in propulsion engineering.*
