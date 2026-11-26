import streamlit as st
import pandas as pd
import pickle
import matplotlib.pyplot as plt
import seaborn as sns

# Page configuration
st.set_page_config(page_title="Predictive Maintenance Dashboard", layout="wide")

# 1. Load trained model, columns, and dataset
with open('model.pkl', 'rb') as file:
    model, model_columns = pickle.load(file)

df = pd.read_csv('ai4i2020.csv')

# Initialize Session State for history log & presets
if 'prediction_history' not in st.session_state:
    st.session_state.prediction_history = []
if 'air_temp' not in st.session_state:
    st.session_state.air_temp = 298.0
if 'process_temp' not in st.session_state:
    st.session_state.process_temp = 308.0
if 'rotational_speed' not in st.session_state:
    st.session_state.rotational_speed = 1500
if 'torque' not in st.session_state:
    st.session_state.torque = 40.0
if 'tool_wear' not in st.session_state:
    st.session_state.tool_wear = 50
if 'machine_type_idx' not in st.session_state:
    st.session_state.machine_type_idx = 0

# --- HEADER & KPI METRIC CARDS ---
st.title("⚙️ Industry 4.0: Predictive Maintenance & Failure Analytics")
st.write("Machine learning-powered operational health monitoring and failure mode diagnostics.")

total_records = len(df)
failure_count = df['Machine failure'].sum()
failure_rate = (failure_count / total_records) * 100

col_m1, col_m2, col_m3 = st.columns(3)
col_m1.metric("Total Monitored Records", f"{total_records:,}")
col_m2.metric("Historical Failures", f"{failure_count:,}")
col_m3.metric("Dataset Failure Rate", f"{failure_rate:.2f}%")

st.markdown("---")

# --- SIDEBAR FOR PREDICTIONS & PRESETS ---
st.sidebar.header("🔧 Machine Sensor Inputs")

st.sidebar.subheader("⚡ Quick Demo Presets")
col_p1, col_p2 = st.sidebar.columns(2)

if col_p1.button("🟢 Normal"):
    st.session_state.air_temp = 298.0
    st.session_state.process_temp = 308.0
    st.session_state.rotational_speed = 1500
    st.session_state.torque = 35.0
    st.session_state.tool_wear = 20
    st.session_state.machine_type_idx = 0

if col_p2.button("🔴 Failure Risk"):
    st.session_state.air_temp = 303.0
    st.session_state.process_temp = 313.0
    st.session_state.rotational_speed = 1300
    st.session_state.torque = 65.0
    st.session_state.tool_wear = 210
    st.session_state.machine_type_idx = 2

st.sidebar.markdown("---")

machine_type = st.sidebar.selectbox("Machine Type", ["L (Low)", "M (Medium)", "H (High)"], index=st.session_state.machine_type_idx)
air_temp = st.sidebar.slider("Air temperature [K]", 295.0, 305.0, st.session_state.air_temp)
process_temp = st.sidebar.slider("Process temperature [K]", 305.0, 315.0, st.session_state.process_temp)
rotational_speed = st.sidebar.slider("Rotational speed [rpm]", 1100, 2900, st.session_state.rotational_speed)
torque = st.sidebar.slider("Torque [Nm]", 3.0, 80.0, st.session_state.torque)
tool_wear = st.sidebar.slider("Tool wear [min]", 0, 250, st.session_state.tool_wear)

type_L = 1 if "Low" in machine_type else 0
type_M = 1 if "Medium" in machine_type else 0
type_H = 1 if "High" in machine_type else 0

input_data = pd.DataFrame({
    'Air temperature [K]': [air_temp],
    'Process temperature [K]': [process_temp],
    'Rotational speed [rpm]': [rotational_speed],
    'Torque [Nm]': [torque],
    'Tool wear [min]': [tool_wear],
    'Type_L': [type_L],
    'Type_M': [type_M],
    'Type_H': [type_H]
})

input_data = input_data.reindex(columns=model_columns, fill_value=0)

if st.sidebar.button("Predict Machine Status", type="primary"):
    prediction = model.predict(input_data)
    probability = model.predict_proba(input_data)
    
    status_str = "High Risk 🚨" if prediction[0] == 1 else "Healthy 🟢"
    prob_val = probability[0][1] if prediction[0] == 1 else probability[0][0]
    
    # Save to Session State History Log
    st.session_state.prediction_history.insert(0, {
        'Time': pd.Timestamp.now().strftime('%H:%M:%S'),
        'Type': machine_type[0],
        'Speed (rpm)': rotational_speed,
        'Torque (Nm)': torque,
        'Wear (min)': tool_wear,
        'Status': status_str,
        'Confidence': f"{prob_val*100:.2f}%"
    })
    
    st.sidebar.subheader("📊 Prediction Result")
    if prediction[0] == 1:
        st.sidebar.error(f"🚨 High Risk of Failure!\nFailure Probability: {probability[0][1]*100:.2f}%")
    else:
        st.sidebar.success(f"🟢 Machine is Healthy.\nSuccess Probability: {probability[0][0]*100:.2f}%")
        
    # --- MODEL EXPLAINABILITY (FEATURE IMPORTANCE WIDGET) ---
    if hasattr(model, 'feature_importances_'):
        st.sidebar.markdown("---")
        st.sidebar.subheader("🧠 Model Explainability")
        st.sidebar.caption("Global feature weights driving predictions:")
        
        importances = model.feature_importances_
        feat_imp_df = pd.DataFrame({'Feature': model_columns, 'Importance': importances})
        feat_imp_df = feat_imp_df.sort_values(by='Importance', ascending=True)
        
        fig_fi, ax_fi = plt.subplots(figsize=(4, 3))
        ax_fi.barh(feat_imp_df['Feature'], feat_imp_df['Importance'], color='#3498db')
        ax_fi.tick_params(colors='white', labelsize=8)
        ax_fi.set_facecolor('#0e1117')
        fig_fi.patch.set_facecolor('#0e1117')
        st.sidebar.pyplot(fig_fi)

# --- MAIN PAGE: DATA VISUALIZATIONS & FAILURE MODES ---
st.subheader("📈 Operational Data Visualizations & Failure Mode Breakdown")

col1, col2 = st.columns(2)

with col1:
    st.write("### Torque vs. Rotational Speed (by Failure)")
    fig, ax = plt.subplots(figsize=(6, 4))
    sns.scatterplot(
        data=df.sample(1000, random_state=42), 
        x='Rotational speed [rpm]', 
        y='Torque [Nm]', 
        hue='Machine failure', 
        palette={0: '#2ecc71', 1: '#e74c3c'}, 
        alpha=0.6,
        ax=ax
    )
    ax.set_title("Machine Failures Clustering", color='white')
    ax.set_facecolor('#0e1117')
    fig.patch.set_facecolor('#0e1117')
    ax.tick_params(colors='white')
    ax.xaxis.label.set_color('white')
    ax.yaxis.label.set_color('white')
    st.pyplot(fig)

with col2:
    st.write("### Breakdown of Historical Failure Types")
    failure_counts = {
        'Tool Wear (TWF)': df['TWF'].sum(),
        'Heat Dissipation (HDF)': df['HDF'].sum(),
        'Power (PWF)': df['PWF'].sum(),
        'Overstrain (OSF)': df['OSF'].sum(),
        'Random (RNF)': df['RNF'].sum()
    }
    
    fig2, ax2 = plt.subplots(figsize=(6, 4))
    sns.barplot(x=list(failure_counts.keys()), y=list(failure_counts.values()), palette='viridis', ax=ax2)
    plt.xticks(rotation=30, ha='right', color='white')
    plt.yticks(color='white')
    ax2.set_ylabel("Occurrences", color='white')
    ax2.set_title("Frequency by Specific Failure Mode", color='white')
    ax2.set_facecolor('#0e1117')
    fig2.patch.set_facecolor('#0e1117')
    st.pyplot(fig2)

# --- SCADA EVENT LOG TABLE & CSV EXPORT ---
st.markdown("---")
col_log_head1, col_log_head2 = st.columns([3, 1])
with col_log_head1:
    st.subheader("📋 SCADA Event Log / History")
    st.write("Tracks test runs and predictions made during the session.")

if st.session_state.prediction_history:
    history_df = pd.DataFrame(st.session_state.prediction_history)
    
    with col_log_head2:
        st.write("") 
        csv_data = history_df.to_csv(index=False).encode('utf-8')
        st.download_button(
            label="📥 Export Log CSV",
            data=csv_data,
            file_name='maintenance_report.csv',
            mime='text/csv'
        )
        
    st.dataframe(history_df, use_container_width=True)
else:
    st.info("💡 Tip: Click 'Predict Machine Status' in the sidebar to log operational events here.")