import streamlit as st
import pandas as pd
import plotly.express as px
from xgboost import XGBRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import numpy as np

# 1. SETUP PAGE
st.set_page_config(page_title="AI Energy M&V Dashboard", layout="wide")
st.title("AI Energy Measurement & Verification (M&V)")
st.markdown("Project: Predicting Energy Saving using IPMVP Option C based on AI Techniques")

st.markdown("""
<div style='background-color: #1E1E1E; padding: 15px; border-radius: 10px; margin-bottom: 20px;'>
    <p style='margin: 0; font-size: 18px; color: #FFFFFF;'><b>Student Name:</b> Muhamad Zaim Nazif Bin Mukharita</p>
    <p style='margin: 0; font-size: 16px; color: #A0A0A0;'><b>Matric No:</b> B112310328</p>
    <p style='margin: 0; font-size: 16px; color: #A0A0A0;'><b>University:</b> Universiti Teknikal Malaysia Melaka (UTeM)</p>
</div>
""", unsafe_allow_html=True)

# 2. LOAD & PROCESS DATA
@st.cache_data
def load_data():
    df = pd.read_csv('FYP_Real_Behavior_Jul_Nov_Noisy_V3.csv')
    df = df.dropna()
    df['Date'] = pd.to_datetime(df['Date'])
    df['Hour'] = df['Date'].dt.hour
    df['Day_of_Week'] = df['Date'].dt.dayofweek
    df['Is_Weekend'] = df['Day_of_Week'].apply(lambda x: 1 if x >= 5 else 0)
    df['Occupancy'] = df['Occupancy'].map({'Ada Orang': 1, 'Tiada Orang': 0})
    return df

df = load_data()

# 3. SPLIT DATA
baseline_data = df[df['Date'].dt.month < 11]
ecm_data = df[df['Date'].dt.month == 11]
features = ['Temp_C', 'Occupancy', 'Hour', 'Is_Weekend', 'Day_of_Week']

# 4. TRAIN FINAL MODEL
model_xgb = XGBRegressor(n_estimators=50, learning_rate=0.05, random_state=42)
model_rf = RandomForestRegressor(n_estimators=100, random_state=42)

model_xgb.fit(baseline_data[features], baseline_data['Total_kWh_Used'])
model_rf.fit(baseline_data[features], baseline_data['Total_kWh_Used'])

# 5. PREDICT BASELINE UNTUK NOVEMBER
ecm_data = ecm_data.copy()
ecm_data['Predicted_Baseline_XGB'] = model_xgb.predict(ecm_data[features])
ecm_data['Predicted_Baseline_RF'] = model_rf.predict(ecm_data[features])

# 6. CALCULATE KPIs
total_actual = ecm_data['Total_kWh_Used'].sum()
total_baseline_xgb = ecm_data['Predicted_Baseline_XGB'].sum()
savings_xgb = total_baseline_xgb - total_actual
savings_pct_xgb = (savings_xgb / total_baseline_xgb) * 100

total_baseline_rf = ecm_data['Predicted_Baseline_RF'].sum()
savings_rf = total_baseline_rf - total_actual
savings_pct_rf = (savings_rf / total_baseline_rf) * 100

# 7. METRIK KETEPATAN (Chronological 2/2 split)
train_chrono = baseline_data[baseline_data['Date'].dt.month.isin([7, 8])]
test_chrono = baseline_data[baseline_data['Date'].dt.month.isin([9, 10])]

X_train_c = train_chrono[features]
y_train_c = train_chrono['Total_kWh_Used']
X_test_c = test_chrono[features]
y_test_c = test_chrono['Total_kWh_Used']

model_xgb_m = XGBRegressor(n_estimators=50, learning_rate=0.05, random_state=42)
model_rf_m = RandomForestRegressor(n_estimators=100, random_state=42)
model_xgb_m.fit(X_train_c, y_train_c)
model_rf_m.fit(X_train_c, y_train_c)

pred_xgb_m = model_xgb_m.predict(X_test_c)
pred_rf_m = model_rf_m.predict(X_test_c)

r2_xgb = r2_score(y_test_c, pred_xgb_m)
mae_xgb = mean_absolute_error(y_test_c, pred_xgb_m)
rmse_xgb = np.sqrt(mean_squared_error(y_test_c, pred_xgb_m))

r2_rf = r2_score(y_test_c, pred_rf_m)
mae_rf = mean_absolute_error(y_test_c, pred_rf_m)
rmse_rf = np.sqrt(mean_squared_error(y_test_c, pred_rf_m))

# ==========================================
# BAHAGIAN 1: XGBOOST RESULTS
# ==========================================
st.header("1. XGBoost Model Results")
col1, col2, col3 = st.columns(3)
col1.metric("Predicted Baseline (XGB)", f"{total_baseline_xgb:.2f} kWh")
col2.metric("Actual Usage (ECM)", f"{total_actual:.2f} kWh")
col3.metric("Total Energy Savings (XGB)", f"{savings_xgb:.2f} kWh", f"{savings_pct_xgb:.2f}%")

st.markdown("Model Performance Metrics (XGBoost - Chronological 2/2):")
m_col1, m_col2, m_col3 = st.columns(3)
m_col1.info(f"R2 Score: {r2_xgb:.4f}")
m_col2.info(f"MAE: {mae_xgb:.4f} kWh")
m_col3.info(f"RMSE: {rmse_xgb:.4f} kWh")

plot_data_xgb = ecm_data.head(168)
fig_xgb = px.line(plot_data_xgb, x='Date', y=['Total_kWh_Used', 'Predicted_Baseline_XGB'],
              labels={'value': 'Energy (kWh)', 'variable': 'Legend'},
              title="Baseline vs Actual Usage (XGBoost - First 7 Days of Nov)",
              color_discrete_sequence=['#00CC96', '#EF553B'])
fig_xgb.update_traces(mode='lines', line_shape='spline')
fig_xgb.update_layout(
    legend_title_text='',
    xaxis=dict(
        rangeslider=dict(visible=True),
        rangeselector=dict(
            buttons=list([
                dict(count=1, label="1 Day", step="day", stepmode="backward"),
                dict(count=3, label="3 Days", step="day", stepmode="backward"),
                dict(count=7, label="7 Days", step="day", stepmode="backward"),
                dict(step="all", label="All")
            ])
        )
    )
)
st.plotly_chart(fig_xgb, use_container_width=True)

st.markdown("---")

# ==========================================
# BAHAGIAN 2: RANDOM FOREST RESULTS
# ==========================================
st.header("2. Random Forest Model Results")
col1_rf, col2_rf, col3_rf = st.columns(3)
col1_rf.metric("Predicted Baseline (RF)", f"{total_baseline_rf:.2f} kWh")
col2_rf.metric("Actual Usage (ECM)", f"{total_actual:.2f} kWh")
col3_rf.metric("Total Energy Savings (RF)", f"{savings_rf:.2f} kWh", f"{savings_pct_rf:.2f}%")

st.markdown("Model Performance Metrics (Random Forest - Chronological 2/2):")
m_col1_rf, m_col2_rf, m_col3_rf = st.columns(3)
m_col1_rf.info(f"R2 Score: {r2_rf:.4f}")
m_col2_rf.info(f"MAE: {mae_rf:.4f} kWh")
m_col3_rf.info(f"RMSE: {rmse_rf:.4f} kWh")

plot_data_rf = ecm_data.head(168)
fig_rf = px.line(plot_data_rf, x='Date', y=['Total_kWh_Used', 'Predicted_Baseline_RF'],
              labels={'value': 'Energy (kWh)', 'variable': 'Legend'},
              title="Baseline vs Actual Usage (Random Forest - First 7 Days of Nov)",
              color_discrete_sequence=['#00CC96', '#AB63FA'])
fig_rf.update_traces(mode='lines', line_shape='spline')
fig_rf.update_layout(
    legend_title_text='',
    xaxis=dict(
        rangeslider=dict(visible=True),
        rangeselector=dict(
            buttons=list([
                dict(count=1, label="1 Day", step="day", stepmode="backward"),
                dict(count=3, label="3 Days", step="day", stepmode="backward"),
                dict(count=7, label="7 Days", step="day", stepmode="backward"),
                dict(step="all", label="All")
            ])
        )
    )
)
st.plotly_chart(fig_rf, use_container_width=True)

# SIDEBAR
st.sidebar.header("About")
st.sidebar.info("AI-M&V Dashboard using IPMVP Option C. Models: XGBoost and Random Forest.")
